//! A stage has one compute thread and separate stream readers and writers.
//! An intermediate applies its layer range and forwards residual rows. The
//! tail samples from logits and sends token replies to the head. The
//! intermediate also relays confirmations back upstream.
//!
//! Validate shape and encoding before changing a slot. A bad row reports a
//! fault for its conversation while a failed batch reports faults for its
//! members. Reopening a conversation reserves a fresh attempt and replays
//! the confirmed prefix through the chain.
//!
//! Reconnect a successor on a helper thread. Until the result arrives,
//! forwarding fails promptly so the affected conversations can recover.
//! Ingress budgets bound how much data peers can queue while compute is busy.
//!
//! When the successor's link is slower than the predecessor's, an intermediate
//! holds prefill work instead of queuing more output, and stops reading once
//! its ingress budget is full. Generation steps and control go on meanwhile.
//!
//! Control messages carry cumulative timings and faults. Keep the source
//! stage when relaying a confirmation and stamp it with the upstream link
//! epoch so the head can recognize retired links.

use crate::sampling::{campiona_tagli, SamplingParams, Tagli};
use crate::experts::{self, RecEsperti};
use crate::draft::{effective_rewind_cap, piano_mtp, MtpPlan};
use crate::engine::{Engine, Row, MtpRow};
use crate::slot::{Deadlines, GenerationOpen, SlotKey, Slots, SystemClock, WorkOutcome};
use zeroize::Zeroizing;
use crate::network::{self, encode_state, msg, validate_prefill_block, validate_step, IngressBudget, IngressPermit, PrefillGate, Writer};
use publicompute_proto::stage::{self as pb, message::Body};
use std::collections::HashMap;
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, SendError, Sender};
use crate::timings::StageTimings;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    Middle,
    Tail,
}

pub struct StageOptions {
    pub role: Role,
    /// Where the stage listens for streams from its predecessor.
    pub listen: String,
    /// Successor (intermediate only).
    pub next: Option<String>,
    /// Head's `Token` address (tail only).
    pub testa_token: Option<String>,
    pub scadenze: Deadlines,
    pub park_ttl_s: u32,
    pub stop_on_stdin_eof: bool,
    pub slots: u32,
    pub ctx_per_slot: u32,
    pub attesa_s: u64,
    /// Exit after this many seconds without prefill or generation streams from the predecessor. It can reconnect
    /// before then.
    pub grazia_s: u64,
    pub ingress_max_mib: usize,
    /// Expert log file. Load the `Engine` with `experts`.
    pub experts: Option<String>,
    /// Top-k log file (20 highest log probabilities for each token the tail samples).
    pub top: Option<String>,
    /// Sampling threads per step (`--sampling-threads`, 0 = automatic, min(rows, 4), 1 = sequential).
    pub thread_campiona: usize,
    /// TEST ONLY (off by default): `(conversation_id, n)`. On the `n`th `Step` row for that
    /// conversation, skip the computation and send an error `Confirmation` only for it, as with
    /// a rejected or expired slot. This exercises single-conversation recovery.
    pub prova_errore_conv: Option<(u64, u32)>,
    /// Fraction of positions that substitute the highest-scoring alternative
    /// to exercise seeded verification.
    pub prova_pilota: Option<f64>,
    /// Maximum speculative rows per conversation. Keep the same setting at
    /// every stage because each stage may have to rewind by this many rows
    /// when the tail rejects a draft. Zero disables drafting.
    pub max_draft_tokens: u32,
    /// Optional binary dump of the logits used for tail drafting. See RegistroMtp
    /// for the record layout.
    pub registro_mtp: Option<String>,
    /// State format an intermediate stage sends downstream (`--state-format`, default FP32).
    pub state_format: pb::StateFormat,
    /// Stage position in the chain, starting at 1 from the head (`--index`, 0 = unspecified). Goes in
    /// outgoing `Confirmation` and `Token` messages.
    pub index: u32,
    /// Input format accepted by this stage (`--input-format`). Reject an `Open` declaring
    /// another format. `None` skips that initial check, but messages still have to match their `Open`.
    pub formato_ingresso: Option<pb::StateFormat>,
}

/// Record of candidate probabilities for tokens sampled at the tail.
pub const TOP_K: usize = 20;

enum Event {
    Work(u64, pb::Message, IngressPermit, QueuedWork),
    Confirmation(u32, pb::Confirmation, IngressPermit),
    Done(IngressPermit),
    /// Predecessor opened the control stream with the epoch declared in its `Hello`.
    Control(Writer, u64, u32, IngressPermit),
    /// Predecessor opened a prefill or generation stream.
    NuovoFlusso,
    /// Successor's control stream closed (given epoch).
    AvantiCaduto(u32),
    /// Result of reconnecting an outgoing link on a separate thread.
    Ricollegato(Result<Downstream, String>, u32),
}

#[derive(Clone)]
struct EventTx {
    tx: Sender<Event>,
    compute: std::thread::Thread,
}

impl EventTx {
    fn channel() -> (Self, Receiver<Event>) {
        let (tx, rx) = channel();
        (Self { tx, compute: std::thread::current() }, rx)
    }

    fn send(&self, event: Event) -> Result<(), SendError<Event>> {
        self.tx.send(event)?;
        self.compute.unpark();
        Ok(())
    }
}

const INGRESS_WAIT: Duration = Duration::from_secs(15);
/// Longest compute waits to queue a small message. A longer stall means the peer stopped reading.
const FORWARD_WAIT: Duration = Duration::from_millis(100);
const MAX_DATA_EVENTS: usize = 1024;
/// Most ingress memory that an intermediate lets held prefill occupy. A frame of
/// the maximum size reserves about three times its length, which still fits.
const HELD_PREFILL_BYTES: usize = 64 << 20;
const MAX_DATA_READERS: usize = 8;

type Attempts = Arc<Mutex<HashMap<(u64, u32, u64), usize>>>;

struct QueuedWork {
    attempts: Attempts,
    keys: Vec<(u64, u32, u64)>,
}

impl QueuedWork {
    fn new(attempts: &Attempts, message: &pb::Message) -> Self {
        let keys: Vec<_> = match message.body.as_ref() {
            Some(Body::Open(open)) => vec![(open.conversation_id, open.attempt_id, open.slot_generation)],
            Some(Body::Block(block)) => vec![(block.conversation_id, block.attempt_id, block.slot_generation)],
            Some(Body::Close(close)) => vec![(close.conversation_id, close.attempt_id, close.slot_generation)],
            Some(Body::Step(step)) => step.rows.iter().map(|row| (row.conversation_id, row.attempt_id, row.slot_generation)).collect(),
            _ => Vec::new(),
        };
        let mut pending = attempts.lock().unwrap();
        for &key in &keys {
            *pending.entry(key).or_default() += 1;
        }
        Self { attempts: attempts.clone(), keys }
    }
}

impl Drop for QueuedWork {
    fn drop(&mut self) {
        let mut pending = self.attempts.lock().unwrap();
        for &key in &self.keys {
            let count = pending.get_mut(&key).unwrap();
            *count -= 1;
            if *count == 0 {
                pending.remove(&key);
            }
        }
    }
}

#[derive(Default)]
struct Upstream {
    ready: bool,
    downstream_epoch: u32,
    link: u64,
    epoch: u32,
    failed: bool,
    draining: bool,
    sockets: [Option<TcpStream>; 3],
}

impl Upstream {
    fn close(&mut self) {
        for socket in &mut self.sockets {
            if let Some(socket) = socket.take() {
                let _ = socket.shutdown(Shutdown::Both);
            }
        }
    }

    fn attach(&mut self, kind: pb::Stream, epoch: u32, socket: &TcpStream) -> Result<u64, String> {
        if !self.ready {
            return Err("stage link is unavailable".into());
        }
        let no_data = self.sockets[..2].iter().all(Option::is_none);
        // A restarted peer can start its wire epoch from one again.
        if kind == pb::Stream::Prefill && (epoch > self.epoch || no_data) {
            self.close();
            self.link += 1;
            self.epoch = epoch;
            self.failed = false;
            self.draining = false;
        }
        let dest = &mut self.sockets[kind as usize - 1];
        if self.failed || self.draining || epoch != self.epoch || dest.is_some() {
            return Err("stage stream already in use or retired".into());
        }
        *dest = Some(socket.try_clone().map_err(|e| e.to_string())?);
        Ok(self.link)
    }

    fn active(&self, link: u64) -> bool {
        self.can_drain(link) && !self.draining
    }

    fn can_drain(&self, link: u64) -> bool {
        self.ready && !self.failed && self.link == link
    }

    fn data_eof(&mut self, kind: pb::Stream, link: u64) {
        if !self.can_drain(link) {
            return;
        }
        self.sockets[kind as usize - 1] = None;
        self.draining = true;
        // Wake the predecessor at once. Frames already sent on either data stream
        // may still drain until this link is replaced, including final Closes.
        if let Some(control) = self.sockets[pb::Stream::Control as usize - 1].take() {
            let _ = control.shutdown(Shutdown::Both);
        }
    }

    fn fail(&mut self, link: u64) {
        if self.link == link {
            self.failed = true;
            self.close();
        }
    }

    fn control_failed(&mut self, link: u64) {
        if self.active(link) {
            self.fail(link);
        }
    }

    fn downstream_lost(&mut self, epoch: u32) {
        if self.downstream_epoch == epoch {
            self.ready = false;
            self.fail(self.link);
        }
    }
}

/// One message from the predecessor with what it keeps reserved until it is done.
type Work = (pb::Message, IngressPermit, QueuedWork);

/// Link to the successor (intermediate only).
struct Forward {
    prefill: Writer,
    gen: Writer,
    /// Keeps the write side of the control stream open.
    ctl: TcpStream,
    /// The control reader sets this to `true` as soon as the successor drops.
    caduto: Arc<AtomicBool>,
    epoch: u32,
}

enum Downstream {
    Forward(Forward),
    Token(Writer),
}

fn connect_forward(address: &str, timeout: Duration, tx: &EventTx, epoch: &mut u32, control_budget: Arc<IngressBudget>, upstream: Arc<Mutex<Upstream>>) -> Result<Forward, String> {
    let [(lp, wp), (lg, wg), (mut lc, wc)] = network::connect_forward(address, timeout, epoch)?;
    let epoch = *epoch;
    upstream.lock().unwrap().downstream_epoch = epoch;
    let caduto = Arc::new(AtomicBool::new(false));
    let (txc, cad) = (tx.clone(), caduto.clone());
    std::thread::spawn(move || {
        while let Ok(Some((message, permit))) = lc.read_admitted(&control_budget, INGRESS_WAIT, pb::Stream::Control, 0) {
            let Some(Body::Confirmation(c)) = message.body else { break };
            if c.kind == pb::AckKind::Error as i32 && !c.ok && c.conversation_id == 0 {
                eprintln!("[stage] next stage reported a chain fault: {}", c.error);
                break;
            }
            if txc.send(Event::Confirmation(epoch, c, permit)).is_err() {
                return;
            }
        }
        cad.store(true, Ordering::SeqCst);
        upstream.lock().unwrap().downstream_lost(epoch);
        let _ = txc.send(Event::AvantiCaduto(epoch));
    });
    drop((lp, lg));
    Ok(Forward { prefill: Writer::new(wp, "forward-prefill"), gen: Writer::new(wg, "forward-generation"), ctl: wc, caduto, epoch })
}


/// Queue a prefill frame, giving up if the successor drops or the queue stays
/// full for a whole write timeout.
fn send_prefill(next: &Forward, m: &pb::Message) -> Result<(), String> {
    let mut frame = network::encode(m)?;
    let timeout = Writer::queue_timeout();
    let done = Instant::now() + timeout;
    loop {
        match next.prefill.send_frame_with_wait(frame, Duration::from_millis(50))? {
            None => return Ok(()),
            Some(bytes) => frame = bytes,
        }
        if next.caduto.load(Ordering::SeqCst) {
            return Err("next stage closed its control stream".into());
        }
        if Instant::now() >= done {
            return Err(format!("prefill queue full for {timeout:?}"));
        }
    }
}

/// The draft context pairs each token with the preceding main hidden state.
/// Verified rows are kept. Rows used to extend a speculative continuation
/// are truncated before the next verified batch.
struct MtpConv {
    /// Cached positions form the half-open range [0, prossima).
    prossima: u32,
    /// Keep the last main hidden state across prompt blocks. The first row
    /// of the next block needs it. The first block starts with a zero state.
    pendente: Zeroizing<Vec<f32>>,
}

struct Checkpoint {
    position: u32,
    recurrent: Zeroizing<Vec<u8>>,
    /// The pending state is present only while the draft cache retains the saved prefix.
    draft: Option<Zeroizing<Vec<f32>>>,
}

/// Binary draft log, with little-endian fields. The header is MTPL then
/// a u32 vocabulary size. Each record holds u64 conversation ID, u32 step,
/// i32 preceding token, i32 proposal, u32 depth and rejection count, then
/// one f32 logit per vocabulary entry. The high byte of the packed field
/// is the zero-based depth. At later depths the preceding token is the
/// preceding proposal.
struct MtpTrace {
    f: std::io::BufWriter<std::fs::File>,
    n: u64,
}

impl MtpTrace {
    fn open(path: &str, n_vocab: usize) -> Result<Self, String> {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?);
        f.write_all(b"MTPL").and_then(|_| f.write_all(&(n_vocab as u32).to_le_bytes())).map_err(|e| format!("{path}: {e}"))?;
        Ok(MtpTrace { f, n: 0 })
    }

    fn write(&mut self, conv: u64, step: u32, token: i32, draft: i32, rifiutate: u32, profondita: u32, logit: &[f32]) {
        use std::io::Write;
        let rifiutate = rifiutate.min(0xff_ffff) | (profondita.min(0xff) << 24);
        let mut b = Vec::with_capacity(24 + logit.len() * 4);
        b.extend_from_slice(&conv.to_le_bytes());
        b.extend_from_slice(&step.to_le_bytes());
        b.extend_from_slice(&token.to_le_bytes());
        b.extend_from_slice(&draft.to_le_bytes());
        b.extend_from_slice(&rifiutate.to_le_bytes());
        for x in logit {
            b.extend_from_slice(&x.to_le_bytes());
        }
        if self.f.write_all(&b).is_ok() {
            self.n += 1;
        }
    }
}

/// State needed to extend one conversation's draft across several batches.
/// The first proposal uses the verified batch. Later proposals feed the
/// last proposed token and the corresponding output of the draft block.
struct MtpChain {
    conv: u64,
    seq: u32,
    /// Row (with logits) of the last MTP batch that produced the last draft: where its output state is read.
    row: usize,
    /// Position of the next MTP row (the one that takes the last draft).
    pos: u32,
    /// Drafts the head asked for (>= 1, at most `--draft-max-tokens` of the tail).
    k: usize,
    /// Step of the preceding token and draft rows rejected in that step (for the log).
    step: u32,
    rifiutate: u32,
    draft: Vec<i32>,
}

struct Stage {
    state_format: pb::StateFormat,
    m: Engine,
    role: Role,
    slots: Slots<SystemClock>,
    park_ttl: Duration,
    checkpoints: HashMap<u32, Checkpoint>,
    last_round: HashMap<u32, u64>,
    chain_epoch: u64,
    ctx_per_slot: u32,
    eog_ids: Vec<usize>,
    campion: HashMap<u64, SamplingParams>,
    conferme: Option<Writer>,
    upstream: Arc<Mutex<Upstream>>,
    /// Predecessor's control stream epoch (from `Hello`), stamped on outgoing `Confirmation` messages.
    epoca_ingresso: u32,
    link_ingresso: u64,
    /// Stage position in the chain (0 = unspecified).
    index: u32,
    next: Option<Forward>,
    /// Address and epoch of the outgoing link, to the successor or to the head.
    indirizzo_avanti: String,
    epoca_avanti: u32,
    avanti_fallito: bool,
    /// A thread is already reconnecting the successor.
    ricollegando: bool,
    timeout: Duration,
    tx: EventTx,
    control_budget: Arc<IngressBudget>,
    token: Option<Writer>,
    esp: Vec<RecEsperti>,
    registra_top: bool,
    thread_campiona: usize,
    top: Vec<crate::sampling::RecTop>,
    /// Conversation error test (see `OpzioniStadio::prova_errore_conv`): target and rows seen.
    prova_errore: Option<(u64, u32)>,
    prova_pilota: Option<f64>,
    max_draft_tokens: u32,
    /// Track draft contexts only for conversations whose prompt carried token IDs
    /// and whose tail supports drafting.
    mtp: HashMap<u64, MtpConv>,
    registro_mtp: Option<MtpTrace>,
    prova_viste: u32,
    formato_ingresso: Option<pb::StateFormat>,
    /// Format declared by `Open` for each conversation with a slot.
    formato_conv: HashMap<u64, pb::StateFormat>,
    timings: StageTimings,
    tempi_sporchi: bool,
    tempi_inviati: Instant,
    /// Prefill work an intermediate has accepted while its successor catches up.
    held_prefill: PrefillGate<Work>,
}

/// Minimum interval between timing snapshots sent to the head while active.
const TEMPI_OGNI: Duration = Duration::from_secs(1);

struct WorkIngress {
    budget: Arc<IngressBudget>,
    attempts: Attempts,
    n_batch: usize,
    wait: Duration,
    /// How long the prefill reader may wait for room in the budget.
    prefill_wait: Duration,
}

fn accept_streams(
    l: std::net::TcpListener, tx: EventTx, work_tx: EventTx,
    upstream: Arc<Mutex<Upstream>>, work: WorkIngress,
) {
    let data_readers = IngressBudget::new(0, MAX_DATA_READERS);
    let control_readers = IngressBudget::new(0, 4);
    network::accept(l, move |f, mut lett, mut w| {
        let epoch = lett.epoca_hello;
        match f {
            pb::Stream::Prefill | pb::Stream::Generation => {
                let Ok(reader) = data_readers.reserve(0, Duration::ZERO) else { return };
                let Ok(link) = upstream.lock().unwrap().attach(f, epoch, &w) else { return };
                if network::ack_ok(&mut w).is_err() {
                    upstream.lock().unwrap().fail(link);
                    return;
                }
                let _ = tx.send(Event::NuovoFlusso);
                let wait = if f == pb::Stream::Prefill { work.prefill_wait } else { work.wait };
                loop {
                    match lett.read_admitted(&work.budget, wait, f, work.n_batch) {
                        Ok(Some((message, permit))) => {
                            let work = QueuedWork::new(&work.attempts, &message);
                            if work_tx.send(Event::Work(link, message, permit, work)).is_err() {
                                break;
                            }
                        }
                        Ok(None) => {
                            upstream.lock().unwrap().data_eof(f, link);
                            break;
                        }
                        Err(error) => {
                            upstream.lock().unwrap().fail(link);
                            eprintln!("[stage] stream {} closed with error: {error}", network::stream_name(f));
                            break;
                        }
                    }
                }
                let _ = w.shutdown(Shutdown::Both);
                // Start the reconnect grace after this reader's queued work drains.
                let _ = work_tx.send(Event::Done(reader));
            }
            pb::Stream::Control => {
                let Ok(reader) = control_readers.reserve(0, Duration::ZERO) else { return };
                let Ok(link) = upstream.lock().unwrap().attach(f, epoch, &w) else { return };
                let _ = tx.send(Event::Control(Writer::new(w, "conferme"), link, epoch, reader));
            }
            altro => eprintln!("[stage] unexpected stream {} on this listener", network::stream_name(altro)),
        }
    });
}

impl Stage {
    fn new(m: Engine, o: &StageOptions, tx: EventTx) -> Self {
        let eog_ids = m.eog_ids();
        Self {
            m,
            role: o.role,
            state_format: o.state_format,
            slots: Slots::new(SystemClock::new(), o.scadenze),
            park_ttl: Duration::from_secs(o.park_ttl_s.into()),
            checkpoints: HashMap::new(),
            last_round: HashMap::new(),
            chain_epoch: 0,
            ctx_per_slot: o.ctx_per_slot,
            eog_ids,
            campion: HashMap::new(),
            conferme: None,
            upstream: Arc::new(Mutex::new(Upstream { downstream_epoch: 1, ..Default::default() })),
            epoca_ingresso: 0,
            link_ingresso: 0,
            index: o.index,
            next: None,
            indirizzo_avanti: String::new(),
            epoca_avanti: 1,
            avanti_fallito: false,
            ricollegando: false,
            timeout: Duration::from_secs(o.attesa_s),
            tx,
            control_budget: IngressBudget::new(network::CONTROL_INGRESS_BYTES, 128),
            token: None,
            esp: Vec::new(),
            registra_top: o.top.is_some(),
            thread_campiona: o.thread_campiona,
            top: Vec::new(),
            prova_errore: o.prova_errore_conv,
            prova_pilota: o.prova_pilota,
            max_draft_tokens: o.max_draft_tokens,
            mtp: HashMap::new(),
            registro_mtp: None,
            prova_viste: 0,
            formato_ingresso: o.formato_ingresso,
            formato_conv: HashMap::new(),
            timings: StageTimings::default(),
            tempi_sporchi: false,
            tempi_inviati: Instant::now(),
            held_prefill: PrefillGate::default(),
        }
    }

    /// Send a `Confirmation` to the predecessor on control. If the stream is absent or down, log the
    /// error to stderr. The head still detects it via `T_lavoro`, and the log keeps the reason.
    fn slot_confirmation(&self, kind: pb::AckKind, key: SlotKey, position: u32, error: &str) {
        self.relay(pb::Confirmation {
            kind: kind as i32,
            conversation_id: key.conversation,
            attempt_id: key.attempt,
            ok: kind == pb::AckKind::Open,
            error: error.to_string(),
            stage: self.index,
            slot: key.seq,
            slot_generation: key.generation,
            start_position: position,
            chain_epoch: self.chain_epoch,
            ..Default::default()
        });
    }

    fn error(&self, conv: u64, att: u32, text: String) {
        if let Some(key) = self.slots.live_key(conv, att) {
            eprintln!("[stage] conversation {conv}, attempt {att}: {text}");
            self.slot_confirmation(pb::AckKind::Error, key, 0, &text);
        }
    }

    fn send_control(&self, m: &pb::Message, wait: Duration) -> Result<(), String> {
        let upstream = self.upstream.lock().unwrap();
        if !upstream.can_drain(self.link_ingresso) {
            return Err("upstream link retired".into());
        }
        if upstream.draining {
            return Ok(());
        }
        drop(upstream);
        self.conferme.as_ref().ok_or("control stream is disconnected")?.send_with_wait(m, wait)
    }

    fn send_token(&self, token: pb::Token) -> Result<(), String> {
        let writer = self.token.as_ref().ok_or("no connection to the head")?;
        if let Err(e) = writer.send_with_wait(&msg(Body::Token(token)), FORWARD_WAIT) {
            writer.abort();
            self.upstream.lock().unwrap().downstream_lost(self.epoca_avanti);
            return Err(e);
        }
        Ok(())
    }

    /// Queue output to the successor while leaving compute time for control and slot expiry.
    /// A step that cannot be queued at once means a dead link. A prefill frame can
    /// wait behind a slow one, so only a stall as long as a write timeout fails.
    fn forward(&mut self, gen: bool, m: pb::Message) -> Result<(), String> {
        if self.role == Role::Tail {
            return Ok(());
        }
        if self.next.as_ref().map_or(true, |a| a.caduto.load(Ordering::SeqCst)) {
            self.begin_reconnect();
            return Err("reconnecting to the next stage".into());
        }
        let a = self.next.as_ref().ok_or("no downstream connection")?;
        match if gen { a.gen.send_with_wait(&m, FORWARD_WAIT) } else { send_prefill(a, &m) } {
            Ok(()) => Ok(()),
            Err(e) => {
                a.caduto.store(true, Ordering::SeqCst);
                self.begin_reconnect();
                Err(format!("send failed ({e}); reconnecting the next stage"))
            }
        }
    }

    fn forward_prefill(&mut self, m: pb::Message) -> Result<(), String> {
        self.forward(false, m)
    }

    fn forward_generation(&mut self, m: pb::Message) -> Result<(), String> {
        self.forward(true, m)
    }

    /// Reopen upstream handshakes only after the outgoing link is ready.
    fn begin_reconnect(&mut self) {
        // The head replays this work on the next link.
        self.held_prefill.clear();
        if self.ricollegando {
            return;
        }
        self.ricollegando = true;
        self.invalidate_all();
        self.upstream.lock().unwrap().downstream_lost(self.epoca_avanti);
        if let Some(old) = self.next.take() {
            let _ = old.ctl.shutdown(Shutdown::Both);
            old.prefill.abort();
            old.gen.abort();
        }
        if let Some(token) = self.token.take() {
            token.abort();
        }
        let ind = self.indirizzo_avanti.clone();
        let timeout = if self.avanti_fallito { Duration::from_secs(2) } else { self.timeout };
        eprintln!("[stage] reconnecting to {ind} in the background for up to {} s", timeout.as_secs());
        self.epoca_avanti += 1;
        let (tx, mut epoch) = (self.tx.clone(), self.epoca_avanti);
        let control_budget = self.control_budget.clone();
        let upstream = self.upstream.clone();
        upstream.lock().unwrap().downstream_epoch = epoch;
        let (role, mtp) = (self.role, self.m.ha_mtp());
        std::thread::spawn(move || {
            let r = match role {
                Role::Middle => connect_forward(&ind, timeout, &tx, &mut epoch, control_budget, upstream).map(Downstream::Forward),
                Role::Tail => network::connect_tokens(&ind, timeout, epoch, mtp).map(|(_, w)| Downstream::Token(Writer::new(w, "token"))),
            };
            let _ = tx.send(Event::Ricollegato(r, epoch));
        });
    }

    fn ricollegato(&mut self, r: Result<Downstream, String>, epoch: u32) {
        self.ricollegando = false;
        self.epoca_avanti = epoch;
        match r {
            Ok(Downstream::Forward(a)) => {
                self.upstream.lock().unwrap().ready = !a.caduto.load(Ordering::SeqCst);
                self.next = Some(a);
            }
            Ok(Downstream::Token(writer)) => {
                self.token = Some(writer);
                self.upstream.lock().unwrap().ready = true;
            }
            Err(e) => {
                self.avanti_fallito = true;
                eprintln!("[stage] outgoing link unreachable: {e}");
                return;
            }
        }
        self.avanti_fallito = false;
        eprintln!("[stage] reconnected outgoing link (epoch {epoch})");
    }

    /// Send timing snapshot to the head. Use `forza` at end of run. Otherwise send at most once per second and
    /// only after activity.
    fn send_timings(&mut self, forza: bool) {
        if !self.tempi_sporchi || (!forza && self.tempi_inviati.elapsed() < TEMPI_OGNI) {
            return;
        }
        self.tempi_sporchi = false;
        self.tempi_inviati = Instant::now();
        let role = if self.role == Role::Tail { "tail" } else { "middle" };
        let m = msg(Body::Confirmation(pb::Confirmation {
            kind: pb::AckKind::Timings as i32,
            ok: true,
            stage: self.index,
            epoch: self.epoca_ingresso,
            timings_json: self.timings.json(self.index, role).to_string(),
            ..Default::default()
        }));
        // Best effort: if control is missing, the next cumulative snapshot catches up.
        let _ = self.send_control(&m, Duration::ZERO);
    }

    /// Empty reply for a round with no computation. The head still expects a reply for the round.
    fn giro_vuoto(&mut self, p: &pb::Step) {
        let r = if self.role == Role::Tail {
            self.send_token(pb::Token { group_id: p.group_id, group_round: p.group_round, prefill: false, rows: vec![], stage: self.index, chain_epoch: p.chain_epoch })
        } else {
            self.forward_generation(msg(Body::Step(pb::Step { rows: vec![], state: vec![], ..p.clone() })))
        };
        if let Err(e) = r {
            eprintln!("[stage] could not send empty round: {e}");
        }
    }

    fn clear_memory(&mut self, seq: u32) {
        self.checkpoints.remove(&seq);
        self.m.svuota_posto(seq);
        self.m.mtp_svuota_posto(seq);
    }

    fn forget_conversation(&mut self, conversation: u64) {
        self.mtp.remove(&conversation);
        self.campion.remove(&conversation);
        self.formato_conv.remove(&conversation);
    }

    fn invalidate_all(&mut self) {
        for seq in self.slots.reset() {
            self.clear_memory(seq);
        }
        self.mtp.clear();
        self.campion.clear();
        self.formato_conv.clear();
        self.last_round.clear();
        self.chain_epoch = 0;
    }

    fn reset(&mut self, reset: pb::Reset) -> Result<(), String> {
        if reset.chain_epoch == 0 {
            return Err("invalid chain epoch".into());
        }
        if reset.chain_epoch != self.chain_epoch {
            self.invalidate_all();
            self.chain_epoch = reset.chain_epoch;
        }
        self.forward_prefill(msg(Body::Reset(reset)))
    }

    fn cache_miss(&mut self, key: SlotKey, position: u32) {
        self.slots.invalidate_open(key, position);
        self.clear_memory(key.seq);
        self.forget_conversation(key.conversation);
        self.slot_confirmation(pb::AckKind::CacheMiss, key, position, "");
    }

    fn restore(&mut self, key: SlotKey, position: u32) -> Result<(), String> {
        let checkpoint = self.checkpoints.get(&key.seq).filter(|c| c.position == position).ok_or("checkpoint unavailable")?;
        self.m.restore_checkpoint(key.seq, position, &checkpoint.recurrent)?;
        if self.m.ha_mtp() {
            let draft = checkpoint.draft.as_ref().ok_or("draft checkpoint unavailable")?;
            self.m.mtp_riavvolgi(key.seq, position)?;
            self.mtp.insert(key.conversation, MtpConv { prossima: position, pendente: draft.clone() });
        }
        Ok(())
    }

    fn open(&mut self, mut a: pb::Open) -> Result<(), String> {
        if self.chain_epoch == 0 {
            return Err("Open requires a chain epoch".into());
        }
        let key = SlotKey { seq: a.slot, generation: a.slot_generation, conversation: a.conversation_id, attempt: a.attempt_id };
        let fmt = match network::declared_format(a.state_format) {
            Ok(fmt) if self.formato_ingresso.is_none_or(|expected| expected == fmt) => fmt,
            _ => {
                self.slot_confirmation(pb::AckKind::Error, key, 0, "unexpected input state format");
                return Ok(());
            }
        };
        if !self.m.posto_valido(a.slot) || a.group_id != a.slot >> 16 || a.context_limit > self.ctx_per_slot
            || a.start_position >= a.context_limit || a.reuse_slot != (a.start_position > 0) || a.restore_checkpoint != a.reuse_slot
        {
            self.slot_confirmation(pb::AckKind::Error, key, 0, "invalid slot or context for Open");
            return Ok(());
        }
        let previous = a.reuse_slot.then_some(SlotKey {
            seq: a.slot,
            generation: a.expected_prev_slot_generation,
            conversation: a.expected_prev_conv_id,
            attempt: a.expected_prev_attempt_id,
        });
        let opening = self.slots.open_generation(key, a.start_position, previous);
        if let GenerationOpen::Ready { displaced, retired, .. } | GenerationOpen::Miss { displaced, retired } = opening {
            if let Some(id) = displaced {
                self.forget_conversation(id);
            }
            if let Some(old) = retired {
                self.clear_memory(old.seq);
                self.forget_conversation(old.conversation);
            }
        }
        match opening {
            GenerationOpen::Stale => return Ok(()),
            GenerationOpen::DuplicateMiss { position } => {
                self.slot_confirmation(pb::AckKind::CacheMiss, key, position, "");
                return Ok(());
            }
            GenerationOpen::Miss { .. } => {
                self.cache_miss(key, a.start_position);
                return Ok(());
            }
            GenerationOpen::Duplicate => {}
            GenerationOpen::Ready { reused, .. } => {
                if reused {
                    if let Err(e) = self.restore(key, a.start_position) {
                        eprintln!("[stage] restoring slot {} failed: {e}", key.seq);
                        self.cache_miss(key, a.start_position);
                        return Ok(());
                    }
                } else {
                    self.clear_memory(key.seq);
                    if self.m.ha_mtp() {
                        self.mtp.insert(key.conversation, MtpConv {
                            prossima: 0, pendente: Zeroizing::new(vec![0.0; self.m.mtp_state_width]),
                        });
                    }
                }
                self.campion.insert(key.conversation, sampling_from_open(&a.sampling.unwrap_or_default()));
                self.formato_conv.insert(key.conversation, fmt);
            }
        }
        // Only the tail can certify that every preceding stage accepted Open.
        if self.role == Role::Tail {
            self.slot_confirmation(pb::AckKind::Open, key, a.start_position, "");
        } else {
            a.state_format = self.state_format as i32;
            self.forward_prefill(msg(Body::Open(a)))?;
        }
        Ok(())
    }

    /// A `PrefillBlock` error fails only its conversation (error `Confirmation`), so the stage stays up.
    fn block(&mut self, mut b: pb::PrefillBlock) -> Result<(), String> {
        let (conv, att) = (b.conversation_id, b.attempt_id);
        let Some(key) = self.slots.live_key(conv, att).filter(|k| {
            k.seq == b.slot && k.generation == b.slot_generation && k.seq >> 16 == b.group_id
        }) else {
            return Ok(());
        };
        // Check shape before touching the slot so a malformed block cannot advance the expected position.
        if b.save_checkpoint && (self.park_ttl.is_zero() || b.last || !self.m.supports_parking()) {
            self.cache_miss(key, b.start_position.saturating_add(b.n_token));
            return Ok(());
        }
        let formato_ok = match self.formato_conv.get(&conv) {
            Some(&d) => network::check_state_format(d, b.format),
            None => Ok(()),
        };
        let state = match formato_ok.and_then(|_| validate_prefill_block(&b, self.m.n_embd, self.m.stream_count, self.m.n_batch, self.ctx_per_slot)) {
            Ok(s) => s,
            Err(e) => {
                self.error(conv, att, format!("malformed block: {e}"));
                return Ok(());
            }
        };
        match self.slots.block(conv, att, b.start_position, b.n_token) {
            WorkOutcome::Compute => {}
            WorkOutcome::Duplicate | WorkOutcome::Discarded => return Ok(()),
            e => {
                self.error(conv, att, format!("block rejected: {e:?}"));
                return Ok(());
            }
        }
        b.state = Vec::new();
        if let Err(e) = self.blocco_calcola(key, b, state) {
            self.error(conv, att, e);
        }
        Ok(())
    }

    fn blocco_calcola(&mut self, key: SlotKey, b: pb::PrefillBlock, state: Vec<f32>) -> Result<(), String> {
        let n = b.n_token as usize;
        let seq = key.seq;
        let tail = self.role == Role::Tail;
        let rows: Vec<Row> =
            (0..n).map(|i| Row { token: 0, pos: (b.start_position as usize + i) as i32, seq: seq as i32, logits: tail && b.last && i + 1 == n }).collect();
        let out = self.m.run(&rows, Some(&state))?;
        if b.save_checkpoint {
            // Save after the main and draft caches both reach the same boundary.
            if tail {
                self.mtp_blocco(&b, seq, None);
            }
            let position = b.start_position + b.n_token;
            if let Err(e) = self.save_checkpoint(key, position) {
                eprintln!("[stage] saving checkpoint for slot {seq} failed: {e}");
                self.cache_miss(key, position);
                return Ok(());
            }
        }
        match (self.role, out) {
            (Role::Middle, Some(s)) => {
                let block = network::with_prefill_state(b, &s, self.m.n_embd, self.m.stream_count, self.state_format);
                self.forward_prefill(msg(Body::Block(block)))?;
            }
            (Role::Tail, None) => {
                if b.last {
                    let params = *self.campion.get(&b.conversation_id).ok_or("unknown sampling mode")?;
                    let masked = crate::sampling::apply_eog_mask(self.m.logits(n - 1)?, params.ignore_eos, &self.eog_ids);
                    let (mut t, mut lp) = campiona_tagli(&masked, params.temperature, params.root_seed, b.first_token_step, params.cutoffs)?;
                    if let Some(f) = self.prova_pilota {
                        if let Some(alt) = crate::sampling::pilota(&masked, t, params.root_seed, b.first_token_step, f, 0) {
                            t = alt;
                            lp = crate::sampling::logprob(&masked, alt);
                        }
                    }
                    if self.registra_top {
                        let t20 = crate::sampling::top_k(self.m.logits(n - 1)?, TOP_K);
                        self.top.push(crate::sampling::RecTop { c: b.conversation_id, s: b.first_token_step, t: t20 });
                    }
                    // Put the verified prompt rows into the draft context. On the final block
                    // also use the first sampled token to propose its continuation.
                    let draft = self.mtp_blocco(&b, seq, Some(t as i32));
                    let tok = pb::Token {
                        group_id: b.group_id,
                        group_round: 0,
                        prefill: true,
                        rows: vec![pb::TokenRow { conversation_id: b.conversation_id, attempt_id: b.attempt_id, conversation_step: b.first_token_step, token: t as i32, logprob: lp, draft, slot_generation: key.generation }],
                        stage: self.index,
                        chain_epoch: self.chain_epoch,
                    };
                    self.send_token(tok)?;
                } else if !b.save_checkpoint {
                    self.mtp_blocco(&b, seq, None);
                }
            }
            _ => return Err("engine output does not match the stage role; check the layer range".into()),
        }
        Ok(())
    }

    fn save_checkpoint(&mut self, key: SlotKey, position: u32) -> Result<(), String> {
        let draft = if self.m.ha_mtp() {
            let st = self.mtp.get(&key.conversation).filter(|s| s.prossima == position).ok_or("draft checkpoint unavailable")?;
            Some(st.pendente.clone())
        } else {
            None
        };
        self.checkpoints.remove(&key.seq);
        let recurrent = self.m.save_checkpoint(key.seq)?;
        eprintln!("[stage] checkpoint slot={} position={position} bytes={}", key.seq,
            recurrent.len() + draft.as_ref().map_or(0, |s| s.len() * std::mem::size_of::<f32>()));
        self.checkpoints.insert(key.seq, Checkpoint { position, recurrent, draft });
        Ok(())
    }

    /// One `Step` with rows from different conversations. A rejected row or failed computation
    /// fails only the affected conversations. Always reply to the round, even if empty.
    fn step(&mut self, p: pb::Step) -> Result<(), String> {
        // A duplicated round must never look like a speculative rewind.
        if p.chain_epoch == 0 || p.chain_epoch != self.chain_epoch || (p.group_id as usize) >= self.m.groups()
            || self.last_round.get(&p.group_id).is_some_and(|&r| r >= p.group_round)
        {
            return Ok(());
        }
        self.last_round.insert(p.group_id, p.group_round);
        let n_embd = self.m.n_embd;
        let state = match validate_step(&p, n_embd, self.m.stream_count, self.m.n_batch) {
            Ok(s) => s,
            Err(e) => {
                for r in &p.rows {
                    if self.slots.live_key(r.conversation_id, r.attempt_id).is_some_and(|k| k.seq == r.slot && k.generation == r.slot_generation) {
                        self.error(r.conversation_id, r.attempt_id, format!("malformed step: {e}"));
                    }
                }
                self.giro_vuoto(&p);
                return Ok(());
            }
        };
        let mut tenute = Vec::new();
        // Draft rewinds: (row index, position to start clearing from memory).
        let mut riavvolgi: Vec<(usize, u32)> = Vec::new();
        let rewind_cap = effective_rewind_cap(self.max_draft_tokens);
        for (i, r) in p.rows.iter().enumerate() {
            if !self.slots.live_key(r.conversation_id, r.attempt_id).is_some_and(|k| {
                k.seq == r.slot && k.generation == r.slot_generation && k.seq >> 16 == p.group_id
            }) {
                continue;
            }
            if let Some((bersaglio, n)) = self.prova_errore {
                if r.conversation_id == bersaglio {
                    self.prova_viste += 1;
                    if self.prova_viste == n {
                        self.error(r.conversation_id, r.attempt_id, "injected fault (--test-conv-error)".into());
                        continue;
                    }
                }
            }
            if let Some(&d) = self.formato_conv.get(&r.conversation_id) {
                if let Err(e) = network::check_state_format(d, p.format) {
                    self.error(r.conversation_id, r.attempt_id, e);
                    continue;
                }
            }
            if r.position >= self.ctx_per_slot {
                self.error(r.conversation_id, r.attempt_id, format!("position {} exceeds the slot context ({})", r.position, self.ctx_per_slot));
                continue;
            }
            let (esito, riavv) = self.slots.passo_bozza(r.conversation_id, r.attempt_id, r.position, rewind_cap);
            match esito {
                WorkOutcome::Compute => {
                    if let Some(pos) = riavv {
                        riavvolgi.push((i, pos));
                    }
                    tenute.push(i)
                }
                WorkOutcome::Duplicate | WorkOutcome::Discarded => {}
                e => self.error(r.conversation_id, r.attempt_id, format!("step rejected: {e:?}")),
            }
        }
        if tenute.is_empty() {
            self.giro_vuoto(&p);
            return Ok(());
        }
        let mut ingresso = Vec::with_capacity(tenute.len() * n_embd);
        let mut rows = Vec::new();
        let mut kept = Vec::new();
        let tail = self.role == Role::Tail;
        // If a rewind failed for a conversation, drop all its rows in this step.
        let mut fallite: Vec<u64> = Vec::new();
        for &i in &tenute {
            let r = &p.rows[i];
            if fallite.contains(&r.conversation_id) {
                continue;
            }
            let Some(seq) = self.slots.slot(r.conversation_id).map(|x| x.1) else {
                self.error(r.conversation_id, r.attempt_id, "slot disappeared".into());
                continue;
            };
            if let Some(&(_, pos)) = riavvolgi.iter().find(|(k, _)| *k == i) {
                // Discard the suffix the tail rejected before computing its replacement.
                if let Err(e) = self.m.riavvolgi(seq, pos) {
                    self.error(r.conversation_id, r.attempt_id, e);
                    fallite.push(r.conversation_id);
                    continue;
                }
            }
            ingresso.extend_from_slice(&state[i * n_embd..(i + 1) * n_embd]);
            rows.push(Row { token: 0, pos: r.position as i32, seq: seq as i32, logits: tail });
            kept.push(*r);
        }
        if kept.is_empty() {
            self.giro_vuoto(&p);
            return Ok(());
        }
        let out = match self.m.run(&rows, Some(&ingresso)) {
            Ok(o) => o,
            Err(e) => {
                // Batch computation failed for all its conversations. Each recovers independently.
                for r in &kept {
                    self.error(r.conversation_id, r.attempt_id, format!("decode failed: {e}"));
                }
                self.giro_vuoto(&p);
                return Ok(());
            }
        };
        for (row, layer, mut e) in self.m.prendi_esperti() {
            e.sort_unstable();
            self.esp.push(RecEsperti { c: kept[row].conversation_id, s: kept[row].conversation_step, l: layer, e });
        }
        match (self.role, out) {
            (Role::Middle, Some(s)) => {
                let m = msg(Body::Step(pb::Step {
                    group_id: p.group_id,
                    group_round: p.group_round,
                    chain_epoch: p.chain_epoch,
                    rows: kept.clone(),
                    n_embd: n_embd as u32,
                    format: self.state_format as i32,
                    state: encode_state(&s, n_embd, self.m.stream_count, self.state_format),
                    stream_count: network::declared_stream_count(self.state_format, self.m.stream_count),
                }));
                if let Err(e) = self.forward_generation(m) {
                    for r in &kept {
                        self.error(r.conversation_id, r.attempt_id, format!("could not forward step: {e}"));
                    }
                }
            }
            (Role::Tail, None) => {
                let out_righe = self.sample_step(&kept);
                let invio = self.send_token(pb::Token {
                    group_id: p.group_id, group_round: p.group_round, prefill: false, rows: out_righe, stage: self.index, chain_epoch: p.chain_epoch,
                });
                if let Err(e) = invio {
                    for r in &kept {
                        self.error(r.conversation_id, r.attempt_id, format!("could not send tokens: {e}"));
                    }
                }
            }
            _ => {
                for r in &kept {
                    self.error(r.conversation_id, r.attempt_id, "engine output does not match the stage role; check the layer range".into());
                }
            }
        }
        Ok(())
    }

    fn ignore_eos(&self, conv: u64) -> bool {
        self.campion.get(&conv).is_some_and(|s| s.ignore_eos)
    }

    fn is_eog_stop(&self, conv: u64, token: i32) -> bool {
        !self.ignore_eos(conv) && self.m.e_eog(token)
    }

    /// Sample step rows: collect all logits, sample in parallel (`--sampling-threads`,
    /// bit-identical to sequential), then build tokens. A row error (unknown
    /// sampling settings, null logits) fails only that conversation.
    fn sample_step(&mut self, kept: &[pb::StepRow]) -> Vec<pb::TokenRow> {
        let mut idx: Vec<usize> = Vec::with_capacity(kept.len());
        let mut row_errors: Vec<(usize, String)> = Vec::new();
        let mut params = Vec::with_capacity(kept.len());
        let mut tagli = Vec::with_capacity(kept.len());
        let mut masked_rows: Vec<std::borrow::Cow<'_, [f32]>> = Vec::with_capacity(kept.len());
        for (j, r) in kept.iter().enumerate() {
            let sp = match self.campion.get(&r.conversation_id) {
                Some(&sp) => sp,
                None => {
                    row_errors.push((j, "unknown sampling mode".into()));
                    continue;
                }
            };
            match self.m.logits(j) {
                Ok(l) => {
                    idx.push(j);
                    params.push((sp.temperature, sp.root_seed, r.conversation_step));
                    tagli.push(sp.cutoffs);
                    masked_rows.push(crate::sampling::apply_eog_mask(l, sp.ignore_eos, &self.eog_ids));
                }
                Err(e) => row_errors.push((j, e)),
            }
        }
        let rows: Vec<&[f32]> = masked_rows.iter().map(|r| r.as_ref()).collect();
        let th = crate::sampling::thread_effettivi(self.thread_campiona, rows.len());
        let mut ris = crate::sampling::campiona_righe_tagli(&rows, &params, &tagli, th);
        if let Some(f) = self.prova_pilota {
            for ((r, l), p) in ris.iter_mut().zip(&rows).zip(&params) {
                if let Ok((t, lp)) = r {
                    if let Some(alt) = crate::sampling::pilota(l, *t, p.1, p.2, f, 0) {
                        *t = alt;
                        *lp = crate::sampling::logprob(l, alt);
                    }
                }
            }
        }
        // Result per batch row (None = row error already in `row_errors`, or row not sampled).
        let mut per_riga: Vec<Option<(usize, f32)>> = vec![None; kept.len()];
        for (&j, r) in idx.iter().zip(ris.drain(..)) {
            match r {
                Ok(x) => per_riga[j] = Some(x),
                Err(e) => row_errors.push((j, e)),
            }
        }
        // Compare samples with the following rows' input tokens and keep the
        // matching prefix. A discarded draft must not publish a token, a row
        // error, or a top-probability entry.
        let mut accettate = vec![false; kept.len()];
        // Keep accepted row ranges for updating each conversation's draft context.
        let mut gruppi_acc: Vec<(usize, usize, usize)> = Vec::new();
        let chiavi: Vec<(u64, u32, u32)> = kept.iter().map(|r| (r.conversation_id, r.conversation_step, r.position)).collect();
        let mut j = 0;
        while j < kept.len() {
            let gl = if self.max_draft_tokens > 0 {
                crate::draft::group_length(&chiavi, j)
            } else {
                1
            };
            // Shorten the group at the first row without a token (error).
            let valide = (0..gl).take_while(|&i| per_riga[j + i].is_some()).count();
            let n = if valide == 0 {
                1 
            } else {
                let campionati: Vec<i32> = (0..valide).map(|i| per_riga[j + i].unwrap().0 as i32).collect();
                let ingressi: Vec<i32> = (0..valide).map(|i| kept[j + i].draft_token).collect();
                let conv_id = kept[j].conversation_id;
                let ignore_eos = self.ignore_eos(conv_id);
                crate::draft::accepted_rows(&campionati, &ingressi, |t| !ignore_eos && self.m.e_eog(t))
            };
            for i in 0..n {
                accettate[j + i] = true;
            }
            gruppi_acc.push((j, n, gl));
            // Ignore errors on discarded draft rows.
            row_errors.retain(|(k, _)| !(*k >= j + n && *k < j + gl));
            j += gl;
        }
        let mut top_nuovi = Vec::new();
        if self.registra_top {
            for (&j, l) in idx.iter().zip(&rows) {
                if accettate[j] && per_riga[j].is_some() {
                    top_nuovi.push(crate::sampling::RecTop { c: kept[j].conversation_id, s: kept[j].conversation_step, t: crate::sampling::top_k(l, TOP_K) });
                }
            }
        }
        drop(rows);
        self.top.extend(top_nuovi);
        for (j, e) in row_errors {
            let r = &kept[j];
            self.error(r.conversation_id, r.attempt_id, e);
        }
        // Update draft context with accepted rows and propose a continuation from
        // each conversation's last surviving sample.
        let bozze = self.mtp_passo(kept, &gruppi_acc, &per_riga);
        (0..kept.len())
            .filter(|&j| accettate[j])
            .filter_map(|j| {
                let (t, lp) = per_riga[j]?;
                let r = &kept[j];
                let draft = bozze.iter().find(|(k, _)| *k == j).map(|(_, d)| d.clone()).unwrap_or_default();
                Some(pb::TokenRow { conversation_id: r.conversation_id, attempt_id: r.attempt_id, conversation_step: r.conversation_step, token: t as i32, logprob: lp, draft, slot_generation: r.slot_generation })
            })
            .collect()
    }

    /// A cache gap, failed MTP batch or out-of-vocabulary token stops the tail's drafts for this
    /// conversation. Log the reason and keep the conversation running, since drafts are optional.
    fn mtp_spegni(&mut self, conv: u64, seq: u32, reason: &str) {
        if self.mtp.remove(&conv).is_some() {
            self.m.mtp_svuota_posto(seq);
            if let Some(checkpoint) = self.checkpoints.get_mut(&seq) {
                checkpoint.draft = None;
            }
            eprintln!("[stage] disabled MTP drafting for conversation {conv}: {reason}");
        }
    }

    /// Prefill draft context with each input token and the preceding main
    /// hidden state. The first row of a block uses the state saved from the
    /// previous block. On the final block, append the sampled token with the
    /// final prompt state and request logits for its continuation. Return up
    /// to the requested depth, or an empty draft if the prompt omitted token
    /// IDs or drafting is unavailable.
    fn mtp_blocco(&mut self, b: &pb::PrefillBlock, seq: u32, primo: Option<i32>) -> Vec<i32> {
        let conv = b.conversation_id;
        if !self.mtp.contains_key(&conv) {
            return Vec::new();
        }
        if b.token.is_empty() {
            self.mtp.remove(&conv);
            return Vec::new();
        }
        match self.mtp_blocco_calcola(b, seq, primo) {
            Ok(d) => d,
            Err(e) => {
                self.mtp_spegni(conv, seq, &e);
                Vec::new()
            }
        }
    }

    fn mtp_blocco_calcola(&mut self, b: &pb::PrefillBlock, seq: u32, primo: Option<i32>) -> Result<Vec<i32>, String> {
        let (conv, n, n_h, p0) = (b.conversation_id, b.n_token as usize, self.m.mtp_state_width, b.start_position);
        let st = self.mtp.get(&conv).ok_or("cache MTP sparita")?;
        if piano_mtp(st.prossima, p0) != MtpPlan::Aggiungi {
            return Err(format!("block at position {p0} with the MTP cache at {}", st.prossima));
        }
        if b.token.len() != n || b.token.iter().any(|&t| t < 0 || t as usize >= self.m.n_vocab) {
            return Err("block token IDs are missing or outside the vocabulary".into());
        }
        // The draft batch sees one state per input row, starting with the saved
        // state and ending with the state for the sampled token.
        let mut stati = Vec::with_capacity((n + 1) * n_h);
        stati.extend_from_slice(&st.pendente);
        for i in 0..n {
            stati.extend_from_slice(self.m.mtp_state(i)?);
        }
        let mut rows: Vec<MtpRow> = (0..n).map(|i| MtpRow { token: b.token[i], pos: (p0 as usize + i) as i32, seq: seq as i32, logits: false }).collect();
        let primo = primo.filter(|&t| !self.is_eog_stop(conv, t) && p0 + (n as u32) < self.ctx_per_slot);
        if let Some(t) = primo {
            rows.push(MtpRow { token: t, pos: (p0 as usize + n) as i32, seq: seq as i32, logits: true });
        }
        self.m.run_mtp(&rows, &stati[..rows.len() * n_h])?;
        let done = p0 + rows.len() as u32;
        let mut draft = Vec::new();
        let mut trial = 0;
        if let Some(t) = primo {
            let l = self.m.mtp_logits(n)?;
            // The proposal follows the first sample, so the tail checks it one step later.
            let d = draft_token(self.campion.get(&conv), l, b.first_token_step + 1, &self.eog_ids)?;
            if let Some(r) = &mut self.registro_mtp {
                r.write(conv, b.first_token_step, t, d, 0, 0, l);
            }
            let mut catene = [MtpChain { conv, seq, row: n, pos: done, k: self.profondita(b.draft_count), step: b.first_token_step, rifiutate: 0, draft: vec![d] }];
            self.mtp_catena(&mut catene);
            draft = std::mem::take(&mut catene[0].draft);
            trial = draft.len().saturating_sub(1) as u32;
        }
        // Deeper proposals occupy tentative cache positions beyond fine. The
        // next verified step truncates them.
        let st = self.mtp.get_mut(&conv).ok_or("cache MTP sparita")?;
        st.prossima = done + trial;
        st.pendente = Zeroizing::new(stati[n * n_h..].to_vec());
        Ok(draft)
    }

    /// Clamp the requested depth to at least one and the tail's configured maximum.
    fn profondita(&self, request: u32) -> usize {
        (request.max(1) as usize).min(self.max_draft_tokens.max(1) as usize)
    }

    /// Extend the surviving drafts one depth at a time. A batch at each depth
    /// includes one row for every conversation that can still extend. Stop a
    /// sequence at the requested depth, an end marker, or the context limit.
    /// Write these positions speculatively so the next verified batch can
    /// replace them. If a batch fails, disable further drafts for its rows
    /// and keep any proposals already produced.
    fn mtp_catena(&mut self, catene: &mut [MtpChain]) {
        let k_max = catene.iter().map(|c| c.k).max().unwrap_or(1);
        for prof in 2..=k_max {
            let mut rows: Vec<MtpRow> = Vec::new();
            let mut stati: Vec<f32> = Vec::new();
            let mut scelte: Vec<usize> = Vec::new();
            for (i, c) in catene.iter().enumerate() {
                let Some(&ultima) = c.draft.last() else { continue };
                if c.draft.len() != prof - 1 || c.draft.len() >= c.k || self.is_eog_stop(c.conv, ultima) || c.pos >= self.ctx_per_slot {
                    continue;
                }
                if ultima < 0 || ultima as usize >= self.m.n_vocab {
                    continue;
                }
                match self.m.mtp_stato_uscita(c.row) {
                    Ok(h) => stati.extend_from_slice(h),
                    Err(_) => continue,
                }
                rows.push(MtpRow { token: ultima, pos: c.pos as i32, seq: c.seq as i32, logits: true });
                scelte.push(i);
            }
            if rows.is_empty() {
                break;
            }
            if let Err(e) = self.m.run_mtp(&rows, &stati) {
                for &i in &scelte {
                    let (conv, seq) = (catene[i].conv, catene[i].seq);
                    self.mtp_spegni(conv, seq, &e);
                    catene[i].k = 0;
                }
                break;
            }
            for (r, &i) in scelte.iter().enumerate() {
                let c = &mut catene[i];
                // The proposal at depth `prof` is checked that many steps after `c.step`.
                let drawn = self.m.mtp_logits(r).and_then(|l| Ok((draft_token(self.campion.get(&c.conv), l, c.step + prof as u32, &self.eog_ids)?, l)));
                match drawn {
                    Ok((d, l)) => {
                        if let Some(reg) = &mut self.registro_mtp {
                            reg.write(c.conv, c.step, rows[r].token, d, c.rifiutate, prof as u32 - 1, l);
                        }
                        c.draft.push(d);
                        c.row = r;
                        c.pos += 1;
                    }
                    Err(e) => {
                        let (conv, seq) = (c.conv, c.seq);
                        c.k = 0;
                        self.mtp_spegni(conv, seq, &e);
                    }
                }
            }
        }
    }

    /// Update draft context during generation using only the accepted prefix of
    /// each conversation. Row i supplies the hidden state for its sampled
    /// token at the following position. Rewind overlapping cached rows before
    /// appending verified ones. Request logits on each conversation's last
    /// accepted row, then extend to its requested depth. Return the row index
    /// and proposals so the reply attaches them to the correct sample.
    fn mtp_passo(&mut self, kept: &[pb::StepRow], groups: &[(usize, usize, usize)], per_riga: &[Option<(usize, f32)>]) -> Vec<(usize, Vec<i32>)> {
        if self.mtp.is_empty() || !self.m.ha_mtp() {
            return Vec::new();
        }
        let n_h = self.m.mtp_state_width;
        let mut rows: Vec<MtpRow> = Vec::new();
        let mut stati: Vec<f32> = Vec::new();
        // Per-conversation draft metadata, indexed by the row supplying continuation logits.
        let mut attese: Vec<(u64, u32, usize, usize, u32, u32, usize)> = Vec::new();
        for &(j, n, gl) in groups {
            let conv = kept[j].conversation_id;
            let Some(prossima) = self.mtp.get(&conv).map(|s| s.prossima) else { continue };
            let Some(seq) = self.slots.slot(conv).map(|p| p.1) else { continue };
            let campionati: Option<Vec<i32>> = (0..n).map(|i| per_riga[j + i].map(|x| x.0 as i32)).collect();
            let Some(campionati) = campionati else {
                self.mtp_spegni(conv, seq, "row has no token");
                continue;
            };
            // Stop drafting after the last sample while retaining the saved prefix.
            let pos0 = kept[j].position + 1;
            if self.is_eog_stop(conv, campionati[n - 1]) || pos0 + n as u32 > self.ctx_per_slot {
                self.mtp.remove(&conv);
                continue;
            }
            match piano_mtp(prossima, pos0) {
                MtpPlan::Aggiungi => {}
                MtpPlan::Riavvolgi(p) => {
                    if let Err(e) = self.m.mtp_riavvolgi(seq, p) {
                        self.mtp_spegni(conv, seq, &e);
                        continue;
                    }
                }
                MtpPlan::Buco => {
                    self.mtp_spegni(conv, seq, &format!("row at position {} with the MTP cache at {prossima}", pos0 - 1));
                    continue;
                }
            }
            let mut ok = true;
            for (i, &t) in campionati.iter().enumerate() {
                match self.m.mtp_state(j + i) {
                    Ok(h) => stati.extend_from_slice(h),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
                rows.push(MtpRow { token: t, pos: (pos0 as usize + i) as i32, seq: seq as i32, logits: i + 1 == n });
            }
            if !ok {
                // Remove queued rows for this conversation before decoding the batch.
                rows.retain(|r| r.seq != seq as i32);
                stati.truncate(rows.len() * n_h);
                self.mtp_spegni(conv, seq, "missing row state");
                continue;
            }
            attese.push((conv, seq, j + n - 1, rows.len() - 1, pos0 + n as u32, (gl - n) as u32, self.profondita(kept[j].draft_count)));
        }
        if rows.is_empty() {
            return Vec::new();
        }
        if let Err(e) = self.m.run_mtp(&rows, &stati) {
            for &(conv, seq, ..) in &attese {
                self.mtp_spegni(conv, seq, &e);
            }
            return Vec::new();
        }
        let mut catene: Vec<MtpChain> = Vec::with_capacity(attese.len());
        let mut ultime: Vec<usize> = Vec::with_capacity(attese.len());
        for (conv, seq, ultima, riga_mtp, done, rifiutate, k) in attese {
            if let Some(st) = self.mtp.get_mut(&conv) {
                st.prossima = done;
            }
            let step = kept[ultima].conversation_step;
            let drawn = self.m.mtp_logits(riga_mtp).and_then(|l| Ok((draft_token(self.campion.get(&conv), l, step + 1, &self.eog_ids)?, l)));
            match drawn {
                Ok((d, l)) => {
                    if let Some(r) = &mut self.registro_mtp {
                        r.write(conv, step, rows[riga_mtp].token, d, rifiutate, 0, l);
                    }
                    catene.push(MtpChain { conv, seq, row: riga_mtp, pos: done, k, step, rifiutate, draft: vec![d] });
                    ultime.push(ultima);
                }
                Err(e) => self.mtp_spegni(conv, seq, &e),
            }
        }
        self.mtp_catena(&mut catene);
        let mut bozze = Vec::with_capacity(catene.len());
        for (c, ultima) in catene.into_iter().zip(ultime) {
            // Include tentative positions in the cache boundary so the next step can rewind them.
            if let Some(st) = self.mtp.get_mut(&c.conv) {
                st.prossima += c.draft.len().saturating_sub(1) as u32;
            }
            bozze.push((ultima, c.draft));
        }
        bozze
    }

    fn close(&mut self, c: pb::Close) -> Result<(), String> {
        let key = SlotKey { seq: c.slot, generation: c.slot_generation, conversation: c.conversation_id, attempt: c.attempt_id };
        let park = if c.keep_parked && !self.park_ttl.is_zero() {
            self.checkpoints.get(&key.seq)
                .filter(|checkpoint| !self.m.ha_mtp() || checkpoint.draft.is_some())
                .map(|checkpoint| (checkpoint.position, self.park_ttl))
        } else {
            None
        };
        if self.slots.close_generation(key, park) {
            self.forget_conversation(key.conversation);
            if park.is_none() {
                self.clear_memory(key.seq);
            }
        }
        // Even if this stage already retired the slot, its successors need the Close.
        self.forward_prefill(msg(Body::Close(c)))
    }

    fn evento(&mut self, m: pb::Message) -> Result<(), String> {
        match m.body {
            Some(Body::Open(a)) => self.open(a),
            Some(Body::Block(b)) => self.block(b),
            Some(Body::Step(p)) => self.step(p),
            Some(Body::Close(c)) => self.close(c),
            Some(Body::Reset(reset)) => self.reset(reset),
            _ => Ok(()),
        }
    }

    /// Without a successor link, forwarding fails at once, so there is nothing to wait for.
    fn prefill_room(&self) -> bool {
        self.next.as_ref().map_or(true, |a| a.prefill.has_prefill_room())
    }

    /// Return work to run now. An intermediate keeps prefill work while its successor is behind.
    fn admit_work(&mut self, work: Work) -> Option<Work> {
        if self.role != Role::Middle {
            return Some(work);
        }
        let generation = work.0.body.as_ref().is_some_and(network::on_generation_stream);
        let room = self.prefill_room();
        self.held_prefill.offer(generation, work, room)
    }

    /// Run the oldest held prefill work if the successor has room. All held work
    /// comes from the current link: once that link is retired, drop it to free
    /// its ingress permits.
    fn release_prefill(&mut self, attesa: &mut Duration) {
        if self.held_prefill.is_empty() {
            return;
        }
        if !self.upstream.lock().unwrap().can_drain(self.link_ingresso) {
            self.held_prefill.clear();
            return;
        }
        let room = self.prefill_room();
        if let Some(work) = self.held_prefill.release(room) {
            self.run_work(work, attesa);
        }
    }

    /// Compute one message. `attesa` is the time waited since the previous one.
    fn run_work(&mut self, (m, _permit, _work): Work, attesa: &mut Duration) {
        let t0 = Instant::now();
        let rows = match &m.body {
            Some(Body::Step(p)) => p.rows.len() as u32,
            _ => 0,
        };
        if let Err(e) = self.evento(m) {
            // Forwarding retires the link and starts reconnecting so the
            // predecessor can recover without losing the stage process.
            eprintln!("[stage] work forwarding failed: {e}");
        }
        if rows > 0 {
            self.timings.step(rows, *attesa, t0);
        } else {
            self.timings.lavoro(t0);
        }
        self.tempi_sporchi = true;
        *attesa = Duration::ZERO;
    }

    fn relay(&self, mut c: pb::Confirmation) {
        c.epoch = self.epoca_ingresso;
        let (conv, att, da) = (c.conversation_id, c.attempt_id, c.stage);
        let wait = if c.kind == pb::AckKind::Timings as i32 { Duration::ZERO } else { FORWARD_WAIT };
        if let Err(e) = self.send_control(&msg(Body::Confirmation(c)), wait) {
            if !wait.is_zero() {
                self.upstream.lock().unwrap().control_failed(self.link_ingresso);
            }
            eprintln!("[stage] could not forward Confirmation from stage {da} for conversation {conv}, attempt {att}: {e}");
        }
    }
}

/// Bytes and events of an intermediate's ingress budget that stay out of reach
/// of prefill. Prefill gets three quarters of a small budget, up to a fixed cap.
fn prefill_spare(ingress_bytes: usize) -> (usize, usize) {
    let share = (ingress_bytes / 4 * 3).min(HELD_PREFILL_BYTES);
    (ingress_bytes - share, MAX_DATA_EVENTS / 4)
}

pub fn run(m: Engine, o: &StageOptions) -> Result<(), String> {
    match o.role {
        Role::Tail if !m.tail => return Err("tail must include the final layer".into()),
        Role::Middle if m.tail || m.head => return Err("a middle stage must exclude the first and final layers".into()),
        _ => {}
    }
    let released = Arc::new(AtomicBool::new(false));
    if o.stop_on_stdin_eof {
        let released = released.clone();
        let compute = std::thread::current();
        std::thread::spawn(move || {
            // The agent closes the lifetime pipe when it releases this stage.
            let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
            released.store(true, Ordering::Release);
            compute.unpark();
        });
    }
    let listener = network::listen(&o.listen)?;
    let (tx, rx) = EventTx::channel();
    let (work_tx, work_rx) = EventTx::channel();
    let ingress_bytes = o.ingress_max_mib.checked_mul(1 << 20).filter(|&bytes| bytes > 0).ok_or("invalid --ingress-max-mib")?;
    // Only an intermediate holds prefill work, and then its reader must wait as long as a slow successor takes.
    let (spare, prefill_wait) = match o.role {
        Role::Middle => (prefill_spare(ingress_bytes), Writer::queue_timeout()),
        Role::Tail => ((0, 0), INGRESS_WAIT),
    };
    let budget = IngressBudget::with_prefill_spare(ingress_bytes, MAX_DATA_EVENTS, spare);
    let attempts = Attempts::default();
    let mut s = Stage::new(m, o, tx.clone());
    let timeout = s.timeout;

    let address = match o.role {
        Role::Middle => {
            let address = o.next.as_ref().ok_or("middle stage requires --next")?;
            let forward = connect_forward(address, timeout, &tx, &mut s.epoca_avanti, s.control_budget.clone(), s.upstream.clone())?;
            s.upstream.lock().unwrap().ready = !forward.caduto.load(Ordering::SeqCst);
            s.next = Some(forward);
            address
        }
        Role::Tail => {
            let address = o.testa_token.as_ref().ok_or("tail requires --head-token")?;
            // Advertise draft support during the token handshake so the head can reject
            // a tail that cannot provide the configured draft source.
            let (_l, w) = network::connect_tokens(address, timeout, s.epoca_avanti, s.m.ha_mtp())?;
            s.token = Some(Writer::new(w, "token"));
            s.upstream.lock().unwrap().ready = true;
            address
        }
    };
    s.indirizzo_avanti = address.clone();
    if s.m.ha_mtp() && o.role != Role::Tail {
        return Err("--mtp requires the tail".into());
    }
    s.registro_mtp = match (&o.registro_mtp, s.m.ha_mtp()) {
        (Some(p), true) => Some(MtpTrace::open(p, s.m.n_vocab)?),
        (Some(_), false) => return Err("--log-mtp requires the tail with --mtp".into()),
        (None, _) => None,
    };
    let reader_upstream = s.upstream.clone();
    let ingress = WorkIngress { budget, attempts: attempts.clone(), n_batch: s.m.n_batch, wait: INGRESS_WAIT, prefill_wait };
    std::thread::spawn(move || accept_streams(listener, tx, work_tx, reader_upstream, ingress));

    eprintln!("[stage] {:?} layer [{}, {}) ready on {}", o.role, s.m.layer_start, s.m.layer_end, o.listen);
    if s.m.ha_mtp() {
        eprintln!("[stage] MTP block loaded; drafting requires prompt token IDs from the head");
    }
    // Open prefill/generation streams from the predecessor, and when the last one closed after seeing any.
    let (mut vivi, mut visti, mut senza_flussi_da): (i64, u64, Option<Instant>) = (0, 0, None);
    let grazia = Duration::from_secs(o.grazia_s);
    let mut last_expiry = Instant::now();
    let mut last_reconnect = Instant::now();
    // Wait since the last work message, including the wait for the next step.
    let mut attesa_acc = Duration::ZERO;
    let esito: Result<(), String> = loop {
        if released.load(Ordering::Acquire) {
            break Ok(());
        }
        let t_att = Instant::now();
        let next_event = || rx.try_recv().or_else(|_| work_rx.try_recv()).ok();
        // Writers do not wake compute when they drain, so poll while work is held.
        let ready = !s.held_prefill.is_empty() && s.prefill_room();
        let pause = Duration::from_millis(if s.held_prefill.is_empty() { 100 } else { 10 });
        let r = next_event().or_else(|| {
            if !ready {
                std::thread::park_timeout(pause);
            }
            next_event()
        });
        crate::timings::aggiungi(crate::timings::Fase::Attesa, t_att.elapsed());
        attesa_acc += t_att.elapsed();
        match r {
            Some(Event::Control(sc, link, epoch, _permit)) => {
                if s.upstream.lock().unwrap().active(link) {
                    let previous = s.link_ingresso;
                    s.link_ingresso = link;
                    s.epoca_ingresso = epoch;
                    if previous != 0 && previous != link {
                        s.held_prefill.clear();
                        s.invalidate_all();
                    }
                    // Install the epoch before the writer can acknowledge it to the predecessor.
                    let ack = msg(Body::Ack(pb::HelloAck { ok: true, error: String::new() }));
                    if sc.send_with_wait(&ack, Duration::ZERO).is_ok() {
                        s.conferme = Some(sc);
                    } else {
                        s.upstream.lock().unwrap().control_failed(link);
                    }
                }
            }
            Some(Event::NuovoFlusso) => {
                vivi += 1;
                visti += 1;
                senza_flussi_da = None;
            }
            Some(Event::AvantiCaduto(ep)) => {
                if s.next.as_ref().is_some_and(|a| a.epoch == ep) {
                    eprintln!("[stage] next stage closed its control stream");
                    s.begin_reconnect();
                }
            }
            Some(Event::Ricollegato(r, ep)) => {
                if r.is_ok() && senza_flussi_da.is_some() {
                    senza_flussi_da = Some(Instant::now());
                }
                s.ricollegato(r, ep);
            }
            Some(Event::Confirmation(ep, c, _permit)) => {
                if s.next.as_ref().is_some_and(|a| a.epoch == ep && !a.caduto.load(Ordering::SeqCst)) {
                    s.relay(c);
                }
            }
            Some(Event::Work(link, m, permit, work)) => {
                if s.link_ingresso != link || !s.upstream.lock().unwrap().can_drain(link) {
                    drop((permit, work));
                } else if let Some(work) = s.admit_work((m, permit, work)) {
                    s.run_work(work, &mut attesa_acc);
                }
            }
            Some(Event::Done(_reader)) => {
                vivi -= 1;
                if vivi <= 0 && visti >= 2 {
                    senza_flussi_da.get_or_insert_with(Instant::now);
                }
            }
            None if attesa_acc >= Duration::from_millis(500) => s.send_timings(true),
            None => {}
        }
        let token_lost = s.token.as_ref().is_some_and(|writer| writer.failed() || !s.upstream.lock().unwrap().ready);
        if token_lost || s.next.as_ref().is_some_and(|a| a.caduto.load(Ordering::SeqCst) || a.prefill.failed() || a.gen.failed()) {
            s.begin_reconnect();
        }
        if s.avanti_fallito && last_reconnect.elapsed() >= Duration::from_millis(200) {
            s.begin_reconnect();
            last_reconnect = Instant::now();
        }
        if s.conferme.as_ref().is_some_and(Writer::failed) {
            s.upstream.lock().unwrap().control_failed(s.link_ingresso);
            s.conferme = None;
        }
        s.release_prefill(&mut attesa_acc);
        // The reconnect grace starts only after held work has drained.
        if !s.held_prefill.is_empty() && senza_flussi_da.is_some() {
            senza_flussi_da = Some(Instant::now());
        }
        s.send_timings(false);
        let grace = if s.ricollegando || s.avanti_fallito { grazia.max(timeout) } else { grazia };
        if senza_flussi_da.is_some_and(|t| t.elapsed() >= grace) {
            break Ok(());
        }
        if last_expiry.elapsed() < Duration::from_millis(100) {
            continue;
        }
        last_expiry = Instant::now();
        for seq in s.slots.expire_parked() {
            s.clear_memory(seq);
        }
        let expired = {
            let pending = attempts.lock().unwrap();
            s.slots.expire_except(|id, attempt, generation| pending.contains_key(&(id, attempt, generation)))
        };
        s.slots.pulisci();
        for sc in expired {
            let key = SlotKey {
                seq: sc.liberato.seq, generation: sc.generation, conversation: sc.conversation_id, attempt: sc.liberato.tentativo,
            };
            s.clear_memory(key.seq);
            s.forget_conversation(key.conversation);
            s.slot_confirmation(pb::AckKind::Error, key, 0, "slot expired");
        }
    };
    s.invalidate_all();
    if let Some(p) = &o.experts {
        match experts::write(p, &s.esp) {
            Ok(()) => eprintln!("[stage] wrote {} expert trace rows to {p} ({} batches with missing rows)", s.esp.len(), s.m.esperti_persi),
            Err(e) => eprintln!("[stage] could not write the expert trace: {e}"),
        }
    }
    if let Some(p) = &o.top {
        match crate::sampling::scrivi_top(p, &s.top) {
            Ok(()) => eprintln!("[stage] wrote {} top-{TOP_K} trace rows to {p}", s.top.len()),
            Err(e) => eprintln!("[stage] could not write the top token trace: {e}"),
        }
    }
    if let Some(r) = &mut s.registro_mtp {
        use std::io::Write;
        match r.f.flush() {
            Ok(()) => eprintln!("[stage] wrote {} MTP drafts to {}", r.n, o.registro_mtp.as_deref().unwrap_or("")),
            Err(e) => eprintln!("[stage] could not write the MTP trace: {e}"),
        }
    }
    eprintln!("[stage] timings {}", crate::timings::istantanea());
    s.tempi_sporchi = true;
    s.send_timings(true);
    eprintln!(
        "[stage] timings-stadio {}",
        s.timings.json(s.index, if s.role == Role::Tail { "tail" } else { "middle" })
    );
    if let Some(a) = s.next.take() {
        let _ = a.ctl.shutdown(Shutdown::Both);
        a.prefill.terminate();
        a.gen.terminate();
    }
    if let Some(t) = s.token.take() {
        t.terminate();
    }
    if let Some(c) = s.conferme.take() {
        c.terminate();
    }
    esito
}

/// Pick a draft token from the draft block's logits for the step that will
/// check it. A sampled conversation draws with the cutoffs, seed and step of
/// that check, so the two distributions see the same noise and agree as often
/// as they overlap. Greedy and unknown conversations take the maximum.
fn draft_token(sampling: Option<&SamplingParams>, logits: &[f32], step: u32, eog_ids: &[usize]) -> Result<i32, String> {
    crate::sampling::select_draft_token(sampling, logits, step, eog_ids)
}

/// Conversation sampling as declared by `Open`: temperature, root seed, cutoffs (0 = no cutoff), and EOG masking.
fn sampling_from_open(c: &pb::Sampling) -> SamplingParams {
    SamplingParams {
        temperature: c.temperature,
        root_seed: c.root_seed,
        cutoffs: Tagli { top_p: c.top_p, top_k: c.top_k },
        ignore_eos: c.ignore_eos,
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn held_prefill_share_is_capped() {
        let share = |bytes: usize| bytes - prefill_spare(bytes).0;
        assert_eq!(share(40 << 20), 30 << 20);
        assert_eq!(share(512 << 20), HELD_PREFILL_BYTES);
        assert_eq!(share(4096 << 20), 64 << 20);
        // The largest frame, with its decoded copies, still fits the share.
        assert!(3 * publicompute_proto::wire::MAX_FRAME_SIZE < HELD_PREFILL_BYTES);
        assert_eq!(prefill_spare(512 << 20).1, MAX_DATA_EVENTS / 4);
    }

    #[test]
    fn draft_checkpoint_survives_end_of_generation_and_context_limit() {
        let Ok(model) = std::env::var("PUBLICOMPUTE_Q35_MTP_GGUF") else {
            eprintln!("SKIP: set PUBLICOMPUTE_Q35_MTP_GGUF to a Qwen fixture with a draft block");
            return;
        };
        let context = 64;
        let format = pb::StateFormat::Fp32Le;
        let engine = Engine::load(&crate::engine::EngineOptions {
            model,
            shards: Vec::new(),
            layer_start: 1,
            layer_end: -1,
            ngl: 0,
            threads: 1,
            slots: 1,
            groups: 1,
            ctx_per_slot: context,
            n_batch: 8,
            experts: false,
            max_draft_tokens: 1,
            mtp: true,
            mtp_model: None,
            cache: Default::default(),
            offload_experts_cpu: Default::default(),
            moe_cache: Default::default(),
            all_logits: false,
        }).unwrap();
        let tokens = 0..engine.n_vocab as i32;
        let eog = tokens.clone().find(|&t| engine.e_eog(t)).unwrap();
        let token = tokens.into_iter().find(|&t| !engine.e_eog(t)).unwrap();
        let (tx, _rx) = EventTx::channel();
        let mut stage = Stage::new(engine, &StageOptions {
            role: Role::Tail,
            listen: String::new(),
            next: None,
            testa_token: None,
            scadenze: Deadlines::default(),
            park_ttl_s: 900,
            stop_on_stdin_eof: false,
            slots: 1,
            ctx_per_slot: context,
            attesa_s: 1,
            grazia_s: 1,
            ingress_max_mib: 1,
            experts: None,
            top: None,
            thread_campiona: 1,
            prova_errore_conv: None,
            prova_pilota: None,
            max_draft_tokens: 1,
            registro_mtp: None,
            state_format: format,
            index: 2,
            formato_ingresso: Some(format),
        }, tx);
        stage.reset(pb::Reset { chain_epoch: 1 }).unwrap();

        let open = |stage: &mut Stage, conversation: u64, start_position, previous| {
            stage.open(pb::Open {
                conversation_id: conversation,
                attempt_id: 1,
                slot_generation: conversation,
                context_limit: context,
                state_format: format as i32,
                start_position,
                reuse_slot: start_position > 0,
                restore_checkpoint: start_position > 0,
                expected_prev_slot_generation: previous,
                expected_prev_conv_id: previous,
                expected_prev_attempt_id: u32::from(previous > 0),
                ..Default::default()
            }).unwrap();
        };
        let checkpoint = |stage: &mut Stage, conversation, start_position| {
            let block = pb::PrefillBlock {
                conversation_id: conversation,
                attempt_id: 1,
                slot_generation: conversation,
                start_position,
                n_token: 1,
                token: vec![token],
                save_checkpoint: true,
                ..Default::default()
            };
            let state = vec![0.25; stage.m.n_embd];
            stage.block(network::with_prefill_state(block, &state, stage.m.n_embd, stage.m.stream_count, format)).unwrap();
            assert_eq!(stage.mtp[&conversation].prossima, start_position + 1);
            assert!(stage.checkpoints[&0].draft.is_some());
        };
        let close = |stage: &mut Stage, conversation| {
            stage.close(pb::Close {
                conversation_id: conversation,
                attempt_id: 1,
                slot_generation: conversation,
                keep_parked: true,
                ..Default::default()
            }).unwrap();
        };

        open(&mut stage, 1, 0, 0);
        for (conversation, position, sampled) in [(1, 1, eog), (2, context - 1, token)] {
            let start = conversation as u32 - 1;
            checkpoint(&mut stage, conversation, start);
            let row = pb::StepRow { conversation_id: conversation, position, ..Default::default() };
            assert!(stage.mtp_passo(&[row], &[(0, 1, 1)], &[Some((sampled as usize, 0.0))]).is_empty());
            assert!(!stage.mtp.contains_key(&conversation));
            close(&mut stage, conversation);
            assert_eq!(stage.checkpoints[&0].position, start + 1);
            open(&mut stage, conversation + 1, start + 1, conversation);
            assert_eq!(stage.mtp[&(conversation + 1)].prossima, start + 1);
        }

        stage.mtp_spegni(3, 0, "test draft cache clear");
        assert!(stage.checkpoints[&0].draft.is_none());
        close(&mut stage, 3);
        assert!(stage.checkpoints.is_empty());
        open(&mut stage, 4, 2, 3);
        assert_eq!(stage.slots.live_key(4, 1), None);
    }

    /// The tail uses the cutoffs declared by Open. A top_k of one forces
    /// the top token even at a nonzero temperature.
    #[test]
    fn tail_reads_sampling_cutoffs_from_open() {
        use prost::Message;
        let open = pb::Open { sampling: Some(pb::Sampling { temperature: 1.5, root_seed: 9, top_p: 0.0, top_k: 1, ignore_eos: false }), ..Default::default() };
        let letto = pb::Open::decode(open.encode_to_vec().as_slice()).unwrap();
        let params = sampling_from_open(&letto.sampling.unwrap());
        let (temp, seed, tagli) = (params.temperature, params.root_seed, params.cutoffs);
        assert_eq!(tagli, Tagli { top_p: 0.0, top_k: 1 });
        let l: Vec<f32> = (0..64).map(|i| ((i * 37 % 64) as f32) * 0.1).collect();
        let am = crate::sampling::argmax(&l);
        for step in 0..100u32 {
            assert_eq!(campiona_tagli(&l, temp, seed, step, tagli).unwrap().0, am);
        }
        // With cutoffs absent, seeded sampling uses the full distribution.
        let vecchio = pb::Sampling { temperature: 1.5, root_seed: 9, ..Default::default() };
        let params2 = sampling_from_open(&vecchio);
        let (t2, s2, tg2) = (params2.temperature, params2.root_seed, params2.cutoffs);
        assert!(!params2.ignore_eos);
        assert!(tg2.nessuno());
        for step in 0..50u32 {
            assert_eq!(campiona_tagli(&l, t2, s2, step, tg2).unwrap(), crate::sampling::sampling(&l, 1.5, 9, step).unwrap());
        }
    }

    /// A draft block that is close to the main model agrees with it more often
    /// when both draw with the same noise than when it proposes its maximum.
    #[test]
    fn shared_noise_drafts_agree_more_than_greedy_drafts() {
        const VOCAB: usize = 400;
        const STEPS: u32 = 3000;
        let mut state = 17u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        for tagli in [Tagli::default(), Tagli { top_p: 0.9, top_k: 0 }] {
            let sampling = SamplingParams { temperature: 0.7f32, root_seed: 41u64, cutoffs: tagli, ignore_eos: false };
            let (mut shared, mut greedy) = (0, 0);
            for step in 0..STEPS {
                // A few plausible tokens above a low tail, and a draft block
                // whose logits are a noisy copy of the model's.
                let main: Vec<f32> = (0..VOCAB).map(|i| if i % 50 == 0 { unit() * 3.0 + 6.0 } else { unit() * 2.0 - 4.0 }).collect();
                let draft: Vec<f32> = main.iter().map(|&v| v + (unit() - 0.5) * 0.6).collect();
                let verified = campiona_tagli(&main, sampling.temperature, sampling.root_seed, step, tagli).unwrap().0 as i32;
                shared += u32::from(draft_token(Some(&sampling), &draft, step, &[]).unwrap() == verified);
                greedy += u32::from(draft_token(None, &draft, step, &[]).unwrap() == verified);
            }
            let rate = |hits: u32| hits as f64 / STEPS as f64 * 100.0;
            println!("{tagli:?}: shared noise {shared}/{STEPS} ({:.3}%), greedy {greedy}/{STEPS} ({:.3}%), gain {:.3} points",
                rate(shared), rate(greedy), rate(shared) - rate(greedy));
            assert!(rate(shared) >= rate(greedy) + 10.0, "{tagli:?}: {} vs {}", rate(shared), rate(greedy));
        }
    }

    /// Each proposal must be drawn with the seed step of the row that will
    /// check it: depth d after the token of step s is checked at step s + d.
    /// Read the steps back from the draft trace, which holds the logits.
    #[test]
    fn drafts_use_the_step_that_verifies_them() {
        let Ok(model) = std::env::var("PUBLICOMPUTE_Q35_MTP_GGUF") else {
            eprintln!("SKIP: set PUBLICOMPUTE_Q35_MTP_GGUF to a Qwen fixture with a draft block");
            return;
        };
        const DEPTH: u32 = 3;
        let format = pb::StateFormat::Fp32Le;
        let engine = Engine::load(&crate::engine::EngineOptions {
            model,
            shards: Vec::new(),
            layer_start: 1,
            layer_end: -1,
            ngl: 0,
            threads: 1,
            slots: 1,
            groups: 1,
            ctx_per_slot: 64,
            n_batch: 8,
            experts: false,
            max_draft_tokens: DEPTH,
            mtp: true,
            mtp_model: None,
            cache: Default::default(),
            offload_experts_cpu: Default::default(),
            moe_cache: Default::default(),
            all_logits: false,
        }).unwrap();
        let (n_vocab, n_embd, streams) = (engine.n_vocab, engine.n_embd, engine.stream_count);
        let token = (0..n_vocab as i32).find(|&t| !engine.e_eog(t)).unwrap();
        let (tx, _rx) = EventTx::channel();
        let mut stage = Stage::new(engine, &StageOptions {
            role: Role::Tail,
            listen: String::new(),
            next: None,
            testa_token: None,
            scadenze: Deadlines::default(),
            park_ttl_s: 0,
            stop_on_stdin_eof: false,
            slots: 1,
            ctx_per_slot: 64,
            attesa_s: 1,
            grazia_s: 1,
            ingress_max_mib: 1,
            experts: None,
            top: None,
            thread_campiona: 1,
            prova_errore_conv: None,
            prova_pilota: None,
            max_draft_tokens: DEPTH,
            registro_mtp: None,
            state_format: format,
            index: 2,
            formato_ingresso: Some(format),
        }, tx);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("drafts.bin");
        stage.registro_mtp = Some(MtpTrace::open(path.to_str().unwrap(), n_vocab).unwrap());
        stage.reset(pb::Reset { chain_epoch: 1 }).unwrap();
        let sampling = pb::Sampling { temperature: 0.7, root_seed: 23, top_p: 0.95, top_k: 0, ignore_eos: false };
        stage.open(pb::Open {
            conversation_id: 1,
            attempt_id: 1,
            slot_generation: 1,
            context_limit: 64,
            state_format: format as i32,
            sampling: Some(sampling),
            ..Default::default()
        }).unwrap();

        // The first prompt block, then generation rounds of one verified row each.
        let first_step = 5;
        let block = pb::PrefillBlock {
            conversation_id: 1,
            attempt_id: 1,
            slot_generation: 1,
            n_token: 1,
            token: vec![token],
            last: true,
            first_token_step: first_step,
            draft_count: DEPTH,
            ..Default::default()
        };
        stage.block(network::with_prefill_state(block, &vec![0.25; n_embd], n_embd, streams, format)).unwrap();
        for round in 1..=12u32 {
            let row = pb::StepRow { conversation_id: 1, attempt_id: 1, position: round, conversation_step: first_step + round, draft_count: DEPTH, slot_generation: 1, ..Default::default() };
            stage.m.run(&[Row { token: 0, pos: round as i32, seq: 0, logits: true }], Some(&vec![0.25; n_embd])).unwrap();
            let drafts = stage.mtp_passo(&[row], &[(0, 1, 1)], &[Some((token as usize, 0.0))]);
            assert!(!drafts.is_empty(), "round {round} produced no draft");
        }
        drop(stage.registro_mtp.take());

        let trace = std::fs::read(&path).unwrap();
        let word = |at: usize| u32::from_le_bytes(trace[at..at + 4].try_into().unwrap());
        let tagli = Tagli { top_p: 0.95, top_k: 0 };
        let (mut at, mut records, mut off_by_one, mut deepest) = (8, 0, 0, 0);
        while at < trace.len() {
            let (step, drafted, depth) = (word(at + 8), word(at + 16) as i32, word(at + 20) >> 24);
            let logits: Vec<f32> = (0..n_vocab).map(|i| f32::from_bits(word(at + 24 + 4 * i))).collect();
            let draw = |s: u32| campiona_tagli(&logits, 0.7, 23, s, tagli).unwrap().0 as i32;
            assert_eq!(drafted, draw(step + depth + 1), "step {step}, depth {}", depth + 1);
            off_by_one += u32::from(drafted != draw(step + depth));
            records += 1;
            deepest = deepest.max(depth + 1);
            at += 24 + 4 * n_vocab;
        }
        assert_eq!(deepest, DEPTH, "{records} records");
        assert!(off_by_one > 0, "the fixture cannot tell one step from the next ({records} records)");
    }

    #[test]
    fn greedy_drafts_take_the_maximum() {
        let logits = [0.0f32, 3.0, 3.0, 1.0];
        let greedy = SamplingParams { temperature: 0.0, root_seed: 9, cutoffs: Tagli::default(), ignore_eos: false };
        let sampled = SamplingParams { temperature: 0.7, root_seed: 9, cutoffs: Tagli::default(), ignore_eos: false };
        assert_eq!(draft_token(None, &logits, 4, &[]).unwrap(), 1);
        assert_eq!(draft_token(Some(&greedy), &logits, 4, &[]).unwrap(), 1);
        assert!(draft_token(Some(&sampled), &[f32::NAN; 4], 4, &[]).is_err());
    }

    #[test]
    fn saturated_reader_closes_control_while_work_is_still_queued() {
        check_data_loss(false);
    }

    #[test]
    fn data_eof_retires_control_and_preserves_queued_work() {
        check_data_loss(true);
    }

    fn check_data_loss(eof: bool) {
        let listener = network::listen("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let (tx, rx) = EventTx::channel();
        let (work_tx, work_rx) = EventTx::channel();
        let upstream = Arc::new(Mutex::new(Upstream { ready: true, ..Default::default() }));
        let ingress = WorkIngress {
            budget: IngressBudget::new(1024, 1),
            attempts: Attempts::default(),
            n_batch: 4,
            wait: Duration::from_millis(20),
            prefill_wait: Duration::from_millis(20),
        };
        let reader_upstream = upstream.clone();
        std::thread::spawn(move || accept_streams(listener, tx, work_tx, reader_upstream, ingress));

        let timeout = Duration::from_secs(2);
        let (_read, mut prefill) = network::connect(&address, pb::Stream::Prefill, timeout, 1).unwrap();
        let _generation = network::connect(&address, pb::Stream::Generation, timeout, 1).unwrap();
        let mut control = TcpStream::connect(&address).unwrap();
        network::write_sync(&mut control, &msg(Body::Hello(pb::Hello {
            protocol_major: network::WIRE_VERSION.0,
            protocol_minor: network::WIRE_VERSION.1,
            stream: pb::Stream::Control as i32,
            epoch: 1,
            mtp: false,
        }))).unwrap();
        loop {
            if let Event::Control(writer, link, _, _) = rx.recv_timeout(timeout).unwrap() {
                writer.send_with_wait(&msg(Body::Ack(pb::HelloAck { ok: true, error: String::new() })), Duration::ZERO).unwrap();
                let raw = control.try_clone().unwrap();
                let mut reader = network::Reader::new(control);
                raw.set_read_timeout(Some(timeout)).unwrap();
                assert!(matches!(reader.read().unwrap().unwrap().body, Some(Body::Ack(_))));

                let open = msg(Body::Open(pb::Open { conversation_id: 1, attempt_id: 1, ..Default::default() }));
                network::write_sync(&mut prefill, &open).unwrap();
                if eof {
                    prefill.shutdown(Shutdown::Write).unwrap();
                } else {
                    network::write_sync(&mut prefill, &open).unwrap();
                }
                assert!(reader.read().unwrap().is_none());
                {
                    let upstream = upstream.lock().unwrap();
                    assert!(!upstream.active(link));
                    assert_eq!(upstream.can_drain(link), eof);
                }
                assert!(matches!(work_rx.try_recv().unwrap(), Event::Work(_, _, _, _)));
                if eof {
                    assert!(matches!(work_rx.recv_timeout(timeout).unwrap(), Event::Done(_)));
                }
                break;
            }
        }
    }

    #[test]
    fn reconnect_retries_all_streams_after_a_partial_handshake() {
        let listener = network::listen("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let peer = std::thread::spawn(move || {
            let mut upstream = Upstream { ready: true, ..Default::default() };
            let accept = || network::read_hello(listener.accept().unwrap().0).unwrap();
            let (stream, reader, mut socket) = accept();
            assert_eq!(stream, pb::Stream::Prefill);
            let old = upstream.attach(stream, reader.epoca_hello, &socket).unwrap();
            network::ack_ok(&mut socket).unwrap();

            let (stream, reader, socket) = accept();
            assert_eq!(stream, pb::Stream::Generation);
            assert_eq!(reader.epoca_hello, 1);
            upstream.fail(old);
            socket.shutdown(Shutdown::Both).unwrap();

            for expected in [pb::Stream::Prefill, pb::Stream::Generation, pb::Stream::Control] {
                let (stream, reader, mut socket) = accept();
                assert_eq!(stream, expected);
                assert_eq!(reader.epoca_hello, 2);
                assert_ne!(upstream.attach(stream, reader.epoca_hello, &socket).unwrap(), old);
                network::ack_ok(&mut socket).unwrap();
            }
        });
        let mut epoch = 1;
        let _streams = network::connect_forward(&address, Duration::from_secs(2), &mut epoch).unwrap();
        assert_eq!(epoch, 2);
        peer.join().unwrap();
    }

    #[test]
    fn retired_data_stream_cannot_close_new_control_stream() {
        let listener = network::listen("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let peer = TcpStream::connect(address).unwrap();
        let (control, _) = listener.accept().unwrap();
        let mut upstream = Upstream { ready: true, downstream_epoch: 7, ..Default::default() };
        let old = upstream.attach(pb::Stream::Prefill, 2, &control).unwrap();
        upstream.data_eof(pb::Stream::Prefill, old);
        let new = upstream.attach(pb::Stream::Prefill, 1, &control).unwrap();
        upstream.attach(pb::Stream::Control, 1, &control).unwrap();
        assert_ne!(old, new);
        upstream.data_eof(pb::Stream::Prefill, old);
        upstream.fail(old);
        upstream.downstream_lost(6);
        assert!(upstream.active(new));
        upstream.downstream_lost(7);
        assert!(!upstream.active(new));
        peer.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        assert_eq!(std::io::Read::read(&mut &peer, &mut [0]).unwrap(), 0);
        assert!(upstream.attach(pb::Stream::Prefill, 2, &control).is_err());
    }
}
