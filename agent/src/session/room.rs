//! `ROOM_E2E_V1` turn handler: key exchange, prompt upload, sealed decode, verified slot release.

use super::{framed, lease_complete, FrameReader, LeaseCounters, Phase, Progress};
use crate::{network::unix_seconds, stages::{OutgoingLink, RoomHead, RoomRequest, Stages}};
use anyhow::{bail, ensure, Context, Result};
use publicompute_proto::{
    common::{SlotReport, SlotTaken},
    node::{work_stream_coordinator_message as wc, work_stream_node_message as wb,
        RoomEnd, RoomInput, RoomReady, RoomRecord, Usage, WorkStreamCoordinatorMessage as WcMsg, WorkStreamNodeMessage, WorkStreamOpen},
    room::{self, ErrorCode, HeadSession, ResponseSealer},
    service as pb,
};
use std::{sync::{atomic::{AtomicBool, Ordering}, Arc, Mutex}, time::{Duration, SystemTime, UNIX_EPOCH}};
use tokio::{sync::{oneshot, watch}, time::{self, Instant}};

pub(super) const MAX_ROOM_LEASES: usize = 16;
const WRITE_TIMEOUT: Duration = Duration::from_secs(2);
const OPEN_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_FRAGMENT: usize = 32 << 10;
const LEASE_TTL: Duration = Duration::from_secs(60);

pub(super) struct RoomControl {
    stopped: watch::Sender<bool>,
    expires: watch::Sender<Instant>,
    stage_released: Arc<AtomicBool>,
    pub end_before: u64,
}

pub(super) struct RoomWatch {
    stopped: watch::Receiver<bool>,
    expires: watch::Receiver<Instant>,
}

impl RoomControl {
    pub fn new(expiry: Option<&prost_types::Timestamp>, end_before: u64) -> (Self, RoomWatch) {
        let (stop, stopped) = watch::channel(false);
        let (renew, expires) = watch::channel(Instant::now());
        let control = Self { stopped: stop, expires: renew, stage_released: Arc::new(AtomicBool::new(false)), end_before };
        control.renew(expiry);
        (control, RoomWatch { stopped, expires })
    }

    pub fn renew(&self, expiry: Option<&prost_types::Timestamp>) {
        let expiry = expiry.and_then(|ts| SystemTime::try_from(*ts).ok()).unwrap_or(UNIX_EPOCH);
        let end = UNIX_EPOCH + Duration::from_secs(self.end_before);
        let remaining = expiry.min(end).duration_since(SystemTime::now()).unwrap_or_default();
        self.expires.send_replace(Instant::now() + remaining.min(LEASE_TTL));
    }

    pub fn cancel(&self) {
        self.stopped.send_replace(true);
    }

    pub fn mark_stage_released(&self) {
        self.stage_released.store(true, Ordering::Release);
    }

    pub fn stage_released(&self) -> bool {
        self.stage_released.load(Ordering::Acquire)
    }

    pub fn expired(&self) -> bool {
        *self.expires.borrow() <= Instant::now()
    }

    pub fn cancelled(&self) -> bool {
        *self.stopped.borrow()
    }
}

impl RoomWatch {
    async fn stop(&mut self, stages: &Stages, head: &RoomHead) {
        let mut check = time::interval(Duration::from_millis(100));
        loop {
            let expiry = *self.expires.borrow_and_update();
            tokio::select! {
                biased;
                _ = self.stopped.wait_for(|stop| *stop) => return,
                _ = time::sleep_until(expiry) => return,
                renewed = self.expires.changed() => if renewed.is_err() { return },
                _ = check.tick() => if !stages.room_is_current(head, unix_seconds()) { return },
            }
        }
    }
}

#[derive(Debug)]
pub(super) struct RoomCancelled(pub Option<SlotReport>);

impl std::fmt::Display for RoomCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("room turn cancelled")
    }
}

impl std::error::Error for RoomCancelled {}

#[derive(Default)]
struct RoomWork {
    pending: Option<RoomRequest>,
    report: Option<SlotReport>,
    invalid_slot: bool,
}

impl RoomWork {
    // Cancel and await `Done` before returning; failure triggers chain isolation by the caller.
    async fn stop(&mut self, head: &RoomHead) -> Result<()> {
        if let Some(mut pending) = self.pending.take() {
            let done = pending.stop().await?;
            self.report = check_report(head, pending.latest_slot(), done.slot_report)?;
        }
        ensure!(!self.invalid_slot, "room slot release could not be verified");
        Ok(())
    }
}

pub(super) async fn run(
    conn: quinn::Connection,
    stages: &Stages,
    head: RoomHead,
    confirmed: oneshot::Receiver<()>,
    mut expiry: RoomWatch,
    progress: &Progress,
    counters: &Mutex<LeaseCounters>,
) -> Result<(u64, Duration)> {
    let mut work = RoomWork::default();
    let result = tokio::select! {
        biased;
        _ = expiry.stop(stages, &head) => Err(anyhow::anyhow!("room lease stopped")),
        result = exchange(&conn, stages, &head, confirmed, progress, counters, &mut work) => result,
    };
    if result.is_err() {
        // If the pipe cannot confirm stop, the session isolates the chain instead of reporting a reusable slot.
        work.stop(&head).await?;
        return Err(RoomCancelled(work.report).into());
    }
    result
}

async fn exchange(
    conn: &quinn::Connection,
    stages: &Stages,
    head: &RoomHead,
    confirmed: oneshot::Receiver<()>,
    progress: &Progress,
    counters: &Mutex<LeaseCounters>,
    work: &mut RoomWork,
) -> Result<(u64, Duration)> {
    time::timeout(OPEN_TIMEOUT, confirmed).await??;
    let (send, recv) = time::timeout(OPEN_TIMEOUT, conn.open_bi()).await??;
    let mut writer = framed::ChatWriter::new(send);
    let mut reader = FrameReader::room(recv);
    let lease_id = &head.grant.lease_id;
    write(&mut writer, wb::Body::Open(WorkStreamOpen { lease_id: lease_id.clone() })).await?;
    let (hello, keys) = stages.room_hello(head, unix_seconds())?;
    write(&mut writer, wb::Body::RoomReady(RoomReady { head_key: hello.head_key.to_vec(), head_signature: hello.head_signature.to_vec() })).await?;
    let remaining = Duration::from_secs(head.grant.start_before.saturating_sub(unix_seconds()));
    let (prompt, mut sealer) = time::timeout(remaining, read_input(&mut reader, keys)).await??;
    ensure!(stages.room_is_current(head, unix_seconds()), "room head assignment changed");
    let started = Instant::now();
    // RAII guard: throttle background downloads/seeding for the duration of active generation.
    let _activity = stages.begin_activity();
    let result = tokio::select! {
        biased;
        message = command(&mut reader) => {
            if matches!(message?, wc::Body::CancelRequest(cancel) if cancel.request_id.is_empty()) {
                bail!("room turn cancelled");
            }
            bail!("unexpected room work command");
        }
        result = generate(head, prompt, &mut sealer, &mut writer, progress, work) => result?,
    };
    progress.set_phase(Phase::Finishing);
    let count = u64::from(result.usage.as_ref().map_or(0, |usage| usage.completion_tokens));
    write(&mut writer, wb::Body::RoomEnd(result)).await?;
    writer.write_with_timeout(&lease_complete(lease_id), WRITE_TIMEOUT).await?;
    writer.finish()?;
    let mut counters = counters.lock().unwrap();
    counters.requests = 1;
    counters.tokens = count;
    counters.completing = true;
    Ok((count, started.elapsed()))
}

async fn command(reader: &mut FrameReader) -> Result<wc::Body> {
    reader.read::<WcMsg>().await?.and_then(|message| message.body).context("room stream closed or empty message")
}

async fn write(writer: &mut framed::ChatWriter, body: wb::Body) -> Result<()> {
    writer.write_with_timeout(&WorkStreamNodeMessage { body: Some(body) }, WRITE_TIMEOUT).await
}

async fn read_input(reader: &mut FrameReader, keys: HeadSession) -> Result<(std::result::Result<room::Prompt, ErrorCode>, ResponseSealer)> {
    let mut input = Input::default();
    loop {
        match command(reader).await? {
            wc::Body::RoomInput(fragment) => {
                if input.append(fragment)? {
                    return Ok(keys.open_request(&input.bytes, unix_seconds())?);
                }
            }
            wc::Body::CancelRequest(cancel) if cancel.request_id.is_empty() => bail!("room turn cancelled"),
            _ => bail!("unexpected room upload command"),
        }
    }
}

#[derive(Default)]
struct Input {
    bytes: Vec<u8>,
    total: usize,
}

impl Input {
    fn append(&mut self, fragment: RoomInput) -> Result<bool> {
        let total = fragment.total as usize;
        let overhead = room::HEADER_LEN + room::TAG_LEN;
        ensure!((overhead..=room::MAX_REQUEST_LEN + overhead).contains(&total)
            && fragment.offset as usize == self.bytes.len() && !fragment.data.is_empty()
            && fragment.data.len() <= MAX_FRAGMENT && self.bytes.len() + fragment.data.len() <= total,
            "invalid room fragment");
        if self.total == 0 {
            self.total = total;
            self.bytes.reserve_exact(total);
        }
        ensure!(self.total == total, "room upload size changed");
        self.bytes.extend_from_slice(&fragment.data);
        Ok(self.bytes.len() == total)
    }
}

async fn generate(
    head: &RoomHead,
    prompt: std::result::Result<room::Prompt, ErrorCode>,
    sealer: &mut ResponseSealer,
    writer: &mut framed::ChatWriter,
    progress: &Progress,
    work: &mut RoomWork,
) -> Result<RoomEnd> {
    let prompt = match prompt {
        Ok(prompt) if prompt.messages.iter().any(|message| message.role == room::Role::User && !message.content.trim().is_empty()) => prompt,
        _ => return error_end(sealer, ErrorCode::InvalidRequest, None),
    };
    let id = head.link.nuovo_id();
    let messages = prompt.messages.into_iter().map(|message| pb::Message {
        role: match message.role {
            room::Role::System | room::Role::Developer => "system",
            room::Role::User => "user",
            room::Role::Assistant => "assistant",
        }.into(),
        text: message.content,
    }).collect();
    let request = pb::Request {
        id, messages, max_tokens: prompt.max_tokens,
        sampling: Some(pb::Sampling {
            temperature: prompt.temperature,
            seed: rand::random(),
            top_p: prompt.top_p,
            top_k: prompt.top_k,
            ignore_eos: false,
        }),
        stop: prompt.stop,
        class: pb::Class::Interactive as i32,
        owner_key: head.affinity_owner().to_vec(),
        member_seat: head.grant.class == room::Class::Seat,
        member_key: head.member_key().to_vec(),
        ..Default::default()
    };
    work.pending = Some(head.link.request_room(request)?);
    let pending = work.pending.as_mut().unwrap();
    pending.wait_sent().await?;
    progress.set_phase(Phase::Prefill);
    progress.tick();
    let mut slot = None;
    let mut tokens = 0u32;
    while let Some(event) = pending.responses.recv().await {
        match event {
            OutgoingLink::Admission(taken) => {
                ensure!(head.valid_slot(taken.slot) && taken.generation > slot.map_or(0, |previous: SlotTaken| previous.generation), "invalid room slot admission");
                slot = Some(taken);
                progress.tick();
                write(writer, wb::Body::SlotTaken(taken)).await?;
            }
            OutgoingLink::Token(token) => {
                ensure!(slot.is_some() && tokens < prompt.max_tokens, "unexpected room token");
                tokens += 1;
                progress.set_phase(Phase::Decode);
                progress.tick();
                write_text(writer, sealer, &token.text).await?;
            }
            OutgoingLink::Done(_) => bail!("unexpected room completion route"),
        }
    }
    ensure!(!pending.responses.saturated(), "room output queue saturated");
    let done = pending.done().await?;
    let latest_slot = pending.latest_slot();
    work.pending = None;
    let report = match check_report(head, latest_slot, done.slot_report) {
        Ok(report) => report,
        Err(error) => {
            work.invalid_slot = true;
            return Err(error);
        }
    };
    work.report = report;
    let finish = match done.reason.as_str() {
        "eog" | "stop" => room::FinishReason::Stop,
        "max_token" => room::FinishReason::Length,
        "cancelled" | "output_stalled" => bail!("room generation stopped"),
        "error" => {
            let code = match done.error.as_str() {
                "context_length_exceeded" => ErrorCode::ContextTooLong,
                "invalid_request" => ErrorCode::InvalidRequest,
                "capacity_unavailable" => ErrorCode::CapacityUnavailable,
                "out_of_memory" => ErrorCode::OutOfMemory,
                _ => ErrorCode::EngineError,
            };
            return error_end(sealer, code, report);
        }
        _ => return error_end(sealer, ErrorCode::EngineError, report),
    };
    let usage = done.usage.context("missing room usage")?;
    ensure!(report.is_some() && report == check_report(head, slot, report)?
        && tokens > 0 && usage.prompt_tokens > 0
        && usage.generated_tokens == tokens && usage.cached_prompt_tokens <= usage.prompt_tokens
        && (usage.cached_prompt_tokens == 0 || !head.affinity_owner().is_empty())
        && usage.prompt_tokens.checked_add(tokens).is_some_and(|total| total <= head.grant.ctx_per_slot), "invalid room usage");
    write_text(writer, sealer, &done.remaining_text).await?;
    let usage = Usage { prompt_tokens: usage.prompt_tokens, completion_tokens: tokens, cached_prompt_tokens: usage.cached_prompt_tokens };
    let record = sealer.finish(finish, room::Usage { prompt_tokens: usage.prompt_tokens, completion_tokens: tokens, cached_tokens: usage.cached_prompt_tokens })?;
    Ok(RoomEnd { record, success: true, slot_report: report, usage: Some(usage) })
}

async fn write_text(writer: &mut framed::ChatWriter, sealer: &mut ResponseSealer, text: &str) -> Result<()> {
    for record in sealer.delta(text)? {
        write(writer, wb::Body::RoomRecord(RoomRecord { record })).await?;
    }
    Ok(())
}

// Require exact `slot`/`generation` match and non-empty `affinity_owner` when parked.
fn check_report(head: &RoomHead, taken: Option<SlotTaken>, report: Option<SlotReport>) -> Result<Option<SlotReport>> {
    match (taken, report) {
        (None, None) => Ok(None),
        (Some(taken), Some(report)) if taken.slot == report.slot && taken.generation == report.generation
            && head.valid_slot(report.slot) && report.generation != 0 && (!report.parked || !head.affinity_owner().is_empty()) => Ok(Some(report)),
        _ => bail!("room slot release could not be verified"),
    }
}

fn error_end(sealer: &mut ResponseSealer, code: ErrorCode, slot_report: Option<SlotReport>) -> Result<RoomEnd> {
    Ok(RoomEnd { record: sealer.fail(code)?, success: false, slot_report, usage: None })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::{
        room_test_support::RoomWorld,
        tests::{assignment, cfg_test, tempdir},
    };
    use publicompute_proto::{
        node::RoomTurn,
        room::{ClientTurn, Grant, Selection},
    };
    use std::collections::HashMap;

    #[test]
    fn input_rejects_out_of_order_oversize_empty_and_changing_total() {
        let mut input = Input::default();
        let overhead = room::HEADER_LEN + room::TAG_LEN;
        // Total below minimum record overhead or above 2 MiB + overhead is rejected.
        assert!(input.append(RoomInput { offset: 0, total: (overhead - 1) as u32, data: vec![1; overhead - 1] }).is_err());
        assert!(input.append(RoomInput { offset: 0, total: (room::MAX_REQUEST_LEN + overhead + 1) as u32, data: vec![1; 16] }).is_err());
        // Empty fragment, non-zero initial offset, and > 32 KiB fragment are rejected.
        assert!(input.append(RoomInput { offset: 0, total: 64, data: vec![] }).is_err());
        assert!(input.append(RoomInput { offset: 1, total: 64, data: vec![1; 10] }).is_err());
        assert!(input.append(RoomInput { offset: 0, total: (MAX_FRAGMENT + 64) as u32, data: vec![1; MAX_FRAGMENT + 1] }).is_err());

        // Valid first fragment followed by gap, changing total, or overflow is rejected.
        assert!(!input.append(RoomInput { offset: 0, total: 40, data: vec![1; 20] }).unwrap());
        assert!(input.append(RoomInput { offset: 21, total: 40, data: vec![2; 19] }).is_err());
        assert!(input.append(RoomInput { offset: 20, total: 41, data: vec![2; 20] }).is_err());
        assert!(input.append(RoomInput { offset: 20, total: 40, data: vec![2; 21] }).is_err());
        assert!(input.append(RoomInput { offset: 20, total: 40, data: vec![2; 20] }).unwrap());
        assert_eq!(input.bytes.len(), 40);
    }

    #[test]
    fn room_control_clamps_expiry_and_tracks_cancellation() {
        let now = unix_seconds();
        let (expired_missing, _) = RoomControl::new(None, now + 300);
        assert!(expired_missing.expired());

        let ts = prost_types::Timestamp::from(UNIX_EPOCH + Duration::from_secs(now + 120));
        let (control, _watch) = RoomControl::new(Some(&ts), now + 10);
        assert!(!control.expired() && !control.cancelled() && !control.stage_released());
        control.mark_stage_released();
        assert!(control.stage_released());
        control.cancel();
        assert!(control.cancelled());
    }

    #[tokio::test]
    async fn check_report_verifies_slot_generation_and_parking() {
        let dir = tempdir("room-check-report");
        let world = RoomWorld::new(&dir);
        let id = world.node_identity("head-node");
        let mut cfg = cfg_test(&dir);
        cfg.ca_path = Some(world.ca_pem.clone());
        let stages = Stages::new(cfg);
        world.configure(&stages, &id);

        let now = unix_seconds();
        let mut assign = assignment("chain-1", 1, 1, 2, 0);
        assign.room_id = "room-1".into();
        assign.capability = world.sign_capability("chain-1", "room-1", 1, now as i64 + 3600, &[("head-node", 0, 10), ("tail-node", 10, -1)], &[7; 32]);
        let _head_side = world.install_duplex_head(&stages, &assign);
        let turn = ClientTurn::new(world.pin(), Selection { room_id: "room-1".into(), model_id: "m".into(), quantization: "q".into(), weights_sha256: [7; 32] }).unwrap();
        let req: serde_json::Value = serde_json::from_str(&turn.reservation().unwrap()).unwrap();
        let client_key: room::PublicKey = room::from_base64url(req["client_key"].as_str().unwrap()).unwrap().try_into().unwrap();
        let grant = Grant {
            turn_id: *turn.turn_id(),
            nonce: [3; 32],
            lease_id: "L1".into(),
            room_id: "room-1".into(),
            chain_id: "chain-1".into(),
            assign_epoch: 1,
            node_id: "head-node".into(),
            identity_key: id.room_signer().unwrap().public_key().try_into().unwrap(),
            model_id: "m".into(),
            quantization: "q".into(),
            weights_sha256: [7; 32],
            client_key,
            class: room::Class::Seat,
            ctx_per_slot: 512,
            max_output: 256,
            issued_at: now,
            start_before: now + 30,
            end_before: now + 300,
        };
        let (grant_bytes, sig) = world.sign_grant(&grant);
        let mut seen = HashMap::new();
        let head_no_owner = stages.admit_room("L1", RoomTurn { grant: grant_bytes.clone(), signature: sig.clone(), affinity_owner: vec![], member_key: vec![] }, &mut seen, now).unwrap();
        let taken = SlotTaken { slot: 1, generation: 9 };
        assert!(check_report(&head_no_owner, None, None).unwrap().is_none());
        assert!(check_report(&head_no_owner, Some(taken), None).is_err());
        assert!(check_report(&head_no_owner, None, Some(SlotReport { slot: 1, generation: 9, parked: false })).is_err());
        assert!(check_report(&head_no_owner, Some(taken), Some(SlotReport { slot: 1, generation: 9, parked: true })).is_err());
        assert!(check_report(&head_no_owner, Some(taken), Some(SlotReport { slot: 1, generation: 8, parked: false })).is_err());
        assert!(check_report(&head_no_owner, Some(taken), Some(SlotReport { slot: 4, generation: 9, parked: false })).is_err());
        assert!(check_report(&head_no_owner, Some(taken), Some(SlotReport { slot: 1, generation: 9, parked: false })).is_ok());

        seen.clear();
        let head_with_owner = stages.admit_room("L1", RoomTurn { grant: grant_bytes, signature: sig, affinity_owner: vec![9; 16], member_key: vec![] }, &mut seen, now).unwrap();
        assert!(check_report(&head_with_owner, Some(taken), Some(SlotReport { slot: 1, generation: 9, parked: true })).is_ok());

        let mut head_3_2 = head_with_owner;
        head_3_2.slots = 3;
        head_3_2.groups = 2;
        for valid in [0, 1, 1 << 16] {
            let t = SlotTaken { slot: valid, generation: 10 };
            assert!(head_3_2.valid_slot(valid), "slot {valid:#x} should be valid for 3 slots / 2 groups");
            assert!(check_report(&head_3_2, Some(t), Some(SlotReport { slot: valid, generation: 10, parked: true })).is_ok());
        }
        for invalid in [2, (1 << 16) | 1, 2 << 16] {
            let t = SlotTaken { slot: invalid, generation: 10 };
            assert!(!head_3_2.valid_slot(invalid), "slot {invalid:#x} should be invalid for 3 slots / 2 groups");
            assert!(check_report(&head_3_2, Some(t), Some(SlotReport { slot: invalid, generation: 10, parked: true })).is_err());
        }
    }
}
