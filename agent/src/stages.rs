//! The coordinator assigns one stage to the agent. The manager launches
//! the child for that role and publishes its lifecycle. If it exits, the
//! next assignment comes from the coordinator.
//!
//! An intermediate or tail stage announces readiness on stderr after it
//! opens its listener. The head signals readiness on its inherited output
//! pipe after connecting to the chain.
//!
//! One task serializes assignments, releases and stops. The session can
//! continue processing control messages while the stage is shutting down.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    ffi::OsString,
    net::SocketAddr,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use anyhow::{bail, Context, Result};
use bytes::BytesMut;
use publicompute_proto::{
    common::ModelRef,
    node::{stage_status::State, CustomStageSource, StageAssign, StageRelease, StageStatus},
    service as pb,
    wire,
};
use serde::Serialize;
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader},
    process::{ChildStdin, ChildStdout, Command},
    sync::{mpsc, oneshot, watch, Mutex as AsyncMutex},
};
use tracing::{info, warn};

use crate::{
    control::Live,
    custom_cache::{CleanupStatus, CustomCache, CustomCacheEntry, DiskReservations},
    gguf_partial::{self, HttpDownloadClient, RecomposeError, SpaceChecker, ValidatedCustomSource},
    gpu, hardware,
    models::ModelPaths,
};

mod custom;
mod room;
pub use room::{RoomHead, RoomRequest};
#[cfg(test)]
pub(crate) use room::test_support as room_test_support;

pub const CUSTOM_LOAD_TIMEOUT: Duration = Duration::from_secs(80 * 60);
use crate::engine::{
    managed,
    output::{self, OutputSender, OutputSize, Queued},
};

/// Configuration shared by stage assignments on this agent.
#[derive(Clone)]
pub struct StagesConfig {
    /// Stage process executable.
    pub stage_bin: PathBuf,
    /// GGUF files of the model by role (used by test fixtures).
    #[allow(dead_code)]
    pub model: Option<ModelPaths>,
    pub models_dir: PathBuf,
    pub custom_cache: Option<CustomCache>,
    pub disk_reservations: Arc<DiskReservations>,
    pub live_notify: Option<Arc<Live>>,
    pub custom_load_timeout: Duration,
    pub gpu_device: Option<watch::Receiver<gpu::DeviceState>>,
    pub http_client: Option<HttpDownloadClient>,
    pub space_checker: Arc<dyn SpaceChecker>,
    pub vram_probe: Option<fn(u32) -> u64>,
    pub ram_probe: Option<fn(u32) -> u64>,
    /// Required weights fingerprint (used by test fixtures).
    #[allow(dead_code)]
    pub weights_sha256: Vec<u8>,
    /// Directory for the per-chain and per-epoch stderr logs.
    pub log_dir: PathBuf,
    pub threads: u32,
    /// Number of assigned layers to offload. Use 999 to offload all of them.
    pub ngl: i32,
    /// Additional arguments forwarded unchanged to the stage.
    pub extra_args: Vec<String>,
    /// Environment overrides for the stage child.
    pub env: Vec<(String, String)>,
    /// Startup deadline covering weight loading and connection setup.
    pub load_timeout: Duration,
    /// Grace period between SIGTERM and SIGKILL.
    pub stop_grace: Duration,
    /// Maximum time to wait for exit after forced termination.
    pub kill_wait: Duration,
    /// PEM trust anchor passed to the stage for mutual TLS.
    pub ca_path: Option<PathBuf>,
    /// Directory for the stage identity, verification key and signed assignments.
    pub tls_dir: PathBuf,
    /// Unsigned assignments are rejected by default. Tests can explicitly allow
    /// them to start over plaintext.
    pub in_chiaro: bool,
}

/// Resolve a one-based position in the chain to head, intermediate or tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Head,
    Middle,
    Tail,
}

impl Role {
    pub fn comando(self) -> &'static str {
        match self {
            Role::Head => "head",
            Role::Middle => "middle",
            Role::Tail => "tail",
        }
    }
}

/// Estimate coordinator time minus local time in whole seconds. Use zero
/// when the handshake has no server time. The estimate includes transit delay.
pub fn clock_offset_from_welcome(server_time: Option<&prost_types::Timestamp>, ora_locale_unix: i64) -> i64 {
    server_time.map(|t| t.seconds - ora_locale_unix).unwrap_or(0)
}

fn ruolo_di(a: &StageAssign) -> Result<Role> {
    if a.n_stages < 2 {
        bail!("a chain needs at least two stages (n_stages = {})", a.n_stages);
    }
    if a.stage_index < 1 || a.stage_index > a.n_stages {
        bail!("stage_index {} is outside 1..={}", a.stage_index, a.n_stages);
    }
    Ok(if a.stage_index == 1 {
        Role::Head
    } else if a.stage_index == a.n_stages {
        Role::Tail
    } else {
        Role::Middle
    })
}

fn porta_di(addr: &str, cosa: &str) -> Result<u16> {
    let p: u16 = addr.rsplit_once(':').and_then(|(_, p)| p.parse().ok()).with_context(|| format!("{cosa} \"{addr}\": serve HOST:PORTA"))?;
    if p == 0 {
        bail!("{cosa} \"{addr}\": a fixed port is required");
    }
    Ok(p)
}

/// Reject `--stage-arg` flags that would silently override coordinator layout, the verified weights file,
/// or the chain's engine profile.
pub fn validate_extra_args(extra_args: &[String]) -> Result<()> {
    for arg in extra_args {
        let option = arg.split_once('=').map_or(arg.as_str(), |(name, _)| name);
        if matches!(option, "--slots" | "--ctx-per-slot" | "--groups" | "--n-batch") {
            bail!("{option} cannot be passed through --stage-arg because the coordinator sets it");
        }
        // Extra arguments come last and the stage keeps the last occurrence of an option, so one of these
        // would silently replace the measured profile or the verified weights file.
        if matches!(option, "--model" | "--shard" | "--mtp-model" | "--state-format" | "--cache-type-k" | "--cache-type-v" | "--flash-attn" | "--draft-max-tokens" | "--draft-source" | "--mtp" | "--offload-experts-cpu" | "--offload-experts-cpu-layers" | "--moe-cache-mib" | "--moe-cache-cpu-share" | "--ssd-streaming" | "--ram-expert-cache-mib" | "--park-ttl-s" | "--park-grace-s" | "--stop-on-stdin-eof" | "--tls-cert" | "--tls-key" | "--tls-ca" | "--capability" | "--capability-pub" | "--clock-offset-s" | "--room-id" | "--service" | "--service-pipe") {
            bail!("{option} cannot be passed through --stage-arg because the agent or the engine profile sets it");
        }
    }
    Ok(())
}

/// Validate assignment parameters before reading files or starting a child.
fn validate(cfg: &StagesConfig, a: &StageAssign) -> Result<(Role, EngineProfile)> {
    let r = ruolo_di(a)?;
    if a.room_id.is_empty() {
        bail!("StageAssign requires a non-empty room_id");
    }
    if a.custom_source.is_none() {
        bail!("StageAssign requires custom_source");
    }
    if a.slots == 0 || a.ctx_per_slot == 0 || a.groups == 0 || a.n_batch == 0 {
        bail!("slots, ctx_per_slot, groups and n_batch must be greater than zero");
    }
    if a.slots > a.n_batch {
        bail!("slots exceed n_batch");
    }
    // The assigned slots and batch size must fit in a group step.
    validate_extra_args(&cfg.extra_args)?;
    let profile = engine_profile(a)?;
    if profile.ngram {
        // Only this profile sets the match length, so the option stays free for the other profiles.
        if cfg.extra_args.iter().any(|arg| arg.split('=').next() == Some("--lookup-min-match")) {
            bail!("--lookup-min-match cannot be passed through --stage-arg because the agent or the engine profile sets it");
        }
    }
    if a.layer_end >= 0 && (a.layer_end as u32) <= a.layer_start {
        bail!("empty layer range: [{}, {})", a.layer_start, a.layer_end);
    }
    match a.state_format.as_str() {
        "" | "fp32" | "fp16" | "int8" | "int8-stream" => {}
        f => bail!("unsupported state_format \"{f}\" (fp32 | fp16 | int8 | int8-stream)"),
    }
    match r {
        Role::Head => {
            if a.next_addr.is_empty() || a.head_token_addr.is_empty() {
                bail!("head requires next_addr and head_token_addr");
            }
            porta_di(&a.head_token_addr, "head_token_addr")?;
        }
        Role::Middle => {
            if a.listen_addr.is_empty() || a.next_addr.is_empty() {
                bail!("middle stage requires listen_addr and next_addr");
            }
            porta_di(&a.listen_addr, "listen_addr")?;
        }
        Role::Tail => {
            if a.listen_addr.is_empty() || a.head_token_addr.is_empty() {
                bail!("tail requires listen_addr and head_token_addr");
            }
            porta_di(&a.listen_addr, "listen_addr")?;
        }
    }
    Ok((r, profile))
}

/// Engine settings of the chain, from the assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EngineProfile {
    cache_type_k: &'static str,
    cache_type_v: &'static str,
    flash_attn: &'static str,
    mtp: bool,
    /// The head drafts from repetitions in the prompt; no draft weights are loaded.
    ngram: bool,
    /// Deepest draft per step, zero without a draft.
    draft_max_tokens: u32,
    /// Offload routed MoE experts (ffn_*_exps) to host RAM on dedicated custom rooms.
    offload_experts_cpu: bool,
    /// First trunk layer whose routed MoE experts are offloaded to host RAM.
    offload_experts_layer_start: Option<u32>,
    /// Shared VRAM budget in MiB for dynamic MoE expert caching (0 disables).
    moe_cache_mib: u32,
    /// IEEE-754 bits of `moe_cache_cpu_share` in [0.0, 1.0] (with -0.0 normalized to +0.0) so EngineProfile stays Eq.
    moe_cache_cpu_share_bits: u32,
    /// Stream cold MoE experts from NVMe via O_DIRECT into a host RAM cache.
    ssd_streaming: bool,
    /// Host RAM budget in MiB for cold MoE experts when SSD streaming is enabled.
    ram_expert_cache_mib: u32,
    park_ttl_s: u32,
    park_grace_s: u32,
}

impl EngineProfile {
    fn moe_cache_cpu_share(self) -> f32 {
        f32::from_bits(self.moe_cache_cpu_share_bits)
    }
}

fn cache_type_str(name: &str, value: &str) -> Result<&'static str> {
    match value {
        "f16" => Ok("f16"),
        "q8_0" => Ok("q8_0"),
        "q4_0" => Ok("q4_0"),
        _ => bail!("engine_profile.{name} \"{value}\" (f16 | q8_0 | q4_0)"),
    }
}

/// Check the profile before any file is read or child started. An absent profile comes from an older
/// coordinator and means f16/f16/auto/none/0; a present profile with any missing or invalid field is refused.
fn engine_profile(a: &StageAssign) -> Result<EngineProfile> {
    // A coordinator that omits engine_profile can only mean the pre-profile default f16/f16/auto/none/0.
    let Some(p) = a.engine_profile.as_ref() else {
        return Ok(EngineProfile { cache_type_k: "f16", cache_type_v: "f16", flash_attn: "auto", mtp: false, ngram: false, draft_max_tokens: 0, offload_experts_cpu: false, offload_experts_layer_start: None, moe_cache_mib: 0, moe_cache_cpu_share_bits: 0.0f32.to_bits(), ssd_streaming: false, ram_expert_cache_mib: 0, park_ttl_s: a.park_ttl_s, park_grace_s: a.park_grace_s });
    };
    let cache_type_k = cache_type_str("cache_type_k", &p.cache_type_k)?;
    let cache_type_v = cache_type_str("cache_type_v", &p.cache_type_v)?;
    let flash_attn = match p.flash_attn.as_str() {
        "auto" => "auto",
        "on" => "on",
        "off" => "off",
        other => bail!("engine_profile.flash_attn \"{other}\" (auto | on | off)"),
    };
    if cache_type_v != "f16" && flash_attn != "on" {
        bail!("engine_profile.cache_type_v {cache_type_v} requires flash_attn \"on\", not \"{flash_attn}\"");
    }
    let depth = p.draft_max_tokens.context("engine_profile.draft_max_tokens is missing")?;
    let (mtp, ngram) = match (p.draft_source.as_str(), depth) {
        ("none", 0) => (false, false),
        ("mtp", 1..=4) => (true, false),
        ("ngram", 8) => (false, true),
        (source, depth) => bail!("engine_profile.draft_source \"{source}\" with draft_max_tokens {depth}: use none with 0, mtp with 1 to 4 or ngram with 8"),
    };
    if !p.offload_experts_cpu && p.offload_experts_layer_start.is_some() {
        bail!("engine_profile.offload_experts_layer_start requires offload_experts_cpu");
    }
    if let Some(start) = p.offload_experts_layer_start {
        if start < a.layer_start {
            bail!("engine_profile.offload_experts_layer_start ({start}) must be >= layer_start ({})", a.layer_start);
        }
        if a.layer_end >= 0 && start >= a.layer_end as u32 {
            bail!("engine_profile.offload_experts_layer_start ({start}) must be < layer_end ({})", a.layer_end);
        }
    }
    if !p.moe_cache_cpu_share.is_finite() || !(0.0..=1.0).contains(&p.moe_cache_cpu_share) {
        bail!("engine_profile.moe_cache_cpu_share ({}) must be finite and within [0.0, 1.0]", p.moe_cache_cpu_share);
    }
    if p.moe_cache_mib == 0 && p.moe_cache_cpu_share > 0.0 {
        bail!("engine_profile.moe_cache_cpu_share requires moe_cache_mib > 0");
    }
    if p.moe_cache_mib > 0 && !p.offload_experts_cpu {
        bail!("engine_profile.moe_cache_mib requires offload_experts_cpu");
    }
    if p.ssd_streaming {
        if !p.offload_experts_cpu {
            bail!("engine_profile.ssd_streaming requires offload_experts_cpu");
        }
        if p.moe_cache_mib == 0 {
            bail!("engine_profile.ssd_streaming requires moe_cache_mib > 0");
        }
        if p.ram_expert_cache_mib == 0 {
            bail!("engine_profile.ssd_streaming requires ram_expert_cache_mib > 0");
        }
    } else if p.ram_expert_cache_mib > 0 {
        bail!("engine_profile.ram_expert_cache_mib requires ssd_streaming");
    }
    let moe_cache_cpu_share = if p.moe_cache_cpu_share == 0.0 { 0.0f32 } else { p.moe_cache_cpu_share };
    Ok(EngineProfile { cache_type_k, cache_type_v, flash_attn, mtp, ngram, draft_max_tokens: depth, offload_experts_cpu: p.offload_experts_cpu, offload_experts_layer_start: p.offload_experts_layer_start, moe_cache_mib: p.moe_cache_mib, moe_cache_cpu_share_bits: moe_cache_cpu_share.to_bits(), ssd_streaming: p.ssd_streaming, ram_expert_cache_mib: p.ram_expert_cache_mib, park_ttl_s: a.park_ttl_s, park_grace_s: a.park_grace_s })
}

/// Custom drafting is limited by the architecture read from the prepared weights: prompt drafting to
/// two dense ones, the separate draft block to the one it is built for.
fn check_draft_architecture(a: &StageAssign, architecture: &str) -> Result<()> {
    let profile = engine_profile(a)?;
    if profile.ngram && !matches!(architecture, "llama" | "qwen3") {
        bail!("ngram drafting does not support the \"{architecture}\" architecture");
    }
    if a.custom_source.is_some() && profile.mtp && !matches!(architecture, "qwen4exp" | "nemochonk") {
        bail!("custom MTP drafting does not support the \"{architecture}\" architecture");
    }
    Ok(())
}

/// Build stage command arguments for the local child.
#[cfg(test)]
fn arguments(cfg: &StagesConfig, a: &StageAssign) -> Result<Vec<String>> {
    arguments_with_model(cfg, a, cfg.model.as_ref().context("no verified model weights")?, cfg.load_timeout, None)
}

fn arguments_with_model(cfg: &StagesConfig, a: &StageAssign, model: &ModelPaths, timeout: Duration, resolved_layer_end: Option<u32>) -> Result<Vec<String>> {
    let (role, profile) = validate(cfg, a)?;
    let format = if a.state_format.is_empty() { "fp32" } else { a.state_format.as_str() };
    let timeout = timeout.as_secs().max(1);
    let mut v: Vec<String> = vec![role.comando().into()];
    let mut op = |k: &str, val: String| {
        v.push(k.to_string());
        v.push(val);
    };
    op("--model", model.model.to_string_lossy().into_owned());
    for shard in &model.trunk_shards {
        op("--shard", shard.to_string_lossy().into_owned());
    }
    if a.layer_start == 0 {
        for shard in &model.head_shards {
            op("--shard", shard.to_string_lossy().into_owned());
        }
    }
    op("--layer-start", a.layer_start.to_string());
    op("--layer-end", a.layer_end.to_string());
    op("--ngl", cfg.ngl.to_string());
    op("--threads", cfg.threads.to_string());
    op("--slots", a.slots.to_string());
    op("--ctx-per-slot", a.ctx_per_slot.to_string());
    op("--groups", a.groups.to_string());
    op("--n-batch", a.n_batch.to_string());
    op("--timeout-s", timeout.to_string());
    op("--park-ttl-s", profile.park_ttl_s.to_string());
    op("--park-grace-s", profile.park_grace_s.to_string());
    // Every stage uses the same cache types and, with a draft, the same depth. Only the head asks for the draft
    // source and, with MTP, only the tail loads the draft block.
    op("--cache-type-k", profile.cache_type_k.into());
    op("--cache-type-v", profile.cache_type_v.into());
    op("--flash-attn", profile.flash_attn.into());
    if profile.mtp || profile.ngram {
        op("--draft-max-tokens", profile.draft_max_tokens.to_string());
    }
    match role {
        Role::Head => {
            op("--state-format", format.into());
            if profile.mtp {
                op("--draft-source", "mtp".into());
            }
            if profile.ngram {
                op("--draft-source", "ngram".into());
                op("--lookup-min-match", "8".into());
            }
            op("--next", a.next_addr.clone());
            op("--listen-token", a.head_token_addr.clone());
            // Bound the wait for a response so a dead stage becomes a recoverable chain fault.
            op("--work-timeout-s", "120".into());
        }
        Role::Middle => {
            op("--state-format", format.into());
            op("--listen", a.listen_addr.clone());
            op("--next", a.next_addr.clone());
            op("--index", a.stage_index.to_string());
        }
        Role::Tail => {
            op("--listen", a.listen_addr.clone());
            op("--head-token", a.head_token_addr.clone());
            op("--index", a.stage_index.to_string());
        }
    }
    if role == Role::Head {
        v.push("--service-pipe".into());
    } else if profile.park_ttl_s > 0 {
        v.push("--stop-on-stdin-eof".into());
    }
    if profile.offload_experts_cpu {
        if let Some(k) = profile.offload_experts_layer_start {
            let end = u32::try_from(a.layer_end)
                .ok()
                .or(resolved_layer_end)
                .context("missing resolved layer_end for per-layer offload")?;
            if k >= end {
                bail!("engine_profile.offload_experts_layer_start ({k}) must be < layer_end ({end})");
            }
            v.push("--offload-experts-cpu-layers".into());
            v.push(format!("{k}-{end}"));
        } else if let Some(end) = u32::try_from(a.layer_end).ok().or(resolved_layer_end) {
            if a.layer_start < end {
                v.push("--offload-experts-cpu-layers".into());
                v.push(format!("{}-{end}", a.layer_start));
            } else {
                v.push("--offload-experts-cpu".into());
            }
        } else {
            v.push("--offload-experts-cpu".into());
        }
    }
    if profile.moe_cache_mib > 0 {
        v.push("--moe-cache-mib".into());
        v.push(profile.moe_cache_mib.to_string());
        v.push("--moe-cache-cpu-share".into());
        v.push(format!("{:.4}", profile.moe_cache_cpu_share()));
    }
    if profile.ssd_streaming {
        v.push("--ssd-streaming".into());
        v.push("--ram-expert-cache-mib".into());
        v.push(profile.ram_expert_cache_mib.to_string());
    }
    // The tail loads a draft block only when the profile drafts with MTP; a separate
    // block replaces the one fused into the trunk.
    if role == Role::Tail && profile.mtp {
        match &model.tail_mtp {
            Some(draft) => {
                v.push("--mtp-model".into());
                v.push(draft.to_string_lossy().into_owned());
            }
            None => v.push("--mtp".into()),
        }
    }
    v.extend(cfg.extra_args.iter().cloned());
    Ok(v)
}

/// Construct a lifecycle update for the coordinator.
fn status_message(a: &StageAssign, state: State, error: &str, port: u32, load_seconds: f64) -> StageStatus {
    let error = if error.is_empty() || a.room_id.is_empty() {
        error
    } else if state == State::Failed {
        "room stage failed"
    } else {
        "room stage stopped"
    };
    StageStatus { chain_id: a.chain_id.clone(), assign_epoch: a.assign_epoch, state: state as i32, error: error.to_string(), port, load_seconds, ..Default::default() }
}

// Head service connection and request routing.

/// Responses the head emits for an individual request.
#[derive(Debug)]
pub enum OutgoingLink {
    Token(pb::OutputToken),
    Admission(publicompute_proto::common::SlotTaken),
    Done(pb::Done),
}

impl OutputSize for OutgoingLink {
    fn bytes(&self) -> usize {
        match self {
            Self::Token(token) => token.text.capacity(),
            Self::Admission(_) => 0,
            Self::Done(done) => done.remaining_text.capacity() + done.error.capacity() + done.reason.capacity() + done.prompt_token.capacity() * size_of::<i32>(),
        }
    }
}

pub struct HeadResponses {
    messages: mpsc::Receiver<Queued<OutgoingLink>>,
    status: watch::Receiver<bool>,
}

impl HeadResponses {
    pub async fn recv(&mut self) -> Option<OutgoingLink> {
        tokio::select! {
            biased;
            _ = output::wait_for_saturation(&mut self.status) => None,
            message = self.messages.recv() => message.map(|message| message.item),
        }
    }

    pub fn saturated(&self) -> bool {
        *self.status.borrow()
    }
}

/// Multiplex concurrent requests through one head connection. Route each
/// response to its request ID because token messages can be interleaved.
pub struct HeadConnection {
    scrittore: AsyncMutex<Option<Box<dyn AsyncWrite + Send + Unpin>>>,
    in_volo: Mutex<HashMap<u64, OutputSender<OutgoingLink>>>,
    room_routes: Mutex<HashMap<u64, room::RoomRoute>>,
    prossimo: AtomicU64,
    state: Mutex<pb::Status>,
    chiuso: watch::Sender<bool>,
}

impl HeadConnection {
    fn from_io(mut lettura: impl AsyncRead + Send + Unpin + 'static, scrittura: impl AsyncWrite + Send + Unpin + 'static, mut buf: BytesMut) -> Arc<Self> {
        let (chiuso, _) = watch::channel(false);
        let link = Arc::new(HeadConnection {
            scrittore: AsyncMutex::new(Some(Box::new(scrittura))),
            in_volo: Mutex::new(HashMap::new()),
            room_routes: Mutex::new(HashMap::new()),
            prossimo: AtomicU64::new(1),
            state: Mutex::new(pb::Status::default()),
            chiuso,
        });
        let l2 = link.clone();
        tokio::spawn(async move {
            let mut tmp = vec![0u8; 64 << 10];
            'lettura: loop {
                loop {
                    match wire::try_decode_frame::<pb::FromHead>(&mut buf) {
                        Ok(Some(m)) => l2.smista(m),
                        Ok(None) => break,
                        Err(e) => {
                            warn!("head service returned an unreadable frame: {e}");
                            break 'lettura;
                        }
                    }
                }
                match lettura.read(&mut tmp).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&tmp[..n]),
                }
            }
            // Close outstanding response channels so callers can detect disconnect.
            l2.close();
        });
        link
    }

    fn close(&self) {
        let mut pending = self.in_volo.lock().unwrap();
        self.chiuso.send_replace(true);
        pending.clear();
        self.room_routes.lock().unwrap().clear();
    }

    async fn close_input(&self) {
        self.close();
        self.scrittore.lock().await.take();
    }

    fn smista(&self, m: pb::FromHead) {
        if self.route_room(&m) {
            return;
        }
        match m.body {
            Some(pb::from_head::Body::Token(t)) => {
                if let Some(tx) = self.in_volo.lock().unwrap().get(&t.id) {
                    let _ = tx.send(OutgoingLink::Token(t));
                }
            }
            Some(pb::from_head::Body::Admission(a)) => {
                if let (Some(tx), Some(slot)) = (self.in_volo.lock().unwrap().get(&a.id), a.slot_taken) {
                    let _ = tx.send(OutgoingLink::Admission(slot));
                }
            }
            Some(pb::from_head::Body::Done(f)) => {
                if let Some(tx) = self.in_volo.lock().unwrap().remove(&f.id) {
                    let _ = tx.send(OutgoingLink::Done(f));
                }
            }
            Some(pb::from_head::Body::Status(s)) => *self.state.lock().unwrap() = s,
            Some(pb::from_head::Body::Ready(_)) | None => {}
        }
    }

    /// Subscribe to loss of the head connection.
    pub fn osserva_chiusura(&self) -> watch::Receiver<bool> {
        self.chiuso.subscribe()
    }

    pub fn aperto(&self) -> bool {
        !*self.chiuso.borrow()
    }

    pub fn nuovo_id(&self) -> u64 {
        self.prossimo.fetch_add(1, Ordering::SeqCst)
    }

    /// Return the latest head capacity and active request count for local use.
    #[allow(dead_code)]
    pub fn state(&self) -> pb::Status {
        *self.state.lock().unwrap()
    }

    #[cfg(test)]
    async fn write(&self, m: pb::FromAgent) -> Result<()> {
        self.write_until(m, Duration::from_secs(30)).await
    }

    async fn write_until(&self, m: pb::FromAgent, timeout: Duration) -> Result<()> {
        let mut v = Vec::with_capacity(prost::Message::encoded_len(&m) + 8);
        wire::encode_frame(&m, &mut v)?;
        let result = tokio::time::timeout(timeout, async {
            let mut writer = self.scrittore.lock().await;
            if !self.aperto() {
                return Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "head pipe closed"));
            }
            let writer = writer.as_mut().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::BrokenPipe, "head pipe closed"))?;
            writer.write_all(&v).await
        }).await.context("head pipe write timed out").and_then(|result| result.context("write to the head"));
        if result.is_err() {
            self.close();
        }
        result
    }

    /// Send a request and return its token and completion receiver. Connection
    /// loss closes the receiver without a completion event.
    #[cfg(test)]
    pub async fn request(&self, r: pb::Request) -> Result<HeadResponses> {
        let id = r.id;
        let (tx, messages, status) = output::channel(256, 4 << 20);
        {
            let mut pending = self.in_volo.lock().unwrap();
            if !self.aperto() {
                bail!("connection to the head closed");
            }
            pending.insert(id, tx);
        }
        if let Err(e) = self.write(pb::FromAgent { body: Some(pb::from_agent::Body::Request(r)) }).await {
            self.in_volo.lock().unwrap().remove(&id);
            return Err(e);
        }
        Ok(HeadResponses { messages, status })
    }

    /// Ask the head to finish this request with a cancellation result.
    #[cfg(test)]
    pub async fn cancel(&self, id: u64) {
        let _ = self.write(pb::FromAgent { body: Some(pb::from_agent::Body::Cancel(pb::Cancel { id })) }).await;
    }

    /// Drop the response route when the request completes or is abandoned.
    #[cfg(test)]
    pub fn dimentica(&self, id: u64) {
        self.in_volo.lock().unwrap().remove(&id);
    }
}

// Assignment lifecycle and process supervision.

enum Cmd {
    Assegna(StageAssign),
    Rilascia(StageRelease),
    /// Stop the active stage and close its reporting task at session end.
    FermaTutto(oneshot::Sender<()>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BackgroundDownloadView {
    pub model_id: String,
    pub bytes: u64,
    pub total_bytes: u64,
    pub paused_for_inference: bool,
}

#[derive(Clone, PartialEq, Serialize)]
pub struct CustomDownloadView {
    pub model_id: String,
    pub repo: String,
    pub room_id: String,
    pub layer_start: u32,
    pub layer_end: Option<u32>,
    pub bytes: u64,
    pub total_bytes: u64,
}

struct Attivo {
    chain_id: String,
    role: Role,
    stage_index: u32,
    n_stages: u32,
    /// Maximum concurrent conversations served by the head of this chain.
    slots: u32,
    epoch: u64,
    engine_profile: Option<publicompute_proto::node::StageEngineProfile>,
    parking: (u32, u32),
    model: Option<ModelRef>,
    room_id: String,
    ctx_per_slot: u32,
    groups: u32,
    n_batch: u32,
    state_format: String,
    room_capability: Option<publicompute_proto::node::ChainCapability>,
    layer_start: u32,
    layer_end: i32,
    custom_source: Option<CustomStageSource>,
    custom_download: Option<CustomDownloadView>,
    download_sent: Option<(u64, Instant)>,
    /// Ask the stage task to stop and pass along the reason.
    ferma: Option<oneshot::Sender<String>>,
    /// Completion means the child has exited and its final state was reported.
    finito: watch::Receiver<bool>,
    last: StageStatus,
    closing: bool,
}

impl Attivo {
    fn download_update_due(&self) -> bool {
        self.download_sent.is_some_and(|(bytes, last)| {
            self.last.downloaded_bytes > bytes
                && self.last.downloaded_bytes < self.last.download_total_bytes
                && last.elapsed() >= Duration::from_secs(1)
        })
    }

    fn download_sent(&mut self) {
        self.download_sent = Some((self.last.downloaded_bytes, Instant::now()));
    }
}

/// Mutual TLS uses the enrolled node identity. Assignment authorization uses
/// the coordinator's public signing key from the session handshake.
#[derive(Default, Clone, Debug)]
pub struct TlsFiles {
    pub cert: Option<PathBuf>,
    pub key: Option<PathBuf>,
    pub cap_pub: Option<PathBuf>,
}

#[derive(Default)]
struct Interno {
    tx: Option<mpsc::Sender<StageStatus>>,
    attivo: Option<Attivo>,
    pending_assignments: usize,
    // Renewals can arrive after the stage exits.
    closed: HashSet<(String, u64)>,
    link: Option<Arc<HeadConnection>>,
    tls: TlsFiles,
    room_identity: Option<room::RoomIdentity>,
    room_capability_key: Option<Vec<u8>>,
    /// Clock correction used when a stage checks signed assignment expiry.
    clock_offset_s: i64,
    /// Local bridge endpoint. With no endpoint, chain links use direct TCP.
    bridge: Option<Arc<crate::bridge::Bridge>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompleteTrigger {
    Started,
    AlreadyRunning,
    AlreadyComplete,
}

#[derive(Clone)]
struct ActiveCustomCompletion {
    model_fp: String,
    assignment: StageAssign,
    validated: ValidatedCustomSource,
    layer_start: u32,
    layer_end: u32,
}

struct CompletionContextGuard<'a>(&'a Stages);

impl Drop for CompletionContextGuard<'_> {
    fn drop(&mut self) {
        self.0.clear_active_custom_completion();
        self.0.abort_background_download();
    }
}

pub struct Stages {
    cfg: StagesConfig,
    interno: Mutex<Interno>,
    cmd: mpsc::UnboundedSender<Cmd>,
    inference_active: watch::Sender<bool>,
    active_turns: AtomicUsize,
    download_policy: Mutex<crate::contribution::DownloadPolicy>,
    background_download: Mutex<Option<BackgroundDownloadView>>,
    background_task: Mutex<Option<tokio::task::AbortHandle>>,
    background_cancel: Mutex<Option<Arc<AtomicBool>>>,
    active_custom_completion: Mutex<Option<ActiveCustomCompletion>>,
    self_weak: std::sync::Weak<Stages>,
    runtime: tokio::runtime::Handle,
    bg_inventory: watch::Sender<u64>,
    #[cfg(test)]
    last_raw_error: Mutex<String>,
    #[cfg(test)]
    last_stage_args: Mutex<Vec<String>>,
}

/// RAII guard that marks a room turn active until dropped.
pub struct ActivityGuard<'a> {
    stages: &'a Stages,
}

impl Drop for ActivityGuard<'_> {
    fn drop(&mut self) {
        if self.stages.active_turns.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.stages.attivita(false);
        }
    }
}

impl Stages {
    /// Start the ordered command worker on the current async runtime.
    pub fn new(cfg: StagesConfig) -> Arc<Stages> {
        let (cmd, mut rx) = mpsc::unbounded_channel();
        let (inference_active, _) = watch::channel(false);
        let (bg_inventory, _) = watch::channel(0u64);
        let runtime = tokio::runtime::Handle::current();
        let s = Arc::new_cyclic(|weak| Stages {
            cfg,
            interno: Mutex::new(Interno::default()),
            cmd,
            inference_active,
            active_turns: AtomicUsize::new(0),
            download_policy: Mutex::new(crate::contribution::DownloadPolicy::default()),
            background_download: Mutex::new(None),
            background_task: Mutex::new(None),
            background_cancel: Mutex::new(None),
            active_custom_completion: Mutex::new(None),
            self_weak: weak.clone(),
            runtime,
            bg_inventory,
            #[cfg(test)]
            last_raw_error: Mutex::new(String::new()),
            #[cfg(test)]
            last_stage_args: Mutex::new(Vec::new()),
        });
        let s2 = s.clone();
        tokio::spawn(async move {
            while let Some(c) = rx.recv().await {
                match c {
                    Cmd::Assegna(a) => {
                        s2.assign(a).await;
                    }
                    Cmd::Rilascia(r) => s2.release(r).await,
                    Cmd::FermaTutto(fatto) => {
                        s2.stop_active("session closed").await;
                        let _ = fatto.send(());
                    }
                }
            }
        });
        s
    }

    /// Take the lifecycle receiver used by the session to report stage state.
    pub fn connect_peer(&self, tx: mpsc::Sender<StageStatus>) {
        let mut i = self.interno.lock().unwrap();
        i.closed.clear();
        i.tx = Some(tx);
    }

    /// Inject credential paths for tests. Normal startup writes the enrolled
    /// identity and the verification key received from the coordinator.
    #[cfg(test)]
    pub fn set_tls_files(&self, f: TlsFiles) {
        self.interno.lock().unwrap().tls = f;
    }

    /// Register the bridge endpoint. An assignment that specifies remote
    /// endpoints requires a bridge and fails if none is available.
    pub fn set_bridge(&self, bridge: Arc<crate::bridge::Bridge>) {
        self.interno.lock().unwrap().bridge = Some(bridge);
    }

    pub fn bridge(&self) -> Option<Arc<crate::bridge::Bridge>> {
        self.interno.lock().unwrap().bridge.clone()
    }

    /// Give each bridged outgoing link a loopback listener and pass its address
    /// to the stage. Register incoming streams against the stage's own listeners.
    /// An assignment with direct links needs no listeners or routes. Keep the
    /// guard alive until the stage exits.
    async fn connect_bridge(&self, a: &StageAssign, role: Role) -> Result<(StageAssign, Option<crate::bridge::LinkGuard>)> {
        use crate::bridge::Direction;
        let bridge = self.bridge();
        let (forward, token) = (role != Role::Tail && !a.next_node_id.is_empty(), role == Role::Tail && !a.head_token_node_id.is_empty());
        let Some(bridge) = bridge else {
            if forward || token {
                bail!("this chain needs an iroh bridge; start the agent with --relay");
            }
            return Ok((a.clone(), None));
        };
        let mut g = bridge.guard();
        let mut b = a.clone();
        if forward {
            b.next_addr = bridge.output(&mut g, &a.chain_id, a.assign_epoch, Direction::Forward, &a.next_node_id, &a.relay_url).await?.to_string();
        }
        if token {
            b.head_token_addr = bridge.output(&mut g, &a.chain_id, a.assign_epoch, Direction::Token, &a.head_token_node_id, &a.relay_url).await?.to_string();
        }
        let locale = |porta: u16| SocketAddr::from(([127, 0, 0, 1], porta));
        if role != Role::Head {
            bridge.incoming_with(&mut g, &a.chain_id, a.assign_epoch, Direction::Forward, locale(porta_di(&a.listen_addr, "listen_addr")?), &a.peer_iroh_ids)?;
        } else {
            bridge.incoming_with(&mut g, &a.chain_id, a.assign_epoch, Direction::Token, locale(porta_di(&a.head_token_addr, "head_token_addr")?), &a.peer_iroh_ids)?;
        }
        Ok((b, Some(g)))
    }

    /// Write the certificate chain and a private PKCS #8 key as PEM for the stage.
    pub fn set_identity(&self, id: &crate::identity::Identity) -> Result<()> {
        self.interno.lock().unwrap().room_identity = None;
        let (cert, key) = (self.cfg.tls_dir.join("nodo-cert.pem"), self.cfg.tls_dir.join("nodo-key.pem"));
        let chain: String = id.chain.iter().map(|c| pem("CERTIFICATE", c)).collect();
        write_atomic(&cert, chain.as_bytes(), 0o644)?;
        write_atomic(&key, pem("PRIVATE KEY", id.key_der()).as_bytes(), 0o600)?;
        let mut i = self.interno.lock().unwrap();
        i.tls.cert = Some(cert);
        i.tls.key = Some(key);
        Ok(())
    }

    /// Store the assignment verification key from the handshake. An empty
    /// value leaves verification material unavailable.
    pub fn set_capability_key(&self, chiave: &[u8]) -> Result<()> {
        {
            let mut i = self.interno.lock().unwrap();
            i.tls.cap_pub = None;
            i.room_capability_key = None;
        }
        self.confirm_room_pin(&[]);
        if chiave.is_empty() {
            return Ok(());
        }
        if chiave.len() != 32 {
            bail!("signing key is {} bytes, expected 32", chiave.len());
        }
        let path = self.cfg.tls_dir.join("capability.pub");
        write_atomic(&path, hex::encode(chiave).as_bytes(), 0o644)?;
        {
            let mut i = self.interno.lock().unwrap();
            i.tls.cap_pub = Some(path);
            i.room_capability_key = Some(chiave.to_vec());
        }
        self.confirm_room_pin(chiave);
        Ok(())
    }

    /// Pass the signed difference between coordinator and local time to stages
    /// when their assignments carry an expiry to verify.
    pub fn set_clock_offset(&self, clock_offset_s: i64) {
        self.interno.lock().unwrap().clock_offset_s = clock_offset_s;
    }

    pub fn clock_offset(&self) -> i64 {
        self.interno.lock().unwrap().clock_offset_s
    }

    /// Write the signed assignment bytes to the path the stage reloads.
    fn capability_path(&self, a: &StageAssign) -> PathBuf {
        self.cfg.tls_dir.join(format!("capability-{}-{}.bin", nome_file(&a.chain_id), a.assign_epoch))
    }

    fn write_capability(&self, a: &StageAssign) -> Result<()> {
        write_atomic(&self.capability_path(a), &a.capability, 0o600)
    }

    /// An unsigned assignment has no TLS arguments. A signed assignment
    /// requires its trust anchor, node identity and verification key. Missing
    /// material fails the assignment before any process starts.
    fn tls_arguments(&self, a: &StageAssign) -> Result<Vec<String>> {
        if a.capability.is_empty() {
            return Ok(vec![]);
        }
        let f = self.interno.lock().unwrap().tls.clone();
        let ca = self.cfg.ca_path.clone().context("signed chains require the coordinator CA (--ca)")?;
        let cert = f.cert.context("signed chains require a node certificate")?;
        let key = f.key.context("signed chains require a node key")?;
        let cap_pub = f.cap_pub.context("signed chains require the signing key from Welcome")?;
        let cap = self.capability_path(a);
        let scarto = if a.room_id.is_empty() { self.clock_offset() } else { 0 };
        let p = |x: PathBuf| x.to_string_lossy().into_owned();
        let mut args = vec![
            "--tls-cert".into(),
            p(cert),
            "--tls-key".into(),
            p(key),
            "--tls-ca".into(),
            p(ca),
            "--capability".into(),
            p(cap),
            "--capability-pub".into(),
            p(cap_pub),
            "--clock-offset-s".into(),
            scarto.to_string(),
        ];
        if !a.room_id.is_empty() {
            args.extend(["--room-id".into(), a.room_id.clone()]);
        }
        Ok(args)
    }

    pub fn queue_assignment(&self, a: StageAssign) {
        let mut i = self.interno.lock().unwrap();
        if self.cmd.send(Cmd::Assegna(a)).is_ok() {
            i.pending_assignments += 1;
        }
    }

    pub fn network_busy(&self) -> bool {
        self.interno.try_lock().map_or(true, |i| i.pending_assignments > 0 || i.attivo.is_some())
    }

    pub fn has_chain(&self) -> bool {
        let i = self.interno.lock().unwrap();
        i.pending_assignments > 0 || i.attivo.is_some()
    }

    pub fn active_model(&self) -> Option<ModelRef> {
        self.interno.lock().unwrap().attivo.as_ref()
            .filter(|a| !a.closing && matches!(a.last.state(), State::Ready | State::Running))
            .and_then(|a| a.model.clone())
    }

    pub fn custom_download(&self) -> Option<CustomDownloadView> {
        self.interno.lock().unwrap().attivo.as_ref().and_then(|a| a.custom_download.clone())
    }

    pub fn custom_cache(&self) -> Option<&CustomCache> {
        self.cfg.custom_cache.as_ref()
    }

    pub fn cached_custom_stages(&self) -> Vec<publicompute_proto::node::CachedCustomStage> {
        self.cfg
            .custom_cache
            .as_ref()
            .map_or_else(Vec::new, CustomCache::cached_stages_for_inventory)
    }

    pub fn inventory_rx(&self) -> Option<watch::Receiver<u64>> {
        self.cfg.custom_cache.as_ref().map(CustomCache::inventory_rx)
    }

    pub fn bg_inventory_rx(&self) -> watch::Receiver<u64> {
        self.bg_inventory.subscribe()
    }

    pub fn set_download_policy(&self, policy: crate::contribution::DownloadPolicy) {
        self.set_download_policy_no_trigger(policy);
        if policy == crate::contribution::DownloadPolicy::Full {
            let _ = self.trigger_complete_active(None);
        }
    }

    pub(crate) fn set_download_policy_no_trigger(&self, policy: crate::contribution::DownloadPolicy) {
        *self.download_policy.lock().unwrap() = policy;
        if policy == crate::contribution::DownloadPolicy::Slice {
            self.abort_background_download();
        }
    }

    fn set_active_custom_completion(&self, ctx: ActiveCustomCompletion) {
        *self.active_custom_completion.lock().unwrap() = Some(ctx);
    }

    fn clear_active_custom_completion(&self) {
        *self.active_custom_completion.lock().unwrap() = None;
    }

    /// Start background completion for the currently active custom stage if it
    /// matches `model_fp` (exact 64-hex or 16-hex prefix, or any when `None`).
    pub fn trigger_complete_active(&self, model_fp: Option<&str>) -> Result<CompleteTrigger, &'static str> {
        let ctx = {
            let slot = self.active_custom_completion.lock().unwrap();
            let Some(ctx) = slot.as_ref() else {
                return Err("stage_not_active");
            };
            if let Some(fp) = model_fp {
                if !(gguf_partial::is_hex(fp, 64) || gguf_partial::is_hex(fp, 16)) {
                    return Err("stage_not_active");
                }
                let fp = fp.to_ascii_lowercase();
                if !ctx.model_fp.starts_with(&fp) {
                    return Err("stage_not_active");
                }
            }
            ctx.clone()
        };

        if self
            .custom_cache()
            .and_then(|cache| cache.is_complete(&ctx.model_fp))
            == Some(true)
        {
            return Ok(CompleteTrigger::AlreadyComplete);
        }

        let model_id = ctx
            .assignment
            .model
            .as_ref()
            .map(|m| m.model_id.clone())
            .unwrap_or_default();
        let initial_paused = *self.inference_active.borrow();
        // Publish a placeholder under the lock so concurrent callers do not spawn duplicates.
        {
            let mut bg = self.background_download.lock().unwrap();
            if bg.is_some() {
                return Ok(CompleteTrigger::AlreadyRunning);
            }
            *bg = Some(BackgroundDownloadView {
                model_id,
                bytes: 0,
                total_bytes: 0,
                paused_for_inference: initial_paused,
            });
        }
        self.notify();

        let Some(stages) = self.self_weak.upgrade() else {
            self.set_background_download(None);
            return Err("stage_not_active");
        };
        let inference_rx = self.inference_active.subscribe();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_for_task = cancel.clone();
        let handle = self
            .runtime
            .spawn(async move {
                custom::complete_custom_background(
                    stages,
                    ctx.assignment,
                    ctx.validated,
                    ctx.layer_start,
                    ctx.layer_end,
                    inference_rx,
                    cancel_for_task,
                )
                .await;
            })
            .abort_handle();
        self.set_background_task(handle, cancel);
        Ok(CompleteTrigger::Started)
    }

    pub fn download_policy(&self) -> crate::contribution::DownloadPolicy {
        *self.download_policy.lock().unwrap()
    }

    pub fn background_download(&self) -> Option<BackgroundDownloadView> {
        self.background_download.lock().unwrap().clone()
    }

    pub(super) fn set_background_download(&self, view: Option<BackgroundDownloadView>) {
        let mut slot = self.background_download.lock().unwrap();
        if *slot != view {
            *slot = view;
            drop(slot);
            self.notify();
        }
    }

    pub fn abort_background_download(&self) {
        let mut cancel_slot = self.background_cancel.lock().unwrap();
        let mut task_slot = self.background_task.lock().unwrap();
        if let Some(cancel) = cancel_slot.take() {
            cancel.store(true, Ordering::Relaxed);
        }
        if let Some(handle) = task_slot.take() {
            handle.abort();
        }
        drop(task_slot);
        drop(cancel_slot);
        self.set_background_download(None);
    }

    fn set_background_task(&self, handle: tokio::task::AbortHandle, cancel: Arc<AtomicBool>) {
        let mut cancel_slot = self.background_cancel.lock().unwrap();
        let mut task_slot = self.background_task.lock().unwrap();
        if let Some(prev_cancel) = cancel_slot.replace(cancel) {
            prev_cancel.store(true, Ordering::Relaxed);
        }
        if let Some(prev) = task_slot.replace(handle) {
            prev.abort();
        }
    }

    #[cfg(test)]
    pub fn inference_active_rx(&self) -> watch::Receiver<bool> {
        self.inference_active.subscribe()
    }

    fn notify(&self) {
        if let Some(live) = &self.cfg.live_notify {
            live.notify();
        }
    }

    /// Return the active stage role while a chain assignment is live.
    pub fn active_role(&self) -> Option<Role> {
        self.interno.lock().unwrap().attivo.as_ref().filter(|a| !a.closing).map(|a| a.role)
    }

    /// Close admission before enqueueing the stop. A following offer may
    /// already be in flight on the control stream.
    pub fn queue_release(&self, r: StageRelease) -> bool {
        let matched = self.close_assignment(&r.chain_id, r.assign_epoch);
        if let Some(active) = self.interno.lock().unwrap().attivo.as_mut()
            .filter(|a| a.chain_id == r.chain_id && a.epoch <= r.assign_epoch)
        {
            if let Some(stop) = active.ferma.take() {
                let reason = if r.reason.is_empty() { "released by the coordinator" } else { &r.reason };
                let _ = stop.send(reason.to_owned());
            }
        }
        let _ = self.cmd.send(Cmd::Rilascia(r));
        matched
    }

    fn close_assignment(&self, chain_id: &str, epoch: u64) -> bool {
        let mut i = self.interno.lock().unwrap();
        i.closed.insert((chain_id.to_owned(), epoch));
        if let Some(a) = i.attivo.as_mut().filter(|a| a.chain_id == chain_id && a.epoch <= epoch) {
            a.closing = true;
            drop(i);
            self.clear_active_custom_completion();
            return true;
        }
        false
    }

    pub fn release_current(&self, reason: &str) {
        let key = self.interno.lock().unwrap().attivo.as_ref()
            .filter(|a| !a.closing)
            .map(|a| (a.chain_id.clone(), a.epoch));
        if let Some((chain_id, assign_epoch)) = key {
            self.queue_release(StageRelease { chain_id, assign_epoch, reason: reason.into() });
        }
    }

    /// On session close, terminate the child and end stage reporting.
    pub async fn stop_all(&self) {
        self.abort_background_download();
        self.release_current("session closed");
        let (tx, rx) = oneshot::channel();
        if self.cmd.send(Cmd::FermaTutto(tx)).is_ok() {
            let _ = tokio::time::timeout(self.cfg.stop_grace + self.cfg.kill_wait + Duration::from_secs(5), rx).await;
        }
    }

    /// Return the service connection only when this node's head is ready.
    #[cfg(test)]
    pub fn head(&self) -> Option<Arc<HeadConnection>> {
        let i = self.interno.lock().unwrap();
        if i.attivo.as_ref().is_some_and(|a| a.closing || !a.room_id.is_empty()) {
            return None;
        }
        i.link.clone().filter(|l| l.aperto())
    }

    /// Active chain capacity for concurrent chat leases, with a minimum of one.
    pub fn slots(&self) -> usize {
        self.interno.lock().unwrap().attivo.as_ref().map_or(1, |a| a.slots.max(1) as usize)
    }

    /// Hold an active-turn reference until dropped so overlapping room turns
    /// keep inference activity raised until the last turn finishes.
    pub fn begin_activity(&self) -> ActivityGuard<'_> {
        if self.active_turns.fetch_add(1, Ordering::AcqRel) == 0 {
            self.attivita(true);
        }
        ActivityGuard { stages: self }
    }

    /// Publish RUNNING or READY when activity crosses zero. Also propagates
    /// inference activity to background download throttling and peer seeding.
    pub fn attivita(&self, attive: bool) {
        self.inference_active.send_if_modified(|cur| {
            if *cur == attive {
                false
            } else {
                *cur = attive;
                true
            }
        });
        if let Some(bridge) = self.bridge() {
            bridge.seed.set_inference_active(attive);
        }
        let mut i = self.interno.lock().unwrap();
        let tx = i.tx.clone();
        let Some(a) = i.attivo.as_mut() else { return };
        if a.closing || !matches!(a.last.state(), State::Ready | State::Running) {
            return;
        }
        let new = if attive { State::Running } else { State::Ready };
        if a.last.state() == new {
            return;
        }
        a.last.state = new as i32;
        if let Some(tx) = tx {
            let _ = tx.try_send(a.last.clone());
        }
    }

    #[cfg(test)]
    pub fn last_raw_error(&self) -> String {
        self.last_raw_error.lock().unwrap().clone()
    }

    #[cfg(test)]
    pub fn last_stage_args(&self) -> Vec<String> {
        self.last_stage_args.lock().unwrap().clone()
    }

    #[cfg(test)]
    fn record_raw_error(&self, err: &str) {
        if !err.is_empty() {
            *self.last_raw_error.lock().unwrap() = err.to_string();
        }
    }

    #[cfg(not(test))]
    fn record_raw_error(&self, _err: &str) {}

    fn make_status(&self, a: &StageAssign, state: State, error: &str, port: u32, load_seconds: f64) -> StageStatus {
        self.record_raw_error(error);
        status_message(a, state, error, port, load_seconds)
    }

    /// Read the active stage state for lifecycle assertions.
    #[cfg(test)]
    pub fn ultimo_stato(&self) -> Option<StageStatus> {
        self.interno.lock().unwrap().attivo.as_ref().map(|a| a.last.clone())
    }

    async fn send_status(&self, s: StageStatus) {
        let tx = self.interno.lock().unwrap().tx.clone();
        info!(chain = %s.chain_id, epoch = s.assign_epoch, state = ?s.state(), error = %s.error, "stage status");
        if let Some(tx) = tx {
            let _ = tx.send(s).await;
        }
    }

    async fn status_slot(&self) -> Option<mpsc::OwnedPermit<StageStatus>> {
        let tx = self.interno.lock().unwrap().tx.clone()?;
        tx.reserve_owned().await.ok()
    }

    async fn report(&self, s: StageStatus) {
        info!(chain = %s.chain_id, epoch = s.assign_epoch, state = ?s.state(), error = %s.error, "stage status");
        let slot = self.status_slot().await;
        {
            let mut i = self.interno.lock().unwrap();
            if let Some(a) = i.attivo.as_mut().filter(|a| a.chain_id == s.chain_id && a.epoch == s.assign_epoch) {
                a.custom_download = None;
                a.last = s.clone();
                if let Some(slot) = slot {
                    slot.send(s);
                }
            }
        }
        self.notify();
    }

    async fn assign(self: &Arc<Self>, a: StageAssign) {
        let status = self.start_assignment(&a).await;
        self.interno.lock().unwrap().pending_assignments -= 1;
        if let Some(status) = status {
            self.finish_assignment(&a);
            self.send_status(status).await;
        }
    }

    /// A failed launch returns a terminal status. A running child owns completion.
    async fn start_assignment(self: &Arc<Self>, a: &StageAssign) -> Option<StageStatus> {
        let key = (a.chain_id.clone(), a.assign_epoch);
        if self.interno.lock().unwrap().closed.contains(&key) {
            return None;
        }
        let failed = |e: anyhow::Error| self.make_status(a, State::Failed, &format!("{e:#}"), 0, 0.0);
        let stopped = || self.make_status(a, State::Stopped, "assignment cancelled", 0, 0.0);
        // An agent owns one active stage, so classify duplicates before launching another.
        let previous = {
            let i = self.interno.lock().unwrap();
            i.attivo.as_ref().map(|p| (p.chain_id.clone(), p.epoch))
        };
        if let Some((chain, epoch)) = &previous {
            if chain != &a.chain_id {
                let m = format!("node already hosts a stage for chain {chain}");
                return Some(self.make_status(a, State::Failed, &m, 0, 0.0));
            }
            if a.assign_epoch < *epoch {
                warn!(chain = %chain, new = a.assign_epoch, current = epoch, "ignored stale assignment");
                return None;
            }
            if a.assign_epoch == *epoch {
                self.renew(a).await;
                return None;
            }
        }
        // Validate the assignment before allocating child resources.
        let room_capability = match self.room_capability(a) {
            Ok(cap) => cap,
            Err(error) => return Some(failed(error)),
        };
        let (role, source) = match self.controlla(a) {
            Ok(x) => x,
            Err(e) => return Some(failed(e)),
        };
        if previous.is_some() {
            self.stop_active("stage reassigned").await;
        }
        let tls_args = match self.tls_arguments(a).and_then(|args| {
            if !a.capability.is_empty() {
                self.write_capability(a)?;
            }
            Ok(args)
        }) {
            Ok(args) => args,
            Err(error) => return Some(failed(error)),
        };
        let custom_download = Some(CustomDownloadView {
            model_id: a.model.as_ref().unwrap().model_id.clone(),
            repo: source.source.repo.clone(),
            room_id: a.room_id.clone(),
            layer_start: a.layer_start,
            layer_end: u32::try_from(a.layer_end).ok(),
            bytes: 0,
            total_bytes: 0,
        });
        let initial = State::Downloading;
        let (ferma_tx, ferma_rx) = oneshot::channel::<String>();
        let (fin_tx, fin_rx) = watch::channel(false);
        {
            let mut i = self.interno.lock().unwrap();
            if i.closed.contains(&key) {
                return Some(stopped());
            }
            i.attivo = Some(Attivo {
                chain_id: a.chain_id.clone(),
                role,
                stage_index: a.stage_index,
                n_stages: a.n_stages,
                slots: a.slots,
                epoch: a.assign_epoch,
                engine_profile: a.engine_profile.clone(),
                parking: (a.park_ttl_s, a.park_grace_s),
                model: a.model.clone(),
                room_id: a.room_id.clone(),
                ctx_per_slot: a.ctx_per_slot,
                groups: a.groups,
                n_batch: a.n_batch,
                state_format: a.state_format.clone(),
                room_capability,
                layer_start: a.layer_start,
                layer_end: a.layer_end,
                custom_source: a.custom_source.clone(),
                custom_download,
                download_sent: None,
                ferma: Some(ferma_tx),
                finito: fin_rx,
                last: status_message(a, initial, "", 0, 0.0),
                closing: false,
            });
        }
        let s2 = self.clone();
        let a = a.clone();
        tokio::spawn(async move {
            let status = s2
                .vita(&a, role, source, tls_args, ferma_rx)
                .await;
            s2.finish_assignment(&a);
            s2.report_exit(&a, status).await;
            let _ = fin_tx.send(true);
        });
        None
    }

    fn finish_assignment(&self, a: &StageAssign) {
        self.interno.lock().unwrap().closed.insert((a.chain_id.clone(), a.assign_epoch));
    }

    async fn renew(&self, a: &StageAssign) {
        let (unchanged, is_room) = {
            let i = self.interno.lock().unwrap();
            let Some(active) = i.attivo.as_ref()
                .filter(|active| active.chain_id == a.chain_id && active.epoch == a.assign_epoch && !active.closing)
            else { return };
            let same = active.engine_profile == a.engine_profile
                && active.ctx_per_slot == a.ctx_per_slot
                && active.slots == a.slots
                && active.stage_index == a.stage_index
                && active.n_stages == a.n_stages
                && active.groups == a.groups
                && active.n_batch == a.n_batch
                && active.state_format == a.state_format
                && ruolo_di(a).ok() == Some(active.role)
                && active.parking == (a.park_ttl_s, a.park_grace_s)
                && active.room_id == a.room_id
                && active.model == a.model
                && active.layer_start == a.layer_start
                && active.layer_end == a.layer_end
                && active.custom_source == a.custom_source
                && (self.cfg.in_chiaro || !a.capability.is_empty());
            (same, !active.room_id.is_empty())
        };
        let renewed = self.room_capability(a);
        let unchanged_room = renewed.as_ref().is_ok_and(|new| {
            let i = self.interno.lock().unwrap();
            i.attivo.as_ref().is_some_and(|active| match (&active.room_capability, new) {
                (Some(old), Some(new)) => {
                    old.chain_id == new.chain_id
                        && old.assign_epoch == new.assign_epoch
                        && old.room_id == new.room_id
                        && old.stages == new.stages
                        && new.expires_unix >= old.expires_unix
                }
                (None, None) => true,
                _ => false,
            })
        });
        if !unchanged || !unchanged_room {
            let message = "cannot change engine_profile or parking settings, room, model, layer range, custom source or TLS on renewal";
            let mut status = status_message(a, State::Failed, message, 0, 0.0);
            if is_room {
                // Close room admission at once so a tampered renewal cannot leave an invalid stage open.
                self.close_assignment(&a.chain_id, a.assign_epoch);
                status.error = "room stage failed".into();
            }
            self.send_status(status).await;
            return;
        }
        if !a.capability.is_empty() {
            if let Err(error) = self.write_capability(a) {
                warn!(chain = %a.chain_id, "could not write the renewed capability: {error:#}");
                return;
            }
        }
        if let Some(slot) = self.status_slot().await {
            let mut i = self.interno.lock().unwrap();
            if let Some(active) = i.attivo.as_mut()
                .filter(|active| active.chain_id == a.chain_id && active.epoch == a.assign_epoch && !active.closing)
            {
                active.room_capability = renewed.unwrap();
                if active.last.state() == State::Downloading {
                    // Renewals share the download reporting budget.
                    if !active.download_update_due() {
                        return;
                    }
                    active.download_sent();
                }
                slot.send(active.last.clone());
            }
        }
    }

    fn controlla(&self, a: &StageAssign) -> Result<(Role, ValidatedCustomSource)> {
        let (role, profile) = validate(&self.cfg, a)?;
        if a.capability.is_empty() && (!self.cfg.in_chiaro || !a.room_id.is_empty()) {
            bail!("Rejecting StageAssign without a signed capability; stage links must use TLS");
        }
        anyhow::ensure!(!self.cfg.extra_args.iter().any(|arg| matches!(arg.split('=').next(),
            Some("--log-top" | "--log-experts" | "--log-mtp" | "--dump-activations-dir" | "--log-llama"))),
            "stage diagnostics are unavailable for rooms");
        let source = a.custom_source.as_ref().context("StageAssign requires custom_source")?;
        anyhow::ensure!(
            self.custom_cache().is_some(),
            "custom model cache is unavailable"
        );
        let source = gguf_partial::validate_custom_source(a.model.as_ref(), source)?;
        if profile.mtp && profile.draft_max_tokens != 1 {
            bail!("custom MTP drafting needs depth 1");
        }
        if profile.ngram && source.tail_mtp.is_some() {
            bail!("custom stages cannot use ngram drafting with a separate draft file");
        }
        if self.cfg.extra_args.iter().any(|arg| arg.split('=').next() == Some("--timeout-s")) {
            bail!("--timeout-s cannot override the custom stage startup deadline");
        }
        if !self.cfg.stage_bin.exists() {
            bail!("publicompute-stage not found");
        }
        if a.layer_end < -1 || (a.layer_end < 0 && role != Role::Tail) || (a.layer_start == 0) != (role == Role::Head) {
            bail!("invalid layer range for custom stage role");
        }
        Ok((role, source))
    }

    async fn release(&self, r: StageRelease) {
        let combacia = {
            let i = self.interno.lock().unwrap();
            i.attivo.as_ref().is_some_and(|a| a.chain_id == r.chain_id && r.assign_epoch >= a.epoch)
        };
        if combacia {
            let reason = if r.reason.is_empty() { "released by the coordinator" } else { r.reason.as_str() };
            self.stop_active(reason).await;
        } else {
            info!(chain = %r.chain_id, epoch = r.assign_epoch, "ignoring StageRelease without a matching stage");
        }
    }

    /// Stop the active stage and wait for its task to report completion.
    async fn stop_active(&self, reason: &str) {
        let (ferma, mut finito) = {
            let mut i = self.interno.lock().unwrap();
            match i.attivo.as_mut() {
                Some(a) => (a.ferma.take(), a.finito.clone()),
                None => return,
            }
        };
        if let Some(f) = ferma {
            let _ = f.send(reason.to_string());
        }
        let _ = finito.wait_for(|f| *f).await;
    }

    /// Prepare the weights and drive the child through its final lifecycle update.
    async fn vita(
        self: &Arc<Self>,
        a: &StageAssign,
        role: Role,
        source: ValidatedCustomSource,
        tls_args: Vec<String>,
        mut ferma: oneshot::Receiver<String>,
    ) -> StageStatus {
        let t0 = Instant::now();
        let porta = if role == Role::Head { 0 } else { porta_di(&a.listen_addr, "listen_addr").unwrap_or(0) as u32 };
        let load_timeout = self.cfg.load_timeout.max(self.cfg.custom_load_timeout);
        let deadline = tokio::time::Instant::now() + load_timeout;
        let stopped = |reason: std::result::Result<String, oneshot::error::RecvError>| {
            self.make_status(a, State::Stopped, &reason.unwrap_or_else(|_| "agent stopped".into()), 0, 0.0)
        };
        let failed = |message: &str| self.make_status(a, State::Failed, message, 0, t0.elapsed().as_secs_f64());
        let timed_out = || failed(&format!("loading exceeded {} s", load_timeout.as_secs()));
        // Keep the cache entry alive until the process has exited.
        let (resolved_model, stage_gpu_weight_bytes, resolved_layer_end, _active_guard) = {
            let entry = CustomCacheEntry {
                model_fp: source.model_fp.clone(), model_id: a.model.as_ref().unwrap().model_id.clone(),
                repo: source.source.repo.clone(), room_id: a.room_id.clone(),
                layer_start: a.layer_start, layer_end: u32::try_from(a.layer_end).unwrap_or(0),
                bytes: 0, ended_at: 0, status: CleanupStatus::Pending,
            };
            let guard = match self.custom_cache().unwrap().mark_active(entry) {
                Ok(guard) => guard,
                Err(error) => {
                    warn!(%error, "could not mark the custom stage active");
                    return failed("could not open the custom model cache");
                }
            };
            self.notify();
            let progress = custom::Progress::new(self, a);
            tokio::select! {
                biased;
                reason = &mut ferma => return stopped(reason),
                _ = tokio::time::sleep_until(deadline) => return timed_out(),
                _ = progress.start() => {}
            }
            let cancel = AtomicBool::new(false);
            let result = {
                let mut report = |done, total| progress.update(done, total);
                let prepare = self.prepare_custom(a, role, &source, &guard, &cancel, &mut report);
                tokio::pin!(prepare);
                tokio::select! {
                    biased;
                    reason = &mut ferma => {
                        cancel.store(true, Ordering::Relaxed);
                        let _ = prepare.await;
                        return stopped(reason);
                    }
                    _ = tokio::time::sleep_until(deadline) => {
                        cancel.store(true, Ordering::Relaxed);
                        let _ = prepare.await;
                        return timed_out();
                    }
                    result = &mut prepare => result,
                }
            };
            let prepared = match result {
                Ok(prepared) => prepared,
                Err(RecomposeError::Cancelled) => return status_message(a, State::Stopped, "model download cancelled", 0, 0.0),
                Err(RecomposeError::Io(error)) => {
                    warn!(%error, "custom model file operation failed");
                    return failed("could not read or write the custom model cache");
                }
                Err(error) => return failed(&error.to_string()),
            };
            guard.set_prepared(prepared.layer_end);
            self.set_active_custom_completion(ActiveCustomCompletion {
                model_fp: source.model_fp.clone(),
                assignment: a.clone(),
                validated: source.clone(),
                layer_start: a.layer_start,
                layer_end: prepared.layer_end,
            });
            self.notify();
            if let Err(error) = check_draft_architecture(a, &prepared.architecture) {
                self.clear_active_custom_completion();
                return failed(&error.to_string());
            }
            tokio::select! {
                biased;
                reason = &mut ferma => {
                    self.clear_active_custom_completion();
                    return stopped(reason);
                }
                _ = tokio::time::sleep_until(deadline) => {
                    self.clear_active_custom_completion();
                    return timed_out();
                }
                _ = progress.finish() => {}
            }
            (prepared.model, prepared.weight_bytes, Some(prepared.layer_end), guard)
        };
        let _completion_guard = CompletionContextGuard(self);
        let (per_stadio, _bridge_guard) = tokio::select! {
            biased;
            reason = &mut ferma => return stopped(reason),
            _ = tokio::time::sleep_until(deadline) => return timed_out(),
            result = self.connect_bridge(a, role) => match result {
                Ok(bridge) => bridge,
                Err(error) => return failed(&format!("{error:#}")),
            }
        };
        let mut args = match arguments_with_model(&self.cfg, &per_stadio, &resolved_model, load_timeout, resolved_layer_end) {
            Ok(args) => args,
            Err(error) => return failed(&format!("{error:#}")),
        };
        args.extend(tls_args);
        let monitored_gpu = self.cfg.gpu_device.as_ref().and_then(|device| match &device.borrow().device {
            gpu::Device::Ready(uuid) => Some(uuid.clone()),
            _ => None,
        });
        let explicit_gpu = self.cfg.env.iter().find(|(name, _)| name == "CUDA_VISIBLE_DEVICES").map(|(_, value)| value.as_str());
        let child_gpu = explicit_gpu.is_none().then_some(monitored_gpu.as_deref()).flatten();
        let gpu_uuid = explicit_gpu.filter(|value| value.starts_with("GPU-") && !value.contains(','))
            .or(monitored_gpu.as_deref());
        let vram_baseline = tokio::select! {
            biased;
            reason = &mut ferma => return stopped(reason),
            _ = tokio::time::sleep_until(deadline) => return timed_out(),
            baseline = async {
                if self.cfg.vram_probe.is_none() && gpu_uuid.is_some() {
                    gpu::stable_vram_baseline(gpu_uuid).await
                } else {
                    None
                }
            } => baseline,
        };
        tokio::select! {
            biased;
            reason = &mut ferma => return stopped(reason),
            _ = tokio::time::sleep_until(deadline) => return timed_out(),
            _ = self.report(status_message(a, State::Loading, "", 0, 0.0)) => {}
        }
        let log_path = self.cfg.log_dir.join(format!("stage-{}-{}.log", nome_file(&a.chain_id), a.assign_epoch));
        #[cfg(test)]
        {
            *self.last_stage_args.lock().unwrap() = args.clone();
        }
        let started = tokio::select! {
            biased;
            reason = &mut ferma => {
                let reason = reason.unwrap_or_else(|_| "agent stopped".into());
                return status_message(a, State::Stopped, &reason, 0, 0.0);
            }
            _ = tokio::time::sleep_until(deadline) => return timed_out(),
            result = start(&self.cfg, &args, &log_path, role == Role::Head, child_gpu, fast_attention_eligible(a), !a.room_id.is_empty()) => result,
        };
        let StageProcess { process: mut figlio, ready: pronto_rx, recent_stderr: ultime, mut stderr_done, oom_detected } = match started {
            Ok(x) => x,
            Err(e) => {
                return status_message(a, State::Failed, &format!("could not start publicompute-stage: {e:#}"), 0, 0.0);
            }
        };
        // Waiting for child exit closes any stdin still owned by Child.
        let lifetime = if role == Role::Head { None } else { figlio.child.stdin.take() };
        let log_field = if a.room_id.is_empty() { log_path.display().to_string() } else { "none".into() };
        info!(chain = %a.chain_id, role = role.comando(), epoch = a.assign_epoch, ctx_per_slot = a.ctx_per_slot, slots = a.slots, log = %log_field, "stage started");
        let scadenza = tokio::time::sleep_until(deadline);
        tokio::pin!(scadenza);
        let esito: Outcome = {
            let pipes = if role == Role::Head {
                figlio.child.stdout.take().zip(figlio.child.stdin.take())
            } else {
                None
            };
            let attesa_pronto = async {
                match pipes {
                    Some((reader, writer)) => head_ready(reader, writer).await.map(Some),
                    None if role == Role::Head => bail!("head pipes unavailable"),
                    None => pronto_rx.await.context("stage stderr closed before readiness").map(|_| None),
                }
            };
            tokio::pin!(attesa_pronto);
            tokio::select! {
                result = &mut attesa_pronto => match result {
                    Ok(stream) => Outcome::Pronto(stream),
                    Err(error) => Outcome::Invalid(error),
                },
                st = figlio.child.wait() => Outcome::Uscito(st.map_err(|e| e.to_string())),
                m = &mut ferma => Outcome::Fermato(m.unwrap_or_else(|_| "agent stopped".into())),
                _ = &mut scadenza => Outcome::Scaduto,
            }
        };
        match esito {
            Outcome::Pronto(stream) => {
                let pid = figlio.child.id().unwrap_or(0);
                let usage = async {
                    let ram = self.cfg.ram_probe.unwrap_or(hardware::process_ram_bytes)(pid);
                    let vram = if let Some(probe) = self.cfg.vram_probe {
                        probe(pid)
                    } else if gpu_uuid.is_some() {
                        let per_pid = gpu::process_vram_bytes(pid, gpu_uuid).await;
                        let after = if per_pid.is_none() && vram_baseline.is_some() {
                            gpu::stable_vram_baseline(gpu_uuid).await
                        } else {
                            None
                        };
                        gpu::select_stage_vram(per_pid, vram_baseline, after, stage_gpu_weight_bytes)
                    } else {
                        0
                    };
                    (vram, ram)
                };
                let (vram_used_bytes, ram_used_bytes) = tokio::select! {
                    biased;
                    reason = &mut ferma => {
                        let status = stopped(reason);
                        self.terminate(a, &mut figlio, lifetime, &status.error).await;
                        return status;
                    }
                    status = figlio.child.wait() => {
                        self.terminate(a, &mut figlio, lifetime, "stage launcher exited").await;
                        return failed(&descrivi_uscita(status.map_err(|error| error.to_string()), &ultime));
                    }
                    usage = usage => usage,
                };
                let carico = t0.elapsed().as_secs_f64();
                let link = stream.map(|(reader, writer, buf)| HeadConnection::from_io(reader, writer, buf));
                if let Some(l) = &link {
                    self.interno.lock().unwrap().link = Some(l.clone());
                }
                let mut ready = status_message(a, State::Ready, "", porta, carico);
                ready.vram_used_bytes = vram_used_bytes;
                ready.ram_used_bytes = ram_used_bytes;
                self.report(ready).await;
                if self.download_policy() == crate::contribution::DownloadPolicy::Full {
                    let _ = self.trigger_complete_active(None);
                }
                // Once ready, watch the process and stop request. For a head, loss of
                // the service connection also ends the assignment.
                let mut caduto = link.as_ref().map(|l| l.osserva_chiusura());
                let done = async {
                    match caduto.as_mut() {
                        Some(c) => {
                            let _ = c.wait_for(|x| *x).await;
                        }
                        None => std::future::pending::<()>().await,
                    }
                };
                let exit_status = tokio::select! {
                    st = figlio.child.wait() => {
                        if let Some(link) = &link {
                            link.close();
                        }
                        self.terminate(a, &mut figlio, lifetime, "stage launcher exited").await;
                        let m = descrivi_uscita(st.map_err(|e| e.to_string()), &ultime);
                        self.make_status(a, State::Failed, &m, porta, carico)
                    }
                    m = &mut ferma => {
                        let reason = m.unwrap_or_else(|_| "agent stopped".into());
                        if let Some(link) = &link {
                            link.close();
                        }
                        self.terminate(a, &mut figlio, lifetime, &reason).await;
                        self.make_status(a, State::Stopped, &reason, porta, carico)
                    }
                    _ = done => {
                        let m = "lost the connection to the head service".to_string();
                        self.terminate(a, &mut figlio, lifetime, &m).await;
                        self.make_status(a, State::Failed, &m, porta, carico)
                    }
                };
                self.abort_background_download();
                exit_status
            }
            Outcome::Invalid(error) => {
                self.terminate(a, &mut figlio, lifetime, "invalid stage readiness signal").await;
                let load_oom = load_failed_with_oom(&mut stderr_done, &oom_detected).await;
                let message = format!("stage readiness failed: {error:#}; {}", ultime_righe(&ultime));
                StageStatus { load_oom, ..failed(&message) }
            }
            Outcome::Uscito(st) => {
                self.terminate(a, &mut figlio, lifetime, "stage launcher exited during load").await;
                let load_oom = load_failed_with_oom(&mut stderr_done, &oom_detected).await;
                let m = descrivi_uscita(st, &ultime);
                StageStatus { load_oom, ..failed(&format!("stage exited during load: {m}")) }
            }
            Outcome::Fermato(reason) => {
                self.terminate(a, &mut figlio, lifetime, &reason).await;
                if load_failed_with_oom(&mut stderr_done, &oom_detected).await {
                    StageStatus { load_oom: true, ..failed("CUDA out of memory while loading the stage") }
                } else {
                    stopped(Ok(reason))
                }
            }
            Outcome::Scaduto => {
                let m = format!("loading exceeded {} s: {}", load_timeout.as_secs(), ultime_righe(&ultime));
                self.terminate(a, &mut figlio, lifetime, "stage load timed out").await;
                status_message(a, State::Failed, &m, 0, t0.elapsed().as_secs_f64())
            }
        }
    }

    async fn report_exit(&self, a: &StageAssign, status: StageStatus) {
        self.clear_active_custom_completion();
        info!(chain = %status.chain_id, epoch = status.assign_epoch, state = ?status.state(), error = %status.error, "stage status");
        let slot = self.status_slot().await;
        {
            // Publish the terminal status before the session can observe the assignment is gone.
            let mut i = self.interno.lock().unwrap();
            if i.attivo.as_ref().is_some_and(|x| x.chain_id == a.chain_id && x.epoch == a.assign_epoch) {
                i.attivo = None;
                i.link = None;
            }
            if let Some(slot) = slot {
                slot.send(status);
            }
        }
        self.notify();
    }

    /// Escalate to SIGKILL after the grace period and reap before reporting exit.
    async fn terminate(&self, a: &StageAssign, figlio: &mut managed::Process, lifetime: Option<ChildStdin>, reason: &str) {
        info!(reason, "stopping the stage");
        let mut grace = self.cfg.stop_grace;
        drop(lifetime);
        if a.park_ttl_s > 0 {
            // Closing stdin lets a stage clear its retained host buffers on
            // its compute thread. Bound this by the usual stop grace.
            let deadline = Instant::now() + grace;
            let link = self.interno.lock().unwrap().link.clone();
            if let Ok(Ok(())) = tokio::time::timeout(grace, async {
                if let Some(link) = link {
                    link.close_input().await;
                }
                figlio.wait_for_exit("publicompute-stage").await
            }).await {
                return;
            }
            grace = deadline.saturating_duration_since(Instant::now());
        }
        if let Err(error) = managed::stop(figlio, grace, self.cfg.kill_wait, "publicompute-stage").await {
            self.close_assignment(&a.chain_id, a.assign_epoch);
            warn!(%error, "could not confirm stage group exit; waiting for it to empty");
            // Keep waiting until the entire process group has exited.
            while figlio.wait_for_exit("publicompute-stage").await.is_err() {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

enum Outcome {
    Pronto(Option<(ChildStdout, ChildStdin, BytesMut)>),
    Invalid(anyhow::Error),
    Uscito(std::result::Result<std::process::ExitStatus, String>),
    Fermato(String),
    Scaduto,
}

async fn head_ready(mut reader: ChildStdout, writer: ChildStdin) -> Result<(ChildStdout, ChildStdin, BytesMut)> {
    let mut buf = BytesMut::with_capacity(4096);
    loop {
        if let Some(message) = wire::try_decode_frame::<pb::FromHead>(&mut buf)? {
            if matches!(message.body, Some(pb::from_head::Body::Ready(_))) {
                return Ok((reader, writer, buf));
            }
            bail!("expected readiness frame from the head");
        }
        if reader.read_buf(&mut buf).await? == 0 {
            bail!("head pipe closed before readiness");
        }
    }
}

fn descrivi_uscita(st: std::result::Result<std::process::ExitStatus, String>, ultime: &Arc<Mutex<VecDeque<String>>>) -> String {
    let state = match st {
        Ok(s) => format!("exited with {s}"),
        Err(e) => format!("could not wait for the process: {e}"),
    };
    format!("{state}; last log lines: {}", ultime_righe(ultime))
}

fn ultime_righe(ultime: &Arc<Mutex<VecDeque<String>>>) -> String {
    let v = ultime.lock().unwrap();
    if v.is_empty() {
        return "(no output)".into();
    }
    v.iter().rev().take(5).rev().cloned().collect::<Vec<_>>().join(" | ")
}

fn nome_file(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect()
}

/// Encode a DER object as PEM with lines of at most 64 Base64 characters.
fn pem(etichetta: &str, der: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64 = String::with_capacity(der.len() * 4 / 3 + 4);
    for c in der.chunks(3) {
        let n = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                b64.push(A[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                b64.push('=');
            }
        }
    }
    let mut o = format!("-----BEGIN {etichetta}-----\n");
    for r in b64.as_bytes().chunks(64) {
        o.push_str(std::str::from_utf8(r).unwrap());
        o.push('\n');
    }
    o.push_str(&format!("-----END {etichetta}-----\n"));
    o
}

/// Finish writing the temporary file before renaming it so readers always
/// see a complete credential or capability.
fn write_atomic(path: &Path, dati: &[u8], _modo: u32) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    let tmp = path.with_extension("tmp");
    {
        use std::io::Write;
        #[cfg(unix)]
        let mut f = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(_modo).open(&tmp)
        }
        .with_context(|| format!("write {}", tmp.display()))?;
        #[cfg(not(unix))]
        let mut f = std::fs::File::create(&tmp).with_context(|| format!("write {}", tmp.display()))?;
        // Set the owner-only Windows ACL before writing private material.
        #[cfg(windows)]
        if _modo & 0o077 == 0 {
            crate::identity::acl::riserva_all_utente(&tmp)?;
        }
        f.write_all(dati)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path).with_context(|| format!("rename {}", tmp.display()))?;
    Ok(())
}

#[cfg(test)]
pub(crate) fn porta_libera() -> Result<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

/// Spawn the stage, retain recent stderr for diagnostics and watch for its readiness line.
async fn load_failed_with_oom(stderr_done: &mut oneshot::Receiver<()>, oom: &AtomicBool) -> bool {
    let _ = tokio::time::timeout(Duration::from_millis(500), stderr_done).await;
    oom.load(Ordering::Acquire)
}

struct StageProcess {
    process: managed::Process,
    ready: oneshot::Receiver<()>,
    recent_stderr: Arc<Mutex<VecDeque<String>>>,
    stderr_done: oneshot::Receiver<()>,
    oom_detected: Arc<AtomicBool>,
}

/// Engine switch for long quantized caches: on only when the value is exactly "1".
const FAST_ATTENTION_ENV: &str = "PUBLICOMPUTE_FA_FAST";

/// The CUDA fast-attention lane applies to stages with q4_0 keys and values.
/// Operators can still override it with `PUBLICOMPUTE_FA_FAST=0`.
fn fast_attention_eligible(a: &StageAssign) -> bool {
    engine_profile(a).is_ok_and(|p| p.cache_type_k == "q4_0" && p.cache_type_v == "q4_0")
}

/// Eligible stages get the switch unless the operator set a value, such as 0 to turn it off.
/// The others never see it, even if the agent inherited it.
fn set_fast_attention(cmd: &mut Command, eligible: bool, env: &[(String, String)], inherited: Option<OsString>) {
    if !eligible {
        cmd.env_remove(FAST_ATTENTION_ENV);
        return;
    }
    let configured = env.iter().rev().find(|(name, _)| name == FAST_ATTENTION_ENV).map(|(_, value)| value.into());
    cmd.env(FAST_ATTENTION_ENV, configured.or(inherited).unwrap_or_else(|| "1".into()));
}

async fn start(cfg: &StagesConfig, args: &[String], log_path: &Path, use_pipes: bool, gpu: Option<&str>, fast_attention: bool, private_room: bool) -> Result<StageProcess> {
    let mut log = if private_room {
        None
    } else {
        tokio::fs::create_dir_all(&cfg.log_dir).await.with_context(|| format!("create {}", cfg.log_dir.display()))?;
        Some(tokio::fs::OpenOptions::new().create(true).append(true).open(log_path).await.with_context(|| format!("open {}", log_path.display()))?)
    };
    let mut cmd = Command::new(&cfg.stage_bin);
    cmd.args(args).envs(cfg.env.iter().cloned()).stderr(Stdio::piped());
    set_fast_attention(&mut cmd, fast_attention, &cfg.env, std::env::var_os(FAST_ATTENTION_ENV));
    if let Some(uuid) = gpu {
        cmd.env("CUDA_VISIBLE_DEVICES", uuid);
    }
    if use_pipes {
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped());
    } else {
        let stop_on_eof = args.iter().any(|arg| arg == "--stop-on-stdin-eof");
        cmd.stdin(if stop_on_eof { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::null());
    }
    // Make the stage exit with its parent so an orphan cannot hold the GPU.
    #[cfg(target_os = "linux")]
    unsafe {
        cmd.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            Ok(())
        });
    }
    let mut figlio = managed::Process::spawn(cmd).with_context(|| format!("start {}", cfg.stage_bin.display()))?;
    let stderr = figlio.child.stderr.take().expect("stage stderr was piped");
    let (pronto_tx, pronto_rx) = oneshot::channel();
    let ultime: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    let u2 = ultime.clone();
    let (stderr_tx, stderr_done) = oneshot::channel();
    let oom_detected = Arc::new(AtomicBool::new(false));
    let oom = oom_detected.clone();
    tokio::spawn(async move {
        let mut pronto = Some(pronto_tx);
        let mut rows = BufReader::new(stderr);
        let mut line = Vec::new();
        loop {
            line.clear();
            let Ok(size) = rows.read_until(b'\n', &mut line).await else { break };
            if size == 0 {
                break;
            }
            let text = String::from_utf8_lossy(&line);
            let r = text.trim_end_matches(['\r', '\n']).to_owned();
            if gpu::is_oom_stderr_line(&r) {
                oom.store(true, Ordering::Release);
            }
            if let Some(log) = &mut log {
                let _ = log.write_all(&line).await;
            }
            if r.starts_with("[stage]") && r.contains(" ready on ") {
                if let Some(p) = pronto.take() {
                    let _ = p.send(());
                }
            }
            if private_room {
                continue;
            }
            let mut v = u2.lock().unwrap();
            if v.len() >= 20 {
                v.pop_front();
            }
            v.push_back(r);
        }
        let _ = stderr_tx.send(());
    });
    Ok(StageProcess { process: figlio, ready: pronto_rx, recent_stderr: ultime, stderr_done, oom_detected })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use publicompute_proto::common::ModelRef;
    use publicompute_proto::node::StageEngineProfile;

    pub fn profile(k: &str, v: &str, flash_attn: &str, source: &str, depth: u32) -> StageEngineProfile {
        StageEngineProfile {
            cache_type_k: k.into(),
            cache_type_v: v.into(),
            flash_attn: flash_attn.into(),
            draft_source: source.into(),
            draft_max_tokens: Some(depth),
            offload_experts_cpu: false,
            offload_experts_layer_start: None,
            moe_cache_mib: 0,
            moe_cache_cpu_share: 0.0,
            ssd_streaming: false,
            ram_expert_cache_mib: 0,
        }
    }

    /// The engine as it was before the profile existed.
    pub fn f16_profile() -> StageEngineProfile {
        profile("f16", "f16", "auto", "none", 0)
    }

    #[test]
    fn offload_experts_cpu_is_rejected_for_stage_arg_and_standard_chains() {
        assert!(validate_extra_args(&["--offload-experts-cpu".into()]).is_err());
        assert!(validate_extra_args(&["--offload-experts-cpu-layers".into()]).is_err());
        assert!(validate_extra_args(&["--offload-experts-cpu-layers=4-8".into()]).is_err());
        let dir = tempdir("offload-std-reject");
        let mut cfg = cfg_test(&dir);
        let model = ModelPaths::single(dir.join("model.gguf"));
        cfg.model = Some(model.clone());
        let mut a = assignment("c1", 1, 1, 2, 7001);
        a.layer_start = 0;
        a.layer_end = 8;
        a.custom_source = None;
        let mut p = profile("q4_0", "q4_0", "on", "none", 0);
        p.offload_experts_cpu = true;
        a.engine_profile = Some(p.clone());
        let err = arguments(&cfg, &a).unwrap_err();
        assert!(err.to_string().contains("custom_source"), "{err}");

        // On a custom stage assignment, full offload emits a layer range when layer_end is known.
        a.custom_source = Some(publicompute_proto::node::CustomStageSource::default());
        let argv = arguments(&cfg, &a).unwrap();
        let pos = argv.iter().position(|s| s == "--offload-experts-cpu-layers").expect("flag missing");
        assert_eq!(argv[pos + 1], "0-8");

        // Per-layer start without offload_experts_cpu is rejected.
        let mut p_bad = profile("q4_0", "q4_0", "on", "none", 0);
        p_bad.offload_experts_layer_start = Some(4);
        a.engine_profile = Some(p_bad);
        assert!(arguments(&cfg, &a).unwrap_err().to_string().contains("requires offload_experts_cpu"));

        // Per-layer start outside [layer_start, layer_end) is rejected.
        let mut p_low = p.clone();
        a.layer_start = 4;
        a.layer_end = 8;
        p_low.offload_experts_layer_start = Some(3);
        a.engine_profile = Some(p_low);
        assert!(arguments(&cfg, &a).unwrap_err().to_string().contains("must be >= layer_start"));

        let mut p_high = p.clone();
        p_high.offload_experts_layer_start = Some(8);
        a.engine_profile = Some(p_high);
        assert!(arguments(&cfg, &a).unwrap_err().to_string().contains("must be < layer_end"));

        // Explicit offload_experts_layer_start emits START-END with explicit layer_end.
        let mut p_partial = p.clone();
        p_partial.offload_experts_layer_start = Some(6);
        a.engine_profile = Some(p_partial);
        let argv = arguments(&cfg, &a).unwrap();
        let pos = argv.iter().position(|s| s == "--offload-experts-cpu-layers").expect("flag missing");
        assert_eq!(argv[pos + 1], "6-8");

        // Explicit offload_experts_layer_start emits START-END with layer_end = -1 and resolved_layer_end.
        a.layer_end = -1;
        let argv = arguments_with_model(&cfg, &a, &model, cfg.load_timeout, Some(10)).unwrap();
        let pos = argv.iter().position(|s| s == "--offload-experts-cpu-layers").expect("flag missing");
        assert_eq!(argv[pos + 1], "6-10");
        assert!(arguments_with_model(&cfg, &a, &model, cfg.load_timeout, None).is_err());

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn moe_cache_profile_validation_and_arguments() {
        assert!(validate_extra_args(&["--moe-cache-mib".into()]).is_err());
        assert!(validate_extra_args(&["--moe-cache-mib=2048".into()]).is_err());
        assert!(validate_extra_args(&["--moe-cache-cpu-share".into()]).is_err());
        assert!(validate_extra_args(&["--moe-cache-cpu-share=0.5".into()]).is_err());

        let dir = tempdir("moe-cache-args");
        let mut cfg = cfg_test(&dir);
        let model = ModelPaths::single(dir.join("model.gguf"));
        cfg.model = Some(model);
        let mut a = assignment("c1", 1, 1, 2, 7001);
        a.layer_start = 0;
        a.layer_end = 8;
        a.custom_source = Some(publicompute_proto::node::CustomStageSource::default());

        // moe_cache_mib = 0 emits neither flag (and normalizes -0.0 share).
        let mut p_off = profile("q4_0", "q4_0", "on", "none", 0);
        p_off.offload_experts_cpu = true;
        p_off.moe_cache_cpu_share = -0.0;
        a.engine_profile = Some(p_off);
        let argv = arguments(&cfg, &a).unwrap();
        assert!(!argv.iter().any(|s| s == "--moe-cache-mib"));
        assert!(!argv.iter().any(|s| s == "--moe-cache-cpu-share"));

        // moe_cache_mib > 0 without offload_experts_cpu is rejected.
        let mut p_no_offload = profile("q4_0", "q4_0", "on", "none", 0);
        p_no_offload.moe_cache_mib = 2048;
        a.engine_profile = Some(p_no_offload);
        assert!(arguments(&cfg, &a).unwrap_err().to_string().contains("requires offload_experts_cpu"));

        // moe_cache_cpu_share > 0 with moe_cache_mib == 0 is rejected.
        let mut p_orphan_share = profile("q4_0", "q4_0", "on", "none", 0);
        p_orphan_share.offload_experts_cpu = true;
        p_orphan_share.moe_cache_cpu_share = 0.5;
        a.engine_profile = Some(p_orphan_share);
        assert!(arguments(&cfg, &a).unwrap_err().to_string().contains("requires moe_cache_mib > 0"));

        // Out-of-range and non-finite moe_cache_cpu_share values are rejected.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
            let mut p_bad = profile("q4_0", "q4_0", "on", "none", 0);
            p_bad.offload_experts_cpu = true;
            p_bad.moe_cache_mib = 1024;
            p_bad.moe_cache_cpu_share = bad;
            a.engine_profile = Some(p_bad);
            assert!(arguments(&cfg, &a).is_err(), "expected error for moe_cache_cpu_share={bad}");
        }

        // Valid moe_cache_mib + moe_cache_cpu_share emits both flags deterministically.
        let mut p_valid = profile("q4_0", "q4_0", "on", "none", 0);
        p_valid.offload_experts_cpu = true;
        p_valid.moe_cache_mib = 2048;
        p_valid.moe_cache_cpu_share = 0.75;
        a.engine_profile = Some(p_valid);
        let argv = arguments(&cfg, &a).unwrap();
        let pos_mib = argv.iter().position(|s| s == "--moe-cache-mib").expect("--moe-cache-mib missing");
        assert_eq!(argv[pos_mib + 1], "2048");
        let pos_share = argv.iter().position(|s| s == "--moe-cache-cpu-share").expect("--moe-cache-cpu-share missing");
        assert_eq!(argv[pos_share + 1], "0.7500");

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ssd_streaming_profile_validation_and_arguments() {
        assert!(validate_extra_args(&["--ssd-streaming".into()]).is_err());
        assert!(validate_extra_args(&["--ram-expert-cache-mib".into()]).is_err());
        assert!(validate_extra_args(&["--ram-expert-cache-mib=20480".into()]).is_err());

        let dir = tempdir("ssd-streaming-args");
        let mut cfg = cfg_test(&dir);
        let model = ModelPaths::single(dir.join("model.gguf"));
        cfg.model = Some(model);
        let mut a = assignment("c1", 1, 1, 2, 7001);
        a.layer_start = 0;
        a.layer_end = 8;
        a.custom_source = Some(publicompute_proto::node::CustomStageSource::default());

        // Disabled ssd_streaming emits neither flag.
        let mut p_off = profile("q4_0", "q4_0", "on", "none", 0);
        p_off.offload_experts_cpu = true;
        p_off.moe_cache_mib = 2048;
        a.engine_profile = Some(p_off.clone());
        let argv = arguments(&cfg, &a).unwrap();
        assert!(!argv.iter().any(|s| s == "--ssd-streaming"));
        assert!(!argv.iter().any(|s| s == "--ram-expert-cache-mib"));

        // ram_expert_cache_mib > 0 without ssd_streaming is rejected.
        let mut p_orphan_ram = p_off.clone();
        p_orphan_ram.ram_expert_cache_mib = 4096;
        a.engine_profile = Some(p_orphan_ram);
        assert!(arguments(&cfg, &a).unwrap_err().to_string().contains("requires ssd_streaming"));

        // ssd_streaming without offload_experts_cpu is rejected.
        let mut p_no_offload = profile("q4_0", "q4_0", "on", "none", 0);
        p_no_offload.ssd_streaming = true;
        p_no_offload.moe_cache_mib = 2048;
        p_no_offload.ram_expert_cache_mib = 20480;
        a.engine_profile = Some(p_no_offload);
        assert!(arguments(&cfg, &a).unwrap_err().to_string().contains("requires offload_experts_cpu"));

        // ssd_streaming without moe_cache_mib is rejected.
        let mut p_no_vram_cache = profile("q4_0", "q4_0", "on", "none", 0);
        p_no_vram_cache.offload_experts_cpu = true;
        p_no_vram_cache.ssd_streaming = true;
        p_no_vram_cache.ram_expert_cache_mib = 20480;
        a.engine_profile = Some(p_no_vram_cache);
        assert!(arguments(&cfg, &a).unwrap_err().to_string().contains("requires moe_cache_mib > 0"));

        // ssd_streaming without ram_expert_cache_mib is rejected.
        let mut p_no_ram_cache = p_off.clone();
        p_no_ram_cache.ssd_streaming = true;
        a.engine_profile = Some(p_no_ram_cache);
        assert!(arguments(&cfg, &a).unwrap_err().to_string().contains("requires ram_expert_cache_mib > 0"));

        // Valid ssd_streaming emits both flags with the requested RAM cache size.
        let mut p_valid = p_off.clone();
        p_valid.ssd_streaming = true;
        p_valid.ram_expert_cache_mib = 20480;
        a.engine_profile = Some(p_valid.clone());
        let argv = arguments(&cfg, &a).unwrap();
        assert!(argv.iter().any(|s| s == "--ssd-streaming"));
        let pos_ram = argv.iter().position(|s| s == "--ram-expert-cache-mib").expect("--ram-expert-cache-mib missing");
        assert_eq!(argv[pos_ram + 1], "20480");

        // EngineProfile equality distinguishes ssd_streaming and ram_expert_cache_mib.
        let parsed_on = engine_profile(&a).unwrap();
        let mut a_off = a.clone();
        a_off.engine_profile = Some(p_off);
        let parsed_off = engine_profile(&a_off).unwrap();
        assert_ne!(parsed_on, parsed_off);
        let mut a_other_ram = a.clone();
        p_valid.ram_expert_cache_mib = 16384;
        a_other_ram.engine_profile = Some(p_valid);
        assert_ne!(parsed_on, engine_profile(&a_other_ram).unwrap());

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn stage_only_is_busy_for_network_before_the_worker_reports_loading() {
        let dir = tempdir("pending-stage-network");
        let (stages, mut rx, assign, _world, _hf) = room_stage_fixture(&dir, "pending", 3, 3, porta_libera().unwrap(), vec![]).await;
        assert!(!stages.network_busy());
        stages.queue_assignment(assign);
        assert!(stages.network_busy());
        assert!(matches!(prossimo(&mut rx).await.state(), State::Downloading | State::Loading));
        loop {
            if prossimo(&mut rx).await.state() == State::Ready {
                break;
            }
        }
        assert!(stages.network_busy());
        stages.stop_all().await;
        assert_eq!(prossimo(&mut rx).await.state(), State::Stopped);
        assert!(!stages.network_busy());
        std::fs::remove_dir_all(dir).unwrap();
    }

    async fn room_stage_fixture(
        dir: &Path,
        chain: &str,
        role_index: u32,
        n_stages: u32,
        port: u16,
        env: Vec<(&str, &str)>,
    ) -> (Arc<Stages>, mpsc::Receiver<StageStatus>, StageAssign, room_test_support::RoomWorld, gguf_partial::tests::HfMock) {
        let world = room_test_support::RoomWorld::new(dir);
        let hf = gguf_partial::tests::HfMock::layers(Duration::ZERO, gguf_partial::tests::HfReply::Normal).await;
        let cache = CustomCache::open(dir, &dir.join("models"), Duration::from_millis(50), || {})
            .await
            .unwrap();
        let node_name = match (role_index, n_stages) {
            (1, _) => "head-node",
            (i, n) if i == n => "tail-node",
            _ => "mid-node",
        };
        let identity = world.node_identity(node_name);
        let mut cfg = cfg_test(dir);
        cfg.ca_path = Some(world.ca_pem.clone());
        cfg.custom_cache = Some(cache);
        cfg.http_client = Some(hf.client());
        cfg.models_dir = dir.join("models");
        cfg.env = env.into_iter().map(|(k, v)| (k.into(), v.into())).collect();
        let stages = Stages::new(cfg);
        world.configure(&stages, &identity);
        let (tx, rx) = mpsc::channel(32);
        stages.connect_peer(tx);
        let assign = sign_room_hf(&world, &hf, chain, "room-1", 1, role_index, n_stages, port);
        (stages, rx, assign, world, hf)
    }

    fn sign_room_hf(
        world: &room_test_support::RoomWorld,
        hf: &gguf_partial::tests::HfMock,
        chain: &str,
        room: &str,
        epoch: u64,
        role_index: u32,
        n_stages: u32,
        port: u16,
    ) -> StageAssign {
        let mut a = assignment(chain, epoch, role_index, n_stages, port);
        a.room_id = room.into();
        a.model = Some(hf.model.clone());
        a.custom_source = Some(hf.source.clone());
        let cap_stages: Vec<(&str, u32, i32)> = match n_stages {
            2 => vec![("head-node", 0, 10), ("tail-node", 10, -1)],
            _ => vec![("head-node", 0, 10), ("mid-node", 10, 20), ("tail-node", 20, -1)],
        };
        let expires = crate::network::unix_seconds() as i64 + 3600;
        a.capability = world.sign_capability(chain, room, epoch, expires, &cap_stages, &hf.model.weights_sha256);
        a
    }

    async fn wait_ready(rx: &mut mpsc::Receiver<StageStatus>) -> StageStatus {
        loop {
            let s = prossimo(rx).await;
            match s.state() {
                State::Downloading | State::Loading => continue,
                State::Ready => return s,
                other => panic!("expected Ready, got {other:?}: {s:?}"),
            }
        }
    }

    /// Use the fixture binary built alongside the tests.
    pub fn fake_stage() -> PathBuf {
        let exe = std::env::current_exe().unwrap();
        let p = exe.parent().unwrap().parent().unwrap().join("fake-stage");
        assert!(p.exists(), "missing {} (cargo test builds package binaries)", p.display());
        p
    }

    pub fn cfg_test(dir: &Path) -> StagesConfig {
        let model = dir.join("finto.gguf");
        std::fs::write(&model, b"gguf finto").unwrap();
        StagesConfig {
            stage_bin: fake_stage(),
            model: Some(ModelPaths::single(model)),
            models_dir: dir.to_owned(),
            custom_cache: Some(CustomCache::empty_for_test(dir)),
            disk_reservations: Arc::default(),
            live_notify: None,
            custom_load_timeout: CUSTOM_LOAD_TIMEOUT,
            gpu_device: None,
            http_client: None,
            space_checker: Arc::new(gguf_partial::DiskSpace),
            vram_probe: None,
            ram_probe: None,
            weights_sha256: vec![7; 32],
            log_dir: dir.join("log"),
            threads: 2,
            ngl: 0,
            extra_args: vec![],
            env: vec![],
            load_timeout: Duration::from_secs(20),
            stop_grace: Duration::from_millis(600),
            kill_wait: Duration::from_secs(3),
            ca_path: None,
            tls_dir: dir.join("tls"),
            in_chiaro: true,
        }
    }

    pub fn assignment(chain: &str, epoch: u64, index: u32, n: u32, porta: u16) -> StageAssign {
        StageAssign {
            chain_id: chain.into(),
            room_id: "room-1".into(),
            stage_index: index,
            n_stages: n,
            model: Some(ModelRef { model_id: "m".into(), quantization: "q".into(), weights_sha256: vec![7; 32] }),
            custom_source: Some(CustomStageSource::default()),
            layer_start: (index - 1) * 10,
            layer_end: if index == n { -1 } else { (index * 10) as i32 },
            slots: 4,
            ctx_per_slot: 512,
            groups: 2,
            n_batch: 64,
            state_format: "fp16".into(),
            listen_addr: if index == 1 { String::new() } else { format!("127.0.0.1:{porta}") },
            next_addr: if index == n { String::new() } else { "127.0.0.1:9".into() },
            head_token_addr: "127.0.0.1:19999".into(),
            capability: vec![],
            assign_epoch: epoch,
            engine_profile: Some(f16_profile()),
            park_ttl_s: 0,
            park_grace_s: 0,
            ..Default::default()
        }
    }

    pub async fn prossimo(rx: &mut mpsc::Receiver<StageStatus>) -> StageStatus {
        tokio::time::timeout(Duration::from_secs(20), rx.recv()).await.expect("expected stage status within 20 s").expect("channel closed")
    }

    pub fn tempdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("publicompute-stadi-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn arguments_for_role() {
        let d = tempdir("argomenti");
        let cfg = StagesConfig { extra_args: vec!["--log-top".into(), "x".into(), "--ingress-max-mib".into(), "96".into()], ..cfg_test(&d) };
        let with_parking = |index, port| StageAssign {
            park_ttl_s: 900, park_grace_s: 60, ..assignment("c", 1, index, 3, port)
        };
        let head = arguments(&cfg, &with_parking(1, 0)).unwrap();
        let s = head.join(" ");
        assert_eq!(head[0], "head");
        for expected in [
            "--layer-start 0",
            "--layer-end 10",
            "--slots 4",
            "--ctx-per-slot 512",
            "--groups 2",
            "--n-batch 64",
            "--park-ttl-s 900",
            "--park-grace-s 60",
            "--state-format fp16",
            "--next 127.0.0.1:9",
            "--listen-token 127.0.0.1:19999",
            "--service-pipe",
            "--log-top x",
        ] {
            assert!(s.contains(expected), "missing \"{expected}\" in: {s}");
        }
        assert!(!s.contains("--index"), "head has an unexpected --index: {s}");
        assert!(!s.contains("--block"), "head should calculate the default block: {s}");
        let medio = arguments(&cfg, &with_parking(2, 7001)).unwrap().join(" ");
        assert!(medio.starts_with("middle ") && medio.contains("--listen 127.0.0.1:7001") && medio.contains("--next 127.0.0.1:9") && medio.contains("--index 2"), "{medio}");
        assert!(medio.contains("--ingress-max-mib 96"));
        assert!(medio.contains("--stop-on-stdin-eof"));
        let tail = arguments(&cfg, &assignment("c", 1, 3, 3, 7002)).unwrap().join(" ");
        assert!(tail.starts_with("tail ") && tail.contains("--head-token 127.0.0.1:19999") && tail.contains("--index 3") && tail.contains("--layer-end -1"), "{tail}");
        assert!(!tail.contains("--state-format"));
        assert!(arguments(&cfg, &assignment("c", 1, 1, 1, 0)).is_err(), "reject a single-stage chain");
        assert!(arguments(&cfg, &assignment("c", 1, 4, 3, 1)).is_err(), "index exceeds n_stages");
        let mut a = assignment("c", 1, 3, 3, 7002);
        a.state_format = "int4".into();
        assert!(arguments(&cfg, &a).is_err());
        let mut a = assignment("c", 1, 2, 3, 0);
        a.listen_addr = "127.0.0.1:0".into();
        assert!(arguments(&cfg, &a).is_err(), "port 0");
    }

    #[test]
    fn arguments_reject_local_slot_layout_overrides() {
        let d = tempdir("slot-layout-overrides");
        let mut cfg = cfg_test(&d);
        let a = assignment("c", 1, 1, 3, 0);
        for option in ["--slots", "--ctx-per-slot", "--groups", "--n-batch"] {
            for extra_args in [vec![option.into(), "3".into()], vec![format!("{option}=3")]] {
                cfg.extra_args = extra_args;
                let error = arguments(&cfg, &a).unwrap_err();
                assert_eq!(error.to_string(), format!("{option} cannot be passed through --stage-arg because the coordinator sets it"));
            }
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn arguments_reject_slots_above_batch() {
        let d = tempdir("slots-above-batch");
        let cfg = cfg_test(&d);
        let mut a = assignment("c", 1, 1, 3, 0);
        a.n_batch = a.slots - 1;
        assert_eq!(arguments(&cfg, &a).unwrap_err().to_string(), "slots exceed n_batch");
        std::fs::remove_dir_all(d).unwrap();
    }

    fn multi_file_config(d: &Path) -> StagesConfig {
        let mut cfg = cfg_test(d);
        for name in ["b.gguf", "head.gguf", "draft.gguf"] {
            std::fs::write(d.join(name), b"gguf").unwrap();
        }
        let model = cfg.model.as_mut().unwrap();
        model.trunk_shards = vec![d.join("b.gguf")];
        model.head_shards = vec![d.join("head.gguf")];
        model.tail_mtp = Some(d.join("draft.gguf"));
        cfg
    }

    fn flags(args: &[String], flag: &str) -> Vec<String> {
        args.windows(2).filter(|w| w[0] == flag).map(|w| w[1].clone()).collect()
    }

    #[test]
    fn arguments_route_model_files_by_role() {
        let d = tempdir("model-files-args");
        let cfg = multi_file_config(&d);
        let (b, head, draft) = (d.join("b.gguf").to_string_lossy().into_owned(), d.join("head.gguf").to_string_lossy().into_owned(), d.join("draft.gguf").to_string_lossy().into_owned());
        let model = d.join("finto.gguf").to_string_lossy().into_owned();
        let h = arguments(&cfg, &assignment("c", 1, 1, 3, 0)).unwrap();
        let m = arguments(&cfg, &assignment("c", 1, 2, 3, 7001)).unwrap();
        let t = arguments(&cfg, &assignment("c", 1, 3, 3, 7002)).unwrap();
        assert_eq!(flags(&h, "--model"), [model.clone()]);
        assert_eq!(flags(&h, "--shard"), [b.clone(), head]);
        assert_eq!(flags(&m, "--shard"), [b.clone()]);
        assert_eq!(flags(&t, "--shard"), [b]);
        assert_eq!(flags(&m, "--model"), [model]);
        assert!(flags(&h, "--mtp-model").is_empty() && flags(&m, "--mtp-model").is_empty());
        // Without MTP drafting the tail does not load the separate block.
        assert!(flags(&t, "--mtp-model").is_empty() && !t.contains(&"--mtp".to_string()));
        // A separate draft block replaces the fused one.
        let fused = |index| StageAssign { engine_profile: Some(profile("f16", "f16", "auto", "mtp", 1)), ..assignment("c", 1, index, 3, 7002) };
        let t = arguments(&cfg, &fused(3)).unwrap();
        assert_eq!(flags(&t, "--mtp-model"), [draft]);
        assert!(!t.contains(&"--mtp".to_string()));
        // Without a separate block the fused one is used.
        let mut plain = cfg_test(&d);
        plain.model.as_mut().unwrap().trunk_shards = cfg.model.as_ref().unwrap().trunk_shards.clone();
        let t = arguments(&plain, &fused(3)).unwrap();
        assert!(t.contains(&"--mtp".to_string()) && flags(&t, "--mtp-model").is_empty());
        assert!(arguments(&plain, &assignment("c", 1, 3, 3, 7002)).unwrap().iter().all(|a| !a.starts_with("--mtp")));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn arguments_pass_every_state_format() {
        let d = tempdir("state-format-args");
        let cfg = cfg_test(&d);
        for format in ["fp32", "fp16", "int8", "int8-stream"] {
            for index in [1, 2] {
                let a = StageAssign { state_format: format.into(), ..assignment("c", 1, index, 3, 7001) };
                assert_eq!(flags(&arguments(&cfg, &a).unwrap(), "--state-format"), [format]);
            }
            let tail = StageAssign { state_format: format.into(), ..assignment("c", 1, 3, 3, 7001) };
            assert!(flags(&arguments(&cfg, &tail).unwrap(), "--state-format").is_empty());
        }
        let empty = StageAssign { state_format: String::new(), ..assignment("c", 1, 1, 3, 0) };
        assert_eq!(flags(&arguments(&cfg, &empty).unwrap(), "--state-format"), ["fp32"]);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn arguments_reject_stage_arg_that_overrides_model_files() {
        let d = tempdir("model-file-overrides");
        let mut cfg = cfg_test(&d);
        let a = assignment("c", 1, 1, 3, 0);
        for option in ["--shard", "--mtp-model", "--model", "--state-format"] {
            for extra_args in [vec![option.into(), "x.gguf".into()], vec![format!("{option}=x.gguf")]] {
                cfg.extra_args = extra_args;
                let error = arguments(&cfg, &a).unwrap_err();
                assert!(error.to_string().starts_with(&format!("{option} cannot be passed through --stage-arg")), "{error}");
            }
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn arguments_carry_engine_profile_to_every_role() {
        let d = tempdir("engine-profile-args");
        let cfg = cfg_test(&d);
        let quantized = |index, n| StageAssign { engine_profile: Some(profile("q8_0", "q4_0", "on", "none", 0)), ..assignment("c", 1, index, n, 7001) };
        for index in 1..=3 {
            let s = arguments(&cfg, &quantized(index, 3)).unwrap().join(" ");
            assert!(s.contains("--cache-type-k q8_0 --cache-type-v q4_0 --flash-attn on"), "{s}");
            for absent in ["--draft-max-tokens", "--draft-source", "--mtp"] {
                assert!(!s.contains(absent), "{absent} without a draft: {s}");
            }
        }
        // f16/f16/auto/none/0 is passed explicitly too: the stage never guesses.
        let s = arguments(&cfg, &assignment("c", 1, 2, 3, 7001)).unwrap().join(" ");
        assert!(s.contains("--cache-type-k f16 --cache-type-v f16 --flash-attn auto"), "{s}");

        // With MTP every stage gets the depth, only the head the source and only the tail the block.
        for depth in 1..=4 {
            let mtp = |index, n| StageAssign { engine_profile: Some(profile("q8_0", "q8_0", "on", "mtp", depth)), ..assignment("c", 1, index, n, 7001) };
            let (head, middle, tail) = (arguments(&cfg, &mtp(1, 3)).unwrap(), arguments(&cfg, &mtp(2, 3)).unwrap(), arguments(&cfg, &mtp(3, 3)).unwrap());
            for args in [&head, &middle, &tail] {
                assert!(args.windows(2).any(|w| w[0] == "--draft-max-tokens" && w[1] == depth.to_string()), "{args:?}");
            }
            assert!(head.join(" ").contains("--draft-source mtp") && !head.contains(&"--mtp".to_string()));
            assert!(!middle.join(" ").contains("--draft-source") && !middle.contains(&"--mtp".to_string()));
            assert!(tail.contains(&"--mtp".to_string()) && !tail.join(" ").contains("--draft-source"));
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn arguments_route_ngram_drafting_by_role() {
        let d = tempdir("ngram-args");
        let mut cfg = multi_file_config(&d);
        let stage = |index| StageAssign {
            engine_profile: Some(profile("q4_0", "q4_0", "on", "ngram", 8)),
            custom_source: Some(Default::default()),
            ..assignment("c", 1, index, 3, 7001)
        };
        for index in 1..=3 {
            let args = arguments(&cfg, &stage(index)).unwrap();
            assert_eq!(flags(&args, "--draft-max-tokens"), ["8"], "{args:?}");
            assert!(args.iter().all(|a| !a.starts_with("--mtp")), "{args:?}");
            let head: &[&str] = if index == 1 { &["ngram"] } else { &[] };
            assert_eq!(flags(&args, "--draft-source"), head, "{args:?}");
            let head: &[&str] = if index == 1 { &["8"] } else { &[] };
            assert_eq!(flags(&args, "--lookup-min-match"), head, "{args:?}");
        }
        // Assignments without custom_source are rejected.
        let standard = StageAssign { custom_source: None, ..stage(1) };
        assert!(arguments(&cfg, &standard).unwrap_err().to_string().contains("custom_source"));
        for depth in [0, 4, 7, 9] {
            let a = StageAssign { engine_profile: Some(profile("q4_0", "q4_0", "on", "ngram", depth)), ..stage(1) };
            assert!(arguments(&cfg, &a).unwrap_err().to_string().contains("draft_source"), "depth {depth}");
        }
        for option in ["--draft-max-tokens", "--draft-source", "--lookup-min-match", "--mtp", "--mtp-model"] {
            for extra_args in [vec![option.into(), "1".into()], vec![format!("{option}=1")]] {
                cfg.extra_args = extra_args;
                for index in 1..=3 {
                    let error = arguments(&cfg, &stage(index)).unwrap_err().to_string();
                    assert!(error.starts_with(&format!("{option} cannot be passed through --stage-arg")), "{error}");
                }
            }
        }
        // MTP keeps accepting its own match length.
        cfg.extra_args = vec!["--lookup-min-match".into(), "0".into()];
        let mtp = StageAssign { engine_profile: Some(profile("f16", "f16", "auto", "mtp", 1)), ..assignment("c", 1, 1, 3, 0) };
        assert_eq!(flags(&arguments(&cfg, &mtp).unwrap(), "--lookup-min-match"), ["0"]);

        for architecture in ["llama", "qwen3"] {
            check_draft_architecture(&stage(1), architecture).unwrap();
        }
        for architecture in ["qwen3moe", "qwen4exp", "qwen35moe", "mistral3", "deepseek4", "nemochonk"] {
            assert!(check_draft_architecture(&stage(1), architecture).is_err(), "{architecture}");
            check_draft_architecture(&assignment("c", 1, 1, 3, 0), architecture).unwrap();
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn custom_tail_drafts_from_a_draft_file_or_the_fused_block() {
        let d = tempdir("custom-draft-args");
        let tail = StageAssign {
            engine_profile: Some(profile("q4_0", "q4_0", "on", "mtp", 1)),
            custom_source: Some(Default::default()),
            ..assignment("c", 1, 3, 3, 7001)
        };
        let args = arguments(&multi_file_config(&d), &tail).unwrap();
        assert_eq!(flags(&args, "--mtp-model"), [d.join("draft.gguf").to_string_lossy().into_owned()]);
        assert!(!args.contains(&"--mtp".to_string()));

        let args = arguments(&cfg_test(&d), &tail).unwrap();
        assert!(args.contains(&"--mtp".to_string()) && flags(&args, "--mtp-model").is_empty(), "{args:?}");

        check_draft_architecture(&tail, "qwen4exp").unwrap();
        check_draft_architecture(&tail, "nemochonk").unwrap();
        assert!(check_draft_architecture(&tail, "llama").is_err());
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn fast_attention_follows_q4_cache_and_explicit_value() {
        let stage = |k: &str, v: &str| StageAssign { engine_profile: Some(profile(k, v, "on", "none", 0)), ..assignment("c", 1, 2, 3, 7001) };
        // Some(None) is a removed variable, so an inherited value cannot reach the child.
        let child_value = |a: &StageAssign, env: &[(&str, &str)], inherited: Option<&str>| {
            let env: Vec<(String, String)> = env.iter().map(|&(name, value)| (name.into(), value.into())).collect();
            let mut cmd = Command::new("unused");
            cmd.envs(env.iter().cloned());
            set_fast_attention(&mut cmd, fast_attention_eligible(a), &env, inherited.map(OsString::from));
            let value = cmd.as_std().get_envs().find(|(name, _)| *name == FAST_ATTENTION_ENV).map(|(_, value)| value.map(|v| v.to_str().unwrap().to_owned()));
            value
        };
        let set = |value: &str| Some(Some(value.to_owned()));
        let q4 = stage("q4_0", "q4_0");
        let custom = StageAssign { custom_source: Some(Default::default()), ..q4.clone() };
        for a in [&q4, &custom] {
            assert_eq!(child_value(a, &[], None), set("1"));
            assert_eq!(child_value(a, &[], Some("0")), set("0"));
            assert_eq!(child_value(a, &[(FAST_ATTENTION_ENV, "0")], None), set("0"));
            assert_eq!(child_value(a, &[(FAST_ATTENTION_ENV, "0")], Some("1")), set("0"));
        }
        let others = [("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q8_0")].map(|(k, v)| stage(k, v));
        for a in &others {
            assert_eq!(child_value(a, &[], None), Some(None), "{a:?}");
            assert_eq!(child_value(a, &[(FAST_ATTENTION_ENV, "1")], Some("1")), Some(None), "{a:?}");
        }
    }

    #[test]
    fn arguments_treat_absent_engine_profile_as_f16() {
        let d = tempdir("engine-profile-absent");
        let cfg = cfg_test(&d);
        let a = StageAssign { engine_profile: None, ..assignment("c", 1, 1, 3, 0) };
        let s = arguments(&cfg, &a).unwrap().join(" ");
        assert!(s.contains("--cache-type-k f16 --cache-type-v f16 --flash-attn auto"), "{s}");
        for absent in ["--draft-max-tokens", "--draft-source", "--mtp"] {
            assert!(!s.contains(absent), "{absent} in: {s}");
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn arguments_reject_invalid_engine_profile() {
        let d = tempdir("engine-profile-invalid");
        let cfg = cfg_test(&d);
        let with = |p: StageEngineProfile| StageAssign { engine_profile: Some(p), ..assignment("c", 1, 1, 3, 0) };
        let error = |p: StageEngineProfile| arguments(&cfg, &with(p)).unwrap_err().to_string();
        assert!(error(profile("q5_0", "f16", "auto", "none", 0)).contains("cache_type_k"));
        assert!(error(profile("f16", "bf16", "auto", "none", 0)).contains("cache_type_v"));
        assert!(error(profile("f16", "f16", "yes", "none", 0)).contains("flash_attn"));
        assert!(error(profile("f16", "q8_0", "off", "none", 0)).contains("requires flash_attn \"on\""));
        assert!(error(profile("f16", "q8_0", "auto", "none", 0)).contains("requires flash_attn \"on\""));
        assert!(error(profile("f16", "q4_0", "auto", "none", 0)).contains("requires flash_attn \"on\""));
        assert!(error(profile("f16", "f16", "auto", "mtp", 0)).contains("draft_source"));
        assert!(error(profile("f16", "f16", "auto", "none", 1)).contains("draft_source"));
        assert!(error(profile("f16", "f16", "auto", "mtp", 5)).contains("draft_source"));
        let mut missing_depth = f16_profile();
        missing_depth.draft_max_tokens = None;
        assert!(error(missing_depth).contains("draft_max_tokens is missing"));
        let mut missing_k = f16_profile();
        missing_k.cache_type_k.clear();
        assert!(error(missing_k).contains("cache_type_k"));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn arguments_reject_overrides_of_engine_profile_and_model() {
        let d = tempdir("engine-profile-overrides");
        let mut cfg = cfg_test(&d);
        let a = assignment("c", 1, 3, 3, 7002);
        for option in ["--model", "--cache-type-k", "--cache-type-v", "--flash-attn", "--draft-max-tokens", "--draft-source", "--mtp"] {
            for extra_args in [vec![option.into(), "x".into()], vec![format!("{option}=x")], vec![option.into()]] {
                cfg.extra_args = extra_args;
                let error = arguments(&cfg, &a).unwrap_err().to_string();
                assert_eq!(error, format!("{option} cannot be passed through --stage-arg because the agent or the engine profile sets it"));
            }
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn pem_round_trip() {
        use rustls::pki_types::{pem::PemObject, CertificateDer};
        for n in [0usize, 1, 2, 3, 4, 5, 63, 64, 65, 300, 301, 302] {
            let der: Vec<u8> = (0..n).map(|i| (i * 7 + 3) as u8).collect();
            let p = pem("CERTIFICATE", &der);
            let v: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(p.as_bytes()).collect::<Result<_, _>>().unwrap();
            if n == 0 {
                continue;
            }
            assert_eq!(v.len(), 1);
            assert_eq!(v[0].as_ref(), der.as_slice(), "n = {n}");
        }
    }

    #[tokio::test]
    async fn tail_reports_loading_ready_and_stopped_on_release() {
        let d = tempdir("tail");
        let porta = porta_libera().unwrap();
        let (stages, mut rx, base, world, hf) = room_stage_fixture(&d, "catena-1", 3, 3, porta, vec![]).await;
        let assign = StageAssign { park_ttl_s: 900, park_grace_s: 60, ..sign_room_hf(&world, &hf, "catena-1", "room-1", 3, 3, 3, porta) };
        let _ = base;
        stages.queue_assignment(assign.clone());
        let s = wait_ready(&mut rx).await;
        assert_eq!((s.state(), s.assign_epoch, s.chain_id.as_str()), (State::Ready, 3, "catena-1"));
        assert_eq!(s.port, porta as u32);
        assert!(s.load_seconds > 0.0);
        // A duplicate announces the existing stage without spawning another child.
        stages.queue_assignment(assign);
        assert_eq!(prossimo(&mut rx).await.state(), State::Ready);
        // A conflicting assignment must leave the active chain alone.
        stages.queue_assignment(sign_room_hf(&world, &hf, "altra", "room-1", 1, 3, 3, porta_libera().unwrap()));
        let s = prossimo(&mut rx).await;
        assert_eq!((s.state(), s.chain_id.as_str()), (State::Failed, "altra"));
        assert_eq!(s.error, "room stage failed");
        assert!(stages.last_raw_error().contains("catena-1"));
        // A release must match the active epoch before it can stop the stage.
        stages.queue_release(StageRelease { chain_id: "catena-1".into(), assign_epoch: 2, reason: "vecchio".into() });
        stages.queue_release(StageRelease { chain_id: "catena-1".into(), assign_epoch: 3, reason: "chain dissolved".into() });
        let s = prossimo(&mut rx).await;
        assert_eq!(s.state(), State::Stopped, "{s:?}");
        assert_eq!(s.error, "room stage stopped");
        assert!(stages.last_raw_error().contains("chain dissolved"));
        assert!(!d.join("log/stage-catena-1-3.log").exists());
        // A later epoch can be assigned after the current stage exits.
        stages.queue_assignment(sign_room_hf(&world, &hf, "catena-1", "room-1", 4, 3, 3, porta_libera().unwrap()));
        assert_eq!(wait_ready(&mut rx).await.state(), State::Ready);
        stages.stop_all().await;
        assert_eq!(prossimo(&mut rx).await.state(), State::Stopped);
    }

    #[tokio::test]
    async fn new_epoch_stops_previous_assignment() {
        let d = tempdir("riass");
        let (stages, mut rx, assign, world, hf) = room_stage_fixture(&d, "c", 2, 3, porta_libera().unwrap(), vec![]).await;
        stages.queue_assignment(assign);
        assert_eq!(wait_ready(&mut rx).await.state(), State::Ready);
        stages.queue_assignment(sign_room_hf(&world, &hf, "c", "room-1", 2, 2, 3, porta_libera().unwrap()));
        let s = prossimo(&mut rx).await;
        assert_eq!((s.state(), s.assign_epoch), (State::Stopped, 1));
        let s = wait_ready(&mut rx).await;
        assert_eq!((s.state(), s.assign_epoch), (State::Ready, 2));
        stages.stop_all().await;
    }

    #[tokio::test]
    async fn running_stage_exit_reports_failure_without_restart() {
        let d = tempdir("muore");
        let (stages, mut rx, assign, _world, _hf) = room_stage_fixture(
            &d, "c", 3, 3, porta_libera().unwrap(), vec![("FAKE_STAGE_EXIT_AFTER_MS", "1500")],
        ).await;
        stages.queue_assignment(assign);
        assert_eq!(wait_ready(&mut rx).await.state(), State::Ready);
        let s = prossimo(&mut rx).await;
        assert_eq!(s.state(), State::Failed, "{s:?}");
        assert_eq!(s.error, "room stage failed");
        assert!(stages.last_raw_error().contains("exited"), "{}", stages.last_raw_error());
        // A failed child remains stopped until a coordinator assignment.
        assert!(tokio::time::timeout(Duration::from_millis(1500), rx.recv()).await.is_err());
        assert!(stages.ultimo_stato().is_none(), "exited stage is still active");
    }

    #[tokio::test]
    async fn stage_ignoring_sigterm_is_killed() {
        let d = tempdir("kill");
        let (stages, mut rx, assign, _world, _hf) = room_stage_fixture(
            &d, "c", 3, 3, porta_libera().unwrap(), vec![("FAKE_STAGE_IGNORE_TERM", "1")],
        ).await;
        stages.queue_assignment(assign);
        assert_eq!(wait_ready(&mut rx).await.state(), State::Ready);
        let t = Instant::now();
        stages.stop_all().await;
        assert!(t.elapsed() >= Duration::from_millis(500), "waited too long for SIGTERM: {:?}", t.elapsed());
        assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
        assert_eq!(prossimo(&mut rx).await.state(), State::Stopped);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn forced_stop_reaps_stage_before_returning() {
        let d = tempdir("kill-reap");
        let cfg = StagesConfig {
            env: vec![("FAKE_STAGE_IGNORE_TERM".into(), "1".into())],
            kill_wait: Duration::ZERO,
            ..cfg_test(&d)
        };
        let assign = assignment("c", 1, 3, 3, porta_libera().unwrap());
        let args = arguments(&cfg, &assign).unwrap();
        let StageProcess { process: mut child, ready, .. } = start(&cfg, &args, &cfg.log_dir.join("reap.log"), false, None, false, false).await.unwrap();
        let pid = child.child.id().unwrap();
        tokio::time::timeout(Duration::from_secs(5), ready).await.unwrap().unwrap();
        let stages = Stages::new(cfg);
        stages.terminate(&assign, &mut child, None, "test").await;
        assert_stage_reaped(&child, pid);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn forced_stop_reaps_stage_that_ignores_release_eof() {
        use std::os::unix::process::ExitStatusExt;

        let d = tempdir("kill-reap-after-eof");
        let cfg = StagesConfig { kill_wait: Duration::ZERO, ..cfg_test(&d) };
        let assign = StageAssign { park_ttl_s: 900, ..assignment("c", 1, 3, 3, 0) };
        let script = r#"
trap '' TERM
printf 'ready\n'
while IFS= read -r line; do :; done
printf 'eof\n'
exec sleep 60
"#;
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", script]).stdin(Stdio::piped()).stdout(Stdio::piped());
        let mut child = managed::Process::spawn(cmd).unwrap();
        let pid = child.child.id().unwrap();
        let lifetime = child.child.stdin.take().unwrap();
        let mut lines = BufReader::new(child.child.stdout.take().unwrap()).lines();
        let ready = tokio::time::timeout(Duration::from_secs(5), lines.next_line()).await.unwrap().unwrap();
        assert_eq!(ready.as_deref(), Some("ready"));

        let grace = cfg.stop_grace;
        let stages = Stages::new(cfg);
        let started = Instant::now();
        tokio::time::timeout(Duration::from_secs(5), stages.terminate(&assign, &mut child, Some(lifetime), "test"))
            .await.unwrap();
        assert!(started.elapsed() >= grace);
        assert_stage_reaped(&child, pid);
        assert_eq!(child.child.wait().await.unwrap().signal(), Some(libc::SIGKILL));
        assert_eq!(lines.next_line().await.unwrap().as_deref(), Some("eof"));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[cfg(unix)]
    fn assert_stage_reaped(child: &managed::Process, pid: u32) {
        assert!(child.child.id().is_none());
        assert_eq!(unsafe { libc::waitpid(pid as libc::pid_t, std::ptr::null_mut(), libc::WNOHANG) }, -1);
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::ECHILD));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn invalid_or_missing_readiness_does_not_report_ready() {
        for setting in ["FAKE_STAGE_NO_READY", "FAKE_STAGE_INVALID_READY"] {
            let dir = tempdir("head-invalid");
            let (stages, mut rx, assign, _world, _hf) = room_stage_fixture(
                &dir, "c", 1, 2, 0, vec![(setting, "1")],
            ).await;
            stages.queue_assignment(assign);
            let failed = loop {
                let s = prossimo(&mut rx).await;
                if s.state() == State::Failed {
                    break s;
                }
            };
            assert_eq!(failed.error, "room stage failed");
            assert!(stages.last_raw_error().contains("stage readiness failed"), "{}", stages.last_raw_error());
            assert!(stages.head().is_none());
            stages.stop_all().await;
        }
    }

    #[tokio::test]
    async fn attivita_updates_inference_watch_channel() {
        let dir = tempdir("attivita-watch");
        let stages = Stages::new(StagesConfig {
            stage_bin: dir.join("fake-stage"),
            model: None,
            models_dir: dir.join("models"),
            custom_cache: None,
            disk_reservations: Arc::default(),
            live_notify: None,
            custom_load_timeout: Duration::from_secs(5),
            gpu_device: None,
            http_client: None,
            space_checker: Arc::new(gguf_partial::DiskSpace),
            vram_probe: None,
            ram_probe: None,
            weights_sha256: Vec::new(),
            log_dir: dir.join("logs"),
            threads: 1,
            ngl: 999,
            extra_args: Vec::new(),
            env: Vec::new(),
            load_timeout: Duration::from_secs(5),
            stop_grace: Duration::from_secs(1),
            kill_wait: Duration::from_secs(1),
            ca_path: None,
            tls_dir: dir.join("tls"),
            in_chiaro: true,
        });
        let mut rx = stages.inference_active_rx();
        assert!(!*rx.borrow());
        stages.attivita(true);
        assert!(*rx.borrow_and_update());
        stages.attivita(false);
        assert!(!*rx.borrow_and_update());
        // Overlapping RAII guards keep activity raised until the last guard drops.
        let g1 = stages.begin_activity();
        assert!(*rx.borrow_and_update());
        let g2 = stages.begin_activity();
        drop(g1);
        assert!(*rx.borrow());
        drop(g2);
        assert!(!*rx.borrow_and_update());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn controlla_rejects_missing_custom_source_or_room_id() {
        let dir = tempdir("reject-missing-room-or-source");
        let stage_bin = dir.join("fake-stage");
        std::fs::write(&stage_bin, b"").unwrap();
        let cache = CustomCache::empty_for_test(&dir.join("models"));
        let stages = Stages::new(StagesConfig {
            stage_bin,
            model: None,
            models_dir: dir.join("models"),
            custom_cache: Some(cache),
            disk_reservations: Arc::default(),
            live_notify: None,
            custom_load_timeout: Duration::from_secs(5),
            gpu_device: None,
            http_client: None,
            space_checker: Arc::new(gguf_partial::DiskSpace),
            vram_probe: None,
            ram_probe: None,
            weights_sha256: Vec::new(),
            log_dir: dir.join("logs"),
            threads: 1,
            ngl: 999,
            extra_args: Vec::new(),
            env: Vec::new(),
            load_timeout: Duration::from_secs(5),
            stop_grace: Duration::from_secs(1),
            kill_wait: Duration::from_secs(1),
            ca_path: None,
            tls_dir: dir.join("tls"),
            in_chiaro: true,
        });
        let mut no_source = assignment("c-no-src", 1, 1, 2, 0);
        no_source.custom_source = None;
        assert!(stages.controlla(&no_source).err().unwrap().to_string().contains("custom_source"));
        let mut no_room = assignment("c-no-room", 1, 1, 2, 0);
        no_room.room_id.clear();
        assert!(stages.controlla(&no_room).err().unwrap().to_string().contains("room_id"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn abort_background_download_flips_cancel_flag_before_aborting() {
        let dir = tempdir("bg-cancel-flag");
        let stages = Stages::new(cfg_test(&dir));

        let first_cancel = Arc::new(AtomicBool::new(false));
        let first_task = tokio::spawn(std::future::pending::<()>());
        let first_handle = first_task.abort_handle();
        stages.set_background_task(first_handle, first_cancel.clone());
        assert!(!first_cancel.load(Ordering::Relaxed));

        // Replacing the background task must cancel and abort the previous one.
        let second_cancel = Arc::new(AtomicBool::new(false));
        let second_task = tokio::spawn(std::future::pending::<()>());
        let second_handle = second_task.abort_handle();
        stages.set_background_task(second_handle, second_cancel.clone());
        assert!(first_cancel.load(Ordering::Relaxed));
        assert!(first_task.await.unwrap_err().is_cancelled());
        assert!(!second_cancel.load(Ordering::Relaxed));

        stages.set_background_download(Some(BackgroundDownloadView {
            model_id: "m".into(),
            bytes: 10,
            total_bytes: 100,
            paused_for_inference: false,
        }));
        stages.abort_background_download();
        assert!(second_cancel.load(Ordering::Relaxed));
        assert!(second_task.await.unwrap_err().is_cancelled());
        assert!(stages.background_download().is_none());
        assert!(stages.background_cancel.lock().unwrap().is_none());
        assert!(stages.background_task.lock().unwrap().is_none());

        let _ = std::fs::remove_dir_all(dir);
    }
}

/// These integration tests launch real stages and require an executable
/// and fixture weights supplied through PUBLICOMPUTE_STAGE_BIN and
/// PUBLICOMPUTE_STAGE_MODEL. They run only when ignored tests are selected.
#[cfg(test)]
#[path = "bridge_stage_tests.rs"]
mod bridge_stage_tests;

#[cfg(test)]
mod real_tests {
    use super::tests::{prossimo, tempdir};
    use super::*;
    use publicompute_proto::common::ModelRef;
    use sha2::{Digest, Sha256};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum ChatRole {
        System,
        User,
        Assistant,
    }

    impl ChatRole {
        #[allow(dead_code)]
        pub(super) fn as_str(self) -> &'static str {
            match self {
                Self::System => "system",
                Self::User => "user",
                Self::Assistant => "assistant",
            }
        }
    }

    #[derive(Debug, Clone)]
    pub(super) struct ChatMessage {
        pub role: ChatRole,
        pub content: String,
    }

    #[derive(Debug, Clone, Default)]
    pub(super) struct SamplingParams {
        pub temperature: f32,
        pub top_p: f32,
        pub top_k: u32,
        pub max_tokens: u32,
        pub seed: u64,
        pub stop: Vec<String>,
    }

    #[derive(Debug, Clone)]
    pub(super) struct InferenceRequest {
        #[allow(dead_code)]
        pub request_id: String,
        pub messages: Vec<ChatMessage>,
        pub sampling: Option<SamplingParams>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum FinishReason {
        Stop,
        Length,
        Cancelled,
    }

    #[derive(Debug, Clone, Default)]
    pub(super) struct TestDelta {
        pub token_ids: Vec<u32>,
    }

    impl OutputSize for TestDelta {
        fn bytes(&self) -> usize {
            self.token_ids.capacity() * size_of::<u32>()
        }
    }

    pub(super) fn test_delta_channel() -> (OutputSender<TestDelta>, mpsc::Receiver<Queued<TestDelta>>, watch::Receiver<bool>) {
        output::channel(256, 4 << 20)
    }

    pub(super) struct TestGeneration {
        pub text: String,
        pub token_ids: Vec<u32>,
        pub probs: Vec<f32>,
        pub finish_reason: FinishReason,
        pub prompt_tokens_sha256: [u8; 32],
    }

    pub(super) struct TestHead {
        pub stages: Arc<Stages>,
        pub timeout: Duration,
    }

    impl TestHead {
        pub async fn chat(
            &self,
            req: &InferenceRequest,
            deltas: Option<OutputSender<TestDelta>>,
            mut cancel: Option<oneshot::Receiver<()>>,
        ) -> Result<TestGeneration> {
            let link = self.stages.head().context("no chain head is ready")?;
            let messages: Vec<pb::Message> = req.messages.iter().map(|m| {
                let role = match m.role {
                    ChatRole::System => "system",
                    ChatRole::User => "user",
                    ChatRole::Assistant => "assistant",
                };
                pb::Message { role: role.into(), text: m.content.clone() }
            }).collect();
            let text = messages.iter().rev().find(|m| m.role == "user").map(|m| m.text.clone()).unwrap_or_default();
            let s = req.sampling.clone().unwrap_or_default();
            let id = link.nuovo_id();
            let mut rx = link.request(pb::Request {
                id,
                text,
                messages,
                max_tokens: if s.max_tokens == 0 { 1024 } else { s.max_tokens },
                sampling: Some(pb::Sampling { temperature: s.temperature, seed: s.seed, top_p: s.top_p, top_k: s.top_k, ignore_eos: false }),
                stop: s.stop,
                class: pb::Class::Interactive as i32,
                ..Default::default()
            }).await?;
            let (mut out_text, mut token_ids, mut probs, mut pending) = (String::new(), Vec::new(), Vec::new(), Vec::new());
            let mut cancelled = false;
            let done = loop {
                tokio::select! {
                    ev = tokio::time::timeout(self.timeout, rx.recv()) => match ev? {
                        None => {
                            link.dimentica(id);
                            if rx.saturated() {
                                if let Some(d) = &deltas { d.fail(); }
                                link.cancel(id).await;
                                return Err(output::OutputStalled.into());
                            }
                            bail!("head pipe closed");
                        }
                        Some(OutgoingLink::Token(t)) => {
                            token_ids.push(t.token as u32);
                            probs.push(t.logprob);
                            pending.push(t.token as u32);
                            out_text.push_str(&t.text);
                            if (!t.text.is_empty() || t.eog) && deltas.is_some() {
                                if let Err(err) = deltas.as_ref().unwrap().send(TestDelta { token_ids: std::mem::take(&mut pending) }) {
                                    link.dimentica(id);
                                    link.cancel(id).await;
                                    return Err(err.into());
                                }
                            }
                        }
                        Some(OutgoingLink::Admission(_)) => {
                            if let Some(d) = &deltas {
                                if let Err(err) = d.send(TestDelta::default()) {
                                    link.dimentica(id);
                                    link.cancel(id).await;
                                    return Err(err.into());
                                }
                            }
                        }
                        Some(OutgoingLink::Done(d)) => break d,
                    },
                    _ = async { cancel.as_mut().unwrap().await }, if cancel.is_some() && !cancelled => {
                        cancelled = true;
                        cancel = None;
                        link.cancel(id).await;
                    }
                }
            };
            link.dimentica(id);
            out_text.push_str(&done.remaining_text);
            if let Some(d) = &deltas {
                if !done.remaining_text.is_empty() || !pending.is_empty() {
                    if let Err(err) = d.send(TestDelta { token_ids: pending }) {
                        link.cancel(id).await;
                        return Err(err.into());
                    }
                }
            }
            let finish_reason = match done.reason.as_str() {
                "eog" | "stop" => FinishReason::Stop,
                "max_token" => FinishReason::Length,
                "cancelled" => FinishReason::Cancelled,
                other => bail!("head finished with {other}"),
            };
            let mut h = Sha256::new();
            for &t in &done.prompt_token { h.update((t as u32).to_le_bytes()); }
            Ok(TestGeneration { text: out_text, token_ids, probs, finish_reason, prompt_tokens_sha256: h.finalize().into() })
        }
    }

    fn ambiente() -> Option<(PathBuf, PathBuf)> {
        Some((PathBuf::from(std::env::var("PUBLICOMPUTE_STAGE_BIN").ok()?), PathBuf::from(std::env::var("PUBLICOMPUTE_STAGE_MODEL").ok()?)))
    }

    fn assign(chain: &str, index: u32, n: u32, taglio: u32, p_listen: u16, p_token: u16, sha: &[u8]) -> StageAssign {
        StageAssign {
            chain_id: chain.into(),
            stage_index: index,
            n_stages: n,
            model: Some(ModelRef { model_id: "qwen-mini".into(), quantization: "f".into(), weights_sha256: sha.to_vec() }),
            layer_start: if index == 1 { 0 } else { taglio },
            layer_end: if index == 1 { taglio as i32 } else { -1 },
            slots: 4,
            ctx_per_slot: 512,
            groups: 2,
            n_batch: 64,
            state_format: "fp32".into(),
            listen_addr: if index == 1 { String::new() } else { format!("127.0.0.1:{p_listen}") },
            next_addr: if index == n { String::new() } else { format!("127.0.0.1:{p_listen}") },
            head_token_addr: format!("127.0.0.1:{p_token}"),
            capability: vec![],
            assign_epoch: 1,
            engine_profile: Some(super::tests::f16_profile()),
            park_ttl_s: 0,
            park_grace_s: 0,
            ..Default::default()
        }
    }

    fn request(text: &str, max_tokens: u32) -> InferenceRequest {
        InferenceRequest {
            request_id: "r".into(),
            messages: vec![ChatMessage { role: ChatRole::User, content: text.into() }],
            sampling: Some(SamplingParams { max_tokens, temperature: 0.0, ..Default::default() }),
        }
    }

    /// Compare a two-stage chain with single-stage output using the same batch
    /// shape. Check that overlapping requests can run and cancelling one
    /// request leaves the others intact.
    #[tokio::test]
    #[ignore]
    async fn real_two_stage_chain_matches_reference() {
        let Some((bin, model)) = ambiente() else { return };
        let d = tempdir("real");
        let sha = Sha256::digest(std::fs::read(&model).unwrap()).to_vec();
        let mk = |name: &str| {
            Stages::new(StagesConfig {
                stage_bin: bin.clone(),
                model: Some(ModelPaths::single(model.clone())),
                weights_sha256: sha.clone(),
                log_dir: d.join(name),
                threads: 2,
                ngl: 0,
                extra_args: vec![],
                env: vec![],
                load_timeout: Duration::from_secs(120),
                stop_grace: Duration::from_secs(10),
                kill_wait: Duration::from_secs(15),
                ca_path: None,
                tls_dir: d.join(format!("tls-{name}")),
                in_chiaro: true,
                ..tests::cfg_test(&d)
            })
        };
        let (tail, head) = (mk("tail"), mk("head"));
        let (tx_c, mut rx_c) = mpsc::channel(16);
        let (tx_t, mut rx_t) = mpsc::channel(16);
        tail.connect_peer(tx_c);
        head.connect_peer(tx_t);
        let (p_listen, p_token) = (porta_libera().unwrap(), porta_libera().unwrap());
        tail.queue_assignment(assign("real", 2, 2, 6, p_listen, p_token, &sha));
        head.queue_assignment(assign("real", 1, 2, 6, p_listen, p_token, &sha));
        assert_eq!(prossimo(&mut rx_c).await.state(), State::Loading);
        assert_eq!(prossimo(&mut rx_t).await.state(), State::Loading);
        let s = prossimo(&mut rx_c).await;
        assert_eq!(s.state(), State::Ready, "{s:?}");
        let s = prossimo(&mut rx_t).await;
        assert_eq!(s.state(), State::Ready, "{s:?}");
        println!("chain ready: head started in {:.1} s", s.load_seconds);

        let eng = Arc::new(TestHead { stages: head.clone(), timeout: Duration::from_secs(60) });
        let text = "The quick brown fox jumps over the lazy dog";
        let g1 = eng.chat(&request(text, 16), None, None).await.unwrap();
        println!("chain: {} tokens {:?}, text {:?}", g1.token_ids.len(), g1.token_ids, g1.text);
        assert!(!g1.token_ids.is_empty());
        assert_eq!(g1.prompt_tokens_sha256.len(), 32);

        // Use the same prompt and zero temperature for the single-stage reference.
        let prompt = d.join("prompt.txt");
        std::fs::write(&prompt, format!("{text}\n")).unwrap();
        let output = d.join("rif");
        let st = std::process::Command::new(&bin)
            .args(["reference", "--model", model.to_str().unwrap(), "--prompt", prompt.to_str().unwrap(), "--n-prompt", "1", "--max-tokens", "16"])
            .args(["--slots", "4", "--ctx-per-slot", "512", "--groups", "2", "--n-batch", "64", "--block", "64", "--temperature", "0", "--threads", "2", "--output", output.to_str().unwrap()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .unwrap();
        assert!(st.success());
        let row = std::fs::read_to_string(format!("{}.jsonl", output.display())).unwrap();
        let j: serde_json::Value = serde_json::from_str(row.lines().next().unwrap()).unwrap();
        let rif: Vec<u32> = j["token"].as_array().unwrap().iter().map(|t| t.as_i64().unwrap() as u32).collect();
        assert_eq!(g1.token_ids, rif, "chain service tokens should match the reference");

        // Start a second request during the first and cancel a third after partial output.
        let (e1, e2, e3) = (eng.clone(), eng.clone(), eng.clone());
        let (dtx, mut drx, _) = test_delta_channel();
        let a = tokio::spawn(async move { e1.chat(&request(text, 48), Some(dtx), None).await });
        let primo = tokio::time::timeout(Duration::from_secs(60), drx.recv()).await.expect("expected the first fragment").expect("token channel closed");
        println!("first fragment of the first response: {primo:?}");
        let b = tokio::spawn(async move { e2.chat(&request("Hello world", 24), None, None).await });
        let (ctx, crx) = oneshot::channel();
        let c = tokio::spawn(async move { e3.chat(&request("Another prompt for the third", 200), None, Some(crx)).await });
        tokio::time::sleep(Duration::from_millis(300)).await;
        let _ = ctx.send(());
        let (a, b, c) = (a.await.unwrap().unwrap(), b.await.unwrap().unwrap(), c.await.unwrap().unwrap());
        println!("first: {} tokens, second: {} tokens, third: {} tokens ({:?})", a.token_ids.len(), b.token_ids.len(), c.token_ids.len(), c.finish_reason);
        // A longer generation under concurrent load should keep the deterministic prefix.
        assert_eq!(&a.token_ids[..g1.token_ids.len().min(a.token_ids.len())], &g1.token_ids[..g1.token_ids.len().min(a.token_ids.len())]);
        assert!(!b.token_ids.is_empty());
        assert_eq!(c.finish_reason, FinishReason::Cancelled);
        assert!(c.token_ids.len() < 200);
        // Exercise the chain again after cancellation clears its slot.
        let g2 = eng.chat(&request(text, 16), None, None).await.unwrap();
        assert_eq!(g2.token_ids, g1.token_ids);

        head.stop_all().await;
        tail.stop_all().await;
        // Activity can report RUNNING and READY before STOPPED, so wait for the terminal state.
        loop {
            let st = prossimo(&mut rx_t).await.state();
            if st == State::Stopped {
                break;
            }
            assert!(matches!(st, State::Running | State::Ready), "{st:?}");
        }
        assert_eq!(prossimo(&mut rx_c).await.state(), State::Stopped);
    }

    /// Compare four concurrent chats with the same requests run independently.
    /// The fixture has no chat template, so the final prompt is selected from
    /// the last user message in the conversation.
    #[tokio::test]
    #[ignore]
    async fn real_four_batched_requests_match_individual_requests() {
        let Some((bin, model)) = ambiente() else { return };
        let d = tempdir("real4");
        let sha = Sha256::digest(std::fs::read(&model).unwrap()).to_vec();
        let mk = |name: &str| {
            Stages::new(StagesConfig {
                stage_bin: bin.clone(),
                model: Some(ModelPaths::single(model.clone())),
                weights_sha256: sha.clone(),
                log_dir: d.join(name),
                threads: 2,
                ngl: 0,
                extra_args: vec![],
                env: vec![],
                load_timeout: Duration::from_secs(120),
                stop_grace: Duration::from_secs(10),
                kill_wait: Duration::from_secs(15),
                ca_path: None,
                tls_dir: d.join(format!("tls-{name}")),
                in_chiaro: true,
                ..tests::cfg_test(&d)
            })
        };
        let (tail, head) = (mk("tail"), mk("head"));
        let (tx_c, mut rx_c) = mpsc::channel(16);
        let (tx_t, mut rx_t) = mpsc::channel(32);
        tail.connect_peer(tx_c);
        head.connect_peer(tx_t);
        let (p_listen, p_token) = (porta_libera().unwrap(), porta_libera().unwrap());
        tail.queue_assignment(assign("real4", 2, 2, 6, p_listen, p_token, &sha));
        head.queue_assignment(assign("real4", 1, 2, 6, p_listen, p_token, &sha));
        assert_eq!(prossimo(&mut rx_c).await.state(), State::Loading);
        assert_eq!(prossimo(&mut rx_t).await.state(), State::Loading);
        assert_eq!(prossimo(&mut rx_c).await.state(), State::Ready);
        assert_eq!(prossimo(&mut rx_t).await.state(), State::Ready);
        assert_eq!(head.slots(), 4);
        let eng = Arc::new(TestHead { stages: head.clone(), timeout: Duration::from_secs(60) });
        let prompt = ["The quick brown fox jumps over the lazy dog", "Hello world", "Another prompt for the third request", "Rust is a systems programming language"];
        let lunghezze = [16u32, 24, 20, 32];
        // Capture independent outputs before filling all slots.
        let mut da_sole = Vec::new();
        for (p, n) in prompt.iter().zip(lunghezze) {
            da_sole.push(eng.chat(&request(p, n), None, None).await.unwrap().token_ids);
        }
        let mut task = Vec::new();
        for (i, (p, n)) in prompt.iter().zip(lunghezze).enumerate() {
            let e = eng.clone();
            let mut r = request(p, n);
            if i == 3 {
                let m = |role: ChatRole, c: &str| ChatMessage { role, content: c.into() };
                r.messages = vec![m(ChatRole::System, "be brief"), m(ChatRole::User, "hi"), m(ChatRole::Assistant, "hello"), m(ChatRole::User, p)];
            }
            task.push(tokio::spawn(async move { e.chat(&r, None, None).await }));
        }
        let mut insieme = Vec::new();
        for t in task {
            insieme.push(t.await.unwrap().unwrap().token_ids);
        }
        for i in 0..4 {
            println!("request {i}: {} tokens alone, {} in the batch", da_sole[i].len(), insieme[i].len());
            assert!(!da_sole[i].is_empty());
            assert_eq!(insieme[i], da_sole[i], "request {i} should return the same tokens in a batch and on its own");
        }
        head.stop_all().await;
        tail.stop_all().await;
    }

    /// A mutually authenticated chain should match deterministic reference
    /// output. A certificate from the same CA does not authorize a peer
    /// outside the capability, and rejecting that peer must leave the chain alive.
    #[tokio::test]
    #[ignore]
    async fn real_tls_chain_matches_reference_and_rejects_unauthorized_peer() {
        use rcgen::{BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair, KeyUsagePurpose, SanType};
        use ring::signature::{Ed25519KeyPair, KeyPair as _};
        use publicompute_proto::node::{CapStage, ChainCapability, SignedCapability};
        use prost::Message;
        let Some((bin, model)) = ambiente() else { return };
        let d = tempdir("real-tls");
        let sha = Sha256::digest(std::fs::read(&model).unwrap()).to_vec();
        // Issue test certificates with node URI identities and a separate key for signing capabilities.
        let ca_key = KeyPair::generate().unwrap();
        let mut p = CertificateParams::new(Vec::<String>::new()).unwrap();
        p.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
        p.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
        p.distinguished_name.push(DnType::CommonName, "Test CA");
        let ca = p.self_signed(&ca_key).unwrap();
        let ca_pem = d.join("ca.pem");
        std::fs::write(&ca_pem, ca.pem()).unwrap();
        let issuer = Issuer::new(p, ca_key);
        let nodo = |id: &str| -> (PathBuf, PathBuf) {
            let k = KeyPair::generate().unwrap();
            let mut np = CertificateParams::new(Vec::<String>::new()).unwrap();
            np.subject_alt_names = vec![SanType::URI(format!("publicompute:node:{id}").try_into().unwrap())];
            np.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth, ExtendedKeyUsagePurpose::ServerAuth];
            np.key_usages = vec![KeyUsagePurpose::DigitalSignature];
            let c = np.signed_by(&k, &issuer).unwrap();
            let (cp, kp) = (d.join(format!("{id}.cert.pem")), d.join(format!("{id}.key.pem")));
            std::fs::write(&cp, c.pem()).unwrap();
            std::fs::write(&kp, k.serialize_pem()).unwrap();
            (cp, kp)
        };
        let (cert_testa, key_testa) = nodo("n_testa");
        let (cert_coda, key_coda) = nodo("n_coda");
        let (cert_x, key_x) = nodo("n_intruso");
        let rng = ring::rand::SystemRandom::new();
        let pk8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let firma = Ed25519KeyPair::from_pkcs8(pk8.as_ref()).unwrap();
        let pub_file = d.join("capability.pub");
        std::fs::write(&pub_file, hex::encode(firma.public_key().as_ref())).unwrap();
        let scade = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64 + 3600;
        let c = ChainCapability {
            chain_id: "real-tls".into(),
            assign_epoch: 1,
            expires_unix: scade,
            stages: vec![
                CapStage { index: 1, node_id: "n_testa".into(), model_sha256: sha.clone(), layer_start: 0, layer_end: 6 },
                CapStage { index: 2, node_id: "n_coda".into(), model_sha256: sha.clone(), layer_start: 6, layer_end: -1 },
            ],
            room_id: String::new(),
        };
        let body = c.encode_to_vec();
        let capability = SignedCapability { signature: firma.sign(&body).as_ref().to_vec(), body, key_id: "test".into() }.encode_to_vec();

        let mk = |name: &str, cert: &PathBuf, key: &PathBuf| {
            let s = Stages::new(StagesConfig {
                stage_bin: bin.clone(),
                model: Some(ModelPaths::single(model.clone())),
                weights_sha256: sha.clone(),
                log_dir: d.join(name),
                threads: 2,
                ngl: 0,
                extra_args: vec![],
                env: vec![],
                load_timeout: Duration::from_secs(120),
                stop_grace: Duration::from_secs(10),
                kill_wait: Duration::from_secs(15),
                ca_path: Some(ca_pem.clone()),
                tls_dir: d.join(format!("tls-{name}")),
                in_chiaro: true,
                ..tests::cfg_test(&d)
            });
            s.set_tls_files(TlsFiles { cert: Some(cert.clone()), key: Some(key.clone()), cap_pub: Some(pub_file.clone()) });
            s
        };
        let (tail, head) = (mk("tail", &cert_coda, &key_coda), mk("head", &cert_testa, &key_testa));
        let (tx_c, mut rx_c) = mpsc::channel(16);
        let (tx_t, mut rx_t) = mpsc::channel(32);
        tail.connect_peer(tx_c);
        head.connect_peer(tx_t);
        let (p_listen, p_token) = (porta_libera().unwrap(), porta_libera().unwrap());
        let mut a_coda = assign("real-tls", 2, 2, 6, p_listen, p_token, &sha);
        let mut a_testa = assign("real-tls", 1, 2, 6, p_listen, p_token, &sha);
        a_coda.capability = capability.clone();
        a_testa.capability = capability.clone();
        tail.queue_assignment(a_coda);
        head.queue_assignment(a_testa);
        assert_eq!(prossimo(&mut rx_c).await.state(), State::Loading);
        assert_eq!(prossimo(&mut rx_t).await.state(), State::Loading);
        let s = prossimo(&mut rx_c).await;
        assert_eq!(s.state(), State::Ready, "{s:?}");
        let s = prossimo(&mut rx_t).await;
        assert_eq!(s.state(), State::Ready, "{s:?}");
        for name in ["tail", "head"] {
            let log = std::fs::read_to_string(d.join(name).join("stage-real-tls-1.log")).unwrap();
            assert!(log.contains("mutual TLS 1.3 enabled"), "{name}: TLS inactive: {log}");
            println!("{name}: {}", log.lines().find(|r| r.contains("mutual TLS 1.3 enabled")).unwrap());
        }

        let eng = Arc::new(TestHead { stages: head.clone(), timeout: Duration::from_secs(60) });
        let text = "The quick brown fox jumps over the lazy dog";
        let g1 = eng.chat(&request(text, 16), None, None).await.unwrap();
        println!("TLS chain: {} tokens {:?}, text {:?}", g1.token_ids.len(), g1.token_ids, g1.text);
        assert!(!g1.token_ids.is_empty());

        let prompt = d.join("prompt.txt");
        std::fs::write(&prompt, format!("{text}\n")).unwrap();
        let output = d.join("rif");
        let st = std::process::Command::new(&bin)
            .args(["reference", "--model", model.to_str().unwrap(), "--prompt", prompt.to_str().unwrap(), "--n-prompt", "1", "--max-tokens", "16"])
            .args(["--slots", "4", "--ctx-per-slot", "512", "--groups", "2", "--n-batch", "64", "--block", "64", "--temperature", "0", "--threads", "2", "--output", output.to_str().unwrap()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .unwrap();
        assert!(st.success());
        let row = std::fs::read_to_string(format!("{}.jsonl", output.display())).unwrap();
        let j: serde_json::Value = serde_json::from_str(row.lines().next().unwrap()).unwrap();
        let rif: Vec<u32> = j["token"].as_array().unwrap().iter().map(|t| t.as_i64().unwrap() as u32).collect();
        assert_eq!(g1.token_ids, rif, "tokens over TLS with a signed capability should match the reference");

        // The certificate establishes a valid TLS identity. The prefill handshake
        // then tests whether that identity is authorized by the capability.
        let (cx, kx) = (cert_x.clone(), key_x.clone());
        let esito = tokio::task::spawn_blocking(move || intruso(&cx, &kx, p_listen)).await.unwrap();
        println!("unauthorized peer: {esito}");
        assert!(esito.contains("is missing from chain"), "expected the unauthorized peer to be rejected: {esito}");
        let log_coda = std::fs::read_to_string(d.join("tail").join("stage-real-tls-1.log")).unwrap();
        assert!(log_coda.contains("n_intruso") && log_coda.contains("rejected"), "{log_coda}");

        // Check output again to make sure rejecting a peer did not interrupt service.
        let g2 = eng.chat(&request(text, 16), None, None).await.unwrap();
        assert_eq!(g2.token_ids, g1.token_ids);

        head.stop_all().await;
        tail.stop_all().await;
    }

    /// Open a fixture TLS connection and send a prefill handshake. Return the
    /// peer's acceptance or refusal, or a transport error.
    fn intruso(cert: &Path, key: &Path, porta: u16) -> String {
        use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
        use rustls::pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer, ServerName, UnixTime};
        use std::io::{Read, Write};
        #[derive(Debug)]
        struct Tutti(Arc<rustls::crypto::CryptoProvider>);
        impl ServerCertVerifier for Tutti {
            fn verify_server_cert(&self, _: &CertificateDer<'_>, _: &[CertificateDer<'_>], _: &ServerName<'_>, _: &[u8], _: UnixTime) -> Result<ServerCertVerified, rustls::Error> {
                Ok(ServerCertVerified::assertion())
            }
            fn verify_tls12_signature(&self, m: &[u8], c: &CertificateDer<'_>, d: &rustls::DigitallySignedStruct) -> Result<HandshakeSignatureValid, rustls::Error> {
                rustls::crypto::verify_tls12_signature(m, c, d, &self.0.signature_verification_algorithms)
            }
            fn verify_tls13_signature(&self, m: &[u8], c: &CertificateDer<'_>, d: &rustls::DigitallySignedStruct) -> Result<HandshakeSignatureValid, rustls::Error> {
                rustls::crypto::verify_tls13_signature(m, c, d, &self.0.signature_verification_algorithms)
            }
            fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
                self.0.signature_verification_algorithms.supported_schemes()
            }
        }
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let chain: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(cert).unwrap().collect::<Result<_, _>>().unwrap();
        let k = PrivateKeyDer::from_pem_file(key).unwrap();
        let mut cfg = rustls::ClientConfig::builder_with_provider(provider.clone())
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(Tutti(provider)))
            .with_client_auth_cert(chain, k)
            .unwrap();
        cfg.alpn_protocols = vec![b"publicompute-stage/0".to_vec()];
        let tcp = match std::net::TcpStream::connect(("127.0.0.1", porta)) {
            Ok(t) => t,
            Err(e) => return format!("connection: {e}"),
        };
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(10)));
        let conn = rustls::ClientConnection::new(Arc::new(cfg), ServerName::try_from("stage.publicompute").unwrap()).unwrap();
        let mut tls = rustls::StreamOwned::new(conn, tcp);
        let hello = publicompute_proto::stage::Message {
            body: Some(publicompute_proto::stage::message::Body::Hello(publicompute_proto::stage::Hello {
                protocol_major: 2,
                protocol_minor: 0,
                stream: publicompute_proto::stage::Stream::Prefill as i32,
                epoch: 1,
                mtp: false,
            })),
        };
        let mut v = Vec::new();
        wire::encode_frame(&hello, &mut v).unwrap();
        if let Err(e) = tls.write_all(&v).and_then(|_| tls.flush()) {
            return format!("write: {e}");
        }
        let (mut buf, mut tmp) = (BytesMut::new(), vec![0u8; 4096]);
        loop {
            match wire::try_decode_frame::<publicompute_proto::stage::Message>(&mut buf) {
                Ok(Some(m)) => {
                    return match m.body {
                        Some(publicompute_proto::stage::message::Body::Ack(a)) if a.ok => "accepted".into(),
                        Some(publicompute_proto::stage::message::Body::Ack(a)) => format!("rejected: {}", a.error),
                        altro => format!("unexpected reply: {altro:?}"),
                    }
                }
                Ok(None) => {}
                Err(e) => return format!("frame: {e}"),
            }
            match tls.read(&mut tmp) {
                Ok(0) => return "closed without a reply".into(),
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(e) => return format!("read: {e}"),
            }
        }
    }
}
