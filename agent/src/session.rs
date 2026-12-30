//! The control stream carries offers, lease updates and heartbeats. Each accepted
//! lease gets a separate work stream. Send the acceptance and an immediate
//! heartbeat on the control stream. Wait for the lease renewal before opening
//! the work stream, since the renewal confirms that the coordinator has recorded
//! the acceptance.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{bail, Context, Result};
use prost_types::Timestamp;
use publicompute_proto::{
    node::{
        coordinator_message, lease_update, node_message, stage_status::State as StageState, work_offer,
        work_stream_node_message, AgentFeature, Availability, AvailabilityUpdate, ContributionStatus,
        CoordinatorMessage, GoodbyeReason, Heartbeat, Hello, LeaseAccept,
        LeaseComplete, LeaseProgress, LeaseReject, LeaseRejectReason, LeaseRelease, LeaseReleaseReason, Leaving,
        MeasurementPong, ModelInventory, NodeMessage,
        PeerProbeReady, StageStatus, Telemetry, WorkOffer, WorkStreamNodeMessage,
    },
    PROTOCOL_VERSION,
};
use tokio::sync::{mpsc, oneshot, watch};
use tracing::{debug, info, warn};

use crate::{
    contribution::Contribution,
    engine::{
        progress::{Phase, Progress},
        stats::Stats,
    },
    framed::{self, FrameReader},
    gpu::Telemetria,
    network,
    transport,
};

mod room;

pub struct NodeConfig {
    pub hardware: publicompute_proto::node::HardwareProfile,
    pub stats: Arc<Stats>,
    pub disk_dir: std::path::PathBuf,
    /// Stage process manager, when this agent runs a stage.
    pub stages: Option<Arc<crate::stages::Stages>>,
    /// Region hint sent in the handshake. An empty value leaves it unset.
    pub region: String,
    /// Measured NAT classification sent in the handshake.
    pub nat_class: String,
    /// Public bridge endpoint ID. Without it, chain links use direct TCP.
    pub iroh_node_id: String,
    /// Stored contribution preference and the coordinator's latest status.
    pub contribution: Arc<Contribution>,
    /// Latest sampled GPU telemetry, retained across reconnects.
    pub gpu: Arc<Telemetria>,
    /// First shutdown signal requests an acknowledged departure. A closed sender
    /// leaves the request pending. A second signal uses the immediate shutdown path.
    pub output: watch::Receiver<bool>,
    /// Session-owned state exposed by the local control socket.
    pub live: Arc<crate::control::Live>,
}

impl NodeConfig {
    pub fn gpu_profile_missing(&self) -> bool {
        self.hardware.gpus.is_empty() && self.gpu.monitored()
    }
}

/// Session state retained across reconnects.
#[derive(Default)]
pub struct Shared {
    /// Measured token throughput for estimating the cost of later jobs.
    pub tokens_per_sec: Mutex<Option<f64>>,
}

/// Grace period requested from the coordinator and limit on waiting for departure.
pub const GRAZIA_USCITA_S: u32 = 300;
pub const ATTESA_USCITA: Duration = Duration::from_secs(GRAZIA_USCITA_S as u64 + 5);
const CLOSE_IO_TIMEOUT: Duration = Duration::from_secs(2);

/// Format the user-facing shutdown message. Non-head stages do not track active
/// answers directly, so they show a generic chain drain message instead of a count.
fn departure_notice(role: Option<crate::stages::Role>, has_chain: bool, active_answers: usize) -> String {
    match role {
        Some(crate::stages::Role::Middle | crate::stages::Role::Tail) => {
            "waiting for the chain to finish its answers, Ctrl+C again to quit now".into()
        }
        None if has_chain && active_answers == 0 => {
            "waiting for the chain to finish its answers, Ctrl+C again to quit now".into()
        }
        _ if active_answers == 1 => {
            "waiting for 1 answer to finish, Ctrl+C again to quit now".into()
        }
        _ if active_answers > 1 => {
            format!("waiting for {active_answers} answers to finish, Ctrl+C again to quit now")
        }
        _ => "shutting down, Ctrl+C again to quit now".into(),
    }
}

/// Build the cached custom stage inventory.
fn inventory(cfg: &NodeConfig) -> ModelInventory {
    let cached_custom_stages = cfg
        .stages
        .as_ref()
        .map_or_else(Vec::new, |stages| stages.cached_custom_stages());
    ModelInventory { cached_custom_stages }
}

fn features(cfg: &NodeConfig) -> Vec<i32> {
    let mut features = vec![AgentFeature::Contribution as i32];
    if let Some(stages) = &cfg.stages {
        features.push(AgentFeature::Stages as i32);
        // The stage binary shipped with the agent applies the assigned engine profile.
        features.push(AgentFeature::StageEngineProfile as i32);
        if stages.rooms_configured() {
            features.push(AgentFeature::RoomE2eV1 as i32);
        }
        if stages.custom_cache().is_some() {
            features.push(AgentFeature::CustomPartialDownload as i32);
            features.push(AgentFeature::ExpertsCpuOffload as i32);
            features.push(AgentFeature::PerLayerExpertsOffload as i32);
            features.push(AgentFeature::SharedMoeCache as i32);
        }
        // Only advertise cold-expert SSD streaming when the startup O_DIRECT probe passed.
        if cfg
            .hardware
            .storage
            .as_ref()
            .is_some_and(|s| s.direct_io_supported)
        {
            features.push(AgentFeature::SsdExpertStreaming as i32);
        }
    }
    if cfg.live.network.enabled() {
        features.push(AgentFeature::NetworkMeasurement as i32);
    }
    if cfg.stages.as_ref().and_then(|s| s.bridge()).is_some() {
        features.push(AgentFeature::PeerEcho as i32);
        features.push(AgentFeature::GgufPeerSeed as i32);
    }
    features
}

#[derive(Debug)]
pub enum SessionEnd {
    Shutdown,
    Reconnect,
    /// The coordinator rejects the identity, so the agent must enroll again.
    Unauthenticated,
    Banned,
    /// Reconnecting cannot change the installed release or the wire protocol.
    IncompatibleRelease(IncompatibleRelease),
    Lost(anyhow::Error),
}

#[derive(Default)]
struct LeaseCounters {
    requests: u32,
    tokens: u64,
    /// Once LeaseComplete is sent, the coordinator can reuse the capacity while
    /// the work task finishes closing its stream.
    completing: bool,
}

struct ActiveLease {
    id: String,
    room: room::RoomControl,
    progress: Arc<Mutex<LeaseCounters>>,
    own: Arc<Progress>,
    confirm: Option<oneshot::Sender<()>>,
}

#[derive(Default)]
struct Leases {
    map: HashMap<String, ActiveLease>,
    room_nonces: HashMap<[u8; 32], u64>,
}

impl Leases {
    fn attive(&self) -> usize {
        self.map.values().filter(|l| !l.progress.lock().unwrap().completing).count()
    }

    fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

struct LeaseDone {
    id: String,
    result: Result<(u64, Duration)>,
}

pub async fn run(conn: quinn::Connection, cfg: &NodeConfig, shared: Arc<Shared>, mut shutdown: watch::Receiver<bool>) -> SessionEnd {
    match run_inner(&conn, cfg, shared, &mut shutdown).await {
        Ok(end) => end,
        Err(e) => match e.downcast::<IncompatibleRelease>() {
            Ok(rejection) => {
                conn.close(0u32.into(), b"");
                SessionEnd::IncompatibleRelease(rejection)
            }
            Err(e) => match conn.close_reason().as_ref().and_then(transport::app_close_code) {
                Some(transport::CLOSE_UNAUTHENTICATED) => SessionEnd::Unauthenticated,
                Some(transport::CLOSE_BANNED) => SessionEnd::Banned,
                Some(transport::CLOSE_REPLACED) => {
                    SessionEnd::Lost(anyhow::anyhow!("session replaced; another agent may be using this identity"))
                }
                _ => SessionEnd::Lost(e),
            },
        },
    }
}

async fn run_inner(
    conn: &quinn::Connection,
    cfg: &NodeConfig,
    shared: Arc<Shared>,
    shutdown: &mut watch::Receiver<bool>,
) -> Result<SessionEnd> {
    let (send, recv) = conn.open_bi().await?;

    // A single writer assigns sequence numbers to match the order on the wire.
    let (out_tx, mut out_rx) = mpsc::channel::<node_message::Body>(64);
    let (probe_tx, mut probe_rx) = mpsc::channel::<node_message::Body>(2);
    let writer = tokio::spawn(async move {
        let mut send = send;
        let mut seq = 0u64;
        loop {
            let body = tokio::select! {
                biased;
                body = out_rx.recv() => match body {
                    Some(body) => body,
                    None => break,
                },
                Some(body) = probe_rx.recv() => body,
            };
            seq += 1;
            if framed::write(&mut send, &NodeMessage { seq, body: Some(body) }).await.is_err() {
                break;
            }
        }
        if send.finish().is_ok() {
            let _ = send.stopped().await;
        }
    });
    let out = Out(out_tx);

    let (in_tx, mut in_rx) = mpsc::channel::<CoordinatorMessage>(64);
    tokio::spawn(async move {
        let mut r = FrameReader::new(recv);
        while let Ok(Some(m)) = r.read::<CoordinatorMessage>().await {
            if in_tx.send(m).await.is_err() {
                break;
            }
        }
    });

    let inv_iniziale = inventory(cfg);
    let mut gpu_rx = cfg.gpu.device_rx();
    let mut loss_generation = gpu_rx.borrow_and_update().loss_generation;
    let mut last_avail = if cfg.gpu_profile_missing() {
        Availability::PausedByHost
    } else {
        availability_now(&cfg.live, &cfg.gpu)
    };
    let mut reconnect_rx = cfg.live.reconnect_rx();
    let hello_generation = *reconnect_rx.borrow_and_update();
    let mut hardware = cfg.hardware.clone();
    crate::hardware::refresh_dynamic_resources(&mut hardware, &cfg.disk_dir);
    out.send(node_message::Body::Hello(Hello {
        protocol_version: Some(PROTOCOL_VERSION),
        agent_version: env!("CARGO_PKG_VERSION").to_string(),
        hardware: Some(hardware),
        models: Some(inv_iniziale.clone()),
        availability: last_avail as i32,
        region: cfg.region.clone(),
        nat_class: cfg.nat_class.clone(),
        iroh_node_id: cfg.iroh_node_id.clone(),
        contribution: Some(cfg.contribution.to_proto()),
        features: features(cfg),
    }))
    .await?;

    let welcome = in_rx.recv().await.and_then(|m| m.body);
    let welcome = match welcome {
        Some(coordinator_message::Body::Welcome(w)) => w,
        Some(coordinator_message::Body::Error(e)) => {
            if let Some(rejection) = IncompatibleRelease::from_protocol(&e) {
                return Err(rejection.into());
            }
            bail!("coordinator rejected the session: {} ({:?})", e.message, e.code());
        }
        _ => bail!("expected Welcome"),
    };
    let hb_every = welcome
        .heartbeat_interval
        .and_then(|d| Duration::try_from(d).ok())
        .filter(|d| !d.is_zero())
        .unwrap_or(Duration::from_secs(10));
    // The coordinator accepts a window of releases: below its minimum this agent must update before it can
    // serve, between the minimum and the newest it keeps serving and only reports the newer release.
    let own = env!("CARGO_PKG_VERSION");
    if release_before(own, &welcome.min_agent_version) != Some(false) {
        return Err(IncompatibleRelease(format!("the coordinator requires agent version {}", welcome.min_agent_version)).into());
    }
    cfg.live.set_update_available((release_before(own, &welcome.latest_agent_version) == Some(true)).then(|| welcome.latest_agent_version.clone()));
    if welcome.protocol_version != Some(PROTOCOL_VERSION) {
        return Err(IncompatibleRelease("the coordinator uses an unsupported protocol version".into()).into());
    }
    info!(session = %welcome.session_id, tier = ?welcome.tier(), "sessione aperta");
    cfg.live.set_connected(true);
    let local_time = network::unix_seconds() as i64;
    let clock_offset = crate::stages::clock_offset_from_welcome(welcome.server_time.as_ref(), local_time);
    let bridge = welcome.peer_probes.then(|| cfg.stages.as_ref().and_then(|s| s.bridge())).flatten();
    if let Some(s) = &cfg.stages {
        // Use the handshake's signing key to verify capabilities for stage assignments.
        if let Err(e) = s.set_capability_key(&welcome.capability_pub) {
            warn!("could not save the capability signing key: {e:#}");
        }
        // Correct for clock skew when stages check capability expiry.
        let scarto = clock_offset;
        s.set_clock_offset(scarto);
        info!(clock_offset_s = scarto, "clock offset relative to the coordinator");
        if scarto.abs() > 60 {
            warn!(clock_offset_s = scarto, "clock differs from the coordinator by more than 60 s; synchronize it");
        }
        if scarto.abs() > 240 {
            warn!(clock_offset_s = scarto, "clock offset exceeds 4 min; stage TLS may fail because certificates are not yet valid");
        }
    }

    let mut heartbeat = tokio::time::interval(hb_every);
    heartbeat.tick().await; // Consume the immediate timer tick so the next tick follows the heartbeat interval.
    let (done_tx, mut done_rx) = mpsc::channel::<LeaseDone>(4);
    let mut lease = Leases::default();
    let mut draining = false;
    let mut pause_rx = cfg.live.pause_rx();
    pause_rx.mark_changed();
    let mut custom_inventory_rx = cfg.stages.as_ref().and_then(|s| s.inventory_rx());
    if let Some(rx) = &mut custom_inventory_rx {
        rx.mark_unchanged();
    }
    let mut bg_inventory_rx = cfg.stages.as_ref().map(|s| s.bg_inventory_rx());
    if let Some(rx) = &mut bg_inventory_rx {
        rx.mark_unchanged();
    }
    // Subscribe to preference changes only when the peer supports updates.
    let mut pref_rx = cfg.contribution.subscribe();
    pref_rx.mark_unchanged();
    let mut ultimo_inventario = inv_iniziale;
    let mut uscita_rx = cfg.output.clone();
    if *uscita_rx.borrow() {
        uscita_rx.mark_changed();
    }
    let mut uscita_chiusa = false;
    let mut output: Option<Instant> = None;
    let mut conto = tokio::time::interval(Duration::from_secs(10));
    conto.tick().await;
    let mut ultimo_stato: Option<ContributionStatus> = None;
    // Subscribe to stage state changes when this agent owns a stage process.
    let (stage_tx, mut stage_rx) = mpsc::channel::<StageStatus>(32);
    if let Some(s) = &cfg.stages {
        s.connect_peer(stage_tx);
    }
    let mut echo = tokio::task::JoinSet::new();
    let mut bandwidth = tokio::task::JoinSet::new();
    let mut rtt_tick = tokio::time::interval(Duration::from_millis(500));
    rtt_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut bandwidth_tick = tokio::time::interval(Duration::from_secs(30));
    bandwidth_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut rtt = [0; network::RTT_SAMPLES];
    let mut rtt_count = 0;
    cfg.live.network.begin_session(network::unix_seconds());
    let mut leave_ok = false;
    let mut pending_stage_status = None;
    let result = async {
        loop {
            let chain_active = cfg.stages.as_ref().is_some_and(|s| s.has_chain());
            let idle = lease.is_empty() && !chain_active;
            if idle && output.is_none() && *reconnect_rx.borrow_and_update() != hello_generation {
                break Ok(SessionEnd::Reconnect);
            }
            let generation = gpu_rx.borrow_and_update().loss_generation;
            if let Some(s) = &cfg.stages {
                if generation != loss_generation {
                    s.release_current("selected GPU unavailable");
                } else if cfg.live.is_paused() {
                    s.release_current("agent paused by host");
                }
            }
            gpu_loss_leases(generation, &mut loss_generation, &mut lease, &cfg.live);
            let inv = inventory(cfg);
            if inv != ultimo_inventario {
                out.send(node_message::Body::ModelInventory(inv.clone())).await?;
                ultimo_inventario = inv;
            }
            if cfg.gpu_profile_missing() {
                if !cfg.gpu.unavailable() {
                    // Reconnect to refresh the coordinator inventory because the hardware profile is sent in Hello.
                    break Ok(SessionEnd::Reconnect);
                }
            } else {
                let availability = availability_now(&cfg.live, &cfg.gpu);
                send_availability(&out, availability, &mut last_avail).await?;
            }
            if draining && lease.is_empty() {
                break Ok(SessionEnd::Shutdown);
            }
            let scadenza_uscita = output
                .map(|t| tokio::time::Instant::from_std(t + ATTESA_USCITA))
                .unwrap_or_else(|| tokio::time::Instant::now() + Duration::from_secs(3600));
            let idle = last_avail == Availability::Idle && lease.is_empty()
                && !cfg.live.has_chain() && !draining && output.is_none();
            if !idle {
                bandwidth.abort_all();
            }
            tokio::select! {
                m = in_rx.recv() => {
                    let Some(m) = m else { break Err(anyhow::anyhow!("control stream closed")) };
                    if matches!(m.body.as_ref(), Some(coordinator_message::Body::WorkOffer(_) | coordinator_message::Body::StageAssign(_))) {
                        bandwidth.abort_all();
                    }
                    match m.body {
                        Some(coordinator_message::Body::WorkOffer(offer)) => {
                            handle_offer(conn, cfg, &out, &done_tx, &mut lease, draining || output.is_some(), offer).await?;
                            cfg.live.set_leases(lease.attive() as u32);
                        }
                        Some(coordinator_message::Body::LeaseUpdate(u)) => {
                            let Some(l) = lease.map.get_mut(&u.lease_id) else { continue };
                            match u.status {
                                Some(lease_update::Status::RenewedUntil(expiry)) => {
                                    if l.room.cancelled() { continue; }
                                    l.room.renew(Some(&expiry));
                                    if let Some(c) = l.confirm.take() {
                                        let _ = c.send(());
                                    }
                                }
                                Some(lease_update::Status::Revoked(r)) => {
                                    warn!(lease = %l.id, reason = r, "lease revoked");
                                    on_revoked(cfg, &mut lease, &u.lease_id);
                                }
                                None => {}
                            }
                        }
                        Some(coordinator_message::Body::StageAssign(a)) => match &cfg.stages {
                            Some(_) if cfg.live.is_paused() || cfg.gpu.unavailable() || cfg.gpu_profile_missing() => {
                                let error = if !a.room_id.is_empty() {
                                    "room stage failed"
                                } else if cfg.live.is_paused() {
                                    "agent paused by host"
                                } else {
                                    "selected GPU unavailable"
                                };
                                out.send(node_message::Body::StageStatus(StageStatus {
                                    chain_id: a.chain_id,
                                    assign_epoch: a.assign_epoch,
                                    state: StageState::Failed as i32,
                                    error: error.into(),
                                    ..Default::default()
                                })).await?;
                            }
                            Some(s) => s.queue_assignment(a),
                            None => {
                                let error = "start the agent with --stage-bin to run stages";
                                warn!(chain = %a.chain_id, "{error}");
                                out.send(node_message::Body::StageStatus(StageStatus {
                                    chain_id: a.chain_id,
                                    assign_epoch: a.assign_epoch,
                                    state: StageState::Failed as i32,
                                    error: error.into(),
                                    ..Default::default()
                                }))
                                .await?;
                            }
                        },
                        Some(coordinator_message::Body::StageRelease(r)) => {
                            if let Some(s) = &cfg.stages {
                                if s.queue_release(r) {
                                    cfg.live.set_chain(None);
                                    abort_stage_leases(&mut lease);
                                    cfg.live.set_leases(lease.attive() as u32);
                                }
                            }
                        }
                        Some(coordinator_message::Body::MeasurementPing(p)) => {
                            let _ = probe_tx.try_send(node_message::Body::MeasurementPong(MeasurementPong { probe_id: p.probe_id, nonce: p.nonce }));
                        }
                        Some(coordinator_message::Body::PeerProbe(p)) => {
                            if let (Some(bridge), Some(request)) = (&bridge, crate::peer_echo::Request::from_proto(&p, clock_offset)) {
                                if p.receive {
                                    if let Ok(slot) = probe_tx.try_reserve() {
                                        if bridge.echo.prepare(request) {
                                            slot.send(node_message::Body::PeerProbeReady(PeerProbeReady { nonce: p.nonce }));
                                        }
                                    }
                                } else if echo.is_empty() {
                                    let bridge = bridge.clone();
                                    echo.spawn(async move { bridge.probe(request).await });
                                }
                            }
                        }
                        Some(coordinator_message::Body::Drain(d)) => {
                            info!(reason = %d.reason, "coordinator requested shutdown");
                            draining = true;
                        }
                        Some(coordinator_message::Body::Error(e)) => warn!(code = ?e.code(), msg = %e.message, seq = e.in_reply_to_seq, "coordinator error"),
                        Some(coordinator_message::Body::ContributionStatus(st)) => {
                            let new = cfg.contribution.receive_status(st.clone());
                            if new {
                                if let Some(cache) = cfg.stages.as_ref().and_then(|stages| stages.custom_cache()) {
                                    cache.set_room((!st.room_id.is_empty()).then(|| st.room_id.clone()));
                                }
                                cfg.live.notify();
                            }
                            if new && ultimo_stato.as_ref() != Some(&st) {
                                info!(
                                    modo = ?st.effective_mode(), model = %st.serving.as_ref().map(|m| m.model_id.as_str()).unwrap_or(""),
                                    in_catena = st.in_chain, posto_gratuito = st.free_seat, reason = ?st.reason(), revision = st.revision,
                                    room_active_chains = st.room_active_chains,
                                    room_queue_position = st.room_queue_position,
                                    room_queue_size = st.room_queue_size,
                                    "contribution status"
                                );
                                ultimo_stato = Some(st);
                            }
                        }
                        Some(coordinator_message::Body::LeaveOk(l)) => {
                            info!(interrupted_leases = l.lease_interrotte, "coordinator confirmed departure");
                            leave_ok = true;
                            if output.is_some() {
                                break Ok(SessionEnd::Shutdown);
                            }
                        }
                        Some(other) => debug!(?other, "unhandled message"),
                        None => {}
                    }
                }
                _ = heartbeat.tick() => {
                    out.send(node_message::Body::Heartbeat(heartbeat_msg(&lease, cfg, &shared))).await?;
                }
                _ = rtt_tick.tick(), if cfg.live.network.enabled() && rtt_count < rtt.len() => {
                    rtt[rtt_count] = network::micros(conn.rtt());
                    rtt_count += 1;
                    if rtt_count == rtt.len() {
                        let (median, _) = network::median_and_p95(&mut rtt);
                        cfg.live.network.record_rtt(median, network::unix_seconds());
                        cfg.live.notify();
                    }
                }
                _ = bandwidth_tick.tick(), if cfg.live.network.enabled() => {
                    if idle && bandwidth.is_empty() && cfg.live.network.due(network::unix_seconds())
                        && !cfg.stages.as_ref().is_some_and(|s| s.network_busy())
                    {
                        bandwidth.spawn(network::measure());
                    }
                }
                Some(result) = bandwidth.join_next() => {
                    if let Ok(result) = result {
                        cfg.live.network.record_bandwidth(result, network::unix_seconds());
                        cfg.live.notify();
                    }
                }
                Some(result) = echo.join_next() => {
                    if let Ok(result) = result {
                        let _ = probe_tx.try_send(node_message::Body::PeerProbeResult(result));
                    }
                }
                _ = pref_rx.changed() => {
                    let p = cfg.contribution.to_proto();
                    info!(modo = ?p.mode(), revision = p.revision, "contribution preference changed");
                    out.send(node_message::Body::Contribution(p)).await?;
                }
                r = uscita_rx.changed(), if !uscita_chiusa && output.is_none() => {
                    match r {
                        Err(_) => uscita_chiusa = true,
                        Ok(()) if !*uscita_rx.borrow() => {}
                        Ok(()) => {
                            let role = cfg.stages.as_ref().and_then(|s| s.active_role());
                            let has_chain = cfg.stages.as_ref().is_some_and(|s| s.has_chain());
                            let notice = departure_notice(role, has_chain, lease.attive());
                            warn!(max_seconds = GRAZIA_USCITA_S, "{notice}");
                            output = Some(Instant::now());
                            conto.reset();
                            if leave_ok {
                                break Ok(SessionEnd::Shutdown);
                            }
                            out.send(node_message::Body::Leaving(Leaving { grazia_s: GRAZIA_USCITA_S })).await?;
                        }
                    }
                }
                _ = conto.tick(), if output.is_some() => {
                    let trascorsi = output.map(|t| t.elapsed()).unwrap_or_default();
                    let rimasti = ATTESA_USCITA.saturating_sub(trascorsi).as_secs().min(u64::from(GRAZIA_USCITA_S));
                    let role = cfg.stages.as_ref().and_then(|s| s.active_role());
                    let has_chain = cfg.stages.as_ref().is_some_and(|s| s.has_chain());
                    let notice = departure_notice(role, has_chain, lease.attive());
                    info!(seconds = rimasti, "{notice} ({rimasti} s left)");
                }
                _ = tokio::time::sleep_until(scadenza_uscita), if output.is_some() => {
                    warn!("departure acknowledgment timed out; exiting");
                    break Ok(SessionEnd::Shutdown);
                }
                _ = pause_rx.changed() => {}
                _ = async {
                    match &mut custom_inventory_rx {
                        Some(rx) => {
                            if rx.changed().await.is_err() {
                                std::future::pending::<()>().await;
                            }
                        }
                        None => std::future::pending::<()>().await,
                    }
                } => {}
                _ = async {
                    match &mut bg_inventory_rx {
                        Some(rx) => {
                            if rx.changed().await.is_err() {
                                std::future::pending::<()>().await;
                            }
                        }
                        None => std::future::pending::<()>().await,
                    }
                } => {}
                _ = reconnect_rx.changed() => {}
                _ = gpu_rx.changed() => {}
                Some(st) = stage_rx.recv(), if cfg.stages.is_some() => {
                    let terminal = matches!(st.state(), StageState::Stopped | StageState::Failed);
                    cfg.live.set_chain((!terminal).then(|| st.chain_id.clone()));
                    cfg.live.notify();
                    pending_stage_status = Some(st.clone());
                    out.send(node_message::Body::StageStatus(st)).await?;
                    pending_stage_status = None;
                    if terminal {
                        abort_stage_leases(&mut lease);
                        cfg.live.set_leases(lease.attive() as u32);
                    }
                }
                Some(done) = done_rx.recv() => {
                    on_lease_done(cfg, &shared, &out, &mut lease, done).await?;
                    cfg.live.set_leases(lease.attive() as u32);
                }
                _ = shutdown.changed() => {
                    break Ok(SessionEnd::Shutdown);
                }
            }
        }
    }
    .await;
    // Stop network work on every exit path.
    drop(bandwidth);
    drop(echo);
    drop(probe_tx);
    if let Some(bridge) = bridge {
        bridge.echo.clear();
    }
    let graceful = result.is_ok();
    for l in lease.map.values() {
        l.room.cancel();
    }
    if !lease.map.is_empty() {
        let stop_rooms = async {
            while !lease.map.is_empty() {
                let Some(done) = done_rx.recv().await else { break };
                if graceful {
                    on_lease_done(cfg, &shared, &out, &mut lease, done).await?;
                } else {
                    lease.map.remove(&done.id);
                }
            }
            Ok::<_, anyhow::Error>(())
        };
        let _ = tokio::time::timeout(Duration::from_secs(3), stop_rooms).await;
    }
    drop(lease);
    cfg.live.set_leases(0);
    cfg.live.set_chain(None);

    let close_budget = CLOSE_IO_TIMEOUT;
    // Collect the terminal reports before Goodbye, which ends the coordinator's
    // control reader. Drain the queue while stopping so the worker can report.
    let stage_updates = {
        let mut updates: Vec<_> = pending_stage_status.into_iter().collect();
        if let Some(s) = &cfg.stages {
            let stop = s.stop_all();
            tokio::pin!(stop);
            loop {
                tokio::select! {
                    _ = &mut stop => break,
                    Some(st) = stage_rx.recv() => updates.push(st),
                }
            }
            while let Ok(st) = stage_rx.try_recv() {
                updates.push(st);
            }
        }
        updates
    };
    cfg.live.set_connected(false);
    let close_stream = async {
        for st in stage_updates {
            out.send(node_message::Body::StageStatus(st)).await?;
        }
        if graceful && !cfg.stages.as_ref().is_some_and(|s| s.has_chain()) {
            out.send(goodbye(GoodbyeReason::HostStopped)).await?;
        }
        drop(out);
        // Wait for the transport to acknowledge the queued frames before closing.
        writer.await?;
        Ok::<_, anyhow::Error>(())
    };
    if !matches!(tokio::time::timeout(close_budget, close_stream).await, Ok(Ok(()))) {
        debug!("control stream closed before departure messages were flushed");
    }
    conn.close(0u32.into(), b"");
    result
}

struct Out(mpsc::Sender<node_message::Body>);

impl Out {
    async fn send(&self, b: node_message::Body) -> Result<()> {
        self.0.send(b).await.context("writer closed")
    }
}

fn goodbye(r: GoodbyeReason) -> node_message::Body {
    node_message::Body::Goodbye(publicompute_proto::node::Goodbye { reason: r as i32 })
}

fn gpu_loss_leases(generation: u64, seen: &mut u64, lease: &mut Leases, live: &crate::control::Live) {
    if generation == *seen {
        return;
    }
    *seen = generation;
    abort_stage_leases(lease);
    live.set_leases(0);
}

fn abort_stage_leases(lease: &mut Leases) {
    for active in lease.map.values() {
        active.room.mark_stage_released();
        active.room.cancel();
    }
}

/// Compare two `x.y.z` releases numerically; None when either is not in that form.
fn release_before(a: &str, b: &str) -> Option<bool> {
    let parse = |v: &str| -> Option<[u64; 3]> {
        let mut parts = v.split('.').map(|p| p.parse::<u64>().ok().filter(|n| n.to_string() == p));
        let release = [parts.next()??, parts.next()??, parts.next()??];
        parts.next().is_none().then_some(release)
    };
    Some(parse(a)? < parse(b)?)
}

/// Reconnecting cannot change the release or wire protocol in use.
#[derive(Debug)]
pub struct IncompatibleRelease(String);

impl IncompatibleRelease {
    pub fn from_protocol(error: &publicompute_proto::common::Error) -> Option<Self> {
        use publicompute_proto::common::ErrorCode;
        matches!(error.code(), ErrorCode::AgentTooOld | ErrorCode::UnsupportedProtocol)
            .then(|| Self(error.message.clone()))
    }
}

impl std::fmt::Display for IncompatibleRelease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for IncompatibleRelease {}

/// A local pause or lost GPU overrides availability so the scheduler stops offering work.
fn availability_now(live: &crate::control::Live, gpu: &Telemetria) -> Availability {
    if live.is_paused() || gpu.unavailable() {
        Availability::PausedByHost
    } else {
        Availability::Idle
    }
}

async fn send_availability(out: &Out, a: Availability, last: &mut Availability) -> Result<()> {
    if a != *last {
        info!(availability = ?a, "availability changed");
        *last = a;
        out.send(node_message::Body::Availability(AvailabilityUpdate { availability: a as i32 })).await?;
    }
    Ok(())
}

/// Send actual per-lease progress with each heartbeat. The heartbeat itself
/// does not advance the sequence counter.
fn heartbeat_msg(lease: &Leases, cfg: &NodeConfig, shared: &Shared) -> Heartbeat {
    let mut ids: Vec<&String> = lease.map.keys().collect();
    ids.sort();
    let leases = ids
        .into_iter()
        .filter_map(|id| {
            let l = &lease.map[id];
            let p = l.progress.lock().unwrap();
            (!p.completing && !l.room.cancelled()).then(|| lease_progress(&l.id, &p, l.own.snapshot()))
        })
        .collect();
    let tps = shared.tokens_per_sec.lock().unwrap().unwrap_or(0.0) as f32;
    Heartbeat {
        node_time: Some(Timestamp::from(std::time::SystemTime::now())),
        telemetry: Some(Telemetry { gpus: cfg.gpu.gpus(), recent_tokens_per_sec: tps, engine: Some(cfg.stats.health(0)) }),
        leases,
        network: cfg.live.network.report(),
    }
}

fn lease_progress(id: &str, p: &LeaseCounters, snap: crate::engine::progress::Snapshot) -> LeaseProgress {
    LeaseProgress {
        lease_id: id.to_string(),
        requests_completed: p.requests,
        tokens_generated: p.tokens,
        phase: snap.phase.to_proto() as i32,
        progress_seq: snap.seq,
        prompt_tokens_processed: snap.prompt_tokens_processed,
    }
}

fn on_revoked(cfg: &NodeConfig, leases: &mut Leases, id: &str) {
    if let Some(active) = leases.map.get(id) {
        cfg.stats.request_cancelled();
        active.room.cancel();
    }
}

async fn on_lease_done(
    cfg: &NodeConfig,
    shared: &Shared,
    out: &Out,
    lease: &mut Leases,
    done: LeaseDone,
) -> Result<()> {
    let Some(own) = lease.map.remove(&done.id) else { return Ok(()) };
    match done.result {
        Ok((tokens, gen_time)) => {
            cfg.stats.request_completed();
            if tokens > 0 && !gen_time.is_zero() {
                let tps = tokens as f64 / gen_time.as_secs_f64();
                *shared.tokens_per_sec.lock().unwrap() = Some(tps);
                info!(lease = %done.id, tokens, tokens_per_sec = format!("{tps:.1}"), "room lease completed");
            }
            Ok(())
        }
        Err(error) => match error.downcast::<room::RoomCancelled>() {
            Ok(room::RoomCancelled(slot_report)) => {
                cfg.stats.request_cancelled();
                out.send(node_message::Body::LeaseRelease(LeaseRelease {
                    lease_id: done.id, reason: LeaseReleaseReason::Cancelled as i32, slot_report,
                })).await
            }
            Err(_) if own.room.stage_released() => {
                cfg.stats.request_cancelled();
                out.send(node_message::Body::LeaseRelease(LeaseRelease {
                    lease_id: done.id, reason: LeaseReleaseReason::Cancelled as i32, slot_report: None,
                })).await
            }
            Err(_) => {
                cfg.stats.request_failed("room_stop_unconfirmed");
                if let Some(stages) = &cfg.stages {
                    stages.release_current("room engine did not confirm stop");
                }
                bail!("room engine did not confirm stop");
            }
        },
    }
}

async fn handle_offer(
    conn: &quinn::Connection,
    cfg: &NodeConfig,
    out: &Out,
    done_tx: &mpsc::Sender<LeaseDone>,
    lease: &mut Leases,
    draining: bool,
    offer: WorkOffer,
) -> Result<()> {
    let lease_id = offer.lease.as_ref().map(|l| l.lease_id.clone()).unwrap_or_default();
    let is_room = matches!(offer.task, Some(work_offer::Task::RoomTurn(_)));
    let room_stage = cfg.stages.as_ref().is_some_and(|s| s.has_room_assignment());
    let reject = |reason: LeaseRejectReason, detail: &str| {
        let detail = if is_room || room_stage { "" } else { detail };
        info!(lease = %lease_id, ?reason, detail, "lease offer rejected");
        node_message::Body::LeaseReject(LeaseReject { lease_id: lease_id.clone(), reason: reason as i32, detail: detail.to_string() })
    };
    if cfg.live.is_paused() || cfg.gpu.unavailable() || cfg.gpu_profile_missing() {
        return out.send(reject(LeaseRejectReason::HostBusy, "host unavailable")).await;
    }
    if lease_id.is_empty() || lease.map.contains_key(&lease_id) || !is_room || !room_stage {
        return out.send(reject(LeaseRejectReason::HostBusy, "only encrypted room turns are supported")).await;
    }
    let stages = cfg.stages.as_ref().unwrap();
    let capacity = stages.slots().min(room::MAX_ROOM_LEASES);
    if lease.attive() >= capacity || draining {
        return out.send(reject(LeaseRejectReason::HostBusy, "lease already active")).await;
    }
    let serving_model = stages.active_model();
    if serving_model.is_none() || offer.model.as_ref() != serving_model.as_ref() {
        return out.send(reject(LeaseRejectReason::HostBusy, "requested model does not match the loaded model")).await;
    }
    let Some(work_offer::Task::RoomTurn(turn)) = offer.task else { unreachable!() };
    let head = match stages.admit_room(&lease_id, turn, &mut lease.room_nonces, network::unix_seconds()) {
        Ok(head) => head,
        Err(_) => return out.send(reject(LeaseRejectReason::HostBusy, "room offer rejected")).await,
    };
    let (room_control, room_watch) = room::RoomControl::new(offer.lease.as_ref().and_then(|lease| lease.expires_at.as_ref()), head.grant.end_before);
    if room_control.expired() {
        return out.send(reject(LeaseRejectReason::HostBusy, "room lease expired")).await;
    }

    out.send(node_message::Body::LeaseAccept(LeaseAccept { lease_id: lease_id.clone() })).await?;
    let progress = Arc::new(Mutex::new(LeaseCounters::default()));
    let own = Arc::new(Progress::default());
    let (confirm_tx, confirm_rx) = oneshot::channel();
    // Send a heartbeat immediately so the renewal confirms the acceptance before work begins.
    out.send(node_message::Body::Heartbeat(Heartbeat {
        node_time: Some(Timestamp::from(std::time::SystemTime::now())),
        telemetry: None,
        network: None,
        leases: vec![lease_progress(&lease_id, &LeaseCounters::default(), own.snapshot())],
    }))
    .await?;

    let (conn2, stages2, progress2, done2, id2, own2) =
        (conn.clone(), stages.clone(), progress.clone(), done_tx.clone(), lease_id.clone(), own.clone());
    tokio::spawn(async move {
        let result = room::run(conn2, &stages2, head, confirm_rx, room_watch, &own2, &progress2).await;
        let _ = done2.send(LeaseDone { id: id2, result }).await;
    });
    lease.map.insert(lease_id.clone(), ActiveLease { id: lease_id, room: room_control, progress, own, confirm: Some(confirm_tx) });
    Ok(())
}

fn lease_complete(lease_id: &str) -> WorkStreamNodeMessage {
    WorkStreamNodeMessage { body: Some(work_stream_node_message::Body::LeaseComplete(LeaseComplete { lease_id: lease_id.to_string() })) }
}

#[cfg(test)]
mod tests {
    mod custom_tests;
    mod room_tests;

    use super::*;
    use crate::stages::{
        tests::{assignment, cfg_test, tempdir},
        Stages, StagesConfig,
    };
    use publicompute_proto::{
        common::{ModelRef, ProtocolVersion},
        node::{
            stage_status::State,
            ContributionMode, ContributionPreference,
            Lease, LeaveOk, Welcome,
            WorkStreamNodeMessage as WnMsg, work_stream_node_message as wn,
        },
    };

    fn contributo_prova(name: &str) -> Arc<Contribution> {
        use crate::contribution::{Preference, PreferenceMode};
        let d = std::env::temp_dir().join(format!("publicompute-sess-{}-{name}-{}", std::process::id(), rand::random::<u32>()));
        std::fs::create_dir_all(&d).unwrap();
        Contribution::open(
            &d,
            Preference {
                modo: PreferenceMode::Idle,
                revision: 0,
                download_policy: Default::default(),
            },
        )
        .unwrap()
    }

    fn drain(rx: &mut mpsc::Receiver<node_message::Body>) -> Vec<node_message::Body> {
        let mut v = vec![];
        while let Ok(m) = rx.try_recv() {
            v.push(m);
        }
        v
    }

    /// Open a local QUIC connection pair using fixture certificates.
    async fn loopback() -> (quinn::Connection, quinn::Connection) {
        loopback_with_window(None).await
    }

    async fn loopback_with_window(window: Option<u32>) -> (quinn::Connection, quinn::Connection) {
        let ck = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
        let cert = ck.cert.der().clone();
        let key = rustls::pki_types::PrivatePkcs8KeyDer::from(ck.signing_key.serialize_der());
        let mut tls = rustls::ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert.clone()], key.into())
            .unwrap();
        tls.alpn_protocols = vec![transport::ALPN.to_vec()];
        let mut sc = quinn::ServerConfig::with_crypto(Arc::new(quinn::crypto::rustls::QuicServerConfig::try_from(tls).unwrap()));
        if let Some(window) = window {
            let mut transport = quinn::TransportConfig::default();
            transport.stream_receive_window(window.into());
            sc.transport_config(Arc::new(transport));
        }
        let ep = quinn::Endpoint::server(sc, "127.0.0.1:0".parse().unwrap()).unwrap();
        let addr = ep.local_addr().unwrap();
        let server = tokio::spawn(async move { ep.accept().await.unwrap().await.unwrap() });
        let t = transport::Transport::new(addr, "localhost".into(), cert.to_vec()).unwrap();
        let client = t.connect_anonymous().await.unwrap();
        (client, server.await.unwrap())
    }

    /// Create a fixture node with a stage manager attached (no active assignment yet).
    async fn nodo_stadi(name: &str) -> (NodeConfig, Arc<Stages>) {
        let d = tempdir(name);
        let stages = Stages::new(cfg_test(&d));
        let cfg = NodeConfig {
            hardware: Default::default(),
            stats: Arc::new(Stats::new(None)),
            disk_dir: ".".into(),
            stages: Some(stages.clone()),
            region: String::new(),
            nat_class: String::new(),
            iroh_node_id: String::new(),
            contribution: contributo_prova(name),
            gpu: Default::default(),
            output: watch::channel(false).1,
            live: crate::control::Live::new(),
        };
        (cfg, stages)
    }

    fn nodo_base(name: &str) -> NodeConfig {
        NodeConfig {
            hardware: Default::default(),
            stats: Arc::new(Stats::new(None)),
            disk_dir: ".".into(),
            stages: None,
            region: String::new(),
            nat_class: String::new(),
            iroh_node_id: String::new(),
            contribution: contributo_prova(name),
            gpu: Default::default(),
            output: watch::channel(false).1,
            live: crate::control::Live::new(),
        }
    }

    fn nodo_con_modello(name: &str) -> NodeConfig {
        nodo_base(name)
    }

    fn welcome(minor: Option<u32>, min_agent: &str, heartbeat_ms: u32) -> Welcome {
        Welcome {
            session_id: "s_prova".into(),
            heartbeat_interval: prost_types::Duration::try_from(Duration::from_millis(u64::from(heartbeat_ms))).ok(),
            min_agent_version: if min_agent.is_empty() { env!("CARGO_PKG_VERSION") } else { min_agent }.into(),
            protocol_version: minor.map(|m| ProtocolVersion { major: 0, minor: m }),
            ..Default::default()
        }
    }

    /// Drive a session against a scripted coordinator.
    struct Finta {
        send: quinn::SendStream,
        r: FrameReader,
        hello: Hello,
        stop_tx: watch::Sender<bool>,
        task: tokio::task::JoinHandle<SessionEnd>,
        _server: quinn::Connection,
        seq: u64,
    }

    impl Finta {
        async fn start(cfg: NodeConfig, welcome: Welcome) -> (Finta, Arc<Shared>) {
            Self::start_with_window(cfg, welcome, None).await
        }

        async fn start_with_window(cfg: NodeConfig, welcome: Welcome, window: Option<u32>) -> (Finta, Arc<Shared>) {
            Self::start_reply(cfg, coordinator_message::Body::Welcome(welcome), window).await
        }

        async fn start_reply(cfg: NodeConfig, reply: coordinator_message::Body, window: Option<u32>) -> (Finta, Arc<Shared>) {
            let (client, server) = loopback_with_window(window).await;
            let (stop_tx, stop_rx) = watch::channel(false);
            let shared = Arc::new(Shared::default());
            let shared2 = shared.clone();
            let task = tokio::spawn(async move { run(client, &cfg, shared2, stop_rx).await });
            let (send, recv) = server.accept_bi().await.unwrap();
            let mut r = FrameReader::new(recv);
            let primo: NodeMessage = r.read().await.unwrap().expect("Hello");
            let Some(node_message::Body::Hello(hello)) = primo.body else { panic!("expected Hello, got {primo:?}") };
            let mut f = Finta { send, r, hello, stop_tx, task, _server: server, seq: 0 };
            f.manda(reply).await;
            (f, shared)
        }

        async fn manda(&mut self, b: coordinator_message::Body) {
            self.seq += 1;
            framed::write(&mut self.send, &CoordinatorMessage { seq: self.seq, body: Some(b) }).await.unwrap();
        }

        async fn read(&mut self, ms: u64) -> Option<node_message::Body> {
            match tokio::time::timeout(Duration::from_millis(ms), self.r.read::<NodeMessage>()).await {
                Ok(Ok(Some(m))) => m.body,
                _ => None,
            }
        }

        async fn attendi<T>(&mut self, ms: u64, mut f: impl FnMut(&node_message::Body) -> Option<T>) -> Option<T> {
            let done = Instant::now() + Duration::from_millis(ms);
            while Instant::now() < done {
                let resto = done.saturating_duration_since(Instant::now()).as_millis() as u64;
                let b = self.read(resto.max(1)).await?;
                if let Some(t) = f(&b) {
                    return Some(t);
                }
            }
            None
        }

        async fn done(self) -> SessionEnd {
            tokio::time::timeout(Duration::from_secs(5), self.task).await.expect("the session should end").unwrap()
        }

        async fn stage(&mut self, want: State) -> StageStatus {
            self.attendi(7000, |msg| match msg {
                node_message::Body::StageStatus(status) if status.state() == want => Some(status.clone()),
                _ => None,
            }).await.unwrap_or_else(|| panic!("missing stage status {want:?}"))
        }

        async fn accept_chat(&mut self, offer: WorkOffer) {
            let lease_id = offer.lease.as_ref().unwrap().lease_id.clone();
            self.manda(coordinator_message::Body::WorkOffer(offer)).await;
            self.attendi(3000, |msg| match msg {
                node_message::Body::LeaseAccept(accept) if accept.lease_id == lease_id => Some(()),
                node_message::Body::LeaseReject(reject) => panic!("offer rejected: {reject:?}"),
                _ => None,
            }).await.expect("offer accepted");
        }
    }

    async fn esito_offerta(cfg: &NodeConfig, client: &quinn::Connection, offerta: WorkOffer) -> Option<LeaseRejectReason> {
        let (tx, mut rx) = mpsc::channel(8);
        let (done_tx, _done_rx) = mpsc::channel(1);
        let mut lease = Leases::default();
        handle_offer(client, cfg, &Out(tx), &done_tx, &mut lease, false, offerta).await.unwrap();
        match drain(&mut rx).into_iter().next() {
            Some(node_message::Body::LeaseReject(r)) => Some(r.reason()),
            _ => None,
        }
    }

    /// The handshake sends a configured region and leaves the field empty otherwise.
    #[tokio::test]
    async fn hello_carries_configured_region() {
        for regione in ["EU-IT", ""] {
            let mut cfg = nodo_base("region");
            cfg.region = regione.to_string();
            let (client, server) = loopback().await;
            let (stop_tx, stop_rx) = watch::channel(false);
            let task = tokio::spawn(async move { run(client, &cfg, Arc::new(Shared::default()), stop_rx).await });
            let (_send, recv) = server.accept_bi().await.unwrap();
            let mut r = FrameReader::new(recv);
            let primo: NodeMessage = r.read().await.unwrap().expect("Hello");
            match primo.body {
                Some(node_message::Body::Hello(h)) => assert_eq!(h.region, regione),
                altro => panic!("expected Hello, got {altro:?}"),
            }
            let _ = stop_tx.send(true);
            server.close(0u32.into(), b"fine");
            let _ = tokio::time::timeout(Duration::from_secs(5), task).await;
        }
    }

    #[tokio::test]
    async fn stage_features_include_custom_and_omit_removed_features() {
        let (cfg, stages) = nodo_stadi("stage-features").await;
        assert_eq!(
            features(&cfg),
            vec![
                AgentFeature::Contribution as i32,
                AgentFeature::Stages as i32,
                AgentFeature::StageEngineProfile as i32,
                AgentFeature::CustomPartialDownload as i32,
                AgentFeature::ExpertsCpuOffload as i32,
                AgentFeature::PerLayerExpertsOffload as i32,
                AgentFeature::SharedMoeCache as i32,
            ]
        );
        stages.stop_all().await;
    }

    #[tokio::test]
    async fn unconfigured_room_offers_are_rejected() {
        let (cfg, stages) = nodo_stadi("room-offer").await;
        let (client, _server) = loopback().await;
        assert!(!features(&cfg).contains(&(AgentFeature::RoomE2eV1 as i32)));
        assert!(features(&cfg).contains(&(AgentFeature::SharedMoeCache as i32)));

        let room_offer = WorkOffer {
            lease: Some(Lease { lease_id: "L-room".into(), ..Default::default() }),
            model: Some(ModelRef { model_id: "m".into(), quantization: "q".into(), weights_sha256: vec![7; 32] }),
            task: Some(work_offer::Task::RoomTurn(publicompute_proto::node::RoomTurn::default())),
        };
        assert_eq!(esito_offerta(&cfg, &client, room_offer.clone()).await, Some(LeaseRejectReason::HostBusy));
        let mut no_task = room_offer;
        no_task.task = None;
        assert_eq!(esito_offerta(&cfg, &client, no_task).await, Some(LeaseRejectReason::HostBusy));
        stages.stop_all().await;
    }

    #[tokio::test]
    async fn features_without_custom_cache_omit_shared_moe_cache() {
        let (mut cfg, stages) = nodo_stadi("no-custom-cache-features").await;
        let dir = tempdir("no-custom-cache-features-cfg");
        let no_cache = crate::stages::Stages::new(crate::stages::StagesConfig {
            custom_cache: None,
            ..cfg_test(&dir)
        });
        cfg.stages = Some(no_cache.clone());
        let list = features(&cfg);
        assert!(list.contains(&(AgentFeature::Stages as i32)));
        assert!(!list.contains(&(AgentFeature::SharedMoeCache as i32)));
        no_cache.stop_all().await;
        stages.stop_all().await;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn ssd_expert_streaming_feature_requires_stages_and_direct_io() {
        let (mut cfg, stages) = nodo_stadi("ssd-streaming-feature").await;
        let flag = AgentFeature::SsdExpertStreaming as i32;

        cfg.hardware.storage = None;
        assert!(!features(&cfg).contains(&flag));

        cfg.hardware.storage = Some(publicompute_proto::node::StorageInfo {
            direct_io_supported: false,
            direct_read_bytes_per_sec: 0,
            is_nvme: true,
            fs_type: "tmpfs".into(),
        });
        assert!(!features(&cfg).contains(&flag));

        cfg.hardware.storage = Some(publicompute_proto::node::StorageInfo {
            direct_io_supported: true,
            direct_read_bytes_per_sec: 3_500_000_000,
            is_nvme: true,
            fs_type: "ext4".into(),
        });
        assert!(features(&cfg).contains(&flag));

        let mut no_stages = nodo_base("ssd-streaming-no-stages");
        no_stages.hardware.storage = cfg.hardware.storage.clone();
        assert!(!features(&no_stages).contains(&flag));

        stages.stop_all().await;
    }

    async fn assert_chat_reset(mut recv: quinn::RecvStream) {
        tokio::time::timeout(Duration::from_secs(5), async {
            let mut buf = [0; 4096];
            loop {
                match recv.read(&mut buf).await {
                    Ok(Some(_)) => {}
                    Err(quinn::ReadError::Reset(code)) => {
                        assert_eq!(code, 1u32.into());
                        break;
                    }
                    other => panic!("expected a reset, got {other:?}"),
                }
            }
        }).await.unwrap();
    }

    #[tokio::test]
    async fn partial_chat_frame_timeout_resets_the_stream() {
        let (client, server) = loopback_with_window(Some(1024)).await;
        let (send, _recv) = client.open_bi().await.unwrap();
        let task = tokio::spawn(async move {
            let mut writer = framed::ChatWriter::new(send);
            writer.write_with_timeout(&WnMsg { body: Some(wn::Body::RoomRecord(publicompute_proto::node::RoomRecord {
                record: vec![b'x'; 512 << 10],
            })) }, Duration::from_secs(1)).await.unwrap_err()
        });
        let (_commands, mut blocked) = tokio::time::timeout(Duration::from_secs(5), server.accept_bi()).await.unwrap().unwrap();
        blocked.read_exact(&mut [0; 1]).await.unwrap();
        let error = task.await.unwrap();
        assert!(error.is::<framed::ChatStreamError>());
        assert!(format!("{error:#}").contains("chat frame write timed out"), "{error:#}");
        assert_chat_reset(blocked).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn saved_bandwidth_stays_out_of_hello_on_legacy_reconnect() {
        let dir = tempdir("legacy-network");
        let live = crate::control::Live::open(&dir).unwrap();
        live.network.record_bandwidth(network::Bandwidth::Measured {
            down: 120_000_000, up: 40_000_000, complete: true,
        }, network::unix_seconds());
        for _ in 0..2 {
            let mut cfg = nodo_base("net");
            cfg.live = live.clone();
            let (mut peer, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 25)).await;
            assert!(peer.hello.hardware.as_ref().unwrap().network.is_none());
            let up = peer.attendi(2000, |body| match body {
                node_message::Body::Heartbeat(h) => h.network.as_ref().map(|n| n.upload_bits_per_sec),
                _ => None,
            }).await;
            assert_eq!(up, Some(40_000_000));
            peer.stop_tx.send(true).unwrap();
            peer.done().await;
        }
        drop(live);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn hello_carries_preference() {
        let cfg = nodo_con_modello("hello");
        let rev = cfg.contribution.preference().revision;
        let (fin, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
        let p: &ContributionPreference = fin.hello.contribution.as_ref().expect("preference in Hello");
        assert_eq!(p.mode(), ContributionMode::Unspecified);
        assert_eq!(p.revision, rev);
        assert_eq!(fin.hello.features, vec![AgentFeature::Contribution as i32]);
        assert_eq!(fin.hello.protocol_version.as_ref().unwrap().minor, PROTOCOL_VERSION.minor);
        let _ = fin.stop_tx.send(true);
    }

    #[tokio::test]
    async fn preference_change_is_sent() {
        let cfg = nodo_con_modello("cambio");
        let contribution = cfg.contribution.clone();
        let (mut fin, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
        let rev0 = fin.hello.contribution.as_ref().unwrap().revision;
        tokio::time::sleep(Duration::from_millis(50)).await;
        contribution.imposta(crate::contribution::PreferenceMode::Lucky).unwrap();
        let p = fin
            .attendi(2000, |b| match b {
                node_message::Body::Contribution(p) => Some(p.clone()),
                _ => None,
            })
            .await
            .expect("expected the preference update after the change");
        assert_eq!(p.mode(), ContributionMode::Lucky);
        assert!(p.revision > rev0);
        let _ = fin.stop_tx.send(true);
    }

    #[tokio::test]
    async fn rejects_welcome_without_current_protocol() {
        let cfg = nodo_con_modello("protocol");
        let (fin, _) = Finta::start(cfg, welcome(Some(2), "", 60_000)).await;
        assert!(matches!(fin.done().await, SessionEnd::IncompatibleRelease(error) if error.0.contains("unsupported protocol version")));
    }

    #[tokio::test]
    async fn shows_update_message_from_coordinator() {
        use publicompute_proto::common::{Error, ErrorCode};
        let cfg = nodo_con_modello("reject-release");
        let message = "the coordinator requires agent version 0.6.0";
        let error = Error { code: ErrorCode::AgentTooOld as i32, message: message.into(), ..Default::default() };
        let (fin, _) = Finta::start_reply(cfg, coordinator_message::Body::Error(error), None).await;
        assert!(matches!(fin.done().await, SessionEnd::IncompatibleRelease(error) if error.0 == message));
    }

    #[tokio::test]
    async fn session_keeps_received_status() {
        let cfg = nodo_con_modello("stato");
        let contribution = cfg.contribution.clone();
        let rev = contribution.preference().revision;
        let (mut fin, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
        fin.manda(coordinator_message::Body::ContributionStatus(ContributionStatus { free_seat: true, in_chain: true, revision: rev, ..Default::default() })).await;
        let t0 = Instant::now();
        while contribution.state().is_none() {
            assert!(t0.elapsed() < Duration::from_secs(3), "contribution status was not saved");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(contribution.state().unwrap().free_seat);
        let _ = fin.stop_tx.send(true);
    }

    #[tokio::test]
    async fn announced_shutdown_sends_leaving_and_waits_for_ack() {
        let mut cfg = nodo_con_modello("uscita");
        let (uscita_tx, uscita_rx) = watch::channel(false);
        cfg.output = uscita_rx;
        let (mut fin, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
        uscita_tx.send(true).unwrap();
        let l = fin
            .attendi(2000, |b| match b {
                node_message::Body::Leaving(l) => Some(l.clone()),
                _ => None,
            })
            .await
            .expect("expected Leaving after the first signal");
        assert_eq!(l.grazia_s, GRAZIA_USCITA_S);
        let saluto = fin.attendi(400, |b| matches!(b, node_message::Body::Goodbye(_)).then_some(())).await;
        assert!(saluto.is_none(), "Goodbye arrived before LeaveOk");
        fin.manda(coordinator_message::Body::LeaveOk(LeaveOk { lease_interrotte: 0 })).await;
        let saluto = fin.attendi(2000, |b| matches!(b, node_message::Body::Goodbye(_)).then_some(())).await;
        assert!(saluto.is_some(), "expected Goodbye after LeaveOk");
        assert!(matches!(fin.done().await, SessionEnd::Shutdown));
    }

    #[tokio::test]
    async fn second_signal_exits_immediately() {
        let mut cfg = nodo_con_modello("secondo");
        let (uscita_tx, uscita_rx) = watch::channel(false);
        cfg.output = uscita_rx;
        let (mut fin, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
        uscita_tx.send(true).unwrap();
        fin.attendi(2000, |b| matches!(b, node_message::Body::Leaving(_)).then_some(())).await.expect("Leaving");
        let t0 = Instant::now();
        fin.stop_tx.send(true).unwrap();
        let saluto = fin.attendi(1500, |b| matches!(b, node_message::Body::Goodbye(_)).then_some(())).await;
        assert!(saluto.is_some(), "expected Goodbye right after the second signal");
        assert!(t0.elapsed() < Duration::from_secs(1));
        assert!(matches!(fin.done().await, SessionEnd::Shutdown));
    }

    #[tokio::test]
    async fn minimum_version_stops_agent() {
        let cfg = nodo_con_modello("minima");
        let (fin, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "99.0.0", 60_000)).await;
        match fin.done().await {
            SessionEnd::IncompatibleRelease(error) => assert_eq!(error.0, "the coordinator requires agent version 99.0.0"),
            altro => panic!("expected an agent version error, got {altro:?}"),
        }
    }

    #[tokio::test]
    async fn newer_release_available_keeps_the_session_serving() {
        let cfg = nodo_con_modello("aggiornabile");
        let live = cfg.live.clone();
        let mut w = welcome(Some(PROTOCOL_VERSION.minor), "0.0.1", 60_000);
        w.latest_agent_version = "99.0.0".into();
        let (fin, _) = Finta::start(cfg, w).await;
        for _ in 0..40 {
            if live.update_available().is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(live.update_available().as_deref(), Some("99.0.0"));
        assert!(!fin.task.is_finished());
    }

    #[tokio::test]
    async fn current_release_is_not_reported_as_an_update() {
        let cfg = nodo_con_modello("corrente");
        let live = cfg.live.clone();
        live.set_update_available(Some("99.0.0".into()));
        let mut w = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
        w.latest_agent_version = env!("CARGO_PKG_VERSION").into();
        let (fin, _) = Finta::start(cfg, w).await;
        for _ in 0..40 {
            if live.update_available().is_none() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(live.update_available(), None);
        assert!(!fin.task.is_finished());
    }

    #[tokio::test]
    async fn minimum_version_is_compared_numerically() {
        let cfg = nodo_con_modello("minima-numerica");
        let (fin, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "0.10.0", 60_000)).await;
        assert!(matches!(fin.done().await, SessionEnd::IncompatibleRelease(_)));
    }

    #[test]
    fn release_comparison_needs_plain_numeric_versions() {
        assert_eq!(release_before("0.4.0", "0.10.0"), Some(true));
        assert_eq!(release_before("0.4.0", "0.4.0"), Some(false));
        assert_eq!(release_before("1.0.0", "0.9.9"), Some(false));
        for bad in ["", "0.4", "0.4.0.1", "0.4.x", "0.4.0-rc1", "00.4.0", "+1.0.0"] {
            assert_eq!(release_before("0.4.0", bad), None, "{bad}");
            assert_eq!(release_before(bad, "0.4.0"), None, "{bad}");
        }
    }

    #[test]
    fn departure_notice_uses_generic_text_for_non_head_stages() {
        assert_eq!(GRAZIA_USCITA_S, 300);
        assert_eq!(ATTESA_USCITA, Duration::from_secs(305));
        assert_eq!(
            departure_notice(Some(crate::stages::Role::Head), true, 3),
            "waiting for 3 answers to finish, Ctrl+C again to quit now"
        );
        assert_eq!(
            departure_notice(Some(crate::stages::Role::Head), true, 1),
            "waiting for 1 answer to finish, Ctrl+C again to quit now"
        );
        assert_eq!(
            departure_notice(Some(crate::stages::Role::Middle), true, 0),
            "waiting for the chain to finish its answers, Ctrl+C again to quit now"
        );
        assert_eq!(
            departure_notice(Some(crate::stages::Role::Tail), true, 0),
            "waiting for the chain to finish its answers, Ctrl+C again to quit now"
        );
    }

    #[test]
    fn gpu_back_keeps_manual_pause() {
        let live = crate::control::Live::new();
        let gpu = Telemetria::default();
        gpu.set_device_for_test(crate::gpu::Device::Lost(crate::gpu::ReadFailure::Timeout));
        assert_eq!(availability_now(&live, &gpu), Availability::PausedByHost);
        live.set_paused(true);
        gpu.set_device_for_test(crate::gpu::Device::Ready("GPU-test".into()));
        assert!(live.is_paused());
        assert_eq!(availability_now(&live, &gpu), Availability::PausedByHost);
        live.set_paused(false);
        assert_eq!(availability_now(&live, &gpu), Availability::Idle);
    }

    #[tokio::test]
    async fn gpu_loss_cancels_active_room_lease_even_when_device_is_already_back() {
        use crate::gpu::{Device, ReadFailure};

        let gpu = Telemetria::default();
        let live = crate::control::Live::new();
        live.set_leases(1);
        gpu.set_device_for_test(Device::Ready("GPU-test".into()));
        let mut rx = gpu.device_rx();
        let mut seen = rx.borrow_and_update().loss_generation;
        let (control, _watch) = room::RoomControl::new(None, network::unix_seconds() + 60);
        let mut leases = Leases::default();
        leases.map.insert("L1".into(), ActiveLease {
            id: "L1".into(),
            room: control,
            progress: Default::default(),
            own: Arc::new(Progress::default()),
            confirm: None,
        });
        gpu.set_device_for_test(Device::Lost(ReadFailure::NoDevice));
        gpu.set_device_for_test(Device::Ready("GPU-test".into()));

        rx.changed().await.unwrap();
        let generation = rx.borrow_and_update().loss_generation;
        assert!(gpu.loss().is_none());
        gpu_loss_leases(generation, &mut seen, &mut leases, &live);
        assert!(leases.map["L1"].room.cancelled());
        assert!(leases.map["L1"].room.stage_released());
    }

    #[tokio::test]
    async fn heartbeat_carries_gpu_telemetry() {
        let cfg = nodo_con_modello("tele");
        assert!(heartbeat_msg(&Leases::default(), &cfg, &Shared::default()).telemetry.unwrap().gpus.is_empty(), "CPU-only node should report no GPU");
        cfg.gpu.imposta(&crate::gpu::interpreta("RTX Test, 8192, 2048, 55, 63, 120, 555.42"));
        let g = heartbeat_msg(&Leases::default(), &cfg, &Shared::default()).telemetry.unwrap().gpus;
        assert_eq!(g.len(), 1);
        assert_eq!((g[0].utilization_percent, g[0].temperature_celsius, g[0].vram_used_bytes), (55, 63, 2048 << 20));
    }

    #[tokio::test]
    async fn paused_session_rejects_a_stage_assignment_in_transit() {
        let (cfg, stages) = nodo_stadi("paused-stage-assign").await;
        stages.stop_all().await;
        cfg.live.set_paused(true);
        let (mut coordinator, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
        coordinator.manda(coordinator_message::Body::StageAssign(assignment("paused-chain", 2, 1, 2, 0))).await;
        let status = coordinator.attendi(2000, |body| match body {
            node_message::Body::StageStatus(status) => Some(status.clone()),
            _ => None,
        }).await.unwrap();
        assert_eq!((status.chain_id.as_str(), status.assign_epoch, status.state()), ("paused-chain", 2, State::Failed));
        assert_eq!(status.error, "room stage failed");
        assert!(stages.head().is_none());
    }
}
