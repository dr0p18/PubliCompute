//! The agent enrolls with the coordinator, advertises local capacity and
//! runs stage processes for coordinator assignments. Encrypted room turns are
//! routed directly to the local head's service pipe.

mod bridge;
mod contribution;
mod control;
mod custom_cache;
mod engine;
mod enroll;
mod framed;
pub mod gguf_partial;
mod gguf_seed;
mod gpu;
mod hardware;
mod identity;
mod models;
mod nat;
mod network;
mod peer_echo;
mod session;
mod stages;
mod transport;

use std::{path::{Path, PathBuf}, sync::Arc, time::Duration};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use contribution::{Contribution, Preference, PreferenceMode};
use publicompute_proto::common::EngineKind;
use tracing::{error, info, warn};

#[derive(Parser)]
#[command(version, about = "PubliCompute node agent")]
struct Args {
    /// UDP endpoint of the coordinator.
    #[arg(long, global = true, default_value = "127.0.0.1:7443")]
    coordinator: String,
    /// Server name to verify in the coordinator certificate.
    #[arg(long, global = true, default_value = "localhost")]
    server_name: String,
    /// PEM trust anchor for the coordinator connection.
    #[arg(long, global = true)]
    ca: Option<PathBuf>,
    /// Directory for the enrollment identity and local state.
    /// It must be a real local directory and stay at the same path while the agent runs.
    /// Custom service units specify its real path.
    #[arg(long, default_value = "data/agent")]
    data_dir: PathBuf,
    /// Local control socket path. A configured path grants access to the agent group.
    #[arg(long)]
    control_socket: Option<PathBuf>,

    /// Declared power limit as a percentage of rated power.
    #[arg(long, default_value_t = 70, value_parser = clap::value_parser!(u32).range(30..=100))]
    power_limit_percent: u32,
    /// Select a driver-reported device by index or override the reported name and memory.
    #[arg(long)]
    gpu: Option<String>,
    /// Driver version to report with a manual GPU override. The driver query supplies the default.
    #[arg(long)]
    gpu_driver: Option<String>,
    /// NVIDIA GPU UUID to use and monitor.
    #[arg(long, env = "PUBLICOMPUTE_GPU_UUID", conflicts_with = "gpu")]
    gpu_uuid: Option<String>,
    /// Grace period between sending SIGTERM and SIGKILL.
    #[arg(long, default_value_t = 10, hide = true)]
    stop_grace_secs: u64,
    /// Wait for exit after forced termination before reporting a stuck stage.
    #[arg(long, default_value_t = 15, hide = true)]
    kill_wait_secs: u64,

    /// Region advertised in the handshake. An empty value leaves it unset.
    /// An administrative assignment takes precedence over this hint.
    #[arg(long = "region", env = "PUBLICOMPUTE_REGION", default_value = "")]
    region: String,

    /// Skip the NAT probe and advertise an unknown classification.
    #[arg(long = "skip-nat-probe")]
    senza_prova_nat: bool,
    /// STUN host used to classify the node's UDP mapping.
    #[arg(long, global = true, env = "PUBLICOMPUTE_STUN_HOST", default_value = "relay.publicompute.com")]
    stun_host: String,
    /// First UDP port of the STUN target.
    #[arg(long, global = true, env = "PUBLICOMPUTE_STUN_PORT_A", default_value_t = 3478)]
    stun_port_a: u16,
    /// Second UDP port of the STUN target. Compare the two mapped ports to detect a symmetric mapping.
    #[arg(long, global = true, env = "PUBLICOMPUTE_STUN_PORT_B", default_value_t = 3479)]
    stun_port_b: u16,

    /// Relay URL for stage links. The bridge uses this relay with discovery disabled.
    /// Without a URL, stage links use direct TCP.
    #[arg(long, env = "PUBLICOMPUTE_RELAY")]
    relay: Option<String>,

    /// Stage executable for running assigned chain stages.
    #[arg(long)]
    stage_bin: Option<PathBuf>,
    /// Stage log directory. Defaults to the stage subdirectory of the data directory.
    #[arg(long)]
    stage_log_dir: Option<PathBuf>,
    /// CPU thread count for each stage process.
    #[arg(long, default_value_t = 6)]
    stage_threads: u32,
    /// Number of stage layers to offload to the GPU. Use 999 to offload all layers.
    #[arg(long, default_value_t = 999)]
    stage_ngl: i32,
    /// Additional stage executable argument. Repeat to pass multiple arguments.
    #[arg(long = "stage-arg", allow_hyphen_values = true)]
    stage_args: Vec<String>,
    /// Startup deadline covering weight loading and chain connection setup.
    #[arg(long, default_value_t = 900)]
    stage_load_timeout_secs: u64,
    /// Permit unsigned assignments to start over plaintext. Use only in a test environment.
    #[arg(long = "allow-plaintext-stages", default_value_t = false)]
    stadi_in_chiaro: bool,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Print the NAT class and exit.
    NatCheck,
    /// Verify the coordinator's QUIC endpoint without enrolling.
    CoordinatorCheck,
    /// Replace the installed package directory in one filesystem operation.
    #[cfg(target_os = "linux")]
    #[command(hide = true)]
    SwapInstall { staging: PathBuf, installed: PathBuf },
}

fn main() {
    let args = Args::parse();
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    match run_command(args) {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            error!("{e:#}");
            std::process::exit(1);
        }
    }
}

fn run_command(args: Args) -> Result<i32> {
    let local = if args.command.is_none() {
        stages::validate_extra_args(&args.stage_args)?;
        if args.ca.is_none() {
            bail!("--ca is required for the coordinator QUIC certificate");
        }
        std::fs::create_dir_all(&args.data_dir).with_context(|| format!("create {}", args.data_dir.display()))?;
        let live = control::Live::open(&args.data_dir)?;
        let path = args.control_socket.clone().unwrap_or_else(|| args.data_dir.join("agent.sock"));
        Some((control::Listener::bind(path, args.control_socket.is_some())?, live))
    } else {
        None
    };
    let data_dir_lock = local.as_ref().map(|(_, live)| live.clone());
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let result = runtime.block_on(async {
        match &args.command {
            Some(Command::NatCheck) => {
                println!("{}", nat::classifica(&stun_config(&args)).await);
                Ok(0)
            }
            Some(Command::CoordinatorCheck) => {
                let t = coordinator_transport(&args).await?;
                let conn = tokio::time::timeout(Duration::from_secs(10), t.connect_anonymous())
                    .await.context("coordinator QUIC check timed out")??;
                conn.close(0u32.into(), b"");
                println!("Coordinator reachable over QUIC");
                Ok(0)
            }
            #[cfg(target_os = "linux")]
            Some(Command::SwapInstall { staging, installed }) => swap_install(staging, installed).map(|()| 0),
            None => {
                let (listener, live) = local.expect("agent control state");
                run(args, listener, live).await
            }
        }
    });
    runtime.shutdown_timeout(Duration::from_secs(1));
    drop(data_dir_lock);
    result
}

#[cfg(target_os = "linux")]
fn swap_install(staging: &std::path::Path, installed: &std::path::Path) -> Result<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    match std::fs::symlink_metadata(installed) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(std::fs::rename(staging, installed)?),
        Err(e) => return Err(e.into()),
        Ok(m) if !m.is_dir() => bail!("{} is not an installation directory", installed.display()),
        Ok(_) => {}
    }
    let staging = CString::new(staging.as_os_str().as_bytes())?;
    let installed = CString::new(installed.as_os_str().as_bytes())?;
    // Exchanging two nonempty directories requires the platform-specific rename operation.
    let rc = unsafe {
        libc::renameat2(libc::AT_FDCWD, staging.as_ptr(), libc::AT_FDCWD, installed.as_ptr(), libc::RENAME_EXCHANGE)
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error()).context("exchange installation directories");
    }
    Ok(())
}

fn stun_config(args: &Args) -> nat::StunCfg {
    nat::StunCfg::new(args.stun_host.clone(), args.stun_port_a, args.stun_port_b)
}

async fn coordinator_transport(args: &Args) -> Result<transport::Transport> {
    let ca = read_pem_cert(args.ca.as_ref().context("--ca is required for the coordinator QUIC certificate")?)?;
    let addr = tokio::net::lookup_host(&args.coordinator).await?
        .next()
        .context("could not resolve the coordinator address")?;
    transport::Transport::new(addr, args.server_name.clone(), ca)
}

async fn check_stage_release(bin: &Path) -> Result<()> {
    // The release in Hello represents both the agent and its installed stage.
    let output = tokio::time::timeout(
        Duration::from_secs(5),
        tokio::process::Command::new(bin).arg("--version").kill_on_drop(true).output(),
    ).await;
    if !matches!(output, Ok(Ok(out)) if out.status.success()
        && String::from_utf8_lossy(&out.stdout).trim() == concat!("publicompute-stage ", env!("CARGO_PKG_VERSION")))
    {
        bail!("{} must be publicompute-stage {}", bin.display(), env!("CARGO_PKG_VERSION"));
    }
    Ok(())
}

async fn open_custom_cache(
    data_dir: &Path,
    models_dir: &Path,
    live: Arc<control::Live>,
) -> Option<custom_cache::CustomCache> {
    match custom_cache::CustomCache::open(
        data_dir,
        models_dir,
        custom_cache::DEFAULT_GRACE,
        move || live.notify(),
    )
    .await
    {
        Ok(cache) => Some(cache),
        Err(error) => {
            warn!(%error, "custom model cache unavailable, custom downloads disabled");
            None
        }
    }
}

async fn run(args: Args, listener: control::Listener, live: Arc<control::Live>) -> Result<i32> {
    let contribution = Contribution::open(&args.data_dir, Preference {
        modo: PreferenceMode::Idle,
        revision: 0,
        download_policy: Default::default(),
    })?;
    let telemetria_gpu = Arc::new(gpu::Telemetria::default());
    let (engine_state, engine_rx) = tokio::sync::watch::channel(control::EngineState::Starting);
    let control = control::Control::new(
        contribution.clone(),
        telemetria_gpu.clone(),
        live.clone(),
        engine_rx,
    );
    if let Ok(Some(id)) = identity::load(&args.data_dir) {
        live.set_identity(Some(Arc::new(id)));
    }
    listener.serve(control.clone())?;

    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let (uscita_tx, mut uscita_rx) = tokio::sync::watch::channel(false);
    // The first signal gives the session time to announce departure. A second skips the wait.
    let (segnali_tx, segnali_rx) = tokio::sync::mpsc::channel::<()>(4);
    control.attach_shutdown(segnali_tx.clone());
    tokio::spawn(inoltra_segnali(segnali_tx));
    tokio::spawn(arresto(segnali_rx, uscita_tx, stop_tx, session::ATTESA_USCITA + Duration::from_secs(5)));

    if let Some(bin) = &args.stage_bin {
        if let Err(error) = check_stage_release(bin).await {
            control.require_update(error.to_string());
            let _ = uscita_rx.wait_for(|stop| *stop).await;
            return Ok(0);
        }
    }

    let t = tokio::select! {
        t = coordinator_transport(&args) => t?,
        _ = uscita_rx.wait_for(|stop| *stop) => return Ok(0),
    };
    let cuda_devices = std::env::var_os("CUDA_VISIBLE_DEVICES");
    let gpu_index = args.gpu.as_deref().filter(|gpu| gpu.parse::<u32>().is_ok());
    let selector = args.gpu_uuid.as_deref().or(args.gpu.as_deref()).or_else(|| {
        cuda_devices.as_deref().map(|v| v.to_str().unwrap_or(""))
    });
    let gpu_uuid = match selector {
        Some(value) if value.len() == 40 && value.starts_with("GPU-") => Some(value.to_owned()),
        Some(value) if value.parse::<u32>().is_ok() => gpu::resolve_index(value).await,
        _ => None,
    };
    let first = gpu::read(gpu_uuid.as_deref()).await;
    let track_gpu = gpu_uuid.is_some()
        || (selector.is_none() && first.as_ref().is_ok_and(|cards| !cards.is_empty()));
    let unresolved_index = gpu_index.is_some() && gpu_uuid.is_none();
    let detected = first.as_deref().unwrap_or_default().to_vec();
    gpu::avvia_campionatore(telemetria_gpu.clone(), first, track_gpu, gpu_uuid.clone()).await;
    if track_gpu && identity::load(&args.data_dir)?.is_none() {
        // Initial enrollment requires an inventory. An enrolled node can reconnect while paused.
        let mut device = telemetria_gpu.device_rx();
        tokio::select! {
            ready = device.wait_for(|state| matches!(state.device, gpu::Device::Ready(_))) => { ready?; }
            _ = uscita_rx.wait_for(|stop| *stop) => return Ok(0),
        }
        if *uscita_rx.borrow() {
            return Ok(0);
        }
    }
    let selected = if track_gpu { telemetria_gpu.letture() } else { detected };
    // An absent driver inventory still permits the agent to start.
    let gpus: Vec<hardware::ManualGpu> = match args.gpu.as_deref().filter(|_| gpu_index.is_none()) {
        Some(forzata) => {
            let mut g = parse_gpu(forzata)?;
            g.driver_version = args.gpu_driver.clone().or_else(|| selected.first().map(|card| card.driver.clone())).unwrap_or_default();
            vec![g]
        }
        None => selected.into_iter().filter(|_| !unresolved_index)
            .map(|l| hardware::ManualGpu { name: l.name, vram_bytes: l.vram_totale, driver_version: l.driver })
            .collect(),
    };
    if gpus.is_empty() {
        info!("no NVIDIA GPU detected; reporting a CPU-only node");
    }
    let models_dir = args.data_dir.join("models");
    let mut hw = hardware::profile(&gpus, EngineKind::LlamaCpp, args.power_limit_percent, &args.data_dir);
    if let (Some(bin), false) = (args.stage_bin.as_deref(), hw.gpus.is_empty()) {
        let detected_uuid = track_gpu
            .then(|| telemetria_gpu.letture().first().map(|card| card.uuid.clone()))
            .flatten()
            .filter(|uuid| !uuid.is_empty());
        let uuid = gpu_uuid.as_deref().or(detected_uuid.as_deref());
        let bw = gpu::probe_pcie_h2d_bandwidth(bin, uuid).await;
        hardware::set_pcie_h2d_bandwidth(&mut hw, bw);
    }

    let secs = Duration::from_secs;
    let stats = Arc::new(engine::stats::Stats::new(Some(&args.data_dir)));
    let stages = match args.stage_bin.as_ref() {
        Some(bin) => {
            if let Err(err) = std::fs::create_dir_all(&models_dir) {
                warn!(%err, path = %models_dir.display(), "cannot create models directory");
            }
            let custom_cache = open_custom_cache(&args.data_dir, &models_dir, live.clone()).await;
            let env = gpu_uuid
                .clone()
                .or_else(|| cuda_devices.map(|value| value.to_string_lossy().into_owned()))
                .map(|value| ("CUDA_VISIBLE_DEVICES".into(), value))
                .into_iter()
                .collect();
            Some(stages::Stages::new(stages::StagesConfig {
                stage_bin: bin.clone(),
                model: None,
                weights_sha256: Vec::new(),
                models_dir: models_dir.clone(),
                custom_cache,
                disk_reservations: live.disk_reservations.clone(),
                live_notify: Some(live.clone()),
                custom_load_timeout: stages::CUSTOM_LOAD_TIMEOUT,
                gpu_device: Some(telemetria_gpu.device_rx()),
                http_client: None,
                space_checker: Arc::new(gguf_partial::DiskSpace),
                vram_probe: None,
                ram_probe: None,
                log_dir: args.stage_log_dir.clone().unwrap_or_else(|| args.data_dir.join("stadi")),
                threads: args.stage_threads,
                ngl: args.stage_ngl,
                extra_args: args.stage_args.clone(),
                env,
                load_timeout: secs(args.stage_load_timeout_secs),
                stop_grace: secs(args.stop_grace_secs),
                kill_wait: secs(args.kill_wait_secs),
                ca_path: args.ca.clone(),
                tls_dir: args.data_dir.join("stadi").join("tls"),
                in_chiaro: args.stadi_in_chiaro,
            }))
        }
        None => None,
    };
    if let Some(stages) = &stages {
        control.attach_stages(stages.clone());
    }
    engine_state.send_replace(control::EngineState::Parked);

    // Probe once at startup and share only the NAT classification.
    let nat_class = if args.senza_prova_nat {
        nat::NatClass::Sconosciuto
    } else {
        nat::classifica(&stun_config(&args)).await
    };
    info!("NAT type: {nat_class}");
    control.set_nat_class(nat_class);
    if nat_class == nat::NatClass::Bloccato {
        warn!("UDP hole-punching is blocked by your NAT/firewall (NAT: blocked); relay data-plane is disabled, so this node cannot join Chains");
    }
    // Share one bridge endpoint across the node's assignments. Its key stays in
    // the data directory and only the public endpoint ID is advertised.
    let bridge = match (&args.relay, &stages) {
        (Some(relay), Some(s)) => {
            let chiave = bridge::load_key(&args.data_dir.join("iroh.key"))?;
            let p = bridge::Bridge::new(relay, chiave).await?;
            if !p.in_linea(Duration::from_secs(30)).await {
                warn!("relay {relay} unreachable after 30 s; the bridge will retry");
            }
            info!(id = %p.id(), relay = %relay, "iroh chain bridge ready");
            s.set_bridge(p.clone());
            control.attach_bridge(p.clone());
            Some(p)
        }
        (Some(_), None) if args.stage_bin.is_none() => {
            // Shared configuration may set a relay even on nodes that never start a stage.
            warn!("--relay requires --stage-bin; ignoring it");
            None
        }
        _ => None,
    };
    let cfg = session::NodeConfig {
        hardware: hw,
        stats,
        disk_dir: if stages.is_some() { models_dir } else { args.data_dir.clone() },
        stages,
        region: args.region.clone(),
        nat_class: nat_class.as_str().to_string(),
        iroh_node_id: bridge.as_ref().map(|p| p.id()).unwrap_or_default(),
        contribution,
        gpu: telemetria_gpu,
        output: uscita_rx.clone(),
        live,
    };
    let shared = Arc::new(session::Shared::default());

    let result = connect_loop(&args, &t, cfg, &shared, stop_rx).await;
    let blocked = match &result {
        Err(error) if error.is::<session::IncompatibleRelease>() => {
            control.require_update(error.to_string());
            true
        }
        _ => false,
    };
    if let Some(p) = &bridge {
        p.close().await;
    }
    if blocked {
        let _ = uscita_rx.wait_for(|stop| *stop).await;
        return Ok(0);
    }
    result?;
    Ok(0)
}

async fn connect_loop(
    args: &Args,
    t: &transport::Transport,
    mut cfg: session::NodeConfig,
    shared: &Arc<session::Shared>,
    stop_rx: tokio::sync::watch::Receiver<bool>,
) -> Result<()> {
    let mut backoff = Duration::from_secs(1);
    let live = cfg.live.clone();
    loop {
        let Some((conn, id)) = connect(args, t, &mut cfg, &stop_rx, &mut backoff).await? else {
            return Ok(());
        };
        info!(node = %id.node_id, "connected to the coordinator");
        if let Some(s) = &cfg.stages {
            // Share the enrolled identity with stage processes for mutual TLS.
            match s.set_identity(&id) {
                Ok(()) => s.configure_rooms(t.server_name(), t.address(), &id),
                Err(e) => warn!("could not write stage TLS files: {e:#}"),
            }
        }
        backoff = Duration::from_secs(1);
        match session::run(conn, &cfg, shared.clone(), stop_rx.clone()).await {
            session::SessionEnd::Shutdown => return Ok(()),
            session::SessionEnd::Reconnect => continue,
            session::SessionEnd::Banned => bail!("coordinator banned this node"),
            session::SessionEnd::IncompatibleRelease(error) => return Err(error.into()),
            session::SessionEnd::Unauthenticated => {
                warn!("coordinator did not recognize the node; enrolling again");
                live.set_identity(None);
                identity::forget(&args.data_dir)?;
            }
            session::SessionEnd::Lost(e) => {
                warn!("session lost: {e:#}");
                sleep_or_stop(&stop_rx, &cfg.output, &mut backoff).await;
            }
        }
    }
}

async fn connect(
    args: &Args,
    t: &transport::Transport,
    cfg: &mut session::NodeConfig,
    stop_rx: &tokio::sync::watch::Receiver<bool>,
    backoff: &mut Duration,
) -> Result<Option<(quinn::Connection, identity::Identity)>> {
    let mut leaving = cfg.output.clone();
    loop {
        // Between sessions there is no active connection to notify of shutdown.
        if *stop_rx.borrow() || *cfg.output.borrow() {
            return Ok(None);
        }
        if cfg.gpu_profile_missing() && !cfg.gpu.unavailable() {
            let cards = cfg.gpu.letture();
            if let Some(card) = cards.first() {
                hardware::set_detected_gpu(&mut cfg.hardware, card, None);
                if let Some(bin) = args.stage_bin.as_deref() {
                    let uuid = (!card.uuid.is_empty()).then_some(card.uuid.as_str());
                    let bw = gpu::probe_pcie_h2d_bandwidth(bin, uuid).await;
                    hardware::set_pcie_h2d_bandwidth(&mut cfg.hardware, bw);
                }
            }
        }
        let id = match identity::load(&args.data_dir)? {
            Some(id) => {
                cfg.live.set_identity(Some(Arc::new(id.clone())));
                id
            }
            None => {
                if cfg.gpu_profile_missing() {
                    let mut device = cfg.gpu.device_rx();
                    tokio::select! {
                        ready = device.wait_for(|state| matches!(state.device, gpu::Device::Ready(_))) => { ready?; }
                        _ = leaving.wait_for(|stop| *stop) => return Ok(None),
                    }
                    continue;
                }
                let result = tokio::select! {
                    id = enroll::enroll(t, &args.data_dir, cfg.hardware.clone()) => id,
                    _ = leaving.wait_for(|stop| *stop) => return Ok(None),
                };
                match result {
                    Ok(id) => {
                        cfg.live.set_identity(Some(Arc::new(id.clone())));
                        id
                    }
                    Err(e) if e.is::<session::IncompatibleRelease>() => return Err(e),
                    Err(e) => {
                        warn!("enrollment failed: {e:#}");
                        sleep_or_stop(stop_rx, &cfg.output, backoff).await;
                        continue;
                    }
                }
            }
        };
        let conn = tokio::select! {
            conn = t.connect(&id) => conn,
            _ = leaving.wait_for(|stop| *stop) => return Ok(None),
        };
        let conn = match conn {
            Ok(c) => c,
            Err(e) => {
                warn!("connection failed: {e:#}");
                sleep_or_stop(stop_rx, &cfg.output, backoff).await;
                continue;
            }
        };
        return Ok(Some((conn, id)));
    }
}

/// Route Ctrl-C and, on Unix, SIGTERM into the same shutdown sequence.
async fn inoltra_segnali(tx: tokio::sync::mpsc::Sender<()>) {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate()).ok();
        loop {
            let visto = match term.as_mut() {
                Some(t) => tokio::select! {
                    r = tokio::signal::ctrl_c() => r.is_ok(),
                    r = t.recv() => r.is_some(),
                },
                None => tokio::signal::ctrl_c().await.is_ok(),
            };
            if !visto || tx.send(()).await.is_err() {
                return;
            }
        }
    }
    #[cfg(not(unix))]
    {
        while tokio::signal::ctrl_c().await.is_ok() {
            if tx.send(()).await.is_err() {
                return;
            }
        }
    }
}

/// Request an acknowledged departure on the first signal. A second signal or
/// an expired grace period cancels the shutdown wait.
async fn arresto(
    mut segnali: tokio::sync::mpsc::Receiver<()>,
    uscita_tx: tokio::sync::watch::Sender<bool>,
    stop_tx: tokio::sync::watch::Sender<bool>,
    tetto: Duration,
) {
    if segnali.recv().await.is_none() {
        return;
    }
    info!("shutdown requested; notifying the coordinator");
    let _ = uscita_tx.send(true);
    tokio::select! {
        _ = segnali.recv() => info!("second signal received, exiting immediately"),
        _ = tokio::time::sleep(tetto) => warn!("shutdown grace period of {} s expired", tetto.as_secs()),
    }
    let _ = stop_tx.send(true);
}

async fn sleep_or_stop(stop: &tokio::sync::watch::Receiver<bool>, output: &tokio::sync::watch::Receiver<bool>, backoff: &mut Duration) {
    let mut stop = stop.clone();
    let mut output = output.clone();
    let jitter = Duration::from_millis(rand::random::<u64>() % 500);
    tokio::select! {
        _ = tokio::time::sleep(*backoff + jitter) => {}
        _ = stop.changed() => {}
        _ = output.changed() => {}
    }
    *backoff = (*backoff * 2).min(Duration::from_secs(60));
}

fn parse_gpu(s: &str) -> Result<hardware::ManualGpu> {
    let (name, gb) = s.rsplit_once(':').context("expected --gpu in \"name:GB\" format")?;
    let gb: f64 = gb.parse().context("invalid VRAM size in GB")?;
    Ok(hardware::ManualGpu { name: name.to_string(), vram_bytes: (gb * (1u64 << 30) as f64) as u64, driver_version: String::new() })
}

fn read_pem_cert(p: &PathBuf) -> Result<Vec<u8>> {
    let text = std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?;
    let b64: String = text
        .lines()
        .skip_while(|l| !l.starts_with("-----BEGIN CERTIFICATE-----"))
        .skip(1)
        .take_while(|l| !l.starts_with("-----END CERTIFICATE-----"))
        .collect();
    if b64.is_empty() {
        bail!("{}: no PEM certificate", p.display());
    }
    base64_decode(&b64)
}

/// Decode the standard Base64 alphabet used by PEM files.
fn base64_decode(s: &str) -> Result<Vec<u8>> {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=') {
        let v = T.iter().position(|x| *x == c).context("invalid base64 character")? as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::{mpsc, watch};

    #[test]
    fn startup_rejects_forbidden_stage_args() {
        for flag in ["--model", "--cache-type-k", "--cache-type-v", "--flash-attn", "--draft-max-tokens", "--draft-source", "--mtp"] {
            let args = Args::try_parse_from([
                "publicompute-agent", "--ca", "ca.pem", "--stage-arg", &format!("{flag}=x"),
            ]).unwrap();
            let err = run_command(args).unwrap_err().to_string();
            assert!(err.contains(flag), "{flag}: {err}");
        }
    }

    /// The first signal requests departure. The second ends the grace period.
    #[tokio::test]
    async fn second_signal_exits_immediately() {
        let (tx, rx) = mpsc::channel(4);
        let (uscita_tx, uscita_rx) = watch::channel(false);
        let (stop_tx, stop_rx) = watch::channel(false);
        let task = tokio::spawn(arresto(rx, uscita_tx, stop_tx, Duration::from_secs(60)));
        tx.send(()).await.unwrap();
        let mut u = uscita_rx.clone();
        tokio::time::timeout(Duration::from_secs(2), u.wait_for(|v| *v)).await.expect("expected the departure signal").unwrap();
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!*stop_rx.borrow(), "first signal should allow graceful shutdown");
        let t0 = std::time::Instant::now();
        tx.send(()).await.unwrap();
        let mut s = stop_rx.clone();
        tokio::time::timeout(Duration::from_secs(2), s.wait_for(|v| *v)).await.expect("arresto").unwrap();
        assert!(t0.elapsed() < Duration::from_millis(500));
        task.await.unwrap();
    }

    /// The grace deadline ends shutdown even when no second signal arrives.
    #[tokio::test]
    async fn shutdown_deadline_forces_exit() {
        let (tx, rx) = mpsc::channel(4);
        let (uscita_tx, _uscita_rx) = watch::channel(false);
        let (stop_tx, stop_rx) = watch::channel(false);
        tokio::spawn(arresto(rx, uscita_tx, stop_tx, Duration::from_millis(200)));
        tx.send(()).await.unwrap();
        let mut s = stop_rx.clone();
        tokio::time::timeout(Duration::from_secs(2), s.wait_for(|v| *v)).await.expect("forced shutdown at the deadline").unwrap();
    }
}
