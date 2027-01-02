//! Interactive TUI (Home, Dashboard, Settings, lobby/join/create, embedded Web UI)
//! and one-shot CLI dispatch over the local agent socket.

mod chat;
mod custom;
mod render;
mod room_chat;
mod serve;
mod sock;
mod status;
mod update;

use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, IsTerminal, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{mpsc, Arc, Condvar, Mutex},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use crossterm::{
    cursor,
    event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    execute,
    terminal::{self, EnterAlternateScreen, LeaveAlternateScreen},
};
use serde_json::{json, Value};

use sock::{RequestError, Socket};
use status::Status;

const SERVE_LISTEN: &str = "127.0.0.1:8421";
const SERVE_URL: &str = "http://127.0.0.1:8421/ui";
const QUIT_CONFIRM: &str = "Quit PubliCompute? Press [Enter] to confirm, or any other key to cancel.";
const USAGE: &str = "usage: publicompute [--data-dir DIR | --socket FILE] [--version | version | status [--json] | lucky [--slice|--full] [--api URL] [--yes] | custom [--help] | pause | start | update [--yes] | uninstall [--keep-models | --remove-models] | chat [-v] [--model ID] [--api URL] [\"question\"] | serve [--help]]";
const UNINSTALLER: &str = "/opt/publicompute-agent/uninstall.sh";

fn main() {
    std::process::exit(run(std::env::args().skip(1).collect()));
}

fn run(args: Vec<String>) -> i32 {
    let (socket, rest) = match parse_args(args) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("! {e}\n{USAGE}");
            return 1;
        }
    };
    if rest.is_empty() && std::io::stdout().is_terminal() && std::io::stdin().is_terminal()
        && std::env::var("TERM").as_deref() != Ok("dumb")
    {
        return match interactive(&socket) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("! {e}");
                1
            }
        };
    }
    let result = match rest.first().map(String::as_str) {
        Some("chat") => chat::run(&socket, &rest[1..]),
        Some("serve") => serve::run(&socket, &rest[1..]),
        Some("update") => return update::run(&socket, &rest[1..]),
        _ => command(&socket, &rest).and_then(|out| {
            if out.is_empty() {
                Ok(())
            } else {
                write_stdout_line(&out)
            }
        }),
    };
    match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("! {e}");
            1
        }
    }
}

/// Extract socket overrides from any position and return the remaining command arguments.
fn parse_args(args: Vec<String>) -> Result<(Socket, Vec<String>), String> {
    let mut socket = None;
    let mut dir = None;
    let mut rest = Vec::new();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        if a == "--" && rest.first().is_some_and(|command| command == "chat") {
            rest.push(a);
            rest.extend(it);
            break;
        }
        match a.as_str() {
            "--data-dir" => dir = Some(PathBuf::from(it.next().ok_or("--data-dir needs a value")?)),
            "--socket" => socket = Some(PathBuf::from(it.next().ok_or("--socket needs a value")?)),
            _ => rest.push(a),
        }
    }
    let socket = socket.or_else(|| dir.map(|p| p.join("agent.sock"))).map_or(Socket::Default, Socket::Explicit);
    Ok((socket, rest))
}

/// Dispatch a one-shot command and return its printable response or error.
fn command(socket: &Socket, args: &[String]) -> Result<String, String> {
    command_with_uninstaller(socket, args, uninstall)
}

fn command_with_uninstaller(
    socket: &Socket,
    args: &[String],
    uninstall: impl FnOnce(&[String]) -> Result<(), String>,
) -> Result<String, String> {
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["--help"] | ["-h"] => Ok(USAGE.into()),
        ["--version"] | ["version"] => Ok(version(socket)),
        [] | ["status"] => {
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs();
            Ok(status::status_text(&sock::get_status(socket)?, now))
        }
        ["status", "--json"] => {
            let v = sock::request(socket, &serde_json::json!({"op": "status"}))?;
            Ok(v["status"].to_string())
        }
        ["lucky", ..] => custom::lucky(socket, &args[1..]),
        ["custom", ..] => custom::run(socket, &args[1..]),
        ["pause"] => switch_pause(socket, true),
        ["start"] => switch_pause(socket, false),
        ["uninstall"] | ["uninstall", "--keep-models" | "--remove-models"] => {
            uninstall(&args[1..])?;
            Ok(String::new())
        }
        _ => Err(format!("unknown command\n{USAGE}")),
    }
}

/// Pause or start the card. Asking first lets us tell the user when the card is
/// already in that state, instead of silently doing nothing.
fn switch_pause(socket: &Socket, pause: bool) -> Result<String, String> {
    let status = sock::get_status(socket)?;
    if let Some(message) = status.update_message() {
        return Err(message);
    }
    if status.paused == pause {
        if pause {
            sock::set_pause(socket, true)?;
        }
        let notice = if pause {
            "already paused: run `publicompute start` to rejoin the network"
        } else {
            "already running: run `publicompute pause` to leave the network"
        };
        return Ok(notice.into());
    }
    sock::set_pause(socket, pause)?;
    Ok(if pause { "paused" } else { "started" }.into())
}

fn uninstall(args: &[String]) -> Result<(), String> {
    let script = Path::new(UNINSTALLER);
    if !script.is_file() {
        return Err(sock::connect_error(script, &std::io::ErrorKind::NotFound.into(), false));
    }
    let root = Command::new("id").arg("-u").output().is_ok_and(|o| o.status.success() && o.stdout == b"0\n");
    let mut command = if root {
        Command::new(script)
    } else {
        let mut sudo = Command::new("sudo");
        sudo.arg("--").arg(script);
        sudo
    };
    run_uninstaller(&mut command, args)
}

fn run_uninstaller(command: &mut Command, args: &[String]) -> Result<(), String> {
    let status = command.args(args).status().map_err(|e| format!("cannot run uninstaller: {e}"))?;
    if !status.success() {
        return Err(format!("uninstaller exited with {status}"));
    }
    Ok(())
}

fn version(socket: &Socket) -> String {
    let mut text = concat!("publicompute ", env!("CARGO_PKG_VERSION")).to_string();
    if let Ok(reply) = sock::request(socket, &serde_json::json!({"op": "status"})) {
        if let Some(version) = reply["status"]["version"].as_str() {
            text.push_str(&format!("\npublicompute-agent {version}"));
        }
    }
    text
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ReturnScreen {
    Home,
    #[default]
    Dashboard,
    Settings,
}

#[derive(Clone, Debug)]
enum Screen {
    WelcomeChoice,
    LobbyBrowser {
        rooms: Vec<custom::LobbyRoom>,
        selected: usize,
        loading: bool,
        error: String,
    },
    JoinCodePrompt {
        input: String,
        error: String,
    },
    JoinPreview {
        code: Option<String>,
        room_id: Option<String>,
        view: render::JoinPreviewView,
        busy: bool,
        error: String,
    },
    NewChainWizard {
        view: render::WizardView,
        busy: bool,
        error: String,
    },
    DownloadPolicyChoice,
    Dashboard,
    Settings,
    RoomPanel {
        view: render::RoomPanelView,
        loading: bool,
        error: String,
        back: ReturnScreen,
    },
    DiskManager {
        entries: Vec<status::CacheEntry>,
        selected: usize,
        loading: bool,
        error: String,
        back: ReturnScreen,
    },
}

impl Default for Screen {
    fn default() -> Self {
        Self::Dashboard
    }
}

enum Msg {
    Status(Status),
    Refreshed(u64, Status),
    Down(String),
    Key(KeyEvent),
    Resize,
    Cleaned(Cleanup, Result<Value, RequestError>),
    LobbyLoaded(Result<Vec<custom::LobbyRoom>, String>),
    PreviewLoaded {
        code: Option<String>,
        room_id: Option<String>,
        result: Result<render::JoinPreviewView, String>,
    },
    JoinDone(Result<String, String>),
    CreateDone(Result<(String, Option<String>), String>),
    PreferenceDone(Result<String, String>),
    RoomLoaded(Result<render::RoomPanelView, String>),
    CodeRotated(Result<String, String>),
    RoomLeft(Result<String, String>),
    DiskLoaded(Result<Vec<status::CacheEntry>, String>),
    DiskActionDone(Result<String, String>),
}

fn default_wizard_screen() -> Screen {
    Screen::NewChainWizard {
        view: render::WizardView {
            ctx: "64k".into(),
            max_rtt: 60,
            ram_offload: true,
            download_policy: "slice".into(),
            ..Default::default()
        },
        busy: false,
        error: String::new(),
    }
}

#[derive(Clone, Copy)]
enum Cleanup {
    Delete,
    Keep,
}

// Child process wrapper for `publicompute serve`; kills and reaps on drop to avoid orphans.
struct ServeProcess {
    child: Child,
    last_stderr: Arc<Mutex<String>>,
}

impl Drop for ServeProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Default)]
struct Tui {
    status: Option<Status>,
    status_generation: u64,
    notice: String,
    cleaning: Option<String>,
    screen: Screen,
    screen_initialized: bool,
    settings_back: ReturnScreen,
    ui_mode: render::UiMode,
    serve: Option<ServeProcess>,
    launch_chat: bool,
    confirm_quit: bool,
}

fn ui_config_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("publicompute").join("tui.json"));
    }
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(|h| PathBuf::from(h).join(".config").join("publicompute").join("tui.json"))
}

fn load_ui_mode() -> render::UiMode {
    let Some(path) = ui_config_path() else { return render::UiMode::Simple };
    let Ok(raw) = std::fs::read_to_string(path) else { return render::UiMode::Simple };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else { return render::UiMode::Simple };
    val["ui_mode"].as_str().map_or(render::UiMode::Simple, render::UiMode::parse)
}

fn save_ui_mode(mode: render::UiMode) {
    let Some(path) = ui_config_path() else { return };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, json!({"ui_mode": mode.as_str()}).to_string());
}

fn active_summary(status: &Status) -> Option<String> {
    if status.in_custom_room() {
        let c = status.contribution.as_ref()?;
        let model = status.custom_download.as_ref()
            .map(|d| if d.repo.is_empty() { d.model_id.as_str() } else { d.repo.as_str() })
            .or_else(|| c.serving.as_deref().filter(|m| !m.is_empty()))
            .or(status.loaded_model.as_deref())
            .unwrap_or("room");
        let state = if c.free_seat {
            "Ready"
        } else if status.paused {
            "Paused"
        } else {
            "Starting"
        };
        return Some(format!("{model} ({state})"));
    }
    if status.is_lucky() {
        return Some(match status.loaded_model.as_deref() {
            Some(m) => format!("I feel lucky — {m}"),
            None => "I feel lucky (waiting for an open room)".into(),
        });
    }
    status.loaded_model.clone()
}

impl Tui {
    fn set_status(&mut self, status: Status) {
        self.status_generation += 1;
        if !self.screen_initialized {
            self.screen_initialized = true;
            if status.is_idle_for_welcome() {
                self.screen = Screen::WelcomeChoice;
            }
        }
        self.status = Some(status);
    }

    fn clear_status(&mut self) {
        self.status = None;
        self.status_generation += 1;
    }

    fn serve_url(&self) -> Option<&'static str> {
        self.serve.as_ref().map(|_| SERVE_URL)
    }

    fn stop_serve(&mut self) {
        self.serve = None;
    }

    fn last_serve_error(stderr: &Arc<Mutex<String>>) -> String {
        let line = stderr.lock().unwrap_or_else(|e| e.into_inner()).trim().to_owned();
        if line.is_empty() { "Web UI failed to start.".into() } else { line }
    }

    fn poll_serve(&mut self) {
        let exited = match &mut self.serve {
            Some(proc) => match proc.child.try_wait() {
                Ok(Some(_)) | Err(_) => Some(Arc::clone(&proc.last_stderr)),
                Ok(None) => None,
            },
            None => None,
        };
        if let Some(stderr) = exited {
            self.serve = None;
            self.notice = format!("! {}", Self::last_serve_error(&stderr));
        }
    }

    fn toggle_serve(&mut self, socket: &Socket) {
        if self.serve.is_some() {
            self.stop_serve();
            self.notice = "Web UI stopped.".into();
            return;
        }
        let exe = match std::env::current_exe() {
            Ok(p) => p,
            Err(e) => {
                self.notice = format!("! Cannot find client binary: {e}");
                return;
            }
        };
        let mut cmd = Command::new(exe);
        if let Some(path) = socket.path() {
            cmd.arg("--socket").arg(path);
        }
        cmd.args(["serve", "--listen", SERVE_LISTEN])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                self.notice = format!("! Failed to start Web UI: {e}");
                return;
            }
        };
        let last_stderr = Arc::new(Mutex::new(String::new()));
        if let Some(err) = child.stderr.take() {
            let store = Arc::clone(&last_stderr);
            thread::spawn(move || {
                let reader = BufReader::new(err);
                for line in reader.lines().map_while(Result::ok) {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        *store.lock().unwrap_or_else(|e| e.into_inner()) = trimmed.to_owned();
                    }
                }
            });
        }
        // Probe briefly for immediate startup errors (port busy, not in room).
        for _ in 0..5 {
            thread::sleep(Duration::from_millis(50));
            match child.try_wait() {
                Ok(Some(_)) | Err(_) => {
                    thread::sleep(Duration::from_millis(20));
                    self.notice = format!("! {}", Self::last_serve_error(&last_stderr));
                    return;
                }
                Ok(None) => {}
            }
        }
        self.serve = Some(ServeProcess { child, last_stderr });
        self.notice = format!("Web UI started at {SERVE_URL}");
    }

    fn toggle_ui_mode(&mut self) {
        self.ui_mode = self.ui_mode.toggle();
        save_ui_mode(self.ui_mode);
        self.notice = format!("View switched to {}.", self.ui_mode.label());
    }

    fn return_to(&mut self, target: ReturnScreen) {
        self.screen = match target {
            ReturnScreen::Home => Screen::WelcomeChoice,
            ReturnScreen::Dashboard => Screen::Dashboard,
            ReturnScreen::Settings => Screen::Settings,
        };
    }

    fn start_lobby_fetch(&mut self, socket: &Socket, tx: &mpsc::Sender<Msg>) {
        self.screen = Screen::LobbyBrowser {
            rooms: Vec::new(),
            selected: 0,
            loading: true,
            error: String::new(),
        };
        let socket = socket.clone();
        let tx = tx.clone();
        thread::spawn(move || {
            let result = chat::Account::open_with_socket(None, Some(&socket))
                .and_then(|acc| custom::fetch_lobby(&acc, None, None).map_err(|e| custom::error_text(&e)));
            let _ = tx.send(Msg::LobbyLoaded(result));
        });
    }

    fn start_preview_fetch(
        &mut self,
        socket: &Socket,
        tx: &mpsc::Sender<Msg>,
        code: Option<String>,
        room_id: Option<String>,
    ) {
        self.screen = Screen::JoinPreview {
            code: code.clone(),
            room_id: room_id.clone(),
            view: render::JoinPreviewView::default(),
            busy: true,
            error: String::new(),
        };
        let socket = socket.clone();
        let tx = tx.clone();
        thread::spawn(move || {
            let result = chat::Account::open_with_socket(None, Some(&socket)).and_then(|acc| {
                let p = custom::preview_join(&acc, code.as_deref(), room_id.as_deref())?;
                let label = if p.model.display_name.is_empty() || p.model.display_name == p.model.id {
                    acc.text(&p.model.id)
                } else {
                    format!("{} ({})", acc.text(&p.model.display_name), acc.text(&p.model.id))
                };
                let memory_mode = if p.limits.allow_ram_offload { "VRAM + RAM offload" } else { "pure VRAM" }.to_owned();
                let room_status = if p.forms_chain_now {
                    format!("{} active, {} queued — forms chain now!", p.active_chains, p.queue_len)
                } else if p.missing_gpus > 0 {
                    format!("{} active, {} queued (missing {} GPU)", p.active_chains, p.queue_len, p.missing_gpus)
                } else {
                    format!("{} active, {} queued", p.active_chains, p.queue_len)
                };
                let slice_text = p.slice_description().unwrap_or_else(|| "assigned after join".into());
                let size_text = match (p.your_slice_bytes, p.full_model_bytes) {
                    (Some(s), Some(f)) => format!("~{:.1} GiB slice / ~{:.1} GiB full", status::gib(s), status::gib(f)),
                    _ => format!("~{:.1} GiB total", status::gib(p.model.total_bytes)),
                };
                let hw_check = match p.your_vram_gib {
                    Some(v) if !p.vram_warning.is_empty() => format!("{v:.0} GiB VRAM (! {})", acc.text(&p.vram_warning)),
                    Some(v) => format!("{v:.0} GiB VRAM (ok)"),
                    None => "VRAM not reported".into(),
                };
                let rtt = match p.rtt_ms {
                    Some(ms) => format!("{ms:.0} ms (limit {} ms)", p.limits.max_rtt_ms),
                    None => "RTT n/a".into(),
                };
                let bw = match p.bandwidth_mbps {
                    Some(mbps) => format!(", {mbps:.0} Mbit/s"),
                    None => String::new(),
                };
                let estimate = match p.effective_estimate() {
                    Some(e) if e.tok_s_one_user > 0.0 => {
                        format!("~{}", status::format_estimate(e.tok_s_one_user, e.tok_s_full))
                    }
                    _ => "n/a".into(),
                };
                Ok(render::JoinPreviewView {
                    room_id: acc.text(p.room_id.as_deref().or(room_id.as_deref()).unwrap_or("-")),
                    model: label,
                    arch: acc.text(&p.model.architecture),
                    license: acc.text(&p.model.license),
                    ctx: format!("{} tokens", p.ctx_per_slot),
                    memory_mode,
                    room_status,
                    forms_chain_now: p.forms_chain_now,
                    slice_text,
                    size_text,
                    hw_check,
                    net_check: format!("{rtt}{bw}"),
                    estimate,
                    responsibility: acc.text(&p.responsibility),
                })
            });
            let _ = tx.send(Msg::PreviewLoaded { code, room_id, result });
        });
    }

    fn start_room_panel_fetch(&mut self, socket: &Socket, tx: &mpsc::Sender<Msg>, back: ReturnScreen) {
        self.screen = Screen::RoomPanel {
            view: render::RoomPanelView::default(),
            loading: true,
            error: String::new(),
            back,
        };
        let socket = socket.clone();
        let tx = tx.clone();
        thread::spawn(move || {
            let result = chat::Account::open_with_socket(None, Some(&socket)).and_then(|acc| {
                let Some(room) = custom::room(&acc).map_err(|e| custom::error_text(&e))? else {
                    return Err("not currently in a custom room".into());
                };
                let limits = format!(
                    "locality={} max_rtt={}ms min_vram={}GiB ram_offload={}",
                    if room.limits.locality.is_empty() { "-" } else { &room.limits.locality },
                    room.limits.max_rtt_ms,
                    room.limits.min_vram_gib,
                    if room.limits.allow_ram_offload { "ON" } else { "OFF" },
                );
                let chains = room.chains.iter().map(|c| {
                    format!("{} [{}]: {} ({}/{} seats)", c.id, c.region, c.state, c.busy_seats, c.seats)
                }).collect();
                let queue = if room.queue.total_members > 0 {
                    format!("{} members ({} cards)", room.queue.total_members, room.queue.total_nodes)
                } else {
                    String::new()
                };
                let members = room.members.iter().map(|m| {
                    format!("{} ({}){}", m.owner_id, m.role, if m.you { " (you)" } else { "" })
                }).collect();
                Ok(render::RoomPanelView {
                    room_id: acc.text(&room.id),
                    model: acc.text(&room.model.id),
                    role: acc.text(&room.role),
                    limits,
                    chains,
                    queue,
                    members,
                    last_code: None,
                    confirm_leave: false,
                })
            });
            let _ = tx.send(Msg::RoomLoaded(result));
        });
    }

    fn start_disk_fetch(&mut self, socket: &Socket, tx: &mpsc::Sender<Msg>, back: ReturnScreen) {
        self.screen = Screen::DiskManager {
            entries: Vec::new(),
            selected: 0,
            loading: true,
            error: String::new(),
            back,
        };
        let socket = socket.clone();
        let tx = tx.clone();
        thread::spawn(move || {
            let result = custom::clean_inventory(&socket);
            let _ = tx.send(Msg::DiskLoaded(result));
        });
    }

    // Two-step Q+Enter quit prevents accidental exits; Ctrl-C still exits immediately.
    fn request_quit(&mut self) -> bool {
        self.confirm_quit = true;
        self.notice = QUIT_CONFIRM.into();
        false
    }

    fn key(&mut self, socket: &Socket, tx: &mpsc::Sender<Msg>, key: KeyEvent, cleanup_model_fp: Option<&str>) -> bool {
        if ctrl_c(key) {
            return true;
        }
        if self.confirm_quit {
            if matches!(key.code, KeyCode::Enter) {
                return true;
            }
            self.confirm_quit = false;
            self.notice.clear();
            return false;
        }
        match self.screen.clone() {
            Screen::WelcomeChoice => self.key_welcome(socket, tx, key),
            Screen::LobbyBrowser { rooms, selected, loading, error } => {
                self.key_lobby(socket, tx, key, rooms, selected, loading, error)
            }
            Screen::JoinCodePrompt { input, error } => self.key_join_code(socket, tx, key, input, error),
            Screen::JoinPreview { code, room_id, view, busy, error } => {
                self.key_join_preview(socket, tx, key, code, room_id, view, busy, error)
            }
            Screen::NewChainWizard { view, busy, error } => {
                self.key_wizard(socket, tx, key, view, busy, error)
            }
            Screen::DownloadPolicyChoice => self.key_download_policy(socket, tx, key),
            Screen::Settings => self.key_settings(socket, tx, key),
            Screen::RoomPanel { view, loading, error, back } => {
                self.key_room_panel(socket, tx, key, view, loading, error, back)
            }
            Screen::DiskManager { entries, selected, loading, error, back } => {
                self.key_disk_manager(socket, tx, key, entries, selected, loading, error, back)
            }
            Screen::Dashboard => self.key_dashboard(socket, tx, key, cleanup_model_fp),
        }
    }

    fn key_welcome(&mut self, socket: &Socket, tx: &mpsc::Sender<Msg>, key: KeyEvent) -> bool {
        self.notice.clear();
        let in_room = self.status.as_ref().is_some_and(Status::in_custom_room);
        match key.code {
            KeyCode::Char('q' | 'Q') => return self.request_quit(),
            KeyCode::Char('1') => self.start_lobby_fetch(socket, tx),
            KeyCode::Char('2') => {
                self.screen = Screen::JoinCodePrompt {
                    input: String::new(),
                    error: String::new(),
                };
            }
            KeyCode::Char('3') => self.screen = default_wizard_screen(),
            KeyCode::Char('4') => self.screen = Screen::DownloadPolicyChoice,
            KeyCode::Char('5') => self.start_disk_fetch(socket, tx, ReturnScreen::Home),
            KeyCode::Char('6') => {
                if open_url_best_effort(render::DONATE_URL) {
                    self.notice = "Opening support page in your browser…".into();
                } else {
                    self.notice = "! Could not open browser automatically.".into();
                }
            }
            KeyCode::Char('v' | 'V') => self.toggle_ui_mode(),
            KeyCode::Char('x' | 'X') if self.status.is_some() => {
                self.settings_back = ReturnScreen::Home;
                self.screen = Screen::Settings;
            }
            KeyCode::Char('c' | 'C') if in_room => {
                self.launch_chat = true;
            }
            KeyCode::Char('w' | 'W') => self.toggle_serve(socket),
            KeyCode::Char('d' | 'D') | KeyCode::Esc if self.status.is_some() => {
                self.screen = Screen::Dashboard;
            }
            _ => {}
        }
        false
    }

    fn key_settings(&mut self, socket: &Socket, tx: &mpsc::Sender<Msg>, key: KeyEvent) -> bool {
        let in_room = self.status.as_ref().is_some_and(Status::in_custom_room);
        self.notice.clear();
        match key.code {
            KeyCode::Char('q' | 'Q') => return self.request_quit(),
            KeyCode::Esc => {
                let target = self.settings_back;
                self.return_to(target);
            }
            KeyCode::Char('v' | 'V') => self.toggle_ui_mode(),
            KeyCode::Char('s' | 'S' | 'f' | 'F') => {
                let policy = if matches!(key.code, KeyCode::Char('f' | 'F')) { "full" } else { "slice" };
                let socket = socket.clone();
                let tx = tx.clone();
                thread::spawn(move || {
                    let result = sock::set_download_policy(&socket, policy)
                        .map(|_| format!("Download policy set to {policy}."));
                    let _ = tx.send(Msg::PreferenceDone(result));
                });
            }
            KeyCode::Char('p' | 'P') => {
                if let Some(s) = &self.status {
                    if let Err(e) = sock::set_pause(socket, !s.paused) {
                        self.notice = format!("! {e}");
                    }
                }
            }
            KeyCode::Char('w' | 'W') => self.toggle_serve(socket),
            KeyCode::Char('r' | 'R') if in_room => {
                self.start_room_panel_fetch(socket, tx, ReturnScreen::Settings);
            }
            KeyCode::Char('d' | 'D') if self.status.is_some() => {
                self.start_disk_fetch(socket, tx, ReturnScreen::Settings);
            }
            _ => {}
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn key_lobby(
        &mut self,
        socket: &Socket,
        tx: &mpsc::Sender<Msg>,
        key: KeyEvent,
        rooms: Vec<custom::LobbyRoom>,
        mut selected: usize,
        loading: bool,
        error: String,
    ) -> bool {
        match key.code {
            KeyCode::Char('q' | 'Q') => return self.request_quit(),
            KeyCode::Esc => self.screen = Screen::WelcomeChoice,
            KeyCode::Char('r' | 'R') => self.start_lobby_fetch(socket, tx),
            KeyCode::Char('n' | 'N') => self.screen = default_wizard_screen(),
            KeyCode::Up if !rooms.is_empty() => {
                selected = selected.saturating_sub(1);
                self.screen = Screen::LobbyBrowser { rooms, selected, loading, error };
            }
            KeyCode::Down if !rooms.is_empty() => {
                selected = (selected + 1).min(rooms.len() - 1);
                self.screen = Screen::LobbyBrowser { rooms, selected, loading, error };
            }
            KeyCode::Enter if !loading => {
                if let Some(room) = rooms.get(selected) {
                    self.start_preview_fetch(socket, tx, None, Some(room.id.clone()));
                }
            }
            _ => {}
        }
        false
    }

    fn key_join_code(
        &mut self,
        socket: &Socket,
        tx: &mpsc::Sender<Msg>,
        key: KeyEvent,
        mut input: String,
        mut error: String,
    ) -> bool {
        match key.code {
            KeyCode::Esc => self.screen = Screen::WelcomeChoice,
            KeyCode::Backspace => {
                input.pop();
                self.screen = Screen::JoinCodePrompt { input, error };
            }
            KeyCode::Enter => {
                let code = input.trim().to_ascii_uppercase();
                if code.is_empty() {
                    error = "! Enter an invite code (PC-XXXXX-XXXX).".into();
                    self.screen = Screen::JoinCodePrompt { input, error };
                } else {
                    self.start_preview_fetch(socket, tx, Some(code), None);
                }
            }
            KeyCode::Char(c) if c.is_ascii_alphanumeric() || c == '-' => {
                if input.len() < 20 {
                    input.push(c.to_ascii_uppercase());
                }
                error.clear();
                self.screen = Screen::JoinCodePrompt { input, error };
            }
            _ => {}
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn key_join_preview(
        &mut self,
        socket: &Socket,
        tx: &mpsc::Sender<Msg>,
        key: KeyEvent,
        code: Option<String>,
        room_id: Option<String>,
        view: render::JoinPreviewView,
        busy: bool,
        error: String,
    ) -> bool {
        match key.code {
            KeyCode::Esc => self.screen = Screen::WelcomeChoice,
            KeyCode::Char('s' | 'S' | 'f' | 'F') if !busy && error.is_empty() => {
                let policy = if matches!(key.code, KeyCode::Char('f' | 'F')) { "full" } else { "slice" };
                self.screen = Screen::JoinPreview {
                    code: code.clone(),
                    room_id: room_id.clone(),
                    view,
                    busy: true,
                    error: String::new(),
                };
                let socket = socket.clone();
                let tx = tx.clone();
                thread::spawn(move || {
                    let result = chat::Account::open_with_socket(None, Some(&socket)).and_then(|acc| {
                        let room = custom::execute_join(
                            &socket,
                            &acc,
                            code.as_deref(),
                            room_id.as_deref(),
                            Some(policy),
                        )?;
                        Ok(format!("Joined room {} ({policy}).", acc.text(&room.id)))
                    });
                    let _ = tx.send(Msg::JoinDone(result));
                });
            }
            _ => {}
        }
        false
    }

    fn key_wizard(
        &mut self,
        socket: &Socket,
        tx: &mpsc::Sender<Msg>,
        key: KeyEvent,
        mut view: render::WizardView,
        busy: bool,
        mut error: String,
    ) -> bool {
        if busy {
            return false;
        }
        match key.code {
            KeyCode::Esc => {
                if view.step == 0 {
                    self.screen = Screen::WelcomeChoice;
                } else {
                    view.step -= 1;
                    view.input_buffer.clear();
                    error.clear();
                    self.screen = Screen::NewChainWizard { view, busy: false, error };
                }
            }
            KeyCode::Enter => {
                error.clear();
                match view.step {
                    0 => {
                        let url = view.input_buffer.trim().to_owned();
                        if url.is_empty() {
                            error = "! Enter a Hugging Face GGUF URL.".into();
                            self.screen = Screen::NewChainWizard { view, busy: false, error };
                            return false;
                        }
                        view.custom_url = url;
                        view.input_buffer.clear();
                        view.step = 1;
                    }
                    2 => {
                        if !view.input_buffer.trim().is_empty() {
                            view.locality = view.input_buffer.trim().to_ascii_uppercase();
                            view.input_buffer.clear();
                        }
                        view.step = 3;
                    }
                    5 => {
                        let ctx = match view.ctx.as_str() {
                            "32k" => 32768,
                            "100k" => 102400,
                            _ => 65536,
                        };
                        let mut body = json!({"url": view.custom_url, "ctx_per_slot": ctx});
                        if !view.locality.is_empty() {
                            body["locality"] = json!(view.locality);
                        }
                        body["max_rtt_ms"] = json!(view.max_rtt);
                        if view.min_vram > 0 {
                            body["min_vram_gib"] = json!(view.min_vram);
                        }
                        body["allow_ram_offload"] = json!(view.ram_offload);
                        body["listed"] = json!(view.listed);
                        if view.listed && !view.lobby_note.trim().is_empty() {
                            body["lobby_note"] = json!(view.lobby_note.trim());
                        }
                        let policy = view.download_policy.clone();
                        self.screen = Screen::NewChainWizard { view, busy: true, error: String::new() };
                        let socket = socket.clone();
                        let tx = tx.clone();
                        thread::spawn(move || {
                            let result = chat::Account::open_with_socket(None, Some(&socket)).and_then(|acc| {
                                let room = custom::create_room_api(&socket, &acc, body, Some(&policy))?;
                                Ok((format!("Created room {}", acc.text(&room.id)), room.code))
                            });
                            let _ = tx.send(Msg::CreateDone(result));
                        });
                        return false;
                    }
                    _ => view.step += 1,
                }
                self.screen = Screen::NewChainWizard { view, busy: false, error };
            }
            KeyCode::Backspace => {
                if view.step == 0 || view.step == 2 {
                    view.input_buffer.pop();
                } else if view.step == 3 && view.listed {
                    view.lobby_note.pop();
                }
                self.screen = Screen::NewChainWizard { view, busy: false, error };
            }
            KeyCode::Char(c) => {
                match view.step {
                    0 => {
                        if !matches!(c, '\n' | '\r') {
                            view.input_buffer.push(c);
                        }
                    }
                    1 => match c {
                        '1' => view.ctx = "32k".into(),
                        '2' => view.ctx = "64k".into(),
                        '3' => view.ctx = "100k".into(),
                        _ => {}
                    },
                    2 => match c {
                        'o' | 'O' => view.ram_offload = !view.ram_offload,
                        '+' | '=' => view.max_rtt = (view.max_rtt + 5).min(150),
                        '-' => view.max_rtt = view.max_rtt.saturating_sub(5).max(15),
                        ch if ch.is_ascii_alphanumeric() || ch == '-' => {
                            if view.input_buffer.len() < 16 {
                                view.input_buffer.push(ch.to_ascii_uppercase());
                            }
                        }
                        _ => {}
                    },
                    3 => {
                        if !view.listed && matches!(c, 'l' | 'L') {
                            view.listed = true;
                        } else if view.listed && view.lobby_note.is_empty() && matches!(c, 'p' | 'P') {
                            // Only treat 'P' as "private" before text is typed so lobby notes can contain 'p'.
                            view.listed = false;
                        } else if view.listed && view.lobby_note.chars().count() < 80 {
                            view.lobby_note.push(c);
                        }
                    }
                    4 => match c {
                        's' | 'S' => view.download_policy = "slice".into(),
                        'f' | 'F' => view.download_policy = "full".into(),
                        _ => {}
                    },
                    _ => {}
                }
                self.screen = Screen::NewChainWizard { view, busy: false, error };
            }
            _ => {}
        }
        false
    }

    fn key_download_policy(
        &mut self,
        socket: &Socket,
        tx: &mpsc::Sender<Msg>,
        key: KeyEvent,
    ) -> bool {
        match key.code {
            KeyCode::Esc => self.screen = Screen::WelcomeChoice,
            KeyCode::Char('s' | 'S' | 'f' | 'F') => {
                let policy = if matches!(key.code, KeyCode::Char('f' | 'F')) { "full" } else { "slice" };
                self.notice = format!("Applying I feel lucky ({policy})…");
                self.screen = Screen::Dashboard;
                let socket = socket.clone();
                let tx = tx.clone();
                thread::spawn(move || {
                    let result = sock::set_lucky(&socket, Some(policy))
                        .map(|_| format!("I feel lucky enabled ({policy})."));
                    let _ = tx.send(Msg::PreferenceDone(result));
                });
            }
            _ => {}
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn key_room_panel(
        &mut self,
        socket: &Socket,
        tx: &mpsc::Sender<Msg>,
        key: KeyEvent,
        mut view: render::RoomPanelView,
        loading: bool,
        error: String,
        back: ReturnScreen,
    ) -> bool {
        match key.code {
            KeyCode::Esc => {
                if view.confirm_leave {
                    view.confirm_leave = false;
                    self.screen = Screen::RoomPanel { view, loading, error, back };
                } else {
                    self.return_to(back);
                }
            }
            KeyCode::Char('r' | 'R') => self.start_room_panel_fetch(socket, tx, back),
            KeyCode::Char('t' | 'T') if !loading => {
                let socket = socket.clone();
                let tx = tx.clone();
                thread::spawn(move || {
                    let result = chat::Account::open_with_socket(None, Some(&socket))
                        .and_then(|acc| custom::rotate_code_api(&acc));
                    let _ = tx.send(Msg::CodeRotated(result));
                });
            }
            KeyCode::Char('l' | 'L') if !loading => {
                view.confirm_leave = true;
                self.screen = Screen::RoomPanel { view, loading, error, back };
            }
            KeyCode::Char('n' | 'N') if view.confirm_leave => {
                view.confirm_leave = false;
                self.screen = Screen::RoomPanel { view, loading, error, back };
            }
            KeyCode::Char('y' | 'Y') if view.confirm_leave => {
                let socket = socket.clone();
                let tx = tx.clone();
                thread::spawn(move || {
                    let result = chat::Account::open_with_socket(None, Some(&socket)).and_then(|acc| {
                        let Some(room) = custom::room(&acc).map_err(|e| custom::error_text(&e))? else {
                            return Ok("Already outside a custom room.".into());
                        };
                        let delete = room.role == "creator";
                        custom::leave_room_api(&acc, &room, delete)?;
                        Ok(if delete { "Deleted room.".into() } else { "Left room.".into() })
                    });
                    let _ = tx.send(Msg::RoomLeft(result));
                });
            }
            _ => {}
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn key_disk_manager(
        &mut self,
        socket: &Socket,
        tx: &mpsc::Sender<Msg>,
        key: KeyEvent,
        entries: Vec<status::CacheEntry>,
        mut selected: usize,
        loading: bool,
        error: String,
        back: ReturnScreen,
    ) -> bool {
        match key.code {
            KeyCode::Char('q' | 'Q') => return self.request_quit(),
            KeyCode::Esc => self.return_to(back),
            KeyCode::Up if !entries.is_empty() => {
                selected = selected.saturating_sub(1);
                self.screen = Screen::DiskManager { entries, selected, loading, error, back };
            }
            KeyCode::Down if !entries.is_empty() => {
                selected = (selected + 1).min(entries.len() - 1);
                self.screen = Screen::DiskManager { entries, selected, loading, error, back };
            }
            KeyCode::Char('c' | 'C') if !loading => {
                if let Some(entry) = entries.get(selected) {
                    if entry.complete {
                        self.screen = Screen::DiskManager {
                            entries, selected, loading, error: "Already complete.".into(), back,
                        };
                    } else {
                        let fp = entry.model_fp.clone();
                        let socket = socket.clone();
                        let tx = tx.clone();
                        thread::spawn(move || {
                            let result = custom::clean_action(&socket, "complete", &fp);
                            let _ = tx.send(Msg::DiskActionDone(result));
                        });
                    }
                }
            }
            KeyCode::Char('x' | 'X' | 'k' | 'K') if !loading => {
                if let Some(entry) = entries.get(selected) {
                    let fp = entry.model_fp.clone();
                    let action = if matches!(key.code, KeyCode::Char('x' | 'X')) { "delete" } else { "keep" };
                    let socket = socket.clone();
                    let tx = tx.clone();
                    thread::spawn(move || {
                        let result = custom::clean_action(&socket, action, &fp);
                        let _ = tx.send(Msg::DiskActionDone(result));
                    });
                }
            }
            _ => {}
        }
        false
    }

    fn key_dashboard(&mut self, socket: &Socket, tx: &mpsc::Sender<Msg>, key: KeyEvent, cleanup_model_fp: Option<&str>) -> bool {
        if ctrl_c(key) {
            return true;
        }
        let cleanup = match key.code {
            KeyCode::Char('y' | 'Y') => Some(Cleanup::Delete),
            KeyCode::Char('k' | 'K') => Some(Cleanup::Keep),
            _ => None,
        };
        if let Some(cleanup) = cleanup {
            if let Some(fp) = cleanup_model_fp.filter(|_| {
                self.cleaning.is_none()
                    && key.modifiers.difference(KeyModifiers::SHIFT).is_empty()
            }) {
                self.start_cleanup(socket, tx, cleanup, fp);
            }
            return false;
        }

        let in_room = self.status.as_ref().is_some_and(Status::in_custom_room);
        self.notice.clear();
        match key.code {
            _ if quit_key(key) => return self.request_quit(),
            KeyCode::Char('h' | 'H' | 'm' | 'M') => {
                self.screen = Screen::WelcomeChoice;
            }
            KeyCode::Char('x' | 'X') if self.status.is_some() => {
                self.settings_back = ReturnScreen::Dashboard;
                self.screen = Screen::Settings;
            }
            KeyCode::Char('r' | 'R') if in_room => {
                self.start_room_panel_fetch(socket, tx, ReturnScreen::Dashboard);
            }
            KeyCode::Char('d' | 'D') if self.status.is_some() => {
                self.start_disk_fetch(socket, tx, ReturnScreen::Dashboard);
            }
            KeyCode::Char('p' | 'P') => {
                if let Some(s) = &self.status {
                    if let Err(e) = sock::set_pause(socket, !s.paused) {
                        self.notice = format!("! {e}");
                    }
                }
            }
            KeyCode::Char('w' | 'W' | 's' | 'S') => {
                self.toggle_serve(socket);
            }
            KeyCode::Char('c' | 'C') => {
                self.launch_chat = true;
            }
            _ => {}
        }
        false
    }

    fn start_cleanup(&mut self, socket: &Socket, tx: &mpsc::Sender<Msg>, cleanup: Cleanup, model_fp: &str) {
        let (action, timeout, notice) = match cleanup {
            Cleanup::Delete => ("delete", Duration::from_secs(60), "Deleting custom files…"),
            Cleanup::Keep => ("keep", sock::REQUEST_TIMEOUT, "Keeping custom files…"),
        };
        self.cleaning = Some(model_fp.to_owned());
        self.notice = notice.into();
        let request = json!({"op": "custom_clean", "action": action, "model_fp": model_fp});
        let socket = socket.clone();
        let tx = tx.clone();
        thread::spawn(move || {
            let result = sock::request_within(&socket, &request, timeout);
            let _ = tx.send(Msg::Cleaned(cleanup, result));
        });
    }

    fn cleaned(&mut self, socket: &Socket, tx: &mpsc::Sender<Msg>, cleanup: Cleanup, result: Result<Value, RequestError>) {
        let model_fp = self.cleaning.take();
        self.notice = match result {
            Ok(reply) => {
                // Retire the answered prompt while the fresh status is on its way.
                if let (Some(status), Some(fp)) = (&mut self.status, model_fp) {
                    status.pending_custom_cleanup.retain(|entry| entry.model_fp != fp);
                }
                match cleanup {
                    Cleanup::Delete => {
                        let freed = status::gib(reply["freed_bytes"].as_u64().unwrap_or_default());
                        format!("Deleted custom files. Freed {freed:.1} GiB.")
                    }
                    Cleanup::Keep => "Kept custom files.".into(),
                }
            }
            Err(RequestError::Timeout) if matches!(cleanup, Cleanup::Delete) => {
                "! Deletion outcome is uncertain: the agent request timed out after 60 s. Run publicompute custom clean list to check.".into()
            }
            Err(error) => format!("! {error}"),
        };
        let socket = socket.clone();
        let tx = tx.clone();
        self.status_generation += 1;
        let generation = self.status_generation;
        thread::spawn(move || {
            if let Ok(status) = sock::get_status(&socket) {
                let _ = tx.send(Msg::Refreshed(generation, status));
            }
        });
    }
}

/// Restore the terminal on return and during panic unwinding. In raw mode
/// Ctrl-C arrives as a key event and follows the normal exit path.
struct TermGuard;

impl TermGuard {
    fn enter() -> std::io::Result<Self> {
        terminal::enable_raw_mode()?;
        let g = TermGuard;
        execute!(std::io::stdout(), EnterAlternateScreen, cursor::Hide)?;
        Ok(g)
    }
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        let _ = execute!(std::io::stdout(), cursor::Show, LeaveAlternateScreen);
        let _ = terminal::disable_raw_mode();
    }
}

fn open_url_best_effort(url: &str) -> bool {
    #[cfg(test)]
    {
        let _ = url;
        true
    }
    #[cfg(not(test))]
    {
        let spawn = |program: &str, args: &[&str]| {
            Command::new(program)
                .args(args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .is_ok()
        };
        #[cfg(target_os = "macos")]
        {
            return spawn("open", &[url]);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let is_wsl = std::fs::read_to_string("/proc/version")
                .is_ok_and(|v| v.to_ascii_lowercase().contains("microsoft"));
            if is_wsl {
                if spawn("cmd.exe", &["/c", "start", "", url]) {
                    return true;
                }
                let ps_cmd = format!("Start-Process '{}'", url.replace('\'', "''"));
                if spawn("powershell.exe", &["-NoProfile", "-Command", &ps_cmd]) {
                    return true;
                }
            }
            spawn("xdg-open", &[url])
        }
    }
}

fn now_unix() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

fn draw(lines: &[String], height: u16) -> std::io::Result<()> {
    let mut out = std::io::stdout().lock();
    // Clear before writing so a row that fills the screen keeps its last cell.
    write!(out, "\x1b[H")?;
    for (i, line) in lines.iter().take(height.into()).enumerate() {
        if i > 0 {
            write!(out, "\r\n")?;
        }
        write!(out, "\x1b[2K{line}")?;
    }
    if lines.len() < usize::from(height) {
        write!(out, "\r\n\x1b[J")?;
    }
    out.flush()
}

fn ctrl_c(key: KeyEvent) -> bool {
    key.modifiers.contains(KeyModifiers::CONTROL) && matches!(key.code, KeyCode::Char('c' | 'C'))
}

fn quit_key(key: KeyEvent) -> bool {
    matches!(key.code, KeyCode::Char('q' | 'Q'))
}

fn intro(color: bool) -> std::io::Result<bool> {
    let start = Instant::now();
    let mut size = (0, 0);
    while let Some(left) = render::INTRO.checked_sub(start.elapsed()) {
        let (width, height) = terminal::size().unwrap_or((80, 24));
        if (width, height) != size {
            // After a resize the terminal reflows the old frame: start from a blank screen.
            write!(std::io::stdout(), "\x1b[2J")?;
            size = (width, height);
        }
        let logo_width = if height < 6 { width.min(39) } else { width };
        draw(&render::render_intro(logo_width, height, color, start.elapsed()), height)?;
        if event::poll(left.min(Duration::from_millis(45)))? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    return Ok(ctrl_c(key) || quit_key(key) || key.code == KeyCode::Esc);
                }
            }
        }
    }
    Ok(false)
}

fn follow_updates(socket: &Socket, silence: Duration, mut emit: impl FnMut(Msg) -> bool) -> bool {
    match sock::follow(socket, silence, |status| emit(Msg::Status(status))) {
        Ok(()) => false,
        // A quiet subscription can still belong to an agent that answers commands.
        Err(why) => match sock::get_status(socket) {
            Ok(status) => emit(Msg::Status(status)),
            Err(_) => emit(Msg::Down(why)),
        },
    }
}

// Handshake that parks the key-reader thread while interactive chat owns stdin.
#[derive(Default)]
struct ReaderGate {
    pause_requested: bool,
    paused: bool,
    stop: bool,
}

// Wakes any thread waiting on ReaderGate when the reader or main loop exits/panics.
struct StopGateGuard(Arc<(Mutex<ReaderGate>, Condvar)>);

impl Drop for StopGateGuard {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.0;
        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
        g.stop = true;
        cvar.notify_all();
    }
}

fn interactive(socket: &Socket) -> std::io::Result<()> {
    let color = render::supports_color(true);
    let _guard = TermGuard::enter()?;

    let (tx, rx) = mpsc::channel::<Msg>();

    // Keep retrying the subscription so the display recovers when the agent comes back.
    let t = tx.clone();
    let sock_path = socket.clone();
    thread::spawn(move || loop {
        if !follow_updates(&sock_path, sock::FOLLOW_TIMEOUT, |msg| t.send(msg).is_ok()) {
            return;
        }
        thread::sleep(Duration::from_secs(2));
    });
    if render::motion_enabled(true) && intro(color)? {
        return Ok(());
    }

    // Pause gate keeps the key reader off stdin while interactive chat owns it.
    let gate = Arc::new((Mutex::new(ReaderGate::default()), Condvar::new()));
    let _gate_guard = StopGateGuard(Arc::clone(&gate));
    let reader_gate = Arc::clone(&gate);
    let t = tx.clone();
    thread::spawn(move || {
        let _reader_exit = StopGateGuard(Arc::clone(&reader_gate));
        loop {
            {
                let (lock, cvar) = &*reader_gate;
                let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                while g.pause_requested && !g.stop {
                    g.paused = true;
                    cvar.notify_all();
                    g = cvar.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                g.paused = false;
                if g.stop {
                    return;
                }
            }
            match event::poll(Duration::from_millis(50)) {
                Ok(true) => {
                    // Re-check before reading so no keystroke is stolen once chat starts.
                    let (lock, _) = &*reader_gate;
                    if lock.lock().unwrap_or_else(|e| e.into_inner()).pause_requested {
                        continue;
                    }
                    let msg = match event::read() {
                        Ok(Event::Key(k)) if k.kind == KeyEventKind::Press => Msg::Key(k),
                        Ok(Event::Resize(..)) => Msg::Resize,
                        Ok(_) => continue,
                        Err(_) => return,
                    };
                    if t.send(msg).is_err() {
                        return;
                    }
                }
                Ok(false) => {}
                Err(_) => return,
            }
        }
    });

    let mut tui = Tui { ui_mode: load_ui_mode(), ..Tui::default() };
    let mut down = String::new();
    let mut pending_msgs: VecDeque<Msg> = VecDeque::new();

    loop {
        tui.poll_serve();
        let serve_url = tui.serve_url();
        let (w, h) = terminal::size().unwrap_or((80, 24));
        let cleanup_model_fp = if let Some(status) = &tui.status {
            match &tui.screen {
                Screen::WelcomeChoice => {
                    let warnings = status.readiness_warnings();
                    let summary = active_summary(status);
                    let view = render::WelcomeView {
                        hw: render::HardwareSummary::from_status(status),
                        warnings: &warnings,
                        active_summary: summary.as_deref(),
                        in_room: status.in_custom_room(),
                        ui_mode: tui.ui_mode,
                        serve_url,
                    };
                    let frame = render::render_welcome(&view, w, h, &tui.notice, color);
                    draw(&frame, h)?;
                    None
                }
                Screen::Settings => {
                    let view = render::SettingsView {
                        ui_mode: tui.ui_mode,
                        download_policy: &status.download_policy,
                        paused: status.paused,
                        serve_url,
                        in_room: status.in_custom_room(),
                        status,
                    };
                    let frame = render::render_settings(&view, w, h, &tui.notice, color);
                    draw(&frame, h)?;
                    None
                }
                Screen::LobbyBrowser { rooms, selected, loading, error } => {
                    let items: Vec<render::LobbyItem> = rooms.iter().map(|r| render::LobbyItem {
                        id: r.id.clone(),
                        model: custom::model_name(&r.model),
                        region: r.region_label(),
                        status: r.status_label(),
                        missing: r.missing_label(),
                        vram_ram: r.vram_ram_label(),
                        est_tok_s: r.estimate_label(),
                        note: r.lobby_note.clone(),
                        official: r.official,
                    }).collect();
                    let notice = if tui.confirm_quit { &tui.notice } else { error.as_str() };
                    let frame = render::render_lobby(&items, *selected, *loading, notice, w, h, color);
                    draw(&frame, h)?;
                    None
                }
                Screen::JoinCodePrompt { input, error } => {
                    let frame = render::render_join_code(input, error, w, h, color);
                    draw(&frame, h)?;
                    None
                }
                Screen::JoinPreview { view, busy, error, .. } => {
                    let frame = render::render_join_preview(view, w, h, *busy, error, color);
                    draw(&frame, h)?;
                    None
                }
                Screen::NewChainWizard { view, error, .. } => {
                    let frame = render::render_new_chain_wizard(view, w, h, error, color);
                    draw(&frame, h)?;
                    None
                }
                Screen::DownloadPolicyChoice => {
                    let frame = render::render_download_policy("I feel lucky", w, h, &tui.notice, color);
                    draw(&frame, h)?;
                    None
                }
                Screen::RoomPanel { view, error, .. } => {
                    let frame = render::render_room_panel(view, w, h, error, color);
                    draw(&frame, h)?;
                    None
                }
                Screen::DiskManager { entries, selected, error, .. } => {
                    let view = render::DiskView {
                        policy: status.download_policy.clone(),
                        entries: entries.iter().map(|e| {
                            let badge = if e.complete {
                                "[FULL]".into()
                            } else {
                                format!("[SLICE layers {}]", custom::format_layer_range(e.layer_start, e.layer_end, "-"))
                            };
                            let name = if e.repo.is_empty() { &e.model_id } else { &e.repo };
                            let state = if e.active {
                                "active"
                            } else if e.recorded && e.status == "kept" {
                                "kept"
                            } else {
                                "pending"
                            };
                            format!("{badge} {name}  {:.1} GiB  {state}", status::gib(e.bytes))
                        }).collect(),
                        selected: *selected,
                    };
                    let notice = if tui.confirm_quit { &tui.notice } else { error.as_str() };
                    let frame = render::render_disk_manager(&view, w, h, notice, color);
                    draw(&frame, h)?;
                    None
                }
                Screen::Dashboard => {
                    let frame = render::render_dashboard_mode(
                        status, tui.ui_mode, serve_url, w, h, now_unix(), &tui.notice, color,
                    );
                    draw(&frame.rows, h)?;
                    frame.cleanup_model_fp
                }
            }
        } else {
            let frame = if tui.confirm_quit {
                render::render_down(w, &tui.notice, color)
            } else if down.is_empty() {
                render::render_logo(if h < 6 { w.min(39) } else { w }, color)
            } else {
                render::render_down(w, &down, color)
            };
            draw(&frame, h)?;
            None
        };

        let next_msg = if let Some(msg) = pending_msgs.pop_front() {
            msg
        } else {
            match rx.recv_timeout(Duration::from_millis(500)) {
                Ok(msg) => msg,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            }
        };

        match next_msg {
            Msg::Status(s) => tui.set_status(s),
            Msg::Down(why) => {
                tui.clear_status();
                down = why;
            }
            // A one-shot reply may arrive after a newer subscription snapshot.
            Msg::Refreshed(generation, s) if generation == tui.status_generation => tui.set_status(s),
            Msg::Refreshed(..) => {}
            Msg::Resize => write!(std::io::stdout(), "\x1b[2J")?,
            Msg::Cleaned(cleanup, result) => tui.cleaned(socket, &tx, cleanup, result),
            // Drop stale background replies when the user has already left the target screen.
            Msg::LobbyLoaded(result) => {
                if matches!(tui.screen, Screen::LobbyBrowser { .. }) {
                    match result {
                        Ok(rooms) => tui.screen = Screen::LobbyBrowser { rooms, selected: 0, loading: false, error: String::new() },
                        Err(e) => tui.screen = Screen::LobbyBrowser { rooms: Vec::new(), selected: 0, loading: false, error: format!("! {e}") },
                    }
                }
            }
            Msg::PreviewLoaded { code, room_id, result } => {
                if matches!(tui.screen, Screen::JoinPreview { .. }) {
                    match result {
                        Ok(view) => {
                            tui.screen = Screen::JoinPreview { code, room_id, view, busy: false, error: String::new() };
                        }
                        Err(e) => {
                            tui.screen = Screen::JoinPreview {
                                code, room_id, view: render::JoinPreviewView::default(),
                                busy: false, error: format!("! {e}"),
                            };
                        }
                    }
                }
            }
            Msg::JoinDone(result) => {
                match result {
                    Ok(msg) => {
                        tui.notice = msg;
                        tui.screen = Screen::Dashboard;
                    }
                    Err(e) => {
                        if let Screen::JoinPreview { busy, error, .. } = &mut tui.screen {
                            *busy = false;
                            *error = format!("! {e}");
                        }
                    }
                }
            }
            Msg::CreateDone(result) => {
                match result {
                    Ok((msg, code)) => {
                        tui.notice = match code {
                            Some(c) => format!("{msg} — invite code: {c}"),
                            None => msg,
                        };
                        tui.screen = Screen::Dashboard;
                    }
                    Err(e) => {
                        if let Screen::NewChainWizard { busy, error, .. } = &mut tui.screen {
                            *busy = false;
                            *error = format!("! {e}");
                        }
                    }
                }
            }
            Msg::PreferenceDone(result) => {
                tui.notice = match result {
                    Ok(msg) => msg,
                    Err(e) => format!("! {e}"),
                };
            }
            Msg::RoomLoaded(result) => {
                if let Screen::RoomPanel { back, .. } = tui.screen.clone() {
                    match result {
                        Ok(view) => {
                            tui.screen = Screen::RoomPanel { view, loading: false, error: String::new(), back };
                        }
                        Err(e) => {
                            tui.screen = Screen::RoomPanel {
                                view: render::RoomPanelView::default(), loading: false, error: format!("! {e}"), back,
                            };
                        }
                    }
                }
            }
            Msg::CodeRotated(result) => {
                if let Screen::RoomPanel { view, error, .. } = &mut tui.screen {
                    match result {
                        Ok(code) => {
                            view.last_code = Some(code);
                            error.clear();
                        }
                        Err(e) => *error = format!("! {e}"),
                    }
                }
            }
            Msg::RoomLeft(result) => {
                match result {
                    Ok(msg) => {
                        tui.notice = msg;
                        tui.screen = Screen::Dashboard;
                    }
                    Err(e) => {
                        if let Screen::RoomPanel { error, view, .. } = &mut tui.screen {
                            view.confirm_leave = false;
                            *error = format!("! {e}");
                        }
                    }
                }
            }
            Msg::DiskLoaded(result) => {
                if let Screen::DiskManager { back, .. } = tui.screen.clone() {
                    match result {
                        Ok(entries) => {
                            tui.screen = Screen::DiskManager { entries, selected: 0, loading: false, error: String::new(), back };
                        }
                        Err(e) => {
                            tui.screen = Screen::DiskManager {
                                entries: Vec::new(), selected: 0, loading: false, error: format!("! {e}"), back,
                            };
                        }
                    }
                }
            }
            Msg::DiskActionDone(result) => {
                if let Screen::DiskManager { error, .. } = &mut tui.screen {
                    match result {
                        Ok(msg) => {
                            *error = msg;
                            let socket = socket.clone();
                            let tx = tx.clone();
                            thread::spawn(move || {
                                let _ = tx.send(Msg::DiskLoaded(custom::clean_inventory(&socket)));
                            });
                        }
                        Err(e) => *error = format!("! {e}"),
                    }
                }
            }
            Msg::Key(k) => {
                // A resize can hide the prompt before its event reaches the loop.
                let fp = cleanup_model_fp.filter(|_| terminal::size().unwrap_or((80, 24)) == (w, h)).map(str::to_owned);
                if tui.key(socket, &tx, k, fp.as_deref()) {
                    return Ok(());
                }
                if tui.launch_chat {
                    tui.launch_chat = false;
                    // Park the key-reader thread before handing stdin to interactive chat.
                    {
                        let (lock, cvar) = &*gate;
                        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                        g.pause_requested = true;
                        while !g.paused && !g.stop {
                            g = cvar.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    // Discard any stale keystrokes queued before the reader parked.
                    while let Ok(msg) = rx.try_recv() {
                        if !matches!(msg, Msg::Key(_)) {
                            pending_msgs.push_back(msg);
                        }
                    }
                    // Interactive chat manages its own line editing on the primary screen.
                    let _ = execute!(std::io::stdout(), cursor::Show, LeaveAlternateScreen);
                    let _ = terminal::disable_raw_mode();
                    if let Err(e) = chat::run(socket, &[]) {
                        tui.notice = format!("! {e}");
                    }
                    let _ = terminal::enable_raw_mode();
                    let _ = execute!(std::io::stdout(), EnterAlternateScreen, cursor::Hide);
                    let _ = write!(std::io::stdout(), "\x1b[2J");
                    {
                        let (lock, cvar) = &*gate;
                        let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                        g.pause_requested = false;
                        g.paused = false;
                        cvar.notify_all();
                    }
                }
            }
        }
    }
}

fn write_stdout_line_to(out: &mut impl Write, line: &str) -> Result<(), String> {
    match writeln!(out, "{line}").and_then(|()| out.flush()) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(err) => Err(format!("stdout: {err}")),
    }
}

pub(crate) fn write_stdout_line(line: &str) -> Result<(), String> {
    write_stdout_line_to(&mut std::io::stdout().lock(), line)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod stdout_tests {
    use super::*;

    struct FailWriter(std::io::ErrorKind);

    impl Write for FailWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::from(self.0))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::from(self.0))
        }
    }

    #[test]
    fn ignores_broken_pipe_and_reports_other_stdout_errors() {
        assert!(write_stdout_line_to(&mut FailWriter(std::io::ErrorKind::BrokenPipe), "json").is_ok());
        assert!(write_stdout_line_to(&mut FailWriter(std::io::ErrorKind::PermissionDenied), "json").is_err());
    }
}
