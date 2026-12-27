//! An interactive terminal opens a live view when invoked without arguments.
//! Agent commands return a status line and chat streams the answer directly.

mod chat;
mod custom;
mod render;
mod room_chat;
mod serve;
mod sock;
mod status;
mod update;

use std::{
    io::{IsTerminal, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::mpsc,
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

const CHAT_URL: &str = "https://publicompute.com/chat";
const USE_IN_ROOM: &str = "In a custom room. Run publicompute use <model>.";
const FREE_IN_ROOM: &str = "In a custom room. Run publicompute free.";
const USAGE: &str = "usage: publicompute [--data-dir DIR | --socket FILE] [--version | version | status [--json] | use <model> [--quant Q] [--weights-sha256 SHA] [--force] [--api URL] [--yes] | free [--api URL] [--yes] | custom [--help] | pause | start | update [--yes] | uninstall [--keep-models | --remove-models] | login [--api URL] | logout [--api URL] | chat [-v] [--model ID] [--api URL] [\"question\"] | serve [--help]]";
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
        Some("login") => chat::login(&rest[1..]),
        Some("logout") => chat::logout(&rest[1..]),
        Some("chat") => chat::run(&socket, &rest[1..]),
        Some("serve") => serve::run(&socket, &rest[1..]),
        Some("update") => return update::run(&socket, &rest[1..]),
        _ => command(&socket, &rest).map(|out| {
            if !out.is_empty() {
                println!("{out}");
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
        ["free", ..] => custom::preference(socket, false, &args[1..]),
        ["use", ..] => custom::preference(socket, true, &args[1..]),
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

fn free_card(socket: &Socket) -> Result<String, String> {
    sock::set_preference(socket, None, None, None, false)?;
    Ok("Free card: set".into())
}

fn use_reply_text(reply: &serde_json::Value, model: &str) -> String {
    // Older agents acknowledge successful preferences without a message.
    reply["text"].as_str().map_or_else(|| format!("using {model}"), str::to_owned)
}

fn clear_finished_switch(status: &Status, pending: &mut Option<sock::LocalModel>, notice: &mut String) {
    if let Some(selected) = pending {
        // The switch is done once the weights are verified: in a chain the
        // stage loads only when the scheduler assigns one.
        let ready = |model: &Option<String>, q: &Option<String>| {
            model.as_ref() == Some(&selected.id) && q.as_ref().is_none_or(|got| got == &selected.quant)
        };
        if status.download.is_none()
            && selected.weights_sha256.as_ref().is_none_or(|sha| status.weights_sha256.as_ref() == Some(sha))
            && (ready(&status.loaded_model, &status.loaded_quant) || ready(&status.weights_model, &status.weights_quant))
        {
            *pending = None;
            notice.clear();
        }
    }
}

enum Msg {
    Status(Status),
    Refreshed(u64, Status),
    Down(String),
    Key(KeyEvent),
    Resize,
    Cleaned(Cleanup, Result<Value, RequestError>),
}

#[derive(Clone, Copy)]
enum Cleanup {
    Delete,
    Keep,
}

#[derive(Default)]
struct Tui {
    status: Option<Status>,
    status_generation: u64,
    notice: String,
    pending_switch: Option<sock::LocalModel>,
    picking: Vec<sock::LocalModel>,
    cleaning: Option<String>,
}

impl Tui {
    fn set_status(&mut self, status: Status) {
        self.status_generation += 1;
        clear_finished_switch(&status, &mut self.pending_switch, &mut self.notice);
        self.status = Some(status);
    }

    fn clear_status(&mut self) {
        self.status = None;
        self.status_generation += 1;
        self.picking.clear();
        self.pending_switch = None;
    }

    fn picker_notice(&self) -> String {
        let list: Vec<String> = self.picking.iter().enumerate().map(|(i, model)| {
            let key = if i == 0 { "1/Enter".into() } else { (i + 1).to_string() };
            let mut label = format!("[{key}] {} {}", model.id, model.quant);
            if self.picking.iter().filter(|other| other.id == model.id && other.quant == model.quant).nth(1).is_some() {
                if let Some(sha) = model.weights_sha256.as_deref().and_then(|h| h.get(..8)) {
                    label.push_str(&format!(" ({sha})"));
                }
            }
            label
        }).collect();
        format!("Use which model?  {}  (any other key cancels)", list.join("  "))
    }

    fn key(&mut self, socket: &Socket, tx: &mpsc::Sender<Msg>, key: KeyEvent, cleanup_model_fp: Option<&str>) -> bool {
        if key.modifiers.contains(KeyModifiers::CONTROL) && quit_key(key) {
            return true;
        }
        let cleanup = match key.code {
            KeyCode::Char('y' | 'Y') => Some(Cleanup::Delete),
            KeyCode::Char('k' | 'K') => Some(Cleanup::Keep),
            _ => None,
        };
        if let Some(cleanup) = cleanup {
            if let Some(fp) = cleanup_model_fp.filter(|_| {
                self.picking.is_empty() && self.cleaning.is_none()
                    && key.modifiers.difference(KeyModifiers::SHIFT).is_empty()
            }) {
                self.start_cleanup(socket, tx, cleanup, fp);
            }
            return false;
        }

        let in_room = self.status.as_ref().is_some_and(Status::in_custom_room);
        let room_notice = match key.code {
            KeyCode::Char('u' | 'U') if in_room => Some(USE_IN_ROOM),
            KeyCode::Char('f' | 'F') if in_room => Some(FREE_IN_ROOM),
            _ => None,
        };
        if let Some(notice) = room_notice {
            self.picking.clear();
            self.pending_switch = None;
            self.notice = notice.into();
            return false;
        }
        if self.status.is_some() && !self.picking.is_empty() {
            let index = match key.code {
                KeyCode::Enter => Some(0),
                KeyCode::Char(c) => c.to_digit(10).and_then(|digit| digit.checked_sub(1)).map(|digit| digit as usize),
                _ => None,
            };
            if let Some(model) = index.and_then(|i| self.picking.get(i)) {
                self.notice = if in_room {
                    USE_IN_ROOM.into()
                } else {
                    match sock::set_preference(socket, Some(&model.id), Some(&model.quant), model.weights_sha256.as_deref(), false) {
                        Ok(reply) => {
                            if matches!(reply["state"].as_str(), Some("switching" | "downloading")) {
                                self.pending_switch = Some(model.clone());
                            }
                            use_reply_text(&reply, &model.id)
                        }
                        Err(e) => format!("! {e}"),
                    }
                };
            }
            self.picking.clear();
            return false;
        }

        self.notice.clear();
        self.pending_switch = None;
        match key.code {
            _ if quit_key(key) => return true,
            KeyCode::Char('u' | 'U') if self.status.is_some() => {
                if let Some(message) = self.status.as_ref().and_then(Status::update_message) {
                    self.notice = format!("! {message}");
                } else {
                    match sock::get_models(socket) {
                        Ok(models) if models.is_empty() => self.notice = "no models installed".into(),
                        Ok(models) => self.picking = models,
                        Err(e) => self.notice = format!("! {e}"),
                    }
                }
            }
            KeyCode::Char('f' | 'F') if self.status.is_some() => {
                self.notice = free_card(socket).unwrap_or_else(|e| format!("! {e}"));
            }
            KeyCode::Char('p' | 'P') => {
                if let Some(s) = &self.status {
                    if let Err(e) = sock::set_pause(socket, !s.paused) {
                        self.notice = format!("! {e}");
                    }
                }
            }
            KeyCode::Char('c' | 'C') => self.notice = format!("Chat: {CHAT_URL}"),
            _ => {}
        }
        false
    }

    fn start_cleanup(&mut self, socket: &Socket, tx: &mpsc::Sender<Msg>, cleanup: Cleanup, model_fp: &str) {
        let (action, timeout, notice) = match cleanup {
            Cleanup::Delete => ("delete", Duration::from_secs(60), "Deleting custom files…"),
            Cleanup::Keep => ("keep", sock::REQUEST_TIMEOUT, "Keeping custom files…"),
        };
        self.pending_switch = None;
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
        self.pending_switch = None;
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

fn quit_key(key: KeyEvent) -> bool {
    matches!(key.code, KeyCode::Char('q' | 'Q') | KeyCode::Esc)
        || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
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
                    return Ok(quit_key(key));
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
    // The key reader can remain blocked until process exit. It needs no join on shutdown.
    let t = tx.clone();
    thread::spawn(move || loop {
        let msg = match event::read() {
            Ok(Event::Key(k)) if k.kind == KeyEventKind::Press => Msg::Key(k),
            Ok(Event::Resize(..)) => Msg::Resize,
            Ok(_) => continue,
            Err(_) => return,
        };
        if t.send(msg).is_err() {
            return;
        }
    });

    let mut tui = Tui::default();
    let mut down = String::new();

    loop {
        let (w, h) = terminal::size().unwrap_or((80, 24));
        let cleanup_model_fp = if let Some(status) = &tui.status {
            let picker_notice;
            let notice = if tui.picking.is_empty() {
                &tui.notice
            } else {
                picker_notice = tui.picker_notice();
                &picker_notice
            };
            let frame = render::render_dashboard(status, w, h, now_unix(), notice, color);
            draw(&frame.rows, h)?;
            frame.cleanup_model_fp
        } else {
            let frame = if down.is_empty() {
                render::render_logo(if h < 6 { w.min(39) } else { w }, color)
            } else {
                render::render_down(w, &down, color)
            };
            draw(&frame, h)?;
            None
        };

        match rx.recv() {
            Ok(Msg::Status(s)) => tui.set_status(s),
            Ok(Msg::Down(why)) => {
                tui.clear_status();
                down = why;
            }
            // A one-shot reply may arrive after a newer subscription snapshot.
            Ok(Msg::Refreshed(generation, s)) if generation == tui.status_generation => tui.set_status(s),
            Ok(Msg::Refreshed(..)) => {}
            Ok(Msg::Resize) => write!(std::io::stdout(), "\x1b[2J")?,
            Ok(Msg::Cleaned(cleanup, result)) => tui.cleaned(socket, &tx, cleanup, result),
            Ok(Msg::Key(k)) => {
                // A resize can hide the prompt before its event reaches the loop.
                let fp = cleanup_model_fp.filter(|_| terminal::size().unwrap_or((80, 24)) == (w, h)).map(str::to_owned);
                if tui.key(socket, &tx, k, fp.as_deref()) {
                    return Ok(());
                }
            }
            Err(_) => return Ok(()),
        }
    }
}

#[cfg(test)]
mod tests;
