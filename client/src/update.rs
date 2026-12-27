//! `publicompute update` empties the node, then runs the installer that came with the installed release.
//! The installer downloads the new release, verifies its signature and rolls back if anything fails.

use std::{
    io::{BufRead, IsTerminal, Write},
    path::Path,
    process::Command,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use signal_hook::consts::SIGINT;

use crate::{
    sock::{self, Socket},
    status::Status,
};

const INSTALLER: &str = "/opt/publicompute-agent/share/install.sh";
const SERVICE: &str = "publicompute-agent";
/// The agent leaves the network within five minutes of the request; this is a safety margin.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(600);
const USAGE: &str = "usage: publicompute update [--yes]";

/// The parts of the update that need the machine, so the flow can be tested without sudo.
trait Machine {
    fn interactive(&self) -> bool;
    fn confirm(&self, question: &str) -> bool;
    /// Check the installer is there and ask for the administrator password before the node stops.
    fn prepare(&self) -> Result<(), String>;
    /// Run the installer with the terminal attached and return its exit code.
    fn install(&self, version: &str) -> Result<i32, String>;
    fn start_service(&self) -> Result<(), String>;
    fn wait(&self);
}

pub fn run(socket: &Socket, args: &[String]) -> i32 {
    let yes = match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        [] => false,
        ["--yes"] => true,
        _ => {
            eprintln!("! {USAGE}");
            return 1;
        }
    };
    // Ctrl-C must not leave a stopped node behind: the flow checks it while waiting, and the
    // installer, which gets the same signal from the terminal, rolls itself back.
    let interrupted = Arc::new(AtomicBool::new(false));
    let _ = signal_hook::flag::register(SIGINT, interrupted.clone());
    match update(socket, yes, &System, &interrupted) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("! {e}");
            1
        }
    }
}

fn update(socket: &Socket, yes: bool, machine: &impl Machine, interrupted: &AtomicBool) -> Result<i32, String> {
    let status = sock::get_status(socket)?;
    let Some(target) = status.update_target() else {
        println!("Up to date: publicompute {}", status.version);
        return Ok(0);
    };
    let blocked = status.update_required.is_some();
    println!("Update: {} -> {target}", if status.version.is_empty() { "unknown" } else { &status.version });
    if !yes {
        if !machine.interactive() {
            return Err("no terminal to ask on: run publicompute update --yes".into());
        }
        let wait = if blocked { "" } else { ", after the chats in progress finish (up to 5 minutes)" };
        if !machine.confirm(&format!("The node will leave the network{wait}, install {target} and restart. Continue?")) {
            return Err("cancelled".into());
        }
    }
    machine.prepare()?;

    if !blocked {
        sock::drain(socket)?;
        if let Err(e) = wait_until_stopped(socket, machine, interrupted) {
            // Still running means the departure is under way and will end by itself.
            if interrupted.load(Ordering::Relaxed) {
                restart(machine);
            }
            return Err(e);
        }
    }

    let code = match machine.install(&target) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("! {e}");
            1
        }
    };
    if code != 0 {
        eprintln!("! The installer failed (exit {code}); the previous release stays installed.");
        if !blocked {
            // The installer restarts only a service that was running when it began.
            restart(machine);
        }
    }
    Ok(code)
}

/// Wait until the agent has announced its departure, let the chats in progress finish and exited.
fn wait_until_stopped(socket: &Socket, machine: &impl Machine, interrupted: &AtomicBool) -> Result<(), String> {
    let start = Instant::now();
    let mut last = String::new();
    loop {
        if interrupted.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        match sock::get_status(socket) {
            Err(e) if sock::agent_gone(&e) => return Ok(()),
            Err(_) => {}
            Ok(status) => {
                let line = progress(&status);
                if line != last {
                    println!("{line}");
                    last = line;
                }
            }
        }
        if start.elapsed() > DRAIN_TIMEOUT {
            return Err("the node is still leaving the network: run publicompute update again once it has stopped".into());
        }
        machine.wait();
    }
}

fn progress(status: &Status) -> String {
    match status.active_leases {
        0 if status.chain_id.is_some() => "Leaving the chain".into(),
        0 => "Leaving the network".into(),
        1 => "Waiting for 1 chat to finish".into(),
        n => format!("Waiting for {n} chats to finish"),
    }
}

fn restart(machine: &impl Machine) {
    match machine.start_service() {
        Ok(()) => eprintln!("The node is running again."),
        Err(e) => eprintln!("! {e}"),
    }
}

struct System;

impl System {
    /// Prefix a command with sudo unless this already runs as root.
    fn privileged(args: &[&str]) -> Command {
        if rustix::process::geteuid().is_root() {
            let mut command = Command::new(args[0]);
            command.args(&args[1..]);
            command
        } else {
            let mut command = Command::new("sudo");
            command.arg("--").args(args);
            command
        }
    }
}

impl Machine for System {
    fn interactive(&self) -> bool {
        std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
    }

    fn confirm(&self, question: &str) -> bool {
        print!("{question} [y/N] ");
        let _ = std::io::stdout().flush();
        let mut answer = String::new();
        std::io::stdin().lock().read_line(&mut answer).is_ok() && matches!(answer.trim(), "y" | "Y" | "yes")
    }

    fn prepare(&self) -> Result<(), String> {
        if !Path::new(INSTALLER).is_file() {
            return Err(format!("{INSTALLER} not found: run the install script again to get an updatable install"));
        }
        if !rustix::process::geteuid().is_root() {
            let ok = Command::new("sudo").arg("-v").status().is_ok_and(|s| s.success());
            if !ok {
                return Err("administrator privileges are required to update".into());
            }
        }
        Ok(())
    }

    // Only the version: the installer keeps the member's choices already on the node.
    fn install(&self, version: &str) -> Result<i32, String> {
        let version = format!("PUBLICOMPUTE_VERSION={version}");
        let status = Self::privileged(&["env", version.as_str(), "sh", INSTALLER]).status().map_err(|e| format!("cannot run the installer: {e}"))?;
        Ok(status.code().unwrap_or(1))
    }

    fn start_service(&self) -> Result<(), String> {
        let ok = Self::privileged(&["systemctl", "start", SERVICE]).status().is_ok_and(|s| s.success());
        if ok { Ok(()) } else { Err(format!("cannot restart the node: run sudo systemctl start {SERVICE}")) }
    }

    fn wait(&self) {
        thread::sleep(Duration::from_secs(1));
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use serde_json::{json, Value};

    use super::*;
    use crate::tests::{fake_agent_seq, sample_json, temp_socket};

    #[derive(Default)]
    struct Fake {
        interactive: bool,
        answer: bool,
        installer_code: i32,
        calls: RefCell<Vec<String>>,
        waits: Cell<u32>,
    }

    impl Machine for Fake {
        fn interactive(&self) -> bool {
            self.interactive
        }
        fn confirm(&self, question: &str) -> bool {
            self.calls.borrow_mut().push(format!("confirm {question}"));
            self.answer
        }
        fn prepare(&self) -> Result<(), String> {
            self.calls.borrow_mut().push("prepare".into());
            Ok(())
        }
        fn install(&self, version: &str) -> Result<i32, String> {
            self.calls.borrow_mut().push(format!("install {version}"));
            Ok(self.installer_code)
        }
        fn start_service(&self) -> Result<(), String> {
            self.calls.borrow_mut().push("start".into());
            Ok(())
        }
        fn wait(&self) {
            self.waits.set(self.waits.get() + 1);
        }
    }

    fn status_with(update: Value) -> Value {
        let mut status = sample_json();
        status["version"] = json!("0.4.0");
        for (key, value) in update.as_object().unwrap() {
            status[key] = value.clone();
        }
        status
    }

    fn ok(status: Value) -> Value {
        json!({"ok": true, "status": status})
    }

    #[test]
    fn target_comes_from_the_report_or_from_the_blocking_message() {
        let status = |v: Value| -> Status { serde_json::from_value(status_with(v)).unwrap() };
        assert_eq!(status(json!({"update_available": "0.5.0"})).update_target().as_deref(), Some("0.5.0"));
        assert_eq!(status(json!({})).update_target(), None);
        for (message, target) in [
            ("the coordinator requires agent version 0.4.0", Some("0.4.0")),
            ("the coordinator requires agent version 0.4.9 to 0.10.2", Some("0.10.2")),
            ("the coordinator requires agent version 0.4.0.", Some("0.4.0")),
            ("the coordinator uses an unsupported protocol version", None),
        ] {
            let blocked = status(json!({"update_required": message}));
            assert_eq!(blocked.update_target().as_deref(), target, "{message}");
        }
    }

    #[test]
    fn up_to_date_node_touches_nothing() {
        let path = temp_socket("update-current");
        let rx = fake_agent_seq(&path, vec![ok(status_with(json!({})))]);
        let machine = Fake::default();
        assert_eq!(update(&Socket::Explicit(path), true, &machine, &AtomicBool::new(false)), Ok(0));
        assert_eq!(rx.recv().unwrap(), json!({"op": "status"}));
        assert!(machine.calls.borrow().is_empty());
    }

    #[test]
    fn without_a_terminal_or_yes_the_node_is_left_alone() {
        let path = temp_socket("update-no-tty");
        let rx = fake_agent_seq(&path, vec![ok(status_with(json!({"update_available": "0.5.0"})))]);
        let machine = Fake::default();
        let err = update(&Socket::Explicit(path), false, &machine, &AtomicBool::new(false)).unwrap_err();
        assert!(err.contains("--yes"), "{err}");
        rx.recv().unwrap();
        assert!(machine.calls.borrow().is_empty());
    }

    #[test]
    fn declining_the_question_changes_nothing() {
        let path = temp_socket("update-declined");
        let rx = fake_agent_seq(&path, vec![ok(status_with(json!({"update_available": "0.5.0"})))]);
        let machine = Fake { interactive: true, ..Default::default() };
        assert_eq!(update(&Socket::Explicit(path), false, &machine, &AtomicBool::new(false)), Err("cancelled".into()));
        rx.recv().unwrap();
        assert_eq!(machine.calls.borrow().len(), 1);
    }

    #[test]
    fn drains_waits_for_the_agent_to_exit_then_installs_the_new_release() {
        let path = temp_socket("update-ok");
        let busy = ok(status_with(json!({"update_available": "0.5.0", "active_leases": 2})));
        let rx = fake_agent_seq(&path, vec![
            busy.clone(),
            json!({"ok": true}),
            busy,
            ok(status_with(json!({"active_leases": 0}))),
        ]);
        // The agent exits after the last reply, so the next connection fails.
        let machine = Fake { interactive: true, answer: true, ..Default::default() };
        assert_eq!(update(&Socket::Explicit(path), false, &machine, &AtomicBool::new(false)), Ok(0));
        let ops: Vec<Value> = rx.try_iter().map(|r| r["op"].clone()).collect();
        assert_eq!(ops, [json!("status"), json!("drain"), json!("status"), json!("status")]);
        let calls = machine.calls.borrow();
        assert!(calls[0].starts_with("confirm "), "{calls:?}");
        assert_eq!(calls[1..], ["prepare", "install 0.5.0"]);
    }

    #[test]
    fn a_failed_installer_puts_the_node_back_in_service() {
        let path = temp_socket("update-fail");
        let rx = fake_agent_seq(&path, vec![ok(status_with(json!({"update_available": "0.5.0"}))), json!({"ok": true})]);
        let machine = Fake { installer_code: 7, ..Default::default() };
        assert_eq!(update(&Socket::Explicit(path), true, &machine, &AtomicBool::new(false)), Ok(7));
        drop(rx);
        assert_eq!(*machine.calls.borrow(), ["prepare", "install 0.5.0", "start"]);
    }

    #[test]
    fn a_blocked_node_skips_the_drain_and_leaves_the_restart_to_the_installer() {
        let path = temp_socket("update-blocked");
        let blocked = status_with(json!({"update_required": "the coordinator requires agent version 0.5.0", "engine": "blocked"}));
        let rx = fake_agent_seq(&path, vec![ok(blocked)]);
        let machine = Fake { installer_code: 1, ..Default::default() };
        assert_eq!(update(&Socket::Explicit(path), true, &machine, &AtomicBool::new(false)), Ok(1));
        assert_eq!(rx.try_iter().count(), 1);
        assert_eq!(*machine.calls.borrow(), ["prepare", "install 0.5.0"]);
    }

    #[test]
    fn interrupting_the_wait_restarts_the_node() {
        let path = temp_socket("update-interrupt");
        let busy = ok(status_with(json!({"update_available": "0.5.0", "active_leases": 1})));
        fake_agent_seq(&path, vec![busy.clone(), json!({"ok": true}), busy]);
        let machine = Fake { installer_code: 0, ..Default::default() };
        let interrupted = AtomicBool::new(false);
        // The first poll prints the waiting line; the flag is checked on the next turn.
        struct Interrupting<'a>(&'a Fake, &'a AtomicBool);
        impl Machine for Interrupting<'_> {
            fn interactive(&self) -> bool { false }
            fn confirm(&self, _: &str) -> bool { false }
            fn prepare(&self) -> Result<(), String> { self.0.prepare() }
            fn install(&self, v: &str) -> Result<i32, String> { self.0.install(v) }
            fn start_service(&self) -> Result<(), String> { self.0.start_service() }
            fn wait(&self) { self.1.store(true, Ordering::Relaxed) }
        }
        let err = update(&Socket::Explicit(path), true, &Interrupting(&machine, &interrupted), &interrupted).unwrap_err();
        assert_eq!(err, "cancelled");
        assert_eq!(*machine.calls.borrow(), ["prepare", "start"]);
    }
}
