//! Stage children run in their own process group. On Unix, terminate the
//! whole group, escalate after the grace period and wait for exit before
//! allowing a replacement to use the GPU. Windows creates a process group and
//! stops the child with forced termination.

use std::{io, time::Duration};

use anyhow::{bail, Context, Result};
use tokio::process::{Child, Command};
use tracing::{info, warn};

pub struct Process {
    pub child: Child,
    // Child::id disappears when the launcher is reaped, even if its group survives.
    pid: u32,
}

impl Process {
    pub fn spawn(mut cmd: Command) -> io::Result<Self> {
        cmd.kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        #[cfg(windows)]
        cmd.creation_flags(0x0000_0200); // CREATE_NEW_PROCESS_GROUP
        let child = cmd.spawn()?;
        let pid = child.id().expect("new child has a PID");
        Ok(Self { child, pid })
    }

    #[cfg(unix)]
    fn signal_group(&self, sig: i32) -> io::Result<bool> {
        // A negative PID addresses the entire process group.
        if unsafe { libc::kill(-(self.pid as i32), sig) } == 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ESRCH) {
            return Ok(false);
        }
        Err(err)
    }

    pub async fn wait_for_exit(&mut self, process: &str) -> Result<()> {
        let status = self.child.wait().await.with_context(|| format!("could not reap {process}"))?;
        #[cfg(unix)]
        while self.signal_group(0).with_context(|| format!("could not check the {process} process group"))? {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        info!(process, %status, "process exited");
        Ok(())
    }
}

/// Stop the process group before another stage can claim the same GPU.
pub async fn stop(child: &mut Process, grace: Duration, kill_wait: Duration, process: &str) -> Result<()> {
    let pid = child.pid;
    #[cfg(unix)]
    {
        let _ = child.signal_group(libc::SIGTERM);
        // A stopped child cannot handle SIGTERM until execution resumes.
        let _ = child.signal_group(libc::SIGCONT);
        if let Ok(Ok(())) = tokio::time::timeout(grace, child.wait_for_exit(process)).await {
            return Ok(());
        }
        warn!(process, pid, "process group has not exited; sending SIGKILL");
        let _ = child.signal_group(libc::SIGKILL);
    }
    #[cfg(not(unix))]
    {
        let _ = grace;
        let _ = child.child.start_kill();
    }
    match tokio::time::timeout(kill_wait, child.wait_for_exit(process)).await {
        Ok(result) => result,
        Err(_) => bail!("{process} (pid {pid}) still running {} s after SIGKILL", kill_wait.as_secs()),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn wait_error_does_not_prove_exit() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "exit 0"]);
        let mut child = Process::spawn(cmd).unwrap();
        let pid = child.pid as libc::pid_t;
        // Reap externally to exercise the error returned by Child::wait.
        assert_eq!(unsafe { libc::waitpid(pid, std::ptr::null_mut(), 0) }, pid);
        let error = stop(&mut child, Duration::ZERO, Duration::from_secs(1), "stage").await.unwrap_err();
        assert!(format!("{error:#}").contains("could not reap stage"), "{error:#}");
    }

    #[tokio::test]
    async fn stop_waits_for_the_group_after_the_launcher_exits() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "trap '' TERM; sleep 30 &"]);
        let mut child = Process::spawn(cmd).unwrap();
        assert!(child.child.wait().await.unwrap().success());
        assert!(child.signal_group(0).unwrap(), "the launcher left a descendant");

        stop(&mut child, Duration::from_millis(50), Duration::from_secs(3), "launcher").await.unwrap();
        assert!(!child.signal_group(0).unwrap(), "the group must be empty before switching");
    }

    /// A child that ignores SIGTERM must still be killed and reaped after the grace period.
    #[tokio::test]
    async fn stop_kills_a_process_that_ignores_sigterm() {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "trap '' TERM; sleep 30"]);
        let mut child = Process::spawn(cmd).unwrap();
        let pid = child.pid;
        tokio::time::sleep(Duration::from_millis(100)).await;
        let t0 = std::time::Instant::now();
        stop(&mut child, Duration::from_millis(300), Duration::from_secs(3), "stage").await.unwrap();
        assert!(t0.elapsed() >= Duration::from_millis(300), "should wait for the grace period");
        assert!(unsafe { libc::kill(pid as i32, 0) } != 0, "the process should have exited");
    }
}
