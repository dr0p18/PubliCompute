//! Contribution preferences persist independently of the coordinator connection.
//! Each edit advances the revision. A newly created file uses the clock so the
//! coordinator can distinguish it from a previously observed preference. The
//! session publishes changes and retains the coordinator's status for the local
//! client.

use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use publicompute_proto::node::{ContributionMode, ContributionPreference, ContributionStatus};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PreferenceMode {
    /// Participate only in rooms joined explicitly.
    #[default]
    Idle,
    /// Auto-join any open listed room in the lobby that needs a GPU.
    Lucky,
}

impl PreferenceMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "idle" => Ok(PreferenceMode::Idle),
            "lucky" => Ok(PreferenceMode::Lucky),
            other => anyhow::bail!("invalid mode \"{other}\": use 'idle' or 'lucky'"),
        }
    }

    pub fn to_proto(self) -> ContributionMode {
        match self {
            PreferenceMode::Idle => ContributionMode::Unspecified,
            PreferenceMode::Lucky => ContributionMode::Lucky,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadPolicy {
    #[default]
    Slice,
    Full,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Preference {
    pub modo: PreferenceMode,
    #[serde(rename = "revisione")]
    pub revision: u64,
    #[serde(default)]
    pub download_policy: DownloadPolicy,
}

fn unix_millis() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

pub struct Contribution {
    file: PathBuf,
    tx: watch::Sender<Preference>,
    state: Mutex<Option<ContributionStatus>>,
}

impl Contribution {
    /// Load the stored preference. If the file is missing, persist the supplied
    /// default with a clock-based revision. Return an error if an existing
    /// preference cannot be read or decoded.
    pub fn open(data_dir: &Path, initial: Preference) -> Result<Arc<Self>> {
        let file = data_dir.join("contributo.json");
        let pref = match std::fs::read(&file) {
            Ok(b) => serde_json::from_slice::<Preference>(&b).with_context(|| format!("cannot read {}", file.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let p = Preference { revision: unix_millis(), ..initial };
                write(&file, &p)?;
                p
            }
            Err(e) => return Err(e).with_context(|| format!("read {}", file.display())),
        };
        Ok(Arc::new(Self { file, tx: watch::channel(pref).0, state: Mutex::new(None) }))
    }

    pub fn preference(&self) -> Preference {
        self.tx.borrow().clone()
    }

    /// Subscribe to preference changes so the session can publish them.
    pub fn subscribe(&self) -> watch::Receiver<Preference> {
        self.tx.subscribe()
    }

    /// Persist the preference before notifying the session that its revision advanced.
    pub fn imposta(&self, modo: PreferenceMode) -> Result<Preference> {
        let current = self.tx.borrow().clone();
        let revision = current.revision.checked_add(1).context("contribution revision exhausted")?.max(unix_millis());
        let p = Preference { modo, revision, download_policy: current.download_policy };
        write(&self.file, &p)?;
        self.tx.send_replace(p.clone());
        Ok(p)
    }

    pub fn download_policy(&self) -> DownloadPolicy {
        self.tx.borrow().download_policy
    }

    /// Persist a new download policy without changing the preference mode or bumping revision.
    pub fn set_download_policy(&self, policy: DownloadPolicy) -> Result<Preference> {
        let mut p = self.tx.borrow().clone();
        if p.download_policy == policy {
            return Ok(p);
        }
        p.download_policy = policy;
        write(&self.file, &p)?;
        self.tx.send_replace(p.clone());
        Ok(p)
    }

    pub fn to_proto(&self) -> ContributionPreference {
        preference_to_proto(&self.preference())
    }

    /// Discard late replies for superseded preferences so they cannot replace
    /// the status for the current revision.
    pub fn receive_status(&self, s: ContributionStatus) -> bool {
        if s.revision < self.tx.borrow().revision {
            return false;
        }
        *self.state.lock().unwrap() = Some(s);
        true
    }

    pub fn state(&self) -> Option<ContributionStatus> {
        self.state.lock().unwrap().clone()
    }
}

pub fn preference_to_proto(p: &Preference) -> ContributionPreference {
    ContributionPreference { mode: p.modo.to_proto() as i32, revision: p.revision }
}

/// Rename the completed temporary file so readers always see a complete preference.
fn write(file: &Path, p: &Preference) -> Result<()> {
    let tmp = file.with_extension("json.tmp");
    let data = serde_json::to_vec_pretty(p)?;
    {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp).with_context(|| format!("write {}", tmp.display()))?;
        f.write_all(&data)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, file).with_context(|| format!("rename in {}", file.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("publicompute-contributo-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn idle() -> Preference {
        Preference { modo: PreferenceMode::Idle, revision: 0, download_policy: DownloadPolicy::Slice }
    }

    #[test]
    fn initial_preferences_are_persisted() {
        let d = temp_dir("initial");
        let c = Contribution::open(&d, idle()).unwrap();
        assert_eq!(c.preference().modo, PreferenceMode::Idle);
        assert!(c.preference().revision > 0);
        let stored: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("contributo.json")).unwrap()).unwrap();
        assert_eq!(stored["modo"], "idle");
        c.imposta(PreferenceMode::Lucky).unwrap();
        // Startup defaults apply only when the preference file is missing.
        let c2 = Contribution::open(&d, idle()).unwrap();
        assert_eq!(c2.preference().modo, PreferenceMode::Lucky);
        assert_eq!(c2.preference().revision, c.preference().revision);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn revision_advances_across_new_preference_files() {
        let d = temp_dir("rev");
        let c = Contribution::open(&d, idle()).unwrap();
        let mut last = c.preference().revision;
        for _ in 0..3 {
            let r = c.imposta(PreferenceMode::Lucky).unwrap().revision;
            assert!(r > last, "the revision should increase on every change");
            last = r;
        }
        // Recreating the directory must still advance the revision visible to the coordinator.
        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::remove_file(d.join("contributo.json")).unwrap();
        let new = Contribution::open(&d, idle()).unwrap();
        assert!(new.preference().revision > last, "{} does not exceed {last}", new.preference().revision);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn proto_encodes_idle_and_lucky() {
        let d = temp_dir("proto");
        let c = Contribution::open(&d, idle()).unwrap();
        let p = c.to_proto();
        assert_eq!(p.mode(), ContributionMode::Unspecified);
        assert_eq!(p.revision, c.preference().revision);
        c.imposta(PreferenceMode::Lucky).unwrap();
        let p = c.to_proto();
        assert_eq!(p.mode(), ContributionMode::Lucky);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn keeps_status_for_current_revision() {
        let d = temp_dir("status");
        let c = Contribution::open(&d, idle()).unwrap();
        let rev = c.preference().revision;
        assert!(c.state().is_none());
        let s = ContributionStatus { free_seat: true, revision: rev, in_chain: true, ..Default::default() };
        assert!(c.receive_status(s.clone()));
        assert_eq!(c.state(), Some(s));
        assert!(!c.receive_status(ContributionStatus { revision: rev - 1, free_seat: false, ..Default::default() }));
        assert!(c.state().unwrap().free_seat);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn parses_mode() {
        assert_eq!(PreferenceMode::parse("idle").unwrap(), PreferenceMode::Idle);
        assert_eq!(PreferenceMode::parse("lucky").unwrap(), PreferenceMode::Lucky);
        assert!(PreferenceMode::parse("usage").is_err());
        assert!(PreferenceMode::parse("free").is_err());
        assert!(PreferenceMode::parse("use").is_err());
    }

    #[test]
    fn lucky_mode_and_download_policy_round_trip() {
        let d = temp_dir("lucky-policy");
        let c = Contribution::open(&d, idle()).unwrap();
        assert_eq!(c.download_policy(), DownloadPolicy::Slice);
        let rev_before = c.preference().revision;
        let updated = c.set_download_policy(DownloadPolicy::Full).unwrap();
        assert_eq!(updated.download_policy, DownloadPolicy::Full);
        assert_eq!(updated.revision, rev_before);
        assert_eq!(updated.modo, PreferenceMode::Idle);

        let lucky = c.imposta(PreferenceMode::Lucky).unwrap();
        assert_eq!(lucky.modo, PreferenceMode::Lucky);
        assert_eq!(lucky.download_policy, DownloadPolicy::Full);

        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("contributo.json")).unwrap()).unwrap();
        assert_eq!(raw["modo"], "lucky");
        assert_eq!(raw["download_policy"], "full");

        let reopened = Contribution::open(&d, idle()).unwrap();
        assert_eq!(reopened.preference().modo, PreferenceMode::Lucky);
        assert_eq!(reopened.download_policy(), DownloadPolicy::Full);

        // Older preference files without download_policy default to slice.
        std::fs::write(d.join("contributo.json"), br#"{"modo":"lucky","revisione":42}"#).unwrap();
        let legacy = Contribution::open(&d, idle()).unwrap();
        assert_eq!(legacy.preference().modo, PreferenceMode::Lucky);
        assert_eq!(legacy.download_policy(), DownloadPolicy::Slice);

        let _ = std::fs::remove_dir_all(&d);
    }
}
