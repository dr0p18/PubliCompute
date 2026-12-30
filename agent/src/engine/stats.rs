//! Request counters track both process-lifetime and cumulative totals for heartbeats.
//! Write the cumulative snapshot by rename so readers only see complete JSON.

use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::Mutex,
};

use publicompute_proto::node::EngineHealth;
use serde::{Deserialize, Serialize};
use tracing::warn;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Counters {
    pub requests_completed: u64,
    pub requests_failed: u64,
    pub failed_by_cause: BTreeMap<String, u64>,
    pub requests_cancelled: u64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct FileFormat {
    cumulative: Counters,
}

pub struct Stats {
    path: Option<PathBuf>,
    inner: Mutex<(Counters, Counters)>, // Process-lifetime counters first, persistent totals second.
}

impl Stats {
    /// Without a directory, keep both sets of counters in memory.
    pub fn new(dir: Option<&std::path::Path>) -> Self {
        let path = dir.map(|d| d.join("engine-stats.json"));
        let cumulative = path
            .as_ref()
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| serde_json::from_slice::<FileFormat>(&b).ok())
            .map(|f| f.cumulative)
            .unwrap_or_default();
        Self { path, inner: Mutex::new((Counters::default(), cumulative)) }
    }

    fn update(&self, f: impl Fn(&mut Counters)) {
        let mut g = self.inner.lock().unwrap();
        f(&mut g.0);
        f(&mut g.1);
        if let Some(p) = &self.path {
            if let Err(e) = write_atomic(p, &FileFormat { cumulative: g.1.clone() }) {
                warn!("could not save counters: {e:#}");
            }
        }
    }

    pub fn request_completed(&self) {
        self.update(|c| c.requests_completed += 1);
    }

    pub fn request_failed(&self, cause: &str) {
        self.update(|c| {
            c.requests_failed += 1;
            *c.failed_by_cause.entry(cause.to_string()).or_default() += 1;
        });
    }

    pub fn request_cancelled(&self) {
        self.update(|c| c.requests_cancelled += 1);
    }

    pub fn health(&self, seconds_since_progress: u32) -> EngineHealth {
        let c = self.inner.lock().unwrap().0.clone();
        EngineHealth {
            requests_completed: c.requests_completed,
            requests_failed: c.requests_failed,
            requests_cancelled: c.requests_cancelled,
            engine_restarts: 0,
            probe_failures: 0,
            seconds_since_progress,
        }
    }
}

fn write_atomic(path: &std::path::Path, data: &FileFormat) -> anyhow::Result<()> {
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(data)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cumulative_survives_restart_and_run_does_not() {
        let dir = std::env::temp_dir().join(format!("publicompute-stats-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let _ = std::fs::remove_file(dir.join("engine-stats.json"));
        {
            let s = Stats::new(Some(&dir));
            s.request_completed();
            s.request_completed();
            s.request_failed("room_error");
            s.request_cancelled();
            let h = s.health(0);
            assert_eq!((h.requests_completed, h.requests_failed, h.requests_cancelled), (2, 1, 1));
        }
        let s = Stats::new(Some(&dir));
        let h = s.health(0);
        assert_eq!((h.requests_completed, h.requests_failed, h.requests_cancelled), (0, 0, 0));
        let cumulative = s.inner.lock().unwrap().1.clone();
        assert_eq!(cumulative.requests_completed, 2);
        assert_eq!(cumulative.requests_cancelled, 1);
        assert_eq!(cumulative.failed_by_cause["room_error"], 1);
        assert!(!dir.join("engine-stats.json.tmp").exists());
        std::fs::remove_dir_all(&dir).ok();
    }
}
