//! Custom model cache under `models_dir/custom/<16-hex-fp>/` (`stage_*.gguf`, `.json` sidecars, PLE/MTP files).
//! Purges orphaned `.agent.part`/`.agent.part.resume` and `.deleting-*` leftovers on open.

use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, BufReader, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use publicompute_proto::node::CachedCustomStage;
use serde::{de::DeserializeOwned, Deserialize, Serialize};

use crate::{
    gguf_partial::{
        self, directory_exists, is_hex, safe_local_name, stage_cache_filename, DownloadProgress,
        RecomposeReport,
    },
    models::{self, FileStamp},
};

pub(crate) const DEFAULT_GRACE: Duration = Duration::from_secs(15);
const MAX_CACHED_CUSTOM_STAGES: usize = 64;

/// A file stored whole next to the stage weights: the PLE table or the draft block.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub(crate) struct FileSidecar {
    pub local_name: String,
    pub size: u64,
    pub sha256: String,
    pub file_stamp: FileStamp,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct StageSidecar {
    pub report: RecomposeReport,
    pub model_fp: String,
    pub model_id: String,
    pub repo: String,
    pub room_id: String,
    pub commit_sha: String,
    pub header_sha256: String,
    pub layer_start: u32,
    pub layer_end: u32,
    pub is_head: bool,
    pub is_tail: bool,
    /// The stage file holds the draft block fused into the trunk weights.
    pub include_mtp: bool,
    pub file_stamp: FileStamp,
    pub ple_file: Option<FileSidecar>,
    /// Kept while the tail runs without a draft, so the next draft can reuse the file.
    pub mtp_file: Option<FileSidecar>,
    #[serde(default)]
    pub split_count: Option<usize>,
}

impl StageSidecar {
    fn filename(&self) -> String {
        stage_cache_filename(
            self.layer_start,
            self.layer_end,
            self.is_head,
            self.is_tail,
            self.include_mtp,
        )
    }

    fn valid(&self) -> bool {
        is_hex(&self.model_fp, 64)
            && is_hex(&self.commit_sha, 40)
            && is_hex(&self.header_sha256, 64)
            && self.layer_start < self.layer_end
            && (self.is_tail || !self.include_mtp)
            && self.report.output_bytes > 0
            && is_hex(&self.report.output_sha256, 64)
            && self.files().all(|file| {
                safe_local_name(&file.local_name)
                    && file.size > 0
                    && is_hex(&file.sha256, 64)
                    && file.local_name != self.filename()
            })
    }

    fn files(&self) -> impl Iterator<Item = &FileSidecar> {
        self.ple_file.iter().chain(&self.mtp_file)
    }

    pub(crate) fn matches_source(&self, model_fp: &str, commit: &str, header: &str) -> bool {
        self.model_fp == model_fp && self.commit_sha == commit && self.header_sha256 == header
    }

    pub(crate) fn save(&self, gguf: &Path) -> gguf_partial::Result<()> {
        gguf_partial::check_destination_dirs(gguf)?;
        if !self.valid()
            || gguf.file_name().and_then(|name| name.to_str()) != Some(&self.filename())
        {
            return Err(gguf_partial::RecomposeError::InvalidStage(
                "invalid stage sidecar".into(),
            ));
        }
        write_json(&gguf.with_extension("json"), self)?;
        Ok(())
    }
}

pub(crate) fn read_stage_sidecars(
    dir: &Path,
) -> gguf_partial::Result<Vec<(PathBuf, StageSidecar)>> {
    let candidate = dir.join("stage.gguf");
    match gguf_partial::check_destination_dirs(&candidate) {
        Ok(()) => (),
        Err(gguf_partial::RecomposeError::Io(error)) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(Vec::new())
        }
        Err(error) => return Err(error),
    }
    let mut stages = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let Some(name) = name
            .to_str()
            .filter(|name| name.starts_with("stage_") && name.ends_with(".json"))
        else {
            continue;
        };
        if !entry.file_type()?.is_file() {
            continue;
        }
        let Ok(Some(sidecar)) = read_json::<StageSidecar>(&path) else {
            continue;
        };
        let gguf = path.with_extension("gguf");
        if sidecar.valid()
            && name.strip_suffix(".json")
                == Path::new(&sidecar.filename())
                    .file_stem()
                    .and_then(|stem| stem.to_str())
            && fs::symlink_metadata(&gguf).is_ok_and(|meta| meta.is_file())
        {
            stages.push((gguf, sidecar));
        }
    }
    stages.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
    Ok(stages)
}

pub(crate) async fn lookup_stage(
    dir: &Path,
    model_fp: &str,
    commit: &str,
    header: Option<&str>,
    layer_start: u32,
    layer_end: i64,
    is_head: bool,
    is_tail: bool,
    include_mtp: bool,
    progress: &mut DownloadProgress<'_>,
) -> gguf_partial::Result<Option<(PathBuf, StageSidecar)>> {
    if !is_hex(model_fp, 64) || !is_hex(commit, 40) || header.is_some_and(|h| !is_hex(h, 64)) {
        return Err(gguf_partial::RecomposeError::InvalidStage(
            "invalid cached stage identity".into(),
        ));
    }
    for (path, mut sidecar) in read_stage_sidecars(dir)? {
        let header_ok = header.is_none_or(|h| sidecar.header_sha256 == h);
        if sidecar.model_fp != model_fp
            || sidecar.commit_sha != commit
            || !header_ok
            || sidecar.layer_start != layer_start
            || sidecar.is_head != is_head
            || sidecar.is_tail != is_tail
            || sidecar.include_mtp != include_mtp
            || (layer_end != i64::from(sidecar.layer_end)
                && !(layer_end == -1 && is_tail && sidecar.layer_end == sidecar.report.n_layer))
        {
            continue;
        }
        if let Some(stamp) =
            gguf_partial::verify_cached_gguf(&path, &sidecar.report, &sidecar.file_stamp, progress)
                .await?
        {
            if sidecar.file_stamp != stamp {
                sidecar.file_stamp = stamp;
                let updated = sidecar.clone();
                let gguf = path.clone();
                tokio::task::spawn_blocking(move || updated.save(&gguf))
                    .await
                    .map_err(io::Error::other)??;
            }
            return Ok(Some((path, sidecar)));
        }
    }
    Ok(None)
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CleanupStatus {
    Pending,
    Kept,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct CustomCacheEntry {
    pub model_fp: String,
    pub model_id: String,
    pub repo: String,
    pub room_id: String,
    pub layer_start: u32,
    pub layer_end: u32,
    pub bytes: u64,
    pub ended_at: u64,
    pub status: CleanupStatus,
}

impl From<&StageSidecar> for CustomCacheEntry {
    fn from(stage: &StageSidecar) -> Self {
        Self {
            model_fp: stage.model_fp.clone(),
            model_id: stage.model_id.clone(),
            repo: stage.repo.clone(),
            room_id: stage.room_id.clone(),
            layer_start: stage.layer_start,
            layer_end: stage.layer_end,
            bytes: 0,
            ended_at: 0,
            status: CleanupStatus::Pending,
        }
    }
}

#[derive(Deserialize, Serialize)]
struct CleanupFile {
    version: u32,
    entries: Vec<CustomCacheEntry>,
    // Keep the names so a change to the set of files can invalidate a kept entry after restart.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    completed_files: BTreeMap<String, Vec<String>>,
}

#[derive(Debug)]
pub(crate) enum CleanError {
    StageActive,
    InvalidFingerprint,
    AmbiguousFingerprint,
    NotFound,
    InvalidAction,
    Io(io::Error),
}

impl std::fmt::Display for CleanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StageActive => f.write_str("custom stage is active"),
            Self::InvalidFingerprint => {
                f.write_str("expected a 64-digit fingerprint or a 16-digit hex prefix")
            }
            Self::AmbiguousFingerprint => {
                f.write_str("custom model fingerprint prefix is ambiguous")
            }
            Self::NotFound => f.write_str("custom model cache entry not found"),
            Self::InvalidAction => f.write_str("expected list, keep, or delete"),
            Self::Io(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for CleanError {}

impl From<io::Error> for CleanError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[derive(Debug, Default, Serialize)]
pub(crate) struct CleanResult {
    pub entries: Vec<CustomCacheView>,
    pub deleted_fps: Vec<String>,
    pub skipped_active: Vec<String>,
    pub freed_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct CustomCacheView {
    #[serde(flatten)]
    entry: CustomCacheEntry,
    active: bool,
    recorded: bool,
    /// True only when background completion finished the full model (`seedable`);
    /// `cached_stages` counts individual slices currently on disk.
    pub complete: bool,
    pub cached_stages: usize,
}

impl From<&CacheItem> for CustomCacheView {
    fn from(item: &CacheItem) -> Self {
        Self {
            entry: item.entry.clone(),
            active: item.active != 0,
            recorded: item.recorded,
            complete: item.seedable,
            cached_stages: item.cached_stages.len(),
        }
    }
}

#[derive(Clone)]
struct CacheItem {
    entry: CustomCacheEntry,
    completed_files: Vec<String>,
    cached_stages: Vec<CachedCustomStage>,
    seedable: bool,
    active: usize,
    // A recorded entry can be hidden from prompts while its room is current or a stage is active.
    recorded: bool,
    visible: bool,
    timer: Option<u64>,
}

#[derive(Default)]
struct State {
    items: BTreeMap<String, CacheItem>,
    room_known: bool,
    room_id: Option<String>,
    generation: u64,
}

struct Inner {
    state: Mutex<State>,
    cleanup_file: PathBuf,
    custom_dir: PathBuf,
    grace: Duration,
    on_change: Box<dyn Fn() + Send + Sync>,
    inventory_generation: tokio::sync::watch::Sender<u64>,
    runtime: Option<tokio::runtime::Handle>,
}

impl Inner {
    fn notify_inventory(&self) {
        self.inventory_generation
            .send_modify(|generation| *generation = generation.wrapping_add(1));
    }
}

#[derive(Clone)]
pub(crate) struct CustomCache(Arc<Inner>);

pub(crate) struct ActiveGuard {
    cache: CustomCache,
    model_fp: String,
}

impl ActiveGuard {
    pub(crate) fn set_layer_end(&self, end: u32) {
        if end == 0 {
            return;
        }
        let mut state = self.cache.0.state.lock().unwrap();
        if let Some(item) = state.items.get_mut(&self.model_fp) {
            item.entry.layer_end = end;
        }
        drop(state);
        (self.cache.0.on_change)();
    }

    pub(crate) fn set_prepared(&self, end: u32) {
        let mut state = self.cache.0.state.lock().unwrap();
        let mut stages_changed = false;
        if let Some(item) = state.items.get_mut(&self.model_fp) {
            item.entry.layer_end = end;
            match self.cache.0.refresh(item) {
                Ok(changed) => stages_changed = changed,
                Err(error) => {
                    tracing::warn!(%error, "could not refresh the prepared custom cache entry");
                }
            }
        }
        drop(state);
        if stages_changed {
            self.cache.0.notify_inventory();
        }
        (self.cache.0.on_change)();
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.cache.mark_inactive(&self.model_fp);
    }
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn resolve_entry_layer_end(entry: &mut CustomCacheEntry, cached_stages: &[CachedCustomStage]) {
    if entry.layer_end > entry.layer_start {
        return;
    }
    let resolved = cached_stages
        .iter()
        .find(|stage| stage.layer_start == entry.layer_start && stage.layer_end > entry.layer_start)
        .or_else(|| {
            cached_stages
                .iter()
                .find(|stage| stage.layer_end > entry.layer_start)
        })
        .map(|stage| stage.layer_end);
    if let Some(end) = resolved {
        entry.layer_end = end;
    }
}

fn cached_stages_from_sidecars(
    dir: &Path,
    model_fp: &str,
    stages: &[(PathBuf, StageSidecar)],
) -> Vec<CachedCustomStage> {
    let Ok(weights_sha256) = hex::decode(model_fp) else {
        return Vec::new();
    };
    if weights_sha256.len() != 32 {
        return Vec::new();
    }
    stages
        .iter()
        .filter(|(path, stage)| {
            stage.model_fp == model_fp
                && fs::symlink_metadata(path)
                    .is_ok_and(|meta| meta.is_file() && meta.len() == stage.report.output_bytes)
        })
        .map(|(_, stage)| {
            let has_ple = stage.ple_file.as_ref().is_some_and(|ple| {
                fs::symlink_metadata(dir.join(&ple.local_name))
                    .is_ok_and(|meta| meta.is_file() && meta.len() == ple.size)
            });
            CachedCustomStage {
                weights_sha256: weights_sha256.clone(),
                layer_start: stage.layer_start,
                layer_end: stage.layer_end,
                is_head: stage.is_head,
                is_tail: stage.is_tail,
                has_ple,
                commit_sha: stage.commit_sha.clone(),
                header_sha256: stage.header_sha256.clone(),
                include_mtp: stage.include_mtp,
                seedable: false,
            }
        })
        .collect()
}

fn directory_inventory(
    dir: &Path,
    stages: &[(PathBuf, StageSidecar)],
) -> io::Result<(u64, Vec<String>)> {
    let mut bytes = 0u64;
    let mut completed = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if let Some(name) = name.to_str() {
            let meta = fs::symlink_metadata(entry.path())?;
            if !meta.is_file()
                || name.ends_with(".agent.part")
                || name.ends_with(".agent.part.resume")
            {
                continue;
            }
            bytes = bytes.saturating_add(meta.len());
            if name.to_ascii_lowercase().ends_with(".gguf")
                || stages
                    .iter()
                    .any(|(_, stage)| stage.files().any(|file| file.local_name == name))
            {
                completed.push(name.to_owned());
            }
        }
    }
    completed.sort_unstable();
    Ok((bytes, completed))
}

fn read_json<T: DeserializeOwned>(path: &Path) -> io::Result<Option<T>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => (),
        Ok(_) => return Err(io::Error::other("cache metadata is not a regular file")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    }
    let file = models::open_file(path, false).map_err(io::Error::other)?;
    serde_json::from_reader(BufReader::new(file))
        .map(Some)
        .map_err(io::Error::other)
}

fn sync_directory(path: &Path) {
    #[cfg(unix)]
    if let Err(error) = File::open(path).and_then(|dir| dir.sync_all()) {
        tracing::warn!(path = %path.display(), %error, "could not sync custom cache directory");
    }
    #[cfg(not(unix))]
    let _ = path;
}

// Atomic write: 0600 temp file, fsync, rename, parent dir sync.
fn write_json(path: &Path, value: &impl Serialize) -> io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let tmp = parent.join(format!(".cache-{:016x}.agent.part", rand::random::<u64>()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&tmp)?;
    let result = (|| {
        serde_json::to_writer(&mut file, value)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)?;
        sync_directory(parent);
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn remove_incomplete_files(dir: &Path) -> io::Result<()> {
    let mut parts = BTreeMap::new();
    let mut resumes = BTreeMap::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if kind.is_dir() {
            if name.starts_with(".deleting-") {
                fs::remove_dir_all(entry.path())?;
            } else {
                remove_incomplete_files(&entry.path())?;
            }
        } else if kind.is_file() || kind.is_symlink() {
            if let Some(base) = name.strip_suffix(".agent.part.resume") {
                resumes.insert(base.to_owned(), (entry.path(), kind.is_file()));
            } else if let Some(base) = name.strip_suffix(".agent.part") {
                parts.insert(base.to_owned(), (entry.path(), kind.is_file()));
            }
        }
    }
    for (base, (part_path, part_is_file)) in &parts {
        let paired = *part_is_file
            && resumes
                .get(base)
                .is_some_and(|(_, resume_is_file)| *resume_is_file);
        if !paired {
            fs::remove_file(part_path)?;
        }
    }
    for (base, (resume_path, resume_is_file)) in &resumes {
        let paired = *resume_is_file
            && parts
                .get(base)
                .is_some_and(|(_, part_is_file)| *part_is_file);
        if !paired {
            fs::remove_file(resume_path)?;
        }
    }
    Ok(())
}

fn reconcile(custom_dir: &Path, cleanup: CleanupFile) -> io::Result<State> {
    let mut state = State::default();
    if !directory_exists(custom_dir)? {
        return Ok(state);
    }
    let mut recorded: BTreeMap<_, _> = cleanup
        .entries
        .into_iter()
        .filter(|entry| is_hex(&entry.model_fp, 64))
        .map(|mut entry| {
            entry.model_fp.make_ascii_lowercase();
            (entry.model_fp.clone(), entry)
        })
        .collect();

    for directory in fs::read_dir(custom_dir)? {
        let directory = directory?;
        if !directory.file_type()?.is_dir() {
            continue;
        }
        let name = directory.file_name();
        let Some(prefix) = name.to_str().filter(|name| is_hex(name, 16)) else {
            continue;
        };
        let path = directory.path();
        let stages = read_stage_sidecars(&path).map_err(io::Error::other)?;
        let (bytes, completed_files) = directory_inventory(&path, &stages)?;
        let mut entries = BTreeMap::new();
        for (fingerprint, entry) in recorded.extract_if(.., |fp, _| fp.starts_with(prefix)) {
            entries.insert(fingerprint, (entry, true));
        }
        let mut orphans: Vec<_> = stages
            .iter()
            .filter(|(_, stage)| stage.model_fp.starts_with(prefix))
            .collect();
        orphans.sort_by_key(|(path, _)| {
            fs::symlink_metadata(path.with_extension("json"))
                .and_then(|meta| meta.modified())
                .ok()
        });
        for (_, stage) in orphans.into_iter().rev() {
            entries
                .entry(stage.model_fp.clone())
                .or_insert_with(|| (CustomCacheEntry::from(stage), false));
        }
        for (model_fp, (mut entry, was_recorded)) in entries {
            if entry.bytes != bytes
                || cleanup
                    .completed_files
                    .get(&model_fp)
                    .is_none_or(|files| files != &completed_files)
            {
                entry.status = CleanupStatus::Pending;
            }
            entry.bytes = bytes;
            if !was_recorded {
                entry.ended_at = now();
            }
            let cached_stages = cached_stages_from_sidecars(&path, &model_fp, &stages);
            resolve_entry_layer_end(&mut entry, &cached_stages);
            state.items.insert(
                model_fp,
                CacheItem {
                    entry,
                    completed_files: completed_files.clone(),
                    cached_stages,
                    seedable: false,
                    active: 0,
                    recorded: was_recorded,
                    visible: false,
                    timer: None,
                },
            );
        }
    }
    Ok(state)
}

impl Inner {
    fn save(&self, state: &State) -> io::Result<()> {
        let entries = state
            .items
            .values()
            .filter(|item| item.recorded)
            .map(|item| item.entry.clone())
            .collect();
        let completed_files = state
            .items
            .iter()
            .filter(|(_, item)| item.recorded && item.entry.status == CleanupStatus::Kept)
            .map(|(fp, item)| (fp.clone(), item.completed_files.clone()))
            .collect();
        write_json(
            &self.cleanup_file,
            &CleanupFile {
                version: 1,
                entries,
                completed_files,
            },
        )
    }

    fn inventory(&self, model_fp: &str) -> io::Result<(u64, Vec<String>, Vec<CachedCustomStage>)> {
        if !directory_exists(&self.custom_dir)? {
            return Ok((0, Vec::new(), Vec::new()));
        }
        let dir = self.custom_dir.join(&model_fp[..16]);
        if !directory_exists(&dir)? {
            return Ok((0, Vec::new(), Vec::new()));
        }
        let stages = read_stage_sidecars(&dir).map_err(io::Error::other)?;
        let (bytes, completed) = directory_inventory(&dir, &stages)?;
        let cached_stages = cached_stages_from_sidecars(&dir, model_fp, &stages);
        Ok((bytes, completed, cached_stages))
    }

    fn refresh(&self, item: &mut CacheItem) -> io::Result<bool> {
        let (bytes, completed, mut cached_stages) = self.inventory(&item.entry.model_fp)?;
        if bytes != item.entry.bytes || completed != item.completed_files {
            item.entry.status = CleanupStatus::Pending;
            item.seedable = false;
        }
        if item.seedable {
            for stage in &mut cached_stages {
                stage.seedable = true;
            }
        }
        let stages_changed = item.cached_stages != cached_stages;
        item.entry.bytes = bytes;
        item.completed_files = completed;
        item.cached_stages = cached_stages;
        Ok(stages_changed)
    }
}

impl CustomCache {
    pub(crate) async fn open(
        data_dir: &Path,
        models_dir: &Path,
        grace: Duration,
        on_change: impl Fn() + Send + Sync + 'static,
    ) -> Result<Self, CleanError> {
        let runtime = tokio::runtime::Handle::current();
        let custom_dir = models_dir.join("custom");
        let data_dir = data_dir.to_path_buf();
        tokio::task::spawn_blocking(move || {
            fs::create_dir_all(&data_dir)?;
            let cleanup_file = data_dir.join("pending-cleanup.json");
            let cleanup = read_json(&cleanup_file)?.unwrap_or(CleanupFile {
                version: 1,
                entries: Vec::new(),
                completed_files: BTreeMap::new(),
            });
            if cleanup.version != 1 {
                return Err(io::Error::other("unsupported custom cache version").into());
            }
            if directory_exists(&custom_dir)? {
                remove_incomplete_files(&custom_dir)?;
            }
            let state = reconcile(&custom_dir, cleanup)?;
            let inner = Inner {
                state: Mutex::new(state),
                cleanup_file,
                custom_dir,
                grace,
                on_change: Box::new(on_change),
                inventory_generation: tokio::sync::watch::channel(0).0,
                runtime: Some(runtime),
            };
            inner.save(&inner.state.lock().unwrap())?;
            Ok(Self(Arc::new(inner)))
        })
        .await
        .map_err(io::Error::other)?
    }

    pub(crate) fn pending_entries(&self) -> Vec<CustomCacheEntry> {
        let state = self.0.state.lock().unwrap();
        state
            .items
            .values()
            .filter(|item| {
                state.room_known
                    && item.visible
                    && item.active == 0
                    && item.entry.status == CleanupStatus::Pending
            })
            .map(|item| item.entry.clone())
            .collect()
    }

    pub(crate) fn mark_active(
        &self,
        mut entry: CustomCacheEntry,
    ) -> Result<ActiveGuard, CleanError> {
        if !is_hex(&entry.model_fp, 64) {
            return Err(CleanError::InvalidFingerprint);
        }
        entry.model_fp.make_ascii_lowercase();
        let model_fp = entry.model_fp.clone();
        let mut state = self.0.state.lock().unwrap();
        let prefix = &model_fp[..16];
        if state
            .items
            .keys()
            .any(|fp| fp.starts_with(prefix) && fp != &model_fp)
        {
            return Err(CleanError::AmbiguousFingerprint);
        }
        if directory_exists(&self.0.custom_dir)? {
            let dir = self.0.custom_dir.join(prefix);
            if directory_exists(&dir)?
                && read_stage_sidecars(&dir)
                    .map_err(io::Error::other)?
                    .iter()
                    .any(|(_, stage)| stage.model_fp != model_fp)
            {
                return Err(CleanError::AmbiguousFingerprint);
            }
        }
        let (bytes, completed_files, mut cached_stages) = self.0.inventory(&model_fp)?;
        let previous = state.items.get(&model_fp).cloned();
        let item = state
            .items
            .entry(model_fp.clone())
            .or_insert_with(|| CacheItem {
                entry: entry.clone(),
                active: 0,
                completed_files: Vec::new(),
                cached_stages: Vec::new(),
                seedable: false,
                recorded: false,
                visible: false,
                timer: None,
            });
        if item.seedable && item.entry.bytes == bytes && item.completed_files == completed_files {
            for stage in &mut cached_stages {
                stage.seedable = true;
            }
        } else {
            item.seedable = false;
        }
        let stages_changed = item.cached_stages != cached_stages;
        let changed = item.visible || stages_changed;
        entry.status = if item.entry.bytes == bytes && item.completed_files == completed_files {
            item.entry.status
        } else {
            CleanupStatus::Pending
        };
        entry.bytes = bytes;
        entry.ended_at = item.entry.ended_at;
        resolve_entry_layer_end(&mut entry, &cached_stages);
        item.entry = entry;
        item.completed_files = completed_files;
        item.cached_stages = cached_stages;
        item.active += 1;
        item.timer = None;
        item.visible = false;
        if let Some(previous) = previous
            .filter(|previous| previous.recorded && previous.entry.room_id != item.entry.room_id)
        {
            if let Err(error) = self.0.save(&state) {
                state.items.insert(model_fp.clone(), previous);
                return Err(error.into());
            }
        }
        drop(state);
        if stages_changed {
            self.0.notify_inventory();
        }
        if changed {
            (self.0.on_change)();
        }
        Ok(ActiveGuard {
            cache: self.clone(),
            model_fp,
        })
    }

    fn mark_inactive(&self, model_fp: &str) {
        let mut state = self.0.state.lock().unwrap();
        let Some(item) = state.items.get_mut(model_fp) else {
            return;
        };
        item.active -= 1;
        if item.active != 0 {
            return;
        }
        item.entry.ended_at = now();
        let stages_changed = match self.0.refresh(item) {
            Ok(changed) => changed,
            Err(error) => {
                tracing::warn!(%error, "could not refresh custom cache entry");
                false
            }
        };
        resolve_entry_layer_end(&mut item.entry, &item.cached_stages);
        self.schedule(&mut state, model_fp);
        if let Err(error) = self.0.save(&state) {
            tracing::warn!(%error, "could not persist custom cache");
        }
        drop(state);
        if stages_changed {
            self.0.notify_inventory();
            (self.0.on_change)();
        }
    }

    pub(crate) fn set_room(&self, room_id: Option<String>) {
        let mut state = self.0.state.lock().unwrap();
        if state.room_known && state.room_id == room_id {
            return;
        }
        state.room_known = true;
        state.room_id = room_id;
        let mut changed = false;
        let room_id = state.room_id.clone();
        for item in state.items.values_mut() {
            if room_id.as_deref() == Some(&item.entry.room_id) {
                changed |= item.visible;
                item.visible = false;
                item.timer = None;
            }
        }
        let fingerprints: Vec<_> = state.items.keys().cloned().collect();
        for fingerprint in fingerprints {
            self.schedule(&mut state, &fingerprint);
        }
        drop(state);
        if changed {
            (self.0.on_change)();
        }
    }

    fn schedule(&self, state: &mut State, model_fp: &str) {
        let item = state.items.get_mut(model_fp).unwrap();
        if !state.room_known
            || item.active != 0
            || item.visible
            || item.timer.is_some()
            || state.room_id.as_deref() == Some(&item.entry.room_id)
        {
            return;
        }
        state.generation = state.generation.wrapping_add(1);
        let token = state.generation;
        item.timer = Some(token);
        let cache = Arc::downgrade(&self.0);
        let model_fp = model_fp.to_owned();
        let deadline = tokio::time::Instant::now() + self.0.grace;
        self.0.runtime.as_ref().expect("cache timer needs a runtime").spawn(async move {
            tokio::time::sleep_until(deadline).await;
            if let Some(cache) = cache.upgrade() {
                let _ =
                    tokio::task::spawn_blocking(move || Self(cache).expire(&model_fp, token)).await;
            }
        });
    }

    fn expire(&self, model_fp: &str, token: u64) {
        let mut state = self.0.state.lock().unwrap();
        let room_id = state.room_id.clone();
        let Some(item) = state.items.get_mut(model_fp) else {
            return;
        };
        if item.timer != Some(token)
            || item.active != 0
            || room_id.as_deref() == Some(&item.entry.room_id)
        {
            return;
        }
        item.timer = None;
        let stages_changed = match self.0.refresh(item) {
            Ok(changed) => changed,
            Err(error) => {
                tracing::warn!(%error, "could not refresh custom cache entry");
                return;
            }
        };
        if item.completed_files.is_empty() {
            state.items.remove(model_fp);
        } else {
            item.recorded = true;
            item.visible = true;
        }
        if let Err(error) = self.0.save(&state) {
            tracing::warn!(%error, "could not persist custom cache");
        }
        drop(state);
        if stages_changed {
            self.0.notify_inventory();
        }
        (self.0.on_change)();
    }

    fn resolve(state: &State, fingerprint: &str) -> Result<String, CleanError> {
        if !(is_hex(fingerprint, 64) || is_hex(fingerprint, 16)) {
            return Err(CleanError::InvalidFingerprint);
        }
        let fingerprint = fingerprint.to_ascii_lowercase();
        let mut matches = state
            .items
            .keys()
            .filter(|key| key.starts_with(&fingerprint));
        let found = matches.next().ok_or(CleanError::NotFound)?;
        if matches.next().is_some() {
            return Err(CleanError::AmbiguousFingerprint);
        }
        Ok(found.clone())
    }

    pub(crate) fn entries(&self) -> Vec<CustomCacheView> {
        self.0
            .state
            .lock()
            .unwrap()
            .items
            .values()
            .filter(|item| item.active != 0 || item.recorded || item.entry.bytes > 0)
            .map(CustomCacheView::from)
            .collect()
    }

    /// Look up whether a cached model is complete (seedable) by exact 64-hex
    /// fingerprint or unique 16-hex prefix.
    pub(crate) fn is_complete(&self, model_fp: &str) -> Option<bool> {
        let state = self.0.state.lock().unwrap();
        let key = Self::resolve(&state, model_fp).ok()?;
        state.items.get(&key).map(|item| item.seedable)
    }

    pub fn inventory_rx(&self) -> tokio::sync::watch::Receiver<u64> {
        self.0.inventory_generation.subscribe()
    }

    pub(crate) fn set_seedable(&self, model_fp: &str, seedable: bool) {
        let mut state = self.0.state.lock().unwrap();
        let key = model_fp.to_ascii_lowercase();
        let changed = if let Some(item) = state.items.get_mut(&key) {
            if item.seedable != seedable {
                item.seedable = seedable;
                for stage in &mut item.cached_stages {
                    stage.seedable = seedable;
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        drop(state);
        if changed {
            self.0.notify_inventory();
            (self.0.on_change)();
        }
    }

    pub fn cached_stages_for_inventory(&self) -> Vec<CachedCustomStage> {
        let state = self.0.state.lock().unwrap();
        let mut stages: Vec<CachedCustomStage> = state
            .items
            .values()
            .flat_map(|item| item.cached_stages.iter().cloned())
            .collect();
        stages.sort_by(|left, right| {
            (
                &left.weights_sha256,
                left.layer_start,
                left.layer_end,
                left.is_head,
                left.is_tail,
                left.include_mtp,
                &left.commit_sha,
                &left.header_sha256,
                left.has_ple,
            )
                .cmp(&(
                    &right.weights_sha256,
                    right.layer_start,
                    right.layer_end,
                    right.is_head,
                    right.is_tail,
                    right.include_mtp,
                    &right.commit_sha,
                    &right.header_sha256,
                    right.has_ple,
                ))
        });
        stages.dedup();
        stages.truncate(MAX_CACHED_CUSTOM_STAGES);
        stages
    }

    #[cfg(test)]
    pub(crate) fn empty_for_test(models_dir: &Path) -> Self {
        Self(Arc::new(Inner {
            state: Mutex::new(State::default()),
            cleanup_file: models_dir.join("pending-cleanup.json"),
            custom_dir: models_dir.join("custom"),
            grace: Duration::from_millis(50),
            on_change: Box::new(|| {}),
            inventory_generation: tokio::sync::watch::channel(0).0,
            runtime: tokio::runtime::Handle::try_current().ok(),
        }))
    }

    pub(crate) async fn clean(
        &self,
        action: &str,
        model_fp: Option<&str>,
    ) -> Result<CleanResult, CleanError> {
        match action {
            "list" => Ok(CleanResult { entries: self.entries(), ..Default::default() }),
            "keep" => self.keep(model_fp),
            "delete" => self.delete(model_fp).await,
            _ => Err(CleanError::InvalidAction),
        }
    }

    fn keep(&self, model_fp: Option<&str>) -> Result<CleanResult, CleanError> {
        let mut state = self.0.state.lock().unwrap();
        let target = model_fp.map(|fp| Self::resolve(&state, fp)).transpose()?;
        if target
            .as_ref()
            .is_some_and(|fp| state.items[fp].active != 0)
        {
            return Err(CleanError::StageActive);
        }
        let mut updates = Vec::new();
        let mut stages_changed = false;
        for (fp, item) in &state.items {
            if item.active == 0
                && (item.recorded || target.is_some())
                && item.entry.status == CleanupStatus::Pending
                && target.as_ref().is_none_or(|target| target == fp)
            {
                let mut updated = item.clone();
                stages_changed |= self.0.refresh(&mut updated)?;
                if updated.completed_files.is_empty() && !updated.recorded {
                    return Err(CleanError::NotFound);
                }
                updated.entry.status = CleanupStatus::Kept;
                updated.recorded = true;
                updated.timer = None;
                updates.push((fp.clone(), updated, item.clone()));
            }
        }
        let entries = updates
            .iter()
            .map(|(_, item, _)| CustomCacheView::from(item))
            .collect();
        state.items.extend(
            updates
                .iter()
                .map(|(fp, updated, _)| (fp.clone(), updated.clone())),
        );
        if let Err(error) = self.0.save(&state) {
            state
                .items
                .extend(updates.into_iter().map(|(fp, _, previous)| (fp, previous)));
            return Err(error.into());
        }
        drop(state);
        if stages_changed {
            self.0.notify_inventory();
        }
        (self.0.on_change)();
        Ok(CleanResult {
            entries,
            ..Default::default()
        })
    }

    async fn delete(&self, model_fp: Option<&str>) -> Result<CleanResult, CleanError> {
        let (result, renamed, stages_changed) = self.rename_for_delete(model_fp)?;
        if stages_changed {
            self.0.notify_inventory();
        }
        if !result.deleted_fps.is_empty() {
            (self.0.on_change)();
        }
        if !renamed.is_empty() {
            tokio::task::spawn_blocking(move || {
                for (_, target) in renamed {
                    fs::remove_dir_all(&target)?;
                    sync_directory(target.parent().unwrap());
                }
                Ok::<_, io::Error>(())
            })
            .await
            .map_err(io::Error::other)??;
        }
        Ok(result)
    }

    // Two-phase delete: rename to `.deleting-*` under lock (rollback on failure), then `remove_dir_all` unlocked.
    fn rename_for_delete(
        &self,
        model_fp: Option<&str>,
    ) -> Result<(CleanResult, Vec<(PathBuf, PathBuf)>, bool), CleanError> {
        let mut state = self.0.state.lock().unwrap();
        let target = model_fp.map(|fp| Self::resolve(&state, fp)).transpose()?;
        let mut result = CleanResult::default();
        let mut plan = Vec::new();
        for (fp, item) in &state.items {
            if target.as_ref().is_some_and(|target| target != fp) {
                continue;
            }
            if item.active != 0 {
                if target.is_some() {
                    return Err(CleanError::StageActive);
                }
                result.skipped_active.push(fp.clone());
                continue;
            }
            if !item.recorded && target.is_none() {
                continue;
            }
            let prefix = &fp[..16];
            if state
                .items
                .keys()
                .any(|key| key != fp && key.starts_with(prefix))
            {
                return Err(CleanError::AmbiguousFingerprint);
            }
            let dir = self.0.custom_dir.join(prefix);
            directory_exists(&self.0.custom_dir)?;
            if directory_exists(&dir)? {
                let stages = read_stage_sidecars(&dir).map_err(io::Error::other)?;
                if stages.iter().any(|(_, stage)| stage.model_fp != *fp) {
                    return Err(CleanError::AmbiguousFingerprint);
                }
                let (bytes, _) = directory_inventory(&dir, &stages)?;
                result.freed_bytes = result.freed_bytes.saturating_add(bytes);
                let deleted = self
                    .0
                    .custom_dir
                    .join(format!(".deleting-{:032x}", rand::random::<u128>()));
                plan.push((dir, deleted));
            }
            result.deleted_fps.push(fp.clone());
        }
        for (index, (dir, deleted)) in plan.iter().enumerate() {
            if let Err(error) = fs::rename(dir, deleted) {
                Self::restore_deleted(&plan[..index]);
                return Err(error.into());
            }
        }
        if !plan.is_empty() {
            sync_directory(&self.0.custom_dir);
        }
        let removed: Vec<_> = result
            .deleted_fps
            .iter()
            .filter_map(|fp| state.items.remove_entry(fp))
            .collect();
        let stages_changed = removed.iter().any(|(_, item)| !item.cached_stages.is_empty());
        if let Err(error) = self.0.save(&state) {
            state.items.extend(removed);
            Self::restore_deleted(&plan);
            return Err(error.into());
        }
        Ok((result, plan, stages_changed))
    }

    fn restore_deleted(renamed: &[(PathBuf, PathBuf)]) {
        for (dir, deleted) in renamed.iter().rev() {
            if let Err(error) = fs::rename(deleted, dir) {
                tracing::error!(path = %dir.display(), %error, "could not restore custom cache directory");
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct DiskReservations {
    reserved: Arc<Mutex<ReservedBytes>>,
}

#[derive(Default)]
struct ReservedBytes {
    standard: u64,
    custom: u64,
}

pub(crate) struct ReservationGuard {
    reserved: Arc<Mutex<ReservedBytes>>,
    standard: bool,
    remaining: u64,
}

impl DiskReservations {
    pub(crate) fn reserved_bytes(&self) -> u64 {
        let reserved = self.reserved.lock().unwrap();
        reserved.standard + reserved.custom
    }

    #[cfg(test)]
    pub(crate) fn reserved_for_standard(&self) -> u64 {
        self.reserved.lock().unwrap().custom
    }

    #[cfg(test)]
    pub(crate) fn reserve_standard(
        &self,
        bytes: u64,
        available: impl FnOnce() -> io::Result<u64>,
    ) -> io::Result<Option<ReservationGuard>> {
        self.reserve(bytes, available, true)
    }

    pub(crate) fn reserve_custom(
        &self,
        bytes: u64,
        available: impl FnOnce() -> io::Result<u64>,
    ) -> io::Result<Option<ReservationGuard>> {
        self.reserve(bytes, available, false)
    }

    fn reserve(
        &self,
        bytes: u64,
        available: impl FnOnce() -> io::Result<u64>,
        standard: bool,
    ) -> io::Result<Option<ReservationGuard>> {
        let mut reserved = self.reserved.lock().unwrap();
        let available_bytes = available()?;
        // Keep the free-space snapshot and the reservation update ordered with completed writes.
        if (reserved.standard + reserved.custom)
            .checked_add(bytes)
            .is_none_or(|total| total > available_bytes)
        {
            return Ok(None);
        }
        if standard {
            reserved.standard += bytes;
        } else {
            reserved.custom += bytes;
        }
        Ok(Some(ReservationGuard {
            reserved: self.reserved.clone(),
            standard,
            remaining: bytes,
        }))
    }
}

impl ReservationGuard {
    pub(crate) fn shrink_by(&mut self, written: u64) {
        let released = written.min(self.remaining);
        if released == 0 {
            return;
        }
        let mut reserved = self.reserved.lock().unwrap();
        if self.standard {
            reserved.standard -= released;
        } else {
            reserved.custom -= released;
        }
        self.remaining -= released;
    }
}

impl Drop for ReservationGuard {
    fn drop(&mut self) {
        self.shrink_by(self.remaining);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const GRACE: Duration = Duration::from_millis(50);

    struct TestCache {
        root: PathBuf,
        data: PathBuf,
        models: PathBuf,
        dir: PathBuf,
        fp: String,
        changes: Arc<AtomicUsize>,
    }

    impl TestCache {
        fn new() -> Self {
            let root =
                std::env::temp_dir().join(format!("custom-cache-{:016x}", rand::random::<u64>()));
            let data = root.join("data");
            let models = root.join("models");
            let fp = "0123456789abcdef".repeat(4);
            let dir = models.join("custom").join(&fp[..16]);
            fs::create_dir_all(&dir).unwrap();
            Self {
                root,
                data,
                models,
                dir,
                fp,
                changes: Arc::new(AtomicUsize::new(0)),
            }
        }

        async fn open(&self) -> CustomCache {
            let changes = self.changes.clone();
            CustomCache::open(&self.data, &self.models, GRACE, move || {
                changes.fetch_add(1, Ordering::Relaxed);
            })
            .await
            .unwrap()
        }

        fn stage(&self, end: u32) -> (PathBuf, StageSidecar) {
            let path = self
                .dir
                .join(stage_cache_filename(0, end, true, false, false));
            fs::write(&path, "completed weights").unwrap();
            let stamp = FileStamp::read(&fs::metadata(&path).unwrap()).unwrap();
            let stage = StageSidecar {
                report: RecomposeReport {
                    tensor_bytes: 0,
                    output_bytes: 17,
                    output_sha256: "f".repeat(64),
                    tensor_sha256: BTreeMap::new(),
                    bytes_downloaded: 17,
                    range_requests: 1,
                    n_layer: 20,
                    architecture: "qwen4exp".into(),
                },
                model_fp: self.fp.clone(),
                model_id: "custom-model".into(),
                repo: "owner/repo".into(),
                room_id: "room-one".into(),
                commit_sha: "a".repeat(40),
                header_sha256: "b".repeat(64),
                layer_start: 0,
                layer_end: end,
                is_head: true,
                is_tail: false,
                include_mtp: false,
                file_stamp: stamp,
                split_count: None,
                ple_file: None,
                mtp_file: None,
            };
            stage.save(&path).unwrap();
            (path, stage)
        }

        fn cleanup(&self) -> CleanupFile {
            read_json(&self.data.join("pending-cleanup.json"))
                .unwrap()
                .unwrap()
        }
    }

    impl Drop for TestCache {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    async fn pending(cache: &CustomCache) -> CustomCacheEntry {
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if let Some(entry) = cache.pending_entries().pop() {
                    return entry;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn matching_room_suppresses_prompt_until_grace_after_departure() {
        let disk = TestCache::new();
        let cache = disk.open().await;
        cache.set_room(Some("room-one".into()));
        let (file, sidecar) = disk.stage(18);
        let sidecars = read_stage_sidecars(&disk.dir).unwrap();
        assert_eq!(sidecars[0].1.model_fp, disk.fp);
        assert!(is_hex(&sidecars[0].1.model_fp, 64));
        drop(cache.mark_active((&sidecar).into()).unwrap());
        tokio::time::sleep(GRACE * 2).await;
        assert!(cache.pending_entries().is_empty());
        cache.set_room(Some("room-two".into()));
        assert!(cache.pending_entries().is_empty());
        let entry = pending(&cache).await;
        assert!(file.is_file());
        assert_eq!(entry.model_fp, disk.fp);
        assert_eq!(entry.room_id, "room-one");
        assert!(entry.bytes > 17);
        let cleanup = disk.cleanup();
        assert_eq!(cleanup.version, 1);
        assert_eq!(cleanup.entries[0].status, CleanupStatus::Pending);
        assert_eq!(cleanup.entries[0].bytes, entry.bytes);
        assert!(disk.changes.load(Ordering::Relaxed) > 0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for path in [
                file.with_extension("json"),
                disk.data.join("pending-cleanup.json"),
            ] {
                assert_eq!(
                    fs::metadata(path).unwrap().permissions().mode() & 0o777,
                    0o600
                );
            }
        }
    }

    #[tokio::test]
    async fn active_guard_cancels_grace_and_serializes_with_delete() {
        let disk = TestCache::new();
        let (file, stage) = disk.stage(18);
        let cache = disk.open().await;
        cache.set_room(None);
        let first = cache.mark_active((&stage).into()).unwrap();
        let second = cache.mark_active((&stage).into()).unwrap();
        drop(first);
        tokio::time::sleep(GRACE * 2).await;
        assert!(cache.pending_entries().is_empty());
        assert!(matches!(
            cache.clean("delete", Some(&disk.fp)).await,
            Err(CleanError::StageActive)
        ));
        let all = cache.clean("delete", None).await.unwrap();
        assert_eq!(all.skipped_active, [disk.fp.clone()]);
        assert!(file.is_file());
        drop(second);
        pending(&cache).await;
        let kept = cache.clean("keep", None).await.unwrap();
        assert_eq!(kept.entries[0].entry.status, CleanupStatus::Kept);
        assert_eq!(disk.cleanup().entries[0].status, CleanupStatus::Kept);
        assert!(cache.pending_entries().is_empty());
        assert!(file.is_file());
        let active = cache.mark_active((&stage).into()).unwrap();
        assert!(matches!(
            cache.clean("delete", Some(&disk.fp[..16])).await,
            Err(CleanError::StageActive)
        ));
        drop(active);
        let result = cache.clean("delete", Some(&disk.fp[..16])).await.unwrap();
        assert_eq!(result.deleted_fps, [disk.fp.clone()]);
        assert!(result.freed_bytes > 17);
        assert!(!disk.dir.exists());
        assert!(disk.cleanup().entries.is_empty());
        assert_eq!(fs::read_dir(disk.models.join("custom")).unwrap().count(), 0);
        assert!(matches!(
            cache.clean("delete", Some("not a fingerprint")).await,
            Err(CleanError::InvalidFingerprint)
        ));
    }

    #[tokio::test]
    async fn explicit_delete_is_allowed_after_release_before_grace_expires() {
        let disk = TestCache::new();
        let (file, stage) = disk.stage(18);
        let cache = disk.open().await;
        cache.set_room(None);
        let guard = cache.mark_active((&stage).into()).unwrap();
        assert!(matches!(
            cache.clean("delete", Some(&disk.fp)).await,
            Err(CleanError::StageActive)
        ));
        drop(guard);
        let result = cache.clean("delete", Some(&disk.fp)).await.unwrap();
        assert_eq!(result.deleted_fps, [disk.fp.clone()]);
        assert!(!file.exists());
        tokio::time::sleep(GRACE * 2).await;
        assert!(cache.pending_entries().is_empty());
    }

    #[tokio::test]
    async fn startup_reconciles_orphans_and_removes_only_interrupted_work() {
        let disk = TestCache::new();
        let (file, _) = disk.stage(18);
        let temp = disk.dir.join("other.gguf.agent.part");
        fs::write(&temp, "interrupted download").unwrap();
        let deleting = disk.models.join("custom/.deleting-interrupted");
        fs::create_dir(&deleting).unwrap();
        fs::write(deleting.join("old.gguf"), "explicitly deleted").unwrap();
        let unknown = disk.dir.join("standalone.gguf");
        fs::write(&unknown, "completed without sidecar").unwrap();
        let cache = disk.open().await;
        assert!(!temp.exists());
        assert!(!deleting.exists());
        assert!(file.is_file() && unknown.is_file());
        tokio::time::sleep(GRACE * 2).await;
        assert!(cache.pending_entries().is_empty());
        cache.set_room(Some("room-one".into()));
        tokio::time::sleep(GRACE * 2).await;
        assert!(cache.pending_entries().is_empty());
        cache.set_room(None);
        let original = pending(&cache).await;
        drop(cache);
        fs::write(&unknown, "longer completed weights without sidecar").unwrap();
        let cache = disk.open().await;
        assert!(cache.pending_entries().is_empty());
        assert!(disk.cleanup().entries[0].bytes > original.bytes);
        assert!(file.is_file() && unknown.is_file());
        drop(cache);
        fs::remove_dir_all(&disk.dir).unwrap();
        let _cache = disk.open().await;
        assert!(disk.cleanup().entries.is_empty());
    }

    #[tokio::test]
    async fn explicit_keep_records_an_unlisted_pending_entry_once_inactive() {
        let disk = TestCache::new();
        let (_, sidecar) = disk.stage(18);
        let cache = disk.open().await;
        assert!(cache.pending_entries().is_empty());
        let guard = cache.mark_active(CustomCacheEntry::from(&sidecar)).unwrap();
        let list = cache.clean("list", None).await.unwrap();
        assert!(list.entries[0].active && !list.entries[0].recorded);
        assert!(matches!(
            cache.clean("keep", Some(&disk.fp)).await,
            Err(CleanError::StageActive)
        ));
        drop(guard);

        let kept = cache.clean("keep", Some(&disk.fp[..16])).await.unwrap();
        assert!(!kept.entries[0].active && kept.entries[0].recorded);
        assert_eq!(kept.entries[0].entry.status, CleanupStatus::Kept);
        assert_eq!(disk.cleanup().entries[0].status, CleanupStatus::Kept);
        drop(cache);
        let restarted = disk.open().await;
        assert_eq!(restarted.entries()[0].entry.status, CleanupStatus::Kept);
    }

    #[tokio::test]
    async fn kept_entries_survive_restart_but_changed_completed_files_prompt_again() {
        let disk = TestCache::new();
        disk.stage(18);
        fs::write(disk.dir.join("extra.gguf"), "weights").unwrap();
        let cache = disk.open().await;
        cache.set_room(None);
        let entry = pending(&cache).await;
        cache.clean("keep", Some(&disk.fp)).await.unwrap();
        drop(cache);
        let cache = disk.open().await;
        cache.set_room(None);
        tokio::time::sleep(GRACE * 2).await;
        assert!(cache.pending_entries().is_empty());
        assert_eq!(
            cache.clean("list", None).await.unwrap().entries[0]
                .entry
                .status,
            CleanupStatus::Kept
        );
        drop(cache);
        fs::rename(disk.dir.join("extra.gguf"), disk.dir.join("other.gguf")).unwrap();
        let cache = disk.open().await;
        cache.set_room(None);
        assert_eq!(pending(&cache).await.bytes, entry.bytes);
        assert!(disk.dir.join("other.gguf").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_fingerprint_aliases_and_directory_symlinks() {
        use std::os::unix::fs::symlink;

        let disk = TestCache::new();
        disk.stage(18);
        let cache = disk.open().await;
        cache.set_room(None);
        pending(&cache).await;
        let custom = disk.models.join("custom");
        let outside = disk.root.join("outside");
        fs::rename(&disk.dir, &outside).unwrap();
        symlink(&outside, &disk.dir).unwrap();
        assert!(matches!(
            cache.clean("delete", Some(&disk.fp)).await,
            Err(CleanError::Io(_))
        ));
        assert!(outside.join("stage_0_18_h.gguf").exists());
        fs::remove_file(&disk.dir).unwrap();
        fs::rename(&outside, &disk.dir).unwrap();
        fs::rename(&custom, &outside).unwrap();
        symlink(&outside, &custom).unwrap();
        assert!(matches!(
            cache.clean("delete", Some(&disk.fp)).await,
            Err(CleanError::Io(_))
        ));
        assert!(outside
            .join(&disk.fp[..16])
            .join("stage_0_18_h.gguf")
            .exists());
        assert!(matches!(
            cache.clean("delete", Some(&"g".repeat(64))).await,
            Err(CleanError::InvalidFingerprint)
        ));
    }

    #[test]
    fn reservations_share_a_limit_and_release_through_guards() {
        let reservations = DiskReservations::default();
        let mut standard = reservations
            .reserve_standard(200, || Ok(500))
            .unwrap()
            .unwrap();
        let mut custom = reservations
            .reserve_custom(300, || Ok(500))
            .unwrap()
            .unwrap();
        assert_eq!(reservations.reserved_bytes(), 500);
        assert_eq!(reservations.reserved_for_standard(), 300);
        assert!(reservations
            .reserve_custom(1, || Ok(500))
            .unwrap()
            .is_none());
        assert!(reservations
            .reserve_standard(1, || Ok(500))
            .unwrap()
            .is_none());
        standard.shrink_by(150);
        custom.shrink_by(50);
        assert_eq!(reservations.reserved_bytes(), 300);
        assert_eq!(reservations.reserved_for_standard(), 250);
        // Charging the writes to free disk space gives the same amount of uncommitted space.
        assert!(reservations
            .reserve_custom(1, || Ok(300))
            .unwrap()
            .is_none());
        drop(standard);
        assert_eq!(reservations.reserved_bytes(), 250);
        drop(custom);
        assert_eq!(reservations.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn cached_stages_inventory_tracks_ple_deletions_sorting_and_cap() {
        let disk = TestCache::new();
        let ple_path = disk.dir.join("ple.gguf");
        fs::write(&ple_path, "ple-bytes").unwrap();
        let ple_stamp = FileStamp::read(&fs::metadata(&ple_path).unwrap()).unwrap();
        let (head_path, mut head) = disk.stage(18);
        head.ple_file = Some(FileSidecar {
            local_name: "ple.gguf".into(),
            size: 9,
            sha256: "e".repeat(64),
            file_stamp: ple_stamp,
        });
        head.save(&head_path).unwrap();

        let tail_path = disk
            .dir
            .join(stage_cache_filename(18, 20, false, true, false));
        fs::write(&tail_path, "tail weights").unwrap();
        let mut tail = head.clone();
        tail.layer_start = 18;
        tail.layer_end = 20;
        tail.is_head = false;
        tail.is_tail = true;
        tail.ple_file = None;
        tail.file_stamp = FileStamp::read(&fs::metadata(&tail_path).unwrap()).unwrap();
        tail.report.output_bytes = 12;
        tail.save(&tail_path).unwrap();

        let cache = disk.open().await;
        let expected_sha = hex::decode(&disk.fp).unwrap();
        assert_eq!(
            cache.cached_stages_for_inventory(),
            vec![
                CachedCustomStage {
                    weights_sha256: expected_sha.clone(),
                    layer_start: 0,
                    layer_end: 18,
                    is_head: true,
                    is_tail: false,
                    has_ple: true,
                    commit_sha: "a".repeat(40),
                    header_sha256: "b".repeat(64),
                    include_mtp: false,
                    seedable: false,
                },
                CachedCustomStage {
                    weights_sha256: expected_sha.clone(),
                    layer_start: 18,
                    layer_end: 20,
                    is_head: false,
                    is_tail: true,
                    has_ple: false,
                    commit_sha: "a".repeat(40),
                    header_sha256: "b".repeat(64),
                    include_mtp: false,
                    seedable: false,
                },
            ]
        );

        // Removing or truncating the PLE file on disk must clear has_ple on refresh/open.
        fs::remove_file(&ple_path).unwrap();
        let reopened = disk.open().await;
        let stages = reopened.cached_stages_for_inventory();
        assert_eq!(stages.len(), 2);
        assert!(!stages[0].has_ple);

        // Wrong PLE size also reports has_ple = false.
        fs::write(&ple_path, "short").unwrap();
        let reopened = disk.open().await;
        assert!(!reopened.cached_stages_for_inventory()[0].has_ple);

        // Truncating a cached stage .gguf omits it from cached_stages_for_inventory.
        fs::write(&tail_path, "short").unwrap();
        let reopened = disk.open().await;
        assert_eq!(reopened.cached_stages_for_inventory().len(), 1);
        assert_eq!(reopened.cached_stages_for_inventory()[0].layer_start, 0);

        // Deleting the entry clears it from cached_stages_for_inventory and bumps inventory_rx.
        let inv_rx = reopened.inventory_rx();
        let deleted = reopened.clean("delete", Some(&disk.fp)).await.unwrap();
        assert_eq!(deleted.deleted_fps, [disk.fp.as_str()]);
        assert!(reopened.cached_stages_for_inventory().is_empty());
        assert!(inv_rx.has_changed().unwrap());

        // Inventory list is capped at MAX_CACHED_CUSTOM_STAGES entries.
        let cap_disk = TestCache::new();
        for start in 0..(MAX_CACHED_CUSTOM_STAGES as u32 + 5) {
            let end = start + 1;
            let path = cap_disk
                .dir
                .join(stage_cache_filename(start, end, false, false, false));
            fs::write(&path, "weights").unwrap();
            let mut stage = head.clone();
            stage.model_fp = cap_disk.fp.clone();
            stage.layer_start = start;
            stage.layer_end = end;
            stage.is_head = false;
            stage.is_tail = false;
            stage.ple_file = None;
            stage.file_stamp = FileStamp::read(&fs::metadata(&path).unwrap()).unwrap();
            stage.report.output_bytes = 7;
            stage.save(&path).unwrap();
        }
        let capped = cap_disk.open().await;
        let list = capped.cached_stages_for_inventory();
        assert_eq!(list.len(), MAX_CACHED_CUSTOM_STAGES);
        assert_eq!(list.first().unwrap().layer_start, 0);
        assert_eq!(
            list.last().unwrap().layer_start,
            (MAX_CACHED_CUSTOM_STAGES - 1) as u32
        );
    }

    #[tokio::test]
    async fn cached_stages_inventory_reports_plain_and_fused_tail_distinctly() {
        let disk = TestCache::new();
        let (head_path, base) = disk.stage(18);
        fs::remove_file(&head_path).unwrap();
        fs::remove_file(head_path.with_extension("json")).unwrap();
        let write_tail = |include_mtp: bool, content: &str| {
            let path = disk
                .dir
                .join(stage_cache_filename(18, 20, false, true, include_mtp));
            fs::write(&path, content).unwrap();
            let mut tail = base.clone();
            tail.layer_start = 18;
            tail.layer_end = 20;
            tail.is_head = false;
            tail.is_tail = true;
            tail.include_mtp = include_mtp;
            tail.file_stamp = FileStamp::read(&fs::metadata(&path).unwrap()).unwrap();
            tail.report.output_bytes = content.len() as u64;
            tail.save(&path).unwrap();
            path
        };

        let plain_path = write_tail(false, "plain tail weights");
        let fused_path = write_tail(true, "fused tail weights with draft block");
        let cache = disk.open().await;
        let expected_sha = hex::decode(&disk.fp).unwrap();
        let expected = |include_mtp| CachedCustomStage {
            weights_sha256: expected_sha.clone(),
            layer_start: 18,
            layer_end: 20,
            is_head: false,
            is_tail: true,
            has_ple: false,
            commit_sha: "a".repeat(40),
            header_sha256: "b".repeat(64),
            include_mtp,
            seedable: false,
        };
        assert_eq!(
            cache.cached_stages_for_inventory(),
            vec![expected(false), expected(true)]
        );
        assert!(plain_path.is_file() && fused_path.is_file());

        // Removing the fused tail leaves only the plain tail in the inventory.
        fs::remove_file(&fused_path).unwrap();
        let reopened = disk.open().await;
        assert_eq!(reopened.cached_stages_for_inventory(), vec![expected(false)]);
    }

    #[tokio::test]
    async fn cache_view_and_is_complete_reflect_seedable_state() {
        let disk = TestCache::new();
        disk.stage(18);
        let cache = disk.open().await;

        assert_eq!(cache.is_complete(&disk.fp), Some(false));
        assert_eq!(cache.is_complete(&disk.fp[..16]), Some(false));
        assert_eq!(cache.is_complete(&"e".repeat(64)), None);
        assert_eq!(cache.is_complete("bad"), None);

        let list = cache.clean("list", None).await.unwrap();
        let json = serde_json::to_value(&list.entries).unwrap();
        assert_eq!(json[0]["complete"], false);
        assert_eq!(json[0]["cached_stages"], 1);

        cache.set_seedable(&disk.fp, true);
        assert_eq!(cache.is_complete(&disk.fp), Some(true));
        assert_eq!(cache.is_complete(&disk.fp[..16].to_ascii_uppercase()), Some(true));

        let list = cache.clean("list", None).await.unwrap();
        let json = serde_json::to_value(&list.entries).unwrap();
        assert_eq!(json[0]["complete"], true);
        assert_eq!(json[0]["cached_stages"], 1);
    }

    #[tokio::test]
    async fn startup_preserves_paired_partial_resume_and_purges_orphans() {
        let disk = TestCache::new();
        let (stage_path, _) = disk.stage(18);
        let paired_part = disk.dir.join("paired.gguf.agent.part");
        let paired_resume = disk.dir.join("paired.gguf.agent.part.resume");
        let orphan_part = disk.dir.join("orphan.gguf.agent.part");
        let orphan_resume = disk.dir.join("orphan_resume.gguf.agent.part.resume");
        fs::write(&paired_part, "partial weights").unwrap();
        fs::write(&paired_resume, "{}").unwrap();
        fs::write(&orphan_part, "orphan partial").unwrap();
        fs::write(&orphan_resume, "{}").unwrap();

        let cache = disk.open().await;
        assert!(paired_part.is_file());
        assert!(paired_resume.is_file());
        assert!(!orphan_part.exists());
        assert!(!orphan_resume.exists());

        // Neither .agent.part nor .agent.part.resume should be counted in cache inventory.
        let stage_sidecar_bytes = fs::metadata(stage_path.with_extension("json")).unwrap().len();
        let expected_bytes = fs::metadata(&stage_path).unwrap().len() + stage_sidecar_bytes;
        let list = cache.clean("list", None).await.unwrap();
        assert_eq!(list.entries[0].entry.bytes, expected_bytes);
    }

    #[tokio::test]
    async fn set_layer_end_updates_entry_and_ignores_zero() {
        let disk = TestCache::new();
        let cache = disk.open().await;
        let entry = CustomCacheEntry {
            model_fp: disk.fp.clone(),
            model_id: "tail-model".into(),
            repo: "owner/repo".into(),
            room_id: "room-tail".into(),
            layer_start: 23,
            layer_end: 0,
            bytes: 0,
            ended_at: 0,
            status: CleanupStatus::Pending,
        };
        let guard = cache.mark_active(entry).unwrap();
        assert_eq!(cache.entries()[0].entry.layer_end, 0);

        let before = disk.changes.load(Ordering::Relaxed);
        guard.set_layer_end(0);
        assert_eq!(cache.entries()[0].entry.layer_end, 0);
        assert_eq!(disk.changes.load(Ordering::Relaxed), before);

        guard.set_layer_end(40);
        assert_eq!(cache.entries()[0].entry.layer_end, 40);
        assert!(disk.changes.load(Ordering::Relaxed) > before);

        guard.set_layer_end(0);
        assert_eq!(cache.entries()[0].entry.layer_end, 40);
    }

    #[tokio::test]
    async fn layer_end_zero_backfills_from_cached_stages_on_mark_active_inactive_and_reconcile() {
        let disk = TestCache::new();
        let write_tail_stage = |start: u32, end: u32, is_head: bool, is_tail: bool| {
            let path = disk
                .dir
                .join(stage_cache_filename(start, end, is_head, is_tail, false));
            fs::write(&path, "tail weights").unwrap();
            let stage = StageSidecar {
                report: RecomposeReport {
                    tensor_bytes: 0,
                    output_bytes: 12,
                    output_sha256: "f".repeat(64),
                    tensor_sha256: BTreeMap::new(),
                    bytes_downloaded: 12,
                    range_requests: 1,
                    n_layer: 40,
                    architecture: "qwen4exp".into(),
                },
                model_fp: disk.fp.clone(),
                model_id: "custom-model".into(),
                repo: "owner/repo".into(),
                room_id: "room-one".into(),
                commit_sha: "a".repeat(40),
                header_sha256: "b".repeat(64),
                layer_start: start,
                layer_end: end,
                is_head,
                is_tail,
                include_mtp: false,
                file_stamp: FileStamp::read(&fs::metadata(&path).unwrap()).unwrap(),
                split_count: None,
                ple_file: None,
                mtp_file: None,
            };
            stage.save(&path).unwrap();
            stage
        };

        // Exact layer_start match (23..40) preferred over another stage with layer_end > 23 (0..30).
        write_tail_stage(0, 30, true, false);
        let tail = write_tail_stage(23, 40, false, true);

        // 1. reconcile: legacy cleanup.json entry with layer_end == 0 is backfilled and saved.
        fs::create_dir_all(&disk.data).unwrap();
        write_json(
            &disk.data.join("pending-cleanup.json"),
            &CleanupFile {
                version: 1,
                entries: vec![CustomCacheEntry {
                    model_fp: disk.fp.clone(),
                    model_id: tail.model_id.clone(),
                    repo: tail.repo.clone(),
                    room_id: tail.room_id.clone(),
                    layer_start: 23,
                    layer_end: 0,
                    bytes: 0,
                    ended_at: 1,
                    status: CleanupStatus::Pending,
                }],
                completed_files: BTreeMap::new(),
            },
        )
        .unwrap();
        let cache = disk.open().await;
        assert_eq!(cache.entries()[0].entry.layer_end, 40);
        assert_eq!(disk.cleanup().entries[0].layer_end, 40);

        // 2. mark_active: entry initialized with layer_end == 0 is backfilled from sidecars.
        let guard = cache
            .mark_active(CustomCacheEntry {
                model_fp: disk.fp.clone(),
                model_id: tail.model_id.clone(),
                repo: tail.repo.clone(),
                room_id: tail.room_id.clone(),
                layer_start: 23,
                layer_end: 0,
                bytes: 0,
                ended_at: 0,
                status: CleanupStatus::Pending,
            })
            .unwrap();
        assert_eq!(cache.entries()[0].entry.layer_end, 40);

        // 3. mark_inactive: if entry still had layer_end == 0 before drop, it backfills before save.
        {
            let mut state = cache.0.state.lock().unwrap();
            state.items.get_mut(&disk.fp).unwrap().entry.layer_end = 0;
        }
        drop(guard);
        assert_eq!(cache.entries()[0].entry.layer_end, 40);
        assert_eq!(disk.cleanup().entries[0].layer_end, 40);

        // 4. fallback: when no stage has matching layer_start, pick any stage with layer_end > start.
        let fallback_disk = TestCache::new();
        let mut fallback_stage = tail.clone();
        let path = fallback_disk
            .dir
            .join(stage_cache_filename(10, 52, false, true, false));
        fs::write(&path, "tail weights").unwrap();
        fallback_stage.model_fp = fallback_disk.fp.clone();
        fallback_stage.layer_start = 10;
        fallback_stage.layer_end = 52;
        fallback_stage.file_stamp = FileStamp::read(&fs::metadata(&path).unwrap()).unwrap();
        fallback_stage.save(&path).unwrap();
        let fallback_cache = fallback_disk.open().await;
        let _guard = fallback_cache
            .mark_active(CustomCacheEntry {
                model_fp: fallback_disk.fp.clone(),
                model_id: "custom-model".into(),
                repo: "owner/repo".into(),
                room_id: "room-one".into(),
                layer_start: 23,
                layer_end: 0,
                bytes: 0,
                ended_at: 0,
                status: CleanupStatus::Pending,
            })
            .unwrap();
        assert_eq!(fallback_cache.entries()[0].entry.layer_end, 52);
    }
}
