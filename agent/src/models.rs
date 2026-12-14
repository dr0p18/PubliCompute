use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, Metadata, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex},
    time::Duration,
};

use anyhow::{ensure, Context, Result};
use publicompute_proto::common::ModelRef;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const GIB: u64 = 1 << 30;
const RESERVE: u64 = 512 << 20;
const MAX_STATE_BYTES: u64 = 16 << 10;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRole {
    Trunk,
    HeadShard,
    TailMtp,
}

impl FileRole {
    fn as_str(self) -> &'static str {
        match self {
            Self::Trunk => "trunk",
            Self::HeadShard => "head_shard",
            Self::TailMtp => "tail_mtp",
        }
    }
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelFile {
    pub role: FileRole,
    pub file: String,
    pub url: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub id: String,
    pub quant: String,
    pub files: Vec<ModelFile>,
}

pub static MANIFEST: LazyLock<Vec<Model>> = LazyLock::new(|| {
    parse_manifest(include_str!("../models.json"))
        .unwrap_or_else(|err| panic!("invalid embedded model manifest: {err:#}"))
});

fn parse_manifest(json: &str) -> Result<Vec<Model>> {
    let models: Vec<Model> = serde_json::from_str(json)?;
    let mut names = HashSet::new();
    for model in &models {
        ensure!(model.files.iter().any(|f| f.role == FileRole::Trunk), "model {} needs at least one trunk file", model.id);
        ensure!(model.files.iter().filter(|f| f.role == FileRole::TailMtp).count() <= 1, "model {} has multiple tail_mtp files", model.id);
        let mut total = 0u64;
        for file in &model.files {
            let name = file.file.as_str();
            ensure!(
                !matches!(name, "" | "." | ".." | "verified.json")
                    && !name.contains(['/', '\\', ':', '\0'])
                    && !name.ends_with(".agent.part"),
                "model {} has invalid file name {name:?}",
                model.id
            );
            ensure!(names.insert(name), "model {} has duplicate file name {name:?}", model.id);
            ensure!(
                file.sha256.len() == 64 && file.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "model {} file {name:?} needs a 64-digit hexadecimal SHA-256",
                model.id
            );
            total = total.checked_add(file.bytes).with_context(|| format!("model {} total file size overflows", model.id))?;
        }
    }
    Ok(models)
}

/// Fingerprint of a weight set: SHA-256 of the lines "<role> <lowercase sha256>\n" with the files sorted by name
/// (byte order), so the manifest order does not matter.
pub fn weights_sha256<'a>(files: impl IntoIterator<Item = (&'a str, FileRole, &'a str)>) -> [u8; 32] {
    let mut files: Vec<_> = files.into_iter().collect();
    files.sort_by_key(|(name, ..)| *name);
    let mut hash = Sha256::new();
    for (_, role, sha256) in files {
        hash.update(role.as_str());
        hash.update(b" ");
        hash.update(sha256.to_ascii_lowercase());
        hash.update(b"\n");
    }
    hash.finalize().into()
}

pub fn find(id: &str, quant: Option<&str>) -> Option<&'static Model> {
    MANIFEST.iter().find(|m| m.id == id && quant.is_none_or(|q| q == m.quant))
}

pub fn find_by_sha256(id: &str, quant: Option<&str>, sha256: &str) -> Option<&'static Model> {
    MANIFEST.iter().find(|m| m.id == id && quant.is_none_or(|q| q == m.quant) && m.weights_sha256().eq_ignore_ascii_case(sha256))
}

pub fn select(id: &str, quant: Option<&str>, sha256: Option<&str>) -> Option<&'static Model> {
    match sha256 {
        Some(sha256) => find_by_sha256(id, quant, sha256),
        None => find(id, quant),
    }
}

/// Return the entry for an ID and quantization only when there is no other weight set to choose from.
pub fn find_unique<'a>(manifest: &'a [Model], id: &str, quant: &str) -> Option<&'a Model> {
    let mut entries = manifest.iter().filter(|m| m.id == id && m.quant == quant);
    entries.next().filter(|_| entries.next().is_none())
}

impl Model {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.bytes).sum()
    }

    pub fn primary_file(&self) -> &ModelFile {
        self.files.iter().find(|f| f.role == FileRole::Trunk).expect("model needs a trunk file")
    }

    pub fn weights_sha256(&self) -> String {
        hex::encode(self.weights_sha256_bytes())
    }

    fn weights_sha256_bytes(&self) -> [u8; 32] {
        weights_sha256(self.files.iter().map(|f| (f.file.as_str(), f.role, f.sha256.as_str())))
    }

    pub fn reference(&self) -> ModelRef {
        ModelRef {
            model_id: self.id.clone(),
            quantization: self.quant.clone(),
            weights_sha256: self.weights_sha256_bytes().to_vec(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelPaths {
    pub model: PathBuf,
    pub trunk_shards: Vec<PathBuf>,
    pub head_shards: Vec<PathBuf>,
    pub tail_mtp: Option<PathBuf>,
}

impl ModelPaths {
    pub fn single(model: PathBuf) -> Self {
        Self { model, trunk_shards: Vec::new(), head_shards: Vec::new(), tail_mtp: None }
    }

    pub fn size_bytes(&self) -> u64 {
        std::iter::once(&self.model)
            .chain(&self.trunk_shards)
            .chain(&self.head_shards)
            .chain(&self.tail_mtp)
            .filter_map(|path| file_size(path).ok().flatten())
            .sum()
    }
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ActiveModel {
    #[serde(flatten)]
    pub model: crate::contribution::ModelSelection,
    // Apply a completed switch only if no later preference replaced it.
    #[serde(default)]
    pub use_revision: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub(crate) struct FileStamp {
    bytes: u64,
    mtime_ns: i128,
    inode: u64,
    device: u64,
    ctime_ns: i128,
}

impl FileStamp {
    #[cfg(unix)]
    pub(crate) fn read(meta: &Metadata) -> Result<Self> {
        use std::os::unix::fs::MetadataExt;
        Ok(Self {
            bytes: meta.len(),
            mtime_ns: i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec()),
            inode: meta.ino(),
            device: meta.dev(),
            ctime_ns: i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
        })
    }

    #[cfg(not(unix))]
    pub(crate) fn read(meta: &Metadata) -> Result<Self> {
        Ok(Self {
            bytes: meta.len(),
            mtime_ns: meta.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_nanos() as i128,
            inode: 0,
            device: 0,
            ctime_ns: 0,
        })
    }
}

#[derive(Debug, Deserialize, Serialize)]
struct Verified {
    file: String,
    stamp: FileStamp,
    sha256: String,
}

pub struct Store {
    data_dir: PathBuf,
    pub worker: tokio::sync::Mutex<()>,
    cache: Mutex<()>,
    rejected: Mutex<HashMap<String, FileStamp>>,
    // Partials whose hash matched, keyed by file name: they are renamed only while their stamp is unchanged.
    checked: Mutex<HashMap<String, FileStamp>>,
    #[cfg(test)]
    space_checker: Option<std::sync::Arc<dyn crate::gguf_partial::SpaceChecker>>,
}

impl Store {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            data_dir: data_dir.into(),
            worker: Default::default(),
            cache: Default::default(),
            rejected: Default::default(),
            checked: Default::default(),
            #[cfg(test)]
            space_checker: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_space_checker(
        mut self,
        checker: std::sync::Arc<dyn crate::gguf_partial::SpaceChecker>,
    ) -> Self {
        self.space_checker = Some(checker);
        self
    }

    fn dir(&self) -> PathBuf {
        self.data_dir.join("models")
    }

    pub fn file_path(&self, file: &ModelFile) -> PathBuf {
        self.dir().join(&file.file)
    }

    pub fn paths(&self, model: &Model) -> ModelPaths {
        let primary = model.primary_file();
        let mut paths = ModelPaths::single(self.file_path(primary));
        for file in &model.files {
            match file.role {
                FileRole::Trunk if std::ptr::eq(file, primary) => {}
                FileRole::Trunk => paths.trunk_shards.push(self.file_path(file)),
                FileRole::HeadShard => paths.head_shards.push(self.file_path(file)),
                FileRole::TailMtp => paths.tail_mtp = Some(self.file_path(file)),
            }
        }
        paths
    }

    pub fn model_at(&self, path: &Path) -> Option<&'static Model> {
        let model = MANIFEST.iter().find(|m| path.file_name().is_some_and(|name| name == m.primary_file().file.as_str()))?;
        if self.file_path(model.primary_file()) == path {
            return Some(model);
        }
        let parent = path.parent()?.canonicalize().ok()?;
        (parent == self.dir().canonicalize().ok()?).then_some(model)
    }

    pub fn file_partial(&self, file: &ModelFile) -> PathBuf {
        self.dir().join(format!("{}.agent.part", file.file))
    }

    fn check_dir(&self) -> Result<()> {
        let dir = self.dir();
        let metadata = fs::symlink_metadata(&dir).with_context(|| format!("read {}", dir.display()))?;
        ensure!(metadata.is_dir(), "expected a model directory at {}", dir.display());
        Ok(())
    }

    pub fn prepare(&self) -> Result<()> {
        match fs::create_dir(self.dir()) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => self.check_dir(),
            Err(e) => Err(e).context("create model directory"),
        }
    }

    pub fn installed(&self, model: &Model) -> Result<bool> {
        if let Err(err) = self.check_dir() {
            if err.downcast_ref::<io::Error>().is_some_and(|err| err.kind() == io::ErrorKind::NotFound) {
                return Ok(false);
            }
            return Err(err);
        }
        Ok(model.files.iter().all(|file| self.verify_file(file, &|| true).is_ok()))
    }

    pub fn download_size(&self, model: &Model) -> Result<Option<u64>> {
        self.check_dir()?;
        let mut total = None;
        for file in &model.files {
            // Read the partial first so a concurrent promotion is visible at the destination.
            let partial = file_size(&self.file_partial(file));
            if let Some(bytes) = self.download_size_after_partial(file, partial)? {
                *total.get_or_insert(0) += bytes;
            }
        }
        Ok(total)
    }

    fn download_size_after_partial(&self, file: &ModelFile, partial: Result<Option<u64>>) -> Result<Option<u64>> {
        if self.file_download_candidate(file)? {
            return Ok(None);
        }
        Ok(Some(file.bytes - partial?.filter(|n| *n <= file.bytes).unwrap_or(0)))
    }

    fn file_download_candidate(&self, file: &ModelFile) -> Result<bool> {
        let Some(meta) = download_destination(&self.file_path(file))? else {
            return Ok(false);
        };
        if meta.len() != file.bytes {
            return Ok(false);
        }
        let stamp = FileStamp::read(&meta)?;
        Ok(self.rejected.lock().unwrap().get(&file.file) != Some(&stamp))
    }

    pub fn space(&self, missing: u64) -> Result<()> {
        self.check_download_space(missing, 0)
    }

    pub(crate) fn free_disk_space(&self) -> Result<u64> {
        use crate::gguf_partial::{DiskSpace, SpaceChecker};

        self.check_dir()?;
        #[cfg(test)]
        if let Some(checker) = &self.space_checker {
            return checker
                .available_bytes(&self.dir())
                .context("check free model disk space");
        }
        DiskSpace.available_bytes(&self.dir()).context("check free model disk space")
    }

    pub fn check_download_space(&self, missing: u64, reserved: u64) -> Result<()> {
        check_space(missing, self.free_disk_space()?.saturating_sub(reserved))
    }

    pub fn reserve_download_space(
        &self, missing: u64, reservations: &crate::custom_cache::DiskReservations,
    ) -> Result<crate::custom_cache::ReservationGuard> {
        let mut available = 0;
        reservations
            .reserve_standard(missing, || {
                available = self.free_disk_space().map_err(std::io::Error::other)?;
                Ok(available.saturating_sub(RESERVE))
            })?
            .with_context(|| {
                format!(
                    "insufficient free disk space (need {:.1} GiB, have {:.1} GiB)",
                    gib(missing.saturating_add(RESERVE)),
                    gib(available.saturating_sub(reservations.reserved_bytes()))
                )
            })
    }

    pub fn active(&self, accept: impl FnOnce(&Model, &ActiveModel) -> bool) -> Result<Option<(&'static Model, ActiveModel)>> {
        let Some(active): Option<ActiveModel> = read_json(&self.data_dir.join("active-model.json"), false)? else {
            return Ok(None);
        };
        let Some(model) = active.model.manifest_entry() else {
            return Ok(None);
        };
        if !accept(model, &active) {
            return Ok(None);
        }
        self.verify(model, || true)?;
        Ok(Some((model, active)))
    }

    pub fn save_active(&self, model: &Model, use_revision: Option<u64>) -> Result<()> {
        ensure!(self.installed(model)?, "the verified model files are no longer available");
        write_json(
            &self.data_dir.join("active-model.json"),
            &ActiveModel {
                model: model.into(),
                use_revision,
            },
        )
    }

    fn verified(&self) -> Vec<Verified> {
        read_json(&self.dir().join("verified.json"), true)
            .ok()
            .flatten()
            .unwrap_or_default()
    }

    fn remember(&self, file: &ModelFile, stamp: FileStamp) {
        let _cache = self.cache.lock().unwrap();
        let mut entries = self.verified();
        entries.retain(|v| v.file != file.file);
        entries.push(Verified {
            file: file.file.clone(),
            stamp,
            sha256: file.sha256.to_ascii_lowercase(),
        });
        if let Err(e) = write_json(&self.dir().join("verified.json"), &entries) {
            tracing::warn!(error = %e, "could not save the verified model cache");
        }
    }

    pub fn verify(&self, model: &Model, current: impl Fn() -> bool) -> Result<()> {
        self.check_dir()?;
        for file in &model.files {
            self.verify_file(file, &current)?;
        }
        Ok(())
    }

    pub fn verify_file(&self, entry: &ModelFile, current: &impl Fn() -> bool) -> Result<()> {
        let mut file = open_file(&self.file_path(entry), false)?;
        let stamp = FileStamp::read(&file.metadata()?)?;
        ensure!(stamp.bytes == entry.bytes, "incorrect model size for {}", entry.file);
        ensure!(
            self.rejected.lock().unwrap().get(&entry.file) != Some(&stamp),
            "SHA-256 mismatch for {}",
            entry.file
        );
        #[cfg(unix)]
        if self
            .verified()
            .iter()
            .any(|v| v.file == entry.file && v.sha256.eq_ignore_ascii_case(&entry.sha256) && v.stamp == stamp)
        {
            return Ok(());
        }
        if !verify_hash(&mut file, entry, &stamp, current)? {
            self.rejected.lock().unwrap().insert(entry.file.clone(), stamp);
            anyhow::bail!("SHA-256 mismatch for {}", entry.file);
        }
        self.remember(entry, stamp);
        Ok(())
    }

    // Bytes still to download for a file: its size minus the usable part of its partial.
    pub fn missing_bytes(&self, file: &ModelFile) -> Result<u64> {
        let partial = file_size(&self.file_partial(file))?.filter(|n| *n <= file.bytes).unwrap_or(0);
        Ok(file.bytes - partial)
    }

    // Verify the size and hash of a complete partial without installing it. A corrupt partial is removed.
    pub fn check_partial(&self, entry: &ModelFile, current: impl Fn() -> bool) -> Result<()> {
        self.check_dir()?;
        let partial = self.file_partial(entry);
        let mut file = open_file(&partial, false)?;
        let stamp = FileStamp::read(&file.metadata()?)?;
        ensure!(stamp.bytes == entry.bytes, "incomplete model download");
        if self.checked.lock().unwrap().get(&entry.file) == Some(&stamp) {
            return Ok(());
        }
        let valid = verify_hash(&mut file, entry, &stamp, &current)?;
        ensure!(
            stamp == FileStamp::read(&fs::symlink_metadata(&partial)?)?,
            "partial model file was replaced during verification"
        );
        if !valid {
            fs::remove_file(&partial)?;
            anyhow::bail!("SHA-256 mismatch for {}", entry.file);
        }
        self.checked.lock().unwrap().insert(entry.file.clone(), stamp);
        Ok(())
    }

    // Rename partials that passed `check_partial` into place. Nothing is renamed unless all of them are
    // still unchanged, so a cancelled or failed download never installs part of a set. A rename that fails
    // halfway leaves an incomplete installation, which `installed()` refuses, so the missing files are
    // downloaded again.
    pub fn promote_checked(&self, entries: &[&ModelFile], current: impl Fn() -> bool) -> Result<()> {
        self.check_dir()?;
        for entry in entries {
            let stamp = FileStamp::read(&fs::symlink_metadata(self.file_partial(entry))?)?;
            ensure!(
                self.checked.lock().unwrap().get(&entry.file) == Some(&stamp),
                "partial model file changed after verification"
            );
            download_destination(&self.file_path(entry))?;
        }
        ensure!(current(), "model request replaced");
        for entry in entries {
            let dest = self.file_path(entry);
            fs::rename(self.file_partial(entry), &dest).context("install verified weights")?;
            self.checked.lock().unwrap().remove(&entry.file);
            self.remember(entry, FileStamp::read(&fs::symlink_metadata(&dest)?)?);
        }
        File::open(self.dir())?.sync_all()?;
        Ok(())
    }
}

// A verified partial can replace a symlink by rename without opening its target.
fn download_destination(path: &Path) -> Result<Option<Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.is_file() => Ok(Some(m)),
        Ok(m) if m.is_symlink() => Ok(None),
        Ok(_) => anyhow::bail!("expected a regular file at {}", path.display()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("read {}", path.display())),
    }
}

fn verify_hash(file: &mut File, entry: &ModelFile, stamp: &FileStamp, current: impl Fn() -> bool) -> Result<bool> {
    let mut hash = Sha256::new();
    let mut buf = vec![0; 1024 * 1024];
    loop {
        ensure!(current(), "model request replaced");
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    ensure!(
        *stamp == FileStamp::read(&file.metadata()?)?,
        "model file changed during verification"
    );
    Ok(hex::encode(hash.finalize()).eq_ignore_ascii_case(&entry.sha256))
}

fn check_space(missing: u64, available: u64) -> Result<()> {
    let required = missing.saturating_add(RESERVE);
    ensure!(
        available >= required,
        "insufficient free disk space (need {:.1} GiB, have {:.1} GiB)",
        gib(required),
        gib(available)
    );
    Ok(())
}

pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

fn file_size(path: &Path) -> Result<Option<u64>> {
    match fs::symlink_metadata(path) {
        Ok(m) => {
            ensure!(m.is_file(), "expected a regular file at {}", path.display());
            Ok(Some(m.len()))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("read {}", path.display())),
    }
}

pub fn open_file(path: &Path, write: bool) -> Result<File> {
    let mut options = OpenOptions::new();
    options.read(true).write(write).create(write);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).mode(0o600);
    }
    let file = options.open(path).with_context(|| format!("open {}", path.display()))?;
    let meta = file.metadata()?;
    ensure!(meta.is_file(), "expected a regular file at {}", path.display());
    #[cfg(unix)]
    if write {
        use std::os::unix::fs::MetadataExt;
        ensure!(meta.nlink() == 1, "model partial has multiple links");
    }
    Ok(file)
}

fn read_json<T: DeserializeOwned>(path: &Path, private: bool) -> Result<Option<T>> {
    if file_size(path)?.is_none() {
        return Ok(None);
    }
    let file = open_file(path, false)?;
    #[cfg(unix)]
    if private {
        use std::os::unix::fs::MetadataExt;
        let meta = file.metadata()?;
        ensure!(
            meta.mode() & 0o7777 == 0o600 && meta.nlink() == 1 && meta.uid() == rustix::process::geteuid().as_raw(),
            "untrusted model cache"
        );
    }
    #[cfg(not(unix))]
    let _ = private;
    let mut bytes = Vec::new();
    file.take(MAX_STATE_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= MAX_STATE_BYTES, "model state file is too large");
    serde_json::from_slice(&bytes)
        .map(Some)
        .with_context(|| format!("read {}", path.display()))
}

fn write_json(path: &Path, data: &impl Serialize) -> Result<()> {
    let parent = path.parent().context("model state has no parent directory")?;
    let tmp = parent.join(format!(".model-state-{:016x}.tmp", rand::random::<u64>()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&tmp)?;
    let result = (|| -> Result<()> {
        serde_json::to_writer(&mut file, data)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        fs::rename(&tmp, path)?;
        // A sync failure after rename cannot roll the selection back.
        if let Err(e) = File::open(parent).and_then(|dir| dir.sync_all()) {
            tracing::warn!(path = %path.display(), error = %e, "could not sync the model state directory");
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result.with_context(|| format!("save {}", path.display()))
}

pub fn download_client() -> Result<reqwest::Client> {
    let roots = rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    Ok(download_client_builder(roots)?.build()?)
}

pub fn download_client_builder(roots: rustls::RootCertStore) -> Result<reqwest::ClientBuilder> {
    let tls =
        rustls::ClientConfig::builder_with_provider(std::sync::Arc::new(rustls::crypto::ring::default_provider()))
            .with_safe_default_protocol_versions()?
            .with_root_certificates(roots)
            .with_no_client_auth();
    Ok(reqwest::Client::builder()
        .tls_backend_preconfigured(tls)
        .https_only(true)
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            if !allowed_url(attempt.url()) || attempt.previous().len() > 10 {
                return attempt.error("model redirect not allowed");
            }
            attempt.follow()
        }))
        .no_gzip()
        .no_brotli()
        .no_deflate()
        .no_zstd()
        .connect_timeout(Duration::from_secs(15)))
}

pub fn allowed_url(url: &reqwest::Url) -> bool {
    url.scheme() == "https"
        && url.host_str().is_some_and(|host| {
            host == "huggingface.co" || host.ends_with(".huggingface.co") || host.ends_with(".hf.co")
        })
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use serde_json::Value;

    pub fn fixture_model(id: &str, bytes: &[u8]) -> Model {
        Model {
            id: id.into(),
            quant: "Q4".into(),
            files: vec![ModelFile {
                role: FileRole::Trunk,
                url: String::new(),
                bytes: bytes.len() as u64,
                sha256: hex::encode(Sha256::digest(bytes)),
                file: format!("{id}-Q4.gguf"),
            }],
        }
    }

    pub fn fixture_store(name: &str) -> std::sync::Arc<Store> {
        let dir = crate::stages::tests::tempdir(name);
        let store = std::sync::Arc::new(Store::new(&dir));
        store.prepare().unwrap();
        store
    }

    pub fn cached_weights(store: &Store, model: &Model) {
        for file in &model.files {
            let path = store.file_path(file);
            let weights = File::create(path).unwrap();
            weights.set_len(file.bytes).unwrap();
            store.remember(file, FileStamp::read(&weights.metadata().unwrap()).unwrap());
        }
    }

    pub fn partial_weights(store: &Store, model: &Model, missing: u64) {
        let primary = model.primary_file();
        for file in &model.files {
            let present = if std::ptr::eq(file, primary) { file.bytes - missing } else { file.bytes };
            File::create(store.file_partial(file)).unwrap().set_len(present).unwrap();
        }
    }

    fn two_file_model() -> Model {
        let mut model = fixture_model("weights", b"trunk");
        let mut head = fixture_model("head", b"table").files.remove(0);
        head.role = FileRole::HeadShard;
        model.files.push(head);
        model
    }

    #[test]
    fn manifest_downloads_are_valid() {
        assert_eq!(MANIFEST.len(), 1);
        let model = find("qwen4-35b-a3b", Some("Q4_K")).unwrap();
        assert_eq!(model.reference().weights_sha256.len(), 32);
        assert_eq!(model.total_bytes(), 33_985_027_136);
        // The catalog must declare the same fingerprint for this weight set.
        assert_eq!(model.weights_sha256(), "02543b06f55d3282240b2ccdbb4fd89111ca5bfa284948d02e060e252acf539d");
        assert_eq!(model.files.iter().map(|f| f.role).collect::<Vec<_>>(), [FileRole::Trunk, FileRole::Trunk, FileRole::Trunk, FileRole::TailMtp]);
        for file in &model.files {
            let url = reqwest::Url::parse(&file.url).unwrap();
            assert!(allowed_url(&url));
            let (_, path) = url.path().split_once("/resolve/").unwrap();
            let (commit, name) = path.split_once('/').unwrap();
            assert_eq!(hex::decode(commit).unwrap().len(), 20);
            assert_eq!(name.rsplit('/').next().unwrap(), file.file);
        }
    }

    #[test]
    fn weights_sha256_golden() {
        let mut model = fixture_model("golden", b"");
        model.files[0].sha256 = "A".repeat(64);
        model.files[0].file = "a.gguf".into();
        assert_eq!(model.weights_sha256(), "4a46150dafe7e145607d7ff11ce5a936579ab6ee8ccd8562ecf224ad09a2062d");

        for (role, name, digit) in [
            (FileRole::HeadShard, "b.gguf", "b"),
            (FileRole::Trunk, "c.gguf", "C"),
            (FileRole::TailMtp, "d.gguf", "d"),
        ] {
            let mut file = fixture_model(name, b"").files.remove(0);
            file.file = name.into();
            file.role = role;
            file.sha256 = digit.repeat(64);
            model.files.push(file);
        }
        model.files.swap(0, 1);
        // The manifest order does not change the fingerprint.
        assert_eq!(hex::encode(model.reference().weights_sha256), "c691250eca9ca97beaf4ac27ffcc9d1519a2a4b60336ce38caee28bb82a63e72");
    }

    #[test]
    fn parse_manifest_rejects_bad_file_sets() {
        use serde_json::json;
        let model = two_file_model();
        let row = json!({"id": model.id, "quant": model.quant, "files": model.files});
        let parse = |rows: Vec<Value>| parse_manifest(&json!(rows).to_string());
        assert_eq!(parse(vec![row.clone()]).unwrap()[0].files, model.files);

        let mut no_trunk = row.clone();
        no_trunk["files"][0]["role"] = json!("head_shard");
        let mut two_tails = row.clone();
        two_tails["files"][1]["role"] = json!("tail_mtp");
        two_tails["files"].as_array_mut().unwrap().push(json!({
            "role": "tail_mtp", "file": "other.gguf", "url": "", "bytes": 1, "sha256": "a".repeat(64)
        }));
        let mut duplicate = row.clone();
        duplicate["files"][1]["file"] = row["files"][0]["file"].clone();
        let mut role = row.clone();
        role["files"][0]["role"] = json!("unknown");
        for (bad, expected) in [
            (no_trunk, "needs at least one trunk"),
            (json!({"id":"empty","quant":"Q4","files":[]}), "needs at least one trunk"),
            (json!({"id":"old","quant":"Q4","file":"weights.gguf"}), "unknown field"),
            (two_tails, "multiple tail_mtp files"),
            (duplicate, "duplicate file name"),
            (role, "unknown variant"),
        ] {
            assert!(parse(vec![bad]).unwrap_err().to_string().contains(expected));
        }
        let mut other_model = row.clone();
        other_model["id"] = json!("other");
        assert!(parse(vec![row.clone(), other_model]).unwrap_err().to_string().contains("duplicate file name"));
        for name in ["", ".", "..", "../weights.gguf", "/weights.gguf", r"dir\weights.gguf", "verified.json", "weights.gguf.agent.part"] {
            let mut bad = row.clone();
            bad["files"][0]["file"] = json!(name);
            assert!(parse(vec![bad]).unwrap_err().to_string().contains("invalid file name"), "{name:?}");
        }
        for sha in ["a".repeat(63), "a".repeat(65), "g".repeat(64)] {
            let mut bad = row.clone();
            bad["files"][0]["sha256"] = json!(sha);
            assert!(parse(vec![bad]).unwrap_err().to_string().contains("64-digit hexadecimal SHA-256"));
        }
    }

    #[test]
    fn installed_requires_all_files_and_valid_hashes() {
        let store = fixture_store("installed-file-set");
        let model = two_file_model();
        let paths = store.paths(&model);
        let head = &paths.head_shards[0];
        fs::write(&paths.model, b"trunk").unwrap();
        assert!(!store.installed(&model).unwrap());
        fs::write(head, b"wrong").unwrap();
        assert!(!store.installed(&model).unwrap());
        fs::write(head, b"table").unwrap();
        assert!(store.installed(&model).unwrap());
        assert_eq!(paths.size_bytes(), model.total_bytes());
        fs::remove_dir_all(&store.data_dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn verification_cache_reuses_unchanged_files_after_restart() {
        use std::cell::Cell;
        let store = fixture_store("verified-file-set");
        let model = two_file_model();
        let paths = store.paths(&model);
        let head = &paths.head_shards[0];
        fs::write(&paths.model, b"trunk").unwrap();
        fs::write(head, b"table").unwrap();
        store.verify(&model, || true).unwrap();
        assert_eq!(store.verified().iter().map(|v| v.file.as_str()).collect::<Vec<_>>(),
            model.files.iter().map(|f| f.file.as_str()).collect::<Vec<_>>());

        let reopened = Store::new(&store.data_dir);
        reopened.verify(&model, || false).unwrap();
        let changed = fs::metadata(head).unwrap().modified().unwrap() - Duration::from_secs(2);
        File::open(head).unwrap().set_modified(changed).unwrap();
        let calls = Cell::new(0);
        reopened.verify(&model, || {
            calls.set(calls.get() + 1);
            true
        }).unwrap();
        assert_eq!(calls.get(), 2);
        reopened.verify(&model, || false).unwrap();
        fs::remove_dir_all(&store.data_dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn cache_is_invalidated_by_mtime_inode_or_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let store = fixture_store("verified-cache");
        let model = fixture_model("weights", b"abcdef");
        let path = store.file_path(model.primary_file());
        fs::write(&path, b"abcdef").unwrap();
        store.verify(&model, || true).unwrap();
        assert!(store.verify(&model, || false).is_ok());

        let changed = fs::metadata(&path).unwrap().modified().unwrap() - Duration::from_secs(2);
        File::open(&path).unwrap().set_modified(changed).unwrap();
        assert!(store.verify(&model, || false).is_err());
        store.verify(&model, || true).unwrap();

        let replacement = path.with_extension("replacement");
        fs::write(&replacement, b"xyzxyz").unwrap();
        File::open(&replacement).unwrap().set_modified(changed).unwrap();
        fs::rename(&replacement, &path).unwrap();
        assert!(store
            .verify(&model, || true)
            .unwrap_err()
            .to_string()
            .contains("SHA-256 mismatch"));

        fs::write(&path, b"abcdef").unwrap();
        store.verify(&model, || true).unwrap();
        let cache = store.dir().join("verified.json");
        fs::set_permissions(&cache, fs::Permissions::from_mode(0o640)).unwrap();
        assert!(store.verify(&model, || false).is_err());
        store.verify(&model, || true).unwrap();
        assert_eq!(fs::metadata(&cache).unwrap().permissions().mode() & 0o777, 0o600);
        fs::remove_dir_all(&store.data_dir).unwrap();
    }

    #[test]
    fn unique_lookup_rejects_ambiguous_variants() {
        let mut manifest = vec![fixture_model("a", b"first"), fixture_model("b", b"other")];
        assert_eq!(find_unique(&manifest, "a", "Q4").unwrap().files[0].sha256, manifest[0].files[0].sha256);
        assert!(find_unique(&manifest, "a", "Q8").is_none());
        assert!(find_unique(&manifest, "c", "Q4").is_none());
        manifest.push(fixture_model("a", b"second"));
        assert!(find_unique(&manifest, "a", "Q4").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn active_model_requires_manifest_and_verified_weights() {
        let store = fixture_store("active-model");
        let model = find("qwen4-35b-a3b", None).unwrap();
        let active = store.data_dir.join("active-model.json");
        assert!(store.active(|_, _| true).unwrap().is_none());

        fs::write(&active, b"{ broken").unwrap();
        assert!(store.active(|_, _| true).is_err());
        fs::write(&active, br#"{"id":"unknown","quant":"q"}"#).unwrap();
        assert!(store.active(|_, _| true).unwrap().is_none());

        cached_weights(&store, model);
        store.save_active(model, Some(42)).unwrap();
        let (restored, selection) = store.active(|_, _| true).unwrap().unwrap();
        assert_eq!(restored.id, model.id);
        assert_eq!(selection.use_revision, Some(42));
        File::options()
            .write(true)
            .open(store.file_path(model.primary_file()))
            .unwrap()
            .set_len(40)
            .unwrap();
        assert!(store.active(|_, _| false).unwrap().is_none());
        assert!(store.active(|_, _| true).unwrap_err().to_string().contains("incorrect model size"));
        fs::remove_dir_all(&store.data_dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn weight_paths_refuse_symlinks_and_partial_hard_links() {
        use std::os::unix::fs::symlink;
        let store = fixture_store("model-links");
        let model = two_file_model();
        fs::write(store.file_path(model.primary_file()), b"trunk").unwrap();
        let head = &model.files[1];
        let target = store.data_dir.join("target");
        fs::write(&target, b"table").unwrap();
        symlink(&target, store.file_path(head)).unwrap();
        assert!(!store.installed(&model).unwrap());
        assert!(store.verify(&model, || true).is_err());
        fs::hard_link(&target, store.file_partial(model.primary_file())).unwrap();
        assert!(open_file(&store.file_partial(model.primary_file()), true).is_err());
        fs::remove_dir_all(&store.data_dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn second_use_observes_a_final_file_when_promotion_removed_the_partial() {
        let store = fixture_store("model-promotion-race");
        let model = fixture_model("weights", b"weights");
        assert!(!store.file_download_candidate(model.primary_file()).unwrap());
        fs::write(store.file_partial(model.primary_file()), b"weights").unwrap();
        store.check_partial(model.primary_file(), || true).unwrap();
        store.promote_checked(&[model.primary_file()], || true).unwrap();
        let partial = file_size(&store.file_partial(model.primary_file()));
        assert_eq!(partial.as_ref().unwrap(), &None);
        assert_eq!(store.download_size_after_partial(model.primary_file(), partial).unwrap(), None);
        assert_eq!(store.download_size(&model).unwrap(), None);
    }

    #[cfg(unix)]
    #[test]
    fn promotion_installs_only_a_fully_checked_set() {
        let store = fixture_store("model-promote-set");
        let model = two_file_model();
        let [trunk, head] = [&model.files[0], &model.files[1]];
        fs::write(store.file_partial(trunk), b"trunk").unwrap();
        fs::write(store.file_partial(head), b"table").unwrap();
        store.check_partial(trunk, || true).unwrap();
        // The second partial was never checked, so nothing is renamed.
        assert!(store.promote_checked(&[trunk, head], || true).is_err());
        assert!(store.file_partial(trunk).exists() && !store.file_path(trunk).exists());
        // A cancelled request renames nothing either.
        store.check_partial(head, || true).unwrap();
        assert!(store.promote_checked(&[trunk, head], || false).is_err());
        assert!(!store.file_path(trunk).exists());
        // A partial modified after its check is refused.
        fs::write(store.file_partial(head), b"other").unwrap();
        assert!(store.promote_checked(&[trunk, head], || true).is_err());
        assert!(!store.file_path(trunk).exists());
        fs::write(store.file_partial(head), b"table").unwrap();
        store.check_partial(head, || true).unwrap();
        store.promote_checked(&[trunk, head], || true).unwrap();
        assert!(store.installed(&model).unwrap());
        assert!(!store.file_partial(trunk).exists() && !store.file_partial(head).exists());
        // A corrupt partial is removed and reported.
        fs::write(store.file_partial(trunk), b"wrong").unwrap();
        assert!(store.check_partial(trunk, || true).unwrap_err().to_string().contains("SHA-256 mismatch"));
        assert!(!store.file_partial(trunk).exists());
    }

    #[cfg(unix)]
    #[test]
    fn disk_reserve_is_added_to_the_missing_bytes() {
        assert!(check_space(GIB, GIB + RESERVE - 1)
            .unwrap_err()
            .to_string()
            .contains("insufficient free disk space"));
        assert!(check_space(GIB, GIB + RESERVE).is_ok());
    }
}
