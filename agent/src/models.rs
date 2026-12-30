//! Model file roles, SHA-256 weight fingerprinting, symlink-safe I/O, and HTTPS download policy.

use std::{
    fs::{self, File, Metadata, OpenOptions},
    io,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const GIB: u64 = 1 << 30;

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelPaths {
    pub model: PathBuf,
    pub trunk_shards: Vec<PathBuf>,
    pub head_shards: Vec<PathBuf>,
    pub tail_mtp: Option<PathBuf>,
}

impl ModelPaths {
    #[allow(dead_code)]
    pub fn single(model: PathBuf) -> Self {
        Self { model, trunk_shards: Vec::new(), head_shards: Vec::new(), tail_mtp: None }
    }

    #[allow(dead_code)]
    pub fn size_bytes(&self) -> u64 {
        std::iter::once(&self.model)
            .chain(&self.trunk_shards)
            .chain(&self.head_shards)
            .chain(&self.tail_mtp)
            .filter_map(|path| file_size(path).ok().flatten())
            .sum()
    }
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

#[allow(dead_code)]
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

// Reject symlinks/FIFOs/hard-links on write; create new files with mode 0600.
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
mod tests {
    use super::*;

    #[test]
    fn weights_sha256_golden() {
        let a = "A".repeat(64);
        assert_eq!(
            hex::encode(weights_sha256([("a.gguf", FileRole::Trunk, a.as_str())])),
            "4a46150dafe7e145607d7ff11ce5a936579ab6ee8ccd8562ecf224ad09a2062d"
        );

        let b = "b".repeat(64);
        let c = "C".repeat(64);
        let d = "d".repeat(64);
        let files = [
            ("b.gguf", FileRole::HeadShard, b.as_str()),
            ("a.gguf", FileRole::Trunk, a.as_str()),
            ("c.gguf", FileRole::Trunk, c.as_str()),
            ("d.gguf", FileRole::TailMtp, d.as_str()),
        ];
        // Input order does not change the fingerprint.
        assert_eq!(
            hex::encode(weights_sha256(files)),
            "c691250eca9ca97beaf4ac27ffcc9d1519a2a4b60336ce38caee28bb82a63e72"
        );
    }

    #[test]
    fn allowed_url_accepts_only_https_hf_hosts() {
        assert!(allowed_url(&reqwest::Url::parse("https://huggingface.co/a/b").unwrap()));
        assert!(allowed_url(&reqwest::Url::parse("https://cdn-lfs.huggingface.co/x").unwrap()));
        assert!(allowed_url(&reqwest::Url::parse("https://cas-bridge.xethub.hf.co/y").unwrap()));
        assert!(!allowed_url(&reqwest::Url::parse("http://huggingface.co/a/b").unwrap()));
        assert!(!allowed_url(&reqwest::Url::parse("https://example.com/a/b").unwrap()));
    }

    #[cfg(unix)]
    #[test]
    fn open_file_refuses_symlinks_and_write_hard_links() {
        use std::os::unix::fs::symlink;
        let dir = crate::stages::tests::tempdir("model-open-links");
        let target = dir.join("target");
        fs::write(&target, b"table").unwrap();
        let link = dir.join("link");
        symlink(&target, &link).unwrap();
        assert!(open_file(&link, false).is_err());
        let hard = dir.join("hard");
        fs::hard_link(&target, &hard).unwrap();
        assert!(open_file(&hard, true).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }
}
