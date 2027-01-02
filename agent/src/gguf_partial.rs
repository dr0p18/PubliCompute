//! Partial GGUF reader and slice-first stage recomposer.
//! Emits standalone 4 KiB-aligned slices for direct I/O streaming.

use std::{
    collections::{BTreeMap, HashSet},
    fmt,
    fs::{self, File, OpenOptions},
    future::Future,
    io::{self, BufReader, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    task::Poll,
    time::{Duration, SystemTime},
};

use publicompute_proto::{
    common::ModelRef,
    node::{CustomStageFile, CustomStageSource},
};
use reqwest::{header, StatusCode, Url};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::time::Instant;

use crate::{
    custom_cache,
    models::{self, FileRole, FileStamp},
};

const MAX_HEADER_BYTES: usize = 32 * 1024 * 1024;
const MAX_KV: usize = 4096;
const MAX_TENSORS: usize = 16384;
const MAX_SPLITS: usize = 64;
const MAX_KEY_LEN: usize = 256;
const MAX_STRING_LEN: usize = 4096;
const MAX_TEMPLATE_LEN: usize = 64 * 1024;
const MAX_TOK_ARRAY_LEN: usize = 1_000_000;
const GGML_MAX_NAME: usize = 64;
const DEFAULT_ALIGNMENT: u64 = 32;
/// 4 KiB alignment for `O_DIRECT`. Merkle roots hash raw tensor bytes, so header padding never changes them.
pub(crate) const RECOMPOSED_ALIGNMENT: u64 = 4096;
const DEFAULT_COALESCE_GAP: u64 = 2 * 1024 * 1024;
const DEFAULT_MAX_RANGE_BYTES: u64 = 128 * 1024 * 1024;
const DISK_RESERVE_BYTES: u64 = 512 * 1024 * 1024;
const FIRST_HEADER_BYTES: u64 = 128 * 1024;
const BUFFER_BYTES: usize = 64 * 1024;
const STALL_TIMEOUT: Duration = Duration::from_secs(60);
const NO_PROGRESS_TIMEOUT: Duration = Duration::from_secs(150);
const MAX_ATTEMPTS: u32 = 4;
/// Parallel Range requests per download: one stream rarely fills a WAN link to the CDN.
const DEFAULT_HTTP_RANGE_CONCURRENCY: usize = 4;
const MAX_HTTP_RANGE_CONCURRENCY: usize = 8;
const SYNC_BYTES: u64 = 64 * 1024 * 1024;
const CANCEL_POLL: Duration = Duration::from_millis(25);

const KV_U16: u32 = 2;
const KV_U32: u32 = 4;
const KV_I32: u32 = 5;
const KV_BOOL: u32 = 7;
const KV_STRING: u32 = 8;
const KV_ARRAY: u32 = 9;
const KV_SIZES: [usize; 13] = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];

#[derive(Debug)]
pub enum RecomposeError {
    InvalidGguf(String),
    InvalidStage(String),
    RemoteChanged,
    InsufficientSpace { required: u64, available: u64 },
    Http(String),
    Integrity(String),
    Cancelled,
    Io(io::Error),
}

impl fmt::Display for RecomposeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGguf(message) => write!(f, "invalid GGUF: {message}"),
            Self::InvalidStage(message) => write!(f, "invalid stage: {message}"),
            Self::RemoteChanged => f.write_str("remote model file changed"),
            Self::InsufficientSpace {
                required,
                available,
            } => {
                write!(
                    f,
                    "insufficient disk space (need {required} bytes, have {available})"
                )
            }
            Self::Http(message) => write!(f, "model download: {message}"),
            Self::Integrity(message) => write!(f, "integrity check failed: {message}"),
            Self::Cancelled => f.write_str("model download cancelled"),
            Self::Io(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for RecomposeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for RecomposeError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

fn is_enospc(error: &io::Error) -> bool {
    if error.kind() == io::ErrorKind::StorageFull {
        return true;
    }
    #[cfg(unix)]
    if error.raw_os_error() == Some(rustix::io::Errno::NOSPC.raw_os_error()) {
        return true;
    }
    false
}

fn map_enospc(
    error: RecomposeError,
    required: u64,
    space: &dyn SpaceChecker,
    dest: &Path,
) -> RecomposeError {
    match error {
        RecomposeError::Io(ref io_err) if is_enospc(io_err) => RecomposeError::InsufficientSpace {
            required,
            available: space.available_bytes(parent_dir(dest)).unwrap_or(0),
        },
        other => other,
    }
}

pub(crate) type Result<T> = std::result::Result<T, RecomposeError>;

fn check_cancelled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err(RecomposeError::Cancelled);
    }
    Ok(())
}

async fn wait_cancelled(cancel: &AtomicBool) {
    while !cancel.load(Ordering::Relaxed) {
        tokio::time::sleep(CANCEL_POLL).await;
    }
}

async fn until_cancelled<T>(cancel: &AtomicBool, work: impl Future<Output = T>) -> Result<T> {
    tokio::select! {
        biased;
        () = wait_cancelled(cancel) => Err(RecomposeError::Cancelled),
        result = work => Ok(result),
    }
}

pub struct DownloadProgress<'a> {
    pub cancel: &'a AtomicBool,
    pub on_progress: &'a mut (dyn FnMut(u64, u64) + Send),
    pub progress_offset: u64,
    pub extra_total_bytes: u64,
    last: Option<u64>,
    pub(crate) reservation: Option<custom_cache::ReservationGuard>,
}

impl<'a> DownloadProgress<'a> {
    pub fn new(
        cancel: &'a AtomicBool,
        on_progress: &'a mut (dyn FnMut(u64, u64) + Send),
        progress_offset: u64,
        extra_total_bytes: u64,
    ) -> Self {
        Self {
            cancel,
            on_progress,
            progress_offset,
            extra_total_bytes,
            last: None,
            reservation: None,
        }
    }

    pub(crate) fn next_phase(&mut self, extra_total_bytes: u64) {
        self.progress_offset = self
            .last
            .unwrap_or(self.progress_offset)
            .max(self.progress_offset);
        self.extra_total_bytes = extra_total_bytes;
    }

    fn wrote(&mut self, bytes: u64) {
        if let Some(reservation) = &mut self.reservation {
            reservation.shrink_by(bytes);
        }
    }

    pub fn report(&mut self, done: u64, total: u64) {
        let total = self
            .progress_offset
            .saturating_add(total)
            .saturating_add(self.extra_total_bytes);
        let done = self.progress_offset.saturating_add(done).min(total);
        if self.last.is_none_or(|last| done > last) {
            self.last = Some(done);
            (self.on_progress)(done, total);
        }
    }
}

pub(crate) async fn blocking_progress<T: Send + 'static>(
    progress: &mut DownloadProgress<'_>,
    total: u64,
    work: impl FnOnce(&AtomicBool, &mut dyn FnMut(u64)) -> Result<T> + Send + 'static,
) -> Result<T> {
    struct CancelOnDrop(Arc<AtomicBool>);
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    check_cancelled(progress.cancel)?;
    let cancel = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let worker_cancel = cancel.0.clone();
    let (tx, mut rx) = tokio::sync::watch::channel(0);
    let mut worker = tokio::task::spawn_blocking(move || {
        work(&worker_cancel, &mut |bytes| {
            tx.send_replace(bytes);
        })
    });
    let result = loop {
        tokio::select! {
            biased;
            () = wait_cancelled(progress.cancel), if !cancel.0.load(Ordering::Relaxed) => {
                cancel.0.store(true, Ordering::Relaxed);
            }
            result = &mut worker => break result.map_err(io::Error::other)?,
            Ok(()) = rx.changed() => progress.report(*rx.borrow_and_update(), total),
        }
    };
    check_cancelled(progress.cancel)?;
    if *rx.borrow() > 0 && rx.has_changed().unwrap_or(true) {
        progress.report(*rx.borrow(), total);
    }
    result
}

fn invalid(message: impl Into<String>) -> RecomposeError {
    RecomposeError::InvalidGguf(message.into())
}

fn http(message: impl Into<String>) -> RecomposeError {
    RecomposeError::Http(message.into())
}

pub fn tensor_nbytes(shape: &[u64], ggml_type: u32) -> Result<u64> {
    let (block, size): (u64, u64) = match ggml_type {
        0 | 26 => (1, 4),
        1 | 25 | 30 => (1, 2),
        2 | 20 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 | 21 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 | 35 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        22 => (256, 82),
        23 => (256, 136),
        24 | 43 => (1, 1),
        27 | 28 => (1, 8),
        29 => (256, 56),
        34 => (256, 54),
        39 => (32, 17),
        40 => (64, 36),
        41 => (128, 18),
        42 => (64, 18),
        _ => return Err(invalid(format!("unknown ggml type {ggml_type}"))),
    };
    if !(1..=4).contains(&shape.len()) || shape.contains(&0) || shape[0] % block != 0 {
        return Err(invalid(format!(
            "shape {shape:?} for ggml type {ggml_type}"
        )));
    }
    let size = shape[0]
        .checked_div(block)
        .and_then(|n| n.checked_mul(size));
    shape[1..]
        .iter()
        .fold(size, |size, dim| size.and_then(|n| n.checked_mul(*dim)))
        .ok_or_else(|| invalid("tensor size overflow"))
}

fn pad(n: u64, alignment: u64) -> Result<u64> {
    n.checked_add((alignment - n % alignment) % alignment)
        .ok_or_else(|| invalid("aligned offset overflow"))
}

#[derive(Debug)]
struct Kv {
    key: String,
    value_type: u32,
    payload: Range<usize>,
}

#[derive(Clone, Debug)]
struct Tensor {
    name: String,
    shape: Vec<u64>,
    ggml_type: u32,
    offset: u64,
    nbytes: u64,
    file_idx: usize,
}

#[derive(Debug)]
struct Header {
    version: u32,
    kvs: Vec<Kv>,
    tensors: Vec<Tensor>,
    alignment: u64,
    data_offset: u64,
    padded_end: u64,
    header_sha256: String,
}

impl Header {
    fn value<'a>(&self, bytes: &'a [u8], key: &str) -> Option<(u32, &'a [u8])> {
        self.kvs
            .iter()
            .find(|kv| kv.key == key)
            .map(|kv| (kv.value_type, &bytes[kv.payload.clone()]))
    }

    fn uint(&self, bytes: &[u8], key: &str, value_type: u32) -> Result<Option<u32>> {
        let Some((kind, raw)) = self.value(bytes, key) else {
            return Ok(None);
        };
        let value = match (value_type, kind) {
            (KV_U16, KV_U16) => Some(u16::from_le_bytes(raw.try_into().unwrap()).into()),
            (KV_U32, KV_U32) => Some(u32::from_le_bytes(raw.try_into().unwrap())),
            (KV_I32, KV_I32) => u32::try_from(i32::from_le_bytes(raw.try_into().unwrap())).ok(),
            _ => None,
        };
        value
            .map(Some)
            .ok_or_else(|| invalid(format!("invalid {key}")))
    }

    fn split_count(&self, bytes: &[u8]) -> Result<usize> {
        let count = self.uint(bytes, "split.count", KV_U16)?.unwrap_or(1) as usize;
        if !(1..=MAX_SPLITS).contains(&count) {
            return Err(invalid("split.count is out of bounds"));
        }
        Ok(count)
    }
}

struct HeaderReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> HeaderReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos + n;
        let data = self
            .bytes
            .get(self.pos..end)
            .ok_or(io::ErrorKind::UnexpectedEof)
            .map_err(io::Error::from)?;
        self.pos = end;
        Ok(data)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn count(&mut self, limit: usize, field: &str) -> Result<usize> {
        let count = self.u64()?;
        if count > limit as u64 {
            return Err(invalid(format!("{field} exceeds the limit of {limit}")));
        }
        Ok(count as usize)
    }

    fn string(&mut self, limit: usize, field: &str) -> Result<&'a str> {
        let len = self.count(limit, field)?;
        std::str::from_utf8(self.take(len)?)
            .map_err(|_| invalid(format!("invalid UTF-8 in {field}")))
    }

    fn value(&mut self, kind: u32, key: &str) -> Result<()> {
        let template =
            key == "tokenizer.chat_template" || key.starts_with("tokenizer.chat_template.");
        if template && kind != KV_STRING {
            return Err(invalid(format!("{key} must be a string")));
        }
        let (kind, count) = if kind == KV_ARRAY {
            let element = self.u32()?;
            if element == KV_ARRAY {
                return Err(invalid("nested metadata array"));
            }
            let limit = if key.starts_with("tokenizer.ggml.") {
                MAX_TOK_ARRAY_LEN
            } else {
                MAX_TENSORS
            };
            (element, self.count(limit, key)?)
        } else {
            (kind, 1)
        };
        if kind == KV_STRING {
            let limit = if template {
                MAX_TEMPLATE_LEN
            } else {
                MAX_STRING_LEN
            };
            for _ in 0..count {
                self.string(limit, key)?;
            }
        } else {
            let size = KV_SIZES
                .get(kind as usize)
                .ok_or_else(|| invalid(format!("unknown metadata type {kind}")))?;
            let data = self.take(size * count)?;
            if kind == KV_BOOL && data.iter().any(|&value| value > 1) {
                return Err(invalid(format!("invalid bool in {key}")));
            }
        }
        Ok(())
    }
}

fn parse_header(bytes: &[u8], file_size: u64, file_idx: usize) -> Result<Header> {
    let mut reader = HeaderReader { bytes, pos: 0 };
    if reader.take(4)? != b"GGUF" {
        return Err(invalid("missing GGUF magic"));
    }
    let version = reader.u32()?;
    if version == 2 << 24 || version == 3 << 24 {
        return Err(invalid("big-endian GGUF is unsupported"));
    }
    if !matches!(version, 2 | 3) {
        return Err(invalid(format!("unsupported GGUF version {version}")));
    }
    let nt = reader.count(MAX_TENSORS, "tensor count")?;
    let nk = reader.count(MAX_KV, "metadata count")?;
    let mut keys = HashSet::with_capacity(nk);
    let mut kvs = Vec::with_capacity(nk);
    let mut alignment = DEFAULT_ALIGNMENT;
    for _ in 0..nk {
        let key = reader.string(MAX_KEY_LEN, "metadata key")?;
        if key.is_empty() || key.contains('\0') || !keys.insert(key) {
            return Err(invalid(format!("invalid or duplicate key {key:?}")));
        }
        if key == "prism.hadamard.version" {
            return Err(invalid(
                "prism.hadamard.version is unsupported for partial models",
            ));
        }
        let kind = reader.u32()?;
        let start = reader.pos;
        if key == "general.alignment" {
            if kind != KV_U32 {
                return Err(invalid("general.alignment must be UINT32"));
            }
            alignment = reader.u32()?.into();
            if !alignment.is_power_of_two() {
                return Err(invalid("general.alignment must be a nonzero power of two"));
            }
        } else {
            reader.value(kind, key)?;
        }
        kvs.push(Kv {
            key: key.into(),
            value_type: kind,
            payload: start..reader.pos,
        });
    }

    let mut names = HashSet::with_capacity(nt);
    let mut tensors = Vec::with_capacity(nt);
    for _ in 0..nt {
        let name = reader.string(GGML_MAX_NAME - 1, "tensor name")?;
        if name.is_empty() || name.contains('\0') || !names.insert(name) {
            return Err(invalid(format!(
                "invalid or duplicate tensor name {name:?}"
            )));
        }
        let dims = reader.u32()?;
        if !(1..=4).contains(&dims) {
            return Err(invalid(format!("invalid dimension count for {name:?}")));
        }
        let shape = (0..dims)
            .map(|_| reader.u64())
            .collect::<Result<Vec<_>>>()?;
        let ggml_type = reader.u32()?;
        let offset = reader.u64()?;
        let nbytes = tensor_nbytes(&shape, ggml_type)?;
        tensors.push(Tensor {
            name: name.into(),
            shape,
            ggml_type,
            offset,
            nbytes,
            file_idx,
        });
    }

    let header_sha256 = if file_idx == 0 {
        hex::encode(Sha256::digest(&bytes[..reader.pos]))
    } else {
        String::new()
    };
    let data_offset = pad(reader.pos as u64, alignment)?;
    tensors.sort_unstable_by_key(|tensor| tensor.offset);
    let mut end = data_offset;
    for tensor in &tensors {
        let start = data_offset
            .checked_add(tensor.offset)
            .ok_or_else(|| invalid("tensor offset overflow"))?;
        if tensor.offset % alignment != 0 || start < end {
            return Err(invalid(format!(
                "misaligned or overlapping tensor {:?}",
                tensor.name
            )));
        }
        end = start
            .checked_add(tensor.nbytes)
            .ok_or_else(|| invalid("tensor end overflow"))?;
    }
    let padded_end = pad(end, alignment)?;
    if file_size < end || file_size > padded_end {
        return Err(invalid(
            "source length does not match the tensor data and padding",
        ));
    }
    Ok(Header {
        version,
        kvs,
        tensors,
        alignment,
        data_offset,
        padded_end,
        header_sha256,
    })
}

#[derive(Clone, Copy, Default)]
pub struct TransferStats {
    pub bytes: u64,
    pub requests: u64,
}

pub trait RangeSource {
    fn file_count(&self) -> usize;
    fn file_size(&self, file_idx: usize) -> Option<u64>;
    fn stats(&self) -> TransferStats;
    fn read_range(
        &mut self,
        file_idx: usize,
        range: Range<u64>,
        consume: impl FnMut(&[u8]) -> Result<()> + Send,
    ) -> impl Future<Output = Result<()>> + Send;

    /// An independent copy for a concurrent range. Sources that cannot fork are read sequentially.
    fn fork(&self) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }

    /// Adds the transfer counted by a fork, so reports cover every connection.
    fn absorb(&mut self, _fork: TransferStats) {}
}

pub struct LocalFileSource {
    files: Vec<(File, u64)>,
    stats: TransferStats,
}

impl LocalFileSource {
    pub fn new(paths: &[PathBuf]) -> Result<Self> {
        if !(1..=MAX_SPLITS).contains(&paths.len()) {
            return Err(invalid("invalid number of local source files"));
        }
        let files = paths
            .iter()
            .map(|path| {
                let file = models::open_file(path, false).map_err(io::Error::other)?;
                let size = file.metadata()?.len();
                Ok((file, size))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            files,
            stats: TransferStats::default(),
        })
    }
}

impl RangeSource for LocalFileSource {
    fn file_count(&self) -> usize {
        self.files.len()
    }
    fn file_size(&self, file_idx: usize) -> Option<u64> {
        Some(self.files[file_idx].1)
    }
    fn stats(&self) -> TransferStats {
        self.stats
    }

    async fn read_range(
        &mut self,
        file_idx: usize,
        range: Range<u64>,
        mut consume: impl FnMut(&[u8]) -> Result<()> + Send,
    ) -> Result<()> {
        let (file, size) = &mut self.files[file_idx];
        if range.start >= range.end || range.end > *size {
            return Err(invalid("local read is outside the source file"));
        }
        file.seek(SeekFrom::Start(range.start))?;
        self.stats.requests += 1;
        let mut left = range.end - range.start;
        let mut buf = [0; BUFFER_BYTES];
        while left > 0 {
            let len = left.min(BUFFER_BYTES as u64) as usize;
            file.read_exact(&mut buf[..len])?;
            self.stats.bytes += len as u64;
            consume(&buf[..len])?;
            left -= len as u64;
        }
        Ok(())
    }
}

async fn read_header(source: &mut impl RangeSource, file_idx: usize) -> Result<(Header, Vec<u8>)> {
    read_header_cancellable(source, file_idx, &AtomicBool::new(false)).await
}

async fn read_header_cancellable(
    source: &mut impl RangeSource,
    file_idx: usize,
    cancel: &AtomicBool,
) -> Result<(Header, Vec<u8>)> {
    let mut bytes = Vec::new();
    let mut target = FIRST_HEADER_BYTES;
    loop {
        let limit = source
            .file_size(file_idx)
            .unwrap_or(u64::MAX)
            .min(MAX_HEADER_BYTES as u64);
        target = target.min(limit);
        let start = bytes.len() as u64;
        if target <= start {
            return Err(invalid("truncated header or header exceeds 32 MiB"));
        }
        until_cancelled(
            cancel,
            source.read_range(file_idx, start..target, |chunk| {
                check_cancelled(cancel)?;
                bytes.extend_from_slice(chunk);
                Ok(())
            }),
        )
        .await??;
        let size = source
            .file_size(file_idx)
            .ok_or_else(|| invalid("unknown source size after first range"))?;
        match parse_header(&bytes, size, file_idx) {
            Ok(header) => return Ok((header, bytes)),
            Err(RecomposeError::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof => {
                target *= 2;
            }
            Err(error) => return Err(error),
        }
    }
}

pub async fn local_split_paths(path: &Path) -> Result<Vec<PathBuf>> {
    let mut source = LocalFileSource::new(&[path.into()])?;
    let (header, bytes) = read_header(&mut source, 0).await?;
    let count = header.split_count(&bytes)?;
    if count == 1 {
        return Ok(vec![path.into()]);
    }
    let index = header
        .uint(&bytes, "split.no", KV_U16)?
        .filter(|&index| (index as usize) < count)
        .ok_or_else(|| invalid("invalid split.no"))?;
    let suffix = format!("-{:05}-of-{count:05}.gguf", index + 1);
    let prefix = path
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_suffix(&suffix))
        .ok_or_else(|| invalid(format!("expected a split filename ending in {suffix}")))?;
    Ok((1..=count)
        .map(|split| path.with_file_name(format!("{prefix}-{split:05}-of-{count:05}.gguf")))
        .collect())
}

#[derive(Clone)]
pub struct HttpDownloadClient {
    client: reqwest::Client,
    no_progress_timeout: Duration,
    stall_timeout: Duration,
    backoff: Duration,
}

impl HttpDownloadClient {
    pub fn new() -> Result<Self> {
        let roots =
            rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        Self::builder(roots)?
            .build()
            .map(Self::with_client)
            .map_err(|error| http(error.to_string()))
    }

    fn with_client(client: reqwest::Client) -> Self {
        Self {
            client,
            no_progress_timeout: NO_PROGRESS_TIMEOUT,
            stall_timeout: STALL_TIMEOUT,
            backoff: Duration::from_secs(1),
        }
    }

    #[cfg(test)]
    pub(crate) fn from_reqwest(client: reqwest::Client) -> Self {
        Self::with_client(client)
    }

    fn builder(roots: rustls::RootCertStore) -> Result<reqwest::ClientBuilder> {
        let builder =
            models::download_client_builder(roots).map_err(|error| http(error.to_string()))?;
        Ok(builder
            .referer(false)
            .retry(reqwest::retry::never())
            .redirect(reqwest::redirect::Policy::custom(|attempt| {
                if !models::allowed_url(attempt.url()) || attempt.previous().len() > 5 {
                    return attempt.error("model redirect not allowed");
                }
                attempt.follow()
            })))
    }
}

fn download_url(url: &str) -> Result<Url> {
    let url = Url::parse(url).map_err(|_| http("invalid model URL"))?;
    if !models::allowed_url(&url) {
        return Err(http("model URL not allowed"));
    }
    Ok(url)
}

#[derive(Debug, Clone)]
pub struct HttpSourceFile {
    pub url: String,
    pub expected_size: Option<u64>,
}

#[derive(Clone)]
struct RemoteFile {
    url: Url,
    expected_size: Option<u64>,
    total: Option<u64>,
    etag: Option<header::HeaderValue>,
}

pub struct HttpRangeSource {
    client: reqwest::Client,
    files: Vec<RemoteFile>,
    stats: TransferStats,
    stall_timeout: Duration,
    no_progress_timeout: Duration,
    backoff: Duration,
}

impl HttpRangeSource {
    pub fn new(client: &HttpDownloadClient, files: &[HttpSourceFile]) -> Result<Self> {
        Self::with_files(client, files, MAX_SPLITS)
    }

    fn with_files(
        client: &HttpDownloadClient,
        files: &[HttpSourceFile],
        limit: usize,
    ) -> Result<Self> {
        if !(1..=limit).contains(&files.len()) {
            return Err(invalid("invalid number of remote source files"));
        }
        let files = files
            .iter()
            .map(|file| {
                Ok(RemoteFile {
                    url: download_url(&file.url)?,
                    expected_size: file.expected_size,
                    total: None,
                    etag: None,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            client: client.client.clone(),
            files,
            stats: TransferStats::default(),
            stall_timeout: client.stall_timeout,
            no_progress_timeout: client.no_progress_timeout,
            backoff: client.backoff,
        })
    }

    async fn attempt(
        &mut self,
        file_idx: usize,
        start: &mut u64,
        end: &mut u64,
        consume: &mut (impl FnMut(&[u8]) -> Result<()> + Send),
        budget: &mut HttpBudget,
    ) -> std::result::Result<(), AttemptError> {
        let file = &mut self.files[file_idx];
        let mut request = self
            .client
            .get(file.url.clone())
            .header(header::ACCEPT_ENCODING, "identity")
            .header(header::RANGE, format!("bytes={}-{}", *start, *end - 1));
        if let Some(etag) = &file.etag {
            request = request.header(header::IF_MATCH, etag);
        }
        self.stats.requests += 1;
        let mut response = budget
            .wait(request.send(), "timed out waiting for response headers")
            .await?;
        check_status(&response, StatusCode::PARTIAL_CONTENT)?;

        let headers = response.headers();
        let etag = strong_etag(headers);
        if file
            .etag
            .as_ref()
            .zip(etag)
            .is_some_and(|(previous, current)| previous != current)
        {
            return Err(RecomposeError::RemoteChanged.into());
        }
        let content_range = headers
            .get(header::CONTENT_RANGE)
            .and_then(|value| value.to_str().ok());
        let total: u64 = content_range
            .and_then(|value| value.rsplit_once('/'))
            .and_then(|(_, total)| total.parse().ok())
            .ok_or_else(|| http("invalid Content-Range"))?;
        let known_size = file.total.or(file.expected_size);
        if known_size.is_some_and(|size| size != total) {
            return Err(http("Content-Range total differs from the source size").into());
        }
        // When the size is unknown, the first range can end at EOF.
        let returned_end = if known_size.is_none() && *start == 0 {
            (*end).min(total)
        } else {
            *end
        };
        if *start >= returned_end
            || returned_end > total
            || content_range != Some(&format!("bytes {}-{}/{total}", *start, returned_end - 1))
            || headers.get_all(header::CONTENT_RANGE).iter().count() != 1
        {
            return Err(http("invalid Content-Range").into());
        }
        validate_body_headers(headers, returned_end - *start)?;
        if file.total.is_none() {
            file.etag = etag.cloned();
            file.total = Some(total);
        }
        *end = returned_end;
        while let Some(chunk) = budget
            .wait(response.chunk(), "timed out reading the response body")
            .await?
        {
            if chunk.len() as u64 > *end - *start {
                return Err(http("response exceeds the requested range").into());
            }
            self.stats.bytes += chunk.len() as u64;
            for piece in chunk.chunks(BUFFER_BYTES) {
                consume(piece)?;
                *start += piece.len() as u64;
                budget.advance(*start);
            }
        }
        if start != end {
            return Err(AttemptError::retry(
                "response ended before the requested range was complete",
            ));
        }
        Ok(())
    }
}

impl RangeSource for HttpRangeSource {
    fn file_count(&self) -> usize {
        self.files.len()
    }

    fn file_size(&self, file_idx: usize) -> Option<u64> {
        let file = &self.files[file_idx];
        file.total.or(file.expected_size)
    }

    fn stats(&self) -> TransferStats {
        self.stats
    }

    // The fork keeps the learned size and ETag, so every stream sends the same If-Match.
    fn fork(&self) -> Option<Self> {
        Some(Self {
            client: self.client.clone(),
            files: self.files.clone(),
            stats: TransferStats::default(),
            stall_timeout: self.stall_timeout,
            no_progress_timeout: self.no_progress_timeout,
            backoff: self.backoff,
        })
    }

    fn absorb(&mut self, fork: TransferStats) {
        self.stats.bytes += fork.bytes;
        self.stats.requests += fork.requests;
    }

    async fn read_range(
        &mut self,
        file_idx: usize,
        range: Range<u64>,
        mut consume: impl FnMut(&[u8]) -> Result<()> + Send,
    ) -> Result<()> {
        let Range { mut start, mut end } = range;
        if start >= end || self.file_size(file_idx).is_some_and(|size| end > size) {
            return Err(invalid("HTTP read is outside the source file"));
        }
        let mut budget = HttpBudget::new(self.stall_timeout, self.no_progress_timeout, start);
        for attempt in 0..MAX_ATTEMPTS {
            budget.check()?;
            match self
                .attempt(file_idx, &mut start, &mut end, &mut consume, &mut budget)
                .await
            {
                Ok(()) => return Ok(()),
                Err(AttemptError::Stop(error)) => return Err(error),
                Err(AttemptError::Retry(error, retry_after)) => {
                    if attempt + 1 == MAX_ATTEMPTS || start == end {
                        return Err(error);
                    }
                    budget
                        .backoff(retry_after.max(self.backoff * (1 << attempt)))
                        .await?;
                }
            }
        }
        unreachable!()
    }
}

struct HttpBudget {
    stall_timeout: Duration,
    no_progress_timeout: Duration,
    deadline: Instant,
    // A restarted file response must pass the previous offset to renew the deadline.
    high_water: u64,
}

impl HttpBudget {
    fn new(stall_timeout: Duration, no_progress_timeout: Duration, high_water: u64) -> Self {
        Self {
            stall_timeout,
            no_progress_timeout,
            deadline: Instant::now() + no_progress_timeout,
            high_water,
        }
    }

    fn check(&self) -> Result<()> {
        if Instant::now() >= self.deadline {
            return Err(http("HTTP download exceeded its no-progress timeout"));
        }
        Ok(())
    }

    fn advance(&mut self, received: u64) {
        if received > self.high_water {
            self.high_water = received;
            self.deadline = Instant::now() + self.no_progress_timeout;
        }
    }

    async fn wait<T>(
        &self,
        future: impl Future<Output = std::result::Result<T, reqwest::Error>>,
        timeout_message: &str,
    ) -> std::result::Result<T, AttemptError> {
        self.check()?;
        let deadline = self.deadline.min(Instant::now() + self.stall_timeout);
        match tokio::time::timeout_at(deadline, future).await {
            Ok(result) => result.map_err(request_error),
            Err(_) => {
                self.check()?;
                Err(AttemptError::retry(timeout_message))
            }
        }
    }

    async fn backoff(&self, delay: Duration) -> Result<()> {
        tokio::time::sleep_until(self.deadline.min(Instant::now() + delay)).await;
        self.check()
    }
}

fn check_status(
    response: &reqwest::Response,
    expected: StatusCode,
) -> std::result::Result<(), AttemptError> {
    let status = response.status();
    if status == expected {
        return Ok(());
    }
    if status == StatusCode::PRECONDITION_FAILED {
        return Err(RecomposeError::RemoteChanged.into());
    }
    let error = http(format!(
        "expected HTTP {}, received {status}",
        expected.as_u16()
    ));
    if status.is_server_error() || status == StatusCode::TOO_MANY_REQUESTS {
        return Err(AttemptError::Retry(error, retry_after(response.headers())));
    }
    if status == StatusCode::REQUEST_TIMEOUT {
        return Err(AttemptError::Retry(error, Duration::ZERO));
    }
    Err(error.into())
}

enum AttemptError {
    Stop(RecomposeError),
    Retry(RecomposeError, Duration),
}

impl AttemptError {
    fn retry(message: &str) -> Self {
        Self::Retry(http(message), Duration::ZERO)
    }
}

impl From<RecomposeError> for AttemptError {
    fn from(error: RecomposeError) -> Self {
        Self::Stop(error)
    }
}

fn request_error(error: reqwest::Error) -> AttemptError {
    let transport = error.is_timeout()
        || error.is_request()
        || error.is_body()
        || error.is_decode()
        || error.is_connect();
    let redirect = error.is_redirect();
    let error = anyhow::Error::new(error.without_url());
    let tls = error.chain().any(|cause| {
        cause.is::<rustls::Error>()
            || cause
                .downcast_ref::<io::Error>()
                .and_then(io::Error::get_ref)
                .is_some_and(|cause| cause.is::<rustls::Error>())
    });
    let error = http(format!("{error:#}"));
    if transport && !redirect && !tls {
        AttemptError::Retry(error, Duration::ZERO)
    } else {
        AttemptError::Stop(error)
    }
}

const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

fn retry_after(headers: &header::HeaderMap) -> Duration {
    headers
        .get(header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| {
            value.parse().map(Duration::from_secs).ok().or_else(|| {
                httpdate::parse_http_date(value)
                    .ok()?
                    .duration_since(SystemTime::now())
                    .ok()
            })
        })
        .unwrap_or_default()
        .min(MAX_RETRY_AFTER)
}

fn strong_etag(headers: &header::HeaderMap) -> Option<&header::HeaderValue> {
    headers.get(header::ETAG).filter(|value| {
        let bytes = value.as_bytes();
        bytes.len() >= 2
            && bytes[0] == b'"'
            && bytes[bytes.len() - 1] == b'"'
            && bytes[1..bytes.len() - 1]
                .iter()
                .all(|&b| b == 0x21 || (0x23..=0x7e).contains(&b) || b >= 0x80)
    })
}

fn validate_body_headers(headers: &header::HeaderMap, length: u64) -> Result<()> {
    if headers
        .get_all(header::CONTENT_ENCODING)
        .iter()
        .any(|value| value != "identity")
    {
        return Err(http("unexpected content encoding"));
    }
    if let Some(value) = headers.get(header::CONTENT_LENGTH) {
        if value
            .to_str()
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            != Some(length)
        {
            return Err(http("incorrect response Content-Length"));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct StageSliceSpec {
    pub layer_start: u32,
    pub layer_end: Option<u32>,
    pub external_ple: bool,
    /// Keep the draft block fused after the trunk layers. Only the tail loads it.
    pub include_mtp: bool,
    pub drop_tensors: Vec<String>,
    pub expected_header_sha256: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub architecture: String,
    pub block_count: u32,
    pub effective_nextn: u32,
    pub n_layer: u32,
    pub has_output_weight: bool,
    pub n_tensors: usize,
    pub header_sha256: String,
}

pub struct ParsedModel {
    first: Header,
    first_bytes: Vec<u8>,
    tensors: Vec<Tensor>,
    data_offsets: Vec<u64>,
    pub info: ModelInfo,
    normalize_nextn: bool,
    has_ple: bool,
}

pub(crate) fn is_hex(value: &str, len: usize) -> bool {
    value.len() == len && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

pub(crate) fn safe_local_name(name: &str) -> bool {
    !matches!(name, "" | ".")
        && !name.contains(['/', '\\', ':', '\0'])
        && !name.contains("..")
        && !name.ends_with(".agent.part")
        && !name.ends_with(".agent.part.resume")
}

#[derive(Clone)]
pub struct ValidatedCustomSource {
    pub model_fp: String,
    /// The files of the model and its PLE table, without the draft file.
    pub source: CustomStageSource,
    /// Separate draft block, kept apart so that header inspection never requests it.
    pub tail_mtp: Option<CustomStageFile>,
    /// Optional expected GGUF header SHA-256 (`None` for compiled-in manifest models).
    pub expected_header_sha256: Option<String>,
}

/// Stage weights and their reports share the cache directory with the files stored under their own name.
pub(crate) fn is_stage_cache_name(name: &str) -> bool {
    name.starts_with("stage_") && (name.ends_with(".gguf") || name.ends_with(".json"))
}

pub fn validate_custom_source(
    model: Option<&ModelRef>,
    src: &CustomStageSource,
) -> Result<ValidatedCustomSource> {
    let bad = |message: &str| RecomposeError::InvalidStage(message.into());
    let model = model
        .filter(|model| model.weights_sha256.len() == 32)
        .ok_or_else(|| bad("custom source needs a 32-byte model fingerprint"))?;
    if !is_hex(&src.commit_sha, 40) || !is_hex(&src.header_sha256, 64) {
        return Err(bad("invalid custom source commit or header SHA-256"));
    }
    let repo = src.repo.split_once('/').filter(|(owner, name)| {
        [owner, name].iter().all(|part| {
            safe_local_name(part)
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        })
    });
    // Only the last file may be the draft block.
    let has_draft = src.files.last().is_some_and(|file| file.role == "tail_mtp");
    let model_files = src.files.len() - usize::from(has_draft);
    if repo.is_none() || !(1..=MAX_SPLITS + 1).contains(&model_files) {
        return Err(bad("invalid custom source repo or file count"));
    }
    let prefix = format!("/{}/resolve/", src.repo);
    let mut names = HashSet::new();
    let mut paths = HashSet::new();
    let mut hashes = HashSet::new();
    let mut weights = Vec::new();
    let mut total_size = 0u64;
    for (index, file) in src.files.iter().enumerate() {
        let role = match file.role.as_str() {
            "trunk" => FileRole::Trunk,
            "head_shard" => FileRole::HeadShard,
            "tail_mtp" if index == model_files => FileRole::TailMtp,
            _ => return Err(bad("invalid custom source file role")),
        };
        if file.size == 0
            || !is_hex(&file.sha256, 64)
            || !safe_local_name(&file.local_name)
            || !names.insert(&file.local_name)
        {
            return Err(bad(
                "invalid custom source file size, SHA-256, or local name",
            ));
        }
        let url = Url::parse(&file.url).map_err(|_| bad("invalid custom source URL"))?;
        if !models::allowed_url(&url) || !url.username().is_empty() || url.password().is_some() {
            return Err(bad("custom source URL not allowed"));
        }
        let Some((_, path)) = url
            .path()
            .strip_prefix(&prefix)
            .and_then(|path| path.split_once('/'))
            .filter(|(commit, path)| {
                commit.eq_ignore_ascii_case(&src.commit_sha) && !path.is_empty()
            })
        else {
            return Err(bad(
                "custom source URL must name the repo and pinned commit",
            ));
        };
        // The draft block is last, so this compares it with every file of the model.
        let new_path = paths.insert(path.to_owned());
        let new_hash = hashes.insert(file.sha256.to_ascii_lowercase());
        if role == FileRole::TailMtp
            && (!new_path || !new_hash || is_stage_cache_name(&file.local_name))
        {
            return Err(bad("custom draft file collides with another file"));
        }
        total_size = total_size
            .checked_add(file.size)
            .ok_or_else(|| bad("custom source total file size overflows"))?;
        weights.push((file.local_name.as_str(), role, file.sha256.as_str()));
    }
    let fingerprint = models::weights_sha256(weights);
    if model.weights_sha256 != fingerprint {
        return Err(bad("custom source model fingerprint does not match"));
    }
    let mut source = src.clone();
    let tail_mtp = has_draft.then(|| source.files.pop()).flatten();
    Ok(ValidatedCustomSource {
        model_fp: hex::encode(fingerprint),
        source,
        tail_mtp,
        expected_header_sha256: Some(src.header_sha256.clone()),
    })
}

pub fn classify_custom_files(
    source: &CustomStageSource,
    split_count: usize,
) -> Result<(&[CustomStageFile], Option<&CustomStageFile>)> {
    if !(1..=MAX_SPLITS).contains(&split_count) || source.files.len() < split_count {
        return Err(RecomposeError::InvalidStage(
            "custom source is missing GGUF splits".into(),
        ));
    }
    let (splits, extra) = source.files.split_at(split_count);
    match extra {
        [] => Ok((splits, None)),
        [file] if file.role == "head_shard" => Ok((splits, Some(file))),
        _ => Err(RecomposeError::InvalidStage(
            "invalid external PLE source files".into(),
        )),
    }
}

pub async fn inspect_custom_model<'a>(
    client: &HttpDownloadClient,
    validated: &'a ValidatedCustomSource,
    cancel: &AtomicBool,
) -> Result<(HttpRangeSource, ParsedModel, Option<&'a CustomStageFile>)> {
    let src = &validated.source;
    let files: Vec<_> = src
        .files
        .iter()
        .map(|file| HttpSourceFile {
            url: file.url.clone(),
            expected_size: Some(file.size),
        })
        .collect();
    let mut source = HttpRangeSource::with_files(client, &files, MAX_SPLITS + 1)?;
    let (first, bytes) = read_header_cancellable(&mut source, 0, cancel).await?;
    check_header_sha256(
        &first.header_sha256,
        validated.expected_header_sha256.as_deref(),
    )?;
    let count = first.split_count(&bytes)?;
    let (_, external_ple) = classify_custom_files(src, count)?;
    source.files.truncate(count);
    let parsed = read_remaining_splits(&mut source, first, bytes, cancel).await?;
    Ok((source, parsed, external_ple))
}

pub async fn inspect_model(source: &mut impl RangeSource) -> Result<ParsedModel> {
    inspect_model_cancellable(source, &AtomicBool::new(false)).await
}

pub async fn inspect_model_cancellable(
    source: &mut impl RangeSource,
    cancel: &AtomicBool,
) -> Result<ParsedModel> {
    if !(1..=MAX_SPLITS).contains(&source.file_count()) {
        return Err(invalid("invalid source file count"));
    }
    let (first, bytes) = read_header_cancellable(source, 0, cancel).await?;
    read_remaining_splits(source, first, bytes, cancel).await
}

async fn read_remaining_splits(
    source: &mut impl RangeSource,
    mut first: Header,
    first_bytes: Vec<u8>,
    cancel: &AtomicBool,
) -> Result<ParsedModel> {
    let count = first.split_count(&first_bytes)?;
    if count != source.file_count() {
        return Err(invalid(format!(
            "expected {count} source files, received {}",
            source.file_count()
        )));
    }
    let number = first.uint(&first_bytes, "split.no", KV_U16)?;
    if number != Some(0) && (count > 1 || number.is_some()) {
        return Err(invalid("first source must be split 0"));
    }
    let expected_tensors = first.uint(&first_bytes, "split.tensors.count", KV_I32)?;
    let mut tensors = std::mem::take(&mut first.tensors);
    let mut data_offsets = vec![first.data_offset];
    for index in 1..count {
        let (header, bytes) = read_header_cancellable(source, index, cancel).await?;
        if header.uint(&bytes, "split.no", KV_U16)? != Some(index as u32)
            || header.split_count(&bytes)? != count
        {
            return Err(invalid(format!(
                "inconsistent split metadata in source {index}"
            )));
        }
        if tensors.len() + header.tensors.len() > MAX_TENSORS {
            return Err(invalid("total tensor count exceeds the limit"));
        }
        tensors.extend(header.tensors);
        data_offsets.push(header.data_offset);
    }
    if expected_tensors.is_some_and(|expected| expected as usize != tensors.len()) {
        return Err(invalid("tensor count differs from split.tensors.count"));
    }
    parsed_model(first, first_bytes, tensors, data_offsets)
}

fn parsed_model(
    first: Header,
    first_bytes: Vec<u8>,
    tensors: Vec<Tensor>,
    data_offsets: Vec<u64>,
) -> Result<ParsedModel> {
    let mut names = HashSet::with_capacity(tensors.len());
    for tensor in &tensors {
        if !names.insert(tensor.name.as_str()) {
            return Err(invalid(format!(
                "duplicate tensor across splits: {:?}",
                tensor.name
            )));
        }
    }

    let Some((KV_STRING, raw)) = first.value(&first_bytes, "general.architecture") else {
        return Err(invalid("missing or invalid general.architecture"));
    };
    let architecture = std::str::from_utf8(&raw[8..]).unwrap();
    if architecture.is_empty() || architecture.contains('\0') {
        return Err(invalid("invalid general.architecture"));
    }
    let block_count = first
        .uint(&first_bytes, &format!("{architecture}.block_count"), KV_U32)?
        .filter(|&count| count as usize <= MAX_TENSORS)
        .ok_or_else(|| invalid("missing or invalid block_count"))?;
    let nextn = first
        .uint(
            &first_bytes,
            &format!("{architecture}.nextn_predict_layers"),
            KV_U32,
        )?
        .unwrap_or(0);
    let trunk = block_count
        .checked_sub(nextn)
        .ok_or_else(|| invalid("nextn_predict_layers exceeds block_count"))?;
    let normalize_nextn = architecture == "deepseek4"
        && nextn > 0
        && !names.contains(format!("blk.{trunk}.nextn.eh_proj.weight").as_str())
        && names.contains(format!("blk.{trunk}.attn_norm.weight").as_str());
    let effective_nextn = if normalize_nextn { 0 } else { nextn };
    let n_layer = block_count - effective_nextn;
    if n_layer < 2 {
        return Err(invalid("model needs at least two trunk layers"));
    }
    let info = ModelInfo {
        architecture: architecture.into(),
        block_count,
        effective_nextn,
        n_layer,
        has_output_weight: names.contains("output.weight"),
        n_tensors: tensors.len(),
        header_sha256: first.header_sha256.clone(),
    };
    let has_ple = first.value(&first_bytes, "qwen4exp.ple.layers").is_some();
    Ok(ParsedModel {
        first,
        first_bytes,
        tensors,
        data_offsets,
        info,
        normalize_nextn,
        has_ple,
    })
}

pub async fn inspect(source: &mut impl RangeSource) -> Result<ModelInfo> {
    Ok(inspect_model(source).await?.info)
}

fn tensor_layer(name: &str, block_count: u32) -> Result<Option<u32>> {
    let Some(block) = name.strip_prefix("blk.") else {
        return Ok(None);
    };
    let layer = block
        .split_once('.')
        .and_then(|(index, rest)| {
            if rest.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            index.parse::<u32>().ok()
        })
        .filter(|&layer| layer < block_count);
    layer
        .map(Some)
        .ok_or_else(|| invalid(format!("invalid block tensor name {name:?}")))
}

// Role-based tensor selection: embeddings on head (and tail if tied/MTP); external PLE excluded;
// output/hc_head_read/output_res_score on tail only; fused layer n_layer on tail with include_mtp.
fn select_stage_tensors<'a>(
    model: &'a ParsedModel,
    spec: &StageSliceSpec,
) -> Result<Vec<&'a Tensor>> {
    let ModelInfo {
        block_count,
        n_layer,
        has_output_weight,
        ..
    } = model.info;
    let end = spec.layer_end.unwrap_or(n_layer);
    if spec.layer_start >= end || end > n_layer {
        return Err(RecomposeError::InvalidStage(format!(
            "layers {}..{end} outside 0..{n_layer}",
            spec.layer_start
        )));
    }
    let layers = spec.layer_start..end;
    let is_head = layers.start == 0;
    let is_tail = end == n_layer;
    if spec.include_mtp && (!is_tail || model.info.effective_nextn != 1) {
        return Err(RecomposeError::InvalidStage(
            "the draft block needs the last stage of a model with one MTP layer".into(),
        ));
    }
    // The engine reads the embeddings for the draft block too, even with a separate output matrix.
    let needs_embedding = is_head || (is_tail && (!has_output_weight || spec.include_mtp));
    let takes_ple = is_head && !spec.external_ple;
    let drops: HashSet<_> = spec.drop_tensors.iter().map(String::as_str).collect();
    let mut selected = Vec::new();
    let mut present_layers = vec![false; layers.len()];
    let mut selected_names = HashSet::new();
    for tensor in &model.tensors {
        let name = tensor.name.as_str();
        let include = if let Some(layer) = tensor_layer(name, block_count)? {
            if layers.contains(&layer) {
                present_layers[(layer - layers.start) as usize] = true;
                true
            } else {
                spec.include_mtp && layer == n_layer
            }
        } else if name.starts_with("token_embd.") {
            needs_embedding
        } else if name.starts_with("per_layer_token_embd.") {
            takes_ple
        } else if name.starts_with("output.")
            || name.starts_with("output_norm.")
            || name.starts_with("output_hc_")
            || name.starts_with("output_res_score.")
            || name.starts_with("hc_head_read.")
        {
            is_tail
        } else {
            true
        };
        if include && !drops.contains(name) {
            selected.push(tensor);
            selected_names.insert(name);
        }
    }
    if let Some(missing) = present_layers.iter().position(|&present| !present) {
        return Err(invalid(format!(
            "layer {} has no tensors",
            layers.start as usize + missing
        )));
    }
    let needs_ple = takes_ple && model.info.architecture == "qwen4exp" && model.has_ple;
    let draft_probe = format!("blk.{n_layer}.nextn.eh_proj.weight");
    for (required, name) in [
        (needs_embedding, "token_embd.weight"),
        (needs_ple, "per_layer_token_embd.weight"),
        (spec.include_mtp, draft_probe.as_str()),
    ] {
        if required && !selected_names.contains(name) && !drops.contains(name) {
            return Err(invalid(format!("missing required tensor {name}")));
        }
    }
    selected.sort_unstable_by_key(|tensor| (tensor.file_idx, tensor.offset));
    Ok(selected)
}

fn put_string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

struct OutputHeader {
    bytes: Vec<u8>,
    alignment: u64,
    data_offset: u64,
    exact_size: u64,
}

// Strip `split.*`, enforce >= 4 KiB `general.alignment`, and repack tensors contiguously.
fn build_recomposed_header(model: &ParsedModel, selected: &[&Tensor]) -> Result<OutputHeader> {
    let alignment = model.first.alignment.max(RECOMPOSED_ALIGNMENT);
    if !alignment.is_power_of_two() || alignment > u32::MAX as u64 {
        return Err(invalid("recomposed alignment overflow"));
    }
    let kept: Vec<&Kv> = model
        .first
        .kvs
        .iter()
        .filter(|kv| !kv.key.starts_with("split."))
        .collect();
    let has_alignment_kv = kept.iter().any(|kv| kv.key == "general.alignment");
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&model.first.version.to_le_bytes());
    bytes.extend_from_slice(&(selected.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(kept.len() as u64 + u64::from(!has_alignment_kv)).to_le_bytes());
    for kv in kept {
        put_string(&mut bytes, &kv.key);
        if kv.key == "general.alignment" {
            bytes.extend_from_slice(&KV_U32.to_le_bytes());
            bytes.extend_from_slice(&(alignment as u32).to_le_bytes());
        } else {
            bytes.extend_from_slice(&kv.value_type.to_le_bytes());
            if model.normalize_nextn && kv.key == "deepseek4.nextn_predict_layers" {
                bytes.extend_from_slice(&0u32.to_le_bytes());
            } else {
                bytes.extend_from_slice(&model.first_bytes[kv.payload.clone()]);
            }
        }
    }
    if !has_alignment_kv {
        put_string(&mut bytes, "general.alignment");
        bytes.extend_from_slice(&KV_U32.to_le_bytes());
        bytes.extend_from_slice(&(alignment as u32).to_le_bytes());
    }
    let mut offset = 0u64;
    for tensor in selected {
        put_string(&mut bytes, &tensor.name);
        bytes.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
        for dim in &tensor.shape {
            bytes.extend_from_slice(&dim.to_le_bytes());
        }
        bytes.extend_from_slice(&tensor.ggml_type.to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
        offset = pad(
            offset
                .checked_add(tensor.nbytes)
                .ok_or_else(|| invalid("output tensor offset overflow"))?,
            alignment,
        )?;
    }
    if bytes.len() > MAX_HEADER_BYTES {
        return Err(invalid("recomposed header exceeds 32 MiB"));
    }
    let data_offset = pad(bytes.len() as u64, alignment)?;
    let exact_size = data_offset
        .checked_add(offset)
        .ok_or_else(|| invalid("output size overflow"))?;
    Ok(OutputHeader {
        bytes,
        alignment,
        data_offset,
        exact_size,
    })
}

pub struct RecomposeOptions {
    pub max_gap_bytes: u64,
    pub max_range_bytes: u64,
    pub disk_reserve_bytes: u64,
}

impl Default for RecomposeOptions {
    fn default() -> Self {
        Self {
            max_gap_bytes: DEFAULT_COALESCE_GAP,
            max_range_bytes: DEFAULT_MAX_RANGE_BYTES,
            disk_reserve_bytes: DISK_RESERVE_BYTES,
        }
    }
}

struct RangeItem {
    tensor_idx: usize,
    start: u64,
    end: u64,
    completes_tensor: bool,
}

struct RangePlan {
    file_idx: usize,
    start: u64,
    end_inclusive: u64,
    items: Vec<RangeItem>,
}

fn plan_ranges<'a>(
    tensors: &'a [&Tensor],
    data_offsets: &'a [u64],
    options: &'a RecomposeOptions,
) -> impl Iterator<Item = RangePlan> + 'a {
    let mut tensor_idx = 0;
    let mut consumed = 0;
    std::iter::from_fn(move || {
        let tensor = tensors.get(tensor_idx)?;
        let file_idx = tensor.file_idx;
        let start = data_offsets[file_idx] + tensor.offset + consumed;
        let cap = start.saturating_add(options.max_range_bytes);
        let mut end = start;
        let mut items = Vec::new();
        while let Some(tensor) = tensors
            .get(tensor_idx)
            .filter(|tensor| tensor.file_idx == file_idx)
        {
            let tensor_start = data_offsets[file_idx] + tensor.offset;
            let tensor_end = tensor_start + tensor.nbytes;
            if !items.is_empty() && (tensor_start - end > options.max_gap_bytes || tensor_end > cap)
            {
                break;
            }
            end = tensor_end.min(cap);
            let completes_tensor = end == tensor_end;
            items.push(RangeItem {
                tensor_idx,
                start: tensor_start + consumed,
                end,
                completes_tensor,
            });
            if !completes_tensor {
                consumed = end - tensor_start;
                break;
            }
            tensor_idx += 1;
            consumed = 0;
        }
        Some(RangePlan {
            file_idx,
            start,
            end_inclusive: end - 1,
            items,
        })
    })
}

pub trait SpaceChecker: Send + Sync {
    fn available_bytes(&self, parent: &Path) -> io::Result<u64>;
}

pub struct DiskSpace;

impl SpaceChecker for DiskSpace {
    #[cfg(unix)]
    fn available_bytes(&self, parent: &Path) -> io::Result<u64> {
        let fs = rustix::fs::statvfs(parent)?;
        Ok(fs.f_bavail.saturating_mul(fs.f_frsize))
    }

    #[cfg(not(unix))]
    fn available_bytes(&self, _parent: &Path) -> io::Result<u64> {
        Ok(u64::MAX)
    }
}

fn parent_dir(dest: &Path) -> &Path {
    dest.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn check_space(space: &dyn SpaceChecker, dest: &Path, exact_size: u64, reserve: u64) -> Result<()> {
    let available = space.available_bytes(parent_dir(dest))?;
    let required = exact_size.saturating_add(reserve);
    if available < required || exact_size.checked_add(reserve).is_none() {
        return Err(RecomposeError::InsufficientSpace {
            required,
            available,
        });
    }
    Ok(())
}

pub(crate) fn directory_exists(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => Ok(true),
        Ok(_) => Err(io::Error::other(format!(
            "expected a directory without a symlink: {}",
            path.display()
        ))),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

fn destination_dirs(dest: &Path) -> impl Iterator<Item = &Path> {
    let parent = parent_dir(dest);
    let custom = parent
        .ancestors()
        .find(|dir| dir.file_name().is_some_and(|name| name == "custom"));
    parent
        .ancestors()
        .take_while(move |dir| custom.map_or(*dir == parent, |root| dir.starts_with(root)))
}

pub(crate) fn prepare_destination(dest: &Path) -> Result<()> {
    let dirs: Vec<_> = destination_dirs(dest).collect();
    for dir in dirs.iter().rev() {
        directory_exists(dir)?;
    }
    if dirs.len() > 1
        && dest
            .components()
            .any(|part| part == std::path::Component::ParentDir)
    {
        return Err(RecomposeError::InvalidStage(
            "unsafe custom destination path".into(),
        ));
    }
    fs::create_dir_all(parent_dir(dest))?;
    check_destination_dirs(dest)
}

pub(crate) fn check_destination_dirs(dest: &Path) -> Result<()> {
    let dirs: Vec<_> = destination_dirs(dest).collect();
    for dir in dirs.into_iter().rev() {
        if !directory_exists(dir)? {
            return Err(io::Error::from(io::ErrorKind::NotFound).into());
        }
    }
    Ok(())
}

pub(crate) fn file_stamp(path: &Path, expected_size: u64) -> Result<Option<FileStamp>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() && meta.len() == expected_size => {
            Ok(Some(FileStamp::read(&meta).map_err(io::Error::other)?))
        }
        Ok(_) => Ok(None),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

const PARTIAL_RESUME_VERSION: u32 = 1;
const MAX_RESUME_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct PartialResume {
    version: u32,
    header_sha256: String,
    exact_size: u64,
    alignment: u64,
    data_offset: u64,
    tensor_sha256: BTreeMap<String, String>,
}

struct ResumeCheckpoint {
    path: PathBuf,
    header_sha256: String,
    exact_size: u64,
    alignment: u64,
    data_offset: u64,
}

impl ResumeCheckpoint {
    fn to_resume(&self, tensor_sha256: &BTreeMap<String, String>) -> PartialResume {
        PartialResume {
            version: PARTIAL_RESUME_VERSION,
            header_sha256: self.header_sha256.clone(),
            exact_size: self.exact_size,
            alignment: self.alignment,
            data_offset: self.data_offset,
            tensor_sha256: tensor_sha256.clone(),
        }
    }
}

fn partial_path(dest: &Path) -> PathBuf {
    let mut part = dest.as_os_str().to_os_string();
    part.push(".agent.part");
    part.into()
}

fn resume_path(dest: &Path) -> PathBuf {
    let mut part = dest.as_os_str().to_os_string();
    part.push(".agent.part.resume");
    part.into()
}

fn write_resume_checkpoint(path: &Path, resume: &PartialResume) -> io::Result<()> {
    let parent = parent_dir(path);
    let tmp = parent.join(format!(".resume-{:016x}.agent.part", rand::random::<u64>()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&tmp)?;
    let result = (|| {
        serde_json::to_writer(&mut file, resume)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)?;
        #[cfg(unix)]
        if let Err(error) = File::open(parent).and_then(|dir| dir.sync_all()) {
            if !matches!(
                error.kind(),
                io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported
            ) {
                return Err(error);
            }
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

async fn save_checkpoint(
    checkpoint: &ResumeCheckpoint,
    tensor_sha256: &BTreeMap<String, String>,
) -> io::Result<()> {
    let path = checkpoint.path.clone();
    let resume = checkpoint.to_resume(tensor_sha256);
    tokio::task::spawn_blocking(move || write_resume_checkpoint(&path, &resume))
        .await
        .map_err(io::Error::other)?
}

async fn sync_and_save_checkpoint(
    file: &File,
    checkpoint: &ResumeCheckpoint,
    tensor_sha256: &BTreeMap<String, String>,
) -> io::Result<()> {
    let file = file.try_clone()?;
    let path = checkpoint.path.clone();
    let resume = checkpoint.to_resume(tensor_sha256);
    tokio::task::spawn_blocking(move || {
        file.sync_data()?;
        write_resume_checkpoint(&path, &resume)
    })
    .await
    .map_err(io::Error::other)?
}

fn load_partial_resume(
    path: &Path,
    header_sha256: &str,
    header: &OutputHeader,
) -> Option<PartialResume> {
    let file = models::open_file(path, false).ok()?;
    #[cfg(unix)]
    if !is_named_file(&file, path) {
        return None;
    }
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > MAX_RESUME_BYTES {
        return None;
    }
    let resume: PartialResume = serde_json::from_reader(BufReader::new(file)).ok()?;
    if resume.version != PARTIAL_RESUME_VERSION
        || resume.header_sha256 != header_sha256
        || resume.exact_size != header.exact_size
        || resume.alignment != header.alignment
        || resume.data_offset != header.data_offset
        || resume.tensor_sha256.is_empty()
    {
        return None;
    }
    Some(resume)
}

fn verify_header_bytes(
    file: &mut File,
    header_bytes: &[u8],
    data_offset: u64,
    cancel: &AtomicBool,
) -> Result<bool> {
    file.seek(SeekFrom::Start(0))?;
    let mut buf = [0u8; BUFFER_BYTES];
    let mut pos = 0usize;
    while pos < header_bytes.len() {
        check_cancelled(cancel)?;
        let n = (header_bytes.len() - pos).min(BUFFER_BYTES);
        file.read_exact(&mut buf[..n])?;
        if buf[..n] != header_bytes[pos..pos + n] {
            return Ok(false);
        }
        pos += n;
    }
    let mut offset = header_bytes.len() as u64;
    while offset < data_offset {
        check_cancelled(cancel)?;
        let n = (data_offset - offset).min(BUFFER_BYTES as u64) as usize;
        file.read_exact(&mut buf[..n])?;
        if buf[..n].iter().any(|&b| b != 0) {
            return Ok(false);
        }
        offset += n as u64;
    }
    Ok(true)
}

fn hash_file_range(
    file: &mut File,
    offset: u64,
    size: u64,
    cancel: &AtomicBool,
) -> Result<String> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = [0u8; BUFFER_BYTES];
    let mut digest = Sha256::new();
    let mut remaining = size;
    while remaining > 0 {
        check_cancelled(cancel)?;
        let n = remaining.min(BUFFER_BYTES as u64) as usize;
        file.read_exact(&mut buf[..n])?;
        digest.update(&buf[..n]);
        remaining -= n as u64;
    }
    Ok(hex::encode(digest.finalize()))
}

#[allow(clippy::too_many_arguments)]
fn verify_resumable(
    partial: &mut PartialFile,
    resume: &Path,
    header_bytes: &[u8],
    data_offset: u64,
    alignment: u64,
    existing_len: u64,
    saved: &PartialResume,
    targets: &[(String, u64, u64)],
    cancel: &AtomicBool,
    reservation: &mut Option<custom_cache::ReservationGuard>,
) -> Result<(BTreeMap<String, String>, BTreeMap<u64, u64>, u64)> {
    let mut copied = BTreeMap::new();
    let mut prefilled = BTreeMap::new();
    let mut verified_bytes = 0u64;
    if verify_header_bytes(&mut partial.file, header_bytes, data_offset, cancel)? {
        for (name, offset, nbytes) in targets {
            let Some(expected) = saved.tensor_sha256.get(name) else {
                break;
            };
            if !is_hex(expected, 64) {
                break;
            }
            let Some(end) = offset.checked_add(*nbytes) else {
                break;
            };
            if end > existing_len {
                break;
            }
            let actual = hash_file_range(&mut partial.file, *offset, *nbytes, cancel)?;
            if !actual.eq_ignore_ascii_case(expected) {
                break;
            }
            copied.insert(name.clone(), actual);
            prefilled.insert(*offset, end);
            verified_bytes = pad(end, alignment)?.min(existing_len);
            if let Some(reservation) = reservation {
                reservation.shrink_by(*nbytes);
            }
        }
    }
    if copied.is_empty() {
        partial.file.set_len(0)?;
        let _ = fs::remove_file(resume);
        verified_bytes = 0;
    } else if existing_len > verified_bytes {
        partial.file.set_len(verified_bytes)?;
    }
    partial.file.seek(SeekFrom::Start(0))?;
    Ok((copied, prefilled, verified_bytes))
}

struct ResumedPartial {
    partial: PartialFile,
    copied: BTreeMap<String, String>,
    prefilled: BTreeMap<u64, u64>,
    verified_bytes: u64,
}

struct PartialFile {
    file: File,
    path: PathBuf,
    resume_path: Option<PathBuf>,
    renamed: bool,
    keep_on_drop: bool,
}

#[cfg(unix)]
fn is_named_file(file: &File, path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let (Ok(open), Ok(named)) = (file.metadata(), fs::symlink_metadata(path)) else {
        return false;
    };
    named.is_file() && open.nlink() == 1 && open.dev() == named.dev() && open.ino() == named.ino()
}

impl PartialFile {
    fn open_locked(dest: &Path, resume_path: Option<PathBuf>, truncate: bool) -> Result<Self> {
        let path = partial_path(dest);
        let file = models::open_file(&path, true).map_err(io::Error::other)?;
        // Lock before truncating a leftover partial or touching an active writer's file.
        file.try_lock().map_err(io::Error::from)?;
        #[cfg(unix)]
        if !is_named_file(&file, &path) {
            return Err(io::Error::other("model partial changed while opening it").into());
        }
        let partial = Self {
            file,
            path,
            resume_path,
            renamed: false,
            keep_on_drop: false,
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            partial
                .file
                .set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        if truncate {
            partial.file.set_len(0)?;
        }
        Ok(partial)
    }

    fn open(dest: &Path) -> Result<Self> {
        Self::open_locked(dest, None, true)
    }

    async fn open_resumable(
        dest: &Path,
        header_sha256: &str,
        header: &OutputHeader,
        selected: &[&Tensor],
        progress: &mut DownloadProgress<'_>,
    ) -> Result<ResumedPartial> {
        let resume = resume_path(dest);
        let mut partial = Self::open_locked(dest, Some(resume.clone()), false)?;
        let existing_len = partial.file.metadata()?.len();
        let saved = if existing_len >= header.data_offset && existing_len <= header.exact_size {
            load_partial_resume(&resume, header_sha256, header)
        } else {
            None
        };
        let Some(saved) = saved else {
            if existing_len != 0 {
                partial.file.set_len(0)?;
            }
            let _ = fs::remove_file(&resume);
            return Ok(ResumedPartial {
                partial,
                copied: BTreeMap::new(),
                prefilled: BTreeMap::new(),
                verified_bytes: 0,
            });
        };

        let mut targets = Vec::with_capacity(selected.len());
        let mut offset = header.data_offset;
        for tensor in selected {
            targets.push(((*tensor).name.clone(), offset, tensor.nbytes));
            offset = pad(offset + tensor.nbytes, header.alignment)?;
        }
        let header_bytes = header.bytes.clone();
        let data_offset = header.data_offset;
        let alignment = header.alignment;
        let mut reservation = progress.reservation.take();
        partial.keep_on_drop = true;
        let (resumed, reservation) =
            blocking_progress(progress, header.exact_size, move |cancel, _| {
                let result = verify_resumable(
                    &mut partial,
                    &resume,
                    &header_bytes,
                    data_offset,
                    alignment,
                    existing_len,
                    &saved,
                    &targets,
                    cancel,
                    &mut reservation,
                );
                match result {
                    Ok((copied, prefilled, verified_bytes)) => {
                        partial.keep_on_drop = !copied.is_empty();
                        Ok((
                            ResumedPartial {
                                partial,
                                copied,
                                prefilled,
                                verified_bytes,
                            },
                            reservation,
                        ))
                    }
                    Err(RecomposeError::Cancelled) => {
                        partial.keep_on_drop = true;
                        drop(partial);
                        Err(RecomposeError::Cancelled)
                    }
                    Err(err) => {
                        partial.keep_on_drop = false;
                        drop(partial);
                        Err(err)
                    }
                }
            })
            .await?;
        progress.reservation = reservation;
        Ok(resumed)
    }

    fn install(mut self, dest: &Path, cancel: &AtomicBool) -> Result<()> {
        self.file.sync_all()?;
        check_cancelled(cancel)?;
        check_destination_dirs(dest)?;
        #[cfg(unix)]
        let dir = File::open(parent_dir(dest))?;
        #[cfg(unix)]
        if !is_named_file(&self.file, &self.path) {
            return Err(io::Error::other("model partial changed before installation").into());
        }
        fs::rename(&self.path, dest)?;
        self.renamed = true;
        if let Some(resume) = &self.resume_path {
            let _ = fs::remove_file(resume);
        }
        #[cfg(unix)]
        if let Err(error) = dir.sync_all() {
            if !matches!(
                error.kind(),
                io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported
            ) {
                return Err(error.into());
            }
        }
        Ok(())
    }
}

async fn install_partial(
    partial: PartialFile,
    dest: &Path,
    progress: &mut DownloadProgress<'_>,
) -> Result<()> {
    let dest = dest.to_path_buf();
    blocking_progress(progress, 0, move |cancel, _| partial.install(&dest, cancel)).await
}

async fn sync_file(file: &File) -> Result<()> {
    let file = file.try_clone()?;
    tokio::task::spawn_blocking(move || file.sync_data())
        .await
        .map_err(io::Error::other)??;
    Ok(())
}

impl Drop for PartialFile {
    fn drop(&mut self) {
        if !self.renamed && !self.keep_on_drop {
            #[cfg(unix)]
            if !is_named_file(&self.file, &self.path) {
                return;
            }
            let _ = fs::remove_file(&self.path);
            if let Some(resume) = &self.resume_path {
                let _ = fs::remove_file(resume);
            }
        }
    }
}

struct HashWriter<W> {
    file: W,
    digest: Sha256,
    written: u64,
}

impl<W: Write> HashWriter<W> {
    fn new(file: W) -> Self {
        Self {
            file,
            digest: Sha256::new(),
            written: 0,
        }
    }

    fn write(&mut self, data: &[u8]) -> Result<()> {
        self.file.write_all(data)?;
        self.digest.update(data);
        self.written += data.len() as u64;
        Ok(())
    }

    fn pad_to(&mut self, size: u64, cancel: &AtomicBool) -> Result<()> {
        static ZEROS: [u8; BUFFER_BYTES] = [0; BUFFER_BYTES];
        while self.written < size {
            check_cancelled(cancel)?;
            let count = (size - self.written).min(BUFFER_BYTES as u64) as usize;
            self.write(&ZEROS[..count])?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecomposeReport {
    pub output_bytes: u64,
    #[serde(default)]
    pub tensor_bytes: u64,
    pub output_sha256: String,
    pub tensor_sha256: BTreeMap<String, String>,
    pub bytes_downloaded: u64,
    pub range_requests: u64,
    pub n_layer: u32,
    pub architecture: String,
}

pub struct SiblingSource<'a> {
    pub sibling_dir: &'a Path,
    pub expected_model_fp: &'a str,
    pub expected_commit_sha: &'a str,
    pub expected_header_sha256: &'a str,
}

fn check_header_sha256(actual: &str, expected: Option<&str>) -> Result<()> {
    if expected.is_some_and(|expected| !actual.eq_ignore_ascii_case(expected)) {
        return Err(RecomposeError::Integrity(
            "split 0 header SHA-256 does not match".into(),
        ));
    }
    Ok(())
}

pub fn recomposed_size(model: &ParsedModel, spec: &StageSliceSpec) -> Result<u64> {
    let selected = select_stage_tensors(model, spec)?;
    Ok(build_recomposed_header(model, &selected)?.exact_size)
}

fn copy_tensor(
    source: &mut File,
    source_offset: u64,
    partial: &mut File,
    target_offset: u64,
    size: u64,
    cancel: &AtomicBool,
    unsynced: &mut u64,
    on_write: &mut dyn FnMut(u64),
) -> Result<String> {
    source.seek(SeekFrom::Start(source_offset))?;
    partial.seek(SeekFrom::Start(target_offset))?;
    let mut buffer = [0; BUFFER_BYTES];
    let mut digest = Sha256::new();
    let mut remaining = size;
    while remaining > 0 {
        check_cancelled(cancel)?;
        let len = remaining.min(BUFFER_BYTES as u64) as usize;
        source.read_exact(&mut buffer[..len])?;
        partial.write_all(&buffer[..len])?;
        digest.update(&buffer[..len]);
        remaining -= len as u64;
        on_write(size - remaining);
        *unsynced += len as u64;
        if *unsynced >= SYNC_BYTES {
            partial.sync_data()?;
            *unsynced = 0;
        }
    }
    Ok(hex::encode(digest.finalize()))
}

fn copy_siblings(
    partial: &mut PartialFile,
    dest: &Path,
    targets: Vec<Tensor>,
    sibling: &SiblingSource<'_>,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(u64),
    copied: &mut BTreeMap<String, String>,
    prefilled: &mut BTreeMap<u64, u64>,
    reservation: &mut Option<custom_cache::ReservationGuard>,
) -> Result<()> {
    if copied.len() >= targets.len() {
        return Ok(());
    }
    let mut done = targets
        .iter()
        .filter(|target| copied.contains_key(&target.name))
        .map(|target| target.nbytes)
        .sum();
    if done > 0 {
        on_progress(done);
    }
    let mut unsynced = 0;
    for (path, sidecar) in custom_cache::read_stage_sidecars(sibling.sibling_dir)? {
        check_cancelled(cancel)?;
        if path == dest
            || !sidecar.matches_source(
                sibling.expected_model_fp,
                sibling.expected_commit_sha,
                sibling.expected_header_sha256,
            )
        {
            continue;
        }
        let Ok(mut file) = models::open_file(&path, false) else {
            continue;
        };
        let Ok(size) = file.metadata().map(|meta| meta.len()) else {
            continue;
        };
        let Ok((header, _)) = read_local_header(&mut file, size, cancel) else {
            continue;
        };
        let tensors: BTreeMap<_, _> = header
            .tensors
            .iter()
            .map(|tensor| (tensor.name.as_str(), tensor))
            .collect();
        for target in &targets {
            check_cancelled(cancel)?;
            if copied.contains_key(&target.name) {
                continue;
            }
            let Some(tensor) = tensors.get(target.name.as_str()) else {
                continue;
            };
            let Some(expected) = sidecar.report.tensor_sha256.get(&target.name) else {
                continue;
            };
            if tensor.ggml_type != target.ggml_type
                || tensor.shape != target.shape
                || !is_hex(expected, 64)
            {
                continue;
            }
            let end = prefilled.entry(target.offset).or_insert(target.offset);
            match copy_tensor(
                &mut file,
                header.data_offset + tensor.offset,
                &mut partial.file,
                target.offset,
                target.nbytes,
                cancel,
                &mut unsynced,
                &mut |written| {
                    let new_end = target.offset + written;
                    if new_end > *end {
                        if let Some(reservation) = reservation {
                            reservation.shrink_by(new_end - *end);
                        }
                        *end = new_end;
                    }
                },
            ) {
                Ok(actual) => {
                    if actual.eq_ignore_ascii_case(expected) {
                        copied.insert(target.name.clone(), actual);
                        done += target.nbytes;
                        on_progress(done);
                    }
                }
                Err(err) => {
                    if matches!(&err, RecomposeError::Io(io_err) if is_enospc(io_err)) {
                        return Err(err);
                    }
                }
            }
        }
        if copied.len() == targets.len() {
            break;
        }
    }
    check_cancelled(cancel)?;
    partial.file.seek(SeekFrom::Start(0))?;
    Ok(())
}

fn download_concurrency() -> usize {
    parse_concurrency(
        std::env::var("PUBLICOMPUTE_DOWNLOAD_CONCURRENCY")
            .ok()
            .as_deref(),
    )
}

fn parse_concurrency(value: Option<&str>) -> usize {
    value
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(DEFAULT_HTTP_RANGE_CONCURRENCY)
        .clamp(1, MAX_HTTP_RANGE_CONCURRENCY)
}

// Positioned I/O lets streams share one handle without racing on its cursor.
#[cfg(unix)]
fn write_all_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, offset)
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_write(file, buf, offset)?;
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_read(file, buf, offset)?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

/// Flushes and records finished tensors once enough new bytes have landed.
async fn sync_due(
    sync: Option<&File>,
    checkpoint: Option<&ResumeCheckpoint>,
    written: u64,
    synced: &mut u64,
    tensor_sha256: &BTreeMap<String, String>,
) -> Result<()> {
    let Some(file) = sync.filter(|_| written - *synced >= SYNC_BYTES) else {
        return Ok(());
    };
    sync_file(file).await?;
    *synced = written;
    if let Some(checkpoint) = checkpoint.filter(|_| !tensor_sha256.is_empty()) {
        if let Err(error) = save_checkpoint(checkpoint, tensor_sha256).await {
            if is_enospc(&error) {
                return Err(RecomposeError::Io(error));
            }
            tracing::warn!(
                path = %checkpoint.path.display(),
                %error,
                "could not update partial download resume checkpoint"
            );
        }
    }
    Ok(())
}

/// Polls all tasks inside the caller's task; the first error drops the rest, which
/// aborts their requests at once.
async fn try_join_all<F: Future<Output = Result<()>>>(tasks: Vec<F>) -> Result<()> {
    let mut tasks: Vec<Pin<Box<F>>> = tasks.into_iter().map(Box::pin).collect();
    std::future::poll_fn(|cx| {
        let mut i = 0;
        while i < tasks.len() {
            match tasks[i].as_mut().poll(cx) {
                Poll::Ready(Ok(())) => {
                    tasks.swap_remove(i);
                }
                Poll::Ready(Err(error)) => return Poll::Ready(Err(error)),
                Poll::Pending => i += 1,
            }
        }
        if tasks.is_empty() {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    })
    .await
}

/// Ranges finish out of order, but the file digest and each tensor digest must see
/// bytes in file order. The frontier re-reads finished ranges from the partial, in
/// plan order, so the digests match a sequential download exactly.
struct Frontier<'a> {
    next: usize,
    written: &'a mut u64,
    digest: &'a mut Sha256,
    tensor_digest: Sha256,
    tensor_sha256: &'a mut BTreeMap<String, String>,
    synced: &'a mut u64,
    buf: Vec<u8>,
}

/// Shared by the streams of one run of remote tensors. Everything runs in one task, so
/// the locks are never contended; they only keep the future `Send`.
struct ParallelGroup<'a, 'p> {
    plans: &'a [RangePlan],
    remote: &'a [&'a Tensor],
    data_offsets: &'a [u64],
    file: &'a File,
    cancel: &'a AtomicBool,
    alignment: u64,
    prefilled: &'a BTreeMap<u64, u64>,
    checkpoint: Option<&'a ResumeCheckpoint>,
    // Output offset of each remote tensor.
    out_start: Vec<u64>,
    next_plan: AtomicUsize,
    done: Vec<AtomicBool>,
    // Progress before the group, plus the bytes the group has landed so far.
    base: u64,
    total: u64,
    progress: Mutex<(&'a mut DownloadProgress<'p>, u64)>,
    frontier: tokio::sync::Mutex<Frontier<'a>>,
}

impl ParallelGroup<'_, '_> {
    fn out_offset(&self, tensor_idx: usize, source_pos: u64) -> u64 {
        let tensor = self.remote[tensor_idx];
        self.out_start[tensor_idx] + source_pos - (self.data_offsets[tensor.file_idx] + tensor.offset)
    }

    fn landed(&self, bytes: u64, new_bytes: u64) {
        let mut guard = self.progress.lock().unwrap();
        let (progress, written) = &mut *guard;
        progress.wrote(new_bytes);
        *written += bytes;
        progress.report(self.base + *written, self.total);
    }

    /// Takes plans in order until none are left, so the frontier never waits for a
    /// plan that no stream has started.
    async fn stream(&self, source: &mut impl RangeSource) -> Result<()> {
        loop {
            check_cancelled(self.cancel)?;
            let idx = self.next_plan.fetch_add(1, Ordering::Relaxed);
            let Some(plan) = self.plans.get(idx) else {
                return Ok(());
            };
            self.fetch(source, plan).await?;
            self.done[idx].store(true, Ordering::Release);
            self.advance().await?;
        }
    }

    async fn fetch(&self, source: &mut impl RangeSource, plan: &RangePlan) -> Result<()> {
        let mut pos = plan.start;
        let mut item_idx = 0;
        source
            .read_range(
                plan.file_idx,
                plan.start..plan.end_inclusive + 1,
                |mut data| {
                    check_cancelled(self.cancel)?;
                    while !data.is_empty() {
                        let item = plan
                            .items
                            .get(item_idx)
                            .ok_or_else(|| http("extra range data"))?;
                        if pos < item.start {
                            let skip = (item.start - pos).min(data.len() as u64) as usize;
                            pos += skip as u64;
                            data = &data[skip..];
                            continue;
                        }
                        let len = (item.end - pos).min(data.len() as u64) as usize;
                        let (weights, rest) = data.split_at(len);
                        let at = self.out_offset(item.tensor_idx, pos);
                        write_all_at(self.file, weights, at)?;
                        // A rejected local copy may already have written a prefix of the tensor.
                        let existing_end = self
                            .prefilled
                            .range(..=at)
                            .next_back()
                            .map_or(at, |(_, end)| (*end).clamp(at, at + len as u64));
                        self.landed(len as u64, at + len as u64 - existing_end);
                        pos += len as u64;
                        data = rest;
                        if pos == item.end {
                            item_idx += 1;
                            if item.completes_tensor {
                                let end = self.out_start[item.tensor_idx]
                                    + self.remote[item.tensor_idx].nbytes;
                                let padding = pad(end, self.alignment)? - end;
                                self.landed(padding, padding);
                            }
                        }
                    }
                    Ok(())
                },
            )
            .await?;
        if pos != plan.end_inclusive + 1 {
            return Err(http("incomplete range data"));
        }
        Ok(())
    }

    /// Hashes every finished plan at the head of the queue. Whoever finishes a plan
    /// calls this, so the last finisher always drains the queue.
    async fn advance(&self) -> Result<()> {
        let mut guard = self.frontier.lock().await;
        let f = &mut *guard;
        while f.next < self.plans.len() && self.done[f.next].load(Ordering::Acquire) {
            self.hash_plan(f).await?;
            f.next += 1;
            sync_due(
                Some(self.file),
                self.checkpoint,
                *f.written,
                f.synced,
                f.tensor_sha256,
            )
            .await?;
        }
        Ok(())
    }

    async fn hash_plan(&self, f: &mut Frontier<'_>) -> Result<()> {
        static ZEROS: [u8; BUFFER_BYTES] = [0; BUFFER_BYTES];
        for item in &self.plans[f.next].items {
            if self.out_offset(item.tensor_idx, item.start) != *f.written {
                return Err(RecomposeError::Integrity(
                    "parallel ranges were hashed out of order".into(),
                ));
            }
            let mut left = item.end - item.start;
            let mut since_yield = 0;
            while left != 0 {
                check_cancelled(self.cancel)?;
                let len = left.min(BUFFER_BYTES as u64) as usize;
                read_exact_at(self.file, &mut f.buf[..len], *f.written)?;
                f.digest.update(&f.buf[..len]);
                f.tensor_digest.update(&f.buf[..len]);
                *f.written += len as u64;
                left -= len as u64;
                since_yield += len;
                if since_yield >= 4 * 1024 * 1024 {
                    tokio::task::yield_now().await;
                    since_yield = 0;
                }
            }
            if item.completes_tensor {
                f.tensor_sha256.insert(
                    self.remote[item.tensor_idx].name.clone(),
                    hex::encode(f.tensor_digest.finalize_reset()),
                );
                // Padding is zero in the output and in both digests.
                let end = pad(*f.written, self.alignment)?;
                while *f.written < end {
                    let len = (end - *f.written).min(BUFFER_BYTES as u64) as usize;
                    write_all_at(self.file, &ZEROS[..len], *f.written)?;
                    f.digest.update(&ZEROS[..len]);
                    *f.written += len as u64;
                }
            }
        }
        Ok(())
    }
}

/// Downloads `plans` over one connection per fork, writing each piece at its final
/// offset. `file` must share its cursor with `output`'s file, which is left at the end.
#[allow(clippy::too_many_arguments)]
async fn write_parallel<S: RangeSource, W>(
    source: &mut S,
    mut forks: Vec<S>,
    plans: &[RangePlan],
    remote: &[&Tensor],
    model: &ParsedModel,
    header: &OutputHeader,
    prefilled: &BTreeMap<u64, u64>,
    file: &File,
    output: &mut HashWriter<W>,
    tensor_sha256: &mut BTreeMap<String, String>,
    synced: &mut u64,
    checkpoint: Option<&ResumeCheckpoint>,
    local_remaining: u64,
    progress: &mut DownloadProgress<'_>,
) -> Result<()> {
    let mut out_start = Vec::with_capacity(remote.len());
    let mut end = output.written;
    for tensor in remote {
        out_start.push(end);
        end = pad(end + tensor.nbytes, header.alignment)?;
    }
    let cancel = progress.cancel;
    let HashWriter {
        digest, written, ..
    } = output;
    let group = ParallelGroup {
        plans,
        remote,
        data_offsets: &model.data_offsets,
        file,
        cancel,
        alignment: header.alignment,
        prefilled,
        checkpoint,
        out_start,
        next_plan: AtomicUsize::new(0),
        done: plans.iter().map(|_| AtomicBool::new(false)).collect(),
        base: *written + local_remaining,
        total: header.exact_size,
        progress: Mutex::new((progress, 0)),
        frontier: tokio::sync::Mutex::new(Frontier {
            next: 0,
            written,
            digest,
            tensor_digest: Sha256::new(),
            tensor_sha256,
            synced,
            buf: vec![0; BUFFER_BYTES],
        }),
    };
    let streams = forks.iter_mut().map(|fork| group.stream(fork)).collect();
    let result = until_cancelled(cancel, try_join_all(streams)).await;
    for fork in &forks {
        source.absorb(fork.stats());
    }
    result??;
    let frontier = group.frontier.into_inner();
    if frontier.next != plans.len() || *frontier.written != end {
        return Err(RecomposeError::Integrity(
            "parallel download left the output incomplete".into(),
        ));
    }
    let mut cursor = file;
    cursor.seek(SeekFrom::Start(end))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn write_stage(
    source: &mut impl RangeSource,
    model: &ParsedModel,
    selected: &[&Tensor],
    header: &OutputHeader,
    options: &RecomposeOptions,
    workers: usize,
    file: impl Read + Write + Send,
    sync: Option<&File>,
    tensor_sha256: &mut BTreeMap<String, String>,
    prefilled: &BTreeMap<u64, u64>,
    checkpoint: Option<&ResumeCheckpoint>,
    progress: &mut DownloadProgress<'_>,
) -> Result<String> {
    let mut output = HashWriter::new(file);
    output.write(&header.bytes)?;
    output.pad_to(header.data_offset, progress.cancel)?;
    progress.wrote(output.written);
    let mut local_remaining: u64 = selected
        .iter()
        .filter(|tensor| tensor_sha256.contains_key(&tensor.name))
        .map(|tensor| tensor.nbytes)
        .sum();
    progress.report(output.written + local_remaining, header.exact_size);
    let mut synced = 0;
    let mut tensor_digest = Sha256::new();
    let mut pending = selected;
    while let Some(tensor) = pending.first() {
        check_cancelled(progress.cancel)?;
        if tensor_sha256.contains_key(&tensor.name) {
            let mut buffer = [0; BUFFER_BYTES];
            let mut remaining = tensor.nbytes;
            let mut since_yield = 0;
            while remaining != 0 {
                check_cancelled(progress.cancel)?;
                let len = remaining.min(BUFFER_BYTES as u64) as usize;
                output.file.read_exact(&mut buffer[..len])?;
                output.digest.update(&buffer[..len]);
                output.written += len as u64;
                local_remaining -= len as u64;
                remaining -= len as u64;
                since_yield += len;
                if since_yield >= 4 * 1024 * 1024 {
                    tokio::task::yield_now().await;
                    since_yield = 0;
                }
            }
            let before = output.written;
            output.pad_to(pad(before, header.alignment)?, progress.cancel)?;
            progress.wrote(output.written - before);
            sync_due(sync, checkpoint, output.written, &mut synced, tensor_sha256).await?;
            progress.report(output.written + local_remaining, header.exact_size);
            pending = &pending[1..];
            continue;
        }
        // Keep reused tensors outside coalesced HTTP ranges.
        let count = pending
            .iter()
            .take_while(|tensor| !tensor_sha256.contains_key(&tensor.name))
            .count();
        let remote = &pending[..count];
        let plans: Vec<_> = plan_ranges(remote, &model.data_offsets, options).collect();
        // One range gains nothing from forking. Streams write by position, so they need the
        // real file handle; a generic writer is always filled sequentially.
        let forks = sync
            .filter(|_| workers > 1 && plans.len() > 1)
            .and_then(|_| (0..workers.min(plans.len())).map(|_| source.fork()).collect());
        if let (Some(forks), Some(file)) = (forks, sync) {
            write_parallel(
                source,
                forks,
                &plans,
                remote,
                model,
                header,
                prefilled,
                file,
                &mut output,
                tensor_sha256,
                &mut synced,
                checkpoint,
                local_remaining,
                progress,
            )
            .await?;
            pending = &pending[count..];
            continue;
        }
        for plan in &plans {
            let mut pos = plan.start;
            let mut item_idx = 0;
            until_cancelled(
                progress.cancel,
                source.read_range(
                    plan.file_idx,
                    plan.start..plan.end_inclusive + 1,
                    |mut data| {
                        check_cancelled(progress.cancel)?;
                        while !data.is_empty() {
                            let item = plan
                                .items
                                .get(item_idx)
                                .ok_or_else(|| http("extra range data"))?;
                            if pos < item.start {
                                let skip = (item.start - pos).min(data.len() as u64) as usize;
                                pos += skip as u64;
                                data = &data[skip..];
                                continue;
                            }
                            let len = (item.end - pos).min(data.len() as u64) as usize;
                            let (weights, rest) = data.split_at(len);
                            let before = output.written;
                            output.write(weights)?;
                            // A remote chunk fits inside one tensor. A rejected local copy
                            // may already have written a prefix of that tensor.
                            let existing_end = prefilled
                                .range(..=before)
                                .next_back()
                                .map_or(before, |(_, end)| (*end).clamp(before, output.written));
                            progress.wrote(output.written - existing_end);
                            tensor_digest.update(weights);
                            pos += len as u64;
                            data = rest;
                            if pos == item.end {
                                item_idx += 1;
                                if item.completes_tensor {
                                    tensor_sha256.insert(
                                        remote[item.tensor_idx].name.clone(),
                                        hex::encode(tensor_digest.finalize_reset()),
                                    );
                                    let before = output.written;
                                    output.pad_to(
                                        pad(before, header.alignment)?,
                                        progress.cancel,
                                    )?;
                                    progress.wrote(output.written - before);
                                }
                            }
                        }
                        progress.report(output.written + local_remaining, header.exact_size);
                        Ok(())
                    },
                ),
            )
            .await??;
            if pos != plan.end_inclusive + 1 {
                return Err(http("incomplete range data"));
            }
            sync_due(sync, checkpoint, output.written, &mut synced, tensor_sha256).await?;
        }
        pending = &pending[count..];
    }
    if output.written != header.exact_size {
        return Err(RecomposeError::Integrity(
            "incorrect recomposed file length".into(),
        ));
    }
    Ok(hex::encode(output.digest.finalize()))
}

pub async fn recompose(
    source: &mut impl RangeSource,
    spec: &StageSliceSpec,
    dest: &Path,
    space: &impl SpaceChecker,
    options: &RecomposeOptions,
) -> Result<RecomposeReport> {
    let cancel = AtomicBool::new(false);
    let mut on_progress = |_, _| {};
    let mut progress = DownloadProgress::new(&cancel, &mut on_progress, 0, 0);
    let initial = source.stats();
    let model = inspect_model(source).await?;
    let mut report = recompose_model_with_progress(
        source,
        &model,
        spec,
        dest,
        space,
        options,
        None,
        &mut progress,
    )
    .await?;
    let stats = source.stats();
    report.bytes_downloaded = stats.bytes - initial.bytes;
    report.range_requests = stats.requests - initial.requests;
    Ok(report)
}

/// Recompose one layer slice (slice-first) or a complementary range for full-model completion.
/// Reuses SHA-256-verified sibling tensors before issuing remote Range requests.
pub async fn recompose_model_with_progress(
    source: &mut impl RangeSource,
    model: &ParsedModel,
    spec: &StageSliceSpec,
    dest: &Path,
    space: &dyn SpaceChecker,
    options: &RecomposeOptions,
    sibling: Option<SiblingSource<'_>>,
    progress: &mut DownloadProgress<'_>,
) -> Result<RecomposeReport> {
    recompose_model(
        source,
        model,
        spec,
        dest,
        space,
        options,
        sibling,
        progress,
        download_concurrency(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn recompose_model(
    source: &mut impl RangeSource,
    model: &ParsedModel,
    spec: &StageSliceSpec,
    dest: &Path,
    space: &dyn SpaceChecker,
    options: &RecomposeOptions,
    sibling: Option<SiblingSource<'_>>,
    progress: &mut DownloadProgress<'_>,
    workers: usize,
) -> Result<RecomposeReport> {
    check_cancelled(progress.cancel)?;
    check_header_sha256(
        &model.info.header_sha256,
        spec.expected_header_sha256.as_deref(),
    )?;
    if options.max_range_bytes == 0 {
        return Err(RecomposeError::InvalidStage(
            "range size must be positive".into(),
        ));
    }
    let initial = source.stats();
    let selected = select_stage_tensors(model, spec)?;
    let header = build_recomposed_header(model, &selected)?;
    prepare_destination(dest)?;
    let ResumedPartial {
        mut partial,
        mut copied,
        mut prefilled,
        verified_bytes,
    } = PartialFile::open_resumable(dest, &model.info.header_sha256, &header, &selected, progress)
        .await?;
    let required = header.exact_size.saturating_add(options.disk_reserve_bytes);
    let extra_needed = header.exact_size.saturating_sub(verified_bytes);
    if let Err(err) = check_space(space, dest, extra_needed, options.disk_reserve_bytes) {
        partial.keep_on_drop = false;
        drop(partial);
        return Err(err);
    }
    progress.report(verified_bytes, header.exact_size);
    if let Some(sibling) = sibling {
        if sibling.sibling_dir != parent_dir(dest)
            || !is_hex(sibling.expected_model_fp, 64)
            || !is_hex(sibling.expected_commit_sha, 40)
            || !is_hex(sibling.expected_header_sha256, 64)
        {
            partial.keep_on_drop = false;
            return Err(RecomposeError::InvalidStage(
                "invalid sibling source identity or directory".into(),
            ));
        }
        if let Err(err) = check_header_sha256(
            &model.info.header_sha256,
            Some(sibling.expected_header_sha256),
        ) {
            partial.keep_on_drop = false;
            return Err(err);
        }
        if copied.len() < selected.len() {
            let mut offset = header.data_offset;
            let mut targets = Vec::with_capacity(selected.len());
            for tensor in &selected {
                targets.push(Tensor {
                    offset,
                    ..(*tensor).clone()
                });
                offset = pad(offset + tensor.nbytes, header.alignment)?;
            }
            let dest_buf = dest.to_path_buf();
            let dir = sibling.sibling_dir.to_path_buf();
            let model_fp = sibling.expected_model_fp.to_owned();
            let commit = sibling.expected_commit_sha.to_owned();
            let header_sha = sibling.expected_header_sha256.to_owned();
            let mut reservation = progress.reservation.take();
            (partial, copied, prefilled, progress.reservation) =
                blocking_progress(progress, header.exact_size, move |cancel, on_progress| {
                    let sibling = SiblingSource {
                        sibling_dir: &dir,
                        expected_model_fp: &model_fp,
                        expected_commit_sha: &commit,
                        expected_header_sha256: &header_sha,
                    };
                    if let Err(err) = copy_siblings(
                        &mut partial,
                        &dest_buf,
                        targets,
                        &sibling,
                        cancel,
                        on_progress,
                        &mut copied,
                        &mut prefilled,
                        &mut reservation,
                    ) {
                        partial.keep_on_drop = false;
                        drop(partial);
                        return Err(err);
                    }
                    Ok((partial, copied, prefilled, reservation))
                })
                .await
                .map_err(|err| map_enospc(err, required, space, dest))?;
        }
    }
    partial.keep_on_drop = false;
    let options = RecomposeOptions {
        max_range_bytes: options.max_range_bytes.min(SYNC_BYTES),
        ..*options
    };
    let checkpoint = ResumeCheckpoint {
        path: resume_path(dest),
        header_sha256: model.info.header_sha256.clone(),
        exact_size: header.exact_size,
        alignment: header.alignment,
        data_offset: header.data_offset,
    };
    let file = partial.file.try_clone()?;
    let output_sha256 = match write_stage(
        source,
        model,
        &selected,
        &header,
        &options,
        workers,
        &mut partial.file,
        Some(&file),
        &mut copied,
        &prefilled,
        Some(&checkpoint),
        progress,
    )
    .await
    {
        Ok(sha) => sha,
        Err(err) => {
            if matches!(&err, RecomposeError::Io(io_err) if is_enospc(io_err)) {
                partial.keep_on_drop = false;
                drop(file);
                drop(partial);
                return Err(map_enospc(err, required, space, dest));
            }
            if matches!(err, RecomposeError::Cancelled | RecomposeError::Http(_))
                && !copied.is_empty()
            {
                if let Err(save_err) = sync_and_save_checkpoint(&file, &checkpoint, &copied).await {
                    if is_enospc(&save_err) {
                        partial.keep_on_drop = false;
                        drop(file);
                        drop(partial);
                        return Err(map_enospc(
                            RecomposeError::Io(save_err),
                            required,
                            space,
                            dest,
                        ));
                    }
                    tracing::warn!(
                        path = %checkpoint.path.display(),
                        %save_err,
                        "could not save partial download resume checkpoint"
                    );
                } else {
                    partial.keep_on_drop = true;
                }
            }
            return Err(err);
        }
    };
    drop(file);
    install_partial(partial, dest, progress)
        .await
        .map_err(|err| map_enospc(err, required, space, dest))?;
    let stats = source.stats();
    Ok(RecomposeReport {
        output_bytes: header.exact_size,
        tensor_bytes: selected.iter().map(|tensor| tensor.nbytes).sum(),
        output_sha256,
        tensor_sha256: copied,
        bytes_downloaded: stats.bytes - initial.bytes,
        range_requests: stats.requests - initial.requests,
        n_layer: model.info.n_layer,
        architecture: model.info.architecture.clone(),
    })
}

fn read_local_header(file: &mut File, size: u64, cancel: &AtomicBool) -> Result<(Header, Vec<u8>)> {
    let mut bytes = Vec::new();
    let limit = size.min(MAX_HEADER_BYTES as u64);
    let mut target = FIRST_HEADER_BYTES.min(limit);
    loop {
        let start = bytes.len();
        bytes.resize(target as usize, 0);
        for chunk in bytes[start..].chunks_mut(BUFFER_BYTES) {
            check_cancelled(cancel)?;
            file.read_exact(chunk)?;
        }
        match parse_header(&bytes, size, 0) {
            Ok(header) => return Ok((header, bytes)),
            Err(RecomposeError::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof => {
                if target == limit {
                    return Err(invalid("truncated header or header exceeds 32 MiB"));
                }
                target = (target * 2).min(limit);
            }
            Err(error) => return Err(error),
        }
    }
}

fn routed_expert_layer(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, suffix) = rest.split_once('.')?;
    (suffix.starts_with("ffn_") && suffix.contains("_exps")).then_some(layer)
}

/// Match routed MoE expert tensors (`blk.<L>.ffn_*_exps*`) that live in host RAM under `--offload-experts-cpu`.
#[cfg(test)]
pub(crate) fn is_routed_expert_tensor(name: &str) -> bool {
    routed_expert_layer(name).is_some()
}

fn local_header(path: &Path) -> Result<(Header, Vec<u8>)> {
    let mut file = models::open_file(path, false).map_err(io::Error::other)?;
    let size = file.metadata()?.len();
    read_local_header(&mut file, size, &AtomicBool::new(false))
}

/// Return `(name, absolute_file_offset, nbytes)` for every tensor in a local GGUF file.
pub(crate) fn local_gguf_tensors(path: &Path) -> Result<Vec<(String, u64, u64)>> {
    let (header, _) = local_header(path)?;
    Ok(header
        .tensors
        .into_iter()
        .map(|t| (t.name, header.data_offset.saturating_add(t.offset), t.nbytes))
        .collect())
}

/// Draft block tensors of a qwen4exp model, named `blk.<layer>.<name>.weight`.
const QWEN4_MTP_TENSORS: [&str; 30] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "attn_q_norm",
    "attn_k_norm",
    "indexer.q_proj",
    "indexer.k_proj",
    "indexer.q_norm",
    "indexer.k_norm",
    "ffn_gate_inp",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "ffn_gate_inp_shexp",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_down_shexp",
    "hc_attn_norm",
    "hc_attn_up",
    "hc_attn_down_inject",
    "hc_ffn_norm",
    "hc_ffn_up",
    "hc_ffn_down_inject",
    "nextn.eh_proj",
    "nextn.enorm",
    "nextn.hnorm",
    "nextn.hc_head_norm",
    "nextn.hc_head_down",
    "nextn.hc_head_up",
];

/// Draft block weight tensors of a nemochonk model, named `blk.<layer>.<name>.weight`.
const NEMOCHONK_MTP_WEIGHT_TENSORS: [&str; 23] = [
    "attn_norm",
    "nextn.eh_proj",
    "nextn.enorm",
    "nextn.hnorm",
    "nextn.shared_head_norm",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "indexer.q_norm",
    "indexer.k_norm",
    "indexer.attn_q_b",
    "indexer.attn_k",
    "indexer.proj",
    "ffn_norm",
    "ffn_gate_inp",
    "ffn_latent_down",
    "ffn_latent_up",
    "ffn_routed_norm",
    "ffn_up_exps",
    "ffn_down_exps",
    "ffn_up_shexp",
    "ffn_down_shexp",
];

/// Draft block bias tensors of a nemochonk model, named `blk.<layer>.<name>.bias`.
const NEMOCHONK_MTP_BIAS_TENSORS: [&str; 3] = [
    "indexer.q_norm",
    "indexer.k_norm",
    "exp_probs_b",
];

/// Pre-load check for `qwen4exp`/`nemochonk` fused MTP tails (1 predictive layer, embedding shapes,
/// required draft tensors, no unknown `nextn.`/`n_layer` tensors) so bad custom weights fail before load.
pub fn verify_fused_mtp_tail_file(path: &Path) -> Result<()> {
    let (header, bytes) = local_header(path)?;
    let Some((KV_STRING, raw)) = header.value(&bytes, "general.architecture") else {
        return Err(invalid("missing or invalid general.architecture"));
    };
    let arch = &raw[8..];
    if !matches!(arch, b"qwen4exp" | b"nemochonk") {
        return Err(invalid(format!(
            "fused MTP does not support the {:?} architecture",
            String::from_utf8_lossy(arch)
        )));
    }
    let arch_str = std::str::from_utf8(arch).unwrap();
    let key = |name: &str| header.uint(&bytes, &format!("{arch_str}.{name}"), KV_U32);
    if key("nextn_predict_layers")? != Some(1) {
        return Err(invalid("fused MTP needs one predictive layer"));
    }
    let block_count = key("block_count")?
        .filter(|&count| count > 1)
        .ok_or_else(|| invalid("missing or invalid block_count"))?;
    let n_layer = block_count - 1;
    let shape = |name: &str| {
        header
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .map(|tensor| tensor.shape.as_slice())
    };
    let width = key("embedding_length")?.map(u64::from);
    let embedding = shape("token_embd.weight")
        .ok_or_else(|| invalid("fused MTP needs token_embd.weight on the tail"))?;
    if !matches!(*embedding, [n, vocabulary] if Some(n) == width && vocabulary > 0) {
        return Err(invalid("token_embd.weight has an invalid shape"));
    }
    if shape("output.weight").is_some_and(|output| output != embedding) {
        return Err(invalid("output.weight has an invalid shape"));
    }
    let prefix = format!("blk.{n_layer}.");
    let (mut missing, optional_tensor): (HashSet<String>, Option<String>) = if arch == b"qwen4exp"
    {
        (
            QWEN4_MTP_TENSORS
                .iter()
                .map(|name| format!("{prefix}{name}.weight"))
                .chain(["norm", "down", "up"].map(|part| format!("output_hc_{part}.weight")))
                .collect(),
            None,
        )
    } else {
        (
            NEMOCHONK_MTP_WEIGHT_TENSORS
                .iter()
                .map(|name| format!("{prefix}{name}.weight"))
                .chain(
                    NEMOCHONK_MTP_BIAS_TENSORS
                        .iter()
                        .map(|name| format!("{prefix}{name}.bias")),
                )
                .chain(["output_norm.weight", "hc_head_read.weight"].map(String::from))
                .collect(),
            Some(format!("{prefix}ffn_pre_exp_norm.weight")),
        )
    };
    for tensor in &header.tensors {
        let name = tensor.name.as_str();
        let layer = tensor_layer(name, block_count)?;
        let known = missing.remove(name) || optional_tensor.as_deref() == Some(name);
        if !known && (layer == Some(n_layer) || name.contains("nextn.")) {
            return Err(invalid(format!("unexpected draft tensor {name:?}")));
        }
    }
    if let Some(name) = missing.iter().min() {
        return Err(invalid(format!("missing draft tensor {name}")));
    }
    Ok(())
}

pub(crate) fn is_routed_expert_tensor_in_range(name: &str, range: Range<u32>) -> bool {
    routed_expert_layer(name)
        .and_then(|idx| idx.parse::<u32>().ok())
        .is_some_and(|layer| range.contains(&layer))
}

pub(crate) fn local_stage_gpu_bytes_with_offload(
    path: &Path,
    offload_layers: Option<Range<u32>>,
) -> Result<u64> {
    let (header, _) = local_header(path)?;
    Ok(header
        .tensors
        .iter()
        .filter(|tensor| {
            !tensor.name.starts_with("per_layer_token_embd.")
                && !offload_layers
                    .as_ref()
                    .is_some_and(|range| is_routed_expert_tensor_in_range(&tensor.name, range.clone()))
        })
        .map(|tensor| tensor.nbytes)
        .sum())
}

fn hash_rest(
    file: &mut File,
    digest: &mut Sha256,
    mut hashed: u64,
    size: u64,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(u64),
) -> Result<u64> {
    let mut buffer = [0; BUFFER_BYTES];
    loop {
        check_cancelled(cancel)?;
        let len = file.read(&mut buffer)?;
        if len == 0 {
            return Ok(hashed);
        }
        digest.update(&buffer[..len]);
        hashed += len as u64;
        if hashed > size {
            return Err(RecomposeError::Integrity(
                "file exceeds the expected length".into(),
            ));
        }
        on_progress(hashed.min(size.saturating_sub(1)));
    }
}

pub fn verify_recomposed_gguf(path: &Path, report: &RecomposeReport) -> Result<()> {
    verify_recomposed_gguf_cancellable(path, report, &AtomicBool::new(false), &mut |_| {})
}

pub fn verify_recomposed_gguf_cancellable(
    path: &Path,
    report: &RecomposeReport,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(u64),
) -> Result<()> {
    check_cancelled(cancel)?;
    let mut file = models::open_file(path, false).map_err(io::Error::other)?;
    let size = file.metadata()?.len();
    if size != report.output_bytes {
        return Err(RecomposeError::Integrity("incorrect file length".into()));
    }
    let (header, bytes) = read_local_header(&mut file, size, cancel)?;
    if size != header.padded_end || header.kvs.iter().any(|kv| kv.key.starts_with("split.")) {
        return Err(RecomposeError::Integrity(
            "unexpected recomposed GGUF layout".into(),
        ));
    }
    let mut expected_offset = 0u64;
    for tensor in &header.tensors {
        check_cancelled(cancel)?;
        if tensor.offset != expected_offset {
            return Err(RecomposeError::Integrity(
                "non-contiguous tensor offsets in recomposed GGUF".into(),
            ));
        }
        let end = expected_offset
            .checked_add(tensor.nbytes)
            .ok_or_else(|| RecomposeError::Integrity("tensor offset overflow".into()))?;
        expected_offset = pad(end, header.alignment)?;
    }
    let mut digest = Sha256::new();
    digest.update(&bytes);
    on_progress((bytes.len() as u64).min(size.saturating_sub(1)));
    let hashed = hash_rest(
        &mut file,
        &mut digest,
        bytes.len() as u64,
        size,
        cancel,
        on_progress,
    )?;
    if hashed != size || !hex::encode(digest.finalize()).eq_ignore_ascii_case(&report.output_sha256)
    {
        return Err(RecomposeError::Integrity(
            "incorrect file SHA-256 or length".into(),
        ));
    }
    on_progress(size);
    Ok(())
}

pub(crate) async fn verify_cached_gguf(
    path: &Path,
    report: &RecomposeReport,
    cached_stamp: &FileStamp,
    progress: &mut DownloadProgress<'_>,
) -> Result<Option<FileStamp>> {
    check_cancelled(progress.cancel)?;
    let Some(stamp) = file_stamp(path, report.output_bytes)? else {
        return Ok(None);
    };
    if stamp == *cached_stamp {
        progress.report(report.output_bytes, report.output_bytes);
        return Ok(Some(stamp));
    }
    let path = path.to_path_buf();
    let report = report.clone();
    blocking_progress(progress, report.output_bytes, move |cancel, on_progress| {
        let verified = verify_recomposed_gguf_cancellable(&path, &report, cancel, &mut |done| {
            on_progress(done.min(report.output_bytes.saturating_sub(1)));
        });
        match verified {
            Ok(()) if file_stamp(&path, report.output_bytes)? == Some(stamp.clone()) => {
                on_progress(report.output_bytes);
                Ok(Some(stamp))
            }
            Err(RecomposeError::Cancelled) => Err(RecomposeError::Cancelled),
            _ => Ok(None),
        }
    })
    .await
}

/// A tail with the fused draft block is a different file from the same range without it.
pub fn stage_cache_filename(
    layer_start: u32,
    layer_end: u32,
    is_head: bool,
    is_tail: bool,
    include_mtp: bool,
) -> String {
    let head = if is_head { "_h" } else { "" };
    let tail = if is_tail { "_t" } else { "" };
    let draft = if is_tail && include_mtp { "_mtp" } else { "" };
    format!("stage_{layer_start}_{layer_end}{head}{tail}{draft}.gguf")
}

pub fn custom_stage_paths(
    models_dir: &Path,
    model_fp_16hex: &str,
    layer_start: u32,
    layer_end: u32,
    is_head: bool,
    is_tail: bool,
    include_mtp: bool,
) -> Result<(PathBuf, PathBuf)> {
    if model_fp_16hex.len() != 16 || !model_fp_16hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(RecomposeError::InvalidStage(
            "expected a 16-digit hex model fingerprint".into(),
        ));
    }
    let gguf = models_dir
        .join("custom")
        .join(model_fp_16hex)
        .join(stage_cache_filename(
            layer_start,
            layer_end,
            is_head,
            is_tail,
            include_mtp,
        ));
    let report = gguf.with_extension("json");
    Ok((gguf, report))
}

pub async fn download_external_ple(
    client: &HttpDownloadClient,
    url: &str,
    expected_sha256: &str,
    expected_size: u64,
    dest: &Path,
    space: &impl SpaceChecker,
) -> Result<()> {
    let cancel = AtomicBool::new(false);
    let mut on_progress = |_, _| {};
    let mut progress = DownloadProgress::new(&cancel, &mut on_progress, 0, 0);
    download_external_ple_with_progress(
        client,
        url,
        expected_sha256,
        expected_size,
        dest,
        space,
        None,
        &mut progress,
    )
    .await
    .map(|_| ())
}

pub(crate) async fn verify_cached_file(
    dest: &Path,
    expected_sha256: &str,
    expected_size: u64,
    cached: Option<&custom_cache::FileSidecar>,
    progress: &mut DownloadProgress<'_>,
) -> Result<Option<FileStamp>> {
    check_cancelled(progress.cancel)?;
    if let Some(stamp) = file_stamp(dest, expected_size)? {
        if cached.is_some_and(|cached| {
            cached.file_stamp == stamp
                && cached.size == expected_size
                && cached.sha256.eq_ignore_ascii_case(expected_sha256)
                && dest
                    .file_name()
                    .is_some_and(|name| name == cached.local_name.as_str())
        }) {
            progress.report(expected_size, expected_size);
            return Ok(Some(stamp));
        }
        let path = dest.to_path_buf();
        let sha256 = expected_sha256.to_owned();
        let previous = stamp.clone();
        let valid = blocking_progress(progress, expected_size, move |cancel, on_progress| {
            let Ok(mut file) = models::open_file(&path, false) else {
                return Ok(false);
            };
            let mut digest = Sha256::new();
            let hashed = hash_rest(
                &mut file,
                &mut digest,
                0,
                expected_size,
                cancel,
                on_progress,
            );
            match hashed {
                Ok(len) => Ok(len == expected_size
                    && hex::encode(digest.finalize()).eq_ignore_ascii_case(&sha256)
                    && file_stamp(&path, expected_size)? == Some(previous)),
                Err(RecomposeError::Cancelled) => Err(RecomposeError::Cancelled),
                Err(_) => Ok(false),
            }
        })
        .await?;
        if valid {
            progress.report(expected_size, expected_size);
            return Ok(Some(stamp));
        }
    }
    Ok(None)
}

pub(crate) async fn download_external_ple_with_progress(
    client: &HttpDownloadClient,
    url: &str,
    expected_sha256: &str,
    expected_size: u64,
    dest: &Path,
    space: &dyn SpaceChecker,
    cached: Option<&custom_cache::FileSidecar>,
    progress: &mut DownloadProgress<'_>,
) -> Result<FileStamp> {
    download_url(url)?;
    validate_file_sha256(expected_sha256)?;
    prepare_destination(dest)?;
    progress.report(0, expected_size);
    if let Some(stamp) =
        verify_cached_file(dest, expected_sha256, expected_size, cached, progress).await?
    {
        return Ok(stamp);
    }
    progress.next_phase(progress.extra_total_bytes);
    transfer_external_file(
        client,
        url,
        expected_sha256,
        expected_size,
        dest,
        space,
        progress,
    )
    .await
}

fn validate_file_sha256(expected_sha256: &str) -> Result<()> {
    if !is_hex(expected_sha256, 64) {
        return Err(RecomposeError::Integrity(
            "invalid expected external file SHA-256".into(),
        ));
    }
    Ok(())
}

/// Download a whole file and install it only after its size and SHA-256 match.
pub(crate) async fn transfer_external_file(
    client: &HttpDownloadClient,
    url: &str,
    expected_sha256: &str,
    expected_size: u64,
    dest: &Path,
    space: &dyn SpaceChecker,
    progress: &mut DownloadProgress<'_>,
) -> Result<FileStamp> {
    check_cancelled(progress.cancel)?;
    let url = download_url(url)?;
    validate_file_sha256(expected_sha256)?;
    prepare_destination(dest)?;
    check_space(space, dest, expected_size, DISK_RESERVE_BYTES)?;
    let required = expected_size.saturating_add(DISK_RESERVE_BYTES);
    let mut partial = PartialFile::open(dest)?;
    let mut transfer = PleTransfer {
        output: HashWriter::new(&mut partial.file),
        etag: None,
        synced: 0,
    };
    let mut budget = HttpBudget::new(client.stall_timeout, client.no_progress_timeout, 0);
    for attempt in 0..MAX_ATTEMPTS {
        check_cancelled(progress.cancel)?;
        budget.check()?;
        match download_ple_attempt(
            client,
            &url,
            expected_size,
            &mut transfer,
            &mut budget,
            progress,
        )
        .await
        {
            Ok(()) => {
                if !hex::encode(transfer.output.digest.finalize())
                    .eq_ignore_ascii_case(expected_sha256)
                {
                    return Err(RecomposeError::Integrity(
                        "incorrect external file SHA-256".into(),
                    ));
                }
                install_partial(partial, dest, progress)
                    .await
                    .map_err(|err| map_enospc(err, required, space, dest))?;
                let stamp = file_stamp(dest, expected_size)?.ok_or_else(|| {
                    RecomposeError::Integrity("installed external file changed".into())
                })?;
                progress.report(expected_size, expected_size);
                return Ok(stamp);
            }
            Err(AttemptError::Stop(error)) => {
                if matches!(&error, RecomposeError::Io(io_err) if is_enospc(io_err)) {
                    drop(partial);
                    return Err(map_enospc(error, required, space, dest));
                }
                return Err(error);
            }
            Err(AttemptError::Retry(error, retry_after)) => {
                if attempt + 1 == MAX_ATTEMPTS || transfer.output.written == expected_size {
                    return Err(error);
                }
                until_cancelled(
                    progress.cancel,
                    budget.backoff(retry_after.max(client.backoff * (1 << attempt))),
                )
                .await??;
            }
        }
    }
    unreachable!()
}

struct PleTransfer<'a> {
    output: HashWriter<&'a mut File>,
    etag: Option<header::HeaderValue>,
    synced: u64,
}

async fn download_ple_attempt(
    client: &HttpDownloadClient,
    url: &Url,
    expected_size: u64,
    transfer: &mut PleTransfer<'_>,
    budget: &mut HttpBudget,
    progress: &mut DownloadProgress<'_>,
) -> std::result::Result<(), AttemptError> {
    let offset = transfer.output.written;
    let mut request = client
        .client
        .get(url.clone())
        .header(header::ACCEPT_ENCODING, "identity");
    if offset != 0 {
        if transfer.etag.is_none() {
            return Err(http("cannot resume a file download without a strong ETag").into());
        }
        request = request.header(header::RANGE, format!("bytes={offset}-"));
    }
    if let Some(etag) = &transfer.etag {
        request = request.header(header::IF_MATCH, etag);
    }
    let mut response = until_cancelled(
        progress.cancel,
        budget.wait(request.send(), "timed out waiting for the file response"),
    )
    .await??;
    check_status(
        &response,
        if offset == 0 {
            StatusCode::OK
        } else {
            StatusCode::PARTIAL_CONTENT
        },
    )?;
    let headers = response.headers();
    let etag = strong_etag(headers);
    if transfer
        .etag
        .as_ref()
        .is_some_and(|previous| headers.contains_key(header::ETAG) && Some(previous) != etag)
    {
        return Err(RecomposeError::RemoteChanged.into());
    }
    if offset != 0 {
        let expected = format!("bytes {offset}-{}/{expected_size}", expected_size - 1);
        if headers
            .get(header::CONTENT_RANGE)
            .and_then(|value| value.to_str().ok())
            != Some(&expected)
            || headers.get_all(header::CONTENT_RANGE).iter().count() != 1
        {
            return Err(http("invalid Content-Range for the file download").into());
        }
    }
    validate_body_headers(headers, expected_size - offset)?;
    if transfer.etag.is_none() {
        transfer.etag = etag.cloned();
    }
    let output = &mut transfer.output;
    while let Some(chunk) = until_cancelled(
        progress.cancel,
        budget.wait(response.chunk(), "timed out reading the file body"),
    )
    .await??
    {
        if chunk.len() as u64 > expected_size - output.written {
            return Err(RecomposeError::Integrity(
                "file response exceeds the expected length".into(),
            )
            .into());
        }
        for piece in chunk.chunks(BUFFER_BYTES) {
            check_cancelled(progress.cancel)?;
            output.write(piece)?;
            progress.wrote(piece.len() as u64);
            budget.advance(output.written);
            progress.report(
                output.written.min(expected_size.saturating_sub(1)),
                expected_size,
            );
            if output.written - transfer.synced >= SYNC_BYTES {
                sync_file(output.file).await?;
                transfer.synced = output.written;
            }
        }
    }
    if output.written != expected_size {
        return Err(AttemptError::retry(
            "file response ended before the expected length",
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let path =
                std::env::temp_dir().join(format!("gguf-partial-{:016x}", rand::random::<u64>()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn path(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }

        fn write(&self, name: &str, data: &[u8]) -> PathBuf {
            let path = self.path(name);
            fs::write(&path, data).unwrap();
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    struct FreeSpace(u64);

    impl SpaceChecker for FreeSpace {
        fn available_bytes(&self, _parent: &Path) -> io::Result<u64> {
            Ok(self.0)
        }
    }

    const SPACE: FreeSpace = FreeSpace(u64::MAX);

    type Entry = (String, u32, Vec<u8>);

    fn entry(key: &str, value_type: u32, raw: impl Into<Vec<u8>>) -> Entry {
        (key.into(), value_type, raw.into())
    }

    fn text(value: &str) -> Vec<u8> {
        let mut bytes = Vec::new();
        put_string(&mut bytes, value);
        bytes
    }

    fn array(element: u32, n: u64, data: &[u8]) -> Vec<u8> {
        let mut bytes = element.to_le_bytes().to_vec();
        bytes.extend(n.to_le_bytes());
        bytes.extend(data);
        bytes
    }

    fn metadata(arch: &str, blocks: u32, alignment: u32) -> Vec<Entry> {
        vec![
            entry("general.architecture", KV_STRING, text(arch)),
            entry("general.alignment", KV_U32, alignment.to_le_bytes()),
            entry(&format!("{arch}.block_count"), KV_U32, blocks.to_le_bytes()),
        ]
    }

    fn split_metadata(index: u16, count: u16, total: i32) -> Vec<Entry> {
        vec![
            entry("split.no", KV_U16, index.to_le_bytes()),
            entry("split.count", KV_U16, count.to_le_bytes()),
            entry("split.tensors.count", KV_I32, total.to_le_bytes()),
            entry("split.extra", KV_STRING, text("removed")),
        ]
    }

    struct Weight {
        name: String,
        bytes: Vec<u8>,
        /// One byte per element; empty means one dimension as long as the payload.
        shape: Vec<u64>,
        gap: usize,
    }

    fn weight(name: &str, len: usize, value: u8) -> Weight {
        Weight {
            name: name.into(),
            bytes: vec![value; len],
            shape: Vec::new(),
            gap: 0,
        }
    }

    fn model_weights(blocks: u32) -> Vec<Weight> {
        let names = [
            "token_embd.weight",
            "token_embd.scale",
            "output.weight",
            "output.input_scale",
            "output_norm.bias",
            "output_hc_test.weight",
            "rope_factors_long.weight",
        ];
        let mut weights: Vec<_> = names
            .iter()
            .enumerate()
            .map(|(i, name)| weight(name, 19, i as u8))
            .collect();
        for layer in 0..blocks {
            weights.push(weight(
                &format!("blk.{layer}.attn_norm.weight"),
                23,
                layer as u8 + 10,
            ));
            weights.push(weight(
                &format!("blk.{layer}.attn.input_scale"),
                7,
                layer as u8 + 100,
            ));
        }
        weights
    }

    fn gguf(version: u32, alignment: usize, kvs: &[Entry], weights: &[Weight]) -> Vec<u8> {
        let mut header = b"GGUF".to_vec();
        header.extend(version.to_le_bytes());
        header.extend((weights.len() as u64).to_le_bytes());
        header.extend((kvs.len() as u64).to_le_bytes());
        for (key, kind, value) in kvs {
            put_string(&mut header, key);
            header.extend(kind.to_le_bytes());
            header.extend(value);
        }
        let mut data = Vec::new();
        for weight in weights {
            data.resize(data.len() + weight.gap, 0xee);
            put_string(&mut header, &weight.name);
            let flat = [weight.bytes.len() as u64];
            let shape = if weight.shape.is_empty() {
                &flat[..]
            } else {
                &weight.shape
            };
            header.extend((shape.len() as u32).to_le_bytes());
            for dim in shape {
                header.extend(dim.to_le_bytes());
            }
            header.extend(24u32.to_le_bytes());
            header.extend((data.len() as u64).to_le_bytes());
            data.extend(&weight.bytes);
            data.resize(data.len().next_multiple_of(alignment), 0xdd);
        }
        header.resize(header.len().next_multiple_of(alignment), 0);
        header.extend(data);
        header
    }

    /// Payload of the fused draft block and of the embeddings in `fused_qwen4`.
    pub(crate) const FUSED_BLOCK_BYTES: u64 = 30 * 64;
    pub(crate) const FUSED_EMBEDDING_BYTES: u64 = 32;

    /// A qwen4exp model with three trunk layers and the draft block fused after them.
    fn fused_weights(tied: bool) -> Vec<Weight> {
        let matrix = |name: &str, value| Weight {
            shape: vec![8, 4],
            ..weight(name, 32, value)
        };
        let mut weights = vec![matrix("token_embd.weight", 1)];
        if !tied {
            weights.push(matrix("output.weight", 2));
        }
        for (name, value) in [
            "output_norm",
            "output_hc_norm",
            "output_hc_down",
            "output_hc_up",
        ]
        .iter()
        .zip(3..)
        {
            weights.push(weight(&format!("{name}.weight"), 32, value));
        }
        for layer in 0..3 {
            let name = format!("blk.{layer}.attn_norm.weight");
            weights.push(weight(&name, 64, 10 + layer));
        }
        for (name, value) in QWEN4_MTP_TENSORS.iter().zip(20..) {
            weights.push(weight(&format!("blk.3.{name}.weight"), 64, value));
        }
        weights
    }

    fn fused_metadata() -> Vec<Entry> {
        let heads: Vec<u8> = [4u32; 4].iter().flat_map(|n| n.to_le_bytes()).collect();
        let mut kvs = metadata("qwen4exp", 4, 32);
        kvs.push(entry(
            "qwen4exp.nextn_predict_layers",
            KV_U32,
            1u32.to_le_bytes(),
        ));
        kvs.push(entry(
            "qwen4exp.embedding_length",
            KV_U32,
            8u32.to_le_bytes(),
        ));
        kvs.push(entry(
            "qwen4exp.attention.head_count",
            KV_ARRAY,
            array(KV_U32, 4, &heads),
        ));
        kvs
    }

    /// The model file, optionally without one of its tensors.
    pub(crate) fn fused_qwen4(tied: bool, without: &str) -> Vec<u8> {
        let mut weights = fused_weights(tied);
        weights.retain(|weight| weight.name != without);
        gguf(3, 32, &fused_metadata(), &weights)
    }

    fn stage(start: u32, end: Option<u32>) -> StageSliceSpec {
        StageSliceSpec {
            layer_start: start,
            layer_end: end,
            external_ple: false,
            include_mtp: false,
            drop_tensors: Vec::new(),
            expected_header_sha256: None,
        }
    }

    fn load(bytes: &[u8]) -> Header {
        parse_header(bytes, bytes.len() as u64, 0).unwrap()
    }

    fn contents<'a>(file: &'a [u8], header: &Header, tensor: &Tensor) -> &'a [u8] {
        let start = (header.data_offset + tensor.offset) as usize;
        &file[start..start + tensor.nbytes as usize]
    }

    fn digest(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    fn assert_weights(
        path: &Path,
        report: &RecomposeReport,
        selected: &[&str],
        tensors: &[Weight],
    ) {
        verify_recomposed_gguf(path, report).unwrap();
        let output = fs::read(path).unwrap();
        let header = load(&output);
        assert_eq!(report.output_sha256, digest(&output));
        assert_eq!(
            header
                .tensors
                .iter()
                .map(|tensor| tensor.name.as_str())
                .collect::<Vec<_>>(),
            selected
        );
        assert_eq!(header.tensors.len(), report.tensor_sha256.len());
        let mut offset = 0;
        for tensor in &header.tensors {
            assert_eq!(tensor.offset, offset);
            let bytes = contents(&output, &header, tensor);
            assert_eq!(
                bytes,
                tensors
                    .iter()
                    .find(|item| item.name == tensor.name)
                    .unwrap()
                    .bytes
            );
            assert_eq!(report.tensor_sha256[&tensor.name], digest(bytes));
            let end = offset + tensor.nbytes;
            offset = end.next_multiple_of(header.alignment);
            let padding =
                (header.data_offset + end) as usize..(header.data_offset + offset) as usize;
            assert!(output[padding].iter().all(|&byte| byte == 0));
        }
        assert_eq!(report.output_bytes, header.data_offset + offset);
    }

    #[tokio::test]
    async fn raw_metadata_and_cumulative_offsets_in_both_versions() {
        let dir = TempDir::new();
        let weights = model_weights(3);
        for (version, alignment) in [(2, 32), (3, 64)] {
            let mut kvs = metadata("qwen35moe", 3, alignment);
            kvs.extend(split_metadata(0, 1, weights.len() as i32));
            for (kind, &size) in KV_SIZES.iter().enumerate() {
                let kind = kind as u32;
                if kind == KV_ARRAY {
                    continue;
                }
                let raw = match kind {
                    KV_STRING => text("a\0b"),
                    KV_BOOL => vec![1],
                    _ => vec![0x5a; size],
                };
                kvs.push(entry(&format!("test.scalar.{kind}"), kind, raw.clone()));
                kvs.push(entry(
                    &format!("test.array.{kind}"),
                    KV_ARRAY,
                    array(kind, 2, &[raw.clone(), raw].concat()),
                ));
            }
            kvs.push(entry(
                "tokenizer.chat_template.long",
                KV_STRING,
                text(&"x".repeat(MAX_TEMPLATE_LEN)),
            ));
            kvs.push(entry(
                "tokenizer.ggml.tokens",
                KV_ARRAY,
                array(KV_STRING, 20000, &text("abc").repeat(20000)),
            ));
            kvs.push(entry(
                "tokenizer.ggml.scores",
                KV_ARRAY,
                array(6, MAX_TOK_ARRAY_LEN as u64, &vec![0; MAX_TOK_ARRAY_LEN * 4]),
            ));
            let input = dir.write(
                "input.gguf",
                &gguf(version, alignment as usize, &kvs, &weights),
            );
            let output = dir.path("output.gguf");
            let mut source = LocalFileSource::new(&[input]).unwrap();
            let report = recompose(
                &mut source,
                &stage(0, None),
                &output,
                &SPACE,
                &Default::default(),
            )
            .await
            .unwrap();
            let names: Vec<_> = weights.iter().map(|weight| weight.name.as_str()).collect();
            assert_weights(&output, &report, &names, &weights);
            let bytes = fs::read(&output).unwrap();
            let header = load(&bytes);
            let expected_alignment = alignment.max(RECOMPOSED_ALIGNMENT as u32);
            assert_eq!(header.alignment, expected_alignment as u64);
            assert_eq!(header.data_offset % expected_alignment as u64, 0);
            assert_eq!(header.version, version);
            let expected: Vec<_> = kvs
                .iter()
                .filter(|(key, _, _)| !key.starts_with("split."))
                .collect();
            assert_eq!(header.kvs.len(), expected.len());
            for (kv, (key, value_type, raw)) in header.kvs.iter().zip(expected) {
                if key == "general.alignment" {
                    assert_eq!(kv.value_type, KV_U32);
                    assert_eq!(
                        &bytes[kv.payload.clone()],
                        expected_alignment.to_le_bytes().as_slice()
                    );
                } else {
                    assert_eq!(
                        (&kv.key, kv.value_type, &bytes[kv.payload.clone()]),
                        (key, *value_type, raw.as_slice())
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_versions_metadata_shapes_and_offsets() {
        let kvs = metadata("qwen35moe", 2, 32);
        let base = gguf(
            3,
            32,
            &kvs,
            &[weight("blk.0.weight", 33, 1), weight("blk.1.weight", 33, 2)],
        );
        let check = |file: Vec<u8>, message: &str| {
            let error = parse_header(&file, file.len() as u64, 0).unwrap_err();
            assert!(
                matches!(error, RecomposeError::InvalidGguf(_))
                    && error.to_string().contains(message),
                "{error}"
            );
        };
        for version in [2u32 << 24, 3 << 24, 1, 4] {
            let mut file = base.clone();
            file[4..8].copy_from_slice(&version.to_le_bytes());
            check(file, if version > 4 { "big-endian" } else { "version" });
        }
        for (offset, limit, field) in [
            (8, MAX_TENSORS, "tensor count"),
            (16, MAX_KV, "metadata count"),
        ] {
            let mut file = base.clone();
            file[offset..offset + 8].copy_from_slice(&((limit + 1) as u64).to_le_bytes());
            check(file, field);
        }
        for (extra, message) in [
            (
                entry("general.architecture", KV_STRING, text("other")),
                "duplicate key",
            ),
            (entry("bad\0key", KV_U32, 0u32.to_le_bytes()), "key"),
            (entry("", KV_U32, 0u32.to_le_bytes()), "key"),
            (
                entry("prism.hadamard.version", KV_U32, 1u32.to_le_bytes()),
                "prism.hadamard.version",
            ),
            (
                entry(
                    "tokenizer.chat_template.test",
                    KV_STRING,
                    text(&"x".repeat(MAX_TEMPLATE_LEN + 1)),
                ),
                "chat_template",
            ),
            (
                entry(
                    "test.large",
                    KV_ARRAY,
                    array(0, MAX_TENSORS as u64 + 1, &[]),
                ),
                "test.large",
            ),
            (
                entry(
                    "tokenizer.ggml.tokens",
                    KV_ARRAY,
                    array(KV_STRING, MAX_TOK_ARRAY_LEN as u64 + 1, &[]),
                ),
                "tokens",
            ),
            (
                entry("test.bad-bool", KV_ARRAY, array(KV_BOOL, 2, &[1, 2])),
                "bool",
            ),
            (
                entry("test.nested", KV_ARRAY, array(KV_ARRAY, 0, &[])),
                "nested",
            ),
        ] {
            let mut metadata = kvs.clone();
            metadata.push(extra);
            check(gguf(3, 32, &metadata, &[]), message);
        }
        for (kind, value) in [(KV_U32, 0u32), (KV_U32, 48), (KV_I32, 32)] {
            let mut metadata = kvs.clone();
            metadata[1] = entry("general.alignment", kind, value.to_le_bytes());
            check(gguf(3, 32, &metadata, &[]), "general.alignment");
        }
        for name in [
            "blk.0.weight".into(),
            "x".repeat(GGML_MAX_NAME),
            "".into(),
            "bad\0name".into(),
        ] {
            check(
                gguf(
                    3,
                    32,
                    &kvs,
                    &[weight("blk.0.weight", 32, 0), weight(&name, 32, 0)],
                ),
                "tensor name",
            );
        }
        for (shape, kind) in [
            (&[33][..], 2),
            (&[u64::MAX, 2], 24),
            (&[u64::MAX], 0),
            (&[1, 0], 24),
            (&[1; 5], 24),
            (&[], 24),
            (&[1], 4),
        ] {
            assert!(matches!(
                tensor_nbytes(shape, kind),
                Err(RecomposeError::InvalidGguf(_))
            ));
        }
        assert_eq!(tensor_nbytes(&[256, 2, 3, 4], 12).unwrap(), 3456);
        assert_eq!(tensor_nbytes(&[64, 3], 39).unwrap(), 102);
        let offset = load(&base).data_offset as usize;
        let mut overlapping = base.clone();
        let info = text("blk.1.weight");
        let info_start = base
            .windows(info.len())
            .position(|bytes| bytes == info)
            .unwrap();
        let field = info_start + info.len() + 16;
        overlapping[field..field + 8].copy_from_slice(&32u64.to_le_bytes());
        check(overlapping, "overlapping");
        let mut misaligned = base.clone();
        misaligned[field..field + 8].copy_from_slice(&65u64.to_le_bytes());
        check(misaligned, "misaligned");
        check(base[..offset + 80].to_vec(), "source length");
        let mut trailing = base;
        trailing.push(0);
        check(trailing, "source length");
    }

    #[tokio::test]
    async fn rejects_header_past_byte_limit() {
        let dir = TempDir::new();
        let value = text(&"x".repeat(MAX_STRING_LEN));
        let data = value.repeat(MAX_HEADER_BYTES / value.len() + 1);
        let mut kvs = metadata("qwen35moe", 2, 32);
        kvs.push(entry(
            "tokenizer.ggml.tokens",
            KV_ARRAY,
            array(KV_STRING, (data.len() / value.len()) as u64, &data),
        ));
        let file = dir.write("oversized.gguf", &gguf(3, 32, &kvs, &[]));
        let mut source = LocalFileSource::new(&[file]).unwrap();
        assert!(
            matches!(inspect(&mut source).await, Err(RecomposeError::InvalidGguf(message)) if message.contains("32 MiB"))
        );
        assert_eq!(source.stats.bytes, MAX_HEADER_BYTES as u64);
        assert_eq!(source.stats.requests, 9);
    }

    #[tokio::test]
    async fn selects_tied_output_global_and_scale_tensors() {
        let dir = TempDir::new();
        for tied in [false, true] {
            let mut weights = model_weights(3);
            if tied {
                weights.retain(|weight| weight.name != "output.weight");
            }
            let file = dir.write(
                "input.gguf",
                &gguf(3, 32, &metadata("qwen35moe", 3, 32), &weights),
            );
            let model = inspect_model(&mut LocalFileSource::new(&[file]).unwrap())
                .await
                .unwrap();
            assert_eq!(model.info.has_output_weight, !tied);
            for (start, end) in [(0, 1), (1, 2), (2, 3)] {
                let selected = select_stage_tensors(&model, &stage(start, Some(end))).unwrap();
                let names: Vec<_> = selected.iter().map(|tensor| tensor.name.as_str()).collect();
                assert_eq!(
                    names.contains(&"token_embd.scale"),
                    start == 0 || (start == 2 && tied)
                );
                assert_eq!(
                    names.contains(&"token_embd.weight"),
                    start == 0 || (start == 2 && tied)
                );
                for name in [
                    "output.input_scale",
                    "output_norm.bias",
                    "output_hc_test.weight",
                ] {
                    assert_eq!(names.contains(&name), start == 2);
                }
                assert!(names.contains(&"rope_factors_long.weight"));
                assert!(names.contains(&format!("blk.{start}.attn.input_scale").as_str()));
                assert_eq!(
                    names.iter().filter(|name| name.starts_with("blk.")).count(),
                    2
                );
            }
        }
    }

    #[tokio::test]
    async fn copies_global_rope_freqs_to_non_head_stages() {
        let dir = TempDir::new();
        let rope_name = "rope_freqs.weight";
        let output_name = "output.weight";
        let mut weights = vec![
            Weight {
                name: rope_name.into(),
                bytes: [0.125f32, 0.75, 1.25, 2.5]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
                shape: Vec::new(),
                gap: 0,
            },
            weight("token_embd.weight", 32, 1),
            weight(output_name, 32, 2),
        ];
        let layer_names: Vec<_> = (0..8)
            .map(|i| format!("blk.{i}.attn_norm.weight"))
            .collect();
        weights.extend(layer_names.iter().map(|name| weight(name, 32, 3)));
        let file = dir.write(
            "input.gguf",
            &gguf(3, 32, &metadata("llama", 8, 32), &weights),
        );
        for (start, end) in [(2, 4), (4, 8)] {
            let output = dir.path(&format!("stage-{start}-{end}.gguf"));
            let mut source = LocalFileSource::new(std::slice::from_ref(&file)).unwrap();
            let report = recompose(
                &mut source,
                &stage(start, Some(end)),
                &output,
                &SPACE,
                &Default::default(),
            )
            .await
            .unwrap();
            let mut expected = vec![rope_name];
            if end == 8 {
                expected.push(output_name);
            }
            expected.extend(
                layer_names[start as usize..end as usize]
                    .iter()
                    .map(String::as_str),
            );
            assert_weights(&output, &report, &expected, &weights);
        }
    }

    #[tokio::test]
    async fn normalizes_deepseek_trunk_and_excludes_joined_mtp() {
        let dir = TempDir::new();
        for joined in [false, true] {
            let mut kvs = metadata("deepseek4", 4, 32);
            kvs.push(entry(
                "deepseek4.nextn_predict_layers",
                KV_U32,
                1u32.to_le_bytes(),
            ));
            let mut weights = model_weights(4);
            if joined {
                weights.push(weight("blk.3.nextn.eh_proj.weight", 20, 45));
            }
            let file = dir.write("input.gguf", &gguf(3, 32, &kvs, &weights));
            let output = dir.path("output.gguf");
            for spec in [stage(0, Some(1)), stage(1, Some(2)), stage(2, None)] {
                let report = recompose(
                    &mut LocalFileSource::new(std::slice::from_ref(&file)).unwrap(),
                    &spec,
                    &output,
                    &SPACE,
                    &Default::default(),
                )
                .await
                .unwrap();
                let bytes = fs::read(&output).unwrap();
                let header = load(&bytes);
                assert_eq!(
                    header
                        .uint(&bytes, "deepseek4.nextn_predict_layers", KV_U32)
                        .unwrap(),
                    Some(u32::from(joined))
                );
                assert_eq!(report.n_layer, if joined { 3 } else { 4 });
                assert_eq!(
                    header
                        .tensors
                        .iter()
                        .any(|tensor| tensor.name.starts_with("blk.3.")),
                    !joined && spec.layer_end.is_none()
                );
            }
        }
    }

    #[tokio::test]
    async fn selects_fused_ple_only_at_head_and_checks_required_tensors() {
        let dir = TempDir::new();
        let mut kvs = metadata("qwen4exp", 3, 32);
        kvs.push(entry(
            "qwen4exp.ple.layers",
            KV_ARRAY,
            array(KV_U32, 1, &1u32.to_le_bytes()),
        ));
        let mut weights = model_weights(3);
        weights.push(weight("per_layer_token_embd.weight", 33, 99));
        weights.push(weight("per_layer_token_embd.input_scale", 3, 91));
        let file = dir.write("input.gguf", &gguf(3, 32, &kvs, &weights));
        let mut model = inspect_model(&mut LocalFileSource::new(&[file]).unwrap())
            .await
            .unwrap();
        for (start, end, external_ple) in [
            (0, Some(1), false),
            (0, Some(1), true),
            (1, Some(2), false),
            (2, None, false),
        ] {
            let spec = StageSliceSpec {
                external_ple,
                ..stage(start, end)
            };
            let selected = select_stage_tensors(&model, &spec).unwrap();
            assert_eq!(
                selected
                    .iter()
                    .filter(|tensor| tensor.name.starts_with("per_layer_token_embd."))
                    .count(),
                if start == 0 && !external_ple { 2 } else { 0 }
            );
        }
        let mut spec = stage(0, Some(1));
        spec.drop_tensors = vec![
            "blk.0.attn_norm.weight".into(),
            "blk.0.attn.input_scale".into(),
            "token_embd.weight".into(),
        ];
        let selected = select_stage_tensors(&model, &spec).unwrap();
        assert!(selected
            .iter()
            .all(|tensor| !spec.drop_tensors.contains(&tensor.name)));
        model
            .tensors
            .retain(|tensor| tensor.name != "per_layer_token_embd.weight");
        assert!(select_stage_tensors(&model, &spec).is_err());
        spec.drop_tensors.push("per_layer_token_embd.weight".into());
        assert!(select_stage_tensors(&model, &spec).is_ok());
        model
            .tensors
            .retain(|tensor| !tensor.name.starts_with("blk.0."));
        assert!(select_stage_tensors(&model, &spec).is_err());
        for name in ["blk.3.weight", "blk.1.", "blk.+1.weight", "blk.x.weight"] {
            assert!(tensor_layer(name, 3).is_err());
        }
        assert!(select_stage_tensors(&model, &stage(1, Some(4))).is_err());
    }

    #[derive(Debug, Clone)]
    struct Request {
        path: String,
        host: String,
        range: Option<Range<u64>>,
        if_match: Option<String>,
        referer: Option<String>,
    }

    struct Reply {
        status: &'static str,
        headers: String,
        body: Vec<u8>,
        stall: bool,
    }

    impl Reply {
        fn empty(status: &'static str, headers: impl Into<String>) -> Self {
            Self {
                status,
                headers: headers.into(),
                body: Vec::new(),
                stall: false,
            }
        }

        fn range(request: &Request, file: &[u8]) -> Self {
            let range = request.range.as_ref().unwrap();
            let end = range.end.min(file.len() as u64);
            let body = file[range.start as usize..end as usize].to_vec();
            Self {
                status: "206 Partial Content",
                headers: format!(
                    "Content-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nETag: \"file-v1\"\r\n",
                    range.start,
                    end - 1,
                    file.len(),
                    body.len()
                ),
                body,
                stall: false,
            }
        }
    }

    struct Server {
        client: HttpDownloadClient,
        base: String,
        log: std::sync::Arc<std::sync::Mutex<Vec<Request>>>,
        max_in_flight: Arc<AtomicUsize>,
        task: tokio::task::JoinHandle<()>,
    }

    /// Counts a request as in flight from its headers until its connection task ends.
    struct InFlight(Arc<AtomicUsize>);

    impl Drop for InFlight {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl Server {
        async fn start(handler: impl Fn(usize, &Request) -> Reply + Send + Sync + 'static) -> Self {
            Self::start_streaming(handler, Duration::ZERO).await
        }

        async fn start_streaming(
            handler: impl Fn(usize, &Request) -> Reply + Send + Sync + 'static,
            interval: Duration,
        ) -> Self {
            use std::sync::{Arc, Mutex};
            use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let cert = rcgen::generate_simple_self_signed(vec![
                "huggingface.co".into(),
                "cdn.hf.co".into(),
            ])
            .unwrap();
            let key = rustls::pki_types::PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der());
            let tls = rustls::ServerConfig::builder_with_provider(Arc::new(
                rustls::crypto::ring::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert.cert.der().clone()], key.into())
            .unwrap();
            let mut roots = rustls::RootCertStore::empty();
            roots.add(cert.cert.der().clone()).unwrap();
            let client = HttpDownloadClient::from_reqwest(
                HttpDownloadClient::builder(roots)
                    .unwrap()
                    .no_proxy()
                    .resolve("huggingface.co", addr)
                    .resolve("cdn.hf.co", addr)
                    .build()
                    .unwrap(),
            );
            let base = format!("https://huggingface.co:{}", addr.port());
            let log = Arc::new(Mutex::new(Vec::new()));
            let requests = log.clone();
            let in_flight = Arc::new(AtomicUsize::new(0));
            let max_in_flight = Arc::new(AtomicUsize::new(0));
            let (active, peak) = (in_flight.clone(), max_in_flight.clone());
            let handler = Arc::new(handler);
            let task = tokio::spawn(async move {
                let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(tls));
                let mut connections = tokio::task::JoinSet::new();
                loop {
                    tokio::select! {
                        Some(result) = connections.join_next(), if !connections.is_empty() => { result.unwrap(); }
                        stream = listener.accept() => {
                            let (stream, _) = stream.unwrap();
                            let acceptor = acceptor.clone();
                            let requests = requests.clone();
                            let handler = handler.clone();
                            let (active, peak) = (active.clone(), peak.clone());
                            connections.spawn(async move {
                                let Ok(stream) = acceptor.accept(stream).await else { return };
                                let mut stream = BufReader::new(stream);
                                let mut line = String::new();
                                if !stream.read_line(&mut line).await.is_ok_and(|bytes| bytes > 0) {
                                    return;
                                }
                                let mut request = Request { path: line.split_ascii_whitespace().nth(1).unwrap().into(),
                                    host: String::new(), range: None, if_match: None, referer: None };
                                loop {
                                    line.clear();
                                    if stream.read_line(&mut line).await.unwrap() == 0 || line == "\r\n" { break; }
                                    let (name, value) = line.trim_end().split_once(':').unwrap();
                                    let value = value.trim();
                                    match name.to_ascii_lowercase().as_str() {
                                        "host" => request.host = value.into(),
                                        "range" => {
                                            let (start, end) = value.strip_prefix("bytes=").unwrap().split_once('-').unwrap();
                                            let end = if end.is_empty() { u64::MAX } else { end.parse::<u64>().unwrap() + 1 };
                                            request.range = Some(start.parse().unwrap()..end);
                                        }
                                        "if-match" => request.if_match = Some(value.into()),
                                        "referer" => request.referer = Some(value.into()),
                                        "accept-encoding" => assert_eq!(value, "identity"),
                                        _ => {}
                                    }
                                }
                                let index = {
                                    let mut log = requests.lock().unwrap();
                                    let index = log.len();
                                    log.push(request.clone());
                                    index
                                };
                                peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                                let _in_flight = InFlight(active);
                                let reply = handler(index, &request);
                                let head = format!("HTTP/1.1 {}\r\nConnection: close\r\n{}\r\n", reply.status, reply.headers);
                                if stream.get_mut().write_all(head.as_bytes()).await.is_err() {
                                    return;
                                }
                                for chunk in reply.body.chunks(128 * 1024) {
                                    if !interval.is_zero() && request.if_match.is_some() {
                                        tokio::time::sleep(interval).await;
                                    }
                                    if stream.get_mut().write_all(chunk).await.is_err() {
                                        return;
                                    }
                                }
                                let _ = stream.get_mut().flush().await;
                                if reply.stall {
                                    let _ = stream.read(&mut [0]).await;
                                } else {
                                    let _ = stream.get_mut().shutdown().await;
                                }
                            });
                        }
                    }
                }
            });
            Self {
                client,
                base,
                log,
                max_in_flight,
                task,
            }
        }

        fn source(&self, sizes: &[Option<u64>]) -> HttpRangeSource {
            let files: Vec<_> = sizes
                .iter()
                .enumerate()
                .map(|(index, &expected_size)| HttpSourceFile {
                    url: format!("{}/{index}", self.base),
                    expected_size,
                })
                .collect();
            let mut source = HttpRangeSource::new(&self.client, &files).unwrap();
            source.stall_timeout = Duration::from_secs(3);
            source.backoff = Duration::from_millis(1);
            source
        }

        fn requests(&self) -> Vec<Request> {
            self.log.lock().unwrap().clone()
        }
    }

    impl Drop for Server {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    fn coalescing_model(gap: usize, len: usize) -> (Vec<u8>, Vec<Weight>) {
        let mut weights = vec![
            weight("token_embd.weight", 32, 0x11),
            weight("blk.0.weight", len, 0x42),
            weight("blk.1.weight", 32, 0x33),
        ];
        weights[1].gap = gap;
        let file = gguf(3, 32, &metadata("qwen35moe", 2, 32), &weights);
        (file, weights)
    }

    #[tokio::test]
    async fn tls_coalesces_ranges_skips_gaps_and_caps_large_tensors() {
        let dir = TempDir::new();
        for (gap, len, cap, request_lengths) in [
            (0, 32, DEFAULT_MAX_RANGE_BYTES, vec![64]),
            (1 << 20, 32, DEFAULT_MAX_RANGE_BYTES, vec![(1 << 20) + 64]),
            (3 << 20, 32, DEFAULT_MAX_RANGE_BYTES, vec![32, 32]),
            (0, 32, 40, vec![32, 32]),
            (0, 97, 32, vec![32, 32, 32, 32, 1]),
        ] {
            let (file, weights) = coalescing_model(gap, len);
            let header = load(&file);
            let size = file.len() as u64;
            let server = Server::start(move |_, request| Reply::range(request, &file)).await;
            let output = dir.path("out.gguf");
            let options = RecomposeOptions {
                max_range_bytes: cap,
                ..Default::default()
            };
            let report = recompose(
                &mut server.source(&[Some(size)]),
                &stage(0, Some(1)),
                &output,
                &SPACE,
                &options,
            )
            .await
            .unwrap();
            let requests = server.requests();
            assert_eq!(requests.len(), 1 + request_lengths.len());
            assert_eq!(report.range_requests as usize, requests.len());
            assert_eq!(requests[0].range, Some(0..size.min(FIRST_HEADER_BYTES)));
            assert!(requests[0].if_match.is_none());
            assert_eq!(
                requests[1].range.as_ref().unwrap().start,
                header.data_offset
            );
            for (request, length) in requests[1..].iter().zip(request_lengths) {
                let range = request.range.as_ref().unwrap();
                assert_eq!(range.end - range.start, length);
                assert_eq!(request.if_match.as_deref(), Some("\"file-v1\""));
            }
            assert_eq!(
                report.bytes_downloaded,
                requests
                    .iter()
                    .map(|request| {
                        let range = request.range.as_ref().unwrap();
                        range.end - range.start
                    })
                    .sum::<u64>()
            );
            assert_weights(
                &output,
                &report,
                &["token_embd.weight", "blk.0.weight"],
                &weights,
            );
        }
    }

    #[tokio::test]
    async fn tls_appends_header_windows_and_resumes_interrupted_or_stalled_ranges() {
        let dir = TempDir::new();
        for stall in [false, true] {
            let mut kvs = metadata("qwen35moe", 2, 32);
            kvs.push(entry(
                "tokenizer.ggml.tokens",
                KV_ARRAY,
                array(KV_STRING, 20000, &text("abcdef").repeat(20000)),
            ));
            let (_, weights) = coalescing_model(1 << 20, 32);
            let file = gguf(3, 32, &kvs, &weights);
            let size = file.len() as u64;
            let data_offset = load(&file).data_offset;
            let interrupted_len = if stall { 100 } else { (1 << 19) + 32 };
            let server = Server::start(move |index, request| {
                let mut reply = Reply::range(request, &file);
                if index == 3 {
                    reply.body.truncate(interrupted_len);
                    reply.stall = stall;
                }
                reply
            })
            .await;
            let mut source = server.source(&[Some(size)]);
            if stall {
                source.stall_timeout = Duration::from_millis(250);
            }
            let output = dir.path("output.gguf");
            let report = recompose(
                &mut source,
                &stage(0, Some(1)),
                &output,
                &SPACE,
                &Default::default(),
            )
            .await
            .unwrap();
            let requests = server.requests();
            let end = data_offset + (1 << 20) + 64;
            assert_eq!(
                requests
                    .iter()
                    .map(|r| r.range.clone().unwrap())
                    .collect::<Vec<_>>(),
                vec![
                    0..FIRST_HEADER_BYTES,
                    FIRST_HEADER_BYTES..2 * FIRST_HEADER_BYTES,
                    2 * FIRST_HEADER_BYTES..4 * FIRST_HEADER_BYTES,
                    data_offset..end,
                    data_offset + interrupted_len as u64..end,
                ]
            );
            assert_eq!(report.range_requests, 5);
            assert_eq!(
                report.bytes_downloaded,
                4 * FIRST_HEADER_BYTES + end - data_offset
            );
            assert_eq!(requests[4].if_match.as_deref(), Some("\"file-v1\""));
            assert_weights(
                &output,
                &report,
                &["token_embd.weight", "blk.0.weight"],
                &weights,
            );
        }
    }

    fn split_fixture() -> (Vec<Vec<u8>>, Vec<Weight>) {
        let mut weights = vec![
            weight("token_embd.weight", 39, 3),
            weight("per_layer_token_embd.weight", 79, 7),
        ];
        for layer in 0..8 {
            weights.push(weight(
                &format!("blk.{layer}.weight"),
                23 + layer,
                layer as u8 + 30,
            ));
        }
        weights.push(weight("output_norm.weight", 18, 90));
        weights.push(weight("output.weight", 35, 91));
        let mut first = metadata("qwen4exp", 8, 64);
        first.push(entry(
            "qwen4exp.ple.layers",
            KV_ARRAY,
            array(KV_U32, 1, &0u32.to_le_bytes()),
        ));
        first.extend(split_metadata(0, 3, weights.len() as i32));
        let files = vec![
            gguf(3, 64, &first, &[]),
            gguf(
                3,
                32,
                &split_metadata(1, 3, weights.len() as i32),
                &weights[..6],
            ),
            gguf(
                3,
                32,
                &split_metadata(2, 3, weights.len() as i32),
                &weights[6..],
            ),
        ];
        (files, weights)
    }

    #[tokio::test]
    async fn tls_slices_single_and_three_source_files_with_exact_tensor_bytes() {
        let dir = TempDir::new();
        for split in [false, true] {
            let (mut files, weights) = split_fixture();
            if !split {
                let mut kvs = metadata("qwen4exp", 8, 64);
                kvs.push(entry(
                    "qwen4exp.ple.layers",
                    KV_ARRAY,
                    array(KV_U32, 1, &0u32.to_le_bytes()),
                ));
                files = vec![gguf(3, 64, &kvs, &weights)];
            }
            let sizes: Vec<_> = files
                .iter()
                .enumerate()
                .map(|(index, file)| (index != 0).then_some(file.len() as u64))
                .collect();
            let server = Server::start(move |_, request| {
                let index: usize = request.path.trim_start_matches('/').parse().unwrap();
                Reply::range(request, &files[index])
            })
            .await;
            let output = dir.path("output.gguf");
            for (start, end, selected, touched) in [
                (0, Some(3), 0..5, 1),
                (3, Some(5), 5..7, if split { 2 } else { 1 }),
                (5, None, 7..12, 1),
            ] {
                let report = recompose(
                    &mut server.source(&sizes),
                    &stage(start, end),
                    &output,
                    &SPACE,
                    &Default::default(),
                )
                .await
                .unwrap();
                assert_eq!(report.architecture, "qwen4exp");
                assert_eq!(report.n_layer, 8);
                assert_eq!(report.range_requests, sizes.len() as u64 + touched);
                assert_weights(
                    &output,
                    &report,
                    &weights[selected]
                        .iter()
                        .map(|w| w.name.as_str())
                        .collect::<Vec<_>>(),
                    &weights,
                );
            }
            assert_eq!(server.requests().len(), if split { 13 } else { 6 });
        }
    }

    #[tokio::test]
    async fn validates_split_order_total_duplicates_and_automatic_paths() {
        let dir = TempDir::new();
        let (files, weights) = split_fixture();
        let paths: Vec<_> = files
            .iter()
            .enumerate()
            .map(|(index, bytes)| {
                dir.write(&format!("model-{:05}-of-00003.gguf", index + 1), bytes)
            })
            .collect();
        assert_eq!(local_split_paths(&paths[0]).await.unwrap(), paths);
        assert_eq!(local_split_paths(&paths[2]).await.unwrap(), paths);
        let info = inspect(&mut LocalFileSource::new(&paths).unwrap())
            .await
            .unwrap();
        assert_eq!(info.n_tensors, weights.len());
        assert!(inspect(&mut LocalFileSource::new(&paths[..2]).unwrap())
            .await
            .is_err());
        assert!(inspect(
            &mut LocalFileSource::new(&[paths[0].clone(), paths[2].clone(), paths[1].clone()])
                .unwrap()
        )
        .await
        .is_err());
        for (extra, count, text) in [
            (&weights[0..6], 12, "duplicate tensor"),
            (&weights[6..11], 12, "tensor count"),
            (&weights[6..12], 65, "split.count"),
        ] {
            let split_count = if count == 65 { count } else { 3 };
            fs::write(
                &paths[2],
                gguf(3, 32, &split_metadata(2, split_count, 12), extra),
            )
            .unwrap();
            let error = inspect(&mut LocalFileSource::new(&paths).unwrap())
                .await
                .unwrap_err();
            assert!(error.to_string().contains(text), "{error}");
        }
    }

    fn assert_not_installed(dest: &Path) {
        assert!(!dest.exists());
        assert!(!partial_path(dest).exists());
    }

    #[tokio::test]
    async fn tls_etag_precondition_and_drift_abort_without_retry() {
        let dir = TempDir::new();
        for drift in [false, true] {
            let (file, _) = coalescing_model(0, 32);
            let size = file.len() as u64;
            let server = Server::start(move |index, request| {
                if index == 1 && !drift {
                    return Reply::empty("412 Precondition Failed", "Content-Length: 0\r\n");
                }
                let mut reply = Reply::range(request, &file);
                if index == 1 {
                    reply.headers = reply.headers.replace("file-v1", "file-v2");
                }
                reply
            })
            .await;
            let dest = dir.path("out.gguf");
            let result = recompose(
                &mut server.source(&[Some(size)]),
                &stage(0, Some(1)),
                &dest,
                &SPACE,
                &Default::default(),
            )
            .await;
            assert!(
                matches!(result, Err(RecomposeError::RemoteChanged)),
                "{result:?}"
            );
            assert_not_installed(&dest);
            let requests = server.requests();
            assert_eq!(requests.len(), 2);
            assert_eq!(requests[1].if_match.as_deref(), Some("\"file-v1\""));
        }
    }

    #[tokio::test]
    async fn tls_propagates_cdn_etag_across_redirects_and_ignores_weak_tags() {
        let dir = TempDir::new();
        for weak in [false, true] {
            let (file, _) = coalescing_model(0, 32);
            let size = file.len() as u64;
            let server = Server::start(move |_, request| {
                if request.path == "/0" {
                    let (_, port) = request.host.rsplit_once(':').unwrap();
                    return Reply::empty(
                        "302 Found",
                        format!("Location: https://cdn.hf.co:{port}/cdn\r\nContent-Length: 0\r\nETag: \"hub\"\r\n"),
                    );
                }
                assert!(request.host.starts_with("cdn.hf.co:"));
                let mut reply = Reply::range(request, &file);
                reply.headers.push_str("X-Linked-ETag: \"lfs-sha\"\r\n");
                if weak {
                    reply.headers = reply
                        .headers
                        .replace("ETag: \"file-v1\"", "ETag: W/\"file-v1\"");
                }
                reply
            })
            .await;
            let dest = dir.path("out.gguf");
            recompose(
                &mut server.source(&[Some(size)]),
                &stage(0, Some(1)),
                &dest,
                &SPACE,
                &Default::default(),
            )
            .await
            .unwrap();
            let requests = server.requests();
            assert_eq!(requests.len(), 4);
            assert_eq!(
                requests
                    .iter()
                    .map(|request| request.path.as_str())
                    .collect::<Vec<_>>(),
                ["/0", "/cdn", "/0", "/cdn"]
            );
            assert!(requests.iter().all(|request| request.referer.is_none()));
            assert!(requests[..2]
                .iter()
                .all(|request| request.if_match.is_none()));
            for request in &requests[2..] {
                assert_eq!(
                    request.if_match.as_deref(),
                    if weak { None } else { Some("\"file-v1\"") }
                );
            }
        }
    }

    #[tokio::test]
    async fn tls_rejects_anomalous_ranges_and_bounds_retries() {
        let dir = TempDir::new();
        for mode in [
            "status",
            "unauthorized",
            "forbidden",
            "missing",
            "offset",
            "total",
            "short",
            "extra",
            "truncated-file",
        ] {
            let (mut file, _) = coalescing_model(0, 32);
            if mode == "truncated-file" {
                file.truncate(file.len() - 3);
            }
            let size = file.len() as u64;
            let server = Server::start(move |index, request| {
                let mut reply = Reply::range(request, &file);
                if index == 0 {
                    return reply;
                }
                match mode {
                    "status" => reply.status = "200 OK",
                    "unauthorized" => reply.status = "401 Unauthorized",
                    "forbidden" => reply.status = "403 Forbidden",
                    "missing" => reply.status = "404 Not Found",
                    "offset" => {
                        reply.headers = reply
                            .headers
                            .replace("Content-Range: bytes ", "Content-Range: bytes 9")
                    }
                    "total" => {
                        reply.headers = reply
                            .headers
                            .replace(&format!("/{size}"), &format!("/{}", size + 1))
                    }
                    "short" => reply.body.truncate(1),
                    "extra" => {
                        let actual = reply.body.len();
                        reply.body.push(1);
                        reply.headers = reply.headers.replace(
                            &format!("Content-Length: {actual}"),
                            "Transfer-Encoding: chunked",
                        );
                        let mut framed = format!("{:x}\r\n", reply.body.len()).into_bytes();
                        framed.extend(reply.body);
                        framed.extend(b"\r\n0\r\n\r\n");
                        reply.body = framed;
                    }
                    _ => unreachable!(),
                }
                reply
            })
            .await;
            let dest = dir.path("out.gguf");
            let result = recompose(
                &mut server.source(&[Some(size)]),
                &stage(0, Some(1)),
                &dest,
                &SPACE,
                &Default::default(),
            )
            .await;
            assert!(result.is_err(), "{mode}");
            assert_not_installed(&dest);
            let requests = server.requests();
            match mode {
                "truncated-file" => {
                    assert!(matches!(result, Err(RecomposeError::InvalidGguf(_))));
                    assert_eq!(requests.len(), 1);
                }
                "short" => {
                    assert_eq!(requests.len(), 5);
                    for pair in requests[1..].windows(2) {
                        let previous = pair[0].range.as_ref().unwrap();
                        assert_eq!(pair[1].range, Some(previous.start + 1..previous.end));
                    }
                }
                _ => assert_eq!(requests.len(), 2, "{mode}"),
            }
        }
    }

    #[tokio::test]
    async fn tls_retries_throttling_and_server_errors_with_retry_after() {
        let (file, _) = coalescing_model(0, 32);
        let size = file.len() as u64;
        let server = Server::start(move |index, request| match index {
            1 => Reply::empty(
                "429 Too Many Requests",
                "Retry-After: 1\r\nContent-Length: 0\r\n",
            ),
            2 => Reply::empty(
                "503 Service Unavailable",
                "Retry-After: 1\r\nContent-Length: 0\r\n",
            ),
            _ => Reply::range(request, &file),
        })
        .await;
        let dir = TempDir::new();
        let start = tokio::time::Instant::now();
        let report = recompose(
            &mut server.source(&[Some(size)]),
            &stage(0, Some(1)),
            &dir.path("out.gguf"),
            &SPACE,
            &Default::default(),
        )
        .await
        .unwrap();
        assert!(start.elapsed() >= Duration::from_secs(2));
        assert_eq!(report.range_requests, 4);
        let requests = server.requests();
        assert!(requests[1..]
            .iter()
            .all(|request| request.range == requests[1].range));
    }

    #[tokio::test]
    async fn tls_checks_space_before_weight_ranges() {
        let dir = TempDir::new();
        let (file, _) = coalescing_model(0, 32);
        let size = file.len() as u64;
        let server = Server::start(move |_, request| Reply::range(request, &file)).await;
        let dest = dir.path("out.gguf");
        fs::write(partial_path(&dest), b"leftover").unwrap();
        let mut source = server.source(&[Some(size)]);
        let spec = stage(0, Some(1));
        let model = inspect_model(&mut source).await.unwrap();
        let selected = select_stage_tensors(&model, &spec).unwrap();
        let required = build_recomposed_header(&model, &selected)
            .unwrap()
            .exact_size
            + DISK_RESERVE_BYTES;
        let result = recompose(
            &mut source,
            &spec,
            &dest,
            &FreeSpace(required - 1),
            &Default::default(),
        )
        .await;
        assert!(
            matches!(result, Err(RecomposeError::InsufficientSpace { required: need, available }) if need == required && available == required - 1)
        );
        assert_eq!(server.requests().len(), 2);
        assert!(server
            .requests()
            .iter()
            .all(|request| request.range == Some(0..size)));
        assert_not_installed(&dest);
    }

    #[tokio::test]
    async fn cleans_up_partial_when_a_weight_write_fails() {
        struct FullDisk<'a>(&'a mut File, usize);
        impl Read for FullDisk<'_> {
            fn read(&mut self, data: &mut [u8]) -> io::Result<usize> {
                self.0.read(data)
            }
        }
        impl Write for FullDisk<'_> {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                if self.1 == 0 {
                    return Err(io::Error::from(io::ErrorKind::StorageFull));
                }
                let wrote = self.0.write(&data[..data.len().min(self.1)])?;
                self.1 -= wrote;
                Ok(wrote)
            }
            fn flush(&mut self) -> io::Result<()> {
                self.0.flush()
            }
        }
        let dir = TempDir::new();
        let (file, _) = coalescing_model(0, 32);
        let mut source = LocalFileSource::new(&[dir.write("input.gguf", &file)]).unwrap();
        let model = inspect_model(&mut source).await.unwrap();
        let selected = select_stage_tensors(&model, &stage(0, Some(1))).unwrap();
        let header = build_recomposed_header(&model, &selected).unwrap();
        let dest = dir.path("out.gguf");
        let mut partial = PartialFile::open(&dest).unwrap();
        let cancel = AtomicBool::new(false);
        let mut on_progress = |_, _| {};
        let mut progress = DownloadProgress::new(&cancel, &mut on_progress, 0, 0);
        let mut tensor_sha256 = BTreeMap::new();
        let error = write_stage(
            &mut source,
            &model,
            &selected,
            &header,
            &Default::default(),
            1,
            FullDisk(&mut partial.file, header.data_offset as usize + 8),
            None,
            &mut tensor_sha256,
            &BTreeMap::new(),
            None,
            &mut progress,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(error, RecomposeError::Io(error) if error.kind() == io::ErrorKind::StorageFull)
        );
        assert_eq!(
            partial.file.metadata().unwrap().len(),
            header.data_offset + 8
        );
        drop(partial);
        assert_not_installed(&dest);
    }

    #[cfg(unix)]
    #[test]
    fn partial_refuses_symlinks_hard_links_and_concurrent_writers() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let dir = TempDir::new();
        let sentinel = dir.write("sentinel", b"untouched");
        let dest = dir.path("out.gguf");
        let path = partial_path(&dest);
        symlink(&sentinel, &path).unwrap();
        assert!(PartialFile::open(&dest).is_err());
        fs::remove_file(&path).unwrap();
        fs::hard_link(&sentinel, &path).unwrap();
        assert!(PartialFile::open(&dest).is_err());
        fs::remove_file(&path).unwrap();
        assert_eq!(fs::read(&sentinel).unwrap(), b"untouched");
        fs::write(&path, b"leftover").unwrap();
        let mut partial = PartialFile::open(&dest).unwrap();
        assert_eq!(partial.file.metadata().unwrap().len(), 0);
        assert_eq!(
            partial.file.metadata().unwrap().permissions().mode() & 0o777,
            0o600
        );
        partial.file.write_all(b"active").unwrap();
        assert!(PartialFile::open(&dest).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"active");
        drop(partial);
        assert_not_installed(&dest);
    }

    #[tokio::test]
    async fn fused_draft_block_is_kept_only_in_a_drafting_tail() {
        let dir = TempDir::new();
        for tied in [false, true] {
            let tensors = fused_weights(tied);
            let file = gguf(3, 32, &fused_metadata(), &tensors);
            let original = load(&file);
            let mut source = MemorySource::new(vec![file.clone()]);
            // Head, middle, plain tail and drafting tail.
            for (case, (start, end, draft)) in
                [(0, 1, false), (1, 2, false), (2, 3, false), (2, 3, true)]
                    .into_iter()
                    .enumerate()
            {
                let dest = dir.path(&format!("{tied}-{case}.gguf"));
                let spec = StageSliceSpec {
                    include_mtp: draft,
                    ..stage(start, Some(end))
                };
                let report = recompose(&mut source, &spec, &dest, &SPACE, &Default::default())
                    .await
                    .unwrap();
                let embeddings = start == 0 || (end == 3 && (tied || draft));
                assert_eq!(
                    report.tensor_sha256.contains_key("token_embd.weight"),
                    embeddings
                );
                let block = report
                    .tensor_sha256
                    .keys()
                    .filter(|name| name.starts_with("blk.3."))
                    .count();
                assert_eq!(block, if draft { 30 } else { 0 });
                assert_eq!(report.n_layer, 3);

                // The engine counts the trunk as all layers minus the predictive one, in every slice.
                let output = fs::read(&dest).unwrap();
                let header = load(&output);
                for kv in &original.kvs {
                    let (kind, raw) = header.value(&output, &kv.key).unwrap();
                    if kv.key == "general.alignment" {
                        assert_eq!(kind, KV_U32);
                        assert_eq!(
                            raw,
                            (RECOMPOSED_ALIGNMENT as u32).to_le_bytes().as_slice(),
                            "general.alignment"
                        );
                    } else {
                        assert_eq!(
                            (kind, raw),
                            (kv.value_type, &file[kv.payload.clone()]),
                            "{}",
                            kv.key
                        );
                    }
                }
                assert_eq!(
                    verify_fused_mtp_tail_file(&dest).is_ok(),
                    draft,
                    "case {case}"
                );
            }
            for (start, end) in [(0, 1), (1, 2)] {
                let spec = StageSliceSpec {
                    include_mtp: true,
                    ..stage(start, Some(end))
                };
                assert!(matches!(
                    recomposed_size(&inspect_model(&mut source).await.unwrap(), &spec),
                    Err(RecomposeError::InvalidStage(_))
                ));
            }
        }

        let tail = StageSliceSpec {
            include_mtp: true,
            ..stage(2, None)
        };
        // Neither a model without the predictive layer nor one missing its projection can draft.
        let plain = gguf(3, 32, &metadata("llama", 3, 32), &model_weights(3));
        for bytes in [plain, fused_qwen4(false, "blk.3.nextn.eh_proj.weight")] {
            let mut source = MemorySource::new(vec![bytes]);
            let model = inspect_model(&mut source).await.unwrap();
            assert!(recomposed_size(&model, &tail).is_err());
        }

        for (dropped, expected) in [
            (
                "blk.3.attn_q.weight",
                "missing draft tensor blk.3.attn_q.weight",
            ),
            ("blk.3.nextn.eh_proj.weight", "nextn.eh_proj"),
            ("output_hc_up.weight", "output_hc_up"),
            ("token_embd.weight", "token_embd.weight"),
        ] {
            let dest = dir.path("incomplete.gguf");
            let spec = StageSliceSpec {
                drop_tensors: vec![dropped.into()],
                ..tail.clone()
            };
            let mut source = MemorySource::new(vec![fused_qwen4(false, "")]);
            recompose(&mut source, &spec, &dest, &SPACE, &Default::default())
                .await
                .unwrap();
            let error = verify_fused_mtp_tail_file(&dest).unwrap_err().to_string();
            assert!(error.contains(expected), "{dropped}: {error}");
        }
    }

    #[tokio::test]
    async fn verifies_report_and_detects_one_byte_corruption_and_truncation() {
        let dir = TempDir::new();
        let (file, _) = coalescing_model(0, 32);
        let mut source = LocalFileSource::new(&[dir.write("input.gguf", &file)]).unwrap();
        let (dest, manifest) =
            custom_stage_paths(&dir.0, "0123456789abcdef", 0, 1, true, false, false).unwrap();
        assert_eq!(
            dest.strip_prefix(&dir.0).unwrap(),
            Path::new("custom/0123456789abcdef/stage_0_1_h.gguf")
        );
        assert_eq!(manifest.extension().unwrap(), "json");
        assert_eq!(
            stage_cache_filename(0, 2, true, true, false),
            "stage_0_2_h_t.gguf"
        );
        assert!(custom_stage_paths(&dir.0, "../../unsafe", 0, 1, true, false, false).is_err());
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        let report = recompose(
            &mut source,
            &stage(0, Some(1)),
            &dest,
            &SPACE,
            &Default::default(),
        )
        .await
        .unwrap();
        let report = serde_json::from_slice(&serde_json::to_vec(&report).unwrap()).unwrap();
        verify_recomposed_gguf(&dest, &report).unwrap();
        let mut bytes = fs::read(&dest).unwrap();
        let offset = load(&bytes).data_offset as usize;
        bytes[offset] ^= 1;
        fs::write(&dest, &bytes).unwrap();
        assert!(matches!(
            verify_recomposed_gguf(&dest, &report),
            Err(RecomposeError::Integrity(_))
        ));
        bytes.pop();
        fs::write(&dest, bytes).unwrap();
        assert!(matches!(
            verify_recomposed_gguf(&dest, &report),
            Err(RecomposeError::Integrity(_))
        ));
    }

    #[tokio::test]
    async fn tls_rejects_disallowed_urls_redirects_and_more_than_five_hops() {
        for disallowed in [true, false] {
            let server = Server::start(move |_, _| {
                Reply::empty(
                    "302 Found",
                    if disallowed {
                        "Location: https://example.com/weights\r\nContent-Length: 0\r\n"
                    } else {
                        "Location: /0\r\nContent-Length: 0\r\n"
                    },
                )
            })
            .await;
            for url in [
                "http://huggingface.co/weights",
                "https://example.com/weights",
                "https://huggingface.co.example.com/weights",
            ] {
                assert!(HttpRangeSource::new(
                    &server.client,
                    &[HttpSourceFile {
                        url: url.into(),
                        expected_size: None
                    }]
                )
                .is_err());
            }
            assert!(server.requests().is_empty());
            let error = inspect(&mut server.source(&[None])).await.unwrap_err();
            assert!(
                error.to_string().contains("model redirect not allowed"),
                "{error}"
            );
            assert_eq!(server.requests().len(), if disallowed { 1 } else { 6 });
        }
    }

    #[tokio::test]
    async fn tls_external_ple_is_installed_only_after_lfs_hash_verifies() {
        let data = b"test PLE weights";
        let server = Server::start(move |_, request| {
            assert!(request.range.is_none());
            Reply {
                status: "200 OK",
                headers: format!("Content-Length: {}\r\n", data.len()),
                body: data.to_vec(),
                stall: false,
            }
        })
        .await;
        let dir = TempDir::new();
        let dest = dir.path("ple.gguf");
        let url = format!("{}/ple", server.base);
        assert!(matches!(
            download_external_ple(
                &server.client,
                &url,
                &"0".repeat(64),
                data.len() as u64,
                &dest,
                &SPACE
            )
            .await,
            Err(RecomposeError::Integrity(_))
        ));
        assert_not_installed(&dest);
        download_external_ple(
            &server.client,
            &url,
            &digest(data),
            data.len() as u64,
            &dest,
            &SPACE,
        )
        .await
        .unwrap();
        assert_eq!(fs::read(&dest).unwrap(), data);
        assert!(!partial_path(&dest).exists());
        assert_eq!(server.requests().len(), 2);
    }

    struct MemorySource {
        files: Vec<Vec<u8>>,
        stats: TransferStats,
    }

    impl MemorySource {
        fn new(files: Vec<Vec<u8>>) -> Self {
            Self {
                files,
                stats: TransferStats::default(),
            }
        }
    }

    impl RangeSource for MemorySource {
        fn file_count(&self) -> usize {
            self.files.len()
        }

        fn file_size(&self, file_idx: usize) -> Option<u64> {
            Some(self.files.get(file_idx)?.len() as u64)
        }

        fn stats(&self) -> TransferStats {
            self.stats
        }

        async fn read_range(
            &mut self,
            file_idx: usize,
            range: Range<u64>,
            mut consume: impl FnMut(&[u8]) -> Result<()> + Send,
        ) -> Result<()> {
            self.stats.requests += 1;
            for chunk in self.files[file_idx][range.start as usize..range.end as usize].chunks(16) {
                self.stats.bytes += chunk.len() as u64;
                consume(chunk)?;
            }
            Ok(())
        }
    }

    #[tokio::test]
    async fn verifies_exact_source_header_before_weight_ranges() {
        let dir = TempDir::new();
        let kvs = metadata("llama", 3, 64);
        let weights = model_weights(3);
        let mut bytes = gguf(3, 64, &kvs, &weights);
        let header_end = 24
            + kvs
                .iter()
                .map(|(key, _, raw)| 12 + key.len() + raw.len())
                .sum::<usize>()
            + weights
                .iter()
                .map(|tensor| 32 + tensor.name.len())
                .sum::<usize>();
        let expected = digest(&bytes[..header_end]);
        let padding_end = load(&bytes).data_offset as usize;
        assert!(header_end < padding_end);
        bytes[header_end..padding_end].fill(0xff);
        let mut source = MemorySource::new(vec![bytes]);
        let wrong = StageSliceSpec {
            expected_header_sha256: Some("0".repeat(64)),
            ..stage(0, Some(2))
        };
        let dest = dir.path("stage.gguf");
        let err = recompose(&mut source, &wrong, &dest, &SPACE, &Default::default())
            .await
            .unwrap_err();
        assert!(matches!(err, RecomposeError::Integrity(_)));
        assert_eq!(source.stats().requests, 1);
        assert_not_installed(&dest);
        let model = inspect_model(&mut source).await.unwrap();
        assert_eq!(model.info.header_sha256, expected);
        let right = StageSliceSpec {
            expected_header_sha256: Some(expected.to_uppercase()),
            ..wrong
        };
        let cancel = AtomicBool::new(false);
        let mut callback = |_, _| {};
        let report = recompose_model_with_progress(
            &mut source,
            &model,
            &right,
            &dest,
            &SPACE,
            &Default::default(),
            None,
            &mut DownloadProgress::new(&cancel, &mut callback, 0, 0),
        )
        .await
        .unwrap();
        verify_recomposed_gguf(&dest, &report).unwrap();
    }

    fn custom_fixture(
        url_base: &str,
        files: &[Vec<u8>],
        roles: &[&str],
    ) -> (ModelRef, CustomStageSource) {
        let repo = "org/model";
        let commit = "a".repeat(40);
        let src = CustomStageSource {
            repo: repo.into(),
            commit_sha: commit.clone(),
            header_sha256: load(&files[0]).header_sha256,
            files: files
                .iter()
                .zip(roles)
                .enumerate()
                .map(|(index, (bytes, role))| CustomStageFile {
                    url: format!("{url_base}/{repo}/resolve/{commit}/{index}.gguf"),
                    size: bytes.len() as u64,
                    sha256: digest(bytes),
                    role: (*role).into(),
                    local_name: format!("{index}.gguf"),
                })
                .collect(),
            merkle_root: Vec::new(),
            seed_peers: Vec::new(),
        };
        let model = ModelRef {
            model_id: "custom".into(),
            weights_sha256: models::weights_sha256(src.files.iter().map(|file| {
                (
                    file.local_name.as_str(),
                    match file.role.as_str() {
                        "trunk" => FileRole::Trunk,
                        "tail_mtp" => FileRole::TailMtp,
                        _ => FileRole::HeadShard,
                    },
                    file.sha256.as_str(),
                )
            }))
            .to_vec(),
            ..Default::default()
        };
        (model, src)
    }

    pub(crate) async fn offline_head_fixture(dir: &Path) -> (ModelRef, CustomStageSource) {
        let bytes = gguf(3, 32, &metadata("llama", 3, 32), &model_weights(3));
        let (model, source) = custom_fixture("https://huggingface.co:1", std::slice::from_ref(&bytes), &["trunk"]);
        let fingerprint = hex::encode(&model.weights_sha256);
        let path = custom_stage_paths(dir, &fingerprint[..16], 0, 1, true, false, false).unwrap().0;
        let mut local = MemorySource::new(vec![bytes]);
        let report = recompose(&mut local, &stage(0, Some(1)), &path, &FreeSpace(u64::MAX), &RecomposeOptions::default()).await.unwrap();
        custom_cache::StageSidecar {
            file_stamp: file_stamp(&path, report.output_bytes).unwrap().unwrap(),
            report, model_fp: fingerprint, model_id: model.model_id.clone(),
            room_id: "custom-room".into(), repo: source.repo.clone(),
            commit_sha: source.commit_sha.clone(), header_sha256: source.header_sha256.clone(),
            layer_start: 0, layer_end: 1, is_head: true, is_tail: false, include_mtp: false,
            split_count: Some(1), ple_file: None, mtp_file: None,
        }.save(&path).unwrap();
        (model, source)
    }

    pub(crate) enum HfReply {
        Normal,
        StallWeights,
        ChangedWeights,
        CorruptPle,
    }

    pub(crate) struct HfMock {
        server: Server,
        pub model: ModelRef,
        pub source: CustomStageSource,
        pub total_bytes: u64,
    }

    impl HfMock {
        pub async fn layers(interval: Duration, reply: HfReply) -> Self {
            let mut weights = model_weights(40);
            for tensor in &mut weights {
                if tensor.name.starts_with("blk.") && tensor.name.ends_with(".weight") {
                    tensor.bytes.resize(128 * 1024, tensor.bytes[0]);
                }
            }
            let file = gguf(3, 32, &metadata("llama", 40, 32), &weights);
            Self::new(vec![file], vec!["trunk"], interval, reply).await
        }

        /// The fused model of `fused_qwen4`.
        pub async fn fused(tied: bool, without: &str) -> Self {
            Self::new(
                vec![fused_qwen4(tied, without)],
                vec!["trunk"],
                Duration::ZERO,
                HfReply::Normal,
            )
            .await
        }

        pub async fn ple(index: usize, reply: HfReply) -> Self {
            let (files, roles) = ple_split_fixture(index);
            Self::new(files, roles, Duration::ZERO, reply).await
        }

        /// Three layers, with the PLE table in file 1 and the draft block in file 2.
        pub async fn draft(architecture: &str, reply: HfReply) -> Self {
            let trunk = gguf(3, 32, &metadata(architecture, 3, 32), &model_weights(3));
            let draft = gguf(3, 32, &metadata(architecture, 1, 32), &[weight("mtp.weight", 40, 9)]);
            let files = vec![trunk, b"standalone PLE".to_vec(), draft];
            Self::new(files, vec!["trunk", "head_shard", "tail_mtp"], Duration::ZERO, reply).await
        }

        pub fn file_requests(&self, index: usize) -> usize {
            let name = format!("/{index}.gguf");
            self.server.log.lock().unwrap().iter().filter(|request| request.path.ends_with(&name)).count()
        }

        async fn new(files: Vec<Vec<u8>>, roles: Vec<&str>, interval: Duration, reply: HfReply) -> Self {
            let total_bytes = files.iter().map(|file| file.len() as u64).sum();
            let files = std::sync::Arc::new(files);
            let bodies = files.clone();
            let server = Server::start_streaming(move |_, request| {
                let name = request.path.rsplit('/').next().unwrap();
                let index: usize = name.strip_suffix(".gguf").unwrap().parse().unwrap();
                let file = &bodies[index];
                if request.range.is_none() {
                    let mut response = Reply::empty("200 OK", format!("Content-Length: {}\r\n", file.len()));
                    response.body = file.clone();
                    if matches!(reply, HfReply::CorruptPle) {
                        response.body[0] ^= 1;
                    }
                    return response;
                }
                if request.if_match.is_some() && matches!(reply, HfReply::ChangedWeights) {
                    return Reply::empty("412 Precondition Failed", "Content-Length: 0\r\n");
                }
                let mut response = Reply::range(request, file);
                if request.if_match.is_some() && matches!(reply, HfReply::StallWeights) {
                    response.body.truncate(128 * 1024);
                    response.stall = true;
                }
                response
            }, interval).await;
            let (mut model, source) = custom_fixture(&server.base, &files, &roles);
            model.quantization = "Q4_TEST".into();
            Self { server, model, source, total_bytes }
        }

        pub fn client(&self) -> HttpDownloadClient {
            self.server.client.clone()
        }

        pub fn requests(&self) -> usize {
            self.server.log.lock().unwrap().len()
        }

        // Initial header windows may overread; weight requests carry the established ETag.
        pub fn weight_requests(&self) -> usize {
            self.server.log.lock().unwrap().iter().filter(|request| request.if_match.is_some()).count()
        }

        pub fn range_bytes_since(&self, first: usize) -> u64 {
            self.server.log.lock().unwrap()[first..].iter()
                .filter_map(|request| request.range.as_ref())
                .map(|range| range.end - range.start)
                .sum()
        }

        /// Weight bytes asked since the request number `first`, without the header windows.
        pub fn weight_bytes_since(&self, first: usize) -> u64 {
            self.server.log.lock().unwrap()[first..]
                .iter()
                .filter(|request| request.if_match.is_some())
                .filter_map(|request| request.range.as_ref())
                .map(|range| range.end - range.start)
                .sum()
        }

        pub fn whole_file_requests(&self) -> usize {
            self.server.log.lock().unwrap().iter().filter(|request| request.range.is_none()).count()
        }
    }

    #[test]
    fn validates_custom_source_and_recomputes_fingerprint() {
        let file = gguf(3, 32, &metadata("llama", 3, 32), &model_weights(3));
        let (model, src) = custom_fixture("https://huggingface.co", &[file], &["trunk"]);
        assert_eq!(
            validate_custom_source(Some(&model), &src).unwrap().model_fp,
            hex::encode(&model.weights_sha256)
        );
        let mut wrong = model.clone();
        wrong.weights_sha256[0] ^= 1;
        assert!(validate_custom_source(Some(&wrong), &src).is_err());
        wrong.weights_sha256.pop();
        assert!(validate_custom_source(Some(&wrong), &src).is_err());
        assert!(validate_custom_source(None, &src).is_err());
        let corruptions: [fn(&mut CustomStageSource); 10] = [
            |src: &mut CustomStageSource| {
                src.commit_sha.pop();
            },
            |src| src.commit_sha = "g".repeat(40),
            |src| src.files[0].url = src.files[0].url.replace(&src.commit_sha, "main"),
            |src| src.files[0].url = src.files[0].url.replace("org/model", "org/another"),
            |src| src.files[0].url = src.files[0].url.replace("huggingface.co", "example.org"),
            |src| src.files[0].local_name = "part..gguf".into(),
            |src| src.files[0].local_name = "../outside.gguf".into(),
            |src| src.files[0].size = 0,
            |src| src.files[0].sha256 = "wrong".into(),
            |src| src.files[0].role = "tail_mtp".into(),
        ];
        for corrupt in corruptions {
            let mut bad = src.clone();
            corrupt(&mut bad);
            assert!(matches!(
                validate_custom_source(Some(&model), &bad),
                Err(RecomposeError::InvalidStage(_))
            ));
        }
    }

    #[test]
    fn validates_one_final_draft_file_and_keeps_it_apart() {
        let trunk = gguf(3, 32, &metadata("qwen4exp", 3, 32), &model_weights(3));
        let files = [trunk, b"standalone PLE".to_vec(), b"draft block".to_vec()];
        let roles = ["trunk", "head_shard", "tail_mtp"];
        let (model, src) = custom_fixture("https://huggingface.co", &files, &roles);
        let validated = validate_custom_source(Some(&model), &src).unwrap();
        assert_eq!(validated.model_fp, hex::encode(&model.weights_sha256));
        assert_eq!(validated.source.files, src.files[..2]);
        assert_eq!(validated.tail_mtp.as_ref(), Some(&src.files[2]));

        // The fingerprint covers the draft file.
        let mut other = src.clone();
        other.files[2].sha256 = "1".repeat(64);
        assert!(validate_custom_source(Some(&model), &other).is_err());

        // Each case has a matching fingerprint, so only the rule under test can refuse it.
        let refused = |corrupt: fn(&mut Vec<CustomStageFile>)| {
            let mut bad = src.clone();
            corrupt(&mut bad.files);
            let model = ModelRef {
                weights_sha256: models::weights_sha256(bad.files.iter().map(|file| {
                    let role = match file.role.as_str() {
                        "trunk" => FileRole::Trunk,
                        "tail_mtp" => FileRole::TailMtp,
                        _ => FileRole::HeadShard,
                    };
                    (file.local_name.as_str(), role, file.sha256.as_str())
                }))
                .to_vec(),
                ..model.clone()
            };
            assert!(matches!(
                validate_custom_source(Some(&model), &bad),
                Err(RecomposeError::InvalidStage(_))
            ));
        };
        refused(|files| files.swap(1, 2));
        refused(|files| {
            let mut second = files[2].clone();
            second.local_name = "second.gguf".into();
            second.url = second.url.replace("2.gguf", "second.gguf");
            second.sha256 = "2".repeat(64);
            files.push(second);
        });
        refused(|files| files[2].url = files[0].url.clone());
        refused(|files| files[2].sha256 = files[0].sha256.to_ascii_uppercase());
        refused(|files| files[2].local_name = files[1].local_name.clone());
        refused(|files| files[2].local_name = "stage_2_3_t.gguf".into());
        refused(|files| files[2].local_name = "stage_2_3_t.json".into());
        refused(|files| files[2].local_name = "../draft.gguf".into());
        refused(|files| files[2].url = files[2].url.replace(&"a".repeat(40), "main"));
        refused(|files| {
            files.drain(..2);
        });
    }

    fn ple_split_fixture(ple_index: usize) -> (Vec<Vec<u8>>, Vec<&'static str>) {
        let mut weights = model_weights(3);
        let num_tensors = weights.len() as i32 + i32::from(ple_index < 3);
        let mut files = Vec::new();
        let mut roles = vec!["trunk"; 3];
        for index in 0..3 {
            let mut kvs = split_metadata(index, 3, num_tensors);
            if index == 0 {
                kvs.extend(metadata("qwen4exp", 3, 32));
                kvs.push(entry("qwen4exp.ple.layers", KV_U32, 3u32.to_le_bytes()));
            }
            let mut split = if index < 2 {
                weights.drain(..3).collect()
            } else {
                std::mem::take(&mut weights)
            };
            if usize::from(index) == ple_index {
                roles[ple_index] = "head_shard";
                split.push(weight("per_layer_token_embd.weight", 24, 55));
            }
            files.push(gguf(3, 32, &kvs, &split));
        }
        if ple_index == 3 {
            roles.push("head_shard");
            files.push(b"standalone PLE".to_vec());
        }
        (files, roles)
    }

    #[tokio::test]
    async fn split_count_classifies_middle_last_and_external_ple() {
        for index in [1, 2, 3] {
            let (files, roles) = ple_split_fixture(index);
            let (_, src) = custom_fixture("https://huggingface.co", &files, &roles);
            let mut source = MemorySource::new(files[..3].to_vec());
            let (first, raw) = read_header(&mut source, 0).await.unwrap();
            let count = first.split_count(&raw).unwrap();
            let (splits, external) = classify_custom_files(&src, count).unwrap();
            assert_eq!(splits.len(), 3);
            assert_eq!(external.is_some(), index == 3);
            if index < 3 {
                assert_eq!(splits[index].role, "head_shard");
            }
            let model = read_remaining_splits(&mut source, first, raw, &AtomicBool::new(false))
                .await
                .unwrap();
            let spec = StageSliceSpec {
                external_ple: external.is_some(),
                include_mtp: false,
                ..stage(0, Some(2))
            };
            let tensors = select_stage_tensors(&model, &spec).unwrap();
            assert_eq!(
                tensors
                    .iter()
                    .any(|tensor| tensor.name == "per_layer_token_embd.weight"),
                index < 3
            );
            let mut invalid = src.clone();
            invalid.files.truncate(2);
            assert!(matches!(
                classify_custom_files(&invalid, count),
                Err(RecomposeError::InvalidStage(_))
            ));
            invalid.files = src.files.clone();
            invalid.files.resize(5, src.files[0].clone());
            assert!(matches!(
                classify_custom_files(&invalid, count),
                Err(RecomposeError::InvalidStage(_))
            ));
            invalid.files.resize(4, src.files[0].clone());
            invalid.files[3].role = "trunk".into();
            assert!(matches!(
                classify_custom_files(&invalid, count),
                Err(RecomposeError::InvalidStage(_))
            ));
        }
    }

    #[tokio::test]
    async fn tls_custom_inspect_reads_each_split_header_once() {
        for index in [1, 2, 3] {
            let (files, roles) = ple_split_fixture(index);
            let served = files.clone();
            let server = Server::start(move |_, request| {
                let name = request.path.rsplit('/').next().unwrap();
                let index: usize = name.trim_end_matches(".gguf").parse().unwrap();
                assert!(index < 3, "standalone PLE fetched during inspect");
                Reply::range(request, &served[index])
            })
            .await;
            let (reference, src) = custom_fixture(&server.base, &files, &roles);
            let validated = validate_custom_source(Some(&reference), &src).unwrap();
            let cancel = AtomicBool::new(false);
            let (mut source, model, external) =
                inspect_custom_model(&server.client, &validated, &cancel)
                    .await
                    .unwrap();
            assert_eq!(external.is_some(), index == 3);
            assert_eq!(server.requests().len(), 3);
            let dir = TempDir::new();
            let mut callback = |_, _| {};
            let spec = StageSliceSpec {
                external_ple: external.is_some(),
                include_mtp: false,
                ..stage(0, Some(2))
            };
            recompose_model_with_progress(
                &mut source,
                &model,
                &spec,
                &dir.path("stage.gguf"),
                &SPACE,
                &Default::default(),
                None,
                &mut DownloadProgress::new(&cancel, &mut callback, 0, 0),
            )
            .await
            .unwrap();
            assert!(server.requests()[3..].iter().all(|request| request
                .range
                .as_ref()
                .unwrap()
                .start
                > 0));
        }
    }

    async fn test_sibling_reuse(mut source: impl RangeSource) {
        let dir = TempDir::new();
        let fp = "ab".repeat(32);
        let commit = "cd".repeat(20);
        let (first, _) = custom_stage_paths(&dir.0, &fp[..16], 0, 20, true, false, false).unwrap();
        let (dest, _) = custom_stage_paths(&dir.0, &fp[..16], 0, 18, true, false, false).unwrap();
        let parsed = inspect_model(&mut source).await.unwrap();
        let header_sha = &parsed.info.header_sha256;
        let cancel = AtomicBool::new(false);
        let mut steps = Vec::new();
        let mut callback = |done, total| steps.push((done, total));
        let report = recompose_model_with_progress(
            &mut source,
            &parsed,
            &stage(0, Some(20)),
            &first,
            &SPACE,
            &Default::default(),
            None,
            &mut DownloadProgress::new(&cancel, &mut callback, 0, 0),
        )
        .await
        .unwrap();
        let sidecar = custom_cache::StageSidecar {
            file_stamp: file_stamp(&first, report.output_bytes).unwrap().unwrap(),
            report,
            model_fp: fp.clone(),
            model_id: "custom".into(),
            repo: "org/model".into(),
            room_id: "room".into(),
            commit_sha: commit.clone(),
            header_sha256: header_sha.clone(),
            layer_start: 0,
            layer_end: 20,
            is_head: true,
            is_tail: false,
            include_mtp: false,
            split_count: None,
            ple_file: None,
            mtp_file: None,
        };
        sidecar.save(&first).unwrap();
        for corrupt in [false, true] {
            if corrupt {
                let output = fs::read(&first).unwrap();
                let header = load(&output);
                let mut file = fs::OpenOptions::new().write(true).open(&first).unwrap();
                file.seek(SeekFrom::Start(
                    header.data_offset + header.tensors[0].offset,
                ))
                .unwrap();
                file.write_all(&[0x99]).unwrap();
            }
            let before = source.stats();
            let report = recompose_model_with_progress(
                &mut source,
                &parsed,
                &stage(0, Some(18)),
                &dest,
                &SPACE,
                &Default::default(),
                Some(SiblingSource {
                    sibling_dir: first.parent().unwrap(),
                    expected_model_fp: &fp,
                    expected_commit_sha: &commit,
                    expected_header_sha256: header_sha,
                }),
                &mut DownloadProgress::new(&cancel, &mut callback, 0, 0),
            )
            .await
            .unwrap();
            verify_recomposed_gguf(&dest, &report).unwrap();
            assert_eq!(
                report.tensor_sha256["token_embd.weight"],
                sidecar.report.tensor_sha256["token_embd.weight"]
            );
            assert_eq!(
                source.stats().requests - before.requests,
                u64::from(corrupt)
            );
            assert_eq!(report.bytes_downloaded, if corrupt { 19 } else { 0 });
        }
        assert!(steps.iter().any(|(done, total)| *done > 0 && done < total));
    }

    #[tokio::test]
    async fn sibling_reuse_and_corruption_fallback() {
        let bytes = gguf(3, 32, &metadata("llama", 22, 32), &model_weights(22));
        test_sibling_reuse(MemorySource::new(vec![bytes])).await;
    }

    #[tokio::test]
    async fn tls_sibling_reuse_avoids_all_weight_ranges() {
        let bytes = gguf(3, 32, &metadata("llama", 22, 32), &model_weights(22));
        let size = bytes.len() as u64;
        let server = Server::start(move |_, request| Reply::range(request, &bytes)).await;
        test_sibling_reuse(server.source(&[Some(size)])).await;
        assert_eq!(server.requests().len(), 3);
    }

    #[tokio::test]
    async fn cancellation_removes_partial_and_stops_verification() {
        let dir = TempDir::new();
        let mut source = MemorySource::new(vec![gguf(
            3,
            32,
            &metadata("llama", 3, 32),
            &model_weights(3),
        )]);
        let model = inspect_model(&mut source).await.unwrap();
        let spec = stage(0, Some(2));
        let output = dir.path("stage.gguf");
        let cancel = AtomicBool::new(false);
        let mut callback = |done, _| {
            if done > 0 {
                cancel.store(true, Ordering::Relaxed);
            }
        };
        let error = recompose_model_with_progress(
            &mut source,
            &model,
            &spec,
            &output,
            &SPACE,
            &Default::default(),
            None,
            &mut DownloadProgress::new(&cancel, &mut callback, 0, 0),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, RecomposeError::Cancelled));
        assert_not_installed(&output);
        let report = recompose(&mut source, &spec, &output, &SPACE, &Default::default())
            .await
            .unwrap();
        cancel.store(false, Ordering::Relaxed);
        assert!(matches!(
            verify_recomposed_gguf_cancellable(&output, &report, &cancel, &mut |_| {
                cancel.store(true, Ordering::Relaxed);
            }),
            Err(RecomposeError::Cancelled)
        ));
        assert!(output.is_file());
    }

    #[tokio::test]
    async fn cached_tail_stage_rehashes_only_after_file_stamp_changes() {
        let disk = TempDir::new();
        let fp = "ab".repeat(32);
        let (path, _) = custom_stage_paths(&disk.0, &fp[..16], 1, 3, false, true, false).unwrap();
        let mut source = MemorySource::new(vec![gguf(
            3,
            32,
            &metadata("llama", 3, 32),
            &model_weights(3),
        )]);
        let report = recompose(
            &mut source,
            &stage(1, None),
            &path,
            &SPACE,
            &Default::default(),
        )
        .await
        .unwrap();
        let sidecar = custom_cache::StageSidecar {
            file_stamp: file_stamp(&path, report.output_bytes).unwrap().unwrap(),
            report,
            model_fp: fp.clone(),
            model_id: "custom".into(),
            repo: "org/model".into(),
            room_id: "room".into(),
            commit_sha: "ab".repeat(20),
            header_sha256: "ab".repeat(32),
            layer_start: 1,
            layer_end: 3,
            is_head: false,
            is_tail: true,
            include_mtp: false,
            split_count: None,
            ple_file: None,
            mtp_file: None,
        };
        sidecar.save(&path).unwrap();
        let cancel = AtomicBool::new(false);
        let mut steps = Vec::new();
        let mut callback = |done, _| steps.push(done);
        let (cached_path, cached) = custom_cache::lookup_stage(
            path.parent().unwrap(),
            &fp,
            &sidecar.commit_sha,
            Some(&sidecar.header_sha256),
            1,
            -1,
            false,
            true,
            false,
            &mut DownloadProgress::new(&cancel, &mut callback, 0, 0),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(cached_path, path);
        assert_eq!(cached.file_stamp, sidecar.file_stamp);
        assert_eq!(steps, [sidecar.report.output_bytes]);
        let data = fs::read(&path).unwrap();
        let replacement = path.with_extension("replacement");
        fs::write(&replacement, &data).unwrap();
        fs::rename(&replacement, &path).unwrap();
        let mut callback = |_, _| {};
        let report = &sidecar.report;
        let mut progress = DownloadProgress::new(&cancel, &mut callback, 0, 0);
        let fresh = verify_cached_gguf(&path, report, &sidecar.file_stamp, &mut progress)
            .await
            .unwrap()
            .unwrap();
        assert_ne!(fresh, sidecar.file_stamp);
        let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(SeekFrom::End(-1)).unwrap();
        file.write_all(&[0xff]).unwrap();
        assert!(verify_cached_gguf(&path, report, &fresh, &mut progress)
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn progress_adds_recomposition_work_after_same_size_cache_corruption() {
        let dir = TempDir::new();
        let path = dir.path("stage.gguf");
        let mut source = MemorySource::new(vec![gguf_bytes()]);
        let model = inspect_model(&mut source).await.unwrap();
        let spec = stage(0, Some(1));
        let report = recompose(&mut source, &spec, &path, &SPACE, &Default::default())
            .await
            .unwrap();
        let size = report.output_bytes;
        let stamp = file_stamp(&path, size).unwrap().unwrap();
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, &bytes).unwrap();
        File::open(&path)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH)
            .unwrap();

        let cancel = AtomicBool::new(false);
        let mut updates = Vec::new();
        let mut on_progress = |done, total| updates.push((done, total));
        let mut progress = DownloadProgress::new(&cancel, &mut on_progress, 0, 0);
        assert!(verify_cached_gguf(&path, &report, &stamp, &mut progress)
            .await
            .unwrap()
            .is_none());
        progress.next_phase(0);
        recompose_model_with_progress(
            &mut source,
            &model,
            &spec,
            &path,
            &SPACE,
            &Default::default(),
            None,
            &mut progress,
        )
        .await
        .unwrap();

        let end_of_verify = updates
            .iter()
            .position(|&(done, total)| (done, total) == (size - 1, size))
            .unwrap();
        let first_write = updates[end_of_verify + 1];
        assert!((size..2 * size - 1).contains(&first_write.0));
        assert_eq!(first_write.1, 2 * size - 1);
        assert!(updates.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert_eq!(updates.last().copied(), Some((2 * size - 1, 2 * size - 1)));
    }

    #[tokio::test]
    async fn ple_cache_verifies_changed_stamp_and_reports_progress() {
        let dir = TempDir::new();
        let data = b"standalone PLE weights";
        let path = dir.write("ple.gguf", data);
        let size = data.len() as u64;
        let url = "https://huggingface.co/org/model/resolve/main/ple.gguf";
        let sha256 = digest(data);
        let client = HttpDownloadClient::new().unwrap();
        let cancel = AtomicBool::new(false);
        let mut steps = Vec::new();
        let mut callback = |done, total| steps.push((done, total));
        let mut progress = DownloadProgress::new(&cancel, &mut callback, 0, size);
        let mut source = MemorySource::new(vec![gguf_bytes()]);
        let model = inspect_model(&mut source).await.unwrap();
        let report = recompose_model_with_progress(
            &mut source,
            &model,
            &stage(0, Some(2)),
            &dir.path("stage.gguf"),
            &SPACE,
            &Default::default(),
            None,
            &mut progress,
        )
        .await
        .unwrap();
        progress.progress_offset = report.output_bytes;
        progress.extra_total_bytes = 0;
        let stamp = download_external_ple_with_progress(
            &client,
            url,
            &sha256,
            size,
            &path,
            &SPACE,
            None,
            &mut progress,
        )
        .await
        .unwrap();
        let total = report.output_bytes + size;
        assert_eq!(steps.first(), Some(&(0, total)));
        assert_eq!(steps.last(), Some(&(total, total)));
        assert!(steps
            .windows(2)
            .all(|pair| pair[0].0 < pair[1].0 && pair[1].1 == total));
        let cached = custom_cache::FileSidecar {
            local_name: "ple.gguf".into(),
            size,
            sha256: sha256.clone(),
            file_stamp: stamp.clone(),
        };
        let replacement = dir.write("replacement.gguf", data);
        fs::rename(replacement, &path).unwrap();
        steps.clear();
        let refreshed = download_external_ple_with_progress(
            &client,
            url,
            &sha256,
            size,
            &path,
            &SPACE,
            Some(&cached),
            &mut DownloadProgress::new(&cancel, &mut |done, total| steps.push((done, total)), 0, 0),
        )
        .await
        .unwrap();
        assert_ne!(stamp, refreshed);
        assert_eq!(steps, [(0, size), (size - 1, size), (size, size)]);
        assert!(!partial_path(&path).exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn downloads_reject_symlinks_in_custom_destination_directories() {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new();
        let outside = dir.path("outside");
        fs::create_dir(&outside).unwrap();
        let custom = dir.path("custom");
        let fingerprint = custom.join("0123456789abcdef");
        let client = HttpDownloadClient::new().unwrap();
        for nested in [false, true] {
            if nested {
                fs::remove_file(&custom).unwrap();
                fs::create_dir(&custom).unwrap();
                symlink(&outside, &fingerprint).unwrap();
            } else {
                symlink(&outside, &custom).unwrap();
            }
            let mut source = MemorySource::new(vec![gguf_bytes()]);
            let dest = fingerprint.join("stage.gguf");
            let result = recompose(
                &mut source,
                &stage(0, Some(2)),
                &dest,
                &SPACE,
                &Default::default(),
            )
            .await;
            assert!(matches!(result, Err(RecomposeError::Io(_))));
            let result = download_external_ple(
                &client,
                "https://huggingface.co/ple",
                &"0".repeat(64),
                100,
                &fingerprint.join("ple.gguf"),
                &SPACE,
            )
            .await;
            assert!(matches!(result, Err(RecomposeError::Io(_))));
            assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
        }
    }

    #[tokio::test]
    async fn tls_ple_retries_and_combines_progress_without_counting_duplicate_bytes() {
        let dir = TempDir::new();
        let data = b"standalone PLE weights";
        let mut server = Server::start(move |index, request| match index {
            0 => Reply::empty("429 Too Many Requests", "Retry-After: 0\r\n"),
            1 => Reply::empty("503 Service Unavailable", ""),
            2 => {
                assert!(request.range.is_none() && request.if_match.is_none());
                Reply {
                    status: "200 OK",
                    headers: format!("Content-Length: {}\r\nETag: \"file-v1\"\r\n", data.len()),
                    body: data[..10].to_vec(),
                    stall: false,
                }
            }
            _ => {
                assert_eq!(request.range, Some(10..u64::MAX));
                assert_eq!(request.if_match.as_deref(), Some("\"file-v1\""));
                Reply::range(request, data)
            }
        })
        .await;
        server.client.backoff = Duration::from_millis(1);
        let gguf = dir.path("custom/0123456789abcdef/stage.gguf");
        let ple = gguf.with_file_name("ple.gguf");
        let mut source = MemorySource::new(vec![gguf_bytes()]);
        let model = inspect_model(&mut source).await.unwrap();
        let spec = stage(0, Some(2));
        let cancel = AtomicBool::new(false);
        let mut steps = Vec::new();
        let mut callback = |done, total| steps.push((done, total));
        let mut progress = DownloadProgress::new(&cancel, &mut callback, 0, data.len() as u64);
        let report = recompose_model_with_progress(
            &mut source,
            &model,
            &spec,
            &gguf,
            &SPACE,
            &Default::default(),
            None,
            &mut progress,
        )
        .await
        .unwrap();
        progress.progress_offset = report.output_bytes;
        progress.extra_total_bytes = 0;
        let url = format!("{}/ple", server.base);
        let stamp = download_external_ple_with_progress(
            &server.client,
            &url,
            &digest(data),
            data.len() as u64,
            &ple,
            &SPACE,
            None,
            &mut progress,
        )
        .await
        .unwrap();
        let total = report.output_bytes + data.len() as u64;
        assert_eq!(steps.first(), Some(&(0, total)));
        assert_eq!(steps.last(), Some(&(total, total)));
        assert!(steps
            .windows(2)
            .all(|pair| pair[0].0 < pair[1].0 && pair[1].1 == total));
        assert_eq!(fs::read(&ple).unwrap(), data);
        assert_eq!(server.requests().len(), 4);
        let mut callback = |_, _| {};
        let mut progress = DownloadProgress::new(&cancel, &mut callback, 0, 0);
        let cached_ple = custom_cache::FileSidecar {
            file_stamp: stamp.clone(),
            size: data.len() as u64,
            sha256: digest(data),
            local_name: "ple.gguf".into(),
        };
        let cached = download_external_ple_with_progress(
            &server.client,
            &url,
            &digest(data),
            data.len() as u64,
            &ple,
            &SPACE,
            Some(&cached_ple),
            &mut progress,
        )
        .await
        .unwrap();
        assert_eq!(cached, stamp);
        assert_eq!(server.requests().len(), 4);
    }

    #[tokio::test]
    async fn tls_ple_resume_rejects_412_etag_drift_and_invalid_content_range_without_retry() {
        let dir = TempDir::new();
        let data = b"standalone PLE weights";
        for status in ["412", "etag", "range", "200"] {
            let mut server = Server::start(move |index, request| {
                if index == 0 {
                    return Reply {
                        status: "200 OK",
                        headers: format!("Content-Length: {}\r\nETag: \"file-v1\"\r\n", data.len()),
                        body: data[..10].to_vec(),
                        stall: false,
                    };
                }
                assert_eq!(index, 1);
                assert_eq!(request.range, Some(10..u64::MAX));
                assert_eq!(request.if_match.as_deref(), Some("\"file-v1\""));
                let mut reply = Reply::range(request, data);
                match status {
                    "412" => Reply::empty("412 Precondition Failed", ""),
                    "etag" => {
                        reply.headers = reply.headers.replace("file-v1", "file-v2");
                        reply
                    }
                    "range" => {
                        reply.headers = reply.headers.replace("bytes 10-", "bytes 9-");
                        reply
                    }
                    _ => Reply::empty("200 OK", ""),
                }
            })
            .await;
            server.client.backoff = Duration::from_millis(1);
            let dest = dir.path("ple.gguf");
            let error = download_external_ple(
                &server.client,
                &format!("{}/ple", server.base),
                &digest(data),
                data.len() as u64,
                &dest,
                &SPACE,
            )
            .await
            .unwrap_err();
            match status {
                "412" | "etag" => assert!(matches!(error, RecomposeError::RemoteChanged)),
                "range" => assert!(error.to_string().contains("Content-Range")),
                _ => assert!(error.to_string().contains("expected HTTP 206")),
            }
            assert_eq!(server.requests().len(), 2);
            assert_not_installed(&dest);
        }
    }

    fn gguf_bytes() -> Vec<u8> {
        gguf(3, 32, &metadata("llama", 3, 32), &model_weights(3))
    }

    #[tokio::test]
    async fn tls_ple_stops_on_cancel_and_terminal_status() {
        let dir = TempDir::new();
        let server = Server::start(|index, _| match index {
            0 => Reply::empty("401 Unauthorized", ""),
            1 => Reply::empty("403 Forbidden", ""),
            2 => Reply::empty("404 Not Found", ""),
            3 => Reply::empty("412 Precondition Failed", ""),
            _ => Reply {
                status: "200 OK",
                headers: "Content-Length: 100\r\n".into(),
                body: vec![0; 20],
                stall: true,
            },
        })
        .await;
        let dest = dir.path("ple.gguf");
        let url = format!("{}/ple", server.base);
        for index in 1..=4 {
            assert!(download_external_ple(
                &server.client,
                &url,
                &"0".repeat(64),
                100,
                &dest,
                &SPACE
            )
            .await
            .is_err());
            assert_eq!(server.requests().len(), index);
            assert_not_installed(&dest);
        }
        let cancel = AtomicBool::new(false);
        let mut callback = |done, _| {
            if done != 0 {
                cancel.store(true, Ordering::Relaxed);
            }
        };
        let error = download_external_ple_with_progress(
            &server.client,
            &url,
            &"0".repeat(64),
            100,
            &dest,
            &SPACE,
            None,
            &mut DownloadProgress::new(&cancel, &mut callback, 0, 0),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, RecomposeError::Cancelled));
        assert_not_installed(&dest);
        assert_eq!(server.requests().len(), 5);
    }

    #[tokio::test]
    async fn tls_http_no_progress_budget_caps_retry_after_in_both_paths() {
        let dir = TempDir::new();
        let mut server =
            Server::start(|_, _| Reply::empty("429 Too Many Requests", "Retry-After: 110\r\n"))
                .await;
        server.client.no_progress_timeout = Duration::from_millis(400);
        let cancel = AtomicBool::new(false);
        let mut callback = |_, _| {};
        let mut source = server.source(&[Some(100)]);
        let url = format!("{}/ple", server.base);
        let result = tokio::time::timeout(Duration::from_secs(3), async {
            let range = inspect(&mut source).await.unwrap_err();
            let ple = download_external_ple_with_progress(
                &server.client,
                &url,
                &"0".repeat(64),
                100,
                &dir.path("ple.gguf"),
                &SPACE,
                None,
                &mut DownloadProgress::new(&cancel, &mut callback, 0, 0),
            )
            .await
            .unwrap_err();
            (range, ple)
        })
        .await
        .unwrap();
        for error in [result.0, result.1] {
            assert!(error.to_string().contains("no-progress timeout"), "{error}");
        }
        assert_eq!(server.requests().len(), 2);
        assert_not_installed(&dir.path("ple.gguf"));
    }

    #[tokio::test(start_paused = true)]
    async fn http_budget_counts_only_new_bytes_and_bounds_backoff() {
        assert_eq!(NO_PROGRESS_TIMEOUT, Duration::from_secs(150));
        let limit = Duration::from_secs(2);
        let mut budget = HttpBudget::new(Duration::from_secs(60), limit, 0);
        let start = Instant::now();
        tokio::time::sleep(Duration::from_secs(1)).await;
        budget.advance(10);
        tokio::time::sleep(Duration::from_secs(1)).await;
        budget.advance(10);
        assert!(budget.backoff(Duration::from_secs(100)).await.is_err());
        assert_eq!(start.elapsed(), Duration::from_secs(3));
    }

    #[test]
    fn routed_expert_tensor_detection_matches_offload_filter() {
        assert!(is_routed_expert_tensor("blk.0.ffn_gate_exps.weight"));
        assert!(is_routed_expert_tensor("blk.39.ffn_up_exps.weight"));
        assert!(is_routed_expert_tensor("blk.7.ffn_down_exps.weight"));
        assert!(is_routed_expert_tensor("blk.3.ffn_gate_up_exps.weight"));
        assert!(!is_routed_expert_tensor("blk.0.attn_q.weight"));
        assert!(!is_routed_expert_tensor("blk.0.ffn_gate_shexp.weight"));
        assert!(!is_routed_expert_tensor("blk.0.ffn_gate_inp.weight"));
        assert!(!is_routed_expert_tensor("token_embd.weight"));
    }

    #[test]
    fn per_layer_offload_excludes_only_routed_experts_in_range() {
        assert!(!is_routed_expert_tensor_in_range("blk.1.ffn_gate_exps.weight", 2..4));
        assert!(is_routed_expert_tensor_in_range("blk.2.ffn_gate_exps.weight", 2..4));
        assert!(is_routed_expert_tensor_in_range("blk.3.ffn_up_exps.weight", 2..4));
        assert!(!is_routed_expert_tensor_in_range("blk.4.ffn_gate_exps.weight", 2..4));
        assert!(!is_routed_expert_tensor_in_range("blk.2.ffn_gate_shexp.weight", 2..4));
        assert!(!is_routed_expert_tensor_in_range("blk.2.attn_q.weight", 2..4));
        assert!(!is_routed_expert_tensor_in_range("blk.x.ffn_gate_exps.weight", 2..4));

        let dir = TempDir::new();
        let tensors = vec![
            weight("blk.0.attn_norm.weight", 16, 1),
            weight("blk.0.ffn_gate_exps.weight", 100, 2),
            weight("blk.1.ffn_up_exps.weight", 200, 3),
            weight("blk.2.ffn_gate_exps.weight", 400, 4),
            weight("blk.3.ffn_down_exps.weight", 800, 5),
            weight("blk.3.ffn_gate_shexp.weight", 32, 6),
            // Fused MTP layer stays in GPU bytes when offload range is 2..4.
            weight("blk.4.ffn_gate_exps.weight", 1600, 7),
            weight("per_layer_token_embd.weight", 2048, 8),
        ];
        let kv = metadata("qwen4exp", 5, 32);
        let path = dir.write("stage.gguf", &gguf(3, 32, &kv, &tensors));

        let all_gpu = tensors[..7].iter().map(|t| t.bytes.len() as u64).sum::<u64>();
        assert_eq!(local_stage_gpu_bytes_with_offload(&path, None).unwrap(), all_gpu);

        let expected_partial = (tensors[0].bytes.len()
            + tensors[1].bytes.len()
            + tensors[2].bytes.len()
            + tensors[5].bytes.len()
            + tensors[6].bytes.len()) as u64;
        assert_eq!(
            local_stage_gpu_bytes_with_offload(&path, Some(2..4)).unwrap(),
            expected_partial
        );
    }

    #[test]
    fn retry_after_is_capped() {
        let mut headers = header::HeaderMap::new();
        headers.insert(
            header::RETRY_AFTER,
            header::HeaderValue::from_static("99999999"),
        );
        assert_eq!(retry_after(&headers), MAX_RETRY_AFTER);
    }

    #[tokio::test]
    async fn recomposed_alignment_upgrades_default_and_preserves_merkle_root() {
        use publicompute_proto::gguf_merkle::{
            ManifestEntry, MerkleManifest, TensorMerkleTree, DEFAULT_CHUNK_SIZE,
        };

        let dir = TempDir::new();
        // Omit general.alignment so parse_header relies on GGUF v3 DEFAULT_ALIGNMENT (32).
        let kvs = vec![
            entry("general.architecture", KV_STRING, text("kimi-k31")),
            entry("kimi-k31.block_count", KV_U32, 2u32.to_le_bytes()),
        ];
        let weights = model_weights(2);
        let src_bytes = gguf(3, DEFAULT_ALIGNMENT as usize, &kvs, &weights);
        let src_header = load(&src_bytes);
        assert_eq!(src_header.alignment, DEFAULT_ALIGNMENT);
        assert!(src_header.kvs.iter().all(|kv| kv.key != "general.alignment"));

        let src_path = dir.write("src-default-align.gguf", &src_bytes);
        let out_path = dir.path("recomposed-4096.gguf");
        let mut source = LocalFileSource::new(&[src_path]).unwrap();
        let model = inspect_model(&mut source).await.unwrap();
        let spec = stage(0, None);
        let expected_size = recomposed_size(&model, &spec).unwrap();
        let report = recompose(&mut source, &spec, &out_path, &SPACE, &Default::default())
            .await
            .unwrap();

        let out_bytes = fs::read(&out_path).unwrap();
        assert_eq!(out_bytes.len() as u64, expected_size);
        assert_eq!(report.output_bytes, expected_size);

        let out_header = load(&out_bytes);
        assert_eq!(out_header.alignment, RECOMPOSED_ALIGNMENT);
        assert_eq!(
            out_header
                .kvs
                .iter()
                .filter(|kv| kv.key == "general.alignment")
                .count(),
            1
        );
        assert_eq!(out_header.data_offset % RECOMPOSED_ALIGNMENT, 0);
        for tensor in &out_header.tensors {
            assert_eq!(tensor.offset % RECOMPOSED_ALIGNMENT, 0);
        }

        let names: Vec<_> = weights.iter().map(|w| w.name.as_str()).collect();
        assert_weights(&out_path, &report, &names, &weights);

        let build_manifest = |bytes: &[u8], header: &Header, header_sha: &str| {
            let entries = header
                .tensors
                .iter()
                .map(|t| {
                    let data = contents(bytes, header, t);
                    ManifestEntry {
                        name: t.name.clone(),
                        ggml_type: t.ggml_type,
                        shape: t.shape.clone(),
                        nbytes: t.nbytes,
                        tensor_root: TensorMerkleTree::build(&t.name, data, DEFAULT_CHUNK_SIZE)
                            .root(),
                    }
                })
                .collect();
            MerkleManifest {
                header_sha256: header_sha.to_owned(),
                entries,
            }
        };

        let src_manifest = build_manifest(&src_bytes, &src_header, &src_header.header_sha256);
        let out_manifest = build_manifest(&out_bytes, &out_header, &src_header.header_sha256);
        assert_eq!(src_manifest.merkle_root(), out_manifest.merkle_root());
    }

    #[tokio::test]
    async fn recomposed_alignment_upgrades_64_and_keeps_8192_without_duplicates() {
        let dir = TempDir::new();
        let weights = model_weights(2);
        for (src_align, expected_align) in [(64u32, RECOMPOSED_ALIGNMENT), (8192u32, 8192)] {
            let kvs = metadata("qwen35moe", 2, src_align);
            let src_path = dir.write(
                &format!("src-{src_align}.gguf"),
                &gguf(3, src_align as usize, &kvs, &weights),
            );
            let out_path = dir.path(&format!("out-{src_align}.gguf"));
            let mut source = LocalFileSource::new(&[src_path]).unwrap();
            let model = inspect_model(&mut source).await.unwrap();
            let expected_size = recomposed_size(&model, &stage(0, None)).unwrap();
            let report = recompose(
                &mut source,
                &stage(0, None),
                &out_path,
                &SPACE,
                &Default::default(),
            )
            .await
            .unwrap();
            let out_bytes = fs::read(&out_path).unwrap();
            assert_eq!(out_bytes.len() as u64, expected_size);
            assert_eq!(report.output_bytes, expected_size);
            let out_header = load(&out_bytes);
            assert_eq!(out_header.alignment, expected_align);
            assert_eq!(out_header.data_offset % expected_align, 0);
            assert_eq!(
                out_header
                    .kvs
                    .iter()
                    .filter(|kv| kv.key == "general.alignment")
                    .count(),
                1
            );
            let align_val = out_header.uint(&out_bytes, "general.alignment", KV_U32).unwrap();
            assert_eq!(align_val, Some(expected_align as u32));
            for tensor in &out_header.tensors {
                assert_eq!(tensor.offset % expected_align, 0);
            }
        }
    }

    #[tokio::test]
    async fn selects_output_res_score_only_in_tail_stage() {
        let dir = TempDir::new();
        let mut weights = model_weights(3);
        weights.push(weight("output_res_score.weight", 31, 77));
        let file = dir.write(
            "kimi.gguf",
            &gguf(3, 32, &metadata("kimi-k31", 3, 32), &weights),
        );
        let model = inspect_model(&mut LocalFileSource::new(&[file]).unwrap())
            .await
            .unwrap();
        for (start, end, expect_tail) in [(0, 1, false), (1, 2, false), (2, 3, true)] {
            let selected = select_stage_tensors(&model, &stage(start, Some(end))).unwrap();
            let has_res_score = selected
                .iter()
                .any(|tensor| tensor.name == "output_res_score.weight");
            assert_eq!(has_res_score, expect_tail, "stage {start}..{end}");
        }
    }

    fn fused_nemochonk_weights(with_optional: bool, extra_draft: Option<&str>) -> Vec<Weight> {
        let matrix = |name: &str, value| Weight {
            shape: vec![8, 4],
            ..weight(name, 32, value)
        };
        let mut weights = vec![
            matrix("token_embd.weight", 1),
            matrix("output.weight", 2),
            weight("output_norm.weight", 32, 3),
            weight("hc_head_read.weight", 32, 4),
        ];
        for layer in 0..3 {
            let name = format!("blk.{layer}.attn_norm.weight");
            weights.push(weight(&name, 64, 10 + layer));
        }
        for (name, value) in NEMOCHONK_MTP_WEIGHT_TENSORS.iter().zip(20u8..) {
            weights.push(weight(&format!("blk.3.{name}.weight"), 64, value));
        }
        for (name, value) in NEMOCHONK_MTP_BIAS_TENSORS.iter().zip(60u8..) {
            weights.push(weight(&format!("blk.3.{name}.bias"), 32, value));
        }
        if with_optional {
            weights.push(weight("blk.3.ffn_pre_exp_norm.weight", 32, 80));
        }
        if let Some(name) = extra_draft {
            weights.push(weight(name, 32, 90));
        }
        weights
    }

    fn fused_nemochonk_metadata() -> Vec<Entry> {
        let mut kvs = metadata("nemochonk", 4, 32);
        kvs.push(entry(
            "nemochonk.nextn_predict_layers",
            KV_U32,
            1u32.to_le_bytes(),
        ));
        kvs.push(entry(
            "nemochonk.embedding_length",
            KV_U32,
            8u32.to_le_bytes(),
        ));
        kvs
    }

    #[tokio::test]
    async fn slices_and_verifies_nemochonk_fused_mtp_tail() {
        let dir = TempDir::new();
        let file_bytes = gguf(
            3,
            32,
            &fused_nemochonk_metadata(),
            &fused_nemochonk_weights(true, None),
        );
        let mut source = MemorySource::new(vec![file_bytes.clone()]);
        let model = inspect_model(&mut source).await.unwrap();

        // hc_head_read.weight is tail-only; blk.3.* is tail-only when include_mtp is true.
        for (start, end, include_mtp, expect_tail) in [
            (0, 1, false, false),
            (1, 2, false, false),
            (2, 3, false, true),
            (2, 3, true, true),
        ] {
            let spec = StageSliceSpec {
                include_mtp,
                ..stage(start, Some(end))
            };
            let selected = select_stage_tensors(&model, &spec).unwrap();
            let has_hc_head_read = selected
                .iter()
                .any(|tensor| tensor.name == "hc_head_read.weight");
            let has_draft = selected
                .iter()
                .any(|tensor| tensor.name.starts_with("blk.3."));
            assert_eq!(
                has_hc_head_read, expect_tail,
                "hc_head_read stage {start}..{end} mtp={include_mtp}"
            );
            assert_eq!(
                has_draft, include_mtp,
                "draft stage {start}..{end} mtp={include_mtp}"
            );
        }

        // Recompose tail with optional ffn_pre_exp_norm.weight present: alignment is 4096 B and passes.
        let tail_spec = StageSliceSpec {
            include_mtp: true,
            ..stage(2, None)
        };
        let dest_with_opt = dir.path("nemochonk_tail_opt.gguf");
        let mut source = MemorySource::new(vec![file_bytes]);
        recompose(
            &mut source,
            &tail_spec,
            &dest_with_opt,
            &SPACE,
            &Default::default(),
        )
        .await
        .unwrap();
        let (out_header, out_bytes) = local_header(&dest_with_opt).unwrap();
        assert_eq!(
            out_header.uint(&out_bytes, "general.alignment", KV_U32).unwrap(),
            Some(RECOMPOSED_ALIGNMENT as u32)
        );
        assert_eq!(RECOMPOSED_ALIGNMENT, 4096);
        assert_eq!(out_header.data_offset % RECOMPOSED_ALIGNMENT, 0);
        for tensor in &out_header.tensors {
            assert_eq!(tensor.offset % RECOMPOSED_ALIGNMENT, 0, "{}", tensor.name);
        }
        verify_fused_mtp_tail_file(&dest_with_opt).unwrap();

        // Without optional ffn_pre_exp_norm.weight: also passes.
        let dest_no_opt = dir.path("nemochonk_tail_no_opt.gguf");
        let mut source_no_opt = MemorySource::new(vec![gguf(
            3,
            32,
            &fused_nemochonk_metadata(),
            &fused_nemochonk_weights(false, None),
        )]);
        recompose(
            &mut source_no_opt,
            &tail_spec,
            &dest_no_opt,
            &SPACE,
            &Default::default(),
        )
        .await
        .unwrap();
        verify_fused_mtp_tail_file(&dest_no_opt).unwrap();

        // Missing required draft/tail tensors fail verification.
        for (dropped, expected) in [
            ("blk.3.nextn.shared_head_norm.weight", "nextn.shared_head_norm"),
            ("blk.3.indexer.q_norm.bias", "indexer.q_norm.bias"),
            ("blk.3.exp_probs_b.bias", "exp_probs_b.bias"),
            ("hc_head_read.weight", "hc_head_read.weight"),
            ("output_norm.weight", "output_norm.weight"),
        ] {
            let dest = dir.path("nemochonk_missing.gguf");
            let spec = StageSliceSpec {
                drop_tensors: vec![dropped.into()],
                ..tail_spec.clone()
            };
            let mut source = MemorySource::new(vec![gguf(
                3,
                32,
                &fused_nemochonk_metadata(),
                &fused_nemochonk_weights(false, None),
            )]);
            recompose(&mut source, &spec, &dest, &SPACE, &Default::default())
                .await
                .unwrap();
            let error = verify_fused_mtp_tail_file(&dest).unwrap_err().to_string();
            assert!(error.contains(expected), "{dropped}: {error}");
        }

        // Unexpected tensor on layer n_layer fails verification.
        let dest_extra = dir.path("nemochonk_extra.gguf");
        let mut source_extra = MemorySource::new(vec![gguf(
            3,
            32,
            &fused_nemochonk_metadata(),
            &fused_nemochonk_weights(false, Some("blk.3.bogus.weight")),
        )]);
        recompose(
            &mut source_extra,
            &tail_spec,
            &dest_extra,
            &SPACE,
            &Default::default(),
        )
        .await
        .unwrap();
        let error = verify_fused_mtp_tail_file(&dest_extra)
            .unwrap_err()
            .to_string();
        assert!(error.contains("unexpected draft tensor"), "{error}");
    }

    #[tokio::test]
    async fn accepts_64_splits_and_rejects_65() {
        let dir = TempDir::new();
        let total_splits = 64usize;
        let mut paths = Vec::with_capacity(total_splits);
        for i in 0..total_splits {
            let mut kvs = split_metadata(i as u16, total_splits as u16, total_splits as i32);
            if i == 0 {
                kvs.extend(metadata("kimi-k31", total_splits as u32, 32));
            }
            let w = [weight(&format!("blk.{i}.attn_norm.weight"), 16, i as u8)];
            let name = format!("kimi-{:05}-of-{total_splits:05}.gguf", i + 1);
            paths.push(dir.write(&name, &gguf(3, 32, &kvs, &w)));
        }
        let info = inspect(&mut LocalFileSource::new(&paths).unwrap())
            .await
            .unwrap();
        assert_eq!(info.n_tensors, total_splits);

        let extra_path = dir.write(
            "kimi-00065-of-00065.gguf",
            &gguf(
                3,
                32,
                &split_metadata(64, 65, 65),
                &[weight("blk.64.attn_norm.weight", 16, 64)],
            ),
        );
        let err = LocalFileSource::new(&[paths.as_slice(), &[extra_path]].concat())
            .err()
            .expect("65 split files must be rejected");
        assert!(err.to_string().contains("invalid number of local source files"), "{err}");

        let bad_header = gguf(
            3,
            32,
            &split_metadata(0, 65, 65),
            &[weight("blk.0.attn_norm.weight", 16, 0)],
        );
        let bad_path = dir.write("kimi-bad-65.gguf", &bad_header);
        let err = inspect(&mut LocalFileSource::new(&[bad_path]).unwrap())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("split.count"), "{err}");
    }

    struct CancellingSource {
        inner: MemorySource,
        cancel: Arc<AtomicBool>,
        cancel_after_requests: u64,
    }

    impl RangeSource for CancellingSource {
        fn file_count(&self) -> usize {
            self.inner.file_count()
        }

        fn file_size(&self, file_idx: usize) -> Option<u64> {
            self.inner.file_size(file_idx)
        }

        fn stats(&self) -> TransferStats {
            self.inner.stats()
        }

        async fn read_range(
            &mut self,
            file_idx: usize,
            range: Range<u64>,
            consume: impl FnMut(&[u8]) -> Result<()> + Send,
        ) -> Result<()> {
            self.inner.read_range(file_idx, range, consume).await?;
            if self.inner.stats().requests >= self.cancel_after_requests {
                self.cancel.store(true, Ordering::Relaxed);
            }
            Ok(())
        }
    }

    /// Six 512 KiB tensors with position-dependent bytes: a misplaced or reordered
    /// chunk changes the output and the digests.
    fn parallel_model() -> Vec<u8> {
        let mut weights = vec![weight("token_embd.weight", 32, 0x11)];
        for layer in 0..6usize {
            let mut tensor = weight(&format!("blk.{layer}.weight"), 512 * 1024, 0);
            for (i, byte) in tensor.bytes.iter_mut().enumerate() {
                *byte = (i * 31 + i / 251 + layer * 7) as u8;
            }
            weights.push(tensor);
        }
        gguf(3, 32, &metadata("qwen35moe", 6, 32), &weights)
    }

    /// Each tensor becomes two 256 KiB ranges, so a download has 13 ranges.
    async fn recompose_parallel(
        server: &Server,
        size: u64,
        dest: &Path,
        workers: usize,
        cancel: &AtomicBool,
    ) -> Result<(RecomposeReport, Vec<(u64, u64)>)> {
        let mut source = server.source(&[Some(size)]);
        let model = inspect_model(&mut source).await?;
        let options = RecomposeOptions {
            max_range_bytes: 256 * 1024,
            ..Default::default()
        };
        let reports = Arc::new(Mutex::new(Vec::new()));
        let sink = reports.clone();
        let mut on_progress = move |done, total| sink.lock().unwrap().push((done, total));
        let mut progress = DownloadProgress::new(cancel, &mut on_progress, 0, 0);
        let report = recompose_model(
            &mut source,
            &model,
            &stage(0, None),
            dest,
            &SPACE,
            &options,
            None,
            &mut progress,
            workers,
        )
        .await?;
        let reports = reports.lock().unwrap().clone();
        Ok((report, reports))
    }

    #[test]
    fn download_concurrency_is_clamped() {
        for (value, expected) in [
            (None, DEFAULT_HTTP_RANGE_CONCURRENCY),
            (Some("1"), 1),
            (Some(" 6 "), 6),
            (Some("0"), 1),
            (Some("99"), MAX_HTTP_RANGE_CONCURRENCY),
            (Some("many"), DEFAULT_HTTP_RANGE_CONCURRENCY),
        ] {
            assert_eq!(parse_concurrency(value), expected, "{value:?}");
        }
    }

    #[tokio::test]
    async fn tls_parallel_ranges_overlap_and_match_sequential_output() {
        let dir = TempDir::new();
        let file = parallel_model();
        let size = file.len() as u64;
        let mut runs = Vec::new();
        for workers in [1, 4] {
            let body = file.clone();
            let server = Server::start_streaming(
                move |_, request| Reply::range(request, &body),
                Duration::from_millis(20),
            )
            .await;
            let dest = dir.path(&format!("out-{workers}.gguf"));
            let cancel = AtomicBool::new(false);
            let (report, progress) = recompose_parallel(&server, size, &dest, workers, &cancel)
                .await
                .unwrap();
            assert_eq!(server.requests().len(), 1 + 13);
            assert!(!partial_path(&dest).exists() && !resume_path(&dest).exists());
            runs.push((
                server.max_in_flight.load(Ordering::SeqCst),
                report,
                fs::read(&dest).unwrap(),
                progress,
            ));
        }
        let [(seq_peak, seq, seq_bytes, seq_progress), (par_peak, par, par_bytes, par_progress)] =
            <[_; 2]>::try_from(runs).ok().unwrap();
        assert_eq!(seq_peak, 1);
        assert!((2..=4).contains(&par_peak), "peak in flight {par_peak}");
        // Identical bytes mean identical per-tensor Merkle roots.
        assert_eq!(par_bytes, seq_bytes);
        assert_eq!(par.output_sha256, seq.output_sha256);
        assert_eq!(par.tensor_sha256, seq.tensor_sha256);
        assert_eq!(par.tensor_sha256.len(), 7);
        assert_eq!(par.bytes_downloaded, seq.bytes_downloaded);
        assert_eq!(par.range_requests, seq.range_requests);
        assert_eq!(par_bytes.len() as u64, par.output_bytes);
        for progress in [seq_progress, par_progress] {
            assert!(progress.windows(2).all(|pair| pair[0].0 < pair[1].0));
            assert_eq!(progress.last(), Some(&(par.output_bytes, par.output_bytes)));
        }
    }

    #[tokio::test]
    async fn tls_cancel_during_parallel_download_keeps_finished_tensors() {
        let dir = TempDir::new();
        let file = parallel_model();
        let size = file.len() as u64;
        let (fresh_body, resumed_body) = (file.clone(), file.clone());
        let fresh_server =
            Server::start(move |_, request| Reply::range(request, &fresh_body)).await;
        let fresh_dest = dir.path("fresh.gguf");
        let (fresh, _) =
            recompose_parallel(&fresh_server, size, &fresh_dest, 1, &AtomicBool::new(false))
                .await
                .unwrap();

        // After the first seven ranges, every stream hangs in the middle of a body.
        let server = Server::start(move |index, request| {
            let mut reply = Reply::range(request, &file);
            if index >= 8 {
                reply.body.truncate(reply.body.len() / 2);
                reply.stall = true;
            }
            reply
        })
        .await;
        let dest = dir.path("cancelled.gguf");
        let cancel = AtomicBool::new(false);
        let canceller = async {
            while server.requests().len() < 12 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            // Let the finished ranges reach the frontier before cancelling.
            tokio::time::sleep(Duration::from_millis(200)).await;
            cancel.store(true, Ordering::Relaxed);
        };
        let (result, ()) = tokio::time::timeout(
            Duration::from_secs(2),
            async { tokio::join!(recompose_parallel(&server, size, &dest, 4, &cancel), canceller) },
        )
        .await
        .expect("cancel must stop every stream promptly");
        assert!(matches!(result, Err(RecomposeError::Cancelled)), "{result:?}");
        assert!(!dest.exists());
        assert!(partial_path(&dest).is_file());
        let saved: PartialResume =
            serde_json::from_slice(&fs::read(resume_path(&dest)).unwrap()).unwrap();
        assert!(!saved.tensor_sha256.is_empty());
        assert!(saved.tensor_sha256.len() < 7);

        let resumed_server =
            Server::start(move |_, request| Reply::range(request, &resumed_body)).await;
        let (resumed, _) =
            recompose_parallel(&resumed_server, size, &dest, 4, &AtomicBool::new(false))
                .await
                .unwrap();
        assert!(resumed.bytes_downloaded < fresh.bytes_downloaded);
        assert_eq!(resumed.output_sha256, fresh.output_sha256);
        assert_eq!(resumed.tensor_sha256, fresh.tensor_sha256);
        assert_eq!(fs::read(&dest).unwrap(), fs::read(&fresh_dest).unwrap());
        assert!(!partial_path(&dest).exists() && !resume_path(&dest).exists());
    }

    #[tokio::test]
    async fn tls_remote_change_aborts_parallel_streams_without_hanging() {
        let dir = TempDir::new();
        for drift in [false, true] {
            let file = parallel_model();
            let size = file.len() as u64;
            // Three streams hang mid-body while the fourth request discovers the change.
            let server = Server::start(move |index, request| {
                if index == 4 && !drift {
                    return Reply::empty("412 Precondition Failed", "Content-Length: 0\r\n");
                }
                let mut reply = Reply::range(request, &file);
                if index == 4 {
                    reply.headers = reply.headers.replace("file-v1", "file-v2");
                } else if index > 0 {
                    reply.body.truncate(reply.body.len() / 2);
                    reply.stall = true;
                }
                reply
            })
            .await;
            let dest = dir.path("drift.gguf");
            let cancel = AtomicBool::new(false);
            // The stall timeout is 3 s: finishing sooner proves the siblings were dropped.
            let result = tokio::time::timeout(
                Duration::from_secs(2),
                recompose_parallel(&server, size, &dest, 4, &cancel),
            )
            .await
            .expect("remote change must abort sibling streams");
            assert!(
                matches!(result, Err(RecomposeError::RemoteChanged)),
                "{result:?}"
            );
            assert_not_installed(&dest);
            assert!(!resume_path(&dest).exists());
        }
    }

    #[tokio::test]
    async fn resumes_after_cancel_and_matches_fresh_download() {
        let dir = TempDir::new();
        let (file, _) = coalescing_model(3 << 20, 64);
        let spec = stage(0, Some(1));
        let fresh_dest = dir.path("fresh.gguf");
        let mut fresh_source = MemorySource::new(vec![file.clone()]);
        let fresh_report = recompose(
            &mut fresh_source,
            &spec,
            &fresh_dest,
            &SPACE,
            &Default::default(),
        )
        .await
        .unwrap();

        let dest = dir.path("resumed.gguf");
        let cancel = Arc::new(AtomicBool::new(false));
        let mut first_source = CancellingSource {
            inner: MemorySource::new(vec![file.clone()]),
            cancel: cancel.clone(),
            cancel_after_requests: 1,
        };
        let model = inspect_model(&mut first_source.inner).await.unwrap();
        let mut on_progress = |_, _| {};
        let mut progress = DownloadProgress::new(&cancel, &mut on_progress, 0, 0);
        let err = recompose_model_with_progress(
            &mut first_source,
            &model,
            &spec,
            &dest,
            &SPACE,
            &Default::default(),
            None,
            &mut progress,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, RecomposeError::Cancelled), "got {err}");
        assert!(partial_path(&dest).is_file());
        assert!(resume_path(&dest).is_file());
        assert!(!dest.exists());

        // Safe local names must reject .agent.part.resume too.
        assert!(!safe_local_name("model.gguf.agent.part.resume"));

        // Resume with just enough space for the remaining bytes + reserve (less than full file).
        let selected = select_stage_tensors(&model, &spec).unwrap();
        let header = build_recomposed_header(&model, &selected).unwrap();
        let tight_space = FreeSpace(header.exact_size - 1 + DISK_RESERVE_BYTES);
        let resume_cancel = AtomicBool::new(false);
        let mut on_resume_progress = |_, _| {};
        let mut resume_progress =
            DownloadProgress::new(&resume_cancel, &mut on_resume_progress, 0, 0);
        let mut second_source = MemorySource::new(vec![file]);
        let resumed_report = recompose_model_with_progress(
            &mut second_source,
            &model,
            &spec,
            &dest,
            &tight_space,
            &Default::default(),
            None,
            &mut resume_progress,
        )
        .await
        .unwrap();

        assert!(
            resumed_report.bytes_downloaded < fresh_report.bytes_downloaded,
            "expected resume to skip tensor 1: resumed={} fresh={}",
            resumed_report.bytes_downloaded,
            fresh_report.bytes_downloaded
        );
        assert_eq!(resumed_report.bytes_downloaded, 64);
        assert_eq!(resumed_report.output_sha256, fresh_report.output_sha256);
        assert_eq!(fs::read(&dest).unwrap(), fs::read(&fresh_dest).unwrap());
        assert!(!partial_path(&dest).exists());
        assert!(!resume_path(&dest).exists());
    }

    #[tokio::test]
    async fn resume_detects_tampered_partial_and_redownloads_cleanly() {
        let dir = TempDir::new();
        let (file, _) = coalescing_model(3 << 20, 64);
        let spec = stage(0, Some(1));
        let fresh_dest = dir.path("fresh.gguf");
        let mut fresh_source = MemorySource::new(vec![file.clone()]);
        let fresh_report = recompose(
            &mut fresh_source,
            &spec,
            &fresh_dest,
            &SPACE,
            &Default::default(),
        )
        .await
        .unwrap();

        let dest = dir.path("tampered.gguf");
        let cancel = Arc::new(AtomicBool::new(false));
        let mut first_source = CancellingSource {
            inner: MemorySource::new(vec![file.clone()]),
            cancel: cancel.clone(),
            cancel_after_requests: 1,
        };
        let model = inspect_model(&mut first_source.inner).await.unwrap();
        let selected = select_stage_tensors(&model, &spec).unwrap();
        let header = build_recomposed_header(&model, &selected).unwrap();
        let mut on_progress = |_, _| {};
        let mut progress = DownloadProgress::new(&cancel, &mut on_progress, 0, 0);
        let err = recompose_model_with_progress(
            &mut first_source,
            &model,
            &spec,
            &dest,
            &SPACE,
            &Default::default(),
            None,
            &mut progress,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, RecomposeError::Cancelled), "got {err}");

        // Flip 1 byte in tensor 1 inside the saved partial file.
        let part = partial_path(&dest);
        let mut bytes = fs::read(&part).unwrap();
        bytes[header.data_offset as usize] ^= 0xff;
        fs::write(&part, &bytes).unwrap();

        let resume_cancel = AtomicBool::new(false);
        let mut on_resume_progress = |_, _| {};
        let mut resume_progress =
            DownloadProgress::new(&resume_cancel, &mut on_resume_progress, 0, 0);
        let mut second_source = MemorySource::new(vec![file]);
        let resumed_report = recompose_model_with_progress(
            &mut second_source,
            &model,
            &spec,
            &dest,
            &SPACE,
            &Default::default(),
            None,
            &mut resume_progress,
        )
        .await
        .unwrap();

        assert_eq!(resumed_report.output_sha256, fresh_report.output_sha256);
        assert_eq!(fs::read(&dest).unwrap(), fs::read(&fresh_dest).unwrap());
        assert_eq!(resumed_report.bytes_downloaded, 96);
        assert!(!partial_path(&dest).exists());
        assert!(!resume_path(&dest).exists());
    }

    #[tokio::test]
    async fn enospc_error_maps_to_insufficient_space_and_cleans_partial_and_resume() {
        let dir = TempDir::new();
        let dest = dir.path("mapped.gguf");
        let space = FreeSpace(42);

        assert!(is_enospc(&io::Error::from(io::ErrorKind::StorageFull)));
        #[cfg(unix)]
        assert!(is_enospc(&io::Error::from_raw_os_error(
            rustix::io::Errno::NOSPC.raw_os_error()
        )));
        assert!(!is_enospc(&io::Error::from(io::ErrorKind::PermissionDenied)));

        let mapped = map_enospc(
            RecomposeError::Io(io::Error::from(io::ErrorKind::StorageFull)),
            1000,
            &space,
            &dest,
        );
        assert!(matches!(
            mapped,
            RecomposeError::InsufficientSpace {
                required: 1000,
                available: 42
            }
        ));
        #[cfg(unix)]
        {
            let mapped_raw = map_enospc(
                RecomposeError::Io(io::Error::from_raw_os_error(
                    rustix::io::Errno::NOSPC.raw_os_error(),
                )),
                2000,
                &space,
                &dest,
            );
            assert!(matches!(
                mapped_raw,
                RecomposeError::InsufficientSpace {
                    required: 2000,
                    available: 42
                }
            ));
        }
        assert!(matches!(
            map_enospc(
                RecomposeError::Io(io::Error::from(io::ErrorKind::PermissionDenied)),
                1000,
                &space,
                &dest,
            ),
            RecomposeError::Io(err) if err.kind() == io::ErrorKind::PermissionDenied
        ));
        assert!(matches!(
            map_enospc(RecomposeError::Cancelled, 1000, &space, &dest),
            RecomposeError::Cancelled
        ));

        // Create a resumed partial with tensor 0 verified and checkpointed.
        let (file, _) = coalescing_model(3 << 20, 64);
        let spec = stage(0, Some(1));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut first_source = CancellingSource {
            inner: MemorySource::new(vec![file.clone()]),
            cancel: cancel.clone(),
            cancel_after_requests: 1,
        };
        let model = inspect_model(&mut first_source.inner).await.unwrap();
        let selected = select_stage_tensors(&model, &spec).unwrap();
        let header = build_recomposed_header(&model, &selected).unwrap();
        let mut on_progress = |_, _| {};
        let mut progress = DownloadProgress::new(&cancel, &mut on_progress, 0, 0);
        let err = recompose_model_with_progress(
            &mut first_source,
            &model,
            &spec,
            &dest,
            &SPACE,
            &Default::default(),
            None,
            &mut progress,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, RecomposeError::Cancelled), "got {err}");
        assert!(partial_path(&dest).is_file());
        assert!(resume_path(&dest).is_file());

        // Resume with 1 byte less than needed: InsufficientSpace must immediately delete both files.
        let verified_bytes = pad(header.data_offset + selected[0].nbytes, header.alignment)
            .unwrap()
            .min(fs::metadata(partial_path(&dest)).unwrap().len());
        let extra_needed = header.exact_size.saturating_sub(verified_bytes);
        let required = extra_needed + DISK_RESERVE_BYTES;
        let tight_space = FreeSpace(required - 1);
        let resume_cancel = AtomicBool::new(false);
        let mut on_resume_progress = |_, _| {};
        let mut resume_progress =
            DownloadProgress::new(&resume_cancel, &mut on_resume_progress, 0, 0);
        let mut second_source = MemorySource::new(vec![file]);
        let err = recompose_model_with_progress(
            &mut second_source,
            &model,
            &spec,
            &dest,
            &tight_space,
            &Default::default(),
            None,
            &mut resume_progress,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(
                err,
                RecomposeError::InsufficientSpace {
                    required: r,
                    available: a
                } if r == required && a == required - 1
            ),
            "got {err}"
        );
        assert!(!partial_path(&dest).exists());
        assert!(!resume_path(&dest).exists());
        assert!(!dest.exists());
    }

    #[tokio::test]
    async fn enospc_during_write_removes_partial_and_resume_and_maps_error() {
        struct StorageFullSource {
            inner: MemorySource,
        }
        impl RangeSource for StorageFullSource {
            fn file_count(&self) -> usize {
                self.inner.file_count()
            }
            fn file_size(&self, file_idx: usize) -> Option<u64> {
                self.inner.file_size(file_idx)
            }
            fn stats(&self) -> TransferStats {
                self.inner.stats()
            }
            async fn read_range(
                &mut self,
                _file_idx: usize,
                _range: Range<u64>,
                _consume: impl FnMut(&[u8]) -> Result<()> + Send,
            ) -> Result<()> {
                Err(RecomposeError::Io(io::Error::from(
                    io::ErrorKind::StorageFull,
                )))
            }
        }

        let dir = TempDir::new();
        let (file, _) = coalescing_model(3 << 20, 64);
        let spec = stage(0, Some(1));
        let dest = dir.path("enospc_write.gguf");
        let cancel = Arc::new(AtomicBool::new(false));
        let mut first_source = CancellingSource {
            inner: MemorySource::new(vec![file.clone()]),
            cancel: cancel.clone(),
            cancel_after_requests: 1,
        };
        let model = inspect_model(&mut first_source.inner).await.unwrap();
        let selected = select_stage_tensors(&model, &spec).unwrap();
        let header = build_recomposed_header(&model, &selected).unwrap();
        let mut on_progress = |_, _| {};
        let mut progress = DownloadProgress::new(&cancel, &mut on_progress, 0, 0);
        let err = recompose_model_with_progress(
            &mut first_source,
            &model,
            &spec,
            &dest,
            &SPACE,
            &Default::default(),
            None,
            &mut progress,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, RecomposeError::Cancelled), "got {err}");
        assert!(partial_path(&dest).is_file());
        assert!(resume_path(&dest).is_file());

        let avail = header.exact_size + DISK_RESERVE_BYTES + 123;
        let expected_required = header.exact_size + DISK_RESERVE_BYTES;
        let resume_cancel = AtomicBool::new(false);
        let mut on_resume_progress = |_, _| {};
        let mut resume_progress =
            DownloadProgress::new(&resume_cancel, &mut on_resume_progress, 0, 0);
        let mut failing_source = StorageFullSource {
            inner: MemorySource::new(vec![file]),
        };
        let err = recompose_model_with_progress(
            &mut failing_source,
            &model,
            &spec,
            &dest,
            &FreeSpace(avail),
            &Default::default(),
            None,
            &mut resume_progress,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(
                err,
                RecomposeError::InsufficientSpace {
                    required,
                    available
                } if required == expected_required && available == avail
            ),
            "got {err}"
        );
        assert!(!partial_path(&dest).exists());
        assert!(!resume_path(&dest).exists());
        assert!(!dest.exists());
    }

    #[tokio::test]
    async fn corrupt_partial_tail_is_truncated_before_space_check() {
        struct DiskAwareSpace {
            part_path: PathBuf,
            free_bytes: u64,
            observed_part_len: Arc<Mutex<Option<u64>>>,
        }
        impl SpaceChecker for DiskAwareSpace {
            fn available_bytes(&self, _parent: &Path) -> io::Result<u64> {
                let len = fs::metadata(&self.part_path).ok().map(|m| m.len());
                *self.observed_part_len.lock().unwrap() = len;
                Ok(self.free_bytes)
            }
        }

        let dir = TempDir::new();
        let (file, _) = coalescing_model(3 << 20, 64 * 1024);
        let spec = stage(0, Some(1));
        let fresh_dest = dir.path("fresh.gguf");
        let mut fresh_source = MemorySource::new(vec![file.clone()]);
        let fresh_report = recompose(
            &mut fresh_source,
            &spec,
            &fresh_dest,
            &SPACE,
            &Default::default(),
        )
        .await
        .unwrap();

        let dest = dir.path("corrupt_tail.gguf");
        let cancel = Arc::new(AtomicBool::new(false));
        let mut first_source = CancellingSource {
            inner: MemorySource::new(vec![file.clone()]),
            cancel: cancel.clone(),
            cancel_after_requests: 1,
        };
        let model = inspect_model(&mut first_source.inner).await.unwrap();
        let selected = select_stage_tensors(&model, &spec).unwrap();
        let header = build_recomposed_header(&model, &selected).unwrap();
        let mut on_progress = |_, _| {};
        let mut progress = DownloadProgress::new(&cancel, &mut on_progress, 0, 0);
        let err = recompose_model_with_progress(
            &mut first_source,
            &model,
            &spec,
            &dest,
            &SPACE,
            &Default::default(),
            None,
            &mut progress,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, RecomposeError::Cancelled), "got {err}");

        // Keep tensor 0 valid, append a corrupt tail up to header.exact_size, and record a bogus
        // SHA-256 for tensor 1 so verify_resumable fails on tensor 1 with non-empty `copied`.
        let part = partial_path(&dest);
        let mut partial_bytes = fs::read(&part).unwrap();
        let expected_verified =
            pad(header.data_offset + selected[0].nbytes, header.alignment).unwrap();
        assert!(expected_verified < header.exact_size);
        partial_bytes.resize(header.exact_size as usize, 0xaa);
        fs::write(&part, &partial_bytes).unwrap();
        assert_eq!(fs::metadata(&part).unwrap().len(), header.exact_size);

        let resume_file = resume_path(&dest);
        let mut saved: PartialResume = serde_json::from_slice(&fs::read(&resume_file).unwrap()).unwrap();
        saved
            .tensor_sha256
            .insert(selected[1].name.clone(), "0".repeat(64));
        fs::write(&resume_file, serde_json::to_vec(&saved).unwrap()).unwrap();

        let observed = Arc::new(Mutex::new(None));
        let extra_needed = header.exact_size - expected_verified;
        let tight_space = DiskAwareSpace {
            part_path: part.clone(),
            free_bytes: extra_needed + DISK_RESERVE_BYTES,
            observed_part_len: observed.clone(),
        };
        let resume_cancel = AtomicBool::new(false);
        let mut on_resume_progress = |_, _| {};
        let mut resume_progress =
            DownloadProgress::new(&resume_cancel, &mut on_resume_progress, 0, 0);
        let mut second_source = MemorySource::new(vec![file]);
        let resumed_report = recompose_model_with_progress(
            &mut second_source,
            &model,
            &spec,
            &dest,
            &tight_space,
            &Default::default(),
            None,
            &mut resume_progress,
        )
        .await
        .unwrap();

        assert_eq!(*observed.lock().unwrap(), Some(expected_verified));
        assert_eq!(resumed_report.output_sha256, fresh_report.output_sha256);
        assert_eq!(fs::read(&dest).unwrap(), fs::read(&fresh_dest).unwrap());
        assert!(!partial_path(&dest).exists());
        assert!(!resume_path(&dest).exists());
    }
}
