//! Verified peer-to-peer GGUF chunk seeding over the existing iroh/QUIC endpoint
//! (`ALPN = "publicompute/gguf-seed/1"`).
//!
//! Isolation guarantees:
//! - Separate concurrency semaphores and coordinator-issued allowlist `(peer_iroh_id, model_fp, expiry)`
//!   so seeding can never interfere with `publicompute/catena/0` stage traffic.
//! - Zero bulk traffic on the coordinator relay: direct paths only (`is_direct_connection`).
//! - Yield on active inference: pauses/rejects uploads with `SeedStatus::Busy` while `inference_active` is set.
//! - Every chunk received from a peer is verified in RAM against its `pc-gguf-merkle-v1` proof
//!   before `write_all_at` touches the partial file on disk.

#![allow(dead_code)] // Wire-level primitives ready for coordinator peer-seed scheduling integration.

use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use anyhow::{bail, Context, Result};
use iroh::{
    endpoint::{Connection, RecvStream, SendStream},
    protocol::{AcceptError, ProtocolHandler},
    Endpoint, EndpointAddr, EndpointId, RelayUrl, TransportAddr,
};
use publicompute_proto::gguf_merkle::{verify_chunk_proof, ChunkProof, TensorMerkleTree, DEFAULT_CHUNK_SIZE};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tracing::debug;

pub const ALPN: &[u8] = b"publicompute/gguf-seed/1";

const MAX_REQ_BYTES: usize = 4 * 1024;
const MAX_PROOF_DEPTH: usize = 64;

/// Wire status byte sent at the start of every `gguf-seed/1` chunk response.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedStatus {
    Ok = 0,
    Busy = 1,
    Denied = 2,
    NotFound = 3,
    RelayRejected = 4,
}

impl SeedStatus {
    pub fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::Ok),
            1 => Some(Self::Busy),
            2 => Some(Self::Denied),
            3 => Some(Self::NotFound),
            4 => Some(Self::RelayRejected),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChunkRequest {
    pub model_fp: String,
    pub tensor_name: String,
    pub chunk_index: u64,
}

/// Concurrency, path, and upload bandwidth limits dedicated to `gguf-seed/1`.
#[derive(Clone, Copy, Debug)]
pub struct SeedLimits {
    pub max_connections: usize,
    pub max_streams: usize,
    pub max_upload_bps: u64,
    pub require_direct: bool,
    pub chunk_size: usize,
}

impl Default for SeedLimits {
    fn default() -> Self {
        Self {
            max_connections: 8,
            max_streams: 16,
            // Conservative default cap (50 MB/s); updated from measured uplink (50-70%).
            max_upload_bps: 50 * 1024 * 1024,
            require_direct: true,
            chunk_size: DEFAULT_CHUNK_SIZE,
        }
    }
}

/// Simple token bucket enforcing the global upload bandwidth cap for peer seeding.
#[derive(Debug)]
pub struct UploadBucket {
    rate_bps: u64,
    capacity: f64,
    tokens: f64,
    last: Instant,
}

impl UploadBucket {
    pub fn new(rate_bps: u64, now: Instant) -> Self {
        let cap = (rate_bps.max(1) as f64).clamp(65536.0, 8.0 * 1024.0 * 1024.0);
        Self { rate_bps: rate_bps.max(1), capacity: cap, tokens: cap, last: now }
    }

    /// Consume `bytes`, returning how long the caller should wait before sending if the bucket is dry.
    pub fn take(&mut self, bytes: usize, now: Instant) -> Duration {
        let elapsed = now.saturating_duration_since(self.last).as_secs_f64();
        self.last = now;
        self.tokens = (self.tokens + elapsed * self.rate_bps as f64).min(self.capacity);
        let need = bytes as f64;
        if self.tokens >= need {
            self.tokens -= need;
            Duration::ZERO
        } else {
            let deficit = need - self.tokens;
            self.tokens = 0.0;
            Duration::from_secs_f64(deficit / self.rate_bps as f64)
        }
    }
}

/// Raw chunk bytes paired with their Merkle proof.
pub type ChunkPayload = (Vec<u8>, ChunkProof);

/// Registered seedable tensor range inside a verified local stage file.
#[derive(Clone, Debug)]
pub struct SeedTensorEntry {
    pub file_path: PathBuf,
    pub file_offset: u64,
    pub nbytes: u64,
    pub chunk_size: usize,
    pub tree: TensorMerkleTree,
}

#[derive(Debug)]
struct SeedInner {
    limits: SeedLimits,
    conn_sem: Arc<Semaphore>,
    stream_sem: Arc<Semaphore>,
    /// Set by the agent while inference requests are active.
    inference_active: Arc<AtomicBool>,
    /// Coordinator-issued allowlist `(peer_iroh_id, model_fp) -> expiry`.
    allowlist: Mutex<HashMap<(EndpointId, String), Instant>>,
    /// Verified cached tensors indexed by `(model_fp, tensor_name)`.
    catalog: Mutex<HashMap<(String, String), SeedTensorEntry>>,
    bucket: Mutex<UploadBucket>,
}

/// iroh `ProtocolHandler` for `publicompute/gguf-seed/1`.
#[derive(Clone, Debug)]
pub struct GgufSeedHandler {
    inner: Arc<SeedInner>,
}

impl Default for GgufSeedHandler {
    fn default() -> Self {
        Self::new(SeedLimits::default(), Arc::new(AtomicBool::new(false)))
    }
}

impl GgufSeedHandler {
    pub fn new(limits: SeedLimits, inference_active: Arc<AtomicBool>) -> Self {
        Self {
            inner: Arc::new(SeedInner {
                conn_sem: Arc::new(Semaphore::new(limits.max_connections.max(1))),
                stream_sem: Arc::new(Semaphore::new(limits.max_streams.max(1))),
                inference_active,
                allowlist: Mutex::new(HashMap::new()),
                catalog: Mutex::new(HashMap::new()),
                bucket: Mutex::new(UploadBucket::new(limits.max_upload_bps, Instant::now())),
                limits,
            }),
        }
    }

    pub fn set_inference_active(&self, active: bool) {
        self.inner.inference_active.store(active, Ordering::Relaxed);
    }

    pub fn allow_peer(&self, peer: EndpointId, model_fp: impl Into<String>, expiry: Instant) {
        let mut map = self.inner.allowlist.lock().unwrap();
        let now = Instant::now();
        map.retain(|_, exp| *exp > now);
        map.insert((peer, model_fp.into()), expiry);
    }

    pub fn is_peer_allowed(&self, peer: EndpointId, model_fp: &str, now: Instant) -> bool {
        let map = self.inner.allowlist.lock().unwrap();
        map.get(&(peer, model_fp.to_string())).is_some_and(|exp| *exp > now)
    }

    pub fn register_tensor(&self, model_fp: impl Into<String>, tensor_name: impl Into<String>, entry: SeedTensorEntry) {
        self.inner.catalog.lock().unwrap().insert((model_fp.into(), tensor_name.into()), entry);
    }

    pub fn clear_model(&self, model_fp: &str) {
        self.inner.catalog.lock().unwrap().retain(|(fp, _), _| fp != model_fp);
    }

    /// Evaluate admission and read a verified chunk + proof for a single request.
    /// Kept pure-sync / direct-path parameterised so both the QUIC handler and unit tests share identical logic.
    pub fn serve_request(
        &self,
        peer: EndpointId,
        direct_path: bool,
        req: &ChunkRequest,
        now: Instant,
    ) -> Result<(SeedStatus, Option<ChunkPayload>)> {
        if self.inner.limits.require_direct && !direct_path {
            return Ok((SeedStatus::RelayRejected, None));
        }
        if self.inner.inference_active.load(Ordering::Relaxed) {
            return Ok((SeedStatus::Busy, None));
        }
        if !self.is_peer_allowed(peer, &req.model_fp, now) {
            return Ok((SeedStatus::Denied, None));
        }
        let entry = {
            let cat = self.inner.catalog.lock().unwrap();
            cat.get(&(req.model_fp.clone(), req.tensor_name.clone())).cloned()
        };
        let Some(entry) = entry else {
            return Ok((SeedStatus::NotFound, None));
        };
        let Some(proof) = entry.tree.proof(req.chunk_index) else {
            return Ok((SeedStatus::NotFound, None));
        };
        let chunk_offset = req.chunk_index.saturating_mul(entry.chunk_size as u64);
        if chunk_offset > entry.nbytes || (entry.nbytes > 0 && chunk_offset == entry.nbytes) {
            return Ok((SeedStatus::NotFound, None));
        }
        let len = (entry.nbytes - chunk_offset).min(entry.chunk_size as u64) as usize;
        let data = read_exact_at(&entry.file_path, entry.file_offset + chunk_offset, len)?;
        Ok((SeedStatus::Ok, Some((data, proof))))
    }

    fn take_upload_wait(&self, bytes: usize) -> Duration {
        self.inner.bucket.lock().unwrap().take(bytes, Instant::now())
    }
}

fn is_direct_connection(conn: &Connection) -> bool {
    conn.paths().iter().any(|p| p.is_selected() && p.is_ip())
}

impl ProtocolHandler for GgufSeedHandler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let Ok(_conn_permit) = self.inner.conn_sem.clone().try_acquire_owned() else {
            debug!("gguf-seed: connection limit reached");
            return Ok(());
        };
        let peer = conn.remote_id();
        loop {
            let Ok((mut send, mut recv)) = conn.accept_bi().await else {
                break;
            };
            let Ok(stream_permit) = self.inner.stream_sem.clone().try_acquire_owned() else {
                let _ = write_status(&mut send, SeedStatus::Busy).await;
                let _ = send.finish();
                continue;
            };
            let handler = self.clone();
            let direct = is_direct_connection(&conn);
            tokio::spawn(async move {
                let _permit = stream_permit;
                let _ = handle_stream(&handler, peer, direct, &mut send, &mut recv).await;
                let _ = send.finish();
            });
        }
        Ok(())
    }
}

async fn write_status(send: &mut SendStream, status: SeedStatus) -> io::Result<()> {
    send.write_all(&[status as u8]).await.map_err(io::Error::other)
}

async fn handle_stream(
    handler: &GgufSeedHandler,
    peer: EndpointId,
    direct: bool,
    send: &mut SendStream,
    recv: &mut RecvStream,
) -> Result<()> {
    let mut len_buf = [0u8; 4];
    recv.read_exact(&mut len_buf).await?;
    let req_len = u32::from_le_bytes(len_buf) as usize;
    if req_len == 0 || req_len > MAX_REQ_BYTES {
        write_status(send, SeedStatus::Denied).await?;
        return Ok(());
    }
    let mut req_bytes = vec![0u8; req_len];
    recv.read_exact(&mut req_bytes).await?;
    let req: ChunkRequest = serde_json::from_slice(&req_bytes)?;
    let (status, payload) = handler.serve_request(peer, direct, &req, Instant::now())?;
    write_status(send, status).await?;
    if let Some((data, proof)) = payload {
        let wait = handler.take_upload_wait(data.len());
        if !wait.is_zero() {
            tokio::time::sleep(wait).await;
        }
        if proof.siblings.len() > MAX_PROOF_DEPTH {
            bail!("proof depth exceeds limit");
        }
        send.write_all(&(data.len() as u32).to_le_bytes()).await?;
        send.write_all(&data).await?;
        send.write_all(&proof.total_chunks.to_le_bytes()).await?;
        send.write_all(&(proof.siblings.len() as u16).to_le_bytes()).await?;
        for sib in &proof.siblings {
            send.write_all(sib).await?;
        }
    }
    Ok(())
}

/// Outcome of one `publicompute/gguf-seed/1` chunk fetch against a peer.
#[derive(Debug)]
pub enum FetchOutcome {
    Chunk { data: Vec<u8>, proof: ChunkProof },
    Status(SeedStatus),
}

/// Request a single chunk + Merkle proof from a peer over `publicompute/gguf-seed/1`.
pub async fn fetch_chunk(
    endpoint: &Endpoint,
    peer_id: EndpointId,
    relay_url: Option<&RelayUrl>,
    req: &ChunkRequest,
    max_chunk_bytes: usize,
    timeout: Duration,
) -> Result<FetchOutcome> {
    let mut addrs = Vec::new();
    if let Some(relay) = relay_url {
        addrs.push(TransportAddr::Relay(relay.clone()));
    }
    let addr = EndpointAddr::from_parts(peer_id, addrs);
    let conn = tokio::time::timeout(timeout, endpoint.connect(addr, ALPN))
        .await
        .context("connect peer for gguf-seed timed out")??;
    let (mut send, mut recv) = tokio::time::timeout(timeout, conn.open_bi())
        .await
        .context("open_bi for gguf-seed timed out")??;
    let req_bytes = serde_json::to_vec(req)?;
    send.write_all(&(req_bytes.len() as u32).to_le_bytes()).await?;
    send.write_all(&req_bytes).await?;
    send.finish()?;

    let mut st_buf = [0u8; 1];
    tokio::time::timeout(timeout, recv.read_exact(&mut st_buf))
        .await
        .context("read seed status timed out")??;
    let Some(status) = SeedStatus::from_byte(st_buf[0]) else {
        bail!("unknown gguf-seed status byte {}", st_buf[0]);
    };
    if status != SeedStatus::Ok {
        return Ok(FetchOutcome::Status(status));
    }

    let mut u32_buf = [0u8; 4];
    tokio::time::timeout(timeout, recv.read_exact(&mut u32_buf)).await??;
    let data_len = u32::from_le_bytes(u32_buf) as usize;
    if data_len > max_chunk_bytes {
        bail!("peer sent oversized chunk ({data_len} > {max_chunk_bytes})");
    }
    let mut data = vec![0u8; data_len];
    tokio::time::timeout(timeout, recv.read_exact(&mut data)).await??;

    let mut u64_buf = [0u8; 8];
    tokio::time::timeout(timeout, recv.read_exact(&mut u64_buf)).await??;
    let total_chunks = u64::from_le_bytes(u64_buf);

    let mut u16_buf = [0u8; 2];
    tokio::time::timeout(timeout, recv.read_exact(&mut u16_buf)).await??;
    let depth = u16::from_le_bytes(u16_buf) as usize;
    if depth > MAX_PROOF_DEPTH {
        bail!("peer proof depth {depth} exceeds limit");
    }
    let mut siblings = Vec::with_capacity(depth);
    for _ in 0..depth {
        let mut h = [0u8; 32];
        tokio::time::timeout(timeout, recv.read_exact(&mut h)).await??;
        siblings.push(h);
    }
    Ok(FetchOutcome::Chunk {
        data,
        proof: ChunkProof { chunk_index: req.chunk_index, total_chunks, siblings },
    })
}

/// Out-of-order writer (`pwrite`) that verifies every received chunk in RAM against its
/// Merkle proof before writing it to its exact offset in the target stage file.
pub struct ChunkAssembler {
    file: File,
    tensor_name: String,
    base_offset: u64,
    total_bytes: u64,
    chunk_size: usize,
    expected_root: [u8; 32],
    received: Vec<bool>,
}

impl ChunkAssembler {
    pub fn create(
        path: &Path,
        tensor_name: impl Into<String>,
        base_offset: u64,
        total_bytes: u64,
        chunk_size: usize,
        expected_root: [u8; 32],
    ) -> Result<Self> {
        if chunk_size == 0 {
            bail!("chunk_size must be positive");
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .with_context(|| format!("open assembler target {}", path.display()))?;
        let min_len = base_offset.saturating_add(total_bytes);
        if file.metadata()?.len() < min_len {
            file.set_len(min_len)?;
        }
        let chunks = if total_bytes == 0 { 1 } else { total_bytes.div_ceil(chunk_size as u64) as usize };
        Ok(Self {
            file,
            tensor_name: tensor_name.into(),
            base_offset,
            total_bytes,
            chunk_size,
            expected_root,
            received: vec![false; chunks],
        })
    }

    /// Verify `data` in RAM against `proof` and `expected_root`; only on success write out-of-order via `pwrite`.
    pub fn verify_and_write(&mut self, data: &[u8], proof: &ChunkProof) -> Result<()> {
        let idx = proof.chunk_index as usize;
        if idx >= self.received.len() || proof.total_chunks as usize != self.received.len() {
            bail!("chunk index {} out of range ({})", proof.chunk_index, self.received.len());
        }
        let expected_len = expected_chunk_len(self.total_bytes, self.chunk_size, proof.chunk_index);
        if data.len() != expected_len {
            bail!("chunk {} length mismatch: got {}, want {}", proof.chunk_index, data.len(), expected_len);
        }
        // Cryptographic verification happens strictly in RAM before any disk write.
        if !verify_chunk_proof(&self.tensor_name, data, proof, &self.expected_root) {
            bail!("merkle proof verification failed for {} chunk {}", self.tensor_name, proof.chunk_index);
        }
        let write_offset = self.base_offset + proof.chunk_index * self.chunk_size as u64;
        write_exact_at(&self.file, write_offset, data)?;
        self.received[idx] = true;
        Ok(())
    }

    pub fn is_complete(&self) -> bool {
        self.received.iter().all(|&ok| ok)
    }

    pub fn missing_chunks(&self) -> Vec<u64> {
        self.received
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| (!ok).then_some(i as u64))
            .collect()
    }
}

fn expected_chunk_len(total_bytes: u64, chunk_size: usize, chunk_index: u64) -> usize {
    if total_bytes == 0 {
        return 0;
    }
    let offset = chunk_index.saturating_mul(chunk_size as u64);
    (total_bytes.saturating_sub(offset)).min(chunk_size as u64) as usize
}

#[cfg(unix)]
fn read_exact_at(path: &Path, offset: u64, len: usize) -> Result<Vec<u8>> {
    use std::os::unix::fs::FileExt;
    let file = File::open(path).with_context(|| format!("open seed file {}", path.display()))?;
    let mut buf = vec![0u8; len];
    file.read_exact_at(&mut buf, offset)?;
    Ok(buf)
}

#[cfg(not(unix))]
fn read_exact_at(path: &Path, offset: u64, len: usize) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = File::open(path).with_context(|| format!("open seed file {}", path.display()))?;
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

#[cfg(unix)]
fn write_exact_at(file: &File, offset: u64, data: &[u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(data, offset)
}

#[cfg(not(unix))]
fn write_exact_at(file: &File, offset: u64, data: &[u8]) -> io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.write_all(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iroh::SecretKey;

    fn temp_path(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("pc-gguf-seed-{tag}-{}-{nanos}.bin", std::process::id()))
    }

    fn peer_id(seed: u8) -> EndpointId {
        SecretKey::from_bytes(&[seed; 32]).public()
    }

    #[test]
    fn out_of_order_assembly_verifies_merkle_and_rejects_poisoning_before_disk_write() {
        let src_path = temp_path("src");
        let dst_path = temp_path("dst");
        let payload: Vec<u8> = (0..1000).map(|i| ((i * 13 + 7) % 251) as u8).collect();
        std::fs::write(&src_path, &payload).unwrap();

        let chunk_size = 256;
        let tensor_name = "blk.0.ffn_gate_exps.weight";
        let tree = TensorMerkleTree::build(tensor_name, &payload, chunk_size);
        let root = tree.root();

        let mut asm = ChunkAssembler::create(&dst_path, tensor_name, 64, payload.len() as u64, chunk_size, root).unwrap();
        assert_eq!(asm.missing_chunks(), vec![0, 1, 2, 3]);

        // Poisoned chunk 2 must be rejected in RAM without modifying disk bytes (still zero-filled).
        let mut poisoned = payload[512..768].to_vec();
        poisoned[42] ^= 0xff;
        let proof2 = tree.proof(2).unwrap();
        assert!(asm.verify_and_write(&poisoned, &proof2).is_err());
        let on_disk = read_exact_at(&dst_path, 64 + 512, 256).unwrap();
        assert!(on_disk.iter().all(|&b| b == 0), "poisoned chunk must never be written to disk");

        for idx in [3u64, 1, 0, 2] {
            let start = idx as usize * chunk_size;
            let end = (start + chunk_size).min(payload.len());
            let proof = tree.proof(idx).unwrap();
            asm.verify_and_write(&payload[start..end], &proof).unwrap();
        }
        assert!(asm.is_complete());
        assert!(asm.missing_chunks().is_empty());
        assert_eq!(read_exact_at(&dst_path, 64, payload.len()).unwrap(), payload);

        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&dst_path);
    }

    #[test]
    fn seed_handler_enforces_direct_path_inference_yield_and_allowlist() {
        let src_path = temp_path("handler");
        let payload: Vec<u8> = (0..600).map(|i| (i % 199) as u8).collect();
        std::fs::write(&src_path, &payload).unwrap();

        let tree = TensorMerkleTree::build("blk.0.attn_q.weight", &payload, 256);
        let root = tree.root();
        let inference_active = Arc::new(AtomicBool::new(false));
        let handler = GgufSeedHandler::new(SeedLimits { chunk_size: 256, ..SeedLimits::default() }, inference_active.clone());
        handler.register_tensor("fp123", "blk.0.attn_q.weight", SeedTensorEntry {
            file_path: src_path.clone(),
            file_offset: 0,
            nbytes: payload.len() as u64,
            chunk_size: 256,
            tree,
        });

        let p_ok = peer_id(1);
        let p_other = peer_id(2);
        let now = Instant::now();
        handler.allow_peer(p_ok, "fp123", now + Duration::from_secs(60));
        let req = ChunkRequest { model_fp: "fp123".into(), tensor_name: "blk.0.attn_q.weight".into(), chunk_index: 1 };

        // 1. Relay-only path is rejected so bulk never touches the coordinator relay.
        let (st, data) = handler.serve_request(p_ok, false, &req, now).unwrap();
        assert_eq!(st, SeedStatus::RelayRejected);
        assert!(data.is_none());

        // 2. Active inference immediately yields with Busy.
        inference_active.store(true, Ordering::Relaxed);
        let (st, _) = handler.serve_request(p_ok, true, &req, now).unwrap();
        assert_eq!(st, SeedStatus::Busy);
        inference_active.store(false, Ordering::Relaxed);

        // 3. Unauthorized peer or expired lease is denied.
        let (st, _) = handler.serve_request(p_other, true, &req, now).unwrap();
        assert_eq!(st, SeedStatus::Denied);
        let (st, _) = handler.serve_request(p_ok, true, &req, now + Duration::from_secs(61)).unwrap();
        assert_eq!(st, SeedStatus::Denied);

        // 4. Authorized peer on a direct path receives verified chunk + valid Merkle proof.
        let (st, payload_opt) = handler.serve_request(p_ok, true, &req, now).unwrap();
        assert_eq!(st, SeedStatus::Ok);
        let (chunk, proof) = payload_opt.unwrap();
        assert_eq!(chunk, payload[256..512]);
        assert!(verify_chunk_proof("blk.0.attn_q.weight", &chunk, &proof, &root));

        let _ = std::fs::remove_file(&src_path);
    }

    #[test]
    fn upload_bucket_throttles_bursts_above_rate() {
        let t0 = Instant::now();
        let mut bucket = UploadBucket::new(100_000, t0);
        assert_eq!(bucket.take(50_000, t0), Duration::ZERO);
        let wait = bucket.take(100_000, t0);
        assert!(wait > Duration::from_millis(400), "expected throttle wait, got {wait:?}");
    }
}
