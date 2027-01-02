//! Measure the host's line without sending bulk traffic to the coordinator.

use std::{
    fs,
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use prost_types::Timestamp;
use publicompute_proto::node::{LatencySample, NetworkInfo};
use reqwest::{header, Client, Response, StatusCode};
use serde::{Deserialize, Serialize};
use tokio::time::{self, Instant};

const SPEED_URL: &str = "https://publicompute.com/api/speed";
const DIRECTION_TIME: Duration = Duration::from_secs(5);
const BYTE_LIMIT: usize = 75_000_000;
const GET_LIMIT: usize = 25 * 1024 * 1024;
const POST_BLOCK: usize = 8 * 1024 * 1024;
const FIRST_POST_BLOCK: usize = 512 * 1024;
const UPLOAD_STREAMS: usize = 2;
const MIN_STEADY_REMAINING: Duration = Duration::from_millis(150);
const NETWORK_FILE: &str = "network.json";
const WEEK: u64 = 7 * 24 * 3600;
// The network standard the coordinator applies to every host that joins a chain.
#[allow(dead_code)]
pub const MIN_BANDWIDTH_BPS: u64 = 100_000_000;
#[allow(dead_code)]
pub const MAX_RTT_MICROS: u32 = 60_000;
// A bandwidth measurement older than this no longer counts, as for the coordinator.
#[allow(dead_code)]
pub const FRESH_BANDWIDTH_SECS: u64 = 8 * 24 * 3600;
const JITTER: u64 = 30 * 60;
const RETRY: u64 = 3600;
pub const RTT_SAMPLES: usize = 10;

#[cfg(unix)]
type StateDir = fs::File;
#[cfg(not(unix))]
type StateDir = std::path::PathBuf;

pub fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Reading {
    pub download_bits_per_sec: u64,
    pub upload_bits_per_sec: u64,
    pub bandwidth_measured_at: Option<u64>,
    pub coordinator_rtt_micros: Option<u32>,
    pub coordinator_rtt_measured_at: Option<u64>,
}

impl Reading {
    #[allow(dead_code)]
    fn bandwidth_is_fresh(&self, now: u64) -> bool {
        self.bandwidth_measured_at
            .is_some_and(|at| at <= now && now - at <= FRESH_BANDWIDTH_SECS)
    }

    /// Why this line misses the network standard, if it does. A stale or
    /// missing bandwidth measurement or round trip time proves nothing.
    #[allow(dead_code)]
    pub fn below_standard(&self, now: u64) -> Option<String> {
        let mut reasons = Vec::new();
        if self.bandwidth_is_fresh(now)
            && (self.download_bits_per_sec < MIN_BANDWIDTH_BPS
                || self.upload_bits_per_sec < MIN_BANDWIDTH_BPS)
        {
            reasons.push(format!(
                "bandwidth is {:.1} Mbit/s down and {:.1} Mbit/s up, the minimum is 100 Mbit/s both ways",
                self.download_bits_per_sec as f64 / 1e6,
                self.upload_bits_per_sec as f64 / 1e6,
            ));
        }
        if let Some(rtt) = self.coordinator_rtt_micros.filter(|rtt| *rtt > MAX_RTT_MICROS) {
            reasons.push(format!(
                "round trip time to the coordinator is {:.0} ms, the maximum is 60 ms",
                f64::from(rtt) / 1e3,
            ));
        }
        if reasons.is_empty() {
            return None;
        }
        Some(format!(
            "your line is below the PubliCompute network standard: {}. \
             Run `publicompute use <model> --force` to download anyway",
            reasons.join("; ")
        ))
    }

    fn to_proto(&self) -> NetworkInfo {
        let stamp = |seconds: u64| Timestamp {
            seconds: seconds.min(i64::MAX as u64) as i64,
            nanos: 0,
        };
        let latencies = self
            .coordinator_rtt_micros
            .zip(self.coordinator_rtt_measured_at)
            .map(|(rtt_micros, at)| LatencySample {
                target_id: "coordinator".into(),
                rtt_micros,
                measured_at: Some(stamp(at)),
            })
            .into_iter()
            .collect();
        NetworkInfo {
            download_bits_per_sec: self.download_bits_per_sec,
            upload_bits_per_sec: self.upload_bits_per_sec,
            bandwidth_measured_at: self.bandwidth_measured_at.map(stamp),
            latencies,
        }
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct Saved {
    #[serde(flatten)]
    reading: Reading,
    // Keep a server-imposed delay across reconnects and process restarts.
    retry_at: u64,
    weekly_jitter: u64,
}

#[derive(Default)]
pub struct Store {
    dir: Option<Arc<StateDir>>,
    state: Arc<Mutex<State>>,
}

#[derive(Default)]
struct State {
    saved: Saved,
    startup: Option<bool>,
    dirty: bool,
    writing: bool,
}

impl Store {
    pub fn open(dir: Arc<StateDir>) -> Self {
        let saved = match read_state(&dir) {
            Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_else(|err| {
                tracing::warn!(%err, "could not decode network measurements");
                Saved::default()
            }),
            Err(err) => {
                if err.kind() != std::io::ErrorKind::NotFound {
                    tracing::warn!(%err, "could not read network measurements");
                }
                Saved::default()
            }
        };
        Self {
            dir: Some(dir),
            state: Arc::new(Mutex::new(State {
                saved,
                ..State::default()
            })),
        }
    }

    pub fn enabled(&self) -> bool {
        self.dir.is_some()
    }

    pub fn reading(&self) -> Option<Reading> {
        let state = self.state.lock().unwrap();
        let saved = &state.saved;
        (saved.reading != Reading::default()).then(|| saved.reading.clone())
    }

    /// The saved reading, only if its bandwidth measurement is recent enough to trust.
    #[allow(dead_code)]
    pub fn fresh_bandwidth(&self, now: u64) -> Option<Reading> {
        self.reading().filter(|reading| reading.bandwidth_is_fresh(now))
    }

    pub fn report(&self) -> Option<NetworkInfo> {
        self.reading().map(|r| r.to_proto())
    }

    pub fn begin_session(&self, now: u64) {
        let mut state = self.state.lock().unwrap();
        if state.startup.is_none() {
            state.startup = Some(state.saved.due(now, true));
        }
    }

    pub fn due(&self, now: u64) -> bool {
        let state = self.state.lock().unwrap();
        self.enabled() && state.saved.due(now, state.startup.unwrap_or(false))
    }

    pub fn record_bandwidth(&self, result: Bandwidth, now: u64) {
        let mut state = self.state.lock().unwrap();
        state.startup = Some(false);
        let saved = &mut state.saved;
        match result {
            Bandwidth::Limited(delay) => {
                // Round the current second up so the stored deadline cannot shorten the delay.
                saved.retry_at = now.saturating_add(delay).saturating_add(1);
            }
            Bandwidth::Measured { down, up, complete } => {
                // An intermittent failure should not erase a valid measurement.
                if complete
                    || saved
                        .reading
                        .bandwidth_measured_at
                        .is_none_or(|at| now.saturating_sub(at) >= WEEK + 86400)
                {
                    saved.reading.download_bits_per_sec = down;
                    saved.reading.upload_bits_per_sec = up;
                    saved.reading.bandwidth_measured_at = complete.then_some(now);
                }
                saved.retry_at = if complete {
                    0
                } else {
                    now.saturating_add(RETRY)
                };
                saved.weekly_jitter = rand::random_range(0..=JITTER);
            }
        }
        self.schedule_save(&mut state);
    }

    pub fn record_rtt(&self, micros: u32, now: u64) {
        let mut state = self.state.lock().unwrap();
        state.saved.reading.coordinator_rtt_micros = Some(micros);
        state.saved.reading.coordinator_rtt_measured_at = Some(now);
        self.schedule_save(&mut state);
    }

    fn schedule_save(&self, state: &mut State) {
        let Some(dir) = &self.dir else { return };
        state.dirty = true;
        if state.writing {
            return;
        }
        state.writing = true;
        let dir = dir.clone();
        let shared = self.state.clone();
        tokio::task::spawn_blocking(move || loop {
            let saved = {
                let mut state = shared.lock().unwrap();
                if !state.dirty {
                    state.writing = false;
                    break;
                }
                state.dirty = false;
                state.saved.clone()
            };
            if let Err(err) = save(&dir, &saved) {
                tracing::warn!(%err, "could not save network measurements");
            }
        });
    }
}

#[cfg(unix)]
fn read_state(dir: &StateDir) -> std::io::Result<Vec<u8>> {
    use rustix::fs::{openat, Mode, OFlags};
    use std::io::{Error, ErrorKind, Read};

    let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC;
    let file = fs::File::from(openat(dir, NETWORK_FILE, flags, Mode::empty())?);
    if !file.metadata()?.is_file() {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "network state is not a regular file",
        ));
    }
    let mut data = Vec::new();
    file.take(4097).read_to_end(&mut data)?;
    if data.len() > 4096 {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "network state exceeds 4 KiB",
        ));
    }
    Ok(data)
}

#[cfg(not(unix))]
fn read_state(dir: &StateDir) -> std::io::Result<Vec<u8>> {
    fs::read(dir.join(NETWORK_FILE))
}

#[cfg(unix)]
fn save(dir: &StateDir, saved: &Saved) -> std::io::Result<()> {
    let bytes = serde_json::to_vec(saved).map_err(std::io::Error::other)?;
    crate::control::pause_file::replace_state_file(dir, NETWORK_FILE, &bytes)?;
    dir.sync_all()
}

#[cfg(not(unix))]
fn save(dir: &StateDir, saved: &Saved) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = dir.join(format!(
        ".{NETWORK_FILE}-{:016x}.tmp",
        rand::random::<u64>()
    ));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let result = (|| {
        file.write_all(&serde_json::to_vec(saved).map_err(std::io::Error::other)?)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, dir.join(NETWORK_FILE))
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

impl Saved {
    fn due(&self, now: u64, startup: bool) -> bool {
        if now < self.retry_at {
            return false;
        }
        let jitter = if startup {
            0
        } else {
            self.weekly_jitter.min(JITTER)
        };
        self.reading
            .bandwidth_measured_at
            .is_none_or(|at| at > now || now - at >= WEEK + jitter)
    }
}

pub enum Bandwidth {
    Limited(u64),
    Measured { down: u64, up: u64, complete: bool },
}

impl Bandwidth {
    fn near_threshold(&self) -> bool {
        match *self {
            Self::Measured {
                down,
                up,
                complete: true,
            } => {
                (80_000_000..=120_000_000).contains(&down)
                    || (80_000_000..=120_000_000).contains(&up)
            }
            _ => false,
        }
    }
}

pub async fn measure() -> Bandwidth {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let Ok(http) = Client::builder()
        // Keep transfers on the speed endpoint and account for each body once.
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .pool_max_idle_per_host(4)
        .no_proxy()
        .build()
        .inspect_err(|err| tracing::warn!(%err, "could not prepare bandwidth measurement"))
    else {
        return Bandwidth::Measured {
            down: 0,
            up: 0,
            complete: false,
        };
    };
    measure_with(&http, SPEED_URL, DIRECTION_TIME, BYTE_LIMIT).await
}

async fn measure_with(http: &Client, url: &str, time: Duration, limit: usize) -> Bandwidth {
    let first = measure_once(http, url, time, limit).await;
    if !first.near_threshold() {
        return first;
    }
    let Bandwidth::Measured { down, up, .. } = first else {
        return first;
    };
    match measure_once(http, url, time, limit).await {
        Bandwidth::Measured {
            down: second_down,
            up: second_up,
            complete: true,
        } => Bandwidth::Measured {
            down: down.min(second_down),
            up: up.min(second_up),
            complete: true,
        },
        limited @ Bandwidth::Limited(_) => limited,
        _ => first,
    }
}

async fn measure_once(http: &Client, url: &str, time: Duration, limit: usize) -> Bandwidth {
    let down = direction(http, url, time, limit, Direction::Down).await;
    let (down, down_ok) = match down {
        Ok(sample) => sample,
        Err(delay) => return Bandwidth::Limited(delay),
    };
    match direction(http, url, time, limit, Direction::Up).await {
        Ok((up, up_ok)) => Bandwidth::Measured {
            down,
            up,
            complete: down_ok && up_ok,
        },
        Err(delay) => Bandwidth::Limited(delay),
    }
}

enum TransferError {
    Limited(u64),
    Failed,
}

impl From<reqwest::Error> for TransferError {
    fn from(err: reqwest::Error) -> Self {
        tracing::debug!(%err, "network transfer failed");
        Self::Failed
    }
}

type Transfer = Result<(), TransferError>;

enum Direction {
    Down,
    Up,
}

async fn direction(
    http: &Client,
    url: &str,
    budget: Duration,
    limit: usize,
    direction: Direction,
) -> Result<(u64, bool), u64> {
    let start = Instant::now();
    let deadline = start + budget;
    let (sample, result) = match direction {
        Direction::Down => {
            let mut bytes = 0;
            let result = time::timeout_at(deadline, download(http, url, limit, &mut bytes)).await;
            (
                TransferSample {
                    bytes,
                    elapsed: start.elapsed().min(budget),
                },
                result,
            )
        }
        Direction::Up => {
            let sample = Arc::new(Mutex::new(TransferSample::default()));
            let result =
                time::timeout_at(deadline, upload(http, url, limit, deadline, &sample)).await;
            let sample = *sample.lock().unwrap();
            (sample, result)
        }
    };
    if let Ok(Err(TransferError::Limited(delay))) = result {
        return Err(delay);
    }
    Ok((
        sample.bits_per_sec(),
        sample.bytes != 0 && !matches!(result, Ok(Err(TransferError::Failed))),
    ))
}

fn retry_after(value: &str, now: SystemTime) -> Option<u64> {
    let value = value.trim();
    value.parse::<u64>().ok().or_else(|| {
        let until = httpdate::parse_http_date(value).ok()?;
        let delay = until.duration_since(now).unwrap_or_default();
        Some(delay.as_secs() + u64::from(delay.subsec_nanos() != 0))
    })
}

fn checked(response: Response) -> Result<Response, TransferError> {
    if response.status() == StatusCode::TOO_MANY_REQUESTS {
        let delay = response
            .headers()
            .get(header::RETRY_AFTER)
            .and_then(|h| h.to_str().ok())
            .and_then(|s| retry_after(s, SystemTime::now()))
            .unwrap_or(RETRY);
        return Err(TransferError::Limited(delay.max(1)));
    }
    if !response.status().is_success() {
        tracing::debug!(status = %response.status(), "speed endpoint rejected the request");
        return Err(TransferError::Failed);
    }
    Ok(response)
}

async fn download(http: &Client, url: &str, limit: usize, bytes: &mut usize) -> Transfer {
    while *bytes < limit {
        let wanted = (limit - *bytes).min(GET_LIMIT);
        let nonce: u64 = rand::random();
        let mut response = checked(
            http.get(format!("{url}?bytes={wanted}&nonce={nonce}"))
                .header(header::ACCEPT_ENCODING, "identity")
                .send()
                .await?,
        )?;
        let end = *bytes + wanted;
        while *bytes < end {
            let chunk = response.chunk().await?.ok_or(TransferError::Failed)?;
            *bytes += chunk.len().min(end - *bytes);
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct Acknowledgement {
    bytes: usize,
}

#[derive(Clone, Copy, Default)]
struct TransferSample {
    bytes: usize,
    elapsed: Duration,
}

impl TransferSample {
    fn bits_per_sec(&self) -> u64 {
        (self.bytes as u128 * 8_000_000_000)
            .checked_div(self.elapsed.as_nanos())
            .unwrap_or(0)
            .min(u128::from(u64::MAX)) as u64
    }

    #[cfg(test)]
    fn bytes_per_sec(&self) -> f64 {
        if self.elapsed.is_zero() {
            0.0
        } else {
            self.bytes as f64 / self.elapsed.as_secs_f64()
        }
    }

    #[cfg(test)]
    fn post_size(&self, remaining: Duration, remaining_bytes: usize) -> usize {
        let size = if self.bytes == 0 {
            FIRST_POST_BLOCK
        } else if remaining < Duration::from_millis(100) {
            0
        } else {
            // Leave time for the acknowledgement and for variation in the link rate.
            (self.bytes_per_sec() * remaining.as_secs_f64() * 0.8) as usize
        };
        size.min(POST_BLOCK).min(remaining_bytes)
    }
}

struct SteadyUpload {
    started: Instant,
    remaining_bytes: usize,
    bytes: usize,
    last_ack: Option<Instant>,
    // Best current estimate of total upload rate (bytes/sec), seeded from the
    // warmup probe and refined as each steady-state POST is acknowledged.
    rate: f64,
}

impl SteadyUpload {
    fn next_chunk(&mut self, now: Instant, deadline: Instant, stagger: bool) -> usize {
        if self.remaining_bytes == 0 || now >= deadline {
            return 0;
        }
        let remaining = deadline.saturating_duration_since(now);
        if remaining < MIN_STEADY_REMAINING {
            return 0;
        }
        // Size each chunk to finish before the deadline with headroom for RTT
        // and ACK latency. Keep a FIRST_POST_BLOCK floor while enough time
        // remains so a slow-start probe cannot trap steady state at tiny POSTs.
        let per_stream = self.rate / UPLOAD_STREAMS as f64;
        let mut size = (per_stream * remaining.as_secs_f64() * 0.8) as usize;
        if remaining >= Duration::from_millis(500) && self.rate >= FIRST_POST_BLOCK as f64 {
            size = size.max(FIRST_POST_BLOCK);
        }
        // Stagger the second worker's first POST so the two HTTP/1.1 streams
        // alternate their ACK waits instead of going idle together.
        if stagger && size >= 256 * 1024 {
            size /= 2;
        }
        size = size.min(POST_BLOCK).min(self.remaining_bytes);
        self.remaining_bytes -= size;
        size
    }

    fn record_ack(&mut self, bytes: usize, now: Instant) -> TransferSample {
        self.bytes += bytes;
        self.last_ack = Some(now);
        let elapsed = now.saturating_duration_since(self.started);
        if !elapsed.is_zero() {
            self.rate = self.bytes as f64 / elapsed.as_secs_f64();
        }
        TransferSample {
            bytes: self.bytes,
            elapsed,
        }
    }
}

async fn send_post(http: &Client, url: &str, body: bytes::Bytes) -> Result<usize, TransferError> {
    let size = body.len();
    let mut response = checked(
        http.post(url)
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .body(body)
            .send()
            .await?,
    )?;
    // A truncated request or an incomplete acknowledgement contributes no bytes.
    let mut ack = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if ack.len() + chunk.len() > 256 {
            return Err(TransferError::Failed);
        }
        ack.extend_from_slice(&chunk);
    }
    let ack: Acknowledgement = serde_json::from_slice(&ack).map_err(|_| TransferError::Failed)?;
    if ack.bytes != size {
        return Err(TransferError::Failed);
    }
    Ok(ack.bytes)
}

async fn upload(
    http: &Client,
    url: &str,
    limit: usize,
    deadline: Instant,
    sample: &Arc<Mutex<TransferSample>>,
) -> Transfer {
    if limit == 0 {
        return Ok(());
    }
    let payload = bytes::Bytes::from(vec![0; POST_BLOCK.min(limit)]);

    // Phase 1: warmup probe on one connection to prime TLS/TCP and get an
    // initial throughput estimate. Keep it as fallback in case the line is too
    // slow (or the limit too small) for a steady-state POST to finish.
    let probe_start = Instant::now();
    let probe_size = FIRST_POST_BLOCK.min(limit);
    let probe_acked = send_post(http, url, payload.slice(..probe_size)).await?;
    let probe_elapsed = probe_start.elapsed();
    *sample.lock().unwrap() = TransferSample {
        bytes: probe_acked,
        elapsed: probe_elapsed,
    };

    let remaining_bytes = limit - probe_acked;
    let steady_start = Instant::now();
    if remaining_bytes == 0 || deadline.saturating_duration_since(steady_start) < MIN_STEADY_REMAINING
    {
        return Ok(());
    }

    // Phase 2: overlap two HTTP/1.1 POST streams so per-POST RTT and server ACK
    // latency do not leave the wire idle. Only fully ACKed POSTs are counted
    // against (last_ack - steady_start), so slow lines can never be inflated.
    let probe_rate = if probe_elapsed.is_zero() {
        f64::INFINITY
    } else {
        probe_acked as f64 / probe_elapsed.as_secs_f64()
    };
    let steady = Arc::new(Mutex::new(SteadyUpload {
        started: steady_start,
        remaining_bytes,
        bytes: 0,
        last_ack: None,
        rate: probe_rate,
    }));

    let mut workers = tokio::task::JoinSet::new();
    for worker in 0..UPLOAD_STREAMS {
        let http = http.clone();
        let url = url.to_owned();
        let payload = payload.clone();
        let steady = Arc::clone(&steady);
        let sample = Arc::clone(sample);
        workers.spawn(async move {
            let mut stagger = worker == 1;
            loop {
                let size = steady
                    .lock()
                    .unwrap()
                    .next_chunk(Instant::now(), deadline, stagger);
                stagger = false;
                if size == 0 {
                    return Ok(());
                }
                let acked = send_post(&http, &url, payload.slice(..size)).await?;
                let updated = steady.lock().unwrap().record_ack(acked, Instant::now());
                *sample.lock().unwrap() = updated;
            }
        });
    }

    while let Some(joined) = workers.join_next().await {
        match joined {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                workers.abort_all();
                return Err(err);
            }
            Err(_) => {
                workers.abort_all();
                return Err(TransferError::Failed);
            }
        }
    }
    Ok(())
}

pub fn median_and_p95(samples: &mut [u32; RTT_SAMPLES]) -> (u32, u32) {
    samples.sort_unstable();
    (
        ((u64::from(samples[4]) + u64::from(samples[5])) / 2) as u32,
        samples[9],
    )
}

pub fn micros(elapsed: Duration) -> u32 {
    elapsed.as_micros().clamp(1, u128::from(u32::MAX)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tokio::{
        io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
        net::{TcpListener, TcpStream},
    };

    fn open(dir: &Path) -> Store {
        #[cfg(unix)]
        let dir = fs::File::open(dir).unwrap();
        #[cfg(not(unix))]
        let dir = dir.to_owned();
        Store::open(Arc::new(dir))
    }

    async fn loopback() -> (TcpListener, String, Client) {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/api/speed", listener.local_addr().unwrap());
        (listener, url, Client::builder().no_proxy().build().unwrap())
    }

    async fn headers(listener: &TcpListener) -> (BufReader<TcpStream>, String) {
        let (stream, _) = listener.accept().await.unwrap();
        let mut stream = BufReader::new(stream);
        let mut headers = String::new();
        loop {
            let mut line = String::new();
            assert!(stream.read_line(&mut line).await.unwrap() > 0);
            if line == "\r\n" {
                return (stream, headers);
            }
            headers.push_str(&line);
        }
    }

    async fn response(stream: &mut BufReader<TcpStream>, status: &str, headers: &str) {
        stream
            .get_mut()
            .write_all(
                format!("HTTP/1.1 {status}\r\nConnection: close\r\n{headers}\r\n").as_bytes(),
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn transfer_caps_bytes_and_counts_acknowledgements() {
        let (server, url, http) = loopback().await;
        let fixture = tokio::spawn(async move {
            let mut urls = Vec::new();
            for size in [GET_LIMIT, 23] {
                let (mut stream, head) = headers(&server).await;
                assert!(head.starts_with(&format!("GET /api/speed?bytes={size}&nonce=")));
                assert!(head.contains("accept-encoding: identity"));
                urls.push(
                    head.lines()
                        .next()
                        .unwrap()
                        .split("&nonce=")
                        .nth(1)
                        .unwrap()
                        .to_owned(),
                );
                response(
                    &mut stream,
                    "200 OK",
                    &format!("Content-Length: {size}\r\n"),
                )
                .await;
                stream.get_mut().write_all(&vec![0; size]).await.unwrap();
            }
            assert_ne!(urls[0], urls[1]);
            let expected_total = POST_BLOCK * 2 - 10;
            let seen = Arc::new(Mutex::new(Vec::new()));
            let total = Arc::new(Mutex::new(0usize));
            let mut handlers = tokio::task::JoinSet::new();
            while *total.lock().unwrap() < expected_total {
                let Ok(accepted) = time::timeout(Duration::from_secs(2), server.accept()).await
                else {
                    break;
                };
                let (stream, _) = accepted.unwrap();
                let seen = Arc::clone(&seen);
                let total = Arc::clone(&total);
                handlers.spawn(async move {
                    let mut stream = BufReader::new(stream);
                    let mut head = String::new();
                    loop {
                        let mut line = String::new();
                        assert!(stream.read_line(&mut line).await.unwrap() > 0);
                        if line == "\r\n" {
                            break;
                        }
                        head.push_str(&line);
                    }
                    assert!(head.starts_with("POST /api/speed "));
                    let size: usize = head
                        .lines()
                        .find_map(|line| line.strip_prefix("content-length: "))
                        .unwrap()
                        .trim()
                        .parse()
                        .unwrap();
                    seen.lock().unwrap().push(size);
                    stream.read_exact(&mut vec![0; size]).await.unwrap();
                    let ack = format!(r#"{{"bytes":{size}}}"#);
                    response(
                        &mut stream,
                        "200 OK",
                        &format!("Content-Length: {}\r\n", ack.len()),
                    )
                    .await;
                    stream.get_mut().write_all(ack.as_bytes()).await.unwrap();
                    *total.lock().unwrap() += size;
                });
            }
            while let Some(res) = handlers.join_next().await {
                res.unwrap();
            }
            let seen = seen.lock().unwrap();
            assert_eq!(seen[0], FIRST_POST_BLOCK);
            assert_eq!(seen.iter().sum::<usize>(), expected_total);
        });
        let mut down = 0;
        let up = Arc::new(Mutex::new(TransferSample::default()));
        assert!(download(&http, &url, GET_LIMIT + 23, &mut down)
            .await
            .is_ok());
        let deadline = Instant::now() + Duration::from_secs(10);
        assert!(upload(&http, &url, POST_BLOCK * 2 - 10, deadline, &up)
            .await
            .is_ok());
        assert_eq!(down, GET_LIMIT + 23);
        // Phase 2 replaces the warmup probe sample with steady-state ACKed bytes.
        assert_eq!(up.lock().unwrap().bytes, POST_BLOCK * 2 - 10 - FIRST_POST_BLOCK);
        fixture.await.unwrap();
    }

    #[tokio::test]
    async fn timeout_keeps_read_bytes_but_interrupted_upload_has_no_acknowledgement() {
        let (server, url, http) = loopback().await;
        let fixture = tokio::spawn(async move {
            let (mut stream, _) = headers(&server).await;
            response(&mut stream, "200 OK", "Content-Length: 16384\r\n").await;
            stream.get_mut().write_all(&[0; 8192]).await.unwrap();
            let (mut upload, _) = headers(&server).await;
            upload.read_exact(&mut [0; 512]).await.unwrap();
            drop(upload);
        });
        let timeout = Duration::from_millis(250);
        let start = Instant::now();
        let result = measure_once(&http, &url, timeout, 16384).await;
        assert!(start.elapsed() >= timeout);
        assert!(matches!(
            result,
            Bandwidth::Measured {
                down: 262_144,
                up: 0,
                complete: false
            }
        ));
        fixture.await.unwrap();
    }

    #[tokio::test]
    async fn rate_limit_stops_the_measurement_and_honors_retry_after() {
        let (server, url, http) = loopback().await;
        let fixture = tokio::spawn(async move {
            let (mut stream, _) = headers(&server).await;
            response(
                &mut stream,
                "429 Too Many Requests",
                "Content-Length: 0\r\nRetry-After: 3600\r\n",
            )
            .await;
            assert!(time::timeout(Duration::from_millis(50), server.accept())
                .await
                .is_err());
        });
        assert!(matches!(
            measure_with(&http, &url, DIRECTION_TIME, 16).await,
            Bandwidth::Limited(3600)
        ));
        fixture.await.unwrap();
        let date = UNIX_EPOCH + Duration::from_secs(1800);
        assert_eq!(
            retry_after(&httpdate::fmt_http_date(date), UNIX_EPOCH),
            Some(1800)
        );
    }

    #[test]
    fn upload_window_measures_a_hundred_and_ten_megabits_within_five_seconds() {
        for bits_per_sec in [100_000_000.0, 10_000_000.0] {
            let mut sample = TransferSample::default();
            loop {
                let remaining = DIRECTION_TIME - sample.elapsed;
                let size = sample.post_size(remaining, BYTE_LIMIT - sample.bytes);
                if size == 0 {
                    break;
                }
                let elapsed = Duration::from_secs_f64(size as f64 * 8.0 / bits_per_sec);
                assert!(
                    elapsed <= remaining,
                    "block cannot finish before the deadline"
                );
                sample.bytes += size;
                sample.elapsed += elapsed;
            }
            assert!(sample.bytes <= BYTE_LIMIT);
            assert!(sample.elapsed >= DIRECTION_TIME - Duration::from_millis(100));
            assert_eq!(sample.bits_per_sec(), bits_per_sec as u64);
        }
    }

    struct SharedRateLimiter {
        bytes_per_sec: f64,
        next_slot: Mutex<Instant>,
    }

    impl SharedRateLimiter {
        fn new(bytes_per_sec: f64) -> Self {
            Self {
                bytes_per_sec,
                next_slot: Mutex::new(Instant::now()),
            }
        }

        async fn consume(&self, bytes: usize) {
            let wait_until = {
                let mut next = self.next_slot.lock().unwrap();
                let now = Instant::now();
                // Keep exact pacing across short timer jitter while resetting
                // after real idle gaps (e.g. Phase 1 ACK wait) so no free burst
                // credit accumulates.
                let start = if now.saturating_duration_since(*next) > Duration::from_millis(20) {
                    now
                } else {
                    *next
                };
                let end = start + Duration::from_secs_f64(bytes as f64 / self.bytes_per_sec);
                *next = end;
                end
            };
            time::sleep_until(wait_until).await;
        }
    }

    async fn measure_upload_under_rtt(bits_per_sec: f64, window: Duration) -> (u64, bool) {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/api/speed", listener.local_addr().unwrap());
        let http = Client::builder()
            .pool_max_idle_per_host(4)
            .no_proxy()
            .build()
            .unwrap();
        let limiter = Arc::new(SharedRateLimiter::new(bits_per_sec / 8.0));
        let post_overhead = Duration::from_millis(60 + 40); // 60 ms RTT + 40 ms ACK delay

        let server = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let limiter = Arc::clone(&limiter);
                tokio::spawn(async move {
                    let mut stream = BufReader::new(stream);
                    let mut buf = vec![0u8; 64 * 1024];
                    loop {
                        let mut head = String::new();
                        let mut line = String::new();
                        match stream.read_line(&mut line).await {
                            Ok(0) | Err(_) => break,
                            Ok(_) => head.push_str(&line),
                        }
                        let mut eof = false;
                        while line != "\r\n" {
                            line.clear();
                            match stream.read_line(&mut line).await {
                                Ok(0) | Err(_) => {
                                    eof = true;
                                    break;
                                }
                                Ok(_) => head.push_str(&line),
                            }
                        }
                        if eof {
                            break;
                        }
                        let size: usize = head
                            .lines()
                            .find_map(|line| {
                                let lower = line.to_ascii_lowercase();
                                lower
                                    .strip_prefix("content-length:")
                                    .map(|v| v.trim().to_owned())
                            })
                            .unwrap()
                            .parse()
                            .unwrap();
                        let mut remaining = size;
                        while remaining > 0 {
                            let want = remaining.min(buf.len());
                            let Ok(n) = stream.read(&mut buf[..want]).await else {
                                return;
                            };
                            if n == 0 {
                                return;
                            }
                            limiter.consume(n).await;
                            remaining -= n;
                        }
                        time::sleep(post_overhead).await;
                        let ack = format!(r#"{{"bytes":{size}}}"#);
                        let reply = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{ack}",
                            ack.len()
                        );
                        if stream.get_mut().write_all(reply.as_bytes()).await.is_err() {
                            break;
                        }
                    }
                });
            }
        });

        let result = direction(&http, &url, window, BYTE_LIMIT, Direction::Up)
            .await
            .unwrap();
        server.abort();
        result
    }

    #[tokio::test]
    async fn upload_at_60ms_rtt_measures_fast_line_above_standard() {
        let (bps, ok) = measure_upload_under_rtt(120_000_000.0, Duration::from_secs(2)).await;
        eprintln!("120 Mbit/s @ 60 ms RTT + 40 ms ACK => {:.2} Mbit/s", bps as f64 / 1e6);
        assert!(ok);
        assert!(
            (100_000_000..=125_000_000).contains(&bps),
            "expected 100..=125 Mbit/s, got {:.2} Mbit/s",
            bps as f64 / 1e6
        );
    }

    #[tokio::test]
    async fn upload_at_60ms_rtt_does_not_inflate_slow_line() {
        let (bps, ok) = measure_upload_under_rtt(40_000_000.0, Duration::from_secs(2)).await;
        eprintln!("40 Mbit/s @ 60 ms RTT + 40 ms ACK => {:.2} Mbit/s", bps as f64 / 1e6);
        assert!(ok);
        assert!(
            bps <= 45_000_000,
            "expected <= 45 Mbit/s on a 40 Mbit/s line, got {:.2} Mbit/s",
            bps as f64 / 1e6
        );
        assert!(bps < MIN_BANDWIDTH_BPS);
    }

    async fn wait_for_save(store: &Store) {
        time::timeout(Duration::from_secs(3), async {
            while store.state.lock().unwrap().writing {
                time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn state_survives_restart_and_checks_freshness_and_retry_delay() {
        let dir =
            std::env::temp_dir().join(format!("publicompute-network-{}", rand::random::<u64>()));
        fs::create_dir(&dir).unwrap();
        let now = WEEK * 100;
        let store = open(&dir);
        store.begin_session(now);
        assert!(store.due(now));
        store.record_bandwidth(
            Bandwidth::Measured {
                down: 110_000_000,
                up: 100_000_000,
                complete: true,
            },
            now,
        );
        store.record_rtt(12_000, now + 1);
        wait_for_save(&store).await;
        let reopened = open(&dir);
        let info = reopened.report().unwrap();
        assert_eq!(info.bandwidth_measured_at.unwrap().seconds, now as i64);
        assert_eq!(info.latencies[0].target_id, "coordinator");
        assert_eq!(info.latencies[0].rtt_micros, 12_000);
        reopened.begin_session(now + WEEK);
        assert!(!reopened.due(now + WEEK - 1));
        assert!(reopened.due(now + WEEK));
        assert!(reopened.due(now + WEEK + JITTER));
        reopened.record_bandwidth(Bandwidth::Limited(3600), now + WEEK);
        wait_for_save(&reopened).await;
        let reopened = open(&dir);
        reopened.begin_session(now + WEEK + 3600);
        assert!(!reopened.due(now + WEEK + 3600));
        assert!(reopened.due(now + WEEK + 3601));
        assert_eq!(
            reopened.report().unwrap().download_bits_per_sec,
            110_000_000
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reconnect_uses_the_process_weekly_deadline() {
        let now = WEEK * 100;
        let dir = crate::stages::tests::tempdir("network-jitter");
        let saved = Saved {
            weekly_jitter: 90,
            reading: Reading {
                bandwidth_measured_at: Some(now),
                ..Reading::default()
            },
            ..Saved::default()
        };
        fs::write(dir.join(NETWORK_FILE), serde_json::to_vec(&saved).unwrap()).unwrap();
        let store = open(&dir);
        store.begin_session(now + WEEK - 1);
        store.begin_session(now + WEEK + 1);
        assert!(!store.due(now + WEEK + 89));
        assert!(store.due(now + WEEK + 90));
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn state_writer_keeps_latest_retry_and_replaces_files_privately() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let dir = crate::stages::tests::tempdir("net-state");
        let target = dir.join("untouched");
        fs::write(&target, b"keep").unwrap();
        symlink(&target, dir.join("network.json.tmp")).unwrap();
        let store = open(&dir);
        store.record_rtt(1200, 100);
        store.record_bandwidth(Bandwidth::Limited(3600), 100);
        store.record_rtt(1500, 101);
        assert!(!store.due(3700));
        wait_for_save(&store).await;
        assert_eq!(fs::read(&target).unwrap(), b"keep");
        let mode = fs::metadata(dir.join(NETWORK_FILE))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
        let reopened = open(&dir);
        assert!(!reopened.due(3700));
        assert!(reopened.due(3701));
        assert_eq!(
            reopened.reading().unwrap().coordinator_rtt_micros,
            Some(1500)
        );
        fs::remove_dir_all(dir).unwrap();
    }

    fn line(down: u64, up: u64, measured_at: Option<u64>, rtt: Option<u32>) -> Reading {
        Reading {
            download_bits_per_sec: down,
            upload_bits_per_sec: up,
            bandwidth_measured_at: measured_at,
            coordinator_rtt_micros: rtt,
            coordinator_rtt_measured_at: rtt.map(|_| 1),
        }
    }

    #[test]
    fn standard_line_passes_at_the_exact_limits() {
        let now = WEEK * 100;
        let reading = line(MIN_BANDWIDTH_BPS, MIN_BANDWIDTH_BPS, Some(now), Some(MAX_RTT_MICROS));
        assert_eq!(reading.below_standard(now), None);
    }

    #[test]
    fn slow_download_or_upload_is_below_standard_and_names_the_override() {
        let now = WEEK * 100;
        for (down, up) in [(99_000_000, 300_000_000), (300_000_000, 99_999_999)] {
            let reason = line(down, up, Some(now), None).below_standard(now).unwrap();
            assert!(reason.contains("100 Mbit/s"), "{reason}");
            assert!(reason.contains(&format!("{:.1} Mbit/s down", down as f64 / 1e6)), "{reason}");
            assert!(reason.contains(&format!("{:.1} Mbit/s up", up as f64 / 1e6)), "{reason}");
            assert!(reason.contains("--force"), "{reason}");
        }
    }

    #[test]
    fn high_round_trip_time_is_below_standard() {
        let now = WEEK * 100;
        let reading = line(200_000_000, 200_000_000, Some(now), Some(MAX_RTT_MICROS + 1));
        let reason = reading.below_standard(now).unwrap();
        assert!(reason.contains("60 ms") && reason.contains("--force"), "{reason}");
        // A slow round trip counts even when the bandwidth was never measured.
        assert!(line(0, 0, None, Some(80_000)).below_standard(now).is_some());
    }

    #[test]
    fn stale_future_or_missing_bandwidth_proves_nothing() {
        let now = WEEK * 100;
        let stale = now - FRESH_BANDWIDTH_SECS;
        assert!(line(1, 1, Some(stale), None).below_standard(now).is_some());
        for measured_at in [Some(stale - 1), Some(now + 1), None] {
            assert_eq!(line(1, 1, measured_at, Some(10_000)).below_standard(now), None);
        }
    }

    #[test]
    fn a_missing_round_trip_time_is_allowed() {
        let now = WEEK * 100;
        assert_eq!(line(150_000_000, 150_000_000, Some(now), None).below_standard(now), None);
    }

    #[test]
    fn fresh_bandwidth_returns_the_saved_reading_only_while_recent() {
        let now = WEEK * 100;
        let store = Store::default();
        assert!(store.fresh_bandwidth(now).is_none());
        store.state.lock().unwrap().saved.reading = line(5, 6, Some(now - 10), None);
        assert_eq!(store.fresh_bandwidth(now).unwrap().download_bits_per_sec, 5);
        assert!(store.fresh_bandwidth(now + FRESH_BANDWIDTH_SECS).is_none());
    }
}
