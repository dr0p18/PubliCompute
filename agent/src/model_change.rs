use std::{
    fmt,
    future::Future,
    io::SeekFrom,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use publicompute_proto::node::{InstalledModel, ModelStatus};
use reqwest::{header, StatusCode};
use serde::Serialize;
use tokio::{
    io::{AsyncSeekExt, AsyncWriteExt},
    sync::watch,
    time::Instant,
};

use crate::{
    contribution::Contribution,
    control::Live,
    models::{self, Model, ModelFile, Store},
    network::{self, Bandwidth},
};

const DRAIN_TIMEOUT: Duration = Duration::from_secs(600);
// Large weights can take hours to download, so time only the wait for progress.
const DOWNLOAD_STALL_TIMEOUT: Duration = Duration::from_secs(60);
const RETRY_SECONDS: [u64; 4] = [10, 30, 60, 300];

#[derive(Debug)]
struct RetryDownload;

impl fmt::Display for RetryDownload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("transient download error")
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    Downloading,
    Verifying,
    Switching(Instant),
    Deferred,
    Failed,
    Committing,
    Committed,
}

#[derive(Clone, Debug)]
pub struct Change {
    ticket: u64,
    automatic: bool,
    model: &'static Model,
    phase: Phase,
    bytes: u64,
    error: Option<String>,
}

#[derive(Serialize, Clone, PartialEq)]
pub struct DownloadView {
    pub id: String,
    pub state: &'static str,
    pub bytes: u64,
    pub total_bytes: u64,
    pub error: Option<String>,
}

pub struct Changes {
    state: watch::Sender<Option<Change>>,
    next: AtomicU64,
    // Serialize claims with local commands that persist a preference or pause.
    pub commands: Arc<tokio::sync::Mutex<()>>,
}

impl Default for Changes {
    fn default() -> Self {
        Self {
            state: watch::channel(None).0,
            next: AtomicU64::new(0),
            commands: Default::default(),
        }
    }
}

impl Change {
    pub fn automatic(&self) -> bool {
        self.automatic
    }

    #[cfg(test)]
    pub(crate) fn deferred_for_test(&self) -> bool {
        self.phase == Phase::Deferred
    }

    pub fn deadline(&self) -> Option<Instant> {
        match self.phase {
            Phase::Switching(deadline) => Some(deadline),
            _ => None,
        }
    }
}

impl Changes {
    pub fn subscribe(&self) -> watch::Receiver<Option<Change>> {
        self.state.subscribe()
    }

    pub fn switching(&self) -> Option<Change> {
        self.state.borrow().as_ref().filter(|c| c.deadline().is_some()).cloned()
    }

    pub fn defer_saved_switch(&self, chain_active: bool) {
        self.state.send_if_modified(|state| {
            let Some(change) = state.as_mut().filter(|change| change.automatic) else { return false };
            change.phase = match (chain_active, change.phase) {
                (true, Phase::Switching(_)) => Phase::Deferred,
                (false, Phase::Deferred) => Phase::Switching(Instant::now() + DRAIN_TIMEOUT),
                _ => return false,
            };
            true
        });
    }

    pub async fn wait_switch(&self) -> Change {
        let mut state = self.subscribe();
        let state = state
            .wait_for(|s| s.as_ref().is_some_and(|c| c.deadline().is_some()))
            .await
            .expect("model changes sender lives with the receiver");
        state.as_ref().unwrap().clone()
    }

    pub async fn wait_deadline(&self) -> Change {
        let mut changes = self.subscribe();
        loop {
            let pending = changes.borrow_and_update().clone();
            tokio::select! {
                biased;
                _ = changes.changed() => {}
                change = async {
                    if let Some((change, deadline)) = pending.and_then(|c| c.deadline().map(|d| (c, d))) {
                        tokio::time::sleep_until(deadline).await;
                        change
                    } else {
                        std::future::pending().await
                    }
                } => return change,
            }
        }
    }

    #[cfg(test)]
    pub fn expire_switch(&self) {
        let change = self.switching().expect("expected a switch to drain");
        self.update(change.ticket, |c| {
            c.phase = Phase::Switching(Instant::now());
            true
        });
    }

    pub fn committed(&self) -> bool {
        self.state
            .borrow()
            .as_ref()
            .is_some_and(|c| c.phase == Phase::Committed)
    }

    pub fn view(&self) -> Option<DownloadView> {
        self.state.borrow().as_ref().map(|c| DownloadView {
            id: c.model.id.clone(),
            state: match c.phase {
                Phase::Downloading => "downloading",
                Phase::Verifying => "verifying",
                Phase::Failed => "failed",
                _ => "switching",
            },
            bytes: c.bytes,
            total_bytes: c.model.total_bytes(),
            error: c.error.clone(),
        })
    }

    pub fn inventory(&self) -> Option<InstalledModel> {
        let state = self.state.borrow();
        let change = state.as_ref()?;
        let status = match change.phase {
            Phase::Downloading => ModelStatus::Downloading,
            Phase::Failed => ModelStatus::Failed,
            _ => ModelStatus::Verifying,
        };
        Some(InstalledModel {
            model: Some(change.model.reference()),
            status: status as i32,
            size_bytes: change.model.total_bytes(),
            downloaded_bytes: change.bytes,
            ..Default::default()
        })
    }

    // Local callers hold commands until their write and cancellation are both complete.
    pub fn can_cancel(&self) -> Result<bool> {
        match self.state.borrow().as_ref().map(|c| c.phase) {
            Some(Phase::Committing | Phase::Committed) => bail!("the agent is restarting to change models"),
            Some(Phase::Failed) | None => Ok(false),
            Some(_) => Ok(true),
        }
    }

    pub fn cancel(&self) {
        self.state.send_if_modified(|state| {
            if state.as_ref().is_some_and(|c| !matches!(c.phase, Phase::Failed | Phase::Committing | Phase::Committed)) {
                *state = None;
                return true;
            }
            false
        });
    }

    fn current(&self, ticket: u64) -> bool {
        self.state.borrow().as_ref().is_some_and(|c| c.ticket == ticket)
    }

    fn update(&self, ticket: u64, change: impl FnOnce(&mut Change) -> bool) -> bool {
        self.state
            .send_if_modified(|state| state.as_mut().filter(|c| c.ticket == ticket).is_some_and(change))
    }

    pub fn request(
        &self,
        live: &Arc<Live>,
        store: &Arc<Store>,
        model: &'static Model,
        reply: Option<tokio::sync::oneshot::Receiver<()>>,
        force: bool,
    ) -> Result<(bool, u64)> {
        self.request_with(live, store, model, reply, false, force, models::download_client, network::measure)
    }

    // A saved choice never skips the line check: only the host's own `use --force` does.
    pub fn request_saved(&self, live: &Arc<Live>, store: &Arc<Store>, model: &'static Model) -> Result<(bool, u64)> {
        self.request_with(live, store, model, None, true, false, models::download_client, network::measure)
    }

    // `client` and `probe` are the only ways out to the network, so tests can replace both.
    #[allow(clippy::too_many_arguments)]
    fn request_with<Fut>(
        &self, live: &Arc<Live>, store: &Arc<Store>, model: &'static Model,
        reply: Option<tokio::sync::oneshot::Receiver<()>>, automatic: bool, force: bool,
        client: impl Fn() -> Result<reqwest::Client> + Send + Sync + 'static,
        probe: impl Fn() -> Fut + Send + Sync + 'static,
    ) -> Result<(bool, u64)>
    where
        Fut: Future<Output = Bandwidth> + Send,
    {
        let (ticket, installed, missing) = self.begin_with_origin(live, store, model, automatic)?;
        // Weights already on disk need no line; only a real download is held to the standard.
        let check_line = missing > 0 && !force && live.network.enabled();
        let (live, store) = (live.clone(), store.clone());
        tokio::spawn(async move {
            // A switch of already verified weights can otherwise close the socket first.
            if let Some(reply) = reply {
                let _ = reply.await;
            }
            prepare(live, store, ticket, model, client, check_line, probe).await;
        });
        Ok((installed, missing))
    }

    #[cfg(test)]
    fn begin(&self, live: &Live, store: &Store, model: &'static Model) -> Result<(u64, bool, u64)> {
        self.begin_with_origin(live, store, model, false)
    }

    fn begin_with_origin(&self, live: &Live, store: &Store, model: &'static Model, automatic: bool) -> Result<(u64, bool, u64)> {
        let mut missing = model.total_bytes();
        let plan = (|| -> Result<bool> {
            let Some(bytes) = store.download_size(model)? else {
                missing = 0;
                return Ok(true);
            };
            missing = bytes;
            store.check_download_space(missing, live.disk_reservations.reserved_for_standard())?;
            Ok(false)
        })();
        let ticket = self.next.fetch_add(1, Ordering::Relaxed);
        let change = Change {
            ticket,
            automatic,
            model,
            bytes: model.total_bytes() - missing,
            phase: if plan.is_err() {
                Phase::Failed
            } else if missing == 0 {
                Phase::Verifying
            } else {
                Phase::Downloading
            },
            error: plan.as_ref().err().map(|err| format!("{err:#}")),
        };
        ensure!(
            self.state.send_if_modified(|state| {
                if state
                    .as_ref()
                    .is_some_and(|c| matches!(c.phase, Phase::Committing | Phase::Committed))
                {
                    return false;
                }
                *state = Some(change);
                true
            }),
            "the agent is restarting to change models"
        );
        live.notify();
        Ok((ticket, plan?, missing))
    }

    pub async fn claim(&self, change: &Change) -> bool {
        let _lock = self.commands.lock().await;
        self.update(change.ticket, |state| {
            if state.deadline().is_none() {
                return false;
            }
            state.phase = Phase::Committing;
            true
        })
    }

    pub async fn commit(&self, change: Change, store: Arc<Store>, contribution: &Contribution) -> bool {
        let revision = Some(contribution.preference().revision);
        let result = tokio::task::spawn_blocking(move || store.save_active(change.model, revision))
            .await
            .unwrap_or_else(|err| Err(err.into()));
        match result {
            Ok(()) => {
                self.update(change.ticket, |c| {
                    c.phase = Phase::Committed;
                    true
                });
                true
            }
            Err(err) => {
                self.fail(change.ticket, err);
                false
            }
        }
    }

    fn fail(&self, ticket: u64, err: anyhow::Error) -> bool {
        self.update(ticket, |c| {
            tracing::warn!(model = %c.model.id, error = %format_args!("{err:#}"), "model change failed");
            c.phase = Phase::Failed;
            c.error = Some(format!("{err:#}"));
            true
        })
    }
}

// Why the host's line cannot take a big download, or None when it can or when we cannot tell.
// A saved reading that already fails the standard is enough; otherwise a missing or stale
// bandwidth measurement is taken now. A measurement that fails or is rate limited never blocks.
async fn line_below_standard<Fut: Future<Output = Bandwidth>>(live: &Live, probe: impl Fn() -> Fut) -> Option<String> {
    let now = network::unix_seconds();
    if let Some(reason) = live.network.reading().and_then(|reading| reading.below_standard(now)) {
        return Some(reason);
    }
    if live.network.fresh_bandwidth(now).is_some() {
        return None;
    }
    live.network.record_bandwidth(probe().await, network::unix_seconds());
    live.network.reading()?.below_standard(network::unix_seconds())
}

async fn prepare<Fut: Future<Output = Bandwidth>>(
    live: Arc<Live>,
    store: Arc<Store>,
    ticket: u64,
    model: &'static Model,
    client: impl Fn() -> Result<reqwest::Client>,
    check_line: bool,
    probe: impl Fn() -> Fut,
) {
    if check_line {
        // Stop here, before any request to the model server and before any file is reserved or written.
        let mut state = live.changes.subscribe();
        let reason = tokio::select! {
            _ = state.wait_for(|s| s.as_ref().is_none_or(|c| c.ticket != ticket)) => return,
            reason = line_below_standard(&live, probe) => reason,
        };
        if let Some(reason) = reason {
            if live.changes.fail(ticket, anyhow!(reason)) {
                live.notify();
            }
            return;
        }
    }
    // Wait for the previous worker to close its file before inspecting the partial again.
    let _worker = store.worker.lock().await;
    let mut state = live.changes.subscribe();
    let mut retry = 0;
    let result = loop {
        if !live.changes.current(ticket) {
            return;
        }
        let result = fetch_weights(&live, &store, ticket, model, &client).await;
        let Err(err) = &result else { break result };
        if !err.is::<RetryDownload>() {
            break result;
        }
        let delay = RETRY_SECONDS[retry];
        retry = (retry + 1).min(RETRY_SECONDS.len() - 1);
        if !live.changes.update(ticket, |c| {
            c.error = Some(format!("retrying in {delay} s: {err:#}"));
            true
        }) {
            return;
        }
        tracing::warn!(model = %model.id, error = %format_args!("{err:#}"), retry_in_seconds = delay, "will retry model download");
        live.notify();
        tokio::select! {
            _ = state.wait_for(|s| s.as_ref().is_none_or(|c| c.ticket != ticket)) => return,
            _ = tokio::time::sleep(Duration::from_secs(delay)) => {}
        }
    };
    let changed = match result {
        Ok(()) => live.changes.update(ticket, |c| {
            c.bytes = model.total_bytes();
            c.error = None;
            c.phase = Phase::Switching(Instant::now() + DRAIN_TIMEOUT);
            true
        }),
        Err(err) => live.changes.fail(ticket, err),
    };
    if changed {
        live.notify();
    }
}

async fn fetch_weights(
    live: &Arc<Live>,
    store: &Arc<Store>,
    ticket: u64,
    model: &'static Model,
    client: &impl Fn() -> Result<reqwest::Client>,
) -> Result<()> {
    // Files that already verify stay as they are; the others are downloaded to their partials.
    let pending = {
        let (live, store) = (live.clone(), store.clone());
        tokio::task::spawn_blocking(move || {
            let current = || live.changes.current(ticket);
            let pending: Vec<&'static ModelFile> =
                model.files.iter().filter(|file| store.verify_file(file, &current).is_err()).collect();
            ensure!(current(), "model request replaced");
            Ok::<_, anyhow::Error>(pending)
        })
        .await??
    };
    if pending.is_empty() {
        return Ok(());
    }
    let mut missing = 0;
    for file in &pending {
        missing += store.missing_bytes(file)?;
    }
    let mut reservation = store.reserve_download_space(missing, &live.disk_reservations)?;
    let mut done = model.total_bytes() - pending.iter().map(|file| file.bytes).sum::<u64>();
    for file in &pending {
        fetch_file(live, store, ticket, file, done, client, &mut reservation).await?;
        done += file.bytes;
    }
    // Every file is verified: install them together, so an interruption leaves no half-installed set.
    let (live, store) = (live.clone(), store.clone());
    tokio::task::spawn_blocking(move || store.promote_checked(&pending, || live.changes.current(ticket))).await?
}

async fn fetch_file(
    live: &Arc<Live>,
    store: &Arc<Store>,
    ticket: u64,
    file: &'static ModelFile,
    done: u64,
    client: &impl Fn() -> Result<reqwest::Client>,
    reservation: &mut crate::custom_cache::ReservationGuard,
) -> Result<()> {
    let mut state = live.changes.subscribe();
    let replaced = state.wait_for(|s| s.as_ref().is_none_or(|c| c.ticket != ticket));
    tokio::pin!(replaced);
    ensure!(live.changes.current(ticket), "model request replaced");
    let mut part = tokio::fs::File::from_std(models::open_file(&store.file_partial(file), true)?);
    let mut offset = part.metadata().await?.len();
    if offset > file.bytes {
        part.set_len(0).await?;
        offset = 0;
    }
    if offset < file.bytes {
        report(live, ticket, Phase::Downloading, done + offset);
        let client = client()?;
        let url = reqwest::Url::parse(&file.url)?;
        ensure!(models::allowed_url(&url), "model URL not allowed");
        let mut request = client.get(url).header(header::ACCEPT_ENCODING, "identity");
        if offset > 0 {
            request = request.header(header::RANGE, format!("bytes={offset}-"));
        }
        let mut response = tokio::select! {
            biased;
            _ = &mut replaced => bail!("model request replaced"),
            response = tokio::time::timeout(DOWNLOAD_STALL_TIMEOUT, request.send()) => {
                response.context("wait for model response headers")
                    .context(RetryDownload)?
                    .map_err(|err| request_error(err, "request model weights"))?
            }
        };
        let start = response_start(response.status(), response.headers(), offset, file.bytes)?;
        let reclaimed_prefix = if start == 0 { offset } else { 0 };
        let mut reclaimed = None;
        if start == 0 && offset > 0 {
            // A server can ignore Range. The old prefix is no longer part of this response.
            part.set_len(0).await?;
            reclaimed = Some(store.reserve_download_space(offset, &live.disk_reservations)?);
            offset = 0;
            report(live, ticket, Phase::Downloading, done);
        }
        part.seek(SeekFrom::Start(start)).await?;
        let stalled = tokio::time::sleep(DOWNLOAD_STALL_TIMEOUT);
        tokio::pin!(stalled);
        loop {
            let chunk = tokio::select! {
                biased;
                _ = &mut replaced => bail!("model request replaced"),
                _ = &mut stalled => {
                    return Err(anyhow::anyhow!("no model weight bytes received for {} s", DOWNLOAD_STALL_TIMEOUT.as_secs())
                        .context(RetryDownload));
                }
                chunk = response.chunk() => chunk.map_err(|err| request_error(err, "read model weights"))?,
            };
            let Some(chunk) = chunk else { break };
            if chunk.is_empty() {
                continue;
            }
            let next = offset.saturating_add(chunk.len() as u64);
            ensure!(next <= file.bytes, "model response exceeds the expected size");
            part.write_all(&chunk).await.context("write model partial")?;
            // Complete the write before exposing its size or handing the file to another worker.
            part.flush().await?;
            let written = chunk.len() as u64;
            let rewrote = reclaimed_prefix.saturating_sub(offset).min(written);
            if let Some(reclaimed) = &mut reclaimed {
                reclaimed.shrink_by(rewrote);
            }
            reservation.shrink_by(written - rewrote);
            offset = next;
            report(live, ticket, Phase::Downloading, done + offset);
            stalled.as_mut().reset(Instant::now() + DOWNLOAD_STALL_TIMEOUT);
        }
        drop(reclaimed);
    }
    if offset != file.bytes {
        return Err(anyhow::anyhow!("incomplete model download ({offset}/{} bytes)", file.bytes).context(RetryDownload));
    }
    part.sync_all().await?;
    drop(part);
    report(live, ticket, Phase::Verifying, done + offset);
    let (live, store) = (live.clone(), store.clone());
    tokio::task::spawn_blocking(move || store.check_partial(file, || live.changes.current(ticket))).await?
}

fn request_error(err: reqwest::Error, action: &'static str) -> anyhow::Error {
    let transport = err.is_timeout() || err.is_request() || err.is_body() || err.is_decode() || err.is_connect();
    let err = anyhow::Error::new(err.without_url()).context(action);
    let tls = err.chain().any(|cause| {
        cause.is::<rustls::Error>() || cause.downcast_ref::<std::io::Error>()
            .and_then(std::io::Error::get_ref).is_some_and(|err| err.is::<rustls::Error>())
    });
    if transport && !tls {
        err.context(RetryDownload)
    } else {
        err
    }
}

fn report(live: &Live, ticket: u64, phase: Phase, bytes: u64) {
    // Wake the network and status followers at coarse intervals during a fast transfer.
    let changed = live.changes.update(ticket, |c| {
        let changed = c.error.take().is_some() || c.phase != phase || c.bytes >> 24 != bytes >> 24 || bytes == c.model.total_bytes();
        c.bytes = bytes;
        c.phase = phase;
        changed
    });
    if changed {
        live.notify();
    }
}

fn response_start(status: StatusCode, headers: &header::HeaderMap, offset: u64, total: u64) -> Result<u64> {
    let start = match status {
        StatusCode::OK => 0,
        StatusCode::PARTIAL_CONTENT if offset > 0 && offset < total => {
            let expected = format!("bytes {offset}-{}/{total}", total - 1);
            ensure!(
                headers.get(header::CONTENT_RANGE).and_then(|v| v.to_str().ok()) == Some(&expected),
                "invalid Content-Range for the model download"
            );
            offset
        }
        StatusCode::RANGE_NOT_SATISFIABLE if offset == total => return Ok(total),
        _ => {
            let err = anyhow::anyhow!("unexpected model download HTTP status {status}");
            return Err(if status.is_server_error() || matches!(status, StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_MANY_REQUESTS) {
                err.context(RetryDownload)
            } else {
                err
            });
        }
    };
    if let Some(encoding) = headers.get(header::CONTENT_ENCODING) {
        ensure!(encoding == "identity", "unexpected content encoding for model weights");
    }
    if let Some(length) = headers.get(header::CONTENT_LENGTH) {
        let length: u64 = length.to_str()?.parse()?;
        ensure!(length == total - start, "incorrect model response length");
    }
    Ok(start)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::models::tests::{fixture_model, fixture_store};
    use std::fs;
    use tokio::{
        io::{AsyncBufReadExt, AsyncReadExt, BufReader},
        net::TcpListener,
        task::JoinHandle,
        time::timeout,
    };

    const WEIGHTS: &[u8] = b"abcdefgh";

    async fn https_fixture(
        replies: &[&'static str],
        stall_first: bool,
    ) -> (reqwest::Client, String, watch::Receiver<String>, JoinHandle<()>) {
        let (client, base, received, _, task) = https_server(replies, stall_first).await;
        (client, format!("{base}/weights"), received, task)
    }

    // Serves one reply per connection, in order, and logs every request head.
    async fn https_server(
        replies: &[&'static str],
        stall_first: bool,
    ) -> (reqwest::Client, String, watch::Receiver<String>, Arc<std::sync::Mutex<Vec<String>>>, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let cert = rcgen::generate_simple_self_signed(vec!["huggingface.co".into()]).unwrap();
        let key = rustls::pki_types::PrivatePkcs8KeyDer::from(cert.signing_key.serialize_der());
        let tls = rustls::ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert.cert.der().clone()], key.into())
            .unwrap();
        let mut roots = rustls::RootCertStore::empty();
        roots.add(cert.cert.der().clone()).unwrap();
        let client = models::download_client_builder(roots)
            .unwrap()
            .no_proxy()
            .resolve("huggingface.co", addr)
            .build()
            .unwrap();
        let (headers, received) = watch::channel(String::new());
        let replies = replies.to_vec();
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let requests = log.clone();
        let task = tokio::spawn(async move {
            let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(tls));
            for (index, reply) in replies.into_iter().enumerate() {
                let (stream, _) = listener.accept().await.unwrap();
                let mut stream = BufReader::new(acceptor.accept(stream).await.unwrap());
                let mut request = String::new();
                loop {
                    let end = request.len();
                    if stream.read_line(&mut request).await.unwrap() == 0 || &request[end..] == "\r\n" {
                        break;
                    }
                }
                log.lock().unwrap().push(request.to_ascii_lowercase());
                headers.send_replace(request);
                stream.get_mut().write_all(reply.as_bytes()).await.unwrap();
                stream.get_mut().flush().await.unwrap();
                if stall_first && index == 0 {
                    // Keep the response open until the client gives up on it.
                    let read = stream.read(&mut [0]).await;
                    assert!(matches!(read, Ok(0) | Err(_)), "expected the client to close: {read:?}");
                    continue;
                }
                stream.get_mut().shutdown().await.unwrap();
            }
        });
        (
            client,
            format!("https://huggingface.co:{}", addr.port()),
            received,
            requests,
            task,
        )
    }

    async fn download(
        name: &str,
        prefix: &[u8],
        response: &'static str,
    ) -> (Arc<Live>, Arc<Store>, &'static Model, String) {
        let (client, url, received, server) = https_fixture(&[response], false).await;
        let mut model = fixture_model(name, WEIGHTS);
        model.files[0].url = url;
        let model = Box::leak(Box::new(model));
        let store = fixture_store(name);
        fs::write(store.file_partial(model.primary_file()), prefix).unwrap();
        let live = Live::new();
        let (ticket, _, _) = live.changes.begin(&live, &store, model).unwrap();
        timeout(
            Duration::from_secs(5),
            prepare(live.clone(), store.clone(), ticket, model, || Ok(client.clone()), false, no_probe()),
        )
        .await
        .unwrap();
        server.await.unwrap();
        let request = received.borrow().to_ascii_lowercase();
        (live, store, model, request)
    }

    #[tokio::test(start_paused = true)]
    async fn saved_switch_deadline_restarts_after_the_chain_releases() {
        let store = models::tests::fixture_store("saved-switch-deferral");
        let model = models::find("qwen4-35b-a3b", None).unwrap();
        models::tests::cached_weights(&store, model);
        let live = Live::new();
        live.changes.request_saved(&live, &store, model).unwrap();
        assert!(live.changes.wait_switch().await.automatic());
        live.changes.defer_saved_switch(true);
        tokio::time::advance(DRAIN_TIMEOUT * 2).await;
        assert!(live.changes.switching().is_none());
        live.changes.defer_saved_switch(false);
        let resumed = live.changes.switching().unwrap();
        assert_eq!(resumed.deadline().unwrap(), Instant::now() + DRAIN_TIMEOUT);
    }

    #[tokio::test]
    async fn resumed_download_checks_range_and_hash_before_installing() {
        let (live, store, model, request) = download("https-resume", b"abc",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 3-7/8\r\nContent-Length: 5\r\nConnection: close\r\n\r\ndefgh").await;
        assert!(request.contains("range: bytes=3-\r\n"));
        assert!(live.changes.switching().is_some());
        assert_eq!(fs::read(store.file_path(model.primary_file())).unwrap(), WEIGHTS);
        assert!(!store.file_partial(model.primary_file()).exists());
    }

    #[tokio::test]
    async fn interrupted_download_retries_from_the_saved_offset() {
        let (client, url, received, server) = https_fixture(&[
            "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nabc",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 3-7/8\r\nContent-Length: 5\r\nConnection: close\r\n\r\ndefgh",
        ], false).await;
        let mut model = fixture_model("retry", WEIGHTS);
        model.files[0].url = url;
        let model = Box::leak(Box::new(model));
        let store = fixture_store("https-retry");
        let live = Live::new();
        let mut state = live.changes.subscribe();
        let (ticket, _, _) = live.changes.begin(&live, &store, model).unwrap();
        let worker = tokio::spawn(prepare(live.clone(), store.clone(), ticket, model, move || Ok(client.clone()), false, no_probe()));
        timeout(Duration::from_secs(5), state.wait_for(|state| {
            state.as_ref().is_some_and(|change| change.error.is_some())
        })).await.unwrap().unwrap();
        let status = live.changes.view().unwrap();
        assert_eq!(status.state, "downloading");
        assert!(status.error.unwrap().contains("retrying in 10 s"));
        assert_eq!(fs::read(store.file_partial(model.primary_file())).unwrap(), b"abc");

        timeout(Duration::from_secs(15), worker).await.unwrap().unwrap();
        server.await.unwrap();
        assert!(received.borrow().to_ascii_lowercase().contains("range: bytes=3-\r\n"));
        assert!(live.changes.switching().is_some());
        assert!(live.changes.view().unwrap().error.is_none());
        assert_eq!(fs::read(store.file_path(model.primary_file())).unwrap(), WEIGHTS);
        assert!(!store.file_partial(model.primary_file()).exists());
    }

    #[tokio::test]
    async fn stalled_download_retries_from_the_saved_offset() {
        let (client, url, received, server) = https_fixture(&[
            "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nabc",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 3-7/8\r\nContent-Length: 5\r\nConnection: close\r\n\r\ndefgh",
        ], true).await;
        let mut model = fixture_model("stall", WEIGHTS);
        model.files[0].url = url;
        let model = Box::leak(Box::new(model));
        let store = fixture_store("https-stall");
        let live = Live::new();
        let mut state = live.changes.subscribe();
        let (ticket, _, _) = live.changes.begin(&live, &store, model).unwrap();
        let worker = tokio::spawn(prepare(live.clone(), store.clone(), ticket, model, move || Ok(client.clone()), false, no_probe()));
        timeout(Duration::from_secs(5), async {
            while live.changes.view().unwrap().bytes < 3 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }).await.unwrap();

        // Advance the clock only while the client is waiting for data or its next attempt.
        tokio::time::pause();
        timeout(DOWNLOAD_STALL_TIMEOUT + Duration::from_secs(1), state.wait_for(|state| {
            state.as_ref().is_some_and(|change| change.error.is_some())
        })).await.unwrap().unwrap();
        let status = live.changes.view().unwrap();
        assert_eq!(status.state, "downloading");
        let error = status.error.unwrap();
        assert!(error.contains("retrying in 10 s"));
        assert!(error.contains("no model weight bytes received for 60 s"));
        assert_eq!(fs::read(store.file_partial(model.primary_file())).unwrap(), b"abc");

        tokio::time::advance(Duration::from_secs(RETRY_SECONDS[0])).await;
        tokio::time::resume();
        timeout(Duration::from_secs(5), worker).await.unwrap().unwrap();
        server.await.unwrap();
        assert!(received.borrow().to_ascii_lowercase().contains("range: bytes=3-\r\n"));
        assert!(live.changes.switching().is_some());
        assert_eq!(fs::read(store.file_path(model.primary_file())).unwrap(), WEIGHTS);
        assert!(!store.file_partial(model.primary_file()).exists());
    }

    #[tokio::test]
    async fn incorrect_partial_response_keeps_the_original_prefix() {
        let (live, store, model, _) = download("https-wrong-range", b"abc",
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 2-7/8\r\nContent-Length: 5\r\nConnection: close\r\n\r\ndefgh").await;
        let status = live.changes.view().unwrap();
        assert_eq!(status.state, "failed");
        assert!(status.error.unwrap().contains("Content-Range"));
        assert_eq!(fs::read(store.file_partial(model.primary_file())).unwrap(), b"abc");
        assert!(!store.file_path(model.primary_file()).exists());
    }

    #[tokio::test]
    async fn full_response_replaces_a_partial_when_the_server_ignores_range() {
        let (live, store, model, request) = download(
            "https-full",
            b"xxx",
            "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nabcdefgh",
        )
        .await;
        assert!(request.contains("range: bytes=3-\r\n"));
        assert!(live.changes.switching().is_some());
        assert_eq!(fs::read(store.file_path(model.primary_file())).unwrap(), WEIGHTS);
    }

    #[tokio::test]
    async fn corrupt_download_is_removed_and_reported() {
        let (live, store, model, _) = download(
            "https-corrupt",
            b"",
            "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\n12345678",
        )
        .await;
        let status = live.changes.view().unwrap();
        assert_eq!(status.state, "failed");
        assert!(status.error.unwrap().contains("SHA-256 mismatch"));
        assert!(!store.file_partial(model.primary_file()).exists());
        assert!(!store.file_path(model.primary_file()).exists());
    }

    #[tokio::test]
    async fn rejects_redirect_to_another_host() {
        let (live, store, model, _) = download("https-bad-redirect", b"abc",
            "HTTP/1.1 302 Found\r\nLocation: https://huggingface.co.invalid/weights\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
        let status = live.changes.view().unwrap();
        assert_eq!(status.state, "failed");
        assert!(status.error.unwrap().contains("model redirect not allowed"));
        assert_eq!(fs::read(store.file_partial(model.primary_file())).unwrap(), b"abc");
    }

    #[test]
    fn redirects_require_https_and_a_weight_host() {
        for url in [
            "https://huggingface.co/x",
            "https://hub.huggingface.co/x",
            "https://cdn.x.hf.co/x",
        ] {
            assert!(models::allowed_url(&reqwest::Url::parse(url).unwrap()), "{url}");
        }
        for url in [
            "http://huggingface.co/x",
            "https://hf.co/x",
            "https://evil-huggingface.co/x",
            "https://huggingface.co.evil/x",
        ] {
            assert!(!models::allowed_url(&reqwest::Url::parse(url).unwrap()), "{url}");
        }
    }

    #[tokio::test]
    async fn response_cannot_append_more_than_the_manifest_size() {
        let (live, store, model, _) = download("https-oversize", b"",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n8\r\nabcdefgh\r\n1\r\ni\r\n0\r\n\r\n").await;
        assert_eq!(live.changes.view().unwrap().state, "failed");
        assert_eq!(fs::read(store.file_partial(model.primary_file())).unwrap(), WEIGHTS);
        assert!(!store.file_path(model.primary_file()).exists());
    }

    #[tokio::test]
    async fn full_partial_is_verified_without_network() {
        let headers = header::HeaderMap::new();
        let status = StatusCode::RANGE_NOT_SATISFIABLE;
        assert_eq!(response_start(status, &headers, 8, 8).unwrap(), 8);
        assert!(response_start(status, &headers, 7, 8).is_err());

        let store = fixture_store("full-partial");
        let model = Box::leak(Box::new(fixture_model("full", WEIGHTS)));
        fs::write(store.file_partial(model.primary_file()), WEIGHTS).unwrap();
        let live = Live::new();
        let (ticket, _, missing) = live.changes.begin(&live, &store, model).unwrap();
        assert_eq!(missing, 0);
        prepare(live.clone(), store.clone(), ticket, model, || {
            panic!("full partial contacted the network")
        }, false, no_probe())
        .await;
        assert!(live.changes.switching().is_some());
        assert_eq!(fs::read(store.file_path(model.primary_file())).unwrap(), WEIGHTS);
    }

    #[tokio::test]
    async fn rejected_final_weights_can_be_downloaded_and_replaced() {
        use std::os::unix::fs::symlink;

        for is_link in [false, true] {
            let name = if is_link { "replace-symlink" } else { "replace-bad-weights" };
            let store = fixture_store(name);
            let (client, url, _, server) = https_fixture(
                &["HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nabcdefgh"],
                false,
            ).await;
            let mut model = fixture_model(name, WEIGHTS);
            model.files[0].url = url;
            let model = Box::leak(Box::new(model));
            let path = store.file_path(model.primary_file());
            let target = path.with_extension("target");
            if is_link {
                fs::write(&target, b"original").unwrap();
                symlink(&target, &path).unwrap();
            } else {
                fs::write(&path, b"bad-file").unwrap();
            }
            assert!(store.verify(model, || true).is_err());
            let live = Live::new();
            let (ticket, installed, missing) = live.changes.begin(&live, &store, model).unwrap();
            assert_eq!((installed, missing), (false, model.total_bytes()));
            timeout(Duration::from_secs(5), prepare(live.clone(), store.clone(), ticket, model, || Ok(client.clone()), false, no_probe())).await.unwrap();
            assert!(live.changes.switching().is_some());
            assert!(fs::symlink_metadata(&path).unwrap().is_file());
            assert_eq!(fs::read(path).unwrap(), WEIGHTS);
            if is_link {
                assert_eq!(fs::read(target).unwrap(), b"original");
            }
            server.await.unwrap();
        }
    }

    #[tokio::test]
    async fn a_new_use_stops_an_active_transfer_and_keeps_its_partial() {
        let (client, url, _, server) = https_fixture(
            &["HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nabc"],
            true,
        )
        .await;
        let mut first = fixture_model("first", WEIGHTS);
        first.files[0].url = url;
        let first = Box::leak(Box::new(first));
        let second = Box::leak(Box::new(fixture_model("second", WEIGHTS)));
        let store = fixture_store("replace-transfer");
        let live = Live::new();
        let (ticket, _, _) = live.changes.begin(&live, &store, first).unwrap();
        let old_worker = tokio::spawn(prepare(live.clone(), store.clone(), ticket, first, move || Ok(client.clone()), false, no_probe()));
        timeout(Duration::from_secs(5), async {
            while fs::metadata(store.file_partial(first.primary_file())).map_or(0, |m| m.len()) < 3 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();

        fs::write(store.file_path(second.primary_file()), WEIGHTS).unwrap();
        assert_eq!(live.changes.request(&live, &store, second, None, false).unwrap(), (true, 0));
        let ready = timeout(Duration::from_secs(5), live.changes.wait_switch())
            .await
            .unwrap();
        assert_eq!(ready.model.id, "second");
        old_worker.await.unwrap();
        assert_eq!(fs::read(store.file_partial(first.primary_file())).unwrap(), b"abc");
        assert!(!store.file_path(first.primary_file()).exists());
        assert!(!live.changes.committed());
        server.abort();
    }

    const PARTS: [&[u8]; 3] = [b"trunk-bytes", b"head-shard", b"tail-mtp"];

    fn reply(body: &'static str, range: Option<(usize, usize)>) -> String {
        match range {
            None => format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()),
            Some((start, size)) => format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{size}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                size - 1,
                body.len()
            ),
        }
    }

    // Three files served at `/<prefix>0`, `/<prefix>1`, `/<prefix>2` of `base`.
    fn three_files(name: &str, base: &str, prefix: &str) -> Model {
        let mut model = fixture_model(&format!("{name}-0"), PARTS[0]);
        for (i, part) in PARTS.iter().enumerate().skip(1) {
            let mut file = fixture_model(&format!("{name}-{i}"), part).files.remove(0);
            file.role = models::FileRole::HeadShard;
            model.files.push(file);
        }
        for (i, file) in model.files.iter_mut().enumerate() {
            file.url = format!("{base}/{prefix}{i}");
        }
        model
    }

    async fn run(live: &Arc<Live>, store: &Arc<Store>, model: &'static Model, client: reqwest::Client) {
        let (ticket, _, _) = live.changes.begin(live, store, model).unwrap();
        timeout(Duration::from_secs(5), prepare(live.clone(), store.clone(), ticket, model, move || Ok(client.clone()), false, no_probe()))
            .await
            .unwrap();
    }

    // The commit point: written only once every file is installed.
    fn active_file(store: &Store) -> std::path::PathBuf {
        store.file_path(&fixture_model("x", b"x").files[0]).parent().unwrap().parent().unwrap().join("active-model.json")
    }

    fn no_network() -> impl Fn() -> Result<reqwest::Client> {
        || panic!("the network was contacted")
    }

    // Tests that do not exercise the line check never measure it.
    fn no_probe() -> impl Fn() -> std::future::Ready<Bandwidth> {
        || panic!("the line was measured")
    }

    fn leak(reply: String) -> &'static str {
        Box::leak(reply.into_boxed_str())
    }

    #[tokio::test]
    async fn multi_file_download_resumes_the_second_file_and_keeps_the_verified_first() {
        let second = leak(reply("shard", Some((5, 10))));
        let third = leak(reply("tail-mtp", None));
        let (client, base, _, requests, server) = https_server(&[second, third], false).await;
        let model = Box::leak(Box::new(three_files("multi-resume", &base, "f")));
        let store = fixture_store("multi-resume");
        fs::write(store.file_path(&model.files[0]), PARTS[0]).unwrap();
        fs::write(store.file_partial(&model.files[1]), &PARTS[1][..5]).unwrap();
        let live = Live::new();
        let (_, installed, missing) = live.changes.begin(&live, &store, model).unwrap();
        assert!(!installed);
        assert_eq!(missing, 5 + PARTS[2].len() as u64);
        assert_eq!(live.changes.view().unwrap().bytes, (PARTS[0].len() + 5) as u64);
        let mut seen = vec![live.changes.view().unwrap().bytes];
        let mut state = live.changes.subscribe();
        let watcher = tokio::spawn(async move {
            while state.changed().await.is_ok() {
                if let Some(c) = state.borrow_and_update().as_ref() {
                    seen.push(c.bytes);
                }
            }
            seen
        });
        run(&live, &store, model, client).await;
        server.await.unwrap();
        let requests = requests.lock().unwrap().clone();
        assert_eq!(requests.len(), 2);
        assert!(requests[0].starts_with("get /f1 ") && requests[0].contains("range: bytes=5-\r\n"));
        assert!(requests[1].starts_with("get /f2 ") && !requests[1].contains("range:"));
        assert!(live.changes.switching().is_some());
        for (file, part) in model.files.iter().zip(PARTS) {
            assert_eq!(fs::read(store.file_path(file)).unwrap(), part);
            assert!(!store.file_partial(file).exists());
        }
        assert_eq!(live.changes.view().unwrap().bytes, model.total_bytes());
        drop(live);
        let seen = watcher.await.unwrap();
        assert!(seen.windows(2).all(|w| w[0] <= w[1]), "progress went backwards: {seen:?}");
        // Nothing is active until the commit.
        assert!(!active_file(&store).exists());
        store.save_active(model, None).unwrap();
        assert!(active_file(&store).exists());
    }

    #[tokio::test]
    async fn corrupt_third_file_is_downloaded_again_without_losing_the_others() {
        let first = leak(reply("trunk-bytes", None));
        let second = leak(reply("head-shard", None));
        let bad = leak(reply("tail-XXX", None));
        let (client, base, _, requests, server) = https_server(&[first, second, bad], false).await;
        let model = Box::leak(Box::new(three_files("multi-corrupt", &base, "f")));
        let store = fixture_store("multi-corrupt");
        let live = Live::new();
        run(&live, &store, model, client).await;
        server.await.unwrap();
        let status = live.changes.view().unwrap();
        assert_eq!(status.state, "failed");
        assert!(status.error.unwrap().contains("SHA-256 mismatch"));
        assert_eq!(requests.lock().unwrap().len(), 3);
        // Nothing was installed; the verified partials survive and the corrupt one is gone.
        assert!(!store.installed(model).unwrap());
        for file in &model.files {
            assert!(!store.file_path(file).exists());
        }
        assert_eq!(fs::read(store.file_partial(&model.files[0])).unwrap(), PARTS[0]);
        assert_eq!(fs::read(store.file_partial(&model.files[1])).unwrap(), PARTS[1]);
        assert!(!store.file_partial(&model.files[2]).exists());
        assert!(!active_file(&store).exists());

        let third = leak(reply("tail-mtp", None));
        let (client, base, _, requests, server) = https_server(&[third], false).await;
        // Same files, the server now lives at a new port.
        let retry = Box::leak(Box::new(three_files("multi-corrupt", &base, "g")));
        let live = Live::new();
        run(&live, &store, retry, client).await;
        server.await.unwrap();
        let requests = requests.lock().unwrap().clone();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].starts_with("get /g2 "));
        assert!(live.changes.switching().is_some());
        assert!(store.installed(retry).unwrap());
    }

    #[test]
    fn repeat_use_ignores_only_the_standard_reservation_it_replaces() {
        let store = fixture_store("repeat-use-reservations");
        let available = store.free_disk_space().unwrap();
        let size = available - (768 << 20);
        assert!(available > size + (512 << 20) && available < size * 2);
        let mut model = fixture_model("repeat-use-reservations", WEIGHTS);
        model.files[0].bytes = size;
        let model = Box::leak(Box::new(model));
        let live = Live::new();
        let (first, _, _) = live.changes.begin(&live, &store, model).unwrap();
        let standard = store
            .reserve_download_space(size, &live.disk_reservations)
            .unwrap();
        let (replacement, installed, missing) = live.changes.begin(&live, &store, model).unwrap();
        assert_ne!(replacement, first);
        assert!(!installed);
        assert_eq!(missing, size);
        assert_eq!(live.changes.view().unwrap().state, "downloading");
        drop(standard);

        let _custom = live
            .disk_reservations
            .reserve_custom(384 << 20, || Ok(available))
            .unwrap()
            .unwrap();
        assert!(live.changes.begin(&live, &store, model).is_err());
        assert_eq!(live.changes.view().unwrap().state, "failed");
    }

    #[tokio::test]
    async fn repeated_use_replaces_an_inflight_download_with_tight_disk_space() {
        let store = fixture_store("repeat-use-tight-space");
        let available = store.free_disk_space().unwrap();
        let size = available - (768 << 20);
        assert!(available > size + (512 << 20) && available < size * 2);
        let full = leak(format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {size}\r\nConnection: close\r\n\r\na"
        ));
        let partial = leak(format!("HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes 1-{}/{size}\r\nConnection: close\r\n\r\nb", size - 1, size - 1));
        let (client, base, mut received, _, server) = https_server(&[full, partial], true).await;
        let mut model = fixture_model("repeat-use-tight-space", WEIGHTS);
        model.files[0].bytes = size;
        model.files[0].url = format!("{base}/weights");
        let model = Box::leak(Box::new(model));
        let live = Live::new();
        let (first, _, _) = live.changes.begin(&live, &store, model).unwrap();
        let worker = tokio::spawn(prepare(live.clone(), store.clone(), first, model, {
            let client = client.clone();
            move || Ok(client.clone())
        }, false, no_probe()));
        timeout(Duration::from_secs(5), async {
            while live.changes.view().unwrap().bytes != 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(live.disk_reservations.reserved_bytes(), size - 1);
        let (replacement, installed, missing) = live.changes.begin(&live, &store, model).unwrap();
        assert!(!installed && replacement != first);
        assert_eq!(missing, size - 1);
        assert_eq!(live.changes.view().unwrap().state, "downloading");
        let replacement_worker = tokio::spawn(prepare(
            live.clone(),
            store.clone(),
            replacement,
            model,
            move || Ok(client.clone()),
            false,
            no_probe(),
        ));
        timeout(
            Duration::from_secs(5),
            received.wait_for(|request| request.to_ascii_lowercase().contains("range: bytes=1-")),
        )
        .await
        .unwrap()
        .unwrap();
        timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
        live.changes.cancel();
        worker.await.unwrap();
        replacement_worker.await.unwrap();
        assert_eq!(live.disk_reservations.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn space_is_checked_on_the_residual_of_all_files() {
        let store = fixture_store("multi-space");
        let fs_stat = rustix::fs::statvfs(store.file_path(&fixture_model("x", b"x").files[0]).parent().unwrap()).unwrap();
        let available = fs_stat.f_bavail.saturating_mul(fs_stat.f_frsize);
        // Each file fits alone, both together do not.
        let size = available / 2 + 1;
        let mut model = three_files("multi-space", "https://huggingface.co", "f");
        model.files.truncate(2);
        model.files.iter_mut().for_each(|f| f.bytes = size);
        let model = Box::leak(Box::new(model));
        let live = Live::new();
        let err = live.changes.begin(&live, &store, model).unwrap_err();
        assert!(err.to_string().contains("insufficient free disk space"), "{err:#}");
        assert_eq!(live.changes.view().unwrap().state, "failed");
        let ticket = live.changes.state.borrow().as_ref().unwrap().ticket;
        let err = fetch_weights(&live, &store, ticket, model, &no_network()).await.unwrap_err();
        assert!(err.to_string().contains("insufficient free disk space"), "{err:#}");
        assert!(!store.file_partial(&model.files[0]).exists());
    }

    #[tokio::test]
    async fn replacing_the_request_during_the_second_file_installs_nothing() {
        let first = leak(reply("trunk-bytes", None));
        let second = "HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\nhead";
        let (client, base, _, requests, server) = https_server(&[first, second], false).await;
        let model = Box::leak(Box::new(three_files("multi-cancel", &base, "f")));
        let store = fixture_store("multi-cancel");
        let live = Live::new();
        let (ticket, _, _) = live.changes.begin(&live, &store, model).unwrap();
        let worker = tokio::spawn(prepare(live.clone(), store.clone(), ticket, model, move || Ok(client.clone()), false, no_probe()));
        timeout(Duration::from_secs(5), async {
            while fs::metadata(store.file_partial(&model.files[1])).map_or(0, |m| m.len()) < 4 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        live.changes.cancel();
        timeout(Duration::from_secs(5), worker).await.unwrap().unwrap();
        assert_eq!(requests.lock().unwrap().len(), 2);
        for file in &model.files {
            assert!(!store.file_path(file).exists());
        }
        assert_eq!(fs::read(store.file_partial(&model.files[0])).unwrap(), PARTS[0]);
        assert_eq!(fs::read(store.file_partial(&model.files[1])).unwrap(), b"head");
        assert!(!live.changes.committed() && live.changes.switching().is_none());
        assert!(!active_file(&store).exists());
        server.abort();
    }

    #[tokio::test]
    async fn an_interruption_between_the_renames_and_the_commit_downloads_nothing() {
        let model = Box::leak(Box::new(three_files("multi-crash", "https://huggingface.co", "f")));
        for installed in 0..=model.files.len() {
            let store = fixture_store(&format!("multi-crash-{installed}"));
            // The first `installed` files were renamed before the process died; the others wait as full partials.
            for (i, (file, part)) in model.files.iter().zip(PARTS).enumerate() {
                let path = if i < installed { store.file_path(file) } else { store.file_partial(file) };
                fs::write(path, part).unwrap();
            }
            assert_eq!(store.installed(model).unwrap(), installed == model.files.len());
            let live = Live::new();
            let (ticket, plan, _) = live.changes.begin(&live, &store, model).unwrap();
            assert_eq!(plan, installed == model.files.len());
            prepare(live.clone(), store.clone(), ticket, model, no_network(), false, no_probe()).await;
            assert!(live.changes.switching().is_some());
            assert!(store.installed(model).unwrap());
            assert!(model.files.iter().all(|f| !store.file_partial(f).exists()));
            assert!(!active_file(&store).exists());
            store.save_active(model, None).unwrap();
            assert!(active_file(&store).exists());
        }
    }

    type Requests = Arc<std::sync::Mutex<Vec<String>>>;

    const FULL_REPLY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nabcdefgh";

    // A host with a network store that is saved to disk, as in production.
    fn line_live(name: &str) -> Arc<Live> {
        let dir = crate::stages::tests::tempdir(&format!("{name}-network"));
        Live::with_network(network::Store::open(Arc::new(fs::File::open(dir).unwrap())))
    }

    fn measured(down: u64, up: u64) -> Bandwidth {
        Bandwidth::Measured { down, up, complete: true }
    }

    // Stands in for the speed test and counts how often it ran.
    fn probe(calls: &Arc<AtomicU64>, result: fn() -> Bandwidth) -> impl Fn() -> std::future::Ready<Bandwidth> + Send + Sync + 'static {
        let calls = calls.clone();
        move || {
            calls.fetch_add(1, Ordering::Relaxed);
            std::future::ready(result())
        }
    }

    struct Line {
        live: Arc<Live>,
        store: Arc<Store>,
        model: &'static Model,
        client: reqwest::Client,
        requests: Requests,
        server: JoinHandle<()>,
        calls: Arc<AtomicU64>,
    }

    // A model server that answers `replies`, in front of an empty store.
    async fn line(name: &str, replies: &[&'static str]) -> Line {
        let (client, base, _, requests, server) = https_server(replies, false).await;
        let mut model = fixture_model(name, WEIGHTS);
        model.files[0].url = format!("{base}/weights");
        Line {
            live: line_live(name),
            store: fixture_store(name),
            model: Box::leak(Box::new(model)),
            client,
            requests,
            server,
            calls: Arc::default(),
        }
    }

    impl Line {
        fn request(&self, force: bool, result: fn() -> Bandwidth) -> Result<(bool, u64)> {
            let client = self.client.clone();
            self.live.changes.request_with(
                &self.live, &self.store, self.model, None, false, force,
                move || Ok(client.clone()), probe(&self.calls, result),
            )
        }

        // Waits until the change either failed or is ready to switch.
        async fn settle(&self) -> DownloadView {
            let mut state = self.live.changes.subscribe();
            timeout(Duration::from_secs(5), state.wait_for(|state| {
                state.as_ref().is_some_and(|c| c.phase == Phase::Failed || c.deadline().is_some())
            })).await.unwrap().unwrap();
            self.live.changes.view().unwrap()
        }

        async fn finished(self) -> (usize, u64) {
            self.server.await.unwrap();
            (self.requests.lock().unwrap().len(), self.calls.load(Ordering::Relaxed))
        }

        fn weights_installed(&self) -> bool {
            fs::read(self.store.file_path(self.model.primary_file())).is_ok_and(|bytes| bytes == WEIGHTS)
        }
    }

    fn never_measured() -> Bandwidth {
        panic!("the line was measured")
    }

    #[tokio::test]
    async fn a_fresh_slow_reading_stops_the_download_before_any_request() {
        let line = line("line-fresh-slow", &[]).await;
        line.live.network.record_bandwidth(measured(60_000_000, 200_000_000), network::unix_seconds());
        line.request(false, never_measured).unwrap();
        let view = line.settle().await;
        assert_eq!((view.state, view.bytes), ("failed", 0));
        let error = view.error.unwrap();
        assert!(error.contains("60.0 Mbit/s down") && error.contains("100 Mbit/s") && error.contains("--force"), "{error}");
        assert!(!line.store.file_partial(line.model.primary_file()).exists());
        assert_eq!(line.live.changes.inventory().unwrap().status(), publicompute_proto::node::ModelStatus::Failed);
        assert_eq!(line.finished().await, (0, 0));
    }

    #[tokio::test]
    async fn a_slow_round_trip_stops_the_download_without_measuring_again() {
        let line = line("line-slow-rtt", &[]).await;
        line.live.network.record_rtt(80_000, network::unix_seconds());
        line.request(false, never_measured).unwrap();
        let view = line.settle().await;
        assert_eq!(view.state, "failed");
        let error = view.error.unwrap();
        assert!(error.contains("80 ms") && error.contains("60 ms") && error.contains("--force"), "{error}");
        assert_eq!(line.finished().await, (0, 0));
    }

    #[tokio::test]
    async fn an_unmeasured_line_is_measured_and_a_slow_one_stops_the_download() {
        let line = line("line-unmeasured-slow", &[]).await;
        assert!(line.live.network.reading().is_none());
        line.request(false, || measured(300_000_000, 40_000_000)).unwrap();
        let view = line.settle().await;
        assert_eq!((view.state, view.bytes), ("failed", 0));
        assert!(view.error.unwrap().contains("40.0 Mbit/s up"));
        // The measurement is kept, so the next attempt does not repeat it.
        let saved = line.live.network.fresh_bandwidth(network::unix_seconds()).unwrap();
        assert_eq!((saved.download_bits_per_sec, saved.upload_bits_per_sec), (300_000_000, 40_000_000));
        assert!(!line.store.file_partial(line.model.primary_file()).exists());
        assert_eq!(line.finished().await, (0, 1));
    }

    #[tokio::test]
    async fn an_unmeasured_line_above_the_standard_downloads_normally() {
        let line = line("line-unmeasured-fast", &[FULL_REPLY]).await;
        line.request(false, || measured(100_000_000, 100_000_000)).unwrap();
        assert_eq!(line.settle().await.state, "switching");
        assert!(line.weights_installed());
        assert!(line.live.network.fresh_bandwidth(network::unix_seconds()).is_some());
        assert_eq!(line.finished().await, (1, 1));
    }

    #[tokio::test]
    async fn a_failed_or_rate_limited_speed_test_never_blocks_the_download() {
        let results: [fn() -> Bandwidth; 2] = [
            || Bandwidth::Limited(3600),
            || Bandwidth::Measured { down: 1, up: 1, complete: false },
        ];
        for (i, result) in results.into_iter().enumerate() {
            let line = line(&format!("line-speed-test-fails-{i}"), &[FULL_REPLY]).await;
            line.request(false, result).unwrap();
            assert_eq!(line.settle().await.state, "switching");
            assert!(line.weights_installed());
            assert!(line.live.network.fresh_bandwidth(network::unix_seconds()).is_none());
            assert_eq!(line.finished().await, (1, 1));
        }
    }

    #[tokio::test]
    async fn force_downloads_over_a_slow_line_without_measuring() {
        let line = line("line-force", &[FULL_REPLY]).await;
        line.live.network.record_bandwidth(measured(10_000_000, 10_000_000), network::unix_seconds());
        line.live.network.record_rtt(200_000, network::unix_seconds());
        line.request(true, never_measured).unwrap();
        assert_eq!(line.settle().await.state, "switching");
        assert!(line.weights_installed());
        assert_eq!(line.finished().await, (1, 0));
    }

    #[tokio::test]
    async fn weights_already_on_disk_switch_even_over_a_slow_line() {
        let line = line("line-installed", &[]).await;
        line.live.network.record_bandwidth(measured(10_000_000, 10_000_000), network::unix_seconds());
        fs::write(line.store.file_path(line.model.primary_file()), WEIGHTS).unwrap();
        assert_eq!(line.request(false, never_measured).unwrap(), (true, 0));
        assert_eq!(line.settle().await.state, "switching");
        assert_eq!(line.finished().await, (0, 0));
    }

    #[tokio::test]
    async fn a_host_without_a_network_store_is_not_held_to_the_standard() {
        let (client, base, _, requests, server) = https_server(&[FULL_REPLY], false).await;
        let mut model = fixture_model("line-no-store", WEIGHTS);
        model.files[0].url = format!("{base}/weights");
        let model = Box::leak(Box::new(model));
        let (live, store) = (Live::new(), fixture_store("line-no-store"));
        assert!(!live.network.enabled());
        let calls = Arc::new(AtomicU64::new(0));
        live.changes.request_with(&live, &store, model, None, false, false, move || Ok(client.clone()), probe(&calls, never_measured)).unwrap();
        timeout(Duration::from_secs(5), live.changes.wait_switch()).await.unwrap();
        server.await.unwrap();
        assert_eq!((requests.lock().unwrap().len(), calls.load(Ordering::Relaxed)), (1, 0));
    }

    #[tokio::test]
    async fn a_new_request_during_the_speed_test_ends_the_old_worker() {
        let store = fixture_store("line-superseded");
        let model = Box::leak(Box::new(fixture_model("line-superseded", WEIGHTS)));
        let live = line_live("line-superseded");
        let (ticket, _, _) = live.changes.begin(&live, &store, model).unwrap();
        let worker = tokio::spawn(prepare(
            live.clone(), store.clone(), ticket, model, no_network(), true,
            || std::future::pending::<Bandwidth>(),
        ));
        tokio::time::sleep(Duration::from_millis(50)).await;
        live.changes.cancel();
        timeout(Duration::from_secs(5), worker).await.unwrap().unwrap();
        assert!(live.changes.view().is_none());
        assert!(live.network.reading().is_none());
    }
}
