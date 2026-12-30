//! Destination discovery and the authenticated HTTP transport for room chat.

use std::{
    env,
    io::{BufRead, BufReader},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use publicompute_proto::room::{
    self, ChatRequest, ClientSession, ClientTurn, ErrorCode, FinishReason, Pin, Reply,
    ResponseOpener, Selection, Usage,
};
use ureq::{http::Response, Agent, Body};

use crate::{chat::{self, stream::Sse, Account, CatalogModel, UNAUTHORIZED}, custom};

const TURNS: &str = "/v1/custom/turns";
const RESERVATION_TIMEOUT: Duration = Duration::from_secs(115);
const IO_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_OFFER: u64 = 8 * 1024;
const MAX_SSE_LINE: usize = (room::MAX_RESPONSE_LEN + room::HEADER_LEN + room::TAG_LEN)
    .div_ceil(3) * 4 + "data: ".len();
const INTERRUPTED: Failure = Failure(502, "room_stream_interrupted", "The private answer was interrupted.");
const EXPIRED: Failure = Failure(504, "room_turn_expired", "The private turn expired.");
const REVOKED: Failure = Failure(403, "room_access_revoked", "Access to this room changed.");
const CATALOG: Failure = Failure(502, "catalog_unavailable", "Could not verify the model catalog and room membership.");
const NOT_FOUND: Failure = Failure(404, "model_not_found", "The requested model is unavailable.");
const NO_ROOM: Failure = Failure(404, "not_in_room", "Not in a room. Browse the lobby or run publicompute custom join.");
const BLOCKED: Failure = Failure(403, "model_blocked", "The room model is unavailable in the catalog.");
const UNAUTH: Failure = Failure(401, "unauthorized", UNAUTHORIZED);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Failure(pub u16, pub &'static str, pub &'static str);

impl std::fmt::Display for Failure {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "{}: {}", self.1, self.2)
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Target(pub Selection);

impl Target {
    pub(crate) fn selection(&self) -> &Selection {
        &self.0
    }

    pub(crate) fn id(&self) -> &str {
        &self.0.model_id
    }

    pub(crate) fn room_id(&self) -> &str {
        &self.0.room_id
    }

    pub(crate) fn recheck(&self, account: &Account, agent: &Agent) -> Result<(), Failure> {
        account.ensure_auth().map_err(|_| UNAUTH)?;
        let catalog = Catalog::load(&account.using(agent))?;
        let (current, _) = catalog.select(Some(self.id()), Some(self.room_id()))?;
        if *self == current {
            Ok(())
        } else {
            Err(REVOKED)
        }
    }
}

pub(crate) struct Catalog {
    pub models: Vec<CatalogModel>,
    room: Option<Selection>,
}

impl Catalog {
    pub(crate) fn load(account: &Account) -> Result<Self, Failure> {
        let models = account.models().map_err(|message| {
            if message == UNAUTHORIZED { UNAUTH } else { CATALOG }
        })?;
        let membership = match custom::room(account) {
            Ok(room) => room,
            Err(error) if error.unauthorized() => return Err(UNAUTH),
            Err(_) => return Err(CATALOG),
        };
        let mut private = models.iter().filter(|model| {
            model.room_id.is_some() || model.mode.as_deref() == Some(room::MODE)
        });
        let entry = private.next();
        if private.next().is_some() {
            return Err(CATALOG);
        }
        let room = match (membership, entry) {
            (None, None) => None,
            (None, Some(_)) => return Err(REVOKED),
            (Some(_), None) => return Err(BLOCKED),
            (Some(membership), Some(entry)) => {
                if entry.room_id.as_deref() != Some(&membership.id)
                    || entry.id != membership.model.id
                    || entry.mode.as_deref() != Some(room::MODE)
                    || entry.quantization.as_deref() != Some(&membership.model.quantization)
                    || !matches!(entry.availability.room.as_deref(),
                        Some("PRIVACY_UNAVAILABLE" | "PREPARING" | "READY" | "ACTIVE" | "DEGRADED"))
                {
                    return Err(CATALOG);
                }
                let weights_sha256 = entry.weights_sha256.as_deref()
                    .and_then(|text| room::from_base64url(text).ok())
                    .and_then(|bytes| bytes.try_into().ok())
                    .ok_or(CATALOG)?;
                Some(Selection {
                    room_id: membership.id,
                    model_id: membership.model.id,
                    quantization: membership.model.quantization,
                    weights_sha256,
                })
            }
        };
        Ok(Self { models, room })
    }

    pub(crate) fn room_model(&self) -> Option<&str> {
        self.room.as_ref().map(|room| room.model_id.as_str())
    }

    pub(crate) fn select(&self, model: Option<&str>, room_id: Option<&str>) -> Result<(Target, Option<String>), Failure> {
        let Some(room) = &self.room else {
            return Err(if room_id.is_some() { REVOKED } else { NO_ROOM });
        };
        if room_id.is_some_and(|id| id != room.room_id) {
            return Err(REVOKED);
        }
        if model.is_some_and(|id| id != room.model_id) {
            return Err(NOT_FOUND);
        }
        let architecture = self.models.iter()
            .find(|entry| entry.room_id.as_deref() == Some(&room.room_id))
            .and_then(|entry| entry.architecture.clone());
        Ok((Target(room.clone()), architecture))
    }
}

pub(crate) fn pin(account: &Account) -> Result<Pin, Failure> {
    pin_for(&account.url(""), env::var("PUBLICOMPUTE_ROOM_DEV_PIN").ok().as_deref())
}

pub(crate) fn coordinator_pubkey(account: &Account) -> Result<String, Failure> {
    let origin = account.url("");
    let value = env::var("PUBLICOMPUTE_ROOM_DEV_PIN").ok();
    let dev_key = value
        .as_deref()
        .and_then(|text| room::from_base64url(text.trim()).ok())
        .and_then(|bytes| <[u8; 32]>::try_from(bytes).ok());
    let pin = Pin::for_origin(&origin, dev_key).map_err(|_| {
        Failure(503, "room_disabled", "Private chat needs a trusted coordinator key for this origin.")
    })?;
    if pin.matches(&room::PRODUCTION_KEY) {
        return Ok(room::to_base64url(&room::PRODUCTION_KEY));
    }
    if let Some(key) = dev_key {
        if pin.matches(&key) {
            return Ok(room::to_base64url(&key));
        }
    }
    Err(Failure(503, "room_disabled", "Private chat needs a trusted coordinator key for this origin."))
}

// Production uses its built-in key; development keys only come from local
// configuration and apply to loopback coordinators.
fn pin_for(origin: &str, value: Option<&str>) -> Result<Pin, Failure> {
    let key = value
        .and_then(|text| room::from_base64url(text.trim()).ok())
        .and_then(|bytes| bytes.try_into().ok());
    Pin::for_origin(origin, key).map_err(|_| {
        Failure(503, "room_disabled", "Private chat needs a trusted coordinator key for this origin.")
    })
}

struct CancelTurn<'a> {
    account: &'a Account,
    path: String,
    armed: bool,
}

impl Drop for CancelTurn<'_> {
    fn drop(&mut self) {
        if self.armed {
            // The request agent may already be shut down by Ctrl-C or a disconnected caller.
            if let Ok((name, value)) = self.account.auth_header() {
                let _ = chat::http_with_timeout(Some(IO_TIMEOUT))
                    .delete(self.account.url(&self.path))
                    .header(name, value)
                    .header("Cache-Control", "no-store")
                    .call();
            }
        }
    }
}

pub(crate) struct Reserved<'a> {
    cancel: CancelTurn<'a>,
    session: ClientSession,
}

impl<'a> Reserved<'a> {
    pub(crate) fn new(account: &'a Account, agent: &Agent, selection: &Selection, cancel: &AtomicBool) -> Result<Self, Failure> {
        let turn = ClientTurn::new(pin(account)?, selection.clone()).map_err(|_| CATALOG)?;
        let metadata = turn.reservation().map_err(|_| CATALOG)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(INTERRUPTED);
        }
        let guard = CancelTurn {
            account,
            path: format!("{TURNS}/{}", room::to_base64url(turn.turn_id())),
            armed: true,
        };
        let (auth_name, auth_value) = account.auth_header().map_err(|_| UNAUTH)?;
        let mut response = agent.post(account.url(TURNS))
            .config().timeout_global(Some(RESERVATION_TIMEOUT)).build()
            .header(auth_name, auth_value)
            .header("Cache-Control", "no-store")
            .header("Content-Type", "application/json")
            .header("Accept", "application/json")
            .send(metadata.as_bytes())
            .map_err(|_| Failure(502, "room_reservation_failed", "Could not reserve a private turn."))?;
        check_response(&mut response, "application/json")?;
        let offer = response.body_mut().with_config().limit(MAX_OFFER).read_to_vec()
            .map_err(|_| Failure(502, "room_offer_invalid", "Could not read the private turn offer."))?;
        let session = turn.verify(&offer, unix_now()?.as_secs())
            .map_err(|_| Failure(502, "room_offer_invalid", "Could not authenticate the private turn offer."))?;
        Ok(Self { cancel: guard, session })
    }

    pub(crate) fn upload(self, agent: &Agent, request: &ChatRequest, cancel: &AtomicBool) -> Result<Stream<'a>, Failure> {
        let account = self.cancel.account;
        account.ensure_auth().map_err(|_| UNAUTH)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(INTERRUPTED);
        }
        let end_before = self.session.grant().end_before;
        let start_before = self.session.grant().start_before;
        let clock = Instant::now();
        let now = unix_now()?;
        let end = clock + remaining(end_before, now)?;
        let start = clock + remaining(start_before, now)?;
        let (record, opener) = self.session.seal_request(request, now.as_secs()).map_err(|error| match error {
            room::Error::Limit => Failure(413, "body_too_large", "The chat request exceeds 2 MiB."),
            room::Error::Time => EXPIRED,
            _ => Failure(400, "invalid_request", "Could not seal the private request."),
        })?;
        let start_budget = start.saturating_duration_since(Instant::now());
        if start_budget.is_zero() || unix_now()?.as_secs() >= start_before {
            return Err(EXPIRED);
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(INTERRUPTED);
        }
        let (auth_name, auth_value) = account.auth_header().map_err(|_| UNAUTH)?;
        let mut response = agent.post(account.url(&format!("{}/stream", self.cancel.path)))
            .config()
            .timeout_global(Some(end.saturating_duration_since(Instant::now())))
            .timeout_send_request(Some(start_budget))
            .timeout_send_body(Some(start_budget))
            .timeout_per_write(Some(IO_TIMEOUT))
            .build()
            .header(auth_name, auth_value)
            .header("Cache-Control", "no-store")
            .header("Content-Type", "application/octet-stream")
            .header("Accept", "text/event-stream")
            .send(&record[..])
            .map_err(|_| INTERRUPTED)?;
        check_response(&mut response, "text/event-stream")?;
        Ok(Stream {
            cancel: self.cancel,
            events: Events::new(BufReader::new(response.into_body().into_reader()), opener, end_before, end),
        })
    }
}

fn unix_now() -> Result<Duration, Failure> {
    SystemTime::now().duration_since(UNIX_EPOCH).map_err(|_| EXPIRED)
}

fn remaining(before: u64, now: Duration) -> Result<Duration, Failure> {
    Duration::from_secs(before).checked_sub(now).filter(|time| !time.is_zero()).ok_or(EXPIRED)
}

fn check_response(response: &mut Response<Body>, content_type: &str) -> Result<(), Failure> {
    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        let body: serde_json::Value = response.body_mut().with_config().limit(MAX_OFFER).read_json().unwrap_or_default();
        let code = body["error"]["code"].as_str().unwrap_or_default();
        return Err(match (status, code) {
            (401, _) => UNAUTH,
            (403, "room_access_revoked") => REVOKED,
            (403, "model_blocked") => BLOCKED,
            (503, "room_chain_not_ready") => Failure(503, "room_chain_not_ready", "The room chain is not ready yet."),
            (503, "no_capacity" | "network_full") => Failure(503, "no_capacity", "No room seat is available."),
            (429, _) => Failure(429, "too_many_chats", "Wait for an active turn to finish."),
            (404, _) => Failure(404, "room_turn_unavailable", "The private turn endpoint or reservation is unavailable."),
            _ => Failure(502, "room_request_failed", "The coordinator rejected the private turn."),
        });
    }
    let mime = response.headers().get("Content-Type").and_then(|value| value.to_str().ok())
        .map(|value| value.split(';').next().unwrap_or_default().trim());
    if mime == Some(content_type) {
        Ok(())
    } else {
        Err(INTERRUPTED)
    }
}

pub(crate) enum Event {
    Keepalive,
    Delta(String),
    Final(FinishReason, Usage),
}

pub(crate) struct Stream<'a> {
    events: Events<BufReader<ureq::BodyReader<'static>>>,
    cancel: CancelTurn<'a>,
}

impl Stream<'_> {
    pub(crate) fn next(&mut self) -> Result<Event, Failure> {
        let event = self.events.next();
        // An authentic last record means the coordinator already closed the turn.
        if self.events.settled {
            self.cancel.armed = false;
        }
        event
    }
}

struct Events<R> {
    input: Sse<R>,
    opener: ResponseOpener,
    end_before: u64,
    end: Instant,
    named: bool,
    data: Option<Vec<u8>>,
    terminal: Option<Reply>,
    settled: bool,
}

impl<R: BufRead> Events<R> {
    fn new(reader: R, opener: ResponseOpener, end_before: u64, end: Instant) -> Self {
        Self {
            input: Sse::bounded(reader, MAX_SSE_LINE),
            opener,
            end_before,
            end,
            named: false,
            data: None,
            terminal: None,
            settled: false,
        }
    }

    fn next(&mut self) -> Result<Event, Failure> {
        let mut line = Vec::new();
        loop {
            let more = self.input.read_line(&mut line).map_err(|_| INTERRUPTED)?;
            if Instant::now() >= self.end || unix_now()?.as_secs() >= self.end_before {
                return Err(EXPIRED);
            }
            if !more {
                if !line.is_empty() || self.named || self.data.is_some() {
                    return Err(INTERRUPTED);
                }
                // Success is only reported after a regular end of the stream.
                return match self.terminal.take() {
                    Some(Reply::Final { finish_reason, usage }) => {
                        self.opener.complete().map_err(|_| INTERRUPTED)?;
                        self.settled = true;
                        Ok(Event::Final(finish_reason, usage))
                    }
                    Some(Reply::Error(code)) => {
                        self.settled = true;
                        Err(reply_error(code))
                    }
                    _ => Err(INTERRUPTED),
                };
            }
            if line == b": keepalive" {
                return Ok(Event::Keepalive);
            }
            if line.starts_with(b":") && std::str::from_utf8(&line).is_ok() {
                continue;
            }
            if line.is_empty() && !self.named && self.data.is_none() {
                continue;
            }
            if self.terminal.is_some() {
                return Err(INTERRUPTED);
            }
            if line.is_empty() && self.named {
                self.named = false;
                let record = self.data.take().ok_or(INTERRUPTED)?;
                match self.opener.open(&record).map_err(|_| INTERRUPTED)? {
                    Reply::Delta(text) => return Ok(Event::Delta(text)),
                    terminal => self.terminal = Some(terminal),
                }
            } else if line == b"event: room.record" && !self.named {
                self.named = true;
            } else if let Some(data) = line.strip_prefix(b"data: ").filter(|_| self.data.is_none()) {
                let text = std::str::from_utf8(data).map_err(|_| INTERRUPTED)?;
                self.data = Some(room::from_base64url(text).map_err(|_| INTERRUPTED)?);
            } else {
                return Err(INTERRUPTED);
            }
        }
    }
}

fn reply_error(code: ErrorCode) -> Failure {
    match code {
        ErrorCode::InvalidRequest => Failure(400, "invalid_request", "The chain rejected the private request."),
        ErrorCode::ContextTooLong => Failure(400, "context_length_exceeded", "The conversation is too long for the room model."),
        ErrorCode::EngineError => Failure(502, "engine_error", "The room model could not finish the answer."),
        ErrorCode::OutOfMemory => Failure(503, "out_of_memory", "The room chain ran out of memory."),
        ErrorCode::CapacityUnavailable => Failure(503, "no_capacity", "No room seat is available."),
    }
}

#[cfg(test)]
mod tests;
