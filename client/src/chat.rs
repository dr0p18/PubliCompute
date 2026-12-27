//! Account commands and streaming chat use the coordinator's HTTP API directly.

mod session;
pub(crate) mod stream;
pub(crate) mod terminal;

use std::{
    env,
    fs::File,
    io::{self, BufRead, IsTerminal, Write},
    net::{Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::{atomic::{AtomicBool, AtomicUsize, Ordering}, mpsc},
    thread,
    time::{Duration, Instant},
};

use publicompute_proto::room::{self, FinishReason, Role};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use ureq::{
    config::Config,
    http::{Response, Uri},
    unversioned::{
        resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver},
        transport::{DefaultConnector, NextTimeout},
    },
    Agent, Body,
};

use crate::{render, room_chat::{self, Catalog, Target}, sock::{self, Socket}};
use session::{directory, Endpoint, Session, SessionDir, EXPIRED};
use terminal::{AnswerOutput, Input, Interrupt};

pub(crate) const NOT_LOGGED_IN: &str = "not logged in, run publicompute login";
const DEFAULT_API: &str = "https://api.publicompute.com:8444";
const MAX_MESSAGES: usize = 200;
const MAX_CHAT_HISTORY: usize = 1024 * 1024;
pub(crate) const MAX_REQUEST: usize = 2 * 1024 * 1024;
// Starts before the POST. The coordinator gives quota 75s and seats 100s to
// find a lease across all attempts, leaving at least 20s to deliver no_capacity.
pub(crate) const CHAT_IDLE: Duration = Duration::from_secs(120);
// Private turns allow up to 30s to start and 180s for prefill before the first delta.
pub(crate) const ROOM_FIRST_DELTA: Duration = Duration::from_secs(215);
const FIRST_DELTA_TIMEOUT: &str = "chat timed out waiting for the first delta";
const NEXT_DELTA_TIMEOUT: &str = "chat timed out waiting for the next delta";

fn api(override_url: Option<&str>) -> Result<Endpoint, String> {
    if let Some(url) = override_url {
        return Endpoint::parse(url);
    }
    match env::var("PUBLICOMPUTE_API") {
        Ok(url) => Endpoint::parse(&url),
        Err(env::VarError::NotPresent) => Endpoint::parse(DEFAULT_API),
        Err(_) => Err("invalid PUBLICOMPUTE_API".into()),
    }
}

#[derive(Debug)]
struct DirectResolver;

impl Resolver for DirectResolver {
    fn resolve(&self, uri: &Uri, config: &Config, timeout: NextTimeout) -> Result<ResolvedSocketAddrs, ureq::Error> {
        if uri.host() == Some("localhost") {
            // Do not allow a hosts file or DNS override to send a cleartext credential off loopback.
            let port = uri.port_u16().unwrap_or(80);
            let mut addrs = self.empty();
            addrs.push(SocketAddr::from((Ipv4Addr::LOCALHOST, port)));
            addrs.push(SocketAddr::from((Ipv6Addr::LOCALHOST, port)));
            return Ok(addrs);
        }
        DefaultResolver::default().resolve(uri, config, timeout)
    }
}

fn http() -> Agent {
    http_with_timeout(Some(Duration::from_secs(60)))
}

pub(crate) fn chat_http() -> Agent {
    http_with_timeout(None)
}

pub(crate) fn http_with_timeout(timeout: Option<Duration>) -> Agent {
    let config = Config::builder()
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_secs(3)))
        .timeout_connect(Some(Duration::from_secs(5)))
        .timeout_global(timeout)
        .timeout_per_write(Some(Duration::from_secs(15)))
        .build();
    Agent::with_parts(config, DefaultConnector::default(), DirectResolver)
}

pub(crate) fn api_option(args: &[String]) -> Result<Option<&str>, String> {
    match args {
        [] => Ok(None),
        [flag, url] if flag == "--api" => Ok(Some(url)),
        _ => Err("expected --api <URL>".into()),
    }
}

pub fn login(args: &[String]) -> Result<(), String> {
    let api = api(api_option(args)?)?;
    let (email, key) = terminal::credentials()?;
    let reply = http()
        .post(api.url("/v1/auth/key"))
        .send_json(json!({"email": email, "access_key": key}))
        .map_err(|_| "cannot reach the API for login")?;
    match reply.status().as_u16() {
        200 => {}
        403 => return Err("invalid_credentials: email or access key is incorrect".into()),
        429 => {
            let retry = reply
                .headers()
                .get("Retry-After")
                .and_then(|h| h.to_str().ok())
                .and_then(|h| h.parse::<u64>().ok());
            return Err(match retry {
                Some(seconds) => format!("rate_limited: too many login attempts, retry in {seconds} seconds"),
                None => "rate_limited: too many login attempts, try again later".into(),
            });
        }
        status => return Err(format!("login failed (HTTP {status})")),
    }
    let session = Session::from_headers(reply.headers(), &api)?;
    SessionDir::open(&directory()?, true)
        .and_then(|dir| dir.save(&session))
        .map_err(|e| format!("cannot save session: {e}"))?;
    eprintln!("Logged in.");
    Ok(())
}

pub fn logout(args: &[String]) -> Result<(), String> {
    let requested = api_option(args)?.map(Endpoint::parse).transpose()?;
    let session = match SessionDir::open(&directory()?, false) {
        Ok(dir) => dir.take(requested.as_ref()).map_err(|e| format!("cannot remove session: {e}"))?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("cannot open session directory: {e}")),
    };
    let revoked = match session {
        Ok(session) => session.endpoint().is_ok_and(|api| {
            http()
                .post(api.url("/v1/auth/logout"))
                .header("Cookie", session.cookie())
                .send_empty()
                .is_ok_and(|reply| reply.status().is_success())
        }),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(_) => false,
    };
    if revoked {
        eprintln!("Logged out.");
    } else {
        eprintln!("Local session removed, but server revocation could not be confirmed.");
    }
    Ok(())
}

pub fn run(socket: &Socket, args: &[String]) -> Result<(), String> {
    let (mut model, mut url, mut question) = (None, None, None);
    let mut options = true;
    let mut debug = env::var("PUBLICOMPUTE_DEBUG").as_deref() == Ok("1");
    let mut args = args.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        match (options, arg) {
            (true, "--") => options = false,
            (true, "-v") => debug = true,
            (true, "--model") => model = Some(args.next().filter(|s| !s.is_empty()).ok_or("--model needs an ID")?),
            (true, "--api") => url = Some(args.next().ok_or("--api needs a URL")?),
            (true, flag) if flag.starts_with("--") => return Err("unknown chat option".into()),
            _ if question.is_none() => question = Some(arg),
            _ => return Err("chat accepts one question, quote it as a single argument".into()),
        }
    }
    let account = Account::open(url)?;
    let catalog = Catalog::load(&account).map_err(|error| error.to_string())?;
    let model_help = account.model_help(&catalog.models);
    let serving;
    let preferred = if model.is_none() && catalog.room_model().is_none() {
        serving = sock::get_status(socket)
            .ok()
            .and_then(|s| s.contribution)
            .filter(|contribution| contribution.room_id.is_none())
            .and_then(|contribution| contribution.serving)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| format!("the agent has no serving model, {model_help}"))?;
        Some(serving.as_str())
    } else {
        model
    };
    let (target, architecture) = catalog.select(preferred, None).map_err(|error| {
        if error.0 == 404 { format!("model_not_found: {model_help}") } else { error.to_string() }
    })?;
    if matches!(target, Target::Room(_)) {
        room_chat::pin(&account).map_err(|error| error.to_string())?;
    }
    let chat = Chat { account, target, architecture, model_help, debug };
    if let Some(question) = question {
        let interrupt = Interrupt::install().map_err(|e| format!("cannot handle Ctrl-C: {e}"))?;
        return match chat.interruptible_answer(&[Message::user(question.into())], &interrupt) {
            Some(result) => result.map(|_| ()),
            None => Err("answer stopped".into()),
        };
    }
    chat.conversation()
}

#[derive(Clone)]
pub(crate) struct Account {
    api: Endpoint,
    session: Session,
    http: Agent,
}

#[derive(Debug)]
pub(crate) enum HttpError {
    Uncertain,
    Response { status: u16, code: String, message: String },
}

impl HttpError {
    pub(crate) fn is(&self, status: u16, code: &str) -> bool {
        matches!(self, Self::Response { status: actual, code: value, .. } if *actual == status && value == code)
    }

    pub(crate) fn unauthorized(&self) -> bool {
        matches!(self, Self::Response { status: 401, .. })
    }

    pub(crate) fn message(&self) -> String {
        match self {
            Self::Uncertain => "could not get a complete response from the API".into(),
            Self::Response { status: 401, .. } => NOT_LOGGED_IN.into(),
            Self::Response { status, message, .. } if message.is_empty() => format!("request failed (HTTP {status})"),
            Self::Response { status, message, .. } => format!("{message} (HTTP {status})"),
        }
    }
}

#[derive(Deserialize)]
pub(crate) struct CatalogModel {
    pub id: String,
    pub room_id: Option<String>,
    pub mode: Option<String>,
    pub quantization: Option<String>,
    pub weights_sha256: Option<String>,
    #[serde(alias = "arch")]
    pub(crate) architecture: Option<String>,
    #[serde(default)]
    pub availability: Availability,
}

impl CatalogModel {
    pub(crate) fn public(&self) -> bool {
        self.room_id.is_none() && self.mode.as_deref().is_none_or(|mode| mode == "OPEN")
    }
}

#[derive(Default, Deserialize)]
pub(crate) struct Availability {
    #[serde(rename = "ROOM_E2E_V1")]
    pub room: Option<String>,
}

impl Account {
    pub(crate) fn open(url: Option<&str>) -> Result<Self, String> {
        Self::optional(url)?.ok_or_else(|| NOT_LOGGED_IN.into())
    }

    pub(crate) fn optional(url: Option<&str>) -> Result<Option<Self>, String> {
        let api = api(url)?;
        let session = match SessionDir::open(&directory()?, false).and_then(|dir| dir.load()) {
            Ok(session) => session,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("cannot read session: {e}")),
        };
        if session.check_expiry().is_err() {
            return Ok(None);
        }
        session.check(&api)?;
        Ok(Some(Self { api, session, http: http() }))
    }

    pub(crate) fn check_current(&self) -> Result<(), String> {
        let session = SessionDir::open(&directory()?, false)
            .and_then(|dir| dir.load())
            .map_err(|error| {
                if error.kind() == io::ErrorKind::NotFound {
                    NOT_LOGGED_IN.to_owned()
                } else {
                    format!("cannot read session: {error}")
                }
            })?;
        session.check(&self.api)?;
        if session.token() != self.session.token() {
            return Err(NOT_LOGGED_IN.into());
        }
        Ok(())
    }

    pub(crate) fn using(&self, agent: &Agent) -> Self {
        Self { http: agent.clone(), ..self.clone() }
    }

    pub(crate) fn url(&self, path: &str) -> String {
        self.api.url(path)
    }

    pub(crate) fn cookie(&self) -> String {
        self.session.cookie()
    }

    pub(crate) fn session_token(&self) -> &str {
        self.session.token()
    }

    pub(crate) fn post_chat(
        &self,
        agent: &Agent,
        body: &[u8],
        trace: &mut ChatTrace,
    ) -> Result<Response<Body>, String> {
        let reply = agent
            .post(self.api.url("/v1/chat/completions"))
            .header("Cookie", self.session.cookie())
            .header("Accept", "text/event-stream")
            .header("Content-Type", "application/json")
            .header("X-Chat-Mode", "OPEN")
            .header("X-Client-Request-ID", &trace.client_id)
            .send(body)
            .map_err(|_| "cannot reach the API for chat")?;
        trace.server_id = reply.headers().get("X-Request-ID").and_then(|h| h.to_str().ok())
            .filter(|id| id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
            .map(|id| self.text(id));
        trace.log("first_byte", reply.status().as_str());
        Ok(reply)
    }

    pub(crate) fn text(&self, text: &str) -> String {
        terminal::single_line(&self.session.redact(text)).into_owned()
    }

    pub(crate) fn request<T: DeserializeOwned>(&self, path: &str, body: Option<Value>) -> Result<T, HttpError> {
        if self.session.check_expiry().is_err() {
            return Err(HttpError::Response { status: 401, code: String::new(), message: String::new() });
        }
        let url = self.api.url(path);
        let mut reply = match body {
            Some(body) => self.http.post(url).header("Cookie", self.session.cookie()).send_json(body),
            None => self.http.get(url)
                .config().timeout_global(Some(Duration::from_secs(10))).build()
                .header("Cache-Control", "no-store")
                .header("Cookie", self.session.cookie()).call(),
        }.map_err(|_| HttpError::Uncertain)?;
        if !reply.status().is_success() {
            return Err(self.response_error(reply));
        }
        reply.body_mut().read_json().map_err(|_| HttpError::Uncertain)
    }

    pub(crate) fn response_error(&self, mut reply: Response<Body>) -> HttpError {
        let status = reply.status().as_u16();
        if status == 401 {
            return HttpError::Response { status, code: String::new(), message: String::new() };
        }
        let body: Value = reply.body_mut().with_config().limit(64 * 1024).read_json().unwrap_or_default();
        let error = &body["error"];
        let code = error["code"].as_str().or_else(|| {
            if status == 404 { None } else { error["type"].as_str() }
        }).unwrap_or_default();
        let message = error["message"].as_str().unwrap_or_default();
        HttpError::Response { status, code: self.text(code), message: self.text(message) }
    }

    pub(crate) fn models(&self) -> Result<Vec<CatalogModel>, String> {
        #[derive(Deserialize)]
        struct List {
            data: Vec<CatalogModel>,
        }

        self.request::<List>("/v1/models", None).map(|list| list.data).map_err(|error| {
            if error.unauthorized() {
                NOT_LOGGED_IN.into()
            } else {
                format!("model catalog unavailable: {}", error.message())
            }
        })
    }

    pub(crate) fn email(&self) -> Result<String, String> {
        #[derive(Deserialize)]
        struct Profile {
            user: User,
        }

        #[derive(Deserialize)]
        struct User {
            email: String,
        }

        let profile: Profile = self.request("/v1/me", None).map_err(|error| error.message())?;
        Ok(self.text(&profile.user.email))
    }

    fn model_help(&self, models: &[CatalogModel]) -> String {
        let ids: Vec<_> = models.iter().map(|model| self.text(&model.id)).collect();
        if ids.is_empty() {
            "use --model ID (the model catalog is empty)".into()
        } else {
            format!("use --model ID (available: {})", ids.join(", "))
        }
    }
}

const ROOM_REVOKED: &str = "room_access_revoked: access to this custom room was revoked";
const ROOM_NOT_READY: &str = "room_chain_not_ready: your custom room chain is not ready yet";
const MODEL_BLOCKED: &str = "model_blocked: this custom room model is blocked by policy";

// Use the same text as the public chat where the conversation has to end.
fn room_error(error: room_chat::Failure) -> String {
    match error.1 {
        "room_access_revoked" => ROOM_REVOKED.into(),
        "unauthorized" => NOT_LOGGED_IN.into(),
        _ => error.to_string(),
    }
}

#[derive(Clone, Serialize)]
struct Message {
    role: &'static str,
    content: String,
}

impl Message {
    fn user(content: String) -> Self {
        Self { role: "user", content }
    }
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    stream: bool,
    messages: &'a [Message],
}

fn request_body(model: &str, messages: &[Message]) -> Vec<u8> {
    serde_json::to_vec(&ChatRequest {
        model,
        stream: true,
        messages,
    })
    .expect("a chat request is always serializable")
}

fn trim_history(model: &str, messages: &mut Vec<Message>) -> bool {
    // The empty request gives the envelope length. Each message adds its JSON and a comma except the first.
    let envelope = request_body(model, &[]).len();
    let sizes: Vec<_> = messages
        .iter()
        .map(|message| {
            serde_json::to_vec(message)
                .expect("a chat message is always serializable")
                .len()
                + 1
        })
        .collect();
    let mut bytes = sizes.iter().sum::<usize>();
    let mut skip = 0;
    while messages.len() - skip >= 2
        && (messages.len() - skip > MAX_MESSAGES || envelope + bytes.saturating_sub(1) > MAX_CHAT_HISTORY)
    {
        bytes -= sizes[skip] + sizes[skip + 1];
        skip += 2;
    }
    messages.drain(..skip);
    skip != 0
}

// Only a content delta renews the deadline. Agent shutdown also interrupts a read
// blocked on HTTP headers, a partial SSE event, or a stream of keepalives.
pub(crate) fn with_chat_deadline<T>(
    agent: &Agent,
    first_limit: Duration,
    next_limit: Duration,
    cancel: &AtomicBool,
    run: impl FnOnce(&mpsc::Sender<Instant>) -> Result<T, String>,
) -> Result<T, String> {
    let (delta, progress) = mpsc::channel();
    let started = Instant::now();
    thread::scope(|scope| {
        let watchdog = scope.spawn(move || {
            let mut deadline = started + first_limit;
            let mut error = FIRST_DELTA_TIMEOUT;
            loop {
                match progress.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                    Ok(at) if at < deadline => {
                        error = NEXT_DELTA_TIMEOUT;
                        deadline = at + next_limit;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return None,
                    _ => {
                        cancel.store(true, Ordering::Relaxed);
                        agent.clone().shutdown();
                        return Some(error);
                    }
                }
            }
        });
        let result = run(&delta);
        drop(delta);
        match watchdog.join().expect("chat watchdog panicked") {
            Some(error) => Err(error.into()),
            None => result,
        }
    })
}

pub(crate) struct ChatTrace {
    enabled: bool,
    client_id: String,
    server_id: Option<String>,
    started: Instant,
}

impl ChatTrace {
    pub(crate) fn new(enabled: bool) -> Self {
        static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        let started = Instant::now();
        let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        let client_id = format!("{:x}-{:x}-{:x}", std::process::id(), time.as_nanos(), SEQUENCE.fetch_add(1, Ordering::Relaxed));
        Self { enabled, client_id, server_id: None, started }
    }

    fn log(&self, event: &str, code: &str) {
        if self.enabled {
            eprintln!("chat event={event} client_request={} chat={} elapsed_ms={} code={code}",
                self.client_id, self.server_id.as_deref().unwrap_or("-"), self.started.elapsed().as_millis());
        }
    }
}

struct Chat {
    account: Account,
    target: Target,
    architecture: Option<String>,
    model_help: String,
    debug: bool,
}

impl Chat {
    fn chat_error(&self, reply: Response<Body>) -> String {
        let HttpError::Response { status, code, message } = self.account.response_error(reply) else {
            unreachable!();
        };
        match (status, code.as_str()) {
            (401, _) => NOT_LOGGED_IN.into(),
            (403, "room_access_revoked") => ROOM_REVOKED.into(),
            (403, "model_blocked") => MODEL_BLOCKED.into(),
            (503, "room_chain_not_ready") => ROOM_NOT_READY.into(),
            (404, _) => format!("model_not_found: {}", self.model_help),
            (400, "model_not_chat") => "model_not_chat: this model does not support chat, choose another model".into(),
            (400, "context_length_exceeded") => "context_length_exceeded: the conversation is too long for this model".into(),
            (400, "invalid_request") => "invalid_request: the chain could not prepare the conversation".into(),
            (429, _) => "too_many_chats: wait for an active chat to finish and try again".into(),
            (503, "chain_memory_pending") => "chain_memory_pending: this model is waiting for memory measurements before a chain can form".into(),
            (503, "no_chain_ready") => "no_chain_ready: no chain is ready for this model yet, try again in a few minutes".into(),
            (503, "network_full" | "no_capacity") => "network_full: no free seat on this model, try again later".into(),
            (500, "internal_error") => "internal_error: the server could not complete the chat, try again".into(),
            (_, _) if !code.is_empty() && !message.is_empty() => format!("{code}: {message} (HTTP {status})"),
            (_, _) if !message.is_empty() => format!("{message} (HTTP {status})"),
            _ => format!("chat failed (HTTP {status})"),
        }
    }

    fn answer(
        &self,
        agent: &Agent,
        messages: &[Message],
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<String>, String> {
        if request_body(self.target.id(), messages).len() > MAX_CHAT_HISTORY {
            return Err("the question exceeds the 1 MiB chat request limit".into());
        }
        self.account.session.check_expiry()?;
        self.target.recheck(&self.account, agent, None).map_err(room_error)?;
        let mut trace = ChatTrace::new(self.debug);
        trace.log("send", "-");
        trace.log("wait", "-");
        let local_cancel = AtomicBool::new(false);
        let stop = cancel.unwrap_or(&local_cancel);
        let result = match &self.target {
            Target::Public(id) => {
                let body = request_body(id, messages);
                with_chat_deadline(agent, CHAT_IDLE, CHAT_IDLE, stop, |progress| {
                    self.stream_answer(agent, &body, stop, cancel.is_some(), &mut trace, progress)
                })
            }
            Target::Room(selection) => {
                let reserved = room_chat::Reserved::new(&self.account, agent, selection, stop)
                    .map_err(room_error)?;
                with_chat_deadline(agent, ROOM_FIRST_DELTA, CHAT_IDLE, stop, |progress| {
                    self.stream_room(reserved, agent, messages, stop, cancel.is_some(), progress)
                })
            }
        };
        match result.as_ref().err().map(String::as_str) {
            Some(FIRST_DELTA_TIMEOUT) => trace.log("timeout", "first_delta"),
            Some(NEXT_DELTA_TIMEOUT) => trace.log("timeout", "next_delta"),
            Some(_) => trace.log("end", "error"),
            None => trace.log("end", "ok"),
        }
        result
    }

    fn stream_answer(
        &self,
        agent: &Agent,
        body: &[u8],
        cancel: &AtomicBool,
        save_answer: bool,
        trace: &mut ChatTrace,
        progress: &mpsc::Sender<Instant>,
    ) -> Result<Option<String>, String> {
        let reply = self.account.post_chat(agent, body, trace)?;
        if !reply.status().is_success() {
            trace.log("http_error", reply.status().as_str());
            return Err(self.chat_error(reply));
        }
        let mut stdout = AnswerOutput::open(cancel).map_err(|e| format!("cannot open chat output: {e}"))?;
        let mut answer = save_answer.then(String::new);
        let mut printed = false;
        let completion = stream::consume(reply.into_body().into_reader(), self.target.id(), self.architecture.as_deref(), &self.account.session, |text| {
            stdout.write(text)?;
            printed = true;
            if let Some(saved) = &mut answer {
                if saved.len() + text.len() <= MAX_CHAT_HISTORY {
                    saved.push_str(text);
                } else {
                    answer = None;
                }
            }
            Ok(())
        }, |event| match event {
            stream::Progress::Delta(at) => { let _ = progress.send(at); }
            stream::Progress::Error(code) => trace.log("sse_error", code),
        });
        let printed_to_terminal = printed && stdout.terminal;
        drop(stdout);
        if printed_to_terminal {
            eprintln!();
        }
        let completion = completion?;
        if completion.free_seat == Some(false) {
            eprintln!("contribution seat not used");
        }
        if let Some(rate) = completion.tokens_per_second {
            eprintln!("{rate:.1} tok/s");
        }
        Ok(answer)
    }

    fn stream_room(
        &self,
        reserved: room_chat::Reserved<'_>,
        agent: &Agent,
        messages: &[Message],
        cancel: &AtomicBool,
        save_answer: bool,
        progress: &mpsc::Sender<Instant>,
    ) -> Result<Option<String>, String> {
        let request = room::ChatRequest {
            messages: messages.iter().map(|message| room::Message {
                role: if message.role == "user" { Role::User } else { Role::Assistant },
                content: message.content.clone(),
            }).collect(),
            temperature: None,
            top_p: None,
            top_k: None,
            max_tokens: None,
            stop: None,
        };
        let mut stream = reserved.upload(agent, &request, cancel).map_err(room_error)?;
        let mut stdout = AnswerOutput::open(cancel).map_err(|e| format!("cannot open chat output: {e}"))?;
        let mut reasoning = stream::Reasoning::new(self.target.id(), self.architecture.as_deref());
        let mut thinking = stream::Thinking { terminal: io::stderr().is_terminal(), shown: false };
        let mut answer = save_answer.then(String::new);
        let mut printed = false;
        let mut pending = String::new();
        let mut emit = |text: &str, done: bool| {
            pending.push_str(text);
            let token = self.account.session.token();
            let partial = if done { 0 } else {
                stream::partial_suffix(pending.split(token).last().unwrap_or_default(), token)
            };
            let tail = pending.split_off(pending.len() - partial);
            let ready = std::mem::replace(&mut pending, tail);
            let visible = self.account.session.redact(&ready);
            if !visible.is_empty() {
                stdout.write(&visible).map_err(|e| format!("cannot write chat response: {e}"))?;
                printed = true;
                if let Some(saved) = &mut answer {
                    if saved.len() + visible.len() <= MAX_CHAT_HISTORY {
                        saved.push_str(&visible);
                    } else {
                        answer = None;
                    }
                }
            }
            Ok::<(), String>(())
        };
        let result = loop {
            if cancel.load(Ordering::Relaxed) {
                break Err("answer stopped".into());
            }
            match stream.next() {
                Ok(room_chat::Event::Keepalive) => {}
                Ok(room_chat::Event::Delta(text)) => {
                    let _ = progress.send(Instant::now());
                    let visible = reasoning.push(&text);
                    if !visible.is_empty() {
                        thinking.update(false);
                    }
                    if let Err(error) = emit(&visible, false) {
                        break Err(error);
                    }
                    thinking.update(reasoning.hidden());
                }
                Ok(room_chat::Event::Final(reason, _)) => {
                    if reasoning.hidden() {
                        break Err(stream::reasoning_error(Some(reason == FinishReason::Length)));
                    }
                    break emit(&reasoning.finish(), true);
                }
                Err(error) => break Err(room_error(error)),
            }
        };
        thinking.update(false);
        if printed && stdout.terminal {
            eprintln!();
        }
        result?;
        Ok(answer)
    }

    fn conversation(&self) -> Result<(), String> {
        let interrupt = Interrupt::install().map_err(|e| format!("cannot handle Ctrl-C: {e}"))?;
        let stdin = io::stdin();
        let mut tty = if stdin.is_terminal() {
            Some(terminal::open_tty().map_err(|e| format!("cannot open terminal: {e}"))?)
        } else {
            None
        };
        let mut stdin = stdin.lock();
        let mut history = Vec::new();
        let mut first_prompt = true;
        let safe_model = self.account.text(self.target.id());
        loop {
            let model = first_prompt.then_some(safe_model.as_str());
            let input = prompt(&mut tty, &mut stdin, &interrupt, model).map_err(|e| format!("cannot read question: {e}"))?;
            first_prompt = false;
            let question = match input {
                Input::Line(line) if line.trim() == "/exit" => return Ok(()),
                Input::Line(line) if line.trim().is_empty() => continue,
                Input::Line(line) => line.trim_end_matches(['\n', '\r']).to_owned(),
                Input::Eof => return Ok(()),
                Input::Interrupted => continue,
            };
            let user = Message::user(question);
            if request_body(self.target.id(), std::slice::from_ref(&user)).len() > MAX_CHAT_HISTORY {
                eprintln!("! the question exceeds the 1 MiB chat request limit");
                continue;
            }
            let mut candidate = history.clone();
            candidate.push(user);
            let trimmed = trim_history(self.target.id(), &mut candidate);
            let notice = match self.interruptible_answer(&candidate, &interrupt) {
                Some(Ok(Some(content))) if content.trim().is_empty() => continue,
                Some(Ok(Some(content))) => {
                    candidate.push(Message {
                        role: "assistant",
                        content,
                    });
                    let trimmed_after_answer = trim_history(self.target.id(), &mut candidate);
                    if !candidate.is_empty() {
                        history = candidate;
                        if trimmed || trimmed_after_answer {
                            eprintln!("chat history limit reached, dropped oldest turns");
                        }
                        continue;
                    }
                    "chat history limit reached, the last turn was too large to keep".into()
                }
                Some(Err(error)) if matches!(error.as_str(),
                    NOT_LOGGED_IN | EXPIRED | ROOM_REVOKED | FIRST_DELTA_TIMEOUT | NEXT_DELTA_TIMEOUT |
                    stream::UNFINISHED_REASONING | stream::REASONING_TOKEN_LIMIT) => return Err(error),
                Some(Err(error)) => format!("! {error}"),
                Some(Ok(None)) => "chat history limit reached, the last turn was too large to keep".into(),
                None => "answer stopped".into(),
            };
            eprintln!("{notice}");
        }
    }

    fn interruptible_answer(
        &self,
        history: &[Message],
        interrupt: &Interrupt,
    ) -> Option<Result<Option<String>, String>> {
        let agent = chat_http();
        let cancel = AtomicBool::new(false);
        thread::scope(|scope| {
            let worker = scope.spawn(|| self.answer(&agent, history, Some(&cancel)));
            while !worker.is_finished() {
                if interrupt.take() {
                    cancel.store(true, Ordering::Relaxed);
                    // Shut down the socket even when the worker is waiting for the next SSE event.
                    agent.clone().shutdown();
                    let _ = worker.join();
                    return None;
                }
                thread::sleep(Duration::from_millis(20));
            }
            Some(worker.join().expect("chat worker panicked"))
        })
    }
}

fn prompt(tty: &mut Option<File>, stdin: &mut impl BufRead, interrupt: &Interrupt, model: Option<&str>) -> io::Result<Input> {
    if let Some(tty) = tty {
        let mut out = io::stderr().lock();
        let color = render::supports_color(out.is_terminal());
        if let Some(model) = model.filter(|_| out.is_terminal()) {
            return terminal::empty_prompt(tty, &mut out, interrupt, model, color);
        }
        write!(out, "{}", render::chat_prompt(color))?;
        out.flush()?;
        return terminal::read_tty(tty, interrupt, || Ok(()));
    }
    let mut line = String::new();
    let size = stdin.read_line(&mut line)?;
    if interrupt.take() {
        Ok(Input::Interrupted)
    } else if size == 0 {
        Ok(Input::Eof)
    } else {
        Ok(Input::Line(line))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = "gemma-4-12b";

    fn assistant(content: &str) -> Message {
        Message {
            role: "assistant",
            content: content.into(),
        }
    }

    #[test]
    fn keepalives_do_not_extend_the_delta_deadline() {
        use std::net::TcpListener;

        for (first_delta, expected) in [(false, FIRST_DELTA_TIMEOUT), (true, NEXT_DELTA_TIMEOUT)] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let api = Endpoint::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
            let mut headers = ureq::http::HeaderMap::new();
            headers.append("Set-Cookie", "pc_session=fixture_token; Max-Age=60".parse().unwrap());
            let session = Session::from_headers(&headers, &api).unwrap();
            let chat = Chat {
                account: Account { api, session, http: http() },
                target: Target::Public("qwen3.6".into()),
                architecture: None,
                model_help: String::new(),
                debug: false,
            };
            let server = thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                socket.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                let mut reader = std::io::BufReader::new(&mut socket);
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                }
                drop(reader);
                socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n").unwrap();
                if first_delta {
                    socket.write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"hidden\"}}]}\n\n").unwrap();
                }
                for _ in 0..100 {
                    if socket.write_all(b": keepalive\n\nevent: publicompute.route\ndata: {}\n\n").is_err() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(10));
                }
            });
            let agent = chat_http();
            let mut trace = ChatTrace::new(false);
            let cancel = AtomicBool::new(false);
            let result = with_chat_deadline(&agent, Duration::from_millis(250), Duration::from_millis(250), &cancel, |progress| {
                chat.stream_answer(&agent, b"", &cancel, false, &mut trace, progress)
            });
            assert_eq!(result.unwrap_err(), expected);
            assert!(cancel.load(Ordering::Relaxed));
            server.join().unwrap();
        }
    }

    #[test]
    fn trims_whole_turns_at_the_message_limit() {
        let mut history = Vec::new();
        for n in 0..100 {
            history.push(Message::user(n.to_string()));
            history.push(assistant("reply"));
        }
        assert!(!trim_history(MODEL, &mut history));
        history.push(Message::user("latest".into()));
        assert!(trim_history(MODEL, &mut history));
        assert_eq!(history.len(), 199);
        assert_eq!(history[0].content, "1");
        assert_eq!(history.last().unwrap().content, "latest");
    }

    #[test]
    fn trims_exact_request_size_with_model_and_escaped_content() {
        let mut history = vec![
            Message::user("old".into()),
            assistant(&"\"".repeat(MAX_CHAT_HISTORY / 2)),
            Message::user("latest".into()),
        ];
        assert!(trim_history(MODEL, &mut history));
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].content, "latest");

        let overhead = request_body(MODEL, &[Message::user(String::new()), assistant("")]).len();
        let mut boundary = vec![Message::user("a".repeat(MAX_CHAT_HISTORY - overhead)), assistant("")];
        assert_eq!(request_body(MODEL, &boundary).len(), MAX_CHAT_HISTORY);
        assert!(!trim_history(MODEL, &mut boundary));
        assert!(trim_history("longer-model-id", &mut boundary.clone()));
        boundary[0].content.push('b');
        assert!(trim_history(MODEL, &mut boundary));
        assert!(boundary.is_empty());
    }
}
