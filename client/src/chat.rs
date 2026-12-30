//! Streaming encrypted room chat and coordinator HTTP calls authenticated by the local node key.

mod session;
pub(crate) mod stream;
pub(crate) mod terminal;

use std::{
    env,
    fs::File,
    io::{self, BufRead, IsTerminal, Write},
    net::{Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use publicompute_proto::room::{self, FinishReason, Role};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use ureq::{
    config::Config,
    http::{Response, Uri},
    unversioned::{
        resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver},
        transport::{DefaultConnector, NextTimeout},
    },
    Agent, Body,
};

use crate::{
    render,
    room_chat::{self, Catalog, Target},
    sock::{self, ApiToken, Socket},
};
use session::Endpoint;
use terminal::{AnswerOutput, Input, Interrupt};

pub(crate) const UNAUTHORIZED: &str = "node authentication failed; restart publicompute-agent";
pub(crate) const AGENT_UNAVAILABLE: &str = "agent is not running or not enrolled yet; start publicompute-agent first";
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
    let account = Account::open_with_socket(url, Some(socket))?;
    let catalog = Catalog::load(&account).map_err(|error| error.to_string())?;
    let (target, architecture) = catalog.select(model, None).map_err(|error| error.to_string())?;
    room_chat::pin(&account).map_err(|error| error.to_string())?;
    let chat = Chat { account, target, architecture, debug };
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
    socket: Socket,
    cached: Arc<Mutex<Option<ApiToken>>>,
    http: Agent,
}

#[derive(Debug)]
pub(crate) enum HttpError {
    Uncertain,
    Response { status: u16, code: String, message: String },
}

impl HttpError {
    pub(crate) fn unauthorized(&self) -> bool {
        matches!(self, Self::Response { status: 401, .. })
    }

    pub(crate) fn message(&self) -> String {
        match self {
            Self::Uncertain => "could not get a complete response from the API".into(),
            Self::Response { status: 401, .. } => UNAUTHORIZED.into(),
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

#[derive(Default, Deserialize)]
pub(crate) struct Availability {
    #[serde(rename = "ROOM_E2E_V1")]
    pub room: Option<String>,
}

impl Account {
    pub(crate) fn open_with_socket(url: Option<&str>, socket: Option<&Socket>) -> Result<Self, String> {
        Self::optional_with_socket(url, socket)?.ok_or_else(|| AGENT_UNAVAILABLE.into())
    }

    pub(crate) fn optional_with_socket(url: Option<&str>, socket: Option<&Socket>) -> Result<Option<Self>, String> {
        let api = api(url)?;
        let Some(socket) = socket else {
            return Ok(None);
        };
        match sock::sign_api_token(socket) {
            Ok(token) => Ok(Some(Self {
                api,
                socket: socket.clone(),
                cached: Arc::new(Mutex::new(Some(token))),
                http: http(),
            })),
            Err(_) => Ok(None),
        }
    }

    fn node_token(&self) -> Result<ApiToken, String> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        let mut guard = self.cached.lock().unwrap();
        if let Some(token) = guard.as_ref() {
            // Keep a 60 s skew buffer so a token does not expire mid-request.
            if token.expires_at > now.saturating_add(60) {
                return Ok(token.clone());
            }
        }
        let fresh = sock::sign_api_token(&self.socket).map_err(|_| AGENT_UNAVAILABLE.to_owned())?;
        *guard = Some(fresh.clone());
        Ok(fresh)
    }

    pub(crate) fn node_id(&self) -> Result<String, String> {
        let token = self.node_token()?;
        if !token.node_id.is_empty() {
            return Ok(token.node_id);
        }
        let fresh = sock::sign_api_token(&self.socket).map_err(|_| AGENT_UNAVAILABLE.to_owned())?;
        if fresh.node_id.is_empty() {
            return Err("the agent did not return a node_id".into());
        }
        *self.cached.lock().unwrap() = Some(fresh.clone());
        Ok(fresh.node_id)
    }

    pub(crate) fn auth_header(&self) -> Result<(&'static str, String), String> {
        let token = self.node_token()?;
        Ok(("Authorization", format!("Bearer {}", token.token)))
    }

    pub(crate) fn ensure_auth(&self) -> Result<(), String> {
        self.node_token().map(|_| ())
    }

    pub(crate) fn using(&self, agent: &Agent) -> Self {
        Self { http: agent.clone(), ..self.clone() }
    }

    pub(crate) fn url(&self, path: &str) -> String {
        self.api.url(path)
    }

    pub(crate) fn session_token(&self) -> String {
        self.cached
            .lock()
            .unwrap()
            .as_ref()
            .map(|t| t.token.clone())
            .unwrap_or_default()
    }

    /// Stable identifier used to scope local KV transcript caches across rotating node tokens.
    pub(crate) fn cache_scope_key(&self) -> String {
        let node_id = self
            .cached
            .lock()
            .unwrap()
            .as_ref()
            .map(|t| t.node_id.clone())
            .filter(|id| !id.is_empty());
        if let Some(id) = node_id {
            format!("node:{id}")
        } else {
            match &self.socket {
                Socket::Explicit(path) => format!("socket:{}", path.display()),
                Socket::Default => "socket:default".into(),
            }
        }
    }

    pub(crate) fn forward_raw(
        &self,
        agent: &Agent,
        method: &str,
        path_and_query: &str,
        content_type: Option<&str>,
        accept: Option<&str>,
        body: &[u8],
        timeout: Option<Duration>,
    ) -> Result<Response<Body>, String> {
        let (name, value) = self.auth_header()?;
        let url = self.api.url(path_and_query);
        let result = match method {
            "GET" => {
                let mut req = agent.get(url)
                    .config().timeout_global(timeout).build()
                    .header(name, value)
                    .header("Cache-Control", "no-store");
                if let Some(a) = accept {
                    req = req.header("Accept", a);
                }
                req.call()
            }
            "DELETE" => agent.delete(url)
                .config().timeout_global(timeout).build()
                .header(name, value)
                .header("Cache-Control", "no-store")
                .call(),
            "POST" => {
                let mut req = agent.post(url)
                    .config().timeout_global(timeout).build()
                    .header(name, value)
                    .header("Cache-Control", "no-store");
                if let Some(ct) = content_type {
                    req = req.header("Content-Type", ct);
                }
                if let Some(a) = accept {
                    req = req.header("Accept", a);
                }
                req.send(body)
            }
            _ => return Err("unsupported proxy method".into()),
        };
        result.map_err(|_| "cannot reach the coordinator API".into())
    }

    pub(crate) fn text(&self, text: &str) -> String {
        let token = self.session_token();
        let redacted = session::redact_token(text, &token);
        terminal::single_line(&redacted).into_owned()
    }

    pub(crate) fn request<T: DeserializeOwned>(&self, path: &str, body: Option<Value>) -> Result<T, HttpError> {
        let Ok((name, value)) = self.auth_header() else {
            return Err(HttpError::Response { status: 401, code: String::new(), message: String::new() });
        };
        let url = self.api.url(path);
        let mut reply = match body {
            Some(body) => self.http.post(url).header(name, value).send_json(body),
            None => self.http.get(url)
                .config().timeout_global(Some(Duration::from_secs(10))).build()
                .header("Cache-Control", "no-store")
                .header(name, value).call(),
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
                UNAUTHORIZED.into()
            } else {
                format!("model catalog unavailable: {}", error.message())
            }
        })
    }

    pub(crate) fn account_label(&self) -> Result<String, String> {
        let token = self.node_token()?;
        let id = if token.node_id.is_empty() {
            "local-node"
        } else {
            token.node_id.get(..12).unwrap_or(&token.node_id)
        };
        Ok(format!("node {}", self.text(id)))
    }
}

const ROOM_REVOKED: &str = "room_access_revoked: access to this room was revoked";

fn room_error(error: room_chat::Failure) -> String {
    match error.1 {
        "room_access_revoked" => ROOM_REVOKED.into(),
        "unauthorized" => UNAUTHORIZED.into(),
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

struct ChatTrace {
    enabled: bool,
    client_id: String,
    started: Instant,
}

impl ChatTrace {
    fn new(enabled: bool) -> Self {
        static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        let started = Instant::now();
        let time = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let client_id = format!("{:x}-{:x}-{:x}", std::process::id(), time.as_nanos(), SEQUENCE.fetch_add(1, Ordering::Relaxed));
        Self { enabled, client_id, started }
    }

    fn log(&self, event: &str, code: &str) {
        if self.enabled {
            eprintln!("chat event={event} client_request={} elapsed_ms={} code={code}",
                self.client_id, self.started.elapsed().as_millis());
        }
    }
}

struct Chat {
    account: Account,
    target: Target,
    architecture: Option<String>,
    debug: bool,
}

impl Chat {
    fn answer(
        &self,
        agent: &Agent,
        messages: &[Message],
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<String>, String> {
        if request_body(self.target.id(), messages).len() > MAX_CHAT_HISTORY {
            return Err("the question exceeds the 1 MiB chat request limit".into());
        }
        self.account.ensure_auth()?;
        self.target.recheck(&self.account, agent).map_err(room_error)?;
        let trace = ChatTrace::new(self.debug);
        trace.log("send", "-");
        trace.log("wait", "-");
        let local_cancel = AtomicBool::new(false);
        let stop = cancel.unwrap_or(&local_cancel);
        let reserved = room_chat::Reserved::new(&self.account, agent, self.target.selection(), stop)
            .map_err(room_error)?;
        let result = with_chat_deadline(agent, ROOM_FIRST_DELTA, CHAT_IDLE, stop, |progress| {
            self.stream_room(reserved, agent, messages, stop, cancel.is_some(), progress)
        });
        match result.as_ref().err().map(String::as_str) {
            Some(FIRST_DELTA_TIMEOUT) => trace.log("timeout", "first_delta"),
            Some(NEXT_DELTA_TIMEOUT) => trace.log("timeout", "next_delta"),
            Some(_) => trace.log("end", "error"),
            None => trace.log("end", "ok"),
        }
        result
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
        let token = self.account.session_token();
        let mut emit = |text: &str, done: bool| {
            pending.push_str(text);
            let partial = if done || token.is_empty() {
                0
            } else {
                stream::partial_suffix(pending.split(&token).last().unwrap_or_default(), &token)
            };
            let tail = pending.split_off(pending.len() - partial);
            let ready = std::mem::replace(&mut pending, tail);
            let visible = session::redact_token(&ready, &token);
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
                    UNAUTHORIZED | ROOM_REVOKED | FIRST_DELTA_TIMEOUT | NEXT_DELTA_TIMEOUT |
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
    use serde_json::json;

    const MODEL: &str = "gemma-4-12b";

    fn assistant(content: &str) -> Message {
        Message {
            role: "assistant",
            content: content.into(),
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
    fn node_auth_caches_refreshes_and_redacts_tokens() {
        use std::{
            io::{BufRead, BufReader, Write},
            os::unix::net::UnixListener,
        };

        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("agent.sock");
        let listener = UnixListener::bind(&sock_path).unwrap();
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
        let tok1 = format!("pcn1.nodeabc.{}.sig1", now + 300);
        let tok2 = format!("pcn1.nodeabc.{}.sig2", now + 600);
        let tok1_srv = tok1.clone();
        let tok2_srv = tok2.clone();
        let server = thread::spawn(move || {
            for (tok, exp) in [(tok1_srv, now + 300), (tok2_srv, now + 600)] {
                let (mut peer, _) = listener.accept().unwrap();
                let mut line = String::new();
                BufReader::new(&peer).read_line(&mut line).unwrap();
                assert_eq!(serde_json::from_str::<Value>(&line).unwrap()["op"], "sign_api_token");
                writeln!(peer, "{}", json!({"ok": true, "token": tok, "node_id": "nodeabc123456789", "expires_at": exp})).unwrap();
            }
        });

        let api = Endpoint::parse("http://127.0.0.1:8444").unwrap();
        let socket = Socket::Explicit(sock_path);
        let token = sock::sign_api_token(&socket).unwrap();
        let account = Account {
            api,
            socket,
            cached: Arc::new(Mutex::new(Some(token))),
            http: http(),
        };
        assert_eq!(account.auth_header().unwrap(), ("Authorization", format!("Bearer {tok1}")));
        // Cached hit does not call socket again.
        assert_eq!(account.auth_header().unwrap(), ("Authorization", format!("Bearer {tok1}")));
        assert_eq!(account.text(&format!("leak {tok1}")), "leak [redacted]");
        assert_eq!(account.account_label().unwrap(), "node nodeabc12345");
        assert_eq!(account.cache_scope_key(), "node:nodeabc123456789");
        assert_eq!(account.node_id().unwrap(), "nodeabc123456789");

        // Force near-expiry to trigger refresh.
        account.cached.lock().unwrap().as_mut().unwrap().expires_at = now + 30;
        assert_eq!(account.auth_header().unwrap(), ("Authorization", format!("Bearer {tok2}")));
        assert_eq!(account.cache_scope_key(), "node:nodeabc123456789");
        server.join().unwrap();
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
