mod anthropic;
mod cache;
mod completion;
mod http;
mod openai;
mod prompt;
mod tools;

use std::{
    collections::HashMap,
    env, io,
    net::{Shutdown, SocketAddr, TcpListener, TcpStream},
    os::unix::net::UnixStream,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};

use rustix::{
    event::{poll, PollFd, PollFlags},
    io::Errno,
    net::{recv, RecvFlags},
};
use serde_json::{json, Value};
use signal_hook::{
    consts::{SIGINT, SIGTERM},
    low_level, SigId,
};
use publicompute_proto::room::to_base64url;
use ureq::Agent;

use crate::{
    chat::{chat_http, Account},
    custom,
    room_chat::{self, Catalog, Target},
    sock::{self, Socket},
};

use self::{
    cache::{Scope, TranscriptCache},
    http::{Error, Response},
};

const DEFAULT_MODEL: &str = "qwen4-35b-a3b";
const DEFAULT_LISTEN: &str = "127.0.0.1:8421";
const MAX_CONNECTIONS: usize = 32;
const USAGE: &str = "usage: publicompute serve [--listen 127.0.0.1:8421] [--model ID] [--room ROOM_ID] [--strict-model] [--reasoning separate|hide|inline] [--strip-history-thinking] [--api URL] [-v]";

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReasoningMode {
    Separate,
    Hide,
    Inline,
}

struct Options<'a> {
    listen: SocketAddr,
    model: Option<&'a str>,
    room: Option<&'a str>,
    api: Option<&'a str>,
    strict: bool,
    reasoning: ReasoningMode,
    strip_thinking: bool,
    verbose: bool,
}

impl<'a> Options<'a> {
    fn parse(args: &'a [String]) -> Result<Self, String> {
        let mut options = Self {
            listen: DEFAULT_LISTEN.parse().unwrap(),
            model: None,
            room: None,
            api: None,
            strict: false,
            reasoning: ReasoningMode::Separate,
            strip_thinking: false,
            verbose: false,
        };
        let mut args = args.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            let (flag, attached) = arg
                .split_once('=')
                .map_or((arg, None), |(flag, value)| (flag, Some(value)));
            if attached.is_some()
                && !matches!(
                    flag,
                    "--listen" | "--model" | "--room" | "--reasoning" | "--api"
                )
            {
                return Err("unknown serve option, run publicompute serve --help".into());
            }
            let mut value = || {
                attached
                    .or_else(|| args.next())
                    .filter(|s| !s.is_empty() && !s.starts_with("--"))
                    .ok_or_else(|| format!("{flag} needs a value"))
            };
            match flag {
                "--listen" => {
                    let listen = value()?.parse::<SocketAddr>().map_err(|_| {
                        "--listen needs a loopback IP and port, such as 127.0.0.1:8421 or [::1]:8421"
                    })?;
                    if !listen.ip().is_loopback() {
                        return Err("--listen must use a loopback IP address".into());
                    }
                    options.listen = listen;
                }
                "--model" => options.model = Some(custom::normalize_model(value()?)),
                "--room" => options.room = Some(value()?),
                "--api" => options.api = Some(value()?),
                "--strict-model" => options.strict = true,
                "--strip-history-thinking" => options.strip_thinking = true,
                "--reasoning" => {
                    options.reasoning = match value()? {
                        "separate" => ReasoningMode::Separate,
                        "hide" => ReasoningMode::Hide,
                        "inline" => ReasoningMode::Inline,
                        _ => return Err("--reasoning must be separate, hide, or inline".into()),
                    }
                }
                "-v" => options.verbose = true,
                _ => return Err("unknown serve option, run publicompute serve --help".into()),
            }
        }
        Ok(options)
    }
}

#[derive(Clone)]
struct Model {
    target: Target,
    architecture: Option<String>,
    scope: Arc<Scope>,
}

impl Model {
    fn new(account: &Account, catalog: &Catalog, target: Target, architecture: Option<String>) -> Self {
        let (quantization, weights_sha256) = match &target {
            Target::Public(id) => catalog.models.iter().find(|entry| &entry.id == id)
                .map_or((None, None), |entry| (entry.quantization.clone(), entry.weights_sha256.clone())),
            Target::Room(room) => (
                Some(room.quantization.clone()),
                Some(to_base64url(&room.weights_sha256)),
            ),
        };
        let scope = Arc::new(Scope {
            account: cache::hash(account.session_token()),
            room: target.room_id().map(str::to_owned),
            model: target.id().to_owned(),
            quantization,
            weights_sha256,
        });
        Self { target, architecture, scope }
    }

    fn id(&self) -> &str {
        self.target.id()
    }
}

struct State {
    account: Account,
    catalog: Catalog,
    default: Model,
    model_override: bool,
    strict: bool,
    reasoning: ReasoningMode,
    strip_thinking: bool,
    verbose: bool,
    cache: Mutex<TranscriptCache>,
}

impl State {
    fn model(&self, requested: Option<&str>) -> Result<Model, Error> {
        let Some(id) = requested.map(custom::normalize_model) else {
            return Ok(self.default.clone());
        };
        if id == self.default.id() {
            return Ok(self.default.clone());
        }
        if matches!(self.default.target, Target::Public(_)) {
            // A request for a room model must never go to an open chain.
            if let Ok((Target::Public(id), architecture)) = self.catalog.select(Some(id), None) {
                return if self.model_override {
                    Ok(self.default.clone())
                } else {
                    Ok(Model::new(&self.account, &self.catalog, Target::Public(id), architecture))
                };
            }
        }
        // Coding tools send their own model names. Those stay on the default destination.
        if !self.strict && !id.starts_with("custom-")
            && !self.catalog.models.iter().any(|entry| entry.id == id)
        {
            return Ok(self.default.clone());
        }
        Err(Error::new(404, "model_not_found", "The requested model is unavailable on this server."))
    }

    fn chat_model(&self, requested: Option<&str>, agent: &Agent) -> Result<Model, Error> {
        let model = self.model(requested)?;
        // The server stays bound to the login it started with.
        self.account.check_current().map_err(|_| Error::new(401, "unauthorized",
            "The login changed or is missing. Run publicompute login, then restart publicompute serve."))?;
        model.target.recheck(&self.account, agent, requested.map(custom::normalize_model))
            .map_err(|error| Error::new(error.0, error.1, error.2))?;
        Ok(model)
    }

    fn model_list(&self) -> Value {
        let data: Vec<_> = self.catalog.models.iter().filter(|model| match &self.default.target {
            Target::Room(room) => model.room_id.as_deref() == Some(&room.room_id) && model.id == room.model_id,
            Target::Public(_) => model.public() && self.catalog.room_model() != Some(&model.id),
        }).map(|model| json!({
            "id": self.account.text(&model.id), "object": "model", "created": 0,
            "owned_by": if model.room_id.is_some() { "custom" } else { "publicompute" },
        })).collect();
        json!({"object": "list", "data": data})
    }
}

pub(crate) fn run(socket: &Socket, args: &[String]) -> Result<(), String> {
    if matches!(args, [flag] if flag == "-h" || flag == "--help") {
        println!("{USAGE}");
        return Ok(());
    }
    let options = Options::parse(args)?;
    let key = match env::var("PUBLICOMPUTE_SERVE_KEY") {
        Ok(key) if !key.is_empty() => Some(key),
        Ok(_) => return Err("PUBLICOMPUTE_SERVE_KEY must not be empty".into()),
        Err(env::VarError::NotPresent) => None,
        Err(_) => return Err("invalid PUBLICOMPUTE_SERVE_KEY".into()),
    };
    let account = Account::open(options.api)?;
    let catalog = Catalog::load(&account).map_err(|error| error.to_string())?;
    let serving;
    let model_id = if options.model.is_none() && options.room.is_none() && catalog.room_model().is_none() {
        serving = sock::get_status(socket)
            .ok()
            .and_then(|status| status.contribution)
            .filter(|contribution| contribution.room_id.is_none())
            .and_then(|contribution| contribution.serving)
            .filter(|id| !id.is_empty());
        Some(serving.as_deref().unwrap_or(DEFAULT_MODEL))
    } else {
        options.model
    };
    if options.room.is_some()
        && options.model.zip(catalog.room_model()).is_some_and(|(asked, room)| asked != room)
    {
        return Err("--model does not match the model in --room".into());
    }
    let (target, architecture) = catalog.select(model_id, options.room).map_err(|error| error.to_string())?;
    if matches!(target, Target::Room(_)) {
        room_chat::pin(&account).map_err(|error| error.to_string())?;
    }
    let default = Model::new(&account, &catalog, target, architecture);
    let listener = TcpListener::bind(options.listen)
        .map_err(|error| format!("cannot listen on {}: {error}", options.listen))?;
    listener
        .set_nonblocking(true)
        .map_err(|error| error.to_string())?;
    let signals =
        Signals::install().map_err(|error| format!("cannot handle shutdown signals: {error}"))?;
    if default.target.room_id().is_none() {
        eprintln!("privacy: OPEN chain (head and tail hosts can read prompts; use a custom room for private code)");
    }
    let address = listener.local_addr().map_err(|error| error.to_string())?;
    let chain = default.target.room_id().map_or_else(
        || "OPEN chain".into(),
        |room| format!("room {}", account.text(room)),
    );
    eprintln!(
        "OpenAI: POST /v1/chat/completions\nAnthropic: POST /v1/messages and /v1/messages/count_tokens\nlistening on http://{address} (model {}, {chain})",
        account.text(default.id()),
    );
    let state = State {
        account,
        catalog,
        default,
        model_override: options.model.is_some(),
        strict: options.strict,
        reasoning: options.reasoning,
        strip_thinking: options.strip_thinking,
        verbose: options.verbose,
        cache: Mutex::new(TranscriptCache::default()),
    };
    serve(listener, signals, &state, key.as_deref())
        .map_err(|error| format!("serve failed: {error}"))
}

struct Signals {
    read: UnixStream,
    registered: Vec<SigId>,
}

impl Signals {
    fn install() -> io::Result<Self> {
        let (read, write) = UnixStream::pair()?;
        let mut signals = Self {
            read,
            registered: Vec::new(),
        };
        for signal in [SIGINT, SIGTERM] {
            signals
                .registered
                .push(low_level::pipe::register(signal, write.try_clone()?)?);
        }
        Ok(signals)
    }
}

impl Drop for Signals {
    fn drop(&mut self) {
        for &id in &self.registered {
            low_level::unregister(id);
        }
    }
}

struct Active {
    socket: TcpStream,
    agent: Agent,
}

type Connections = Mutex<HashMap<usize, Active>>;

struct Registration<'a>(&'a Connections, usize);

impl Drop for Registration<'_> {
    fn drop(&mut self) {
        if let Some(active) = self.0.lock().unwrap().remove(&self.1) {
            active.agent.shutdown();
        }
    }
}

fn serve(
    listener: TcpListener,
    signals: Signals,
    state: &State,
    key: Option<&str>,
) -> io::Result<()> {
    let connections = Connections::default();
    thread::scope(|scope| {
        let result = (|| {
            let mut sockets = [
                PollFd::new(&signals.read, PollFlags::IN),
                PollFd::new(&listener, PollFlags::IN),
            ];
            let mut next = 0usize;
            loop {
                match poll(&mut sockets, None) {
                    Err(Errno::INTR) => continue,
                    result => {
                        result?;
                    }
                }
                if !sockets[0].revents().is_empty() {
                    return Ok(());
                }
                let stream = match listener.accept() {
                    Ok((stream, _)) => {
                        if stream.set_nonblocking(false).is_err() {
                            continue;
                        }
                        stream
                    }
                    Err(error)
                        if matches!(
                            error.kind(),
                            io::ErrorKind::WouldBlock
                                | io::ErrorKind::Interrupted
                                | io::ErrorKind::ConnectionAborted
                                | io::ErrorKind::ConnectionReset
                        ) =>
                    {
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                let mut active = connections.lock().unwrap();
                if active.len() >= MAX_CONNECTIONS {
                    drop(active);
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(30)));
                    let _ = Response::new(&stream).error(&Error::new(
                        503,
                        "server_busy",
                        "Too many active connections.",
                    ));
                    continue;
                }
                let agent = chat_http();
                let id = next;
                next = next.wrapping_add(1);
                active.insert(
                    id,
                    Active {
                        socket: stream.try_clone()?,
                        agent: agent.clone(),
                    },
                );
                drop(active);
                let registration = Registration(&connections, id);
                thread::Builder::new().spawn_scoped(scope, move || {
                    let _registration = registration;
                    handle(&stream, &agent, state, key);
                })?;
            }
        })();
        drop(listener);
        for (_, active) in connections.lock().unwrap().drain() {
            active.agent.shutdown();
            let _ = active.socket.shutdown(Shutdown::Both);
        }
        result
    })
}

fn handle(stream: &TcpStream, agent: &Agent, state: &State, key: Option<&str>) {
    let mut response = Response::new(stream);
    let mut anthropic_request = false;
    let result = http::read_request(stream, key, |path| {
        anthropic_request = matches!(path, anthropic::MESSAGES | anthropic::COUNT_TOKENS);
    })
    .and_then(|request| {
        if matches!(state.default.target, Target::Room(_)) {
            stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        }
        Ok(request)
    })
    .and_then(
        |request| match (request.method.as_str(), request.path.as_str()) {
            ("GET", "/health") => {
                let model = state.account.text(state.default.id());
                response
                    .json(200, &json!({"ok": true, "model": model}))
                    .map_err(completion::write_failed)
            }
            ("GET", "/v1/models") => response
                .json(200, &state.model_list())
                .map_err(completion::write_failed),
            ("POST", "/v1/chat/completions") => {
                let cancel = AtomicBool::new(false);
                with_disconnect(stream, agent, &cancel, || {
                    openai::complete(state, agent, &cancel, &request.body, &mut response)
                })?
            }
            ("POST", anthropic::MESSAGES) => {
                let cancel = AtomicBool::new(false);
                with_disconnect(stream, agent, &cancel, || {
                    anthropic::complete(state, agent, &cancel, &request.body, &mut response)
                })?
            }
            ("POST", anthropic::COUNT_TOKENS) => {
                anthropic::count_tokens(state, &request.body, &mut response)
            }
            (
                _,
                "/health"
                | "/v1/models"
                | "/v1/chat/completions"
                | anthropic::MESSAGES
                | anthropic::COUNT_TOKENS,
            ) => Err(Error::new(
                405,
                "method_not_allowed",
                "This method is not supported on the endpoint.",
            )),
            _ => Err(Error::new(404, "not_found", "Unknown endpoint.")),
        },
    );
    if let Err(error) = result {
        if !matches!(
            error.code.as_str(),
            "client_write_failed" | "client_disconnected"
        ) {
            let _ = if anthropic_request {
                anthropic::error_response(&mut response, &error)
            } else {
                response.error(&error)
            };
        }
    }
}

fn with_disconnect<T>(
    stream: &TcpStream,
    agent: &Agent,
    cancel: &AtomicBool,
    run: impl FnOnce() -> T,
) -> Result<T, Error> {
    let internal = |_| Error::new(500, "server_error", "Could not watch the local connection.");
    let stream = stream.try_clone().map_err(internal)?;
    thread::scope(|scope| {
        let (watch, done) = UnixStream::pair().map_err(internal)?;
        let agent = agent.clone();
        let watcher = thread::Builder::new()
            .spawn_scoped(scope, move || {
                if disconnected(&stream, &watch) {
                    cancel.store(true, Ordering::Relaxed);
                    agent.shutdown();
                }
            })
            .map_err(internal)?;
        let result = run();
        drop(done);
        watcher.join().expect("disconnect watcher panicked");
        Ok(result)
    })
}

fn disconnected(stream: &TcpStream, done: &UnixStream) -> bool {
    let mut closed = PollFlags::HUP | PollFlags::ERR | PollFlags::NVAL;
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "illumos"
    ))]
    closed.insert(PollFlags::RDHUP);
    let mut sockets = [
        PollFd::new(done, PollFlags::IN),
        PollFd::new(stream, PollFlags::IN | closed),
    ];
    loop {
        match poll(&mut sockets, None) {
            Err(Errno::INTR) => continue,
            Err(_) => return true,
            Ok(_) => {}
        }
        if !sockets[0].revents().is_empty() {
            return false;
        }
        let events = sockets[1].revents();
        if events.intersects(closed) {
            return true;
        }
        if events.contains(PollFlags::IN) {
            let mut extra = [0; 4096];
            // The response closes the connection, so any pipelined requests can be discarded.
            match recv(stream, &mut extra[..], RecvFlags::DONTWAIT) {
                Ok((_, 0)) => return true,
                Ok(_) | Err(Errno::AGAIN | Errno::INTR) => {}
                Err(_) => return true,
            }
        }
    }
}
