use std::{
    io::{self, BufReader},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::Instant,
};

use publicompute_proto::room::FinishReason;
use serde::Serialize;
use serde_json::Value;
use ureq::Agent;

use crate::{
    chat::{
        stream::{partial_suffix, ReasoningSplitter, Segment, Sse},
        with_chat_deadline, ChatTrace, HttpError, CHAT_IDLE, NOT_LOGGED_IN, ROOM_FIRST_DELTA,
    },
    room_chat::{self, Target},
};

use super::{
    cache::Transcript,
    http::Error,
    prompt::{Prompt, Request},
    tools::{self, ToolCall, ToolCallParser, Tools},
    Model, ReasoningMode, State,
};

pub(super) fn write_failed(_: io::Error) -> Error {
    Error::new(
        502,
        "client_write_failed",
        "Could not write the local response.",
    )
}

fn upstream_failed(message: impl Into<String>) -> Error {
    Error::new(502, "upstream_error", message)
}

pub(super) trait Output {
    fn redact_model(&mut self, redact: impl FnOnce(&str) -> String);

    fn start(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn keepalive(&mut self) -> io::Result<()>;
    fn thinking(&mut self, text: &str) -> Result<(), Error>;
    fn text(&mut self, text: &str) -> Result<(), Error>;
    fn tool(&mut self, call: &ToolCall, index: usize) -> Result<(), Error>;

    fn tool_id_prefix(&self) -> &'static str {
        "call"
    }

    fn signature(&self) -> Option<&str> {
        None
    }

    fn separate_blocks(&self) -> bool {
        false
    }
}

pub(super) struct Generation<'a> {
    pub model: &'a Model,
    pub tools: &'a Tools,
    pub prompt: &'a Prompt,
    pub mode: ReasoningMode,
}

pub(super) fn generate(
    state: &State,
    agent: &Agent,
    cancel: &AtomicBool,
    generation: Generation<'_>,
    output: &mut impl Output,
) -> Result<Completion, Error> {
    let Generation {
        model,
        tools,
        prompt,
        mode,
    } = generation;
    let account = &state.account;
    let room_failure = |error: room_chat::Failure| Error::new(error.0, error.1, error.2);
    let reserved = match &model.target {
        Target::Public(_) => None,
        Target::Room(selection) => Some(room_chat::Reserved::new(account, agent, selection, cancel)
            .map_err(room_failure)?),
    };
    let first_limit = if reserved.is_some() { ROOM_FIRST_DELTA } else { CHAT_IDLE };
    let result = with_chat_deadline(agent, first_limit, CHAT_IDLE, cancel, |progress| {
        let mut redactor = Redactor::new(account.session_token(), account.session_token());
        output.redact_model(|model| redactor.text(model));
        let result = (|| match (&prompt.request, reserved) {
            (Request::Room(request), Some(reserved)) => {
                let mut stream = reserved.upload(agent, request, cancel).map_err(room_failure)?;
                output.start().map_err(write_failed)?;
                collect_completion(model, mode, tools, &mut redactor, output, progress, |emit| loop {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(Error::new(502, "client_disconnected", "The local client disconnected."));
                    }
                    match stream.next().map_err(room_failure)? {
                        room_chat::Event::Keepalive => emit(Chunk::Keepalive)?,
                        room_chat::Event::Delta(text) => emit(Chunk::Text(&text))?,
                        room_chat::Event::Final(reason, usage) => {
                            let prompt_tokens = u64::from(usage.prompt_tokens);
                            let completion_tokens = u64::from(usage.completion_tokens);
                            return Ok(End {
                                reason: match reason {
                                    FinishReason::Stop => "stop",
                                    FinishReason::Length => "length",
                                }.into(),
                                usage: Usage {
                                    prompt_tokens,
                                    completion_tokens,
                                    total_tokens: prompt_tokens + completion_tokens,
                                    prompt_tokens_details: PromptUsage { cached_tokens: u64::from(usage.cached_tokens) },
                                },
                                seat: "-".into(),
                            });
                        }
                    }
                })
            }
            (Request::Public(body), None) => {
                account.check_current().map_err(|message| Error::new(401, "unauthorized", message))?;
                let mut trace = ChatTrace::new(false);
                let reply = account.post_chat(agent, body, &mut trace).map_err(upstream_failed)?;
                if !reply.status().is_success() {
                    let HttpError::Response { status, code, message } = account.response_error(reply)
                        else { unreachable!("an HTTP response has a status"); };
                    if status == 401 {
                        return Err(Error::new(status, "unauthorized", NOT_LOGGED_IN));
                    }
                    let code = if code.is_empty() { "upstream_error".into() } else { redactor.text(&code) };
                    let message = if message.is_empty() {
                        format!("The coordinator returned HTTP {status}.")
                    } else {
                        redactor.text(&message)
                    };
                    return Err(Error::new(status, code, message));
                }
                output.start().map_err(write_failed)?;
                read_completion(reply.into_body().into_reader(), model, mode, tools, &mut redactor, output, progress)
            }
            _ => Err(upstream_failed("The prompt and destination do not match.")),
        })();
        Ok(result)
    })
    .map_err(|message| Error::new(504, "timeout", message))?;
    if cancel.load(Ordering::Relaxed) {
        return Err(Error::new(
            502,
            "client_disconnected",
            "The local client disconnected.",
        ));
    }
    let completion = result?;
    if state.verbose && matches!(model.target, Target::Public(_)) {
        eprintln!(
            "conv={:016x} turn={} prompt={} cached={} seat={}",
            prompt.conversation,
            prompt.turn,
            completion.usage.prompt_tokens,
            completion.usage.prompt_tokens_details.cached_tokens,
            completion.seat
        );
    }
    state.cache.lock().unwrap().remember(
        prompt.context.clone(),
        completion.transcript.clone(),
        Instant::now(),
    );
    Ok(completion)
}

pub(super) struct Redactor<'a> {
    secrets: [&'a str; 2],
    pending: String,
}

impl<'a> Redactor<'a> {
    pub(super) fn new(original: &'a str, current: &'a str) -> Self {
        Self {
            secrets: [original, current],
            pending: String::new(),
        }
    }

    fn push(&mut self, text: &str, end: bool) -> String {
        self.pending.push_str(text);
        let mut remaining = self.pending.as_str();
        let mut safe = String::new();
        loop {
            let partial = if end {
                0
            } else {
                self.secrets
                    .iter()
                    .map(|secret| partial_suffix(remaining, secret))
                    .max()
                    .unwrap_or(0)
            };
            let ready = remaining.len() - partial;
            let first = self
                .secrets
                .iter()
                .filter_map(|secret| remaining.find(secret).map(|start| (start, secret.len())))
                .min_by_key(|&(start, length)| (start, std::cmp::Reverse(length)));
            match first {
                Some((start, length)) if start < ready => {
                    safe.push_str(&remaining[..start]);
                    safe.push_str("[redacted]");
                    remaining = &remaining[start + length..];
                }
                _ => {
                    safe.push_str(&remaining[..ready]);
                    let consumed = self.pending.len() - partial;
                    self.pending.drain(..consumed);
                    return safe;
                }
            }
        }
    }

    fn fork(&self) -> Self {
        Self {
            secrets: self.secrets,
            pending: String::new(),
        }
    }

    fn text(&self, text: &str) -> String {
        self.fork().push(text, true)
    }

    fn arguments(&self, value: &mut Value) {
        match value {
            Value::String(text) => *text = self.text(text),
            Value::Array(values) => values.iter_mut().for_each(|value| self.arguments(value)),
            Value::Object(object) => {
                let previous = std::mem::take(object);
                for (key, mut value) in previous {
                    self.arguments(&mut value);
                    object.insert(self.text(&key), value);
                }
            }
            _ => {}
        }
    }
}

#[derive(Default, Serialize)]
pub(super) struct PromptUsage {
    pub cached_tokens: u64,
}

#[derive(Default, Serialize)]
pub(super) struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    total_tokens: u64,
    pub prompt_tokens_details: PromptUsage,
}

impl Usage {
    fn read(value: &Value) -> Self {
        let prompt_tokens = value["prompt_tokens"].as_u64().unwrap_or(0);
        let completion_tokens = value["completion_tokens"].as_u64().unwrap_or(0);
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: value["total_tokens"]
                .as_u64()
                .unwrap_or_else(|| prompt_tokens.saturating_add(completion_tokens)),
            prompt_tokens_details: PromptUsage {
                cached_tokens: value["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or(0),
            },
        }
    }
}

pub(super) struct Completion {
    pub transcript: Arc<Transcript>,
    pub reason: String,
    pub usage: Usage,
    seat: String,
    pub mode: ReasoningMode,
}

struct Answer<'a, 'secret> {
    mode: ReasoningMode,
    tools: &'a Tools,
    parser: ToolCallParser,
    shown: String,
    raw_visible: String,
    thinking: Option<String>,
    calls: Vec<ToolCall>,
    inline_open: bool,
    text_filter: Redactor<'secret>,
    thinking_filter: Redactor<'secret>,
}

impl Answer<'_, '_> {
    fn push(
        &mut self,
        text: &str,
        splitter: &mut ReasoningSplitter,
        redactor: &Redactor<'_>,
        output: &mut impl Output,
    ) -> Result<(), Error> {
        if self.tools.enabled() {
            // Let the tool parser see each tag boundary before interpreting the next one.
            for part in text.split_inclusive('>') {
                if self.parser.in_call() {
                    self.segment(Segment::Text(part.into()), redactor, output)?;
                } else {
                    for segment in splitter.push(part) {
                        self.segment(segment, redactor, output)?;
                    }
                }
            }
        } else {
            for segment in splitter.push(text) {
                self.segment(segment, redactor, output)?;
            }
        }
        Ok(())
    }

    fn content(&mut self, text: &str, output: &mut impl Output) -> Result<(), Error> {
        let safe = self.text_filter.push(text, false);
        self.visible(&safe, output)
    }

    fn reasoning(&mut self, text: &str, output: &mut impl Output) -> Result<(), Error> {
        self.thinking.get_or_insert_with(String::new).push_str(text);
        if self.mode == ReasoningMode::Separate && !text.is_empty() {
            output.thinking(text)?;
        }
        Ok(())
    }

    fn visible(&mut self, text: &str, output: &mut impl Output) -> Result<(), Error> {
        if !text.is_empty() {
            self.shown.push_str(text);
            output.text(text)?;
        }
        Ok(())
    }

    fn segment(
        &mut self,
        segment: Segment,
        redactor: &Redactor<'_>,
        output: &mut impl Output,
    ) -> Result<(), Error> {
        match segment {
            Segment::Reasoning(text) => {
                if output.separate_blocks() && self.mode == ReasoningMode::Separate {
                    self.flush_text(output)?;
                }
                let safe = self.thinking_filter.push(&text, false);
                self.reasoning(&safe, output)?;
                match self.mode {
                    ReasoningMode::Inline => {
                        if !self.inline_open {
                            self.content("<think>", output)?;
                            self.inline_open = true;
                        }
                        self.content(&text, output)?;
                    }
                    _ => {}
                }
            }
            Segment::Text(text) => {
                if output.separate_blocks() {
                    self.flush_thinking(output)?;
                }
                self.close_inline(output)?;
                self.raw_visible.push_str(&text);
                for segment in self
                    .parser
                    .push(&text, self.tools)
                    .map_err(upstream_failed)?
                {
                    match segment {
                        tools::Segment::Text(text) => self.content(&text, output)?,
                        tools::Segment::Call(mut call) => {
                            if output.separate_blocks() {
                                self.flush_text(output)?;
                            }
                            call.name = redactor.text(&call.name);
                            redactor.arguments(&mut call.arguments);
                            output.tool(&call, self.calls.len())?;
                            self.calls.push(call);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // A redactor can hold a suffix while it waits for the rest of a secret.
    // Send it in its own block before moving on.
    fn flush_thinking(&mut self, output: &mut impl Output) -> Result<(), Error> {
        if self.thinking.is_some() {
            let tail = self.thinking_filter.push("", true);
            self.reasoning(&tail, output)?;
        }
        Ok(())
    }

    fn flush_text(&mut self, output: &mut impl Output) -> Result<(), Error> {
        let tail = self.text_filter.push("", true);
        self.visible(&tail, output)
    }

    fn close_inline(&mut self, output: &mut impl Output) -> Result<(), Error> {
        if std::mem::take(&mut self.inline_open) {
            self.content("</think>", output)?;
        }
        Ok(())
    }
}

enum Chunk<'a> {
    Keepalive,
    Text(&'a str),
}

struct End {
    reason: String,
    usage: Usage,
    seat: String,
}

pub(super) fn read_completion(
    stream: impl io::Read,
    model: &Model,
    mode: ReasoningMode,
    tools: &Tools,
    redactor: &mut Redactor<'_>,
    output: &mut impl Output,
    progress: &mpsc::Sender<Instant>,
) -> Result<Completion, Error> {
    let metadata = redactor.fork();
    collect_completion(model, mode, tools, redactor, output, progress, |emit| {
        read_public(stream, &metadata, emit)
    })
}

fn collect_completion(
    model: &Model,
    mode: ReasoningMode,
    tools: &Tools,
    redactor: &mut Redactor<'_>,
    output: &mut impl Output,
    progress: &mpsc::Sender<Instant>,
    feed: impl FnOnce(&mut dyn FnMut(Chunk<'_>) -> Result<(), Error>) -> Result<End, Error>,
) -> Result<Completion, Error> {
    let mut splitter = ReasoningSplitter::new(model.id(), model.architecture.as_deref());
    let implicit = splitter.hidden();
    let mut answer = Answer {
        mode,
        tools,
        parser: ToolCallParser::new(output.tool_id_prefix()),
        shown: String::new(),
        raw_visible: String::new(),
        thinking: None,
        calls: Vec::new(),
        inline_open: false,
        text_filter: redactor.fork(),
        thinking_filter: redactor.fork(),
    };
    let mut raw = String::new();
    let End { mut reason, usage, seat } = feed(&mut |chunk| match chunk {
        Chunk::Keepalive => output.keepalive().map_err(write_failed),
        Chunk::Text(text) => {
            let _ = progress.send(Instant::now());
            let text = redactor.push(text, false);
            raw.push_str(&text);
            answer.push(&text, &mut splitter, redactor, output)
        }
    })?;
    let tail = redactor.push("", true);
    raw.push_str(&tail);
    answer.push(&tail, &mut splitter, redactor, output)?;
    let unfinished_thinking = splitter.hidden();
    if let Some(segment) = splitter.finish() {
        answer.segment(segment, redactor, output)?;
    }
    answer.flush_thinking(output)?;
    answer.close_inline(output)?;
    let tail = std::mem::take(&mut answer.parser).finish();
    answer.content(&tail, output)?;
    answer.flush_text(output)?;
    if reason == "stop" {
        if !answer.calls.is_empty() {
            reason = "tool_calls".into();
        } else if tools.required() {
            return Err(Error::new(
                502,
                "tool_call_required",
                "The model finished without a required tool call.",
            ));
        }
    }
    let raw_assistant = answer.thinking.as_ref().map(|_| {
        let mut raw = if implicit && !raw.starts_with("<think>") {
            format!("<think>{raw}")
        } else {
            raw
        };
        if unfinished_thinking {
            raw.push_str("</think>");
        }
        raw
    });
    let signature = output
        .signature()
        .filter(|_| {
            mode == ReasoningMode::Separate
                && answer
                    .thinking
                    .as_ref()
                    .is_some_and(|text| !text.is_empty())
        })
        .map(str::to_owned);
    let transcript = Arc::new(Transcript {
        shown: answer.shown,
        calls: answer.calls,
        raw_visible: answer.raw_visible,
        raw_thinking: answer.thinking,
        raw_assistant,
        inline: mode == ReasoningMode::Inline,
        signature,
    });
    Ok(Completion {
        transcript,
        reason,
        usage,
        seat,
        mode,
    })
}

fn read_public(
    stream: impl io::Read,
    redactor: &Redactor<'_>,
    emit: &mut dyn FnMut(Chunk<'_>) -> Result<(), Error>,
) -> Result<End, Error> {
    let mut reader = Sse::new(BufReader::new(stream));
    let mut finish = None;
    let mut usage = Usage::default();
    let mut seat = "-".to_owned();
    loop {
        let mut write_error = None;
        let next = reader.next_with_comments(|comment| {
            if comment == "keepalive" {
                if let Err(error) = emit(Chunk::Keepalive) {
                    write_error = Some(error);
                    return Err(io::Error::other("could not write keepalive"));
                }
                Ok(())
            } else {
                Ok(())
            }
        });
        let (event, data) = match next {
            Ok(Some(event)) => event,
            Ok(None) => {
                return Err(upstream_failed(
                    "The coordinator stream ended before [DONE].",
                ))
            }
            Err(_) if write_error.is_some() => return Err(write_error.unwrap()),
            Err(_) => return Err(upstream_failed("Could not read the coordinator stream.")),
        };
        if event == "publicompute.route" {
            continue;
        }
        if data == "[DONE]" && event != "error" {
            break;
        }
        let value: Value = serde_json::from_str(&data)
            .map_err(|_| upstream_failed("Invalid JSON in the coordinator stream."))?;
        if event == "error" || !value["error"].is_null() {
            return Err(stream_error(&value["error"], redactor));
        }
        let choice = &value["choices"][0];
        if let Some(text) = choice["delta"]["content"]
            .as_str()
            .filter(|text| !text.is_empty())
        {
            emit(Chunk::Text(text))?;
        }
        if let Some(reason) = choice["finish_reason"]
            .as_str()
            .filter(|reason| !reason.is_empty())
        {
            finish = Some(redactor.text(reason));
        }
        if value["usage"].is_object() {
            usage = Usage::read(&value["usage"]);
        }
        let info = &value["publicompute"];
        if let Some(kind) = info["seat_kind"].as_str() {
            seat = crate::chat::terminal::single_line(&redactor.text(kind)).into_owned();
        } else if let Some(free) = info["free_seat"].as_bool() {
            seat = if free { "member" } else { "public" }.into();
        }
    }
    let reason = finish.ok_or_else(|| upstream_failed("The coordinator stream is missing its finish reason."))?;
    Ok(End { reason, usage, seat })
}

fn stream_error(value: &Value, redactor: &Redactor<'_>) -> Error {
    let code = value["code"]
        .as_str()
        .or_else(|| value["type"].as_str())
        .unwrap_or("upstream_error");
    let status = match code {
        "room_access_revoked" | "model_blocked" | "permission_error" => 403,
        "room_chain_not_ready" | "no_capacity" | "no_chain_ready" | "network_full" => 503,
        "context_length_exceeded" | "invalid_request" => 400,
        "too_many_chats" | "rate_limited" | "rate_limit_error" => 429,
        "unauthorized" | "authentication_error" => 401,
        "not_found" | "model_not_found" => 404,
        "timeout" => 504,
        _ => 502,
    };
    let message = value["message"]
        .as_str()
        .unwrap_or("The coordinator could not complete the chat.");
    Error::new(status, redactor.text(code), redactor.text(message))
}
