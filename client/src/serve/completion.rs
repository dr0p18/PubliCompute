//! Shared streaming completion pipeline: room reservation, deadlines, redaction,
//! reasoning split, tool parsing, and transcript caching.

use std::{
    io,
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
        stream::{partial_suffix, ReasoningSplitter, Segment},
        with_chat_deadline, CHAT_IDLE, ROOM_FIRST_DELTA,
    },
    room_chat,
};

use super::{
    cache::Transcript,
    http::Error,
    prompt::Prompt,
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
    let reserved = room_chat::Reserved::new(account, agent, model.target.selection(), cancel)
        .map_err(room_failure)?;
    let result = with_chat_deadline(agent, ROOM_FIRST_DELTA, CHAT_IDLE, cancel, |progress| {
        let token = account.session_token();
        let mut redactor = Redactor::new(&token, &token);
        // Redact model label before starting SSE headers.
        output.redact_model(|model| redactor.text(model));
        let result = (|| {
            let mut stream = reserved.upload(agent, &prompt.request, cancel).map_err(room_failure)?;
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
                        });
                    }
                }
            })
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
    state.cache.lock().unwrap().remember(
        prompt.context.clone(),
        completion.transcript.clone(),
        Instant::now(),
    );
    Ok(completion)
}

// Holds back any trailing prefix matching a secret so split tokens cannot leak.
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
    pub total_tokens: u64,
    pub prompt_tokens_details: PromptUsage,
}

pub(super) struct Completion {
    pub transcript: Arc<Transcript>,
    pub reason: String,
    pub usage: Usage,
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
            // Split on '>' so ReasoningSplitter and ToolCallParser stay in lockstep on tags.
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

pub(super) enum Chunk<'a> {
    Keepalive,
    Text(&'a str),
}

pub(super) struct End {
    pub reason: String,
    pub usage: Usage,
}

pub(super) fn collect_completion(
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
    let End { mut reason, usage } = feed(&mut |chunk| match chunk {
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
    let close_tag = splitter.close_tag();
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
    // Prepend <think> for implicit-reasoning models and close truncated blocks for clean replay.
    let raw_assistant = answer.thinking.as_ref().map(|_| {
        let mut raw = if implicit && !raw.starts_with("<think>") {
            format!("<think>{raw}")
        } else {
            raw
        };
        if unfinished_thinking {
            raw.push_str(close_tag);
        }
        raw
    });
    // Emit thinking signature only in Separate mode with non-empty thinking.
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
        mode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::room_chat::Target;
    use publicompute_proto::room::Selection;

    struct Sink {
        thinking: String,
        text: String,
    }

    impl Output for Sink {
        fn redact_model(&mut self, redact: impl FnOnce(&str) -> String) {
            let _ = redact("mistral");
        }
        fn keepalive(&mut self) -> io::Result<()> {
            Ok(())
        }
        fn thinking(&mut self, text: &str) -> Result<(), Error> {
            self.thinking.push_str(text);
            Ok(())
        }
        fn text(&mut self, text: &str) -> Result<(), Error> {
            self.text.push_str(text);
            Ok(())
        }
        fn tool(&mut self, _call: &ToolCall, _index: usize) -> Result<(), Error> {
            Ok(())
        }
        fn signature(&self) -> Option<&str> {
            Some("sig")
        }
    }

    fn mistral_model() -> Model {
        Model {
            target: Target(Selection {
                room_id: "room-1".into(),
                model_id: "mistral-5-nano".into(),
                quantization: "Q4".into(),
                weights_sha256: [2; 32],
            }),
            architecture: Some("mistral3".into()),
            scope: Default::default(),
        }
    }

    fn run_mode(mode: ReasoningMode, pieces: &[&str], reason: &str) -> (Completion, Sink) {
        let mut sink = Sink { thinking: String::new(), text: String::new() };
        let (progress, _) = mpsc::channel();
        let completion = collect_completion(
            &mistral_model(),
            mode,
            &Tools::default(),
            &mut Redactor::new("secret-a", "secret-b"),
            &mut sink,
            &progress,
            |emit| {
                for piece in pieces {
                    emit(Chunk::Text(piece))?;
                }
                Ok(End { reason: reason.into(), usage: Usage::default() })
            },
        )
        .unwrap();
        (completion, sink)
    }

    #[test]
    fn handles_mistral_bracket_reasoning_across_modes_and_truncation() {
        let pieces = ["[TH", "INK]notes[/TH", "INK] answer"];
        let (separate, sink) = run_mode(ReasoningMode::Separate, &pieces, "stop");
        assert_eq!(sink.thinking, "notes");
        assert_eq!(sink.text, " answer");
        assert_eq!(separate.transcript.signature.as_deref(), Some("sig"));
        assert_eq!(separate.transcript.raw_assistant.as_deref(), Some("[THINK]notes[/THINK] answer"));

        let (hidden, sink) = run_mode(ReasoningMode::Hide, &pieces, "stop");
        assert_eq!(sink.thinking, "");
        assert_eq!(sink.text, " answer");
        assert_eq!(hidden.transcript.signature, None);

        let (_inline, sink) = run_mode(ReasoningMode::Inline, &pieces, "stop");
        assert_eq!(sink.thinking, "");
        assert_eq!(sink.text, "<think>notes</think> answer");

        let (truncated, _sink) = run_mode(ReasoningMode::Separate, &["[THINK]partial"], "length");
        assert_eq!(truncated.transcript.raw_assistant.as_deref(), Some("[THINK]partial[/THINK]"));
    }
}
