//! Anthropic `/v1/messages` adapter: maps blocks, signed thinking, tools, errors, and SSE.

use std::{
    io,
    sync::{atomic::AtomicBool, Mutex},
    time::Instant,
};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use ureq::Agent;

use crate::chat::stream::ReasoningSplitter;

use super::{
    cache::{hash, Thinking, TranscriptCache},
    completion::{self, write_failed, Completion, Generation, Usage},
    http::{Error, Response},
    prompt::{
        assistant_fingerprint, fold_results, validate_stop_sequences, History, Prompt, Settings,
        MAX_MESSAGES,
    },
    tools::{ToolCall, Tools},
    Model, ReasoningMode, State,
};

pub(super) const MESSAGES: &str = "/v1/messages";
pub(super) const COUNT_TOKENS: &str = "/v1/messages/count_tokens";

#[derive(Deserialize)]
struct Input {
    #[serde(flatten)]
    prompt: PromptInput,
    max_tokens: i64,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    stop_sequences: Option<Vec<String>>,
    thinking: Option<ThinkingMode>,
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize)]
struct PromptInput {
    model: String,
    #[serde(default)]
    system: Value,
    messages: Vec<Message>,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    tool_choice: Value,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ThinkingMode {
    Disabled,
    Enabled,
    Adaptive,
}

#[derive(Deserialize, Serialize)]
struct Message {
    role: Role,
    content: Content,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Role {
    Assistant,
    User,
}

#[derive(Deserialize, Serialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Blocks(Vec<Value>),
}

fn parse<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, Error> {
    serde_json::from_slice(body)
        .map_err(|_| Error::invalid("Invalid Messages request JSON or field types."))
}

fn field<'a>(block: &'a Value, name: &str) -> Result<&'a str, Error> {
    block[name]
        .as_str()
        .ok_or_else(|| Error::invalid(format!("Content block needs a {name} string.")))
}

fn unsupported(block: &Value) -> Error {
    match block["type"].as_str() {
        Some("image" | "document") => Error::invalid("Images and documents are unsupported."),
        _ => Error::invalid("Unsupported content block for this message role."),
    }
}

fn text_content(value: &Value) -> Result<String, Error> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(blocks) => {
            let mut text = String::new();
            for block in blocks {
                if block["type"] != "text" {
                    return Err(unsupported(block));
                }
                text.push_str(field(block, "text")?);
            }
            Ok(text)
        }
        _ => Err(Error::invalid(
            "Expected a string or an array of text blocks.",
        )),
    }
}

impl PromptInput {
    fn model(&self, state: &State) -> Result<Model, Error> {
        if self.model.is_empty() {
            return Err(Error::invalid("model must be a nonempty string."));
        }
        state.model(Some(&self.model))
    }

    fn tools(&self) -> Result<Tools, Error> {
        let mut functions = Vec::new();
        for entry in &self.tools {
            if !entry["input_schema"].is_object() {
                // Skip server-side built-in tools (no input_schema).
                if entry["input_schema"].is_null()
                    && entry["type"].as_str().is_some_and(|kind| kind != "custom")
                {
                    continue;
                }
                return Err(Error::invalid(
                    "Every client tool needs an input_schema object.",
                ));
            }
            let mut function = json!({"name": entry["name"], "parameters": entry["input_schema"]});
            if let Some(description) = entry["description"].as_str() {
                function["description"] = json!(description);
            }
            functions.push(json!({"type": "function", "function": function}));
        }
        let choice = if self.tool_choice.is_null() {
            Value::Null
        } else {
            match self.tool_choice["type"].as_str() {
                Some("auto") => json!("auto"),
                Some("any") => json!("required"),
                Some("none") => json!("none"),
                Some("tool") => {
                    json!({"type": "function", "function": {"name": self.tool_choice["name"]}})
                }
                _ => return Err(Error::invalid("Invalid tool_choice.")),
            }
        };
        Tools::from_request(&json!(functions), &choice).map_err(Error::invalid)
    }

    fn history(
        &self,
        model: &Model,
        cache: &Mutex<TranscriptCache>,
        strip: bool,
    ) -> Result<History, Error> {
        if self.messages.is_empty() || self.messages.len() > MAX_MESSAGES {
            return Err(Error::invalid("Provide between 1 and 1000 messages."));
        }
        let mut history = History::new(model);
        if !self.system.is_null() {
            let system = text_content(&self.system)?;
            let fingerprint = hash(&system);
            history.push("system", system, fingerprint);
        }
        let mut calls = Vec::new();
        for message in &self.messages {
            match message.role {
                Role::Assistant => {
                    let assistant = Assistant::parse(&message.content, strip)?;
                    let thinking = Thinking {
                        text: assistant.thinking.as_deref(),
                        signature: assistant.signature,
                    };
                    let fingerprint = assistant_fingerprint(&assistant.text, &assistant.calls);
                    let replay = cache.lock().unwrap().replay(
                        history.context.clone(),
                        &assistant.text,
                        &assistant.calls,
                        thinking,
                        strip,
                        Instant::now(),
                    );
                    history.push(
                        "assistant",
                        replay.unwrap_or(assistant.rendered),
                        fingerprint,
                    );
                    calls = assistant.calls;
                }
                Role::User => {
                    let text = render_user(&message.content, &calls)?;
                    let fingerprint = hash(&text);
                    history.push("user", text, fingerprint);
                    calls.clear();
                }
            }
        }
        Ok(history)
    }

    // Rough local estimate (2/7 tokens per JSON byte, min 1); avoids tokenizer dep.
    fn count_tokens(&self) -> Result<usize, Error> {
        let system_bytes = text_content(&self.system)?.len();
        let tools_bytes = if self.tools.is_empty() {
            0
        } else {
            serde_json::to_string(&self.tools)
                .expect("tools are JSON values")
                .len()
        };
        let messages_bytes = serde_json::to_string(&self.messages)
            .expect("messages contain only strings and JSON values")
            .len();
        Ok(((system_bytes + tools_bytes + messages_bytes) * 2)
            .div_ceil(7)
            .max(1))
    }
}

#[derive(Default)]
struct Assistant<'a> {
    text: String,
    thinking: Option<String>,
    signature: Option<&'a str>,
    calls: Vec<ToolCall>,
    rendered: String,
}

impl<'a> Assistant<'a> {
    fn parse(content: &'a Content, strip: bool) -> Result<Self, Error> {
        let mut assistant = Self::default();
        match content {
            Content::Text(text) => assistant.push_text(text, strip),
            Content::Blocks(blocks) => {
                for block in blocks {
                    match block["type"].as_str() {
                        Some("text") => assistant.push_text(field(block, "text")?, strip),
                        Some("thinking") => {
                            let text = field(block, "thinking")?;
                            let signature = field(block, "signature")?;
                            // Drop signature if multiple thinking blocks disagree so replay falls back safely.
                            if assistant.thinking.is_none() {
                                assistant.signature = Some(signature);
                            } else if assistant.signature != Some(signature) {
                                assistant.signature = None;
                            }
                            assistant
                                .thinking
                                .get_or_insert_with(String::new)
                                .push_str(text);
                            if !strip {
                                assistant.rendered.push_str("<think>");
                                assistant.rendered.push_str(text);
                                assistant.rendered.push_str("</think>");
                            }
                        }
                        Some("redacted_thinking") => {}
                        Some("tool_use") => {
                            if !block["input"].is_object() {
                                return Err(Error::invalid(
                                    "tool_use input must be a JSON object.",
                                ));
                            }
                            let call =
                                ToolCall::from_parts(&block["id"], &block["name"], &block["input"])
                                    .map_err(Error::invalid)?;
                            call.write_prompt(&mut assistant.rendered);
                            assistant.calls.push(call);
                        }
                        _ => return Err(unsupported(block)),
                    }
                }
            }
        }
        Ok(assistant)
    }

    fn push_text(&mut self, text: &str, strip: bool) {
        self.text.push_str(text);
        if strip {
            self.rendered
                .push_str(&ReasoningSplitter::strip_explicit(text));
        } else {
            self.rendered.push_str(text);
        }
    }
}

fn render_user(content: &Content, calls: &[ToolCall]) -> Result<String, Error> {
    let blocks = match content {
        Content::Blocks(blocks) => blocks,
        Content::Text(text) => return Ok(text.clone()),
    };
    let mut rendered = String::new();
    let mut results = Vec::new();
    for block in blocks {
        match block["type"].as_str() {
            Some("text") => {
                // Flush buffered tool_results before text to preserve block order.
                rendered.push_str(&fold_results(std::mem::take(&mut results), calls));
                rendered.push_str(field(block, "text")?);
            }
            Some("tool_result") => {
                let id = field(block, "tool_use_id")?;
                let mut text = text_content(&block["content"])?;
                if block["is_error"] == true {
                    text.insert_str(0, "[error]\n");
                }
                results.push((Some(id), text));
            }
            _ => return Err(unsupported(block)),
        }
    }
    rendered.push_str(&fold_results(results, calls));
    Ok(rendered)
}

impl Input {
    fn prepare(
        &self,
        model: &Model,
        tools: &Tools,
        cache: &Mutex<TranscriptCache>,
        strip: bool,
    ) -> Result<Prompt, Error> {
        self.prompt.history(model, cache, strip)?.finish(
            model,
            tools,
            Settings {
                max_tokens: Some(self.max_tokens),
                temperature: self.temperature,
                top_p: self.top_p,
                top_k: self.top_k,
                stop: validate_stop_sequences(
                    self.stop_sequences
                        .as_deref()
                        .unwrap_or_default()
                        .iter()
                        .take(4)
                        .map(String::as_str)
                        .collect(),
                )?,
            },
        )
    }
}

pub(super) fn count_tokens(
    state: &State,
    body: &[u8],
    response: &mut Response<'_>,
) -> Result<(), Error> {
    super::http::check_target(body)?;
    let input: PromptInput = parse(body)?;
    input.model(state)?;
    let tokens = input.count_tokens()?;
    response
        .json(200, &json!({"input_tokens": tokens}))
        .map_err(write_failed)
}

pub(super) fn complete(
    state: &State,
    agent: &Agent,
    cancel: &AtomicBool,
    body: &[u8],
    response: &mut Response<'_>,
) -> Result<(), Error> {
    super::http::check_target(body)?;
    let input: Input = parse(body)?;
    if input.prompt.model.is_empty() {
        return Err(Error::invalid("model must be a nonempty string."));
    }
    let model = state.chat_model(Some(&input.prompt.model), agent)?;
    let tools = input.prompt.tools()?;
    let prompt = input.prepare(&model, &tools, &state.cache, state.strip_thinking)?;
    let mode = if matches!(input.thinking, Some(ThinkingMode::Disabled)) {
        ReasoningMode::Hide
    } else {
        state.reasoning
    };
    let random = getrandom::u64()
        .map_err(|_| Error::new(500, "server_error", "Could not generate a message ID."))?;
    let mut output = Output::new(response, input.stream, input.prompt.model, random);
    let completion = completion::generate(
        state,
        agent,
        cancel,
        Generation {
            model: &model,
            tools: &tools,
            prompt: &prompt,
            mode,
        },
        &mut output,
    )?;
    output.finish(&completion)
}

pub(super) fn error_response(response: &mut Response<'_>, error: &Error) -> io::Result<()> {
    let (status, payload) = error_payload(error);
    if response.streaming() {
        response.named_event("error", &payload)
    } else {
        response.json(status, &payload)
    }
}

fn error_payload(error: &Error) -> (u16, Value) {
    let (status, kind) = match (error.status, error.code.as_str()) {
        (400, _) => (400, "invalid_request_error"),
        (_, "too_many_chats" | "rate_limited") | (429, _) => (429, "rate_limit_error"),
        // Map capacity/readiness errors to Anthropic's 529 overloaded_error.
        (_, "network_full" | "no_capacity" | "no_chain_ready" | "room_chain_not_ready")
        | (503 | 529, _) => (529, "overloaded_error"),
        (401, _) => (401, "authentication_error"),
        (403, _) => (403, "permission_error"),
        (404, _) => (404, "not_found_error"),
        (413, _) => (413, "request_too_large"),
        (status @ 400..500, _) => (status, "invalid_request_error"),
        (status, _) => (status, "api_error"),
    };
    let message = if error.code == "context_length_exceeded"
        && !error.message.contains("prompt is too long:")
    {
        format!("prompt is too long: {}", error.message)
    } else {
        error.message.clone()
    };
    (
        status,
        json!({"type": "error", "error": {"type": kind, "message": message}}),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Block {
    Thinking,
    Text,
}

impl Block {
    fn field(self) -> &'static str {
        match self {
            Self::Thinking => "thinking",
            Self::Text => "text",
        }
    }

    fn delta(self) -> &'static str {
        match self {
            Self::Thinking => "thinking_delta",
            Self::Text => "text_delta",
        }
    }
}

struct Output<'a, 'b> {
    response: &'a mut Response<'b>,
    stream: bool,
    id: String,
    model: String,
    signature: String,
    index: usize,
    block: Option<Block>,
    text: String,
    content: Vec<Value>,
}

impl<'a, 'b> Output<'a, 'b> {
    fn new(response: &'a mut Response<'b>, stream: bool, model: String, random: u64) -> Self {
        Self {
            response,
            stream,
            model,
            id: format!("msg_{random:016x}"),
            signature: format!("pc_v1_{random:016x}"),
            index: 0,
            block: None,
            text: String::new(),
            content: Vec::new(),
        }
    }

    fn message(&self, content: Vec<Value>, reason: Option<&str>, usage: Value) -> Value {
        json!({"id": self.id, "type": "message", "role": "assistant", "model": self.model,
            "content": content, "stop_reason": reason, "stop_sequence": null, "usage": usage})
    }

    fn event(&mut self, kind: &str, payload: &Value) -> io::Result<()> {
        self.response.named_event(kind, payload)
    }

    fn block_start(&mut self, content: Value) -> io::Result<()> {
        self.event(
            "content_block_start",
            &json!({
                "type": "content_block_start", "index": self.index, "content_block": content,
            }),
        )
    }

    fn block_delta(&mut self, delta: Value) -> io::Result<()> {
        self.event(
            "content_block_delta",
            &json!({
                "type": "content_block_delta", "index": self.index, "delta": delta,
            }),
        )
    }

    fn block_stop(&mut self) -> io::Result<()> {
        self.event(
            "content_block_stop",
            &json!({"type": "content_block_stop", "index": self.index}),
        )?;
        self.index += 1;
        Ok(())
    }

    fn close_block(&mut self) -> io::Result<()> {
        let Some(block) = self.block.take() else {
            return Ok(());
        };
        if self.stream {
            // Anthropic requires signature_delta before closing a thinking block.
            if block == Block::Thinking {
                self.block_delta(json!({"type": "signature_delta", "signature": self.signature}))?;
            }
            self.block_stop()?;
        } else {
            let field = block.field();
            let mut content = json!({"type": field, (field): std::mem::take(&mut self.text)});
            if block == Block::Thinking {
                content["signature"] = json!(self.signature);
            }
            self.content.push(content);
        }
        Ok(())
    }

    fn delta(&mut self, block: Block, text: &str) -> io::Result<()> {
        let field = block.field();
        if self.block != Some(block) {
            self.close_block()?;
            self.block = Some(block);
            if self.stream {
                self.block_start(json!({"type": field, (field): ""}))?;
            }
        }
        if self.stream {
            self.block_delta(json!({"type": block.delta(), (field): text}))?;
        } else {
            self.text.push_str(text);
        }
        Ok(())
    }

    fn emit_tool(&mut self, call: &ToolCall) -> io::Result<()> {
        self.close_block()?;
        // Streamed tool_use starts with empty input {}, followed by input_json_delta.
        let mut content =
            json!({"type": "tool_use", "id": call.id, "name": call.name, "input": {}});
        if self.stream {
            self.block_start(content)?;
            self.block_delta(
                json!({"type": "input_json_delta", "partial_json": call.arguments.to_string()}),
            )?;
            self.block_stop()?;
        } else {
            content["input"] = call.arguments.clone();
            self.content.push(content);
        }
        Ok(())
    }

    fn finish(&mut self, completion: &Completion) -> Result<(), Error> {
        self.close_block().map_err(write_failed)?;
        let reason = stop_reason(completion);
        let usage = usage(&completion.usage);
        if self.stream {
            self.event(
                "message_delta",
                &json!({"type": "message_delta",
                    "delta": {"stop_reason": reason, "stop_sequence": null}, "usage": usage,
                }),
            )
            .map_err(write_failed)?;
            self.event("message_stop", &json!({"type": "message_stop"}))
                .map_err(write_failed)
        } else {
            let content = std::mem::take(&mut self.content);
            let message = self.message(content, Some(reason), usage);
            self.response.json(200, &message).map_err(write_failed)
        }
    }
}

impl completion::Output for Output<'_, '_> {
    fn redact_model(&mut self, redact: impl FnOnce(&str) -> String) {
        self.model = redact(&self.model);
    }

    fn start(&mut self) -> io::Result<()> {
        if self.stream {
            self.response.start_stream()?;
            let message = self.message(
                Vec::new(),
                None,
                json!({"input_tokens": 0, "output_tokens": 0}),
            );
            self.event(
                "message_start",
                &json!({"type": "message_start", "message": message}),
            )?;
        }
        Ok(())
    }

    fn keepalive(&mut self) -> io::Result<()> {
        if self.stream {
            self.event("ping", &json!({"type": "ping"}))?;
        }
        Ok(())
    }

    fn thinking(&mut self, text: &str) -> Result<(), Error> {
        self.delta(Block::Thinking, text).map_err(write_failed)
    }

    fn text(&mut self, text: &str) -> Result<(), Error> {
        self.delta(Block::Text, text).map_err(write_failed)
    }

    fn tool(&mut self, call: &ToolCall, _: usize) -> Result<(), Error> {
        self.emit_tool(call).map_err(write_failed)
    }

    fn tool_id_prefix(&self) -> &'static str {
        "toolu"
    }

    fn signature(&self) -> Option<&str> {
        Some(&self.signature)
    }

    fn separate_blocks(&self) -> bool {
        true
    }
}

// Anthropic counts cache_read_input_tokens separately from input_tokens.
fn usage(usage: &Usage) -> Value {
    let cached = usage.prompt_tokens_details.cached_tokens;
    json!({"input_tokens": usage.prompt_tokens.saturating_sub(cached),
        "output_tokens": usage.completion_tokens, "cache_read_input_tokens": cached})
}

fn stop_reason(completion: &Completion) -> &'static str {
    if !completion.transcript.calls.is_empty() {
        return "tool_use";
    }
    match completion.reason.as_str() {
        "length" => "max_tokens",
        "stop_sequence" => "stop_sequence",
        _ => "end_turn",
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::Read,
        net::{TcpListener, TcpStream},
        sync::mpsc,
    };

    use super::*;
    use crate::serve::{
        cache::Transcript,
        completion::{collect_completion, Chunk, End, Output as _, PromptUsage, Redactor},
    };
    use publicompute_proto::room::Selection;

    fn model() -> Model {
        Model {
            target: crate::room_chat::Target(Selection {
                room_id: "private".into(),
                model_id: "qwen4-35b-a3b".into(),
                quantization: "Q4".into(),
                weights_sha256: [1; 32],
            }),
            architecture: None,
            scope: Default::default(),
        }
    }

    fn input(fields: Value) -> Input {
        let mut request = json!({
            "model": model().id(), "max_tokens": 64,
            "messages": [{"role": "user", "content": "hello"}],
        });
        request
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        parse(&serde_json::to_vec(&request).unwrap()).unwrap()
    }

    fn upstream(input: &Input, cache: &Mutex<TranscriptCache>, strip: bool) -> Value {
        let tools = input.prompt.tools().unwrap();
        let prompt = input.prepare(&model(), &tools, cache, strip).unwrap();
        serde_json::to_value(prompt.request).unwrap()
    }

    #[test]
    fn normalizes_system_and_sampling_options() {
        for system in [
            json!("be brief"),
            json!([{"type": "text", "text": "be ", "cache_control": {"type": "ephemeral"}},
                   {"type": "text", "text": "brief", "extra": true}]),
        ] {
            let input = input(json!({
                "system": system, "temperature": 0.4, "top_p": 0.9, "top_k": 27,
                "stop_sequences": ["a", "b", "c", "d", "e"],
            }));
            assert_eq!(
                upstream(&input, &Mutex::default(), false),
                json!({
                    "max_tokens": 64,
                    "temperature": 0.4, "top_p": 0.9, "top_k": 27, "stop": ["a", "b", "c", "d"],
                    "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello"}],
                })
            );
        }
        let missing = br#"{"model":"qwen4","messages":[]}"#;
        assert!(parse::<Input>(missing).is_err());
        for fields in [
            json!({"max_tokens": 0}),
            json!({"stop_sequences": [""]}),
            json!({"stop_sequences": ["é".repeat(33)]}),
        ] {
            let result =
                input(fields).prepare(&model(), &Tools::default(), &Mutex::default(), false);
            assert!(matches!(result, Err(error) if error.status == 400));
        }
    }

    #[test]
    fn replays_signed_thinking_with_and_without_tools() {
        for call in [
            None,
            Some(json!({
                "type": "tool_use", "id": "toolu_fixture", "name": "edit",
                "input": {"code": "  indent\n", "z": {"b": 2, "a": 1}},
            })),
        ] {
            let context = input(json!({}))
                .prompt
                .history(&model(), &Mutex::default(), false)
                .unwrap()
                .context;
            let mut blocks = vec![
                json!({"type": "thinking", "thinking": "client changed the text", "signature": "pc_v1_0123456789abcdef"}),
                json!({"type": "redacted_thinking", "data": "ignored"}),
                json!({"type": "text", "text": "ok"}),
            ];
            let has_call = call.is_some();
            blocks.extend(call);
            let content = Content::Blocks(blocks.clone());
            let assistant = Assistant::parse(&content, false).unwrap();
            let raw_visible = if has_call {
                " \nok \n<tool_call>{\"name\":\"edit\",\"arguments\":{\"z\":{\"b\":2,\"a\":1},\"code\":\"  indent\\n\"}}</tool_call>"
            } else {
                " \nok \n"
            };
            let raw_assistant = format!("<think>\n original thinking \n</think>{raw_visible}");
            let cache = Mutex::new(TranscriptCache::default());
            cache.lock().unwrap().remember(
                context,
                Transcript {
                    shown: " \nok \n".into(),
                    calls: assistant.calls,
                    raw_visible: raw_visible.into(),
                    raw_thinking: Some("\n original thinking \n".into()),
                    raw_assistant: Some(raw_assistant.clone()),
                    inline: false,
                    signature: Some("pc_v1_0123456789abcdef".into()),
                },
                Instant::now(),
            );
            let request = |blocks: &[Value]| {
                input(json!({"messages": [
                    {"role":"user", "content":"hello"}, {"role":"assistant", "content":blocks},
                    {"role":"user", "content":[
                        {"type":"tool_result", "tool_use_id":"toolu_fixture", "is_error":true,
                         "content":[{"type":"text","text":"edit "},{"type":"text","text":"failed"}]},
                        {"type":"text", "text":"Try again."},
                    ]},
                ]}))
            };
            let body = upstream(&request(&blocks), &cache, false);
            assert_eq!(body["messages"][1]["content"], raw_assistant);
            assert_eq!(
                body["messages"][2],
                json!({
                    "role": "user", "content": "<tool_response>\n[error]\nedit failed\n</tool_response>Try again.",
                })
            );
            let stripped = upstream(&request(&blocks), &cache, true);
            assert_eq!(stripped["messages"][1]["content"], raw_visible);

            blocks[0]["signature"] = json!("foreign");
            let body = upstream(&request(&blocks), &cache, false);
            let fallback = body["messages"][1]["content"].as_str().unwrap();
            assert!(fallback.starts_with("<think>client changed the text</think>"));
            assert!(!fallback.contains("ignored"));
        }
    }

    #[test]
    fn converts_client_tools_and_choices() {
        let tools = json!([
            {"type": "web_search_20250305", "name": "web_search"},
            {"name": "edit", "description": "Edit a file", "input_schema":{"type":"object"}},
            {"type": "custom", "name": "read", "input_schema":{"type":"object"}},
        ]);
        for (choice, required, edit, read) in [
            (json!({"type":"auto"}), false, true, true),
            (json!({"type":"none"}), false, false, false),
            (json!({"type":"any"}), true, true, true),
            (json!({"type":"tool", "name":"edit"}), true, true, false),
        ] {
            let prompt = input(json!({"tools": tools, "tool_choice": choice})).prompt;
            let tools = prompt.tools().unwrap();
            let text = tools.prompt().unwrap_or_default();
            assert_eq!(tools.required(), required);
            assert_eq!(text.contains("\"name\":\"edit\""), edit);
            assert_eq!(text.contains("\"name\":\"read\""), read);
            assert_eq!(text.contains("Edit a file"), edit);
            assert!(!text.contains("web_search"));
        }
        let bad = input(json!({"tools": tools, "tool_choice":{"type":"tool","name":"web_search"}}));
        assert!(bad.prompt.tools().is_err());
    }

    #[test]
    fn estimates_utf8_bytes_and_rejects_unsupported_media() {
        let prompt: PromptInput =
            parse(r#"{"model":"qwen4","system":"ééé","messages":[]}"#.as_bytes()).unwrap();
        assert_eq!(prompt.count_tokens().unwrap(), 3);
        let empty: PromptInput = parse(br#"{"model":"qwen4","messages":[]}"#).unwrap();
        assert_eq!(empty.count_tokens().unwrap(), 1);
        let tool = json!({"name":"edit","input_schema":{"type":"object"}});
        let message = json!({"role":"user","content":"héllo"});
        let prompt = input(json!({"tools":[tool], "messages":[message]})).prompt;
        let size = (json!([tool]).to_string().len() + json!([message]).to_string().len()) * 2;
        assert_eq!(prompt.count_tokens().unwrap(), size.div_ceil(7));

        for kind in ["image", "document"] {
            let input = input(json!({"messages": [{"role":"user", "content":[{"type":kind}]}]}));
            let result = input.prepare(&model(), &Tools::default(), &Mutex::default(), false);
            assert!(
                matches!(result, Err(error) if error.status == 400 && error.message.contains("Images and documents"))
            );
        }
    }

    #[test]
    fn maps_capacity_context_and_permission_errors() {
        for (status, code, expected, kind) in [
            (503, "network_full", 529, "overloaded_error"),
            (503, "no_capacity", 529, "overloaded_error"),
            (503, "no_chain_ready", 529, "overloaded_error"),
            (503, "room_chain_not_ready", 529, "overloaded_error"),
            (400, "context_length_exceeded", 400, "invalid_request_error"),
            (429, "too_many_chats", 429, "rate_limit_error"),
            (401, "unauthorized", 401, "authentication_error"),
            (403, "room_access_revoked", 403, "permission_error"),
            (404, "model_not_found", 404, "not_found_error"),
        ] {
            let (status, body) = error_payload(&Error::new(status, code, "upstream message"));
            assert_eq!(status, expected);
            let message = if code == "context_length_exceeded" {
                "prompt is too long: upstream message"
            } else {
                "upstream message"
            };
            assert_eq!(
                body,
                json!({"type":"error","error":{"type":kind,"message":message}})
            );
        }
    }

    #[test]
    fn formats_named_sse_with_ordered_blocks_and_usage() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let mut response = Response::new(&server);
        let mut output = Output::new(&mut response, true, "claude-fixture".into(), 42);
        let tools = input(json!({"tools":[{"name":"edit","input_schema":{"type":"object"}}]}))
            .prompt
            .tools()
            .unwrap();
        output.start().unwrap();
        let completion = collect_completion(
            &model(),
            ReasoningMode::Separate,
            &tools,
            &mut Redactor::new("secret", "secret"),
            &mut output,
            &mpsc::channel().0,
            |emit| {
                emit(Chunk::Keepalive)?;
                emit(Chunk::Text("notes</think>ok"))?;
                emit(Chunk::Text("<tool_call>{\"name\":\"edit\",\"arguments\":{}}</tool_call>"))?;
                Ok(End {
                    reason: "stop".into(),
                    usage: Usage {
                        prompt_tokens: 22,
                        completion_tokens: 4,
                        prompt_tokens_details: PromptUsage { cached_tokens: 0 },
                        ..Usage::default()
                    },
                })
            },
        )
        .unwrap();
        output.finish(&completion).unwrap();
        drop(server);
        let mut raw = String::new();
        client.read_to_string(&mut raw).unwrap();
        let (_, events) = raw.split_once("\r\n\r\n").unwrap();
        let events: Vec<_> = events
            .trim_end()
            .split("\n\n")
            .map(|frame| {
                let (event, data) = frame
                    .strip_prefix("event: ")
                    .unwrap()
                    .split_once("\ndata: ")
                    .unwrap();
                let payload: Value = serde_json::from_str(data).unwrap();
                assert_eq!(payload["type"], event);
                (event, payload)
            })
            .collect();
        assert_eq!(
            events.iter().map(|(event, _)| *event).collect::<Vec<_>>(),
            [
                "message_start",
                "ping",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(events[0].1["message"]["model"], "claude-fixture");
        assert_eq!(
            events[5].1["delta"],
            json!({"type":"signature_delta","signature":"pc_v1_000000000000002a"})
        );
        assert_eq!(events[3].1["delta"]["thinking"], "note");
        assert_eq!(events[4].1["delta"]["thinking"], "s");
        for (index, position) in [2, 7, 10].into_iter().enumerate() {
            assert_eq!(events[position].1["index"], index);
        }
        assert_eq!(events[10].1["content_block"]["input"], json!({}));
        assert_eq!(
            events[11].1["delta"],
            json!({"type":"input_json_delta","partial_json":"{}"})
        );
        assert_eq!(
            events[13].1["delta"],
            json!({"stop_reason":"tool_use","stop_sequence":null})
        );
        assert_eq!(
            events[13].1["usage"],
            json!({"input_tokens":22,"output_tokens":4,"cache_read_input_tokens":0})
        );
    }
}
