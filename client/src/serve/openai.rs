//! OpenAI `/v1/chat/completions` adapter: normalizes history, tools, reasoning, and SSE.

use std::{
    io,
    sync::{atomic::AtomicBool, Mutex},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use serde::Deserialize;
use serde_json::{json, Value};
use ureq::Agent;

use crate::chat::stream::ReasoningSplitter;

use super::{
    cache::{hash, with_thinking, Thinking, TranscriptCache},
    completion::{self, write_failed, Completion, Generation, Usage},
    http::{Error, Response},
    prompt::{
        assistant_fingerprint, fold_results, stop_sequences, History, Prompt, Settings,
        MAX_MESSAGES,
    },
    tools::{ToolCall, Tools},
    Model, ReasoningMode, State,
};

#[derive(Deserialize)]
struct Input {
    model: Option<String>,
    messages: Vec<InputMessage>,
    #[serde(default)]
    tools: Value,
    #[serde(default)]
    tool_choice: Value,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    n: Option<u32>,
    max_tokens: Option<i64>,
    max_completion_tokens: Option<i64>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    #[serde(default)]
    stop: Value,
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
struct InputMessage {
    role: String,
    #[serde(default)]
    content: Value,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<Value>>,
    tool_call_id: Option<String>,
}

fn text_content(value: &Value) -> Result<String, Error> {
    match value {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => {
            let mut content = String::new();
            for part in parts {
                if part["type"] != "text" {
                    return Err(Error::invalid("Only text content parts are supported. Images and other media are unsupported."));
                }
                content.push_str(
                    part["text"]
                        .as_str()
                        .ok_or_else(|| Error::invalid("Every text part needs a text string."))?,
                );
            }
            Ok(content)
        }
        _ => Err(Error::invalid(
            "Message content must be a string, null, or an array of text parts.",
        )),
    }
}

fn prepare(
    input: &Input,
    model: &Model,
    tools: &Tools,
    cache: &Mutex<TranscriptCache>,
    strip: bool,
) -> Result<Prompt, Error> {
    if input.n.is_some_and(|n| n != 1) {
        return Err(Error::invalid("Only n=1 is supported."));
    }
    if input.messages.is_empty() || input.messages.len() > MAX_MESSAGES {
        return Err(Error::invalid("Provide between 1 and 1000 messages."));
    }
    let stop = stop_sequences(&input.stop)?;
    let mut history = History::new(model);
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut messages = input.messages.iter().peekable();
    while let Some(message) = messages.next() {
        let content = text_content(&message.content)?;
        match message.role.as_str() {
            "system" | "developer" | "user" => {
                // Room protocol has no developer role; fold into system.
                let role = if message.role == "developer" {
                    "system"
                } else {
                    &message.role
                };
                let fingerprint = hash(&content);
                history.push(role, content, fingerprint);
                calls.clear();
            }
            "assistant" => {
                calls = message
                    .tool_calls
                    .as_deref()
                    .unwrap_or_default()
                    .iter()
                    .map(ToolCall::from_history)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(Error::invalid)?;
                let thinking = message.reasoning_content.as_deref();
                let fingerprint = assistant_fingerprint(&content, &calls);
                let replay = cache.lock().unwrap().replay(
                    history.context.clone(),
                    &content,
                    &calls,
                    Thinking {
                        text: thinking,
                        signature: None,
                    },
                    strip,
                    Instant::now(),
                );
                let content = replay.unwrap_or_else(|| {
                    let content = if strip {
                        ReasoningSplitter::strip_explicit(&content)
                    } else {
                        content
                    };
                    let mut rendered = with_thinking(thinking.filter(|_| !strip), &content);
                    for call in &calls {
                        call.write_prompt(&mut rendered);
                    }
                    rendered
                });
                history.push("assistant", content, fingerprint);
            }
            "tool" => {
                // Fold consecutive tool messages into one user <tool_response> turn.
                let mut results = vec![(message.tool_call_id.as_deref(), content)];
                while let Some(message) = messages.next_if(|next| next.role == "tool") {
                    results.push((
                        message.tool_call_id.as_deref(),
                        text_content(&message.content)?,
                    ));
                }
                let folded = fold_results(results, &calls);
                let fingerprint = hash(&folded);
                history.push("user", folded, fingerprint);
                calls.clear();
            }
            _ => {
                return Err(Error::invalid(
                    "Unknown message role. Use system, developer, user, assistant, or tool.",
                ))
            }
        }
    }
    history.finish(
        model,
        tools,
        Settings {
            max_tokens: input.max_completion_tokens.or(input.max_tokens),
            temperature: input.temperature,
            top_p: input.top_p,
            top_k: input.top_k,
            stop,
        },
    )
}

pub(super) fn complete(
    state: &State,
    agent: &Agent,
    cancel: &AtomicBool,
    body: &[u8],
    response: &mut Response<'_>,
) -> Result<(), Error> {
    super::http::check_target(body)?;
    let input: Input = serde_json::from_slice(body)
        .map_err(|_| Error::invalid("Invalid chat request JSON or field types."))?;
    let model = state.chat_model(input.model.as_deref(), agent)?;
    let tools = Tools::from_request(&input.tools, &input.tool_choice).map_err(Error::invalid)?;
    let prompt = prepare(&input, &model, &tools, &state.cache, state.strip_thinking)?;
    let identifier = getrandom::u64()
        .map_err(|_| Error::new(500, "server_error", "Could not generate a completion ID."))?;
    let mut output = Output {
        response,
        stream: input.stream,
        include_usage: input
            .stream_options
            .is_some_and(|options| options.include_usage),
        id: format!("chatcmpl-{identifier:016x}"),
        model: model.id().to_owned(),
        created: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    };

    let completion = completion::generate(
        state,
        agent,
        cancel,
        Generation {
            model: &model,
            tools: &tools,
            prompt: &prompt,
            mode: state.reasoning,
        },
        &mut output,
    )?;
    output.finish(&completion)
}

struct Output<'a, 'b> {
    response: &'a mut Response<'b>,
    stream: bool,
    include_usage: bool,
    id: String,
    model: String,
    created: u64,
}

impl Output<'_, '_> {
    fn chunk(&mut self, choices: Value, usage: Option<&Usage>) -> io::Result<()> {
        let mut chunk = json!({"id": self.id, "object": "chat.completion.chunk",
            "created": self.created, "model": self.model, "choices": choices});
        if self.include_usage {
            chunk["usage"] = json!(usage);
        }
        self.response.event(&chunk.to_string())
    }

    fn choice(&mut self, delta: Value, finish: Option<&str>) -> io::Result<()> {
        self.chunk(
            json!([{"index": 0, "delta": delta, "finish_reason": finish}]),
            None,
        )
    }

    fn start(&mut self) -> io::Result<()> {
        if !self.response.streaming() {
            self.response.start_stream()?;
            self.choice(json!({"role": "assistant", "content": ""}), None)?;
        }
        Ok(())
    }

    fn delta(&mut self, delta: impl FnOnce() -> Value) -> Result<(), Error> {
        if self.stream {
            self.start()
                .and_then(|_| self.choice(delta(), None))
                .map_err(write_failed)?;
        }
        Ok(())
    }

    fn finish(&mut self, completion: &Completion) -> Result<(), Error> {
        if self.stream {
            self.start().map_err(write_failed)?;
            self.choice(json!({}), Some(&completion.reason))
                .map_err(write_failed)?;
            // Emit usage chunk with empty choices before [DONE].
            if self.include_usage {
                self.chunk(json!([]), Some(&completion.usage))
                    .map_err(write_failed)?;
            }
            return self.response.event("[DONE]").map_err(write_failed);
        }
        let transcript = &completion.transcript;
        let mut message = json!({"role": "assistant", "content": transcript.shown});
        if completion.mode == ReasoningMode::Separate {
            if let Some(thinking) = transcript.raw_thinking.as_deref().filter(|t| !t.is_empty()) {
                message["reasoning_content"] = json!(thinking);
            }
        }
        if !transcript.calls.is_empty() {
            if transcript.shown.is_empty() {
                message["content"] = Value::Null;
            }
            message["tool_calls"] = json!(transcript
                .calls
                .iter()
                .map(ToolCall::openai)
                .collect::<Vec<_>>());
        }
        let body = json!({"id": self.id, "object": "chat.completion", "created": self.created,
            "model": self.model, "choices": [{"index": 0, "message": message, "finish_reason": completion.reason}],
            "usage": completion.usage});
        self.response.json(200, &body).map_err(write_failed)
    }
}

impl completion::Output for Output<'_, '_> {
    fn redact_model(&mut self, redact: impl FnOnce(&str) -> String) {
        // Strip control chars before embedding model ID in JSON/SSE.
        self.model = crate::chat::terminal::single_line(&redact(&self.model)).into_owned();
    }

    fn keepalive(&mut self) -> io::Result<()> {
        if self.stream {
            self.start()?;
            self.response.keepalive()?;
        }
        Ok(())
    }

    fn thinking(&mut self, text: &str) -> Result<(), Error> {
        self.delta(|| json!({"reasoning_content": text}))
    }

    fn text(&mut self, text: &str) -> Result<(), Error> {
        self.delta(|| json!({"content": text}))
    }

    fn tool(&mut self, call: &ToolCall, index: usize) -> Result<(), Error> {
        self.delta(|| {
            let mut value = call.openai();
            value["index"] = json!(index);
            json!({"tool_calls": [value]})
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::completion::{collect_completion, Chunk, End, Redactor};
    use super::*;
    use crate::{chat::stream::Segment, room_chat::Target};
    use publicompute_proto::room::Selection;
    use std::{
        net::{TcpListener, TcpStream},
        sync::mpsc,
    };

    fn model() -> Model {
        Model {
            target: Target(Selection {
                room_id: "private".into(),
                model_id: "qwen4-35b-a3b".into(),
                quantization: "Q4".into(),
                weights_sha256: [1; 32],
            }),
            architecture: None,
            scope: Default::default(),
        }
    }

    fn tools() -> Tools {
        Tools::from_request(
            &json!([{"type":"function","function":{"name":"edit","parameters":{
                "properties":{"code":{"type":"string"}}
            }}}]),
            &Value::Null,
        )
        .unwrap()
    }

    #[test]
    fn normalizes_history_and_applies_coordinator_limits() {
        let model = model();
        let request = json!({
            "messages": [
                {"role":"developer","content":[{"type":"text","text":"be "},{"type":"text","text":"brief"}]},
                {"role":"user","content":"hello"},
                {"role":"assistant","content":null,"reasoning_content":" notes ", "tool_calls":[
                    {"id":"call_example","type":"function","function":{"name":"edit","arguments":"{\"code\":\"  indent\\n\"}"}}
                ]},
                {"role":"tool","content":"first","tool_call_id":"call_example"},
                {"role":"tool","content":"second"}
            ],
            "max_completion_tokens":23,"max_tokens":42,"stop":["a","b","c","d","e"]
        });
        let input: Input = serde_json::from_value(request.clone()).unwrap();
        let prompt = prepare(&input, &model, &tools(), &Mutex::default(), true).unwrap();
        let body = serde_json::to_value(prompt.request).unwrap();
        assert!(body.get("room_id").is_none());
        assert!(body.get("model").is_none());
        assert!(body.get("stream").is_none());
        assert_eq!(body["max_tokens"], 23);
        assert_eq!(body["stop"], json!(["a", "b", "c", "d"]));
        assert_eq!(body["messages"][0]["role"], "system");
        assert!(body["messages"][0]["content"]
            .as_str()
            .unwrap()
            .ends_with("\n\nbe brief"));
        assert_eq!(body["messages"][2]["content"],
            "<tool_call>\n<function=edit>\n<parameter=code>\n  indent\n\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(
            body["messages"][3],
            json!({"role":"user","content":
            "<tool_response>\nfirst\n</tool_response>\n<tool_response>\nsecond\n</tool_response>"})
        );

        for (field, value) in [
            ("n", json!(2)),
            (
                "messages",
                json!([{"role":"user","content":[{"type":"image_url"}]}]),
            ),
        ] {
            let mut bad = request.clone();
            bad[field] = value;
            let input: Input = serde_json::from_value(bad).unwrap();
            assert!(
                matches!(prepare(&input, &model, &Tools::default(), &Mutex::default(), false), Err(error) if error.status == 400)
            );
        }
    }

    #[test]
    fn splits_reasoning_without_losing_whitespace_at_any_tag_boundary() {
        for (model, implicit) in [(model().id().to_owned(), true), ("other".to_owned(), false)] {
            let mut splitter = ReasoningSplitter::new(&model, None);
            let mut reasoning = String::new();
            let mut answer = String::new();
            let input = format!(
                "{}  notes\n</think>\n visible <th",
                if implicit { "" } else { "<think>" }
            );
            let mut parts = Vec::new();
            for byte in input.as_bytes() {
                parts.extend(
                    splitter.push(std::str::from_utf8(std::slice::from_ref(byte)).unwrap()),
                );
            }
            parts.extend(splitter.finish());
            for part in parts {
                match part {
                    Segment::Text(text) => answer.push_str(&text),
                    Segment::Reasoning(text) => reasoning.push_str(&text),
                }
            }
            assert_eq!(reasoning, "  notes\n");
            assert_eq!(answer, "\n visible <th");
        }
    }

    fn read_fixture(
        mode: ReasoningMode,
        tools: &Tools,
        pieces: &[&str],
        finish: &str,
    ) -> Result<Completion, Error> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (socket, _) = listener.accept().unwrap();
        let mut response = Response::new(&socket);
        let mut output = Output {
            response: &mut response,
            stream: false,
            include_usage: false,
            id: "test".into(),
            model: model().id().to_owned(),
            created: 0,
        };
        let (progress, _) = mpsc::channel();
        collect_completion(
            &model(),
            mode,
            tools,
            &mut Redactor::new("abcd", "cdefg"),
            &mut output,
            &progress,
            |emit| {
                for part in pieces {
                    emit(Chunk::Text(part))?;
                }
                Ok(End {
                    reason: finish.into(),
                    usage: Usage::default(),
                })
            },
        )
    }

    #[test]
    fn preserves_literal_thinking_tags_inside_tool_arguments_and_redacts_secrets() {
        let pieces = ["ab", "cd</th", "ink>cd", "efg<tool_call>\n<function=edit>\n",
            "<parameter=code>\n  print('<think>literal</think>')\n</parameter>\n</function>\n</tool_call>"];
        let reply = read_fixture(ReasoningMode::Separate, &tools(), &pieces, "stop").unwrap();
        assert_eq!(reply.transcript.shown, "[redacted]");
        assert_eq!(reply.transcript.raw_thinking.as_deref(), Some("[redacted]"));
        assert_eq!(
            reply.transcript.calls[0].arguments["code"],
            "  print('<think>literal</think>')"
        );
        assert_eq!(reply.reason, "tool_calls");
    }

    #[test]
    fn supports_reasoning_modes_and_returns_a_valid_length_completion() {
        let pieces = ["<th", "ink>notes</th", "ink> answer"];
        for (mode, content) in [
            (ReasoningMode::Hide, " answer"),
            (ReasoningMode::Separate, " answer"),
            (ReasoningMode::Inline, "<think>notes</think> answer"),
        ] {
            let reply = read_fixture(mode, &Tools::default(), &pieces, "stop").unwrap();
            assert_eq!(reply.transcript.shown, content);
            assert_eq!(reply.transcript.raw_thinking.as_deref(), Some("notes"));
        }
        let reply = read_fixture(
            ReasoningMode::Separate,
            &Tools::default(),
            &["still thinking"],
            "length",
        )
        .unwrap();
        assert_eq!(reply.reason, "length");
        assert_eq!(
            reply.transcript.raw_thinking.as_deref(),
            Some("still thinking")
        );
        assert_eq!(reply.transcript.shown, "");
        assert_eq!(
            reply.transcript.raw_assistant.as_deref(),
            Some("<think>still thinking</think>")
        );
        let required = Tools::from_request(
            &json!([{"type":"function","function":{"name":"edit"}}]),
            &json!("required"),
        )
        .unwrap();
        let result = read_fixture(ReasoningMode::Separate, &required, &pieces, "stop");
        assert!(matches!(result, Err(error) if error.code == "tool_call_required"));
    }
}
