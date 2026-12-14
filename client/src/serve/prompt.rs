use serde::Serialize;
use serde_json::{json, Value};

use crate::chat::MAX_REQUEST;

use super::{
    cache::{hash, Context},
    http::Error,
    tools::{ToolCall, Tools},
    Model,
};

pub(super) const MAX_MESSAGES: usize = 1000;

pub(super) struct Settings<'a> {
    pub max_tokens: Option<i64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub stop: Vec<&'a str>,
}

#[derive(Serialize)]
struct Message {
    role: String,
    content: String,
}

pub(super) struct Prompt {
    pub body: Vec<u8>,
    pub context: Context,
    pub conversation: u64,
    pub turn: usize,
}

pub(super) fn stop_sequences(stop: &Value) -> Result<Vec<&str>, Error> {
    let sequences = match stop {
        Value::Null => Vec::new(),
        Value::String(text) => vec![text.as_str()],
        Value::Array(values) => values
            .iter()
            .take(4)
            .map(|value| {
                value
                    .as_str()
                    .ok_or_else(|| Error::invalid("stop must contain strings."))
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => {
            return Err(Error::invalid(
                "stop must be a string or an array of strings.",
            ))
        }
    };
    validate_stop_sequences(sequences)
}

pub(super) fn validate_stop_sequences(sequences: Vec<&str>) -> Result<Vec<&str>, Error> {
    if sequences
        .iter()
        .any(|text| text.is_empty() || text.len() > 64)
    {
        return Err(Error::invalid(
            "Each stop sequence must contain between 1 and 64 bytes.",
        ));
    }
    Ok(sequences)
}

pub(super) struct History {
    messages: Vec<Message>,
    pub context: Context,
    conversation: Option<u64>,
    turn: usize,
}

impl History {
    pub fn new(model: &Model) -> Self {
        let model_room = hash((&model.id, &model.room_id));
        Self {
            messages: Vec::new(),
            context: Context {
                model_room,
                prefix: model_room,
            },
            conversation: None,
            turn: 0,
        }
    }

    pub fn push(&mut self, role: &str, content: String, fingerprint: u64) {
        self.context.prefix = hash((self.context.prefix, role, fingerprint));
        if role == "user" {
            self.turn += 1;
            self.conversation.get_or_insert(self.context.prefix);
        }
        self.messages.push(Message {
            role: role.into(),
            content,
        });
    }
    pub fn finish(
        mut self,
        model: &Model,
        tools: &Tools,
        settings: Settings<'_>,
    ) -> Result<Prompt, Error> {
        if let Some(prompt) = tools.prompt() {
            if let Some(system) = self
                .messages
                .first_mut()
                .filter(|message| message.role == "system")
            {
                if system.content.is_empty() {
                    system.content = prompt;
                } else {
                    system.content = format!("{prompt}\n\n{}", system.content);
                }
            } else {
                self.messages.insert(
                    0,
                    Message {
                        role: "system".into(),
                        content: prompt,
                    },
                );
            }
        }
        if self.messages.len() > MAX_MESSAGES {
            return Err(Error::invalid(
                "The request and its tool instructions exceed 1000 messages.",
            ));
        }
        let mut upstream = json!({"model": model.id, "stream": true, "messages": self.messages});
        if let Some(room) = &model.room_id {
            upstream["room_id"] = json!(room);
        }
        if let Some(tokens) = settings.max_tokens {
            if tokens < 1 {
                return Err(Error::invalid(
                    "The maximum completion token count must be positive.",
                ));
            }
            upstream["max_tokens"] = json!(tokens);
        }
        if let Some(temperature) = settings.temperature {
            if !(0.0..=2.0).contains(&temperature) {
                return Err(Error::invalid("temperature must be between 0 and 2."));
            }
            upstream["temperature"] = json!(temperature);
        }
        if let Some(top_p) = settings.top_p {
            if top_p <= 0.0 || top_p > 1.0 {
                return Err(Error::invalid(
                    "top_p must be greater than 0 and at most 1.",
                ));
            }
            upstream["top_p"] = json!(top_p);
        }
        if let Some(top_k) = settings.top_k {
            if !(0..=1000).contains(&top_k) {
                return Err(Error::invalid("top_k must be between 0 and 1000."));
            }
            upstream["top_k"] = json!(top_k);
        }
        if !settings.stop.is_empty() {
            upstream["stop"] = json!(settings.stop);
        }
        let body = upstream.to_string().into_bytes();
        if body.len() > MAX_REQUEST {
            return Err(Error::new(
                413,
                "body_too_large",
                "The chat request exceeds 2 MiB.",
            ));
        }
        Ok(Prompt {
            body,
            context: self.context,
            conversation: self.conversation.unwrap_or(self.context.prefix),
            turn: self.turn,
        })
    }
}

pub(super) fn assistant_fingerprint(content: &str, calls: &[ToolCall]) -> u64 {
    hash((
        content.trim(),
        calls
            .iter()
            .map(|call| (&call.id, &call.name, call.arguments.to_string()))
            .collect::<Vec<_>>(),
    ))
}

pub(super) fn fold_results(mut results: Vec<(Option<&str>, String)>, calls: &[ToolCall]) -> String {
    let position = |id| calls.iter().position(|call| Some(call.id.as_str()) == id);
    if results.iter().all(|(id, _)| position(*id).is_some()) {
        results.sort_by_key(|(id, _)| position(*id));
    }
    results
        .into_iter()
        .map(|(_, text)| format!("<tool_response>\n{text}\n</tool_response>"))
        .collect::<Vec<_>>()
        .join("\n")
}
