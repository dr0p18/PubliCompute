//! Deterministic tool prompt serializer and streaming XML/Hermes-JSON call parser.

use std::{collections::BTreeMap, fmt::Write};

use serde_json::{json, Map, Value};

use crate::chat::stream::partial_suffix;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const PARAMETER: &str = "<parameter=";
const END_PARAMETER: &str = "</parameter>";

const TOOLS_HEADER: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_FOOTER: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

fn function_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

#[derive(Default)]
pub(super) struct Tools {
    functions: BTreeMap<String, Value>,
    instruction: Option<String>,
}

impl Tools {
    pub fn from_request(tools: &Value, choice: &Value) -> Result<Self, &'static str> {
        let entries = match tools {
            Value::Null => &[][..],
            Value::Array(entries) => entries.as_slice(),
            _ => return Err("tools must be an array of functions."),
        };
        let mut functions = BTreeMap::new();
        for entry in entries {
            if entry["type"] != "function" {
                return Err("Only function tools are supported.");
            }
            let mut function = entry["function"].clone();
            let name = function["name"]
                .as_str()
                .filter(|name| function_name(name))
                .ok_or("Every tool needs a valid function name.")?
                .to_owned();
            // Sort keys so identical tool sets render byte-identically for KV-cache hits.
            function.sort_all_objects();
            if functions.insert(name, function).is_some() {
                return Err("Tool function names must be unique.");
            }
        }
        let instruction = match choice {
            Value::Null => None,
            Value::String(choice) if choice == "auto" => None,
            Value::String(choice) if choice == "none" => {
                functions.clear();
                None
            }
            Value::String(choice) if choice == "required" && !functions.is_empty() => {
                Some("You must call at least one of the listed functions.".into())
            }
            Value::String(choice) if choice == "required" => {
                return Err("tool_choice required needs at least one tool.")
            }
            Value::Object(_) if choice["type"] == "function" => {
                let name = choice["function"]["name"]
                    .as_str()
                    .ok_or("tool_choice needs a function name.")?;
                let function = functions
                    .remove(name)
                    .ok_or("tool_choice names an unknown function.")?;
                functions.clear();
                functions.insert(name.to_owned(), function);
                Some(format!("You must call the {name} function."))
            }
            _ => return Err("Invalid tool_choice."),
        };
        Ok(Self {
            functions,
            instruction,
        })
    }

    pub fn required(&self) -> bool {
        self.instruction.is_some()
    }

    pub fn enabled(&self) -> bool {
        !self.functions.is_empty()
    }

    pub fn prompt(&self) -> Option<String> {
        if self.functions.is_empty() {
            return None;
        }
        let mut prompt = TOOLS_HEADER.to_owned();
        for function in self.functions.values() {
            writeln!(
                prompt,
                "{}",
                json!({"type": "function", "function": function})
            )
            .unwrap();
        }
        prompt.push_str(TOOLS_FOOTER);
        if let Some(instruction) = &self.instruction {
            prompt.push_str("\n\n");
            prompt.push_str(instruction);
        }
        Some(prompt)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

impl ToolCall {
    pub fn from_history(call: &Value) -> Result<Self, &'static str> {
        if call["type"] != "function" {
            return Err("Only function tool calls are supported.");
        }
        Self::from_parts(
            &call["id"],
            &call["function"]["name"],
            &call["function"]["arguments"],
        )
    }

    pub fn from_parts(id: &Value, name: &Value, value: &Value) -> Result<Self, &'static str> {
        let id = id
            .as_str()
            .filter(|id| !id.is_empty())
            .ok_or("A tool call needs an id.")?;
        let name = name
            .as_str()
            .filter(|name| function_name(name))
            .ok_or("A tool call needs a valid function name.")?;
        let mut arguments = match value {
            Value::Object(_) => value.clone(),
            Value::String(text) => {
                serde_json::from_str(text).map_err(|_| "Tool arguments must be a JSON object.")?
            }
            _ => return Err("Tool arguments must be a JSON object."),
        };
        let object = arguments
            .as_object()
            .ok_or("Tool arguments must be a JSON object.")?;
        if object.keys().any(|key| !parameter_name(key)) {
            return Err("A tool argument has an invalid parameter name.");
        }
        arguments.sort_all_objects();
        Ok(Self {
            id: id.into(),
            name: name.into(),
            arguments,
        })
    }

    pub fn openai(&self) -> Value {
        json!({"id": self.id, "type": "function", "function": {
            "name": self.name, "arguments": self.arguments.to_string()
        }})
    }

    pub fn write_prompt(&self, out: &mut String) {
        writeln!(out, "{OPEN}\n<function={}>", self.name).unwrap();
        for (key, value) in self
            .arguments
            .as_object()
            .expect("tool arguments are an object")
        {
            writeln!(out, "{PARAMETER}{key}>").unwrap();
            match value {
                Value::String(text) => out.push_str(text),
                _ => write!(out, "{value}").unwrap(),
            }
            writeln!(out, "\n{END_PARAMETER}").unwrap();
        }
        write!(out, "</function>\n{CLOSE}").unwrap();
    }
}

fn parameter_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(['<', '>', '\r', '\n'])
}

pub(super) enum Segment {
    Text(String),
    Call(ToolCall),
}

pub(super) struct ToolCallParser {
    id_prefix: &'static str,
    pending: String,
    in_call: bool,
    scanned: usize,
}

impl Default for ToolCallParser {
    fn default() -> Self {
        Self::new("call")
    }
}

impl ToolCallParser {
    pub fn new(id_prefix: &'static str) -> Self {
        Self {
            id_prefix,
            pending: String::new(),
            in_call: false,
            scanned: 0,
        }
    }

    pub fn push(&mut self, text: &str, tools: &Tools) -> Result<Vec<Segment>, &'static str> {
        if tools.functions.is_empty() {
            return Ok(vec![Segment::Text(text.to_owned())]);
        }
        self.pending.push_str(text);
        let mut segments = Vec::new();
        loop {
            if !self.in_call {
                if let Some(open) = self.pending.find(OPEN) {
                    let rest = self.pending.split_off(open);
                    let visible = std::mem::replace(&mut self.pending, rest);
                    if !visible.is_empty() {
                        segments.push(Segment::Text(visible));
                    }
                    self.in_call = true;
                    self.scanned = OPEN.len();
                } else {
                    let partial = partial_suffix(&self.pending, OPEN);
                    let suffix = self.pending.split_off(self.pending.len() - partial);
                    let visible = std::mem::replace(&mut self.pending, suffix);
                    if !visible.is_empty() {
                        segments.push(Segment::Text(visible));
                    }
                    break;
                }
            }

            let remaining = &self.pending[self.scanned..];
            let Some(close) = remaining.find(CLOSE) else {
                self.scanned = self.pending.len() - partial_suffix(remaining, CLOSE);
                break;
            };
            let close = self.scanned + close;
            self.scanned = close + CLOSE.len();
            // Advance scanned past false </tool_call> tags embedded in args or JSON strings.
            let Some((name, mut arguments)) = parse_call(&self.pending[OPEN.len()..close], tools)
            else {
                continue;
            };
            let rest = self.pending.split_off(self.scanned);
            let block = std::mem::replace(&mut self.pending, rest);
            self.in_call = false;
            if tools.functions.contains_key(&name) {
                arguments.sort_all_objects();
                let random = getrandom::u64().map_err(|_| "Could not generate a tool call ID.")?;
                segments.push(Segment::Call(ToolCall {
                    id: format!("{}_{random:016x}", self.id_prefix),
                    name,
                    arguments,
                }));
            } else {
                segments.push(Segment::Text(block));
            }
        }
        Ok(segments)
    }

    pub fn in_call(&self) -> bool {
        self.in_call
    }

    pub fn finish(self) -> String {
        self.pending
    }
}

fn parse_call(body: &str, tools: &Tools) -> Option<(String, Value)> {
    let body = body.trim();
    if body.starts_with('{') {
        let call: Value = serde_json::from_str(body).ok()?;
        let name = call["name"].as_str()?;
        let mut args = match &call["arguments"] {
            Value::Object(_) => call["arguments"].clone(),
            Value::String(text) => serde_json::from_str(text).ok()?,
            _ => return None,
        };
        for (key, value) in args.as_object_mut()? {
            if !parameter_name(key) {
                return None;
            }
            let schema = tools
                .functions
                .get(name)
                .and_then(|tool| tool["parameters"]["properties"].get(key));
            if let Some(schema) = schema {
                match (schema["type"].as_str(), value.as_str()) {
                    (Some("string"), None) => *value = Value::String(value.to_string()),
                    (_, Some(text)) => *value = coerce(text, Some(schema)),
                    _ => {}
                }
            }
        }
        return Some((name.to_owned(), args));
    }

    let (name, body) = body.strip_prefix("<function=")?.split_once('>')?;
    let mut body = body.strip_suffix("</function>")?.trim_start();
    let mut args = Map::new();
    while !body.is_empty() {
        let (key, rest) = body.strip_prefix(PARAMETER)?.split_once('>')?;
        if !parameter_name(key) {
            return None;
        }
        // Treat </parameter> as real only when followed by EOF or the next <parameter=.
        let (value, next) = rest.match_indices(END_PARAMETER).find_map(|(end, _)| {
            let next = rest[end + END_PARAMETER.len()..].trim_start();
            (next.is_empty() || next.starts_with(PARAMETER)).then(|| (&rest[..end], next))
        })?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let schema = tools
            .functions
            .get(name)
            .and_then(|tool| tool["parameters"]["properties"].get(key));
        if args.insert(key.to_owned(), coerce(value, schema)).is_some() {
            return None;
        }
        body = next;
    }
    Some((name.to_owned(), Value::Object(args)))
}

// Parse non-string JSON values only when schema allows that type; keep strings verbatim.
fn coerce(text: &str, schema: Option<&Value>) -> Value {
    let Some(kind) = schema.map(|schema| &schema["type"]) else {
        return Value::String(text.to_owned());
    };
    let accepts = |name| {
        kind.as_str() == Some(name)
            || kind
                .as_array()
                .is_some_and(|kinds| kinds.iter().any(|kind| kind == name))
    };
    if kind != "string" {
        if let Ok(value) = serde_json::from_str::<Value>(text) {
            let matches = match &value {
                Value::Null => accepts("null"),
                Value::Bool(_) => accepts("boolean"),
                Value::Number(number) => {
                    accepts("number") || (!number.is_f64() && accepts("integer"))
                }
                Value::Array(_) => accepts("array"),
                Value::Object(_) => accepts("object"),
                Value::String(_) => false,
            };
            if matches {
                return value;
            }
        }
    }
    Value::String(text.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Tools {
        Tools::from_request(
            &json!([{"type":"function","function":{
                "name":"edit", "parameters":{"properties":{
                    "code":{"type":"string"}, "path":{"type":"string"}, "count":{"type":"integer"},
                    "options":{"type":"object"}, "enabled":{"type":"boolean"}
                }}
            }}]),
            &Value::Null,
        )
        .unwrap()
    }

    #[test]
    fn streams_split_tags_and_preserves_parameter_bytes() {
        let code = "\n    print(\"<tag></parameter> </tool_call>\")\n    next()\n";
        let input = format!("before{OPEN}\n<function=edit>\n<parameter=code>\n{code}\n</parameter>\n<parameter=path>\n123\n</parameter><parameter=count>7</parameter><parameter=options>{{\"z\":1,\"a\":[2]}}</parameter><parameter=enabled>true</parameter></function>\n{CLOSE}after");
        let mut parser = ToolCallParser::default();
        let tools = tools();
        let mut text = String::new();
        let mut calls = Vec::new();
        for byte in input.as_bytes() {
            for segment in parser
                .push(
                    std::str::from_utf8(std::slice::from_ref(byte)).unwrap(),
                    &tools,
                )
                .unwrap()
            {
                match segment {
                    Segment::Text(part) => text.push_str(&part),
                    Segment::Call(call) => calls.push(call),
                }
            }
        }
        assert_eq!(text, "beforeafter");
        assert!(parser.finish().is_empty());
        assert_eq!(calls.len(), 1);
        assert!(calls[0].id.starts_with("call_") && calls[0].id.len() == 21);
        assert_eq!(
            calls[0].arguments,
            json!({"code":code,"path":"123","count":7,"options":{"a":[2],"z":1},"enabled":true})
        );
    }

    #[test]
    fn accepts_hermes_json_and_flushes_a_truncated_call() {
        let mut parser = ToolCallParser::default();
        let last = "<tool_call>\n<function=edit>";
        let input = format!(
            r#"<tool_call>{{"name":"edit","arguments":{{"code":"{{\"xml\":\"</tool_call>\"}}", "count":"2"}}}}</tool_call>{last}"#
        );
        let segments = parser.push(&input, &tools()).unwrap();
        let [Segment::Call(call)] = segments.as_slice() else {
            panic!("expected a tool call");
        };
        assert_eq!(
            call.arguments,
            json!({"code":"{\"xml\":\"</tool_call>\"}","count":2})
        );
        assert_eq!(parser.finish(), last);
    }

    #[test]
    fn formats_templates_and_tool_choices_deterministically() {
        let specs = json!([{"type":"function","function":{"name":"z","parameters":{"type":"object"}}},
            {"type":"function","function":{"name":"a"}}]);
        assert!(Tools::from_request(&specs, &json!("none"))
            .unwrap()
            .prompt()
            .is_none());
        let auto = Tools::from_request(&specs, &json!("auto"))
            .unwrap()
            .prompt()
            .unwrap();
        let reversed = json!([specs[1], specs[0]]);
        assert_eq!(
            auto,
            Tools::from_request(&reversed, &Value::Null)
                .unwrap()
                .prompt()
                .unwrap()
        );
        assert!(auto.contains("<tools>\n{\"function\":{\"name\":\"a\"},\"type\":\"function\"}\n"));
        assert!(Tools::from_request(&specs, &json!("required"))
            .unwrap()
            .prompt()
            .unwrap()
            .ends_with("listed functions."));
        let forced =
            Tools::from_request(&specs, &json!({"type":"function","function":{"name":"z"}}))
                .unwrap()
                .prompt()
                .unwrap();
        assert!(!forced.contains("\"a\""));
        assert!(forced.ends_with("You must call the z function."));
        let call = ToolCall::from_history(&json!({"id":"id","type":"function","function":{
            "name":"a","arguments":r#"{"z":7,"a":"  code\n"}"#
        }}))
        .unwrap();
        let mut prompt = String::new();
        call.write_prompt(&mut prompt);
        assert_eq!(prompt, "<tool_call>\n<function=a>\n<parameter=a>\n  code\n\n</parameter>\n<parameter=z>\n7\n</parameter>\n</function>\n</tool_call>");
    }
}
