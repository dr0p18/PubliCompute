use std::{
    collections::{hash_map::DefaultHasher, HashMap, VecDeque},
    hash::{Hash, Hasher},
    sync::Arc,
    time::{Duration, Instant},
};

use super::tools::ToolCall;

const MAX_TURNS: usize = 512;
const LIFETIME: Duration = Duration::from_secs(20 * 60);

pub(super) fn hash(value: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Context {
    pub model_room: u64,
    pub prefix: u64,
}

pub(super) struct Transcript {
    pub shown: String,
    pub calls: Vec<ToolCall>,
    pub raw_visible: String,
    pub raw_thinking: Option<String>,
    pub raw_assistant: Option<String>,
    pub inline: bool,
    pub signature: Option<String>,
}

#[derive(Default)]
pub(super) struct Thinking<'a> {
    pub text: Option<&'a str>,
    pub signature: Option<&'a str>,
}

impl Transcript {
    fn replay(&self, thinking: Thinking<'_>, strip: bool) -> String {
        if strip {
            return self.raw_visible.clone();
        }
        let same_thinking = match &self.signature {
            Some(signature) => thinking.signature == Some(signature.as_str()),
            None => thinking
                .text
                .zip(self.raw_thinking.as_deref())
                .is_some_and(|(sent, original)| sent.trim() == original.trim()),
        };
        if let Some(raw) = &self.raw_assistant {
            if same_thinking || (self.inline && thinking.text.is_none()) {
                return raw.clone();
            }
        }
        with_thinking(thinking.text, &self.raw_visible)
    }
}

pub(super) fn with_thinking(thinking: Option<&str>, visible: &str) -> String {
    match thinking {
        Some(text) => format!("<think>{text}</think>{visible}"),
        None => visible.to_owned(),
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum TurnKey {
    Text(Context, u64),
    Tool(u64, String, u64),
    Signature(Context, String),
}

impl TurnKey {
    fn new(context: Context, shown: &str, calls: &[ToolCall], signature: Option<&str>) -> Self {
        let text_hash = hash(shown.trim());
        match calls.first() {
            Some(call) => Self::Tool(context.model_room, call.id.clone(), text_hash),
            None => match signature {
                Some(signature) => Self::Signature(context, signature.into()),
                None => Self::Text(context, text_hash),
            },
        }
    }
}

struct Entry {
    expires: Instant,
    transcript: Arc<Transcript>,
}

#[derive(Default)]
pub(super) struct TranscriptCache {
    turns: HashMap<TurnKey, Entry>,
    order: VecDeque<TurnKey>,
}

impl TranscriptCache {
    pub fn remember(
        &mut self,
        context: Context,
        transcript: impl Into<Arc<Transcript>>,
        now: Instant,
    ) {
        let transcript = transcript.into();
        let key = TurnKey::new(
            context,
            &transcript.shown,
            &transcript.calls,
            transcript.signature.as_deref(),
        );
        self.turns.retain(|_, entry| entry.expires > now);
        self.order
            .retain(|candidate| candidate != &key && self.turns.contains_key(candidate));
        if self.order.len() == MAX_TURNS {
            if let Some(oldest) = self.order.pop_front() {
                self.turns.remove(&oldest);
            }
        }
        self.turns.insert(
            key.clone(),
            Entry {
                expires: now + LIFETIME,
                transcript,
            },
        );
        self.order.push_back(key);
    }

    pub fn replay(
        &mut self,
        context: Context,
        shown: &str,
        calls: &[ToolCall],
        thinking: Thinking<'_>,
        strip: bool,
        now: Instant,
    ) -> Option<String> {
        let key = TurnKey::new(context, shown, calls, thinking.signature);
        let entry = self.turns.get(&key)?;
        if entry.expires <= now {
            self.turns.remove(&key);
            self.order.retain(|candidate| candidate != &key);
            return None;
        }
        let previous = &entry.transcript;
        if previous.shown.trim() != shown.trim() || previous.calls != calls {
            return None;
        }
        let text = previous.replay(thinking, strip);
        self.order.retain(|candidate| candidate != &key);
        self.order.push_back(key);
        Some(text)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const CONTEXT: Context = Context {
        model_room: 1,
        prefix: 2,
    };

    fn call(args: &str) -> ToolCall {
        ToolCall::from_history(&json!({"id":"call_example","type":"function",
            "function":{"name":"edit","arguments":args}
        }))
        .unwrap()
    }

    #[test]
    fn replays_exact_bytes_after_json_key_reordering_and_trim() {
        let now = Instant::now();
        let mut cache = TranscriptCache::default();
        let visible = "\n\n here\n<tool_call>original bytes</tool_call> ";
        let assistant = format!("<think>\n notes \n</think>{visible}");
        cache.remember(
            CONTEXT,
            Transcript {
                shown: "\n\n here ".into(),
                calls: vec![call(r#"{"b":2,"a":{"z":0,"a":4}}"#)],
                raw_visible: visible.into(),
                raw_thinking: Some("\n notes \n".into()),
                raw_assistant: Some(assistant.clone()),
                inline: false,
                signature: None,
            },
            now,
        );
        let calls = [call(r#"{ "a": { "a": 4, "z": 0 }, "b": 2 }"#)];
        assert_eq!(
            cache
                .replay(
                    CONTEXT,
                    "here",
                    &calls,
                    Thinking {
                        text: Some("notes"),
                        signature: None
                    },
                    false,
                    now
                )
                .as_deref(),
            Some(assistant.as_str())
        );
        assert_eq!(
            cache
                .replay(CONTEXT, "here", &calls, Thinking::default(), false, now)
                .as_deref(),
            Some(visible)
        );
        assert_eq!(
            cache
                .replay(
                    CONTEXT,
                    "here",
                    &calls,
                    Thinking {
                        text: Some("notes"),
                        signature: None
                    },
                    true,
                    now
                )
                .as_deref(),
            Some(visible)
        );
        assert!(cache
            .replay(CONTEXT, "other", &calls, Thinking::default(), false, now)
            .is_none());
        assert!(cache
            .replay(
                CONTEXT,
                "here",
                &[call(r#"{"b":3}"#)],
                Thinking::default(),
                false,
                now
            )
            .is_none());
    }

    #[test]
    fn expires_turns_and_evicts_the_least_recently_used() {
        let now = Instant::now();
        let mut cache = TranscriptCache::default();
        let save = |cache: &mut TranscriptCache, index: usize| {
            cache.remember(
                CONTEXT,
                Transcript {
                    shown: index.to_string(),
                    calls: Vec::new(),
                    raw_visible: format!(" {index} "),
                    raw_thinking: None,
                    raw_assistant: None,
                    inline: false,
                    signature: None,
                },
                now,
            );
        };
        for index in 0..MAX_TURNS {
            save(&mut cache, index);
        }
        assert_eq!(
            cache
                .replay(CONTEXT, "0", &[], Thinking::default(), false, now)
                .as_deref(),
            Some(" 0 ")
        );
        save(&mut cache, MAX_TURNS);
        assert!(cache
            .replay(CONTEXT, "1", &[], Thinking::default(), false, now)
            .is_none());
        assert!(cache
            .replay(CONTEXT, "0", &[], Thinking::default(), false, now)
            .is_some());
        assert!(cache
            .replay(
                CONTEXT,
                "0",
                &[],
                Thinking::default(),
                false,
                now + LIFETIME
            )
            .is_none());
    }
}
