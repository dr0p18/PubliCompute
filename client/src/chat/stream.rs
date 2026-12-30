//! Bounded SSE line reader, thinking indicator, and reasoning tag splitter (`<think>` / `[THINK]`).

use std::io::{self, BufRead};

pub(super) const UNFINISHED_REASONING: &str = "the stream ended during reasoning";
pub(super) const REASONING_TOKEN_LIMIT: &str = "the token limit was reached during reasoning";

pub(crate) struct Sse<R> {
    reader: R,
    skip_lf: bool,
    line_limit: usize,
}

impl<R: BufRead> Sse<R> {
    pub(crate) fn bounded(reader: R, line_limit: usize) -> Self {
        Self {
            reader,
            skip_lf: false,
            line_limit,
        }
    }

    pub(crate) fn read_line(&mut self, line: &mut Vec<u8>) -> io::Result<bool> {
        line.clear();
        loop {
            let bytes = self.reader.fill_buf()?;
            if bytes.is_empty() {
                return Ok(false);
            }
            // Consume '\n' left behind when a CRLF split across buffer refills.
            if std::mem::take(&mut self.skip_lf) && bytes[0] == b'\n' {
                self.reader.consume(1);
                continue;
            }
            let end = bytes.iter().position(|&c| c == b'\r' || c == b'\n');
            let n = end.unwrap_or(bytes.len());
            if line.len() + n > self.line_limit {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "SSE line exceeds its size limit"));
            }
            line.extend_from_slice(&bytes[..n]);
            self.skip_lf = end.is_some_and(|i| bytes[i] == b'\r');
            self.reader.consume(n + usize::from(end.is_some()));
            if end.is_some() {
                return Ok(true);
            }
        }
    }
}

pub(super) struct Thinking {
    pub(super) terminal: bool,
    pub(super) shown: bool,
}

impl Thinking {
    pub(super) fn update(&mut self, hidden: bool) {
        if self.terminal && hidden != self.shown {
            if hidden {
                eprint!("\rThinking…\x1b[K");
            } else {
                eprint!("\r\x1b[K");
            }
            self.shown = hidden;
        }
    }
}

impl Drop for Thinking {
    fn drop(&mut self) {
        self.update(false);
    }
}

pub(super) fn reasoning_error(hit_limit: Option<bool>) -> String {
    if hit_limit == Some(true) {
        REASONING_TOKEN_LIMIT.into()
    } else {
        UNFINISHED_REASONING.into()
    }
}

const OPEN_THINK: &str = "<think>";
const CLOSE_THINK: &str = "</think>";
const OPEN_BRACKET: &str = "[THINK]";
const CLOSE_BRACKET: &str = "[/THINK]";

// Longest UTF-8-aligned prefix of `pattern` matching a suffix of `text`.
pub(crate) fn partial_suffix(text: &str, pattern: &str) -> usize {
    (1..=pattern.len().saturating_sub(1).min(text.len()))
        .rev()
        .find(|&n| pattern.is_char_boundary(n) && text.ends_with(&pattern[..n]))
        .unwrap_or(0)
}

enum Phase {
    Hidden,
    Visible,
}

#[derive(Clone, Copy)]
enum CloseTag {
    Think,
    Bracket,
}

impl CloseTag {
    fn as_str(self) -> &'static str {
        match self {
            Self::Think => CLOSE_THINK,
            Self::Bracket => CLOSE_BRACKET,
        }
    }
}

fn find_open(text: &str) -> Option<(usize, &'static str, CloseTag)> {
    [
        (OPEN_THINK, CloseTag::Think),
        (OPEN_BRACKET, CloseTag::Bracket),
    ]
    .into_iter()
    .filter_map(|(tag, close)| text.find(tag).map(|idx| (idx, tag, close)))
    .min_by_key(|&(idx, _, _)| idx)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Segment {
    Reasoning(String),
    Text(String),
}

pub(crate) struct ReasoningSplitter {
    phase: Phase,
    close_tag: CloseTag,
    trim_after_reasoning: bool,
    trim_start: bool,
    initial_open: bool,
    pending: String,
}

impl ReasoningSplitter {
    pub(crate) fn new(model: &str, architecture: Option<&str>) -> Self {
        // Only these stage formatters open the reasoning block in the prompt.
        let implicit = model.starts_with("qwen3") || model.starts_with("qwen4")
            || (model.starts_with("custom-")
                && architecture.is_some_and(|arch| matches!(arch, "qwen4exp" | "qwen35moe")));
        Self {
            phase: if implicit { Phase::Hidden } else { Phase::Visible },
            close_tag: CloseTag::Think,
            trim_after_reasoning: false,
            trim_start: false,
            initial_open: implicit,
            pending: String::new(),
        }
    }

    pub(crate) fn strip_explicit(text: &str) -> String {
        let mut splitter = Self::new("", None);
        splitter.push(text).into_iter().chain(splitter.finish()).filter_map(|segment| match segment {
            Segment::Text(text) => Some(text),
            Segment::Reasoning(_) => None,
        }).collect()
    }

    pub(crate) fn hidden(&self) -> bool {
        matches!(self.phase, Phase::Hidden)
    }

    pub(crate) fn close_tag(&self) -> &'static str {
        self.close_tag.as_str()
    }

    fn segment(&self, text: String) -> Segment {
        if self.hidden() { Segment::Reasoning(text) } else { Segment::Text(text) }
    }

    pub(crate) fn push(&mut self, text: &str) -> Vec<Segment> {
        let mut input = std::mem::take(&mut self.pending);
        input.push_str(text);
        let mut text = input.as_str();
        // Strip an optional redundant <think> when the prompt already opened reasoning.
        if self.initial_open {
            if text.len() < OPEN_THINK.len() && OPEN_THINK.starts_with(text) {
                self.pending = input;
                return Vec::new();
            }
            self.initial_open = false;
            text = text.strip_prefix(OPEN_THINK).unwrap_or(text);
        }
        let mut segments = Vec::new();
        loop {
            if self.trim_start {
                text = text.trim_start();
                if text.is_empty() {
                    break;
                }
                self.trim_start = false;
            }
            if self.hidden() {
                let tag = self.close_tag.as_str();
                if let Some((before, after)) = text.split_once(tag) {
                    segments.push(self.segment(before.to_owned()));
                    self.trim_start = self.trim_after_reasoning;
                    self.phase = Phase::Visible;
                    self.close_tag = CloseTag::Think;
                    text = after;
                    continue;
                }
                let partial = partial_suffix(text, tag);
                let (before, suffix) = text.split_at(text.len() - partial);
                self.pending.push_str(suffix);
                if !before.is_empty() {
                    segments.push(self.segment(before.to_owned()));
                }
                break;
            }
            if let Some((idx, tag, close)) = find_open(text) {
                let before = &text[..idx];
                if !before.is_empty() {
                    segments.push(self.segment(before.to_owned()));
                }
                self.phase = Phase::Hidden;
                self.close_tag = close;
                text = &text[idx + tag.len()..];
                continue;
            }
            let partial = partial_suffix(text, OPEN_THINK).max(partial_suffix(text, OPEN_BRACKET));
            let (before, suffix) = text.split_at(text.len() - partial);
            self.pending.push_str(suffix);
            if !before.is_empty() {
                segments.push(self.segment(before.to_owned()));
            }
            break;
        }
        segments
    }

    pub(crate) fn finish(mut self) -> Option<Segment> {
        let pending = std::mem::take(&mut self.pending);
        (!pending.is_empty()).then(|| self.segment(pending))
    }
}

// Keep the terminal's whitespace and progress behavior while sharing tag parsing.
pub(super) struct Reasoning(ReasoningSplitter);

impl Reasoning {
    pub(super) fn new(model: &str, architecture: Option<&str>) -> Self {
        let mut splitter = ReasoningSplitter::new(model, architecture);
        splitter.trim_after_reasoning = true;
        splitter.initial_open = false;
        Self(splitter)
    }

    pub(super) fn hidden(&self) -> bool {
        self.0.hidden()
    }

    pub(super) fn push(&mut self, text: &str) -> String {
        self.0.push(text).into_iter().filter_map(|segment| match segment {
            Segment::Text(text) => Some(text),
            Segment::Reasoning(_) => None,
        }).collect()
    }

    pub(super) fn finish(self) -> String {
        match self.0.finish() {
            Some(Segment::Text(text)) => text,
            _ => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufReader;

    fn strip(model: &str, parts: &[&str]) -> String {
        let mut reasoning = Reasoning::new(model, None);
        let mut answer = String::new();
        for part in parts {
            answer.push_str(&reasoning.push(part));
        }
        answer.push_str(&reasoning.finish());
        answer
    }

    #[test]
    fn reads_split_sse_lines_with_bounded_limit() {
        let mut reader = Sse::bounded(BufReader::new("event: room.record\r\ndata: abc\r\n\r\n".as_bytes()), 1024);
        let mut line = Vec::new();
        assert!(reader.read_line(&mut line).unwrap());
        assert_eq!(line, b"event: room.record");
        assert!(reader.read_line(&mut line).unwrap());
        assert_eq!(line, b"data: abc");
        assert!(reader.read_line(&mut line).unwrap());
        assert!(line.is_empty());
        assert!(!reader.read_line(&mut line).unwrap());
    }

    #[test]
    fn strips_explicit_and_implicit_reasoning_across_chunks() {
        assert_eq!(
            strip("gemma", &["<th", "ink>private</th", "ink>", " \n", "answer"]),
            "answer"
        );
        assert_eq!(strip("qwen3.5-9b", &["思考", "</", "think>\n\n", "answer"]), "answer");
        assert_eq!(strip("qwen3.5-9b", &["<think>explicit", "</think> answer"]), "answer");
        assert_eq!(strip("gemma", &["start <think>secret</think> end"]), "start end");
        assert_eq!(strip("gemma", &["<think>unfinished reasoning"]), "");
        assert_eq!(
            strip("gemma", &["ordinary <th", "reat and <", "end", "<th"]),
            "ordinary <threat and <end<th"
        );
    }

    #[test]
    fn models_with_a_prompt_opening_hide_reasoning_until_the_split_closing_tag() {
        for (model, architecture) in [
            ("qwen4-35b-a3b", None),
            ("custom-42", Some("qwen4exp")),
            ("custom-42", Some("qwen35moe")),
        ] {
            let mut reasoning = Reasoning::new(model, architecture);
            assert!(matches!(reasoning.0.phase, Phase::Hidden));
            assert!(reasoning.push("private notes </th").is_empty());
            assert_eq!(reasoning.push("ink> answer"), "answer");
        }
    }

    #[test]
    fn custom_models_without_a_prompt_opening_stream_text_and_hide_explicit_reasoning() {
        for architecture in [None, Some("llama"), Some("qwen3"), Some("gemma4")] {
            let mut reasoning = Reasoning::new("custom-42", architecture);
            assert!(matches!(reasoning.0.phase, Phase::Visible));
            assert_eq!(reasoning.push("plain answer"), "plain answer");
            assert_eq!(reasoning.push(" continues"), " continues");
            assert!(reasoning.finish().is_empty());

            let mut reasoning = Reasoning::new("custom-42", architecture);
            assert!(reasoning.push("<th").is_empty());
            assert!(reasoning.push("ink>private notes</th").is_empty());
            assert_eq!(reasoning.push("ink> answer"), "answer");
        }
    }

    #[test]
    fn streams_other_models_at_once_and_hides_qwen_until_the_closing_tag() {
        let mut other = Reasoning::new("gemma", None);
        assert_eq!(other.push("plain answer"), "plain answer");
        let mut qwen = Reasoning::new("qwen3.5-9b", None);
        assert!(qwen.push("private notes </thi").is_empty());
        assert_eq!(qwen.push("nk>\n public"), "public");
        assert_eq!(qwen.push(" text"), " text");
        assert!(qwen.finish().is_empty());
    }

    #[test]
    fn splits_mistral_bracket_reasoning_across_chunks_and_strips_explicit() {
        let mut splitter = ReasoningSplitter::new("mistral-5-nano", Some("mistral3"));
        let mut reasoning = String::new();
        let mut text = String::new();
        for chunk in ["pre [TH", "INK]reason ", "</think> still", "[/TH", "INK] answer [TH", "x"] {
            for seg in splitter.push(chunk) {
                match seg {
                    Segment::Reasoning(s) => reasoning.push_str(&s),
                    Segment::Text(s) => text.push_str(&s),
                }
            }
        }
        if let Some(seg) = splitter.finish() {
            match seg {
                Segment::Reasoning(s) => reasoning.push_str(&s),
                Segment::Text(s) => text.push_str(&s),
            }
        }
        assert_eq!(reasoning, "reason </think> still");
        assert_eq!(text, "pre  answer [THx");

        assert_eq!(
            strip("mistral-5-nano", &["[TH", "INK]private[/TH", "INK]\n", " answer"]),
            "answer"
        );
        assert_eq!(
            ReasoningSplitter::strip_explicit("a [THINK]secret[/THINK] b <think>hidden</think> c"),
            "a  b  c"
        );
        assert_eq!(ReasoningSplitter::strip_explicit("[THINK]unfinished"), "");

        let mut unclosed = ReasoningSplitter::new("mistral-5-nano", Some("mistral3"));
        let _ = unclosed.push("[THINK]partial");
        assert!(unclosed.hidden());
        assert_eq!(unclosed.close_tag(), "[/THINK]");

        let mut interleaved = ReasoningSplitter::new("", None);
        let segs = interleaved.push("x <th[THINK]r[/THINK] <think>q</think> [TH");
        assert_eq!(
            segs,
            vec![
                Segment::Text("x <th".into()),
                Segment::Reasoning("r".into()),
                Segment::Text(" ".into()),
                Segment::Reasoning("q".into()),
                Segment::Text(" ".into()),
            ]
        );
        assert_eq!(interleaved.finish(), Some(Segment::Text("[TH".into())));
    }
}
