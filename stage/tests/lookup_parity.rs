//! Prompt lookup without a draft model must not change the output. A chain of real
//! stage processes on the CPU runs the same conversations with drafting off and with
//! ngram drafts eight deep that require an exact match of eight tokens.
//!
//! Generate the fixtures with tools/lookup/genera-mini.py, then run with
//! PUBLICOMPUTE_LOOKUP_DIR set to their directory and --ignored.
#![cfg(feature = "llama")]

use publicompute_stage::{
    draft::hybrid_prompt_lookup,
    engine,
    output::{self, RecordConv},
};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

static NATIVE_CHAIN: Mutex<()> = Mutex::new(());

const MAX_TOKENS: usize = 10;
const DEPTH: usize = 8;
/// The fixtures can only answer with these letters.
const ANSWERS: &str = "abcd";
/// A continuation the fixtures can never produce.
const FILLER: &str = "zzzzzzzz";

/// List every possible first answer after the marker, then end on the marker. The
/// first sampled token completes one of those earlier occurrences, and the filler
/// that followed it is proposed and rejected as a whole.
fn repeated(marker: &str) -> String {
    let examples: String = ANSWERS.chars().map(|a| format!("{marker}{a}{FILLER}")).collect();
    format!("{examples}{marker}")
}

/// Like `repeated`, but the character before the final marker differs from the
/// earlier ones, so the longest match is one token short of the minimum.
fn near_miss() -> String {
    let examples: String = ANSWERS.chars().map(|a| format!("8246802{a}{FILLER}")).collect();
    format!("{examples}9246802")
}

/// The fixtures have one token per byte, with the value of the byte as ID.
fn tokens_of(text: &str) -> Vec<i32> {
    text.bytes().map(i32::from).collect()
}

struct Stages(Vec<Child>);

impl Drop for Stages {
    fn drop(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Run the prompts through a chain until the head has written its results.
fn run_chain(model: &str, stages: u32, depth: usize, prompts: &Path, n_prompt: usize, out: &Path) {
    let threads = std::env::var("PUBLICOMPUTE_TEST_THREADS").unwrap_or_else(|_| "2".into());
    let addresses: Vec<_> = {
        let listeners: Vec<_> = (0..stages).map(|_| TcpListener::bind("127.0.0.1:0").unwrap()).collect();
        listeners.iter().map(|socket| socket.local_addr().unwrap().to_string()).collect()
    };
    let (layers, _) = engine::info_gguf(model).unwrap();
    assert_eq!(layers % stages, 0);
    let cut = layers / stages;

    let command = |role: &str, index: u32| {
        let end = if index + 1 == stages { -1 } else { ((index + 1) * cut) as i32 };
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_publicompute-stage"));
        cmd.args([role, "--model", model])
            .args(["--layer-start", &(index * cut).to_string(), "--layer-end", &end.to_string()])
            .args(["--slots", &n_prompt.to_string(), "--groups", "1"])
            .args(["--ctx-per-slot", "256", "--n-batch", "128"])
            .args(["--threads", &threads, "--ngl", "0", "--timeout-s", "60"])
            .args(["--cache-type-k", "q4_0", "--cache-type-v", "q4_0", "--flash-attn", "on"])
            .args(["--draft-max-tokens", &depth.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null());
        cmd
    };

    let mut chain = Stages(Vec::new());
    for index in (1..stages).rev() {
        let tail = index + 1 == stages;
        let mut cmd = command(if tail { "tail" } else { "middle" }, index);
        cmd.args(["--listen", &addresses[index as usize], "--index", &(index + 1).to_string()]);
        if tail {
            cmd.args(["--head-token", &addresses[0]]);
        } else {
            cmd.args(["--next", &addresses[index as usize + 1]]);
        }
        chain.0.push(cmd.spawn().unwrap());
    }

    let mut head = command("head", 0);
    head.args(["--next", &addresses[1], "--listen-token", &addresses[0]])
        .arg("--prompt")
        .arg(prompts)
        .args(["--n-prompt", &n_prompt.to_string(), "--max-tokens", &MAX_TOKENS.to_string()])
        .args(["--temperature", "0", "--draft-source", "ngram"])
        .arg("--output")
        .arg(out);
    if depth > 0 {
        head.args(["--lookup-min-match", "8"]);
    }
    chain.0.push(head.spawn().unwrap());

    let head = chain.0.last_mut().unwrap();
    let deadline = Instant::now() + Duration::from_secs(120);
    let status = loop {
        if let Some(status) = head.try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < deadline, "the head did not finish");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success(), "head exited with {status}");
}

fn results(prefix: &Path) -> (Vec<RecordConv>, serde_json::Value) {
    let records = output::leggi_jsonl(&format!("{}.jsonl", prefix.display())).unwrap();
    let summary = std::fs::read_to_string(format!("{}.summary.json", prefix.display())).unwrap();
    (records, serde_json::from_str(&summary).unwrap())
}

fn check(architecture: &str) {
    let _serial = NATIVE_CHAIN.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::env::var("PUBLICOMPUTE_LOOKUP_DIR")
        .expect("set PUBLICOMPUTE_LOOKUP_DIR to the output of tools/lookup/genera-mini.py");
    let model = Path::new(&dir).join(format!("mini-{architecture}.gguf"));
    assert!(model.is_file(), "missing {}", model.display());
    let model = model.to_str().unwrap();

    let prompts = [("first", repeated("1234567")), ("second", repeated("7654321")), ("near-miss", near_miss())];
    let work = tempfile::tempdir().unwrap();
    let prompt_file = work.path().join("prompts.jsonl");
    let lines: String = prompts
        .iter()
        .map(|(id, text)| format!("{}\n", serde_json::json!({ "id": id, "prompt": text })))
        .collect();
    std::fs::write(&prompt_file, lines).unwrap();

    for stages in [2, 3] {
        let run = |depth: usize| {
            let prefix = work.path().join(format!("stages{stages}-depth{depth}"));
            run_chain(model, stages, depth, &prompt_file, prompts.len(), &prefix);
            results(&prefix)
        };
        let (plain, plain_summary) = run(0);
        assert!(plain_summary.get("draft").is_none(), "the baseline must not draft");

        // The prompts must have the intended shape, otherwise the counters below prove nothing.
        assert_eq!(plain.len(), prompts.len());
        for (id, text) in &prompts {
            let record = plain.iter().find(|r| r.prompt_id == *id).unwrap();
            let prompt = tokens_of(text);
            assert_eq!(record.n_token_prompt as usize, prompt.len(), "{id}: expected one token per byte");
            assert_eq!(record.token.len(), MAX_TOKENS, "{id}");
            assert!(record.token.iter().all(|t| tokens_of(ANSWERS).contains(t)), "{id}: {:?}", record.token);
            if *id == "near-miss" {
                assert!(!hybrid_prompt_lookup(&prompt, &record.token[..1], DEPTH, 7).is_empty());
                // Later steps have no room left for a draft, so only these lengths matter.
                for n in 1..MAX_TOKENS - 1 {
                    assert!(hybrid_prompt_lookup(&prompt, &record.token[..n], DEPTH, 8).is_empty());
                }
            } else {
                assert_eq!(hybrid_prompt_lookup(&prompt, &record.token[..1], DEPTH, 8), tokens_of(FILLER));
            }
        }

        let (drafted, summary) = run(DEPTH);
        let comparison = output::compare(&plain, &drafted).unwrap();
        assert_eq!(drafted.len(), plain.len());
        assert!(comparison.token_identici(), "{stages} stages: tokens differ: {plain:?} {drafted:?}");
        // Drafted rows are decoded in batches of another shape, so allow for rounding.
        assert!(
            comparison.scarto_max() <= 1e-3,
            "{stages} stages: log probabilities differ by {}",
            comparison.scarto_max()
        );

        let draft = &summary["draft"];
        for (id, _) in &prompts {
            let counters = draft["per_conv"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["prompt_id"] == *id)
                .unwrap_or_else(|| panic!("no draft counters for {id}: {draft}"));
            // One proposal of the full depth, rejected at its first token. The head has to
            // rewind all eight rows before it can produce the remaining tokens.
            let (proposals, rows) = if *id == "near-miss" { (0, 0) } else { (1, DEPTH as u64) };
            for (name, expected) in [
                ("lookup_proposals", proposals),
                ("lookup_proposed_tokens", rows),
                ("lookup_accepted_tokens", 0),
                ("proposals", proposals),
                ("proposed_tokens", rows),
                ("accepted_tokens", 0),
                ("discarded_rows", rows),
            ] {
                assert_eq!(counters[name].as_u64(), Some(expected), "{stages} stages, {id}, {name}: {counters}");
            }
        }
    }
}

#[test]
#[ignore = "requires PUBLICOMPUTE_LOOKUP_DIR with the files from tools/lookup/genera-mini.py"]
fn llama_prompt_lookup_matches_plain_decoding() {
    check("llama");
}

#[test]
#[ignore = "requires PUBLICOMPUTE_LOOKUP_DIR with the files from tools/lookup/genera-mini.py"]
fn qwen3_prompt_lookup_matches_plain_decoding() {
    check("qwen3");
}
