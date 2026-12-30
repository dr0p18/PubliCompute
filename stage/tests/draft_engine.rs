//! Exercise draft rewind with a small CPU-loaded weight fixture. Set
//! PUBLICOMPUTE_MINI_GGUF to its path. The tests skip when the variable is
//! unset and fail when it names a missing file.
#![cfg(feature = "llama")]

use publicompute_stage::engine::{slot, Engine, EngineOptions, Row};
use publicompute_stage::kv_cache::{CacheConfig, CacheType, FlashAttn};

/// Token IDs below this bound are valid in every fixture vocabulary.
const ID_LIMIT: i32 = 256;
const PROMPT_LEN: usize = 20;
/// Four input tokens used as a short draft.
const TOKENS: [i32; 4] = [101, 202, 47, 148];
/// Draft rows following the mandatory row in the K8 rollback test.
const K: usize = 8;

fn percorso() -> Option<String> {
    let p = std::env::var_os("PUBLICOMPUTE_MINI_GGUF")?;
    assert!(std::path::Path::new(&p).is_file(), "PUBLICOMPUTE_MINI_GGUF is not a file: {p:?}");
    Some(p.into_string().expect("PUBLICOMPUTE_MINI_GGUF must be valid UTF-8"))
}

fn load_with(p: &str, k: u32, slots: u32, cache: CacheConfig) -> Engine {
    Engine::load(&EngineOptions { model: p.into(), shards: Vec::new(), layer_start: 0, layer_end: -1, ngl: 0, threads: std::env::var("PUBLICOMPUTE_TEST_THREADS").ok().and_then(|x| x.parse().ok()).unwrap_or(2), slots, groups: 1, ctx_per_slot: 256, n_batch: 64, experts: false, max_draft_tokens: k, mtp: false, mtp_model: None, cache, offload_experts_cpu: Default::default(), moe_cache: Default::default() }).unwrap()
}

fn load(p: &str, k: u32) -> Engine {
    load_with(p, k, 1, Default::default())
}

fn prompt(shift: i32) -> Vec<i32> {
    (0..PROMPT_LEN as i32).map(|i| (i * 37 + 11 + shift) % ID_LIMIT).collect()
}

/// Prompt rows of one sequence, with logits for the last one only.
fn prompt_rows(seq: i32, p: &[i32]) -> Vec<Row> {
    p.iter().enumerate().map(|(i, &t)| Row { token: t, pos: i as i32, seq, logits: i + 1 == p.len() }).collect()
}

fn prefill(m: &mut Engine) {
    m.run(&prompt_rows(0, &prompt(0)), None).unwrap();
}

/// Collect one vocabulary row per single-token decode.
fn uno_alla_volta(m: &mut Engine, toks: &[i32], da: i32) -> Vec<Vec<f32>> {
    toks.iter()
        .enumerate()
        .map(|(i, &t)| {
            m.run(&[Row { token: t, pos: da + i as i32, seq: 0, logits: true }], None).unwrap();
            m.logits(0).unwrap().to_vec()
        })
        .collect()
}

fn scarto(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn norma(a: &[f32]) -> f32 {
    a.iter().map(|x| x.abs()).fold(0.0, f32::max)
}

/// Argmax of a row. Every row must be finite: the max-based differences skip
/// NaN and would let it pass unnoticed.
fn greedy(logits: &[f32]) -> i32 {
    assert!(logits.iter().all(|x| x.is_finite()), "non-finite logits");
    logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as i32
}

/// Greedy continuation of one conversation decoded alone, one token at a time.
/// `logits[i]` follows `inputs[i]` and selects `inputs[i + 1]`.
struct Reference {
    inputs: Vec<i32>,
    logits: Vec<Vec<f32>>,
}

fn reference(m: &mut Engine, seq: i32, p: &[i32], steps: usize) -> Reference {
    m.run(&prompt_rows(seq, p), None).unwrap();
    let mut inputs = vec![greedy(m.logits(p.len() - 1).unwrap())];
    let mut logits = Vec::new();
    for i in 0..steps {
        let row = Row { token: inputs[i], pos: (p.len() + i) as i32, seq, logits: true };
        m.run(&[row], None).unwrap();
        let l = m.logits(0).unwrap().to_vec();
        inputs.push(greedy(&l));
        logits.push(l);
    }
    Reference { inputs, logits }
}

/// Logits of one accepted draft row or single-token row.
struct ValidRow {
    slot: usize,
    step: usize,
    draft: bool,
    logits: Vec<f32>,
}

/// Keep row `i` of the last batch, which must continue the reference greedily.
fn keep_row(m: &Engine, i: usize, refs: &[Reference; 2], s: usize, step: usize, draft: bool, out: &mut Vec<ValidRow>) {
    let logits = m.logits(i).unwrap().to_vec();
    assert_eq!(greedy(&logits), refs[s].inputs[step + 1], "slot {s}, token after step {step} (draft batch: {draft})");
    out.push(ValidRow { slot: s, step, draft, logits });
}

/// Accept `accepted[s]` draft tokens of slot s, with both slots in one batch.
/// With `rewind`, the batch carries K tokens per slot and the rejected suffix
/// is then rolled back: the first rejected token differs from the reference and
/// the tokens after it must be discarded as well. Without `rewind`, only the
/// accepted rows are decoded.
fn draft_round(m: &mut Engine, refs: &[Reference; 2], cursor: &mut [usize; 2], accepted: [usize; 2], rewind: bool, out: &mut Vec<ValidRow>) {
    let mut rows = Vec::new();
    let mut first = [0; 2];
    for s in 0..2 {
        first[s] = rows.len();
        for j in 0..=if rewind { K } else { accepted[s] } {
            let i = cursor[s] + j;
            let mut token = refs[s].inputs[i];
            if j == accepted[s] + 1 {
                token = (token + 1) % ID_LIMIT;
            }
            rows.push(Row { token, pos: (PROMPT_LEN + i) as i32, seq: slot(0, s as u32) as i32, logits: true });
        }
    }
    m.run(&rows, None).unwrap();
    for s in 0..2 {
        for j in 0..=accepted[s] {
            keep_row(m, first[s] + j, refs, s, cursor[s] + j, true, out);
        }
    }
    for s in 0..2 {
        cursor[s] += accepted[s] + 1;
        if rewind {
            m.riavvolgi(slot(0, s as u32), (PROMPT_LEN + cursor[s]) as u32).unwrap();
        }
    }
}

/// Decode single tokens for both slots in one batch.
fn plain_steps(m: &mut Engine, refs: &[Reference; 2], cursor: &mut [usize; 2], steps: usize, out: &mut Vec<ValidRow>) {
    for _ in 0..steps {
        let rows: Vec<Row> = (0..2)
            .map(|s| Row { token: refs[s].inputs[cursor[s]], pos: (PROMPT_LEN + cursor[s]) as i32, seq: slot(0, s as u32) as i32, logits: true })
            .collect();
        m.run(&rows, None).unwrap();
        for s in 0..2 {
            keep_row(m, s, refs, s, cursor[s], false, out);
            cursor[s] += 1;
        }
    }
}

/// Run the two-slot K8 schedule on a fresh engine and return its valid rows in
/// decode order. Both values of `rewind` accept the same tokens.
fn k8_schedule(p: &str, cache: CacheConfig, prompts: &[Vec<i32>; 2], refs: &[Reference; 2], rewind: bool) -> Vec<ValidRow> {
    let mut m = load_with(p, K as u32, 2, cache);
    let rows: Vec<Row> = (0..2).flat_map(|s| prompt_rows(slot(0, s as u32) as i32, &prompts[s])).collect();
    m.run(&rows, None).unwrap();
    for s in 0..2 {
        let got = greedy(m.logits((s + 1) * PROMPT_LEN - 1).unwrap());
        assert_eq!(got, refs[s].inputs[0], "slot {s}, first token");
    }

    let mut cursor = [0, 0];
    let mut out = Vec::new();
    // Each slot gets one total and one partial rejection.
    for accepted in [[0, 3], [3, 0]] {
        draft_round(&mut m, refs, &mut cursor, accepted, rewind, &mut out);
        plain_steps(&mut m, refs, &mut cursor, 4, &mut out);
    }
    out
}

/// After truncating the draft suffix, decode one replacement token and
/// compare with an engine that saw only the retained prefix.
#[test]
fn rewind_matches_state_without_draft() {
    let Some(p) = percorso() else { return eprintln!("test model missing; skipping") };
    let mut m = load(&p, 4);
    let t = TOKENS;
    prefill(&mut m);
    let c = uno_alla_volta(&mut m, &[t[0], 77, 88], 20);
    m.svuota_posto(0);
    prefill(&mut m);
    let rows: Vec<Row> = t.iter().enumerate().map(|(i, &x)| Row { token: x, pos: 20 + i as i32, seq: 0, logits: true }).collect();
    m.run(&rows, None).unwrap();
    m.riavvolgi(0, 21).unwrap();
    let b = uno_alla_volta(&mut m, &[77, 88], 21);
    println!("largest difference after rewind: {:e} (logits up to {:e})", scarto(&c[1], &b[0]).max(scarto(&c[2], &b[1])), norma(&c[1]));
    assert!(scarto(&c[1], &b[0]) < 1e-4, "token logits at position 21 after rewind");
    assert!(scarto(&c[2], &b[1]) < 1e-4, "token logits at position 22 after rewind");
}

/// Reject drafts totally and partially on two slots sharing each batch, with
/// quantized attention caches. The K0 references never see a draft and decode
/// each slot alone, so a leftover draft or a row of the other slot would show.
/// A K8 control decodes only the accepted rows and never rewinds: it separates
/// the rounding drift of batch shapes from the effect of the rollback. Greedy
/// tokens must always match K0 and rollback logits must match the control.
/// Models without parking support must also stay close to K0 on single-token
/// rows, and the dense llama and qwen3 architectures on draft rows too.
#[test]
fn rollback_k8_matches_k0_after_total_and_partial_rejection() {
    let Some(p) = percorso() else { return eprintln!("test model missing; skipping") };
    let cache = CacheConfig { k: CacheType::Q4_0, v: CacheType::Q4_0, flash_attn: FlashAttn::On };
    let prompts = [prompt(0), prompt(101)];

    let mut plain = load_with(&p, 0, 2, cache);
    let refs: [Reference; 2] = std::array::from_fn(|s| reference(&mut plain, slot(0, s as u32) as i32, &prompts[s], 20));
    let parking = plain.supports_parking();
    // Named explicitly: these dense models get an additional K0 bound that
    // covers draft batch rows as well as single-token rows.
    let dense = matches!(plain.architettura().as_str(), "llama" | "qwen3");

    let control = k8_schedule(&p, cache, &prompts, &refs, false);
    let rolled = k8_schedule(&p, cache, &prompts, &refs, true);
    assert_eq!(control.len(), rolled.len());

    // Rows are [single-token, draft batch]; columns are the three comparisons.
    let mut largest = [[0.0f32; 3]; 2];
    let mut failures = Vec::new();
    for (c, r) in control.iter().zip(&rolled) {
        assert_eq!((c.slot, c.step, c.draft), (r.slot, r.step, r.draft));
        let k0 = &refs[r.slot].logits[r.step];
        let differences = [scarto(&c.logits, &r.logits), scarto(k0, &c.logits), scarto(k0, &r.logits)];
        for (max, d) in largest[r.draft as usize].iter_mut().zip(differences) {
            *max = max.max(d);
        }
        let row = format!("slot {}, step {} (draft batch: {})", r.slot, r.step, r.draft);
        if differences[0] >= 1e-4 {
            failures.push(format!("{row}: rollback differs from control by {:e}", differences[0]));
        }
        if (dense || (!parking && !r.draft)) && differences[2] >= 1e-4 {
            failures.push(format!("{row}: rollback differs from K0 by {:e}", differences[2]));
        }
    }
    // Log every measure before judging, so a failure still reports the drift.
    for (kind, [against_control, control_k0, rolled_k0]) in ["single-token", "draft batch"].iter().zip(largest) {
        println!("{kind} rows, largest logit difference: rollback vs control {against_control:e}, K0 vs control {control_k0:e}, K0 vs rollback {rolled_k0:e}");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Measure rounding differences between a four-row batch and four
/// single-row calls. A flat distribution makes near ties sensitive to
/// small changes even when the prompt and history agree.
#[test]
fn logit_difference_between_batch_and_single_steps() {
    let Some(p) = percorso() else { return eprintln!("test model missing; skipping") };
    let mut m = load(&p, 4);
    let t = TOKENS;
    prefill(&mut m);
    let a = uno_alla_volta(&mut m, &t, 20);
    m.svuota_posto(0);
    prefill(&mut m);
    let rows: Vec<Row> = t.iter().enumerate().map(|(i, &x)| Row { token: x, pos: 20 + i as i32, seq: 0, logits: true }).collect();
    m.run(&rows, None).unwrap();
    for i in 0..4 {
        println!("row {i}: largest logit difference between batched and single-row decode {:e} (logits up to {:e})", scarto(&a[i], m.logits(i).unwrap()), norma(&a[i]));
    }
}
