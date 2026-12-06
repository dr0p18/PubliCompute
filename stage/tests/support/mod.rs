use publicompute_stage::engine::{self, Engine, EngineOptions, MtpRow, Row};

pub fn qwen4_chain(options: &EngineOptions, stages: u32) -> Vec<Engine> {
    let (layers, width) = engine::info_gguf(&options.model).unwrap();
    let cut = layers / stages;
    (0..stages)
        .map(|index| {
            let tail = index + 1 == stages;
            let stage = EngineOptions {
                model: options.model.clone(),
                shards: options.shards.clone(),
                layer_start: (index * cut) as i32,
                layer_end: if tail { -1 } else { ((index + 1) * cut) as i32 },
                mtp: tail && options.mtp,
                mtp_model: options.mtp_model.as_ref().filter(|_| tail).cloned(),
                ..*options
            };
            let engine = Engine::load(&stage).unwrap();
            assert_eq!(engine.stream_count, 4);
            assert_eq!(engine.n_embd, 4 * width as usize);
            engine
        })
        .collect()
}

pub fn run(stages: &mut [Engine], rows: &[Row]) {
    let mut state = None;
    for engine in stages {
        state = engine.run(rows, state.as_deref()).unwrap();
    }
    assert!(state.is_none(), "expected logits from the tail");
}

pub fn feed_draft(tail: &mut Engine, rows: &[Row], previous: &[f32]) -> Vec<f32> {
    assert_eq!(tail.mtp_state_width, tail.n_embd);
    let mut states = previous.to_vec();
    states.resize(tail.mtp_state_width, 0.0);
    let draft: Vec<_> = rows.iter().enumerate().map(|(i, row)| {
        if i > 0 {
            states.extend_from_slice(tail.mtp_state(i - 1).unwrap());
        }
        MtpRow { token: row.token, pos: row.pos, seq: row.seq, logits: row.logits }
    }).collect();
    let last = tail.mtp_state(rows.len() - 1).unwrap().to_vec();
    tail.run_mtp(&draft, &states).unwrap();
    last
}

/// On the CPU the same rows give the same bits. GPU kernels may round differently when the
/// same rows arrive in batches of another shape, so there the check asks for the same argmax
/// and a small difference.
pub fn assert_same_logits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    let diff = actual.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    eprintln!("maximum logit difference = {diff:e}");
    let gpu = std::env::var("PUBLICOMPUTE_TEST_NGL").is_ok_and(|v| v.parse::<i32>().is_ok_and(|n| n != 0));
    if gpu {
        let argmax = |x: &[f32]| x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i);
        assert!(actual.iter().all(|a| a.is_finite()), "logits are not finite");
        assert_eq!(argmax(actual), argmax(expected), "argmax differs, maximum absolute difference = {diff:e}");
        assert!(diff <= 1e-4, "logits differ, maximum absolute difference = {diff:e}");
        return;
    }
    assert!(
        actual.iter().zip(expected).all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
        "logits differ, maximum absolute difference = {diff:e}"
    );
}
