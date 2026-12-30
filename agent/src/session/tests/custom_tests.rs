use std::{
    io,
    path::{Path, PathBuf},
};

use publicompute_proto::node::{StageAssign, StageRelease};

use super::*;
use crate::{
    custom_cache::CustomCache,
    gguf_partial::{
        tests::{offline_head_fixture, HfMock, HfReply, FUSED_BLOCK_BYTES, FUSED_EMBEDDING_BYTES},
        SpaceChecker,
    },
    stages,
};

struct Directory(PathBuf);

impl Directory {
    fn new(name: &str) -> Self {
        Self(tempdir(name))
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn stage_config(dir: &Path, hf: &HfMock, live: &Arc<crate::control::Live>) -> StagesConfig {
    let notify = live.clone();
    let cache = CustomCache::open(dir, dir, Duration::from_millis(50), move || notify.notify())
        .await
        .unwrap();
    StagesConfig {
        model: None,
        weights_sha256: vec![],
        custom_cache: Some(cache),
        disk_reservations: live.disk_reservations.clone(),
        live_notify: Some(live.clone()),
        http_client: Some(hf.client()),
        custom_load_timeout: Duration::from_secs(8),
        load_timeout: Duration::from_millis(150),
        vram_probe: Some(|pid| {
            assert!(pid > 0);
            4 << 20
        }),
        ram_probe: Some(|pid| {
            assert!(pid > 0);
            8 << 20
        }),
        ..cfg_test(dir)
    }
}

fn test_room() -> &'static (
    crate::stages::room_test_support::RoomWorld,
    crate::identity::Identity,
    PathBuf,
) {
    static ROOM: std::sync::OnceLock<(
        crate::stages::room_test_support::RoomWorld,
        crate::identity::Identity,
        PathBuf,
    )> = std::sync::OnceLock::new();
    ROOM.get_or_init(|| {
        let dir = tempdir("custom-shared-room-world");
        let world = crate::stages::room_test_support::RoomWorld::new(&dir);
        let id = world.node_identity("head-node");
        (world, id, dir)
    })
}

fn custom_assignment(hf: &HfMock, role: u32, count: u32, start: u32, end: i32) -> StageAssign {
    let mut assignment = assignment(
        "custom-chain",
        1,
        role,
        count,
        if role == 1 {
            0
        } else {
            stages::porta_libera().unwrap()
        },
    );
    assignment.room_id = "room-1".into();
    assignment.layer_start = start;
    assignment.layer_end = end;
    assignment.model = Some(hf.model.clone());
    assignment.custom_source = Some(hf.source.clone());
    sign_custom_assign(&mut assignment);
    assignment
}

fn sign_custom_assign(a: &mut StageAssign) {
    let (world, _, _) = test_room();
    let count = a.n_stages.max(1) as usize;
    let role = a.stage_index.max(1) as usize;
    let names = ["other-node-1", "other-node-2", "other-node-3", "other-node-4"];
    let mut cap_stages: Vec<(&str, u32, i32)> = (0..count)
        .map(|i| (names[i % names.len()], 0, 1))
        .collect();
    if role <= count {
        cap_stages[role - 1] = ("head-node", a.layer_start, a.layer_end);
    }
    let sha = a.model.as_ref().map(|m| m.weights_sha256.as_slice()).unwrap_or(&[]);
    let expires = network::unix_seconds() as i64 + 3600;
    a.capability = world.sign_capability(&a.chain_id, &a.room_id, a.assign_epoch, expires, &cap_stages, sha);
}

fn release(assignment: &StageAssign) -> StageRelease {
    StageRelease {
        chain_id: assignment.chain_id.clone(),
        assign_epoch: assignment.assign_epoch,
        reason: "test release".into(),
    }
}

fn stage_peer(mut config: StagesConfig) -> (Arc<Stages>, mpsc::Receiver<StageStatus>) {
    let configure = config.ca_path.is_none();
    let (world, id, _) = test_room();
    if configure {
        config.ca_path = Some(world.ca_pem.clone());
    }
    let stages = Stages::new(config);
    if configure {
        world.configure(&stages, id);
    }
    let (tx, rx) = mpsc::channel(32);
    stages.connect_peer(tx);
    (stages, rx)
}

async fn status(rx: &mut mpsc::Receiver<StageStatus>) -> StageStatus {
    tokio::time::timeout(Duration::from_secs(9), rx.recv())
        .await
        .expect("stage status timed out")
        .unwrap()
}

async fn next_state(rx: &mut mpsc::Receiver<StageStatus>, expected: State) -> StageStatus {
    let actual = status(rx).await;
    assert_eq!(actual.state(), expected, "{actual:?}");
    actual
}

async fn download_to_ready(rx: &mut mpsc::Receiver<StageStatus>) -> Vec<StageStatus> {
    let started = Instant::now();
    let mut updates = Vec::new();
    loop {
        let next = status(rx).await;
        match next.state() {
            State::Downloading => updates.push(next),
            State::Loading => break,
            state => panic!("unexpected {state:?} before loading: {next:?}"),
        }
    }
    // Allow a final update outside the throttle and one interval of receive-side skew.
    assert!(updates.len() as u64 <= started.elapsed().as_secs() + 3);
    let ready = next_state(rx, State::Ready).await;
    assert_eq!(
        (ready.vram_used_bytes, ready.ram_used_bytes),
        (4 << 20, 8 << 20)
    );
    assert_eq!(updates.first().unwrap().downloaded_bytes, 0);
    let final_update = updates.last().unwrap();
    assert!(final_update.download_total_bytes > 0);
    assert_eq!(
        final_update.downloaded_bytes,
        final_update.download_total_bytes
    );
    assert!(updates
        .windows(2)
        .all(|pair| pair[0].downloaded_bytes < pair[1].downloaded_bytes));
    updates
}

fn model_dir(dir: &Path, hf: &HfMock) -> PathBuf {
    dir.join("custom")
        .join(&hex::encode(&hf.model.weights_sha256)[..16])
}

async fn stage_log(stages: &Stages) -> String {
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let args = stages.last_stage_args();
            if !args.is_empty() {
                break args.join(" ");
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("stage launch args recorded")
}

async fn wait_for(mut condition: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(3), async {
        while !condition() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("expected fixture state");
}

#[tokio::test]
async fn cached_custom_head_can_start_offline_and_report_telemetry() {
    let dir = Directory::new("custom-offline");
    let (mut model, source) = offline_head_fixture(&dir.0).await;
    model.quantization = "Q4_K_M".into();
    let live = crate::control::Live::new();
    let cache = CustomCache::open(&dir.0, &dir.0, Duration::from_millis(50), || {})
        .await
        .unwrap();
    let world = crate::stages::room_test_support::RoomWorld::new(&dir.0);
    let identity = world.node_identity("head-node");
    let (stages, mut rx) = stage_peer(StagesConfig {
        model: None,
        weights_sha256: vec![],
        custom_cache: Some(cache),
        disk_reservations: live.disk_reservations.clone(),
        live_notify: Some(live),
        ca_path: Some(world.ca_pem.clone()),
        vram_probe: Some(|_| 4 << 20),
        ram_probe: Some(|_| 8 << 20),
        ..cfg_test(&dir.0)
    });
    world.configure(&stages, &identity);
    let mut assign = assignment("custom-offline", 1, 1, 2, 0);
    assign.model = Some(model.clone());
    assign.custom_source = Some(source);
    assign.layer_end = 1;
    assign.room_id = "new-room".into();
    sign_custom_assign(&mut assign);
    let expires = crate::network::unix_seconds() as i64 + 3600;
    assign.capability = world.sign_capability(
        &assign.chain_id,
        &assign.room_id,
        assign.assign_epoch,
        expires,
        &[("head-node", 0, 1), ("tail-node", 1, -1)],
        &model.weights_sha256,
    );
    stages.queue_assignment(assign.clone());
    download_to_ready(&mut rx).await;
    assert_eq!(stages.active_model(), Some(model));
    stages.attivita(true);
    let running = next_state(&mut rx, State::Running).await;
    assert_eq!(
        (running.vram_used_bytes, running.ram_used_bytes),
        (4 << 20, 8 << 20)
    );
    stages.queue_release(release(&assign));
    assert!(!next_state(&mut rx, State::Stopped).await.load_oom);
    assert!(stages.active_model().is_none());
    let restarted = CustomCache::open(&dir.0, &dir.0, Duration::from_millis(50), || {})
        .await
        .unwrap();
    let listed = serde_json::to_value(restarted.entries()).unwrap();
    assert_eq!(listed[0]["room_id"], "new-room");
    assert_eq!(listed[0]["recorded"], false);
    restarted.set_room(Some(assign.room_id));
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(restarted.pending_entries().is_empty());
}

#[tokio::test]
async fn release_during_cached_head_load_preserves_early_oom() {
    let dir = Directory::new("cached-custom-oom");
    let (mut model, source) = offline_head_fixture(&dir.0).await;
    model.quantization = "Q4_K_M".into();
    let cache = CustomCache::open(&dir.0, &dir.0, Duration::from_millis(50), || {})
        .await
        .unwrap();
    let (stages, mut rx) = stage_peer(StagesConfig {
        model: None,
        weights_sha256: vec![],
        custom_cache: Some(cache),
        env: vec![
            ("FAKE_STAGE_OOM".into(), "1".into()),
            ("FAKE_STAGE_START_DELAY_MS".into(), "4000".into()),
            ("FAKE_STAGE_STDERR_LINE".into(), "more stderr\n".repeat(25)),
        ],
        ..cfg_test(&dir.0)
    });
    let mut assign = assignment("cached-oom", 1, 1, 2, 0);
    assign.model = Some(model);
    assign.custom_source = Some(source);
    assign.layer_end = 1;
    sign_custom_assign(&mut assign);
    stages.queue_assignment(assign.clone());
    loop {
        let update = status(&mut rx).await;
        if update.state() == State::Loading {
            break;
        }
        assert_eq!(update.state(), State::Downloading, "{update:?} raw={}", stages.last_raw_error());
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    stages.queue_release(release(&assign));
    let terminal = next_state(&mut rx, State::Failed).await;
    assert_eq!(terminal.error, "room stage failed");
    assert!(terminal.load_oom);
}

#[tokio::test]
async fn partial_download_for_both_roles_reports_throttled_progress_and_uses_custom_timeout() {
    let hf = HfMock::layers(Duration::from_millis(115), HfReply::Normal).await;
    for (role, start, end, filename) in [
        (1, 0, 20, "stage_0_20_h.gguf"),
        (2, 20, -1, "stage_20_40_t.gguf"),
    ] {
        let dir = Directory::new(&format!("custom-partial-{role}"));
        let live = crate::control::Live::new();
        let mut cfg = stage_config(&dir.0, &hf, &live).await;
        cfg.custom_load_timeout = Duration::from_secs(5);
        cfg.env
            .push(("FAKE_STAGE_START_DELAY_MS".into(), "400".into()));
        let (_gpu, receiver) = watch::channel(crate::gpu::DeviceState {
            device: crate::gpu::Device::Ready("GPU-test".into()),
            loss_generation: 0,
        });
        cfg.gpu_device = Some(receiver);
        let (stages, mut rx) = stage_peer(cfg);
        let assign = custom_assignment(&hf, role, 2, start, end);
        let first = hf.requests();
        stages.queue_assignment(assign.clone());
        assert!(
            download_to_ready(&mut rx).await.len() >= 3,
            "the streamed response should span a progress interval"
        );
        assert!(hf.range_bytes_since(first) * 100 < hf.total_bytes * 60);
        let log = stage_log(&stages).await;
        assert!(log.contains(&format!(
            "--model {}",
            model_dir(&dir.0, &hf).join(filename).display()
        )));
        assert!(log.contains("--timeout-s 5"), "{log}");
        stages.attivita(true);
        let running = next_state(&mut rx, State::Running).await;
        assert_eq!(
            (running.vram_used_bytes, running.ram_used_bytes),
            (4 << 20, 8 << 20)
        );
        stages.queue_release(release(&assign));
        next_state(&mut rx, State::Stopped).await;
    }
}

#[tokio::test]
async fn offline_tail_hit_and_smaller_head_cut_reuse_local_weights() {
    let dir = Directory::new("custom-reuse");
    let hf = HfMock::layers(Duration::ZERO, HfReply::Normal).await;
    let live = crate::control::Live::new();
    let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
    for (epoch, role, start, end, expected_ranges) in [
        (1, 1, 0, 20, None),
        (2, 1, 0, 18, Some(1)),
        (3, 1, 0, 18, Some(0)),
        (4, 2, 20, -1, None),
        (5, 2, 20, -1, Some(0)),
    ] {
        let mut assign = custom_assignment(&hf, role, 2, start, end);
        assign.assign_epoch = epoch;
        sign_custom_assign(&mut assign);
        let requests = hf.requests();
        let weights = hf.weight_requests();
        stages.queue_assignment(assign.clone());
        download_to_ready(&mut rx).await;
        if let Some(expected) = expected_ranges {
            assert_eq!(hf.requests() - requests, expected);
            assert_eq!(hf.weight_requests() - weights, 0);
        }
        stages.queue_release(release(&assign));
        next_state(&mut rx, State::Stopped).await;
    }
}

#[tokio::test]
async fn external_ple_is_head_only_and_internal_ple_stays_in_the_recomposed_file() {
    for index in 1..=3 {
        let dir = Directory::new(&format!("custom-ple-{index}"));
        let hf = HfMock::ple(index, HfReply::Normal).await;
        let live = crate::control::Live::new();
        let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
        for (epoch, role, start, end) in [(1, 1, 0, 1), (2, 2, 1, 2), (3, 3, 2, -1), (4, 1, 0, 1)] {
            let mut assign = custom_assignment(&hf, role, 3, start, end);
            assign.assign_epoch = epoch;
            sign_custom_assign(&mut assign);
            let previous_requests = hf.requests();
            stages.queue_assignment(assign.clone());
            download_to_ready(&mut rx).await;
            let log = stage_log(&stages).await;
            if index == 3 && role == 1 {
                assert!(
                    log.contains(&format!(
                        "--shard {}",
                        model_dir(&dir.0, &hf).join("3.gguf").display()
                    )),
                    "{log}"
                );
            } else {
                assert!(!log.contains("--shard"), "{log}");
            }
            if epoch == 4 {
                assert_eq!(
                    hf.requests(),
                    previous_requests,
                    "the offline head hit includes the PLE"
                );
            }
            stages.queue_release(release(&assign));
            next_state(&mut rx, State::Stopped).await;
        }
        assert_eq!(hf.whole_file_requests(), usize::from(index == 3));
    }
}

fn drafting(mut assignment: StageAssign, epoch: u64, source: &str, depth: u32) -> StageAssign {
    assignment.assign_epoch = epoch;
    assignment.engine_profile = Some(stages::tests::profile("q4_0", "q4_0", "on", source, depth));
    sign_custom_assign(&mut assignment);
    assignment
}

#[tokio::test]
async fn custom_draft_file_is_fetched_once_and_only_by_the_drafting_tail() {
    let dir = Directory::new("custom-draft");
    let hf = HfMock::draft("qwen4exp", HfReply::Normal).await;
    let live = crate::control::Live::new();
    let config = stage_config(&dir.0, &hf, &live).await;
    let cache = config.custom_cache.clone().unwrap();
    let (stages, mut rx) = stage_peer(config);
    let model = model_dir(&dir.0, &hf);
    let draft = model.join("2.gguf");
    // (epoch, stage, first layer, end, draft depth, requests for the draft file so far)
    for (epoch, role, start, end, depth, requests) in [
        (1, 1, 0, 1, 1, 0),
        (2, 2, 1, 2, 1, 0),
        (3, 3, 2, -1, 0, 0),
        (4, 3, 2, -1, 1, 1),
        (5, 3, 2, -1, 0, 1),
        (6, 3, 2, -1, 1, 1),
        (7, 3, 2, -1, 1, 2),
    ] {
        let original = if epoch == 7 {
            // Same size, different contents and time stamp.
            let original = std::fs::read(&draft).unwrap();
            let mut altered = original.clone();
            *altered.last_mut().unwrap() ^= 1;
            std::fs::write(&draft, altered).unwrap();
            std::fs::File::open(&draft)
                .unwrap()
                .set_modified(std::time::UNIX_EPOCH)
                .unwrap();
            Some(original)
        } else {
            None
        };
        let source = if depth == 0 { "none" } else { "mtp" };
        let assign = drafting(custom_assignment(&hf, role, 3, start, end), epoch, source, depth);
        stages.queue_assignment(assign.clone());
        download_to_ready(&mut rx).await;
        let log = stage_log(&stages).await;
        assert_eq!(hf.file_requests(2), requests, "epoch {epoch}");
        assert_eq!(
            log.contains(&format!("--mtp-model {}", draft.display())),
            role == 3 && depth == 1,
            "{log}"
        );
        assert!(!log.split_whitespace().any(|arg| arg == "--mtp"), "{log}");
        assert_eq!(log.contains("--draft-source mtp"), role == 1, "{log}");
        assert_eq!(log.contains("--draft-max-tokens 1"), depth == 1, "{log}");
        assert_eq!(log.contains("--shard"), role == 1, "{log}");
        if let Some(original) = original {
            assert_eq!(std::fs::read(&draft).unwrap(), original);
        }
        stages.queue_release(release(&assign));
        next_state(&mut rx, State::Stopped).await;
    }
    // The PLE table once for the head, the draft once and once more after the alteration.
    assert_eq!(hf.file_requests(1), 1);
    assert_eq!(hf.whole_file_requests(), 3);
    assert_eq!(live.disk_reservations.reserved_bytes(), 0);

    let fingerprint = hex::encode(&hf.model.weights_sha256);
    let draft_bytes = std::fs::metadata(&draft).unwrap().len();
    let cleaned = cache.clean("delete", Some(&fingerprint)).await.unwrap();
    assert!(cleaned.freed_bytes > draft_bytes);
    assert!(!draft.exists() && !model.exists());
}

#[tokio::test]
async fn corrupt_draft_download_fails_without_installing_it() {
    let dir = Directory::new("custom-draft-corrupt");
    let hf = HfMock::draft("qwen4exp", HfReply::CorruptPle).await;
    let live = crate::control::Live::new();
    let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
    stages.queue_assignment(drafting(custom_assignment(&hf, 3, 3, 2, -1), 1, "mtp", 1));
    let failed = loop {
        let update = status(&mut rx).await;
        if update.state() != State::Downloading {
            break update;
        }
    };
    assert_eq!(failed.state(), State::Failed, "{failed:?}");
    assert!(!failed.load_oom && stages.last_raw_error().contains("SHA-256"), "{failed:?} raw={}", stages.last_raw_error());
    let model = model_dir(&dir.0, &hf);
    assert!(!model.join("2.gguf").exists() && !model.join("2.gguf.agent.part").exists());
    assert_eq!(live.disk_reservations.reserved_bytes(), 0);
}

#[tokio::test]
async fn custom_drafting_refuses_unsupported_options_and_weights() {
    // (model architecture, separate draft file, stage, draft source, depth, expected error)
    for (case, (architecture, has_draft, role, source, depth, text)) in [
        // Without a draft file the block must be fused into the weights, which this model lacks.
        ("qwen4exp", false, 1, "mtp", 1, "does not support"),
        ("llama", false, 3, "mtp", 1, "does not support"),
        ("qwen4exp", true, 2, "mtp", 2, "depth 1"),
        ("qwen4exp", true, 1, "ngram", 8, "ngram"),
        ("llama", true, 2, "mtp", 1, "does not support"),
        ("llama", true, 3, "mtp", 1, "does not support"),
    ]
    .into_iter()
    .enumerate()
    {
        let dir = Directory::new(&format!("custom-draft-refused-{case}"));
        let hf = if has_draft {
            HfMock::draft(architecture, HfReply::Normal).await
        } else {
            HfMock::layers(Duration::ZERO, HfReply::Normal).await
        };
        let live = crate::control::Live::new();
        let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
        let (start, end) = [(0, 1), (1, 2), (2, -1)][role as usize - 1];
        let assign = custom_assignment(&hf, role, 3, start, end);
        stages.queue_assignment(drafting(assign, 1, source, depth));
        let failed = loop {
            let update = status(&mut rx).await;
            if update.state() != State::Downloading {
                break update;
            }
        };
        assert_eq!(failed.state(), State::Failed, "case {case}: {failed:?}");
        assert!(stages.last_raw_error().contains(text), "case {case}: raw={}", stages.last_raw_error());
        if has_draft {
            assert_eq!(hf.file_requests(2), 0, "case {case}");
        }
    }
}

/// Run the tail of a fused model to Ready, release it and return its launch log.
async fn run_fused_tail(
    _dir: &Path,
    hf: &HfMock,
    stages: &Arc<Stages>,
    rx: &mut mpsc::Receiver<StageStatus>,
    epoch: u64,
    draft: bool,
) -> String {
    let (source, depth) = if draft { ("mtp", 1) } else { ("none", 0) };
    let assign = drafting(custom_assignment(hf, 3, 3, 2, -1), epoch, source, depth);
    stages.queue_assignment(assign.clone());
    download_to_ready(rx).await;
    let log = stage_log(stages).await;
    let args: Vec<_> = log.split_whitespace().collect();
    assert_eq!(args.contains(&"--mtp"), draft, "{log}");
    assert!(!args.contains(&"--mtp-model"), "{log}");
    assert_eq!(log.contains("--draft-max-tokens 1"), draft, "{log}");
    stages.queue_release(release(&assign));
    next_state(rx, State::Stopped).await;
    log
}

#[tokio::test]
async fn fused_drafting_tail_downloads_only_the_block_over_a_plain_tail() {
    for tied in [false, true] {
        let dir = Directory::new(&format!("custom-fused-add-{tied}"));
        let hf = HfMock::fused(tied, "").await;
        let live = crate::control::Live::new();
        let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
        run_fused_tail(&dir.0, &hf, &stages, &mut rx, 1, false).await;
        let first = hf.requests();
        run_fused_tail(&dir.0, &hf, &stages, &mut rx, 2, true).await;
        // Tied embeddings are already in the plain tail.
        let embeddings = if tied { 0 } else { FUSED_EMBEDDING_BYTES };
        assert_eq!(
            hf.weight_bytes_since(first),
            FUSED_BLOCK_BYTES + embeddings,
            "tied {tied}"
        );
        let model = model_dir(&dir.0, &hf);
        assert!(
            model.join("stage_2_3_t.gguf").exists() && model.join("stage_2_3_t_mtp.gguf").exists()
        );
    }
}

#[tokio::test]
async fn fused_plain_tail_copies_a_drafting_tail_without_downloading_weights() {
    let dir = Directory::new("custom-fused-remove");
    let hf = HfMock::fused(false, "").await;
    let live = crate::control::Live::new();
    let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
    run_fused_tail(&dir.0, &hf, &stages, &mut rx, 1, true).await;
    let first = hf.requests();
    run_fused_tail(&dir.0, &hf, &stages, &mut rx, 2, false).await;
    assert_eq!(hf.weight_bytes_since(first), 0);
    let model = model_dir(&dir.0, &hf);
    let size = |name: &str| std::fs::metadata(model.join(name)).unwrap().len();
    assert!(size("stage_2_3_t.gguf") + FUSED_BLOCK_BYTES < size("stage_2_3_t_mtp.gguf"));
}

#[tokio::test]
async fn fused_tail_variants_are_cached_apart_and_deleted_together() {
    let dir = Directory::new("custom-fused-both");
    let hf = HfMock::fused(false, "").await;
    let live = crate::control::Live::new();
    let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
    run_fused_tail(&dir.0, &hf, &stages, &mut rx, 1, false).await;
    run_fused_tail(&dir.0, &hf, &stages, &mut rx, 2, true).await;
    drop((stages, rx));

    // A restarted agent finds both files on disk and asks nothing to the server.
    let config = stage_config(&dir.0, &hf, &live).await;
    let cache = config.custom_cache.clone().unwrap();
    let (stages, mut rx) = stage_peer(config);
    let first = hf.requests();
    run_fused_tail(&dir.0, &hf, &stages, &mut rx, 3, false).await;
    run_fused_tail(&dir.0, &hf, &stages, &mut rx, 4, true).await;
    assert_eq!(hf.requests(), first);
    // The coordinator sees both the plain and fused tails for this range.
    let stages_inv = cache.cached_stages_for_inventory();
    assert_eq!(stages_inv.len(), 2);
    assert!(!stages_inv[0].include_mtp && stages_inv[1].include_mtp);

    let model = model_dir(&dir.0, &hf);
    let cleaned = cache
        .clean("delete", Some(&hex::encode(&hf.model.weights_sha256)))
        .await
        .unwrap();
    assert!(cleaned.freed_bytes > 0);
    assert!(!model.exists());
}

#[tokio::test]
async fn prompt_drafting_tail_keeps_the_plain_weights() {
    let dir = Directory::new("custom-ngram-tail");
    let hf = HfMock::layers(Duration::ZERO, HfReply::Normal).await;
    let live = crate::control::Live::new();
    let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
    let assign = drafting(custom_assignment(&hf, 3, 3, 30, -1), 1, "ngram", 8);
    stages.queue_assignment(assign.clone());
    download_to_ready(&mut rx).await;
    let log = stage_log(&stages).await;
    assert!(
        !log.split_whitespace().any(|arg| arg.starts_with("--mtp")),
        "{log}"
    );
    stages.queue_release(release(&assign));
    next_state(&mut rx, State::Stopped).await;
    let model = model_dir(&dir.0, &hf);
    assert!(
        model.join("stage_30_40_t.gguf").exists() && !model.join("stage_30_40_t_mtp.gguf").exists()
    );
}

#[tokio::test]
async fn incomplete_fused_block_fails_the_tail_before_the_stage_starts() {
    let dir = Directory::new("custom-fused-incomplete");
    let hf = HfMock::fused(false, "blk.3.ffn_up_exps.weight").await;
    let live = crate::control::Live::new();
    let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
    // A second attempt takes the cached file and must refuse it again.
    for epoch in [1, 2] {
        let assign = drafting(custom_assignment(&hf, 3, 3, 2, -1), epoch, "mtp", 1);
        stages.queue_assignment(assign.clone());
        let failed = loop {
            let update = status(&mut rx).await;
            if !matches!(update.state(), State::Downloading | State::Loading) {
                break update;
            }
        };
        assert_eq!(failed.state(), State::Failed, "{failed:?}");
        assert!(
            stages.last_raw_error().contains("blk.3.ffn_up_exps.weight"),
            "{failed:?} raw={}",
            stages.last_raw_error()
        );
        assert!(!dir
            .0
            .join("log")
            .join(format!("stage-custom-chain-{epoch}.log"))
            .exists());
    }
}

#[tokio::test]
async fn same_size_corrupt_cache_counts_verification_and_recomposition_in_progress() {
    let dir = Directory::new("custom-corrupt-progress");
    let hf = HfMock::layers(Duration::ZERO, HfReply::Normal).await;
    let live = crate::control::Live::new();
    let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
    let mut assign = custom_assignment(&hf, 1, 2, 0, 20);
    stages.queue_assignment(assign.clone());
    let first = download_to_ready(&mut rx).await;
    stages.queue_release(release(&assign));
    next_state(&mut rx, State::Stopped).await;

    let gguf = model_dir(&dir.0, &hf).join("stage_0_20_h.gguf");
    let mut corrupted = std::fs::read(&gguf).unwrap();
    *corrupted.last_mut().unwrap() ^= 1;
    std::fs::write(&gguf, &corrupted).unwrap();
    std::fs::File::open(&gguf)
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH)
        .unwrap();

    assign.assign_epoch += 1;
    sign_custom_assign(&mut assign);
    stages.queue_assignment(assign.clone());
    let recovered = download_to_ready(&mut rx).await;
    let size = first.last().unwrap().downloaded_bytes;
    assert_eq!(size, corrupted.len() as u64);
    assert_eq!(recovered.last().unwrap().downloaded_bytes, 2 * size - 1);
    assert_ne!(std::fs::read(&gguf).unwrap(), corrupted);
    stages.queue_release(release(&assign));
    next_state(&mut rx, State::Stopped).await;
}

#[tokio::test]
async fn valid_external_ple_does_not_consume_a_new_disk_reservation() {
    struct FixedSpace(u64);

    impl SpaceChecker for FixedSpace {
        fn available_bytes(&self, _: &Path) -> io::Result<u64> {
            Ok(self.0)
        }
    }

    let dir = Directory::new("custom-cached-ple-space");
    let hf = HfMock::ple(3, HfReply::Normal).await;
    let live = crate::control::Live::new();
    let mut config = stage_config(&dir.0, &hf, &live).await;
    let (stages, mut rx) = stage_peer(config.clone());
    let mut assign = custom_assignment(&hf, 1, 2, 0, 1);
    stages.queue_assignment(assign.clone());
    download_to_ready(&mut rx).await;
    stages.queue_release(release(&assign));
    next_state(&mut rx, State::Stopped).await;

    let gguf = model_dir(&dir.0, &hf).join("stage_0_1_h.gguf");
    let size = std::fs::metadata(&gguf).unwrap().len();
    std::fs::remove_file(gguf).unwrap();
    config.space_checker = Arc::new(FixedSpace((512 << 20) + size));
    let (stages, mut rx) = stage_peer(config);
    assign.assign_epoch += 1;
    sign_custom_assign(&mut assign);
    stages.queue_assignment(assign.clone());
    download_to_ready(&mut rx).await;
    assert_eq!(hf.whole_file_requests(), 1);
    assert_eq!(live.disk_reservations.reserved_bytes(), 0);
    stages.queue_release(release(&assign));
    next_state(&mut rx, State::Stopped).await;
}

#[tokio::test]
async fn release_cancels_the_download_and_preserves_resumable_checkpoint() {
    let dir = Directory::new("custom-cancel");
    let hf = HfMock::layers(Duration::ZERO, HfReply::StallWeights).await;
    let live = crate::control::Live::new();
    let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
    let assign = custom_assignment(&hf, 1, 2, 0, 20);
    let part = model_dir(&dir.0, &hf).join("stage_0_20_h.gguf.agent.part");
    let resume = model_dir(&dir.0, &hf).join("stage_0_20_h.gguf.agent.part.resume");
    stages.queue_assignment(assign.clone());
    next_state(&mut rx, State::Downloading).await;
    wait_for(|| {
        part.metadata()
            .is_ok_and(|metadata| metadata.len() > 128 * 1024)
    })
    .await;
    stages.queue_release(release(&assign));
    let stopped = next_state(&mut rx, State::Stopped).await;
    assert!(!stopped.load_oom && part.is_file() && resume.is_file());
    assert!(!stages.has_chain());
}

#[tokio::test]
async fn download_errors_are_not_load_oom() {
    for (failure, text) in [
        ("header", "header SHA-256"),
        ("fingerprint", "model fingerprint does not match"),
        ("etag", "remote model file changed"),
        ("disk", "insufficient disk space"),
        ("url", "URL not allowed"),
        ("ple", "SHA-256"),
    ] {
        let dir = Directory::new(&format!("custom-error-{failure}"));
        let hf = match failure {
            "etag" => HfMock::layers(Duration::ZERO, HfReply::ChangedWeights).await,
            "ple" => HfMock::ple(3, HfReply::CorruptPle).await,
            _ => HfMock::layers(Duration::ZERO, HfReply::Normal).await,
        };
        let live = crate::control::Live::new();
        let mut config = stage_config(&dir.0, &hf, &live).await;
        struct FullDisk;
        impl SpaceChecker for FullDisk {
            fn available_bytes(&self, _: &Path) -> io::Result<u64> {
                Ok(0)
            }
        }
        if failure == "disk" {
            config.space_checker = Arc::new(FullDisk);
        }
        let (stages, mut rx) = stage_peer(config);
        let mut assign = custom_assignment(&hf, 1, 2, 0, if failure == "ple" { 1 } else { 20 });
        let source = assign.custom_source.as_mut().unwrap();
        match failure {
            "header" => source.header_sha256 = "0".repeat(64),
            "fingerprint" => source.files[0].sha256 = "0".repeat(64),
            "url" => {
                source.files[0].url = source.files[0].url.replace("huggingface.co", "example.net")
            }
            _ => {}
        }
        stages.queue_assignment(assign);
        let terminal = loop {
            let update = status(&mut rx).await;
            match update.state() {
                State::Downloading => {}
                State::Failed => break update,
                _ => panic!("unexpected lifecycle for {failure}: {update:?}"),
            }
        };
        assert!(!terminal.load_oom, "{failure}: {terminal:?}");
        assert!(stages.last_raw_error().contains(text), "{failure}: raw={}", stages.last_raw_error());
        assert!(!terminal.error.contains(dir.0.to_str().unwrap()));
        if failure == "disk" || failure == "header" {
            assert_eq!(hf.weight_requests(), 0);
        }
    }
}

#[tokio::test]
async fn capability_renewals_follow_the_latest_stage_state() {
    let dir = Directory::new("custom-renew");
    let hf = HfMock::layers(Duration::from_millis(55), HfReply::Normal).await;
    let live = crate::control::Live::new();
    let mut cfg = stage_config(&dir.0, &hf, &live).await;
    cfg.env
        .push(("FAKE_STAGE_START_DELAY_MS".into(), "350".into()));
    let (stages, mut rx) = stage_peer(cfg);
    let (world, _, _) = test_room();
    let sign_exp = |a: &StageAssign, offset: i64| {
        let expires = network::unix_seconds() as i64 + offset;
        world.sign_capability(
            &a.chain_id,
            &a.room_id,
            a.assign_epoch,
            expires,
            &[("head-node", a.layer_start, a.layer_end), ("other-node-2", 20, -1)],
            &hf.model.weights_sha256,
        )
    };
    let mut assign = custom_assignment(&hf, 1, 2, 0, 20);
    assign.capability = sign_exp(&assign, 1000);
    stages.queue_assignment(assign.clone());
    next_state(&mut rx, State::Downloading).await;
    let cap = dir.0.join("tls/capability-custom-chain-1.bin");
    assert_eq!(std::fs::read(&cap).unwrap(), assign.capability);
    wait_for(|| hf.weight_requests() > 0).await;
    assign.capability = sign_exp(&assign, 2000);
    stages.queue_assignment(assign.clone());
    wait_for(|| std::fs::read(&cap).is_ok_and(|value| value == assign.capability)).await;

    // Renew as soon as the downloader hands off to the launcher, and again at readiness.
    let mut last_downloaded = 0;
    loop {
        let update = status(&mut rx).await;
        if update.state() == State::Loading {
            break;
        }
        assert_eq!(update.state(), State::Downloading);
        assert!(update.downloaded_bytes > last_downloaded);
        last_downloaded = update.downloaded_bytes;
    }
    assign.capability = sign_exp(&assign, 3000);
    stages.queue_assignment(assign.clone());
    loop {
        let update = status(&mut rx).await;
        if update.state() == State::Ready {
            break;
        }
        assert_eq!(update.state(), State::Loading);
    }
    assign.capability = sign_exp(&assign, 4000);
    stages.queue_assignment(assign.clone());
    next_state(&mut rx, State::Ready).await;
    assert_eq!(std::fs::read(cap).unwrap(), assign.capability);
    assert_eq!(
        hf.requests(),
        2,
        "renewals do not restart either range request"
    );
    stages.queue_release(release(&assign));
    next_state(&mut rx, State::Stopped).await;
}

#[tokio::test]
async fn pre_ready_cuda_oom_survives_release_and_other_exits_keep_oom_clear() {
    let hf = HfMock::layers(Duration::ZERO, HfReply::Normal).await;
    for (name, role, env, release_early, ready, oom) in [
        ("head", 1, vec![("FAKE_STAGE_OOM", "1")], false, false, true),
        ("tail", 2, vec![("FAKE_STAGE_OOM", "1")], false, false, true),
        (
            "release",
            1,
            vec![
                ("FAKE_STAGE_OOM", "1"),
                ("FAKE_STAGE_START_DELAY_MS", "2000"),
            ],
            true,
            false,
            true,
        ),
        (
            "host",
            1,
            vec![
                ("FAKE_STAGE_STDERR_LINE", "CUDA_Host: out of memory"),
                ("FAKE_STAGE_EXIT_BEFORE_READY", "1"),
            ],
            false,
            false,
            false,
        ),
        (
            "alloc",
            1,
            vec![
                ("FAKE_STAGE_STDERR_LINE", "std::bad_alloc"),
                ("FAKE_STAGE_EXIT_BEFORE_READY", "1"),
            ],
            false,
            false,
            false,
        ),
        (
            "normal",
            1,
            vec![("FAKE_STAGE_EXIT_BEFORE_READY", "1")],
            false,
            false,
            false,
        ),
        (
            "post-ready",
            1,
            vec![
                ("FAKE_STAGE_STDERR_LINE", "CUDA error: out of memory"),
                ("FAKE_STAGE_EXIT_AFTER_MS", "250"),
            ],
            false,
            true,
            false,
        ),
        (
            "timeout",
            1,
            vec![
                ("FAKE_STAGE_OOM", "1"),
                ("FAKE_STAGE_START_DELAY_MS", "2000"),
            ],
            false,
            false,
            false,
        ),
    ] {
        let dir = Directory::new(&format!("custom-oom-{name}"));
        let live = crate::control::Live::new();
        let mut cfg = stage_config(&dir.0, &hf, &live).await;
        cfg.env = env
            .into_iter()
            .map(|(key, value)| (key.into(), value.into()))
            .collect();
        if name == "timeout" {
            cfg.custom_load_timeout = Duration::from_secs(1);
        } else if release_early {
            cfg.env
                .push(("FAKE_STAGE_STDERR_LINE".into(), "more stderr\n".repeat(25)));
        }
        let (stages, mut rx) = stage_peer(cfg);
        let (start, end) = if role == 1 { (0, 20) } else { (20, -1) };
        let assign = custom_assignment(&hf, role, 2, start, end);
        stages.queue_assignment(assign.clone());
        loop {
            let update = status(&mut rx).await;
            if update.state() == State::Loading {
                break;
            }
            assert_eq!(update.state(), State::Downloading, "{update:?} raw={}", stages.last_raw_error());
        }
        if release_early {
            tokio::time::sleep(Duration::from_millis(200)).await;
            stages.queue_release(release(&assign));
        }
        if ready {
            next_state(&mut rx, State::Ready).await;
        }
        let failed = next_state(&mut rx, State::Failed).await;
        assert_eq!(failed.load_oom, oom, "{name}: {failed:?}");
    }
}

fn custom_node(dir: &Path, mut config: StagesConfig, live: Arc<crate::control::Live>) -> NodeConfig {
    let configure = config.ca_path.is_none();
    let (world, id, _) = test_room();
    if configure {
        config.ca_path = Some(world.ca_pem.clone());
    }
    let stages = Stages::new(config);
    if configure {
        world.configure(&stages, id);
    }
    NodeConfig {
        hardware: Default::default(),
        stats: Arc::new(Stats::new(None)),
        disk_dir: dir.to_owned(),
        stages: Some(stages),
        region: String::new(),
        nat_class: String::new(),
        iroh_node_id: String::new(),
        contribution: contributo_prova("custom"),
        gpu: Default::default(),
        output: watch::channel(false).1,
        live,
    }
}

#[cfg(unix)]
#[tokio::test]
async fn broken_custom_cache_rejects_assignments_and_omits_custom_hello_feature() {
    for symlink in [false, true] {
        let dir = Directory::new("disabled-custom-cache");
        let models = dir.0.join("models");
        let custom = models.join("custom");
        std::fs::create_dir(&models).unwrap();
        let marker = if symlink {
            let outside = dir.0.join("outside");
            std::fs::create_dir(&outside).unwrap();
            std::os::unix::fs::symlink(&outside, &custom).unwrap();
            outside.join("preserve.agent.part")
        } else {
            std::fs::create_dir(&custom).unwrap();
            std::fs::write(dir.0.join("pending-cleanup.json"), b"{broken").unwrap();
            custom.join("preserve.agent.part")
        };
        std::fs::write(&marker, b"preserve").unwrap();
        let live = crate::control::Live::new();
        let cache = crate::open_custom_cache(&dir.0, &models, live.clone()).await;
        assert!(cache.is_none());
        let cfg = custom_node(
            &dir.0,
            StagesConfig {
                models_dir: models,
                custom_cache: cache,
                ..cfg_test(&dir.0)
            },
            live,
        );
        let hello_features = features(&cfg);
        assert!(hello_features.contains(&(AgentFeature::Stages as i32)));
        assert!(!hello_features.contains(&(AgentFeature::CustomPartialDownload as i32)));

        let stages = cfg.stages.unwrap();
        let (tx, mut rx) = mpsc::channel(8);
        stages.connect_peer(tx);
        let mut custom = assignment("custom", 1, 1, 2, 0);
        custom.room_id = "room-1".into();
        custom.custom_source = Some(Default::default());
        sign_custom_assign(&mut custom);
        stages.queue_assignment(custom);
        let refused = next_state(&mut rx, State::Failed).await;
        assert_eq!(refused.error, "room stage failed");
        assert!(stages.last_raw_error().contains("custom model cache is unavailable"), "raw={}", stages.last_raw_error());
        assert_eq!(std::fs::read(marker).unwrap(), b"preserve");
        if !symlink {
            assert_eq!(
                std::fs::read(dir.0.join("pending-cleanup.json")).unwrap(),
                b"{broken"
            );
        }
    }
}

#[cfg(unix)]
async fn socket_request(path: &Path, request: &str) -> serde_json::Value {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    let mut socket = tokio::net::UnixStream::connect(path).await.unwrap();
    socket.write_all(request.as_bytes()).await.unwrap();
    socket.write_all(b"\n").await.unwrap();
    let mut response = String::new();
    tokio::time::timeout(
        Duration::from_secs(3),
        BufReader::new(socket).read_line(&mut response),
    )
    .await
    .unwrap()
    .unwrap();
    serde_json::from_str(&response).unwrap()
}

#[cfg(unix)]
fn serve_control(cfg: &NodeConfig, path: &Path) -> Arc<crate::control::Control> {
    let (_engine_tx, engine_rx) = watch::channel(crate::control::EngineState::Parked);
    let control = crate::control::Control::new(
        cfg.contribution.clone(),
        cfg.gpu.clone(),
        cfg.live.clone(),
        engine_rx,
    );
    control.attach_stages(cfg.stages.as_ref().unwrap().clone());
    crate::control::Listener::bind(path.to_owned(), false)
        .unwrap()
        .serve(control.clone())
        .unwrap();
    control
}

#[cfg(unix)]
fn room_status(room: &str, revision: u64) -> coordinator_message::Body {
    coordinator_message::Body::ContributionStatus(ContributionStatus {
        effective_mode: ContributionMode::Custom as i32,
        room_id: room.into(),
        in_chain: !room.is_empty(),
        revision,
        ..Default::default()
    })
}

#[cfg(unix)]
#[tokio::test]
async fn control_tracks_rooms_and_cleans_custom_weights_only_on_request() {
    let dir = Directory::new("custom-socket");
    let hf = HfMock::layers(Duration::from_millis(30), HfReply::Normal).await;
    let live = crate::control::Live::new();
    let world = crate::stages::room_test_support::RoomWorld::new(&dir.0);
    let identity = world.node_identity("head-node");
    let mut config = stage_config(&dir.0, &hf, &live).await;
    config.ca_path = Some(world.ca_pem.clone());
    let cfg = custom_node(&dir.0, config.clone(), live.clone());
    let stages = cfg.stages.as_ref().unwrap();
    stages.set_identity(&identity).unwrap();
    stages.configure_rooms_with_pin("localhost", "127.0.0.1:7443".parse().unwrap(), &identity, Some(world.cap_pub));
    let cache = config.custom_cache.clone().unwrap();
    let socket = dir.0.join("agent.sock");
    let control = serve_control(&cfg, &socket);
    let revision = cfg.contribution.preference().revision;
    let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
    welcome_msg.capability_pub = world.cap_pub.to_vec();
    let (mut peer, _) = Finta::start(cfg, welcome_msg).await;
    peer.manda(room_status("custom-room", revision)).await;
    let mut assign = custom_assignment(&hf, 1, 2, 0, 20);
    assign.room_id = "custom-room".into();
    let expires = crate::network::unix_seconds() as i64 + 3600;
    assign.capability = world.sign_capability(
        &assign.chain_id,
        &assign.room_id,
        assign.assign_epoch,
        expires,
        &[("head-node", 0, 20), ("tail-node", 20, -1)],
        &hf.model.weights_sha256,
    );
    peer.manda(coordinator_message::Body::StageAssign(assign.clone()))
        .await;
    peer.stage(State::Downloading).await;
    let during = socket_request(&socket, r#"{"op":"status"}"#).await;
    let during = &during["status"];
    assert_eq!(during["contribution"]["effective_mode"], "custom");
    assert_eq!(during["contribution"]["room_id"], "custom-room");
    assert_eq!(during["custom_download"]["model_id"], hf.model.model_id);
    assert_eq!(during["custom_download"]["repo"], hf.source.repo);
    assert_eq!(during["custom_download"]["room_id"], "custom-room");
    assert_eq!(during["custom_download"]["layer_start"], 0);
    assert_eq!(during["custom_download"]["layer_end"], 20);

    peer.stage(State::Ready).await;
    let ready = socket_request(&socket, r#"{"op":"status"}"#).await;
    assert_eq!(ready["status"]["loaded_model"], hf.model.model_id);
    assert_eq!(ready["status"]["loaded_quant"], hf.model.quantization);
    assert!(ready["status"]["custom_download"].is_null());
    let fp = hex::encode(&hf.model.weights_sha256);
    let delete = format!(r#"{{"op":"custom_clean","action":"delete","model_fp":"{fp}"}}"#);
    let invalid = socket_request(
        &socket,
        r#"{"op":"custom_clean","action":"delete","model_fp":"../bad"}"#,
    )
    .await;
    assert_eq!(invalid["error"], "bad_request");
    let refused = socket_request(&socket, &delete).await;
    assert_eq!(refused["error"], "stage_active");
    let gguf = model_dir(&dir.0, &hf).join("stage_0_20_h.gguf");
    assert!(gguf.is_file());
    peer.manda(coordinator_message::Body::StageRelease(release(&assign)))
        .await;
    peer.stage(State::Stopped).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        cache.pending_entries().is_empty(),
        "the original room is still using its cache"
    );
    let list = socket_request(&socket, r#"{"op":"custom_clean","action":"list"}"#).await;
    assert_eq!(list["entries"][0]["model_fp"], fp);
    peer.manda(room_status("", revision)).await;
    wait_for(|| !cache.pending_entries().is_empty()).await;
    let pending = socket_request(&socket, r#"{"op":"status"}"#).await;
    assert!(pending["status"]["contribution"]["room_id"].is_null());
    assert_eq!(
        pending["status"]["pending_custom_cleanup"][0]["model_fp"],
        fp
    );
    assert_eq!(
        pending["status"]["custom_cache"][0]["room_id"],
        "custom-room"
    );
    let persisted: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.0.join("pending-cleanup.json")).unwrap())
            .unwrap();
    assert_eq!(persisted["entries"][0]["status"], "pending");
    assert!(gguf.is_file());
    let kept = socket_request(&socket, r#"{"op":"custom_clean","action":"keep"}"#).await;
    assert_eq!(kept["kept"][0]["status"], "kept");
    assert!(gguf.is_file());

    let mut reconnect = live.reconnect_rx();
    let generation = *reconnect.borrow_and_update();
    live.set_leases(1);
    let deleted = socket_request(&socket, &delete).await;
    assert_eq!(deleted["deleted"][0], fp);
    assert!(deleted["freed_bytes"].as_u64().unwrap() > 0);
    assert!(!gguf.exists());
    assert_eq!(*reconnect.borrow_and_update(), generation + 1);
    live.set_leases(0);
    let not_found = socket_request(&socket, &delete).await;
    assert_eq!(not_found["error"], "not_found");
    assert!(matches!(peer.done().await, SessionEnd::Reconnect));
    drop(control);

    let mut reconnected = custom_node(&dir.0, config, live);
    reconnected.hardware.models_free_disk_bytes = 1;
    let (peer, _) = Finta::start(
        reconnected,
        welcome(Some(PROTOCOL_VERSION.minor), "", 60_000),
    )
    .await;
    assert!(peer.hello.hardware.as_ref().unwrap().models_free_disk_bytes > 1);
    peer.stop_tx.send(true).unwrap();
    assert!(matches!(peer.done().await, SessionEnd::Shutdown));
}

#[cfg(unix)]
#[tokio::test]
async fn reopening_cache_after_sigkill_removes_only_the_interrupted_download() {
    const CHILD_DIR: &str = "PUBLICOMPUTE_TEST_INTERRUPTED_CUSTOM_DIR";
    const TEST: &str = "session::tests::custom_tests::reopening_cache_after_sigkill_removes_only_the_interrupted_download";
    if let Some(dir) = std::env::var_os(CHILD_DIR).map(PathBuf::from) {
        let live = crate::control::Live::new();
        let normal = HfMock::layers(Duration::ZERO, HfReply::Normal).await;
        let (stages, mut rx) = stage_peer(stage_config(&dir, &normal, &live).await);
        let mut assign = custom_assignment(&normal, 1, 2, 0, 20);
        stages.queue_assignment(assign.clone());
        download_to_ready(&mut rx).await;
        stages.queue_release(release(&assign));
        next_state(&mut rx, State::Stopped).await;

        let stalled = HfMock::layers(Duration::ZERO, HfReply::StallWeights).await;
        let mut config = stage_config(&dir, &stalled, &live).await;
        config.custom_load_timeout = Duration::from_secs(60);
        let (stages, mut rx) = stage_peer(config);
        assign.assign_epoch = 2;
        assign.layer_end = 22;
        assign.custom_source = Some(stalled.source.clone());
        sign_custom_assign(&mut assign);
        stages.queue_assignment(assign);
        next_state(&mut rx, State::Downloading).await;
        let part = model_dir(&dir, &stalled).join("stage_0_22_h.gguf.agent.part");
        wait_for(|| {
            part.metadata()
                .is_ok_and(|metadata| metadata.len() > 128 * 1024)
        })
        .await;
        std::fs::write(
            dir.join("interrupted"),
            model_dir(&dir, &stalled)
                .file_name()
                .unwrap()
                .as_encoded_bytes(),
        )
        .unwrap();
        std::future::pending::<()>().await;
    }

    let dir = Directory::new("custom-kill-recovery");
    let mut child = tokio::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", TEST])
        .env(CHILD_DIR, &dir.0)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let marker = dir.0.join("interrupted");
    wait_for(|| marker.is_file() || child.try_wait().unwrap().is_some()).await;
    let prefix =
        std::fs::read_to_string(marker).expect("the child reached an in-progress download");
    let cache_dir = dir.0.join("custom").join(prefix);
    let installed = cache_dir.join("stage_0_20_h.gguf");
    let unfinished = cache_dir.join("stage_0_22_h.gguf.agent.part");
    let before = std::fs::read(&installed).unwrap();
    assert!(unfinished.is_file());
    child.kill().await.unwrap();

    let cache = CustomCache::open(&dir.0, &dir.0, Duration::from_millis(50), || {})
        .await
        .unwrap();
    assert!(!unfinished.exists());
    assert_eq!(std::fs::read(installed).unwrap(), before);
    assert_eq!(cache.entries().len(), 1);
}

#[cfg(unix)]
#[tokio::test]
async fn hello_and_inventory_report_cached_custom_stages_ple_and_delete() {
    use publicompute_proto::node::CachedCustomStage;

    // 1) Prepare a head stage WITH external PLE and a tail stage WITHOUT PLE.
    let dir = Directory::new("custom-inventory-ple");
    let hf = HfMock::ple(3, HfReply::Normal).await;
    let live = crate::control::Live::new();
    let config = stage_config(&dir.0, &hf, &live).await;
    let cfg = custom_node(&dir.0, config.clone(), live.clone());
    let socket = dir.0.join("agent.sock");
    let control = serve_control(&cfg, &socket);
    let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
    welcome_msg.capability_pub = test_room().0.cap_pub.to_vec();
    let (mut peer, _) = Finta::start(cfg, welcome_msg).await;
    assert!(peer
        .hello
        .models
        .as_ref()
        .unwrap()
        .cached_custom_stages
        .is_empty());

    let head = custom_assignment(&hf, 1, 2, 0, 1);
    peer.manda(coordinator_message::Body::StageAssign(head.clone()))
        .await;
    let expected_head = CachedCustomStage {
        weights_sha256: hf.model.weights_sha256.clone(),
        layer_start: 0,
        layer_end: 1,
        is_head: true,
        is_tail: false,
        has_ple: true,
        commit_sha: hf.source.commit_sha.clone(),
        header_sha256: hf.source.header_sha256.clone(),
        include_mtp: false,
        seedable: false,
    };
    // Mid-session ModelInventory update is emitted as soon as set_prepared completes, before Ready.
    let mut updated = None;
    let mut ready = false;
    while updated.is_none() || !ready {
        peer.attendi(5000, |body| match body {
            node_message::Body::ModelInventory(inv) if !inv.cached_custom_stages.is_empty() => {
                updated = Some(inv.clone());
                Some(())
            }
            node_message::Body::StageStatus(st) if st.state() == State::Ready => {
                ready = true;
                Some(())
            }
            _ => None,
        })
        .await
        .expect("mid-session ModelInventory update and Ready for head stage");
    }
    assert_eq!(updated.unwrap().cached_custom_stages, vec![expected_head.clone()]);
    peer.manda(coordinator_message::Body::StageRelease(release(&head)))
        .await;
    peer.stage(State::Stopped).await;

    let mut tail = custom_assignment(&hf, 2, 2, 1, -1);
    tail.assign_epoch = 2;
    sign_custom_assign(&mut tail);
    peer.manda(coordinator_message::Body::StageAssign(tail.clone()))
        .await;
    let expected_tail = CachedCustomStage {
        weights_sha256: hf.model.weights_sha256.clone(),
        layer_start: 1,
        layer_end: 3,
        is_head: false,
        is_tail: true,
        has_ple: false,
        commit_sha: hf.source.commit_sha.clone(),
        header_sha256: hf.source.header_sha256.clone(),
        include_mtp: false,
        seedable: false,
    };
    let mut updated = None;
    let mut ready = false;
    while updated.is_none() || !ready {
        peer.attendi(5000, |body| match body {
            node_message::Body::ModelInventory(inv) if inv.cached_custom_stages.len() == 2 => {
                updated = Some(inv.clone());
                Some(())
            }
            node_message::Body::StageStatus(st) if st.state() == State::Ready => {
                ready = true;
                Some(())
            }
            _ => None,
        })
        .await
        .expect("mid-session ModelInventory update and Ready for tail stage");
    }
    assert_eq!(
        updated.unwrap().cached_custom_stages,
        vec![expected_head.clone(), expected_tail.clone()]
    );
    peer.manda(coordinator_message::Body::StageRelease(release(&tail)))
        .await;
    peer.stage(State::Stopped).await;
    peer.stop_tx.send(true).unwrap();
    assert!(matches!(peer.done().await, SessionEnd::Shutdown));
    drop(control);

    // 2) Reopen on startup: Hello reports both cached stages (with and without PLE).
    let live2 = crate::control::Live::new();
    let config2 = stage_config(&dir.0, &hf, &live2).await;
    let cfg2 = custom_node(&dir.0, config2, live2);
    let (peer2, _) = Finta::start(cfg2, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
    assert_eq!(
        peer2.hello.models.as_ref().unwrap().cached_custom_stages,
        vec![expected_head.clone(), expected_tail.clone()]
    );
    peer2.stop_tx.send(true).unwrap();
    assert!(matches!(peer2.done().await, SessionEnd::Shutdown));

    // 3) Deleting the PLE file on disk reports has_ple = false in Hello.
    std::fs::remove_file(model_dir(&dir.0, &hf).join("3.gguf")).unwrap();
    let live3 = crate::control::Live::new();
    let config3 = stage_config(&dir.0, &hf, &live3).await;
    let cfg3 = custom_node(&dir.0, config3.clone(), live3.clone());
    let socket3 = dir.0.join("agent-3.sock");
    let control3 = serve_control(&cfg3, &socket3);
    let (peer3, _) = Finta::start(cfg3, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
    let mut head_no_ple = expected_head;
    head_no_ple.has_ple = false;
    assert_eq!(
        peer3.hello.models.as_ref().unwrap().cached_custom_stages,
        vec![head_no_ple, expected_tail]
    );

    // 4) After custom_clean delete, cached_custom_stages omits the deleted stage.
    let fp = hex::encode(&hf.model.weights_sha256);
    let delete = format!(r#"{{"op":"custom_clean","action":"delete","model_fp":"{fp}"}}"#);
    let deleted = socket_request(&socket3, &delete).await;
    assert_eq!(deleted["deleted"][0], fp);
    assert!(matches!(peer3.done().await, SessionEnd::Reconnect));
    drop(control3);

    let cfg4 = custom_node(&dir.0, config3, live3);
    let (peer4, _) = Finta::start(cfg4, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
    assert!(peer4
        .hello
        .models
        .as_ref()
        .unwrap()
        .cached_custom_stages
        .is_empty());
    peer4.stop_tx.send(true).unwrap();
    assert!(matches!(peer4.done().await, SessionEnd::Shutdown));
}

#[cfg(unix)]
#[tokio::test]
async fn hello_and_inventory_report_fused_tail_include_mtp_mid_session_and_after_restart() {
    use publicompute_proto::node::CachedCustomStage;

    let dir = Directory::new("custom-inventory-fused-mtp");
    let hf = HfMock::fused(false, "").await;
    let live = crate::control::Live::new();
    let config = stage_config(&dir.0, &hf, &live).await;
    let cfg = custom_node(&dir.0, config, live);
    let mut welcome_msg = welcome(Some(PROTOCOL_VERSION.minor), "", 60_000);
    welcome_msg.capability_pub = test_room().0.cap_pub.to_vec();
    let (mut peer, _) = Finta::start(cfg, welcome_msg).await;
    assert!(peer
        .hello
        .models
        .as_ref()
        .unwrap()
        .cached_custom_stages
        .is_empty());

    let expected_stage = |include_mtp: bool| CachedCustomStage {
        weights_sha256: hf.model.weights_sha256.clone(),
        layer_start: 2,
        layer_end: 3,
        is_head: false,
        is_tail: true,
        has_ple: false,
        commit_sha: hf.source.commit_sha.clone(),
        header_sha256: hf.source.header_sha256.clone(),
        include_mtp,
        seedable: false,
    };
    let expected_plain = expected_stage(false);
    let expected_fused = expected_stage(true);

    // 1) Plain tail: mid-session ModelInventory reports include_mtp = false.
    let plain_tail = drafting(custom_assignment(&hf, 3, 3, 2, -1), 1, "none", 0);
    peer.manda(coordinator_message::Body::StageAssign(plain_tail.clone()))
        .await;
    let mut updated = None;
    let mut ready = false;
    while updated.is_none() || !ready {
        peer.attendi(5000, |body| match body {
            node_message::Body::ModelInventory(inv) if !inv.cached_custom_stages.is_empty() => {
                updated = Some(inv.clone());
                Some(())
            }
            node_message::Body::StageStatus(st) if st.state() == State::Ready => {
                ready = true;
                Some(())
            }
            _ => None,
        })
        .await
        .expect("mid-session ModelInventory update and Ready for plain tail");
    }
    assert_eq!(updated.unwrap().cached_custom_stages, vec![expected_plain.clone()]);
    peer.manda(coordinator_message::Body::StageRelease(release(&plain_tail)))
        .await;
    peer.stage(State::Stopped).await;

    // 2) Fused tail: mid-session ModelInventory reports both tails with distinct include_mtp.
    let fused_tail = drafting(custom_assignment(&hf, 3, 3, 2, -1), 2, "mtp", 1);
    peer.manda(coordinator_message::Body::StageAssign(fused_tail.clone()))
        .await;
    let mut updated = None;
    let mut ready = false;
    while updated.is_none() || !ready {
        peer.attendi(5000, |body| match body {
            node_message::Body::ModelInventory(inv) if inv.cached_custom_stages.len() == 2 => {
                updated = Some(inv.clone());
                Some(())
            }
            node_message::Body::StageStatus(st) if st.state() == State::Ready => {
                ready = true;
                Some(())
            }
            _ => None,
        })
        .await
        .expect("mid-session ModelInventory update and Ready for fused tail");
    }
    assert_eq!(
        updated.unwrap().cached_custom_stages,
        vec![expected_plain.clone(), expected_fused.clone()]
    );
    peer.manda(coordinator_message::Body::StageRelease(release(&fused_tail)))
        .await;
    peer.stage(State::Stopped).await;
    peer.stop_tx.send(true).unwrap();
    assert!(matches!(peer.done().await, SessionEnd::Shutdown));

    // 3) Restart: Hello reports both plain and fused tails with their include_mtp flags.
    let live2 = crate::control::Live::new();
    let config2 = stage_config(&dir.0, &hf, &live2).await;
    let cfg2 = custom_node(&dir.0, config2, live2);
    let (peer2, _) = Finta::start(cfg2, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
    assert_eq!(
        peer2.hello.models.as_ref().unwrap().cached_custom_stages,
        vec![expected_plain, expected_fused]
    );
    peer2.stop_tx.send(true).unwrap();
    assert!(matches!(peer2.done().await, SessionEnd::Shutdown));
}
