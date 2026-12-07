use std::{
    io,
    path::{Path, PathBuf},
};

use publicompute_proto::node::{StageAssign, StageRelease};

use super::*;
use crate::{
    custom_cache::CustomCache,
    gguf_partial::{
        tests::{offline_head_fixture, HfMock, HfReply},
        DiskSpace, SpaceChecker,
    },
    stages::{self, TlsFiles},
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
    assignment.layer_start = start;
    assignment.layer_end = end;
    assignment.model = Some(hf.model.clone());
    assignment.custom_source = Some(hf.source.clone());
    assignment.room_id = "custom-room".into();
    assignment
}

fn release(assignment: &StageAssign) -> StageRelease {
    StageRelease {
        chain_id: assignment.chain_id.clone(),
        assign_epoch: assignment.assign_epoch,
        reason: "test release".into(),
    }
}

fn stage_peer(config: StagesConfig) -> (Arc<Stages>, mpsc::Receiver<StageStatus>) {
    let stages = Stages::new(config);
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

async fn stage_log(dir: &Path, a: &StageAssign) -> String {
    let path = dir
        .join("log")
        .join(format!("stage-{}-{}.log", a.chain_id, a.assign_epoch));
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let log = std::fs::read_to_string(&path).unwrap_or_default();
            if log.contains("[fake-stage]") {
                break log;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("fake-stage wrote its arguments")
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
    let (model, source) = offline_head_fixture(&dir.0).await;
    let live = crate::control::Live::new();
    let cache = CustomCache::open(&dir.0, &dir.0, Duration::from_millis(50), || {})
        .await
        .unwrap();
    let (stages, mut rx) = stage_peer(StagesConfig {
        model: None,
        weights_sha256: vec![],
        custom_cache: Some(cache),
        disk_reservations: live.disk_reservations.clone(),
        live_notify: Some(live),
        vram_probe: Some(|_| 4 << 20),
        ram_probe: Some(|_| 8 << 20),
        ..cfg_test(&dir.0)
    });
    let mut assign = assignment("custom-offline", 1, 1, 2, 0);
    assign.model = Some(model.clone());
    assign.custom_source = Some(source);
    assign.layer_end = 1;
    assign.room_id = "new-room".into();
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
    let (model, source) = offline_head_fixture(&dir.0).await;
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
    stages.queue_assignment(assign.clone());
    next_state(&mut rx, State::Downloading).await;
    next_state(&mut rx, State::Downloading).await;
    next_state(&mut rx, State::Loading).await;
    let log = dir.0.join("log/stage-cached-oom-1.log");
    wait_for(|| {
        std::fs::read_to_string(&log).is_ok_and(|text| text.matches("more stderr").count() == 25)
    })
    .await;
    stages.queue_release(release(&assign));
    assert!(next_state(&mut rx, State::Failed).await.load_oom);
}

#[tokio::test]
async fn standard_head_reports_the_same_process_telemetry() {
    let dir = Directory::new("standard-stage-telemetry");
    let (stages, mut rx) = stage_peer(StagesConfig {
        vram_probe: Some(|pid| {
            assert!(pid > 0);
            4 << 20
        }),
        ram_probe: Some(|pid| {
            assert!(pid > 0);
            8 << 20
        }),
        ..cfg_test(&dir.0)
    });
    let assign = assignment("standard", 1, 1, 2, 0);
    stages.queue_assignment(assign.clone());
    next_state(&mut rx, State::Loading).await;
    let ready = next_state(&mut rx, State::Ready).await;
    stages.attivita(true);
    let running = next_state(&mut rx, State::Running).await;
    for status in [ready, running] {
        assert_eq!(
            (status.vram_used_bytes, status.ram_used_bytes),
            (4 << 20, 8 << 20)
        );
    }
    stages.queue_release(release(&assign));
    next_state(&mut rx, State::Stopped).await;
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
        let log = stage_log(&dir.0, &assign).await;
        assert!(log.contains(&format!(
            "--model {}",
            model_dir(&dir.0, &hf).join(filename).display()
        )));
        assert!(log.contains("--timeout-s 5"), "{log}");
        wait_for(|| {
            std::fs::read_to_string(dir.0.join("log/stage-custom-chain-1.log"))
                .unwrap()
                .contains("CUDA_VISIBLE_DEVICES=GPU-test")
        })
        .await;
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
            let previous_requests = hf.requests();
            stages.queue_assignment(assign.clone());
            download_to_ready(&mut rx).await;
            let log = stage_log(&dir.0, &assign).await;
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
    stages.queue_assignment(assign.clone());
    download_to_ready(&mut rx).await;
    assert_eq!(hf.whole_file_requests(), 1);
    assert_eq!(live.disk_reservations.reserved_bytes(), 0);
    stages.queue_release(release(&assign));
    next_state(&mut rx, State::Stopped).await;
}

#[tokio::test]
async fn release_cancels_the_download_and_removes_partial_files() {
    let dir = Directory::new("custom-cancel");
    let hf = HfMock::layers(Duration::ZERO, HfReply::StallWeights).await;
    let live = crate::control::Live::new();
    let (stages, mut rx) = stage_peer(stage_config(&dir.0, &hf, &live).await);
    let assign = custom_assignment(&hf, 1, 2, 0, 20);
    let part = model_dir(&dir.0, &hf).join("stage_0_20_h.gguf.agent.part");
    stages.queue_assignment(assign.clone());
    next_state(&mut rx, State::Downloading).await;
    wait_for(|| {
        part.metadata()
            .is_ok_and(|metadata| metadata.len() > 128 * 1024)
    })
    .await;
    stages.queue_release(release(&assign));
    let stopped = next_state(&mut rx, State::Stopped).await;
    assert!(!stopped.load_oom && !part.exists());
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
        assert!(terminal.error.contains(text), "{failure}: {terminal:?}");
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
    cfg.ca_path = Some(dir.0.join("ca.pem"));
    cfg.env
        .push(("FAKE_STAGE_START_DELAY_MS".into(), "350".into()));
    let (stages, mut rx) = stage_peer(cfg);
    stages.set_tls_files(TlsFiles {
        cert: Some(dir.0.join("node-cert.pem")),
        key: Some(dir.0.join("node-key.pem")),
        cap_pub: Some(dir.0.join("capability.pub")),
    });
    let mut assign = custom_assignment(&hf, 1, 2, 0, 20);
    assign.capability = b"original".to_vec();
    stages.queue_assignment(assign.clone());
    next_state(&mut rx, State::Downloading).await;
    let cap = dir.0.join("tls/capability-custom-chain-1.bin");
    assert_eq!(std::fs::read(&cap).unwrap(), b"original");
    wait_for(|| hf.weight_requests() > 0).await;
    assign.capability = b"renewed-during-download".to_vec();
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
    assign.capability = b"renewed-during-load".to_vec();
    stages.queue_assignment(assign.clone());
    loop {
        let update = status(&mut rx).await;
        if update.state() == State::Ready {
            break;
        }
        assert_eq!(update.state(), State::Loading);
    }
    assign.capability = b"renewed-when-ready".to_vec();
    stages.queue_assignment(assign.clone());
    next_state(&mut rx, State::Ready).await;
    assert_eq!(std::fs::read(cap).unwrap(), assign.capability);
    assert_eq!(
        stage_log(&dir.0, &assign)
            .await
            .matches("[fake-stage] head args:")
            .count(),
        1
    );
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
            assert_eq!(update.state(), State::Downloading, "{update:?}");
        }
        if release_early {
            let log = dir.0.join("log/stage-custom-chain-1.log");
            wait_for(|| {
                std::fs::read_to_string(&log)
                    .is_ok_and(|text| text.matches("more stderr").count() == 25)
            })
            .await;
            stages.queue_release(release(&assign));
        }
        if ready {
            next_state(&mut rx, State::Ready).await;
        }
        let failed = next_state(&mut rx, State::Failed).await;
        assert_eq!(failed.load_oom, oom, "{name}: {failed:?}");
    }
}

fn custom_node(dir: &Path, config: StagesConfig, live: Arc<crate::control::Live>) -> NodeConfig {
    let stages = Stages::new(config);
    let progress = Arc::new(Progress::default());
    let engine = Arc::new(Engine::Stages(StadiEngine {
        stages: stages.clone(),
        attive: Default::default(),
        limits: test_limits(),
        progress: progress.clone(),
    }));
    let sup = Supervisor::with_state(
        engine,
        SupervisorCfg {
            managed: None,
            expected_model: None,
            probe_interval: Duration::from_secs(3600),
            settle: Duration::from_millis(500),
            max_restarts: 3,
            restart_window: Duration::from_secs(600),
            backoff_base: Duration::from_millis(50),
            backoff_max: Duration::from_millis(200),
            recycle: None,
            start_timeout: Duration::from_secs(5),
            maintenance_tick: Duration::from_millis(100),
        },
        Arc::new(Stats::new(None)),
        progress,
        watch::channel(EngineState::Parked).0,
        None,
    );
    NodeConfig {
        model: ModelRef::default(),
        costs: None,
        hardware: Default::default(),
        disk_dir: dir.to_owned(),
        sup,
        stages: Some(stages),
        stage_engine: None,
        region: String::new(),
        nat_class: String::new(),
        iroh_node_id: String::new(),
        slots: 1,
        contribution: contributo_prova("custom"),
        gpu: Default::default(),
        model_paths: None,
        output: watch::channel(false).1,
        live,
        model_store: None,
    }
}

fn test_limits() -> Limits {
    Limits {
        prefill_stall: Duration::from_secs(4),
        decode_stall: Duration::from_secs(4),
        request_max: Duration::from_secs(10),
        call_timeout: Duration::from_secs(3),
        step_timeout: Duration::from_secs(3),
        probe_timeout: Duration::from_secs(2),
    }
}

#[cfg(unix)]
#[tokio::test]
async fn broken_custom_cache_keeps_public_stages_and_omits_custom_hello_feature() {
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
        let standard = assignment("public", 1, 1, 2, 0);
        let mut custom = standard.clone();
        custom.chain_id = "custom".into();
        custom.custom_source = Some(Default::default());
        stages.queue_assignment(custom);
        let refused = next_state(&mut rx, State::Failed).await;
        assert!(refused.error.contains("custom model cache is unavailable"));
        stages.queue_assignment(standard.clone());
        next_state(&mut rx, State::Loading).await;
        next_state(&mut rx, State::Ready).await;
        stages.queue_release(release(&standard));
        next_state(&mut rx, State::Stopped).await;
        assert_eq!(std::fs::read(marker).unwrap(), b"preserve");
        if !symlink {
            assert_eq!(
                std::fs::read(dir.0.join("pending-cleanup.json")).unwrap(),
                b"{broken"
            );
        }
    }
}

#[tokio::test]
async fn stage_only_session_serves_custom_chat_without_standard_weights() {
    let dir = Directory::new("custom-chat");
    let hf = HfMock::layers(Duration::ZERO, HfReply::Normal).await;
    let live = crate::control::Live::new();
    let cfg = custom_node(&dir.0, stage_config(&dir.0, &hf, &live).await, live);
    let mut offer = offerta_chat(&cfg, "custom-chat", "hello", 12);
    offer.model = Some(hf.model.clone());
    let mut wrong = offer.clone();
    wrong.lease.as_mut().unwrap().lease_id = "standard-lease".into();
    wrong.model = Some(modello_prova());
    let (mut peer, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
    assert_eq!(peer.hello.protocol_version, Some(PROTOCOL_VERSION));
    assert!(peer
        .hello
        .features
        .contains(&(AgentFeature::CustomPartialDownload as i32)));
    assert!(!peer
        .hello
        .features
        .contains(&(AgentFeature::EngineSwitch as i32)));
    assert!(peer.hello.models.as_ref().unwrap().models.is_empty());
    let assign = custom_assignment(&hf, 1, 2, 0, 20);
    peer.manda(coordinator_message::Body::StageAssign(assign.clone()))
        .await;
    peer.stage(State::Downloading).await;
    let ready = peer.stage(State::Ready).await;
    assert!(ready.ram_used_bytes > 0 && ready.vram_used_bytes > 0);
    peer.accept_chat(offer).await;
    peer.update_lease(lease_update::Status::RenewedUntil(Timestamp::from(
        std::time::SystemTime::now(),
    )))
    .await;
    let (deltas, result) = tokio::time::timeout(
        Duration::from_secs(5),
        coordinatore(peer._server.clone(), "custom-chat".into(), None),
    )
    .await
    .unwrap();
    assert!(!deltas.is_empty());
    assert!(matches!(
        result.outcome,
        Some(request_result::Outcome::Completion(_))
    ));
    assert!(peer.stage(State::Running).await.vram_used_bytes > 0);
    peer.stage(State::Ready).await;
    peer.manda(coordinator_message::Body::WorkOffer(wrong))
        .await;
    let rejection = peer
        .attendi(3000, |body| match body {
            node_message::Body::LeaseReject(reject) => Some(reject.clone()),
            _ => None,
        })
        .await
        .unwrap();
    assert_eq!(rejection.lease_id, "standard-lease");
    assert_eq!(rejection.reason(), LeaseRejectReason::ModelNotReady);
    peer.manda(coordinator_message::Body::StageRelease(release(&assign)))
        .await;
    peer.stage(State::Stopped).await;
    peer.stop_tx.send(true).unwrap();
    assert!(matches!(peer.done().await, SessionEnd::Shutdown));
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
    let control = crate::control::Control::new(
        cfg.contribution.clone(),
        cfg.gpu.clone(),
        cfg.live.clone(),
        cfg.sup.subscribe(),
        cfg.model.clone(),
        cfg.model_paths.clone(),
    )
    .stage_only(true)
    .with_models(cfg.model_store.clone(), None);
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
    let config = stage_config(&dir.0, &hf, &live).await;
    let cfg = custom_node(&dir.0, config.clone(), live.clone());
    let cache = config.custom_cache.clone().unwrap();
    let socket = dir.0.join("agent.sock");
    let control = serve_control(&cfg, &socket);
    let revision = cfg.contribution.preference().revision;
    let (mut peer, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
    peer.manda(room_status("custom-room", revision)).await;
    let assign = custom_assignment(&hf, 1, 2, 0, 20);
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
    assert_eq!(during["download"]["state"], "downloading");
    assert_eq!(
        during["download"]["bytes"],
        during["custom_download"]["bytes"]
    );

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
async fn saved_model_switch_waits_for_custom_stage_but_explicit_qwen4_switch_still_exits() {
    use crate::{
        contribution::{ModelSelection, Preference, PreferenceMode},
        models::{self, tests::cached_weights},
    };
    let dir = Directory::new("custom-switch");
    let hf = HfMock::layers(Duration::ZERO, HfReply::StallWeights).await;
    let live = crate::control::Live::new();
    let mut config = stage_config(&dir.0, &hf, &live).await;
    config.custom_load_timeout = Duration::from_secs(1000);
    let mut cfg = custom_node(&dir.0, config, live.clone());
    let standard = models::find("qwen4-35b-a3b", None).unwrap();
    let store = Arc::new(models::Store::new(&dir.0));
    store.prepare().unwrap();
    cached_weights(&store, standard);
    cfg.model_store = Some(store.clone());
    cfg.contribution = Contribution::open(
        &dir.0,
        Preference {
            modo: PreferenceMode::Usage,
            model: Some(ModelSelection::from(standard)),
            revision: 0,
        },
    )
    .unwrap();
    let preference = cfg.contribution.clone();
    let socket = dir.0.join("agent.sock");
    let control = serve_control(&cfg, &socket);
    let (mut peer, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
    let assign = custom_assignment(&hf, 1, 2, 0, 20);
    peer.manda(coordinator_message::Body::StageAssign(assign.clone()))
        .await;
    peer.stage(State::Downloading).await;
    wait_for(|| hf.weight_requests() > 0).await;
    {
        let _commands = live.changes.commands.lock().await;
        control.resume_saved_model();
    }
    let mut changes = live.changes.subscribe();
    tokio::time::timeout(
        Duration::from_secs(3),
        changes.wait_for(|pending| {
            pending
                .as_ref()
                .is_some_and(|change| change.automatic() && change.deferred_for_test())
        }),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(!peer.task.is_finished() && live.changes.switching().is_none());
    assert!(peer
        .attendi(100, |message| matches!(
            message,
            node_message::Body::Leaving(_)
        )
        .then_some(()))
        .await
        .is_none());
    assert!(model_dir(&dir.0, &hf)
        .join("stage_0_20_h.gguf.agent.part")
        .exists());

    let use_qwen = format!(
        r#"{{"op":"preference","mode":"use","model":"{}"}}"#,
        standard.id
    );
    let response = socket_request(&socket, &use_qwen).await;
    assert_eq!(response["state"], "switching");
    peer.acknowledge_leaving(0).await;
    assert!(
        !peer.task.is_finished(),
        "the explicit switch gives the chain time to drain"
    );
    peer.manda(coordinator_message::Body::StageRelease(release(&assign)))
        .await;
    peer.stage(State::Stopped).await;
    let SessionEnd::SwitchModel(change) = peer.done().await else {
        panic!("expected explicit model switch")
    };
    assert!(!change.automatic());
    assert!(
        live.changes
            .commit(change, store.clone(), &preference)
            .await
    );
    assert_eq!(
        store.active(|_, _| true).unwrap().unwrap().0.id,
        standard.id
    );
    assert!(!model_dir(&dir.0, &hf)
        .join("stage_0_20_h.gguf.agent.part")
        .exists());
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
async fn standard_and_custom_downloads_share_disk_reservations() {
    let dir = Directory::new("custom-reservations");
    let store = crate::models::Store::new(&dir.0);
    store.prepare().unwrap();
    let live = crate::control::Live::new();
    let available = DiskSpace.available_bytes(&dir.0).unwrap();
    let _custom = live
        .disk_reservations
        .reserve_custom(available, || Ok(available))
        .unwrap()
        .unwrap();
    assert!(store
        .reserve_download_space(1, &live.disk_reservations)
        .is_err());
    drop(_custom);
    let _standard = store
        .reserve_download_space(1024, &live.disk_reservations)
        .unwrap();
    assert!(live
        .disk_reservations
        .reserve_custom(available, || Ok(available))
        .unwrap()
        .is_none());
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
    let (mut peer, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;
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
async fn running_custom_stage_use_other_installed_model_waits_for_release_then_switches() {
    use crate::models::{self, tests::cached_weights};

    let dir = Directory::new("custom-running-use-switch");
    let hf = HfMock::layers(Duration::ZERO, HfReply::Normal).await;
    let live = crate::control::Live::new();
    let config = stage_config(&dir.0, &hf, &live).await;
    let mut cfg = custom_node(&dir.0, config, live.clone());
    let standard = models::find("qwen4-35b-a3b", None).unwrap();
    let store = Arc::new(models::Store::new(&dir.0));
    store.prepare().unwrap();
    cached_weights(&store, standard);
    cfg.model_store = Some(store.clone());
    let stages = cfg.stages.clone().unwrap();
    let preference = cfg.contribution.clone();
    let socket = dir.0.join("agent.sock");
    let _control = serve_control(&cfg, &socket);
    let (mut peer, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;

    let assign = custom_assignment(&hf, 1, 2, 0, 20);
    peer.manda(coordinator_message::Body::StageAssign(assign.clone()))
        .await;
    peer.stage(State::Ready).await;
    stages.attivita(true);
    peer.stage(State::Running).await;

    let use_qwen = format!(
        r#"{{"op":"preference","mode":"use","model":"{}"}}"#,
        standard.id
    );
    let response = socket_request(&socket, &use_qwen).await;
    assert_eq!(response["state"], "switching");
    peer.acknowledge_leaving(0).await;
    // The running custom stage must stay alive until StageRelease arrives.
    assert!(!peer.task.is_finished() && stages.has_chain());
    assert!(peer
        .attendi(100, |body| match body {
            node_message::Body::StageStatus(st) if st.state() == State::Stopped => Some(()),
            _ => None,
        })
        .await
        .is_none());

    peer.manda(coordinator_message::Body::StageRelease(release(&assign)))
        .await;
    peer.stage(State::Stopped).await;
    let SessionEnd::SwitchModel(change) = peer.done().await else {
        panic!("expected SessionEnd::SwitchModel");
    };
    assert!(!change.automatic());
    assert!(live.changes.commit(change, store.clone(), &preference).await);
    assert_eq!(
        store.active(|_, _| true).unwrap().unwrap().0.id,
        standard.id
    );
}

#[cfg(unix)]
#[tokio::test]
async fn release_of_downloading_custom_stage_frees_disk_reservation_for_uninstalled_model() {
    use crate::models::tests::fixture_model;

    struct FixedSpace(u64);

    impl SpaceChecker for FixedSpace {
        fn available_bytes(&self, _: &Path) -> io::Result<u64> {
            Ok(self.0)
        }
    }

    const FIXED_FREE_BYTES: u64 = 4 << 30;
    let dir = Directory::new("custom-tight-disk-release");
    let hf = HfMock::layers(Duration::ZERO, HfReply::StallWeights).await;
    let live = crate::control::Live::new();
    let mut config = stage_config(&dir.0, &hf, &live).await;
    config.custom_load_timeout = Duration::from_secs(1000);
    config.space_checker = Arc::new(FixedSpace(FIXED_FREE_BYTES));
    let store = Arc::new(
        crate::models::Store::new(&dir.0).with_space_checker(Arc::new(FixedSpace(FIXED_FREE_BYTES))),
    );
    store.prepare().unwrap();
    let mut cfg = custom_node(&dir.0, config, live.clone());
    cfg.model_store = Some(store.clone());
    let (mut peer, _) = Finta::start(cfg, welcome(Some(PROTOCOL_VERSION.minor), "", 60_000)).await;

    let assign = custom_assignment(&hf, 1, 2, 0, 20);
    peer.manda(coordinator_message::Body::StageAssign(assign.clone()))
        .await;
    peer.stage(State::Downloading).await;
    wait_for(|| live.disk_reservations.reserved_for_standard() > 0).await;

    let custom_reserved = live.disk_reservations.reserved_for_standard();
    let size = FIXED_FREE_BYTES.saturating_sub((512 << 20) + (custom_reserved / 2).max(1));
    assert!(FIXED_FREE_BYTES >= size + (512 << 20));
    assert!(FIXED_FREE_BYTES.saturating_sub(custom_reserved) < size + (512 << 20));

    let mut model = fixture_model("tight-uninstalled", b"weights");
    model.files[0].bytes = size;
    let model = Box::leak(Box::new(model));

    // While the custom download holds its reservation, starting an uninstalled model fails on disk space.
    let (hold_tx, hold_rx) = oneshot::channel();
    assert!(live
        .changes
        .request(&live, &store, model, Some(hold_rx))
        .is_err());
    drop(hold_tx);

    // Cancelling the custom download via StageRelease immediately drops reserved.custom.
    peer.manda(coordinator_message::Body::StageRelease(release(&assign)))
        .await;
    peer.stage(State::Stopped).await;
    assert_eq!(live.disk_reservations.reserved_for_standard(), 0);

    // Now the uninstalled model passes the disk check and enters downloading.
    let (hold_tx, hold_rx) = oneshot::channel();
    let (installed, missing) = live
        .changes
        .request(&live, &store, model, Some(hold_rx))
        .expect("uninstalled model should fit once custom reservation is released");
    assert!(!installed && missing == size);
    live.changes.cancel();
    drop(hold_tx);

    peer.stop_tx.send(true).unwrap();
    assert!(matches!(peer.done().await, SessionEnd::Shutdown));
}
