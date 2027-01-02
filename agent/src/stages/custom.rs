//! Custom room stage preparation, caching, and background full-model completion.

use std::{
    io,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use publicompute_proto::node::CustomStageFile;

use super::{Role, StageAssign, Stages};
use crate::{
    custom_cache::{self, ActiveGuard, FileSidecar, StageSidecar},
    gguf_partial::{
        self, DownloadProgress, HttpDownloadClient, RecomposeError, RecomposeOptions,
        SiblingSource, StageSliceSpec, ValidatedCustomSource,
    },
    models::ModelPaths,
};

pub(super) struct Prepared {
    pub model: ModelPaths,
    pub layer_end: u32,
    pub weight_bytes: u64,
    pub architecture: String,
}

pub(super) struct Progress<'a> {
    stages: &'a Stages,
    assignment: &'a StageAssign,
}

impl<'a> Progress<'a> {
    pub fn new(stages: &'a Stages, assignment: &'a StageAssign) -> Self {
        Self { stages, assignment }
    }

    pub async fn start(&self) {
        self.publish(true).await;
    }

    pub fn update(&self, done: u64, total: u64) {
        let changed = {
            let mut state = self.stages.interno.lock().unwrap();
            let tx = state.tx.clone();
            let Some(stage) = state.attivo.as_mut().filter(|stage| {
                stage.chain_id == self.assignment.chain_id
                    && stage.epoch == self.assignment.assign_epoch
                    && !stage.closing
            }) else {
                return;
            };
            let Some(download) = stage.custom_download.as_mut() else {
                return;
            };
            let changed = (done, total) != (download.bytes, download.total_bytes);
            download.bytes = done;
            download.total_bytes = total;
            stage.last.downloaded_bytes = done;
            stage.last.download_total_bytes = total;
            if stage.download_update_due() {
                if let Some(tx) = tx {
                    if tx.try_send(stage.last.clone()).is_ok() {
                        stage.download_sent();
                    }
                }
            }
            changed
        };
        if changed {
            self.stages.notify();
        }
    }

    pub async fn finish(&self) {
        self.publish(false).await;
    }

    async fn publish(&self, initial: bool) {
        if let Some(slot) = self.stages.status_slot().await {
            let mut state = self.stages.interno.lock().unwrap();
            if let Some(stage) = state.attivo.as_mut().filter(|stage| {
                stage.chain_id == self.assignment.chain_id
                    && stage.epoch == self.assignment.assign_epoch
                    && !stage.closing
            }) {
                let last = stage.download_sent.map_or(0, |(bytes, _)| bytes);
                if initial || stage.last.downloaded_bytes > last {
                    stage.download_sent();
                    slot.send(stage.last.clone());
                }
            }
        }
    }
}

fn external_path(dir: &Path, file: &CustomStageFile) -> gguf_partial::Result<PathBuf> {
    if gguf_partial::is_stage_cache_name(&file.local_name) {
        return Err(RecomposeError::InvalidStage(
            "external file name conflicts with the stage cache".into(),
        ));
    }
    Ok(dir.join(&file.local_name))
}

async fn prepared(
    path: PathBuf,
    sidecar: &StageSidecar,
    ple: Option<PathBuf>,
    draft: Option<PathBuf>,
    offload_layers: Option<std::ops::Range<u32>>,
    moe_cache_mib: u32,
) -> gguf_partial::Result<Prepared> {
    let trunk_path = path.clone();
    let draft_path = draft.clone();
    let fused = sidecar.include_mtp.then(|| path.clone());
    let weight_bytes = tokio::task::spawn_blocking(move || {
        // Custom weights come from the user's model: check the fused draft block before loading them.
        if let Some(weights) = fused {
            gguf_partial::verify_fused_mtp_tail_file(&weights)?;
        }
        // VRAM floor for hosts without per-PID accounting (e.g. WSL2):
        // GPU trunk + sidecar MTP + `moe_cache_mib`; excludes PLE and CPU-offloaded experts.
        let trunk_gpu_bytes = gguf_partial::local_stage_gpu_bytes_with_offload(&trunk_path, offload_layers)?;
        // Sidecar MTP weights always stay in VRAM.
        let draft_gpu_bytes = match draft_path {
            Some(file) => gguf_partial::local_stage_gpu_bytes_with_offload(&file, None)?,
            None => 0,
        };
        let moe_cache_bytes = (moe_cache_mib as u64).saturating_mul(1 << 20);
        Ok::<_, RecomposeError>(
            trunk_gpu_bytes
                .saturating_add(draft_gpu_bytes)
                .saturating_add(moe_cache_bytes),
        )
    })
    .await
    .map_err(io::Error::other)??;
    Ok(Prepared {
        model: ModelPaths {
            model: path,
            trunk_shards: vec![],
            head_shards: ple.into_iter().collect(),
            tail_mtp: draft,
        },
        layer_end: sidecar.layer_end,
        weight_bytes,
        architecture: sidecar.report.architecture.clone(),
    })
}

async fn save_sidecar(path: &Path, sidecar: &StageSidecar) -> gguf_partial::Result<()> {
    let path = path.to_owned();
    let sidecar = sidecar.clone();
    tokio::task::spawn_blocking(move || sidecar.save(&path))
        .await
        .map_err(io::Error::other)?
}

impl Stages {
    // Order: check draft compatibility, reuse cache or reserve+recompose slice, fetch PLE/MTP, save sidecar, verify+size.
    pub(super) async fn prepare_custom(
        &self,
        assignment: &StageAssign,
        role: Role,
        validated: &ValidatedCustomSource,
        active_guard: &ActiveGuard,
        cancel: &AtomicBool,
        on_progress: &mut (dyn FnMut(u64, u64) + Send),
    ) -> gguf_partial::Result<Prepared> {
        let source = &validated.source;
        let model_fp = &validated.model_fp;
        let is_head = role == Role::Head;
        let is_tail = role == Role::Tail;
        let profile = super::engine_profile(assignment)
            .map_err(|error| RecomposeError::InvalidStage(error.to_string()))?;
        // Only a drafting tail may request the draft file.
        let draft = validated
            .tail_mtp
            .as_ref()
            .filter(|_| is_tail && profile.mtp);
        // Without a draft file the drafting tail takes the block fused into the trunk.
        let include_mtp =
            is_tail && profile.mtp && profile.draft_max_tokens > 0 && validated.tail_mtp.is_none();
        let layer_end = u32::try_from(assignment.layer_end).ok();
        let (candidate, _) = gguf_partial::custom_stage_paths(
            &self.cfg.models_dir,
            &model_fp[..16],
            assignment.layer_start,
            layer_end.unwrap_or(0),
            is_head,
            is_tail,
            include_mtp,
        )?;
        let dir = candidate.parent().unwrap();
        let mut progress = DownloadProgress::new(cancel, on_progress, 0, 0);
        let cached = custom_cache::lookup_stage(
            dir,
            model_fp,
            &source.commit_sha,
            validated.expected_header_sha256.as_deref(),
            assignment.layer_start,
            i64::from(assignment.layer_end),
            is_head,
            is_tail,
            include_mtp,
            &mut progress,
        )
        .await?;

        let cached_split_count = cached.as_ref().and_then(|(_, sidecar)| {
            sidecar
                .split_count
                .or_else(|| (source.files.len() == 1).then_some(1))
        });
        // Refuse the wrong weights before sizing them or fetching a draft that they cannot use.
        let check_weights = |architecture: &str| {
            if draft.is_some() || include_mtp {
                super::check_draft_architecture(assignment, architecture)
                    .map_err(|error| RecomposeError::InvalidStage(error.to_string()))?;
            }
            Ok::<_, RecomposeError>(())
        };
        let mut client = None;
        let mut plan = None;
        let (path, mut sidecar, split_count, end, output_bytes, extra, header_sha256) =
            if let Some(count) = cached_split_count {
                let (path, sidecar) = cached.unwrap();
                check_weights(&sidecar.report.architecture)?;
                let (_, extra) = gguf_partial::classify_custom_files(source, count)?;
                let bytes = sidecar.report.output_bytes;
                let end = sidecar.layer_end;
                let header_sha = sidecar.header_sha256.clone();
                (path, Some(sidecar), count, end, bytes, extra, header_sha)
            } else {
                let http = self.custom_download_client()?;
                let (remote, model, extra) =
                    gguf_partial::inspect_custom_model(&http, validated, cancel).await?;
                check_weights(&model.info.architecture)?;
                let count = source.files.len() - usize::from(extra.is_some());
                let end = layer_end.unwrap_or(model.info.n_layer);
                if is_tail != (end == model.info.n_layer) {
                    return Err(RecomposeError::InvalidStage(
                        "layer range does not match the stage role".into(),
                    ));
                }
                let header_sha = validated
                    .expected_header_sha256
                    .clone()
                    .unwrap_or_else(|| model.info.header_sha256.clone());
                let spec = StageSliceSpec {
                    layer_start: assignment.layer_start,
                    layer_end: Some(end),
                    external_ple: extra.is_some(),
                    include_mtp,
                    drop_tensors: vec![],
                    expected_header_sha256: validated.expected_header_sha256.clone(),
                };
                let (path, _) = gguf_partial::custom_stage_paths(
                    &self.cfg.models_dir,
                    &model_fp[..16],
                    spec.layer_start,
                    end,
                    is_head,
                    is_tail,
                    include_mtp,
                )?;
                let bytes = gguf_partial::recomposed_size(&model, &spec)?;
                let sidecar = cached.and_then(|(cached_path, stage)| {
                    (cached_path == path && stage.report.output_bytes == bytes).then_some(stage)
                });
                if sidecar.is_none() {
                    plan = Some((remote, model, spec));
                }
                client = Some(http);
                (path, sidecar, count, end, bytes, extra, header_sha)
            };
        if layer_end.is_none() {
            {
                let mut state = self.interno.lock().unwrap();
                if let Some(download) = state
                    .attivo
                    .as_mut()
                    .and_then(|stage| stage.custom_download.as_mut())
                {
                    download.layer_end = Some(end);
                }
            }
            active_guard.set_layer_end(end);
            self.notify();
        }

        // Head and tail are different stages, so a stage needs at most one whole file.
        let extra = extra.filter(|_| is_head).or(draft);
        let external = extra.map(|file| external_path(dir, file)).transpose()?;
        let stage_bytes = if sidecar.is_none() { output_bytes } else { 0 };
        progress.next_phase(stage_bytes);
        let cached_external = if let (Some(file), Some(external)) = (extra, &external) {
            gguf_partial::verify_cached_file(
                external,
                &file.sha256,
                file.size,
                sidecar.as_ref().and_then(|stage| {
                    if is_head {
                        stage.ple_file.as_ref()
                    } else {
                        stage.mtp_file.as_ref()
                    }
                }),
                &mut progress,
            )
            .await?
        } else {
            None
        };
        let external_bytes = extra
            .filter(|_| cached_external.is_none())
            .map_or(0, |file| file.size);
        let bytes = stage_bytes
            .checked_add(external_bytes)
            .ok_or_else(|| RecomposeError::InvalidStage("combined stage size overflows".into()))?;
        let options = RecomposeOptions::default();
        let space = self.cfg.space_checker.as_ref();
        if bytes != 0 {
            gguf_partial::prepare_destination(&path)?;
            let mut available = 0;
            progress.reservation = Some(
                self.cfg
                    .disk_reservations
                    .reserve_custom(bytes, || {
                        available = space.available_bytes(dir)?;
                        Ok(available.saturating_sub(options.disk_reserve_bytes))
                    })?
                    .ok_or_else(|| RecomposeError::InsufficientSpace {
                        required: bytes.saturating_add(options.disk_reserve_bytes),
                        available: available
                            .saturating_sub(self.cfg.disk_reservations.reserved_bytes()),
                    })?,
            );
        }

        if let Some((mut remote, model, spec)) = plan {
            progress.next_phase(external_bytes);
            let report = gguf_partial::recompose_model_with_progress(
                &mut remote,
                &model,
                &spec,
                &path,
                space,
                &options,
                Some(SiblingSource {
                    sibling_dir: dir,
                    expected_model_fp: model_fp,
                    expected_commit_sha: &source.commit_sha,
                    expected_header_sha256: &header_sha256,
                }),
                &mut progress,
            )
            .await?;
            let file_stamp = gguf_partial::file_stamp(&path, report.output_bytes)?
                .ok_or_else(|| RecomposeError::Integrity("installed stage file changed".into()))?;
            let stage = StageSidecar {
                report,
                file_stamp,
                model_fp: model_fp.clone(),
                model_id: assignment.model.as_ref().unwrap().model_id.clone(),
                repo: source.repo.clone(),
                room_id: assignment.room_id.clone(),
                commit_sha: source.commit_sha.clone(),
                header_sha256: header_sha256.clone(),
                layer_start: spec.layer_start,
                layer_end: end,
                is_head,
                is_tail,
                include_mtp,
                split_count: Some(split_count),
                ple_file: None,
                mtp_file: None,
            };
            save_sidecar(&path, &stage).await?;
            sidecar = Some(stage);
        }

        let mut sidecar = sidecar.unwrap();
        let record = if let (Some(file), Some(external)) = (extra, &external) {
            let file_stamp = if let Some(stamp) = cached_external {
                if gguf_partial::file_stamp(external, file.size)?.as_ref() != Some(&stamp) {
                    return Err(RecomposeError::Integrity(
                        "cached external file changed while preparing the stage".into(),
                    ));
                }
                stamp
            } else {
                let client = client.map_or_else(|| self.custom_download_client(), Ok)?;
                progress.next_phase(0);
                gguf_partial::transfer_external_file(
                    &client,
                    &file.url,
                    &file.sha256,
                    file.size,
                    external,
                    space,
                    &mut progress,
                )
                .await?
            };
            Some(FileSidecar {
                local_name: file.local_name.clone(),
                size: file.size,
                sha256: file.sha256.clone(),
                file_stamp,
            })
        } else {
            None
        };
        // A tail that does not draft this time keeps the record of its draft file.
        let (ple_file, mtp_file) = if is_head {
            (record, None)
        } else {
            (None, record.or_else(|| sidecar.mtp_file.clone()))
        };
        if sidecar.room_id != assignment.room_id
            || sidecar.ple_file != ple_file
            || sidecar.mtp_file != mtp_file
            || sidecar.split_count != Some(split_count)
        {
            sidecar.room_id.clone_from(&assignment.room_id);
            sidecar.ple_file = ple_file;
            sidecar.mtp_file = mtp_file;
            sidecar.split_count = Some(split_count);
            save_sidecar(&path, &sidecar).await?;
        }
        let (ple, draft) = if is_head {
            (external, None)
        } else {
            (None, external)
        };
        let offload_layers = if profile.offload_experts_cpu {
            let start = profile
                .offload_experts_layer_start
                .unwrap_or(assignment.layer_start);
            let end = sidecar.layer_end;
            (start < end).then_some(start..end)
        } else {
            None
        };
        prepared(path, &sidecar, ple, draft, offload_layers, profile.moe_cache_mib).await
    }

    pub(super) fn custom_download_client(&self) -> gguf_partial::Result<HttpDownloadClient> {
        self.cfg
            .http_client
            .clone()
            .map_or_else(HttpDownloadClient::new, Ok)
    }
}

/// Cooperatively wait while inference is active, updating the status snapshot.
pub(super) async fn wait_if_inference_active(
    stages: &Stages,
    model_id: &str,
    bytes: u64,
    total_bytes: u64,
    rx: &mut tokio::sync::watch::Receiver<bool>,
) {
    while *rx.borrow() {
        stages.set_background_download(Some(super::BackgroundDownloadView {
            model_id: model_id.to_string(),
            bytes,
            total_bytes,
            paused_for_inference: true,
        }));
        if rx.changed().await.is_err() {
            return;
        }
    }
    stages.set_background_download(Some(super::BackgroundDownloadView {
        model_id: model_id.to_string(),
        bytes,
        total_bytes,
        paused_for_inference: false,
    }));
}

/// Build Merkle trees for tensors stored in a local stage GGUF file and register
/// them with the peer-seeding handler.
pub(super) async fn register_file_for_seeding(
    bridge: &crate::bridge::Bridge,
    model_fp: String,
    file_path: PathBuf,
) -> gguf_partial::Result<usize> {
    use publicompute_proto::gguf_merkle::{leaf_hash, TensorMerkleTree, DEFAULT_CHUNK_SIZE};
    use std::io::{Read, Seek, SeekFrom};

    let entries = tokio::task::spawn_blocking(move || {
        let tensors = gguf_partial::local_gguf_tensors(&file_path)?;
        let mut file = crate::models::open_file(&file_path, false).map_err(io::Error::other)?;
        let mut out = Vec::with_capacity(tensors.len());
        let mut buf = vec![0u8; DEFAULT_CHUNK_SIZE];
        for (name, offset, nbytes) in tensors {
            file.seek(SeekFrom::Start(offset))?;
            let mut leaves = Vec::new();
            let mut remaining = nbytes;
            let mut chunk_index = 0u64;
            while remaining > 0 {
                let to_read = remaining.min(DEFAULT_CHUNK_SIZE as u64) as usize;
                file.read_exact(&mut buf[..to_read])?;
                leaves.push(leaf_hash(&name, chunk_index, &buf[..to_read]));
                remaining -= to_read as u64;
                chunk_index += 1;
            }
            let tree = TensorMerkleTree::from_leaves(leaves);
            out.push((
                name,
                crate::gguf_seed::SeedTensorEntry {
                    file_path: file_path.clone(),
                    file_offset: offset,
                    nbytes,
                    chunk_size: DEFAULT_CHUNK_SIZE,
                    tree,
                },
            ));
        }
        Ok::<_, RecomposeError>(out)
    })
    .await
    .map_err(io::Error::other)??;

    let count = entries.len();
    for (name, entry) in entries {
        bridge.seed.register_tensor(&model_fp, name, entry);
    }
    Ok(count)
}

/// Download missing layer range(s) in the background, yielding to active turns.
/// Registers tensors for seeding and sets `seedable` only after completion.
pub(super) async fn complete_custom_background(
    stages: Arc<Stages>,
    assignment: StageAssign,
    validated: ValidatedCustomSource,
    active_layer_start: u32,
    active_layer_end: u32,
    mut inference_rx: tokio::sync::watch::Receiver<bool>,
    cancel: Arc<AtomicBool>,
) {
    let model_id = assignment
        .model
        .as_ref()
        .map(|m| m.model_id.clone())
        .unwrap_or_default();
    let Some(cache) = stages.custom_cache().cloned() else {
        stages.set_background_download(None);
        return;
    };
    let source = &validated.source;
    let model_fp = validated.model_fp.clone();
    let dir = stages.cfg.models_dir.join("custom").join(&model_fp[..16]);

    wait_if_inference_active(&stages, &model_id, 0, 0, &mut inference_rx).await;
    if cancel.load(Ordering::Relaxed) {
        stages.set_background_download(None);
        return;
    }

    let http = match stages.custom_download_client() {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(%err, "background custom download: HTTP client unavailable");
            stages.set_background_download(None);
            return;
        }
    };
    let (_remote, model, extra) = match gguf_partial::inspect_custom_model(&http, &validated, &cancel).await {
        Ok(res) => res,
        Err(err) => {
            tracing::warn!(%err, "background custom download: inspect failed");
            stages.set_background_download(None);
            return;
        }
    };
    let n_layer = model.info.n_layer;
    let count = source.files.len() - usize::from(extra.is_some());
    let header_sha = validated
        .expected_header_sha256
        .clone()
        .unwrap_or_else(|| model.info.header_sha256.clone());

    let mut missing_ranges = Vec::new();
    if active_layer_start > 0 {
        missing_ranges.push((0u32, active_layer_start, true, false));
    }
    if active_layer_end < n_layer {
        missing_ranges.push((active_layer_end, n_layer, false, true));
    }

    let mut total_bytes = 0u64;
    let mut specs = Vec::new();
    for (start, end, is_head, is_tail) in missing_ranges {
        let spec = StageSliceSpec {
            layer_start: start,
            layer_end: Some(end),
            external_ple: extra.is_some(),
            include_mtp: false,
            drop_tensors: vec![],
            expected_header_sha256: validated.expected_header_sha256.clone(),
        };
        let bytes = gguf_partial::recomposed_size(&model, &spec).unwrap_or(0);
        total_bytes = total_bytes.saturating_add(bytes);
        specs.push((spec, start, end, is_head, is_tail, bytes));
    }

    let mut done_bytes = 0u64;
    for (spec, start, end, is_head, is_tail, range_bytes) in specs {
        if cancel.load(Ordering::Relaxed) {
            stages.set_background_download(None);
            return;
        }
        wait_if_inference_active(&stages, &model_id, done_bytes, total_bytes, &mut inference_rx).await;
        if cancel.load(Ordering::Relaxed) {
            stages.set_background_download(None);
            return;
        }
        let (path, _) = match gguf_partial::custom_stage_paths(
            &stages.cfg.models_dir,
            &model_fp[..16],
            start,
            end,
            is_head,
            is_tail,
            false,
        ) {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(%err, "background custom download: path error");
                stages.set_background_download(None);
                return;
            }
        };
        let mut dummy_cb = |_, _| {};
        let mut progress = DownloadProgress::new(&cancel, &mut dummy_cb, 0, 0);
        let already = custom_cache::lookup_stage(
            &dir,
            &model_fp,
            &source.commit_sha,
            validated.expected_header_sha256.as_deref(),
            start,
            i64::from(end),
            is_head,
            is_tail,
            false,
            &mut progress,
        )
        .await
        .ok()
        .flatten();
        if already.is_none() {
            if let Err(err) = gguf_partial::prepare_destination(&path) {
                tracing::warn!(%err, "background custom download: prepare destination failed");
                stages.set_background_download(None);
                return;
            }
            let (mut remote, model, _) = match gguf_partial::inspect_custom_model(&http, &validated, &cancel).await {
                Ok(res) => res,
                Err(err) => {
                    tracing::warn!(%err, "background custom download: re-inspect failed");
                    stages.set_background_download(None);
                    return;
                }
            };
            let options = RecomposeOptions::default();
            let space = stages.cfg.space_checker.as_ref();
            let stages_ref = stages.clone();
            let model_id_ref = model_id.clone();
            let base = done_bytes;
            let mut cb = |d: u64, _| {
                stages_ref.set_background_download(Some(super::BackgroundDownloadView {
                    model_id: model_id_ref.clone(),
                    bytes: base.saturating_add(d),
                    total_bytes,
                    paused_for_inference: false,
                }));
            };
            let mut progress = DownloadProgress::new(&cancel, &mut cb, 0, 0);
            let report = match gguf_partial::recompose_model_with_progress(
                &mut remote,
                &model,
                &spec,
                &path,
                space,
                &options,
                Some(SiblingSource {
                    sibling_dir: &dir,
                    expected_model_fp: &model_fp,
                    expected_commit_sha: &source.commit_sha,
                    expected_header_sha256: &header_sha,
                }),
                &mut progress,
            )
            .await
            {
                Ok(r) => r,
                Err(err) => {
                    tracing::warn!(%err, "background custom download: recompose failed");
                    stages.set_background_download(None);
                    return;
                }
            };
            if let Ok(Some(file_stamp)) = gguf_partial::file_stamp(&path, report.output_bytes) {
                let stage = StageSidecar {
                    report,
                    file_stamp,
                    model_fp: model_fp.clone(),
                    model_id: model_id.clone(),
                    repo: source.repo.clone(),
                    room_id: assignment.room_id.clone(),
                    commit_sha: source.commit_sha.clone(),
                    header_sha256: header_sha.clone(),
                    layer_start: start,
                    layer_end: end,
                    is_head,
                    is_tail,
                    include_mtp: false,
                    split_count: Some(count),
                    ple_file: None,
                    mtp_file: None,
                };
                let _ = save_sidecar(&path, &stage).await;
            }
        }
        done_bytes = done_bytes.saturating_add(range_bytes);
        stages.set_background_download(Some(super::BackgroundDownloadView {
            model_id: model_id.clone(),
            bytes: done_bytes,
            total_bytes,
            paused_for_inference: false,
        }));
    }

    if cancel.load(Ordering::Relaxed) {
        stages.set_background_download(None);
        return;
    }

    if let Some(bridge) = stages.bridge() {
        if let Ok(sidecars) = custom_cache::read_stage_sidecars(&dir) {
            for (path, sidecar) in sidecars {
                if sidecar.model_fp == model_fp {
                    if let Err(err) = register_file_for_seeding(&bridge, model_fp.clone(), path).await {
                        tracing::warn!(%err, "failed to register custom stage tensors for seeding");
                    }
                }
            }
        }
    }
    cache.set_seedable(&model_fp, true);
    stages.set_background_download(None);
}
