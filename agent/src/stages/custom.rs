use std::{
    io,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

use publicompute_proto::node::CustomStageFile;

use super::{Role, StageAssign, Stages};
use crate::{
    custom_cache::{self, FileSidecar, StageSidecar},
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
) -> gguf_partial::Result<Prepared> {
    // The draft block is loaded next to the stage weights, so both count.
    let files: Vec<_> = std::iter::once(path.clone()).chain(draft.clone()).collect();
    let fused = sidecar.include_mtp.then(|| path.clone());
    let weight_bytes = tokio::task::spawn_blocking(move || {
        // Custom weights come from the user's model: check the fused draft block before loading them.
        if let Some(weights) = fused {
            gguf_partial::verify_fused_mtp_tail_file(&weights)?;
        }
        files.iter().try_fold(0u64, |total, file| {
            Ok::<_, RecomposeError>(
                total.saturating_add(gguf_partial::local_stage_gpu_bytes(file)?),
            )
        })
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
    pub(super) async fn prepare_custom(
        &self,
        assignment: &StageAssign,
        role: Role,
        validated: &ValidatedCustomSource,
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
            &source.header_sha256,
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
        let (path, mut sidecar, split_count, end, output_bytes, extra) =
            if let Some(count) = cached_split_count {
                let (path, sidecar) = cached.unwrap();
                check_weights(&sidecar.report.architecture)?;
                let (_, extra) = gguf_partial::classify_custom_files(source, count)?;
                let bytes = sidecar.report.output_bytes;
                let end = sidecar.layer_end;
                (path, Some(sidecar), count, end, bytes, extra)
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
                let spec = StageSliceSpec {
                    layer_start: assignment.layer_start,
                    layer_end: Some(end),
                    external_ple: extra.is_some(),
                    include_mtp,
                    drop_tensors: vec![],
                    expected_header_sha256: Some(source.header_sha256.clone()),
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
                (path, sidecar, count, end, bytes, extra)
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
                    expected_header_sha256: &source.header_sha256,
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
                header_sha256: source.header_sha256.clone(),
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
        prepared(path, &sidecar, ple, draft).await
    }

    fn custom_download_client(&self) -> gguf_partial::Result<HttpDownloadClient> {
        self.cfg
            .http_client
            .clone()
            .map_or_else(HttpDownloadClient::new, Ok)
    }
}
