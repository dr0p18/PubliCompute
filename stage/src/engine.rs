//! Own the native engine and the contexts for a contiguous range of layers.
//! A head batch carries token IDs. A downstream batch carries one residual
//! vector per row. A non-tail stage returns residuals for all rows, and a
//! tail exposes logits for the requested rows.

use crate::kv_cache::{main_context_outputs_max, mtp_context_limits, CacheConfig, CacheType, EffectiveCacheConfig, FlashAttn};
use publicompute_llama_sys as sys;
use std::collections::{BTreeMap, HashSet};
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Mutex;

pub use crate::offload::{build_experts_cpu_override_pattern, validate_moe_cache, ExpertsCpuOffload, MoeCacheConfig};
pub use publicompute_proto::service::Message;

/// Packed slot: group (context) in the high bits, local sequence in the low 16 bits.
pub fn slot(gruppo: u32, locale: u32) -> u32 {
    (gruppo << 16) | locale
}

pub struct EngineOptions {
    pub model: String,
    pub shards: Vec<String>,
    pub layer_start: i32,
    /// -1 = through the last layer.
    pub layer_end: i32,
    /// GPU layers (0 = CPU, 999 = all).
    pub ngl: i32,
    pub threads: i32,
    /// Number of sequences (slots) in the context.
    pub slots: u32,
    /// Give each group its own context so alternating groups can reuse their compute graphs.
    pub groups: u32,
    pub ctx_per_slot: u32,
    /// Max batch size in tokens (block prefill).
    pub n_batch: u32,
    /// Record the experts picked by the router (`cb_eval` callback on the `ffn_moe_topk` tensor). Adds overhead.
    pub experts: bool,
    /// Keep up to this many recurrent-state snapshots per sequence for draft
    /// rewind. Budget one working state plus that many snapshots per slot.
    pub max_draft_tokens: u32,
    /// Load the tail's draft block and allocate a separate draft context for
    /// each group. The main context exposes hidden states for feeding it.
    pub mtp: bool,
    pub mtp_model: Option<String>,
    /// Cache types and FlashAttention mode requested for every main context and draft context.
    pub cache: CacheConfig,
    /// Offload routed MoE expert tensors (ffn_*_exps) to host RAM while keeping attention/router/KV in VRAM.
    pub offload_experts_cpu: ExpertsCpuOffload,
    /// Shared VRAM dynamic MoE expert cache budget and CPU-miss share across context groups.
    pub moe_cache: MoeCacheConfig,
    /// Allocate output rows for the entire batch (`n_batch`). Enable only for
    /// `replay`/`verifier_mode` that scores every prompt token; leave `false`
    /// for normal head/middle/tail serving and generation.
    pub all_logits: bool,
}

fn ggml_type(t: CacheType) -> sys::ggml_type {
    match t {
        CacheType::F16 => sys::ggml_type_GGML_TYPE_F16,
        CacheType::Q8_0 => sys::ggml_type_GGML_TYPE_Q8_0,
        CacheType::Q4_0 => sys::ggml_type_GGML_TYPE_Q4_0,
    }
}

fn flash_attn_type(f: FlashAttn) -> sys::llama_flash_attn_type {
    match f {
        FlashAttn::Auto => sys::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_AUTO,
        FlashAttn::On => sys::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_ENABLED,
        FlashAttn::Off => sys::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_DISABLED,
    }
}

fn cache_type(native: sys::ggml_type) -> Result<CacheType, &'static str> {
    match native {
        sys::ggml_type_GGML_TYPE_F16 => Ok(CacheType::F16),
        sys::ggml_type_GGML_TYPE_Q8_0 => Ok(CacheType::Q8_0),
        sys::ggml_type_GGML_TYPE_Q4_0 => Ok(CacheType::Q4_0),
        sys::ggml_type_GGML_TYPE_COUNT => Err("has inconsistent types across attention tensors"),
        _ => Err("has an unsupported type"),
    }
}

fn cache_type_name(native: sys::ggml_type) -> String {
    match cache_type(native) {
        Ok(cache) => cache.to_string(),
        Err(_) if native == sys::ggml_type_GGML_TYPE_COUNT => "mixed".into(),
        Err(_) => format!("unknown({native})"),
    }
}

unsafe fn check_context_cache(
    ctx: *const sys::llama_context,
    requested: CacheConfig,
    group: usize,
    context: &str,
    slots: u32,
) -> Result<(), String> {
    let label = format!("group {group} {context} context");
    let info = sys::llama_get_attention_cache_info(ctx);
    let requested_settings = requested.describe_requested();
    let types = if info.has_attention_cache {
        let cache_error = |field, error| {
            let flash_attn = if info.flash_attn { "on" } else { "off" };
            format!(
                "{label}: slots={slots} {requested_settings} attention_cache=present \
                 cache_type_k_effective={} cache_type_v_effective={} flash_attn_effective={flash_attn}: \
                 allocated {field} cache {error}",
                cache_type_name(info.type_k), cache_type_name(info.type_v)
            )
        };
        let k = cache_type(info.type_k).map_err(|error| cache_error("K", error))?;
        let v = cache_type(info.type_v).map_err(|error| cache_error("V", error))?;
        Some((k, v))
    } else {
        None
    };
    let effective = EffectiveCacheConfig { types, flash_attn: info.flash_attn };
    eprintln!("[engine] {label}: slots={slots} {requested_settings} {}", effective.describe());
    requested.validate_effective(effective).map_err(|e| format!("{label}: {e}"))
}

/// (rows, k, indices) for one sub-batch.
type Pezzo = (usize, usize, Vec<i32>);

/// Experts captured by the callback: per layer, chunks of `righe × k` indices, one per sub-batch.
#[derive(Default)]
struct Cattura {
    pezzi: Mutex<BTreeMap<i32, Vec<Pezzo>>>,
    nomi_moe: Mutex<HashSet<String>>,
}

/// Experts for a batch row: (row index, layer, experts by score).
pub type EspertiRiga = (usize, i32, Vec<i32>);

/// Request and read `ffn_moe_topk-<layer>` tensors. Each holds k selected
/// expert indices per token as signed 32-bit integers.
/// With `PUBLICOMPUTE_ELENCO_TENSORI` set, print the "moe" tensor names seen, once.
unsafe extern "C" fn cb_eval(t: *mut sys::ggml_tensor, ask: bool, ud: *mut c_void) -> bool {
    let cat = &*(ud as *const Cattura);
    let name = CStr::from_ptr((*t).name.as_ptr()).to_string_lossy();
    if ask && std::env::var_os("PUBLICOMPUTE_ELENCO_TENSORI").is_some() && name.contains("moe") {
        let base = name.rsplit_once('-').map_or(name.as_ref(), |x| x.0).to_string();
        if cat.nomi_moe.lock().unwrap().insert(base.clone()) {
            eprintln!("[experts] tensor {base} type {}", (*t).type_);
        }
    }
    let Some(layer) = name.strip_prefix("ffn_moe_topk-").and_then(|x| x.parse::<i32>().ok()) else {
        return !ask; // Tensor not needed: decline the request, or continue if computation already finished.
    };
    if ask {
        return true;
    }
    let (k, n) = ((*t).ne[0] as usize, (*t).ne[1] as usize);
    if (*t).type_ != sys::ggml_type_GGML_TYPE_I32 || k == 0 || n == 0 {
        return true;
    }
    let mut dati = vec![0i32; k * n];
    for r in 0..n {
        // The tensor is a view of the argsort, so rows may be noncontiguous.
        sys::ggml_backend_tensor_get(t, dati.as_mut_ptr().add(r * k) as *mut c_void, r * (*t).nb[1], k * 4);
    }
    cat.pezzi.lock().unwrap().entry(layer).or_default().push((n, k, dati));
    true
}

pub struct Engine {
    model: *mut sys::llama_model,
    ctxs: Vec<*mut sys::llama_context>,
    /// Context of the last batch (for `logits`).
    last: usize,
    vocab: *const sys::llama_vocab,
    /// Residual width in values per row, including all residual streams.
    /// Advertise this width as n_embd in messages between stages.
    pub n_embd: usize,
    /// Number of residual streams in one row. Per-stream int8 uses this count
    /// to place a separate scale before each segment.
    pub stream_count: usize,
    pub n_vocab: usize,
    pub n_layer: i32,
    pub layer_start: i32,
    pub layer_end: i32,
    pub head: bool,
    pub tail: bool,
    pub n_batch: usize,
    /// Slots (sequences) of each context, from `admission::slots_per_group`.
    pub per_ctx: Vec<u32>,
    /// One draft context per group when the tail loads the draft block.
    ctxs_mtp: Vec<*mut sys::llama_context>,
    sidecar: *mut sys::llama_model,
    /// MTP context of the last MTP batch (for `mtp_logits`).
    ultimo_mtp: usize,
    /// Width of the hidden state the MTP block takes with each token (`llama_model_n_embd_nextn`); 0 without MTP.
    pub mtp_state_width: usize,
    /// Retain the draft block's output state when another proposal may follow.
    /// A single proposal needs only the logits.
    mtp_stato_uscita: bool,
    cattura: Option<Box<Cattura>>,
    /// Batches with a mismatched captured row count, which were not logged.
    pub esperti_persi: usize,
    esperti_ult: Vec<EspertiRiga>,
}

/// A draft row pairs the token at pos with the main network's hidden state
/// from pos - 1. The sequence packs the group and the local slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpRow {
    pub token: i32,
    pub pos: i32,
    pub seq: i32,
    /// Ask for the logits of this row (the draft of the token after `token`).
    pub logits: bool,
}

/// One batch row.
#[derive(Clone, Copy)]
/// `seq` is a packed slot (see [`slot`]).
pub struct Row {
    pub token: i32,
    pub pos: i32,
    pub seq: i32,
    /// Request logits for this row at the tail only. Other stages always return state for all rows.
    pub logits: bool,
}

// Use the engine from one thread at a time. Each stage has one compute thread.
unsafe impl Send for Engine {}

fn init_backend() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        // Keep logs quiet except for errors.
        sys::llama_log_set(Some(log_silenzioso), std::ptr::null_mut());
        sys::llama_backend_init();
    });
}

static LOG_COMPLETO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set before loading the engine. A true value also sends native buffer
/// and memory diagnostics to stderr.
pub fn set_llama_logging(si: bool) {
    LOG_COMPLETO.store(si, std::sync::atomic::Ordering::Relaxed);
}

unsafe extern "C" fn log_silenzioso(livello: u32, text: *const c_char, _: *mut std::ffi::c_void) {
    if (livello >= 4 || LOG_COMPLETO.load(std::sync::atomic::Ordering::Relaxed)) && !text.is_null() {
        eprint!("{}", std::ffi::CStr::from_ptr(text).to_string_lossy());
    }
}

unsafe fn model_architecture(model: *const sys::llama_model) -> String {
    let mut buf = [0u8; 128];
    let n = sys::llama_model_meta_val_str(model, c"general.architecture".as_ptr(), buf.as_mut_ptr().cast(), buf.len());
    if n <= 0 || n as usize >= buf.len() {
        return String::new();
    }
    String::from_utf8_lossy(&buf[..n as usize]).into_owned()
}

unsafe fn check_mtp_sidecar(trunk: *const sys::llama_model, draft: *const sys::llama_model) -> Result<(), String> {
    let trunk_arch = model_architecture(trunk);
    let draft_arch = model_architecture(draft);
    if draft_arch != trunk_arch || draft_arch.is_empty() {
        return Err(format!("architecture {draft_arch:?} does not match trunk architecture {trunk_arch:?}"));
    }
    let trunk_width = sys::llama_model_n_embd(trunk);
    let draft_width = sys::llama_model_n_embd(draft);
    if draft_width != trunk_width {
        return Err(format!("n_embd {draft_width} does not match trunk n_embd {trunk_width}"));
    }
    if sys::llama_model_n_embd_nextn(draft) != sys::llama_model_n_embd_nextn(trunk) {
        return Err("MTP hidden state width does not match the trunk".into());
    }
    if sys::llama_model_n_layer_nextn(draft) <= 0 {
        return Err("GGUF has no MTP block".into());
    }
    if sys::llama_model_has_trunk_layers(draft) {
        return Err("GGUF also contains trunk layers; use an MTP-only GGUF with --mtp-model".into());
    }

    // Both contexts exchange token IDs, so the vocabulary must agree at each ID.
    let trunk_vocab = sys::llama_model_get_vocab(trunk);
    let draft_vocab = sys::llama_model_get_vocab(draft);
    let n_vocab = sys::llama_vocab_n_tokens(trunk_vocab);
    if sys::llama_vocab_n_tokens(draft_vocab) != n_vocab || sys::llama_vocab_type(draft_vocab) != sys::llama_vocab_type(trunk_vocab) {
        return Err("vocabulary type or size does not match the trunk".into());
    }
    for token in 0..n_vocab {
        let draft_text = CStr::from_ptr(sys::llama_vocab_get_text(draft_vocab, token));
        let trunk_text = CStr::from_ptr(sys::llama_vocab_get_text(trunk_vocab, token));
        if draft_text != trunk_text
            || sys::llama_vocab_get_attr(draft_vocab, token) != sys::llama_vocab_get_attr(trunk_vocab, token)
            || sys::llama_vocab_is_eog(draft_vocab, token) != sys::llama_vocab_is_eog(trunk_vocab, token)
        {
            return Err(format!("vocabulary token {token} does not match the trunk"));
        }
    }
    Ok(())
}

impl Engine {
    /// Load the requested layer range and allocate a context for each group.
    /// Return an error if loading fails, a requested draft block is unavailable,
    /// or a context cannot honor the requested attention cache settings.
    pub fn load(o: &EngineOptions) -> Result<Engine, String> {
        if o.mtp && o.mtp_model.is_some() {
            return Err("--mtp and --mtp-model are mutually exclusive".into());
        }
        validate_moe_cache(o.moe_cache, o.offload_experts_cpu)?;
        // Validate the requested FlashAttention mode before loading the model.
        let flash_attn_requested = o.cache.requested_flash_attn()?;
        init_backend();
        let path = CString::new(o.model.clone()).map_err(|e| e.to_string())?;
        // Keep the regex pattern and override table alive across model loading.
        let experts_pattern = if o.offload_experts_cpu != ExpertsCpuOffload::None {
            let trunk_n_layer = trunk_layers_gguf(&o.model)?;
            build_experts_cpu_override_pattern(o.offload_experts_cpu, trunk_n_layer)?
                .map(CString::new)
                .transpose()
                .map_err(|e| e.to_string())?
        } else {
            None
        };
        let experts_overrides = unsafe {
            experts_pattern.as_ref().map(|pattern| {
                vec![
                    sys::llama_model_tensor_buft_override {
                        pattern: pattern.as_ptr(),
                        buft: sys::ggml_backend_cpu_buffer_type(),
                    },
                    sys::llama_model_tensor_buft_override {
                        pattern: std::ptr::null(),
                        buft: std::ptr::null_mut(),
                    },
                ]
            })
        };
        unsafe {
            let mut mp = sys::llama_model_default_params();
            mp.n_gpu_layers = o.ngl;
            mp.layer_start = o.layer_start;
            mp.layer_end = o.layer_end;
            mp.load_mtp = o.mtp;
            if let Some(overrides) = &experts_overrides {
                mp.tensor_buft_overrides = overrides.as_ptr();
            }
            let model = if o.shards.is_empty() {
                sys::llama_model_load_from_file(path.as_ptr(), mp)
            } else {
                let shards = o.shards.iter().map(|p| CString::new(p.as_str()).map_err(|_| "shard path contains a NUL byte"))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut paths: Vec<_> = std::iter::once(&path).chain(&shards).map(|p| p.as_ptr()).collect();
                sys::llama_model_load_from_splits(paths.as_mut_ptr(), paths.len(), mp)
            };
            if model.is_null() {
                return Err(format!(
                    "cannot load {} (layer [{}, {})){}",
                    o.model,
                    o.layer_start,
                    o.layer_end,
                    if o.mtp { " with MTP (--mtp): the tail requires a GGUF containing the draft block" } else { "" }
                ));
            }
            let vocab = sys::llama_model_get_vocab(model);
            let n_layer = sys::llama_model_n_layer(model);
            let layer_end = if o.layer_end < 0 { n_layer } else { o.layer_end };
            let mut m = Engine {
                model,
                ctxs: Vec::new(),
                last: 0,
                vocab,
                n_embd: sys::llama_model_n_embd_stage(model) as usize,
                stream_count: (sys::llama_model_n_embd_stage(model) as usize / (sys::llama_model_n_embd(model) as usize).max(1)).max(1),
                n_vocab: sys::llama_vocab_n_tokens(vocab) as usize,
                n_layer,
                layer_start: o.layer_start,
                layer_end,
                head: o.layer_start == 0,
                tail: layer_end == n_layer,
                n_batch: o.n_batch as usize,
                per_ctx: Vec::new(),
                ctxs_mtp: Vec::new(),
                sidecar: std::ptr::null_mut(),
                ultimo_mtp: 0,
                mtp_state_width: 0,
                mtp_stato_uscita: false,
                cattura: if o.experts { Some(Box::default()) } else { None },
                esperti_persi: 0,
                esperti_ult: Vec::new(),
            };
            let draft_model = if let Some(path) = &o.mtp_model {
                if !m.tail {
                    return Err("--mtp-model requires the tail".into());
                }
                let c_path = CString::new(path.as_str()).map_err(|_| "MTP model path contains a NUL byte")?;
                let mut params = sys::llama_model_default_params();
                params.n_gpu_layers = o.ngl;
                params.load_mtp = true;
                params.tensor_buft_overrides = std::ptr::null();
                m.sidecar = sys::llama_model_load_from_file(c_path.as_ptr(), params);
                if m.sidecar.is_null() {
                    return Err(format!("cannot load MTP sidecar {path}"));
                }
                check_mtp_sidecar(model, m.sidecar).map_err(|e| format!("MTP sidecar {path}: {e}"))?;
                m.sidecar
            } else if o.mtp {
                if sys::llama_model_n_layer_nextn(model) <= 0 || !m.tail {
                    return Err(format!("{}: --mtp requires the tail of a model with MTP weights", o.model));
                }
                model
            } else {
                std::ptr::null_mut()
            };
            if !draft_model.is_null() {
                m.mtp_state_width = sys::llama_model_n_embd_nextn(model) as usize;
            }
            // Allocate context memory for exactly the configured slots, not groups x ceil(slots / groups).
            let per_gruppo = crate::admission::slots_per_group(o.slots, o.groups);
            let rewind_cap = crate::draft::effective_rewind_cap(o.max_draft_tokens);
            // The recurrent batch splitter needs room for the rollback suffix
            // and its anchor, plus one row. Keep the public batch limit in Engine.
            let min_native_batch = if rewind_cap == 0 { 0 } else { rewind_cap.saturating_add(2) };
            let native_batch = o.n_batch.max(min_native_batch);
            for (group, &per_ctx) in per_gruppo.iter().enumerate() {
                let mut cp = sys::llama_context_default_params();
                cp.n_ctx = (o.ctx_per_slot * per_ctx).max(min_native_batch);
                cp.n_batch = native_batch;
                cp.n_ubatch = native_batch;
                // Non-tail stages request embeddings on every row via b.logits[i] = 1.
                // On the tail, hybrid prompt lookup can draft up to `rewind_cap` tokens
                // per sequence even when `o.max_draft_tokens` is smaller.
                cp.n_outputs_max = main_context_outputs_max(per_ctx, rewind_cap, native_batch, o.all_logits || !m.tail);
                cp.n_seq_max = per_ctx;
                cp.n_threads = o.threads;
                cp.n_threads_batch = o.threads;
                cp.kv_unified = false;
                cp.n_rs_seq = rewind_cap;
                cp.type_k = ggml_type(o.cache.k);
                cp.type_v = ggml_type(o.cache.v);
                cp.flash_attn_type = flash_attn_type(flash_attn_requested);
                if o.moe_cache.size_mib > 0 {
                    cp.moe_cache_size = (o.moe_cache.size_mib as usize).saturating_mul(1024 * 1024);
                    cp.moe_cache_cpu_share = o.moe_cache.cpu_share;
                    cp.moe_cache_ssd_streaming = o.moe_cache.ssd_streaming;
                    cp.moe_cache_ram_size = (o.moe_cache.ram_size_mib as usize).saturating_mul(1024 * 1024);
                    if group > 0 {
                        // Share group 0's MoE cache pool (VRAM + RAM tier + direct I/O reader) across groups.
                        cp.ctx_other = m.ctxs[0];
                    }
                }
                if let Some(c) = &m.cattura {
                    cp.cb_eval = Some(cb_eval);
                    cp.cb_eval_user_data = &**c as *const Cattura as *mut c_void;
                }
                let ctx = sys::llama_init_from_model(model, cp);
                if ctx.is_null() {
                    return Err(format!("group {group} main context: llama_init_from_model failed ({})", o.cache.describe_requested()));
                }
                m.ctxs.push(ctx);
                check_context_cache(ctx, o.cache, group, "main", per_ctx)?;
                if !draft_model.is_null() {
                    // Prompt rows also feed the draft cache, so keep their hidden states even
                    // when they do not request logits.
                    sys::llama_set_embeddings_nextn(ctx, true, false);
                    let mut cm = sys::llama_context_default_params();
                    cm.n_ctx = o.ctx_per_slot * per_ctx;
                    // The last prefill batch may feed the first sampled token as one extra row.
                    let (batch, ubatch, outputs_max) = mtp_context_limits(o.n_batch, per_ctx);
                    cm.n_batch = batch;
                    cm.n_ubatch = ubatch;
                    cm.n_outputs_max = outputs_max;
                    cm.n_seq_max = per_ctx;
                    cm.n_threads = o.threads;
                    cm.n_threads_batch = o.threads;
                    cm.kv_unified = false;
                    cm.ctx_type = sys::llama_context_type_LLAMA_CONTEXT_TYPE_MTP;
                    cm.type_k = ggml_type(o.cache.k);
                    cm.type_v = ggml_type(o.cache.v);
                    cm.flash_attn_type = flash_attn_type(flash_attn_requested);
                    let c = sys::llama_init_from_model(draft_model, cm);
                    if c.is_null() {
                        return Err(format!("group {group} MTP context: llama_init_from_model failed ({})", o.cache.describe_requested()));
                    }
                    m.ctxs_mtp.push(c);
                    check_context_cache(c, o.cache, group, "MTP", per_ctx)?;
                    if o.max_draft_tokens > 1 {
                        // Expose hidden state for requested rows using the logits index.
                        sys::llama_set_embeddings_nextn(c, true, true);
                        m.mtp_stato_uscita = true;
                    }
                }
            }
            m.per_ctx = per_gruppo;
            Ok(m)
        }
    }

    /// Clear the slot in its context memory. The packed slot has a group in the high bits and a local sequence
    /// in the low 16 (see [`slot`]).
    pub fn svuota_posto(&self, slot: u32) {
        unsafe {
            let (g, local) = ((slot >> 16) as usize, (slot & 0xffff) as i32);
            if let Some(&c) = self.ctxs.get(g) {
                let mem = sys::llama_get_memory(c);
                sys::llama_memory_seq_rm(mem, local, -1, -1);
            }
        }
    }

    pub fn supports_parking(&self) -> bool {
        matches!(self.architettura().as_str(), "qwen35moe" | "qwen4exp")
    }

    pub fn save_checkpoint(&self, slot: u32) -> Result<zeroize::Zeroizing<Vec<u8>>, String> {
        let ctx = self.ctxs[(slot >> 16) as usize];
        let local = (slot & 0xffff) as i32;
        let flags = sys::LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        // A stage can have no recurrent layers. The serialized state still
        // has framing, so zero bytes indicate failure.
        unsafe {
            let size = sys::llama_state_seq_get_size_ext(ctx, local, flags);
            let mut data = zeroize::Zeroizing::new(vec![0; size]);
            if size == 0 || sys::llama_state_seq_get_data_ext(ctx, data.as_mut_ptr(), size, local, flags) != size {
                return Err("incomplete recurrent checkpoint".into());
            }
            Ok(data)
        }
    }

    pub fn restore_checkpoint(&self, slot: u32, position: u32, data: &[u8]) -> Result<(), String> {
        let ctx = self.ctxs[(slot >> 16) as usize];
        let local = (slot & 0xffff) as i32;
        let flags = sys::LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        // Restore first so the recurrent entry is at position - 1 when
        // seq_rm checks whether the attention suffix can be removed.
        let read = unsafe { sys::llama_state_seq_set_data_ext(ctx, data.as_ptr(), data.len(), local, flags) };
        if data.is_empty() || read != data.len() {
            return Err("incomplete recurrent restore".into());
        }
        self.riavvolgi(slot, position)
    }

    /// Discard the speculative suffix starting at pos. Recurrent rewind uses
    /// a saved snapshot once, so run a batch before trying another rewind.
    /// Return a conversation error if the engine cannot roll back.
    pub fn riavvolgi(&self, slot: u32, pos: u32) -> Result<(), String> {
        unsafe {
            let (g, local) = ((slot >> 16) as usize, (slot & 0xffff) as i32);
            let Some(&c) = self.ctxs.get(g) else { return Err(format!("slot {slot:#x} is outside the configured range")) };
            let mem = sys::llama_get_memory(c);
            if sys::llama_memory_seq_rm(mem, local, pos as i32, -1) {
                Ok(())
            } else {
                Err(format!("rewind rejected (slot {slot:#x}, from position {pos}): n_rs_seq is too small or the snapshot was already consumed"))
            }
        }
    }

    pub fn ha_mtp(&self) -> bool {
        !self.ctxs_mtp.is_empty()
    }

    /// Borrow the hidden state of a row until the next main batch. The draft
    /// block takes it together with the token immediately after that row.
    pub fn mtp_state(&self, i: usize) -> Result<&[f32], String> {
        if !self.ha_mtp() {
            return Err("MTP block is not loaded".into());
        }
        unsafe {
            let h = sys::llama_get_embeddings_nextn_ith(self.ctxs[self.last], i as i32);
            if h.is_null() {
                return Err(format!("missing MTP state for row {i}"));
            }
            Ok(std::slice::from_raw_parts(h, self.mtp_state_width))
        }
    }

    /// Feed consecutive rows to the cached draft context. Each state row is
    /// paired with the input token that follows it. The caller must rewind any
    /// overlapping cached positions before this call. Rows marked for logits
    /// expose the distribution for the following token.
    pub fn run_mtp(&mut self, rows: &[MtpRow], stati: &[f32]) -> Result<(), String> {
        let n = rows.len();
        if !self.ha_mtp() {
            return Err("MTP block is not loaded".into());
        }
        if n == 0 {
            return Err("empty MTP batch".into());
        }
        let g = (rows[0].seq >> 16) as usize;
        if g >= self.ctxs_mtp.len() || rows.iter().any(|r| (r.seq >> 16) as usize != g) {
            return Err("all MTP batch rows must share one group and context".into());
        }
        if n > self.n_batch + 1 {
            return Err(format!("MTP batch of {n} rows exceeds n_batch + 1 = {}", self.n_batch + 1));
        }
        // The engine aborts the process if a batch overflows its output buffer.
        let outputs = rows.iter().filter(|r| r.logits).count();
        if outputs > self.per_ctx[g] as usize {
            return Err(format!("MTP batch requests {outputs} logit rows; its context holds {}", self.per_ctx[g]));
        }
        if stati.len() != n * self.mtp_state_width {
            return Err("wrong state width in MTP batch".into());
        }
        let ctx = self.ctxs_mtp[g];
        self.ultimo_mtp = g;
        unsafe {
            let b = sys::llama_batch_ext_init(ctx);
            if b.is_null() {
                return Err("llama_batch_ext_init failed".into());
            }
            let mut esito = Ok(());
            for (i, r) in rows.iter().enumerate() {
                let idx = sys::llama_batch_ext_add_token(b, r.seq & 0xffff, r.token);
                if idx != i as i32 {
                    esito = Err(format!("llama_batch_ext_add_token returned {idx} for row {i}"));
                    break;
                }
                let pos = r.pos;
                let state = sys::llama_embd { data: stati.as_ptr().add(i * self.mtp_state_width), n_rows: 1, n_embd: self.mtp_state_width };
                if !sys::llama_batch_ext_set_pos(b, idx, &pos)
                    || !sys::llama_batch_ext_set_embd_state(b, idx, state)
                    || !sys::llama_batch_ext_set_output_logits(b, idx, r.logits)
                {
                    esito = Err(format!("engine rejected MTP batch row {i}"));
                    break;
                }
            }
            if esito.is_ok() {
                let t_dec = std::time::Instant::now();
                let rc = sys::llama_process(ctx, sys::llama_process_type_LLAMA_PROCESS_TYPE_DECODE, b);
                crate::timings::aggiungi_mtp(t_dec.elapsed());
                if rc != 0 {
                    esito = Err(format!("llama_process (MTP) ha restituito {rc}"));
                }
            }
            sys::llama_batch_ext_free(b);
            esito
        }
    }

    /// Logits of row `i` of the last MTP batch (only rows with `logits`). Valid until the next MTP batch.
    pub fn mtp_logits(&self, i: usize) -> Result<&[f32], String> {
        if !self.ha_mtp() {
            return Err("MTP block is not loaded".into());
        }
        unsafe {
            let l = sys::llama_get_logits_ith(self.ctxs_mtp[self.ultimo_mtp], i as i32);
            if l.is_null() {
                return Err(format!("missing MTP logits for row {i}"));
            }
            Ok(std::slice::from_raw_parts(l, self.n_vocab))
        }
    }

    /// Borrow draft output state until the next draft batch. Pair it with its
    /// proposed token to extend the draft by another step.
    pub fn mtp_stato_uscita(&self, i: usize) -> Result<&[f32], String> {
        if !self.mtp_stato_uscita {
            return Err("MTP output state requires --draft-max-tokens > 1 on the tail".into());
        }
        unsafe {
            let h = sys::llama_get_embeddings_nextn_ith(self.ctxs_mtp[self.ultimo_mtp], i as i32);
            if h.is_null() {
                return Err(format!("missing MTP output state for row {i}"));
            }
            Ok(std::slice::from_raw_parts(h, self.mtp_state_width))
        }
    }

    /// Drop draft context positions from pos onward for the slot. With no
    /// draft context this is a no-op.
    pub fn mtp_riavvolgi(&self, slot: u32, pos: u32) -> Result<(), String> {
        unsafe {
            let (g, local) = ((slot >> 16) as usize, (slot & 0xffff) as i32);
            let Some(&c) = self.ctxs_mtp.get(g) else { return Ok(()) };
            if sys::llama_memory_seq_rm(sys::llama_get_memory(c), local, pos as i32, -1) {
                Ok(())
            } else {
                Err(format!("MTP cache rewind rejected (slot {slot:#x}, from position {pos})"))
            }
        }
    }

    /// Empties the place in the MTP cache (nothing to do without MTP).
    pub fn mtp_svuota_posto(&self, slot: u32) {
        unsafe {
            let (g, local) = ((slot >> 16) as usize, (slot & 0xffff) as i32);
            if let Some(&c) = self.ctxs_mtp.get(g) {
                sys::llama_memory_seq_rm(sys::llama_get_memory(c), local, -1, -1);
            }
        }
    }

    pub fn groups(&self) -> usize {
        self.ctxs.len()
    }

    /// Is this slot valid for the current configuration?
    pub fn posto_valido(&self, slot: u32) -> bool {
        self.per_ctx.get((slot >> 16) as usize).is_some_and(|&k| (slot & 0xffff) < k)
    }

    /// Run one batch. `state` is the input (rows × state width) for stages downstream of the head.
    /// Return output state for every row before the tail, or `None` at the tail, where requested row
    /// logits can be read with [`Motore::logits`].
    pub fn run(&mut self, rows: &[Row], state: Option<&[f32]>) -> Result<Option<Vec<f32>>, String> {
        let n = rows.len();
        if n == 0 {
            return Err("empty batch".into());
        }
        let g = (rows[0].seq >> 16) as usize;
        if g >= self.ctxs.len() || rows.iter().any(|r| (r.seq >> 16) as usize != g) {
            return Err("all batch rows must share one group and context".into());
        }
        let ctx = self.ctxs[g];
        self.last = g;
        if n > self.n_batch {
            return Err(format!("batch of {n} rows exceeds n_batch = {}", self.n_batch));
        }
        if !self.head && state.map_or(true, |s| s.len() != n * self.n_embd) {
            return Err("missing input state or wrong state width".into());
        }
        unsafe {
            let mut b = sys::llama_batch_init(n as i32, if self.head { 0 } else { self.n_embd as i32 }, 1);
            b.n_tokens = n as i32;
            for (i, r) in rows.iter().enumerate() {
                if self.head {
                    *b.token.add(i) = r.token;
                } else {
                    let s = state.unwrap();
                    std::ptr::copy_nonoverlapping(s.as_ptr().add(i * self.n_embd), b.embd.add(i * self.n_embd), self.n_embd);
                }
                *b.pos.add(i) = r.pos;
                *b.n_seq_id.add(i) = 1;
                *(*b.seq_id.add(i)) = r.seq & 0xffff;
                *b.logits.add(i) = if self.tail { r.logits as i8 } else { 1 };
            }
            if let Some(c) = &self.cattura {
                c.pezzi.lock().unwrap().clear();
            }
            let t_dec = std::time::Instant::now();
            let rc = sys::llama_decode(ctx, b);
            crate::timings::aggiungi(crate::timings::Fase::Decode, t_dec.elapsed());
            sys::llama_batch_free(b);
            if rc != 0 {
                return Err(format!("llama_decode returned {rc} (stage [{}, {}))", self.layer_start, self.layer_end));
            }
            if self.cattura.is_some() {
                self.raccogli_esperti(rows);
            }
            if self.tail {
                return Ok(None);
            }
            let mut out = vec![0f32; n * self.n_embd];
            let _t = crate::timings::Cronometro::new(crate::timings::Fase::Sincro);
            for i in 0..n {
                let e = sys::llama_get_embeddings_ith(ctx, i as i32);
                if e.is_null() {
                    return Err(format!("missing state for row {i}"));
                }
                std::ptr::copy_nonoverlapping(e, out.as_mut_ptr().add(i * self.n_embd), self.n_embd);
            }
            Ok(Some(out))
        }
    }

    /// Put experts captured in the last batch back in row order. Applies to generation batches (one
    /// row per distinct sequence). Prefill batches record nothing. See `esperti::ordine_sotto_lotti`.
    fn raccogli_esperti(&mut self, rows: &[Row]) {
        self.esperti_ult.clear();
        let seq: Vec<i32> = rows.iter().map(|r| r.seq & 0xffff).collect();
        let mut unici = seq.clone();
        unici.sort_unstable();
        unici.dedup();
        let Some(c) = &self.cattura else { return };
        let pezzi = std::mem::take(&mut *c.pezzi.lock().unwrap());
        if unici.len() != seq.len() {
            return;
        }
        let ordine = crate::experts::ordine_sotto_lotti(&seq);
        let mut persi = false;
        for (layer, v) in pezzi {
            let mut per_riga: Vec<Vec<i32>> = Vec::with_capacity(seq.len());
            for (n, k, dati) in v {
                for r in 0..n {
                    per_riga.push(dati[r * k..(r + 1) * k].to_vec());
                }
            }
            if per_riga.len() != seq.len() {
                persi = true;
                continue;
            }
            for (pos, e) in per_riga.into_iter().enumerate() {
                self.esperti_ult.push((ordine[pos], layer, e));
            }
        }
        if persi {
            self.esperti_persi += 1;
        }
    }

    /// Experts from the last batch (empty if not recorded). Reading drains them.
    pub fn prendi_esperti(&mut self) -> Vec<EspertiRiga> {
        std::mem::take(&mut self.esperti_ult)
    }

    /// Logits for row `i` in the last batch (tail only, rows with `logits` only). Valid until the next batch.
    pub fn logits(&self, i: usize) -> Result<&[f32], String> {
        unsafe {
            let t_sync = std::time::Instant::now();
            let l = sys::llama_get_logits_ith(self.ctxs[self.last], i as i32);
            crate::timings::aggiungi(crate::timings::Fase::Sincro, t_sync.elapsed());
            if l.is_null() {
                return Err(format!("missing logits for row {i}"));
            }
            Ok(std::slice::from_raw_parts(l, self.n_vocab))
        }
    }

    /// `general.architecture` of the loaded model ("" if unreadable).
    pub fn architettura(&self) -> String {
        unsafe { model_architecture(self.model) }
    }

    pub fn e_eog(&self, token: i32) -> bool {
        unsafe { sys::llama_vocab_is_eog(self.vocab, token) }
    }

    /// Collect all token IDs marked as end-of-generation by the loaded vocabulary.
    pub fn eog_ids(&self) -> Vec<usize> {
        (0..self.n_vocab).filter(|&id| self.e_eog(id as i32)).collect()
    }

    /// Apply the model's chat template to a user message (CLI tests) and tokenize.
    pub fn prepara_prompt(&self, utente: &str) -> Result<(Vec<i32>, String, bool), String> {
        self.prepara_conversazione(&[&Message { role: "user".into(), text: utente.to_string() }])
    }

    /// Template and tokenize the supplied conversation. Return the token IDs,
    /// rendered prompt, and whether the native template API produced it.
    /// Some templates use a local formatter when the native API cannot render them.
    pub fn prepara_conversazione(&self, msgs: &[&Message]) -> Result<(Vec<i32>, String, bool), String> {
        self.render_chat(msgs, true)
    }

    pub fn user_checkpoint(&self, msgs: &[&Message], prompt: &[i32]) -> Option<u32> {
        if msgs.last()?.role != "user" {
            return None;
        }
        let (question, _, native) = self.render_chat(msgs, false).ok()?;
        ((native || self.chat_is_qwen4()) && !question.is_empty() && question.len() < prompt.len() && prompt.starts_with(&question))
            .then_some(question.len() as u32)
    }

    fn chat_template(&self) -> Option<&CStr> {
        let template = unsafe { sys::llama_model_chat_template(self.model, std::ptr::null()) };
        (!template.is_null()).then(|| unsafe { CStr::from_ptr(template) })
    }

    fn uses_deepseek_chat_fallback(&self, template: &str) -> bool {
        template.is_empty() && self.architettura() == "deepseek4"
    }

    pub fn chat_uses_think_tags(&self) -> bool {
        let template = self.chat_template().map(CStr::to_string_lossy).unwrap_or_default();
        let effective = if self.uses_deepseek_chat_fallback(&template) {
            crate::service::DEEPSEEK_ASSISTANT_PREFIX
        } else {
            &template
        };
        crate::service::template_uses_think_tags(effective)
    }

    pub fn chat_is_qwen4(&self) -> bool {
        self.chat_template().is_some_and(|template| crate::service::is_qwen4_template(&template.to_string_lossy()))
    }

    fn render_chat(&self, msgs: &[&Message], add_assistant: bool) -> Result<(Vec<i32>, String, bool), String> {
        if msgs.is_empty() {
            return Err("empty conversation".into());
        }
        let ruoli: Vec<CString> = msgs.iter().map(|m| CString::new(m.role.as_str()).map_err(|_| "role contains a NUL byte")).collect::<Result<_, _>>()?;
        let contenuti: Vec<CString> = msgs.iter().map(|m| CString::new(m.text.as_str()).map_err(|_| "prompt contains a NUL byte")).collect::<Result<_, _>>()?;
        let c_msgs: Vec<sys::llama_chat_message> = ruoli.iter().zip(&contenuti).map(|(r, c)| sys::llama_chat_message { role: r.as_ptr(), content: c.as_ptr() }).collect();
        let lunghezza: usize = msgs.iter().map(|m| m.text.len() + m.role.len()).sum();
        let (text, usato) = unsafe {
            let template = self.chat_template();
            let tmpl = template.map_or(std::ptr::null(), CStr::as_ptr);
            let tmpl_testo = template.map(CStr::to_string_lossy).unwrap_or_default();
            if crate::service::is_qwen4_template(&tmpl_testo) {
                (crate::service::qwen4_conversation(msgs.iter().copied(), add_assistant)?, false)
            } else if self.uses_deepseek_chat_fallback(&tmpl_testo) {
                // The local formatter supplies the chat markers for this architecture when
                // the weight file does not provide a template.
                (crate::service::deepseek4_conversation(msgs.iter().copied())?, false)
            } else if tmpl_testo.contains("<|turn>") {
                // The native formatter cannot render this template. The local formatter
                // trims message content and opens an empty reasoning channel.
                (crate::service::gemma4_conversation(msgs.iter().copied())?, false)
            } else {
                let mut buf = vec![0u8; lunghezza * 2 + 1024];
                let mut n = if tmpl.is_null() {
                    -1
                } else {
                    sys::llama_chat_apply_template(tmpl, c_msgs.as_ptr(), c_msgs.len(), add_assistant, buf.as_mut_ptr() as *mut c_char, buf.len() as i32)
                };
                if n > buf.len() as i32 {
                    buf.resize(n as usize + 16, 0);
                    n = sys::llama_chat_apply_template(tmpl, c_msgs.as_ptr(), c_msgs.len(), add_assistant, buf.as_mut_ptr() as *mut c_char, buf.len() as i32);
                }
                let ultimo_utente = msgs.last().map_or("", |m| m.text.as_str());
                if n >= 0 {
                    (String::from_utf8_lossy(&buf[..n as usize]).into_owned(), true)
                } else if tmpl_testo.contains("<start_of_turn>") {
                    eprintln!("[engine] chat template failed (rc={n}); using the Gemma 3 template");
                    let mut t = String::from("<bos>");
                    for m in msgs {
                        let r = if m.role == "assistant" { "model" } else { "user" };
                        t.push_str(&format!("<start_of_turn>{r}\n{}<end_of_turn>\n", m.text));
                    }
                    t.push_str("<start_of_turn>model\n");
                    (t, false)
                } else {
                    // With no usable history template, tokenize the last message as plain text.
                    eprintln!("[engine] chat template unavailable (rc={n}); using the raw prompt");
                    (ultimo_utente.to_string(), false)
                }
            }
        };
        // Suppress automatic BOS insertion when the rendered prompt already contains it.
        let aggiungi_speciali = unsafe { sys::llama_vocab_get_add_bos(self.vocab) } && !text.starts_with("<bos>");
        let t = self.tokenizza(&text, aggiungi_speciali)?;
        Ok((t, text, usato))
    }

    pub fn tokenizza(&self, text: &str, aggiungi_speciali: bool) -> Result<Vec<i32>, String> {
        let mut t = vec![0i32; text.len() + 16];
        unsafe {
            let mut n = sys::llama_tokenize(
                self.vocab,
                text.as_ptr() as *const c_char,
                text.len() as i32,
                t.as_mut_ptr(),
                t.len() as i32,
                aggiungi_speciali,
                true,
            );
            if n < 0 {
                t.resize((-n) as usize, 0);
                n = sys::llama_tokenize(
                    self.vocab,
                    text.as_ptr() as *const c_char,
                    text.len() as i32,
                    t.as_mut_ptr(),
                    t.len() as i32,
                    aggiungi_speciali,
                    true,
                );
            }
            if n < 0 {
                return Err("tokenization failed".into());
            }
            t.truncate(n as usize);
        }
        Ok(t)
    }

    /// Token bytes. Keep reasoning delimiters even when marked as control tokens.
    pub fn pezzo(&self, token: i32) -> Vec<u8> {
        let mut buf = vec![0u8; 64];
        unsafe {
            if sys::llama_vocab_is_control(self.vocab, token) {
                let text = CStr::from_ptr(sys::llama_vocab_get_text(self.vocab, token)).to_bytes();
                if matches!(text, b"[THINK]" | b"[/THINK]")
                    || (self.chat_is_qwen4() && matches!(text, b"<think>" | b"</think>"))
                {
                    return text.to_vec();
                }
            }
            let mut n = sys::llama_token_to_piece(self.vocab, token, buf.as_mut_ptr() as *mut c_char, buf.len() as i32, 0, false);
            if n < 0 {
                buf.resize((-n) as usize, 0);
                n = sys::llama_token_to_piece(self.vocab, token, buf.as_mut_ptr() as *mut c_char, buf.len() as i32, 0, false);
            }
            buf.truncate(n.max(0) as usize);
        }
        buf
    }
}

/// Read the trunk layer count from GGUF metadata without loading weights.
/// Subtracts `<arch>.nextn_predict_layers` (default 0) from `<arch>.block_count`.
fn trunk_layers_gguf(path: &str) -> Result<Option<u32>, String> {
    let p = CString::new(path).map_err(|e| e.to_string())?;
    unsafe {
        let ip = sys::gguf_init_params { no_alloc: true, ctx: std::ptr::null_mut() };
        let g = sys::gguf_init_from_file(p.as_ptr(), ip);
        if g.is_null() {
            return Err(format!("{path}: unreadable GGUF"));
        }
        let r = (|| {
            let k = sys::gguf_find_key(g, c"general.architecture".as_ptr());
            if k < 0 {
                return Ok(None);
            }
            let arch = CStr::from_ptr(sys::gguf_get_val_str(g, k)).to_string_lossy().into_owned();
            let block_key = CString::new(format!("{arch}.block_count")).map_err(|e| e.to_string())?;
            let block_idx = sys::gguf_find_key(g, block_key.as_ptr());
            if block_idx < 0 {
                return Ok(None);
            }
            let block_count = sys::gguf_get_val_u32(g, block_idx);
            if block_count == 0 {
                return Ok(None);
            }
            let nextn_key = CString::new(format!("{arch}.nextn_predict_layers")).map_err(|e| e.to_string())?;
            let nextn_idx = sys::gguf_find_key(g, nextn_key.as_ptr());
            let nextn = if nextn_idx >= 0 { sys::gguf_get_val_u32(g, nextn_idx) } else { 0 };
            Ok(Some(block_count.saturating_sub(nextn)))
        })();
        sys::gguf_free(g);
        r
    }
}

/// (n_layer, n_embd) from GGUF metadata, without loading weights.
pub fn info_gguf(path: &str) -> Result<(u32, u32), String> {
    let p = CString::new(path).map_err(|e| e.to_string())?;
    unsafe {
        let ip = sys::gguf_init_params { no_alloc: true, ctx: std::ptr::null_mut() };
        let g = sys::gguf_init_from_file(p.as_ptr(), ip);
        if g.is_null() {
            return Err(format!("{path}: GGUF illeggibile"));
        }
        let r = (|| {
            let k = sys::gguf_find_key(g, c"general.architecture".as_ptr());
            if k < 0 {
                return Err("missing general.architecture".to_string());
            }
            let arch = std::ffi::CStr::from_ptr(sys::gguf_get_val_str(g, k)).to_string_lossy().into_owned();
            let u32_di = |name: &str| -> Result<u32, String> {
                let c = CString::new(format!("{arch}.{name}")).unwrap();
                let k = sys::gguf_find_key(g, c.as_ptr());
                if k < 0 {
                    return Err(format!("missing {arch}.{name}"));
                }
                Ok(sys::gguf_get_val_u32(g, k))
            };
            Ok((u32_di("block_count")?, u32_di("embedding_length")?))
        })();
        sys::gguf_free(g);
        r
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            // Free in reverse order so group 0 (which owns the shared MoE cache pool) outlives groups borrowing it.
            for &c in self.ctxs_mtp.iter().chain(self.ctxs.iter().rev()) {
                sys::llama_free(c);
            }
            if !self.sidecar.is_null() {
                sys::llama_model_free(self.sidecar);
            }
            if !self.model.is_null() {
                sys::llama_model_free(self.model);
            }
        }
    }
}
