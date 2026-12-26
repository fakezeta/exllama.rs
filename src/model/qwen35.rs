//! Qwen3.5 text decoder: config, weights, KV cache, and forward pass.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use super::{Decoder, GpuWeightMode, LoadedModel, Model, Snapshot};
#[cfg(feature = "gpu")]
use super::{DeviceSample, SampleSpec};
use crate::chat::ChatFormat;
use crate::exl3::{
    f32_to_half, half_f32, matmul_f16, matmul_f16_batch, Checkpoint, QuantLinear, WeightSelection,
};
#[cfg(feature = "gpu")]
use crate::gpu::{GpuRunner, GpuSnapshot, GpuWeights};
use crate::json::Json;
use crate::tensor::{dot, matmul_t, F16Matrix, Matrix};
use crate::vision::{self, PromptToken};

#[cfg(all(test, feature = "gpu-cuda", target_os = "windows"))]
#[path = "cupti_test.rs"]
mod cupti_test;

pub struct Qwen35Config {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub layer_types: Vec<String>,
    pub full_attention_interval: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    /// YaRN frequency-extension factor and attention magnitude.
    pub rope_scaling: (f32, f32),
    /// From config.json / text_config (`eos_token_id`), when present.
    pub eos_token_ids: Vec<u32>,
    /// Explicit `enable_thinking` from config, when present.
    pub enable_thinking: Option<bool>,
}

impl Qwen35Config {
    /// Qwen3.5 0.8B / 2B default to thinking off; 4B / 9B default to on.
    /// Hidden size is a reliable proxy: 2048 for 2B, 4096 for 9B.
    pub fn default_enable_thinking(&self) -> bool {
        self.enable_thinking.unwrap_or(self.hidden_size >= 2560)
    }

    fn is_full_layer(&self, layer: usize) -> bool {
        self.layer_types.get(layer).map_or_else(
            || (layer + 1).is_multiple_of(self.full_attention_interval),
            |kind| kind == "full_attention",
        )
    }
}

/// Validate shape assumptions shared by **both** forward paths. The GPU
/// builder used to be the only place that checked head divisibility; the CPU
/// path then divided by zero (or silently grouped the wrong KV heads) on the
/// same malformed config. RoPE indexes `2 * rope_half` elements per head, so
/// `partial_rotary_factor > 1` has to be rejected here too, not discovered as
/// an out-of-bounds panic several tokens into generation.
fn validate_model_config(c: &Qwen35Config) -> Result<(), String> {
    if c.num_layers == 0 || c.hidden_size == 0 || c.vocab_size == 0 {
        return Err("num_layers, hidden_size and vocab_size must be > 0".into());
    }
    if c.num_attention_heads == 0
        || c.num_key_value_heads == 0
        || !c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
    {
        return Err(format!(
            "num_attention_heads ({}) must be a positive multiple of num_key_value_heads ({})",
            c.num_attention_heads, c.num_key_value_heads
        ));
    }
    if c.head_dim == 0 || c.full_attention_interval == 0 {
        return Err("head_dim and full_attention_interval must be > 0".into());
    }
    if c.linear_conv_kernel_dim < 2 {
        return Err(format!(
            "invalid linear_conv_kernel_dim={} (must be >= 2)",
            c.linear_conv_kernel_dim
        ));
    }
    if c.linear_key_head_dim == 0
        || c.linear_value_head_dim == 0
        || c.linear_num_key_heads == 0
        || c.linear_num_value_heads == 0
        || !c
            .linear_num_value_heads
            .is_multiple_of(c.linear_num_key_heads)
    {
        return Err(format!(
            "linear_num_value_heads ({}) must be a positive multiple of linear_num_key_heads ({})",
            c.linear_num_value_heads, c.linear_num_key_heads
        ));
    }
    if !c.partial_rotary_factor.is_finite() || !(0.0..=1.0).contains(&c.partial_rotary_factor) {
        return Err(format!(
            "partial_rotary_factor ({}) must be in [0, 1]",
            c.partial_rotary_factor
        ));
    }
    // `partial_rotary_factor <= 1` above already guarantees that
    // `2 * rope_half <= head_dim`, so apply_rope cannot index past a head.
    if !c.rms_norm_eps.is_finite() || c.rms_norm_eps < 0.0 {
        return Err(format!("rms_norm_eps ({}) must be >= 0", c.rms_norm_eps));
    }
    if !c.rope_theta.is_finite() || c.rope_theta <= 0.0 {
        return Err(format!("rope_theta ({}) must be > 0", c.rope_theta));
    }
    Ok(())
}

/// State for one full-attention layer: fp16 KV cache. Storing the code bits
/// directly halves context RAM; each step decodes the used prefix into f32
/// through a lookup table before computing attention.
#[derive(Clone)]
struct FullAttnState {
    k: Vec<u16>, // (max_ctx, num_kv_heads, head_dim), fp16 bits
    v: Vec<u16>,
}

impl LinearAttnState {
    /// True when the persistent conv/state buffers are half-precision.
    fn fp16(&self) -> bool {
        self.conv.is_empty()
    }
}

/// State for one linear-attention layer: convolution buffer + recurrent state.
/// In FP16 mode the persistent buffers are half-precision; the scan still
/// runs in FP32 one head at a time and rounds once on write-back.
#[derive(Clone)]
struct LinearAttnState {
    /// Circular buffer of the last `kernel` qkv vectors (oldest at index 0).
    conv: Vec<f32>, // (kernel, conv_dim)
    conv16: Vec<u16>,
    conv_pos: usize,
    /// Recurrent state S, one (value_dim x key_dim) matrix per value head.
    state: Vec<f32>, // (num_value_heads, value_dim, key_dim)
    state16: Vec<u16>,
    /// Per-token scratch for the head recurrence; allocated once per instance.
    scratch: DeltaNetScratch,
}

enum LinearSnapshot {
    F32(Vec<f32>, Vec<f32>),
    F16(Vec<u16>, Vec<u16>),
}

/// Snapshot of the per-sequence state after prefill. Only the *used* prefix
/// of each KV cache is copied, so generating `n` choices from one prefill
/// costs O(1) snapshot memory instead of O(n) full context-sized caches.
struct ModelState {
    position: usize,
    full: Vec<(Vec<u16>, Vec<u16>)>,
    linear: Vec<(usize, LinearSnapshot)>,
    /// Post-final-norm hidden state of the last token, for the MTP draft head.
    mtp_hidden: Vec<f32>,
    /// Image prompt rows (multimodal requests), if any.
    visual_prompt: Option<Arc<vision::Prompt>>,
    #[cfg(feature = "gpu")]
    gpu: Option<GpuSnapshot>,
}

/// Shape of one GQA attention call, grouped to keep the helper signature small.
#[derive(Clone, Copy)]
struct AttnShape {
    nh: usize,
    nkv: usize,
    hd: usize,
    tlen: usize,
}

/// Scratch buffers reused across heads and tokens by the DeltaNet step, so
/// the recurrent path stays allocation-free per head.
#[derive(Clone)]
struct DeltaNetScratch {
    kd: usize,
    vd: usize,
    qh: Vec<f32>,
    kh: Vec<f32>,
    mem: Vec<f32>,
    delta: Vec<f32>,
    o: Vec<f32>,
}

/// Immutable model data shared by every inference instance. Weights, config
/// and precomputed tables are loaded once; only the runtime state below is
/// per-request, so extra instances cost KV/recurrent state, not another copy
/// of a multi-GB model.
struct ModelCore {
    config: Qwen35Config,
    prefix: String,
    weights: HashMap<String, Matrix>,
    /// fp16 embedding tables; one row decoded per token (also used by lm_head
    /// for tied checkpoints).
    embeddings_f16: HashMap<String, F16Matrix>,
    linears: HashMap<String, QuantLinear>,
    vectors: HashMap<String, Vec<f32>>,
    threads: usize,
    context_size: usize,
    cpu_batch_prefill: bool,
    cpu_f32_projections: bool,
    /// Precomputed RoPE phases: `rope_cos[position * rope_half + d]`.
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    rope_half: usize,
    /// Zeroed templates used to allocate fresh instance state.
    full_template: Vec<FullAttnState>,
    linear_template: Vec<LinearAttnState>,
    /// Number of MTP draft layers (0 = drafting disabled).
    mtp_layers: usize,
    /// Maximum proposals per draft round.
    draft_tokens: usize,
    /// M-RoPE section split (temporal, height, width), clamped to rope_half.
    mrope_section: [usize; 3],
    /// Vision tower, when the checkpoint and CLI enabled it.
    vision: Option<vision::Vision>,
}

/// Precomputed RoPE tables and zeroed per-instance state templates. Shared by
/// `Qwen35::load` and the test-only constructor used for CPU↔GPU parity checks.
fn build_tables_and_states(
    config: &Qwen35Config,
    inv_freq: &[f32],
    context_size: usize,
    host_state: bool,
    recurrent_fp16: bool,
) -> (
    Vec<f32>,
    Vec<f32>,
    usize,
    Vec<FullAttnState>,
    Vec<LinearAttnState>,
) {
    // RoPE phases depend only on (position, rotary dimension), so compute
    // them once instead of doing powf/sin_cos per head per token.
    let rotary = (config.head_dim as f32 * config.partial_rotary_factor) as usize;
    let rope_half = rotary / 2;
    let (rope_cos, rope_sin) =
        crate::rope::tables(context_size, rope_half, inv_freq, config.rope_scaling.1);

    let mut full_states = Vec::new();
    let mut linear_states = Vec::new();
    if !host_state {
        return (rope_cos, rope_sin, rope_half, full_states, linear_states);
    }
    for i in 0..config.num_layers {
        if config.is_full_layer(i) {
            let kv = config.num_key_value_heads * config.head_dim;
            full_states.push(FullAttnState {
                k: vec![0u16; context_size * kv],
                v: vec![0u16; context_size * kv],
            });
        } else {
            let conv_dim = config.linear_num_value_heads * config.linear_value_head_dim
                + 2 * config.linear_num_key_heads * config.linear_key_head_dim;
            let (kd, vd) = (config.linear_key_head_dim, config.linear_value_head_dim);
            linear_states.push(LinearAttnState {
                // The conv state stores the last (kernel - 1) qkv vectors;
                // the current token supplies the kernel-th value at runtime.
                conv: if recurrent_fp16 {
                    Vec::new()
                } else {
                    vec![0.0; (config.linear_conv_kernel_dim - 1) * conv_dim]
                },
                conv16: if recurrent_fp16 {
                    vec![0u16; (config.linear_conv_kernel_dim - 1) * conv_dim]
                } else {
                    Vec::new()
                },
                conv_pos: 0,
                state: if recurrent_fp16 {
                    Vec::new()
                } else {
                    vec![0.0; config.linear_num_value_heads * vd * kd]
                },
                state16: if recurrent_fp16 {
                    vec![0u16; config.linear_num_value_heads * vd * kd]
                } else {
                    Vec::new()
                },
                scratch: DeltaNetScratch {
                    kd,
                    vd,
                    qh: vec![0.0; kd],
                    kh: vec![0.0; kd],
                    mem: vec![0.0; vd],
                    delta: vec![0.0; vd],
                    o: vec![0.0; vd],
                },
            });
        }
    }
    (rope_cos, rope_sin, rope_half, full_states, linear_states)
}

/// One inference instance: shared immutable core + mutable per-sequence state.
pub struct Qwen35 {
    core: Arc<ModelCore>,
    position: usize,
    full_states: Vec<FullAttnState>,
    linear_states: Vec<LinearAttnState>,
    /// Post-final-norm hidden state of the last processed token (MTP draft).
    mtp_hidden: Vec<f32>,
    /// Image prompt rows for the current request (multimodal).
    visual_prompt: Option<Arc<vision::Prompt>>,
    /// Reusable input-side scratch for quantized matmuls (sized to the largest
    /// in_features). Per-instance, so independent instances never contend.
    mat_scratch: Mutex<Vec<f32>>,
    /// Device-resident forward path; `None` on CPU builds/backends.
    #[cfg(feature = "gpu")]
    gpu: Option<GpuRunner>,
}

/// Prompt rows visit one sequence in order; decode rows each visit their
/// own sequence. Both share the same layer-major projection code.
enum CpuRows<'a, 'b> {
    Prompt(&'a mut Qwen35),
    Decode(&'a mut [&'b mut Qwen35]),
}

impl CpuRows<'_, '_> {
    fn model(&mut self, row: usize) -> &mut Qwen35 {
        match self {
            Self::Prompt(model) => model,
            Self::Decode(models) => models[row],
        }
    }

    fn position(&mut self, row: usize) -> usize {
        match self {
            Self::Prompt(model) => model.position + row,
            Self::Decode(models) => models[row].position,
        }
    }
}

fn cfg_num(j: &Json, key: &str, default: usize) -> Result<usize, String> {
    match j.get(key) {
        None | Some(Json::Null) => Ok(default),
        Some(value) => crate::json::as_usize(value)
            .ok_or_else(|| format!("config.json `{key}` must be an unsigned integer")),
    }
}
fn cfg_f32(j: &Json, key: &str, default: f32) -> f32 {
    j.get(key)
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(default)
}

fn token_ids(value: &Json) -> Vec<u32> {
    fn id(value: &Json) -> Option<u32> {
        u32::try_from(value.as_u64()?).ok()
    }
    match value.as_array() {
        Some(ids) => ids.iter().filter_map(id).collect(),
        None => id(value).into_iter().collect(),
    }
}

impl Qwen35 {
    // The arguments are flat load-time knobs; bundling them would only
    // add an intermediate struct used at a single call site.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        dir: &Path,
        cfg: &Json,
        architecture: &str,
        context_size: usize,
        threads: usize,
        weight_mode: &str,
        draft_tokens: Option<usize>,
        vision_mode: crate::vision::Mode,
        #[cfg_attr(not(feature = "gpu"), allow(unused_variables))] gpu_weight_mode: GpuWeightMode,
        kv_cache_quant: crate::kv_cache_quant::Mode,
        kv_pages: Option<usize>,
        ssd_config: Option<&[u8]>,
        rope_scale: Option<f32>,
        recurrent_fp16: bool,
    ) -> Result<LoadedModel, String> {
        let tc = cfg.get("text_config").unwrap_or(cfg);

        let layer_types: Vec<String> = tc
            .get("layer_types")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        let num_layers = cfg_num(tc, "num_hidden_layers", 32)?;
        let rope = tc.get("rope_parameters").unwrap_or(tc);

        let config = Qwen35Config {
            num_layers,
            hidden_size: cfg_num(tc, "hidden_size", 4096)?,
            vocab_size: cfg_num(tc, "vocab_size", 248320)?,
            num_attention_heads: cfg_num(tc, "num_attention_heads", 16)?,
            num_key_value_heads: cfg_num(tc, "num_key_value_heads", 4)?,
            head_dim: cfg_num(tc, "head_dim", 256)?,
            layer_types,
            full_attention_interval: cfg_num(tc, "full_attention_interval", 4)?,
            linear_conv_kernel_dim: cfg_num(tc, "linear_conv_kernel_dim", 4)?,
            linear_key_head_dim: cfg_num(tc, "linear_key_head_dim", 128)?,
            linear_num_key_heads: cfg_num(tc, "linear_num_key_heads", 16)?,
            linear_num_value_heads: cfg_num(tc, "linear_num_value_heads", 32)?,
            linear_value_head_dim: cfg_num(tc, "linear_value_head_dim", 128)?,
            rms_norm_eps: cfg_f32(tc, "rms_norm_eps", 1e-6),
            rope_theta: cfg_f32(rope, "rope_theta", 1e7),
            partial_rotary_factor: cfg_f32(rope, "partial_rotary_factor", 0.25),
            rope_scaling: (1.0, 1.0),
            eos_token_ids: tc
                .get("eos_token_id")
                .or_else(|| cfg.get("eos_token_id"))
                .map(token_ids)
                .unwrap_or_default(),
            enable_thinking: tc
                .get("enable_thinking")
                .or_else(|| cfg.get("enable_thinking"))
                .and_then(|v| v.as_bool()),
        };
        validate_model_config(&config)?;
        let yarn = crate::rope::resolve_yarn(tc, rope_scale)?;
        let rotary = (config.head_dim as f32 * config.partial_rotary_factor) as usize;
        let inv_freq = if let Some(yarn) = yarn.as_ref().filter(|y| y.factor != 1.0 && rotary >= 2)
        {
            if config.rope_theta <= 1.0 {
                return Err("YaRN requires rope_theta > 1".into());
            }
            crate::rope::inverse_frequencies(
                rotary / 2,
                config.rope_theta,
                yarn.factor,
                yarn.beta_fast,
                yarn.beta_slow,
                yarn.truncate,
                yarn.original_context,
            )
        } else {
            (0..rotary / 2)
                .map(|d| 1.0 / config.rope_theta.powf(2.0 * d as f32 / rotary as f32))
                .collect()
        };
        let config = Qwen35Config {
            rope_scaling: yarn.map_or((1.0, 1.0), |y| (y.factor, y.magnitude)),
            ..config
        };

        let mtp_layers = cfg_num(tc, "mtp_num_hidden_layers", 0)?;
        let mtp_dedicated_embeddings = tc
            .get("mtp_use_dedicated_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        #[cfg(feature = "gpu-cuda")]
        if kv_pages.is_some_and(|pages| pages < context_size.div_ceil(crate::kv_pages::PAGE_ROWS)) {
            return Err("--kv-cache-pages must cover at least one full context".into());
        }
        let checkpoint = Checkpoint::open(dir, draft_tokens.is_some())?;
        #[cfg(feature = "gpu-cuda")]
        let disk_model_digest = if let Some(config) = ssd_config {
            eprintln!("[init] fingerprinting checkpoint shards for KV SSD offload");
            let mut digest = crate::kv_fingerprint::Sha256::new();
            digest.field(config);
            digest.field(&checkpoint.disk_digest()?);
            Some(digest.finish())
        } else {
            None
        };
        #[cfg(not(feature = "gpu-cuda"))]
        let disk_model_digest = if ssd_config.is_some() {
            return Err("KV SSD requires a CUDA decoder".into());
        } else {
            None
        };
        // Use shard names, not the config wrapper or loaded weight map. Some
        // checkpoints put text blocks under language_model but the plain
        // embedding under model (beside the quantized lm_head).
        let nested = "model.language_model.embed_tokens.weight";
        let flat = "model.embed_tokens.weight";
        let has_nested = checkpoint.has_tensor(nested);
        let prefix = if has_nested
            || checkpoint.has_tensor("model.language_model.norm.weight")
            || checkpoint.has_tensor("model.language_model.embed_tokens.weight.trellis")
        {
            "model.language_model."
        } else {
            "model."
        };
        let selection = WeightSelection {
            include: &|name| {
                !name.starts_with(crate::exl3::VISION_PREFIX)
                    && (draft_tokens.is_some() || !name.starts_with("mtp."))
            },
            embeddings: &[if has_nested { nested } else { flat }],
        };
        let (rope_cos, rope_sin, rope_half, full_states, linear_states) = build_tables_and_states(
            &config,
            &inv_freq,
            context_size,
            kv_cache_quant == crate::kv_cache_quant::Mode::Fp16 && kv_pages.is_none(),
            recurrent_fp16,
        );

        let mut mrope_section = [11, 11, 10];
        if let Some(sections) = rope
            .get("mrope_section")
            .or_else(|| tc.get("rope_scaling").and_then(|v| v.get("mrope_section")))
            .and_then(Json::as_array)
        {
            for (dst, src) in mrope_section.iter_mut().zip(sections) {
                *dst = crate::json::as_usize(src).unwrap_or(*dst).min(rope_half);
            }
        }

        let visual = checkpoint.load_vision(vision_mode)?;
        let vision_packed = {
            #[cfg(feature = "gpu")]
            {
                gpu_weight_mode.packed(crate::compute::device().is_some_and(|d| d.is_cuda()))
            }
            #[cfg(not(feature = "gpu"))]
            {
                false
            }
        };
        let vision = vision::Vision::load(
            vision_mode,
            visual,
            cfg,
            dir,
            config.hidden_size,
            vision_packed,
        )?;

        #[cfg(feature = "gpu")]
        let (gpu, host) = if crate::compute::backend() == crate::compute::Backend::Gpu {
            let device = crate::compute::device()
                .ok_or_else(|| "GPU backend selected but no device available".to_string())?;
            let packed = gpu_weight_mode.packed(device.is_cuda());
            let weights = GpuWeights::build(
                &checkpoint,
                &selection,
                prefix,
                &config,
                context_size,
                &rope_cos,
                &rope_sin,
                rope_half,
                &device,
                packed,
                recurrent_fp16,
            )?;
            eprintln!(
                "[gpu] device-resident forward active (--weight-mode {} ignored; GPU weights: {})",
                weight_mode,
                if packed { "packed" } else { "f16" },
            );
            let runner = match kv_pages {
                #[cfg(feature = "gpu-cuda")]
                Some(pages) => {
                    let runner = GpuRunner::new_with_pages(
                        weights,
                        kv_cache_quant,
                        pages,
                        if draft_tokens.is_some() {
                            mtp_layers
                        } else {
                            0
                        },
                    )?;
                    eprintln!(
                        "[gpu] shared paged KV enabled: {pages} pages of {} rows",
                        crate::kv_pages::PAGE_ROWS
                    );
                    runner
                }
                _ => GpuRunner::new_with_kv(weights, kv_cache_quant)?,
            };
            (Some(runner), crate::exl3::HostWeights::default())
        } else {
            (None, checkpoint.load_host(&selection, weight_mode)?)
        };
        #[cfg(not(feature = "gpu"))]
        let host = checkpoint.load_host(&selection, weight_mode)?;

        let cpu_f32_projections = host.linears.values().all(QuantLinear::has_f32_cache);
        let cpu_batch_prefill = cpu_f32_projections
            && std::env::var("EXLLAMA_CPU_BATCHED_PREFILL").as_deref() != Ok("0");
        let core = Arc::new(ModelCore {
            cpu_batch_prefill,
            cpu_f32_projections,
            config,
            prefix: prefix.to_owned(),
            weights: host.weights,
            embeddings_f16: host.embeddings_f16,
            linears: host.linears,
            vectors: host.vectors,
            threads,
            context_size,
            rope_cos,
            rope_sin,
            rope_half,
            full_template: full_states.clone(),
            linear_template: linear_states.clone(),
            mtp_layers: 0,
            draft_tokens: 0,
            mrope_section,
            vision,
        });
        let mut instance = Self {
            core,
            position: 0,
            full_states,
            linear_states,
            mtp_hidden: Vec::new(),
            visual_prompt: None,
            mat_scratch: Mutex::new(Vec::new()),
            #[cfg(feature = "gpu")]
            gpu,
        };
        if let Some(tokens) = draft_tokens {
            if mtp_dedicated_embeddings {
                return Err("MTP with dedicated embeddings is unsupported".into());
            }
            instance.enable_mtp(mtp_layers, tokens)?;
            #[cfg(feature = "gpu")]
            let placement = if instance.gpu.is_some() { "GPU" } else { "CPU" };
            #[cfg(not(feature = "gpu"))]
            let placement = "CPU";
            eprintln!("[init] MTP enabled on {placement} (up to {tokens} draft tokens)");
        }
        let cfg = &instance.core.config;
        Ok(LoadedModel {
            architecture: architecture.to_owned(),
            num_layers: cfg.num_layers,
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            default_enable_thinking: cfg.default_enable_thinking(),
            disk_model_digest,
            decoder: Box::new(instance),
        })
    }

    /// Create another inference instance sharing the loaded weights/config but
    /// with fresh, zeroed KV and recurrent state.
    pub fn spawn(&self) -> Qwen35 {
        #[cfg(feature = "gpu")]
        let gpu = self
            .gpu
            .as_ref()
            .map(|g| g.spawn().expect("spawn GPU state"));
        Qwen35 {
            core: Arc::clone(&self.core),
            position: 0,
            full_states: self.core.full_template.clone(),
            linear_states: self.core.linear_template.clone(),
            mtp_hidden: Vec::new(),
            visual_prompt: None,
            mat_scratch: Mutex::new(Vec::new()),
            #[cfg(feature = "gpu")]
            gpu,
        }
    }

    #[cfg(test)]
    fn core_mut(&mut self) -> &mut ModelCore {
        Arc::get_mut(&mut self.core).expect("test model core must be uniquely owned")
    }

    #[cfg(test)]
    fn config(&self) -> &Qwen35Config {
        &self.core.config
    }

    pub fn context_size(&self) -> usize {
        self.core.context_size
    }

    pub fn reset(&mut self) {
        self.position = 0;
        self.mtp_hidden.clear();
        self.set_visual_prompt(None);
        #[cfg(feature = "gpu")]
        if let Some(g) = &mut self.gpu {
            g.reset().expect("reset GPU state");
        }
        for s in &mut self.full_states {
            s.k.fill(0);
            s.v.fill(0);
        }
        for s in &mut self.linear_states {
            s.conv.fill(0.0);
            s.conv16.fill(0);
            s.conv_pos = 0;
            s.state.fill(0.0);
            s.state16.fill(0);
        }
    }

    /// Copy the state produced by a prefill. Only KV rows up to `position`
    /// are retained; the unused tail of the cache is irrelevant to decoding.
    fn snapshot(&self) -> ModelState {
        let kv = self.core.config.num_key_value_heads * self.core.config.head_dim;
        let used = self.position * kv;
        ModelState {
            position: self.position,
            full: self
                .full_states
                .iter()
                .map(|s| (s.k[..used].to_vec(), s.v[..used].to_vec()))
                .collect(),
            linear: self
                .linear_states
                .iter()
                .map(|s| {
                    let buffers = if s.fp16() {
                        LinearSnapshot::F16(s.conv16.clone(), s.state16.clone())
                    } else {
                        LinearSnapshot::F32(s.conv.clone(), s.state.clone())
                    };
                    (s.conv_pos, buffers)
                })
                .collect(),
            mtp_hidden: self.mtp_hidden.clone(),
            visual_prompt: self.visual_prompt.clone(),
            #[cfg(feature = "gpu")]
            gpu: self
                .gpu
                .as_ref()
                .map(|g| g.snapshot().expect("snapshot GPU state")),
        }
    }

    /// Restore a post-prefill snapshot into this model, so a new choice can
    /// decode from the same state without re-running the prompt.
    fn restore(&mut self, state: &ModelState) {
        debug_assert_eq!(self.full_states.len(), state.full.len());
        debug_assert_eq!(self.linear_states.len(), state.linear.len());
        self.position = state.position;
        #[cfg(feature = "gpu")]
        if let (Some(g), Some(s)) = (&mut self.gpu, &state.gpu) {
            g.restore(s).expect("restore GPU state");
        }
        let kv = self.core.config.num_key_value_heads * self.core.config.head_dim;
        let used = state.position * kv;
        for (dst, (k, v)) in self.full_states.iter_mut().zip(&state.full) {
            dst.k[..used].copy_from_slice(k);
            dst.v[..used].copy_from_slice(v);
        }
        for (dst, (pos, buffers)) in self.linear_states.iter_mut().zip(&state.linear) {
            dst.conv_pos = *pos;
            match buffers {
                LinearSnapshot::F16(conv, state) => {
                    dst.conv16.copy_from_slice(conv);
                    dst.state16.copy_from_slice(state);
                }
                LinearSnapshot::F32(conv, state) => {
                    dst.conv.copy_from_slice(conv);
                    dst.state.copy_from_slice(state);
                }
            }
        }
        self.mtp_hidden.clone_from(&state.mtp_hidden);
        self.set_visual_prompt(state.visual_prompt.clone());
    }

    /// Return a weight matrix by unprefixed name, trying the language-model
    /// prefix first and then the bare name (e.g. top-level `lm_head.weight` in
    /// multimodal checkpoints).
    fn w(&self, name: &str) -> Option<&Matrix> {
        let prefixed = format!("{}{}", self.core.prefix, name);
        let with_weight = format!("{}.weight", name);
        let prefixed_weight = format!("{}{}", self.core.prefix, with_weight);
        self.core
            .weights
            .get(&prefixed)
            .or_else(|| self.core.weights.get(&prefixed_weight))
            .or_else(|| self.core.weights.get(name))
            .or_else(|| self.core.weights.get(&with_weight))
            .or_else(|| {
                // EXL3 checkpoints store the quantized lm_head under the bare
                // base name `lm_head` (no `.weight` suffix). Some models tie
                // embeddings and have no separate lm_head at all — fall back
                // to the embedding matrix in that case.
                if name == "lm_head.weight" {
                    self.core.weights.get("lm_head").or_else(|| {
                        self.core
                            .weights
                            .get(&format!("{}embed_tokens.weight", self.core.prefix))
                    })
                } else {
                    None
                }
            })
    }
    /// Resolve a quantized linear with the same prefix/alias logic as `w`.
    fn ql(&self, name: &str) -> Option<&QuantLinear> {
        let prefixed = format!("{}{}", self.core.prefix, name);
        let with_weight = format!("{}.weight", name);
        let prefixed_weight = format!("{}{}", self.core.prefix, with_weight);
        self.core
            .linears
            .get(&prefixed)
            .or_else(|| self.core.linears.get(&prefixed_weight))
            .or_else(|| self.core.linears.get(name))
            .or_else(|| self.core.linears.get(&with_weight))
            .or_else(|| {
                if name == "lm_head.weight" {
                    self.core.linears.get("lm_head")
                } else {
                    None
                }
            })
    }
    fn v(&self, name: &str) -> Option<&Vec<f32>> {
        let prefixed = format!("{}{}", self.core.prefix, name);
        self.core
            .vectors
            .get(&prefixed)
            .or_else(|| self.core.vectors.get(name))
    }

    /// Resolve a 1-D tensor, failing loudly with its name when absent. Silent
    /// zero fallbacks here previously produced confident-looking garbage.
    fn vec(&self, name: &str) -> Result<&[f32], String> {
        self.v(name)
            .map(|v| v.as_slice())
            .ok_or_else(|| format!("missing vector tensor `{}`", name))
    }

    // -----------------------------------------------------------------------
    // Forward pass helpers
    // -----------------------------------------------------------------------

    /// Zero-centered RMSNorm: `out = x * rsqrt(mean(x^2)+eps) * (1+w)`.
    fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let ss: f32 = x.iter().map(|v| v * v).sum();
        let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, &v)| v * scale * (1.0 + w.get(i).copied().unwrap_or(0.0)))
            .collect()
    }

    /// Gated RMSNorm (used by linear attention): norm(x) * w * silu(gate).
    /// HF instantiates it with `head_v_dim`, so normalization is per-head
    /// (groups of `group` elements), not over the whole vector.
    fn rms_norm_gated(x: &[f32], gate: &[f32], w: &[f32], eps: f32, group: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        for start in (0..x.len()).step_by(group) {
            let end = (start + group).min(x.len());
            let ss: f32 = x[start..end].iter().map(|v| v * v).sum();
            let scale = 1.0 / (ss / (end - start) as f32 + eps).sqrt();
            for i in start..end {
                let wv = w.get(i - start).copied().unwrap_or(1.0); // weight is per-head (group-sized)
                let n = x[i] * scale * wv;
                let g = gate.get(i).copied().unwrap_or(0.0);
                out[i] = n * (g / (1.0 + (-g).exp()));
            }
        }
        out
    }

    /// Split an interleaved q_proj output into per-head query and gate vectors.
    /// Head `h` occupies `[h*2*hd .. h*2*hd + 2*hd)`: query in the first half,
    /// gate in the second half (HF `chunk(q.view(..., hd*2), 2, -1)`).
    fn split_q_gate(qp: &[f32], nh: usize, hd: usize) -> (Vec<f32>, Vec<f32>) {
        let mut q = vec![0.0f32; nh * hd];
        let mut gate = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let base = h * 2 * hd;
            q[h * hd..(h + 1) * hd].copy_from_slice(&qp[base..base + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qp[base + hd..base + 2 * hd]);
        }
        (q, gate)
    }

    /// GQA attention for all query heads, including the per-element sigmoid
    /// gate. `k`/`v` hold `shape.tlen` cached positions laid out as
    /// `(tlen, nkv, hd)`; query head `h` reads KV head `h / (nh / nkv)`.
    fn gqa_attention(q: &[f32], gate: &[f32], k: &[f32], v: &[f32], shape: AttnShape) -> Vec<f32> {
        let AttnShape { nh, nkv, hd, tlen } = shape;
        let scale = 1.0 / (hd as f32).sqrt();
        let groups = nh / nkv;
        let kv = nkv * hd;
        let mut out = vec![0.0f32; nh * hd];
        let mut scores = vec![0.0f32; tlen];
        for h in 0..nh {
            let kv_head = h / groups;
            let qoff = h * hd;
            for (t, score) in scores.iter_mut().enumerate() {
                let koff = t * kv + kv_head * hd;
                *score = dot(&q[qoff..qoff + hd], &k[koff..koff + hd]) * scale;
            }
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max).exp();
                sum += *s;
            }
            for s in &mut scores {
                *s /= sum;
            }
            for (t, &a) in scores.iter().enumerate() {
                let voff = t * kv + kv_head * hd;
                for d in 0..hd {
                    out[qoff + d] += a * v[voff + d];
                }
            }
            for d in 0..hd {
                out[qoff + d] *= 1.0 / (1.0 + (-gate[qoff + d]).exp());
            }
        }
        out
    }

    /// One Gated DeltaNet recurrence step for a single value head. `state` is
    /// a `(kd, vd)` row-major slice, updated in place; the head's output is
    /// written to `scratch.o[..vd]`. The output uses the *updated* state, as
    /// in HF's `chunk_gated_delta_rule` / `recurrent_update`.
    fn deltanet_step(
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        g: f32,
        beta: f32,
        scratch: &mut DeltaNetScratch,
    ) {
        let (kd, vd) = (scratch.kd, scratch.vd);
        let DeltaNetScratch {
            qh,
            kh,
            mem,
            delta,
            o,
            ..
        } = scratch;
        // L2-normalize q and k (HF's +1e-6 epsilon); scale q by 1/sqrt(kd).
        let qn = (q.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        let kn = (k.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        for d in 0..kd {
            qh[d] = q[d] / qn / (kd as f32).sqrt();
            kh[d] = k[d] / kn;
        }
        // Decay the state by exp(g).
        let decay = g.exp();
        for s in state.iter_mut() {
            *s *= decay;
        }
        // mem[j] = sum_i S[i,j] * k[i].
        mem.fill(0.0);
        for (i, &kv) in kh.iter().enumerate() {
            if kv == 0.0 {
                continue;
            }
            let soff = i * vd;
            for j in 0..vd {
                mem[j] += state[soff + j] * kv;
            }
        }
        // delta[j] = (v[j] - mem[j]) * beta, then S += k (x) delta.
        for j in 0..vd {
            delta[j] = (v[j] - mem[j]) * beta;
        }
        for (i, &kv) in kh.iter().enumerate() {
            if kv == 0.0 {
                continue;
            }
            let soff = i * vd;
            for j in 0..vd {
                state[soff + j] += kv * delta[j];
            }
        }
        // o[j] = sum_i S[i,j] * q[i] (updated state).
        o.fill(0.0);
        for (i, &qv) in qh.iter().enumerate() {
            if qv == 0.0 {
                continue;
            }
            let soff = i * vd;
            for j in 0..vd {
                o[j] += state[soff + j] * qv;
            }
        }
    }

    /// Linear layer: prefer a plain f32 matrix (fast) when available, then the
    /// packed quantized weight. For tied-embedding models `lm_head` shares the
    /// embedding matrix, so preferring the plain matrix avoids decoding the
    /// single largest weight (vocab x hidden) on every token.
    fn linear(&self, x: &[f32], name: &str) -> Result<Vec<f32>, String> {
        if let Some(w) = self.w(name) {
            let mut y = vec![0.0f32; w.rows];
            matmul_t(x, 1, x.len(), w, &mut y, self.core.threads);
            return Ok(y);
        }
        if let Some(ql) = self.ql(name) {
            let k = ql.in_features();
            if x.len() != k {
                return Err(format!(
                    "linear {}: input length {} != in_features {}",
                    name,
                    x.len(),
                    k
                ));
            }
            // Reuse this instance's scratch across every quantized linear in
            // the layer (and across tokens); growing it happens at most once
            // per distinct in_features width.
            let mut scratch = self
                .mat_scratch
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if scratch.len() < k {
                scratch.resize(k, 0.0);
            }
            return Ok(ql.matmul_with_scratch(x, &mut scratch, self.core.threads));
        }
        // Tied checkpoints keep the embedding table as fp16 only; the same
        // table is the lm_head. Decode it on the fly via the threaded f16
        // matmul instead of maintaining a full f32 vocab x hidden matrix.
        if name == "lm_head.weight" {
            if let Some(w) = self.embedding_f16() {
                let mut y = vec![0.0f32; w.rows];
                matmul_f16(x, w, &mut y, self.core.threads);
                return Ok(y);
            }
        }
        Err(format!("missing linear weight `{}`", name))
    }

    /// Apply RoPE to the first `dim` elements of each head in `x`
    /// (head-major layout: head h starts at h*head_len). Image rows carry
    /// precomputed mrope phases; text rows use the regular table at their
    /// text position (which diverges from the KV slot after an image).
    fn apply_rope(&self, x: &mut [f32], head_len: usize, num_heads: usize, pos: usize) {
        let half = self.core.rope_half;
        if half == 0 || pos >= self.core.context_size {
            return;
        }
        let (cos, sin) =
            if let Some((_, cos, sin)) = self.visual_prompt.as_ref().and_then(|p| p.image(pos)) {
                (cos, sin)
            } else {
                let text_position = self
                    .visual_prompt
                    .as_ref()
                    .map_or(pos, |p| p.text_position(pos));
                let base = text_position * half;
                (
                    &self.core.rope_cos[base..base + half],
                    &self.core.rope_sin[base..base + half],
                )
            };
        for h in 0..num_heads {
            let base = h * head_len;
            for d in 0..half {
                let c = cos[d];
                let s = sin[d];
                let a = x[base + d];
                let b = x[base + d + half];
                x[base + d] = a * c - b * s;
                x[base + d + half] = b * c + a * s;
            }
        }
    }

    /// One full-attention (GQA) layer. `layer` is the weight-name prefix
    /// (`layers.N` for the text decoder, `mtp.layers.N` for the draft head).
    fn forward_full_attn(
        &mut self,
        layer: &str,
        x: &[f32],
        state_idx: usize,
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.core.config;
        let norm_w = self.vec(&format!("{layer}.input_layernorm.weight"))?;
        let xn = Self::rms_norm(x, norm_w, cfg.rms_norm_eps);

        let qp = self.linear(&xn, &format!("{layer}.self_attn.q_proj"))?;
        let kp = self.linear(&xn, &format!("{layer}.self_attn.k_proj"))?;
        let vp = self.linear(&xn, &format!("{layer}.self_attn.v_proj"))?;
        let attn = self.full_attention_row(layer, state_idx, pos, [&qp, &kp, &vp])?;
        let y = self.linear(&attn, &format!("{layer}.self_attn.o_proj"))?;
        self.check_hidden_width(layer, "o_proj", y.len())?;
        Ok(y)
    }

    fn full_attention_row(
        &mut self,
        layer: &str,
        state_idx: usize,
        pos: usize,
        [qp, kp, vp]: [&[f32]; 3],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.core.config;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;

        if qp.len() < 2 * nh * hd || kp.len() < nkv * hd || vp.len() < nkv * hd {
            return Err(format!(
                "layer {}: unexpected q/k/v projection shapes",
                layer
            ));
        }

        // q_proj output is interleaved per head: head h has [query(hd), gate(hd)].
        let (mut q, gate) = Self::split_q_gate(qp, nh, hd);
        let mut k = kp[..nkv * hd].to_vec();

        // Per-head RMSNorm (zero-centered) on q and k.
        let qn_w = self.vec(&format!("{layer}.self_attn.q_norm.weight"))?;
        let kn_w = self.vec(&format!("{layer}.self_attn.k_norm.weight"))?;
        for h in 0..nh {
            let s = &mut q[h * hd..(h + 1) * hd];
            let ss: f32 = s.iter().map(|v| v * v).sum();
            let sc = 1.0 / (ss / hd as f32 + cfg.rms_norm_eps).sqrt();
            for (d, v) in s.iter_mut().enumerate() {
                *v = *v * sc * (1.0 + qn_w.get(d).copied().unwrap_or(0.0));
            }
        }
        for h in 0..nkv {
            let s = &mut k[h * hd..(h + 1) * hd];
            let ss: f32 = s.iter().map(|v| v * v).sum();
            let sc = 1.0 / (ss / hd as f32 + cfg.rms_norm_eps).sqrt();
            for (d, v) in s.iter_mut().enumerate() {
                *v = *v * sc * (1.0 + kn_w.get(d).copied().unwrap_or(0.0));
            }
        }

        // RoPE (text-only: all position IDs equal, mrope is a no-op).
        self.apply_rope(&mut q, hd, nh, pos);
        self.apply_rope(&mut k, hd, nkv, pos);

        // Write the new K/V row as fp16 bits (halves context memory).
        let kv = nkv * hd;
        if pos < self.core.context_size {
            let st = &mut self.full_states[state_idx];
            for (dst, &src) in st.k[pos * kv..(pos + 1) * kv].iter_mut().zip(&k) {
                *dst = f32_to_half(src);
            }
            for (dst, &src) in st.v[pos * kv..(pos + 1) * kv].iter_mut().zip(&vp[..kv]) {
                *dst = f32_to_half(src);
            }
        }

        // Causal attention over cached keys/values, then sigmoid(gate).
        // Decode the used prefix through the f16 LUT once per token rather
        // than doing a slow powi-based conversion at every score/value read.
        let tlen = pos.min(self.core.context_size - 1) + 1;
        let st = &self.full_states[state_idx];
        let k_f32: Vec<f32> = st.k[..tlen * kv].iter().map(|&b| half_f32(b)).collect();
        let v_f32: Vec<f32> = st.v[..tlen * kv].iter().map(|&b| half_f32(b)).collect();
        Ok(Self::gqa_attention(
            &q,
            &gate,
            &k_f32,
            &v_f32,
            AttnShape { nh, nkv, hd, tlen },
        ))
    }

    /// One linear-attention (Gated DeltaNet) layer.
    fn forward_linear_attn(
        &mut self,
        layer: usize,
        x: &[f32],
        state_idx: usize,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.core.config;
        let norm_w = self.vec(&format!("layers.{}.input_layernorm.weight", layer))?;
        let xn = Self::rms_norm(x, norm_w, cfg.rms_norm_eps);

        let qkv = self.linear(&xn, &format!("layers.{}.linear_attn.in_proj_qkv", layer))?;
        let z = self.linear(&xn, &format!("layers.{}.linear_attn.in_proj_z", layer))?;
        let b = self.linear(&xn, &format!("layers.{}.linear_attn.in_proj_b", layer))?;
        let a = self.linear(&xn, &format!("layers.{}.linear_attn.in_proj_a", layer))?;
        let o_norm = self.linear_attention_row(layer, state_idx, [&qkv, &z, &b, &a])?;
        let y = self.linear(&o_norm, &format!("layers.{}.linear_attn.out_proj", layer))?;
        self.check_hidden_width(layer, "out_proj", y.len())?;
        Ok(y)
    }

    fn linear_attention_row(
        &mut self,
        layer: usize,
        state_idx: usize,
        [qkv, z, b, a]: [&[f32]; 4],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.core.config;
        let kd = cfg.linear_key_head_dim;
        let vd = cfg.linear_value_head_dim;
        let nkh = cfg.linear_num_key_heads;
        let nvh = cfg.linear_num_value_heads;
        let key_dim = kd * nkh;
        let val_dim = vd * nvh;
        let conv_dim = key_dim * 2 + val_dim;
        if qkv.len() < conv_dim || z.len() < val_dim {
            return Err(format!(
                "layer {}: unexpected linear-attn projection shapes",
                layer
            ));
        }

        // Depthwise causal conv1d (kernel = conv kernel dim) + SiLU.
        let cw = self.vec(&format!("layers.{}.linear_attn.conv1d.weight", layer))?;
        let kernel = cfg.linear_conv_kernel_dim;
        if cw.len() < kernel * conv_dim {
            return Err(format!(
                "layer {}: conv1d.weight has {} values, expected {}",
                layer,
                cw.len(),
                kernel * conv_dim
            ));
        }
        let cw = cw.to_vec(); // release the immutable borrow of `self`
        let hist = kernel - 1; // number of stored previous qkv vectors
        let fp16 = self.linear_states[state_idx].fp16();
        let conv_pos = self.linear_states[state_idx].conv_pos;
        // Build the window [oldest ... newest] from the circular buffer of
        // the last `hist` vectors, with the current qkv as the newest entry.
        let mut window = vec![0.0f32; kernel * conv_dim];
        {
            let st = &self.linear_states[state_idx];
            for j in 0..hist {
                let idx = (conv_pos + j) % hist;
                let src = idx * conv_dim..(idx + 1) * conv_dim;
                let dst = &mut window[j * conv_dim..(j + 1) * conv_dim];
                if fp16 {
                    for (dst, &src) in dst.iter_mut().zip(&st.conv16[src]) {
                        *dst = half_f32(src);
                    }
                } else {
                    dst.copy_from_slice(&st.conv[src]);
                }
            }
        }
        window[hist * conv_dim..kernel * conv_dim].copy_from_slice(&qkv[..conv_dim]);
        // Overwrite the oldest slot with the new qkv, then advance the pointer.
        {
            let st = &mut self.linear_states[state_idx];
            let row = conv_pos * conv_dim..(conv_pos + 1) * conv_dim;
            if fp16 {
                for (dst, &src) in st.conv16[row].iter_mut().zip(&qkv[..conv_dim]) {
                    *dst = f32_to_half(src);
                }
            } else {
                st.conv[row].copy_from_slice(&qkv[..conv_dim]);
            }
            st.conv_pos = (conv_pos + 1) % hist;
        }

        let mut conv_out = vec![0.0f32; conv_dim];
        for c in 0..conv_dim {
            let mut v = 0.0f32;
            for j in 0..kernel {
                // conv1d.weight is (conv_dim, 1, kernel): channel-major.
                v += cw[c * kernel + j] * window[j * conv_dim + c];
            }
            conv_out[c] = v / (1.0 + (-v).exp()); // silu
        }

        // Split into query, key, value.
        let q = &conv_out[..key_dim];
        let k = &conv_out[key_dim..2 * key_dim];
        let v = &conv_out[2 * key_dim..2 * key_dim + val_dim];

        // Repeat key heads to match value heads (num_v / num_k = 2).
        let rep = nvh / nkh;

        // g = -exp(A_log) * softplus(a + dt_bias); beta = sigmoid(b).
        let alog = self.vec(&format!("layers.{}.linear_attn.A_log", layer))?;
        let dtbias = self.vec(&format!("layers.{}.linear_attn.dt_bias", layer))?;
        if a.len() < nvh || b.len() < nvh || alog.len() < nvh || dtbias.len() < nvh {
            return Err(format!(
                "layer {}: gated deltanet parameter vectors are too short",
                layer
            ));
        }
        let mut g = vec![0.0f32; nvh];
        let mut beta = vec![0.0f32; nvh];
        for h in 0..nvh {
            let ab = a[h] + dtbias[h];
            let sp = if ab > 20.0 { ab } else { (1.0 + ab.exp()).ln() };
            g[h] = -alog[h].exp() * sp;
            let bb = b[h];
            beta[h] = 1.0 / (1.0 + (-bb).exp());
        }

        // Recurrent state update (fp32), per value head. Scratch lives in the
        // instance state and is reused for every head/token.
        let st = &mut self.linear_states[state_idx];
        let mut work = if fp16 { vec![0.0; kd * vd] } else { Vec::new() };
        let scratch = &mut st.scratch;
        let mut o = vec![0.0f32; val_dim];
        for vh in 0..nvh {
            let kh = vh / rep; // key heads are repeated to match value heads
            let qbase = kh * kd;
            let kbase = kh * kd;
            let vbase = vh * vd;
            let sbase = vh * kd * vd;
            let range = sbase..sbase + kd * vd;
            let state = if fp16 {
                for (dst, &src) in work.iter_mut().zip(&st.state16[range.clone()]) {
                    *dst = half_f32(src);
                }
                &mut work[..]
            } else {
                &mut st.state[range.clone()]
            };
            Self::deltanet_step(
                state,
                &q[qbase..qbase + kd],
                &k[kbase..kbase + kd],
                &v[vbase..vbase + vd],
                g[vh],
                beta[vh],
                scratch,
            );
            o[vbase..vbase + vd].copy_from_slice(&scratch.o[..vd]);
            if fp16 {
                for (dst, &src) in st.state16[range].iter_mut().zip(&work) {
                    *dst = f32_to_half(src);
                }
            }
        }

        // Gated RMSNorm: norm(o) * norm.weight * silu(z).
        let norm_w = self.vec(&format!("layers.{}.linear_attn.norm.weight", layer))?;
        Ok(Self::rms_norm_gated(&o, z, norm_w, cfg.rms_norm_eps, vd))
    }

    fn check_hidden_width(
        &self,
        layer: impl std::fmt::Display,
        projection: &str,
        width: usize,
    ) -> Result<(), String> {
        if width != self.core.config.hidden_size {
            return Err(format!("layer {layer}: unexpected {projection} shape"));
        }
        Ok(())
    }

    fn embedding_f16(&self) -> Option<&F16Matrix> {
        let name = format!("{}embed_tokens.weight", self.core.prefix);
        self.core
            .embeddings_f16
            .get(&name)
            .or_else(|| self.core.embeddings_f16.get("model.embed_tokens.weight"))
    }

    /// Look up one embedding row without expanding the FP16 table. The
    /// prefixed key is tried first, including `model.language_model.`.
    fn embedding_row(&self, token: u32) -> Result<Vec<f32>, String> {
        let id = token as usize;
        if let Some(emb) = self.embedding_f16() {
            if id >= emb.rows {
                return Err(format!(
                    "token id {} is outside embedding range ({} rows)",
                    token, emb.rows
                ));
            }
            return Ok(emb.row_f32(id));
        }
        let embed = self
            .w("embed_tokens.weight")
            .ok_or_else(|| "missing embedding tensor `embed_tokens.weight`".to_string())?;
        if id >= embed.rows {
            return Err(format!(
                "token id {} is outside embedding range ({} rows)",
                token, embed.rows
            ));
        }
        Ok(embed.row(id).to_vec())
    }

    fn forward_token(&mut self, token: u32, need_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let num_layers = self.core.config.num_layers;
        // Image rows replace the token embedding (multimodal prompt).
        let mut x = match self
            .visual_prompt
            .as_ref()
            .and_then(|p| p.image(self.position))
        {
            Some((embedding, _, _)) => embedding.to_vec(),
            None => self.embedding_row(token)?,
        };
        // Advance the MTP draft head with the previous token's post-norm
        // hidden state before the target layers consume this token.
        if self.core.mtp_layers != 0 {
            let previous = std::mem::take(&mut self.mtp_hidden);
            self.mtp_step(&previous, &x, self.position)?;
        }

        let pos = self.position;
        // Deepstack taps: image rows add their per-layer vectors to the
        // residual after the first layers (upstream's DeepstackEmbed).
        let deepstack = self
            .visual_prompt
            .as_ref()
            .and_then(|p| p.image_deepstack(pos))
            .map(<[Vec<f32>]>::to_vec)
            .unwrap_or_default();
        let mut full_idx = 0usize;
        let mut linear_idx = 0usize;
        for i in 0..num_layers {
            let layer = format!("layers.{i}");
            let attn = if self.core.config.is_full_layer(i) {
                let y = self.forward_full_attn(&layer, &x, full_idx, pos)?;
                full_idx += 1;
                y
            } else {
                let y = self.forward_linear_attn(i, &x, linear_idx)?;
                linear_idx += 1;
                y
            };
            for (dst, v) in x.iter_mut().zip(attn) {
                *dst += v;
            }
            self.apply_mlp(&layer, &mut x)?;
            if let Some(tap) = deepstack.get(i) {
                for (dst, &v) in x.iter_mut().zip(tap) {
                    *dst += v;
                }
            }
        }

        self.position += 1;

        // Final norm + lm_head: only when the caller (the last prompt token or
        // a decode step) actually consumes the logits. With MTP enabled the
        // final-normed hidden state is always needed (draft cache input),
        // even when the logits are not consumed.
        let final_w = self.vec("norm.weight")?;
        let xf = Self::rms_norm(&x, final_w, self.core.config.rms_norm_eps);
        if self.core.mtp_layers != 0 {
            self.mtp_hidden = xf.clone();
        }
        if !need_logits && self.core.mtp_layers == 0 {
            return Ok(None);
        }
        let logits = self.linear(&xf, "lm_head.weight")?;
        if logits.len() != self.core.config.vocab_size {
            return Err(format!(
                "lm_head produced {} logits, expected {}",
                logits.len(),
                self.core.config.vocab_size
            ));
        }
        Ok(Some(logits))
    }

    /// Residual MLP block: norm -> SwiGLU -> down projection, added to `x`.
    /// Shared by the text decoder and the MTP draft layers.
    fn apply_mlp(&self, layer: &str, x: &mut [f32]) -> Result<(), String> {
        let norm_w = self.vec(&format!("{layer}.post_attention_layernorm.weight"))?;
        let xn = Self::rms_norm(x, norm_w, self.core.config.rms_norm_eps);
        let mut gate = self.linear(&xn, &format!("{layer}.mlp.gate_proj"))?;
        let up = self.linear(&xn, &format!("{layer}.mlp.up_proj"))?;
        if gate.len() != up.len() || gate.is_empty() {
            return Err(format!("{layer}: mismatched MLP gate/up shapes"));
        }
        for (g, u) in gate.iter_mut().zip(up) {
            *g = (*g / (1.0 + (-*g).exp())) * u;
        }
        let down = self.linear(&gate, &format!("{layer}.mlp.down_proj"))?;
        if down.len() != x.len() {
            return Err(format!("{layer}: unexpected down_proj shape"));
        }
        for (dst, v) in x.iter_mut().zip(down) {
            *dst += v;
        }
        Ok(())
    }

    fn swiglu(
        layer: impl std::fmt::Display,
        mut gate: Vec<f32>,
        up: &[f32],
    ) -> Result<Vec<f32>, String> {
        if gate.len() != up.len() || gate.is_empty() {
            return Err(format!("layer {layer}: mismatched MLP gate/up shapes"));
        }
        for (g, &u) in gate.iter_mut().zip(up) {
            *g = (*g / (1.0 + (-*g).exp())) * u;
        }
        Ok(gate)
    }

    fn output_logits(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let vocab = self.core.config.vocab_size;
        let final_w = self.vec("norm.weight")?;
        let xf = Self::rms_norm(x, final_w, self.core.config.rms_norm_eps);
        let logits = self.linear(&xf, "lm_head.weight")?;
        if logits.len() != vocab {
            return Err(format!(
                "lm_head produced {} logits, expected {}",
                logits.len(),
                vocab
            ));
        }
        Ok(logits)
    }

    /// Attach (or detach) the current request's image prompt. The device
    /// runner mirrors it so the eager per-token path can consume image rows.
    pub(crate) fn set_visual_prompt(&mut self, prompt: Option<Arc<vision::Prompt>>) {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.gpu {
            gpu.set_visual_prompt(prompt.clone());
        }
        self.visual_prompt = prompt;
    }

    /// Build the merged token list for a multimodal prompt: text sections
    /// interleaved with vision-tower embeddings, each image row carrying its
    /// own mrope phases. Returns the flat token ids to prefill.
    pub(crate) fn prepare_visual_prompt(
        &mut self,
        text: Vec<Vec<u32>>,
        images: &[String],
        marker_ids: &[u32],
        deadline: Option<std::time::Instant>,
    ) -> Result<Vec<u32>, String> {
        let tower = self
            .core
            .vision
            .as_ref()
            .ok_or("image input requires --vision cpu or --vision gpu")?;
        if tower.marker_ids() != marker_ids
            || marker_ids
                .iter()
                .any(|&id| id as usize >= self.core.config.vocab_size)
        {
            return Err("tokenizer vision marker IDs do not match the model".into());
        }
        let reserved = text.iter().map(Vec::len).sum::<usize>() + 2 * images.len();
        let mut remaining = self
            .core
            .context_size
            .checked_sub(reserved)
            .ok_or("image prompt exceeds context size")?;
        let mut ids = Vec::new();
        let mut tokens = Vec::new();
        let mut position = 0;
        let [start, pad, end] = tower.marker_ids();
        for (i, section) in text.into_iter().enumerate() {
            for id in section {
                ids.push(id);
                tokens.push(PromptToken::Text(position));
                position += 1;
            }
            let Some(url) = images.get(i) else { break };
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                return Err("deadline exceeded before vision encoding".into());
            }
            let image = tower.encode(
                url,
                remaining.saturating_sub(images.len() - i - 1),
                deadline,
            )?;
            let vision::ImageEmbedding {
                rows,
                width,
                height,
                deepstack,
            } = image;
            remaining -= rows.len();
            ids.push(start);
            tokens.push(PromptToken::Text(position));
            position += 1;
            let half = self.core.rope_half;
            for (j, embedding) in rows.into_iter().enumerate() {
                let coordinates = [position, position + j / width, position + j % width];
                let (sin, cos) = (0..half)
                    .map(|d| {
                        let axis = d % 3;
                        let axis = if d / 3 < self.core.mrope_section[axis] {
                            axis
                        } else {
                            0
                        };
                        let at = coordinates[axis] * half + d;
                        (self.core.rope_sin[at], self.core.rope_cos[at])
                    })
                    .unzip();
                ids.push(pad);
                tokens.push(PromptToken::Image {
                    embedding,
                    cos,
                    sin,
                    deepstack: deepstack.iter().map(|layer| layer[j].clone()).collect(),
                });
            }
            position += width.max(height);
            ids.push(end);
            tokens.push(PromptToken::Text(position));
            position += 1;
        }
        self.set_visual_prompt(Some(Arc::new(vision::Prompt {
            tokens,
            next_position: position,
        })));
        Ok(ids)
    }

    /// Validate the MTP draft head's weights and allocate its KV layers.
    /// Must run before any instance is spawned (the core is shared by Arc).
    fn enable_mtp(&mut self, layers: usize, draft_tokens: usize) -> Result<(), String> {
        if layers == 0 {
            return Err("MTP requires mtp_num_hidden_layers in config.json".into());
        }
        let cfg = &self.core.config;
        let hidden = cfg.hidden_size;
        let q = cfg.num_attention_heads * cfg.head_dim;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let check_norm = |name: &str, width| {
            #[cfg(feature = "gpu")]
            let gpu = self.gpu.as_ref();
            #[cfg(feature = "gpu")]
            if let Some(gpu) = gpu {
                if gpu.mtp_norm_width(name)? == width {
                    return Ok(());
                }
                return Err(format!("invalid MTP norm width for {name}"));
            }
            if self.vec(name)?.len() != width {
                return Err(format!("invalid MTP norm width for {name}"));
            }
            Ok(())
        };
        let check_linear = |name: &str, input: usize, output: Option<usize>| {
            let shape = self
                .w(name)
                .map(|w| (w.cols, w.rows))
                .or_else(|| self.ql(name).map(|w| (w.in_features(), w.out_features())));
            #[cfg(feature = "gpu")]
            let shape = self
                .gpu
                .as_ref()
                .map_or(shape, |gpu| gpu.mtp_linear_shape(name));
            match shape {
                Some((i, o)) if i == input && o > 0 && output.is_none_or(|n| o == n) => Ok(o),
                _ => Err(format!("missing or invalid MTP projection {name}")),
            }
        };
        for name in [
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.norm.weight",
        ] {
            check_norm(name, hidden)?;
        }
        check_linear("mtp.fc", 2 * hidden, Some(hidden))?;
        for layer in 0..layers {
            let base = format!("mtp.layers.{layer}");
            for (name, width) in [
                ("input_layernorm", hidden),
                ("post_attention_layernorm", hidden),
                ("self_attn.q_norm", cfg.head_dim),
                ("self_attn.k_norm", cfg.head_dim),
            ] {
                check_norm(&format!("{base}.{name}.weight"), width)?;
            }
            for (name, input, output) in [
                ("self_attn.q_proj", hidden, 2 * q),
                ("self_attn.k_proj", hidden, kv),
                ("self_attn.v_proj", hidden, kv),
                ("self_attn.o_proj", q, hidden),
            ] {
                check_linear(&format!("{base}.{name}"), input, Some(output))?;
            }
            let mid = check_linear(&format!("{base}.mlp.gate_proj"), hidden, None)?;
            check_linear(&format!("{base}.mlp.up_proj"), hidden, Some(mid))?;
            check_linear(&format!("{base}.mlp.down_proj"), mid, Some(hidden))?;
        }
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.gpu {
            gpu.enable_mtp(layers, draft_tokens)?;
            Arc::get_mut(&mut self.core)
                .expect("enable MTP before spawning instances")
                .mtp_layers = layers;
            return Ok(());
        }
        let core = Arc::get_mut(&mut self.core).expect("enable MTP before spawning instances");
        core.mtp_layers = layers;
        core.draft_tokens = draft_tokens;
        // The draft cache advances per token; keep the per-token forward path.
        core.cpu_batch_prefill = false;
        let cache = FullAttnState {
            k: vec![0; core.context_size * kv],
            v: vec![0; core.context_size * kv],
        };
        core.full_template
            .extend(std::iter::repeat_n(cache, layers));
        self.full_states = core.full_template.clone();
        Ok(())
    }

    /// The draft cache uses the accepted token at position p paired with the
    /// normalized target hidden state from p-1. Position zero uses zeros.
    fn mtp_step(
        &mut self,
        previous: &[f32],
        embedding: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let eps = self.core.config.rms_norm_eps;
        let mut input = Self::rms_norm(
            embedding,
            self.vec("mtp.pre_fc_norm_embedding.weight")?,
            eps,
        );
        if previous.is_empty() {
            input.resize(2 * embedding.len(), 0.0);
        } else {
            input.extend(Self::rms_norm(
                previous,
                self.vec("mtp.pre_fc_norm_hidden.weight")?,
                eps,
            ));
        }
        let mut x = self.linear(&input, "mtp.fc")?;
        let first = self.full_states.len() - self.core.mtp_layers;
        for layer in 0..self.core.mtp_layers {
            let name = format!("mtp.layers.{layer}");
            let attn = self.forward_full_attn(&name, &x, first + layer, pos)?;
            for (dst, v) in x.iter_mut().zip(attn) {
                *dst += v;
            }
            self.apply_mlp(&name, &mut x)?;
        }
        Ok(Self::rms_norm(&x, self.vec("mtp.norm.weight")?, eps))
    }

    /// Propose up to `remaining` draft tokens from the MTP head, starting
    /// after `token` (the last accepted token). The engine verifies each
    /// proposal against the target sample.
    pub(crate) fn draft_mtp(
        &mut self,
        mut token: u32,
        remaining: usize,
        deadline: std::time::Instant,
        mut keep_drafting: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<std::collections::VecDeque<u32>, String> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &mut self.gpu {
            return gpu.draft_mtp_with_confidence(token, remaining, deadline, keep_drafting);
        }
        let mut draft = std::collections::VecDeque::new();
        let count = self
            .core
            .draft_tokens
            .min(remaining)
            .min(self.core.context_size.saturating_sub(self.position));
        if count == 0 {
            return Ok(draft);
        }
        let mut previous = self.mtp_hidden.clone();
        for pos in self.position..self.position + count {
            if std::time::Instant::now() >= deadline {
                break;
            }
            let embedding = self.embedding_row(token)?;
            previous = self.mtp_step(&previous, &embedding, pos)?;
            let logits = self.linear(&previous, "lm_head.weight")?;
            token = crate::engine::argmax(&logits);
            draft.push_back(token);
            if let Some(keep) = &mut keep_drafting {
                if !keep(logits[token as usize]) {
                    break;
                }
            }
        }
        // Target forwards overwrite these tentative KV rows as they commit
        // tokens. Later draft rounds read only rows below the target position.
        Ok(draft)
    }

    fn project_batch(&self, x: &[f32], rows: usize, name: &str) -> Result<Vec<f32>, String> {
        let cols = x.len() / rows;
        if let Some(w) = self.w(name) {
            if w.cols != cols {
                return Err(format!("linear {name}: input width {cols} != {}", w.cols));
            }
            let mut y = vec![0.0; rows * w.rows];
            matmul_t(x, rows, cols, w, &mut y, self.core.threads);
            return Ok(y);
        }
        if let Some(w) = self.ql(name) {
            if w.in_features() != cols {
                return Err(format!(
                    "linear {name}: input width {cols} != {}",
                    w.in_features()
                ));
            }
            return w
                .matmul_batch_f32(x, rows, self.core.threads)
                .ok_or_else(|| {
                    format!("linear {name}: batched CPU projections require F32 weights")
                });
        }
        if name == "lm_head.weight" {
            if let Some(w) = self.embedding_f16() {
                if w.cols != cols {
                    return Err(format!("linear {name}: input width {cols} != {}", w.cols));
                }
                let mut y = vec![0.0; rows * w.rows];
                matmul_f16_batch(x, w, &mut y, self.core.threads);
                return Ok(y);
            }
        }
        Err(format!("missing linear weight `{name}`"))
    }

    /// Layer-major execution shared by prompt and cross-request rows. Return
    /// all hidden rows so callers can choose which logits to compute.
    fn forward_cpu_rows(state: &mut CpuRows<'_, '_>, ids: &[u32]) -> Result<Vec<f32>, String> {
        let rows = ids.len();
        let core = Arc::clone(&state.model(0).core);
        let hidden = core.config.hidden_size;
        let eps = core.config.rms_norm_eps;
        // Image rows replace the token embedding and add deepstack taps after
        // the first layers, exactly like the per-token forward. Decode lanes
        // never carry image tokens (batched decode is gated off for them).
        let prompt = state.model(0).visual_prompt.clone();
        let row_taps: Vec<Option<&[Vec<f32>]>> = (0..rows)
            .map(|row| {
                let pos = state.position(row);
                prompt.as_ref().and_then(|p| p.image_deepstack(pos))
            })
            .collect();
        let any_taps = row_taps.iter().any(Option::is_some);
        let mut x = Vec::with_capacity(rows * hidden);
        for (row, &id) in ids.iter().enumerate() {
            let pos = state.position(row);
            let embedding = match prompt.as_ref().and_then(|p| p.image(pos)) {
                Some((emb, _, _)) => emb.to_vec(),
                None => state.model(0).embedding_row(id)?,
            };
            if embedding.len() != hidden {
                return Err("embedding width does not match hidden size".into());
            }
            x.extend(embedding);
        }
        let normalize = |x: &[f32], weights: &[f32]| -> Vec<f32> {
            x.chunks_exact(hidden)
                .flat_map(|row| Self::rms_norm(row, weights, eps))
                .collect()
        };
        fn row(data: &[f32], i: usize, rows: usize) -> &[f32] {
            let width = data.len() / rows;
            &data[i * width..(i + 1) * width]
        }
        let mut full_idx = 0;
        let mut linear_idx = 0;
        for layer in 0..core.config.num_layers {
            let w = state.model(0);
            let xn = normalize(
                &x,
                w.vec(&format!("layers.{layer}.input_layernorm.weight"))?,
            );
            let mut attn = Vec::with_capacity(rows * hidden);
            let (output, projection) = if core.config.is_full_layer(layer) {
                let base = format!("layers.{layer}.self_attn");
                let qp = w.project_batch(&xn, rows, &format!("{base}.q_proj"))?;
                let kp = w.project_batch(&xn, rows, &format!("{base}.k_proj"))?;
                let vp = w.project_batch(&xn, rows, &format!("{base}.v_proj"))?;
                for i in 0..rows {
                    let pos = state.position(i);
                    attn.extend(state.model(i).full_attention_row(
                        &format!("layers.{layer}"),
                        full_idx,
                        pos,
                        [row(&qp, i, rows), row(&kp, i, rows), row(&vp, i, rows)],
                    )?);
                }
                full_idx += 1;
                (
                    state
                        .model(0)
                        .project_batch(&attn, rows, &format!("{base}.o_proj"))?,
                    "o_proj",
                )
            } else {
                let base = format!("layers.{layer}.linear_attn");
                let qkv = w.project_batch(&xn, rows, &format!("{base}.in_proj_qkv"))?;
                let z = w.project_batch(&xn, rows, &format!("{base}.in_proj_z"))?;
                let b = w.project_batch(&xn, rows, &format!("{base}.in_proj_b"))?;
                let a = w.project_batch(&xn, rows, &format!("{base}.in_proj_a"))?;
                for i in 0..rows {
                    attn.extend(state.model(i).linear_attention_row(
                        layer,
                        linear_idx,
                        [
                            row(&qkv, i, rows),
                            row(&z, i, rows),
                            row(&b, i, rows),
                            row(&a, i, rows),
                        ],
                    )?);
                }
                linear_idx += 1;
                (
                    state
                        .model(0)
                        .project_batch(&attn, rows, &format!("{base}.out_proj"))?,
                    "out_proj",
                )
            };
            let w = state.model(0);
            w.check_hidden_width(layer, projection, output.len() / rows)?;
            for (dst, src) in x.iter_mut().zip(output) {
                *dst += src;
            }

            let xn = normalize(
                &x,
                w.vec(&format!("layers.{layer}.post_attention_layernorm.weight"))?,
            );
            let base = format!("layers.{layer}.mlp");
            let gate = w.project_batch(&xn, rows, &format!("{base}.gate_proj"))?;
            let up = w.project_batch(&xn, rows, &format!("{base}.up_proj"))?;
            let act = Self::swiglu(layer, gate, &up)?;
            let down = w.project_batch(&act, rows, &format!("{base}.down_proj"))?;
            w.check_hidden_width(layer, "down_proj", down.len() / rows)?;
            for (dst, src) in x.iter_mut().zip(down) {
                *dst += src;
            }
            if any_taps {
                for (row, taps) in row_taps.iter().enumerate() {
                    if let Some(tap) = taps.as_ref().and_then(|t| t.get(layer)) {
                        let base = row * hidden;
                        for (dst, &src) in x[base..base + hidden].iter_mut().zip(tap) {
                            *dst += src;
                        }
                    }
                }
            }
        }
        Ok(x)
    }

    fn forward_cpu_chunk(&mut self, ids: &[u32], need_logits: bool) -> Result<Vec<f32>, String> {
        let hidden = self.core.config.hidden_size;
        let x = Self::forward_cpu_rows(&mut CpuRows::Prompt(self), ids)?;
        self.position += ids.len();
        if need_logits {
            self.output_logits(&x[x.len() - hidden..])
        } else {
            Ok(Vec::new())
        }
    }

    pub(super) fn supports_decode_batch(&self) -> bool {
        // The MTP draft cache and image rows are advanced by the per-token
        // forward only; batched decode lanes would skip them.
        if self.core.mtp_layers != 0 || self.visual_prompt.is_some() {
            return false;
        }
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            return gpu.supports_decode_batch();
        }
        self.core.cpu_f32_projections
    }

    pub(super) fn advance_decode_batch(
        lanes: &mut [&mut Self],
        ids: &[u32],
    ) -> Result<Vec<Vec<f32>>, String> {
        if lanes.len() < 2 || lanes.len() != ids.len() {
            return Err("invalid decode batch size".into());
        }
        if lanes.iter().any(|lane| {
            !Arc::ptr_eq(&lanes[0].core, &lane.core) || lane.position >= lane.context_size()
        }) {
            return Err("decode batch has mismatched weights or exceeded context".into());
        }
        #[cfg(feature = "gpu")]
        if lanes[0].gpu.is_some() {
            let mut runners = lanes
                .iter_mut()
                .map(|lane| lane.gpu.as_mut().ok_or("incompatible GPU decode lane"))
                .collect::<Result<Vec<_>, _>>()?;
            GpuRunner::advance_decode_batch(&mut runners, ids)?;
            for lane in lanes {
                lane.position += 1;
            }
            return Ok(vec![Vec::new(); ids.len()]);
        }

        let x = Self::forward_cpu_rows(&mut CpuRows::Decode(lanes), ids)?;
        let model = &*lanes[0];
        let cfg = &model.core.config;
        let weights = model.vec("norm.weight")?;
        let xf: Vec<_> = x
            .chunks_exact(cfg.hidden_size)
            .flat_map(|row| Self::rms_norm(row, weights, cfg.rms_norm_eps))
            .collect();
        let logits = model.project_batch(&xf, ids.len(), "lm_head.weight")?;
        let vocab = cfg.vocab_size;
        if vocab == 0 || logits.len() != ids.len() * vocab {
            return Err("unexpected batched lm_head shape".into());
        }
        for lane in lanes {
            lane.position += 1;
        }
        Ok(logits.chunks_exact(vocab).map(<[_]>::to_vec).collect())
    }

    /// Full forward for the last-`input_ids` span: always computes the
    /// final logits for the last token (host-sampling path and tests).
    #[cfg(test)]
    pub fn forward(&mut self, input_ids: &[u32]) -> Result<Vec<f32>, String> {
        self.forward_prefill(input_ids, true)
    }

    /// Prefill forward. `need_logits` is false for prompt chunks whose logits
    /// will not be consumed (only the final prompt token's logits drive the
    /// first decode sample), which skips the final norm and `lm_head` for the
    /// whole chunk — the single biggest prefill saving. Returns the last
    /// token's logits when `need_logits` is true, otherwise an empty vector.
    pub fn forward_prefill(
        &mut self,
        input_ids: &[u32],
        need_logits: bool,
    ) -> Result<Vec<f32>, String> {
        if input_ids.len() > self.core.context_size.saturating_sub(self.position) {
            return Err(format!(
                "context size exceeded: position {} + {} input tokens > context {}",
                self.position,
                input_ids.len(),
                self.core.context_size
            ));
        }
        #[cfg(feature = "gpu")]
        if let Some(g) = &mut self.gpu {
            let logits = g.forward_with_need(input_ids, need_logits)?;
            self.position = g.position();
            return Ok(logits);
        }
        if input_ids.is_empty() {
            return Ok(if need_logits {
                vec![0.0f32; self.core.config.vocab_size]
            } else {
                Vec::new()
            });
        }
        // Bound the temporary projections even when called outside the engine.
        const MAX_BATCH_ROWS: usize = 32;
        if self.core.cpu_batch_prefill && input_ids.len() > 1 {
            let mut logits = Vec::new();
            let chunks = input_ids.len().div_ceil(MAX_BATCH_ROWS);
            for (i, ids) in input_ids.chunks(MAX_BATCH_ROWS).enumerate() {
                let want = need_logits && i + 1 == chunks;
                logits = if ids.len() == 1 {
                    self.forward_token(ids[0], want)?.unwrap_or_default()
                } else {
                    self.forward_cpu_chunk(ids, want)?
                };
            }
            return Ok(logits);
        }
        let last = input_ids.len() - 1;
        let mut logits = Vec::new();
        for (i, &t) in input_ids.iter().enumerate() {
            if let Some(l) = self.forward_token(t, need_logits && i == last)? {
                logits = l;
            }
        }
        Ok(logits)
    }

    /// Advance the device forward without copying logits to the host. The
    /// resulting logits stay on device for `sample_device`. `need_logits`
    /// mirrors `forward_prefill`.
    #[cfg(feature = "gpu")]
    fn forward_device(&mut self, input_ids: &[u32], need_logits: bool) -> Result<(), String> {
        if input_ids.len() > self.core.context_size.saturating_sub(self.position) {
            return Err(format!(
                "context size exceeded: position {} + {} input tokens > context {}",
                self.position,
                input_ids.len(),
                self.core.context_size
            ));
        }
        let g = self
            .gpu
            .as_mut()
            .ok_or("device forward requested but no GPU backend is active")?;
        g.forward_logits(input_ids, need_logits)?;
        self.position = g.position();
        Ok(())
    }

    #[cfg(all(test, feature = "gpu-cuda"))]
    pub(crate) fn cuda_runner_for_test(&mut self) -> &mut GpuRunner {
        self.gpu.as_mut().expect("test requires CUDA decoder")
    }

    /// Finish queued device prefill before recording its time. No logits or
    /// cache tensors are copied to the host.
    pub(crate) fn synchronize_device(&self) -> Result<(), String> {
        #[cfg(feature = "gpu")]
        if let Some(g) = &self.gpu {
            return g.synchronize();
        }
        Ok(())
    }

    /// Sample from the most recent device forward. `history` is the generated
    /// token ids (used by penalties); `u` is one uniform from the request RNG.
    #[cfg(feature = "gpu")]
    pub fn sample_device(
        &self,
        spec: &SampleSpec,
        history: &[u32],
        u: f32,
    ) -> Result<DeviceSample, String> {
        let g = self
            .gpu
            .as_ref()
            .ok_or_else(|| "device sample requested but no GPU backend is active".to_string())?;
        g.sample(spec, history, u)
    }
}

fn advance_qwen_decode_batch(
    models: &mut [&mut dyn Decoder],
    ids: &[u32],
) -> Result<Vec<Vec<f32>>, String> {
    let mut lanes = models
        .iter_mut()
        .map(|model| {
            (*model as &mut dyn std::any::Any)
                .downcast_mut::<Qwen35>()
                .ok_or_else(|| "incompatible decode batch".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    Qwen35::advance_decode_batch(&mut lanes, ids)
}

impl Decoder for Qwen35 {
    fn decode_batch_fn(&self) -> Option<crate::model::DecodeBatchFn> {
        self.supports_decode_batch()
            .then_some(advance_qwen_decode_batch)
    }

    fn spawn(&self) -> Model {
        Box::new(Qwen35::spawn(self))
    }

    fn context_size(&self) -> usize {
        Qwen35::context_size(self)
    }

    fn reset(&mut self) {
        Qwen35::reset(self);
    }

    fn snapshot(&self) -> Snapshot {
        Box::new(Qwen35::snapshot(self))
    }

    fn restore(&mut self, snapshot: &Snapshot) -> Result<(), String> {
        let state = snapshot
            .downcast_ref::<ModelState>()
            .ok_or_else(|| "invalid snapshot for Qwen3.5 decoder".to_owned())?;
        Qwen35::restore(self, state);
        Ok(())
    }

    #[cfg(feature = "gpu-cuda")]
    fn enable_kv_replay(&mut self) -> bool {
        self.gpu.as_mut().is_some_and(GpuRunner::enable_kv_replay)
    }

    #[cfg(feature = "gpu-cuda")]
    fn release_paged_kv(&mut self) {
        if self.gpu.as_mut().is_some_and(GpuRunner::release_paged_kv) {
            self.position = 0;
            self.visual_prompt = None;
        }
    }

    #[cfg(feature = "gpu-cuda")]
    fn offload_to_ram(
        &self,
        budget: &Arc<crate::kv_ram::Budget>,
    ) -> Result<Option<Snapshot>, String> {
        let Some(gpu) = &self.gpu else {
            return Ok(None);
        };
        Ok(gpu
            .offload_to_ram(budget)?
            .map(|image| Box::new((image, self.visual_prompt.clone())) as Snapshot))
    }

    #[cfg(feature = "gpu-cuda")]
    fn restore_from_ram(&mut self, snapshot: &Snapshot) -> Result<(), String> {
        let (image, visual_prompt) = snapshot
            .downcast_ref::<(crate::gpu::RamSnapshot, Option<Arc<crate::vision::Prompt>>)>()
            .ok_or("invalid pinned Qwen3.5 snapshot")?;
        let gpu = self.gpu.as_mut().ok_or("pinned KV restore requires GPU")?;
        gpu.restore_from_ram(image)?;
        self.position = gpu.position();
        self.set_visual_prompt(visual_prompt.clone());
        Ok(())
    }

    #[cfg(feature = "gpu-cuda")]
    fn export_disk_kv(&self, position: usize) -> Result<crate::kv_disk::State, String> {
        self.gpu
            .as_ref()
            .ok_or("KV SSD requires CUDA")?
            .export_disk_kv(position)
    }

    #[cfg(feature = "gpu-cuda")]
    fn import_disk_kv(
        &mut self,
        position: usize,
        state: &crate::kv_disk::State,
    ) -> Result<(), String> {
        self.gpu
            .as_mut()
            .ok_or("KV SSD requires CUDA")?
            .import_disk_kv(position, state)?;
        self.position = position;
        self.visual_prompt = None;
        Ok(())
    }

    fn advance(&mut self, ids: &[u32], need_logits: bool) -> Result<Vec<f32>, String> {
        #[cfg(feature = "gpu")]
        if self.samples_on_device() {
            self.forward_device(ids, need_logits)?;
            return Ok(Vec::new());
        }
        self.forward_prefill(ids, need_logits)
    }

    fn synchronize(&self) -> Result<(), String> {
        self.synchronize_device()
    }

    #[cfg(feature = "gpu")]
    fn samples_on_device(&self) -> bool {
        self.gpu.is_some()
    }

    #[cfg(all(feature = "gpu", feature = "grammar"))]
    fn read_device_logits(&self) -> Result<Vec<f32>, String> {
        self.gpu
            .as_ref()
            .ok_or("no GPU backend is active")?
            .read_logits()
    }

    #[cfg(feature = "gpu")]
    fn sample_device(
        &self,
        spec: &SampleSpec,
        history: &[u32],
        u: f32,
    ) -> Result<DeviceSample, String> {
        Qwen35::sample_device(self, spec, history, u)
    }

    fn chat_format(&self) -> Option<ChatFormat> {
        Some(ChatFormat::Qwen35)
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.core.config.eos_token_ids
    }

    fn prepare_visual_prompt(
        &mut self,
        sections: Vec<Vec<u32>>,
        images: &[String],
        markers: &[u32],
        deadline: Option<std::time::Instant>,
    ) -> Result<Vec<u32>, String> {
        Qwen35::prepare_visual_prompt(self, sections, images, markers, deadline)
    }

    #[cfg(feature = "gpu")]
    fn configure_external_draft(&mut self, limit: usize) {
        if let Some(gpu) = &mut self.gpu {
            gpu.configure_external_draft(limit);
        }
    }

    fn draft_argmax(&self, logits: &[f32]) -> Result<u32, String> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            return gpu.draft_argmax();
        }
        if logits.is_empty() {
            return Err("draft decoder did not return logits".into());
        }
        Ok(crate::engine::argmax(logits))
    }

    #[cfg(feature = "gpu")]
    fn begin_mtp_verification(
        &mut self,
        token: u32,
        proposals: &std::collections::VecDeque<u32>,
        external_proposals: bool,
    ) -> Result<bool, String> {
        let Some(gpu) = &mut self.gpu else {
            return Ok(false);
        };
        let started = gpu.begin_speculative_verification(token, proposals, external_proposals)?;
        self.position = gpu.position();
        Ok(started)
    }

    #[cfg(feature = "gpu-cuda")]
    fn disable_packed_mtp_for_concurrency(&mut self) {
        if let Some(gpu) = &mut self.gpu {
            gpu.disable_packed_mtp_for_concurrency();
        }
    }

    #[cfg(feature = "gpu")]
    fn adaptive_mtp_limit(&self) -> Option<usize> {
        self.gpu.as_ref()?.adaptive_mtp_limit()
    }

    #[cfg(feature = "gpu")]
    fn begin_mtp_profile(&mut self) {
        if let Some(gpu) = &mut self.gpu {
            gpu.begin_mtp_profile();
        }
    }

    #[cfg(feature = "gpu")]
    fn proposal_confidence(&mut self) -> Result<Vec<f32>, String> {
        self.gpu
            .as_mut()
            .map_or(Ok(Vec::new()), |gpu| gpu.proposal_confidence())
    }

    #[cfg(feature = "gpu")]
    fn finish_mtp_verification(&mut self) -> Result<(), String> {
        if let Some(gpu) = &mut self.gpu {
            gpu.discard_unverified_suffix()?;
            gpu.report_mtp_profile();
        }
        Ok(())
    }

    fn draft_mtp(
        &mut self,
        token: u32,
        remaining: usize,
        deadline: std::time::Instant,
        keep_drafting: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<std::collections::VecDeque<u32>, String> {
        Qwen35::draft_mtp(self, token, remaining, deadline, keep_drafting)
    }
}

#[cfg(test)]
impl Qwen35 {
    /// Build a CPU-forward model from the same plain tensors as the device
    /// fixture in `gpu.rs`, so the two forwards can be compared numerically.
    #[cfg(feature = "gpu")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_plain_parts(
        config: Qwen35Config,
        weights: HashMap<String, Matrix>,
        vectors: HashMap<String, Vec<f32>>,
        context_size: usize,
        threads: usize,
        rope_cos: Vec<f32>,
        rope_sin: Vec<f32>,
        rope_half: usize,
    ) -> Qwen35 {
        validate_model_config(&config).expect("parity test config must be valid");
        let rotary = (config.head_dim as f32 * config.partial_rotary_factor) as usize;
        let inv: Vec<f32> = (0..rotary / 2)
            .map(|d| 1.0 / config.rope_theta.powf(2.0 * d as f32 / rotary as f32))
            .collect();
        let (_, _, _, full_states, linear_states) =
            build_tables_and_states(&config, &inv, context_size, true, false);
        let core = Arc::new(ModelCore {
            cpu_batch_prefill: true,
            cpu_f32_projections: true,
            config,
            prefix: String::new(),
            weights,
            embeddings_f16: HashMap::new(),
            linears: HashMap::new(),
            vectors,
            threads,
            context_size,
            rope_cos,
            rope_sin,
            rope_half,
            full_template: full_states.clone(),
            linear_template: linear_states.clone(),
            mtp_layers: 0,
            draft_tokens: 0,
            mrope_section: [11, 11, 10],
            vision: None,
        });
        Qwen35 {
            core,
            position: 0,
            full_states,
            linear_states,
            mtp_hidden: Vec::new(),
            visual_prompt: None,
            mat_scratch: Mutex::new(Vec::new()),
            gpu: None,
        }
    }

    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn with_test_gpu(gpu: GpuRunner, context: usize) -> Qwen35 {
        let mut model = Self::tiny();
        Arc::get_mut(&mut model.core).unwrap().context_size = context;
        model.gpu = Some(gpu);
        model
    }

    /// Deterministic tiny full-attention model used by HTTP/engine tests.
    /// It needs no EXL3 files: all weights are small synthetic matrices.
    pub(crate) fn tiny() -> Qwen35 {
        fn mat(rows: usize, cols: usize, seed: usize) -> Matrix {
            let data = (0..rows * cols)
                .map(|i| (((i + seed * 17) as f32) * 0.031).sin() * 0.2)
                .collect();
            Matrix::from_vec(rows, cols, data)
        }

        let context_size = 64usize;
        let config = Qwen35Config {
            num_layers: 1,
            hidden_size: 4,
            vocab_size: 261,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 4,
            layer_types: vec!["full_attention".into()],
            full_attention_interval: 4,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 4,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_value_head_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 1e4,
            partial_rotary_factor: 0.5,
            rope_scaling: (1.0, 1.0),
            eos_token_ids: Vec::new(),
            enable_thinking: None,
        };

        let mut weights = HashMap::new();
        weights.insert("model.embed_tokens.weight".into(), mat(261, 4, 1));
        weights.insert("model.layers.0.self_attn.q_proj".into(), mat(8, 4, 2));
        weights.insert("model.layers.0.self_attn.k_proj".into(), mat(4, 4, 3));
        weights.insert("model.layers.0.self_attn.v_proj".into(), mat(4, 4, 4));
        weights.insert("model.layers.0.self_attn.o_proj".into(), mat(4, 4, 5));
        weights.insert("model.layers.0.mlp.gate_proj".into(), mat(4, 4, 6));
        weights.insert("model.layers.0.mlp.up_proj".into(), mat(4, 4, 7));
        weights.insert("model.layers.0.mlp.down_proj".into(), mat(4, 4, 8));
        weights.insert("lm_head.weight".into(), mat(261, 4, 9));

        let mut vectors = HashMap::new();
        for name in [
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.self_attn.k_norm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.norm.weight",
        ] {
            vectors.insert(name.into(), vec![0.0f32; 4]);
        }

        let rotary = (config.head_dim as f32 * config.partial_rotary_factor) as usize;
        let rope_half = rotary / 2;
        let mut rope_cos = vec![0.0f32; context_size * rope_half];
        let mut rope_sin = vec![0.0f32; context_size * rope_half];
        for pos in 0..context_size {
            for d in 0..rope_half {
                let freq = 1.0 / config.rope_theta.powf(2.0 * d as f32 / rotary as f32);
                let (s, c) = (pos as f32 * freq).sin_cos();
                rope_cos[pos * rope_half + d] = c;
                rope_sin[pos * rope_half + d] = s;
            }
        }

        let full_states = vec![FullAttnState {
            k: vec![0u16; context_size * 4],
            v: vec![0u16; context_size * 4],
        }];
        let core = Arc::new(ModelCore {
            cpu_batch_prefill: true,
            cpu_f32_projections: true,
            config,
            prefix: "model.".into(),
            weights,
            embeddings_f16: HashMap::new(),
            linears: HashMap::new(),
            vectors,
            threads: 1,
            context_size,
            rope_cos,
            rope_sin,
            rope_half,
            full_template: full_states.clone(),
            linear_template: Vec::new(),
            mtp_layers: 0,
            draft_tokens: 0,
            mrope_section: [11, 11, 10],
            vision: None,
        });
        Qwen35 {
            core,
            position: 0,
            full_states,
            linear_states: Vec::new(),
            mtp_hidden: Vec::new(),
            visual_prompt: None,
            mat_scratch: Mutex::new(Vec::new()),
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_BASELINE_MODEL, MATCHED_SERVING_JSON and MATCHED_SERVING_PROBE_OUTPUT"]
    fn cuda_real_serving_divergence_probe() {
        let path = std::env::var("EXLLAMA_BASELINE_MODEL").expect("EXLLAMA_BASELINE_MODEL");
        let source = std::env::var_os("MATCHED_SERVING_JSON").expect("MATCHED_SERVING_JSON");
        let output =
            std::env::var_os("MATCHED_SERVING_PROBE_OUTPUT").expect("MATCHED_SERVING_PROBE_OUTPUT");
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(source).unwrap()).unwrap();
        let result_index: usize = std::env::var("MATCHED_SERVING_RESULT_INDEX")
            .map(|value| {
                value
                    .parse()
                    .expect("MATCHED_SERVING_RESULT_INDEX must be an integer")
            })
            .unwrap_or(0);
        let prompt_index: usize = std::env::var("MATCHED_PROMPT_INDEX")
            .map(|value| {
                value
                    .parse()
                    .expect("MATCHED_PROMPT_INDEX must be an integer")
            })
            .unwrap_or(1);
        let target: usize = std::env::var("MATCHED_PROBE_TARGET")
            .map(|value| {
                value
                    .parse()
                    .expect("MATCHED_PROBE_TARGET must be an integer")
            })
            .unwrap_or(37);
        let result = fixture["results"]
            .get(result_index)
            .unwrap_or_else(|| panic!("serving result index {result_index} is out of range"));
        let ids: Vec<u32> = result["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| u32::try_from(x.as_u64().unwrap()).unwrap())
            .collect();
        assert!(ids.len() > target);
        let tokenizer = crate::tokenizer::Tokenizer::load(
            &std::path::Path::new(&path)
                .join("tokenizer.json")
                .to_string_lossy(),
        )
        .unwrap();
        let prompts = [
            "List the integers from one to one hundred, spelled out in English, with a comma between them.",
            "Explain how a bicycle works, describing the roles of its components.",
            "Describe the history of lighthouses and how their design changed.",
        ];
        let content = prompts
            .get(prompt_index)
            .unwrap_or_else(|| panic!("prompt index {prompt_index} is out of range"));
        let rendered = crate::chat::ChatFormat::Qwen35.render(
            vec![crate::chat::Message {
                role: "user".into(),
                content: (*content).into(),
                ..Default::default()
            }],
            None,
            false,
        );
        let prompt = tokenizer.encode(&rendered).unwrap();
        assert_eq!(
            result["usage"]["prompt_tokens"].as_u64(),
            Some(prompt.len() as u64),
            "prompt token count mismatch"
        );
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let loaded = crate::model::load_with_kv(
            &path,
            1024,
            4,
            "f32",
            crate::model::GpuWeightMode::Packed,
            crate::kv_cache_quant::Mode::Fp16,
            None,
            false,
            None,
            crate::vision::Mode::Off,
            None,
            true,
        )
        .unwrap();
        let any: Box<dyn std::any::Any + Send> = loaded.decoder;
        let mut model = any
            .downcast::<Qwen35>()
            .unwrap_or_else(|_| panic!("expected Qwen3.5"));
        // Match the serving device-sampling path. In particular, do not force
        // a host logits readback after intermediate tokens: the server samples
        // on device and performs its own small logprob transfer each step.
        let replay_history = std::env::var("MATCHED_PROBE_REPLAY").as_deref() == Ok("1");
        let device_sampling = replay_history
            || std::env::var("MATCHED_PROBE_DEVICE_SAMPLING")
                .map(|value| value != "0")
                .unwrap_or(true);
        let spec = SampleSpec {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            top_n: 5,
        };
        let trace_target = std::env::var("MATCHED_PROBE_TRACE").as_deref() == Ok("1");
        assert!(
            !trace_target || target > 0,
            "traced divergence target must be greater than zero"
        );
        let stage_layer: usize = std::env::var("MATCHED_STAGE_LAYER")
            .unwrap_or_else(|_| "0".into())
            .parse()
            .expect("MATCHED_STAGE_LAYER must be an integer");
        let take_trace = |model: &mut Qwen35| {
            let trace = model
                .gpu
                .as_mut()
                .unwrap()
                .take_layer_trace_for_test()
                .unwrap();
            let (layers, stages): (Vec<_>, Vec<_>) = trace
                .into_iter()
                .partition(|(label, _)| matches!(*label, "embedding" | "block output"));
            (layers, stages)
        };
        let mut sampled = None;
        let mut trace_output = None;
        if replay_history {
            // The serving repeats use one process for a warm-up and prompts
            // 0,1,2. Recreate that request history with the fixture's exact
            // IDs so the target prompt starts from the same prior-request
            // state, including the effect of any earlier token divergence.
            let replay_request = |model: &mut Qwen35,
                                  request_prompt: &[u32],
                                  request_ids: &[u32],
                                  samples: usize,
                                  trace: bool| {
                model.reset();
                for (i, chunk) in request_prompt.chunks(32).enumerate() {
                    model
                        .forward_device(chunk, (i + 1) * 32 >= request_prompt.len())
                        .unwrap();
                }
                let mut last = model.sample_device(&spec, &request_ids[..0], 0.0).unwrap();
                let mut trace_output = None;
                for index in 0..samples - 1 {
                    let trace_last = trace && index + 2 == samples;
                    if trace_last {
                        model
                            .gpu
                            .as_mut()
                            .unwrap()
                            .begin_layer_trace_for_test(stage_layer);
                    }
                    model.forward_device(&[request_ids[index]], true).unwrap();
                    last = model
                        .sample_device(&spec, &request_ids[..=index], 0.0)
                        .unwrap();
                    // Read back the trace only after sampling the target token;
                    // an earlier host readback can perturb the numerical path.
                    if trace_last {
                        trace_output = Some(take_trace(model));
                    }
                }
                (last, trace_output)
            };
            let request_ids = |value: &serde_json::Value| {
                value["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| u32::try_from(x.as_u64().unwrap()).unwrap())
                    .collect::<Vec<_>>()
            };
            let warm_ids = request_ids(&fixture["warm"]);
            let warm_prompt = tokenizer
                .encode("Name twelve animals in a comma-separated list.")
                .unwrap();
            let _ = replay_request(&mut model, &warm_prompt, &warm_ids, warm_ids.len(), false);
            for prior in 0..prompt_index {
                let prior_prompt = tokenizer.encode(prompts[prior]).unwrap();
                let prior_ids = request_ids(&fixture["results"][prior]);
                let _ = replay_request(
                    &mut model,
                    &prior_prompt,
                    &prior_ids,
                    prior_ids.len(),
                    false,
                );
            }
            let (sample, trace) =
                replay_request(&mut model, &prompt, &ids, target + 1, trace_target);
            sampled = Some(sample);
            trace_output = trace;
        } else {
            for (i, chunk) in prompt.chunks(32).enumerate() {
                model
                    .forward_device(chunk, (i + 1) * 32 >= prompt.len())
                    .unwrap();
            }
            if device_sampling {
                sampled = Some(model.sample_device(&spec, &ids[..0], 0.0).unwrap());
            }
            for (index, &id) in ids[..target].iter().enumerate() {
                let trace_last = trace_target && index + 1 == target;
                if trace_last {
                    model
                        .gpu
                        .as_mut()
                        .unwrap()
                        .begin_layer_trace_for_test(stage_layer);
                }
                model.forward_device(&[id], true).unwrap();
                if device_sampling {
                    sampled = Some(model.sample_device(&spec, &ids[..=index], 0.0).unwrap());
                }
                if trace_last {
                    trace_output = Some(take_trace(&mut model));
                }
            }
        }
        let logits = model.gpu.as_ref().unwrap().read_logits().unwrap();
        if let Some(sample) = &sampled {
            eprintln!(
                "SERVING_PROBE_DEVICE sample_token={} logprob={} top={:?}",
                sample.token, sample.logprob, sample.top
            );
        }
        let mut top: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(index, value)| (index, *value))
            .collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        eprintln!(
            "SERVING_PROBE target={target} prompt={} result={result_index} prompt_index={prompt_index} top={:?}",
            prompt.len(),
            &top[..5]
        );
        std::fs::write(
            output,
            serde_json::to_vec(&serde_json::json!({
                "prompt": prompt,
                "continuation": &ids[..target],
                "target": target,
                "result_index": result_index,
                "prompt_index": prompt_index,
                "sampled_token": sampled.as_ref().map(|sample| sample.token),
                "sampled_logprob": sampled.as_ref().map(|sample| sample.logprob),
                "sampled_top": sampled.as_ref().map(|sample| sample.top.clone()),
                "logits": logits,
                "trace_target": trace_target,
                "stage_layer": stage_layer,
                "layer_trace": trace_output.as_ref().map(|trace| &trace.0),
                "stage_trace": trace_output.as_ref().map(|trace| &trace.1),
            }))
            .unwrap(),
        )
        .unwrap();
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_BASELINE_MODEL and MATCHED_PROJECTION_ORACLE; exclusive CUDA device"]
    fn cuda_real_qkv_projection_matches_upstream() {
        let path = std::env::var("EXLLAMA_BASELINE_MODEL").expect("EXLLAMA_BASELINE_MODEL");
        let oracle = std::env::var("MATCHED_PROJECTION_ORACLE").expect("MATCHED_PROJECTION_ORACLE");
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(oracle).unwrap()).unwrap();
        let vector = |key: &str| -> Vec<f32> {
            fixture[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        let input = vector("input");
        let expected_f16 = vector("output");
        let expected_f32 = fixture.get("output_f32").map(|_| vector("output_f32"));
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let loaded = crate::model::load_with_kv(
            &path,
            1024,
            4,
            "f32",
            crate::model::GpuWeightMode::Packed,
            crate::kv_cache_quant::Mode::Fp16,
            None,
            false,
            None,
            crate::vision::Mode::Off,
            None,
            true,
        )
        .unwrap();
        let any: Box<dyn std::any::Any + Send> = loaded.decoder;
        let model = any
            .downcast::<Qwen35>()
            .unwrap_or_else(|_| panic!("expected Qwen3.5"));
        let repeats: usize = std::env::var("MATCHED_PROJECTION_REPEATS")
            .unwrap_or_else(|_| "1".into())
            .parse()
            .expect("MATCHED_PROJECTION_REPEATS must be an integer");
        assert!((1..=1000).contains(&repeats));
        let mut outputs = Vec::new();
        let mut repeat_stats = Vec::new();
        for dtype in [candle_core::DType::F16, candle_core::DType::F32] {
            let actual = model
                .gpu
                .as_ref()
                .unwrap()
                .projection_for_test("layers.0.linear_attn.in_proj_qkv", &input, dtype)
                .unwrap();
            let expected = if dtype == candle_core::DType::F32 {
                expected_f32.as_ref().unwrap_or(&expected_f16)
            } else {
                &expected_f16
            };
            assert_eq!(actual.len(), expected.len());
            let mut max = 0f64;
            let mut sum = 0f64;
            for (a, b) in actual.iter().zip(expected) {
                let d = f64::from(*a - *b);
                max = max.max(d.abs());
                sum += d * d;
            }
            eprintln!(
                "MATCHED_QKV dtype={dtype:?} n={} max={max:.9} rms={:.9}",
                actual.len(),
                (sum / actual.len() as f64).sqrt()
            );
            let tolerance = if std::env::var("EXLLAMA_UPSTREAM_FP32_GEMV").as_deref() == Ok("1")
                && expected_f32.is_some()
            {
                if dtype == candle_core::DType::F16 {
                    0.01
                } else {
                    0.0001
                }
            } else {
                0.25
            };
            assert!(max < tolerance, "QKV projection max delta {max}");
            let mut changed_runs = 0usize;
            let mut changed_values = 0usize;
            let mut repeat_max = 0.0f32;
            for _ in 1..repeats {
                let other = model
                    .gpu
                    .as_ref()
                    .unwrap()
                    .projection_for_test("layers.0.linear_attn.in_proj_qkv", &input, dtype)
                    .unwrap();
                assert_eq!(other.len(), actual.len());
                let mut changed = 0;
                for (&a, &b) in actual.iter().zip(&other) {
                    assert!(
                        a.is_finite() && b.is_finite(),
                        "non-finite projection output"
                    );
                    if a.to_bits() != b.to_bits() {
                        changed += 1;
                        repeat_max = repeat_max.max((a - b).abs());
                    }
                }
                if changed > 0 {
                    changed_runs += 1;
                    changed_values += changed;
                }
            }
            eprintln!("PROJECTION_REPEAT dtype={dtype:?} repeats={repeats} changed_runs={changed_runs} changed_values={changed_values} max_delta={repeat_max}");
            if std::env::var("MATCHED_REQUIRE_DETERMINISM").as_deref() == Ok("1") {
                assert_eq!(changed_runs, 0, "projection is not bit-repeatable");
            }
            repeat_stats.push(serde_json::json!({"dtype":format!("{dtype:?}"), "repeats":repeats,"changed_runs":changed_runs,"changed_values":changed_values,"max_delta":repeat_max}));
            outputs.push(actual);
        }
        if let Some(output) = std::env::var_os("MATCHED_PROJECTION_OUTPUT") {
            std::fs::write(
                output,
                serde_json::to_vec(&serde_json::json!({"f16":outputs[0], "f32":outputs[1], "repeat_stats":repeat_stats}))
                    .unwrap(),
            )
            .unwrap();
        }
    }

    /// Two independent runners, synchronized only at explicit memory snapshots.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_BASELINE_MODEL and MATCHED_MEMORY_OUTPUT; exclusive CUDA device"]
    fn cuda_pair_concurrent_memory_probe() {
        use std::sync::mpsc;
        use std::time::Duration;
        let path = std::env::var("EXLLAMA_BASELINE_MODEL").expect("EXLLAMA_BASELINE_MODEL");
        let output = std::env::var_os("MATCHED_MEMORY_OUTPUT").expect("MATCHED_MEMORY_OUTPUT");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let loaded = crate::model::load_with_kv(
            &path,
            1024,
            4,
            "f32",
            crate::model::GpuWeightMode::Packed,
            crate::kv_cache_quant::Mode::Fp16,
            None,
            false,
            None,
            crate::vision::Mode::Off,
            None,
            true,
        )
        .unwrap();
        let any: Box<dyn std::any::Any + Send> = loaded.decoder;
        let first = any
            .downcast::<Qwen35>()
            .unwrap_or_else(|_| panic!("expected Qwen3.5"));
        let second = first.spawn();
        let device = first.gpu.as_ref().unwrap().device_for_test();
        let mut snapshots = Vec::new();
        let mut last_ids = [Vec::new(), Vec::new()];
        std::thread::scope(|scope| {
            let (sender, receiver) = mpsc::channel();
            let mut releases = Vec::new();
            for (lane, mut model) in [*first, second].into_iter().enumerate() {
                let sender = sender.clone();
                let (resume, wait) = mpsc::channel();
                releases.push(resume);
                scope.spawn(move || {
                    let prompt: Vec<u32> = if lane == 0 {
                        [9419, 11, 1814, 0, 198, 64, 65, 66].repeat(4)
                    } else {
                        [9419, 11, 1814, 0, 198, 64, 65, 67].repeat(4)
                    };
                    let argmax = |x: &[f32]| {
                        x.iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .unwrap()
                            .0 as u32
                    };
                    model.forward_device(&prompt, true).unwrap();
                    let mut ids = Vec::new();
                    ids.push(argmax(&model.gpu.as_ref().unwrap().read_logits().unwrap()));
                    sender.send((lane, 0, ids.clone())).unwrap();
                    wait.recv_timeout(Duration::from_secs(60)).unwrap();
                    for i in 0..128 {
                        model.forward_device(&[prompt[i % 8]], true).unwrap();
                        ids.push(argmax(&model.gpu.as_ref().unwrap().read_logits().unwrap()));
                        if [7, 15, 31, 63, 127].contains(&i) {
                            sender.send((lane, i + 1, ids.clone())).unwrap();
                            wait.recv_timeout(Duration::from_secs(60)).unwrap();
                        }
                    }
                });
            }
            drop(sender);
            for step in [0, 8, 16, 32, 64, 128] {
                for _ in 0..2 {
                    let (lane, got, ids) = receiver
                        .recv_timeout(Duration::from_secs(60))
                        .expect("runner failed or timed out");
                    assert_eq!(step, got);
                    last_ids[lane] = ids;
                }
                snapshots.push(serde_json::json!({"step":step,"result":crate::gpu::GpuRunner::device_memory_snapshot_for_test(&device)}));
                for release in &releases {
                    release.send(()).unwrap();
                }
            }
        });
        std::fs::write(
            output,
            serde_json::to_vec(&serde_json::json!({"ids":last_ids,"memory_snapshots":snapshots}))
                .unwrap(),
        )
        .unwrap();
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_BASELINE_MODEL and EXLLAMA_BASELINE_OUTPUT; exclusive CUDA device"]
    fn cuda_matched_decode_benchmark() {
        let path = std::env::var("EXLLAMA_BASELINE_MODEL").expect("EXLLAMA_BASELINE_MODEL");
        let output = std::env::var("EXLLAMA_BASELINE_OUTPUT").expect("EXLLAMA_BASELINE_OUTPUT");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let recurrent = std::env::var("MATCHED_RECURRENT_DTYPE").unwrap_or_else(|_| "f16".into());
        assert!(
            matches!(recurrent.as_str(), "f16" | "f32"),
            "invalid MATCHED_RECURRENT_DTYPE"
        );
        let steps: usize = std::env::var("MATCHED_DECODE_STEPS")
            .unwrap_or_else(|_| "64".into())
            .parse()
            .expect("MATCHED_DECODE_STEPS");
        assert!((1..=4096).contains(&steps), "invalid MATCHED_DECODE_STEPS");
        let context = 1024usize.max(steps + 64).next_power_of_two();
        let loaded = crate::model::load_with_kv(
            &path,
            context,
            4,
            "f32",
            crate::model::GpuWeightMode::Packed,
            crate::kv_cache_quant::Mode::Fp16,
            None,
            false,
            None,
            crate::vision::Mode::Off,
            None,
            recurrent == "f16",
        )
        .unwrap();
        let any: Box<dyn std::any::Any + Send> = loaded.decoder;
        let mut model = any
            .downcast::<Qwen35>()
            .unwrap_or_else(|_| panic!("expected Qwen3.5"));
        let prompt: Vec<u32> = [9419, 11, 1814, 0, 198, 64, 65, 66].repeat(4);
        let argmax = |x: &[f32]| -> u32 {
            x.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        };
        let prefill_start = std::time::Instant::now();
        model.forward_device(&prompt, true).unwrap();
        let logits = model.gpu.as_ref().unwrap().read_logits().unwrap();
        let prefill = prefill_start.elapsed().as_secs_f64();
        let probe_index: Option<usize> = std::env::var("MATCHED_LOGITS_INDEX").ok().map(|value| {
            value
                .parse()
                .expect("MATCHED_LOGITS_INDEX must be an integer")
        });
        let mut probe_logits = if probe_index == Some(0) {
            Some(logits.clone())
        } else {
            None
        };
        let trace_index: Option<usize> =
            std::env::var("MATCHED_LAYER_TRACE_INDEX")
                .ok()
                .map(|value| {
                    value
                        .parse()
                        .expect("MATCHED_LAYER_TRACE_INDEX must be an integer")
                });
        assert!(
            trace_index.is_none_or(|i| (1..=steps).contains(&i)),
            "layer trace index must be within decode steps"
        );
        assert!(
            trace_index.is_none() || std::env::var("EXLLAMA_CUDA_GRAPH").as_deref() == Ok("0"),
            "layer trace requires eager mode"
        );
        let inject = if std::env::var("MATCHED_INJECT_MODE").as_deref() == Ok("upstream") {
            assert_eq!(
                std::env::var("EXLLAMA_CUDA_GRAPH").as_deref(),
                Ok("0"),
                "injection requires eager mode"
            );
            let source = std::env::var_os("MATCHED_INJECT_SOURCE").expect("MATCHED_INJECT_SOURCE");
            let fixture: serde_json::Value =
                serde_json::from_slice(&std::fs::read(source).unwrap()).unwrap();
            let layer: usize = std::env::var("MATCHED_INJECT_LAYER")
                .unwrap_or_else(|_| "0".into())
                .parse()
                .unwrap();
            let step: usize = std::env::var("MATCHED_INJECT_INDEX")
                .unwrap_or_else(|_| "6".into())
                .parse()
                .unwrap();
            assert_eq!(fixture["layer_trace_index"].as_u64(), Some(step as u64));
            assert_eq!(
                fixture["recurrent_dtype"].as_str(),
                Some(recurrent.as_str())
            );
            assert_eq!(fixture["prompt"], serde_json::json!(prompt));
            let row = &fixture["layer_trace"][layer + 1];
            assert_eq!(row[0].as_str(), Some("block output"));
            let values: Vec<f32> = row[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            Some((layer, step, values))
        } else {
            None
        };
        let stage_layer: usize = std::env::var("MATCHED_STAGE_LAYER")
            .unwrap_or_else(|_| "0".into())
            .parse()
            .expect("MATCHED_STAGE_LAYER must be an integer");
        let profile = std::env::var("MATCHED_DECODE_PROFILE").as_deref() == Ok("1");
        let event_profile = std::env::var("MATCHED_GPU_EVENT_PROFILE").as_deref() == Ok("1");
        assert!(!(profile && event_profile), "choose one profiler");
        assert!(
            !(profile || event_profile)
                || (trace_index.is_none()
                    && inject.is_none()
                    && std::env::var("EXLLAMA_CUDA_GRAPH").as_deref() == Ok("0")),
            "profile requires untraced eager mode"
        );
        #[cfg(target_os = "windows")]
        let cupti = super::cupti_test::Probe::from_env();
        #[cfg(target_os = "windows")]
        if cupti.is_some() {
            assert!(
                !profile && !event_profile && trace_index.is_none() && inject.is_none(),
                "CUPTI needs untraced decode"
            );
            assert_eq!(
                std::env::var("EXLLAMA_CUDA_GRAPH").as_deref(),
                Ok("0"),
                "CUPTI requires eager decode"
            );
        }
        let memory_profile = std::env::var("MATCHED_GPU_MEMORY_PROFILE").as_deref() == Ok("1");
        let mut memory_snapshots = Vec::new();
        if memory_profile {
            memory_snapshots.push(serde_json::json!({"step":0,"result":model.gpu.as_ref().unwrap().memory_snapshot_for_test()}));
        }
        let mut layer_trace = None;
        let mut stage_trace = None;
        let mut token = argmax(&logits);
        let mut ids = Vec::new();
        let mut step_seconds = Vec::new();
        let start = std::time::Instant::now();
        for i in 0..steps {
            #[cfg(target_os = "windows")]
            if i == 8 {
                if let Some(probe) = &cupti {
                    probe.start();
                }
            }
            if profile && i == 8 {
                model.gpu.as_mut().unwrap().begin_decode_profile_for_test();
            }
            if event_profile && i == 8 {
                model
                    .gpu
                    .as_mut()
                    .unwrap()
                    .begin_decode_event_profile_for_test();
            }
            let step_start = std::time::Instant::now();
            ids.push(token);
            if trace_index == Some(i + 1) {
                model
                    .gpu
                    .as_mut()
                    .unwrap()
                    .begin_layer_trace_for_test(stage_layer);
            }
            if let Some((layer, _, values)) = inject.as_ref().filter(|(_, step, _)| *step == i + 1)
            {
                model
                    .gpu
                    .as_mut()
                    .unwrap()
                    .inject_layer_output_for_test(*layer, values)
                    .unwrap();
            }
            model.forward_device(&[prompt[i % 8]], true).unwrap();
            if trace_index == Some(i + 1) {
                let trace = model
                    .gpu
                    .as_mut()
                    .unwrap()
                    .take_layer_trace_for_test()
                    .unwrap();
                let (layers, stages): (Vec<_>, Vec<_>) = trace
                    .into_iter()
                    .partition(|(label, _)| matches!(*label, "embedding" | "block output"));
                layer_trace = Some(layers);
                stage_trace = Some(stages);
            }
            let logits = model.gpu.as_ref().unwrap().read_logits().unwrap();
            if memory_profile && ((i + 1).is_power_of_two() && i >= 7 || i + 1 == steps) {
                memory_snapshots.push(serde_json::json!({"step":i+1,"result":model.gpu.as_ref().unwrap().memory_snapshot_for_test()}));
            }
            if event_profile && i >= 8 {
                model
                    .gpu
                    .as_mut()
                    .unwrap()
                    .drain_decode_events_for_test()
                    .unwrap();
            }
            if probe_index == Some(i + 1) {
                probe_logits = Some(logits.clone());
            }
            token = argmax(&logits);
            step_seconds.push(step_start.elapsed().as_secs_f64());
            #[cfg(target_os = "windows")]
            if i == 15 {
                if let Some(probe) = &cupti {
                    probe.stop();
                }
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        if std::env::var("MATCHED_MCG_HEAD_TEST_ONLY").as_deref() == Ok("1") {
            let calls = crate::gpu::mcg_head_test_calls();
            assert!(
                calls >= 64,
                "expected candidate output-head dispatch on decode"
            );
            eprintln!("MCG_HEAD_TEST_DISPATCH calls={calls}");
        }
        let decode_profile = if profile {
            model.gpu.as_mut().unwrap().take_decode_profile_for_test()
        } else {
            None
        };
        let decode_event_profile = if event_profile {
            model
                .gpu
                .as_mut()
                .unwrap()
                .take_decode_event_profile_for_test()
        } else {
            None
        };
        std::fs::write(output, serde_json::to_vec(&serde_json::json!({"prompt":prompt,"ids":ids,"prefill_s":prefill,"decode_s":elapsed,"decode_tokens":steps,"step_seconds":step_seconds,"probe_index":probe_index,"probe_logits":probe_logits,"recurrent_dtype":recurrent,"layer_trace_index":trace_index,"layer_trace":layer_trace,"stage_trace":stage_trace,"stage_layer":stage_layer,"decode_profile":decode_profile,"decode_event_profile":decode_event_profile,"memory_snapshots":memory_snapshots})).unwrap()).unwrap();
        eprintln!(
            "MATCHED_DECODE elapsed={elapsed:.6} tok_per_s={:.3}",
            64.0 / elapsed
        );
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_BASELINE_MODEL and EXLLAMA_BASELINE_OUTPUT; exclusive CUDA device"]
    fn cuda_real_eager_decoder_baseline() {
        let path = std::env::var("EXLLAMA_BASELINE_MODEL").expect("EXLLAMA_BASELINE_MODEL");
        let output = std::env::var("EXLLAMA_BASELINE_OUTPUT").expect("EXLLAMA_BASELINE_OUTPUT");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let loaded = crate::model::load_with_kv(
            &path,
            1024,
            4,
            "f32",
            crate::model::GpuWeightMode::Packed,
            crate::kv_cache_quant::Mode::Fp16,
            None,
            false,
            None,
            crate::vision::Mode::Off,
            None,
            true,
        )
        .unwrap();
        let any: Box<dyn std::any::Any + Send> = loaded.decoder;
        let mut model = any
            .downcast::<Qwen35>()
            .unwrap_or_else(|_| panic!("expected Qwen3.5"));
        let prompt = [9419, 11, 1814, 0];
        let continuation = [198, 64, 65, 66];
        model.forward_device(&prompt, true).unwrap();
        let prefill = model.gpu.as_ref().unwrap().read_logits().unwrap();
        let snapshot = model.snapshot();
        let mut logits = Vec::new();
        for id in continuation {
            model.forward_device(&[id], true).unwrap();
            logits.push(model.gpu.as_ref().unwrap().read_logits().unwrap());
        }
        let mut restored = model.spawn();
        restored.restore(&snapshot);
        for (id, expected) in continuation.iter().zip(&logits) {
            restored.forward_device(&[*id], true).unwrap();
            assert_eq!(
                restored.gpu.as_ref().unwrap().read_logits().unwrap(),
                *expected
            );
        }
        let payload = serde_json::json!({"prompt_ids": prompt, "continuation_ids": continuation,
            "prefill_logits": prefill, "continuation_logits": logits});
        std::fs::write(output, serde_json::to_vec(&payload).unwrap()).unwrap();
    }

    #[test]
    fn decoder_baseline_contract() {
        let model: Model = Box::new(tiny_hybrid());
        let prefix = [3, 17, 5, 211, 9];
        let continuation = [6, 8, 11];
        let assert_logits = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            assert!(!a.is_empty());
            for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                assert!(
                    x.is_finite() && y.is_finite() && (x - y).abs() < 1e-4,
                    "logit {i}: {x} != {y}"
                );
            }
        };
        let mut whole = model.spawn();
        let whole_logits = whole.advance(&prefix, true).unwrap();
        let snapshot = whole.snapshot();
        let mut chunked = model.spawn();
        for (i, &id) in prefix.iter().enumerate() {
            let logits = chunked.advance(&[id], true).unwrap();
            if i + 1 == prefix.len() {
                assert_logits(&whole_logits, &logits);
            }
        }
        let mut restored = model.spawn();
        restored.advance(&[41, 42], true).unwrap();
        restored.restore(&snapshot).unwrap();
        for &id in &continuation {
            let expected = whole.advance(&[id], true).unwrap();
            assert_logits(&expected, &chunked.advance(&[id], true).unwrap());
            assert_logits(&expected, &restored.advance(&[id], true).unwrap());
        }
        let mut independent = model.spawn();
        let fresh = independent.advance(&prefix, true).unwrap();
        assert_logits(&whole_logits, &fresh);
        independent.reset();
        assert_logits(&whole_logits, &independent.advance(&prefix, true).unwrap());
    }

    #[test]
    fn dispatches_dense_qwen_layouts_and_rejects_unknown_architectures() {
        use std::{fs, io::Write};

        let dir = crate::testutil::TempDir::new();
        let path = dir.0.to_str().unwrap();
        let config_path = dir.0.join("config.json");
        let load = |path| {
            super::super::load(
                path,
                64,
                1,
                "f32",
                GpuWeightMode::Default,
                None,
                crate::vision::Mode::Off,
            )
        };
        fs::write(
            &config_path,
            r#"{"architectures":["Qwen3_5MoeForCausalLM"]}"#,
        )
        .unwrap();
        assert_eq!(
            load(path).err().unwrap(),
            "unsupported model architecture `Qwen3_5MoeForCausalLM`"
        );
        // A selected pilot must still fail closed until its decoder exists;
        // never route it through the superficially similar Qwen3.5 loader.
        fs::write(
            &config_path,
            r#"{"architectures":["Qwen4MoeForConditionalGeneration"]}"#,
        )
        .unwrap();
        assert_eq!(
            load(path).err().unwrap(),
            "unsupported model architecture `Qwen4MoeForConditionalGeneration`"
        );
        for malformed in [r#"{}"#, r#"{"architectures":["A","B"]}"#] {
            fs::write(&config_path, malformed).unwrap();
            assert!(load(path)
                .err()
                .unwrap()
                .contains("exactly one architecture"));
        }

        fs::write(
            &config_path,
            r#"{"architectures":["Qwen3_5ForCausalLM"],"head_dim":4.5}"#,
        )
        .unwrap();
        assert_eq!(
            load(path).err().unwrap(),
            "config.json `head_dim` must be an unsigned integer"
        );

        let tiny = Qwen35::tiny();
        let text_config = r#"{"num_hidden_layers":1,"hidden_size":4,"vocab_size":261,
            "num_attention_heads":1,"num_key_value_heads":1,"head_dim":4,
            "layer_types":["full_attention"],"eos_token_id":[257,260]}"#;
        let shard = dir.0.join("model.safetensors");
        let mut baseline = None;
        for (arch, wrap, separate_embedding) in [
            ("Qwen3_5ForCausalLM", false, false),
            ("Qwen3_5ForConditionalGeneration", true, false),
            ("Qwen3_5ForConditionalGeneration", true, true),
        ] {
            let dims = if wrap {
                format!(r#""text_config":{text_config}"#)
            } else {
                text_config[1..text_config.len() - 1].to_owned()
            };
            fs::write(
                &config_path,
                format!(r#"{{"architectures":["{arch}"],{dims}}}"#),
            )
            .unwrap();
            let mut entries = Vec::new();
            let mut data = Vec::new();
            let mut add = |name: &str, shape: &str, values: &[f32]| {
                let renamed;
                let keep_flat = separate_embedding && name == "model.embed_tokens.weight";
                let name = if wrap && !keep_flat && name.starts_with("model.") {
                    renamed = name.replacen("model.", "model.language_model.", 1);
                    &renamed
                } else {
                    name
                };
                let start = data.len();
                data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
                let end = data.len();
                entries.push(format!(
                    r#""{name}":{{"dtype":"F32","shape":[{shape}],"data_offsets":[{start},{end}]}}"#
                ));
            };
            for (name, m) in &tiny.core.weights {
                add(name, &format!("{},{}", m.rows, m.cols), &m.data);
            }
            for (name, v) in &tiny.core.vectors {
                add(name, &v.len().to_string(), v);
            }
            let header = format!("{{{}}}", entries.join(","));
            let mut file = fs::File::create(&shard).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes())
                .unwrap();
            file.write_all(header.as_bytes()).unwrap();
            file.write_all(&data).unwrap();
            drop(file);

            let mut loaded = load(if wrap { shard.to_str().unwrap() } else { path }).unwrap();
            assert_eq!(loaded.architecture, arch);
            assert_eq!(loaded.decoder.eos_token_ids(), [257, 260]);
            let logits = loaded.decoder.advance(&[0, 1], true).unwrap();
            assert_eq!(logits.len(), 261);
            if let Some(expected) = &baseline {
                assert_eq!(&logits, expected);
            } else {
                baseline = Some(logits);
            }
        }
    }

    fn tiny_hybrid() -> Qwen35 {
        let mut batched = Qwen35::tiny();
        let core = batched.core_mut();
        core.config.num_layers = 2;
        core.config.layer_types.push("linear_attention".into());
        let norm = "model.layers.1.";
        for (suffix, width) in [
            ("input_layernorm.weight", 4),
            ("post_attention_layernorm.weight", 4),
            ("linear_attn.norm.weight", 4),
            ("linear_attn.conv1d.weight", 48),
            ("linear_attn.A_log", 1),
            ("linear_attn.dt_bias", 1),
        ] {
            core.vectors
                .insert(format!("{norm}{suffix}"), vec![0.1; width]);
        }
        for (suffix, out) in [
            ("linear_attn.in_proj_qkv", 12),
            ("linear_attn.in_proj_z", 4),
            ("linear_attn.in_proj_b", 1),
            ("linear_attn.in_proj_a", 1),
            ("linear_attn.out_proj", 4),
            ("mlp.gate_proj", 4),
            ("mlp.up_proj", 4),
            ("mlp.down_proj", 4),
        ] {
            let values = (0..out * 4)
                .map(|i| (i as f32 * 0.7).sin() * 0.15)
                .collect();
            core.weights
                .insert(format!("{norm}{suffix}"), Matrix::from_vec(out, 4, values));
        }
        let rotary = (core.config.head_dim as f32 * core.config.partial_rotary_factor) as usize;
        let inv: Vec<f32> = (0..rotary / 2)
            .map(|d| 1.0 / core.config.rope_theta.powf(2.0 * d as f32 / rotary as f32))
            .collect();
        let (_, _, _, _, linear) =
            build_tables_and_states(&core.config, &inv, core.context_size, true, false);
        core.linear_template = linear.clone();
        batched.linear_states = linear;
        batched
    }

    #[test]
    fn grouped_decode_capability_validates_before_mutation() {
        let mut base = tiny_hybrid();
        Arc::get_mut(&mut base.core).unwrap().cpu_f32_projections = true;
        let mut a: Model = Box::new(base);
        let mut b = a.spawn();
        let mut expected_a = a.spawn();
        let mut expected_b = a.spawn();
        assert!(crate::model::supports_decode_batch(&*a));
        let rows = crate::model::advance_decode_batch(&mut [&mut *a, &mut *b], &[3, 5]).unwrap();
        close(&rows[0], &expected_a.advance(&[3], true).unwrap());
        close(&rows[1], &expected_b.advance(&[5], true).unwrap());

        let mut other = tiny_hybrid();
        Arc::get_mut(&mut other.core).unwrap().cpu_f32_projections = true;
        let mut other: Model = Box::new(other);
        assert!(crate::model::advance_decode_batch(&mut [&mut *a, &mut *other], &[7, 9]).is_err());
        close(
            &a.advance(&[7], true).unwrap(),
            &expected_a.advance(&[7], true).unwrap(),
        );
        let mut fresh_other = other.spawn();
        close(
            &other.advance(&[9], true).unwrap(),
            &fresh_other.advance(&[9], true).unwrap(),
        );
    }

    #[test]
    fn recurrent_dtype_ab() {
        let run = |fp16| {
            let mut model = tiny_hybrid();
            let core = Arc::get_mut(&mut model.core).unwrap();
            let (_, _, _, _, linear) =
                build_tables_and_states(&core.config, &[1.0], core.context_size, true, fp16);
            core.linear_template = linear.clone();
            model.linear_states = linear;
            let mut rows = Vec::new();
            for i in 0..48 {
                rows.push(model.forward(&[(i * 17 + 3) % 261]).unwrap());
            }
            let bytes: usize = model
                .linear_states
                .iter()
                .map(|s| {
                    2 * (s.conv16.capacity() + s.state16.capacity())
                        + 4 * (s.conv.capacity() + s.state.capacity())
                })
                .sum();
            let snap = model.snapshot();
            let next = model.forward(&[42]).unwrap();
            model.reset();
            model.restore(&snap);
            assert_eq!(model.forward(&[42]).unwrap(), next);
            (rows, bytes)
        };
        let (a, a_bytes) = run(false);
        let (b, b_bytes) = run(true);
        assert_eq!(a_bytes, 2 * b_bytes);
        let mut max_delta = 0.0f32;
        let mut flips = 0;
        let argmax = |row: &[f32]| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        for (a, b) in a.iter().zip(&b) {
            flips += usize::from(argmax(a) != argmax(b));
            for (&a, &b) in a.iter().zip(b) {
                assert!(a.is_finite() && b.is_finite());
                max_delta = max_delta.max((a - b).abs());
            }
        }
        eprintln!("48 fixed-prefix steps: max logit delta={max_delta:e}, argmax flips={flips}, recurrent buffer capacity FP32={a_bytes} B FP16={b_bytes} B (persistent buffers only)");
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn ragged_cpu_decode_batch_matches_independent_hybrid_states() {
        let mut a = tiny_hybrid();
        let mut b = a.spawn();
        let mut ref_a = a.spawn();
        let mut ref_b = b.spawn();
        for (model, reference, prompt) in [
            (&mut a, &mut ref_a, &[1, 2][..]),
            (&mut b, &mut ref_b, &[17, 8, 3, 5, 6, 11][..]),
        ] {
            model.forward_prefill(prompt, false).unwrap();
            reference.restore(&model.snapshot());
        }
        let logits = Qwen35::advance_decode_batch(&mut [&mut a, &mut b], &[11, 42]).unwrap();
        close(&logits[0], &ref_a.forward(&[11]).unwrap());
        close(&logits[1], &ref_b.forward(&[42]).unwrap());
        let logits = Qwen35::advance_decode_batch(&mut [&mut b, &mut a], &[13, 25]).unwrap();
        close(&logits[0], &ref_b.forward(&[13]).unwrap());
        close(&logits[1], &ref_a.forward(&[25]).unwrap());
        assert_eq!((a.position, b.position), (4, 8));
        close(&a.forward(&[14]).unwrap(), &ref_a.forward(&[14]).unwrap());
        for (model, reference) in [(&a, &ref_a), (&b, &ref_b)] {
            let (s, r) = (&model.linear_states[0], &reference.linear_states[0]);
            assert_eq!(s.conv_pos, r.conv_pos);
            close(&s.conv, &r.conv);
            close(&s.state, &r.state);
        }
    }

    #[test]
    fn batched_prefill_preserves_hybrid_state_across_chunks_and_decode() {
        let mut batched = tiny_hybrid();
        let mut sequential = batched.spawn();
        let ids: Vec<u32> = (0..38).collect();
        assert!(batched
            .forward_prefill(&ids[..2], false)
            .unwrap()
            .is_empty());
        let got = batched.forward_prefill(&ids[2..], true).unwrap();
        for &id in &ids[..ids.len() - 1] {
            sequential.forward_token(id, false).unwrap();
        }
        close(&got, &sequential.forward(&ids[ids.len() - 1..]).unwrap());
        let mut restored = batched.spawn();
        restored.restore(&batched.snapshot());
        for id in [42, 43] {
            close(
                &restored.forward(&[id]).unwrap(),
                &sequential.forward(&[id]).unwrap(),
            );
        }
    }

    fn valid_config() -> Qwen35Config {
        Qwen35Config {
            num_layers: 1,
            hidden_size: 4,
            vocab_size: 261,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            layer_types: Vec::new(),
            full_attention_interval: 4,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 4,
            linear_num_key_heads: 1,
            linear_num_value_heads: 2,
            linear_value_head_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 1e4,
            partial_rotary_factor: 0.5,
            rope_scaling: (1.0, 1.0),
            eos_token_ids: Vec::new(),
            enable_thinking: None,
        }
    }

    #[test]
    fn config_validation_rejects_shapes_that_crash_the_cpu_forward() {
        assert!(validate_model_config(&valid_config()).is_ok());

        let mut c = valid_config();
        c.num_key_value_heads = 3; // > nh: `groups = nh / nkv` would be zero
        assert!(validate_model_config(&c).is_err());

        let mut c = valid_config();
        c.num_attention_heads = 3;
        c.num_key_value_heads = 2; // non-divisible: wrong KV head grouping
        assert!(validate_model_config(&c).is_err());

        let mut c = valid_config();
        c.linear_num_key_heads = 2;
        c.linear_num_value_heads = 3; // non-divisible: wrong DeltaNet head mapping
        assert!(validate_model_config(&c).is_err());

        let mut c = valid_config();
        c.partial_rotary_factor = 1.5; // 2*rope_half > head_dim: OOB in apply_rope
        assert!(validate_model_config(&c).is_err());

        let mut c = valid_config();
        c.partial_rotary_factor = f32::NAN;
        assert!(validate_model_config(&c).is_err());

        let mut c = valid_config();
        c.linear_conv_kernel_dim = 1;
        assert!(validate_model_config(&c).is_err());
    }

    #[test]
    fn embedding_row_resolves_multimodal_fp16_embedding() {
        let mut m = Qwen35::tiny();
        // Untied multimodal checkpoint: there is no f32 embedding in
        // `weights`; the fp16 table lives under the language-model prefix.
        m.core_mut().weights.remove("model.embed_tokens.weight");
        m.core_mut().prefix = "model.language_model.".into();
        m.core_mut().embeddings_f16.insert(
            "model.language_model.embed_tokens.weight".into(),
            F16Matrix {
                rows: 2,
                cols: 4,
                data: vec![0x3c00; 8], // fp16 1.0
            },
        );
        assert_eq!(m.embedding_row(1).unwrap(), vec![1.0f32; 4]);

        // A wrong prefix must fail loudly rather than mis-tokenize.
        m.core_mut().prefix = "model.".into();
        assert!(m.embedding_row(0).is_err());
    }

    #[test]
    fn visual_prompt_swaps_image_rows_and_applies_deepstack_taps() {
        let id = 7u32;
        // Baseline: the token's own embedding row.
        let mut plain = Qwen35::tiny();
        let base = plain.forward_token(id, true).unwrap().unwrap();

        let half = plain.core.rope_half;
        let build = |embedding: Vec<f32>, deepstack: Vec<Vec<f32>>| {
            let mut m = Qwen35::tiny();
            m.set_visual_prompt(Some(Arc::new(vision::Prompt {
                tokens: vec![vision::PromptToken::Image {
                    embedding,
                    cos: vec![1.0; half],
                    sin: vec![0.0; half],
                    deepstack,
                }],
                next_position: 1,
            })));
            m
        };
        let embedding = vec![0.5f32; 4];
        let mut tapped = build(embedding.clone(), vec![vec![0.25f32; 4]]);
        let got = tapped.forward_token(id, true).unwrap().unwrap();
        let mut untapped = build(embedding.clone(), Vec::new());
        let reference = untapped.forward_token(id, true).unwrap().unwrap();
        assert_ne!(got, base); // the image embedding replaced the token row
        assert_ne!(got, reference); // the deepstack tap changed the residual
                                    // A zero tap must reproduce the untapped forward exactly.
        let mut zero = build(embedding, vec![vec![0.0f32; 4]]);
        assert_eq!(zero.forward_token(id, true).unwrap().unwrap(), reference);
    }

    #[test]
    fn batched_prefill_matches_sequential_with_visual_prompt() {
        let half = Qwen35::tiny().core.rope_half;
        let image_row = |offset: f32| vision::PromptToken::Image {
            embedding: vec![offset; 4],
            cos: vec![1.0; half],
            sin: vec![0.0; half],
            deepstack: vec![vec![offset * 0.5; 4]],
        };
        let prompt = || {
            let mut m = Qwen35::tiny();
            m.set_visual_prompt(Some(Arc::new(vision::Prompt {
                tokens: vec![
                    image_row(0.3),
                    image_row(-0.2),
                    vision::PromptToken::Text(2),
                ],
                next_position: 3,
            })));
            m
        };
        let ids = [7u32, 7, 42];
        // tiny() defaults to cpu_batch_prefill = true.
        let mut batched = prompt();
        let got = batched.forward_prefill(&ids, true).unwrap();
        let mut sequential = prompt();
        sequential.core_mut().cpu_batch_prefill = false;
        let want = sequential.forward_prefill(&ids, true).unwrap();
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn kv_cache_stores_fp16_bits() {
        let m = Qwen35::tiny();
        let kv = m.core.config.num_key_value_heads * m.core.config.head_dim;
        assert_eq!(m.full_states[0].k.len(), m.core.context_size * kv);
        assert_eq!(m.full_states[0].v.len(), m.core.context_size * kv);
        // A fresh cache is all-zero fp16 bits, and the LUT decoder used by
        // attention round-trips a representative value exactly.
        assert!(m.full_states[0].k.iter().all(|&b| b == 0));
        assert!(m.full_states[0].v.iter().all(|&b| b == 0));
        let bits = f32_to_half(1.25);
        assert!((half_f32(bits) - 1.25).abs() < 1e-6);
    }

    #[test]
    fn f16_embedding_matmul_matches_f32() {
        let rows = 4usize;
        let cols = 3usize;
        let f32_data: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.25 - 0.5).collect();
        let f16 = F16Matrix {
            rows,
            cols,
            data: f32_data.iter().map(|&v| f32_to_half(v)).collect(),
        };
        let x = [0.5f32, -1.0, 2.0];
        let mut got = vec![0.0f32; rows];
        matmul_f16(&x, &f16, &mut got, 2);
        for j in 0..rows {
            let expect: f32 = x
                .iter()
                .zip(&f32_data[j * cols..(j + 1) * cols])
                .map(|(a, b)| a * b)
                .sum();
            assert!(
                (got[j] - expect).abs() < 1e-3,
                "row {}: got {} expected {}",
                j,
                got[j],
                expect
            );
        }
    }

    #[test]
    fn spawned_instance_shares_weights_but_not_state() {
        let mut m = Qwen35::tiny();
        let other = m.spawn();
        // A forward pass on one instance must not move the other's position.
        assert_eq!(other.position, 0);
        m.forward(&[0]).unwrap();
        assert_eq!(m.position, 1);
        assert_eq!(other.position, 0);
        assert_eq!(m.full_states[0].k.len(), other.full_states[0].k.len());
        // Both see the same config from the shared core.
        assert_eq!(m.config().vocab_size, other.config().vocab_size);
    }

    #[test]
    fn tied_f16_embedding_supports_single_and_batched_forward() {
        let mut m = Qwen35::tiny();
        // Simulate a tied checkpoint: the embedding is fp16-only and the
        // separate f32 lm_head matrix is absent, so lm_head must read the
        // embedding table through the f16 matmul path.
        let emb = m
            .core_mut()
            .weights
            .remove("model.embed_tokens.weight")
            .unwrap();
        m.core_mut().weights.remove("lm_head.weight");
        m.core_mut().embeddings_f16.insert(
            "model.embed_tokens.weight".into(),
            F16Matrix {
                rows: emb.rows,
                cols: emb.cols,
                data: emb.data.iter().map(|&v| f32_to_half(v)).collect(),
            },
        );
        let logits = m.forward(&[0]).unwrap();
        assert_eq!(logits.len(), m.core.config.vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()));
        let mut b = m.spawn();
        let mut ref_a = m.spawn();
        ref_a.restore(&m.snapshot());
        let mut ref_b = b.spawn();
        let got = Qwen35::advance_decode_batch(&mut [&mut m, &mut b], &[4, 17]).unwrap();
        close(&got[0], &ref_a.forward(&[4]).unwrap());
        close(&got[1], &ref_b.forward(&[17]).unwrap());
    }

    #[test]
    fn rms_norm_matches_hand_computation() {
        // x = [3, 4] -> mean(x^2) = 12.5, scale = 1/sqrt(12.5).
        let scale = 1.0 / 12.5f32.sqrt();
        let out = Qwen35::rms_norm(&[3.0, 4.0], &[1.0, 0.0], 0.0);
        assert!((out[0] - 3.0 * scale * 2.0).abs() < 1e-6); // (1 + w[0]) = 2
        assert!((out[1] - 4.0 * scale).abs() < 1e-6); // (1 + w[1]) = 1

        // Missing weight entries default to 0, i.e. multiplier 1.
        let bare = Qwen35::rms_norm(&[3.0, 4.0], &[], 0.0);
        assert!((bare[0] - 3.0 * scale).abs() < 1e-6);
        assert!((bare[1] - 4.0 * scale).abs() < 1e-6);

        // eps keeps all-zero input finite.
        assert_eq!(
            Qwen35::rms_norm(&[0.0, 0.0], &[0.0, 0.0], 1e-6),
            vec![0.0, 0.0]
        );
    }

    #[test]
    fn rms_norm_gated_normalizes_per_head() {
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let x = [3.0f32, 4.0, 0.0, 8.0];
        let gate = [0.0f32, 1.0, 2.0, -1.0];
        let w = [1.0f32, 0.5]; // weight is group-sized, reused per head
        let out = Qwen35::rms_norm_gated(&x, &gate, &w, 0.0, 2);

        // Head 0: x=[3,4], mean(x^2)=12.5; head 1: x=[0,8], mean=32.
        let s0 = 1.0 / 12.5f32.sqrt();
        let s1 = 1.0 / 32.0f32.sqrt();
        assert!((out[0] - 3.0 * s0 * 1.0 * silu(0.0)).abs() < 1e-6);
        assert!((out[1] - 4.0 * s0 * 0.5 * silu(1.0)).abs() < 1e-6);
        assert!(out[2].abs() < 1e-6);
        assert!((out[3] - 8.0 * s1 * 0.5 * silu(-1.0)).abs() < 1e-6);
    }

    #[test]
    fn rope_is_partial_and_position_indexed() {
        let m = Qwen35::tiny(); // head_dim=4, partial_rotary_factor=0.5 -> 2 rotary dims
        assert_eq!(m.core.rope_half, 1);
        assert!((m.core.rope_cos[0] - 1.0).abs() < 1e-6);
        assert!(m.core.rope_sin[0].abs() < 1e-6);
        assert!((m.core.rope_cos[1] - 1.0f32.cos()).abs() < 1e-6);
        assert!((m.core.rope_sin[1] - 1.0f32.sin()).abs() < 1e-6);

        // Position 0 is the identity rotation.
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        m.apply_rope(&mut x, 4, 1, 0);
        assert_eq!(x, [1.0, 2.0, 3.0, 4.0]);

        // Position 1 rotates only the first 2 dims (rotate-half layout).
        m.apply_rope(&mut x, 4, 1, 1);
        let (c, s) = (m.core.rope_cos[1], m.core.rope_sin[1]);
        assert!((x[0] - (1.0 * c - 2.0 * s)).abs() < 1e-6);
        assert!((x[1] - (2.0 * c + 1.0 * s)).abs() < 1e-6);
        assert_eq!(x[2], 3.0); // dims past the rotary width are untouched
        assert_eq!(x[3], 4.0);
    }

    #[test]
    fn yarn_magnitude_changes_only_the_rotary_slice() {
        let mut model = Qwen35::tiny();
        let core = model.core_mut();
        let (cos, sin) = crate::rope::tables(core.context_size, 1, &[1.0], 1.25);
        core.rope_cos = cos;
        core.rope_sin = sin;
        let mut row = [1.0, 2.0, 3.0, 4.0];
        model.apply_rope(&mut row, 4, 1, 0);
        assert_eq!(row, [1.25, 2.5, 3.0, 4.0]);
    }

    #[test]
    fn q_proj_interleaving_matches_per_head_query_gate() {
        let qp: Vec<f32> = (1..=8).map(|v| v as f32).collect();
        let (q, gate) = Qwen35::split_q_gate(&qp, 2, 2);
        assert_eq!(q, vec![1.0, 2.0, 5.0, 6.0]);
        assert_eq!(gate, vec![3.0, 4.0, 7.0, 8.0]);
    }

    #[test]
    fn gqa_attention_groups_heads_and_applies_gate() {
        let (nh, nkv, hd, tlen) = (4usize, 2usize, 2usize, 2usize);
        let mut q = vec![0.0f32; nh * hd];
        let mut gate = vec![0.0f32; nh * hd];
        for h in 0..nh {
            for d in 0..hd {
                q[h * hd + d] = 0.5 * h as f32 + d as f32;
                gate[h * hd + d] = if h % 2 == 0 { 1.0 } else { -1.0 };
            }
        }
        let mut k = vec![0.0f32; tlen * nkv * hd];
        let mut v = vec![0.0f32; tlen * nkv * hd];
        for t in 0..tlen {
            for h in 0..nkv {
                for d in 0..hd {
                    let i = (t * nkv + h) * hd + d;
                    k[i] = 1.0 + 10.0 * t as f32 + 4.0 * h as f32 + d as f32;
                    v[i] = 2.0 + 100.0 * t as f32 + 20.0 * h as f32 + d as f32;
                }
            }
        }

        let got = Qwen35::gqa_attention(&q, &gate, &k, &v, AttnShape { nh, nkv, hd, tlen });
        for h in 0..nh {
            let kv_head = h / (nh / nkv); // heads 0,1 -> kv 0; heads 2,3 -> kv 1
            let mut scores = [0.0f32; 2];
            for (t, score) in scores.iter_mut().enumerate() {
                let koff = (t * nkv + kv_head) * hd;
                *score = (q[h * hd] * k[koff] + q[h * hd + 1] * k[koff + 1]) / (hd as f32).sqrt();
            }
            let max = scores[0].max(scores[1]);
            let e = [(scores[0] - max).exp(), (scores[1] - max).exp()];
            let a = [e[0] / (e[0] + e[1]), e[1] / (e[0] + e[1])];
            for d in 0..hd {
                let v0 = v[kv_head * hd + d];
                let v1 = v[(nkv + kv_head) * hd + d];
                let mut expect = a[0] * v0 + a[1] * v1;
                let g = gate[h * hd + d];
                expect *= 1.0 / (1.0 + (-g).exp());
                assert!(
                    (got[h * hd + d] - expect).abs() < 1e-5,
                    "head {} dim {}: got {} expected {}",
                    h,
                    d,
                    got[h * hd + d],
                    expect
                );
            }
        }
    }

    /// Isolated precision experiment, not a claim about full-model accuracy.
    #[test]
    fn deltanet_storage_precision_against_f64_reference() {
        let (kd, vd) = (8usize, 5usize);
        let make_scratch = || DeltaNetScratch {
            kd,
            vd,
            qh: vec![0.0; kd],
            kh: vec![0.0; kd],
            mem: vec![0.0; vd],
            delta: vec![0.0; vd],
            o: vec![0.0; vd],
        };
        let mut f32_state = vec![0.0f32; kd * vd];
        let mut f16_state = f32_state.clone();
        let mut reference = vec![0.0f64; kd * vd];
        let mut f32_scratch = make_scratch();
        let mut f16_scratch = make_scratch();
        let mut f32_max = 0.0f64;
        let mut f16_max = 0.0f64;
        for step in 0..128usize {
            let q: Vec<f32> = (0..kd)
                .map(|i| (((step * 7 + i * 11) % 31) as f32 - 15.0) / 32.0)
                .collect();
            let k: Vec<f32> = (0..kd)
                .map(|i| (((step * 13 + i * 5) % 29) as f32 - 14.0) / 32.0)
                .collect();
            let v: Vec<f32> = (0..vd)
                .map(|i| (((step * 3 + i * 17) % 37) as f32 - 18.0) / 32.0)
                .collect();
            let (g, beta) = (-0.03125f32, 0.4375f32);
            Qwen35::deltanet_step(&mut f32_state, &q, &k, &v, g, beta, &mut f32_scratch);
            Qwen35::deltanet_step(&mut f16_state, &q, &k, &v, g, beta, &mut f16_scratch);
            let norm =
                |x: &[f32]| (x.iter().map(|&y| f64::from(y).powi(2)).sum::<f64>() + 1e-6).sqrt();
            let qn = norm(&q);
            let kn = norm(&k);
            let q64: Vec<f64> = q
                .iter()
                .map(|&x| f64::from(x) / qn / (kd as f64).sqrt())
                .collect();
            let k64: Vec<f64> = k.iter().map(|&x| f64::from(x) / kn).collect();
            for x in &mut reference {
                *x *= f64::from(g).exp();
            }
            let mut delta = vec![0.0f64; vd];
            for j in 0..vd {
                let mem = (0..kd).map(|i| reference[i * vd + j] * k64[i]).sum::<f64>();
                delta[j] = (f64::from(v[j]) - mem) * f64::from(beta);
            }
            for i in 0..kd {
                for j in 0..vd {
                    reference[i * vd + j] += k64[i] * delta[j];
                }
            }
            for j in 0..vd {
                let expected = (0..kd).map(|i| reference[i * vd + j] * q64[i]).sum::<f64>();
                f32_max = f32_max.max((f64::from(f32_scratch.o[j]) - expected).abs());
                f16_max = f16_max.max((f64::from(f16_scratch.o[j]) - expected).abs());
            }
            for x in &mut f16_state {
                *x = crate::exl3::half_to_f32(crate::exl3::f32_to_half(*x));
            }
        }
        eprintln!("synthetic GDN vs F64: F32 state max={f32_max:.9}, F16 storage max={f16_max:.9}");
        assert!(f32_max < 1e-5);
        assert!(f16_max < 0.005);
        assert!(
            f32_max < f16_max,
            "expected F32 closer for this fixture only"
        );
    }

    #[test]
    fn deltanet_step_uses_updated_state_and_decay() {
        let (kd, vd) = (2usize, 2usize);
        let mut state = vec![0.0f32; kd * vd];
        let mut scratch = DeltaNetScratch {
            kd,
            vd,
            qh: vec![0.0; kd],
            kh: vec![0.0; kd],
            mem: vec![0.0; vd],
            delta: vec![0.0; vd],
            o: vec![0.0; vd],
        };
        let q = [1.0f32, 0.0];
        let k = [1.0f32, 0.0];
        let v = [2.0f32, 3.0];
        let qscale = 1.0 / 2.0f32.sqrt(); // 1/sqrt(kd) with q = [1, 0]

        // Step 1 from a zero state: S += k (x) ((v - 0) * 0.5), then o = S @ q.
        Qwen35::deltanet_step(&mut state, &q, &k, &v, 0.0, 0.5, &mut scratch);
        assert!((state[0] - 1.0).abs() < 1e-4);
        assert!((state[1] - 1.5).abs() < 1e-4);
        assert!(state[2].abs() < 1e-6 && state[3].abs() < 1e-6);
        assert!((scratch.o[0] - qscale).abs() < 1e-4);
        assert!((scratch.o[1] - 1.5 * qscale).abs() < 1e-4);

        // Step 2: mem = [1, 1.5], delta = [(2-1)*0.5, (3-1.5)*0.5].
        Qwen35::deltanet_step(&mut state, &q, &k, &v, 0.0, 0.5, &mut scratch);
        assert!((state[0] - 1.5).abs() < 1e-4);
        assert!((state[1] - 2.25).abs() < 1e-4);
        assert!((scratch.o[0] - 1.5 * qscale).abs() < 1e-4);
        assert!((scratch.o[1] - 2.25 * qscale).abs() < 1e-4);

        // Decay: exp(g) = 0.5 halves the state before the (beta = 0) update.
        Qwen35::deltanet_step(&mut state, &q, &k, &v, 0.5f32.ln(), 0.0, &mut scratch);
        assert!((state[0] - 0.75).abs() < 1e-4);
        assert!((state[1] - 1.125).abs() < 1e-4);
    }

    /// The MTP draft head reuses layer 0's weights; snapshot/restore must
    /// carry the draft KV rows and the hidden-state input, and a fresh
    /// instance restored from a snapshot must propose the same drafts.
    #[test]
    fn mtp_restores_draft_cache_and_limits_proposals() {
        let mut model = Qwen35::tiny();
        let core = model.core_mut();
        let layer_prefix = "model.layers.0.";
        let weights: Vec<_> = core
            .weights
            .iter()
            .filter_map(|(name, w)| {
                name.strip_prefix(layer_prefix).map(|name| {
                    (
                        format!("mtp.layers.0.{name}"),
                        Matrix::from_vec(w.rows, w.cols, w.data.clone()),
                    )
                })
            })
            .collect();
        let vectors: Vec<_> = core
            .vectors
            .iter()
            .filter_map(|(name, w)| {
                name.strip_prefix(layer_prefix)
                    .map(|name| (format!("mtp.layers.0.{name}"), w.clone()))
            })
            .collect();
        core.weights.extend(weights);
        core.vectors.extend(vectors);
        core.weights
            .insert("mtp.fc".into(), Matrix::from_vec(4, 8, vec![0.1; 32]));
        for name in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"] {
            core.vectors
                .insert(format!("mtp.{name}.weight"), vec![0.0; 4]);
        }
        model.enable_mtp(1, 3).unwrap();
        model.advance(&[1, 2], false).unwrap();
        model.advance(&[3], true).unwrap();
        let snapshot = model.snapshot();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let draft = model.draft_mtp(4, 8, deadline, None).unwrap();
        let mut scores = Vec::new();
        let short = model
            .draft_mtp(
                4,
                8,
                deadline,
                Some(&mut |score| {
                    scores.push(score);
                    false
                }),
            )
            .unwrap();
        assert_eq!(short.len(), 1);
        assert_eq!(short.front(), draft.front());
        assert_eq!(scores.len(), 1);
        assert!(scores[0].is_finite());
        assert_eq!(draft.len(), 3);
        assert_eq!(model.position, 3);
        let logits = model.advance(&[4, 5], true).unwrap();

        let mut choice = model.spawn();
        choice.restore(&snapshot);
        assert_eq!(choice.draft_mtp(4, 8, deadline, None).unwrap(), draft);
        assert_eq!(choice.draft_mtp(4, 1, deadline, None).unwrap().len(), 1);
        assert_eq!(choice.advance(&[4, 5], true).unwrap(), logits);
        assert_eq!(choice.snapshot().full, model.snapshot().full);
    }
}
