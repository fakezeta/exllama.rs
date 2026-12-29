//! Experimental CPU Qwen4 MoE text decoder, compiled for diagnostics only.
//!
//! Ported from pinned ExLlamaV3 `architecture/qwen4_exp.py`,
//! `modules/hyperconnections.py`, `modules/gated_delta_net.py`,
//! `modules/attention.py` + `modules/qsa_indexer.py`, `modules/ple.py`,
//! and `modules/block_sparse_mlp.py` at revision
//! `01194eba7a506a160ec9e05c8e172f2361a0b519`.
//!
//! Experimental scope: single-sequence eager CPU forward over the
//! `Qwen4MoeForConditionalGeneration` text trunk — gated-residual
//! hyper-connection streams, GDN linear attention, QSA full attention
//! (dense below the sparse threshold, block-selected above it), routed
//! plus shared MoE, PLE n-gram injection, and the combine-less final
//! mixer. GPU backends, vision, MTP, paged KV, and speculative
//! continuation are rejected at load. Weights stay in their original
//! EXL3 form; `--weight-mode f32` is capped to the fp16 decode cache
//! for this architecture (all-256-expert f32 caches are impractical).
//! Production dispatch remains disabled pending the upstream parity gates.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::exl3::{half_to_f32, Checkpoint, NgramTable, QuantLinear, WeightSelection};
use crate::json::Json;
use crate::tensor::{dot, Matrix};

use super::qwen4_gdn::{bf16_to_f32, f32_to_bf16, Geometry, RecurrentDtype, State};
use super::qwen4_hyper::{apply as hyper_apply, GatedResidual};
use super::qwen4_moe::{gated_activation, route, sigmoid, silu};
use super::qwen4_qsa;
use super::{Decoder, LoadedModel, Snapshot};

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

/// The fused PLE gate floors the magnitude but maps either signed zero or NaN to +0.
/// Model of upstream `gdn_ba_gemv_rows_kernel<1>` (single-row decode)
/// for the merged b/a projections: 8 warps stride over `k / 8` uint4
/// chunks, each thread accumulating `ba_dot8` (four half2 pairs, FMA
/// `af.x` then `af.y`), then a `shfl_down` 16 -> 1 warp reduction and
/// warp partials summed in ascending warp order. `w` is row-major
/// `(n, k)`; operands are FP16 values widened to FP32.
fn ba_gemv_rows1(x: &[f32], w: &[f32], n: usize, k: usize) -> Vec<f32> {
    let k8 = k / 8;
    let mut y = vec![0.0f32; n];
    for col in 0..n {
        let wrow = &w[col * k..(col + 1) * k];
        let mut warp_partial = [0.0f32; 8];
        for (warp, partial) in warp_partial.iter_mut().enumerate() {
            let mut lanes = [0.0f32; 32];
            for (lane, acc) in lanes.iter_mut().enumerate() {
                let j = warp * 32 + lane;
                if j >= k8 {
                    continue;
                }
                let base = j * 8;
                for i in 0..4 {
                    *acc = x[base + 2 * i].mul_add(wrow[base + 2 * i], *acc);
                    *acc = x[base + 2 * i + 1].mul_add(wrow[base + 2 * i + 1], *acc);
                }
            }
            // `shfl_down`: lane `l` adds the value from lane `l + offset`;
            // when `l + offset >= 32` the shuffle returns the lane's own
            // value, so `v += shfl_down(...)` doubles it. The doubling
            // propagates into lane 0's chain through later offsets.
            for offset in [16, 8, 4, 2, 1] {
                let old = lanes;
                for lane in 0..32 {
                    let src = if lane + offset < 32 {
                        old[lane + offset]
                    } else {
                        old[lane]
                    };
                    lanes[lane] = old[lane] + src;
                }
            }
            *partial = lanes[0];
        }
        let mut sum = 0.0f32;
        for partial in warp_partial {
            sum += partial;
        }
        y[col] = sum;
    }
    y
}

/// Model of upstream `gdn_ba_gate_gemv_kernel` (the non-rows variant
/// used when the 16-byte `vec16` path is not taken): one warp per
/// output column, lanes stride over `k / 2` half2 chunks with FMA
/// pairs, then a `shfl_down` 16 -> 1 reduction. `w` is row-major
/// `(n, k)`; operands are FP16 values widened to FP32.
fn ba_gemv_warp(x: &[f32], w: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n];
    for col in 0..n {
        let wrow = &w[col * k..(col + 1) * k];
        let mut lanes = [0.0f32; 32];
        for (lane, acc) in lanes.iter_mut().enumerate() {
            let mut j = lane;
            while j < k / 2 {
                *acc = x[2 * j].mul_add(wrow[2 * j], *acc);
                *acc = x[2 * j + 1].mul_add(wrow[2 * j + 1], *acc);
                j += 32;
            }
        }
        for offset in [16, 8, 4, 2, 1] {
            let old = lanes;
            for lane in 0..32 {
                let src = if lane + offset < 32 {
                    old[lane + offset]
                } else {
                    old[lane]
                };
                lanes[lane] = old[lane] + src;
            }
        }
        y[col] = lanes[0];
    }
    y
}

fn ple_signed_sqrt(value: f32) -> f32 {
    let magnitude = value.abs().max(1e-6).sqrt();
    if value > 0.0 {
        magnitude
    } else if value < 0.0 {
        -magnitude
    } else {
        0.0
    }
}

/// One channel of upstream's dilated causal cross-correlation. History is
/// chronological, current is not yet included, and weights are oldest first.
fn ple_conv_channel(
    current: f32,
    history: &[Vec<f32>],
    weights: &[f32],
    channel: usize,
    dilation: usize,
    short_rows: bool,
) -> f32 {
    let mut acc = 0.0f32;
    for (j, &weight) in weights.iter().enumerate() {
        let back = (weights.len() - 1 - j) * dilation;
        let sample = if back == 0 {
            current
        } else if back <= history.len() {
            history[history.len() - back][channel]
        } else {
            0.0
        };
        acc = if short_rows {
            sample.mul_add(weight, acc)
        } else {
            acc + weight * sample
        };
    }
    silu(acc)
}

/// Previous site's (sublayer output, inject gates) for the folded decode mix.
type HyperPending<'a> = Option<(&'a [f32], &'a [f32])>;

/// `(post, mixed, effective streams)` from a decode hyperconnection mix.
type HyperMixOutput = (Vec<f32>, Vec<f32>, Vec<f32>);

/// The decoder is test-only. Keep unqualified arithmetic candidates
/// selectable independently instead of promoting them on a component pass.
#[derive(Clone, Copy, Default)]
struct PrecisionProbe {
    attention: bool,
    ple: bool,
    moe: bool,
}

impl PrecisionProbe {
    fn parse(value: Option<&std::ffi::OsStr>) -> Result<Self, String> {
        let Some(value) = value else {
            return Ok(Self::default());
        };
        let choice = value.to_str().ok_or("non-UTF8 Qwen4 precision probe")?;
        match choice {
            "attention" | "ple" | "moe" | "all" => Ok(Self {
                attention: matches!(choice, "attention" | "all"),
                ple: matches!(choice, "ple" | "all"),
                moe: matches!(choice, "moe" | "all"),
            }),
            _ => Err("EXLLAMA_QWEN4_CPU_STAGING must be attention, ple, moe, or all".into()),
        }
    }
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

#[derive(Clone, Debug)]
struct Config {
    num_layers: usize,
    hidden_size: usize,
    vocab_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    layer_types: Vec<String>,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    hc_count: usize,
    hc_lowrank: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    partial_rotary_factor: f32,
    linear_conv_kernel_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    output_gate_type: String,
    indexer_budget: usize,
    indexer_compress_ratio: usize,
    indexer_head_dim: usize,
    indexer_kv_heads: usize,
    indexer_n_heads: usize,
    ple_layer_ids: Vec<usize>,
    ple_embed_dim: usize,
    ple_conv_kernel_size: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: u32,
    eos_token_ids: Vec<u32>,
}

impl Config {
    fn is_full_layer(&self, layer: usize) -> bool {
        self.layer_types
            .get(layer)
            .is_some_and(|t| t == "full_attention")
    }
    fn rotary_dim(&self) -> usize {
        (self.head_dim as f32 * self.partial_rotary_factor) as usize
    }
    fn rope_half(&self) -> usize {
        self.rotary_dim() / 2
    }
    fn block_topk(&self) -> usize {
        self.indexer_budget / self.indexer_compress_ratio
    }
    fn sparse_threshold(&self) -> usize {
        4 * self.block_topk() + 3
    }
}

fn parse_config(cfg: &Json) -> Result<Config, String> {
    let tc = cfg.get("text_config").ok_or("missing text_config")?;
    if tc.get("model_type").and_then(Json::as_str) != Some("qwen4_moe_text") {
        return Err("unsupported text_config.model_type for Qwen4 MoE".into());
    }
    let layer_types: Vec<String> = tc
        .get("layer_types")
        .and_then(Json::as_array)
        .ok_or("missing layer_types")?
        .iter()
        .filter_map(|x| x.as_str().map(str::to_owned))
        .collect();
    let num_layers = cfg_num(tc, "num_hidden_layers", 0)?;
    if layer_types.len() != num_layers
        || layer_types
            .iter()
            .any(|t| t != "linear_attention" && t != "full_attention")
    {
        return Err("layer_types must specify one known type per layer".into());
    }
    let ple_layer_ids: Vec<usize> = tc
        .get("ple_layer_ids")
        .and_then(Json::as_array)
        .map(|a| a.iter().filter_map(crate::json::as_usize).collect())
        .unwrap_or_default();
    if ple_layer_ids.iter().any(|&id| id == 0 || id > num_layers) {
        return Err("ple_layer_ids must be 1-based layer indices".into());
    }
    let eos_token_ids = tc
        .get("eos_token_id")
        .or_else(|| cfg.get("eos_token_id"))
        .map(token_ids)
        .unwrap_or_default();
    let config = Config {
        num_layers,
        hidden_size: cfg_num(tc, "hidden_size", 0)?,
        vocab_size: cfg_num(tc, "vocab_size", 0)?,
        num_attention_heads: cfg_num(tc, "num_attention_heads", 0)?,
        num_key_value_heads: cfg_num(tc, "num_key_value_heads", 0)?,
        head_dim: cfg_num(tc, "head_dim", 0)?,
        layer_types,
        num_experts: cfg_num(tc, "num_experts", 0)?,
        num_experts_per_tok: cfg_num(tc, "num_experts_per_tok", 0)?,
        moe_intermediate_size: cfg_num(tc, "moe_intermediate_size", 0)?,
        shared_expert_intermediate_size: cfg_num(tc, "shared_expert_intermediate_size", 0)?,
        hc_count: cfg_num(tc, "hc_count", 0)?,
        hc_lowrank: cfg_num(tc, "hc_lowrank", 0)?,
        rms_norm_eps: cfg_f32(tc, "rms_norm_eps", 1e-6),
        rope_theta: cfg_f32(tc.get("rope_parameters").unwrap_or(tc), "rope_theta", 1e7),
        partial_rotary_factor: cfg_f32(
            tc.get("rope_parameters").unwrap_or(tc),
            "partial_rotary_factor",
            0.25,
        ),
        linear_conv_kernel_dim: cfg_num(tc, "linear_conv_kernel_dim", 4)?,
        linear_num_key_heads: cfg_num(tc, "linear_num_key_heads", 0)?,
        linear_num_value_heads: cfg_num(tc, "linear_num_value_heads", 0)?,
        linear_key_head_dim: cfg_num(tc, "linear_key_head_dim", 0)?,
        linear_value_head_dim: cfg_num(tc, "linear_value_head_dim", 0)?,
        output_gate_type: tc
            .get("output_gate_type")
            .and_then(Json::as_str)
            .unwrap_or("sigmoid")
            .to_owned(),
        indexer_budget: cfg_num(tc, "indexer_budget", 0)?,
        indexer_compress_ratio: cfg_num(tc, "indexer_compress_ratio", 4)?,
        indexer_head_dim: cfg_num(tc, "indexer_head_dim", 0)?,
        indexer_kv_heads: cfg_num(tc, "indexer_kv_heads", 1)?,
        indexer_n_heads: cfg_num(tc, "indexer_n_heads", 0)?,
        ple_layer_ids,
        ple_embed_dim: cfg_num(tc, "ple_embed_dim", 0)?,
        ple_conv_kernel_size: cfg_num(tc, "ple_conv_kernel_size", 4)?,
        ngram_size: cfg_num(tc, "ngram_size", 3)?,
        heads_per_ngram: cfg_num(tc, "heads_per_ngram", 0)?,
        eos_token_id: eos_token_ids.first().copied().unwrap_or(0),
        eos_token_ids,
    };
    validate_config(&config)?;
    Ok(config)
}

fn validate_config(c: &Config) -> Result<(), String> {
    if c.num_layers == 0
        || c.hidden_size == 0
        || c.vocab_size == 0
        || c.num_attention_heads == 0
        || c.num_key_value_heads == 0
        || c.head_dim == 0
        || !c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
        || c.num_experts == 0
        || c.num_experts_per_tok == 0
        || c.num_experts_per_tok > c.num_experts
        || c.moe_intermediate_size == 0
        || c.shared_expert_intermediate_size == 0
        || c.hc_count == 0
        || c.hc_lowrank == 0
        || c.indexer_budget == 0
        || c.indexer_compress_ratio == 0
        || !c.indexer_budget.is_multiple_of(c.indexer_compress_ratio)
        || c.indexer_kv_heads != 1
        || c.indexer_n_heads == 0
        || c.indexer_head_dim == 0
        || c.linear_num_key_heads == 0
        || c.linear_num_value_heads == 0
        || !c
            .linear_num_value_heads
            .is_multiple_of(c.linear_num_key_heads)
        || c.linear_key_head_dim == 0
        || c.linear_value_head_dim == 0
        || c.linear_conv_kernel_dim == 0
        || c.output_gate_type != "sigmoid"
        || c.partial_rotary_factor <= 0.0
        || c.partial_rotary_factor > 1.0
        || !c.rotary_dim().is_multiple_of(2)
        || c.rotary_dim() > c.head_dim
        || !c.indexer_head_dim.is_multiple_of(2)
        || c.rope_theta <= 1.0
    {
        return Err("invalid Qwen4 MoE geometry".into());
    }
    if !c.ple_layer_ids.is_empty() {
        if c.ple_embed_dim == 0
            || c.ngram_size < 2
            || c.heads_per_ngram == 0
            || c.ple_conv_kernel_size == 0
        {
            return Err("invalid Qwen4 PLE geometry".into());
        }
        let num_heads = (c.ngram_size - 1) * c.heads_per_ngram;
        if num_heads == 0 || !c.ple_embed_dim.is_multiple_of(num_heads) {
            return Err("invalid Qwen4 PLE embedding geometry".into());
        }
    }
    Ok(())
}

struct FullState {
    /// fp16 K/V cache, `(context, nkv, head_dim)` row-major.
    k: Vec<u16>,
    v: Vec<u16>,
    /// fp16 QSA raw indexer keys, `(context, indexer_head_dim)`.
    raw_k: Vec<u16>,
}

#[derive(Clone)]
struct PleState {
    /// Carried previous token ids (ngram_size - 1), eos-filled at start.
    ids: Vec<i64>,
    /// Trailing normed gated values, most recent last, capped at
    /// (conv_kernel - 1) * dilation entries.
    conv_hist: Vec<Vec<f32>>,
}

pub(crate) struct Qwen4 {
    core: Arc<ModelCore>,
    position: usize,
    gdn_states: Vec<State>,
    full_states: Vec<FullState>,
    ple_states: HashMap<usize, PleState>,
    mat_scratch: Mutex<Vec<f32>>,
    // Opt-in diagnostic only: complete stream stacks at block boundaries.
    trace_rows: Option<Vec<serde_json::Value>>,
    trace_router_rows: Option<Vec<serde_json::Value>>,
    trace_router_detail: bool,
    trace_stage_rows: Option<Vec<serde_json::Value>>,
    trace_stage_layer: Option<usize>,
    trace_attn_rows: Option<Vec<serde_json::Value>>,
    trace_attn_layer: Option<usize>,
}

struct ModelCore {
    config: Config,
    prefix: String,
    weights: HashMap<String, Matrix>,
    embeddings_f16: HashMap<String, crate::tensor::F16Matrix>,
    linears: HashMap<String, QuantLinear>,
    vectors: HashMap<String, Vec<f32>>,
    threads: usize,
    context_size: usize,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    gdn_template: State,
    ngram_tables: HashMap<usize, std::sync::Mutex<NgramTable>>,
}

impl Qwen4 {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        dir: &Path,
        cfg: &Json,
        architecture: &str,
        context_size: usize,
        threads: usize,
        weight_mode: &str,
        draft_tokens: Option<usize>,
        vision: crate::vision::Mode,
    ) -> Result<LoadedModel, String> {
        if draft_tokens.is_some() {
            return Err("Qwen4 MoE CPU decoder does not support --mtp yet".into());
        }
        if vision != crate::vision::Mode::Off {
            return Err("Qwen4 MoE CPU decoder does not support vision yet".into());
        }
        #[cfg(feature = "gpu")]
        if crate::compute::backend() == crate::compute::Backend::Gpu {
            return Err("Qwen4 MoE dispatch is CPU-only in this slice".into());
        }
        let config = parse_config(cfg)?;
        let checkpoint = Checkpoint::open(dir, false)?;
        let nested = "model.language_model.embed_tokens.weight";
        let flat = "model.embed_tokens.weight";
        let has_nested = checkpoint.has_tensor(nested);
        let prefix = if has_nested {
            "model.language_model."
        } else {
            "model."
        };
        let selection = WeightSelection {
            include: &|name| {
                !name.starts_with(crate::exl3::VISION_PREFIX)
                    && !name.starts_with("mtp.")
                    && !name.starts_with("model.language_model.mtp.")
            },
            embeddings: &[if has_nested { nested } else { flat }],
        };
        // All-256-expert f32 decode caches are impractical; cap at fp16.
        let mode = if weight_mode == "f32" {
            eprintln!("[init] Qwen4 MoE: --weight-mode f32 capped to fp16 decode caches");
            "f16"
        } else {
            weight_mode
        };
        let host = checkpoint.load_host(&selection, mode)?;
        let inv_freq: Vec<f32> = (0..config.rope_half())
            .map(|d| {
                1.0 / config
                    .rope_theta
                    .powf(2.0 * d as f32 / config.rotary_dim() as f32)
            })
            .collect();
        let (rope_cos, rope_sin) =
            crate::rope::tables(context_size, config.rope_half(), &inv_freq, 1.0);
        let gdn_geo = Geometry::new(
            1,
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            config.linear_conv_kernel_dim,
            0,
        )?;
        let gdn_template = State::new(gdn_geo, RecurrentDtype::F16)?;
        let mut ngram_tables = HashMap::new();
        for &layer in &config.ple_layer_ids {
            let idx = layer - 1;
            let table = NgramTable::open(
                &dir.join("ngram_embedding.safetensors"),
                &format!("{prefix}layers.{idx}.ple.ple_embedding.ngram_embedding"),
            )?;
            ngram_tables.insert(idx, std::sync::Mutex::new(table));
        }
        let core = Arc::new(ModelCore {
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
            gdn_template,
            ngram_tables,
        });
        let instance = Qwen4::spawn_from(&core)?;
        Ok(LoadedModel {
            architecture: architecture.to_owned(),
            num_layers: core.config.num_layers,
            hidden_size: core.config.hidden_size,
            vocab_size: core.config.vocab_size,
            default_enable_thinking: false,
            disk_model_digest: None,
            decoder: Box::new(instance),
        })
    }

    fn spawn_from(core: &Arc<ModelCore>) -> Result<Qwen4, String> {
        let cfg = &core.config;
        let gdn_states = (0..cfg.num_layers)
            .filter(|&i| !cfg.is_full_layer(i))
            .map(|_| core.gdn_template.clone())
            .collect::<Vec<_>>();
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let full_states = (0..cfg.num_layers)
            .filter(|&i| cfg.is_full_layer(i))
            .map(|_| FullState {
                k: vec![0u16; core.context_size * kv],
                v: vec![0u16; core.context_size * kv],
                raw_k: vec![0u16; core.context_size * cfg.indexer_head_dim],
            })
            .collect();
        let ple_states = cfg
            .ple_layer_ids
            .iter()
            .map(|&layer| {
                (
                    layer - 1,
                    PleState {
                        ids: vec![cfg.eos_token_id as i64; cfg.ngram_size - 1],
                        conv_hist: Vec::new(),
                    },
                )
            })
            .collect();
        Ok(Qwen4 {
            core: Arc::clone(core),
            position: 0,
            gdn_states,
            full_states,
            ple_states,
            mat_scratch: Mutex::new(Vec::new()),
            trace_rows: None,
            trace_router_rows: None,
            trace_router_detail: false,
            trace_stage_rows: None,
            trace_stage_layer: None,
            trace_attn_rows: None,
            trace_attn_layer: None,
        })
    }

    fn matrix(&self, name: &str) -> Result<&Matrix, String> {
        self.core
            .weights
            .get(name)
            .ok_or_else(|| format!("missing matrix `{name}`"))
    }

    /// Dense weight stored either as a 2-D matrix or a flat 1-D vector
    /// (e.g. hyper-connection and PLE norm weights are stored flat).
    fn dense_data(&self, name: &str) -> Result<Vec<f32>, String> {
        if let Some(w) = self.core.weights.get(name) {
            return Ok(w.data.clone());
        }
        self.vector(name).map(<[f32]>::to_vec)
    }

    fn vector(&self, name: &str) -> Result<&[f32], String> {
        self.core
            .vectors
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| format!("missing vector `{name}`"))
    }

    fn linear(&self, x: &[f32], name: &str) -> Result<Vec<f32>, String> {
        let weighted = format!("{name}.weight");
        let w = self
            .core
            .weights
            .get(name)
            .or_else(|| self.core.weights.get(&weighted));
        if let Some(w) = w {
            let mut y = vec![0.0f32; w.rows];
            crate::tensor::matmul_t(x, 1, x.len(), w, &mut y, self.core.threads);
            return Ok(y);
        }
        if let Some(ql) = self
            .core
            .linears
            .get(name)
            .or_else(|| self.core.linears.get(&weighted))
        {
            if x.len() != ql.in_features() {
                return Err(format!(
                    "linear {name}: input length {} != in_features {}",
                    x.len(),
                    ql.in_features()
                ));
            }
            let mut scratch = self
                .mat_scratch
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if scratch.len() < x.len() {
                scratch.resize(x.len(), 0.0);
            }
            return Ok(ql.matmul_with_scratch(x, &mut scratch, self.core.threads));
        }
        Err(format!("missing linear weight `{name}`"))
    }

    fn embedding_row(&self, token: u32) -> Result<Vec<f32>, String> {
        let name = format!("{}embed_tokens.weight", self.core.prefix);
        let emb = self
            .core
            .embeddings_f16
            .get(&name)
            .ok_or_else(|| format!("missing embedding tensor `{name}`"))?;
        if token as usize >= emb.rows {
            return Err(format!("token id {token} is outside embedding range"));
        }
        Ok(emb.row_f32(token as usize))
    }

    // Native rope.cu rotates FP16 lanes with FP32 sin/cos and stores FP16.
    fn apply_attention_rope(
        &self,
        x: &mut [f32],
        head_len: usize,
        num_heads: usize,
        pos: usize,
        fp16: bool,
    ) {
        use super::qwen4_moe::round_f16;

        let half = self.core.config.rope_half();
        if half == 0 || pos >= self.core.context_size {
            return;
        }
        let base = pos * half;
        let (cos, sin) = (
            &self.core.rope_cos[base..base + half],
            &self.core.rope_sin[base..base + half],
        );
        for h in 0..num_heads {
            let b = h * head_len;
            for d in 0..half {
                let c = cos[d];
                let s = sin[d];
                let a = x[b + d];
                let bb = x[b + d + half];
                let lo = a * c - bb * s;
                let hi = bb * c + a * s;
                x[b + d] = if fp16 { round_f16(lo) } else { lo };
                x[b + d + half] = if fp16 { round_f16(hi) } else { hi };
            }
        }
    }

    /// Per-head grouped RMSNorm with the upstream +1 weight offset.
    fn grouped_rms_norm(x: &mut [f32], heads: usize, head_dim: usize, w: &[f32], eps: f32) {
        for h in 0..heads {
            let slice = &mut x[h * head_dim..(h + 1) * head_dim];
            let scale = (slice.iter().map(|v| v * v).sum::<f32>() / head_dim as f32 + eps)
                .sqrt()
                .recip();
            for (i, v) in slice.iter_mut().enumerate() {
                // Attention and QSA use a single head-width norm weight
                // shared across heads. PLE uses one row per stream.
                let wi = if w.len() == head_dim {
                    i
                } else {
                    h * head_dim + i
                };
                *v = *v * scale * (1.0 + w.get(wi).copied().unwrap_or(0.0));
            }
        }
    }

    fn hyper_mix(
        &self,
        prefix: &str,
        streams: &[f32],
        inject: bool,
        mma_staging: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let cfg = &self.core.config;
        let norm_w = self.dense_data(&format!("{prefix}.hc_norm.weight"))?;
        let down = self.matrix(&format!("{prefix}.input_mix_weight_down.weight"))?;
        let up = self.matrix(&format!("{prefix}.input_mix_weight_up.weight"))?;
        let norm: Vec<f32> = norm_w.iter().map(|v| v + 1.0).collect();
        let op = GatedResidual {
            heads: cfg.hc_count,
            dim: cfg.hidden_size,
            rank: cfg.hc_lowrank,
            eps: cfg.rms_norm_eps,
            norm: &norm,
            down: &down.data,
            up: &up.data,
            inject: if inject {
                Some(
                    &self
                        .matrix(&format!("{prefix}.block_inject_weight.weight"))?
                        .data,
                )
            } else {
                None
            },
        };
        let (post, mixed) = if mma_staging {
            op.mix_mma_staging(streams)
        } else {
            op.mix(streams)
        }
        .map_err(str::to_string)?;
        Ok((post.unwrap_or_default(), mixed))
    }

    fn hyper_apply(&self, streams: &mut [f32], post: &[f32], output: &[f32]) -> Result<(), String> {
        hyper_apply(streams, self.core.config.hidden_size, post, output).map_err(str::to_string)
    }

    /// Single-row decode mix following upstream's scalar decode kernels
    /// (`gr_dots_decode_kernel`/`gr_finalize_decode_kernel`): the norm table
    /// is rounded to FP16 as `w_h`, dots use FMA chains over `streams * w`,
    /// `rmr` is applied in the combine, and the previous site's residual
    /// update is folded in with an FMA when `pending` is given. Returns
    /// `(post, mixed, effective_streams)`; the caller must not apply the
    /// previous site separately.
    fn hyper_mix_decode(
        &self,
        prefix: &str,
        streams: &[f32],
        inject: bool,
        pending: HyperPending<'_>,
    ) -> Result<HyperMixOutput, String> {
        let cfg = &self.core.config;
        let norm_w = self.dense_data(&format!("{prefix}.hc_norm.weight"))?;
        let down = self.matrix(&format!("{prefix}.input_mix_weight_down.weight"))?;
        let up = self.matrix(&format!("{prefix}.input_mix_weight_up.weight"))?;
        let norm: Vec<f32> = norm_w
            .iter()
            .map(|v| half_to_f32(crate::exl3::diagnostic_f32_to_half(v + 1.0)))
            .collect();
        let op = GatedResidual {
            heads: cfg.hc_count,
            dim: cfg.hidden_size,
            rank: cfg.hc_lowrank,
            eps: cfg.rms_norm_eps,
            norm: &norm,
            down: &down.data,
            up: &up.data,
            inject: if inject {
                Some(
                    &self
                        .matrix(&format!("{prefix}.block_inject_weight.weight"))?
                        .data,
                )
            } else {
                None
            },
        };
        let (y_prev, post_prev) = match pending {
            Some((y, post)) => (Some(y), Some(post)),
            None => (None, None),
        };
        let stages = op
            .upstream_decode_stages(streams, y_prev, post_prev)
            .map_err(str::to_string)?;
        Ok((stages.post.unwrap_or_default(), stages.mixed, stages.eff))
    }

    fn gdn_forward(
        &mut self,
        layer: usize,
        state_idx: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.core.config;
        let base = format!("{}.linear_attn", self.layer_prefix(layer));
        // Opt-in FP32-exact GEMV replay modeling upstream's sliced
        // multi-matrix decode path (`project_qkvz_sliced`): the input is
        // rounded to half first and the output stays FP32. Promoted to
        // the default after the five-row gate measured 277 violations
        // with it (vs 796 legacy); `=0` restores the legacy dequantized
        // matmul. Production dispatch stays disabled until the gate
        // reaches zero violations.
        let qkv_name = format!("{base}.in_proj_qkv");
        let use_fp32 = match std::env::var_os("EXLLAMA_QWEN4_GDN_FP32_QKV") {
            None => true,
            Some(v) if v == "1" => true,
            Some(v) if v == "0" => false,
            Some(_) => return Err("EXLLAMA_QWEN4_GDN_FP32_QKV must be 0 or 1 when present".into()),
        };
        // Half-rounded input shared by the qkv and z replays, matching
        // upstream's single sliced `exl3_mgemm` launch for both.
        let x_half: Vec<f32> = if use_fp32 {
            x.iter()
                .map(|&v| half_to_f32(crate::exl3::f32_to_half(v)))
                .collect()
        } else {
            Vec::new()
        };
        let qkv = if use_fp32 {
            match self.core.linears.get(&qkv_name) {
                Some(ql) => ql.fp32_gemv_k5_split2(&x_half)?,
                None => self.linear(x, &qkv_name)?,
            }
        } else {
            self.linear(x, &qkv_name)?
        };
        let z_name = format!("{base}.in_proj_z");
        let z = if use_fp32 {
            match self.core.linears.get(&z_name) {
                Some(ql) => ql.fp32_gemv_k5_split2(&x_half)?,
                None => self.linear(x, &z_name)?,
            }
        } else {
            self.linear(x, &z_name)?
        };
        // The b/a projections stay on the legacy dequantized matmul:
        // both kernel-order models (`ba_gemv_rows1`, `ba_gemv_warp`)
        // regressed the integrated gate (68k+ violations) while the
        // legacy accumulation stays near the bound, so the b/a dot
        // order is not the source of the remaining error.
        let b = self.linear(x, &format!("{base}.in_proj_b"))?;
        let a = self.linear(x, &format!("{base}.in_proj_a"))?;
        let kd = cfg.linear_key_head_dim;
        let vd = cfg.linear_value_head_dim;
        let nkh = cfg.linear_num_key_heads;
        let nvh = cfg.linear_num_value_heads;
        let channels = 2 * nkh * kd + nvh * vd;
        if qkv.len() != channels || z.len() != nvh * vd || b.len() != nvh || a.len() != nvh {
            return Err(format!("layer {layer}: unexpected GDN projection shapes"));
        }
        let conv_w = self.vector(&format!("{base}.conv1d.weight"))?.to_vec();
        if conv_w.len() != channels * cfg.linear_conv_kernel_dim {
            return Err(format!("layer {layer}: unexpected conv1d.weight length"));
        }
        let alog = self.vector(&format!("{base}.A_log"))?.to_vec();
        let dt = self.vector(&format!("{base}.dt_bias"))?.to_vec();
        let state = &mut self.gdn_states[state_idx];
        // Fused-style conv: unrounded FP32 sample in the accumulate, BF16
        // store for the current sample and the history ring.
        let mut conv_out = vec![0u16; channels];
        let kernel = cfg.linear_conv_kernel_dim;
        for channel in 0..channels {
            let start = channel * kernel;
            let history = &mut state.conv_bf16[start..start + kernel];
            let mut acc = 0.0f32;
            for k in 0..kernel - 1 {
                acc = conv_w[channel * kernel + k].mul_add(bf16_to_f32(history[k + 1]), acc);
            }
            acc = conv_w[channel * kernel + kernel - 1].mul_add(qkv[channel], acc);
            // The accumulation order already matches upstream's
            // `conv1d_update_kernel` (ascending k, FMA); the fast
            // `_sigmoid_fast_exp` activation was measured and
            // rejected (401 vs 277 violations), so the accurate
            // sigmoid stays.
            conv_out[channel] = f32_to_bf16(acc * sigmoid(acc));
            history.rotate_left(1);
            history[kernel - 1] = f32_to_bf16(qkv[channel]);
        }
        let cv: Vec<f32> = conv_out.iter().map(|&v| bf16_to_f32(v)).collect();
        if alog.len() < nvh || dt.len() < nvh {
            return Err(format!("layer {layer}: GDN A_log/dt_bias too short"));
        }
        // The fast-math gate (`_sigmoid_fast_exp`, `softplus` with
        // `__expf`, `__expf(a_log)`) was measured and rejected: the
        // Taylor `expf_fast` matches after BF16 rounding for `beta`
        // (bitwise identical gate) but regresses `g` badly (70k+
        // violations), so the accurate transcendentals stay.
        let beta: Vec<f32> = b
            .iter()
            .map(|&v| bf16_to_f32(f32_to_bf16(sigmoid(v))))
            .collect();
        let g: Vec<f32> = a
            .iter()
            .zip(dt.iter())
            .zip(alog.iter())
            .map(|((&av, &d), &l)| {
                let t = av + d;
                -l.exp() * if t > 20.0 { t } else { t.exp().ln_1p() }
            })
            .collect();
        let step = match std::env::var_os("EXLLAMA_QWEN4_GDN_SCAN128").as_deref() {
            None => State::step_unstored,
            Some(v) if v == "1" => State::step_scan128_unstored,
            Some(_) => return Err("EXLLAMA_QWEN4_GDN_SCAN128 must be 1 when present".into()),
        };
        let core = step(
            state,
            0,
            0,
            &cv[..nkh * kd],
            &cv[nkh * kd..2 * nkh * kd],
            &cv[2 * nkh * kd..],
            &g,
            &beta,
        )?;
        // The upstream fused recurrent output is converted to BF16 by
        // truncation before the gated normalization.
        let core: Vec<f32> = core
            .into_iter()
            .map(|v| bf16_to_f32((v.to_bits() >> 16) as u16))
            .collect();
        let norm_w = self.vector(&format!("{base}.norm.weight"))?;
        let mut gated = vec![0.0f32; nvh * vd];
        for h in 0..nvh {
            let c = &core[h * vd..(h + 1) * vd];
            let scale = (c.iter().map(|v| v * v).sum::<f32>() / vd as f32 + cfg.rms_norm_eps)
                .sqrt()
                .recip();
            for (j, &cv) in c.iter().enumerate() {
                let i = h * vd + j;
                let v = cv * scale * norm_w.get(j).copied().unwrap_or(0.0) * sigmoid(z[i]);
                gated[i] = half_to_f32(crate::exl3::f32_to_half(v));
            }
        }
        self.linear(&gated, &format!("{base}.out_proj"))
    }

    fn full_attention(
        &mut self,
        layer: usize,
        state_idx: usize,
        pos: usize,
        x: &[f32],
        fp16_dense_staging: bool,
    ) -> Result<Vec<f32>, String> {
        use super::qwen4_moe::round_f16;

        // Owned clone: the attention capture mutates trace state mid-call.
        let cfg = self.core.config.clone();
        if pos >= self.core.context_size {
            return Err("position exceeds context size".into());
        }
        if cfg.rope_half() * 2 > cfg.indexer_head_dim {
            return Err("rotary width exceeds QSA indexer head dimension".into());
        }
        let total = pos + 1;
        let sparse = total > cfg.sparse_threshold();
        let stage_attention = sparse || fp16_dense_staging;
        let base = format!("{}.self_attn", self.layer_prefix(layer));
        // The upstream q/k/v projection destinations are FP16; V is rounded
        // at its only consumer, the FP16 cache write below.
        let mut qp = self.linear(x, &format!("{base}.q_proj"))?;
        let mut k = self.linear(x, &format!("{base}.k_proj"))?;
        let vp = self.linear(x, &format!("{base}.v_proj"))?;
        self.cap_attn(
            layer,
            pos,
            "qkv",
            qp.iter().chain(&k).chain(&vp).copied().collect(),
        );
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if qp.len() != 2 * nh * hd || k.len() != nkv * hd || vp.len() != nkv * hd {
            return Err(format!("layer {layer}: unexpected q/k/v projection shapes"));
        }
        if stage_attention {
            qp.iter_mut().chain(&mut k).for_each(|v| *v = round_f16(*v));
        }
        // Interleaved per-head [query | gate].
        let mut q = vec![0.0f32; nh * hd];
        let mut gate = vec![0.0f32; nh * hd];
        for h in 0..nh {
            q[h * hd..(h + 1) * hd].copy_from_slice(&qp[h * 2 * hd..h * 2 * hd + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qp[h * 2 * hd + hd..h * 2 * hd + 2 * hd]);
        }
        let qn = self.vector(&format!("{base}.q_norm.weight"))?;
        let kn = self.vector(&format!("{base}.k_norm.weight"))?;
        // Match rope.cu's BF16-weight branch: consume widened checkpoint
        // weights as-is, normalize and apply (weight + 1) in FP32, then
        // stage in FP16 before rotation. The widened loader does not retain
        // the dtype needed to dispatch the distinct FP16-weight branch.
        Self::grouped_rms_norm(&mut q, nh, hd, qn, cfg.rms_norm_eps);
        Self::grouped_rms_norm(&mut k, nkv, hd, kn, cfg.rms_norm_eps);
        self.cap_attn(layer, pos, "normed", q.iter().chain(&k).copied().collect());
        if stage_attention {
            q.iter_mut().chain(&mut k).for_each(|v| *v = round_f16(*v));
        }
        self.apply_attention_rope(&mut q, hd, nh, pos, stage_attention);
        self.apply_attention_rope(&mut k, hd, nkv, pos, stage_attention);
        self.cap_attn(layer, pos, "rope", q.iter().chain(&k).copied().collect());
        let kv = nkv * hd;
        {
            let st = &mut self.full_states[state_idx];
            for (dst, &src) in st.k[pos * kv..(pos + 1) * kv].iter_mut().zip(&k) {
                *dst = crate::exl3::f32_to_half(src);
            }
            for (dst, &src) in st.v[pos * kv..(pos + 1) * kv].iter_mut().zip(&vp[..kv]) {
                *dst = crate::exl3::f32_to_half(src);
            }
        }
        if self.trace_attn_layer == Some(layer) {
            let cache_values: Vec<f32> = {
                let st = &self.full_states[state_idx];
                st.k[..total * kv]
                    .iter()
                    .chain(&st.v[..total * kv])
                    .map(|&b| half_to_f32(b))
                    .collect()
            };
            self.cap_attn(layer, pos, "cache", cache_values);
        }
        // QSA indexer: project, cache raw key, compute pooled keys only
        // once sparse selection can engage.
        let idx_base = format!("{base}.indexer");
        let qk = self.linear(x, &format!("{idx_base}.index_qk_proj"))?;
        let idx_dim = cfg.indexer_head_dim;
        let idx_heads = cfg.indexer_n_heads;
        if qk.len() != (idx_heads + 1) * idx_dim {
            return Err(format!(
                "layer {layer}: unexpected indexer projection shape"
            ));
        }
        let mut idx_q = qk[..idx_heads * idx_dim].to_vec();
        let raw_k = &qk[idx_heads * idx_dim..];
        let iq_n = self.vector(&format!("{idx_base}.q_layernorm.weight"))?;
        if iq_n.len() != idx_dim {
            return Err(format!(
                "layer {layer}: unexpected indexer query norm shape"
            ));
        }
        idx_q.iter_mut().for_each(|v| *v = round_f16(*v));
        for head in idx_q.chunks_exact_mut(idx_dim) {
            qwen4_qsa::norm_head_f16(head, iq_n, cfg.rms_norm_eps);
        }
        self.apply_attention_rope(&mut idx_q, idx_dim, idx_heads, pos, true);
        {
            let st = &mut self.full_states[state_idx];
            for (dst, &src) in st.raw_k[pos * idx_dim..(pos + 1) * idx_dim]
                .iter_mut()
                .zip(raw_k.iter())
            {
                *dst = crate::exl3::f32_to_half(src);
            }
        }
        let selected: Vec<usize> = if sparse {
            let pooled = self.pooled_keys(state_idx, total)?;
            let scores =
                qwen4_qsa::scores(&idx_q, &pooled, idx_heads, idx_dim).map_err(str::to_string)?;
            let idx = qwen4_qsa::select_cuda_eager(
                &scores,
                pos,
                cfg.indexer_budget,
                cfg.indexer_compress_ratio,
            )
            .map_err(str::to_string)?;
            idx.into_iter()
                .filter(|&i| i >= 0)
                .map(|i| i as usize)
                .collect()
        } else {
            (0..total).collect()
        };
        let st = &self.full_states[state_idx];
        let k_f32: Vec<f32> = st.k[..total * kv].iter().map(|&b| half_to_f32(b)).collect();
        let v_f32: Vec<f32> = st.v[..total * kv].iter().map(|&b| half_to_f32(b)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let groups = nh / nkv;
        let mut out = vec![0.0f32; nh * hd];
        let mut sums = vec![0.0f32; nh];
        let mut scores = vec![0.0f32; selected.len()];
        for h in 0..nh {
            let kh = h / groups;
            for (t, &p) in selected.iter().enumerate() {
                let koff = p * kv + kh * hd;
                scores[t] = dot(&q[h * hd..(h + 1) * hd], &k_f32[koff..koff + hd]) * scale;
            }
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max).exp();
                sum += *s;
            }
            sums[h] = sum;
            for (t, &p) in scores.iter().enumerate() {
                // The sparse kernel uses FP16 unnormalized probabilities in
                // P·V, but an FP32 denominator. Approximate its online tiled
                // softmax with one global tile; dense stays scalar FP32.
                let a = if sparse { round_f16(p) } else { p / sum };
                let voff = selected[t] * kv + kh * hd;
                for d in 0..hd {
                    out[h * hd + d] += a * v_f32[voff + d];
                }
            }
        }
        self.cap_attn(layer, pos, "pre_gate", out.clone());
        for (h, &sum) in sums.iter().enumerate() {
            for d in 0..hd {
                let i = h * hd + d;
                let attn = if sparse { out[i] / sum } else { out[i] };
                // Eager mul_sigmoid_: FP16 attention, half exp/add/rcp,
                // then a half multiply. Host exp/rcp need not match CUDA.
                out[i] = if stage_attention {
                    let e = round_f16((-gate[i]).exp());
                    let g = round_f16(round_f16(1.0 + e).recip());
                    round_f16(round_f16(attn) * g)
                } else {
                    attn * sigmoid(gate[i])
                };
            }
        }
        self.cap_attn(layer, pos, "gated", out.clone());
        let result = self.linear(&out, &format!("{base}.o_proj"))?;
        self.cap_attn(layer, pos, "attn_out", result.clone());
        Ok(result)
    }

    fn cap_attn(&mut self, layer: usize, pos: usize, name: &str, values: Vec<f32>) {
        if self.trace_attn_layer == Some(layer) {
            if let Some(rows) = &mut self.trace_attn_rows {
                rows.push(serde_json::json!({"position": pos, "boundary": name, "values": values}));
            }
        }
    }

    fn pooled_keys(&self, state_idx: usize, total: usize) -> Result<Vec<f32>, String> {
        let cfg = &self.core.config;
        let cr = cfg.indexer_compress_ratio;
        let nb = total / cr;
        let dk = cfg.indexer_head_dim;
        if nb == 0 {
            return Ok(Vec::new());
        }
        let base = format!(
            "{}.self_attn.indexer",
            self.layer_prefix(self.full_layer_index(state_idx))
        );
        let kn_w = self.vector(&format!("{base}.k_layernorm.weight"))?;
        if kn_w.len() != dk {
            return Err("unexpected QSA pooled key norm shape".into());
        }
        let st = &self.full_states[state_idx];
        let mut pooled = vec![0.0f32; nb * dk];
        let half = cfg.rope_half();
        for (b, row) in pooled.chunks_exact_mut(dk).enumerate() {
            let start = b * cr;
            let rope = start * half..(start + 1) * half;
            qwen4_qsa::pool_key_f16(
                row,
                &st.raw_k[start * dk..(start + cr) * dk],
                kn_w,
                cfg.rms_norm_eps,
                &self.core.rope_cos[rope.clone()],
                &self.core.rope_sin[rope],
            );
        }
        Ok(pooled)
    }

    fn full_layer_index(&self, state_idx: usize) -> usize {
        self.core
            .config
            .layer_types
            .iter()
            .enumerate()
            .filter(|(_, t)| t.as_str() == "full_attention")
            .nth(state_idx)
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn layer_prefix(&self, layer: usize) -> String {
        format!("{}layers.{layer}", self.core.prefix)
    }

    fn moe_forward(
        &mut self,
        layer: usize,
        x: &[f32],
        cooperative_staging: bool,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.core.config;
        let base = self.layer_prefix(layer);
        let gate_name = format!("{base}.mlp.gate");
        let use_router_gemv = match std::env::var_os("EXLLAMA_QWEN4_ROUTER_GEMV") {
            None => false,
            Some(v) if v == "1" => true,
            Some(v) if v == "0" => false,
            Some(_) => return Err("EXLLAMA_QWEN4_ROUTER_GEMV must be 0 or 1 when present".into()),
        };
        let logits = if use_router_gemv {
            match self
                .core
                .weights
                .get(&gate_name)
                .or_else(|| self.core.weights.get(&format!("{gate_name}.weight")))
            {
                Some(w) => crate::model::qwen4_moe::routing_gemv_rows(x, w)?,
                None => self.linear(x, &gate_name)?,
            }
        } else {
            self.linear(x, &gate_name)?
        };
        let (selected, weights) = route(&logits, cfg.num_experts_per_tok)?;
        if let Some(rows) = &mut self.trace_router_rows {
            let mut row = serde_json::json!({"position":self.position, "layer":layer,
                "experts":selected, "weights":weights});
            if self.trace_router_detail {
                row["router_input"] = serde_json::json!(x);
                row["router_logits"] = serde_json::json!(logits);
            }
            rows.push(row);
        }
        let mut out = vec![0.0f32; cfg.hidden_size];
        for (&expert, &weight) in selected.iter().zip(&weights) {
            let ebase = format!("{base}.mlp.experts.{expert}");
            let gate_name = format!("{ebase}.gate_proj");
            let up_name = format!("{ebase}.up_proj");
            let down_name = format!("{ebase}.down_proj");
            let g = self.linear(x, &gate_name)?;
            let u = self.linear(x, &up_name)?;
            let y = match self.core.linears.get(&down_name) {
                Some(down)
                    if cooperative_staging
                        && self.core.linears.contains_key(&gate_name)
                        && self.core.linears.contains_key(&up_name) =>
                {
                    if g.len() != down.in_features() || u.len() != g.len() {
                        return Err(format!("{ebase}: unexpected packed expert shape"));
                    }
                    // Upstream's cooperative routed kernel activates in FP32
                    // and stores FP16 after the down input's signs/Hadamard.
                    let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                    down.matmul_with_fp16_rotated_input(&act, self.core.threads)
                }
                _ => self.linear(&gated_activation(&g, &u), &down_name)?,
            };
            for (o, v) in out.iter_mut().zip(y) {
                *o += weight * v;
            }
        }
        // Shared expert, gated by sigmoid(shared_expert_gate(x)).
        // Upstream runs it through the same cooperative kernel as the
        // routed experts (a single-slot launch), so the same FP32
        // activation + FP16-after-transform staging applies when
        // `cooperative_staging` is on.
        let sbase = format!("{base}.mlp.shared_expert");
        let gate_logit = self.linear(x, &format!("{base}.mlp.shared_expert_gate"))?;
        let g = self.linear(x, &format!("{sbase}.gate_proj"))?;
        let u = self.linear(x, &format!("{sbase}.up_proj"))?;
        let down_name = format!("{sbase}.down_proj");
        let y = match self.core.linears.get(&down_name) {
            Some(down)
                if cooperative_staging
                    && self
                        .core
                        .linears
                        .contains_key(&format!("{sbase}.gate_proj"))
                    && self.core.linears.contains_key(&format!("{sbase}.up_proj")) =>
            {
                if g.len() != down.in_features() || u.len() != g.len() {
                    return Err(format!("{sbase}: unexpected packed shared expert shape"));
                }
                let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                down.matmul_with_fp16_rotated_input(&act, self.core.threads)
            }
            _ => self.linear(&gated_activation(&g, &u), &down_name)?,
        };
        let scale = sigmoid(*gate_logit.first().ok_or("empty shared gate")?);
        for (o, v) in out.iter_mut().zip(y) {
            *o += scale * v;
        }
        Ok(out)
    }

    fn ple_forward(
        &mut self,
        layer: usize,
        token: u32,
        streams: &mut [f32],
        ple_short_rows: bool,
    ) -> Result<(), String> {
        use crate::exl3::diagnostic_f32_to_half;

        fn round_f16(v: f32) -> f32 {
            half_to_f32(diagnostic_f32_to_half(v))
        }

        // The CUDA shuffle-XOR reduction's lane-zero result needs only the
        // lower half of each stage, in descending offset order.
        fn reduce_xor(sums: &mut [[f32; 4]]) {
            let mut half = sums.len() / 2;
            while half != 0 {
                let (lo, hi) = sums.split_at_mut(half);
                for (a, b) in lo.iter_mut().zip(hi) {
                    for (dst, src) in a.iter_mut().zip(b) {
                        *dst += *src;
                    }
                }
                half /= 2;
            }
        }

        // ple_decode_fused_kernel: 256 logical threads, float4 columns,
        // then eight warp totals. The four sums are key², query², weighted
        // key-query dot, and value², in that order.
        fn fused_sums(
            key: &[f32],
            query: &[f32],
            value: &[f32],
            key_w: &[f32],
            query_w: &[f32],
        ) -> [f32; 4] {
            const THREADS: usize = 256;
            const WARP: usize = 32;
            let mut lanes = [[0.0f32; 4]; THREADS];
            for col in (0..key.len()).step_by(4) {
                let acc = &mut lanes[(col / 4) % THREADS];
                for j in col..col + 4 {
                    // CLAMP_FP16 uses fminf before fmaxf (NaN maps to +65504).
                    let k = if key[j].is_nan() {
                        65504.0
                    } else {
                        key[j].clamp(-65504.0, 65504.0)
                    };
                    let q = query[j];
                    let v = value[j];
                    acc[0] = k.mul_add(k, acc[0]);
                    acc[1] = q.mul_add(q, acc[1]);
                    acc[2] = (k * (key_w[j] + 1.0)).mul_add(q * (query_w[j] + 1.0), acc[2]);
                    acc[3] = v.mul_add(v, acc[3]);
                }
            }
            let mut warps = [[0.0f32; 4]; THREADS / WARP];
            for (warp, total) in lanes.as_chunks_mut::<WARP>().0.iter_mut().zip(&mut warps) {
                reduce_xor(warp);
                *total = warp[0];
            }
            reduce_xor(&mut warps);
            warps[0]
        }

        let cfg = &self.core.config;
        let d = cfg.hidden_size;
        let hc = cfg.hc_count * d;
        let short_rows = ple_short_rows && d.is_multiple_of(4);
        let idx = layer - 1;
        let table = self
            .core
            .ngram_tables
            .get(&idx)
            .ok_or("missing PLE ngram table")?
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut history: Vec<i64> = self
            .ple_states
            .get(&idx)
            .ok_or("missing PLE state")?
            .ids
            .clone();
        history.push(token as i64);
        // lookup returns one embedding for every supplied id, including the
        // carried context. The current token is the final row.
        let mut emb = table
            .lookup(&history, cfg.eos_token_id as i64, cfg.heads_per_ngram)?
            .into_iter()
            .last()
            .ok_or("PLE lookup returned no row")?;
        drop(table);
        // Upstream's n-gram output is converted to FP16 before projection.
        for value in &mut emb {
            *value = round_f16(*value);
        }
        let base = format!("{}.ple", self.layer_prefix(idx));
        let key_w = self.matrix(&format!("{base}.key_proj.weight"))?;
        let val_w = self.matrix(&format!("{base}.value_proj.weight"))?;
        let mut key = vec![0.0f32; hc];
        crate::tensor::matmul_t(&emb, 1, emb.len(), key_w, &mut key, self.core.threads);
        let mut value = vec![0.0f32; d];
        crate::tensor::matmul_t(&emb, 1, emb.len(), val_w, &mut value, self.core.threads);
        let kn_w = self.dense_data(&format!("{base}.norm_key.weight"))?;
        let qn_w = self.dense_data(&format!("{base}.norm_query.weight"))?;
        let cv_w = self.dense_data(&format!("{base}.norm_conv.weight"))?;
        let mut conv_w = self.vector(&format!("{base}.conv1d.weight"))?.to_vec();
        let eps = cfg.rms_norm_eps;
        let mut gated = vec![0.0f32; hc];
        let mut normed = vec![0.0f32; hc];
        if short_rows {
            if [kn_w.len(), qn_w.len(), cv_w.len()] != [hc; 3] {
                return Err(format!(
                    "layer {idx}: expected one PLE norm weight per channel"
                ));
            }
            for v in key.iter_mut().chain(&mut value).chain(&mut conv_w) {
                *v = round_f16(*v);
            }
            let gate_scale = (d as f64).sqrt().recip() as f32;
            let width = d as f32;
            for h in 0..cfg.hc_count {
                let row = h * d..(h + 1) * d;
                let [k2, q2, weighted_dot, v2] = fused_sums(
                    &key[row.clone()],
                    &streams[row.clone()],
                    &value,
                    &kn_w[row.clone()],
                    &qn_w[row],
                );
                let key_rms_factor = (k2 / width + eps).sqrt().recip();
                let query_rms_factor = (q2 / width + eps).sqrt().recip();
                let g = weighted_dot * (key_rms_factor * query_rms_factor) * gate_scale;
                // Match staging, not NVIDIA's approximate rsqrtf, __expf or __fdividef.
                let gate = sigmoid(ple_signed_sqrt(g));
                let conv_rms_factor = ((gate * gate * v2) / width + eps).sqrt().recip();
                for (j, &v) in value.iter().enumerate() {
                    let c = h * d + j;
                    gated[c] = gate * v;
                    normed[c] = round_f16((gated[c] * (cv_w[c] + 1.0)) * conv_rms_factor);
                }
            }
        } else {
            // Legacy scalar reference, not a port of upstream's wider-row kernels.
            for v in key.iter_mut().chain(&mut value) {
                *v = half_to_f32(crate::exl3::f32_to_half(*v));
            }
            Self::grouped_rms_norm(&mut key, cfg.hc_count, d, &kn_w, eps);
            let mut query = streams.to_vec();
            Self::grouped_rms_norm(&mut query, cfg.hc_count, d, &qn_w, eps);
            let gate_scale = (d as f32).sqrt().recip();
            for h in 0..cfg.hc_count {
                let row = h * d..(h + 1) * d;
                let g = dot(&query[row.clone()], &key[row]) * gate_scale;
                let signed = if g.is_nan() { g } else { ple_signed_sqrt(g) };
                let gate = sigmoid(signed);
                for (j, &v) in value.iter().enumerate() {
                    gated[h * d + j] = gate * v;
                }
            }
            normed.copy_from_slice(&gated);
            Self::grouped_rms_norm(&mut normed, cfg.hc_count, d, &cv_w, eps);
            for v in &mut normed {
                *v = half_to_f32(crate::exl3::f32_to_half(*v));
            }
        }
        let state = self.ple_states.get_mut(&idx).ok_or("missing PLE state")?;
        // Dilated causal depthwise conv over the normed gated values.
        let kernel = cfg.ple_conv_kernel_size;
        let dilation = cfg.ngram_size;
        let cap = (kernel - 1) * dilation;
        if conv_w.len() != hc * kernel {
            return Err(format!("layer {idx}: unexpected PLE conv1d.weight length"));
        }
        let mut conv_out = vec![0.0f32; hc];
        for c in 0..hc {
            conv_out[c] = ple_conv_channel(
                normed[c],
                &state.conv_hist,
                &conv_w[c * kernel..(c + 1) * kernel],
                c,
                dilation,
                short_rows,
            );
        }
        for (s, (g, c)) in streams.iter_mut().zip(gated.iter().zip(&conv_out)) {
            *s += g + c;
        }
        state.conv_hist.push(normed);
        if state.conv_hist.len() > cap {
            state.conv_hist.remove(0);
        }
        state.ids = history[history.len() - (cfg.ngram_size - 1)..].to_vec();
        Ok(())
    }

    fn forward_token(
        &mut self,
        token: u32,
        need_logits: bool,
        mma_staging: bool,
        decode_mix: bool,
        fold: bool,
        probe: PrecisionProbe,
    ) -> Result<Option<Vec<f32>>, String> {
        let use_decode = decode_mix && !mma_staging;
        let cfg = self.core.config.clone();
        if self.position >= self.core.context_size {
            return Err("position exceeds context size".into());
        }
        let pos = self.position;
        let mut streams = vec![0.0f32; cfg.hc_count * cfg.hidden_size];
        let emb = self.embedding_row(token)?;
        for stream in streams.chunks_exact_mut(cfg.hidden_size) {
            stream.copy_from_slice(&emb);
        }
        let mut full_idx = 0usize;
        let mut linear_idx = 0usize;
        // Previous site's (sublayer output, inject gates), folded into the
        // next site's decode mix. PLE insertions break the chain, as in
        // upstream's link_sites, so pending is flushed before PLE runs.
        // In MMA-staging mode the apply is not deferred and pending stays
        // empty.
        let mut pending: Option<(Vec<f32>, Vec<f32>)> = None;
        for layer in 0..cfg.num_layers {
            if cfg.ple_layer_ids.contains(&(layer + 1)) {
                if let Some((y, post)) = pending.take() {
                    self.hyper_apply(&mut streams, &post, &y)?;
                }
                self.ple_forward(layer + 1, token, &mut streams, probe.ple)?;
            }
            let prefix = format!("{}.attn_hyper_connection", self.layer_prefix(layer));
            let (post, mut mixed) = if use_decode {
                let pend = if fold { pending.take() } else { None };
                let (post, mixed, eff) = self.hyper_mix_decode(
                    &prefix,
                    &streams,
                    true,
                    pend.as_ref().map(|(y, p)| (y.as_slice(), p.as_slice())),
                )?;
                streams = eff;
                (post, mixed)
            } else {
                self.hyper_mix(&prefix, &streams, true, mma_staging)?
            };
            for value in &mut mixed {
                *value = half_to_f32(crate::exl3::diagnostic_f32_to_half(*value));
            }
            if self.trace_stage_layer == Some(layer) {
                if let Some(rows) = &mut self.trace_stage_rows {
                    rows.push(serde_json::json!({"position":pos, "stage":"gdn", "boundary":"input", "values":mixed}));
                }
            }
            let y = if cfg.is_full_layer(layer) {
                let y = self.full_attention(layer, full_idx, pos, &mixed, probe.attention)?;
                full_idx += 1;
                y
            } else {
                let y = self.gdn_forward(layer, linear_idx, &mixed)?;
                linear_idx += 1;
                y
            };
            if self.trace_stage_layer == Some(layer) {
                if let Some(rows) = &mut self.trace_stage_rows {
                    rows.push(serde_json::json!({"position":pos, "stage":"gdn", "boundary":"output", "values":y}));
                }
            }
            if use_decode && fold {
                pending = Some((y, post));
            } else {
                self.hyper_apply(&mut streams, &post, &y)?;
            }
            let prefix = format!("{}.mlp_hyper_connection", self.layer_prefix(layer));
            let (post, mut mixed) = if use_decode {
                let pend = if fold { pending.take() } else { None };
                let (post, mixed, eff) = self.hyper_mix_decode(
                    &prefix,
                    &streams,
                    true,
                    pend.as_ref().map(|(y, p)| (y.as_slice(), p.as_slice())),
                )?;
                streams = eff;
                (post, mixed)
            } else {
                self.hyper_mix(&prefix, &streams, true, mma_staging)?
            };
            for value in &mut mixed {
                *value = half_to_f32(crate::exl3::diagnostic_f32_to_half(*value));
            }
            if self.trace_stage_layer == Some(layer) {
                if let Some(rows) = &mut self.trace_stage_rows {
                    rows.push(serde_json::json!({"position":pos, "stage":"moe", "boundary":"input", "values":mixed}));
                }
            }
            let y = self.moe_forward(layer, &mixed, probe.moe)?;
            if self.trace_stage_layer == Some(layer) {
                if let Some(rows) = &mut self.trace_stage_rows {
                    rows.push(serde_json::json!({"position":pos, "stage":"moe", "boundary":"output", "values":y}));
                }
            }
            if use_decode && fold {
                pending = Some((y, post));
            } else {
                self.hyper_apply(&mut streams, &post, &y)?;
            }
            if let Some(rows) = &mut self.trace_rows {
                rows.push(serde_json::json!({"position": pos, "layer": layer,
                    "shape": [cfg.hc_count, cfg.hidden_size], "values": streams}));
            }
        }
        if !need_logits {
            // Flush a deferred folded apply so `streams` carries every
            // site's residual update into the next token, matching the
            // immediate-apply path.
            if let Some((y, post)) = pending.take() {
                self.hyper_apply(&mut streams, &post, &y)?;
            }
            self.position += 1;
            return Ok(None);
        }
        let mut collapsed = if use_decode {
            let pend = if fold { pending.take() } else { None };
            let (_, collapsed, _) = self.hyper_mix_decode(
                &format!("{}hyper_connection_mixer", self.core.prefix),
                &streams,
                false,
                pend.as_ref().map(|(y, p)| (y.as_slice(), p.as_slice())),
            )?;
            collapsed
        } else {
            let (_, collapsed) = self.hyper_mix(
                &format!("{}hyper_connection_mixer", self.core.prefix),
                &streams,
                false,
                mma_staging,
            )?;
            collapsed
        };
        for value in &mut collapsed {
            *value = half_to_f32(crate::exl3::diagnostic_f32_to_half(*value));
        }
        let mut logits = self.linear(&collapsed, "lm_head")?;
        if logits.len() != cfg.vocab_size {
            return Err(format!(
                "lm_head produced {} logits, expected {}",
                logits.len(),
                cfg.vocab_size
            ));
        }
        // The upstream head returns FP16, widened for consumption by the
        // host sampler. This is separate from the EXL3 dot's arithmetic.
        logits
            .iter_mut()
            .for_each(|v| *v = super::qwen4_moe::round_f16(*v));
        self.position += 1;
        Ok(Some(logits))
    }
}

impl Decoder for Qwen4 {
    fn spawn(&self) -> super::Model {
        Box::new(Qwen4::spawn_from(&self.core).expect("spawn Qwen4 instance"))
    }

    fn context_size(&self) -> usize {
        self.core.context_size
    }

    fn reset(&mut self) {
        let core = self.core.clone();
        *self = Qwen4::spawn_from(&core).expect("reset Qwen4 instance");
    }

    fn snapshot(&self) -> Snapshot {
        Box::new((
            self.position,
            self.gdn_states.clone(),
            self.full_states
                .iter()
                .map(|s| (s.k.clone(), s.v.clone(), s.raw_k.clone()))
                .collect::<Vec<_>>(),
            self.ple_states.clone(),
        ))
    }

    fn restore(&mut self, snapshot: &Snapshot) -> Result<(), String> {
        let (position, gdn, full, ple) = snapshot
            .downcast_ref::<(
                usize,
                Vec<State>,
                Vec<(Vec<u16>, Vec<u16>, Vec<u16>)>,
                HashMap<usize, PleState>,
            )>()
            .ok_or("Qwen4 snapshot type mismatch")?;
        if gdn.len() != self.gdn_states.len() || full.len() != self.full_states.len() {
            return Err("Qwen4 snapshot state count mismatch".into());
        }
        self.position = *position;
        self.gdn_states = gdn.clone();
        for (dst, (k, v, raw)) in self.full_states.iter_mut().zip(full) {
            dst.k = k.clone();
            dst.v = v.clone();
            dst.raw_k = raw.clone();
        }
        self.ple_states = ple.clone();
        Ok(())
    }

    fn advance(&mut self, ids: &[u32], need_logits: bool) -> Result<Vec<f32>, String> {
        if ids.is_empty() {
            return Err("advance requires a nonempty chunk".into());
        }
        // Diagnostic for upstream's Blackwell small-row MMA staging range.
        // Match the chunk size, not the current token position.
        let mma_staging = match std::env::var_os("EXLLAMA_QWEN4_HYPER_MMA_STAGING") {
            None => false,
            Some(v) if v == "1" => (3..=8).contains(&ids.len()),
            Some(_) => return Err("EXLLAMA_QWEN4_HYPER_MMA_STAGING must be 1 when present".into()),
        };
        // The scalar decode mix is now the default for single-token
        // passes (the five-row gate measured 277 violations with it
        // vs 796 with the legacy mix; FOLD=1 and FOLD=0 are bitwise
        // equivalent on the gate). `=0` restores the legacy scalar
        // mix. The scalar decode kernels are R == 1 only (upstream's
        // MMA path covers multi-token passes), so the mix applies only
        // to single-token passes. Production dispatch stays disabled
        // until the gate reaches zero violations.
        let decode_mix = match std::env::var_os("EXLLAMA_QWEN4_HYPER_DECODE") {
            None => ids.len() == 1,
            Some(v) if v == "1" => ids.len() == 1,
            Some(v) if v == "0" => false,
            Some(_) => return Err("EXLLAMA_QWEN4_HYPER_DECODE must be 0 or 1 when present".into()),
        };
        let fold = match std::env::var_os("EXLLAMA_QWEN4_HYPER_FOLD") {
            None => true,
            Some(v) if v == "1" => true,
            Some(v) if v == "0" => false,
            Some(_) => return Err("EXLLAMA_QWEN4_HYPER_FOLD must be 0 or 1 when present".into()),
        };
        let mut probe =
            PrecisionProbe::parse(std::env::var_os("EXLLAMA_QWEN4_CPU_STAGING").as_deref())?;
        probe.ple &= ids.len() <= 8;
        let result = (|| {
            let mut logits = Vec::new();
            for (i, &token) in ids.iter().enumerate() {
                if let Some(out) = self.forward_token(
                    token,
                    need_logits && i + 1 == ids.len(),
                    mma_staging,
                    decode_mix,
                    fold,
                    probe,
                )? {
                    logits = out;
                }
            }
            Ok(logits)
        })();
        // Token-major execution still models one prefill pass: keep every
        // layer's GDN recurrence in FP32 until all its rows have run.
        // Preserve the storage boundary even when a forward reports an error.
        for state in &mut self.gdn_states {
            state.finish_pass(0, 0)?;
        }
        result
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.core.config.eos_token_ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_CHECKPOINT; diagnostic only"]
    fn qwen4_ba_gemv_matches_naive_on_real_weights() {
        let dir = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_CHECKPOINT").expect("EXLLAMA_QWEN4_CHECKPOINT"),
        );
        let checkpoint = crate::exl3::Checkpoint::open(&dir, false).unwrap();
        let data = checkpoint
            .diagnostic_tensor(
                "model.language_model.layers.0.linear_attn.in_proj_b.weight",
                "F16",
                &[32, 2048],
            )
            .unwrap();
        let (n, k) = (32usize, 2048usize);
        let x: Vec<f32> = (0..k).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
        let got = ba_gemv_rows1(&x, &data, n, k);
        let mut max_abs = 0.0f32;
        for (col, &g) in got.iter().enumerate() {
            let expected: f32 = (0..k).map(|j| x[j] * data[col * k + j]).sum();
            max_abs = max_abs.max((g - expected).abs());
        }
        eprintln!("ba_gemv_rows1 vs naive dot on real in_proj_b: max_abs={max_abs:.9}");
    }

    #[test]
    fn ba_gemv_warp_matches_naive_dot_within_accumulation_noise() {
        let (n, k) = (32usize, 2048usize);
        let x: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.005)
            .collect();
        let y = ba_gemv_warp(&x, &w, n, k);
        for (col, &got) in y.iter().enumerate() {
            let expected: f32 = (0..k).map(|j| x[j] * w[col * k + j]).sum();
            assert!(
                (got - expected).abs() < 1e-4,
                "column {col}: {got} vs naive {expected}"
            );
        }
    }

    #[test]
    fn ba_gemv_rows1_matches_naive_dot_within_accumulation_noise() {
        let (n, k) = (32usize, 2048usize);
        let x: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.005)
            .collect();
        let y = ba_gemv_rows1(&x, &w, n, k);
        for (col, &got) in y.iter().enumerate() {
            let expected: f32 = (0..k).map(|j| x[j] * w[col * k + j]).sum();
            assert!(
                (got - expected).abs() < 1e-4,
                "column {col}: {got} vs naive {expected}"
            );
        }
    }

    fn config_json() -> Json {
        crate::json::parse(
            r#"{"architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{
            "model_type":"qwen4_moe_text","num_hidden_layers":2,
            "layer_types":["linear_attention","full_attention"],
            "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
            "hidden_size":8,"vocab_size":16,"num_experts":2,"num_experts_per_tok":1,
            "moe_intermediate_size":4,"shared_expert_intermediate_size":4,
            "hc_count":2,"hc_lowrank":2,"rms_norm_eps":1e-6,"rope_theta":10000,
            "partial_rotary_factor":0.5,"linear_conv_kernel_dim":2,
            "linear_num_key_heads":1,"linear_num_value_heads":2,
            "linear_key_head_dim":2,"linear_value_head_dim":2,
            "output_gate_type":"sigmoid","indexer_budget":4,"indexer_compress_ratio":4,
            "indexer_head_dim":2,"indexer_kv_heads":1,"indexer_n_heads":1,
            "ple_layer_ids":[],"ngram_size":2,"heads_per_ngram":1,
            "eos_token_id":0}}"#,
        )
        .unwrap()
    }

    #[test]
    fn parses_and_validates_qwen4_config() {
        let cfg = parse_config(&config_json()).unwrap();
        assert_eq!(cfg.num_layers, 2);
        assert!(cfg.is_full_layer(1));
        assert_eq!(cfg.rotary_dim(), 2);
        let mut bad = config_json();
        bad["text_config"]["num_experts_per_tok"] = Json::from(3);
        assert!(parse_config(&bad).is_err());
    }

    fn synthetic_core() -> Arc<ModelCore> {
        let cfg = parse_config(&config_json()).unwrap();
        let mut weights: HashMap<String, Matrix> = HashMap::new();
        let fill = |rows: usize, cols: usize| -> Matrix {
            Matrix::from_vec(
                rows,
                cols,
                (0..rows * cols)
                    .map(|i| ((i % 7) as f32 - 3.0) * 0.01)
                    .collect(),
            )
        };
        let mut vectors: HashMap<String, Vec<f32>> = HashMap::new();
        let mut put = |name: &str, rows: usize, cols: usize| {
            weights.insert(name.to_owned(), fill(rows, cols));
        };
        put("model.language_model.embed_tokens.weight", 16, 8);
        for layer in 0..2 {
            let base = format!("model.language_model.layers.{layer}");
            for site in ["attn_hyper_connection", "mlp_hyper_connection"] {
                put(&format!("{base}.{site}.hc_norm.weight"), 2, 8);
                put(
                    &format!("{base}.{site}.input_mix_weight_down.weight"),
                    2,
                    16,
                );
                put(&format!("{base}.{site}.input_mix_weight_up.weight"), 16, 2);
                put(&format!("{base}.{site}.block_inject_weight.weight"), 2, 16);
            }
            if layer == 0 {
                let b = format!("{base}.linear_attn");
                put(&format!("{b}.in_proj_qkv.weight"), 8, 8);
                put(&format!("{b}.in_proj_z.weight"), 4, 8);
                put(&format!("{b}.in_proj_b.weight"), 2, 8);
                put(&format!("{b}.in_proj_a.weight"), 2, 8);
                put(&format!("{b}.out_proj.weight"), 8, 4);
                vectors.insert(format!("{b}.conv1d.weight"), vec![0.1; 16]);
                vectors.insert(format!("{b}.A_log"), vec![0.0; 2]);
                vectors.insert(format!("{b}.dt_bias"), vec![0.0; 2]);
                vectors.insert(format!("{b}.norm.weight"), vec![0.0; 2]);
            } else {
                let b = format!("{base}.self_attn");
                put(&format!("{b}.q_proj.weight"), 16, 8);
                put(&format!("{b}.k_proj.weight"), 4, 8);
                put(&format!("{b}.v_proj.weight"), 4, 8);
                put(&format!("{b}.o_proj.weight"), 8, 8);
                vectors.insert(format!("{b}.q_norm.weight"), vec![0.0; 4]);
                vectors.insert(format!("{b}.k_norm.weight"), vec![0.0; 4]);
                put(&format!("{b}.indexer.index_qk_proj.weight"), 4, 8);
                vectors.insert(format!("{b}.indexer.q_layernorm.weight"), vec![0.0; 2]);
                vectors.insert(format!("{b}.indexer.k_layernorm.weight"), vec![0.0; 2]);
            }
            put(&format!("{base}.mlp.gate.weight"), 2, 8);
            for expert in 0..2 {
                let e = format!("{base}.mlp.experts.{expert}");
                put(&format!("{e}.gate_proj.weight"), 4, 8);
                put(&format!("{e}.up_proj.weight"), 4, 8);
                put(&format!("{e}.down_proj.weight"), 8, 4);
            }
            let s = format!("{base}.mlp.shared_expert");
            put(&format!("{s}.gate_proj.weight"), 4, 8);
            put(&format!("{s}.up_proj.weight"), 4, 8);
            put(&format!("{s}.down_proj.weight"), 8, 4);
            put(&format!("{base}.mlp.shared_expert_gate.weight"), 1, 8);
        }
        let mixer = "model.language_model.hyper_connection_mixer";
        put(&format!("{mixer}.hc_norm.weight"), 2, 8);
        put(&format!("{mixer}.input_mix_weight_down.weight"), 2, 16);
        put(&format!("{mixer}.input_mix_weight_up.weight"), 16, 2);
        put("lm_head.weight", 16, 8);
        // Embedding must be an fp16 table for embedding_row.
        let emb = weights
            .remove("model.language_model.embed_tokens.weight")
            .unwrap();
        let mut embeddings_f16 = HashMap::new();
        embeddings_f16.insert(
            "model.language_model.embed_tokens.weight".to_owned(),
            crate::tensor::F16Matrix {
                rows: emb.rows,
                cols: emb.cols,
                data: emb
                    .data
                    .iter()
                    .map(|&v| crate::exl3::f32_to_half(v))
                    .collect(),
            },
        );
        let inv_freq: Vec<f32> = (0..cfg.rope_half())
            .map(|d| {
                1.0 / cfg
                    .rope_theta
                    .powf(2.0 * d as f32 / cfg.rotary_dim() as f32)
            })
            .collect();
        let (rope_cos, rope_sin) = crate::rope::tables(16, cfg.rope_half(), &inv_freq, 1.0);
        let gdn_geo = Geometry::new(1, 1, 2, 2, 2, 2, 0).unwrap();
        Arc::new(ModelCore {
            config: cfg,
            prefix: "model.language_model.".to_owned(),
            weights,
            embeddings_f16,
            linears: HashMap::new(),
            vectors,
            threads: 1,
            context_size: 16,
            rope_cos,
            rope_sin,
            gdn_template: State::new(gdn_geo, RecurrentDtype::F16).unwrap(),
            ngram_tables: HashMap::new(),
        })
    }

    #[test]
    fn precision_probes_are_opt_in_and_selectable_independently() {
        let flags = |value: Option<&str>| {
            let p = PrecisionProbe::parse(value.map(std::ffi::OsStr::new)).unwrap();
            (p.attention, p.ple, p.moe)
        };
        assert_eq!(flags(None), (false, false, false));
        assert_eq!(flags(Some("attention")), (true, false, false));
        assert_eq!(flags(Some("ple")), (false, true, false));
        assert_eq!(flags(Some("moe")), (false, false, true));
        assert_eq!(flags(Some("all")), (true, true, true));
        assert!(PrecisionProbe::parse(Some(std::ffi::OsStr::new("1"))).is_err());
    }

    #[test]
    fn synthetic_forward_produces_finite_logits_and_roundtrips_state() {
        let core = synthetic_core();
        let mut model = Qwen4::spawn_from(&core).unwrap();
        let logits = model.advance(&[1, 2, 3], true).unwrap();
        assert_eq!(logits.len(), 16);
        assert!(logits.iter().all(|&v| {
            v.is_finite() && super::super::qwen4_moe::round_f16(v).to_bits() == v.to_bits()
        }));
        let snap = model.snapshot();
        let first = model.advance(&[4], true).unwrap();
        model.restore(&snap).unwrap();
        let replay = model.advance(&[4], true).unwrap();
        assert_eq!(first, replay);
        model.reset();
        assert_eq!(model.position, 0);
    }

    #[test]
    fn synthetic_sparse_qsa_roundtrips_across_the_dense_threshold() {
        let core = synthetic_core();
        assert_eq!(core.config.sparse_threshold(), 7);
        let mut model = Qwen4::spawn_from(&core).unwrap();
        model.advance(&[1, 2, 3, 4, 5, 6, 7], false).unwrap();
        let before_sparse = model.snapshot();
        let expected = model.advance(&[8, 9], true).unwrap();
        assert_eq!(expected.len(), 16);
        assert!(expected.iter().all(|v| v.is_finite()));
        let mut restored = Qwen4::spawn_from(&core).unwrap();
        restored.restore(&before_sparse).unwrap();
        let actual = restored.advance(&[8, 9], true).unwrap();
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    /// Real-checkpoint parity gate: replay the pinned upstream full-logit
    /// fixture captured by `tests/qwen4_upstream_oracle.py` (prefill of
    /// the first three ids, then one-token decodes). Argmax must match at
    /// every position and logits must stay within the predeclared bound
    /// `abs(error) <= 0.01 + 0.02 * abs(reference)`. Requires
    /// `EXLLAMA_QWEN4_CHECKPOINT` and `EXLLAMA_QWEN4_ORACLE`.
    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_CHECKPOINT and EXLLAMA_QWEN4_ORACLE"]
    fn qwen4_real_checkpoint_logits_match_upstream_oracle() {
        let dir = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_CHECKPOINT").expect("EXLLAMA_QWEN4_CHECKPOINT"),
        );
        let fixture: serde_json::Value = serde_json::from_slice(
            &std::fs::read(std::env::var_os("EXLLAMA_QWEN4_ORACLE").expect("EXLLAMA_QWEN4_ORACLE"))
                .unwrap(),
        )
        .unwrap();
        let ids: Vec<u32> = fixture["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(ids, [9419, 11, 1814, 0, 198, 64, 65, 66]);
        let raw = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let cfg = crate::json::parse(&raw).unwrap();
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let loaded = Qwen4::load(
            &dir,
            &cfg,
            "Qwen4MoeForConditionalGeneration",
            2048,
            threads,
            // Packed trellis only: fp16 decode caches for all 256 experts
            // per layer exceed host RAM.
            "packed",
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let mut decoder = loaded.decoder;
        decoder.advance(&ids[..3], false).unwrap();
        let expected = fixture["logits"].as_array().unwrap();
        assert_eq!(expected.len(), ids.len() - 3);
        let trace_path = std::env::var_os("EXLLAMA_QWEN4_TRACE");
        let stage_path = std::env::var_os("EXLLAMA_QWEN4_STAGE_TRACE");
        let prefill_path = std::env::var_os("EXLLAMA_QWEN4_PREFILL_TRACE");
        let mut baseline_logits = Vec::new();
        let mut total_violations = 0usize;
        let mut argmax_mismatches = 0usize;
        for (row, &token) in ids[3..].iter().enumerate() {
            let actual = decoder.advance(&[token], true).unwrap();
            if trace_path.is_some()
                || stage_path.is_some()
                || prefill_path.is_some()
                || std::env::var_os("EXLLAMA_QWEN4_ATTN_TRACE").is_some()
            {
                baseline_logits.push(actual.clone());
            }
            let reference: Vec<f32> = expected[row]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(actual.len(), reference.len(), "row {row} vocab mismatch");
            let argmax = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0
            };
            assert!(actual.iter().chain(&reference).all(|v| v.is_finite()));
            let actual_argmax = argmax(&actual);
            let reference_argmax = argmax(&reference);
            argmax_mismatches += usize::from(actual_argmax != reference_argmax);
            let mut violations = 0usize;
            let mut max_abs = 0.0f32;
            for (&a, &r) in actual.iter().zip(&reference) {
                let error = (a - r).abs();
                max_abs = max_abs.max(error);
                violations += usize::from(error > 0.01 + 0.02 * r.abs());
            }
            total_violations += violations;
            eprintln!(
                "position {}: argmax rust={} upstream={} max_abs={:.6} violations={}/{}",
                row + 3,
                actual_argmax,
                reference_argmax,
                max_abs,
                violations,
                actual.len()
            );
        }
        if let Some(path) = trace_path {
            use std::io::Write;
            let path = std::path::PathBuf::from(path);
            let mut traced = decoder.spawn();
            traced.advance(&ids[..3], false).unwrap();
            let model = (&mut *traced as &mut dyn std::any::Any)
                .downcast_mut::<Qwen4>()
                .expect("Qwen4 decoder");
            model.trace_rows = Some(Vec::new());
            model.trace_router_rows = Some(Vec::new());
            model.trace_router_detail = match std::env::var_os("EXLLAMA_QWEN4_ROUTER_DETAIL") {
                None => false,
                Some(value) if value == "1" => true,
                Some(_) => panic!("EXLLAMA_QWEN4_ROUTER_DETAIL must be 1 when present"),
            };
            let router_detail = model.trace_router_detail;
            for (row, &token) in ids[3..].iter().enumerate() {
                let traced_logits = traced.advance(&[token], true).unwrap();
                assert_eq!(traced_logits.len(), baseline_logits[row].len());
                assert!(
                    traced_logits
                        .iter()
                        .zip(&baseline_logits[row])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "Rust trace control failed at row {row}"
                );
            }
            let model = (&mut *traced as &mut dyn std::any::Any)
                .downcast_mut::<Qwen4>()
                .expect("Qwen4 decoder");
            let mut trace = serde_json::json!({"schema":"qwen4-layer-trace-v1", "ids":ids,
                "prefill_length":3, "num_layers":model.core.config.num_layers,
                "streams":model.core.config.hc_count, "hidden_size":model.core.config.hidden_size,
                "control":"bitwise logits match", "rows":model.trace_rows.take().unwrap(),
                "router_rows":model.trace_router_rows.take().unwrap()});
            if router_detail {
                trace["router_detail"] = serde_json::json!(true);
            }
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .unwrap();
            serde_json::to_writer(&mut file, &trace).unwrap();
            file.flush().unwrap();
            eprintln!("Rust trace-on/off control: all logits bitwise identical");
        }
        if let Some(path) = stage_path {
            use std::io::Write;
            let layer: usize = std::env::var("EXLLAMA_QWEN4_STAGE_LAYER")
                .unwrap_or_else(|_| "0".into())
                .parse()
                .expect("EXLLAMA_QWEN4_STAGE_LAYER must be a nonnegative integer");
            let mut traced = decoder.spawn();
            let model = (&mut *traced as &mut dyn std::any::Any)
                .downcast_mut::<Qwen4>()
                .expect("Qwen4 decoder");
            assert!(
                layer < model.core.config.num_layers && !model.core.config.is_full_layer(layer),
                "stage trace requires a GDN layer"
            );
            model.trace_stage_rows = Some(Vec::new());
            model.trace_stage_layer = Some(layer);
            model.trace_router_rows = Some(Vec::new());
            traced.advance(&ids[..3], false).unwrap();
            let traced_logits = traced.advance(&ids[3..4], true).unwrap();
            assert_eq!(traced_logits.len(), baseline_logits[0].len());
            assert!(
                traced_logits
                    .iter()
                    .zip(&baseline_logits[0])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "Rust stage trace control failed"
            );
            let model = (&mut *traced as &mut dyn std::any::Any)
                .downcast_mut::<Qwen4>()
                .expect("Qwen4 decoder");
            let hidden = model.core.config.hidden_size;
            let captured = model.trace_stage_rows.take().unwrap();
            let router_rows: Vec<serde_json::Value> = model.trace_router_rows.take().unwrap().into_iter()
                .filter(|r| r["layer"] == layer)
                .map(|r| serde_json::json!({"phase":if r["position"].as_u64().unwrap() < 3 {"prefill"} else {"decode"},
                    "position":r["position"], "experts":r["experts"], "weights":r["weights"]}))
                .collect();
            assert_eq!(router_rows.len(), 4);
            assert_eq!(captured.len(), 16);
            let mut rows = Vec::new();
            for (phase, positions) in [("prefill", 0..3), ("decode", 3..4)] {
                for stage in ["gdn", "moe"] {
                    for boundary in ["input", "output"] {
                        let mut values = Vec::new();
                        for pos in positions.clone() {
                            let row = captured
                                .iter()
                                .find(|r| {
                                    r["position"] == pos
                                        && r["stage"] == stage
                                        && r["boundary"] == boundary
                                })
                                .expect("missing stage row");
                            let row_values = row["values"].as_array().unwrap();
                            assert_eq!(row_values.len(), hidden);
                            values.extend(row_values.iter().cloned());
                        }
                        rows.push(serde_json::json!({"phase":phase,"stage":stage,"boundary":boundary,
                            "shape":[1,positions.len(),hidden], "dtype":if boundary == "input" {"float16"} else {"float32"}, "values":values}));
                    }
                }
            }
            let control = serde_json::json!({"shape":[1,1,baseline_logits[0].len()],"dtype":"float32","values":baseline_logits[0]});
            let trace = serde_json::json!({"schema":"qwen4-stage-trace-v1","ids":&ids[..4],
                "prefill_length":3,"layer":layer,"hidden_size":hidden,"rows":rows, "router_rows":router_rows,
                "control_logits":control,"traced_logits":control,"control_pass":true});
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .unwrap();
            serde_json::to_writer(&mut file, &trace).unwrap();
            file.flush().unwrap();
            eprintln!("Rust stage trace-on/off control: logits bitwise identical");
        }
        if let Some(path) = std::env::var_os("EXLLAMA_QWEN4_ATTN_TRACE") {
            use std::io::Write;
            let layer: usize = std::env::var("EXLLAMA_QWEN4_ATTN_LAYER")
                .unwrap_or_else(|_| "23".into())
                .parse()
                .expect("EXLLAMA_QWEN4_ATTN_LAYER must be a nonnegative integer");
            let mut traced = decoder.spawn();
            let model = (&mut *traced as &mut dyn std::any::Any)
                .downcast_mut::<Qwen4>()
                .expect("Qwen4 decoder");
            assert!(
                layer < model.core.config.num_layers,
                "trace layer out of range"
            );
            // Internal attention boundaries are captured for full layers
            // only; stage boundaries are captured for any layer.
            if model.core.config.is_full_layer(layer) {
                model.trace_attn_rows = Some(Vec::new());
                model.trace_attn_layer = Some(layer);
            }
            model.trace_stage_rows = Some(Vec::new());
            model.trace_stage_layer = Some(layer);
            traced.advance(&ids[..3], false).unwrap();
            for (row, &token) in ids[3..].iter().enumerate() {
                let traced_logits = traced.advance(&[token], true).unwrap();
                assert!(
                    traced_logits
                        .iter()
                        .zip(&baseline_logits[row])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "Rust attention trace control failed at row {row}"
                );
            }
            let model = (&mut *traced as &mut dyn std::any::Any)
                .downcast_mut::<Qwen4>()
                .expect("Qwen4 decoder");
            let trace = serde_json::json!({"schema":"qwen4-attn-trace-v1", "ids":ids,
                "prefill_length":3, "layer":layer, "control":"bitwise logits match",
                "attn_rows":model.trace_attn_rows.take().unwrap_or_default(),
                "stage_rows":model.trace_stage_rows.take().unwrap()});
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .unwrap();
            serde_json::to_writer(&mut file, &trace).unwrap();
            file.flush().unwrap();
            eprintln!("Rust attention trace-on/off control: logits bitwise identical");
        }
        if let Some(path) = prefill_path {
            use std::io::Write;
            let mut traced = decoder.spawn();
            let model = (&mut *traced as &mut dyn std::any::Any)
                .downcast_mut::<Qwen4>()
                .expect("Qwen4 decoder");
            model.trace_rows = Some(Vec::new());
            traced.advance(&ids[..3], false).unwrap();
            let model = (&mut *traced as &mut dyn std::any::Any)
                .downcast_mut::<Qwen4>()
                .expect("Qwen4 decoder");
            let rows = model.trace_rows.take().unwrap();
            let num_layers = model.core.config.num_layers;
            let streams = model.core.config.hc_count;
            let hidden_size = model.core.config.hidden_size;
            assert_eq!(rows.len(), 3 * num_layers);
            let terminal: usize = std::env::var("EXLLAMA_QWEN4_PREFILL_TERMINAL")
                .expect("EXLLAMA_QWEN4_PREFILL_TERMINAL is required")
                .parse()
                .expect("invalid prefill terminal layer");
            assert!(terminal > 0 && terminal < num_layers);
            let rows: Vec<serde_json::Value> = rows
                .into_iter()
                .filter_map(|mut row| {
                    let layer = row["layer"].as_u64().unwrap() as usize;
                    if layer >= terminal {
                        return None;
                    }
                    row["dtype"] = serde_json::json!("float32");
                    Some(row)
                })
                .collect();
            assert_eq!(rows.len(), 3 * terminal);
            let traced_logits = traced.advance(&ids[3..4], true).unwrap();
            assert_eq!(traced_logits.len(), baseline_logits[0].len());
            assert!(
                traced_logits
                    .iter()
                    .zip(&baseline_logits[0])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "Rust prefill trace control failed"
            );
            let control = serde_json::json!({"shape":[1,1,baseline_logits[0].len()],"dtype":"float32","values":baseline_logits[0]});
            let trace = serde_json::json!({"schema":"qwen4-prefill-trace-v1",
                "ids":&ids[..4], "prefill_length":3, "num_layers":num_layers,
                "streams":streams, "hidden_size":hidden_size, "terminal_layer":terminal, "rows":rows,
                "control_logits":control, "traced_logits":control, "control_pass":true});
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .unwrap();
            serde_json::to_writer(&mut file, &trace).unwrap();
            file.flush().unwrap();
            eprintln!("Rust prefill trace-on/off control: logits bitwise identical");
        }
        assert_eq!(argmax_mismatches, 0, "argmax parity failures");
        assert_eq!(total_violations, 0, "logit bound violations");
    }

    /// Same-input router and combined MoE output screen using actual fused
    /// upstream boundaries, not intermediate expert values. See stage trace README.
    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_CHECKPOINT and EXLLAMA_QWEN4_ROUTER_PROBE"]
    fn qwen4_layer12_captured_router_input_screen() {
        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_CHECKPOINT").expect("EXLLAMA_QWEN4_CHECKPOINT"),
        );
        let fixture: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                std::env::var_os("EXLLAMA_QWEN4_ROUTER_PROBE").expect("EXLLAMA_QWEN4_ROUTER_PROBE"),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(fixture["schema"], "qwen4-stage-trace-v1");
        assert_eq!(fixture["layer"], 12);
        assert_eq!(fixture["ids"], serde_json::json!([9419, 11, 1814, 0]));
        assert_eq!(fixture["control_pass"], true);
        assert_eq!(
            fixture["checkpoint_config_sha256"],
            "afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02"
        );
        let mut digest = crate::kv_fingerprint::Sha256::new();
        digest.update(&std::fs::read(root.join("config.json")).unwrap());
        let actual_hash: String = digest.finish().iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            actual_hash,
            fixture["checkpoint_config_sha256"].as_str().unwrap()
        );
        let checkpoint = Checkpoint::open(&root, false).unwrap();
        let matrix = Matrix::from_vec(
            256,
            2048,
            checkpoint
                .diagnostic_tensor(
                    "model.language_model.layers.12.mlp.gate.weight",
                    "F16",
                    &[256, 2048],
                )
                .unwrap(),
        );
        let rows = fixture["router_rows"].as_array().unwrap();
        assert_eq!(rows.len(), 4);
        // Load just the real MoE's weights. The synthetic shell supplies
        // unused decoder state; only the real layer's MoE call is executed.
        let prefix = "model.language_model.layers.12.mlp.";
        let host = checkpoint
            .load_host(
                &WeightSelection {
                    include: &|name| name.starts_with(prefix),
                    embeddings: &[],
                },
                "packed",
            )
            .unwrap();
        let mut core = synthetic_core();
        let partial = Arc::get_mut(&mut core).unwrap();
        partial.config.hidden_size = 2048;
        partial.config.num_experts_per_tok = 8;
        partial.weights = host.weights;
        partial.linears = host.linears;
        let mut model = Qwen4::spawn_from(&core).unwrap();
        model.trace_router_rows = Some(Vec::new());
        let stage_rows = fixture["rows"].as_array().unwrap();
        let mut output_violations = 0usize;
        let mut id_mismatches = 0usize;
        let mut score_violations = 0usize;
        let mut weight_violations = 0usize;
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row["position"], i);
            let (phase, phase_rows, phase_row) = if i < 3 {
                ("prefill", 3, i)
            } else {
                ("decode", 1, 0)
            };
            assert_eq!(row["phase"], phase);
            let input = &row["router_input"];
            let reference = &row["router_logits"];
            assert_eq!(input["dtype"], "float16");
            assert_eq!(input["shape"], serde_json::json!([2048]));
            assert_eq!(reference["dtype"], "float32");
            assert_eq!(reference["shape"], serde_json::json!([256]));
            let values = |v: &serde_json::Value| -> Vec<f32> {
                v["values"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect()
            };
            let x = values(input);
            let expected = values(reference);
            assert_eq!((x.len(), expected.len()), (2048, 256));
            assert!(x.iter().chain(&expected).all(|v| v.is_finite()));
            assert!(x
                .iter()
                .all(
                    |v| half_to_f32(crate::exl3::diagnostic_f32_to_half(*v)).to_bits()
                        == v.to_bits()
                ));
            let logits = super::super::qwen4_moe::apply(&matrix, &x);
            let (selected, weights) = route(&logits, 8).unwrap();
            let ids: Vec<usize> = row["experts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let reference_weights: Vec<f32> = row["weights"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(ids.len(), 8);
            assert_eq!(reference_weights.len(), 8);
            assert!(reference_weights.iter().all(|v| v.is_finite()));
            id_mismatches += usize::from(ids != selected);
            model.position = i;
            let probe =
                PrecisionProbe::parse(std::env::var_os("EXLLAMA_QWEN4_CPU_STAGING").as_deref())
                    .unwrap();
            let out = model.moe_forward(12, &x, probe.moe).unwrap();
            let integrated = model.trace_router_rows.as_mut().unwrap().pop().unwrap();
            id_mismatches += usize::from(integrated["experts"] != row["experts"]);
            for (a, &b) in integrated["weights"]
                .as_array()
                .unwrap()
                .iter()
                .zip(&reference_weights)
            {
                weight_violations +=
                    usize::from((a.as_f64().unwrap() as f32 - b).abs() > 0.001 + 0.01 * b.abs());
            }
            let target = stage_rows
                .iter()
                .find(|r| r["phase"] == phase && r["stage"] == "moe" && r["boundary"] == "output")
                .unwrap();
            assert_eq!(target["dtype"], "float32");
            assert_eq!(target["shape"], serde_json::json!([1, phase_rows, 2048]));
            let target = values(target);
            assert_eq!(target.len(), phase_rows * 2048);
            let target = &target[phase_row * 2048..(phase_row + 1) * 2048];
            assert_eq!(out.len(), target.len());
            let (mut max_output, mut squares, mut violations) = (0.0f32, 0.0f64, 0usize);
            for (&a, &b) in out.iter().zip(target) {
                assert!(a.is_finite() && b.is_finite());
                let error = (a - b).abs();
                max_output = max_output.max(error);
                squares += f64::from(error).powi(2);
                violations += usize::from(error > 0.01 + 0.02 * b.abs());
            }
            output_violations += violations;
            eprintln!("position={i} same-input MoE max_abs={max_output:.9} rms={:.9} violations={violations}", (squares / out.len() as f64).sqrt());
            let mut max_error = 0.0f32;
            for (&a, &b) in logits.iter().zip(&expected) {
                let error = (a - b).abs();
                max_error = max_error.max(error);
                score_violations += usize::from(error > 0.005 + 0.01 * b.abs());
            }
            for (&a, &b) in weights.iter().zip(&reference_weights) {
                weight_violations += usize::from((a - b).abs() > 0.001 + 0.01 * b.abs());
            }
            let mut sorted = expected.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            eprintln!("position={i} rust={selected:?} upstream={ids:?} max_score_abs={max_error:.9} upstream_cutoff_margin={:.9}", sorted[7]-sorted[8]);
        }
        assert_eq!(id_mismatches, 0, "router IDs mismatch");
        assert_eq!(score_violations, 0, "router score bound violations");
        assert_eq!(weight_violations, 0, "router weight bound violations");
        assert_eq!(output_violations, 0, "combined MoE output bound violations");
    }

    /// Same-stream hyperconnection diagnostic; compares scalar reference and
    /// half-rounded norm-weight variants to actual fused upstream outputs.
    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_CHECKPOINT and EXLLAMA_QWEN4_HYPER_PROBE"]
    fn qwen4_layer12_captured_hyper_input_screen() {
        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_CHECKPOINT").expect("EXLLAMA_QWEN4_CHECKPOINT"),
        );
        let fixture: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                std::env::var_os("EXLLAMA_QWEN4_HYPER_PROBE").expect("EXLLAMA_QWEN4_HYPER_PROBE"),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(fixture["schema"], "qwen4-stage-trace-v1");
        assert_eq!(fixture["layer"], 12);
        assert_eq!(fixture["ids"], serde_json::json!([9419, 11, 1814, 0]));
        assert_eq!(fixture["control_pass"], true);
        let config_hash = "afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02";
        assert_eq!(fixture["checkpoint_config_sha256"], config_hash);
        let mut digest = crate::kv_fingerprint::Sha256::new();
        digest.update(&std::fs::read(root.join("config.json")).unwrap());
        assert_eq!(
            digest
                .finish()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            config_hash
        );
        let checkpoint = Checkpoint::open(&root, false).unwrap();
        let name = "model.language_model.layers.12.attn_hyper_connection";
        let read = |suffix: &str, shape: &[usize]| {
            checkpoint
                .diagnostic_tensor(&format!("{name}.{suffix}"), "F16", shape)
                .unwrap()
        };
        let norm_raw = read("hc_norm.weight", &[8192]);
        let down = read("input_mix_weight_down.weight", &[256, 8192]);
        let up = read("input_mix_weight_up.weight", &[8192, 256]);
        let inject = read("block_inject_weight.weight", &[4, 8192]);
        let norm_full: Vec<f32> = norm_raw.iter().map(|v| v + 1.0).collect();
        let norm_half: Vec<f32> = norm_full
            .iter()
            .map(|&v| half_to_f32(crate::exl3::diagnostic_f32_to_half(v)))
            .collect();
        let stages = fixture["rows"].as_array().unwrap();
        let streams = fixture["previous_stream_rows"].as_array().unwrap();
        assert_eq!(streams.len(), 2);
        let mut primary_bit_failures = 0usize;
        let mut primary_bound_failures = 0usize;
        for (phase, count) in [("prefill", 3usize), ("decode", 1)] {
            let s = streams.iter().find(|r| r["phase"] == phase).unwrap();
            assert_eq!(s["dtype"], "float32");
            assert_eq!(s["shape"], serde_json::json!([1, count, 4, 2048]));
            let target = stages
                .iter()
                .find(|r| r["phase"] == phase && r["stage"] == "gdn" && r["boundary"] == "input")
                .unwrap();
            assert_eq!(target["dtype"], "float16");
            assert_eq!(target["shape"], serde_json::json!([1, count, 2048]));
            let as_vec = |r: &serde_json::Value| -> Vec<f32> {
                r["values"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect()
            };
            let input = as_vec(s);
            let expected = as_vec(target);
            assert!(input.iter().chain(&expected).all(|v| v.is_finite()));
            for i in 0..count {
                let x = &input[i * 8192..(i + 1) * 8192];
                let reference = &expected[i * 2048..(i + 1) * 2048];
                for (variant, norm) in [
                    ("full", &norm_full),
                    ("half", &norm_half),
                    ("mma-staging", &norm_full),
                ] {
                    let op = GatedResidual {
                        heads: 4,
                        dim: 2048,
                        rank: 256,
                        eps: 1e-6,
                        norm,
                        down: &down,
                        up: &up,
                        inject: Some(&inject),
                    };
                    let (_, mixed) = if variant == "mma-staging" {
                        op.mix_mma_staging(x)
                    } else {
                        op.mix(x)
                    }
                    .unwrap();
                    let mut bits = 0usize;
                    let mut violations = 0usize;
                    let mut max_abs = 0.0f32;
                    for (&actual, &b) in mixed.iter().zip(reference) {
                        let actual = half_to_f32(crate::exl3::diagnostic_f32_to_half(actual));
                        let error = (actual - b).abs();
                        max_abs = max_abs.max(error);
                        bits += usize::from(actual.to_bits() != b.to_bits());
                        violations += usize::from(error > 0.001 + 0.01 * b.abs());
                    }
                    if variant == "full" {
                        primary_bit_failures += bits;
                        primary_bound_failures += violations;
                    }
                    eprintln!("{phase} row={i} norm={variant} max_abs={max_abs:.9} fp16_bit_mismatches={bits}/2048 bound_violations={violations}");
                }
            }
        }
        assert_eq!(primary_bound_failures, 0, "hyper numeric bound violations");
        assert_eq!(primary_bit_failures, 0, "hyper FP16 bit mismatches");
    }

    /// Replay the eight router-detail mismatch rows stage by stage against
    /// upstream `dots`/`post`/`mixed` captured by
    /// `tests/qwen4_upstream_hyper_stage_trace.py`. Diagnostic only: it
    /// apportions the router-input FP16 differences between the norm, down
    /// and up/finalize stages instead of asserting parity.
    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_CHECKPOINT and EXLLAMA_QWEN4_HYPER_STAGE_FIXTURE"]
    fn qwen4_mlp_hyper_stage_screen() {
        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_CHECKPOINT").expect("EXLLAMA_QWEN4_CHECKPOINT"),
        );
        let fixture: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                std::env::var_os("EXLLAMA_QWEN4_HYPER_STAGE_FIXTURE")
                    .expect("EXLLAMA_QWEN4_HYPER_STAGE_FIXTURE"),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(fixture["schema"], "qwen4-hyper-stage-trace-v1");
        assert_eq!(fixture["control_pass"], true);
        assert_eq!(
            fixture["checkpoint_config_sha256"],
            "afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02"
        );
        let mut digest = crate::kv_fingerprint::Sha256::new();
        digest.update(&std::fs::read(root.join("config.json")).unwrap());
        assert_eq!(
            digest
                .finish()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            fixture["checkpoint_config_sha256"].as_str().unwrap()
        );
        let rows = fixture["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 8);
        let as_vec = |r: &serde_json::Value| -> Vec<f32> {
            r.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        };
        let round16 = |v: f32| half_to_f32(crate::exl3::diagnostic_f32_to_half(v));
        let stats = |actual: &[f32], expected: &[f32]| -> (usize, f32) {
            assert_eq!(actual.len(), expected.len());
            let mut mismatches = 0usize;
            let mut max_abs = 0.0f32;
            for (&a, &b) in actual.iter().zip(expected) {
                assert!(a.is_finite() && b.is_finite());
                max_abs = max_abs.max((a - b).abs());
                mismatches += usize::from(round16(a).to_bits() != b.to_bits());
            }
            (mismatches, max_abs)
        };
        let checkpoint = Checkpoint::open(&root, false).unwrap();
        type HyperWeights = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
        let mut weights: std::collections::HashMap<usize, HyperWeights> =
            std::collections::HashMap::new();
        for row in rows {
            let layer = row["layer"].as_u64().unwrap() as usize;
            let heads = row["heads"].as_u64().unwrap() as usize;
            let dim = row["dim"].as_u64().unwrap() as usize;
            let rank = row["rank"].as_u64().unwrap() as usize;
            let eps = row["eps"].as_f64().unwrap() as f32;
            let proj_m = row["proj_m"].as_u64().unwrap() as usize;
            assert_eq!(proj_m, rank + heads);
            assert_eq!(row["use_combine"], true);
            let (norm_raw, down, up, inject) = weights.entry(layer).or_insert_with(|| {
                let name = format!("model.language_model.layers.{layer}.mlp_hyper_connection");
                let read = |suffix: &str, shape: &[usize]| {
                    checkpoint
                        .diagnostic_tensor(&format!("{name}.{suffix}"), "F16", shape)
                        .unwrap()
                };
                (
                    read("hc_norm.weight", &[heads * dim]),
                    read("input_mix_weight_down.weight", &[rank, heads * dim]),
                    read("input_mix_weight_up.weight", &[heads * dim, rank]),
                    read("block_inject_weight.weight", &[heads, heads * dim]),
                )
            });
            let norm_full: Vec<f32> = norm_raw.iter().map(|v| v + 1.0).collect();
            let norm_half: Vec<f32> = norm_full.iter().map(|&v| round16(v)).collect();
            let op_full = GatedResidual {
                heads,
                dim,
                rank,
                eps,
                norm: &norm_full,
                down,
                up,
                inject: Some(inject),
            };
            let op_half = GatedResidual {
                heads,
                dim,
                rank,
                eps,
                norm: &norm_half,
                down,
                up,
                inject: Some(inject),
            };
            let pre = as_vec(&row["streams_pre"]);
            let post_streams = as_vec(&row["streams_post"]);
            let captured_dots = as_vec(&row["dots"]);
            let captured_post = as_vec(&row["post"]);
            let captured_mixed = as_vec(&row["mixed"]);
            assert_eq!(pre.len(), heads * dim);
            assert_eq!(captured_dots.len(), (proj_m + 1) * heads);
            assert_eq!(captured_mixed.len(), dim);
            let pend = row.get("pend");
            let (y_prev, post_prev) = match pend {
                Some(p) if !p.is_null() => {
                    (Some(as_vec(&p["y_prev"])), Some(as_vec(&p["post_prev"])))
                }
                _ => (None, None),
            };
            // Effective (post-fold) streams: FMA fold when pending, else the
            // recorded post-mix streams.
            let eff: Vec<f32> = match (&y_prev, &post_prev) {
                (Some(y), Some(p)) => {
                    assert_eq!(y.len(), dim);
                    assert_eq!(p.len(), heads);
                    let mut e = pre.clone();
                    for h in 0..heads {
                        for d in 0..dim {
                            e[h * dim + d] = p[h].mul_add(y[d], e[h * dim + d]);
                        }
                    }
                    e
                }
                _ => post_streams.clone(),
            };
            // Rust default mix on the effective streams.
            let stages = op_full.mix_stages_default(&eff).unwrap();
            let (rust_mismatches, rust_max) = stats(&stages.mixed, &captured_mixed);
            // Norm stage: rmr from effective streams vs rmr implied by the
            // captured sum-of-squares dots slot.
            let rmr_default: Vec<f32> = eff
                .chunks_exact(dim)
                .map(|s| {
                    (s.iter().map(|x| x * x).sum::<f32>() / dim as f32 + eps)
                        .sqrt()
                        .recip()
                })
                .collect();
            let rmr_up: Vec<f32> = (0..heads)
                .map(|h| {
                    (captured_dots[proj_m * heads + h] / dim as f32 + eps)
                        .sqrt()
                        .recip()
                })
                .collect();
            let rmr_max_rel = rmr_default
                .iter()
                .zip(&rmr_up)
                .map(|(a, b)| (a - b).abs() / b.abs())
                .fold(0.0f32, f32::max);
            // Down stage: t reconstructed from captured dots vs Rust low.
            // Captured dots carry an extra sum-of-squares slot at proj_m.
            let (t_from_dots, post_from_dots) = op_half
                .combine_dots(&captured_dots[..proj_m * heads], &rmr_up)
                .unwrap();
            let down_max = stages
                .low
                .iter()
                .zip(&t_from_dots)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let post_max = post_from_dots
                .unwrap()
                .iter()
                .zip(&captured_post)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            // Finalize stage: upstream-form finalize from captured dots.
            let from_dots = op_half
                .finalize_from_t(&eff, &rmr_up, &t_from_dots)
                .unwrap();
            let (dots_mismatches, dots_max) = stats(&from_dots, &captured_mixed);
            // Full upstream-form replay from the pre-mix streams.
            let replayed = op_half
                .upstream_decode_stages(&pre, y_prev.as_deref(), post_prev.as_deref())
                .unwrap();
            let dots_err = replayed
                .dots
                .iter()
                .zip(captured_dots.iter().take(proj_m * heads))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let (replay_mismatches, replay_max) = stats(&replayed.mixed, &captured_mixed);
            let replay_post_max = replayed
                .post
                .as_ref()
                .map(|p| {
                    p.iter()
                        .zip(&captured_post)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max)
                })
                .unwrap_or(f32::INFINITY);
            assert_eq!(replayed.rmr.len(), heads);
            // Hybrid: Rust normed + upstream t through the default up sum.
            let mut hybrid = vec![0.0; dim];
            for (i, w) in up.chunks_exact(rank).enumerate() {
                hybrid[i % dim] +=
                    sigmoid(crate::tensor::dot(w, &t_from_dots)) * stages.normed[i] / heads as f32;
            }
            let (hybrid_mismatches, hybrid_max) = stats(&hybrid, &captured_mixed);
            eprintln!(
                "hyper-stage position={} layer={} fold_assumed={} rust_fp16_mismatches={rust_mismatches} \
                 rust_max={rust_max:.9} rmr_max_rel={rmr_max_rel:.3e} down_max={down_max:.9} \
                 post_max={post_max:.9} replay_post_max={replay_post_max:.9} dots_replay_max={dots_err:.9} replay_fp16_mismatches={replay_mismatches} \
                 replay_max={replay_max:.9} from_captured_dots_fp16_mismatches={dots_mismatches} dots_max={dots_max:.9} \
                 hybrid_fp16_mismatches={hybrid_mismatches} hybrid_max={hybrid_max:.9}",
                row["position"], layer, row["fold_assumed"],
            );
            assert!(
                dots_mismatches <= rust_mismatches,
                "upstream-form finalize from captured dots should be at least as close as Rust default"
            );
        }
    }

    /// Same-input replay of both hyperconnection sites at the first
    /// stream-bound failure (layer 26, position 4): compare the Rust mix
    /// (post, mixed) and the Rust apply against upstream, given upstream
    /// pre-mix streams, pending folds, sublayer outputs, and post-block
    /// streams. Diagnostic only; production dispatch is unchanged.
    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_CHECKPOINT, EXLLAMA_QWEN4_HC_MIX_FIXTURE, EXLLAMA_QWEN4_GDN_STAGE_FIXTURE, EXLLAMA_QWEN4_LAYER_TRACE"]
    fn qwen4_hc_mix_screen() {
        let root = std::path::PathBuf::from(
            std::env::var_os("EXLLAMA_QWEN4_CHECKPOINT").expect("EXLLAMA_QWEN4_CHECKPOINT"),
        );
        let load_json = |env: &str| -> serde_json::Value {
            serde_json::from_slice(&std::fs::read(std::env::var_os(env).expect(env)).unwrap())
                .unwrap()
        };
        let mix_fixture = load_json("EXLLAMA_QWEN4_HC_MIX_FIXTURE");
        let gdn_fixture = load_json("EXLLAMA_QWEN4_GDN_STAGE_FIXTURE");
        let layer_fixture = load_json("EXLLAMA_QWEN4_LAYER_TRACE");
        assert_eq!(mix_fixture["schema"], "qwen4-hc-mix-trace-v1");
        assert_eq!(mix_fixture["control_pass"], true);
        assert_eq!(gdn_fixture["schema"], "qwen4-gdn-stage-trace-v1");
        assert_eq!(gdn_fixture["control_pass"], true);
        assert_eq!(layer_fixture["schema"], "qwen4-layer-trace-v1");
        let as_vec = |r: &serde_json::Value| -> Vec<f32> {
            r.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        };
        let stats = |actual: &[f32], expected: &[f32]| -> (usize, f32) {
            assert_eq!(actual.len(), expected.len());
            let (mut mismatches, mut max_abs) = (0usize, 0.0f32);
            for (&a, &b) in actual.iter().zip(expected) {
                max_abs = max_abs.max((a - b).abs());
                mismatches += usize::from(a.to_bits() != b.to_bits());
            }
            (mismatches, max_abs)
        };
        let checkpoint = Checkpoint::open(&root, false).unwrap();
        let mut sites = std::collections::HashMap::new();
        for row in mix_fixture["rows"].as_array().unwrap() {
            let layer = row["layer"].as_u64().unwrap() as usize;
            let site = row["site"].as_str().unwrap();
            let heads = row["heads"].as_u64().unwrap() as usize;
            let dim = row["dim"].as_u64().unwrap() as usize;
            let rank = row["rank"].as_u64().unwrap() as usize;
            let eps = row["eps"].as_f64().unwrap() as f32;
            let name = format!("model.language_model.layers.{layer}.{site}_hyper_connection");
            let read = |suffix: &str, shape: &[usize]| {
                checkpoint
                    .diagnostic_tensor(&format!("{name}.{suffix}"), "F16", shape)
                    .unwrap()
            };
            let norm: Vec<f32> = read("hc_norm.weight", &[heads * dim])
                .iter()
                .map(|v| v + 1.0)
                .collect();
            let down = read("input_mix_weight_down.weight", &[rank, heads * dim]);
            let up = read("input_mix_weight_up.weight", &[heads * dim, rank]);
            let inject = read("block_inject_weight.weight", &[heads, heads * dim]);
            let op = GatedResidual {
                heads,
                dim,
                rank,
                eps,
                norm: &norm,
                down: &down,
                up: &up,
                inject: Some(&inject),
            };
            let pre = as_vec(&row["streams_pre"]);
            let post_streams = as_vec(&row["streams_post"]);
            let captured_post = as_vec(&row["post"]);
            let captured_mixed = as_vec(&row["mixed"]);
            let (y_prev, post_prev) = match row.get("pend") {
                Some(p) if !p.is_null() => {
                    (Some(as_vec(&p["y_prev"])), Some(as_vec(&p["post_prev"])))
                }
                _ => (None, None),
            };
            let eff: Vec<f32> = match (&y_prev, &post_prev) {
                (Some(y), Some(p)) => {
                    let mut e = pre.clone();
                    for h in 0..heads {
                        for d in 0..dim {
                            e[h * dim + d] = p[h].mul_add(y[d], e[h * dim + d]);
                        }
                    }
                    e
                }
                _ => post_streams.clone(),
            };
            let (post, mixed) = op.mix(&eff).unwrap();
            let post = post.unwrap();
            eprintln!(
                "hc-mix site={site} post_max={:.9} mixed_bitwise_diff={} mixed_max={:.9}",
                stats(&post, &captured_post).1,
                stats(&mixed, &captured_mixed).0,
                stats(&mixed, &captured_mixed).1
            );
            sites.insert(site, (post_streams, post, captured_post, captured_mixed));
        }
        let sublayer_out = |stage: &str| -> Vec<f32> {
            let row = gdn_fixture["rows"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| {
                    r["phase"] == "decode"
                        && r["position"] == 4
                        && r["stage"] == stage
                        && r["boundary"] == "output"
                })
                .expect("missing sublayer output");
            as_vec(&row["values"])
        };
        let post_block: Vec<f32> = layer_fixture["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["position"] == 4 && r["layer"] == 26)
            .map(|r| as_vec(&r["values"]))
            .expect("missing post-block streams");
        let (attn_streams, _post, attn_post_up, _) = sites.remove("attn").unwrap();
        let mut applied = attn_streams;
        hyper_apply(&mut applied, 2048, &attn_post_up, &sublayer_out("gdn")).unwrap();
        let mlp_streams = sites.get("mlp").unwrap().0.clone();
        eprintln!(
            "hc-apply attn: diff_vs_mlp_streams_pre={:?}",
            stats(&applied, &mlp_streams)
        );
        let (mlp_streams_post, _post, mlp_post_up, _) = sites.remove("mlp").unwrap();
        let mut applied = mlp_streams_post;
        hyper_apply(&mut applied, 2048, &mlp_post_up, &sublayer_out("moe")).unwrap();
        eprintln!(
            "hc-apply mlp: diff_vs_post_block={:?}",
            stats(&applied, &post_block)
        );
    }

    /// Isolate the prefill fork by supplying actual upstream residual streams
    /// at the layer-12 entry, not by forcing its internal router inputs or IDs.
    #[test]
    #[ignore = "requires EXLLAMA_QWEN4_CHECKPOINT and EXLLAMA_QWEN4_HYPER_PROBE"]
    fn qwen4_layer12_captured_block_input_screen() {
        let root = std::path::PathBuf::from(std::env::var_os("EXLLAMA_QWEN4_CHECKPOINT").unwrap());
        let fixture: Json = serde_json::from_slice(
            &std::fs::read(std::env::var_os("EXLLAMA_QWEN4_HYPER_PROBE").unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(fixture["schema"], "qwen4-stage-trace-v1");
        assert_eq!(fixture["layer"], 12);
        assert_eq!(fixture["control_pass"], true);
        assert_eq!(fixture["ids"], serde_json::json!([9419, 11, 1814, 0]));
        let config_bytes = std::fs::read(root.join("config.json")).unwrap();
        let mut digest = crate::kv_fingerprint::Sha256::new();
        digest.update(&config_bytes);
        assert_eq!(
            digest
                .finish()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            "afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02"
        );
        assert_eq!(
            fixture["checkpoint_config_sha256"],
            "afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02"
        );
        let config = parse_config(&serde_json::from_slice(&config_bytes).unwrap()).unwrap();
        let checkpoint = Checkpoint::open(&root, false).unwrap();
        let host = checkpoint
            .load_host(
                &WeightSelection {
                    include: &|name| name.starts_with("model.language_model.layers.12."),
                    embeddings: &[],
                },
                "packed",
            )
            .unwrap();
        let geo = Geometry::new(
            1,
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            config.linear_conv_kernel_dim,
            0,
        )
        .unwrap();
        let mut core = synthetic_core();
        let partial = Arc::get_mut(&mut core).unwrap();
        partial.config = config;
        partial.weights = host.weights;
        partial.linears = host.linears;
        partial.vectors = host.vectors;
        partial.gdn_template = State::new(geo, RecurrentDtype::F16).unwrap();
        let hidden = core.config.hidden_size;
        let streams_width = hidden * core.config.hc_count;
        let tensor = |row: &Json, shape: &[usize], dtype| {
            assert_eq!(row["shape"], serde_json::json!(shape));
            assert_eq!(row["dtype"], dtype);
            let values: Vec<f32> = row["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(values.len(), shape.iter().product::<usize>());
            assert!(values.iter().all(|v| v.is_finite()));
            values
        };
        let old_streams = tensor(
            &fixture["previous_stream_rows"][0],
            &[1, 3, core.config.hc_count, hidden],
            "float32",
        );
        assert_eq!(fixture["previous_stream_rows"][0]["phase"], "prefill");
        let boundary = |stage, side, dtype| {
            let row = fixture["rows"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["phase"] == "prefill" && r["stage"] == stage && r["boundary"] == side)
                .unwrap();
            tensor(row, &[1, 3, hidden], dtype)
        };
        let expected = [
            boundary("gdn", "input", "float16"),
            boundary("gdn", "output", "float32"),
            boundary("moe", "input", "float16"),
            boundary("moe", "output", "float32"),
        ];
        let fp16 = |row: Vec<f32>| {
            row.into_iter()
                .map(super::super::qwen4_moe::round_f16)
                .collect::<Vec<_>>()
        };
        let mut failed = 0;
        for mma in [false, true] {
            let mut model = Qwen4::spawn_from(&core).unwrap();
            model.trace_router_rows = Some(Vec::new());
            let prefix = model.layer_prefix(12);
            for (pos, stream) in old_streams.chunks_exact(streams_width).enumerate() {
                model.position = pos;
                let mut stream = stream.to_vec();
                let (post, gdn_in) = model
                    .hyper_mix(
                        &format!("{prefix}.attn_hyper_connection"),
                        &stream,
                        true,
                        mma,
                    )
                    .unwrap();
                let gdn_in = fp16(gdn_in);
                let gdn_out = model.gdn_forward(12, 0, &gdn_in).unwrap();
                model.hyper_apply(&mut stream, &post, &gdn_out).unwrap();
                let (_, moe_in) = model
                    .hyper_mix(
                        &format!("{prefix}.mlp_hyper_connection"),
                        &stream,
                        true,
                        mma,
                    )
                    .unwrap();
                let moe_in = fp16(moe_in);
                let moe_out = model.moe_forward(12, &moe_in, false).unwrap();
                for ((name, actual), exp) in [
                    ("gdn_in", gdn_in),
                    ("gdn_out", gdn_out),
                    ("moe_in", moe_in),
                    ("moe_out", moe_out),
                ]
                .into_iter()
                .zip(&expected)
                {
                    assert_eq!(actual.len(), hidden);
                    let mut max = 0.0f32;
                    let mut violations = 0;
                    for (&a, &b) in actual.iter().zip(&exp[pos * hidden..(pos + 1) * hidden]) {
                        assert!(a.is_finite());
                        let error = (a - b).abs();
                        max = max.max(error);
                        violations += usize::from(error > 0.01 + 0.02 * b.abs());
                    }
                    failed += violations;
                    eprintln!(
                        "mma={mma} position={pos} {name} max_abs={max:.9} violations={violations}"
                    );
                }
                let actual = model.trace_router_rows.as_mut().unwrap().pop().unwrap();
                let exp = &fixture["router_rows"][pos];
                assert_eq!(exp["position"], pos);
                assert_eq!(exp["phase"], "prefill");
                failed += usize::from(actual["experts"] != exp["experts"]);
                eprintln!(
                    "mma={mma} position={pos} ids Rust={} upstream={}",
                    actual["experts"], exp["experts"]
                );
            }
        }
        assert_eq!(
            failed, 0,
            "isolated stage or ordered router-ID screen failures"
        );
    }

    #[test]
    fn ple_decode_fused_signed_sqrt_gate() {
        assert_eq!(ple_signed_sqrt(0.0).to_bits(), 0);
        assert_eq!(ple_signed_sqrt(-0.0).to_bits(), 0);
        assert_eq!(sigmoid(ple_signed_sqrt(f32::NAN)), 0.5);
        assert_eq!(ple_signed_sqrt(1e-8), 0.001);
        assert_eq!(ple_signed_sqrt(-1e-8), -0.001);
        assert_eq!(ple_signed_sqrt(4.0), 2.0);
        assert_eq!(ple_signed_sqrt(-4.0), -2.0);
    }

    #[test]
    fn ple_decode_fused_causal_cross_correlation() {
        // History holds times 0..5, current is time 6. With dilation 2,
        // coefficients [1, 10, 100, 1000] see [t0,t2,t4,t6].
        let history: Vec<Vec<f32>> = (0..6).map(|t| vec![t as f32 + 1.0]).collect();
        let weights = [1.0, 10.0, 100.0, 1000.0];
        let expected = 1.0 + 30.0 + 500.0 + 7000.0;
        assert_eq!(
            ple_conv_channel(7.0, &history, &weights, 0, 2, true),
            silu(expected)
        );
        // At the start of a sequence only the newest coefficient applies.
        assert_eq!(
            ple_conv_channel(2.0, &[], &weights, 0, 2, true),
            silu(2000.0)
        );
        // Accumulating the newest term first would lose this FP16 subnormal.
        let history = [vec![65504.0], vec![-65504.0]];
        let tiny = half_to_f32(1);
        assert_eq!(
            ple_conv_channel(tiny, &history, &[1.0; 3], 0, 1, true),
            silu(tiny)
        );
    }

    #[test]
    fn grouped_rms_norm_matches_reference() {
        let mut x = vec![3.0, 4.0, 0.0, 8.0];
        Qwen4::grouped_rms_norm(&mut x, 2, 2, &[1.0, 0.0, 0.0, 1.0], 0.0);
        let s0 = 1.0 / 12.5f32.sqrt();
        let s1 = 1.0 / 32.0f32.sqrt();
        assert!((x[0] - 3.0 * s0 * 2.0).abs() < 1e-6);
        assert!((x[1] - 4.0 * s0).abs() < 1e-6);
        assert!((x[3] - 8.0 * s1 * 2.0).abs() < 1e-6);
        let mut shared = vec![3.0, 4.0, 0.0, 8.0];
        Qwen4::grouped_rms_norm(&mut shared, 2, 2, &[1.0, 0.5], 0.0);
        assert!((shared[0] - 3.0 * s0 * 2.0).abs() < 1e-6);
        assert!((shared[3] - 8.0 * s1 * 1.5).abs() < 1e-6);
    }
}
