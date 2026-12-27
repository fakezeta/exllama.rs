//! CPU Qwen4 MoE text decoder (first production slice).
//!
//! Ported from pinned ExLlamaV3 `architecture/qwen4_exp.py`,
//! `modules/hyperconnections.py`, `modules/gated_delta_net.py`,
//! `modules/attention.py` + `modules/qsa_indexer.py`, `modules/ple.py`,
//! and `modules/block_sparse_mlp.py` at revision
//! `01194eba7a506a160ec9e05c8e172f2361a0b519`.
//!
//! Scope of this slice: single-sequence eager CPU forward over the
//! `Qwen4MoeForConditionalGeneration` text trunk — gated-residual
//! hyper-connection streams, GDN linear attention, QSA full attention
//! (dense below the sparse threshold, block-selected above it), routed
//! plus shared MoE, PLE n-gram injection, and the combine-less final
//! mixer. GPU backends, vision, MTP, paged KV, and speculative
//! continuation are rejected at load. Weights stay in their original
//! EXL3 form; `--weight-mode f32` is capped to the fp16 decode cache
//! for this architecture (all-256-expert f32 caches are impractical).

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
        if c.ple_embed_dim == 0 || c.ngram_size < 2 || c.heads_per_ngram == 0 {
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
        })
    }

    fn matrix(&self, name: &str) -> Result<&Matrix, String> {
        self.core
            .weights
            .get(name)
            .ok_or_else(|| format!("missing matrix `{name}`"))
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

    fn apply_rope(&self, x: &mut [f32], head_len: usize, num_heads: usize, pos: usize) {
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
                x[b + d] = a * c - bb * s;
                x[b + d + half] = bb * c + a * s;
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
                *v = *v * scale * (1.0 + w.get(h * head_dim + i).copied().unwrap_or(0.0));
            }
        }
    }

    fn hyper_mix(
        &self,
        prefix: &str,
        streams: &[f32],
        inject: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let cfg = &self.core.config;
        let norm_w = self.matrix(&format!("{prefix}.hc_norm.weight"))?;
        let down = self.matrix(&format!("{prefix}.input_mix_weight_down.weight"))?;
        let up = self.matrix(&format!("{prefix}.input_mix_weight_up.weight"))?;
        let norm: Vec<f32> = norm_w.data.iter().map(|v| v + 1.0).collect();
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
        let (post, mixed) = op.mix(streams).map_err(str::to_string)?;
        Ok((post.unwrap_or_default(), mixed))
    }

    fn hyper_apply(&self, streams: &mut [f32], post: &[f32], output: &[f32]) -> Result<(), String> {
        hyper_apply(streams, self.core.config.hidden_size, post, output).map_err(str::to_string)
    }

    fn gdn_forward(
        &mut self,
        layer: usize,
        state_idx: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.core.config;
        let base = format!("{}.linear_attn", self.layer_prefix(layer));
        let qkv = self.linear(x, &format!("{base}.in_proj_qkv"))?;
        let z = self.linear(x, &format!("{base}.in_proj_z"))?;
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
            conv_out[channel] = f32_to_bf16(acc * sigmoid(acc));
            history.rotate_left(1);
            history[kernel - 1] = f32_to_bf16(qkv[channel]);
        }
        let cv: Vec<f32> = conv_out.iter().map(|&v| bf16_to_f32(v)).collect();
        if alog.len() < nvh || dt.len() < nvh {
            return Err(format!("layer {layer}: GDN A_log/dt_bias too short"));
        }
        let beta: Vec<f32> = b
            .iter()
            .map(|&v| {
                let s = sigmoid(v);
                half_to_f32(crate::exl3::f32_to_half(s))
            })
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
        let core = state.step(
            0,
            0,
            &cv[..nkh * kd],
            &cv[nkh * kd..2 * nkh * kd],
            &cv[2 * nkh * kd..],
            &g,
            &beta,
        )?;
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
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.core.config;
        let base = format!("{}.self_attn", self.layer_prefix(layer));
        let qp = self.linear(x, &format!("{base}.q_proj"))?;
        let kp = self.linear(x, &format!("{base}.k_proj"))?;
        let vp = self.linear(x, &format!("{base}.v_proj"))?;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        if qp.len() != 2 * nh * hd || kp.len() != nkv * hd || vp.len() != nkv * hd {
            return Err(format!("layer {layer}: unexpected q/k/v projection shapes"));
        }
        // Interleaved per-head [query | gate].
        let mut q = vec![0.0f32; nh * hd];
        let mut gate = vec![0.0f32; nh * hd];
        for h in 0..nh {
            q[h * hd..(h + 1) * hd].copy_from_slice(&qp[h * 2 * hd..h * 2 * hd + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qp[h * 2 * hd + hd..h * 2 * hd + 2 * hd]);
        }
        let mut k = kp.clone();
        let qn = self.vector(&format!("{base}.q_norm.weight"))?;
        let kn = self.vector(&format!("{base}.k_norm.weight"))?;
        Self::grouped_rms_norm(&mut q, nh, hd, qn, cfg.rms_norm_eps);
        Self::grouped_rms_norm(&mut k, nkv, hd, kn, cfg.rms_norm_eps);
        self.apply_rope(&mut q, hd, nh, pos);
        self.apply_rope(&mut k, hd, nkv, pos);
        if pos >= self.core.context_size {
            return Err("position exceeds context size".into());
        }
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
        Self::grouped_rms_norm(&mut idx_q, idx_heads, idx_dim, iq_n, cfg.rms_norm_eps);
        self.apply_rope(&mut idx_q, idx_dim, idx_heads, pos);
        {
            let st = &mut self.full_states[state_idx];
            for (dst, &src) in st.raw_k[pos * idx_dim..(pos + 1) * idx_dim]
                .iter_mut()
                .zip(raw_k.iter())
            {
                *dst = crate::exl3::f32_to_half(src);
            }
        }
        let total = pos + 1;
        let sparse = total > cfg.sparse_threshold();
        let selected: Vec<usize> = if sparse {
            let pooled = self.pooled_keys(state_idx, total)?;
            let scores =
                qwen4_qsa::scores(&idx_q, &pooled, idx_heads, idx_dim).map_err(str::to_string)?;
            let idx = qwen4_qsa::select(
                &scores,
                pos,
                total,
                cfg.indexer_budget,
                cfg.indexer_compress_ratio,
                0,
                total,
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
            for s in &mut scores {
                *s /= sum;
            }
            for (t, &a) in scores.iter().enumerate() {
                let voff = selected[t] * kv + kh * hd;
                for d in 0..hd {
                    out[h * hd + d] += a * v_f32[voff + d];
                }
            }
            for d in 0..hd {
                out[h * hd + d] *= sigmoid(gate[h * hd + d]);
            }
        }
        self.linear(&out, &format!("{base}.o_proj"))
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
        let st = &self.full_states[state_idx];
        let mut pooled = vec![0.0f32; nb * dk];
        for b in 0..nb {
            let mut mean = vec![0.0f32; dk];
            for t in 0..cr {
                let row = &st.raw_k[(b * cr + t) * dk..(b * cr + t + 1) * dk];
                for (m, &v) in mean.iter_mut().zip(row) {
                    *m += half_to_f32(v);
                }
            }
            for m in &mut mean {
                *m /= cr as f32;
            }
            // Normed in fp32 from the fp16-rounded mean, then roped at the
            // block start position.
            let slice = &mut pooled[b * dk..(b + 1) * dk];
            slice.copy_from_slice(&mean);
            Self::grouped_rms_norm(slice, 1, dk, kn_w, cfg.rms_norm_eps);
        }
        // Rope each pooled key at its block start.
        let half = cfg.rope_half();
        if half > 0 {
            for b in 0..nb {
                let pos = b * cr;
                let base_off = pos * half;
                let (cos, sin) = (
                    &self.core.rope_cos[base_off..base_off + half],
                    &self.core.rope_sin[base_off..base_off + half],
                );
                let row = &mut pooled[b * dk..(b + 1) * dk];
                for d in 0..half {
                    let c = cos[d];
                    let s = sin[d];
                    let a = row[d];
                    let bb = row[d + half];
                    row[d] = a * c - bb * s;
                    row[d + half] = bb * c + a * s;
                }
            }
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

    fn moe_forward(&self, layer: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        let cfg = &self.core.config;
        let base = self.layer_prefix(layer);
        let logits = self.linear(x, &format!("{base}.mlp.gate"))?;
        let (selected, weights) = route(&logits, cfg.num_experts_per_tok)?;
        let mut out = vec![0.0f32; cfg.hidden_size];
        for (&expert, &weight) in selected.iter().zip(&weights) {
            let ebase = format!("{base}.mlp.experts.{expert}");
            let g = self.linear(x, &format!("{ebase}.gate_proj"))?;
            let u = self.linear(x, &format!("{ebase}.up_proj"))?;
            let act = gated_activation(&g, &u);
            let y = self.linear(&act, &format!("{ebase}.down_proj"))?;
            for (o, v) in out.iter_mut().zip(y) {
                *o += weight * v;
            }
        }
        // Shared expert, gated by sigmoid(shared_expert_gate(x)).
        let sbase = format!("{base}.mlp.shared_expert");
        let gate_logit = self.linear(x, &format!("{base}.mlp.shared_expert_gate"))?;
        let g = self.linear(x, &format!("{sbase}.gate_proj"))?;
        let u = self.linear(x, &format!("{sbase}.up_proj"))?;
        let act = gated_activation(&g, &u);
        let y = self.linear(&act, &format!("{sbase}.down_proj"))?;
        let scale = sigmoid(*gate_logit.first().ok_or("empty shared gate")?);
        for (o, v) in out.iter_mut().zip(y) {
            *o += scale * v;
        }
        Ok(out)
    }

    fn ple_forward(&mut self, layer: usize, token: u32, streams: &mut [f32]) -> Result<(), String> {
        let cfg = &self.core.config;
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
        let emb = table
            .lookup(&history, cfg.eos_token_id as i64, cfg.heads_per_ngram)?
            .into_iter()
            .next()
            .ok_or("PLE lookup returned no row")?;
        drop(table);
        let base = format!("{}.ple", self.layer_prefix(idx));
        let key_w = self.matrix(&format!("{base}.key_proj.weight"))?;
        let val_w = self.matrix(&format!("{base}.value_proj.weight"))?;
        let mut key = vec![0.0f32; cfg.hc_count * cfg.hidden_size];
        crate::tensor::matmul_t(&emb, 1, emb.len(), key_w, &mut key, self.core.threads);
        let mut value = vec![0.0f32; cfg.hidden_size];
        crate::tensor::matmul_t(&emb, 1, emb.len(), val_w, &mut value, self.core.threads);
        let kn_w = self.matrix(&format!("{base}.norm_key.weight"))?;
        let qn_w = self.matrix(&format!("{base}.norm_query.weight"))?;
        let cv_w = self.matrix(&format!("{base}.norm_conv.weight"))?;
        let conv_w = self.vector(&format!("{base}.conv1d.weight"))?.to_vec();
        // Round projections to fp16, then grouped RMS norms in fp32.
        for v in key.iter_mut().chain(value.iter_mut()) {
            *v = half_to_f32(crate::exl3::f32_to_half(*v));
        }
        Self::grouped_rms_norm(
            &mut key,
            cfg.hc_count,
            cfg.hidden_size,
            &kn_w.data,
            cfg.rms_norm_eps,
        );
        let mut query = streams.to_vec();
        Self::grouped_rms_norm(
            &mut query,
            cfg.hc_count,
            cfg.hidden_size,
            &qn_w.data,
            cfg.rms_norm_eps,
        );
        let gate_scale = 1.0 / (cfg.hidden_size as f32).sqrt();
        let mut gated = vec![0.0f32; cfg.hc_count * cfg.hidden_size];
        for h in 0..cfg.hc_count {
            let d = dot(
                &query[h * cfg.hidden_size..(h + 1) * cfg.hidden_size],
                &key[h * cfg.hidden_size..(h + 1) * cfg.hidden_size],
            ) * gate_scale;
            let signed_sqrt = d.signum() * (d.abs().max(1e-6)).sqrt();
            let gate = sigmoid(signed_sqrt);
            for j in 0..cfg.hidden_size {
                gated[h * cfg.hidden_size + j] = gate * value[j];
            }
        }
        let mut normed = gated.clone();
        Self::grouped_rms_norm(
            &mut normed,
            cfg.hc_count,
            cfg.hidden_size,
            &cv_w.data,
            cfg.rms_norm_eps,
        );
        for v in &mut normed {
            *v = half_to_f32(crate::exl3::f32_to_half(*v));
        }
        let state = self.ple_states.get_mut(&idx).ok_or("missing PLE state")?;
        // Dilated causal depthwise conv over the normed gated values.
        let kernel = cfg.ple_conv_kernel_size;
        let dilation = cfg.ngram_size;
        let cap = (kernel - 1) * dilation;
        let hc = cfg.hc_count * cfg.hidden_size;
        if conv_w.len() != hc * kernel {
            return Err(format!("layer {idx}: unexpected PLE conv1d.weight length"));
        }
        let mut conv_out = vec![0.0f32; hc];
        for c in 0..hc {
            let mut acc = 0.0f32;
            for j in 0..kernel {
                let src = if j == 0 {
                    normed[c]
                } else {
                    let back = j * dilation;
                    if back <= state.conv_hist.len() {
                        state.conv_hist[state.conv_hist.len() - back][c]
                    } else {
                        0.0
                    }
                };
                acc += conv_w[c * kernel + j] * src;
            }
            conv_out[c] = silu(acc);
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

    fn forward_token(&mut self, token: u32, need_logits: bool) -> Result<Option<Vec<f32>>, String> {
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
        for layer in 0..cfg.num_layers {
            if cfg.ple_layer_ids.contains(&(layer + 1)) {
                self.ple_forward(layer + 1, token, &mut streams)?;
            }
            let prefix = format!("{}.attn_hyper_connection", self.layer_prefix(layer));
            let (post, mixed) = self.hyper_mix(&prefix, &streams, true)?;
            let y = if cfg.is_full_layer(layer) {
                let y = self.full_attention(layer, full_idx, pos, &mixed)?;
                full_idx += 1;
                y
            } else {
                let y = self.gdn_forward(layer, linear_idx, &mixed)?;
                linear_idx += 1;
                y
            };
            self.hyper_apply(&mut streams, &post, &y)?;
            let prefix = format!("{}.mlp_hyper_connection", self.layer_prefix(layer));
            let (post, mixed) = self.hyper_mix(&prefix, &streams, true)?;
            let y = self.moe_forward(layer, &mixed)?;
            self.hyper_apply(&mut streams, &post, &y)?;
        }
        let (_, collapsed) = self.hyper_mix(
            &format!("{}hyper_connection_mixer", self.core.prefix),
            &streams,
            false,
        )?;
        self.position += 1;
        if !need_logits {
            return Ok(None);
        }
        let logits = self.linear(&collapsed, "lm_head")?;
        if logits.len() != cfg.vocab_size {
            return Err(format!(
                "lm_head produced {} logits, expected {}",
                logits.len(),
                cfg.vocab_size
            ));
        }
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
        let mut logits = Vec::new();
        for (i, &token) in ids.iter().enumerate() {
            if let Some(out) = self.forward_token(token, need_logits && i + 1 == ids.len())? {
                logits = out;
            }
        }
        Ok(logits)
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.core.config.eos_token_ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn synthetic_forward_produces_finite_logits_and_roundtrips_state() {
        let core = synthetic_core();
        let mut model = Qwen4::spawn_from(&core).unwrap();
        let logits = model.advance(&[1, 2, 3], true).unwrap();
        assert_eq!(logits.len(), 16);
        assert!(logits.iter().all(|v| v.is_finite()));
        let snap = model.snapshot();
        let first = model.advance(&[4], true).unwrap();
        model.restore(&snap).unwrap();
        let replay = model.advance(&[4], true).unwrap();
        assert_eq!(first, replay);
        model.reset();
        assert_eq!(model.position, 0);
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
    }
}
