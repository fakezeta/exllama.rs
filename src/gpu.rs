//! Device-resident Qwen3.5 decoder (built only with a `gpu` feature).
//!
//! This is a separate forward path from the CPU one in `model/qwen35.rs`. All
//! weights, activations and recurrent state stay on the device for the whole
//! request; the only host transfers are the input token ids (at load time the
//! weights are uploaded once) and the final logits, copied back once per
//! `Model::forward` call. There is no per-layer host/device traffic. An
//! experimental opt-in keeps only the embedding table on the host.
//!
//! Weights are fp16 on device (codebook outputs are fp16 by construction),
//! activations are fp32 with a short fp16 cast around each GEMM.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(feature = "gpu-cuda")]
use candle_core::scalar::Scalar;
use candle_core::{DType, Device, Tensor};
use half::{f16, slice::HalfBitsSliceExt};

use crate::exl3::{Checkpoint, Codebook, LoadMode, LoadedWeight, PackedLayout, WeightSelection};
use crate::model::{qwen35::Qwen35Config, DeviceSample, SampleSpec};
use crate::tensor::F16Matrix;

mod attention;
#[cfg(feature = "gpu-cuda")]
mod fla;
#[cfg(all(test, feature = "gpu-cuda"))]
mod fla_aot_probe;
#[cfg(feature = "gpu-cuda")]
mod gdn_scan;
#[cfg(feature = "gpu-cuda")]
mod kv_cache_quant;
#[cfg(feature = "gpu-cuda")]
mod kv_pages;
#[cfg(feature = "gpu-cuda")]
mod kv_ram;
#[cfg(feature = "gpu-cuda")]
mod kv_ssd;
mod topk;
#[cfg(feature = "gpu-cuda")]
pub(crate) mod upstream_fp32_gemv;
#[cfg(feature = "gpu-cuda")]
pub(crate) mod upstream_fp32_gemv_pair;

trait CandleExt<T> {
    fn ce(self) -> Result<T, String>;
}
impl<T> CandleExt<T> for candle_core::Result<T> {
    fn ce(self) -> Result<T, String> {
        self.map_err(|e| e.to_string())
    }
}

/// Candle's matmul requires *contiguous* operands on CUDA. `permute`,
/// `transpose` and `t` return strided views, so a CPU-device test can pass
/// while the real GPU rejects the same op with
/// "matmul is only supported for contiguous tensors". All runtime matmuls go
/// through here; `.contiguous()` is a cheap no-op for already-contiguous
/// tensors.
pub(crate) fn matmul_c(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    a.contiguous().ce()?.matmul(&b.contiguous().ce()?).ce()
}

/// Config values the device forward needs (copied out of `ModelConfig`).
#[derive(Clone)]
struct GpuCfg {
    num_layers: usize,
    hidden_size: usize,
    vocab_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    layer_types: Vec<String>,
    full_attention_interval: usize,
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_value_head_dim: usize,
    rms_norm_eps: f32,
    context_size: usize,
    rope_half: usize,
    recurrent_fp16: bool,
}

/// One EXL3 linear on device. `Dense` is the original folded-f16 matrix;
/// `Packed` keeps the on-disk trellis verbatim and decodes it in the kernel.
pub(crate) enum QuantWeight {
    Dense(Tensor),
    Packed {
        trellis: Tensor,
        lut: Tensor,
        /// INT8 decode table for the opt-in dp4a kernel (one byte per codeword).
        lut_i8: Tensor,
        /// f32 multiplier that converts an INT8 dot product back to f32.
        w_scale: f32,
        suh: Tensor,
        svh: Tensor,
        /// fp16 copies consumed by the vendored ExLlamaV3 GEMV kernel.
        suh_f16: Tensor,
        svh_f16: Tensor,
        codebook: Codebook,
        layout: PackedLayout,
    },
}

impl QuantWeight {
    /// Upload a standalone set of quantized linears (e.g. the vision tower).
    /// Mirrors the per-linear construction of `GpuWeights::build`.
    pub(crate) fn upload(
        linears: &HashMap<String, crate::exl3::QuantLinear>,
        device: &Device,
        packed: bool,
    ) -> Result<HashMap<String, Self>, String> {
        let mut weights = HashMap::new();
        for (name, ql) in linears {
            let qw = if packed {
                let up = ql.packed_upload()?;
                let nw = up.layout.words_per_tile / 2;
                let trellis = Tensor::from_slice(
                    &up.words,
                    (up.layout.tiles_k, up.layout.tiles_n, nw),
                    device,
                )
                .map_err(|e| format!("{name}: upload trellis: {e}"))?;
                let lut = Tensor::from_slice(
                    &crate::exl3::codebook_lut_f32(up.codebook),
                    (65536,),
                    device,
                )
                .map_err(|e| format!("{name}: upload codebook LUT: {e}"))?;
                let (bytes, scale) = crate::exl3::codebook_lut_i8(up.codebook);
                let lut_i8 = Tensor::from_slice(&bytes, (65536,), device)
                    .map_err(|e| format!("{name}: upload INT8 codebook LUT: {e}"))?;
                let suh = Tensor::from_slice(&up.suh, (up.layout.k,), device).ce()?;
                let svh = Tensor::from_slice(&up.svh, (up.layout.n,), device).ce()?;
                let suh_h: Vec<f16> = up.suh.iter().map(|v| f16::from_f32(*v)).collect();
                let svh_h: Vec<f16> = up.svh.iter().map(|v| f16::from_f32(*v)).collect();
                let suh_f16 = Tensor::from_slice(&suh_h, (up.layout.k,), device).ce()?;
                let svh_f16 = Tensor::from_slice(&svh_h, (up.layout.n,), device).ce()?;
                Self::Packed {
                    trellis,
                    lut,
                    lut_i8,
                    w_scale: scale,
                    suh,
                    svh,
                    suh_f16,
                    svh_f16,
                    codebook: up.codebook,
                    layout: up.layout,
                }
            } else {
                Self::Dense(ql.upload_device(device)?)
            };
            weights.insert(name.clone(), qw);
        }
        Ok(weights)
    }

    /// Batched matmul: `x` is `(rows, in_features)`.
    pub(crate) fn batch(&self, x: &Tensor) -> Result<Tensor, String> {
        match self {
            Self::Dense(w) => GpuWeights::matmul_b(w, x),
            Self::Packed {
                trellis,
                lut,
                suh,
                svh,
                layout,
                ..
            } if x.device().is_cpu() => {
                crate::fused::packed_linear_batch_cpu(trellis, x, suh, svh, lut, *layout)
            }
            Self::Packed { .. } => {
                // The vendored packed kernels take a single activation row.
                // A view into a batch can start at a nonzero storage offset.
                let rows = x.dim(0).map_err(|e| e.to_string())?;
                let chunks = x.chunk(rows, 0).map_err(|e| e.to_string())?;
                let mut out = Vec::new();
                for row in chunks {
                    let row = row
                        .squeeze(0)
                        .map_err(|e| e.to_string())?
                        .contiguous()
                        .map_err(|e| e.to_string())?;
                    out.push(self.row(&row)?);
                }
                Tensor::stack(&out, 0).map_err(|e| e.to_string())
            }
        }
    }

    fn row(&self, x: &Tensor) -> Result<Tensor, String> {
        match self {
            Self::Dense(w) => GpuWeights::matmul_w(w, x),
            Self::Packed {
                trellis,
                lut,
                lut_i8,
                w_scale,
                suh,
                svh,
                suh_f16,
                svh_f16,
                codebook,
                layout,
            } => GpuWeights::packed_linear(
                trellis, lut, lut_i8, *w_scale, suh, svh, suh_f16, svh_f16, *codebook, *layout, x,
            ),
        }
    }

    fn device_bytes(&self) -> usize {
        match self {
            QuantWeight::Dense(t) => t.elem_count() * 2,
            QuantWeight::Packed {
                trellis, suh, svh, ..
            } => {
                (trellis.elem_count() * 4)
                    + (suh.elem_count() * 4)
                    + (svh.elem_count() * 4)
                    + (suh.elem_count() * 2)
                    + (svh.elem_count() * 2)
            }
        }
    }
}

/// Immutable device weights, shared by every instance (`Arc`).
pub(crate) struct GpuWeights {
    device: Device,
    prefix: String,
    cfg: GpuCfg,
    /// Plain matrices and fp16 embedding tables, both (out, in) F16.
    mats: HashMap<String, Tensor>,
    /// Optional shared host embedding table for the opt-in CUDA memory experiment.
    host_embedding: Option<F16Matrix>,
    /// Quantized linears, either folded f16 matrices or packed trellises.
    qhat: HashMap<String, QuantWeight>,
    /// 1-D tensors (norms, conv weights, A_log, dt_bias), F32.
    vecs: HashMap<String, Tensor>,
    /// `1 + w` for every `*norm.weight` vector, precomputed at load. RMSNorm
    /// applies `(1 + w)` on every call, so baking it once removes a full
    /// vocabulary/hidden-sized pointwise kernel per norm invocation.
    norm1: HashMap<String, Tensor>,
    /// RoPE tables, (context, rope_half) F32.
    rope_cos: Tensor,
    rope_sin: Tensor,
}

impl GpuWeights {
    /// Stream weights into their final device storage, with no full host model.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        checkpoint: &Checkpoint,
        selection: &WeightSelection<'_>,
        prefix: &str,
        config: &Qwen35Config,
        context_size: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        rope_half: usize,
        device: &Device,
        packed: bool,
        recurrent_fp16: bool,
    ) -> Result<Arc<Self>, String> {
        if packed && !matches!(device, Device::Cuda(_)) {
            return Err("--gpu-weight-mode packed requires a CUDA device".into());
        }
        let mut mats = HashMap::new();
        let mut host_embedding: Option<(String, F16Matrix)> = None;
        let host_embedding_requested =
            device.is_cuda() && std::env::var("EXLLAMA_GPU_EMBEDDING_CPU").as_deref() == Ok("1");
        let mut qhat = HashMap::new();
        let mut vecs = HashMap::new();
        let mut norm1 = HashMap::new();
        let mut luts = [None, None, None];
        let mut luts_i8 = [None, None, None];
        let mut w_scales = [0.0f32; 3];
        let mode = if packed {
            LoadMode::GpuPacked
        } else {
            LoadMode::Packed
        };
        checkpoint.stream_weights(selection, mode, |name, weight| {
            match weight {
                LoadedWeight::Matrix(m) => {
                    let vals: Vec<f16> = m.data.iter().map(|&v| f16::from_f32(v)).collect();
                    let t = Tensor::from_slice(&vals, (m.rows, m.cols), device)
                        .map_err(|e| format!("{name}: upload matrix: {e}"))?;
                    mats.insert(name, t);
                }
                LoadedWeight::Embedding(emb) => {
                    if host_embedding_requested
                        && (name == format!("{prefix}embed_tokens.weight")
                            || name == "model.embed_tokens.weight")
                    {
                        host_embedding = Some((name, emb));
                    } else {
                        let t = Tensor::from_slice(
                            emb.data.reinterpret_cast::<f16>(),
                            (emb.rows, emb.cols),
                            device,
                        )
                        .map_err(|e| format!("{name}: upload embedding: {e}"))?;
                        mats.insert(name, t);
                    }
                }
                LoadedWeight::Vector(v) => {
                    let t = Tensor::from_slice(&v, (v.len(),), device)
                        .map_err(|e| format!("{name}: upload vector: {e}"))?;
                    // RMSNorm always multiplies by (1 + w); bake it once.
                    if name.ends_with("norm.weight") {
                        norm1.insert(name.clone(), t.affine(1.0, 1.0).ce()?);
                    }
                    vecs.insert(name, t);
                }
                LoadedWeight::Linear(ql) => {
                    qhat.insert(name, QuantWeight::Dense(ql.upload_device(device)?));
                }
                LoadedWeight::Packed(up) => {
                    let nw = up.layout.words_per_tile / 2;
                    let trellis = Tensor::from_slice(
                        &up.words,
                        (up.layout.tiles_k, up.layout.tiles_n, nw),
                        device,
                    )
                    .map_err(|e| format!("{}: upload trellis: {}", name, e))?;
                    let id = up.codebook.id();
                    if luts[id].is_none() {
                        let lut = Tensor::from_slice(
                            &crate::exl3::codebook_lut_f32(up.codebook),
                            (65536,),
                            device,
                        )
                        .map_err(|e| format!("{}: upload codebook LUT: {}", name, e))?;
                        luts[id] = Some(lut);
                    }
                    let lut = luts[id].as_ref().expect("LUT just uploaded").clone();
                    if luts_i8[id].is_none() {
                        let (bytes, scale) = crate::exl3::codebook_lut_i8(up.codebook);
                        let t = Tensor::from_slice(&bytes, (65536,), device)
                            .map_err(|e| format!("{}: upload INT8 codebook LUT: {}", name, e))?;
                        luts_i8[id] = Some(t);
                        w_scales[id] = scale;
                    }
                    let lut_i8 = luts_i8[id]
                        .as_ref()
                        .expect("INT8 LUT just uploaded")
                        .clone();
                    let suh = Tensor::from_slice(&up.suh, (up.layout.k,), device).ce()?;
                    let svh = Tensor::from_slice(&up.svh, (up.layout.n,), device).ce()?;
                    let suh_h: Vec<f16> = up.suh.iter().map(|v| f16::from_f32(*v)).collect();
                    let svh_h: Vec<f16> = up.svh.iter().map(|v| f16::from_f32(*v)).collect();
                    let suh_f16 = Tensor::from_slice(&suh_h, (up.layout.k,), device).ce()?;
                    let svh_f16 = Tensor::from_slice(&svh_h, (up.layout.n,), device).ce()?;
                    let weight = QuantWeight::Packed {
                        trellis,
                        lut,
                        lut_i8,
                        w_scale: w_scales[id],
                        suh,
                        svh,
                        suh_f16,
                        svh_f16,
                        codebook: up.codebook,
                        layout: up.layout,
                    };
                    qhat.insert(name, weight);
                }
            }
            Ok(())
        })?;
        // A tied LM head depends on the device table. Only offload when an
        // actual separately loaded output head resolves via linear().
        // Use the exact same aliases as linear(); otherwise a prefixed bare
        // lm_head could incorrectly admit offload for a tied checkpoint.
        let head_loaded = Self::has_untied_head(prefix, &mats, &qhat);
        if !head_loaded {
            if let Some((name, emb)) = host_embedding.take() {
                eprintln!(
                    "[gpu] CPU embedding unavailable for tied output head; retaining GPU table"
                );
                let t = Tensor::from_slice(
                    emb.data.reinterpret_cast::<f16>(),
                    (emb.rows, emb.cols),
                    device,
                )
                .map_err(|e| format!("{name}: upload tied embedding: {e}"))?;
                mats.insert(name, t);
            }
        }
        let host_embedding = host_embedding.map(|(_, emb)| emb);
        if let Some(emb) = &host_embedding {
            eprintln!(
                "[gpu] experimental CPU embedding active: {}x{} ({:.1} MiB host)",
                emb.rows,
                emb.cols,
                emb.data.len() as f64 * 2.0 / 1048576.0
            );
        }
        let qhat_bytes: usize = qhat.values().map(QuantWeight::device_bytes).sum();
        let rope_cos_t = Tensor::from_slice(rope_cos, (context_size, rope_half), device).ce()?;
        let rope_sin_t = Tensor::from_slice(rope_sin, (context_size, rope_half), device).ce()?;
        // `mats` holds only fp16 tensors (plain matrices + embeddings).
        let mats_bytes: usize = mats.values().map(|t| t.elem_count() * 2).sum();
        eprintln!(
            "[gpu] weights uploaded (mode={}): {} matrices ({:.1} MiB), {} quantized linears ({:.1} MiB), {} vectors; config: layers={} ctx={} nh={} nkv={} hd={} nvh={}",
            if packed { "packed" } else { "f16" },
            mats.len(),
            mats_bytes as f64 / 1048576.0,
            qhat.len(),
            qhat_bytes as f64 / 1048576.0,
            vecs.len(),
            config.num_layers,
            context_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.linear_num_value_heads,
        );
        Ok(Arc::new(Self {
            device: device.clone(),
            prefix: prefix.to_owned(),
            cfg: GpuCfg {
                num_layers: config.num_layers,
                hidden_size: config.hidden_size,
                vocab_size: config.vocab_size,
                num_attention_heads: config.num_attention_heads,
                num_key_value_heads: config.num_key_value_heads,
                head_dim: config.head_dim,
                layer_types: config.layer_types.clone(),
                full_attention_interval: config.full_attention_interval,
                linear_conv_kernel_dim: config.linear_conv_kernel_dim,
                linear_key_head_dim: config.linear_key_head_dim,
                linear_num_key_heads: config.linear_num_key_heads,
                linear_num_value_heads: config.linear_num_value_heads,
                linear_value_head_dim: config.linear_value_head_dim,
                rms_norm_eps: config.rms_norm_eps,
                context_size,
                rope_half,
                recurrent_fp16,
            },
            mats,
            host_embedding,
            qhat,
            vecs,
            norm1,
            rope_cos: rope_cos_t,
            rope_sin: rope_sin_t,
        }))
    }

    fn candidates(&self, name: &str) -> Vec<String> {
        Self::weight_candidates(&self.prefix, name)
    }

    fn weight_candidates(prefix: &str, name: &str) -> Vec<String> {
        let mut out = vec![
            format!("{}{}", prefix, name),
            format!("{}{}.weight", prefix, name),
            name.to_string(),
            format!("{}.weight", name),
        ];
        if name == "lm_head.weight" {
            // EXL3 stores the (possibly quantized) head under the bare base
            // name. The embedding table is handled as a *last* resort in
            // `linear()` — putting it here would shadow an untied quantized
            // head (both have shape (vocab, hidden), so no error is raised).
            out.push("lm_head".to_string());
        }
        out
    }

    fn has_untied_head(
        prefix: &str,
        mats: &HashMap<String, Tensor>,
        qhat: &HashMap<String, QuantWeight>,
    ) -> bool {
        Self::weight_candidates(prefix, "lm_head.weight")
            .iter()
            .any(|name| mats.contains_key(name) || qhat.contains_key(name))
    }

    fn mat(&self, name: &str) -> Option<&Tensor> {
        self.candidates(name).iter().find_map(|k| self.mats.get(k))
    }

    fn q(&self, name: &str) -> Option<&QuantWeight> {
        self.candidates(name).iter().find_map(|k| self.qhat.get(k))
    }

    fn vec(&self, name: &str) -> Result<&Tensor, String> {
        let prefixed = format!("{}{}", self.prefix, name);
        self.vecs
            .get(&prefixed)
            .or_else(|| self.vecs.get(name))
            .ok_or_else(|| format!("missing vector tensor `{}`", name))
    }

    /// Precomputed `(1 + w)` for a norm vector. Falls back to computing it on
    /// the fly if called with a name that was not loaded as a norm vector.
    fn norm1(&self, name: &str) -> Result<Tensor, String> {
        let prefixed = format!("{}{}", self.prefix, name);
        if let Some(t) = self.norm1.get(&prefixed).or_else(|| self.norm1.get(name)) {
            return Ok(t.clone());
        }
        self.vec(name)?.affine(1.0, 1.0).ce()
    }

    /// hadamard H128 applied independently to each 128-element block.
    // Test-only reference path; production uses the host-folded weight.
    #[cfg(test)]
    fn hadamard(&self, v: &Tensor, h128: &Tensor) -> Result<Tensor, String> {
        let len = v.elem_count();
        if len == 0 || !len.is_multiple_of(128) {
            return Err(format!(
                "Hadamard needs a multiple of 128 elements, got {}",
                len
            ));
        }
        let blocks = len / 128;
        let out = matmul_c(&v.reshape((blocks, 128)).ce()?, h128)?;
        out.flatten_all().ce()
    }

    /// `y = W @ x`, W stored (out, in) F16. The GEMM is done on device.
    fn matmul_w(w: &Tensor, x: &Tensor) -> Result<Tensor, String> {
        let k = x.dim(0).ce()?;
        let in_dim = w.dim(1).ce()?;
        if in_dim != k {
            return Err(format!(
                "matmul: weight input dim {} does not match input length {}",
                in_dim, k
            ));
        }
        let x16 = x.to_dtype(DType::F16).ce()?.reshape((k, 1)).ce()?;
        let y = matmul_c(w, &x16)?;
        y.to_dtype(x.dtype()).ce()?.flatten_all().ce()
    }

    /// `y = x @ W^T` for a *batch* of rows: `x` is `(n_tokens, in_features)`,
    /// `w` is `(out_features, in_features)` F16. Used by the batched prefill
    /// path; the decode path keeps the single-row `matmul_w`.
    pub(crate) fn matmul_b(w: &Tensor, x: &Tensor) -> Result<Tensor, String> {
        let in_dim = x.dim(1).ce()?;
        let k = w.dim(1).ce()?;
        if k != in_dim {
            return Err(format!(
                "matmul: weight input dim {} does not match input length {}",
                k, in_dim
            ));
        }
        // Compute W @ Xᵀ and transpose the result. matmul_c makes operands
        // contiguous; passing Wᵀ would copy the whole weight matrix per call.
        let xt = x.to_dtype(DType::F16).ce()?.t().ce()?;
        let y = matmul_c(w, &xt)?;
        y.t().ce()?.contiguous().ce()?.to_dtype(DType::F32).ce()
    }

    /// One EXL3 quantized linear, entirely on device. Both Hadamards and both
    /// sign vectors are baked into `w` at load time, so this is a single GEMV
    /// (`y = B @ x`) with no pointwise scaling kernels.
    // Test-only reference path; production uses matmul_w on the folded weight.
    #[cfg(test)]
    fn q_matmul(&self, w: &Tensor, x: &Tensor) -> Result<Tensor, String> {
        Self::matmul_w(w, x)
    }

    #[cfg(feature = "gpu-cuda")]
    fn upstream_fp32_gemv_enabled() -> bool {
        static ENABLED: crate::fused::EnvBool =
            crate::fused::EnvBool::new("EXLLAMA_UPSTREAM_FP32_GEMV");
        ENABLED.is_set()
    }

    #[cfg(feature = "gpu-cuda")]
    fn mcg6_head_gemm_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("EXLLAMA_MCG6_HEAD_GEMM").as_deref() == Ok("1"))
    }

    #[cfg(feature = "gpu-cuda")]
    fn mcg6_exact_head_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| match std::env::var("EXLLAMA_MCG6_EXACT_HEAD") {
            Ok(value) => value == "1",
            Err(std::env::VarError::NotPresent) => !Self::mcg6_head_gemm_enabled(),
            Err(std::env::VarError::NotUnicode(_)) => false,
        })
    }

    #[cfg(feature = "gpu-cuda")]
    fn mcg6_head_gemm_eligible(layout: PackedLayout, cb: usize, dtype: DType) -> bool {
        (
            layout.k,
            layout.n,
            layout.tiles_k,
            layout.tiles_n,
            layout.words_per_tile,
            layout.k_bits_int,
            layout.k_half,
            cb,
            dtype,
        ) == (2048, 248320, 128, 15520, 96, 6, false, 1, DType::F16)
    }

    /// Conservative graph guard scoped to models that can dispatch this head.
    #[cfg(feature = "gpu-cuda")]
    fn mcg6_head_may_dispatch(&self) -> bool {
        if !self.device.is_cuda()
            || !(Self::mcg6_head_gemm_enabled() || Self::mcg6_exact_head_enabled())
            || Self::exact_packed()
            || Self::int8_packed()
            || std::env::var_os("EXLLAMA_DISABLE_FUSED").is_some()
            || self.mat("lm_head.weight").is_some()
        {
            return false;
        }
        matches!(self.q("lm_head.weight"), Some(QuantWeight::Packed {layout,codebook,..})
            if Self::mcg6_head_gemm_eligible(*layout,codebook.id(),DType::F16))
    }

    /// Only the numerically different GEMM experiment conservatively blocks
    /// MTP graphs. The exact head is one-row only; verification graphs score
    /// four rows via `linear_batch` and never dispatch it.
    #[cfg(feature = "gpu-cuda")]
    fn mcg6_gemm_may_dispatch(&self) -> bool {
        self.mcg6_head_may_dispatch()
            && Self::mcg6_head_gemm_enabled()
            && !Self::mcg6_exact_head_enabled()
    }

    #[cfg(feature = "gpu-cuda")]
    fn upstream_pair_gemv_enabled() -> bool {
        static ENABLED: crate::fused::EnvBool =
            crate::fused::EnvBool::new("EXLLAMA_UPSTREAM_PAIR_GEMV");
        ENABLED.is_set()
    }

    /// `EXLLAMA_PACKED_EXACT=1` selects the hand-written exact kernel instead
    /// of the vendored ExLlamaV3 GEMV (useful for A/B and bit-exact checks).
    fn exact_packed() -> bool {
        static EXACT: crate::fused::EnvBool = crate::fused::EnvBool::new("EXLLAMA_PACKED_EXACT");
        EXACT.is_set()
    }

    /// `EXLLAMA_PACKED_INT8=1` opts into the vendored upstream INT8-activation
    /// GEMV for mul1 linears (residual mode).
    fn int8_packed() -> bool {
        static INT8: crate::fused::EnvBool = crate::fused::EnvBool::new("EXLLAMA_PACKED_INT8");
        INT8.is_set()
    }

    /// Performance defaults were measured with the standard packed kernels.
    fn standard_packed_kernels() -> bool {
        !Self::exact_packed()
            && !Self::int8_packed()
            && [
                "EXLLAMA_PACKED_F16",
                "EXLLAMA_PACKED_DP4A",
                "EXLLAMA_DISABLE_FUSED",
            ]
            .into_iter()
            .all(|flag| std::env::var_os(flag).is_none())
    }

    /// The per-slice-scale ("sq") INT8 kernel is a regular launch and also
    /// covers vocab-sized linears. `EXLLAMA_PACKED_INT8_SQ=0` forces the old
    /// cooperative kernel for A/B testing.
    fn int8_sq() -> bool {
        static SQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *SQ.get_or_init(|| std::env::var_os("EXLLAMA_PACKED_INT8_SQ").is_none_or(|v| v != "0"))
    }

    /// One EXL3 linear from the packed trellis. The default path for 2/3/4 bpw
    /// runs the vendored upstream GEMV kernel (one launch, tensor cores, exact
    /// CPU fallback). Other bitrates keep the hand-written exact kernels.
    #[allow(clippy::too_many_arguments)]
    fn packed_linear(
        trellis: &Tensor,
        lut: &Tensor,
        lut_i8: &Tensor,
        w_scale: f32,
        suh: &Tensor,
        svh: &Tensor,
        suh_f16: &Tensor,
        svh_f16: &Tensor,
        codebook: Codebook,
        layout: PackedLayout,
        x: &Tensor,
    ) -> Result<Tensor, String> {
        if x.elem_count() != layout.k {
            return Err(format!(
                "packed linear input has {} values, expected k={}",
                x.elem_count(),
                layout.k
            ));
        }
        let x = x.reshape((layout.k,)).ce()?;
        let cb = codebook.id();
        #[cfg(feature = "gpu-cuda")]
        if Self::upstream_fp32_gemv_enabled() && !Self::exact_packed() && !Self::int8_packed() {
            if let Some(y) =
                upstream_fp32_gemv::try_gemv(trellis, &x, suh_f16, svh_f16, layout, cb).ce()?
            {
                return Ok(y);
            }
        }
        // Upstream's fused INT8-activation GEMV only supports the mul1
        // codebook. Opt in with EXLLAMA_PACKED_INT8=1 for A/B; the residual
        // instance keeps accuracy close to the fp16 path.
        let coop_ok = crate::fused::exllama_gemv_int8_supported(layout, cb);
        let sq_ok = crate::fused::exllama_gemv_int8_sq_supported(layout, cb);
        if !Self::exact_packed() && Self::int8_packed() && (coop_ok || sq_ok) {
            // The INT8 kernel applies the input Hadamard itself, so pass the
            // original activation (not the pre-transformed xr).
            let xh = x.to_dtype(candle_core::DType::F16).ce()?;
            if Self::int8_sq() && sq_ok {
                match crate::fused::exllama_gemv_int8_sq(trellis, &xh, suh_f16, svh_f16, layout) {
                    Ok(y) => return y.to_dtype(x.dtype()).ce(),
                    Err(e) => eprintln!(
                        "[int8 sq] n={} k={}: {e}; falling back to {}",
                        layout.n,
                        layout.k,
                        if coop_ok { "cooperative" } else { "exact" }
                    ),
                }
            }
            if coop_ok {
                return crate::fused::exllama_gemv_int8(trellis, &xh, suh_f16, svh_f16, layout)?
                    .to_dtype(x.dtype())
                    .ce();
            }
        }
        // Default path for bitrates the vendored GEMV has no instances for
        // (integer 5/6 and half 1.5/2.5/3.5, mul1): upstream's regular GEMM.
        // INT8 (opt-in) takes priority above and covers the same layouts.
        if !Self::exact_packed()
            && !Self::int8_packed()
            && crate::fused::exllama_gemm_supported(layout, cb)
        {
            return crate::fused::exllama_gemm(trellis, &x, suh_f16, svh_f16, layout, x.dtype());
        }
        if Self::exact_packed() || !crate::fused::exllama_gemv_supported(layout, cb) {
            let xr = crate::fused::input_hadamard(&x.to_dtype(DType::F32).ce()?, suh)?;
            return crate::fused::packed_linear(trellis, &xr, lut, lut_i8, w_scale, svh, layout)?
                .to_dtype(x.dtype())
                .ce();
        }
        crate::fused::exllama_gemv(trellis, &x, suh, svh, suh_f16, svh_f16, lut, cb, layout)
    }

    /// Resolve the embedding table (shared by the token lookup and the tied
    /// lm_head fallback).
    fn embedding_table(&self) -> Option<&Tensor> {
        let name = format!("{}embed_tokens.weight", self.prefix);
        self.mats
            .get(&name)
            .or_else(|| self.mats.get("model.embed_tokens.weight"))
    }

    /// Batched variant of `linear`: `x` is `(n_tokens, in_features)`. Packed
    /// projections decode trellis fragments in the GEMM, not into a dense matrix.
    fn linear_batch(&self, name: &str, x: &Tensor) -> Result<Tensor, String> {
        self.linear_batch_with_tile(name, x, None)
    }

    fn linear_batch_with_tile(
        &self,
        name: &str,
        x: &Tensor,
        #[cfg_attr(not(feature = "gpu-cuda"), allow(unused_variables))] tile: Option<usize>,
    ) -> Result<Tensor, String> {
        if let Some(w) = self.mat(name) {
            return Self::matmul_b(w, x);
        }
        if let Some(q) = self.q(name) {
            return match q {
                QuantWeight::Dense(w) => Self::matmul_b(w, x),
                QuantWeight::Packed {
                    trellis,
                    lut,
                    suh,
                    svh,
                    layout,
                    ..
                } if self.device.is_cpu() => {
                    crate::fused::packed_linear_batch_cpu(trellis, x, suh, svh, lut, *layout)
                }
                #[cfg(feature = "gpu-cuda")]
                QuantWeight::Packed {
                    trellis,
                    suh_f16,
                    svh_f16,
                    codebook,
                    layout,
                    ..
                } => crate::fused::exllama_gemm_batch(
                    trellis,
                    x,
                    suh_f16,
                    svh_f16,
                    *layout,
                    codebook.id(),
                    tile,
                )
                .map_err(|e| format!("packed batched linear `{name}`: {e}")),
                #[cfg(not(feature = "gpu-cuda"))]
                QuantWeight::Packed { .. } => {
                    Err("packed batched prefill requires CUDA or Candle CPU".into())
                }
            };
        }
        // Tied checkpoints have no separate lm_head: the embedding table is
        // the output projection. Only try it after the plain and quantized
        // heads so an untied quantized lm_head is never shadowed.
        if name == "lm_head.weight" {
            if let Some(w) = self.embedding_table() {
                return Self::matmul_b(w, x);
            }
        }
        Err(format!("missing linear weight `{}`", name))
    }

    /// True when every quantized linear in the model is a dense f16 matrix.
    fn all_dense(&self) -> bool {
        self.qhat
            .values()
            .all(|q| matches!(q, QuantWeight::Dense(_)))
    }

    fn supports_packed_prefill(&self) -> bool {
        match &self.device {
            Device::Cpu => true,
            #[cfg(feature = "gpu-cuda")]
            Device::Cuda(_) => self.qhat.values().all(|q| match q {
                QuantWeight::Dense(_) => true,
                QuantWeight::Packed {
                    layout, codebook, ..
                } => crate::fused::exllama_gemm_batch_supported(*layout, codebook.id()),
            }),
            _ => false,
        }
    }

    fn linear(&self, name: &str, x: &Tensor) -> Result<Tensor, String> {
        if let Some(w) = self.mat(name) {
            return Self::matmul_w(w, x);
        }
        if let Some(q) = self.q(name) {
            #[cfg(all(test, feature = "gpu-cuda"))]
            if name == "lm_head.weight"
                && self.device.is_cuda()
                && std::env::var("MATCHED_MCG_EXACT_DECODE").as_deref() == Ok("1")
            {
                if let QuantWeight::Packed {
                    trellis,
                    lut,
                    suh,
                    svh,
                    codebook,
                    layout,
                    ..
                } = q
                {
                    if Self::mcg6_head_gemm_eligible(*layout, codebook.id(), x.dtype())
                        && x.dims() == [layout.k]
                    {
                        static PTX: std::sync::OnceLock<String> = std::sync::OnceLock::new();
                        let ptx = PTX.get_or_init(|| {
                            std::fs::read_to_string(
                                std::env::var("MATCHED_MCG_EXACT_PTX").expect("diagnostic PTX"),
                            )
                            .unwrap()
                        });
                        static FIRST: std::sync::Once = std::sync::Once::new();
                        FIRST
                            .call_once(|| eprintln!("[test] MCG exact head diagnostic dispatched"));
                        return crate::fused::mcg6_exact_head(trellis, x, lut, suh, svh, ptx);
                    }
                }
            }
            #[cfg(feature = "gpu-cuda")]
            if name == "lm_head.weight"
                && self.device.is_cuda()
                && Self::mcg6_exact_head_enabled()
                && !MCG_EXACT_HEAD_FAILED.load(std::sync::atomic::Ordering::Relaxed)
                && !Self::exact_packed()
                && !Self::int8_packed()
                && std::env::var_os("EXLLAMA_DISABLE_FUSED").is_none()
            {
                if let QuantWeight::Packed {
                    trellis,
                    lut,
                    suh,
                    svh,
                    codebook,
                    layout,
                    ..
                } = q
                {
                    if Self::mcg6_head_gemm_eligible(*layout, codebook.id(), x.dtype())
                        && x.dims() == [layout.k]
                    {
                        let dispatch = || {
                            crate::fused::mcg6_exact_head(
                                trellis,
                                x,
                                lut,
                                suh,
                                svh,
                                crate::fused::MCG6_EXACT_HEAD_PTX,
                            )
                        };
                        #[cfg(test)]
                        let attempt = if std::env::var("MATCHED_MCG_EXACT_FORCE_FAIL").as_deref()
                            == Ok("1")
                        {
                            Err("injected exact-head failure".to_string())
                        } else {
                            dispatch()
                        };
                        #[cfg(not(test))]
                        let attempt = dispatch();
                        match attempt {
                            Ok(y) => {
                                static FIRST: std::sync::Once = std::sync::Once::new();
                                FIRST.call_once(|| {
                                    eprintln!("[gpu] MCG exact output-head dispatched")
                                });
                                static TRACE_ENABLED: std::sync::OnceLock<bool> =
                                    std::sync::OnceLock::new();
                                if *TRACE_ENABLED.get_or_init(|| {
                                    std::env::var("EXLLAMA_MCG6_HEAD_TRACE").as_deref() == Ok("1")
                                }) {
                                    static TRACE_CALLS: std::sync::atomic::AtomicUsize =
                                        std::sync::atomic::AtomicUsize::new(0);
                                    let calls = TRACE_CALLS
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                        + 1;
                                    if calls.is_multiple_of(64) {
                                        eprintln!("[gpu] MCG_EXACT_HEAD_TRACE calls={calls}");
                                    }
                                }
                                #[cfg(test)]
                                MCG_EXACT_HEAD_TEST_CALLS
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                return Ok(y);
                            }
                            Err(error) => {
                                MCG_EXACT_HEAD_FAILED
                                    .store(true, std::sync::atomic::Ordering::Relaxed);
                                static FIRST: std::sync::Once = std::sync::Once::new();
                                FIRST.call_once(||eprintln!("[gpu] MCG exact output-head failed ({error}); using existing fallback"));
                            }
                        }
                    }
                }
            }
            #[cfg(feature = "gpu-cuda")]
            if name == "lm_head.weight"
                && self.device.is_cuda()
                && Self::mcg6_head_gemm_enabled()
                && !Self::mcg6_exact_head_enabled()
                && !MCG_HEAD_GEMM_FAILED.load(std::sync::atomic::Ordering::Relaxed)
                && !Self::exact_packed()
                && !Self::int8_packed()
                && std::env::var_os("EXLLAMA_DISABLE_FUSED").is_none()
            {
                if let QuantWeight::Packed {
                    trellis,
                    suh_f16,
                    svh_f16,
                    codebook,
                    layout,
                    ..
                } = q
                {
                    if Self::mcg6_head_gemm_eligible(*layout, codebook.id(), x.dtype())
                        && x.dims() == [layout.k]
                    {
                        let dispatch = || {
                            crate::fused::exllama_gemm_batch(
                                trellis,
                                &x.unsqueeze(0).ce()?,
                                suh_f16,
                                svh_f16,
                                *layout,
                                codebook.id(),
                                Some(3),
                            )
                        };
                        #[cfg(test)]
                        let attempt =
                            if std::env::var("MATCHED_MCG_HEAD_FORCE_FAIL").as_deref() == Ok("1") {
                                Err("injected MCG head diagnostic failure".to_string())
                            } else {
                                dispatch()
                            };
                        #[cfg(not(test))]
                        let attempt = dispatch();
                        match attempt {
                            Ok(y) => {
                                static FIRST: std::sync::Once = std::sync::Once::new();
                                FIRST.call_once(|| {
                                    eprintln!(
                                        "[gpu] experimental MCG 6-bpw output-head GEMM dispatched"
                                    )
                                });
                                static TRACE_ENABLED: std::sync::OnceLock<bool> =
                                    std::sync::OnceLock::new();
                                if *TRACE_ENABLED.get_or_init(|| {
                                    std::env::var("EXLLAMA_MCG6_HEAD_TRACE").as_deref() == Ok("1")
                                }) {
                                    static TRACE_CALLS: std::sync::atomic::AtomicUsize =
                                        std::sync::atomic::AtomicUsize::new(0);
                                    let calls = TRACE_CALLS
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                        + 1;
                                    if calls.is_multiple_of(64) {
                                        eprintln!("[gpu] MCG_HEAD_TRACE calls={calls}");
                                    }
                                }
                                #[cfg(test)]
                                MCG_HEAD_TEST_CALLS
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                return y.squeeze(0).ce()?.to_dtype(x.dtype()).ce();
                            }
                            Err(error) => {
                                MCG_HEAD_GEMM_FAILED
                                    .store(true, std::sync::atomic::Ordering::Relaxed);
                                static FIRST_FAILURE: std::sync::Once = std::sync::Once::new();
                                FIRST_FAILURE.call_once(|| eprintln!("[gpu] experimental MCG output-head GEMM failed ({error}); using existing fallback"));
                            }
                        }
                    }
                }
            }
            return match q {
                QuantWeight::Dense(w) => Self::matmul_w(w, x),
                QuantWeight::Packed {
                    trellis,
                    lut,
                    lut_i8,
                    w_scale,
                    suh,
                    svh,
                    suh_f16,
                    svh_f16,
                    codebook,
                    layout,
                } => Self::packed_linear(
                    trellis, lut, lut_i8, *w_scale, suh, svh, suh_f16, svh_f16, *codebook, *layout,
                    x,
                ),
            };
        }
        // Tied checkpoints have no separate lm_head: the embedding table is
        // the output projection. Only try it after the plain and quantized
        // heads so an untied quantized lm_head is never shadowed.
        if name == "lm_head.weight" {
            if let Some(w) = self.embedding_table() {
                return Self::matmul_w(w, x);
            }
        }
        Err(format!("missing linear weight `{}`", name))
    }

    /// Pair only eligible eager gate/up projections. Any unsupported weights
    /// retain the exact same independent dispatch and error behavior as before.
    fn linear_gate_up(
        &self,
        gate_name: &str,
        up_name: &str,
        x: &Tensor,
    ) -> Result<(Tensor, Tensor), String> {
        #[cfg(feature = "gpu-cuda")]
        if Self::upstream_fp32_gemv_enabled()
            && Self::upstream_pair_gemv_enabled()
            && !Self::exact_packed()
            && !Self::int8_packed()
        {
            if let Some(pair) = self.try_paired_linears(gate_name, up_name, x)? {
                static REPORTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
                if REPORTED.set(()).is_ok() {
                    eprintln!("[gpu] experimental paired gate/up GEMV dispatched ({gate_name}, {up_name})");
                }
                return Ok(pair);
            }
        }
        Ok((self.linear(gate_name, x)?, self.linear(up_name, x)?))
    }

    #[cfg(feature = "gpu-cuda")]
    fn try_paired_linears(
        &self,
        gate_name: &str,
        up_name: &str,
        x: &Tensor,
    ) -> Result<Option<(Tensor, Tensor)>, String> {
        // linear() prioritizes dense weights over qhat, including aliases.
        if self.mat(gate_name).is_some() || self.mat(up_name).is_some() {
            return Ok(None);
        }
        let (
            Some(QuantWeight::Packed {
                trellis: gt,
                suh_f16: gs,
                svh_f16: gv,
                layout: gl,
                codebook: gc,
                ..
            }),
            Some(QuantWeight::Packed {
                trellis: ut,
                suh_f16: us,
                svh_f16: uv,
                layout: ul,
                codebook: uc,
                ..
            }),
        ) = (self.q(gate_name), self.q(up_name))
        else {
            return Ok(None);
        };
        let split = upstream_fp32_gemv::requested_split().ce()?;
        upstream_fp32_gemv_pair::pair(x, gt, ut, gs, us, gv, uv, *gl, *ul, gc.id(), uc.id(), split)
            .ce()
    }

    fn embedding(&self, token: u32, dtype: DType) -> Result<Tensor, String> {
        if self.host_embedding.is_some() {
            return self.embedding_rows(&[token], dtype)?.get(0).ce();
        }
        let table = self
            .embedding_table()
            .ok_or_else(|| "missing embedding tensor `embed_tokens.weight`".to_string())?;
        let row = table.get(token as usize).ce()?;
        row.to_dtype(dtype).ce()
    }

    /// Gather a batch from the shared host table or the existing device table.
    fn embedding_rows(&self, ids: &[u32], dtype: DType) -> Result<Tensor, String> {
        if ids.is_empty() {
            return Err("empty embedding token batch".into());
        }
        if let Some(table) = &self.host_embedding {
            let count = ids
                .len()
                .checked_mul(table.cols)
                .ok_or("embedding batch too large")?;
            let mut rows = Vec::<f16>::with_capacity(count);
            for &id in ids {
                let row = id as usize;
                if row >= table.rows {
                    return Err(format!(
                        "token {id} outside embedding vocabulary {}",
                        table.rows
                    ));
                }
                let start = row
                    .checked_mul(table.cols)
                    .ok_or("embedding row overflow")?;
                let end = start
                    .checked_add(table.cols)
                    .ok_or("embedding row overflow")?;
                let data = table
                    .data
                    .get(start..end)
                    .ok_or("invalid host embedding storage")?;
                rows.extend_from_slice(data.reinterpret_cast::<f16>());
            }
            // Keep the pageable staging Vec alive until CUDA has consumed it.
            // Do not rely on asynchronous host copies completing before return.
            let uploaded = Tensor::from_slice(&rows, (ids.len(), table.cols), &self.device).ce()?;
            #[cfg(feature = "gpu-cuda")]
            if let Device::Cuda(device) = &self.device {
                device
                    .cuda_stream()
                    .synchronize()
                    .map_err(|e| format!("embedding upload sync: {e:?}"))?;
            }
            return uploaded.to_dtype(dtype).ce();
        }
        let table = self
            .embedding_table()
            .ok_or("missing embedding tensor `embed_tokens.weight`")?;
        let vocab = table.dim(0).ce()?;
        if ids.iter().any(|&id| id as usize >= vocab) {
            return Err("token outside embedding vocabulary".into());
        }
        let ids = Tensor::from_slice(ids, (ids.len(),), &self.device).ce()?;
        table.index_select(&ids, 0).ce()?.to_dtype(dtype).ce()
    }

    /// RMSNorm with a raw norm weight. Used by tests and non-standard callers;
    /// the forward path calls `rms_norm_with` with a precomputed `(1 + w)`.
    // Test-only reference path; the forward path uses rms_norm_with.
    #[cfg(test)]
    fn rms_norm(&self, x: &Tensor, w: &Tensor) -> Result<Tensor, String> {
        let w1 = w.affine(1.0, 1.0).ce()?;
        self.rms_norm_with(x, &w1)
    }

    /// RMSNorm with `w1 = 1 + w` already computed (at load time in the forward
    /// path). Saves a full-size affine kernel on every invocation.
    fn rms_norm_with(&self, x: &Tensor, w1: &Tensor) -> Result<Tensor, String> {
        // Reduce over the *last* dim. For a 1-D `(hidden,)` vector that is the
        // whole vector; for the 2-D `(heads, head_dim)` q/k norms it must be
        // one scale *per head* — reducing over dim 0 instead would share a
        // scale across heads and diverge from CPU `Model::rms_norm` (which
        // normalizes each q/k head independently).
        let rank = x.rank();
        let expected_w = if rank == 2 {
            x.dim(1).ce()?
        } else {
            x.elem_count()
        };
        if w1.elem_count() != expected_w {
            return Err(format!(
                "RMSNorm weight has {} elements, expected {} (input rank {})",
                w1.elem_count(),
                expected_w,
                rank
            ));
        }
        // Fused into one kernel on CUDA; the CPU implementation is numerically
        // identical and doubles as the fallback if a kernel cannot be loaded.
        crate::fused::rms_norm(x, w1, self.cfg.rms_norm_eps)
    }

    fn rope(
        &self,
        x: &Tensor,
        heads: usize,
        head_len: usize,
        pos: usize,
    ) -> Result<Tensor, String> {
        let half = self.cfg.rope_half;
        if half == 0 || pos >= self.cfg.context_size {
            return Ok(x.clone());
        }
        if head_len < half * 2 {
            return Err(format!(
                "partial rotary dim {} exceeds head_dim {}",
                half * 2,
                head_len
            ));
        }
        if x.elem_count() != heads * head_len {
            return Err(format!(
                "RoPE input has {} elements, expected heads*head_dim={}",
                x.elem_count(),
                heads * head_len
            ));
        }
        // Tables are (context, rope_half) row-major: one *row* per position.
        let c = self
            .rope_cos
            .narrow(0, pos, 1)
            .ce()?
            .reshape((1, half))
            .ce()?;
        let s = self
            .rope_sin
            .narrow(0, pos, 1)
            .ce()?
            .reshape((1, half))
            .ce()?;
        // Only the first `2*half` dims rotate; the tail passes through. Both
        // paths are numerically identical, including that unrotated tail.
        crate::fused::rope(x, &c, &s, heads, head_len, half)
    }

    fn is_full(&self, layer: usize) -> bool {
        if layer < self.cfg.layer_types.len() {
            self.cfg.layer_types[layer] == "full_attention"
        } else {
            (layer + 1).is_multiple_of(self.cfg.full_attention_interval)
        }
    }
}

type KvCacheMode = crate::kv_cache_quant::Mode;

/// Mutable per-instance device state.
pub(crate) struct GpuState {
    position: usize,
    /// (context, nkv * hd), FP16. Empty for quantized mode.
    full: Vec<(Tensor, Tensor)>,
    #[cfg(feature = "gpu-cuda")]
    quantized_full: Vec<(kv_cache_quant::PackedRows, kv_cache_quant::PackedRows)>,
    #[cfg(feature = "gpu-cuda")]
    kv_staging: kv_cache_quant::Staging,
    #[cfg(feature = "gpu-cuda")]
    paged: Option<kv_pages::PagedKv>,
    /// Conv (hist, conv_dim) and recurrent state (nvh, kd, vd), FP32 or FP16.
    linear: Vec<(Tensor, usize, Tensor)>,
    /// Logits from the most recent forward, kept on device for sampling.
    logits: Option<Tensor>,
    mtp_hidden: Option<Tensor>,
}

/// Compact post-prefill snapshot (only the used KV prefix).
pub(crate) struct GpuSnapshot {
    position: usize,
    full: Vec<(Tensor, Tensor)>,
    #[cfg(feature = "gpu-cuda")]
    quantized_full: Vec<(kv_cache_quant::PackedPrefix, kv_cache_quant::PackedPrefix)>,
    #[cfg(feature = "gpu-cuda")]
    paged: Option<kv_pages::Snapshot>,
    linear: Vec<(Tensor, usize, Tensor)>,
    /// Post-prefill logits, so `n > 1` choices can sample without a host copy.
    logits: Option<Tensor>,
    mtp_hidden: Option<Tensor>,
}

#[cfg(feature = "gpu-cuda")]
pub(crate) struct RamSnapshot {
    position: usize,
    conv_positions: Vec<usize>,
    logits: Option<(candle_core::Shape, DType)>,
    mtp_hidden: Option<(candle_core::Shape, DType)>,
    image: kv_ram::Image,
}

impl GpuState {
    #[cfg(feature = "gpu-cuda")]
    fn ram_views(&self, len: usize) -> Result<Vec<Tensor>, String> {
        let paged = self.paged.as_ref().ok_or("pinned KV requires paging")?;
        let mut views = paged.ram_views(len)?;
        for (conv, _, recurrent) in &self.linear {
            // Some models have a length-one convolution kernel (no ring).
            views.extend(
                [conv, recurrent]
                    .into_iter()
                    .filter(|t| t.elem_count() != 0)
                    .cloned(),
            );
        }
        Ok(views)
    }

    #[cfg(feature = "gpu-cuda")]
    fn disk_views(&self, len: usize) -> Result<Vec<(crate::kv_disk::Role, Tensor)>, String> {
        use crate::kv_disk::Role;
        let paged = self.paged.as_ref().ok_or("KV SSD requires paging")?;
        let mut views = paged
            .ram_views(len)?
            .into_iter()
            .map(|t| (Role::Kv, t))
            .collect::<Vec<_>>();
        for (conv, _, recurrent) in &self.linear {
            if conv.elem_count() != 0 {
                views.push((Role::Conv, conv.clone()));
            }
            views.push((Role::Recurrent, recurrent.clone()));
        }
        Ok(views)
    }

    fn new(
        w: &GpuWeights,
        mode: KvCacheMode,
        #[cfg(feature = "gpu-cuda")] paged: Option<kv_pages::PagedKv>,
    ) -> Result<Self, String> {
        let cfg = &w.cfg;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        #[cfg(feature = "gpu-cuda")]
        let uses_pages = paged.is_some();
        #[cfg(not(feature = "gpu-cuda"))]
        let uses_pages = false;
        if cfg.context_size > 8192 && !uses_pages {
            // KV caches are allocated for the full context up front; at very
            // large values this is the dominant VRAM cost and a likely OOM.
            let nfull = (0..cfg.num_layers).filter(|&i| w.is_full(i)).count();
            let values = (cfg.context_size * kv) as f64;
            let bytes_per_layer = match mode {
                KvCacheMode::Fp16 => 4.0 * values,
                #[cfg(feature = "gpu-cuda")]
                KvCacheMode::Quantized { k, v } => values * f64::from(k.get() + v.get() + 1) / 8.0,
                #[cfg(not(feature = "gpu-cuda"))]
                KvCacheMode::Quantized { .. } => return Err("quantized KV requires CUDA".into()),
            };
            let mib = nfull as f64 * bytes_per_layer / 1048576.0;
            eprintln!(
                "[gpu] warning: context_size={} reserves ~{:.1} MiB of KV cache on device (reduce --context-size if OOM)",
                cfg.context_size, mib
            );
        }
        let mut full = Vec::new();
        #[cfg(feature = "gpu-cuda")]
        let mut quantized_full = Vec::new();
        let mut linear = Vec::new();
        for i in 0..cfg.num_layers {
            if w.is_full(i) {
                if uses_pages {
                    continue;
                }
                #[cfg(feature = "gpu-cuda")]
                if let KvCacheMode::Quantized { k, v } = mode {
                    quantized_full.push(Self::new_packed_kv(w, k, v)?);
                    continue;
                }
                let shape = (cfg.context_size, kv);
                full.push((
                    Tensor::zeros(shape, DType::F16, &w.device).ce()?,
                    Tensor::zeros(shape, DType::F16, &w.device).ce()?,
                ));
            } else {
                let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
                let val_dim = cfg.linear_value_head_dim * cfg.linear_num_value_heads;
                let conv_dim = key_dim * 2 + val_dim;
                let hist = cfg.linear_conv_kernel_dim - 1;
                let dtype = if cfg.recurrent_fp16 {
                    DType::F16
                } else {
                    DType::F32
                };
                linear.push((
                    Tensor::zeros(
                        (hist, conv_dim),
                        if cfg.recurrent_fp16 {
                            DType::BF16
                        } else {
                            DType::F32
                        },
                        &w.device,
                    )
                    .ce()?,
                    0,
                    Tensor::zeros(
                        (
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                        ),
                        dtype,
                        &w.device,
                    )
                    .ce()?,
                ));
            }
        }
        Ok(Self {
            position: 0,
            full,
            #[cfg(feature = "gpu-cuda")]
            quantized_full,
            #[cfg(feature = "gpu-cuda")]
            kv_staging: kv_cache_quant::Staging::default(),
            #[cfg(feature = "gpu-cuda")]
            paged,
            linear,
            logits: None,
            mtp_hidden: None,
        })
    }

    #[cfg(feature = "gpu-cuda")]
    fn new_packed_kv(
        w: &GpuWeights,
        k: crate::kv_cache_quant::Bits,
        v: crate::kv_cache_quant::Bits,
    ) -> Result<(kv_cache_quant::PackedRows, kv_cache_quant::PackedRows), String> {
        let cfg = &w.cfg;
        let width = cfg.num_key_value_heads * cfg.head_dim;
        let packed =
            |bits| kv_cache_quant::PackedRows::new(&w.device, cfg.context_size, width, bits).ce();
        Ok((packed(k)?, packed(v)?))
    }

    fn is_paged(&self) -> bool {
        #[cfg(feature = "gpu-cuda")]
        {
            self.paged.is_some()
        }
        #[cfg(not(feature = "gpu-cuda"))]
        {
            false
        }
    }

    fn reserve_kv(&mut self, _end: usize) -> Result<(), String> {
        #[cfg(feature = "gpu-cuda")]
        if let Some(paged) = &mut self.paged {
            paged.reserve(_end).map_err(kv_pages::page_error)?;
        }
        Ok(())
    }

    fn trim_kv(&mut self) {
        #[cfg(feature = "gpu-cuda")]
        if let Some(paged) = &mut self.paged {
            paged.truncate(self.position);
        }
    }

    fn full_layer_count(&self) -> usize {
        #[cfg(feature = "gpu-cuda")]
        if let Some(paged) = &self.paged {
            return paged.layer_count();
        }
        let count = self.full.len();
        #[cfg(feature = "gpu-cuda")]
        let count = count + self.quantized_full.len();
        count
    }

    fn attention_kv(&mut self, layer: usize, len: usize) -> Result<(Tensor, Tensor), String> {
        #[cfg(feature = "gpu-cuda")]
        if let Some(paged) = &self.paged {
            return paged.stage(layer, len, &mut self.kv_staging);
        }
        #[cfg(feature = "gpu-cuda")]
        if let Some((k, v)) = self.quantized_full.get(layer) {
            return self.kv_staging.stage(k, v, len).ce();
        }
        let (k, v) = &self.full[layer];
        Ok((k.narrow(0, 0, len).ce()?, v.narrow(0, 0, len).ce()?))
    }

    fn snapshot(&self) -> Result<GpuSnapshot, String> {
        let used = self.position;
        Ok(GpuSnapshot {
            position: self.position,
            full: self
                .full
                .iter()
                .map(|(k, v)| {
                    Ok((
                        k.narrow(0, 0, used).ce()?.copy().ce()?,
                        v.narrow(0, 0, used).ce()?.copy().ce()?,
                    ))
                })
                .collect::<Result<Vec<_>, String>>()?,
            #[cfg(feature = "gpu-cuda")]
            quantized_full: self
                .quantized_full
                .iter()
                .map(|(k, v)| Ok((k.snapshot(used).ce()?, v.snapshot(used).ce()?)))
                .collect::<Result<Vec<_>, String>>()?,
            #[cfg(feature = "gpu-cuda")]
            paged: self.paged.as_ref().map(|p| p.snapshot(used)).transpose()?,
            linear: self
                .linear
                .iter()
                .map(|(c, p, s)| Ok((c.copy().ce()?, *p, s.copy().ce()?)))
                .collect::<Result<Vec<_>, String>>()?,
            logits: self.logits.as_ref().map(|t| t.copy().expect("copy logits")),
            mtp_hidden: self.mtp_hidden.clone(),
        })
    }

    fn restore(&mut self, w: &GpuWeights, snap: &GpuSnapshot) -> Result<(), String> {
        if self.full.len() != snap.full.len() || snap.position > w.cfg.context_size {
            return Err("incompatible GPU KV snapshot".into());
        }
        #[cfg(feature = "gpu-cuda")]
        {
            match (&mut self.paged, &snap.paged) {
                (Some(paged), Some(saved)) => paged.restore(snap.position, saved)?,
                (None, None) => (),
                _ => return Err("incompatible GPU KV paging snapshot".into()),
            }
            if self.quantized_full.len() != snap.quantized_full.len() {
                return Err("incompatible quantized GPU KV snapshot".into());
            }
            for ((k, v), (sk, sv)) in self.quantized_full.iter_mut().zip(&snap.quantized_full) {
                k.restore(snap.position, sk).ce()?;
                v.restore(snap.position, sv).ce()?;
            }
        }
        self.position = snap.position;
        for ((k, v), (sk, sv)) in self.full.iter_mut().zip(&snap.full) {
            let zeros_k = Tensor::zeros(k.shape(), DType::F16, &w.device).ce()?;
            let zeros_v = Tensor::zeros(v.shape(), DType::F16, &w.device).ce()?;
            *k = zeros_k.slice_scatter(sk, 0, 0).ce()?;
            *v = zeros_v.slice_scatter(sv, 0, 0).ce()?;
        }
        for ((c, p, s), (sc, sp, ss)) in self.linear.iter_mut().zip(&snap.linear) {
            *c = Tensor::zeros(c.shape(), c.dtype(), &w.device)
                .ce()?
                .slice_scatter(sc, 0, 0)
                .ce()?;
            *p = *sp;
            *s = Tensor::zeros(s.shape(), s.dtype(), &w.device)
                .ce()?
                .slice_scatter(ss, 0, 0)
                .ce()?;
        }
        self.mtp_hidden = snap.mtp_hidden.clone();
        self.logits = snap
            .logits
            .as_ref()
            .map(|t| t.copy().expect("restore logits"));
        Ok(())
    }
}

#[cfg(feature = "gpu-cuda")]
static MCG_EXACT_HEAD_FAILED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
#[cfg(all(test, feature = "gpu-cuda"))]
static MCG_EXACT_HEAD_TEST_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(feature = "gpu-cuda")]
static MCG_HEAD_GEMM_FAILED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(all(test, feature = "gpu-cuda"))]
static MCG_HEAD_TEST_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(all(test, feature = "gpu-cuda"))]
pub(crate) fn mcg_head_test_calls() -> usize {
    MCG_HEAD_TEST_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// One initial DeltaNet state and compact recurrence updates for a short
/// verification block. Retaining full states per row scales poorly on 27B.
#[cfg_attr(feature = "gpu-cuda", derive(Clone))]
struct VerificationLayer {
    conv_sequence: Tensor,
    conv_start: usize,
    initial_state: Tensor,
    updates: Vec<DeltaNetUpdate>,
    #[cfg(test)]
    oracle_state: Option<Tensor>,
}

/// The exact operands of S' = decay * S + key ⊗ delta. `delta` already
/// incorporates the state-dependent memory read from the original pass.
#[cfg_attr(feature = "gpu-cuda", derive(Clone))]
struct DeltaNetUpdate {
    decay: Tensor,
    key_column: Tensor,
    delta_row: Tensor,
}

impl DeltaNetUpdate {
    fn add_to(&self, decayed: &Tensor) -> Result<Tensor, String> {
        decayed
            .add(&matmul_c(&self.key_column, &self.delta_row)?)
            .ce()
    }

    fn apply(&self, state: &Tensor) -> Result<Tensor, String> {
        self.add_to(&state.broadcast_mul(&self.decay).ce()?)
    }
}

/// The target has evaluated this block, but only `consumed` rows are committed.
struct MtpVerification {
    ids: Vec<u32>,
    consumed: usize,
    hidden: Tensor,
    logits: Tensor,
    linear: Vec<VerificationLayer>,
}

/// Runtime tensor inputs for the four-row verification target. They outlive
/// individual layers and are not derived from scalar positions in those ops.
#[cfg_attr(feature = "gpu-cuda", derive(Clone))]
struct IndexedVerification {
    attention: Option<IndexedAttention>,
    rings: HashMap<usize, RingIndices>,
}

#[cfg_attr(feature = "gpu-cuda", derive(Clone))]
struct IndexedAttention {
    kv_rows: Tensor,
    mask: Tensor,
    extent: usize,
}

#[cfg_attr(feature = "gpu-cuda", derive(Clone))]
struct RingIndices {
    read: Tensor,
    write: Tensor,
}

struct ChunkPositions<'a> {
    // Ordinary prefill uses the contiguous table slice at `start`. Captured
    // verification still reads device indices so replay can change positions.
    rows: Option<&'a Tensor>,
    start: usize,
    indexed: Option<&'a IndexedVerification>,
}

#[cfg(feature = "gpu-cuda")]
fn indexed_verify_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("EXLLAMA_MTP_VERIFY_INDEXED").as_deref() == Ok("1"))
}

#[cfg(feature = "gpu-cuda")]
fn verification_attention_extent(end: usize, context: usize) -> usize {
    // Keep buckets narrow to bound extra matmul work and memory admission.
    end.div_ceil(32).saturating_mul(32).min(context)
}

#[cfg(feature = "gpu-cuda")]
fn verification_mask(
    positions: &Tensor,
    cache_positions: &Tensor,
    keep: &mut Vec<Tensor>,
) -> Result<Tensor, String> {
    let (rows, extent) = (positions.dim(0).ce()?, cache_positions.dim(0).ce()?);
    let positions = positions.reshape((rows, 1)).ce()?;
    let cache_pos = cache_positions.reshape((1, extent)).ce()?;
    let valid = rf(keep, cache_pos.broadcast_le(&positions).ce()?);
    let zero = rf(
        keep,
        Tensor::zeros((rows, extent), DType::F32, positions.device()).ce()?,
    );
    let blocked = rf(
        keep,
        Tensor::full(f32::NEG_INFINITY, (rows, extent), positions.device()).ce()?,
    );
    valid
        .where_cond(&zero, &blocked)
        .ce()?
        .reshape((rows, 1, extent))
        .ce()
}

#[cfg(feature = "gpu-cuda")]
impl IndexedVerification {
    fn new(state: &GpuState, positions: &Tensor, extent: usize) -> Result<Self, String> {
        let rows = positions.dim(0).ce()?;
        let dev = positions.device();
        let attention = if let Some((kc, _)) = state.full.first() {
            let kv = kc.dim(1).ce()?;
            let cache_positions = Tensor::arange(0u32, extent as u32, dev).ce()?;
            let kv_rows = positions
                .reshape((rows, 1))
                .ce()?
                .broadcast_as((rows, kv))
                .ce()?
                .contiguous()
                .ce()?;
            let mask = verification_mask(positions, &cache_positions, &mut Vec::new())?;
            Some(IndexedAttention {
                kv_rows,
                mask,
                extent,
            })
        } else {
            None
        };
        let mut rings = HashMap::new();
        for (conv, slot, _) in &state.linear {
            if let std::collections::hash_map::Entry::Vacant(entry) = rings.entry(*slot) {
                let (hist, dim) = conv.dims2().ce()?;
                let ids = |start: usize| -> Result<Tensor, String> {
                    let ids: Vec<_> = (0..hist).map(|i| ((start + i) % hist) as u32).collect();
                    Tensor::from_vec(ids, hist, dev).ce()
                };
                let read = ids(*slot)?;
                let write = ids(slot + rows)?
                    .reshape((hist, 1))
                    .ce()?
                    .broadcast_as((hist, dim))
                    .ce()?
                    .contiguous()
                    .ce()?;
                entry.insert(RingIndices { read, write });
            }
        }
        Ok(Self { attention, rings })
    }
}

/// Synchronized wall-time buckets, only active for diagnostic runs.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
enum MtpPhase {
    DraftLayers,
    DraftLmHead,
    DraftPick,
    VerifyLayers,
    VerifyLmHead,
    Confidence,
    CommitDraft,
    Rollback,
    EagerLayers,
    EagerLmHead,
    VerifyGdn,
    VerifyAttention,
    VerifyMlp,
    VerifyGdnInput,
    VerifyGdnCore,
    VerifyGdnOutput,
    VerifyGdnPrep,
    VerifyGdnRecur,
}

impl MtpPhase {
    const ALL: [Self; 18] = [
        Self::DraftLayers,
        Self::DraftLmHead,
        Self::DraftPick,
        Self::VerifyLayers,
        Self::VerifyLmHead,
        Self::Confidence,
        Self::CommitDraft,
        Self::Rollback,
        Self::EagerLayers,
        Self::EagerLmHead,
        Self::VerifyGdn,
        Self::VerifyAttention,
        Self::VerifyMlp,
        Self::VerifyGdnInput,
        Self::VerifyGdnCore,
        Self::VerifyGdnOutput,
        Self::VerifyGdnPrep,
        Self::VerifyGdnRecur,
    ];
}

enum MtpProfileStart {
    Wall(Instant),
    #[cfg(feature = "gpu-cuda")]
    Event(candle_core::cuda_backend::cudarc::driver::CudaEvent),
}

struct MtpProfile {
    totals: [(usize, Duration); MtpPhase::ALL.len()],
    #[cfg(feature = "gpu-cuda")]
    events: Option<
        Vec<(
            MtpPhase,
            candle_core::cuda_backend::cudarc::driver::CudaEvent,
            candle_core::cuda_backend::cudarc::driver::CudaEvent,
        )>,
    >,
}

/// A device-resident runner: shared immutable weights + per-instance state.
pub(crate) struct GpuRunner {
    weights: Arc<GpuWeights>,
    kv_cache_mode: KvCacheMode,
    state: GpuState,
    /// Dtype of the eager per-token residual stream and projections.
    activation_dtype: DType,
    flash_prefill: bool,
    #[cfg(feature = "gpu-cuda")]
    fla_prefill: Option<&'static fla::Bundle>,
    mtp_layers: usize,
    draft_tokens: usize,
    batched_verify: bool,
    external_draft_limit: usize,
    #[cfg(feature = "gpu-cuda")]
    packed_verify: bool,
    #[cfg(feature = "gpu-cuda")]
    packed_gate: crate::cuda_memory::PackedMtpGate,
    #[cfg(feature = "gpu-cuda")]
    graph_device_calibrated: Option<bool>,
    verification: Option<MtpVerification>,
    /// A test can retain the direct recurrence result at one chosen boundary.
    #[cfg(test)]
    verification_oracle_prefix: Option<usize>,
    #[cfg(all(test, feature = "gpu-cuda"))]
    layer_trace: Option<Vec<(&'static str, Tensor)>>,
    #[cfg(all(test, feature = "gpu-cuda"))]
    layer_injection: Option<(usize, Tensor)>,
    #[cfg(all(test, feature = "gpu-cuda"))]
    trace_stage_layer: usize,
    #[cfg(all(test, feature = "gpu-cuda"))]
    decode_profile: Option<[(usize, Duration); 3]>,
    #[cfg(all(test, feature = "gpu-cuda"))]
    decode_event_profile: Option<GpuDecodeEvents>,
    #[cfg(all(test, feature = "gpu-cuda"))]
    lm_head_inputs: Option<Vec<Tensor>>,
    mtp_profile: Option<MtpProfile>,
    /// Per-instance image prompt (multimodal requests). Forces the eager
    /// per-token path: batched prefill and CUDA graphs assume plain text.
    visual_prompt: Option<Arc<crate::vision::Prompt>>,
    #[cfg(feature = "gpu-cuda")]
    graph_decode: bool,
    /// Captured CUDA graph for the single-token decode step.
    /// Dropped whenever the state tensors are re-created (reset/restore) or a
    /// capture fails, so the ungraphed path is always available as fallback.
    #[cfg(feature = "gpu-cuda")]
    graphs: Option<DecodeGraph>,
    #[cfg(feature = "gpu-cuda")]
    graph_capture_failed: bool,
    #[cfg(feature = "gpu-cuda")]
    verify_tail_graph: Option<VerifyTailGraph>,
    #[cfg(feature = "gpu-cuda")]
    verify_tail_failed: bool,
    #[cfg(feature = "gpu-cuda")]
    verify_target_graph: Option<VerifyTargetGraph>,
    #[cfg(feature = "gpu-cuda")]
    verify_target_failed: bool,
    #[cfg(feature = "gpu-cuda")]
    verify_target_warmed: bool,
    #[cfg(all(test, feature = "gpu-cuda"))]
    verify_target_reference: bool,
}

#[cfg(all(test, feature = "gpu-cuda"))]
struct GpuDecodeEvents {
    pending: Vec<(
        usize,
        candle_core::cuda_backend::cudarc::driver::CudaEvent,
        candle_core::cuda_backend::cudarc::driver::CudaEvent,
    )>,
    totals: [(usize, f64); 11],
}

#[cfg(all(test, feature = "gpu-cuda"))]
impl GpuRunner {
    pub(crate) fn begin_decode_event_profile_for_test(&mut self) {
        self.decode_event_profile = Some(GpuDecodeEvents {
            pending: Vec::new(),
            totals: [(0, 0.0); 11],
        });
    }

    fn decode_event_start_for_test(
        &self,
    ) -> Result<Option<candle_core::cuda_backend::cudarc::driver::CudaEvent>, String> {
        if self.decode_event_profile.is_none() {
            return Ok(None);
        }
        use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        let dev = self.weights.device.as_cuda_device().ce()?;
        Ok(Some(
            dev.cuda_stream()
                .record_event(Some(CU_EVENT_DEFAULT))
                .map_err(|e| e.to_string())?,
        ))
    }

    fn decode_event_end_for_test(
        &mut self,
        phase: usize,
        start: Option<candle_core::cuda_backend::cudarc::driver::CudaEvent>,
    ) -> Result<(), String> {
        if let Some(start) = start {
            use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
            let dev = self.weights.device.as_cuda_device().ce()?;
            let end = dev
                .cuda_stream()
                .record_event(Some(CU_EVENT_DEFAULT))
                .map_err(|e| e.to_string())?;
            self.decode_event_profile
                .as_mut()
                .expect("profile enabled")
                .pending
                .push((phase, start, end));
        }
        Ok(())
    }

    /// Drain after the token's existing full-logit read synchronizes the stream.
    pub(crate) fn drain_decode_events_for_test(&mut self) -> Result<(), String> {
        if let Some(profile) = &mut self.decode_event_profile {
            for (phase, start, end) in profile.pending.drain(..) {
                profile.totals[phase].0 += 1;
                profile.totals[phase].1 +=
                    f64::from(start.elapsed_ms(&end).map_err(|e| e.to_string())?);
            }
        }
        Ok(())
    }

    pub(crate) fn take_decode_event_profile_for_test(
        &mut self,
    ) -> Option<Vec<(&'static str, usize, f64)>> {
        let stats = self.decode_event_profile.take()?;
        assert!(
            stats.pending.is_empty(),
            "decode event profile was not drained"
        );
        Some(
            [
                "gdn",
                "attention",
                "mlp",
                "gdn_projections",
                "gdn_core",
                "gdn_output_projection",
                "attention_projections",
                "attention_core",
                "attention_output_projection",
                "mlp_gate_up",
                "mlp_down",
            ]
            .into_iter()
            .zip(stats.totals)
            .map(|(name, (count, ms))| (name, count, ms))
            .collect(),
        )
    }

    #[cfg(all(test, feature = "gpu-cuda"))]
    pub(crate) fn memory_snapshot_for_test(&self) -> Result<serde_json::Value, String> {
        Self::device_memory_snapshot_for_test(&self.weights.device)
    }

    #[cfg(all(test, feature = "gpu-cuda"))]
    pub(crate) fn device_for_test(&self) -> Device {
        self.weights.device.clone()
    }

    #[cfg(all(test, feature = "gpu-cuda"))]
    pub(crate) fn device_memory_snapshot_for_test(
        dev: &Device,
    ) -> Result<serde_json::Value, String> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        let Device::Cuda(device) = dev else {
            return Err("CUDA device required".into());
        };
        let stream = device.cuda_stream();
        let ctx = stream.context();
        ctx.bind_to_thread()
            .map_err(|e| format!("CUDA bind: {e:?}"))?;
        let (free, total) = ctx
            .mem_get_info()
            .map_err(|e| format!("CUDA memory info: {e:?}"))?;
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        let status = unsafe { sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()) };
        if status != sys::CUresult::CUDA_SUCCESS {
            return Err(format!("default pool: {status:?}"));
        }
        let read = |attr: sys::CUmemPool_attribute| -> Result<u64, String> {
            let mut value = 0u64;
            // SAFETY: the default pool belongs to this bound context/device;
            // all queried pool attributes have uint64_t values.
            let status = unsafe {
                sys::cuMemPoolGetAttribute(
                    pool,
                    attr,
                    &mut value as *mut u64 as *mut std::ffi::c_void,
                )
            };
            if status == sys::CUresult::CUDA_SUCCESS {
                Ok(value)
            } else {
                Err(format!("pool attribute {attr:?}: {status:?}"))
            }
        };
        Ok(serde_json::json!({"free_bytes":free,"total_bytes":total,
            "pool_reserved_bytes":read(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?,
            "pool_reserved_high_bytes":read(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH)?,
            "pool_used_bytes":read(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?,
            "pool_used_high_bytes":read(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH)?,
            "pool_release_threshold":read(sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD)?}))
    }

    pub(crate) fn begin_decode_profile_for_test(&mut self) {
        self.decode_profile = Some([(0, Duration::ZERO); 3]);
    }

    pub(crate) fn take_decode_profile_for_test(
        &mut self,
    ) -> Option<Vec<(&'static str, usize, f64)>> {
        let stats = self.decode_profile.take()?;
        Some(
            ["gdn", "attention", "mlp"]
                .into_iter()
                .zip(stats)
                .map(|(name, (count, time))| (name, count, time.as_secs_f64()))
                .collect(),
        )
    }

    fn decode_profile_start_for_test(&self) -> Result<Option<Instant>, String> {
        if self.decode_profile.is_none() {
            return Ok(None);
        }
        self.synchronize()?;
        Ok(Some(Instant::now()))
    }

    fn decode_profile_end_for_test(
        &mut self,
        phase: usize,
        start: Option<Instant>,
    ) -> Result<(), String> {
        if let Some(start) = start {
            self.synchronize()?;
            if let Some(stats) = &mut self.decode_profile {
                stats[phase].0 += 1;
                stats[phase].1 += start.elapsed();
            }
        }
        Ok(())
    }

    pub(crate) fn begin_layer_trace_for_test(&mut self, stage_layer: usize) {
        self.trace_stage_layer = stage_layer;
        self.layer_trace = Some(Vec::new());
    }

    pub(crate) fn inject_layer_output_for_test(
        &mut self,
        layer: usize,
        values: &[f32],
    ) -> Result<(), String> {
        if values.len() != self.weights.cfg.hidden_size || layer >= self.weights.cfg.num_layers {
            return Err("invalid layer injection geometry".into());
        }
        let tensor = Tensor::from_slice(values, values.len(), &self.weights.device).ce()?;
        self.layer_injection = Some((layer, tensor));
        Ok(())
    }

    pub(crate) fn projection_for_test(
        &self,
        name: &str,
        values: &[f32],
        dtype: DType,
    ) -> Result<Vec<f32>, String> {
        let x = Tensor::from_slice(values, values.len(), &self.weights.device)
            .ce()?
            .to_dtype(dtype)
            .ce()?;
        self.weights
            .linear(name, &x)?
            .to_dtype(DType::F32)
            .ce()?
            .to_vec1::<f32>()
            .ce()
    }

    pub(crate) fn take_layer_trace_for_test(
        &mut self,
    ) -> Result<Vec<(&'static str, Vec<f32>)>, String> {
        self.layer_trace
            .take()
            .ok_or_else(|| "layer trace was not started".to_string())?
            .into_iter()
            .map(|(label, tensor)| {
                Ok((
                    label,
                    tensor.to_dtype(DType::F32).ce()?.to_vec1::<f32>().ce()?,
                ))
            })
            .collect()
    }
}

#[cfg(all(test, feature = "gpu-cuda"))]
fn trace_first_row(
    trace: &mut Option<Vec<(&'static str, Tensor)>>,
    label: &'static str,
    x: &Tensor,
) -> Result<(), String> {
    if let Some(trace) = trace {
        let row = if x.rank() == 2 {
            x.get(0).ce()?
        } else {
            x.clone()
        };
        trace.push((label, row.copy().ce()?));
    }
    Ok(())
}

/// Stable softmax over one dimension (candle 0.11 has no `Tensor::softmax`).
pub(crate) fn softmax_last_dim(x: &Tensor, dim: usize) -> Result<Tensor, String> {
    let m = x.max_keepdim(dim).ce()?;
    let e = x.broadcast_sub(&m).ce()?.exp().ce()?;
    e.broadcast_div(&e.sum_keepdim(dim).ce()?).ce()
}

/// CUDA decode defaults to eager, with FP16 for standard packed kernels.
/// An explicit graph request on a packed model selects FP32 unless FP16 was
/// also explicitly requested (the FP16 path cannot be captured).
fn cuda_decode_policy(
    packed: bool,
    standard_packed: bool,
    fp16_override: Option<bool>,
    graph_override: Option<bool>,
) -> (DType, bool) {
    let fp16 = packed && fp16_override.unwrap_or(standard_packed && graph_override != Some(true));
    let graph = !fp16 && graph_override == Some(true);
    (if fp16 { DType::F16 } else { DType::F32 }, graph)
}

/// Dense batching stays opt-in. Packed CUDA batching defaults on, but the
/// shared batch flag can still disable both paths explicitly.
fn mtp_verification_policy(batched: Option<&str>, packed: Option<&str>) -> (bool, bool) {
    let enabled = |flag| matches!(flag, None | Some("1"));
    (batched == Some("1"), enabled(batched) && enabled(packed))
}

impl GpuRunner {
    #[cfg(test)]
    pub(crate) fn new(weights: Arc<GpuWeights>) -> Result<Self, String> {
        Self::new_with_kv(weights, KvCacheMode::Fp16)
    }

    pub(crate) fn new_with_kv(
        weights: Arc<GpuWeights>,
        kv_cache_mode: KvCacheMode,
    ) -> Result<Self, String> {
        Self::new_inner(
            weights,
            kv_cache_mode,
            #[cfg(feature = "gpu-cuda")]
            None,
        )
    }

    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn new_with_pages(
        weights: Arc<GpuWeights>,
        mode: KvCacheMode,
        pages: usize,
        draft_layers: usize,
    ) -> Result<Self, String> {
        let paged = kv_pages::PagedKv::new(&weights, mode, pages, draft_layers)?;
        Self::new_inner(weights, mode, Some(paged))
    }

    fn new_inner(
        weights: Arc<GpuWeights>,
        kv_cache_mode: KvCacheMode,
        #[cfg(feature = "gpu-cuda")] paged: Option<kv_pages::PagedKv>,
    ) -> Result<Self, String> {
        let quantized = kv_cache_mode != KvCacheMode::Fp16;
        if quantized {
            #[cfg(not(feature = "gpu-cuda"))]
            return Err("quantized --kv-cache-quant requires the gpu-cuda build feature".into());
            #[cfg(feature = "gpu-cuda")]
            {
                let cuda = weights
                    .device
                    .as_cuda_device()
                    .map_err(|_| "quantized --kv-cache-quant requires CUDA")?;
                let (major, _) = cuda
                    .cuda_stream()
                    .context()
                    .compute_capability()
                    .map_err(|e| e.to_string())?;
                if major < 8 {
                    return Err("quantized --kv-cache-quant requires SM 8.0 or newer".into());
                }
                if !weights.cfg.head_dim.is_multiple_of(32) {
                    return Err(
                        "quantized --kv-cache-quant requires head_dim divisible by 32".into(),
                    );
                }
            }
        }
        let state = GpuState::new(
            &weights,
            kv_cache_mode,
            #[cfg(feature = "gpu-cuda")]
            paged,
        )?;
        let packed = !weights.all_dense();
        let (activation_dtype, _graph_decode) = if weights.device.is_cuda() {
            let flag = |name: &str| std::env::var_os(name).map(|value| value == "1");
            cuda_decode_policy(
                packed,
                !packed || GpuWeights::standard_packed_kernels(),
                flag("EXLLAMA_PACKED_FP16_ACTIVATIONS"),
                flag("EXLLAMA_CUDA_GRAPH"),
            )
        } else {
            (DType::F32, false)
        };
        if activation_dtype == DType::F16 {
            eprintln!("[gpu] packed fp16 activations enabled (eager per-token forward)");
        }
        #[cfg(feature = "gpu-cuda")]
        if weights.device.is_cuda() && GpuWeights::upstream_fp32_gemv_enabled() {
            eprintln!("[gpu] experimental upstream FP32 4-bpw mul1 GEMV enabled for eligible single-row projections");
            if GpuWeights::upstream_pair_gemv_enabled() {
                eprintln!("[gpu] experimental paired gate/up GEMV enabled for eligible eager decode layers");
            }
        }
        let (batched_verify, _allow_packed_verify) = mtp_verification_policy(
            std::env::var("EXLLAMA_MTP_BATCHED_VERIFY").as_deref().ok(),
            std::env::var("EXLLAMA_MTP_PACKED_VERIFY").as_deref().ok(),
        );
        #[cfg(feature = "gpu-cuda")]
        let packed_verify = _allow_packed_verify
            && packed
            && weights.device.is_cuda()
            && GpuWeights::standard_packed_kernels()
            && weights.supports_packed_prefill();
        let flash_prefill = attention::flash_prefill_enabled(&weights.device);
        #[cfg(feature = "gpu-cuda")]
        let fla_prefill = fla::select(
            &weights.device,
            (
                weights.cfg.linear_num_key_heads,
                weights.cfg.linear_num_value_heads,
                weights.cfg.linear_key_head_dim,
                weights.cfg.linear_value_head_dim,
            ),
        );
        #[cfg(feature = "gpu-cuda")]
        let _graph_eligible = !quantized
            && weights.host_embedding.is_none()
            && !GpuWeights::upstream_fp32_gemv_enabled()
            // Decode graphs use FP32 activations, so the exact FP16-only
            // head cannot dispatch in capture/replay. Preserve the existing
            // graph choice rather than forcing eager merely for this flag.
            && !weights.mcg6_gemm_may_dispatch()
            && std::env::var_os("EXLLAMA_GEMM_5120X1024_GRID").is_none()
            && !state.is_paged()
            && (!weights.cfg.recurrent_fp16
                || (_graph_decode
                    && gdn_scan::graph_supported(
                        &weights.device,
                        weights.cfg.linear_num_key_heads,
                        weights.cfg.linear_num_value_heads,
                        weights.cfg.linear_key_head_dim,
                        weights.cfg.linear_value_head_dim,
                    )));
        #[cfg(feature = "gpu-cuda")]
        if _graph_decode && !_graph_eligible {
            eprintln!("[gpu] CUDA graph replay unavailable for this KV/recurrent layout, CPU embedding, or experimental GEMV/GEMM policy; using eager decode");
        }
        let runner = Self {
            weights,
            kv_cache_mode,
            state,
            activation_dtype,
            flash_prefill,
            #[cfg(feature = "gpu-cuda")]
            fla_prefill,
            mtp_layers: 0,
            draft_tokens: 0,
            batched_verify,
            external_draft_limit: 0,
            #[cfg(feature = "gpu-cuda")]
            packed_verify,
            #[cfg(feature = "gpu-cuda")]
            packed_gate: crate::cuda_memory::PackedMtpGate::default(),
            #[cfg(feature = "gpu-cuda")]
            graph_device_calibrated: None,
            verification: None,
            #[cfg(test)]
            verification_oracle_prefix: None,
            #[cfg(all(test, feature = "gpu-cuda"))]
            layer_trace: None,
            #[cfg(all(test, feature = "gpu-cuda"))]
            layer_injection: None,
            #[cfg(all(test, feature = "gpu-cuda"))]
            trace_stage_layer: 0,
            #[cfg(all(test, feature = "gpu-cuda"))]
            decode_profile: None,
            #[cfg(all(test, feature = "gpu-cuda"))]
            decode_event_profile: None,
            #[cfg(all(test, feature = "gpu-cuda"))]
            lm_head_inputs: None,
            mtp_profile: None,
            visual_prompt: None,
            #[cfg(feature = "gpu-cuda")]
            graph_decode: _graph_decode && _graph_eligible,
            #[cfg(feature = "gpu-cuda")]
            graphs: None,
            #[cfg(feature = "gpu-cuda")]
            graph_capture_failed: false,
            #[cfg(feature = "gpu-cuda")]
            verify_tail_graph: None,
            #[cfg(feature = "gpu-cuda")]
            verify_tail_failed: false,
            #[cfg(feature = "gpu-cuda")]
            verify_target_graph: None,
            #[cfg(feature = "gpu-cuda")]
            verify_target_failed: false,
            #[cfg(feature = "gpu-cuda")]
            verify_target_warmed: false,
            #[cfg(all(test, feature = "gpu-cuda"))]
            verify_target_reference: false,
        };
        if packed && runner.batched_prefill_enabled() {
            eprintln!("[gpu] packed batched prefill enabled");
        }
        Ok(runner)
    }

    pub(crate) fn spawn(&self) -> Result<Self, String> {
        let mut runner = Self::new_inner(
            Arc::clone(&self.weights),
            self.kv_cache_mode,
            #[cfg(feature = "gpu-cuda")]
            self.state
                .paged
                .as_ref()
                .map(kv_pages::PagedKv::spawn)
                .transpose()?,
        )?;
        runner.batched_verify = self.batched_verify;
        #[cfg(feature = "gpu-cuda")]
        {
            runner.packed_verify = self.packed_verify;
        }
        if self.mtp_layers != 0 {
            runner.enable_mtp(self.mtp_layers, self.draft_tokens)?;
        }
        Ok(runner)
    }

    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn disable_packed_mtp_for_concurrency(&mut self) {
        if self.packed_verify && self.mtp_layers != 0 {
            eprintln!(
                "[mtp-memory] packed verification requires --instances 1; using eager verification"
            );
        }
        self.packed_verify = false;
    }

    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn enable_kv_replay(&mut self) -> bool {
        if !self.state.is_paged() {
            return false;
        }
        // Replay reproduces the original operation shapes: prompt chunks,
        // then individual committed target steps (with eager draft commits).
        self.batched_verify = false;
        self.packed_verify = false;
        true
    }

    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn release_paged_kv(&mut self) -> bool {
        if !self.state.is_paged() {
            return false;
        }
        self.verification = None;
        self.state.position = 0;
        self.state.trim_kv();
        self.state.logits = None;
        self.state.mtp_hidden = None;
        self.state.kv_staging = kv_cache_quant::Staging::default();
        self.visual_prompt = None;
        // Recurrent/conv tensors are reset or restored before the slot's
        // next forward; no queued device work is reordered by this release.
        true
    }

    pub(crate) fn reset(&mut self) -> Result<(), String> {
        self.verification = None;
        #[cfg(feature = "gpu-cuda")]
        {
            // Drop captured addresses before replacing or zeroing state.
            self.graphs = None;
            self.packed_gate = crate::cuda_memory::PackedMtpGate::default();
            self.verify_target_graph = None;
            self.verify_target_warmed = false;
        }
        self.mtp_profile = None;
        #[cfg(feature = "gpu-cuda")]
        if self.kv_cache_mode != KvCacheMode::Fp16 || self.state.is_paged() {
            // Old rows are invisible once the logical position is
            // reset, and every new row is overwritten before attention reads it.
            self.state.position = 0;
            self.state.trim_kv();
            self.state.logits = None;
            self.state.mtp_hidden = None;
            self.state.kv_staging = kv_cache_quant::Staging::default();
            for (conv, pos, recurrent) in &mut self.state.linear {
                conv.zero_set().ce()?;
                *pos = 0;
                recurrent.zero_set().ce()?;
            }
            self.visual_prompt = None;
            return Ok(());
        }
        self.state = GpuState::new(
            &self.weights,
            self.kv_cache_mode,
            #[cfg(feature = "gpu-cuda")]
            None,
        )?;
        self.allocate_mtp_cache(self.mtp_layers)?;
        self.visual_prompt = None;
        Ok(())
    }

    pub(crate) fn mtp_norm_width(&self, name: &str) -> Result<usize, String> {
        self.weights.vec(name)?.dim(0).ce()
    }

    pub(crate) fn mtp_linear_shape(&self, name: &str) -> Option<(usize, usize)> {
        let shape = |w: &Tensor| w.dims2().ok().map(|(out, input)| (input, out));
        if let Some(w) = self.weights.mat(name) {
            return shape(w);
        }
        match self.weights.q(name)? {
            QuantWeight::Dense(w) => shape(w),
            QuantWeight::Packed { layout, .. } => Some((layout.k, layout.n)),
        }
    }

    pub(crate) fn enable_mtp(&mut self, layers: usize, tokens: usize) -> Result<(), String> {
        if layers == 0 {
            return Err("MTP requires mtp_num_hidden_layers in config.json".into());
        }
        self.allocate_mtp_cache(layers)?;
        self.mtp_layers = layers;
        self.draft_tokens = tokens;
        Ok(())
    }

    fn allocate_mtp_cache(&mut self, layers: usize) -> Result<(), String> {
        #[cfg(feature = "gpu-cuda")]
        if let Some(paged) = &self.state.paged {
            return if paged.draft_layers() == layers {
                Ok(())
            } else {
                Err("paged KV arena has the wrong number of MTP layers".into())
            };
        }
        let w = &self.weights;
        #[cfg(feature = "gpu-cuda")]
        if let KvCacheMode::Quantized { k, v } = self.kv_cache_mode {
            for _ in 0..layers {
                self.state
                    .quantized_full
                    .push(GpuState::new_packed_kv(w, k, v)?);
            }
            return Ok(());
        }
        let cfg = &w.cfg;
        let shape = (cfg.context_size, cfg.num_key_value_heads * cfg.head_dim);
        for _ in 0..layers {
            self.state.full.push((
                Tensor::zeros(shape, DType::F16, &w.device).ce()?,
                Tensor::zeros(shape, DType::F16, &w.device).ce()?,
            ));
        }
        Ok(())
    }

    fn mtp_input(&self, previous: Option<&Tensor>, embedding: &Tensor) -> Result<Tensor, String> {
        let w = &self.weights;
        let emb = w.rms_norm_with(embedding, &w.norm1("mtp.pre_fc_norm_embedding.weight")?)?;
        let prev = match previous {
            Some(prev) => w.rms_norm_with(prev, &w.norm1("mtp.pre_fc_norm_hidden.weight")?)?,
            None => emb.zeros_like().ce()?,
        };
        let prev = prev.to_dtype(emb.dtype()).ce()?;
        w.linear("mtp.fc", &Tensor::cat(&[emb, prev], 0).ce()?)
    }

    fn mtp_layer(
        &mut self,
        i: usize,
        x: &Tensor,
        rope: (usize, Option<&(Tensor, Tensor)>),
    ) -> Result<Tensor, String> {
        let idx = self.state.full_layer_count() - self.mtp_layers + i;
        let layer = format!("mtp.layers.{i}");
        let attn = self.forward_full_attn(&layer, x, idx, rope)?;
        let x = x.add(&attn).ce()?;
        let w = &self.weights;
        let norm = w.rms_norm_with(
            &x,
            &w.norm1(&format!("{layer}.post_attention_layernorm.weight"))?,
        )?;
        let gate = w.linear(&format!("{layer}.mlp.gate_proj"), &norm)?;
        let up = w.linear(&format!("{layer}.mlp.up_proj"), &norm)?;
        let act = gate.silu().ce()?.mul(&up).ce()?;
        let mlp = w.linear(&format!("{layer}.mlp.down_proj"), &act)?;
        x.add(&mlp).ce()
    }

    fn mtp_step(
        &mut self,
        previous: Option<&Tensor>,
        embedding: &Tensor,
        rope: (usize, Option<&(Tensor, Tensor)>),
    ) -> Result<Tensor, String> {
        let mut x = self.mtp_input(previous, embedding)?;
        for i in 0..self.mtp_layers {
            x = self.mtp_layer(i, &x, rope)?;
        }
        self.weights
            .rms_norm_with(&x, &self.weights.norm1("mtp.norm.weight")?)
    }

    /// Committing a target token only needs the draft KV rows. Earlier draft
    /// layers still produce the input of the last layer, but at the last layer
    /// its queries, attention output, MLP and final norm have no consumer.
    fn commit_mtp_kv(
        &mut self,
        previous: Option<&Tensor>,
        embedding: &Tensor,
        rope: (usize, Option<&(Tensor, Tensor)>),
    ) -> Result<(), String> {
        let last = self.mtp_layers - 1;
        let mut x = self.mtp_input(previous, embedding)?;
        for i in 0..last {
            x = self.mtp_layer(i, &x, rope)?;
        }
        let layer = format!("mtp.layers.{last}");
        let w = &self.weights;
        let xn = w.rms_norm_with(&x, &w.norm1(&format!("{layer}.input_layernorm.weight"))?)?;
        let kp = w.linear(&format!("{layer}.self_attn.k_proj"), &xn)?;
        let vp = w.linear(&format!("{layer}.self_attn.v_proj"), &xn)?;
        let k = self.full_attention_key(&layer, &kp, rope)?;
        self.write_full_attention_kv(self.state.full_layer_count() - 1, &k, &vp)
    }

    pub(crate) fn begin_mtp_profile(&mut self) {
        self.mtp_profile = (self.mtp_layers != 0
            && std::env::var("EXLLAMA_MTP_PROFILE").as_deref() == Ok("1"))
        .then_some(MtpProfile {
            totals: [(0, Duration::ZERO); MtpPhase::ALL.len()],
            #[cfg(feature = "gpu-cuda")]
            events: (self.weights.device.is_cuda()
                && std::env::var("EXLLAMA_MTP_PROFILE_EVENTS").as_deref() == Ok("1"))
            .then(Vec::new),
        });
    }

    pub(crate) fn report_mtp_profile(&mut self) {
        #[allow(unused_mut)] // CUDA event mode drains pending spans into totals.
        if let Some(mut profile) = self.mtp_profile.take() {
            #[cfg(feature = "gpu-cuda")]
            if let Some(events) = profile.events.take() {
                for (phase, start, end) in events {
                    match start.elapsed_ms(&end) {
                        Ok(ms) => {
                            let (calls, elapsed) = &mut profile.totals[phase as usize];
                            *calls += 1;
                            *elapsed += Duration::from_secs_f64(f64::from(ms) / 1000.0);
                        }
                        Err(error) => eprintln!("[mtp-profile] CUDA event error: {error}"),
                    }
                }
                eprintln!("[mtp-profile] timing=cuda_events (stream spans, not exclusive kernels)");
            }
            for (phase, (calls, elapsed)) in MtpPhase::ALL.into_iter().zip(profile.totals) {
                if calls != 0 {
                    eprintln!(
                        "[mtp-profile] {phase:?} calls={calls} ms={:.3}",
                        elapsed.as_secs_f64() * 1000.0
                    );
                }
            }
        }
    }

    fn mtp_profile_start(&self) -> Result<Option<MtpProfileStart>, String> {
        let Some(_profile) = &self.mtp_profile else {
            return Ok(None);
        };
        #[cfg(feature = "gpu-cuda")]
        if _profile.events.is_some() {
            use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
            let device = self.weights.device.as_cuda_device().ce()?;
            return Ok(Some(MtpProfileStart::Event(
                device
                    .cuda_stream()
                    .record_event(Some(CU_EVENT_DEFAULT))
                    .map_err(|e| e.to_string())?,
            )));
        }
        self.synchronize()?;
        Ok(Some(MtpProfileStart::Wall(Instant::now())))
    }

    fn mtp_profile_end(
        &mut self,
        phase: MtpPhase,
        start: Option<MtpProfileStart>,
    ) -> Result<(), String> {
        match start {
            Some(MtpProfileStart::Wall(start)) => {
                self.synchronize()?;
                if let Some(profile) = &mut self.mtp_profile {
                    let (calls, elapsed) = &mut profile.totals[phase as usize];
                    *calls += 1;
                    *elapsed += start.elapsed();
                }
            }
            #[cfg(feature = "gpu-cuda")]
            Some(MtpProfileStart::Event(start)) => {
                use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
                let device = self.weights.device.as_cuda_device().ce()?;
                let end = device
                    .cuda_stream()
                    .record_event(Some(CU_EVENT_DEFAULT))
                    .map_err(|e| e.to_string())?;
                self.mtp_profile
                    .as_mut()
                    .expect("profile enabled")
                    .events
                    .as_mut()
                    .expect("events enabled")
                    .push((phase, start, end));
            }
            None => {}
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn draft_mtp(
        &mut self,
        token: u32,
        remaining: usize,
        deadline: Instant,
    ) -> Result<std::collections::VecDeque<u32>, String> {
        self.draft_mtp_with_confidence(token, remaining, deadline, None)
    }

    pub(crate) fn draft_mtp_with_confidence(
        &mut self,
        mut token: u32,
        remaining: usize,
        deadline: std::time::Instant,
        mut keep_drafting: Option<&mut dyn FnMut(f32) -> bool>,
    ) -> Result<std::collections::VecDeque<u32>, String> {
        self.discard_unverified_suffix()?;
        let start = self.state.position;
        let mut count = self
            .draft_tokens
            .min(remaining)
            .min(self.weights.cfg.context_size.saturating_sub(start));
        let batched = self.batched_verification_enabled();
        if batched {
            count = count.min(self.verification_limit());
            if self.state.is_paged() {
                count = count.min(self.weights.cfg.context_size.saturating_sub(start + 1));
            }
        }
        #[cfg(feature = "gpu-cuda")]
        if count != 0
            && self.packed_verification_enabled()
            && self.admit_packed_mtp(count + 1) == crate::cuda_memory::PackedMtpAdmission::Eager
        {
            // Don't spend compute on proposals we can't verify in a batch.
            // Eager decode will still maintain the committed draft KV cache.
            return Ok(std::collections::VecDeque::new());
        }
        #[cfg(feature = "gpu-cuda")]
        if let Some(paged) = &mut self.state.paged {
            // Draft K/V must retain its physical slots through verification.
            // Include the additional target row before any speculative writes.
            paged.truncate(start);
            if count != 0 {
                match paged.reserve(start + count + usize::from(batched)) {
                    Ok(()) => (),
                    Err(crate::kv_pages::PageError::Exhausted { .. }) => {
                        return Ok(std::collections::VecDeque::new())
                    }
                    Err(e) => return Err(kv_pages::page_error(e)),
                }
            }
        }
        let result: Result<std::collections::VecDeque<u32>, String> = (|| {
            let mut proposals = std::collections::VecDeque::new();
            let mut previous = self.state.mtp_hidden.clone();
            for pos in start..start + count {
                if std::time::Instant::now() >= deadline {
                    break;
                }
                self.state.position = pos;
                let time = self.mtp_profile_start()?;
                let embedding = self.weights.embedding(token, self.activation_dtype)?;
                let rope = self
                    .visual_prompt
                    .as_ref()
                    .map_or(pos, |p| p.text_position(pos));
                let hidden = self.mtp_step(previous.as_ref(), &embedding, (rope, None))?;
                self.mtp_profile_end(MtpPhase::DraftLayers, time)?;
                let time = self.mtp_profile_start()?;
                let logits = self.weights.linear("lm_head.weight", &hidden)?;
                self.mtp_profile_end(MtpPhase::DraftLmHead, time)?;
                let time = self.mtp_profile_start()?;
                token = logits.argmax(0).ce()?.to_scalar::<u32>().ce()?;
                self.mtp_profile_end(MtpPhase::DraftPick, time)?;
                previous = Some(hidden);
                proposals.push_back(token);
                if let Some(keep) = &mut keep_drafting {
                    let score = logits
                        .narrow(0, token as usize, 1)
                        .ce()?
                        .to_dtype(DType::F32)
                        .ce()?
                        .squeeze(0)
                        .ce()?
                        .to_scalar::<f32>()
                        .ce()?;
                    if !keep(score) {
                        break;
                    }
                }
            }
            Ok(proposals)
        })();
        // Tentative KV rows are overwritten by the target; the committed cursor
        // must not move, even if a device operation failed.
        self.state.position = start;
        #[cfg(feature = "gpu-cuda")]
        if let Some(paged) = &mut self.state.paged {
            let written = result.as_ref().map_or(0, |p| p.len());
            paged.truncate(start + written + usize::from(batched && written != 0));
        }
        result
    }

    pub(crate) fn configure_external_draft(&mut self, limit: usize) {
        self.external_draft_limit = limit;
    }

    pub(crate) fn draft_argmax(&self) -> Result<u32, String> {
        self.state
            .logits
            .as_ref()
            .ok_or("missing draft logits")?
            .argmax(0)
            .ce()?
            .to_scalar::<u32>()
            .ce()
    }

    pub(crate) fn adaptive_mtp_limit(&self) -> Option<usize> {
        (self.batched_verification_enabled()
            && std::env::var("EXLLAMA_MTP_ADAPTIVE").as_deref() != Ok("0"))
        .then_some(
            self.draft_tokens
                .max(self.external_draft_limit)
                .min(self.verification_limit()),
        )
    }

    fn packed_verification_enabled(&self) -> bool {
        #[cfg(feature = "gpu-cuda")]
        {
            self.packed_verify
                && (self.mtp_layers != 0 || self.external_draft_limit != 0)
                && self.visual_prompt.is_none()
        }
        #[cfg(not(feature = "gpu-cuda"))]
        false
    }

    fn verification_limit(&self) -> usize {
        // Bound temporary logits and state. CUDA packed verification has only
        // been validated at up to four target rows (three proposals).
        if self.packed_verification_enabled() {
            3
        } else {
            7
        }
    }

    fn batched_verification_enabled(&self) -> bool {
        self.packed_verification_enabled()
            || (self.batched_verify
                && (self.mtp_layers != 0 || self.external_draft_limit != 0)
                && self.visual_prompt.is_none()
                && self.activation_dtype == DType::F32
                && self.weights.all_dense())
    }

    #[cfg(feature = "gpu-cuda")]
    fn admit_packed_mtp(&mut self, rows: usize) -> crate::cuda_memory::PackedMtpAdmission {
        use crate::cuda_memory::{packed_mtp_bytes, target_graph_extra, PackedMtpAdmission, MIB};
        let Device::Cuda(device) = &self.weights.device else {
            return PackedMtpAdmission::Eager;
        };
        let cfg = &self.weights.cfg;
        let recurrent_bytes = (cfg.linear_num_value_heads as u64)
            .saturating_mul(cfg.linear_key_head_dim as u64)
            .saturating_mul(cfg.linear_value_head_dim as u64)
            .saturating_mul(4);
        let linear_layers = self.state.linear.len();
        let kv_width = cfg.num_key_value_heads.saturating_mul(cfg.head_dim);
        let end = self.state.position.saturating_add(rows);
        let ordinary_extent = if !self.state.is_paged()
            && self.kv_cache_mode == KvCacheMode::Fp16
            && rows == 4
            && indexed_verify_enabled()
        {
            verification_attention_extent(end, cfg.context_size)
        } else {
            end
        };
        let staging_growth = if let Some(paged) = &self.state.paged {
            paged.stage_growth_bytes(&self.state.kv_staging, ordinary_extent)
        } else {
            self.state.quantized_full.first().map_or(0, |(k, _)| {
                self.state.kv_staging.growth_bytes(k, ordinary_extent)
            })
        };
        let needed = |extent| {
            packed_mtp_bytes(
                recurrent_bytes,
                linear_layers,
                kv_width,
                cfg.num_attention_heads,
                extent,
                rows,
                cfg.vocab_size,
            )
            .saturating_add(staging_growth)
            // Tail capture is independent of KV storage. Reserve its
            // workspace even when the target layers cannot be graphed.
            .saturating_add(if crate::fused::mtp_verify_graph_enabled() {
                16 * MIB
            } else {
                0
            })
        };
        let ordinary = needed(ordinary_extent);
        let tile = Self::verification_tile();
        let stream = device.cuda_stream();
        let ctx = stream.context();
        let graph = self.verify_target_extent(rows, tile).map(|extent| {
            let recurrent_total = recurrent_bytes.saturating_mul(linear_layers as u64);
            // Keep the original estimate outside the measured Windows 9B-class envelope.
            let calibrated = cfg.context_size <= 512
                && cfg.hidden_size <= 4096
                && cfg.num_attention_heads <= 16
                && kv_width <= 1024
                && self.state.full.len().saturating_sub(self.mtp_layers) <= 8
                && recurrent_total <= 48 * MIB
                && *self.graph_device_calibrated.get_or_insert_with(|| {
                    cfg!(target_os = "windows")
                        && ctx.name().is_ok_and(|name| name.contains("RTX 5060 Ti"))
                });
            let resident = self
                .verify_target_graph
                .as_ref()
                .is_some_and(|g| g.tile == tile);
            needed(extent).saturating_add(target_graph_extra(recurrent_total, calibrated, resident))
        });
        self.packed_gate
            .admit(self.state.position, ordinary, graph, ctx)
    }

    /// Run the target on the committed token plus tentative proposals. The
    /// caller still samples each row using the normal request sampler.
    #[cfg(test)]
    pub(crate) fn begin_mtp_verification(
        &mut self,
        token: u32,
        proposals: &std::collections::VecDeque<u32>,
    ) -> Result<bool, String> {
        self.begin_speculative_verification(token, proposals, false)
    }

    pub(crate) fn begin_speculative_verification(
        &mut self,
        token: u32,
        proposals: &std::collections::VecDeque<u32>,
        external_proposals: bool,
    ) -> Result<bool, String> {
        if external_proposals {
            self.discard_unverified_suffix()?;
        }
        if proposals.is_empty() || !self.batched_verification_enabled() {
            return Ok(false);
        }
        #[cfg(feature = "gpu-cuda")]
        let graph_admitted = if self.packed_verification_enabled() {
            use crate::cuda_memory::PackedMtpAdmission as A;
            if proposals.len() > self.verification_limit() {
                return Ok(false);
            }
            // Recheck after drafting, before any target writes. A graph-only
            // shortfall still admits the ordinary verification block.
            match self.admit_packed_mtp(proposals.len() + 1) {
                A::Eager => return Ok(false),
                A::Verification => false,
                A::Graph => true,
            }
        } else {
            false
        };
        #[cfg(not(feature = "gpu-cuda"))]
        let graph_admitted = false;
        if external_proposals && self.mtp_layers != 0 {
            // Unlike MTP drafting, lookup has not written the seed's draft KV row.
            let pos = self.state.position;
            self.state.reserve_kv(pos + proposals.len() + 1)?;
            let previous = self.state.mtp_hidden.clone();
            let embedding = self.weights.embedding(token, self.activation_dtype)?;
            self.commit_mtp_kv(previous.as_ref(), &embedding, (pos, None))?;
        }
        let ids = std::iter::once(token)
            .chain(proposals.iter().copied())
            .collect();
        self.score_mtp_block(ids, Self::verification_tile(), graph_admitted)?;
        Ok(true)
    }

    fn verification_tile() -> Option<usize> {
        #[cfg(feature = "gpu-cuda")]
        {
            static TILE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
            *TILE.get_or_init(|| {
                std::env::var("EXLLAMA_MTP_PACKED_TILE")
                    .ok()
                    .and_then(|value| {
                        if value == "auto" {
                            Some(0)
                        } else if value == "gemm-auto" {
                            Some(7)
                        } else if value == "gemv" {
                            Some(6)
                        } else {
                            value.parse::<usize>().ok().filter(|v| (1..=5).contains(v))
                        }
                    })
                    .or(Some(0))
            })
        }
        #[cfg(not(feature = "gpu-cuda"))]
        None
    }

    /// Compute the target block after eligibility and draft-cache setup.
    /// Tests also exercise this with forced packed proposals without changing
    /// production dispatch.
    fn score_mtp_block(
        &mut self,
        ids: Vec<u32>,
        tile: Option<usize>,
        _graph_admitted: bool,
    ) -> Result<(), String> {
        debug_assert!(self.verification.is_none() && ids.len() >= 2);
        self.invalidate_compact_decode_graph();
        let pos = self.state.position;
        if ids.len() > self.weights.cfg.context_size.saturating_sub(pos) {
            return Err("MTP verification block exceeds remaining context".into());
        }
        let time = self.mtp_profile_start()?;
        let mut linear = Vec::new();
        #[cfg(feature = "gpu-cuda")]
        let target_extent = _graph_admitted
            .then(|| self.verify_target_extent(ids.len(), tile))
            .flatten();
        #[cfg(feature = "gpu-cuda")]
        let graph_x = target_extent
            .map(|extent| self.forward_target_graphed(&ids, &mut linear, tile, extent))
            .transpose()?;
        #[cfg(not(feature = "gpu-cuda"))]
        let graph_x = None;
        let x = match graph_x {
            Some(x) => x,
            None => self.forward_chunk_hidden(&ids, Some(&mut linear), tile)?,
        };
        #[cfg(feature = "gpu-cuda")]
        let graph_output = if tile.is_some()
            && self.mtp_profile.is_none()
            && crate::fused::mtp_verify_graph_enabled()
            && self.weights.host_embedding.is_none()
            && !self.weights.mcg6_gemm_may_dispatch()
            && std::env::var_os("EXLLAMA_GEMM_5120X1024_GRID").is_none()
        {
            self.score_verify_tail_graphed(&x, tile)
        } else {
            None
        };
        #[cfg(not(feature = "gpu-cuda"))]
        let graph_output: Option<(Tensor, Tensor)> = None;
        let (hidden, logits) = if let Some(output) = graph_output {
            output
        } else {
            let hidden = self
                .weights
                .rms_norm_with(&x, &self.weights.norm1("norm.weight")?)?;
            self.mtp_profile_end(MtpPhase::VerifyLayers, time)?;
            let time = self.mtp_profile_start()?;
            let logits = self
                .weights
                .linear_batch_with_tile("lm_head.weight", &hidden, tile)?;
            self.mtp_profile_end(MtpPhase::VerifyLmHead, time)?;
            (hidden, logits)
        };
        if logits.dims2().ce()? != (ids.len(), self.weights.cfg.vocab_size) {
            return Err("unexpected batched MTP target logits shape".into());
        }
        // draft_mtp already computed the first draft cache row using the
        // previous committed target hidden. Only the remaining rows are tentative.
        self.state.position = pos + 1;
        self.state.logits = Some(logits.get(0).ce()?);
        if self.mtp_layers != 0 {
            self.state.mtp_hidden = Some(hidden.get(0).ce()?);
        }
        self.verification = Some(MtpVerification {
            ids,
            consumed: 1,
            hidden,
            logits,
            linear,
        });
        Ok(())
    }

    pub(crate) fn proposal_confidence(&mut self) -> Result<Vec<f32>, String> {
        let time = self.mtp_profile_start()?;
        let Some(pending) = &self.verification else {
            return Ok(Vec::new());
        };
        // Row i scores the token after ids[i], not ids[i] itself.
        let proposals = &pending.ids[1..];
        let rows = pending
            .logits
            .narrow(0, 0, proposals.len())
            .ce()?
            .to_dtype(DType::F32)
            .ce()?;
        let indices =
            Tensor::from_slice(proposals, (proposals.len(), 1), &self.weights.device).ce()?;
        let shifted = rows.broadcast_sub(&rows.max_keepdim(1).ce()?).ce()?;
        let weights = shifted.exp().ce()?;
        let probability = weights
            .gather(&indices, 1)
            .ce()?
            .div(&weights.sum_keepdim(1).ce()?)
            .ce()?
            .flatten_all()
            .ce()?
            .to_vec1::<f32>()
            .ce()?;
        self.mtp_profile_end(MtpPhase::Confidence, time)?;
        Ok(probability)
    }

    fn consume_verified_row(&mut self, token: u32) -> Result<bool, String> {
        let Some(mut pending) = self.verification.take() else {
            return Ok(false);
        };
        let row = pending.consumed;
        if pending.ids[row] != token {
            self.verification = Some(pending);
            self.discard_unverified_suffix()?;
            return Ok(false);
        }
        // Repair the draft KV row: tentative drafts used draft hidden states,
        // whereas committed tokens use the preceding target hidden state.
        if self.mtp_layers != 0 {
            let time = self.mtp_profile_start()?;
            let prev = self.state.mtp_hidden.clone();
            let embedding = self.weights.embedding(token, self.activation_dtype)?;
            self.commit_mtp_kv(prev.as_ref(), &embedding, (self.state.position, None))?;
            self.mtp_profile_end(MtpPhase::CommitDraft, time)?;
            self.state.mtp_hidden = Some(pending.hidden.get(row).ce()?);
        }
        self.state.position += 1;
        self.state.logits = Some(pending.logits.get(row).ce()?);
        pending.consumed += 1;
        if pending.consumed < pending.ids.len() {
            self.verification = Some(pending);
        } else {
            self.state.trim_kv();
        }
        Ok(true)
    }

    /// KV suffix rows need no clearing: subsequent target and draft forwards
    /// overwrite them before reading them. DeltaNet must restore the exact
    /// recurrence and convolution window at the committed prefix boundary.
    pub(crate) fn discard_unverified_suffix(&mut self) -> Result<(), String> {
        let Some(pending) = self.verification.take() else {
            return Ok(());
        };
        let time = self.mtp_profile_start()?;
        for ((conv, pos, state), layer) in self.state.linear.iter_mut().zip(pending.linear) {
            let hist = conv.dim(0).ce()?;
            let consumed = pending.consumed;
            let next_pos = (layer.conv_start + consumed) % hist;
            let compact = state.dtype() == DType::F16;
            if compact {
                let window = layer.conv_sequence.narrow(0, consumed, hist).ce()?;
                *conv = rotate_conv_window(&window, next_pos)?;
            } else {
                for i in 0..hist {
                    let row = layer.conv_sequence.narrow(0, consumed + i, 1).ce()?;
                    crate::fused::write_conv_row(conv, &row, (next_pos + i) % hist)?;
                }
            }
            *pos = next_pos;
            // Replay only the rank-one writes of committed rows. In compact
            // mode, round once at the end of the accepted block, just as in
            // the original verification pass. A zero prefix needs no math.
            *state = if consumed == 0 {
                layer.initial_state
            } else if compact {
                let mut replay = layer.initial_state.clone();
                #[cfg(feature = "gpu-cuda")]
                let stack =
                    |rows: Vec<Tensor>| -> Result<_, String> { Tensor::stack(&rows, 0).ce() };
                #[cfg(feature = "gpu-cuda")]
                let decays = stack(
                    layer.updates[..consumed]
                        .iter()
                        .map(|u| u.decay.flatten_all().unwrap())
                        .collect(),
                )?;
                #[cfg(feature = "gpu-cuda")]
                let keys = stack(
                    layer.updates[..consumed]
                        .iter()
                        .map(|u| u.key_column.squeeze(2).ce().unwrap())
                        .collect(),
                )?;
                #[cfg(feature = "gpu-cuda")]
                let deltas = stack(
                    layer.updates[..consumed]
                        .iter()
                        .map(|u| u.delta_row.flatten_all().unwrap())
                        .collect(),
                )?;
                #[cfg(feature = "gpu-cuda")]
                if keys.dims().last() == Some(&128) {
                    gdn_scan::replay(&replay, &decays, &keys, &deltas, consumed).ce()?;
                } else {
                    let mut committed = replay.to_dtype(DType::F32).unwrap();
                    for update in &layer.updates[..consumed] {
                        committed = update.apply(&committed).unwrap();
                    }
                    replay = committed.to_dtype(DType::F16).unwrap();
                }
                #[cfg(not(feature = "gpu-cuda"))]
                {
                    let mut committed = replay.to_dtype(DType::F32).unwrap();
                    for update in &layer.updates[..consumed] {
                        committed = update.apply(&committed).unwrap();
                    }
                    replay = committed.to_dtype(DType::F16).unwrap();
                }
                replay
            } else {
                let mut committed = layer.initial_state.to_dtype(DType::F32).ce()?;
                for update in &layer.updates[..consumed] {
                    committed = update.apply(&committed)?;
                }
                committed.to_dtype(state.dtype()).ce()?
            };
        }
        self.state.trim_kv();
        self.mtp_profile_end(MtpPhase::Rollback, time)
    }

    pub(crate) fn set_visual_prompt(&mut self, prompt: Option<Arc<crate::vision::Prompt>>) {
        self.visual_prompt = prompt;
    }

    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn offload_to_ram(
        &self,
        budget: &Arc<crate::kv_ram::Budget>,
    ) -> Result<Option<RamSnapshot>, String> {
        if self.verification.is_some() {
            return Err("cannot offload an uncommitted MTP verification block".into());
        }
        let s = &self.state;
        let mut views = s.ram_views(s.position)?;
        views.extend(s.logits.iter().chain(&s.mtp_hidden).cloned());
        let Some(image) = kv_ram::Image::capture(&self.weights.device, &views, budget).ce()? else {
            return Ok(None);
        };
        let layout = |x: &Tensor| (x.shape().clone(), x.dtype());
        Ok(Some(RamSnapshot {
            position: s.position,
            conv_positions: s.linear.iter().map(|(_, pos, _)| *pos).collect(),
            logits: s.logits.as_ref().map(layout),
            mtp_hidden: s.mtp_hidden.as_ref().map(layout),
            image,
        }))
    }

    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn restore_from_ram(&mut self, snapshot: &RamSnapshot) -> Result<(), String> {
        let s = &mut self.state;
        if snapshot.conv_positions.len() != s.linear.len()
            || snapshot.position > self.weights.cfg.context_size
        {
            return Err("incompatible recurrent state in pinned KV image".into());
        }
        s.reserve_kv(snapshot.position)?;
        let mut views = s.ram_views(snapshot.position)?;
        let device = &self.weights.device;
        let allocate = |spec: &Option<(candle_core::Shape, DType)>| {
            spec.as_ref()
                .map(|(shape, dtype)| Tensor::zeros(shape, *dtype, device).ce())
                .transpose()
        };
        let logits = allocate(&snapshot.logits)?;
        let mtp_hidden = allocate(&snapshot.mtp_hidden)?;
        views.extend(logits.iter().chain(&mtp_hidden).cloned());
        snapshot.image.restore(device, &views).ce()?;
        for ((_, pos, _), saved) in s.linear.iter_mut().zip(&snapshot.conv_positions) {
            *pos = *saved;
        }
        s.position = snapshot.position;
        s.trim_kv();
        s.logits = logits;
        s.mtp_hidden = mtp_hidden;
        self.verification = None;
        Ok(())
    }

    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn export_disk_kv(&self, position: usize) -> Result<crate::kv_disk::State, String> {
        use crate::kv_disk::{Role, State};
        if self.position() != position
            || self.verification.is_some()
            || self.visual_prompt.is_some()
        {
            return Err("KV SSD only stores fully committed text prefixes".into());
        }
        let mut views = self.state.disk_views(position)?;
        views.push((
            Role::Logits,
            self.state
                .logits
                .clone()
                .ok_or("KV SSD prefix has no logits")?,
        ));
        if self.mtp_layers != 0 {
            views.push((
                Role::MtpHidden,
                self.state
                    .mtp_hidden
                    .clone()
                    .ok_or("KV SSD prefix has no MTP state")?,
            ));
        }
        Ok(State {
            conv_cursors: self
                .state
                .linear
                .iter()
                .map(|(_, pos, _)| *pos as u32)
                .collect(),
            tensors: views
                .into_iter()
                .map(kv_ssd::export)
                .collect::<Result<_, _>>()?,
        })
    }

    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn import_disk_kv(
        &mut self,
        position: usize,
        image: &crate::kv_disk::State,
    ) -> Result<(), String> {
        use crate::kv_disk::Role;
        let state = &mut self.state;
        let cfg = &self.weights.cfg;
        if position == 0
            || position > cfg.context_size
            || image.conv_cursors.len() != state.linear.len()
        {
            return Err("incompatible KV SSD position or recurrent layout".into());
        }
        for ((conv, _, _), &cursor) in state.linear.iter().zip(&image.conv_cursors) {
            if cursor as usize >= conv.dim(0).ce()?.max(1) {
                return Err("invalid KV SSD convolution cursor".into());
            }
        }
        state.reserve_kv(position)?;
        let mut views = state.disk_views(position)?;
        if image.tensors.len() != views.len() + 1 + usize::from(self.mtp_layers != 0) {
            return Err("incompatible KV SSD tensor count".into());
        }
        let dev = &self.weights.device;
        let logits = kv_ssd::activation(
            &image.tensors[views.len()],
            Role::Logits,
            cfg.vocab_size,
            dev,
        )?;
        views.push((Role::Logits, logits.clone()));
        let mtp_hidden = if self.mtp_layers != 0 {
            let hidden = kv_ssd::activation(
                &image.tensors[views.len()],
                Role::MtpHidden,
                cfg.hidden_size,
                dev,
            )?;
            views.push((Role::MtpHidden, hidden.clone()));
            Some(hidden)
        } else {
            None
        };
        for (dst, src) in views.iter().zip(&image.tensors) {
            kv_ssd::validate(dst, src)?;
        }
        for ((_, dst), src) in views.iter().zip(&image.tensors) {
            kv_ssd::upload(dst, src)?;
        }
        dev.synchronize().ce()?;
        for ((_, cursor, _), &saved) in state.linear.iter_mut().zip(&image.conv_cursors) {
            *cursor = saved as usize;
        }
        state.position = position;
        state.trim_kv();
        state.logits = Some(logits);
        state.mtp_hidden = mtp_hidden;
        self.visual_prompt = None;
        self.verification = None;
        Ok(())
    }

    pub(crate) fn snapshot(&self) -> Result<GpuSnapshot, String> {
        // Request snapshots are taken after prefill, never mid-verification.
        debug_assert!(self.verification.is_none());
        self.state.snapshot()
    }

    pub(crate) fn restore(&mut self, snap: &GpuSnapshot) -> Result<(), String> {
        self.verification = None;
        #[cfg(feature = "gpu-cuda")]
        {
            self.packed_gate = crate::cuda_memory::PackedMtpGate::default();
            self.verify_target_graph = None;
            self.verify_target_warmed = false;
            // Restore can replace state allocations even if it later fails.
            self.graphs = None;
        }
        self.state.restore(&self.weights, snap)
    }

    pub(crate) fn position(&self) -> usize {
        self.state.position
    }

    pub(crate) fn synchronize(&self) -> Result<(), String> {
        self.weights.device.synchronize().ce()
    }

    /// Batch eligible prompt chunks in FP32 independently of the dtype of
    /// eager per-token forwards. Alternate packed kernels keep their own path.
    fn batched_prefill_enabled(&self) -> bool {
        if std::env::var_os("EXLLAMA_BATCHED_PREFILL").is_some_and(|v| v == "0") {
            return false;
        }
        self.weights.all_dense()
            || (std::env::var_os("EXLLAMA_PACKED_BATCHED_PREFILL").is_none_or(|v| v != "0")
                && GpuWeights::standard_packed_kernels()
                && self.weights.supports_packed_prefill())
    }

    pub(crate) fn supports_decode_batch(&self) -> bool {
        if self.mtp_layers != 0 || self.visual_prompt.is_some() {
            return false;
        }
        #[cfg(feature = "gpu-cuda")]
        if self.graph_decode {
            return false;
        }
        (self.weights.device.is_cpu() || self.weights.device.is_cuda())
            && (self.weights.all_dense()
                || (GpuWeights::standard_packed_kernels()
                    && self.weights.supports_packed_prefill()))
    }

    /// Layer-major execution across independent device states. Only the
    /// projections and row-wise ops are shared; attention/recurrence reads
    /// each runner's own buffers and current position.
    pub(crate) fn advance_decode_batch(lanes: &mut [&mut Self], ids: &[u32]) -> Result<(), String> {
        if lanes.len() < 2 || lanes.len() != ids.len() {
            return Err("invalid GPU decode batch size".into());
        }
        let w = Arc::clone(&lanes[0].weights);
        let dtype = lanes[0].activation_dtype;
        if lanes.iter().any(|lane| {
            !Arc::ptr_eq(&lane.weights, &w)
                || lane.activation_dtype != dtype
                || lane.position() >= w.cfg.context_size
        }) {
            return Err("GPU decode batch has incompatible lanes or exceeded context".into());
        }
        let mut x = w.embedding_rows(ids, dtype)?;
        for i in 0..lanes.len() {
            let end = lanes[i].position() + 1;
            if let Err(e) = lanes[i].state.reserve_kv(end) {
                for lane in &mut lanes[..i] {
                    lane.state.trim_kv();
                }
                return Err(e);
            }
        }
        let project = |name: &str, x: &Tensor| w.linear_batch(name, x)?.to_dtype(x.dtype()).ce();
        #[cfg(feature = "gpu-cuda")]
        let fused_recurrence = w.cfg.recurrent_fp16
            && lanes.len() <= 64
            && gdn_scan::batch_supported(
                &w.device,
                w.cfg.linear_num_key_heads,
                w.cfg.linear_num_value_heads,
                w.cfg.linear_key_head_dim,
                w.cfg.linear_value_head_dim,
            );
        let mut full_idx = 0;
        for layer in 0..w.cfg.num_layers {
            let xn = w.rms_norm_with(
                &x,
                &w.norm1(&format!("layers.{layer}.input_layernorm.weight"))?,
            )?;
            let full = w.is_full(layer);
            let mut rows = Vec::with_capacity(lanes.len());
            let output = if full {
                let base = format!("layers.{layer}.self_attn");
                let q = project(&format!("{base}.q_proj"), &xn)?;
                let k = project(&format!("{base}.k_proj"), &xn)?;
                let v = project(&format!("{base}.v_proj"), &xn)?;
                for (i, lane) in lanes.iter_mut().enumerate() {
                    rows.push(lane.full_attention_row(
                        &format!("layers.{layer}"),
                        full_idx,
                        [&q.get(i).ce()?, &k.get(i).ce()?, &v.get(i).ce()?],
                        (lane.state.position, None),
                    )?);
                }
                full_idx += 1;
                format!("{base}.o_proj")
            } else {
                let base = format!("layers.{layer}.linear_attn");
                let qkv = project(&format!("{base}.in_proj_qkv"), &xn)?;
                let z = project(&format!("{base}.in_proj_z"), &xn)?;
                let b = project(&format!("{base}.in_proj_b"), &xn)?;
                let a = project(&format!("{base}.in_proj_a"), &xn)?;
                #[cfg(feature = "gpu-cuda")]
                if fused_recurrence {
                    let idx = layer_idx(&w, layer, false);
                    let mut inputs = Vec::with_capacity(lanes.len());
                    let mut decay = Vec::with_capacity(lanes.len());
                    let mut beta = Vec::with_capacity(lanes.len());
                    let mut slots = Vec::with_capacity(lanes.len());
                    for (i, lane) in lanes.iter_mut().enumerate() {
                        let (x, g, b) = lane.prepare_linear_scan(
                            layer,
                            &qkv.get(i).ce()?,
                            &b.get(i).ce()?,
                            &a.get(i).ce()?,
                        )?;
                        inputs.push(x);
                        decay.push(g);
                        beta.push(b);
                        slots.push(i as i32);
                    }
                    // Each layer has distinct per-lane state. Pack it into a
                    // fresh pool so no slot can alias another layer, runner,
                    // or snapshot; commit the resulting rows after the scan.
                    let states: Vec<_> =
                        lanes.iter().map(|lane| &lane.state.linear[idx].2).collect();
                    let pool = Tensor::stack(&states, 0).ce()?;
                    let output = gdn_scan::scan_batch(
                        &pool,
                        &slots,
                        &Tensor::stack(&inputs, 0).ce()?,
                        &Tensor::stack(&decay, 0).ce()?,
                        &Tensor::stack(&beta, 0).ce()?,
                        w.cfg.linear_num_key_heads,
                        w.cfg.linear_num_value_heads,
                    )
                    .ce()?;
                    for (i, lane) in lanes.iter_mut().enumerate() {
                        lane.state.linear[idx].2 = pool.get(i).ce()?.force_contiguous().ce()?;
                        rows.push(Self::linear_scan_output(
                            &w,
                            layer,
                            &output.get(i).ce()?,
                            &z.get(i).ce()?,
                        )?);
                    }
                }
                if rows.is_empty() {
                    for (i, lane) in lanes.iter_mut().enumerate() {
                        rows.push(lane.linear_attention_row(
                            layer,
                            [
                                &qkv.get(i).ce()?,
                                &z.get(i).ce()?,
                                &b.get(i).ce()?,
                                &a.get(i).ce()?,
                            ],
                        )?);
                    }
                }
                format!("{base}.out_proj")
            };
            x = x
                .add(&project(&output, &Tensor::stack(&rows, 0).ce()?)?)
                .ce()?;
            let xn = w.rms_norm_with(
                &x,
                &w.norm1(&format!("layers.{layer}.post_attention_layernorm.weight"))?,
            )?;
            let gate = project(&format!("layers.{layer}.mlp.gate_proj"), &xn)?;
            let up = project(&format!("layers.{layer}.mlp.up_proj"), &xn)?;
            let act = gate.silu().ce()?.mul(&up).ce()?;
            x = x
                .add(&project(&format!("layers.{layer}.mlp.down_proj"), &act)?)
                .ce()?;
        }
        let xf = w.rms_norm_with(&x, &w.norm1("norm.weight")?)?;
        let logits = w
            .linear_batch("lm_head.weight", &xf)?
            .to_dtype(dtype)
            .ce()?
            .to_dtype(DType::F32)
            .ce()?;
        if logits.dim(1).ce()? != w.cfg.vocab_size {
            return Err("unexpected batched lm_head shape".into());
        }
        for (i, lane) in lanes.iter_mut().enumerate() {
            lane.state.logits = Some(logits.get(i).ce()?);
            lane.state.position += 1;
            lane.state.trim_kv();
        }
        Ok(())
    }

    /// Run the tokens on device, keeping the resulting logits on device.
    /// Callers that sample on device use this so only a token id crosses back.
    ///
    /// `need_logits` is false for prefill chunks whose logits will not be
    /// consumed (only the final prompt token's logits drive the first
    /// sample): the final norm and `lm_head` are skipped entirely for the
    /// chunk, which is the single biggest prefill saving.
    pub(crate) fn forward_logits(&mut self, ids: &[u32], need_logits: bool) -> Result<(), String> {
        if let [token] = ids {
            if need_logits && self.consume_verified_row(*token)? {
                return Ok(());
            }
        }
        self.discard_unverified_suffix()?;
        // Reject an overlong prompt before mutating any state. (The CPU
        // wrapper checks this too, but the guard here keeps direct callers
        // from leaving a half-written KV/conv state behind on error.)
        let room = self
            .weights
            .cfg
            .context_size
            .saturating_sub(self.state.position);
        if ids.len() > room {
            return Err(format!(
                "context size exceeded: position {} + {} input tokens > context {}",
                self.state.position,
                ids.len(),
                self.weights.cfg.context_size
            ));
        }
        if ids.is_empty() {
            self.state.logits = if need_logits {
                Some(
                    Tensor::zeros(
                        (self.weights.cfg.vocab_size,),
                        DType::F32,
                        &self.weights.device,
                    )
                    .ce()?,
                )
            } else {
                None
            };
            return Ok(());
        }
        // The batched path pays off only for genuine prompt chunks: at k=1
        // (decode) the per-token fused kernels are dramatically faster. Image
        // prompts always take the eager per-token path (per-row rotary phases).
        if (self.mtp_layers == 0
            || std::env::var_os("EXLLAMA_MTP_BATCHED_PREFILL").is_none_or(|v| v != "0"))
            && self.visual_prompt.is_none()
            && ids.len() >= 2
            && self.batched_prefill_enabled()
        {
            self.forward_chunk(ids, need_logits)
        } else {
            // Single-token decode with logits: replay the captured CUDA graph
            // (CUDA-only; other builds fall through to the per-token loop).
            #[cfg(feature = "gpu-cuda")]
            if self.mtp_layers == 0
                && self.visual_prompt.is_none()
                && need_logits
                && ids.len() == 1
                && self.graphs_enabled()
            {
                if let Some(logits) = self.forward_token_graphed(ids[0])? {
                    self.state.logits = Some(logits);
                    return Ok(());
                }
                // Fall through if no graph handled this token.
            }
            self.forward_loop(ids, need_logits)
        }
    }

    /// Legacy per-token path: one full forward per token. Kept as the fallback
    /// (`EXLLAMA_BATCHED_PREFILL=0`) and as the reference
    /// implementation the batched path is tested against.
    fn forward_loop(&mut self, ids: &[u32], need_logits: bool) -> Result<(), String> {
        self.invalidate_compact_decode_graph();
        self.state.reserve_kv(self.state.position + ids.len())?;
        let mut logits = None;
        for (i, &t) in ids.iter().enumerate() {
            let is_last = i == ids.len() - 1;
            if let Some(l) = self.forward_token(t, need_logits && is_last)? {
                logits = Some(l);
            }
        }
        self.state.logits = logits;
        self.state.trim_kv();
        Ok(())
    }

    /// Batched prefill: the whole prompt chunk is processed with 2-D tensors
    /// instead of one token per forward call. The depthwise conv is vectorized
    /// over the chunk; the Gated DeltaNet state advances either by recurrence
    /// or, on eligible CUDA prefill, a chunked FLA scan. Only the last row
    /// needs logits; MTP also needs normalized rows to seed its draft cache.
    fn forward_chunk(&mut self, ids: &[u32], need_logits: bool) -> Result<(), String> {
        self.invalidate_compact_decode_graph();
        let start = self.state.position;
        let x = self.forward_chunk_hidden(ids, None, None)?;
        if self.mtp_layers != 0 {
            self.seed_mtp_prompt(ids, &x, start)?;
        }
        self.state.trim_kv();
        self.state.logits = if need_logits {
            let w = &self.weights;
            let xf = match &self.state.mtp_hidden {
                Some(hidden) if self.mtp_layers != 0 => hidden.clone(),
                _ => w.rms_norm_with(&x.get(ids.len() - 1).ce()?, &w.norm1("norm.weight")?)?,
            };
            let logits = w.linear("lm_head.weight", &xf)?;
            if logits.dim(0).ce()? != w.cfg.vocab_size {
                return Err(format!(
                    "lm_head produced {} logits, expected {}",
                    logits.dim(0).ce()?,
                    w.cfg.vocab_size
                ));
            }
            Some(logits)
        } else {
            None
        };
        Ok(())
    }

    /// The target and draft layers have separate KV slots. Replay just the
    /// draft commits at their original positions, carrying the normalized
    /// target row across chunks (including a final single-token remainder).
    fn seed_mtp_prompt(
        &mut self,
        ids: &[u32],
        target: &Tensor,
        start: usize,
    ) -> Result<(), String> {
        let end = self.state.position;
        let norm = self.weights.norm1("norm.weight")?;
        let mut previous = self.state.mtp_hidden.clone();
        let result: Result<(), String> = (|| {
            for (row, &token) in ids.iter().enumerate() {
                let pos = start + row;
                self.state.position = pos;
                let embedding = self.weights.embedding(token, self.activation_dtype)?;
                self.commit_mtp_kv(previous.as_ref(), &embedding, (pos, None))?;
                previous = Some(self.weights.rms_norm_with(&target.get(row).ce()?, &norm)?);
            }
            Ok(())
        })();
        self.state.position = end;
        result?;
        self.state.mtp_hidden = previous;
        Ok(())
    }

    fn forward_chunk_hidden(
        &mut self,
        ids: &[u32],
        checkpoints: Option<&mut Vec<VerificationLayer>>,
        tile: Option<usize>,
    ) -> Result<Tensor, String> {
        let n = ids.len();
        let start_pos = self.state.position;
        self.state.reserve_kv(start_pos + n)?;
        let ids_t = Tensor::from_slice(ids, (n,), &self.weights.device).ce()?;
        let positions: Option<Vec<u32>> = checkpoints
            .is_some()
            .then(|| (start_pos..start_pos + n).map(|p| p as u32).collect());
        let positions_t = positions
            .as_deref()
            .map(|rows| Tensor::from_slice(rows, (n,), &self.weights.device).ce())
            .transpose()?;

        #[cfg(feature = "gpu-cuda")]
        let indexed = if checkpoints.is_some()
            && !self.state.is_paged()
            && self.kv_cache_mode == KvCacheMode::Fp16
            && tile.is_some()
            && n == 4
            && self.weights.device.is_cuda()
            && indexed_verify_enabled()
        {
            Some(IndexedVerification::new(
                &self.state,
                positions_t.as_ref().expect("verification positions"),
                verification_attention_extent(start_pos + n, self.weights.cfg.context_size),
            )?)
        } else {
            None
        };
        #[cfg(not(feature = "gpu-cuda"))]
        let indexed = None;
        let positions = ChunkPositions {
            rows: positions_t.as_ref(),
            start: start_pos,
            indexed: indexed.as_ref(),
        };

        self.forward_prepared_chunk(&ids_t, Some(ids), &positions, checkpoints, tile)
    }

    fn forward_prepared_chunk(
        &mut self,
        ids: &Tensor,
        host_ids: Option<&[u32]>,
        positions: &ChunkPositions<'_>,
        mut checkpoints: Option<&mut Vec<VerificationLayer>>,
        tile: Option<usize>,
    ) -> Result<Tensor, String> {
        let n = ids.dim(0).ce()?;
        let mut x = if self.weights.host_embedding.is_some() {
            let host_ids = host_ids.ok_or("host embedding needs host token IDs")?;
            if host_ids.len() != n {
                return Err("host embedding token count mismatch".into());
            }
            self.weights.embedding_rows(host_ids, DType::F32)?
        } else {
            let table = self
                .weights
                .embedding_table()
                .ok_or_else(|| "missing embedding tensor `embed_tokens.weight`".to_string())?;
            table.index_select(ids, 0).ce()?.to_dtype(DType::F32).ce()?
        };
        #[cfg(all(test, feature = "gpu-cuda"))]
        trace_first_row(&mut self.layer_trace, "embedding", &x)?;
        let num_layers = self.weights.cfg.num_layers;
        // Verification (including graph capture) keeps the reference numerics.
        let prefer_flash = self.flash_prefill && checkpoints.is_none();
        let profile_detail = checkpoints.is_some()
            && self.mtp_profile.is_some()
            && matches!(
                std::env::var("EXLLAMA_MTP_PROFILE_DETAIL").as_deref(),
                Ok("1" | "2" | "3")
            );
        let mut full_idx = 0usize;
        for i in 0..num_layers {
            let is_full = self.weights.is_full(i);
            let detail_start = if profile_detail {
                self.mtp_profile_start()?
            } else {
                None
            };
            let (attn, next_full) = if is_full {
                (
                    self.forward_full_attn_batch(i, &x, full_idx, positions, tile, prefer_flash)?,
                    full_idx + 1,
                )
            } else {
                (
                    self.forward_linear_attn_batch(
                        i,
                        &x,
                        layer_idx(&self.weights, i, false),
                        checkpoints.as_deref_mut(),
                        positions.indexed,
                        tile,
                    )?,
                    full_idx,
                )
            };
            full_idx = next_full;
            if profile_detail {
                self.mtp_profile_end(
                    if is_full {
                        MtpPhase::VerifyAttention
                    } else {
                        MtpPhase::VerifyGdn
                    },
                    detail_start,
                )?;
            }
            let detail_start = if profile_detail {
                self.mtp_profile_start()?
            } else {
                None
            };
            x = x.add(&attn).ce()?;
            // MLP over the whole chunk in one batched GEMM per projection.
            let w = &self.weights;
            let xn = w.rms_norm_with(
                &x,
                &w.norm1(&format!("layers.{}.post_attention_layernorm.weight", i))?,
            )?;
            let gate =
                w.linear_batch_with_tile(&format!("layers.{}.mlp.gate_proj", i), &xn, tile)?;
            let up = w.linear_batch_with_tile(&format!("layers.{}.mlp.up_proj", i), &xn, tile)?;
            let act = gate.silu().ce()?.mul(&up).ce()?;
            let mlp =
                w.linear_batch_with_tile(&format!("layers.{}.mlp.down_proj", i), &act, tile)?;
            x = x.add(&mlp).ce()?;
            if profile_detail {
                self.mtp_profile_end(MtpPhase::VerifyMlp, detail_start)?;
            }
            #[cfg(all(test, feature = "gpu-cuda"))]
            trace_first_row(&mut self.layer_trace, "block output", &x)?;
        }
        self.state.position += n;
        Ok(x)
    }

    /// Run the tokens on device and copy back the final logits (tests).
    #[cfg(test)]
    pub(crate) fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
        self.forward_with_need(ids, true)
    }

    /// Like `forward`, but skips the final norm/lm_head when `need_logits`
    /// is false and returns an empty vector.
    pub(crate) fn forward_with_need(
        &mut self,
        ids: &[u32],
        need_logits: bool,
    ) -> Result<Vec<f32>, String> {
        self.forward_logits(ids, need_logits)?;
        if !need_logits {
            return Ok(Vec::new());
        }
        self.read_logits()
    }

    pub(crate) fn read_logits(&self) -> Result<Vec<f32>, String> {
        self.state
            .logits
            .as_ref()
            .ok_or_else(|| "no logits after forward".to_string())?
            .to_vec1::<f32>()
            .ce()
    }

    fn forward_full_attn(
        &mut self,
        layer: &str,
        x: &Tensor,
        idx: usize,
        rope: (usize, Option<&(Tensor, Tensor)>),
    ) -> Result<Tensor, String> {
        #[cfg(all(test, feature = "gpu-cuda"))]
        let trace_full = layer
            .strip_prefix("layers.")
            .and_then(|s| s.parse::<usize>().ok())
            == Some(self.trace_stage_layer);
        #[cfg(all(test, feature = "gpu-cuda"))]
        if trace_full {
            trace_first_row(&mut self.layer_trace, "selected full input", x)?;
        }
        let w = &self.weights;
        let xn = w.rms_norm_with(x, &w.norm1(&format!("{}.input_layernorm.weight", layer))?)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        if trace_full {
            trace_first_row(&mut self.layer_trace, "selected full normalized input", &xn)?;
        }
        #[cfg(all(test, feature = "gpu-cuda"))]
        let event = self.decode_event_start_for_test()?;
        let qp = w.linear(&format!("{}.self_attn.q_proj", layer), &xn)?;
        let kp = w.linear(&format!("{}.self_attn.k_proj", layer), &xn)?;
        let vp = w.linear(&format!("{}.self_attn.v_proj", layer), &xn)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        if trace_full {
            trace_first_row(&mut self.layer_trace, "selected full q projection", &qp)?;
            trace_first_row(&mut self.layer_trace, "selected full k projection", &kp)?;
            trace_first_row(&mut self.layer_trace, "selected full v projection", &vp)?;
        }
        #[cfg(all(test, feature = "gpu-cuda"))]
        self.decode_event_end_for_test(6, event)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        let event = self.decode_event_start_for_test()?;
        let attn = self.full_attention_row(layer, idx, [&qp, &kp, &vp], rope)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        if trace_full {
            trace_first_row(
                &mut self.layer_trace,
                "selected full attention pre-o",
                &attn,
            )?;
        }
        #[cfg(all(test, feature = "gpu-cuda"))]
        self.decode_event_end_for_test(7, event)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        let event = self.decode_event_start_for_test()?;
        let y = self
            .weights
            .linear(&format!("{}.self_attn.o_proj", layer), &attn)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        if trace_full {
            trace_first_row(&mut self.layer_trace, "selected full o output", &y)?;
        }
        #[cfg(all(test, feature = "gpu-cuda"))]
        self.decode_event_end_for_test(8, event)?;
        if y.dim(0).ce()? != self.weights.cfg.hidden_size {
            return Err(format!("layer {}: unexpected o_proj shape", layer));
        }
        Ok(y)
    }

    fn full_attention_row(
        &mut self,
        layer: &str,
        idx: usize,
        [qp, kp, vp]: [&Tensor; 3],
        rope: (usize, Option<&(Tensor, Tensor)>),
    ) -> Result<Tensor, String> {
        let w = &self.weights;
        let cfg = &w.cfg;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        if qp.elem_count() != 2 * nh * hd
            || kp.elem_count() != nkv * hd
            || vp.elem_count() != nkv * hd
        {
            return Err(format!(
                "layer {}: q/k/v projection sizes are {}/{}/{} (expected {}/{}/{})",
                layer,
                qp.elem_count(),
                kp.elem_count(),
                vp.elem_count(),
                2 * nh * hd,
                nkv * hd,
                nkv * hd
            ));
        }

        // Per head the projection is [query(hd) | gate(hd)], i.e. (nh, hd*2)
        // — NOT (nh, 2, hd). Matches CPU `split_q_gate`.
        let qp2 = qp.reshape((nh, hd * 2)).ce()?;
        let q = qp2.narrow(1, 0, hd).ce()?.flatten_all().ce()?;
        let gate = qp2.narrow(1, hd, hd).ce()?.flatten_all().ce()?;
        if q.elem_count() != nh * hd || gate.elem_count() != nh * hd {
            return Err(format!(
                "layer {}: split q/gate have {}/{} elements, expected {} each",
                layer,
                q.elem_count(),
                gate.elem_count(),
                nh * hd
            ));
        }

        let qn_w = w.norm1(&format!("{layer}.self_attn.q_norm.weight"))?;
        let qn = w
            .rms_norm_with(&q.reshape((nh, hd)).ce()?, &qn_w)?
            .flatten_all()
            .ce()?;
        let q = self.full_attention_rope(&qn, nh, rope)?;
        let k = self.full_attention_key(layer, kp, rope)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        if layer
            .strip_prefix("layers.")
            .and_then(|s| s.parse::<usize>().ok())
            == Some(self.trace_stage_layer)
        {
            trace_first_row(&mut self.layer_trace, "selected full q after rope", &q)?;
            trace_first_row(&mut self.layer_trace, "selected full k after rope", &k)?;
        }
        self.write_full_attention_kv(idx, &k, vp)?;
        let len = self.state.position + 1;
        let (kc, vc) = self.state.attention_kv(idx, len)?;
        gqa_attention(&kc, &vc, &q, &gate, nh, nkv, hd)
    }

    fn full_attention_key(
        &self,
        layer: &str,
        key: &Tensor,
        rope: (usize, Option<&(Tensor, Tensor)>),
    ) -> Result<Tensor, String> {
        let w = &self.weights;
        let (nkv, hd) = (w.cfg.num_key_value_heads, w.cfg.head_dim);
        let norm = w.norm1(&format!("{layer}.self_attn.k_norm.weight"))?;
        let key = w
            .rms_norm_with(&key.reshape((nkv, hd)).ce()?, &norm)?
            .flatten_all()
            .ce()?;
        self.full_attention_rope(&key, nkv, rope)
    }

    fn full_attention_rope(
        &self,
        row: &Tensor,
        heads: usize,
        (rope_pos, vision_rope): (usize, Option<&(Tensor, Tensor)>),
    ) -> Result<Tensor, String> {
        let w = &self.weights;
        if let Some((c, s)) = vision_rope {
            crate::fused::rope(row, c, s, heads, w.cfg.head_dim, w.cfg.rope_half)
        } else {
            w.rope(row, heads, w.cfg.head_dim, rope_pos)
        }
    }

    fn write_full_attention_kv(
        &mut self,
        idx: usize,
        k: &Tensor,
        v: &Tensor,
    ) -> Result<(), String> {
        let kv = self.weights.cfg.num_key_value_heads * self.weights.cfg.head_dim;
        let krow = k.reshape((1, kv)).ce()?.to_dtype(DType::F16).ce()?;
        let vrow = v.reshape((1, kv)).ce()?.to_dtype(DType::F16).ce()?;
        let pos = self.state.position;
        Self::write_attention_span(&mut self.state, idx, pos, &krow, &vrow, None)
    }

    fn write_attention_span(
        state: &mut GpuState,
        idx: usize,
        start: usize,
        k: &Tensor,
        v: &Tensor,
        indices: Option<&Tensor>,
    ) -> Result<(), String> {
        #[cfg(feature = "gpu-cuda")]
        if let Some(paged) = &state.paged {
            if indices.is_some() {
                return Err("indexed writes are unsupported for paged KV".into());
            }
            return paged.write(idx, start, k, v);
        }
        #[cfg(feature = "gpu-cuda")]
        if let Some((kc, vc)) = state.quantized_full.get_mut(idx) {
            if indices.is_some() {
                return Err("indexed attention writes are unsupported for quantized KV".into());
            }
            kc.write(start, &k.contiguous().ce()?).ce()?;
            return vc.write(start, &v.contiguous().ce()?).ce();
        }
        let (kc, vc) = &mut state.full[idx];
        if let Some(indices) = indices {
            kc.scatter_set(indices, &k.contiguous().ce()?, 0).ce()?;
            return vc.scatter_set(indices, &v.contiguous().ce()?, 0).ce();
        }
        for i in 0..k.dim(0).ce()? {
            crate::fused::write_kv_row(kc, &k.narrow(0, i, 1).ce()?, start + i)?;
            crate::fused::write_kv_row(vc, &v.narrow(0, i, 1).ce()?, start + i)?;
        }
        Ok(())
    }

    fn forward_linear_attn(&mut self, layer: usize, x: &Tensor) -> Result<Tensor, String> {
        let w = &self.weights;
        let xn = w.rms_norm_with(
            x,
            &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
        )?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        let event = self.decode_event_start_for_test()?;
        let qkv = w.linear(&format!("layers.{}.linear_attn.in_proj_qkv", layer), &xn)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        if layer == 0 {
            trace_first_row(&mut self.layer_trace, "layer 0 qkv input", &xn)?;
            trace_first_row(&mut self.layer_trace, "layer 0 qkv output", &qkv)?;
        }
        let z = w.linear(&format!("layers.{}.linear_attn.in_proj_z", layer), &xn)?;
        let b = w.linear(&format!("layers.{}.linear_attn.in_proj_b", layer), &xn)?;
        let a = w.linear(&format!("layers.{}.linear_attn.in_proj_a", layer), &xn)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        self.decode_event_end_for_test(3, event)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        if layer == 0 {
            trace_first_row(&mut self.layer_trace, "layer 0 z projection", &z)?;
            trace_first_row(&mut self.layer_trace, "layer 0 b projection", &b)?;
            trace_first_row(&mut self.layer_trace, "layer 0 a projection", &a)?;
        }
        #[cfg(all(test, feature = "gpu-cuda"))]
        let event = self.decode_event_start_for_test()?;
        let o_norm = self.linear_attention_row(layer, [&qkv, &z, &b, &a])?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        self.decode_event_end_for_test(4, event)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        let event = self.decode_event_start_for_test()?;
        let y = self
            .weights
            .linear(&format!("layers.{}.linear_attn.out_proj", layer), &o_norm)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        self.decode_event_end_for_test(5, event)?;
        if y.dim(0).ce()? != self.weights.cfg.hidden_size {
            return Err(format!("layer {}: unexpected out_proj shape", layer));
        }
        Ok(y)
    }

    fn prepare_linear_scan(
        &mut self,
        layer: usize,
        qkv: &Tensor,
        b: &Tensor,
        a: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), String> {
        let w = &self.weights;
        let cfg = &w.cfg;
        let nvh = cfg.linear_num_value_heads;
        let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
        let val_dim = cfg.linear_value_head_dim * nvh;
        let conv_dim = key_dim * 2 + val_dim;
        let kernel = cfg.linear_conv_kernel_dim;
        let cw = w.vec(&format!("layers.{}.linear_attn.conv1d.weight", layer))?;
        if cw.elem_count() != conv_dim * kernel {
            return Err(format!(
                "layer {}: conv1d weight has {} elements, expected {} (conv_dim={}, kernel={})",
                layer,
                cw.elem_count(),
                conv_dim * kernel,
                conv_dim,
                kernel
            ));
        }
        let cw = cw.reshape((conv_dim, kernel)).ce()?;

        let (conv, conv_pos, _) = &mut self.state.linear[layer_idx(w, layer, false)];
        let hist = kernel - 1;
        let cur = qkv
            .narrow(0, 0, conv_dim)
            .ce()?
            .contiguous()
            .ce()?
            .reshape((conv_dim,))
            .ce()?;
        // Circular gather + depthwise conv + SiLU in one kernel, then write
        // the new row into the conv state in place.
        let conv_out = if conv.dtype() == DType::BF16 {
            #[cfg(feature = "gpu-cuda")]
            let fused = gdn_scan::conv_step(conv, &cur, &cw, *conv_pos).ce()?;
            #[cfg(not(feature = "gpu-cuda"))]
            let fused = None;
            let (next, out) = match fused {
                Some(result) => result,
                None => conv_step_bf16_portable(conv, &cur, &cw, *conv_pos, kernel)?,
            };
            *conv = next;
            out
        } else {
            let cur = cur.to_dtype(DType::F32).ce()?;
            let out = crate::fused::conv_step(conv, &cur, &cw, *conv_pos, kernel)?;
            crate::fused::write_conv_row(conv, &cur, *conv_pos)?;
            out
        };
        *conv_pos = (*conv_pos + 1) % hist;

        let alog = w.vec(&format!("layers.{}.linear_attn.A_log", layer))?;
        let dtbias = w.vec(&format!("layers.{}.linear_attn.dt_bias", layer))?;
        if a.elem_count() != nvh
            || b.elem_count() != nvh
            || alog.elem_count() != nvh
            || dtbias.elem_count() != nvh
        {
            return Err(format!(
                "layer {}: in_proj_a/b, A_log, dt_bias must each have {} elements (got {}/{}/{}/{})",
                layer,
                nvh,
                a.elem_count(),
                b.elem_count(),
                alog.elem_count(),
                dtbias.elem_count()
            ));
        }
        let ab = a.to_dtype(DType::F32).ce()?.add(dtbias).ce()?;
        let b = b.to_dtype(DType::F32).ce()?;
        // Stable softplus, `-exp(A_log)`, and the write-gate sigmoid are
        // fused into one kernel that returns (g, beta) as rows of a 2 x nvh
        // tensor; the narrows below are metadata-only.
        let gates = crate::fused::deltanet_gates(&ab, &b, alog)?;
        let g = gates.narrow(0, 0, 1).ce()?.reshape((nvh,)).ce()?;
        let beta = gates.narrow(0, 1, 1).ce()?.reshape((nvh,)).ce()?;

        Ok((conv_out, g, beta))
    }

    fn linear_attention_row(
        &mut self,
        layer: usize,
        [qkv, z, b, a]: [&Tensor; 4],
    ) -> Result<Tensor, String> {
        let (conv_out, g, beta) = self.prepare_linear_scan(layer, qkv, b, a)?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        if layer == 0 {
            trace_first_row(
                &mut self.layer_trace,
                "layer 0 conv output",
                &conv_out.flatten_all().ce()?,
            )?;
            trace_first_row(
                &mut self.layer_trace,
                "layer 0 decay gate",
                &g.flatten_all().ce()?,
            )?;
            trace_first_row(
                &mut self.layer_trace,
                "layer 0 beta gate",
                &beta.flatten_all().ce()?,
            )?;
        }
        let w = &self.weights;
        let cfg = &w.cfg;
        let kd = cfg.linear_key_head_dim;
        let vd = cfg.linear_value_head_dim;
        let nkh = cfg.linear_num_key_heads;
        let nvh = cfg.linear_num_value_heads;
        let key_dim = kd * nkh;
        let val_dim = vd * nvh;
        let (_, _, sstate) = &mut self.state.linear[layer_idx(w, layer, false)];
        // Recurrent update for *all* value heads in one batched device op.
        // The old loop pulled `g[vh]`/`beta[vh]` to the host with `to_vec0()`
        // for every head — nvh (32) * layers (18) full device synchronizations
        // per token — and launched ~15 kernels per head. Keeping the decay and
        // gating factors on device removes both the syncs and most launches.
        #[cfg(feature = "gpu-cuda")]
        let fused = if sstate.dtype() == DType::F16 {
            gdn_scan::scan(sstate, &conv_out, &g, &beta, nkh, nvh).ce()?
        } else {
            None
        };
        #[cfg(not(feature = "gpu-cuda"))]
        let fused = None;
        let (new_state, o_all) = if let Some(result) = fused {
            result
        } else {
            let conv_out = conv_out.to_dtype(DType::F32).ce()?;
            let q = conv_out.narrow(0, 0, key_dim).ce()?;
            let k = conv_out.narrow(0, key_dim, key_dim).ce()?;
            let v = conv_out.narrow(0, 2 * key_dim, val_dim).ce()?;
            if sstate.dtype() == DType::F16 {
                deltanet_step_half(sstate, &q, &k, &v, &g, &beta, nkh, nvh, kd, vd)?
            } else {
                deltanet_step_all(sstate, &q, &k, &v, &g, &beta, nkh, nvh, kd, vd)?
            }
        };
        *sstate = new_state;
        #[cfg(all(test, feature = "gpu-cuda"))]
        if layer == 0 {
            trace_first_row(
                &mut self.layer_trace,
                "layer 0 recurrence output",
                &o_all.flatten_all().ce()?,
            )?;
        }

        Self::linear_scan_output(w, layer, &o_all, z)
    }

    fn linear_scan_output(
        w: &GpuWeights,
        layer: usize,
        o_all: &Tensor,
        z: &Tensor,
    ) -> Result<Tensor, String> {
        let cfg = &w.cfg;
        let (nvh, vd, eps) = (
            cfg.linear_num_value_heads,
            cfg.linear_value_head_dim,
            cfg.rms_norm_eps,
        );
        // Unlike the input/post/q/k norms, Qwen3's gated norm multiplies by
        // the raw weight (`norm(o) * w * silu(z)`, w init ones) — not `(1 + w)`.
        let norm_w2 = w.vec(&format!("layers.{}.linear_attn.norm.weight", layer))?;
        if norm_w2.elem_count() != vd || z.elem_count() != nvh * vd {
            return Err(format!(
                "layer {}: norm.weight has {} elements (expected {}) and in_proj_z has {} (expected {})",
                layer,
                norm_w2.elem_count(),
                vd,
                z.elem_count(),
                nvh * vd
            ));
        }
        let o2 = o_all.reshape((nvh, vd)).ce()?;
        let nw = norm_w2.reshape((1, vd)).ce()?;
        let z2 = z.reshape((nvh, vd)).ce()?;
        // One fused kernel: per-head RMS scale * nw * silu(z).
        crate::fused::gated_norm(&o2, &nw, &z2, eps)?
            .flatten_all()
            .ce()
    }

    /// Partial RoPE for a batch of positions: `x` is `(k, heads, head_len)`,
    /// `cos`/`sin` are `(k, half)` rows gathered from the tables. Only the
    /// first `2*half` dims of each head rotate; the tail passes through.
    /// This mirrors the per-token `rope()` exactly.
    fn rope_batched(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        head_len: usize,
        half: usize,
    ) -> Result<Tensor, String> {
        let rotary = half * 2;
        if head_len < rotary {
            return Err(format!(
                "partial rotary dim {} exceeds head_dim {}",
                rotary, head_len
            ));
        }
        let k = x.dim(0).ce()?;
        let nh = x.dim(1).ce()?;
        let rot = x.narrow(2, 0, rotary).ce()?;
        let a = rot.narrow(2, 0, half).ce()?;
        let b = rot.narrow(2, half, half).ce()?;
        let c = cos.reshape((k, 1, half)).ce()?;
        let s = sin.reshape((k, 1, half)).ce()?;
        let na = a
            .broadcast_mul(&c)
            .ce()?
            .sub(&b.broadcast_mul(&s).ce()?)
            .ce()?;
        let nb = b
            .broadcast_mul(&c)
            .ce()?
            .add(&a.broadcast_mul(&s).ce()?)
            .ce()?;
        let rotated = Tensor::cat(&[na, nb], 2).ce()?;
        let out = if head_len > rotary {
            let tail = x.narrow(2, rotary, head_len - rotary).ce()?;
            Tensor::cat(&[rotated, tail], 2).ce()?
        } else {
            rotated
        };
        out.reshape((k, nh * head_len)).ce()
    }

    /// Batched full-attention (GQA) for a prompt chunk. `x` is `(k, hidden)`.
    /// K/V rows are written to the cache before attention; the chunk's
    /// positions attend to the whole prefix `[0, start_pos + k)` with a
    /// causal mask over the chunk.
    fn forward_full_attn_batch(
        &mut self,
        layer: usize,
        x: &Tensor,
        state_idx: usize,
        positions: &ChunkPositions<'_>,
        tile: Option<usize>,
        prefer_flash: bool,
    ) -> Result<Tensor, String> {
        let start_pos = positions.start;
        let indexed = positions.indexed.and_then(|data| data.attention.as_ref());
        let w = &self.weights;
        let cfg = &w.cfg;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let kv = nkv * hd;
        let k = x.dim(0).ce()?;
        let half = cfg.rope_half;
        let xn = w.rms_norm_with(
            x,
            &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
        )?;
        let qp =
            w.linear_batch_with_tile(&format!("layers.{}.self_attn.q_proj", layer), &xn, tile)?;
        let kp =
            w.linear_batch_with_tile(&format!("layers.{}.self_attn.k_proj", layer), &xn, tile)?;
        let vp =
            w.linear_batch_with_tile(&format!("layers.{}.self_attn.v_proj", layer), &xn, tile)?;
        if qp.dim(1).ce()? != 2 * nh * hd || kp.dim(1).ce()? != kv || vp.dim(1).ce()? != kv {
            return Err(format!(
                "layer {}: q/k/v projection sizes are {}/{}/{} (expected {}/{}/{})",
                layer,
                qp.dim(1).ce()?,
                kp.dim(1).ce()?,
                vp.dim(1).ce()?,
                2 * nh * hd,
                kv,
                kv
            ));
        }
        // Per head the projection is [query(hd) | gate(hd)], i.e. (nh, hd*2).
        let qp2 = qp.reshape((k, nh, hd * 2)).ce()?;
        let q = qp2.narrow(2, 0, hd).ce()?;
        let gate = qp2.narrow(2, hd, hd).ce()?;
        let qn_w = w.norm1(&format!("layers.{}.self_attn.q_norm.weight", layer))?;
        let kn_w = w.norm1(&format!("layers.{}.self_attn.k_norm.weight", layer))?;
        let qn = w
            .rms_norm_with(&q.reshape((k * nh, hd)).ce()?, &qn_w)?
            .reshape((k, nh, hd))
            .ce()?;
        let kn = w
            .rms_norm_with(&kp.reshape((k * nkv, hd)).ce()?, &kn_w)?
            .reshape((k, nkv, hd))
            .ce()?;

        // RoPE with per-position tables (only the first 2*half dims rotate).
        let mut q_rot = qn.reshape((k, nh * hd)).ce()?;
        let mut k_rot = kn.reshape((k, kv)).ce()?;
        if half > 0 {
            let (cos, sin) = if let Some(rows) = positions.rows {
                (
                    w.rope_cos.index_select(rows, 0).ce()?,
                    w.rope_sin.index_select(rows, 0).ce()?,
                )
            } else {
                (
                    w.rope_cos.narrow(0, start_pos, k).ce()?,
                    w.rope_sin.narrow(0, start_pos, k).ce()?,
                )
            };
            q_rot = self.rope_batched(&qn, &cos, &sin, hd, half)?;
            k_rot = self.rope_batched(&kn, &cos, &sin, hd, half)?;
        }

        let k_fp16 = k_rot.to_dtype(DType::F16).ce()?;
        let v_fp16 = vp.to_dtype(DType::F16).ce()?;
        Self::write_attention_span(
            &mut self.state,
            state_idx,
            start_pos,
            &k_fp16,
            &v_fp16,
            indexed.map(|data| &data.kv_rows),
        )?;

        let tlen = indexed.map_or(start_pos + k, |data| data.extent);
        let (kc, vc) = self.state.attention_kv(state_idx, tlen)?;
        let kmat = kc.reshape((tlen, nkv, hd)).ce()?;
        let vmat = vc.reshape((tlen, nkv, hd)).ce()?;
        let mask = indexed.map_or(attention::Mask::CausalSuffix, |data| {
            attention::Mask::Additive(&data.mask)
        });
        let out = attention::sdpa(
            &q_rot.reshape((k, nh, hd)).ce()?,
            &kmat,
            &vmat,
            mask,
            1.0 / (hd as f64).sqrt(),
            prefer_flash,
        )?
        .reshape((k, nh * hd))
        .ce()?;
        let gate_f = gate.reshape((k, nh * hd)).ce()?;
        let out = crate::fused::sigmoid_gate(&out, &gate_f)?;
        let y =
            w.linear_batch_with_tile(&format!("layers.{}.self_attn.o_proj", layer), &out, tile)?;
        if y.dim(0).ce()? != k || y.dim(1).ce()? != cfg.hidden_size {
            return Err(format!("layer {}: unexpected o_proj shape", layer));
        }
        Ok(y)
    }

    /// Batched Gated DeltaNet linear-attention layer. The conv is vectorized;
    /// the CUDA FLA prefill scan replaces the per-position recurrence only
    /// when the call does not need speculative rollback checkpoints.
    fn forward_linear_attn_batch(
        &mut self,
        layer: usize,
        x: &Tensor,
        state_idx: usize,
        checkpoints: Option<&mut Vec<VerificationLayer>>,
        indexed: Option<&IndexedVerification>,
        tile: Option<usize>,
    ) -> Result<Tensor, String> {
        let profile_subdetail = checkpoints.is_some()
            && self.mtp_profile.is_some()
            && matches!(
                std::env::var("EXLLAMA_MTP_PROFILE_DETAIL").as_deref(),
                Ok("2" | "3")
            );
        #[cfg(feature = "gpu-cuda")]
        let profile_core = profile_subdetail
            && std::env::var("EXLLAMA_MTP_PROFILE_DETAIL").as_deref() == Ok("3")
            && self
                .mtp_profile
                .as_ref()
                .is_some_and(|p| p.events.is_some());
        let detail_start = if profile_subdetail {
            self.mtp_profile_start()?
        } else {
            None
        };
        let weights = Arc::clone(&self.weights);
        let w = &weights;
        let cfg = &w.cfg;
        let eps = cfg.rms_norm_eps;
        let k = x.dim(0).ce()?;
        let kd = cfg.linear_key_head_dim;
        let vd = cfg.linear_value_head_dim;
        let nkh = cfg.linear_num_key_heads;
        let nvh = cfg.linear_num_value_heads;
        let key_dim = kd * nkh;
        let val_dim = vd * nvh;
        let conv_dim = key_dim * 2 + val_dim;
        let kernel = cfg.linear_conv_kernel_dim;
        let hist = kernel - 1;
        let xn = w.rms_norm_with(
            x,
            &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
        )?;
        let qkv = w.linear_batch_with_tile(
            &format!("layers.{}.linear_attn.in_proj_qkv", layer),
            &xn,
            tile,
        )?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        if layer == 0 {
            trace_first_row(&mut self.layer_trace, "layer 0 qkv input", &xn)?;
            trace_first_row(&mut self.layer_trace, "layer 0 qkv output", &qkv)?;
        }
        let z = w.linear_batch_with_tile(
            &format!("layers.{}.linear_attn.in_proj_z", layer),
            &xn,
            tile,
        )?;
        let b = w.linear_batch_with_tile(
            &format!("layers.{}.linear_attn.in_proj_b", layer),
            &xn,
            tile,
        )?;
        let a = w.linear_batch_with_tile(
            &format!("layers.{}.linear_attn.in_proj_a", layer),
            &xn,
            tile,
        )?;
        if profile_subdetail {
            self.mtp_profile_end(MtpPhase::VerifyGdnInput, detail_start)?;
        }
        let detail_start = if profile_subdetail {
            self.mtp_profile_start()?
        } else {
            None
        };
        #[cfg(feature = "gpu-cuda")]
        let mark_core =
            || -> Result<Option<candle_core::cuda_backend::cudarc::driver::CudaEvent>, String> {
                if !profile_core {
                    return Ok(None);
                }
                use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
                Ok(Some(
                    w.device
                        .as_cuda_device()
                        .ce()?
                        .cuda_stream()
                        .record_event(Some(CU_EVENT_DEFAULT))
                        .map_err(|e| e.to_string())?,
                ))
            };
        #[cfg(feature = "gpu-cuda")]
        let prep_start = mark_core()?;
        if qkv.dim(1).ce()? != conv_dim || z.dim(1).ce()? != val_dim {
            return Err(format!(
                "layer {}: unexpected qkv/z projection shapes",
                layer
            ));
        }
        // Per-position gates for the whole chunk: (k, nvh).
        let alog = w.vec(&format!("layers.{}.linear_attn.A_log", layer))?;
        let dtbias = w.vec(&format!("layers.{}.linear_attn.dt_bias", layer))?;
        if a.dim(1).ce()? != nvh
            || b.dim(1).ce()? != nvh
            || alog.elem_count() != nvh
            || dtbias.elem_count() != nvh
        {
            return Err(format!(
                "layer {}: in_proj_a/b, A_log, dt_bias must each have {} rows (got {}/{}/{}/{})",
                layer,
                nvh,
                a.dim(1).ce()?,
                b.dim(1).ce()?,
                alog.elem_count(),
                dtbias.elem_count()
            ));
        }
        let cw = w
            .vec(&format!("layers.{}.linear_attn.conv1d.weight", layer))?
            .reshape((conv_dim, kernel))
            .ce()?;

        let (conv, conv_pos, sstate) = &mut self.state.linear[state_idx];
        let pos_snapshot = *conv_pos;
        let compact = sstate.dtype() == DType::F16;
        if compact && indexed.is_some() {
            return Err("compact recurrent state does not support indexed target graphs".into());
        }
        let qkv = if compact {
            qkv.to_dtype(DType::BF16).ce()?
        } else {
            qkv
        };
        let ring = indexed.and_then(|data| data.rings.get(&pos_snapshot));
        // Build the sequence [hist rows (oldest -> newest) | qkv rows].
        let seq = if let Some(ring) = ring {
            let prior = conv.index_select(&ring.read, 0).ce()?;
            Tensor::cat(&[prior, qkv], 0).ce()?
        } else {
            let mut parts: Vec<Tensor> = Vec::with_capacity(hist + 1);
            for j in 0..hist {
                let row = conv.narrow(0, (pos_snapshot + j) % hist, 1).ce()?;
                parts.push(row);
            }
            parts.push(qkv);
            Tensor::cat(&parts, 0).ce()?
        };
        // Window for chunk position t: seq[t .. t + kernel]. Compact
        // convolution consumes BF16 operands but accumulates in FP32.
        let work_seq = if compact {
            seq.to_dtype(DType::F32).ce()?
        } else {
            seq.clone()
        };
        let cw = if compact {
            cw.to_dtype(DType::BF16).ce()?.to_dtype(DType::F32).ce()?
        } else {
            cw
        };
        let mut conv_out = work_seq
            .narrow(0, 0, k)
            .ce()?
            .broadcast_mul(&cw.narrow(1, 0, 1).ce()?.reshape((1, conv_dim)).ce()?)
            .ce()?;
        for j in 1..kernel {
            conv_out = conv_out
                .add(
                    &work_seq
                        .narrow(0, j, k)
                        .ce()?
                        .broadcast_mul(&cw.narrow(1, j, 1).ce()?.reshape((1, conv_dim)).ce()?)
                        .ce()?,
                )
                .ce()?;
        }
        let conv_out = conv_out.silu().ce()?;
        let conv_out = if compact {
            conv_out
                .to_dtype(DType::BF16)
                .ce()?
                .to_dtype(DType::F32)
                .ce()?
        } else {
            conv_out
        };

        // Gates for the whole chunk, kept as (k, nvh) rows.
        let ab = a.broadcast_add(dtbias).ce()?;
        let softplus = ab
            .clamp(0.0, f64::INFINITY)
            .ce()?
            .add(
                &ab.abs()
                    .ce()?
                    .neg()
                    .ce()?
                    .exp()
                    .ce()?
                    .affine(1.0, 1.0)
                    .ce()?
                    .log()
                    .ce()?,
            )
            .ce()?;
        let g_all = alog.exp().ce()?.neg().ce()?.broadcast_mul(&softplus).ce()?;
        let beta_all = b
            .neg()
            .ce()?
            .exp()
            .ce()?
            .affine(1.0, 1.0)
            .ce()?
            .recip()
            .ce()?;

        let q_all = conv_out.narrow(1, 0, key_dim).ce()?.contiguous().ce()?;
        let k_all = conv_out
            .narrow(1, key_dim, key_dim)
            .ce()?
            .contiguous()
            .ce()?;
        let v_all = conv_out
            .narrow(1, 2 * key_dim, val_dim)
            .ce()?
            .contiguous()
            .ce()?;

        #[cfg(all(test, feature = "gpu-cuda"))]
        if checkpoints.is_some()
            && std::env::var("MATCHED_GDN_REAL_CAPTURE").as_deref() == Ok("1")
            && matches!(layer, 0 | 32 | 60)
        {
            gdn_scan::compare_real_prototype(layer, sstate, &conv_out, &g_all, &beta_all, nkh, nvh)
                .ce()?;
        }

        // As upstream does for chunked prefill, widen this layer's state
        // once and keep it FP32 until the entire pass has finished.
        let mut work_state = sstate.clone();
        // The FLA scan takes and returns independent states. Pick and launch
        // it before committing the convolution history for this layer.
        #[cfg(feature = "gpu-cuda")]
        let scanned = if let Some(bundle) = self.fla_prefill.filter(|_| {
            k >= fla::MIN_ROWS && checkpoints.is_none() && indexed.is_none() && tile.is_none()
        }) {
            let work = work_state.to_dtype(DType::F32).ce()?;
            let result =
                fla::prefill(bundle, &q_all, &k_all, &v_all, &g_all, &beta_all, &work).ce()?;
            static FIRST_FLA: std::sync::Once = std::sync::Once::new();
            FIRST_FLA.call_once(|| {
                eprintln!(
                    "[gpu] Flash Linear Attention prefill active ({nkh} key/{nvh} value heads)"
                );
            });
            Some(result)
        } else if compact && checkpoints.is_none() {
            // Short prefill chunks use upstream's recurrent scan: keep the
            // state in FP32 registers across rows and round only on commit.
            gdn_scan::scan(sstate, &conv_out, &g_all, &beta_all, nkh, nvh)
                .ce()?
                .map(|(state, output)| (output, state))
        } else {
            None
        };
        #[cfg(not(feature = "gpu-cuda"))]
        let scanned: Option<(Tensor, Tensor)> = None;

        // The conv state: the trailing `hist` rows of seq are the new window.
        let new_pos = (pos_snapshot + k) % hist;
        let window = seq.narrow(0, k, hist).ce()?.contiguous().ce()?;
        if compact {
            // Rotate the logical window back to physical ring order.
            *conv = rotate_conv_window(&window, new_pos)?;
        } else if let Some(ring) = ring {
            conv.scatter_set(&ring.write, &window, 0).ce()?;
        } else {
            for j in 0..hist {
                let slot = (new_pos + j) % hist;
                let row = window.narrow(0, j, 1).ce()?.contiguous().ce()?;
                crate::fused::write_conv_row(conv, &row, slot)?;
            }
        }
        *conv_pos = new_pos;
        #[cfg(feature = "gpu-cuda")]
        let prep_end = mark_core()?;
        #[cfg(feature = "gpu-cuda")]
        let recur_start = mark_core()?;

        let o_all = if let Some((output, final_state)) = scanned {
            work_state = final_state;
            output
        } else {
            work_state = work_state.to_dtype(DType::F32).ce()?;
            // Per-position recurrence also retains exact per-token rollback updates.
            let mut o_parts: Vec<Tensor> = Vec::with_capacity(k);
            let initial_state = checkpoints.is_some().then(|| sstate.clone());
            let mut updates = Vec::new();
            #[cfg(test)]
            let mut oracle_state = None;
            for i in 0..k {
                let q_i = q_all
                    .narrow(0, i, 1)
                    .ce()?
                    .squeeze(0)
                    .ce()?
                    .contiguous()
                    .ce()?;
                let k_i = k_all
                    .narrow(0, i, 1)
                    .ce()?
                    .squeeze(0)
                    .ce()?
                    .contiguous()
                    .ce()?;
                let v_i = v_all
                    .narrow(0, i, 1)
                    .ce()?
                    .squeeze(0)
                    .ce()?
                    .contiguous()
                    .ce()?;
                let g_i = g_all
                    .narrow(0, i, 1)
                    .ce()?
                    .squeeze(0)
                    .ce()?
                    .contiguous()
                    .ce()?;
                let beta_i = beta_all
                    .narrow(0, i, 1)
                    .ce()?
                    .squeeze(0)
                    .ce()?
                    .contiguous()
                    .ce()?;
                let (new_state, o_i, update) = deltanet_step_with_update(
                    &work_state,
                    &q_i,
                    &k_i,
                    &v_i,
                    &g_i,
                    &beta_i,
                    nkh,
                    nvh,
                    kd,
                    vd,
                )?;
                if initial_state.is_some() {
                    updates.push(update);
                    #[cfg(test)]
                    if self.verification_oracle_prefix == Some(i + 1) {
                        oracle_state = Some(new_state.clone());
                    }
                }
                work_state = new_state;
                o_parts.push(o_i);
            }
            if let (Some(checkpoints), Some(initial_state)) = (checkpoints, initial_state) {
                checkpoints.push(VerificationLayer {
                    conv_sequence: seq,
                    conv_start: pos_snapshot,
                    initial_state,
                    updates,
                    #[cfg(test)]
                    oracle_state,
                });
            }
            Tensor::cat(&o_parts, 0).ce()?.reshape((k, nvh, vd)).ce()?
        };

        *sstate = if compact {
            work_state.to_dtype(DType::F16).ce()?
        } else {
            work_state
        };
        #[cfg(feature = "gpu-cuda")]
        if profile_core {
            let recur_end = mark_core()?.expect("core profiling enabled");
            let events = self
                .mtp_profile
                .as_mut()
                .expect("profile enabled")
                .events
                .as_mut()
                .expect("events enabled");
            events.push((
                MtpPhase::VerifyGdnPrep,
                prep_start.expect("core profiling enabled"),
                prep_end.expect("core profiling enabled"),
            ));
            events.push((
                MtpPhase::VerifyGdnRecur,
                recur_start.expect("core profiling enabled"),
                recur_end,
            ));
        }
        if profile_subdetail {
            self.mtp_profile_end(MtpPhase::VerifyGdnCore, detail_start)?;
        }
        let detail_start = if profile_subdetail {
            self.mtp_profile_start()?
        } else {
            None
        };

        // Gated norm + output projection (per position).
        let norm_w2 = w.vec(&format!("layers.{}.linear_attn.norm.weight", layer))?;
        if norm_w2.elem_count() != vd || z.dim(1).ce()? != val_dim {
            return Err(format!(
                "layer {}: norm.weight has {} elements (expected {}) and in_proj_z has {} (expected {})",
                layer,
                norm_w2.elem_count(),
                vd,
                z.dim(1).ce()?,
                val_dim
            ));
        }
        let nw = norm_w2.reshape((1, vd)).ce()?;
        let o2 = o_all.reshape((k * nvh, vd)).ce()?;
        let z2 = z.reshape((k * nvh, vd)).ce()?;
        let o_norm = crate::fused::gated_norm(&o2, &nw, &z2, eps)?
            .reshape((k, val_dim))
            .ce()?;
        let y = w.linear_batch_with_tile(
            &format!("layers.{}.linear_attn.out_proj", layer),
            &o_norm,
            tile,
        )?;
        if profile_subdetail {
            self.mtp_profile_end(MtpPhase::VerifyGdnOutput, detail_start)?;
        }
        if y.dim(0).ce()? != k || y.dim(1).ce()? != cfg.hidden_size {
            return Err(format!("layer {}: unexpected out_proj shape", layer));
        }
        Ok(y)
    }

    fn forward_token(&mut self, token: u32, need_logits: bool) -> Result<Option<Tensor>, String> {
        let weights = Arc::clone(&self.weights);
        let w = weights.as_ref();
        let cfg = &w.cfg;
        let pos = self.state.position;
        if pos >= cfg.context_size {
            return Err("context size exceeded".to_string());
        }
        // Image rows replace the token embedding and carry their own rotary
        // phases; text rows use the regular RoPE table at their text position.
        let image = self.visual_prompt.as_ref().and_then(|p| p.image(pos));
        let (mut x, rope_pos, vision_rope) = if let Some((emb, cos, sin)) = image {
            let phases = if cos.is_empty() {
                None
            } else {
                Some((
                    Tensor::from_slice(cos, (1, cos.len()), &w.device).ce()?,
                    Tensor::from_slice(sin, (1, sin.len()), &w.device).ce()?,
                ))
            };
            (
                Tensor::from_slice(emb, emb.len(), &w.device).ce()?,
                pos,
                phases,
            )
        } else {
            let rotary = self
                .visual_prompt
                .as_ref()
                .map_or(pos, |p| p.text_position(pos));
            (w.embedding(token, self.activation_dtype)?, rotary, None)
        };
        // Deepstack taps: image rows add their per-layer vectors to the
        // residual after the first layers (upstream's DeepstackEmbed).
        let taps: Vec<Tensor> = self
            .visual_prompt
            .as_ref()
            .and_then(|p| p.image_deepstack(pos))
            .map(|rows| {
                rows.iter()
                    .map(|t| Tensor::from_slice(t, t.len(), &w.device).ce())
                    .collect::<Result<Vec<_>, String>>()
            })
            .transpose()?
            .unwrap_or_default();
        #[cfg(all(test, feature = "gpu-cuda"))]
        trace_first_row(&mut self.layer_trace, "embedding", &x)?;
        if self.mtp_layers != 0 {
            let time = self.mtp_profile_start()?;
            let previous = self.state.mtp_hidden.clone();
            self.commit_mtp_kv(previous.as_ref(), &x, (rope_pos, vision_rope.as_ref()))?;
            self.mtp_profile_end(MtpPhase::CommitDraft, time)?;
        }
        let time = self.mtp_profile_start()?;
        let mut full_idx = 0usize;
        for i in 0..cfg.num_layers {
            #[cfg(all(test, feature = "gpu-cuda"))]
            let profile_start = self.decode_profile_start_for_test()?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            let event_start = self.decode_event_start_for_test()?;
            let (attn, next_full) = if w.is_full(i) {
                (
                    self.forward_full_attn(
                        &format!("layers.{i}"),
                        &x,
                        full_idx,
                        (rope_pos, vision_rope.as_ref()),
                    )?,
                    full_idx + 1,
                )
            } else {
                (self.forward_linear_attn(i, &x)?, full_idx)
            };
            full_idx = next_full;
            #[cfg(all(test, feature = "gpu-cuda"))]
            self.decode_profile_end_for_test(usize::from(w.is_full(i)), profile_start)?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            self.decode_event_end_for_test(usize::from(w.is_full(i)), event_start)?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            let profile_start = self.decode_profile_start_for_test()?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            let event_start = self.decode_event_start_for_test()?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            if i == 0 {
                trace_first_row(&mut self.layer_trace, "layer 0 attention output", &attn)?;
            }
            #[cfg(all(test, feature = "gpu-cuda"))]
            if i != 0 && i == self.trace_stage_layer {
                trace_first_row(&mut self.layer_trace, "selected attention output", &attn)?;
            }
            x = x.add(&attn).ce()?;
            let xn = w.rms_norm_with(
                &x,
                &w.norm1(&format!("layers.{}.post_attention_layernorm.weight", i))?,
            )?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            if i == 0 {
                trace_first_row(&mut self.layer_trace, "layer 0 mlp input", &xn)?;
            }
            #[cfg(all(test, feature = "gpu-cuda"))]
            let event = self.decode_event_start_for_test()?;
            let (gate, up) = w.linear_gate_up(
                &format!("layers.{}.mlp.gate_proj", i),
                &format!("layers.{}.mlp.up_proj", i),
                &xn,
            )?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            self.decode_event_end_for_test(9, event)?;
            let act = gate.silu().ce()?.mul(&up).ce()?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            let event = self.decode_event_start_for_test()?;
            let mlp = w.linear(&format!("layers.{}.mlp.down_proj", i), &act)?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            self.decode_event_end_for_test(10, event)?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            if i == 0 {
                trace_first_row(&mut self.layer_trace, "layer 0 mlp output", &mlp)?;
            }
            #[cfg(all(test, feature = "gpu-cuda"))]
            if i != 0 && i == self.trace_stage_layer {
                trace_first_row(&mut self.layer_trace, "selected mlp output", &mlp)?;
            }
            x = x.add(&mlp).ce()?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            self.decode_profile_end_for_test(2, profile_start)?;
            #[cfg(all(test, feature = "gpu-cuda"))]
            self.decode_event_end_for_test(2, event_start)?;
            if let Some(tap) = taps.get(i) {
                let tap = tap.to_dtype(x.dtype()).ce()?;
                x = x.add(&tap).ce()?;
            }
            #[cfg(all(test, feature = "gpu-cuda"))]
            if self
                .layer_injection
                .as_ref()
                .is_some_and(|(layer, _)| *layer == i)
            {
                let (_, replacement) = self.layer_injection.take().expect("checked injection");
                x = replacement.to_dtype(x.dtype()).ce()?;
            }
            #[cfg(all(test, feature = "gpu-cuda"))]
            trace_first_row(&mut self.layer_trace, "block output", &x)?;
        }
        self.state.position += 1;
        if !need_logits && self.mtp_layers == 0 {
            return Ok(None);
        }
        let xf = w.rms_norm_with(&x, &w.norm1("norm.weight")?)?;
        if self.mtp_layers != 0 {
            self.state.mtp_hidden = Some(xf.clone());
        }
        self.mtp_profile_end(MtpPhase::EagerLayers, time)?;
        if !need_logits {
            return Ok(None);
        }
        let time = self.mtp_profile_start()?;
        #[cfg(all(test, feature = "gpu-cuda"))]
        if let Some(inputs) = &mut self.lm_head_inputs {
            inputs.push(xf.clone());
        }
        let logits = w.linear("lm_head.weight", &xf)?.to_dtype(DType::F32).ce()?;
        if logits.dim(0).ce()? != cfg.vocab_size {
            return Err(format!(
                "lm_head produced {} logits, expected {}",
                logits.dim(0).ce()?,
                cfg.vocab_size
            ));
        }
        self.mtp_profile_end(MtpPhase::EagerLmHead, time)?;
        Ok(Some(logits))
    }
}

/// Host-side inverse-CDF draw over an already-computed weight vector. Kept
/// off device because candle 0.11's `Tensor::cumsum` materializes an
/// `(n, n)` upper-triangular matrix — ~246 GB at `vocab = 248320`.
fn inverse_cdf(weights: &[f32], u: f32) -> u32 {
    let total: f64 = weights.iter().map(|&v| v as f64).sum();
    let target = (u as f64) * total;
    let mut cum = 0.0f64;
    for (i, &v) in weights.iter().enumerate() {
        cum += v as f64;
        if cum >= target {
            return i as u32;
        }
    }
    weights.len().saturating_sub(1) as u32
}

impl GpuRunner {
    /// Sample from the logits produced by the last `forward_logits` call.
    /// Greedy stays on device. Unfiltered stochastic sampling computes
    /// weights on device and uses the CUDA CDF walk when available. Filtered
    /// sampling uses CUDA radix selection or the shared host sampling core.
    /// `u` is a host-provided uniform in `[0, 1)` from the request RNG.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample(
        &self,
        spec: &SampleSpec,
        history: &[u32],
        u: f32,
    ) -> Result<DeviceSample, String> {
        let dev = &self.weights.device;
        let vocab = self.weights.cfg.vocab_size;
        let logits = self
            .state
            .logits
            .as_ref()
            .ok_or_else(|| "device sample called before any forward".to_string())?;
        if logits.elem_count() != vocab {
            return Err(format!(
                "device sample: logits have {} elements, expected vocab {}",
                logits.elem_count(),
                vocab
            ));
        }
        let to_i64 = |ids: &[u32]| -> Vec<i64> { ids.iter().map(|&t| t as i64).collect() };
        // The host `prepare_logits` silently ignores ids outside the vocab;
        // device `scatter` would not, so filter them to the same behavior.
        let history: Vec<u32> = history
            .iter()
            .copied()
            .filter(|&t| (t as usize) < vocab)
            .collect();
        let logit_bias: Vec<(u32, f32)> = spec
            .logit_bias
            .iter()
            .copied()
            .filter(|(id, _)| (*id as usize) < vocab)
            .collect();
        // Small device scalar reused by the top-n logprob loop.
        let neg_inf = Tensor::from_slice(&[f32::NEG_INFINITY], (1,), dev).ce()?;

        // ---- logit processors (mirrors engine::prepare_logits) ----
        let need_penalty = (spec.repetition_penalty > 0.0 && spec.repetition_penalty != 1.0)
            || spec.presence_penalty != 0.0
            || spec.frequency_penalty != 0.0;
        let mut p = logits.clone();
        if (need_penalty && !history.is_empty()) || !logit_bias.is_empty() {
            let zero =
                || -> Result<Tensor, String> { Tensor::zeros((vocab,), DType::F32, dev).ce() };
            if need_penalty && !history.is_empty() {
                let idx = Tensor::from_slice(&to_i64(&history), (history.len(),), dev).ce()?;
                let ones = Tensor::ones((history.len(),), DType::F32, dev).ce()?;
                let seen = zero()?.scatter(&idx, &ones, 0).ce()?;
                if spec.repetition_penalty > 0.0 && spec.repetition_penalty != 1.0 {
                    let rep = spec.repetition_penalty;
                    // f = positive ? 1/rep : rep, applied only where seen.
                    let pos = logits.gt(0.0).ce()?.to_dtype(DType::F32).ce()?;
                    let neg = pos.affine(-1.0, 1.0).ce()?;
                    let f = pos
                        .affine((1.0 / rep) as f64, 0.0)
                        .ce()?
                        .broadcast_add(&neg.affine(rep as f64, 0.0).ce()?)
                        .ce()?;
                    // f - 1 (affine is self*scale + shift: use 1/-1 here,
                    // affine(-1, 1) would give 1 - f and invert the penalty).
                    let mult = f
                        .affine(1.0, -1.0)
                        .ce()?
                        .broadcast_mul(&seen)
                        .ce()?
                        .affine(1.0, 1.0)
                        .ce()?;
                    p = p.broadcast_mul(&mult).ce()?;
                }
                if spec.presence_penalty != 0.0 || spec.frequency_penalty != 0.0 {
                    let ones = Tensor::ones((history.len(),), DType::F32, dev).ce()?;
                    let counts = zero()?.scatter_add(&idx, &ones, 0).ce()?;
                    let add = seen.affine(-spec.presence_penalty as f64, 0.0).ce()?;
                    let add = if spec.frequency_penalty != 0.0 {
                        add.broadcast_sub(&counts.affine(spec.frequency_penalty as f64, 0.0).ce()?)
                            .ce()?
                    } else {
                        add
                    };
                    p = p.broadcast_add(&add).ce()?;
                }
            }
            if !logit_bias.is_empty() {
                let ids: Vec<u32> = logit_bias.iter().map(|&(id, _)| id).collect();
                let vals: Vec<f32> = logit_bias.iter().map(|&(_, b)| b).collect();
                let idx = Tensor::from_slice(&to_i64(&ids), (ids.len(),), dev).ce()?;
                let b = Tensor::from_slice(&vals, (vals.len(),), dev).ce()?;
                let bias = zero()?.scatter(&idx, &b, 0).ce()?;
                p = p.broadcast_add(&bias).ce()?;
            }
        }

        // logprob(v) = v - max - ln(sum(exp(v - max))), over the *adjusted*
        // distribution before temperature / top-k / top-p (vLLM convention).
        let max_p = p.max(0).ce()?;
        let sum_p = p.broadcast_sub(&max_p).ce()?.exp().ce()?.sum(0).ce()?;
        let lognorm = sum_p.log().ce()?.broadcast_add(&max_p).ce()?;

        // Top logprobs: repeated argmax on device (candle 0.11 has no topk).
        // Each pass masks the previously selected logit to -inf.
        let mut top_ids: Vec<Tensor> = Vec::new();
        let mut top_vals: Vec<Tensor> = Vec::new();
        if spec.top_n > 0 {
            let mut masked = p.clone();
            for _ in 0..spec.top_n.min(vocab) {
                let id = masked
                    .argmax(0)
                    .ce()?
                    .to_dtype(DType::I64)
                    .ce()?
                    .reshape((1,))
                    .ce()?;
                let val = masked.gather(&id, 0).ce()?;
                masked = masked.scatter(&id, &neg_inf, 0).ce()?;
                top_ids.push(id);
                top_vals.push(val);
            }
        }

        // ---- sampling transforms ----
        let temp = spec.temperature;
        let token_id = if temp <= 0.0 {
            p.argmax(0).ce()?.to_dtype(DType::I64).ce()?
        } else if spec.top_p >= 1.0 && (spec.top_k == 0 || spec.top_k >= vocab) {
            // Preserve the existing device softmax. CUDA can usually return
            // just the token; ambiguous CDF boundaries use the host walk.
            let scores = p.affine((1.0 / temp) as f64, 0.0).ce()?;
            let smax = scores.max(0).ce()?;
            let w = scores.broadcast_sub(&smax).ce()?.exp().ce()?;
            let token = if let Some(id) = topk::unfiltered_cdf(&w, u) {
                id
            } else {
                inverse_cdf(&w.to_vec1::<f32>().ce()?, u)
            };
            Tensor::from_slice(&[token as i64], (1,), dev)
                .ce()?
                .squeeze(0)
                .ce()?
        } else {
            // G1.3a: the device radix-select path filters on device (exact
            // MSD radix over monotone keys, compaction into a small pairs
            // buffer) and finalizes through the shared deterministic core;
            // the vocab-sized D2H copy only happens on fallback. Kernel
            // unavailability, an invalid rank or a tie overflow fall back
            // to the G1.2 full-copy path.
            #[cfg(feature = "gpu-cuda")]
            let radix = if dev.is_cuda() && spec.top_k > 0 && spec.top_k < vocab {
                crate::gpu::topk::radix_select_device(&p, spec.top_k)
            } else {
                None
            };
            #[cfg(not(feature = "gpu-cuda"))]
            let radix: Option<Vec<(u32, f32)>> = None;
            let token = match radix {
                Some(cands) => crate::engine::sample_candidates(
                    &cands,
                    temp,
                    spec.top_k,
                    spec.top_p as f64,
                    u as f64,
                ),
                None => {
                    // Filtered sampling fallback (G1.2): the shared
                    // CPU-sampler core over a vocab-sized copy of the
                    // adjusted logits. candle 0.11 has no topk/sort, and
                    // its `cumsum` materializes an (n, n) matrix (~246 GB
                    // at the real vocab), so the host copy keeps selection
                    // out of the launch path.
                    let adjusted = p.to_vec1::<f32>().ce()?;
                    crate::engine::sample_adjusted(
                        &adjusted,
                        temp,
                        spec.top_k,
                        spec.top_p as f64,
                        u as f64,
                    )
                }
            };
            Tensor::from_slice(&[token as i64], (1,), dev)
                .ce()?
                .squeeze(0)
                .ce()?
        };
        let token1 = token_id.reshape((1,)).ce()?;
        let chosen = p.gather(&token1, 0).ce()?;
        let lp = chosen.broadcast_sub(&lognorm).ce()?;

        // One small host transfer: token id, its logprob, and top pairs.
        let mut parts = vec![
            token_id.to_dtype(DType::F32).ce()?.reshape((1,)).ce()?,
            lp.reshape((1,)).ce()?,
        ];
        for (id, value) in top_ids.iter().zip(&top_vals) {
            parts.push(id.to_dtype(DType::F32).ce()?.reshape((1,)).ce()?);
            parts.push(value.broadcast_sub(&lognorm).ce()?.reshape((1,)).ce()?);
        }
        let out = Tensor::cat(&parts, 0).ce()?.to_vec1::<f32>().ce()?;
        let token = out[0] as u32;
        let logprob = out[1];
        if !logprob.is_finite() {
            return Err(format!(
                "non-finite device sampling logprob at position {}",
                self.state.position
            ));
        }
        let top = (2..out.len())
            .step_by(2)
            .map(|i| (out[i] as u32, out[i + 1]))
            .collect();
        Ok(DeviceSample {
            token,
            logprob,
            top,
        })
    }
}

/// Map a layer number to its index in the linear-attention state list.
pub(crate) fn layer_idx(w: &GpuWeights, layer: usize, _is_full: bool) -> usize {
    (0..layer).filter(|&i| !w.is_full(i)).count()
}

/// Fold both 128-block Hadamards into an EXL3 W_hat *at load time*, so each
/// decode step needs one GEMV instead of two Hadamard GEMMs plus the W_hat GEMV.
///
/// `w` is W_hat `(n, k)` F16, `h128` the normalized Sylvester H128 F32. Returns
/// `B = H_n @ W_hat @ H_k`, also `(n, k)` F16. `H_n` is applied to each 128-row
/// block and `H_k` to each 128-column block (both H matrices are symmetric and
/// orthogonal). `(n, k)` is preserved — transposing it silently breaks every
/// non-square quantized linear with an opaque `matmul` dimension error.
#[cfg(test)]
pub(crate) fn fold_hadamards(w: &Tensor, h128: &Tensor) -> Result<Tensor, String> {
    // W_hat is stored (n, k): output features first, input features second.
    let n = w.dim(0).ce()?;
    let k = w.dim(1).ce()?;
    if n == 0 || k == 0 || !n.is_multiple_of(128) || !k.is_multiple_of(128) {
        return Err(format!(
            "W_hat dims {}x{} must both be non-zero multiples of 128",
            n, k
        ));
    }
    let h = h128.to_dtype(DType::F16).ce()?;
    // Left H_n: H @ block for each 128-row block of W_hat -> (n, k).
    let nb = n / 128;
    let rows = matmul_c(&h.repeat((nb, 1, 1)).ce()?, &w.reshape((nb, 128, k)).ce()?)?
        .reshape((n, k))
        .ce()?;
    // Right H_k: block @ H^T for each 128-column block -> (n, k).
    // H is symmetric, so block @ H^T == H @ block.
    let kb = k / 128;
    let cols = matmul_c(&rows.reshape((n * kb, 128)).ce()?, &h.t().ce()?)?
        .reshape((n, k))
        .ce()?;
    Ok(cols)
}

/// Batched GQA with a per-head output gate. `kc`/`vc` are `(context, nkv*hd)`
/// fp16 caches, `q`/`gate` are `(nh*hd,)` fp32. Returns the `(nh*hd,)` fp32
/// attention output in head-major order.
///
/// Grouping the heads into `(nkv, groups, hd)` replaces the old per-query-head
/// loop (~16 tiny kernels per head, per layer, per token) with a handful of
/// batched matmuls. The math is identical to that loop;
/// `gqa_batched_matches_per_head` pins it against a literal transcription of
/// the old implementation.
fn gqa_attention(
    kc: &Tensor,
    vc: &Tensor,
    q: &Tensor,
    gate: &Tensor,
    nh: usize,
    nkv: usize,
    hd: usize,
) -> Result<Tensor, String> {
    let scale = 1.0 / (hd as f32).sqrt();
    let groups = nh / nkv;
    let dtype = q.dtype();
    let tlen = kc.dim(0).ce()?;
    let kmat = kc.reshape((tlen, nkv, hd)).ce()?.to_dtype(dtype).ce()?;
    let vmat = vc.reshape((tlen, nkv, hd)).ce()?.to_dtype(dtype).ce()?;
    let qg = q.reshape((nkv, groups, hd)).ce()?;
    let gate2 = gate.reshape((nkv, groups, hd)).ce()?;
    // scores[kh, t, g] = sum_d kmat[kh, t, d] * qg[kh, g, d]
    let scores = matmul_c(&kmat.permute((1, 0, 2)).ce()?, &qg.transpose(1, 2).ce()?)?;
    // Scaling and stable softmax are fused into one kernel.
    let probs = crate::fused::softmax(&scores, scale)?;
    // out[kh, g, d] = sum_t probs[kh, t, g] * vmat[kh, t, d]
    let out = matmul_c(&vmat.permute((1, 2, 0)).ce()?, &probs)?
        .transpose(1, 2)
        .ce()?;
    // `sigmoid(-gate)` applied to the attention output in one kernel.
    crate::fused::sigmoid_gate(&out, &gate2)?.flatten_all().ce()
}

/// One Gated DeltaNet recurrence step, entirely on device.
// Test-only reference path; production uses deltanet_step_all.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn deltanet_step(
    state: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: f32,
    beta: f32,
    kd: usize,
    vd: usize,
) -> Result<(Tensor, Tensor), String> {
    let qn = k_add_eps(q)?;
    let kn = k_add_eps(k)?;
    let qh = q
        .broadcast_div(&qn)
        .ce()?
        .affine(1.0 / (kd as f64).sqrt(), 0.0)
        .ce()?;
    let kh = k.broadcast_div(&kn).ce()?;
    let s = state.affine(g.exp() as f64, 0.0).ce()?;
    let mem = matmul_c(&s.t().ce()?, &kh.reshape((kd, 1)).ce()?)?
        .flatten_all()
        .ce()?;
    let delta = v.sub(&mem).ce()?.affine(beta as f64, 0.0).ce()?;
    let s2 = s
        .add(&matmul_c(
            &kh.reshape((kd, 1)).ce()?,
            &delta.reshape((1, vd)).ce()?,
        )?)
        .ce()?;
    let o = matmul_c(&s2.t().ce()?, &qh.reshape((kd, 1)).ce()?)?
        .flatten_all()
        .ce()?;
    Ok((s2, o))
}

#[cfg(test)]
fn k_add_eps(v: &Tensor) -> Result<Tensor, String> {
    v.sqr()
        .ce()?
        .sum(0)
        .ce()?
        .affine(1.0, 1e-6)
        .ce()?
        .sqrt()
        .ce()
}

/// Batched Gated DeltaNet recurrence: every value head advances in one set of
/// device ops. This is numerically identical to calling `deltanet_step` once
/// per head, but with no `to_vec0()` host round-trip for `g`/`beta` and only a
/// handful of batched matmuls instead of ~15 small kernels per head.
///
/// `state` is `(nvh, kd, vd)`, `q`/`k` are `(nkh * kd,)`, `v` is `(nvh * vd,)`,
/// and `g`/`beta` are `(nvh,)`. Heads are laid out as in the CPU forward: key
/// head `vh / rep` is shared by `rep = nvh / nkh` consecutive value heads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn deltanet_step_all(
    state: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    nkh: usize,
    nvh: usize,
    kd: usize,
    vd: usize,
) -> Result<(Tensor, Tensor), String> {
    let (state, out, _) = deltanet_step_with_update(state, q, k, v, g, beta, nkh, nvh, kd, vd)?;
    Ok((state, out))
}

/// Store a chronological history window in physical circular-buffer order.
fn rotate_conv_window(window: &Tensor, pos: usize) -> Result<Tensor, String> {
    if pos == 0 {
        // `copy` preserves a view’s offset; CUDA kernels need a zero-offset ring.
        return window.force_contiguous().ce();
    }
    let split = window.dim(0).ce()? - pos;
    Tensor::cat(
        &[
            window.narrow(0, split, pos).ce()?,
            window.narrow(0, 0, split).ce()?,
        ],
        0,
    )
    .ce()
}

fn conv_step_bf16_portable(
    ring: &Tensor,
    x: &Tensor,
    weight: &Tensor,
    pos: usize,
    kernel: usize,
) -> Result<(Tensor, Tensor), String> {
    let x = x.to_dtype(DType::BF16).ce()?;
    let out = crate::fused::conv_step(
        &ring.to_dtype(DType::F32).ce()?,
        &x.to_dtype(DType::F32).ce()?,
        &weight
            .to_dtype(DType::BF16)
            .ce()?
            .to_dtype(DType::F32)
            .ce()?,
        pos,
        kernel,
    )?;
    let next = ring.slice_scatter0(&x.unsqueeze(0).ce()?, pos).ce()?;
    Ok((next, out.to_dtype(DType::BF16).ce()?))
}

/// Keep only one head's FP32 matrix intermediates live. Outputs use the
/// unrounded updated state; only the persisted head is cast back to half.
#[allow(clippy::too_many_arguments)]
fn deltanet_step_half(
    state: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    nkh: usize,
    nvh: usize,
    kd: usize,
    vd: usize,
) -> Result<(Tensor, Tensor), String> {
    let mut heads = Vec::with_capacity(nvh);
    let mut outputs = Vec::with_capacity(nvh);
    for h in 0..nvh {
        let key = h / (nvh / nkh) * kd;
        let (next, out) = deltanet_step_all(
            &state.narrow(0, h, 1).ce()?.to_dtype(DType::F32).ce()?,
            &q.narrow(0, key, kd).ce()?,
            &k.narrow(0, key, kd).ce()?,
            &v.narrow(0, h * vd, vd).ce()?,
            &g.narrow(0, h, 1).ce()?,
            &beta.narrow(0, h, 1).ce()?,
            1,
            1,
            kd,
            vd,
        )?;
        heads.push(next.to_dtype(DType::F16).ce()?);
        outputs.push(out);
    }
    Ok((Tensor::cat(&heads, 0).ce()?, Tensor::cat(&outputs, 0).ce()?))
}

#[allow(clippy::too_many_arguments)]
fn deltanet_step_with_update(
    state: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    nkh: usize,
    nvh: usize,
    kd: usize,
    vd: usize,
) -> Result<(Tensor, Tensor, DeltaNetUpdate), String> {
    // Per-head L2 norm + key-head repetition in one kernel. The result is
    // (2, nvh, kd): row 0 = q_hat, row 1 = k_hat.
    let qk = crate::fused::deltanet_qk_norm(q, k, nkh, nvh, kd)?;
    let qh = qk.narrow(0, 0, 1).ce()?.reshape((nvh, kd)).ce()?;
    let kh = qk.narrow(0, 1, 1).ce()?.reshape((nvh, kd)).ce()?;

    // exp(g) < 1 decays each head's recurrent state; broadcast over (kd, vd).
    let decay = g.exp().ce()?.reshape((nvh, 1, 1)).ce()?;
    let s = state.broadcast_mul(&decay).ce()?;
    // (nvh, kd, 1)
    let kh_col = kh.unsqueeze(2).ce()?;
    // mem = S^T @ k_hat -> (nvh, vd)
    let mem = matmul_c(&s.transpose(1, 2).ce()?, &kh_col)?
        .squeeze(2)
        .ce()?;
    let v2 = v.reshape((nvh, vd)).ce()?;
    let delta = v2
        .sub(&mem)
        .ce()?
        .broadcast_mul(&beta.unsqueeze(1).ce()?)
        .ce()?;
    // S' = S + k_hat (x) delta, then o = S'^T @ q_hat.
    let update = DeltaNetUpdate {
        decay,
        key_column: kh_col,
        delta_row: delta.unsqueeze(1).ce()?,
    };
    let s2 = update.add_to(&s)?;
    let o = matmul_c(&s2.transpose(1, 2).ce()?, &qh.unsqueeze(2).ce()?)?
        .squeeze(2)
        .ce()?;
    Ok((s2, o.flatten_all().ce()?, update))
}

// ── CUDA-graph decode step (feature `gpu-cuda`) ────────────────────────────
//
// Why this is subtle with candle 0.11: every candle op allocates a fresh
// output via `cuMemAllocAsync`, so a naive capture records ~300+
// `cuMemAllocAsync` nodes per decode step — and if any intermediate is
// dropped mid-capture, a `cuMemFreeAsync` node is recorded too, which
// corrupts replay (the first attempt failed with `CUDA_ERROR_INVALID_VALUE`).
// The recipe below is validated on the RTX 5060 Ti (xinfer-style):
//
//   1. Every state tensor (KV cache, conv buffer, GDN state) and the
//      embedding table is allocated before capture; during capture only
//      intermediates are allocated, and every one of them is kept alive in
//      the graph context until after capture — no `cuMemFreeAsync` nodes.
//   2. The device's default memory-pool `RELEASE_THRESHOLD` is raised to
//      `u64::MAX` so blocks are retained across replays instead of churned
//      through the driver on each launch.
//   3. `disable_event_tracking()` is held for the graph's lifetime (candle's
//      `device_ptr` otherwise re-records events into the capture).
//   4. `enable_cuda_graph_htod_cache()` is enabled across warmup + capture so
//      kernel-param H2D uploads are served from the cache instead of recording
//      copies.
//   5. Captures are serialized across instances via a static lock.
//
// Position-dependent inputs (token id, absolute position) are read from
// *persistent* tensors patched with `const_set` before each replay — never
// baked into the graph. Sampling stays outside the graph (it needs a D2H
// copy); only the raw per-token forward is captured. A failed capture leaves
// the state untouched (capture records, never executes) and falls back to
// the ungraphed path.

/// Wrapper because cudarc's `CudaGraph` is not `Send`; each graph is only
/// ever driven from its owning runner's thread.
#[cfg(feature = "gpu-cuda")]
struct SendGraph(candle_core::cuda_backend::cudarc::driver::CudaGraph);
#[cfg(feature = "gpu-cuda")]
unsafe impl Send for SendGraph {}

/// Mutable inputs copied into existing storage before every target replay.
#[cfg(feature = "gpu-cuda")]
#[derive(Clone)]
struct VerifyTargetInputs {
    ids: Tensor,
    positions: Tensor,
    indexed: IndexedVerification,
}

#[cfg(feature = "gpu-cuda")]
impl VerifyTargetInputs {
    fn patch(&self, incoming: &Self) -> Result<(), String> {
        let copy = |dst: &Tensor, src: &Tensor| dst.inplace_op2(src, &CopyVerifyInput).ce();
        copy(&self.ids, &incoming.ids)?;
        copy(&self.positions, &incoming.positions)?;
        if let (Some(dst), Some(src)) = (&self.indexed.attention, &incoming.indexed.attention) {
            copy(&dst.kv_rows, &src.kv_rows)?;
            copy(&dst.mask, &src.mask)?;
        }
        // Every DeltaNet layer in an eligible runner uses the same ring
        // phase. The captured lookup key stays fixed; its tensor contents vary.
        if let (Some(dst), Some(src)) = (
            self.indexed.rings.values().next(),
            incoming.indexed.rings.values().next(),
        ) {
            copy(&dst.read, &src.read)?;
            copy(&dst.write, &src.write)?;
        }
        Ok(())
    }
}

/// One graph bound to the runner's current KV/conv allocations. Checkpoint
/// tensors stay live until the pending block has been consumed or rolled back.
#[cfg(feature = "gpu-cuda")]
struct VerifyTargetGraph {
    graph: SendGraph,
    inputs: VerifyTargetInputs,
    output: Tensor,
    checkpoints: Vec<VerificationLayer>,
    recurrent_outputs: Vec<Tensor>,
    tile: Option<usize>,
    #[cfg(test)]
    replays: usize,
}

#[cfg(feature = "gpu-cuda")]
impl Drop for VerifyTargetGraph {
    fn drop(&mut self) {
        // Request workers can change between calls. Cudarc's graph and
        // device-slice destructors do not bind the owning context themselves.
        if let Device::Cuda(dev) = self.inputs.ids.device() {
            let stream = dev.cuda_stream();
            let ctx = stream.context();
            ctx.record_err(ctx.bind_to_thread());
        }
    }
}

#[cfg(feature = "gpu-cuda")]
impl GpuRunner {
    fn verify_target_extent(&self, rows: usize, tile: Option<usize>) -> Option<usize> {
        let cfg = &self.weights.cfg;
        let extent = cfg.context_size.min(256);
        if cfg.recurrent_fp16
            || self.weights.host_embedding.is_some()
            || self.weights.mcg6_gemm_may_dispatch()
            || std::env::var_os("EXLLAMA_GEMM_5120X1024_GRID").is_some()
            || self.state.is_paged()
            || self.kv_cache_mode != KvCacheMode::Fp16
            || crate::fused::mtp_target_graph_mode() == 0
            || self.verify_target_failed
            || self.weights.all_dense()
            || (!cfg!(test) && !self.packed_verification_enabled())
            || self.graph_decode
            || self.mtp_profile.is_some()
            || !self.weights.device.is_cuda()
            || rows != 4
            || tile.is_none()
            || self.state.position.saturating_add(rows) > extent
            || cfg.num_layers > 32
            || cfg.hidden_size > 5120
            || self.visual_prompt.is_some()
        {
            return None;
        }
        #[cfg(test)]
        if self.verification_oracle_prefix.is_some() || self.layer_trace.is_some() {
            return None;
        }
        if let Some((conv, slot, _)) = self.state.linear.first() {
            if self
                .state
                .linear
                .iter()
                .any(|(c, p, _)| p != slot || c.shape() != conv.shape())
            {
                return None;
            }
        }
        Some(extent)
    }

    fn forward_target_graphed(
        &mut self,
        ids: &[u32],
        checkpoints: &mut Vec<VerificationLayer>,
        tile: Option<usize>,
        extent: usize,
    ) -> Result<Tensor, String> {
        let start = self.state.position;
        let dev = self.weights.device.clone();
        let Device::Cuda(cuda) = &dev else {
            return Err("target graph needs CUDA".into());
        };
        let stream = cuda.cuda_stream();
        let probe = crate::cuda_memory::TargetMemoryProbe::begin(&stream, start, extent);
        let positions: Vec<_> = (start..start + ids.len()).map(|pos| pos as u32).collect();
        let positions = Tensor::from_vec(positions, ids.len(), &dev).ce()?;
        let inputs = VerifyTargetInputs {
            ids: Tensor::from_slice(ids, ids.len(), &dev).ce()?,
            indexed: IndexedVerification::new(&self.state, &positions, extent)?,
            positions,
        };
        let _htod = cuda.enable_cuda_graph_htod_cache();
        let reference = crate::fused::mtp_target_graph_mode() == 2;
        #[cfg(test)]
        let reference = reference || self.verify_target_reference;
        // Defer capture until there is a second block to replay immediately.
        // Dropping graph-allocated buffers before their first launch is invalid.
        let mut captured_here = false;
        if self.verify_target_warmed && !reference && self.verify_target_graph.is_none() {
            match self.capture_verify_target(inputs.clone(), start, tile) {
                Ok(g) => {
                    self.verify_target_graph = Some(g);
                    captured_here = true;
                    if let Some(probe) = &probe {
                        probe.sample("capture");
                    }
                    eprintln!(
                        "[gpu] CUDA graph captured (MTP target layers, four rows, extent {extent})"
                    );
                }
                Err(e) => {
                    self.verify_target_failed = true;
                    eprintln!("[gpu] MTP target graph disabled: {e}");
                }
            }
        }
        if let Some(g) = self.verify_target_graph.as_mut().filter(|g| g.tile == tile) {
            if !captured_here {
                g.inputs.patch(&inputs)?;
            }
            for (layer, (_, _, recurrent)) in g.checkpoints.iter().zip(&self.state.linear) {
                layer
                    .initial_state
                    .inplace_op2(recurrent, &CopyVerifyInput)
                    .ce()?;
            }
            // Once launched, this is a target mutation boundary: do not retry
            // the decoder forward if the launch or subsequent copy fails.
            g.graph
                .0
                .launch()
                .map_err(|e| format!("MTP target graph replay at {start}: {e:?}"))?;
            for ((conv, slot, recurrent), (output, layer)) in self
                .state
                .linear
                .iter_mut()
                .zip(g.recurrent_outputs.iter().zip(&g.checkpoints))
            {
                let mut checkpoint = layer.clone();
                checkpoint.conv_start = *slot;
                *slot = (*slot + ids.len()) % conv.dim(0).ce()?;
                // No committed recurrent state may reference a graph output.
                *recurrent = output.copy().ce()?;
                checkpoints.push(checkpoint);
            }
            self.state.position += ids.len();
            #[cfg(test)]
            {
                g.replays += 1;
            }
            let output = g.output.copy().ce()?;
            if let Some(probe) = &probe {
                probe.sample(if captured_here {
                    "first-launch"
                } else {
                    "replay"
                });
            }
            return Ok(output);
        }

        let output = self.forward_prepared_chunk(
            &inputs.ids,
            None,
            &ChunkPositions {
                rows: Some(&inputs.positions),
                start,
                indexed: Some(&inputs.indexed),
            },
            Some(checkpoints),
            tile,
        )?;
        self.verify_target_warmed = true;
        if let Some(probe) = &probe {
            probe.sample("ungraphed");
        }
        Ok(output)
    }

    fn capture_verify_target(
        &mut self,
        inputs: VerifyTargetInputs,
        start: usize,
        tile: Option<usize>,
    ) -> Result<VerifyTargetGraph, String> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        let Device::Cuda(dev) = &self.weights.device else {
            return Err("target graph needs CUDA".into());
        };
        let stream = dev.cuda_stream();
        let ctx = stream.context();
        let _lock = GRAPH_CAPTURE_LOCK.lock().map_err(|e| e.to_string())?;
        // Share live KV and conv addresses; capture only records their writes.
        // Host-side state changes and recurrent input storage are isolated.
        let shadow = GpuState {
            position: start,
            full: self.state.full.clone(),
            quantized_full: Vec::new(),
            kv_staging: kv_cache_quant::Staging::default(),
            paged: None,
            linear: self
                .state
                .linear
                .iter()
                .map(|(conv, slot, recurrent)| Ok((conv.clone(), *slot, recurrent.copy().ce()?)))
                .collect::<Result<_, String>>()?,
            logits: None,
            mtp_hidden: None,
        };
        let tracked = ctx.is_event_tracking();
        unsafe { ctx.disable_event_tracking() };
        let result = (|| -> Result<_, String> {
            stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                .map_err(|e| format!("begin_capture: {e:?}"))?;
            let live = std::mem::replace(&mut self.state, shadow);
            let mut checkpoints = Vec::new();
            let output = self.forward_prepared_chunk(
                &inputs.ids,
                None,
                &ChunkPositions {
                    rows: Some(&inputs.positions),
                    start,
                    indexed: Some(&inputs.indexed),
                },
                Some(&mut checkpoints),
                tile,
            );
            let shadow = std::mem::replace(&mut self.state, live);
            let graph = stream.end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            );
            let output = output?;
            let graph = graph
                .map_err(|e| format!("end_capture: {e:?}"))?
                .ok_or("empty target graph")?;
            graph
                .upload()
                .map_err(|e| format!("target graph upload: {e:?}"))?;
            Ok(VerifyTargetGraph {
                graph: SendGraph(graph),
                inputs,
                output,
                checkpoints,
                recurrent_outputs: shadow.linear.into_iter().map(|(_, _, s)| s).collect(),
                tile,
                #[cfg(test)]
                replays: 0,
            })
        })();
        if tracked {
            unsafe { ctx.enable_event_tracking() };
        }
        result
    }
}

/// A fixed-width, stateless portion of packed target verification. The graph
/// owns no decoder state, so it remains valid after reset or snapshot restore.
#[cfg(feature = "gpu-cuda")]
struct VerifyTailGraph {
    graph: SendGraph,
    input: Tensor,
    hidden: Tensor,
    logits: Tensor,
    // Keep the cast alive: the graph references its allocated device pointer.
    _input_fp16: Tensor,
    _norm: Tensor,
    _weights: Arc<GpuWeights>,
    tile: Option<usize>,
    #[cfg(test)]
    replays: usize,
}

#[cfg(feature = "gpu-cuda")]
struct CopyVerifyInput;

#[cfg(feature = "gpu-cuda")]
impl candle_core::InplaceOp2 for CopyVerifyInput {
    fn name(&self) -> &'static str {
        "exllama_copy_verify_input"
    }

    fn cpu_fwd(
        &self,
        _: &mut candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> candle_core::Result<()> {
        candle_core::bail!("verification graph requires CUDA")
    }

    fn cuda_fwd(
        &self,
        dst: &mut candle_core::CudaStorage,
        dl: &candle_core::Layout,
        src: &candle_core::CudaStorage,
        sl: &candle_core::Layout,
    ) -> candle_core::Result<()> {
        use candle_core::backend::BackendStorage;
        if dl.shape() != sl.shape() || dl.start_offset() != 0 || !dl.is_contiguous() {
            candle_core::bail!("verification graph input layout changed")
        }
        src.copy_strided_src(dst, 0, sl)
    }
}

#[cfg(feature = "gpu-cuda")]
impl GpuRunner {
    fn score_verify_tail_graphed(
        &mut self,
        x: &Tensor,
        tile: Option<usize>,
    ) -> Option<(Tensor, Tensor)> {
        if self.verify_tail_failed
            || self.graph_decode
            || self.weights.mcg6_gemm_may_dispatch()
            || x.dtype() != DType::F32
            || x.dim(0).ok()? != 4
            || x.elem_count() > 128 * 1024
            || self.weights.cfg.vocab_size > 262_144
            || self.weights.mat("lm_head.weight").is_some()
            || !matches!(
                self.weights.q("lm_head.weight"),
                Some(QuantWeight::Packed { .. })
            )
        {
            return None;
        }
        let result = if let Some(g) = self.verify_tail_graph.as_mut() {
            if g.tile != tile || g.input.shape() != x.shape() {
                return None;
            }
            (|| -> Result<_, String> {
                g.input.inplace_op2(x, &CopyVerifyInput).ce()?;
                g.graph
                    .0
                    .launch()
                    .map_err(|e| format!("verification graph replay: {e:?}"))?;
                #[cfg(test)]
                {
                    g.replays += 1;
                }
                // The committed row and pending rows must not alias buffers
                // that the next launch overwrites.
                Ok((g.hidden.copy().ce()?, g.logits.copy().ce()?))
            })()
        } else {
            self.capture_verify_tail(x, tile)
        };
        match result {
            Ok(output) => Some(output),
            Err(e) => {
                self.verify_tail_failed = true;
                self.verify_tail_graph = None;
                eprintln!("[gpu] MTP verification tail graph disabled: {e}");
                // Only repeat the stateless head, never the target layers.
                None
            }
        }
    }

    fn capture_verify_tail(
        &mut self,
        x: &Tensor,
        tile: Option<usize>,
    ) -> Result<(Tensor, Tensor), String> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        let Device::Cuda(dev) = x.device() else {
            return Err("verification graph needs CUDA".into());
        };
        let stream = dev.cuda_stream();
        let ctx = stream.context();
        let _lock = GRAPH_CAPTURE_LOCK.lock().map_err(|e| e.to_string())?;
        let _htod = dev.enable_cuda_graph_htod_cache();
        let input = x.copy().ce()?;
        let norm = self.weights.norm1("norm.weight")?;
        let forward = || -> Result<_, String> {
            let hidden = self.weights.rms_norm_with(&input, &norm)?;
            let input_fp16 = hidden.to_dtype(DType::F16).ce()?.contiguous().ce()?;
            let logits =
                self.weights
                    .linear_batch_with_tile("lm_head.weight", &input_fp16, tile)?;
            Ok((hidden, input_fp16, logits))
        };
        // Preload modules and settle dispatch before capture. The first call
        // returns this ordinary scoring result; recording has no side effects.
        let (warm_hidden, _warm_cast, warm_logits) = forward()?;
        let tracked = ctx.is_event_tracking();
        unsafe { ctx.disable_event_tracking() };
        let capture = (|| -> Result<_, String> {
            stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                .map_err(|e| format!("begin_capture: {e:?}"))?;
            let output = forward();
            let graph = stream.end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            );
            let (hidden, input_fp16, logits) = output?;
            let graph = graph
                .map_err(|e| format!("end_capture: {e:?}"))?
                .ok_or("empty verification graph")?;
            graph
                .upload()
                .map_err(|e| format!("verification graph upload: {e:?}"))?;
            Ok(VerifyTailGraph {
                graph: SendGraph(graph),
                input: input.clone(),
                hidden,
                logits,
                _input_fp16: input_fp16,
                _norm: norm.clone(),
                _weights: self.weights.clone(),
                tile,
                #[cfg(test)]
                replays: 0,
            })
        })();
        if tracked {
            unsafe { ctx.enable_event_tracking() };
        }
        self.verify_tail_graph = Some(capture?);
        eprintln!("[gpu] CUDA graph captured (MTP verification tail, 4 rows)");
        Ok((warm_hidden, warm_logits))
    }
}

/// Persistent tensors + keep-alive set shared by warmup and capture.
#[cfg(feature = "gpu-cuda")]
struct GraphCtx {
    /// (1,) U32 — the token being embedded.
    token: Tensor,
    /// (1,) U32 — the absolute position.
    pos: Tensor,
    /// (max_state,) U32 — identity row indexes for the GDN state write-back.
    gdn_ids: Tensor,
    /// (context_size,) U32 — 0..context_size row indexes for the causal mask.
    /// Persistent because a `from_slice`/`arange` created inside a capture
    /// would record an H2D copy from a freed host buffer on replay.
    t_range: Tensor,
    /// Intermediates created during capture, kept alive for the graph's
    /// lifetime so no `cuMemFreeAsync` node is recorded and the recorded
    /// addresses stay valid at replay.
    keep: Vec<Tensor>,
}

#[cfg(feature = "gpu-cuda")]
impl GraphCtx {
    fn new(w: &GpuWeights) -> Result<Self, String> {
        let dev = &w.device;
        let token = Tensor::zeros((1,), DType::U32, dev).ce()?;
        let pos = Tensor::zeros((1,), DType::U32, dev).ce()?;
        let gdn_ids = if w.cfg.recurrent_fp16 {
            // Compact kernels never read this index tensor.
            token.clone()
        } else {
            let max_state = w.cfg.linear_num_value_heads
                * w.cfg.linear_key_head_dim
                * w.cfg.linear_value_head_dim;
            Tensor::arange(0u32, max_state as u32, dev).ce()?
        };
        let t_range = Tensor::arange(0u32, w.cfg.context_size as u32, dev).ce()?;
        Ok(Self {
            token,
            pos,
            gdn_ids,
            t_range,
            keep: Vec::new(),
        })
    }
}

/// Keep `t` alive in `keep` and return it — every intermediate in the
/// captured forward goes through here.
#[cfg(feature = "gpu-cuda")]
fn rf(keep: &mut Vec<Tensor>, t: Tensor) -> Tensor {
    keep.push(t.clone());
    t
}

/// A captured decode step.
#[cfg(feature = "gpu-cuda")]
struct DecodeGraph {
    graph: SendGraph,
    token: Tensor,
    pos: Tensor,
    logits: Tensor,
    /// Kept alive so the addresses baked into the captured kernels stay valid.
    #[allow(dead_code)]
    keep: Vec<Tensor>,
}

#[cfg(feature = "gpu-cuda")]
impl Drop for DecodeGraph {
    fn drop(&mut self) {
        // Tracking was disabled for the graph's lifetime (see try_capture_graph);
        // restore it so later ungraphed allocations work normally.
        if let Device::Cuda(d) = &self.pos.device() {
            unsafe { d.cuda_stream().context().enable_event_tracking() };
        }
    }
}

impl GpuRunner {
    /// Preserve eager fallback after a failed graph capture or launch.
    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn graphs_enabled(&self) -> bool {
        self.graph_decode && !self.graph_capture_failed
    }

    /// Full per-token forward with device-side position dependence (for
    /// capture). Mirrors `forward_token`/`forward_full_attn`/
    /// `forward_linear_attn`, but reads the token/position from the
    /// persistent `ctx` tensors and every intermediate is kept alive in
    /// `ctx.keep` so no `cuMemFreeAsync` node is recorded.
    #[cfg(feature = "gpu-cuda")]
    fn graph_forward(&mut self, ctx: &mut GraphCtx) -> Result<Tensor, String> {
        let cfg = self.weights.cfg.clone();

        let table = self
            .weights
            .embedding_table()
            .ok_or_else(|| "missing embedding tensor `embed_tokens.weight`".to_string())?;
        let mut x = rf(
            &mut ctx.keep,
            table
                .index_select(&ctx.token, 0)
                .ce()?
                .to_dtype(DType::F32)
                .ce()?
                .reshape((cfg.hidden_size,))
                .ce()?,
        );

        let mut full_idx = 0usize;
        for i in 0..cfg.num_layers {
            let attn;
            if self.weights.is_full(i) {
                attn = self.forward_full_attn_graphed(i, &x, full_idx, ctx)?;
                full_idx += 1;
            } else {
                attn = self.forward_linear_attn_graphed(i, &x, ctx)?;
            }
            let attn = rf(&mut ctx.keep, attn);
            x = rf(&mut ctx.keep, x.add(&attn).ce()?);
            let xn = rf(
                &mut ctx.keep,
                self.weights.rms_norm_with(
                    &x,
                    &self
                        .weights
                        .norm1(&format!("layers.{}.post_attention_layernorm.weight", i))?,
                )?,
            );
            let gate = rf(
                &mut ctx.keep,
                self.weights
                    .linear(&format!("layers.{}.mlp.gate_proj", i), &xn)?,
            );
            let up = rf(
                &mut ctx.keep,
                self.weights
                    .linear(&format!("layers.{}.mlp.up_proj", i), &xn)?,
            );
            let act = rf(&mut ctx.keep, gate.silu().ce()?.mul(&up).ce()?);
            let mlp = rf(
                &mut ctx.keep,
                self.weights
                    .linear(&format!("layers.{}.mlp.down_proj", i), &act)?,
            );
            x = rf(&mut ctx.keep, x.add(&mlp).ce()?);
        }

        let xf = rf(
            &mut ctx.keep,
            self.weights
                .rms_norm_with(&x, &self.weights.norm1("norm.weight")?)?,
        );
        let logits = rf(&mut ctx.keep, self.weights.linear("lm_head.weight", &xf)?);
        if logits.dim(0).ce()? != cfg.vocab_size {
            return Err(format!(
                "lm_head produced {} logits, expected {}",
                logits.dim(0).ce()?,
                cfg.vocab_size
            ));
        }
        Ok(logits)
    }

    /// Captured full-attention layer: identical math to `forward_full_attn`,
    /// with the RoPE row, KV-row write and causal mask driven by the
    /// persistent position tensor instead of host state.
    #[cfg(feature = "gpu-cuda")]
    fn forward_full_attn_graphed(
        &mut self,
        layer: usize,
        x: &Tensor,
        idx: usize,
        ctx: &mut GraphCtx,
    ) -> Result<Tensor, String> {
        let w = &self.weights;
        let cfg = &w.cfg;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;

        let xn = rf(
            &mut ctx.keep,
            w.rms_norm_with(
                x,
                &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
            )?,
        );
        let qp = rf(
            &mut ctx.keep,
            w.linear(&format!("layers.{}.self_attn.q_proj", layer), &xn)?,
        );
        let kp = rf(
            &mut ctx.keep,
            w.linear(&format!("layers.{}.self_attn.k_proj", layer), &xn)?,
        );
        let vp = rf(
            &mut ctx.keep,
            w.linear(&format!("layers.{}.self_attn.v_proj", layer), &xn)?,
        );
        if qp.elem_count() != 2 * nh * hd
            || kp.elem_count() != nkv * hd
            || vp.elem_count() != nkv * hd
        {
            return Err(format!(
                "layer {}: q/k/v projection sizes are {}/{}/{} (expected {}/{}/{})",
                layer,
                qp.elem_count(),
                kp.elem_count(),
                vp.elem_count(),
                2 * nh * hd,
                nkv * hd,
                nkv * hd
            ));
        }

        let qp2 = rf(&mut ctx.keep, qp.reshape((nh, hd * 2)).ce()?);
        let q = rf(
            &mut ctx.keep,
            qp2.narrow(1, 0, hd).ce()?.flatten_all().ce()?,
        );
        let gate = rf(
            &mut ctx.keep,
            qp2.narrow(1, hd, hd).ce()?.flatten_all().ce()?,
        );

        let qn_w = w.norm1(&format!("layers.{}.self_attn.q_norm.weight", layer))?;
        let kn_w = w.norm1(&format!("layers.{}.self_attn.k_norm.weight", layer))?;
        let qn = rf(
            &mut ctx.keep,
            w.rms_norm_with(&q.reshape((nh, hd)).ce()?, &qn_w)?
                .flatten_all()
                .ce()?,
        );
        let kn = rf(
            &mut ctx.keep,
            w.rms_norm_with(&kp.reshape((nkv, hd)).ce()?, &kn_w)?
                .flatten_all()
                .ce()?,
        );

        // Partial RoPE driven by the persistent position tensor.
        let q = rope_graphed(w, &qn, nh, hd, ctx)?;
        let q = rf(&mut ctx.keep, q);
        let k = rope_graphed(w, &kn, nkv, hd, ctx)?;
        let k = rf(&mut ctx.keep, k);

        // KV row write via a scatter driven by the persistent position.
        let kv = nkv * hd;
        let (kc, vc) = &mut self.state.full[idx];
        let kv_idx = rf(
            &mut ctx.keep,
            ctx.pos.reshape((1, 1)).ce()?.repeat((1, kv)).ce()?,
        );
        let krow = rf(
            &mut ctx.keep,
            k.reshape((1, kv)).ce()?.to_dtype(DType::F16).ce()?,
        );
        let vrow = rf(
            &mut ctx.keep,
            vp.narrow(0, 0, kv)
                .ce()?
                .reshape((1, kv))
                .ce()?
                .to_dtype(DType::F16)
                .ce()?,
        );
        kc.scatter_set(&kv_idx, &krow.contiguous().ce()?, 0).ce()?;
        vc.scatter_set(&kv_idx, &vrow.contiguous().ce()?, 0).ce()?;

        let attn = graphed_gqa_attention(kc, vc, &q, &gate, ctx, nh, nkv, hd)?;
        let attn = rf(&mut ctx.keep, attn);
        let y = rf(
            &mut ctx.keep,
            w.linear(&format!("layers.{}.self_attn.o_proj", layer), &attn)?,
        );
        if y.dim(0).ce()? != cfg.hidden_size {
            return Err(format!("layer {}: unexpected o_proj shape", layer));
        }
        Ok(y)
    }

    /// Captured Gated DeltaNet layer: identical math to
    /// `forward_linear_attn`, with the circular-conv window, the row write
    /// and the in-place GDN state write-back driven by the persistent
    /// position tensor.
    #[cfg(feature = "gpu-cuda")]
    fn forward_linear_attn_graphed(
        &mut self,
        layer: usize,
        x: &Tensor,
        ctx: &mut GraphCtx,
    ) -> Result<Tensor, String> {
        let w = &self.weights;
        let cfg = &w.cfg;
        let eps = cfg.rms_norm_eps;
        let kd = cfg.linear_key_head_dim;
        let vd = cfg.linear_value_head_dim;
        let nkh = cfg.linear_num_key_heads;
        let nvh = cfg.linear_num_value_heads;
        let key_dim = kd * nkh;
        let val_dim = vd * nvh;
        let conv_dim = key_dim * 2 + val_dim;
        let kernel = cfg.linear_conv_kernel_dim;
        let hist = kernel - 1;
        let dev = &self.weights.device;

        let xn = rf(
            &mut ctx.keep,
            w.rms_norm_with(
                x,
                &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
            )?,
        );
        let qkv = rf(
            &mut ctx.keep,
            w.linear(&format!("layers.{}.linear_attn.in_proj_qkv", layer), &xn)?,
        );
        let z = rf(
            &mut ctx.keep,
            w.linear(&format!("layers.{}.linear_attn.in_proj_z", layer), &xn)?,
        );
        let b = rf(
            &mut ctx.keep,
            w.linear(&format!("layers.{}.linear_attn.in_proj_b", layer), &xn)?,
        );
        let a = rf(
            &mut ctx.keep,
            w.linear(&format!("layers.{}.linear_attn.in_proj_a", layer), &xn)?,
        );

        let cw = rf(
            &mut ctx.keep,
            w.vec(&format!("layers.{}.linear_attn.conv1d.weight", layer))?
                .reshape((conv_dim, kernel))
                .ce()?,
        );
        if cw.dim(0).ce()? != conv_dim {
            return Err(format!("layer {}: bad conv1d weight shape", layer));
        }

        let (conv, _conv_pos, sstate) = &mut self.state.linear[layer_idx(w, layer, false)];
        let compact = sstate.dtype() == DType::F16;
        let conv_out = if compact {
            let cur = rf(&mut ctx.keep, qkv.to_dtype(DType::BF16).ce()?);
            let cw = rf(&mut ctx.keep, cw.to_dtype(DType::BF16).ce()?);
            rf(
                &mut ctx.keep,
                gdn_scan::graph_conv(conv, &cur, &cw, &ctx.pos).ce()?,
            )
        } else {
            // Persistent position as f32, plus the window index vectors.
            let pos_f = rf(&mut ctx.keep, ctx.pos.to_dtype(DType::F32).ce()?);
            let hist_f0 = Tensor::zeros((1,), DType::F32, dev).ce()?;
            hist_f0.const_set(Scalar::F32(hist as f32)).ce()?;
            let hist_f = rf(&mut ctx.keep, hist_f0);
            // Circular slot: slot = pos mod hist. Compute q = floor(pos / hist)
            // via round(r - 0.5) (exact for r >= 0 and hist >= 1), then subtract
            // q * hist.
            let q = rf(&mut ctx.keep, pos_f.div(&hist_f).ce()?.floor().ce()?);
            let hist_scaled = rf(&mut ctx.keep, q.mul(&hist_f).ce()?);
            let slot = rf(&mut ctx.keep, pos_f.sub(&hist_scaled).ce()?);
            // Window rows: row j = (slot - j) mod hist for j in 0..kernel.
            let mut idx_rows = Vec::with_capacity(kernel);
            for j in 0..kernel {
                let jt = rf(&mut ctx.keep, Tensor::full(j as f32, (1,), dev).ce()?);
                let need = rf(&mut ctx.keep, slot.ge(&jt).ce()?);
                let direct = rf(&mut ctx.keep, slot.sub(&jt).ce()?);
                let wrapped = rf(&mut ctx.keep, slot.add(&hist_f.sub(&jt).ce()?).ce()?);
                idx_rows.push(rf(&mut ctx.keep, need.where_cond(&direct, &wrapped).ce()?));
            }
            let idx = rf(
                &mut ctx.keep,
                Tensor::cat(&idx_rows, 0).ce()?.to_dtype(DType::U32).ce()?,
            );

            let hist_rows = rf(&mut ctx.keep, conv.index_select(&idx, 0).ce()?);
            let cur = rf(
                &mut ctx.keep,
                qkv.narrow(0, 0, conv_dim)
                    .ce()?
                    .contiguous()
                    .ce()?
                    .reshape((conv_dim,))
                    .ce()?,
            );
            let seq = rf(
                &mut ctx.keep,
                Tensor::cat(&[hist_rows, cur.reshape((1, conv_dim)).ce()?], 0).ce()?,
            );
            let conv_out = conv_silu_seq(&seq, &cw, kernel, &mut ctx.keep)?;
            let conv_out = rf(&mut ctx.keep, conv_out);

            // Advance the circular buffer: new slot = (slot + 1) mod hist.
            let one = rf(&mut ctx.keep, Tensor::full(1.0f32, (1,), dev).ce()?);
            let next = rf(&mut ctx.keep, slot.add(&one).ce()?);
            let need = rf(&mut ctx.keep, next.ge(&hist_f).ce()?);
            let zero_slot = rf(&mut ctx.keep, Tensor::zeros_like(&slot).ce()?);
            let new_slot = rf(&mut ctx.keep, need.where_cond(&zero_slot, &next).ce()?);
            let row_idx = rf(
                &mut ctx.keep,
                new_slot
                    .to_dtype(DType::U32)
                    .ce()?
                    .reshape((1, 1))
                    .ce()?
                    .repeat((1, conv_dim))
                    .ce()?,
            );
            conv.scatter_set(&row_idx, &cur.reshape((1, conv_dim)).ce()?, 0)
                .ce()?;
            conv_out
        };

        let alog = w.vec(&format!("layers.{}.linear_attn.A_log", layer))?;
        let dtbias = w.vec(&format!("layers.{}.linear_attn.dt_bias", layer))?;
        if a.elem_count() != nvh
            || b.elem_count() != nvh
            || alog.elem_count() != nvh
            || dtbias.elem_count() != nvh
        {
            return Err(format!(
                "layer {}: in_proj_a/b, A_log, dt_bias must each have {} elements",
                layer, nvh
            ));
        }
        let ab = rf(&mut ctx.keep, a.add(dtbias).ce()?);
        let gates = rf(&mut ctx.keep, crate::fused::deltanet_gates(&ab, &b, alog)?);
        let g = gates.narrow(0, 0, 1).ce()?.reshape((nvh,)).ce()?;
        let beta = gates.narrow(0, 1, 1).ce()?.reshape((nvh,)).ce()?;

        let o_all = if compact {
            let beta = rf(&mut ctx.keep, beta.to_dtype(DType::BF16).ce()?);
            let out = rf(
                &mut ctx.keep,
                gdn_scan::graph_scan(sstate, &conv_out, &g, &beta, nkh, nvh).ce()?,
            );
            rf(&mut ctx.keep, out.to_dtype(DType::F32).ce()?)
        } else {
            let q = conv_out.narrow(0, 0, key_dim).ce()?;
            let k = conv_out.narrow(0, key_dim, key_dim).ce()?;
            let v = conv_out.narrow(0, 2 * key_dim, val_dim).ce()?;
            let (new_state, o_all) = deltanet_step_graphed(
                sstate,
                &q,
                &k,
                &v,
                &g,
                &beta,
                nkh,
                nvh,
                kd,
                vd,
                &mut ctx.keep,
            )?;
            // In-place GDN state write-back via a persistent identity index buffer.
            let flat_new = rf(&mut ctx.keep, new_state.flatten_all().ce()?);
            let n_state = flat_new.elem_count();
            if n_state > ctx.gdn_ids.elem_count() {
                return Err("GDN state exceeds identity index buffer".to_string());
            }
            sstate
                .flatten_all()
                .ce()?
                .scatter_set(&ctx.gdn_ids.narrow(0, 0, n_state).ce()?, &flat_new, 0)
                .ce()?;
            o_all
        };

        let norm_w2 = w.vec(&format!("layers.{}.linear_attn.norm.weight", layer))?;
        if norm_w2.elem_count() != vd || z.elem_count() != nvh * vd {
            return Err(format!("layer {}: bad norm.weight/in_proj_z shape", layer));
        }
        let o2 = rf(&mut ctx.keep, o_all.reshape((nvh, vd)).ce()?);
        let nw = rf(&mut ctx.keep, norm_w2.reshape((1, vd)).ce()?);
        let z2 = rf(&mut ctx.keep, z.reshape((nvh, vd)).ce()?);
        let o_norm = rf(
            &mut ctx.keep,
            crate::fused::gated_norm(&o2, &nw, &z2, eps)?
                .flatten_all()
                .ce()?,
        );
        let y = rf(
            &mut ctx.keep,
            w.linear(&format!("layers.{}.linear_attn.out_proj", layer), &o_norm)?,
        );
        if y.dim(0).ce()? != cfg.hidden_size {
            return Err(format!("layer {}: unexpected out_proj shape", layer));
        }
        Ok(y)
    }

    /// Non-graphed compact updates replace the backing tensors; never replay
    /// a graph holding addresses from before one of those updates.
    fn invalidate_compact_decode_graph(&mut self) {
        #[cfg(feature = "gpu-cuda")]
        if self.weights.cfg.recurrent_fp16 {
            self.graphs = None;
        }
    }

    /// Full single-token forward via graph replay (or capture + replay on the
    /// first call). Returns `Ok(None)` when graph capture is unavailable or
    /// fails, so the caller can fall back to the ungraphed path.
    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn forward_token_graphed(&mut self, token: u32) -> Result<Option<Tensor>, String> {
        let pos = self.state.position;
        let hist = self.weights.cfg.linear_conv_kernel_dim - 1;
        if self.weights.cfg.recurrent_fp16
            && self
                .state
                .linear
                .iter()
                .any(|(_, cursor, _)| *cursor != pos % hist)
        {
            self.invalidate_compact_decode_graph();
            return Ok(None);
        }

        if self.graphs.is_some() {
            // Replay: patch the persistent token/position, launch, advance state.
            // Take the graph out of self so the launch borrows don't alias the
            // mutable state update, then put it back.
            let g = self.graphs.take().expect("graphs is Some");
            g.token.const_set(Scalar::U32(token)).ce()?;
            g.pos.const_set(Scalar::U32(pos as u32)).ce()?;
            if let Err(e) = g.graph.0.launch() {
                // CUDA may report an earlier asynchronous failure here. Do
                // not rerun this token against potentially mutated state.
                self.graph_capture_failed = true;
                return Err(format!("graph launch failed at position {pos}: {e:?}"));
            }
            self.state.position = pos + 1;
            for (_, conv_pos, _) in self.state.linear.iter_mut() {
                *conv_pos = (*conv_pos + 1) % hist;
            }
            self.state.logits = Some(g.logits.clone());
            let logits = g.logits.clone();
            self.graphs = Some(g);
            return Ok(Some(logits));
        }

        // First call: build the persistent graph context, warm up (populates
        // candle's H2D param cache and kernel-module caches), then capture.
        let mut ctx = GraphCtx::new(&self.weights)?;
        ctx.token.const_set(Scalar::U32(token)).ce()?;
        ctx.pos.const_set(Scalar::U32(pos as u32)).ce()?;

        // Enable the H2D param cache BEFORE warmup so the warmup populates
        // it and capture can hit it. Enabling it only inside
        // try_capture_graph left the cache empty at capture time and every
        // kernel-param upload failed with "warmup did not populate all
        // required parameter vectors".
        let _htod = match &self.weights.device {
            Device::Cuda(d) => Some(d.enable_cuda_graph_htod_cache()),
            _ => None,
        };

        // Warmup runs the real forward once (validates the graph-safe path
        // and populates caches). It also advances the state — the graph
        // below replays the same math.
        let warm_logits = self.graph_forward(&mut ctx)?;
        ctx.keep.clear();

        self.graphs = try_capture_graph(self, &mut ctx)?;
        self.graph_capture_failed = self.graphs.is_none();
        // Capture records commands without executing them. Only warmup
        // produced logits and updated the caches for this token.
        self.state.position = pos + 1;
        for (_, conv_pos, _) in self.state.linear.iter_mut() {
            *conv_pos = (*conv_pos + 1) % hist;
        }
        Ok(Some(warm_logits))
    }
}

/// Partial RoPE driven by the persistent position tensor (same math as
/// `GpuWeights::rope`, but the table row is gathered via `index_select`).
#[cfg(feature = "gpu-cuda")]
fn rope_graphed(
    w: &GpuWeights,
    x: &Tensor,
    heads: usize,
    head_len: usize,
    ctx: &mut GraphCtx,
) -> Result<Tensor, String> {
    let half = w.cfg.rope_half;
    if half == 0 {
        return Ok(x.clone());
    }
    if head_len < half * 2 {
        return Err(format!(
            "partial rotary dim {} exceeds head_dim {}",
            half * 2,
            head_len
        ));
    }
    if x.elem_count() != heads * head_len {
        return Err(format!(
            "RoPE input has {} elements, expected heads*head_dim={}",
            x.elem_count(),
            heads * head_len
        ));
    }
    let c = rf(
        &mut ctx.keep,
        w.rope_cos
            .index_select(&ctx.pos, 0)
            .ce()?
            .reshape((1, half))
            .ce()?,
    );
    let s = rf(
        &mut ctx.keep,
        w.rope_sin
            .index_select(&ctx.pos, 0)
            .ce()?
            .reshape((1, half))
            .ce()?,
    );
    crate::fused::rope(x, &c, &s, heads, head_len, half)
}

/// Batched GQA reading the *full* KV cache and masking with the persistent
/// position — the graphed-path analogue of `gqa_attention`.
#[cfg(feature = "gpu-cuda")]
#[allow(clippy::too_many_arguments)]
fn graphed_gqa_attention(
    kc: &Tensor,
    vc: &Tensor,
    q: &Tensor,
    gate: &Tensor,
    ctx: &mut GraphCtx,
    nh: usize,
    nkv: usize,
    hd: usize,
) -> Result<Tensor, String> {
    let scale = 1.0 / (hd as f32).sqrt();
    let groups = nh / nkv;
    let dev = ctx.pos.device().clone();
    let ctx_size = kc.dim(0).ce()?;
    let keep = &mut ctx.keep;

    let kmat = rf(
        keep,
        kc.to_dtype(DType::F32)
            .ce()?
            .reshape((ctx_size, nkv, hd))
            .ce()?,
    );
    let vmat = rf(
        keep,
        vc.to_dtype(DType::F32)
            .ce()?
            .reshape((ctx_size, nkv, hd))
            .ce()?,
    );
    let qg = rf(keep, q.reshape((nkv, groups, hd)).ce()?);
    let gate2 = rf(keep, gate.reshape((nkv, groups, hd)).ce()?);

    let kb = rf(keep, kmat.permute((1, 0, 2)).ce()?.contiguous().ce()?);
    let qb = rf(keep, qg.transpose(1, 2).ce()?.contiguous().ce()?);
    let scores = rf(keep, matmul_c(&kb, &qb)?);

    // Causal mask from the persistent position: allow t <= pos. The
    // (tlen,) mask must be reshaped to (1, tlen, 1) before broadcasting —
    // `broadcast_left` would *prepend* the target shape to the mask's
    // trailing dims and produce a 4-D tensor that `where_cond` rejects.
    let mask = rf(keep, ctx.t_range.broadcast_le(&ctx.pos).ce()?);
    let neg = rf(keep, Tensor::full(-1e30f32, scores.shape(), &dev).ce()?);
    let masked = rf(
        keep,
        mask.reshape((1, ctx_size, 1))
            .ce()?
            .broadcast_as(scores.shape())
            .ce()?
            .where_cond(&scores, &neg)
            .ce()?,
    );

    let probs = rf(keep, crate::fused::softmax(&masked, scale)?);
    let vb = rf(keep, vmat.permute((1, 2, 0)).ce()?.contiguous().ce()?);
    let out = rf(keep, matmul_c(&vb, &probs)?.transpose(1, 2).ce()?);
    crate::fused::sigmoid_gate(&out, &gate2)?.flatten_all().ce()
}

/// Depthwise conv1d over a (kernel)-row window + SiLU, with all bounds
/// computed on device (no `pos: usize` baked into kernel params).
#[cfg(feature = "gpu-cuda")]
fn conv_silu_seq(
    seq: &Tensor,
    cw: &Tensor,
    kernel: usize,
    keep: &mut Vec<Tensor>,
) -> Result<Tensor, String> {
    let conv_dim = seq.dim(1).ce()?;
    let mut out = rf(
        keep,
        seq.narrow(0, 0, 1)
            .ce()?
            .reshape((1, conv_dim))
            .ce()?
            .broadcast_mul(&cw.narrow(1, 0, 1).ce()?.reshape((1, conv_dim)).ce()?)
            .ce()?
            .squeeze(0)
            .ce()?,
    );
    for j in 1..kernel {
        out = rf(
            keep,
            out.add(
                &seq.narrow(0, j, 1)
                    .ce()?
                    .reshape((1, conv_dim))
                    .ce()?
                    .broadcast_mul(&cw.narrow(1, j, 1).ce()?.reshape((1, conv_dim)).ce()?)
                    .ce()?
                    .squeeze(0)
                    .ce()?,
            )
            .ce()?,
        );
    }
    rf(keep, out.silu().ce()?)
        .try_into()
        .map_err(|_| "unexpected conv output shape".to_string())
}

/// Graphed Gated DeltaNet step: identical math to `deltanet_step_all`, but
/// every intermediate is kept alive in `keep` for the capture.
#[cfg(feature = "gpu-cuda")]
fn deltanet_step_graphed(
    state: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    nkh: usize,
    nvh: usize,
    kd: usize,
    vd: usize,
    keep: &mut Vec<Tensor>,
) -> Result<(Tensor, Tensor), String> {
    let qk = rf(keep, crate::fused::deltanet_qk_norm(q, k, nkh, nvh, kd)?);
    let qh = rf(keep, qk.narrow(0, 0, 1).ce()?.reshape((nvh, kd)).ce()?);
    let kh = rf(keep, qk.narrow(0, 1, 1).ce()?.reshape((nvh, kd)).ce()?);

    let g_exp = rf(keep, g.exp().ce()?);
    let s = rf(
        keep,
        state
            .broadcast_mul(&g_exp.reshape((nvh, 1, 1)).ce()?)
            .ce()?,
    );
    let kh_col = rf(keep, kh.unsqueeze(2).ce()?);
    let s_t = rf(keep, s.transpose(1, 2).ce()?);
    let mem = rf(keep, matmul_c(&s_t, &kh_col)?.squeeze(2).ce()?);

    let v2 = rf(keep, v.reshape((nvh, vd)).ce()?);
    let beta_e = rf(keep, beta.unsqueeze(1).ce()?);
    let delta = rf(keep, v2.sub(&mem).ce()?.broadcast_mul(&beta_e).ce()?);

    let delta_e = rf(keep, delta.unsqueeze(1).ce()?);
    let prod = rf(keep, matmul_c(&kh_col, &delta_e)?);
    let s2 = rf(keep, s.add(&prod).ce()?);

    let s2_t = rf(keep, s2.transpose(1, 2).ce()?);
    let qh_e = rf(keep, qh.unsqueeze(2).ce()?);
    let o = rf(keep, matmul_c(&s2_t, &qh_e)?.squeeze(2).ce()?);
    Ok((s2, o.flatten_all().ce()?))
}

/// Raise the device's default memory pool `RELEASE_THRESHOLD` to `u64::MAX`
/// so blocks are retained across graph replays instead of churned through the
/// driver on each launch (xinfer-proven, see the module note above).
#[cfg(feature = "gpu-cuda")]
fn retain_default_mempool(
    uctx: &candle_core::cuda_backend::cudarc::driver::CudaContext,
) -> Result<(), String> {
    use candle_core::cuda_backend::cudarc::driver::sys;
    let dev = uctx.cu_device();
    let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
    let res = unsafe { sys::cuDeviceGetDefaultMemPool(&mut pool, dev) };
    if res != sys::CUresult::CUDA_SUCCESS {
        return Err(format!("cuDeviceGetDefaultMemPool: {res:?}"));
    }
    let threshold: u64 = u64::MAX;
    let res = unsafe {
        sys::cuMemPoolSetAttribute(
            pool,
            sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            &threshold as *const u64 as *mut std::ffi::c_void,
        )
    };
    if res != sys::CUresult::CUDA_SUCCESS {
        return Err(format!("cuMemPoolSetAttribute: {res:?}"));
    }
    Ok(())
}

/// Serialize captures across instances sharing a device — a second capture
/// would otherwise record into the first one's stream.
#[cfg(feature = "gpu-cuda")]
static GRAPH_CAPTURE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Capture the single-token forward as a CUDA graph. Returns `Ok(None)` if
/// capture fails (the caller falls back to the ungraphed path — the state
/// is untouched because capture records, never executes).
#[cfg(feature = "gpu-cuda")]
fn try_capture_graph(
    runner: &mut GpuRunner,
    ctx: &mut GraphCtx,
) -> Result<Option<DecodeGraph>, String> {
    use candle_core::cuda_backend::cudarc::driver::sys;

    let dev = match &runner.weights.device {
        Device::Cuda(d) => d.clone(),
        _ => return Ok(None),
    };
    let stream = dev.cuda_stream();
    let uctx = stream.context().clone();

    let _cap_lock = GRAPH_CAPTURE_LOCK.lock().expect("graph capture lock");

    // Hold event tracking off for the graph's lifetime: candle re-records
    // events on every `device_ptr` access otherwise, which pollutes the graph.
    unsafe { uctx.disable_event_tracking() };

    if let Err(e) = retain_default_mempool(&uctx) {
        unsafe { uctx.enable_event_tracking() };
        eprintln!("[gpu] CUDA graph pool setup failed: {e}");
        return Ok(None);
    }

    if let Err(e) = stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED) {
        unsafe { uctx.enable_event_tracking() };
        eprintln!("[gpu] CUDA graph begin_capture failed: {e:?}");
        return Ok(None);
    }

    let r = runner.graph_forward(ctx);
    let flags = if runner.weights.all_dense() && !runner.weights.cfg.recurrent_fp16 {
        sys::CUgraphInstantiate_flags(0)
    } else {
        // Packed and compact captures retain allocations between launches.
        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
    };
    let captured = stream.end_capture(flags);
    let mut keep = std::mem::take(&mut ctx.keep);
    let graph = match (r, captured) {
        (Ok(_), Ok(Some(g))) => g,
        (Err(e), _) => {
            eprintln!("[gpu] CUDA graph capture aborted: {e}");
            unsafe { uctx.enable_event_tracking() };
            ctx.keep = keep;
            return Ok(None);
        }
        (Ok(_), Err(e)) => {
            eprintln!("[gpu] CUDA graph capture failed at end_capture: {e:?}");
            unsafe { uctx.enable_event_tracking() };
            ctx.keep = keep;
            return Ok(None);
        }
        (Ok(_), Ok(None)) => {
            unsafe { uctx.enable_event_tracking() };
            ctx.keep = keep;
            return Ok(None);
        }
    };

    if let Err(e) = graph.upload() {
        eprintln!("[gpu] CUDA graph upload failed: {e:?}");
        drop(graph);
        unsafe { uctx.enable_event_tracking() };
        return Ok(None);
    }

    eprintln!("[gpu] CUDA graph captured (decode)");

    let logits = keep.last().cloned().ok_or("graph produced no logits")?;
    // These device-side indices are read on replay, after GraphCtx drops.
    keep.extend([ctx.t_range.clone(), ctx.gdn_ids.clone()]);
    Ok(Some(DecodeGraph {
        graph: SendGraph(graph),
        token: ctx.token.clone(),
        pos: ctx.pos.clone(),
        logits,
        keep,
    }))
}

#[cfg(all(test, feature = "gpu-cuda"))]
pub(crate) use tests::paged_replay_fixture;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_verification_policy_defaults_to_packed_batching_only() {
        assert_eq!(mtp_verification_policy(None, None), (false, true));
        assert_eq!(mtp_verification_policy(Some("1"), None), (true, true));
        assert_eq!(mtp_verification_policy(Some("1"), Some("0")), (true, false));
        assert_eq!(
            mtp_verification_policy(Some("0"), Some("1")),
            (false, false)
        );
        assert_eq!(mtp_verification_policy(None, Some("0")), (false, false));
    }

    #[test]
    fn cuda_decode_policy_picks_fast_paths_and_honors_overrides() {
        let dense = |graph| cuda_decode_policy(false, true, None, graph);
        assert_eq!(dense(None), (DType::F32, false));
        assert_eq!(dense(Some(false)), (DType::F32, false));
        assert_eq!(dense(Some(true)), (DType::F32, true));

        let packed = |fp16, graph| cuda_decode_policy(true, true, fp16, graph);
        assert_eq!(packed(None, None), (DType::F16, false));
        assert_eq!(packed(Some(false), None), (DType::F32, false));
        assert_eq!(packed(None, Some(false)), (DType::F16, false));
        assert_eq!(packed(None, Some(true)), (DType::F32, true));
        assert_eq!(packed(Some(true), Some(true)), (DType::F16, false));
        assert_eq!(
            cuda_decode_policy(true, false, None, None),
            (DType::F32, false)
        );
    }

    /// Normalized Sylvester H128 as an F32 device tensor, for the test-only
    /// fold/hadamard reference paths.
    fn h128_sylvester(dev: &Device) -> Tensor {
        let mut h = vec![0.0f32; 128 * 128];
        let scale = 1.0 / (128.0f32).sqrt();
        for i in 0..128 {
            for j in 0..128 {
                h[i * 128 + j] = if (i & j).count_ones() % 2 == 0 {
                    scale
                } else {
                    -scale
                };
            }
        }
        Tensor::from_slice(&h, (128, 128), dev).unwrap()
    }

    #[test]
    fn hadamard_matrix_matches_butterfly() {
        // H is symmetric and normalized: H @ v must equal the CPU butterfly.
        let mut h = vec![0.0f32; 128 * 128];
        let scale = 1.0 / (128.0f32).sqrt();
        for i in 0..128 {
            for j in 0..128 {
                h[i * 128 + j] = if (i & j).count_ones() % 2 == 0 {
                    scale
                } else {
                    -scale
                };
            }
        }
        let v: Vec<f32> = (0..128)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let mut expected = v.clone();
        crate::exl3::hadamard128(&mut expected, 0, 1, scale);
        let dev = Device::Cpu;
        let ht = Tensor::from_slice(&h, (128, 128), &dev).unwrap();
        let vt = Tensor::from_slice(&v, (1, 128), &dev).unwrap();
        let got = ht.matmul(&vt.t().unwrap()).unwrap().flatten_all().unwrap();
        let got = got.to_vec1::<f32>().unwrap();
        for (a, b) in got.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-5, "{} vs {}", a, b);
        }
    }

    #[test]
    fn rms_norm_device_matches_hand_computation() {
        let dev = Device::Cpu;
        let x = Tensor::from_slice(&[3.0f32, 4.0, 0.0, -2.0], (4,), &dev).unwrap();
        let w = Tensor::from_slice(&[0.0f32, 0.5, -0.5, 1.0], (4,), &dev).unwrap();
        let cfg = GpuCfg {
            num_layers: 0,
            hidden_size: 4,
            vocab_size: 4,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 4,
            layer_types: Vec::new(),
            full_attention_interval: 1,
            linear_conv_kernel_dim: 2,
            linear_key_head_dim: 1,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_value_head_dim: 1,
            rms_norm_eps: 1e-6,
            context_size: 1,
            rope_half: 0,
            recurrent_fp16: false,
        };
        let gw = GpuWeights {
            device: dev.clone(),
            prefix: String::new(),
            cfg,
            mats: HashMap::new(),
            qhat: HashMap::new(),
            vecs: HashMap::new(),
            norm1: HashMap::new(),
            rope_cos: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            rope_sin: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            host_embedding: None,
        };
        let got = gw.rms_norm(&x, &w).unwrap().to_vec1::<f32>().unwrap();
        let ss: f32 = [3.0f32, 4.0, 0.0, -2.0].iter().map(|v| v * v).sum();
        let scale = 1.0 / (ss / 4.0 + 1e-6).sqrt();
        let expected: Vec<f32> = [3.0f32, 4.0, 0.0, -2.0]
            .iter()
            .zip([0.0f32, 0.5, -0.5, 1.0].iter())
            .map(|(v, w)| v * scale * (1.0 + w))
            .collect();
        for (a, b) in got.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-5, "{} vs {}", a, b);
        }
    }

    /// q_norm/k_norm pass a 2-D `(heads, head_dim)` tensor. Each head must be
    /// normalized independently, matching CPU `forward_full_attn` — reducing
    /// across heads instead produces one scale per feature shared by all
    /// heads, which silently corrupts attention.
    #[test]
    fn rms_norm_2d_normalizes_each_head() {
        let dev = Device::Cpu;
        let cfg = GpuCfg {
            num_layers: 0,
            hidden_size: 2,
            vocab_size: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 2,
            layer_types: Vec::new(),
            full_attention_interval: 1,
            linear_conv_kernel_dim: 2,
            linear_key_head_dim: 1,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_value_head_dim: 1,
            rms_norm_eps: 1e-6,
            context_size: 1,
            rope_half: 0,
            recurrent_fp16: false,
        };
        let gw = GpuWeights {
            device: dev.clone(),
            prefix: String::new(),
            cfg,
            mats: HashMap::new(),
            qhat: HashMap::new(),
            vecs: HashMap::new(),
            norm1: HashMap::new(),
            rope_cos: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            rope_sin: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            host_embedding: None,
        };
        let x = Tensor::from_slice(&[3.0f32, 4.0, 5.0, 12.0], (2, 2), &dev).unwrap();
        let w = Tensor::from_slice(&[0.0f32, 0.0], (2,), &dev).unwrap();
        let got = gw
            .rms_norm(&x, &w)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let scale = |a: f32, b: f32| 1.0 / ((a * a + b * b) / 2.0 + 1e-6).sqrt();
        let (s0, s1) = (scale(3.0, 4.0), scale(5.0, 12.0));
        let expected = [3.0 * s0, 4.0 * s0, 5.0 * s1, 12.0 * s1];
        for (a, b) in got.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-5, "{} vs {}", a, b);
        }
    }

    /// Partial rotary: only the first `2*half` dims of each head rotate; the
    /// remaining dims must pass through untouched (CPU `apply_rope`).
    #[test]
    fn rope_preserves_unrotated_tail() {
        let dev = Device::Cpu;
        let (heads, hd, half) = (2usize, 8usize, 2usize);
        let cfg = GpuCfg {
            num_layers: 0,
            hidden_size: hd,
            vocab_size: 4,
            num_attention_heads: heads,
            num_key_value_heads: heads,
            head_dim: hd,
            layer_types: Vec::new(),
            full_attention_interval: 1,
            linear_conv_kernel_dim: 2,
            linear_key_head_dim: 1,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_value_head_dim: 1,
            rms_norm_eps: 1e-6,
            context_size: 2,
            rope_half: half,
            recurrent_fp16: false,
        };
        let gw = GpuWeights {
            device: dev.clone(),
            prefix: String::new(),
            cfg,
            mats: HashMap::new(),
            qhat: HashMap::new(),
            vecs: HashMap::new(),
            norm1: HashMap::new(),
            // pos 0: cos=0.8, sin=0.6 for both rotary pairs.
            rope_cos: Tensor::from_slice(&[0.8f32, 0.8, 0.8, 0.8], (2, half), &dev).unwrap(),
            rope_sin: Tensor::from_slice(&[0.6f32, 0.6, 0.6, 0.6], (2, half), &dev).unwrap(),
            host_embedding: None,
        };
        let x: Vec<f32> = (0..(heads * hd)).map(|i| i as f32).collect();
        let got = gw
            .rope(
                &Tensor::from_slice(&x, (heads * hd,), &dev).unwrap(),
                heads,
                hd,
                0,
            )
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(got.len(), heads * hd, "rope must preserve head length");
        for h in 0..heads {
            let base = h * hd;
            for d in 0..half {
                let (a, b) = (x[base + d], x[base + d + half]);
                assert!((got[base + d] - (a * 0.8 - b * 0.6)).abs() < 1e-5);
                assert!((got[base + d + half] - (b * 0.8 + a * 0.6)).abs() < 1e-5);
            }
            // Unrotated tail (dims 4..7) is copied verbatim.
            for d in (half * 2)..hd {
                assert_eq!(got[base + d], x[base + d], "tail dim {} changed", d);
            }
        }
    }

    #[test]
    fn deltanet_step_device_matches_cpu_recurrence() {
        let dev = Device::Cpu;
        let (kd, vd) = (2usize, 3usize);
        let s_data = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6]; // (kd,vd)
        let q = [1.0f32, 2.0];
        let k = [0.5f32, -0.5];
        let v = [1.0f32, 0.0, -1.0];
        let (g, beta) = (-0.1f32, 0.7f32);
        let st = Tensor::from_slice(&s_data, (kd, vd), &dev).unwrap();
        let qt = Tensor::from_slice(&q, (kd,), &dev).unwrap();
        let kt = Tensor::from_slice(&k, (kd,), &dev).unwrap();
        let vt = Tensor::from_slice(&v, (vd,), &dev).unwrap();
        let (got_s, got_o) = deltanet_step(&st, &qt, &kt, &vt, g, beta, kd, vd).unwrap();

        // CPU reference, line-for-line with Model::deltanet_step.
        let qn = (q.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        let kn = (k.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        let qh: Vec<f32> = q.iter().map(|x| x / qn / (kd as f32).sqrt()).collect();
        let kh: Vec<f32> = k.iter().map(|x| x / kn).collect();
        let mut s = s_data;
        for x in &mut s {
            *x *= g.exp();
        }
        let mut mem = [0.0f32; 3];
        for (i, kv) in kh.iter().enumerate() {
            for j in 0..vd {
                mem[j] += s[i * vd + j] * kv;
            }
        }
        let delta: Vec<f32> = (0..vd).map(|j| (v[j] - mem[j]) * beta).collect();
        for (i, kv) in kh.iter().enumerate() {
            for j in 0..vd {
                s[i * vd + j] += kv * delta[j];
            }
        }
        let mut o = [0.0f32; 3];
        for (i, qv) in qh.iter().enumerate() {
            for j in 0..vd {
                o[j] += s[i * vd + j] * qv;
            }
        }
        let got_s = got_s.to_vec2::<f32>().unwrap();
        for i in 0..kd {
            for j in 0..vd {
                assert!((got_s[i][j] - s[i * vd + j]).abs() < 1e-5);
            }
        }
        let got_o = got_o.to_vec1::<f32>().unwrap();
        for j in 0..vd {
            assert!((got_o[j] - o[j]).abs() < 1e-5, "{} vs {}", got_o[j], o[j]);
        }
    }

    /// The batched recurrence must be numerically identical to running the
    /// original per-head `deltanet_step` for each value head. This guards the
    /// hot-path rewrite that removed nvh host syncs per layer per token.
    #[test]
    fn deltanet_all_matches_per_head() {
        let dev = Device::Cpu;
        let (nkh, nvh, kd, vd) = (2usize, 4usize, 2usize, 3usize);
        let rep = nvh / nkh;
        let sdata: Vec<f32> = (0..nvh * kd * vd)
            .map(|i| ((i * 7) % 13) as f32 / 10.0 - 0.6)
            .collect();
        let qd: Vec<f32> = (0..nkh * kd)
            .map(|i| ((i * 5) % 11) as f32 / 5.0 - 1.0)
            .collect();
        let kd_data: Vec<f32> = (0..nkh * kd)
            .map(|i| ((i * 3) % 7) as f32 / 4.0 - 0.75)
            .collect();
        let vd_data: Vec<f32> = (0..nvh * vd)
            .map(|i| ((i * 11) % 9) as f32 / 6.0 - 0.6)
            .collect();
        let gd: Vec<f32> = (0..nvh).map(|i| -0.1 - i as f32 * 0.05).collect();
        let bd: Vec<f32> = (0..nvh).map(|i| 0.2 + i as f32 * 0.1).collect();

        let st = Tensor::from_slice(&sdata, (nvh, kd, vd), &dev).unwrap();
        let qt = Tensor::from_slice(&qd, (nkh * kd,), &dev).unwrap();
        let kt = Tensor::from_slice(&kd_data, (nkh * kd,), &dev).unwrap();
        let vt = Tensor::from_slice(&vd_data, (nvh * vd,), &dev).unwrap();
        let gt = Tensor::from_slice(&gd, (nvh,), &dev).unwrap();
        let bt = Tensor::from_slice(&bd, (nvh,), &dev).unwrap();
        let (got_s, got_o) =
            deltanet_step_all(&st, &qt, &kt, &vt, &gt, &bt, nkh, nvh, kd, vd).unwrap();

        // Literal transcription of the old per-head hot loop.
        let mut ref_s = vec![0.0f32; nvh * kd * vd];
        let mut ref_o = vec![0.0f32; nvh * vd];
        for vh in 0..nvh {
            let ki = vh / rep;
            let (ns, o) = deltanet_step(
                &Tensor::from_slice(&sdata[vh * kd * vd..(vh + 1) * kd * vd], (kd, vd), &dev)
                    .unwrap(),
                &Tensor::from_slice(&qd[ki * kd..(ki + 1) * kd], (kd,), &dev).unwrap(),
                &Tensor::from_slice(&kd_data[ki * kd..(ki + 1) * kd], (kd,), &dev).unwrap(),
                &Tensor::from_slice(&vd_data[vh * vd..(vh + 1) * vd], (vd,), &dev).unwrap(),
                gd[vh],
                bd[vh],
                kd,
                vd,
            )
            .unwrap();
            let ns = ns.reshape((kd * vd,)).unwrap().to_vec1::<f32>().unwrap();
            ref_s[vh * kd * vd..(vh + 1) * kd * vd].copy_from_slice(&ns);
            ref_o[vh * vd..(vh + 1) * vd].copy_from_slice(&o.to_vec1::<f32>().unwrap());
        }
        let got_s = got_s
            .reshape((nvh * kd * vd,))
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let got_o = got_o.to_vec1::<f32>().unwrap();
        for (i, (a, b)) in got_s.iter().zip(&ref_s).enumerate() {
            assert!((a - b).abs() < 1e-5, "state[{}]: {} vs {}", i, a, b);
        }
        for (i, (a, b)) in got_o.iter().zip(&ref_o).enumerate() {
            assert!((a - b).abs() < 1e-5, "out[{}]: {} vs {}", i, a, b);
        }
    }

    /// Batched GQA must match the old per-query-head loop element for element.
    #[test]
    fn gqa_batched_matches_per_head() {
        let dev = Device::Cpu;
        let (tlen, nkv, groups, hd) = (4usize, 2usize, 2usize, 3usize);
        let nh = nkv * groups;
        // Multiples of 1/8 are exact in fp16, so cache conversion adds no noise.
        let kd_data: Vec<f16> = (0..tlen * nkv * hd)
            .map(|i| f16::from_f32(((i * 13) % 17) as f32 / 8.0 - 1.0))
            .collect();
        let vd_data: Vec<f16> = (0..tlen * nkv * hd)
            .map(|i| f16::from_f32(((i * 5) % 11) as f32 / 8.0 - 1.0))
            .collect();
        let qd: Vec<f32> = (0..nh * hd)
            .map(|i| ((i * 7) % 11) as f32 / 5.0 - 1.0)
            .collect();
        let gd: Vec<f32> = (0..nh * hd)
            .map(|i| ((i * 3) % 9) as f32 / 4.0 - 1.0)
            .collect();
        let kc = Tensor::from_slice(&kd_data, (tlen, nkv * hd), &dev).unwrap();
        let vc = Tensor::from_slice(&vd_data, (tlen, nkv * hd), &dev).unwrap();
        let q = Tensor::from_slice(&qd, (nh * hd,), &dev).unwrap();
        let gate = Tensor::from_slice(&gd, (nh * hd,), &dev).unwrap();

        let got = gqa_attention(&kc, &vc, &q, &gate, nh, nkv, hd)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let kmat_all = kc
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((tlen, nkv, hd))
            .unwrap();
        let vmat_all = vc
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((tlen, nkv, hd))
            .unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut expected = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let kh = h / groups;
            let kmat = kmat_all.narrow(1, kh, 1).unwrap().squeeze(1).unwrap();
            let vmat = vmat_all.narrow(1, kh, 1).unwrap().squeeze(1).unwrap();
            let qh = q.narrow(0, h * hd, hd).unwrap().reshape((1, hd)).unwrap();
            let mut scores = kmat
                .matmul(&qh.t().unwrap())
                .unwrap()
                .flatten_all()
                .unwrap();
            scores = scores.affine(scale as f64, 0.0).unwrap();
            let m = scores.max_keepdim(0).unwrap();
            let e = scores.broadcast_sub(&m).unwrap().exp().unwrap();
            let probs = e.broadcast_div(&e.sum_keepdim(0).unwrap()).unwrap();
            let mut out = probs
                .reshape((1, tlen))
                .unwrap()
                .matmul(&vmat)
                .unwrap()
                .flatten_all()
                .unwrap();
            let gh = gate.narrow(0, h * hd, hd).unwrap();
            let sig = gh
                .neg()
                .unwrap()
                .exp()
                .unwrap()
                .affine(1.0, 1.0)
                .unwrap()
                .recip()
                .unwrap();
            out = out.mul(&sig).unwrap();
            expected[h * hd..(h + 1) * hd].copy_from_slice(&out.to_vec1::<f32>().unwrap());
        }
        for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            assert!((a - b).abs() < 1e-4, "attn[{}]: {} vs {}", i, a, b);
        }
    }

    fn tiny_mat(dev: &Device, rows: usize, cols: usize) -> Tensor {
        let data: Vec<f16> = (0..rows * cols)
            .map(|i| f16::from_f32(((i * 7) % 13) as f32 / 10.0 - 0.6))
            .collect();
        Tensor::from_slice(&data, (rows, cols), dev).unwrap()
    }

    fn tiny_f32_mat(dev: &Device, rows: usize, cols: usize) -> Tensor {
        let data: Vec<f32> = (0..rows * cols).map(|i| (i % 7) as f32 / 20.0).collect();
        Tensor::from_slice(&data, (rows, cols), dev).unwrap()
    }

    fn tiny_vec(dev: &Device, len: usize) -> Tensor {
        let data: Vec<f32> = (0..len).map(|i| (i % 5) as f32 / 100.0).collect();
        Tensor::from_slice(&data, (len,), dev).unwrap()
    }

    /// Device weights for the tiny two-layer (linear + full attention) model.
    /// Shared by the end-to-end smoke test and the CPU↔GPU parity test.
    fn tiny_forward_fixture() -> (GpuCfg, Arc<GpuWeights>) {
        let gw = tiny_forward_weights(&Device::Cpu, 4, 8, 4);
        (gw.cfg.clone(), gw)
    }

    fn with_tiny_mtp(mut weights: Arc<GpuWeights>) -> Arc<GpuWeights> {
        let w = Arc::get_mut(&mut weights).unwrap();
        let hidden = w.cfg.hidden_size;
        let dev = &w.device;
        for map in [&mut w.mats, &mut w.vecs] {
            let draft: Vec<_> = map
                .iter()
                .filter_map(|(name, tensor)| {
                    name.strip_prefix("layers.1.")
                        .map(|name| (format!("mtp.layers.0.{name}"), tensor.clone()))
                })
                .collect();
            map.extend(draft);
        }
        // The packed target fixture has no dense down projection to copy.
        w.mats
            .entry("mtp.layers.0.mlp.down_proj".into())
            .or_insert_with(|| tiny_mat(dev, hidden, hidden));
        w.mats
            .insert("mtp.fc".into(), tiny_mat(dev, hidden, 2 * hidden));
        for name in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"] {
            w.vecs
                .insert(format!("mtp.{name}.weight"), tiny_vec(dev, hidden));
        }
        weights
    }

    fn tiny_mtp_weights(dev: &Device) -> Arc<GpuWeights> {
        with_tiny_mtp(tiny_forward_weights(dev, 4, 8, 12))
    }

    #[test]
    fn dense_batch_matches_single_rows_with_non_square_weights() {
        let dev = Device::Cpu;
        let w = tiny_mat(&dev, 7, 5);
        let x = tiny_f32_mat(&dev, 5, 3).t().unwrap();
        let batch = GpuWeights::matmul_b(&w, &x)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        for (i, row) in batch.iter().enumerate() {
            let single = GpuWeights::matmul_w(&w, &x.get(i).unwrap())
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (&a, b) in row.iter().zip(single) {
                assert!((a - b).abs() < 0.001, "{a} != {b}");
            }
        }
    }

    #[test]
    fn mtp_kv_only_commit_matches_full_draft_layers() {
        let dev = Device::Cpu;
        let mut weights = tiny_mtp_weights(&dev);
        let w = Arc::get_mut(&mut weights).unwrap();
        for map in [&mut w.mats, &mut w.vecs] {
            let second: Vec<_> = map
                .iter()
                .filter_map(|(name, tensor)| {
                    name.strip_prefix("mtp.layers.0.")
                        .map(|name| (format!("mtp.layers.1.{name}"), tensor.clone()))
                })
                .collect();
            map.extend(second);
        }
        for layers in [1, 2] {
            let mut reference = GpuRunner::new(weights.clone()).unwrap();
            reference.enable_mtp(layers, 3).unwrap();
            let mut kv_only = reference.spawn().unwrap();
            let mut previous = None;
            for (pos, token) in [0, 3, 1, 2].into_iter().enumerate() {
                reference.state.position = pos;
                kv_only.state.position = pos;
                let embedding = weights.embedding(token, DType::F32).unwrap();
                let hidden = reference
                    .mtp_step(previous.as_ref(), &embedding, (pos, None))
                    .unwrap();
                kv_only
                    .commit_mtp_kv(previous.as_ref(), &embedding, (pos, None))
                    .unwrap();
                previous = Some(hidden);
            }
            for ((rk, rv), (ak, av)) in reference
                .state
                .full
                .iter()
                .rev()
                .zip(kv_only.state.full.iter().rev())
                .take(layers)
            {
                assert_eq!(rk.to_vec2::<f16>().unwrap(), ak.to_vec2::<f16>().unwrap());
                assert_eq!(rv.to_vec2::<f16>().unwrap(), av.to_vec2::<f16>().unwrap());
            }
        }
    }

    #[test]
    fn device_mtp_preserves_target_logits_and_restores_draft_state() {
        let weights = tiny_mtp_weights(&Device::Cpu);
        let mut target = GpuRunner::new(weights.clone()).unwrap();
        let mut mtp = GpuRunner::new(weights).unwrap();
        mtp.enable_mtp(1, 3).unwrap();
        mtp.reset().unwrap();
        for runner in [&mut target, &mut mtp] {
            runner.forward_loop(&[0, 1], false).unwrap();
            runner.forward_logits(&[2], true).unwrap();
        }
        let snap = mtp.snapshot().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let draft = mtp.draft_mtp(3, 10, deadline).unwrap();
        assert_eq!(draft.len(), 3);
        assert_eq!(mtp.position(), 3);
        let mut restored = mtp.spawn().unwrap();
        restored.restore(&snap).unwrap();
        assert_eq!(restored.draft_mtp(3, 10, deadline).unwrap(), draft);
        assert_eq!(restored.draft_mtp(3, 1, deadline).unwrap().len(), 1);
        let mut logits = Vec::new();
        for runner in [&mut target, &mut mtp, &mut restored] {
            // Commit a sequence regardless of what the draft proposed.
            runner.forward_loop(&[3, 0], true).unwrap();
            logits.push(
                runner
                    .state
                    .logits
                    .as_ref()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
            );
        }
        assert_eq!(logits[0], logits[1]);
        assert_eq!(logits[1], logits[2]);
        assert_eq!(
            mtp.draft_mtp(2, 10, deadline).unwrap(),
            restored.draft_mtp(2, 10, deadline).unwrap()
        );
    }

    #[test]
    fn batched_mtp_prompt_matches_eager_draft_cache_and_continuation() {
        let weights = tiny_mtp_weights(&Device::Cpu);
        let mut eager = GpuRunner::new(weights.clone()).unwrap();
        let mut batch = GpuRunner::new(weights.clone()).unwrap();
        for runner in [&mut eager, &mut batch] {
            runner.enable_mtp(1, 3).unwrap();
        }
        let close = |a: &Tensor, b: &Tensor| {
            let values = |x: &Tensor| {
                x.to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            };
            assert_eq!(a.dims(), b.dims());
            for (a, b) in values(a).into_iter().zip(values(b)) {
                assert!((a - b).abs() < 0.002, "{a} != {b}");
            }
        };
        for (ids, need_logits) in [(&[0, 1][..], false), (&[2, 3][..], true), (&[0][..], true)] {
            eager.forward_loop(ids, need_logits).unwrap();
            if ids.len() == 1 {
                batch.forward_logits(ids, need_logits).unwrap();
            } else {
                batch.forward_chunk(ids, need_logits).unwrap();
            }
            assert_eq!(batch.position(), eager.position());
            close(
                batch.state.mtp_hidden.as_ref().unwrap(),
                eager.state.mtp_hidden.as_ref().unwrap(),
            );
            let (bk, bv) = batch.state.full.last().unwrap();
            let (ek, ev) = eager.state.full.last().unwrap();
            for (a, b) in [(bk, ek), (bv, ev)] {
                close(
                    &a.narrow(0, 0, batch.position()).unwrap(),
                    &b.narrow(0, 0, eager.position()).unwrap(),
                );
            }
            if need_logits {
                close(
                    batch.state.logits.as_ref().unwrap(),
                    eager.state.logits.as_ref().unwrap(),
                );
            } else {
                assert!(batch.state.logits.is_none());
            }
        }
        let next = weights.embedding(1, DType::F32).unwrap();
        let draft_logits = |runner: &mut GpuRunner| {
            let prev = runner.state.mtp_hidden.clone();
            let x = runner
                .mtp_step(prev.as_ref(), &next, (runner.position(), None))
                .unwrap();
            weights.linear("lm_head.weight", &x).unwrap()
        };
        close(&draft_logits(&mut batch), &draft_logits(&mut eager));
    }

    #[test]
    fn compact_deltanet_updates_replay_every_prefix_exactly() {
        let dev = Device::Cpu;
        let initial = tiny_f32_mat(&dev, 4, 2).reshape((2, 2, 2)).unwrap();
        let mut full = initial.clone();
        let mut replayed = initial;
        for i in 1..=4 {
            let q = Tensor::from_slice(&[0.1 * i as f32, 0.2], 2, &dev).unwrap();
            let k = Tensor::from_slice(&[0.3f32, 0.2 * i as f32], 2, &dev).unwrap();
            let v = Tensor::from_slice(&[0.1f32, -0.5, 0.2, 0.4], 4, &dev).unwrap();
            let g = Tensor::from_slice(&[-0.1f32, -0.5], 2, &dev).unwrap();
            let b = Tensor::from_slice(&[0.2f32, 0.75], 2, &dev).unwrap();
            let (next, _, update) =
                deltanet_step_with_update(&full, &q, &k, &v, &g, &b, 1, 2, 2, 2).unwrap();
            replayed = update.apply(&replayed).unwrap();
            full = next;
            assert_eq!(
                full.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                replayed.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
        }
    }

    #[test]
    fn device_mtp_verification_commits_only_the_matching_prefix() {
        let weights = tiny_mtp_weights(&Device::Cpu);
        for accepted in 0..=3 {
            let mut eager = GpuRunner::new(weights.clone()).unwrap();
            eager.enable_mtp(1, 3).unwrap();
            eager.forward_loop(&[0, 1, 2, 1], true).unwrap();
            let mut batch = eager.spawn().unwrap();
            batch.batched_verify = true;
            batch.restore(&eager.snapshot().unwrap()).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let draft = batch.draft_mtp(3, 3, deadline).unwrap();
            assert_eq!(draft.len(), 3);
            assert!(batch.begin_mtp_verification(3, &draft).unwrap());
            eager.forward_loop(&[3], true).unwrap();
            let compare = |batch: &GpuRunner, eager: &GpuRunner| {
                assert_eq!(batch.position(), eager.position());
                let a = batch
                    .state
                    .logits
                    .as_ref()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let b = eager
                    .state
                    .logits
                    .as_ref()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                for (a, b) in a.into_iter().zip(b) {
                    assert!((a - b).abs() < 0.006, "accepted={accepted}: {a} != {b}");
                }
            };
            compare(&batch, &eager);
            for &tok in draft.iter().take(accepted) {
                batch.forward_logits(&[tok], true).unwrap();
                eager.forward_loop(&[tok], true).unwrap();
                compare(&batch, &eager);
            }
            // Exercise both mismatch entry points: rejection during decode,
            // and rejection before a new draft (the usual generation loop).
            let next = if accepted < draft.len() {
                (draft[accepted] + 1) % 4
            } else {
                2
            };
            if accepted == 1 {
                batch.draft_mtp(next, 2, deadline).unwrap();
            }
            batch.forward_logits(&[next], true).unwrap();
            eager.forward_loop(&[next], true).unwrap();
            assert!(batch.verification.is_none());
            compare(&batch, &eager);
            batch.forward_logits(&[0], true).unwrap();
            eager.forward_loop(&[0], true).unwrap();
            compare(&batch, &eager);
        }
    }

    #[test]
    fn device_external_proposals_verify_and_rollback_without_mtp() {
        let weights = tiny_forward_weights(&Device::Cpu, 4, 4, 64);
        let mut batch = GpuRunner::new(weights.clone()).unwrap();
        let mut eager = GpuRunner::new(weights).unwrap();
        batch.batched_verify = true;
        batch.configure_external_draft(3);
        let prompt = [0, 1, 2];
        batch.forward_loop(&prompt, true).unwrap();
        eager.forward_loop(&prompt, true).unwrap();
        assert!(batch
            .begin_speculative_verification(3, &[2, 1, 0].into(), true)
            .unwrap());
        // Accept row 2 then substitute 3 for proposed row 1.
        for (i, token) in [3, 2, 3, 0].into_iter().enumerate() {
            if i != 0 {
                batch.forward_logits(&[token], true).unwrap();
            }
            eager.forward_loop(&[token], true).unwrap();
            assert_eq!(batch.position(), eager.position());
            for (a, b) in batch
                .state
                .logits
                .as_ref()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .zip(
                    eager
                        .state
                        .logits
                        .as_ref()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                )
            {
                assert!((a - b).abs() < 0.006, "{a} != {b}");
            }
            assert_eq!(batch.verification.is_some(), i < 2);
            assert!(batch.state.mtp_hidden.is_none());
        }
    }

    fn host_embed_fixture(mut weights: Arc<GpuWeights>) -> Arc<GpuWeights> {
        let w = Arc::get_mut(&mut weights).unwrap();
        let table = w.mats.remove("embed_tokens.weight").unwrap();
        let rows = table.dim(0).unwrap();
        let cols = table.dim(1).unwrap();
        let data = table
            .flatten_all()
            .unwrap()
            .to_vec1::<f16>()
            .unwrap()
            .into_iter()
            .map(f16::to_bits)
            .collect();
        w.host_embedding = Some(F16Matrix { rows, cols, data });
        weights
    }

    #[test]
    fn cpu_embedding_requires_resolvable_untied_head() {
        let dev = Device::Cpu;
        let mut mats = HashMap::new();
        let qhat = HashMap::new();
        let prefix = "model.language_model.";
        assert!(!GpuWeights::has_untied_head(prefix, &mats, &qhat));
        mats.insert(format!("{prefix}lm_head"), tiny_mat(&dev, 4, 4));
        assert!(!GpuWeights::has_untied_head(prefix, &mats, &qhat));
        mats.insert("lm_head".into(), tiny_mat(&dev, 4, 4));
        assert!(GpuWeights::has_untied_head(prefix, &mats, &qhat));
        mats.remove("lm_head");
        mats.insert(format!("{prefix}lm_head.weight"), tiny_mat(&dev, 4, 4));
        assert!(GpuWeights::has_untied_head(prefix, &mats, &qhat));
    }

    #[test]
    fn host_embedding_rows_and_decoder_match_device_table() {
        let dev = Device::Cpu;
        let device = tiny_forward_weights(&dev, 8, 8, 32);
        let host = host_embed_fixture(tiny_forward_weights(&dev, 8, 8, 32));
        for dtype in [DType::F16, DType::F32] {
            for id in 0..4 {
                assert_eq!(
                    host.embedding(id, dtype)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                    device
                        .embedding(id, dtype)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                );
            }
            let ids = [3, 0, 3, 1];
            assert_eq!(
                host.embedding_rows(&ids, dtype)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec2::<f32>()
                    .unwrap(),
                device
                    .embedding_rows(&ids, dtype)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec2::<f32>()
                    .unwrap()
            );
            assert!(host.embedding(4, dtype).is_err());
            assert!(host.embedding_rows(&[0, 4], dtype).is_err());
            assert!(host.embedding_rows(&[], dtype).is_err());
        }
        let mut a = GpuRunner::new(device).unwrap();
        let mut b = GpuRunner::new(host).unwrap();
        for (ids, logits) in [
            (&[0, 1, 2][..], false),
            (&[3, 1][..], true),
            (&[2][..], true),
        ] {
            a.forward_chunk(ids, logits).unwrap();
            b.forward_chunk(ids, logits).unwrap();
            if logits {
                assert_eq!(a.read_logits().unwrap(), b.read_logits().unwrap());
            }
        }
    }

    fn check_host_embedding_visual_prompt(dev: &Device) {
        use crate::vision::{Prompt, PromptToken};
        let prompt = Arc::new(Prompt {
            tokens: vec![
                PromptToken::Text(0),
                PromptToken::Image {
                    embedding: vec![0.1, -0.2, 0.3, -0.4],
                    cos: vec![],
                    sin: vec![],
                    deepstack: vec![vec![0.01; 4]],
                },
                PromptToken::Text(1),
            ],
            next_position: 2,
        });
        let mut a = GpuRunner::new(tiny_forward_weights(dev, 4, 8, 12)).unwrap();
        let mut b =
            GpuRunner::new(host_embed_fixture(tiny_forward_weights(dev, 4, 8, 12))).unwrap();
        a.set_visual_prompt(Some(Arc::clone(&prompt)));
        b.set_visual_prompt(Some(prompt));
        a.forward_loop(&[0, 1, 2], true).unwrap();
        b.forward_loop(&[0, 1, 2], true).unwrap();
        assert_eq!(a.read_logits().unwrap(), b.read_logits().unwrap());
    }

    #[test]
    fn host_embedding_visual_prompt_matches_device_table() {
        check_host_embedding_visual_prompt(&Device::Cpu);
    }

    /// Real loader selection, including a flat embedding and tied head.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_host_embedding_loader_tied_fallback() {
        if std::env::var("EXLLAMA_GPU_EMBEDDING_CPU").as_deref() != Ok("1") {
            return;
        }
        struct Temp(std::path::PathBuf);
        impl Drop for Temp {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = Temp(
            std::env::temp_dir().join(format!("exllama-host-embedding-{}", std::process::id())),
        );
        std::fs::create_dir_all(&dir.0).unwrap();
        let cfg = Qwen35Config {
            num_layers: 1,
            hidden_size: 4,
            vocab_size: 4,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 4,
            layer_types: vec!["full_attention".into()],
            full_attention_interval: 1,
            linear_conv_kernel_dim: 2,
            linear_key_head_dim: 1,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_value_head_dim: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            partial_rotary_factor: 0.5,
            rope_scaling: (1.0, 1.0),
            eos_token_ids: vec![],
            enable_thinking: None,
        };
        let dev = Device::new_cuda(0).unwrap();
        for untied in [false, true] {
            let mut header = serde_json::json!({"model.embed_tokens.weight":{"dtype":"F16","shape":[4,4],"data_offsets":[0,32]}});
            let mut data = Vec::new();
            for i in 0..16 {
                data.extend_from_slice(&f16::from_f32(i as f32 / 16.0).to_bits().to_le_bytes());
            }
            if untied {
                header["lm_head.weight"] =
                    serde_json::json!({"dtype":"F16","shape":[4,4],"data_offsets":[32,64]});
                for i in 0..16 {
                    data.extend_from_slice(&f16::from_f32(i as f32 / 32.0).to_bits().to_le_bytes());
                }
            }
            let header = serde_json::to_vec(&header).unwrap();
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend_from_slice(&header);
            file.extend_from_slice(&data);
            std::fs::write(dir.0.join("model.safetensors"), file).unwrap();
            let checkpoint = Checkpoint::open(&dir.0, false).unwrap();
            let selection = WeightSelection {
                include: &|_| true,
                embeddings: &["model.embed_tokens.weight"],
            };
            let weights = GpuWeights::build(
                &checkpoint,
                &selection,
                "model.language_model.",
                &cfg,
                1,
                &[1.0],
                &[0.0],
                1,
                &dev,
                true,
                true,
            )
            .unwrap();
            assert_eq!(weights.host_embedding.is_some(), untied);
            assert_eq!(weights.embedding_table().is_some(), !untied);
            let embedding = weights.embedding(3, DType::F32).unwrap();
            assert_eq!(
                embedding.to_vec1::<f32>().unwrap(),
                vec![0.75, 0.8125, 0.875, 0.9375]
            );
            assert_eq!(
                weights.linear("lm_head.weight", &embedding).unwrap().dims(),
                &[4]
            );
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_host_embedding_matches_and_disables_graph() {
        let dev = Device::new_cuda(0).unwrap();
        let device = tiny_forward_weights(&dev, 4, 8, 12);
        let host = host_embed_fixture(tiny_forward_weights(&dev, 4, 8, 12));
        for dtype in [DType::F16, DType::F32] {
            let ids = [3, 0, 2, 1, 3];
            assert_eq!(
                host.embedding_rows(&ids, dtype)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec2::<f32>()
                    .unwrap(),
                device
                    .embedding_rows(&ids, dtype)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec2::<f32>()
                    .unwrap()
            );
        }
        let mut a = GpuRunner::new(device).unwrap();
        let mut b = GpuRunner::new(host).unwrap();
        assert!(!b.graph_decode);
        for (ids, need_logits) in [
            (&[0, 1, 2][..], false),
            (&[3, 1][..], true),
            (&[2][..], true),
        ] {
            a.forward_chunk(ids, need_logits).unwrap();
            b.forward_chunk(ids, need_logits).unwrap();
            if need_logits {
                assert_eq!(a.read_logits().unwrap(), b.read_logits().unwrap());
            }
        }
        check_ragged_decode_batch(
            host_embed_fixture(tiny_forward_weights(&dev, 4, 8, 8)),
            0.005,
        );
        check_host_embedding_visual_prompt(&dev);
        let mut a = GpuRunner::new(tiny_mtp_weights(&dev)).unwrap();
        let mut b = GpuRunner::new(host_embed_fixture(tiny_mtp_weights(&dev))).unwrap();
        a.enable_mtp(1, 3).unwrap();
        b.enable_mtp(1, 3).unwrap();
        for (ids, need_logits) in [
            (&[0, 1, 2][..], false),
            (&[3, 1][..], true),
            (&[2][..], true),
        ] {
            a.forward_chunk(ids, need_logits).unwrap();
            b.forward_chunk(ids, need_logits).unwrap();
            if need_logits {
                assert_eq!(a.read_logits().unwrap(), b.read_logits().unwrap());
            }
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        assert_eq!(
            a.draft_mtp(3, 3, deadline).unwrap(),
            b.draft_mtp(3, 3, deadline).unwrap()
        );
    }

    #[test]
    fn host_embedding_grouped_decode_and_mtp_continuation() {
        check_ragged_decode_batch(
            host_embed_fixture(tiny_forward_weights(&Device::Cpu, 4, 8, 8)),
            0.3,
        );
        let mut a = GpuRunner::new(tiny_mtp_weights(&Device::Cpu)).unwrap();
        let mut b = GpuRunner::new(host_embed_fixture(tiny_mtp_weights(&Device::Cpu))).unwrap();
        a.enable_mtp(1, 3).unwrap();
        b.enable_mtp(1, 3).unwrap();
        for (ids, need_logits) in [
            (&[0, 1, 2][..], false),
            (&[3, 1][..], true),
            (&[2][..], true),
        ] {
            a.forward_chunk(ids, need_logits).unwrap();
            b.forward_chunk(ids, need_logits).unwrap();
            if need_logits {
                assert_eq!(a.read_logits().unwrap(), b.read_logits().unwrap());
            }
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        assert_eq!(
            a.draft_mtp(3, 3, deadline).unwrap(),
            b.draft_mtp(3, 3, deadline).unwrap()
        );
    }

    fn tiny_forward_weights(
        dev: &Device,
        hidden: usize,
        intermediate: usize,
        ctx: usize,
    ) -> Arc<GpuWeights> {
        tiny_forward_weights_with_head_dim(dev, hidden, intermediate, ctx, 4)
    }

    fn tiny_forward_weights_with_head_dim(
        dev: &Device,
        hidden: usize,
        intermediate: usize,
        ctx: usize,
        hd: usize,
    ) -> Arc<GpuWeights> {
        let cfg = GpuCfg {
            num_layers: 2,
            hidden_size: hidden,
            vocab_size: 4,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: hd,
            layer_types: vec!["linear_attention".into(), "full_attention".into()],
            full_attention_interval: 1,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 2,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_value_head_dim: 2,
            rms_norm_eps: 1e-6,
            context_size: ctx,
            // Partial rotary (rotary=2 < head_dim=4) — the real-model case.
            // A full-rotation fixture would not exercise the unrotated tail.
            rope_half: 1,
            recurrent_fp16: false,
        };
        let mut mats = HashMap::new();
        let mut vecs = HashMap::new();
        let m = |name: &str, r: usize, c: usize, mats: &mut HashMap<String, Tensor>| {
            mats.insert(name.to_string(), tiny_mat(dev, r, c));
        };
        let v = |name: &str, n: usize, vecs: &mut HashMap<String, Tensor>| {
            vecs.insert(name.to_string(), tiny_vec(dev, n));
        };

        m("embed_tokens.weight", 4, hidden, &mut mats);
        m("lm_head.weight", 4, hidden, &mut mats);
        // Layer 0: linear attention (key_dim=4, val_dim=8, conv_dim=16, hist=3).
        m("layers.0.linear_attn.in_proj_qkv", 16, hidden, &mut mats);
        m("layers.0.linear_attn.in_proj_z", 8, hidden, &mut mats);
        m("layers.0.linear_attn.in_proj_b", 4, hidden, &mut mats);
        m("layers.0.linear_attn.in_proj_a", 4, hidden, &mut mats);
        m("layers.0.linear_attn.out_proj", hidden, 8, &mut mats);
        m("layers.0.mlp.gate_proj", intermediate, hidden, &mut mats);
        m("layers.0.mlp.up_proj", intermediate, hidden, &mut mats);
        m("layers.0.mlp.down_proj", hidden, intermediate, &mut mats);
        // Layer 1: full attention (two query/gate heads, one KV head).
        m("layers.1.self_attn.q_proj", 4 * hd, hidden, &mut mats);
        m("layers.1.self_attn.k_proj", hd, hidden, &mut mats);
        m("layers.1.self_attn.v_proj", hd, hidden, &mut mats);
        m("layers.1.self_attn.o_proj", hidden, 2 * hd, &mut mats);
        m("layers.1.mlp.gate_proj", intermediate, hidden, &mut mats);
        m("layers.1.mlp.up_proj", intermediate, hidden, &mut mats);
        m("layers.1.mlp.down_proj", hidden, intermediate, &mut mats);

        for name in [
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.1.input_layernorm.weight",
            "layers.1.post_attention_layernorm.weight",
            "norm.weight",
        ] {
            v(name, hidden, &mut vecs);
        }
        v("layers.0.linear_attn.conv1d.weight", 64, &mut vecs);
        v("layers.0.linear_attn.A_log", 4, &mut vecs);
        v("layers.0.linear_attn.dt_bias", 4, &mut vecs);
        v("layers.0.linear_attn.norm.weight", 2, &mut vecs);
        v("layers.1.self_attn.q_norm.weight", hd, &mut vecs);
        v("layers.1.self_attn.k_norm.weight", hd, &mut vecs);

        Arc::new(GpuWeights {
            device: dev.clone(),
            prefix: String::new(),
            cfg,
            mats,
            qhat: HashMap::new(),
            vecs,
            norm1: HashMap::new(),
            rope_cos: tiny_f32_mat(dev, ctx, 1),
            rope_sin: tiny_f32_mat(dev, ctx, 1),
            host_embedding: None,
        })
    }

    fn tiny_packed_weights(dev: &Device, ctx: usize) -> Arc<GpuWeights> {
        tiny_packed_weights_with_head_dim(dev, ctx, 4)
    }

    fn tiny_packed_weights_with_head_dim(dev: &Device, ctx: usize, hd: usize) -> Arc<GpuWeights> {
        let mut weights = tiny_forward_weights_with_head_dim(dev, 128, 128, ctx, hd);
        let w = Arc::get_mut(&mut weights).unwrap();
        let layout = PackedLayout {
            k: 128,
            n: 128,
            tiles_k: 8,
            tiles_n: 8,
            words_per_tile: 48,
            k_bits_int: 3,
            k_half: false,
        };
        let codebook = Codebook::Mul1;
        let lut = crate::exl3::codebook_lut_f32(codebook);
        let (lut_i8, w_scale) = crate::exl3::codebook_lut_i8(codebook);
        let lut = Tensor::from_vec(lut, (65536,), dev).unwrap();
        let i8_len = lut_i8.len();
        let lut_i8 = Tensor::from_vec(lut_i8, (i8_len,), dev).unwrap();
        let mut rng = crate::rng::Rng::new(42);
        for name in ["layers.0.mlp.gate_proj", "layers.1.mlp.down_proj"] {
            assert!(w.mats.remove(name).is_some());
            let count = layout.tiles_k * layout.tiles_n * layout.words_per_tile / 2;
            let words: Vec<u32> = (0..count)
                .map(|_| (rng.next_f64() * 4294967296.0) as u32)
                .collect();
            let signs: Vec<f32> = (0..128)
                .map(|_| if rng.next_f64() < 0.5 { 1.0 } else { -1.0 })
                .collect();
            let suh = Tensor::from_vec(signs, (128,), dev).unwrap();
            let svh = suh.flip(&[0]).unwrap();
            w.qhat.insert(
                name.into(),
                QuantWeight::Packed {
                    trellis: Tensor::from_vec(words, (count,), dev).unwrap(),
                    lut: lut.clone(),
                    lut_i8: lut_i8.clone(),
                    w_scale,
                    suh_f16: suh.to_dtype(DType::F16).unwrap(),
                    svh_f16: svh.contiguous().unwrap().to_dtype(DType::F16).unwrap(),
                    suh,
                    svh,
                    codebook,
                    layout,
                },
            );
        }
        assert!(!w.all_dense());
        assert!(w.supports_packed_prefill());
        weights
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_quantized_kv_eager_prefill_ragged_decode_and_snapshot() {
        let dev = Device::new_cuda(0).unwrap();
        let mode = "4:6".parse().unwrap();
        let compare = |got: &[f32], expected: &[f32]| {
            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(expected) {
                assert!((g - e).abs() < 0.025 + 0.002 * e.abs(), "{g} != {e}");
            }
        };
        for weights in [
            tiny_forward_weights_with_head_dim(&dev, 16, 16, 16, 32),
            tiny_packed_weights_with_head_dim(&dev, 16, 32),
        ] {
            let mut chunk = GpuRunner::new_with_kv(weights, mode).unwrap();
            assert!(!chunk.graph_decode);
            assert!(chunk.state.full.is_empty());
            assert_eq!(chunk.state.quantized_full.len(), 1);
            let mut seq = chunk.spawn().unwrap();
            assert_eq!(seq.kv_cache_mode, mode);
            // Avoid differences from FA2 in the chunk-vs-loop comparison.
            chunk.flash_prefill = false;
            chunk.forward_chunk(&[0, 1], false).unwrap();
            chunk.forward_chunk(&[2, 3, 0], true).unwrap();
            seq.forward_loop(&[0, 1, 2, 3, 0], true).unwrap();
            compare(&chunk.read_logits().unwrap(), &seq.read_logits().unwrap());

            // Five rows give an odd number of FP16 scales in the snapshot.
            let snap = chunk.snapshot().unwrap();
            let mut restored = chunk.spawn().unwrap();
            restored.restore(&snap).unwrap();
            assert_eq!(restored.position(), 5);
            assert_eq!(
                chunk.read_logits().unwrap(),
                restored.read_logits().unwrap()
            );
            let expected = chunk.forward(&[1]).unwrap();
            assert_eq!(expected, restored.forward(&[1]).unwrap());
            restored.reset().unwrap();
            restored.restore(&snap).unwrap();
            assert_eq!(expected, restored.forward(&[1]).unwrap());

            let expected_a = chunk.forward(&[0]).unwrap();
            chunk.restore(&snap).unwrap();
            let expected_b = chunk.forward(&[2]).unwrap();
            let mut b = restored.spawn().unwrap();
            b.restore(&snap).unwrap();
            GpuRunner::advance_decode_batch(&mut [&mut b, &mut restored], &[2, 0]).unwrap();
            assert_eq!((b.position(), restored.position()), (6, 7));
            compare(&b.read_logits().unwrap(), &expected_b);
            compare(&restored.read_logits().unwrap(), &expected_a);

            // Reuse a dirty cache from position zero. If FA2 is available,
            // also exercise the staged, contiguous FP16 views on that path.
            let mut clean = restored.spawn().unwrap();
            restored.reset().unwrap();
            assert_eq!(restored.position(), 0);
            let prompt = [3, 1, 0];
            restored.forward_chunk(&prompt, true).unwrap();
            clean.forward_chunk(&prompt, true).unwrap();
            assert_eq!(
                restored.read_logits().unwrap(),
                clean.read_logits().unwrap()
            );
        }
    }

    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn paged_replay_fixture(context: usize) -> crate::model::Model {
        let dev = Device::new_cuda(0).unwrap();
        let weights = with_tiny_mtp(tiny_packed_weights_with_head_dim(&dev, context, 32));
        let pages = context.div_ceil(crate::kv_pages::PAGE_ROWS);
        let mut runner =
            GpuRunner::new_with_pages(weights, "4:6".parse().unwrap(), pages, 1).unwrap();
        runner.enable_mtp(1, 3).unwrap();
        Box::new(crate::model::qwen35::Qwen35::with_test_gpu(runner, context))
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_paged_kv_chunked_prefill_ragged_decode_and_snapshot() {
        let dev = Device::new_cuda(0).unwrap();
        let page = crate::kv_pages::PAGE_ROWS;
        let weights = tiny_forward_weights_with_head_dim(&dev, 16, 16, page * 2 + 16, 32);
        let prompt: Vec<_> = (0..page - 2).map(|p| (p % 4) as u32).collect();
        for mode in [KvCacheMode::Fp16, "4:6".parse().unwrap()] {
            let mut a = GpuRunner::new_with_pages(weights.clone(), mode, 7, 0).unwrap();
            let mut b = a.spawn().unwrap();
            let mut ea = GpuRunner::new_with_kv(weights.clone(), mode).unwrap();
            let mut eb = ea.spawn().unwrap();
            assert!(a.state.full.is_empty() && a.state.quantized_full.is_empty());
            a.flash_prefill = false;
            ea.flash_prefill = false;
            a.forward_chunk(&prompt, false).unwrap(); // physical page 0
            ea.forward_chunk(&prompt, false).unwrap();
            assert_eq!(b.forward(&[3]).unwrap(), eb.forward(&[3]).unwrap()); // page 1
            a.forward_chunk(&[3, 0, 2, 1], true).unwrap(); // crosses into page 2
            ea.forward_chunk(&[3, 0, 2, 1], true).unwrap();
            assert_eq!(a.read_logits().unwrap(), ea.read_logits().unwrap());

            let snap = a.snapshot().unwrap();
            let mut resumed = a.spawn().unwrap();
            resumed.restore(&snap).unwrap(); // independent physical pages
            a.reset().unwrap();
            a.forward_chunk(&prompt, false).unwrap(); // overwrite a recycled page
            GpuRunner::advance_decode_batch(&mut [&mut b, &mut resumed], &[2, 1]).unwrap();
            GpuRunner::advance_decode_batch(&mut [&mut eb, &mut ea], &[2, 1]).unwrap();
            assert_eq!(b.read_logits().unwrap(), eb.read_logits().unwrap());
            assert_eq!(resumed.read_logits().unwrap(), ea.read_logits().unwrap());
            assert_eq!(resumed.forward(&[0]).unwrap(), ea.forward(&[0]).unwrap());
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_paged_kv_mtp_rejection_releases_page_and_preserves_continuation() {
        let dev = Device::new_cuda(0).unwrap();
        let page = crate::kv_pages::PAGE_ROWS;
        let weights = with_tiny_mtp(tiny_packed_weights_with_head_dim(&dev, page + 16, 32));
        let prompt: Vec<_> = (0..page - 2).map(|p| (p % 4) as u32).collect();
        let block = [2, 1, 0, 3];
        for mode in [KvCacheMode::Fp16, "4:6".parse().unwrap()] {
            let mut a = GpuRunner::new_with_pages(weights.clone(), mode, 2, 1).unwrap();
            let mut expected = GpuRunner::new_with_kv(weights.clone(), mode).unwrap();
            for runner in [&mut a, &mut expected] {
                runner.packed_verify = true;
                runner.enable_mtp(1, 3).unwrap();
                runner.flash_prefill = false;
                runner.forward_chunk(&prompt, true).unwrap();
                let deadline = Instant::now() + Duration::from_secs(30);
                assert_eq!(runner.draft_mtp(block[0], 3, deadline).unwrap().len(), 3);
                runner
                    .score_mtp_block(block.to_vec(), Some(4), false)
                    .unwrap();
                // Reject the first proposal. The cursor is still in the
                // first page after the committed seed token.
                assert!(!runner.consume_verified_row(3).unwrap());
                assert_eq!(runner.position(), page - 1);
            }
            let mut b = a.spawn().unwrap();
            b.forward(&[0]).unwrap(); // claim the released speculative page
            assert_eq!(a.forward(&[3]).unwrap(), expected.forward(&[3]).unwrap());
            assert_eq!(a.position(), page);
            let previous = a.read_logits().unwrap();
            assert!(a
                .forward(&[1])
                .unwrap_err()
                .contains("paged KV pool exhausted"));
            assert_eq!(a.position(), page);
            assert_eq!(a.read_logits().unwrap(), previous);
            b.reset().unwrap();
            assert_eq!(a.forward(&[1]).unwrap(), expected.forward(&[1]).unwrap());
            assert_eq!(a.forward(&[0]).unwrap(), expected.forward(&[0]).unwrap());
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_compact_state_ram_and_ssd_round_trip() {
        let dev = Device::new_cuda(0).expect("CUDA device required");
        let mut weights = tiny_forward_weights(&dev, 16, 16, 32);
        Arc::get_mut(&mut weights).unwrap().cfg.recurrent_fp16 = true;
        let start = || GpuRunner::new_with_pages(weights.clone(), KvCacheMode::Fp16, 1, 0).unwrap();
        let mut source = start();
        let tokens = vec![1, 2, 0, 3, 0];
        source.forward(&tokens).unwrap();
        let pos = source.position();
        let budget = Arc::new(crate::kv_ram::Budget::new(1 << 20));
        let ram = source.offload_to_ram(&budget).unwrap().unwrap();
        let disk = source.export_disk_kv(pos).unwrap();
        assert!(disk.tensors.iter().any(
            |t| t.role == crate::kv_disk::Role::Conv && t.dtype == crate::kv_disk::DType::Bf16
        ));
        let root = crate::testutil::TempDir::new();
        let key = crate::kv_disk::Key {
            fingerprint: vec![1],
            tokens,
        };
        let mut store = crate::kv_disk::Store::open(&root.0, 1 << 20).unwrap();
        assert!(store.put(&key, &disk).unwrap());
        let expected = source.forward(&[2, 1]).unwrap();
        drop(source);
        let mut resumed = start();
        resumed.restore_from_ram(&ram).unwrap();
        assert_eq!(resumed.export_disk_kv(pos).unwrap(), disk);
        assert_eq!(resumed.forward(&[2, 1]).unwrap(), expected);
        let mut reopened = start();
        reopened
            .import_disk_kv(pos, &store.get(&key).unwrap().unwrap())
            .unwrap();
        assert_eq!(reopened.export_disk_kv(pos).unwrap(), disk);
        assert_eq!(reopened.forward(&[2, 1]).unwrap(), expected);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_paged_kv_ssd_reopen_restores_mtp_and_continuation() {
        let dev = Device::new_cuda(0).unwrap();
        let context = crate::kv_pages::PAGE_ROWS + 24;
        let weights = with_tiny_mtp(tiny_packed_weights_with_head_dim(&dev, context, 32));
        let root = crate::testutil::TempDir::new();
        for (i, mode) in [KvCacheMode::Fp16, "4:6".parse().unwrap()]
            .into_iter()
            .enumerate()
        {
            let start = || {
                let mut runner = GpuRunner::new_with_pages(weights.clone(), mode, 2, 1).unwrap();
                runner.enable_mtp(1, 3).unwrap();
                assert!(runner.enable_kv_replay());
                runner
            };
            let mut runner = start();
            let key = crate::kv_disk::Key {
                fingerprint: vec![i as u8],
                tokens: (0..context - 13).map(|p| (p % 4) as u32).collect(),
            };
            for chunk in key.tokens.chunks(32) {
                runner.forward_chunk(chunk, true).unwrap();
            }
            let position = runner.position();
            let saved = runner.export_disk_kv(position).unwrap();
            let logits = runner.read_logits().unwrap();
            let deadline = Instant::now() + Duration::from_secs(30);
            let draft = runner.draft_mtp(2, 3, deadline).unwrap();
            let expected = runner.forward(&[2, 1, 0]).unwrap();
            drop(runner);
            assert!(crate::kv_disk::Store::open(&root.0, 8 << 20)
                .unwrap()
                .put(&key, &saved)
                .unwrap());
            // No old model arena or store handle survives this point.
            let restored = crate::kv_disk::Store::open(&root.0, 8 << 20)
                .unwrap()
                .get(&key)
                .unwrap()
                .unwrap();
            let mut runner = start();
            runner.import_disk_kv(position, &restored).unwrap();
            assert_eq!(runner.position(), position);
            assert_eq!(runner.read_logits().unwrap(), logits);
            assert_eq!(runner.draft_mtp(2, 3, deadline).unwrap(), draft);
            assert_eq!(runner.forward(&[2, 1, 0]).unwrap(), expected);
        }
    }

    fn check_packed_prefill(dev: &Device) {
        let weights = tiny_packed_weights(dev, 6);
        let mut batch = GpuRunner::new(weights.clone()).unwrap();
        let mut eager = GpuRunner::new(weights).unwrap();
        // Batched prefill is FP32 even with FP16 eager decode configured.
        batch.activation_dtype = DType::F16;
        eager.activation_dtype = DType::F32;
        let check_logits = |got: &GpuRunner, expected: &GpuRunner| {
            let got = got.state.logits.as_ref().unwrap().to_vec1::<f32>().unwrap();
            let expected = expected
                .state
                .logits
                .as_ref()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (g, e) in got.iter().zip(expected) {
                assert!(
                    (g - e).abs() <= 0.02 + e.abs() * 0.01,
                    "batched={g}, eager={e}"
                );
            }
        };
        batch.forward_chunk(&[0, 1], false).unwrap();
        eager.forward_loop(&[0, 1], false).unwrap();
        assert!(batch.state.logits.is_none());
        batch.forward_chunk(&[2, 1, 3], true).unwrap();
        eager.forward_loop(&[2, 1, 3], true).unwrap();
        assert_eq!(batch.position(), 5);
        check_logits(&batch, &eager);
        // Match the default mixed-precision pipeline: FP16 decode consumes
        // the states written by the preceding FP32 batched or eager chunks.
        eager.activation_dtype = DType::F16;
        batch.forward_loop(&[0], true).unwrap();
        eager.forward_loop(&[0], true).unwrap();
        check_logits(&batch, &eager);
    }

    #[test]
    fn packed_batched_prefill_matches_per_token_on_cpu() {
        check_packed_prefill(&Device::Cpu);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_packed_batched_prefill_matches_per_token() {
        if candle_core::utils::cuda_is_available() {
            check_packed_prefill(&Device::new_cuda(0).unwrap());
        }
    }

    /// Force the same inputs regardless of either sampler's choices.
    /// A direct state retained at the chosen prefix inside that *same* packed
    /// forward is the oracle; a separate eager pass would mix rounding
    /// differences into the rollback check.
    fn check_forced_mtp_prefixes(
        r: &mut GpuRunner,
        prompt: &[u32],
        ids: [u32; 4],
        replacement: u32,
    ) {
        for width in [4, 2, 3, 4] {
            check_forced_mtp_width(r, prompt, &ids[..width], replacement);
        }
    }

    fn check_forced_mtp_width(r: &mut GpuRunner, prompt: &[u32], ids: &[u32], replacement: u32) {
        assert!(!r.weights.all_dense());
        assert!(r.weights.supports_packed_prefill());
        assert!(r.mtp_layers > 0);
        for accepted in 0..ids.len() {
            let keep = accepted + 1; // includes the already committed first token
            r.reset().unwrap();
            // Deliberately keep the existing eager prompt path.
            r.forward_loop(prompt, true).unwrap();
            let start = r.position();
            let mut conv_oracle: Vec<_> = r
                .state
                .linear
                .iter()
                .map(|(conv, pos, _)| {
                    (
                        conv.to_dtype(DType::F32).unwrap().to_vec2::<f32>().unwrap(),
                        *pos,
                    )
                })
                .collect();
            let deadline = Instant::now() + Duration::from_secs(30);
            // Compute the first draft KV row as normal; replace the sampled
            // continuation with known proposals. Their KV rows must be repaired
            // if accepted, exactly as with a real multi-token draft.
            assert_eq!(r.draft_mtp(ids[0], 3, deadline).unwrap().len(), 3);
            r.verification_oracle_prefix = Some(keep);
            r.score_mtp_block(ids.to_vec(), GpuRunner::verification_tile(), true)
                .unwrap();
            r.verification_oracle_prefix = None;
            let confidence = r.proposal_confidence().unwrap();
            let scored = r.verification.as_ref().unwrap();
            assert_eq!(confidence.len(), ids.len() - 1);
            for (row, (&token, &actual)) in ids[1..].iter().zip(&confidence).enumerate() {
                let logits = scored.logits.get(row).unwrap();
                let expected = softmax_last_dim(&logits, 0)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()[token as usize];
                assert!((actual - expected).abs() < 1e-6);
            }

            let keep_kv = |runner: &mut GpuRunner| -> Vec<_> {
                (0..runner.state.full_layer_count() - runner.mtp_layers)
                    .map(|layer| {
                        let (k, v) = runner.state.attention_kv(layer, start + keep).unwrap();
                        (k.to_vec2::<f16>().unwrap(), v.to_vec2::<f16>().unwrap())
                    })
                    .collect()
            };
            let expected_kv = keep_kv(r);
            let scored = r.verification.as_ref().unwrap();
            let expected_states: Vec<_> = scored
                .linear
                .iter()
                .map(|layer| layer.oracle_state.clone().unwrap())
                .collect();
            for ((conv, slot), layer) in conv_oracle.iter_mut().zip(&scored.linear) {
                let seq = layer
                    .conv_sequence
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec2::<f32>()
                    .unwrap();
                // Independent ring simulation: append each accepted new row
                // to the original physical ring, rather than taking a window.
                for row in &seq[conv.len()..conv.len() + keep] {
                    conv[*slot].clone_from(row);
                    *slot = (*slot + 1) % conv.len();
                }
            }
            let expected_logits = scored.logits.clone();
            let expected_hidden = scored.hidden.clone();
            for (row, &token) in ids[..keep].iter().enumerate() {
                if row != 0 {
                    r.forward_logits(&[token], true).unwrap();
                }
                assert_eq!(r.position(), start + row + 1);
                assert_eq!(
                    r.state.logits.as_ref().unwrap().to_vec1::<f32>().unwrap(),
                    expected_logits.get(row).unwrap().to_vec1::<f32>().unwrap()
                );
                assert_eq!(
                    r.state
                        .mtp_hidden
                        .as_ref()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                    expected_hidden.get(row).unwrap().to_vec1::<f32>().unwrap()
                );
            }
            if keep != ids.len() {
                assert_ne!(ids[keep], replacement);
                // Exercise the same mismatch dispatch as forward_logits, but
                // inspect the exact state before feeding the replacement row.
                assert!(!r.consume_verified_row(replacement).unwrap());
            }
            assert!(r.verification.is_none());
            assert_eq!(r.position(), start + keep);
            assert!(
                keep_kv(r) == expected_kv,
                "target KV changed at prefix {keep}"
            );
            let mut max_state_error = 0.0f32;
            for (layer, (((conv, slot, state), expected), (expected_conv, expected_slot))) in r
                .state
                .linear
                .iter()
                .zip(expected_states)
                .zip(conv_oracle)
                .enumerate()
            {
                assert_eq!(*slot, expected_slot, "layer {layer}, prefix {keep}");
                assert_eq!(
                    conv.to_dtype(DType::F32).unwrap().to_vec2::<f32>().unwrap(),
                    expected_conv,
                    "layer {layer}, prefix {keep}"
                );
                let flat = |x: &Tensor| {
                    x.to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                };
                let expected = expected.to_dtype(state.dtype()).unwrap();
                let actual = flat(state);
                let expected = flat(&expected);
                let max_error = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                max_state_error = max_state_error.max(max_error);
                assert!(
                    max_error
                        <= if state.dtype() == DType::F16 {
                            0.001
                        } else {
                            0.0
                        },
                    "recurrent state differs at layer {layer}, prefix {keep}: max={max_error}"
                );
            }
            // Continue through the slots previously written by the rejected
            // suffix and ensure the runner still produces finite logits.
            r.forward_loop(&[replacement, ids[0], ids[1]], true)
                .unwrap();
            assert_eq!(r.position(), start + keep + 3);
            assert!(r
                .state
                .logits
                .as_ref()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite()));
            eprintln!("[packed MTP parity] state within storage tolerance after accepting {accepted}/3 proposals max_error={max_state_error:.9}");
        }
    }

    fn check_synthetic_packed_mtp(dev: &Device, mode: KvCacheMode) {
        let hd = if mode == KvCacheMode::Fp16 { 4 } else { 32 };
        let weights = with_tiny_mtp(tiny_packed_weights_with_head_dim(dev, 16, hd));
        let mut r = GpuRunner::new_with_kv(weights, mode).unwrap();
        r.enable_mtp(1, 3).unwrap();
        let prompt = [1, 2, 0, 3, 1];
        check_forced_mtp_prefixes(&mut r, &prompt, [2, 1, 0, 3], 2);

        // Same committed history, different rejected suffix. Keep both
        // blocks four rows so this exercises causality, not GEMV/GEMM parity.
        let mut continuations = Vec::new();
        for block in [[2, 1, 0, 3], [2, 1, 3, 0]] {
            r.reset().unwrap();
            r.forward_loop(&prompt, true).unwrap();
            let deadline = Instant::now() + Duration::from_secs(30);
            r.draft_mtp(block[0], 3, deadline).unwrap();
            r.score_mtp_block(block.to_vec(), GpuRunner::verification_tile(), true)
                .unwrap();
            r.forward_logits(&[1], true).unwrap(); // accept the second row
            r.forward_logits(&[2], true).unwrap(); // reject via normal dispatch
            r.forward_logits(&[0], true).unwrap(); // overwrite another stale slot
            continuations.push(r.state.logits.as_ref().unwrap().to_vec1::<f32>().unwrap());
        }
        assert_eq!(
            continuations[0], continuations[1],
            "rejected suffix affected continuation"
        );
    }

    #[test]
    fn packed_mtp_forced_prefix_parity_on_cpu_device() {
        check_synthetic_packed_mtp(&Device::Cpu, KvCacheMode::Fp16);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_quantized_kv_mtp_forced_prefixes_and_rejected_suffix() {
        check_synthetic_packed_mtp(&Device::new_cuda(0).unwrap(), "4:6".parse().unwrap());
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_quantized_kv_mtp_draft_snapshot_and_verification_dispatch() {
        let dev = Device::new_cuda(0).unwrap();
        let mut weights = with_tiny_mtp(tiny_packed_weights_with_head_dim(&dev, 16, 32));
        let w = Arc::get_mut(&mut weights).unwrap();
        w.cfg.vocab_size = 128;
        w.mats
            .insert("embed_tokens.weight".into(), tiny_mat(&dev, 128, 128));
        w.mats.remove("lm_head.weight").unwrap();
        let name = "layers.0.mlp.gate_proj";
        let head = w.qhat.remove(name).unwrap();
        w.qhat.insert("lm_head.weight".into(), head);
        w.mats.insert(name.into(), tiny_mat(&dev, 128, 128));
        let mut runner = GpuRunner::new_with_kv(weights, "4:6".parse().unwrap()).unwrap();
        runner.packed_verify = true;
        runner.enable_mtp(1, 3).unwrap();
        assert_eq!(runner.state.full_layer_count(), 2);
        assert!(runner.state.full.is_empty());
        runner.forward_chunk(&[0, 1, 2, 1, 3], true).unwrap();
        let snap = runner.snapshot().unwrap();
        let mut restored = runner.spawn().unwrap();
        restored.restore(&snap).unwrap();
        assert_eq!(
            runner.read_logits().unwrap(),
            restored.read_logits().unwrap()
        );
        // Run with EXLLAMA_MTP_VERIFY_GRAPH=1 to cover replay through
        // production dispatch; the default run covers opt-out.
        restored.verify_tail_failed = true;
        for seed in [1, 76] {
            let start = runner.position();
            let deadline = Instant::now() + Duration::from_secs(30);
            let proposals = runner.draft_mtp(seed, 3, deadline).unwrap();
            assert_eq!(proposals.len(), 3);
            assert_eq!(proposals, restored.draft_mtp(seed, 3, deadline).unwrap());
            assert!(runner.begin_mtp_verification(seed, &proposals).unwrap());
            assert!(restored.begin_mtp_verification(seed, &proposals).unwrap());
            assert!(runner.verify_target_graph.is_none());
            let pending = runner.verification.as_ref().unwrap();
            let ordinary = restored.verification.as_ref().unwrap();
            for (a, b) in [
                (&pending.hidden, &ordinary.hidden),
                (&pending.logits, &ordinary.logits),
            ] {
                assert_eq!(a.to_vec2::<f32>().unwrap(), b.to_vec2::<f32>().unwrap());
            }
            for token in [proposals[0], proposals[1], (proposals[2] + 1) % 128] {
                runner.forward_logits(&[token], true).unwrap();
                restored.forward_logits(&[token], true).unwrap();
                assert_eq!(
                    runner.read_logits().unwrap(),
                    restored.read_logits().unwrap()
                );
            }
            assert_eq!(runner.position(), start + 4);
            assert!(runner.verification.is_none());
            assert!(runner.read_logits().unwrap().iter().all(|v| v.is_finite()));
        }
        if crate::fused::mtp_verify_graph_enabled() {
            assert_eq!(runner.verify_tail_graph.as_ref().unwrap().replays, 1);
        } else {
            assert!(runner.verify_tail_graph.is_none());
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_verify_tail_graph_replays_changed_hidden() {
        let dev = Device::new_cuda(0).unwrap();
        let mut weights = tiny_packed_weights(&dev, 16);
        let w = Arc::get_mut(&mut weights).unwrap();
        w.cfg.vocab_size = 128;
        w.mats.remove("lm_head.weight").unwrap();
        let packed = w.qhat.remove("layers.0.mlp.gate_proj").unwrap();
        w.qhat.insert("lm_head.weight".into(), packed);
        let mut r = GpuRunner::new(weights).unwrap();
        let tile = Some(4);
        let mut prev = None;
        let mut retained = None;
        for value in [0.25f32, -0.5, 0.125] {
            let x = Tensor::full(value, (4, r.weights.cfg.hidden_size), &dev).unwrap();
            let expected = r
                .weights
                .rms_norm_with(&x, &r.weights.norm1("norm.weight").unwrap())
                .unwrap();
            let expected_logits = r
                .weights
                .linear_batch_with_tile("lm_head.weight", &expected, tile)
                .unwrap();
            let (hidden, logits) = r
                .score_verify_tail_graphed(&x, tile)
                .expect("graph must handle the fixed shape");
            assert_eq!(
                hidden.to_vec2::<f32>().unwrap(),
                expected.to_vec2::<f32>().unwrap()
            );
            let actual = logits.to_vec2::<f32>().unwrap();
            assert_eq!(actual, expected_logits.to_vec2::<f32>().unwrap());
            assert_ne!(prev.as_ref(), Some(&actual));
            prev = Some(actual.clone());
            if let Some((saved, values)) = retained.replace((logits, actual)) {
                assert_eq!(
                    saved.to_vec2::<f32>().unwrap(),
                    values,
                    "replay overwrote scored logits"
                );
            }
        }
        assert_eq!(r.verify_tail_graph.as_ref().unwrap().replays, 2);
        let short = Tensor::zeros((3, r.weights.cfg.hidden_size), DType::F32, &dev).unwrap();
        assert!(r.score_verify_tail_graphed(&short, tile).is_none());
        assert_eq!(r.verify_tail_graph.as_ref().unwrap().replays, 2);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_packed_mtp_forced_prefix_parity() {
        check_synthetic_packed_mtp(&Device::new_cuda(0).unwrap(), KvCacheMode::Fp16);
    }

    #[cfg(feature = "gpu-cuda")]
    fn check_target_graph_prefixes(
        r: &mut GpuRunner,
        prompt: &[u32],
        ids: [u32; 4],
        replacement: u32,
    ) {
        let mut reference = GpuRunner::new(r.weights.clone()).unwrap();
        reference.enable_mtp(r.mtp_layers, 3).unwrap();
        reference.verify_target_reference = true;
        let tile = GpuRunner::verification_tile();
        let flat = |x: &Tensor| x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for runner in [&mut *r, &mut reference] {
            runner.reset().unwrap();
            runner.forward_loop(prompt, true).unwrap();
        }
        for (step, accepted) in [0, 0, 1, 2, 3].into_iter().enumerate() {
            let mut block = ids;
            if step % 2 == 1 {
                block.swap(2, 3);
            }
            for runner in [&mut *r, &mut reference] {
                assert!(runner.verify_target_extent(4, tile).is_some());
                runner
                    .draft_mtp(ids[0], 3, Instant::now() + Duration::from_secs(30))
                    .unwrap();
                runner.score_mtp_block(block.to_vec(), tile, true).unwrap();
            }
            let scored = |runner: &GpuRunner| flat(&runner.verification.as_ref().unwrap().logits);
            assert_eq!(
                scored(r),
                scored(&reference),
                "target graph changed scored logits"
            );
            for runner in [&mut *r, &mut reference] {
                for &token in &block[1..accepted + 1] {
                    assert!(runner.consume_verified_row(token).unwrap());
                }
                assert!(!runner.consume_verified_row(replacement).unwrap());
                runner.forward_logits(&[replacement], true).unwrap();
            }
            assert_eq!(r.position(), reference.position());
            let kv_prefix = |x: &Tensor| {
                x.narrow(0, 0, r.position())
                    .unwrap()
                    .to_vec2::<f16>()
                    .unwrap()
            };
            for ((k, v), (expected_k, expected_v)) in r.state.full.iter().zip(&reference.state.full)
            {
                assert_eq!(kv_prefix(k), kv_prefix(expected_k));
                assert_eq!(kv_prefix(v), kv_prefix(expected_v));
            }
            assert_eq!(
                flat(r.state.logits.as_ref().unwrap()),
                flat(reference.state.logits.as_ref().unwrap())
            );
            for ((conv, slot, state), (expected_conv, expected_slot, expected_state)) in
                r.state.linear.iter().zip(&reference.state.linear)
            {
                assert_eq!(slot, expected_slot);
                assert_eq!(flat(conv), flat(expected_conv));
                assert_eq!(flat(state), flat(expected_state));
            }
        }
        assert_eq!(
            r.verify_target_graph
                .as_ref()
                .expect("target graph captured")
                .replays,
            4
        );
        let snapshot = r.snapshot().unwrap();
        // Exercise server-style migration: restore (and destroy the graph)
        // on a thread that has never bound the CUDA context.
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    r.restore(&snapshot).unwrap();
                    assert!(r.verify_target_graph.is_none());
                    r.reset().unwrap();
                })
                .join()
                .unwrap();
        });
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_verify_target_graph_replays_forced_prefixes() {
        if crate::fused::mtp_target_graph_mode() != 1 {
            return;
        }
        let dev = Device::new_cuda(0).unwrap();
        let mut runner = GpuRunner::new(with_tiny_mtp(tiny_packed_weights(&dev, 32))).unwrap();
        runner.enable_mtp(1, 3).unwrap();
        check_target_graph_prefixes(&mut runner, &[1, 2, 0], [2, 1, 0, 3], 2);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL and a CUDA device with room for an oracle state"]
    fn cuda_real_packed_mtp_forced_prefix_parity() {
        let dir =
            std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("set the checkpoint directory");
        assert!(matches!(
            crate::compute::init("gpu", 4),
            crate::compute::Backend::Gpu
        ));
        let compact = std::env::var("MATCHED_MTP_COMPACT").as_deref() == Ok("1");
        let mut model = crate::model::load_with_kv(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            crate::kv_cache_quant::Mode::Fp16,
            None,
            false,
            Some(3),
            crate::vision::Mode::Off,
            None,
            compact,
        )
        .unwrap();
        let tokenizer =
            crate::tokenizer::Tokenizer::load(&format!("{dir}/tokenizer.json")).unwrap();
        let prompt = tokenizer.encode("Write a fantasy story about a clockmaker who discovers that one of her clocks is counting backward.\nThe workshop was silent.").unwrap();
        // Force a real checkpoint's token IDs, independent of any eager or
        // packed greedy choice. The alternate must not match any proposal.
        let ids = tokenizer
            .encode("The dust motes danced through the workshop in the moonlight.")
            .unwrap();
        let ids: [u32; 4] = ids[..4].try_into().unwrap();
        let replacement = tokenizer.encode(" rain").unwrap()[0];
        assert!(!ids[1..].contains(&replacement));
        let qwen = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap();
        let runner = qwen.cuda_runner_for_test();
        check_forced_mtp_prefixes(runner, &prompt, ids, replacement);
        if crate::fused::mtp_verify_graph_enabled() {
            let graph = runner
                .verify_tail_graph
                .as_ref()
                .expect("verification tail graph");
            assert_eq!(graph.replays, 3);
            let mut other_tail = ids;
            other_tail.swap(2, 3);
            let mut continuations = Vec::new();
            // Shift the absolute position from the capture's position too.
            let prompt = &prompt[..prompt.len() - 1];
            for block in [ids, other_tail] {
                runner.reset().unwrap();
                runner.forward_loop(prompt, true).unwrap();
                runner
                    .draft_mtp(block[0], 3, Instant::now() + Duration::from_secs(30))
                    .unwrap();
                runner
                    .score_mtp_block(block.to_vec(), GpuRunner::verification_tile(), true)
                    .unwrap();
                runner.forward_logits(&[block[1]], true).unwrap();
                runner.forward_logits(&[replacement], true).unwrap();
                continuations.push(
                    runner
                        .state
                        .logits
                        .as_ref()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                );
            }
            assert_eq!(
                continuations[0], continuations[1],
                "graph replay leaked a rejected token"
            );
            assert_eq!(runner.verify_tail_graph.as_ref().unwrap().replays, 5);
        }
        if crate::fused::mtp_target_graph_mode() == 1
            && runner
                .verify_target_extent(4, GpuRunner::verification_tile())
                .is_some()
        {
            check_target_graph_prefixes(runner, &prompt, ids, replacement);
        }
    }

    /// Compare eager and packed target math from a common reconstructed history.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires 27B checkpoint, MATCHED_MTP_FIXED_HISTORY and MATCHED_MTP_FIXED_OUTPUT"]
    fn cuda_real_mtp_fixed_history_compare() {
        use crate::chat::{ChatFormat, Message};
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let fixture = std::env::var("MATCHED_MTP_FIXED_HISTORY").expect("serving JSON");
        let output = std::env::var("MATCHED_MTP_FIXED_OUTPUT").expect("output path");
        let capture_real = std::env::var("MATCHED_GDN_REAL_CAPTURE").as_deref() == Ok("1");
        if capture_real {
            gdn_scan::PROTOTYPE_REAL_METRICS.lock().unwrap().clear();
        }
        let data: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture).unwrap()).unwrap();
        assert_eq!(data["mtp"], false, "expected MTP-off fixture");
        let ids: Vec<u32> = data["results"][1]["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert!(ids.len() >= 37);
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let compact = std::env::var("MATCHED_MTP_PROBE_FP32_STATE").as_deref() != Ok("1");
        let mut model = crate::model::load_with_kv(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            crate::kv_cache_quant::Mode::Fp16,
            None,
            false,
            Some(3),
            crate::vision::Mode::Off,
            None,
            compact,
        )
        .unwrap();
        let tokenizer =
            crate::tokenizer::Tokenizer::load(&format!("{dir}/tokenizer.json")).unwrap();
        let prompt = ChatFormat::Qwen35.render(
            vec![Message {
                role: "user".into(),
                content: "Explain how a bicycle works, describing the roles of its components."
                    .into(),
                ..Default::default()
            }],
            None,
            false,
        );
        let prompt = tokenizer.encode(&prompt).unwrap();
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let expected_activation =
            if std::env::var("EXLLAMA_PACKED_FP16_ACTIVATIONS").as_deref() == Ok("0") {
                DType::F32
            } else {
                DType::F16
            };
        assert_eq!(r.activation_dtype, expected_activation);
        assert_eq!(
            r.state.linear[0].2.dtype(),
            if compact { DType::F16 } else { DType::F32 }
        );
        let mut results = Vec::new();
        let mut eager_states = Vec::new();
        let mut eager_logits = Vec::new();
        let mut initial_states = Vec::new();
        let mut initial_positions = Vec::new();
        let mut initial_kv = Vec::new();
        for packed in [false, true] {
            r.reset().unwrap();
            r.forward_chunk(&prompt, true).unwrap();
            r.forward_loop(&ids[..33], true).unwrap();
            let start = r.position();
            let mut initial_state_max = 0.0f32;
            let mut initial_kv_max = 0.0f32;
            for (i, (conv, pos, state)) in r.state.linear.iter().enumerate() {
                if packed {
                    assert_eq!(
                        *pos, initial_positions[i],
                        "initial ring position layer {i}"
                    );
                } else {
                    initial_positions.push(*pos);
                }
                let values: Vec<f32> = [conv, state]
                    .into_iter()
                    .flat_map(|t| {
                        t.to_dtype(DType::F32)
                            .unwrap()
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<f32>()
                            .unwrap()
                    })
                    .collect();
                if packed {
                    initial_state_max = initial_state_max.max(
                        values
                            .iter()
                            .zip(&initial_states[i])
                            .map(|(a, b): (&f32, &f32)| (a - b).abs())
                            .fold(0.0f32, f32::max),
                    );
                } else {
                    initial_states.push(values);
                }
            }
            for i in 0..r.state.full_layer_count() - r.mtp_layers {
                let (k, v) = r.state.attention_kv(i, start).unwrap();
                let values: Vec<f32> = [k, v]
                    .into_iter()
                    .flat_map(|t| {
                        t.to_dtype(DType::F32)
                            .unwrap()
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<f32>()
                            .unwrap()
                    })
                    .collect();
                if packed {
                    initial_kv_max = initial_kv_max.max(
                        values
                            .iter()
                            .zip(&initial_kv[i])
                            .map(|(a, b): (&f32, &f32)| (a - b).abs())
                            .fold(0.0f32, f32::max),
                    );
                } else {
                    initial_kv.push(values);
                }
            }
            let drafts = r
                .draft_mtp(ids[33], 3, Instant::now() + Duration::from_secs(30))
                .unwrap();
            let logits = if packed {
                r.score_mtp_block(ids[33..37].to_vec(), GpuRunner::verification_tile(), false)
                    .unwrap();
                r.verification
                    .as_ref()
                    .unwrap()
                    .logits
                    .get(3)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            } else {
                r.forward_loop(&ids[33..37], true).unwrap();
                r.state
                    .logits
                    .as_ref()
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            };
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let top: Vec<_> = order[..5]
                .iter()
                .map(|&i| serde_json::json!({"id":i,"logit":logits[i]}))
                .collect();
            let mut layers = Vec::new();
            if packed {
                for (i, ((_, _, state), expected)) in
                    r.state.linear.iter().zip(&eager_states).enumerate()
                {
                    let a = state
                        .to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    let b: &Vec<f32> = expected;
                    let max = a
                        .iter()
                        .zip(b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    let rms = (a
                        .iter()
                        .zip(b)
                        .map(|(x, y)| f64::from(x - y).powi(2))
                        .sum::<f64>()
                        / a.len() as f64)
                        .sqrt();
                    layers.push(serde_json::json!({"linear_layer":i,"max_abs":max,"rms":rms}));
                }
            } else {
                for (_, _, state) in &r.state.linear {
                    eager_states.push(
                        state
                            .to_dtype(DType::F32)
                            .unwrap()
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<f32>()
                            .unwrap(),
                    );
                }
                eager_logits = logits.clone();
            }
            let logits_max = if packed {
                logits
                    .iter()
                    .zip(&eager_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
            } else {
                0.0
            };
            results.push(serde_json::json!({"mode":if packed {"packed"}else{"eager"},"start_position":start,"initial_linear_state_max_abs":initial_state_max,"initial_kv_max_abs":initial_kv_max,"drafts":drafts,"block":&ids[33..37],"top":top,"candidate_3566":logits[3566],"candidate_20434":logits[20434],"logits_max_abs":logits_max,"linear_state_differences":layers}));
        }
        std::fs::write(output, serde_json::to_vec_pretty(&serde_json::json!({"prompt_tokens":prompt.len(),"history":&ids[..37],"recurrent_state":if compact {"fp16"} else {"fp32"},"eager_activations":format!("{:?}",r.activation_dtype),"results":results})).unwrap()).unwrap();
        eprintln!("MTP_FIXED_HISTORY_COMPLETE layers={}", eager_states.len());
        if capture_real {
            let metrics = gdn_scan::PROTOTYPE_REAL_METRICS.lock().unwrap();
            assert_eq!(metrics.len(), 3, "expected three captured GDN layers");
            assert_eq!(
                metrics.iter().map(|m| m.layer).collect::<Vec<_>>(),
                [0, 32, 60]
            );
            for m in metrics.iter() {
                let max = m
                    .output
                    .max(m.state)
                    .max(m.replay)
                    .max(m.replacement_output)
                    .max(m.replacement_state);
                assert!(
                    max <= 0.001,
                    "real prototype screening failed at layer {}: {m:?}",
                    m.layer
                );
            }
            eprintln!("GDN_REAL_PROTOTYPE_COMPLETE layers=3");
        }
    }

    /// Localize the real 27B near-tie without conflating it with a different
    /// sampled prefix. Force the first rejection and the same replacement,
    /// then compare the states that predict the third output token.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires the 27B EXL3 checkpoint in EXLLAMA_TEST_PACKED_MTP_MODEL"]
    fn cuda_real_packed_mtp_near_tie_trace() {
        use crate::chat::{ChatFormat, Message};
        let dir =
            std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("set the checkpoint directory");
        assert!(matches!(
            crate::compute::init("gpu", 4),
            crate::compute::Backend::Gpu
        ));
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            Some(3),
            crate::vision::Mode::Off,
        )
        .unwrap();
        let tokenizer =
            crate::tokenizer::Tokenizer::load(&format!("{dir}/tokenizer.json")).unwrap();
        let prompt = ChatFormat::Qwen35.render(vec![Message {
            role: "user".into(),
            content: "Write a 500-word fantasy story about a clockmaker who discovers that one of her clocks is counting backward. Start directly with the story.".into(),
            ..Default::default()
        }], None, false);
        let prompt = tokenizer.encode(&prompt).unwrap();
        assert_eq!(prompt.len(), 42, "unexpected trace prompt tokenization");
        assert_eq!(tokenizer.encode("The dust").unwrap(), [760, 15333]);
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let capture = |r: &mut GpuRunner, run: &dyn Fn(&mut GpuRunner)| {
            r.layer_trace = Some(Vec::new());
            run(r);
            let trace: Vec<_> = r
                .layer_trace
                .take()
                .unwrap()
                .into_iter()
                .map(|(label, x)| {
                    (
                        label,
                        x.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap(),
                    )
                })
                .collect();
            let logits = r.state.logits.as_ref().unwrap().to_vec1::<f32>().unwrap();
            let guess = crate::engine::argmax(&logits);
            (trace, [logits[3724], logits[303]], guess)
        };
        let eager_first = |r: &mut GpuRunner| r.forward_logits(&[760], true).unwrap();
        let eager_second = |r: &mut GpuRunner| r.forward_logits(&[15333], true).unwrap();
        for dtype in [DType::F16, DType::F32] {
            r.activation_dtype = dtype;
            r.reset().unwrap();
            r.forward_loop(&prompt, true).unwrap();
            let reference = [capture(r, &eager_first), capture(r, &eager_second)];
            for tile in [4, 5] {
                r.reset().unwrap();
                r.forward_loop(&prompt, true).unwrap();
                r.draft_mtp(760, 3, Instant::now() + Duration::from_secs(30))
                    .unwrap();
                let batch_first = |r: &mut GpuRunner| {
                    r.score_mtp_block(vec![760, 8598, 303, 279], Some(tile), true)
                        .unwrap();
                };
                let batch = [capture(r, &batch_first), capture(r, &eager_second)];
                assert!(r.verification.is_none());
                for (step, ((ref_trace, ref_pair, ref_guess), (trace, pair, guess))) in
                    reference.iter().zip(&batch).enumerate()
                {
                    assert_eq!(ref_trace.len(), trace.len());
                    eprintln!("[near tie] eager={dtype:?} tile={tile} after_token={} eager_pair={ref_pair:?} batch_pair={pair:?} eager_argmax={ref_guess} batch_argmax={guess}", step + 1);
                    for (i, ((label, expected), (name, actual))) in
                        ref_trace.iter().zip(trace).enumerate()
                    {
                        assert_eq!(label, name);
                        assert_eq!(expected.len(), actual.len());
                        let (mut max, mut sq, mut norm, mut fp16_diff) = (0f32, 0f64, 0f64, 0usize);
                        for (&a, &b) in expected.iter().zip(actual) {
                            assert!(a.is_finite() && b.is_finite());
                            max = max.max((a - b).abs());
                            sq += (f64::from(a) - f64::from(b)).powi(2);
                            norm += f64::from(a).powi(2);
                            fp16_diff += usize::from(
                                f16::from_f32(a).to_bits() != f16::from_f32(b).to_bits(),
                            );
                        }
                        let relative = (sq / norm.max(f64::MIN_POSITIVE)).sqrt();
                        eprintln!("[layer diff] eager={dtype:?} tile={tile} step={step} milestone={i} {label}: max_abs={max:.5e} relative_rms={relative:.5e} fp16_diff={fp16_diff}/{}", expected.len());
                    }
                }
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_paired_gate_up_dispatch_and_fallback() {
        let dev = Device::new_cuda(0).unwrap();
        let mut weights = tiny_packed_weights(&dev, 32);
        let w = Arc::get_mut(&mut weights).unwrap();
        let gate = "layers.0.mlp.gate_proj";
        let up = "layers.0.mlp.up_proj";
        let x = Tensor::ones(128, DType::F16, &dev).unwrap();
        // Mixed packed/dense and the original 3-bpw weight cannot pair.
        assert!(w.try_paired_linears(gate, up, &x).unwrap().is_none());
        let layout = PackedLayout {
            k: 128,
            n: 128,
            tiles_k: 8,
            tiles_n: 8,
            words_per_tile: 64,
            k_bits_int: 4,
            k_half: false,
        };
        let make_weight = |seed: u32| {
            let count = layout.tiles_k * layout.tiles_n * 32;
            let words: Vec<u32> = (0..count)
                .map(|i| (i as u32).wrapping_mul(0x9e37_79b9).wrapping_add(seed))
                .collect();
            let lut = crate::exl3::codebook_lut_f32(Codebook::Mul1);
            let (lut_i8, w_scale) = crate::exl3::codebook_lut_i8(Codebook::Mul1);
            let suh = Tensor::ones(128, DType::F32, &dev).unwrap();
            let svh = if seed == 1 {
                suh.clone()
            } else {
                suh.neg().unwrap()
            };
            QuantWeight::Packed {
                trellis: Tensor::from_vec(words, count, &dev).unwrap(),
                lut: Tensor::from_vec(lut, 65536, &dev).unwrap(),
                lut_i8: Tensor::from_vec(lut_i8.clone(), lut_i8.len(), &dev).unwrap(),
                w_scale,
                suh_f16: suh.to_dtype(DType::F16).unwrap(),
                svh_f16: svh.to_dtype(DType::F16).unwrap(),
                suh,
                svh,
                codebook: Codebook::Mul1,
                layout,
            }
        };
        w.mats.remove(up);
        w.qhat.insert(gate.into(), make_weight(1));
        w.qhat.insert(up.into(), make_weight(2));
        let (g, u) = w
            .try_paired_linears(gate, up, &x)
            .unwrap()
            .expect("eligible");
        if GpuWeights::upstream_fp32_gemv_enabled() && GpuWeights::upstream_pair_gemv_enabled() {
            let (r0, r1) = w.linear_gate_up(gate, up, &x).unwrap();
            for (a, b) in [(&g, r0), (&u, r1)] {
                assert_eq!(
                    a.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap(),
                    b.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap()
                );
            }
        }
        for (name, result) in [(gate, g), (up, u)] {
            let separate = w.linear(name, &x).unwrap();
            // Imported single and pair take identical math when flags are enabled.
            if GpuWeights::upstream_fp32_gemv_enabled() {
                assert_eq!(
                    result
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                    separate
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                );
            }
        }
        let QuantWeight::Packed { codebook, .. } = w.qhat.get_mut(up).unwrap() else {
            unreachable!()
        };
        *codebook = Codebook::Mcg;
        assert!(w.try_paired_linears(gate, up, &x).unwrap().is_none());
        // An existing dense alias wins, as in linear(); neither packed weight
        // may shadow it. Also preserve missing-weight error behavior.
        w.mats.insert(gate.into(), tiny_mat(&dev, 128, 128));
        assert!(w.try_paired_linears(gate, up, &x).unwrap().is_none());
        assert!(w.linear_gate_up(gate, "missing", &x).is_err());
        let (g, u) = w.linear_gate_up(gate, up, &x).unwrap();
        assert_eq!(
            g.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap(),
            w.linear(gate, &x)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        );
        assert_eq!(
            u.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap(),
            w.linear(up, &x)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        );
    }

    /// Real embedding rows: compare existing device views with host-row upload.
    /// A small repeatedly used host subset is optimistic about CPU cache behavior.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL and CUDA"]
    fn cuda_real_host_embedding_rehearsal() {
        use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        let dir =
            std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("EXLLAMA_TEST_PACKED_MTP_MODEL");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let runner = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &runner.weights;
        let table = w.embedding_table().expect("GPU embedding");
        let vocab = table.dim(0).unwrap();
        let hidden = table.dim(1).unwrap();
        let ids: Vec<usize> = (0..64).map(|i| (i * 3571 + 9419) % vocab).collect();
        let rows: Vec<Vec<f16>> = ids
            .iter()
            // Candle host readback copies the backing storage; materialize the
            // selected row first so this does not download the full table.
            .map(|&i| {
                table
                    .get(i)
                    .unwrap()
                    .force_contiguous()
                    .unwrap()
                    .to_vec1::<f16>()
                    .unwrap()
            })
            .collect();
        let Device::Cuda(device) = &w.device else {
            panic!("CUDA model required")
        };
        let stream = device.cuda_stream();
        for dtype in [DType::F16, DType::F32] {
            let device_row = |i: usize| {
                table
                    .get(ids[i % ids.len()])
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            let host_row = |i: usize| {
                Tensor::from_slice(&rows[i % rows.len()], hidden, &w.device)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            for i in 0..ids.len() {
                assert_eq!(
                    device_row(i)
                        .force_contiguous()
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                    host_row(i)
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                );
            }
            for i in 0..8 {
                device_row(i);
                host_row(i);
            }
            let mut wall = [Vec::new(), Vec::new()];
            let mut events = [Vec::new(), Vec::new()];
            for rep in 0..7 {
                for leg in [rep % 2, 1 - rep % 2] {
                    stream.synchronize().unwrap();
                    let begin = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                    let now = Instant::now();
                    for i in 0..128 {
                        if leg == 0 {
                            device_row(i);
                        } else {
                            host_row(i);
                        }
                    }
                    let end = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                    let event = f64::from(begin.elapsed_ms(&end).unwrap()) * 1000.0 / 128.0;
                    wall[leg].push(now.elapsed().as_secs_f64() * 1_000_000.0 / 128.0);
                    events[leg].push(event);
                }
            }
            for x in &mut wall {
                x.sort_by(f64::total_cmp);
            }
            for x in &mut events {
                x.sort_by(f64::total_cmp);
            }
            eprintln!("HOST_EMBED vocab={vocab} hidden={hidden} dtype={dtype:?} gpu_wall_us={:?} host_wall_us={:?} gpu_event_us={:?} host_event_us={:?} parity=true",wall[0],wall[1],events[0],events[1]);
        }
    }

    /// Matched one-launch vs two-launch real gate/up, not a serving benchmark.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL and CUDA"]
    fn cuda_real_gate_up_pair_benchmark() {
        use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        let dir =
            std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("EXLLAMA_TEST_PACKED_MTP_MODEL");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let runner = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &runner.weights;
        let QuantWeight::Packed {
            trellis: gt,
            suh_f16: gs,
            svh_f16: gv,
            layout: gl,
            codebook: gc,
            ..
        } = w.q("layers.20.mlp.gate_proj").expect("gate")
        else {
            panic!("packed gate required")
        };
        let QuantWeight::Packed {
            trellis: ut,
            suh_f16: us,
            svh_f16: uv,
            layout: ul,
            codebook: uc,
            ..
        } = w.q("layers.20.mlp.up_proj").expect("up")
        else {
            panic!("packed up required")
        };
        assert_eq!(
            (gl.k, gl.n, gl.words_per_tile, gc.id()),
            (ul.k, ul.n, ul.words_per_tile, uc.id())
        );
        assert_eq!((gl.words_per_tile, gc.id()), (64, 2));
        let Device::Cuda(device) = &w.device else {
            panic!("CUDA model required")
        };
        let stream = device.cuda_stream();
        let x: Vec<f32> = (0..gl.k)
            .map(|i| (((i * 13) % 31) as f32 - 15.0) / 32.0)
            .collect();
        let x = Tensor::from_vec(x, (gl.k,), &w.device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let mut oracle_rows = Vec::new();
        for split in [1, 4, 8] {
            let single = || {
                (
                    upstream_fp32_gemv::try_gemv_split(gt, &x, gs, gv, *gl, gc.id(), split)
                        .unwrap()
                        .unwrap(),
                    upstream_fp32_gemv::try_gemv_split(ut, &x, us, uv, *ul, uc.id(), split)
                        .unwrap()
                        .unwrap(),
                )
            };
            let pair = || {
                upstream_fp32_gemv_pair::pair(
                    &x,
                    gt,
                    ut,
                    gs,
                    us,
                    gv,
                    uv,
                    *gl,
                    *ul,
                    gc.id(),
                    uc.id(),
                    split,
                )
                .unwrap()
                .unwrap()
            };
            for _ in 0..8 {
                single();
                pair();
            }
            let (g, u) = single();
            let (gp, up) = pair();
            if std::env::var_os("MATCHED_PAIR_OUTPUT").is_some() {
                for (name, tensor) in [
                    ("layers.20.mlp.gate_proj", &gp),
                    ("layers.20.mlp.up_proj", &up),
                ] {
                    oracle_rows.push(serde_json::json!({"name":name,"split":split,"k":gl.k,"n":gl.n,"words":gl.words_per_tile,"output":tensor.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap()}));
                }
            }
            for (a, b) in [(g, gp), (u, up)] {
                assert_eq!(
                    a.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap(),
                    b.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap()
                );
            }
            let mut timings = [Vec::new(), Vec::new()];
            for rep in 0..7 {
                for i in [rep % 2, 1 - rep % 2] {
                    let begin = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                    for _ in 0..32 {
                        if i == 0 {
                            single();
                        } else {
                            pair();
                        }
                    }
                    let end = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                    timings[i].push(f64::from(begin.elapsed_ms(&end).unwrap()) * 1000.0 / 32.0);
                }
            }
            for t in &mut timings {
                t.sort_by(f64::total_cmp);
            }
            eprintln!(
                "PAIR_BENCH {}x{} split={split} single_us={:?} pair_us={:?} outputs_equal=true",
                gl.k, gl.n, timings[0], timings[1]
            );
        }
        if let Some(path) = std::env::var_os("MATCHED_PAIR_OUTPUT") {
            std::fs::write(
                path,
                serde_json::to_vec(&serde_json::json!({"results":oracle_rows})).unwrap(),
            )
            .unwrap();
        }
    }

    /// Reused split scratch vs fresh allocation, with the same real weight and input.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL and CUDA"]
    fn cuda_real_gemv_scratch_reuse_benchmark() {
        use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        let dir =
            std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("EXLLAMA_TEST_PACKED_MTP_MODEL");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let runner = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &runner.weights;
        let QuantWeight::Packed {
            trellis,
            suh_f16,
            svh_f16,
            layout,
            codebook,
            ..
        } = w.q("layers.0.linear_attn.in_proj_qkv").expect("QKV")
        else {
            panic!("packed QKV required")
        };
        assert_eq!(codebook.id(), 2);
        let Device::Cuda(device) = &w.device else {
            panic!("CUDA model required")
        };
        let stream = device.cuda_stream();
        let x: Vec<f32> = (0..layout.k)
            .map(|i| (((i * 13) % 31) as f32 - 15.0) / 32.0)
            .collect();
        let x = Tensor::from_vec(x, (layout.k,), &w.device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let split = 4;
        let mut scratch = device.alloc_zeros::<u32>(8192 + split * layout.n).unwrap();
        let mut run = |reuse| {
            if reuse {
                upstream_fp32_gemv::try_gemv_split_reusing(
                    trellis,
                    &x,
                    suh_f16,
                    svh_f16,
                    *layout,
                    codebook.id(),
                    split,
                    &mut scratch,
                )
            } else {
                upstream_fp32_gemv::try_gemv_split(
                    trellis,
                    &x,
                    suh_f16,
                    svh_f16,
                    *layout,
                    codebook.id(),
                    split,
                )
            }
            .unwrap()
            .expect("eligible QKV")
        };
        for _ in 0..8 {
            run(false);
            run(true);
        }
        let fresh = run(false)
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let reused = run(true)
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(fresh, reused);
        let mut timings = [Vec::new(), Vec::new()];
        for rep in 0..7 {
            for i in [rep % 2, 1 - rep % 2] {
                let begin = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                for _ in 0..64 {
                    run(i == 1);
                }
                let end = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                timings[i].push(f64::from(begin.elapsed_ms(&end).unwrap()) * 1000.0 / 64.0);
            }
        }
        for t in &mut timings {
            t.sort_by(f64::total_cmp);
        }
        eprintln!(
            "REUSE_BENCH {}x{} split={split} fresh_us={:?} reuse_us={:?} outputs_equal=true",
            layout.k, layout.n, timings[0], timings[1]
        );
    }

    /// Re-run the captured layer-27 K/V inputs with the test-only GEMM grid.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL and MATCHED_KV_PROBE_OUTPUT; exclusive CUDA device"]
    fn cuda_real_layer27_kv_grid_probe() {
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let fixture_path = std::env::var("MATCHED_KV_PROBE_INPUT").expect("trace path");
        let output = std::env::var("MATCHED_KV_PROBE_OUTPUT").expect("output path");
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture_path).unwrap()).unwrap();
        let trace = fixture["stage_trace"].as_array().expect("stage trace");
        let vector = |label: &str| -> Vec<f32> {
            trace
                .iter()
                .find(|row| row[0].as_str() == Some(label))
                .unwrap_or_else(|| panic!("missing {label}"))[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        };
        let input = vector("selected full normalized input");
        assert_eq!(input.len(), 5120);
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let runner = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &runner.weights;
        let x = Tensor::from_vec(input, (5120,), &w.device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let mut results = Vec::new();
        for (name, label) in [
            ("layers.27.self_attn.k_proj", "selected full k projection"),
            ("layers.27.self_attn.v_proj", "selected full v projection"),
        ] {
            let QuantWeight::Packed {
                layout, codebook, ..
            } = w.q(name).unwrap()
            else {
                panic!("expected packed projection")
            };
            assert_eq!(
                (
                    layout.k,
                    layout.n,
                    layout.k_bits_int,
                    layout.k_half,
                    codebook.id()
                ),
                (5120, 1024, 5, false, 2)
            );
            let expected = vector(label);
            let mut first: Option<Vec<f32>> = None;
            for _ in 0..64 {
                let y = w
                    .linear(name, &x)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                if let Some(previous) = &first {
                    assert_eq!(
                        &y, previous,
                        "{name} varied across identical repeated launches"
                    );
                } else {
                    first = Some(y);
                }
            }
            let values = first.unwrap();
            let differing = values.iter().zip(&expected).filter(|(a, b)| a != b).count();
            eprintln!("KV_GRID_PROBE name={name} repeat=64 capture_differing={differing}");
            results.push(
                serde_json::json!({"name":name,"output":values,"capture_differing":differing}),
            );
        }
        std::fs::write(
            output,
            serde_json::to_vec(&serde_json::json!({"results":results})).unwrap(),
        )
        .unwrap();
    }

    /// Rehearse wider K with explicit splits; the serving path stays unchanged.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL and MATCHED_LONG_K_OUTPUT; exclusive CUDA device"]
    fn cuda_real_long_k_gemv_rehearsal() {
        use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let output = std::env::var("MATCHED_LONG_K_OUTPUT").expect("output path");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let runner = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &runner.weights;
        let Device::Cuda(device) = &w.device else {
            panic!("CUDA model required")
        };
        let stream = device.cuda_stream();
        let name = "layers.10.mlp.down_proj";
        let QuantWeight::Packed {
            trellis,
            lut,
            suh,
            svh,
            suh_f16,
            svh_f16,
            codebook,
            layout,
            ..
        } = w.q(name).unwrap()
        else {
            panic!("packed weight required")
        };
        assert_eq!(
            (
                layout.k,
                layout.n,
                layout.k_bits_int,
                layout.k_half,
                codebook.id()
            ),
            (17408, 5120, 4, false, 2)
        );
        let x: Vec<f32> = (0..layout.k)
            .map(|i| (((i * 13) % 31) as f32 - 15.0) / 32.0)
            .collect();
        let x = Tensor::from_vec(x, (layout.k,), &w.device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let run = |split: usize| {
            if split == 0 {
                crate::fused::exllama_gemv(
                    trellis,
                    &x,
                    suh,
                    svh,
                    suh_f16,
                    svh_f16,
                    lut,
                    codebook.id(),
                    *layout,
                )
                .unwrap()
            } else {
                upstream_fp32_gemv::try_gemv_split_long_k_for_test(
                    trellis,
                    &x,
                    suh_f16,
                    svh_f16,
                    *layout,
                    codebook.id(),
                    split,
                )
                .unwrap()
                .expect("eligible long K")
            }
        };
        for split in [1, 2] {
            assert!(upstream_fp32_gemv::try_gemv_split_long_k_for_test(
                trellis,
                &x,
                suh_f16,
                svh_f16,
                *layout,
                codebook.id(),
                split
            )
            .unwrap()
            .is_none());
        }
        assert!(
            upstream_fp32_gemv::try_gemv_split(
                trellis,
                &x,
                suh_f16,
                svh_f16,
                *layout,
                codebook.id(),
                4
            )
            .unwrap()
            .is_none(),
            "ordinary explicit-split adapter must retain its long-K fallback"
        );
        for split in [0, 3, 4, 8, 16] {
            for _ in 0..4 {
                run(split);
            }
        }
        stream.synchronize().unwrap();
        let mut timings = vec![Vec::new(); 5];
        let splits = [0, 3, 4, 8, 16];
        for rep in 0..5 {
            for offset in 0..splits.len() {
                let index = (rep + offset) % splits.len();
                let begin = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                for _ in 0..16 {
                    run(splits[index]);
                }
                let end = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                timings[index].push(f64::from(begin.elapsed_ms(&end).unwrap()) * 1000.0 / 16.0);
            }
        }
        let reference = run(0)
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        if std::env::var_os("EXLLAMA_UPSTREAM_FP32_GEMV_LONG_K").is_some() {
            let split = upstream_fp32_gemv::requested_split().unwrap();
            let production =
                upstream_fp32_gemv::try_gemv(trellis, &x, suh_f16, svh_f16, *layout, codebook.id())
                    .unwrap();
            if split < 3 {
                assert!(production.is_none(), "unsafe split must fall back");
            } else {
                let production = production
                    .expect("long-K opt-in must dispatch")
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let expected = run(split)
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                assert_eq!(production, expected, "opt-in disagrees with rehearsal");
            }
        }
        let mut results = Vec::new();
        for (index, split) in splits.into_iter().enumerate() {
            let y = run(split)
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let max = y
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max < 0.02, "split {split} max delta {max}");
            eprintln!(
                "LONG_K_PROBE split={split} max_vs_baseline={max} timings_us={:?}",
                timings[index]
            );
            results.push(serde_json::json!({"split":split,"output":y,"timings_us":timings[index],"max_vs_baseline":max}));
        }
        std::fs::write(
            output,
            serde_json::to_vec(
                &serde_json::json!({"name":name,"k":layout.k,"n":layout.n,"results":results}),
            )
            .unwrap(),
        )
        .unwrap();
    }

    /// Compare all affected real 27B down projections on the same fixed input.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL, MATCHED_LONG_K_ALL_OUTPUT and long-K split-4 opt-in; exclusive CUDA device"]
    fn cuda_real_long_k_all_down_projections() {
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let output = std::env::var("MATCHED_LONG_K_ALL_OUTPUT").expect("output path");
        assert_eq!(
            std::env::var("EXLLAMA_UPSTREAM_FP32_GEMV_KSPLIT").as_deref(),
            Ok("4")
        );
        assert!(std::env::var_os("EXLLAMA_UPSTREAM_FP32_GEMV_LONG_K").is_some());
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let runner = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &runner.weights;
        let x: Vec<f32> = (0..17408)
            .map(|i| (((i * 13) % 31) as f32 - 15.0) / 32.0)
            .collect();
        let x = Tensor::from_vec(x, 17408, &w.device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let mut results = Vec::new();
        for layer in 0..64 {
            let name = format!("layers.{layer}.mlp.down_proj");
            let Some(QuantWeight::Packed {
                trellis,
                lut,
                suh,
                svh,
                suh_f16,
                svh_f16,
                codebook,
                layout,
                ..
            }) = w.q(&name)
            else {
                continue;
            };
            if (
                layout.k,
                layout.n,
                layout.k_bits_int,
                layout.k_half,
                codebook.id(),
            ) != (17408, 5120, 4, false, 2)
            {
                continue;
            }
            let baseline = crate::fused::exllama_gemv(
                trellis,
                &x,
                suh,
                svh,
                suh_f16,
                svh_f16,
                lut,
                codebook.id(),
                *layout,
            )
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
            let candidate =
                upstream_fp32_gemv::try_gemv(trellis, &x, suh_f16, svh_f16, *layout, codebook.id())
                    .unwrap()
                    .expect("long-K production opt-in must dispatch")
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
            let max = candidate
                .iter()
                .zip(&baseline)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max < 0.02, "{name}: baseline max delta {max}");
            results.push(serde_json::json!({"name":name,"baseline_max":max,"output":candidate}));
        }
        assert_eq!(results.len(), 37, "checkpoint inventory changed");
        std::fs::write(
            output,
            serde_json::to_vec(&serde_json::json!({"k":17408,"n":5120,"results":results})).unwrap(),
        )
        .unwrap();
        eprintln!("LONG_K_ALL_DOWN completed=37");
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_mcg6_head_eligibility_is_narrow() {
        let mut layout = PackedLayout {
            k: 2048,
            n: 248320,
            tiles_k: 128,
            tiles_n: 15520,
            words_per_tile: 96,
            k_bits_int: 6,
            k_half: false,
        };
        assert!(GpuWeights::mcg6_head_gemm_eligible(layout, 1, DType::F16));
        assert!(!GpuWeights::mcg6_head_gemm_eligible(layout, 2, DType::F16));
        assert!(!GpuWeights::mcg6_head_gemm_eligible(layout, 1, DType::F32));
        layout.k_half = true;
        assert!(!GpuWeights::mcg6_head_gemm_eligible(layout, 1, DType::F16));
        layout.k_half = false;
        layout.words_per_tile = 64;
        assert!(!GpuWeights::mcg6_head_gemm_eligible(layout, 1, DType::F16));
        layout.words_per_tile = 96;
        layout.tiles_n -= 1;
        assert!(!GpuWeights::mcg6_head_gemm_eligible(layout, 1, DType::F16));
        layout.tiles_n += 1;
        layout.n -= 128;
        assert!(!GpuWeights::mcg6_head_gemm_eligible(layout, 1, DType::F16));
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires neither MCG head option set"]
    fn cuda_mcg6_exact_head_default_enabled() {
        assert!(std::env::var_os("EXLLAMA_MCG6_EXACT_HEAD").is_none());
        assert!(std::env::var_os("EXLLAMA_MCG6_HEAD_GEMM").is_none());
        assert!(GpuWeights::mcg6_exact_head_enabled());
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_MCG6_HEAD_GEMM=1 and exact head option unset"]
    fn cuda_mcg6_gemm_flag_selects_experiment() {
        assert!(std::env::var_os("EXLLAMA_MCG6_EXACT_HEAD").is_none());
        assert!(GpuWeights::mcg6_head_gemm_enabled());
        assert!(!GpuWeights::mcg6_exact_head_enabled());
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_MCG6_EXACT_HEAD=0"]
    fn cuda_mcg6_exact_head_zero_disables() {
        assert_eq!(std::env::var("EXLLAMA_MCG6_EXACT_HEAD").as_deref(), Ok("0"));
        assert!(!GpuWeights::mcg6_exact_head_enabled());
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires CUDA, a head option set to 1, and EXLLAMA_CUDA_GRAPH=1"]
    fn cuda_mcg6_head_graph_and_fallback_policy() {
        assert!(GpuWeights::mcg6_head_gemm_enabled() || GpuWeights::mcg6_exact_head_enabled());
        assert_eq!(std::env::var("EXLLAMA_CUDA_GRAPH").as_deref(), Ok("1"));
        let dev = Device::new_cuda(0).unwrap();
        let mut r = GpuRunner::new(tiny_packed_weights(&dev, 32)).unwrap();
        assert!(
            !r.weights.mcg6_head_may_dispatch(),
            "tiny head must be ineligible"
        );
        assert!(
            r.graph_decode,
            "an ineligible head must not disable otherwise eligible graphs"
        );
        let before = mcg_head_test_calls();
        r.forward(&[1, 2]).unwrap();
        assert_eq!(
            mcg_head_test_calls(),
            before,
            "unsupported synthetic shapes must fall back"
        );
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires 2B MCG model, a head option set to 1, and EXLLAMA_CUDA_GRAPH=1"]
    fn cuda_real_mcg_head_graph_policy() {
        assert!(GpuWeights::mcg6_head_gemm_enabled() || GpuWeights::mcg6_exact_head_enabled());
        assert_eq!(std::env::var("EXLLAMA_CUDA_GRAPH").as_deref(), Ok("1"));
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        assert!(r.weights.mcg6_head_may_dispatch());
        if GpuWeights::mcg6_exact_head_enabled() {
            assert!(
                r.graph_decode,
                "FP32 decode graph takes precedence over exact FP16 head"
            );
        } else {
            assert!(
                !r.graph_decode,
                "GEMM experiment retains conservative graph restriction"
            );
        }
        assert!(r.verify_target_extent(4, Some(3)).is_none());
        let x = Tensor::zeros(
            (4, r.weights.cfg.hidden_size),
            DType::F32,
            &r.weights.device,
        )
        .unwrap();
        assert!(r.score_verify_tail_graphed(&x, Some(3)).is_none());
        eprintln!("MCG_HEAD_REAL_GRAPH_POLICY_COMPLETE");
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires 2B MCG model, EXLLAMA_MCG6_HEAD_GEMM=1 and MATCHED_MCG_HEAD_FORCE_FAIL=1"]
    fn cuda_real_mcg_head_injected_fallback() {
        assert!(GpuWeights::mcg6_head_gemm_enabled());
        assert_eq!(
            std::env::var("MATCHED_MCG_HEAD_FORCE_FAIL").as_deref(),
            Ok("1")
        );
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &r.weights;
        let QuantWeight::Packed {
            trellis,
            lut,
            lut_i8,
            w_scale,
            suh,
            svh,
            suh_f16,
            svh_f16,
            codebook,
            layout,
        } = w.q("lm_head.weight").unwrap()
        else {
            panic!("packed head required")
        };
        assert!(GpuWeights::mcg6_head_gemm_eligible(
            *layout,
            codebook.id(),
            DType::F16
        ));
        let x = Tensor::ones(layout.k, DType::F16, &w.device).unwrap();
        let expected = GpuWeights::packed_linear(
            trellis, lut, lut_i8, *w_scale, suh, svh, suh_f16, svh_f16, *codebook, *layout, &x,
        )
        .unwrap()
        .to_vec1::<f16>()
        .unwrap();
        let first = w
            .linear("lm_head.weight", &x)
            .unwrap()
            .to_vec1::<f16>()
            .unwrap();
        assert!(MCG_HEAD_GEMM_FAILED.load(std::sync::atomic::Ordering::Relaxed));
        let second = w
            .linear("lm_head.weight", &x)
            .unwrap()
            .to_vec1::<f16>()
            .unwrap();
        assert_eq!(first, expected);
        assert_eq!(second, expected);
        assert_eq!(mcg_head_test_calls(), 0);
        eprintln!("MCG_HEAD_INJECTED_FALLBACK_COMPLETE");
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires 2B MCG model, a head option set to 1, and MATCHED_MCG_POLICY_OVERRIDE"]
    fn cuda_real_mcg_head_policy_override() {
        assert!(GpuWeights::mcg6_head_gemm_enabled() || GpuWeights::mcg6_exact_head_enabled());
        let mode = std::env::var("MATCHED_MCG_POLICY_OVERRIDE").expect("override mode");
        match mode.as_str() {
            "exact" => assert!(GpuWeights::exact_packed()),
            "int8" => assert!(GpuWeights::int8_packed()),
            "fp32" => {
                assert!(!GpuWeights::exact_packed() && !GpuWeights::int8_packed());
            }
            _ => panic!("unknown override"),
        }
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &r.weights;
        let QuantWeight::Packed {
            trellis,
            lut,
            lut_i8,
            w_scale,
            suh,
            svh,
            suh_f16,
            svh_f16,
            codebook,
            layout,
        } = w.q("lm_head.weight").unwrap()
        else {
            panic!("packed head required")
        };
        let dtype = if mode == "fp32" {
            DType::F32
        } else {
            DType::F16
        };
        let x = Tensor::ones(layout.k, dtype, &w.device).unwrap();
        let expected = GpuWeights::packed_linear(
            trellis, lut, lut_i8, *w_scale, suh, svh, suh_f16, svh_f16, *codebook, *layout, &x,
        )
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
        let actual = w
            .linear("lm_head.weight", &x)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(mcg_head_test_calls(), 0);
        assert_eq!(
            MCG_EXACT_HEAD_TEST_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        assert!(!MCG_HEAD_GEMM_FAILED.load(std::sync::atomic::Ordering::Relaxed));
        assert!(!MCG_EXACT_HEAD_FAILED.load(std::sync::atomic::Ordering::Relaxed));
        eprintln!("MCG_HEAD_OVERRIDE_COMPLETE mode={mode}");
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires 2B model, captured inputs and EXLLAMA_MCG6_EXACT_HEAD=1"]
    fn cuda_real_mcg_exact_head_optin() {
        assert!(GpuWeights::mcg6_exact_head_enabled());
        let inject = std::env::var("MATCHED_MCG_EXACT_FORCE_FAIL").as_deref() == Ok("1");
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let capture = std::env::var("MATCHED_LM_HEAD_CAPTURE_DIR").expect("capture path");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &r.weights;
        let QuantWeight::Packed {
            trellis,
            lut,
            lut_i8,
            w_scale,
            suh,
            svh,
            suh_f16,
            svh_f16,
            codebook,
            layout,
        } = w.q("lm_head.weight").unwrap()
        else {
            panic!("packed head required")
        };
        assert!(GpuWeights::mcg6_head_gemm_eligible(
            *layout,
            codebook.id(),
            DType::F16
        ));
        let mut files: Vec<_> = std::fs::read_dir(capture)
            .unwrap()
            .map(|x| x.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        assert_eq!(files.len(), 6);
        for path in files {
            let data = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
            let x = data["input"].to_device(&w.device).unwrap();
            let expected = GpuWeights::packed_linear(
                trellis, lut, lut_i8, *w_scale, suh, svh, suh_f16, svh_f16, *codebook, *layout, &x,
            )
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
            let actual = w
                .linear("lm_head.weight", &x)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            assert!(
                expected
                    .iter()
                    .zip(actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "head output changed"
            );
        }
        assert_eq!(
            MCG_EXACT_HEAD_TEST_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            if inject { 0 } else { 6 }
        );
        assert_eq!(
            MCG_EXACT_HEAD_FAILED.load(std::sync::atomic::Ordering::Relaxed),
            inject
        );
        assert_eq!(
            mcg_head_test_calls(),
            0,
            "exact option must not fall through to GEMM"
        );
        eprintln!("MCG_EXACT_OPTIN_COMPLETE samples=6 injected={inject}");
    }

    /// Full-size synthetic trellis: no model download, but needs enough CUDA
    /// memory for the exact supported output-head geometry.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires an exclusive CUDA device and ~500 MiB for synthetic head weights"]
    fn cuda_synthetic_mcg_exact_head_matches_fallback() {
        let dev = Device::new_cuda(0).expect("CUDA device");
        let layout = PackedLayout {
            k: 2048,
            n: 248320,
            tiles_k: 128,
            tiles_n: 15520,
            words_per_tile: 96,
            k_bits_int: 6,
            k_half: false,
        };
        let count = 128 * 15520 * 48;
        let mut seed = 0x5a17_4321u32;
        let words: Vec<u32> = (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed
            })
            .collect();
        let trellis = Tensor::from_vec(words, (128, 15520, 48), &dev).unwrap();
        let lut =
            Tensor::from_vec(crate::exl3::codebook_lut_f32(Codebook::Mcg), 65536, &dev).unwrap();
        let (lut_i8, scale) = crate::exl3::codebook_lut_i8(Codebook::Mcg);
        let lut_i8 = Tensor::from_vec(lut_i8, 65536, &dev).unwrap();
        let signs = |n| {
            (0..n)
                .map(|i| if i % 3 == 0 { -1.0f32 } else { 1.0f32 })
                .collect::<Vec<_>>()
        };
        let suh = Tensor::from_vec(signs(layout.k), layout.k, &dev).unwrap();
        let svh = Tensor::from_vec(signs(layout.n), layout.n, &dev).unwrap();
        let suh_f16 = suh.to_dtype(DType::F16).unwrap();
        let svh_f16 = svh.to_dtype(DType::F16).unwrap();
        for case in 0..4 {
            let x: Vec<f32> = (0..layout.k)
                .map(|i| match case {
                    0 => 0.0,
                    1 => (((i * 17) % 47) as f32 - 23.0) / 32.0,
                    2 => {
                        if i % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => (((i * 23) % 37) as f32 - 18.0) / 4096.0,
                })
                .collect();
            let x = Tensor::from_vec(x, layout.k, &dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
            let expected = GpuWeights::packed_linear(
                &trellis,
                &lut,
                &lut_i8,
                scale,
                &suh,
                &svh,
                &suh_f16,
                &svh_f16,
                Codebook::Mcg,
                layout,
                &x,
            )
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
            let actual = crate::fused::mcg6_exact_head(
                &trellis,
                &x,
                &lut,
                &suh,
                &svh,
                crate::fused::MCG6_EXACT_HEAD_PTX,
            )
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
            assert!(
                expected
                    .iter()
                    .zip(actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "synthetic case {case}"
            );
        }
        eprintln!("MCG_EXACT_SYNTHETIC_COMPLETE cases=4");
    }

    /// Verify checked CUDA views with nonzero offsets for every exact-head
    /// operand, using real head weights and one captured activation.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires 2B model, captured inputs and room for one additional head copy"]
    fn cuda_real_mcg_exact_head_offset_views() {
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let capture = std::env::var("MATCHED_LM_HEAD_CAPTURE_DIR").expect("capture path");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &r.weights;
        let QuantWeight::Packed {
            trellis,
            lut,
            suh,
            svh,
            codebook,
            layout,
            ..
        } = w.q("lm_head.weight").unwrap()
        else {
            panic!("packed head required")
        };
        assert!(GpuWeights::mcg6_head_gemm_eligible(
            *layout,
            codebook.id(),
            DType::F16
        ));
        let path = std::fs::read_dir(capture)
            .unwrap()
            .map(|x| x.unwrap().path())
            .find(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .expect("capture");
        let data = candle_core::safetensors::load(path, &Device::Cpu).unwrap();
        let x = data["input"].to_device(&w.device).unwrap();
        let expected = crate::fused::mcg6_exact_head(
            trellis,
            &x,
            lut,
            suh,
            svh,
            crate::fused::MCG6_EXACT_HEAD_PTX,
        )
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
        let offset = 7;
        let pad = |t: &Tensor| {
            let flat = t.flatten_all().unwrap();
            let zeros = Tensor::zeros(offset, t.dtype(), &w.device).unwrap();
            Tensor::cat(&[&zeros, &flat], 0)
                .unwrap()
                .narrow(0, offset, flat.elem_count())
                .unwrap()
        };
        let tw = pad(trellis);
        let xv = pad(&x);
        let lv = pad(lut);
        let uh = pad(suh);
        let vh = pad(svh);
        assert!(
            tw.layout().start_offset() > 0
                && xv.layout().start_offset() > 0
                && lv.layout().start_offset() > 0
                && uh.layout().start_offset() > 0
                && vh.layout().start_offset() > 0
        );
        let actual = crate::fused::mcg6_exact_head(
            &tw,
            &xv,
            &lv,
            &uh,
            &vh,
            crate::fused::MCG6_EXACT_HEAD_PTX,
        )
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
        assert!(expected
            .iter()
            .zip(actual)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        eprintln!("MCG_EXACT_OFFSET_VIEWS_COMPLETE");
    }

    /// Four independent CUDA streams, real head weights and per-lane baseline
    /// references. Each queued candidate output must be bit-identical.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires 2B model and exclusive CUDA device with room for four head copies"]
    fn cuda_real_mcg_exact_head_concurrent() {
        use std::sync::{mpsc, Arc, Barrier};
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        assert!(!GpuWeights::mcg6_exact_head_enabled() && !GpuWeights::mcg6_head_gemm_enabled());
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &r.weights;
        let QuantWeight::Packed {
            trellis,
            lut,
            suh,
            svh,
            codebook,
            layout,
            ..
        } = w.q("lm_head.weight").unwrap()
        else {
            panic!("packed head required")
        };
        assert!(GpuWeights::mcg6_head_gemm_eligible(
            *layout,
            codebook.id(),
            DType::F16
        ));
        let k = layout.k;
        let input = |lane: usize| {
            (0..k)
                .map(|i| (((i * 13 + lane * 7) % 31) as f32 - 15.0) / 32.0)
                .collect::<Vec<_>>()
        };
        let references: Vec<_> = (0..4)
            .map(|lane| {
                let x = Tensor::from_vec(input(lane), k, &w.device)
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap();
                w.linear("lm_head.weight", &x)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            })
            .collect();
        let trellis = Arc::new(trellis.to_device(&Device::Cpu).unwrap());
        let lut = Arc::new(lut.to_device(&Device::Cpu).unwrap());
        let suh = Arc::new(suh.to_device(&Device::Cpu).unwrap());
        let svh = Arc::new(svh.to_device(&Device::Cpu).unwrap());
        drop(model);
        let barrier = Arc::new(Barrier::new(5));
        let (ready_tx, ready_rx) = mpsc::channel();
        let mut threads = Vec::new();
        for (lane, reference) in references.into_iter().enumerate() {
            let (trellis, lut, suh, svh, barrier, ready) = (
                Arc::clone(&trellis),
                Arc::clone(&lut),
                Arc::clone(&suh),
                Arc::clone(&svh),
                Arc::clone(&barrier),
                ready_tx.clone(),
            );
            threads.push(std::thread::spawn(move || {
                let dev = Device::new_cuda(0).expect("CUDA device");
                let trellis = trellis.to_device(&dev).unwrap();
                let lut = lut.to_device(&dev).unwrap();
                let suh = suh.to_device(&dev).unwrap();
                let svh = svh.to_device(&dev).unwrap();
                let x: Vec<f32> = (0..k)
                    .map(|i| (((i * 13 + lane * 7) % 31) as f32 - 15.0) / 32.0)
                    .collect();
                let x = Tensor::from_vec(x, k, &dev)
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap();
                let run = || {
                    crate::fused::mcg6_exact_head(
                        &trellis,
                        &x,
                        &lut,
                        &suh,
                        &svh,
                        crate::fused::MCG6_EXACT_HEAD_PTX,
                    )
                    .unwrap()
                };
                ready.send(lane).unwrap();
                barrier.wait();
                let pending: Vec<_> = (0..8).map(|_| run()).collect();
                for y in pending {
                    let values = y.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap();
                    assert!(
                        values
                            .iter()
                            .zip(&reference)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "stream lane {lane}"
                    );
                }
                eprintln!("MCG_EXACT_STREAM_COMPLETE lane={lane} launches=8");
            }));
        }
        drop(ready_tx);
        for _ in 0..4 {
            ready_rx
                .recv_timeout(Duration::from_secs(120))
                .expect("stream setup failed or timed out");
        }
        barrier.wait();
        for thread in threads {
            thread.join().unwrap();
        }
        eprintln!("MCG_EXACT_CONCURRENCY_COMPLETE streams=4 launches=32");
    }

    /// Real-head scratch/lifetime stress across four independently created
    /// CUDA streams. Every queued output is checked against its lane's serial
    /// candidate result; this is not a serving-throughput benchmark.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires 2B MCG model and exclusive CUDA device with room for four head copies"]
    fn cuda_real_mcg_head_concurrent_streams() {
        use std::sync::{mpsc, Arc, Barrier};
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let QuantWeight::Packed {
            trellis,
            suh_f16,
            svh_f16,
            codebook,
            layout,
            ..
        } = r.weights.q("lm_head.weight").unwrap()
        else {
            panic!("packed head required")
        };
        assert!(GpuWeights::mcg6_head_gemm_eligible(
            *layout,
            codebook.id(),
            DType::F16
        ));
        let layout = *layout;
        let trellis = Arc::new(trellis.to_device(&Device::Cpu).unwrap());
        let suh = Arc::new(suh_f16.to_device(&Device::Cpu).unwrap());
        let svh = Arc::new(svh_f16.to_device(&Device::Cpu).unwrap());
        drop(model);
        let barrier = Arc::new(Barrier::new(5));
        let (ready_tx, ready_rx) = mpsc::channel();
        let mut threads = Vec::new();
        for lane in 0..4 {
            let (trellis, suh, svh, barrier, ready) = (
                Arc::clone(&trellis),
                Arc::clone(&suh),
                Arc::clone(&svh),
                Arc::clone(&barrier),
                ready_tx.clone(),
            );
            threads.push(std::thread::spawn(move || {
                let dev = Device::new_cuda(0).expect("CUDA device");
                let trellis = trellis.to_device(&dev).unwrap();
                let suh = suh.to_device(&dev).unwrap();
                let svh = svh.to_device(&dev).unwrap();
                let x: Vec<f32> = (0..layout.k)
                    .map(|i| (((i * 13 + lane * 7) % 31) as f32 - 15.0) / 32.0)
                    .collect();
                let x = Tensor::from_vec(x, (1, layout.k), &dev)
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap();
                let run = || {
                    crate::fused::exllama_gemm_batch(&trellis, &x, &suh, &svh, layout, 1, Some(3))
                        .unwrap()
                        .to_dtype(DType::F16)
                        .unwrap()
                };
                let reference = run().flatten_all().unwrap().to_vec1::<f16>().unwrap();
                ready.send(lane).unwrap();
                barrier.wait();
                let pending: Vec<_> = (0..8).map(|_| run()).collect();
                for y in pending {
                    assert_eq!(
                        y.flatten_all().unwrap().to_vec1::<f16>().unwrap(),
                        reference,
                        "stream lane {lane}"
                    );
                }
                eprintln!("MCG_HEAD_REAL_STREAM_COMPLETE lane={lane} launches=8");
            }));
        }
        drop(ready_tx);
        for _ in 0..4 {
            ready_rx
                .recv_timeout(Duration::from_secs(120))
                .expect("stream setup failed or timed out");
        }
        barrier.wait();
        for thread in threads {
            thread.join().unwrap();
        }
        eprintln!("MCG_HEAD_REAL_CONCURRENCY_COMPLETE streams=4 launches=32");
    }

    /// Compare the real 2B MCG output head's existing fallback and the
    /// already-vendored batched GEMM route. Diagnostic only; no dispatch change.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL and MATCHED_LM_HEAD_OUTPUT"]
    fn cuda_real_mcg_lm_head_screen() {
        use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        assert!(
            !GpuWeights::mcg6_head_gemm_enabled() && !GpuWeights::mcg6_exact_head_enabled(),
            "screen requires fallback baseline (EXLLAMA_MCG6_EXACT_HEAD=0)"
        );
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let output = std::env::var("MATCHED_LM_HEAD_OUTPUT").expect("output path");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let runner = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &runner.weights;
        let QuantWeight::Packed {
            trellis,
            suh_f16,
            svh_f16,
            codebook,
            layout,
            ..
        } = w.q("lm_head.weight").expect("packed lm_head")
        else {
            panic!("expected packed head")
        };
        assert_eq!(
            (
                layout.k,
                layout.n,
                layout.k_bits_int,
                layout.k_half,
                codebook.id()
            ),
            (2048, 248320, 6, false, 1),
            "unexpected head geometry"
        );
        let x: Vec<f32> = (0..layout.k)
            .map(|i| (((i * 13) % 31) as f32 - 15.0) / 32.0)
            .collect();
        let x = Tensor::from_vec(x, (layout.k,), &w.device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let xrow = x.unsqueeze(0).unwrap();
        let run = |candidate: bool| {
            if candidate {
                crate::fused::exllama_gemm_batch(
                    trellis,
                    &xrow,
                    suh_f16,
                    svh_f16,
                    *layout,
                    codebook.id(),
                    Some(3),
                )
                .unwrap()
                .squeeze(0)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
            } else {
                w.linear("lm_head.weight", &x).unwrap()
            }
        };
        let Device::Cuda(device) = &w.device else {
            panic!("CUDA model required")
        };
        let stream = device.cuda_stream();
        for _ in 0..4 {
            run(false);
            run(true);
        }
        stream.synchronize().unwrap();
        let mut times = vec![Vec::<f64>::new(); 2];
        for rep in 0..5 {
            for offset in 0..2 {
                let which = (rep + offset) % 2;
                let start = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                for _ in 0..8 {
                    run(which == 1);
                }
                let end = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                times[which].push(f64::from(start.elapsed_ms(&end).unwrap()) * 1000.0 / 8.0);
            }
        }
        let fallback = run(false)
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let candidate = run(true)
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(fallback.iter().chain(&candidate).all(|x| x.is_finite()));
        std::fs::write(output,serde_json::to_vec(&serde_json::json!({"k":layout.k,"n":layout.n,"bits":layout.k_bits_int,"codebook":codebook.id(),"fallback_times_us":times[0],"candidate_times_us":times[1],"fallback":fallback,"candidate":candidate})).unwrap()).unwrap();
        eprintln!("MCG_LM_HEAD_SCREEN_COMPLETE n={}", layout.n);
    }

    /// Compare the head candidate on actual forced-history decoder activations.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires 2B MCG model and MATCHED_LM_HEAD_HISTORY_OUTPUT"]
    fn cuda_real_mcg_lm_head_forced_history() {
        assert!(
            !GpuWeights::mcg6_head_gemm_enabled() && !GpuWeights::mcg6_exact_head_enabled(),
            "history diagnostic requires fallback baseline (EXLLAMA_MCG6_EXACT_HEAD=0)"
        );
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let output = std::env::var("MATCHED_LM_HEAD_HISTORY_OUTPUT").expect("output path");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load_with_kv(
            &dir,
            1024,
            4,
            "packed",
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
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        assert_eq!(r.activation_dtype, DType::F16);
        let prompt = [9419, 11, 1814, 0, 198, 64, 65, 66].repeat(4);
        r.forward_chunk(&prompt, true).unwrap();
        r.lm_head_inputs = Some(Vec::new());
        let mut logits = Vec::new();
        for i in 0..32 {
            r.forward_logits(&[prompt[i % 8]], true).unwrap();
            logits.push(r.state.logits.as_ref().unwrap().clone());
        }
        let inputs = r.lm_head_inputs.take().unwrap();
        assert_eq!(inputs.len(), 32);
        let w = &r.weights;
        let QuantWeight::Packed {
            trellis,
            suh_f16,
            svh_f16,
            codebook,
            layout,
            ..
        } = w.q("lm_head.weight").unwrap()
        else {
            panic!("expected packed head")
        };
        assert_eq!(
            (
                layout.k,
                layout.n,
                layout.k_bits_int,
                layout.k_half,
                codebook.id()
            ),
            (2048, 248320, 6, false, 1)
        );
        let mut results = Vec::new();
        for (i, (x, expected)) in inputs.iter().zip(&logits).enumerate() {
            let y = crate::fused::exllama_gemm_batch(
                trellis,
                &x.unsqueeze(0).unwrap(),
                suh_f16,
                svh_f16,
                *layout,
                codebook.id(),
                Some(3),
            )
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
            let expected = expected.to_vec1::<f32>().unwrap();
            let mut max = 0.0f32;
            let mut sq = 0.0f64;
            let mut different = 0usize;
            for (&a, &b) in y.iter().zip(&expected) {
                assert!(a.is_finite() && b.is_finite());
                let d = (a - b).abs();
                max = max.max(d);
                sq += f64::from(d).powi(2);
                different += usize::from(a != b);
            }
            let top = |v: &[f32]| {
                let mut idx: Vec<usize> = (0..v.len()).collect();
                idx.sort_unstable_by(|&a, &b| v[b].total_cmp(&v[a]));
                (idx[0], v[idx[0]] - v[idx[1]])
            };
            let (candidate_id, candidate_margin) = top(&y);
            let (baseline_id, baseline_margin) = top(&expected);
            results.push(serde_json::json!({"step":i,"max_abs":max,"rms":(sq/y.len() as f64).sqrt(),"different":different,"candidate_id":candidate_id,"baseline_id":baseline_id,"candidate_margin":candidate_margin,"baseline_margin":baseline_margin}));
        }
        std::fs::write(
            output,
            serde_json::to_vec_pretty(&serde_json::json!({"prompt":prompt,"steps":results}))
                .unwrap(),
        )
        .unwrap();
        eprintln!("MCG_LM_HEAD_HISTORY_COMPLETE steps=32");
    }

    /// Full-vocabulary head comparison on reconstructed autoregressive
    /// histories from a real serving fixture. The history is teacher-forced;
    /// the candidate is not used to select the next input token.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires model, MATCHED_PROMPTS_FILE, MATCHED_LM_HEAD_HISTORY_FIXTURE and MATCHED_LM_HEAD_HISTORY_OUTPUT"]
    fn cuda_real_mcg_head_serving_histories() {
        use crate::chat::{ChatFormat, Message};
        assert!(
            !GpuWeights::mcg6_head_gemm_enabled() && !GpuWeights::mcg6_exact_head_enabled(),
            "requires fallback reference (EXLLAMA_MCG6_EXACT_HEAD=0)"
        );
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let prompts: Vec<String> = serde_json::from_slice(
            &std::fs::read(std::env::var("MATCHED_PROMPTS_FILE").expect("prompts path")).unwrap(),
        )
        .unwrap();
        let fixture: serde_json::Value = serde_json::from_slice(
            &std::fs::read(std::env::var("MATCHED_LM_HEAD_HISTORY_FIXTURE").expect("fixture path"))
                .unwrap(),
        )
        .unwrap();
        let fixture = fixture["results"].as_array().expect("fixture results");
        assert_eq!(prompts.len(), fixture.len());
        let output = std::env::var("MATCHED_LM_HEAD_HISTORY_OUTPUT").expect("output path");
        let exact_ptx =
            std::env::var_os("MATCHED_MCG_EXACT_PTX").map(|p| std::fs::read_to_string(p).unwrap());
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load_with_kv(
            &dir,
            1024,
            4,
            "packed",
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
        let tokenizer =
            crate::tokenizer::Tokenizer::load(&format!("{dir}/tokenizer.json")).unwrap();
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        assert_eq!(r.activation_dtype, DType::F16);
        let mut results = Vec::new();
        let mut total_different_bits = 0usize;
        for (index, (prompt, fixture)) in prompts.iter().zip(fixture).enumerate() {
            let ids: Vec<u32> = fixture["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            assert!(!ids.is_empty() && ids.len() <= 64);
            let rendered = ChatFormat::Qwen35.render(
                vec![Message {
                    role: "user".into(),
                    content: prompt.clone(),
                    ..Default::default()
                }],
                None,
                false,
            );
            let tokens = tokenizer.encode(&rendered).unwrap();
            r.reset().unwrap();
            r.forward_chunk(&tokens, true).unwrap();
            r.lm_head_inputs = Some(Vec::new());
            let mut reference = Vec::new();
            for &id in &ids {
                r.forward_logits(&[id], true).unwrap();
                reference.push(r.state.logits.as_ref().unwrap().clone());
            }
            let inputs = r.lm_head_inputs.take().unwrap();
            assert_eq!(inputs.len(), ids.len());
            let w = &r.weights;
            let QuantWeight::Packed {
                trellis,
                lut,
                suh,
                svh,
                suh_f16,
                svh_f16,
                codebook,
                layout,
                ..
            } = w.q("lm_head.weight").unwrap()
            else {
                panic!("packed head required")
            };
            assert!(GpuWeights::mcg6_head_gemm_eligible(
                *layout,
                codebook.id(),
                DType::F16
            ));
            let mut steps = Vec::new();
            for (step, (x, expected)) in inputs.iter().zip(&reference).enumerate() {
                let y = if let Some(ptx) = &exact_ptx {
                    crate::fused::mcg6_exact_head(trellis, x, lut, suh, svh, ptx).unwrap()
                } else {
                    crate::fused::exllama_gemm_batch(
                        trellis,
                        &x.unsqueeze(0).unwrap(),
                        suh_f16,
                        svh_f16,
                        *layout,
                        codebook.id(),
                        Some(3),
                    )
                    .unwrap()
                    .squeeze(0)
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap()
                }
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
                let expected = expected.to_vec1::<f32>().unwrap();
                if index < 3 && (step == 0 || step + 1 == inputs.len()) {
                    if let Some(dir) = std::env::var_os("MATCHED_LM_HEAD_CAPTURE_DIR") {
                        let path = std::path::Path::new(&dir)
                            .join(format!("prompt-{index}-step-{step}.safetensors"));
                        assert!(!path.exists(), "refusing to overwrite head capture");
                        let mut tensors = std::collections::HashMap::new();
                        tensors.insert("input".to_string(), x.to_device(&Device::Cpu).unwrap());
                        tensors.insert(
                            "fallback".to_string(),
                            Tensor::from_vec(expected.clone(), expected.len(), &Device::Cpu)
                                .unwrap(),
                        );
                        tensors.insert(
                            "candidate".to_string(),
                            Tensor::from_vec(y.clone(), y.len(), &Device::Cpu).unwrap(),
                        );
                        candle_core::safetensors::save(&tensors, &path).unwrap();
                        eprintln!(
                            "MCG_HEAD_CAPTURE prompt={index} step={step} path={}",
                            path.display()
                        );
                    }
                }
                let mut max = 0.0f32;
                let mut sq = 0.0f64;
                let mut different = 0usize;
                let mut different_bits = 0usize;
                for (&a, &b) in y.iter().zip(&expected) {
                    assert!(a.is_finite() && b.is_finite());
                    let d = (a - b).abs();
                    max = max.max(d);
                    sq += f64::from(d).powi(2);
                    different += usize::from(a != b);
                    different_bits += usize::from(a.to_bits() != b.to_bits());
                }
                total_different_bits += different_bits;
                let top = |v: &[f32]| {
                    let id = crate::engine::argmax(v) as usize;
                    let second = v
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != id)
                        .map(|(_, x)| *x)
                        .fold(f32::NEG_INFINITY, f32::max);
                    (id, v[id] - second)
                };
                let (candidate_id, candidate_margin) = top(&y);
                let (baseline_id, baseline_margin) = top(&expected);
                steps.push(serde_json::json!({"step":step,"max_abs":max,"rms":(sq/y.len() as f64).sqrt(),"different":different,"different_bits":different_bits,"candidate_id":candidate_id,"baseline_id":baseline_id,"candidate_margin":candidate_margin,"baseline_margin":baseline_margin}));
            }
            results.push(
                serde_json::json!({"prompt_index":index,"input_tokens":tokens.len(),"steps":steps}),
            );
            eprintln!(
                "MCG_HISTORY_PROMPT_COMPLETE index={index} steps={}",
                ids.len()
            );
        }
        std::fs::write(
            output,
            serde_json::to_vec_pretty(&serde_json::json!({"results":results})).unwrap(),
        )
        .unwrap();
        if exact_ptx.is_some() {
            assert_eq!(
                total_different_bits, 0,
                "exact specialization changed logits; results saved"
            );
        }
        eprintln!(
            "MCG_HISTORY_COMPLETE prompts={} differing_bits={total_different_bits}",
            prompts.len()
        );
    }

    /// Reconstruct each first sampled A/B divergence with the baseline's
    /// history and request RNG. Sample on device before reading diagnostics;
    /// then replace only the logits with the candidate head on the same input.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires 2B model and sampled baseline/candidate fixtures"]
    fn cuda_real_mcg_head_sampled_divergences() {
        use crate::chat::{ChatFormat, Message};
        use crate::model::SampleSpec;
        assert!(
            !GpuWeights::mcg6_head_gemm_enabled() && !GpuWeights::mcg6_exact_head_enabled(),
            "requires fallback reference"
        );
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let prompts: Vec<String> = serde_json::from_slice(
            &std::fs::read(std::env::var("MATCHED_PROMPTS_FILE").expect("prompts path")).unwrap(),
        )
        .unwrap();
        let baseline: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                std::env::var("MATCHED_LM_HEAD_HISTORY_FIXTURE").expect("baseline path"),
            )
            .unwrap(),
        )
        .unwrap();
        let candidate: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                std::env::var("MATCHED_LM_HEAD_CANDIDATE_FIXTURE").expect("candidate path"),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(baseline["temperature"].as_f64(), Some(0.7));
        assert_eq!(candidate["temperature"].as_f64(), Some(0.7));
        let b = baseline["results"].as_array().unwrap();
        let c = candidate["results"].as_array().unwrap();
        assert_eq!(b.len(), prompts.len());
        assert_eq!(c.len(), prompts.len());
        let output = std::env::var("MATCHED_LM_HEAD_HISTORY_OUTPUT").expect("output path");
        let exact_ptx =
            std::env::var_os("MATCHED_MCG_EXACT_PTX").map(|p| std::fs::read_to_string(p).unwrap());
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load_with_kv(
            &dir,
            1024,
            4,
            "packed",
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
        let tokenizer =
            crate::tokenizer::Tokenizer::load(&format!("{dir}/tokenizer.json")).unwrap();
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let spec = SampleSpec {
            temperature: 0.7,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            top_n: 5,
        };
        let mut results = Vec::new();
        for (index, prompt) in prompts.iter().enumerate() {
            let ids = |v: &serde_json::Value| -> Vec<u32> {
                v["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect()
            };
            let left = ids(&b[index]);
            let right = ids(&c[index]);
            let Some(div) = left.iter().zip(&right).position(|(a, b)| a != b) else {
                continue;
            };
            assert!(div > 0);
            let rendered = ChatFormat::Qwen35.render(
                vec![Message {
                    role: "user".into(),
                    content: prompt.clone(),
                    ..Default::default()
                }],
                None,
                false,
            );
            let tokens = tokenizer.encode(&rendered).unwrap();
            r.reset().unwrap();
            r.forward_chunk(&tokens, true).unwrap();
            let mut rng = crate::rng::Rng::new(42);
            let mut input: Option<Tensor> = None;
            for i in 0..=div {
                let u = rng.next_f64() as f32;
                let original = r.sample(&spec, &left[..i], u).unwrap();
                assert_eq!(
                    original.token, left[i],
                    "baseline replay mismatch prompt={index} token={i}"
                );
                if i == div {
                    let x = input.take().expect("head input");
                    let w = &r.weights;
                    let QuantWeight::Packed {
                        trellis,
                        lut,
                        suh,
                        svh,
                        suh_f16,
                        svh_f16,
                        codebook,
                        layout,
                        ..
                    } = w.q("lm_head.weight").unwrap()
                    else {
                        panic!("packed head required")
                    };
                    let y = if let Some(ptx) = &exact_ptx {
                        crate::fused::mcg6_exact_head(trellis, &x, lut, suh, svh, ptx).unwrap()
                    } else {
                        crate::fused::exllama_gemm_batch(
                            trellis,
                            &x.unsqueeze(0).unwrap(),
                            suh_f16,
                            svh_f16,
                            *layout,
                            codebook.id(),
                            Some(3),
                        )
                        .unwrap()
                        .squeeze(0)
                        .unwrap()
                        .to_dtype(DType::F16)
                        .unwrap()
                    }
                    .to_dtype(DType::F32)
                    .unwrap();
                    r.state.logits = Some(y);
                    let modified = r.sample(&spec, &left[..i], u).unwrap();
                    results.push(serde_json::json!({"prompt_index":index,"token_index":i,"uniform":u,"serving_baseline":left[i],"serving_candidate":right[i],"replay_baseline":original.token,"replay_candidate":modified.token,"candidate_reproduced":modified.token==right[i],"matches_baseline":modified.token==left[i]}));
                    break;
                }
                r.lm_head_inputs = Some(Vec::new());
                r.forward_logits(&[left[i]], true).unwrap();
                input = r.lm_head_inputs.take().unwrap().pop();
            }
        }
        assert!(!results.is_empty(), "fixture must contain a divergence");
        std::fs::write(
            output,
            serde_json::to_vec_pretty(&serde_json::json!({"results":results})).unwrap(),
        )
        .unwrap();
        if exact_ptx.is_some() {
            assert!(
                results
                    .iter()
                    .all(|r| r["matches_baseline"].as_bool() == Some(true)),
                "exact specialization changed sampled decisions"
            );
        }
        eprintln!("MCG_SAMPLED_DIVERGENCES_COMPLETE count={}", results.len());
    }

    /// Test-only bit-exact head specialization, evaluated on captured real
    /// inputs and timed with event spans (not a serving benchmark).
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires 2B model, captured inputs and external diagnostic PTX"]
    fn cuda_real_mcg_exact_head_prototype() {
        use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let capture = std::env::var("MATCHED_LM_HEAD_CAPTURE_DIR").expect("capture path");
        let ptx =
            std::fs::read_to_string(std::env::var("MATCHED_MCG_EXACT_PTX").expect("PTX path"))
                .unwrap();
        let output = std::env::var("MATCHED_LM_HEAD_HISTORY_OUTPUT").expect("output path");
        assert!(
            !GpuWeights::mcg6_head_gemm_enabled() && !GpuWeights::mcg6_exact_head_enabled(),
            "requires fallback reference"
        );
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let r = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &r.weights;
        let QuantWeight::Packed {
            trellis,
            lut,
            suh,
            svh,
            codebook,
            layout,
            ..
        } = w.q("lm_head.weight").unwrap()
        else {
            panic!("packed head required")
        };
        assert!(GpuWeights::mcg6_head_gemm_eligible(
            *layout,
            codebook.id(),
            DType::F16
        ));
        let mut files: Vec<_> = std::fs::read_dir(capture)
            .unwrap()
            .map(|x| x.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        assert_eq!(files.len(), 6);
        let mut results = Vec::new();
        let mut last_x = None;
        for path in files {
            let data = candle_core::safetensors::load(&path, &Device::Cpu).unwrap();
            let x = data["input"].to_device(&w.device).unwrap();
            let fallback = w
                .linear("lm_head.weight", &x)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let candidate = crate::fused::mcg6_exact_head(trellis, &x, lut, suh, svh, &ptx)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let mut max = 0.0f32;
            let mut different = 0usize;
            for (&a, &b) in fallback.iter().zip(&candidate) {
                assert!(a.is_finite() && b.is_finite());
                max = max.max((a - b).abs());
                different += usize::from(a.to_bits() != b.to_bits());
            }
            results.push(serde_json::json!({"capture":path.file_name().unwrap().to_string_lossy(),"max_abs":max,"different_bits":different}));
            last_x = Some(x);
        }
        let x = last_x.unwrap();
        let Device::Cuda(device) = &w.device else {
            panic!("CUDA model required")
        };
        let stream = device.cuda_stream();
        let run = |candidate| {
            if candidate {
                crate::fused::mcg6_exact_head(trellis, &x, lut, suh, svh, &ptx).unwrap()
            } else {
                w.linear("lm_head.weight", &x).unwrap()
            }
        };
        for _ in 0..4 {
            run(false);
            run(true);
        }
        stream.synchronize().unwrap();
        let mut times = [Vec::new(), Vec::new()];
        for rep in 0..5 {
            for offset in 0..2 {
                let which = (rep + offset) % 2;
                let start = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                for _ in 0..8 {
                    run(which == 1);
                }
                let end = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                times[which].push(f64::from(start.elapsed_ms(&end).unwrap()) * 1000.0 / 8.0);
            }
        }
        std::fs::write(output,serde_json::to_vec_pretty(&serde_json::json!({"results":results,"baseline_us":times[0],"candidate_us":times[1]})).unwrap()).unwrap();
        assert!(
            results
                .iter()
                .all(|r| r["different_bits"].as_u64() == Some(0)),
            "exact prototype changed logits; results saved"
        );
        eprintln!("MCG_EXACT_HEAD_PROTOTYPE_COMPLETE samples=6");
    }

    /// Same real weights and fixed FP16 inputs as qwen35_projection_shapes.py.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL and MATCHED_SHAPE_OUTPUT"]
    fn cuda_real_projection_shape_benchmark() {
        use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        let dir =
            std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("EXLLAMA_TEST_PACKED_MTP_MODEL");
        let output = std::env::var_os("MATCHED_SHAPE_OUTPUT").expect("MATCHED_SHAPE_OUTPUT");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let runner = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &runner.weights;
        let Device::Cuda(device) = &w.device else {
            panic!("CUDA model required")
        };
        let stream = device.cuda_stream();
        let names = [
            "layers.20.mlp.gate_proj",
            "layers.0.linear_attn.in_proj_qkv",
            "layers.0.linear_attn.out_proj",
            "layers.10.mlp.down_proj",
        ];
        let mut results = Vec::new();
        for name in names {
            let QuantWeight::Packed {
                layout, codebook, ..
            } = w.q(name).expect("packed weight")
            else {
                panic!("expected packed projection")
            };
            let k = layout.k;
            let x: Vec<f32> = (0..k)
                .map(|i| (((i * 13) % 31) as f32 - 15.0) / 32.0)
                .collect();
            let x = Tensor::from_vec(x, (k,), &w.device)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
            for _ in 0..8 {
                w.linear(name, &x).unwrap();
            }
            stream.synchronize().unwrap();
            let mut timings = Vec::new();
            for _ in 0..5 {
                let begin = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                for _ in 0..32 {
                    w.linear(name, &x).unwrap();
                }
                let end = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                timings.push(f64::from(begin.elapsed_ms(&end).unwrap()) * 1000.0 / 32.0);
            }
            timings.sort_by(f64::total_cmp);
            let y = w
                .linear(name, &x)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            eprintln!(
                "SHAPE_BENCH {name} {}x{} words={} cb={} median_us={:.3}",
                layout.k,
                layout.n,
                layout.words_per_tile,
                codebook.id(),
                timings[2]
            );
            results.push(serde_json::json!({"name":name,"k":layout.k,"n":layout.n,"words":layout.words_per_tile,"codebook":codebook.id(),"timings_us":timings,"output":y}));
        }
        std::fs::write(
            output,
            serde_json::to_vec(&serde_json::json!({"results":results})).unwrap(),
        )
        .unwrap();
    }

    /// Inventory actual verification dispatch on the real packed checkpoint.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL and MATCHED_MTP_DISPATCH_TRACE; exclusive CUDA device"]
    fn cuda_real_mtp_verification_dispatch_inventory() {
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        assert!(std::env::var_os("MATCHED_MTP_DISPATCH_TRACE").is_some());
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let runner = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &runner.weights;
        let mut names: Vec<_> = w
            .qhat
            .keys()
            .filter(|name| name.starts_with("model.language_model.layers."))
            .collect();
        names.sort();
        let mut count = 0;
        for name in names {
            let QuantWeight::Packed { layout, .. } = &w.qhat[name] else {
                continue;
            };
            let x = Tensor::zeros((4, layout.k), DType::F16, &w.device).unwrap();
            let y = w.linear_batch_with_tile(name, &x, Some(0)).unwrap();
            assert_eq!(y.dims(), &[4, layout.n]);
            count += 1;
        }
        assert!(count > 0);
        runner.synchronize().unwrap();
        eprintln!("VERIFY_DISPATCH_COMPLETE projections={count}");
    }

    /// Matched verification projection screen; output allocations are equal in all legs.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL and MATCHED_VERIFY_SHAPE_OUTPUT; exclusive CUDA device"]
    fn cuda_real_mtp_verification_shape_screen() {
        use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        let dir = std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("model path");
        let output = std::env::var("MATCHED_VERIFY_SHAPE_OUTPUT").expect("output path");
        assert_eq!(crate::compute::init("gpu", 4), crate::compute::Backend::Gpu);
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let runner = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &runner.weights;
        let Device::Cuda(device) = &w.device else {
            panic!("CUDA model required")
        };
        let stream = device.cuda_stream();
        let names = [
            "layers.20.mlp.gate_proj",
            "layers.20.mlp.up_proj",
            "layers.10.mlp.down_proj",
            "layers.0.linear_attn.in_proj_qkv",
        ];
        let choices = [("auto", 0), ("gemm4", 4), ("gemv", 6)];
        let mut results = Vec::new();
        for name in names {
            let QuantWeight::Packed {
                layout, codebook, ..
            } = w.q(name).unwrap()
            else {
                panic!("packed weight required")
            };
            let values: Vec<f32> = (0..4 * layout.k)
                .map(|i| (((i * 13 + (i / layout.k) * 7) % 31) as f32 - 15.0) / 32.0)
                .collect();
            let x = Tensor::from_vec(values, (4, layout.k), &w.device)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
            for (_, tile) in choices {
                for _ in 0..4 {
                    w.linear_batch_with_tile(name, &x, Some(tile)).unwrap();
                }
            }
            stream.synchronize().unwrap();
            let mut timings = vec![Vec::new(); choices.len()];
            for rep in 0..5 {
                for offset in 0..choices.len() {
                    let index = (rep + offset) % choices.len();
                    let start = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                    for _ in 0..16 {
                        w.linear_batch_with_tile(name, &x, Some(choices[index].1))
                            .unwrap();
                    }
                    let end = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                    timings[index].push(f64::from(start.elapsed_ms(&end).unwrap()) * 1000.0 / 16.0);
                }
            }
            let mut outputs = Vec::new();
            for (index, (label, tile)) in choices.into_iter().enumerate() {
                let y = w
                    .linear_batch_with_tile(name, &x, Some(tile))
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                outputs
                    .push(serde_json::json!({"mode":label,"timings_us":timings[index],"output":y}));
            }
            results.push(serde_json::json!({"name":name,"k":layout.k,"n":layout.n,"words":layout.words_per_tile,"codebook":codebook.id(),"rows":4,"results":outputs}));
        }
        std::fs::write(
            output,
            serde_json::to_vec(&serde_json::json!({"results":results})).unwrap(),
        )
        .unwrap();
        eprintln!("VERIFY_SHAPE_SCREEN_COMPLETE count=4");
    }

    /// Same actual-weight, shape-weighted protocol as the upstream Python
    /// harness. CUDA events include work between launches, not checkpoint load.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "requires EXLLAMA_TEST_PACKED_MTP_MODEL and a CUDA device"]
    fn cuda_bench_packed_projection_rows() {
        use candle_core::cuda_backend::cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
        let dir =
            std::env::var("EXLLAMA_TEST_PACKED_MTP_MODEL").expect("set the checkpoint directory");
        assert!(matches!(
            crate::compute::init("gpu", 4),
            crate::compute::Backend::Gpu
        ));
        let mut model = crate::model::load(
            &dir,
            128,
            4,
            "packed",
            crate::model::GpuWeightMode::Packed,
            None,
            crate::vision::Mode::Off,
        )
        .unwrap();
        let runner = (&mut *model.decoder as &mut dyn std::any::Any)
            .downcast_mut::<crate::model::qwen35::Qwen35>()
            .unwrap()
            .cuda_runner_for_test();
        let w = &runner.weights;
        let Device::Cuda(device) = &w.device else {
            panic!("CUDA model required")
        };
        let stream = device.cuda_stream();
        let mut groups = std::collections::BTreeMap::<_, Vec<&str>>::new();
        for (name, q) in &w.qhat {
            let QuantWeight::Packed {
                layout, codebook, ..
            } = q
            else {
                continue;
            };
            if name == "lm_head"
                || name.starts_with("model.language_model.layers.")
                || name.starts_with("model.layers.")
            {
                groups
                    .entry((layout.k, layout.n, layout.words_per_tile, codebook.id()))
                    .or_default()
                    .push(name);
            }
        }
        assert!(!groups.is_empty(), "no packed text projections");
        let mut totals = [[0.0f64; 7]; 4];
        let mut linears = 0;
        let tiles = [None, Some(1), Some(2), Some(3), Some(4), Some(6)];
        for ((k, n, words, cb), mut names) in groups {
            names.sort_unstable();
            // Rotate the same evenly spaced checkpoint tensors (up to a
            // 128 MiB working set) as the upstream wheel microbenchmark.
            let weight_bytes = (k / 16) * (n / 16) * words * 2;
            let count = names
                .len()
                .min((128usize * 1024 * 1024).div_ceil(weight_bytes));
            let selected: Vec<_> = (0..count).map(|i| names[i * names.len() / count]).collect();
            let x = Tensor::randn(0f32, 1f32, (4, k), &w.device).unwrap();
            let rows: Vec<_> = (0..4).map(|i| x.get(i).unwrap().copy().unwrap()).collect();
            for (row_index, total) in totals.iter_mut().enumerate() {
                let m = row_index + 1;
                let batch = x.narrow(0, 0, m).unwrap();
                let run = |leg: usize, i: usize| {
                    let name = selected[i % count];
                    if leg == 0 {
                        for row in &rows[..m] {
                            w.linear(name, row).unwrap();
                        }
                    } else {
                        w.linear_batch_with_tile(name, &batch, tiles[leg - 1])
                            .unwrap();
                    }
                };
                for i in 0..count.max(8) {
                    for leg in 0..total.len() {
                        run(leg, i);
                    }
                }
                stream.synchronize().unwrap();
                let steps = 48usize.div_ceil(count) * count;
                let mut timings: [Vec<f64>; 7] = std::array::from_fn(|_| Vec::new());
                for rep in 0..timings.len() {
                    for delta in 0..timings.len() {
                        let leg = (rep + delta) % timings.len();
                        let start = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                        for i in 0..steps {
                            run(leg, i);
                        }
                        let end = stream.record_event(Some(CU_EVENT_DEFAULT)).unwrap();
                        let us = f64::from(start.elapsed_ms(&end).unwrap()) * 1000.0 / steps as f64;
                        timings[leg].push(us);
                    }
                }
                let medians = timings.map(|mut times| {
                    times.sort_by(f64::total_cmp);
                    times[3]
                });
                for (sum, us) in total.iter_mut().zip(medians) {
                    *sum += us * names.len() as f64 / 1000.0;
                }
                let [eager, s5, s1, s2, s3, s4, gemv] = medians;
                eprintln!("[packed rows] {k}x{n} {}bpw cb={cb} rows={m} count={} cycled={count} eager={eager:.3}us s5={s5:.3}us s1={s1:.3}us s2={s2:.3}us s3={s3:.3}us s4={s4:.3}us gemv={gemv:.3}us", words as f64 / 16.0, names.len());
            }
            linears += names.len();
        }
        for (i, [eager, s5, s1, s2, s3, s4, gemv]) in totals.into_iter().enumerate() {
            eprintln!("[packed rows] weighted {linears} linears rows={}: eager={eager:.3}ms s5={s5:.3}ms s1={s1:.3}ms s2={s2:.3}ms s3={s3:.3}ms s4={s4:.3}ms gemv={gemv:.3}ms", i + 1);
        }
    }

    fn check_ragged_decode_batch(weights: Arc<GpuWeights>, tolerance: f32) {
        let mut a = GpuRunner::new(weights.clone()).unwrap();
        let mut b = a.spawn().unwrap();
        let mut ref_a = a.spawn().unwrap();
        let mut ref_b = a.spawn().unwrap();
        for (lane, reference, prompt) in [
            (&mut a, &mut ref_a, &[1, 0][..]),
            (&mut b, &mut ref_b, &[2, 0, 3, 1, 2][..]),
        ] {
            lane.forward_chunk(prompt, true).unwrap();
            reference.restore(&lane.snapshot().unwrap()).unwrap();
        }
        let spec = SampleSpec {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            top_n: 2,
        };
        let compare = |lane: &GpuRunner, reference: &mut GpuRunner, token| {
            reference.forward_loop(&[token], true).unwrap();
            assert_eq!(lane.position(), reference.position());
            let read = |r: &GpuRunner| r.state.logits.as_ref().unwrap().to_vec1::<f32>().unwrap();
            let (got, expected) = (read(lane), read(reference));
            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(expected) {
                assert!(
                    (g - e).abs() <= tolerance * (1.0 + e.abs()),
                    "batched={g}, eager={e}"
                );
            }
            let sampled = lane.sample(&spec, &[], 0.5).unwrap();
            let expected = reference.sample(&spec, &[], 0.5).unwrap();
            assert_eq!(sampled.token, expected.token);
            assert!((sampled.logprob - expected.logprob).abs() <= tolerance * 4.0);
        };
        GpuRunner::advance_decode_batch(&mut [&mut a, &mut b], &[0, 3]).unwrap();
        compare(&a, &mut ref_a, 0);
        compare(&b, &mut ref_b, 3);
        GpuRunner::advance_decode_batch(&mut [&mut b, &mut a], &[1, 2]).unwrap();
        compare(&a, &mut ref_a, 2);
        compare(&b, &mut ref_b, 1);
        a.forward_loop(&[3], true).unwrap();
        compare(&a, &mut ref_a, 3);
    }

    #[test]
    fn ragged_device_decode_batch_matches_eager_on_cpu() {
        // Both paths are fp16/packed device kernels with different reduction
        // orders (GEMV vs GEMM, batched vs warp-split dot), so they are NOT
        // bit-identical across architectures: x86 agrees to ~0.002, but on
        // aarch64 the F16 kernels diverge by up to ~0.25+ (observed 0.22 on
        // macos-latest). Keep the tolerance at that level — the sampled-token
        // equality assertion below is the real batched-vs-eager parity guard;
        // a shape/broadcast regression still trips this with huge margin.
        check_ragged_decode_batch(tiny_forward_weights(&Device::Cpu, 4, 8, 8), 0.3);
        check_ragged_decode_batch(tiny_packed_weights(&Device::Cpu, 8), 0.3);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_ragged_decode_batch_matches_eager() {
        if candle_core::utils::cuda_is_available() {
            let dev = Device::new_cuda(0).unwrap();
            check_ragged_decode_batch(tiny_forward_weights(&dev, 4, 8, 8), 0.005);
            check_ragged_decode_batch(tiny_packed_weights(&dev, 8), 0.02);
        }
    }

    fn check_recurrent_half(dev: &Device) {
        let mut weights = tiny_forward_weights(dev, 4, 8, 8);
        let mut reference = GpuRunner::new(weights.clone()).unwrap();
        // Use a separate weight object so only the test arm changes storage.
        weights = tiny_forward_weights(dev, 4, 8, 8);
        Arc::get_mut(&mut weights).unwrap().cfg.recurrent_fp16 = true;
        let mut half = GpuRunner::new(weights).unwrap();
        assert!(half.supports_decode_batch());
        let got = half.forward(&[0, 1, 2]).unwrap();
        let want = reference.forward(&[0, 1, 2]).unwrap();
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 0.02, "FP16 prefill {a}, FP32 {b}");
        }
        half.reset().unwrap();
        reference.reset().unwrap();
        for id in [0, 1, 2, 3, 0, 2] {
            let want = reference.forward(&[id]).unwrap();
            let got = half.forward(&[id]).unwrap();
            for (a, b) in got.iter().zip(want) {
                assert!((a - b).abs() < 0.02, "FP16 {a}, FP32 {b}");
            }
        }
        for (conv, _, state) in &half.state.linear {
            assert_eq!(conv.dtype(), DType::BF16);
            assert_eq!(state.dtype(), DType::F16);
        }
        let snap = half.snapshot().unwrap();
        let expected = half.forward(&[3]).unwrap();
        half.reset().unwrap();
        half.restore(&snap).unwrap();
        assert_eq!(half.forward(&[3]).unwrap(), expected);
    }

    fn check_compact_rollback(dev: &Device) {
        let mut weights = tiny_forward_weights(dev, 4, 8, 24);
        Arc::get_mut(&mut weights).unwrap().cfg.recurrent_fp16 = true;
        let candidate = [3, 0, 2, 1];
        for consumed in 1..=4 {
            let mut runner = GpuRunner::new(weights.clone()).unwrap();
            runner.forward_chunk(&[0, 2, 1, 0], true).unwrap();
            let mut reference = runner.spawn().unwrap();
            reference.restore(&runner.snapshot().unwrap()).unwrap();
            reference
                .forward_chunk(&candidate[..consumed], true)
                .unwrap();
            runner
                .score_mtp_block(candidate.to_vec(), None, false)
                .unwrap();
            for &id in &candidate[1..consumed] {
                assert!(runner.consume_verified_row(id).unwrap());
            }
            runner.discard_unverified_suffix().unwrap();
            assert_eq!(runner.position(), reference.position());
            for ((conv, pos, state), (expected_conv, expected_pos, expected_state)) in
                runner.state.linear.iter().zip(&reference.state.linear)
            {
                assert_eq!(pos, expected_pos);
                let read = |t: &Tensor| {
                    t.to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                };
                assert_eq!(read(conv), read(expected_conv));
                for (a, b) in read(state).into_iter().zip(read(expected_state)) {
                    assert!((a - b).abs() <= 2e-5, "prefix={consumed}: {a} != {b}");
                }
            }
            for (a, b) in runner
                .forward(&[2])
                .unwrap()
                .into_iter()
                .zip(reference.forward(&[2]).unwrap())
            {
                assert!((a - b).abs() <= 0.02, "prefix={consumed}: {a} != {b}");
            }
        }
        check_ragged_decode_batch(weights, 0.02);
    }

    #[test]
    fn device_recurrent_half_storage() {
        check_recurrent_half(&Device::Cpu);
    }

    #[test]
    fn device_compact_prefill_batch_and_rollback() {
        check_compact_rollback(&Device::Cpu);
    }

    #[cfg(feature = "gpu-cuda")]
    fn compact_cuda_weights(dev: &Device) -> Arc<GpuWeights> {
        let mut weights = tiny_forward_weights(dev, 16, 16, 32);
        let w = Arc::get_mut(&mut weights).unwrap();
        w.cfg.recurrent_fp16 = true;
        w.cfg.linear_key_head_dim = 128;
        w.cfg.linear_value_head_dim = 128;
        let val_dim = 4 * 128;
        let conv_dim = 2 * 2 * 128 + val_dim;
        for (name, rows, cols) in [
            ("in_proj_qkv", conv_dim, 16),
            ("in_proj_z", val_dim, 16),
            ("out_proj", 16, val_dim),
        ] {
            w.mats.insert(
                format!("layers.0.linear_attn.{name}"),
                tiny_mat(dev, rows, cols),
            );
        }
        w.vecs.insert(
            "layers.0.linear_attn.conv1d.weight".into(),
            tiny_vec(dev, conv_dim * 4),
        );
        w.vecs.insert(
            "layers.0.linear_attn.norm.weight".into(),
            tiny_vec(dev, 128),
        );
        weights
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_compact_multilayer_ragged_decode_matches_eager() {
        let dev = Device::new_cuda(0).expect("CUDA device required");
        let mut weights = compact_cuda_weights(&dev);
        let w = Arc::get_mut(&mut weights).unwrap();
        let mats: Vec<_> = w
            .mats
            .iter()
            .filter_map(|(name, tensor)| {
                name.strip_prefix("layers.0.")
                    .map(|suffix| (format!("layers.2.{suffix}"), tensor.clone()))
            })
            .collect();
        let vecs: Vec<_> = w
            .vecs
            .iter()
            .filter_map(|(name, tensor)| {
                name.strip_prefix("layers.0.")
                    .map(|suffix| (format!("layers.2.{suffix}"), tensor.clone()))
            })
            .collect();
        w.mats.extend(mats);
        w.vecs.extend(vecs);
        w.cfg.num_layers = 3;
        w.cfg.layer_types.push("linear_attention".into());
        check_ragged_decode_batch(weights, 0.02);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_compact_ragged_decode_uses_slot_batch() {
        let dev = Device::new_cuda(0).expect("CUDA device required");
        assert!(gdn_scan::batch_supported(&dev, 2, 4, 128, 128));
        check_ragged_decode_batch(compact_cuda_weights(&dev), 0.02);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_compact_decode_graph_replays_and_recaptures_after_prefill() {
        let dev = Device::new_cuda(0).expect("CUDA device required");
        let weights = compact_cuda_weights(&dev);
        assert!(gdn_scan::graph_supported(&dev, 2, 4, 128, 128));
        let mut eager = GpuRunner::new(weights.clone()).unwrap();
        let mut graphed = GpuRunner::new(weights).unwrap();
        graphed.graph_decode = true;
        eager.graph_decode = false;
        for prompt in [[0, 1], [1, 0]] {
            eager.forward_chunk(&prompt, true).unwrap();
            graphed.forward_chunk(&prompt, true).unwrap();
            assert!(graphed.graphs.is_none());
            for id in [2, 1, 3, 0, 1] {
                let expected = eager.forward(&[id]).unwrap();
                let actual = graphed.forward(&[id]).unwrap();
                assert!(
                    graphed.graphs.is_some(),
                    "must actually capture and replay CUDA"
                );
                for (a, b) in actual.into_iter().zip(expected) {
                    assert!((a - b).abs() <= 0.02, "graph={a}, eager={b}");
                }
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_compact_prefill_batch_and_rollback() {
        check_compact_rollback(&Device::new_cuda(0).expect("CUDA device required"));
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_recurrent_half_storage() {
        check_recurrent_half(&Device::new_cuda(0).expect("CUDA device required"));
    }

    /// Runs the whole device forward on candle's CPU device with a tiny model.
    /// This catches shape/broadcast bugs in every branch without needing a GPU.
    #[test]
    fn device_forward_runs_end_to_end_on_cpu() {
        let (_cfg, gw) = tiny_forward_fixture();
        let mut runner = GpuRunner::new(gw).unwrap();
        // Prefill three tokens (exercises full attention with tlen > 1).
        let logits = runner.forward(&[0, 1, 2]).unwrap();
        assert_eq!(logits.len(), 4);
        assert!(logits.iter().all(|x| x.is_finite()), "non-finite logits");
        // Decode one more token (continues both attention states).
        let logits = runner.forward(&[3]).unwrap();
        assert_eq!(logits.len(), 4);
        assert!(logits.iter().all(|x| x.is_finite()), "non-finite logits");
    }

    #[test]
    fn fp16_activation_forward_matches_fp32_on_cpu() {
        let (_, weights) = tiny_forward_fixture();
        let mut fp32 = GpuRunner::new(weights.clone()).unwrap();
        let mut fp16 = GpuRunner::new(weights).unwrap();
        fp16.activation_dtype = DType::F16;
        let compare = |got: &[f32], expected: &[f32]| {
            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(expected) {
                assert!((g - e).abs() < 0.015, "fp16 {g}, fp32 {e}");
            }
        };
        compare(
            &fp16.forward(&[0, 1, 2]).unwrap(),
            &fp32.forward(&[0, 1, 2]).unwrap(),
        );
        let snap = fp16.snapshot().unwrap();
        assert_eq!(snap.logits.as_ref().unwrap().dtype(), DType::F32);
        let actual = fp16.forward(&[3]).unwrap();
        compare(&actual, &fp32.forward(&[3]).unwrap());
        fp16.restore(&snap).unwrap();
        assert_eq!(fp16.forward(&[3]).unwrap(), actual);
    }

    /// Cross-implementation guard: the device tests above compare GPU ops to
    /// other GPU ops, so a wrong-but-finite forward could pass. Run the CPU
    /// decoder on the *same* tiny weights and compare the final logits.
    /// The engine's chunked prefill (no logits on all but the last chunk) must
    /// match the per-token fallback exactly, including conv-state rollover
    /// across chunks — the property that keeps batched prefill and decode
    /// outputs identical to today.
    #[test]
    fn chunked_prefill_with_late_logits_matches_per_token_fallback_on_cpu() {
        let (_cfg, gw) = tiny_forward_fixture();
        let mut runner_batch = GpuRunner::new(gw.clone()).unwrap();
        runner_batch.forward_chunk(&[0, 1], false).unwrap();
        runner_batch.forward_chunk(&[2, 3], true).unwrap();
        let logits_batch = runner_batch
            .state
            .logits
            .as_ref()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(runner_batch.state.position, 4);
        let mut runner_seq = GpuRunner::new(gw.clone()).unwrap();
        runner_seq.forward_loop(&[0, 1], false).unwrap();
        runner_seq.forward_loop(&[2, 3], true).unwrap();
        let logits_seq = runner_seq
            .state
            .logits
            .as_ref()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(runner_seq.state.position, 4);
        assert_eq!(logits_batch.len(), logits_seq.len());
        for (i, (a, b)) in logits_batch.iter().zip(logits_seq.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-2,
                "logit {} differs between chunked batched and per-token paths: batched={} seq={}",
                i,
                a,
                b
            );
        }
    }

    /// The batched prompt prefill must produce the same final logits as the
    /// per-token fallback on the same weights (this is the CPU-device A/B; the
    /// CUDA real-GPU parity is covered by the live host tests).
    #[test]
    fn batched_prefill_matches_per_token_fallback_on_cpu() {
        let (_cfg, gw) = tiny_forward_fixture();
        let ids = &[0u32, 1, 2];
        let mut runner_batch = GpuRunner::new(gw.clone()).unwrap();
        runner_batch.forward_chunk(ids, true).unwrap();
        let logits_batch = runner_batch
            .state
            .logits
            .as_ref()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(runner_batch.state.position, 3);
        let mut runner_seq = GpuRunner::new(gw.clone()).unwrap();
        runner_seq.forward_loop(ids, true).unwrap();
        let logits_seq = runner_seq
            .state
            .logits
            .as_ref()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(runner_seq.state.position, 3);
        assert_eq!(logits_batch.len(), logits_seq.len());
        for (i, (a, b)) in logits_batch.iter().zip(logits_seq.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-2,
                "logit {} differs between batched and per-token paths: batched={} seq={}",
                i,
                a,
                b
            );
        }
    }

    #[test]
    fn device_forward_matches_cpu_forward_on_same_weights() {
        let (cfg, gw) = tiny_forward_fixture();
        let mut weights = HashMap::new();
        for (name, t) in &gw.mats {
            let dims = t.dims();
            let (rows, cols) = (dims[0], dims[1]);
            let bits: Vec<f16> = t.to_vec2::<f16>().unwrap().into_iter().flatten().collect();
            let data: Vec<f32> = bits
                .into_iter()
                .map(|v| crate::exl3::half_to_f32(v.to_bits()))
                .collect();
            weights.insert(
                name.clone(),
                crate::tensor::Matrix::from_vec(rows, cols, data),
            );
        }
        let mut vectors = HashMap::new();
        for (name, t) in &gw.vecs {
            vectors.insert(name.clone(), t.to_vec1::<f32>().unwrap());
        }
        let cos: Vec<f32> = gw
            .rope_cos
            .to_vec2::<f32>()
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        let sin: Vec<f32> = gw
            .rope_sin
            .to_vec2::<f32>()
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        let factor = (2 * cfg.rope_half) as f32 / cfg.head_dim as f32;
        let model_cfg = Qwen35Config {
            num_layers: cfg.num_layers,
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            layer_types: cfg.layer_types.clone(),
            full_attention_interval: cfg.full_attention_interval,
            linear_conv_kernel_dim: cfg.linear_conv_kernel_dim,
            linear_key_head_dim: cfg.linear_key_head_dim,
            linear_num_key_heads: cfg.linear_num_key_heads,
            linear_num_value_heads: cfg.linear_num_value_heads,
            linear_value_head_dim: cfg.linear_value_head_dim,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: 1e4,
            partial_rotary_factor: factor,
            rope_scaling: (1.0, 1.0),
            eos_token_ids: Vec::new(),
            enable_thinking: None,
        };
        let mut cpu = crate::model::qwen35::Qwen35::from_plain_parts(
            model_cfg,
            weights,
            vectors,
            cfg.context_size,
            1,
            cos,
            sin,
            cfg.rope_half,
        );
        let mut device = GpuRunner::new(gw).unwrap();
        let ids = [0u32, 1, 2];
        let a = cpu.forward(&ids).unwrap();
        let b = device.forward(&ids).unwrap();
        assert_eq!(a.len(), b.len());
        let argmax = |v: &[f32]| -> usize {
            v.iter()
                .enumerate()
                .max_by(|(_, x), (_, y)| x.partial_cmp(y).unwrap())
                .unwrap()
                .0
        };
        // fp16 device GEMMs permit small numeric drift; a wrong forward would
        // miss this tolerance (or flip the greedy token) either way.
        assert_eq!(argmax(&a), argmax(&b), "cpu={:?} device={:?}", a, b);
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!((x - y).abs() < 0.2, "logit {}: cpu={} device={}", i, x, y);
        }
    }

    #[test]
    fn quantized_matmul_runs_on_device() {
        let dev = Device::Cpu;
        let (k, n) = (128usize, 128usize);
        let wf: Vec<f16> = (0..k * n)
            .map(|i| f16::from_f32(((i * 11) % 17) as f32 / 20.0 - 0.4))
            .collect();
        let su: Vec<f32> = (0..k).map(|i| 1.0 + (i % 3) as f32 / 10.0).collect();
        let sv: Vec<f32> = (0..n).map(|i| 1.0 + (i % 5) as f32 / 10.0).collect();
        let x: Vec<f32> = (0..k).map(|i| (i % 7) as f32 / 10.0 - 0.3).collect();
        let parts = (
            Tensor::from_slice(&wf, (n, k), &dev).unwrap(),
            Tensor::from_slice(&su, (k,), &dev).unwrap(),
            Tensor::from_slice(&sv, (n,), &dev).unwrap(),
        );
        let xt = Tensor::from_slice(&x, (k,), &dev).unwrap();
        let cfg = GpuCfg {
            num_layers: 0,
            hidden_size: k,
            vocab_size: n,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 1,
            layer_types: Vec::new(),
            full_attention_interval: 1,
            linear_conv_kernel_dim: 1,
            linear_key_head_dim: 1,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_value_head_dim: 1,
            rms_norm_eps: 1e-6,
            context_size: 1,
            rope_half: 0,
            recurrent_fp16: false,
        };
        let gw = GpuWeights {
            device: dev.clone(),
            prefix: String::new(),
            cfg,
            mats: HashMap::new(),
            qhat: HashMap::new(),
            vecs: HashMap::new(),
            norm1: HashMap::new(),
            rope_cos: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            rope_sin: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            host_embedding: None,
        };
        // q_matmul consumes one weight with the Hadamards and sign vectors
        // folded in. Build it from the device-side fold reference here.
        let h128 = h128_sylvester(&dev);
        let folded = fold_hadamards(&parts.0, &h128)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .broadcast_mul(&parts.1.reshape((1, k)).unwrap())
            .unwrap()
            .broadcast_mul(&parts.2.reshape((n, 1)).unwrap())
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let got = gw.q_matmul(&folded, &xt).unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(got.len(), n);
        assert!(got.iter().all(|v| v.is_finite()));
    }

    /// Folding both Hadamards into W_hat must not change the linear result
    /// beyond the expected fp16 rounding (the old path mixed in f32, the new
    /// one bakes the mix into the fp16 weight).
    #[test]
    fn folded_q_matmul_matches_unfolded() {
        let dev = Device::Cpu;
        // Non-square: k=128 (one H_k block), n=256 (two H_n blocks).
        let (k, n) = (128usize, 256usize);
        let wf: Vec<f16> = (0..k * n)
            .map(|i| f16::from_f32(((i * 11) % 17) as f32 / 20.0 - 0.4))
            .collect();
        let su: Vec<f32> = (0..k).map(|i| 1.0 + (i % 3) as f32 / 10.0).collect();
        let sv: Vec<f32> = (0..n).map(|i| 1.0 + (i % 5) as f32 / 10.0).collect();
        let x: Vec<f32> = (0..k).map(|i| (i % 7) as f32 / 10.0 - 0.3).collect();
        let scale = 1.0 / 128.0f32.sqrt();
        let mut h = vec![0.0f32; 128 * 128];
        for i in 0..128 {
            for j in 0..128 {
                h[i * 128 + j] = if (i & j).count_ones() % 2 == 0 {
                    scale
                } else {
                    -scale
                };
            }
        }
        let h128 = Tensor::from_slice(&h, (128, 128), &dev).unwrap();
        let cfg = GpuCfg {
            num_layers: 0,
            hidden_size: k,
            vocab_size: n,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 1,
            layer_types: Vec::new(),
            full_attention_interval: 1,
            linear_conv_kernel_dim: 1,
            linear_key_head_dim: 1,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_value_head_dim: 1,
            rms_norm_eps: 1e-6,
            context_size: 1,
            rope_half: 0,
            recurrent_fp16: false,
        };
        let gw = GpuWeights {
            device: dev.clone(),
            prefix: String::new(),
            cfg,
            mats: HashMap::new(),
            qhat: HashMap::new(),
            vecs: HashMap::new(),
            norm1: HashMap::new(),
            rope_cos: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            rope_sin: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            host_embedding: None,
        };
        let w = Tensor::from_slice(&wf, (n, k), &dev).unwrap();
        let suh = Tensor::from_slice(&su, (k,), &dev).unwrap();
        let svh = Tensor::from_slice(&sv, (n,), &dev).unwrap();
        let xt = Tensor::from_slice(&x, (k,), &dev).unwrap();

        // Old decode path: two f32 Hadamard GEMMs around one f16 W_hat GEMV.
        let xr = gw.hadamard(&xt.mul(&suh).unwrap(), &h128).unwrap();
        let t = GpuWeights::matmul_w(&w, &xr).unwrap();
        let t = gw.hadamard(&t, &h128).unwrap();
        let expected = t.mul(&svh).unwrap().to_vec1::<f32>().unwrap();

        // New decode path: one GEMV. Test both the device-side reference fold
        // and the host fold used by `upload_device` in production. Both bake
        // the sign vectors into the f16 weight, so only one f16 rounding is
        // added relative to the old path.
        let folded = fold_hadamards(&w, &h128)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .broadcast_mul(&suh.reshape((1, k)).unwrap())
            .unwrap()
            .broadcast_mul(&svh.reshape((n, 1)).unwrap())
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let got = gw.q_matmul(&folded, &xt).unwrap().to_vec1::<f32>().unwrap();
        let host_bits = crate::exl3::fold_hadamards_host(&wf, n, k, &su, &sv).unwrap();
        let host_w = Tensor::from_slice(&host_bits, (n, k), &dev).unwrap();
        let host_got = gw.q_matmul(&host_w, &xt).unwrap().to_vec1::<f32>().unwrap();
        // Observed max error ~0.3% of the largest logit (extra fp16 roundings
        // from baking the Hadamards into the weight).
        let scale = got.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (a - b).abs() < 5e-3 + 5e-3 * scale,
                "logit {}: device-folded {} vs unfolded {}",
                i,
                a,
                b
            );
            assert!(
                (host_got[i] - b).abs() < 5e-3 + 5e-3 * scale,
                "logit {}: host-folded {} vs unfolded {}",
                i,
                host_got[i],
                b
            );
        }
    }

    /// Guard specifically against the v0.5.3 load bug where `fold_hadamards`
    /// read W_hat's `(n, k)` dims backwards and transposed the result, so any
    /// non-square quantized linear failed with a `matmul` dimension error.
    #[test]
    fn fold_preserves_shape_for_non_square_weights() {
        let dev = Device::Cpu;
        let scale = 1.0 / 128.0f32.sqrt();
        let mut h = vec![0.0f32; 128 * 128];
        for i in 0..128 {
            for j in 0..128 {
                h[i * 128 + j] = if (i & j).count_ones() % 2 == 0 {
                    scale
                } else {
                    -scale
                };
            }
        }
        let h128 = Tensor::from_slice(&h, (128, 128), &dev).unwrap();
        for (n, k) in [(256usize, 128usize), (128, 256), (1024, 128), (128, 1024)] {
            let w = Tensor::from_slice(&vec![f16::from_f32(0.1); n * k], (n, k), &dev).unwrap();
            let folded = fold_hadamards(&w, &h128).unwrap();
            assert_eq!(folded.dims(), &[n, k], "folded shape for {}x{}", n, k);
            let x = Tensor::from_slice(&vec![0.5f32; k], (k,), &dev).unwrap();
            let out = GpuWeights::matmul_w(&folded, &x).unwrap();
            assert_eq!(out.elem_count(), n, "output length for {}x{}", n, k);
        }
    }

    /// Untied checkpoints quantize lm_head under the bare name `lm_head`,
    /// while still storing an embedding table. `linear()` must use the
    /// quantized head, not the (correctly shaped) embedding fallback.
    #[test]
    fn linear_prefers_quantized_lm_head_over_tied_embedding() {
        let dev = Device::Cpu;
        let (k, n) = (128usize, 128usize);
        let wf: Vec<f16> = (0..k * n)
            .map(|i| f16::from_f32(((i * 11) % 17) as f32 / 20.0 - 0.4))
            .collect();
        let su: Vec<f32> = (0..k).map(|i| 1.0 + (i % 3) as f32 / 10.0).collect();
        let sv: Vec<f32> = (0..n).map(|i| 1.0 + (i % 5) as f32 / 10.0).collect();
        let parts = (
            Tensor::from_slice(&wf, (n, k), &dev).unwrap(),
            Tensor::from_slice(&su, (k,), &dev).unwrap(),
            Tensor::from_slice(&sv, (n,), &dev).unwrap(),
        );
        let emb: Vec<f16> = (0..k * n)
            .map(|i| f16::from_f32(((i * 3) % 7) as f32 / 10.0))
            .collect();
        let mut mats = HashMap::new();
        mats.insert(
            "embed_tokens.weight".to_string(),
            Tensor::from_slice(&emb, (n, k), &dev).unwrap(),
        );
        let mut qhat = HashMap::new();
        let cfg = GpuCfg {
            num_layers: 0,
            hidden_size: k,
            vocab_size: n,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 1,
            layer_types: Vec::new(),
            full_attention_interval: 1,
            linear_conv_kernel_dim: 2,
            linear_key_head_dim: 1,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_value_head_dim: 1,
            rms_norm_eps: 1e-6,
            context_size: 1,
            rope_half: 0,
            recurrent_fp16: false,
        };
        let scale = 1.0 / 128.0f32.sqrt();
        let mut h = vec![0.0f32; 128 * 128];
        for i in 0..128 {
            for j in 0..128 {
                h[i * 128 + j] = if (i & j).count_ones() % 2 == 0 {
                    scale
                } else {
                    -scale
                };
            }
        }
        let h128 = Tensor::from_slice(&h, (128, 128), &dev).unwrap();
        let folded = fold_hadamards(&parts.0, &h128)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .broadcast_mul(&parts.1.reshape((1, k)).unwrap())
            .unwrap()
            .broadcast_mul(&parts.2.reshape((n, 1)).unwrap())
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        qhat.insert("lm_head".to_string(), QuantWeight::Dense(folded.clone()));
        let gw = GpuWeights {
            device: dev.clone(),
            prefix: String::new(),
            cfg,
            mats,
            qhat,
            vecs: HashMap::new(),
            norm1: HashMap::new(),
            rope_cos: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            rope_sin: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            host_embedding: None,
        };
        let x: Vec<f32> = (0..k).map(|i| (i % 7) as f32 / 10.0 - 0.3).collect();
        let xt = Tensor::from_slice(&x, (k,), &dev).unwrap();
        let got = gw
            .linear("lm_head.weight", &xt)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let expected = gw.q_matmul(&folded, &xt).unwrap().to_vec1::<f32>().unwrap();
        let tied = GpuWeights::matmul_w(gw.embedding_table().unwrap(), &xt)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for i in 0..n {
            assert!((got[i] - expected[i]).abs() < 1e-5, "logit {} mismatch", i);
        }
        // Guard against a vacuous pass: the two paths must actually differ.
        assert!(
            got.iter()
                .zip(tied.iter())
                .any(|(a, b)| (a - b).abs() > 1e-3),
            "quantized head and tied embedding produced identical logits"
        );
    }

    #[test]
    fn f16_matmul_matches_f32_dot() {
        let dev = Device::Cpu;
        let w_data: Vec<f32> = (0..12)
            .map(|i| ((i * 17) % 23) as f32 / 10.0 - 1.0)
            .collect();
        let x_data: Vec<f32> = (0..4).map(|i| (i as f32) * 0.25 - 0.3).collect();
        let wf: Vec<f16> = w_data.iter().map(|&v| f16::from_f32(v)).collect();
        let w = Tensor::from_slice(&wf, (3, 4), &dev).unwrap();
        let x = Tensor::from_slice(&x_data, (4,), &dev).unwrap();
        let got = GpuWeights::matmul_w(&w, &x)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for j in 0..3 {
            let expect: f32 = (0..4)
                .map(|i| f16::from_f32(w_data[j * 4 + i]).to_f32() * x_data[i])
                .sum();
            // f16 GEMM accumulation order differs across candle backends
            // (macOS observed ~2e-4 on a ~0.06 result); allow a small absolute
            // tolerance while still catching real arithmetic errors.
            assert!((got[j] - expect).abs() < 1e-3, "{} vs {}", got[j], expect);
        }
    }

    /// A runner whose logits are a small host-provided vector, so the device
    /// sampler can be compared directly against the host sampler.
    fn sampler_runner(logits: &[f32]) -> GpuRunner {
        let dev = Device::Cpu;
        let cfg = GpuCfg {
            num_layers: 0,
            hidden_size: 4,
            vocab_size: logits.len(),
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 4,
            layer_types: Vec::new(),
            full_attention_interval: 1,
            linear_conv_kernel_dim: 2,
            linear_key_head_dim: 1,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_value_head_dim: 1,
            rms_norm_eps: 1e-6,
            context_size: 1,
            rope_half: 0,
            recurrent_fp16: false,
        };
        let gw = Arc::new(GpuWeights {
            device: dev.clone(),
            prefix: String::new(),
            cfg,
            mats: HashMap::new(),
            qhat: HashMap::new(),
            vecs: HashMap::new(),
            norm1: HashMap::new(),
            rope_cos: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            rope_sin: Tensor::zeros((1, 1), DType::F32, &dev).unwrap(),
            host_embedding: None,
        });
        let mut r = GpuRunner::new(gw).unwrap();
        r.state.logits = Some(Tensor::from_slice(logits, (logits.len(),), &dev).unwrap());
        r
    }

    fn sample_logits() -> Vec<f32> {
        (0..64).map(|i| ((i * 7) % 23) as f32 / 5.0 - 2.0).collect()
    }

    fn sample_params(spec: &SampleSpec) -> crate::params::Params {
        crate::params::Params {
            temperature: spec.temperature,
            top_p: spec.top_p,
            top_k: spec.top_k,
            repetition_penalty: spec.repetition_penalty,
            presence_penalty: spec.presence_penalty,
            frequency_penalty: spec.frequency_penalty,
            logit_bias: spec.logit_bias.clone(),
            ..crate::params::Params::default()
        }
    }

    /// Greedy and temperature-only sampling must agree with the host sampler,
    /// including all logit penalties/bias, for the same RNG draw.
    #[test]
    fn device_sample_matches_host_greedy_and_softmax() {
        let logits = sample_logits();
        let history = [3u32, 5, 3, 9];
        let base = SampleSpec {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.5,
            presence_penalty: 0.2,
            frequency_penalty: 0.1,
            logit_bias: vec![(2, 3.0), (11, -2.0)],
            top_n: 0,
        };
        // Greedy: no randomness involved.
        let got = sampler_runner(&logits)
            .sample(&base, &history, 0.5)
            .unwrap();
        let host = crate::engine::sample(
            &logits,
            &sample_params(&base),
            &mut crate::rng::Rng::new(1),
            &history,
        );
        assert_eq!(got.token, host, "greedy token");

        // Plain temperature sampling: compare against a transcription of
        // sample_softmax with the exact same uniform.
        let spec = SampleSpec {
            temperature: 0.8,
            ..base.clone()
        };
        let u = 0.37f64;
        let got = sampler_runner(&logits)
            .sample(&spec, &history, u as f32)
            .unwrap();
        let mut buf = Vec::new();
        let p = crate::engine::prepare_logits(&logits, &sample_params(&spec), &history, &mut buf);
        let max = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max) / spec.temperature;
        let sum: f64 = p
            .iter()
            .map(|&l| (l / spec.temperature - max).exp() as f64)
            .sum();
        let target = u * sum;
        let mut cum = 0.0f64;
        let mut expect = (p.len() - 1) as u32;
        for (i, &l) in p.iter().enumerate() {
            cum += (l / spec.temperature - max).exp() as f64;
            if cum >= target {
                expect = i as u32;
                break;
            }
        }
        assert_eq!(got.token, expect, "softmax token");
    }

    /// top-k and top-p nucleus sampling must select the same token as the host
    /// sampler for the same uniform draw.
    #[test]
    fn device_sample_matches_host_top_k_and_top_p() {
        let logits = sample_logits();
        let history = [7u32, 7, 12];
        let spec = SampleSpec {
            temperature: 0.9,
            top_p: 0.7,
            top_k: 5,
            repetition_penalty: 1.2,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            top_n: 0,
        };
        let u = 0.61f64;
        let got = sampler_runner(&logits)
            .sample(&spec, &history, u as f32)
            .unwrap();

        // The device sampler routes stochastic selection through the shared
        // host core, so the reference is the same core over the host's
        // penalty-adjusted logits with the identical uniform draw.
        let mut buf = Vec::new();
        let p = crate::engine::prepare_logits(&logits, &sample_params(&spec), &history, &mut buf);
        let expect = crate::engine::sample_adjusted(
            p,
            spec.temperature,
            spec.top_k,
            spec.top_p as f64,
            (u as f32) as f64,
        );
        assert_eq!(got.token, expect);
    }

    /// G1.2: top-k beyond the old 1024 cap (4096) selects the same token as
    /// the host core on a synthetic vocab wider than the cap.
    #[test]
    fn device_sample_top_k_4096_matches_host() {
        // Distinct values in [-2, 2): (i * P) mod M with M prime is
        // injective, and the 4/1e6 steps stay above the f32 ulp.
        let logits: Vec<f32> = (0..8192)
            .map(|i| (((i as u64 * 2654435761) % 1000003) as f32 / 1e6) * 4.0 - 2.0)
            .collect();
        let spec = SampleSpec {
            temperature: 0.8,
            top_p: 1.0,
            top_k: 4096,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            top_n: 0,
        };
        let u = 0.42f64;
        let got = sampler_runner(&logits)
            .sample(&spec, &[], u as f32)
            .unwrap();
        let expect = crate::engine::sample_adjusted(
            &logits,
            spec.temperature,
            spec.top_k,
            spec.top_p as f64,
            (u as f32) as f64,
        );
        assert_eq!(got.token, expect);
        assert!((got.token as usize) < logits.len());
    }

    /// G1.3a: the device radix-select path matches the host core on
    /// synthetic logits — exact top-k sets on distinct values, deterministic
    /// lowest-index truncation on boundary ties. Host-serial (real CUDA).
    #[test]
    fn cuda_topk_radix_matches_host() {
        if !candle_core::utils::cuda_is_available() {
            return;
        }
        let dev = Device::new_cuda(0).unwrap();
        let n = 248_320usize;
        let logits: Vec<f32> = (0..n)
            .map(|i| ((i as u64 * 2654435761) % 1000003) as f32 / 1e6 - 0.5)
            .collect();
        let t = Tensor::from_slice(&logits, (n,), &dev).unwrap();
        let (temp, u) = (0.8f32, 0.42f64);
        for &k in &[64usize, 1024, 4096] {
            let mut cands = crate::gpu::topk::radix_select_device(&t, k).expect("radix path");
            // Compare the entire set, including scores, ignoring atomic write order.
            cands.sort_unstable_by_key(|&(i, _)| i);
            let expected: Vec<_> = crate::gpu::topk::radix_select_ref(&logits, k)
                .unwrap()
                .into_iter()
                .map(|(i, score)| (i as u32, score))
                .collect();
            assert_eq!(cands, expected, "k={k}");
            let host = crate::engine::sample_adjusted(&logits, temp, k, 1.0, u);
            let got = crate::engine::sample_candidates(&cands, temp, k, 1.0, u);
            assert_eq!(got, host, "k={k}");
            // top_p interaction on the same set.
            let host_p = crate::engine::sample_adjusted(&logits, temp, k, 0.7, u);
            let got_p = crate::engine::sample_candidates(&cands, temp, k, 0.7, u);
            assert_eq!(got_p, host_p, "k={k} top_p=0.7");
        }
        // Invalid ranks fall back (None).
        assert!(crate::gpu::topk::radix_select_device(&t, 0).is_none());
        assert!(crate::gpu::topk::radix_select_device(&t, n).is_none());
        // Boundary ties: the superset is kept, truncation is deterministic
        // across calls (atomic compaction order varies) and matches the
        // reference finalization.
        let mut tie = vec![0.1f32; 64];
        tie[0] = 5.0;
        tie[1] = 3.0;
        tie[2] = 3.0;
        tie[3] = 3.0;
        tie[4] = 3.0;
        let tt = Tensor::from_slice(&tie, (64,), &dev).unwrap();
        let cands = crate::gpu::topk::radix_select_device(&tt, 2).expect("radix path");
        // k=2 boundary inside a four-way tie: every tied score is kept.
        assert_eq!(cands.len(), 5);
        let expect = {
            let rc = crate::gpu::topk::radix_select_ref(&tie, 2).unwrap();
            let rc32: Vec<(u32, f32)> = rc.iter().map(|&(i, l)| (i as u32, l)).collect();
            crate::engine::sample_candidates(&rc32, 1.0, 2, 1.0, 0.9)
        };
        for _ in 0..3 {
            let c = crate::gpu::topk::radix_select_device(&tt, 2).expect("radix path");
            let got = crate::engine::sample_candidates(&c, 1.0, 2, 1.0, 0.9);
            assert!(matches!(got, 0 | 1), "got={got}");
            assert_eq!(got, expect);
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_unfiltered_cdf_matches_host_or_falls_back() {
        if !candle_core::utils::cuda_is_available() {
            return;
        }
        let dev = Device::new_cuda(0).unwrap();
        let flat = Tensor::from_slice(&[0.0f32, 1.0, 0.0, 1.0], (4,), &dev).unwrap();
        assert_eq!(topk::unfiltered_cdf(&flat, 0.25), Some(1));
        assert_eq!(topk::unfiltered_cdf(&flat, 0.75), Some(3));
        assert_eq!(topk::unfiltered_cdf(&flat, 0.0), Some(0));
        assert_eq!(topk::unfiltered_cdf(&flat, 0.5), None);
        let weights: Vec<f32> = (0..248_320u32)
            .map(|i| (-((i.wrapping_mul(2654435761) >> 8) as f32) / 1_000_000.0).exp())
            .collect();
        let t = Tensor::from_slice(&weights, weights.len(), &dev).unwrap();
        for u in [0.01, 0.25, 0.42, 0.7, f32::from_bits(1.0f32.to_bits() - 1)] {
            assert_eq!(topk::unfiltered_cdf(&t, u), Some(inverse_cdf(&weights, u)));
        }
    }

    #[test]
    fn device_sampler_rejects_nonfinite_logprobs() {
        let spec = SampleSpec {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            top_n: 3,
        };
        for invalid in [f32::NAN, f32::NEG_INFINITY] {
            let result = sampler_runner(&[invalid; 8]).sample(&spec, &[], 0.0);
            assert!(result
                .err()
                .is_some_and(|e| e.contains("non-finite device sampling logprob")));
        }
    }

    /// The compact logprobs returned from device must match the host's
    /// `logprob_info` (same penalty-adjusted distribution, before sampling
    /// transforms), both for the chosen token and the top alternatives.
    #[test]
    fn device_logprobs_match_host() {
        let logits = sample_logits();
        let history = [4u32, 4, 4, 20];
        let spec = SampleSpec {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.3,
            presence_penalty: 0.1,
            frequency_penalty: 0.05,
            logit_bias: vec![(6, 1.5)],
            top_n: 4,
        };
        let got = sampler_runner(&logits)
            .sample(&spec, &history, 0.5)
            .unwrap();
        let mut buf = Vec::new();
        let p = crate::engine::prepare_logits(&logits, &sample_params(&spec), &history, &mut buf);
        let max = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = p.iter().map(|&v| (v as f64 - max).exp()).sum();
        let lp = |v: f32| (v as f64 - max - sum.ln()) as f32;
        let mut top: Vec<(usize, f32)> = p.iter().copied().enumerate().collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        top.truncate(spec.top_n);
        assert_eq!(got.top.len(), top.len());
        for ((id, value), (eid, evalue)) in got.top.iter().zip(&top) {
            assert_eq!(*id, *eid as u32);
            assert!(
                (value - lp(*evalue)).abs() < 1e-3,
                "{} vs {}",
                value,
                lp(*evalue)
            );
        }
        assert!(
            (got.logprob - lp(p[got.token as usize])).abs() < 1e-3,
            "chosen logprob {} vs {}",
            got.logprob,
            lp(p[got.token as usize])
        );
    }

    /// The post-prefill snapshot must carry device logits, otherwise `n > 1`
    /// choices would sample from stale/absent logits after `restore`.
    #[test]
    fn snapshot_restores_device_logits() {
        let logits = sample_logits();
        let runner = sampler_runner(&logits);
        let snap = runner.snapshot().unwrap();
        let mut runner2 = sampler_runner(&vec![0.0; logits.len()]);
        runner2.restore(&snap).unwrap();
        let got = runner2
            .state
            .logits
            .as_ref()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(got, logits);
    }

    /// Forward -> sample -> forward -> sample must work entirely on device.
    #[test]
    fn device_forward_then_sample_runs_end_to_end_on_cpu() {
        let dev = Device::Cpu;
        let cfg = GpuCfg {
            num_layers: 1,
            hidden_size: 4,
            vocab_size: 8,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 4,
            layer_types: vec!["full_attention".into()],
            full_attention_interval: 1,
            linear_conv_kernel_dim: 2,
            linear_key_head_dim: 1,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_value_head_dim: 1,
            rms_norm_eps: 1e-6,
            context_size: 8,
            rope_half: 0,
            recurrent_fp16: false,
        };
        let mut mats = HashMap::new();
        for (name, r, c) in [
            ("embed_tokens.weight", 8, 4),
            ("lm_head.weight", 8, 4),
            ("layers.0.self_attn.q_proj", 8, 4),
            ("layers.0.self_attn.k_proj", 4, 4),
            ("layers.0.self_attn.v_proj", 4, 4),
            ("layers.0.self_attn.o_proj", 4, 4),
            ("layers.0.mlp.gate_proj", 8, 4),
            ("layers.0.mlp.up_proj", 8, 4),
            ("layers.0.mlp.down_proj", 4, 8),
        ] {
            mats.insert(name.to_string(), tiny_mat(&dev, r, c));
        }
        let mut vecs = HashMap::new();
        for name in [
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "norm.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
        ] {
            vecs.insert(name.to_string(), tiny_vec(&dev, 4));
        }
        let gw = Arc::new(GpuWeights {
            device: dev.clone(),
            prefix: String::new(),
            cfg,
            mats,
            qhat: HashMap::new(),
            vecs,
            norm1: HashMap::new(),
            rope_cos: Tensor::zeros((8, 1), DType::F32, &dev).unwrap(),
            rope_sin: Tensor::zeros((8, 1), DType::F32, &dev).unwrap(),
            host_embedding: None,
        });
        let mut runner = GpuRunner::new(gw).unwrap();
        let spec = SampleSpec {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 0,
            repetition_penalty: 1.2,
            presence_penalty: 0.1,
            frequency_penalty: 0.0,
            logit_bias: vec![(1, 0.5)],
            top_n: 2,
        };
        runner.forward_logits(&[0, 1, 2], true).unwrap();
        let history = Vec::new();
        let first = runner.sample(&spec, &history, 0.5).unwrap();
        assert!(first.token < 8 && first.logprob.is_finite());
        assert_eq!(first.top.len(), 2);
        runner.forward_logits(&[first.token], true).unwrap();
        let second = runner.sample(&spec, &[first.token], 0.25).unwrap();
        assert!(second.token < 8 && second.logprob.is_finite());
    }

    /// The device sampler must not call `Tensor::cumsum`, which in candle
    /// 0.11 builds an `(n, n)` triangular matrix: ~246 GB at the real vocab
    /// size. `inverse_cdf` must handle a full-size vocab vector on the host
    /// with a bounded, tiny footprint and return the same id as a reference
    /// walk.
    #[test]
    fn inverse_cdf_handles_full_vocab_size() {
        let n = 248_320usize;
        let weights: Vec<f32> = (0..n)
            .map(|i| ((i * 37) % 101) as f32 / 100.0 + 0.01)
            .collect();
        let u = 0.37f32;
        let got = inverse_cdf(&weights, u);
        let total: f64 = weights.iter().map(|&v| v as f64).sum();
        let target = u as f64 * total;
        let mut cum = 0.0f64;
        let mut expect = (n - 1) as u32;
        for (i, &v) in weights.iter().enumerate() {
            cum += v as f64;
            if cum >= target {
                expect = i as u32;
                break;
            }
        }
        assert_eq!(got, expect);
        assert!((got as usize) < n);
    }

    #[test]
    fn f16_bits_roundtrip_through_tensor() {
        let bits: Vec<u16> = vec![0x3c00, 0x0000, 0xbc00, 0x3e00]; // 1, 0, -1, 1.5
        let vals: Vec<f16> = bits.iter().map(|&b| f16::from_bits(b)).collect();
        let t = Tensor::from_slice(&vals, (4,), &Device::Cpu).unwrap();
        let got = t.to_vec1::<f16>().unwrap();
        assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), bits);
    }

    #[test]
    fn graphed_causal_mask_broadcasts_over_tlen_only() {
        // Regression for the graphed-GQA mask: a (tlen,) mask must broadcast
        // over the context dim of a (nkv, tlen, groups) scores tensor WITHOUT
        // prepending an extra leading/trailing dim (where_cond requires exact
        // same shapes between cond and both operands).
        let dev = Device::Cpu;
        let (nkv, tlen, groups) = (2usize, 5usize, 3usize);
        let pos_val = 3u32;
        let t_range = Tensor::arange(0u32, tlen as u32, &dev).unwrap();
        let pos = Tensor::from_slice(&[pos_val], (1,), &dev).unwrap();
        let mask = t_range.broadcast_le(&pos).unwrap();
        assert_eq!(mask.dims(), &[tlen]);

        let scores = Tensor::from_slice(
            &vec![1.0f32; nkv * tlen * groups],
            (nkv, tlen, groups),
            &dev,
        )
        .unwrap();
        let neg = Tensor::full(-1e30f32, vec![nkv, tlen, groups], &dev).unwrap();
        let masked = mask
            .reshape((1, tlen, 1))
            .unwrap()
            .broadcast_as(vec![nkv, tlen, groups])
            .unwrap()
            .where_cond(&scores, &neg)
            .unwrap();
        assert_eq!(masked.dims(), &[nkv, tlen, groups]);
        let vals = masked.to_vec3::<f32>().unwrap();
        for (i, t) in vals.iter().enumerate() {
            for (j, row) in t.iter().enumerate() {
                for (k, &v) in row.iter().enumerate() {
                    let _ = (i, j, k);
                    // every row j <= pos keeps the score; j > pos gets neg
                    if j as u32 <= pos_val {
                        assert_eq!(v, 1.0, "t={j} should be kept");
                    } else {
                        assert_eq!(v, -1e30, "t={j} should be masked");
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "gpu-cuda"))]
mod graph_capture_tests {
    use super::*;
    use candle_core::cuda_backend::cudarc::driver::sys;

    #[test]
    fn cuda_verify_addressing_replays_at_changed_positions() {
        let dev = Device::new_cuda(0).unwrap();
        let Device::Cuda(cuda) = &dev else {
            unreachable!()
        };
        let stream = cuda.cuda_stream();
        let _lock = GRAPH_CAPTURE_LOCK.lock().unwrap();
        let _htod = cuda.enable_cuda_graph_htod_cache();
        let extent = verification_attention_extent(7, 64);
        assert_eq!(extent, verification_attention_extent(16, 64));
        assert_eq!(verification_attention_extent(33, 39), 39);
        let cache_positions = Tensor::arange(0u32, extent as u32, &dev).unwrap();
        let positions = Tensor::zeros(4, DType::U32, &dev).unwrap();
        let kv_idx = Tensor::zeros((4, 2), DType::U32, &dev).unwrap();
        let ring_read = Tensor::zeros(2, DType::U32, &dev).unwrap();
        let ring_write = Tensor::zeros((2, 2), DType::U32, &dev).unwrap();
        let cache = Tensor::zeros((extent, 2), DType::F16, &dev).unwrap();
        let kv = Tensor::ones((4, 2), DType::F16, &dev).unwrap();
        let conv = Tensor::zeros((2, 2), DType::F32, &dev).unwrap();
        let conv_before = Tensor::new(&[[1f32, 2.], [3., 4.]], &dev).unwrap();
        let conv_after = Tensor::new(&[[5f32, 6.], [7., 8.]], &dev).unwrap();
        let forward = |keep: &mut Vec<Tensor>| {
            let mask = verification_mask(&positions, &cache_positions, keep).unwrap();
            cache.scatter_set(&kv_idx, &kv, 0).unwrap();
            let prior = conv.index_select(&ring_read, 0).unwrap();
            conv.scatter_set(&ring_write, &conv_after, 0).unwrap();
            (mask, prior)
        };
        // Preload Candle modules; only test buffers are written by warmup.
        drop(forward(&mut Vec::new()));
        unsafe { stream.context().disable_event_tracking() };
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .unwrap();
        let mut keep = Vec::new();
        let (mask, prior) = forward(&mut keep);
        let graph = stream
            .end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .unwrap()
            .unwrap();
        unsafe { stream.context().enable_event_tracking() };
        for (start, slot) in [(3u32, 1u32), (12, 0)] {
            let ids = Tensor::arange(start, start + 4, &dev).unwrap();
            positions.inplace_op2(&ids, &CopyVerifyInput).unwrap();
            kv_idx
                .inplace_op2(
                    &ids.reshape((4, 1)).unwrap().repeat((1, 2)).unwrap(),
                    &CopyVerifyInput,
                )
                .unwrap();
            let ring = Tensor::new(&[slot, 1 - slot], &dev).unwrap();
            ring_read.inplace_op2(&ring, &CopyVerifyInput).unwrap();
            ring_write
                .inplace_op2(
                    &ring.reshape((2, 1)).unwrap().repeat((1, 2)).unwrap(),
                    &CopyVerifyInput,
                )
                .unwrap();
            conv.inplace_op2(&conv_before, &CopyVerifyInput).unwrap();
            cache.const_set(Scalar::F16(f16::ZERO)).unwrap();
            graph.launch().unwrap();
            let got = mask.reshape((4, extent)).unwrap().to_vec2::<f32>().unwrap();
            for (row, entries) in got.iter().enumerate() {
                for (i, &v) in entries.iter().enumerate() {
                    assert_eq!(
                        v,
                        if i <= start as usize + row {
                            0.0
                        } else {
                            f32::NEG_INFINITY
                        }
                    );
                }
            }
            let written = cache.to_vec2::<f16>().unwrap();
            for (i, row) in written.iter().enumerate() {
                assert_eq!(
                    row,
                    &vec![
                        if (start as usize..start as usize + 4).contains(&i) {
                            f16::ONE
                        } else {
                            f16::ZERO
                        };
                        2
                    ]
                );
            }
            let order =
                |a: &[Vec<f32>]| vec![a[slot as usize].clone(), a[(1 - slot) as usize].clone()];
            assert_eq!(
                prior.to_vec2::<f32>().unwrap(),
                order(&[vec![1., 2.], vec![3., 4.]])
            );
            assert_eq!(
                conv.to_vec2::<f32>().unwrap(),
                order(&[vec![5., 6.], vec![7., 8.]])
            );
        }
        drop(graph);
        drop(keep);
    }

    #[test]
    fn cuda_packed_gemm_graph_replays_with_changed_input() {
        if !candle_core::utils::cuda_is_available() {
            return;
        }
        let dev = Device::new_cuda(0).unwrap();
        let Device::Cuda(cuda) = &dev else {
            unreachable!()
        };
        let layout = PackedLayout {
            k: 512,
            n: 256,
            tiles_k: 32,
            tiles_n: 16,
            words_per_tile: 40,
            k_bits_int: 2,
            k_half: true,
        };
        let mut seed = 0xdead_beefu32;
        let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * layout.words_per_tile / 2)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed
            })
            .collect();
        let trellis = Tensor::from_vec(
            words,
            (layout.tiles_k * layout.tiles_n * layout.words_per_tile / 2,),
            &dev,
        )
        .unwrap();
        let suh = Tensor::ones(layout.k, DType::F16, &dev).unwrap();
        let svh = Tensor::ones(layout.n, DType::F16, &dev).unwrap();
        let x = Tensor::zeros(layout.k, DType::F16, &dev).unwrap();
        let stream = cuda.cuda_stream();
        let _lock = GRAPH_CAPTURE_LOCK.lock().unwrap();
        let _htod = cuda.enable_cuda_graph_htod_cache();
        let forward =
            || crate::fused::exllama_gemm(&trellis, &x, &suh, &svh, layout, DType::F32).unwrap();
        // Preload the module, autotune and construct eager references.
        let expected = [0.25, -0.5].map(|v| {
            x.const_set(Scalar::F16(f16::from_f32(v))).unwrap();
            forward().to_vec1::<f32>().unwrap()
        });
        assert_ne!(expected[0], expected[1]);
        unsafe { stream.context().disable_event_tracking() };
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .unwrap();
        let output = forward();
        let graph = stream
            .end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .unwrap()
            .unwrap();
        graph.upload().unwrap();
        for (v, expected) in [0.25, -0.5].into_iter().zip(expected) {
            x.const_set(Scalar::F16(f16::from_f32(v))).unwrap();
            graph.launch().unwrap();
            stream.synchronize().unwrap();
            assert_eq!(output.to_vec1::<f32>().unwrap(), expected);
        }
        drop(graph);
        unsafe { stream.context().enable_event_tracking() };
    }
}
