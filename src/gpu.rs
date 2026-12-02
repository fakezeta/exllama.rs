//! Device-resident Qwen3.5 decoder (built only with a `gpu` feature).
//!
//! This is a *separate* forward path from the CPU one in `model.rs`. All
//! weights, activations and recurrent state stay on the device for the whole
//! request; the only host transfers are the input token ids (at load time the
//! weights are uploaded once) and the final logits, copied back once per
//! `Model::forward` call. There is no per-layer host/device traffic.
//!
//! Weights are fp16 on device (codebook outputs are fp16 by construction),
//! activations are fp32 with a short fp16 cast around each GEMM.

use std::collections::HashMap;
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use half::f16;

use crate::exl3::{Codebook, Exl3Model, PackedLayout, PackedUpload};
use crate::model::ModelConfig;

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
fn matmul_c(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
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
}

/// One EXL3 linear on device. `Dense` is the original folded-f16 matrix;
/// `Packed` keeps the on-disk trellis verbatim and decodes it in the kernel.
enum QuantWeight {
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
    /// Decode and upload every weight once. Nothing is uploaded during inference.
    pub(crate) fn build(
        ex: &Exl3Model,
        config: &ModelConfig,
        context_size: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        rope_half: usize,
        device: &Device,
    ) -> Result<Arc<Self>, String> {
        Self::build_inner(
            ex,
            config,
            context_size,
            rope_cos,
            rope_sin,
            rope_half,
            device,
            false,
        )
    }

    /// Upload the EXL3 trellises themselves (no host decode, no requantization)
    /// and decode them on device during the forward.
    pub(crate) fn build_packed(
        ex: &Exl3Model,
        config: &ModelConfig,
        context_size: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        rope_half: usize,
        device: &Device,
    ) -> Result<Arc<Self>, String> {
        if !matches!(device, Device::Cuda(_)) {
            return Err("--gpu-weight-mode packed requires a CUDA device".into());
        }
        Self::build_inner(
            ex,
            config,
            context_size,
            rope_cos,
            rope_sin,
            rope_half,
            device,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_inner(
        ex: &Exl3Model,
        config: &ModelConfig,
        context_size: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        rope_half: usize,
        device: &Device,
        packed: bool,
    ) -> Result<Arc<Self>, String> {
        // Both attention paths map query heads onto KV heads by integer
        // division. A non-divisible count would index past the KV head array
        // in `narrow` (or silently group the wrong heads), so reject it up
        // front with a clear message.
        if config.num_key_value_heads == 0
            || !config
                .num_attention_heads
                .is_multiple_of(config.num_key_value_heads)
        {
            return Err(format!(
                "num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
                config.num_attention_heads, config.num_key_value_heads
            ));
        }
        if config.linear_num_key_heads == 0
            || !config
                .linear_num_value_heads
                .is_multiple_of(config.linear_num_key_heads)
        {
            return Err(format!(
                "linear_num_value_heads ({}) must be a multiple of linear_num_key_heads ({})",
                config.linear_num_value_heads, config.linear_num_key_heads
            ));
        }
        let mut mats = HashMap::new();
        for (name, m) in &ex.weights {
            if m.data.len() != m.rows * m.cols {
                return Err(format!(
                    "{}: weight buffer has {} elements, expected {} ({}, {})",
                    name,
                    m.data.len(),
                    m.rows * m.cols,
                    m.rows,
                    m.cols
                ));
            }
            let vals: Vec<f16> = m.data.iter().map(|&v| f16::from_f32(v)).collect();
            let t = Tensor::from_slice(&vals, (m.rows, m.cols), device)
                .map_err(|e| format!("{}: upload matrix: {}", name, e))?;
            mats.insert(name.clone(), t);
        }
        for (name, emb) in &ex.embeddings_f16 {
            if emb.data.len() != emb.rows * emb.cols {
                return Err(format!(
                    "{}: embedding buffer has {} elements, expected {} ({}, {})",
                    name,
                    emb.data.len(),
                    emb.rows * emb.cols,
                    emb.rows,
                    emb.cols
                ));
            }
            let vals: Vec<f16> = emb.data.iter().map(|&b| f16::from_bits(b)).collect();
            let t = Tensor::from_slice(&vals, (emb.rows, emb.cols), device)
                .map_err(|e| format!("{}: upload embedding: {}", name, e))?;
            mats.insert(name.clone(), t);
        }
        // Default: `upload_device` folds both Hadamards into W_hat on the host
        // and uploads only the final matrix, so the device never needs the
        // full-size intermediates a device-side fold would allocate.
        // Packed: upload the trellis verbatim and decode it in the forward.
        let mut luts: Vec<Option<Tensor>> = vec![None, None, None];
        let mut luts_i8: Vec<Option<Tensor>> = vec![None, None, None];
        let mut w_scales = [0.0f32; 3];
        let mut qhat = HashMap::new();
        let mut qhat_bytes = 0usize;
        for (name, ql) in &ex.linears {
            let qw = if packed {
                let up: PackedUpload = ql.packed_upload()?;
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
                QuantWeight::Packed {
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
                }
            } else {
                QuantWeight::Dense(ql.upload_device(device)?)
            };
            qhat_bytes += qw.device_bytes();
            qhat.insert(name.clone(), qw);
        }
        let mut vecs = HashMap::new();
        for (name, v) in &ex.vectors {
            let t = Tensor::from_slice(v, (v.len(),), device).ce()?;
            vecs.insert(name.clone(), t);
        }
        // RMSNorm always multiplies by (1 + w); bake that once so the hot
        // path does not launch a full-size affine kernel per call.
        let mut norm1 = HashMap::new();
        for (name, t) in &vecs {
            if name.ends_with("norm.weight") {
                norm1.insert(name.clone(), t.affine(1.0, 1.0).ce()?);
            }
        }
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
            prefix: ex.prefix.clone(),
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
            },
            mats,
            qhat,
            vecs,
            norm1,
            rope_cos: rope_cos_t,
            rope_sin: rope_sin_t,
        }))
    }

    fn candidates(&self, name: &str) -> Vec<String> {
        let mut out = vec![
            format!("{}{}", self.prefix, name),
            format!("{}{}.weight", self.prefix, name),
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
        y.to_dtype(DType::F32).ce()?.flatten_all().ce()
    }

    /// `y = x @ W^T` for a *batch* of rows: `x` is `(n_tokens, in_features)`,
    /// `w` is `(out_features, in_features)` F16. Used by the batched prefill
    /// path; the decode path keeps the single-row `matmul_w`.
    fn matmul_b(w: &Tensor, x: &Tensor) -> Result<Tensor, String> {
        let in_dim = x.dim(1).ce()?;
        let k = w.dim(1).ce()?;
        if k != in_dim {
            return Err(format!(
                "matmul: weight input dim {} does not match input length {}",
                k, in_dim
            ));
        }
        let y = matmul_c(&x.to_dtype(DType::F16).ce()?, &w.t().ce()?)?;
        y.to_dtype(DType::F32).ce()
    }

    /// One EXL3 quantized linear, entirely on device. Both Hadamards and both
    /// sign vectors are baked into `w` at load time, so this is a single GEMV
    /// (`y = B @ x`) with no pointwise scaling kernels.
    // Test-only reference path; production uses matmul_w on the folded weight.
    #[cfg(test)]
    fn q_matmul(&self, w: &Tensor, x: &Tensor) -> Result<Tensor, String> {
        Self::matmul_w(w, x)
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
        &self,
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
                    Ok(y) => return Ok(y),
                    Err(e) => eprintln!(
                        "[int8 sq] n={} k={}: {e}; falling back to {}",
                        layout.n,
                        layout.k,
                        if coop_ok { "cooperative" } else { "exact" }
                    ),
                }
            }
            if coop_ok {
                return crate::fused::exllama_gemv_int8(trellis, &xh, suh_f16, svh_f16, layout);
            }
        }
        // Default path for bitrates the vendored GEMV has no instances for
        // (integer 5/6 and half 1.5/2.5/3.5, mul1): upstream's regular GEMM.
        // INT8 (opt-in) takes priority above and covers the same layouts.
        if !Self::exact_packed()
            && !Self::int8_packed()
            && crate::fused::exllama_gemm_supported(layout, cb)
        {
            let xh = x.to_dtype(candle_core::DType::F16).ce()?;
            return crate::fused::exllama_gemm(trellis, &xh, suh_f16, svh_f16, layout);
        }
        if Self::exact_packed() || !crate::fused::exllama_gemv_supported(layout, cb) {
            let xr = crate::fused::input_hadamard(&x, suh)?;
            return crate::fused::packed_linear(trellis, &xr, lut, lut_i8, w_scale, svh, layout);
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

    /// Batched variant of `linear`: `x` is `(n_tokens, in_features)`. Only
    /// the dense (folded f16) linears support batched input — the packed
    /// trellis kernels are M=1 GEMVs, so the batched prefill path bails out of
    /// packed models entirely (see `forward_logits`).
    fn linear_batch(&self, name: &str, x: &Tensor) -> Result<Tensor, String> {
        if let Some(w) = self.mat(name) {
            return Self::matmul_b(w, x);
        }
        if let Some(q) = self.q(name) {
            return match q {
                QuantWeight::Dense(w) => Self::matmul_b(w, x),
                QuantWeight::Packed { .. } => Err(format!(
                    "packed linear `{}` does not support batched prefill",
                    name
                )),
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
    /// The batched prefill path uses only dense tensor ops (2-D matmuls and
    /// fused kernels), so it is only taken when the whole model is dense.
    fn all_dense(&self) -> bool {
        self.qhat
            .values()
            .all(|q| matches!(q, QuantWeight::Dense(_)))
    }

    fn linear(&self, name: &str, x: &Tensor) -> Result<Tensor, String> {
        if let Some(w) = self.mat(name) {
            return Self::matmul_w(w, x);
        }
        if let Some(q) = self.q(name) {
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
                } => self.packed_linear(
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

    fn embedding(&self, token: u32) -> Result<Tensor, String> {
        let table = self
            .embedding_table()
            .ok_or_else(|| "missing embedding tensor `embed_tokens.weight`".to_string())?;
        let row = table.get(token as usize).ce()?;
        row.to_dtype(DType::F32).ce()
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

/// Mutable per-instance device state.
pub(crate) struct GpuState {
    position: usize,
    /// (context, nkv * hd), fp16 bits.
    full: Vec<(Tensor, Tensor)>,
    /// conv (hist, conv_dim) and recurrent state (nvh, kd, vd), fp32.
    linear: Vec<(Tensor, usize, Tensor)>,
    /// Logits from the most recent forward, kept on device for sampling.
    logits: Option<Tensor>,
}

/// Compact post-prefill snapshot (only the used KV prefix).
pub(crate) struct GpuSnapshot {
    position: usize,
    full: Vec<(Tensor, Tensor)>,
    linear: Vec<(Tensor, usize, Tensor)>,
    /// Post-prefill logits, so `n > 1` choices can sample without a host copy.
    logits: Option<Tensor>,
}

impl GpuState {
    fn new(w: &GpuWeights) -> Result<Self, String> {
        let cfg = &w.cfg;
        if cfg.context_size > 8192 {
            // KV caches are allocated for the full context up front; at very
            // large values this is the dominant VRAM cost and a likely OOM.
            let nfull = (0..cfg.num_layers).filter(|&i| w.is_full(i)).count();
            let kv = cfg.num_key_value_heads * cfg.head_dim;
            let mib = (nfull * 2 * cfg.context_size * kv * 2) as f64 / 1048576.0;
            eprintln!(
                "[gpu] warning: context_size={} reserves ~{:.1} MiB of KV cache on device (reduce --context-size if OOM)",
                cfg.context_size, mib
            );
        }
        let mut full = Vec::new();
        let mut linear = Vec::new();
        for i in 0..cfg.num_layers {
            if w.is_full(i) {
                let shape = (cfg.context_size, cfg.num_key_value_heads * cfg.head_dim);
                full.push((
                    Tensor::zeros(shape, DType::F16, &w.device).ce()?,
                    Tensor::zeros(shape, DType::F16, &w.device).ce()?,
                ));
            } else {
                let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
                let val_dim = cfg.linear_value_head_dim * cfg.linear_num_value_heads;
                let conv_dim = key_dim * 2 + val_dim;
                let hist = cfg.linear_conv_kernel_dim - 1;
                linear.push((
                    Tensor::zeros((hist, conv_dim), DType::F32, &w.device).ce()?,
                    0,
                    Tensor::zeros(
                        (
                            cfg.linear_num_value_heads,
                            cfg.linear_key_head_dim,
                            cfg.linear_value_head_dim,
                        ),
                        DType::F32,
                        &w.device,
                    )
                    .ce()?,
                ));
            }
        }
        Ok(Self {
            position: 0,
            full,
            linear,
            logits: None,
        })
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
            linear: self
                .linear
                .iter()
                .map(|(c, p, s)| Ok((c.copy().ce()?, *p, s.copy().ce()?)))
                .collect::<Result<Vec<_>, String>>()?,
            logits: self.logits.as_ref().map(|t| t.copy().expect("copy logits")),
        })
    }

    fn restore(&mut self, w: &GpuWeights, snap: &GpuSnapshot) -> Result<(), String> {
        self.position = snap.position;
        for ((k, v), (sk, sv)) in self.full.iter_mut().zip(&snap.full) {
            let zeros_k = Tensor::zeros(k.shape(), DType::F16, &w.device).ce()?;
            let zeros_v = Tensor::zeros(v.shape(), DType::F16, &w.device).ce()?;
            *k = zeros_k.slice_scatter(sk, 0, 0).ce()?;
            *v = zeros_v.slice_scatter(sv, 0, 0).ce()?;
        }
        for ((c, p, s), (sc, sp, ss)) in self.linear.iter_mut().zip(&snap.linear) {
            *c = Tensor::zeros(c.shape(), DType::F32, &w.device)
                .ce()?
                .slice_scatter(sc, 0, 0)
                .ce()?;
            *p = *sp;
            *s = Tensor::zeros(s.shape(), DType::F32, &w.device)
                .ce()?
                .slice_scatter(ss, 0, 0)
                .ce()?;
        }
        self.logits = snap
            .logits
            .as_ref()
            .map(|t| t.copy().expect("restore logits"));
        Ok(())
    }
}

/// A device-resident runner: shared immutable weights + per-instance state.
pub(crate) struct GpuRunner {
    weights: Arc<GpuWeights>,
    state: GpuState,
    /// Optional CUDA graph capturing the steady-state decode step.
    ///
    /// Captured lazily on the first decode step (see the CUDA-graph section
    /// at the end of this file). Dropped by `reset()` / `restore()` — both
    /// re-size the state, so a captured graph would reference freed or
    /// re-allocated storage.
    #[cfg(feature = "gpu-cuda")]
    graphs: Option<DecodeGraph>,
}

/// Stable softmax over one dimension (candle 0.11 has no `Tensor::softmax`).
fn softmax_last_dim(x: &Tensor, dim: usize) -> Result<Tensor, String> {
    let m = x.max_keepdim(dim).ce()?;
    let e = x.broadcast_sub(&m).ce()?.exp().ce()?;
    e.broadcast_div(&e.sum_keepdim(dim).ce()?).ce()
}

impl GpuRunner {
    pub(crate) fn new(weights: Arc<GpuWeights>) -> Result<Self, String> {
        let state = GpuState::new(&weights)?;
        Ok(Self {
            weights,
            state,
            #[cfg(feature = "gpu-cuda")]
            graphs: None,
        })
    }

    /// Whether the caller opted into CUDA graphs (`EXLLAMA_CUDA_GRAPH=1`) and
    /// the weights live on a CUDA device in a mode whose kernels are safe to
    /// capture. Packed trellis weights are excluded: the vendored GEMV/GEMM
    /// kernels use cooperative `grid.sync()` launches that are not safe to
    /// record in a stream graph, so packed models keep the ungraphed path.
    #[cfg(feature = "gpu-cuda")]
    fn graphs_enabled(&self) -> bool {
        static FLAG: crate::fused::EnvBool = crate::fused::EnvBool::new("EXLLAMA_CUDA_GRAPH");
        FLAG.is_set() && matches!(self.weights.device, Device::Cuda(_)) && self.weights.all_dense()
    }

    pub(crate) fn spawn(&self) -> Result<Self, String> {
        Self::new(Arc::clone(&self.weights))
    }

    pub(crate) fn reset(&mut self) -> Result<(), String> {
        #[cfg(feature = "gpu-cuda")]
        {
            self.graphs = None;
        }
        self.state = GpuState::new(&self.weights)?;
        Ok(())
    }

    pub(crate) fn snapshot(&self) -> Result<GpuSnapshot, String> {
        self.state.snapshot()
    }

    pub(crate) fn restore(&mut self, snap: &GpuSnapshot) -> Result<(), String> {
        #[cfg(feature = "gpu-cuda")]
        {
            self.graphs = None;
        }
        self.state.restore(&self.weights, snap)
    }

    pub(crate) fn position(&self) -> usize {
        self.state.position
    }

    /// Whether the batched prefill path is allowed for this model/host.
    /// Disabled with `EXLLAMA_BATCHED_PREFILL=0` (A/B); it is only used for
    /// dense (folded-f16) models since the packed trellis kernels are all
    /// M=1 GEMVs.
    /// Batched prefill policy. Dynamic (not a `OnceLock`) so tests can toggle
    /// the A/B switch. `EXLLAMA_BATCHED_PREFILL=0` forces the per-token path;
    /// the batched path also requires every quantized weight to be dense
    /// (packed trellis kernels are all M=1 GEMVs — a batched call would error).
    /// Note the `ids.len() >= 2` gate in `forward_logits`: at k=1 (decode) the
    /// per-token fused kernels are dramatically faster.
    fn batched_prefill_enabled(&self) -> bool {
        if std::env::var_os("EXLLAMA_BATCHED_PREFILL").is_some_and(|v| v == "0") {
            return false;
        }
        self.weights.all_dense()
    }

    /// Run the tokens on device, keeping the resulting logits on device.
    /// Callers that sample on device use this so only a token id crosses back.
    ///
    /// `need_logits` is false for prefill chunks whose logits will not be
    /// consumed (only the final prompt token's logits drive the first
    /// sample): the final norm and `lm_head` are skipped entirely for the
    /// chunk, which is the single biggest prefill saving.
    pub(crate) fn forward_logits(&mut self, ids: &[u32], need_logits: bool) -> Result<(), String> {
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
        // CUDA-graph decode: the steady-state single-token step is captured
        // once and replayed per token (see the CUDA-graph section at the
        // bottom of this file). Only the plain single-token decode step is
        // graphed — prefill (k >= 2) stays on the existing paths.
        #[cfg(feature = "gpu-cuda")]
        if ids.len() == 1 && need_logits && self.graphs_enabled() {
            let logits = self.forward_token_graphed(ids[0])?;
            self.state.logits = Some(logits);
            return Ok(());
        }
        // The batched path pays off only for genuine prompt chunks: at k=1
        // (decode) the per-token fused kernels are dramatically faster.
        if ids.len() >= 2 && self.batched_prefill_enabled() {
            self.forward_chunk(ids, need_logits)
        } else {
            self.forward_loop(ids, need_logits)
        }
    }

    /// Legacy per-token path: one full forward per token. Kept as the fallback
    /// (packed models, `EXLLAMA_BATCHED_PREFILL=0`) and as the reference
    /// implementation the batched path is tested against.
    fn forward_loop(&mut self, ids: &[u32], need_logits: bool) -> Result<(), String> {
        let mut logits = None;
        for (i, &t) in ids.iter().enumerate() {
            let is_last = i == ids.len() - 1;
            if let Some(l) = self.forward_token(t, need_logits && is_last)? {
                logits = Some(l);
            }
        }
        self.state.logits = logits;
        Ok(())
    }

    /// Batched prefill: the whole prompt chunk is processed with 2-D tensors
    /// instead of one token per forward call. The linear-attention recurrence
    /// and the depthwise conv are inherently sequential (the conv is vectorized
    /// over the chunk; the recurrence still walks the chunk position by
    /// position), but the embeddings, norms, projections, MLP, attention and
    /// the final norm/lm_head all run as single batched ops.
    fn forward_chunk(&mut self, ids: &[u32], need_logits: bool) -> Result<(), String> {
        let n = ids.len();
        let start_pos = self.state.position;
        let ids_t = Tensor::from_slice(ids, (n,), &self.weights.device).ce()?;
        let table = self
            .weights
            .embedding_table()
            .ok_or_else(|| "missing embedding tensor `embed_tokens.weight`".to_string())?;
        let mut x = table
            .index_select(&ids_t, 0)
            .ce()?
            .to_dtype(DType::F32)
            .ce()?;
        // One u32 position per token; gathers the matching RoPE rows below.
        let positions: Vec<u32> = (start_pos..start_pos + n).map(|p| p as u32).collect();
        let positions_t = Tensor::from_slice(&positions, (n,), &self.weights.device).ce()?;

        let num_layers = self.weights.cfg.num_layers;
        let vocab = self.weights.cfg.vocab_size;
        let mut full_idx = 0usize;
        for i in 0..num_layers {
            let is_full = self.weights.is_full(i);
            let (attn, next_full) = if is_full {
                (
                    self.forward_full_attn_batch(i, &x, full_idx, &positions_t, start_pos)?,
                    full_idx + 1,
                )
            } else {
                (
                    self.forward_linear_attn_batch(i, &x, layer_idx(&self.weights, i, false))?,
                    full_idx,
                )
            };
            full_idx = next_full;
            x = x.add(&attn).ce()?;
            // MLP over the whole chunk in one batched GEMM per projection.
            let w = &self.weights;
            let xn = w.rms_norm_with(
                &x,
                &w.norm1(&format!("layers.{}.post_attention_layernorm.weight", i))?,
            )?;
            let gate = w.linear_batch(&format!("layers.{}.mlp.gate_proj", i), &xn)?;
            let up = w.linear_batch(&format!("layers.{}.mlp.up_proj", i), &xn)?;
            let act = gate.silu().ce()?.mul(&up).ce()?;
            let mlp = w.linear_batch(&format!("layers.{}.mlp.down_proj", i), &act)?;
            x = x.add(&mlp).ce()?;
        }
        self.state.position += n;
        if need_logits {
            let w = &self.weights;
            let last = x.narrow(0, n - 1, 1).ce()?.squeeze(0).ce()?;
            let xf = w.rms_norm_with(&last, &w.norm1("norm.weight")?)?;
            let logits = w.linear("lm_head.weight", &xf)?;
            if logits.dim(0).ce()? != vocab {
                return Err(format!(
                    "lm_head produced {} logits, expected {}",
                    logits.dim(0).ce()?,
                    vocab
                ));
            }
            self.state.logits = Some(logits);
        } else {
            self.state.logits = None;
        }
        Ok(())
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
        self.state
            .logits
            .as_ref()
            .ok_or_else(|| "no logits after forward".to_string())?
            .to_vec1::<f32>()
            .ce()
    }

    fn forward_full_attn(
        &mut self,
        layer: usize,
        x: &Tensor,
        idx: usize,
    ) -> Result<Tensor, String> {
        let w = &self.weights;
        let cfg = &w.cfg;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let xn = w.rms_norm_with(
            x,
            &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
        )?;
        let qp = w.linear(&format!("layers.{}.self_attn.q_proj", layer), &xn)?;
        let kp = w.linear(&format!("layers.{}.self_attn.k_proj", layer), &xn)?;
        let vp = w.linear(&format!("layers.{}.self_attn.v_proj", layer), &xn)?;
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

        let qn_w = w.norm1(&format!("layers.{}.self_attn.q_norm.weight", layer))?;
        let kn_w = w.norm1(&format!("layers.{}.self_attn.k_norm.weight", layer))?;
        let qn = w
            .rms_norm_with(&q.reshape((nh, hd)).ce()?, &qn_w)?
            .flatten_all()
            .ce()?;
        let kn = w
            .rms_norm_with(&kp.reshape((nkv, hd)).ce()?, &kn_w)?
            .flatten_all()
            .ce()?;
        let pos = self.state.position;
        let q = w.rope(&qn, nh, hd, pos)?;
        let k = w.rope(&kn, nkv, hd, pos)?;

        // Write this position's K/V row into the fp16 cache.
        let kv = nkv * hd;
        let (kc, vc) = &mut self.state.full[idx];
        if q.elem_count() != nh * hd || k.elem_count() != kv {
            return Err(format!(
                "layer {}: RoPE output sizes are q={} (want {}) and k={} (want nkv*head_dim={}; nkv={}, head_dim={}, rope_half={})",
                layer,
                q.elem_count(),
                nh * hd,
                k.elem_count(),
                kv,
                nkv,
                hd,
                w.cfg.rope_half
            ));
        }
        let krow = k.reshape((1, kv)).ce()?.to_dtype(DType::F16).ce()?;
        let vrow = vp
            .narrow(0, 0, kv)
            .ce()?
            .reshape((1, kv))
            .ce()?
            .to_dtype(DType::F16)
            .ce()?;
        // One-row in-place writes instead of copying the whole KV cache each
        // token (the cache is allocated for the full context).
        crate::fused::write_kv_row(kc, &krow, pos)?;
        crate::fused::write_kv_row(vc, &vrow, pos)?;

        let attn = gqa_attention(kc, vc, &q, &gate, pos + 1, nh, nkv, hd)?;
        let y = w.linear(&format!("layers.{}.self_attn.o_proj", layer), &attn)?;
        if y.dim(0).ce()? != cfg.hidden_size {
            return Err(format!("layer {}: unexpected o_proj shape", layer));
        }
        Ok(y)
    }

    fn forward_linear_attn(&mut self, layer: usize, x: &Tensor) -> Result<Tensor, String> {
        let w = &self.weights;
        let cfg = &w.cfg;
        let eps = cfg.rms_norm_eps;
        let xn = w.rms_norm_with(
            x,
            &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
        )?;
        let qkv = w.linear(&format!("layers.{}.linear_attn.in_proj_qkv", layer), &xn)?;
        let z = w.linear(&format!("layers.{}.linear_attn.in_proj_z", layer), &xn)?;
        let b = w.linear(&format!("layers.{}.linear_attn.in_proj_b", layer), &xn)?;
        let a = w.linear(&format!("layers.{}.linear_attn.in_proj_a", layer), &xn)?;

        let kd = cfg.linear_key_head_dim;
        let vd = cfg.linear_value_head_dim;
        let nkh = cfg.linear_num_key_heads;
        let nvh = cfg.linear_num_value_heads;
        let key_dim = kd * nkh;
        let val_dim = vd * nvh;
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

        let (conv, conv_pos, sstate) = &mut self.state.linear[layer_idx(w, layer, false)];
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
        let conv_out = crate::fused::conv_step(conv, &cur, &cw, *conv_pos, kernel)?;
        crate::fused::write_conv_row(conv, &cur, *conv_pos)?;
        *conv_pos = (*conv_pos + 1) % hist;

        let q = conv_out.narrow(0, 0, key_dim).ce()?;
        let k = conv_out.narrow(0, key_dim, key_dim).ce()?;
        let v = conv_out.narrow(0, 2 * key_dim, val_dim).ce()?;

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
        let ab = a.add(dtbias).ce()?;
        // Stable softplus, `-exp(A_log)`, and the write-gate sigmoid are
        // fused into one kernel that returns (g, beta) as rows of a 2 x nvh
        // tensor; the narrows below are metadata-only.
        let gates = crate::fused::deltanet_gates(&ab, &b, alog)?;
        let g = gates.narrow(0, 0, 1).ce()?.reshape((nvh,)).ce()?;
        let beta = gates.narrow(0, 1, 1).ce()?.reshape((nvh,)).ce()?;

        // Recurrent update for *all* value heads in one batched device op.
        // The old loop pulled `g[vh]`/`beta[vh]` to the host with `to_vec0()`
        // for every head — nvh (32) * layers (18) full device synchronizations
        // per token — and launched ~15 kernels per head. Keeping the decay and
        // gating factors on device removes both the syncs and most launches.
        let (new_state, o_all) =
            deltanet_step_all(sstate, &q, &k, &v, &g, &beta, nkh, nvh, kd, vd)?;
        *sstate = new_state;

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
        let o_norm = crate::fused::gated_norm(&o2, &nw, &z2, eps)?
            .flatten_all()
            .ce()?;
        let y = w.linear(&format!("layers.{}.linear_attn.out_proj", layer), &o_norm)?;
        if y.dim(0).ce()? != cfg.hidden_size {
            return Err(format!("layer {}: unexpected out_proj shape", layer));
        }
        Ok(y)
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
        positions: &Tensor,
        start_pos: usize,
    ) -> Result<Tensor, String> {
        let w = &self.weights;
        let cfg = &w.cfg;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let groups = nh / nkv;
        let kv = nkv * hd;
        let k = x.dim(0).ce()?;
        let half = cfg.rope_half;
        let xn = w.rms_norm_with(
            x,
            &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
        )?;
        let qp = w.linear_batch(&format!("layers.{}.self_attn.q_proj", layer), &xn)?;
        let kp = w.linear_batch(&format!("layers.{}.self_attn.k_proj", layer), &xn)?;
        let vp = w.linear_batch(&format!("layers.{}.self_attn.v_proj", layer), &xn)?;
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
            let cos = w.rope_cos.index_select(positions, 0).ce()?;
            let sin = w.rope_sin.index_select(positions, 0).ce()?;
            q_rot = self.rope_batched(&qn, &cos, &sin, hd, half)?;
            k_rot = self.rope_batched(&kn, &cos, &sin, hd, half)?;
        }

        // Write this chunk's K/V rows into the fp16 cache (same in-place
        // kernel the decode path uses).
        let k_fp16 = k_rot.to_dtype(DType::F16).ce()?;
        let v_fp16 = vp.to_dtype(DType::F16).ce()?;
        {
            let (kc, vc) = &mut self.state.full[state_idx];
            for i in 0..k {
                let krow = k_fp16.narrow(0, i, 1).ce()?;
                let vrow = v_fp16.narrow(0, i, 1).ce()?;
                crate::fused::write_kv_row(kc, &krow, start_pos + i)?;
                crate::fused::write_kv_row(vc, &vrow, start_pos + i)?;
            }
        }

        // Attention over the whole prefix [0, start_pos + k).
        let tlen = start_pos + k;
        let device = &self.weights.device;
        let (kc, vc) = &self.state.full[state_idx];
        let kmat = kc
            .narrow(0, 0, tlen)
            .ce()?
            .reshape((tlen, nkv, hd))
            .ce()?
            .to_dtype(DType::F32)
            .ce()?;
        let vmat = vc
            .narrow(0, 0, tlen)
            .ce()?
            .reshape((tlen, nkv, hd))
            .ce()?
            .to_dtype(DType::F32)
            .ce()?;
        // Causal mask for the chunk: chunk position n attends to t <= start_pos + n.
        let mut mask_rows = vec![f32::NEG_INFINITY; k * tlen];
        for n in 0..k {
            let max_t = start_pos + n + 1;
            for t in 0..max_t {
                mask_rows[n * tlen + t] = 0.0;
            }
        }
        let mask = Tensor::from_slice(&mask_rows, (k, tlen), device).ce()?;
        let mask = mask.reshape((k, 1, tlen)).ce()?;
        let q3 = q_rot.reshape((k, nh, hd)).ce()?;
        let gate3 = gate.reshape((k, nh, hd)).ce()?;
        let mut out_parts: Vec<Tensor> = Vec::with_capacity(nkv);
        for kh in 0..nkv {
            let q_kh = q3.narrow(1, kh * groups, groups).ce()?;
            let q_kh = q_kh.reshape((k * groups, hd)).ce()?;
            let kmat_kh = kmat.narrow(1, kh, 1).ce()?.squeeze(1).ce()?;
            let scores = matmul_c(&q_kh, &kmat_kh.t().ce()?)?
                .affine(1.0 / (hd as f64).sqrt(), 0.0)
                .ce()?;
            let scores = scores
                .reshape((k, groups, tlen))
                .ce()?
                .broadcast_add(&mask)
                .ce()?;
            let probs = softmax_last_dim(&scores, 2)?;
            let vmat_kh = vmat.narrow(1, kh, 1).ce()?.squeeze(1).ce()?;
            let out = matmul_c(&probs.reshape((k * groups, tlen)).ce()?, &vmat_kh)?
                .reshape((k, groups, hd))
                .ce()?;
            out_parts.push(out);
        }
        let out = Tensor::cat(&out_parts, 1).ce()?;
        let out = out.reshape((k, nh * hd)).ce()?;
        let gate_f = gate3.reshape((k, nh * hd)).ce()?;
        let out = crate::fused::sigmoid_gate(&out, &gate_f)?;
        let y = w.linear_batch(&format!("layers.{}.self_attn.o_proj", layer), &out)?;
        if y.dim(0).ce()? != k || y.dim(1).ce()? != cfg.hidden_size {
            return Err(format!("layer {}: unexpected o_proj shape", layer));
        }
        Ok(y)
    }

    /// Batched Gated DeltaNet linear-attention layer for a chunk. The conv is
    /// vectorized over the chunk; the recurrence itself is sequential (one
    /// `deltanet_step_all` per position, as in the decode path).
    fn forward_linear_attn_batch(
        &mut self,
        layer: usize,
        x: &Tensor,
        state_idx: usize,
    ) -> Result<Tensor, String> {
        let w = &self.weights;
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
        let qkv = w.linear_batch(&format!("layers.{}.linear_attn.in_proj_qkv", layer), &xn)?;
        let z = w.linear_batch(&format!("layers.{}.linear_attn.in_proj_z", layer), &xn)?;
        let b = w.linear_batch(&format!("layers.{}.linear_attn.in_proj_b", layer), &xn)?;
        let a = w.linear_batch(&format!("layers.{}.linear_attn.in_proj_a", layer), &xn)?;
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
        // Build the sequence [hist rows (oldest -> newest) | qkv rows].
        let mut parts: Vec<Tensor> = Vec::with_capacity(hist + 1);
        for j in 0..hist {
            let row = conv
                .narrow(0, (pos_snapshot + j) % hist, 1)
                .ce()?
                .contiguous()
                .ce()?;
            parts.push(row);
        }
        parts.push(qkv);
        let seq = Tensor::cat(&parts, 0).ce()?;
        // Window for chunk position t: seq[t .. t + kernel].
        let mut conv_out = seq
            .narrow(0, 0, k)
            .ce()?
            .broadcast_mul(&cw.narrow(1, 0, 1).ce()?.reshape((1, conv_dim)).ce()?)
            .ce()?;
        for j in 1..kernel {
            conv_out = conv_out
                .add(
                    &seq.narrow(0, j, k)
                        .ce()?
                        .broadcast_mul(&cw.narrow(1, j, 1).ce()?.reshape((1, conv_dim)).ce()?)
                        .ce()?,
                )
                .ce()?;
        }
        let conv_out = conv_out.silu().ce()?;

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

        // The conv state: the trailing `hist` rows of seq are the new window.
        let new_pos = (pos_snapshot + k) % hist;
        let window = seq.narrow(0, k, hist).ce()?.contiguous().ce()?;
        for j in 0..hist {
            let slot = (new_pos + j) % hist;
            let row = window.narrow(0, j, 1).ce()?.contiguous().ce()?;
            crate::fused::write_conv_row(conv, &row, slot)?;
        }
        *conv_pos = new_pos;

        // Split the conv output and run the recurrence position by position.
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
        let mut o_parts: Vec<Tensor> = Vec::with_capacity(k);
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
            let (new_state, o_i) =
                deltanet_step_all(sstate, &q_i, &k_i, &v_i, &g_i, &beta_i, nkh, nvh, kd, vd)?;
            *sstate = new_state;
            o_parts.push(o_i);
        }
        let o_all = Tensor::cat(&o_parts, 0).ce()?.reshape((k, nvh, vd)).ce()?;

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
        let y = w.linear_batch(&format!("layers.{}.linear_attn.out_proj", layer), &o_norm)?;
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
        let mut x = w.embedding(token)?;
        let mut full_idx = 0usize;
        for i in 0..cfg.num_layers {
            let (attn, next_full) = if w.is_full(i) {
                (self.forward_full_attn(i, &x, full_idx)?, full_idx + 1)
            } else {
                (self.forward_linear_attn(i, &x)?, full_idx)
            };
            full_idx = next_full;
            x = x.add(&attn).ce()?;
            let xn = w.rms_norm_with(
                &x,
                &w.norm1(&format!("layers.{}.post_attention_layernorm.weight", i))?,
            )?;
            let gate = w.linear(&format!("layers.{}.mlp.gate_proj", i), &xn)?;
            let up = w.linear(&format!("layers.{}.mlp.up_proj", i), &xn)?;
            let act = gate.silu().ce()?.mul(&up).ce()?;
            let mlp = w.linear(&format!("layers.{}.mlp.down_proj", i), &act)?;
            x = x.add(&mlp).ce()?;
        }
        self.state.position += 1;
        if !need_logits {
            return Ok(None);
        }
        graph_dbg("final norm");
        let xf = w.rms_norm_with(&x, &w.norm1("norm.weight")?)?;
        graph_dbg("lm_head");
        let logits = w.linear("lm_head.weight", &xf)?;
        graph_dbg("lm_head done");
        if logits.dim(0).ce()? != cfg.vocab_size {
            return Err(format!(
                "lm_head produced {} logits, expected {}",
                logits.dim(0).ce()?,
                cfg.vocab_size
            ));
        }
        Ok(Some(logits))
    }
}

/// Sampling parameters mirrored from `params::Params` for the device path.
#[derive(Clone, Debug)]
pub(crate) struct SampleSpec {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub logit_bias: Vec<(u32, f32)>,
    /// How many top logprobs to return (0 = none).
    pub top_n: usize,
}

/// Compact result of one device sampling step. Only a token id, its logprob
/// and a handful of top alternatives cross back to the host — never the full
/// vocabulary of logits.
#[derive(Clone, Debug)]
pub(crate) struct DeviceSample {
    pub token: u32,
    pub logprob: f32,
    /// Descending (token id, logprob) pairs, empty unless `top_n > 0`.
    pub top: Vec<(u32, f32)>,
}

/// Host-side inverse-CDF draw over an already top-k/top-p-filtered weight
/// vector. Kept off device because candle 0.11's `Tensor::cumsum` materializes
/// an `(n, n)` upper-triangular matrix — ~246 GB at `vocab = 248320`.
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
    /// Sample from the logits produced by the last `forward_logits` call,
    /// entirely on device. `u` is a host-provided uniform in `[0, 1)` from the
    /// request RNG (one f32, instead of a vocabulary-sized logits copy).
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
        // Small device scalars reused by the top-n/top-k/top-p loops. Building
        // them once saves one H2D copy per candidate/iteration.
        let neg_inf = Tensor::from_slice(&[f32::NEG_INFINITY], (1,), dev).ce()?;
        let neg_forty = Tensor::from_slice(&[-40.0f32], (1,), dev).ce()?;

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
        } else {
            let scores = p.affine((1.0 / temp) as f64, 0.0).ce()?;
            let smax = scores.max(0).ce()?;
            let w = scores.broadcast_sub(&smax).ce()?.exp().ce()?;
            // Defense in depth: `params::parse_params` caps top_k, but Params
            // can be constructed programmatically in tests/embeddings. Each
            // retained candidate costs a full vocab-sized device tensor here.
            let top_k = spec.top_k.min(vocab).min(1024);
            let top_k_on = top_k >= 1;
            // `None` means "every token is a candidate" — the default path
            // (top_k=0, top_p=1) skips both the `ones` allocation and the
            // `w * sel` kernel entirely.
            let mut sel: Option<Tensor> = None;
            if top_k_on {
                let mut s = Tensor::zeros((vocab,), DType::F32, dev).ce()?;
                let mut masked = scores.clone();
                let mut ids = Vec::with_capacity(top_k);
                for _ in 0..top_k {
                    let id = masked
                        .argmax(0)
                        .ce()?
                        .to_dtype(DType::I64)
                        .ce()?
                        .reshape((1,))
                        .ce()?;
                    ids.push(id.clone());
                    masked = masked.scatter(&id, &neg_inf, 0).ce()?;
                }
                let idx = Tensor::cat(&ids, 0).ce()?;
                s = s
                    .scatter(&idx, &Tensor::ones((top_k,), DType::F32, dev).ce()?, 0)
                    .ce()?;
                sel = Some(s);
            }
            if spec.top_p > 0.0 && spec.top_p < 1.0 {
                // Nucleus = smallest set of highest-logit tokens whose mass is
                // >= top_p. exp is monotonic, so a threshold search on the
                // logit value finds exactly the sorted-prefix the host sampler
                // uses, without needing a sort (candle 0.11 has no topk/sort).
                // Mass is measured over the candidates already kept by top-k,
                // matching the host sampler's top-k then top-p order.
                if sel.is_none() {
                    sel = Some(Tensor::ones((vocab,), DType::F32, dev).ce()?);
                }
                let sel = sel.as_mut().unwrap();
                let target = w
                    .broadcast_mul(sel)
                    .ce()?
                    .sum(0)
                    .ce()?
                    .affine(spec.top_p as f64, 0.0)
                    .ce()?;
                let mut lo = smax.broadcast_add(&neg_forty).ce()?;
                let mut hi = smax.clone();
                for _ in 0..32 {
                    let mid = lo.broadcast_add(&hi).ce()?.affine(0.5, 0.0).ce()?;
                    let sel_mid = scores
                        .ge(&mid.broadcast_as((vocab,)).ce()?)
                        .ce()?
                        .to_dtype(DType::F32)
                        .ce()?;
                    let mass = w
                        .broadcast_mul(&sel_mid)
                        .ce()?
                        .broadcast_mul(sel)
                        .ce()?
                        .sum(0)
                        .ce()?;
                    let take = mass.ge(&target).ce()?.to_dtype(DType::F32).ce()?;
                    let keep = take.affine(-1.0, 1.0).ce()?;
                    lo = mid
                        .broadcast_mul(&take)
                        .ce()?
                        .broadcast_add(&lo.broadcast_mul(&keep).ce()?)
                        .ce()?;
                    hi = mid
                        .broadcast_mul(&keep)
                        .ce()?
                        .broadcast_add(&hi.broadcast_mul(&take).ce()?)
                        .ce()?;
                }
                let nucleus = scores
                    .ge(&lo.broadcast_as((vocab,)).ce()?)
                    .ce()?
                    .to_dtype(DType::F32)
                    .ce()?;
                *sel = sel.broadcast_mul(&nucleus).ce()?;
            }
            let ws = match sel {
                Some(s) => w.broadcast_mul(&s).ce()?,
                None => w,
            };
            // Candle 0.11 implements `cumsum` as a matmul against an
            // upper-triangular (n, n) matrix. With vocab=248320 that single
            // temporary is ~246 GB — an instant CUDA OOM on the first sample.
            // The inverse-CDF walk is done on the host instead: one ~1 MB D2H
            // copy of the already-filtered weights per token, no giant device
            // allocation, and the same distribution.
            let weights = ws.to_vec1::<f32>().ce()?;
            let token = inverse_cdf(&weights, u);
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
fn layer_idx(w: &GpuWeights, layer: usize, _is_full: bool) -> usize {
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
#[allow(clippy::too_many_arguments)]
fn gqa_attention(
    kc: &Tensor,
    vc: &Tensor,
    q: &Tensor,
    gate: &Tensor,
    tlen: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
) -> Result<Tensor, String> {
    let scale = 1.0 / (hd as f32).sqrt();
    let groups = nh / nkv;
    // Cache row layout is (nkv, hd); select the used prefix only.
    let kmat = kc
        .narrow(0, 0, tlen)
        .ce()?
        .reshape((tlen, nkv, hd))
        .ce()?
        .to_dtype(DType::F32)
        .ce()?;
    let vmat = vc
        .narrow(0, 0, tlen)
        .ce()?
        .reshape((tlen, nkv, hd))
        .ce()?
        .to_dtype(DType::F32)
        .ce()?;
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
fn deltanet_step_all(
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
    // Per-head L2 norm + key-head repetition in one kernel. The result is
    // (2, nvh, kd): row 0 = q_hat, row 1 = k_hat.
    let qk = crate::fused::deltanet_qk_norm(q, k, nkh, nvh, kd)?;
    let qh = qk.narrow(0, 0, 1).ce()?.reshape((nvh, kd)).ce()?;
    let kh = qk.narrow(0, 1, 1).ce()?.reshape((nvh, kd)).ce()?;

    // exp(g) < 1 decays each head's recurrent state; broadcast over (kd, vd).
    let s = state
        .broadcast_mul(&g.exp().ce()?.reshape((nvh, 1, 1)).ce()?)
        .ce()?;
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
    let s2 = s.add(&matmul_c(&kh_col, &delta.unsqueeze(1).ce()?)?).ce()?;
    let o = matmul_c(&s2.transpose(1, 2).ce()?, &qh.unsqueeze(2).ce()?)?
        .squeeze(2)
        .ce()?;
    Ok((s2, o.flatten_all().ce()?))
}

// ---------------------------------------------------------------------------
// CUDA-graph decode step (opt-in, CUDA-only)
// ---------------------------------------------------------------------------
//
// `EXLLAMA_CUDA_GRAPH=1` captures the steady-state per-token forward pass into
// a CUDA graph on the first decode step and replays it for every subsequent
// token — one `graph.launch()` replaces ~500 kernel launches. The graph
// captures the *entire* decode step (embedding, layers, final norm, lm_head);
// sampling stays host-side (it needs D2H) and `need_logits=false` (partial
// prefill) never enters the graph.
//
// Position- and token-dependence is handled device-side:
// - the token and the absolute position ride two persistent device tensors,
//   patched with `const_set` before every replay;
// - RoPE rows are gathered with an `index_select` on the position tensor;
// - the attention reads the full KV cache through a fixed-shape mask (stale
//   rows get a large negative bias) — the fused softmax/sigmoid-gate kernels
//   are fixed-shape;
// - the KV/conv row writes use `Tensor::scatter_set` with the position tensor
//   (the KV/conv fused kernels bake the position into the launch, so they are
//   not graph-safe);
// - the conv window is gathered with an `index_select` on a position-derived
//   index (the fused conv kernel takes a host-side window index).
//
// Capture failures are best-effort: the caller logs the error and falls back
// to the ungraphed path (`forward_loop`). The graph is dropped by `reset()`
// and `restore()` — both re-size the state, so a captured graph would
// reference freed or re-allocated storage.

#[cfg(feature = "gpu-cuda")]
use candle_core::cuda_backend::cudarc::driver;

/// Temporary stage marker for diagnosing device-side assert failures
/// inside the graphed decode path (identifies which op is running when the
/// assert fires). Enabled with EXLLAMA_GRAPH_DEBUG=1.
#[cfg(feature = "gpu")]
fn graph_dbg(msg: &str) {
    if std::env::var_os("EXLLAMA_GRAPH_DEBUG").is_some() {
        eprintln!("[graph-debug] {msg}");
    }
}

/// Persistent device tensors the captured graph reads, plus the values it
/// writes. Created once before capture; their addresses never change.
#[cfg(any(feature = "gpu-cuda", test))]
struct GraphCtx {
    /// (1,) U32 — the current token id (patched per replay).
    token: Tensor,
    /// (1,) U32 — the current absolute position (patched per replay).
    pos: Tensor,
    /// (context_size,) U32 — slot indices for the attention mask compare.
    t_range: Tensor,
    /// (hist,) F32 — circular-conv window offsets.
    j_offsets: Tensor,
    /// (1,) F32 — the circular window length (kernel - 1).
    hist_len: Tensor,
    /// (numel,) U32 — identity ids for the in-place GDN-state write-back.
    /// Built once before capture and never changes; reused by every replay.
    gdn_ids: Tensor,
}

/// A `CUDA graph` is not `Send` by cudarc's type system (it wraps a raw
/// handle), but is safe to hold across the `Mutex<Model>`: the owning
/// `GpuRunner` is only ever accessed on one request thread at a time, and
/// the graph is used from that thread's single serialized access. Mark the
/// newtype `Send` in one place, mirroring the `SharedPtr` pattern.
#[cfg(feature = "gpu-cuda")]
struct SendGraph(driver::CudaGraph);
#[cfg(feature = "gpu-cuda")]
unsafe impl Send for SendGraph {}

/// The captured graph plus the IO tensors it reads/writes.
#[cfg(feature = "gpu-cuda")]
struct DecodeGraph {
    /// The executable graph.
    graph: SendGraph,
    /// (1,) U32 — the current token id (patched per replay).
    token: Tensor,
    /// (1,) U32 — the current absolute position (patched per replay).
    pos: Tensor,
    /// (context_size,) U32 — slot indices for the attention mask compare.
    /// Kept for storage lifetime — the recorded graph reads this memory.
    #[allow(dead_code)]
    t_range: Tensor,
    /// (hist,) F32 — circular-conv window offsets.
    /// Kept for storage lifetime — the recorded graph reads this memory.
    #[allow(dead_code)]
    j_offsets: Tensor,
    /// (1,) F32 — the circular window length (kernel - 1).
    /// Kept for storage lifetime — the recorded graph reads this memory.
    #[allow(dead_code)]
    hist_len: Tensor,
    /// The logits the captured forward writes on every replay.
    logits: Tensor,
}

/// The return value of the recorded decode step.
#[cfg(any(feature = "gpu-cuda", test))]
struct GraphOut {
    logits: Tensor,
}

#[cfg(any(feature = "gpu-cuda", test))]
impl GpuRunner {
    /// Record the decode step. Called only during capture. The persistent
    /// state (KV caches, conv histories) is written by recorded kernels; the
    /// host-side state is NOT advanced here — the caller handles bookkeeping.
    /// Returns the logits (kept on device) and the captured GDN states.
    fn graph_forward(&mut self, ctx: &GraphCtx) -> Result<GraphOut, String> {
        let weights = Arc::clone(&self.weights);
        let w = weights.as_ref();
        let cfg = &w.cfg;
        let context_size = cfg.context_size;

        // --- embedding (one gather) ---
        graph_dbg("embedding");
        let table = w
            .embedding_table()
            .ok_or_else(|| "missing embedding tensor `embed_tokens.weight`".to_string())?;
        let mut x = table
            .index_select(&ctx.token, 0)
            .ce()?
            .to_dtype(DType::F32)
            .ce()?
            .reshape((cfg.hidden_size,))
            .ce()?;
        graph_dbg("embedding done");

        // --- position-dependent device tensors ---
        let pos_f32 = ctx.pos.to_dtype(DType::F32).ce()?;
        // attention mask: 0 for valid positions, -1e30 for stale positions.
        let cond = ctx.t_range.broadcast_le(&ctx.pos).ce()?;
        let mask = cond
            .where_cond(
                &Tensor::zeros((context_size,), DType::F32, &w.device).ce()?,
                &Tensor::full(-1e30f32, (context_size,), &w.device).ce()?,
            )
            .ce()?
            .reshape((1, context_size, 1))
            .ce()?;
        // circular conv window: slot = pos % hist; indices = (slot + j) % hist.
        let window_idx = {
            let slot_f32 = pos_f32
                .sub(
                    &(pos_f32
                        .div(&ctx.hist_len)
                        .ce()?
                        .floor()
                        .ce()?
                        .broadcast_mul(&ctx.hist_len)
                        .ce()?),
                )
                .ce()?;
            let window = slot_f32.broadcast_add(&ctx.j_offsets).ce()?;
            window
                .sub(
                    &(window
                        .broadcast_div(&ctx.hist_len)
                        .ce()?
                        .floor()
                        .ce()?
                        .broadcast_mul(&ctx.hist_len)
                        .ce()?),
                )
                .ce()?
                .to_dtype(DType::U32)
                .ce()?
                .reshape((ctx.j_offsets.dim(0).ce()?,))
                .ce()?
        };

        let mut full_idx = 0usize;
        let mut linear_idx = 0usize;
        for i in 0..cfg.num_layers {
            graph_dbg(if w.is_full(i) {
                "layer full"
            } else {
                "layer linear"
            });
            if w.is_full(i) {
                let (attn, next_full) =
                    self.forward_full_attn_graphed(i, &x, full_idx, &mask, &ctx.pos)?;
                full_idx = next_full;
                x = x.add(&attn).ce()?;
            } else {
                let attn = self.forward_linear_attn_graphed(i, &x, linear_idx, &window_idx, ctx)?;
                linear_idx += 1;
                x = x.add(&attn).ce()?;
            }
            graph_dbg("layer done");
            let xn = w.rms_norm_with(
                &x,
                &w.norm1(&format!("layers.{}.post_attention_layernorm.weight", i))?,
            )?;
            let gate = w.linear(&format!("layers.{}.mlp.gate_proj", i), &xn)?;
            let up = w.linear(&format!("layers.{}.mlp.up_proj", i), &xn)?;
            let act = gate.silu().ce()?.mul(&up).ce()?;
            let mlp = w.linear(&format!("layers.{}.mlp.down_proj", i), &act)?;
            x = x.add(&mlp).ce()?;
        }
        let xf = w.rms_norm_with(&x, &w.norm1("norm.weight")?)?;
        let logits = w.linear("lm_head.weight", &xf)?;
        if logits.dim(0).ce()? != cfg.vocab_size {
            return Err(format!(
                "lm_head produced {} logits, expected {}",
                logits.dim(0).ce()?,
                cfg.vocab_size
            ));
        }
        Ok(GraphOut { logits })
    }

    /// Graph-safe full-attention layer. Same math as `forward_full_attn`;
    /// position-dependence is read from the persistent position tensor and the
    /// attention is masked over the full context.
    fn forward_full_attn_graphed(
        &mut self,
        layer: usize,
        x: &Tensor,
        idx: usize,
        mask: &Tensor,
        pos: &Tensor,
    ) -> Result<(Tensor, usize), String> {
        let w = &self.weights;
        let cfg = &w.cfg;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let xn = w.rms_norm_with(
            x,
            &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
        )?;
        let qp = w.linear(&format!("layers.{}.self_attn.q_proj", layer), &xn)?;
        let kp = w.linear(&format!("layers.{}.self_attn.k_proj", layer), &xn)?;
        let vp = w.linear(&format!("layers.{}.self_attn.v_proj", layer), &xn)?;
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
        // Per head the projection is [query(hd) | gate(hd)], (nh, hd*2).
        let qp2 = qp.reshape((nh, hd * 2)).ce()?;
        let q = qp2.narrow(1, 0, hd).ce()?.flatten_all().ce()?;
        let gate = qp2.narrow(1, hd, hd).ce()?.flatten_all().ce()?;

        let qn_w = w.norm1(&format!("layers.{}.self_attn.q_norm.weight", layer))?;
        let kn_w = w.norm1(&format!("layers.{}.self_attn.k_norm.weight", layer))?;
        let qn = w
            .rms_norm_with(&q.reshape((nh, hd)).ce()?, &qn_w)?
            .flatten_all()
            .ce()?;
        let kn = w
            .rms_norm_with(&kp.reshape((nkv, hd)).ce()?, &kn_w)?
            .flatten_all()
            .ce()?;

        // Graph-safe RoPE: gather one (1, half) cos/sin row with the position.
        let half = cfg.rope_half;
        let q = if half == 0 {
            qn.clone()
        } else {
            let c = w
                .rope_cos
                .index_select(pos, 0)
                .ce()?
                .reshape((1, half))
                .ce()?;
            let s = w
                .rope_sin
                .index_select(pos, 0)
                .ce()?
                .reshape((1, half))
                .ce()?;
            crate::fused::rope(&qn, &c, &s, nh, hd, half)?
        };
        let k = if half == 0 {
            kn.clone()
        } else {
            let c = w
                .rope_cos
                .index_select(pos, 0)
                .ce()?
                .reshape((1, half))
                .ce()?;
            let s = w
                .rope_sin
                .index_select(pos, 0)
                .ce()?
                .reshape((1, half))
                .ce()?;
            crate::fused::rope(&kn, &c, &s, nkv, hd, half)?
        };

        let kv = nkv * hd;
        let (kc, vc) = &mut self.state.full[idx];
        let krow = k.reshape((1, kv)).ce()?.to_dtype(DType::F16).ce()?;
        let vrow = vp
            .narrow(0, 0, kv)
            .ce()?
            .reshape((1, kv))
            .ce()?
            .to_dtype(DType::F16)
            .ce()?;
        // In-place row writes keyed by the position tensor — the fused KV
        // kernel bakes the position into the launch, so it cannot be captured.
        // The indexes must match the source shape (1, kv): broadcast the
        // position across the row.
        let kv_idx = pos.reshape((1, 1)).ce()?.repeat((1, kv)).ce()?;
        kc.scatter_set(&kv_idx, &krow.contiguous().ce()?, 0).ce()?;
        vc.scatter_set(&kv_idx, &vrow.contiguous().ce()?, 0).ce()?;

        let attn = graphed_gqa_attention(kc, vc, &q, &gate, mask, nh, nkv, hd)?;
        let y = w.linear(&format!("layers.{}.self_attn.o_proj", layer), &attn)?;
        if y.dim(0).ce()? != cfg.hidden_size {
            return Err(format!("layer {}: unexpected o_proj shape", layer));
        }
        Ok((y, idx + 1))
    }

    /// Graph-safe linear-attention layer. Returns the attention output and the
    /// NEW GDN state (kept for the host sync + the graph's replay target).
    fn forward_linear_attn_graphed(
        &mut self,
        layer: usize,
        x: &Tensor,
        idx: usize,
        window_idx: &Tensor,
        ctx: &GraphCtx,
    ) -> Result<Tensor, String> {
        let w = &self.weights;
        let cfg = &w.cfg;
        let eps = cfg.rms_norm_eps;
        let xn = w.rms_norm_with(
            x,
            &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
        )?;
        let qkv = w.linear(&format!("layers.{}.linear_attn.in_proj_qkv", layer), &xn)?;
        let z = w.linear(&format!("layers.{}.linear_attn.in_proj_z", layer), &xn)?;
        let b = w.linear(&format!("layers.{}.linear_attn.in_proj_b", layer), &xn)?;
        let a = w.linear(&format!("layers.{}.linear_attn.in_proj_a", layer), &xn)?;

        let kd = cfg.linear_key_head_dim;
        let vd = cfg.linear_value_head_dim;
        let nkh = cfg.linear_num_key_heads;
        let nvh = cfg.linear_num_value_heads;
        let key_dim = kd * nkh;
        let val_dim = vd * nvh;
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

        let (conv, _conv_pos, _sstate) = &self.state.linear[idx];
        let cur = qkv
            .narrow(0, 0, conv_dim)
            .ce()?
            .contiguous()
            .ce()?
            .reshape((conv_dim,))
            .ce()?;
        // Circular window gather + depthwise conv + SiLU, fully device-side
        // (the fused conv kernel takes a host-side window index).
        let window = conv.index_select(window_idx, 0).ce()?;
        let cur_row = cur.reshape((1, conv_dim)).ce()?;
        let window = Tensor::cat(&[window, cur_row], 0).ce()?;
        let conv_out = window.t().ce()?.mul(&cw).ce()?.sum(1).ce()?.silu().ce()?;
        // In-place row write keyed by the position-derived window slot.
        let slot_u32 = window_idx
            .narrow(0, 0, 1)
            .ce()?
            .to_dtype(DType::U32)
            .ce()?
            .reshape((1, 1))
            .ce()?
            .repeat((1, conv_dim))
            .ce()?;
        let cur_row = cur.reshape((1, conv_dim)).ce()?.contiguous().ce()?;
        conv.scatter_set(&slot_u32, &cur_row, 0).ce()?;

        let q = conv_out.narrow(0, 0, key_dim).ce()?;
        let k = conv_out.narrow(0, key_dim, key_dim).ce()?;
        let v = conv_out.narrow(0, 2 * key_dim, val_dim).ce()?;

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
        let ab = a.add(dtbias).ce()?;
        let gates = crate::fused::deltanet_gates(&ab, &b, alog)?;
        let g = gates.narrow(0, 0, 1).ce()?.reshape((nvh,)).ce()?;
        let beta = gates.narrow(0, 1, 1).ce()?.reshape((nvh,)).ce()?;

        let (new_state, o_all) = deltanet_step_all(
            &self.state.linear[idx].2,
            &q,
            &k,
            &v,
            &g,
            &beta,
            nkh,
            nvh,
            kd,
            vd,
        )?;
        // In-place write-back of the updated GDN state. The graph records
        // reads and writes of the host-owned state tensor (stable identity
        // and storage across warmup, capture and replays) instead of
        // recording writes to a freshly-allocated tensor that the host would
        // later drop. The host state never swaps tensors, so a captured
        // graph always points at live storage.
        let state = &self.state.linear[idx].2;
        let flat_state = state.flatten_all().ce()?;
        let flat_new = new_state.flatten_all().ce()?;
        flat_state.scatter_set(&ctx.gdn_ids, &flat_new, 0).ce()?;
        let norm_w2 = w.vec(&format!("layers.{}.linear_attn.norm.weight", layer))?;
        let o_all = o_all.reshape((nvh, vd)).ce()?;
        let z2 = z.reshape((nvh, vd)).ce()?;
        let norm_w2 = norm_w2.reshape((1, vd)).ce()?;
        // One fused kernel: per-head RMS scale * w * silu(z) — the raw weight
        // (w init ones), NOT (1 + w).
        let o_norm = crate::fused::gated_norm(&o_all, &norm_w2, &z2, eps)?;
        let o_norm = o_norm.flatten_all().ce()?;
        let y = w.linear(&format!("layers.{}.linear_attn.out_proj", layer), &o_norm)?;
        if y.dim(0).ce()? != cfg.hidden_size {
            return Err(format!("layer {}: unexpected out_proj shape", layer));
        }
        Ok(y)
    }

    /// Capture the decode step. Returns the persistent tensors + the
    /// captured graph. The caller holds the htod/param cache guards across
    /// the warmup AND this call so every kernel-param vector is cached
    /// before the capture records it.
    #[cfg(feature = "gpu-cuda")]
    fn try_capture_graph(&mut self, ctx: &GraphCtx) -> Result<DecodeGraph, String> {
        let weights = Arc::clone(&self.weights);
        let w = weights.as_ref();
        let device = w.device.clone();
        let candle_core::Device::Cuda(cuda_dev) = &device else {
            return Err("CUDA graphs require a CUDA device".to_string());
        };
        let cuda_dev = cuda_dev.clone();
        let stream = cuda_dev.cuda_stream();

        // Event tracking is disabled for the graph's lifetime (capture,
        // replays, destruction). Single-threaded decode, one stream — no
        // tensor crosses streams.
        // Safety: no tensor is used on another stream.
        unsafe { cuda_dev.disable_event_tracking() };

        stream
            .begin_capture(driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(|e| format!("graph begin_capture: {e}"))?;

        let recording =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.graph_forward(ctx)));

        let end_result = stream.end_capture(
            driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );

        let graph = match end_result {
            Ok(Some(g)) => g,
            Ok(None) => return Err("CUDA graph capture produced no graph".to_string()),
            Err(e) => return Err(format!("graph end_capture: {e}")),
        };

        let out = match recording {
            Ok(Ok(out)) => out,
            Ok(Err(e)) => return Err(format!("graph record: {e}")),
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_else(|| "graph record panicked".to_string());
                return Err(format!("graph record panicked: {msg}"));
            }
        };

        Ok(DecodeGraph {
            graph: SendGraph(graph),
            token: ctx.token.clone(),
            pos: ctx.pos.clone(),
            t_range: ctx.t_range.clone(),
            j_offsets: ctx.j_offsets.clone(),
            hist_len: ctx.hist_len.clone(),
            logits: out.logits,
        })
    }

    /// Allocate the persistent buffers and the position-dependent tensors.
    /// Called once per graph (per runner), before the warmup.
    #[cfg(any(feature = "gpu-cuda", test))]
    fn make_graph_ctx(&self) -> Result<GraphCtx, String> {
        let w = &self.weights;
        let cfg = &w.cfg;
        let device = w.device.clone();
        let context_size = cfg.context_size;
        let hist = cfg.linear_conv_kernel_dim - 1;

        let token = Tensor::from_slice(&[0u32], (1,), &device).ce()?;
        let pos = Tensor::from_slice(&[0u32], (1,), &device).ce()?;
        let t_range = Tensor::from_slice(
            &(0..context_size).map(|i| i as u32).collect::<Vec<u32>>(),
            (context_size,),
            &device,
        )
        .ce()?;
        let j_offsets: Vec<f32> = (0..hist).map(|j| j as f32).collect();
        let j_offsets = Tensor::from_slice(&j_offsets, (hist,), &device).ce()?;
        let hist_len = Tensor::from_slice(&[hist as f32], (1,), &device).ce()?;
        // Identity ids for the in-place GDN-state write-back. One id per
        // state element; built once here (before capture) and reused by
        // every replay — the recorded scatter reads this same storage.
        let numel =
            cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        let gdn_ids = Tensor::from_slice(
            &(0..numel).map(|i| i as u32).collect::<Vec<u32>>(),
            (numel,),
            &device,
        )
        .ce()?;

        Ok(GraphCtx {
            token,
            pos,
            t_range,
            j_offsets,
            hist_len,
            gdn_ids,
        })
    }

    /// The graphed decode path. On the first call it warms the graph-safe
    /// path once (which produces this token's logits and populates candle's
    /// htod/param caches), then captures the graph. Every later call replays.
    /// Falls back to the ungraphed path on any failure — graphs are an
    /// optimization, never a hard dependency.
    #[cfg(feature = "gpu-cuda")]
    fn forward_token_graphed(&mut self, token: u32) -> Result<Tensor, String> {
        if let Some(g) = self.graphs.as_mut() {
            // Replay: patch the two scalar inputs (outside the graph), launch.
            let pos = self.state.position;
            if pos >= self.weights.cfg.context_size {
                return Err("context size exceeded".to_string());
            }
            g.token
                .const_set(candle_core::scalar::Scalar::U32(token))
                .ce()?;
            g.pos
                .const_set(candle_core::scalar::Scalar::U32(pos as u32))
                .ce()?;
            g.graph
                .0
                .launch()
                .map_err(|e| format!("graph launch: {e}"))?;
            // Host bookkeeping — mirrors `forward_token`.
            self.state.position = pos + 1;
            let hist = self.weights.cfg.linear_conv_kernel_dim - 1;
            for (_, conv_pos, _) in &mut self.state.linear {
                *conv_pos = (*conv_pos + 1) % hist;
            }
            return Ok(g.logits.clone());
        }

        // First graphed call: build the persistent buffers, run the
        // graph-safe forward once (warmup), then capture.
        let pos = self.state.position;
        if pos >= self.weights.cfg.context_size {
            return Err("context size exceeded".to_string());
        }
        let ctx = self.make_graph_ctx()?;
        ctx.token
            .const_set(candle_core::scalar::Scalar::U32(token))
            .ce()?;
        ctx.pos
            .const_set(candle_core::scalar::Scalar::U32(pos as u32))
            .ce()?;

        let weights = Arc::clone(&self.weights);
        let candle_core::Device::Cuda(ref cuda_dev) = weights.device else {
            return Err("CUDA graphs require a CUDA device".to_string());
        };
        let cuda_dev = cuda_dev.clone();

        // Hold the htod/param caches across BOTH the warmup and the capture:
        // the warmup populates the caches, the capture records against them.
        let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();

        let warmup =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.graph_forward(&ctx)));
        let out = match warmup {
            Ok(Ok(out)) => out,
            Ok(Err(e)) => return Err(e),
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_else(|| "warmup graph forward panicked".to_string());
                return Err(format!("warmup graph forward panicked: {msg}"));
            }
        };

        // Advance the host state exactly as `forward_token` would. The GDN
        // state is written in place by the warmup (see
        // `forward_linear_attn_graphed`), so the host state already tracks
        // the tensors the graph will read and write.
        self.state.position = pos + 1;
        let hist = self.weights.cfg.linear_conv_kernel_dim - 1;
        for (_, conv_pos, _) in &mut self.state.linear {
            *conv_pos = (*conv_pos + 1) % hist;
        }

        // Capture (best-effort). On failure the warmup result stands — the
        // caller keeps working via the ungraphed path below and after.
        match self.try_capture_graph(&ctx) {
            Ok(g) => {
                self.graphs = Some(g);
            }
            Err(e) => {
                eprintln!("[gpu] CUDA graph capture failed ({e}); continuing without graphs");
            }
        }
        Ok(out.logits)
    }
}

/// Graph-safe GQA attention over the full context. Numerically identical to
/// the per-token path (same math, fixed shape); stale positions are masked
/// before the softmax.
#[cfg(any(feature = "gpu-cuda", test))]
#[allow(clippy::too_many_arguments)]
fn graphed_gqa_attention(
    kc: &Tensor,
    vc: &Tensor,
    q: &Tensor,
    gate: &Tensor,
    mask: &Tensor,
    nh: usize,
    nkv: usize,
    hd: usize,
) -> Result<Tensor, String> {
    let scale = 1.0 / (hd as f32).sqrt();
    let groups = nh / nkv;
    let context = kc.dim(0).ce()?;
    let kmat = kc
        .to_dtype(DType::F32)
        .ce()?
        .reshape((context, nkv, hd))
        .ce()?;
    let vmat = vc
        .to_dtype(DType::F32)
        .ce()?
        .reshape((context, nkv, hd))
        .ce()?;
    let qg = q.reshape((nkv, groups, hd)).ce()?;
    let gate2 = gate.reshape((nkv, groups, hd)).ce()?;
    let scores = matmul_c(&kmat.permute((1, 0, 2)).ce()?, &qg.transpose(1, 2).ce()?)?;
    let scores = scores.broadcast_add(mask).ce()?;
    let probs = crate::fused::softmax(&scores, scale)?;
    let out = matmul_c(&vmat.permute((1, 2, 0)).ce()?, &probs)?
        .transpose(1, 2)
        .ce()?;
    crate::fused::sigmoid_gate(&out, &gate2)?.flatten_all().ce()
}

#[cfg(test)]
mod tests {
    use super::*;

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

        let got = gqa_attention(&kc, &vc, &q, &gate, tlen, nh, nkv, hd)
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
        let dev = Device::Cpu;
        let cfg = GpuCfg {
            num_layers: 2,
            hidden_size: 4,
            vocab_size: 4,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            layer_types: vec!["linear_attention".into(), "full_attention".into()],
            full_attention_interval: 1,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 2,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_value_head_dim: 2,
            rms_norm_eps: 1e-6,
            context_size: 4,
            // Partial rotary (rotary=2 < head_dim=4) — the real-model case.
            // A full-rotation fixture would not exercise the unrotated tail.
            rope_half: 1,
        };
        let mut mats = HashMap::new();
        let mut vecs = HashMap::new();
        let m = |name: &str, r: usize, c: usize, mats: &mut HashMap<String, Tensor>| {
            mats.insert(name.to_string(), tiny_mat(&dev, r, c));
        };
        let v = |name: &str, n: usize, vecs: &mut HashMap<String, Tensor>| {
            vecs.insert(name.to_string(), tiny_vec(&dev, n));
        };

        m("embed_tokens.weight", 4, 4, &mut mats);
        m("lm_head.weight", 4, 4, &mut mats);
        // Layer 0: linear attention (key_dim=4, val_dim=8, conv_dim=16, hist=3).
        m("layers.0.linear_attn.in_proj_qkv", 16, 4, &mut mats);
        m("layers.0.linear_attn.in_proj_z", 8, 4, &mut mats);
        m("layers.0.linear_attn.in_proj_b", 4, 4, &mut mats);
        m("layers.0.linear_attn.in_proj_a", 4, 4, &mut mats);
        m("layers.0.linear_attn.out_proj", 4, 8, &mut mats);
        m("layers.0.mlp.gate_proj", 8, 4, &mut mats);
        m("layers.0.mlp.up_proj", 8, 4, &mut mats);
        m("layers.0.mlp.down_proj", 4, 8, &mut mats);
        // Layer 1: full attention (nh=2, hd=4 -> q_proj out = 2*2*4).
        m("layers.1.self_attn.q_proj", 16, 4, &mut mats);
        m("layers.1.self_attn.k_proj", 4, 4, &mut mats);
        m("layers.1.self_attn.v_proj", 4, 4, &mut mats);
        m("layers.1.self_attn.o_proj", 4, 8, &mut mats);
        m("layers.1.mlp.gate_proj", 8, 4, &mut mats);
        m("layers.1.mlp.up_proj", 8, 4, &mut mats);
        m("layers.1.mlp.down_proj", 4, 8, &mut mats);

        for name in [
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.1.input_layernorm.weight",
            "layers.1.post_attention_layernorm.weight",
            "norm.weight",
        ] {
            v(name, 4, &mut vecs);
        }
        v("layers.0.linear_attn.conv1d.weight", 64, &mut vecs);
        v("layers.0.linear_attn.A_log", 4, &mut vecs);
        v("layers.0.linear_attn.dt_bias", 4, &mut vecs);
        v("layers.0.linear_attn.norm.weight", 2, &mut vecs);
        v("layers.1.self_attn.q_norm.weight", 4, &mut vecs);
        v("layers.1.self_attn.k_norm.weight", 4, &mut vecs);

        let gw = Arc::new(GpuWeights {
            device: dev.clone(),
            prefix: String::new(),
            cfg,
            mats,
            qhat: HashMap::new(),
            vecs,
            norm1: HashMap::new(),
            rope_cos: tiny_f32_mat(&dev, 4, 1),
            rope_sin: tiny_f32_mat(&dev, 4, 1),
        });
        (gw.cfg.clone(), gw)
    }

    /// Numeric parity between the ungraphed decode path and the graph-safe
    /// path (`graph_forward`): same tiny model, one token at a time, and the
    /// logits + full/linear-attention state must match. This is the CPU-device
    /// analogue of the real CUDA-graph capture, so a wrong graph-safe
    /// implementation would be caught here rather than only on the GPU host.
    #[test]
    fn graph_safe_forward_matches_plain_forward_on_cpu() {
        let (_cfg, gw) = tiny_forward_fixture();
        let mut normal = GpuRunner::new(gw.clone()).unwrap();
        let mut graph = GpuRunner::new(gw).unwrap();
        let ctx = graph.make_graph_ctx().unwrap();
        let logit_tol = 1e-4f32;
        let state_tol = 1e-4f32;
        for token in 0..4usize {
            let logits_n = normal.forward_token(token as u32, true).unwrap().unwrap();
            ctx.token
                .const_set(candle_core::scalar::Scalar::U32(token as u32))
                .ce()
                .unwrap();
            ctx.pos
                .const_set(candle_core::scalar::Scalar::U32(token as u32))
                .ce()
                .unwrap();
            // The graph-safe path must be started from the same positional
            // state as the normal path: advance both runners together.
            let out = graph.graph_forward(&ctx).unwrap();
            let logits_g = out.logits;

            let n: Vec<f32> = logits_n.to_vec1::<f32>().unwrap();
            let g: Vec<f32> = logits_g.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(n.len(), g.len());
            for (i, (a, b)) in n.iter().zip(g.iter()).enumerate() {
                assert!(
                    (a - b).abs() < logit_tol,
                    "token {token} logit[{i}]: {} vs {}",
                    a,
                    b
                );
            }

            for (idx, (kf, vf)) in graph.state.full.iter().enumerate() {
                let (kn, vn) = (&normal.state.full[idx].0, &normal.state.full[idx].1);
                let flatten = |t: &Tensor| -> Vec<f32> {
                    t.to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                };
                let kn_f = flatten(kn);
                let vf_f = flatten(vf);
                let kf_f = flatten(kf);
                let vf_cmp = flatten(vn);
                for (i, (a, b)) in kf_f.iter().zip(kn_f.iter()).enumerate() {
                    assert!(
                        (a - b).abs() < state_tol,
                        "token {token} layer {idx} k[{i}]: {} vs {}",
                        a,
                        b
                    );
                }
                for (i, (a, b)) in vf_f.iter().zip(vf_cmp.iter()).enumerate() {
                    assert!(
                        (a - b).abs() < state_tol,
                        "token {token} layer {idx} v[{i}]: {} vs {}",
                        a,
                        b
                    );
                }
            }

            for (idx, (conv, _pos, state)) in graph.state.linear.iter().enumerate() {
                let (cnv, _posc, state_v) = &normal.state.linear[idx];
                let flat = |t: &Tensor| -> Vec<f32> {
                    t.to_dtype(DType::F32)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                };
                let conv_c = flat(conv);
                let conv_n = flat(cnv);
                let state_c = flat(state);
                let state_n = flat(state_v);
                for (i, (a, b)) in conv_c.iter().zip(conv_n.iter()).enumerate() {
                    assert!(
                        (a - b).abs() < state_tol,
                        "token {token} layer {idx} conv[{i}]: {} vs {}",
                        a,
                        b
                    );
                }
                for (i, (a, b)) in state_c.iter().zip(state_n.iter()).enumerate() {
                    assert!(
                        (a - b).abs() < state_tol,
                        "token {token} layer {idx} gdn[{i}]: {} vs {}",
                        a,
                        b
                    );
                }
            }
        }
    }

    /// GPU-only stress test for the CUDA-graph-safe ops (KV/conv/GDN
    /// `scatter_set`, `repeat()`, broadcast mask, window gather) at
    /// real-model sizes. Run explicitly on a GPU host:
    /// `EXLLAMA_GRAPH_DEBUG=1 cargo test --release --features gpu-cuda graph_safe_ops_stress_on_cuda -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a CUDA GPU"]
    fn graph_safe_ops_stress_on_cuda() {
        use candle_core::backend::BackendDevice;
        use candle_core::Tensor;
        let dev = Device::Cuda(candle_core::CudaDevice::new(0).unwrap());
        let ctx_size = 4096usize;
        let kv = 512usize;
        let conv_dim = 6144usize;
        let hist = 3usize;

        // 1) KV-cache row write via repeat() + scatter_set (real shapes).
        let kc = Tensor::zeros((ctx_size, kv), DType::F16, &dev).unwrap();
        let pos = Tensor::from_slice(&[1212u32], (1,), &dev).unwrap();
        let kv_idx = pos.reshape((1, 1)).unwrap().repeat((1, kv)).unwrap();
        assert_eq!(kv_idx.dims(), &[1, kv]);
        let krow = Tensor::ones((1, kv), DType::F16, &dev).unwrap();
        kc.scatter_set(&kv_idx, &krow, 0).unwrap();
        let kc_v = kc.to_vec2::<f16>().unwrap();
        assert_eq!(kc_v[0][0], f16::from_f32(0.0));
        assert_eq!(kc_v[1212][0], f16::from_f32(1.0));

        // 2) Attention mask via broadcast_le + where_cond + full.
        let t_range = Tensor::from_slice(
            &(0..ctx_size as u32).collect::<Vec<u32>>(),
            (ctx_size,),
            &dev,
        )
        .unwrap();
        let cond = t_range.broadcast_le(&pos).unwrap();
        let mask = cond
            .where_cond(
                &Tensor::zeros((ctx_size,), DType::F32, &dev).unwrap(),
                &Tensor::full(-1e30f32, (ctx_size,), &dev).unwrap(),
            )
            .unwrap();
        let mask_v = mask.to_vec1::<f32>().unwrap();
        assert_eq!(mask_v[1212], 0.0);
        assert!(mask_v[1213] < -1e29, "stale position should be masked");

        // 3) Circular conv window via broadcast_div/floor/broadcast_mul/sub.
        let hist_len = Tensor::from_slice(&[hist as f32], (1,), &dev).unwrap();
        let j_offsets = Tensor::from_slice(&[0.0f32, 1.0, 2.0], (hist,), &dev).unwrap();
        let pos_f32 = pos.to_dtype(DType::F32).unwrap();
        let slot = pos_f32
            .sub(
                &(pos_f32
                    .div(&hist_len)
                    .unwrap()
                    .floor()
                    .unwrap()
                    .broadcast_mul(&hist_len)
                    .unwrap()),
            )
            .unwrap();
        let window = slot.broadcast_add(&j_offsets).unwrap();
        let window_idx = window
            .sub(
                &(window
                    .broadcast_div(&hist_len)
                    .unwrap()
                    .floor()
                    .unwrap()
                    .broadcast_mul(&hist_len)
                    .unwrap()),
            )
            .unwrap()
            .to_dtype(DType::U32)
            .unwrap()
            .reshape((hist,))
            .unwrap();
        let wi = window_idx.to_vec1::<u32>().unwrap();
        assert!(wi.iter().all(|&v| (v as usize) < hist));

        // 4) Conv gather + cat + scatter_set (real shapes).
        let conv = Tensor::zeros((hist, conv_dim), DType::F32, &dev).unwrap();
        let window_t = conv.index_select(&window_idx, 0).unwrap();
        let cur = Tensor::ones((conv_dim,), DType::F32, &dev).unwrap();
        let cur_row = cur.reshape((1, conv_dim)).unwrap();
        let cat = Tensor::cat(&[window_t, cur_row.clone()], 0).unwrap();
        assert_eq!(cat.dims(), &[hist + 1, conv_dim]);
        let slot_u32 = window_idx
            .narrow(0, 0, 1)
            .unwrap()
            .to_dtype(DType::U32)
            .unwrap()
            .reshape((1, 1))
            .unwrap()
            .repeat((1, conv_dim))
            .unwrap();
        conv.scatter_set(&slot_u32, &cur_row.contiguous().unwrap(), 0)
            .unwrap();
        let conv_v = conv.to_vec2::<f32>().unwrap();
        let slot_val = wi[0] as usize;
        assert!(slot_val < hist);
        assert_eq!(conv_v[slot_val][0], 1.0);
        assert_eq!(conv_v[(slot_val + 1) % hist][0], 0.0);

        // 5) GDN-state identity scatter at real size.
        let numel = 16 * 128 * 128;
        let gdn_ids =
            Tensor::from_slice(&(0..numel as u32).collect::<Vec<u32>>(), (numel,), &dev).unwrap();
        let flat_state = Tensor::zeros((numel,), DType::F32, &dev).unwrap();
        let flat_new = Tensor::ones((numel,), DType::F32, &dev).unwrap();
        flat_state.scatter_set(&gdn_ids, &flat_new, 0).unwrap();
        let fs = flat_state.to_vec1::<f32>().unwrap();
        assert_eq!(fs.len(), numel);
        assert!(fs.iter().all(|&v| v == 1.0));

        // 6) RoPE row gather.
        let rope = Tensor::zeros((ctx_size, 32), DType::F32, &dev).unwrap();
        let row = rope.index_select(&pos, 0).unwrap();
        assert_eq!(row.dims(), &[1, 32]);
    }

    /// Exercises the full CUDA-graph capture + replay path end-to-end on a
    /// real GPU with a tiny fixture: capture at position `pos_capture`,
    /// replay at pos=4, and verify the logits + KV/GDN state match a fresh
    /// ungraphed forward from the same state. One linear (`gate_proj` of
    /// layer 1) is a packed trellis weight, so the packed GEMV path is checked
    /// under capture as well.
    #[cfg(feature = "gpu-cuda")]
    #[test]
    #[ignore = "needs a CUDA GPU"]
    fn graph_capture_replay_matches_ungraphed_on_cuda() {
        use crate::exl3::codebook_lut_f32;
        use candle_core::backend::BackendDevice;
        let dev = Device::Cuda(candle_core::CudaDevice::new(0).unwrap());
        let cfg = GpuCfg {
            num_layers: 2,
            hidden_size: 128,
            vocab_size: 6,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 4,
            layer_types: vec!["full_attention".into(), "linear_attention".into()],
            full_attention_interval: 1,
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 2,
            linear_num_key_heads: 2,
            linear_num_value_heads: 2,
            linear_value_head_dim: 4,
            rms_norm_eps: 1e-6,
            context_size: 16,
            rope_half: 2,
        };
        let mut mats = HashMap::new();
        let mut vecs = HashMap::new();
        let mut qhat = HashMap::new();
        let m = |name: &str, r: usize, c: usize, mats: &mut HashMap<String, Tensor>| {
            mats.insert(
                name.to_string(),
                Tensor::zeros((r, c), DType::F16, &dev).unwrap(),
            );
        };
        let v = |name: &str, n: usize, vecs: &mut HashMap<String, Tensor>| {
            vecs.insert(
                name.to_string(),
                Tensor::zeros((n,), DType::F32, &dev).unwrap(),
            );
        };
        m("embed_tokens.weight", 6, 128, &mut mats);
        m("lm_head.weight", 6, 128, &mut mats);
        m("layers.0.self_attn.q_proj", 16, 128, &mut mats);
        m("layers.0.self_attn.k_proj", 8, 128, &mut mats);
        m("layers.0.self_attn.v_proj", 8, 128, &mut mats);
        m("layers.0.self_attn.o_proj", 128, 8, &mut mats);
        m("layers.0.mlp.gate_proj", 128, 128, &mut mats);
        m("layers.0.mlp.up_proj", 128, 128, &mut mats);
        m("layers.0.mlp.down_proj", 128, 128, &mut mats);
        m("layers.1.linear_attn.in_proj_qkv", 16, 128, &mut mats);
        m("layers.1.linear_attn.in_proj_z", 8, 128, &mut mats);
        m("layers.1.linear_attn.in_proj_b", 2, 128, &mut mats);
        m("layers.1.linear_attn.in_proj_a", 2, 128, &mut mats);
        m("layers.1.linear_attn.out_proj", 128, 8, &mut mats);
        m("layers.1.mlp.up_proj", 128, 128, &mut mats);
        m("layers.1.mlp.down_proj", 128, 128, &mut mats);
        // Packed trellis for the layer-1 gate projection (4 bpw, MCG).
        let layout = PackedLayout {
            k: 128,
            n: 128,
            tiles_k: 8,
            tiles_n: 8,
            words_per_tile: 64,
            k_bits_int: 4,
            k_half: false,
        };
        let words: Vec<u32> = (0..2048).map(|i| (i * 7 + 1) as u32).collect();
        let lut_f32 = codebook_lut_f32(Codebook::Mcg);
        let lut_i8: Vec<u8> = lut_f32.iter().map(|&w| w as u8).collect();
        let suh: Vec<f32> = (0..128).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let svh: Vec<f32> = (0..128).map(|i| 0.5 + (i % 5) as f32 * 0.1).collect();
        let suh_t = Tensor::from_slice(&suh, (128,), &dev).unwrap();
        let svh_t = Tensor::from_slice(&svh, (128,), &dev).unwrap();
        qhat.insert(
            "layers.1.mlp.gate_proj".to_string(),
            QuantWeight::Packed {
                trellis: Tensor::from_slice(&words, (words.len(),), &dev).unwrap(),
                lut: Tensor::from_slice(&lut_f32, (lut_f32.len(),), &dev).unwrap(),
                lut_i8: Tensor::from_slice(&lut_i8, (lut_i8.len(),), &dev).unwrap(),
                w_scale: 1.0,
                suh: suh_t.clone(),
                svh: svh_t.clone(),
                suh_f16: suh_t.to_dtype(DType::F16).unwrap(),
                svh_f16: svh_t.to_dtype(DType::F16).unwrap(),
                codebook: Codebook::Mcg,
                layout,
            },
        );
        for name in [
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.1.input_layernorm.weight",
            "layers.1.post_attention_layernorm.weight",
            "norm.weight",
        ] {
            v(name, 128, &mut vecs);
        }
        v("layers.0.self_attn.q_norm.weight", 4, &mut vecs);
        v("layers.0.self_attn.k_norm.weight", 4, &mut vecs);
        v("layers.1.linear_attn.norm.weight", 4, &mut vecs);
        v("layers.1.linear_attn.conv1d.weight", 64, &mut vecs);
        v("layers.1.linear_attn.A_log", 2, &mut vecs);
        v("layers.1.linear_attn.dt_bias", 2, &mut vecs);

        let gw = Arc::new(GpuWeights {
            device: dev.clone(),
            prefix: String::new(),
            cfg: cfg.clone(),
            mats,
            qhat,
            vecs,
            norm1: HashMap::new(),
            rope_cos: Tensor::zeros((16, 2), DType::F32, &dev).unwrap(),
            rope_sin: Tensor::zeros((16, 2), DType::F32, &dev).unwrap(),
        });
        let mut runner = GpuRunner::new(gw.clone()).unwrap();
        // Run 3 warm-up tokens through the normal path to build state.
        runner.forward_token(0, true).unwrap();
        runner.forward_token(1, true).unwrap();
        runner.forward_token(2, true).unwrap();
        // Capture at pos=3 (warmup + capture happen inside forward_token_graphed).
        let logits_graphed = runner.forward_token_graphed(3).unwrap();
        assert!(runner.graphs.is_some(), "graph should be captured");
        // Replay at pos=4.
        let logits_replayed = runner.forward_token_graphed(4).unwrap();
        assert_eq!(logits_graphed.elem_count(), logits_replayed.elem_count());

        // Fresh ungraphed runner sharing the same weights: 5 tokens.
        let mut ref_runner = GpuRunner::new(gw).unwrap();
        ref_runner.forward_token(0, true).unwrap();
        ref_runner.forward_token(1, true).unwrap();
        ref_runner.forward_token(2, true).unwrap();
        ref_runner.forward_token(3, true).unwrap();
        let logits_ref = ref_runner.forward_token(4, true).unwrap().unwrap();

        let g: Vec<f32> = logits_replayed.to_vec1::<f32>().unwrap();
        let r: Vec<f32> = logits_ref.to_vec1::<f32>().unwrap();
        assert_eq!(g.len(), r.len());
        for (i, (a, b)) in g.iter().zip(r.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "logit[{i}]: {a} vs {b}");
        }

        // KV cache rows must match too.
        for (idx, (kf, vf)) in runner.state.full.iter().enumerate() {
            let (kn, vn) = (&ref_runner.state.full[idx].0, &ref_runner.state.full[idx].1);
            let kfv = kf.to_vec2::<f16>().unwrap();
            let knv = kn.to_vec2::<f16>().unwrap();
            let vfv = vf.to_vec2::<f16>().unwrap();
            let vnv = vn.to_vec2::<f16>().unwrap();
            for pos in 0..16 {
                for j in 0..2 * 4 {
                    assert_eq!(
                        kfv[pos][j].to_f32(),
                        knv[pos][j].to_f32(),
                        "kv k[{pos}][{j}]"
                    );
                    assert_eq!(
                        vfv[pos][j].to_f32(),
                        vnv[pos][j].to_f32(),
                        "kv v[{pos}][{j}]"
                    );
                }
            }
        }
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
        let model_cfg = crate::model::ModelConfig {
            architecture: "Qwen3_5ForCausalLM".into(),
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
            eos_token_id: None,
            enable_thinking: None,
        };
        let mut cpu = crate::model::Model::from_plain_parts(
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

        let mut buf = Vec::new();
        let p = crate::engine::prepare_logits(&logits, &sample_params(&spec), &history, &mut buf);
        let by_id: Vec<f64> = p.iter().map(|&l| (l / spec.temperature) as f64).collect();
        let mut ranked: Vec<(usize, f64)> = by_id.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        ranked.truncate(spec.top_k);
        let max = ranked[0].1;
        let w = |i: usize| (by_id[i] - max).exp();
        let sum: f64 = ranked.iter().map(|&(i, _)| w(i)).sum();
        let mass = sum * spec.top_p as f64;
        // Nucleus: descending-score prefix until cum >= top_p.
        let mut nucleus = std::collections::HashSet::new();
        let mut cum = 0.0f64;
        for &(i, _) in &ranked {
            nucleus.insert(i);
            cum += w(i);
            if cum >= mass {
                break;
            }
        }
        // The device walks the selected set in token-id order (no sort).
        // Inverse-CDF sampling is order-independent in distribution; with the
        // same enumeration and uniform it must pick the same id.
        let total: f64 = nucleus.iter().map(|&i| w(i)).sum();
        let target = u * total;
        let mut cum = 0.0f64;
        let mut expect = *nucleus.iter().max().unwrap() as u32;
        for i in 0..p.len() {
            if !nucleus.contains(&i) {
                continue;
            }
            cum += w(i);
            if cum >= target {
                expect = i as u32;
                break;
            }
        }
        assert_eq!(got.token, expect);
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

    /// The old device sampler called `Tensor::cumsum`, which in candle 0.11
    /// builds an `(n, n)` triangular matrix: ~246 GB at the real vocab size.
    /// `inverse_cdf` must handle a full-size vocab vector on the host with a
    /// bounded, tiny footprint and return the same id as a reference walk.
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
}
