//! Device-resident Qwen3.5 decoder (built only with a `gpu` feature).
//!
//! This is a separate forward path from the CPU one in `model/qwen35.rs`. All
//! weights, activations and recurrent state stay on the device for the whole
//! request; the only host transfers are the input token ids (at load time the
//! weights are uploaded once) and the final logits, copied back once per
//! `Model::forward` call. There is no per-layer host/device traffic.
//!
//! Weights are fp16 on device (codebook outputs are fp16 by construction),
//! activations are fp32 with a short fp16 cast around each GEMM.

use std::collections::HashMap;
use std::sync::Arc;

#[cfg(feature = "gpu-cuda")]
use candle_core::scalar::Scalar;
use candle_core::{DType, Device, Tensor};
use half::{f16, slice::HalfBitsSliceExt};

use crate::exl3::{Checkpoint, Codebook, LoadMode, LoadedWeight, PackedLayout, WeightSelection};
use crate::model::{qwen35::Qwen35Config, DeviceSample, SampleSpec};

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
    ) -> Result<Arc<Self>, String> {
        if packed && !matches!(device, Device::Cuda(_)) {
            return Err("--gpu-weight-mode packed requires a CUDA device".into());
        }
        let mut mats = HashMap::new();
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
                    let t = Tensor::from_slice(
                        emb.data.reinterpret_cast::<f16>(),
                        (emb.rows, emb.cols),
                        device,
                    )
                    .map_err(|e| format!("{name}: upload embedding: {e}"))?;
                    mats.insert(name, t);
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

    fn embedding(&self, token: u32, dtype: DType) -> Result<Tensor, String> {
        let table = self
            .embedding_table()
            .ok_or_else(|| "missing embedding tensor `embed_tokens.weight`".to_string())?;
        let row = table.get(token as usize).ce()?;
        row.to_dtype(dtype).ce()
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
    /// Dtype of the eager per-token residual stream and projections.
    activation_dtype: DType,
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

impl GpuRunner {
    pub(crate) fn new(weights: Arc<GpuWeights>) -> Result<Self, String> {
        let state = GpuState::new(&weights)?;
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
        let runner = Self {
            weights,
            state,
            activation_dtype,
            visual_prompt: None,
            #[cfg(feature = "gpu-cuda")]
            graph_decode: _graph_decode,
            #[cfg(feature = "gpu-cuda")]
            graphs: None,
            #[cfg(feature = "gpu-cuda")]
            graph_capture_failed: false,
        };
        if packed && runner.batched_prefill_enabled() {
            eprintln!("[gpu] packed batched prefill enabled");
        }
        Ok(runner)
    }

    pub(crate) fn spawn(&self) -> Result<Self, String> {
        Self::new(Arc::clone(&self.weights))
    }

    pub(crate) fn reset(&mut self) -> Result<(), String> {
        self.state = GpuState::new(&self.weights)?;
        self.visual_prompt = None;
        // State tensors are freshly allocated; captured graphs hold stale pointers.
        #[cfg(feature = "gpu-cuda")]
        {
            self.graphs = None;
        }
        Ok(())
    }

    pub(crate) fn set_visual_prompt(&mut self, prompt: Option<Arc<crate::vision::Prompt>>) {
        self.visual_prompt = prompt;
    }

    pub(crate) fn snapshot(&self) -> Result<GpuSnapshot, String> {
        self.state.snapshot()
    }

    pub(crate) fn restore(&mut self, snap: &GpuSnapshot) -> Result<(), String> {
        self.state.restore(&self.weights, snap)?;
        // Snapshot restore allocates fresh state tensors; drop stale graphs.
        #[cfg(feature = "gpu-cuda")]
        {
            self.graphs = None;
        }
        Ok(())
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
        let table = w
            .embedding_table()
            .ok_or("missing embedding tensor `embed_tokens.weight`")?;
        let vocab = table.dim(0).ce()?;
        if ids.iter().any(|&id| id as usize >= vocab) {
            return Err("decode batch token is outside embedding range".into());
        }
        let ids = Tensor::from_slice(ids, (ids.len(),), &w.device).ce()?;
        let mut x = table.index_select(&ids, 0).ce()?.to_dtype(dtype).ce()?;
        let project = |name: &str, x: &Tensor| w.linear_batch(name, x)?.to_dtype(x.dtype()).ce();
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
                        layer,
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
        if self.visual_prompt.is_none() && ids.len() >= 2 && self.batched_prefill_enabled() {
            self.forward_chunk(ids, need_logits)
        } else {
            // Single-token decode with logits: replay the captured CUDA graph
            // (CUDA-only; other builds fall through to the per-token loop).
            #[cfg(feature = "gpu-cuda")]
            if self.visual_prompt.is_none()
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
    /// position), but embeddings, norms, projections, MLP and attention
    /// run as batched ops. The final norm and lm_head see only the last row.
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
        rope: (usize, Option<&(Tensor, Tensor)>),
    ) -> Result<Tensor, String> {
        let w = &self.weights;
        let xn = w.rms_norm_with(
            x,
            &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
        )?;
        let qp = w.linear(&format!("layers.{}.self_attn.q_proj", layer), &xn)?;
        let kp = w.linear(&format!("layers.{}.self_attn.k_proj", layer), &xn)?;
        let vp = w.linear(&format!("layers.{}.self_attn.v_proj", layer), &xn)?;
        let attn = self.full_attention_row(layer, idx, [&qp, &kp, &vp], rope)?;
        let y = self
            .weights
            .linear(&format!("layers.{}.self_attn.o_proj", layer), &attn)?;
        if y.dim(0).ce()? != self.weights.cfg.hidden_size {
            return Err(format!("layer {}: unexpected o_proj shape", layer));
        }
        Ok(y)
    }

    fn full_attention_row(
        &mut self,
        layer: usize,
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
        let (rope_pos, vision_rope) = rope;
        let (q, k) = if let Some((c, s)) = vision_rope {
            // Image rows carry precomputed mrope phases (vision.rs Prompt).
            (
                crate::fused::rope(&qn, c, s, nh, hd, cfg.rope_half)?,
                crate::fused::rope(&kn, c, s, nkv, hd, cfg.rope_half)?,
            )
        } else {
            (
                w.rope(&qn, nh, hd, rope_pos)?,
                w.rope(&kn, nkv, hd, rope_pos)?,
            )
        };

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

        gqa_attention(kc, vc, &q, &gate, pos + 1, nh, nkv, hd)
    }

    fn forward_linear_attn(&mut self, layer: usize, x: &Tensor) -> Result<Tensor, String> {
        let w = &self.weights;
        let xn = w.rms_norm_with(
            x,
            &w.norm1(&format!("layers.{}.input_layernorm.weight", layer))?,
        )?;
        let qkv = w.linear(&format!("layers.{}.linear_attn.in_proj_qkv", layer), &xn)?;
        let z = w.linear(&format!("layers.{}.linear_attn.in_proj_z", layer), &xn)?;
        let b = w.linear(&format!("layers.{}.linear_attn.in_proj_b", layer), &xn)?;
        let a = w.linear(&format!("layers.{}.linear_attn.in_proj_a", layer), &xn)?;
        let o_norm = self.linear_attention_row(layer, [&qkv, &z, &b, &a])?;
        let y = self
            .weights
            .linear(&format!("layers.{}.linear_attn.out_proj", layer), &o_norm)?;
        if y.dim(0).ce()? != self.weights.cfg.hidden_size {
            return Err(format!("layer {}: unexpected out_proj shape", layer));
        }
        Ok(y)
    }

    fn linear_attention_row(
        &mut self,
        layer: usize,
        [qkv, z, b, a]: [&Tensor; 4],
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
        let cur = cur.to_dtype(DType::F32).ce()?;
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
        let ab = a.to_dtype(DType::F32).ce()?.add(dtbias).ce()?;
        let b = b.to_dtype(DType::F32).ce()?;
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
        let mut full_idx = 0usize;
        for i in 0..cfg.num_layers {
            let (attn, next_full) = if w.is_full(i) {
                (
                    self.forward_full_attn(i, &x, full_idx, (rope_pos, vision_rope.as_ref()))?,
                    full_idx + 1,
                )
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
        let xf = w.rms_norm_with(&x, &w.norm1("norm.weight")?)?;
        let logits = w.linear("lm_head.weight", &xf)?.to_dtype(DType::F32).ce()?;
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
    let dtype = q.dtype();
    // Cache row layout is (nkv, hd); select the used prefix only.
    let kmat = kc
        .narrow(0, 0, tlen)
        .ce()?
        .reshape((tlen, nkv, hd))
        .ce()?
        .to_dtype(dtype)
        .ce()?;
    let vmat = vc
        .narrow(0, 0, tlen)
        .ce()?
        .reshape((tlen, nkv, hd))
        .ce()?
        .to_dtype(dtype)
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
        let max_state =
            w.cfg.linear_num_value_heads * w.cfg.linear_key_head_dim * w.cfg.linear_value_head_dim;
        let gdn_ids = Tensor::arange(0u32, max_state as u32, dev).ce()?;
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
                "layer {}: in_proj_a/b, A_log, dt_bias must each have {} elements",
                layer, nvh
            ));
        }
        let ab = rf(&mut ctx.keep, a.add(dtbias).ce()?);
        let gates = rf(&mut ctx.keep, crate::fused::deltanet_gates(&ab, &b, alog)?);
        let g = gates.narrow(0, 0, 1).ce()?.reshape((nvh,)).ce()?;
        let beta = gates.narrow(0, 1, 1).ce()?.reshape((nvh,)).ce()?;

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

    /// Full single-token forward via graph replay (or capture + replay on the
    /// first call). Returns `Ok(None)` when graph capture is unavailable or
    /// fails, so the caller can fall back to the ungraphed path.
    #[cfg(feature = "gpu-cuda")]
    pub(crate) fn forward_token_graphed(&mut self, token: u32) -> Result<Option<Tensor>, String> {
        let pos = self.state.position;
        let hist = self.weights.cfg.linear_conv_kernel_dim - 1;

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
    let flags = if runner.weights.all_dense() {
        sys::CUgraphInstantiate_flags(0)
    } else {
        // Packed kernels can leave capture-time allocations live between
        // launches. Reset graph-owned allocations before each replay.
        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
    };
    let captured = stream.end_capture(flags);
    let keep = std::mem::take(&mut ctx.keep);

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

    let logits = keep
        .last()
        .cloned()
        .ok_or_else(|| "graph produced no logits".to_string())?;
    Ok(Some(DecodeGraph {
        graph: SendGraph(graph),
        token: ctx.token.clone(),
        pos: ctx.pos.clone(),
        logits,
        keep,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let gw = tiny_forward_weights(&Device::Cpu, 4, 8, 4);
        (gw.cfg.clone(), gw)
    }

    fn tiny_forward_weights(
        dev: &Device,
        hidden: usize,
        intermediate: usize,
        ctx: usize,
    ) -> Arc<GpuWeights> {
        let cfg = GpuCfg {
            num_layers: 2,
            hidden_size: hidden,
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
            context_size: ctx,
            // Partial rotary (rotary=2 < head_dim=4) — the real-model case.
            // A full-rotation fixture would not exercise the unrotated tail.
            rope_half: 1,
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
        // Layer 1: full attention (nh=2, hd=4 -> q_proj out = 2*2*4).
        m("layers.1.self_attn.q_proj", 16, hidden, &mut mats);
        m("layers.1.self_attn.k_proj", 4, hidden, &mut mats);
        m("layers.1.self_attn.v_proj", 4, hidden, &mut mats);
        m("layers.1.self_attn.o_proj", hidden, 8, &mut mats);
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
        v("layers.1.self_attn.q_norm.weight", 4, &mut vecs);
        v("layers.1.self_attn.k_norm.weight", 4, &mut vecs);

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
        })
    }

    fn tiny_packed_weights(dev: &Device, ctx: usize) -> Arc<GpuWeights> {
        let mut weights = tiny_forward_weights(dev, 128, 128, ctx);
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
