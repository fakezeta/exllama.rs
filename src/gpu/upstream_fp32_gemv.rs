//! Opt-in, single-row 4-bpw mul1 upstream FP32 GEMV import rehearsal.
//! See third_party/exllamav3/README.md for provenance and restrictions.
use candle_core::cuda_backend::cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use candle_core::op::BackpropOp;
use candle_core::{CudaStorage, DType, Device, Error, Result, Storage, Tensor};
use half::f16;

use crate::exl3::PackedLayout;

const PTX: &str = include_str!("../exl3_fp32_gemv4.ptx");

pub(crate) fn try_gemv(
    trellis: &Tensor,
    input: &Tensor,
    suh: &Tensor,
    svh: &Tensor,
    layout: PackedLayout,
    codebook: usize,
) -> Result<Option<Tensor>> {
    let requested = requested_split()?;
    // Narrow opt-in rehearsal for the 27B MLP down-projection geometry.
    // Other wide-K shapes and unsafe per-slice shared-memory sizes keep the
    // original fallback; split 1/2 for this geometry are also ineligible.
    static LONG_K: crate::fused::EnvBool =
        crate::fused::EnvBool::new("EXLLAMA_UPSTREAM_FP32_GEMV_LONG_K");
    let allow_long_k = LONG_K.is_set() && layout.k == 17408 && layout.n == 5120;
    let result = try_gemv_split_inner(
        trellis,
        input,
        suh,
        svh,
        layout,
        codebook,
        requested,
        None,
        allow_long_k,
    )?;
    if allow_long_k && result.is_some() {
        static REPORTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        if REPORTED.set(()).is_ok() {
            eprintln!("[gpu] experimental long-K FP32 GEMV 17408x5120 enabled (split={requested})");
        }
    }
    Ok(result)
}

pub(crate) fn requested_split() -> Result<usize> {
    let requested = match std::env::var("EXLLAMA_UPSTREAM_FP32_GEMV_KSPLIT") {
        Ok(value) => value
            .parse::<usize>()
            .map_err(|_| Error::Msg("invalid EXLLAMA_UPSTREAM_FP32_GEMV_KSPLIT".into()))?,
        Err(std::env::VarError::NotPresent) => 1,
        Err(_) => {
            return Err(Error::Msg(
                "invalid EXLLAMA_UPSTREAM_FP32_GEMV_KSPLIT".into(),
            ))
        }
    };
    if !(1..=16).contains(&requested) {
        return Err(Error::Msg(
            "EXLLAMA_UPSTREAM_FP32_GEMV_KSPLIT must be 1..=16".into(),
        ));
    }
    Ok(requested)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemv_split(
    trellis: &Tensor,
    input: &Tensor,
    suh: &Tensor,
    svh: &Tensor,
    layout: PackedLayout,
    codebook: usize,
    requested: usize,
) -> Result<Option<Tensor>> {
    try_gemv_split_inner(
        trellis, input, suh, svh, layout, codebook, requested, None, false,
    )
}

/// Test-only rehearsal: caller owns scratch and must retain it until stream work
/// completes. Production continues to allocate an independent workspace.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemv_split_reusing(
    trellis: &Tensor,
    input: &Tensor,
    suh: &Tensor,
    svh: &Tensor,
    layout: PackedLayout,
    codebook: usize,
    requested: usize,
    workspace: &mut CudaSlice<u32>,
) -> Result<Option<Tensor>> {
    try_gemv_split_inner(
        trellis,
        input,
        suh,
        svh,
        layout,
        codebook,
        requested,
        Some(workspace),
        false,
    )
}

/// Test-only wider-K rehearsal; serving retains its 8192-element limit.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemv_split_long_k_for_test(
    trellis: &Tensor,
    input: &Tensor,
    suh: &Tensor,
    svh: &Tensor,
    layout: PackedLayout,
    codebook: usize,
    requested: usize,
) -> Result<Option<Tensor>> {
    try_gemv_split_inner(
        trellis, input, suh, svh, layout, codebook, requested, None, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn try_gemv_split_inner(
    trellis: &Tensor,
    input: &Tensor,
    suh: &Tensor,
    svh: &Tensor,
    layout: PackedLayout,
    codebook: usize,
    requested: usize,
    reused: Option<&mut CudaSlice<u32>>,
    allow_long_k: bool,
) -> Result<Option<Tensor>> {
    if !(1..=16).contains(&requested) {
        return Err(Error::Msg(
            "EXLLAMA_UPSTREAM_FP32_GEMV_KSPLIT must be 1..=16".into(),
        ));
    }
    let Device::Cuda(dev) = input.device() else {
        return Ok(None);
    };
    if codebook != 2
        || layout.k_half
        || layout.k_bits_int != 4
        || layout.words_per_tile != 64
        || layout.k < 128
        || layout.k > 8192 * 16
        || (layout.k > 8192 && (!allow_long_k || (layout.k / 128).div_ceil(requested) > 64))
        || !layout.k.is_multiple_of(128)
        || layout.n < 128
        || !layout.n.is_multiple_of(128)
        || layout.n > 128 * 8192
        || layout.tiles_k != layout.k / 16
        || layout.tiles_n != layout.n / 16
        || !matches!(input.dtype(), DType::F16 | DType::F32)
        || !dev
            .cuda_stream()
            .context()
            .compute_capability()
            .is_ok_and(|(m, _)| m >= 8)
    {
        return Ok(None);
    }
    let expected_words = layout
        .tiles_k
        .checked_mul(layout.tiles_n)
        .and_then(|v| v.checked_mul(layout.words_per_tile))
        .and_then(|v| v.checked_div(2));
    if expected_words != Some(trellis.elem_count())
        || input.elem_count() != layout.k
        || suh.elem_count() != layout.k
        || svh.elem_count() != layout.n
        || trellis.dtype() != DType::U32
        || suh.dtype() != DType::F16
        || svh.dtype() != DType::F16
    {
        return Ok(None);
    }
    let input16 = input.to_dtype(DType::F16)?.contiguous()?;
    let (ts, tl) = trellis.storage_and_layout();
    let (xs, xl) = input16.storage_and_layout();
    let (ss, sl) = suh.storage_and_layout();
    let (vs, vl) = svh.storage_and_layout();
    if ![tl, xl, sl, vl]
        .iter()
        .all(|l| l.is_contiguous() && l.start_offset() == 0)
    {
        return Ok(None);
    }
    let (Storage::Cuda(t), Storage::Cuda(x), Storage::Cuda(s), Storage::Cuda(v)) =
        (&*ts, &*xs, &*ss, &*vs)
    else {
        return Ok(None);
    };
    if [t, x, s, v]
        .iter()
        .any(|storage| storage.device.id() != dev.id())
    {
        return Ok(None);
    }
    let t = t.as_cuda_slice::<u32>()?;
    let x = x.as_cuda_slice::<f16>()?;
    let s = s.as_cuda_slice::<f16>()?;
    let v = v.as_cuda_slice::<f16>()?;
    let half_output = input.dtype() == DType::F16;
    let splits = requested.min(layout.k / 128);
    let entry = match (half_output, splits > 1) {
        (true, false) => "exllama_upstream_fp32_gemv4_f16",
        (false, false) => "exllama_upstream_fp32_gemv4_f32",
        (true, true) => "exllama_upstream_fp32_gemv4_split_f16",
        (false, true) => "exllama_upstream_fp32_gemv4_split_f32",
    };
    let kernel = dev.get_or_load_custom_func(entry, "exllama_upstream_fp32_gemv4", PTX)?;
    let (k, n, split_arg) = (layout.k as i32, layout.n as i32, splits as i32);
    let chunks = (layout.k / 128).div_ceil(splits);
    let config = LaunchConfig {
        grid_dim: ((layout.n / 128 * splits) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: (chunks * 512 + 1024) as u32,
    };
    // Production keeps one zeroed counter/partial buffer per launch. The
    // test-only caller may supply a stream-affine buffer; zeroing before every
    // launch prevents stale data after prior successful work. CUDA failures
    // and cancellation still need an explicit production recovery policy.
    let mut owned;
    let mut workspace = if splits > 1 {
        let words = 8192 + splits * layout.n;
        match reused {
            Some(ws) => {
                if ws.len() < words || !std::sync::Arc::ptr_eq(ws.stream(), &dev.cuda_stream()) {
                    return Err(Error::Msg(
                        "reused GEMV workspace has wrong stream or capacity".into(),
                    ));
                }
                dev.cuda_stream()
                    .memset_zeros(ws)
                    .map_err(|e| Error::Cuda(Box::new(e)))?;
                Some(ws)
            }
            None => {
                owned = dev.alloc_zeros::<u32>(words)?;
                Some(&mut owned)
            }
        }
    } else {
        None
    };
    if half_output {
        // SAFETY: the kernel writes all n output elements and all input sizes
        // and launch dimensions were checked above.
        let mut output = unsafe { dev.alloc::<f16>(layout.n)? };
        let mut args = kernel.builder();
        args.arg(x).arg(t).arg(&mut output).arg(s).arg(v);
        if let Some(ws) = workspace.as_deref_mut() {
            args.arg(ws);
        }
        args.arg(&k).arg(&n);
        if splits > 1 {
            args.arg(&split_arg);
        }
        unsafe {
            args.launch(config).map_err(|e| Error::Cuda(Box::new(e)))?;
        }
        Ok(Some(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
            (layout.n,),
            BackpropOp::none(),
            false,
        )))
    } else {
        // SAFETY: same checked geometry as the FP16-output branch.
        let mut output = unsafe { dev.alloc::<f32>(layout.n)? };
        let mut args = kernel.builder();
        args.arg(x).arg(t).arg(&mut output).arg(s).arg(v);
        if let Some(ws) = workspace.as_deref_mut() {
            args.arg(ws);
        }
        args.arg(&k).arg(&n);
        if splits > 1 {
            args.arg(&split_arg);
        }
        unsafe {
            args.launch(config).map_err(|e| Error::Cuda(Box::new(e)))?;
        }
        Ok(Some(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(output, dev.clone())),
            (layout.n,),
            BackpropOp::none(),
            false,
        )))
    }
}
