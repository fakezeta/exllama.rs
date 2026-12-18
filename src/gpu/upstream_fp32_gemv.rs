//! Opt-in, single-row 4-bpw mul1 upstream FP32 GEMV import rehearsal.
//! See third_party/exllamav3/README.md for provenance and restrictions.
use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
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
    let Device::Cuda(dev) = input.device() else {
        return Ok(None);
    };
    if codebook != 2
        || layout.k_half
        || layout.k_bits_int != 4
        || layout.words_per_tile != 64
        || !(128..=8192).contains(&layout.k)
        || !layout.k.is_multiple_of(128)
        || layout.n < 128
        || !layout.n.is_multiple_of(128)
        || layout.n > i32::MAX as usize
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
    let entry = if half_output {
        "exllama_upstream_fp32_gemv4_f16"
    } else {
        "exllama_upstream_fp32_gemv4_f32"
    };
    let kernel = dev.get_or_load_custom_func(entry, "exllama_upstream_fp32_gemv4", PTX)?;
    let (k, n) = (layout.k as i32, layout.n as i32);
    let config = LaunchConfig {
        grid_dim: ((layout.n / 128) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: (layout.k * 4 + 1024) as u32,
    };
    if half_output {
        // SAFETY: the kernel writes all n output elements and all input sizes
        // and launch dimensions were checked above.
        let mut output = unsafe { dev.alloc::<f16>(layout.n)? };
        let mut args = kernel.builder();
        args.arg(x)
            .arg(t)
            .arg(&mut output)
            .arg(s)
            .arg(v)
            .arg(&k)
            .arg(&n);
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
        args.arg(x)
            .arg(t)
            .arg(&mut output)
            .arg(s)
            .arg(v)
            .arg(&k)
            .arg(&n);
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
