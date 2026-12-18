//! Test-only two-matrix upstream FP32 GEMV experiment. Never used by serving.
use crate::exl3::PackedLayout;
use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::op::BackpropOp;
use candle_core::{CudaStorage, DType, Device, Error, Result, Storage, Tensor};
use half::f16;

const PTX: &str = include_str!("../exl3_fp32_gemv4_pair.ptx");

#[allow(clippy::too_many_arguments)]
pub(crate) fn pair(
    input: &Tensor,
    t0: &Tensor,
    t1: &Tensor,
    su0: &Tensor,
    su1: &Tensor,
    sv0: &Tensor,
    sv1: &Tensor,
    layout: PackedLayout,
    layout1: PackedLayout,
    codebook0: usize,
    codebook1: usize,
    split: usize,
) -> Result<Option<(Tensor, Tensor)>> {
    let Device::Cuda(dev) = input.device() else {
        return Ok(None);
    };
    if codebook0 != 2
        || codebook1 != 2
        || (
            layout.k,
            layout.n,
            layout.tiles_k,
            layout.tiles_n,
            layout.words_per_tile,
            layout.k_bits_int,
            layout.k_half,
        ) != (
            layout1.k,
            layout1.n,
            layout1.tiles_k,
            layout1.tiles_n,
            layout1.words_per_tile,
            layout1.k_bits_int,
            layout1.k_half,
        )
        || !(1..=16).contains(&split)
        || layout.k_half
        || layout.k_bits_int != 4
        || layout.words_per_tile != 64
        || !(128..=8192).contains(&layout.k)
        || !layout.k.is_multiple_of(128)
        || layout.n < 128
        || layout.n > 128 * 4096
        || !layout.n.is_multiple_of(128)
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
    let words = layout.tiles_k * layout.tiles_n * 32;
    if t0.dtype() != DType::U32
        || t1.dtype() != DType::U32
        || t0.elem_count() != words
        || t1.elem_count() != words
        || input.elem_count() != layout.k
        || [su0, su1]
            .iter()
            .any(|t| t.dtype() != DType::F16 || t.elem_count() != layout.k)
        || [sv0, sv1]
            .iter()
            .any(|t| t.dtype() != DType::F16 || t.elem_count() != layout.n)
    {
        return Ok(None);
    }
    let x = input.to_dtype(DType::F16)?.contiguous()?;
    let (a, al) = x.storage_and_layout();
    let (b0, b0l) = t0.storage_and_layout();
    let (b1, b1l) = t1.storage_and_layout();
    let (u0, u0l) = su0.storage_and_layout();
    let (u1, u1l) = su1.storage_and_layout();
    let (v0, v0l) = sv0.storage_and_layout();
    let (v1, v1l) = sv1.storage_and_layout();
    if [al, b0l, b1l, u0l, u1l, v0l, v1l]
        .iter()
        .any(|l| !l.is_contiguous() || l.start_offset() != 0)
    {
        return Ok(None);
    }
    let (
        Storage::Cuda(a),
        Storage::Cuda(b0),
        Storage::Cuda(b1),
        Storage::Cuda(u0),
        Storage::Cuda(u1),
        Storage::Cuda(v0),
        Storage::Cuda(v1),
    ) = (&*a, &*b0, &*b1, &*u0, &*u1, &*v0, &*v1)
    else {
        return Ok(None);
    };
    if [a, b0, b1, u0, u1, v0, v1]
        .iter()
        .any(|s| s.device.id() != dev.id())
    {
        return Ok(None);
    }
    let (a, b0, b1, u0, u1, v0, v1) = (
        a.as_cuda_slice::<f16>()?,
        b0.as_cuda_slice::<u32>()?,
        b1.as_cuda_slice::<u32>()?,
        u0.as_cuda_slice::<f16>()?,
        u1.as_cuda_slice::<f16>()?,
        v0.as_cuda_slice::<f16>()?,
        v1.as_cuda_slice::<f16>()?,
    );
    let splits = split.min(layout.k / 128);
    let entry = if input.dtype() == DType::F16 {
        "exllama_upstream_fp32_gemv4_pair_f16"
    } else {
        "exllama_upstream_fp32_gemv4_pair_f32"
    };
    let kernel = dev.get_or_load_custom_func(entry, "exllama_upstream_fp32_gemv4_pair", PTX)?;
    let config = LaunchConfig {
        grid_dim: ((2 * layout.n / 128 * splits) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: ((layout.k / 128).div_ceil(splits) * 512 + 1024) as u32,
    };
    let mut ws = dev.alloc_zeros::<u32>(if splits > 1 {
        8192 + splits * 2 * layout.n
    } else {
        1
    })?;
    let (k, n, s) = (layout.k as i32, layout.n as i32, splits as i32);
    macro_rules! launch {
        ($ty:ty) => {{
            // SAFETY: geometry, storage sizes and devices checked above; each
            // output and workspace is independently owned until stream retirement.
            let mut c0 = unsafe { dev.alloc::<$ty>(layout.n)? };
            let mut c1 = unsafe { dev.alloc::<$ty>(layout.n)? };
            let mut args = kernel.builder();
            args.arg(a)
                .arg(b0)
                .arg(b1)
                .arg(&mut c0)
                .arg(&mut c1)
                .arg(u0)
                .arg(u1)
                .arg(v0)
                .arg(v1)
                .arg(&mut ws)
                .arg(&k)
                .arg(&n)
                .arg(&s);
            unsafe {
                args.launch(config).map_err(|e| Error::Cuda(Box::new(e)))?;
            }
            let tensor = |slice| {
                Tensor::from_storage(
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, dev.clone())),
                    (layout.n,),
                    BackpropOp::none(),
                    false,
                )
            };
            Ok(Some((tensor(c0), tensor(c1))))
        }};
    }
    if input.dtype() == DType::F16 {
        launch!(f16)
    } else {
        launch!(f32)
    }
}
