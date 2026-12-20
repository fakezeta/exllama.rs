//! Candle adapter for upstream's register-resident 128x128 GDN scan.

use candle_core::cuda_backend::cudarc::driver::{
    CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::CudaDType;
use candle_core::op::BackpropOp;
use candle_core::{
    CudaDevice, CudaStorage, DType, Device, Error, Result, Storage, StorageRef, Tensor,
};
use half::{bf16, f16};

const NAME: &str = "exllama_gdn_half_128";
const BATCH: &str = "exllama_gdn_half_batch";
const PTX: &str = include_str!("../gdn_half.ptx");

fn storage<'a>(t: &'a Tensor, dev: &CudaDevice, len: usize, what: &str) -> Result<StorageRef<'a>> {
    let (storage, layout) = t.storage_and_layout();
    if t.elem_count() != len
        || !layout.is_contiguous()
        || !matches!(&*storage, Storage::Cuda(s) if s.device.id() == dev.id())
    {
        eprintln!(
            "gdn storage fail [{what}]: dtype={:?} count={} want={} contig={} off={}",
            t.dtype(),
            t.elem_count(),
            len,
            layout.is_contiguous(),
            layout.start_offset()
        );
        candle_core::bail!("invalid CUDA GDN tensor layout, shape or device");
    }
    Ok(storage)
}

fn slice<T: CudaDType>(
    s: &Storage,
) -> Result<&candle_core::cuda_backend::cudarc::driver::CudaSlice<T>> {
    match s {
        Storage::Cuda(s) => s.as_cuda_slice::<T>(),
        _ => candle_core::bail!("GDN scan requires CUDA tensors"),
    }
}

/// Single-token BF16 convolution over the server's row-major ring.
pub(super) fn conv_step(
    // fp16/bf16 conv window
    ring: &Tensor,
    x: &Tensor,
    weight: &Tensor,
    pos: usize,
) -> Result<Option<(Tensor, Tensor)>> {
    let Device::Cuda(dev) = ring.device() else {
        return Ok(None);
    };
    let (hist, dim) = ring.dims2()?;
    if hist == 0
        || pos >= hist
        || dim == 0
        || dim > i32::MAX as usize
        || hist >= i32::MAX as usize
        || !dev
            .cuda_stream()
            .context()
            .compute_capability()
            .is_ok_and(|(m, _)| m >= 8)
    {
        return Ok(None);
    }
    let Ok(f) = dev.get_or_load_custom_func("exllama_gdn_bf16_conv", NAME, PTX) else {
        return Ok(None);
    };
    let x = x.to_dtype(DType::BF16)?;
    let weight = weight.to_dtype(DType::BF16)?;
    let ring = ring.contiguous()?;
    let ring = storage(&ring, dev, hist * dim, "ring")
        .map_err(|e| candle_core::Error::Msg(format!("conv ring: {e}")))?;
    let x = x.contiguous()?;
    let x =
        storage(&x, dev, dim, "x").map_err(|e| candle_core::Error::Msg(format!("conv x: {e}")))?;
    let weight = storage(&weight, dev, weight.elem_count(), "weight")?;
    // SAFETY: each channel thread initializes its entire history and output.
    let mut next = unsafe { dev.alloc::<bf16>(hist * dim)? };
    let mut out = unsafe { dev.alloc::<bf16>(dim)? };
    let (dim_arg, hist_arg, pos_arg) = (dim as i32, hist as i32, pos as i32);
    let mut args = f.builder();
    args.arg(slice::<bf16>(&*ring)?)
        .arg(slice::<bf16>(&*x)?)
        .arg(slice::<bf16>(&*weight)?)
        .arg(&mut next)
        .arg(&mut out)
        .arg(&dim_arg)
        .arg(&hist_arg)
        .arg(&pos_arg);
    // SAFETY: validated CUDA buffers match the kernel dimensions and dtype.
    unsafe {
        args.launch(LaunchConfig {
            grid_dim: (dim.div_ceil(128) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        })
        .map_err(|e| Error::Cuda(Box::new(e)))?;
    }
    let wrap = |slice, shape: candle_core::Shape| {
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, dev.clone())),
            shape,
            BackpropOp::none(),
            false,
        )
    };
    Ok(Some((
        wrap(next, (hist, dim).into()),
        wrap(out, (dim,).into()),
    )))
}

fn supported_layout(dev: &CudaDevice, nkh: usize, nvh: usize, kd: usize, vd: usize) -> bool {
    kd == 128
        && vd == 128
        && (1..=32).contains(&nkh)
        && (1..=64).contains(&nvh)
        && nvh.is_multiple_of(nkh)
        && dev
            .cuda_stream()
            .context()
            .compute_capability()
            .is_ok_and(|(m, _)| m >= 8)
}

/// Resolve the kernel before any of the lanes has advanced its convolution ring.
pub(super) fn batch_supported(
    device: &Device,
    nkh: usize,
    nvh: usize,
    kd: usize,
    vd: usize,
) -> bool {
    let Device::Cuda(dev) = device else {
        return false;
    };
    supported_layout(dev, nkh, nvh, kd, vd) && dev.get_or_load_custom_func(BATCH, NAME, PTX).is_ok()
}

/// Batched scan over a caller-owned, per-layer packed state pool.
pub(super) fn scan_batch(
    pool: &Tensor,
    slots: &[i32],
    qkv: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    nkh: usize,
    nvh: usize,
) -> Result<Tensor> {
    let Device::Cuda(dev) = qkv.device() else {
        candle_core::bail!("GDN batch requires CUDA")
    };
    let rows = slots.len();
    if !(2..=64).contains(&rows)
        || !supported_layout(dev, nkh, nvh, 128, 128)
        || pool.dims().len() != 4
        || pool.dims()[1] != nvh
        || pool.dims()[2] != 128
        || pool.dims()[3] != 128
        || pool.dims()[0] < rows
        || pool.layout().start_offset() != 0
        || slots
            .iter()
            .any(|&slot| slot < 0 || slot as usize >= pool.dims()[0])
        || slots
            .iter()
            .enumerate()
            .any(|(i, slot)| slots[..i].contains(slot))
    {
        candle_core::bail!("invalid compact GDN batch geometry");
    }
    let count = nvh * 128 * 128;
    let width = (2 * nkh + nvh) * 128;
    let qkv = qkv.to_dtype(DType::BF16)?;
    let g = g.to_dtype(DType::F32)?;
    let beta = beta.to_dtype(DType::BF16)?;
    let (qkv, g, beta) = (
        storage(&qkv, dev, rows * width, "qkv")
            .map_err(|e| candle_core::Error::Msg(format!("batch qkv: {e}")))?,
        storage(&g, dev, rows * nvh, "g")
            .map_err(|e| candle_core::Error::Msg(format!("batch g: {e}")))?,
        storage(&beta, dev, rows * nvh, "beta")
            .map_err(|e| candle_core::Error::Msg(format!("batch beta: {e}")))?,
    );
    let pool = storage(pool, dev, pool.elem_count(), "pool")
        .map_err(|e| candle_core::Error::Msg(format!("batch pool: {e}")))?;
    let mut out = unsafe { dev.alloc::<bf16>(rows * nvh * 128)? };
    let stream = dev.cuda_stream();
    let f = dev.get_or_load_custom_func(BATCH, NAME, PTX)?;
    {
        let slot_tensor = stream
            .clone_htod(slots)
            .map_err(|e| Error::Cuda(Box::new(e)))?;
        let (nkh, heads) = (nkh as i32, nvh as i32);
        let mut args = f.builder();
        args.arg(slice::<bf16>(&*qkv)?)
            .arg(slice::<f32>(&*g)?)
            .arg(slice::<bf16>(&*beta)?)
            .arg(slice::<f16>(&*pool)?)
            .arg(&slot_tensor)
            .arg(&mut out)
            .arg(&nkh)
            .arg(&heads);
        // SAFETY: one block row per slot; the pool and slots stay live and the
        // output is a fresh allocation with the full head extent.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (rows as u32, nvh as u32, 4),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            })
            .map_err(|e| Error::Cuda(Box::new(e)))?;
        }
    }
    Ok(wrap_bf16(out, dev, (rows, nvh, 128)).to_dtype(DType::F32)?)
}

/// In-place fused accepted-prefix replay. `decays` is (steps, nvh),
/// `keys` (steps, nvh, 128) and `deltas` (steps, nvh, 128); the state is
/// (nvh, 128, 128) FP16 and is updated with one FP32 register rounding.
pub(super) fn replay(
    state: &Tensor,
    decays: &Tensor,
    keys: &Tensor,
    deltas: &Tensor,
    steps: usize,
) -> Result<()> {
    let Device::Cuda(dev) = state.device() else {
        candle_core::bail!("replay requires CUDA")
    };
    let nvh = state.dims()[0];
    if !supported_layout(dev, 1, nvh, 128, 128) || steps == 0 || nvh == 0 || nvh > 64 {
        candle_core::bail!("invalid compact GDN replay geometry");
    }
    let (decay_offset, key_offset, delta_offset) = (
        decays.layout().start_offset(),
        keys.layout().start_offset(),
        deltas.layout().start_offset(),
    );
    let (decays, keys, deltas) = (
        storage(decays, dev, steps * nvh, "decays")?,
        storage(keys, dev, steps * nvh * 128, "keys")?,
        storage(deltas, dev, steps * nvh * 128, "deltas")?,
    );
    let decay_data = slice::<f32>(&decays)?;
    let key_data = slice::<f32>(&keys)?;
    let delta_data = slice::<f32>(&deltas)?;
    let decay_end = decay_offset
        .checked_add(steps * nvh)
        .ok_or_else(|| Error::Msg("replay decay offset overflow".into()))?;
    let key_end = key_offset
        .checked_add(steps * nvh * 128)
        .ok_or_else(|| Error::Msg("replay key offset overflow".into()))?;
    let delta_end = delta_offset
        .checked_add(steps * nvh * 128)
        .ok_or_else(|| Error::Msg("replay delta offset overflow".into()))?;
    if decay_end > decay_data.len() || key_end > key_data.len() || delta_end > delta_data.len() {
        candle_core::bail!("GDN replay input view exceeds storage");
    }
    let decay_view = decay_data.slice(decay_offset..decay_end);
    let key_view = key_data.slice(key_offset..key_end);
    let delta_view = delta_data.slice(delta_offset..delta_end);
    let f = dev.get_or_load_custom_func("exllama_gdn_half_replay", NAME, PTX)?;
    state.inplace_op1(&GraphWrite(
        |dst: &mut CudaStorage, _: &candle_core::Layout| {
            let state = dst.as_cuda_slice_mut::<f16>()?;
            let (nkh_arg, nvh_arg, steps_arg) = (1i32, nvh as i32, steps as i32);
            let mut args = f.builder();
            args.arg(&decay_view)
                .arg(&key_view)
                .arg(&delta_view)
                .arg(state)
                .arg(&nkh_arg)
                .arg(&nvh_arg)
                .arg(&steps_arg);
            // SAFETY: each thread owns its state slice across all updates and
            // writes it back once, matching the upstream replay rounding.
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim: (1, nvh as u32, 4),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| Error::Cuda(Box::new(e)))?;
            }
            Ok(())
        },
    ))?;
    Ok(())
}

/// Check both graph entry points before warmup can modify a request.
pub(super) fn graph_supported(
    device: &Device,
    nkh: usize,
    nvh: usize,
    kd: usize,
    vd: usize,
) -> bool {
    let Device::Cuda(dev) = device else {
        return false;
    };
    kd == 128
        && vd == 128
        && (1..=32).contains(&nkh)
        && (1..=64).contains(&nvh)
        && nvh.is_multiple_of(nkh)
        && dev
            .cuda_stream()
            .context()
            .compute_capability()
            .is_ok_and(|(m, _)| m >= 8)
        && ["exllama_gdn_bf16_conv_graph", "exllama_gdn_half_graph"]
            .iter()
            .all(|name| dev.get_or_load_custom_func(name, NAME, PTX).is_ok())
}

// A unary in-place op obtains Candle's exclusive destination storage guard.
// Its closure borrows the distinct read inputs and produces one small output.
struct GraphWrite<F>(F);

impl<F> candle_core::InplaceOp1 for GraphWrite<F>
where
    F: Fn(&mut CudaStorage, &candle_core::Layout) -> Result<()>,
{
    fn name(&self) -> &'static str {
        "compact-gdn-graph-write"
    }

    fn cpu_fwd(&self, _: &mut candle_core::CpuStorage, _: &candle_core::Layout) -> Result<()> {
        candle_core::bail!("compact GDN graph requires CUDA")
    }

    fn cuda_fwd(&self, dst: &mut CudaStorage, layout: &candle_core::Layout) -> Result<()> {
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            candle_core::bail!("compact GDN graph requires contiguous destination storage")
        }
        (self.0)(dst, layout)
    }
}

fn wrap_bf16(
    out: candle_core::cuda_backend::cudarc::driver::CudaSlice<bf16>,
    dev: &CudaDevice,
    shape: impl Into<candle_core::Shape>,
) -> Tensor {
    Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        shape,
        BackpropOp::none(),
        false,
    )
}

pub(super) fn graph_conv(
    ring: &Tensor,
    x: &Tensor,
    weight: &Tensor,
    pos: &Tensor,
) -> Result<Tensor> {
    let (hist, dim) = ring.dims2()?;
    let Device::Cuda(dev) = ring.device() else {
        candle_core::bail!("compact GDN graph requires CUDA")
    };
    if hist == 0 || dim == 0 || dim > i32::MAX as usize || hist >= i32::MAX as usize {
        candle_core::bail!("invalid compact GDN convolution geometry");
    }
    let (x, weight, pos) = (
        storage(x, dev, dim, "x")?,
        storage(weight, dev, weight.elem_count(), "weight")?,
        storage(pos, dev, 1, "pos")?,
    );
    let f = dev.get_or_load_custom_func("exllama_gdn_bf16_conv_graph", NAME, PTX)?;
    let result = std::cell::RefCell::new(None);
    ring.inplace_op1(&GraphWrite(
        |dst: &mut CudaStorage, _: &candle_core::Layout| {
            let ring = dst.as_cuda_slice_mut::<bf16>()?;
            // SAFETY: every channel writes its output before it can be read.
            let mut out = unsafe { dev.alloc::<bf16>(dim)? };
            let (dim_arg, hist_arg) = (dim as i32, hist as i32);
            let mut args = f.builder();
            args.arg(ring)
                .arg(slice::<bf16>(&*x)?)
                .arg(slice::<bf16>(&*weight)?)
                .arg(slice::<u32>(&*pos)?)
                .arg(&mut out)
                .arg(&dim_arg)
                .arg(&hist_arg);
            // SAFETY: validated CUDA buffers match the C ABI, and each thread
            // owns one channel's ring entries and reads before overwriting.
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim: (dim.div_ceil(128) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| Error::Cuda(Box::new(e)))?;
            }
            *result.borrow_mut() = Some(wrap_bf16(out, dev, (dim,)));
            Ok(())
        },
    ))?;
    Ok(result
        .into_inner()
        .expect("CUDA graph convolution returned an output"))
}

pub(super) fn graph_scan(
    state: &Tensor,
    qkv: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    nkh: usize,
    nvh: usize,
) -> Result<Tensor> {
    let Device::Cuda(dev) = state.device() else {
        candle_core::bail!("compact GDN graph requires CUDA")
    };
    if state.dims() != [nvh, 128, 128]
        || !(1..=32).contains(&nkh)
        || !(1..=64).contains(&nvh)
        || !nvh.is_multiple_of(nkh)
    {
        candle_core::bail!("invalid compact GDN graph geometry");
    }
    let (qkv, g, beta) = (
        storage(qkv, dev, (2 * nkh + nvh) * 128, "qkv")?,
        storage(g, dev, nvh, "g")?,
        storage(beta, dev, nvh, "beta")?,
    );
    let f = dev.get_or_load_custom_func("exllama_gdn_half_graph", NAME, PTX)?;
    let result = std::cell::RefCell::new(None);
    state.inplace_op1(&GraphWrite(
        |dst: &mut CudaStorage, _: &candle_core::Layout| {
            let state = dst.as_cuda_slice_mut::<f16>()?;
            // SAFETY: each thread in the output group writes its column.
            let mut out = unsafe { dev.alloc::<bf16>(nvh * 128)? };
            let (nkh, heads) = (nkh as i32, nvh as i32);
            let mut args = f.builder();
            args.arg(slice::<bf16>(&*qkv)?)
                .arg(slice::<f32>(&*g)?)
                .arg(slice::<bf16>(&*beta)?)
                .arg(state)
                .arg(&mut out)
                .arg(&nkh)
                .arg(&heads);
            // SAFETY: dimensions and dtypes match the ABI. Every thread loads
            // and overwrites only its own slice of the persistent FP16 state.
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim: (1, nvh as u32, 4),
                    block_dim: (32, 4, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| Error::Cuda(Box::new(e)))?;
            }
            *result.borrow_mut() = Some(wrap_bf16(out, dev, (nvh, 128)));
            Ok(())
        },
    ))?;
    Ok(result
        .into_inner()
        .expect("CUDA graph scan returned an output"))
}

/// None means to use the portable scan, before any recurrent state is written.
pub(super) fn scan(
    state: &Tensor,
    qkv: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    nkh: usize,
    nvh: usize,
) -> Result<Option<(Tensor, Tensor)>> {
    let Device::Cuda(dev) = state.device() else {
        return Ok(None);
    };
    if state.dims() != [nvh, 128, 128]
        || nkh == 0
        || nvh == 0
        || nvh > 64
        || nkh > 32
        || !nvh.is_multiple_of(nkh)
        || !dev
            .cuda_stream()
            .context()
            .compute_capability()
            .is_ok_and(|(m, _)| m >= 8)
    {
        return Ok(None);
    }
    let Ok(f) = dev.get_or_load_custom_func(NAME, NAME, PTX) else {
        return Ok(None);
    };
    let width = (2 * nkh + nvh) * 128;
    let rows = qkv.elem_count() / width;
    if !(1..=2048).contains(&rows) {
        return Ok(None);
    }
    let qkv = qkv.to_dtype(DType::BF16)?;
    let beta = beta.to_dtype(DType::BF16)?;
    let g = g.to_dtype(DType::F32)?;
    let count = nvh * 128 * 128;
    let qkv = storage(&qkv, dev, rows * width, "qkv")?;
    let g = storage(&g, dev, rows * nvh, "g")?;
    let beta = storage(&beta, dev, rows * nvh, "beta")?;
    let read = storage(state, dev, count, "state")
        .map_err(|e| candle_core::Error::Msg(format!("scan state: {e}")))?;
    // SAFETY: the upstream grid writes all 128 columns for each value head,
    // both in the output and in each row of the next-state buffer.
    let mut next = unsafe { dev.alloc::<f16>(count)? };
    let mut out = unsafe { dev.alloc::<bf16>(rows * nvh * 128)? };
    let (nkh, heads, steps) = (nkh as i32, nvh as i32, rows as i32);
    let mut args = f.builder();
    args.arg(slice::<bf16>(&*qkv)?)
        .arg(slice::<f32>(&*g)?)
        .arg(slice::<bf16>(&*beta)?)
        .arg(slice::<f16>(&*read)?)
        .arg(&mut next)
        .arg(&mut out)
        .arg(&nkh)
        .arg(&heads)
        .arg(&steps);
    // SAFETY: layout, capacity, dtype, device and launch geometry match the C ABI.
    unsafe {
        args.launch(LaunchConfig {
            grid_dim: (1, nvh as u32, 4),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        })
        .map_err(|e| Error::Cuda(Box::new(e)))?;
    }
    let next = Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(next, dev.clone())),
        (nvh, 128, 128),
        BackpropOp::none(),
        false,
    );
    let out = Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        (rows, nvh, 128),
        BackpropOp::none(),
        false,
    )
    .to_dtype(DType::F32)?;
    Ok(Some((next, out)))
}

#[cfg(test)]
#[test]
fn cuda_gdn_bf16_conv_wraps_and_matches_portable() {
    let dev = Device::new_cuda(0).expect("CUDA device required");
    let (hist, dim) = (3, 131);
    let weight = Tensor::full(0.125f32, (dim, hist + 1), &dev).unwrap();
    let mut ring = Tensor::zeros((hist, dim), DType::BF16, &dev).unwrap();
    for i in 0..8 {
        let x = Tensor::from_vec(
            (0..dim)
                .map(|d| (((d + 13 * i) % 31) as f32 - 15.0) / 64.0)
                .collect::<Vec<_>>(),
            (dim,),
            &dev,
        )
        .unwrap();
        let (next, out) = conv_step(&ring, &x, &weight, i % hist)
            .unwrap()
            .expect("CUDA BF16 convolution must load on the validation host");
        let (want_ring, want_out) =
            super::conv_step_bf16_portable(&ring, &x, &weight, i % hist, hist + 1).unwrap();
        let read = |t: &Tensor| {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        assert_eq!(read(&next), read(&want_ring));
        for (a, b) in read(&out).into_iter().zip(read(&want_out)) {
            assert!((a - b).abs() <= 5e-4, "CUDA {a}, portable {b}");
        }
        ring = next;
    }
}

#[cfg(test)]
#[test]
fn cuda_recurrent_slot_batch_matches_solo_and_swapped_slots() {
    let dev = Device::new_cuda(0).expect("CUDA device required");
    let (nkh, nvh) = (2, 4);
    assert!(batch_supported(&dev, nkh, nvh, 128, 128));
    let shape = (nvh, 128, 128);
    let states = [
        Tensor::zeros(shape, DType::F16, &dev).unwrap(),
        Tensor::full(0.0625f32, shape, &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap(),
    ];
    let width = (2 * nkh + nvh) * 128;
    let qkv = [
        Tensor::full(0.125f32, (width,), &dev).unwrap(),
        Tensor::full(-0.25f32, (width,), &dev).unwrap(),
    ];
    let g = [
        Tensor::full(-0.5f32, (nvh,), &dev).unwrap(),
        Tensor::full(-0.125f32, (nvh,), &dev).unwrap(),
    ];
    let beta = [
        Tensor::full(0.5f32, (nvh,), &dev).unwrap(),
        Tensor::full(0.75f32, (nvh,), &dev).unwrap(),
    ];
    let read = |t: &Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let packed_qkv = Tensor::stack(&[&qkv[0], &qkv[1]], 0).unwrap();
    let packed_g = Tensor::stack(&[&g[0], &g[1]], 0).unwrap();
    let packed_beta = Tensor::stack(&[&beta[0], &beta[1]], 0).unwrap();
    let pool = Tensor::stack(&[&states[0], &states[1]], 0).unwrap();
    for slots in [[0, 0], [0, -1], [0, 2]] {
        assert!(scan_batch(
            &pool,
            &slots,
            &packed_qkv,
            &packed_g,
            &packed_beta,
            nkh,
            nvh
        )
        .is_err());
    }
    assert_eq!(read(&pool.get(0).unwrap()), read(&states[0]));
    assert_eq!(read(&pool.get(1).unwrap()), read(&states[1]));
    for order in [[0, 1], [1, 0]] {
        let pack = |t: &[Tensor; 2]| Tensor::stack(&[&t[order[0]], &t[order[1]]], 0).unwrap();
        let pool = Tensor::stack(&[&states[order[0]], &states[order[1]]], 0).unwrap();
        let slots = [0, 1];
        let out = scan_batch(
            &pool,
            &slots,
            &pack(&qkv),
            &pack(&g),
            &pack(&beta),
            nkh,
            nvh,
        )
        .unwrap();
        for (row, lane) in order.into_iter().enumerate() {
            let (expected_state, expected_out) =
                scan(&states[lane], &qkv[lane], &g[lane], &beta[lane], nkh, nvh)
                    .unwrap()
                    .unwrap();
            assert_eq!(read(&pool.get(row).unwrap()), read(&expected_state));
            assert_eq!(read(&out.get(row).unwrap()), read(&expected_out));
        }
    }
}

#[cfg(test)]
#[test]
fn cuda_replay_matches_candle_prefix_loop() {
    let dev = Device::new_cuda(0).expect("CUDA device required");
    let (nkh, nvh, dim, steps) = (2, 4, 128, 3);
    let mut state = Tensor::full(0.03125f32, (nvh, dim, dim), &dev)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let mut decays = Vec::new();
    let mut keys = Vec::new();
    let mut deltas = Vec::new();
    for u in 0..steps {
        decays.push(Tensor::full(0.9f32 - u as f32 * 0.1, (nvh,), &dev).unwrap());
        keys.push(
            Tensor::from_vec(
                (0..nvh * dim)
                    .map(|i| ((i * 7 + u) % 13) as f32 / 32.0 - 0.2)
                    .collect::<Vec<_>>(),
                (nvh, dim),
                &dev,
            )
            .unwrap(),
        );
        deltas.push(
            Tensor::from_vec(
                (0..nvh * dim)
                    .map(|i| ((i * 5 + u) % 11) as f32 / 16.0 - 0.3)
                    .collect::<Vec<_>>(),
                (nvh, dim),
                &dev,
            )
            .unwrap(),
        );
    }
    let decays = Tensor::stack(&decays, 0).unwrap();
    let keys = Tensor::stack(&keys, 0).unwrap();
    let deltas = Tensor::stack(&deltas, 0).unwrap();
    let mut reference = state.to_dtype(DType::F32).unwrap();
    for u in 0..steps {
        let decayed = reference
            .broadcast_mul(
                &decays
                    .get(u)
                    .unwrap()
                    .unsqueeze(1)
                    .unwrap()
                    .unsqueeze(1)
                    .unwrap(),
            )
            .unwrap();
        reference = decayed
            .add(
                &keys
                    .get(u)
                    .unwrap()
                    .unsqueeze(2)
                    .unwrap()
                    .broadcast_mul(&deltas.get(u).unwrap().unsqueeze(1).unwrap())
                    .unwrap(),
            )
            .unwrap();
    }
    replay(&state, &decays, &keys, &deltas, steps).unwrap();
    let read = |t: &Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    for (a, b) in read(&state).into_iter().zip(read(&reference)) {
        assert!((a - b).abs() <= 2e-4, "replay {a} != candle {b}");
    }
}

/// Probe whether the existing scan and portable rollback updates agree for
/// every prefix; this does not produce updates inside the scan kernel.
#[cfg(test)]
#[test]
fn cuda_gdn_scan_prefix_replay_feasibility() {
    let dev = Device::new_cuda(0).expect("CUDA device required");
    let (nkh, nvh, dim, rows) = (2, 4, 128, 4);
    let width = (2 * nkh + nvh) * dim;
    let make = |n: usize, mul: usize, modulus: usize, scale: f32| {
        (0..n)
            .map(|i| ((i * mul % modulus) as f32 - (modulus / 2) as f32) * scale)
            .collect::<Vec<_>>()
    };
    let initial = Tensor::from_vec(
        make(nvh * dim * dim, 23, 127, 0.0007),
        (nvh, dim, dim),
        &dev,
    )
    .unwrap()
    .to_dtype(DType::F16)
    .unwrap();
    let qkv = Tensor::from_vec(make(rows * width, 17, 127, 0.004), (rows, width), &dev)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let g = Tensor::from_vec(
        (0..rows * nvh)
            .map(|i| -0.02 - i as f32 * 0.013)
            .collect::<Vec<_>>(),
        (rows, nvh),
        &dev,
    )
    .unwrap();
    let beta = Tensor::from_vec(
        (0..rows * nvh)
            .map(|i| 0.17 + i as f32 * 0.031)
            .collect::<Vec<_>>(),
        (rows, nvh),
        &dev,
    )
    .unwrap();
    let mut portable = initial.to_dtype(DType::F32).unwrap();
    let mut decays = Vec::new();
    let mut keys = Vec::new();
    let mut deltas = Vec::new();
    let read = |t: &Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let max_diff = |a: &Tensor, b: &Tensor| {
        read(a)
            .into_iter()
            .zip(read(b))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    for i in 0..rows {
        let row = qkv.get(i).unwrap().to_dtype(DType::F32).unwrap();
        let q = row.narrow(0, 0, nkh * dim).unwrap();
        let k = row.narrow(0, nkh * dim, nkh * dim).unwrap();
        let v = row.narrow(0, 2 * nkh * dim, nvh * dim).unwrap();
        let (next, out, update) = super::deltanet_step_with_update(
            &portable,
            &q,
            &k,
            &v,
            &g.get(i).unwrap(),
            &beta.get(i).unwrap(),
            nkh,
            nvh,
            dim,
            dim,
        )
        .unwrap();
        portable = next;
        decays.push(update.decay.reshape((nvh,)).unwrap());
        keys.push(update.key_column.reshape((nvh, dim)).unwrap());
        deltas.push(update.delta_row.reshape((nvh, dim)).unwrap());
        let prefix = i + 1;
        let (scanned, scan_out) = scan(
            &initial,
            &qkv.narrow(0, 0, prefix).unwrap(),
            &g.narrow(0, 0, prefix).unwrap(),
            &beta.narrow(0, 0, prefix).unwrap(),
            nkh,
            nvh,
        )
        .unwrap()
        .expect("scan supported");
        let replayed = initial.copy().unwrap();
        let decay_stack = Tensor::stack(&decays, 0).unwrap();
        let key_stack = Tensor::stack(&keys, 0).unwrap();
        let delta_stack = Tensor::stack(&deltas, 0).unwrap();
        eprintln!(
            "GDN_PREFIX_OFFSETS prefix={prefix} decay={} key={} delta={}",
            decay_stack.layout().start_offset(),
            key_stack.layout().start_offset(),
            delta_stack.layout().start_offset()
        );
        replay(&replayed, &decay_stack, &key_stack, &delta_stack, prefix).unwrap();
        // Every operand may be a contiguous view into a larger allocation.
        let offset_view = |value: &Tensor| {
            let mut shape = value.dims().to_vec();
            shape[0] = 1;
            let padding = Tensor::zeros(shape, DType::F32, &dev).unwrap();
            Tensor::cat(&[padding, value.clone()], 0)
                .unwrap()
                .narrow(0, 1, prefix)
                .unwrap()
        };
        let offset_decays = offset_view(&decay_stack);
        let offset_keys = offset_view(&key_stack);
        let offset_deltas = offset_view(&delta_stack);
        assert!(offset_decays.layout().start_offset() > 0);
        assert!(offset_keys.layout().start_offset() > 0);
        assert!(offset_deltas.layout().start_offset() > 0);
        let offset_replay = initial.copy().unwrap();
        replay(
            &offset_replay,
            &offset_decays,
            &offset_keys,
            &offset_deltas,
            prefix,
        )
        .unwrap();
        assert_eq!(
            max_diff(&offset_replay, &replayed),
            0.0,
            "offset replay prefix {prefix}"
        );
        assert!(
            max_diff(&replayed, &portable) < 0.0002,
            "portable replay prefix {prefix}"
        );
        let state_err = max_diff(&scanned, &portable);
        let replay_err = max_diff(&scanned, &replayed);
        let output_err = max_diff(&scan_out.get(i).unwrap(), &out);
        eprintln!("GDN_PREFIX prefix={prefix} scan_state_vs_portable={state_err:.9} scan_vs_portable_replay={replay_err:.9} output={output_err:.9}");
        assert!(state_err.is_finite() && replay_err.is_finite() && output_err.is_finite());
        assert!(state_err < 0.001 && replay_err < 0.001 && output_err < 0.001);
    }
    eprintln!("GDN_PREFIX_FEASIBILITY_COMPLETE prefixes={rows}");
}

#[cfg(test)]
#[test]
fn cuda_upstream_gdn_scan_matches_portable_recurrence() {
    let dev = Device::new_cuda(0).expect("CUDA device required");
    let (nkh, nvh, dim) = (2, 4, 128);
    let make = |n, stride| {
        Tensor::from_vec(
            (0..n)
                .map(|i| ((i * stride % 31) as f32 - 15.0) / 64.0)
                .collect::<Vec<_>>(),
            (n,),
            &dev,
        )
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap()
    };
    let q = make(nkh * dim, 7);
    let k = make(nkh * dim, 11);
    let v = make(nvh * dim, 13);
    let qkv = Tensor::cat(&[&q, &k, &v], 0).unwrap();
    let (q, k, v) = (
        q.to_dtype(DType::F32).unwrap(),
        k.to_dtype(DType::F32).unwrap(),
        v.to_dtype(DType::F32).unwrap(),
    );
    let g = Tensor::full(-0.2f32, (nvh,), &dev).unwrap();
    let beta = Tensor::full(0.75f32, (nvh,), &dev).unwrap();
    let mut state = Tensor::zeros((nvh, dim, dim), DType::F16, &dev).unwrap();
    for _ in 0..4 {
        let (next, out) = scan(&state, &qkv, &g, &beta, nkh, nvh)
            .unwrap()
            .expect("upstream scan must load on the CUDA validation host");
        let (want, want_out) =
            super::deltanet_step_half(&state, &q, &k, &v, &g, &beta, nkh, nvh, dim, dim).unwrap();
        for (got, expected, tolerance) in [(next.clone(), want, 2e-5), (out, want_out, 2e-4)] {
            let read = |t: Tensor| {
                t.to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            };
            for (a, b) in read(got).into_iter().zip(read(expected)) {
                assert!((a - b).abs() <= tolerance, "upstream {a}, portable {b}");
            }
        }
        state = next;
    }

    let rows = 3;
    let repeat = |t: &Tensor| t.unsqueeze(0).unwrap().repeat((rows, 1)).unwrap();
    let (next, out) = scan(&state, &repeat(&qkv), &repeat(&g), &repeat(&beta), nkh, nvh)
        .unwrap()
        .expect("multi-token upstream scan must load");
    assert_eq!(out.dims(), [rows, nvh, dim]);
    let mut reference = state.to_dtype(DType::F32).unwrap();
    for i in 0..rows {
        let (updated, expected) =
            super::deltanet_step_all(&reference, &q, &k, &v, &g, &beta, nkh, nvh, dim, dim)
                .unwrap();
        let read = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (a, b) in read(out.get(i).unwrap()).into_iter().zip(read(expected)) {
            assert!((a - b).abs() <= 2e-4, "row {i}: upstream {a}, portable {b}");
        }
        reference = updated;
    }
    let read = |t: Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    for (a, b) in read(next).into_iter().zip(read(reference)) {
        assert!(
            (a - b).abs() <= 4e-5,
            "final state: upstream {a}, portable {b}"
        );
    }
}
