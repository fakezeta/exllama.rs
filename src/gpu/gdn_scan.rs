//! Candle adapter for upstream's register-resident 128x128 GDN scan.

use candle_core::cuda_backend::cudarc::driver::{
    CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::CudaDType;
use candle_core::cuda_backend::DeviceId;
use candle_core::op::BackpropOp;
use candle_core::{
    CudaDevice, CudaStorage, DType, Device, Error, Result, Storage, StorageRef, Tensor,
};
use half::{bf16, f16};
use std::sync::Arc;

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

/// Persistent per-device FP16 recurrent slot arena. Decoder leases borrow
/// slots instead of stacking/copying full state matrices each batch.
pub(super) struct Arena {
    pool: Tensor,
    next: std::sync::atomic::AtomicUsize,
}

#[cfg(feature = "gpu-cuda")]
static ARENAS: std::sync::Mutex<Vec<((DeviceId, usize), Arc<Arena>)>> =
    std::sync::Mutex::new(Vec::new());

pub(super) fn arena(dev: &Device, nvh: usize) -> Arc<Arena> {
    let Device::Cuda(dev) = dev else {
        unreachable!("arena requires CUDA")
    };
    let key = (dev.id(), nvh);
    let mut guard = ARENAS.lock().unwrap();
    if let Some((_, arena)) = guard.iter().find(|(k, _)| *k == key) {
        return arena.clone();
    }
    let pool = Tensor::zeros((64, nvh, 128, 128), DType::F16, &Device::Cuda(dev.clone())).unwrap();
    let arena = Arc::new(Arena {
        pool,
        next: std::sync::atomic::AtomicUsize::new(0),
    });
    guard.push((key, arena.clone()));
    arena
}

impl Arena {
    /// A stable slot for one decoder lease; falls back to None when full.
    pub(super) fn take_slot(&self) -> Option<usize> {
        let i = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (i < 64).then_some(i)
    }

    pub(super) fn pool(&self) -> &Tensor {
        &self.pool
    }

    pub(super) fn slot(&self, row: usize) -> Tensor {
        self.pool.get(row).unwrap().squeeze(0).unwrap()
    }
}

/// All requests have one token, but their FP16 recurrent buffers occupy
/// distinct decoder leases. Batch the small inputs and launch once with a
/// device pointer table rather than gathering or copying full state matrices.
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
    let (decays, keys, deltas) = (
        storage(decays, dev, steps * nvh, "decays")?,
        storage(keys, dev, steps * nvh * 128, "keys")?,
        storage(deltas, dev, steps * nvh * 128, "deltas")?,
    );
    let f = dev.get_or_load_custom_func("exllama_gdn_half_replay", NAME, PTX)?;
    state.inplace_op1(&GraphWrite(
        |dst: &mut CudaStorage, _: &candle_core::Layout| {
            let state = dst.as_cuda_slice_mut::<f16>()?;
            let (nkh_arg, nvh_arg, steps_arg) = (1i32, nvh as i32, steps as i32);
            let mut args = f.builder();
            args.arg(slice::<f32>(&*decays)?)
                .arg(slice::<f32>(&*keys)?)
                .arg(slice::<f32>(&*deltas)?)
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
