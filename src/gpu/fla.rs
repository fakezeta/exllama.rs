//! CUDA Qwen3.5 Gated DeltaNet prefill using upstream's AOT Triton kernels.
//! Candle owns preprocessing, tensors and the CUDA stream; see the vendored
//! FLA README for the pinned sources, launch ABI and precision.

use candle_core::cuda_backend::cudarc::driver::{
    CudaSlice, DevicePtr, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::CudaDType;
use candle_core::op::BackpropOp;
use candle_core::{
    CudaDevice, CudaStorage, DType, Device, Error, Result, Shape, Storage, StorageRef, Tensor,
};
use half::bf16;

pub(super) const KEY_HEADS: usize = 16;
pub(super) const HEAD_DIM: usize = 128;
pub(super) const TILE: usize = 64;
// The server still supplies 32-row chunks, including for the wider 27B layout.
pub(super) const MIN_ROWS: usize = 32;
// Upstream carries the FP32 state between consecutive, tile-aligned slabs.
const SUB_RANGE: usize = 2048;

struct Kernel {
    name: &'static str,
    module: &'static str,
    ptx: &'static str,
    threads: u32,
    shared: u32,
}

pub(super) struct Bundle {
    value_heads: usize,
    solve: Kernel,
    wy: Kernel,
    state: Kernel,
    output: Kernel,
}

// Triton keeps the same entry symbol across specializations. Candle caches
// modules by name, so each layout and stage needs a distinct cache key.
macro_rules! bundle {
    ($heads:literal, $suffix:literal) => {{
        macro_rules! kernel {
            ($stem:literal, $name:literal, $threads:literal, $shared:literal) => {
                Kernel {
                    name: $name,
                    module: concat!("exllama_fla_", stringify!($heads), "_", $stem),
                    ptx: include_str!(concat!(
                        "../../third_party/exllamav3/fla/gdn_",
                        $stem,
                        $suffix,
                        "_sm80.ptx"
                    )),
                    threads: $threads,
                    shared: $shared,
                }
            };
        }
        Bundle {
            value_heads: $heads,
            solve: kernel!(
                "kkt",
                "chunk_gated_delta_rule_fwd_kkt_solve_kernel",
                128,
                3072
            ),
            wy: kernel!("wy", "recompute_w_u_fwd_kernel", 128, 24576),
            state: kernel!(
                "state",
                "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
                64,
                41220
            ),
            output: kernel!("output", "chunk_fwd_kernel_o", 128, 24576),
        }
    }};
}

static HV16: Bundle = bundle!(16, "_hv16");
static HV32: Bundle = bundle!(32, "");
static HV48: Bundle = bundle!(48, "_hv48");
static HV64: Bundle = bundle!(64, "_hv64");

pub(super) fn bundle_for_layout(dims: (usize, usize, usize, usize)) -> Option<&'static Bundle> {
    match dims {
        (KEY_HEADS, 16, HEAD_DIM, HEAD_DIM) => Some(&HV16),
        (KEY_HEADS, 32, HEAD_DIM, HEAD_DIM) => Some(&HV32),
        (KEY_HEADS, 48, HEAD_DIM, HEAD_DIM) => Some(&HV48),
        (KEY_HEADS, 64, HEAD_DIM, HEAD_DIM) => Some(&HV64),
        _ => None,
    }
}

// Pre-load only the matching modules. A CUDA driver that can't JIT this PTX
// keeps the recurrence without having modified state.
pub(super) fn select(
    device: &Device,
    dims: (usize, usize, usize, usize),
) -> Option<&'static Bundle> {
    if std::env::var_os("EXLLAMA_FLASH_LINEAR_ATTN").is_some_and(|v| v == "0") {
        return None;
    }
    let Device::Cuda(dev) = device else {
        return None;
    };
    let bundle = bundle_for_layout(dims)?;
    if !dev
        .cuda_stream()
        .context()
        .compute_capability()
        .is_ok_and(|(m, _)| m >= 8)
    {
        return None;
    }
    for kernel in [&bundle.solve, &bundle.wy, &bundle.state, &bundle.output] {
        if let Err(e) = dev.get_or_load_custom_func(kernel.name, kernel.module, kernel.ptx) {
            eprintln!("[gpu] Flash Linear Attention unavailable: {e}; using recurrence");
            return None;
        }
    }
    Some(bundle)
}

macro_rules! launch {
    ($dev:expr, $kernel:expr, $grid:expr; $($arg:expr),+ $(,)?) => {{
        let kernel = $kernel;
        let f = $dev.get_or_load_custom_func(kernel.name, kernel.module, kernel.ptx)?;
        let mut args = f.builder();
        // Both scratch parameters in Triton 3.9's ABI are zero-sized.
        let null = 0u64;
        $(args.arg($arg);)+
        args.arg(&null).arg(&null);
        // SAFETY: scan/solve validate shapes, dtypes, devices and input alignment.
        // The freshly allocated outputs are sized for the selected specialization.
        // Each grid below matches the upstream launch and T masks the partial tile.
        unsafe {
            args.launch(LaunchConfig { grid_dim: $grid, block_dim: (kernel.threads, 1, 1),
                                      shared_mem_bytes: kernel.shared })
                .map_err(|e| Error::Cuda(Box::new(e)))?;
        }
    }};
}

fn storage<'a>(t: &'a Tensor, dev: &CudaDevice, shape: impl Into<Shape>) -> Result<StorageRef<'a>> {
    let (storage, layout) = t.storage_and_layout();
    if t.shape() != &shape.into()
        || !layout.is_contiguous()
        || layout.start_offset() != 0
        || !matches!(&*storage, Storage::Cuda(s) if s.device.id() == dev.id())
    {
        candle_core::bail!("invalid FLA tensor shape, layout or device: {t:?}")
    }
    Ok(storage)
}

fn input<'a, T: CudaDType + candle_core::cuda_backend::cudarc::driver::DeviceRepr>(
    storage: &'a Storage,
    dev: &CudaDevice,
) -> Result<&'a CudaSlice<T>> {
    let Storage::Cuda(s) = storage else {
        candle_core::bail!("FLA requires CUDA tensors")
    };
    let slice = s.as_cuda_slice::<T>()?;
    if !slice.device_ptr(&dev.cuda_stream()).0.is_multiple_of(16) {
        candle_core::bail!("FLA requires 16-byte aligned inputs")
    }
    Ok(slice)
}

fn tensor<T: CudaDType>(slice: CudaSlice<T>, dev: &CudaDevice, shape: impl Into<Shape>) -> Tensor {
    Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, dev.clone())),
        shape,
        BackpropOp::none(),
        false,
    )
}

fn solve(
    bundle: &Bundle,
    dev: &CudaDevice,
    k: &CudaSlice<bf16>,
    g: &CudaSlice<f32>,
    beta: &CudaSlice<bf16>,
    rows: usize,
) -> Result<CudaSlice<bf16>> {
    // The triangular solve doesn't write blocks above the diagonal.
    let mut a = dev.alloc_zeros::<bf16>(rows * bundle.value_heads * TILE)?;
    let t = rows as i32;
    launch!(dev, &bundle.solve, (rows.div_ceil(TILE) as u32, bundle.value_heads as u32, 1);
            k, g, beta, &mut a, &t);
    Ok(a)
}

#[cfg(test)]
pub(super) fn solve_for_test(
    bundle: &Bundle,
    k: &Tensor,
    g: &Tensor,
    beta: &Tensor,
) -> Result<Tensor> {
    let Device::Cuda(dev) = k.device() else {
        candle_core::bail!("FLA requires CUDA")
    };
    let n = k.dim(0)?;
    check_rows(n)?;
    let (k, g, beta) = (
        storage(k, dev, (n, KEY_HEADS, HEAD_DIM))?,
        storage(g, dev, (n, bundle.value_heads))?,
        storage(beta, dev, (n, bundle.value_heads))?,
    );
    let a = solve(
        bundle,
        dev,
        input(&k, dev)?,
        input(&g, dev)?,
        input(&beta, dev)?,
        n,
    )?;
    Ok(tensor(a, dev, (n, bundle.value_heads, TILE)))
}

fn check_rows(n: usize) -> Result<()> {
    if n == 0 || n > SUB_RANGE {
        candle_core::bail!("FLA slab length {n} is out of range")
    }
    Ok(())
}

fn scan(
    bundle: &Bundle,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let Device::Cuda(dev) = q.device() else {
        candle_core::bail!("FLA requires CUDA")
    };
    let n = q.dim(0)?;
    check_rows(n)?;
    let tiles = n.div_ceil(TILE) as u32;
    let nv = bundle.value_heads;
    let heads = nv as u32;
    let qk_shape = (n, KEY_HEADS, HEAD_DIM);
    let v_shape = (n, nv, HEAD_DIM);
    let gate_shape = (n, nv);
    let state_shape = (nv, HEAD_DIM, HEAD_DIM);
    let (qs, ks, vs) = (
        storage(q, dev, qk_shape)?,
        storage(k, dev, qk_shape)?,
        storage(v, dev, v_shape)?,
    );
    let (gs, bs, ss) = (
        storage(g, dev, gate_shape)?,
        storage(beta, dev, gate_shape)?,
        storage(state, dev, state_shape)?,
    );
    let (q, k, v, g, beta, h0) = (
        input::<bf16>(&qs, dev)?,
        input::<bf16>(&ks, dev)?,
        input::<bf16>(&vs, dev)?,
        input::<f32>(&gs, dev)?,
        input::<bf16>(&bs, dev)?,
        input::<f32>(&ss, dev)?,
    );
    let a = solve(bundle, dev, k, g, beta, n)?;
    let z = n * nv * HEAD_DIM;
    let s = nv * HEAD_DIM * HEAD_DIM;
    // SAFETY: WY fills w/u, STATE fills h/v_new/ht, and OUTPUT fills o.
    // Only the valid token rows are allocated; no uninitialized padding is read.
    let (mut w, mut u, mut h, mut v_new, mut ht, mut o) = unsafe {
        (
            dev.alloc::<bf16>(z)?,
            dev.alloc::<bf16>(z)?,
            dev.alloc::<bf16>(tiles as usize * s)?,
            dev.alloc::<bf16>(z)?,
            dev.alloc::<f32>(s)?,
            dev.alloc::<bf16>(z)?,
        )
    };
    let t = n as i32;
    let scale = (HEAD_DIM as f32).sqrt().recip();
    launch!(dev, &bundle.wy, (tiles, heads, 1); k, v, beta, &mut w, &mut u, &a, g, &t);
    launch!(dev, &bundle.state, (HEAD_DIM as u32 / 32, heads, 1);
            k, &u, &w, &mut v_new, g, &mut h, h0, &mut ht, &t);
    launch!(dev, &bundle.output, (HEAD_DIM as u32 / 64, tiles, heads);
            q, k, &v_new, &h, g, &mut o, &scale, &t);
    Ok((tensor(o, dev, v_shape), tensor(ht, dev, state_shape)))
}

fn normalized(input: &Tensor, n: usize) -> Result<Tensor> {
    let x = input.reshape((n, KEY_HEADS, HEAD_DIM))?;
    // Preserve the server's FP32 conv and normalization; defer the query
    // head scale to OUTPUT, as in upstream FLA.
    let norm = x.sqr()?.sum_keepdim(2)?.affine(1., 1e-6)?.sqrt()?;
    x.broadcast_div(&norm)?.to_dtype(DType::BF16)
}

fn prefix(g: &Tensor, n: usize, value_heads: usize) -> Result<Tensor> {
    let tiles = n.div_ceil(TILE);
    let padded = g.pad_with_zeros(0, 0, tiles * TILE - n)?;
    // Per-tile prefix sums of log2 decays, not one running sum over the slab.
    padded
        .reshape((tiles, TILE, value_heads))?
        .cumsum(1)?
        .affine(std::f64::consts::LOG2_E, 0.)?
        .contiguous()?
        .reshape((tiles * TILE, value_heads))?
        .narrow(0, 0, n)
}

/// Inputs are existing token-major F32 projections/gates and a request-owned
/// FP32 state. Returns F32 core outputs and an independent FP32 carried state.
pub(super) fn prefill(
    bundle: &Bundle,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let mut final_state = state.clone();
    let rows = q.dim(0)?;
    let mut out = Vec::with_capacity(rows.div_ceil(SUB_RANGE));
    for start in (0..rows).step_by(SUB_RANGE) {
        let n = SUB_RANGE.min(rows - start);
        let q = normalized(&q.narrow(0, start, n)?, n)?;
        let k = normalized(&k.narrow(0, start, n)?, n)?;
        let v = v
            .narrow(0, start, n)?
            .reshape((n, bundle.value_heads, HEAD_DIM))?
            .to_dtype(DType::BF16)?;
        let g = prefix(&g.narrow(0, start, n)?, n, bundle.value_heads)?;
        let beta = beta.narrow(0, start, n)?.to_dtype(DType::BF16)?;
        let (o, next) = scan(bundle, &q, &k, &v, &g, &beta, &final_state)?;
        final_state = next;
        out.push(o.to_dtype(DType::F32)?);
    }
    Ok((Tensor::cat(&out, 0)?, final_state))
}
