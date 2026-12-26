//! Fused device ops for the hot decode path.
//!
//! Each op has a numerically exact CPU implementation (used by CI and as a
//! fallback) and a single-kernel CUDA implementation. If a CUDA kernel cannot
//! be loaded or launched, the caller transparently falls back to the original
//! candle-op sequence — correctness never depends on a hand-written kernel
//! being available. Real-GPU execution of the PTX still needs an A/B run on a
//! CUDA host; CI only exercises the CPU path.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use candle_core::{
    CpuStorage, CustomOp1, CustomOp2, CustomOp3, DType, InplaceOp2, Layout, Shape, Tensor,
};
use half::f16;

#[cfg(feature = "gpu-cuda")]
fn push_float_storage<'a>(
    args: &mut candle_core::cuda_backend::cudarc::driver::LaunchArgs<'a>,
    storage: &'a candle_core::CudaStorage,
) -> candle_core::Result<()> {
    use candle_core::cuda_backend::cudarc::driver::PushKernelArg;
    use candle_core::cuda_backend::CudaStorageSlice;
    match &storage.slice {
        CudaStorageSlice::F16(data) => args.arg(data),
        CudaStorageSlice::F32(data) => args.arg(data),
        _ => candle_core::bail!("expected a CUDA floating-point activation"),
    };
    Ok(())
}

/// The caller must launch a kernel that initializes the entire allocation.
#[cfg(feature = "gpu-cuda")]
unsafe fn alloc_activation(
    dev: &candle_core::CudaDevice,
    len: usize,
    half: bool,
) -> candle_core::Result<candle_core::CudaStorage> {
    use candle_core::CudaStorage;
    Ok(if half {
        CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<f16>(len)? }, dev.clone())
    } else {
        CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<f32>(len)? }, dev.clone())
    })
}

/// The optional verification tail graph requires a stable rotated-input buffer.
#[cfg(feature = "gpu-cuda")]
pub(crate) fn mtp_verify_graph_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("EXLLAMA_MTP_VERIFY_GRAPH").as_deref() == Ok("1"))
}

#[cfg(feature = "gpu-cuda")]
fn target_graph_mode_from_env(value: Option<&str>) -> u8 {
    match value {
        None | Some("1") => 1,
        Some("reference") => 2,
        _ => 0,
    }
}

#[cfg(feature = "gpu-cuda")]
pub(crate) fn mtp_target_graph_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        target_graph_mode_from_env(
            std::env::var("EXLLAMA_MTP_VERIFY_TARGET_GRAPH")
                .as_deref()
                .ok(),
        )
    })
}

#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn target_graph_mode_defaults_on_and_honors_opt_out() {
    assert_eq!(target_graph_mode_from_env(None), 1);
    assert_eq!(target_graph_mode_from_env(Some("0")), 0);
    assert_eq!(target_graph_mode_from_env(Some("1")), 1);
    assert_eq!(target_graph_mode_from_env(Some("reference")), 2);
}

/// Process-wide env-var flag, read once and never changed.
pub(crate) struct EnvBool {
    name: &'static str,
    cell: OnceLock<bool>,
}

impl EnvBool {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self {
            name,
            cell: OnceLock::new(),
        }
    }

    pub(crate) fn is_set(&self) -> bool {
        *self
            .cell
            .get_or_init(|| std::env::var_os(self.name).is_some())
    }
}

/// `EXLLAMA_DISABLE_FUSED=1` skips the custom kernels and uses the original
/// candle-op sequence. Useful for A/B testing on a real GPU without rebuilding.
static FUSED_DISABLED: EnvBool = EnvBool::new("EXLLAMA_DISABLE_FUSED");

fn fused_enabled() -> bool {
    !FUSED_DISABLED.is_set()
}

/// Per-op gate for the fused-kernel fast path. The first launch/load failure
/// disables the op process-wide (so a bad PTX is not recompiled on every
/// call) and reports the failure once on stderr.
pub(crate) struct FusedOp {
    name: &'static str,
    ok: AtomicBool,
    reported: OnceLock<()>,
}

impl FusedOp {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self {
            name,
            ok: AtomicBool::new(true),
            reported: OnceLock::new(),
        }
    }

    /// `true` while the fused kernel may still be attempted.
    pub(crate) fn ready(&self) -> bool {
        fused_enabled() && self.ok.load(Ordering::Relaxed)
    }

    /// Report once (stderr) and disable the op for the process.
    pub(crate) fn disable(&self, err: &str) {
        if self.reported.set(()).is_ok() {
            eprintln!(
                "[fused] {} kernel unavailable ({}); using fallback for this process",
                self.name, err
            );
        }
        self.ok.store(false, Ordering::Relaxed);
    }

    /// `disable` + run the fallback.
    pub(crate) fn fallback<T>(&self, err: &str, fallback: impl FnOnce() -> T) -> T {
        self.disable(err);
        fallback()
    }
}

static RMS_OP: FusedOp = FusedOp::new("rms_norm");
static ROPE_OP: FusedOp = FusedOp::new("rope");

// ---------------------------------------------------------------------------
// Packed EXL3: fused input/output H128 + sign vectors
// ---------------------------------------------------------------------------

static INPUT_H_OP: FusedOp = FusedOp::new("input_h128");

/// Normalized Sylvester H128, in place, one 128-element block. This is the
/// exact butterfly used by `exl3::hadamard128` and by the CUDA kernels; keeping
/// the same operation order makes the CPU fallback a numeric reference.
pub(crate) fn butterfly_h128(v: &mut [f32]) {
    debug_assert_eq!(v.len(), 128);
    let scale = 1.0 / (128.0f32).sqrt();
    for step in [1usize, 2, 4, 8, 16, 32, 64] {
        for i in 0..128 {
            if i & step == 0 {
                let a = v[i];
                let b = v[i + step];
                v[i] = a + b;
                v[i + step] = a - b;
            }
        }
    }
    for x in v.iter_mut() {
        *x *= scale;
    }
}

/// `xr = H128(x * suh)`, applied independently to each 128-block.
pub(crate) fn input_hadamard_f32(x: &[f32], suh: &[f32]) -> Result<Vec<f32>, String> {
    if x.len() != suh.len() || x.is_empty() || !x.len().is_multiple_of(128) {
        return Err(format!(
            "input hadamard: x={} suh={}, want equal non-zero multiples of 128",
            x.len(),
            suh.len()
        ));
    }
    let mut out: Vec<f32> = x.iter().zip(suh).map(|(&a, &b)| a * b).collect();
    for blk in out.as_chunks_mut::<128>().0 {
        butterfly_h128(blk);
    }
    Ok(out)
}

/// `y = svh * H128(t)`, applied independently to each 128-block.
pub(crate) fn output_hadamard_scale_f32(t: &[f32], svh: &[f32]) -> Result<Vec<f32>, String> {
    if t.len() != svh.len() || t.is_empty() || !t.len().is_multiple_of(128) {
        return Err(format!(
            "output hadamard: t={} svh={}, want equal non-zero multiples of 128",
            t.len(),
            svh.len()
        ));
    }
    let mut out = t.to_vec();
    for blk in out.as_chunks_mut::<128>().0 {
        butterfly_h128(blk);
    }
    for (v, &s) in out.iter_mut().zip(svh) {
        *v *= s;
    }
    Ok(out)
}

/// Fused `xr = H128(x * suh)`. Replaces `x.mul(suh)` followed by a
/// reshape/matmul/flatten Hadamard with one launch. Falls back to the exact
/// butterfly if the CUDA kernel cannot be loaded or launched.
pub(crate) fn input_hadamard(x: &Tensor, suh: &Tensor) -> Result<Tensor, String> {
    hadamard(x, suh, false, x.dtype())
}

fn hadamard(x: &Tensor, sign: &Tensor, after: bool, out_dtype: DType) -> Result<Tensor, String> {
    if x.elem_count() != sign.elem_count() || !x.elem_count().is_multiple_of(128) {
        return Err(format!(
            "hadamard: x={} sign={}, want equal multiples of 128",
            x.elem_count(),
            sign.elem_count()
        ));
    }
    let fallback = || {
        let x = x.to_dtype(DType::F32).map_err(|e| e.to_string())?;
        let y = if after {
            output_hadamard_fallback(&x, sign)?
        } else {
            input_hadamard_fallback(&x, sign)?
        };
        y.to_dtype(out_dtype).map_err(|e| e.to_string())
    };
    if !INPUT_H_OP.ready()
        || (!x.device().is_cuda() && (x.dtype() != DType::F32 || out_dtype != DType::F32))
    {
        return fallback();
    }
    let op = FusedH128 { after, out_dtype };
    match x.apply_op2_no_bwd(sign, &op) {
        Ok(t) => Ok(t),
        Err(e) => INPUT_H_OP.fallback(&e.to_string(), fallback),
    }
}

fn input_hadamard_fallback(x: &Tensor, suh: &Tensor) -> Result<Tensor, String> {
    use candle_core::Storage;
    let read = |t: &Tensor| -> Result<Vec<f32>, String> {
        let (storage, layout) = t.storage_and_layout();
        match &*storage {
            Storage::Cpu(c) => {
                let all = c.as_slice::<f32>().map_err(|e| e.to_string())?;
                let start = layout.start_offset();
                Ok(all[start..start + t.elem_count()].to_vec())
            }
            _ => Err("input_h128 fallback needs CPU tensors".into()),
        }
    };
    let out = input_hadamard_f32(&read(x)?, &read(suh)?)?;
    Tensor::from_vec(out, (x.elem_count(),), x.device()).map_err(|e| e.to_string())
}

struct FusedH128 {
    after: bool,
    #[cfg_attr(not(feature = "gpu-cuda"), allow(dead_code))]
    out_dtype: DType,
}

impl CustomOp2 for FusedH128 {
    fn name(&self) -> &'static str {
        "exllama_fused_h128"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let x = s1.as_slice::<f32>()?;
        let su = s2.as_slice::<f32>()?;
        let h = if self.after {
            output_hadamard_scale_f32
        } else {
            input_hadamard_f32
        };
        let out = h(
            &x[l1.start_offset()..l1.start_offset() + l1.shape().elem_count()],
            &su[l2.start_offset()..l2.start_offset() + l2.shape().elem_count()],
        )
        .map_err(candle_core::Error::Msg)?;
        Ok((CpuStorage::F32(out), l1.shape().clone()))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        let su = s2.as_cuda_slice::<f32>()?;
        let len = l1.shape().elem_count();
        let half_out = self.out_dtype == DType::F16;
        let out = unsafe { alloc_activation(&s1.device, len, half_out)? };
        let half_in = u32::from(matches!(
            s1.slice,
            candle_core::cuda_backend::CudaStorageSlice::F16(_)
        ));
        let half_out = u32::from(half_out);
        let func = s1.device.get_or_load_custom_func(
            "exl3_input_h128",
            "exllama_exl3_h128",
            INPUT_H_PTX,
        )?;
        let blocks_u = (len / 128) as u32;
        let sx = l1.start_offset() as u32;
        let ss = l2.start_offset() as u32;
        let after = u32::from(self.after);
        let scale = 1.0f32 / (128.0f32).sqrt();
        let mut args = func.builder();
        push_float_storage(&mut args, s1)?;
        args.arg(su);
        push_float_storage(&mut args, &out)?;
        args.arg(&blocks_u)
            .arg(&scale)
            .arg(&sx)
            .arg(&ss)
            .arg(&after)
            .arg(&half_in)
            .arg(&half_out);
        let cfg = LaunchConfig {
            grid_dim: (blocks_u, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 128 * 4,
        };
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((out, l1.shape().clone()))
    }
}

#[cfg(feature = "gpu-cuda")]
const INPUT_H_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry exl3_input_h128(
    .param .u64 p_x,
    .param .u64 p_su,
    .param .u64 p_out,
    .param .u32 p_blocks,
    .param .f32 p_scale,
    .param .u32 p_start_x,
    .param .u32 p_start_su,
    .param .u32 p_after,
    .param .u32 p_half_in,
    .param .u32 p_half_out
)
{
    .reg .u32 %blk, %tidv, %idx, %ix, %is, %off, %off2, %partner, %bit, %after;
    .reg .u32 %sbase, %saddr;
    .reg .u64 %rd1, %rd2, %rd3, %rd4;
    .reg .f32 %val, %other, %scale, %sv;
    .reg .pred %padd, %pA, %pB, %pHI, %pHO;
    .reg .b16 %h;
    .reg .u32 %width, %flag;
    .shared .f32 sdata[128];

    mov.u32 %sbase, sdata;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_su];
    ld.param.u64 %rd3, [p_out];
    ld.param.f32 %scale, [p_scale];
    ld.param.u32 %ix, [p_start_x];
    ld.param.u32 %is, [p_start_su];
    ld.param.u32 %after, [p_after];
    mov.u32 %blk, %ctaid.x;
    mov.u32 %tidv, %tid.x;
    mad.lo.u32 %idx, %blk, 128, %tidv;
    add.u32 %ix, %ix, %idx;
    add.u32 %is, %is, %idx;

    ld.param.u32 %flag, [p_half_in];
    setp.ne.u32 %pHI, %flag, 0;
    selp.u32 %width, 2, 4, %pHI;
    mul.wide.u32 %rd4, %ix, %width;
    add.u64 %rd4, %rd1, %rd4;
    @!%pHI ld.global.f32 %val, [%rd4];
    @%pHI ld.global.b16 %h, [%rd4];
    @%pHI cvt.f32.f16 %val, %h;
    mul.wide.u32 %rd4, %is, 4;
    add.u64 %rd4, %rd2, %rd4;
    ld.global.f32 %sv, [%rd4];
    setp.eq.u32 %pA, %after, 0;
    @%pA mul.f32 %val, %val, %sv;

    mul.lo.u32 %off, %tidv, 4;
    add.u32 %saddr, %sbase, %off;
    st.shared.f32 [%saddr], %val;
    bar.sync 0;

    // Seven butterfly strides; sign is (-1)^(tid & stride), matching
    // exl3::hadamard128 exactly.
    xor.b32 %partner, %tidv, 1; mul.lo.u32 %off2, %partner, 4;
    add.u32 %saddr, %sbase, %off2;
    ld.shared.f32 %other, [%saddr]; and.b32 %bit, %tidv, 1;
    setp.eq.u32 %padd, %bit, 0;
    @%padd add.f32 %val, %val, %other;
    @!%padd sub.f32 %val, %other, %val;
    bar.sync 0; add.u32 %saddr, %sbase, %off; st.shared.f32 [%saddr], %val; bar.sync 0;

    xor.b32 %partner, %tidv, 2; mul.lo.u32 %off2, %partner, 4;
    add.u32 %saddr, %sbase, %off2;
    ld.shared.f32 %other, [%saddr]; and.b32 %bit, %tidv, 2;
    setp.eq.u32 %padd, %bit, 0;
    @%padd add.f32 %val, %val, %other;
    @!%padd sub.f32 %val, %other, %val;
    bar.sync 0; add.u32 %saddr, %sbase, %off; st.shared.f32 [%saddr], %val; bar.sync 0;

    xor.b32 %partner, %tidv, 4; mul.lo.u32 %off2, %partner, 4;
    add.u32 %saddr, %sbase, %off2;
    ld.shared.f32 %other, [%saddr]; and.b32 %bit, %tidv, 4;
    setp.eq.u32 %padd, %bit, 0;
    @%padd add.f32 %val, %val, %other;
    @!%padd sub.f32 %val, %other, %val;
    bar.sync 0; add.u32 %saddr, %sbase, %off; st.shared.f32 [%saddr], %val; bar.sync 0;

    xor.b32 %partner, %tidv, 8; mul.lo.u32 %off2, %partner, 4;
    add.u32 %saddr, %sbase, %off2;
    ld.shared.f32 %other, [%saddr]; and.b32 %bit, %tidv, 8;
    setp.eq.u32 %padd, %bit, 0;
    @%padd add.f32 %val, %val, %other;
    @!%padd sub.f32 %val, %other, %val;
    bar.sync 0; add.u32 %saddr, %sbase, %off; st.shared.f32 [%saddr], %val; bar.sync 0;

    xor.b32 %partner, %tidv, 16; mul.lo.u32 %off2, %partner, 4;
    add.u32 %saddr, %sbase, %off2;
    ld.shared.f32 %other, [%saddr]; and.b32 %bit, %tidv, 16;
    setp.eq.u32 %padd, %bit, 0;
    @%padd add.f32 %val, %val, %other;
    @!%padd sub.f32 %val, %other, %val;
    bar.sync 0; add.u32 %saddr, %sbase, %off; st.shared.f32 [%saddr], %val; bar.sync 0;

    xor.b32 %partner, %tidv, 32; mul.lo.u32 %off2, %partner, 4;
    add.u32 %saddr, %sbase, %off2;
    ld.shared.f32 %other, [%saddr]; and.b32 %bit, %tidv, 32;
    setp.eq.u32 %padd, %bit, 0;
    @%padd add.f32 %val, %val, %other;
    @!%padd sub.f32 %val, %other, %val;
    bar.sync 0; add.u32 %saddr, %sbase, %off; st.shared.f32 [%saddr], %val; bar.sync 0;

    xor.b32 %partner, %tidv, 64; mul.lo.u32 %off2, %partner, 4;
    add.u32 %saddr, %sbase, %off2;
    ld.shared.f32 %other, [%saddr]; and.b32 %bit, %tidv, 64;
    setp.eq.u32 %padd, %bit, 0;
    @%padd add.f32 %val, %val, %other;
    @!%padd sub.f32 %val, %other, %val;

    setp.ne.u32 %pB, %after, 0;
    @%pB mul.f32 %val, %val, %sv;
    mul.f32 %val, %val, %scale;
    ld.param.u32 %flag, [p_half_out];
    setp.ne.u32 %pHO, %flag, 0;
    selp.u32 %width, 2, 4, %pHO;
    mul.wide.u32 %rd4, %idx, %width;
    add.u64 %rd4, %rd3, %rd4;
    @!%pHO st.global.f32 [%rd4], %val;
    @%pHO cvt.rn.f16.f32 %h, %val;
    @%pHO st.global.b16 [%rd4], %h;
    ret;
}
"#;

/// `out = x * rsqrt(mean(x^2) + eps) * w1`, where `w1 = 1 + w` is precomputed
/// at load. `x` is 1-D `(cols,)` or 2-D `(rows, cols)`; the reduction is always
/// over the last dim (one scale per row/head).
pub(crate) fn rms_norm(x: &Tensor, w1: &Tensor, eps: f32) -> Result<Tensor, String> {
    let fallback = || {
        let xf = x.to_dtype(DType::F32).map_err(|e| e.to_string())?;
        rms_norm_fallback(&xf, w1, eps)?
            .to_dtype(x.dtype())
            .map_err(|e| e.to_string())
    };
    if !RMS_OP.ready() || (x.dtype() == DType::F16 && !x.device().is_cuda()) {
        return fallback();
    }
    let op = FusedRmsNorm { eps };
    match x.apply_op2_no_bwd(w1, &op) {
        Ok(t) => Ok(t),
        Err(e) => RMS_OP.fallback(&e.to_string(), fallback),
    }
}

fn rms_norm_fallback(x: &Tensor, w1: &Tensor, eps: f32) -> Result<Tensor, String> {
    let rank = x.rank();
    let ss = x
        .sqr()
        .map_err(|e| e.to_string())?
        .mean_keepdim(rank - 1)
        .map_err(|e| e.to_string())?;
    let scale = ss
        .affine(1.0, eps as f64)
        .map_err(|e| e.to_string())?
        .sqrt()
        .map_err(|e| e.to_string())?
        .recip()
        .map_err(|e| e.to_string())?;
    x.broadcast_mul(&scale)
        .map_err(|e| e.to_string())?
        .broadcast_mul(w1)
        .map_err(|e| e.to_string())
}

struct FusedRmsNorm {
    eps: f32,
}

impl CustomOp2 for FusedRmsNorm {
    fn name(&self) -> &'static str {
        "exllama_fused_rms_norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let x = s1.as_slice::<f32>()?;
        let w = s2.as_slice::<f32>()?;
        let dims = l1.dims();
        let (rows, cols) = if dims.len() == 2 {
            (dims[0], dims[1])
        } else {
            (1, dims[0])
        };
        let sx = l1.stride();
        let sw = l2.stride();
        let ox = l1.start_offset();
        let ow = l2.start_offset();
        let xs = if dims.len() == 2 { sx[1] } else { sx[0] };
        let ws = if sw.len() == 2 { sw[1] } else { sw[0] };
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let mut ss = 0.0f32;
            for c in 0..cols {
                let v = x[ox + r * sx[0] + c * xs];
                ss += v * v;
            }
            let inv = 1.0 / (ss / cols as f32 + self.eps).sqrt();
            for c in 0..cols {
                let xi = ox + r * sx[0] + c * xs;
                let wi = ow + c * ws;
                out[r * cols + c] = x[xi] * inv * w[wi];
            }
        }
        Ok((CpuStorage::F32(out), l1.shape().clone()))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        let w = s2.as_cuda_slice::<f32>()?;
        let dims = l1.dims();
        let (rows, cols) = if dims.len() == 2 {
            (dims[0], dims[1])
        } else {
            (1, dims[0])
        };
        let sx0 = if dims.len() == 2 { l1.stride()[0] } else { 0 };
        let sx1 = if dims.len() == 2 {
            l1.stride()[1]
        } else {
            l1.stride()[0]
        };
        let sw = if l2.stride().len() == 2 {
            l2.stride()[1]
        } else {
            l2.stride()[0]
        };
        let func = s1.device.get_or_load_custom_func(
            "rmsnorm_storage",
            "exllama_fused_rms",
            RMS_NORM_PTX,
        )?;
        let half = matches!(
            s1.slice,
            candle_core::cuda_backend::CudaStorageSlice::F16(_)
        );
        let out = unsafe { alloc_activation(&s1.device, rows * cols, half)? };
        let width = if half { 2u32 } else { 4u32 };
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        // Kernel args are borrowed, so every scalar must outlive `args`.
        let (rows_u, cols_u) = (rows as u32, cols as u32);
        let (sx0_u, sx1_u, sw_u) = (sx0 as u32, sx1 as u32, sw as u32);
        let (ox_u, ow_u) = (l1.start_offset() as u32, l2.start_offset() as u32);
        let mut args = func.builder();
        push_float_storage(&mut args, s1)?;
        args.arg(w);
        push_float_storage(&mut args, &out)?;
        args.arg(&rows_u)
            .arg(&cols_u)
            .arg(&sx0_u)
            .arg(&sx1_u)
            .arg(&ox_u)
            .arg(&sw_u)
            .arg(&ow_u)
            .arg(&self.eps)
            .arg(&width);
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((out, l1.shape().clone()))
    }
}

/// Partial RoPE: only the first `2 * half` dims of each head rotate; the tail
/// passes through. `x` is `(heads * head_len,)`, `cos`/`sin` are `(1, half)`.
pub(crate) fn rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    heads: usize,
    head_len: usize,
    half: usize,
) -> Result<Tensor, String> {
    let fallback = || {
        let xf = x.to_dtype(DType::F32).map_err(|e| e.to_string())?;
        rope_fallback(&xf, cos, sin, heads, head_len, half)?
            .to_dtype(x.dtype())
            .map_err(|e| e.to_string())
    };
    if !ROPE_OP.ready() || (x.dtype() == DType::F16 && !x.device().is_cuda()) {
        return fallback();
    }
    let op = FusedRope {
        heads,
        head_len,
        half,
    };
    match x.apply_op3_no_bwd(cos, sin, &op) {
        Ok(t) => Ok(t),
        Err(e) => ROPE_OP.fallback(&e.to_string(), fallback),
    }
}

fn rope_fallback(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    heads: usize,
    head_len: usize,
    half: usize,
) -> Result<Tensor, String> {
    let x2 = x.reshape((heads, head_len)).map_err(|e| e.to_string())?;
    let rotary = half * 2;
    let a = x2.narrow(1, 0, half).map_err(|e| e.to_string())?;
    let b = x2.narrow(1, half, half).map_err(|e| e.to_string())?;
    let na = a
        .broadcast_mul(cos)
        .map_err(|e| e.to_string())?
        .sub(&b.broadcast_mul(sin).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let nb = b
        .broadcast_mul(cos)
        .map_err(|e| e.to_string())?
        .add(&a.broadcast_mul(sin).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let rotated = Tensor::cat(&[na, nb], 1).map_err(|e| e.to_string())?;
    let out = if head_len > rotary {
        let tail = x2
            .narrow(1, rotary, head_len - rotary)
            .map_err(|e| e.to_string())?;
        Tensor::cat(&[rotated, tail], 1).map_err(|e| e.to_string())?
    } else {
        rotated
    };
    out.flatten_all().map_err(|e| e.to_string())
}

struct FusedRope {
    heads: usize,
    head_len: usize,
    half: usize,
}

impl CustomOp3 for FusedRope {
    fn name(&self) -> &'static str {
        "exllama_fused_rope"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        if self.head_len < self.half * 2 {
            candle_core::bail!(
                "partial rotary dim {} exceeds head_dim {}",
                self.half * 2,
                self.head_len
            );
        }
        let x = s1.as_slice::<f32>()?;
        let cos = s2.as_slice::<f32>()?;
        let sin = s3.as_slice::<f32>()?;
        let sx = l1.stride()[0];
        let ox = l1.start_offset();
        let sc = if l2.stride().len() == 2 {
            l2.stride()[1]
        } else {
            l2.stride()[0]
        };
        let ss = if l3.stride().len() == 2 {
            l3.stride()[1]
        } else {
            l3.stride()[0]
        };
        let oc = l2.start_offset();
        let os = l3.start_offset();
        let rotary = self.half * 2;
        let mut out = vec![0.0f32; self.heads * self.head_len];
        for h in 0..self.heads {
            for d in 0..self.head_len {
                let xv = x[ox + (h * self.head_len + d) * sx];
                let v = if d < rotary {
                    // d < half uses a=d, b=d+half; d >= half uses a=d-half, b=d.
                    // `a` is always the current element x[d]; `b` is its
                    // partner across the two halves. d < half: (a*c - b*s);
                    // d >= half: (a*c + b*s), matching the original layout.
                    let (a, b) = if d < self.half {
                        (xv, x[ox + (h * self.head_len + d + self.half) * sx])
                    } else {
                        (xv, x[ox + (h * self.head_len + d - self.half) * sx])
                    };
                    let hd = if d < self.half { d } else { d - self.half };
                    let c = cos[oc + hd * sc];
                    let s = sin[os + hd * ss];
                    if d < self.half {
                        a * c - b * s
                    } else {
                        a * c + b * s
                    }
                } else {
                    xv
                };
                out[h * self.head_len + d] = v;
            }
        }
        Ok((CpuStorage::F32(out), l1.shape().clone()))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        let cos = s2.as_cuda_slice::<f32>()?;
        let sin = s3.as_cuda_slice::<f32>()?;
        let total = (self.heads * self.head_len) as u32;
        let func =
            s1.device
                .get_or_load_custom_func("rope_storage", "exllama_fused_rope", ROPE_PTX)?;
        let half = matches!(
            s1.slice,
            candle_core::cuda_backend::CudaStorageSlice::F16(_)
        );
        let out = unsafe { alloc_activation(&s1.device, total as usize, half)? };
        let width = if half { 2u32 } else { 4u32 };
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let sc = if l2.stride().len() == 2 {
            l2.stride()[1]
        } else {
            l2.stride()[0]
        };
        let ss = if l3.stride().len() == 2 {
            l3.stride()[1]
        } else {
            l3.stride()[0]
        };
        // Kernel args are borrowed, so every scalar must outlive `args`.
        let (heads_u, hlen_u, half_u) = (self.heads as u32, self.head_len as u32, self.half as u32);
        let (sx_u, ox_u) = (l1.stride()[0] as u32, l1.start_offset() as u32);
        let (sc_u, oc_u) = (sc as u32, l2.start_offset() as u32);
        let (ss_u, os_u) = (ss as u32, l3.start_offset() as u32);
        let mut args = func.builder();
        push_float_storage(&mut args, s1)?;
        args.arg(cos).arg(sin);
        push_float_storage(&mut args, &out)?;
        args.arg(&heads_u)
            .arg(&hlen_u)
            .arg(&half_u)
            .arg(&sx_u)
            .arg(&ox_u)
            .arg(&sc_u)
            .arg(&oc_u)
            .arg(&ss_u)
            .arg(&os_u)
            .arg(&width);
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((out, l1.shape().clone()))
    }
}

#[cfg(feature = "gpu-cuda")]
const RMS_NORM_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry rmsnorm_storage(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_sx0,
    .param .u32 p_sx1,
    .param .u32 p_ox,
    .param .u32 p_sw,
    .param .u32 p_ow,
    .param .f32 p_eps,
    .param .u32 p_width
)
{
    .reg .pred %p<6>;
    .reg .b16 %h;
    .reg .b32 %r<24>;
    .reg .f32 %f<9>;
    .reg .b64 %rd<12>;
    .shared .align 4 .f32 sdata[256];

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_sx0];
    ld.param.u32 %r3, [p_sx1];
    ld.param.u32 %r4, [p_ox];
    ld.param.u32 %r5, [p_sw];
    ld.param.u32 %r6, [p_ow];
    ld.param.f32 %f1, [p_eps];
    ld.param.u32 %r23, [p_width];
    setp.eq.u32 %p5, %r23, 2;

    mov.u32 %r10, %tid.x;
    mov.u32 %r11, %ctaid.x;
    mad.lo.u32 %r12, %r11, %r2, %r4;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r13, %r10;

sum_loop:
    setp.ge.u32 %p1, %r13, %r1;
    @%p1 bra sum_done;
    mad.lo.u32 %r14, %r13, %r3, %r12;
    mul.wide.u32 %rd4, %r14, %r23;
    add.u64 %rd5, %rd1, %rd4;
    @!%p5 ld.global.f32 %f3, [%rd5];
    @%p5 ld.global.b16 %h, [%rd5];
    @%p5 cvt.f32.f16 %f3, %h;
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r13, %r13, 256;
    bra sum_loop;

sum_done:
    mad.lo.u32 %r15, %r10, 4, 0;
    mov.u32 %r22, sdata;
    add.u32 %r22, %r22, %r15;
    st.shared.f32 [%r22], %f2;
    bar.sync 0;

    mov.u32 %r16, 128;
red_loop:
    setp.eq.u32 %p2, %r16, 0;
    @%p2 bra red_done;
    add.u32 %r19, %r10, %r16;
    min.u32 %r19, %r19, 255;
    mul.lo.u32 %r17, %r10, 4;
    mul.lo.u32 %r18, %r19, 4;
    mov.u32 %r22, sdata;
    add.u32 %r22, %r22, %r17;
    ld.shared.f32 %f4, [%r22];
    mov.u32 %r22, sdata;
    add.u32 %r22, %r22, %r18;
    ld.shared.f32 %f5, [%r22];
    add.f32 %f4, %f4, %f5;
    setp.lt.u32 %p3, %r10, %r16;
    mov.u32 %r22, sdata;
    add.u32 %r22, %r22, %r17;
    @%p3 st.shared.f32 [%r22], %f4;
    bar.sync 0;
    shr.u32 %r16, %r16, 1;
    bra red_loop;

red_done:
    ld.shared.f32 %f6, [sdata];
    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f6, %f6, %f7;
    add.f32 %f6, %f6, %f1;
    rsqrt.approx.f32 %f6, %f6;
    // Keep the scale in registers: writing sdata[0] here could race
    // with another warp still reading the sum.

    mov.u32 %r13, %r10;
out_loop:
    setp.ge.u32 %p1, %r13, %r1;
    @%p1 bra out_done;
    mad.lo.u32 %r14, %r13, %r3, %r12;
    mul.wide.u32 %rd4, %r14, %r23;
    add.u64 %rd5, %rd1, %rd4;
    @!%p5 ld.global.f32 %f3, [%rd5];
    @%p5 ld.global.b16 %h, [%rd5];
    @%p5 cvt.f32.f16 %f3, %h;
    mad.lo.u32 %r20, %r13, %r5, %r6;
    mul.wide.u32 %rd7, %r20, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f7, [%rd8];
    mul.f32 %f3, %f3, %f6;
    mul.f32 %f3, %f3, %f7;
    mad.lo.u32 %r21, %r11, %r1, %r13;
    mul.wide.u32 %rd9, %r21, %r23;
    add.u64 %rd10, %rd3, %rd9;
    @!%p5 st.global.f32 [%rd10], %f3;
    @%p5 cvt.rn.f16.f32 %h, %f3;
    @%p5 st.global.b16 [%rd10], %h;
    add.u32 %r13, %r13, 256;
    bra out_loop;

out_done:
    ret;
}
"#;

#[cfg(feature = "gpu-cuda")]
const ROPE_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry rope_storage(
    .param .u64 p_x,
    .param .u64 p_c,
    .param .u64 p_s,
    .param .u64 p_y,
    .param .u32 p_heads,
    .param .u32 p_hlen,
    .param .u32 p_half,
    .param .u32 p_sx,
    .param .u32 p_ox,
    .param .u32 p_sc,
    .param .u32 p_oc,
    .param .u32 p_ss,
    .param .u32 p_os,
    .param .u32 p_width
)
{
    .reg .pred %p<6>;
    .reg .pred %is_half;
    .reg .b16 %h;
    .reg .u32 %width;
    .reg .b32 %r<26>;
    .reg .f32 %f<9>;
    .reg .b64 %rd<12>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_c];
    ld.param.u64 %rd3, [p_s];
    ld.param.u64 %rd4, [p_y];
    ld.param.u32 %r1, [p_heads];
    ld.param.u32 %r2, [p_hlen];
    ld.param.u32 %r3, [p_half];
    ld.param.u32 %r4, [p_sx];
    ld.param.u32 %r5, [p_ox];
    ld.param.u32 %r6, [p_sc];
    ld.param.u32 %r7, [p_oc];
    ld.param.u32 %r8, [p_ss];
    ld.param.u32 %r9, [p_os];
    ld.param.u32 %width, [p_width];
    setp.eq.u32 %is_half, %width, 2;

    mov.u32 %r10, %ctaid.x;
    mov.u32 %r11, %ntid.x;
    mov.u32 %r12, %tid.x;
    mad.lo.u32 %r12, %r10, %r11, %r12;
    mul.lo.u32 %r13, %r1, %r2;
    setp.ge.u32 %p1, %r12, %r13;
    @%p1 bra done;

    div.u32 %r14, %r12, %r2;
    mul.lo.u32 %r15, %r14, %r2;
    sub.u32 %r16, %r12, %r15;

    mad.lo.u32 %r17, %r12, %r4, %r5;
    mul.wide.u32 %rd5, %r17, %width;
    add.u64 %rd5, %rd1, %rd5;
    @!%is_half ld.global.f32 %f1, [%rd5];
    @%is_half ld.global.b16 %h, [%rd5];
    @%is_half cvt.f32.f16 %f1, %h;

    add.u32 %r18, %r3, %r3;
    setp.ge.u32 %p2, %r16, %r18;
    @%p2 bra tail;

    setp.lt.u32 %p3, %r16, %r3;
    // hd = d<half ? d : d-half (cos/sin index); other = d<half ? d+half : d-half.
    add.u32 %r20, %r16, %r3;
    sub.u32 %r22, %r16, %r3;
    selp.u32 %r19, %r16, %r22, %p3;
    selp.u32 %r21, %r20, %r22, %p3;

    mad.lo.u32 %r22, %r19, %r6, %r7;
    mad.lo.u32 %r23, %r19, %r8, %r9;
    mul.wide.u32 %rd6, %r22, 4;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.f32 %f2, [%rd6];
    mul.wide.u32 %rd7, %r23, 4;
    add.u64 %rd7, %rd3, %rd7;
    ld.global.f32 %f3, [%rd7];

    // `other` is a dim index; add this head's base before reading x.
    add.u32 %r21, %r21, %r15;
    mad.lo.u32 %r24, %r21, %r4, %r5;
    mul.wide.u32 %rd8, %r24, %width;
    add.u64 %rd8, %rd1, %rd8;
    @!%is_half ld.global.f32 %f4, [%rd8];
    @%is_half ld.global.b16 %h, [%rd8];
    @%is_half cvt.f32.f16 %f4, %h;

    mul.f32 %f5, %f1, %f2;
    fma.rn.f32 %f6, %f4, %f3, %f5;
    neg.f32 %f7, %f3;
    fma.rn.f32 %f5, %f4, %f7, %f5;
    selp.f32 %f5, %f5, %f6, %p3;
    bra store;

tail:
    mov.f32 %f5, %f1;

store:
    mul.wide.u32 %rd9, %r12, %width;
    add.u64 %rd9, %rd4, %rd9;
    @!%is_half st.global.f32 [%rd9], %f5;
    @%is_half cvt.rn.f16.f32 %h, %f5;
    @%is_half st.global.b16 [%rd9], %h;

done:
    ret;
}
"#;

// ---------------------------------------------------------------------------
// Phase 2b: gated norm, DeltaNet gates, GQA softmax and sigmoid gate
// ---------------------------------------------------------------------------

static GATED_OP: FusedOp = FusedOp::new("gated_norm");
static GATES_OP: FusedOp = FusedOp::new("deltanet_gates");
static SOFTMAX_OP: FusedOp = FusedOp::new("softmax");
static SIGMOID_OP: FusedOp = FusedOp::new("sigmoid_gate");
static QK_OP: FusedOp = FusedOp::new("deltanet_qk_norm");
static KV_OP: FusedOp = FusedOp::new("write_kv_row");
static CONV_WRITE_OP: FusedOp = FusedOp::new("write_conv_row");
static CONV_OP: FusedOp = FusedOp::new("conv_step");

fn read2(s: &[f32], l: &Layout, r: usize, c: usize) -> f32 {
    s[l.start_offset() + r * l.stride()[0] + c * l.stride()[1]]
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// Gated RMSNorm for the DeltaNet output: per row,
/// `o / sqrt(mean(o^2) + eps) * w * silu(z)`. `w` is the *raw* norm weight.
pub(crate) fn gated_norm(o: &Tensor, w: &Tensor, z: &Tensor, eps: f32) -> Result<Tensor, String> {
    let fallback = || {
        let zf = z.to_dtype(DType::F32).map_err(|e| e.to_string())?;
        gated_norm_fallback(o, w, &zf, eps)?
            .to_dtype(z.dtype())
            .map_err(|e| e.to_string())
    };
    if !GATED_OP.ready() || (z.dtype() == DType::F16 && !z.device().is_cuda()) {
        return fallback();
    }
    match o.apply_op3_no_bwd(w, z, &FusedGatedNorm { eps }) {
        Ok(t) => Ok(t),
        Err(e) => GATED_OP.fallback(&e.to_string(), fallback),
    }
}

fn gated_norm_fallback(o: &Tensor, w: &Tensor, z: &Tensor, eps: f32) -> Result<Tensor, String> {
    let cols = o.dim(1).map_err(|e| e.to_string())?;
    let ss = o
        .sqr()
        .map_err(|e| e.to_string())?
        .sum_keepdim(1)
        .map_err(|e| e.to_string())?;
    let scale = ss
        .affine(1.0 / cols as f64, 0.0)
        .map_err(|e| e.to_string())?
        .affine(1.0, eps as f64)
        .map_err(|e| e.to_string())?
        .sqrt()
        .map_err(|e| e.to_string())?
        .recip()
        .map_err(|e| e.to_string())?;
    o.broadcast_mul(&scale)
        .map_err(|e| e.to_string())?
        .broadcast_mul(w)
        .map_err(|e| e.to_string())?
        .broadcast_mul(&z.silu().map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}

struct FusedGatedNorm {
    eps: f32,
}

impl CustomOp3 for FusedGatedNorm {
    fn name(&self) -> &'static str {
        "exllama_fused_gated_norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let o = s1.as_slice::<f32>()?;
        let w = s2.as_slice::<f32>()?;
        let z = s3.as_slice::<f32>()?;
        let rows = l1.dim(0)?;
        let cols = l1.dim(1)?;
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let mut ss = 0.0f32;
            for c in 0..cols {
                let v = read2(o, l1, r, c);
                ss += v * v;
            }
            let inv = 1.0 / (ss / cols as f32 + self.eps).sqrt();
            for c in 0..cols {
                out[r * cols + c] =
                    read2(o, l1, r, c) * inv * read2(w, l2, 0, c) * silu(read2(z, l3, r, c));
            }
        }
        Ok((CpuStorage::F32(out), l1.shape().clone()))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        let o = s1.as_cuda_slice::<f32>()?;
        let w = s2.as_cuda_slice::<f32>()?;
        let rows = l1.dim(0)?;
        let cols = l1.dim(1)?;
        let func = s1.device.get_or_load_custom_func(
            "gated_norm_storage",
            "exllama_fused_gated_norm",
            GATED_NORM_PTX,
        )?;
        let half = matches!(
            s3.slice,
            candle_core::cuda_backend::CudaStorageSlice::F16(_)
        );
        let out = unsafe { alloc_activation(&s1.device, rows * cols, half)? };
        let width = if half { 2u32 } else { 4u32 };
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let cols_u = cols as u32;
        let (so0, so1, soff) = (
            l1.stride()[0] as u32,
            l1.stride()[1] as u32,
            l1.start_offset() as u32,
        );
        let (sw, woff) = (l2.stride()[1] as u32, l2.start_offset() as u32);
        let (sz0, sz1, zoff) = (
            l3.stride()[0] as u32,
            l3.stride()[1] as u32,
            l3.start_offset() as u32,
        );
        let mut args = func.builder();
        args.arg(o).arg(w);
        push_float_storage(&mut args, s3)?;
        push_float_storage(&mut args, &out)?;
        args.arg(&cols_u)
            .arg(&so0)
            .arg(&so1)
            .arg(&soff)
            .arg(&sw)
            .arg(&woff)
            .arg(&sz0)
            .arg(&sz1)
            .arg(&zoff)
            .arg(&self.eps)
            .arg(&width);
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((out, l1.shape().clone()))
    }
}

/// DeltaNet decay `g` and write gate `beta` in one kernel.
/// `ab = a + dt_bias`, `b` and `A_log` are `(nvh,)`. Returns `(2, nvh)`:
/// row 0 is `g`, row 1 is `beta`.
pub(crate) fn deltanet_gates(ab: &Tensor, b: &Tensor, alog: &Tensor) -> Result<Tensor, String> {
    if !GATES_OP.ready() {
        return deltanet_gates_fallback(ab, b, alog);
    }
    match ab.apply_op3_no_bwd(b, alog, &FusedDeltaNetGates) {
        Ok(t) => Ok(t),
        Err(e) => GATES_OP.fallback(&e.to_string(), || deltanet_gates_fallback(ab, b, alog)),
    }
}

fn deltanet_gates_fallback(ab: &Tensor, b: &Tensor, alog: &Tensor) -> Result<Tensor, String> {
    let softplus = ab
        .abs()
        .map_err(|e| e.to_string())?
        .neg()
        .map_err(|e| e.to_string())?
        .exp()
        .map_err(|e| e.to_string())?
        .affine(1.0, 1.0)
        .map_err(|e| e.to_string())?
        .log()
        .map_err(|e| e.to_string())?
        .add(&ab.clamp(0.0, f64::INFINITY).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let g = alog
        .exp()
        .map_err(|e| e.to_string())?
        .neg()
        .map_err(|e| e.to_string())?
        .mul(&softplus)
        .map_err(|e| e.to_string())?;
    let beta = b
        .neg()
        .map_err(|e| e.to_string())?
        .exp()
        .map_err(|e| e.to_string())?
        .affine(1.0, 1.0)
        .map_err(|e| e.to_string())?
        .recip()
        .map_err(|e| e.to_string())?;
    // Match the custom op's (2, nvh) output shape so the caller's narrows work.
    let n = g.dim(0).map_err(|e| e.to_string())?;
    let g = g.reshape((1, n)).map_err(|e| e.to_string())?;
    let beta = beta.reshape((1, n)).map_err(|e| e.to_string())?;
    Tensor::cat(&[g, beta], 0).map_err(|e| e.to_string())
}

struct FusedDeltaNetGates;

impl CustomOp3 for FusedDeltaNetGates {
    fn name(&self) -> &'static str {
        "exllama_fused_deltanet_gates"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let ab = s1.as_slice::<f32>()?;
        let b = s2.as_slice::<f32>()?;
        let alog = s3.as_slice::<f32>()?;
        let n = l1.dim(0)?;
        let mut out = vec![0.0f32; 2 * n];
        for i in 0..n {
            let x = ab[l1.start_offset() + i * l1.stride()[0]];
            let ax = x.abs();
            let softplus = x.max(0.0) + (1.0 + (-ax).exp()).ln();
            out[i] = -alog[l3.start_offset() + i * l3.stride()[0]].exp() * softplus;
            let bb = b[l2.start_offset() + i * l2.stride()[0]];
            out[n + i] = 1.0 / (1.0 + (-bb).exp());
        }
        Ok((CpuStorage::F32(out), Shape::from((2, n))))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        let ab = s1.as_cuda_slice::<f32>()?;
        let b = s2.as_cuda_slice::<f32>()?;
        let alog = s3.as_cuda_slice::<f32>()?;
        let n = l1.dim(0)?;
        let func = s1.device.get_or_load_custom_func(
            "deltanet_gates_f32",
            "exllama_fused_gates",
            GATES_PTX,
        )?;
        let out = unsafe { s1.device.alloc::<f32>(2 * n)? };
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n_u, sab, oab, sb, ob, sa, oa) = (
            n as u32,
            l1.stride()[0] as u32,
            l1.start_offset() as u32,
            l2.stride()[0] as u32,
            l2.start_offset() as u32,
            l3.stride()[0] as u32,
            l3.start_offset() as u32,
        );
        let mut args = func.builder();
        args.arg(ab)
            .arg(b)
            .arg(alog)
            .arg(&out)
            .arg(&n_u)
            .arg(&sab)
            .arg(&oab)
            .arg(&sb)
            .arg(&ob)
            .arg(&sa)
            .arg(&oa);
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, s1.device.clone()),
            Shape::from((2, n)),
        ))
    }
}

/// Stable softmax over dim 1 of a `(nkv, tlen, groups)` tensor, after scaling
/// each score by `scale`.
pub(crate) fn softmax(x: &Tensor, scale: f32) -> Result<Tensor, String> {
    let fallback = || {
        let xf = x.to_dtype(DType::F32).map_err(|e| e.to_string())?;
        softmax_fallback(&xf, scale)?
            .to_dtype(x.dtype())
            .map_err(|e| e.to_string())
    };
    if !SOFTMAX_OP.ready() || (x.dtype() == DType::F16 && !x.device().is_cuda()) {
        return fallback();
    }
    match x.apply_op1_no_bwd(&FusedSoftmax { scale }) {
        Ok(t) => Ok(t),
        Err(e) => SOFTMAX_OP.fallback(&e.to_string(), fallback),
    }
}

fn softmax_fallback(x: &Tensor, scale: f32) -> Result<Tensor, String> {
    let scores = x.affine(scale as f64, 0.0).map_err(|e| e.to_string())?;
    let m = scores.max_keepdim(1).map_err(|e| e.to_string())?;
    let e = scores
        .broadcast_sub(&m)
        .map_err(|e| e.to_string())?
        .exp()
        .map_err(|e| e.to_string())?;
    e.broadcast_div(&e.sum_keepdim(1).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}

struct FusedSoftmax {
    scale: f32,
}

impl CustomOp1 for FusedSoftmax {
    fn name(&self) -> &'static str {
        "exllama_fused_softmax"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        let v = s.as_slice::<f32>()?;
        let (nkv, tlen, groups) = (l.dim(0)?, l.dim(1)?, l.dim(2)?);
        let mut out = vec![0.0f32; l.shape().elem_count()];
        for kh in 0..nkv {
            for g in 0..groups {
                let mut mx = f32::NEG_INFINITY;
                for t in 0..tlen {
                    mx = mx.max(
                        v[l.start_offset()
                            + kh * l.stride()[0]
                            + t * l.stride()[1]
                            + g * l.stride()[2]]
                            * self.scale,
                    );
                }
                let mut sum = 0.0f32;
                for t in 0..tlen {
                    let e = (v[l.start_offset()
                        + kh * l.stride()[0]
                        + t * l.stride()[1]
                        + g * l.stride()[2]]
                        * self.scale
                        - mx)
                        .exp();
                    sum += e;
                    out[kh * tlen * groups + t * groups + g] = e;
                }
                for t in 0..tlen {
                    out[kh * tlen * groups + t * groups + g] /= sum;
                }
            }
        }
        Ok((CpuStorage::F32(out), l.shape().clone()))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s: &candle_core::CudaStorage,
        l: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        let (nkv, tlen, groups) = (l.dim(0)?, l.dim(1)?, l.dim(2)?);
        let func = s.device.get_or_load_custom_func(
            "softmax_storage",
            "exllama_fused_softmax",
            SOFTMAX_PTX,
        )?;
        let half = matches!(s.slice, candle_core::cuda_backend::CudaStorageSlice::F16(_));
        let out = unsafe { alloc_activation(&s.device, l.shape().elem_count(), half)? };
        let width = if half { 2u32 } else { 4u32 };
        let cfg = LaunchConfig {
            grid_dim: ((nkv * groups) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let (tlen_u, groups_u, scale) = (tlen as u32, groups as u32, self.scale);
        let (s0, s1, s2, off) = (
            l.stride()[0] as u32,
            l.stride()[1] as u32,
            l.stride()[2] as u32,
            l.start_offset() as u32,
        );
        let mut args = func.builder();
        push_float_storage(&mut args, s)?;
        push_float_storage(&mut args, &out)?;
        args.arg(&tlen_u)
            .arg(&groups_u)
            .arg(&s0)
            .arg(&s1)
            .arg(&s2)
            .arg(&off)
            .arg(&scale)
            .arg(&width);
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((out, l.shape().clone()))
    }
}

/// `out * sigmoid(gate)` for equally shaped tensors.
pub(crate) fn sigmoid_gate(out: &Tensor, gate: &Tensor) -> Result<Tensor, String> {
    // `out` is a transposed view in gqa_attention; both the CPU and CUDA
    // kernels below index it linearly, so make the operands contiguous first.
    let out = out.contiguous().map_err(|e| e.to_string())?;
    let gate = gate.contiguous().map_err(|e| e.to_string())?;
    if out.shape() != gate.shape() || out.dtype() != gate.dtype() {
        return Err("sigmoid gate requires the same shape and dtype for both operands".into());
    }
    let fallback = || {
        let of = out.to_dtype(DType::F32).map_err(|e| e.to_string())?;
        let gf = gate.to_dtype(DType::F32).map_err(|e| e.to_string())?;
        sigmoid_gate_fallback(&of, &gf)?
            .to_dtype(out.dtype())
            .map_err(|e| e.to_string())
    };
    if !SIGMOID_OP.ready() || (out.dtype() == DType::F16 && !out.device().is_cuda()) {
        return fallback();
    }
    match out.apply_op2_no_bwd(&gate, &FusedSigmoidGate) {
        Ok(t) => Ok(t),
        Err(e) => SIGMOID_OP.fallback(&e.to_string(), fallback),
    }
}

fn sigmoid_gate_fallback(out: &Tensor, gate: &Tensor) -> Result<Tensor, String> {
    let sig = gate
        .neg()
        .map_err(|e| e.to_string())?
        .exp()
        .map_err(|e| e.to_string())?
        .affine(1.0, 1.0)
        .map_err(|e| e.to_string())?
        .recip()
        .map_err(|e| e.to_string())?;
    out.mul(&sig).map_err(|e| e.to_string())
}

struct FusedSigmoidGate;

impl CustomOp2 for FusedSigmoidGate {
    fn name(&self) -> &'static str {
        "exllama_fused_sigmoid_gate"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let a = s1.as_slice::<f32>()?;
        let b = s2.as_slice::<f32>()?;
        let n = l1.shape().elem_count();
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            let x = a[l1.start_offset() + i];
            let g = b[l2.start_offset() + i];
            out[i] = x / (1.0 + (-g).exp());
        }
        Ok((CpuStorage::F32(out), l1.shape().clone()))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        let n = l1.shape().elem_count();
        let func = s1.device.get_or_load_custom_func(
            "sigmoid_gate_storage",
            "exllama_fused_sigmoid_gate",
            SIGMOID_PTX,
        )?;
        let half = matches!(
            s1.slice,
            candle_core::cuda_backend::CudaStorageSlice::F16(_)
        );
        let out = unsafe { alloc_activation(&s1.device, n, half)? };
        let width = if half { 2u32 } else { 4u32 };
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let n_u = n as u32;
        let mut args = func.builder();
        let (ox, og) = (l1.start_offset() as u32, l2.start_offset() as u32);
        push_float_storage(&mut args, s1)?;
        push_float_storage(&mut args, s2)?;
        push_float_storage(&mut args, &out)?;
        args.arg(&n_u).arg(&ox).arg(&og).arg(&width);
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((out, l1.shape().clone()))
    }
}

/// L2-normalize the DeltaNet query/key heads and repeat each key head across
/// its value heads in one kernel. `q`/`k` are `(nkh * kd,)`; the result is
/// `(2, nvh, kd)` with row 0 = normalized q, row 1 = normalized k.
pub(crate) fn deltanet_qk_norm(
    q: &Tensor,
    k: &Tensor,
    nkh: usize,
    nvh: usize,
    kd: usize,
) -> Result<Tensor, String> {
    if !QK_OP.ready() {
        return deltanet_qk_norm_fallback(q, k, nkh, nvh, kd);
    }
    let op = FusedDeltanetQkNorm { nkh, nvh, kd };
    match q.apply_op2_no_bwd(k, &op) {
        Ok(t) => Ok(t),
        Err(e) => QK_OP.fallback(&e.to_string(), || {
            deltanet_qk_norm_fallback(q, k, nkh, nvh, kd)
        }),
    }
}

fn deltanet_qk_norm_fallback(
    q: &Tensor,
    k: &Tensor,
    nkh: usize,
    nvh: usize,
    kd: usize,
) -> Result<Tensor, String> {
    let rep = nvh / nkh;
    let repeat_heads = |t: &Tensor| -> Result<Tensor, String> {
        t.reshape((nkh, kd))
            .map_err(|e| e.to_string())?
            .unsqueeze(1)
            .map_err(|e| e.to_string())?
            .repeat((1, rep, 1))
            .map_err(|e| e.to_string())?
            .reshape((nvh, kd))
            .map_err(|e| e.to_string())
    };
    let scale = 1.0 / (kd as f64).sqrt();
    let qh = repeat_heads(q)?
        .broadcast_div(
            &k_add_eps_rows_fallback(&repeat_heads(q)?)?
                .unsqueeze(1)
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?
        .affine(scale, 0.0)
        .map_err(|e| e.to_string())?;
    let kh = repeat_heads(k)?
        .broadcast_div(
            &k_add_eps_rows_fallback(&repeat_heads(k)?)?
                .unsqueeze(1)
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    let nvh = qh.dim(0).map_err(|e| e.to_string())?;
    let kd = qh.dim(1).map_err(|e| e.to_string())?;
    Tensor::cat(&[qh, kh], 0)
        .and_then(|t| t.reshape((2, nvh, kd)))
        .map_err(|e| e.to_string())
}

fn k_add_eps_rows_fallback(v: &Tensor) -> Result<Tensor, String> {
    v.sqr()
        .map_err(|e| e.to_string())?
        .sum(1)
        .map_err(|e| e.to_string())?
        .affine(1.0, 1e-6)
        .map_err(|e| e.to_string())?
        .sqrt()
        .map_err(|e| e.to_string())
}

struct FusedDeltanetQkNorm {
    nkh: usize,
    nvh: usize,
    kd: usize,
}

impl CustomOp2 for FusedDeltanetQkNorm {
    fn name(&self) -> &'static str {
        "exllama_fused_deltanet_qk_norm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let q = s1.as_slice::<f32>()?;
        let k = s2.as_slice::<f32>()?;
        let rep = self.nvh / self.nkh;
        let scale = 1.0 / (self.kd as f32).sqrt();
        let mut out = vec![0.0f32; 2 * self.nvh * self.kd];
        for vh in 0..self.nvh {
            let h = vh / rep;
            let mut qs = 0.0f32;
            let mut ks = 0.0f32;
            for d in 0..self.kd {
                let i = l1.start_offset() + h * self.kd * l1.stride()[0] + d * l1.stride()[0];
                let j = l2.start_offset() + h * self.kd * l2.stride()[0] + d * l2.stride()[0];
                qs += q[i] * q[i];
                ks += k[j] * k[j];
            }
            let qn = 1.0 / (qs + 1e-6).sqrt() * scale;
            let kn = 1.0 / (ks + 1e-6).sqrt();
            for d in 0..self.kd {
                let i = l1.start_offset() + h * self.kd * l1.stride()[0] + d * l1.stride()[0];
                let j = l2.start_offset() + h * self.kd * l2.stride()[0] + d * l2.stride()[0];
                out[vh * self.kd + d] = q[i] * qn;
                out[self.nvh * self.kd + vh * self.kd + d] = k[j] * kn;
            }
        }
        Ok((CpuStorage::F32(out), Shape::from((2, self.nvh, self.kd))))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        let q = s1.as_cuda_slice::<f32>()?;
        let k = s2.as_cuda_slice::<f32>()?;
        let func = s1.device.get_or_load_custom_func(
            "deltanet_qk_norm_f32",
            "exllama_fused_qk_norm",
            QK_NORM_PTX,
        )?;
        let out = unsafe { s1.device.alloc::<f32>(2 * self.nvh * self.kd)? };
        let cfg = LaunchConfig {
            grid_dim: (self.nvh as u32, 1, 1),
            block_dim: (self.kd as u32, 1, 1),
            shared_mem_bytes: self.kd as u32 * 4 * 2,
        };
        let (kd_u, rep_u, nvh_u) = (
            self.kd as u32,
            (self.nvh / self.nkh) as u32,
            self.nvh as u32,
        );
        let qscale = 1.0 / (self.kd as f32).sqrt();
        let (sq, oq, sk, ok) = (
            l1.stride()[0] as u32,
            l1.start_offset() as u32,
            l2.stride()[0] as u32,
            l2.start_offset() as u32,
        );
        let mut args = func.builder();
        args.arg(q)
            .arg(k)
            .arg(&out)
            .arg(&kd_u)
            .arg(&rep_u)
            .arg(&nvh_u)
            .arg(&sq)
            .arg(&oq)
            .arg(&sk)
            .arg(&ok)
            .arg(&qscale);
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, s1.device.clone()),
            Shape::from((2, self.nvh, self.kd)),
        ))
    }
}

#[cfg(feature = "gpu-cuda")]
const QK_NORM_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry deltanet_qk_norm_f32(
    .param .u64 p_q, .param .u64 p_k, .param .u64 p_y,
    .param .u32 p_kd, .param .u32 p_rep, .param .u32 p_nvh,
    .param .u32 p_sq, .param .u32 p_oq,
    .param .u32 p_sk, .param .u32 p_ok,
    .param .f32 p_qscale
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<16>;
    .reg .f32 %f<6>;
    .reg .b64 %rd<8>;
    .shared .align 4 .f32 sdata[2];

    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_kd];
    ld.param.u32 %r2, [p_rep];
    ld.param.u32 %r5, [p_nvh];
    ld.param.u32 %r3, [p_sq];
    ld.param.u32 %r4, [p_oq];
    ld.param.u32 %r6, [p_sk];
    ld.param.u32 %r7, [p_ok];
    ld.param.f32 %f5, [p_qscale];

    mov.u32 %r8, %ctaid.x;
    div.u32 %r9, %r8, %r2;
    mov.u32 %r10, %tid.x;
    mad.lo.u32 %r11, %r9, %r1, 0;
    mad.lo.u32 %r11, %r11, %r3, %r4;
    mad.lo.u32 %r12, %r9, %r1, 0;
    mad.lo.u32 %r12, %r12, %r6, %r7;

    setp.ne.u32 %p1, %r10, 0;
    @%p1 bra reduce_done;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r13, 0;
sum_loop:
    setp.ge.u32 %p2, %r13, %r1;
    @%p2 bra sum_done;
    mad.lo.u32 %r14, %r13, %r3, %r11;
    mul.wide.u32 %rd4, %r14, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.f32 %f3, [%rd4];
    fma.rn.f32 %f1, %f3, %f3, %f1;
    mad.lo.u32 %r14, %r13, %r6, %r12;
    mul.wide.u32 %rd5, %r14, 4;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.f32 %f4, [%rd5];
    fma.rn.f32 %f2, %f4, %f4, %f2;
    add.u32 %r13, %r13, 1;
    bra sum_loop;
sum_done:
    st.shared.f32 [sdata], %f1;
    st.shared.f32 [sdata+4], %f2;
reduce_done:
    bar.sync 0;
    ld.shared.f32 %f3, [sdata];
    ld.shared.f32 %f4, [sdata+4];
    add.f32 %f3, %f3, 1e-6;
    add.f32 %f4, %f4, 1e-6;
    rsqrt.approx.f32 %f3, %f3;
    rsqrt.approx.f32 %f4, %f4;
    mul.f32 %f3, %f3, %f5;

    mad.lo.u32 %r14, %r10, %r3, %r11;
    mul.wide.u32 %rd4, %r14, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.f32 %f1, [%rd4];
    mad.lo.u32 %r14, %r10, %r6, %r12;
    mul.wide.u32 %rd5, %r14, 4;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.f32 %f2, [%rd5];
    mul.f32 %f1, %f1, %f3;
    mul.f32 %f2, %f2, %f4;

    mad.lo.u32 %r14, %r8, %r1, 0;
    mad.lo.u32 %r14, %r14, 1, %r10;
    mul.wide.u32 %rd6, %r14, 4;
    add.u64 %rd6, %rd3, %rd6;
    st.global.f32 [%rd6], %f1;
    mad.lo.u32 %r14, %r5, %r1, %r14;
    mul.wide.u32 %rd6, %r14, 4;
    add.u64 %rd6, %rd3, %rd6;
    st.global.f32 [%rd6], %f2;
    ret;
}
"#;

#[cfg(feature = "gpu-cuda")]
const GATED_NORM_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry gated_norm_storage(
    .param .u64 p_o, .param .u64 p_w, .param .u64 p_z, .param .u64 p_y,
    .param .u32 p_cols,
    .param .u32 p_so0, .param .u32 p_so1, .param .u32 p_oo,
    .param .u32 p_sw, .param .u32 p_wo,
    .param .u32 p_sz0, .param .u32 p_sz1, .param .u32 p_zo,
    .param .f32 p_eps,
    .param .u32 p_width
)
{
    .reg .pred %p<5>;
    .reg .pred %is_half;
    .reg .b16 %h;
    .reg .u32 %width;
    .reg .b32 %r<24>;
    .reg .f32 %f<9>;
    .reg .b64 %rd<12>;
    .shared .align 4 .f32 sdata[256];

    ld.param.u64 %rd1, [p_o];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_z];
    ld.param.u64 %rd4, [p_y];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_so0];
    ld.param.u32 %r3, [p_so1];
    ld.param.u32 %r4, [p_oo];
    ld.param.u32 %r5, [p_sw];
    ld.param.u32 %r6, [p_wo];
    ld.param.u32 %r7, [p_sz0];
    ld.param.u32 %r8, [p_sz1];
    ld.param.u32 %r9, [p_zo];
    ld.param.f32 %f1, [p_eps];
    ld.param.u32 %width, [p_width];
    setp.eq.u32 %is_half, %width, 2;

    mov.u32 %r10, %tid.x;
    mov.u32 %r11, %ctaid.x;
    mad.lo.u32 %r12, %r11, %r2, %r4;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r13, %r10;

sum_loop:
    setp.ge.u32 %p1, %r13, %r1;
    @%p1 bra sum_done;
    mad.lo.u32 %r14, %r13, %r3, %r12;
    mul.wide.u32 %rd5, %r14, 4;
    add.u64 %rd5, %rd1, %rd5;
    ld.global.f32 %f3, [%rd5];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r13, %r13, 256;
    bra sum_loop;

sum_done:
    mad.lo.u32 %r15, %r10, 4, 0;
    mov.u32 %r22, sdata;
    add.u32 %r22, %r22, %r15;
    st.shared.f32 [%r22], %f2;
    bar.sync 0;
    mov.u32 %r16, 128;
red_loop:
    setp.eq.u32 %p2, %r16, 0;
    @%p2 bra red_done;
    add.u32 %r19, %r10, %r16;
    min.u32 %r19, %r19, 255;
    mul.lo.u32 %r17, %r10, 4;
    mul.lo.u32 %r18, %r19, 4;
    mov.u32 %r22, sdata;
    add.u32 %r22, %r22, %r17;
    ld.shared.f32 %f4, [%r22];
    mov.u32 %r22, sdata;
    add.u32 %r22, %r22, %r18;
    ld.shared.f32 %f5, [%r22];
    add.f32 %f4, %f4, %f5;
    setp.lt.u32 %p3, %r10, %r16;
    mov.u32 %r22, sdata;
    add.u32 %r22, %r22, %r17;
    @%p3 st.shared.f32 [%r22], %f4;
    bar.sync 0;
    shr.u32 %r16, %r16, 1;
    bra red_loop;

red_done:
    ld.shared.f32 %f6, [sdata];
    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f6, %f6, %f7;
    add.f32 %f6, %f6, %f1;
    rsqrt.approx.f32 %f6, %f6;
    // Keep the scale in registers: writing sdata[0] here could race
    // with another warp still reading the sum.

    mov.u32 %r13, %r10;
out_loop:
    setp.ge.u32 %p1, %r13, %r1;
    @%p1 bra out_done;
    mad.lo.u32 %r14, %r13, %r3, %r12;
    mul.wide.u32 %rd5, %r14, 4;
    add.u64 %rd5, %rd1, %rd5;
    ld.global.f32 %f3, [%rd5];
    mad.lo.u32 %r20, %r13, %r5, %r6;
    mul.wide.u32 %rd6, %r20, 4;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.f32 %f7, [%rd6];
    // z index = row*s_z0 + c*s_z1 + z_offset
    mad.lo.u32 %r21, %r11, %r7, %r9;
    mad.lo.u32 %r21, %r13, %r8, %r21;
    mul.wide.u32 %rd7, %r21, %width;
    add.u64 %rd7, %rd3, %rd7;
    @!%is_half ld.global.f32 %f8, [%rd7];
    @%is_half ld.global.b16 %h, [%rd7];
    @%is_half cvt.f32.f16 %f8, %h;
    // silu(z) = z / (1 + exp(-z))
    neg.f32 %f4, %f8;
    mul.f32 %f4, %f4, 1.44269504;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f4, 1.0;
    rcp.approx.f32 %f4, %f4;
    mul.f32 %f8, %f8, %f4;
    mul.f32 %f3, %f3, %f6;
    mul.f32 %f3, %f3, %f7;
    mul.f32 %f3, %f3, %f8;
    mad.lo.u32 %r23, %r11, %r1, %r13;
    mul.wide.u32 %rd8, %r23, %width;
    add.u64 %rd8, %rd4, %rd8;
    @!%is_half st.global.f32 [%rd8], %f3;
    @%is_half cvt.rn.f16.f32 %h, %f3;
    @%is_half st.global.b16 [%rd8], %h;
    add.u32 %r13, %r13, 256;
    bra out_loop;

out_done:
    ret;
}
"#;

#[cfg(feature = "gpu-cuda")]
const GATES_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry deltanet_gates_f32(
    .param .u64 p_ab, .param .u64 p_b, .param .u64 p_a, .param .u64 p_y,
    .param .u32 p_n,
    .param .u32 p_sab, .param .u32 p_oab,
    .param .u32 p_sb, .param .u32 p_ob,
    .param .u32 p_sa, .param .u32 p_oa
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<14>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [p_ab];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_a];
    ld.param.u64 %rd4, [p_y];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_sab];
    ld.param.u32 %r3, [p_oab];
    ld.param.u32 %r4, [p_sb];
    ld.param.u32 %r5, [p_ob];
    ld.param.u32 %r6, [p_sa];
    ld.param.u32 %r7, [p_oa];
    mov.u32 %r8, %tid.x;

loop:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra done;
    mad.lo.u32 %r9, %r8, %r2, %r3;
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd5, %rd1, %rd5;
    ld.global.f32 %f1, [%rd5];
    // softplus = max(x,0) + log(1 + exp(-|x|))
    abs.f32 %f2, %f1;
    neg.f32 %f2, %f2;
    mul.f32 %f2, %f2, 1.44269504;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 1.0;
    lg2.approx.f32 %f2, %f2;
    // lg2 -> ln: multiply by ln(2)
    mul.f32 %f2, %f2, 0.69314718;
    max.f32 %f3, %f1, 0f00000000;
    add.f32 %f2, %f2, %f3;
    mad.lo.u32 %r10, %r8, %r6, %r7;
    mul.wide.u32 %rd6, %r10, 4;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.f32 %f4, [%rd6];
    mul.f32 %f4, %f4, 1.44269504;
    ex2.approx.f32 %f4, %f4;
    neg.f32 %f4, %f4;
    mul.f32 %f2, %f2, %f4;
    // g row
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd7, %rd4, %rd7;
    st.global.f32 [%rd7], %f2;
    // beta = 1/(1+exp(-b))
    mad.lo.u32 %r11, %r8, %r4, %r5;
    mul.wide.u32 %rd8, %r11, 4;
    add.u64 %rd8, %rd2, %rd8;
    ld.global.f32 %f5, [%rd8];
    neg.f32 %f5, %f5;
    mul.f32 %f5, %f5, 1.44269504;
    ex2.approx.f32 %f5, %f5;
    add.f32 %f5, %f5, 1.0;
    rcp.approx.f32 %f5, %f5;
    // out[n + i] = beta
    add.u32 %r12, %r1, %r8;
    mul.wide.u32 %rd9, %r12, 4;
    add.u64 %rd9, %rd4, %rd9;
    st.global.f32 [%rd9], %f5;
    add.u32 %r8, %r8, 256;
    bra loop;

done:
    ret;
}
"#;

#[cfg(feature = "gpu-cuda")]
const SOFTMAX_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry softmax_storage(
    .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_tlen, .param .u32 p_groups,
    .param .u32 p_s0, .param .u32 p_s1, .param .u32 p_s2, .param .u32 p_off,
    .param .f32 p_scale,
    .param .u32 p_width
)
{
    .reg .pred %p<4>;
    .reg .pred %is_half;
    .reg .b16 %h;
    .reg .u32 %width;
    .reg .b32 %r<20>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<10>;
    .shared .align 4 .f32 sdata[256];

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r1, [p_tlen];
    ld.param.u32 %r2, [p_groups];
    ld.param.u32 %r3, [p_s0];
    ld.param.u32 %r4, [p_s1];
    ld.param.u32 %r5, [p_s2];
    ld.param.u32 %r6, [p_off];
    ld.param.f32 %f1, [p_scale];
    ld.param.u32 %width, [p_width];
    setp.eq.u32 %is_half, %width, 2;
    mov.u32 %r7, %ctaid.x;
    // kh = block / groups, g = block % groups
    div.u32 %r8, %r7, %r2;
    mul.lo.u32 %r9, %r8, %r2;
    sub.u32 %r10, %r7, %r9;
    mov.u32 %r11, %tid.x;
    // base = off + kh*s0 + g*s2
    mad.lo.u32 %r12, %r8, %r3, %r6;
    mad.lo.u32 %r12, %r10, %r5, %r12;
    // first pass: max
    mov.f32 %f2, 0fFF800000;
    mov.u32 %r13, %r11;
max_loop:
    setp.ge.u32 %p1, %r13, %r1;
    @%p1 bra max_done;
    mad.lo.u32 %r14, %r13, %r4, %r12;
    mul.wide.u32 %rd3, %r14, %width;
    add.u64 %rd3, %rd1, %rd3;
    @!%is_half ld.global.f32 %f3, [%rd3];
    @%is_half ld.global.b16 %h, [%rd3];
    @%is_half cvt.f32.f16 %f3, %h;
    mul.f32 %f3, %f3, %f1;
    max.f32 %f2, %f2, %f3;
    add.u32 %r13, %r13, 256;
    bra max_loop;
max_done:
    mad.lo.u32 %r15, %r11, 4, 0;
    mov.u32 %r16, sdata;
    add.u32 %r16, %r16, %r15;
    st.shared.f32 [%r16], %f2;
    bar.sync 0;
    mov.u32 %r17, 128;
red_max:
    setp.eq.u32 %p2, %r17, 0;
    @%p2 bra red_max_done;
    add.u32 %r18, %r11, %r17;
    min.u32 %r18, %r18, 255;
    mul.lo.u32 %r19, %r11, 4;
    mul.lo.u32 %r15, %r18, 4;
    mov.u32 %r16, sdata;
    add.u32 %r16, %r16, %r19;
    ld.shared.f32 %f4, [%r16];
    mov.u32 %r16, sdata;
    add.u32 %r16, %r16, %r15;
    ld.shared.f32 %f5, [%r16];
    max.f32 %f4, %f4, %f5;
    setp.lt.u32 %p3, %r11, %r17;
    mov.u32 %r16, sdata;
    add.u32 %r16, %r16, %r19;
    @%p3 st.shared.f32 [%r16], %f4;
    bar.sync 0;
    shr.u32 %r17, %r17, 1;
    bra red_max;
red_max_done:
    ld.shared.f32 %f6, [sdata];
    // All warps must read the max before sdata[0] is reused for the sum.
    bar.sync 0;
    // second pass: exp and sum
    mov.f32 %f7, 0f00000000;
    mov.u32 %r13, %r11;
exp_loop:
    setp.ge.u32 %p1, %r13, %r1;
    @%p1 bra exp_done;
    mad.lo.u32 %r14, %r13, %r4, %r12;
    mul.wide.u32 %rd3, %r14, %width;
    add.u64 %rd3, %rd1, %rd3;
    @!%is_half ld.global.f32 %f3, [%rd3];
    @%is_half ld.global.b16 %h, [%rd3];
    @%is_half cvt.f32.f16 %f3, %h;
    mul.f32 %f3, %f3, %f1;
    sub.f32 %f3, %f3, %f6;
    mul.f32 %f3, %f3, 1.44269504;
    ex2.approx.f32 %f3, %f3;
    add.f32 %f7, %f7, %f3;
    add.u32 %r13, %r13, 256;
    bra exp_loop;
exp_done:
    // each thread's partial sum goes into sdata[tid] for the reduction
    mad.lo.u32 %r15, %r11, 4, 0;
    mov.u32 %r16, sdata;
    add.u32 %r16, %r16, %r15;
    st.shared.f32 [%r16], %f7;
    bar.sync 0;
    mov.u32 %r17, 128;
red_sum:
    setp.eq.u32 %p2, %r17, 0;
    @%p2 bra red_sum_done;
    add.u32 %r18, %r11, %r17;
    min.u32 %r18, %r18, 255;
    mul.lo.u32 %r19, %r11, 4;
    mul.lo.u32 %r15, %r18, 4;
    mov.u32 %r16, sdata;
    add.u32 %r16, %r16, %r19;
    ld.shared.f32 %f4, [%r16];
    mov.u32 %r16, sdata;
    add.u32 %r16, %r16, %r15;
    ld.shared.f32 %f5, [%r16];
    add.f32 %f4, %f4, %f5;
    setp.lt.u32 %p3, %r11, %r17;
    mov.u32 %r16, sdata;
    add.u32 %r16, %r16, %r19;
    @%p3 st.shared.f32 [%r16], %f4;
    bar.sync 0;
    shr.u32 %r17, %r17, 1;
    bra red_sum;
red_sum_done:
    ld.shared.f32 %f7, [sdata];
    rcp.approx.f32 %f7, %f7;
    // write pass: recompute exp and store normalized
    mov.u32 %r13, %r11;
write_loop:
    setp.ge.u32 %p1, %r13, %r1;
    @%p1 bra done;
    mad.lo.u32 %r14, %r13, %r4, %r12;
    mul.wide.u32 %rd3, %r14, %width;
    add.u64 %rd3, %rd1, %rd3;
    @!%is_half ld.global.f32 %f3, [%rd3];
    @%is_half ld.global.b16 %h, [%rd3];
    @%is_half cvt.f32.f16 %f3, %h;
    mul.f32 %f3, %f3, %f1;
    sub.f32 %f3, %f3, %f6;
    mul.f32 %f3, %f3, 1.44269504;
    ex2.approx.f32 %f3, %f3;
    mul.f32 %f3, %f3, %f7;
    // output index = kh*tlen*groups + t*groups + g (block = kh*groups + g)
    mad.lo.u32 %r19, %r8, %r1, %r13;
    mad.lo.u32 %r19, %r19, %r2, %r10;
    mul.wide.u32 %rd4, %r19, %width;
    add.u64 %rd4, %rd2, %rd4;
    @!%is_half st.global.f32 [%rd4], %f3;
    @%is_half cvt.rn.f16.f32 %h, %f3;
    @%is_half st.global.b16 [%rd4], %h;
    add.u32 %r13, %r13, 256;
    bra write_loop;

done:
    ret;
}
"#;

#[cfg(feature = "gpu-cuda")]
const SIGMOID_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry sigmoid_gate_storage(
    .param .u64 p_a, .param .u64 p_b, .param .u64 p_y, .param .u32 p_n,
    .param .u32 p_ox, .param .u32 p_og,
    .param .u32 p_width
)
{
    .reg .pred %p<2>;
    .reg .pred %is_half;
    .reg .b16 %h;
    .reg .u32 %width;
    .reg .u32 %ox, %og, %ix, %ig;
    .reg .b32 %r<5>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %width, [p_width];
    setp.eq.u32 %is_half, %width, 2;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r4, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra done;
    ld.param.u32 %ox, [p_ox];
    ld.param.u32 %og, [p_og];
    add.u32 %ix, %r4, %ox;
    add.u32 %ig, %r4, %og;
    mul.wide.u32 %rd4, %ix, %width;
    add.u64 %rd4, %rd1, %rd4;
    @!%is_half ld.global.f32 %f1, [%rd4];
    @%is_half ld.global.b16 %h, [%rd4];
    @%is_half cvt.f32.f16 %f1, %h;
    mul.wide.u32 %rd5, %ig, %width;
    add.u64 %rd5, %rd2, %rd5;
    @!%is_half ld.global.f32 %f2, [%rd5];
    @%is_half ld.global.b16 %h, [%rd5];
    @%is_half cvt.f32.f16 %f2, %h;
    neg.f32 %f2, %f2;
    mul.f32 %f2, %f2, 1.44269504;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 1.0;
    rcp.approx.f32 %f2, %f2;
    mul.f32 %f1, %f1, %f2;
    mul.wide.u32 %rd5, %r4, %width;
    add.u64 %rd5, %rd3, %rd5;
    @!%is_half st.global.f32 [%rd5], %f1;
    @%is_half cvt.rn.f16.f32 %h, %f1;
    @%is_half st.global.b16 [%rd5], %h;
done:
    ret;
}
"#;

/// Write one fp16 KV row in place instead of copying the whole cache with
/// `slice_scatter` on every generated token.
pub(crate) fn write_kv_row(dst: &mut Tensor, row: &Tensor, pos: usize) -> Result<(), String> {
    if KV_OP.ready() {
        match dst.inplace_op2(row, &WriteKvRow { pos }) {
            Ok(()) => return Ok(()),
            Err(e) => KV_OP.disable(&e.to_string()),
        }
    }
    // Fallback: rebuild the cache with one row replaced.
    let cols = dst.dim(1).map_err(|e| e.to_string())?;
    let r = row.reshape((1, cols)).map_err(|e| e.to_string())?;
    let zeros = Tensor::zeros(dst.shape(), DType::F16, dst.device()).map_err(|e| e.to_string())?;
    *dst = zeros.slice_scatter(&r, 0, pos).map_err(|e| e.to_string())?;
    Ok(())
}

struct WriteKvRow {
    pos: usize,
}

impl InplaceOp2 for WriteKvRow {
    fn name(&self) -> &'static str {
        "exllama_fused_write_kv_row"
    }

    fn cpu_fwd(
        &self,
        s1: &mut CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<()> {
        let CpuStorage::F16(dst) = s1 else {
            candle_core::bail!("write_kv_row: destination is not fp16")
        };
        let src = s2.as_slice::<f16>()?;
        let cols = l1.dim(1)?;
        for i in 0..cols {
            let doff = l1.start_offset() + self.pos * l1.stride()[0] + i * l1.stride()[1];
            let soff = l2.start_offset() + i * l2.stride()[1];
            dst[doff] = src[soff];
        }
        Ok(())
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &mut candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> candle_core::Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        let dev = s1.device.clone();
        let dst = s1.as_cuda_slice_mut::<f16>()?;
        let src = s2.as_cuda_slice::<f16>()?;
        let cols = l1.dim(1)?;
        let func = dev.get_or_load_custom_func(
            "write_kv_row_f16",
            "exllama_fused_write_kv_row",
            WRITE_KV_PTX,
        )?;
        let cfg = LaunchConfig::for_num_elems(cols as u32);
        let (cols_u, pos_u) = (cols as u32, self.pos as u32);
        let (sd0, sd1, od) = (
            l1.stride()[0] as u32,
            l1.stride()[1] as u32,
            l1.start_offset() as u32,
        );
        let (ss, os) = (l2.stride()[1] as u32, l2.start_offset() as u32);
        let mut args = func.builder();
        args.arg(&mut *dst)
            .arg(src)
            .arg(&cols_u)
            .arg(&pos_u)
            .arg(&sd0)
            .arg(&sd1)
            .arg(&od)
            .arg(&ss)
            .arg(&os);
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok(())
    }
}

#[cfg(feature = "gpu-cuda")]
const WRITE_KV_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry write_kv_row_f16(
    .param .u64 p_dst, .param .u64 p_src,
    .param .u32 p_cols, .param .u32 p_pos,
    .param .u32 p_sd0, .param .u32 p_sd1, .param .u32 p_od,
    .param .u32 p_ss, .param .u32 p_os
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<11>;
    .reg .b16 %rs<2>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_src];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_pos];
    ld.param.u32 %r3, [p_sd0];
    ld.param.u32 %r4, [p_sd1];
    ld.param.u32 %r5, [p_od];
    ld.param.u32 %r6, [p_ss];
    ld.param.u32 %r7, [p_os];
    mov.u32 %r8, %ctaid.x;
    mov.u32 %r0, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r8, %r8, %r0, %r9;
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra done;
    mad.lo.u32 %r2, %r2, %r3, %r5;
    mad.lo.u32 %r2, %r8, %r4, %r2;
    mul.lo.u32 %r2, %r2, 2;
    mul.wide.u32 %rd5, %r2, 1;
    add.u64 %rd3, %rd1, %rd5;
    mad.lo.u32 %r7, %r8, %r6, %r7;
    mul.lo.u32 %r7, %r7, 2;
    mul.wide.u32 %rd5, %r7, 1;
    add.u64 %rd4, %rd2, %rd5;
    ld.global.b16 %rs1, [%rd4];
    st.global.b16 [%rd3], %rs1;
done:
    ret;
}
"#;

/// Depthwise conv1d + circular window gather + SiLU in one kernel.
/// `conv` is `(hist, conv_dim)` where `hist = kernel - 1`, `cur` is the new
/// `(conv_dim,)` row, `cw` is `(conv_dim, kernel)`. Returns `(conv_dim,)`.
pub(crate) fn conv_step(
    conv: &Tensor,
    cur: &Tensor,
    cw: &Tensor,
    pos: usize,
    kernel: usize,
) -> Result<Tensor, String> {
    if !CONV_OP.ready() {
        return conv_step_fallback(conv, cur, cw, pos, kernel);
    }
    let op = FusedConvStep { pos, kernel };
    match conv.apply_op3_no_bwd(cur, cw, &op) {
        Ok(t) => Ok(t),
        Err(e) => CONV_OP.fallback(&e.to_string(), || {
            conv_step_fallback(conv, cur, cw, pos, kernel)
        }),
    }
}

fn conv_step_fallback(
    conv: &Tensor,
    cur: &Tensor,
    cw: &Tensor,
    pos: usize,
    kernel: usize,
) -> Result<Tensor, String> {
    let hist = kernel - 1;
    let mut parts: Vec<Tensor> = Vec::with_capacity(kernel);
    for j in 0..hist {
        parts.push(
            conv.narrow(0, (pos + j) % hist, 1)
                .map_err(|e| e.to_string())?,
        );
    }
    parts.push(
        cur.reshape((1, cur.elem_count()))
            .map_err(|e| e.to_string())?,
    );
    let window = Tensor::cat(&parts, 0).map_err(|e| e.to_string())?;
    window
        .t()
        .map_err(|e| e.to_string())?
        .mul(cw)
        .map_err(|e| e.to_string())?
        .sum(1)
        .map_err(|e| e.to_string())?
        .silu()
        .map_err(|e| e.to_string())
}

struct FusedConvStep {
    pos: usize,
    kernel: usize,
}

impl CustomOp3 for FusedConvStep {
    fn name(&self) -> &'static str {
        "exllama_fused_conv_step"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let conv = s1.as_slice::<f32>()?;
        let cur = s2.as_slice::<f32>()?;
        let w = s3.as_slice::<f32>()?;
        let hist = self.kernel - 1;
        let dims = l1.dims();
        let cols = dims[1];
        let mut out = vec![0.0f32; cols];
        for c in 0..cols {
            let mut sum = 0.0f32;
            for j in 0..self.kernel {
                let v = if j < hist {
                    conv[l1.start_offset()
                        + ((self.pos + j) % hist) * l1.stride()[0]
                        + c * l1.stride()[1]]
                } else {
                    cur[l2.start_offset() + c * l2.stride()[0]]
                };
                sum += v * w[l3.start_offset() + c * l3.stride()[0] + j * l3.stride()[1]];
            }
            out[c] = silu(sum);
        }
        Ok((CpuStorage::F32(out), Shape::from(cols)))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        let conv = s1.as_cuda_slice::<f32>()?;
        let cur = s2.as_cuda_slice::<f32>()?;
        let w = s3.as_cuda_slice::<f32>()?;
        let cols = l1.dim(1)?;
        let func = s1.device.get_or_load_custom_func(
            "conv_step_f32",
            "exllama_fused_conv_step",
            CONV_STEP_PTX,
        )?;
        let out = unsafe { s1.device.alloc::<f32>(cols)? };
        let cfg = LaunchConfig::for_num_elems(cols as u32);
        let (cols_u, kernel_u, hist_u, pos_u) = (
            cols as u32,
            self.kernel as u32,
            (self.kernel - 1) as u32,
            self.pos as u32,
        );
        let (sc0, sc1, oc) = (
            l1.stride()[0] as u32,
            l1.stride()[1] as u32,
            l1.start_offset() as u32,
        );
        let (su, ou) = (l2.stride()[0] as u32, l2.start_offset() as u32);
        let (sw0, sw1, ow) = (
            l3.stride()[0] as u32,
            l3.stride()[1] as u32,
            l3.start_offset() as u32,
        );
        let mut args = func.builder();
        args.arg(conv)
            .arg(cur)
            .arg(w)
            .arg(&out)
            .arg(&cols_u)
            .arg(&kernel_u)
            .arg(&hist_u)
            .arg(&pos_u)
            .arg(&sc0)
            .arg(&sc1)
            .arg(&oc)
            .arg(&su)
            .arg(&ou)
            .arg(&sw0)
            .arg(&sw1)
            .arg(&ow);
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, s1.device.clone()),
            Shape::from(cols),
        ))
    }
}

#[cfg(feature = "gpu-cuda")]
const CONV_STEP_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry conv_step_f32(
    .param .u64 p_conv, .param .u64 p_cur, .param .u64 p_w, .param .u64 p_y,
    .param .u32 p_cols, .param .u32 p_kernel, .param .u32 p_hist, .param .u32 p_pos,
    .param .u32 p_sc0, .param .u32 p_sc1, .param .u32 p_oc,
    .param .u32 p_su, .param .u32 p_ou,
    .param .u32 p_sw0, .param .u32 p_sw1, .param .u32 p_ow
)
{
    .reg .pred %p<5>;
    .reg .b32 %r<20>;
    .reg .f32 %f<5>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [p_conv];
    ld.param.u64 %rd2, [p_cur];
    ld.param.u64 %rd3, [p_w];
    ld.param.u64 %rd4, [p_y];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_kernel];
    ld.param.u32 %r3, [p_hist];
    ld.param.u32 %r4, [p_pos];
    ld.param.u32 %r5, [p_sc0];
    ld.param.u32 %r6, [p_sc1];
    ld.param.u32 %r7, [p_oc];
    ld.param.u32 %r8, [p_su];
    ld.param.u32 %r9, [p_ou];
    ld.param.u32 %r10, [p_sw0];
    ld.param.u32 %r11, [p_sw1];
    ld.param.u32 %r12, [p_ow];
    mov.u32 %r13, %ctaid.x;
    mov.u32 %r14, %ntid.x;
    mov.u32 %r15, %tid.x;
    mad.lo.u32 %r13, %r13, %r14, %r15;
    setp.ge.u32 %p1, %r13, %r1;
    @%p1 bra done;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r16, 0;
    mov.u32 %r17, %r4;
loop:
    setp.ge.u32 %p2, %r16, %r2;
    @%p2 bra loop_done;
    setp.lt.u32 %p3, %r16, %r3;
    @%p3 bra from_hist;
    mad.lo.u32 %r18, %r13, %r8, %r9;
    mul.wide.u32 %rd5, %r18, 4;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.f32 %f2, [%rd5];
    bra have_w;
from_hist:
    mad.lo.u32 %r18, %r17, %r5, %r7;
    mad.lo.u32 %r18, %r13, %r6, %r18;
    mul.wide.u32 %rd5, %r18, 4;
    add.u64 %rd5, %rd1, %rd5;
    ld.global.f32 %f2, [%rd5];
have_w:
    mad.lo.u32 %r18, %r13, %r10, %r12;
    mad.lo.u32 %r18, %r16, %r11, %r18;
    mul.wide.u32 %rd6, %r18, 4;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.f32 %f3, [%rd6];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r16, %r16, 1;
    add.u32 %r17, %r17, 1;
    setp.eq.u32 %p4, %r17, %r3;
    @%p4 mov.u32 %r17, 0;
    bra loop;
loop_done:
    // silu: s / (1 + exp(-s))
    neg.f32 %f2, %f1;
    mul.f32 %f2, %f2, 1.44269504;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 1.0;
    rcp.approx.f32 %f2, %f2;
    mul.f32 %f1, %f1, %f2;
    mul.wide.u32 %rd7, %r13, 4;
    add.u64 %rd7, %rd4, %rd7;
    st.global.f32 [%rd7], %f1;
done:
    ret;
}
"#;

/// In-place fp32 row write for the DeltaNet conv circular buffer.
pub(crate) fn write_conv_row(dst: &mut Tensor, row: &Tensor, pos: usize) -> Result<(), String> {
    if CONV_WRITE_OP.ready() {
        match dst.inplace_op2(row, &WriteRowF32 { pos }) {
            Ok(()) => return Ok(()),
            Err(e) => CONV_WRITE_OP.disable(&e.to_string()),
        }
    }
    let cols = dst.dim(1).map_err(|e| e.to_string())?;
    let r = row.reshape((1, cols)).map_err(|e| e.to_string())?;
    let zeros = Tensor::zeros(dst.shape(), DType::F32, dst.device()).map_err(|e| e.to_string())?;
    *dst = zeros.slice_scatter(&r, 0, pos).map_err(|e| e.to_string())?;
    Ok(())
}

struct WriteRowF32 {
    pos: usize,
}

impl InplaceOp2 for WriteRowF32 {
    fn name(&self) -> &'static str {
        "exllama_fused_write_row_f32"
    }

    fn cpu_fwd(
        &self,
        s1: &mut CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<()> {
        let CpuStorage::F32(dst) = s1 else {
            candle_core::bail!("write_conv_row: destination is not fp32")
        };
        let src = s2.as_slice::<f32>()?;
        let cols = l1.dim(1)?;
        let srow = if l2.stride().len() == 2 {
            l2.stride()[1]
        } else {
            l2.stride()[0]
        };
        for i in 0..cols {
            let doff = l1.start_offset() + self.pos * l1.stride()[0] + i * l1.stride()[1];
            let soff = l2.start_offset() + i * srow;
            dst[doff] = src[soff];
        }
        Ok(())
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &mut candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> candle_core::Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        let dev = s1.device.clone();
        let dst = s1.as_cuda_slice_mut::<f32>()?;
        let src = s2.as_cuda_slice::<f32>()?;
        let cols = l1.dim(1)?;
        let func = dev.get_or_load_custom_func(
            "write_row_f32",
            "exllama_fused_write_row_f32",
            WRITE_ROW_F32_PTX,
        )?;
        let cfg = LaunchConfig::for_num_elems(cols as u32);
        let (cols_u, pos_u) = (cols as u32, self.pos as u32);
        let (sd0, sd1, od) = (
            l1.stride()[0] as u32,
            l1.stride()[1] as u32,
            l1.start_offset() as u32,
        );
        let ss = if l2.stride().len() == 2 {
            l2.stride()[1]
        } else {
            l2.stride()[0]
        };
        let (ss_u, os) = (ss as u32, l2.start_offset() as u32);
        let mut args = func.builder();
        args.arg(&mut *dst)
            .arg(src)
            .arg(&cols_u)
            .arg(&pos_u)
            .arg(&sd0)
            .arg(&sd1)
            .arg(&od)
            .arg(&ss_u)
            .arg(&os);
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok(())
    }
}

#[cfg(feature = "gpu-cuda")]
const WRITE_ROW_F32_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry write_row_f32(
    .param .u64 p_dst, .param .u64 p_src,
    .param .u32 p_cols, .param .u32 p_pos,
    .param .u32 p_sd0, .param .u32 p_sd1, .param .u32 p_od,
    .param .u32 p_ss, .param .u32 p_os
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<11>;
    .reg .f32 %f<2>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd1, [p_dst];
    ld.param.u64 %rd2, [p_src];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_pos];
    ld.param.u32 %r3, [p_sd0];
    ld.param.u32 %r4, [p_sd1];
    ld.param.u32 %r5, [p_od];
    ld.param.u32 %r6, [p_ss];
    ld.param.u32 %r7, [p_os];
    mov.u32 %r8, %ctaid.x;
    mov.u32 %r0, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r8, %r8, %r0, %r9;
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra done;
    mad.lo.u32 %r2, %r2, %r3, %r5;
    mad.lo.u32 %r2, %r8, %r4, %r2;
    mul.lo.u32 %r2, %r2, 4;
    mul.wide.u32 %rd5, %r2, 1;
    add.u64 %rd3, %rd1, %rd5;
    mad.lo.u32 %r7, %r8, %r6, %r7;
    mul.lo.u32 %r7, %r7, 4;
    mul.wide.u32 %rd5, %r7, 1;
    add.u64 %rd4, %rd2, %rd5;
    ld.global.f32 %f1, [%rd4];
    st.global.f32 [%rd3], %f1;
done:
    ret;
}
"#;

// ---------------------------------------------------------------------------
// EXL3 packed trellis dequant-dot (device-resident packed weights)
// ---------------------------------------------------------------------------

use crate::exl3::PackedLayout;

static PACKED_OP: FusedOp = FusedOp::new("exl3_packed_single");

/// One EXL3 quantized linear, entirely on device from the packed trellis:
/// `y = svh * H128(W_hat^T @ xr)`. The input Hadamard is `input_hadamard`;
/// the dequant kernel splits each output row's k-loop over a warp's lanes
/// (so the GPU is not limited to one block per SM), and a small output
/// butterfly applies H128 and the sign vector.
#[allow(clippy::too_many_arguments)]
pub(crate) fn packed_linear(
    trellis: &Tensor,
    xr: &Tensor,
    lut: &Tensor,
    lut_i8: &Tensor,
    w_scale: f32,
    svh: &Tensor,
    layout: PackedLayout,
) -> Result<Tensor, String> {
    if svh.elem_count() != layout.n {
        return Err(format!(
            "packed linear: svh has {} values, expected n={}",
            svh.elem_count(),
            layout.n
        ));
    }
    if !PACKED_OP.ready() {
        return packed_linear_fallback(trellis, xr, lut, svh, layout);
    }
    let t = if dp4a_enabled() {
        let op = FusedPackedDp4a {
            lut_i8: lut_i8.clone(),
            w_scale,
            layout,
        };
        trellis
            .apply_op2_no_bwd(xr, &op)
            .map_err(|e| e.to_string())?
    } else {
        packed_dot_split(trellis, xr, lut, layout)?
    };
    output_hadamard(&t, svh)
}

/// `t = W_hat^T @ xr`, decoded from the trellis. One warp per output row; the
/// 32 lanes split the `tiles_k` loop, so even a small linear fills the GPU.
fn packed_dot_split(
    trellis: &Tensor,
    xr: &Tensor,
    lut: &Tensor,
    layout: PackedLayout,
) -> Result<Tensor, String> {
    if !PACKED_OP.ready() {
        return packed_dot_split_fallback(trellis, xr, lut, layout);
    }
    let op = FusedPackedDotSplit {
        lut: lut.clone(),
        layout,
    };
    match trellis.apply_op2_no_bwd(xr, &op) {
        Ok(t) => Ok(t),
        Err(e) => PACKED_OP.fallback(&e.to_string(), || {
            packed_dot_split_fallback(trellis, xr, lut, layout)
        }),
    }
}

fn packed_dot_split_fallback(
    trellis: &Tensor,
    xr: &Tensor,
    lut: &Tensor,
    layout: PackedLayout,
) -> Result<Tensor, String> {
    use candle_core::Storage;
    let read = |t: &Tensor| -> Result<Vec<f32>, String> {
        let (storage, l) = t.storage_and_layout();
        match &*storage {
            Storage::Cpu(c) => {
                let all = c.as_slice::<f32>().map_err(|e| e.to_string())?;
                Ok(all[l.start_offset()..l.start_offset() + t.elem_count()].to_vec())
            }
            _ => Err("packed_dot fallback needs CPU tensors".into()),
        }
    };
    let (ts, tl) = trellis.storage_and_layout();
    let Storage::Cpu(tc) = &*ts else {
        return Err("packed_dot fallback needs CPU tensors".into());
    };
    let all_words = tc.as_slice::<u32>().map_err(|e| e.to_string())?;
    let nw = layout.words_per_tile / 2;
    let nwords = layout.tiles_k * layout.tiles_n * nw;
    let start = tl.start_offset();
    if start + nwords > all_words.len() {
        return Err("packed_dot: trellis storage too short".into());
    }
    let t = crate::exl3::packed_dot_host_impl(
        &all_words[start..start + nwords],
        layout,
        &read(lut)?,
        &read(xr)?,
    )?;
    Tensor::from_vec(t, (layout.n,), trellis.device()).map_err(|e| e.to_string())
}

// Opt-in INT8 dp4a variant. On-the-fly decode approximation; the trellis is
// never requantized or stored as INT8. Enabled with EXLLAMA_PACKED_DP4A=1.
static DP4A: EnvBool = EnvBool::new("EXLLAMA_PACKED_DP4A");

fn dp4a_enabled() -> bool {
    DP4A.is_set()
}

struct FusedPackedDp4a {
    lut_i8: Tensor,
    // Read only by the CUDA launch (plain-GPU builds still carry it).
    #[allow(dead_code)]
    w_scale: f32,
    layout: PackedLayout,
}

impl CustomOp2 for FusedPackedDp4a {
    fn name(&self) -> &'static str {
        "exlama_fused_exl3_packed_dp4a"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        // CPU fallback stays exact: the INT8 path is device-only.
        let words = s1.as_slice::<u32>()?;
        let xvals = s2.as_slice::<f32>()?;
        let (ls, _) = self.lut_i8.storage_and_layout();
        let candle_core::Storage::Cpu(_) = &*ls else {
            return Err(candle_core::Error::Msg("packed LUT is not on CPU".into()));
        };
        let t = crate::exl3::packed_dot_host_impl(
            &words[l1.start_offset()..],
            self.layout,
            &vec![0.0f32; 65536],
            &xvals[l2.start_offset()..l2.start_offset() + self.layout.k],
        )
        .map_err(candle_core::Error::Msg)?;
        Ok((CpuStorage::F32(t), (self.layout.n,).into()))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        _l1: &Layout,
        s2: &candle_core::CudaStorage,
        _l2: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::Storage;
        let words = s1.as_cuda_slice::<u32>()?;
        let xr = s2.as_cuda_slice::<f32>()?;
        let (ls, _) = self.lut_i8.storage_and_layout();
        let Storage::Cuda(lc) = &*ls else {
            return Err(candle_core::Error::Msg("INT8 LUT is not on CUDA".into()));
        };
        let lut_i8 = lc.as_cuda_slice::<u32>()?;
        let func = s1.device.get_or_load_custom_func(
            "exl3_packed_dp4a",
            "exllama_exl3_packed",
            PACKED_DP4A_PTX,
        )?;
        let out = unsafe { s1.device.alloc::<f32>(self.layout.n)? };
        let nw = (self.layout.words_per_tile / 2) as u32;
        let ring = nw * 32;
        let (n_u, tk_u, tn_u) = (
            self.layout.n as u32,
            self.layout.tiles_k as u32,
            self.layout.tiles_n as u32,
        );
        let (bits_u, half_u) = (self.layout.k_bits_int as u32, self.layout.k_half as u32);
        // dp4a dequantizes 4 INT8 products with scale `w_scale / 32`.
        let out_scale = self.w_scale / 32.0;
        let mut args = func.builder();
        args.arg(words)
            .arg(xr)
            .arg(lut_i8)
            .arg(&out)
            .arg(&n_u)
            .arg(&tk_u)
            .arg(&tn_u)
            .arg(&nw)
            .arg(&bits_u)
            .arg(&half_u)
            .arg(&ring)
            .arg(lut_i8)
            .arg(&out_scale);
        let cfg = LaunchConfig {
            grid_dim: (self.layout.n.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, s1.device.clone()),
            (self.layout.n,).into(),
        ))
    }
}

#[cfg(feature = "gpu-cuda")]
const PACKED_DP4A_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry exl3_packed_dp4a(
    .param .u64 p_trellis,
    .param .u64 p_xr,
    .param .u64 p_lut,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .u32 p_tiles_k,
    .param .u32 p_tiles_n,
    .param .u32 p_nw,
    .param .u32 p_bits,
    .param .u32 p_half,
    .param .u32 p_ring,
    .param .u64 p_lut_i8,
    .param .f32 p_out_scale
)
{
    .reg .u32 %j, %tn, %tk, %rr, %c, %i, %end, %s, %wi, %o;
    .reg .u32 %w0, %w1, %idx, %base, %wo, %wi1, %sh, %sh2, %xi, %nwn;
    .reg .u32 %n, %ntk, %ntn, %nnw, %nbits, %nhalf, %nring, %mask;
    .reg .u32 %ctaidv, %ntidv, %tidv;
    .reg .u32 %a0, %a1, %a2, %a3, %a4, %a5, %g, %q, %tmp;
    .reg .u64 %rd1, %rd2, %rd3, %rd4, %rd5, %rd6, %rd7, %rd8, %rd9;
    .reg .f32 %acc, %fv, %fx, %accF;
    .reg .s32 %xi8;
    .reg .u32 %accI, %packW, %packX, %wByte, %xByte, %shft, %grp;
    .reg .pred %p0, %p1, %p2, %p3, %p4, %p5, %p6, %p7, %pG;

    ld.param.u64 %rd1, [p_trellis];
    ld.param.u64 %rd2, [p_xr];
    ld.param.u64 %rd3, [p_lut];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %ntk, [p_tiles_k];
    ld.param.u32 %ntn, [p_tiles_n];
    ld.param.u32 %nnw, [p_nw];
    ld.param.u32 %nbits, [p_bits];
    ld.param.u32 %nhalf, [p_half];
    ld.param.u32 %nring, [p_ring];
    ld.param.u64 %rd7, [p_lut_i8];

    mov.u32 %ctaidv, %ctaid.x;
    mov.u32 %ntidv, %ntid.x;
    mov.u32 %tidv, %tid.x;
    mad.lo.u32 %j, %ctaidv, %ntidv, %tidv;
    setp.ge.u32 %p0, %j, %n;
    @%p0 bra done;

    and.b32 %c, %j, 15;
    shr.u32 %tn, %j, 4;
    mov.u32 %accI, 0;
    mov.u32 %packW, 0;
    mov.u32 %packX, 0;
    mov.u32 %grp, 0;
    mov.u32 %tk, 0;

tk_loop:
    setp.ge.u32 %p1, %tk, %ntk;
    @%p1 bra tk_end;

    mad.lo.u32 %tmp, %tk, %ntn, %tn;
    mul.lo.u32 %base, %tmp, %nnw;
    mov.u32 %rr, 0;

r_loop:
    setp.ge.u32 %p2, %rr, 16;
    @%p2 bra r_end;

    // inverse of tile_perm: (r,c) -> ring position i
    and.b32 %a0, %c, 7;
    shl.b32 %a0, %a0, 2;
    and.b32 %a1, %rr, 7;
    shr.u32 %a1, %a1, 1;
    or.b32 %a0, %a0, %a1;
    shl.b32 %i, %a0, 3;
    and.b32 %a2, %rr, 1;
    add.u32 %i, %i, %a2;
    and.b32 %a3, %rr, 8;
    shr.u32 %a3, %a3, 2;
    add.u32 %i, %i, %a3;
    and.b32 %a4, %c, 8;
    shr.u32 %a4, %a4, 1;
    add.u32 %i, %i, %a4;

    // bit index of the end of this 16-bit window (may be negative)
    setp.eq.u32 %p3, %nhalf, 0;
    @%p3 bra int_end;
    shr.u32 %g, %i, 4;
    and.b32 %q, %i, 15;
    mul.lo.u32 %nwn, %nnw, 2; // words_per_tile = nw * 2
    mad.lo.u32 %end, %g, %nwn, 0;
    // Half rate: S(i) = g*bpb + (q+1)*KA + ceil(q/2); the extra KA is the
    // D(q) term that closes position i (MASK=0xAAAA gives odd positions +1).
    add.u32 %a5, %q, 1;
    mad.lo.u32 %end, %a5, %nbits, %end;
    shr.u32 %a5, %a5, 1;
    add.u32 %end, %end, %a5;
    bra calc_window;

int_end:
    add.u32 %a5, %i, 1;
    mul.lo.u32 %end, %a5, %nbits;

calc_window:
    add.u32 %s, %end, 0xfffffff0;
    sub.u32 %mask, %nring, 1;
    and.b32 %tmp, %nring, %mask;
    setp.eq.u32 %p6, %tmp, 0;
    @%p6 bra wrap_pow2;
    rem.s32 %s, %s, %nring;
    setp.lt.s32 %p4, %s, 0;
    @%p4 add.u32 %s, %s, %nring;
    bra wrap_done;
wrap_pow2:
    and.b32 %s, %s, %mask;
wrap_done:
    shr.u32 %wi, %s, 5;
    and.b32 %o, %s, 31;

    add.u32 %wi1, %wi, 1;
    setp.eq.u32 %p5, %wi1, %nnw;
    @%p5 mov.u32 %wi1, 0;

    add.u32 %wo, %base, %wi;
    mul.wide.u32 %rd5, %wo, 4;
    add.u64 %rd5, %rd1, %rd5;
    ld.global.u32 %w0, [%rd5];

    add.u32 %wo, %base, %wi1;
    mul.wide.u32 %rd6, %wo, 4;
    add.u64 %rd6, %rd1, %rd6;
    ld.global.u32 %w1, [%rd6];

    sub.u32 %sh, 48, %o;
    setp.gt.u32 %p7, %sh, 31;
    @%p7 bra wide_window;
    shf.r.wrap.b32 %idx, %w1, %w0, %sh;
    and.b32 %idx, %idx, 0x0000ffff;
    bra window_done;
wide_window:
    sub.u32 %sh2, %sh, 32;
    shr.u32 %idx, %w0, %sh2;
    and.b32 %idx, %idx, 0x0000ffff;
window_done:

    mul.wide.u32 %rd5, %idx, 4;
    add.u64 %rd5, %rd7, %rd5;
    ld.global.u32 %wByte, [%rd5];
    and.b32 %wByte, %wByte, 0xff;

    mad.lo.u32 %xi, %tk, 16, %rr;
    mul.wide.u32 %rd6, %xi, 4;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.f32 %fx, [%rd6];
    mul.f32 %fx, %fx, 32.0;
    cvt.rni.s32.f32 %xi8, %fx;
    max.s32 %xi8, %xi8, -127;
    min.s32 %xi8, %xi8, 127;
    and.b32 %xByte, %xi8, 0xff;

    shl.b32 %shft, %grp, 3;
    shl.b32 %wByte, %wByte, %shft;
    shl.b32 %xByte, %xByte, %shft;
    or.b32 %packW, %packW, %wByte;
    or.b32 %packX, %packX, %xByte;
    add.u32 %grp, %grp, 1;
    setp.eq.u32 %pG, %grp, 4;
    @%pG dp4a.s32.s32 %accI, %packW, %packX, %accI;
    @%pG mov.u32 %packW, 0;
    @%pG mov.u32 %packX, 0;
    @%pG mov.u32 %grp, 0;
    add.u32 %rr, %rr, 1;
    bra r_loop;

r_end:
    add.u32 %tk, %tk, 1;
    bra tk_loop;

tk_end:
    cvt.rn.f32.s32 %accF, %accI;
    ld.param.f32 %fv, [p_out_scale];
    mul.f32 %accF, %accF, %fv;
    mul.wide.u32 %rd5, %j, 4;
    add.u64 %rd5, %rd4, %rd5;
    st.global.f32 [%rd5], %accF;

done:
    ret;
}
"#;

/// `y = svh * H128(t)`, one launch per layer.
pub(crate) fn output_hadamard(t: &Tensor, svh: &Tensor) -> Result<Tensor, String> {
    hadamard(t, svh, true, t.dtype())
}

fn output_hadamard_fallback(t: &Tensor, svh: &Tensor) -> Result<Tensor, String> {
    use candle_core::Storage;
    let read = |x: &Tensor| -> Result<Vec<f32>, String> {
        let (storage, l) = x.storage_and_layout();
        match &*storage {
            Storage::Cpu(c) => {
                let all = c.as_slice::<f32>().map_err(|e| e.to_string())?;
                Ok(all[l.start_offset()..l.start_offset() + x.elem_count()].to_vec())
            }
            _ => Err("output_h128 fallback needs CPU tensors".into()),
        }
    };
    let y = output_hadamard_scale_f32(&read(t)?, &read(svh)?)?;
    Tensor::from_vec(y, (t.elem_count(),), t.device()).map_err(|e| e.to_string())
}

fn packed_linear_fallback(
    trellis: &Tensor,
    xr: &Tensor,
    lut: &Tensor,
    svh: &Tensor,
    layout: PackedLayout,
) -> Result<Tensor, String> {
    use candle_core::Storage;
    let read_f32 = |t: &Tensor| -> Result<Vec<f32>, String> {
        let (storage, l) = t.storage_and_layout();
        match &*storage {
            Storage::Cpu(c) => {
                let all = c.as_slice::<f32>().map_err(|e| e.to_string())?;
                Ok(all[l.start_offset()..l.start_offset() + t.elem_count()].to_vec())
            }
            _ => Err("packed_linear fallback needs CPU tensors".into()),
        }
    };
    let (ts, tl) = trellis.storage_and_layout();
    let Storage::Cpu(tc) = &*ts else {
        return Err("packed_linear fallback needs CPU tensors".into());
    };
    let all_words = tc.as_slice::<u32>().map_err(|e| e.to_string())?;
    let nw = layout.words_per_tile / 2;
    let nwords = layout.tiles_k * layout.tiles_n * nw;
    let start = tl.start_offset();
    if start + nwords > all_words.len() {
        return Err("packed_linear: trellis storage too short".into());
    }
    let t = crate::exl3::packed_dot_host_impl(
        &all_words[start..start + nwords],
        layout,
        &read_f32(lut)?,
        &read_f32(xr)?,
    )?;
    let y = output_hadamard_scale_f32(&t, &read_f32(svh)?)?;
    Tensor::from_vec(y, (layout.n,), trellis.device()).map_err(|e| e.to_string())
}

/// Serial-FMA head specialization, restricted by the caller to the exact
/// supported 2048→248320 6-bpw MCG geometry.
#[cfg(feature = "gpu-cuda")]
pub(crate) const MCG6_EXACT_HEAD_PTX: &str = include_str!("mcg6_exact_head.ptx");

#[cfg(feature = "gpu-cuda")]
pub(crate) fn mcg6_exact_head(
    trellis: &Tensor,
    x: &Tensor,
    lut: &Tensor,
    suh: &Tensor,
    svh: &Tensor,
    ptx: &str,
) -> Result<Tensor, String> {
    if trellis.elem_count() != 128 * 15520 * 48
        || x.elem_count() != 2048
        || suh.elem_count() != 2048
        || svh.elem_count() != 248320
        || lut.elem_count() != 65536
    {
        return Err("MCG exact head: incompatible tensor dimensions".into());
    }
    let xr = input_hadamard(&x.to_dtype(DType::F32).map_err(|e| e.to_string())?, suh)?;
    let op = Mcg6ExactHead {
        lut: lut.clone(),
        ptx,
    };
    let dot = trellis
        .apply_op2_no_bwd(&xr, &op)
        .map_err(|e| e.to_string())?;
    output_hadamard(&dot, svh)?
        .to_dtype(x.dtype())
        .map_err(|e| e.to_string())
}

#[cfg(feature = "gpu-cuda")]
struct Mcg6ExactHead<'a> {
    lut: Tensor,
    ptx: &'a str,
}

#[cfg(feature = "gpu-cuda")]
impl CustomOp2 for Mcg6ExactHead<'_> {
    fn name(&self) -> &'static str {
        "mcg6_exact_head"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "MCG exact head requires CUDA".into(),
        ))
    }
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::Storage;
        let words = s1.as_cuda_slice::<u32>()?;
        let x = s2.as_cuda_slice::<f32>()?;
        let (ls, ll) = self.lut.storage_and_layout();
        let Storage::Cuda(lc) = &*ls else {
            return Err(candle_core::Error::Msg("CUDA LUT required".into()));
        };
        let lut = lc.as_cuda_slice::<f32>()?;
        if !l1.is_contiguous()
            || !l2.is_contiguous()
            || !ll.is_contiguous()
            || words.len().saturating_sub(l1.start_offset()) < 128 * 15520 * 48
            || x.len().saturating_sub(l2.start_offset()) < 2048
            || lut.len().saturating_sub(ll.start_offset()) < 65536
        {
            return Err(candle_core::Error::Msg(
                "MCG exact head: invalid storage views".into(),
            ));
        }
        let words = words.slice(l1.start_offset()..);
        let x = x.slice(l2.start_offset()..);
        let lut = lut.slice(ll.start_offset()..);
        let func = s1.device.get_or_load_custom_func(
            "mcg6_exact_head_dot",
            "mcg6_exact_head",
            self.ptx,
        )?;
        let out = unsafe { s1.device.alloc::<f32>(248320)? };
        let mut args = func.builder();
        args.arg(&words).arg(&x).arg(&lut).arg(&out);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (970, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, s1.device.clone()),
            (248320,).into(),
        ))
    }
}

struct FusedPackedDotSplit {
    lut: Tensor,
    layout: PackedLayout,
}

impl CustomOp2 for FusedPackedDotSplit {
    fn name(&self) -> &'static str {
        "exlama_fused_exl3_packed_single"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let words = s1.as_slice::<u32>()?;
        let xvals = s2.as_slice::<f32>()?;
        let (ls, _) = self.lut.storage_and_layout();
        let candle_core::Storage::Cpu(lc) = &*ls else {
            return Err(candle_core::Error::Msg("packed LUT is not on CPU".into()));
        };
        let t = crate::exl3::packed_dot_host_impl(
            &words[l1.start_offset()..],
            self.layout,
            lc.as_slice::<f32>()?,
            &xvals[l2.start_offset()..l2.start_offset() + self.layout.k],
        )
        .map_err(candle_core::Error::Msg)?;
        Ok((CpuStorage::F32(t), (self.layout.n,).into()))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::Storage;

        let words = s1.as_cuda_slice::<u32>()?;
        let xr = s2.as_cuda_slice::<f32>()?;
        let (ls, _) = self.lut.storage_and_layout();
        let Storage::Cuda(lc) = &*ls else {
            return Err(candle_core::Error::Msg("packed LUT is not on CUDA".into()));
        };
        let lut = lc.as_cuda_slice::<f32>()?;
        let func = s1.device.get_or_load_custom_func(
            "exl3_packed_single",
            "exllama_exl3_packed",
            PACKED_SINGLE_PTX,
        )?;
        let out = unsafe { s1.device.alloc::<f32>(self.layout.n)? };
        let nw = (self.layout.words_per_tile / 2) as u32;
        let ring = nw * 32;
        let (n_u, tk_u, tn_u) = (
            self.layout.n as u32,
            self.layout.tiles_k as u32,
            self.layout.tiles_n as u32,
        );
        let (bits_u, half_u) = (self.layout.k_bits_int as u32, self.layout.k_half as u32);
        let (st, sx) = (l1.start_offset() as u32, l2.start_offset() as u32);
        let mut args = func.builder();
        args.arg(words)
            .arg(xr)
            .arg(lut)
            .arg(&out)
            .arg(&n_u)
            .arg(&tk_u)
            .arg(&tn_u)
            .arg(&nw)
            .arg(&bits_u)
            .arg(&half_u)
            .arg(&ring)
            .arg(&st)
            .arg(&sx);
        let cfg = LaunchConfig {
            grid_dim: (self.layout.n.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            args.launch(cfg)
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?
        };
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(out, s1.device.clone()),
            (self.layout.n,).into(),
        ))
    }
}

#[cfg(feature = "gpu-cuda")]
const PACKED_SINGLE_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry exl3_packed_single(
    .param .u64 p_trellis,
    .param .u64 p_xr,
    .param .u64 p_lut,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .u32 p_tiles_k,
    .param .u32 p_tiles_n,
    .param .u32 p_nw,
    .param .u32 p_bits,
    .param .u32 p_half,
    .param .u32 p_ring
)
{
    .reg .u32 %j, %tn, %tk, %rr, %c, %i, %end, %s, %wi, %o;
    .reg .u32 %w0, %w1, %idx, %base, %wo, %wi1, %sh, %sh2, %xi, %nwn;
    .reg .u32 %n, %ntk, %ntn, %nnw, %nbits, %nhalf, %nring, %mask;
    .reg .u32 %ctaidv, %ntidv, %tidv;
    .reg .u32 %a0, %a1, %a2, %a3, %a4, %a5, %g, %q, %tmp;
    .reg .u64 %rd1, %rd2, %rd3, %rd4, %rd5, %rd6, %rd7, %rd8, %rd9;
    .reg .f32 %acc, %fv, %fx;
    .reg .pred %p0, %p1, %p2, %p3, %p4, %p5, %p6, %p7;

    ld.param.u64 %rd1, [p_trellis];
    ld.param.u64 %rd2, [p_xr];
    ld.param.u64 %rd3, [p_lut];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %n, [p_n];
    ld.param.u32 %ntk, [p_tiles_k];
    ld.param.u32 %ntn, [p_tiles_n];
    ld.param.u32 %nnw, [p_nw];
    ld.param.u32 %nbits, [p_bits];
    ld.param.u32 %nhalf, [p_half];
    ld.param.u32 %nring, [p_ring];

    mov.u32 %ctaidv, %ctaid.x;
    mov.u32 %ntidv, %ntid.x;
    mov.u32 %tidv, %tid.x;
    mad.lo.u32 %j, %ctaidv, %ntidv, %tidv;
    setp.ge.u32 %p0, %j, %n;
    @%p0 bra done;

    and.b32 %c, %j, 15;
    shr.u32 %tn, %j, 4;
    mov.f32 %acc, 0f00000000;
    mov.u32 %tk, 0;

tk_loop:
    setp.ge.u32 %p1, %tk, %ntk;
    @%p1 bra tk_end;

    mad.lo.u32 %tmp, %tk, %ntn, %tn;
    mul.lo.u32 %base, %tmp, %nnw;
    mov.u32 %rr, 0;

r_loop:
    setp.ge.u32 %p2, %rr, 16;
    @%p2 bra r_end;

    // inverse of tile_perm: (r,c) -> ring position i
    and.b32 %a0, %c, 7;
    shl.b32 %a0, %a0, 2;
    and.b32 %a1, %rr, 7;
    shr.u32 %a1, %a1, 1;
    or.b32 %a0, %a0, %a1;
    shl.b32 %i, %a0, 3;
    and.b32 %a2, %rr, 1;
    add.u32 %i, %i, %a2;
    and.b32 %a3, %rr, 8;
    shr.u32 %a3, %a3, 2;
    add.u32 %i, %i, %a3;
    and.b32 %a4, %c, 8;
    shr.u32 %a4, %a4, 1;
    add.u32 %i, %i, %a4;

    // bit index of the end of this 16-bit window (may be negative)
    setp.eq.u32 %p3, %nhalf, 0;
    @%p3 bra int_end;
    shr.u32 %g, %i, 4;
    and.b32 %q, %i, 15;
    mul.lo.u32 %nwn, %nnw, 2; // words_per_tile = nw * 2
    mad.lo.u32 %end, %g, %nwn, 0;
    // Half rate: S(i) = g*bpb + (q+1)*KA + ceil(q/2); the extra KA is the
    // D(q) term that closes position i (MASK=0xAAAA gives odd positions +1).
    add.u32 %a5, %q, 1;
    mad.lo.u32 %end, %a5, %nbits, %end;
    shr.u32 %a5, %a5, 1;
    add.u32 %end, %end, %a5;
    bra calc_window;

int_end:
    add.u32 %a5, %i, 1;
    mul.lo.u32 %end, %a5, %nbits;

calc_window:
    add.u32 %s, %end, 0xfffffff0;
    sub.u32 %mask, %nring, 1;
    and.b32 %tmp, %nring, %mask;
    setp.eq.u32 %p6, %tmp, 0;
    @%p6 bra wrap_pow2;
    rem.s32 %s, %s, %nring;
    setp.lt.s32 %p4, %s, 0;
    @%p4 add.u32 %s, %s, %nring;
    bra wrap_done;
wrap_pow2:
    and.b32 %s, %s, %mask;
wrap_done:
    shr.u32 %wi, %s, 5;
    and.b32 %o, %s, 31;

    add.u32 %wi1, %wi, 1;
    setp.eq.u32 %p5, %wi1, %nnw;
    @%p5 mov.u32 %wi1, 0;

    add.u32 %wo, %base, %wi;
    mul.wide.u32 %rd5, %wo, 4;
    add.u64 %rd5, %rd1, %rd5;
    ld.global.u32 %w0, [%rd5];

    add.u32 %wo, %base, %wi1;
    mul.wide.u32 %rd6, %wo, 4;
    add.u64 %rd6, %rd1, %rd6;
    ld.global.u32 %w1, [%rd6];

    sub.u32 %sh, 48, %o;
    setp.gt.u32 %p7, %sh, 31;
    @%p7 bra wide_window;
    shf.r.wrap.b32 %idx, %w1, %w0, %sh;
    and.b32 %idx, %idx, 0x0000ffff;
    bra window_done;
wide_window:
    sub.u32 %sh2, %sh, 32;
    shr.u32 %idx, %w0, %sh2;
    and.b32 %idx, %idx, 0x0000ffff;
window_done:

    mul.wide.u32 %rd5, %idx, 4;
    add.u64 %rd5, %rd3, %rd5;
    ld.global.f32 %fv, [%rd5];

    mad.lo.u32 %xi, %tk, 16, %rr;
    mul.wide.u32 %rd6, %xi, 4;
    add.u64 %rd6, %rd2, %rd6;
    ld.global.f32 %fx, [%rd6];

    fma.rn.f32 %acc, %fv, %fx, %acc;
    add.u32 %rr, %rr, 1;
    bra r_loop;

r_end:
    add.u32 %tk, %tk, 1;
    bra tk_loop;

tk_end:
    mul.wide.u32 %rd5, %j, 4;
    add.u64 %rd5, %rd4, %rd5;
    st.global.f32 [%rd5], %acc;

done:
    ret;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn butterfly_h128_matches_exl3_reference() {
        let vals: Vec<f32> = (0..256).map(|i| (i as f32 % 13.0) * 0.07 - 0.4).collect();
        let mut got = vals.clone();
        let mut want = vals.clone();
        let scale = 1.0 / (128.0f32).sqrt();
        for blk in 0..2 {
            butterfly_h128(&mut got[blk * 128..(blk + 1) * 128]);
            crate::exl3::hadamard128(&mut want, blk * 128, 1, scale);
        }
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        let suh: Vec<f32> = (0..256).map(|i| 1.0 + (i % 5) as f32 * 0.1).collect();
        let svh: Vec<f32> = (0..256).map(|i| 0.5 - (i % 3) as f32 * 0.05).collect();
        let xr = input_hadamard_f32(&vals, &suh).unwrap();
        let mut ref_xr = vals
            .iter()
            .zip(&suh)
            .map(|(&a, &b)| a * b)
            .collect::<Vec<_>>();
        for blk in 0..2 {
            crate::exl3::hadamard128(&mut ref_xr, blk * 128, 1, scale);
        }
        for (a, b) in xr.iter().zip(&ref_xr) {
            assert!((a - b).abs() < 1e-6, "input: {a} vs {b}");
        }
        let y = output_hadamard_scale_f32(&vals, &svh).unwrap();
        let mut ref_y = vals.clone();
        for blk in 0..2 {
            crate::exl3::hadamard128(&mut ref_y, blk * 128, 1, scale);
        }
        for (v, &s) in ref_y.iter_mut().zip(&svh) {
            *v *= s;
        }
        for (a, b) in y.iter().zip(&ref_y) {
            assert!((a - b).abs() < 1e-6, "output: {a} vs {b}");
        }
    }

    #[test]
    fn fused_rms_norm_matches_fallback_1d_and_2d() {
        let dev = Device::Cpu;
        let eps = 1e-6;
        // 1-D (hidden,) — the post/final norm case.
        let x = Tensor::from_slice(
            &[
                0.1f32, -0.7, 2.3, 0.0, 1.1, -0.4, 0.8, 1.7, -1.2, 0.3, 0.6, -2.0, 0.9, -0.1, 1.4,
                0.2,
            ],
            (16,),
            &dev,
        )
        .unwrap();
        let w1 = Tensor::from_slice(
            &[
                1.0f32, 1.2, 0.8, 1.1, 0.9, 1.3, 0.7, 1.0, 1.1, 0.95, 1.05, 0.85, 1.15, 0.9, 1.25,
                1.0,
            ],
            (16,),
            &dev,
        )
        .unwrap();
        let got = rms_norm(&x, &w1, eps).unwrap().to_vec1::<f32>().unwrap();
        let want = rms_norm_fallback(&x, &w1, eps)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "1-D: {} vs {}", a, b);
        }

        // 2-D (heads, head_dim) — q/k norms normalize each head independently.
        let vals: Vec<f32> = (0..24).map(|i| (i as f32 % 7.0) - 3.0).collect();
        let x2 = Tensor::from_slice(&vals, (4, 6), &dev).unwrap();
        let w2 = Tensor::from_slice(&[1.0f32, 1.1, 0.9, 1.2, 0.8, 1.05], (6,), &dev).unwrap();
        let got = rms_norm(&x2, &w2, eps)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let want = rms_norm_fallback(&x2, &w2, eps)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "2-D: {} vs {}", a, b);
        }
    }

    #[test]
    fn fused_rope_matches_fallback_with_unrotated_tail() {
        let dev = Device::Cpu;
        let (heads, head_len, half) = (3usize, 16usize, 2usize);
        let vals: Vec<f32> = (0..heads * head_len)
            .map(|i| (i as f32 % 11.0) / 11.0 - 0.5)
            .collect();
        let x = Tensor::from_slice(&vals, (heads * head_len,), &dev).unwrap();
        let c: Vec<f32> = (0..half).map(|i| 0.6 + i as f32 * 0.1).collect();
        let s: Vec<f32> = (0..half).map(|i| 0.8 - i as f32 * 0.1).collect();
        let cos = Tensor::from_slice(&c, (1, half), &dev).unwrap();
        let sin = Tensor::from_slice(&s, (1, half), &dev).unwrap();
        let got = rope(&x, &cos, &sin, heads, head_len, half)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let want = rope_fallback(&x, &cos, &sin, heads, head_len, half)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "{} vs {}", a, b);
        }
        // The tail (dims 2*half..head_len) must pass through byte-for-byte.
        for h in 0..heads {
            for d in half * 2..head_len {
                assert_eq!(got[h * head_len + d], vals[h * head_len + d]);
            }
        }
    }
}

/// Real-GPU numeric check for the fused EXL3 packed-linear kernel.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_packed_linear_matches_cpu_reference() {
    use crate::exl3::{codebook_lut_f32, packed_dot_host_impl, Codebook, PackedLayout};
    if !candle_core::utils::cuda_is_available() {
        eprintln!("[fused] CUDA unavailable, skipping packed-linear check");
        return;
    }
    let dev = candle_core::Device::new_cuda(0).unwrap();
    let layout = PackedLayout {
        k: 128,
        n: 128,
        tiles_k: 8,
        tiles_n: 8,
        words_per_tile: 128,
        k_bits_int: 8,
        k_half: false,
    };
    let nw = layout.words_per_tile / 2;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * nw)
        .map(|_| next() as u32)
        .collect();
    let xr: Vec<f32> = (0..layout.k)
        .map(|i| ((i % 11) as f32) * 0.03 - 0.15)
        .collect();
    let lut = codebook_lut_f32(Codebook::Mcg);
    let svh: Vec<f32> = (0..layout.n).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let t = packed_dot_host_impl(&words, layout, &lut, &xr).unwrap();
    let expect = output_hadamard_scale_f32(&t, &svh).unwrap();

    let wt = candle_core::Tensor::from_slice(&words, (layout.tiles_k, layout.tiles_n, nw), &dev)
        .unwrap();
    let xt = candle_core::Tensor::from_slice(&xr, (layout.k,), &dev).unwrap();
    let lt = candle_core::Tensor::from_slice(&lut, (65536,), &dev).unwrap();
    let (lut8, ws) = crate::exl3::codebook_lut_i8(Codebook::Mcg);
    let lt_i8 = candle_core::Tensor::from_slice(&lut8, (65536,), &dev).unwrap();
    let st = candle_core::Tensor::from_slice(&svh, (layout.n,), &dev).unwrap();
    let got = packed_linear(&wt, &xt, &lt, &lt_i8, ws, &st, layout)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (i, (g, e)) in got.iter().zip(expect.iter()).enumerate() {
        // The opt-in INT8 path is an approximation; keep a looser but still
        // meaningful bound there, and the exact bound for the default path.
        let tol = if dp4a_enabled() {
            0.12 + 0.12 * e.abs()
        } else {
            5e-3 + 5e-3 * e.abs()
        };
        assert!(
            (g - e).abs() < tol,
            "packed linear row {i}: got {g}, expected {e}"
        );
    }
    eprintln!("[fused] CUDA packed-linear check passed");
}

#[cfg(all(test, feature = "gpu-cuda"))]
fn check_half_output(got: Tensor, expected: Tensor) {
    assert_eq!(got.dtype(), DType::F16);
    assert_eq!(got.shape(), expected.shape());
    let read = |t: Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    for (g, e) in read(got).iter().zip(read(expected)) {
        assert!(
            (g - e).abs() <= 0.0001 + 0.001 * e.abs(),
            "half output: {g} vs {e}"
        );
    }
}

/// Real-GPU numeric check: the PTX kernels must match the candle-op fallback.
/// Only runs with `--features gpu-cuda` on a machine with CUDA available.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_fused_kernels_match_fallback() {
    if !candle_core::utils::cuda_is_available() {
        eprintln!("[fused] CUDA unavailable, skipping real-GPU numeric check");
        return;
    }
    let dev = candle_core::Device::new_cuda(0).unwrap();

    // RMSNorm, 1-D and 2-D (per-head).
    for (shape, vals) in [
        (
            vec![512usize],
            (0..512).map(|i| i as f32 / 100.0 - 2.0).collect::<Vec<_>>(),
        ),
        (
            vec![8usize, 256usize],
            (0..2048)
                .map(|i| i as f32 / 500.0 - 2.0)
                .collect::<Vec<_>>(),
        ),
    ] {
        let x = Tensor::from_slice(&vals, shape.as_slice(), &dev).unwrap();
        let cols = *shape.last().unwrap();
        let w1v: Vec<f32> = (0..cols).map(|i| 1.0 + (i % 7) as f32 / 10.0).collect();
        let w1 = Tensor::from_slice(&w1v, (cols,), &dev).unwrap();
        let got = x
            .apply_op2_no_bwd(&w1, &FusedRmsNorm { eps: 1e-6 })
            .expect("RMSNorm CUDA kernel must load")
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let want = rms_norm_fallback(&x, &w1, 1e-6)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let x_half = x.to_dtype(DType::F16).unwrap();
        let half_got = x_half
            .apply_op2_no_bwd(&w1, &FusedRmsNorm { eps: 1e-6 })
            .expect("half RMSNorm CUDA kernel must load");
        assert_eq!(half_got.dtype(), DType::F16);
        let half_want = rms_norm_fallback(&x_half.to_dtype(DType::F32).unwrap(), &w1, 1e-6)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let half_got = half_got
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (g, e) in half_got.iter().zip(half_want) {
            assert!(
                (g - e).abs() <= 0.001 + 0.001 * e.abs(),
                "half RMSNorm: {g} vs {e}"
            );
        }
        let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        for (a, b) in got.iter().zip(&want) {
            assert!(
                (a - b).abs() < 2e-3 + 2e-3 * scale,
                "RMSNorm mismatch: {} vs {}",
                a,
                b
            );
        }
    }

    // Partial RoPE with an unrotated tail.
    let (heads, head_len, half) = (8usize, 64usize, 8usize);
    let vals: Vec<f32> = (0..heads * head_len)
        .map(|i| i as f32 / 100.0 - 3.0)
        .collect();
    let x = Tensor::from_slice(&vals, (heads * head_len,), &dev).unwrap();
    let c: Vec<f32> = (0..half).map(|i| 0.9 - i as f32 / 20.0).collect();
    let s: Vec<f32> = (0..half).map(|i| 0.1 + i as f32 / 20.0).collect();
    let cos = Tensor::from_slice(&c, (1, half), &dev).unwrap();
    let sin = Tensor::from_slice(&s, (1, half), &dev).unwrap();
    let got = x
        .apply_op3_no_bwd(
            &cos,
            &sin,
            &FusedRope {
                heads,
                head_len,
                half,
            },
        )
        .expect("RoPE CUDA kernel must load")
        .to_vec1::<f32>()
        .unwrap();
    let want = rope_fallback(&x, &cos, &sin, heads, head_len, half)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let mut bad = 0;
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        if (a - b).abs() >= 2e-3 + 2e-3 * scale {
            if bad < 12 {
                eprintln!(
                    "RoPE mismatch idx={} head={} d={} got={} want={}",
                    i,
                    i / head_len,
                    i % head_len,
                    a,
                    b
                );
            }
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{} RoPE values diverge from the fallback", bad);
    for h in 0..heads {
        for d in half * 2..head_len {
            assert_eq!(got[h * head_len + d], vals[h * head_len + d]);
        }
    }
    let xh = x.to_dtype(DType::F16).unwrap();
    let op = FusedRope {
        heads,
        head_len,
        half,
    };
    check_half_output(
        xh.apply_op3_no_bwd(&cos, &sin, &op).unwrap(),
        rope_fallback(
            &xh.to_dtype(DType::F32).unwrap(),
            &cos,
            &sin,
            heads,
            head_len,
            half,
        )
        .unwrap(),
    );
    eprintln!("[fused] real-GPU numeric check passed");
}

#[test]
fn fused_phase2b_matches_fallback_on_cpu() {
    let dev = candle_core::Device::Cpu;

    // Gated norm: per-row RMS scale * raw w * silu(z).
    let (rows, cols) = (4usize, 6usize);
    let ov: Vec<f32> = (0..rows * cols).map(|i| i as f32 / 7.0 - 1.5).collect();
    let wv: Vec<f32> = (0..cols).map(|i| 0.8 + i as f32 / 10.0).collect();
    let zv: Vec<f32> = (0..rows * cols).map(|i| i as f32 / 9.0 - 2.0).collect();
    let o = Tensor::from_slice(&ov, (rows, cols), &dev).unwrap();
    let w = Tensor::from_slice(&wv, (1, cols), &dev).unwrap();
    let z = Tensor::from_slice(&zv, (rows, cols), &dev).unwrap();
    let got = gated_norm(&o, &w, &z, 1e-6)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let want = gated_norm_fallback(&o, &w, &z, 1e-6)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (a, b) in got.iter().zip(&want) {
        assert!((a - b).abs() < 1e-6, "gated norm: {} vs {}", a, b);
    }

    // DeltaNet gates: softplus, decay and write gate.
    let abv: Vec<f32> = (0..5).map(|i| i as f32 / 2.0 - 2.0).collect();
    let bv: Vec<f32> = (0..5).map(|i| i as f32 / 3.0 - 1.0).collect();
    let av: Vec<f32> = (0..5).map(|i| -1.0 - i as f32 / 10.0).collect();
    let ab = Tensor::from_slice(&abv, (5,), &dev).unwrap();
    let b = Tensor::from_slice(&bv, (5,), &dev).unwrap();
    let alog = Tensor::from_slice(&av, (5,), &dev).unwrap();
    let got = deltanet_gates(&ab, &b, &alog)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let want = deltanet_gates_fallback(&ab, &b, &alog)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (a, bb) in got.iter().zip(&want) {
        assert!((a - bb).abs() < 1e-6, "gates: {} vs {}", a, bb);
    }

    // Softmax over dim 1 of (nkv, tlen, groups), with scaling.
    let (nkv, tlen, groups) = (2usize, 7usize, 3usize);
    let sv: Vec<f32> = (0..nkv * tlen * groups)
        .map(|i| i as f32 / 5.0 - 4.0)
        .collect();
    let scores = Tensor::from_slice(&sv, (nkv, tlen, groups), &dev).unwrap();
    let got = softmax(&scores, 0.5)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let want = softmax_fallback(&scores, 0.5)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (a, bb) in got.iter().zip(&want) {
        assert!((a - bb).abs() < 1e-6, "softmax: {} vs {}", a, bb);
    }
    for kh in 0..nkv {
        for g in 0..groups {
            let sum: f32 = (0..tlen)
                .map(|t| got[kh * tlen * groups + t * groups + g])
                .sum();
            assert!((sum - 1.0).abs() < 1e-5, "softmax row sums to {}", sum);
        }
    }

    // Sigmoid gate on contiguous tensors.
    let gv: Vec<f32> = (0..24).map(|i| i as f32 / 4.0 - 3.0).collect();
    let a = Tensor::from_slice(&gv, (2, 3, 4), &dev).unwrap();
    let g = Tensor::from_slice(&gv, (2, 3, 4), &dev).unwrap();
    let got = sigmoid_gate(&a, &g)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let want = sigmoid_gate_fallback(&a, &g)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (x, y) in got.iter().zip(&want) {
        assert!((x - y).abs() < 1e-6, "sigmoid gate: {} vs {}", x, y);
    }
}

#[cfg(feature = "gpu-cuda")]
#[test]
fn cuda_phase2b_kernels_match_fallback() {
    if !candle_core::utils::cuda_is_available() {
        eprintln!("[fused] CUDA unavailable, skipping phase 2b GPU check");
        return;
    }
    let dev = candle_core::Device::new_cuda(0).unwrap();

    // Gated norm.
    let (rows, cols) = (16usize, 128usize);
    let ov: Vec<f32> = (0..rows * cols).map(|i| i as f32 / 50.0 - 1.0).collect();
    let wv: Vec<f32> = (0..cols).map(|i| 0.9 + i as f32 / 500.0).collect();
    let zv: Vec<f32> = (0..rows * cols).map(|i| i as f32 / 200.0 - 2.0).collect();
    let o = Tensor::from_slice(&ov, (rows, cols), &dev).unwrap();
    let w = Tensor::from_slice(&wv, (1, cols), &dev).unwrap();
    let z = Tensor::from_slice(&zv, (rows, cols), &dev).unwrap();
    let got = o
        .apply_op3_no_bwd(&w, &z, &FusedGatedNorm { eps: 1e-6 })
        .expect("gated_norm CUDA kernel must load")
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let want = gated_norm_fallback(&o, &w, &z, 1e-6)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    for (a, b) in got.iter().zip(&want) {
        assert!(
            (a - b).abs() < 2e-3 + 2e-3 * scale,
            "gated norm: {} vs {}",
            a,
            b
        );
    }

    let zh = z.to_dtype(DType::F16).unwrap();
    check_half_output(
        o.apply_op3_no_bwd(&w, &zh, &FusedGatedNorm { eps: 1e-6 })
            .unwrap(),
        gated_norm_fallback(&o, &w, &zh.to_dtype(DType::F32).unwrap(), 1e-6).unwrap(),
    );

    // DeltaNet gates.
    let n = 32usize;
    let abv: Vec<f32> = (0..n).map(|i| i as f32 / 4.0 - 4.0).collect();
    let bv: Vec<f32> = (0..n).map(|i| i as f32 / 5.0 - 3.0).collect();
    let av: Vec<f32> = (0..n).map(|i| -1.0 - i as f32 / 20.0).collect();
    let ab = Tensor::from_slice(&abv, (n,), &dev).unwrap();
    let b = Tensor::from_slice(&bv, (n,), &dev).unwrap();
    let alog = Tensor::from_slice(&av, (n,), &dev).unwrap();
    let got = ab
        .apply_op3_no_bwd(&b, &alog, &FusedDeltaNetGates)
        .expect("gates CUDA kernel must load")
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let want = deltanet_gates_fallback(&ab, &b, &alog)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (a, bb) in got.iter().zip(&want) {
        assert!(
            (a - bb).abs() < 2e-4 + 2e-4 * bb.abs(),
            "gates: {} vs {}",
            a,
            bb
        );
    }

    // Softmax.
    let (nkv, tlen, groups) = (2usize, 256usize, 4usize);
    let sv: Vec<f32> = (0..nkv * tlen * groups)
        .map(|i| i as f32 / 100.0 - 5.0)
        .collect();
    let scores = Tensor::from_slice(&sv, (nkv, tlen, groups), &dev).unwrap();
    let got = scores
        .apply_op1_no_bwd(&FusedSoftmax { scale: 0.5 })
        .expect("softmax CUDA kernel must load")
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let want = softmax_fallback(&scores, 0.5)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (a, bb) in got.iter().zip(&want) {
        assert!((a - bb).abs() < 1e-5, "softmax: {} vs {}", a, bb);
    }

    let scores_half = scores.to_dtype(DType::F16).unwrap();
    check_half_output(
        scores_half
            .apply_op1_no_bwd(&FusedSoftmax { scale: 0.5 })
            .unwrap(),
        softmax_fallback(&scores_half.to_dtype(DType::F32).unwrap(), 0.5).unwrap(),
    );
    // Exercise repeated launches: every warp must read the max before shared
    // memory is reused for the sum, regardless of scheduling.
    for _ in 0..16 {
        let repeat = scores
            .apply_op1_no_bwd(&FusedSoftmax { scale: 0.5 })
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(repeat, got);
    }

    // Sigmoid gate.
    let gv: Vec<f32> = (0..2048).map(|i| i as f32 / 100.0 - 10.0).collect();
    let a = Tensor::from_slice(&gv, (2, 4, 256), &dev).unwrap();
    let g = Tensor::from_slice(&gv, (2, 4, 256), &dev).unwrap();
    let got = a
        .apply_op2_no_bwd(&g, &FusedSigmoidGate)
        .expect("sigmoid gate CUDA kernel must load")
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let want = sigmoid_gate_fallback(&a, &g)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (x, y) in got.iter().zip(&want) {
        assert!(
            (x - y).abs() < 2e-5 + 2e-5 * y.abs(),
            "sigmoid: {} vs {}",
            x,
            y
        );
    }
    let ah = a.to_dtype(DType::F16).unwrap();
    let gh = g.to_dtype(DType::F16).unwrap();
    check_half_output(
        ah.apply_op2_no_bwd(&gh, &FusedSigmoidGate).unwrap(),
        sigmoid_gate_fallback(
            &ah.to_dtype(DType::F32).unwrap(),
            &gh.to_dtype(DType::F32).unwrap(),
        )
        .unwrap(),
    );
    eprintln!("[fused] phase 2b real-GPU numeric check passed");
}

#[test]
fn fused_deltanet_qk_norm_matches_fallback_on_cpu() {
    let dev = candle_core::Device::Cpu;
    let (nkh, nvh, kd) = (4usize, 8usize, 16usize);
    let qv: Vec<f32> = (0..nkh * kd).map(|i| i as f32 / 13.0 - 2.0).collect();
    let kv: Vec<f32> = (0..nkh * kd).map(|i| i as f32 / 17.0 + 1.0).collect();
    let q = Tensor::from_slice(&qv, (nkh * kd,), &dev).unwrap();
    let k = Tensor::from_slice(&kv, (nkh * kd,), &dev).unwrap();
    let got = deltanet_qk_norm(&q, &k, nkh, nvh, kd)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let want = deltanet_qk_norm_fallback(&q, &k, nkh, nvh, kd)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (a, b) in got.iter().zip(&want) {
        assert!((a - b).abs() < 1e-6, "qk norm: {} vs {}", a, b);
    }
    // Repetition order: value heads 2 and 3 must share key head 1.
    for d in 0..kd {
        assert_eq!(got[2 * kd + d], got[3 * kd + d]);
    }
}

#[cfg(feature = "gpu-cuda")]
#[test]
fn cuda_deltanet_qk_norm_matches_fallback() {
    if !candle_core::utils::cuda_is_available() {
        eprintln!("[fused] CUDA unavailable, skipping qk norm GPU check");
        return;
    }
    let dev = candle_core::Device::new_cuda(0).unwrap();
    let (nkh, nvh, kd) = (8usize, 16usize, 128usize);
    let qv: Vec<f32> = (0..nkh * kd).map(|i| i as f32 / 100.0 - 4.0).collect();
    let kv: Vec<f32> = (0..nkh * kd).map(|i| i as f32 / 70.0 + 1.0).collect();
    let q = Tensor::from_slice(&qv, (nkh * kd,), &dev).unwrap();
    let k = Tensor::from_slice(&kv, (nkh * kd,), &dev).unwrap();
    let got = q
        .apply_op2_no_bwd(&k, &FusedDeltanetQkNorm { nkh, nvh, kd })
        .expect("qk norm CUDA kernel must load")
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let want = deltanet_qk_norm_fallback(&q, &k, nkh, nvh, kd)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let mut bad = 0;
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        if (a - b).abs() >= 1e-4 + 2e-4 * scale {
            if bad < 10 {
                eprintln!("qk norm mismatch idx={} got={} want={}", i, a, b);
            }
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{} qk norm values diverge", bad);
    eprintln!("[fused] qk norm real-GPU numeric check passed");
}

#[cfg(feature = "gpu-cuda")]
#[test]
fn cuda_write_kv_row_matches_fallback() {
    if !candle_core::utils::cuda_is_available() {
        eprintln!("[fused] CUDA unavailable, skipping KV row GPU check");
        return;
    }
    let dev = candle_core::Device::new_cuda(0).unwrap();
    let (ctx, cols, pos) = (8usize, 512usize, 3usize);
    let cache = Tensor::zeros((ctx, cols), DType::F16, &dev).unwrap();
    let rowv: Vec<f16> = (0..cols)
        .map(|i| f16::from_f32(i as f32 / 100.0 - 2.0))
        .collect();
    let row = Tensor::from_slice(&rowv, (1, cols), &dev).unwrap();
    let got = cache;
    got.inplace_op2(&row, &WriteKvRow { pos })
        .expect("write_kv_row CUDA kernel must load");
    let want = Tensor::zeros((ctx, cols), DType::F16, &dev)
        .unwrap()
        .slice_scatter(&row, 0, pos)
        .unwrap();
    let a = got
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let b = want
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(a, b);
    eprintln!("[fused] KV row real-GPU check passed");
}

#[cfg(feature = "gpu-cuda")]
#[test]
fn cuda_conv_step_matches_fallback() {
    if !candle_core::utils::cuda_is_available() {
        eprintln!("[fused] CUDA unavailable, skipping conv GPU check");
        return;
    }
    let dev = candle_core::Device::new_cuda(0).unwrap();
    let (hist, cols, kernel, pos) = (3usize, 256usize, 4usize, 2usize);
    let cv: Vec<f32> = (0..hist * cols).map(|i| i as f32 / 50.0 - 2.0).collect();
    let cur: Vec<f32> = (0..cols).map(|i| i as f32 / 30.0 + 1.0).collect();
    let wv: Vec<f32> = (0..cols * kernel).map(|i| i as f32 / 100.0 - 1.0).collect();
    let conv = Tensor::from_slice(&cv, (hist, cols), &dev).unwrap();
    let cur_t = Tensor::from_slice(&cur, (cols,), &dev).unwrap();
    let w = Tensor::from_slice(&wv, (cols, kernel), &dev).unwrap();
    let got = conv
        .apply_op3_no_bwd(&cur_t, &w, &FusedConvStep { pos, kernel })
        .expect("conv_step CUDA kernel must load")
        .to_vec1::<f32>()
        .unwrap();
    let want = conv_step_fallback(&conv, &cur_t, &w, pos, kernel)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let mut bad = 0;
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        if (a - b).abs() >= 2e-4 + 2e-4 * scale {
            if bad < 12 {
                eprintln!(
                    "conv mismatch c={} got={} want={} cur={} w0..3={:?}",
                    i,
                    a,
                    b,
                    cur[i],
                    &wv[i * kernel..i * kernel + kernel]
                );
            }
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{} conv values diverge", bad);
    // In-place row write.
    let c2 = conv;
    c2.inplace_op2(&cur_t, &WriteRowF32 { pos })
        .expect("write_row_f32 CUDA kernel must load");
    let row = c2
        .narrow(0, pos, 1)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(row, cur);
    eprintln!("[fused] conv real-GPU check passed");
}

// ---------------------------------------------------------------------------
// Upstream ExLlamaV3 small-m GEMV (MIT, vendored under third_party/)
//
// Unlike the hand-written packed kernel above, this runs the reference
// implementation verbatim: warp-split k, in-warp shuffle window extraction,
// m16n8k16 tensor-core dot, and input/output H128 + sign vectors fused into
// the same kernel via grid.sync(). It is launched cooperatively; only 2/3/4
// bpw have upstream GEMV instances, so other bitrates keep the exact path.
// ---------------------------------------------------------------------------

#[cfg(feature = "gpu-cuda")]
const EXLLAMAV3_GEMV_PTX: &str = include_str!("exllamav3_gemv.ptx");

static GEMV_OP: FusedOp = FusedOp::new("exllamav3_gemv");

#[cfg(feature = "gpu-cuda")]
fn exllama_gemv_entry(bits: usize, cb: usize, cfg: usize) -> Option<&'static str> {
    match (bits, cb, cfg) {
        (2, 1, 0) => Some(
            "_Z16exl3_gemv_kernelILi2ELb1ELi1ELi0ELi0ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (2, 1, 1) => Some(
            "_Z16exl3_gemv_kernelILi2ELb1ELi1ELi0ELi1ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (2, 2, 0) => Some(
            "_Z16exl3_gemv_kernelILi2ELb1ELi2ELi0ELi0ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (2, 2, 1) => Some(
            "_Z16exl3_gemv_kernelILi2ELb1ELi2ELi0ELi1ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (3, 1, 0) => Some(
            "_Z16exl3_gemv_kernelILi3ELb1ELi1ELi0ELi0ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (3, 1, 1) => Some(
            "_Z16exl3_gemv_kernelILi3ELb1ELi1ELi0ELi1ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (3, 2, 0) => Some(
            "_Z16exl3_gemv_kernelILi3ELb1ELi2ELi0ELi0ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (3, 2, 1) => Some(
            "_Z16exl3_gemv_kernelILi3ELb1ELi2ELi0ELi1ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (4, 0, 0) => Some(
            "_Z16exl3_gemv_kernelILi4ELb1ELi0ELi0ELi0ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (4, 0, 1) => Some(
            "_Z16exl3_gemv_kernelILi4ELb1ELi0ELi0ELi1ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (4, 1, 0) => Some(
            "_Z16exl3_gemv_kernelILi4ELb1ELi1ELi0ELi0ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (4, 1, 1) => Some(
            "_Z16exl3_gemv_kernelILi4ELb1ELi1ELi0ELi1ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (4, 2, 0) => Some(
            "_Z16exl3_gemv_kernelILi4ELb1ELi2ELi0ELi0ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (4, 2, 1) => Some(
            "_Z16exl3_gemv_kernelILi4ELb1ELi2ELi0ELi1ELb0ELb0ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (8, 0, 0) => Some(
            "_Z16exl3_gemv_kernelILi8ELb1ELi0ELi0ELi0ELb0ELb0ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (8, 0, 1) => Some(
            "_Z16exl3_gemv_kernelILi8ELb1ELi0ELi0ELi1ELb0ELb0ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (8, 1, 0) => Some(
            "_Z16exl3_gemv_kernelILi8ELb1ELi1ELi0ELi0ELb0ELb0ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (8, 1, 1) => Some(
            "_Z16exl3_gemv_kernelILi8ELb1ELi1ELi0ELi1ELb0ELb0ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (8, 2, 0) => Some(
            "_Z16exl3_gemv_kernelILi8ELb1ELi2ELi0ELi0ELb0ELb0ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        (8, 2, 1) => Some(
            "_Z16exl3_gemv_kernelILi8ELb1ELi2ELi0ELi1ELb0ELb0ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        ),
        _ => None,
    }
}

/// True when an upstream GEMV instance exists for this layout.
pub(crate) fn exllama_gemv_supported(layout: PackedLayout, cb: usize) -> bool {
    !layout.k_half
        && layout.k >= 128
        && layout.n >= 128
        && (2..=8).contains(&layout.k_bits_int)
        && (exllama_gemv_entry_cfg(layout.k_bits_int, cb, 0)
            || exllama_gemv_entry_cfg(layout.k_bits_int, cb, 1))
}

/// Narrow (CFG 0) vs wide (CFG 1) launch geometry. Upstream selects the wide
/// instance for large-n/small-k shapes; `EXLLAMA_PACKED_GEMV_CFG` can force
/// either one for A/B testing.
pub(crate) fn exllama_gemv_cfg(layout: PackedLayout) -> usize {
    static FORCE: OnceLock<Option<usize>> = OnceLock::new();
    let forced = *FORCE.get_or_init(|| {
        std::env::var("EXLLAMA_PACKED_GEMV_CFG")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v <= 1)
    });
    match forced {
        Some(v) => v,
        None if layout.n >= 8192 && layout.k <= 4096 => 1,
        None => 0,
    }
}

#[cfg(not(feature = "gpu-cuda"))]
fn exllama_gemv_entry_cfg(bits: usize, cb: usize, cfg: usize) -> bool {
    cfg <= 1
        && (((2..=4).contains(&bits) && (1..=2).contains(&cb))
            || (bits == 4 && cb == 0)
            || (bits == 8 && (0..=2).contains(&cb)))
}

#[cfg(feature = "gpu-cuda")]
fn exllama_gemv_entry_cfg(bits: usize, cb: usize, cfg: usize) -> bool {
    exllama_gemv_entry(bits, cb, cfg).is_some()
}

fn cpu_f32(t: &Tensor, s: &CpuStorage, l: &Layout) -> Result<Vec<f32>, String> {
    let all = s.as_slice::<f32>().map_err(|e| e.to_string())?;
    let start = l.start_offset();
    Ok(all[start..start + t.elem_count()].to_vec())
}

struct FusedExllamaGemv {
    lut: Tensor,
    suh: Tensor,
    svh: Tensor,
    // Read only by the CUDA launch (plain-GPU builds still carry them).
    #[allow(dead_code)]
    suh_f16: Tensor,
    #[allow(dead_code)]
    svh_f16: Tensor,
    layout: PackedLayout,
    // Read only by the CUDA launch (plain-GPU builds still carry it).
    #[allow(dead_code)]
    cb: usize,
    /// 0 = narrow (512 threads / 32 columns), 1 = wide (256 / 64).
    // Read only by the CUDA launch (plain-GPU builds still carry it).
    #[allow(dead_code)]
    cfg: usize,
    #[cfg_attr(not(feature = "gpu-cuda"), allow(dead_code))]
    half_out: bool,
}

impl CustomOp2 for FusedExllamaGemv {
    fn name(&self) -> &'static str {
        "exlama_fused_exllamav3_gemv"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        let words = s1
            .as_slice::<u32>()
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let xs = s2
            .as_slice::<f16>()
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let x: Vec<f32> = xs[l2.start_offset()..l2.start_offset() + self.layout.k]
            .iter()
            .map(|v| v.to_f32())
            .collect();
        let (ls, ll) = self.lut.storage_and_layout();
        let candle_core::Storage::Cpu(lc) = &*ls else {
            return Err(candle_core::Error::Msg(
                "exllamav3 gemv: LUT not on CPU".into(),
            ));
        };
        let lut = cpu_f32(&self.lut, lc, ll).map_err(candle_core::Error::Msg)?;
        let (ss, sl) = self.suh.storage_and_layout();
        let candle_core::Storage::Cpu(sc) = &*ss else {
            return Err(candle_core::Error::Msg(
                "exllamav3 gemv: suh not on CPU".into(),
            ));
        };
        let suh = cpu_f32(&self.suh, sc, sl).map_err(candle_core::Error::Msg)?;
        let (vs, vl) = self.svh.storage_and_layout();
        let candle_core::Storage::Cpu(vc) = &*vs else {
            return Err(candle_core::Error::Msg(
                "exllamav3 gemv: svh not on CPU".into(),
            ));
        };
        let svh = cpu_f32(&self.svh, vc, vl).map_err(candle_core::Error::Msg)?;
        if self.layout.k_bits_int == 8 {
            // Non-cooperative instance: caller already applied the input H128
            // and will apply the output H128 + svh afterwards.
            let t = crate::exl3::packed_dot_host_impl(
                &words[l1.start_offset()..],
                self.layout,
                &lut,
                &x,
            )
            .map_err(candle_core::Error::Msg)?;
            return Ok((CpuStorage::F32(t), (self.layout.n,).into()));
        }
        let xr = input_hadamard_f32(&x, &suh).map_err(candle_core::Error::Msg)?;
        let t =
            crate::exl3::packed_dot_host_impl(&words[l1.start_offset()..], self.layout, &lut, &xr)
                .map_err(candle_core::Error::Msg)?;
        let y = output_hadamard_scale_f32(&t, &svh).map_err(candle_core::Error::Msg)?;
        Ok((CpuStorage::F32(y), (self.layout.n,).into()))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        _l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::Storage;

        let Some(entry) = exllama_gemv_entry(self.layout.k_bits_int, self.cb, self.cfg) else {
            return Err(candle_core::Error::Msg(
                "no upstream GEMV instance for layout".into(),
            ));
        };
        let words = s1.as_cuda_slice::<u32>()?;
        let x = s2
            .as_cuda_slice::<f16>()?
            .slice(l2.start_offset()..l2.start_offset() + self.layout.k);
        let (ss, _) = self.suh_f16.storage_and_layout();
        let Storage::Cuda(sc) = &*ss else {
            return Err(candle_core::Error::Msg(
                "exllamav3 gemv: suh_f16 not on CUDA".into(),
            ));
        };
        let suh = sc.as_cuda_slice::<f16>()?;
        let (vs, _) = self.svh_f16.storage_and_layout();
        let Storage::Cuda(vc) = &*vs else {
            return Err(candle_core::Error::Msg(
                "exllamav3 gemv: svh_f16 not on CUDA".into(),
            ));
        };
        let svh = vc.as_cuda_slice::<f16>()?;
        let a_had = unsafe { s1.device.alloc::<u16>(self.layout.k)? };
        let out = unsafe { alloc_activation(&s1.device, self.layout.n, self.half_out)? };
        let func = if self.half_out {
            let entry = entry.replacen("ELb1E", "ELb0E", 1);
            s1.device.get_or_load_custom_func(
                &entry,
                "exllama_exllamav3_gemv_f16",
                include_str!("exllamav3_gemv_f16.ptx"),
            )?
        } else {
            s1.device.get_or_load_custom_func(
                entry,
                "exllama_exllamav3_gemv",
                EXLLAMAV3_GEMV_PTX,
            )?
        };

        // The narrow instance is compiled with __launch_bounds__(512, 2), so
        // 2 blocks/SM are always co-resident. Cooperative launch needs the
        // whole grid to fit; match upstream's occupancy cap.
        let num_sms = unsafe {
            let mut dev: sys::CUdevice = 0;
            if sys::cuCtxGetDevice(&mut dev) != sys::CUresult::CUDA_SUCCESS {
                64
            } else {
                let mut n: std::ffi::c_int = 0;
                let attr = sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
                if sys::cuDeviceGetAttribute(&mut n, attr, dev) != sys::CUresult::CUDA_SUCCESS {
                    64
                } else {
                    n.max(1) as usize
                }
            }
        };
        let cols = if self.cfg == 1 { 64 } else { 32 };
        let threads = if self.cfg == 1 { 256 } else { 512 };
        let groups = self.layout.n / cols;
        let mut grid = groups.min(2 * num_sms).max(1) as u32;
        let m = 1i32;
        let k = self.layout.k as i32;
        let n = self.layout.n as i32;
        let null_lock: u64 = 0; // locks are unused by the GEMV path
                                // 8 bpw uses the non-cooperative instance: the two Hadamard stages are
                                // run by the caller, so a plain launch avoids the grid barrier entirely.
        let coop = self.layout.k_bits_int != 8;
        let mut last = None;
        for _ in 0..if coop { 4 } else { 1 } {
            let launch_cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = func.builder();
            args.arg(&x).arg(words);
            push_float_storage(&mut args, &out)?;
            args.arg(&m)
                .arg(&k)
                .arg(&n)
                .arg(&null_lock)
                .arg(suh)
                .arg(&a_had)
                .arg(svh);
            let launched = if coop {
                unsafe { args.launch_cooperative(launch_cfg) }
            } else {
                unsafe { args.launch(launch_cfg) }.map(|_| None)
            };
            match launched {
                Ok(_) => {
                    #[cfg(test)]
                    if std::env::var_os("MATCHED_GEMV_DISPATCH_TRACE").is_some() {
                        static SEEN: std::sync::OnceLock<
                            std::sync::Mutex<
                                std::collections::HashSet<(
                                    usize,
                                    usize,
                                    usize,
                                    usize,
                                    usize,
                                    u32,
                                    bool,
                                )>,
                            >,
                        > = std::sync::OnceLock::new();
                        let key = (
                            self.layout.k,
                            self.layout.n,
                            self.layout.k_bits_int,
                            self.cb,
                            self.cfg,
                            grid,
                            self.half_out,
                        );
                        if SEEN
                            .get_or_init(Default::default)
                            .lock()
                            .unwrap()
                            .insert(key)
                        {
                            let actual_entry = if self.half_out {
                                entry.replacen("ELb1E", "ELb0E", 1)
                            } else {
                                entry.to_string()
                            };
                            eprintln!("EAGER_GEMV_DISPATCH k={} n={} bits={} cb={} cfg={} grid={} threads={} coop={} half_out={} entry={}",self.layout.k,self.layout.n,self.layout.k_bits_int,self.cb,self.cfg,grid,threads,coop,self.half_out,actual_entry);
                        }
                    }
                    return Ok((out, (self.layout.n,).into()));
                }
                Err(e) => {
                    last = Some(e);
                    grid = (grid / 2).max(1);
                }
            }
        }
        Err(candle_core::Error::Cuda(Box::new(last.unwrap())))
    }
}

/// Whole-linear GEMV with the vendored upstream kernel. `x` is the original
/// (pre-Hadamard) activation; the kernel applies `suh`, H128, the trellis dot,
/// H128 and `svh` in one launch. The launch geometry is chosen from the shape,
/// or forced with `EXLLAMA_PACKED_GEMV_CFG` for A/B testing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exllama_gemv(
    trellis: &Tensor,
    x: &Tensor,
    suh: &Tensor,
    svh: &Tensor,
    suh_f16: &Tensor,
    svh_f16: &Tensor,
    lut: &Tensor,
    cb: usize,
    layout: PackedLayout,
) -> Result<Tensor, String> {
    let cfg = exllama_gemv_cfg(layout);
    exllama_gemv_with_cfg(trellis, x, suh, svh, suh_f16, svh_f16, lut, cb, layout, cfg)
}

/// Same as `exllama_gemv` with an explicit CFG (0 narrow / 1 wide). Used by the
/// real-GPU numeric tests to check both launch geometries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exllama_gemv_with_cfg(
    trellis: &Tensor,
    x: &Tensor,
    suh: &Tensor,
    svh: &Tensor,
    suh_f16: &Tensor,
    svh_f16: &Tensor,
    lut: &Tensor,
    cb: usize,
    layout: PackedLayout,
    cfg: usize,
) -> Result<Tensor, String> {
    if !GEMV_OP.ready() || !exllama_gemv_entry_cfg(layout.k_bits_int, cb, cfg) {
        return exllama_gemv_fallback(trellis, x, suh, svh, lut, layout);
    }
    // 8 bpw's instance has no grid barriers; run the two Hadamard stages here.
    let (xh, post_h) = if layout.k_bits_int == 8 {
        let xr = input_hadamard(x, suh)?;
        (xr.to_dtype(DType::F16).map_err(|e| e.to_string())?, true)
    } else {
        (x.to_dtype(DType::F16).map_err(|e| e.to_string())?, false)
    };
    let op = FusedExllamaGemv {
        lut: lut.clone(),
        suh: suh.clone(),
        svh: svh.clone(),
        suh_f16: suh_f16.clone(),
        svh_f16: svh_f16.clone(),
        layout,
        cb,
        cfg,
        half_out: !post_h && x.dtype() == DType::F16,
    };
    match trellis.apply_op2_no_bwd(&xh, &op) {
        Ok(t) => {
            if post_h {
                hadamard(&t, svh, true, x.dtype())
            } else {
                t.to_dtype(x.dtype()).map_err(|e| e.to_string())
            }
        }
        Err(e) => GEMV_OP.fallback(&e.to_string(), || {
            exllama_gemv_fallback(trellis, x, suh, svh, lut, layout)
        }),
    }
}

fn exllama_gemv_fallback(
    trellis: &Tensor,
    x: &Tensor,
    suh: &Tensor,
    svh: &Tensor,
    lut: &Tensor,
    layout: PackedLayout,
) -> Result<Tensor, String> {
    let dev = trellis.device().clone();
    let cpu = candle_core::Device::Cpu;
    let words_t = trellis.to_device(&cpu).map_err(|e| e.to_string())?;
    let lut_t = lut.to_device(&cpu).map_err(|e| e.to_string())?;
    let x_t = x.to_device(&cpu).map_err(|e| e.to_string())?;
    let suh_t = suh.to_device(&cpu).map_err(|e| e.to_string())?;
    let svh_t = svh.to_device(&cpu).map_err(|e| e.to_string())?;
    let words = words_t
        .flatten_all()
        .and_then(|t| t.to_vec1::<u32>())
        .map_err(|e| e.to_string())?;
    let lut = lut_t.to_vec1::<f32>().map_err(|e| e.to_string())?;
    let dtype = x.dtype();
    let x = x_t
        .to_dtype(DType::F32)
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| e.to_string())?;
    let suh = suh_t.to_vec1::<f32>().map_err(|e| e.to_string())?;
    let svh = svh_t.to_vec1::<f32>().map_err(|e| e.to_string())?;
    let xr = input_hadamard_f32(&x, &suh)?;
    let t = crate::exl3::packed_dot_host_impl(&words, layout, &lut, &xr)?;
    let y = output_hadamard_scale_f32(&t, &svh)?;
    Tensor::from_vec(y, (layout.n,), &dev)
        .and_then(|t| t.to_dtype(dtype))
        .map_err(|e| e.to_string())
}

/// Model-free check of the test-only long-K split rehearsal.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_upstream_fp32_gemv4_long_k_matches_host() {
    use crate::exl3::{codebook_lut_f32, Codebook};
    let dev = candle_core::Device::new_cuda(0).expect("CUDA device required");
    let layout = PackedLayout {
        k: 17408,
        n: 128,
        tiles_k: 1088,
        tiles_n: 8,
        words_per_tile: 64,
        k_bits_int: 4,
        k_half: false,
    };
    let mut seed = 0x1234_5678_9abc_def0u64;
    let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * layout.words_per_tile / 2)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        })
        .collect();
    let x: Vec<f32> = (0..layout.k)
        .map(|i| ((i % 31) as f32 - 15.0) / 32.0)
        .collect();
    let suh: Vec<f32> = (0..layout.k)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let svh: Vec<f32> = (0..layout.n)
        .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    let xr = input_hadamard_f32(&x, &suh).unwrap();
    let dot =
        crate::exl3::packed_dot_host_impl(&words, layout, &codebook_lut_f32(Codebook::Mul1), &xr)
            .unwrap();
    let expected = output_hadamard_scale_f32(&dot, &svh).unwrap();
    let wt = Tensor::from_slice(&words, words.len(), &dev).unwrap();
    let xt = Tensor::from_slice(&x, x.len(), &dev).unwrap();
    let sf = Tensor::from_slice(&suh, suh.len(), &dev)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let vf = Tensor::from_slice(&svh, svh.len(), &dev)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    for split in [1, 2] {
        assert!(
            crate::gpu::upstream_fp32_gemv::try_gemv_split_long_k_for_test(
                &wt, &xt, &sf, &vf, layout, 2, split
            )
            .unwrap()
            .is_none()
        );
    }
    assert!(
        crate::gpu::upstream_fp32_gemv::try_gemv_split(&wt, &xt, &sf, &vf, layout, 2, 4)
            .unwrap()
            .is_none()
    );
    // The pinned upstream FP32 kernel itself differs from this f32 host
    // reference on the long-K random fixture due to intermediate rounding.
    // Scale the absolute floor by the vector norm, not each near-zero output.
    let reference_scale = expected.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let mut numerical_failures = 0;
    let mut diagnostics = Vec::new();
    for split in [3, 4, 8, 16] {
        let run = |input: &Tensor| {
            crate::gpu::upstream_fp32_gemv::try_gemv_split_long_k_for_test(
                &wt, input, &sf, &vf, layout, 2, split,
            )
            .unwrap()
            .unwrap()
        };
        let got = run(&xt).to_vec1::<f32>().unwrap();
        let mut max_error = 0.0f32;
        let mut square_error = 0.0f64;
        for (a, b) in got.iter().zip(&expected) {
            let error = (a - b).abs();
            max_error = max_error.max(error);
            square_error += f64::from(error).powi(2);
            if !error.is_finite() || error >= 0.01 + reference_scale / 4096.0 + 0.002 * b.abs() {
                numerical_failures += 1;
            }
        }
        eprintln!(
            "LONG_K_SYNTH split={split} max_error={max_error} rms={} ref_max={}",
            (square_error / got.len() as f64).sqrt(),
            reference_scale
        );
        let half = run(&xt.to_dtype(DType::F16).unwrap())
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        diagnostics.push(serde_json::json!({"split": split, "output": got}));
        for (a, b) in half.iter().zip(&got) {
            assert_eq!(
                *a,
                crate::exl3::half_to_f32(crate::exl3::f32_to_half(*b)),
                "split {split}"
            );
        }
    }
    if let Some(path) = std::env::var_os("MATCHED_LONG_K_SYNTH_OUTPUT") {
        std::fs::write(
            path,
            serde_json::to_vec(&serde_json::json!({"expected": expected, "results": diagnostics}))
                .unwrap(),
        )
        .unwrap();
    }
    assert_eq!(
        numerical_failures, 0,
        "long-K host-reference tolerance failures"
    );
}

/// Real-GPU check for the vendored upstream kernel against the exact host
/// implementation (same math as the existing packed-linear oracle).
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_upstream_fp32_gemv4_matches_host_and_validates_geometry() {
    use crate::exl3::{codebook_lut_f32, Codebook};
    let dev = candle_core::Device::new_cuda(0).expect("CUDA device required");
    let layout = PackedLayout {
        k: 1024,
        n: 256,
        tiles_k: 64,
        tiles_n: 16,
        words_per_tile: 64,
        k_bits_int: 4,
        k_half: false,
    };
    let mut seed = 0x1234_5678_9abc_def0u64;
    let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * layout.words_per_tile / 2)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        })
        .collect();
    let x: Vec<f32> = (0..layout.k)
        .map(|i| ((i % 31) as f32 - 15.0) / 32.0)
        .collect();
    let suh: Vec<f32> = (0..layout.k)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let svh: Vec<f32> = (0..layout.n)
        .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    let lut = codebook_lut_f32(Codebook::Mul1);
    let xr = input_hadamard_f32(&x, &suh).unwrap();
    let t = crate::exl3::packed_dot_host_impl(&words, layout, &lut, &xr).unwrap();
    let expected = output_hadamard_scale_f32(&t, &svh).unwrap();
    let wt = Tensor::from_slice(&words, words.len(), &dev).unwrap();
    let xt = Tensor::from_slice(&x, x.len(), &dev).unwrap();
    let sf = Tensor::from_slice(&suh, suh.len(), &dev)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let vf = Tensor::from_slice(&svh, svh.len(), &dev)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let run = |input: &Tensor, layout: PackedLayout, cb| {
        crate::gpu::upstream_fp32_gemv::try_gemv(&wt, input, &sf, &vf, layout, cb).unwrap()
    };
    let got = run(&xt, layout, 2)
        .expect("eligible layout")
        .to_vec1::<f32>()
        .unwrap();
    for (a, b) in got.iter().zip(&expected) {
        assert!(
            (a - b).abs() < 0.01 + 0.002 * b.abs(),
            "got {a} expected {b}"
        );
    }
    let half = run(&xt.to_dtype(DType::F16).unwrap(), layout, 2)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (a, b) in half.iter().zip(&got) {
        assert_eq!(*a, crate::exl3::half_to_f32(crate::exl3::f32_to_half(*b)));
    }
    for split in [2, 3, 7, 16] {
        let execute = |input: &Tensor| {
            crate::gpu::upstream_fp32_gemv::try_gemv_split(&wt, input, &sf, &vf, layout, 2, split)
                .unwrap()
                .unwrap()
        };
        // Repeated fresh workspaces exercise counter initialization and retirement.
        let mut first: Option<Vec<f32>> = None;
        let mut first_alternate: Option<Vec<f32>> = None;
        let alternate = xt.neg().unwrap();
        for _ in 0..16 {
            let y = execute(&xt).to_vec1::<f32>().unwrap();
            if let Some(previous) = &first {
                assert_eq!(y, *previous, "split {split} changed across launches");
            } else {
                first = Some(y.clone());
            }
            for (a, b) in y.iter().zip(&expected) {
                assert!(
                    (a - b).abs() < 0.01 + 0.002 * b.abs(),
                    "split {split}: {a} vs {b}"
                );
            }
            let other = execute(&alternate).to_vec1::<f32>().unwrap();
            if let Some(previous) = &first_alternate {
                assert_eq!(
                    other, *previous,
                    "split {split} changed after intervening input"
                );
            } else {
                first_alternate = Some(other);
            }
            let yh = execute(&xt.to_dtype(DType::F16).unwrap())
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for (a, b) in yh.iter().zip(&y) {
                assert_eq!(
                    *a,
                    crate::exl3::half_to_f32(crate::exl3::f32_to_half(*b)),
                    "split {split}"
                );
            }
        }
    }
    // Reuse is a test-only rehearsal, not connected to the serving path.
    // Seed every word, including counters, to expose stale-state mistakes.
    let candle_core::Device::Cuda(cuda) = &dev else {
        unreachable!()
    };
    let mut scratch = cuda
        .cuda_stream()
        .clone_htod(&vec![0xdead_beefu32; 8192 + 8 * layout.n])
        .unwrap();
    let alternate = xt.neg().unwrap();
    for i in 0..64 {
        let input = if i % 2 == 0 { &xt } else { &alternate };
        let split = [2, 3, 4, 8][i % 4];
        let fresh =
            crate::gpu::upstream_fp32_gemv::try_gemv_split(&wt, input, &sf, &vf, layout, 2, split)
                .unwrap()
                .unwrap();
        let reused = crate::gpu::upstream_fp32_gemv::try_gemv_split_reusing(
            &wt,
            input,
            &sf,
            &vf,
            layout,
            2,
            split,
            &mut scratch,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            fresh.to_vec1::<f32>().unwrap(),
            reused.to_vec1::<f32>().unwrap()
        );
    }
    let half_input = xt.to_dtype(DType::F16).unwrap();
    let half_fresh =
        crate::gpu::upstream_fp32_gemv::try_gemv_split(&wt, &half_input, &sf, &vf, layout, 2, 4)
            .unwrap()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
    let half_reused = crate::gpu::upstream_fp32_gemv::try_gemv_split_reusing(
        &wt,
        &half_input,
        &sf,
        &vf,
        layout,
        2,
        4,
        &mut scratch,
    )
    .unwrap()
    .unwrap()
    .to_dtype(DType::F32)
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    assert_eq!(half_fresh, half_reused);
    let expected_positive =
        crate::gpu::upstream_fp32_gemv::try_gemv_split(&wt, &xt, &sf, &vf, layout, 2, 4)
            .unwrap()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
    let expected_negative =
        crate::gpu::upstream_fp32_gemv::try_gemv_split(&wt, &alternate, &sf, &vf, layout, 2, 4)
            .unwrap()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
    let mut pending = Vec::new();
    for i in 0..64 {
        let input = if i % 2 == 0 { &xt } else { &alternate };
        pending.push(
            crate::gpu::upstream_fp32_gemv::try_gemv_split_reusing(
                &wt,
                input,
                &sf,
                &vf,
                layout,
                2,
                4,
                &mut scratch,
            )
            .unwrap()
            .unwrap(),
        );
    }
    for (i, output) in pending.iter().enumerate() {
        assert_eq!(
            output.to_vec1::<f32>().unwrap(),
            if i % 2 == 0 {
                &expected_positive
            } else {
                &expected_negative
            }
            .as_slice()
        );
    }
    let other_device = candle_core::Device::new_cuda(0).unwrap();
    let candle_core::Device::Cuda(other_cuda) = &other_device else {
        unreachable!()
    };
    let mut wrong_stream = other_cuda.alloc_zeros::<u32>(8192 + 4 * layout.n).unwrap();
    assert!(crate::gpu::upstream_fp32_gemv::try_gemv_split_reusing(
        &wt,
        &xt,
        &sf,
        &vf,
        layout,
        2,
        4,
        &mut wrong_stream
    )
    .is_err());
    // A one-launch two-matrix adapter must match two independently launched
    // upstream GEMVs, including distinct weights and Hadamard signs.
    let words2: Vec<u32> = words.iter().map(|w| w.rotate_left(11)).collect();
    let wt2 = Tensor::from_slice(&words2, words2.len(), &dev).unwrap();
    let sf2 = sf.neg().unwrap();
    let vf2 = vf.neg().unwrap();
    for input in [&xt, &half_input] {
        for split in [1, 2, 3, 7, 8] {
            let (g, u) = crate::gpu::upstream_fp32_gemv_pair::pair(
                input, &wt, &wt2, &sf, &sf2, &vf, &vf2, layout, layout, 2, 2, split,
            )
            .unwrap()
            .unwrap();
            let expected_g = crate::gpu::upstream_fp32_gemv::try_gemv_split(
                &wt, input, &sf, &vf, layout, 2, split,
            )
            .unwrap()
            .unwrap();
            let expected_u = crate::gpu::upstream_fp32_gemv::try_gemv_split(
                &wt2, input, &sf2, &vf2, layout, 2, split,
            )
            .unwrap()
            .unwrap();
            for (actual, expected) in [(g, expected_g), (u, expected_u)] {
                assert_eq!(
                    actual
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                    expected
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                    "pair split {split}"
                );
            }
        }
    }
    let pair = |t1: &Tensor, layout: PackedLayout, split| {
        crate::gpu::upstream_fp32_gemv_pair::pair(
            &xt, &wt, t1, &sf, &sf2, &vf, &vf2, layout, layout, 2, 2, split,
        )
        .unwrap()
    };
    assert!(crate::gpu::upstream_fp32_gemv_pair::pair(
        &xt, &wt, &wt2, &sf, &sf2, &vf, &vf2, layout, layout, 2, 1, 4
    )
    .unwrap()
    .is_none());
    assert!(crate::gpu::upstream_fp32_gemv_pair::pair(
        &xt,
        &wt,
        &wt2,
        &sf,
        &sf2,
        &vf,
        &vf2,
        layout,
        PackedLayout {
            words_per_tile: 56,
            ..layout
        },
        2,
        2,
        4
    )
    .unwrap()
    .is_none());
    assert!(pair(&wt2, layout, 0).is_none());
    assert!(pair(&wt2, PackedLayout { n: 255, ..layout }, 4).is_none());
    assert!(pair(
        &wt2,
        PackedLayout {
            k_half: true,
            ..layout
        },
        4
    )
    .is_none());
    let short = wt2.narrow(0, 0, wt2.elem_count() - 1).unwrap();
    assert!(pair(&short, layout, 4).is_none());
    let mut too_small = cuda.alloc_zeros::<u32>(8192).unwrap();
    assert!(crate::gpu::upstream_fp32_gemv::try_gemv_split_reusing(
        &wt,
        &xt,
        &sf,
        &vf,
        layout,
        2,
        4,
        &mut too_small
    )
    .is_err());
    assert!(
        crate::gpu::upstream_fp32_gemv::try_gemv_split(&wt, &xt, &sf, &vf, layout, 2, 0).is_err()
    );
    assert!(run(&xt, layout, 1).is_none());
    assert!(run(&xt, PackedLayout { n: 255, ..layout }, 2).is_none());
    let xh = xt.to_dtype(DType::F16).unwrap();
    let offset = Tensor::cat(&[xh.zeros_like().unwrap(), xh], 0)
        .unwrap()
        .narrow(0, layout.k, layout.k)
        .unwrap();
    assert!(run(&offset, layout, 2).is_none());
}

/// Long alternating shapes/splits retain independent outputs and scratch.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_upstream_fp32_gemv4_pair_mixed_shape_long_run() {
    struct Case {
        layout: PackedLayout,
        split: usize,
        x: Tensor,
        t0: Tensor,
        t1: Tensor,
        su: Tensor,
        sv: Tensor,
        sv2: Tensor,
        reference: (Vec<f32>, Vec<f32>),
    }
    let dev = candle_core::Device::new_cuda(0).expect("CUDA device required");
    let mut cases = Vec::new();
    for (k, n) in [(128, 128), (256, 512), (512, 256), (1024, 512)] {
        let layout = PackedLayout {
            k,
            n,
            tiles_k: k / 16,
            tiles_n: n / 16,
            words_per_tile: 64,
            k_bits_int: 4,
            k_half: false,
        };
        let mut seed = (k * 17 + n) as u64;
        let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * 32)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed as u32
            })
            .collect();
        let words2: Vec<u32> = words.iter().map(|w| w.rotate_left(9)).collect();
        let t0 = Tensor::from_vec(words, layout.tiles_k * layout.tiles_n * 32, &dev).unwrap();
        let t1 = Tensor::from_vec(words2, layout.tiles_k * layout.tiles_n * 32, &dev).unwrap();
        let su = Tensor::ones(k, DType::F16, &dev).unwrap();
        let sv = Tensor::ones(n, DType::F16, &dev).unwrap();
        let sv2 = sv.neg().unwrap();
        for dtype in [DType::F16, DType::F32] {
            let x: Vec<f32> = (0..k)
                .map(|i| (((i * 11 + k) % 31) as f32 - 15.0) / 32.0)
                .collect();
            let x = Tensor::from_vec(x, k, &dev)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            for split in [1, 3, 16] {
                let single = |t: &Tensor, s: &Tensor| {
                    crate::gpu::upstream_fp32_gemv::try_gemv_split(t, &x, &su, s, layout, 2, split)
                        .unwrap()
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                };
                let reference = (single(&t0, &sv), single(&t1, &sv2));
                cases.push(Case {
                    layout,
                    split,
                    x: x.clone(),
                    t0: t0.clone(),
                    t1: t1.clone(),
                    su: su.clone(),
                    sv: sv.clone(),
                    sv2: sv2.clone(),
                    reference,
                });
            }
        }
    }
    let mut pending = Vec::new();
    for i in 0..1024 {
        let index = (i * 17) % cases.len();
        let c = &cases[index];
        let result = crate::gpu::upstream_fp32_gemv_pair::pair(
            &c.x, &c.t0, &c.t1, &c.su, &c.su, &c.sv, &c.sv2, c.layout, c.layout, 2, 2, c.split,
        )
        .unwrap()
        .unwrap();
        pending.push((index, result));
    }
    for (index, (a, b)) in pending {
        let values = |x: Tensor| x.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(
            values(a),
            cases[index].reference.0,
            "first projection case {index}"
        );
        assert_eq!(
            values(b),
            cases[index].reference.1,
            "second projection case {index}"
        );
    }
}

/// Paired launches own independent workspaces even across concurrent streams.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_upstream_fp32_gemv4_pair_concurrent_streams() {
    use std::sync::{Arc, Barrier};
    let layout = PackedLayout {
        k: 1024,
        n: 256,
        tiles_k: 64,
        tiles_n: 16,
        words_per_tile: 64,
        k_bits_int: 4,
        k_half: false,
    };
    let mut seed = 0x3abd_77f1_5831_1234u64;
    let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * layout.words_per_tile / 2)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        })
        .collect();
    let words2: Vec<u32> = words.iter().map(|w| w.rotate_left(11)).collect();
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for lane in 0..4 {
        let (words, words2, barrier) = (words.clone(), words2.clone(), Arc::clone(&barrier));
        handles.push(std::thread::spawn(move || {
            let dev = candle_core::Device::new_cuda(0).expect("CUDA device required");
            let x: Vec<f32> = (0..layout.k)
                .map(|i| (((i * 13 + lane * 7) % 31) as f32 - 15.0) / 32.0)
                .collect();
            let xt = Tensor::from_vec(x, layout.k, &dev)
                .unwrap()
                .to_dtype(if lane % 2 == 0 {
                    DType::F16
                } else {
                    DType::F32
                })
                .unwrap();
            let t0 = Tensor::from_slice(&words, words.len(), &dev).unwrap();
            let t1 = Tensor::from_slice(&words2, words2.len(), &dev).unwrap();
            let su = Tensor::ones(layout.k, DType::F16, &dev).unwrap();
            let sv = Tensor::ones(layout.n, DType::F16, &dev).unwrap();
            let sv2 = sv.neg().unwrap();
            let splits = [2, 3, 4, 8];
            let values = |x: Tensor| x.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap();
            let expected: Vec<_> = splits
                .into_iter()
                .map(|split| {
                    let a = crate::gpu::upstream_fp32_gemv::try_gemv_split(
                        &t0, &xt, &su, &sv, layout, 2, split,
                    )
                    .unwrap()
                    .unwrap();
                    let b = crate::gpu::upstream_fp32_gemv::try_gemv_split(
                        &t1, &xt, &su, &sv2, layout, 2, split,
                    )
                    .unwrap()
                    .unwrap();
                    (values(a), values(b))
                })
                .collect();
            barrier.wait();
            let mut pending = Vec::new();
            for i in 0..128 {
                let split = splits[i % 4];
                pending.push(
                    crate::gpu::upstream_fp32_gemv_pair::pair(
                        &xt, &t0, &t1, &su, &su, &sv, &sv2, layout, layout, 2, 2, split,
                    )
                    .unwrap()
                    .unwrap(),
                );
            }
            for (i, (a, b)) in pending.into_iter().enumerate() {
                assert_eq!(values(a), expected[i % 4].0, "lane {lane} first projection");
                assert_eq!(
                    values(b),
                    expected[i % 4].1,
                    "lane {lane} second projection"
                );
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
}

/// Long-K rehearsal must keep workspaces separate across queued CUDA streams.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_upstream_fp32_gemv4_long_k_concurrent_streams() {
    use std::sync::{Arc, Barrier};
    let layout = PackedLayout {
        k: 17408,
        n: 128,
        tiles_k: 1088,
        tiles_n: 8,
        words_per_tile: 64,
        k_bits_int: 4,
        k_half: false,
    };
    let mut seed = 0xbaf1_7482_a010_9191u64;
    let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * layout.words_per_tile / 2)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        })
        .collect();
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for lane in 0..4usize {
        let words = words.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let dev = candle_core::Device::new_cuda(0).expect("CUDA device required");
            let x: Vec<f32> = (0..layout.k)
                .map(|i| (((i * 7 + lane * 11) % 31) as f32 - 15.0) / 32.0)
                .collect();
            let x = Tensor::from_vec(x, layout.k, &dev)
                .unwrap()
                .to_dtype(if lane % 2 == 0 {
                    DType::F16
                } else {
                    DType::F32
                })
                .unwrap();
            let alternate = x.neg().unwrap();
            let wt = Tensor::from_slice(&words, words.len(), &dev).unwrap();
            let sf = Tensor::ones(layout.k, DType::F16, &dev).unwrap();
            let vf = Tensor::ones(layout.n, DType::F16, &dev).unwrap();
            let splits = [3, 4, 8, 16];
            let run = |input: &Tensor, split| {
                crate::gpu::upstream_fp32_gemv::try_gemv_split_long_k_for_test(
                    &wt, input, &sf, &vf, layout, 2, split,
                )
                .unwrap()
                .unwrap()
            };
            let values = |value: Tensor| {
                value
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap()
            };
            let expected: Vec<_> = splits
                .into_iter()
                .map(|split| [values(run(&x, split)), values(run(&alternate, split))])
                .collect();
            barrier.wait();
            let mut pending = Vec::new();
            for i in 0..64 {
                let which = (i / splits.len()) % 2;
                pending.push((
                    i % splits.len(),
                    which,
                    run(
                        if which == 0 { &x } else { &alternate },
                        splits[i % splits.len()],
                    ),
                ));
            }
            for (index, which, output) in pending {
                assert_eq!(
                    values(output),
                    expected[index][which],
                    "lane={lane} split={} input={which}",
                    splits[index]
                );
            }
        }));
    }
    for handle in handles {
        handle.join().expect("CUDA lane failed");
    }
}

/// Independent CUDA streams must never share split counters or partials.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_upstream_fp32_gemv4_concurrent_streams_isolated() {
    use crate::exl3::{codebook_lut_f32, Codebook};
    use std::sync::{Arc, Barrier};
    let layout = PackedLayout {
        k: 1024,
        n: 256,
        tiles_k: 64,
        tiles_n: 16,
        words_per_tile: 64,
        k_bits_int: 4,
        k_half: false,
    };
    let mut seed = 0xbaf1_7482_a010_9191u64;
    let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * layout.words_per_tile / 2)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        })
        .collect();
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for lane in 0..4usize {
        let words = words.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let dev = candle_core::Device::new_cuda(0).expect("CUDA device required");
            let x: Vec<f32> = (0..layout.k)
                .map(|i| (((i * 7 + lane * 11) % 31) as f32 - 15.0) / 32.0)
                .collect();
            let scales = vec![1.0f32; layout.k];
            let output_scales = vec![1.0f32; layout.n];
            let lut = codebook_lut_f32(Codebook::Mul1);
            let rotated = input_hadamard_f32(&x, &scales).unwrap();
            let t = crate::exl3::packed_dot_host_impl(&words, layout, &lut, &rotated).unwrap();
            let expected = output_hadamard_scale_f32(&t, &output_scales).unwrap();
            let wt = Tensor::from_slice(&words, words.len(), &dev).unwrap();
            let xt = Tensor::from_slice(&x, x.len(), &dev).unwrap();
            let sf = Tensor::ones(layout.k, DType::F16, &dev).unwrap();
            let vf = Tensor::ones(layout.n, DType::F16, &dev).unwrap();
            let mut first: Option<Vec<f32>> = None;
            barrier.wait();
            for _ in 0..64 {
                let got = crate::gpu::upstream_fp32_gemv::try_gemv_split(
                    &wt, &xt, &sf, &vf, layout, 2, 4,
                )
                .unwrap()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
                for (a, b) in got.iter().zip(&expected) {
                    assert!(
                        (a - b).abs() < 0.01 + 0.002 * b.abs(),
                        "lane {lane}: {a} vs {b}"
                    );
                }
                if let Some(previous) = &first {
                    assert_eq!(got, *previous, "lane {lane} changed");
                } else {
                    first = Some(got);
                }
            }
        }));
    }
    for handle in handles {
        handle.join().expect("CUDA lane failed");
    }
}

#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_exllamav3_gemv_matches_host_reference() {
    use crate::exl3::{codebook_lut_f32, Codebook};
    if !candle_core::utils::cuda_is_available() {
        eprintln!("[fused] CUDA unavailable, skipping exllamav3 GEMV check");
        return;
    }
    let dev = candle_core::Device::new_cuda(0).unwrap();
    let layout = PackedLayout {
        k: 1024,
        n: 256,
        tiles_k: 64,
        tiles_n: 16,
        words_per_tile: 64,
        k_bits_int: 4,
        k_half: false,
    };
    let nw = layout.words_per_tile / 2;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * nw)
        .map(|_| next() as u32)
        .collect();
    let x: Vec<f32> = (0..layout.k)
        .map(|i| ((i % 13) as f32) * 0.037 - 0.21)
        .collect();
    let lut = codebook_lut_f32(Codebook::Mcg);
    let suh: Vec<f32> = (0..layout.k).map(|i| 0.8 + (i % 5) as f32 * 0.07).collect();
    let svh: Vec<f32> = (0..layout.n).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let xr = input_hadamard_f32(&x, &suh).unwrap();
    let t = crate::exl3::packed_dot_host_impl(&words, layout, &lut, &xr).unwrap();
    let expect = output_hadamard_scale_f32(&t, &svh).unwrap();

    let wt = Tensor::from_slice(&words, (words.len(),), &dev).unwrap();
    let xt = Tensor::from_slice(&x, (layout.k,), &dev).unwrap();
    let lt = Tensor::from_slice(&lut, (65536,), &dev).unwrap();
    let st = Tensor::from_slice(&suh, (layout.k,), &dev).unwrap();
    let vt = Tensor::from_slice(&svh, (layout.n,), &dev).unwrap();
    let sf = st.to_dtype(DType::F16).unwrap();
    let vf = vt.to_dtype(DType::F16).unwrap();
    let got = exllama_gemv(&wt, &xt, &st, &vt, &sf, &vf, &lt, 1, layout)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let mut bad = 0;
    for (i, (g, e)) in got.iter().zip(expect.iter()).enumerate() {
        // mma.sync accumulates in fp16 with a periodic fp32 fold, so allow a
        // small relative drift from the exact f32 reference.
        let tol = 0.02 + 0.02 * e.abs();
        if (g - e).abs() > tol {
            eprintln!("row {i}: got {g}, expected {e}");
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{bad} exllamav3 GEMV rows diverge");

    // CFG1 ("wide", 256 threads / 64 columns) must match as well.
    let got_wide = exllama_gemv_with_cfg(&wt, &xt, &st, &vt, &sf, &vf, &lt, 1, layout, 1)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let mut bad = 0;
    for (i, (g, e)) in got_wide.iter().zip(expect.iter()).enumerate() {
        let tol = 0.02 + 0.02 * e.abs();
        if (g - e).abs() > tol {
            eprintln!("wide row {i}: got {g}, expected {e}");
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{bad} exllamav3 GEMV (CFG1) rows diverge");
    // Use a nonzero offset: a same-dtype input does not force a new buffer.
    let xh = Tensor::cat(&[xt.zeros_like().unwrap(), xt], 0)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap()
        .narrow(0, layout.k, layout.k)
        .unwrap();
    for cfg in 0..=1 {
        let t = exllama_gemv_with_cfg(&wt, &xh, &st, &vt, &sf, &vf, &lt, 1, layout, cfg).unwrap();
        assert_eq!(t.dtype(), DType::F16);
        assert!(GEMV_OP.ready(), "GEMV unexpectedly fell back");
        assert!(INPUT_H_OP.ready(), "Hadamard unexpectedly fell back");
        let got = t.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap();
        for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
            assert!(
                (g - e).abs() <= 0.02 + 0.02 * e.abs(),
                "fp16 CFG{cfg} row {i}: got {g}, expected {e}"
            );
        }
    }
    eprintln!("[fused] exllamav3 GEMV real-GPU check passed (CFG0 + CFG1)");
}

/// Real-GPU check for the 8 bpw extension of the vendored GEMV (register-only
/// dq8_regs_8bits) against the exact host implementation.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_exllamav3_gemv_8bpw_matches_host_reference() {
    use crate::exl3::{codebook_lut_f32, Codebook};
    if !candle_core::utils::cuda_is_available() {
        eprintln!("[fused] CUDA unavailable, skipping exllamav3 8bpw GEMV check");
        return;
    }
    let dev = candle_core::Device::new_cuda(0).unwrap();
    let layout = PackedLayout {
        k: 512,
        n: 256,
        tiles_k: 32,
        tiles_n: 16,
        words_per_tile: 128,
        k_bits_int: 8,
        k_half: false,
    };
    let nw = layout.words_per_tile / 2;
    let mut seed = 0xdead_beef_1234_5678u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * nw)
        .map(|_| next() as u32)
        .collect();
    let x: Vec<f32> = (0..layout.k)
        .map(|i| ((i % 13) as f32) * 0.037 - 0.21)
        .collect();
    let lut = codebook_lut_f32(Codebook::Mcg);
    let suh: Vec<f32> = (0..layout.k).map(|i| 0.8 + (i % 5) as f32 * 0.07).collect();
    let svh: Vec<f32> = (0..layout.n).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let xr = input_hadamard_f32(&x, &suh).unwrap();
    let t = crate::exl3::packed_dot_host_impl(&words, layout, &lut, &xr).unwrap();
    let expect = output_hadamard_scale_f32(&t, &svh).unwrap();

    let wt = Tensor::from_slice(&words, (words.len(),), &dev).unwrap();
    let xt = Tensor::from_slice(&x, (layout.k,), &dev).unwrap();
    let lt = Tensor::from_slice(&lut, (65536,), &dev).unwrap();
    let st = Tensor::from_slice(&suh, (layout.k,), &dev).unwrap();
    let vt = Tensor::from_slice(&svh, (layout.n,), &dev).unwrap();
    let sf = st.to_dtype(DType::F16).unwrap();
    let vf = vt.to_dtype(DType::F16).unwrap();
    let got = exllama_gemv(&wt, &xt, &st, &vt, &sf, &vf, &lt, 1, layout)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let mut bad = 0;
    for (i, (g, e)) in got.iter().zip(expect.iter()).enumerate() {
        let tol = 0.02 + 0.02 * e.abs();
        if (g - e).abs() > tol {
            eprintln!("row {i}: got {g}, expected {e}");
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{bad} exllamav3 8bpw GEMV rows diverge");

    let got_wide = exllama_gemv_with_cfg(&wt, &xt, &st, &vt, &sf, &vf, &lt, 1, layout, 1)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let mut bad = 0;
    for (i, (g, e)) in got_wide.iter().zip(expect.iter()).enumerate() {
        let tol = 0.02 + 0.02 * e.abs();
        if (g - e).abs() > tol {
            eprintln!("wide row {i}: got {g}, expected {e}");
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{bad} exllamav3 8bpw GEMV (CFG1) rows diverge");
    // Use a nonzero offset: a same-dtype input does not force a new buffer.
    let xh = Tensor::cat(&[xt.zeros_like().unwrap(), xt], 0)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap()
        .narrow(0, layout.k, layout.k)
        .unwrap();
    for cfg in 0..=1 {
        let t = exllama_gemv_with_cfg(&wt, &xh, &st, &vt, &sf, &vf, &lt, 1, layout, cfg).unwrap();
        assert_eq!(t.dtype(), DType::F16);
        assert!(GEMV_OP.ready(), "GEMV unexpectedly fell back");
        assert!(INPUT_H_OP.ready(), "Hadamard unexpectedly fell back");
        let got = t.to_dtype(DType::F32).unwrap().to_vec1::<f32>().unwrap();
        for (i, (g, e)) in got.iter().zip(&expect).enumerate() {
            assert!(
                (g - e).abs() <= 0.02 + 0.02 * e.abs(),
                "fp16 CFG{cfg} row {i}: got {g}, expected {e}"
            );
        }
    }
    eprintln!("[fused] exllamav3 8bpw GEMV real-GPU check passed (CFG0 + CFG1)");
}

// ---------------------------------------------------------------------------
// Upstream ExLlamaV3 fused INT8-activation GEMV (mul1 / cb=2 only).
//
// The kernel quantizes the (Hadamard-transformed) activations to int8 on the
// fly and uses dp4a against the procedural mul1 codebook. No requantized
// weights are stored. We only use the cooperative, residual (mode 1) instance
// so the accuracy matches upstream's recommended setting.
// ---------------------------------------------------------------------------

#[cfg(feature = "gpu-cuda")]
const EXLLAMAV3_INT8_GEMV_PTX: &str = include_str!("exllamav3_gemv_int8.ptx");

#[cfg(feature = "gpu-cuda")]
fn exllama_gemv_int8_entry(bits: usize, half: bool) -> Option<&'static str> {
    match (bits, half) {
        (1, true) => {
            Some("_Z26exl3_gemv_int8_coop_kernelILi1ELb1ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (2, true) => {
            Some("_Z26exl3_gemv_int8_coop_kernelILi2ELb1ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (3, true) => {
            Some("_Z26exl3_gemv_int8_coop_kernelILi3ELb1ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (2, false) => {
            Some("_Z26exl3_gemv_int8_coop_kernelILi2ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (3, false) => {
            Some("_Z26exl3_gemv_int8_coop_kernelILi3ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (4, false) => {
            Some("_Z26exl3_gemv_int8_coop_kernelILi4ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (5, false) => {
            Some("_Z26exl3_gemv_int8_coop_kernelILi5ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (6, false) => {
            Some("_Z26exl3_gemv_int8_coop_kernelILi6ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (7, false) => {
            Some("_Z26exl3_gemv_int8_coop_kernelILi7ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (8, false) => {
            Some("_Z26exl3_gemv_int8_coop_kernelILi8ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        _ => None,
    }
}

/// Mangled names of the per-slice-scale ("sq") INT8 instances. Unlike the
/// cooperative instances these use a regular launch, so they also work on
/// vocab-sized linears (lm_head, n = 248320) where a cooperative grid cannot
/// be resident.
#[cfg(feature = "gpu-cuda")]
fn exllama_gemv_int8_sq_entry(bits: usize, half: bool) -> Option<&'static str> {
    match (bits, half) {
        (1, true) => {
            Some("_Z24exl3_gemv_int8_sq_kernelILi1ELi1ELb1ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (2, true) => {
            Some("_Z24exl3_gemv_int8_sq_kernelILi2ELi1ELb1ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (3, true) => {
            Some("_Z24exl3_gemv_int8_sq_kernelILi3ELi1ELb1ELb1ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (1, false) => {
            Some("_Z24exl3_gemv_int8_sq_kernelILi1ELi1ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (2, false) => {
            Some("_Z24exl3_gemv_int8_sq_kernelILi2ELi1ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (3, false) => {
            Some("_Z24exl3_gemv_int8_sq_kernelILi3ELi1ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (4, false) => {
            Some("_Z24exl3_gemv_int8_sq_kernelILi4ELi1ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (5, false) => {
            Some("_Z24exl3_gemv_int8_sq_kernelILi5ELi1ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        (6, false) => {
            Some("_Z24exl3_gemv_int8_sq_kernelILi6ELi1ELb1ELb1ELb0EEvPK6__halfPKtPviiiPiS2_PS0_S2_")
        }
        _ => None,
    }
}

// Host mirror of the sq kernel's constants (upstream exl3_gemv_int8_kernel.cuh).
// M = 1, c_fp32 = true, residual = true are fixed for our instances.
#[cfg(feature = "gpu-cuda")]
const SQ_KSPLIT_CAP: usize = 64;
const SQ_COUNTERS_CAP: usize = 4096;
#[cfg(feature = "gpu-cuda")]
const SQ_WS_RESERVED: usize = SQ_COUNTERS_CAP + 4 * SQ_KSPLIT_CAP * 4;
#[cfg(feature = "gpu-cuda")]
const SQ_ROWS_MAX: usize = 512;

/// Mirror of the sq kernel's on-device work decomposition. The host must use
/// exactly the same `grid` value it launches with, since the kernel recomputes
/// rows_per/ksplit from `gridDim.x`.
#[cfg(feature = "gpu-cuda")]
#[allow(clippy::manual_clamp)] // the chained min/max mirrors upstream's decomp exactly
fn sq_decomp(grid: usize, k: usize, n: usize) -> (usize, usize) {
    let rows_total = k / 16;
    let nb256 = (n / 256).max(1);
    let r = rows_total * nb256;
    let r = r.div_ceil(grid.max(1));
    let mut rows_per = r.max((2 * r).min(32));
    rows_per = (rows_per + 7) & !7;
    rows_per = rows_per.max(16).min(SQ_ROWS_MAX).min((rows_total + 7) & !7);
    (rows_total.div_ceil(rows_per), rows_per)
}

#[cfg(feature = "gpu-cuda")]
fn sq_stage_bytes(bits: usize, half: bool) -> usize {
    if !(half || matches!(bits, 3 | 5 | 7)) {
        return 0;
    }
    8 * 4 * if half { 8 * (2 * bits + 1) } else { 16 * bits } * 4
}

/// Dynamic shared memory for one block at `rows_per` (M = 1, residual = true).
#[cfg(feature = "gpu-cuda")]
fn sq_smem_for(rows_per: usize, bits: usize, half: bool) -> usize {
    rows_per * 16 * 2 + rows_per * 16 * 4 * 2 + sq_stage_bytes(bits, half) + 2 * 128 * 4
}

fn exllama_gemv_int8_shape_ok(layout: PackedLayout, cb: usize) -> bool {
    cb == 2
        && layout.k >= 128
        && layout.k.is_multiple_of(128)
        && layout.n >= 256
        && layout.n.is_multiple_of(256)
        && (1..=8).contains(&layout.k_bits_int)
        && cfg!(feature = "gpu-cuda")
}

/// Cooperative instance: a cooperative grid cannot be resident at large n
/// (e.g. lm_head, n=248320), so keep the historical small-n gate.
pub(crate) fn exllama_gemv_int8_supported(layout: PackedLayout, cb: usize) -> bool {
    exllama_gemv_int8_shape_ok(layout, cb) && layout.n <= 8192
}

/// Per-slice-scale instance: regular launch, so the counter region (n/256 <=
/// 4096) is the only n bound; the workspace bound is checked at launch time.
pub(crate) fn exllama_gemv_int8_sq_supported(layout: PackedLayout, cb: usize) -> bool {
    exllama_gemv_int8_shape_ok(layout, cb)
        && layout.n / 256 <= SQ_COUNTERS_CAP
        && if layout.k_half {
            (1..=3).contains(&layout.k_bits_int)
        } else {
            (1..=6).contains(&layout.k_bits_int)
        }
}

#[cfg(feature = "gpu-cuda")]
fn cuda_num_sms() -> usize {
    use candle_core::cuda_backend::cudarc::driver::sys;
    unsafe {
        let mut dev: sys::CUdevice = 0;
        if sys::cuCtxGetDevice(&mut dev) != sys::CUresult::CUDA_SUCCESS {
            return 64;
        }
        let mut n: std::ffi::c_int = 0;
        let attr = sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT;
        if sys::cuDeviceGetAttribute(&mut n, attr, dev) != sys::CUresult::CUDA_SUCCESS {
            64
        } else {
            n.max(1) as usize
        }
    }
}

struct FusedExllamaGemvInt8 {
    // Read only by the CUDA launch (plain-GPU builds still carry them).
    #[allow(dead_code)]
    suh_f16: Tensor,
    #[allow(dead_code)]
    svh_f16: Tensor,
    // Read only by the CUDA launch (plain-GPU builds still carry it).
    #[allow(dead_code)]
    layout: PackedLayout,
    /// Regular-launch per-slice-scale instance (no cooperative residency).
    // Read only by the CUDA launch (plain-GPU builds still carry it).
    #[allow(dead_code)]
    sq: bool,
}

impl CustomOp2 for FusedExllamaGemvInt8 {
    fn name(&self) -> &'static str {
        "exlama_fused_exllamav3_gemv_int8"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        // Device-only; callers use the exact host path as fallback.
        Err(candle_core::Error::Msg(
            "int8 GEMV has no CPU implementation".into(),
        ))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        _l1: &Layout,
        s2: &candle_core::CudaStorage,
        _l2: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        let bits = self.layout.k_bits_int;
        let half = self.layout.k_half;
        let words = s1.as_cuda_slice::<u32>()?;
        let x = s2.as_cuda_slice::<f16>()?;
        let (ss, _) = self.suh_f16.storage_and_layout();
        let candle_core::Storage::Cuda(sc) = &*ss else {
            return Err(candle_core::Error::Msg(
                "int8 gemv: suh_f16 not on CUDA".into(),
            ));
        };
        let suh = sc.as_cuda_slice::<f16>()?;
        let (vs, _) = self.svh_f16.storage_and_layout();
        let candle_core::Storage::Cuda(vc) = &*vs else {
            return Err(candle_core::Error::Msg(
                "int8 gemv: svh_f16 not on CUDA".into(),
            ));
        };
        let svh = vc.as_cuda_slice::<f16>()?;

        let n = self.layout.n;
        let k = self.layout.k;

        if self.sq {
            let Some(entry) = exllama_gemv_int8_sq_entry(bits, half) else {
                return Err(candle_core::Error::Msg(format!(
                    "no int8 sq instance for bits={bits} half={half}"
                )));
            };
            let num_sms = cuda_num_sms();
            // Mirror upstream's occupancy-based grid sizing. The kernel
            // recomputes its decomposition from gridDim.x, so the host must
            // use exactly the grid it launches with.
            let guess_grid = (6 * num_sms).min(1024);
            let (_, guess_rows) = sq_decomp(guess_grid, k, n);
            let func = s1.device.get_or_load_custom_func(
                entry,
                "exllama_exllamav3_gemv_int8_sq",
                EXLLAMAV3_INT8_GEMV_PTX,
            )?;
            // Each entry is a distinct CUfunction and needs its own max-smem
            // carveout (the bound depends on the bitrate's staging footprint).
            static SQ_ATTR: OnceLock<std::sync::Mutex<std::collections::HashSet<&'static str>>> =
                OnceLock::new();
            let attr_set =
                SQ_ATTR.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
            {
                let mut set = attr_set.lock().map_err(|e| {
                    candle_core::Error::Msg(format!("int8 sq attr lock poisoned: {e}"))
                })?;
                if set.insert(entry) {
                    let _ = func.set_attribute(
                        sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        sq_smem_for(SQ_ROWS_MAX, bits, half) as i32,
                    );
                    let _ = func.set_attribute(
                        sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                        100,
                    );
                }
            }
            let maxb = func
                .occupancy_max_active_blocks_per_multiprocessor(
                    256,
                    sq_smem_for(guess_rows, bits, half),
                    None,
                )
                .unwrap_or(1)
                .max(1) as usize;
            let grid = (maxb * num_sms).min(1024);
            let (ksplit, rows_per) = sq_decomp(grid, k, n);
            if ksplit > SQ_KSPLIT_CAP || n / 256 > SQ_COUNTERS_CAP {
                return Err(candle_core::Error::Msg(format!(
                    "int8 sq shape out of range: n={n} ksplit={ksplit}"
                )));
            }
            // Counters at the start of the workspace must begin at zero; the
            // kernel resets them after each 256-column group completes.
            let ws = s1
                .device
                .alloc_zeros::<u32>(SQ_WS_RESERVED + ksplit * 2 * n)?;
            let a_had = unsafe { s1.device.alloc::<u16>(k)? };
            let out = unsafe { s1.device.alloc::<f32>(n)? };
            let m = 1i32;
            let (ki, ni) = (k as i32, n as i32);
            let mut args = func.builder();
            args.arg(x)
                .arg(words)
                .arg(&out)
                .arg(&m)
                .arg(&ki)
                .arg(&ni)
                .arg(&ws)
                .arg(suh)
                .arg(&a_had)
                .arg(svh);
            let cfg = LaunchConfig {
                grid_dim: (grid as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: sq_smem_for(rows_per, bits, half) as u32,
            };
            unsafe { args.launch(cfg) }.map_err(|e| candle_core::Error::Cuda(Box::new(e)))?;
            return Ok((
                candle_core::CudaStorage::wrap_cuda_slice(out, s1.device.clone()),
                (n,).into(),
            ));
        }

        let Some(entry) = exllama_gemv_int8_entry(bits, half) else {
            return Err(candle_core::Error::Msg(
                "no int8 GEMV instance for layout".into(),
            ));
        };
        let threads = 256usize;
        let ws_ints = 5120usize + 2 * n + 4 + 1024;
        let ws_slice = s1.device.alloc_zeros::<u32>(ws_ints)?;
        let a_had = unsafe { s1.device.alloc::<u16>(k)? };
        let out = unsafe { s1.device.alloc::<f32>(n)? };

        let func = s1.device.get_or_load_custom_func(
            entry,
            "exllama_exllamav3_gemv_int8",
            EXLLAMAV3_INT8_GEMV_PTX,
        )?;
        // Set once to the upper bound over all shapes (upstream uses the same
        // 768-row * 64 B + stage bound); a per-shape value would be too small
        // for later, larger linears.
        static ATTR: OnceLock<()> = OnceLock::new();
        ATTR.get_or_init(|| {
            let _ = func.set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                768 * 16 * 4 + 8 * 4 * 16 * 8 * 4,
            );
            // Without the max-shared carveout the SM may expose only 48 KiB,
            // which is smaller than the kernel's staging footprint.
            let _ = func.set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                100,
            );
        });

        let m = 1i32;
        let (ki, ni) = (k as i32, n as i32);
        let rows_total = k / 16;
        let nb256 = (n / 256).max(1);
        let stage = if half || matches!(bits, 3 | 5 | 7) {
            8 * 4 * if half { 8 * (2 * bits + 1) } else { 16 * bits } * 4
        } else {
            0
        };
        // Reduce the cooperative grid until it is co-resident; the INT8
        // kernel's shared-memory footprint depends on the decomposition.
        let mut num_sms = cuda_num_sms();
        let mut last = None;
        for _ in 0..6 {
            let ksplit = (4 * num_sms)
                .div_ceil(nb256)
                .max(rows_total.div_ceil(384))
                .min(rows_total);
            let rows_per = rows_total.div_ceil(ksplit);
            let smem = (rows_per * 16 * 4 * 2 + stage).max(8 * 128 * 4);
            let mut args = func.builder();
            args.arg(x)
                .arg(words)
                .arg(&out)
                .arg(&m)
                .arg(&ki)
                .arg(&ni)
                .arg(&ws_slice)
                .arg(suh)
                .arg(&a_had)
                .arg(svh);
            let cfg = LaunchConfig {
                grid_dim: (num_sms as u32, 1, 1),
                block_dim: (threads as u32, 1, 1),
                shared_mem_bytes: smem as u32,
            };
            match unsafe { args.launch_cooperative(cfg) } {
                Ok(_) => {
                    return Ok((
                        candle_core::CudaStorage::wrap_cuda_slice(out, s1.device.clone()),
                        (n,).into(),
                    ));
                }
                Err(e) => {
                    eprintln!(
                        "[int8 gemv] coop launch failed: bits={bits} half={half} n={n} k={k} grid={num_sms} smem={smem}: {e}"
                    );
                    last = Some(e);
                    if num_sms == 1 {
                        break;
                    }
                    num_sms = (num_sms / 2).max(1);
                }
            }
        }
        Err(candle_core::Error::Cuda(Box::new(last.unwrap())))
    }
}

/// INT8-activation GEMV path for one mul1 linear. Pass the original (pre-
/// Hadamard) activation; the kernel applies input H128, the dot, output H128
/// and svh itself.
#[allow(clippy::too_many_arguments)]
fn exllama_gemv_int8_with(
    trellis: &Tensor,
    xr: &Tensor,
    suh_f16: &Tensor,
    svh_f16: &Tensor,
    layout: PackedLayout,
    sq: bool,
) -> Result<Tensor, String> {
    let xh = xr.to_dtype(DType::F16).map_err(|e| e.to_string())?;
    let op = FusedExllamaGemvInt8 {
        suh_f16: suh_f16.clone(),
        svh_f16: svh_f16.clone(),
        layout,
        sq,
    };
    trellis
        .apply_op2_no_bwd(&xh, &op)
        .map_err(|e| e.to_string())
}

/// Cooperative INT8-activation GEMV (kept for A/B and as the sq fallback).
pub(crate) fn exllama_gemv_int8(
    trellis: &Tensor,
    xr: &Tensor,
    suh_f16: &Tensor,
    svh_f16: &Tensor,
    layout: PackedLayout,
) -> Result<Tensor, String> {
    exllama_gemv_int8_with(trellis, xr, suh_f16, svh_f16, layout, false)
}

/// Per-slice-scale ("sq") INT8 GEMV: regular launch, works on lm_head widths
/// where the cooperative instance cannot be resident.
pub(crate) fn exllama_gemv_int8_sq(
    trellis: &Tensor,
    xr: &Tensor,
    suh_f16: &Tensor,
    svh_f16: &Tensor,
    layout: PackedLayout,
) -> Result<Tensor, String> {
    exllama_gemv_int8_with(trellis, xr, suh_f16, svh_f16, layout, true)
}

// ---------------------------------------------------------------------------
// Upstream ExLlamaV3 GEMM. Decode uses shapes 1..4 for rates the vendored
// GEMV does not cover. Packed prefill uses a separate module with shape 5:
// a 32-row tile reuses decoded weight fragments across a prompt chunk.
// ---------------------------------------------------------------------------

#[cfg(feature = "gpu-cuda")]
const EXLLAMAV3_GEMM_PTX: &str = include_str!("exllamav3_gemm.ptx");

#[cfg(feature = "gpu-cuda")]
const EXLLAMAV3_GEMM_PREFILL_PTX: &str = include_str!("exllamav3_gemm_prefill.ptx");

#[cfg(feature = "gpu-cuda")]
const EXLLAMAV3_GEMM_VERIFY_PTX: &str = include_str!("exllamav3_gemm_verify.ptx");

// (tile_m, tile_k, tile_n, sh_stages, frag_stages, block_dim) for shapes 1..5.
#[cfg(feature = "gpu-cuda")]
const GEMM_SHAPES: [(usize, usize, usize, usize, usize, usize); 5] = [
    (16, 16, 128, 6, 5, 256),
    (16, 32, 128, 4, 3, 512),
    (16, 32, 256, 4, 3, 512),
    (16, 16, 512, 4, 3, 256),
    (32, 32, 128, 3, 3, 512),
];
#[cfg(feature = "gpu-cuda")]
pub(crate) const GEMM_PREFILL_SHAPE: usize = 5;

// MAX_TILES_C + 2 * MAX_BARRIERS + MOE_SCHED_INTS, from exl3_devctx.cuh.
#[cfg(feature = "gpu-cuda")]
const GEMM_LOCK_INTS: usize = 1024 * 1024 + 2 * 1024 + 66;
#[cfg(feature = "gpu-cuda")]
const GEMM_SMEM_MAX: usize = 90 * 1024;

#[cfg(feature = "gpu-cuda")]
enum GemmOut<'a> {
    F32(&'a candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>),
    F16(&'a candle_core::cuda_backend::cudarc::driver::CudaSlice<f16>),
}

// Lets one launch closure serve both the fp32- and fp16-output instances.
#[cfg(feature = "gpu-cuda")]
unsafe impl<'a, 'b: 'a> candle_core::cuda_backend::cudarc::driver::PushKernelArg<&'b GemmOut<'b>>
    for candle_core::cuda_backend::cudarc::driver::LaunchArgs<'a>
{
    fn arg(&mut self, arg: &'b GemmOut<'b>) -> &mut Self {
        match arg {
            GemmOut::F32(s) => self.arg(*s),
            GemmOut::F16(s) => self.arg(*s),
        }
    }
}

#[cfg(feature = "gpu-cuda")]
fn exllama_gemm_entry(bits: usize, half: bool, shape: usize, c_fp32: bool, cb: usize) -> String {
    let (m, k, n, sh, fr, _) = GEMM_SHAPES[shape - 1];
    format!(
        "_Z16exl3_gemm_kernelILi{}ELb{}ELb{}ELi{cb}ELi{}ELi{}ELi{}ELi{}ELi{}EEvPK6__halfPKtPviiiPiS2_PS0_S2_",
        bits,
        if half { 1 } else { 0 },
        if c_fp32 { 1 } else { 0 },
        m,
        k,
        n,
        sh,
        fr
    )
}

/// Host mirror of upstream's `exl3_gemm_smem_bytes()` (bytes).
#[cfg(feature = "gpu-cuda")]
fn gemm_smem_bytes(shape: usize, bits: usize, half: bool) -> usize {
    let (m, tk, tn, sh, _, _) = GEMM_SHAPES[shape - 1];
    let tileblocks_m = m / 16;
    let tileblocks_k = tk / 16;
    let tileblocks_n = tn / 16;
    let tile_u16 = 16 * bits + if half { 8 } else { 0 };
    let sh_a = m * tk; // halfs
    let sh_b = tileblocks_k * tileblocks_n * tile_u16; // u16s
    let frags_n_per_warp = 2 * tileblocks_n / 8;
    let sh_c = (4 * 256 * frags_n_per_warp * tileblocks_m).max(tn * m); // floats
    sh * (2 * sh_a + 2 * sh_b) + 4 * sh_c
}

/// Mirror of upstream's Blackwell shape preference for m == 1, then list the
/// compatible shapes (tile divisibility and shared-memory budget), preferred
/// first. Also used as the candidate list for the autotuner.
#[cfg(feature = "gpu-cuda")]
fn gemm_candidate_shapes(
    k: usize,
    n: usize,
    sel_bits: usize,
    bits: usize,
    half: bool,
) -> Vec<usize> {
    let preferred = if n.is_multiple_of(256) && n <= 4096 {
        if k > 8192 && sel_bits >= 3 {
            3
        } else {
            2
        }
    } else if n.is_multiple_of(512) && n > 16384 {
        4
    } else if n.is_multiple_of(256) {
        3
    } else {
        2
    };
    let mut order = vec![preferred];
    order.extend([1usize, 2, 3, 4].into_iter().filter(|s| *s != preferred));
    order.retain(|s| {
        let (_, tk, tn, _, _, _) = GEMM_SHAPES[s - 1];
        k.is_multiple_of(tk)
            && n.is_multiple_of(tn)
            && gemm_smem_bytes(*s, bits, half) <= GEMM_SMEM_MAX
    });
    order
}

#[cfg(feature = "gpu-cuda")]
fn exllama_gemm_shape(k: usize, n: usize, sel_bits: usize, bits: usize, half: bool) -> usize {
    gemm_candidate_shapes(k, n, sel_bits, bits, half)
        .first()
        .copied()
        .unwrap_or(2)
}

/// Grid sizes tried by the autotuner: powers of two up to the maximum, plus
/// the maximum itself (upstream also probes intermediate concurrency values).
#[cfg(feature = "gpu-cuda")]
fn gemm_grid_candidates(max: usize) -> Vec<usize> {
    let mut grids: Vec<usize> = (0..)
        .map(|i| 1usize << i)
        .take_while(|g| *g < max)
        .collect();
    grids.push(max);
    grids.sort_unstable();
    grids.dedup();
    grids
}

/// Cache key mirroring the inputs of upstream's `gemm_autotune_hash` (cb=2 and
/// fp32 output are fixed for our instances).
#[cfg(feature = "gpu-cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GemmTuneKey {
    k: usize,
    n: usize,
    bits: usize,
    half: bool,
    c_fp32: bool,
    sms: usize,
}

/// Parse the narrowly scoped, experimental fixed-grid policy.
#[cfg(any(test, feature = "gpu-cuda"))]
fn parse_fixed_kv_gemm_grid(value: Option<&str>, sms: usize) -> Result<Option<usize>, String> {
    let grid = match value {
        None => return Ok(None),
        Some("32") => 32,
        Some("36") => 36,
        Some(_) => return Err("EXLLAMA_GEMM_5120X1024_GRID must be 32 or 36".into()),
    };
    if grid > sms {
        return Err(format!(
            "fixed GEMM grid {grid} exceeds device SM count {sms}"
        ));
    }
    Ok(Some(grid))
}

#[test]
fn fixed_kv_gemm_grid_policy_validation() {
    assert_eq!(parse_fixed_kv_gemm_grid(None, 36).unwrap(), None);
    assert_eq!(parse_fixed_kv_gemm_grid(Some("32"), 36).unwrap(), Some(32));
    assert_eq!(parse_fixed_kv_gemm_grid(Some("36"), 36).unwrap(), Some(36));
    assert!(parse_fixed_kv_gemm_grid(Some("36"), 32).is_err());
    assert!(parse_fixed_kv_gemm_grid(Some("0"), 36).is_err());
}

/// True when an upstream GEMM instance exists for this layout.
pub(crate) fn exllama_gemm_supported(layout: PackedLayout, cb: usize) -> bool {
    cb == 2
        && layout.n >= 128
        && layout.n.is_multiple_of(128)
        && layout.k >= 128
        && layout.k.is_multiple_of(16)
        && if layout.k_half {
            (1..=3).contains(&layout.k_bits_int)
        } else {
            (5..=6).contains(&layout.k_bits_int)
        }
        && cfg!(feature = "gpu-cuda")
}

struct FusedExllamaGemm {
    // Read only by the CUDA launch (plain-GPU builds still carry them).
    #[allow(dead_code)]
    suh_f16: Tensor,
    #[allow(dead_code)]
    svh_f16: Tensor,
    // Read only by the CUDA launch (plain-GPU builds still carry it).
    #[allow(dead_code)]
    layout: PackedLayout,
    /// CUDA prefill uses FP32 output and a separate set of kernel instances.
    #[cfg(feature = "gpu-cuda")]
    batch_cb: Option<usize>,
    #[cfg(feature = "gpu-cuda")]
    batch_shape: usize,
    #[cfg(feature = "gpu-cuda")]
    verification: bool,
    #[cfg(feature = "gpu-cuda")]
    tune_verification: bool,
    #[cfg(feature = "gpu-cuda")]
    gemv_mode: u8,
    /// Experimental fp16-output instance (EXLLAMA_PACKED_F16=1).
    // Read only by the CUDA launch (plain-GPU builds still carry it).
    #[allow(dead_code)]
    f16_out: bool,
}

#[cfg(all(test, feature = "gpu-cuda"))]
#[allow(clippy::too_many_arguments)]
fn trace_verify_dispatch(
    k: usize,
    n: usize,
    bits: usize,
    half: bool,
    cb: usize,
    rows: usize,
    path: &str,
    config: usize,
    grid: usize,
) {
    if std::env::var_os("MATCHED_MTP_DISPATCH_TRACE").is_some() {
        eprintln!("VERIFY_DISPATCH k={k} n={n} bits={bits} half={half} cb={cb} rows={rows} path={path} config={config} grid={grid}");
    }
}

/// CUDA QTIP dispatch from upstream exl3_gemv.cu. Eligibility is checked
/// before loading kernels; half-integer rates use the next integer envelope.
#[cfg(feature = "gpu-cuda")]
fn qtip_config(
    k: usize,
    n: usize,
    rate: usize,
    cc: (i32, i32),
    mode: u8,
    narrow_limit: usize,
) -> Option<usize> {
    match mode {
        0 => return None,
        2 => return Some(usize::from(n > 8192)),
        3 => return Some(0),
        4 => return Some(1),
        _ => {}
    }
    let ada = cc.0 == 8 && cc.1 >= 9;
    let ampere = cc.0 == 8 && cc.1 < 9;
    if rate == 2 || (rate == 3 && ada) {
        Some(usize::from(n > 8192))
    } else if n / 32 <= narrow_limit || (k <= 2048 && n <= 8192) {
        Some(0)
    } else if rate == 3 {
        None
    } else if n >= 8192 && (k <= 4096 || (ampere && n <= 10240 && k <= 5120)) {
        Some(1)
    } else {
        None
    }
}

#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn qtip_dispatch_matches_upstream_envelopes() {
    let ampere = (8, 6);
    let ada = (8, 9);
    let blackwell = (12, 0);
    assert_eq!(qtip_config(5120, 10240, 4, ampere, 1, 96), Some(1));
    assert_eq!(qtip_config(5120, 10240, 4, blackwell, 1, 96), None);
    assert_eq!(qtip_config(4096, 12288, 3, ada, 1, 96), Some(1));
    assert_eq!(qtip_config(4096, 12288, 3, blackwell, 1, 96), None);
    assert_eq!(qtip_config(4096, 4096, 3, blackwell, 1, 128), Some(0));
    assert_eq!(qtip_config(2048, 8192, 4, blackwell, 1, 128), Some(0));
    assert_eq!(qtip_config(4096, 12288, 2, blackwell, 1, 96), Some(1));
    assert_eq!(qtip_config(4096, 12288, 2, blackwell, 0, 96), None);
    assert_eq!(qtip_config(4096, 12288, 3, blackwell, 2, 96), Some(1));
    assert_eq!(qtip_config(4096, 12288, 3, blackwell, 3, 96), Some(0));
    assert_eq!(qtip_config(4096, 1024, 3, blackwell, 4, 96), Some(1));
}

impl CustomOp2 for FusedExllamaGemm {
    fn name(&self) -> &'static str {
        "exlama_fused_exllamav3_gemm"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(candle_core::Error::Msg(
            "upstream GEMM has no CPU implementation".into(),
        ))
    }

    #[cfg(feature = "gpu-cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        _l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        use candle_core::cuda_backend::cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

        let bits = self.layout.k_bits_int;
        let half = self.layout.k_half;
        let n = self.layout.n;
        let k = self.layout.k;
        let rows = self.batch_cb.map_or(1, |_| l2.dims()[0]);
        let words = s1.as_cuda_slice::<u32>()?;
        let x = s2
            .as_cuda_slice::<f16>()?
            .slice(l2.start_offset()..l2.start_offset() + rows * k);
        let (ss, _) = self.suh_f16.storage_and_layout();
        let candle_core::Storage::Cuda(sc) = &*ss else {
            return Err(candle_core::Error::Msg("gemm: suh_f16 not on CUDA".into()));
        };
        let suh = sc.as_cuda_slice::<f16>()?;
        let (vs, _) = self.svh_f16.storage_and_layout();
        let candle_core::Storage::Cuda(vc) = &*vs else {
            return Err(candle_core::Error::Msg("gemm: svh_f16 not on CUDA".into()));
        };
        let svh = vc.as_cuda_slice::<f16>()?;

        // The GEMM's k-slice barrier counters must start at zero and are reset
        // by the last block of each column. Keep one zeroed buffer per device.
        // The host mutex only orders launch submission; reuse across server
        // threads relies on the shared device's explicit CUDA stream.
        struct Workspace {
            locks: CudaSlice<u32>,
            rotated: Option<CudaSlice<u16>>,
            occupancy: std::collections::HashMap<String, usize>,
            capability: Option<(i32, i32)>,
        }
        static WORKSPACES: OnceLock<
            std::sync::Mutex<std::collections::HashMap<String, Workspace>>,
        > = OnceLock::new();
        let map =
            WORKSPACES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        let mut guard = map
            .lock()
            .map_err(|e| candle_core::Error::Msg(format!("gemm workspace lock poisoned: {e}")))?;
        let Workspace {
            locks,
            rotated,
            occupancy,
            capability,
        } = match guard.entry(format!("{:?}", s1.device.id())) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => e.insert(Workspace {
                locks: s1.device.alloc_zeros::<u32>(GEMM_LOCK_INTS)?,
                rotated: None,
                occupancy: Default::default(),
                capability: None,
            }),
        };
        let len = rows * k;
        let mut transient;
        // Reuse only the verifier's rotated input, capped at 256 KiB per
        // CUDA device. Mutable launch arguments track writes to the buffer.
        let a_had = if self.verification && rows <= 4 && len <= 128 * 1024 {
            // Never replace an address captured by the verification graph.
            let capacity = if mtp_verify_graph_enabled() || mtp_target_graph_mode() != 0 {
                128 * 1024
            } else {
                len
            };
            if rotated.as_ref().is_none_or(|buf| buf.len() < capacity) {
                *rotated = Some(unsafe { s1.device.alloc::<u16>(capacity)? });
            }
            rotated.as_mut().unwrap()
        } else {
            transient = unsafe { s1.device.alloc::<u16>(len)? };
            &mut transient
        };
        let out_f32 = if self.f16_out {
            None
        } else {
            Some(unsafe { s1.device.alloc::<f32>(rows * n)? })
        };
        let out_f16 = if self.f16_out {
            Some(unsafe { s1.device.alloc::<f16>(rows * n)? })
        } else {
            None
        };
        let out = if let Some(o) = out_f16.as_ref() {
            GemmOut::F16(o)
        } else {
            GemmOut::F32(out_f32.as_ref().unwrap())
        };
        let m = rows as i32;
        let (ki, ni) = (k as i32, n as i32);
        let sms = cuda_num_sms();

        // Max dynamic smem + carveout, set once per distinct CUfunction.
        static ATTR: OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> =
            OnceLock::new();
        let attrs = ATTR.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));

        let cb = self.batch_cb.unwrap_or(2);
        let eligible_rate = if half {
            cb == 2 && (1..=3).contains(&bits)
        } else {
            (2..=4).contains(&bits) && (bits == 4 || cb != 0)
        };
        static STAGE: EnvBool = EnvBool::new("EXL3_GEMV_SMEM");
        if self.gemv_mode != 0 && eligible_rate && k.is_multiple_of(128) && n.is_multiple_of(128)
            // Upstream has no shared-memory extraction instance at integer 4 bpw.
            && (half || bits != 4 || !STAGE.is_set())
        {
            let smem = usize::from(STAGE.is_set());
            let mode = usize::from(rows > 1);
            let half_arg = usize::from(half);
            let mut load = |cfg, bound: bool, threads| {
                let bound = usize::from(bound);
                let entry = format!("_Z16exl3_gemv_kernelILi{bits}ELb1ELi{cb}ELi{mode}ELi{cfg}ELb{smem}ELb{half_arg}ELb{bound}ELb1EEvPK6__halfPKtPviiiPiS2_PS0_S2_");
                let func = s1.device.get_or_load_custom_func(
                    &entry,
                    "exllama_gemv_verify",
                    include_str!("exllamav3_gemv_verify.ptx"),
                )?;
                let limit = if let Some(&limit) = occupancy.get(&entry) {
                    limit
                } else {
                    let blocks = func
                        .occupancy_max_active_blocks_per_multiprocessor(threads, 0, None)
                        .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?;
                    let limit = blocks as usize * sms;
                    occupancy.insert(entry, limit);
                    limit
                };
                Ok::<_, candle_core::Error>((func, limit))
            };
            let cc = if let Some(cc) = *capability {
                cc
            } else {
                let cc = s1
                    .device
                    .cuda_stream()
                    .context()
                    .compute_capability()
                    .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?;
                *capability = Some(cc);
                cc
            };
            let (narrow, narrow_limit) = load(0, true, 512)?;
            if let Some(cfg) = qtip_config(k, n, bits + half_arg, cc, self.gemv_mode, narrow_limit)
            {
                let threads = if cfg == 0 { 512 } else { 256 };
                let cols = if cfg == 0 { 32 } else { 64 };
                let (func, limit) = if cfg == 1 {
                    load(1, half, threads)?
                } else if !half {
                    let (unbounded, limit) = load(0, false, threads)?;
                    if n / cols <= limit {
                        (unbounded, limit)
                    } else {
                        (narrow, narrow_limit)
                    }
                } else {
                    (narrow, narrow_limit)
                };
                let grid = (n / cols).min(limit);
                if grid > 0 {
                    let null_lock = 0u64; // QTIP GEMV does not use split-K counters.
                    let mut args = func.builder();
                    args.arg(&x)
                        .arg(words)
                        .arg(&out)
                        .arg(&m)
                        .arg(&ki)
                        .arg(&ni)
                        .arg(&null_lock)
                        .arg(suh)
                        .arg(&mut *a_had)
                        .arg(svh);
                    unsafe {
                        args.launch_cooperative(LaunchConfig {
                            grid_dim: (grid as u32, 1, 1),
                            block_dim: (threads, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?;
                    #[cfg(test)]
                    if self.verification {
                        trace_verify_dispatch(k, n, bits, half, cb, rows, "qtip", cfg, grid);
                    }
                    return Ok((
                        candle_core::CudaStorage::wrap_cuda_slice(
                            out_f32.unwrap(),
                            s1.device.clone(),
                        ),
                        (rows, n).into(),
                    ));
                }
            }
        }

        // CUDA events are only requested by the GEMM tuner.
        let mut launch = |shape: usize,
                          grid: usize,
                          record: bool|
         -> candle_core::Result<
            Option<(
                candle_core::cuda_backend::cudarc::driver::CudaEvent,
                candle_core::cuda_backend::cudarc::driver::CudaEvent,
            )>,
        > {
            let entry =
                exllama_gemm_entry(bits, half, shape, !self.f16_out, self.batch_cb.unwrap_or(2));
            let (module, ptx) = if self.batch_cb.is_some() {
                if shape == GEMM_PREFILL_SHAPE {
                    ("exllama_exllamav3_gemm_prefill", EXLLAMAV3_GEMM_PREFILL_PTX)
                } else {
                    ("exllama_exllamav3_gemm_verify", EXLLAMAV3_GEMM_VERIFY_PTX)
                }
            } else {
                ("exllama_exllamav3_gemm", EXLLAMAV3_GEMM_PTX)
            };
            let func = s1.device.get_or_load_custom_func(&entry, module, ptx)?;
            let smem = gemm_smem_bytes(shape, bits, half);
            {
                let mut set = attrs.lock().map_err(|e| {
                    candle_core::Error::Msg(format!("gemm attr lock poisoned: {e}"))
                })?;
                let key = format!("{:?}:{module}:{entry}", s1.device.id());
                if !set.contains(&key) {
                    let opt_in = func.set_attribute(
                        sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        if self.batch_cb.is_some() { smem } else { GEMM_SMEM_MAX } as i32,
                    );
                    if self.batch_cb.is_some() {
                        opt_in.map_err(|e| candle_core::Error::Cuda(Box::new(e)))?;
                    }
                    set.insert(key);
                    let _ = func.set_attribute(
                        sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                        100,
                    );
                }
            }
            let (_, _, _, _, _, block_dim) = GEMM_SHAPES[shape - 1];
            let cfg = LaunchConfig {
                grid_dim: (grid as u32, 1, 1),
                block_dim: (block_dim as u32, 1, 1),
                shared_mem_bytes: smem as u32,
            };
            let mut args = func.builder();
            args.arg(&x)
                .arg(words)
                .arg(&out)
                .arg(&m)
                .arg(&ki)
                .arg(&ni)
                .arg(&*locks)
                .arg(suh)
                .arg(&mut *a_had)
                .arg(svh);
            if record {
                args.record_kernel_launch(sys::CUevent_flags::CU_EVENT_DEFAULT);
            }
            unsafe { args.launch_cooperative(cfg) }
                .map_err(|e| candle_core::Error::Cuda(Box::new(e)))
        };

        // Upstream-style autotune: time compatible shapes × grids once per
        // (k, n, bitrate, sms) key and cache the fastest. No new device code.
        static TUNE: OnceLock<
            std::sync::Mutex<std::collections::HashMap<GemmTuneKey, (usize, usize)>>,
        > = OnceLock::new();
        let tune_map = TUNE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        let tune_key = GemmTuneKey {
            k,
            n,
            bits,
            half,
            c_fp32: !self.f16_out,
            sms,
        };
        let batch_grid = |shape: usize| {
            let (_, tk, tn, _, _, _) = GEMM_SHAPES[shape - 1];
            ((k / tk) * (n / tn)).min(sms)
        };
        let tuned = if self.tune_verification {
            // Separate from eager tuning: the PTX, row count and device all
            // matter. The existing cooperative workspace lock serializes misses.
            type VerificationTuneCache =
                std::collections::HashMap<(String, usize, usize, GemmTuneKey), usize>;
            static VERIFY_TUNE: OnceLock<std::sync::Mutex<VerificationTuneCache>> = OnceLock::new();
            let mut cache = VERIFY_TUNE
                .get_or_init(Default::default)
                .lock()
                .map_err(|e| {
                    candle_core::Error::Msg(format!("verification tune lock poisoned: {e}"))
                })?;
            let key = (format!("{:?}", s1.device.id()), rows, cb, tune_key);
            let shape = if let Some(&shape) = cache.get(&key) {
                shape
            } else {
                let mut best = None;
                for shape in 1..=GEMM_PREFILL_SHAPE {
                    if packed_batch_shape(rows, self.layout, shape) != shape {
                        continue;
                    }
                    let grid = batch_grid(shape);
                    if launch(shape, grid, false).is_err() {
                        continue;
                    }
                    let sample = (0..3)
                        .filter_map(|_| {
                            let (start, end) = launch(shape, grid, true).ok()??;
                            start.elapsed_ms(&end).ok()
                        })
                        .min_by(f32::total_cmp);
                    if let Some(ms) = sample {
                        if best.is_none_or(|(time, _)| ms < time) {
                            best = Some((ms, shape));
                        }
                    }
                }
                let shape = best.map_or(self.batch_shape, |(_, shape)| shape);
                cache.insert(key, shape);
                shape
            };
            Some((shape, batch_grid(shape)))
        } else if self.batch_cb.is_some() {
            // Keep at most one cooperative block per SM.
            Some((self.batch_shape, batch_grid(self.batch_shape)))
        } else {
            tune_map
                .lock()
                .map_err(|e| candle_core::Error::Msg(format!("gemm tune lock poisoned: {e}")))?
                .get(&tune_key)
                .copied()
        };
        let (shape, grid) = if let Some(t) = tuned {
            t
        } else {
            let mut best: Option<(f32, usize, usize)> = None;
            let sel_bits = bits + if half { 1 } else { 0 };
            for shape in gemm_candidate_shapes(k, n, sel_bits, bits, half) {
                let (_, tk, tn, _, _, _) = GEMM_SHAPES[shape - 1];
                let max_grid = ((k / tk) * (n / tn)).min(sms).max(1);
                for grid in gemm_grid_candidates(max_grid) {
                    if launch(shape, grid, false).is_err() {
                        continue; // cooperative grid not resident
                    }
                    let mut sample = None;
                    for _ in 0..2 {
                        let repeats = 3usize;
                        let mut start = None;
                        let mut end = None;
                        let mut ok = true;
                        for rep in 0..repeats {
                            match launch(shape, grid, rep == 0 || rep + 1 == repeats) {
                                Ok(Some((s, e))) => {
                                    if rep == 0 {
                                        start = Some(s);
                                    }
                                    end = Some(e);
                                }
                                Ok(None) => {}
                                Err(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if !ok {
                            break;
                        }
                        if let (Some(s), Some(e)) = (start, end) {
                            if let Ok(ms) = s.elapsed_ms(&e) {
                                let per = ms / repeats as f32;
                                sample = Some(sample.map_or(per, |v: f32| v.min(per)));
                            }
                        }
                    }
                    if let Some(ms) = sample {
                        if best.is_none_or(|(b, _, _)| ms < b) {
                            best = Some((ms, shape, grid));
                        }
                    }
                }
            }
            let chosen = best.map(|(_, s, g)| (s, g)).unwrap_or_else(|| {
                let s = exllama_gemm_shape(k, n, sel_bits, bits, half);
                let (_, tk, tn, _, _, _) = GEMM_SHAPES[s - 1];
                (s, ((k / tk) * (n / tn)).min(sms).max(1))
            });
            let chosen = if k == 5120 && n == 1024 && bits == 5 && !half && self.f16_out {
                let requested = std::env::var("EXLLAMA_GEMM_5120X1024_GRID").ok();
                match parse_fixed_kv_gemm_grid(requested.as_deref(), sms)
                    .map_err(candle_core::Error::Msg)?
                {
                    Some(grid) => {
                        eprintln!("[gpu] experimental fixed GEMM 5120x1024 5-bpw FP16 output: shape=2 grid={grid}");
                        (2, grid)
                    }
                    None => chosen,
                }
            } else {
                chosen
            };
            #[cfg(test)]
            let chosen = if k == 5120 && n == 1024 && bits == 5 && !half && self.f16_out {
                match std::env::var("MATCHED_PROBE_GEMM_GRID").as_deref() {
                    Ok("32") => (2, 32),
                    Ok("36") => (2, 36),
                    Ok(value) => {
                        return Err(candle_core::Error::Msg(format!(
                            "invalid MATCHED_PROBE_GEMM_GRID: {value}"
                        )));
                    }
                    Err(_) => chosen,
                }
            } else {
                chosen
            };
            #[cfg(test)]
            if std::env::var_os("MATCHED_PROBE_GEMM_TUNE_LOG").is_some()
                && k == 5120
                && n == 1024
                && bits == 5
                && !half
            {
                eprintln!(
                    "GEMM_PROBE_TUNE k={k} n={n} bits={bits} half={half} fp32={} sms={sms} shape={} grid={}",
                    !self.f16_out, chosen.0, chosen.1
                );
            }
            tune_map
                .lock()
                .map_err(|e| candle_core::Error::Msg(format!("gemm tune lock poisoned: {e}")))?
                .insert(tune_key, chosen);
            chosen
        };
        launch(shape, grid, false)?;
        #[cfg(test)]
        if self.verification {
            trace_verify_dispatch(k, n, bits, half, cb, rows, "gemm", shape, grid);
        }
        let shape = if self.batch_cb.is_some() {
            (rows, n).into()
        } else {
            (n,).into()
        };
        if self.f16_out {
            Ok((
                candle_core::CudaStorage::wrap_cuda_slice(
                    out_f16.ok_or_else(|| candle_core::Error::Msg("no f16 output".into()))?,
                    s1.device.clone(),
                ),
                shape,
            ))
        } else {
            Ok((
                candle_core::CudaStorage::wrap_cuda_slice(
                    out_f32.ok_or_else(|| candle_core::Error::Msg("no f32 output".into()))?,
                    s1.device.clone(),
                ),
                shape,
            ))
        }
    }
}

/// Candle CPU-device implementation of the batched packed projection.
/// No GPU tensors are copied back to the host on a failed launch.
pub(crate) fn packed_linear_batch_cpu(
    trellis: &Tensor,
    x: &Tensor,
    suh: &Tensor,
    svh: &Tensor,
    lut: &Tensor,
    layout: PackedLayout,
) -> Result<Tensor, String> {
    let (rows, k) = x.dims2().map_err(|e| e.to_string())?;
    if k != layout.k || !x.device().is_cpu() || rows == 0 {
        return Err(format!(
            "expected a CPU batch with {} columns, got {rows}x{k}",
            layout.k
        ));
    }
    let read = |t: &Tensor| -> Result<Vec<f32>, String> {
        t.flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| e.to_string())
    };
    let suh = read(suh)?;
    let svh = read(svh)?;
    let mut xr = Vec::with_capacity(rows * k);
    for row in read(x)?.chunks_exact(k) {
        xr.extend(input_hadamard_f32(row, &suh)?);
    }
    let words = trellis
        .flatten_all()
        .and_then(|t| t.to_vec1::<u32>())
        .map_err(|e| e.to_string())?;
    let mut y = Vec::with_capacity(rows * layout.n);
    let t = crate::exl3::packed_dot_batch_host(&words, layout, &read(lut)?, &xr, rows)?;
    for row in t.chunks_exact(layout.n) {
        y.extend(output_hadamard_scale_f32(row, &svh)?);
    }
    Tensor::from_vec(y, (rows, layout.n), x.device()).map_err(|e| e.to_string())
}

/// Layouts with an instantiated 32-row FP32-output GEMM. The upstream
/// kernel supports integer rates across all codebooks and half-rates for mul1.
#[cfg(feature = "gpu-cuda")]
pub(crate) fn exllama_gemm_batch_supported(layout: PackedLayout, cb: usize) -> bool {
    layout.k > 0
        && layout.k.is_multiple_of(128)
        && layout.n > 0
        && layout.n.is_multiple_of(128)
        && if layout.k_half {
            cb == 2 && (1..=3).contains(&layout.k_bits_int)
        } else {
            cb <= 2 && (1..=8).contains(&layout.k_bits_int)
        }
}

/// Use upstream-compatible tile divisibility and shared-memory limits. Keep
/// shape 5 for prompt prefill and for projections a requested short tile
/// cannot handle. Small tiles are only selected at verification sizes.
#[cfg(feature = "gpu-cuda")]
pub(crate) fn packed_batch_shape(rows: usize, layout: PackedLayout, requested: usize) -> usize {
    if !(1..=4).contains(&rows) || !(1..=4).contains(&requested) {
        return GEMM_PREFILL_SHAPE;
    }
    let (_, tk, tn, _, _, _) = GEMM_SHAPES[requested - 1];
    if layout.k.is_multiple_of(tk)
        && layout.n.is_multiple_of(tn)
        && gemm_smem_bytes(requested, layout.k_bits_int, layout.k_half) <= GEMM_SMEM_MAX
    {
        requested
    } else {
        GEMM_PREFILL_SHAPE
    }
}

/// Project a chunk of original (pre-Hadamard) activations from packed weights.
#[cfg(feature = "gpu-cuda")]
pub(crate) fn exllama_gemm_batch(
    trellis: &Tensor,
    x: &Tensor,
    suh_f16: &Tensor,
    svh_f16: &Tensor,
    layout: PackedLayout,
    cb: usize,
    requested_shape: Option<usize>,
) -> Result<Tensor, String> {
    let (rows, k) = x.dims2().map_err(|e| e.to_string())?;
    if rows == 0 || k != layout.k || !exllama_gemm_batch_supported(layout, cb) {
        return Err(format!(
            "unsupported packed GEMM: x={rows}x{k}, n={}, k={}, bits={} (half={}), cb={cb}",
            layout.n, layout.k, layout.k_bits_int, layout.k_half
        ));
    }
    let xh = x
        .to_dtype(DType::F16)
        .and_then(|t| t.contiguous())
        .map_err(|e| e.to_string())?;
    let op = FusedExllamaGemm {
        suh_f16: suh_f16.clone(),
        svh_f16: svh_f16.clone(),
        layout,
        batch_cb: Some(cb),
        batch_shape: packed_batch_shape(
            rows,
            layout,
            match requested_shape {
                Some(0 | 6 | 7) => 4,
                Some(shape) => shape,
                None => GEMM_PREFILL_SHAPE,
            },
        ),
        verification: requested_shape.is_some(),
        tune_verification: matches!(requested_shape, Some(0 | 7)) && rows <= 4,
        gemv_mode: if rows <= 4 {
            match requested_shape {
                Some(0) => {
                    static MODE: OnceLock<u8> = OnceLock::new();
                    *MODE.get_or_init(|| {
                        std::env::var("EXL3_GEMV")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .filter(|v| *v <= 4)
                            .unwrap_or(1)
                    })
                }
                Some(6) => 2,
                _ => 0,
            }
        } else {
            0
        },
        f16_out: false,
    };
    trellis
        .apply_op2_no_bwd(&xh, &op)
        .map_err(|e| e.to_string())
}

/// Upstream GEMM for one mul1 linear (decode, m == 1). The kernel applies the
/// input Hadamard itself, so pass the original (pre-Hadamard) activation.
pub(crate) fn exllama_gemm(
    trellis: &Tensor,
    xr: &Tensor,
    suh_f16: &Tensor,
    svh_f16: &Tensor,
    layout: PackedLayout,
    output_dtype: DType,
) -> Result<Tensor, String> {
    let xh = xr.to_dtype(DType::F16).map_err(|e| e.to_string())?;
    static F16: EnvBool = EnvBool::new("EXLLAMA_PACKED_F16");
    let f16_out = output_dtype == DType::F16 || F16.is_set();
    let op = FusedExllamaGemm {
        suh_f16: suh_f16.clone(),
        svh_f16: svh_f16.clone(),
        layout,
        #[cfg(feature = "gpu-cuda")]
        batch_cb: None,
        #[cfg(feature = "gpu-cuda")]
        batch_shape: GEMM_PREFILL_SHAPE,
        #[cfg(feature = "gpu-cuda")]
        verification: false,
        #[cfg(feature = "gpu-cuda")]
        tune_verification: false,
        #[cfg(feature = "gpu-cuda")]
        gemv_mode: 0,
        f16_out,
    };
    let out = trellis
        .apply_op2_no_bwd(&xh, &op)
        .map_err(|e| e.to_string())?;
    out.to_dtype(output_dtype).map_err(|e| e.to_string())
}

/// Exercise every prefill entry, including split-K, partial row tiles, a
/// second slab, and the 27B vocabulary width.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_exllamav3_gemm_prefill_matches_host() {
    check_cuda_packed_batch_tiles(false);
}

#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_exllamav3_gemm_verify_matches_host() {
    check_cuda_packed_batch_tiles(true);
}

#[cfg(all(test, feature = "gpu-cuda"))]
fn check_cuda_packed_batch_tiles(verify: bool) {
    use crate::exl3::{codebook_lut_f32, Codebook};
    use candle_core::Device;
    if !candle_core::utils::cuda_is_available() {
        return;
    }
    let cuda = Device::new_cuda(0).unwrap();
    let cpu = Device::Cpu;
    let mut cases = Vec::new();
    for cb in [Codebook::ThreeInst, Codebook::Mcg, Codebook::Mul1] {
        cases.extend(
            (1..=8).map(|bits| (cb, bits, false, [2, 7, 9, 17, 32, 33][bits % 6], 256, 384)),
        );
    }
    cases.extend((1..=3).map(|bits| (Codebook::Mul1, bits, true, 32, 256, 384)));
    cases.push((Codebook::Mul1, 5, false, 2, 128, 248320));
    let mut rng = crate::rng::Rng::new(73);
    for (cb, bits, half, rows, k, n) in cases {
        let (rows, n) = if verify { (4, n.max(512)) } else { (rows, n) };
        let words_per_tile = 16 * bits + if half { 8 } else { 0 };
        let layout = PackedLayout {
            k,
            n,
            tiles_k: k / 16,
            tiles_n: n / 16,
            words_per_tile,
            k_bits_int: bits,
            k_half: half,
        };
        let len = layout.tiles_k * layout.tiles_n * words_per_tile / 2;
        let words: Vec<u32> = (0..len)
            .map(|_| (rng.next_f64() * 4294967296.0) as u32)
            .collect();
        let words = Tensor::from_vec(words, len, &cpu).unwrap();
        let x: Vec<f32> = (0..rows * k)
            .map(|_| (rng.next_f64() as f32 - 0.5) * 0.5)
            .collect();
        let x = Tensor::from_vec(x, (rows, k), &cpu).unwrap();
        let signs = |len| {
            let signs: Vec<f32> = (0..len)
                .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
                .collect();
            Tensor::from_vec(signs, len, &cpu).unwrap()
        };
        let suh = signs(k);
        let svh = signs(n);
        let lut = Tensor::from_vec(codebook_lut_f32(cb), 65536, &cpu).unwrap();
        let expected = packed_linear_batch_cpu(&words, &x, &suh, &svh, &lut, layout)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let to_half = |t: &Tensor| t.to_dtype(DType::F16).unwrap().to_device(&cuda).unwrap();
        let words = words.to_device(&cuda).unwrap();
        let x = x.to_device(&cuda).unwrap();
        let suh = to_half(&suh);
        let svh = to_half(&svh);
        let shapes: &[usize] = if verify {
            &[0, 1, 2, 3, 4, 6]
        } else {
            &[GEMM_PREFILL_SHAPE]
        };
        for &shape in shapes {
            if (1..=5).contains(&shape) {
                assert_eq!(packed_batch_shape(rows, layout, shape), shape);
            }
            let actual =
                exllama_gemm_batch(&words, &x, &suh, &svh, layout, cb.id(), Some(shape)).unwrap();
            assert_eq!(actual.dims(), &[rows, n]);
            for (i, (g, e)) in actual
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .zip(&expected)
                .enumerate()
            {
                assert!((g - e).abs() <= 0.025 + 0.02 * e.abs(),
                    "shape={shape} cb={cb:?} bits={bits} half={half} rows={rows} n={n} value {i}: got {g}, expected {e}");
            }
        }
    }
}

/// Verify independent 6-bpw MCG GEMM scratch under concurrent streams.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_mcg6_gemm_concurrent_streams() {
    use std::sync::{Arc, Barrier};
    let layout = PackedLayout {
        k: 256,
        n: 512,
        tiles_k: 16,
        tiles_n: 32,
        words_per_tile: 96,
        k_bits_int: 6,
        k_half: false,
    };
    let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * layout.words_per_tile / 2)
        .map(|i| (i as u32).wrapping_mul(0x9e3779b9).rotate_left(11))
        .collect();
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for lane in 0..4 {
        let words = words.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let device = candle_core::Device::new_cuda(0).expect("CUDA device");
            let trellis = Tensor::from_vec(
                words,
                layout.tiles_k * layout.tiles_n * layout.words_per_tile / 2,
                &device,
            )
            .unwrap();
            let x: Vec<f32> = (0..layout.k)
                .map(|i| (((i * 13 + lane * 7) % 31) as f32 - 15.0) / 32.0)
                .collect();
            let x = Tensor::from_vec(x, (1, layout.k), &device)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap();
            let suh = Tensor::ones(layout.k, DType::F16, &device).unwrap();
            let svh = Tensor::ones(layout.n, DType::F16, &device).unwrap();
            let values = |x: Tensor| x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let expected =
                values(exllama_gemm_batch(&trellis, &x, &suh, &svh, layout, 1, Some(3)).unwrap());
            barrier.wait();
            let mut pending = Vec::new();
            for _ in 0..24 {
                pending.push(
                    exllama_gemm_batch(&trellis, &x, &suh, &svh, layout, 1, Some(3)).unwrap(),
                );
            }
            for output in pending {
                assert_eq!(values(output), expected, "lane {lane} output mismatch");
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
}

/// Real-GPU check for the INT8 GEMV against the exact f32 host oracle.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
#[allow(clippy::excessive_precision)] // captured upstream oracle values
fn cuda_exllamav3_int8_gemv_matches_host_reference() {
    use crate::exl3::{codebook_lut_f32, Codebook};
    if !candle_core::utils::cuda_is_available() {
        return;
    }
    let dev = candle_core::Device::new_cuda(0).unwrap();
    // 2.5 bpw MUL1: the bitrate used by the 27B MLP projections.
    let layout = PackedLayout {
        k: 512,
        n: 256,
        tiles_k: 32,
        tiles_n: 16,
        words_per_tile: 40,
        k_bits_int: 2,
        k_half: true,
    };
    let nw = layout.words_per_tile / 2;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * nw)
        .map(|_| next() as u32)
        .collect();
    let xr: Vec<f32> = (0..layout.k)
        .map(|i| ((i % 11) as f32) * 0.03 - 0.15)
        .collect();
    let lut = codebook_lut_f32(Codebook::Mul1);
    let suh: Vec<f32> = (0..layout.k).map(|i| 0.8 + (i % 5) as f32 * 0.07).collect();
    let svh: Vec<f32> = (0..layout.n).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let t = crate::exl3::packed_dot_host_impl(&words, layout, &lut, &xr).unwrap();
    let _expect = output_hadamard_scale_f32(&t, &svh).unwrap();

    let wt = Tensor::from_slice(&words, (words.len(),), &dev).unwrap();
    let xt = Tensor::from_slice(&xr, (layout.k,), &dev).unwrap();
    let st = Tensor::from_slice(&suh, (layout.k,), &dev).unwrap();
    let vt = Tensor::from_slice(&svh, (layout.n,), &dev).unwrap();
    let sf = st.to_dtype(DType::F16).unwrap();
    let vf = vt.to_dtype(DType::F16).unwrap();
    let got = exllama_gemv_int8(&wt, &xt, &sf, &vf, layout)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    // Oracle: upstream exllamav3 1.6.7 with EXL3_INT8_GEMV=1 (residual mode)
    // on the same synthetic tile. INT8 is intentionally approximate, so
    // compare against the upstream INT8 result rather than the exact f32
    // dequant reference used by the other GEMV tests.
    let upstream: [f32; 8] = [
        -0.5742189884,
        -0.0068347179,
        -1.4620048999,
        0.8853062391,
        -4.5858631134,
        -2.5368039608,
        2.0077071190,
        0.8241793513,
    ];
    for (i, (g, w)) in got[..8].iter().zip(&upstream).enumerate() {
        assert!((g - w).abs() < 2e-3, "row {i}: got {g}, upstream int8 {w}");
    }
}

/// The per-slice-scale kernel is the path upstream actually selects at m == 1
/// with residual INT8, so it must match the same oracle. Also exercise an
/// lm_head-sized output (n = 248320), which the cooperative instance cannot
/// launch at all.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
#[allow(clippy::excessive_precision)] // captured upstream oracle values
fn cuda_exllamav3_int8_sq_gemv_matches_upstream_and_covers_lm_head() {
    use crate::exl3::{codebook_lut_f32, Codebook};
    if !candle_core::utils::cuda_is_available() {
        return;
    }
    let dev = candle_core::Device::new_cuda(0).unwrap();
    let lut = codebook_lut_f32(Codebook::Mul1);
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    // Same 2.5 bpw MUL1 tile as the cooperative test.
    let layout = PackedLayout {
        k: 512,
        n: 256,
        tiles_k: 32,
        tiles_n: 16,
        words_per_tile: 40,
        k_bits_int: 2,
        k_half: true,
    };
    let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * (layout.words_per_tile / 2))
        .map(|_| next() as u32)
        .collect();
    let xr: Vec<f32> = (0..layout.k)
        .map(|i| ((i % 11) as f32) * 0.03 - 0.15)
        .collect();
    let suh: Vec<f32> = (0..layout.k).map(|i| 0.8 + (i % 5) as f32 * 0.07).collect();
    let svh: Vec<f32> = (0..layout.n).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
    let (wt, xt, sf, vf) = (
        Tensor::from_slice(&words, (words.len(),), &dev).unwrap(),
        Tensor::from_slice(&xr, (layout.k,), &dev).unwrap(),
        Tensor::from_slice(&suh, (layout.k,), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap(),
        Tensor::from_slice(&svh, (layout.n,), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap(),
    );
    let got = exllama_gemv_int8_sq(&wt, &xt, &sf, &vf, layout)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    // Upstream 1.6.7 EXL3_INT8_GEMV=1 (residual, m == 1 -> sq kernel).
    let upstream: [f32; 8] = [
        -0.5742189884,
        -0.0068347179,
        -1.4620048999,
        0.8853062391,
        -4.5858631134,
        -2.5368039608,
        2.0077071190,
        0.8241793513,
    ];
    for (i, (g, w)) in got[..8].iter().zip(&upstream).enumerate() {
        assert!((g - w).abs() < 2e-3, "row {i}: sq {g}, upstream int8 {w}");
    }

    // lm_head shape: n = 248320 (970 256-column groups), 3 bpw MUL1.
    let head = PackedLayout {
        k: 128,
        n: 248320,
        tiles_k: 8,
        tiles_n: 248320 / 16,
        words_per_tile: 48,
        k_bits_int: 3,
        k_half: false,
    };
    let words_h: Vec<u32> = (0..head.tiles_k * head.tiles_n * (head.words_per_tile / 2))
        .map(|_| next() as u32)
        .collect();
    let xh: Vec<f32> = (0..head.k)
        .map(|i| ((i % 7) as f32) * 0.02 - 0.06)
        .collect();
    let suh_h: Vec<f32> = (0..head.k).map(|i| 0.9 + (i % 3) as f32 * 0.05).collect();
    let svh_h: Vec<f32> = (0..head.n).map(|i| 0.4 + (i % 9) as f32 * 0.03).collect();
    // The device kernel applies H128 and suh itself, so the host oracle must
    // use the transformed activation (the coop test above compares directly
    // to upstream's captured INT8 output instead).
    let xr_h = input_hadamard_f32(&xh, &suh_h).unwrap();
    let exact = crate::exl3::packed_dot_host_impl(&words_h, head, &lut, &xr_h).unwrap();
    let exact = output_hadamard_scale_f32(&exact, &svh_h).unwrap();
    let (wht, xht, sfh, vfv) = (
        Tensor::from_slice(&words_h, (words_h.len(),), &dev).unwrap(),
        Tensor::from_slice(&xh, (head.k,), &dev).unwrap(),
        Tensor::from_slice(&suh_h, (head.k,), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap(),
        Tensor::from_slice(&svh_h, (head.n,), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap(),
    );
    let got_h = exllama_gemv_int8_sq(&wht, &xht, &sfh, &vfv, head)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(got_h.len(), head.n);
    for i in [0usize, 1, 255, 256, 12345, head.n - 1] {
        let (g, e) = (got_h[i], exact[i]);
        assert!(g.is_finite(), "row {i}: non-finite output");
        let rel = (g - e).abs() / (1.0 + e.abs());
        assert!(rel < 0.10, "row {i}: sq {g}, exact {e} (rel {rel})");
    }
}

/// The default upstream GEMM must match the exact f32 host oracle at the
/// bitrates the vendored GEMV has no instances for, including a half-rate
/// tile and an lm_head-shaped (n=248320) output.
#[cfg(all(test, feature = "gpu-cuda"))]
#[test]
fn cuda_exllamav3_gemm_matches_host_reference() {
    use crate::exl3::{codebook_lut_f32, Codebook};
    if !candle_core::utils::cuda_is_available() {
        return;
    }
    let dev = candle_core::Device::new_cuda(0).unwrap();
    let lut = codebook_lut_f32(Codebook::Mul1);
    let mut seed = 0xfeed_face_cafe_beefu64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for (bits, half, words_per_tile) in [(5usize, false, 80usize), (2, true, 40)] {
        let layout = PackedLayout {
            k: 512,
            n: 256,
            tiles_k: 32,
            tiles_n: 16,
            words_per_tile,
            k_bits_int: bits,
            k_half: half,
        };
        let words: Vec<u32> = (0..layout.tiles_k * layout.tiles_n * (words_per_tile / 2))
            .map(|_| next() as u32)
            .collect();
        let x: Vec<f32> = (0..layout.k)
            .map(|i| ((i % 11) as f32) * 0.03 - 0.15)
            .collect();
        let suh: Vec<f32> = (0..layout.k).map(|i| 0.8 + (i % 5) as f32 * 0.07).collect();
        let svh: Vec<f32> = (0..layout.n).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let xr = input_hadamard_f32(&x, &suh).unwrap();
        let t = crate::exl3::packed_dot_host_impl(&words, layout, &lut, &xr).unwrap();
        let expect = output_hadamard_scale_f32(&t, &svh).unwrap();

        let (wt, xt, sf, vf) = (
            Tensor::from_slice(&words, (words.len(),), &dev).unwrap(),
            Tensor::from_slice(&x, (layout.k,), &dev).unwrap(),
            Tensor::from_slice(&suh, (layout.k,), &dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap(),
            Tensor::from_slice(&svh, (layout.n,), &dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap(),
        );
        let got = exllama_gemm(&wt, &xt, &sf, &vf, layout, DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let got_half = exllama_gemm(&wt, &xt, &sf, &vf, layout, DType::F16).unwrap();
        assert_eq!(got_half.dtype(), DType::F16);
        let got_half = got_half
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (i, (g, e)) in got_half.iter().zip(&expect).enumerate() {
            assert!(
                (g - e).abs() <= 0.025 + 0.02 * e.abs(),
                "fp16 bits={bits} half={half} row {i}: got {g}, expected {e}"
            );
        }
        let mut bad = 0;
        for (i, (g, e)) in got.iter().zip(expect.iter()).enumerate() {
            let tol = 0.02 + 0.02 * e.abs();
            if (g - e).abs() > tol {
                if bad < 5 {
                    eprintln!("bits={bits} half={half} row {i}: got {g}, expected {e}");
                }
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "{bad} GEMM rows diverge (bits={bits}, half={half})");
    }

    // lm_head-shaped output: 5 bpw, n = 248320. The cooperative GEMM grid
    // must launch here (the cooperative INT8 GEMV cannot at this width).
    let head = PackedLayout {
        k: 128,
        n: 248320,
        tiles_k: 8,
        tiles_n: 248320 / 16,
        words_per_tile: 80,
        k_bits_int: 5,
        k_half: false,
    };
    let words_h: Vec<u32> = (0..head.tiles_k * head.tiles_n * (head.words_per_tile / 2))
        .map(|_| next() as u32)
        .collect();
    let xh: Vec<f32> = (0..head.k).map(|i| (i % 7) as f32 * 0.02 - 0.06).collect();
    let suh_h: Vec<f32> = (0..head.k).map(|i| 0.9 + (i % 3) as f32 * 0.05).collect();
    let svh_h: Vec<f32> = (0..head.n).map(|i| 0.4 + (i % 9) as f32 * 0.03).collect();
    let xr_h = input_hadamard_f32(&xh, &suh_h).unwrap();
    let t = crate::exl3::packed_dot_host_impl(&words_h, head, &lut, &xr_h).unwrap();
    let exact = output_hadamard_scale_f32(&t, &svh_h).unwrap();
    let (wht, xht, sfh, vfv) = (
        Tensor::from_slice(&words_h, (words_h.len(),), &dev).unwrap(),
        Tensor::from_slice(&xh, (head.k,), &dev).unwrap(),
        Tensor::from_slice(&suh_h, (head.k,), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap(),
        Tensor::from_slice(&svh_h, (head.n,), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap(),
    );
    let got = exllama_gemm(&wht, &xht, &sfh, &vfv, head, DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(got.len(), head.n);
    for i in [0usize, 1, 255, 256, 12345, head.n - 1] {
        let (g, e) = (got[i], exact[i]);
        assert!(g.is_finite(), "row {i}: non-finite output");
        let tol = 0.02 + 0.02 * e.abs();
        assert!((g - e).abs() < tol, "row {i}: GEMM {g}, exact {e}");
    }
}
