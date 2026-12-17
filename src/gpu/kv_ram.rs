//! One pinned host image per parked sequence, with contiguous tensor segments.
//! As in upstream CPUPageCache, transfers use the cache tensors' ordered
//! device stream. G3c's first tier keeps only parked sequences, not a global
//! prefix index. Each transfer batch synchronizes once before handoff.
use std::ffi::c_void;
use std::sync::Arc;

use candle_core::cuda_backend::cudarc::driver::{
    sys, CudaStream, DevicePtr, DevicePtrMut, PinnedHostSlice,
};
use candle_core::cuda_backend::CudaDType;
use candle_core::{
    CpuStorage, CudaStorage, DType, Device, InplaceOp1, Layout, Result, Shape, Storage, Tensor,
};
use half::{bf16, f16};

use crate::kv_ram::{Budget, Reservation};

struct Segment {
    offset: usize,
    bytes: usize,
    shape: Shape,
    dtype: DType,
}

pub(super) struct Image {
    host: PinnedHostSlice<u8>,
    segments: Vec<Segment>,
    device: Device,
    // Free the host allocation before returning its admission budget.
    _charge: Reservation,
}

fn cuda_error(
    e: candle_core::cuda_backend::cudarc::driver::result::DriverError,
) -> candle_core::Error {
    candle_core::Error::Cuda(Box::new(e))
}

struct Transfer(Option<Arc<CudaStream>>);
impl Transfer {
    fn finish(mut self) -> Result<()> {
        self.0.as_ref().unwrap().synchronize().map_err(cuda_error)?;
        self.0.take();
        Ok(())
    }
}
impl Drop for Transfer {
    fn drop(&mut self) {
        // On failed submission (or unwind) drain earlier copies before the
        // backing allocation can be released or reused.
        if let Some(stream) = self.0.take() {
            stream.context().record_err(stream.synchronize());
        }
    }
}

impl Image {
    pub(super) fn capture(
        device: &Device,
        tensors: &[Tensor],
        budget: &Arc<Budget>,
    ) -> Result<Option<Self>> {
        let mut size = 0usize;
        let mut segments = Vec::new();
        for t in tensors {
            if !t.device().same_device(device) || !t.is_contiguous() || t.elem_count() == 0 {
                candle_core::bail!("invalid device tensor for pinned KV offload");
            }
            let dtype = t.dtype();
            if !matches!(dtype, DType::F16 | DType::BF16 | DType::F32 | DType::U32) {
                candle_core::bail!("unsupported pinned KV dtype {dtype:?}");
            }
            let bytes = t
                .elem_count()
                .checked_mul(dtype.size_in_bytes())
                .ok_or_else(overflow)?;
            let offset = size.checked_next_multiple_of(256).ok_or_else(overflow)?;
            size = offset.checked_add(bytes).ok_or_else(overflow)?;
            segments.push(Segment {
                offset,
                bytes,
                shape: t.shape().clone(),
                dtype,
            });
        }
        // Conservative host-page rounding (including 64 KiB platforms).
        let charge = size
            .checked_next_multiple_of(64 * 1024)
            .ok_or_else(overflow)?;
        if size == 0 || charge >= isize::MAX as usize {
            candle_core::bail!("invalid pinned KV image size");
        }
        let Some(reservation) = budget.reserve(charge) else {
            return Ok(None);
        };
        let stream = device.as_cuda_device()?.cuda_stream();
        // The entire used region is written by CUDA before it is read back.
        // Padding is never read. Default pinning also allows future CPU reads
        // of populated regions without write-combined-memory penalties.
        let mut host = unsafe { stream.context().alloc_pinned_with_flags::<u8>(charge, 0) }
            .map_err(cuda_error)?;
        let ptr = host.as_mut_ptr().map_err(cuda_error)?;
        let transfer = Transfer(Some(stream.clone()));
        for (src, seg) in tensors.iter().zip(&segments) {
            let (storage, layout) = src.storage_and_layout();
            let Storage::Cuda(storage) = &*storage else {
                candle_core::bail!("expected CUDA storage");
            };
            let dst = ptr.wrapping_add(seg.offset);
            match seg.dtype {
                DType::F16 => download::<f16>(storage, layout, dst, seg.bytes, &stream)?,
                DType::BF16 => download::<bf16>(storage, layout, dst, seg.bytes, &stream)?,
                DType::F32 => download::<f32>(storage, layout, dst, seg.bytes, &stream)?,
                DType::U32 => download::<u32>(storage, layout, dst, seg.bytes, &stream)?,
                _ => unreachable!("validated dtype"),
            }
        }
        transfer.finish()?;
        Ok(Some(Self {
            host,
            segments,
            device: device.clone(),
            _charge: reservation,
        }))
    }

    pub(super) fn restore(&self, device: &Device, tensors: &[Tensor]) -> Result<()> {
        if !self.device.same_device(device)
            || self.segments.len() != tensors.len()
            || self.segments.iter().zip(tensors).any(|(s, t)| {
                s.shape != *t.shape()
                    || s.dtype != t.dtype()
                    || !t.is_contiguous()
                    || !t.device().same_device(device)
            })
        {
            candle_core::bail!("incompatible pinned KV image");
        }
        let stream = device.as_cuda_device()?.cuda_stream();
        let ptr = self.host.as_ptr().map_err(cuda_error)?;
        let transfer = Transfer(Some(stream.clone()));
        for (dst, seg) in tensors.iter().zip(&self.segments) {
            dst.inplace_op1(&Upload {
                src: ptr.wrapping_add(seg.offset),
                bytes: seg.bytes,
                dtype: seg.dtype,
                stream: &stream,
            })?;
        }
        transfer.finish()
    }
}

fn overflow() -> candle_core::Error {
    candle_core::Error::Msg("pinned KV image size overflow".into())
}

fn check_bounds<T>(storage_len: usize, layout: &Layout, bytes: usize) -> Result<usize> {
    let width = size_of::<T>();
    let start = layout.start_offset();
    if !bytes.is_multiple_of(width) || start > storage_len || bytes / width > storage_len - start {
        candle_core::bail!("pinned KV transfer exceeds CUDA allocation");
    }
    Ok(start * width)
}

fn download<T: CudaDType>(
    src: &CudaStorage,
    layout: &Layout,
    dst: *mut u8,
    bytes: usize,
    stream: &CudaStream,
) -> Result<()> {
    let slice = src.as_cuda_slice::<T>()?;
    let offset = check_bounds::<T>(slice.len(), layout, bytes)?;
    let (ptr, _access) = slice.device_ptr(stream);
    // The pinned output span is in-bounds and exclusively owned. The access
    // guard records consumption on this stream; Transfer keeps host bytes
    // alive until the stream drains.
    unsafe {
        sys::cuMemcpyDtoHAsync_v2(
            dst.cast::<c_void>(),
            ptr + offset as u64,
            bytes,
            stream.cu_stream(),
        )
    }
    .result()
    .map_err(cuda_error)
}

struct Upload<'a> {
    src: *const u8,
    bytes: usize,
    dtype: DType,
    stream: &'a CudaStream,
}

impl Upload<'_> {
    fn copy<T: CudaDType>(&self, dst: &mut CudaStorage, layout: &Layout) -> Result<()> {
        let slice = dst.as_cuda_slice_mut::<T>()?;
        let offset = check_bounds::<T>(slice.len(), layout, self.bytes)?;
        let (ptr, _access) = slice.device_ptr_mut(self.stream);
        // Candle holds the mutable destination lock, both ranges are checked,
        // and Image::restore synchronizes before the pinned source is released.
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                ptr + offset as u64,
                self.src.cast::<c_void>(),
                self.bytes,
                self.stream.cu_stream(),
            )
        }
        .result()
        .map_err(cuda_error)
    }
}

impl InplaceOp1 for Upload<'_> {
    fn name(&self) -> &'static str {
        "exllama_pinned_kv_restore"
    }
    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout) -> Result<()> {
        candle_core::bail!("pinned KV restore is CUDA-only")
    }
    fn cuda_fwd(&self, dst: &mut CudaStorage, layout: &Layout) -> Result<()> {
        match self.dtype {
            DType::F16 => self.copy::<f16>(dst, layout),
            DType::BF16 => self.copy::<bf16>(dst, layout),
            DType::F32 => self.copy::<f32>(dst, layout),
            DType::U32 => self.copy::<u32>(dst, layout),
            _ => candle_core::bail!("unsupported pinned KV dtype"),
        }
    }
}
