//! CUDA row store for G3a's staged attention path.
use candle_core::backend::BackendStorage;
use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::{CpuStorage, CudaStorage, DType, Device, InplaceOp2, Layout, Result, Tensor};
use half::f16;

use crate::kv_cache_quant::Bits;

const GROUP: usize = 32;
const WARPS: u32 = 4;
const PTX: &str = include_str!("../kv_cache_quant.ptx");

/// One K or V component. K and V can have different bit widths. The storage
/// is opaque to Candle: contiguous U32 payload words followed by contiguous
/// FP16 scales (one per group, with optional end padding to a word boundary).
pub(super) struct PackedRows {
    data: Tensor,
    width: usize,
    capacity: usize,
    bits: u32,
    scale_base: usize,
}

impl PackedRows {
    pub(super) fn new(device: &Device, capacity: usize, width: usize, bits: Bits) -> Result<Self> {
        if !device.is_cuda() || capacity == 0 || width == 0 || !width.is_multiple_of(GROUP) {
            candle_core::bail!(
                "packed KV requires nonempty CUDA rows with a width divisible by {GROUP}"
            );
        }
        let bits = u32::from(bits.get());
        let groups_per_row = width / GROUP;
        let groups = capacity.checked_mul(groups_per_row);
        let Some((scale_base, words)) = groups.and_then(|g| {
            let scale_base = g.checked_mul(bits as usize)?;
            Some((scale_base, scale_base.checked_add(g.div_ceil(2))?))
        }) else {
            candle_core::bail!("packed KV allocation size overflow");
        };
        if words > (isize::MAX as usize) / size_of::<u32>() {
            candle_core::bail!("packed KV allocation exceeds addressable size");
        }
        let data = Tensor::zeros(words, DType::U32, device)?;
        Ok(Self {
            data,
            width,
            capacity,
            bits,
            scale_base,
        })
    }

    /// Write a contiguous FP16 `(rows, width)` span at `start`. Logical cache
    /// length is caller-owned (discarding an MTP suffix need not clear bytes).
    pub(super) fn write(&self, start: usize, input: &Tensor) -> Result<()> {
        let rows = input.dim(0)?;
        let op = self.span(start, rows, input, Direction::Write)?;
        self.data.inplace_op2(input, &op)
    }

    /// Decode exactly `rows` cache rows into the start of caller-owned FP16
    /// scratch. Return a view valid until the caller next writes the scratch.
    pub(super) fn stage(&self, start: usize, rows: usize, scratch: &Tensor) -> Result<Tensor> {
        let op = self.span(start, rows, scratch, Direction::Stage)?;
        let dst = scratch.narrow(0, 0, rows)?;
        dst.inplace_op2(&self.data, &op)?;
        Ok(dst)
    }

    pub(super) fn snapshot_views(&self, start: usize, rows: usize) -> Result<(Tensor, Tensor)> {
        if start > self.capacity || rows > self.capacity - start {
            candle_core::bail!("packed KV snapshot exceeds capacity");
        }
        let first = start * (self.width / GROUP);
        if !first.is_multiple_of(2) {
            candle_core::bail!("packed KV snapshot must start on a scale-word boundary");
        }
        let groups = rows * (self.width / GROUP);
        Ok((
            self.data
                .narrow(0, first * self.bits as usize, groups * self.bits as usize)?,
            self.data
                .narrow(0, self.scale_base + first / 2, groups.div_ceil(2))?,
        ))
    }

    pub(super) fn snapshot(&self, rows: usize) -> Result<PackedPrefix> {
        self.snapshot_at(0, rows)
    }

    pub(super) fn snapshot_at(&self, start: usize, rows: usize) -> Result<PackedPrefix> {
        let (words, scales) = self.snapshot_views(start, rows)?;
        Ok(PackedPrefix {
            bits: self.bits,
            width: self.width,
            words: words.copy()?,
            scales: scales.copy()?,
        })
    }

    pub(super) fn restore(&self, rows: usize, prefix: &PackedPrefix) -> Result<()> {
        self.restore_at(0, rows, prefix)
    }

    pub(super) fn restore_at(
        &self,
        start: usize,
        rows: usize,
        prefix: &PackedPrefix,
    ) -> Result<()> {
        let (words, scales) = self.snapshot_views(start, rows)?;
        if prefix.bits != self.bits
            || prefix.width != self.width
            || prefix.words.shape() != words.shape()
            || prefix.scales.shape() != scales.shape()
            || !self.data.device().same_device(prefix.words.device())
        {
            candle_core::bail!("incompatible packed KV snapshot");
        }
        if rows != 0 {
            words.inplace_op2(&prefix.words, &CopyWords)?;
            scales.inplace_op2(&prefix.scales, &CopyWords)?;
        }
        // If there are an odd number of groups, the final scale word can
        // contain one unused half. Attention never reads past the position,
        // and the next append overwrites that half before exposing the row.
        Ok(())
    }

    fn span(&self, start: usize, rows: usize, f16: &Tensor, direction: Direction) -> Result<Span> {
        let (f16_rows, width) = f16.dims2()?;
        if !self.data.device().same_device(f16.device())
            || f16.dtype() != DType::F16
            || !f16.is_contiguous()
            || width != self.width
            || rows > f16_rows
            || rows == 0
            || start > self.capacity
            || rows > self.capacity - start
        {
            candle_core::bail!("invalid packed KV row span");
        }
        // Bounded by the checked allocation, and by the CUDA launch ABI.
        let groups_per_row = self.width / GROUP;
        let groups = u32::try_from(rows * groups_per_row)
            .map_err(|_| candle_core::Error::Msg("packed KV launch span is too large".into()))?;
        Ok(Span {
            direction,
            bits: self.bits,
            scale_base: self.scale_base as u64,
            g0: (start * groups_per_row) as u64,
            groups,
        })
    }
}

/// One reusable pair per runner, shared by every full-attention layer.
#[derive(Default)]
pub(super) struct Staging(Option<(Tensor, Tensor)>);

impl Staging {
    fn growth_rows(&self, capacity: usize, rows: usize) -> Option<usize> {
        self.0
            .as_ref()
            .is_none_or(|(buf, _)| buf.dims()[0] < rows)
            .then(|| rows.next_power_of_two().min(capacity))
    }

    /// Charge the full replacement pair; its predecessor may not be returned
    /// to the driver in time to satisfy this allocation.
    pub(super) fn growth_bytes(&self, cache: &PackedRows, rows: usize) -> u64 {
        self.growth_bytes_for(cache.capacity, cache.width, rows)
    }

    pub(super) fn growth_bytes_for(&self, capacity: usize, width: usize, rows: usize) -> u64 {
        self.growth_rows(capacity, rows).map_or(0, |capacity| {
            (capacity as u64)
                .saturating_mul(width as u64)
                .saturating_mul(4)
        })
    }

    pub(super) fn stage(
        &mut self,
        k: &PackedRows,
        v: &PackedRows,
        rows: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (kc, vc) = self.buffers(k.data.device(), k.capacity, k.width, rows)?;
        Ok((k.stage(0, rows, kc)?, v.stage(0, rows, vc)?))
    }

    pub(super) fn buffers(
        &mut self,
        device: &Device,
        capacity: usize,
        width: usize,
        rows: usize,
    ) -> Result<&(Tensor, Tensor)> {
        if let Some(capacity) = self.growth_rows(capacity, rows) {
            let zeros = || Tensor::zeros((capacity, width), DType::F16, device);
            // Old scratch is not part of any cache snapshot. Release it
            // before growing rather than allocating two pairs at once.
            self.0 = None;
            self.0 = Some((zeros()?, zeros()?));
        }
        Ok(self.0.as_ref().unwrap())
    }
}

pub(super) struct PackedPrefix {
    bits: u32,
    width: usize,
    words: Tensor,
    scales: Tensor,
}

pub(super) struct CopyWords;

impl InplaceOp2 for CopyWords {
    fn name(&self) -> &'static str {
        "kv_quant_copy_words"
    }

    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<()> {
        candle_core::bail!("packed KV storage is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        dst: &mut CudaStorage,
        dl: &Layout,
        src: &CudaStorage,
        sl: &Layout,
    ) -> Result<()> {
        src.copy_strided_src(dst, dl.start_offset(), sl)
    }
}

#[derive(Clone, Copy)]
enum Direction {
    Write,
    Stage,
}

struct Span {
    direction: Direction,
    bits: u32,
    scale_base: u64,
    g0: u64,
    groups: u32,
}

impl InplaceOp2 for Span {
    fn name(&self) -> &'static str {
        match self.direction {
            Direction::Write => "kv_quant_write",
            Direction::Stage => "kv_quant_stage",
        }
    }

    fn cpu_fwd(&self, _: &mut CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<()> {
        candle_core::bail!("packed KV storage is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        dst: &mut CudaStorage,
        dst_layout: &Layout,
        src: &CudaStorage,
        src_layout: &Layout,
    ) -> Result<()> {
        let name = self.name();
        let dev = dst.device.clone();
        let func = dev.get_or_load_custom_func(name, name, PTX)?;
        let mut args = func.builder();
        let f16_offset = match self.direction {
            Direction::Write => src_layout.start_offset(),
            Direction::Stage => dst_layout.start_offset(),
        } as u64;
        match self.direction {
            Direction::Write => args
                .arg(dst.as_cuda_slice_mut::<u32>()?)
                .arg(src.as_cuda_slice::<f16>()?),
            Direction::Stage => args
                .arg(src.as_cuda_slice::<u32>()?)
                .arg(dst.as_cuda_slice_mut::<f16>()?),
        };
        args.arg(&self.scale_base)
            .arg(&self.g0)
            .arg(&f16_offset)
            .arg(&self.groups)
            .arg(&self.bits);
        // Span validation bounds both views on the same CUDA device. Each
        // warp writes a distinct group, and Candle locks both allocations
        // with mutable destination access for this launch.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (self.groups.div_ceil(WARPS), 1, 1),
                block_dim: (WARPS * GROUP as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(|e| candle_core::Error::Cuda(Box::new(e)))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache_quant::reference::fixture;

    #[test]
    fn cuda_quantized_kv_matches_codec_and_preserves_surrounding_rows() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (input, cases) = fixture();
        let mut values = vec![f16::ZERO; GROUP * 6];
        values[GROUP..2 * GROUP].copy_from_slice(&input.map(f16::from_bits));
        values[5 * GROUP..6 * GROUP].copy_from_slice(&input.map(f16::from_bits));
        let source = Tensor::from_vec(values, (6, GROUP), &device)?;
        for (bits, expected_scale, expected_words, expected_output) in cases {
            let store = PackedRows::new(&device, 7, GROUP, bits)?;
            // Five groups so both launches cross a block boundary. The first
            // and last written groups contain data, with zeros between them.
            store.write(1, &source.narrow(0, 1, 5)?)?;
            let raw = store.data.to_vec1::<u32>()?;
            let width = usize::from(bits.get());
            assert_eq!(raw[width..2 * width], expected_words);
            assert_eq!(raw[store.scale_base] >> 16, u32::from(expected_scale));
            assert!(raw[..width].iter().all(|&x| x == 0));
            assert_eq!(raw[5 * width..6 * width], expected_words);
            assert!(raw[6 * width..store.scale_base].iter().all(|&x| x == 0));
            assert_eq!(raw[store.scale_base + 1], 0);
            assert_eq!(raw[store.scale_base + 2] >> 16, u32::from(expected_scale));
            assert_eq!(raw[store.scale_base + 3], 0);
            let backing = Tensor::full(f16::ONE, (8, GROUP), &device)?;
            let scratch = backing.narrow(0, 1, 6)?;
            let staged = store.stage(1, 5, &scratch)?.to_vec2::<f16>()?;
            for i in [0, 4] {
                assert_eq!(
                    staged[i].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected_output
                );
            }
            assert!(staged[1..4].iter().flatten().all(|&x| x == f16::ZERO));
            assert_eq!(
                backing.narrow(0, 0, 1)?.to_vec2::<f16>()?[0],
                [f16::ONE; GROUP]
            );
            assert_eq!(
                backing.narrow(0, 6, 2)?.to_vec2::<f16>()?,
                vec![vec![f16::ONE; GROUP]; 2]
            );
            assert!(store.write(4, &source).is_err());
            assert!(store.stage(6, 2, &scratch).is_err());
        }
        Ok(())
    }
}
