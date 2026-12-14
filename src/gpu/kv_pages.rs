//! CUDA arenas shared by request-local G3b page tables. All accesses use the
//! model device's ordered stream. Attention still receives an FP16 prefix.
use std::sync::Arc;

use candle_core::{DType, Device, Tensor};

use super::kv_cache_quant::{CopyWords, PackedPrefix, PackedRows, Staging};
use super::{CandleExt, GpuWeights, KvCacheMode};
use crate::kv_pages::{PageError, PagePool, PageTable, PAGE_ROWS};

struct Arena {
    pool: PagePool,
    layers: Vec<Layer>,
    width: usize,
    context: usize,
    draft_layers: usize,
    device: Device,
}

enum Layer {
    Fp16(Tensor, Tensor),
    Packed(PackedRows, PackedRows),
}

enum PageImage {
    Fp16(Tensor, Tensor),
    Packed(PackedPrefix, PackedPrefix),
}

/// Snapshot pages in logical order, independent of arena ownership and
/// lossless for packed KV (including the original binary16 scales).
pub(super) struct Snapshot(Vec<Vec<PageImage>>);

pub(super) struct PagedKv {
    arena: Arc<Arena>,
    table: PageTable,
}

impl PagedKv {
    pub(super) fn new(
        w: &GpuWeights,
        mode: KvCacheMode,
        pages: usize,
        draft_layers: usize,
    ) -> Result<Self, String> {
        if !w.device.is_cuda() {
            return Err("paged KV requires a CUDA decoder".into());
        }
        let ctx = w.cfg.context_size;
        if pages < ctx.div_ceil(PAGE_ROWS) {
            return Err("paged KV needs enough pages for one full context".into());
        }
        let pool = PagePool::new(pages).map_err(page_error)?;
        let width = w.cfg.num_key_value_heads * w.cfg.head_dim;
        let capacity = pages * PAGE_ROWS; // checked by PagePool::new
        if capacity
            .checked_mul(width)
            .is_none_or(|n| n > (isize::MAX as usize) / 2)
        {
            return Err("paged KV arena size overflow".into());
        }
        let target_layers = (0..w.cfg.num_layers).filter(|&i| w.is_full(i)).count();
        let mut layers = Vec::new();
        for _ in 0..target_layers + draft_layers {
            let layer = match mode {
                KvCacheMode::Fp16 => {
                    let zeros = || Tensor::zeros((capacity, width), DType::F16, &w.device).ce();
                    Layer::Fp16(zeros()?, zeros()?)
                }
                KvCacheMode::Quantized { k, v } => {
                    let packed = |bits| PackedRows::new(&w.device, capacity, width, bits).ce();
                    Layer::Packed(packed(k)?, packed(v)?)
                }
            };
            layers.push(layer);
        }
        let table = pool.table(ctx).map_err(page_error)?;
        Ok(Self {
            arena: Arc::new(Arena {
                pool,
                layers,
                width,
                context: ctx,
                draft_layers,
                device: w.device.clone(),
            }),
            table,
        })
    }

    pub(super) fn spawn(&self) -> Result<Self, String> {
        Ok(Self {
            arena: Arc::clone(&self.arena),
            table: self
                .arena
                .pool
                .table(self.arena.context)
                .map_err(page_error)?,
        })
    }

    pub(super) fn layer_count(&self) -> usize {
        self.arena.layers.len()
    }
    pub(super) fn draft_layers(&self) -> usize {
        self.arena.draft_layers
    }

    pub(super) fn reserve(&mut self, end: usize) -> Result<(), PageError> {
        self.table.reserve(end)
    }
    pub(super) fn truncate(&mut self, end: usize) {
        self.table.truncate(end);
    }

    pub(super) fn stage_growth_bytes(&self, staging: &Staging, rows: usize) -> u64 {
        staging.growth_bytes_for(self.arena.context, self.arena.width, rows)
    }

    pub(super) fn write(
        &self,
        layer: usize,
        start: usize,
        k: &Tensor,
        v: &Tensor,
    ) -> Result<(), String> {
        let (rows, width) = k.dims2().ce()?;
        if width != self.arena.width || v.dims2().ce()? != (rows, width) {
            return Err("invalid paged KV row shape".into());
        }
        let end = start
            .checked_add(rows)
            .ok_or("paged KV write offset overflow")?;
        let k = k.contiguous().ce()?;
        let v = v.contiguous().ce()?;
        for span in self.table.spans(start..end).map_err(page_error)? {
            let k = k.narrow(0, span.logical - start, span.rows).ce()?;
            let v = v.narrow(0, span.logical - start, span.rows).ce()?;
            match &self.arena.layers[layer] {
                Layer::Fp16(kc, vc) => {
                    copy_rows(kc, span.physical, &k)?;
                    copy_rows(vc, span.physical, &v)?;
                }
                Layer::Packed(kc, vc) => {
                    kc.write(span.physical, &k).ce()?;
                    vc.write(span.physical, &v).ce()?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn stage(
        &self,
        layer: usize,
        len: usize,
        staging: &mut Staging,
    ) -> Result<(Tensor, Tensor), String> {
        let spans = self.table.spans(0..len).map_err(page_error)?;
        let (k, v) = staging
            .buffers(
                &self.arena.device,
                self.arena.context,
                self.arena.width,
                len,
            )
            .ce()?;
        for span in spans {
            match &self.arena.layers[layer] {
                Layer::Fp16(kc, vc) => {
                    copy_rows(
                        k,
                        span.logical,
                        &kc.narrow(0, span.physical, span.rows).ce()?,
                    )?;
                    copy_rows(
                        v,
                        span.logical,
                        &vc.narrow(0, span.physical, span.rows).ce()?,
                    )?;
                }
                Layer::Packed(kc, vc) => {
                    kc.stage(
                        span.physical,
                        span.rows,
                        &k.narrow(0, span.logical, span.rows).ce()?,
                    )
                    .ce()?;
                    vc.stage(
                        span.physical,
                        span.rows,
                        &v.narrow(0, span.logical, span.rows).ce()?,
                    )
                    .ce()?;
                }
            }
        }
        Ok((k.narrow(0, 0, len).ce()?, v.narrow(0, 0, len).ce()?))
    }

    /// Raw KV segments in layer and logical-page order. Physical row
    /// addresses can change between push and restore; the layout cannot.
    pub(super) fn ram_views(&self, len: usize) -> Result<Vec<Tensor>, String> {
        let mut out = Vec::new();
        for layer in &self.arena.layers {
            for span in self.table.spans(0..len).map_err(page_error)? {
                match layer {
                    Layer::Fp16(k, v) => {
                        out.push(k.narrow(0, span.physical, span.rows).ce()?);
                        out.push(v.narrow(0, span.physical, span.rows).ce()?);
                    }
                    Layer::Packed(k, v) => {
                        let (kw, ks) = k.snapshot_views(span.physical, span.rows).ce()?;
                        let (vw, vs) = v.snapshot_views(span.physical, span.rows).ce()?;
                        out.extend([kw, ks, vw, vs]);
                    }
                }
            }
        }
        Ok(out)
    }

    pub(super) fn snapshot(&self, len: usize) -> Result<Snapshot, String> {
        let mut images = Vec::new();
        for layer in &self.arena.layers {
            let mut pages = Vec::new();
            for span in self.table.spans(0..len).map_err(page_error)? {
                pages.push(match layer {
                    Layer::Fp16(k, v) => PageImage::Fp16(
                        k.narrow(0, span.physical, span.rows).ce()?.copy().ce()?,
                        v.narrow(0, span.physical, span.rows).ce()?.copy().ce()?,
                    ),
                    Layer::Packed(k, v) => PageImage::Packed(
                        k.snapshot_at(span.physical, span.rows).ce()?,
                        v.snapshot_at(span.physical, span.rows).ce()?,
                    ),
                });
            }
            images.push(pages);
        }
        Ok(Snapshot(images))
    }

    pub(super) fn restore(&mut self, len: usize, snapshot: &Snapshot) -> Result<(), String> {
        if self.layer_count() != snapshot.0.len()
            || snapshot
                .0
                .iter()
                .any(|p| p.len() != len.div_ceil(PAGE_ROWS))
        {
            return Err("incompatible paged KV snapshot".into());
        }
        self.reserve(len).map_err(page_error)?;
        for (layer, pages) in self.arena.layers.iter().zip(&snapshot.0) {
            for (span, image) in self.table.spans(0..len).map_err(page_error)?.zip(pages) {
                match (layer, image) {
                    (Layer::Fp16(k, v), PageImage::Fp16(kp, vp)) => {
                        if kp.dims2().ce()? != (span.rows, self.arena.width)
                            || vp.shape() != kp.shape()
                        {
                            return Err("incompatible FP16 page snapshot".into());
                        }
                        copy_rows(k, span.physical, kp)?;
                        copy_rows(v, span.physical, vp)?;
                    }
                    (Layer::Packed(k, v), PageImage::Packed(kp, vp)) => {
                        k.restore_at(span.physical, span.rows, kp).ce()?;
                        v.restore_at(span.physical, span.rows, vp).ce()?;
                    }
                    _ => return Err("incompatible paged KV format".into()),
                }
            }
        }
        self.truncate(len);
        Ok(())
    }
}

fn copy_rows(dst: &Tensor, offset: usize, src: &Tensor) -> Result<(), String> {
    dst.narrow(0, offset, src.dim(0).ce()?)
        .ce()?
        .inplace_op2(src, &CopyWords)
        .ce()
}

pub(super) fn page_error(error: PageError) -> String {
    match error {
        PageError::Exhausted { needed, available } => {
            format!("paged KV pool exhausted: need {needed} more pages, {available} free")
        }
        PageError::ContextExceeded => "paged KV reservation exceeds context".into(),
        PageError::InvalidCapacity => "invalid paged KV capacity".into(),
        PageError::UnreservedRows => "unreserved paged KV row span".into(),
    }
}
