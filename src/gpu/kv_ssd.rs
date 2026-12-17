//! Portable SSD tensor adapter. Unlike the faster RAM tier, this path
//! uses pageable host buffers and does not increase the pinned RAM budget.
use candle_core::{DType, Device, Tensor};
use half::{bf16, f16};

use super::kv_cache_quant::CopyWords;
use super::CandleExt;
use crate::kv_disk::{DType as DiskType, Role, TensorRecord};

fn disk_type(dtype: DType) -> Option<DiskType> {
    match dtype {
        DType::F16 => Some(DiskType::F16),
        DType::BF16 => Some(DiskType::Bf16),
        DType::F32 => Some(DiskType::F32),
        DType::U32 => Some(DiskType::U32),
        _ => None,
    }
}

pub(super) fn export((role, t): (Role, Tensor)) -> Result<TensorRecord, String> {
    let dtype = disk_type(t.dtype()).ok_or("unsupported KV SSD dtype")?;
    let shape = t
        .dims()
        .iter()
        .map(|&n| u32::try_from(n).map_err(|_| "KV SSD dimension overflow".to_string()))
        .collect::<Result<_, _>>()?;
    let flat = t.flatten_all().ce()?.to_device(&Device::Cpu).ce()?;
    let bytes = match dtype {
        DiskType::F16 => flat
            .to_vec1::<f16>()
            .ce()?
            .into_iter()
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect(),
        DiskType::Bf16 => flat
            .to_vec1::<bf16>()
            .ce()?
            .into_iter()
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect(),
        DiskType::F32 => flat
            .to_vec1::<f32>()
            .ce()?
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        DiskType::U32 => flat
            .to_vec1::<u32>()
            .ce()?
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
    };
    Ok(TensorRecord {
        role,
        dtype,
        shape,
        bytes,
    })
}

pub(super) fn validate((role, dst): &(Role, Tensor), src: &TensorRecord) -> Result<(), String> {
    if *role != src.role
        || disk_type(dst.dtype()) != Some(src.dtype)
        || !dst
            .dims()
            .iter()
            .copied()
            .eq(src.shape.iter().map(|&dim| dim as usize))
        || dst.elem_count().checked_mul(dst.dtype().size_in_bytes()) != Some(src.bytes.len())
    {
        return Err("incompatible KV SSD tensor layout".into());
    }
    Ok(())
}

/// The validated byte image is transferred one segment at a time; don't
/// allocate a second complete device copy of the sequence.
pub(super) fn upload(dst: &Tensor, src: &TensorRecord) -> Result<(), String> {
    let device = dst.device();
    let data = &src.bytes;
    let buffer = match src.dtype {
        DiskType::F16 => Tensor::from_vec(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|&x| f16::from_bits(u16::from_le_bytes(x)))
                .collect::<Vec<_>>(),
            dst.shape(),
            device,
        ),
        DiskType::Bf16 => Tensor::from_vec(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|&x| bf16::from_bits(u16::from_le_bytes(x)))
                .collect::<Vec<_>>(),
            dst.shape(),
            device,
        ),
        DiskType::F32 => Tensor::from_vec(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|&x| f32::from_le_bytes(x))
                .collect::<Vec<_>>(),
            dst.shape(),
            device,
        ),
        DiskType::U32 => Tensor::from_vec(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|&x| u32::from_le_bytes(x))
                .collect::<Vec<_>>(),
            dst.shape(),
            device,
        ),
    }
    .ce()?;
    dst.inplace_op2(&buffer, &CopyWords).ce()
}

pub(super) fn activation(
    record: &TensorRecord,
    role: Role,
    width: usize,
    device: &Device,
) -> Result<Tensor, String> {
    let dtype = match record.dtype {
        DiskType::F16 => DType::F16,
        DiskType::F32 => DType::F32,
        _ => return Err("invalid KV SSD activation dtype".into()),
    };
    if record.role != role || record.shape.as_slice() != [width as u32] {
        return Err("invalid KV SSD activation shape".into());
    }
    Tensor::zeros(width, dtype, device).ce()
}
