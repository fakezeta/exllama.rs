//! Scaled dot-product attention for contiguous token-major Q/K/V tensors.
use super::{matmul_c, softmax_last_dim, CandleExt};
use candle_core::{DType, Device, Tensor};

pub(super) enum Mask<'a> {
    /// Queries correspond to the final Q rows of the supplied KV prefix.
    CausalSuffix,
    /// Explicit additive mask, broadcastable to (Q, query_heads_per_kv_head, KV).
    Additive(&'a Tensor),
}

pub(super) fn flash_prefill_enabled(device: &Device) -> bool {
    #[cfg(feature = "gpu-cuda")]
    if let Device::Cuda(dev) = device {
        return std::env::var_os("EXLLAMA_FLASH_ATTN").is_none_or(|v| v != "0")
            && dev
                .cuda_stream()
                .context()
                .compute_capability()
                .is_ok_and(|(major, _)| major >= 8);
    }
    let _ = device;
    false
}

/// Inputs are (tokens, heads, head_dim); output is F32 in query layout.
/// The backend preference never overrides the mask semantics.
pub(super) fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Mask<'_>,
    scale: f64,
    prefer_flash: bool,
) -> Result<Tensor, String> {
    let (rows, nh, hd) = q.dims3().ce()?;
    let (len, nkv, kd) = k.dims3().ce()?;
    if rows == 0
        || len == 0
        || nh == 0
        || nkv == 0
        || !nh.is_multiple_of(nkv)
        || hd == 0
        || hd != kd
        || v.dims3().ce()? != (len, nkv, hd)
        || (matches!(mask, Mask::CausalSuffix) && rows > len)
    {
        return Err("invalid scaled dot-product attention shape".into());
    }
    #[cfg(feature = "gpu-cuda")]
    if prefer_flash
        && q.device().is_cuda()
        && matches!(mask, Mask::CausalSuffix)
        && rows >= 2
        && (8..=256).contains(&hd)
        && hd.is_multiple_of(8)
        && k.dtype() == DType::F16
        && v.dtype() == DType::F16
        && k.is_contiguous()
        && v.is_contiguous()
    {
        // FP16 KV already has the desired layout. FA2 aligns the causal mask
        // to the bottom right, so row i sees keys through len - rows + i.
        let q = q
            .to_dtype(DType::F16)
            .ce()?
            .contiguous()
            .ce()?
            .unsqueeze(0)
            .ce()?;
        let k = k.unsqueeze(0).ce()?;
        let v = v.unsqueeze(0).ce()?;
        let out = candle_flash_attn::flash_attn(&q, &k, &v, scale as f32, true).ce()?;
        static FIRST_FLASH_PREFILL: std::sync::Once = std::sync::Once::new();
        FIRST_FLASH_PREFILL.call_once(|| eprintln!("[gpu] FlashAttention 2 prefill active"));
        return out.squeeze(0).ce()?.to_dtype(DType::F32).ce();
    }
    let _ = prefer_flash;

    let q = q.to_dtype(DType::F32).ce()?;
    let k = k.to_dtype(DType::F32).ce()?;
    let v = v.to_dtype(DType::F32).ce()?;
    let mask = match mask {
        Mask::CausalSuffix => {
            let mut values = vec![f32::NEG_INFINITY; rows * len];
            for i in 0..rows {
                values[i * len..i * len + (len - rows + i + 1)].fill(0.0);
            }
            Tensor::from_vec(values, (rows, 1, len), q.device()).ce()?
        }
        Mask::Additive(mask) => mask.clone(),
    };
    let groups = nh / nkv;
    let mut out = Vec::with_capacity(nkv);
    for kh in 0..nkv {
        let q = q
            .narrow(1, kh * groups, groups)
            .ce()?
            .reshape((rows * groups, hd))
            .ce()?;
        let k = k.narrow(1, kh, 1).ce()?.squeeze(1).ce()?;
        let v = v.narrow(1, kh, 1).ce()?.squeeze(1).ce()?;
        let scores = matmul_c(&q, &k.t().ce()?)?.affine(scale, 0.0).ce()?;
        let scores = scores
            .reshape((rows, groups, len))
            .ce()?
            .broadcast_add(&mask)
            .ce()?;
        let probs = softmax_last_dim(&scores, 2)?;
        out.push(
            matmul_c(&probs.reshape((rows * groups, len)).ce()?, &v)?
                .reshape((rows, groups, hd))
                .ce()?,
        );
    }
    Tensor::cat(&out, 1).ce()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offset_gqa(device: &Device, hd: usize, prefer_flash: bool) {
        let q = Tensor::zeros((2, 4, hd), DType::F32, device).unwrap();
        let k = Tensor::zeros((4, 2, hd), DType::F16, device).unwrap();
        let v = Tensor::from_vec(
            [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 18.0, 180.0]
                .into_iter()
                .flat_map(|x| std::iter::repeat_n(x, hd))
                .collect::<Vec<f32>>(),
            (4, 2, hd),
            device,
        )
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
        let scale = 1.0 / (hd as f64).sqrt();
        let out = sdpa(&q, &k, &v, Mask::CausalSuffix, scale, prefer_flash).unwrap();
        let out = out.to_vec3::<f32>().unwrap();
        for (row, expected) in out.iter().zip([[2., 2., 20., 20.], [6., 6., 60., 60.]]) {
            for (head, expected) in row.iter().zip(expected) {
                assert!(
                    head.iter().all(|x| (*x - expected).abs() < 0.02),
                    "{head:?}"
                );
            }
        }
        // Request an explicit mask unlike a normal causal suffix. FA2 must
        // not run even when preferred; only key 0 should be visible.
        let mask = Tensor::from_vec(
            [0., f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY].repeat(2),
            (2, 1, 4),
            device,
        )
        .unwrap();
        let out = sdpa(&q, &k, &v, Mask::Additive(&mask), scale, prefer_flash).unwrap();
        for row in out.to_vec3::<f32>().unwrap() {
            for (head, expected) in row.iter().zip([1., 1., 10., 10.]) {
                assert!(head.iter().all(|x| *x == expected));
            }
        }
    }

    #[test]
    fn attention_respects_suffix_and_additive_masks() {
        offset_gqa(&Device::Cpu, 8, true);
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_flash_prefill_respects_suffix_and_additive_masks() {
        if candle_core::utils::cuda_is_available() {
            let device = Device::new_cuda(0).unwrap();
            let (major, _) = device
                .as_cuda_device()
                .unwrap()
                .cuda_stream()
                .context()
                .compute_capability()
                .unwrap();
            if major >= 8 {
                offset_gqa(&device, 256, true);
                let activations = |shape: (usize, usize, usize), phase: f32, dtype| {
                    let values = (0..shape.0 * shape.1 * shape.2)
                        .map(|i| (i as f32 * phase).sin())
                        .collect::<Vec<_>>();
                    Tensor::from_vec(values, shape, &device)
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap()
                };
                let q = activations((32, 8, 256), 0.121, DType::F32);
                let k = activations((197, 2, 256), 0.079, DType::F16);
                let v = activations((197, 2, 256), 0.318, DType::F16);
                let run = |flash| {
                    sdpa(&q, &k, &v, Mask::CausalSuffix, 1.0 / 16.0, flash)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                };
                for (got, expected) in run(true).into_iter().zip(run(false)) {
                    assert!((got - expected).abs() <= 0.002, "FA2={got}, F32={expected}");
                }
            }
        }
    }
}
