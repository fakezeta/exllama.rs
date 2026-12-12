//! Device radix-select for the filtered stochastic-sampling path (G1.3a).
//!
//! The device sampler shares the host selection core (`engine::sample_adjusted`)
//! for filtered profiles, but paid a vocab-sized D2H copy per token plus an
//! O(n) host partition. These kernels do the exact selection on device: an
//! MSD radix select of the k-th largest score over monotone f32->u32 keys
//! (12/10/10-bit histogram passes, all chained on one stream with no host
//! syncs), then a compaction kernel writing (index, score) pairs for every
//! score >= the threshold into a capacity-guarded buffer. The host
//! finalizes deterministically (`engine::sample_candidates`: score-desc,
//! index-asc sort, truncate to k, nucleus, CDF).
//!
//! `radix_select_ref` below mirrors the kernels exactly in pure Rust and
//! carries the CI tests. Kernel unavailability or a tie-overflow falls back
//! to the full-copy path — correctness never depends on the kernels
//! (fused.rs pattern).

// Targeted interim allow: the radix reference functions stay the CI oracle
// for the PTX kernels below (the device path itself is PTX; production
// callers of the reference are the tests and the parity checks). Remove the
// items from this allow as wiring makes them reachable in non-test builds.
#![allow(dead_code)]

use candle_core::Tensor;

#[cfg(feature = "gpu-cuda")]
mod device_impl {
    use candle_core::cuda_backend::cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::CudaStorageSlice;
    use candle_core::{DType, Storage, Tensor};

    use super::RADIX_PASSES;
    use crate::fused::FusedOp;

    const HISTOGRAM_PTX: &str = include_str!("../topk_histogram.ptx");
    const SCAN_PTX: &str = include_str!("../topk_scan.ptx");
    const COMPACT_PTX: &str = include_str!("../topk_compact.ptx");

    pub(super) static TOPK_OP: FusedOp = FusedOp::new("topk_radix");
    pub(super) static CDF_OP: FusedOp = FusedOp::new("sample_cdf");

    pub(super) fn inverse_cdf(weights: &Tensor, u: f32) -> Result<Option<u32>, String> {
        let n = weights.elem_count();
        if !CDF_OP.ready() || !(1..=16_777_216).contains(&n) || !(0.0..1.0).contains(&u) {
            return Ok(None);
        }
        check_linear(weights)?;
        let dev = weights.device();
        let cuda = dev.as_cuda_device().map_err(|e| e.to_string())?;
        let out = Tensor::zeros((1,), DType::U32, dev).map_err(|e| e.to_string())?;
        let (g_weights, _) = weights.storage_and_layout();
        let (g_out, _) = out.storage_and_layout();
        let func = cuda
            .get_or_load_custom_func(
                "sample_cdf",
                "sample_cdf",
                include_str!("../sample_cdf.ptx"),
            )
            .map_err(|e| e.to_string())?;
        let n = n as u32;
        let mut args = func.builder();
        args.arg(as_f32_slice(&g_weights)?)
            .arg(as_u32_slice(&g_out)?)
            .arg(&n)
            .arg(&u);
        // The linear f32 input and one-element u32 output stay live through readback.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(|e| e.to_string())?;
        }
        let id = out.to_vec1::<u32>().map_err(|e| e.to_string())?[0];
        Ok((id < n).then_some(id))
    }

    fn as_f32_slice<'g>(g: &'g candle_core::StorageRef<'_>) -> Result<&'g CudaSlice<f32>, String> {
        match &**g {
            Storage::Cuda(cs) => match &cs.slice {
                CudaStorageSlice::F32(s) => Ok(s),
                _ => Err("topk radix: expected an F32 CUDA tensor".into()),
            },
            _ => Err("topk radix: expected a CUDA tensor".into()),
        }
    }

    fn as_u32_slice<'g>(g: &'g candle_core::StorageRef<'_>) -> Result<&'g CudaSlice<u32>, String> {
        match &**g {
            Storage::Cuda(cs) => match &cs.slice {
                CudaStorageSlice::U32(s) => Ok(s),
                _ => Err("topk radix: expected a U32 CUDA tensor".into()),
            },
            _ => Err("topk radix: expected a CUDA tensor".into()),
        }
    }

    /// The kernels index the scores linearly; anything else falls back.
    fn check_linear(t: &Tensor) -> Result<(), String> {
        let (_, layout) = t.storage_and_layout();
        let n = t.elem_count();
        if layout.start_offset() != 0
            || layout.dims().len() != 1
            || layout.dims()[0] != n
            || layout.stride().len() != 1
            || layout.stride()[0] != 1
        {
            return Err("topk radix requires a contiguous 1-D tensor".into());
        }
        Ok(())
    }

    pub(super) fn radix_select_device_inner(
        scores: &Tensor,
        k: usize,
    ) -> Result<Option<Vec<(u32, f32)>>, String> {
        if !TOPK_OP.ready() {
            return Ok(None);
        }
        let n = scores.elem_count();
        if k == 0 || k >= n {
            // Not a radix rank; the sampler gates these away anyway.
            return Ok(None);
        }
        check_linear(scores)?;
        let dev = scores.device();
        let cuda = dev.as_cuda_device().map_err(|e| e.to_string())?;
        let cap = 2 * k + 64;
        let grid = (((n + 1023) / 1024) as u32).min(256);

        // Histograms and counter start at zero for atomic adds. The scan
        // accumulates its prefix into the zero-initialized params buffer.
        let mut histograms = Vec::with_capacity(RADIX_PASSES.len());
        for (shift, bits) in RADIX_PASSES {
            let bins = 1u32 << bits;
            let width = u32::BITS - shift - bits;
            let hist =
                Tensor::zeros((bins as usize,), DType::U32, dev).map_err(|e| e.to_string())?;
            histograms.push((hist, shift, bins, width));
        }
        let params = Tensor::zeros((2,), DType::U32, dev).map_err(|e| e.to_string())?;
        let counter = Tensor::zeros((2,), DType::U32, dev).map_err(|e| e.to_string())?;
        let pairs = Tensor::zeros((2 * cap,), DType::F32, dev).map_err(|e| e.to_string())?;

        // Keep every storage guard alive across the launches; the tensors
        // own the memory, the guards only borrow the storage.
        let (g_scores, _) = scores.storage_and_layout();
        let scores_slice = as_f32_slice(&g_scores)?;
        let (g_params, _) = params.storage_and_layout();
        let params_slice = as_u32_slice(&g_params)?;
        let (g_counter, _) = counter.storage_and_layout();
        let counter_slice = as_u32_slice(&g_counter)?;
        let (g_pairs, _) = pairs.storage_and_layout();
        let pairs_slice = as_f32_slice(&g_pairs)?;
        let (n32, k32) = (n as u32, k as u32);
        for (pass, (hist, shift, bins, width)) in histograms.iter().enumerate() {
            let (g_hist, _) = hist.storage_and_layout();
            let hist_slice = as_u32_slice(&g_hist)?;
            let hfunc = cuda
                .get_or_load_custom_func("topk_histogram", "topk_histogram", HISTOGRAM_PTX)
                .map_err(|e| e.to_string())?;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let bmask = bins - 1;
            let mut args = hfunc.builder();
            args.arg(scores_slice)
                .arg(hist_slice)
                .arg(&n32)
                .arg(shift)
                .arg(width)
                .arg(&bmask)
                .arg(params_slice);
            unsafe {
                args.launch(cfg).map_err(|e| e.to_string())?;
            }

            let sfunc = cuda
                .get_or_load_custom_func("topk_scan", "topk_scan", SCAN_PTX)
                .map_err(|e| e.to_string())?;
            let scfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            };
            let pass32 = pass as u32;
            let mut args = sfunc.builder();
            args.arg(hist_slice)
                .arg(bins)
                .arg(shift)
                .arg(&pass32)
                .arg(&k32)
                .arg(params_slice);
            unsafe {
                args.launch(scfg).map_err(|e| e.to_string())?;
            }
        }

        let cfunc = cuda
            .get_or_load_custom_func("topk_compact", "topk_compact", COMPACT_PTX)
            .map_err(|e| e.to_string())?;
        let cap32 = cap as u32;
        let mut args = cfunc.builder();
        args.arg(scores_slice)
            .arg(&n32)
            .arg(params_slice)
            .arg(counter_slice)
            .arg(pairs_slice)
            .arg(&cap32);
        let ccfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            args.launch(ccfg).map_err(|e| e.to_string())?;
        }

        // Two small D2H reads; the pairs read also synchronizes the stream.
        let counter_v = counter.to_vec1::<u32>().map_err(|e| e.to_string())?;
        let count = counter_v[0] as usize;
        if counter_v[1] != 0 || count > cap {
            // Tie overflow (pathological): fall back to the full-copy path.
            return Ok(None);
        }
        let pairs_v = pairs.to_vec1::<f32>().map_err(|e| e.to_string())?;
        let mut cands = Vec::with_capacity(count);
        for i in 0..count {
            cands.push((pairs_v[2 * i] as u32, pairs_v[2 * i + 1]));
        }
        Ok(Some(cands))
    }
}

/// G1.3a: device radix-select entry point for the sampler. Returns the
/// compacted candidate set (tie-superset, atomic order — the host
/// finalizer sorts deterministically) or `None` when the radix path is
/// unavailable, the rank is invalid, or a tie overflow forces the full-copy
/// fallback. Kernel errors disable the op process-wide and report once
/// (fused.rs pattern).
pub(crate) fn radix_select_device(scores: &Tensor, k: usize) -> Option<Vec<(u32, f32)>> {
    #[cfg(feature = "gpu-cuda")]
    {
        match device_impl::radix_select_device_inner(scores, k) {
            Ok(v) => v,
            Err(e) => device_impl::TOPK_OP.fallback(&e, || None),
        }
    }
    #[cfg(not(feature = "gpu-cuda"))]
    {
        let _ = (scores, k);
        None
    }
}

/// Select from finite, nonnegative softmax weights. Ambiguous boundaries and
/// unavailable kernels leave the choice to the sequential host walk.
pub(super) fn unfiltered_cdf(weights: &Tensor, u: f32) -> Option<u32> {
    #[cfg(feature = "gpu-cuda")]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if weights.device().is_cuda()
            && *ENABLED
                .get_or_init(|| std::env::var("EXLLAMA_CUDA_SAMPLE_CDF").as_deref() != Ok("0"))
        {
            return match device_impl::inverse_cdf(weights, u) {
                Ok(v) => v,
                Err(e) => device_impl::CDF_OP.fallback(&e, || None),
            };
        }
    }
    let _ = (weights, u);
    None
}

/// Monotone order-preserving f32 -> u32 key map: larger float, larger key.
/// -0.0 normalizes onto +0.0 so radix ties match f32 equality. NaN maps
/// above +inf; the sampling path assumes finite scores (documented with the
/// tie/order divergences in IMPROVEMENT_PLAN.md).
pub(crate) fn mono_key(x: f32) -> u32 {
    let b = x.to_bits();
    if b & 0x8000_0000 != 0 {
        if b == 0x8000_0000 {
            0x8000_0000
        } else {
            !b
        }
    } else {
        b | 0x8000_0000
    }
}

/// Radix pass geometry: 12/10/10 bits, most significant first. The device
/// kernels use the same shifts and bin counts.
const RADIX_PASSES: [(u32, u32); 3] = [(20, 12), (10, 10), (0, 10)];

/// Pure-Rust mirror of the device radix-select kernels: exact MSD selection
/// of the k-th largest score via monotone keys and 12/10/10-bit histogram
/// passes. Returns (index, score) pairs for every score >= the k-th largest
/// value — ties at the boundary are all kept; the caller truncates
/// deterministically (`engine::sample_candidates`). `None` when k is not a
/// valid rank (0 or > len, or empty input).
pub(crate) fn radix_select_ref(scores: &[f32], k: usize) -> Option<Vec<(usize, f32)>> {
    let n = scores.len();
    if k == 0 || k > n || n == 0 {
        return None;
    }
    let keys: Vec<u32> = scores.iter().map(|&x| mono_key(x)).collect();
    let mut prefix: u32 = 0;
    let mut width: u32 = 0;
    let mut k_rem: u64 = k as u64;
    for &(shift, bits) in &RADIX_PASSES {
        let bins = 1usize << bits;
        let mut hist = vec![0u32; bins];
        if width == 0 {
            for &key in &keys {
                hist[(key >> shift) as usize] += 1;
            }
        } else {
            let keep_shift = 32 - width;
            let want = prefix >> keep_shift;
            for &key in &keys {
                if (key >> keep_shift) == want {
                    hist[((key >> shift) & (bins as u32 - 1)) as usize] += 1;
                }
            }
        }
        // Scan from the top bin: the first bin whose cumulative count reaches
        // k_rem holds the k_rem-th largest within this pass.
        let mut cum: u64 = 0;
        let mut chosen = bins;
        for b in (0..bins).rev() {
            cum += hist[b] as u64;
            if cum >= k_rem {
                k_rem -= cum - hist[b] as u64;
                chosen = b;
                break;
            }
        }
        debug_assert!(
            chosen < bins,
            "histogram total ({n}) must reach k ({k}) in every pass"
        );
        prefix |= (chosen as u32) << shift;
        width += bits;
    }
    let vk = prefix;
    Some(
        keys.iter()
            .enumerate()
            .filter(|&(_, &key)| key >= vk)
            .map(|(i, _)| (i, scores[i]))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn distinct(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as u64 * 2654435761) % 1000003) as f32 / 1e6)
            .collect()
    }

    fn sorted_reference_ids(scores: &[f32], k: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..scores.len()).collect();
        idx.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        idx.truncate(k);
        idx
    }

    fn same_set(mut a: Vec<usize>, mut b: Vec<usize>) -> bool {
        a.sort();
        b.sort();
        a == b
    }

    #[test]
    fn mono_key_orders_values() {
        let xs: Vec<f32> = vec![
            -1e30, -2.0, -1.0, -0.5, -1e-30, 0.0, 1e-30, 0.5, 1.0, 2.0, 1e30,
        ];
        for w in xs.windows(2) {
            assert!(mono_key(w[0]) < mono_key(w[1]), "{} !< {}", w[0], w[1]);
        }
        assert_eq!(mono_key(-0.0), mono_key(0.0), "-0.0 must tie +0.0");
        assert!(mono_key(-1e-30) < mono_key(-0.0));
        assert!(mono_key(0.0) < mono_key(1e-30));
        assert!(mono_key(f32::NEG_INFINITY) < mono_key(-1e30));
        assert!(mono_key(1e30) < mono_key(f32::INFINITY));
    }

    #[test]
    fn radix_ref_matches_sorted_reference_on_distinct_values() {
        let scores = distinct(8192);
        for &k in &[1usize, 2, 100, 1024, 4096, 8191, 8192] {
            let got = radix_select_ref(&scores, k).unwrap();
            // Distinct values: the tie-superset is exactly the top-k set.
            assert_eq!(got.len(), k, "k={k}");
            let ids: Vec<usize> = got.iter().map(|&(i, _)| i).collect();
            assert!(same_set(ids, sorted_reference_ids(&scores, k)), "k={k}");
        }
    }

    #[test]
    fn radix_ref_internal_duplicates_not_at_boundary() {
        // The 5/5 duplicate sits strictly inside the top-4; the boundary
        // value (4.0) is unique, so the set is exact.
        let scores = vec![9.0f32, 5.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0];
        let got = radix_select_ref(&scores, 4).unwrap();
        assert_eq!(got.len(), 4);
        let mut ids: Vec<usize> = got.iter().map(|&(i, _)| i).collect();
        ids.sort();
        assert_eq!(ids, vec![0, 1, 2, 3]);
    }

    #[test]
    fn radix_ref_keeps_all_boundary_ties() {
        // The k=2 boundary sits inside a four-way tie at 3.0: every tied
        // score is kept; the caller truncates deterministically.
        let scores = vec![5.0f32, 3.0, 3.0, 3.0, 3.0, -1.0, -2.0];
        let got = radix_select_ref(&scores, 2).unwrap();
        assert_eq!(got.len(), 5);
        let ids: Vec<usize> = got.iter().map(|&(i, _)| i).collect();
        for &i in &[0, 1, 2, 3, 4] {
            assert!(ids.contains(&i), "missing {i}");
        }
    }

    #[test]
    fn radix_ref_invalid_k() {
        let scores = distinct(16);
        assert!(radix_select_ref(&scores, 0).is_none());
        assert!(radix_select_ref(&scores, 17).is_none());
        assert!(radix_select_ref(&[], 1).is_none());
    }

    #[test]
    fn radix_ref_extreme_values() {
        let scores = vec![f32::NEG_INFINITY, -0.0, 0.0, f32::INFINITY, 1.0, -1.0];
        let got = radix_select_ref(&scores, 1).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, f32::INFINITY);
        // k=4: the boundary ties -0.0/+0.0, so all four are kept.
        let got = radix_select_ref(&scores, 4).unwrap();
        assert_eq!(got.len(), 4);
        let mut ids: Vec<usize> = got.iter().map(|&(i, _)| i).collect();
        ids.sort();
        assert_eq!(ids, vec![1, 2, 3, 4]);
    }

    #[test]
    fn radix_ref_full_vocab_parity() {
        // G1.3a acceptance shape: exact top-4096 at the real vocab size.
        let scores = distinct(248_320);
        let got = radix_select_ref(&scores, 4096).unwrap();
        assert_eq!(got.len(), 4096);
        let ids: Vec<usize> = got.iter().map(|&(i, _)| i).collect();
        assert!(same_set(ids, sorted_reference_ids(&scores, 4096)));
    }
}
