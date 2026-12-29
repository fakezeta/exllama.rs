//! QSA FP16 staging, block scoring and token selection.

use super::qwen4_moe::round_f16;
use crate::exl3::half_to_f32;

// qsa_triton.py stages a FP16 copy of the weight, but adds its constant
// bias and computes the normalized value in FP32 before storing FP16.
pub(crate) fn norm_head_f16(x: &mut [f32], weight: &[f32], eps: f32) {
    let variance = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let scale = (variance + eps).sqrt().recip();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v = round_f16(*v * scale * (1.0 + round_f16(w)));
    }
}

// _qsa_pool_update_kernel (cached eager): FP32 mean stored in FP16 before
// RMSNorm, then partial NEOX RoPE with FP16 coefficients and arithmetic.
pub(crate) fn pool_key_f16(
    out: &mut [f32],
    raw: &[u16],
    weight: &[f32],
    eps: f32,
    cos: &[f32],
    sin: &[f32],
) {
    let dim = out.len();
    let count = raw.len() / dim;
    out.fill(0.0);
    for row in raw.chunks_exact(dim) {
        for (sum, &val) in out.iter_mut().zip(row) {
            *sum += half_to_f32(val);
        }
    }
    for v in &mut *out {
        *v = round_f16(*v / count as f32);
    }
    norm_head_f16(out, weight, eps);

    let half = cos.len();
    for d in 0..half {
        let c = round_f16(cos[d]);
        let s = round_f16(sin[d]);
        let a = out[d];
        let b = out[d + half];
        out[d] = round_f16(round_f16(a * c) - round_f16(b * s));
        out[d + half] = round_f16(round_f16(b * c) + round_f16(a * s));
    }
}

pub(crate) fn scores(
    q: &[f32],
    pooled: &[f32],
    heads: usize,
    dim: usize,
) -> Result<Vec<f32>, &'static str> {
    if heads == 0
        || dim == 0
        || heads.checked_mul(dim) != Some(q.len())
        || !pooled.len().is_multiple_of(dim)
    {
        return Err("invalid QSA shape");
    }
    if q.iter().chain(pooled).any(|v| !v.is_finite()) {
        return Err("non-finite QSA input");
    }
    let scale = 1.0 / (dim as f32).sqrt();
    pooled
        .chunks_exact(dim)
        .map(|key| {
            let score = q
                .chunks_exact(dim)
                .map(|head| {
                    head.iter()
                        .zip(key)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        .max(0.0)
                })
                .sum::<f32>()
                * scale;
            if score.is_finite() {
                Ok(score)
            } else {
                Err("non-finite QSA score")
            }
        })
        .collect()
}

// Reference select_indices_ref for one logical row; no paged cache or padded inputs.
pub(crate) fn select(
    scores: &[f32],
    position: usize,
    total_len: usize,
    budget: usize,
    ratio: usize,
    batch: usize,
    stride: usize,
) -> Result<Vec<i32>, &'static str> {
    if ratio != 4 || budget == 0 || !budget.is_multiple_of(ratio) {
        return Err("unsupported QSA ratio or budget");
    }
    if position >= total_len
        || scores.len() != total_len / ratio
        || stride < total_len
        || scores.iter().any(|v| !v.is_finite())
    {
        return Err("invalid QSA geometry or scores");
    }
    let max_flat = batch
        .checked_mul(stride)
        .and_then(|x| x.checked_add(total_len - 1))
        .ok_or("QSA index overflow")?;
    if max_flat > i32::MAX as usize {
        return Err("QSA index overflow");
    }
    let topk = budget / ratio;
    let width = budget
        .checked_add(ratio - 1)
        .and_then(|v| v.checked_add(31))
        .ok_or("QSA width overflow")?
        / 32
        * 32;
    let complete = (position + 1) / ratio;
    let mut candidates: Vec<usize> = (0..complete).collect();
    candidates.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    if candidates
        .windows(2)
        .any(|pair| scores[pair[0]] == scores[pair[1]])
    {
        return Err("QSA score ties are not specified");
    }
    let selected_slots = topk.min(scores.len());
    let mut out = vec![-1; width];
    let offset = batch * stride;
    for (slot, &block) in candidates.iter().take(topk).enumerate() {
        for t in 0..ratio {
            out[slot * ratio + t] = (offset + block * ratio + t) as i32;
        }
    }
    let tail_start = complete * ratio;
    for t in tail_start..=position {
        out[selected_slots * ratio + t - tail_start] = (offset + t) as i32;
    }
    Ok(out)
}

// CUDA dsa_topk emits candidates strictly above the cutoff in input order,
// then cutoff ties in input order, capped at k. It does not sort its output
// by score. In each pass equal scores thus favor the earlier logical pool.
fn compact_topk(scores: &[f32], candidates: Vec<usize>, k: usize) -> Vec<usize> {
    if candidates.len() < k {
        return candidates;
    }
    let mut ranked: Vec<f32> = candidates.iter().map(|&i| scores[i]).collect();
    let cutoff = *ranked
        .select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a))
        .1;
    candidates
        .iter()
        .copied()
        .filter(|&i| scores[i].total_cmp(&cutoff).is_gt())
        .chain(
            candidates
                .iter()
                .copied()
                .filter(|&i| scores[i].total_cmp(&cutoff).is_eq()),
        )
        .take(k)
        .collect()
}

/// Experimental single-row equivalent of cached eager CUDA QSA selection.
/// Unlike the CPU fixture reference, tail slots start at the full budget.
pub(crate) fn select_cuda_eager(
    scores: &[f32],
    position: usize,
    budget: usize,
    ratio: usize,
) -> Result<Vec<i32>, &'static str> {
    if ratio != 4 || budget == 0 || !budget.is_multiple_of(ratio) {
        return Err("unsupported QSA ratio or budget");
    }
    let visible = position.checked_add(1).ok_or("QSA index overflow")?;
    let complete = visible / ratio;
    if position > i32::MAX as usize {
        return Err("QSA index overflow");
    }
    if scores.len() != complete || scores.iter().any(|v| !v.is_finite()) {
        return Err("invalid QSA geometry or scores");
    }
    let width = budget.checked_add(ratio - 1).ok_or("QSA width overflow")?;
    let width = width
        .checked_next_multiple_of(32)
        .ok_or("QSA width overflow")?;
    let topk = budget / ratio;
    // QSAIndexer._select_rows uses 8192 pools by default, merging each
    // tile's compacted candidates into the previous tile's compacted result.
    const SCORE_TILE: usize = 8192;
    let selected = if complete == 0 {
        Vec::new()
    } else if complete <= SCORE_TILE {
        compact_topk(scores, (0..complete).collect(), topk.min(complete))
    } else {
        let mut selected = Vec::new();
        for start in (0..complete).step_by(SCORE_TILE) {
            let end = (start + SCORE_TILE).min(complete);
            let tile = compact_topk(scores, (start..end).collect(), topk.min(end - start));
            selected.extend(tile);
            selected = compact_topk(scores, selected, topk);
        }
        selected
    };
    let mut out = vec![-1; width];
    for (slot, block) in selected.into_iter().enumerate() {
        for t in 0..ratio {
            out[slot * ratio + t] = (block * ratio + t) as i32;
        }
    }
    let tail = complete * ratio;
    for t in tail..visible {
        out[budget + t - tail] = t as i32;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handwritten_scores_relu_and_head_sum() {
        let got = scores(&[1., -1., -1., 1.], &[2., 0., -3., 0.], 2, 2).unwrap();
        assert!((got[0] - 2.0_f32.sqrt()).abs() < 1e-6);
        assert!((got[1] - 3. / 2.0_f32.sqrt()).abs() < 1e-6);
        assert!(scores(&[1.], &[1.], 2, 1).is_err());
        assert!(scores(&[f32::NAN], &[1.], 1, 1).is_err());
    }

    #[test]
    fn handwritten_boundaries_tail_and_padding() {
        let s = [1., 3., 2.];
        let row = select(&s, 1, 12, 4, 4, 0, 13).unwrap();
        assert_eq!(&row[..8], &[-1, -1, -1, -1, 0, 1, -1, -1]);
        let row = select(&s, 3, 12, 4, 4, 0, 13).unwrap();
        assert_eq!(&row[..8], &[0, 1, 2, 3, -1, -1, -1, -1]);
        let row = select(&s, 9, 12, 4, 4, 1, 13).unwrap();
        assert_eq!(&row[..8], &[17, 18, 19, 20, 21, 22, -1, -1]);
        assert_eq!(row.len(), 32);
        assert!(row[6..].iter().all(|&x| x == -1));
        let row = select(&s, 11, 12, 8, 4, 0, 12).unwrap();
        assert_eq!(&row[..8], &[4, 5, 6, 7, 8, 9, 10, 11]);
    }

    #[test]
    fn cuda_eager_compacts_above_cutoff_then_ties_and_tail() {
        let scores = [4., 8., 3., 3., 6.];
        let row = select_cuda_eager(&scores, 21, 16, 4).unwrap();
        assert_eq!(
            &row[..18],
            &[0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 8, 9, 10, 11, 20, 21]
        );
        assert_eq!(row.len(), 32);
        assert!(row[18..].iter().all(|&x| x == -1));
        let row = select_cuda_eager(&[0., 0.], 9, 12, 4).unwrap();
        assert_eq!(&row[..14], &[0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1, 8, 9]);
    }

    #[test]
    fn cuda_eager_merges_tiles_with_stable_cutoff_ties() {
        let mut scores = vec![0.; 8194];
        scores[0] = 2.;
        scores[8191] = 3.;
        scores[8192] = 4.;
        scores[8193] = 3.;
        let row = select_cuda_eager(&scores, 8194 * 4 - 1, 8, 4).unwrap();
        assert_eq!(
            &row[..8],
            &[32768, 32769, 32770, 32771, 32764, 32765, 32766, 32767]
        );
    }

    #[test]
    fn cuda_eager_compares_fp32_scores_without_half_rounding() {
        let scores = scores(&[1., 1. / 8192.], &[1., 0., 1., 1.], 1, 2).unwrap();
        assert!(scores[1] > scores[0]);
        assert_eq!(round_f16(scores[1]), round_f16(scores[0]));
        let row = select_cuda_eager(&scores, 7, 4, 4).unwrap();
        assert_eq!(&row[..4], &[4, 5, 6, 7]);
    }

    #[test]
    fn qsa_plane_fp16_stages_mean_weight_and_partial_rope() {
        let mut scalar = [0.];
        pool_key_f16(
            &mut scalar,
            &[0x3c00, 0x3c00, 0x3c00, 0x3c01],
            &[0.],
            2.,
            &[],
            &[],
        );
        // Mean 1 + 2^-12 rounds to 1 before RMSNorm. An FP32 mean would
        // land at 0.57763671875 instead.
        assert_eq!(scalar, [half_to_f32(0x389e)]);
        let mut head = [1.];
        norm_head_f16(&mut head, &[-0.9], 0.);
        assert_eq!(head, [1. - 0.899_902_34]);

        let mut key = [0.; 3];
        pool_key_f16(&mut key, &[0x3c00; 12], &[0.; 3], 0., &[0.6], &[0.8]);
        assert_eq!(key, [-0.199_707_03, 1.400_390_6, 1.]);
    }

    fn check_pinned_upstream_cpu_fixture(data: &str) {
        let fixture: serde_json::Value = serde_json::from_str(data).unwrap();
        let array = |v: &serde_json::Value| {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect::<Vec<_>>()
        };
        for b in 0..2 {
            let pooled = fixture["pooled"][b]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(&array)
                .collect::<Vec<_>>();
            for row in 0..10 {
                let q = fixture["q"][b][row]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(&array)
                    .collect::<Vec<_>>();
                let actual = scores(&q, &pooled, 2, 2).unwrap();
                let expected = array(&fixture["scores"][b][row]);
                assert_eq!(actual.len(), expected.len());
                for (&a, &e) in actual.iter().zip(&expected) {
                    assert!((a - e).abs() <= 0.00001 + 0.00001 * e.abs());
                }
                let selected = select(&actual, row + 1, 12, 4, 4, b, 13).unwrap();
                let expected = fixture["indices"][b * 10 + row].as_array().unwrap();
                assert_eq!(selected.len(), expected.len());
                for (a, e) in selected.iter().zip(expected) {
                    assert_eq!(i64::from(*a), e.as_i64().unwrap());
                }
                for t in 0..12 {
                    let selected_token = selected.contains(&((b * 13 + t) as i32));
                    assert_eq!(
                        selected_token,
                        fixture["mask"][b][row][t].as_bool().unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn pinned_upstream_cpu_fixture() {
        check_pinned_upstream_cpu_fixture(include_str!("../../tests/golden/qwen4_qsa.json"));
    }

    #[test]
    fn pinned_upstream_cpu_mixed_heads_fixture() {
        check_pinned_upstream_cpu_fixture(include_str!(
            "../../tests/golden/qwen4_qsa_mixed_heads.json"
        ));
    }

    #[test]
    fn rejects_unsupported_and_ambiguous_inputs() {
        assert!(select(&[1.], 3, 4, 4, 2, 0, 4).is_err());
        assert!(select(&[1.], 3, 4, 5, 4, 0, 4).is_err());
        assert!(select(&[1., 1.], 7, 8, 4, 4, 0, 8).is_err());
        assert!(select(&[], 0, 0, 4, 4, 0, 0).is_err());
        assert!(select(&[1.], 3, 4, 4, 4, usize::MAX, 4).is_err());
    }
}
