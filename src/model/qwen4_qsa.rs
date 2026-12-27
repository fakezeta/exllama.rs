//! QSA block scoring and selection over already prepared FP16 values
//! widened to f32.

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
