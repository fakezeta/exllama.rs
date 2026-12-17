//! Model-free reference for upstream Qwen4 PLE n-gram row selection.
//!
//! Algorithm adapted from MIT-licensed ExLlamaV3 `modules/ngram_embedding.py`,
//! revision 01194eba7a506a160ec9e05c8e172f2361a0b519. This test helper does
//! not implement table loading or enable Qwen4 inference.

fn rows(
    ids: &[i64],
    eos: i64,
    multipliers: &[i64],
    sizes: &[i64],
    offsets: &[i64],
    heads: usize,
) -> Result<Vec<Vec<i64>>, &'static str> {
    if heads == 0
        || multipliers.len() < 2
        || sizes.len() != (multipliers.len() - 1) * heads
        || offsets.len() != sizes.len()
        || sizes.iter().any(|&s| s <= 0)
    {
        return Err("invalid ngram geometry");
    }
    let mut result = Vec::with_capacity(ids.len());
    let mut segment_start = 0;
    for (i, &id) in ids.iter().enumerate() {
        let mut mixed = id.wrapping_mul(multipliers[0]);
        let mut output = Vec::with_capacity(sizes.len());
        for (shift, &multiplier) in multipliers.iter().enumerate().skip(1) {
            let prev = if i >= shift && i - shift >= segment_start {
                ids[i - shift]
            } else {
                eos
            };
            mixed ^= prev.wrapping_mul(multiplier);
            let base = (shift - 1) * heads;
            for h in base..base + heads {
                output.push(
                    mixed
                        .rem_euclid(sizes[h])
                        .checked_add(offsets[h])
                        .ok_or("row overflow")?,
                );
            }
        }
        result.push(output);
        if id == eos {
            segment_start = i + 1;
        }
    }
    Ok(result)
}

#[test]
fn qwen4_ngram_segments_and_geometry() {
    assert_eq!(
        rows(
            &[3, 4, 0, 5],
            0,
            &[7, 11, 13],
            &[11, 13, 17, 19],
            &[0, 11, 24, 41],
            2
        )
        .unwrap(),
        vec![
            vec![10, 19, 28, 43],
            vec![6, 20, 34, 45],
            vec![0, 16, 35, 52],
            vec![2, 20, 25, 57]
        ]
    );
    assert!(rows(&[1], 0, &[1, 2], &[0], &[0], 1).is_err());
    assert!(rows(&[1], 0, &[1, 2], &[5], &[], 1).is_err());
}
