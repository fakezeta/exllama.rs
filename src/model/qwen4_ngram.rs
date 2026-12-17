//! Model-free reference for upstream Qwen4 PLE n-gram row selection.
//!
//! Algorithm adapted from MIT-licensed ExLlamaV3 `modules/ngram_embedding.py`,
//! revision 01194eba7a506a160ec9e05c8e172f2361a0b519. These staged
//! primitives do not implement table loading or enable Qwen4 inference.

pub(crate) fn rows(
    ids: &[i64],
    eos: i64,
    multipliers: &[i64],
    sizes: &[i64],
    offsets: &[i64],
    heads: usize,
) -> Result<Vec<Vec<i64>>, &'static str> {
    if heads == 0
        || multipliers.len() < 2
        || (multipliers.len() - 1).checked_mul(heads) != Some(sizes.len())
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

/// Decode a tail-biting mul1 row into F32. `bias` also supplies the row dimension.
pub(crate) fn decode_row(
    words: &[u16],
    bits: usize,
    bias: &[f32],
) -> Result<Vec<f32>, &'static str> {
    if !(1..=8).contains(&bits) || bias.is_empty() || words.len() < 2 {
        return Err("invalid ngram row geometry");
    }
    let total_bits = bias.len().checked_mul(bits).ok_or("row size overflow")?;
    if !total_bits.is_multiple_of(16) || total_bits / 16 != words.len() - 1 {
        return Err("ngram row width mismatch");
    }
    let stream = &words[1..];
    let dim = bias.len();
    let symbols: Vec<u32> = (0..dim)
        .map(|i| {
            let bit = i * bits;
            let window = u32::from(stream[bit / 16])
                | (u32::from(stream[(bit / 16 + 1) % stream.len()]) << 16);
            (window >> (bit % 16)) & ((1 << bits) - 1)
        })
        .collect();
    let scale = crate::exl3::half_to_f32(words[0]);
    Ok((0..dim)
        .map(|i| {
            let mut state = 0u32;
            for j in 0..16_usize.div_ceil(bits) {
                state |= symbols[(i + dim - j % dim) % dim] << (j * bits);
            }
            crate::exl3::half_to_f32(crate::exl3::decode_mul1(state as u16)) * scale + bias[i]
        })
        .collect())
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
    assert!(rows(&[1], 0, &[1, 2, 3], &[], &[], usize::MAX).is_err());
    assert!(decode_row(&[0, 0], 0, &[0.0; 16]).is_err());
    assert!(decode_row(&[0, 0], 4, &[0.0; 128]).is_err());
    assert!(decode_row(&[], 4, &[]).is_err());
}
