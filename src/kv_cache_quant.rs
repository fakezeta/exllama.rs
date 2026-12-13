//! G3a cache format and scalar oracle. The oracle is not a serving backend.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Fp16,
    Quantized {
        k: Bits,
        v: Bits,
    },
}

/// Validated bit width of one 32-value KV group component (K or V).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bits(u8);

#[cfg(any(test, feature = "gpu-cuda"))]
impl Bits {
    pub(crate) fn get(self) -> u8 {
        self.0
    }
}

impl std::str::FromStr for Mode {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        const ERROR: &str = "--kv-cache-quant must be fp16 or K[:V], with K and V in 2..=8";
        let bits = |s: &str| match s.as_bytes() {
            [b @ b'2'..=b'8'] => Ok(Bits(b - b'0')),
            _ => Err(ERROR),
        };
        match value {
            "fp16" => Ok(Self::Fp16),
            value => {
                let (k, v) = value.split_once(':').unwrap_or((value, value));
                Ok(Self::Quantized {
                    k: bits(k)?,
                    v: bits(v)?,
                })
            }
        }
    }
}

// MIT-licensed algorithm port of Turboderp's `quant_block_x4` and
// `dequant_block_x4` in exllamav3_ext/cache/q_cache_kernels.cuh at
// 8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0. See third_party/exllamav3/LICENSE.
#[cfg(test)]
pub(crate) mod reference {
    use super::Bits;
    use crate::exl3::{f32_to_half, half_to_f32};

    const GROUP: usize = 32;
    const R32: f32 = std::f32::consts::FRAC_1_SQRT_2 / 4.0;

    fn hadamard(values: &mut [f32; GROUP]) {
        // H4 then H8, matching upstream's operation order.
        for stride in [1, 2, 4, 8, 16] {
            for block in values.chunks_exact_mut(2 * stride) {
                let (lo, hi) = block.split_at_mut(stride);
                for (a, b) in lo.iter_mut().zip(hi) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
        }
    }

    fn to_half(value: f32) -> u16 {
        // Match CUDA round-to-nearest-even at the overflow edge and preserve
        // the sign of -0, which the shared EXL3 helper does not do.
        let mag = value.abs();
        let encoded = if (65504.0..65520.0).contains(&mag) {
            0x7bff
        } else {
            f32_to_half(mag)
        };
        encoded | ((value.to_bits() >> 16) as u16 & 0x8000)
    }

    fn planes(bits: Bits) -> impl Iterator<Item = (usize, usize)> {
        [8, 4, 2, 1]
            .into_iter()
            .filter(move |&width| usize::from(bits.0) & width != 0)
            .scan(0, |base, width| {
                let plane = (*base, width);
                *base += width; // 32 codes at `width` bits use `width` words.
                Some(plane)
            })
    }

    fn quantize(input: [u16; GROUP], bits: Bits, words: &mut [u32]) -> u16 {
        assert_eq!(words.len(), usize::from(bits.0));
        let mut rotated = input.map(half_to_f32);
        hadamard(&mut rotated);
        rotated.iter_mut().for_each(|v| *v *= R32);
        let absmax = rotated.iter().fold(0.0_f32, |s, v| s.max(v.abs())) + 1e-10;
        let inv_scale = absmax.recip();
        let mid = f32::from(1u8 << (bits.0 - 1));
        let max_code = (1u32 << bits.0) - 1;
        let codes =
            rotated.map(|v| ((v * inv_scale).mul_add(mid, mid).floor() as u32).min(max_code));

        // The upstream header's prose describes linear packing, but the
        // actual producer/consumers use descending power-of-two bit planes.
        words.fill(0);
        for (base, width) in planes(bits) {
            let shift = usize::from(bits.0) - base - width;
            let mask = (1u32 << width) - 1;
            for (i, code) in codes.iter().enumerate() {
                let bit = i * width;
                words[base + bit / 32] |= ((code >> shift) & mask) << (bit % 32);
            }
        }
        to_half(absmax)
    }

    fn dequantize(words: &[u32], scale: u16, bits: Bits) -> [u16; GROUP] {
        assert_eq!(words.len(), usize::from(bits.0));
        let mut codes = [0; GROUP];
        for (base, width) in planes(bits) {
            let mask = (1u32 << width) - 1;
            for (i, code) in codes.iter_mut().enumerate() {
                let bit = i * width;
                *code = (*code << width) | ((words[base + bit / 32] >> (bit % 32)) & mask);
            }
        }
        let mid = f32::from(1u8 << (bits.0 - 1));
        let sm = (half_to_f32(scale) * R32) * mid.recip();
        let mut values = codes.map(|q| (q as f32 - (mid - 0.5)) * sm);
        hadamard(&mut values);
        values.map(to_half)
    }

    #[test]
    fn zero_group_has_zero_scale_and_midpoint_codes() {
        for width in 2..=8 {
            let bits = Bits(width);
            let mut words = vec![0; usize::from(width)];
            let scale = quantize([0; GROUP], bits, &mut words);
            assert_eq!(scale, 0);
            let top_plane = 1u32 << width.ilog2();
            let top_bit = 1u32 << (top_plane - 1);
            for word in &words[..top_plane as usize] {
                assert_eq!(
                    *word,
                    (0..32)
                        .step_by(top_plane as usize)
                        .map(|i| top_bit << i)
                        .sum::<u32>()
                );
            }
            assert!(words[top_plane as usize..].iter().all(|&word| word == 0));
            assert_eq!(dequantize(&words, scale, bits), [0; GROUP]);
        }
    }

    type FixtureCase = (Bits, u16, Vec<u32>, [u16; GROUP]);

    pub(crate) fn fixture() -> ([u16; GROUP], Vec<FixtureCase>) {
        let hex = |line: &str| {
            line.split_ascii_whitespace()
                .map(|s| u32::from_str_radix(s, 16).unwrap())
                .collect::<Vec<_>>()
        };
        let mut lines = include_str!("../tests/golden/kv_cache_quant.txt")
            .lines()
            .filter(|s| !s.is_empty() && !s.starts_with('#'));
        let input: [u16; GROUP] = hex(lines.next().unwrap())
            .into_iter()
            .map(|x| u16::try_from(x).unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let cases = (2..=8)
            .map(|width| {
                let packed = hex(lines.next().unwrap());
                let expected = hex(lines.next().unwrap());
                (
                    Bits(width),
                    u16::try_from(packed[0]).unwrap(),
                    packed[1..].to_vec(),
                    expected
                        .into_iter()
                        .map(|x| u16::try_from(x).unwrap())
                        .collect::<Vec<_>>()
                        .try_into()
                        .unwrap(),
                )
            })
            .collect();
        assert!(lines.next().is_none());
        (input, cases)
    }

    #[test]
    fn upstream_layout_and_midpoints_at_every_width() {
        let (input, cases) = fixture();
        for (bits, expected_scale, packed, expected) in cases {
            let width = bits.get();
            let mut words = vec![0; usize::from(width)];
            let scale = quantize(input, bits, &mut words);
            assert_eq!(scale, expected_scale, "scale at {width} bits");
            assert_eq!(words, packed, "plane words at {width} bits");
            assert_eq!(
                dequantize(&packed, scale, bits),
                expected,
                "staged FP16 output at {width} bits"
            );
        }
    }
}
