//! Staged scalar Qwen4 gated-residual reference (not connected to dispatch).
//! Adapted from MIT-licensed ExLlamaV3 `modules/hyperconnections.py`, revision
//! 01194eba7a506a160ec9e05c8e172f2361a0b519, `GatedResidual._mix_ref`.

pub(crate) struct GatedResidual<'a> {
    pub heads: usize,
    pub dim: usize,
    pub rank: usize,
    pub eps: f32,
    /// Per-stream norm weights, already including the upstream +1 offset.
    pub norm: &'a [f32],
    /// Row-major (rank, heads * dim).
    pub down: &'a [f32],
    /// Row-major (heads * dim, rank).
    pub up: &'a [f32],
    /// Optional row-major (heads, heads * dim), absent for the final mixer.
    pub inject: Option<&'a [f32]>,
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// Model of CUDA `rsqrtf` (the `rsqrt.approx.f32` intrinsic, max error
/// ~2 ULP): bit-hack initial guess plus two Newton iterations.
fn rsqrtf(x: f32) -> f32 {
    if x == 0.0 {
        return f32::INFINITY;
    }
    let xhalf = 0.5 * x;
    let i = 0x5f37_59df_i32.wrapping_sub((x.to_bits() as i32) >> 1);
    let mut y = f32::from_bits(i as u32);
    y *= 1.5 - xhalf * y * y;
    y *= 1.5 - xhalf * y * y;
    y
}

/// Model of CUDA `__expf` (fast math, max relative error 2^-21): range
/// reduction `exp(x) = 2^k * exp(f * ln 2)` with `f` in [-0.5, 0.5],
/// then a degree-6 Taylor series for `exp(f * ln 2)`.
pub(crate) fn expf_fast(x: f32) -> f32 {
    if x < -87.34 {
        return 0.0;
    }
    if x > 88.72 {
        return f32::INFINITY;
    }
    let xi = x * std::f32::consts::LOG2_E;
    let k = if xi >= 0.0 {
        (xi + 0.5) as i32
    } else {
        (xi - 0.5) as i32
    };
    let f = xi - k as f32;
    let t = f * std::f32::consts::LN_2;
    let mut y = 1.0 + t;
    let mut term = t;
    for n in 2..=6 {
        term *= t / n as f32;
        y += term;
    }
    y * (2.0f32).powi(k)
}

/// Upstream `sigmoidf_`: `1 / (1 + __expf(-x))`.
fn sigmoidf_(x: f32) -> f32 {
    1.0 / (1.0 + expf_fast(-x))
}

impl GatedResidual<'_> {
    fn validate(&self, streams: &[f32]) -> Result<(), &'static str> {
        let width = self
            .heads
            .checked_mul(self.dim)
            .ok_or("hyperconnection shape overflow")?;
        let project = width
            .checked_mul(self.rank)
            .ok_or("hyperconnection shape overflow")?;
        let inject_width = width
            .checked_mul(self.heads)
            .ok_or("hyperconnection shape overflow")?;
        if self.heads == 0
            || self.dim == 0
            || self.rank == 0
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || streams.len() != width
            || self.norm.len() != width
            || self.down.len() != project
            || self.up.len() != project
            || self.inject.is_some_and(|x| x.len() != inject_width)
        {
            return Err("invalid hyperconnection geometry");
        }
        Ok(())
    }

    pub(crate) fn mix(
        &self,
        streams: &[f32],
    ) -> Result<(Option<Vec<f32>>, Vec<f32>), &'static str> {
        self.mix_inner(streams, false)
    }

    /// Scalar model of the FP16 staging in upstream `gr_norm_decode_kernel`
    /// and `gr_finalize_decode_mma_kernel` (MIT, hc_mix.cu at the pin above).
    /// Does not reproduce Tensor Core accumulation or CUDA math intrinsics.
    pub(crate) fn mix_mma_staging(
        &self,
        streams: &[f32],
    ) -> Result<(Option<Vec<f32>>, Vec<f32>), &'static str> {
        self.mix_inner(streams, true)
    }

    fn mix_inner(
        &self,
        streams: &[f32],
        mma_staging: bool,
    ) -> Result<(Option<Vec<f32>>, Vec<f32>), &'static str> {
        if !mma_staging {
            let stages = self.mix_stages_default(streams)?;
            return Ok((stages.post, stages.mixed));
        }
        let half = super::qwen4_moe::round_f16;
        let width = self
            .heads
            .checked_mul(self.dim)
            .ok_or("hyperconnection shape overflow")?;
        let project = width
            .checked_mul(self.rank)
            .ok_or("hyperconnection shape overflow")?;
        let inject_width = width
            .checked_mul(self.heads)
            .ok_or("hyperconnection shape overflow")?;
        if self.heads == 0
            || self.dim == 0
            || self.rank == 0
            || !self.eps.is_finite()
            || self.eps <= 0.0
            || streams.len() != width
            || self.norm.len() != width
            || self.down.len() != project
            || self.up.len() != project
            || self.inject.is_some_and(|x| x.len() != inject_width)
        {
            return Err("invalid hyperconnection geometry");
        }
        let mut normed = vec![0.0; width];
        for (h, stream) in streams.chunks_exact(self.dim).enumerate() {
            let rms = (stream.iter().map(|x| x * x).sum::<f32>() / self.dim as f32 + self.eps)
                .sqrt()
                .recip();
            for (i, &value) in stream.iter().enumerate() {
                let at = h * self.dim + i;
                normed[at] = if mma_staging {
                    half((value * half(self.norm[at])) * rms)
                } else {
                    value * rms * self.norm[at]
                };
            }
        }
        let project_down = |row: &[f32]| {
            let sum = if mma_staging {
                row.chunks_exact(self.dim)
                    .zip(normed.chunks_exact(self.dim))
                    .map(|(w, x)| crate::tensor::dot(w, x))
                    .sum::<f32>()
            } else {
                crate::tensor::dot(row, &normed)
            };
            sum / self.heads as f32
        };
        let low: Vec<f32> = self
            .down
            .chunks_exact(width)
            .map(|w| {
                let x = project_down(w);
                let a = x * sigmoid(x);
                if mma_staging {
                    half(a)
                } else {
                    a
                }
            })
            .collect();
        let mut mixed = vec![0.0; self.dim];
        for (i, w) in self.up.chunks_exact(self.rank).enumerate() {
            mixed[i % self.dim] +=
                sigmoid(crate::tensor::dot(w, &low)) * normed[i] / self.heads as f32;
        }
        let post = self.inject.map(|w| {
            w.chunks_exact(width)
                .map(|row| 2.0 * sigmoid(project_down(row)))
                .collect()
        });
        Ok((post, mixed))
    }
}

/// Default (non-MMA-staging) mix decomposed into norm / down / up stages.
/// Arithmetic is identical to the `mma_staging == false` path of `mix_inner`:
/// per-element `value * rms * norm`, sequential `tensor::dot` reductions,
/// and a row-order weighted sum divided by `heads` per term.
pub(crate) struct MixStages {
    pub post: Option<Vec<f32>>,
    pub normed: Vec<f32>,
    pub low: Vec<f32>,
    pub mixed: Vec<f32>,
}

impl GatedResidual<'_> {
    pub(crate) fn mix_stages_default(&self, streams: &[f32]) -> Result<MixStages, &'static str> {
        self.validate(streams)?;
        let width = self.heads * self.dim;
        let mut normed = vec![0.0; width];
        for (h, stream) in streams.chunks_exact(self.dim).enumerate() {
            let rms = (stream.iter().map(|x| x * x).sum::<f32>() / self.dim as f32 + self.eps)
                .sqrt()
                .recip();
            for (i, &value) in stream.iter().enumerate() {
                let at = h * self.dim + i;
                normed[at] = value * rms * self.norm[at];
            }
        }
        let project_down = |row: &[f32]| crate::tensor::dot(row, &normed) / self.heads as f32;
        let low: Vec<f32> = self
            .down
            .chunks_exact(width)
            .map(|w| {
                let x = project_down(w);
                x * sigmoid(x)
            })
            .collect();
        let mut mixed = vec![0.0; self.dim];
        for (i, w) in self.up.chunks_exact(self.rank).enumerate() {
            mixed[i % self.dim] +=
                sigmoid(crate::tensor::dot(w, &low)) * normed[i] / self.heads as f32;
        }
        let post = self.inject.map(|w| {
            w.chunks_exact(width)
                .map(|row| 2.0 * sigmoid(project_down(row)))
                .collect()
        });
        Ok(MixStages {
            post,
            normed,
            low,
            mixed,
        })
    }
}

/// FMA-chain dot product: `acc = a[k] * b[k] + acc` with a single rounding
/// per step, matching the CUDA `fmaf` accumulation in upstream's decode
/// kernels (warp-shuffle reductions still differ in order).
pub(crate) fn dot_fma(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_fma: length mismatch");
    let mut acc = 0.0f32;
    for k in 0..a.len() {
        acc = a[k].mul_add(b[k], acc);
    }
    acc
}

/// Model of upstream's scalar decode mix (`gr_dots_decode_kernel` +
/// `gr_finalize_decode_kernel`, R == 1) at the pin above. The norm scale is
/// applied to the down dots in the combine step, not per element; dots use
/// `streams * w` with an FMA chain; `rmr` uses an accurate square-root
/// reciprocal rather than CUDA `rsqrtf` (a difference below one FP32 ULP).
/// `t_s` and the final weighted sum follow the kernel's FMA order and
/// `sigmoidf_`-equivalent sigmoid.
pub(crate) struct UpstreamDecodeStages {
    /// Effective streams after folding the previous site's residual
    /// update (or the input streams when no fold applies).
    pub eff: Vec<f32>,
    pub rmr: Vec<f32>,
    pub dots: Vec<f32>, // (proj_m, heads), over `streams * norm`, no rmr
    pub t: Vec<f32>,    // rank, silu of combined dots
    pub post: Option<Vec<f32>>,
    pub mixed: Vec<f32>, // FP32, before the single FP16 rounding
}

impl GatedResidual<'_> {
    /// Combine upstream-form dots `(proj_m, heads)` with `rmr` into the
    /// low-rank activations `t` and, when present, the inject gates.
    /// `dots` must be computed over `streams * norm` (no `rmr` scaling).
    pub(crate) fn combine_dots(
        &self,
        dots: &[f32],
        rmr: &[f32],
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), &'static str> {
        let proj_m = self.rank + usize::from(self.inject.is_some()) * self.heads;
        if dots.len() != proj_m * self.heads || rmr.len() != self.heads {
            return Err("invalid upstream dot geometry");
        }
        let inv_h = 1.0 / self.heads as f32;
        let combine = |j: usize| -> f32 {
            let mut acc = rmr[self.heads - 1] * dots[j * self.heads + self.heads - 1];
            for h in (0..self.heads - 1).rev() {
                acc = rmr[h].mul_add(dots[j * self.heads + h], acc);
            }
            acc * inv_h
        };
        let t: Vec<f32> = (0..self.rank)
            .map(|j| {
                let v = combine(j);
                v * sigmoid(v)
            })
            .collect();
        let post = self.inject.map(|_| {
            (0..self.heads)
                .map(|h| 2.0 * sigmoid(combine(self.rank + h)))
                .collect()
        });
        Ok((t, post))
    }

    /// Finalize upstream-form: `mixed[d] = sum_h sigmoid(g[h, d]) *
    /// (rmr[h] * inv_h) * norm[h, d] * streams[h, d]` with `h` summed in
    /// ascending order. `g[h, d]` follows `gr_finalize_decode_kernel`:
    /// one warp per stream h, lanes stride over rank pairs k = lane,
    /// lane+32, ... with a nested FMA over (rank 2k, rank 2k+1), then
    /// shfl_down 16 -> 1.
    pub(crate) fn finalize_from_t(
        &self,
        streams: &[f32],
        rmr: &[f32],
        t: &[f32],
    ) -> Result<Vec<f32>, &'static str> {
        if streams.len() != self.heads * self.dim || rmr.len() != self.heads || t.len() != self.rank
        {
            return Err("invalid upstream finalize geometry");
        }
        let inv_h = 1.0 / self.heads as f32;
        let mut mixed = vec![0.0; self.dim];
        for h in 0..self.heads {
            let coef = rmr[h] * inv_h;
            for d in 0..self.dim {
                let row =
                    &self.up[(h * self.dim + d) * self.rank..(h * self.dim + d + 1) * self.rank];
                // Lane l accumulates rank pairs k = l, l+32, l+64, ...
                // with g = fmaf(t[2k], w[2k], fmaf(t[2k+1], w[2k+1], g)).
                let mut lanes = [0.0f32; 32];
                for (l, lane) in lanes.iter_mut().enumerate() {
                    let mut g = 0.0f32;
                    let mut k = l;
                    while 2 * k + 1 < self.rank {
                        g = t[2 * k].mul_add(row[2 * k], t[2 * k + 1].mul_add(row[2 * k + 1], g));
                        k += 32;
                    }
                    *lane = g;
                }
                for offset in [16, 8, 4, 2, 1] {
                    for l in 0..32 - offset {
                        lanes[l] += lanes[l + offset];
                    }
                }
                let at = h * self.dim + d;
                let mut term = sigmoid(lanes[0]);
                term *= coef;
                term *= self.norm[at];
                term *= streams[at];
                mixed[d] += term;
            }
        }
        Ok(mixed)
    }

    /// Replay the scalar decode mix. When `y_prev`/`post_prev` are given,
    /// the previous site's residual update is folded per element with an
    /// FMA (`s = post * y + s`) before norming, as in `FOLD_APPLY`.
    pub(crate) fn upstream_decode_stages(
        &self,
        streams: &[f32],
        y_prev: Option<&[f32]>,
        post_prev: Option<&[f32]>,
    ) -> Result<UpstreamDecodeStages, &'static str> {
        self.validate(streams)?;
        if y_prev.is_some() != post_prev.is_some() {
            return Err("folded apply needs both y_prev and post_prev");
        }
        // The kernel-order reduction trees below require the decode
        // kernels' geometry (int4 chunks of 8, rank pairs). Fall back
        // to the sequential model for other shapes.
        if !self.dim.is_multiple_of(8) || !self.rank.is_multiple_of(2) {
            return self.upstream_decode_stages_sequential(streams, y_prev, post_prev);
        }
        let mut eff = streams.to_vec();
        if let (Some(y), Some(post)) = (y_prev, post_prev) {
            if y.len() != self.dim || post.len() != self.heads {
                return Err("invalid folded apply geometry");
            }
            for (h, &ph) in post.iter().enumerate() {
                for (d, &yv) in y.iter().enumerate() {
                    eff[h * self.dim + d] += ph * yv;
                }
            }
        }
        let weighted: Vec<f32> = eff.iter().zip(self.norm).map(|(&s, &w)| s * w).collect();
        // Sum-of-squares (dots kernel's else-branch): 64 threads stride
        // over float4s (stride 64), nested FMA per float4, shfl_down
        // 16 -> 1, warp combine from 0.0. `rmr` uses an accurate
        // reciprocal sqrt (the kernel's rsqrtf differs by < 1 ULP).
        let rmr: Vec<f32> = eff
            .chunks_exact(self.dim)
            .map(|stream| {
                let mut partials = [0.0f32; 64];
                for (t, partial) in partials.iter_mut().enumerate() {
                    let mut a = 0.0f32;
                    let mut c = t;
                    while c * 4 < self.dim {
                        let s = &stream[c * 4..c * 4 + 4];
                        a = s[0].mul_add(
                            s[0],
                            s[1].mul_add(s[1], s[2].mul_add(s[2], s[3].mul_add(s[3], a))),
                        );
                        c += 64;
                    }
                    *partial = a;
                }
                let mut warp_sums = [0.0f32; 2];
                for (w, ws) in warp_sums.iter_mut().enumerate() {
                    let mut lanes: [f32; 32] = std::array::from_fn(|l| partials[w * 32 + l]);
                    for offset in [16, 8, 4, 2, 1] {
                        for l in 0..32 - offset {
                            lanes[l] += lanes[l + offset];
                        }
                    }
                    *ws = lanes[0];
                }
                let mut sos = 0.0f32;
                for ws in warp_sums {
                    sos += ws;
                }
                (sos / self.dim as f32 + self.eps).sqrt().recip()
            })
            .collect();
        // dots[j, h] = dot over stream segment h only: the kernel's
        // (j, h) block streams `streams[h] * w[h]` against `fn[j, h]`.
        // 64 threads (2 warps) stride over int4 chunks (stride 320);
        // each thread FMA-chains its chunks in order, then shfl_down
        // 16 -> 1 and the warps combine from 0.0 in ascending order.
        let proj_m = self.rank + usize::from(self.inject.is_some()) * self.heads;
        let mut dots = vec![0.0; proj_m * self.heads];
        for j in 0..proj_m {
            let row: &[f32] = if j < self.rank {
                &self.down[j * self.heads * self.dim..(j + 1) * self.heads * self.dim]
            } else {
                &self.inject.unwrap()[(j - self.rank) * self.heads * self.dim
                    ..(j - self.rank + 1) * self.heads * self.dim]
            };
            for h in 0..self.heads {
                let wseg = &row[h * self.dim..(h + 1) * self.dim];
                let xseg = &weighted[h * self.dim..(h + 1) * self.dim];
                let mut partials = [0.0f32; 64];
                for (t, partial) in partials.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    let mut c = t;
                    while c * 8 < self.dim {
                        for d in 0..8 {
                            acc = xseg[c * 8 + d].mul_add(wseg[c * 8 + d], acc);
                        }
                        c += 64;
                    }
                    *partial = acc;
                }
                let mut warp_sums = [0.0f32; 2];
                for (w, ws) in warp_sums.iter_mut().enumerate() {
                    let mut lanes: [f32; 32] = std::array::from_fn(|l| partials[w * 32 + l]);
                    for offset in [16, 8, 4, 2, 1] {
                        for l in 0..32 - offset {
                            lanes[l] += lanes[l + offset];
                        }
                    }
                    *ws = lanes[0];
                }
                let mut sum = 0.0f32;
                for ws in warp_sums {
                    sum += ws;
                }
                dots[j * self.heads + h] = sum;
            }
        }
        let (t, post) = self.combine_dots(&dots, &rmr)?;
        let mixed = self.finalize_from_t(&eff, &rmr, &t)?;
        Ok(UpstreamDecodeStages {
            eff,
            rmr,
            dots,
            t,
            post,
            mixed,
        })
    }

    /// Sequential-order model of the scalar decode mix, used only for
    /// geometries that do not fit the decode kernels' int4/pair
    /// reduction trees (dim % 8 != 0 or rank odd).
    fn upstream_decode_stages_sequential(
        &self,
        streams: &[f32],
        y_prev: Option<&[f32]>,
        post_prev: Option<&[f32]>,
    ) -> Result<UpstreamDecodeStages, &'static str> {
        let mut eff = streams.to_vec();
        if let (Some(y), Some(post)) = (y_prev, post_prev) {
            if y.len() != self.dim || post.len() != self.heads {
                return Err("invalid folded apply geometry");
            }
            for (h, &ph) in post.iter().enumerate() {
                for (d, &yv) in y.iter().enumerate() {
                    eff[h * self.dim + d] += ph * yv;
                }
            }
        }
        let weighted: Vec<f32> = eff.iter().zip(self.norm).map(|(&s, &w)| s * w).collect();
        let rmr: Vec<f32> = eff
            .chunks_exact(self.dim)
            .map(|stream| {
                let mut acc = 0.0f32;
                for &x in stream {
                    acc = x.mul_add(x, acc);
                }
                (acc / self.dim as f32 + self.eps).sqrt().recip()
            })
            .collect();
        let proj_m = self.rank + usize::from(self.inject.is_some()) * self.heads;
        let mut dots = vec![0.0; proj_m * self.heads];
        for j in 0..proj_m {
            let row: &[f32] = if j < self.rank {
                &self.down[j * self.heads * self.dim..(j + 1) * self.heads * self.dim]
            } else {
                &self.inject.unwrap()[(j - self.rank) * self.heads * self.dim
                    ..(j - self.rank + 1) * self.heads * self.dim]
            };
            for h in 0..self.heads {
                dots[j * self.heads + h] = dot_fma(
                    &row[h * self.dim..(h + 1) * self.dim],
                    &weighted[h * self.dim..(h + 1) * self.dim],
                );
            }
        }
        let (t, post) = self.combine_dots(&dots, &rmr)?;
        let inv_h = 1.0 / self.heads as f32;
        let mut mixed = vec![0.0; self.dim];
        for h in 0..self.heads {
            let coef = rmr[h] * inv_h;
            for d in 0..self.dim {
                let row =
                    &self.up[(h * self.dim + d) * self.rank..(h * self.dim + d + 1) * self.rank];
                let at = h * self.dim + d;
                let mut term = sigmoid(dot_fma(row, &t));
                term *= coef;
                term *= self.norm[at];
                term *= eff[at];
                mixed[d] += term;
            }
        }
        Ok(UpstreamDecodeStages {
            eff,
            rmr,
            dots,
            t,
            post,
            mixed,
        })
    }
}

pub(crate) fn apply(
    streams: &mut [f32],
    dim: usize,
    post: &[f32],
    output: &[f32],
) -> Result<(), &'static str> {
    if dim == 0 || output.len() != dim || post.len().checked_mul(dim) != Some(streams.len()) {
        return Err("invalid hyperconnection apply geometry");
    }
    for (stream, &scale) in streams.chunks_exact_mut(dim).zip(post) {
        for (x, &y) in stream.iter_mut().zip(output) {
            *x += scale * y;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mma_staging_rounds_norm_table_stream_and_low_rank_activation() {
        let op = GatedResidual {
            heads: 1,
            dim: 1,
            rank: 1,
            eps: 0.001,
            norm: &[1.0003],
            down: &[1.0],
            up: &[2.0],
            inject: None,
        };
        let half = super::super::qwen4_moe::round_f16;
        let normed = half(half(1.0003) / 1.001_f32.sqrt());
        let low = half(normed * sigmoid(normed));
        let (_, staged) = op.mix_mma_staging(&[1.0]).unwrap();
        assert_eq!(staged, [normed * sigmoid(2.0 * low)]);
        assert_ne!(staged, op.mix(&[1.0]).unwrap().1);
    }

    #[test]
    fn dot_fma_single_rounding() {
        // 3 * (1/3) + 1 rounds once from the exact product, not via the
        // rounded intermediate product.
        assert_eq!(dot_fma(&[3.0, 1.0], &[1.0 / 3.0, 1.0]), 2.0);
        assert_eq!(dot_fma(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
        assert_eq!(dot_fma(&[], &[]), 0.0);
    }

    #[test]
    fn default_stages_compose_with_mix() {
        let heads = 2usize;
        let dim = 4usize;
        let rank = 3usize;
        let norm: Vec<f32> = (0..heads * dim).map(|i| 1.0 + 0.01 * i as f32).collect();
        let down: Vec<f32> = (0..rank * heads * dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
            .collect();
        let up: Vec<f32> = (0..heads * dim * rank)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.2)
            .collect();
        let inject: Vec<f32> = (0..heads * heads * dim)
            .map(|i| ((i % 3) as f32 - 1.0) * 0.3)
            .collect();
        let streams: Vec<f32> = (0..heads * dim)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.25)
            .collect();
        let op = GatedResidual {
            heads,
            dim,
            rank,
            eps: 1e-6,
            norm: &norm,
            down: &down,
            up: &up,
            inject: Some(&inject),
        };
        let stages = op.mix_stages_default(&streams).unwrap();
        let (post, mixed) = op.mix(&streams).unwrap();
        assert_eq!(stages.post.unwrap(), post.unwrap());
        assert_eq!(stages.mixed, mixed);
        assert_eq!(stages.low.len(), rank);
        assert_eq!(stages.normed.len(), heads * dim);
    }

    #[test]
    fn cuda_intrinsic_models_match_accurate_within_few_ulp() {
        for x in [0.01, 0.1, 1.0, 2.5, 10.0, 100.0, 1.0e4] {
            let approx = rsqrtf(x);
            let exact = 1.0 / x.sqrt();
            assert!(
                (approx - exact).abs() / exact < 1.0e-5,
                "rsqrtf({x}) = {approx} vs {exact}"
            );
        }
        for x in [-10.0, -3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0, 10.0, 30.0] {
            let approx = expf_fast(x);
            let exact = x.exp();
            assert!(
                (approx - exact).abs() / exact < 1.0e-5,
                "expf_fast({x}) = {approx} vs {exact}"
            );
            let approx_s = sigmoidf_(x);
            let exact_s = sigmoid(x);
            assert!(
                (approx_s - exact_s).abs() < 2.0e-6,
                "sigmoidf_({x}) = {approx_s} vs {exact_s}"
            );
        }
    }

    #[test]
    fn upstream_decode_stages_close_to_default() {
        let heads = 2usize;
        let dim = 4usize;
        let rank = 3usize;
        let norm: Vec<f32> = (0..heads * dim).map(|i| 1.0 + 0.01 * i as f32).collect();
        let down: Vec<f32> = (0..rank * heads * dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
            .collect();
        let up: Vec<f32> = (0..heads * dim * rank)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.2)
            .collect();
        let inject: Vec<f32> = (0..heads * heads * dim)
            .map(|i| ((i % 3) as f32 - 1.0) * 0.3)
            .collect();
        let streams: Vec<f32> = (0..heads * dim)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.25)
            .collect();
        let op = GatedResidual {
            heads,
            dim,
            rank,
            eps: 1e-6,
            norm: &norm,
            down: &down,
            up: &up,
            inject: Some(&inject),
        };
        let (_, mixed) = op.mix(&streams).unwrap();
        let decoded = op.upstream_decode_stages(&streams, None, None).unwrap();
        assert_eq!(decoded.dots.len(), (rank + heads) * heads);
        assert_eq!(decoded.t.len(), rank);
        assert!(decoded.mixed.iter().all(|v| v.is_finite()));
        assert!(decoded
            .mixed
            .iter()
            .zip(&mixed)
            .all(|(a, b)| (a - b).abs() < 1e-4));
        // Folded apply must move the effective streams and change the dots.
        let y: Vec<f32> = (0..dim).map(|i| 0.1 * i as f32).collect();
        let post_prev = vec![0.5, -0.25];
        let folded = op
            .upstream_decode_stages(&streams, Some(&y), Some(&post_prev))
            .unwrap();
        assert_ne!(folded.dots, decoded.dots);
        assert!(op.upstream_decode_stages(&streams, Some(&y), None).is_err());
        // The fold's `mixed` must agree with the default mix run on the
        // manually folded streams to within reduction-order noise:
        // both evaluate the same function of the folded streams. The
        // fold uses separate mul+add (matching `hc_apply`), not FMA:
        // the FMA variant regressed the integrated gate.
        let mut folded_streams = streams.clone();
        for (h, &ph) in post_prev.iter().enumerate() {
            for d in 0..dim {
                folded_streams[h * dim + d] += ph * y[d];
            }
        }
        let (_, folded_mixed) = op.mix(&folded_streams).unwrap();
        assert!(folded
            .mixed
            .iter()
            .zip(&folded_mixed)
            .all(|(a, b)| (a - b).abs() < 1e-4));
        assert!(folded
            .eff
            .iter()
            .zip(&folded_streams)
            .all(|(a, b)| *a == *b));
    }

    #[test]
    fn matches_pinned_upstream_reference() {
        let v: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/golden/qwen4_gated_residual.json"))
                .unwrap();
        let array = |name: &str| -> Vec<f32> {
            v[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        let (streams, norm, down, up, inject) = (
            array("streams"),
            array("norm"),
            array("down"),
            array("up"),
            array("inject"),
        );
        let op = GatedResidual {
            heads: 4,
            dim: 8,
            rank: 3,
            eps: 1e-5,
            norm: &norm,
            down: &down,
            up: &up,
            inject: Some(&inject),
        };
        let (post, mixed) = op.mix(&streams).unwrap();
        for (actual, expected) in [(post.unwrap(), array("post")), (mixed, array("mixed"))] {
            assert_eq!(actual.len(), expected.len());
            assert!(actual
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-6));
        }
        assert!(op.mix(&streams[..31]).is_err());
        let mut updated = streams.clone();
        assert!(apply(&mut updated, 8, &[1.0; 4], &[0.5; 8]).is_ok());
        assert!(updated
            .iter()
            .zip(streams)
            .all(|(a, b)| (*a - b - 0.5).abs() < 1e-6));
        assert!(apply(&mut updated, 8, &[1.0; 3], &[0.5; 8]).is_err());
    }
}
