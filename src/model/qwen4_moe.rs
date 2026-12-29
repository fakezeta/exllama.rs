//! Model-free Qwen4 MoE sublayer math for the parity pilot.
//!
//! Diagnostic reference for pinned upstream `BlockSparseMLP` (`router_type = "std"`,
//! `router_dtype = torch.float`) and the Qwen4 block assembly in
//! `exllamav3/architecture/qwen4_exp.py` at
//! `01194eba7a506a160ec9e05c8e172f2361a0b519`:
//!
//! - Router logits are computed in fp32 from the fp16 gate weight. The
//!   top-k selection runs on those logits (ties use upstream's warp-lane
//!   ordering); the routing weights are the softmax renormalized over the
//!   selected experts only, stored as fp16.
//! - Each gated expert computes `down(silu(gate(x)) * up(x))` with the
//!   gate/up projections and activation rounded to fp16. This approximates
//!   the upstream fp16 activation and is not bitwise equivalent to CUDA's
//!   half-precision exponential and intermediate operations.
//! - The shared expert's output is scaled by `sigmoid(shared_gate(x))`
//!   and added to the weighted routed sum.
//!
//! This module is fixture-only: it is not wired into dispatch. It exists
//! so the first routed/shared expert gate can be checked against pinned
//! upstream before any decoder integration.

use crate::exl3::{f32_to_half, half_to_f32};
use crate::tensor::Matrix;

/// Round an f32 to the nearest fp16 and back, approximating upstream's fp16
/// storage round-trip (not its complete half-precision arithmetic sequence).
pub(crate) fn round_f16(v: f32) -> f32 {
    half_to_f32(f32_to_half(v))
}

/// Router projection modeling pinned upstream `routing_gemv_rows_kernel`
/// (R = 1, RB = 1, VEC16) for the Qwen4 gate: the input is rounded to
/// fp16 first, then each expert row is accumulated by 4 warps of 32
/// threads striding over uint4 (8-element) chunks with an FMA chain,
/// reduced with `shfl_down` 16 -> 1 and combined in ascending warp
/// order. `gate` is the fp16-widened weight matrix (rows = experts).
pub(crate) fn routing_gemv_rows(x: &[f32], gate: &Matrix) -> Result<Vec<f32>, String> {
    static MARKER: std::sync::Once = std::sync::Once::new();
    MARKER.call_once(|| {
        eprintln!("router GEMV replay active (kernel-order accumulation)");
    });
    let k = gate.cols;
    if k == 0 || !k.is_multiple_of(8) || x.len() != k {
        return Err(format!(
            "routing_gemv_rows requires k a multiple of 8, got x={} k={k}",
            x.len()
        ));
    }
    let xh: Vec<f32> = x.iter().map(|&v| round_f16(v)).collect();
    let k8 = k / 8;
    let mut out = vec![0.0f32; gate.rows];
    for e in 0..gate.rows {
        let w = &gate.data[e * k..(e + 1) * k];
        // Per-thread partials: thread t handles chunks t, t+128, ...
        let mut partials = vec![0.0f32; 128];
        for (t, partial) in partials.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let mut j = t;
            while j < k8 {
                for d in 0..8 {
                    sum = xh[j * 8 + d].mul_add(w[j * 8 + d], sum);
                }
                j += 128;
            }
            *partial = sum;
        }
        // Warp reduction: shfl_down 16, 8, 4, 2, 1 within each warp.
        let mut warp_sums = [0.0f32; 4];
        for warp in 0..4 {
            let mut lanes: [f32; 32] = std::array::from_fn(|l| partials[warp * 32 + l]);
            for offset in [16, 8, 4, 2, 1] {
                for l in 0..32 - offset {
                    lanes[l] += lanes[l + offset];
                }
            }
            warp_sums[warp] = lanes[0];
        }
        // Ascending warp combine.
        let mut s = warp_sums[0];
        for warp_sum in &warp_sums[1..] {
            s += *warp_sum;
        }
        out[e] = s;
    }
    Ok(out)
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Select the top-`k` experts for one router-logit row.
///
/// Returns expert indices in descending logit order. Equal logits resolve
/// by lowest CUDA warp lane (`index % 32`), then lowest index within a lane,
/// as in upstream's `warp_topk_shared`. The routing weights are softmax over the
/// selected experts only, each rounded to fp16 like upstream's
/// `routing_weights` buffer.
pub(crate) fn route(logits: &[f32], k: usize) -> Result<(Vec<usize>, Vec<f32>), String> {
    if k == 0 || k > logits.len() {
        return Err(format!("invalid top-k {k} for {} experts", logits.len()));
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err("non-finite router logit".into());
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then((a % 32).cmp(&(b % 32)))
            .then(a.cmp(&b))
    });
    order.truncate(k);
    let max = order
        .iter()
        .map(|&i| logits[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = order.iter().map(|&i| (logits[i] - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let weights = exps.into_iter().map(|e| round_f16(e / sum)).collect();
    Ok((order, weights))
}

/// Apply a row-major `out x in` weight matrix to one input row.
#[allow(dead_code)] // Fixture-only helper; production uses QuantLinear paths.
pub(crate) fn apply(w: &Matrix, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), w.cols, "linear input width mismatch");
    w.data
        .chunks_exact(w.cols)
        .map(|row| crate::tensor::dot(row, x))
        .collect()
}

/// Gated activation with the fp16 intermediate round-trip upstream uses
/// (`silu(gate) * up`, both projections and the result in fp16).
pub(crate) fn gated_activation(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len(), "gate/up width mismatch");
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| round_f16(silu(round_f16(g)) * round_f16(u)))
        .collect()
}

/// One gated expert: `down(silu(gate(x)) * up(x))`, output in fp32.
#[allow(dead_code)] // Fixture-only helper; production uses QuantLinear paths.
pub(crate) fn expert_forward(gate: &Matrix, up: &Matrix, down: &Matrix, x: &[f32]) -> Vec<f32> {
    let g = apply(gate, x);
    let u = apply(up, x);
    let a = gated_activation(&g, &u);
    apply(down, &a)
}

/// Gated shared-expert contribution: `sigmoid(shared_gate(x)) *
/// shared_expert(x)`, where `shared_gate` is a single-row weight.
#[allow(dead_code)] // Fixture-only helper; production uses QuantLinear paths.
pub(crate) fn shared_contribution(
    gate_w: &Matrix,
    gate: &Matrix,
    up: &Matrix,
    down: &Matrix,
    x: &[f32],
) -> (f32, Vec<f32>) {
    assert_eq!(gate_w.rows, 1, "shared gate must have one row");
    let z = crate::tensor::dot(&gate_w.data, x);
    let out = expert_forward(gate, up, down, x);
    let s = sigmoid(z);
    (z, out.into_iter().map(|v| v * s).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_gemv_rows_matches_naive_dot_within_accumulation_noise() {
        // Synthetic gate: 4 experts x 64 dims. The kernel-order replay
        // must agree with a naive fp16-rounded dot to accumulation-order
        // noise only, and reject non-multiple-of-8 widths.
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f32) / (1u32 << 31) as f32 - 1.0
        };
        let (rows, cols) = (4usize, 64usize);
        let gate = Matrix {
            rows,
            cols,
            data: (0..rows * cols).map(|_| round_f16(next() * 2.0)).collect(),
        };
        let x: Vec<f32> = (0..cols).map(|_| next()).collect();
        let got = routing_gemv_rows(&x, &gate).unwrap();
        let xh: Vec<f32> = x.iter().map(|&v| round_f16(v)).collect();
        for (e, g) in got.iter().enumerate() {
            let mut naive = 0.0f32;
            for j in 0..cols {
                naive = xh[j].mul_add(gate.data[e * cols + j], naive);
            }
            assert!(
                (g - naive).abs() < 1e-4,
                "expert {e}: kernel-order {g} vs naive {naive}"
            );
        }
        let bad = Matrix {
            rows: 1,
            cols: 63,
            data: vec![0.0; 63],
        };
        assert!(routing_gemv_rows(&vec![0.0; 63], &bad).is_err());
    }

    #[test]
    fn route_selects_topk_descending_with_warp_lane_ties() {
        let (sel, w) = route(&[1.0, 3.0, 3.0, 0.0, 2.0], 3).unwrap();
        assert_eq!(sel, vec![1, 2, 4]);
        // Renormalized softmax over the selected logits only.
        let denom = 3f32.exp() + 3f32.exp() + 2f32.exp();
        assert!((w[0] - round_f16(3f32.exp() / denom)).abs() < 1e-6);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-3);
    }

    #[test]
    fn route_ties_follow_upstream_warp_lane_order() {
        let mut logits = vec![0.0; 65];
        logits[1] = 2.0;
        logits[32] = 2.0;
        logits[64] = 2.0;
        assert_eq!(route(&logits, 3).unwrap().0, vec![32, 64, 1]);
    }

    #[test]
    fn route_rejects_bad_k() {
        assert!(route(&[1.0, 2.0], 0).is_err());
        assert!(route(&[1.0, 2.0], 3).is_err());
        assert!(route(&[f32::NAN, 1.0], 1).is_err());
    }

    #[test]
    fn gated_activation_rounds_through_fp16() {
        // silu(1) * 2 in fp16 arithmetic.
        let a = gated_activation(&[1.0], &[2.0]);
        assert_eq!(a.len(), 1);
        assert!((a[0] - round_f16(silu(1.0) * 2.0)).abs() < 1e-6);
    }

    #[test]
    fn shared_contribution_applies_sigmoid_gate() {
        let identity = Matrix::from_vec(1, 1, vec![1.0]);
        let zero_gate = Matrix::from_vec(1, 1, vec![0.0]);
        let (logit, output) =
            shared_contribution(&zero_gate, &identity, &identity, &identity, &[1.0]);
        assert_eq!(logit, 0.0);
        assert!((output[0] - 0.5 * round_f16(silu(1.0))).abs() < 1e-6);
    }

    #[test]
    fn expert_forward_matches_hand_computed_swiglu() {
        // gate = identity, up = identity, down = identity: out = silu(x) * x.
        let ident = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
        let out = expert_forward(&ident, &ident, &ident, &[1.0, -1.0]);
        assert!((out[0] - round_f16(silu(1.0) * 1.0)).abs() < 1e-6);
        assert!((out[1] - round_f16(-silu(-1.0))).abs() < 1e-6);
    }
}
