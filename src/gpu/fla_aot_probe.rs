//! Real-device coverage for the checked-in FLA AOT stages.
use super::fla::{self, HEAD_DIM as D, KEY_HEADS, TILE};
use candle_core::{Device, Tensor};
use half::bf16;

#[test]
fn fla_layout_selection_rejects_uncompiled_shapes() {
    for heads in [16, 32, 48, 64] {
        assert!(fla::bundle_for_layout((16, heads, D, D)).is_some());
    }
    for dims in [
        (8, 16, D, D),
        (16, 24, D, D),
        (16, 32, 64, D),
        (16, 32, D, 64),
    ] {
        assert!(fla::bundle_for_layout(dims).is_none());
    }
}

/// Independent f64 forward substitution on each tile, using the quantized
/// keys and already accumulated log2 gates that the solver receives.
fn reference(keys: &[bf16], g: &[f32], beta: &[bf16], tokens: usize, heads: usize) -> Vec<f64> {
    let mut result = vec![0.0; tokens * heads * TILE];
    for first in (0..tokens).step_by(TILE) {
        let rows = (tokens - first).min(TILE);
        for h in 0..heads {
            let kh = h / (heads / KEY_HEADS);
            let key = |i| {
                let offset = ((first + i) * KEY_HEADS + kh) * D;
                &keys[offset..offset + D]
            };
            let row = |i| (first + i) * heads + h;
            for i in 0..rows {
                let mut lower = [0.0; TILE];
                for (j, weight) in lower[..i].iter_mut().enumerate() {
                    let dot: f64 = key(i)
                        .iter()
                        .zip(key(j))
                        .map(|(x, y)| f64::from(x.to_f32()) * f64::from(y.to_f32()))
                        .sum();
                    let decay = (f64::from(g[row(i)]) - f64::from(g[row(j)])).exp2();
                    *weight = f64::from(beta[row(i)].to_f32()) * decay * dot;
                }
                result[row(i) * TILE + i] = 1.0;
                for j in 0..i {
                    result[row(i) * TILE + j] = -(j..i)
                        .map(|p| lower[p] * result[row(p) * TILE + j])
                        .sum::<f64>();
                }
            }
        }
    }
    result
}

#[test]
#[ignore = "requires an SM80+ CUDA device and a driver supporting PTX 8.6"]
fn cuda_fla_aot_kkt_matches_triangular_reference() {
    // Use one device for every bundle to also exercise the module cache keys.
    let dev = Device::new_cuda(0).unwrap();
    for heads in [32, 16, 48, 64] {
        check_solver(&dev, heads);
    }
}

fn check_solver(dev: &Device, heads: usize) {
    let bundle = fla::bundle_for_layout((KEY_HEADS, heads, D, D)).unwrap();
    for tokens in [1, 97] {
        let keys: Vec<bf16> = (0..tokens * KEY_HEADS * D)
            .map(|i| bf16::from_f32(((i * 43 + i / D * 7) % 97) as f32 / 560.0 - 0.085))
            .collect();
        let g: Vec<f32> = (0..tokens * heads)
            .map(|i| -((i / heads % TILE + 1) as f32) * (0.03 + (i % heads) as f32 * 0.002))
            .collect();
        let beta: Vec<bf16> = (0..tokens * heads)
            .map(|i| bf16::from_f32(0.3 + (i % 31) as f32 * 0.015))
            .collect();
        let expected = reference(&keys, &g, &beta, tokens, heads);
        let k = Tensor::from_vec(keys, (tokens, KEY_HEADS, D), dev).unwrap();
        let g = Tensor::from_vec(g, (tokens, heads), dev).unwrap();
        let beta = Tensor::from_vec(beta, (tokens, heads), dev).unwrap();
        let actual = fla::solve_for_test(bundle, &k, &g, &beta)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<bf16>()
            .unwrap();
        assert_eq!(actual.len(), expected.len());
        for (i, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
            let actual = f64::from(actual.to_f32());
            let tolerance = 0.00015 + 0.006 * expected.abs();
            assert!(
                (actual - expected).abs() <= tolerance,
                "HV={heads}, T={tokens}, element {i}: got {actual}, expected {expected}"
            );
        }
    }
}

fn assert_close(got: &Tensor, want: &Tensor, label: &str) {
    let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let want = want.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(got.len(), want.len());
    let (mut sq_err, mut sq_want, mut max_err) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in got.into_iter().zip(want) {
        let e = f64::from(x) - f64::from(y);
        sq_err += e * e;
        sq_want += f64::from(y).powi(2);
        max_err = max_err.max(e.abs());
    }
    let rel = (sq_err / sq_want).sqrt();
    eprintln!("{label}: relative RMSE={rel:.6}, max abs={max_err:.6}");
    // The FLA stages use BF16 for the token and intermediate state tiles,
    // whereas the per-token reference does all arithmetic in FP32.
    assert!(
        rel < 0.02 && max_err < 0.008,
        "{label}: relative RMSE={rel}, max abs={max_err}"
    );
}

#[test]
#[ignore = "requires an SM80+ CUDA device and a driver supporting PTX 8.6"]
fn cuda_fla_prefill_scan_and_decode_follow_recurrence() {
    let dev = Device::new_cuda(0).unwrap();
    for heads in [32, 16, 48, 64] {
        eprintln!("FLA scan: {KEY_HEADS} key / {heads} value heads");
        check_scan(&dev, heads);
    }
}

fn check_scan(dev: &Device, heads: usize) {
    let bundle = fla::bundle_for_layout((KEY_HEADS, heads, D, D)).unwrap();
    let n = 137;
    fn signal(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 16) as f32 - 32768.) / 65536.
            })
            .collect()
    }
    let data =
        |width, seed| Tensor::from_vec(signal((n + 1) * width, seed), (n + 1, width), dev).unwrap();
    let q = data(KEY_HEADS * D, 1);
    let k = data(KEY_HEADS * D, 2);
    let v = data(heads * D, 3);
    let g = data(heads, 4).affine(0.04, -0.035).unwrap();
    let beta = data(heads, 5).affine(0.6, 0.5).unwrap();
    let initial = Tensor::from_vec(signal(heads * D * D, 6), (heads, D, D), dev)
        .unwrap()
        .affine(0.02, 0.)
        .unwrap();
    let step = |state: &Tensor, i| {
        super::deltanet_step_all(
            state,
            &q.get(i).unwrap(),
            &k.get(i).unwrap(),
            &v.get(i).unwrap(),
            &g.get(i).unwrap(),
            &beta.get(i).unwrap(),
            KEY_HEADS,
            heads,
            D,
            D,
        )
        .unwrap()
    };
    let mut expected = Vec::new();
    let mut current = initial.clone();
    for i in 0..n {
        let (next, out) = step(&current, i);
        expected.push(out.reshape((1, heads, D)).unwrap());
        current = next;
    }
    let expected = Tensor::cat(&expected, 0).unwrap();
    let (next_expected, decode_expected) = step(&current, n);
    let block = |start, len, state| {
        fla::prefill(
            bundle,
            &q.narrow(0, start, len).unwrap(),
            &k.narrow(0, start, len).unwrap(),
            &v.narrow(0, start, len).unwrap(),
            &g.narrow(0, start, len).unwrap(),
            &beta.narrow(0, start, len).unwrap(),
            state,
        )
        .unwrap()
    };
    let (out, final_state) = block(0, n, &initial);
    // The server normally uses 32-token chunks; exercise that partial-tile
    // shape too. Replaying a scan must not depend on scratch allocation reuse.
    for len in [32, n] {
        let flat = |x: &Tensor| x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let (first_o, first_state) = block(0, len, &initial);
        let (o_bits, state_bits) = (flat(&first_o), flat(&first_state));
        for _ in 0..8 {
            let (o, state) = block(0, len, &initial);
            assert!(flat(&o) == o_bits, "unstable FLA outputs at {len} rows");
            assert!(
                flat(&state) == state_bits,
                "unstable FLA state at {len} rows"
            );
        }
    }
    assert_close(&out, &expected, "full prefill outputs");
    assert_close(&final_state, &current, "full prefill state");
    let (left, carry) = block(0, 73, &initial);
    let (right, split_state) = block(73, n - 73, &carry);
    assert_close(
        &Tensor::cat(&[left, right], 0).unwrap(),
        &expected,
        "split prefill outputs",
    );
    assert_close(&split_state, &current, "split prefill state");
    let (next, decode) = step(&split_state, n);
    assert_close(&decode, &decode_expected, "first decode output");
    assert_close(&next, &next_expected, "first decode state");
}
