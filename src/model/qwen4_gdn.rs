//! Test-only scalar GDN foundation; not a decoder or an upstream parity claim.
//! See tests/golden/qwen4_gdn_README.md for the pinned source mapping.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // F32 variant exercised by the diagnostic fixtures.
pub(crate) enum RecurrentDtype {
    F32,
    F16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Geometry {
    slots: usize,
    key_heads: usize,
    value_heads: usize,
    key_dim: usize,
    value_dim: usize,
    kernel: usize,
    channels: usize,
    state_len: usize,
    conv_len: usize,
}

impl Geometry {
    pub(crate) fn new(
        slots: usize,
        key_heads: usize,
        value_heads: usize,
        key_dim: usize,
        value_dim: usize,
        kernel: usize,
        history: usize,
    ) -> Result<Self, String> {
        if history != 0 {
            return Err("speculative history is unsupported".into());
        }
        if [slots, key_heads, value_heads, key_dim, value_dim, kernel].contains(&0)
            || !value_heads.is_multiple_of(key_heads)
        {
            return Err("invalid GDN geometry".into());
        }
        let overflow = || "GDN geometry overflow".to_string();
        let channels = key_heads
            .checked_mul(key_dim)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| {
                value_heads
                    .checked_mul(value_dim)
                    .and_then(|v| n.checked_add(v))
            })
            .ok_or_else(overflow)?;
        let state_len = value_heads
            .checked_mul(key_dim)
            .and_then(|n| n.checked_mul(value_dim))
            .ok_or_else(overflow)?;
        let conv_len = channels.checked_mul(kernel).ok_or_else(overflow)?;
        slots
            .checked_mul(2)
            .and_then(|n| n.checked_mul(state_len))
            .ok_or_else(overflow)?;
        slots.checked_mul(conv_len).ok_or_else(overflow)?;
        Ok(Self {
            slots,
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            kernel,
            channels,
            state_len,
            conv_len,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
#[allow(dead_code)] // Used by the diagnostic fixtures.
struct Snapshot {
    geometry: Geometry,
    dtype: RecurrentDtype,
    conv_bf16: Vec<u16>,
    recurrent: Vec<f32>,
}

#[derive(Clone)]
pub(crate) struct State {
    pub(crate) geometry: Geometry,
    pub(crate) dtype: RecurrentDtype,
    pub(crate) conv_bf16: Vec<u16>,
    pub(crate) recurrent: Vec<f32>,
}

pub(crate) fn bf16_to_f32(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

pub(crate) fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

fn zeroed<T: Default + Clone>(len: usize) -> Result<Vec<T>, String> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(len)
        .map_err(|_| "GDN allocation failed".to_string())?;
    result.resize(len, T::default());
    Ok(result)
}

#[allow(dead_code)] // Snapshot/restore/reset/conv_step serve the diagnostic fixtures.
impl State {
    pub(crate) fn new(geometry: Geometry, dtype: RecurrentDtype) -> Result<Self, String> {
        Ok(Self {
            geometry,
            dtype,
            conv_bf16: zeroed(geometry.slots * geometry.conv_len)?,
            recurrent: zeroed(2 * geometry.slots * geometry.state_len)?,
        })
    }
    fn row(&self, slot: usize, parity: usize) -> Result<usize, String> {
        if slot >= self.geometry.slots || parity >= 2 {
            return Err("invalid GDN slot or parity".into());
        }
        Ok((2 * slot + parity) * self.geometry.state_len)
    }
    fn snapshot(&self, slot: usize, parity: usize) -> Result<Snapshot, String> {
        let row = self.row(slot, parity)?;
        let c = slot * self.geometry.conv_len;
        Ok(Snapshot {
            geometry: self.geometry,
            dtype: self.dtype,
            conv_bf16: self.conv_bf16[c..c + self.geometry.conv_len].to_vec(),
            recurrent: self.recurrent[row..row + self.geometry.state_len].to_vec(),
        })
    }
    #[cfg(test)]
    fn restore(&mut self, slot: usize, parity: usize, snapshot: &Snapshot) -> Result<(), String> {
        let row = self.row(slot, parity)?;
        if snapshot.geometry != self.geometry
            || snapshot.dtype != self.dtype
            || snapshot.conv_bf16.len() != self.geometry.conv_len
            || snapshot.recurrent.len() != self.geometry.state_len
        {
            return Err("incompatible GDN snapshot".into());
        }
        if self.dtype == RecurrentDtype::F16
            && snapshot.recurrent.iter().any(|&value| {
                !value.is_finite()
                    || crate::exl3::half_to_f32(crate::exl3::diagnostic_f32_to_half(value))
                        .to_bits()
                        != value.to_bits()
            })
        {
            return Err("snapshot contains non-representable FP16 state".into());
        }
        let c = slot * self.geometry.conv_len;
        self.conv_bf16[c..c + self.geometry.conv_len].copy_from_slice(&snapshot.conv_bf16);
        self.recurrent[row..row + self.geometry.state_len].copy_from_slice(&snapshot.recurrent);
        Ok(())
    }
    fn reset(&mut self, slot: usize) -> Result<(), String> {
        let row = self.row(slot, 0)?;
        let c = slot * self.geometry.conv_len;
        self.conv_bf16[c..c + self.geometry.conv_len].fill(0);
        self.recurrent[row..row + 2 * self.geometry.state_len].fill(0.0);
        Ok(())
    }
    /// One BF16 causal convolution step, preserving the upstream K-wide
    /// history. Input and weights are already rounded to BF16. Returns the
    /// BF16 SiLU output; no projection, batching or speculative history.
    fn conv_step(
        &mut self,
        slot: usize,
        input: &[u16],
        weights: &[u16],
        bias: Option<&[u16]>,
    ) -> Result<Vec<u16>, String> {
        let geo = self.geometry;
        if slot >= geo.slots
            || input.len() != geo.channels
            || weights.len() != geo.conv_len
            || bias.is_some_and(|b| b.len() != geo.channels)
        {
            return Err("invalid GDN convolution geometry".into());
        }
        let mut output = vec![0u16; geo.channels];
        for channel in 0..geo.channels {
            let start = slot * geo.conv_len + channel * geo.kernel;
            let history = &mut self.conv_bf16[start..start + geo.kernel];
            history.rotate_left(1);
            history[geo.kernel - 1] = input[channel];
            let mut value = bias.map_or(0.0, |b| bf16_to_f32(b[channel]));
            for i in 0..geo.kernel {
                value = bf16_to_f32(weights[channel * geo.kernel + i])
                    .mul_add(bf16_to_f32(history[i]), value);
            }
            output[channel] = f32_to_bf16(value / (1.0 + (-value).exp()));
        }
        Ok(output)
    }

    // Standalone single-token pass used by the component fixtures.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(
        &mut self,
        slot: usize,
        parity: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        g: &[f32],
        beta: &[f32],
    ) -> Result<Vec<f32>, String> {
        let output = self.step_unstored(slot, parity, q, k, v, g, beta)?;
        self.finish_pass(slot, parity)?;
        Ok(output)
    }

    // Inputs are post-convolution and the output is uncast FP32. Keep
    // recurrence in FP32 across the pass, even with an FP16 storage cache.
    #[allow(clippy::too_many_arguments)] // Mirrors the independent upstream tensor inputs.
    pub(crate) fn step_unstored(
        &mut self,
        slot: usize,
        parity: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        g: &[f32],
        beta: &[f32],
    ) -> Result<Vec<f32>, String> {
        let row = self.row(slot, parity)?;
        let geo = self.geometry;
        if q.len() != geo.key_heads * geo.key_dim
            || k.len() != q.len()
            || v.len() != geo.value_heads * geo.value_dim
            || g.len() != geo.value_heads
            || beta.len() != geo.value_heads
        {
            return Err("invalid GDN step input length".into());
        }
        let mut output = vec![0.0; v.len()];
        for h in 0..geo.value_heads {
            let kh = h / (geo.value_heads / geo.key_heads);
            let qs = &q[kh * geo.key_dim..(kh + 1) * geo.key_dim];
            let ks = &k[kh * geo.key_dim..(kh + 1) * geo.key_dim];
            let qnorm =
                (qs.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt() * (geo.key_dim as f32).sqrt();
            let knorm = (ks.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            let base = row + h * geo.key_dim * geo.value_dim;
            for j in 0..geo.value_dim {
                let mut memory = 0.0;
                for (i, &key) in ks.iter().enumerate() {
                    let idx = base + i * geo.value_dim + j;
                    self.recurrent[idx] *= g[h].exp();
                    memory += self.recurrent[idx] * key / knorm;
                }
                let delta = (v[h * geo.value_dim + j] - memory) * beta[h];
                for i in 0..geo.key_dim {
                    let idx = base + i * geo.value_dim + j;
                    self.recurrent[idx] += ks[i] / knorm * delta;
                    output[h * geo.value_dim + j] += self.recurrent[idx] * qs[i] / qnorm;
                }
            }
        }
        Ok(output)
    }

    /// Scalar diagnostic for the 128x128 scan in pinned MIT-licensed
    /// ExLlamaV3 `gdn.cu::scan_body_128`. Match the four K-slices and the
    /// point at which decay and output scale are applied. Host rsqrt/exp
    /// do not emulate the CUDA intrinsics.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_scan128_unstored(
        &mut self,
        slot: usize,
        parity: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        g: &[f32],
        beta: &[f32],
    ) -> Result<Vec<f32>, String> {
        const D: usize = 128;
        const S: usize = 32;
        let geo = self.geometry;
        let row = self.row(slot, parity)?;
        if geo.key_dim != D
            || geo.value_dim != D
            || q.len() != geo.key_heads * D
            || k.len() != q.len()
            || v.len() != geo.value_heads * D
            || g.len() != geo.value_heads
            || beta.len() != geo.value_heads
        {
            return Err("invalid GDN scan128 geometry".into());
        }
        fn reduce<const N: usize>(mut lanes: [f32; N]) -> f32 {
            let mut width = N / 2;
            while width != 0 {
                for i in 0..width {
                    lanes[i] += lanes[i + width];
                }
                width /= 2;
            }
            lanes[0]
        }
        let normalize = |x: &[f32]| {
            let partial: [f32; D / S] = std::array::from_fn(|s| {
                reduce::<S>(std::array::from_fn(|i| {
                    let a = x[s * S + i];
                    a * a
                }))
            });
            let scale = (reduce(partial) + 1e-6).sqrt().recip();
            std::array::from_fn::<_, D, _>(|i| x[i] * scale)
        };
        let mut output = vec![0.0; v.len()];
        for (h, out) in output.as_chunks_mut::<D>().0.iter_mut().enumerate() {
            let kh = h / (geo.value_heads / geo.key_heads);
            let q = normalize(&q[kh * D..(kh + 1) * D]);
            let k = normalize(&k[kh * D..(kh + 1) * D]);
            let decay = g[h].exp();
            let base = row + h * D * D;
            for (j, out) in out.iter_mut().enumerate() {
                let mut memory = 0.0;
                for (s, keys) in k.as_chunks::<S>().0.iter().enumerate() {
                    let mut partial = 0.0;
                    for (i, &key) in keys.iter().enumerate() {
                        partial = key.mul_add(self.recurrent[base + (s * S + i) * D + j], partial);
                    }
                    memory += partial;
                }
                let delta = memory.mul_add(-decay, v[h * D + j]);
                let mut total = 0.0;
                for (s, (keys, queries)) in k
                    .as_chunks::<S>()
                    .0
                    .iter()
                    .zip(q.as_chunks::<S>().0)
                    .enumerate()
                {
                    let mut partial = 0.0;
                    for (i, (&key, &query)) in keys.iter().zip(queries).enumerate() {
                        let st = &mut self.recurrent[base + (s * S + i) * D + j];
                        *st = st.mul_add(decay, (key * delta) * beta[h]);
                        partial = query.mul_add(*st, partial);
                    }
                    total += partial;
                }
                *out = total * (D as f32).sqrt().recip();
            }
        }
        Ok(output)
    }

    /// Mirror `state_st` in pinned upstream gdn.cu: FP16 storage rounds
    /// once per forward pass, not once per token. Output is computed first.
    pub(crate) fn finish_pass(&mut self, slot: usize, parity: usize) -> Result<(), String> {
        let row = self.row(slot, parity)?;
        if self.dtype == RecurrentDtype::F16 {
            for value in &mut self.recurrent[row..row + self.geometry.state_len] {
                *value = super::qwen4_moe::round_f16(*value);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan128_matches_scalar_recurrence_with_carried_state() {
        let geo = Geometry::new(1, 1, 2, 128, 128, 2, 0).unwrap();
        let mut scalar = State::new(geo, RecurrentDtype::F32).unwrap();
        let mut split = scalar.clone();
        for step in 0..3 {
            let q: Vec<f32> = (0..128)
                .map(|i| ((i + step) % 17) as f32 * 0.03125 - 0.25)
                .collect();
            let k: Vec<f32> = (0..128)
                .map(|i| ((i + 2 * step) % 13) as f32 * 0.0625 - 0.375)
                .collect();
            let v: Vec<f32> = (0..256)
                .map(|i| ((i + 3 * step) % 19) as f32 * 0.015625 - 0.125)
                .collect();
            let old = scalar
                .step_unstored(0, 0, &q, &k, &v, &[-0.1, -0.5], &[0.5, 0.625])
                .unwrap();
            let new = split
                .step_scan128_unstored(0, 0, &q, &k, &v, &[-0.1, -0.5], &[0.5, 0.625])
                .unwrap();
            assert!(old.iter().zip(new).all(|(a, b)| (a - b).abs() < 1e-6));
            assert!(scalar
                .recurrent
                .iter()
                .zip(&split.recurrent)
                .all(|(a, b)| (a - b).abs() < 1e-6));
        }
        assert!(split
            .step_scan128_unstored(0, 0, &[], &[], &[], &[], &[])
            .is_err());
    }

    #[test]
    fn fp16_storage_rounds_once_per_pass_not_once_per_token() {
        let geo = Geometry::new(1, 1, 1, 1, 1, 1, 0).unwrap();
        let mut batched = State::new(geo, RecurrentDtype::F16).unwrap();
        let mut fp32 = State::new(geo, RecurrentDtype::F32).unwrap();
        let mut singleton = batched.clone();
        let mut saw_rounding_difference = false;
        for v in [1.0003, 0.0007, 0.12345] {
            let run = |state: &mut State| {
                state
                    .step_unstored(0, 0, &[1.0], &[1.0], &[v], &[-0.1], &[0.5])
                    .unwrap()
            };
            let out = run(&mut batched);
            assert_eq!(out, run(&mut fp32));
            saw_rounding_difference |= out
                != singleton
                    .step(0, 0, &[1.0], &[1.0], &[v], &[-0.1], &[0.5])
                    .unwrap();
        }
        assert!(saw_rounding_difference);
        assert_eq!(batched.recurrent, fp32.recurrent);
        batched.finish_pass(0, 0).unwrap();
        assert_eq!(
            batched.recurrent[0],
            crate::model::qwen4_moe::round_f16(fp32.recurrent[0])
        );
    }

    #[test]
    fn bf16_rounding_handles_ties_and_special_values() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7f80);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }

    #[test]
    fn convolution_no_bias_slots_and_rejection_are_isolated() {
        let geo = Geometry::new(2, 1, 1, 1, 1, 2, 0).unwrap();
        let mut state = State::new(geo, RecurrentDtype::F32).unwrap();
        let input: Vec<u16> = [1.0, 2.0, 3.0].into_iter().map(f32_to_bf16).collect();
        let weights = vec![f32_to_bf16(1.0); geo.conv_len];
        let untouched = state.snapshot(0, 0).unwrap();
        let output = state.conv_step(1, &input, &weights, None).unwrap();
        for (i, &v) in [1.0f32, 2.0, 3.0].iter().enumerate() {
            assert_eq!(output[i], f32_to_bf16(v / (1.0 + (-v).exp())));
        }
        assert_eq!(state.snapshot(0, 0).unwrap(), untouched);
        let before = state.snapshot(1, 0).unwrap();
        assert!(state.conv_step(2, &input, &weights, None).is_err());
        assert!(state
            .conv_step(1, &input, &weights[..weights.len() - 1], None)
            .is_err());
        assert!(state.conv_step(1, &input, &weights, Some(&[0])).is_err());
        assert_eq!(state.snapshot(1, 0).unwrap(), before);
        assert_eq!(state.snapshot(0, 0).unwrap(), untouched);
    }

    #[test]
    fn convolution_matches_pinned_upstream_cuda_fixture() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/golden/qwen4_gdn_cuda_conv.json"))
                .unwrap();
        assert_eq!(fixture["schema"], "qwen4-gdn-cuda-conv-v1");
        for name in ["input", "state", "weights", "bias", "output"] {
            assert_eq!(
                fixture["dtypes"][name], "bfloat16",
                "unexpected {name} dtype"
            );
        }
        assert_eq!(
            fixture["upstream_revision"],
            "01194eba7a506a160ec9e05c8e172f2361a0b519"
        );
        let bits = |v: &serde_json::Value| -> Vec<u16> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| f32_to_bf16(x.as_f64().unwrap() as f32))
                .collect()
        };
        let geo = Geometry::new(1, 1, 2, 32, 16, 4, 0).unwrap();
        assert_eq!(geo.channels, fixture["channels"].as_u64().unwrap() as usize);
        assert_eq!(geo.kernel, fixture["kernel"].as_u64().unwrap() as usize);
        let mut state = State::new(geo, RecurrentDtype::F32).unwrap();
        state.conv_bf16 = bits(&fixture["initial_state"]);
        assert_eq!(state.conv_bf16.len(), geo.conv_len);
        let weights = bits(&fixture["weights"]);
        let bias = bits(&fixture["bias"]);
        let steps = fixture["steps"].as_array().unwrap();
        assert_eq!(steps.len(), 2);
        let mut snapshot = None;
        let mut max_error = 0.0f32;
        for (index, step) in steps.iter().enumerate() {
            let output = state
                .conv_step(0, &bits(&step["input"]), &weights, Some(&bias))
                .unwrap();
            let expected = bits(&step["output"]);
            let expected_state: Vec<u16> = step["state_bits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i16 as u16)
                .collect();
            assert_eq!(state.conv_bf16, expected_state, "step {index}: BF16 state");
            assert_eq!(output.len(), expected.len());
            for (&actual, &reference) in output.iter().zip(&expected) {
                let a = bf16_to_f32(actual);
                let b = bf16_to_f32(reference);
                assert!(a.is_finite() && b.is_finite());
                max_error = max_error.max((a - b).abs());
                assert!(
                    (a - b).abs() <= 0.004 + 0.01 * b.abs(),
                    "step {index}: output {a} vs {b}"
                );
            }
            if index == 0 {
                snapshot = Some(state.snapshot(0, 0).unwrap());
            }
        }
        eprintln!(
            "Qwen4 scalar BF16 convolution vs upstream CUDA: max_output_error={max_error:.9}"
        );
        let final_state = state.snapshot(0, 0).unwrap();
        state.restore(0, 0, &snapshot.unwrap()).unwrap();
        state
            .conv_step(0, &bits(&steps[1]["input"]), &weights, Some(&bias))
            .unwrap();
        assert_eq!(state.snapshot(0, 0).unwrap(), final_state);
        let before_invalid = state.snapshot(0, 0).unwrap();
        assert!(state.conv_step(0, &[], &weights, Some(&bias)).is_err());
        assert_eq!(state.snapshot(0, 0).unwrap(), before_invalid);
        state.reset(0).unwrap();
        assert!(state.conv_bf16.iter().all(|&b| b == 0));
    }

    fn check_recurrence_fixture(text: &str, dtype: RecurrentDtype, schema: &str, state_rtol: f32) {
        let fixture: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(fixture["schema"], schema);
        assert_eq!(
            fixture["dtypes"]["state"],
            if dtype == RecurrentDtype::F32 {
                "float32"
            } else {
                "float16"
            }
        );
        assert_eq!(
            fixture["upstream_revision"],
            "01194eba7a506a160ec9e05c8e172f2361a0b519"
        );
        let values = |v: &serde_json::Value| -> Vec<f32> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };
        let geo = Geometry::new(1, 1, 2, 32, 16, 3, 0).unwrap();
        let mut state = State::new(geo, dtype).unwrap();
        let initial = values(&fixture["initial_state"]);
        assert_eq!(initial.len(), geo.state_len);
        state.recurrent[..geo.state_len].copy_from_slice(&initial);
        let steps = fixture["steps"].as_array().unwrap();
        assert_eq!(steps.len(), 2);
        let mut saved = None;
        let mut max_output_error = 0.0f32;
        let mut max_state_error = 0.0f32;
        for (index, step) in steps.iter().enumerate() {
            let out = state
                .step(
                    0,
                    0,
                    &values(&step["q"]),
                    &values(&step["k"]),
                    &values(&step["v"]),
                    &values(&step["g"]),
                    &values(&step["beta"]),
                )
                .unwrap();
            let expected_out = values(&step["output"]);
            let expected_state = values(&step["state"]);
            assert_eq!(out.len(), expected_out.len());
            assert_eq!(geo.state_len, expected_state.len());
            for (actual, reference) in out.iter().zip(&expected_out) {
                max_output_error = max_output_error.max((actual - reference).abs());
                assert!(actual.is_finite() && reference.is_finite());
                assert!(
                    (actual - reference).abs() <= 0.003 + 0.01 * reference.abs(),
                    "step {index}: output {actual} vs {reference}"
                );
            }
            for (actual, reference) in state.recurrent[..geo.state_len].iter().zip(&expected_state)
            {
                max_state_error = max_state_error.max((actual - reference).abs());
                assert!(actual.is_finite() && reference.is_finite());
                assert!(
                    (actual - reference).abs() <= 0.0001 + state_rtol * reference.abs(),
                    "step {index}: state {actual} vs {reference}"
                );
            }
            if index == 0 {
                saved = Some(state.snapshot(0, 0).unwrap());
            }
        }
        eprintln!("Qwen4 GDN scalar {dtype:?} vs upstream CUDA recurrence: max_output_error={max_output_error:.9} max_state_error={max_state_error:.9}");
        let final_state = state.snapshot(0, 0).unwrap();
        state.restore(0, 0, &saved.unwrap()).unwrap();
        let step = &steps[1];
        state
            .step(
                0,
                0,
                &values(&step["q"]),
                &values(&step["k"]),
                &values(&step["v"]),
                &values(&step["g"]),
                &values(&step["beta"]),
            )
            .unwrap();
        assert_eq!(state.snapshot(0, 0).unwrap(), final_state);
    }

    #[test]
    fn recurrence_matches_pinned_upstream_cuda_fixture() {
        check_recurrence_fixture(
            include_str!("../../tests/golden/qwen4_gdn_cuda_recurrence.json"),
            RecurrentDtype::F32,
            "qwen4-gdn-cuda-recurrence-v1",
            0.0001,
        );
    }

    #[test]
    fn recurrence_f16_state_matches_pinned_upstream_cuda_fixture() {
        check_recurrence_fixture(
            include_str!("../../tests/golden/qwen4_gdn_cuda_recurrence_f16.json"),
            RecurrentDtype::F16,
            "qwen4-gdn-cuda-recurrence-f16-v1",
            0.001,
        );
    }

    #[test]
    fn handwritten_recurrence_nonzero_state_and_head_mapping() {
        let geo = Geometry::new(1, 2, 4, 1, 1, 3, 0).unwrap();
        let mut state = State::new(geo, RecurrentDtype::F32).unwrap();
        state.recurrent[..4].copy_from_slice(&[2., 4., 8., 16.]);
        let out = state
            .step(
                0,
                0,
                &[1., 1.],
                &[0., 1.],
                &[10., 20., 30., 40.],
                &[0.; 4],
                &[1.; 4],
            )
            .unwrap();
        for (actual, expected) in state.recurrent[..4]
            .iter()
            .zip([2., 4., 29.999978, 39.999976])
        {
            assert!((actual - expected).abs() < 0.0001);
        }
        for (actual, expected) in out.iter().zip([1.999999, 3.999998, 29.999963, 39.999956]) {
            assert!((actual - expected).abs() < 0.0001);
        }
        let before = state.recurrent.clone();
        assert_eq!(
            state
                .step(0, 0, &[0.; 2], &[1.; 2], &[3.; 4], &[0.; 4], &[0.; 4])
                .unwrap(),
            vec![0.; 4]
        );
        assert_eq!(state.recurrent, before);
    }

    #[test]
    fn handwritten_decay_and_matrix_geometry() {
        let geo = Geometry::new(1, 1, 1, 2, 2, 1, 0).unwrap();
        let mut state = State::new(geo, RecurrentDtype::F32).unwrap();
        state.recurrent[..4].copy_from_slice(&[2., 4., 6., 8.]);
        let out = state
            .step(
                0,
                0,
                &[1., 0.],
                &[0., 0.],
                &[0., 0.],
                &[0.5_f32.ln()],
                &[0.],
            )
            .unwrap();
        assert_eq!(&state.recurrent[..4], &[1., 2., 3., 4.]);
        for (actual, expected) in out.iter().zip([0.707_106_4, 1.414_212_8]) {
            assert!((actual - expected).abs() < 0.00001);
        }
    }

    #[test]
    fn geometry_snapshot_reset_and_rejections() {
        let geo = Geometry::new(2, 2, 4, 1, 1, 3, 0).unwrap();
        assert_eq!((geo.channels, geo.conv_len, geo.state_len), (8, 24, 4));
        let mut half = State::new(geo, RecurrentDtype::F16).unwrap();
        let full = State::new(geo, RecurrentDtype::F32).unwrap();
        assert!(half.restore(0, 0, &full.snapshot(0, 0).unwrap()).is_err());
        let pristine = half.snapshot(0, 0).unwrap();
        let mut bad_half = pristine.clone();
        bad_half.recurrent[0] = 1.0001;
        assert!(half.restore(0, 0, &bad_half).is_err());
        assert_eq!(half.snapshot(0, 0).unwrap(), pristine);
        let mut negative_zero = pristine.clone();
        negative_zero.recurrent[0] = -0.0;
        half.restore(0, 0, &negative_zero).unwrap();
        assert_eq!(
            half.snapshot(0, 0).unwrap().recurrent[0].to_bits(),
            (-0.0f32).to_bits()
        );
        assert!(Geometry::new(1, 2, 3, 1, 1, 3, 0).is_err());
        assert!(Geometry::new(1, 1, 1, 1, 1, 1, 1).is_err());
        assert!(Geometry::new(usize::MAX, 1, 1, 1, 1, 1, 0).is_err());
        let mut s = State::new(geo, RecurrentDtype::F32).unwrap();
        s.conv_bf16[0] = 0x3f80;
        s.recurrent[0] = 2.;
        s.recurrent[4] = 3.;
        s.recurrent[8] = 4.;
        let snap = s.snapshot(0, 0).unwrap();
        s.reset(0).unwrap();
        assert_eq!(&s.recurrent[..9], &[0., 0., 0., 0., 0., 0., 0., 0., 4.]);
        s.restore(0, 1, &snap).unwrap();
        assert_eq!(s.conv_bf16[0], 0x3f80);
        assert_eq!(s.recurrent[4], 2.);
        let before = s.snapshot(0, 1).unwrap();
        let mut invalid = snap.clone();
        invalid.recurrent.pop();
        assert!(s.restore(0, 1, &invalid).is_err());
        assert_eq!(s.snapshot(0, 1).unwrap(), before);
        assert!(s.snapshot(2, 0).is_err());
        assert!(s.reset(2).is_err());
        assert!(s.step(0, 2, &[], &[], &[], &[], &[]).is_err());
        assert!(s.step(0, 1, &[], &[], &[], &[], &[]).is_err());
        assert_eq!(s.snapshot(0, 1).unwrap(), before);
    }
}

#[cfg(test)]
mod mixer {
    include!("qwen4_gdn_mixer.rs");
}
