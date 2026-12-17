//! Qwen3.5 RoPE frequency and YaRN scaling, shared by every decoder backend.

/// YaRN magnitude scale, mirroring upstream `yarn_get_mscale`.
pub fn yarn_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

#[derive(Debug)]
pub(crate) struct Yarn {
    pub factor: f32,
    pub magnitude: f32,
    pub original_context: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub truncate: bool,
}

/// Qwen3.5 uses ordinary YaRN magnitude on rotated components only.
/// DeepSeek's mscale ratio and all-dimension score fold do not apply.
pub(crate) fn resolve_yarn(
    text: &crate::json::Json,
    override_factor: Option<f32>,
) -> Result<Option<Yarn>, String> {
    use crate::json::as_usize;
    let nested = text.get("rope_parameters");
    let scaling = text
        .get("rope_scaling")
        .filter(|v| !v.is_null())
        .or_else(|| {
            nested
                .and_then(|v| v.get("rope_scaling"))
                .filter(|v| !v.is_null())
        })
        .or_else(|| nested.filter(|v| v.get("rope_type").or_else(|| v.get("type")).is_some()));
    if scaling.is_some_and(|v| !v.is_object()) {
        return Err("rope_scaling must be an object".into());
    }
    let field = |key: &str| scaling.and_then(|v| v.get(key)).filter(|v| !v.is_null());
    let kind = field("rope_type")
        .or_else(|| field("type"))
        .map(|v| v.as_str().ok_or("rope_type must be a string"))
        .transpose()?
        .unwrap_or("default");
    if !matches!(kind, "default" | "mrope" | "yarn") {
        return Err(format!(
            "unsupported rope_scaling type `{kind}`; expected yarn"
        ));
    }
    if override_factor == Some(1.0) || (kind != "yarn" && override_factor.is_none()) {
        return Ok(None);
    }
    let number = |key: &str| -> Result<Option<f32>, String> {
        field(key)
            .map(|v| {
                v.as_f64()
                    .map(|n| n as f32)
                    .filter(|n| n.is_finite() && *n > 0.0)
                    .ok_or_else(|| format!("YaRN {key} must be finite and > 0"))
            })
            .transpose()
    };
    let max = text
        .get("max_position_embeddings")
        .and_then(as_usize)
        .filter(|n| *n > 0)
        .ok_or("YaRN requires positive checkpoint max_position_embeddings")?;
    let original = field("original_max_position_embeddings")
        .map(|v| {
            as_usize(v)
                .filter(|n| *n > 0)
                .ok_or("YaRN original_max_position_embeddings must be a positive integer")
        })
        .transpose()?;
    let factor = match (override_factor, original) {
        (Some(factor), _) => factor,
        (None, Some(original)) => max as f32 / original as f32,
        (None, None) => number("factor")?.ok_or("YaRN rope_scaling requires a numeric factor")?,
    };
    if !factor.is_finite() || factor <= 0.0 {
        return Err("YaRN factor must be finite and > 0".into());
    }
    let beta_fast = number("beta_fast")?.unwrap_or(32.0);
    let beta_slow = number("beta_slow")?.unwrap_or(1.0);
    if beta_fast < beta_slow {
        return Err("YaRN beta_fast must be >= beta_slow".into());
    }
    let truncate = field("truncate")
        .map(|v| v.as_bool().ok_or("YaRN truncate must be a boolean"))
        .transpose()?
        .unwrap_or(true);
    let magnitude = number("attention_factor")?.unwrap_or_else(|| yarn_mscale(factor, 1.0));
    Ok(Some(Yarn {
        factor,
        magnitude,
        original_context: original.unwrap_or(max),
        beta_fast,
        beta_slow,
        truncate,
    }))
}

/// Inverse frequencies for one rotary dimension. The ramp and its endpoints
/// mirror upstream `yarn_inv_freq`, including the degenerate-interval guard.
pub fn inverse_frequencies(
    rope_half: usize,
    theta: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    truncate: bool,
    original_context: usize,
) -> Vec<f32> {
    let rotary = rope_half * 2;
    let base = theta.max(f32::MIN_POSITIVE) as f64;
    let original = original_context.max(1) as f64;
    let correction = |rotations: f64| {
        (rotary as f64 * (original / (rotations * std::f64::consts::TAU)).ln()) / (2.0 * base.ln())
    };
    let mut low = correction(beta_fast as f64);
    let mut high = correction(beta_slow as f64);
    if truncate {
        low = low.floor();
        high = high.ceil();
    }
    let low = low.max(0.0);
    let high = high.min(rotary.saturating_sub(1) as f64);
    let high = if low == high { low + 0.001 } else { high };
    (0..rope_half)
        .map(|d| {
            let pos_freq = base.powf(2.0 * d as f64 / rotary as f64) as f32;
            let extrapolation = 1.0 / pos_freq;
            let interpolation = 1.0 / (factor * pos_freq);
            let ramp = ((d as f32 - low as f32) / (high - low) as f32).clamp(0.0, 1.0);
            interpolation * ramp + extrapolation * (1.0 - ramp)
        })
        .collect()
}

/// Precompute position-major cos/sin tables. The magnitude multiplies both
/// coefficients; plain RoPE uses a factor of one and magnitude one.
pub fn tables(
    context_size: usize,
    rope_half: usize,
    inv_freq: &[f32],
    mscale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut cos = vec![0.0; context_size * rope_half];
    let mut sin = vec![0.0; context_size * rope_half];
    for pos in 0..context_size {
        for (d, freq) in inv_freq.iter().enumerate() {
            let (s, c) = (pos as f32 * freq).sin_cos();
            cos[pos * rope_half + d] = c * mscale;
            sin[pos * rope_half + d] = s * mscale;
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn upstream_qwen_yarn_configuration() {
        let plain =
            json!({"max_position_embeddings": 4096, "rope_parameters": {"rope_type": "default"}});
        assert!(resolve_yarn(&plain, None).unwrap().is_none());
        let override_yarn = resolve_yarn(&plain, Some(4.0)).unwrap().unwrap();
        assert_eq!(
            (override_yarn.factor, override_yarn.magnitude),
            (4.0, 1.138_629_4)
        );
        let modern = json!({"max_position_embeddings": 16384, "rope_parameters": {
            "rope_type": "yarn", "factor": 10.0, "original_max_position_embeddings": 4096,
            "mscale": 2.0, "mscale_all_dim": 1.0, "mrope_section": [11,11,10]
        }});
        let derived = resolve_yarn(&modern, None).unwrap().unwrap();
        assert_eq!(
            (derived.factor, derived.magnitude, derived.original_context),
            (4.0, 1.138_629_4, 4096)
        );
        assert!(resolve_yarn(&modern, Some(1.0)).unwrap().is_none());
        assert_eq!(
            resolve_yarn(&modern, Some(2.0)).unwrap().unwrap().factor,
            2.0
        );
        let legacy = json!({"max_position_embeddings": 4096, "rope_scaling": {
            "type": "yarn", "factor": 4, "attention_factor": 1.25, "truncate": false
        }});
        let legacy = resolve_yarn(&legacy, None).unwrap().unwrap();
        assert_eq!(
            (legacy.factor, legacy.magnitude, legacy.truncate),
            (4.0, 1.25, false)
        );
        assert!(resolve_yarn(&json!({"max_position_embeddings": 4096, "rope_scaling": {"type": "yarn", "factor": 0}}), None).is_err());
    }

    #[test]
    fn upstream_ramp_fixture() {
        // Independently computed HF ramp endpoints for dim=32, theta=1e4,
        // original=4096, factor=4, beta_fast=32, beta_slow=1, truncate=true.
        let freq = inverse_frequencies(16, 1e4, 4.0, 32.0, 1.0, true, 4096);
        let low =
            ((32.0 * (4096.0 / (32.0 * std::f64::consts::TAU)).ln()) / (2.0 * 1e4f64.ln())).floor();
        let high =
            ((32.0 * (4096.0 / (1.0 * std::f64::consts::TAU)).ln()) / (2.0 * 1e4f64.ln())).ceil();
        for (d, value) in freq.iter().enumerate() {
            let ramp = ((d as f32 - low as f32) / (high - low) as f32).clamp(0.0, 1.0);
            let base = (1e4f64.powf(2.0 * d as f64 / 32.0)) as f32;
            let expected = (1.0 / (4.0 * base)) * ramp + (1.0 / base) * (1.0 - ramp);
            assert!(
                (value - expected).abs() < 1e-7,
                "d={d}: {value} != {expected}"
            );
        }
        assert_eq!(freq[0], 1.0);
        let last_base = (1e4f64.powf(30.0 / 32.0)) as f32;
        assert!((freq[15] - 1.0 / (4.0 * last_base)).abs() < 1e-9);
        let degenerate = inverse_frequencies(2, 1e4, 4.0, 32.0, 32.0, true, 4096);
        assert!(degenerate[0].is_finite() && degenerate[1].is_finite());
        assert!(degenerate[0] > degenerate[1]);
    }

    #[test]
    fn tables_scale_both_coefficients() {
        let freq = [0.3, 0.7];
        let (cos, sin) = tables(3, 2, &freq, 1.25);
        assert_eq!(cos.len(), 6);
        for pos in 0..3 {
            for d in 0..2 {
                let phase = pos as f32 * freq[d];
                assert!((cos[pos * 2 + d] - 1.25 * phase.cos()).abs() < 1e-6);
                assert!((sin[pos * 2 + d] - 1.25 * phase.sin()).abs() < 1e-6);
            }
        }
        let (cos, sin) = tables(2, 2, &freq, 1.0);
        assert_eq!(cos[0], 1.0);
        assert_eq!(sin[0], 0.0);
    }
}
