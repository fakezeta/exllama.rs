//! Model-free metadata checks for the Qwen4 MoE pilot, not a decoder.
//!
//! The supported checkpoint and upstream reference are pinned in the
//! improvement plan. Passing these checks does not imply loader support.

use crate::json::Json;

fn positive(c: &Json, key: &str) -> Result<usize, String> {
    c.get(key)
        .and_then(crate::json::as_usize)
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("text_config.{key} must be a positive integer"))
}

fn validate_config(root: &Json) -> Result<(), String> {
    if root
        .get("architectures")
        .and_then(Json::as_array)
        .is_none_or(|a| a.len() != 1 || a[0].as_str() != Some("Qwen4MoeForConditionalGeneration"))
    {
        return Err("expected Qwen4MoeForConditionalGeneration".into());
    }
    let c = root.get("text_config").ok_or("missing text_config")?;
    if c.get("model_type").and_then(Json::as_str) != Some("qwen4_moe_text") {
        return Err("unsupported text_config.model_type".into());
    }
    let layers = positive(c, "num_hidden_layers")?;
    let types = c
        .get("layer_types")
        .and_then(Json::as_array)
        .ok_or("missing layer_types")?;
    if types.len() != layers
        || types
            .iter()
            .any(|t| !matches!(t.as_str(), Some("linear_attention" | "full_attention")))
    {
        return Err("layer_types must specify one known type per layer".into());
    }
    let heads = positive(c, "num_attention_heads")?;
    let kv = positive(c, "num_key_value_heads")?;
    let experts = positive(c, "num_experts")?;
    let routed = positive(c, "num_experts_per_tok")?;
    if !heads.is_multiple_of(kv) || routed > experts {
        return Err("invalid attention or expert geometry".into());
    }
    for key in [
        "hidden_size",
        "head_dim",
        "vocab_size",
        "hc_count",
        "indexer_budget",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
    ] {
        positive(c, key)?;
    }
    Ok(())
}

/// Check only the known EXL3 component geometry, not EXL3-v2 metadata or
/// decoder compatibility. Values mirror one selected checkpoint expert.
fn validate_expert_components(
    header: &Json,
    prefix: &str,
    k: usize,
    n: usize,
) -> Result<(), String> {
    for (suffix, dtype, shape) in [
        ("suh", "F16", vec![k]),
        ("svh", "F16", vec![n]),
        ("mul1", "I32", vec![]),
        ("trellis", "I16", vec![k / 16, n / 16, 40]),
    ] {
        let key = format!("{prefix}.{suffix}");
        let entry = header.get(&key).ok_or_else(|| format!("missing {key}"))?;
        let actual: Vec<usize> = entry
            .get("shape")
            .and_then(Json::as_array)
            .ok_or_else(|| format!("missing shape for {key}"))?
            .iter()
            .map(|v| crate::json::as_usize(v).ok_or_else(|| format!("invalid shape for {key}")))
            .collect::<Result<_, _>>()?;
        if entry.get("dtype").and_then(Json::as_str) != Some(dtype) || actual != shape {
            return Err(format!("unexpected dtype or shape for {key}"));
        }
    }
    Ok(())
}

#[test]
fn qwen4_expert_header_fixture() {
    let prefix = "model.language_model.layers.0.mlp.experts.0.down_proj";
    let header = serde_json::json!({
        format!("{prefix}.suh"): {"dtype":"F16","shape":[512]},
        format!("{prefix}.svh"): {"dtype":"F16","shape":[2048]},
        format!("{prefix}.mul1"): {"dtype":"I32","shape":[]},
        format!("{prefix}.trellis"): {"dtype":"I16","shape":[32,128,40]}
    });
    validate_expert_components(&header, prefix, 512, 2048).unwrap();
    let mut missing = header.clone();
    missing
        .as_object_mut()
        .unwrap()
        .remove(&format!("{prefix}.trellis"));
    assert!(validate_expert_components(&missing, prefix, 512, 2048).is_err());
    let mut bad = header.clone();
    bad[format!("{prefix}.trellis")]["dtype"] = serde_json::json!("F16");
    assert!(validate_expert_components(&bad, prefix, 512, 2048).is_err());
}

#[test]
fn qwen4_metadata_geometry_and_fail_closed_cases() {
    let good = serde_json::json!({"architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{
        "model_type":"qwen4_moe_text","num_hidden_layers":2,
        "layer_types":["linear_attention","full_attention"],"num_attention_heads":16,
        "num_key_value_heads":2,"num_experts":256,"num_experts_per_tok":8,
        "hidden_size":2048,"head_dim":256,"vocab_size":248320,"hc_count":4,
        "indexer_budget":2048,"linear_num_key_heads":16,"linear_num_value_heads":32,
        "linear_key_head_dim":128,"linear_value_head_dim":128
    }});
    validate_config(&good).unwrap();
    for (field, value) in [
        ("num_experts_per_tok", serde_json::json!(257)),
        ("num_key_value_heads", serde_json::json!(3)),
        ("hc_count", serde_json::json!(0)),
        ("layer_types", serde_json::json!(["linear_attention"])),
        ("model_type", serde_json::json!("qwen3_5")),
    ] {
        let mut bad = good.clone();
        bad["text_config"][field] = value;
        assert!(validate_config(&bad).is_err(), "accepted invalid {field}");
    }
    let mut bad = good.clone();
    bad["architectures"] = serde_json::json!(["Qwen3_5ForCausalLM"]);
    assert!(validate_config(&bad).is_err());
}
