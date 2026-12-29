// Captured-row CPU diagnostics; carried mode is fixed-input layer continuation only.
// Arithmetic follows pinned upstream BC_GatedDeltaNetSplit and gdn.cu; CPU
// projection/reduction order differs from CUDA and is measured, not waived.
use super::*;
use crate::exl3::{diagnostic_f32_to_half as f32_to_half, half_to_f32, Checkpoint};
use serde_json::Value;
use std::path::Path;

const BASE: &str = "model.language_model.layers.0.linear_attn";
fn tensor(v: &Value, dtype: &str, shape: &[usize]) -> Result<Vec<u8>, String> {
    if v["dtype"] != dtype
        || v["encoding"] != "little-endian-storage-hex"
        || v["shape"] != serde_json::json!(shape)
    {
        return Err(format!("unexpected tensor metadata for {dtype} {shape:?}"));
    }
    let hex = v["data"].as_str().ok_or("missing tensor data")?;
    let len = shape
        .iter()
        .try_fold(1usize, |a, b| a.checked_mul(*b))
        .ok_or("shape overflow")?;
    let bytes = if dtype == "torch.float32" { 4 } else { 2 };
    if hex.len() != len * bytes * 2 || !hex.is_ascii() {
        return Err("invalid hex length".into());
    }
    hex.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| {
            let nibble = |b: u8| match b {
                b'0'..=b'9' => Some(b - b'0'),
                b'a'..=b'f' => Some(b - b'a' + 10),
                _ => None,
            };
            Ok(nibble(p[0]).ok_or("invalid hex")? * 16 + nibble(p[1]).ok_or("invalid hex")?)
        })
        .collect()
}
fn words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| u16::from_le_bytes(*x))
        .collect()
}
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect()
}
fn finite(values: &[f32]) -> Result<(), String> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err("non-finite boundary".into())
    }
}
fn numeric(
    name: &str,
    actual: &[f32],
    expected: &[f32],
    atol: f32,
    rtol: f32,
) -> Result<usize, String> {
    if actual.len() != expected.len() || actual.is_empty() {
        return Err(format!("{name}: invalid lengths"));
    }
    finite(actual)?;
    finite(expected)?;
    let (mut max_abs, mut max_ratio, mut failed) = (0.0f32, 0.0f32, 0);
    for (&a, &b) in actual.iter().zip(expected) {
        let err = (a - b).abs();
        max_abs = max_abs.max(err);
        max_ratio = max_ratio.max(err / (atol + rtol * b.abs()));
        failed += usize::from(err > atol + rtol * b.abs());
    }
    eprintln!(
        "{name}: max_abs={max_abs:.9} max_bound_ratio={max_ratio:.6} violations={failed}/{}",
        actual.len()
    );
    Ok(failed)
}
fn bits(name: &str, actual: &[u16], expected: &[u16]) -> Result<usize, String> {
    if actual.len() != expected.len() || actual.is_empty() {
        return Err(format!("{name}: invalid lengths"));
    }
    let failures = actual.iter().zip(expected).filter(|(a, b)| a != b).count();
    eprintln!("{name}: bit_mismatches={failures}/{}", actual.len());
    Ok(failures)
}
fn fp32_bits(name: &str, actual: &[f32], expected: &[f32]) -> Result<usize, String> {
    if actual.len() != expected.len() || actual.is_empty() {
        return Err(format!("{name}: invalid lengths"));
    }
    finite(actual)?;
    finite(expected)?;
    let failures = actual
        .iter()
        .zip(expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!("{name}: fp32_bit_mismatches={failures}/{}", actual.len());
    Ok(failures)
}
fn snapshot_bits(actual: &Snapshot, expected: &Snapshot) -> Result<usize, String> {
    if actual.geometry != expected.geometry || actual.dtype != expected.dtype {
        return Err("branch snapshot metadata mismatch".into());
    }
    let conv = bits(
        "branch_conv_vs_rust",
        &actual.conv_bf16,
        &expected.conv_bf16,
    )?;
    let recurrent = fp32_bits(
        "branch_recurrent_vs_rust",
        &actual.recurrent,
        &expected.recurrent,
    )?;
    Ok(conv + recurrent)
}
fn bf_trunc(x: f32) -> f32 {
    bf16_to_f32((x.to_bits() >> 16) as u16)
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn dense(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}
fn verify_digest(path: &Path, expected: &str) -> Result<(), String> {
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut digest = crate::kv_fingerprint::Sha256::new();
    std::io::copy(&mut file, &mut digest).map_err(|e| e.to_string())?;
    let actual: String = digest.finish().iter().map(|b| format!("{b:02x}")).collect();
    if actual != expected {
        return Err(format!("{}: SHA-256 mismatch", path.display()));
    }
    Ok(())
}

fn enabled_option(name: &str, value: Option<std::ffi::OsString>) -> Result<bool, String> {
    match value {
        None => Ok(false),
        Some(value) if value == "1" => Ok(true),
        Some(_) => Err(format!("{name} must be 1 when present")),
    }
}

fn diagnostic(root: &Path, fixture: &Path) -> Result<(), String> {
    let all_rows = enabled_option(
        "EXLLAMA_QWEN4_GDN_ALL_ROWS",
        std::env::var_os("EXLLAMA_QWEN4_GDN_ALL_ROWS"),
    )?;
    let carried = enabled_option(
        "EXLLAMA_QWEN4_GDN_CARRIED",
        std::env::var_os("EXLLAMA_QWEN4_GDN_CARRIED"),
    )?;
    let fp32_qkv = enabled_option(
        "EXLLAMA_QWEN4_GDN_FP32_QKV",
        std::env::var_os("EXLLAMA_QWEN4_GDN_FP32_QKV"),
    )?;
    let scan128 = enabled_option(
        "EXLLAMA_QWEN4_GDN_SCAN128",
        std::env::var_os("EXLLAMA_QWEN4_GDN_SCAN128"),
    )?;
    if carried && !fp32_qkv {
        return Err("carried replay requires EXLLAMA_QWEN4_GDN_FP32_QKV=1".into());
    }
    if std::env::var_os("EXLLAMA_QWEN4_GDN_PROJECTION").is_none()
        && (std::env::var_os("EXLLAMA_QWEN4_GDN_FP32_PROBE").is_some()
            || std::env::var_os("EXLLAMA_QWEN4_GDN_AFFINE_PROBE").is_some())
    {
        return Err("projection probe requires EXLLAMA_QWEN4_GDN_PROJECTION".into());
    }
    verify_digest(
        &root.join("model.safetensors"),
        "46cc451738b0c47d810dcf08708a6d4d7023d5099029ce5000f35d67d7ab6edb",
    )?;
    verify_digest(
        &root.join("config.json"),
        "afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02",
    )?;
    verify_digest(
        fixture,
        "fbe3712a1d3e5419809918dcca23571103351e647568f221769db20c0d70a886",
    )?;
    let f: Value = serde_json::from_slice(&std::fs::read(fixture).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if f["schema"] != "qwen4-upstream-gdn-mixer-decode-diagnostic-v1"
        || f["upstream_revision"] != "01194eba7a506a160ec9e05c8e172f2361a0b519"
        || f["module"] != BASE
        || f["hidden_size"] != 2048
        || f["geometry"]
            != serde_json::json!({"qkv_channels":8192,"conv_kernel_size":4,"key_heads":16,"value_heads":32,"key_dim":128,"value_dim":128})
    {
        return Err("fixture identity or geometry mismatch".into());
    }
    let config: Value = serde_json::from_slice(
        &std::fs::read(root.join("config.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if config["architectures"] != serde_json::json!(["Qwen4MoeForConditionalGeneration"])
        || config["text_config"]["output_gate_type"] != "sigmoid"
        || config["text_config"]["rms_norm_eps"].as_f64() != Some(1e-6)
    {
        return Err("checkpoint config mismatch".into());
    }
    let rows = f["rows"].as_array().ok_or("missing rows")?;
    if rows.len() != 10 {
        return Err("expected ten captured rows".into());
    }
    // Validate exact capture continuity for both histories without claiming replay.
    for (i, r) in rows.iter().enumerate() {
        let h = i / 5;
        let pos = 3 + i % 5;
        if r["history_index"] != h
            || r["position"] != pos
            || r["layer_instance"] != serde_json::json!([0, 0])
            || r["max_history"] != 0
            || r["conv_pool_shape"] != serde_json::json!([16, 8192, 4])
            || r["recurrent_pool_shape"] != serde_json::json!([32, 1, 32, 128, 128])
        {
            return Err(format!("row {i}: invalid binding"));
        }
        let slot = r["slot"].as_u64().ok_or("missing slot")?;
        let parity = r["parity"].as_u64().ok_or("missing parity")?;
        if slot >= 16 || parity >= 2 || r["scan_row"] != 2 * slot + parity {
            return Err(format!("row {i}: invalid slot/parity"));
        }
        if i % 5 != 0
            && (r["slot"] != rows[i - 1]["slot"]
                || r["parity"] != rows[i - 1]["parity"]
                || r["before"]["conv"] != rows[i - 1]["after"]["conv"]
                || r["before"]["recurrent"] != rows[i - 1]["after"]["recurrent"])
        {
            return Err(format!("row {i}: continuity mismatch"));
        }
    }
    let row_count = if all_rows || carried { rows.len() } else { 1 };
    let schedule: Vec<(usize, bool)> = if carried {
        (0..2)
            .flat_map(|h| {
                (0..5)
                    .map(move |i| (h * 5 + i, false))
                    .chain((1..5).map(move |i| (h * 5 + i, true)))
            })
            .collect()
    } else {
        (0..row_count).map(|i| (i, false)).collect()
    };
    if carried {
        eprintln!("fixture continuity: exact for both captured histories; fixed-input layer continuation and snapshot branch, not full-model continuation");
    } else {
        eprintln!("fixture continuity: exact for both captured histories; replaying {row_count} independent captured pre-states, not Rust continuation parity");
    }
    let cp = Checkpoint::open(root, false)?;
    let name = |suffix: &str| format!("{BASE}.{suffix}");
    let qkv = cp.diagnostic_linear(&name("in_proj_qkv"), 2048, 8192)?;
    let z = cp.diagnostic_linear(&name("in_proj_z"), 2048, 4096)?;
    let o = cp.diagnostic_linear(&name("out_proj"), 4096, 2048)?;
    let b = cp.diagnostic_tensor(&name("in_proj_b.weight"), "F16", &[32, 2048])?;
    let a = cp.diagnostic_tensor(&name("in_proj_a.weight"), "F16", &[32, 2048])?;
    let dt = cp.diagnostic_tensor(&name("dt_bias"), "BF16", &[32])?;
    let al = cp.diagnostic_tensor(&name("A_log"), "BF16", &[32])?;
    let conv = cp
        .diagnostic_tensor(&name("conv1d.weight"), "BF16", &[8192, 1, 4])?
        .into_iter()
        .map(f32_to_bf16)
        .collect::<Vec<_>>();
    let norm = cp.diagnostic_tensor(&name("norm.weight"), "BF16", &[128])?;
    for n in [
        "conv1d.bias",
        "in_proj_qkv.bias",
        "in_proj_z.bias",
        "in_proj_a.bias",
        "in_proj_b.bias",
        "out_proj.bias",
    ] {
        if cp.has_tensor(&name(n)) {
            return Err(format!("unsupported bias {n}"));
        }
    }
    let mut total_failures = 0usize;
    let mut row_errors = 0usize;
    let mut max_conv_error = 0.0f32;
    let mut max_recurrent_error = 0.0f32;
    let mut max_output_error = 0.0f32;
    let mut max_recurrent_ratio = 0.0f32;
    let mut max_output_ratio = 0.0f32;
    let mut total_conv_mismatches = 0usize;
    let mut total_recurrent_violations = 0usize;
    let mut total_output_violations = 0usize;
    let mut carried_state: Option<State> = None;
    let mut primary_snapshots: Vec<Option<Snapshot>> = vec![None; 5];
    let mut primary_outputs: Vec<Option<Vec<f32>>> = vec![None; 5];
    let mut branch_failures = 0usize;
    for (row_index, branch) in schedule {
        let r = &rows[row_index];
        if carried {
            eprintln!(
                "history {} step {}: {}",
                row_index / 5,
                row_index % 5 + 1,
                if branch { "snapshot branch" } else { "carried" }
            );
        } else {
            eprintln!("row {row_index}: independent replay from captured pre-state");
        }
        let row_result = (|| -> Result<(), String> {
            let slot = r["slot"].as_u64().unwrap() as usize;
            let parity = r["parity"].as_u64().unwrap() as usize;
            let input_bits = words(&tensor(
                &r["before"]["input"],
                "torch.float16",
                &[1, 1, 2048],
            )?);
            let x: Vec<_> = input_bits.iter().map(|&v| half_to_f32(v)).collect();
            finite(&x)?;
            let before_conv = words(&tensor(&r["before"]["conv"], "torch.bfloat16", &[8192, 4])?);
            let after_conv = words(&tensor(&r["after"]["conv"], "torch.bfloat16", &[8192, 4])?);
            let before_state: Vec<_> = words(&tensor(
                &r["before"]["recurrent"],
                "torch.float16",
                &[1, 32, 128, 128],
            )?)
            .into_iter()
            .map(half_to_f32)
            .collect();
            let after_state: Vec<_> = words(&tensor(
                &r["after"]["recurrent"],
                "torch.float16",
                &[1, 32, 128, 128],
            )?)
            .into_iter()
            .map(half_to_f32)
            .collect();
            let output = floats(&tensor(
                &r["after"]["output"],
                "torch.float32",
                &[1, 1, 2048],
            )?);
            finite(&before_state)?;
            finite(&after_state)?;
            finite(&output)?;
            finite(
                &before_conv
                    .iter()
                    .chain(&after_conv)
                    .map(|&x| bf16_to_f32(x))
                    .collect::<Vec<_>>(),
            )?;
            let geo = Geometry::new(16, 16, 32, 128, 128, 4, 0)?;
            let initialize = !carried || (!branch && row_index % 5 == 0);
            if initialize {
                let mut state = State::new(geo, RecurrentDtype::F16)?;
                let snapshot = Snapshot {
                    geometry: geo,
                    dtype: RecurrentDtype::F16,
                    conv_bf16: before_conv.clone(),
                    recurrent: before_state.clone(),
                };
                state.restore(slot, parity, &snapshot)?;
                carried_state = Some(state);
                if carried {
                    primary_snapshots.fill(None);
                    primary_outputs.fill(None);
                }
            }
            let state = carried_state.as_mut().ok_or("missing carried state")?;
            if branch && row_index % 5 == 1 {
                state.restore(
                    slot,
                    parity,
                    primary_snapshots[0]
                        .as_ref()
                        .ok_or("missing branch snapshot")?,
                )?;
            }
            eprintln!(
                "pre_input: exact captured FP16 bits supplied directly ({} elements)",
                input_bits.len()
            );
            let mut failures = 0;
            if initialize {
                let restored = state.snapshot(slot, parity)?;
                failures += bits("pre_conv", &restored.conv_bf16, &before_conv)?;
                failures += numeric(
                    "pre_recurrent",
                    &restored.recurrent,
                    &before_state,
                    0.001,
                    0.01,
                )?;
            }
            let qkv_values = qkv.matmul(&x, 1);
            if row_index == 0 && !branch {
                if let Some(path) = std::env::var_os("EXLLAMA_QWEN4_GDN_HADAMARD") {
                    let path = Path::new(&path);
                    verify_digest(
                        path,
                        "70a5f3f7a84877123baac6d173deac8e0405e82c15e37689360498cb5b5b3209",
                    )?;
                    let probe: Value =
                        serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
                            .map_err(|e| e.to_string())?;
                    if probe["schema"] != "qwen4-gdn-standalone-input-hadamard-v1"
                        || probe["mixer_fixture_sha256"]
                            != "fbe3712a1d3e5419809918dcca23571103351e647568f221769db20c0d70a886"
                    {
                        return Err("unexpected Hadamard probe".into());
                    }
                    let reference: Vec<f32> = probe["output"]
                        .as_array()
                        .ok_or("missing Hadamard output")?
                        .iter()
                        .map(|v| v.as_f64().map(|v| v as f32).ok_or("invalid Hadamard value"))
                        .collect::<Result<_, _>>()?;
                    let actual = qkv.fp32_input_hadamard(&x)?;
                    if actual.len() != reference.len() || actual.is_empty() {
                        return Err("Hadamard output shape mismatch".into());
                    }
                    finite(&actual)?;
                    finite(&reference)?;
                    let mut mismatches = 0usize;
                    let mut max_abs = 0.0f32;
                    let mut squared = 0.0f64;
                    for (&a, &b) in actual.iter().zip(&reference) {
                        mismatches += usize::from(a.to_bits() != b.to_bits());
                        let error = a - b;
                        max_abs = max_abs.max(error.abs());
                        squared += f64::from(error) * f64::from(error);
                    }
                    let rms = (squared / actual.len() as f64).sqrt();
                    eprintln!("separate upstream input Hadamard: fp32_bit_mismatches={mismatches}/{} max_abs={max_abs:.9} rms={rms:.9}; not a fused-GEMV intermediate", actual.len());
                }
                if let Some(path) = std::env::var_os("EXLLAMA_QWEN4_GDN_PROJECTION") {
                    let path = Path::new(&path);
                    verify_digest(
                        path,
                        "6306d7286245b32eea4da4680efcf5ded63a812816a1405e496d37a473477d0e",
                    )?;
                    let probe: Value =
                        serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
                            .map_err(|e| e.to_string())?;
                    if probe["schema"] != "qwen4-gdn-standalone-qkv-attribution-v1"
                        || probe["mixer_fixture_sha256"]
                            != "fbe3712a1d3e5419809918dcca23571103351e647568f221769db20c0d70a886"
                    {
                        return Err("unexpected projection probe".into());
                    }
                    let reference: Vec<f32> = probe["projection"]
                        .as_array()
                        .ok_or("missing projection")?
                        .iter()
                        .map(|v| {
                            v.as_f64()
                                .map(|v| v as f32)
                                .ok_or("invalid projection value")
                        })
                        .collect::<Result<_, _>>()?;
                    if reference.len() != qkv_values.len() {
                        return Err("projection width mismatch".into());
                    }
                    finite(&reference)?;
                    finite(&qkv_values)?;
                    let mut max_abs = 0.0f32;
                    let mut squared = 0.0f64;
                    let mut mismatches = 0usize;
                    let mut reference_state_mismatches = 0usize;
                    for (channel, (&actual, &expected)) in
                        qkv_values.iter().zip(&reference).enumerate()
                    {
                        reference_state_mismatches +=
                            usize::from(f32_to_bf16(expected) != after_conv[channel * 4 + 3]);
                        let difference = actual - expected;
                        max_abs = max_abs.max(difference.abs());
                        squared += f64::from(difference) * f64::from(difference);
                        mismatches += usize::from(f32_to_bf16(actual) != f32_to_bf16(expected));
                    }
                    let rms = (squared / reference.len() as f64).sqrt();
                    eprintln!("qkv standalone attribution (not fused-path parity): max_abs={max_abs:.9} rms={rms:.9} bf16_mismatches={mismatches}/{} reference_vs_fused_state_mismatches={reference_state_mismatches}", reference.len());
                    if reference_state_mismatches != 0 {
                        return Err(
                            "standalone upstream projection does not match fused BF16 state".into(),
                        );
                    }
                    if std::env::var_os("EXLLAMA_QWEN4_GDN_FP32_PROBE").is_some() {
                        let replay = qkv.fp32_gemv_k5_split2(&x)?;
                        finite(&replay)?;
                        let mut max_abs = 0.0f32;
                        let mut squared = 0.0f64;
                        let mut mismatches = 0usize;
                        let mut fp32_mismatches = 0usize;
                        for (&actual, &expected) in replay.iter().zip(&reference) {
                            let difference = actual - expected;
                            max_abs = max_abs.max(difference.abs());
                            squared += f64::from(difference) * f64::from(difference);
                            mismatches += usize::from(f32_to_bf16(actual) != f32_to_bf16(expected));
                            fp32_mismatches += usize::from(actual.to_bits() != expected.to_bits());
                        }
                        let rms = (squared / reference.len() as f64).sqrt();
                        eprintln!("qkv CPU FP32 GEMV K=5 ksplit=2 probe: max_abs={max_abs:.9} rms={rms:.9} bf16_mismatches={mismatches}/{} fp32_bit_mismatches={fp32_mismatches}; standalone attribution only", reference.len());
                    }
                    if std::env::var_os("EXLLAMA_QWEN4_GDN_AFFINE_PROBE").is_some() {
                        let affine = qkv.diagnostic_mul1_affine(&x)?;
                        finite(&affine)?;
                        let mut max_abs = 0.0f32;
                        let mut squared = 0.0f64;
                        let mut mismatches = 0usize;
                        for (&actual, &expected) in affine.iter().zip(&reference) {
                            let difference = actual - expected;
                            max_abs = max_abs.max(difference.abs());
                            squared += f64::from(difference) * f64::from(difference);
                            mismatches += usize::from(f32_to_bf16(actual) != f32_to_bf16(expected));
                        }
                        let rms = (squared / reference.len() as f64).sqrt();
                        eprintln!("qkv CPU affine-codebook-only probe: max_abs={max_abs:.9} rms={rms:.9} bf16_mismatches={mismatches}/{}; CPU reduction unchanged, no parity claim", reference.len());
                    }
                }
            }
            let qkv_values = if fp32_qkv {
                eprintln!(
                    "using test-only K=5 two-slice FP32 QKV replay; no production dispatch changed"
                );
                qkv.fp32_gemv_k5_split2(&x)?
            } else {
                qkv_values
            };
            let z_values = z.matmul(&x, 1);
            finite(&qkv_values)?;
            finite(&z_values)?;
            let bv = dense(&b, &x);
            let av = dense(&a, &x);
            let beta: Vec<_> = bv
                .iter()
                .map(|&v| bf16_to_f32(f32_to_bf16(sigmoid(v))))
                .collect();
            let g: Vec<_> = av
                .iter()
                .zip(&dt)
                .zip(&al)
                .map(|((&a, &d), &l)| {
                    let t = a + d;
                    -l.exp() * if t > 20.0 { t } else { t.exp().ln_1p() }
                })
                .collect();
            finite(&beta)?;
            finite(&g)?;
            // The CUDA epilogue uses the unrounded FP32 projection in the convolution,
            // then rounds the current sample to BF16 only for the cache store.
            let mut conv_out = vec![0u16; geo.channels];
            for channel in 0..geo.channels {
                let start = slot * geo.conv_len + channel * geo.kernel;
                let history = &mut state.conv_bf16[start..start + geo.kernel];
                let mut acc = 0.0f32;
                for k in 0..3 {
                    acc = bf16_to_f32(conv[channel * 4 + k])
                        .mul_add(bf16_to_f32(history[k + 1]), acc);
                }
                acc = bf16_to_f32(conv[channel * 4 + 3]).mul_add(qkv_values[channel], acc);
                conv_out[channel] = f32_to_bf16(acc * sigmoid(acc));
                history.rotate_left(1);
                history[3] = f32_to_bf16(qkv_values[channel]);
            }
            let cv: Vec<_> = conv_out.into_iter().map(bf16_to_f32).collect();
            let step = if scan128 { State::step_scan128_unstored } else { State::step_unstored };
            let core = step(state, slot, parity, &cv[..2048], &cv[2048..4096], &cv[4096..], &g, &beta)?;
            state.finish_pass(slot, parity)?;
            let core: Vec<_> = core.into_iter().map(bf_trunc).collect();
            let mut gated = vec![0.0; 4096];
            for h in 0..32 {
                let c = &core[h * 128..(h + 1) * 128];
                let scale = (c.iter().map(|x| x * x).sum::<f32>() / 128.0 + 1e-6)
                    .sqrt()
                    .recip();
                for j in 0..128 {
                    let i = h * 128 + j;
                    gated[i] =
                        half_to_f32(f32_to_half(c[j] * scale * norm[j] * sigmoid(z_values[i])));
                }
            }
            let actual = o.matmul(&gated, 1);
            let post = state.snapshot(slot, parity)?;
            let conv_mismatches = bits("post_conv", &post.conv_bf16, &after_conv)?;
            failures += conv_mismatches;
            total_conv_mismatches += conv_mismatches;
            finite(
                &post
                    .conv_bf16
                    .iter()
                    .map(|&v| bf16_to_f32(v))
                    .collect::<Vec<_>>(),
            )?;
            let row_conv_error = post
                .conv_bf16
                .iter()
                .zip(&after_conv)
                .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
                .fold(0.0f32, f32::max);
            max_conv_error = max_conv_error.max(row_conv_error);
            eprintln!("post_conv: max_abs={row_conv_error:.9} (exact bits required)");
            let recurrent_violations =
                numeric("post_recurrent", &post.recurrent, &after_state, 0.001, 0.01)?;
            let output_violations = numeric("output", &actual, &output, 0.01, 0.02)?;
            failures += recurrent_violations + output_violations;
            total_recurrent_violations += recurrent_violations;
            total_output_violations += output_violations;
            for (&a, &b) in post.recurrent.iter().zip(&after_state) {
                let error = (a - b).abs();
                max_recurrent_error = max_recurrent_error.max(error);
                max_recurrent_ratio = max_recurrent_ratio.max(error / (0.001 + 0.01 * b.abs()));
            }
            for (&a, &b) in actual.iter().zip(&output) {
                let error = (a - b).abs();
                max_output_error = max_output_error.max(error);
                max_output_ratio = max_output_ratio.max(error / (0.01 + 0.02 * b.abs()));
            }
            if carried {
                let step = row_index % 5;
                if !branch {
                    primary_snapshots[step] = Some(post.clone());
                    primary_outputs[step] = Some(actual.clone());
                } else {
                    let mut exact_failures = fp32_bits(
                        "branch_output_vs_rust",
                        &actual,
                        primary_outputs[step]
                            .as_ref()
                            .ok_or("missing primary output")?,
                    )?;
                    let expected = primary_snapshots[step]
                        .as_ref()
                        .ok_or("missing primary step snapshot")?;
                    exact_failures += snapshot_bits(&post, expected)?;
                    eprintln!(
                        "history {} branch step {}: {exact_failures} exact Rust mismatches",
                        row_index / 5,
                        step + 1
                    );
                    branch_failures += exact_failures;
                    failures += exact_failures;
                }
            }
            eprintln!("row {row_index}: {failures} total mismatches");
            total_failures += failures;
            Ok(())
        })();
        if let Err(error) = row_result {
            eprintln!("row {row_index}: diagnostic error: {error}");
            row_errors += 1;
        }
    }
    if row_errors > 0 {
        eprintln!("aggregate counts and maxima are incomplete because {row_errors} row diagnostics errored");
    }
    let replay_kind = if carried {
        "2 carried histories (10 primary steps, 8 branch steps)".to_string()
    } else {
        format!("{row_count} independent rows")
    };
    eprintln!("aggregate {replay_kind}: conv_bit_mismatches={total_conv_mismatches} max_conv_abs={max_conv_error:.9}; recurrent_violations={total_recurrent_violations} max_recurrent_abs={max_recurrent_error:.9} max_recurrent_bound_ratio={max_recurrent_ratio:.6}; output_violations={total_output_violations} max_output_abs={max_output_error:.9} max_output_bound_ratio={max_output_ratio:.6}; total_mismatches={total_failures} branch_exact_mismatches={branch_failures} row_errors={row_errors}; not full-model continuation");
    if total_failures != 0 || row_errors != 0 {
        Err(format!(
            "mixer diagnostic failed: {total_failures} mismatches, {row_errors} row errors"
        ))
    } else {
        Ok(())
    }
}

#[test]
#[ignore = "requires EXLLAMA_QWEN4_GDN_SUBSET and EXLLAMA_QWEN4_GDN_FIXTURE; defaults to first row"]
fn qwen4_real_gdn_mixer_first_row() {
    let root = std::env::var_os("EXLLAMA_QWEN4_GDN_SUBSET").expect("EXLLAMA_QWEN4_GDN_SUBSET");
    let fixture = std::env::var_os("EXLLAMA_QWEN4_GDN_FIXTURE").expect("EXLLAMA_QWEN4_GDN_FIXTURE");
    diagnostic(Path::new(&root), Path::new(&fixture)).unwrap();
}

#[test]
fn mixer_comparison_rejects_nonfinite_and_enforces_fixed_bounds() {
    assert_eq!(
        numeric("output", &[0.009, 1.029], &[0.0, 1.0], 0.01, 0.02).unwrap(),
        0
    );
    assert_eq!(numeric("output", &[0.011], &[0.0], 0.01, 0.02).unwrap(), 1);
    assert_eq!(numeric("state", &[0.0011], &[0.0], 0.001, 0.01).unwrap(), 1);
    assert!(numeric("state", &[f32::NAN], &[0.0], 0.001, 0.01).is_err());
    assert_eq!(bits("bits", &[0, 0x8000], &[0x8000, 0]).unwrap(), 2);
    assert_eq!(fp32_bits("exact", &[0.0, -0.0], &[-0.0, 0.0]).unwrap(), 2);
    assert!(fp32_bits("exact", &[f32::NAN], &[f32::NAN]).is_err());
    assert!(tensor(&serde_json::json!({"dtype":"torch.float16","shape":[1],"encoding":"little-endian-storage-hex","data":"zzzz"}),"torch.float16",&[1]).is_err());
}

#[test]
fn mixer_enabled_options_reject_invalid_values() {
    for name in [
        "EXLLAMA_QWEN4_GDN_ALL_ROWS",
        "EXLLAMA_QWEN4_GDN_CARRIED",
        "EXLLAMA_QWEN4_GDN_FP32_QKV",
        "EXLLAMA_QWEN4_GDN_SCAN128",
    ] {
        assert!(!enabled_option(name, None).unwrap());
        assert!(enabled_option(name, Some("1".into())).unwrap());
        for invalid in ["0", "", "true", "2"] {
            assert_eq!(
                enabled_option(name, Some(invalid.into())).unwrap_err(),
                format!("{name} must be 1 when present")
            );
        }
    }
}

#[test]
fn mixer_branch_snapshot_comparison_checks_both_bit_patterns() {
    let geo = Geometry::new(1, 1, 1, 1, 1, 1, 0).unwrap();
    let snapshot = Snapshot {
        geometry: geo,
        dtype: RecurrentDtype::F16,
        conv_bf16: vec![0],
        recurrent: vec![0.0],
    };
    assert_eq!(snapshot_bits(&snapshot, &snapshot).unwrap(), 0);
    let mut changed = snapshot.clone();
    changed.conv_bf16[0] = 0x8000;
    changed.recurrent[0] = -0.0;
    assert_eq!(snapshot_bits(&changed, &snapshot).unwrap(), 2);
}
