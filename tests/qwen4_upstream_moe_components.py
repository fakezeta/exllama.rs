#!/usr/bin/env python3
"""Capture upstream fused decode plus separately executed upstream components.

Usage: python tests/qwen4_upstream_moe_components.py CHECKPOINT OUTPUT_JSON
Requires pinned upstream, CUDA and a full checkpoint. The component calls are
not observations of fused intermediates; a predeclared reconstruction gate
checks their compatibility. A successful capture is not parity approval.
"""
import hashlib
import json
import os
import sys
import math

from qwen4_upstream_moe_block import PIN, SOURCE_HASHES, BASE, HISTORIES, PREFILL_LENGTH, sha256
from pathlib import Path

# Same elementwise and RMS bounds as the Rust full-block replay, fixed before capture.
RECON_ATOL = 0.02
RECON_RTOL = 0.02
RECON_RMS_ATOL = 0.002
RECON_RMS_RTOL = 0.02


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: qwen4_upstream_moe_components.py CHECKPOINT OUTPUT_JSON")
    root, output = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    if output.exists():
        raise RuntimeError("output already exists; choose a new path")
    source_root = os.environ.get("EXLLAMA_UPSTREAM_ROOT")
    if not source_root:
        raise RuntimeError("set EXLLAMA_UPSTREAM_ROOT to the pinned upstream source root")
    upstream = Path(source_root).resolve()
    for name, expected in SOURCE_HASHES.items():
        # GitHub archives on Windows may use CRLF; compare normalized text.
        data = (upstream / "exllamav3" / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"upstream source does not match pin: {name}")

    import torch
    import exllamav3
    from exllamav3 import Cache, Config, Model
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

    if not Path(exllamav3.__file__).resolve().is_relative_to(upstream):
        raise RuntimeError("imported ExLlamaV3 is not from the pinned source tree")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    config_json = json.loads(config_path.read_text())
    if config_json.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise RuntimeError("expected Qwen4MoeForConditionalGeneration checkpoint")
    text = config_json["text_config"]
    index = json.loads(index_path.read_text())
    shards = sorted(set(index["weight_map"].values()))
    shard_metadata = [{"name": name, "bytes": (root / name).stat().st_size} for name in shards]

    model = Model.from_config(Config.from_directory(str(root)))
    # Cache registration must precede load so recurrent/PLE pools are placed
    # on the execution device rather than left on the meta device.
    cache = Cache(model, max_num_tokens=2048)
    model.load(progressbar=False)
    layer = model.find_module(BASE)
    if not isinstance(layer, BlockSparseMLP):
        raise RuntimeError(f"{BASE} is not upstream BlockSparseMLP")
    if model.loaded_tp:
        raise RuntimeError("tensor-parallel routing capture is unsupported")
    if (layer.bc is None or not layer.support_quant_paths or layer.shared_experts is None
            or layer.shared_gate is None or layer.shared_experts_post_norm is not None):
        raise RuntimeError("required upstream single-expert and gated-shared paths unavailable")
    original_forward = layer.forward
    rows = []
    location = {}

    def capture(x, params, out_dtype=None):
        if x.numel() != text["hidden_size"] or not location:
            raise RuntimeError("expected exactly one model decode row")
        # These checks mirror the pinned forward's fused routing branch. Fill its
        # buffers with sentinels to detect bypasses and stale/unwritten values.
        if layer.bc_routable is None:
            layer.bc_routable = layer._bc_route_arm()
        if not (layer.bc_routable and layer._bszn_max() >= 1 and not layer.cpu_offload
                and layer.cpu_split_first is None and not any(
                    params.get(k) for k in ("activate_all_experts", "autosplit_measure", "tp_warmup"))
                and "capture_sens" not in params):
            raise RuntimeError("upstream fused routed decode path unavailable")
        cfg = layer.routing_cfg
        cfg.router_logits_bsz1.fill_(float("nan"))
        cfg.routing_weights_bsz1.fill_(float("nan"))
        cfg.selected_experts_bsz1.fill_(-1)
        # Both can alias global scratch reused by the component calls.
        input_copy = x.detach().clone()
        result = original_forward(x, params, out_dtype=out_dtype).detach().clone()
        captured_input = input_copy.float().cpu().reshape(-1).tolist()
        logits = cfg.router_logits_bsz1.detach().float().cpu().reshape(-1).tolist()
        selected = cfg.selected_experts_bsz1.detach().cpu().reshape(-1).tolist()
        weights = cfg.routing_weights_bsz1.detach().float().cpu().reshape(-1).tolist()
        values = result.detach().float().cpu().reshape(-1).tolist()
        if (len(logits) != text["num_experts"] or len(selected) != text["num_experts_per_tok"]
                or len(weights) != len(selected) or len(values) != text["hidden_size"]
                or not all(math.isfinite(v) for v in captured_input + logits + weights + values)
                or len(set(selected)) != len(selected)
                or any(i < 0 or i >= len(logits) for i in selected)):
            raise RuntimeError("upstream routing/output buffers unavailable or invalid")
        ordered = sorted(logits, reverse=True)
        margin = ordered[len(selected) - 1] - ordered[len(selected)] if len(selected) < len(logits) else None
        if margin is None or not math.isfinite(margin) or margin < 0:
            raise RuntimeError("invalid routing cutoff margin")
        if (input_copy.dtype != torch.half or result.dtype != torch.float
                or cfg.router_logits_bsz1.dtype != torch.float
                or cfg.routing_weights_bsz1.dtype != torch.half):
            raise RuntimeError("unexpected fused path dtype")
        experts = []
        for expert_idx in selected:
            layer.experts_cfg.out_d2[:1].fill_(float("nan"))
            layer.bc.run_single_expert(input_copy.reshape(1, -1), expert_idx)
            expert = layer.experts_cfg.out_d2[:1].detach().clone()
            if expert.dtype != torch.float or expert.numel() != text["hidden_size"]:
                raise RuntimeError("unexpected single-expert output dtype or shape")
            experts.append(expert.reshape(-1))
        shared = layer.shared_experts.forward(input_copy, params).detach().clone()
        gate = layer.shared_gate.forward(input_copy, params, out_dtype=torch.float).detach().clone()
        if shared.dtype != torch.float or shared.numel() != text["hidden_size"] or gate.dtype != torch.float or gate.numel() != 1:
            raise RuntimeError("unexpected shared output or gate dtype/shape")
        gated = torch.zeros_like(shared)
        ext.add_sigmoid_gate_proj(shared, input_copy, gated, layer.shared_gate.inner.weight)
        gated = gated.detach().clone().reshape(-1)
        reconstructed = gated.clone()
        for expert, weight in zip(experts, weights):
            reconstructed.add_(expert * weight)
        reference = result.reshape(-1)
        tensors = [*experts, gate, gated, reconstructed, reference]
        if not all(torch.isfinite(t).all().item() for t in tensors):
            raise RuntimeError("non-finite component or reconstruction")
        delta = (reconstructed - reference).abs()
        rms = delta.square().mean().sqrt().item()
        ref_rms = reference.square().mean().sqrt().item()
        if not (torch.all(delta <= RECON_ATOL + RECON_RTOL * reference.abs()).item()
                and rms <= RECON_RMS_ATOL + RECON_RMS_RTOL * ref_rms):
            raise RuntimeError(f"component reconstruction gate failed: max={delta.max().item()} rms={rms} ref_rms={ref_rms}")
        rows.append({**location, "history_id": str(location["history_index"]),
                     "input": captured_input, "router_logits": logits,
                     "selected": selected, "routing_weights": weights, "output": values,
                     "expert_outputs": [e.cpu().tolist() for e in experts],
                     "shared_gate": gate.item(), "shared_output": gated.cpu().tolist(),
                     "dtypes": {"input": str(input_copy.dtype), "router_logits": str(cfg.router_logits_bsz1.dtype),
                                "selected": str(cfg.selected_experts_bsz1.dtype),
                                "routing_weights": str(cfg.routing_weights_bsz1.dtype),
                                "expert_outputs": str(experts[0].dtype), "shared_gate": str(gate.dtype),
                                "shared_output": str(gated.dtype), "output": str(result.dtype)},
                     "cutoff_margin": margin,
                     "reconstruction": {"max_abs": delta.max().item(), "rms": rms, "reference_rms": ref_rms}})
        return result

    for history_index, history in enumerate(HISTORIES):
        states = None
        try:
            # Initialize PLE history and recurrent state through upstream's
            # prefill path. Capture only the following single-token calls.
            layer.forward = original_forward
            params = {"attn_mode": "flash_attn", "cache": cache, "past_len": 0,
                      "batch_shape": (1, 2048)}
            with torch.inference_mode():
                model.prefill(input_ids=torch.tensor([history[:PREFILL_LENGTH]], dtype=torch.long),
                              params=params)
            states = params.get("recurrent_states")
            layer.forward = capture
            for position in range(PREFILL_LENGTH, len(history)):
                token = history[position]
                location = {"history_index": history_index, "position": position,
                            "token_history": list(history[:position + 1])}
                params = {"attn_mode": "flash_attn", "cache": cache, "past_len": position,
                          "batch_shape": (1, 2048), "recurrent_states": states}
                before = len(rows)
                with torch.inference_mode():
                    model.forward(input_ids=torch.tensor([[token]], dtype=torch.long), params=params)
                if len(rows) != before + 1:
                    raise RuntimeError("model did not invoke the target MoE exactly once")
                states = params.get("recurrent_states")
                print("CAPTURE", history_index, position, flush=True)
        finally:
            layer.forward = original_forward
            if states:
                for state in states:
                    state.free()

    if len(rows) != 10 or len({tuple(row["selected"]) for row in rows}) < 2:
        raise RuntimeError("expected 10 real rows with multiple routing patterns")
    fixture = {
        "schema": "qwen4-upstream-moe-component-boundary-diagnostic-v1",
        "qualification": "diagnostic reconstructed boundary from separately executed upstream paths, not fused intermediates or full replay approval",
        "component_paths": {"expert_outputs": "bc.run_single_expert / experts_cfg.out_d2, unweighted in selected order",
                            "shared_gate": "shared_gate.forward fp32 pre-sigmoid projection",
                            "shared_output": "shared_experts.forward plus ext.add_sigmoid_gate_proj into zero fp32 buffer",
                            "output_and_routing": "original fused forward"},
        "reconstruction_gate": {"elementwise_atol": RECON_ATOL, "elementwise_rtol": RECON_RTOL,
                                "rms_atol": RECON_RMS_ATOL, "rms_rtol": RECON_RMS_RTOL},
        "upstream_revision": PIN, "upstream_path": str(upstream),
        "verified_source_subset_sha256_lf": SOURCE_HASHES,
        "source_verification_scope": "four Python files only; extension provenance not verified",
        "extension_path": str(Path(ext.__file__).resolve()),
        "extension_sha256": sha256(Path(ext.__file__).resolve()),
        "checkpoint": {"path": str(root), "config_sha256": sha256(config_path),
                       "index_sha256": sha256(index_path), "shards": shard_metadata,
                       "shard_hashes_recorded": False},
        "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                    "device": torch.cuda.get_device_name(layer.device),
                    "attention_mode": "flash_attn", "model_mode": "single-token decode",
                    "routing_path": "BlockSparseMLP.bc.run_bszN_routed"},
        "histories": [list(h) for h in HISTORIES], "prefill_length": PREFILL_LENGTH, "layer": 0,
        "hidden_size": text["hidden_size"], "num_experts": text["num_experts"],
        "num_experts_per_tok": text["num_experts_per_tok"],
        "moe_intermediate_size": text["moe_intermediate_size"],
        "shared_expert_intermediate_size": text["shared_expert_intermediate_size"],
        "rows": rows,
    }
    # Serialize completely before touching the destination, including NaN checks.
    data = json.dumps(fixture, allow_nan=False)
    # Exclusive creation prevents accidentally replacing an earlier fixture.
    with output.open("x") as f:
        try:
            f.write(data)
        except OSError:
            f.close()
            output.unlink(missing_ok=True)
            raise
    print("FIXTURE_COMPLETE", output, flush=True)


if __name__ == "__main__":
    main()
