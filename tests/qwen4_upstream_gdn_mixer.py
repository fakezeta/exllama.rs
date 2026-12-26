#!/usr/bin/env python3
"""Opt-in real Qwen4 layer-0 GDN decode diagnostic; see golden README.

Usage: EXLLAMA_UPSTREAM_ROOT=/path/to/pinned-exllamav3 python \
       tests/qwen4_upstream_gdn_mixer.py CHECKPOINT OUTPUT_JSON
"""
import hashlib
import json
import os
import sys
from pathlib import Path

PIN = "01194eba7a506a160ec9e05c8e172f2361a0b519"
SOURCE_HASHES = {
    "architecture/qwen4_exp.py": "4714e29f6a001ce7dd81edb7099bc026013961b491ab0486d387d6d98b4fc6eb",
    "modules/gated_delta_net.py": "82d54dd4d17dfe706dfb0e3431e29246a3feaf7dfc9da900d730886d9d8b9437",
    "cache/recurrent_util.py": "0083c6b941446634c423d8b5661c56ed7cb23df1e1c99ccdf0a57c0432aa00b7",
    "model/model_ls.py": "ba9d74c7f0a9573b84065dcd2c754e9e994a1334fe7c6626e67dbed10d8b89c3",
    "modules/transformer.py": "7f3f1b4e5f1bef5069a2b102cfbb20e789f5a4384f5adeeb1c0192eb802ea3f8",
}
BASE = "model.language_model.layers.0.linear_attn"
HISTORIES = ([9419, 11, 1814, 0, 198, 64, 65, 66],
             [64, 65, 66, 198, 0, 1814, 11, 9419])
PREFILL_LENGTH = 3


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: qwen4_upstream_gdn_mixer.py CHECKPOINT OUTPUT_JSON")
    root, output = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    if output.exists():
        raise RuntimeError("output already exists; choose a new path")
    if sys.byteorder != "little":
        raise RuntimeError("fixture encoding requires little-endian host")
    source_root = os.environ.get("EXLLAMA_UPSTREAM_ROOT")
    if not source_root:
        raise RuntimeError("set EXLLAMA_UPSTREAM_ROOT to the pinned upstream source root")
    upstream = Path(source_root).resolve()
    for name, expected in SOURCE_HASHES.items():
        data = (upstream / "exllamav3" / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"upstream source does not match pin: {name}")

    import torch
    import exllamav3
    from exllamav3 import Cache, Config, Model
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.gated_delta_net import GatedDeltaNet, GDNLayerState, GDNState
    from exllamav3.util.tensor import get_for_device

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
    # Recurrent pools must be registered before load to be allocated on device.
    cache = Cache(model, max_num_tokens=2048)
    model.load(progressbar=False)
    layer = model.find_module(BASE)
    if not isinstance(layer, GatedDeltaNet) or layer.layer_idx != 0:
        raise RuntimeError(f"{BASE} is not layer-0 upstream GatedDeltaNet")
    if model.loaded_tp:
        raise RuntimeError("tensor-parallel state capture is unsupported")
    original_forward = layer.forward
    rows = []
    location = {}

    def array(tensor):
        # Clone before transferring: the live cache is mutated by the next call.
        t = tensor.detach().clone().contiguous().cpu()
        if t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise RuntimeError(f"unsupported capture dtype: {t.dtype}")
        if not torch.isfinite(t).all().item():
            raise RuntimeError("non-finite captured tensor")
        return {"dtype": str(t.dtype), "shape": list(t.shape),
                "encoding": "little-endian-storage-hex",
                "data": bytes(t.view(torch.uint8).reshape(-1).tolist()).hex()}

    def binding(params):
        states = params.get("recurrent_states")
        if (not isinstance(states, list) or len(states) != 1
                or not isinstance(states[0], GDNState) or states[0].exported
                or states[0].cache is not cache or params.get("recurrent_history")
                or params.get("recurrent_spec_step") is not None):
            raise RuntimeError("expected one local non-speculative GDN state")
        state = states[0]
        if state.position != location["position"] or state.parity not in (0, 1):
            raise RuntimeError("unexpected recurrent position or parity")
        instance = (layer.layer_idx, params.get("layer_instance", 0))
        pool = state.cache.get_recurrent_layer(instance)
        if not isinstance(pool, GDNLayerState) or pool.module is not layer:
            raise RuntimeError("target layer does not own the selected recurrent pool")
        conv, recurrent = pool.get_state_tensors()
        slot = state.slot
        scan = 2 * slot + state.parity
        conv_slots = get_for_device(params, "recurrent_slots", layer.device)
        scan_slots = get_for_device(params, "recurrent_slots_scan", layer.device)
        if (conv_slots.numel() != 1 or scan_slots.numel() != 1
                or conv_slots.item() != slot or scan_slots.item() != scan
                or not 0 <= slot < conv.shape[0] or not 0 <= scan < recurrent.shape[0]
                or conv.device.type != "cuda" or recurrent.device != conv.device
                or conv.shape != (pool.max_batch_size, layer.fdim_qkv,
                                  layer.conv_kernel_size + pool.max_history)
                or recurrent.shape != (2 * pool.max_batch_size, 1, layer.num_v_heads,
                                       layer.k_head_dim, layer.v_head_dim)):
            raise RuntimeError("upstream slot tensors or state geometry disagree")
        return state, pool, conv, recurrent, slot, scan, instance

    def capture(x, params, out_dtype=None):
        if not location or tuple(x.shape) != (1, 1, text["hidden_size"]):
            raise RuntimeError("expected exactly one model decode row")
        state, pool, conv, recurrent, slot, scan, instance = binding(params)
        before = {"input": array(x), "conv": array(conv[slot]),
                  "recurrent": array(recurrent[scan])}
        if rows and rows[-1]["history_index"] == location["history_index"]:
            previous = rows[-1]
            if (previous["position"] + 1 != location["position"]
                    or previous["slot"] != slot or previous["parity"] != state.parity
                    or previous["after"]["conv"] != before["conv"]
                    or previous["after"]["recurrent"] != before["recurrent"]):
                raise RuntimeError("recurrent state continuity failed")
        result = original_forward(x, params, out_dtype=out_dtype)
        after_binding = binding(params)
        if (after_binding[0] is not state or after_binding[1] is not pool
                or after_binding[2].data_ptr() != conv.data_ptr()
                or after_binding[3].data_ptr() != recurrent.data_ptr()
                or after_binding[4:] != (slot, scan, instance)):
            raise RuntimeError("state binding changed during mixer call")
        if tuple(result.shape) != tuple(x.shape):
            raise RuntimeError("unexpected mixer output shape")
        after = {"output": array(result), "conv": array(conv[slot]),
                 "recurrent": array(recurrent[scan])}
        rows.append({**location, "layer_instance": list(instance), "slot": slot,
                     "parity": state.parity, "scan_row": scan,
                     "conv_pool_shape": list(conv.shape),
                     "recurrent_pool_shape": list(recurrent.shape),
                     "max_history": pool.max_history,
                     "before": before, "after": after})
        return result

    for history_index, history in enumerate(HISTORIES):
        states = None
        try:
            layer.forward = original_forward
            params = {"attn_mode": "flash_attn", "cache": cache, "past_len": 0,
                      "batch_shape": (1, 2048)}
            with torch.inference_mode():
                model.prefill(input_ids=torch.tensor([history[:PREFILL_LENGTH]], dtype=torch.long),
                              params=params)
            states = params.get("recurrent_states")
            layer.forward = capture
            for position in range(PREFILL_LENGTH, len(history)):
                location = {"history_index": history_index, "position": position,
                            "token_history": list(history[:position + 1])}
                params = {"attn_mode": "flash_attn", "cache": cache, "past_len": position,
                          "batch_shape": (1, 2048), "recurrent_states": states}
                before_count = len(rows)
                with torch.inference_mode():
                    model.forward(input_ids=torch.tensor([[history[position]]], dtype=torch.long),
                                  params=params)
                if len(rows) != before_count + 1:
                    raise RuntimeError("model did not invoke target mixer exactly once")
                states = params.get("recurrent_states")
                print("CAPTURE", history_index, position, flush=True)
        finally:
            layer.forward = original_forward
            if states:
                for state in states:
                    state.free()

    fixture = {
        "schema": "qwen4-upstream-gdn-mixer-decode-diagnostic-v1",
        "qualification": "diagnostic only; no production parity claim",
        "upstream_revision": PIN, "upstream_path": str(upstream),
        "verified_source_subset_sha256_lf": SOURCE_HASHES,
        "source_verification_scope": "five Python files only; extension provenance not verified",
        "extension_path": str(Path(ext.__file__).resolve()),
        "extension_sha256": sha256(Path(ext.__file__).resolve()),
        "checkpoint": {"path": str(root), "config_sha256": sha256(config_path),
                       "index_sha256": sha256(index_path), "shards": shard_metadata,
                       "shard_hashes_recorded": False},
        "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                    "device": torch.cuda.get_device_name(layer.device),
                    "attention_mode": "flash_attn", "model_mode": "single-token decode"},
        "histories": [list(h) for h in HISTORIES], "prefill_length": PREFILL_LENGTH,
        "module": BASE, "hidden_size": text["hidden_size"],
        "geometry": {"qkv_channels": layer.fdim_qkv, "conv_kernel_size": layer.conv_kernel_size,
                     "key_heads": layer.num_k_heads, "value_heads": layer.num_v_heads,
                     "key_dim": layer.k_head_dim, "value_dim": layer.v_head_dim},
        "rows": rows,
    }
    data = json.dumps(fixture, allow_nan=False, separators=(",", ":"))
    with output.open("x", encoding="utf-8") as f:
        try:
            f.write(data)
        except OSError:
            f.close()
            output.unlink(missing_ok=True)
            raise
    print("FIXTURE_COMPLETE", output, flush=True)


if __name__ == "__main__":
    main()
