#!/usr/bin/env python3
"""Capture upstream GDN/MoE sublayer boundaries for every decode position.

Diagnostic variant of qwen4_upstream_stage_trace.py: loops over all five
decode positions so the first position where a layer's boundaries cross the
standard bound can be localized. Control (untraced) logits must match the
traced run bitwise.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

PIN = "01194eba7a506a160ec9e05c8e172f2361a0b519"
from qwen4_upstream_stage_trace import SOURCES  # noqa: E402

IDS = [9419, 11, 1814, 0, 198, 64, 65, 66]
PREFILL = 3


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def record(t):
    return {"dtype": str(t.dtype).replace("torch.", ""), "shape": list(t.shape),
            "values": t.detach().float().cpu().contiguous().view(-1).tolist()}


def capture(checkpoint, output, layer):
    if output.exists():
        raise ValueError("output already exists")
    root = Path(os.environ["EXLLAMA_UPSTREAM_ROOT"]).resolve()
    for name, expected in SOURCES.items():
        data = (root / "exllamav3" / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"source mismatch: {name}")
    import torch
    import exllamav3
    from exllamav3 import Cache, Config, Model
    from exllamav3.ext import exllamav3_ext
    from exllamav3.modules.gated_delta_net import GatedDeltaNet
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    from exllamav3.modules.transformer import TransformerBlock

    if not Path(exllamav3.__file__).resolve().is_relative_to(root):
        raise ValueError("imported upstream is outside EXLLAMA_UPSTREAM_ROOT")
    if not torch.cuda.is_available():
        raise ValueError("CUDA required")
    config_path = checkpoint / "config.json"
    config_json = json.loads(config_path.read_text())
    if config_json.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise ValueError("expected Qwen4 MoE")
    text = config_json["text_config"]
    hidden = text["hidden_size"]
    model = Model.from_config(Config.from_directory(str(checkpoint)))
    cache = Cache(model, max_num_tokens=2048)
    model.load(progressbar=False)
    if model.loaded_tp:
        raise ValueError("tensor parallelism is unsupported")
    blocks = [m for m in model.modules if isinstance(m, TransformerBlock) and m.layer_idx == layer]
    if len(blocks) != 1 or not isinstance(blocks[0].attn, GatedDeltaNet) or not isinstance(blocks[0].mlp, BlockSparseMLP):
        raise ValueError(f"expected one layer-{layer} GDN and MoE")
    targets = {"gdn": blocks[0].attn, "moe": blocks[0].mlp}
    originals = {"gdn": GatedDeltaNet.forward, "moe": BlockSparseMLP.forward}
    rows = []
    current = {"phase": None, "position": None}

    def wrapper(stage):
        original = originals[stage]
        def forward(instance, x, params, *args, **kwargs):
            if instance is not targets[stage]:
                return original(instance, x, params, *args, **kwargs)
            before = record(x)
            y = original(instance, x, params, *args, **kwargs)
            after = record(y)
            rows.append({"phase": current["phase"], "position": current["position"],
                         "stage": stage, "boundary": "input", **before})
            rows.append({"phase": current["phase"], "position": current["position"],
                         "stage": stage, "boundary": "output", **after})
            return y
        return forward

    def run(traced):
        states = None
        try:
            if traced:
                for stage in ("gdn", "moe"):
                    {"gdn": GatedDeltaNet, "moe": BlockSparseMLP}[stage].forward = wrapper(stage)
            params = {"attn_mode": "flash_attn", "cache": cache, "past_len": 0, "batch_shape": (1, 2048)}
            current["phase"], current["position"] = "prefill", None
            with torch.inference_mode():
                model.prefill(input_ids=torch.tensor([IDS[:PREFILL]], dtype=torch.long), params=params)
            states = params.get("recurrent_states")
            if not states:
                raise ValueError("prefill did not create recurrent states")
            logits = []
            for position in range(PREFILL, len(IDS)):
                current["phase"], current["position"] = "decode", position
                params = {"attn_mode": "flash_attn", "cache": cache, "past_len": position,
                          "batch_shape": (1, 2048), "recurrent_states": states}
                with torch.inference_mode():
                    result = model.forward(input_ids=torch.tensor([[IDS[position]]], dtype=torch.long), params=params)
                states = params.get("recurrent_states")
                values = result.detach().float().cpu().reshape(-1).tolist()
                if not values or not all(math.isfinite(v) for v in values):
                    raise ValueError("invalid logits")
                logits.append(values)
            return logits
        finally:
            current["phase"] = current["position"] = None
            GatedDeltaNet.forward = originals["gdn"]
            BlockSparseMLP.forward = originals["moe"]
            if states:
                for state in states:
                    state.free()

    control = run(False)
    traced = run(True)
    if control != traced:
        raise ValueError("trace-off/on logits not exactly equal; no fixture written")
    expected = []
    for stage in ("gdn", "moe"):
        for boundary in ("input", "output"):
            expected.append(("prefill", stage, boundary))
    for position in range(PREFILL, len(IDS)):
        for stage in ("gdn", "moe"):
            for boundary in ("input", "output"):
                expected.append(("decode", position, stage, boundary))
    got = [(r["phase"], r["stage"], r["boundary"]) if r["phase"] == "prefill"
           else (r["phase"], r["position"], r["stage"], r["boundary"]) for r in rows]
    if got != expected:
        raise ValueError(f"missing, extra, or out-of-order stage boundaries: {got}")
    fixture = {"schema": "qwen4-gdn-stage-trace-v1", "ids": IDS, "prefill_length": PREFILL,
               "layer": layer, "hidden_size": hidden, "rows": rows,
               "control_logits": control, "traced_logits": traced, "control_pass": True,
               "upstream_revision_expected": PIN,
               "verified_source_subset_sha256_lf": SOURCES,
               "extension_sha256": digest(Path(exllamav3_ext.__file__)),
               "checkpoint_config_sha256": digest(config_path)}
    with output.open("x") as f:
        json.dump(fixture, f)
    print("control_pass True; rows", len(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, default=24)
    args = parser.parse_args()
    capture(args.checkpoint.resolve(), args.output, args.layer)


if __name__ == "__main__":
    main()
