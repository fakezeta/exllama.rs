#!/usr/bin/env python3
"""Capture Qwen4 GDN layer sublayer boundaries or compare a Rust capture."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from qwen4_upstream_layer_trace import SOURCES as LAYER_SOURCES, PIN, digest, differences

SOURCES = {**LAYER_SOURCES,
    "modules/gated_delta_net.py": "82d54dd4d17dfe706dfb0e3431e29246a3feaf7dfc9da900d730886d9d8b9437",
    "model/model.py": "93943316dbcbe2eb6a16dbc15e2591b568abed15d522e7243edaea195109a817"}
IDS = [9419, 11, 1814, 0]
SCHEMA = "qwen4-stage-trace-v1"
ORDER = [(phase, stage, boundary) for phase in ("prefill", "decode")
         for stage in ("gdn", "moe") for boundary in ("input", "output")]


def tensor_record(t):
    import torch
    if not isinstance(t, torch.Tensor) or not t.is_floating_point():
        raise ValueError("expected floating-point tensor")
    values = t.detach().cpu().contiguous().view(-1).tolist()
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("empty or non-finite tensor")
    return {"shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch."), "values": values}


def capture(checkpoint, output, layer=0, router=False, previous_stream=False):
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
    from exllamav3.modules.transformer import TransformerBlock
    from exllamav3.modules.hyperconnections import hc_flush
    from exllamav3.modules.gated_delta_net import GatedDeltaNet
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

    if not Path(exllamav3.__file__).resolve().is_relative_to(root) or not torch.cuda.is_available():
        raise ValueError("pinned upstream import and CUDA required")
    config_path, index_path = checkpoint / "config.json", checkpoint / "model.safetensors.index.json"
    config_json = json.loads(config_path.read_text())
    if config_json.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise ValueError("expected Qwen4 MoE")
    text = config_json["text_config"]
    hidden = text["hidden_size"]
    num_layers = text["num_hidden_layers"]
    if type(num_layers) is not int or num_layers < 2:
        raise ValueError("expected multiple layers for prefill capture")
    if type(layer) is not int or not 0 <= layer < num_layers:
        raise ValueError("layer index out of range")
    if previous_stream and layer == 0:
        raise ValueError("layer 0 has no previous block")
    model = Model.from_config(Config.from_directory(str(checkpoint)))
    cache = Cache(model, max_num_tokens=2048)
    model.load(progressbar=False)
    if model.loaded_tp:
        raise ValueError("tensor parallelism unsupported")
    blocks = [m for m in model.modules if isinstance(m, TransformerBlock) and m.layer_idx == layer]
    if len(blocks) != 1 or not isinstance(blocks[0].attn, GatedDeltaNet) or not isinstance(blocks[0].mlp, BlockSparseMLP):
        raise ValueError(f"expected one layer-{layer} GDN and MoE")
    targets = {"gdn": blocks[0].attn, "moe": blocks[0].mlp}
    originals = {"gdn": GatedDeltaNet.forward, "moe": BlockSparseMLP.forward}
    classes = {"gdn": GatedDeltaNet, "moe": BlockSparseMLP}
    rows, router_rows, previous_stream_rows, phase = [], [], [], None
    previous_blocks = [m for m in model.modules if isinstance(m, TransformerBlock) and m.layer_idx == layer - 1]
    if previous_stream and len(previous_blocks) != 1:
        raise ValueError("expected exactly one previous transformer block")
    original_block_forward = TransformerBlock.forward
    moe = targets["moe"]
    original_bc = moe.bc
    if router and original_bc is None:
        raise ValueError("selected MoE has no fused backend")

    class RouterProxy:
        def __getattr__(self, name):
            return getattr(original_bc, name)

        def run_bszN_routed(self, y, logits, selected, weights):
            nrows = {"prefill": 3, "decode": 1}.get(phase)
            n_experts, top_k = moe.num_experts, moe.num_experts_per_tok
            if (nrows is None or not all(isinstance(t, torch.Tensor) for t in (y, logits, selected, weights))
                    or tuple(y.shape) != (nrows, hidden) or y.dtype != torch.float16
                    or tuple(logits.shape) != (nrows, n_experts) or logits.dtype != torch.float32
                    or tuple(selected.shape) != (nrows, top_k) or selected.dtype != torch.long
                    or tuple(weights.shape) != (nrows, top_k) or weights.dtype != torch.float16):
                raise ValueError("unexpected fused router buffers")
            result = original_bc.run_bszN_routed(y, logits, selected, weights)
            experts = selected.detach().cpu().tolist()
            routed_weights = weights.detach().cpu().tolist()
            for i, (ids, ws) in enumerate(zip(experts, routed_weights)):
                if (len(set(ids)) != top_k or any(e < 0 or e >= n_experts for e in ids)
                        or not all(math.isfinite(w) for w in ws)):
                    raise ValueError("invalid fused router output")
                router_rows.append({"phase": phase, "position": i if phase == "prefill" else 3,
                                    "experts": ids, "weights": ws,
                                    "router_input": tensor_record(y[i]),
                                    "router_logits": tensor_record(logits[i])})
            return result

    def wrapped_block(block, x, params, *args, **kwargs):
        result = original_block_forward(block, x, params, *args, **kwargs)
        if block is previous_blocks[0]:
            if params.get("prefill"):
                raise ValueError("previous prefill block did not complete")
            pending = params.get("hc_pending")
            if pending is not None and (not isinstance(result, torch.Tensor)
                                        or pending[0].data_ptr() != result.data_ptr()):
                raise ValueError("pending hyperconnection does not belong to block output")
            hc_flush(params)
            record = tensor_record(result)
            expected = [1, {"prefill": 3, "decode": 1}.get(phase), 4, hidden]
            if record["dtype"] != "float32" or record["shape"] != expected:
                raise ValueError("unexpected previous block stream shape or dtype")
            previous_stream_rows.append({"phase": phase, **record})
        return result

    def wrapper(stage):
        original = originals[stage]
        def forward(instance, x, params, *args, **kwargs):
            if instance is not targets[stage]:
                return original(instance, x, params, *args, **kwargs)
            before = tensor_record(x)
            y = original(instance, x, params, *args, **kwargs)
            after = tensor_record(y)
            rows.extend([{"phase": phase, "stage": stage, "boundary": "input", **before},
                         {"phase": phase, "stage": stage, "boundary": "output", **after}])
            return y
        return forward

    def run(traced):
        nonlocal phase
        states = None
        try:
            if traced:
                for stage in classes:
                    classes[stage].forward = wrapper(stage)
                if router:
                    moe.bc = RouterProxy()
                if previous_stream:
                    TransformerBlock.forward = wrapped_block
            params = {"attn_mode": "flash_attn", "cache": cache, "past_len": 0, "batch_shape": (1, 2048)}
            phase = "prefill"
            with torch.inference_mode():
                model.prefill(input_ids=torch.tensor([IDS[:3]], dtype=torch.long), params=params)
            states = params.get("recurrent_states")
            if not states:
                raise ValueError("prefill did not create recurrent states")
            phase = "decode"
            params = {"attn_mode": "flash_attn", "cache": cache, "past_len": 3,
                      "batch_shape": (1, 2048), "recurrent_states": states}
            with torch.inference_mode():
                logits = model.forward(input_ids=torch.tensor([[IDS[3]]], dtype=torch.long), params=params)
            states = params.get("recurrent_states")
            return tensor_record(logits)
        finally:
            phase = None
            moe.bc = original_bc
            TransformerBlock.forward = original_block_forward
            for stage in classes:
                classes[stage].forward = originals[stage]
            if states:
                for state in states:
                    state.free()

    control, traced = run(False), run(True)
    if control != traced:
        raise ValueError("trace-off/on logits not exactly equal; no fixture written")
    fixture = {"schema": SCHEMA, "ids": IDS, "prefill_length": 3, "layer": layer,
               "hidden_size": hidden, "rows": rows, "control_logits": control,
               "traced_logits": traced, "control_pass": True,
               "upstream_revision_expected": PIN, "verified_source_subset_sha256_lf": SOURCES,
               "extension_sha256": digest(Path(exllamav3_ext.__file__)),
               "checkpoint_config_sha256": digest(config_path), "checkpoint_index_sha256": digest(index_path),
               "checkpoint_shards": [{"name": p, "bytes": (checkpoint / p).stat().st_size}
                                     for p in sorted(set(json.loads(index_path.read_text())["weight_map"].values()))],
               "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                           "device": torch.cuda.get_device_name(0), "attention_mode": "flash_attn"}}
    if router:
        fixture["router_rows"] = router_rows
    if previous_stream:
        fixture["previous_stream_rows"] = previous_stream_rows
    validate(fixture)
    with output.open("x", encoding="utf-8") as f:
        json.dump(fixture, f, allow_nan=False, separators=(",", ":"))


def validate_tensor(t, shape=None):
    if not isinstance(t, dict) or t.get("dtype") not in ("float16", "bfloat16", "float32", "float64"):
        raise ValueError("invalid tensor dtype")
    dims, values = t.get("shape"), t.get("values")
    if (not isinstance(dims, list) or not dims or any(type(d) is not int or d <= 0 for d in dims)
            or (shape is not None and dims != shape) or not isinstance(values, list)
            or len(values) != math.prod(dims)
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
        raise ValueError("invalid tensor shape or values")


def validate(trace):
    if (trace.get("schema") != SCHEMA or trace.get("ids") != IDS or trace.get("prefill_length") != 3
            or type(trace.get("layer")) is not int or trace["layer"] < 0
            or type(trace.get("hidden_size")) is not int
            or trace["hidden_size"] <= 0 or trace.get("control_pass") is not True):
        raise ValueError("invalid trace metadata or control")
    control, traced = trace.get("control_logits"), trace.get("traced_logits")
    validate_tensor(control)
    validate_tensor(traced)
    if control != traced:
        raise ValueError("logits control not exact")
    rows = trace.get("rows")
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows) or [
            (r.get("phase"), r.get("stage"), r.get("boundary")) for r in rows] != ORDER:
        raise ValueError("missing, extra, or out-of-order stage boundaries")
    for row in rows:
        validate_tensor(row, [1, 3 if row["phase"] == "prefill" else 1, trace["hidden_size"]])
    if "previous_stream_rows" in trace:
        previous_rows = trace["previous_stream_rows"]
        if (trace["layer"] == 0 or not isinstance(previous_rows, list)
                or any(not isinstance(r, dict) for r in previous_rows)
                or [r.get("phase") for r in previous_rows] != ["prefill", "decode"]):
            raise ValueError("missing, extra, or out-of-order previous stream rows")
        for row in previous_rows:
            validate_tensor(row, [1, 3 if row["phase"] == "prefill" else 1, 4, trace["hidden_size"]])
            if row["dtype"] != "float32":
                raise ValueError("previous streams must be float32")
    if "router_rows" in trace:
        router_rows = trace["router_rows"]
        expected = [("prefill", 0), ("prefill", 1), ("prefill", 2), ("decode", 3)]
        if (not isinstance(router_rows, list) or any(not isinstance(r, dict) for r in router_rows)
                or [(r.get("phase"), r.get("position")) for r in router_rows] != expected
                or any(type(r.get("position")) is not int for r in router_rows)):
            raise ValueError("missing, extra, or out-of-order router rows")
        top_k, num_experts = None, None
        has_details = any("router_input" in row or "router_logits" in row for row in router_rows)
        for row in router_rows:
            experts, weights = row.get("experts"), row.get("weights")
            if (not isinstance(experts, list) or not experts or not isinstance(weights, list)
                    or len(experts) != len(weights) or (top_k is not None and len(experts) != top_k)
                    or any(type(e) is not int or e < 0 for e in experts)
                    or len(set(experts)) != len(experts)
                    or any(type(w) not in (int, float) or not math.isfinite(w) for w in weights)):
                raise ValueError("invalid router row")
            top_k = len(experts)
            if has_details:
                router_input, router_logits = row.get("router_input"), row.get("router_logits")
                validate_tensor(router_input, [trace["hidden_size"]])
                validate_tensor(router_logits)
                if (router_input["dtype"] != "float16" or router_logits["dtype"] != "float32"
                        or len(router_logits["shape"]) != 1
                        or (num_experts is not None and router_logits["shape"][0] != num_experts)):
                    raise ValueError("invalid router input or logits metadata")
                num_experts = router_logits["shape"][0]
                if any(e >= num_experts for e in experts):
                    raise ValueError("router expert out of range")


def compare(upstream, rust, layer=0):
    a, b = json.loads(upstream.read_text()), json.loads(rust.read_text())
    validate(a)
    validate(b)
    if type(layer) is not int or layer < 0 or a["layer"] != layer or b["layer"] != layer:
        raise ValueError("trace layer mismatch or invalid layer index")
    if (a.get("upstream_revision_expected") != PIN or a.get("verified_source_subset_sha256_lf") != SOURCES
            or a["hidden_size"] != b["hidden_size"]):
        raise ValueError("upstream provenance or hidden size mismatch")
    failed = False
    for x, y in zip(a["rows"], b["rows"]):
        if x["dtype"] != y["dtype"]:
            raise ValueError("stage dtype mismatch")
        worst, violations = differences(x["values"], y["values"], 0.01, 0.02)
        print(f"{x['phase']} {x['stage']} {x['boundary']} max_abs={worst:.9g} violations={violations}")
        failed |= violations != 0
    if "router_rows" in a:
        if "router_rows" not in b:
            raise ValueError("Rust trace missing router rows")
        for x, y in zip(a["router_rows"], b["router_rows"]):
            if len(x["experts"]) != len(y["experts"]):
                raise ValueError("router top-k mismatch")
            worst, violations = differences(x["weights"], y["weights"], 0.001, 0.01)
            ids_match = x["experts"] == y["experts"]
            print(f"router {x['phase']} position={x['position']} ids_match={ids_match} "
                  f"max_abs={worst:.9g} violations={violations}")
            failed |= not ids_match or violations != 0
    elif "router_rows" in a:
        print("router comparison skipped: Rust trace has no router rows")
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("checkpoint", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("--layer", type=int, default=0, help="GDN layer index (default: 0)")
    c.add_argument("--router", action="store_true", help="capture actual fused router output buffers")
    c.add_argument("--previous-stream", action="store_true", help="capture streams after the previous block")
    c = sub.add_parser("compare")
    c.add_argument("upstream", type=Path)
    c.add_argument("rust", type=Path)
    c.add_argument("--layer", type=int, default=0, help="GDN layer index (default: 0)")
    args = parser.parse_args()
    if args.command == "capture":
        capture(args.checkpoint.resolve(), args.output, args.layer, args.router, args.previous_stream)
    else:
        compare(args.upstream, args.rust, args.layer)


if __name__ == "__main__":
    main()
