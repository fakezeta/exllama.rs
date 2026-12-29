#!/usr/bin/env python3
"""Capture upstream Qwen4 decode streams or compare a Rust trace; see golden README."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

PIN = "01194eba7a506a160ec9e05c8e172f2361a0b519"
SOURCES = {
    "architecture/qwen4_exp.py": "4714e29f6a001ce7dd81edb7099bc026013961b491ab0486d387d6d98b4fc6eb",
    "exllamav3_ext/libtorch/blocksparse_mlp.cpp": "bd1fd2592bb73d2d46560bc2684f444c544604c2cb6032158fd524158792e555",
    "modules/block_sparse_mlp.py": "968101e996ad337e56f07ea8a5e2bf1ddef87c6f211c0b3698fec93c4b2014a0",
    "modules/block_sparse_mlp_routing.py": "fddfd1cd60e46f853fe0dedb47d91d434784fd429769f0069e93ccadeed9c007",
    "modules/transformer.py": "7f3f1b4e5f1bef5069a2b102cfbb20e789f5a4384f5adeeb1c0192eb802ea3f8",
    "modules/hyperconnections.py": "10f58ed031fae634686e26314256887eed479004680e32629deb822de9e89766",
    "model/model_ls.py": "ba9d74c7f0a9573b84065dcd2c754e9e994a1334fe7c6626e67dbed10d8b89c3",
}
IDS = [9419, 11, 1814, 0, 198, 64, 65, 66]
PREFILL = 3
ATOL, RTOL = 0.01, 0.02


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def differences(reference, actual, atol=ATOL, rtol=RTOL):
    if len(reference) != len(actual) or not reference:
        raise ValueError("different or empty array lengths")
    worst = 0.0
    violations = 0
    for a, b in zip(reference, actual):
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("non-finite value")
        error = abs(a - b)
        worst = max(worst, error)
        violations += error > atol + rtol * abs(a)
    return worst, violations


def capture(checkpoint, output, router=False, router_detail=False):
    if router_detail:
        router = True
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
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

    if not Path(exllamav3.__file__).resolve().is_relative_to(root):
        raise ValueError("imported upstream is outside EXLLAMA_UPSTREAM_ROOT")
    if not torch.cuda.is_available():
        raise ValueError("CUDA required")
    config_path = checkpoint / "config.json"
    index_path = checkpoint / "model.safetensors.index.json"
    config_json = json.loads(config_path.read_text())
    if config_json.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise ValueError("expected Qwen4 MoE")
    text = config_json["text_config"]
    n_layers, hidden, streams = text["num_hidden_layers"], text["hidden_size"], text.get("hc_count", 4)
    model = Model.from_config(Config.from_directory(str(checkpoint)))
    cache = Cache(model, max_num_tokens=2048)
    model.load(progressbar=False)
    if model.loaded_tp:
        raise ValueError("tensor parallelism is unsupported")
    original = TransformerBlock.forward
    rows, router_rows, location = [], [], {}
    router_detail_pending = {}
    if router:
        n_experts, top_k = text["num_experts"], text["num_experts_per_tok"]

    class RouterProxy:
        """Record the fused router's exact input and logits without rerouting."""
        def __init__(self, original_bc, layer_idx):
            object.__setattr__(self, "_original_bc", original_bc)
            object.__setattr__(self, "_layer_idx", layer_idx)
        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, "_original_bc"), name)
        def run_bszN_routed(self, y, logits, selected, weights):
            result = object.__getattribute__(self, "_original_bc").run_bszN_routed(y, logits, selected, weights)
            if location:
                if (tuple(y.shape) != (1, hidden) or y.dtype != torch.float16
                        or tuple(logits.shape) != (1, n_experts) or logits.dtype != torch.float32
                        or tuple(selected.shape) != (1, top_k) or selected.dtype != torch.long
                        or tuple(weights.shape) != (1, top_k) or weights.dtype != torch.float16):
                    raise ValueError(f"unexpected fused router buffers at layer {object.__getattribute__(self, '_layer_idx')}")
                detail = {
                    "router_input": y.detach().float().cpu().reshape(-1).tolist(),
                    "router_logits": logits.detach().float().cpu().reshape(-1).tolist(),
                }
                if (len(detail["router_input"]) != hidden or len(detail["router_logits"]) != n_experts
                        or not all(math.isfinite(v) for v in detail["router_input"] + detail["router_logits"])):
                    raise ValueError("invalid router detail values")
                router_detail_pending[object.__getattribute__(self, "_layer_idx")] = detail
            return result

    def capture_router(block, x, params):
        mlp = block.mlp
        if (tuple(x.shape) != (1, 1, streams, hidden) or mlp is None
                or getattr(mlp, "bc_routable", None) is not True
                or mlp.bc is None or mlp.cpu_offload or mlp.cpu_split_first is not None
                or mlp._bszn_max() < 1 or params.get("activate_all_experts")
                or params.get("autosplit_measure") or params.get("tp_warmup")
                or "capture_sens" in params or mlp.num_experts != n_experts
                or mlp.num_experts_per_tok != top_k):
            raise ValueError(f"fused single-row router not active at layer {block.layer_idx}")
        cfg = mlp.routing_cfg
        logits, experts, weights = (cfg.router_logits_bsz1, cfg.selected_experts_bsz1,
                                    cfg.routing_weights_bsz1)
        if (not all(isinstance(t, torch.Tensor) for t in (logits, experts, weights))
                or tuple(logits.shape) != (1, n_experts) or logits.dtype != torch.float32
                or tuple(experts.shape) != (1, top_k) or experts.dtype != torch.long
                or tuple(weights.shape) != (1, top_k) or weights.dtype != torch.float16):
            raise ValueError(f"unexpected fused router buffers at layer {block.layer_idx}")
        expert_values = experts.detach().cpu().reshape(-1).tolist()
        weight_values = weights.detach().float().cpu().reshape(-1).tolist()
        if (len(set(expert_values)) != top_k or any(e < 0 or e >= n_experts for e in expert_values)
                or not all(math.isfinite(w) for w in weight_values)):
            raise ValueError(f"invalid router values at layer {block.layer_idx}")
        row = {"position": location["position"], "layer": block.layer_idx,
               "experts": expert_values, "weights": weight_values}
        if router_detail:
            detail = router_detail_pending.pop(block.layer_idx, None)
            if detail is None:
                raise ValueError(f"missing router detail at layer {block.layer_idx}")
            row.update(detail)
        router_rows.append(row)

    def wrapped(block, x, params, *args, **kwargs):
        result = original(block, x, params, *args, **kwargs)
        if location:
            if router:
                capture_router(block, x, params)
            hc_flush(params)
            if (not isinstance(result, torch.Tensor) or result.dtype != torch.float32
                    or tuple(result.shape) != (1, 1, streams, hidden)):
                raise ValueError(f"unexpected block output at {block.layer_idx}")
            values = result.detach().float().cpu().contiguous().view(-1).tolist()
            if not all(math.isfinite(v) for v in values):
                raise ValueError("non-finite streams")
            rows.append({"position": location["position"], "layer": block.layer_idx,
                         "shape": [streams, hidden], "values": values})
        return result

    def run(traced):
        logits, states = [], None
        patched_bc = []
        try:
            params = {"attn_mode": "flash_attn", "cache": cache, "past_len": 0,
                      "batch_shape": (1, 2048)}
            with torch.inference_mode():
                model.prefill(input_ids=torch.tensor([IDS[:PREFILL]], dtype=torch.long), params=params)
            states = params.get("recurrent_states")
            if not states:
                raise ValueError("prefill did not create recurrent states")
            if traced:
                TransformerBlock.forward = wrapped
                if router_detail:
                    for module in model.modules:
                        if (isinstance(module, TransformerBlock)
                                and isinstance(module.mlp, BlockSparseMLP)
                                and getattr(module.mlp, "bc", None) is not None):
                            patched_bc.append((module.mlp, module.mlp.bc))
                            module.mlp.bc = RouterProxy(module.mlp.bc, module.layer_idx)
            for position in range(PREFILL, len(IDS)):
                params = {"attn_mode": "flash_attn", "cache": cache, "past_len": position,
                          "batch_shape": (1, 2048), "recurrent_states": states}
                location.clear()
                if traced:
                    location["position"] = position
                start, router_start = len(rows), len(router_rows)
                with torch.inference_mode():
                    result = model.forward(input_ids=torch.tensor([[IDS[position]]], dtype=torch.long), params=params)
                states = params.get("recurrent_states")
                values = result.detach().float().cpu().reshape(-1).tolist()
                if not values or not all(math.isfinite(v) for v in values):
                    raise ValueError("invalid logits")
                logits.append(values)
                if traced and [r["layer"] for r in rows[start:]] != list(range(n_layers)):
                    raise ValueError(f"unexpected block traversal at position {position}")
                if traced and router and [r["layer"] for r in router_rows[router_start:]] != list(range(n_layers)):
                    raise ValueError(f"missing, extra, or out-of-order router rows at position {position}")
                print("TRACE" if traced else "CONTROL", position, flush=True)
        finally:
            for mlp, original_bc in patched_bc:
                mlp.bc = original_bc
            location.clear()
            TransformerBlock.forward = original
            if states:
                for state in states:
                    state.free()
        return logits

    control = run(False)
    traced = run(True)
    control_stats = []
    for position, (a, b) in enumerate(zip(control, traced), PREFILL):
        worst, violations = differences(a, b)
        argmax_a, argmax_b = max(range(len(a)), key=a.__getitem__), max(range(len(b)), key=b.__getitem__)
        control_stats.append({"position": position, "max_abs": worst, "violations": violations,
                              "control_argmax": argmax_a, "traced_argmax": argmax_b})
    fixture = {"schema": "qwen4-layer-trace-v1", "ids": IDS, "prefill_length": PREFILL,
               "num_layers": n_layers, "streams": streams, "hidden_size": hidden, "rows": rows,
               "control_logits": control, "traced_logits": traced, "control_comparison": control_stats,
               "control_pass": all(s["violations"] == 0 and s["control_argmax"] == s["traced_argmax"] for s in control_stats),
               "upstream_revision_expected": PIN, "verified_source_subset_sha256_lf": SOURCES,
               "extension_sha256": digest(Path(exllamav3_ext.__file__)),
               "checkpoint_config_sha256": digest(config_path), "checkpoint_index_sha256": digest(index_path),
               "checkpoint_shards": [{"name": p, "bytes": (checkpoint / p).stat().st_size} for p in sorted(set(json.loads(index_path.read_text())["weight_map"].values()))],
               "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                           "device": torch.cuda.get_device_name(0), "attention_mode": "flash_attn"}}
    if router:
        fixture["router_rows"] = router_rows
    if router_detail:
        fixture["router_detail"] = True
    with output.open("x", encoding="utf-8") as f:
        json.dump(fixture, f, allow_nan=False, separators=(",", ":"))
    if not fixture["control_pass"]:
        raise ValueError("trace-on/off logits failed the predeclared control; fixture is invalid")


def compare(upstream, rust):
    a, b = json.loads(upstream.read_text()), json.loads(rust.read_text())
    for field in ("schema", "ids", "prefill_length", "num_layers", "streams", "hidden_size"):
        if a[field] != b[field]:
            raise ValueError(f"metadata mismatch: {field}")
    if a["schema"] != "qwen4-layer-trace-v1" or not a.get("control_pass"):
        raise ValueError("upstream trace or trace control invalid")
    expected = [(p, layer) for p in range(PREFILL, len(IDS)) for layer in range(a["num_layers"])]
    if a["ids"] != IDS or a["prefill_length"] != PREFILL:
        raise ValueError("unexpected history")
    for trace in (a, b):
        if [(r["position"], r["layer"]) for r in trace["rows"]] != expected:
            raise ValueError("missing, extra, or out-of-order layers")
    failed = False
    for x, y in zip(a["rows"], b["rows"]):
        shape = [a["streams"], a["hidden_size"]]
        if x["shape"] != shape or y["shape"] != shape or len(x["values"]) != math.prod(shape) or len(y["values"]) != math.prod(shape):
            raise ValueError("invalid stream shape")
        worst, violations = differences(x["values"], y["values"])
        print(f"position={x['position']} layer={x['layer']} max_abs={worst:.9g} violations={violations}")
        failed |= violations != 0
    if "router_rows" in a:
        if "router_rows" not in b:
            raise ValueError("Rust trace missing router rows")
        for trace in (a, b):
            if [(r["position"], r["layer"]) for r in trace["router_rows"]] != expected:
                raise ValueError("missing, extra, or out-of-order router rows")
        top_k = len(a["router_rows"][0]["experts"])
        for x, y in zip(a["router_rows"], b["router_rows"]):
            for row in (x, y):
                experts, weights = row["experts"], row["weights"]
                if (not top_k or len(experts) != top_k or len(experts) != len(weights)
                        or any(type(e) is not int or e < 0 for e in experts)
                        or len(set(experts)) != len(experts)):
                    raise ValueError("invalid router row")
            if len(x["experts"]) != len(y["experts"]):
                raise ValueError("different router row lengths")
            worst, violations = differences(x["weights"], y["weights"], 0.001, 0.01)
            ids_match = x["experts"] == y["experts"]
            print(f"router position={x['position']} layer={x['layer']} ids_match={ids_match} max_abs={worst:.9g} violations={violations}")
            failed |= not ids_match or violations != 0
        if a.get("router_detail") or b.get("router_detail"):
            if not (a.get("router_detail") and b.get("router_detail")):
                raise ValueError("router-detail traces must both enable router detail")
            for x, y in zip(a["router_rows"], b["router_rows"]):
                for row in (x, y):
                    if (len(row.get("router_input", [])) != a["hidden_size"]
                            or len(row.get("router_logits", [])) != len(x.get("router_logits", []))
                            or not all(math.isfinite(v) for v in row["router_input"] + row["router_logits"])):
                        raise ValueError("invalid router detail row")
                input_mismatches = sum(u != r for u, r in zip(x["router_input"], y["router_input"]))
                worst, violations = differences(x["router_logits"], y["router_logits"], 0.005, 0.01)
                def cutoff(logits):
                    ordered = sorted(logits, reverse=True)
                    return ordered[top_k - 1] - ordered[top_k] if len(ordered) > top_k else float("nan")
                pair = "none"
                if x["experts"] != y["experts"]:
                    first = next(i for i, (u, r) in enumerate(zip(x["experts"], y["experts"])) if u != r)
                    pair = (f"{x['experts'][first]}->{y['experts'][first]} "
                            f"upstream_diff={x['router_logits'][x['experts'][first]] - x['router_logits'][y['experts'][first]]:.9g} "
                            f"rust_diff={y['router_logits'][x['experts'][first]] - y['router_logits'][y['experts'][first]]:.9g}")
                print(f"router-detail position={x['position']} layer={x['layer']} input_exact={input_mismatches == 0} "
                      f"input_mismatches={input_mismatches} max_logit_abs={worst:.9g} logit_violations={violations} "
                      f"upstream_cutoff_margin={cutoff(x['router_logits']):.9g} rust_cutoff_margin={cutoff(y['router_logits']):.9g} pair={pair}")
                failed |= input_mismatches != 0 or violations != 0
    else:
        print("router comparison skipped: upstream trace has no router rows")
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("checkpoint", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("--router", action="store_true", help="require router selections and weights")
    c.add_argument("--router-detail", action="store_true", help="also capture router inputs and full FP32 logits")
    c = sub.add_parser("compare")
    c.add_argument("upstream", type=Path)
    c.add_argument("rust", type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        capture(args.checkpoint.resolve(), args.output, args.router, args.router_detail)
    else:
        compare(args.upstream, args.rust)


if __name__ == "__main__":
    main()
