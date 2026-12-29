#!/usr/bin/env python3
"""Capture completed Qwen4 prefill block streams or compare a Rust trace."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from qwen4_upstream_layer_trace import PIN, digest, differences
from qwen4_upstream_stage_trace import SOURCES, tensor_record, validate_tensor

SCHEMA = "qwen4-prefill-trace-v1"
IDS = [9419, 11, 1814, 0]
PREFILL = 3


def validate(trace, rust=False):
    if (not isinstance(trace, dict) or trace.get("schema") != SCHEMA
            or trace.get("ids") != IDS or trace.get("prefill_length") != PREFILL
            or trace.get("control_pass") is not True):
        raise ValueError("invalid trace metadata or control")
    for key in ("num_layers", "streams", "hidden_size", "terminal_layer"):
        if type(trace.get(key)) is not int:
            raise ValueError(f"invalid {key}")
    n, streams, hidden, terminal = (trace[k] for k in
                                     ("num_layers", "streams", "hidden_size", "terminal_layer"))
    if n < 2 or streams <= 0 or hidden <= 0 or not 0 < terminal < n:
        raise ValueError("invalid model dimensions or terminal layer")
    control, traced = trace.get("control_logits"), trace.get("traced_logits")
    validate_tensor(control)
    validate_tensor(traced)
    if control != traced:
        raise ValueError("trace-off/on logits not exactly equal")
    if len(control["shape"]) != 3 or control["shape"][:2] != [1, 1]:
        raise ValueError("expected one decode logits row")
    rows = trace.get("rows")
    if (not isinstance(rows, list) or any(not isinstance(r, dict) or type(r.get("layer")) is not int
                                          or (rust and type(r.get("position")) is not int) for r in rows)):
        raise ValueError("invalid completed block rows")
    if rust:
        expected = [(position, layer) for position in range(PREFILL) for layer in range(terminal)]
        if [(r.get("position"), r.get("layer")) for r in rows] != expected:
            raise ValueError("missing, extra, or out-of-order Rust rows")
        shape = [streams, hidden]
    else:
        if [r.get("layer") for r in rows] != list(range(terminal)):
            raise ValueError("missing, extra, or out-of-order completed blocks")
        shape = [1, PREFILL, streams, hidden]
    for row in rows:
        validate_tensor(row, shape)


def capture(checkpoint, output):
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

    if not Path(exllamav3.__file__).resolve().is_relative_to(root) or not torch.cuda.is_available():
        raise ValueError("pinned upstream import and CUDA required")
    config_path, index_path = checkpoint / "config.json", checkpoint / "model.safetensors.index.json"
    config_json = json.loads(config_path.read_text())
    if config_json.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise ValueError("expected Qwen4 MoE")
    text = config_json["text_config"]
    n, streams, hidden = text["num_hidden_layers"], text.get("hc_count", 4), text["hidden_size"]
    if any(type(x) is not int or x <= 0 for x in (n, streams, hidden)) or n < 2:
        raise ValueError("invalid model dimensions")
    model = Model.from_config(Config.from_directory(str(checkpoint)))
    cache = Cache(model, max_num_tokens=2048)
    model.load(progressbar=False)
    if model.loaded_tp:
        raise ValueError("tensor parallelism unsupported")
    original = TransformerBlock.forward
    rows, visits = [], []

    def wrapped(block, x, params, *args, **kwargs):
        partial = params.get("prefill") is True
        result = original(block, x, params, *args, **kwargs)
        visits.append((block.layer_idx, partial))
        if not partial:
            hc_flush(params)
            record = tensor_record(result)
            if record["shape"] != [1, PREFILL, streams, hidden]:
                raise ValueError(f"unexpected block output at layer {block.layer_idx}")
            rows.append({"layer": block.layer_idx, **record})
        return result

    def run(traced):
        states, params = None, None
        try:
            params = {"attn_mode": "flash_attn", "cache": cache, "past_len": 0,
                      "batch_shape": (1, 2048)}
            if traced:
                TransformerBlock.forward = wrapped
            with torch.inference_mode():
                model.prefill(input_ids=torch.tensor([IDS[:PREFILL]], dtype=torch.long), params=params)
            TransformerBlock.forward = original
            states = params.get("recurrent_states")
            if not states:
                raise ValueError("prefill did not create recurrent states")
            if traced:
                terminal = visits[-1][0] if visits else -1
                if (not 0 < terminal < n or visits != [(i, False) for i in range(terminal)] + [(terminal, True)]
                        or [r["layer"] for r in rows] != list(range(terminal))):
                    raise ValueError("unexpected prefill block traversal or missing terminal partial block")
            params = {"attn_mode": "flash_attn", "cache": cache, "past_len": PREFILL,
                      "batch_shape": (1, 2048), "recurrent_states": states}
            with torch.inference_mode():
                logits = model.forward(input_ids=torch.tensor([[IDS[PREFILL]]], dtype=torch.long), params=params)
            states = params.get("recurrent_states")
            return tensor_record(logits)
        finally:
            TransformerBlock.forward = original
            if states:
                for state in states:
                    state.free()
            elif params and params.get("recurrent_states"):
                for state in params["recurrent_states"]:
                    state.free()

    control, traced = run(False), run(True)
    fixture = {"schema": SCHEMA, "ids": IDS, "prefill_length": PREFILL,
               "num_layers": n, "streams": streams, "hidden_size": hidden,
               "terminal_layer": visits[-1][0], "rows": rows,
               "control_logits": control, "traced_logits": traced, "control_pass": control == traced,
               "upstream_revision_expected": PIN, "verified_source_subset_sha256_lf": SOURCES,
               "extension_sha256": digest(Path(exllamav3_ext.__file__)),
               "checkpoint_config_sha256": digest(config_path), "checkpoint_index_sha256": digest(index_path),
               "checkpoint_shards": [{"name": p, "bytes": (checkpoint / p).stat().st_size}
                                     for p in sorted(set(json.loads(index_path.read_text())["weight_map"].values()))],
               "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                           "device": torch.cuda.get_device_name(0), "attention_mode": "flash_attn"}}
    validate(fixture)
    with output.open("x", encoding="utf-8") as f:
        json.dump(fixture, f, allow_nan=False, separators=(",", ":"))


def compare(upstream, rust):
    a, b = json.loads(upstream.read_text()), json.loads(rust.read_text())
    validate(a)
    validate(b, rust=True)
    if a.get("upstream_revision_expected") != PIN or a.get("verified_source_subset_sha256_lf") != SOURCES:
        raise ValueError("upstream provenance mismatch")
    for key in ("num_layers", "streams", "hidden_size", "terminal_layer"):
        if a[key] != b[key]:
            raise ValueError(f"metadata mismatch: {key}")
    if (a["traced_logits"]["shape"] != b["traced_logits"]["shape"]):
        raise ValueError("decode logits shape mismatch")
    av, bv = a["traced_logits"]["values"], b["traced_logits"]["values"]
    aa, ba = max(range(len(av)), key=av.__getitem__), max(range(len(bv)), key=bv.__getitem__)
    print(f"decode argmax upstream={aa} rust={ba}")
    failed = aa != ba
    width = a["streams"] * a["hidden_size"]
    for position in range(PREFILL):
        for layer, x in enumerate(a["rows"]):
            y = b["rows"][position * a["terminal_layer"] + layer]
            if x["dtype"] != y["dtype"]:
                raise ValueError("stream dtype mismatch")
            start = position * width
            worst, violations = differences(x["values"][start:start + width], y["values"])
            print(f"position={position} layer={layer} max_abs={worst:.9g} violations={violations}")
            failed |= violations != 0
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("checkpoint", type=Path)
    c.add_argument("output", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("upstream", type=Path)
    c.add_argument("rust", type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        capture(args.checkpoint.resolve(), args.output)
    else:
        compare(args.upstream, args.rust)


if __name__ == "__main__":
    main()
