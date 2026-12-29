#!/usr/bin/env python3
"""Capture upstream full-attention internals for one layer/position; see golden README.

Runs a control pass with the BC graph path enabled, then a traced pass with
``EXL3_BC_ATTN`` disabled at the Python level so the eager
``_decode_flash_attn_chunk`` runs and its Q/K/V, rope, dispatch, gate, and
o_proj boundaries can be observed. Traced logits must match the control
bitwise; otherwise the eager intermediates are not representative of the
shipped decode path and the fixture must not be used for attribution.
"""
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
    "modules/attn.py": "5faf8208294be264bd60a99ef75b4ec7805a67a6bda974f22a1f1834b29c944a",
    "modules/transformer.py": "7f3f1b4e5f1bef5069a2b102cfbb20e789f5a4384f5adeeb1c0192eb802ea3f8",
    "modules/hyperconnections.py": "10f58ed031fae634686e26314256887eed479004680e32629deb822de9e89766",
    "model/model_ls.py": "ba9d74c7f0a9573b84065dcd2c754e9e994a1334fe7c6626e67dbed10d8b89c3",
    "util/rope.py": "aa503bda7da7c5fe9d8febf03576700ef1226d57409656e91cfdf4367e9e6df9",
}
IDS = [9419, 11, 1814, 0, 198, 64, 65, 66]
PREFILL = 3
LAYER = 23
POSITION = 4


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def flatten(t):
    return t.detach().float().cpu().contiguous().view(-1).tolist()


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
    from exllamav3.modules import attn as attn_mod
    from exllamav3.modules.attn import Attention
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    from exllamav3.modules.transformer import TransformerBlock
    from exllamav3.util.rope import RoPE

    if not Path(exllamav3.__file__).resolve().is_relative_to(root):
        raise ValueError("imported upstream is outside EXLLAMA_UPSTREAM_ROOT")
    if not torch.cuda.is_available():
        raise ValueError("CUDA required")
    config_path = checkpoint / "config.json"
    config_json = json.loads(config_path.read_text())
    if config_json.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise ValueError("expected Qwen4 MoE")
    text = config_json["text_config"]
    n_layers, hidden = text["num_hidden_layers"], text["hidden_size"]
    if n_layers <= LAYER or text.get("layer_types", [None] * n_layers)[LAYER] != "full_attention":
        raise ValueError("layer 23 is expected to be a full-attention layer")
    model = Model.from_config(Config.from_directory(str(checkpoint)))
    cache = Cache(model, max_num_tokens=2048)
    model.load(progressbar=False)
    if model.loaded_tp:
        raise ValueError("tensor parallelism is unsupported")
    target = next(b for b in model.modules if isinstance(b, TransformerBlock) and b.layer_idx == LAYER)
    target_attn, target_mlp = target.attn, target.mlp
    if not isinstance(target_attn, Attention) or not isinstance(target_mlp, BlockSparseMLP):
        raise ValueError("layer 23 is not a full-attention + MoE block")
    target_rope = target_attn.rope

    rows = []
    active = {"on": False}

    def want(params):
        return active["on"] and params.get("past_len") == POSITION

    def record(boundary, values, shape=None):
        row = {"position": POSITION, "layer": LAYER, "boundary": boundary, "values": values}
        if shape is not None:
            row["shape"] = list(shape)
        rows.append(row)

    orig_project_qkv = Attention.project_qkv

    def project_qkv(self, x, params):
        result = orig_project_qkv(self, x, params)
        if self is target_attn and want(params):
            q, k, v, g = result
            record("qkv_q", flatten(q), q.shape)
            record("qkv_k", flatten(k), k.shape)
            record("qkv_v", flatten(v), v.shape)
            record("qkv_g", flatten(g), g.shape)
        return result

    orig_rope = RoPE.apply

    def rope_apply(self, q, k=None, *args, **kwargs):
        result = orig_rope(self, q, k, *args, **kwargs)
        if self is target_rope and active["on"]:
            # position is passed positionally in _decode_flash_attn_chunk
            if len(args) >= 1 and args[0] == POSITION:
                out_q, out_k = result
                record("rope_q", flatten(out_q), out_q.shape)
                record("rope_k", flatten(out_k), out_k.shape)
        return result

    orig_dispatch = attn_mod.attn_dispatch

    def dispatch(**kwargs):
        result = orig_dispatch(**kwargs)
        if active["on"] and kwargs.get("cache_idx") == LAYER:
            record("dispatch_out", flatten(result), result.shape)
        return result

    orig_project_o = Attention.project_o

    def project_o(self, o, bsz, seqlen, params):
        if self is target_attn and want(params):
            record("gated", flatten(o), o.shape)
        result = orig_project_o(self, o, bsz, seqlen, params)
        if self is target_attn and want(params):
            record("attn_out", flatten(result), result.shape)
        return result

    orig_attn_forward = Attention.forward

    def attn_forward(self, x, params, out_dtype=None):
        if self is target_attn and want(params):
            record("attn_input", flatten(x), x.shape)
        result = orig_attn_forward(self, x, params, out_dtype)
        if self is target_attn and want(params):
            record("attn_output", flatten(result), result.shape)
            from exllamav3.cache import CacheLayer as _CL
            layer = params["cache"] if isinstance(params["cache"], _CL) else \
                params["cache"].layers[LAYER, params.get("layer_instance") or 0]
            bt = params.get("block_table")
            physical = int(bt[0, 0].item()) if bt is not None else 0
            record("cache_k", flatten(layer.k[physical, :POSITION + 1]), layer.k[physical, :POSITION + 1].shape)
            record("cache_v", flatten(layer.v[physical, :POSITION + 1]), layer.v[physical, :POSITION + 1].shape)
        return result

    orig_mlp_forward = BlockSparseMLP.forward

    def mlp_forward(self, x, params, *args, **kwargs):
        if self is target_mlp and want(params):
            record("moe_input", flatten(x), x.shape)
        result = orig_mlp_forward(self, x, params, *args, **kwargs)
        if self is target_mlp and want(params):
            record("moe_output", flatten(result), result.shape)
        return result

    def run(traced):
        logits, states = [], None
        try:
            params = {"attn_mode": "flash_attn", "cache": cache, "past_len": 0,
                      "batch_shape": (1, 2048)}
            with torch.inference_mode():
                model.prefill(input_ids=torch.tensor([IDS[:PREFILL]], dtype=torch.long), params=params)
            states = params.get("recurrent_states")
            if not states:
                raise ValueError("prefill did not create recurrent states")
            if traced:
                active["on"] = True
                attn_mod._bc_attn_enable = False
                Attention.project_qkv = project_qkv
                RoPE.apply = rope_apply
                attn_mod.attn_dispatch = dispatch
                Attention.project_o = project_o
                Attention.forward = attn_forward
                BlockSparseMLP.forward = mlp_forward
            for position in range(PREFILL, len(IDS)):
                params = {"attn_mode": "flash_attn", "cache": cache, "past_len": position,
                          "batch_shape": (1, 2048), "recurrent_states": states}
                with torch.inference_mode():
                    result = model.forward(input_ids=torch.tensor([[IDS[position]]], dtype=torch.long), params=params)
                states = params.get("recurrent_states")
                values = result.detach().float().cpu().reshape(-1).tolist()
                if not values or not all(math.isfinite(v) for v in values):
                    raise ValueError("invalid logits")
                logits.append(values)
                print("TRACE" if traced else "CONTROL", position, flush=True)
        finally:
            active["on"] = False
            attn_mod._bc_attn_enable = True
            Attention.project_qkv = orig_project_qkv
            RoPE.apply = orig_rope
            attn_mod.attn_dispatch = orig_dispatch
            Attention.project_o = orig_project_o
            Attention.forward = orig_attn_forward
            BlockSparseMLP.forward = orig_mlp_forward
            if states:
                for state in states:
                    state.free()
        return logits

    control = run(False)
    traced = run(True)
    control_stats = []
    for position, (a, b) in enumerate(zip(control, traced), PREFILL):
        worst = max(abs(x - y) for x, y in zip(a, b))
        control_stats.append({"position": position, "max_abs": worst,
                              "bitwise": all(x == y for x, y in zip(a, b))})
    expected = {"attn_input", "qkv_q", "qkv_k", "qkv_v", "qkv_g", "rope_q", "rope_k",
                "dispatch_out", "gated", "attn_out", "attn_output", "cache_k", "cache_v",
                "moe_input", "moe_output"}
    got = {r["boundary"] for r in rows}
    if got != expected:
        raise ValueError(f"missing or extra boundaries: {sorted(expected - got)} / {sorted(got - expected)}")
    fixture = {"schema": "qwen4-attn-stage-trace-v1", "ids": IDS, "prefill_length": PREFILL,
               "layer": LAYER, "position": POSITION, "hidden_size": hidden, "rows": rows,
               "control_logits": control, "traced_logits": traced,
               "control_comparison": control_stats,
               "control_pass": all(s["bitwise"] for s in control_stats),
               "upstream_revision_expected": PIN,
               "extension_sha256": digest(Path(exllamav3_ext.__file__)),
               "checkpoint_config_sha256": digest(config_path)}
    with output.open("x") as f:
        json.dump(fixture, f)
    print("control_pass", fixture["control_pass"])
    for s in control_stats:
        print(s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
