#!/usr/bin/env python3
"""Capture upstream MLP hyperconnection stage intermediates for the eight
router-detail mismatch rows; see tests/golden/qwen4_hyper_stage_trace_README.md.

For each target (position, layer), a wrapper around GatedResidual.mix
snapshots, immediately around the real call and without altering it:
  * streams_pre: the FP32 stream stack before the mix (folded-apply input)
  * streams_post: the same tensor after the mix (previous apply folded in)
  * y_prev / post_prev: the deferred hc_pending residual, when present
  * dots: the cached (R, proj_m + 1, H) FP32 workspace written by
    gr_dots_decode_kernel (last row is the per-head sum of squares)
  * post / mixed: the mix return values (mixed is the FP16 router input)

The traced run must produce logits bitwise identical to a control run.
"""
import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path

PIN = "01194eba7a506a160ec9e05c8e172f2361a0b519"
SOURCES = {
    "architecture/qwen4_exp.py": "4714e29f6a001ce7dd81edb7099bc026013961b491ab0486d387d6d98b4fc6eb",
    "exllamav3_ext/hc_mix.cu": "c06881e1d609ab7f9e93903b411e29697df74b8ddfd8f1152f15c1a34cfec53b",
    "exllamav3_ext/libtorch/blocksparse_mlp.cpp": "bd1fd2592bb73d2d46560bc2684f444c544604c2cb6032158fd524158792e555",
    "modules/block_sparse_mlp.py": "968101e996ad337e56f07ea8a5e2bf1ddef87c6f211c0b3698fec93c4b2014a0",
    "modules/block_sparse_mlp_routing.py": "fddfd1cd60e46f853fe0dedb47d91d434784fd429769f0069e93ccadeed9c007",
    "modules/transformer.py": "7f3f1b4e5f1bef5069a2b102cfbb20e789f5a4384f5adeeb1c0192eb802ea3f8",
    "modules/hyperconnections.py": "10f58ed031fae634686e26314256887eed479004680e32629deb822de9e89766",
    "model/model_ls.py": "ba9d74c7f0a9573b84065dcd2c754e9e994a1334fe7c6626e67dbed10d8b89c3",
}
IDS = [9419, 11, 1814, 0, 198, 64, 65, 66]
PREFILL = 3
TARGETS = [(4, 26, "attn"), (4, 26, "mlp")]
KEY_RE = re.compile(r"\.layers\.(\d+)\.(attn|mlp)_hyper_connection$")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def flat(tensor):
    values = tensor.detach().float().cpu().reshape(-1).tolist()
    if not all(math.isfinite(v) for v in values):
        raise ValueError("non-finite captured values")
    return values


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
    from exllamav3.modules.hyperconnections import GatedResidual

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
    original_mix = GatedResidual.mix
    rows, location = [], {}
    captured = set()

    def wrapped(self, streams, params):
        match = KEY_RE.search(self.key)
        site = match.group(2) if match else None
        want = (
            location and match and (location["position"], int(match.group(1)), site) in TARGETS
            and tuple(streams.shape) == (1, 1, streams.shape[2], hidden)
            and streams.dtype == torch.float
        )
        if not want:
            return original_mix(self, streams, params)
        key = (location["position"], int(match.group(1)), site)
        if key in captured:
            raise ValueError(f"duplicate hyperconnection capture at {key}")
        pend = params.get("hc_pending") if params is not None else None
        pre = flat(streams)
        pend_values = None
        if pend is not None:
            if len(pend) != 4 or pend[3] is not None:
                raise ValueError(f"unexpected hc_pending at {key}: {pend[3] is not None}")
            pend_values = {"y_prev": flat(pend[1]), "post_prev": flat(pend[2])}
        weighted_present = bool(params and "gr_weighted" in params)
        result = original_mix(self, streams, params)
        post, _, mixed = result
        wc = getattr(self, "_ws_cache", None)
        if not wc or len(wc) != 2 or len(wc[1]) != 4:
            raise ValueError(f"no cached dots workspace at {key}")
        dots, _, _, mixed_ws = wc[1]
        if dots.dtype != torch.float or tuple(dots.shape) != (1, self.proj_m + 1, self.hc_mult):
            raise ValueError(f"unexpected dots workspace at {key}: {tuple(dots.shape)}")
        if mixed_ws.data_ptr() != mixed.data_ptr():
            raise ValueError(f"mixed workspace alias mismatch at {key}")
        if post is None or tuple(post.shape) != (1, 1, self.hc_mult):
            raise ValueError(f"unexpected post at {key}")
        rows.append({
            "position": key[0], "layer": key[1], "site": key[2],
            "heads": self.hc_mult, "dim": hidden, "rank": self.rank,
            "proj_m": self.proj_m, "eps": self.rms_eps,
            "use_combine": bool(self.use_combine),
            "fold_assumed": bool(pend_values and not weighted_present and self.rank > 0 and self.rank % 2 == 0),
            "weighted_present": weighted_present,
            "streams_pre": pre, "streams_post": flat(streams),
            "pend": pend_values,
            "dots": flat(dots), "dots_shape": [1, self.proj_m + 1, self.hc_mult],
            "post": flat(post), "mixed": flat(mixed),
        })
        captured.add(key)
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
                GatedResidual.mix = wrapped
            for position in range(PREFILL, len(IDS)):
                params = {"attn_mode": "flash_attn", "cache": cache, "past_len": position,
                          "batch_shape": (1, 2048), "recurrent_states": states}
                location.clear()
                if traced:
                    location["position"] = position
                with torch.inference_mode():
                    result = model.forward(input_ids=torch.tensor([[IDS[position]]], dtype=torch.long), params=params)
                states = params.get("recurrent_states")
                values = result.detach().float().cpu().reshape(-1).tolist()
                if not values or not all(math.isfinite(v) for v in values):
                    raise ValueError("invalid logits")
                logits.append(values)
                print("TRACE" if traced else "CONTROL", position, flush=True)
        finally:
            GatedResidual.mix = original_mix
            location.clear()
            if states:
                for state in states:
                    state.free()
        return logits

    control = run(False)
    traced = run(True)
    if control != traced:
        raise ValueError("trace-on/off logits are not bitwise identical; fixture is invalid")
    if sorted(captured) != sorted(TARGETS):
        raise ValueError(f"captured {sorted(captured)} != targets {sorted(TARGETS)}")
    fixture = {
        "schema": "qwen4-hc-mix-trace-v1", "ids": IDS, "prefill_length": PREFILL,
        "num_layers": n_layers, "streams": streams, "hidden_size": hidden,
        "targets": [list(t) for t in TARGETS], "rows": rows,
        "control_pass": True,
        "upstream_revision_expected": PIN, "verified_source_subset_sha256_lf": SOURCES,
        "extension_sha256": digest(Path(exllamav3_ext.__file__)),
        "checkpoint_config_sha256": digest(config_path), "checkpoint_index_sha256": digest(index_path),
        "checkpoint_shards": [{"name": p, "bytes": (checkpoint / p).stat().st_size} for p in sorted(set(json.loads(index_path.read_text())["weight_map"].values()))],
        "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                    "device": torch.cuda.get_device_name(0), "attention_mode": "flash_attn"},
    }
    with output.open("x", encoding="utf-8") as f:
        json.dump(fixture, f, allow_nan=False, separators=(",", ":"))
    print(f"wrote {len(rows)} hyperconnection stage rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    capture(args.checkpoint.resolve(), args.output)


if __name__ == "__main__":
    main()
