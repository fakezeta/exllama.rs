#!/usr/bin/env python3
"""Capture upstream's separate FP32 input Hadamard, not fused-GEMV internals.

Usage: EXLLAMA_UPSTREAM_ROOT=/path/to/upstream python \
  tests/qwen4_upstream_gdn_hadamard.py GDN_SUBSET MIXER_JSON OUTPUT_JSON
See tests/golden/qwen4_gdn_fp32_projection_probe.md.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

from qwen4_upstream_gdn_mixer import PIN, sha256

SOURCE = "exllamav3/exllamav3_ext/quant/hadamard.cu"
SOURCE_HASH = "306f50bc3f58cc51b3865e71dd6d4eae0fde851a3baa799c75dca99dbfb5f257"
SUBSET_HASH = "46cc451738b0c47d810dcf08708a6d4d7023d5099029ce5000f35d67d7ab6edb"
FIXTURE_HASH = "fbe3712a1d3e5419809918dcca23571103351e647568f221769db20c0d70a886"


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: qwen4_upstream_gdn_hadamard.py GDN_SUBSET MIXER_JSON OUTPUT_JSON")
    root, fixture, output = (Path(v).resolve() for v in sys.argv[1:])
    if output.exists():
        raise RuntimeError("choose a fresh output path")
    upstream = Path(os.environ["EXLLAMA_UPSTREAM_ROOT"]).resolve()
    source = (upstream / SOURCE).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != SOURCE_HASH:
        raise RuntimeError("upstream Hadamard source differs from pin")
    if sha256(root / "model.safetensors") != SUBSET_HASH or sha256(fixture) != FIXTURE_HASH:
        raise RuntimeError("unexpected tensor subset or mixer fixture")
    import torch
    import exllamav3
    from exllamav3.ext import exllamav3_ext as ext
    from safetensors import safe_open

    if not Path(exllamav3.__file__).resolve().is_relative_to(upstream) or not torch.cuda.is_available():
        raise RuntimeError("expected CUDA and pinned upstream package")
    if torch.cuda.mem_get_info()[0] < 1024 * 1024 * 1024:
        raise RuntimeError("need at least 1 GiB free CUDA memory")
    row = json.loads(fixture.read_text())["rows"][0]
    meta = row["before"]["input"]
    if (row["history_index"] != 0 or row["position"] != 3
            or meta["dtype"] != "torch.float16" or meta["shape"] != [1, 1, 2048]):
        raise RuntimeError("unexpected mixer input")
    x = torch.frombuffer(bytearray.fromhex(meta["data"]), dtype=torch.float16).clone().cuda().float().view(1, 2048)
    name = "model.language_model.layers.0.linear_attn.in_proj_qkv.suh"
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as shard:
        scale = shard.get_tensor(name).cuda().contiguous()
    if scale.dtype != torch.float16 or list(scale.shape) != [2048]:
        raise RuntimeError("unexpected input scaling vector")
    out = torch.empty_like(x)
    with torch.inference_mode():
        ext.had_r_128(x, out, scale, None, 1.0)
    torch.cuda.synchronize()
    if not torch.isfinite(out).all().item():
        raise RuntimeError("non-finite output")
    payload = {
        "schema": "qwen4-gdn-standalone-input-hadamard-v1", "upstream_revision": PIN,
        "qualification": "standalone had_r_128, not a capture of fused GEMV shared memory",
        "source_sha256_lf": SOURCE_HASH, "extension_sha256": sha256(Path(ext.__file__)),
        "subset_sha256": SUBSET_HASH, "mixer_fixture_sha256": FIXTURE_HASH,
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
        "input_dtype": "float16 promoted exactly to float32", "scale_dtype": str(scale.dtype),
        "output_dtype": str(out.dtype), "output": out.cpu().reshape(-1).tolist(),
    }
    with output.open("x", encoding="utf-8") as f:
        json.dump(payload, f, allow_nan=False, separators=(",", ":"))
    print("HADAMARD_CAPTURE_COMPLETE", output, flush=True)


if __name__ == "__main__":
    main()
