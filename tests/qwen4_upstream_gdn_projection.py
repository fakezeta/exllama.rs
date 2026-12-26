#!/usr/bin/env python3
"""Standalone upstream Qwen4 QKV projection attribution probe, not a parity gate.

Usage: EXLLAMA_UPSTREAM_ROOT=/path/to/pinned-exllamav3 python \
       tests/qwen4_upstream_gdn_projection.py CHECKPOINT MIXER_JSON OUTPUT_JSON
See tests/golden/qwen4_gdn_mixer_README.md.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

from qwen4_upstream_gdn_mixer import BASE, PIN, SOURCE_HASHES, sha256


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: qwen4_upstream_gdn_projection.py CHECKPOINT MIXER_JSON OUTPUT_JSON")
    root, fixture, output = (Path(x).resolve() for x in sys.argv[1:])
    if output.exists():
        raise RuntimeError("choose a fresh output path")
    upstream = Path(os.environ["EXLLAMA_UPSTREAM_ROOT"]).resolve()
    for name, expected in SOURCE_HASHES.items():
        source = (upstream / "exllamav3" / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != expected:
            raise RuntimeError(f"upstream source does not match pin: {name}")
    if sha256(fixture) != "fbe3712a1d3e5419809918dcca23571103351e647568f221769db20c0d70a886":
        raise RuntimeError("unexpected real-mixer fixture hash")
    if sha256(root / "config.json") != "afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02":
        raise RuntimeError("unexpected checkpoint config hash")

    import torch
    import exllamav3
    from exllamav3.ext import exllamav3_ext as ext
    from safetensors import safe_open

    if not Path(exllamav3.__file__).resolve().is_relative_to(upstream) or not torch.cuda.is_available():
        raise RuntimeError("expected CUDA and pinned upstream package")
    free, _ = torch.cuda.mem_get_info()
    if free < 1024 * 1024 * 1024:
        raise RuntimeError("need at least 1 GiB free CUDA memory for projection probe")
    row = json.loads(fixture.read_text())["rows"][0]
    if row["history_index"] != 0 or row["position"] != 3:
        raise RuntimeError("unexpected fixture row")
    data = row["before"]["input"]
    state = row["after"]["conv"]
    if (data["dtype"] != "torch.float16" or data["shape"] != [1, 1, 2048]
            or state["dtype"] != "torch.bfloat16" or state["shape"] != [8192, 4]):
        raise RuntimeError("unexpected fixture tensor metadata")
    x = torch.frombuffer(bytearray.fromhex(data["data"]), dtype=torch.float16).clone().cuda().view(1, 1, 2048)
    expected = torch.frombuffer(bytearray.fromhex(state["data"]), dtype=torch.bfloat16).clone().view(8192, 4)[:, -1].contiguous()
    prefix = f"{BASE}.in_proj_qkv"
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = []
    for suffix in (".trellis", ".suh", ".svh"):
        name = prefix + suffix
        with safe_open(root / index[name], framework="pt", device="cpu") as shard:
            tensors.append(shard.get_tensor(name).cuda().contiguous())
    trellis, suh, svh = tensors
    if f"{prefix}.mul1" not in index or tuple(trellis.shape) != (128, 512, 80):
        raise RuntimeError("unexpected QKV layout or codebook")
    qkv = torch.empty((1, 8192), dtype=torch.float32, device="cuda")
    scratch = torch.empty((1, 2048), dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        shape = ext.exl3_gemm(x.view(1, 2048), trellis, qkv, suh, scratch, svh, 0, False, True, 0)
    torch.cuda.synchronize()
    if qkv.dtype != torch.float32 or qkv.numel() != 8192 or not torch.isfinite(qkv).all().item():
        raise RuntimeError("unexpected or non-finite QKV projection")
    qkv_cpu = qkv.reshape(-1).cpu()
    rounded = qkv_cpu.to(torch.bfloat16)
    mismatch = int((rounded.view(torch.int16) != expected.view(torch.int16)).sum().item())
    max_abs = (rounded.float() - expected.float()).abs().max().item()
    payload = {
        "schema": "qwen4-gdn-standalone-qkv-attribution-v1",
        "qualification": "standalone upstream projection, not fused-path intermediate or parity approval",
        "upstream_revision": PIN, "verified_source_subset_sha256_lf": SOURCE_HASHES,
        "extension_sha256": sha256(Path(ext.__file__)), "mixer_fixture_sha256": sha256(fixture),
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
        "env": {name: os.environ.get(name) for name in ("EXL3_FP32_GEMV", "EXL3_INT8_GEMV")},
        "dtype": str(qkv.dtype), "kernel": "ext.exl3_gemm", "kernel_shape": int(shape),
        "history_index": 0, "position": 3,
        "projection": qkv_cpu.tolist(), "fused_state_bf16_mismatches": mismatch,
        "fused_state_bf16_max_abs": max_abs,
    }
    with output.open("x", encoding="utf-8") as f:
        json.dump(payload, f, allow_nan=False, separators=(",", ":"))
    print("PROJECTION_COMPLETE", output, "bf16_mismatches", mismatch, "max_abs", max_abs, flush=True)


if __name__ == "__main__":
    main()
