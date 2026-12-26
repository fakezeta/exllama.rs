#!/usr/bin/env python3
"""Capture the predeclared pinned-upstream synthetic BF16 GDN convolution.

Usage: EXLLAMA_UPSTREAM_ROOT=/path/to/upstream python \
       tests/qwen4_upstream_gdn_conv_fixture.py OUTPUT_JSON
Development-only; see tests/golden/qwen4_gdn_README.md.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

from qwen4_upstream_gdn_fixture import PIN, GDN_SOURCE, GDN_SHA256, sha256


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: qwen4_upstream_gdn_conv_fixture.py OUTPUT_JSON")
    output = Path(sys.argv[1])
    if output.exists():
        raise RuntimeError("output already exists; choose a fresh path")
    root = Path(os.environ["EXLLAMA_UPSTREAM_ROOT"]).resolve()
    source = (root / GDN_SOURCE).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != GDN_SHA256:
        raise RuntimeError("upstream GDN CUDA source differs from the pin")
    import torch
    import exllamav3
    from exllamav3.ext import exllamav3_ext as ext

    if not Path(exllamav3.__file__).resolve().is_relative_to(root):
        raise RuntimeError("imported upstream package is outside source root")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    channels, kernel = 96, 4
    initial = [((i * 13) % 31 - 15) / 32 for i in range(channels * kernel)]
    weights = [((i * 7) % 19 - 9) / 32 for i in range(channels * kernel)]
    bias = [((i * 3) % 13 - 6) / 32 for i in range(channels)]
    state = torch.tensor(initial, dtype=torch.bfloat16, device="cuda").reshape(1, channels, kernel)
    w = torch.tensor(weights, dtype=torch.bfloat16, device="cuda").reshape(channels, kernel)
    b = torch.tensor(bias, dtype=torch.bfloat16, device="cuda")
    steps = []
    for t in range(2):
        inputs = [((i * 11 + t * 5) % 23 - 11) / 16 for i in range(channels)]
        x = torch.tensor(inputs, dtype=torch.bfloat16, device="cuda").reshape(1, channels, 1)
        out = torch.empty((1, 1, channels), dtype=torch.bfloat16, device="cuda")
        ext.cuda_causal_conv1d_update(x, state, None, w, b, out, True, False, False)
        torch.cuda.synchronize()
        steps.append({"input": inputs, "output": out.float().cpu().reshape(-1).tolist(),
                      "state_bits": state.view(torch.int16).cpu().reshape(-1).tolist()})
    fixture = {
        "schema": "qwen4-gdn-cuda-conv-v1", "upstream_revision": PIN,
        "source": GDN_SOURCE, "source_sha256_lf": GDN_SHA256,
        "extension_sha256": sha256(Path(ext.__file__)),
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
        "dtypes": {"input": "bfloat16", "state": "bfloat16", "weights": "bfloat16",
                   "bias": "bfloat16", "output": "bfloat16"},
        "channels": channels, "kernel": kernel, "initial_state": initial,
        "weights": weights, "bias": bias, "steps": steps,
    }
    with output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(fixture, allow_nan=False, separators=(",", ":")))
    print("FIXTURE_COMPLETE", output, flush=True)


if __name__ == "__main__":
    main()
