#!/usr/bin/env python3
"""Capture the predeclared synthetic Qwen4 FP16-state recurrent CUDA screen.

Usage: EXLLAMA_UPSTREAM_ROOT=/path/to/pinned-exllamav3 python \
       tests/qwen4_upstream_gdn_f16_fixture.py OUTPUT_JSON

Development-only. The fixture records actual pinned upstream kernel outputs,
not convolution, projection, or full decoder behavior. See
`tests/golden/qwen4_gdn_README.md` for the criteria fixed before capture.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

PIN = "01194eba7a506a160ec9e05c8e172f2361a0b519"
GDN_SOURCE = "exllamav3/exllamav3_ext/gdn.cu"
GDN_SHA256 = "57eae1cfd7973b03db484ad9d0a971efb254ab6eccea732aafdc97126cb7ed53"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: qwen4_upstream_gdn_f16_fixture.py OUTPUT_JSON")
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

    nk, nv, kd, vd = 1, 2, 32, 16
    initial = [((i * 13) % 31 - 15) / 256 for i in range(nv * kd * vd)]
    state = torch.tensor(initial, dtype=torch.float16, device="cuda").reshape(1, 1, nv, kd, vd)
    rows = []
    for t in range(2):
        q = [((i * 7 + t * 5) % 17 - 8) / 16 for i in range(nk * kd)]
        k = [((i * 11 + t * 3) % 19 - 9) / 16 for i in range(nk * kd)]
        v = [((i * 3 + t * 9) % 23 - 11) / 16 for i in range(nv * vd)]
        g = [-0.125 * (t + 1), -0.25 * (t + 1)]
        beta = [0.25, 0.5] if t == 0 else [0.375, 0.625]
        mixed = torch.tensor(q + k + v, dtype=torch.bfloat16, device="cuda").reshape(1, 1, -1)
        gt = torch.tensor(g, dtype=torch.float32, device="cuda").reshape(1, 1, nv)
        bt = torch.tensor(beta, dtype=torch.bfloat16, device="cuda").reshape(1, 1, nv)
        out = torch.empty((1, 1, nv, vd), dtype=torch.bfloat16, device="cuda")
        ext.cuda_recurrent_gated_delta_rule(mixed, gt, bt, state, out, nk, nv, kd, vd, None, False, None)
        torch.cuda.synchronize()
        rows.append({"q": q, "k": k, "v": v, "g": g, "beta": beta,
                     "output": out.float().cpu().reshape(-1).tolist(),
                     "state": state.float().cpu().reshape(-1).tolist()})
    fixture = {
        "schema": "qwen4-gdn-cuda-recurrence-f16-v1", "upstream_revision": PIN,
        "source": GDN_SOURCE, "source_sha256_lf": GDN_SHA256,
        "extension_sha256": sha256(Path(ext.__file__)),
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
        "dtypes": {"qkv": "bfloat16", "beta": "bfloat16", "g": "float32",
                   "state": "float16", "output": "bfloat16"},
        "key_heads": nk, "value_heads": nv, "key_dim": kd, "value_dim": vd,
        "initial_state": initial, "steps": rows,
    }
    data = json.dumps(fixture, allow_nan=False, separators=(",", ":"))
    with output.open("x", encoding="utf-8") as f:
        f.write(data)
    print("FIXTURE_COMPLETE", output, flush=True)


if __name__ == "__main__":
    main()
