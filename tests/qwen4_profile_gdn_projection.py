#!/usr/bin/env python3
"""Process-scoped CUDA trace for the opt-in Qwen4 standalone QKV probe.

Usage: EXLLAMA_UPSTREAM_ROOT=/path/to/upstream python \
  tests/qwen4_profile_gdn_projection.py CHECKPOINT MIXER_JSON OUTPUT_JSON TRACE_JSON
Runs the same projection once. The trace is diagnostic, not a mixer parity test.
"""
import os
import runpy
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 5:
        raise SystemExit("usage: qwen4_profile_gdn_projection.py CHECKPOINT MIXER_JSON OUTPUT_JSON TRACE_JSON")
    trace = Path(sys.argv.pop())
    if trace.exists():
        raise RuntimeError("choose a fresh trace path")
    import torch
    from torch.profiler import ProfilerActivity, profile

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    script = Path(__file__).with_name("qwen4_upstream_gdn_projection.py")
    sys.argv[0] = os.fspath(script)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        runpy.run_path(os.fspath(script), run_name="__main__")
    prof.export_chrome_trace(str(trace))
    print("TRACE_COMPLETE", trace, flush=True)


if __name__ == "__main__":
    main()
