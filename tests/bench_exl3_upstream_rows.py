#!/usr/bin/env python3
"""Optional CUDA microbenchmark using an installed upstream ExLlamaV3 wheel.

Uses the actual packed weights, not a loaded model. No exllama.rs runtime
changes or Python dependency in the server. Compare four independent M=1
projections, auto-dispatched M=4, and the fastest compatible forced M=4 GEMM
shape (default grid). The same FP16 inputs and output dtype are used in each
leg. Round-robin real weights within each shape class to reduce L2 reuse.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from exllamav3.ext import exllamav3_ext as ext


def projections(shards):
    tensors = {key: shard for shard in shards for key in shard.keys()}
    groups = defaultdict(list)
    for key, shard in tensors.items():
        if not (key.startswith(("model.language_model.layers.", "model.layers."))
                or key == "lm_head.trellis") or not key.endswith(".trellis"):
            continue
        name = key.removesuffix(".trellis")
        if not all(name + suffix in tensors for suffix in (".suh", ".svh")):
            raise ValueError(f"missing sign tensors: {name}")
        kt, nt, words = shard.get_slice(key).get_shape()
        codebook = ("mul1" if name + ".mul1" in tensors
                    else "mcg" if name + ".mcg" in tensors else "3inst")
        groups[(kt * 16, nt * 16, words, codebook)].append(name)
    return tensors, groups


def samples(call, count, repeats=5):
    results = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for i in range(count):
            call(i)
        end.record()
        end.synchronize()
        results.append(start.elapsed_time(end) * 1000 / count)
    return median(results)


def benchmark(tensors, shape, names, cache_mib, iterations, dtype, device):
    k, n, words, cb = shape
    weight_bytes = (k // 16) * (n // 16) * words * 2
    desired = (cache_mib * 1024**2 + weight_bytes - 1) // weight_bytes
    count = min(len(names), max(1, desired))
    # Sample throughout the model rather than only the first layers.
    indices = [i * len(names) // count for i in range(count)]
    def load(name, suffix):
        key = name + suffix
        return tensors[key].get_tensor(key).to(device=device).contiguous()
    packed = [tuple(load(names[i], suffix) for suffix in (".trellis", ".suh", ".svh")) for i in indices]
    x = torch.randn((4, k), dtype=torch.float16, device=device)
    had = torch.empty_like(x)
    output = torch.empty((4, n), dtype=dtype, device=device)
    row_args = list(zip(x.split(1), had.split(1), output.split(1)))

    def launch(args, i, forced=0):
        a, h, out = args
        tr, suh, svh = packed[i % count]
        return ext.exl3_gemm(a, tr, out, suh, h, svh, forced, cb == "mcg", cb == "mul1", 0)

    def four_eager(i):
        for args in row_args:
            launch(args, i)

    batch_args = (x, had, output)
    def auto(i):
        return launch(batch_args, i)

    int_bits, fraction = divmod(words, 16)
    assert fraction in (0, 8), shape
    compatible = [s for s in range(1, ext.exl3_gemm_num_kernel_shapes() + 1)
                  if ext.exl3_gemm_shape_compat(s, 4, k, n, int_bits, fraction != 0)]
    # Warm up both paths and every shape before recording events. Shape
    # search uses the same cyclic weight set as the final measurements.
    codes = (launch(row_args[0], 0), auto(0))
    for i in range(max(8, count)):
        four_eager(i)
        auto(i)
    torch.cuda.synchronize()
    candidates = []
    for s in compatible:
        call = lambda i: launch(batch_args, i, s)
        if call(0) != s:
            raise RuntimeError(f"failed to force GEMM shape {s} for {shape}")
        candidates.append((samples(call, max(16, count), repeats=2), s))
    if not candidates:
        raise RuntimeError(f"no forced GEMM shape for {shape}")
    best_shape = min(candidates)[1]
    steps = count * max(1, (iterations + count - 1) // count)
    # Interleave the timed legs to avoid favoring one with warm GPU clocks.
    legs = [four_eager, auto, lambda i: launch(batch_args, i, best_shape)]
    # The Rust verifier currently reuses its vendored 32-row prefill tile.
    # Only measure the upstream equivalent if this release permits M=4 here.
    if 5 in compatible:
        legs.append(lambda i: launch(batch_args, i, 5))
    times = [[] for _ in legs]
    for rep in range(6):
        for delta in range(len(legs)):
            leg = (delta + rep) % len(legs)
            times[leg].append(samples(legs[leg], steps, repeats=1))

    four_eager(0)
    eager_out = output.float().clone()
    auto(0)
    batch_out = output.float().clone()
    if not torch.isfinite(eager_out).all().item() or not torch.isfinite(batch_out).all().item():
        raise RuntimeError(f"nonfinite projection result for {shape}")
    err = batch_out - eager_out
    argmax_matches = (batch_out.argmax(dim=-1) == eager_out.argmax(dim=-1)).sum().item()
    return dict(k=k, n=n, bpw=words / 16, codebook=cb, count=len(names),
                cycled=count, cycled_mib=round(count * weight_bytes / 1024**2, 1),
                representative=names[0], eager_dispatch=codes[0], batch_dispatch=codes[1],
                forced_shape=best_shape, four_eager_us=median(times[0]),
                auto_four_us=median(times[1]), forced_four_us=median(times[2]),
                prefill_tile_four_us=median(times[3]) if len(times) > 3 else None,
                max_abs=float(err.abs().max()), rel_rms=float(err.square().mean().sqrt() / eager_out.square().mean().sqrt()),
                argmax_matches=argmax_matches)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--cache-mib", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=48)
    parser.add_argument("--fp16-output", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.cache_mib <= 0 or args.iterations <= 0:
        parser.error("--cache-mib and --iterations must be positive")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(42)
    dtype = torch.float16 if args.fp16_output else torch.float32
    meta = dict(exllamav3=version("exllamav3"), torch=torch.__version__, gpu=torch.cuda.get_device_name(device),
                checkpoint=args.checkpoint.name, output=str(dtype), cache_mib=args.cache_mib, iterations=args.iterations,
                overrides={k: os.environ[k] for k in ("EXL3_GEMV", "EXL3_INT8_GEMV", "EXL3_FP32_GEMV") if k in os.environ})
    print(meta, flush=True)
    rows = []
    with ExitStack() as stack:
        shards = [stack.enter_context(safe_open(str(file), framework="pt", device="cpu"))
                  for file in sorted(args.checkpoint.glob("*.safetensors"))]
        tensors, groups = projections(shards)
        if not groups:
            raise ValueError("no packed text projections in checkpoint")
        print(f"{len(groups)} projection classes, {sum(map(len, groups.values()))} packed linears", flush=True)
        for shape, names in sorted(groups.items()):
            row = benchmark(tensors, shape, sorted(names), args.cache_mib, args.iterations, dtype, device)
            rows.append(row)
            print(json.dumps(row), flush=True)
            torch.cuda.empty_cache()
    # This is a linear-only estimate, not whole-model or server throughput.
    phases = ("four_eager_us", "auto_four_us", "forced_four_us")
    summary = {phase.replace("_us", "_ms"): sum(r["count"] * r[phase] for r in rows) / 1000
               for phase in phases}
    dispatch = Counter()
    for row in rows:
        dispatch[row["batch_dispatch"]] += row["count"]
    summary["auto_four_dispatch_counts"] = dict(dispatch)
    print("weighted:", json.dumps(summary), flush=True)
    args.json.write_text(json.dumps({"metadata": meta, "rows": rows, "weighted": summary}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
