#!/usr/bin/env python3
"""Compare long-K rehearsal outputs with the existing pinned-upstream fixture.

Timings use CUDA events around hot repeated calls and may include host idle and
allocation; they are not kernel-only timings or serving throughput.
"""
import argparse
import json
import math
from pathlib import Path
import statistics


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--synthetic-rust", type=Path)
    parser.add_argument("--synthetic-upstream", type=Path)
    args = parser.parse_args()
    if bool(args.synthetic_rust) != bool(args.synthetic_upstream):
        parser.error("provide both synthetic fixtures or neither")
    upstream = load(args.upstream)
    runs = [load(path) for path in args.runs]
    for path, run in zip(args.runs, runs):
        rows = [r for r in upstream["results"] if r["name"] == run["name"]]
        if len(rows) != 1:
            raise ValueError(f"missing unique upstream row for {run['name']}")
        row = rows[0]
        if (row["k"], row["n"], row["words"], row["codebook"]) != (run["k"], run["n"], 64, "mul1"):
            raise ValueError("projection layout mismatch")
        reference = row["output"]
        print(f"RUN {path} upstream_reuse_us={statistics.median(row['timings_us']):.3f}")
        for result in run["results"]:
            values = result["output"]
            if len(values) != len(reference):
                raise ValueError("projection output length mismatch")
            delta = [a-b for a, b in zip(values, reference)]
            print(f" split={result['split']} median_us={statistics.median(result['timings_us']):.3f} "
                  f"upstream_max={max(map(abs, delta)):.9g} "
                  f"upstream_rms={math.sqrt(sum(v*v for v in delta)/len(delta)):.9g} "
                  f"baseline_max={result['max_vs_baseline']:.9g}")
    if args.synthetic_rust:
        rust = load(args.synthetic_rust)
        upstream = load(args.synthetic_upstream)
        if not any("exl3_gemv_fp32_kernel" in name for name in upstream["kernel_names"]):
            raise ValueError("synthetic upstream FP32 kernel dispatch not confirmed")
        reference = upstream["output"]
        for name, values in [("host", rust["expected"])] + [
            (f"split-{row['split']}", row["output"]) for row in rust["results"]
        ]:
            if len(values) != len(reference) or not values:
                raise ValueError("synthetic projection output length mismatch")
            delta = [a-b for a, b in zip(values, reference)]
            print(f"SYNTH {name} upstream_max={max(map(abs, delta)):.9g} "
                  f"upstream_rms={math.sqrt(sum(v*v for v in delta)/len(delta)):.9g}")


if __name__ == "__main__":
    main()
