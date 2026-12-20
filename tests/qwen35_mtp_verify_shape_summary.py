#!/usr/bin/env python3
"""Summarize matched four-row verification shape screens (not serving timings)."""
import argparse
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.runs:
        data = json.loads(path.read_text(encoding="utf-8"))
        if len(data["results"]) != 4:
            raise ValueError(f"{path}: expected four projections")
        for row in data["results"]:
            modes = {v["mode"]: v for v in row["results"]}
            if set(modes) != {"auto", "gemm4", "gemv"}:
                raise ValueError("unexpected dispatch modes")
            reference = modes["auto"]["output"]
            for name in ("auto", "gemm4", "gemv"):
                values = modes[name]["output"]
                if len(values) != len(reference):
                    raise ValueError("output length mismatch")
                maximum = max(abs(a - b) for a, b in zip(values, reference))
                print(f"{path.name} {row['name']} {name} median_us={statistics.median(modes[name]['timings_us']):.3f} max_vs_auto={maximum:.9g}")


if __name__ == "__main__":
    main()
