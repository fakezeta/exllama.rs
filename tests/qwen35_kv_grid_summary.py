#!/usr/bin/env python3
"""Summarize isolated layer-27 grid probes and the f32-weight/f64-dot references."""
import argparse
import json
import math
from pathlib import Path
import struct


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    for projection in ("k", "v"):
        reference = load(root / f"{projection}-f64.json")["output"]
        results = {}
        print(f"PROJECTION {projection}")
        for grid in (32, 36):
            outputs = []
            for run in range(3):
                rows = load(root / f"gpu-grid{grid}-r{run}.json")["results"]
                row = next(r for r in rows if r["name"].endswith(f".{projection}_proj"))
                if row["capture_differing"]:
                    raise ValueError(f"grid {grid} run {run} differs from captured projection")
                outputs.append(row["output"])
            if not all(output == outputs[0] for output in outputs[1:]):
                raise ValueError(f"grid {grid}: fresh-process outputs differ")
            values = outputs[0]
            if len(values) != len(reference) or not values:
                raise ValueError("reference and projection sizes differ")
            errors = [value - ref for value, ref in zip(values, reference)]
            half_equal = sum(
                value == struct.unpack("<e", struct.pack("<e", ref))[0]
                for value, ref in zip(values, reference)
            )
            print(
                f"grid={grid} max={max(map(abs, errors)):.9g} "
                f"rms={math.sqrt(sum(e * e for e in errors) / len(errors)):.9g} "
                f"mae={sum(map(abs, errors)) / len(errors):.9g} "
                f"f16_rounded_matches={half_equal}/{len(values)}"
            )
            results[grid] = values
        left, right = results[32], results[36]
        print(
            f"grid_differing={sum(a != b for a, b in zip(left, right))} "
            f"max={max(abs(a - b) for a, b in zip(left, right)):.9g} "
            f"closer_32={sum(abs(a-r) < abs(b-r) for a, b, r in zip(left, right, reference))} "
            f"closer_36={sum(abs(a-r) > abs(b-r) for a, b, r in zip(left, right, reference))}"
        )


if __name__ == "__main__":
    main()
