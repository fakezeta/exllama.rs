#!/usr/bin/env python3
"""Compare all eligible real long-K projections against pinned upstream."""
import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rust", type=Path)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    rust, upstream = (json.loads(path.read_text(encoding="utf-8")) for path in (args.rust, args.upstream))
    if (rust["k"], rust["n"]) != (upstream["k"], upstream["n"]):
        raise ValueError("different projection geometry")
    left, right = ({r["name"]: r for r in data["results"]} for data in (rust, upstream))
    if len(left) != 37 or left.keys() != right.keys():
        raise ValueError("missing, duplicate, or different projection names")
    worst, sum_squares, count = 0.0, 0.0, 0
    for name in sorted(left):
        a, b = left[name]["output"], right[name]["output"]
        if len(a) != rust["n"] or len(a) != len(b):
            raise ValueError(f"wrong output length: {name}")
        delta = [x - y for x, y in zip(a, b)]
        maximum = max(map(abs, delta))
        rms = math.sqrt(sum(x * x for x in delta) / len(delta))
        worst = max(worst, maximum)
        sum_squares += sum(x * x for x in delta)
        count += len(delta)
        print(f"{name} max={maximum:.9g} rms={rms:.9g} baseline_max={left[name]['baseline_max']:.9g}")
    print(f"ALL count={len(left)} elements={count} max={worst:.9g} rms={math.sqrt(sum_squares/count):.9g}")
    if worst >= 0.02:
        raise ValueError("upstream parity threshold exceeded")


if __name__ == "__main__":
    main()
