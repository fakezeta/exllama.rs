#!/usr/bin/env python3
"""Summarize actual grouped-decode smoke and optional independent-lane controls."""
import argparse
import json
from pathlib import Path
import statistics


MODES = ("baseline", "cpu-embed", "long-pair", "long-pair-cpu")


def mismatches(a, b):
    if len(a) != len(b):
        raise ValueError("request count differs")
    result = []
    for i, (x, y) in enumerate(zip(a, b)):
        left, right = x["ids"], y["ids"]
        if left != right:
            index = next((j for j, pair in enumerate(zip(left, right)) if pair[0] != pair[1]), min(len(left), len(right)))
            result.append((i, index, len(left), len(right)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--independent", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    captured, means = {}, {}
    for mode in MODES:
        captured[mode], rates = [], []
        for run in range(args.repeats):
            path = args.directory / f"27B-{mode}-{run}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
            if not data.get("grouped_requested") or len(data["results"]) != 2:
                raise ValueError(f"{path}: expected two grouped requests")
            if "[init] cross-request decode batching enabled" not in log or "[batch] completed grouped decode lanes=2" not in log:
                raise ValueError(f"{path}: no completed two-lane batch")
            cpu = "experimental CPU embedding active" in log
            pair = "experimental paired gate/up GEMV dispatched" in log
            long_k = "experimental long-K FP32 GEMV 17408x5120 enabled (split=4)" in log
            if cpu != (mode in ("cpu-embed", "long-pair-cpu")) or pair != (mode in ("long-pair", "long-pair-cpu")) or long_k != pair:
                raise ValueError(f"{path}: unexpected dispatch flags")
            if any(r["usage"]["completion_tokens"] != 128 for r in data["results"]):
                raise ValueError(f"{path}: incomplete completion")
            captured[mode].append(data["results"])
            rates.append(data["tokens_per_second"])
            print(f"RUN {mode} {run} aggregate_tps={data['tokens_per_second']:.3f} peak_mib={data['peak_mib']} retained_mib={data['retained_mib']} grouped_at_least_once=True")
        means[mode] = statistics.mean(rates)
        print(f"TOTAL {mode} mean={means[mode]:.3f}")
        for run in range(1, args.repeats):
            print(f"REPEAT {mode} 0:{run} mismatches={mismatches(captured[mode][0], captured[mode][run])}")
    for mode in MODES[1:]:
        print(f"VERSUS_DEFAULT {mode} mean_change_pct={(means[mode]/means['baseline']-1)*100:.3f}")
        for run in range(args.repeats):
            print(f"COMPARE grouped baseline:{mode} run={run} mismatches={mismatches(captured['baseline'][run], captured[mode][run])}")
    if args.independent:
        for mode in MODES:
            for run in range(args.repeats):
                path = args.independent / f"27B-{mode}-{run}.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("grouped_requested"):
                    raise ValueError(f"{path}: independent control requested grouping")
                print(f"COMPARE independent:grouped {mode} run={run} mismatches={mismatches(data['results'], captured[mode][run])}")


if __name__ == "__main__":
    main()
