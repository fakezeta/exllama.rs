#!/usr/bin/env python3
"""Summarize MTP CPU-embedding A/B, validating actual drafting and dispatch."""
import argparse
import json
from pathlib import Path
import re
import statistics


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


def first_differences(a, b):
    differences = mismatches(a, b)
    details = []
    for request, index, _, _ in differences:
        if index >= len(a[request]["logprobs"]) or index >= len(b[request]["logprobs"]):
            details.append((request, index, "length mismatch"))
            continue
        left, right = (items[request]["logprobs"][index] for items in (a, b))
        def top(entry):
            return [(item["token_id"], round(item["logprob"], 6)) for item in entry["top_logprobs"][:2]]
        details.append((request, index, top(left), top(right)))
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--non-mtp", type=Path)
    parser.add_argument("--other-mtp", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--verify", choices=("packed", "eager"), default="packed")
    args = parser.parse_args()
    root = args.directory
    captured, means = {}, {}
    modes = ("cpu-embed", "long-pair-cpu-s4")
    for mode in modes:
        rates, captured[mode] = [], []
        for run in range(args.repeats):
            path = root / f"27B-{mode}-{run}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
            timings = [float(x) for x in re.findall(r"\[done\].*?\(([\d.]+) tok/s\)", log)]
            stats = [tuple(map(int, x)) for x in re.findall(r"\[mtp\] accepted (\d+)/(\d+) draft tokens, (\d+) target batches, (\d+) cooldown steps", log)]
            if not data.get("mtp") or data.get("mtp_verification", "packed") != args.verify or len(data["results"]) != 3 or len(timings) != 4 or len(stats) != 4:
                raise ValueError(f"{path}: expected GPU MTP warmup and three timed requests")
            if "[init] MTP enabled on GPU" not in log:
                raise ValueError(f"{path}: GPU MTP not confirmed")
            if args.verify == "packed" and ("packed verification admitted" not in log or "packed verification deferred" in log):
                raise ValueError(f"{path}: packed verification admission not confirmed")
            if any(proposed <= 0 or (batches <= 0 if args.verify == "packed" else batches != 0) for _, proposed, batches, _ in stats):
                raise ValueError(f"{path}: unexpected draft/verification work")
            pair = "experimental paired gate/up GEMV dispatched" in log
            long_k = "experimental long-K FP32 GEMV 17408x5120 enabled (split=4)" in log
            if "experimental CPU embedding active" not in log or pair != (mode != "cpu-embed") or long_k != pair:
                raise ValueError(f"{path}: unexpected dispatch flags")
            captured[mode].append(data["results"])
            rates.extend(timings[1:])
            print(f"RUN {mode} {run} rates={timings[1:]} peak_mib={data['peak_mib']} mtp_stats={stats[1:]}")
        means[mode] = statistics.mean(rates)
        print(f"TOTAL {mode} mean={means[mode]:.3f} median={statistics.median(rates):.3f}")
        for run in range(1, args.repeats):
            print(f"REPEAT {mode} 0:{run} mismatches={mismatches(captured[mode][0], captured[mode][run])}")
    print(f"COMBINED_VS_CPU_MTP mean_change_pct={(means[modes[1]]/means[modes[0]]-1)*100:.3f}")
    for run in range(args.repeats):
        print(f"COMPARE MTP cpu:combined run={run} mismatches={mismatches(captured[modes[0]][run], captured[modes[1]][run])}")
        if args.non_mtp:
            for mode in modes:
                control = json.loads((args.non_mtp / f"27B-{mode}-{run}.json").read_text(encoding="utf-8"))
                if control.get("mtp"):
                    raise ValueError("non-MTP fixture unexpectedly had MTP enabled")
                print(f"COMPARE no-MTP:MTP {mode} run={run} mismatches={mismatches(control['results'], captured[mode][run])} first_top={first_differences(control['results'], captured[mode][run])}")
        if args.other_mtp:
            for mode in modes:
                control = json.loads((args.other_mtp / f"27B-{mode}-{run}.json").read_text(encoding="utf-8"))
                if not control.get("mtp") or control.get("mtp_verification", "packed") == args.verify:
                    raise ValueError("other MTP fixture is not the other verification mode")
                print(f"COMPARE other-MTP:MTP {mode} run={run} mismatches={mismatches(control['results'], captured[mode][run])} first_top={first_differences(control['results'], captured[mode][run])}")


if __name__ == "__main__":
    main()
