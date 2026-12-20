#!/usr/bin/env python3
"""Summarize matched long-K HTTP serving A/Bs and verify actual dispatch."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--concurrent", type=Path)
    args = parser.parse_args()
    root = args.directory
    for model in ("2B", "27B"):
        print("MODEL", model)
        captured = {}
        all_rates = {}
        for mode in ("baseline", "import-s4", "long-k-s4"):
            rates, peaks, captured[mode] = [], [], []
            for run in range(args.repeats):
                path = root / f"{model}-{mode}-{run}.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
                timings = [float(x) for x in re.findall(r"\[done\].*?\(([\d.]+) tok/s\)", log)]
                if len(data["results"]) != 3 or len(timings) != 4:
                    raise ValueError(f"{path}: expected warmup and three timed requests")
                long_dispatch = "experimental long-K FP32 GEMV 17408x5120 enabled (split=4)" in log
                if long_dispatch != (model == "27B" and mode == "long-k-s4"):
                    raise ValueError(f"{path}: unexpected long-K dispatch: {long_dispatch}")
                import_enabled = "experimental upstream FP32 4-bpw mul1 GEMV enabled" in log
                if import_enabled != (mode != "baseline"):
                    raise ValueError(f"{path}: unexpected import opt-in: {import_enabled}")
                rates.extend(timings[1:])
                peaks.append(data["peak_mib"])
                captured[mode].append(data["results"])
                print(f" RUN {mode} {run} rates={timings[1:]} peak_mib={data['peak_mib']} long_dispatch={long_dispatch}")
            all_rates[mode] = rates
            print(f" TOTAL {mode} mean={statistics.mean(rates):.3f} median={statistics.median(rates):.3f} peaks={peaks}")
            for run in range(1, args.repeats):
                differing_logprobs = [i for i, (left, right) in enumerate(zip(captured[mode][0], captured[mode][run])) if left["logprobs"] != right["logprobs"]]
                print(f" REPEAT {mode} 0:{run} mismatches={mismatches(captured[mode][0], captured[mode][run])} logprob_differing_requests={differing_logprobs}")
        for run in range(args.repeats):
            print(f" COMPARE run={run} import:long-k mismatches={mismatches(captured['import-s4'][run], captured['long-k-s4'][run])}")
            print(f" COMPARE run={run} baseline:long-k mismatches={mismatches(captured['baseline'][run], captured['long-k-s4'][run])}")
        print(f" LONG_K_VS_IMPORT_MEAN_PERCENT={(statistics.mean(all_rates['long-k-s4']) / statistics.mean(all_rates['import-s4']) - 1) * 100:.3f}")
    if args.concurrent:
        print("MODEL 27B CONCURRENT")
        captured = {}
        all_rates = {}
        for mode in ("import", "long-k"):
            captured[mode] = []
            all_rates[mode] = []
            for run in range(args.repeats):
                path = args.concurrent / f"27B-{mode}-s4-{run}.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
                if len(data["results"]) != 2:
                    raise ValueError(f"{path}: expected two concurrent requests")
                long_dispatch = "experimental long-K FP32 GEMV 17408x5120 enabled (split=4)" in log
                if long_dispatch != (mode == "long-k"):
                    raise ValueError(f"{path}: unexpected long-K dispatch: {long_dispatch}")
                captured[mode].append(data["results"])
                all_rates[mode].append(data["tokens_per_second"])
                print(f" RUN {mode} {run} aggregate_tps={data['tokens_per_second']:.3f} peak_mib={data['peak_mib']} retained_mib={data['retained_mib']}")
            for run in range(1, args.repeats):
                print(f" REPEAT {mode} 0:{run} mismatches={mismatches(captured[mode][0], captured[mode][run])}")
        for run in range(args.repeats):
            print(f" COMPARE run={run} import:long-k mismatches={mismatches(captured['import'][run], captured['long-k'][run])}")
        print(f" LONG_K_VS_IMPORT_MEAN_PERCENT={(statistics.mean(all_rates['long-k']) / statistics.mean(all_rates['import']) - 1) * 100:.3f}")


if __name__ == "__main__":
    main()
