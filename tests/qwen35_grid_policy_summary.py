#!/usr/bin/env python3
"""Summarize matched fixed-grid serving A/Bs; logs contain sampled whole-GPU peaks."""
import argparse
import json
from pathlib import Path
import re
import statistics


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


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
    args = parser.parse_args()
    root = args.directory
    for model in ("2B", "27B"):
        print("MODEL", model)
        captured = {}
        for mode in ("baseline", "grid-32", "grid-36"):
            rates, peaks, captured[mode] = [], [], []
            for run in range(args.repeats):
                path = root / f"{model}-{mode}-{run}.json"
                data = load(path)
                log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
                timings = [float(x) for x in re.findall(r"\[done\].*?\(([\d.]+) tok/s\)", log)]
                if len(timings) != len(data["results"]) + 1 or len(data["results"]) != 3:
                    raise ValueError(f"{path}: expected warmup and three timed requests")
                policy = re.findall(r"experimental fixed GEMM 5120x1024 5-bpw FP16 output: shape=2 grid=(\d+)", log)
                if mode == "baseline" and policy:
                    raise ValueError(f"{path}: baseline unexpectedly used fixed grid")
                if model == "27B" and mode != "baseline" and policy != [mode.split("-")[1]]:
                    raise ValueError(f"{path}: missing or unexpected fixed-grid dispatch {policy}")
                rates.extend(timings[1:])
                peaks.append(data["peak_mib"])
                captured[mode].append(data["results"])
                print(f" RUN {mode} {run} rates={timings[1:]} peak_mib={data['peak_mib']} policy={policy}")
            print(f" TOTAL {mode} mean={statistics.mean(rates):.3f} median={statistics.median(rates):.3f} peaks={peaks}")
            for run in range(1, args.repeats):
                differing_logprobs = [i for i, (left, right) in enumerate(zip(captured[mode][0], captured[mode][run])) if left["logprobs"] != right["logprobs"]]
                print(f" REPEAT {mode} 0:{run} mismatches={mismatches(captured[mode][0], captured[mode][run])} logprob_differing_requests={differing_logprobs}")
        for run in range(args.repeats):
            for mode in ("grid-32", "grid-36"):
                print(f" COMPARE run={run} baseline:{mode} mismatches={mismatches(captured['baseline'][run], captured[mode][run])}")


if __name__ == "__main__":
    main()
