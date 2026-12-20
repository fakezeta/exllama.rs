#!/usr/bin/env python3
"""Summarize matched default/import/paired/long-K/combined HTTP serving runs."""
import argparse
import json
from pathlib import Path
import re
import statistics


MODES = ("baseline", "import-s4", "pair-s4", "long-k-s4", "long-pair-s4")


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
    parser.add_argument("--embedding", type=Path)
    parser.add_argument("--embedding-concurrent", type=Path)
    args = parser.parse_args()
    root = args.directory
    captured, means = {}, {}
    for mode in MODES:
        rates, captured[mode] = [], []
        for run in range(args.repeats):
            path = root / f"27B-{mode}-{run}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
            timings = [float(x) for x in re.findall(r"\[done\].*?\(([\d.]+) tok/s\)", log)]
            if len(data["results"]) != 3 or len(timings) != 4:
                raise ValueError(f"{path}: expected warmup and three timed requests")
            pair = "experimental paired gate/up GEMV dispatched" in log
            long_k = "experimental long-K FP32 GEMV 17408x5120 enabled (split=4)" in log
            if pair != (mode in ("pair-s4", "long-pair-s4")):
                raise ValueError(f"{path}: paired dispatch mismatch: {pair}")
            if long_k != (mode in ("long-k-s4", "long-pair-s4")):
                raise ValueError(f"{path}: long-K dispatch mismatch: {long_k}")
            captured[mode].append(data["results"])
            rates.extend(timings[1:])
            print(f"RUN {mode} {run} rates={timings[1:]} peak_mib={data['peak_mib']} paired={pair} long_k={long_k}")
        means[mode] = statistics.mean(rates)
        print(f"TOTAL {mode} mean={means[mode]:.3f} median={statistics.median(rates):.3f}")
        for run in range(1, args.repeats):
            logprob_diff = [i for i, (a, b) in enumerate(zip(captured[mode][0], captured[mode][run])) if a["logprobs"] != b["logprobs"]]
            print(f"REPEAT {mode} 0:{run} mismatches={mismatches(captured[mode][0], captured[mode][run])} logprob_differing_requests={logprob_diff}")
    for mode in MODES[:-1]:
        print(f"COMBINED_VS {mode} mean_change_pct={(means['long-pair-s4']/means[mode]-1)*100:.3f}")
        for run in range(args.repeats):
            print(f"COMPARE {mode}:long-pair-s4 run={run} mismatches={mismatches(captured[mode][run], captured['long-pair-s4'][run])}")
    if args.concurrent:
        print("CONCURRENT 27B independent lanes")
        captured, means = {}, {}
        for mode in ("import", "pair", "long-k", "long-pair"):
            captured[mode], rates = [], []
            for run in range(args.repeats):
                path = args.concurrent / f"27B-{mode}-s4-{run}.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
                if len(data["results"]) != 2:
                    raise ValueError(f"{path}: expected two concurrent requests")
                pair = "experimental paired gate/up GEMV dispatched" in log
                long_k = "experimental long-K FP32 GEMV 17408x5120 enabled (split=4)" in log
                if pair != (mode in ("pair", "long-pair")) or long_k != (mode in ("long-k", "long-pair")):
                    raise ValueError(f"{path}: dispatch mismatch: paired={pair}, long_k={long_k}")
                captured[mode].append(data["results"])
                rates.append(data["tokens_per_second"])
                print(f"RUN {mode} {run} aggregate_tps={data['tokens_per_second']:.3f} peak_mib={data['peak_mib']} retained_mib={data['retained_mib']}")
            means[mode] = statistics.mean(rates)
            print(f"TOTAL {mode} mean={means[mode]:.3f}")
            for run in range(1, args.repeats):
                print(f"REPEAT {mode} 0:{run} mismatches={mismatches(captured[mode][0], captured[mode][run])}")
        for mode in ("import", "pair", "long-k"):
            print(f"COMBINED_VS {mode} mean_change_pct={(means['long-pair']/means[mode]-1)*100:.3f}")
            for run in range(args.repeats):
                print(f"COMPARE {mode}:long-pair run={run} mismatches={mismatches(captured[mode][run], captured['long-pair'][run])}")
    if args.embedding:
        print("EMBEDDING 27B single request")
        captured, means = {}, {}
        modes = ("baseline", "cpu-embed", "long-pair-s4", "long-pair-cpu-s4")
        for mode in modes:
            captured[mode], rates = [], []
            for run in range(args.repeats):
                path = args.embedding / f"27B-{mode}-{run}.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
                timings = [float(x) for x in re.findall(r"\[done\].*?\(([\d.]+) tok/s\)", log)]
                if len(data["results"]) != 3 or len(timings) != 4:
                    raise ValueError(f"{path}: expected warmup and three timed requests")
                pair = "experimental paired gate/up GEMV dispatched" in log
                long_k = "experimental long-K FP32 GEMV 17408x5120 enabled (split=4)" in log
                cpu = "experimental CPU embedding active" in log
                if pair != (mode in ("long-pair-s4", "long-pair-cpu-s4")) or long_k != pair or cpu != (mode in ("cpu-embed", "long-pair-cpu-s4")):
                    raise ValueError(f"{path}: dispatch mismatch: paired={pair}, long_k={long_k}, cpu={cpu}")
                host = data["host_sampled_peak"]
                if not host or not host["working_set"] or not host["private"]:
                    raise ValueError(f"{path}: missing sampled host memory")
                captured[mode].append(data["results"])
                rates.extend(timings[1:])
                print(f"RUN {mode} {run} rates={timings[1:]} peak_mib={data['peak_mib']} host_working_mib={host['working_set']/1048576:.1f} host_private_mib={host['private']/1048576:.1f}")
            means[mode] = statistics.mean(rates)
            print(f"TOTAL {mode} mean={means[mode]:.3f} median={statistics.median(rates):.3f}")
            for run in range(1, args.repeats):
                print(f"REPEAT {mode} 0:{run} mismatches={mismatches(captured[mode][0], captured[mode][run])}")
        for mode in modes[:-1]:
            print(f"TRIPLE_VS {mode} mean_change_pct={(means['long-pair-cpu-s4']/means[mode]-1)*100:.3f}")
            for run in range(args.repeats):
                print(f"COMPARE {mode}:long-pair-cpu-s4 run={run} mismatches={mismatches(captured[mode][run], captured['long-pair-cpu-s4'][run])}")
    if args.embedding_concurrent:
        print("EMBEDDING 27B concurrent independent lanes")
        captured, means = {}, {}
        modes = ("baseline", "cpu-embed", "long-pair", "long-pair-cpu")
        for mode in modes:
            captured[mode], rates = [], []
            for run in range(args.repeats):
                path = args.embedding_concurrent / f"27B-{mode}-{run}.json"
                data = json.loads(path.read_text(encoding="utf-8"))
                log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
                if len(data["results"]) != 2:
                    raise ValueError(f"{path}: expected two concurrent requests")
                pair = "experimental paired gate/up GEMV dispatched" in log
                long_k = "experimental long-K FP32 GEMV 17408x5120 enabled (split=4)" in log
                cpu = "experimental CPU embedding active" in log
                if pair != (mode in ("long-pair", "long-pair-cpu")) or long_k != pair or cpu != (mode in ("cpu-embed", "long-pair-cpu")):
                    raise ValueError(f"{path}: dispatch mismatch: paired={pair}, long_k={long_k}, cpu={cpu}")
                host = data["host_after_requests"]
                if not host or not host["working_set"] or not host["private"]:
                    raise ValueError(f"{path}: missing post-request host memory")
                captured[mode].append(data["results"])
                rates.append(data["tokens_per_second"])
                print(f"RUN {mode} {run} aggregate_tps={data['tokens_per_second']:.3f} peak_mib={data['peak_mib']} retained_mib={data['retained_mib']} host_working_mib={host['working_set']/1048576:.1f} host_private_mib={host['private']/1048576:.1f}")
            means[mode] = statistics.mean(rates)
            print(f"TOTAL {mode} mean={means[mode]:.3f}")
            for run in range(1, args.repeats):
                print(f"REPEAT {mode} 0:{run} mismatches={mismatches(captured[mode][0], captured[mode][run])}")
        for mode in modes[:-1]:
            print(f"TRIPLE_VS {mode} mean_change_pct={(means['long-pair-cpu']/means[mode]-1)*100:.3f}")
            for run in range(args.repeats):
                print(f"COMPARE {mode}:long-pair-cpu run={run} mismatches={mismatches(captured[mode][run], captured['long-pair-cpu'][run])}")


if __name__ == "__main__":
    main()
