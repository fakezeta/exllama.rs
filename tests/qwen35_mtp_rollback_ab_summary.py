#!/usr/bin/env python3
"""Summarize matched MTP-off / pre-fix / fixed rollback serving artifacts."""
import argparse
import json
from pathlib import Path
import re
import statistics

from qwen35_mtp_combo_summary import first_differences, mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    captured = {}
    for mode in ("off", "pre", "fixed"):
        rates, captured[mode] = [], []
        for run in range(args.repeats):
            path = args.root / f"{mode}-{run}" / "27B-cpu-embed-0.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
            timings = [float(x) for x in re.findall(r"\[done\].*?\(([\d.]+) tok/s\)", log)]
            stats = [tuple(map(int, x)) for x in re.findall(r"\[mtp\] accepted (\d+)/(\d+) draft tokens, (\d+) target batches, (\d+) cooldown steps", log)]
            if len(data["results"]) != 3 or len(timings) != 4:
                raise ValueError(f"{path}: expected warmup and three completions")
            if bool(data["mtp"]) != (mode != "off") or "experimental CPU embedding active" not in log:
                raise ValueError(f"{path}: incorrect MTP or embedding configuration")
            if mode != "off" and (len(stats) != 4 or any(s[1] == 0 or s[2] == 0 for s in stats) or "[init] MTP enabled on GPU" not in log or "packed verification admitted" not in log or "packed verification deferred" in log or "WDDM protection disabled" in log):
                raise ValueError(f"{path}: GPU MTP or guarded packed verification not confirmed")
            if mode == "off" and stats:
                raise ValueError(f"{path}: unexpected MTP work")
            captured[mode].append(data["results"])
            rates.extend(timings[1:])
            print(f"RUN {mode} {run} rates={timings[1:]} peak_mib={data['peak_mib']} stats={stats[1:]}")
        print(f"MEAN {mode} {statistics.mean(rates):.3f}")
    for run in range(args.repeats):
        for a, b in (("off", "pre"), ("off", "fixed"), ("pre", "fixed")):
            x, y = captured[a][run], captured[b][run]
            print(f"COMPARE {a}:{b} run={run} mismatches={mismatches(x, y)} first_top={first_differences(x, y)}")


if __name__ == "__main__":
    main()
