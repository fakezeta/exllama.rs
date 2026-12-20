#!/usr/bin/env python3
"""Summarize matched 27B long-prompt serving and sampled memory artifacts."""
import argparse
import json
from pathlib import Path
import re
import statistics


MODES = ("baseline", "cpu-embed", "long-pair-s4", "long-pair-cpu-s4")


def first_difference(a, b):
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    captured, rates, prompts = {}, {}, set()
    for mode in MODES:
        captured[mode], rates[mode] = [], []
        for run in range(args.repeats):
            path = args.directory / f"27B-{mode}-{run}.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
            if data.get("mtp") or not data.get("long_context") or data.get("context_size") != 4096 or len(data["results"]) != 1:
                raise ValueError(f"{path}: unexpected workload")
            result = data["results"][0]
            prompts.add(result["usage"]["prompt_tokens"])
            if result["usage"]["prompt_tokens"] < 1000 or result["usage"]["completion_tokens"] != 128 or result["reason"] != "length":
                raise ValueError(f"{path}: incomplete or short workload")
            lines = re.findall(r"\[done\].*?\(([\d.]+) tok/s\).*?\(prefill ([\d.]+)s, decode ([\d.]+)s\)", log)
            if len(lines) != 2:
                raise ValueError(f"{path}: expected warmup and timed completion")
            rate, prefill, decode = map(float, lines[1])
            pair = "experimental paired gate/up GEMV dispatched" in log
            long_k = "experimental long-K FP32 GEMV 17408x5120 enabled (split=4)" in log
            cpu = "experimental CPU embedding active" in log
            if pair != (mode in ("long-pair-s4", "long-pair-cpu-s4")) or long_k != pair or cpu != (mode in ("cpu-embed", "long-pair-cpu-s4")):
                raise ValueError(f"{path}: dispatch mismatch")
            samples = data.get("memory_samples") or []
            systems = [sample["host_system"] for sample in samples if sample.get("host_system")]
            if not systems or not any(sample.get("host_process") for sample in samples):
                raise ValueError(f"{path}: missing memory samples")
            min_free = min(sample["available_phys"] for sample in systems) / 1048576
            rates[mode].append(rate)
            captured[mode].append(result)
            print(f"RUN {mode} {run} prompt={result['usage']['prompt_tokens']} rate={rate:.2f} prefill_s={prefill:.2f} decode_s={decode:.2f} gpu_peak_mib={data['peak_mib']} host_min_free_mib={min_free:.0f} samples={len(samples)}")
        print(f"TOTAL {mode} mean_rate={statistics.mean(rates[mode]):.3f}")
        for run in range(1, args.repeats):
            print(f"REPEAT {mode} 0:{run} first_id_difference={first_difference(captured[mode][0]['ids'],captured[mode][run]['ids'])} logprobs_equal={captured[mode][0]['logprobs']==captured[mode][run]['logprobs']}")
    if len(prompts) != 1:
        raise ValueError(f"prompt token counts differ: {prompts}")
    for mode in MODES[1:]:
        print(f"VERSUS_DEFAULT {mode} mean_change_pct={(statistics.mean(rates[mode])/statistics.mean(rates['baseline'])-1)*100:.3f}")
        for run in range(args.repeats):
            print(f"COMPARE baseline:{mode} run={run} first_id_difference={first_difference(captured['baseline'][run]['ids'],captured[mode][run]['ids'])}")


if __name__ == "__main__":
    main()
