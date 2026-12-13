#!/usr/bin/env python3
"""Matched CUDA KV A/B on an idle NVIDIA board, using only the Python stdlib."""

import argparse
import json
import os
import re
import statistics
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from check_fla_server_prompts import fetch, request

MODES = ("fp16", "2", "3", "4", "5", "6", "7", "8", "4:6")
SMI = ("nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits")
DONE = re.compile(r"^\[done\] (\d+) tokens .*?\(([\d.]+) tok/s\).*?\(prefill ([\d.]+)s, decode ([\d.]+)s\)", re.M)


@contextmanager
def server(args, model, mode, stderr_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("EXLLAMA_")}
    env["EXLLAMA_CUDA_GRAPH"] = "0"
    with stderr_path.open("wb") as stderr:
        proc = subprocess.Popen([
            str(args.server), "--model", str(model), "--compute", "gpu",
            "--gpu-weight-mode", "packed", "--kv-cache-quant", mode,
            "--context-size", str(args.context), "--threads", "10",
            "--host", "127.0.0.1", "--port", str(args.port),
        ], env=env, stdout=subprocess.DEVNULL, stderr=stderr)
        try:
            deadline = time.monotonic() + args.startup_timeout
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if fetch(args.root + "/health", timeout=2).get("status") == "ok":
                        break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"server did not start: {stderr_path}")
            yield
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def run(args, model, mode, reference):
    tag = f"{model.name}-{mode.replace(':', '_')}"
    stderr = args.output / f"{tag}.stderr.log"
    samples = args.output / f"{tag}.vram.txt"
    with server(args, model, mode, stderr), samples.open("wb") as memory:
        idle = int(subprocess.check_output(SMI).strip())
        sampler = subprocess.Popen([*SMI, "-lms", "50"], stdout=memory)
        rows = []
        try:
            # Keep each run's raw response to allow independent drift analysis.
            for i in range(args.repeats + 1):
                offset = stderr.stat().st_size
                prompt = "Count from one to twenty." if i == 0 and args.short_warmup else args.prompt
                response, tokens = request(args.root, prompt, args.decode)
                (args.output / f"{tag}-{i}.json").write_text(json.dumps(response), encoding="utf-8")
                if i == 0 and args.short_warmup:
                    continue
                with stderr.open("rb") as f:
                    f.seek(offset)
                    log = f.read().decode("utf-8", errors="replace")
                done = DONE.findall(log)
                if not done:
                    raise RuntimeError(f"missing generation timing: {stderr}")
                ids = [t["token_id"] for t in tokens]
                generated, _, prefill, decode = map(float, done[-1])
                pt = response["usage"]["prompt_tokens"]
                if generated != len(ids) or not prefill or not decode:
                    raise RuntimeError(f"unexpected timing: {done[-1]}")
                rows.append((pt, ids, pt / prefill, generated / decode))
        finally:
            sampler.kill()
            sampler.wait()
    vram = [int(x) for x in samples.read_text().splitlines() if x.strip().isdigit()]
    if not vram:
        raise RuntimeError(f"no VRAM samples: {samples}")
    timed = rows if args.short_warmup else rows[1:]
    pt, ids = timed[0][:2]
    if reference and reference[0] != pt:
        raise RuntimeError("A/B prompt token count changed")
    ref_ids = reference[1] if reference else ids
    first = next((i + 1 for i, (a, b) in enumerate(zip(ref_ids, ids)) if a != b), None)
    if first is None and len(ids) != len(ref_ids):
        first = min(len(ids), len(ref_ids)) + 1
    summary = dict(model=model.name, mode=mode, context=args.context, prompt=pt, generated=len(ids),
                   prefill_tps=round(statistics.median(r[2] for r in timed), 2),
                   decode_tps=round(statistics.median(r[3] for r in timed), 2),
                   idle_mib=idle, sampled_peak_mib=max(vram), samples=len(vram),
                   repeatable=all(r[:2] == timed[0][:2] for r in rows) if len(rows) > 1 else None,
                   first_divergence=first if reference else None)
    if args.board_budget_mib is not None:
        summary.update(board_budget_mib=args.board_budget_mib, within_budget=max(vram) <= args.board_budget_mib)
    return (pt, ids), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--words", type=int, default=1024, help="repetitions of a one-token word")
    parser.add_argument("--decode", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--short-warmup", action="store_true", help="warm an inexpensive prompt before near-context probes")
    parser.add_argument("--board-budget-mib", type=int, help="report whether sampled board usage stayed under this threshold")
    parser.add_argument("--port", type=int, default=19753)
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--resume", action="store_true", help="skip recorded arms in the same output directory")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    if args.repeats < 1 or args.words < 1 or args.decode < 2 or args.words + args.decode + 80 > args.context:
        parser.error("use at least one repeat, a decode cap >= 2, and room for prompt + template + decode")
    if args.startup_timeout < 1 or (args.board_budget_mib is not None and args.board_budget_mib < 1):
        parser.error("startup timeout and board budget must be positive")
    if args.modes[0] != "fp16" or len(set(args.modes)) != len(args.modes):
        parser.error("modes must start with fp16 and have no duplicates")
    args.root = f"http://127.0.0.1:{args.port}"
    args.server = args.server.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    try:
        fetch(args.root + "/health", timeout=1)
    except OSError:
        pass
    else:
        parser.error("benchmark port is already in use")
    args.prompt = ("The archive contains this repeated word:" + " apple" * args.words
                   + "\nNow write a 300-word story about a clockmaker who discovers that one "
                     "of her clocks is counting backward. Start directly with the story.")
    settings = args.output / "settings.json"
    matched = dict(context=args.context, prompt=args.prompt, decode=args.decode,
                   repeats=args.repeats, short_warmup=args.short_warmup,
                   board_budget_mib=args.board_budget_mib)
    if settings.exists() and json.loads(settings.read_text(encoding="utf-8")) != matched:
        parser.error("resume settings differ from the original run")
    settings.write_text(json.dumps(matched), encoding="utf-8")
    summary = args.output / "summary.jsonl"
    seen = {}
    if args.resume and summary.exists():
        for line in summary.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("context", args.context) != args.context:
                parser.error("resume context differs from recorded context")
            seen[row["model"], row["mode"]] = row
    with summary.open("a", encoding="utf-8") as out:
        for model in args.models:
            reference = None
            for mode in args.modes:
                if (previous := seen.get((model.name, mode))) is not None:
                    if mode == "fp16" and "error" not in previous:
                        payload = json.loads((args.output / f"{model.name}-fp16-1.json").read_text(encoding="utf-8"))
                        reference = (previous["prompt"], [t["token_id"] for t in payload["choices"][0]["logprobs"]["content"]])
                    continue
                try:
                    result, row = run(args, model, mode, reference)
                    if mode == "fp16":
                        reference = result
                except (RuntimeError, OSError, ValueError) as err:
                    row = dict(model=model.name, mode=mode, error=str(err))
                line = json.dumps(row)
                print(line, flush=True)
                out.write(line + "\n")
                out.flush()


if __name__ == "__main__":
    main()
