#!/usr/bin/env python3
"""Run >16 overlapping HTTP requests through a one-context paged KV arena."""

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import threading
import time
from pathlib import Path

from check_fla_server_prompts import fetch, request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--port", type=int, default=19763)
    p.add_argument("--requests", type=int, default=20, choices=range(17, 33))
    p.add_argument("--ram-mib", type=int, help="test pinned RAM restore instead of replay")
    args = p.parse_args()
    if args.ram_mib is not None and args.ram_mib < 1:
        p.error("--ram-mib must be positive")
    ram_flags = [] if args.ram_mib is None else ["--kv-offload-ram", str(args.ram_mib)]
    root = f"http://127.0.0.1:{args.port}"
    try:
        fetch(root + "/health", timeout=1)
    except OSError:
        pass
    else:
        p.error("benchmark port already in use")
    args.output.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("EXLLAMA_")}
    env["EXLLAMA_DEBUG"] = "1"
    prompts = [
        "The archive contains this repeated word:" + word * 1800
        + "\nNow write a story about a clockmaker who discovers a clock that runs backward."
        " Begin immediately with the story."
        for word in (" apple", " clock")
    ]
    stderr = args.output / "server.stderr.log"
    with stderr.open("wb") as log:
        proc = subprocess.Popen([
            str(args.server.resolve(strict=True)), "--model", str(args.model), "--compute", "gpu",
            "--gpu-weight-mode", "packed", "--kv-cache-quant", "4:6", "--threads", "10",
            "--kv-cache-pages", "8", "--kv-evict-quantum", "1",
            "--context-size", "2048", "--host", "127.0.0.1", "--port", str(args.port),
            *ram_flags,
        ], env=env, stdout=subprocess.DEVNULL, stderr=log)
        try:
            deadline = time.monotonic() + 180
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if fetch(root + "/health", timeout=2).get("status") == "ok":
                        break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"server did not start: {stderr}")

            def run(i):
                resp, tokens = request(root, prompts[i % len(prompts)], 3)
                pt = resp["usage"]["prompt_tokens"]
                if pt <= 1792 or pt + 3 > 2048 or len(tokens) != 3:
                    raise RuntimeError(f"unexpected workload: {resp['usage']}")
                choice = resp["choices"][0]
                return (pt, choice["finish_reason"], choice["message"], tokens)

            baseline = [run(i) for i in range(len(prompts))]
            ready = threading.Barrier(args.requests)

            def concurrent_run(i):
                ready.wait(timeout=15)
                result = run(i)
                if result != baseline[i % len(prompts)]:
                    raise AssertionError(f"request {i} differed from its baseline")
                return result

            start = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(args.requests) as group:
                results = list(group.map(concurrent_run, range(args.requests)))
            elapsed = time.monotonic() - start
            (args.output / "responses.json").write_text(json.dumps(results), encoding="utf-8")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    log_text = stderr.read_text(encoding="utf-8", errors="replace")
    evictions = log_text.count("[kv-replay] evicting")
    if evictions < args.requests:
        raise AssertionError(f"expected actual contention; observed {evictions} evictions")
    restores = re.findall(r"\[kv-ram\] restored prefix: copy-out ([\d.]+)ms, restore ([\d.]+)ms", log_text)
    replays = [float(ms) for ms in re.findall(r"\[kv-replay\] rebuilt prefix in ([\d.]+)ms", log_text)]
    if args.ram_mib is not None:
        if len(restores) != evictions or replays:
            raise AssertionError(f"expected all evictions to restore from RAM: {len(restores)} restores, {len(replays)} replays")
        print(f"median pinned copy-out {statistics.median(float(a) for a, _ in restores):.3f}ms; "
              f"median restore {statistics.median(float(b) for _, b in restores):.3f}ms")
    elif len(replays) == evictions:
        print(f"median token replay {statistics.median(replays):.3f}ms")
    print(f"{args.requests} concurrent requests, {evictions} evictions in {elapsed:.2f}s, "
          f"{[row[0] for row in baseline]} prompt tokens; all outputs and logprobs matched")


if __name__ == "__main__":
    main()
