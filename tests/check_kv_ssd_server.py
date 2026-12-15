#!/usr/bin/env python3
"""Exercise text KV restart reuse and parked SSD restore on a CUDA server."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from check_fla_server_prompts import fetch, request

PROMPT = ("The archive contains this repeated word:" + " apple" * 880
          + "\nNow write a story about a clockmaker finding a clock that runs backward."
            " Begin immediately with the story.")


@contextmanager
def server(args, label, mode="4:6", cache=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith("EXLLAMA_")}
    env["EXLLAMA_DEBUG"] = "1"
    flags = ["--kv-offload-disk", f"{args.cache}:1"] if cache else []
    if args.mtp:
        flags += ["--mtp"]
    log = args.output / f"{label}.stderr.log"
    with log.open("wb") as stderr:
        proc = subprocess.Popen([
            str(args.server), "--model", str(args.model), "--compute", "gpu",
            "--gpu-weight-mode", "packed", "--kv-cache-quant", mode, "--threads", "10",
            "--kv-cache-pages", "4", "--kv-evict-quantum", "1", "--context-size", "1024",
            "--host", "127.0.0.1", "--port", str(args.port), *flags,
        ], env=env, stdout=subprocess.DEVNULL, stderr=stderr)
        try:
            cutoff = time.monotonic() + 300
            while proc.poll() is None and time.monotonic() < cutoff:
                try:
                    if fetch(args.root + "/health", timeout=2).get("status") == "ok":
                        break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"server did not start: {log}")
            yield log
        finally:
            # Intentional process termination: a fresh process must take the
            # OS-released directory lock, with no inherited in-memory index.
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def run(root, max_tokens):
    resp, tokens = request(root, PROMPT, max_tokens)
    pt = resp["usage"]["prompt_tokens"]
    if not 768 < pt <= 1024 - max_tokens or len(tokens) != max_tokens:
        raise AssertionError(f"unexpected workload: {resp['usage']}")
    choice = resp["choices"][0]
    return (pt, choice["finish_reason"], choice["message"], tokens)


def read(log):
    return log.read_text(encoding="utf-8", errors="replace")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--port", type=int, default=19764)
    p.add_argument("--mtp", action="store_true", help="also persist and validate draft state (needs an MTP checkpoint)")
    args = p.parse_args()
    args.server = args.server.resolve(strict=True)
    args.root = f"http://127.0.0.1:{args.port}"
    try:
        fetch(args.root + "/health", timeout=1)
    except OSError:
        pass
    else:
        p.error("test port already in use")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    args.cache = args.output / "cache"

    saved = "[kv-ssd] saved text prefill"
    restored = "[kv-ssd] restored text prefill"
    with server(args, "uncached", cache=False):
        expected = run(args.root, 16)
        short = run(args.root, 3)
    with server(args, "populate") as log:
        assert run(args.root, 16) == expected, "SSD save changed output or logprobs"
    assert saved in read(log) and restored not in read(log), "first request must prefill and save"
    (record,) = args.cache.glob("*.kv")

    with server(args, "reopened") as log:
        assert run(args.root, 16) == expected, "restart changed output or logprobs"
        barrier = threading.Barrier(4)

        def concurrent_run(_):
            barrier.wait(timeout=15)
            return run(args.root, 3)

        with concurrent.futures.ThreadPoolExecutor(4) as group:
            results = list(group.map(concurrent_run, range(4)))
        assert all(result == short for result in results), "parked SSD restore changed output or logprobs"
    replay_log = read(log)
    assert restored in replay_log and "[prompt]" not in replay_log, "restart must use persisted prefill"
    evictions = replay_log.count("[kv-replay] evicting")
    parked = replay_log.count("[kv-ssd] restored parked text prefix")
    assert evictions >= 4 and parked == evictions, f"expected SSD restores under contention: {parked}/{evictions}"

    with server(args, "different-kv", mode="8") as log:
        run(args.root, 16)
    assert restored not in read(log) and saved in read(log), "different KV geometry must miss"

    with record.open("r+b") as f:
        f.seek(-1, os.SEEK_END)
        last = f.read(1)
        f.seek(-1, os.SEEK_END)
        f.write(bytes([last[0] ^ 1]))
    with server(args, "corrupt-record") as log:
        assert run(args.root, 16) == expected, "checksum fallback changed output or logprobs"
    assert restored not in read(log) and saved in read(log), "corrupt record must miss and be recomputed"
    (args.output / "response.json").write_text(json.dumps(expected), encoding="utf-8")
    print(f"Fresh-process SSD hit for {expected[0]} prompt tokens; {parked} parked restores; "
          "identical outputs/logprobs; stale and corrupt records missed.")


if __name__ == "__main__":
    main()
