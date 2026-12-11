#!/usr/bin/env python3
"""Opt-in real-server CUDA FLA prompt A/B; uses only the Python standard library."""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen


FLA_MARKER = "Flash Linear Attention prefill active"
BOUNDARIES = (31, 32, 33, 63, 64, 65)


def realistic_cases():
    report = (
        "The station measured wind and rain at dawn. The night team recorded three readings "
        "and checked that the rain gauge was level. A manual inspection found no debris or "
        "leaks. The team entered the measurements before replacing the battery."
    )

    def long_prompt(count):
        entries = [f"Entry {i}: {report}" for i in range(1, count + 1)]
        entries[count // 2] += " The maintenance code for the east gauge was ORCHID-47."
        return "\n".join(entries) + (
            "\nUsing only the notes, give the east gauge maintenance code, then write "
            "two brief sentences describing the checks the team performed."
        )

    return {
        "arithmetic": (
            "A bookstore ordered 18 boxes with 24 books per box. On Monday it sold one quarter "
            "of the books. On Tuesday it sold 37 more and returned 11 damaged books to the "
            "supplier. Explain the arithmetic briefly and write the number left on its own line."
        ),
        "code": (
            "Write a Rust function using only the standard library that takes a slice of i32 "
            "and returns the second-largest distinct value as an Option<i32>. It must do one "
            "pass, use constant extra space, and handle an empty slice and repeated maxima. "
            "Give the code first, then two test examples."
        ),
        "structured": (
            "Classify these support requests as billing, delivery, or account: a duplicate "
            "charge on the invoice; a package marked delivered but missing; a reset link that "
            "expired. Return a JSON array with one object per request, keyed by request and "
            "category. Do not wrap the array in Markdown."
        ),
        "multilingual": (
            "Scrivi tre frasi in italiano sulla manutenzione di una bicicletta dopo la pioggia. "
            "Poi traduci solo la prima frase in giapponese. Usa un tono pratico e amichevole. "
            "\u65e5\u672c\u8a9e\u306e\u7ffb\u8a33\u306f\u6700\u5f8c\u306b\u66f8\u3044\u3066\u304f\u3060\u3055\u3044\u3002"
        ),
        "story": (
            "Write the opening of a quiet science-fiction story in which a wheelchair repair "
            "technician finds a field notebook from an astronaut in a closed library. Begin "
            "with a concrete physical detail. Do not explain how the notebook got there yet."
        ),
        "retrieval_medium": long_prompt(24),
        "retrieval_long": long_prompt(84),
    }


def fetch(url, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    with urlopen(Request(url, data=data, headers={"Content-Type": "application/json"}), timeout=timeout) as f:
        return json.load(f)


@contextmanager
def server(args, mode, root, logs):
    env = os.environ.copy()
    for key in ("EXLLAMA_BATCHED_PREFILL", "EXLLAMA_PACKED_BATCHED_PREFILL", "EXLLAMA_FLASH_ATTN",
                "EXLLAMA_PACKED_EXACT", "EXLLAMA_PACKED_INT8", "EXLLAMA_PACKED_F16",
                "EXLLAMA_PACKED_GEMV_CFG", "EXLLAMA_DISABLE_FUSED", "EXLLAMA_PACKED_DP4A"):
        env.pop(key, None)
    if mode == "fla":
        env.pop("EXLLAMA_FLASH_LINEAR_ATTN", None)
    else:
        env["EXLLAMA_FLASH_LINEAR_ATTN"] = "0"
    env.update(EXLLAMA_CUDA_GRAPH="0", EXLLAMA_PACKED_FP16_ACTIVATIONS="0")
    err = logs / f"{mode}.stderr.log"
    with err.open("wb") as stderr, (logs / f"{mode}.stdout.log").open("wb") as stdout:
        p = subprocess.Popen([
            str(args.server), "--model", str(args.model), "--compute", "gpu",
            "--gpu-weight-mode", "packed", "--context-size", str(args.context),
            "--host", "127.0.0.1", "--port", str(args.port),
        ], env=env, stdout=stdout, stderr=stderr)
        try:
            deadline = time.monotonic() + 240
            while p.poll() is None and time.monotonic() < deadline:
                try:
                    if fetch(root + "/health", timeout=2).get("status") == "ok":
                        break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError(f"server did not start: {err}")
            yield err
        finally:
            if p.poll() is None:
                p.kill()
            p.wait()


def request(root, prompt, max_tokens):
    response = fetch(root + "/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}], "enable_thinking": False,
        "temperature": 0.0, "seed": 42, "max_tokens": max_tokens,
        "logprobs": True, "top_logprobs": 3,
    })
    choice = response["choices"][0]
    tokens = choice["logprobs"]["content"]
    if not tokens or len(tokens) != response["usage"]["completion_tokens"]:
        raise ValueError(f"unexpected completion/logprobs: {response}")
    for t in tokens:
        if not isinstance(t["logprob"], (int, float)) or not math.isfinite(t["logprob"]):
            raise ValueError(f"non-finite chosen logprob: {t}")
    return response, tokens


def calibrate(root):
    cases = {}
    for target in BOUNDARIES:
        words = max(1, target - 12)
        for _ in range(8):
            prompt = "Continue:" + " apple" * words
            response, _ = request(root, prompt, 1)
            delta = target - response["usage"]["prompt_tokens"]
            if not delta:
                cases[f"boundary_{target}"] = prompt
                break
            words = max(1, words + delta)
        else:
            raise ValueError(f"could not calibrate a {target}-token prompt")
    return cases


def record(root, mode, name, prompt, err, logs, repeats, max_tokens):
    rows = []
    for n in range(repeats):
        offset = err.stat().st_size
        response, tokens = request(root, prompt, max_tokens)
        (logs / f"{mode}-{name}-{n + 1}.json").write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")
        pt = response["usage"]["prompt_tokens"]
        if name.startswith("boundary_") and pt != int(name.split("_")[1]):
            raise AssertionError(f"{mode}/{name}: calibrated prompt changed to {pt} tokens")
        with err.open("rb") as f:
            f.seek(offset)
            new_log = f.read().decode("utf-8", errors="replace")
        match = re.search(rf"^\[prompt\] {pt}/{pt} tokens\s+\(([0-9.]+) tok/s\)", new_log, re.MULTILINE)
        if match is None:
            raise RuntimeError(f"missing synchronized prompt timing for {mode}/{name}/{n + 1}")
        c = response["choices"][0]
        rows.append((pt, c["finish_reason"], c["message"], tokens, float(match[1])))
    if any(row[:4] != rows[0][:4] for row in rows[1:]):
        raise AssertionError(f"{mode}/{name}: identical requests were not repeatable")
    return rows[0], statistics.median(row[4] for row in rows)


def compare(name, ref, fla):
    (rp, rf, rm, rt, _), rs = ref
    (fp, ff, fm, ft, _), fs = fla
    if rp != fp:
        raise AssertionError(f"{name}: prompt count changed: {rp}/{fp}")
    same_prefix = 0
    delta = 0.0
    for a, b in zip(rt, ft):
        if a["token_id"] != b["token_id"]:
            break
        same_prefix += 1
        delta = max(delta, abs(a["logprob"] - b["logprob"]))
    parity = same_prefix == len(rt) == len(ft) and rf == ff and rm == fm
    if rp < 32 and (not parity or rt != ft):
        raise AssertionError(f"{name}: below-threshold fallback differed")
    result = dict(case=name, prompt=rp, completion_ref=len(rt), completion_fla=len(ft),
                  greedy_parity=parity, shared_prefix=same_prefix, max_shared_logprob_delta=delta,
                  reference_prefill_tps=rs, fla_prefill_tps=fs)
    if same_prefix < min(len(rt), len(ft)):
        result["first_difference"] = [rt[same_prefix], ft[same_prefix]]
    print(json.dumps(result, ensure_ascii=True), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True, type=lambda s: Path(s).resolve())
    p.add_argument("--model", required=True, type=lambda s: Path(s).resolve())
    p.add_argument("--output", type=Path, default=Path("fla-server-prompts-" + time.strftime("%Y%m%d-%H%M%S")))
    p.add_argument("--port", type=int, default=18113)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--decode", type=int, default=48)
    p.add_argument("--require-greedy-parity", action="store_true")
    args = p.parse_args()
    if args.repeats < 2 or args.decode < 2:
        p.error("use at least two repeats and two decode steps")
    args.output.mkdir(parents=True, exist_ok=False)
    root = f"http://127.0.0.1:{args.port}"
    try:
        fetch(root + "/health", timeout=1)
    except OSError:
        pass
    else:
        raise RuntimeError(f"port {args.port} already has a server")
    all_results = {}
    for mode in ("reference", "fla"):
        all_results[mode] = {}
        with server(args, mode, root, args.output) as err:
            if mode == "reference":
                cases = {**calibrate(root), **realistic_cases()}
                (args.output / "prompts.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                request(root, cases["boundary_31"], 1)
            for name, prompt in cases.items():
                all_results[mode][name] = record(root, mode, name, prompt, err, args.output, args.repeats, args.decode)
                active = FLA_MARKER in err.read_text(encoding="utf-8", errors="replace")
                if active != (mode == "fla" and name != "boundary_31"):
                    raise AssertionError(f"unexpected FLA activation at {mode}/{name}; see {err}")
                print(f"completed {mode}/{name}", flush=True)
    results = [compare(name, all_results["reference"][name], all_results["fla"][name]) for name in cases]
    (args.output / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    matches = sum(r["greedy_parity"] for r in results)
    print(f"greedy parity: {matches}/{len(results)}; checks and responses: {args.output}", flush=True)
    if args.require_greedy_parity and matches != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
