#!/usr/bin/env python3
"""Compare an upstream full-attention stage trace with the Rust one.

Usage: python3 tests/qwen4_attn_compare.py UPSTREAM_JSON RUST_JSON [position]
Reports, per boundary at the chosen decode position, the maximum absolute
difference, the count of differences under the standard logit bound
(abs <= 0.01 + 0.02*|reference|), and the count of bitwise differences.
"""
import json
import sys


def load(path):
    with open(path) as f:
        return json.load(f)


def by_boundary(fixture, rows_key, position, extra=None):
    out = {}
    for r in fixture[rows_key]:
        if r["position"] != position:
            continue
        key = r["boundary"] if extra is None else (r["stage"], r["boundary"])
        out.setdefault(key, []).append(r["values"])
    return {k: v[0] for k, v in out.items()}


def report(name, reference, actual):
    if len(reference) != len(actual):
        print(f"{name}: LENGTH MISMATCH ref={len(reference)} rust={len(actual)}")
        return
    worst = max((abs(a - b) for a, b in zip(reference, actual)), default=0.0)
    violations = sum(1 for a, b in zip(reference, actual) if abs(a - b) > 0.01 + 0.02 * abs(a))
    bitwise = sum(1 for a, b in zip(reference, actual) if a != b)
    print(f"{name}: n={len(reference)} max_abs={worst:.9g} violations={violations} bitwise_diff={bitwise}")


def main():
    upstream, rust = load(sys.argv[1]), load(sys.argv[2])
    position = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    if upstream["layer"] != rust["layer"]:
        raise SystemExit("layer mismatch")
    up = by_boundary(upstream, "rows", position)
    rs = by_boundary(rust, "attn_rows", position)
    stage = by_boundary(rust, "stage_rows", position, extra=True)

    nh, hd, nkv = 16, 256, 2  # Qwen4-35B-A3B full-attention geometry
    qkv = rs["qkv"]
    qp, k_rust, vp = qkv[: 2 * nh * hd], qkv[2 * nh * hd: 2 * nh * hd + nkv * hd], qkv[2 * nh * hd + nkv * hd:]
    # The upstream dispatch hook fired once per decode position (3..7);
    # position 4 is the second dispatch_out row for layer 23.
    dispatch_rows = [r["values"] for r in upstream["rows"] if r["boundary"] == "dispatch_out"]
    assert len(dispatch_rows) == 5, f"expected 5 dispatch rows, got {len(dispatch_rows)}"
    up["dispatch_out"] = dispatch_rows[1]
    q_deint, g_deint = [], []
    for h in range(nh):
        q_deint += qp[h * 2 * hd: h * 2 * hd + hd]
        g_deint += qp[h * 2 * hd + hd: h * 2 * hd + 2 * hd]
    report("attn_input (mixed)", up["attn_input"], stage[("gdn", "input")])
    report("qkv_q", up["qkv_q"], q_deint)
    report("qkv_k", up["qkv_k"], k_rust)
    report("qkv_v", up["qkv_v"], vp)
    report("qkv_g", up["qkv_g"], g_deint)
    report("rope_q", up["rope_q"], rs["rope"][: nh * hd])
    report("rope_k", up["rope_k"], rs["rope"][nh * hd:])
    cache_rust = rs["cache"]
    total = position + 1
    report("cache_k", up["cache_k"], cache_rust[: total * nkv * hd])
    report("cache_v", up["cache_v"], cache_rust[total * nkv * hd:])
    report("dispatch_out (pre_gate)", up["dispatch_out"], rs["pre_gate"])
    report("gated", up["gated"], rs["gated"])
    report("attn_out", up["attn_out"], rs["attn_out"])
    report("attn_output (gdn output)", up["attn_output"], stage[("gdn", "output")])
    report("moe_input", up["moe_input"], stage[("moe", "input")])
    report("moe_output", up["moe_output"], stage[("moe", "output")])


if __name__ == "__main__":
    main()
