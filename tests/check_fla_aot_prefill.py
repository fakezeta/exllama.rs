#!/usr/bin/env python3
"""Opt-in real-model A/B: upstream ExLlamaV3 prefill with a single AOT solver swap."""

import argparse
import ctypes as c
import sys
import time
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import median

import torch
import triton
from triton.runtime import JITFunction
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules import gated_delta_net
from exllamav3.vendor.fla import gdn_chunk_fwd


class AotSolve:
    """Replacement for the upstream Triton launch, not its surrounding scan."""

    def __init__(self, path, oracle=None, *, beta_dtype, shared_bytes):
        torch.empty(1, device="cuda:0")  # activate the primary context on this thread
        self.driver = c.WinDLL("nvcuda.dll") if sys.platform == "win32" else c.CDLL("libcuda.so.1")
        self.module, self.function = c.c_void_p(), c.c_void_p()
        self.calls = Counter()
        self.oracle = oracle
        self.beta_dtype = beta_dtype
        self.shared_bytes = shared_bytes
        self.tile_checks = []
        self.check(self.driver.cuModuleLoad(c.byref(self.module), str(path.resolve()).encode()))
        self.check(self.driver.cuModuleGetFunction(
            c.byref(self.function), self.module, b"chunk_gated_delta_rule_fwd_kkt_solve_kernel"
        ))

    def check(self, code):
        if code:
            message = c.c_char_p()
            self.driver.cuGetErrorString(code, c.byref(message))
            raise RuntimeError(f"CUDA driver error {code}: {message.value!r}")

    def __getitem__(self, grid):
        def launch(*, k, g, beta, A, cu_seqlens, chunk_indices, T, H, HV, K, BT, BC):
            if (
                (H, HV, K, BT, BC) != (16, 32, 128, 64, 16)
                or (cu_seqlens, chunk_indices) != (None, None)
                or tuple(grid) != ((T + 63) // 64, 32)
                or T <= 0
                or k.shape != (1, T, 16, 128)
                or g.shape != beta.shape or g.shape != (1, T, 32)
                or A.shape != (1, T, 32, 64)
                or k.dtype != A.dtype or k.dtype != torch.bfloat16
                or g.dtype != torch.float32 or beta.dtype not in (torch.float32, torch.bfloat16)
                or not all(x.is_contiguous() and x.device == torch.device("cuda:0") for x in (k, g, beta, A))
            ):
                raise ValueError(f"AOT solver specialization does not match model input: {T=}, {H=}, {HV=}, {K=}")
            # When testing an FP32-beta artifact, widening BF16 beta here
            # is exact, like the conversion inside upstream's solver.
            if self.beta_dtype == torch.bfloat16 and beta.dtype != self.beta_dtype:
                raise ValueError("a BF16-beta probe requires BF16 beta from the model")
            launch_beta = beta.to(self.beta_dtype)
            if any(x.data_ptr() % 16 for x in (k, g, launch_beta, A)):
                raise ValueError("AOT prefill harness expects 16-byte aligned inputs/output")
            args = [c.c_uint64(x.data_ptr()) for x in (k, g, launch_beta, A)]
            args += [c.c_int32(T), c.c_uint64(0), c.c_uint64(0)]
            pointers = (c.c_void_p * len(args))(*(c.addressof(arg) for arg in args))
            stream = c.c_void_p(torch.cuda.current_stream(k.device).cuda_stream)
            self.check(self.driver.cuLaunchKernel(
                self.function, *grid, 1, 128, 1, 1, self.shared_bytes, stream, pointers, None
            ))
            self.calls[T] += 1
            if self.oracle is not None:
                expected = torch.zeros_like(A)
                self.oracle[grid](k=k, g=g, beta=beta, A=expected, cu_seqlens=cu_seqlens,
                                  chunk_indices=chunk_indices, T=T, H=H, HV=HV, K=K, BT=BT, BC=BC)
                self.tile_checks.append(((A != expected).sum().item(), A.numel(),
                                         (A.float() - expected.float()).abs().max().item()))

        return launch

    def close(self):
        torch.cuda.synchronize()
        self.check(self.driver.cuModuleUnload(self.module))


class FixedJitSolve:
    """Bypass upstream's autotuner and mirror the generator's fixed options."""

    def __init__(self, original, beta_dtype):
        while not isinstance(original, JITFunction):
            original = original.fn
        self.fn = original
        self.beta_dtype = beta_dtype
        self.reported = set()

    def __getitem__(self, grid):
        def launch(**args):
            args["beta"] = args["beta"].to(self.beta_dtype)
            kernel = self.fn[grid](**args, BK=32, USE_G=True, IS_VARLEN=False,
                                   num_warps=4, num_stages=2, ptx_version=88, enable_fp_fusion=True)
            if args["T"] not in self.reported:
                meta = kernel.metadata
                self.reported.add(args["T"])
                print(f"fixed JIT: T={args['T']}, target={meta.target}, shared={meta.shared}, "
                      f"warps={meta.num_warps}, stages={meta.num_stages}", flush=True)
        return launch


class RecurrentSolve:
    """Use ExLlamaV3's native scalar-gated recurrent branch on the full prompt."""

    def __init__(self):
        self.calls = Counter()

    def __call__(self, mixed_qkv, beta, g, recurrent_state, recurrent_slots, history,
                 save_state, num_k_heads, num_v_heads, k_dim, v_dim, k_head_dim, v_head_dim,
                 params=None, channelwise_g=False, slots_in=None):
        # Same launch as the upstream non-FLA branch; limit this test to regular
        # scalar-gated, cache-writing prefill, not KDA or speculative verification.
        if channelwise_g or history or slots_in is not None or not save_state or recurrent_state is None:
            raise ValueError("recurrent arm expects ordinary cache-writing Gated DeltaNet prefill")
        bsz, length, _ = mixed_qkv.shape
        out = torch.empty((bsz, length, num_v_heads, v_head_dim),
                          dtype=torch.bfloat16, device=mixed_qkv.device)
        ext.cuda_recurrent_gated_delta_rule(
            mixed_qkv, g, beta, recurrent_state, out, num_k_heads, num_v_heads,
            k_head_dim, v_head_dim, recurrent_slots, history, slots_in,
        )
        self.calls[length] += 1
        return out


def run(model, cache, ids, context, decode_steps, teacher_tokens=None, timings=None, recurrent=None):
    n = ids.shape[1] - 1
    params = {"attn_mode": "flash_attn", "cache": cache, "past_len": 0, "batch_shape": (1, context)}
    states = None
    try:
        if timings is not None:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        if recurrent is None:
            model.prefill(ids[:, :-1], params)
        else:
            original = gated_delta_net.gated_delta_rule_fn
            gated_delta_net.gated_delta_rule_fn = recurrent
            try:
                model.prefill(ids[:, :-1], params)
            finally:
                gated_delta_net.gated_delta_rule_fn = original
        if timings is not None:
            torch.cuda.synchronize()
            prefill_seconds = time.perf_counter() - start
            prefill_peak = torch.cuda.max_memory_allocated()
            start = time.perf_counter()
        states = params["recurrent_states"]
        current = ids[:, -1:]
        scores, tokens = [], []
        for step in range(decode_steps):
            params.update(past_len=n + step, recurrent_states=states)
            logits = model.forward(current, params)[0, -1].float().cpu()
            scores.append(logits)
            tokens.append(int(logits.argmax()))
            # Compare logits at the same prefix even if one greedy pick flips.
            next_id = tokens[-1] if teacher_tokens is None else teacher_tokens[step]
            current = torch.tensor([[next_id]], dtype=ids.dtype)
        if timings is not None:
            torch.cuda.synchronize()
            timings.append((prefill_seconds, time.perf_counter() - start, prefill_peak))
        return scores, tokens
    finally:
        for state in states or params.get("recurrent_states", ()):
            state.free()


def compare(expected, actual):
    max_delta, exact, outside = 0.0, 0, 0
    for want, got in zip(expected, actual, strict=True):
        exact += torch.equal(want, got)
        finite = torch.isfinite(want) & torch.isfinite(got)
        max_delta = max(max_delta, float((got[finite] - want[finite]).abs().max()))
        outside += int((~torch.isclose(got, want, rtol=0.001, atol=0.03)).sum())
    return exact, max_delta, outside


def benchmark(model, cache, ids, context, args, reference, aot):
    n = ids.shape[1] - 1
    recurrent = RecurrentSolve() if args.include_recurrent else None
    arms = ("jit", "aot", "recurrent") if recurrent is not None else ("jit", "aot")
    orders = list(permutations(arms))
    samples = {arm: [] for arm in arms}

    def launch(arm, teacher=None, timed=False):
        # Keep the AOT solver hooked in the no-FLA arm as a tripwire: its
        # launch counter must remain zero throughout that request.
        gdn_chunk_fwd.chunk_gated_delta_rule_fwd_kkt_solve_kernel = reference if arm == "jit" else aot
        aot.calls.clear()
        if recurrent is not None:
            recurrent.calls.clear()
        scores, picks = run(model, cache, ids, context, args.decode, teacher,
                            samples[arm] if timed else None, recurrent if arm == "recurrent" else None)
        if arm == "aot" and not aot.calls:
            raise AssertionError("prefill did not launch the AOT kernel")
        if arm == "recurrent" and (aot.calls or not recurrent.calls):
            raise AssertionError("no-FLA prefill did not exclusively launch the recurrent solver")
        return scores, picks

    expected, ref_ids = launch("jit")
    launch("aot", ref_ids)
    if recurrent is not None:
        recurrent_logits, recurrent_ids = launch("recurrent", ref_ids)
        exact, delta, outside = compare(expected, recurrent_logits)
        matching = sum(a == b for a, b in zip(ref_ids, recurrent_ids, strict=True))
        print(f"no_fla prefill={n} recurrent_launches={dict(recurrent.calls)} fla_launches=0 "
              f"matching_fixed_prefix_picks={matching}/{args.decode} exact_logit_rows={exact} "
              f"max_logit_delta={delta:.8g} logits_outside_tolerance={outside}", flush=True)
    max_delta = 0.0
    for pair in range(args.benchmark_pairs):
        for arm in orders[pair % len(orders)]:
            logits, picks = launch(arm, ref_ids, timed=True)
            want, want_ids = ((recurrent_logits, recurrent_ids) if arm == "recurrent" else (expected, ref_ids))
            exact, delta, _ = compare(want, logits)
            if picks != want_ids or exact != args.decode:
                raise AssertionError(f"{arm} benchmark output drift: {n=}, {exact=}, {delta=}")
            if arm != "recurrent":
                max_delta = max(max_delta, delta)
            prefill, decode, peak = samples[arm][-1]
            print(f"sample prefill={n} pair={pair + 1} arm={arm} "
                  f"prefill_ms={prefill * 1000:.2f} decode_ms={decode * 1000:.2f} "
                  f"torch_peak_mib={peak / 2**20:.1f}", flush=True)
    wall = {}
    for arm, rows in samples.items():
        prefill, decode, peak = zip(*rows)
        wall[arm] = median(prefill)
        print(f"median prefill={n} arm={arm} prefill_tps={n / wall[arm]:.2f} "
              f"prefill_ms={wall[arm] * 1000:.2f} "
              f"prefill_range_ms={min(prefill) * 1000:.2f}-{max(prefill) * 1000:.2f} "
              f"decode_tps={args.decode / median(decode):.2f} "
              f"max_torch_peak_mib={max(peak) / 2**20:.1f}", flush=True)
    print(f"result prefill={n} aot_prefill_change_pct={(wall['jit'] / wall['aot'] - 1) * 100:+.2f} "
          f"rounds={args.benchmark_pairs} jit_aot_max_logit_delta={max_delta:.8g} "
          "jit_aot_greedy_equal=True", flush=True)
    if recurrent is not None:
        print(f"result prefill={n} jit_fla_vs_no_fla_pct={(wall['recurrent'] / wall['jit'] - 1) * 100:+.2f} "
              f"aot_fla_vs_no_fla_pct={(wall['recurrent'] / wall['aot'] - 1) * 100:+.2f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("--ptx", type=Path, default=Path(__file__).resolve().parents[1]
                   / "third_party/exllamav3/fla/gdn_kkt_sm80.ptx")
    p.add_argument("--lengths", type=int, nargs="+", default=[513, 2177], help="tokens run in prefill")
    p.add_argument("--decode", type=int, default=16)
    p.add_argument("--check-tiles", action="store_true", help="also compare solver output on each real activation")
    p.add_argument("--fixed-jit", action="store_true", help="use fixed BK=32, 4 warps, 2 stages, PTX 8.8 JIT reference")
    p.add_argument("--beta-dtype", choices=("fp32", "bf16"), default="bf16", help="beta ABI of the selected PTX")
    p.add_argument("--shared-bytes", type=int, default=3072, help="dynamic shared bytes reported by the generator")
    p.add_argument("--benchmark-pairs", type=int, default=0, help="timed rounds per length after warming each arm")
    p.add_argument("--include-recurrent", action="store_true", help="add a fused recurrent (no FLA) prefill benchmark arm")
    args = p.parse_args()
    if min(args.lengths) < 32 or args.decode < 1:
        p.error("prefill must have at least 32 tokens and decode at least one step")
    if args.benchmark_pairs < 0 or (args.benchmark_pairs and args.check_tiles):
        p.error("benchmark pairs must be nonnegative and cannot be combined with --check-tiles")
    if args.include_recurrent and not args.benchmark_pairs:
        p.error("--include-recurrent requires --benchmark-pairs")
    context = ((max(args.lengths) + args.decode + 256) // 256) * 256
    print(f"Triton {triton.__version__}, AOT beta={args.beta_dtype}, shared={args.shared_bytes}, "
          f"reference={'fixed JIT' if args.fixed_jit else 'autotuned JIT'}", flush=True)
    torch.set_num_threads(1)
    cfg = Config.from_directory(str(args.model_dir))
    model = Model.from_config(cfg)
    cache = Cache(model, max_num_tokens=context)
    model.load(device="cuda:0", progressbar=False)
    tokenizer = Tokenizer.from_config(cfg)
    base = tokenizer.encode(
        "A short field guide to the winter sky: the brightest stars are easiest to find. "
        "The observer took careful notes about the moon, clouds, and the time of each observation.\n",
        add_bos=False, encode_special_tokens=False,
    )
    if not base.numel():
        raise ValueError("empty tokenized prompt")
    original = gdn_chunk_fwd.chunk_gated_delta_rule_fwd_kkt_solve_kernel
    beta_dtype = torch.float32 if args.beta_dtype == "fp32" else torch.bfloat16
    reference = FixedJitSolve(original, beta_dtype) if args.fixed_jit else original
    aot = AotSolve(args.ptx, reference if args.check_tiles else None,
                   beta_dtype=beta_dtype, shared_bytes=args.shared_bytes)
    passed = True
    try:
        for length in args.lengths:
            ids = base.repeat(1, (length + base.size(1)) // base.size(1))[:, :length + 1].contiguous()
            if args.benchmark_pairs:
                benchmark(model, cache, ids, context, args, reference, aot)
                continue
            aot.calls.clear()
            aot.tile_checks.clear()
            gdn_chunk_fwd.chunk_gated_delta_rule_fwd_kkt_solve_kernel = reference
            expected, ref_ids = run(model, cache, ids, context, args.decode)
            replay, replay_ids = run(model, cache, ids, context, args.decode, ref_ids)
            control = compare(expected, replay)
            if not args.fixed_jit:
                for tuner in getattr(original, "_tuners", {0: original}).values():
                    if getattr(tuner, "best_config", None) is not None:
                        print(f"upstream autotune: {tuner.best_config}", flush=True)
            print(f"prefill={length}, control_exact_logit_rows={control[0]}, "
                  f"control_max_logit_delta={control[1]:.8g}, control_greedy_equal={replay_ids == ref_ids}", flush=True)
            gdn_chunk_fwd.chunk_gated_delta_rule_fwd_kkt_solve_kernel = aot
            actual, got_ids = run(model, cache, ids, context, args.decode, ref_ids)
            if not aot.calls:
                raise AssertionError("prefill did not launch the AOT kernel")
            exact, delta, outside = compare(expected, actual)
            greedy_equal = ref_ids == got_ids
            passed &= greedy_equal and replay_ids == ref_ids and outside == 0 and control[2] == 0
            print(f"prompt={length + 1}, prefill={length}, decode={args.decode}, "
                  f"launches={dict(aot.calls)}, greedy_equal={greedy_equal}, "
                  f"exact_logit_rows={exact}, max_logit_delta={delta:.8g}, "
                  f"logits_outside_tolerance={outside}", flush=True)
            if not greedy_equal:
                print(f"{ref_ids=} {got_ids=}", flush=True)
            if aot.tile_checks:
                print(f"solver_different={sum(c[0] for c in aot.tile_checks)}/"
                      f"{sum(c[1] for c in aot.tile_checks)}, "
                      f"solver_max_delta={max(c[2] for c in aot.tile_checks):.8g}", flush=True)
    finally:
        gdn_chunk_fwd.chunk_gated_delta_rule_fwd_kkt_solve_kernel = original
        aot.close()
    if not passed:
        raise SystemExit("end-to-end logit/greedy parity check failed")


if __name__ == "__main__":
    main()
