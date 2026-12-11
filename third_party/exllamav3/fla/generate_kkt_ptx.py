#!/usr/bin/env python3
"""Offline AOT compiler for ExLlamaV3/FLA Gated DeltaNet forward kernels."""

import argparse
import ast
import hashlib
import linecache
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

UPSTREAM = "896a4f1213ce48138cc5837a6417d41cf5d4bf33"
TRITON = "3.9.0"
STAGES = {
    "solve": ("gdn_chunk_fwd.py", "chunk_gated_delta_rule_fwd_kkt_solve_kernel", 4,
              dict(k="*bf16", g="*fp32", A="*bf16"),
              dict(BC=16, BK=32, cu_seqlens=None, chunk_indices=None)),
    "wy": ("gdn_wy_fast.py", "recompute_w_u_fwd_kernel", 4,
           dict(k="*bf16", v="*bf16", w="*bf16", u="*bf16", A="*bf16", g="*fp32"),
           dict(V=128, BK=64, BV=64, cu_seqlens=None, chunk_indices=None)),
    "state": ("chunk_delta_h.py", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64", 2,
              dict(k="*bf16", v="*bf16", w="*bf16", v_new="*bf16", g="*fp32", h="*bf16",
                   h0="*fp32", ht="*fp32"),
              dict(V=128, BV=32, USE_GK=False, USE_INITIAL_STATE=True, STORE_FINAL_STATE=True,
                   SAVE_NEW_VALUE=True, STATE_V_FIRST=False, gk=None, cu_seqlens=None,
                   chunk_offsets=None)),
    "output": ("chunk_o.py", "chunk_fwd_kernel_o", 4,
               dict(q="*bf16", k="*bf16", v="*bf16", h="*bf16", g="*fp32", o="*bf16", scale="fp32"),
               dict(V=128, BK=64, BV=64, USE_G_GAMMA=False, STATE_V_FIRST=False, g_gamma=None,
                    cu_seqlens=None, chunk_indices=None)),
}
PACKAGED_SHARED = {"solve": 3072, "wy": 24576, "state": 41220, "output": 24576}
DIGESTS = {
    "gdn_chunk_fwd.py": "b06768f2ca8157e3b539d3ae71ae2d0e6487137513984d364c865fc7d1a32c4b",
    "op.py": "d594d3a49b55040c903805171a971120889c295e7a9fe58b179d298f8142b950",
    "gdn_wy_fast.py": "ad689182a3c473f74ec102b194ab688c230fc4535a87598a7567f1d94134592c",
    "chunk_delta_h.py": "950d7f98a03614e2c9201123da25f86ea551d239c311b28be7e37304b390bf07",
    "chunk_o.py": "1a92db9f40c40cea6db387813d5909f9c54ecf1691090aa34273c7eb52c543d4",
}


def load_function(checkout, file, name, env, *, from_else=False):
    # Retain exact function text and source positions; don't import the PyTorch
    # wrappers, device discovery, heuristics or autotuner. AOT pins their choices.
    source_path = f"exllamav3/vendor/fla/{file}"
    data = (checkout / source_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[file]:
        raise SystemExit(f"unexpected {source_path}; use ExLlamaV3 {UPSTREAM}")
    text = data.decode("utf-8")
    linecache.cache[source_path] = (len(text), None, text.splitlines(True), source_path)
    tree = ast.parse(text, source_path)
    scope = (
        next(node.orelse for node in tree.body if isinstance(node, ast.If))
        if from_else else tree.body
    )
    function, = (node for node in scope if isinstance(node, ast.FunctionDef) and node.name == name)
    # Keep @triton.jit but omit the runtime dispatch decorators.
    function.decorator_list = function.decorator_list[-1:]
    exec(compile(ast.Module(body=[function], type_ignores=[]), source_path, "exec"), env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help=f"ExLlamaV3 checkout at {UPSTREAM}")
    parser.add_argument("output", type=Path)
    parser.add_argument("--sm", type=int, choices=(80, 120), default=80)
    parser.add_argument("--kernel", choices=STAGES, default="solve")
    parser.add_argument("--value-heads", type=int, choices=(16, 32, 48, 64), default=32)
    parser.add_argument("--compiler", choices=("3.6.0", TRITON), default=TRITON)
    parser.add_argument("--beta-dtype", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--align-pointers", action=argparse.BooleanOptionalAction, default=True,
                        help="mirror the JIT's 16-byte aligned tensors")
    args = parser.parse_args()
    if triton.__version__ != args.compiler:
        raise SystemExit(f"install triton=={args.compiler} in the regeneration environment")

    env = {
        "__name__": "exllamav3.vendor.fla.aot",
        "triton": triton,
        "tl": tl,
        "SOLVE_TRIL_DOT_PRECISION": tl.constexpr("tf32"),
    }
    load_function(args.checkout, "op.py", "exp2", env, from_else=True)
    file, name, warps, signature, extra = STAGES[args.kernel]
    load_function(args.checkout, file, name, env)
    constants = dict(H=16, HV=args.value_heads, K=128, BT=64, USE_G=True, IS_VARLEN=False, **extra)
    signature = dict(signature, T="i32")
    if args.kernel in ("solve", "wy"):
        signature["beta"] = f"*{args.beta_dtype}"
    # The AST source uses function-argument order for the CUDA launch ABI.
    kernel = env[name]
    signature = {name: signature.get(name, "constexpr") for name in kernel.arg_names}
    attrs = {(kernel.arg_names.index(name),): [["tt.divisibility", 16]]
             for name, ty in signature.items() if args.align_pointers and ty.startswith("*")}
    # Remove local paths in line tables. Blackwell codegen needs newer PTX;
    # only the generic SM80 artifact is used by the Rust probe.
    triton.knobs.compilation.disable_line_info = True
    compiled = triton.compile(
        ASTSource(kernel, signature, constexprs=constants, attrs=attrs),
        target=GPUTarget("cuda", args.sm, 32),
        options=dict(num_warps=warps, num_stages=2,
                     ptx_version=86 if args.sm == 80 else 88, enable_fp_fusion=True),
    )
    meta = compiled.metadata
    launch = (meta.num_warps, meta.num_ctas, meta.shared,
              meta.global_scratch_size, meta.profile_scratch_size)
    print(f"{meta.name}: warps, CTAs, dynamic shared, global scratch, profile scratch = {launch}")
    rust_probe = (args.sm, args.compiler, args.beta_dtype, args.align_pointers) == (80, TRITON, "bf16", True)
    if rust_probe and launch != (warps, 1, PACKAGED_SHARED[args.kernel], 0, 0):
        raise SystemExit(f"SM80 launch metadata changed: {launch}; review the Rust launch")
    header = (
        f"// Generated by generate_kkt_ptx.py with Triton {args.compiler}; do not edit.\n"
        f"// ExLlamaV3 {UPSTREAM}, vendored FLA v0.5.2 (MIT; see LICENSE).\n"
        "// Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li.\n"
    )
    ptx = "\n".join(line.rstrip() for line in compiled.asm["ptx"].splitlines()).rstrip()
    args.output.write_text(header + ptx + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
