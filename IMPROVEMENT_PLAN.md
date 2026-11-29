# Improvement Plan — exllama.rs

This is the **source of truth for open priorities**. Read it before starting
non-trivial work; keep it updated when priorities change. Architecture, format
research and the *why* behind the code live in `AGENTS.md`. `TODO.md` tracks
individual checked-off tasks; this file groups the remaining work into ordered
priorities with acceptance criteria.

> **Status (2026-11-29):** v0.8.1 — 8 bpw GEMV, half-rate dequant fix and
> INT8 GEMV port released; plus the unreleased `sq` INT8 path for `lm_head`
> and upstream GEMM as the default for 5/6 (and half) bpw (see Priority 0a).

## Current state

- Branch `main`, latest tag `v0.8.1`. The vendored ExLlamaV3 GEMV path described
  in Priority 0 below is included in this release.
- Tests: `cargo test` **132 passed / 11 ignored**; `cargo test --features gpu`
  **163 / 11** (upstream-oracle tests); on the RTX 5060 Ti host with
  `gpu-cuda` all **11** real-GPU `cuda_*` tests pass serially
  (`-- --test-threads=1`), in both exact and opt-in dp4a modes. The full
  `gpu-cuda` suite passes there too (185 / 11). `cargo fmt --all -- --check`
  and `cargo clippy --all-targets --features gpu-cuda -- -D warnings` are clean.
- GPU host: `192.168.178.46`, user `fakez`, Windows, RTX 5060 Ti 16 GB (sm_120),
  CUDA 13 toolkit with `ptxas`. Use the real toolchain binaries:
  `C:\Users\fakez\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin\cargo.exe`
  with `RUSTC` set to the matching `rustc.exe`; put MSVC `bin\Hostx64\x64`
  ahead of `Hostx86\x86` in `PATH`. Test model:
  `D:\Apps\AI\llama-swap\exllama.rs\qwen3.8_2` (2B, 8 bpw, MCG, tied embeddings).
  Scratch build: `C:\Users\fakez\exllama-ab`.

## Guiding principles

- Std-only core; `matrixmultiply` is the only required crate, `candle-core`/`half`
  opt-in. No general-purpose crates (serde, tokio, serde_json, …) without approval.
- Preserve the hand-written dequantizer and the `AGENTS.md` research notes.
- Fresh-clone-safe tests: no `/tmp` fixtures or model downloads required.
- Keep fmt and clippy green on every change.
- Use the weights on disk **as-is**; do not requantize EXL3 into INT8/FP8/FP4
  or GGML formats without explicit user approval.

---

## Done (condensed — details in `AGENTS.md` §10 and the git history)

- **Phase 0–2 (hardening, API fidelity, performance):** in-memory dequant
  equivalence fixtures, decoder golden tests, bounded HTTP request line,
  serialized threadpool `run()`, checked `dot()`, single-iterator CLI, SSE
  logprob ordering / usage / tool-call deltas, request deadline, bounded regex
  quantifiers, shared prefill for `n>1`, `--instances N`, fp16 KV cache and
  embeddings, GPU cache fingerprints.
- **Device-resident GPU forward** (`src/gpu.rs`): all weights/activations/state
  stay on device; on-device sampling; fixed shape/indexing bugs, partial-RoPE
  tail, per-head RMSNorm, untied `lm_head` shadowing; host-side Hadamard fold
  to avoid vocab-sized OOM; `cumsum` OOM avoided by host inverse-CDF.
- **v0.6.0 launch-count reduction:** host-baked Hadamards/signs, precomputed
  `1+w` norms, fused pointwise kernels in `src/fused.rs`, in-place KV/conv
  writes (measured +18%…+121% on an RTX 5060 Ti).
- **Packed GPU mode (current working tree):** `--gpu-weight-mode f16|packed`
  (default `f16`). `packed` uploads the EXL3 trellis verbatim as U32 words with
  `suh`/`svh` and exact codebook decode LUTs; a new PTX kernel
  `exl3_packed_dot` decodes 16×16 tiles during the forward, with candle ops for
  input/output H128 and signs. No requantization, no full-size device
  intermediates. Supports 3INST/MCG/MUL1, integer and half bitrates.
  Measured on the 2B 8 bpw model: quantized-linear VRAM **1,676 MiB vs
  3,586 MiB** for f16; decode **~7.2 vs ~59.6 tok/s**; identical 32-token
  greedy output. Speed optimization was explicitly deferred by the user.

---

## Open priorities (ordered)

### Priority 0 — Make packed GPU mode fast enough to be useful — CEILING REPORTED 2026-11-28

*Status (v0.8.1):* the vendored ExLlamaV3 GEMV
now covers all available bitrates. `third_party/exllamav3/` contains the
MIT-licensed device headers from `turboderp-org/exllamav3` (commit
`8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0`), compiled once to
`src/exllamav3_gemv.ptx` and launched from `src/fused.rs`. Upstream's warp-split
k, in-warp shuffle extraction, `mma.m16n8k16` and fused H128/sign stages are
used for 2/3/4 bpw. 8 bpw is a documented local extension: a register-only
`dq8_regs_8bits` extractor (no shared staging) plus a `COOP=false` instance that
skips the two `grid.sync()` barriers and lets the caller run the Hadamards.
The earlier `SMEM_STAGE` approach produced an illegal shared read, and the
cooperative 8 bpw instance deadlocked — both are fixed in this version.
`EXLLAMA_PACKED_EXACT=1` still restores the hand-written exact kernel.

3-run medians on the RTX 5060 Ti (`ab.ps1`, 32-token greedy, no competing process):

| checkpoint | v0.7.1 packed | vendored GEMV | f16 reference | greedy SHA |
|---|---|---|---|---|
| qwen3.5_2_4bpw (2B, 4 bpw, MCG) | 8.5 tok/s | **39.3** (38.0–40.0) | 52–61 | unchanged (`CA7AC6A3874D5CD8`) |
| qwen3.8_2 (2B, 8 bpw, MCG) | 8.4 tok/s | **36.0** (35.8–36.2) | 59–61 | unchanged (`A22140D8EA9D3E02`) |

Quantized-linear VRAM is unchanged within ~2 MiB: 1024.8 MiB at 4 bpw,
1678.8 MiB at 8 bpw. Load time ~1.3 s.
`cargo test --features gpu-cuda cuda_ -- --test-threads=1`: **8/8** real-GPU
tests pass, including numeric parity tests for both 4 bpw and 8 bpw against the
exact f32 host oracle; `compute-sanitizer --tool memcheck` reports 0 errors for
the 8 bpw test. Local `cargo test` 131 / 11, `--features gpu` 162 / 11, fmt and
clippy green. PTX validated with `ptxas -arch=sm_80` and `-arch=sm_120`.

*27B validation and half-rate fix (2026-11-29):* the 27B mixed-bitrate MUL1
checkpoint (`qwen3.8_27B_3bpw`, 64 layers, hidden 5120, nvh=48) produced
garbage despite bit-exact 5 bpw dequant. A per-layer activation dump compared
with upstream ExLlamaV3 1.6.7 (installed in a scratch venv on the GPU host)
localized the divergence to the MLP projections, which use **2.5 bpw
half-rate** tiles. Root cause: our half-rate window end was
`g*bpb + q*KA + ceil(q/2)`, missing the `KA` term for position i itself;
upstream's `frac_s` is `g*bpb + (q+1)*KA + ceil(q/2)`. Fixed in
`exl3::unpack_tile_impl`, `exl3::packed_dot_host_impl` and both hand-written
packed PTX kernels, with a regression test pinned to upstream's
`unpack_trellis_frac` output for a real 2.5 bpw tile. After the fix the 27B
raw completion matches upstream **exactly** (`" Paris.\nThe capital of
Germany is Berlin.\nThe capital of Italy is"`). 27B decode is ~2.4 tok/s at
12.6 GiB quantized-linear VRAM; most of its linears are 5/6 bpw or half-rate
and still use the exact hand-written kernel (upstream GEMV has no such
instances, and its HALF instances are not vendored). Throughput on the other
models is unchanged (4 bpw ~38, 8 bpw ~35, 9B 3.5 bpw ~17.8 tok/s); local
tests are now 132 / 163 and all 8 real-GPU tests pass.

*INT8 GEMV port (2026-11-29):* vendored upstream's fused INT8-activation GEMV
(`exl3_gemv_int8_kernel.cuh`, PTX `src/exllamav3_gemv_int8.ptx`), cooperative
residual instance, mul1 only, K=1..8 and half rates. Opt-in with
`EXLLAMA_PACKED_INT8=1`; pass the pre-Hadamard activation (the kernel transforms
it internally). Numeric test compares against upstream `exl3_gemm` with
`EXL3_INT8_GEMV=1` on the same synthetic tile (matches to ~3e-5). On the 27B
checkpoint decode improves 2.43 -> **4.84 tok/s** with sensible output matching
upstream; `lm_head` (n=248320) stays on the exact/fp16 path because the
cooperative instance cannot be resident at that width. All other models are
unchanged (int8 is opt-in). Tests: 132 / 163 / 9 real-GPU.

*Per-slice-scale ("sq") INT8 GEMV (unreleased):* upstream's `sq` kernel is a
regular launch (no `grid.sync()`), using per-slice activation scales, exclusive
partial writes and self-resetting completion counters. It is now vendored as 9
M=1 / fp32-output / residual instances (K=1..6 integer, 1.5/2.5/3.5 half) in
`exl3_gemv_int8_ptx.cu`, launched from `src/fused.rs` with upstream's
occupancy-based grid, shared-memory and workspace decomposition. It is
preferred whenever `EXLLAMA_PACKED_INT8=1` (`EXLLAMA_PACKED_INT8_SQ=0` restores
the coop path) and, unlike the cooperative instance, it runs on `lm_head`
(n=248320). The real-GPU test
`cuda_exllamav3_int8_sq_gemv_matches_upstream_and_covers_lm_head` checks the
upstream INT8 oracle on a 2.5 bpw tile and an lm_head-shaped 3 bpw tile.

3-run medians on the RTX 5060 Ti (`ab_sq.ps1`, 64-token greedy; coop vs sq):

| checkpoint | coop (SQ=0) | sq (default) | greedy SHA |
|---|---|---|---|
| qwen3.8_27B_3bpw (27B, mixed MUL1, untied lm_head) | 4.89 tok/s | **14.36** (14.28–14.37) | unchanged `F82BE1A392DDDD38` |
| qwen3.8_2 (2B, 8 bpw, MCG) | 34.85 | 36.02 | unchanged `A22140D8EA9D3E02` |
| qwen3.5_2_4bpw (2B, 4 bpw, MCG) | 38.7 | 38.1 | unchanged `CA7AC6A3874D5CD8` |

Quantized-linear VRAM and load time are unchanged (12,601 MiB / ~102 s for
27B; 1,678.8 and 1,024.8 MiB for the 2B checkpoints). The 2B checkpoints use
the MCG codebook, so they are regression controls only — the INT8 path does
not apply there. The 27B gain comes from sq being upstream's preferred m==1
path for all MUL1 linears plus coverage of `lm_head`; with forced coop the
request now fails outright at `lm_head` with
`CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE`, matching the long-standing note
(the earlier 4.82 tok/s figure used the exact kernel there).

*Upstream GEMM as the default for 5/6 bpw (unreleased, 2026-11-29):* vendored
upstream's regular GEMM kernel (`exl3_gemm_kernel.cuh`, `exl3_gemm_inner.cuh`,
`exl3_devctx.cuh`, the full `exl3_kernel_map.cuh`; PTX `src/exllamav3_gemm.ptx`)
with the four decode (m==1) shapes for integer 5/6 and half 1.5/2.5/3.5 (mul1,
fp32 output). `src/fused.rs` mirrors upstream's shape/smem selection and keeps
one zeroed lock buffer per device; `src/gpu.rs` makes it the default for those
bitrates — INT8 stays opt-in and takes priority where enabled. An upstream-style
autotuner now times compatible shapes × grid sizes with cudarc events and
caches the winner per shape key (no new device code). Two local patches are
documented in `third_party/exllamav3/README.md` (the smem macro under MSVC and
the reduced instance set). 3-run medians on `qwen3.8_27B_3bpw`: **16.33 tok/s**
(16.32–16.34) with SHA `F82BE1A392DDDD38`, identical to upstream — versus
~2.45 tok/s with the previous exact fallback, 11.71 tok/s with the static shape
heuristic and ~19.55 for upstream fp16. The real-GPU test
`cuda_exllamav3_gemm_matches_host_reference` checks 5 bpw, 2.5 bpw and an
lm_head-shaped (n=248320) tile against the exact f32 oracle. Tests: 132 / 163 /
11 real-GPU (185 on the CUDA host).

*CFG1 A/B (2026-11-28):* both upstream launch geometries are now instantiated
from the vendored header. The default shape heuristic keeps the narrow CFG0 for
these 2B models (`n < 8192`); forcing CFG1 with `EXLLAMA_PACKED_GEMV_CFG=1` is
slower on them (4 bpw median 37.1 vs 39.8 tok/s, 8 bpw 35.5 vs 36.3) and
changes the 4 bpw greedy SHA, so wide is not enabled by default. Both geometries
pass the real-GPU parity tests against the exact f32 host oracle.

*Recommendation:* packed mode is now interactive at both available bitrates
(~39 tok/s at 4 bpw, ~36 at 8 bpw, ~2/3 of f16) with about 1/3 of the f16
quantized-linear VRAM and unchanged 32-token greedy output. No hard target was
set; the measured ceiling is reported above. 6/2 bpw checkpoints were not
available on the host; the 27B mixed-bitrate MUL1 checkpoint is now available
and is covered in Priority 0a below.

*Historical status (2026-11-27, before vendoring):* a repeatable A/B harness
(`ab.ps1` on the GPU host) now records decode tok/s, quantized-linear MiB,
`nvidia-smi` VRAM, load time and a greedy-output SHA for both models. All
measurements below are 3-run medians on the RTX 5060 Ti with no competing
process (a stray `ninfer-serve.exe` initially held ~12 GB and skewed the first
baseline).

| checkpoint | f16 | packed before | packed now | q-linear VRAM (f16 → packed) |
|---|---|---|---|---|
| qwen3.8_2 (2B, 8 bpw, MCG) | 59.6–61.3 tok/s | 7.2 | **8.4** | 3586 → 1676 MiB |
| qwen3.5_2_4bpw (2B, 4 bpw, MCG) | 52.1–60.9 tok/s | 8.3 | **8.5** | 3586 → 1022 MiB |

Load time ~1.3–1.7 s in both modes; greedy output SHA is unchanged from the
v0.7.0 baseline for both checkpoints (exact path).

Work completed:
1. Exact PTX micro-optimizations in `exl3_packed_single`: power-of-two ring
   mask instead of `rem.s32`, `shf.r.wrap.b32` funnel shift instead of a 64-bit
   shift/mask/roundtrip, non-coherent `.nc` loads for trellis/LUT.
2. Hadamards + signs fused into two device kernels: `input_hadamard`
   (`x ⊙ suh` + H128 butterfly) and `output_hadamard` (H128 + `svh`), replacing
   `mul → matmul → packed_dot → matmul → mul`. Exact CPU fallbacks and numeric
   tests added (`butterfly_h128_matches_exl3_reference`).
3. An opt-in INT8 `dp4a` variant (`EXLLAMA_PACKED_DP4A=1`): on-the-fly codebook
   decode to int8 + `dp4a` dot products, no stored requantized weights. It
   passes its numeric test with a wider tolerance but is **slower**
   (8.3/8.5 tok/s) and changes the greedy output, so it is not recommended.
   Tensor cores are still not useful at decode batch 1.

Ceiling and reasons: the remaining per-token cost is the scalar trellis decode
itself (inverse `tile_perm`, funnel shift, LUT gather, ~2·10⁹ positions/token
for 8 bpw). A k-split warp-parallel kernel was prototyped and reached
~9.9/12.1 tok/s, but its device reductions were not reliably correct on the
RTX 5060 Ti driver (racy shared-memory/shuffle reductions), so it was reverted
in favour of the verified single-thread kernel. Reaching 40 tok/s needs a
different decode algorithm (e.g. a correct warp-parallel reduction or
exllamav3-style packed trellis with a proven GPU kernel), not another launch
fusion.

Quality validation: on the 4 bpw checkpoint the CPU f32 reference and `packed`
produce the *same* 32-token greedy output, while `f16` diverges at token 3 —
i.e. packed is the more accurate mode; the divergence is f16 folded-weight
rounding, not a packed-mode bug.

**Recommendation:** use `f16` when latency matters (~60 tok/s) and `packed`
when VRAM is the binding constraint (about half the quantized-linear memory).
`packed` remains interactive only in the sense of ~8 tok/s, not 40 tok/s.

*Acceptance:* A/B numbers documented ✅; 40 tok/s not met — measured ceiling
with reasons above; packed works end-to-end on the 4 bpw model ✅; fmt, clippy
and all tests green ✅ (162 passed / 11 ignored with `--features gpu`; 6/6
real-GPU `cuda_*` tests pass serially in both exact and dp4a modes).

*Remaining work if Priority 0 is reopened:* fix the warp-parallel dequant
reduction deterministically (a two-kernel partial-write + reduction was also
attempted), then revisit dp4a with a cheaper int8 pack path. 6/2 bpw
checkpoints were not available on the host; see Priority 0a for the 27B gap.

### Priority 0a — Close the 27B throughput gap to upstream fp16 (2026-11-29 A/B)

Upstream exllamav3 1.6.7 was installed in a scratch venv on the GPU host and
compared directly against our server on `qwen3.8_27B_3bpw` (64 layers, hidden
5120, mixed 2.5/3.5/4/5/6 bpw MUL1). Prompt `"The capital of France is"`,
greedy, 64 new tokens, 3 runs each; decode tok/s measured from first to last
token (load/prefill excluded). All configurations produced the **same** output
(SHA `B0FF20F2404E61E3`), so speeds are directly comparable.

| Configuration | median decode tok/s |
|---|---|
| Our server, default packed | 2.45 |
| Our server, `EXLLAMA_PACKED_INT8=1` | 4.82 |
| Upstream `EXL3_INT8_GEMV=0` (fp16 path) | **19.55** |
| Upstream `EXL3_INT8_GEMV=1` (residual INT8) | 4.54 |
| Upstream `EXL3_INT8_GEMV=2` (plain INT8, its default) | 4.95 |

*Findings:* our INT8 GEMV port matches upstream's own INT8 modes (we are
marginally faster than upstream residual), confirming the kernel port is
correct. The real gap is upstream's **fp16** path, ~4x faster than any packed
configuration here: it uses optimized GEMM/GEMV kernels for all bitrates,
whereas our packed mode falls back to the hand-written exact kernel for
5/6/2.5/3.5 bpw. INT8 doubles our 27B throughput but only reaches upstream's
INT8 ceiling, not its fp16 ceiling.

*Future work:* port or instantiate upstream's remaining kernel coverage for
these bitrates (regular GEMM inner, HALF GEMV instances, and/or the `sq` INT8
path for large-n linears such as `lm_head`), then re-run this A/B. This is a
kernel-coverage problem, not a correctness problem -- do not re-investigate
the dequantizer for this checkpoint.

*Acceptance:* our packed decode on the 27B checkpoint reaches >= 15 tok/s with
the same greedy output as upstream, or a documented hard ceiling with reasons.
*Status (sq path):* **14.36 tok/s** (3-run median) with unchanged greedy output
vs the coop baseline — just under the 15 tok/s target, ~3x the old INT8 number
and ~74% of upstream's fp16 19.55 tok/s.

*Status (upstream GEMM default + autotuner):* **16.33 tok/s** (3-run median,
unchanged SHA `F82BE1A392DDDD38`) on the same 27B checkpoint — ~6.7x the old
exact fallback and ~84% of upstream fp16's 19.55 tok/s. The autotuner (upstream
algorithm, reimplemented in `src/fused.rs` with cudarc events) times compatible
shapes × grid sizes once per shape key and caches the winner; no new device
code was needed. The 5/6 and half-rate coverage gap is closed and the >= 15
tok/s acceptance target is met with identical output.

*fp16-output experiment (unreleased):* `EXLLAMA_PACKED_F16=1` instantiates and
uses upstream's `c_fp32=false` GEMM variants and converts the f16 output back to
f32 for our f32 forward. 3-run median 16.24 tok/s (vs 16.33 with fp32 output),
same SHA — the narrower output write is cancelled by the extra f16→f32 pass.
Left opt-in and documented as not worth enabling; matching upstream's fp16
throughput would require an f16 activation lane across the whole forward.

### Priority 1 — Batched / continuous inference across requests
`--instances N` overlaps non-matmul work but matmuls are not batched across
requests and `threadpool::RUN_LOCK` serializes dispatch. Needs batch-aware
attention and Gated DeltaNet, not just a bigger GEMM.

*Acceptance:* a two-request benchmark shows overlapping decode without state
cross-talk; `multiple_instances_serve_concurrent_requests` still passes.

### Priority 2 — GPU coverage in CI
Real-GPU correctness and throughput are not exercised by CI (only candle CPU
device tests). Keep `cuda_*` tests serial (per-device module cache) and add a
packed-mode opt-in benchmark so regressions are measurable on a GPU host.

### Priority 3 — Feature exploration (optional, only after 0–2)
- Vision tower inference for `Qwen3_5ForConditionalGeneration`.
- Other EXL3 architectures behind a generic config/weight abstraction.
- Unicode NFC normalization; read `chat_template` from `tokenizer.json`.
- Dockerfile, crates.io publish, Anthropic `/v1/messages` endpoint.
- Structured logging (`EXLLAMA_LOG`) and dead-code cleanup (`multi_step_tool`).

---

## Suggested execution order

Work Priority 0 first (measure → fuse → `dp4a` if needed → 27B/low-bitrate
validation), then Priority 0a (close the 27B kernel-coverage gap), then 1, 2, 3. Update this file with results and re-prioritize after
each measurement. No commit until the user explicitly approves.
