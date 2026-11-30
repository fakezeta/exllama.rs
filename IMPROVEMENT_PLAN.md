# Improvement Plan — exllama.rs

This is the **source of truth for open priorities**. Read it before starting
non-trivial work; keep it updated when priorities change. Architecture, format
research and the *why* behind the code live in `AGENTS.md`. `TODO.md` tracks
individual checked-off tasks; this file groups the remaining work into ordered
priorities with acceptance criteria.

> **Status (2026-11-30):** v0.9.0 — structural refactor of `src/server.rs` into
> `params.rs` / `engine.rs` / `api.rs` / `sse.rs` / `testutil.rs`, with the
> crate-level `#![allow(dead_code)]` removed and dead code cleaned up per item.
> Priorities 0, 0a and A (refactor) are complete; open work starts at Priority 1.

## Current state

- Branch `main`, latest tag `v0.9.0`, `Cargo.toml` version `0.9.0`.
- Tests: `cargo test` **132 passed / 11 ignored**; `cargo test --features gpu`
  **163 / 11**; on the RTX 5060 Ti host with `gpu-cuda` all **11** real-GPU
  `cuda_*` tests pass serially (`-- --test-threads=1`) and the full suite is
  **185 / 11**. `cargo fmt --all -- --check` and
  `cargo clippy --all-targets --features gpu-cuda -- -D warnings` are clean
  (default + `gpu` feature verified on the dev host; `gpu-cuda` requires the
  CUDA host).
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

## Completed work

### Phase 0–2 and the device-resident forward (v0.4–v0.6)

Hardening and API fidelity (in-memory dequant fixtures, decoder golden tests,
bounded HTTP/regex, serialized threadpool `run()`, SSE framing, deadlines,
shared prefill for `n>1`, `--instances N`, fp16 KV cache/embeddings) plus the
device-resident GPU forward: weights/activations/state stay on device, sampling
on device, host-side Hadamard fold to avoid a vocab-sized OOM, and the host
inverse-CDF draw to avoid candle 0.11's `cumsum` allocation. The v0.6.0
launch-count reduction baked signs/Hadamards into the folded weights,
precomputed `1+w` norms and fused pointwise ops in `src/fused.rs`.

### Priority 0 — Make packed GPU mode fast enough to be useful — COMPLETE (v0.8.2)

The vendored, MIT-licensed ExLlamaV3 kernels in `third_party/exllamav3/`
(commit `8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0`) cover every available
bitrate: GEMV at 2/3/4/8 bpw (CFG0/CFG1, `EXLLAMA_PACKED_GEMV_CFG=0|1`),
regular GEMM at 5/6 and 1.5/2.5/3.5 bpw with a host-side autotuner, and the
INT8-activation GEMV (`EXLLAMA_PACKED_INT8=1`). `EXLLAMA_PACKED_EXACT=1` still
selects the hand-written exact kernel. No requantization: codebook LUTs are
decode tables, not new weights.

3-run medians on the RTX 5060 Ti (64-token greedy, 2026-11-29; packed matches
the f32 reference on both 2B checkpoints, `f16` diverges slightly on 4 bpw):

| checkpoint | f16 | packed | q-linear VRAM (f16 → packed) |
|---|---|---|---|
| qwen3.8_2 (2B, 8 bpw, MCG) | 59.2 tok/s | 35.5 tok/s (GEMV) | 3,586 → 1,679 MiB |
| qwen3.5_2_4bpw (2B, 4 bpw, MCG) | 60.1 tok/s | 38.6 tok/s (GEMV) | 3,586 → 1,025 MiB |
| qwen3.8_27B_3bpw (27B, mixed MUL1) | ~19.55 upstream | **16.33 tok/s** (GEMM + autotuner) | 12,601 MiB packed |

The hand-written exact kernel was the original fallback (~7–8 tok/s on 2B,
~2.45 tok/s on 27B). Exact PTX micro-optimizations, fused signs/Hadamards and
an INT8 `dp4a` experiment are recorded in git history; `dp4a` and a k-split
warp-parallel dequant were rejected (slower / racy device reductions). Upstream
fp16 remains the speed leader; packed trades ~25% throughput for ~⅓ the VRAM.

*Acceptance:* A/B numbers documented ✅; 2B and 27B packed decode interactive ✅;
all tests/fmt/clippy green ✅.

### Priority 0a — Close the 27B throughput gap to upstream fp16 — COMPLETE (v0.8.2)

Upstream exllamav3 1.6.7 (scratch venv on the GPU host) was measured on
`qwen3.8_27B_3bpw` (64 layers, hidden 5120, mixed 2.5/3.5/4/5/6 bpw MUL1).
All configurations produced the same greedy output (SHA `F82BE1A392DDDD38`);
decode was measured from first to last token (load/prefill excluded).

| Configuration | median decode tok/s |
|---|---|
| Our server, original exact fallback | 2.45 |
| Our server, `EXLLAMA_PACKED_INT8=1` (coop) | 4.89 |
| Our server, INT8 `sq` kernel | 14.36 |
| Our server, default upstream GEMM (static shape) | 11.71 |
| **Our server, GEMM + autotuner (v0.8.2 default)** | **16.33** |
| Upstream `EXL3_INT8_GEMV=0` (fp16 path) | 19.55 |
| Upstream `EXL3_INT8_GEMV=1` / `=2` (INT8) | 4.54 / 4.95 |

The gap was kernel coverage, not correctness: 5/6 and half-rate MUL1 linears
previously used the hand-written exact kernel, and `lm_head` (n=248320) could
not be resident under the cooperative INT8 launch. The vendored GEMM covers
both; the per-slice-scale (`sq`) INT8 kernel is a regular launch and also
covers `lm_head`. Real-GPU tests `cuda_exllamav3_gemm_matches_host_reference`
and `cuda_exllamav3_int8_sq_gemv_matches_upstream_and_covers_lm_head` pin both
paths against exact/upstream oracles.

`EXLLAMA_PACKED_F16=1` instantiates upstream's `c_fp32=false` GEMM variants and
converts the fp16 output back to f32 for our f32 forward; it measured 16.24
tok/s (vs 16.33 with fp32 output) — the narrower write is cancelled by the
extra conversion, so it stays opt-in and is not recommended. Matching upstream
fp16 would require an f16 activation lane across the whole forward.

*Acceptance:* >= 15 tok/s with the same greedy output ✅ (16.33 tok/s, ~84% of
upstream fp16).

### Priority A — Structural refactor of `src/server.rs` — COMPLETE (v0.9.0)

`src/server.rs` (~3,991 lines) is now `params.rs` (request parsing/validation),
`engine.rs` (inference engine, prefill snapshots, sampling, generation loop,
benchmarks), `api.rs` (HTTP handlers + SSE chunk/tool-call streaming), `sse.rs`
(failure-latching chunk writer) and `testutil.rs` (shared test fixtures). The
crate-level `#![allow(dead_code)]` is gone: every dead item was wired, deleted,
`#[cfg(test)]`/`#[cfg(feature = "gpu-cuda")]`-gated, or kept with a targeted
`#[allow(dead_code)]` + justification (CUDA-launch-only fields). SharedPtr was
deduplicated into one canonical newtype in `tensor.rs` (now also for `add_at`),
and the ~15-line per-op fallback blocks in `fused.rs` were replaced by a shared
`FusedOp` helper plus an `EnvBool` env-var flag helper. `Engine.threads` was
removed; `run_completion` / `run_completion_inner` were deleted (never called).

*Acceptance:* fmt/clippy clean, tests unchanged (132 / 163 / 185 real-GPU). ✅

---

## Open priorities (ordered)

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

### Priority 3 — Feature exploration (optional, only after 1–2)

- Vision tower inference for `Qwen3_5ForConditionalGeneration`.
- Other EXL3 architectures behind a generic config/weight abstraction.
- Unicode NFC normalization; read `chat_template` from `tokenizer.json`.
- Dockerfile, crates.io publish, Anthropic `/v1/messages` endpoint.
- Structured logging (`EXLLAMA_LOG`). (Dead-code cleanup was done in v0.9.0 — see Priority A.)

---

## Suggested execution order

Work Priority 1 (batch-aware attention/DeltaNet), then 2 (GPU CI), then 3.
Update this file with results and re-prioritize after each measurement. No
commit until the user explicitly approves.
