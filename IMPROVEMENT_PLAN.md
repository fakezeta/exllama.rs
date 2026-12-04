# Improvement Plan — exllama.rs

This is the source of truth for open priorities and acceptance criteria.
For implementation details, see the [architecture guide](docs/architecture.md);
for the historical checklist, see the [archive](docs/archive/todo.md).

> **Status (v0.11.0):** Official builds enable Hugging Face tokenization and
> checkpoint chat templates. Native decoder dispatch is extensible, but only
> dense Qwen3.5 text inference is supported. CPU F32 prefill batches projections;
> true cross-request batching remains open. CUDA packed batched prefill and eager
> FP16 remain the defaults; graph replay is experimental.

## Current state

- Branch `main`, release version `0.11.0`.
- Tests: `cargo test` **138 passed / 12 ignored**;
  `cargo test --features gpu` **175 passed / 12 ignored**. The 0c CUDA A/B
  passed on both 2B checkpoints and the packed 27B. The serial `cuda_` suite
  passed **15/15** on the RTX 5060 Ti (14 device tests and the decode-policy
  test), including both 0c parity tests. The current Windows release build
  with `gpu-cuda,hf-tokenizer,hf-chat-template` also passed **15/15** serial
  CUDA tests and one packed chat smoke on each 2B checkpoint (25 prompt /
  16 generated tokens, checkpoint templates loaded). These smoke runs are
  not throughput benchmarks or upstream output comparisons.
- **CUDA-graph decode is opt-in** (`EXLLAMA_CUDA_GRAPH=1`). The single-token
  forward is captured with a persistent `GraphCtx` + kept
  intermediates + default-pool `RELEASE_THRESHOLD=u64::MAX`
  + `disable_event_tracking()`, and replayed per token (see the completed-work
  entry below). Packed graph replay is experimental; see the acceptance
  criteria below. Formatting and Clippy are verified on the default and
  `gpu` builds; `gpu-cuda` requires the CUDA host.
- GPU host: `192.168.178.46`, user `fakez`, Windows, RTX 5060 Ti 16 GB (sm_120),
  CUDA 13 toolkit with `ptxas`. Use the real toolchain binaries:
  `C:\Users\fakez\.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin\cargo.exe`
  with `RUSTC` set to the matching `rustc.exe`; put MSVC `bin\Hostx64\x64`
  ahead of `Hostx86\x86` in `PATH`. Test model:
  `D:\Apps\AI\llama-swap\exllama.rs\qwen3.8_2` (2B, 8 bpw, MCG, tied embeddings).
  Scratch build: `C:\Users\fakez\exllama-ab`.

---

## Open priorities

Execution order: **1 → 2 → 3**. See the [contributor guide](AGENTS.md) for
project constraints.

### Priority 1 — Batched / continuous inference across requests (PARTIAL)

**Measured (2026-12-01, RTX 5060 Ti, packed 2B models, 64-token greedy, 2 instances):**
the two-request overlap is **GPU-bound and nets no throughput gain** — the
pair's total time is unchanged (8 bpw qwen3.8_2: sequential 5.3s → concurrent 5.4s,
speedup 0.98x; 4 bpw qwen3.5_2_4bpw: 4.8s → 4.5s, speedup 1.06x). Per-request
decode slows ~2x (34→18 tok/s on 8 bpw, 37→20 on 4 bpw) as the single GPU is
shared; SHAs are byte-identical between the sequential and concurrent runs
(greedy, seed 42) — no state cross-talk between the two instances. The host-side
overlap the dispatch fix enables is real but negligible here (host work per token
is ~1 ms vs ~28 ms of GPU time). The best-case win from this fix is on the CPU
path (`--weight-mode f32`/`packed`, where matmuls dispatch through the pool) —
**not yet measured**; run `bench_two_request_overlap` with the CPU backend
(`EXLLAMA_BENCH_COMPUTE=scalar`, f32 weights) for that number.

**Done (2026-11-30):** removed the `threadpool::RUN_LOCK` global serialization.
`run()` now tracks each batch's completion with an internal `Completion`
(atomic pending count + a caller-side condvar); workers never block at job end,
so concurrent `run()` calls interleave jobs on the shared workers instead of
serializing behind the lock. This removes the global-dispatch bottleneck:
`--instances N` requests now genuinely overlap their decode matmuls (which were
the main non-overlapped cost — the instances already overlapped tokenize /
sampling / I/O / state handling and `multiple_instances_serve_concurrent_requests`
still passes). A panicking job still releases its signal via a `CompletionGuard`.
Added `engine::tests::bench_two_request_overlap` (opt-in, `#[ignore]`d, requires a
real model) measuring concurrent vs sequential wall-clock for a two-request
pair; kept `concurrent_runs_complete_without_deadlock` green.

**Not done (requires batch-aware attention/Gated DeltaNet, not yet scoped):**
true cross-request **batched** decode — one fused forward pass over K requests'
tokens sharing the projections, with per-request ragged KV caches and
per-request DeltaNet state (the "not just a bigger GEMM" half of this priority).
This is the bulk of Priority 1 and is gated on a design doc + CPU/GPU parity
tests. Do **not** treat the concurrent-dispatch work as completing the priority.

*Acceptance:* a two-request benchmark shows overlapping decode without state
cross-talk (`bench_two_request_overlap`, `multiple_instances_serve_concurrent_requests`);
`multiple_instances_serve_concurrent_requests` still passes. ✅ (bench compiles;
server-based A/B measured on the 2B packed models — no state cross-talk, ~1x
throughput as expected for a GPU-bound model; the cargo benchmark itself requires
a real model and has not been run on hardware yet.) The full cross-request batched
decode half remains open.

### Priority 2 — GPU coverage in CI

Real-GPU correctness and throughput are not exercised by CI (only candle CPU
device tests). Keep `cuda_*` tests serial (per-device module cache) and use the
[packed-mode benchmark](docs/testing.md#real-model-benchmarks) to establish
repeatability before adding a GPU regression gate.

### Priority 3 — Feature exploration (optional, only after 1–2)

- Vision tower inference for `Qwen3_5ForConditionalGeneration`.
- Port more upstream text architectures. Dispatch, decoder state and weight
  selection are now separated from Qwen3.5; only dense Qwen3.5 is registered.
  Start by porting one dense full-attention architecture and checking its
  logits against upstream. MoE, other state layouts and tokenizer/chat
  protocols need their own tests. See [the porting guide](docs/architecture.md#porting-an-upstream-text-architecture).
- Extend checkpoint chat coverage as each decoder is ported. The opt-in
  Jinja renderer formats prompts; non-Qwen reasoning and tool output
  protocols still need implementations and fixtures.
- Dockerfile, crates.io publish, Anthropic `/v1/messages` endpoint.
- Structured logging (`EXLLAMA_LOG`). (Dead-code cleanup was done in v0.9.0 — see Priority A.)

---

## Completed work

### Shape-aware CPU dispatch and batched F32 prefill

CPU `auto` now selects GEMV and GEMM independently. Prompt chunks batch F32
projections through GEMM, but KV/DeltaNet state still advances in token order.
This does not batch separate requests or change GPU, FP16-cache or packed
quantized prefill. Synthetic tests compare logits and decode after restoring
hybrid-model state, and compare batched and per-token EXL3 projections.

**Measured (2026-12-04):** release builds on an i7-6700K, four threads,
`--compute auto --weight-mode f32`, context 384, one instance, [Qwen3.5-0.8B
EXL3 4 bpw](https://huggingface.co/UnstableLlama/Qwen3.5-0.8B-exl3-4.00bpw/tree/806331cb3d2d428865ceffb7c1dc989c88c788fb).
Greedy raw completions used seed 42. Startup and warmup were excluded.
Old `auto` chose BLAS for everything; new `auto` chose threaded scalar GEMV
and BLAS GEMM. One baseline sample and two new samples per workload:

| Workload | Before (tok/s) | After (tok/s) | Speedup (after median) |
|---|---:|---:|---:|
| Prefill, 155 prompt / 8 generated | 1.84 | 20.45–20.89 | 11.2× |
| Decode, 17 prompt / 24 generated | 1.28 | 2.74–2.76 | 2.15× |

Greedy output hashes matched for each workload. These are local results on
one CPU/checkpoint, not a comparison against forced scalar or a claim about
GPU performance. See [CPU A/B instructions](docs/testing.md#cpu-prefill-ab).

### Shared JSON via serde_json

`serde_json` is required on all builds. API and checkpoint values retain exact
integers and insertion order, with duplicate keys taking the last value. The
HTTP body cap and JSON recursion guard remain in place. Both HF parity tests
passed after the migration; 142 tests passed with both HF features and 179
with both HF features plus `gpu` (Candle CPU device).

### Opt-in checkpoint chat templates

`hf-chat-template` compiles local checkpoint Jinja at startup, with the
standalone file taking precedence over inline tokenizer config. The built-in
Qwen renderer remains the fallback if no checkpoint template exists.
137 tests passed / 13 ignored with the template feature; 140 / 14 with both
HF features; 177 / 14 including `gpu` (Candle CPU device). Standalone Qwen3.5
and inline Llama 3.1 prompts matched Transformers 5.26.0 byte-for-byte in the
separate [real-file parity test](docs/testing.md#checkpoint-chat-template-parity).

### Opt-in Hugging Face tokenizer

`hf-tokenizer` loads local HF tokenizer pipelines while keeping the default
Qwen byte-level tokenizer dependency-free. Feature tests cover Unigram/NFC,
sidecar IDs and EOS, and streaming decode with incomplete UTF-8. Local suites:
137 passed / 13 ignored with `hf-tokenizer`, 174 / 13 with `gpu,hf-tokenizer`
(Candle CPU device). The separate real-file parity test passed for Qwen3.5-2B
against upstream ExLlamaV3 and XLM-R Unigram against HF `tokenizers` directly.
See [reproduction instructions](docs/testing.md#hugging-face-tokenizer-parity).

### Streaming GPU weight loading

The loader indexes safetensors headers, then uploads one weight at a time
without retaining a host model. Packed trellises are read directly into the
32-bit device upload layout; their contents are unchanged.

**Measured on the RTX 5060 Ti (Windows):** matched release `gpu-cuda` builds,
packed GPU weights, eager default activations, context 1024, two startup A/B
pairs per checkpoint with reversed order. RAM is the Windows process peak
working set through `/health`, not VRAM or system file-cache usage. Decode is
one measured 64-token greedy request per start after a warmup (seed 42).

| Checkpoint | Peak RAM, before → after (MiB) | Startup, before → after (s) | Decode, before → after (tok/s) |
|---|---:|---:|---:|
| `qwen3.8_2` (8 bpw) | 6207 → 1276–1292 | 3.13–3.18 → 1.76–1.82 | 33.87–36.09 → 35.55–36.84 |
| `qwen3.5_2_4bpw` | 4899 → 1276 | 2.51–15.09 → 1.36–1.42 | 37.93–39.54 → 39.82–40.83 |

SHA-256 of reasoning plus visible content matched in every run for each
checkpoint. The 15.09 s baseline was the first 4 bpw start; the reverse-order
pair was 2.51 s vs 1.42 s. Startup was not controlled for filesystem cache;
the decode samples are a regression check, not evidence of a speedup.

**27B follow-up (`qwen3.8_27B_3bpw`, same settings):** peak working set fell
from **30,982 to 2,736 MiB** (91%); sampled private bytes fell from 31,585 to
16,430 MiB. Both builds reported the same device weight sizes: 2,470.0 MiB of
matrices and 12,601.1 MiB of packed linears, excluding vectors and other
allocations. Decode was 17.62 vs 17.60 tok/s, with matching 64-token output
hash (`A533AF67…A4233`). Baseline reached `/health` in 127.61 s; the standalone
streaming repeat took 36.29 s. A separate streaming start logged 134.7 s for
weight loading alone, so these runs do not establish a startup speedup.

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
extra conversion, so it stays opt-in and is not recommended. The separate end-to-end eager
FP16 activation lane measured 18.20 tok/s versus 17.51 tok/s with FP32 on the
27B, and now defaults on for standard packed kernels.

*Acceptance:* >= 15 tok/s with the same greedy output ✅ (16.33 tok/s, ~84% of
upstream fp16).

### Packed FP16 activations

`EXLLAMA_PACKED_FP16_ACTIVATIONS=1` keeps the per-token activation stream in FP16
for CUDA packed models, including packed prefill. The 2/3/4 bpw GEMV variants
and the regular GEMM write FP16 directly; 8 bpw keeps the raw dot products in
FP32 and writes FP16 from the separate Hadamard epilogue. CUDA pointwise
kernels convert at load/store boundaries and keep their reductions in FP32.
DeltaNet recurrence/conv state and sampling stay FP32. Weights remain packed.
This mode defaults on for standard packed CUDA per-token forwards and uses
the eager path instead of graphs. Set `EXLLAMA_PACKED_FP16_ACTIVATIONS=0` to
keep eager FP32. Multi-token batched prefill keeps its FP32 forward.

RTX 5060 Ti, `packed_fp16_ab.ps1`, medians across six timed 64-token greedy
runs per configuration (three baseline-first and three FP16-first, one warmup
per server, 45 prompt tokens, context 1024):

| checkpoint | FP32 activation baseline | FP16 activations | greedy output |
|---|---:|---:|---|
| `qwen3.8_2` (2B, 8 bpw) | 36.29 tok/s | 38.11 tok/s (+5.0%) | FP16 reproduced one SHA in 6/6 runs; baseline matched it in 4/6 |
| `qwen3.5_2_4bpw` (2B, 4 bpw) | 39.65 tok/s | 42.47 tok/s (+7.1%) | FP16 reproduced one SHA in 6/6 runs; baseline matched it in 3/6 |
| `qwen3.8_27B_3bpw` (27B, mixed MUL1) | 17.51 tok/s | 18.20 tok/s (+3.9%) | same SHA in all 12 timed runs |

The baseline SHA varied on both 2B checkpoints, so general parity is not
established. The same change removes shared-memory read/write hazards in the
normalization and softmax CUDA reductions; this did not eliminate all of the
observed baseline variability. The 12 serial CUDA kernel/graph tests passed,
including half-output GEMV/GEMM and pointwise checks. The FP16 lane is the
throughput default; it does not promise identical greedy output on the 2B
checkpoints. The measured 27B result is about 7% below the historical upstream 19.55 tok/s
reference; upstream was not rerun with this harness.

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

### Priority 0b — Batched GPU prompt prefill — COMPLETE (measured)

Measured baseline (user, RTX 5060 Ti, EXL3 8/4 bpw 2B model, 1283-token prompt):
prompt processing was flat at ~12.8–14.5 tok/s regardless of processed-token count
(32/1283 → 14.2 tok/s … 1283/1283 → 14.3 tok/s) — i.e. prompt was barely faster than
decode. Root causes:

1. `forward` processed the prompt **one token per call**, launching the whole
   ~24-layer kernel sequence per token.
2. Every prefill token ran the **final RMSNorm + full-vocab lm_head**
   (248,320 × hidden) even though only the last token's logits are consumed
   (~87.5% wasted work per 32-token chunk).
3. The per-token `forward_token` path also allocated a fresh vocab-sized logits
   vector per token.

Changes (this branch):

- **`forward_chunk` (dense models)** in `src/gpu.rs` processes the whole chunk with
  batched 2-D tensor ops: one `index_select` embedding gather, one batched dense
  GEMM per projection (`matmul_b` over `matmul_c`), partial RoPE via per-position
  table gathers, a causal chunk-local mask in GQA, a vectorized depthwise-conv
  window per chunk; the DeltaNet recurrence still walks the chunk position by
  position (inherently sequential). The final norm + lm_head use the last
  position only.
- **`need_logits` plumbing**: `Model::forward_prefill(ids, need_logits)` /
  `GpuRunner::forward_logits(ids, need_logits)`; only the **last** prompt chunk
  computes logits, and a token that is not the chunk's last skips `lm_head`
  entirely (both the per-token and batched paths).
- Gated by `all_dense()` (every quantized linear is a folded-f16 `Dense`); packed
  trellis paths are M=1 GEMVs and stay on the per-token loop. `EXLLAMA_BATCHED_PREFILL=0`
  forces the fallback for A/B.
- Two CPU-device tests pin the batched path against the per-token fallback
  (`batched_prefill_matches_per_token_fallback_on_cpu`,
  `chunked_prefill_with_late_logits_matches_per_token_fallback_on_cpu`, conv-state
  rollover across chunks included).

Not yet verified on hardware: prompt tok/s (expect a large jump from 32-token
chunks; exact number TBD), and greedy-output equivalence vs. the per-token path on
real checkpoints (SHA comparison). CI remains green (132 / 165 / 11 real-GPU).

Measured (RTX 5060 Ti, f16 mode, 1212-token prompt, `prefill_ab.ps1`, single run each):

| model | mode | prefill | decode | greedy SHA |
|---|---|---|---|---|
| qwen3.8_2 (8 bpw) | fallback | 17.56s (69.0 tok/s) | 0.59s (54.2 tok/s) | `2B72B8…B6A24` |
| qwen3.8_2 (8 bpw) | batched | **7.55s (160.6 tok/s)** | 0.55s (57.8 tok/s) | identical |
| qwen3.5_2_4bpw (4 bpw) | fallback | 17.38s (69.7 tok/s) | 0.56s (56.8 tok/s) | `516B5103…4AC` |
| qwen3.5_2_4bpw (4 bpw) | batched | **7.52s (161.2 tok/s)** | 0.54s (59.6 tok/s) | identical |

Result: prompt **~2.3x faster** (69 → ~161 tok/s) and decode unchanged; greedy
output bit-identical on both checkpoints. First batched run showed a decode
regression (~11.9 vs ~54.2 tok/s) because k=1 (decode) routed through the batched
path; the gate is now `ids.len() >= 2`, so decode always uses the fused per-token
path (verified: 57.8 / 59.6 tok/s with the fix).

*Acceptance:* ✅ prompt tok/s clearly above decode (161 vs ~58 tok/s, ~2.8x);
✅ greedy SHA unchanged vs. the fallback path (both checkpoints); packed models
(gated off) unaffected — validated on the 27B: health OK, generation OK with
`--gpu-weight-mode packed` (prefill 14.6 tok/s, decode 15.2 tok/s — unchanged,
as expected: no batched packed kernel at that time). Folded FP16 device
weights do not fit the 27B in 16 GB (≈54 GB); the CUDA default now selects
packed weights without a flag.

### Priority 0c — Batched packed trellis prefill for the 27B — COMPLETE (measured)

The 27B (`qwen3.8_27B_3bpw`, MUL1) needs packed weights on the 16 GB test GPU:
its folded-FP16 weights would need ~54 GB. Packed is now the CUDA default. Priority 0b only
batched dense prefill, so packed prompt processing ran one token at a time.

**Config (measured, 2026-11-30):** hidden 5120, 64 layers (16 full-attn at
interval 4, 48 linear-attn), intermediate 17408, nh 24 / nkv 4, head_dim 256,
linear_num_key_heads 16 / linear_num_value_heads 48, linear_key/value_head_dim
128, conv kernel 4, partial_rotary_factor 0.25, mrope_interleaved, rope_theta
1e7, vocab 248320, tie_word_embeddings=false, quantization mul1 (`bits` 4.0 /
head_bits 5), `Qwen3_5ForConditionalGeneration` (vision tower skipped).

**Measured baseline (RTX 5060 Ti, packed mode, 1210-token prompt, single run):**
prefill 87.9s (14.6 tok/s), decode 2.11s (15.2 tok/s) — i.e. prefill ~= decode,
the same gap 0b closed for dense models.

**Implemented:** Packed CUDA models reuse `forward_chunk` for eligible
multi-token chunks by default. A 32-row vendored GEMM decodes
fragments without expanding the trellis for all three codebooks (integer
1–8 bpw and MUL1 half rates 1.5/2.5/3.5). Decode and the last-token-only
`lm_head` stay single-row. Candle CPU-device parity against `forward_loop`
passes, including decode following two prompt chunks. The `gpu-cuda` build
and tests type-check; the new PTX assembles with `ptxas` for `sm_80` and
`sm_120`.
On the RTX 5060 Ti (driver 621.14), the serial release CUDA suite passed
**14/14**, including all instantiated rates, partial/full row tiles, vocab
width, and the whole-forward comparison.

**Measured A/B (2026-12-03, RTX 5060 Ti, release CUDA):**
[`prefill_ab.ps1`](prefill_ab.ps1), 1,401 prompt tokens, 32 greedy completion
tokens, seed 42, context 2,048, CUDA graphs off. Eager first, one warmup and
three measured requests per mode. Rates are medians, in tok/s.

| Checkpoint / weights | Eager prefill | Batched prefill | Prefill speedup | Eager / batched decode | Greedy SHA-256 (both modes) |
|---|---:|---:|---:|---:|---|
| `qwen3.8_27B_3bpw` / packed | 17.5 | **86.3** | **4.93×** | 14.84 / 16.85 | `DA040773…B48D6B` |
| `qwen3.8_2` / folded FP16 | 74.9 | 199.2 | 2.66× | 60.72 / 60.94 | `785B63CF…0830FF` |
| `qwen3.5_2_4bpw` / folded FP16 | 74.6 | 196.9 | 2.64× | 59.88 / 57.67 | `D8189F22…E8C1ED` |

*Acceptance:* Met. Batched 27B prefill was **5.1×** its decode rate, exceeding
the 3–4× target. All 18 measured requests matched their checkpoint's greedy
reasoning + content hash. Both folded-FP16 controls retained their batched
prefill gain, with overlapping decode ranges across modes. The 27B eager
prefill varied from 14.8 to 17.9 tok/s; batched prefill stayed at 86.0–86.4
tok/s. These results made packed batching the default for eligible CUDA
models, independent of the eager decode precision. By operator preference,
packed weights are now the CUDA default. Folded FP16 remains an explicit CUDA
option and the default on non-CUDA GPUs.

**Combined-defaults smoke check:** On the same 1,401-token prompt, with no
feature overrides and one warmup, the 27B selected packed batching plus eager
FP16 and reached 86.3 prefill / 17.84 decode tok/s. The two folded-FP16 2B
checkpoints reached 199.9 / 61.28 and 198.7 / 64.23 tok/s, respectively. All
six smoke requests (including warmups) matched their prefill A/B hashes.
These single samples verify dispatch and output, not a new speedup estimate.

#### v0.10.2 packed 27B flag sweep

**Measured 2026-12-04:** release tag `v0.10.2` on the RTX 5060 Ti (driver
621.14), `qwen3.8_27B_3bpw`, packed weights, 2,048-token context, one instance,
greedy, seed 42, thinking off. Each configuration used a fresh server and a
warmup excluded from timing. The screen used a 45-token prompt with two runs
of 32 generated tokens per decode configuration. Batched candidates also ran
one 1,401-token prompt. Confirmation used three repeats per shortlisted mode:
45 prompt / 64 generated tokens for decode, and 1,401 prompt / 32 generated
for prefill. Rates below are server tok/s medians; the eager prefill control
was sampled once. Startup and warmup were excluded from the rankings.

| Confirmed configuration | Long prefill | Short decode |
|---|---:|---:|
| Default: batched prefill, eager FP16, automatic GEMV geometry | **86.5** (84.1–87.0) | 18.30 (18.28–18.33) |
| FP16 with `EXLLAMA_PACKED_GEMV_CFG=0` (narrow) | 86.2 (83.5–87.2) | **18.33** (18.26–18.35) |
| `EXLLAMA_PACKED_FP16_ACTIVATIONS=0` (FP32, auto geometry) | 86.4 (82.7–86.5) | 17.61 (17.60–17.63) |
| `EXLLAMA_PACKED_INT8=1` + `EXLLAMA_PACKED_FP16_ACTIVATIONS=1` (INT8 `sq`) | Batching disabled | 17.89 (17.87–17.90) |
| `EXLLAMA_PACKED_BATCHED_PREFILL=0`, eager FP16 | 18.5 (single run) | — |

All confirmed outputs matched the default hash for the same workload. The
batched default was **4.7×** the eager prefill control. Forced-narrow decode
had the highest confirmation median by 0.03 tok/s (0.16%), but its range
covered the auto configuration's range, and auto led the screen. **Keep the
stock packed CUDA settings for both phases.** In this workload the standard
batched candidates use the same prefill path regardless of eager activation
precision; their small prefill differences do not establish an opt-in win.

In the wider screen, forced-wide GEMV decoded at 17.77 / 17.05 tok/s
(FP16 / FP32 eager activations), and GEMM FP16 output alone reached 17.68 tok/s
with batching off. INT8 `sq` with FP32 reached 17.81 tok/s; cooperative INT8
reached about 5.3 tok/s in either precision. Exact and exact+DP4A were about
1.09 tok/s; exact FP16 and both DP4A variants changed the greedy hash, and
DP4A hashes differed between repeats. The graph probe completed four tokens
at 0.11 tok/s; the fused-disabled probe timed out at 110 seconds. Neither
probe is ranked against the full decode runs.

### CUDA-graph decode path — IMPLEMENTED (2026-12-03)

**Goal:** capture the per-token decode forward as a CUDA graph and replay it
per token (like upstream's `EXL3_GRAPHS`), with the ungraphed path as fallback.

**Approach (works with candle 0.11.1, no static-workspace rewrite):** a
persistent `GraphCtx` (token/position/`t_range`/`gdn_ids` allocated once),
every intermediate kept alive in `ctx.keep` (no `cuMemFreeAsync` nodes), the
default stream pool's `RELEASE_THRESHOLD` raised to `u64::MAX` so blocks are
retained across replays (`retain_default_mempool`), `disable_event_tracking()`
held for the graph's lifetime (re-enabled on drop), `enable_cuda_graph_htod_cache()`
across warmup+capture, and capture serialized across instances via
`GRAPH_CAPTURE_LOCK`. Position-dependent ops (RoPE gather, KV/GDN row scatter,
causal mask, circular-conv window) read the persistent `ctx.pos`/`ctx.token`
and are patched with `const_set` before each replay.

**Packed replay follow-up (experimental):** the 27B host log confirms capture
completed but graph launch returned `CUDA_ERROR_INVALID_VALUE`. Packed graphs
now retain the normal packed kernel dispatch and use `AUTO_FREE_ON_LAUNCH` to
address possible live graph allocations between replays. Dense graphs retain
flags `0`. The capture token uses the executed warmup logits rather than the
unexecuted graph output. Upload errors are logged and disable graph capture for
that runner. The CUDA packed GEMM regression exercises two changed inputs on
one graph. Acceptance still requires the CUDA regression and full packed 2B
and 27B A/B: matching greedy SHA, repeated replay, peak VRAM, and decode tok/s.
Host follow-up: CUDA suite passed (178 passed, 12 ignored), including two
packed GEMM replays. The 27B packed A/B no longer returned the launch error,
but graph decode ran at 0.10 tok/s (23 tokens before the request deadline),
versus 15.78 tok/s (64 tokens) eager. Both reported `finish_reason=length`:
the graph run hit the 300-second request deadline, while eager reached the
64-token cap. Output parity and peak VRAM were not
established. Do not enable this for 27B production; the next implementation
needs preallocated workspaces to avoid graph allocation churn.

**Measured (RTX 5060 Ti, 2026-12-03, `graph_ab.ps1`, 64-token greedy):**
baseline vs graph tok/s — 8 bpw: 57.30 → 57.60 (+0.5%); 4 bpw: 57.25 → 58.70
(+2.5%). Greedy output matched the ungraphed path on both dense 2B
checkpoints (matching SHA256). See above for the separate 27B packed run.

**Action:** shipped on `main` (`graphs_enabled`, `graph_forward`/`forward_token_graphed`/
`try_capture_graph`, `GraphCtx`/`DecodeGraph`/`SendGraph`, `GRAPH_CAPTURE_LOCK`,
`retain_default_mempool`). Keep graphs opt-in: a follow-up folded-FP16 Qwen3.8 2B
request (1,401 prompt tokens, context 4,096) captured successfully but failed
on replay at position 1,403 with `CUDA_ERROR_INVALID_VALUE`. This blocks
promoting the earlier 2B speedup to a default. `EXLLAMA_CUDA_GRAPH=1` requests
experimental graph replay; `graph_ab.ps1` (`-Mode graph|baseline`) is the A/B
harness.
