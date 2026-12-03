# Improvement Plan — exllama.rs

This is the **source of truth for open priorities**. Read it before starting
non-trivial work; keep it updated when priorities change. Architecture, format
research and the *why* behind the code live in `AGENTS.md`. `TODO.md` tracks
individual checked-off tasks; this file groups the remaining work into ordered
priorities with acceptance criteria.

> **Status (2026-12-03):** v0.10.0 adds opt-in FP16 activations for eager
> packed CUDA prefill/decode, and ships opt-in CUDA-graph decode. Both remain
> off by default. Dense batched prefill and concurrent threadpool dispatch
> were released in v0.9.1; true cross-request batching remains open.

## Current state

- Branch `main`, latest tag `v0.10.0`, `Cargo.toml` version `0.10.0`.
- Tests: `cargo test` **132 passed / 12 ignored**;
  `cargo test --features gpu` **167 passed / 12 ignored**. All **12** serial
  CUDA kernel/graph tests passed on the RTX 5060 Ti.
- **CUDA-graph decode is opt-in** (`EXLLAMA_CUDA_GRAPH=1`, default off): the
  single-token forward is captured with a persistent `GraphCtx` + kept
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
extra conversion, so it stays opt-in and is not recommended. An end-to-end FP16 activation lane is now separately opt-in. The 27B A/B
below measures 18.20 tok/s with FP16 activations versus 17.51 tok/s with FP32.

*Acceptance:* >= 15 tok/s with the same greedy output ✅ (16.33 tok/s, ~84% of
upstream fp16).

### Packed FP16 activations — EXPERIMENTAL

`EXLLAMA_PACKED_FP16_ACTIVATIONS=1` keeps the per-token activation stream in FP16
for CUDA packed models, including packed prefill. The 2/3/4 bpw GEMV variants
and the regular GEMM write FP16 directly; 8 bpw keeps the raw dot products in
FP32 and writes FP16 from the separate Hadamard epilogue. CUDA pointwise
kernels convert at load/store boundaries and keep their reductions in FP32.
DeltaNet recurrence/conv state and sampling stay FP32. Weights remain packed.
This mode is off by default and uses the eager path instead of CUDA graphs.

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
including half-output GEMV/GEMM and pointwise checks. Keep the FP16 lane opt-in.
The measured 27B result is about 7% below the historical upstream 19.55 tok/s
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
as expected: no batched packed kernel yet). Note for 27B testing: f16 device
weights do not fit the 27B in 16 GB (≈54 GB), so the f16 mode fails at load
time — always pass `--gpu-weight-mode packed` for the 27B.

### CUDA-graph decode path — IMPLEMENTED (2026-12-03)

**Goal:** capture the per-token decode forward as a CUDA graph and replay it
per token (like upstream's `EXL3_GRAPHS`), gated behind `EXLLAMA_CUDA_GRAPH=1`
(default off), with the ungraphed path as fallback.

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
`retain_default_mempool`). Opt-in via `EXLLAMA_CUDA_GRAPH=1`; `graph_ab.ps1`
(`-Mode graph|baseline`) is the A/B harness.

---

## Open priorities (ordered)

### Priority 0c — Batched packed trellis prefill for the 27B — NOT STARTED (future)

**Context.** Priority 0b's batched prefill (`forward_chunk` in `src/gpu.rs`) is
**dense-only**: it is gated by `all_dense()` + `ids.len() >= 2`, and the packed
trellis kernels in `fused.rs` (`exllama_gemv*` at 2/3/4/8 bpw, `exllama_gemm` at
5/6 and 1.5/2.5/3.5 bpw, INT8 variants) are all M=1 kernels — the M (batch) dim
is always 1, and a batched launch would error on the trellis path. The 27B
(`qwen3.8_27B_3bpw`, MUL1) must run `--gpu-weight-mode packed` (its f16 weights
would be ~54 GB vs 16 GB — the f16 mode fails at load with `CUDA_ERROR_OUT_OF_MEMORY`
at `upload folded W_hat`), so 27B prefill stays flat at ~14.6 tok/s.

**Config (measured, 2026-11-30):** hidden 5120, 64 layers (16 full-attn at
interval 4, 48 linear-attn), intermediate 17408, nh 24 / nkv 4, head_dim 256,
linear_num_key_heads 16 / linear_num_value_heads 48, linear_key/value_head_dim
128, conv kernel 4, partial_rotary_factor 0.25, mrope_interleaved, rope_theta
1e7, vocab 248320, tie_word_embeddings=false, quantization mul1 (`bits` 4.0 /
head_bits 5), `Qwen3_5ForConditionalGeneration` (vision tower skipped).

**Measured baseline (RTX 5060 Ti, packed mode, 1210-token prompt, single run):**
prefill 87.9s (14.6 tok/s), decode 2.11s (15.2 tok/s) — i.e. prefill ~= decode,
the same gap 0b closed for dense models.

**Probe script (preserve for the future implementation).** The scratch-dir
`probe27b.ps1` (host `192.168.178.46`, scratch build `C:\Users\fakez\exllama-ab\src-tree\probe27b.ps1`)
is the canonical packed-mode health/smoke check — it does NOT exercise prefill
throughput (that is what 0c targets); it just proves the server starts and
serves 27B in packed mode and that the response is a well-formed
`chat.completion`. Full content:

```powershell
$ErrorActionPreference = "Continue"
$Root = $PSScriptRoot
$exe = "$Root\target\release\exllama-server.exe"
$Model = "D:\Apps\AI\llama-swap\exllama.rs\qwen3.8_27B_3bpw"
$Port = 8099
$log = "$Root\probe_server.log"
$errLog = "$Root\probe_server.err.log"
Start-Process -FilePath $exe -ArgumentList "--model", $Model, "--tokenizer", "$Model\tokenizer.json", "--context-size", "4096", "--port", "$Port", "--max-tokens", "32", "--gpu-weight-mode", "packed" -RedirectStandardOutput $log -RedirectStandardError $errLog -PassThru | Out-Null
$up = $false
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 5
    try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3; if ($h.status -eq "ok") { $up = $true; break } } catch {}
}
if (-not $up) { "HEALTH_FAILED"; Get-Content $log -Tail 30; exit 1 }
$body = "{`"messages`":[{`"role`":`"user`",`"content`":`"Hello`"}],`"max_tokens`":32,`"temperature`":0.0,`"seed`":42}"
try {
    $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 600
    $resp | ConvertTo-Json -Depth 8
} catch { "CHAT_ERROR: $($_.Exception.Message)" }
Get-Process -Name exllama-server -ErrorAction SilentlyContinue | Stop-Process -Force
```

**Run it on the host with:**
```powershell
cd C:\Users\fakez\exllama-ab\src-tree
powershell -NoProfile -ExecutionPolicy Bypass -File probe27b.ps1
```
(change `$Port` if 8099 is taken.) Expected output on a healthy packed load:
the raw `chat.completion` JSON appears, with `choices[0].message.reasoning_content`
populated (the 27B is a thinking model; `content` is **empty** when the
32-token cap hits inside the `<think>` block — that is normal, not a bug),
`finish_reason=length`, `usage.prompt_tokens=11` / `completion_tokens=32`,
`model=qwen3.8_27B_3bpw`. The health-check loop tolerates a ~90 s cold load
(409 linears + autotuner); do not kill it early. A missing response is printed
as `CHAT_ERROR: ...`; a failed health loop prints `HEALTH_FAILED` + the server log.

**What a future implementation must cover:** (a) a batched M>1 packed kernel in
`fused.rs` (all three codebooks + integer/half rates — the 27B is MUL1 3 bpw,
the lm_head shape is `(248320, 5120)` — M counts tokens, not output rows);
(b) a `forward_chunk_packed` path (embedding gather, batched trellis decode of
the packed weights — which stay packed, no dense fold — then Hadamard + the
batched norm/attention/DeltaNet structure from 0b); (c) a CPU batched fallback
for `gpu-cuda` dev (the `CPU fallback` of `fused.rs` is unbatched today); (d)
numeric parity vs `forward_loop` (CPU-device test) and a `cuda_*` parity test;
(e) the 0b gates (`all_dense()`, `ids.len() >= 2`) relaxed for the packed path. The 2B 2x-benchmark harness (`prefill_ab.ps1`, with
`-WeightMode packed` + a `-Mode batched|fallback` flag) is the A/B harness to
reuse — for the 27B `Mode batched` currently degenerates to the fallback (no
batched packed kernel yet), which is a useful zero measurement.

*Acceptance (future):* 27B prefill tok/s clearly above decode (~15 tok/s) —
target ~3-4x — with identical greedy output vs `EXLLAMA_BATCHED_PREFILL=0`
(SHA of `reasoning_content` + `content`, not just the empty `content`), and
the 2B f16 A/B unchanged.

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
