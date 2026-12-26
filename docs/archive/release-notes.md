# Release notes through v0.22.0

Historical behavior and benchmark results. For current usage and limits, see the [README](../../README.md) and [improvement plan](../../IMPROVEMENT_PLAN.md).

## v0.22.0 — Exact MCG output-head acceleration and MTP rollback fix

- **Default exact CUDA output-head specialization:** eligible FP16 2048→248320
  6-bpw MCG heads use a serial-FMA kernel that preserves the generic fallback's
  accumulation order. `EXLLAMA_MCG6_EXACT_HEAD=0` restores the prior path;
  unsupported layouts, FP32 inputs, and explicit exact/INT8 overrides retain
  their existing paths. Immediate dispatch failures fall back process-wide;
  asynchronous CUDA errors still propagate. Ordinary FP32 decode graphs and
  eligible MTP verification graphs retain their existing policies.
- **Matched serving screen:** on the RTX 5060 Ti, two fresh processes per leg
  and 12 sampled prompts per checkpoint produced 48 paired completions with
  matching IDs and returned logprob entries. Mean rates were 41.10→45.12
  and 35.87→39.03 tok/s for two 2B checkpoints, with unchanged sampled GPU
  peaks. These are bounded measurements, not general bit-parity or throughput
  guarantees. Only one GPU architecture was available; the operator explicitly
  accepted that portability limitation for default promotion.
- **Experimental alternatives:** `EXLLAMA_MCG6_HEAD_GEMM=1` selects a faster
  output-head GEMM, but its logits can alter sampled output and it remains
  opt-in. The guarded upstream long-K FP32 GEMV and narrow fixed GEMM-grid
  policy also remain opt-in. Consult the [improvement plan](../../IMPROVEMENT_PLAN.md)
  for dispatch restrictions and workload-specific evidence.
- **MTP rollback:** compact CUDA GDN replay now respects nonzero tensor-view
  offsets. A real 27B same-forward prefix regression passed the existing
  tolerance after the fix, but packed-MTP versus eager output parity remains
  unresolved. A separate mixed-target/draft 2B interaction screen matched
  sampled outputs and logprob entries with and without the exact head; it is
  not a general MTP parity result.
- **Scope:** ordinary CUDA decode graphs remain opt-in; Qwen4 production
  decoder dispatch remains unsupported. CPU remains the default build and
  no Python or CUDA toolkit is required to build or run it.

Validation: default 213 passed / 19 ignored; `gpu` 280 / 19; combined
`grammar,hf-tokenizer,hf-chat-template` 226 / 21; native serial CUDA 58 / 41.
Formatting, default/GPU Clippy, `sm_80` PTX assembly, and real-weight,
synthetic, offset-view and four-stream memchecks passed. A versioned Windows
CUDA build also passed a sampled default-versus-opt-out serving smoke. The
[testing guide](../testing.md) describes the opt-in CUDA fixtures.

## v0.21.0 — Experimental CUDA memory and projection paths

- **CPU-resident text embeddings** (`EXLLAMA_GPU_EMBEDDING_CPU=1`) retain the
  existing FP16-decoded table in shared host memory and upload requested rows.
  This is CUDA-only and opt-in; tied output heads retain the GPU table. Decode
  and MTP verification graphs are disabled when offload is active. The default
  remains GPU-resident.
- **Pinned upstream FP32 GEMV** (`EXLLAMA_UPSTREAM_FP32_GEMV=1`) supports
  eligible single-row 4-bpw/mul1 CUDA projections, with explicit split control
  and fallback for other layouts. `EXLLAMA_UPSTREAM_PAIR_GEMV=1` additionally
  pairs eligible eager gate/up projections. Both remain experimental and
  opt-in; whole-forward graph replay is disabled with the FP32 GEMV import.
  Kernel provenance and regeneration are in the [vendor guide](../../third_party/exllamav3/README.md).
- **Matched four-way CUDA A/B:** on the RTX 5060 Ti, two runs of three
  128-token prompts gave 27B mean decode of 20.71 tok/s and 15367 MiB sampled
  peak for the default versus 21.70 tok/s and 12935 MiB for CPU embeddings
  plus paired split-4 GEMV. The latter moves the 2425 MiB table to host RAM;
  in a two-instance run, post-request host working set rose about 2.4 GiB.
  Two baseline processes themselves diverged on two prompts, so exact
  free-running parity is not established and the differences cannot be
  attributed to either optimization. On 2B, MCG weights fall back from the
  paired kernel; measured rates varied without a demonstrated pair benefit.
- **Scope and remaining gates:** compact CUDA graph decode has a staged
  correctness fix but remains opt-in pending long replay and recapture gates.
  Qwen4 primitives and upstream-oracle fixtures are staged, but Qwen4 text
  decoder production dispatch remains unsupported. Full-model upstream
  parity, grouped batching, long contexts and real-model MTP/image coverage
  for the new options remain open. FP16 recurrent state stays the GPU default.

Validation: default 213 passed / 19 ignored; `gpu` 279 / 19; combined
`grammar,hf-tokenizer,hf-chat-template` 226 / 21; native serial CUDA with
CPU-embedding opt-in 53 / 14. Formatting, default/GPU Clippy, `sm_80` PTX
assembly and the synthetic GEMV/pair CUDA memcheck passed. These checks do
not replace the remaining real-model and graph gates.

See the [improvement plan](../../IMPROVEMENT_PLAN.md) for workloads, host RAM,
precision differences, artifacts and acceptance criteria.

## v0.20.0 — Decoder math and state parity (G6)

- **YaRN/RoPE context extension** (`--rope-scale <F>`) mirrors upstream's
  Qwen3.5 rope scaling and ramp, with checkpoint `rope_scaling` support. At
  42,044 prompt tokens, scales 1 and 2 retrieved the same code with identical
  greedy token IDs; this is not an extrapolation claim beyond the advertised
  checkpoint context.
- **FP16/BF16 recurrent state** is the GPU default for GDN state and
  convolution history; scans still accumulate in FP32 with one rounding on
  write-back. The convolution ring stays row-major circular.
- **Matched CUDA A/Bs:** packed 2B, 64-token greedy decode was 37.5 tok/s in
  FP32 versus 40.4 tok/s in FP16. On 9B and 27B, median matched decode was
  21.61 → 23.04 and 17.89 → 20.44 tok/s, with 25.125 and 74.8125 MiB less
  persistent recurrent storage per lane. Sampled peak VRAM did not fall.
  Two of three prompts matched on each model; the third diverged after 68
  (9B) and 46 (27B) tokens.
- **Compact execution:** fused scan, slot-indexed arena and accepted-prefix
  replay, plus dtype-preserving RAM/SSD offload. Hardware fixtures cover the
  scan, convolution, replay, ragged batches and prefill/rollback. Opt-in
  compact CUDA graph decode still has an unresolved eager-parity failure; the
  experimental fix is not part of this release.

## v0.19.0 — Speculation and generation guards (G4)

- **Prompt lookup** (`--mtp --prompt-lookup <N>`) proposes continuations from
  prior token matches. On two retrieval fixtures it was 7–10% faster than
  MTP-head drafting, with matching greedy text.
- **Experimental MTP confidence gates** (`EXLLAMA_MTP_CONFIDENCE=1|2`)
  offer target-based next-round gating and calibrated sequential truncation.
  Neither mode is enabled by default; the measured gains did not justify it.
- **Loop detection** (`detect_loops: true` per request or `--detect-loops`
  server-wide) flags sustained repetition in final choice metadata without
  stopping generation. The clean-stream serving A/B did not establish a
  repeatable slowdown; enabled detection still has nonzero CPU cost.
- **External drafting** (`--draft-model PATH`) accepts proposals from a
  separate dense Qwen3.5 text checkpoint on a single target instance. The
  tokenizer and vocabulary must match. In the CUDA 9B/2B comparison, greedy
  text matched while counting sped up about 15% and the story slowed about
  14%. External drafting stays opt-in.

See the [G4 results](../../IMPROVEMENT_PLAN.md#g4--speculation-breadth-and-generation-guards-l)
for test scope, caveats, and CUDA measurements.

## v0.18.0 — KV cache economics (G3a–G3c)

- **Quantized KV (`--kv-cache-quant fp16|K[:V]`):** independent 2–8-bit K/V
  widths, upstream's H32 rotation and absmax FP16 scales, midpoint codes in
  uint32 bit planes. FP16 remains the default; weights are not requantized.
  CUDA eager and batched decode, prompt chunks, snapshots and MTP support
  the new storage. The opt-in LM-head graph remains off by default.
- **Shared paged KV (`--kv-cache-pages`, `--kv-evict-quantum`):** 256-token
  pages and per-request block tables. Replay eviction admits up to 32
  requests while making one resident at a time under contention. Paused
  requests rebuild their state without resampling; the scheduler trades
  throughput for memory rather than retaining multiple active residents.
- **RAM/SSD offload (`--kv-offload-ram`, `--kv-offload-disk`):** bounded
  pinned images avoid replay on resume; a private, checksummed, single-writer
  SSD directory persists exact text prefixes across restarts. Incompatible
  fingerprints and corrupt records miss safely. Vision remains RAM/replay;
  interrupted HTTP streams are not resumed.

**Measurements (RTX 5060 Ti):** the 9B/27B symmetric-width and `4:6` sweeps
saved 224–288 MiB sampled peak at context 4096, with decode within 1% of
FP16. All quantized modes fit the 8192-token probes within the stated board
budgets. A 20-request forced-eviction run took 119.95 s with replay and
40.50 s with 1 GiB pinned RAM; the 40 restores averaged 2.57 ms versus
1,992.85 ms for token replay. The real-checkpoint SSD test hit a 921-token
prefix after process restart, with identical outputs/logprobs, eight parked
restores, and safe misses for changed KV width or corruption. Fixed-order,
small workloads do not establish a general throughput or quality result.

Validation: default 183 passed / 13 ignored; `gpu` 242 / 13; `grammar` 190 /
13; native serial CUDA 36 / 5. Formatting, Clippy and `sm_80` PTX assembly
passed. CUDA paging/replay/SSD fixtures use synthetic weights; HTTP restart
checks use the real 0.8B checkpoint.

## v0.17.0 — grammar-constrained decoding (G2)

- **`grammar` feature (llguidance):** the opt-in `grammar` feature embeds
  llguidance 1.9.1 (`default-features = false, features = ["lark"]`) behind a
  `ConstrainedSampler` trait in `src/constrained.rs`; the engine and API never
  touch llguidance types. The mask is applied after penalties/logit bias and
  before temperature/top-k/top-p, and logprobs are measured over the masked
  distribution (vLLM convention), so `top_logprobs` never lists a disallowed
  token. MTP speculation is disabled while a constraint is active and
  constrained requests require `n = 1`. Without the feature, every
  non-constrained path is byte-identical (the default suite is unchanged).
- **`response_format: json_schema`:** whole-response schemas compile through
  llguidance's built-in resolver (local `#/...` `$ref` only; `oneOf`
  approximated as `anyOf`), so the output is guaranteed schema-valid.
- **Strict tool-argument values:** `tools` with `"strict": true` functions are
  constrained at the argument-value level. A static CFG cannot keep the
  free-form reasoning around a Qwen `<tool_call>` unconstrained (the
  permissive escape it needs keeps the token mask fully open — measured
  no-op), so a host-side state machine (`ToolCallSampler`) tracks the
  committed bytes: prose stays free, and each known `<parameter=key>` value is
  masked against its property schema (wrapped so the closing tag stays
  reachable). Required-key completeness, unknown/`__labels__` keys, and the
  structure between markers remain template/parser territory.
- **Constrained GPU sampling:** device-sampling decoders read back retained
  logits for the host sampler when a constraint is active; the mask tolerates
  padded model-vocabulary IDs and non-finite logits. Constrained requests skip
  MTP drafting.
- **Packed-2B decode overhead (RTX 5060 Ti, context 1024, graph replay off,
  greedy, logprobs on):** JSON-schema decoding cost 3.2% (`qwen3.5_2_4bpw`,
  37.72 → 36.50 tok/s) and 1.2% (`qwen3.8_2` at 8 bpw, 32.19 → 31.79 tok/s)
  against plain decode — within the ≤10% target. All 24 timed responses parsed
  as the exact requested integer array and finished with `stop`.

Validation: `cargo test` 165 passed (default) / 172 (`--features grammar`) /
224 (`gpu`) / 231 (`gpu,grammar`), fmt + clippy clean across all combos. The
grammar-feature tests run against a synthetic tiny-tokenizer fixture (no model
download); the GPU A/B used the packed 2B checkpoints on the CUDA host. The
pre-built release archives enable `grammar`, `hf-tokenizer`/`hf-chat-template`
(and GPU where applicable).

## v0.16.0 — determinism and sampling hygiene (G1)

- **Shared stochastic sampling core (G1.2):** the device and CPU samplers
  share one host selection core for filtered profiles (`top_k`/`top_p`
  active); `MAX_TOP_K` rises 1024 → 8192 (the cap now bounds host
  partition/sort work, not device memory). The repeated-argmax device
  top-k loop is gone. Measured on the RTX 5060 Ti: k1024 decode 7.0–7.2 →
  31–38 tok/s (4.6–5.4× the pre-G1.2 baseline); k0 outputs byte-identical.
  Intentional divergence: the device CDF walk changed from token-id order
  to sorted order, so the same seed may pick a different token than
  v0.15.2 for `top_k>0`/`top_p<1` (distribution parity holds; per-build
  determinism kept).
- **Device radix-select top-k (G1.3a):** filtered CUDA sampling now runs an
  exact 12/10/10-bit MSD radix select on device (histogram/scan/compact
  PTX, one stream, no intermediate host syncs) and reads back only a
  bounded candidate buffer (~16.5 KiB at k1024 vs ~970 KiB of logits).
  Boundary ties resolve lowest-index-first; tie overflow or an unavailable
  kernel falls back to the full-copy host path. The 248,320-logit parity
  test passed Compute Sanitizer with zero errors after an allocation fix
  (the pass shift was used as the bin count); the serial CUDA suite passed
  26/0/5. A/B matched the G1.2 host-core build's token IDs and output SHAs
  5/5 per profile on both 2B checkpoints; k1024 medians 34.73/38.99 tok/s.
- **Device CDF walk for unfiltered sampling (G1.3b):** the k0 path keeps
  the device f32 exp but replaces the ~1 MB weight readback + host CDF
  with a one-block chunked FP64 walk that normally returns just the 4-byte
  token ID; near rounding-sensitive CDF boundaries it falls back to the
  sequential host walk, and `EXLLAMA_CUDA_SAMPLE_CDF=0` restores the host
  path unconditionally. The same-binary CUDA on/off A/B (10 runs per arm
  per checkpoint) matched every token ID and output SHA; throughput was
  effectively flat (34.50 → 34.84 and 39.24 → 39.18 tok/s medians) — the
  transfer savings are real, an end-to-end speedup was not established.
  Serial CUDA suite 27/0/5; the CDF test passed memcheck with zero errors.
- **CPU decode batching gated to measured wins (G1.4):** batched decode
  lost to independent concurrency on the reference i7-6700K in two
  campaigns (0.84× auto / 0.94× scalar medians) and on a 10-core
  i5-12600 control (0.93× scalar). Native-CPU backends now default to
  independent concurrency; `--decode-batch-size >1` is an explicit opt-in.
  GPU batching is unchanged (packed 1.79×/1.73× measured wins).
- **Determinism probe (G1.1):** the recorded FP32-baseline SHA variability
  did not reproduce on v0.15.2 — 8/8 identical SHA per arm per checkpoint,
  bit-identical logprobs; baseline and FP16 arms agree. Side finding: on
  packed CUDA, `EXLLAMA_DISABLE_FUSED=1` serves health but completes no
  request within 180 s — open investigation.

Validation across the series: `cargo test` 160 passed (default) / 219
(`--features gpu`), fmt + clippy clean, serial CUDA suite green on the
RTX 5060 Ti with Compute Sanitizer runs on the new kernels. The single-exp
scratch restructure (G1.3 quick win) measured 0.75–0.88× of the two-pass
CPU k0 structure with bit-identical draws asserted.

## v0.10.2

- **New CUDA default:** packed weights, batched prefill on supported layouts,
  and eager FP16 activations for standard packed kernels. The trellis is not
  expanded or requantized. Non-CUDA GPU and CPU weight defaults are unchanged.
  Use `--gpu-weight-mode f16` for folded CUDA weights or
  `EXLLAMA_PACKED_FP16_ACTIVATIONS=0` for packed eager FP32. CUDA graphs remain
  opt-in after a replay error on folded-FP16 2B and a severe packed 27B slowdown.
- **Packed trellis prefill:** the 27B rose from 17.5 to 86.3 tok/s (4.9×) in a
  matched prefill-only A/B on the RTX 5060 Ti. Greedy output matched on the
  packed 27B and both folded-FP16 2B controls. The combined-defaults smoke
  run reached 86.3 prefill / 17.84 decode tok/s on the 27B with the same hash.
  See the [benchmark results](../../IMPROVEMENT_PLAN.md#priority-0c--batched-packed-trellis-prefill-for-the-27b--complete-measured).
- **Configuration reference:** the README lists
  [runtime and benchmark environment flags](../../README.md#opt-in-flags-and-overrides),
  including how to disable packed prefill batching for A/B.

## v0.10.1

- **Streaming GPU weight loading:** safetensors payloads are read on demand
  and each weight is uploaded without keeping a full host copy of the model.
  The packed trellises are unchanged. On the RTX 5060 Ti, peak host working
  set fell by 74–79% on the two packed 2B models and 91% on the packed 27B.
  All three preserved their 64-token greedy output. See the
  [loading benchmarks](../../IMPROVEMENT_PLAN.md#streaming-gpu-weight-loading).

## v0.10.0

- **Packed FP16 activations (CUDA, opt-in):** `EXLLAMA_PACKED_FP16_ACTIVATIONS=1`
  keeps the eager per-token activation stream in FP16 without re-quantizing
  weights. On the RTX 5060 Ti it improves packed decode by 5.0% (2B 8 bpw),
  7.1% (2B 4 bpw), and 3.9% (27B mixed 3 bpw, 17.51 → 18.20 tok/s). Greedy
  output matched in all 27B runs; 2B FP32 baselines varied. See
  [improvement plan](../../IMPROVEMENT_PLAN.md) for methodology and `packed_fp16_ab.ps1` to reproduce.
- **Opt-in CUDA-graph decode:** `EXLLAMA_CUDA_GRAPH=1` captures the per-token
  forward using persistent tensors and patches token/position before replay.
  Dense folded-FP16 2B checkpoints preserved greedy output and gained
  0.5–2.5% in decode throughput. Packed replay can launch but is experimental
  and regressed substantially on the 27B; leave it off for packed serving.
  Packed FP16 activations use the eager path. See `graph_ab.ps1` and
  [improvement plan](../../IMPROVEMENT_PLAN.md).

## Earlier releases

The full contributor guide at this release is also available locally via
`git show v0.10.0:AGENTS.md`.

- **v0.9.1 (2026-12-01): batched GPU prompt prefill + concurrent threadpool dispatch (Priority 1, partial).** The device-resident forward now processes prompt chunks (`PROMPT_BATCH=32`) as batched 2-D tensor ops instead of one token per call: one `index_select` embedding gather, `matmul_b` dense f16 GEMMs per projection (via `matmul_c`), partial-RoPE via per-position table gathers, a causal chunk-local mask in the batched GQA, a vectorized depthwise-conv window per chunk and a per-position DeltaNet recurrence; the final RMSNorm + full-vocab `lm_head` run on the last position only and are skipped entirely on prompt chunks whose logits are not consumed (`need_logits=false`, everything but the last chunk). Only applied when every quantized weight is a dense folded-f16 weight; packed models fall back to the per-token loop (`EXLLAMA_BATCHED_PREFILL=0` forces the fallback for A/B). `Model::forward_prefill()` / `forward_device(ids, need_logits)` are the new entry points; `forward()`/`forward_device(ids)` keep the old always-compute-logits semantics for the host path. Two CPU-device regression tests pin the batched path against the per-token fallback. Measured on the RTX 5060 Ti: prefill ~2.3x faster (69 → ~161 tok/s), decode unchanged, greedy output identical on both 2B checkpoints. Also removed the global `threadpool::RUN_LOCK` (Priority 1): `run()` now tracks each batch via an internal `Completion` (atomic pending + caller-side condvar), workers never block at job end, so `--instances N` requests genuinely overlap their decode matmuls instead of serializing behind the lock. A panicking job still releases its signal via a `CompletionGuard`. Added `engine::tests::bench_two_request_overlap` (opt-in, `#[ignore]`d) — concurrent vs sequential wall-clock for a two-request pair with a no-state-cross-talk assertion. Measured on the RTX 5060 Ti (packed 2B, 64-token greedy): sequential 5.3s → concurrent 5.4s (8bpw) and 4.8s → 4.5s (4bpw), speedup 0.98x / 1.06x — GPU-bound, no host-side win (per-request decode slows 34→18–20 tok/s as the single GPU is shared); SHAs identical. True cross-request batched decode (batch-aware attention/DeltaNet) is still not done. Tests: 132 / 165 / 11-real-GPU (185 with `--features gpu-cuda`, but `bench_two_request_overlap` adds a 12th ignored).
- **v0.9.0 (2026-11-30): structural refactor — no behavior changes.** `src/server.rs` (~3,991 lines) was split into `params.rs` (request parsing/validation), `engine.rs` (inference engine, prefill snapshots, sampling, generation loop), `api.rs` (HTTP handlers + SSE chunk/tool-call streaming), `sse.rs` (shared failure-latching chunk writer) and `testutil.rs` (shared test fixtures). The crate-level `#![allow(dead_code)]` was removed; every dead item was either wired, deleted, gated with `#[cfg(test)]` / `#[cfg(feature = "gpu-cuda")]`, or left with a targeted `#[allow(dead_code)]` + justification comment (CUDA-launch-only fields that plain-GPU builds carry but only the `gpu-cuda` launch reads). Duplicated `SharedPtr` definitions in `tensor.rs`/`exl3.rs` were deduplicated into a single canonical newtype in `tensor.rs` (now also used for `add_at`); the ~15-line per-op fallback blocks in `fused.rs` were replaced by a shared `FusedOp` helper (readiness gate + once-report + fallback closure) and an `EnvBool` for env-var flags. `Engine.threads` was removed (startup-time concern; `Model::load` keeps `--threads`). `run_completion`/`run_completion_inner` were deleted (never called); `OutputRouter`/`ToolCallStreamer` moved to `engine.rs`/`api.rs` respectively. Tests: 132 / 163 / 11 real-GPU (185 on the CUDA host) — same counts; `cargo fmt --all -- --check` and `cargo clippy --all-targets --features gpu -- -D warnings` clean (gpu-cuda requires the CUDA host).

- **v0.8.2 (2026-11-29): upstream GEMM is the default for 5/6 and half-rate MUL1.** `third_party/exllamav3/` now vendors upstream's regular GEMM headers (`quant/exl3_gemm_kernel.cuh`, `quant/exl3_gemm_inner.cuh`, `quant/exl3_devctx.cuh`, the full `quant/exl3_kernel_map.cuh`) and `exl3_gemm_ptx.cu` → `src/exllamav3_gemm.ptx`, instantiated for integer 5/6 and half 1.5/2.5/3.5 (mul1, fp32 output, decode shapes 1..4) plus experimental fp16-output variants. `src/fused.rs` mirrors upstream's shape/smem selection, keeps one zeroed lock buffer per device and implements an upstream-style autotuner (cudarc event timing of compatible shapes × grid sizes, cached per shape key); `src/gpu.rs` uses it by default when `EXLLAMA_PACKED_INT8` is off. Two local patches (MSVC smem macro, reduced instance set) are documented in the vendored README. 27B decode 2.45 -> 11.71 tok/s with the static selector -> **16.33 tok/s** with autotuning (3-run median, SHA `F82BE1A392DDDD38` unchanged vs upstream). `cuda_exllamav3_gemm_matches_host_reference` pins 5/2.5 bpw and an lm_head-shaped tile against the exact f32 oracle. Experimental `EXLLAMA_PACKED_F16=1` (fp16 GEMM output + f32 conversion) measured 16.24 tok/s — not worth enabling; an f16 activation lane across the whole forward would be needed to match upstream's 19.55. Tests: 132 / 163 / 11 real-GPU (185 on the CUDA host). See [improvement plan](../../IMPROVEMENT_PLAN.md) Priority 0a.
- **v0.8.2 (2026-11-29): upstream `sq` INT8 GEMV for `lm_head`.** `third_party/exllamav3/exl3_gemv_int8_ptx.cu` now also instantiates upstream's per-slice-scale (`sq`) INT8 kernel at M=1 / fp32 / residual (K=1..6 integer, 1.5/2.5/3.5 half) into `src/exllamav3_gemv_int8.ptx`. Unlike the cooperative instance it is a **regular** launch (no `grid.sync()`), so it runs on vocab-sized linears: `src/fused.rs` mirrors upstream's `sq` host decomposition (grid from occupancy, per-slice workspace with zeroed counters, per-entry max-smem carveout) and `src/gpu.rs` prefers it whenever `EXLLAMA_PACKED_INT8=1` (`EXLLAMA_PACKED_INT8_SQ=0` forces coop; the coop shape gate stays at n<=8192 so `lm_head` still falls back to exact). Real-GPU test `cuda_exllamav3_int8_sq_gemv_matches_upstream_and_covers_lm_head` pins the upstream INT8 oracle and an lm_head-shaped tile. 27B decode 4.89 -> **14.36 tok/s** (3-run median, unchanged greedy SHA) at unchanged VRAM; 2B MCG checkpoints are unchanged regression controls. Tests: 132 / 163 / 11 real-GPU (185 on the CUDA host). See [improvement plan](../../IMPROVEMENT_PLAN.md) Priority 0a.
Numbers below are as-of the named release, not current guidance.

- **v0.8.1 (2026-11-29): upstream INT8 GEMV port.** `third_party/exllamav3/exl3_gemv_int8_ptx.cu` instantiates upstream's fused INT8-activation GEMV (mul1 only, cooperative residual instance, K=1..8 + half rates) into `src/exllamav3_gemv_int8.ptx`; `src/fused.rs` launches it with a zeroed int workspace and max shared-memory carveout. Opt-in with `EXLLAMA_PACKED_INT8=1`; the caller must pass the **pre-Hadamard** activation because the kernel does the input transform itself. Numeric test compares against upstream `EXL3_INT8_GEMV=1` output (matches to ~3e-5). 27B decode 2.43 -> ~4.84 tok/s with upstream-matching text; `lm_head` stays on the exact path. 9 real-GPU tests pass.
- **v0.8.1 (2026-11-29): half-rate dequant fix.** Upstream ExLlamaV3 1.6.7 was installed in a scratch venv on the GPU host as an oracle; per-layer activation dumps showed the 27B mixed-bitrate MUL1 checkpoint diverged in the MLP projections, which use 2.5 bpw half-rate tiles. Our half-rate window end missed the `KA` term for position i (`g*bpb + q*KA + ceil(q/2)`), while upstream's `frac_s` is `g*bpb + (q+1)*KA + ceil(q/2)`. Fixed in `exl3::unpack_tile_impl`, `exl3::packed_dot_host_impl` and both hand-written packed PTX kernels; regression test `exl3::half_bitrate_regression::half_rate_window_matches_upstream_unpack` pins a real 2.5 bpw tile against upstream's `unpack_trellis_frac`. The 27B raw completion now matches upstream exactly. Tests: 132 / 163 / 9 real-GPU. The 27B remains ~2.4 tok/s by default (its 5/6/2.5/3.5 bpw linears use the exact kernel); the optional INT8 GEMV raises it to ~4.8 tok/s.
- **v0.8.1 (2026-11-28): 8 bpw vendored GEMV.** The MIT-licensed upstream GEMV (vendored under `third_party/exllamav3/`, PTX at `src/exllamav3_gemv.ptx`) now also covers 8 bpw via a documented local extension: `dq8_regs_8bits` decodes windows entirely in registers (no shared staging — the earlier `SMEM_STAGE` attempt had an illegal shared read), and a `COOP=false` instance skips the two `grid.sync()` barriers (the cooperative 8 bpw instance deadlocked on the RTX 5060 Ti); the caller runs the two Hadamards instead. Decode: 4 bpw ~39.3 tok/s (unchanged), 8 bpw 8.4 → **~36 tok/s**, both with unchanged greedy SHA and ~1/3 of f16 quantized-linear VRAM. `EXLLAMA_PACKED_EXACT=1` still selects the exact hand-written path. Both upstream launch geometries (CFG0 narrow / CFG1 wide) are instantiated; `EXLLAMA_PACKED_GEMV_CFG=0|1` forces one for A/B, otherwise upstream's shape heuristic selects wide only for large-n/small-k shapes. Forcing wide on the available 2B models is slower (37.1 vs 39.8 at 4 bpw, 35.5 vs 36.3 at 8 bpw) and changes the 4 bpw greedy SHA, so it stays opt-in. 8/8 real-GPU `cuda_*` tests pass (both bitrates and both geometries verified against the exact f32 host oracle); compute-sanitizer reports 0 errors. See [improvement plan](../../IMPROVEMENT_PLAN.md) Priority 0 and `third_party/exllamav3/README.md`. Adding/removing a template parameter changes mangled PTX entry names — keep `src/fused.rs` in sync with the wrapper.
- Release history: `v0.7.1` is the Priority 0 measurement/optimization release: the packed dequant PTX uses a power-of-two ring mask and `shf.r.wrap.b32` funnel shift; `input_hadamard` (`x⊙suh` + H128 butterfly) and `output_hadamard` (H128 + `svh`) fuse the sign/H128 chain into two launches with exact CPU fallbacks; an opt-in INT8 `dp4a` path (`EXLLAMA_PACKED_DP4A=1`, on-the-fly codebook decode, no stored requantized weights) is included but measured **slower** (8.3 vs 8.4 tok/s) and changes greedy output, so it is not recommended. A/B on the RTX 5060 Ti: packed 7.2 → 8.4 tok/s (8 bpw) and 8.3 → 8.5 (4 bpw), f16 ~60; quantized-linear VRAM 3586 → 1676 / 1022 MiB. The 40 tok/s target was **not met** — the scalar trellis decode is the ceiling; a warp-parallel split was reverted because its device reductions were racy. The CPU f32 reference agrees with packed (not f16) at 4 bpw. (historical numbers; current results are in §2). Tests as of that release: 131 / 162 (`gpu`) / 6 real-GPU `cuda_*` serial. `v0.7.0` adds the opt-in `--gpu-weight-mode packed` device path (`GpuWeights::build_packed`, `QuantWeight::Packed`, `exl3::packed_upload`/`codebook_lut_f32`, and the `exl3_packed_dot` PTX kernel in `fused.rs` with an exact CPU fallback): the EXL3 trellis is uploaded verbatim and decoded on device with no requantization or full-size intermediates, cutting quantized-linear VRAM from ~3.5 GiB to ~1.6 GiB on the 2B 8 bpw model at ~7 vs ~60 tok/s (speed work is Priority 0 in [improvement plan](../../IMPROVEMENT_PLAN.md)). Tests: 131 / 161 (`gpu`) / 167 (`gpu-cuda`). `v0.6.0` (commits `832c27c`, `efb847d`) is the GPU launch-count reduction release: host-side `suh`/`svh` baking into the folded weight, precomputed `1 + w` norm vectors, sampling fast paths, and fused RMSNorm/RoPE, gated norm, DeltaNet gates + q/k norm, GQA softmax + sigmoid gate, depthwise conv1d + SiLU, plus in-place KV/conv row writes in `src/fused.rs` (CPU fallback + CUDA PTX, `EXLLAMA_DISABLE_FUSED=1` to A/B). Real-GPU A/B on an RTX 5060 Ti with the Qwen3.8 2B EXL3 model (`qwen3.8_2` directory, `hidden_size=2048`, 24 layers, `model_type=qwen3_5`), all with `EXLLAMA_BENCH_COMPUTE=gpu` (decode tok/s, fused vs `EXLLAMA_DISABLE_FUSED=1`): Phase 2a **35.48 vs 30.10 (+18%)**; Phase 2b **40.65 vs 28.73 (+41%)**; DeltaNet q/k fusion **46.17 vs 26.34 (+75%)**; in-place KV writes **49.01 vs 27.22 (+80%)**; conv1d fusion **57.37 vs 25.98 (+121%)**. Run-to-run variance is ~±5 tok/s. All five `cuda_*_match*` tests pass on device. `cargo test`: 130 passed; `--features gpu`: 156 passed. Build note (Windows): invoke cargo via the real toolchain binary in `.rustup\toolchains\...\bin` (the `.cargo\bin` symlinks fail under SSH logon), put MSVC `bin\Hostx64\x64` ahead of `Hostx86\x86` in `PATH` for nvcc, and use CUDA 12.9 headers with the installed nvcc (12.9 has no `bin\`). `v0.5.8` adds shared load-time validation of quantized-linear dimensions (non-128 multiples are now rejected instead of silently leaving Hadamard tail blocks untransformed), one tile-unpack/sign-vector path with exact sign-vector lengths, tiled Hadamard rows, a reusable per-instance matmul scratch, zero-allocation single-thread matmuls, MSRV 1.88 and a clippy-clean tree (commits `24fa9d4`, `45a4916`; `cargo test`: 130 passed, `--features gpu`: 152 passed). `v0.5.7` fixes the first-decode OOM: candle 0.11's `Tensor::cumsum` materializes a `(vocab, vocab)` triangular matrix (~246 GB); the sampler now does the inverse-CDF walk on the host. `v0.5.6` contains the host-side Hadamard fold (load-time OOM), bounded `top_k`, GPU context-size warning, and device-memory diagnostics; see §3. `v0.5.5` is a hotfix for a CUDA-only `matmul` contiguity failure in the batched GQA path (see §3); `v0.5.4` fixed the `fold_hadamards()` dimension bug that made v0.5.3 fail to load any model with non-square quantized linears. `v0.5.3` is a GPU performance release: batched DeltaNet/full attention, load-time Hadamard folding (one GEMV per quantized linear), and on-device sampling (no vocabulary-sized logits copy per token) — see §3, with numeric equivalence tests against the old paths (`cargo test --features gpu`: 134 passed). `v0.5.2` is a GPU correctness hotfix: partial RoPE dropped each head's unrotated tail, producing `Shape mismatch, got buffer of size 128 which is compatible with shape [1, 512]` on real models (now fixed, with a numeric regression test and a partial-rotary end-to-end fixture). A follow-up audit fixed two more silently-wrong bugs — 2-D q/k RMSNorm pooled statistics across heads, and an untied quantized `lm_head` shadowed by the tied-embedding fallback — and added named shape/dimension diagnostics throughout the device forward (commits `6a80d45`, `be48234`; see §3/§8/§9). `v0.5.1` is a GPU hotfix: the device-resident forward failed on a real model with `shape mismatch in mul, lhs: [16,128], rhs: [1,128]`; five shape/indexing bugs were fixed and an end-to-end CPU-device forward test added. `v0.5.0` adds the device-resident GPU forward (feature `gpu`: weights/activations/state stay on device, fp16 device tensors, no per-layer transfers) and the real-client tool-call fixes (malformed `<parameter=` headers, truncated-call XML withheld from content). Phase 0–3 improvements plus two hotfixes are committed and pushed to `origin/main`: `d0c5cb4` (hardening), `30d4f55` (chat/API fidelity), `12baa8b` (memory/threading), `21a07a0` (API completeness + fuzz harness), `174d21a` (v0.4.1: case-insensitive Split behavior parsing), and the v0.4.2 hotfix (embedding prefix). `v0.4.0` was the first tagged release of the Phase 0–3 work; `v0.4.1` fixed the startup regression where newer `tokenizers` serialization of `Split.behavior` as `"Isolated"` was rejected; `v0.4.2` fixed "missing embedding tensor" on the first request for untied multimodal checkpoints. `v0.4.3` adds the deferred Phase 2 work (multi-instance decoding, f16 tied embeddings, direct-LUT packed decode), a representative real-model benchmark harness with split prefill/decode timing, a 4x-weighted CPU backend picker, a LUT-backed f16 cache build, and GPU/CUDA builds in the main Release workflow. Tagging `v*` triggers the main Release workflow (6 targets, including CUDA); GPU binaries are built automatically with every release — there is no separate manual dispatch step anymore.
