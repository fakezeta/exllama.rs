# Testing and benchmarking

## Rust checks

From the repository root:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
cargo test --locked --features gpu
cargo test --locked --features grammar
cargo test --locked --features hf-tokenizer
cargo test --locked --features gpu,hf-tokenizer
cargo test --locked --features hf-chat-template
```

The default suite needs no model download. It covers synthetic EXL3 tiles,
hand-computed decoder results, tokenizer/parser tests, and loopback HTTP/SSE
against a tiny fixture. `--features gpu` adds tests on Candle's CPU device,
including whole-forward parity, packed math, and the FP16 activation path.
`--features grammar` adds the llguidance-constrained decoding tests (schema
and tool-argument grammars against the tiny tokenizer fixture). These tests
do not establish CUDA correctness.

On an NVIDIA host with the CUDA toolkit:

```sh
cargo test --locked --release --features gpu-cuda cuda_ -- --nocapture --test-threads=1
```

Run CUDA tests serially to avoid device and module-cache interference. Check
that CUDA was available rather than skipped. This suite covers fused PTX,
packed GEMV/GEMM/INT8 kernels, half-output variants, graph replay, radix
selection and CDF-sampling parity, and `cuda_ragged_decode_batch_matches_eager`
(dense and packed decode). For changes to PTX, also assemble the affected modules with `ptxas -arch=sm_80`; run the new kernel's parity test under `compute-sanitizer --tool memcheck`, then rerun the serial suite. See the [kernel guide](../third_party/exllamav3/README.md).

The default exact MCG head specialization is generated from
[`src/mcg6_exact_head.cu`](../src/mcg6_exact_head.cu), not the vendored upstream
kernels. With CUDA 13 and the host compiler configured, regenerate and check it
with `nvcc -O3 -std=c++17 --fmad=false --ptx -arch=compute_80
src/mcg6_exact_head.cu -o src/mcg6_exact_head.ptx` followed by
`ptxas -arch=sm_80 src/mcg6_exact_head.ptx -o <temporary-cubin>`.
Real-weight checks `cuda_real_mcg_exact_head_optin`,
`cuda_real_mcg_exact_head_concurrent` and `cuda_real_mcg_head_serving_histories`
are ignored and require the paths specified in their test annotations. Tests
that compare against the original fallback require `EXLLAMA_MCG6_EXACT_HEAD=0`.
Run with `--ignored --test-threads=1` on an otherwise idle CUDA device, verify
that tests actually ran and inspect the artifacts. The history test can use
`MATCHED_MCG_EXACT_PTX` for a test-only PTX variant; serving uses checked-in
PTX. See the [promotion evidence](../IMPROVEMENT_PLAN.md) for limitations.

Use the `cuda_paged_kv_` filter for G3b's CUDA fixtures. They use synthetic
weights to compare staged paged and contiguous FP16/packed KV across page
boundaries, ragged decode, snapshot restoration, and MTP rollback with page
reuse. `cuda_paged_kv_replay_evicts_twenty_long_context_requests_with_parity`
then exercises 20 simultaneous requests against a one-context arena,
checking sampled token IDs and logprobs after replay. For an HTTP smoke on
real weights run [`check_kv_replay_server.py`](../tests/check_kv_replay_server.py)
with `--server`, `--model`, and a fresh `--output` directory. It compares
concurrent results with uncontended ones and checks the eviction log.
Repeat with `--ram-mib 1024` to require every eviction to restore from pinned
RAM. The script reports median copy-out, restore or replay times and retains
responses for cross-arm parity. This tests one forced-eviction workload, not
normal serving throughput.

Use [`check_kv_ssd_server.py`](../tests/check_kv_ssd_server.py) with `--server`,
`--model` and a fresh `--output` directory for SSD validation. It starts
fresh CUDA server processes against the same directory, checks exact
completion/logprobs versus a no-SSD request, requires a post-restart hit and
actual parked SSD restores, then verifies misses after a KV-width change
and checksum corruption. Add `--mtp` for a checkpoint with an MTP head.

Tests requiring extra files or real checkpoints are ignored by default. Run
only the relevant filter with `-- --ignored --nocapture`. Named fixtures
include `/tmp/qwen35/tokenizer.json`, `/tmp/unstable_tok.json`, and
`/tmp/unstable_prefix.bin` plus `/tmp/unstable_layer0.bin`. API smoke scripts
against a running server are [documented separately](../tests/README.md).

## Upstream parity fixtures

Use the [compatibility matrix](../IMPROVEMENT_PLAN.md#first-milestone-versioned-compatibility-matrix)
to select the upstream revision, checkpoint, and exact support row. Keep the
oracle in a separate development environment. The Rust side reads exported
fixtures; it must not import or launch Python, PyTorch, or Triton.

1. **Freeze the inputs and criteria.** Record the upstream and Rust revisions,
   exact architecture ID, checkpoint revision and SHA-256s (config, tokenizer,
   weight shards and sidecars), tensor names, shapes, dtypes, input IDs or
   activation tensors, and the settings that affect dispatch. Include device,
   driver, toolchain/extension version, cache/context, graph and offload flags,
   and the exact capture and replay commands. Set pass criteria before running
   the candidate. Keep reference outputs immutable and record their hashes.
2. **Capture in upstream; replay in Rust.** Export full values for the tested
   boundary, not just argmax, checksums, or a few tensor slices. Verify captured
   precision and dispatch and repeat the upstream capture in a fresh process
   to detect reference variability. Replay the same inputs in a Rust-only
   fixture; reject misaligned metadata, shapes and nonfinite values. Cargo's
   default tests use small committed fixtures; run real weights and CUDA
   checks opt-in, on an otherwise idle device, with `--test-threads=1`.
3. **Report separately.** Record exact discrete matches, first mismatch,
   maximum absolute and RMS error, and failures of the declared bounds. Keep
   upstream parity, Rust-only regressions, and performance measurements
   separate. A successful component probe does not qualify a decoder, a new
   backend, or a changed execution mode.

### Reproduce the existing Qwen4 expert fixture

On the oracle host, activate the pinned ExLlamaV3 environment from the matrix
and use the pinned Qwen4 checkpoint. On the Rust host, use the same checkpoint
and the resulting JSON. The commands below use POSIX shell syntax; on Windows
set the same environment variables in the shell before invoking each command.
Use fresh output paths; these scripts can overwrite existing files.

```sh
# Oracle environment (CUDA, pinned ExLlamaV3)
python tests/qwen4_upstream_expert.py "$QWEN4_CHECKPOINT" "$FIXTURES/qwen4-expert.json"

# Rust replay (host F32; no Python or CUDA required for this step)
EXLLAMA_QWEN4_MODEL="$QWEN4_CHECKPOINT" \
EXLLAMA_QWEN4_EXPERT_ORACLE="$FIXTURES/qwen4-expert.json" \
  cargo test --locked --release qwen4_real_expert_matches_upstream -- \
  --ignored --nocapture --test-threads=1

# Separate upstream-only full-model capture; no integrated Rust replay yet
EXL3_GRAPHS=0 python tests/qwen4_upstream_oracle.py \
  "$QWEN4_CHECKPOINT" "$FIXTURES/qwen4-full-logits.json"
```

The existing expert gate compares one real layer-0 expert `down_proj` against
upstream FP16 (max absolute error strictly below `0.02`). It is not a router or
MoE-block test.

### Reproduce the dense Qwen3.5 fixed-history probe

Use the same dense checkpoint on both sides and start with no diagnostic
profile or kernel overrides. This is the graph-disabled comparison, not
upstream's default graph behavior. Run each arm serially on an idle CUDA host.

```sh
EXL3_GRAPHS=0 EXL3_BC_GDN=0 EXL3_BC_ATTN=0 \
MATCHED_RECURRENT_DTYPE=f16 MATCHED_LOGITS_INDEX=6 \
  python tests/qwen35_upstream_decode_bench.py \
  "$QWEN35_CHECKPOINT" "$FIXTURES/qwen35-upstream.json"

EXLLAMA_CUDA_GRAPH=0 EXLLAMA_PACKED_FP16_ACTIVATIONS=1 EXLLAMA_BATCHED_PREFILL=1 \
MATCHED_RECURRENT_DTYPE=f16 MATCHED_LOGITS_INDEX=6 MATCHED_DECODE_STEPS=64 \
EXLLAMA_BASELINE_MODEL="$QWEN35_CHECKPOINT" \
EXLLAMA_BASELINE_OUTPUT="$FIXTURES/qwen35-rust.json" \
  cargo test --locked --release --features gpu-cuda cuda_matched_decode_benchmark -- \
  --ignored --nocapture --test-threads=1
```

Compare the artifacts' `prompt`, probe index, and settings before comparing
all predicted `ids` and the full `probe_logits` vector at index 6. These
predictions are teacher-forced, not autoregressive; a single probe vector is a
diagnostic, not full-logit parity over all 64 steps. The separate
[eager baseline](#eager-decoder-baseline) is a Rust-only regression control.

### First Qwen4 routed/shared expert gate

**Planned fixture, not implemented or passed.** Gate the layer-0 MoE sublayer,
from the input to upstream `BlockSparseMLP` through its routed-plus-shared
output, before the enclosing transformer block's residual mixing. Use the
matrix's pinned real checkpoint. Inventory and check the tensor layouts for
router, routed experts, and shared expert/gate before running. Freeze at least
eight real activation rows from at least two fixed token histories; retain the
exact sublayer inputs and token positions and use those tensors in both arms
so preceding attention or residual math cannot affect the comparison. Include
multiple routing patterns and record the cutoff margin and actual routing
order. Add small model-free routing and shared-expert tests independently.

For every real row, export upstream router scores before selection, selected
expert IDs and the weights as applied, each selected expert's projected
output before mixture weighting, the shared contribution after its gate, and
the final combined output. Record the dtype at each boundary, and compare the
Rust values at the same boundaries, with the same output cast. Apply the
following initial component-screen criteria before examining Rust results:

| Check | Pass rule (per row) |
| --- | --- |
| Tensor metadata and routing | Exact shapes and finite values; exact selected expert IDs and count. Align weights by expert ID; require the same order wherever the upstream contract uses it. Ties are not a post-run exception. |
| Router scores | Every value satisfies `abs(actual - reference) <= 0.005 + 0.01 * abs(reference)`. |
| Applied routing weights | Every value satisfies `abs(actual - reference) <= 0.001 + 0.01 * abs(reference)`. |
| Routed expert outputs, gated shared contribution, and combined output | Every value satisfies `abs(actual - reference) <= 0.02 + 0.02 * abs(reference)`, and `RMS(actual - reference) <= 0.002 + 0.02 * RMS(reference)` for each output vector. |

These are initial sublayer acceptance bounds, not a decoder-wide tolerance.
Report any mismatch before changing the implementation; do not loosen these
bounds to pass an observed run. Keep the architecture unregistered until the
separate real-checkpoint prefill, decode, continuation, and tokenizer gates
pass. **The full fused-intermediate capture is not implemented or passed.** The
fixture-only Rust component replay accepts only the separate-component
schema below; full-gate capture and provenance checks still need work.
Model-free routing and SwiGLU unit tests in
`src/model/qwen4_moe.rs` run in the default suite, but do not establish parity.

A development-only diagnostic capture observes the real
upstream fused decode input, router buffers, and final output for two token
histories. It cannot observe the individual experts or shared contribution and
therefore **cannot satisfy this gate or be consumed by the full replay**:

```sh
# CUDA oracle environment; point to the source root used by the installed package.
EXLLAMA_UPSTREAM_ROOT=/path/to/pinned-exllamav3 \
  python tests/qwen4_upstream_moe_block.py "$QWEN4_CHECKPOINT" "$FIXTURES/qwen4-moe-diagnostic.json"
```

The diagnostic checks four relevant Python source files against the pin and
records the extension digest, but does not verify the entire source tree,
extension provenance, or checkpoint shard hashes. Independently verify those
before using it. It requires the fused routed decode path and fails without
writing a fixture if that path or its buffers are unavailable. Two runs on the
RTX 5060 Ti produced identical artifacts; see the
[recorded results](../IMPROVEMENT_PLAN.md#architecture-assessment-against-the-new-scope).

Replay only the router (not the full MoE sublayer) with the same checkpoint:

```sh
EXLLAMA_QWEN4_MODEL="$QWEN4_CHECKPOINT" \
EXLLAMA_QWEN4_MOE_DIAGNOSTIC="$FIXTURES/qwen4-moe-diagnostic.json" \
  cargo test --locked --release qwen4_real_moe_routing_diagnostic -- \
  --ignored --nocapture --test-threads=1
```

This test checks the captured fp32 logits, exact selected expert IDs and fp16
routing weights against the component thresholds above. It verifies the local
config hash, not the checkpoint shard hashes; compare those separately. A
routing-only pass does not validate any expert output, accumulation, or full
MoE parity.

For the separate-component diagnostic, capture upstream's real fused final
output and routing alongside independently executed upstream single-expert and
shared-gate paths. These component values are **not fused-path intermediates**;
the script checks their reconstruction against the actual fused final output.
It checks a subset of source hashes, not all source, extension provenance, or
checkpoint shard hashes. Both capture and replay require the same pinned
checkpoint; verify its hashes independently.

```sh
EXLLAMA_UPSTREAM_ROOT=/path/to/pinned-exllamav3 \
  python tests/qwen4_upstream_moe_components.py "$QWEN4_CHECKPOINT" "$FIXTURES/qwen4-components.json"

# Host F32 with dequantized projections; no CUDA or Python in this replay.
EXLLAMA_QWEN4_MODEL="$QWEN4_CHECKPOINT" \
EXLLAMA_QWEN4_MOE_COMPONENTS="$FIXTURES/qwen4-components.json" \
  cargo test --locked --release qwen4_real_moe_components_diagnostic -- \
  --ignored --nocapture --test-threads=1

# Repeat with native packed EXL3 projections instead of full dequantization.
EXLLAMA_QWEN4_PACKED_MOE=1 EXLLAMA_QWEN4_MODEL="$QWEN4_CHECKPOINT" \
EXLLAMA_QWEN4_MOE_COMPONENTS="$FIXTURES/qwen4-components.json" \
  cargo test --locked --release qwen4_real_moe_components_diagnostic -- \
  --ignored --nocapture --test-threads=1
```

A diagnostic pass does not establish parity for the fused per-slot
intermediates, all experts or a complete decoder. See the
[recorded results and remaining gate](../IMPROVEMENT_PLAN.md#architecture-assessment-against-the-new-scope).

## Additional Rust fixtures

### Qwen4 GDN scalar operation fixtures

`cargo test --locked qwen4_gdn` replays the small checked-in BF16 convolution
and recurrent-state fixtures without a model, CUDA or Python. These cover
only their declared single-token geometries, not the complete GDN mixer.
The [fixture notes](../tests/golden/qwen4_gdn_README.md) record the upstream
revision, predeclared bounds, hashes, host and remaining limitations. To
regenerate, use a development-only pinned upstream CUDA environment and fresh
output paths:

```sh
EXLLAMA_UPSTREAM_ROOT=/path/to/pinned-exllamav3 \
  python tests/qwen4_upstream_gdn_fixture.py /tmp/qwen4-gdn-recurrence.json
EXLLAMA_UPSTREAM_ROOT=/path/to/pinned-exllamav3 \
  python tests/qwen4_upstream_gdn_f16_fixture.py /tmp/qwen4-gdn-recurrence-f16.json
EXLLAMA_UPSTREAM_ROOT=/path/to/pinned-exllamav3 \
  python tests/qwen4_upstream_gdn_conv_fixture.py /tmp/qwen4-gdn-conv.json
```

Compare artifacts and source/binary provenance before replacing a checked-in
fixture; a new fixture needs independently declared criteria.

For the real-checkpoint first-row mixer diagnostic, see the
[predeclared criteria and fixture notes](../tests/golden/qwen4_gdn_mixer_README.md).
The following command is **expected to fail** the exact BF16 convolution-state
criterion on the current draft. It does not enable Qwen4 dispatch:

```sh
EXLLAMA_QWEN4_GDN_SUBSET=/path/to/gdn-subset \
EXLLAMA_QWEN4_GDN_FIXTURE=/path/to/gdn-mixer-0.json \
EXLLAMA_QWEN4_GDN_PROJECTION=/path/to/gdn-projection-0.json \
  cargo test --locked --release qwen4_real_gdn_mixer_first_row -- \
  --ignored --nocapture --test-threads=1
```

The projection environment variable is optional. The diagnostic currently
pins exact artifact hashes and compares only the first of ten captured rows;
it is not a full-mixer or decoder parity gate.

### Hugging Face tokenizer parity

The opt-in test `real_tokenizer_parity` checks fixed token IDs and incremental
vs. whole-output decoding without downloading any model weights. The Qwen3.5
cases were generated using upstream ExLlamaV3's special-enabled encoder; the
XLM-R cases exercise Unigram against Hugging Face `tokenizers` 0.23.2 directly
(XLM-R is a tokenizer fixture, not a supported EXL3 decoder).

```sh
root=/tmp/exllama-tokenizer-fixtures
mkdir -p "$root/qwen" "$root/xlmr"
qwen=https://huggingface.co/Qwen/Qwen3.5-2B/resolve/15852e8c16360a2fea060d615a32b45270f8a8fc
xlmr=https://huggingface.co/FacebookAI/xlm-roberta-base/resolve/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089
curl -fLsS "$qwen/tokenizer.json" -o "$root/qwen/tokenizer.json"
curl -fLsS "$qwen/tokenizer_config.json" -o "$root/qwen/tokenizer_config.json"
curl -fLsS "$xlmr/tokenizer.json" -o "$root/xlmr/tokenizer.json"
EXLLAMA_TOKENIZER_FIXTURES="$root" cargo test --locked --features hf-tokenizer \
  real_tokenizer_parity -- --ignored --nocapture
```

### Checkpoint chat template parity

The optional parity test compares local template renders byte-for-byte to
Transformers 5.26.0 (`render_jinja_template`, `add_generation_prompt=True`).
It tests standalone Qwen3.5-2B (thinking on and off) and inline Llama 3.1
style templates. Neither tokenizer weights nor model weights are needed.

```sh
root=/tmp/exllama-chat-template-fixtures
mkdir -p "$root/qwen" "$root/llama"
qwen=https://huggingface.co/Qwen/Qwen3.5-2B/resolve/15852e8c16360a2fea060d615a32b45270f8a8fc
llama=https://huggingface.co/NousResearch/Meta-Llama-3.1-8B-Instruct/resolve/d10aef7999a2b5ba950ab3974312feeedbfe0b77
curl -fLsS "$qwen/chat_template.jinja" -o "$root/qwen/chat_template.jinja"
curl -fLsS "$qwen/tokenizer_config.json" -o "$root/qwen/tokenizer_config.json"
curl -fLsS "$llama/tokenizer_config.json" -o "$root/llama/tokenizer_config.json"
EXLLAMA_CHAT_TEMPLATE_FIXTURES="$root" cargo test --locked --features hf-chat-template \
  real_chat_template_parity -- --ignored --nocapture
```

### Vision and MTP regression tests

```sh
cargo test --locked vision_cpu_encodes_images_and_matches_split_qkv
cargo test --locked --features gpu vision_device_encoder_matches_cpu
cargo test --locked --features gpu vision_packed_batch_matches_folded_cpu_reference
cargo test --locked mtp_restores_draft_cache_and_limits_proposals
cargo test --locked prompt_lookup
cargo test --locked --features gpu device_mtp_preserves_target_logits_and_restores_draft_state
cargo test --locked --features gpu device_mtp_verification_commits_only_the_matching_prefix
cargo test --locked --features gpu compact_deltanet_updates_replay_every_prefix_exactly
```

These synthetic tests need no checkpoint or physical GPU. For a real-model
vision smoke test, follow the [image chat example](../README.md#still-image-input)
with a multimodal checkpoint and verify that the server returns a completion.
For MTP, compare the same checkpoint with and without `--mtp` separately on
CPU and on a real CUDA or Metal device, using identical prompts, seeds and
sampling settings within each backend. Check target output parity
before comparing decode throughput; proposals accepted is not a speed metric.
For dense GPU text, add a third leg with `--mtp` and
`EXLLAMA_MTP_BATCHED_VERIFY=1`. Repeat with `EXLLAMA_MTP_ADAPTIVE=0` to
compare adaptive and fixed batches without changing the configured draft
limit. `EXLLAMA_DEBUG=1` reports accepted proposals, target batches, and
cooldown steps; use the same logging settings in each measured leg. Include
both a high-acceptance prompt and a low-acceptance prompt.
For G4a prompt lookup, add a leg with `--mtp --prompt-lookup <N>` on the
same retrieval-heavy prompts as the MTP A/B; the greedy output must match
the no-lookup leg byte-for-byte, and `[mtp]` debug lines report the shared
acceptance accounting. Default `--prompt-lookup 0` keeps MTP-head drafting.
For phase attribution, run separately with `EXLLAMA_MTP_PROFILE=1` and an
explicit `--draft-tokens 3`. The server logs per-completion call counts and
synchronized GPU wall times for the proposal layers, vocabulary projection,
argmax/readback, verification, and draft cache updates. These measurements
include launch and synchronization overhead; disable profiling for throughput
comparisons.

#### Packed MTP rollback on CUDA

The standalone rollback-scan prototype is development-only; it is not linked
into the server. With CUDA and a C++ toolchain installed, generate the source
under `tests/` so its relative includes resolve, then run the synthetic prefix
checks (the generated `.cu` and binaries are disposable):

```sh
python3 tests/gdn_rollback_scan_extract.py tests/gdn_rollback_scan_generated.cu
nvcc -std=c++17 -arch=sm_80 -O3 tests/gdn_rollback_scan_generated.cu -o /tmp/gdn_rollback_scan
/tmp/gdn_rollback_scan
nvcc -std=c++17 -arch=compute_80 -O3 -ptx tests/gdn_rollback_scan_generated.cu -o /tmp/gdn_rollback_scan.ptx
ptxas -arch=sm_80 /tmp/gdn_rollback_scan.ptx -o /tmp/gdn_rollback_scan.cubin
compute-sanitizer --tool memcheck --error-exitcode 99 /tmp/gdn_rollback_scan
compute-sanitizer --tool racecheck --error-exitcode 99 /tmp/gdn_rollback_scan
rm tests/gdn_rollback_scan_generated.cu
```

The standalone program checks candidate-owned rollback against its own prefix
states and the existing fused scan on synthetic inputs. To compare the same
prototype with the packed verification recurrence on synthetic inputs, use
the generated PTX with the opt-in Rust CUDA test:

```sh
MATCHED_GDN_PROTOTYPE_PTX=/tmp/gdn_rollback_scan.ptx \
  cargo test --release --locked --features gpu-cuda cuda_gdn_prototype_matches_packed_recurrence \
  -- --ignored --nocapture --test-threads=1
```

For the real 27B layer-input screen, additionally set
`MATCHED_GDN_REAL_CAPTURE=1`, `MATCHED_GDN_PROTOTYPE_PTX` as above,
`EXLLAMA_TEST_PACKED_MTP_MODEL`, `MATCHED_MTP_FIXED_HISTORY` to an MTP-off
serving JSON fixture, and `MATCHED_MTP_FIXED_OUTPUT` to an output path; run
`cuda_real_mtp_fixed_history_compare -- --ignored --nocapture --test-threads=1`.
Set `MATCHED_GDN_CAPTURE_DIR` to an existing empty directory to save each
captured layer's input and state as safetensors (existing captures are not
overwritten). The current prototype is **expected to fail** the predeclared
0.001 real-input screen. To replay saved inputs without the model, set
`MATCHED_GDN_INPUT_DIR` to that directory and run either
`cuda_gdn_prototype_captured_real_inputs` (the same failing screen) or
`cuda_gdn_prototype_real_precision_attribution` (diagnostic beta/output and
state-precision variants), or `cuda_gdn_prototype_real_boundary_attribution`
(element counts and comparison with packed-update replay), each with
`--ignored`. The captured-input screen accepts
`MATCHED_GDN_PROTOTYPE_VARIANT=both-f32` or `both-f32-state` for the
FP32-beta/output candidates; their numerical gate is also expected to fail.
These are operation-level diagnostics, not full-decoder parity or a serving
benchmark.

```sh
cargo test --release --locked --features gpu-cuda cuda_packed_mtp_forced_prefix_parity \
  -- --test-threads=1
EXLLAMA_TEST_PACKED_MTP_MODEL=/path/to/packed-checkpoint \
  cargo test --release --locked --features gpu-cuda cuda_real_packed_mtp_forced_prefix_parity \
  -- --ignored --nocapture --test-threads=1
```

In PowerShell, set `$env:EXLLAMA_TEST_PACKED_MTP_MODEL` before running the
second command. Set `MATCHED_MTP_COMPACT=1` for the FP16 recurrent-state
path; without it the test uses FP32. The compact check compares against the
retained FP32 prefix rounded to FP16 with an absolute tolerance of 0.001;
the FP32 check remains exact. The real checkpoint needs MTP weights, a
tokenizer, supported packed layouts, and enough VRAM for an extra test-only
recurrence snapshot.
The test uses eager prefill and forces a four-row block with zero, one, two,
and three accepted proposals. It checks KV, DeltaNet, and the next-logits
row against the same batch so an eager-vs-batched rounding difference cannot
mask or mimic a rollback defect. This does not enable packed verification in
the server, or promise matching greedy text across kernel paths.

For a serving smoke test use `--mtp --gpu-weight-mode packed
--instances 1 --draft-tokens 3`; packed verification and target graphs are
on by default. Set `EXLLAMA_MTP_VERIFY_TARGET_GRAPH=reference` for an
uncaptured packed comparison. For an eager MTP control, set
`EXLLAMA_MTP_PACKED_VERIFY=0` and use the same eager prompt prefill. Dense-F16
batching remains a separate opt-in (`EXLLAMA_MTP_BATCHED_VERIFY=1`). Check
`[mtp-memory]` for admission or eager fallback and `[mtp]` (with
`EXLLAMA_DEBUG=1`) for target batch counts. For diagnostic phase totals, set
`EXLLAMA_MTP_PROFILE=1`; add `EXLLAMA_MTP_PROFILE_DETAIL=1` for synchronized
per-layer verification GDN, attention and MLP spans, or `=2` to further split
GDN into input, core and output spans. Core includes convolution, gates,
recurrence and state/checkpoint handling. The detailed spans are nested within
`VerifyLayers` and can impose substantial overhead; compare against an
unprofiled control. On CUDA, add `EXLLAMA_MTP_PROFILE_EVENTS=1` to queue
CUDA event spans instead of synchronizing every section. With events enabled,
`EXLLAMA_MTP_PROFILE_DETAIL=3` further splits the core into preparation
(convolution, gates and convolution-state update) and recurrent state and
checkpoint handling. These are stream intervals, not exclusive kernel times;
events accumulate until the request's profile is reported, so use bounded
diagnostic requests and monitor memory. Run one checkpoint with ample
VRAM and one that exhausts the local budget; an unknown budget must also
defer. Confirm graph capture with `EXLLAMA_CUDA_GRAPH=0` so eager decoding
is not confused with target verification graphs.

### Compare upstream packed CUDA projections

Use an isolated Python environment with an [ExLlamaV3 wheel](https://github.com/turboderp-org/exllamav3/releases/tag/v1.7.1)
that matches the installed PyTorch and CUDA versions, plus `safetensors`:

```sh
python tests/bench_exl3_upstream_rows.py /path/to/packed-checkpoint --json upstream.json
EXL3_INT8_GEMV=0 EXL3_GEMV=2 \
  python tests/bench_exl3_upstream_rows.py /path/to/packed-checkpoint --json upstream-gemv.json

EXLLAMA_TEST_PACKED_MTP_MODEL=/path/to/packed-checkpoint \
  cargo test --release --locked --features gpu-cuda cuda_bench_packed_projection_rows \
  -- --ignored --nocapture --test-threads=1
```

On Windows, set the corresponding PowerShell environment variables. The
microbenchmarks group text projections (including `lm_head`) by packed shape
and cycle actual tensors to reduce hot-cache bias. They time four eager rows
and one four-row pass with CUDA events, then weight each shape's median by
its frequency. The upstream script also measures the fastest sampled forced
GEMM shape at the default grid and checks FP32 output differences against
four eager rows. The Rust benchmark includes its Candle projection wrappers
and FP16 activation conversion; the upstream wheel takes prepared FP16
inputs. These are isolated projection comparisons, not end-to-end decode or
an oracle for greedy text parity.

## Real-model benchmarks

For a CPU throughput check, run the ignored Rust benchmark with the profile
and backend you intend to use:

```sh
EXLLAMA_BENCH_MODEL=/path/to/model EXLLAMA_BENCH_COMPUTE=scalar \
  cargo test --release bench_generation_throughput -- --ignored --nocapture
```

`EXLLAMA_BENCH_THREADS` defaults to all CPUs; `EXLLAMA_BENCH_WEIGHT_MODE` selects
`f32` (default), `f16`, or `packed` for CPU. Other filters include
`bench_n_choices_prefill_reuse` and `bench_two_request_overlap`. These
benchmarks initialize compute and the worker pool like the server does.
The generation benchmark uses folded FP16 on GPU; for packed CUDA generation,
use the server harness or the two-request benchmark below.

### Two-request decode A/B

```sh
EXLLAMA_BENCH_MODEL=/path/to/model EXLLAMA_BENCH_COMPUTE=scalar \
  EXLLAMA_BENCH_THREADS=4 cargo test --locked --release \
  bench_two_request_overlap -- --ignored --nocapture
```

After warmup, this runs two distinct greedy requests in three modes:
sequential, independent concurrent and batched concurrent. It checks generated
token IDs, content and stop reason, reports pair wall time including prefill,
and counts actual two-row steps. `EXLLAMA_BENCH_TOKENS` sets the per-request
budget (default 32). Repeat with `EXLLAMA_BENCH_COMPUTE=auto` for the default
CPU policy. On CUDA, add `--features gpu-cuda` and use `EXLLAMA_BENCH_COMPUTE=gpu`
with `EXLLAMA_BENCH_GPU_WEIGHT_MODE=packed` (default `f16`). Disable graph
replay for the batching arm. A run with zero grouped steps does not measure a
batched forward. For a server smoke, `EXLLAMA_TRACE_DECODE_BATCH=1` logs the
first successful grouped forward with its lane count. That one-time log proves
at least one grouped step, not the fraction of tokens batched.

### CPU prefill A/B

Use release builds on the same checkpoint with `--compute auto --threads 4
--weight-mode f32`. Check that the CPU probe logs its GEMV and GEMM picks.
To isolate batching without changing the new dispatch policy, restart with
`EXLLAMA_CPU_BATCHED_PREFILL=0`. Send the same raw completion (`temperature: 0`,
`seed: 42`) after a warmup. Compare a long prompt with a small decode budget
and a short prompt with a larger decode budget. Record the separate `[done]`
prefill/decode times and a hash of the response text for each workload. Use
matched release binaries for before/after changes to dispatch itself.

### Windows CUDA harnesses

These scripts start the release binary under `target\release` themselves.
Build it with `cargo build --release --features gpu-cuda` first, free enough
VRAM, and choose a port not used by another server. On the project's Windows
GPU host, use the scratch checkout's `build.bat` if the rustup shims cannot be
executed over SSH.

| Script | Measures | Important limits |
|---|---|---|
| [`prefill_ab.ps1`](../prefill_ab.ps1) | Long-prompt per-token vs batched prefill | Defaults to the packed 27B. Warms each mode, checks prompt and completion counts, compares greedy reasoning and content hashes, and records synchronized prefill tok/s plus decode tok/s. Use `-BatchFirst` to reverse order or `-PromptPath` to reproduce a specific prompt. |
| [`packed_fp16_ab.ps1`](../packed_fp16_ab.ps1) | Eager packed FP32 vs FP16 activations | Warmup then three 64-token greedy requests per mode by default. Hashes both reasoning and content. Supports `-ModelsRoot`, `-Models`, `-Exe`, `-Port`, and `-Fp16First`. |
| [`graph_ab.ps1`](../graph_ab.ps1) | Eager vs CUDA-graph decode | Run separately with `-Mode baseline` and `-Mode graph`. Verify capture in the log. Hashes visible content only. |
| [`overlap_ab.ps1`](../overlap_ab.ps1) | Sequential vs concurrent request pairs | Compare pair wall-clock time, not per-request decode rate alone. Use a dedicated test host; the script can stop other `exllama-server` processes if startup fails. |
| [`g1_determinism.ps1`](../g1_determinism.ps1) | Repeat-request determinism probe (G1.1) | One server per model/arm; warmup plus timed 64-token greedy requests with logprobs, then per-run SHA and first-divergence analysis. Arms `baseline`, `fp16` by default; `nofused` is opt-in because the fused-disabled packed path hung its warmup request on 2026-12-12. A failed arm does not abort the sweep. |
| [`g12_topk_ab.ps1`](../g12_topk_ab.ps1) | Old-vs-new sampling A/B (G1.2) | One server per model×build; `k0`/`k1024` profiles on both builds, `k4096` on the new build only (the old parse rejects it). Warmup plus timed 64-token stochastic requests with logprobs; records median tok/s, SHA groups and cross-build first-divergence, with a new/old median ≥ 0.98 verdict band. Point `-OldExe` at the preserved pre-change binary. |

For example, to test the packed 27B checkpoint in both orders:

```powershell
.\packed_fp16_ab.ps1 -ModelsRoot 'D:\Models' -Models qwen3.8_27B_3bpw
.\packed_fp16_ab.ps1 -ModelsRoot 'D:\Models' -Models qwen3.8_27B_3bpw -Fp16First
```

For Priority 0c, run the packed 27B and the folded-FP16 2B controls on the
same build and GPU. This harness pins eager FP32 decode in both arms to
isolate prefill, rather than measuring the combined server defaults:

```powershell
.\prefill_ab.ps1
.\prefill_ab.ps1 -GpuWeightMode f16 -Models qwen3.8_2,qwen3.5_2_4bpw
```

The 27B does not fit the folded FP16 weight mode on a 16 GiB GPU. FP16
**activations** in the packed harness do not expand those weights.

For FlashAttention 2, keep prefill batching enabled in both arms and compare
`EXLLAMA_FLASH_ATTN=0` against the default. On an idle, single-GPU Windows
host, the same harness records warm-idle and sampled peak **board-wide**
VRAM (50 ms, measured requests including decode, excluding startup and warmup).
This is not a per-process or allocator high-water mark. `summary.csv` reports
median throughput and the memory measurements; `results.csv` retains the
individual timings and greedy output hashes. Add `-BatchFirst` to run FA2
before the reference, or pass `-PromptPath` with a matching `-ContextSize` for
longer prompts.

```powershell
.\prefill_ab.ps1 -FlashAttention -Models qwen3.5_2_4bpw
.\prefill_ab.ps1 -FlashAttention -Models qwen3.5_2_4bpw -GpuWeightMode f16 -BatchFirst
```

For the Rust server's Flash Linear Attention scan, use a supported dense
Qwen3.5 checkpoint (16 key heads, 16/32/48 value heads, head dimensions 128).
This compares the CUDA default
against `EXLLAMA_FLASH_LINEAR_ATTN=0`, keeping projection batching, FA2 and the
32-token server chunk size fixed. The other modes of this harness keep FLA off.
The harness checks that FLA actually launched and records greedy parity
alongside speed and sampled board VRAM. Add `-CaptureLogprobs` for a diagnostic
run that retains per-request response JSON and the top three logprobs.

```powershell
.\prefill_ab.ps1 -FlashLinearAttention -Models qwen3.5_9B_4.0bpw
```

For G3a KV quantization, run the serial `cuda_` suite first, then use the
stdlib-only [`bench_kv_cache_quant.py`](../tests/bench_kv_cache_quant.py)
harness on an otherwise idle NVIDIA board. It starts one fresh release server
per mode, keeps weights packed and CUDA graphs off, and records the median
prefill/decode rates, 50 ms board-wide VRAM samples, raw responses, and the
first differing greedy token ID relative to FP16. Use a new output directory
for each run.

```powershell
$m = 'D:\Apps\AI\llama-swap\exllama.rs'
python tests/bench_kv_cache_quant.py --server .\target\release\exllama-server.exe `
  --models "$m\qwen3.5_9B_4.0bpw" "$m\qwen3.8_27B_3bpw" --output g3a-4096
```

For context probes, set `--context` and `--words` to fill nearly all of the
configured context, and use `--short-warmup --repeats 1 --decode 8` to avoid
running the long prompt twice. `--board-budget-mib` classifies the sampled
peak after startup; it does not reserve or enforce a driver memory budget.
Report only the largest *tested* context under the budget, not the allocator's
maximum, and do not infer usable context from the packed allocation alone.

For broader CUDA FLA validation, run the stdlib-only HTTP test against the
release server. It calibrates exact 31/32/33 and 63/64/65-token prompts, then
covers arithmetic, Rust code, structured output, multilingual requests,
creative writing, and medium/long retrieval prompts. It checks repeatability
and finite selected logprobs in each arm, verifies fallback/activation at
31/32, and reports greedy divergence and logprob drift on the common decode
prefix. Use `--require-greedy-parity` to fail on any cross-arm divergence.

```powershell
python tests/check_fla_server_prompts.py --server .\target\release\exllama-server.exe `
  --model D:\Apps\AI\llama-swap\exllama.rs\qwen3.5_9B_4.0bpw
```

For a kernel-level FLA comparison against upstream, use
[`tests/check_fla_aot_prefill.py`](../tests/check_fla_aot_prefill.py) in the
same isolated Python environment as the upstream projection bench (an
ExLlamaV3 wheel matching the installed PyTorch and CUDA versions, plus
Triton). It runs the upstream prefill with a single AOT solver swap: the
Triton-JIT GDN KKT solve is replaced by the repo's
`third_party/exllamav3/fla/gdn_kkt_sm80.ptx` module (override with `--ptx`),
and it reports the prefill time change, maximum logit delta, and greedy
equality against either the autotuned JIT reference or `--fixed-jit`
(BK=32, 4 warps, 2 stages, PTX 8.8). Use `--check-tiles` to compare solver
output on each real activation instead of timing (mutually exclusive with
`--benchmark-pairs`), `--beta-dtype fp32|bf16` to select the PTX beta ABI,
and `--include-recurrent` (requires `--benchmark-pairs`) for a no-FLA arm.

```powershell
python tests/check_fla_aot_prefill.py D:\Apps\AI\llama-swap\exllama.rs\qwen3.5_9B_4.0bpw --check-tiles
python tests/check_fla_aot_prefill.py D:\Apps\AI\llama-swap\exllama.rs\qwen3.5_9B_4.0bpw --benchmark-pairs 5 --include-recurrent
```

### Eager vs. packed MTP on Windows

Use [`tests/bench_packed_mtp.ps1`](../tests/bench_packed_mtp.ps1) with a
CUDA build and a checkpoint with MTP tensors. Run each mode in a fresh
server process, e.g.:

```powershell
.\tests\bench_packed_mtp.ps1 -Model D:\models\qwen3.5_9B_mtp -Server .\target\release\exllama-server.exe -Mode eager -Prompt story
.\tests\bench_packed_mtp.ps1 -Model D:\models\qwen3.5_9B_mtp -Server .\target\release\exllama-server.exe -Mode packed -Prompt story
```

Repeat with `-Prompt counting` and optionally `-Mode graph`. `-FixedDraft`
disables packed verification's adaptive cooldown for a control. The script
prints response hashes and retains responses, server logs, and 50 ms
board-free VRAM samples.
Check `[mtp-memory]` and target batch counts: a matching result after denied
admission tests fallback, not batched numerical parity. Pass
`-KvCacheQuant '4:6'` in both arms to test MTP with quantized target and
draft caches. For the optional tail graph compare `-Mode packed` with
and without `-LmHeadGraph`; the script checks capture and rejects logged
fallback. `-Mode graph` selects a target-layer graph and requires FP16 KV.
To directly test quantized dispatch with tail capture and replay, run
`cuda_quantized_kv_mtp_draft_snapshot_and_verification_dispatch` with
`EXLLAMA_MTP_VERIFY_GRAPH=1`; the same test without that flag covers opt-out.

### Packed MTP graph memory

On a single-instance CUDA test server, run the same request with
`EXLLAMA_MTP_VERIFY_TARGET_GRAPH=reference` and `=1`. Keep the packed MTP
flags and tile selection the same. Add `EXLLAMA_MTP_GRAPH_MEMORY_PROFILE=1`
to log graph and default-pool used/reserved MiB (`current/high`) and driver
headroom before each eligible block, at capture, and after launch. This
mode synchronizes the stream and resets device/pool-wide high-water marks;
run it on an idle test GPU and turn it off for decode throughput comparisons.
WDDM process budget, CUDA allocator counters, and board-wide free VRAM
measure different things; report them separately.

### Eager decoder baseline

On an exclusive CUDA host, set `EXLLAMA_CUDA_GRAPH=0`,
`EXLLAMA_BASELINE_MODEL` to the checkpoint directory, and
`EXLLAMA_BASELINE_OUTPUT` to an output file. Run:

```sh
cargo test --locked --release --features gpu-cuda cuda_real_eager_decoder_baseline -- --ignored --test-threads=1 --nocapture
```

This opt-in fixture saves full prefill and continuation logit vectors for
fixed token IDs and checks continuation after restoring into a fresh spawned
instance. Compare the saved vectors with the frozen artifact before accepting
a decoder refactor; this test alone does not compare against that artifact.
The baseline settings, checkpoint hashes and host artifact locations are in
[the architecture roadmap](../IMPROVEMENT_PLAN.md#upstream-aligned-architecture-and-import-roadmap).

### YaRN and recurrent-state A/B

For YaRN, run the same long greedy prompt with `--rope-scale 1` and the
factor under test. Keep `--context-size`, prefill chunk size, and recurrent
dtype fixed; verify the reported prompt length and compare token IDs and
retrieval accuracy. A test inside the advertised checkpoint context does not
establish extrapolation quality.

For recurrent state, compare `--recurrent-state-dtype fp32` and `fp16` with
`EXLLAMA_CUDA_GRAPH=0`. Use fresh server processes, the same checkpoint and
settings, and one warm-up per arm. Record decode throughput, sampled peak
VRAM, and persistent state bytes separately. Compare greedy token IDs and
measure chosen-token log-probability drift only while the generated prefixes
match. See the [G6 results](../IMPROVEMENT_PLAN.md#g6--decoder-math-and-state-parity-m).

### Reporting results

- Record the checkpoint, build, backend, weight and activation modes, context,
  prompt token count, and batch/graph flags. Check startup and fallback logs.
- Hold the prompt, token budget, seed, and thinking mode fixed. Discard warmup,
  compare medians from repeated runs, and reverse mode order when practical.
- Use `[done]` decode tok/s for generation, not total HTTP wall time. For
  long-prompt prefill, compare the final `[prompt]` timing at the same prompt
  token count. The final prompt timing waits for queued GPU work; earlier
  progress lines do not. The packed FP16 harness uses a short prompt by design.
- Compare output hashes and completion counts. A `length` finish reason can
  also mean the request hit its time budget; it does not prove that the
  intended number of tokens was generated. With thinking on, hash reasoning
  as well as visible content; matching empty content tells you nothing.
- Distinguish quantized-linear bytes logged at load from peak device memory.
  Record actual peak VRAM separately if memory is an acceptance criterion.
- For loader A/B, measure the process peak working set from launch through
  `/health`; report private bytes and GPU memory separately. State whether
  filesystem cache was controlled before attributing startup-time changes.
  See the [streaming loader results](../IMPROVEMENT_PLAN.md#streaming-gpu-weight-loading).

See the [improvement plan](../IMPROVEMENT_PLAN.md) for prior measurements.
