# Testing and benchmarking

## Rust checks

From the repository root:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
cargo test --locked --features gpu
cargo test --locked --features hf-tokenizer
cargo test --locked --features gpu,hf-tokenizer
cargo test --locked --features hf-chat-template
```

The default suite needs no model download. It covers synthetic EXL3 tiles,
hand-computed decoder results, tokenizer/parser tests, and loopback HTTP/SSE
against a tiny fixture. `--features gpu` adds tests on Candle's CPU device,
including whole-forward parity, packed math, and the FP16 activation path.
These tests do not establish CUDA correctness.

On an NVIDIA host with the CUDA toolkit:

```sh
cargo test --locked --release --features gpu-cuda cuda_ -- --nocapture --test-threads=1
```

Run CUDA tests serially to avoid device and module-cache interference. Check
that CUDA was available rather than skipped. This suite covers fused PTX,
packed GEMV/GEMM/INT8 kernels, half-output variants, graph replay, and
`cuda_ragged_decode_batch_matches_eager` (dense and packed decode). For
changes to PTX, also assemble the affected modules with `ptxas -arch=sm_80`;
see the [kernel guide](../third_party/exllamav3/README.md).

Tests requiring extra files or real checkpoints are ignored by default. Run
only the relevant filter with `-- --ignored --nocapture`. Named fixtures
include `/tmp/qwen35/tokenizer.json`, `/tmp/unstable_tok.json`, and
`/tmp/unstable_prefix.bin` plus `/tmp/unstable_layer0.bin`. API smoke scripts
against a running server are [documented separately](../tests/README.md).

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
batched forward.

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
