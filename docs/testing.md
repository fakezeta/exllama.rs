# Testing and benchmarking

## Rust checks

From the repository root:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
cargo test --locked --features gpu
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
packed GEMV/GEMM/INT8 kernels, half-output variants, and graph replay. For
changes to PTX, also assemble the affected modules with `ptxas -arch=sm_80`;
see the [kernel guide](../third_party/exllamav3/README.md).

Tests requiring extra files or real checkpoints are ignored by default. Run
only the relevant filter with `-- --ignored --nocapture`. Named fixtures
include `/tmp/qwen35/tokenizer.json`, `/tmp/unstable_tok.json`, and
`/tmp/unstable_prefix.bin` plus `/tmp/unstable_layer0.bin`. API smoke scripts
against a running server are [documented separately](../tests/README.md).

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
benchmarks initialize compute and the worker pool like the server does. Use
the server harness for packed CUDA; the Rust generation benchmark chooses
folded FP16 GPU weights if a GPU backend is selected.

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
