# exllama.rs

A minimal Rust inference server for [ExLlamaV3 (EXL3)](https://github.com/turboderp-org/exllamav3) quantized models, focused on the `Qwen3_5ForConditionalGeneration` text decoder (text-only). It serves an OpenAI-compatible HTTP API with streaming SSE support.

The JSON parser, HTTP server, tokenizer, regex engine, PRNG and EXL3 dequantizer are hand-written with the standard library only. Linear algebra uses the pure-Rust `matrixmultiply` crate (optionally `candle` for GPU); there is no CUDA toolchain or Python dependency at runtime.

## Features

- **Hand-written core** — JSON parser/serializer, HTTP server, BPE tokenizer, regex engine, PRNG, and EXL3 dequantizer need no crates. Linear algebra uses `matrixmultiply` (SIMD BLAS kernel) and optionally `candle` for GPU; see [Compute backends](#compute-backends).
- **OpenAI-compatible API** — `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, with streaming SSE (`stream: true`).
- **Qwen3.5 text decoder** — full attention (GQA + partial RoPE) and linear attention (Gated DeltaNet), SwiGLU MLP, zero-centered RMSNorm.
- **Configurable context size** and thread count from the CLI.
- **Thinking mode** — Qwen3.5 `<think>` blocks, configurable via `enable_thinking` in chat requests (default follows model size: off for 0.8B/2B, on for 4B/9B).
- **Tool calling** — OpenAI `tools` / assistant `tool_calls` are rendered into Qwen3.5's XML format; generated tool calls are parsed back into `tool_calls` response fields. Streaming emits indexed `tool_calls` deltas (name + argument fragments) and withholds the XML from `content`. Parameter parsing tolerates a missing `>` in the header (e.g. `<parameter=name\n{...}`), and an unfinished call at the token limit is dropped instead of leaking raw XML into `content`.
- **Cross-platform** — Linux, macOS, and Windows (see [CI](#continuous-integration)).

## Requirements

- Rust 1.88+ (edition 2021; `rust-version` is declared in `Cargo.toml`). No external toolchain or Python runtime needed. Default build uses only pure-Rust crates (no system BLAS/GPU SDK). CI builds and tests on Linux (x86_64 + ARM64), macOS ARM64 and Windows x86_64 on every push/PR.
- An EXL3-quantized Qwen3.5 model directory containing:
  - `config.json`
  - `model.safetensors` or sharded `model-*.safetensors` (+ `model.safetensors.index.json`)
  - `tokenizer.json`

> [!IMPORTANT]
> This server is **focused on Qwen3.5** (`qwen3_5` / `Qwen3_5ForConditionalGeneration` and `Qwen3_5ForCausalLM`). Other architectures are not supported. The vision tower of the multimodal checkpoint is ignored; text-only inference works.

## Build

```bash
cargo build --release
```

The binary is produced at `target/release/exllama-server`.

## Compute backends

Linear algebra (`y = W @ x`) runs through one of three backends, selected at
startup. `--compute auto` (default) picks the best one available:

| Backend | Crate | Build | Notes |
|---------|-------|-------|-------|
| `cpu-blas` | `matrixmultiply` `sgemm` | default | Pure Rust SIMD BLAS kernel, no native libs. |
| `scalar` | (built-in) | default | Hand-written threaded dot products. Often fastest for memory-bound decode (GEMV); the auto probe benchmarks both CPU paths and picks the winner. |
| `gpu` | `candle-core` + `half` | opt-in | CUDA or Metal. Runs a **device-resident forward**: all weights, activations and state stay on device; falls back to CPU if no device is present. |

Build with GPU support (off by default so CI stays portable):
```bash
# macOS / Apple Silicon (Metal)
cargo build --release --features gpu-metal
# NVIDIA Linux/Windows (requires the CUDA toolkit)
cargo build --release --features gpu-cuda
```
Then select at runtime: `--compute auto` (default) or force one with
`--compute blas|scalar|gpu`. The chosen backend is printed at startup:
```
[compute] backend=cpu-blas (matrixmultiply sgemm)  (available: cpu-blas )
```

For this CPU-only decode workload, the auto probe usually chooses `scalar`
because GEMV is memory-bound and the hand-written threaded dot beats sgemm;
prefill batches and GPU-backed runs benefit most from the BLAS/GPU paths.

With `--compute gpu` (or `auto` on a GPU build), `Model::load` uploads every
weight to the device **once** and runs the entire forward there — embeddings,
all linears (including the EXL3 Hadamard/dequant math), KV cache and DeltaNet
state. There is no per-layer host/device traffic: only the input token ids go
to the device, and each decode step returns a token id, its logprob and any
requested top-logprob pairs. Repetition/presence/frequency penalties and
greedy/temperature/top-k/top-p sampling also run on device (one f32 RNG uniform
per step is uploaded); the inverse-CDF draw runs on the host to avoid candle
0.11's vocabulary-sized `cumsum` allocation. `--weight-mode` is ignored in this
mode; use `--gpu-weight-mode` instead:
- `f16` (default) — decode the EXL3 trellis on the host at load, fold both
  Hadamards and the sign vectors, and upload the folded f16 matrix. One GEMV
  per linear, fastest decode, ~2 bytes/weight of VRAM.
- `packed` — upload the trellis **verbatim** and decode it on device with the
  vendored, MIT-licensed ExLlamaV3 kernels in `third_party/exllamav3/`: GEMV for
  2/3/4/8 bpw, regular GEMM for 5/6 and 1.5/2.5/3.5 bpw (with an autotuner),
  and an optional INT8-activation GEMV. No requantization and no full-size
  device intermediates (~1 byte/weight at 8 bpw, ~0.5 at 4 bpw).

| GPU mode / kernel | bitrates / codebooks | decode (RTX 5060 Ti, 3-run median) | quantized-linear VRAM |
|---|---|---|---|
| `f16` folded f16 GEMV | all | 2B 8/4 bpw 59.2 / 60.1 tok/s | 2B 3,586 MiB |
| `packed` vendored GEMV | 2/3/4/8 bpw, all codebooks | 2B 8/4 bpw 35.5 / 38.6 tok/s | 2B 1,679 / 1,025 MiB |
| `packed` vendored GEMM + autotuner (default for 5/6 and half) | 5/6, 1.5/2.5/3.5 bpw, mul1 | 27B 3 bpw **16.33 tok/s** | 27B 12,601 MiB |
| `packed` + `EXLLAMA_PACKED_INT8=1` (opt-in) | mul1, K=1..6 + half | 27B 14.36 tok/s | unchanged |

3-run medians (64-token greedy, RTX 5060 Ti, 2026-11-29). Packed output matches
the f32 reference on both 2B checkpoints; `f16` agrees on 8 bpw but diverges
slightly on 4 bpw. Upstream exllamav3 1.6.7 fp16 measured 19.55 tok/s on the
same 27B checkpoint (external reference).

Environment flags: `EXLLAMA_PACKED_EXACT=1` selects the original hand-written
exact kernel; `EXLLAMA_PACKED_GEMV_CFG=0|1` forces the GEMV launch geometry;
`EXLLAMA_PACKED_INT8_SQ=0` forces the cooperative INT8 kernel instead of the
per-slice-scale `sq` kernel (which also covers the vocab-sized `lm_head`);
`EXLLAMA_PACKED_F16=1` experiments with fp16 GEMM output alone (measured
slightly slower — not recommended).

`EXLLAMA_PACKED_FP16_ACTIVATIONS=1` is a separate experiment for CUDA packed
models. The per-token forward (including packed prefill) keeps embeddings,
residuals, projections and attention activations in FP16. Norm and softmax
reductions, DeltaNet recurrent state, and sampling stay FP32. Weights remain
packed. This mode is off by default and uses eager execution even if CUDA
graphs are enabled. Compare it with the default on the two 2B checkpoints
using [`packed_fp16_ab.ps1`](packed_fp16_ab.ps1). To benchmark only the
27B checkpoint, pass `-Models qwen3.8_27B_3bpw`; add `-Fp16First` to reverse
run order.

**v0.10.0 packed decode A/B (RTX 5060 Ti):** median decode tok/s across six
64-token runs per mode, with both run orders:

| Checkpoint | FP32 activations | FP16 activations | Gain |
|---|---:|---:|---:|
| 2B 8 bpw | 36.29 | 38.11 | +5.0% |
| 2B 4 bpw | 39.65 | 42.47 | +7.1% |
| 27B mixed 3 bpw | 17.51 | 18.20 | +3.9% |

All timed 27B greedy outputs matched. The 2B FP32 baselines varied across
runs; see [the A/B notes](IMPROVEMENT_PLAN.md#packed-fp16-activations--experimental)
for output checks and benchmark settings.

Outputs can differ slightly from the CPU path because the device GEMMs use fp16
activations; synthetic parity tests compare both forwards on identical tiny
weights.

### CUDA-graph decode

With `EXLLAMA_CUDA_GRAPH=1` (default off), each single-token decode step is
captured once as a CUDA graph and replayed per token — the same idea as
upstream ExLlamaV3's `EXL3_GRAPHS`, adapted to candle 0.11. Every intermediate is
kept alive in a persistent `GraphCtx`, the default stream pool's
`RELEASE_THRESHOLD` is raised to `u64::MAX` so blocks are not freed between
replays, and the token/position are patched into persistent tensors before each
launch. Packed graph replay is experimental: it retains the normal packed
kernel dispatch and uses CUDA's `AUTO_FREE_ON_LAUNCH` flag. In the 27B packed
A/B, replay succeeded but slowed from 15.78 to 0.10 tok/s and hit the
300-second request deadline after 23 of 64 tokens. Packed output parity and
peak VRAM were not established. Leave graphs disabled for packed serving.
Non-CUDA builds use eager decode. Dense greedy outputs matched the ungraphed path
(verified on both 2B checkpoints); measured on the RTX 5060 Ti: 57.6 vs 57.3
tok/s (8 bpw) and 58.7 vs 57.25 tok/s (4 bpw), +0.5%–2.5%.

## Usage

```bash
./target/release/exllama-server \
    --model /path/to/model-dir \
    --tokenizer /path/to/model-dir/tokenizer.json \
    --context-size 4096 \
    --port 8080
```

By default, `--tokenizer` is looked up next to the model file. Run `--help` for all options:

```
-m, --model <PATH>        Path to the model directory (required)
-c, --context-size <N>    Maximum context size in tokens (default 4096)
-p, --port <PORT>         Listen port (default 8080)
    --host <HOST>         Bind address (default 0.0.0.0)
    --tokenizer <PATH>    Path to tokenizer.json
    --max-tokens <N>      Default max generation tokens (default 512)
    --threads <N>         Worker threads for matmul (default: all CPUs)
    --name <NAME>         Model name exposed by the API
    --weight-mode <MODE>  f32 (fast, default) | f16 | packed (lowest RAM, slow; CPU only)
    --gpu-weight-mode <M> f16 (default, fastest) | packed (on-disk trellis, GPU GEMV)
    --compute <BACKEND>   auto (best, default) | blas | gpu | scalar
    --instances <N>       Concurrent decoding instances sharing weights (default 1)
-h, --help                Show help
```

> [!NOTE]
> **`--weight-mode`** (CPU backend) trades memory for speed:
> - `f32` (default) — decode quantized linears into f32 at load. Fast inference (~0.02 s per large layer matmul), but ~4× on-disk RAM. All EXL3 math is still applied correctly.
> - `f16` — decode into fp16 (codebook outputs are natively fp16, so lossless). ~2× on-disk. On a 12th-gen x86 host (10 threads, 4 bpw 0.8B) it decoded at ~8.6 tok/s vs f32's ~11.9 tok/s — use it when RAM, not latency, is the constraint.
> - `packed` — keep weights in their on-disk form and decode tiles on every matmul. ~1× on-disk RAM and ~0.5 s load, but ~1.6 tok/s on that same host — use only when memory is the hard constraint.
>
> **On the GPU backend `--weight-mode` is ignored; use `--gpu-weight-mode`
> instead.** Packed weights are fully usable there and much faster than on CPU:
> 35.5–38.6 tok/s on 2B and ~16 tok/s on 27B, with packed output matching the
> f32 reference (`f16` diverges slightly on 4 bpw), and about a third of the
> `f16` quantized-linear VRAM. See the table above for kernels,
> bitrates and flags; `f16` remains the speed choice.
>
> These figures are from one host; f32 is the fastest CPU mode there because
> modern x86 has enough bandwidth for the larger cache, while f16 pays a
> per-weight conversion cost. Re-measure with `EXLLAMA_BENCH_WEIGHT_MODE` (CPU)
> or `ab.ps1`-style runs (GPU) before choosing.
>
> All plain embeddings are stored as fp16 code bits (2 bytes/weight) and decoded per row. For tied models (`tie_word_embeddings=true`, e.g. Qwen3.5-0.8B) `lm_head` uses that same fp16 table through a threaded matmul, so no f32 vocab×hidden matrix is kept. Peak RAM during load includes raw shard bytes plus decoded caches (in `f32` mode, several times on-disk); trellis bytes are compacted away before plain tensors are decoded. The full-attention KV cache is also fp16, halving context RAM.

## API

### Chat completions

```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "my-model",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Hello!"}
    ],
    "temperature": 0.7,
    "max_tokens": 256,
    "enable_thinking": true
  }'
```

`enable_thinking` defaults to `true` (matching Qwen3.5-9B/4B). Set it to `false` to emit an empty `<think></think>` block (matching 0.8B/2B behavior).

When thinking is enabled, the reasoning trace is **not** mixed into `content`. It is returned in a separate `reasoning_content` field on the message (and as a `reasoning_content` delta when streaming), matching vLLM/SGLang behavior:

```json
"message": {
  "role": "assistant",
  "reasoning_content": "Okay, the user said hello... I should respond warmly.",
  "content": "Hello! How can I help you today?"
}
```

The `reasoning_content` field is omitted when there is no thinking trace.

> [!TIP]
> Small models (e.g. 0.8B) can loop inside `<think>` under greedy decoding
> (`temperature: 0`) — repeating the same paragraph until `max_tokens` is hit,
> leaving `content` empty. This is model behavior, not a server bug. Use
> sampling (`temperature: 0.8`), a larger token budget, and/or
> `repetition_penalty: 1.1` to break the loop. The `tests/test_api.sh` thinking
> test does exactly this.

`repetition_penalty` must be a finite number `> 0` (values `> 1` divide the
logit of already-generated tokens, discouraging repetition in both greedy and
sampled decoding).

Streaming: add `"stream": true` to receive SSE chunks terminated by `data: [DONE]`.
Each token's `logprobs` delta follows its content delta; with
`stream_options.include_usage`, both endpoints finish with a final chunk whose
`choices` array is empty and which carries aggregate `usage`. Tool calls are
streamed as indexed `tool_calls` deltas. A single generation is capped at 300 s
of wall-clock time so a stalled request cannot block other clients.

#### Logprobs, multiple choices, and response format

```json
{
  "messages": [{"role": "user", "content": "Hello!"}],
  "logprobs": true,
  "top_logprobs": 2,
  "n": 2,
  "seed": 42,
  "response_format": {"type": "json_object"}
}
```

- `logprobs: true` plus `top_logprobs` (0–20) adds `choices[].logprobs.content[]`
  with one entry per generated token (`token`, `token_id`, `logprob`, and the top
  alternatives). In streaming mode each token is emitted as a separate
  `logprobs` delta. For `/v1/completions` the parameter is an integer
  (`"logprobs": 2`) and the response uses the parallel-array shape
  (`tokens`, `token_logprobs`, `top_logprobs`, `text_offset`).
  Probabilities come from the logits after repetition/presence/frequency/bias
  penalties but before temperature/top-k/top-p sampling transforms. Reasoning
  delimiters (`<think>` / `</think>`) and stop tokens are excluded, matching
  `completion_tokens`; delimiters still consume a forward step so the model
  state stays aligned.
- `n` (1–128) returns that many choices. All choices **share one prefill**: the
  post-prompt state is snapshotted and restored for each choice, so only decoding
  is repeated (generation is still sequential under the model mutex). Each choice
  gets its own RNG stream derived from `seed`. With greedy decoding
  (`temperature: 0`) all choices are identical, as with OpenAI. SSE chunks carry
  the choice `index`, and usage is the sum across choices. At most 16 requests may
  queue at once; further callers receive HTTP 429.
- `user` is accepted and validated but otherwise ignored (OpenAI uses it for
  abuse monitoring).
- `response_format` accepts `{"type": "text"}` (default) and
  `{"type": "json_object"}`. JSON mode adds a "respond with a single JSON object"
  hint to the prompt; it is **best-effort** — there is no constrained decoding or
  output validation, and `json_schema` is rejected with a 400.

### Completions

```bash
curl http://localhost:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Once upon a time", "max_tokens": 64, "stream": false}'
```

### Models / health

```
GET /v1/models
GET /health   (or /)
```

Supported request parameters: `temperature`, `top_p`, `top_k`, `max_tokens` / `max_completion_tokens`, `seed`, `stop`, `stop_token_ids`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `stream`, `stream_options.include_usage`, `enable_thinking`, `tools`, `logprobs`, `top_logprobs` (chat only), `n`, `user`, `response_format`. Assistant messages may carry `reasoning_content` and `tool_calls`; `content` may be a string or an array of text parts. The `model` field is validated against the server's `--name`. Unknown fields are ignored.

## How it works

1. **Model loading** — EXL3 files are standard safetensors. Each quantized linear stores a packed tail-biting trellis plus input/output sign vectors (`suh`/`svh`). On CPU, `--weight-mode` decodes W_hat once at load into an f32/f16 cache (default f32) or keeps it packed. On GPU, `--gpu-weight-mode f16` folds the W_hat on the host and uploads a single f16 matrix; `packed` uploads the trellis verbatim.
2. **Quantized matmul** — the normalized Sylvester-Hadamard transforms are applied to the *input* and *output* vectors (not the weight matrix), so a linear needs only its W_hat in the rotated basis. CPU `--weight-mode` decides how W_hat is stored: decoded at load (fast) or decoded per matmul (slow, minimum RAM); all three paths are verified equivalent to full reconstruction by the committed in-memory fixtures in `exl3::synthetic_tests`. On GPU, `packed` runs the vendored ExLlamaV3 GEMV kernel (`third_party/exllamav3/`, MIT), which decodes trellis windows in registers with warp shuffles and accumulates with tensor cores; real-GPU tests compare both 4 bpw and 8 bpw paths against the exact f32 host oracle. For `mul1` checkpoints, `EXLLAMA_PACKED_INT8=1` switches to upstream's fused INT8-activation GEMV; its per-slice-scale ("sq") variant is a regular launch and therefore also handles the vocab-sized `lm_head`, where the cooperative kernel cannot be resident.
3. **Tokenizer** — byte-level BPE with the Qwen3.5 pre-tokenizer regex, added-token protection (so `<|im_start|>` and `<think>` remain single tokens), and byte fallback.
4. **Inference** — one OS thread per HTTP connection; bounded admission returns 429 past 16 queued requests. `--instances N` runs N decoding instances that share the loaded weights (an Arc core) but keep independent KV/recurrent state, so concurrent requests need not serialize. Prefill runs once per request and its state is reused across `n` choices. Prefill processes the prompt one token at a time (logged in 32-token groups); decoding emits one token at a time with an fp16 KV cache (full attention, halved context RAM) and recurrent state (linear attention). Matmul work is split across a persistent pool of worker threads (sized by `--threads`) instead of spawning threads per call. The server prints progress to stderr: `[load]` during model load, `[prompt] X/N tokens (tok/s)` per prefill batch, and `[decode] N tokens generated (tok/s)` every 16 tokens, with a final `[done]` summary.

## Testing

```bash
cargo test
```

Tests cover JSON parsing, regex/pre-tokenizer behavior, chat-template rendering (including committed golden prompts in `tests/golden/`), tool-call parsing, EXL3 codebook/tile-layout correctness against the reference implementation, sampling, logprobs, `n`-choice handling, parameter validation, end-to-end HTTP/SSE behavior against a tiny synthetic model, and deterministic dependency-free fuzz smoke tests for the JSON/HTTP/regex/tokenizer/API parsers (`src/fuzz.rs`). Two suites need no model download and always run: `exl3::synthetic_tests` verifies all three `--weight-mode` paths against full dequantization for every EXL3 codebook using an in-memory fixture, and `model::tests` holds hand-computed golden tests for the decoder math (RMSNorm, RoPE, q_proj interleaving, GQA, DeltaNet). Tests that need `/tmp` reference files (real tokenizer / real EXL3 layer) are explicitly `#[ignore]`d with reasons — run them with `cargo test -- --ignored` when those files exist. Current totals: 132 passed, 11 ignored (163 with `--features gpu`, which adds device-op tests, packed-trellis math tests and full end-to-end and CPU↔GPU parity forwards on candle's CPU device; 185 with `--features gpu-cuda` on a CUDA host, including 11 real-GPU `cuda_*` tests — among them `cuda_exllamav3_gemm_matches_host_reference` and `cuda_exllamav3_int8_sq_gemv_matches_upstream_and_covers_lm_head` — that must be run serially with `-- --test-threads=1`). Half-integer bitrates (2.5/3.5 bpw, MUL1) are checked against upstream ExLlamaV3's `unpack_trellis_frac` on a real tile. For throughput benchmarking with a real model, see `bench_generation_throughput` and `bench_n_choices_prefill_reuse` in `src/engine.rs`; both initialize the threadpool and compute backend exactly like the server and honor `EXLLAMA_BENCH_MODEL`, `EXLLAMA_BENCH_THREADS` (default: all CPUs), `EXLLAMA_BENCH_WEIGHT_MODE` (`f32`/`f16`/`packed`; ignored on GPU) and `EXLLAMA_BENCH_COMPUTE` (`auto`/`scalar`/`blas`/`gpu`, for A/B comparisons). The throughput report splits prefill and decode time, so `decode tok/s` is not diluted by the prompt pass.

For manual end-to-end checks against a **running server**, see [`tests/README.md`](tests/README.md). It contains smoke-test and diagnostic shell scripts (`test_api.sh`, `test_diag.sh`, `test_sample.sh`, `test_prompts.sh`) that exercise the OpenAI-compatible endpoints with curl.

## Continuous integration

GitHub Actions builds and tests on every push and pull request for:

| OS / Arch | Runner | Target | Features |
|-----------|--------|--------|----------|
| Linux x86_64 | `ubuntu-latest` | `x86_64-unknown-linux-gnu` | — |
| Linux ARM64 | `ubuntu-24.04-arm` | `aarch64-unknown-linux-gnu` | — |
| macOS ARM64 | `macos-latest` | `aarch64-apple-darwin` | `gpu-metal` |
| Windows x86_64 | `windows-latest` | `x86_64-pc-windows-msvc` | — |

The macOS build enables `gpu-metal` (Metal ships with macOS, so no extra setup).

On tagged releases (`v*`), the **Release** workflow (`.github/workflows/release.yml`) builds and attaches **all six** binaries to the GitHub Release:

| Archive | Runner | Features |
|---------|--------|----------|
| `exllama-server-linux-x86_64.tar.gz` | `ubuntu-latest` | — |
| `exllama-server-linux-arm64.tar.gz` | `ubuntu-24.04-arm` | — |
| `exllama-server-macos-arm64.tar.gz` | `macos-latest` | `gpu-metal` |
| `exllama-server-windows-x86_64.zip` | `windows-latest` | — |
| `exllama-server-linux-x86_64-gpu-cuda.tar.gz` | `ubuntu-24.04` | `gpu-cuda` |
| `exllama-server-windows-x86_64-gpu-cuda.zip` | `windows-2022` | `gpu-cuda` |

The CUDA legs install the toolkit (nvcc, CUDA 12.6) on pinned runners — `ubuntu-latest` (26.04) has no CUDA 12.6 packages, and `windows-latest` ships an MSVC version CUDA 12.6 rejects. A CUDA build failure blocks the release, so a published tag always includes the GPU binaries. The old manually triggered `release-gpu.yml` workflow was removed; its binaries are now built automatically on every tag.

## License

MIT — see [LICENSE](LICENSE).
