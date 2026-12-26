# exllama.rs

exllama.rs is a native Rust implementation of [ExLlamaV3 inference](https://github.com/turboderp-org/exllamav3), developed toward upstream compatibility without Python, PyTorch, or Triton dependencies. The current release supports dense Qwen3.5 EXL3 checkpoints with optional still-image input and serves an OpenAI-compatible HTTP API with streaming SSE. See the [roadmap](IMPROVEMENT_PLAN.md#project-scope) for what is planned rather than shipped.

The server uses `serde_json` for JSON and `matrixmultiply` for linear algebra (optionally `candle` for GPU). The HTTP server, default tokenizer, regex engine, PRNG, and EXL3 dequantizer remain handwritten. A [Hugging Face tokenizer backend](#tokenizer-backends) is opt-in and needs no Python runtime.

## Features

- **Small default build** — `serde_json` handles API and checkpoint JSON; `matrixmultiply` provides SIMD matrix multiplication. See [Compute backends](#compute-backends) for optional GPU features.
- **OpenAI-compatible API** — `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, with streaming SSE (`stream: true`).
- **Qwen3.5 text decoder** — full attention (GQA + partial RoPE) and linear attention (Gated DeltaNet), SwiGLU MLP, zero-centered RMSNorm.
- **Configurable context size** and thread count from the CLI.
- **Thinking mode** — Qwen3.5 `<think>` blocks, configurable via `enable_thinking` in chat requests (default follows model size: off for 0.8B/2B, on for 4B/9B).
- **Tool calling** — OpenAI `tools` / assistant `tool_calls` are rendered into Qwen3.5's XML format; generated tool calls are parsed back into `tool_calls` response fields. Streaming emits indexed `tool_calls` deltas (name + argument fragments) and withholds the XML from `content`. Parameter parsing tolerates a missing `>` in the header (e.g. `<parameter=name\n{...}`), and an unfinished call at the token limit is dropped instead of leaking raw XML into `content`.
- **Cross-platform** — Linux, macOS, and Windows (see [CI](#continuous-integration)).

## Requirements

- Rust 1.88+ (edition 2021; `rust-version` is declared in `Cargo.toml`). Python, PyTorch, and Triton are not needed to build or run the server. The default CPU build needs no system BLAS or GPU SDK; optional GPU builds have [backend-specific requirements](#compute-backends). CI builds and tests on Linux (x86_64 + ARM64), macOS ARM64 and Windows x86_64 on every push/PR.
- An EXL3-quantized Qwen3.5 model directory containing:
  - `config.json`
  - `model.safetensors` or sharded `model-*.safetensors` (+ `model.safetensors.index.json`)
  - `tokenizer.json`
  - `chat_template.jinja` (required only to use a standalone checkpoint template).
    It must be in the same directory as the model weights, `tokenizer.json`,
    and `config.json`. Release archives do not include this file.

> [!IMPORTANT]
> The shipped decoder supports **dense Qwen3.5** (`Qwen3_5ForConditionalGeneration` and `Qwen3_5ForCausalLM`). Still images can be enabled with `--vision cpu` or `--vision gpu` (chat `image_url` parts); the config-driven vision tower covers the Qwen vision family (Qwen3-VL / Qwen3.5 / Qwen4 towers) including deepstack checkpoints. The MTP draft head uses `--mtp` (GPU preferred, CPU fallback). The loader rejects other text architectures; see [porting an upstream text architecture](docs/architecture.md#porting-an-upstream-text-architecture) for how to add one.

## Quick start

Build the CPU binary or download a matching archive from [GitHub Releases](https://github.com/fakezeta/exllama.rs/releases).

```sh
cargo build --release
./target/release/exllama-server \
  --model /path/to/model-dir \
  --tokenizer /path/to/model-dir/tokenizer.json \
  --host 127.0.0.1 --port 8080
```

On Windows, use `target\release\exllama-server.exe`. Check that the server
loaded, then send a chat request:

```sh
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in one sentence."}],"enable_thinking":false,"max_tokens":32}'
```

The server does not provide API authentication or TLS. It binds to `0.0.0.0`
by default; use `--host 127.0.0.1` for local use, and put an authenticated
reverse proxy in front if you expose it to other users.

## Tokenizer backends

The default build uses the handwritten Qwen-style byte-level BPE tokenizer.
Build with `cargo build --locked --release --features hf-tokenizer` to use
Hugging Face's Rust `tokenizers` crate instead (pinned to 0.23.2; the 1.0.0
major rewrite uses a slim reader that requires a top-level `version` field and
restructures the encode/decode/stream API, so legacy checkpoints would need
conversion or an on-the-fly version injection). This feature can be combined
with a GPU feature and reads local tokenizer files; it does not fetch models.

The HF backend runs the configured normalization, pre-tokenization, model,
and decoding stages. The server still owns prompt formatting and context
limits: tokenizer-file post-processing, padding, and truncation are disabled.
The tokenizer feature does not enable new model decoders or change prompt formatting.

## Checkpoint chat templates

Build with `cargo build --locked --release --features hf-chat-template` to use
local checkpoint templates. The server checks the model directory for
`chat_template.jinja` first, then `chat_template` in `tokenizer_config.json`.
Without either, Qwen3.5 still uses its built-in template. A present but invalid
or unsupported template reports an error instead of silently changing the prompt.

Rendering is provided by [`hf-chat-template`](https://github.com/GregoryBolshakov/hf-chat-template),
created by **Gregory Bolshakov**. It runs in Rust without Python or Hub access
and can be combined with `hf-tokenizer`. Only load templates from checkpoints
you trust. Templates format the model input; generated tool-call parsing is
still Qwen-specific, and template support alone does not add model architectures.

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
# NVIDIA Linux/Windows (requires the CUDA toolkit and Git for the CUTLASS build dependency)
cargo build --release --features gpu-cuda
```
For a headless, portable CUDA build, use the release workflow's
`CUDA_COMPUTE_CAP=80` and `NVCC_APPEND_FLAGS=-gencode=arch=compute_80,code=compute_80`
settings. This includes generic PTX as well as native code for FlashAttention;
a native-only CUDA build is not portable across GPU generations.
Then select at runtime: `--compute auto` (default) or force one with
`--compute blas|scalar|gpu`. The chosen backend is printed at startup:
```
[compute] backend=cpu-blas (matrixmultiply sgemm)  (available: cpu-blas )
```

On CPU, `auto` probes single-row and multi-row projections separately.
The threaded `scalar` path can win for single-token decode, while `blas`
(`sgemm`) can win for prompt batches. CPU prefill batches F32 projections
up to 32 tokens at a time; packed and FP16 quantized caches stay per-token.

With `--compute gpu` (or `auto` when it selects a GPU), the loader uploads
weights one at a time and releases each host staging buffer before reading
the next. No full model is kept in host RAM. The entire forward runs on the
GPU: embeddings, EXL3 linears, KV cache, and DeltaNet state. There is no per-layer host/device traffic: only the input token ids go
to the device, and each decode step returns a token id, its logprob and any
requested top-logprob pairs. Repetition/presence/frequency penalties and
greedy/temperature/top-k/top-p sampling run on device (one f32 RNG uniform
per step is uploaded). CUDA CDF sampling normally returns just the token ID;
other backends use the host inverse-CDF walk to avoid candle 0.11's
vocabulary-sized `cumsum` allocation. `--weight-mode` is ignored in this
mode; use `--gpu-weight-mode` instead:
- `f16` (default on non-CUDA GPUs) — decode the EXL3 trellis on the host at
  load, fold both Hadamards and the sign vectors, and upload the folded f16
  matrix. One GEMV per linear, usually faster decode, ~2 bytes/weight of VRAM.
- `packed` (CUDA default) — upload the trellis **verbatim** and decode it on device with the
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

Historical measurements (64-token greedy, RTX 5060 Ti, 2026-11-29). These
VRAM figures count quantized linears only, not embeddings, runtime state, or
peak memory. See the [improvement plan](IMPROVEMENT_PLAN.md) for run settings
and newer A/B results.

Eligible CUDA packed models batch prompt prefill by default without expanding
weights. See [prefill dispatch](docs/architecture.md#device-resident-forward),
the [A/B harness](docs/testing.md#windows-cuda-harnesses), and the
[opt-in flags and overrides](#opt-in-flags-and-overrides).

CUDA packed models default to eager FP16 activations for single-token
forwards with the standard packed kernels. Multi-token batched prefill still
uses the FP32 forward. Norm and softmax reductions, DeltaNet state and sampling
stay FP32, and weights stay packed. Set `EXLLAMA_PACKED_FP16_ACTIVATIONS=0` to
use FP32 for eager forwards. Compare the precision lanes using
[`packed_fp16_ab.ps1`](packed_fp16_ab.ps1); pass `-Models qwen3.8_27B_3bpw` for
just the 27B or `-Fp16First` to reverse the run order.

**v0.10.0 packed decode A/B (RTX 5060 Ti):** median decode tok/s across six
64-token runs per mode, with both run orders:

| Checkpoint | FP32 activations | FP16 activations | Gain |
|---|---:|---:|---:|
| 2B 8 bpw | 36.29 | 38.11 | +5.0% |
| 2B 4 bpw | 39.65 | 42.47 | +7.1% |
| 27B mixed 3 bpw | 17.51 | 18.20 | +3.9% |

All timed 27B greedy outputs matched. The 2B FP32 baselines varied across
runs, so changing precision can change greedy output. See
[the A/B notes](IMPROVEMENT_PLAN.md#packed-fp16-activations) for benchmark settings.

Outputs can differ slightly from the CPU path because the device GEMMs use fp16
activations; synthetic parity tests compare both forwards on identical tiny
weights.

### CUDA-graph decode

CUDA graph decode remains experimental and off by default. With
`EXLLAMA_CUDA_GRAPH=1`, the single-token step is captured once per sequence
and replayed per token — the same idea as
upstream ExLlamaV3's `EXL3_GRAPHS`, adapted to candle 0.11. Every intermediate is
kept alive in a persistent `GraphCtx`, the default stream pool's
`RELEASE_THRESHOLD` is raised to `u64::MAX` so blocks are not freed between
replays, and the token/position are patched into persistent tensors before each
launch. Packed graph replay is off by default: `EXLLAMA_CUDA_GRAPH=1`
explicitly requests experimental packed FP32 graph replay (unless packed FP16
activations are also explicitly enabled). It retains normal packed kernel
dispatch and uses CUDA's `AUTO_FREE_ON_LAUNCH` flag. In the 27B packed
A/B, replay succeeded but slowed from 15.78 to 0.10 tok/s and hit the
300-second request deadline after 23 of 64 tokens. Packed output parity and
peak VRAM were not established. Leave graphs disabled for packed serving.
Non-CUDA builds use eager decode. Earlier folded-FP16 2B runs measured
+0.5%–2.5% with matching greedy output, but a follow-up 1,401-token Qwen3.8 2B
request failed during replay (`CUDA_ERROR_INVALID_VALUE`). Eager decode
remains the default for folded-FP16 models too.

The same opt-in works with `--recurrent-state-dtype fp16` on supported
128×128 Gated DeltaNet layouts using contiguous FP16 KV. The graph updates
BF16 convolution history and FP16 recurrent state in place. This enables
single-token decode replay, not speculative target-layer replay in this mode.

## CLI options and memory

Run `--help` for the binary's option list. `--tokenizer` defaults to
`tokenizer.json` inside the model directory (or beside the model shard).

```
-m, --model <PATH>        Path to the model directory (required)
-c, --context-size <N>    Maximum context size in tokens (default 4096)
    --prefill-batch-size <N>  Prompt tokens per chunk (1..=2048, default 32)
-p, --port <PORT>         Listen port (default 8080)
    --host <HOST>         Bind address (default 0.0.0.0)
    --tokenizer <PATH>    Path to tokenizer.json
    --max-tokens <N>      Default max generation tokens (default 512)
    --threads <N>         Worker threads for matmul (default: all CPUs)
    --name <NAME>         Model name exposed by the API
    --weight-mode <MODE>  f32 (fast, default) | f16 | packed (lowest RAM, slow; CPU only)
    --gpu-weight-mode <M> packed (CUDA default) | f16 (other GPU default)
    --kv-cache-quant <M>  fp16 (default) | K[:V] (2..=8, CUDA only)
    --kv-cache-pages <N>  Shared CUDA KV pool of N 256-token pages (opt-in)
    --kv-evict-quantum <N>  Decode tokens per turn under contention (requires paging)
    --kv-offload-ram <MiB>  Pinned host RAM cap for paused requests (requires eviction)
    --kv-offload-disk <dir>:<GiB>  Persistent text KV storage (requires eviction)
    --compute <BACKEND>   auto (best, default) | blas | gpu | scalar
    --instances <N>       Concurrent decoding instances sharing weights (default 1)
    --vision <cpu|gpu>    Enable the vision tower (off by default)
    --rope-scale <F>      YaRN extension factor (default: checkpoint rope_scaling)
    --recurrent-state-dtype <M>  fp32 | fp16 conv/GDN recurrent state (fp16 default on GPU)
    -mtp, --mtp           Enable MTP on the selected decoder backend
    --draft-model <PATH>  Use an external Qwen3.5 text drafter (opt-in)
    --draft-tokens <N>   Maximum draft proposals per round (default 3; positive)
    --prompt-lookup <N>  Maximum prompt-lookup proposals per round (default 0; requires --mtp)
    --decode-batch-size <N>  Maximum requests per decode batch (1..=64; default 8)
    --independent-concurrency  Run instances independently without shared decode batches
-h, --help                Show help
```

Use `--weight-mode` on CPU and `--gpu-weight-mode` on GPU. On CPU, `f32`
uses the most host RAM and was fastest on the reference x86 host; `f16` caches
the same codebook values in half precision; `packed` saves RAM but decodes
weights on every matmul. CUDA defaults to `packed` with batched prefill and
FP16 eager activations for standard kernels. Use `--gpu-weight-mode f16`
if the folded weights fit and you prefer their typically faster decode. The
v0.10.1 streaming loader reduced peak host working set from 30.26 to 2.67 GiB on a packed 27B
checkpoint, with identical greedy output. See the
[loading benchmarks](IMPROVEMENT_PLAN.md#streaming-gpu-weight-loading).
Weights, embeddings, KV cache, and per-instance recurrent state all contribute
to memory use. Raising context size or `--instances` increases state memory
even when instances share weights. With two or more instances, supported
backends [batch ready decode tokens](docs/decode-batching.md) by default;
on native-CPU backends batching is opt-in with `--decode-batch-size`
(measured slower than independent concurrency on the reference CPU profile).
`--decode-batch-size` caps the number of requests grouped in one forward,
not the tokens generated by one request. Use `--decode-batch-size 1` or
`--independent-concurrency` to disable batching without reducing the instance
count. See the [CPU and CUDA measurements](IMPROVEMENT_PLAN.md#priority-1--batched--continuous-inference-across-requests-complete-cuda-acceptance-validated-2026-12-11).

**Experimental CUDA KV quantization:** `--kv-cache-quant 4:6` stores
keys at 4 bits and values at 6 bits; `--kv-cache-quant 4` uses 4 bits for
both. This changes full-attention cache storage, not weights or recurrent
state. It requires the `gpu-cuda` build on SM 8.0 or newer. With `--mtp`,
the target and draft caches both use the selected widths. Quantized mode
supports eager and eligible batched MTP verification. Indexed KV writes,
decode graphs and target-layer verification graphs stay off. The opt-in
LM-head graph (`EXLLAMA_MTP_VERIFY_GRAPH=1`) works with eligible packed
heads and four-row target batches, independently of KV format.
Expect possible output drift from FP16. Each instance stages the used KV
prefix into one reusable FP16 pair for the current layer, so the packed
allocation savings are not the same as peak VRAM savings. See the
[G3a VRAM, context, and output-drift measurements](IMPROVEMENT_PLAN.md#g3--kv-cache-economics-l).

**Experimental CUDA KV paging:** Set `--kv-cache-pages <N>` to allocate
256-token pages shared by all instances of the loaded decoder.
The pool must cover at least one full configured context. FP16 and
quantized KV both work with paging; the existing attention kernels still
use a staged FP16 prefix. Decode and MTP target-layer graphs and indexed
verification writes stay off with paging. Also set
`--kv-evict-quantum <tokens>` to opt into between-token eviction:
when another request is waiting, the resident request yields after that
many decode steps. The server frees its pages and rebuilds its state on
resume, without resampling or resending tokens. This uses one resident
request at a time (up to 32 admitted), disables cross-request decode
batching and keeps MTP on eager verification. See
[replay eviction](docs/decode-batching.md#replay-eviction-for-cuda-paged-kv)
for the tradeoffs. Without the eviction flag, paging can return an
exhaustion error. Without `--kv-cache-pages`, the per-instance cache is
unchanged.

Add `--kv-offload-ram <MiB>` to keep paused requests in pinned RAM rather
than replaying their tokens on resume. It requires both paging and replay
eviction flags. The cap applies to pinned images of KV, recurrent state,
and logits, not total process RAM. If an image cannot fit, that request
uses SSD if configured, otherwise it replays as before.

Use `--kv-offload-disk /private/cache:8` (Windows: `D:\cache:8`) to cap
persistent text KV at 8 GiB. It requires paging and eviction but not a RAM
budget. The server stores exact text-prefill prefixes and can restore them
for a matching new request after restart. Paused inline text requests can
also spill to SSD when RAM is unavailable. An SSD miss falls back to
prefill or replay; an interrupted HTTP stream is not resumed. The directory
must be private: saved state contains token IDs and is not encrypted. Only
one server can own the directory at a time. SSD startup reads the full model
shards to fingerprint them; keep the checkpoint immutable while serving.

## Opt-in flags and overrides

**External drafting:** Pass `--draft-model /path/to/smaller-checkpoint`
with the usual `--model` target. Both must be supported dense Qwen3.5
checkpoints with the same vocabulary size and byte-identical tokenizer files.
The drafter uses the selected compute backend and does not load an MTP head.
The target still samples every output token; eligible packed CUDA targets
can verify multiple proposals at once, with eager fallback. This initial
path supports one text-only instance and one to three proposals per round.
It cannot be combined with MTP, prompt lookup, vision, paged KV, or
cross-request decode batching. It is bypassed for grammar-constrained
requests. Rejection can require replaying the committed prefix on the
external drafter, so this is not a guaranteed speedup.

**MTP drafting:** Pass `--mtp` to enable it. With the default `--compute auto`,
the target and draft head both run on CUDA or Metal when available, otherwise
both run on CPU. Use `--compute scalar` or `--compute blas` to force CPU.
Fallback is selected at startup; device errors do not migrate an in-flight
request to CPU. The checkpoint must contain an MTP head with shared embeddings; see
[checkpoint requirements](docs/model-format.md#multi-token-prediction-mtp).
`--draft-tokens` limits proposals, not output length. The target still samples
and verifies every token. On eligible **CUDA packed** text models, batched
verification and target graphs are on by default; batches require
`--instances 1`, standard packed kernels and sufficient VRAM. Set
`EXLLAMA_MTP_PACKED_VERIFY=0` to opt out, or
`EXLLAMA_MTP_BATCHED_VERIFY=1` to select dense-F16 batching with up to
seven proposals (packed verification is not selected).

**Prompt-lookup speculation (G4a):** `--prompt-lookup <N>` (requires
`--mtp`, accepts `0..=3`, and does not support paged KV) replaces MTP-head drafting with n-gram prompt lookup: the recent
generated tail is matched against earlier prompt/history tokens and the
tokens that followed the earliest earlier occurrence are proposed, up to
`N` per round. Proposals still go through the same target verification,
rollback and adaptive policy, and the target samples every emitted token,
but batched and eager target logits can differ near ties. Default 0 leaves
MTP-head drafting in charge.

Packed batches are limited to three proposals and use upstream's small-row
QTIP GEMV heuristic, falling back to autotuned GEMM.
`EXLLAMA_MTP_PACKED_TILE=gemm-auto` keeps GEMM tuning but skips GEMV;
`EXLLAMA_MTP_PACKED_TILE=4` pins the short GEMM tile without tuning.
The default target graph captures four-row blocks within the first 256
cache positions on supported CUDA models. Set
`EXLLAMA_MTP_VERIFY_TARGET_GRAPH=0` to disable capture, or
`reference` to compare without capture; `=1` is explicit enable.
Setting `EXLLAMA_MTP_VERIFY_GRAPH=1` selects the optional final-norm/LM-head
graph, which adds a 16 MiB reserve. Setting
`EXLLAMA_MTP_VERIFY_INDEXED=1` selects experimental device-indexed KV and
DeltaNet writes with bucketed attention. Both are off by default and do not
enable target capture. Graph-only VRAM shortages use ordinary packed
verification. A packed admission check that is low or unavailable skips
drafting and uses eager decode until recheck. CUDA free VRAM (Linux) or the exact adapter's WDDM
local budget (Windows) is checked. On Windows only,
`EXLLAMA_MTP_WDDM_PROTECTION=0` bypasses the server's VRAM admission checks for
otherwise eligible packed verification and target graphs. It does not change
WDDM itself: under memory pressure, CUDA may page to system RAM or fail an
allocation. CPU and image prompts still verify token by token.

Dense-F16 batching via `EXLLAMA_MTP_BATCHED_VERIFY=1` remains opt-in.

Batched verification adapts draft length to accepted proposals. When matches
stay low, it pauses drafting and later tries a one-token probe. Set
`EXLLAMA_MTP_ADAPTIVE=0` to compare fixed-length batches. With adaptive
verification enabled, `EXLLAMA_MTP_CONFIDENCE=1` experimentally reduces the
next draft budget by one (minimum one) when the target's mean raw probability
for a verified block's proposals is below 0.5. Confidence does not change
sampling or the default adaptive policy. `EXLLAMA_MTP_CONFIDENCE=2` instead
uses upstream-style sequential MTP truncation: it learns acceptance from
winning draft logits and stops the current draft loop once cumulative
estimated acceptance drops below 0.4. This experimental mode is
request-local, retains the existing admission and adaptive limits, and
has no effect on prompt lookup. Low-acceptance workloads can still benefit
from eager verification; matching sampled completions does not guarantee
bit-identical greedy output to eager kernels.

Set these environment variables before starting the server. No variables are
needed for the default CUDA profile: packed weights, batched prefill with
[FlashAttention 2 for eligible full-attention layers and Flash Linear Attention for
all dense Qwen3.5 Gated DeltaNet layouts](docs/architecture.md#device-resident-qwen35-forward),
and standard packed eager FP16 activations. Use `--gpu-weight-mode f16` to opt
into folded weights on CUDA, or [see the other CLI options](#cli-options-and-memory).
Active GPU MTP (`--mtp`) also uses batched prefill on eligible text prompts,
then populates the draft KV cache in token order. Larger `--prefill-batch-size`
values can use more working memory. A size of `1` processes prompts one token
at a time; Flash Linear Attention requires at least 32 tokens in a chunk.
This setting does not change decode batching or MTP draft length.

| Runtime setting | Effect |
|---|---|
| `EXLLAMA_BATCHED_PREFILL=0` | Disable all GPU prefill batching. |
| `EXLLAMA_MTP_BATCHED_PREFILL=0` | Use per-token GPU prefill when MTP is active, bypassing the batched attention fast paths. |
| `EXLLAMA_FLASH_ATTN=0` | Use the FP32 full-attention path for CUDA text prefill without disabling batching. |
| `EXLLAMA_FLASH_LINEAR_ATTN=0` | Use the FP32 Gated DeltaNet recurrence for CUDA text prefill without disabling batching or FlashAttention 2. |
| `EXLLAMA_CPU_BATCHED_PREFILL=0` | Use per-token CPU prefill even for F32 weights. |
| `EXLLAMA_PACKED_BATCHED_PREFILL=0` | Disable only packed CUDA prefill batching; folded FP16 still batches unless the global override is set. |
| `EXLLAMA_PACKED_FP16_ACTIVATIONS=0` or `=1` | Select FP32 or FP16 for packed CUDA eager single-token forwards. Standard packed kernels default to FP16; batched prefill is unaffected by this override. |
| `EXLLAMA_CUDA_GRAPH=1` | Try experimental CUDA graph decode instead of eager. On packed models this selects FP32 unless FP16 activations are explicitly enabled, which prevents capture. See the [replay limitations](#cuda-graph-decode). |
| `EXLLAMA_GPU_EMBEDDING_CPU=1` | Experimentally retain the text embedding table in host RAM for CUDA inference, uploading requested rows (about 970 MiB for 2B or 2.4 GiB for 27B). Requires a separate loaded LM head; tied heads retain the GPU table. When active, disables decode and MTP verification graphs. Default is GPU-resident. |
| `EXLLAMA_MCG6_HEAD_GEMM=1` | Experimentally use the faster vendored GEMM for an FP16 CUDA output head with the exact 2048→248320, 6-bpw MCG layout, instead of the default exact specialization. Logits can differ numerically. Immediate dispatch failure disables the experiment for the process and falls back; asynchronous CUDA errors still propagate. Eligible heads disable decode and MTP verification graphs with this option. |
| `EXLLAMA_MCG6_EXACT_HEAD=0` | Disable the default serial-FMA specialization for that same CUDA head and use the original fallback, unless the experimental GEMM option is set. Setting this to `1` explicitly gives the exact specialization precedence over GEMM. An immediate specialization failure falls back to the original path; asynchronous CUDA errors still propagate. Unsupported layouts, FP32 inputs, and explicit exact/INT8 overrides retain their existing paths. An explicitly requested FP32 decode graph takes precedence; MTP verification graphs retain their existing eligibility rules. Validation is limited to one GPU architecture; see the [evidence and limitations](IMPROVEMENT_PLAN.md). |
| `EXLLAMA_UPSTREAM_FP32_GEMV=1` | Experimentally use the pinned upstream FP32-accumulating GEMV for eligible single-row 4-bpw/mul1 CUDA projections. Unsupported layouts fall back; whole-forward graph replay is disabled. `EXLLAMA_UPSTREAM_FP32_GEMV_KSPLIT=1..16` selects an explicit split (default 1). |
| `EXLLAMA_UPSTREAM_PAIR_GEMV=1` | With the upstream FP32 GEMV opt-in above, pair eligible same-shaped gate/up projections during eager decode. Other layouts, batched prefill, grouped decode and MTP retain their existing paths. Experimental; see the [measured limits](IMPROVEMENT_PLAN.md). |
| `EXLLAMA_UPSTREAM_FP32_GEMV_LONG_K=1` | With the upstream FP32 GEMV opt-in, also try 17408×5120 4-bpw MUL1 single-row projections using split 3 or higher. Unsupported splits/layouts fall back. Experimental; no default promotion or general determinism claim. This flag is enabled by presence: unset to disable. |
| `EXLLAMA_CUDA_SAMPLE_CDF=0` | Read back softmax weights and use the sequential host CDF instead of the CUDA token-returning walk. The unfiltered CUDA path normally reads back only the selected token ID. |
| `EXLLAMA_PACKED_EXACT=1`* | Use the original hand-written packed projection path instead of the vendored kernels. Intended for A/B or reference checks. |
| `EXLLAMA_PACKED_DP4A=1`* | Use the approximate INT8 `dp4a` dot product on the hand-written packed projection path. Set `EXLLAMA_PACKED_EXACT=1` as well to route eligible vendored projections through this path. |
| `EXLLAMA_PACKED_INT8=1`* | Opt into the vendored INT8 activation kernels for supported MUL1 projections. Slower than the default on the measured 27B. |
| `EXLLAMA_PACKED_INT8_SQ=0` | With vendored INT8 enabled, skip its default per-slice-scale (`sq`) kernel and use the cooperative variant where supported. |
| `EXLLAMA_PACKED_GEMV_CFG=0` or `=1` | Force narrow or wide vendored packed GEMV geometry. Unset to select geometry by shape. |
| `EXLLAMA_GEMM_5120X1024_GRID=32` or `=36` | Experimental fixed shape-2 grid for eager single-row 5120×1024, 5-bpw MUL1 CUDA GEMMs with FP16 output. Requires at least that many SMs and a successful cooperative launch. Disables decode and MTP verification graphs. Does not guarantee whole-model determinism; unset for default autotuning. |
| `EXLLAMA_PACKED_F16=1`* | Experiment with FP16 output from the vendored packed GEMM. Separate from FP16 activations; slightly slower in the measured FP32-forward A/B. |
| `EXLLAMA_DISABLE_FUSED=1`* | Skip the custom ops controlled by the fused-kernel gate for diagnostics. Not all fallback paths are available on every device. |
| `EXLLAMA_DEBUG=1`* | Log logit statistics and top token candidates for the first five host-sampled decode steps. |

\* These switches are enabled by presence: **unset** them to disable; `=0`
still enables them. Alternate packed kernels bypass packed batching and do not
inherit the automatic eager FP16 activation setting.

The ignored Rust benchmarks also read `EXLLAMA_BENCH_MODEL` (checkpoint path),
`EXLLAMA_BENCH_COMPUTE` (default `auto`), `EXLLAMA_BENCH_THREADS` (default all
CPUs), and `EXLLAMA_BENCH_WEIGHT_MODE` (CPU weight mode, default `f32`). See
[real-model benchmarks](docs/testing.md#real-model-benchmarks) for how to run them.

## API

### Chat completions

```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Hello!"}
    ],
    "temperature": 0.7,
    "max_tokens": 256,
    "enable_thinking": true
  }'
```

`enable_thinking` defaults to the model configuration when present. Otherwise
it defaults to on for hidden sizes ≥2560 (such as 4B/9B) and off for smaller
models (such as 0.8B/2B). Setting it to `false` puts a closed, empty thinking
block into the generation prompt.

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
of wall-clock time so a stalled request cannot block other clients. The
request-wide deadline covers prefill and all choices.

#### Still-image input

Start the server with a multimodal Qwen checkpoint and `--vision cpu`. The
tower is config-driven across the Qwen vision family (Qwen3-VL, Qwen3.5 and
Qwen4 vision configs); checkpoints with `deepstack_visual_indexes` are
supported — the tower's deepstack taps are added to the decoder residual
after the matching early layers. The CPU vision tower can also feed a GPU
text decoder. To run the vision tower on GPU, use `--vision gpu` with a
`gpu-cuda` or `gpu-metal` build and an available device. Vision placement is
independent of `--compute`. On Metal, use `--gpu-weight-mode f16` rather than
packed weights for a quantized tower. Versions through v0.12.0 require
`--vision cpu` due to a startup bug; the v0.13.0 build validates availability
after compute initialization.

Send images as `image_url` parts in a user message. Use a base64-encoded PNG
or JPEG data URL, not a remote URL or file path. Text and image parts are
processed in order; image tokens count toward context and prompt usage.

```json
{
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "Describe this image."},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,<PNG_BASE64>"}}
    ]
  }],
  "max_tokens": 64
}
```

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
  is repeated. Choices run sequentially and use separate RNG streams derived
  from `seed`. Greedy decoding (`temperature: 0`) removes RNG from the choice
  but does not guarantee bit-for-bit repeatability on all GPU paths. SSE chunks
  carry the choice `index`; usage counts the prompt once and sums completion
  tokens across choices. At most 16 requests can be admitted (running or
  waiting); further requests receive HTTP 429.
- `user` is accepted and validated but otherwise ignored (OpenAI uses it for
  abuse monitoring).
- `response_format` accepts `{"type": "text"}` (default),
  `{"type": "json_object"}`, and — with the `grammar` feature —
  `{"type": "json_schema", "json_schema": {"schema": {...}}}`. JSON mode
  adds a "respond with a single JSON object" hint to the prompt; it is
  **best-effort** — there is no output validation. `json_schema` mode
  compiles the schema with llguidance and masks every sampled token, so
  the output is guaranteed schema-valid; `n` must be 1 and `$ref` is
  limited to local `#/...` pointers. OpenAI `tools` with `"strict": true`
  functions are, with the `grammar` feature, **constrained** at the
  argument-value level: a host-side state machine keeps the reasoning
  around the Qwen `<tool_call>` protocol free and masks each
  `<parameter=key>` value against that property's schema, so the
  assembled arguments are schema-valid. Required-key completeness and
  unknown keys are not enforced (template/parser territory). Non-strict
  tools keep the existing prompt-only behavior. Without the `grammar`
  feature, `json_schema` and `strict` tools are rejected with a 400.

### Completions

```bash
curl http://localhost:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Once upon a time", "max_tokens": 64, "stream": false}'
```

### Models / health

```
GET /v1/models  (or /models)
GET /health     (or /)
```

Common request controls include sampling (`temperature`, `top_p`, `top_k`,
`seed`, penalties, `logit_bias`), length (`max_tokens` or
`max_completion_tokens`, `stop`, `stop_token_ids`), and streaming (`stream`,
`stream_options.include_usage`). Chat supports `enable_thinking` and `tools`.
See [logprobs, multiple choices, and response format](#logprobs-multiple-choices-and-response-format)
for endpoint-specific options. The `model` field is validated against the
served name (`--name`); unknown fields are ignored.

Set `"detect_loops": true` on either completions endpoint to flag sustained
repetition without stopping or changing generation. When detected, the final
choice includes `"loop_detected": true` (in the finish chunk for SSE). The field
is absent otherwise. Start the server with `--detect-loops` to enable it for
all requests, even if a request sets `"detect_loops": false`. Detection checks a bounded suffix of generated token IDs
for exact or near-exact fixed-period repeats. It is off by default and may miss
loops with insertions or deletions or flag intentionally repetitive output.

## Developer documentation

- [Architecture](docs/architecture.md): request lifecycle, CPU/GPU data flow,
  prefill and decode dispatch, and implementation pitfalls.
- [EXL3 format and Qwen3.5 math](docs/model-format.md): trellis layouts, codebooks,
  Hadamard transforms, attention, and DeltaNet.
- [Testing and benchmarks](docs/testing.md): portable Rust checks, real CUDA
  validation, and reproducible model benchmarks.
- [Manual API tests](tests/README.md): smoke scripts for a running server.
- [Improvement plan](IMPROVEMENT_PLAN.md): open work, acceptance criteria, and
  recorded benchmark results.

## Continuous integration

Every CI build and future release archive enables `hf-tokenizer` and
`hf-chat-template`. Local Cargo builds without those features remain supported
and are tested separately in CI. The CI table lists only the extra GPU features.

GitHub Actions builds and tests on every push and pull request for:

| OS / Arch | Runner | Target | Additional features |
|-----------|--------|--------|----------|
| Linux x86_64 | `ubuntu-latest` | `x86_64-unknown-linux-gnu` | — |
| Linux ARM64 | `ubuntu-24.04-arm` | `aarch64-unknown-linux-gnu` | — |
| macOS ARM64 | `macos-latest` | `aarch64-apple-darwin` | `gpu-metal` |
| Windows x86_64 | `windows-latest` | `x86_64-pc-windows-msvc` | — |

The macOS build enables `gpu-metal` (Metal ships with macOS, so no extra setup).

On tagged releases (`v*`), the **Release** workflow (`.github/workflows/release.yml`) builds and attaches **all six** binaries to the GitHub Release:

| Archive | Runner | Cargo features |
|---------|--------|----------------|
| `exllama-server-linux-x86_64.tar.gz` | `ubuntu-latest` | `hf-tokenizer`, `hf-chat-template` |
| `exllama-server-linux-arm64.tar.gz` | `ubuntu-24.04-arm` | `hf-tokenizer`, `hf-chat-template` |
| `exllama-server-macos-arm64.tar.gz` | `macos-latest` | `gpu-metal`, `hf-tokenizer`, `hf-chat-template` |
| `exllama-server-windows-x86_64.zip` | `windows-latest` | `hf-tokenizer`, `hf-chat-template` |
| `exllama-server-linux-x86_64-gpu-cuda.tar.gz` | `ubuntu-24.04` | `gpu-cuda`, `hf-tokenizer`, `hf-chat-template` |
| `exllama-server-windows-x86_64-gpu-cuda.zip` | `windows-2022` | `gpu-cuda`, `hf-tokenizer`, `hf-chat-template` |

The Windows CUDA archive does not bundle NVIDIA runtime DLLs. Install a
compatible NVIDIA driver and make the CUDA 12 libraries (including
`cublas64_12.dll` and `curand64_10.dll`) available on `PATH`.

The CUDA legs install the toolkit (nvcc, CUDA 12.6) on pinned runners — `ubuntu-latest` (26.04) has no CUDA 12.6 packages, and `windows-latest` ships an MSVC version CUDA 12.6 rejects. A CUDA build failure blocks the release, so the workflow only publishes a release after all six builds succeed. The old manually triggered `release-gpu.yml` workflow was removed; its binaries are now built automatically on every tag.

After GitHub confirms the new stable `vMAJOR.MINOR.PATCH` release is latest and
contains all six uploaded archives, the workflow deletes older stable versioned
release entries and their downloadable assets. Git tags, drafts, prereleases,
and temporary Actions artifacts are not deleted. Reruns of older version tags
cannot replace a newer published stable release.

## License

MIT — see [LICENSE](LICENSE).
