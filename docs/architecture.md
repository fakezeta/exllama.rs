# Architecture and implementation notes

This guide maps the serving path and records assumptions that are easy to miss
in the code. See [model format and decoder math](model-format.md) for tensor
layouts, trellis decoding, and the Qwen3.5 equations. For measured results and
open work, see the [improvement plan](../IMPROVEMENT_PLAN.md).

## Request lifecycle

1. [`main.rs`](../src/main.rs) selects the backend, loads the model and
   tokenizer, and binds the listener. [`http.rs`](../src/http.rs) reads one
   bounded request per connection. It caps headers at 64 KiB and bodies at
   8 MiB, rejects ambiguous framing, and caps active connection threads at 64.
2. [`api.rs`](../src/api.rs) reserves an admission slot and parses JSON, then
   [`params.rs`](../src/params.rs) validates the request. The 16 admission slots
   cover both running and waiting inference requests; excess requests get 429.
3. For chat, the engine renders and tokenizes the prompt once before opening
   a stream or prefilling. [`chat.rs`](../src/chat.rs) provides the Qwen3.5
   fallback; `hf-chat-template` enables [`chat_template.rs`](../src/chat_template.rs)
   to compile the template from the checkpoint directory at startup. Raw completions
   skip rendering. The
   [`tokenizer/`](../src/tokenizer/) module encodes the prompt using either
   the default byte-level BPE implementation or the opt-in HF pipeline.
4. [`engine.rs`](../src/engine.rs) leases a `Decoder`, resets its state, and
   prefills in chunks of up to 32 tokens. Only the last chunk needs logits.
   For `n > 1`, the engine restores an opaque decoder snapshot for each
   sequential choice, including when a different instance serves a choice.
   The deadline covers prefill and decode, including all choices in one request.
5. The engine samples from CPU or device logits, routes UTF-8, reasoning and
   stop strings, then forwards the sampled token to advance model state.
   Reasoning delimiters must still be fed to the model even when not emitted.
6. `api.rs` formats JSON or streams SSE using [`sse.rs`](../src/sse.rs).
   Streaming tool-call parsing holds back XML fragments instead of exposing
   them as text. A failed write is latched so generation can stop.

`--instances N` gives each instance independent KV and DeltaNet state while
sharing read-only weights. With two or more instances, supported backends
share projections for ready decode tokens by default; prefill and sampling
remain per request. With `--independent-concurrency` or an unsupported
backend, requests forward independently and CPU matmul jobs can interleave
on the persistent [`threadpool.rs`](../src/threadpool.rs) workers. See the
[decode batching design](decode-batching.md) for lease ownership, ragged
attention and fallbacks. Keep completions for each `run()` independent:
borrowed buffers must outlive the jobs, including panicking jobs.

## Architecture dispatch and weight loading

[`model/mod.rs`](../src/model/mod.rs) selects a decoder from the single
`architectures` entry in `config.json`, following the upstream
[architecture registry](https://github.com/turboderp-org/exllamav3/blob/master/exllamav3/architecture/architectures.py).
Unknown architectures fail before any shard is opened. Both dense Qwen3.5
entries dispatch to [`model/qwen35.rs`](../src/model/qwen35.rs); the conditional
variant serves text and optional still images. Registry entries are native Rust implementations,
not aliases that run arbitrary models through the Qwen decoder.

- [`exl3.rs`](../src/exl3.rs) indexes safetensors headers and decodes payloads
  on demand. The decoder supplies `WeightSelection`: which original keys to
  read and which dense tables to read directly to FP16. Qwen selects its text
  prefix from the raw shard names. `model.visual.*` tensors are skipped unless
  a vision mode is enabled (they load through the separate vision path).
  Do not infer the prefix from the loaded weight map: the embedding may be
  stored separately.
  Quantized linears may omit `.weight`; plain tensors may be BF16.
- For image chat, the engine splits the rendered prompt at image markers,
  interleaves encoded text with vision rows, and snapshots the prefilled state
  before streaming or generating choices. The visual prompt is installed after
  the model reset and survives the prefill pass (`Engine::prefill_chunks`
  never resets mid-prompt). KV slots advance per row; mRoPE positions track
  image coordinates separately. Deepstack taps ride along with the image rows
  and are added to the decoder residual after the matching early layers. GPU
  image prompts use eager per-token text forwarding instead of batched
  prefill or graph replay; CPU batched prefill swaps image-row embeddings and
  applies the taps like the per-token path.
- MTP runs on the target decoder's backend. The GPU runner keeps draft KV
  rows and hidden states on device and reads back only proposal token IDs.
  MTP keeps its draft KV rows and previous target hidden state in the decoder
  snapshot. The engine accepts a proposal only if it matches the target sample;
  sampling and logprobs remain target-driven. Opt-in batched verification for
  dense GPU text models scores the current token and its proposals in one
  causal target pass, with one logit row per token. On rejection it restores
  DeltaNet's convolution window and replays the accepted rank-one writes
  from the initial recurrent state. The checkpoints store decay, key and
  delta tensors, not a full recurrent state per draft position. The unaccepted
  KV suffix is overwritten before it is read, and committed draft
  KV rows use the preceding target hidden state. Commit runs earlier draft
  layers normally but computes only K/V in the last draft layer. Dense batch
  projections compute `W @ Xᵀ` and transpose the much smaller result rather than
  copying the transposed weights. Eligible GPU prompt chunks run the target
  in batch and then commit the draft rows in order from the target hidden
  states.
- Within batched MTP, the engine tracks accepted prefixes per completion
  choice. A rejected round shrinks the next draft; two consecutive rounds
  with at most half their proposals accepted, or a rejected one-token probe,
  pause drafting for 16, 32, then up to 64 eligible decode steps. The target
  continues eager decode and maintains the draft KV cache during the pause.
  An eager one-token probe can restart drafting; full rounds grow the budget
  back toward the configured cap. `EXLLAMA_MTP_ADAPTIVE=0` keeps fixed batches
  for comparison. The policy does not change sampling or run across choices.
- Packed verification defaults on for eligible CUDA runs and admits at most
  four target rows. One serving instance, standard kernels and supported
  layouts are required. `EXLLAMA_MTP_PACKED_VERIFY=0` opts out; setting
  `EXLLAMA_MTP_BATCHED_VERIFY=1` selects dense batching instead. For the
  default target graph, one fixed four-row extent covers at most 256 cache
  positions and 32 layers with hidden size up to 5,120. Narrower blocks,
  larger shapes and positions beyond the extent use ordinary verification.
  The graph covers embedding and target layers; the LM head, admission and
  rollback remain outside. `EXLLAMA_MTP_VERIFY_TARGET_GRAPH=0` disables
  capture. The optional `reference` comparison runs the same fixed extent
  without capture.
  The guard checks live headroom before drafting and again before mutating
  target state. Its estimate covers a recurrent checkpoint per
  linear-attention layer, temporary state, attention and logits, plus a
  256 MiB reserve; graph capture adds its measured reserve.
  Windows uses the local WDDM process budget for the exact adapter matched by
  CUDA LUID; on other platforms use CUDA free VRAM. A low or unavailable
  budget skips drafting for 16 positions before retrying. This estimate is
  not a reservation: a CUDA error after the batch starts is not retried on
  partially mutated state. A graph-only shortfall still admits packed
  verification, while an ordinary shortfall falls back to eager. With
  quantized KV, both the target and the draft use the configured K/V bits.
  Batched verification writes contiguous packed rows, stages the prefix
  with the same per-instance buffers as eager attention, and charges any
  staging growth to the packed guard. Indexed writes and the target-layer
  verification graph are unavailable in this mode. The optional stateless
  LM-head graph works on eligible batches and is still charged by the guard.
- Quantized CPU weights are cached as decoded F32 or F16 codebook values, or
  kept packed for tile-by-tile decode. Preserve 128-element Hadamard blocks
  and validate both linear dimensions; leftover elements must not bypass the
  transform. Compute half-rate detection with integer tile widths, not float
  fractional-part tests.
- The Qwen3.5 module validates its own attention shapes and implements the
  CPU forward. Stored matrices are `(out, in)`; linears compute `x @ Wᵀ`.
  The tied embedding is the last fallback for `lm_head`, not a replacement
  for an untied plain or quantized head. All plain embeddings and full-attention
  Default CPU KV caches are FP16; only the used slice is widened on CPU.
  CUDA supports packed or FP16 KV through `--kv-cache-quant`. G3b/G3c can
  share paged arenas and offload text state to RAM or SSD, using the
  single-resident replay scheduler; see the KV paging guide.
- [`tensor.rs`](../src/tensor.rs) and [`compute.rs`](../src/compute.rs) implement
  CPU math and backend selection. Threaded GEMV often wins for decode;
  `matrixmultiply::sgemm` is useful for larger matrix-matrix operations. The
  auto probe chooses a backend independently for GEMV and GEMM; forced
  `scalar` and `blas` bypass that probe. CPU F32 prefill runs layer by layer
  across the prompt chunk, batching attention and MLP projections. Causal KV
  and DeltaNet updates remain per-token in order, and only the last token
  uses `lm_head`. FP16 and packed quantized caches still use per-token prefill.
  This is single-request prefill, not cross-request batching. Keep `SharedPtr`
  and `SendSlice` captures intact: raw pointers do not implement `Send` and
  the threaded writes rely on each job having a disjoint output range.

### Porting an upstream text architecture

The Rust inference core implements checkpoint and runtime behavior; the HTTP
server consumes it through `Decoder`. Use [pinned upstream parity](../IMPROVEMENT_PLAN.md#approval-gate-parity-with-pinned-upstream)
as the approval gate. Map upstream config, layer, and kernel entry points to
Rust modules and shared parity fixtures; record any deliberate divergence. Keep
model-specific changes local to the model module, registration, and fixtures
unless the port demonstrates a concrete missing shared primitive. Do not copy
upstream's Python API or require its runtime or kernel generators for builds or
default tests.

1. Start from its upstream config and module graph. Add a module under
   `src/model/` for the config, raw tensor names, forward, and sequence state.
   Reuse EXL3 decoding and CPU math. Don't alias an architecture unless its
   actual forward and layout match.
2. Implement `Decoder` and register its exact HF architecture ID in
   `model::load`. `spawn` shares immutable weights, and a snapshot must be
   restorable into any instance spawned from them. Return host logits for an
   initial CPU port; device sampling and synchronization hooks are optional.
   Grouped decode is optional via `decode_batch_fn`; its implementation must
   validate every lane, including shared weights and state compatibility,
   before mutating any lane. The engine retains the singleton fallback.
3. Test config/layout and multi-choice snapshot restore with synthetic tensors,
   then check real-model prefill and continuation logits and deterministic
   output IDs against pinned upstream using predeclared criteria. Verify
   tokenizer compatibility independently. `hf-tokenizer` supports more
   tokenizer pipelines than the default Qwen-style BPE backend, but does not
   guarantee parity for custom tokenizer code or every checkpoint.
4. A decoder without a `ChatFormat` can serve plain chat with a checkpoint
   template, or raw completions if no template exists. Add architecture-specific
   reasoning delimiters and tool handling separately. A prompt template does
   not enable Qwen's XML parser for other decoders.

## Device-resident Qwen3.5 forward

[`gpu.rs`](../src/gpu.rs) separates shared `GpuWeights` from per-instance
`GpuState`; [`fused.rs`](../src/fused.rs) contains Candle custom ops and CUDA
launchers. The GPU loader uploads each weight as soon as it is ready, then
releases its host staging buffer before reading the next weight. It does not
retain raw shard payloads or a CPU copy of the model.
`--gpu-weight-mode f16` folds the Hadamards and scale vectors on the host,
then uploads a single FP16 matrix per linear. Do not move those folds back to
GPU: transient buffers for a vocabulary-sized head can exhaust VRAM.
`--gpu-weight-mode packed` (the CUDA default) instead reads each trellis directly into its
32-bit upload layout without expanding the weights or staging a second
trellis copy, then uploads it and its scales;
see the [vendored-kernel guide](../third_party/exllamav3/README.md).

- **Prefill dispatch:** `forward_chunk` batches dense/folded-FP16 prompt
  chunks of at least two tokens. It batches projections and attention, but
  Gated DeltaNet is recurrent by default, and KV row writes still advance in
  order. Ordinary prefill slices contiguous RoPE rows directly; graph replay
  still gathers from device indices. Eligible packed
  CUDA models also use this path by default, with a 32-row trellis GEMM and
  fused Hadamards (no dense weight expansion). Unsupported layouts and alternate
  packed kernels keep per-token prefill. Batched prefill keeps the residual
  stream in FP32 independently of eager decode precision; logits use the single-row
  head, only on the last token.
  `EXLLAMA_PACKED_BATCHED_PREFILL=0` disables batching for packed models only;
  `EXLLAMA_BATCHED_PREFILL=0` forces the per-token path for all GPU models.
- **FlashAttention 2:** [`gpu/attention.rs`](../src/gpu/attention.rs) defaults
  to Candle FA2 for the full-attention layers in batched text prefill on CUDA
  compute capability 8.0+ (head dimensions divisible by 8, up to 256). It
  reads the existing FP16 KV prefix and casts the queries to FP16; the causal
  mask aligns the queries with the final rows of the prefix. Set
  `EXLLAMA_FLASH_ATTN=0` to use the F32 reference without changing projection
  batching. CPU, Metal, vision routing, decode, DeltaNet, and MTP verification
  are unchanged by this option.
- **Flash Linear Attention:** the [AOT Gated DeltaNet scan](../third_party/exllamav3/fla/README.md)
  is on by default for CUDA text prefill chunks of at least 32 tokens on the
  packaged Qwen3.5 layouts (16 key heads, 16/32/48/64 value heads, both
  dimensions 128). This covers all dense checkpoints; packaging 64 value
  heads does not enable the MoE decoder. It requires compute capability 8.0+
  and a driver that can load the packaged
  PTX. Set `EXLLAMA_FLASH_LINEAR_ATTN=0` to keep the FP32 recurrence.
  [`gpu/fla.rs`](../src/gpu/fla.rs) keeps the existing FP32 projections and
  convolution, prepares Q/K and local
  gate prefix sums with Candle, and launches the upstream solve, WY reconstruction,
  state scan, and output kernels. The scan uses BF16 intermediates and commits
  a separate FP32 recurrent state, so its outputs need not be bit-identical to
  the per-token FP32 recurrence. `--prefill-batch-size` controls server prompt
  chunking (default 32). Decode, vision, short chunks, and unsupported devices
  or layouts do not use FLA. Eligible MTP text prefill uses the same fast paths
  and then populates the draft KV cache in token order.
- **Tensor layouts:** Candle `mul` requires equal shapes; use `broadcast_mul`
  when intended. Norms reduce over the last dimension, Q/gate are interleaved
  by head, and partial RoPE must preserve the unrotated tail. Use `matmul_c`
  for CUDA matmuls on permuted views: Candle CPU tests accept strided cases
  that CUDA may reject. Keep Q/K/V and DeltaNet operations batched over heads;
  host scalar reads inside these loops caused device syncs per head.
- **Sampling:** logits normally stay on device. Greedy selection and logprobs
  read back only the selected token and requested scores. The no-filter
  stochastic profile (top_k off, top_p >= 1) softmaxes on device. CUDA
  normally returns just the sampled token from a chunked FP64 CDF walk;
  near rounding-sensitive boundaries, or with `EXLLAMA_CUDA_SAMPLE_CDF=0`,
  it copies the weights and uses the sequential host `inverse_cdf`, as
  other backends do. For active top_k, CUDA
  radix-select finds the exact k-th score and copies a bounded buffer of
  candidates for host sorting, nucleus filtering, and the CDF walk. The
  compact path breaks boundary ties by lowest token ID. If the kernel is
  unavailable or ties overflow the buffer, or if only top_p is active,
  the sampler copies all adjusted logits and uses `engine::sample_adjusted`,
  the shared CPU sampling core. Never use Candle 0.11 `Tensor::cumsum` on
  a vocabulary vector: it creates an `n × n` triangular matrix (~246 GB
  for 248,320 FP32 values). Top-k is capped at 8192.
- **CUDA stream ownership:** the server uses one explicit CUDA stream for the
  shared Candle device, not CUDA's per-thread default stream. HTTP worker
  threads and the decode batch collector can hand off the same runner before
  the previous thread's GPU work completes. The explicit stream orders
  outstanding launches, stream-ordered frees, and shared packed GEMM scratch
  across the handoff. This also serializes device submissions from separate
  instances; host request handling and decode batching are unchanged.
- **CUDA decode defaults:** folded-FP16 models use eager decode. Standard
  packed models use eager FP16 activations
  (`EXLLAMA_PACKED_FP16_ACTIVATIONS=0` selects FP32). Recurrent state, reductions
  and sampling stay FP32. Graph replay requires persistent inputs, captured
  tensor lifetimes and serialized capture. `EXLLAMA_CUDA_GRAPH=1` opts into
  experimental replay and selects FP32 on packed models unless packed FP16
  activations are explicitly enabled. See the
  [measured graph notes](../IMPROVEMENT_PLAN.md#cuda-graph-decode-path--implemented-2026-12-03).
- **Kernel changes:** keep distinct Candle module names for distinct PTX
  modules, validate new PTX with `ptxas -arch=sm_80`, and run CUDA tests
  serially. Candle CPU tests do not validate device launch geometry, memory
  synchronization, or GPU precision. Kernels must respect layout offsets
  even when an input cast is a no-op. On device failure some ops fall back;
  check stderr to ensure A/B runs actually used the intended path.

## Parser and API invariants

| Area | Owned by | Check when changing it |
|---|---|---|
| JSON and HTTP | [`json.rs`](../src/json.rs), [`http.rs`](../src/http.rs) | `serde_json` keeps insertion order (important for chat schemas) and its default recursion limit. Duplicate keys take the last value. Keep the 8 MiB HTTP body limit and validate integer fields without a float conversion. Seeded parser smoke tests are in [`fuzz.rs`](../src/fuzz.rs). |
| Tokenization | [`tokenizer/`](../src/tokenizer/), [`regex.rs`](../src/regex.rs) | Preserve the default regex work caps and Qwen's isolated splitting. With `hf-tokenizer`, honor the serialized normalizer and decoder, and test incremental output (e.g. Metaspace and split UTF-8 bytes). |
| Sampling and stops | `params.rs`, `engine.rs`, [`rng.rs`](../src/rng.rs) | Keep chat and completion validation in sync where appropriate. Logprobs are measured before temperature/top-k/top-p; stop strings and reasoning can span chunk boundaries. With the `grammar` feature, constrained GPU requests read back retained logits and use the host sampler; unconstrained requests keep device sampling. The mask is applied after penalties/logit bias and before temperature/top-k/top-p, and logprobs use the masked distribution. |
| Chat and streaming | `chat.rs`, `api.rs`, `sse.rs` | Preserve generated prompt formatting, malformed tool-parameter tolerance, withheld incomplete calls, and disconnect handling. `json_object` is a prompt hint, not a grammar; `json_schema` and strict tool-argument values go through [`constrained.rs`](../src/constrained.rs) — the latter via a host-side state machine that watches committed bytes for the Qwen `<tool_call>` markers and masks each `<parameter=key>` value against its property schema (structure between markers stays template territory). |

For an API parameter, update `Params` and its defaults, the relevant parsers,
the engine or handler, and [`testutil.rs`](../src/testutil.rs)-backed API tests.
For generation-quality triage, compare rendered chat with the golden fixtures,
inspect token IDs and EOS, and reproduce with a greedy raw completion before changing
decoder math. Config-provided `eos_token_id` (scalar or list) overrides the
default tokenizer fallback. With `hf-tokenizer`, explicit EOS IDs from sibling
`tokenizer_config.json` and `generation_config.json` also stop generation.
The HF backend recognizes added tokens from `tokenizer.json` and matches
missing sidecar-only pieces literally with their original IDs. Reasoning
delimiters are resolved against the loaded tokenizer; don't assume fixed IDs.
