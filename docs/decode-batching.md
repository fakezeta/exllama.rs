# Cross-request decode batching

Priority 1 is about sharing a model forward, not merely running independent
forwards on the same thread pool or GPU. **Decode-only microbatches** are the
server default with `--instances 2` or more on supported backends; on
native-CPU backends they are opt-in with `--decode-batch-size` (G1.4: the
batched path measured slower than independent concurrency on the reference
CPU profile in two campaigns, while GPU backends win up to 1.7-1.8x with
packed weights). Pass
`--decode-batch-size <N>` to cap the number of requests grouped per forward
(1-64, default 8), independently of `--instances`. A cap of 1 or
`--independent-concurrency` keeps instances concurrent without sharing decode
forwards. Prefill, admission, output streaming, and `n>1` prefill reuse are
unchanged.

## Scheduling and ownership

A generation loop submits a single token only when it needs another decode
forward. It retains its instance lease but releases the instance mutex while
waiting. One collector at a time dispatches decode; the next group can queue
while the current group computes. Letting two staggered single-row forwards
run independently in the batching path can keep them out of phase indefinitely.
After the preceding group completes, the first submitter waits for ready
peers (up to the configured cap or instance count, whichever is smaller),
then locks the participating instances and executes
one layer-major forward. The collection window is 10 ms for host sampling
and 2 ms for device sampling, giving CPU sampling and logprobs time to finish
without imposing the longer wait on CUDA. One lease can have only one outstanding
step. Instance locks are released before results go back to their callers.
No worker holds a request's callback or waits for its network I/O. A lone
leased instance, a request too near its deadline to collect, or a full queue
can bypass the collector. One-row groups use the existing single-token kernel.
The window bounds collection, not waiting for an already active forward
or executing the next one; those forwards are not interruptible today.

Requests keep independent KV buffers, convolution rings, recurrence, logits,
sampling parameters, RNGs, token histories and stop conditions. Each layer
projects the stacked hidden rows together; each attention row reads and
writes only its own instance (including its own RoPE position and ragged KV
length). Stack attention outputs again for the output and MLP projections.
Batch the LM head too. For tied FP16 tables on the native CPU, each worker
widens one weight row and reuses it across the batch without expanding the
table. GPU sampling still consumes each lane's own device logits. No
KV/recurrent state is padded or copied between lanes.

## Dispatch and failure rules

Requests with image prompts and models with MTP enabled bypass cross-request
batching. Their image positions and draft state advance on the per-token path.
Text-only requests without MTP remain eligible under the usual backend rules.

Dispatch batches only for compatible instances spawned from one loaded
model. Native CPU uses GEMM over F32 projection weights; models with packed
or F16-only CPU projections keep the single-token path. Device batching uses
the existing dense/packed batched projection implementation only on supported
devices and layouts. Graph replay and batching are mutually exclusive; a runner
using graph replay keeps the old path. Compute may change rounding versus
GEMV; verify finite logits and greedy output, not floating-point bit identity.

A forward failure after mutation fails the whole group instead of retrying a
partially advanced lane. Subsequent requests reset or restore the instance as
usual. Dropping a lease (including on error) returns the instance to the pool.

## Replay eviction for CUDA paged KV

`--kv-cache-pages <pages>` plus `--kv-evict-quantum <tokens>`
selects a separate, opt-in scheduler. It admits up to 32 requests and hands
one resident model slot at a time to them in FIFO order. While contended,
a sequence gives up its pages and model slot at a decode token boundary
(every configured quantum). Uncontended requests never replay. A resumed
request reconstructs KV and DeltaNet state with the original prompt
chunks and committed singleton token forwards, or restores an existing
shared/image prefill snapshot before replaying the committed tokens. It
keeps the original sampler, RNG, output stream and deadline; replay does
not produce text or spend random draws.

This mode deliberately disables cross-request decode batching and batched
MTP verification: replay must match the executed target operation shapes
without retaining another request's activations or tentative rows. Eager
MTP remains available. The mode trades compute for memory and interleaving,
not aggregate throughput. It does not keep multiple active residents or
preempt a prompt chunk or a GPU forward.

With `--kv-offload-ram <MiB>`, a paused request can keep a lossless image of
its committed KV, convolution rings and cursor positions, DeltaNet state,
retained logits, and MTP hidden state in pinned host memory. Each image is
charged to the shared budget before allocation and held only until resume
or cancellation. Push and restore batch their copies on the ordered CUDA
stream. An image that exceeds the budget falls back to replay. RAM offload
does not enable multi-resident batching or persist across restarts.

`--kv-offload-disk <dir>:<budgetGiB>` adds a private, single-writer SSD tier.
It stores exact text-prefill prefixes and can also park an inline text lane
when RAM cannot hold it. Prefill and parked history use separate keys so a
state generated by singleton forwards is not substituted for batched
prefill. A fingerprint binds the full checkpoint contents, build, CUDA
identity and inference settings; records are checked before use. Misses
and unreadable records fall back to prefill/replay. The SSD path uses
pageable host buffers; it does not allocate from the pinned RAM tier or
persist image input, RNGs, or HTTP sessions.

## Validation and rollout

- Synthetic hybrid models: compare separate and grouped decode at different
  prompt lengths, permute lane order, let one lane leave, then verify lone
  continuation. Check native CPU and Candle CPU, plus serial CUDA parity for
  dense and supported packed weights before relying on CUDA batch execution.
- Engine: prove a fused group actually forms and preserves each request's
  output under concurrent serving; preserve the normal single-request path.
- Real checkpoints: compare sequential, independent concurrent and batched
  concurrent execution with identical requests, instance count, backend and
  weights. Record actual grouped steps, throughput and greedy output parity.
  A batching implementation is not evidence that batching is faster.

Out of scope for this first scheduler: batching prefill across requests,
continuous slot eviction between tokens, graph capture of dynamic batches,
and fusing attention kernels across ragged caches. See the
[improvement plan](../IMPROVEMENT_PLAN.md) for measured CPU and CUDA results.
Priority 1's decode-only acceptance is complete: real-device dense/packed
CUDA parity passed, and all 12 real-checkpoint A/B runs formed two-row steps
and matched their sequential greedy references. This does not extend the
scheduler scope above or establish bit-identical logits.
