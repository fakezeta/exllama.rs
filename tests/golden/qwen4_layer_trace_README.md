# Qwen4 decode layer-stream first-divergence diagnostic

Predeclared before any capture: use pinned upstream revision
`01194eba7a506a160ec9e05c8e172f2361a0b519` and the Qwen4 MoE pilot
checkpoint (revision `6866645ee44b889c9a417d84dd586057f53d7ca3`). Prefill
`[9419,11,1814]`, then teacher-force `[0,198,64,65,66]` one token at a
time. Compare the full FP32 stream stack after every transformer block,
ordered by decode position then layer; no stream mean, sampling, or
independent per-layer inputs. A PLE layer immediately before a block is
included in that block's input, not separately attributed. Both sides must
use fresh sequence state and the same history. If router capture is requested,
capture actual router selections and weights at every decode position and layer.
Require selected expert IDs to
match exactly in order, and each weight to satisfy
`abs(rust - upstream) <= 0.001 + 0.01 * abs(upstream)`. These router
criteria are predeclared diagnostic bounds, not a production parity gate.

For each finite stream element, the screening bound is
`abs(rust - upstream) <= 0.01 + 0.02 * abs(upstream)`. Report maximum
absolute error and violation count for every row, and identify the earliest
failing `(position, layer)` in execution order. These provisional diagnostic
bounds are not an established error budget and must not be adjusted after
seeing results. A passing layer trace is not a full decoder parity gate.

## Upstream capture and controls

```sh
EXLLAMA_UPSTREAM_ROOT=/path/to/pinned-exllamav3 \
PYTHONPATH=/path/to/pinned-exllamav3 python tests/qwen4_upstream_layer_trace.py \
  capture /path/to/checkpoint /path/to/new-upstream-trace.json
```

Run only on the chosen upstream CUDA environment; the output must not already
exist. The script loads the model and registers its cache before patching
`TransformerBlock.forward` at the class level. It first runs the unmodified
forward traversal, then repeats the same prefill and decode with fresh
recurrent state and a decode-only wrapper. The wrapper calls the original
method, flushes `hc_pending`, and copies the resulting complete stream stack.
It checks that every layer is visited exactly once in order. The capture changes
execution by forcing deferred hyperconnection work at block boundaries.

By default, the capture is layer-only: it does not inspect routers and omits
`router_rows`. Add `--router` to require a complete router trace. For single-row
fused decode, pinned `modules/block_sparse_mlp.py` passes the layer's
`routing_cfg.router_logits_bsz1`, `selected_experts_bsz1`, and
`routing_weights_bsz1` buffers to `bc.run_bszN_routed` (lines 1163–1179).
Pinned `exllamav3_ext/libtorch/blocksparse_mlp.cpp` dispatches routing into
those same buffers before passing them to expert computation. Both files are
in the verified source subset, but the loaded extension hash does not prove
that the binary was built from those sources.
After each original block call, the wrapper checks fused-path eligibility and
buffer dtypes/shapes, then copies the selected IDs and weights before the next
block. It never reroutes. Unfused or incomplete capture fails closed. This
relies on the pinned implementation and its extension writing those buffers;
the logits control is not proof of internal-state identity.

Add `--router-detail` to also capture, for every decode router row, the exact
FP16 `router_input` passed to `bc.run_bszN_routed` and the full FP32
`router_logits` buffer. The capture wraps each block's `bc` object with a
proxy that calls the original kernel and then copies those tensors; it does
not change routing. Rust traces opt into the same fields with
`EXLLAMA_QWEN4_ROUTER_DETAIL=1` when `EXLLAMA_QWEN4_TRACE` is set. The
comparator requires both traces to enable detail, checks router inputs for
exact value equality, checks router logits against the predeclared diagnostic
bound `abs(error) <= 0.005 + 0.01 * abs(upstream)`, and reports the top-8
cutoff margin (`8th - 9th` logit) and, for ordered-ID mismatches, the logit
difference for the first differing expert pair. This remains a diagnostic
comparison, not a production parity gate.

A real host run using the earlier `routing_fn` wrapper failed at decode
position 3 because fused routing bypassed that function. The follow-up
buffer-based capture passed the control and exposed real order and set
mismatches (see `IMPROVEMENT_PLAN.md`). No router parity is claimed.

The fixture contains complete original-path and traced logits, and the script
compares them elementwise using `0.01 + 0.02 * abs(original)` and exact argmax
for each decode position. Both controls must pass; a failed run leaves an
explicitly invalid `control_pass: false` artifact and exits nonzero. This is a
numerical non-perturbation control, not a proof of bitwise identity or of
internal state identity. Repeat captures in fresh processes and record hashes
and results before interpretation. Check checkpoint shard hashes independently:
the script records only shard sizes, config/index hashes, a limited upstream
source subset, and the loaded extension hash. These do not establish full
source, extension-build, or checkpoint provenance.

## Rust trace and comparison

A Rust-side instrumented run must follow the same fixed history and capture a
copy of all streams immediately after each block's MLP hyperconnection update,
before the next layer's PLE. Run a separate trace-off control from fresh state
with identical settings; compare its complete logits to trace-on using the
same bound and exact argmax, and record the results. Do not interpret a Rust
trace if its control fails. The ignored Rust test
`qwen4_real_checkpoint_logits_match_upstream_oracle` supports
`EXLLAMA_QWEN4_TRACE=/path/to/new-rust-trace.json`. It reruns the history on
a fresh spawned decoder with block-boundary recording enabled, demands bitwise
identical logits against its first run, and writes the trace before reporting
any upstream logit gate failure. The output path must not already exist. Set
`EXLLAMA_QWEN4_CHECKPOINT` and `EXLLAMA_QWEN4_ORACLE` as for the parity test;
use the packed CPU mode built into the test.

The Rust JSON input for the comparison command must contain `schema` equal to
`qwen4-layer-trace-v1`, `ids`, `prefill_length`, `num_layers`, `streams`,
`hidden_size`, and `rows`. Each row is an object containing integer `position`
and zero-based `layer`, `shape: [streams, hidden_size]`, and `values`: the
complete finite stream-major FP32 values flattened in that order. Rows must be
in execution order. When the upstream trace has `router_rows`, the Rust trace
must also have them. Each contains one object per position and layer,
with `position`, `layer`, `experts` (ordered selected integer IDs), and
`weights` (corresponding finite routing weights). The comparator requires
complete ordered rows on both sides, exact ordered IDs, and the router weight
bound above. If upstream omits `router_rows`, comparison is layer-only even
if Rust includes them; the comparator reports that router comparison was
skipped. It rejects metadata, order, shape, length, non-finite values and
invalid upstream-control mismatches; it prints every row and exits 1 if any
stream or router comparison fails.

```sh
python tests/qwen4_upstream_layer_trace.py compare upstream.json rust.json
```

The comparator cannot independently verify the Rust trace was genuinely
collected at the specified boundary or that its trace-off control passed;
review the test log and code independently. Trace comparisons accumulate
all prior numerical and state differences and isolate the first observed
boundary, not the operation responsible. This single CUDA-upstream versus Rust
CPU decode diagnostic does not establish prefill, individual PLE/mixer/MoE
component parity, other histories, devices, batching, tensor parallelism,
speculative execution, or production readiness. The failed router capture
described above is not a completed GPU trace or a parity result.
