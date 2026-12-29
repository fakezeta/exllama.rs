# Qwen4 batched-prefill completed-block stream screen

Predeclared for this new screen, before capturing it: use pinned upstream
`01194eba7a506a160ec9e05c8e172f2361a0b519` and the Qwen4 MoE pilot
checkpoint revision `6866645ee44b889c9a417d84dd586057f53d7ca3`. Run one
actual batched prefill of `[9419,11,1814]`, then decode teacher-forced token
`0` at position 3. Capture the complete stream stack after each *completed*
transformer block for all three prefill positions. For each stream element
require `abs(rust - upstream) <= 0.01 + 0.02 * abs(upstream)`; compare the
decode argmax exactly. Report maximum absolute error and violation count per
position and layer. Shapes, stream dtypes, order and history must match. These
fixed diagnostic bounds are not a production parity gate; do not adjust them
after viewing results. Errors include all preceding numerical differences.

This screen follows the earlier layer 13 stage observation; it is not a
predeclared explanation for that observation. No result is claimed here.

## What the actual prefill can capture

Pinned `model.prefill` stops at its last KV-affecting module. Its terminal
transformer block runs with `params["prefill"]` set and returns after attention,
before completing its attention residual and MoE. Consequently **its output is
not a completed block boundary**. The wrapper omits that partial block and any
unvisited later blocks; it requires a contiguous completed prefix starting at
layer 0 followed by exactly one terminal partial block. A different traversal,
missing or repeated block, or unexpected tensor shape fails closed. The
`terminal_layer` metadata is the zero-based partial block index; only layers
`0..terminal_layer` (exclusive) are compared. No value is invented for the
terminal or later layers. The original batched `model.prefill` is retained,
not replaced with full `model.forward`.

The wrapper calls each original `TransformerBlock.forward`, then `hc_flush`
after each completed block and copies its returned tensor before the next
module. Each actual upstream tensor retains shape `[1,3,streams,hidden_size]`
and dtype. PLE preceding a block contributes to its input, not a separately
captured boundary. Forcing deferred hyperconnection updates may alter execution;
copies may synchronize the GPU. The wrapper is disabled for subsequent decode
and restored on failure. Trace-off and trace-on use newly created recurrent
states and identical cache positions, and their complete decode logits must be
exactly equal in shape, dtype and finite values. Failure writes no fixture.
This control is not proof of internal-state identity.

## Capture

```sh
EXLLAMA_UPSTREAM_ROOT=/path/to/pinned-exllamav3 \
PYTHONPATH=/path/to/pinned-exllamav3 \
  python tests/qwen4_upstream_prefill_trace.py capture /path/to/checkpoint /path/to/new-upstream.json
```

The output must not already exist. This optional capture requires upstream CUDA,
the pinned source and the adjacent layer/stage trace helpers. The script checks
a LF-normalized SHA-256 source subset, import root, checkpoint architecture,
and rejects tensor parallelism. It records source hashes and expected revision,
loaded extension hash, checkpoint config/index hashes and shard sizes, plus
Torch/CUDA/device information. It does not verify the entire checkout,
extension build provenance or checkpoint shard hashes. Verify these separately,
repeat in fresh processes, and record the actual host and results independently.
Exclusive file creation avoids overwrites, but a write failure can leave an
incomplete file that must be discarded.

## Rust schema and comparison

Run the ignored Rust `qwen4_real_checkpoint_logits_match_upstream_oracle`
test with `EXLLAMA_QWEN4_CHECKPOINT` and `EXLLAMA_QWEN4_ORACLE` as usual,
`EXLLAMA_QWEN4_PREFILL_TRACE` pointing to a new output file, and
`EXLLAMA_QWEN4_PREFILL_TERMINAL` set to the upstream fixture's `terminal_layer`
(39 for the pinned pilot). The Rust decoder processes the three input tokens
sequentially and records the comparable completed blocks. It runs trace-off
and trace-on from fresh sequence state, verifies bitwise-equal subsequent
single-token decode logits, and writes the trace before reporting any
full-logit gate failure.

Rust JSON uses `schema: "qwen4-prefill-trace-v1"`, `ids: [9419,11,1814,0]`,
`prefill_length: 3`, positive integer `num_layers`, `streams`, `hidden_size`,
and integer `terminal_layer` in `1..num_layers` (exclusive of `num_layers`).
Include `control_pass: true`, and `control_logits` and `traced_logits` tensor
records, each with actual `shape: [1,1,vocab_size]`, `dtype`, and all finite
row-major `values`. `rows` contains exactly one record for each position then
layer (position-major, ascending layer, layers `0..terminal_layer` exclusive):

```json
{"position":0,"layer":0,"shape":[4,4096],"dtype":"float32","values":["..."]}
```

Dimensions are examples and `"..."` must be replaced with every actual finite
numeric element. Supported dtypes are `float16`, `bfloat16`, `float32`, and
`float64`. Flatten each row stream-major; record the actual dtype, which must
match upstream. Upstream instead stores one complete four-dimensional tensor
record per layer, and the comparator slices it by position.

```sh
python tests/qwen4_upstream_prefill_trace.py compare /path/to/upstream.json /path/to/rust.json
```

The comparator validates both trace controls and schemas, the upstream pin and
source hashes, metadata and row order; it checks the decode argmax and every
stream element against the declared screen. It exits nonzero on any failure.
It cannot establish that inputs, provenance, controls or capture boundaries
are truthful: independently review the capture code, logs and checkpoint
hashes. This screen alone does not establish component, full-model, other
history/device/backend, or production parity.
