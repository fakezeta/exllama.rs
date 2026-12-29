# Qwen4 GDN and MoE stage diagnostic

Predeclared before capture: use upstream revision
`01194eba7a506a160ec9e05c8e172f2361a0b519` and the Qwen4 MoE pilot
checkpoint (revision `6866645ee44b889c9a417d84dd586057f53d7ca3`). Prefill
`[9419,11,1814]`, then forward token `0` at position 3. Capture layer 0's
actual GDN and MoE `forward` inputs and return values in execution order,
including every element of all three prefill positions and the decode token.
These are sublayer boundaries: inputs follow their hyperconnection mixing and
normalization; outputs precede their hyperconnection residual updates. They are
not the full residual streams or intermediate projection/router tensors.

For every element, require `abs(rust - upstream) <= 0.01 + 0.02 *
abs(upstream)`. IDs and stage order, shapes, and dtypes must match exactly.
These fixed, provisional diagnostic bounds are not a production parity gate
and must not be changed after viewing results. Errors include all preceding
numerical and recurrent-state differences.

A separate predeclared layer 13 stage screen uses the same checkpoint,
revision, fixed history, boundaries, control and tolerance above. Select layer
13 for both capture and comparison; do not change the bounds after viewing
results. This is a diagnostic screen, not a production parity gate.

For the optional layer 12 router screen, predeclare before router capture the
same checkpoint, history and exact trace-off/on decode-logits control above.
Capture actual routed expert IDs and weights for each prefill token and the
decode token, in order. Require expert IDs to match exactly in slot order and
all weights to satisfy `abs(rust - upstream) <= 0.001 + 0.01 * abs(upstream)`.
Do not change these diagnostic bounds after viewing results. This screen follows
an observed layer 12 MoE stage discrepancy; it does not explain that result or
establish production parity.

A further predeclared isolated routing replay uses the actual fused router
input and FP32 logits captured at layer 12, prefill position 1, plus the
same checkpoint's FP16 gate weight. On exactly those input bits, require
ordered expert IDs to match, router logits to satisfy
`abs(error) <= 0.005 + 0.01 * abs(reference)`, and routing weights to satisfy
`abs(error) <= 0.001 + 0.01 * abs(reference)`, matching the prior layer-0
routing screen. Record cutoff margins; this is a same-input component screen,
not integrated parity and not evidence for fused expert intermediates.

The same-stream block replay feeds the three captured layer-11 prefill
stream stacks into Rust layer 12, starting its GDN state at zero and carrying
it across all three tokens. It runs both the scalar reference and the
experimental MMA-staging variant, with no upstream activations substituted
inside the block. The stage bound is unchanged (`0.01 + 0.02 * abs(reference)`)
and router IDs must match exactly. This distinguishes local block differences
from differences carried in from preceding layers; it is still a comparison
of upstream batched prefill against a sequential CPU replay.

The companion same-input MoE screen uses the four captured FP16 router inputs
and the corresponding FP32 combined MoE outputs (routed plus shared). Reuse
original packed checkpoint weights and the decoder's MoE path with no expert
ID substitution. Require exact ordered expert IDs, the existing routing
weight bound, and `abs(error) <= 0.01 + 0.02 * abs(reference)` for all output
values. Report max/RMS by row. This extends the isolated screen to the output
boundary only, not to the fused per-slot intermediates.

A separate predeclared isolated layer 12 hyperconnection screen uses the exact
FP32 previous-block streams captured below as the same input on both sides,
with the same checkpoint weights and matching operations. Compare the resulting
hyperconnection scores elementwise with `abs(rust - upstream) <= 0.001 +
0.01 * abs(upstream)`, and require exact FP16 mixed-output bits. These are
stricter diagnostic criteria and might fail; neither outcome establishes full
model parity. Obtain the upstream score and mixed-output references separately
from the matching isolated operation: this stage script captures the input
streams, not those intermediate scores. Do not change criteria after seeing
results. Verify that the reference and replay use the same stream bits and
operation boundaries before interpreting results.

## Capture

```sh
EXLLAMA_UPSTREAM_ROOT=/tmp/qwen4-upstream PYTHONPATH=/tmp/qwen4-upstream \
  python tests/qwen4_upstream_stage_trace.py capture /path/to/checkpoint /path/to/new-trace.json
# Layer 13 screen (use a new output file):
EXLLAMA_UPSTREAM_ROOT=/tmp/qwen4-upstream PYTHONPATH=/tmp/qwen4-upstream \
  python tests/qwen4_upstream_stage_trace.py capture /path/to/checkpoint /path/to/layer13.json --layer 13
# Layer 12 stage and router screen:
EXLLAMA_UPSTREAM_ROOT=/tmp/qwen4-upstream PYTHONPATH=/tmp/qwen4-upstream \
  python tests/qwen4_upstream_stage_trace.py capture /path/to/checkpoint /path/to/layer12-router.json --layer 12 --router
# Layer 12 stage, router, and previous-block stream capture:
EXLLAMA_UPSTREAM_ROOT=/tmp/qwen4-upstream PYTHONPATH=/tmp/qwen4-upstream \
  python tests/qwen4_upstream_stage_trace.py capture /path/to/checkpoint /path/to/layer12-stream.json --layer 12 --router --previous-stream
```

This opt-in script requires the upstream CUDA environment and uses the adjacent
`qwen4_upstream_layer_trace.py` for shared source hashes and comparison helpers.
It checks the pinned source subset with LF-normalized SHA-256, checks the
import root and checkpoint architecture, rejects tensor parallelism and
out-of-range layer indices and unexpected selected-layer modules, and loads the
model and cache before wrapping the GDN and MoE class methods. The selected
layer must contain exactly one transformer block with a GDN and MoE. Only calls
to the selected instances are
recorded; each input is copied before invoking the original method, each output
immediately afterward. The original methods and their fused paths remain in
use. The wrappers are restored in `finally`; copies may synchronize the GPU and
perturb timing. Missing, repeated, differently shaped, or non-finite stages
fail closed. The prefill must traverse the selected layer's MoE; unsupported traversal
fails instead of inventing a value.

With `--router`, only the selected MoE's `bc` is temporarily replaced during
the traced run by a delegating proxy. It calls the original
`run_bszN_routed(y, logits, selected, weights)` first, then copies the actual
input `y` and output logits, selected-ID and weight buffers passed to that call,
before buffers can be reused. The pinned C++ dispatcher passes `y` as a const
input to routing and expert execution, and supplies the score buffer to the
router. The captured router input and logits support follow-up diagnosis of the
observed route mismatch; they are not recomputed and no routing is forced. It
requires float16 `y` with shape `[3,hidden_size]` for prefill or
`[1,hidden_size]` for decode, float32 logits with shape `[3,num_experts]` or
`[1,num_experts]`, and `[3,K]` or `[1,K]` int64 IDs and float16 weights. It
checks finite input, logits and weights, expert ranges, and unique selections. The proxy delegates other attributes and
is restored in `finally`. Exactly one routed call per phase is required; any
other route, missing, repeated or malformed buffers fail closed. The source
subset includes both the Python call site and the extension's C++ dispatcher,
but the extension hash alone does not establish its build provenance. Copying
and interception may perturb execution; the exact logits control remains
mandatory, but is not proof of internal-state identity.

`--previous-stream` is independent of `--router` and requires `--layer` greater
than 0. During the traced run it wraps `TransformerBlock.forward`, invokes the
original block, flushes any pending hyperconnection update with `hc_flush`, and
copies the complete actual FP32 stream stack immediately after the selected
layer's preceding block. A pending update attached to a different tensor,
partial prefill block, missing/repeated row, or unexpected shape/dtype fails
closed. Flushing changes when deferred work runs; copying may synchronize the
GPU. The existing exact trace-off/on decode-logits control still applies, but
does not prove identical internal state. The wrapper is restored in `finally`.

For the stated pilot checkpoint there is no intervening PLE between block 11
and layer 12; verify the checkpoint config and module ordering independently.
For other selected layers an intervening PLE or other module may change the
streams before the selected block: these rows are *after the previous block*,
not automatically the selected block's input. No host run has validated this
new stream capture.

The script first runs trace-off, then trace-on with newly created recurrent
states and identical cache positions. It exports complete decode logits for
both runs, requiring exact equality of their shapes, dtypes and finite numeric
values; failure exits without writing a fixture. This is a perturbation
control, not proof of internal-state identity. The trace is validated before
exclusive file creation; a write failure can leave an incomplete file which
must be discarded. Run fresh processes for repetition. The fixture records
source hashes, expected revision, extension hash, config/index hashes, shard
sizes, Torch/CUDA versions and device. It does not verify a Git checkout, the
binary's build provenance, checkpoint shard hashes, or all upstream sources;
verify these separately. The tested host and any actual results must be
recorded independently. A real layer 12 router capture passed the exact logits
control and observed a prefill position 1 selected-set mismatch. A follow-up
host capture with router input/logits passed its control, and Rust reproduced
all four ordered expert selections on the exact captured upstream inputs.
The host results and their limits are recorded in `IMPROVEMENT_PLAN.md`.

## Rust capture and comparison

The ignored Rust real-checkpoint parity test captures the same module
boundaries with `EXLLAMA_QWEN4_STAGE_TRACE` set to a new output file and
`EXLLAMA_QWEN4_STAGE_LAYER` set to the selected layer (default 0). It performs
trace-off and trace-on runs from fresh sequence state, verifies bitwise-equal
decode logits, and exports the complete values. The required JSON schema is:

```json
{"schema":"qwen4-stage-trace-v1", "ids":[9419,11,1814,0],
 "prefill_length":3, "layer":0, "hidden_size":4096,
 "control_pass":true,
 "control_logits":{"shape":[1,1,100],"dtype":"float32","values":["..."]},
 "traced_logits":{"shape":[1,1,100],"dtype":"float32","values":["..."]},
 "rows":[{"phase":"prefill","stage":"gdn","boundary":"input",
          "shape":[1,3,4096],"dtype":"float16","values":["..."]}]}
```

This is illustrative, not valid input: replace the example dimensions and
`"..."` with the actual dimensions and every finite numeric element. Each
tensor is row-major flattened and retains its actual dtype (`float16`,
`bfloat16`, `float32`, or `float64`). Include eight rows in this exact order:
for each of `prefill`, `decode`, `gdn` input/output followed by `moe`
input/output. Each row has shape `[1,3,hidden_size]` for prefill or
`[1,1,hidden_size]` for decode. Both complete logits records must be exactly
equal. Preserve the actual dtype at each boundary; a dtype mismatch fails.

When requested, the upstream fixture also contains `previous_stream_rows`:
exactly two tensor records in order, with `phase` equal to `prefill`, then
`decode`, `dtype: "float32"`, shapes `[1,3,4,hidden_size]` and
`[1,1,4,hidden_size]` respectively, and all finite values flattened in
row-major order. These are copied after block `layer - 1`. The comparator
validates these records when present, but does not require Rust to provide them
and does not compare them; they are inputs to the separate isolated screen,
not a stage parity result. Existing fixtures without them remain valid.

```sh
python tests/qwen4_upstream_stage_trace.py compare upstream.json rust.json
# Layer 13 screen:
python tests/qwen4_upstream_stage_trace.py compare layer13.json rust-layer13.json --layer 13
# Layer 12 router screen:
python tests/qwen4_upstream_stage_trace.py compare layer12-router.json rust-layer12-router.json --layer 12
```

When the upstream trace includes `router_rows`, the Rust trace must also include
them. Each contains exactly four records, in order, of this form:

```json
{"phase":"prefill","position":0,"experts":[1,2],"weights":[0.5,0.25]}
```

Use positions 0, 1, 2 with phase `prefill`, followed by position 3 with phase
`decode`. Arrays contain all ordered selected IDs and corresponding finite
weights, with equal nonzero top-k lengths throughout; the example values are
illustrative. New upstream captures additionally include `router_input` and
`router_logits` in every router row, each a tensor record with `shape`, `dtype`
and all row-major `values`: shapes `[hidden_size]` (float16) and
`[num_experts]` (float32), respectively. These are diagnostic observations,
not additional comparison bounds. The comparator validates these fields when
present but does not require them from Rust or compare them. Older router
fixtures without either field remain valid. The comparator checks ordered IDs
and the predeclared weight bound per position. If upstream includes router rows
but Rust omits them, comparison fails. If upstream omits router rows, router
comparison is skipped.

Both commands default to layer 0 for compatibility. The Rust fixture's `layer`
must identify the selected layer. The comparator validates both schemas and
controls, requires both metadata layer indices to match `--layer`, checks the
upstream recorded pin and source-hash list, then reports maximum absolute error and
violation count for each row and exits nonzero on any failure. It cannot
establish that a file's provenance or controls are truthful, or that Rust
captured a GDN or the correct execution boundary: independently review the capture code,
logs and checkpoint hashes. A passing comparison covers only this single
history, layer, model and backend combination; it does not establish full-model,
other-device, or production parity. Router comparison reflects carried-history
inputs, not an isolated comparison with identical router inputs.
