# Qwen4 FP32 GEMV CPU projection diagnostic (predeclared)

Before comparison, replay only the first captured layer-0 QKV projection with its exact FP16 input and packed mul1 K=5 weights. The frozen standalone reference is `/tmp/qwen4-gdn-subset/gdn-projection-0.json`, SHA-256 `6306d7286245b32eea4da4680efcf5ded63a812816a1405e496d37a473477d0e`; the mixer fixture SHA-256 is `fbe3712a1d3e5419809918dcca23571103351e647568f221769db20c0d70a886`. A process-scoped CUDA profiler trace, SHA-256 `a2ab0b5714343e9a4458c8f09e2e07952737d869392fcc8f028b3479b1021e4d`, captured `exl3_gemv_fp32_kernel<5,true>` with grid 128 and block 128. Its FP32 output exactly matched the frozen unprofiled vector. With 8192 outputs, this establishes 64 column blocks and two K slices for that profiled standalone call. Each slice covers eight 128-element input chunks (1024 elements). The extension hash is `c231080685ca439a93c35bc4ce2f8996ce43ccf21450534f9aa7d743fe2b7def`, but source-to-binary provenance is not independently established.

Replay the pinned CUDA source's FP32 input and output Hadamard ordering, per-warp slice activation sums, four FMA streams per output, lane XOR reductions, affine FMA, and ascending slice-partial sum. Compare every finite FP32 output to the frozen vector, reporting max absolute and RMS error and exact BF16-rounded mismatch count. Exact FP32 bits and BF16 agreement are the diagnostic target; report any failure, never relax the existing mixer thresholds or change production math. The mixer test remains fail-closed on its original criteria. This is a one-row standalone attribution probe, not proof of fused-intermediate, other shapes, general device behavior, or production parity. CPU floating-point implementation and unverified extension provenance remain limitations.

## Candidate QKV mixer replay (predeclared)

Before running it, replay the same first captured mixer row with the exact
same snapshot, weights and unchanged acceptance criteria, substituting only
the test-only two-slice K=5 FP32 QKV replay for the CPU packed projection.
Keep all remaining mixer operations unchanged. Require exact BF16 convolution
state and the original numerical bounds on recurrent state and output. Report
all mismatches; this one-row, test-only substitution is not production or
full-decoder parity.

## Ten-row candidate replay (predeclared)

Before running it, extend that test-only substitution to each of the ten
captured decode rows, initializing independently from each captured pre-state.
Use exactly the existing per-row mixer criteria: exact BF16 convolution state,
finite values and the previously declared output and recurrent-state bounds.
Report row-specific failures and maxima. Check captured upstream continuity
separately, but do not call independent row replays a Rust continuation test.
This screen does not validate prefill, a complete decoder, different shapes or
backends, or production performance.

## Carried-state candidate replay (predeclared)

Before running it, replay each of the two five-token decode histories using
its first captured pre-state, then carry the Rust convolution and recurrent
state from one step to the next while feeding each corresponding captured
upstream mixer input. Compare every post-convolution state exactly in BF16 and
the recurrent state and mixer output under the same previously declared
bounds; report per-step and total failures. A snapshot of the carried state
after the first token must reproduce the subsequent four-step branch exactly
within Rust. This is fixed-input layer continuation, not a model prefill,
autoregressive decoder, different backend or production gate.

## Separate input-Hadamard probe (predeclared)

Before capture, use the same first-row FP16 inputs and original FP16 `suh`
weights with upstream's standalone `had_r_128` FP32-input/FP32-output kernel.
The FP16 inputs are converted exactly to FP32 before that call. Compare every
FP32 output bit with the Rust K=5 probe's rotated input; record bit mismatch
count, maximum absolute and RMS error. Repeat in fresh processes. This tests a
separate upstream kernel that implements the same source-level butterfly, not
a direct capture of `stage_input_had` in the GEMV kernel. Identical results do
not establish that the GEMV intermediate or its compiled instruction sequence
is identical. No production path or gate changes.

## Observed local result

The opt-in `EXLLAMA_QWEN4_GDN_FP32_PROBE=1` replay compared all 8192
channels against the frozen reference: max absolute FP32 error `0.000005722`,
RMS `0.000000517`, 4 BF16 mismatches and 7572 FP32 bit mismatches. The
predeclared exact target therefore **failed**. The unchanged affine-only probe
had max `0.000003815`, RMS `0.000000588`, and 5 BF16 mismatches. The regular
packed production path still had 758 BF16 mismatches, and the original mixer
test still failed its exact-state criterion. This does not isolate the four
remaining errors or establish bit-exact emulation: CUDA compiler contraction,
GPU floating-point behavior, and unverified extension source provenance remain
possible differences. The CPU replay is source-ordered, not a confirmed binary
instruction-level replay. No production path or threshold was changed.

A follow-up separate `had_r_128` FP32 capture identified a one-ULP error in
the test-only replay's Hadamard scale: the short Rust decimal `0.08838835`
encoded `0x3db504f4`, while upstream's `0.088388347648f` encodes
`0x3db504f3`. Correcting the test-only constant made all 2,048 input
Hadamard values bit-identical to the separate upstream kernel and all 8,192
standalone QKV FP32 outputs bit-identical to the frozen upstream reference for
this row. The separate Hadamard capture itself was repeatable (SHA-256
`70a5f3f7a84877123baac6d173deac8e0405e82c15e37689360498cb5b5b3209`);
it is not a capture of GEMV shared memory. Substituting the corrected test-only
QKV replay into the first-row mixer gave zero BF16 convolution-state bit
mismatches, recurrent max absolute error `0.000122070` and output max absolute
error `0.000517130`, with zero violations of the predeclared numeric bounds.
The original CPU path remains unchanged and still fails. A subsequent
predeclared independent replay of all ten captured pre-states passed with zero
BF16 convolution mismatches and zero recurrent/output bound violations; the
worst absolute errors were 0.000122070 recurrent and 0.000517130 output.
The captured upstream states were continuous within each history. In the
separate carried-state test, both five-token histories passed the same bounds
and exact BF16 conv-state criterion; snapshot/restore after step one
reproduced all eight branch outputs and every corresponding Rust convolution
and recurrent snapshot bitwise.
This covers fixed-input layer continuation only, not prefill or full-model
continuation. These results do not approve a decoder or backend.

The debug replay used `EXLLAMA_QWEN4_GDN_SUBSET=/tmp/qwen4-gdn-subset`,
`EXLLAMA_QWEN4_GDN_FIXTURE=/tmp/qwen4-gdn-subset/gdn-mixer-0.json`,
`EXLLAMA_QWEN4_GDN_PROJECTION=/tmp/qwen4-gdn-subset/gdn-projection-0.json`,
`EXLLAMA_QWEN4_GDN_AFFINE_PROBE=1`, and `EXLLAMA_QWEN4_GDN_FP32_PROBE=1`
with `cargo test --locked qwen4_real_gdn_mixer_first_row -- --ignored --nocapture`.
