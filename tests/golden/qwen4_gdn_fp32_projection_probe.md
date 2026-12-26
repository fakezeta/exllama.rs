# Qwen4 FP32 GEMV CPU projection diagnostic (predeclared)

Before comparison, replay only the first captured layer-0 QKV projection with its exact FP16 input and packed mul1 K=5 weights. The frozen standalone reference is `/tmp/qwen4-gdn-subset/gdn-projection-0.json`, SHA-256 `6306d7286245b32eea4da4680efcf5ded63a812816a1405e496d37a473477d0e`; the mixer fixture SHA-256 is `fbe3712a1d3e5419809918dcca23571103351e647568f221769db20c0d70a886`. A process-scoped CUDA profiler trace, SHA-256 `a2ab0b5714343e9a4458c8f09e2e07952737d869392fcc8f028b3479b1021e4d`, captured `exl3_gemv_fp32_kernel<5,true>` with grid 128 and block 128. Its FP32 output exactly matched the frozen unprofiled vector. With 8192 outputs, this establishes 64 column blocks and two K slices for that profiled standalone call. Each slice covers eight 128-element input chunks (1024 elements). The extension hash is `c231080685ca439a93c35bc4ce2f8996ce43ccf21450534f9aa7d743fe2b7def`, but source-to-binary provenance is not independently established.

Replay the pinned CUDA source's FP32 input and output Hadamard ordering, per-warp slice activation sums, four FMA streams per output, lane XOR reductions, affine FMA, and ascending slice-partial sum. Compare every finite FP32 output to the frozen vector, reporting max absolute and RMS error and exact BF16-rounded mismatch count. Exact FP32 bits and BF16 agreement are the diagnostic target; report any failure, never relax the existing mixer thresholds or change production math. The mixer test remains fail-closed on its original criteria. This is a one-row standalone attribution probe, not proof of fused-intermediate, other shapes, general device behavior, or production parity. CPU floating-point implementation and unverified extension provenance remain limitations.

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

The debug replay used `EXLLAMA_QWEN4_GDN_SUBSET=/tmp/qwen4-gdn-subset`,
`EXLLAMA_QWEN4_GDN_FIXTURE=/tmp/qwen4-gdn-subset/gdn-mixer-0.json`,
`EXLLAMA_QWEN4_GDN_PROJECTION=/tmp/qwen4-gdn-subset/gdn-projection-0.json`,
`EXLLAMA_QWEN4_GDN_AFFINE_PROBE=1`, and `EXLLAMA_QWEN4_GDN_FP32_PROBE=1`
with `cargo test --locked qwen4_real_gdn_mixer_first_row -- --ignored --nocapture`.
