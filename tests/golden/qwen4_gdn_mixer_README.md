# Qwen4 layer-0 GatedDeltaNet decode diagnostic (predeclared)

Before capture or comparison, use the actual pinned ExLlamaV3 revision
`01194eba7a506a160ec9e05c8e172f2361a0b519` and the real Qwen4 MoE checkpoint,
with cache registered before model load. Use both fixed histories from
`qwen4_upstream_moe_block.py`, three-token upstream prefill and each following
single-token decode. Capture the target mixer's real input and output and the
layer-specific selected convolution slot and live recurrent row immediately
before and after each call, including exact storage bits, dtypes, shapes, pool
geometry, slot, parity and position. Verify slot tensors and layer ownership
against the actual upstream call; abort instead of inferring a missing state.
The large fixture is an opt-in host artifact, not a checked-in golden file.

For a future matched replay, provisional elementwise criteria, fixed before
capture: finite input, output and state; exact input bits, geometry, dtypes,
slots and parity; exact BF16 convolution state bits; output absolute error at
most `0.01 + 0.02 * abs(reference)`; recurrent-state absolute error at most
`0.001 + 0.01 * abs(reference)`. Compare each step's pre- and post-state and
output, and separately require exact post-to-next-pre state continuity within
each history. These are screening bounds, not established error budgets; a
failure is not waived by changing them after capture.

This diagnostic covers only the captured checkpoint, histories, layer,
single-token non-speculative mode, device and dtype. It does not qualify
prefill, other shapes, batching, tensor parallelism, speculative decoding,
other checkpoints or full decoder/logit parity, and makes no production parity
claim. Source checks cover only the listed Python files; hashing the extension
and recording shard sizes do not prove their provenance or checkpoint contents.
A future approval needs the wider pinned-upstream fixture matrix and checkpoint
identity required by the improvement plan.

Run only in an explicitly selected upstream CUDA environment:

```sh
EXLLAMA_UPSTREAM_ROOT=/path/to/pinned-exllamav3 python tests/qwen4_upstream_gdn_mixer.py CHECKPOINT OUTPUT_JSON
```

Arrays are contiguous, little-endian raw storage bytes encoded as hexadecimal;
shapes and PyTorch dtypes accompany each array, preserving BF16 and FP16 bits.
The output path must not exist. The script does not change model computation
or force a particular upstream path.

Two captures on the RTX 5060 Ti completed with 10 rows and exact
within-history state continuity. The 44,820,773-byte host artifacts
`C:\\Users\\fakez\\exllama-ab\\qwen4-moe-diagnostic\\gdn-mixer-{0,1}.json`
were byte-identical (SHA-256
`fbe3712a1d3e5419809918dcca23571103351e647568f221769db20c0d70a886`).
The generator SHA-256 was
`97c56f216abde629c22cb0795aabc960f9e4da8364f39709cadc7908789b290a`.
The model shards and ngram sidecar were independently re-hashed against the
pilot checkpoint after capture. The actual loaded extension was hashed but
its source-to-binary provenance was not independently verified. No Rust
full-mixer replay exists yet; these captures are a baseline, not a pass.

For a CPU diagnostic without copying the entire checkpoint,
[`../qwen4_extract_gdn_layer0.py`](../qwen4_extract_gdn_layer0.py) verifies the
pinned config and full model shard hashes, then extracts only the layer-0 GDN
tensors into a new safetensors file. Each payload is copied and independently
re-read for byte equality; weights are not requantized. The resulting file is
not a full model and must not be used to claim full-checkpoint loader or
runtime parity. One such extract has SHA-256
`46cc451738b0c47d810dcf08708a6d4d7023d5099029ce5000f35d67d7ab6edb`.
The script requires an existing empty output directory.

## Projection attribution probe (predeclared)

To investigate, without changing the exact-state gate, use the captured first
row's FP16 input and original QKV tensor payload with pinned upstream
`exl3_gemm` as a standalone QKV projection, and record its FP32 output. Compare its BF16-rounded values with the newest
sample in the actual fused mixer's captured post-convolution state, and with
the Rust packed projection. Report exact BF16 mismatch counts and numerical
maximum differences. The standalone projection may use a different upstream
kernel or reduction order from the fused mixer; it is an attribution probe,
not an upstream fused-intermediate capture or a production approval.

Two runs on RTX 5060 Ti produced identical outputs (SHA-256
`6306d7286245b32eea4da4680efcf5ded63a812816a1405e496d37a473477d0e`).
The standalone projection's BF16-rounded output matched the fused state for
all 8,192 new samples. The native packed CPU projection differed from that
reference on 758 BF16 values (FP32 max absolute error 0.001110077, RMS
0.000225347), accounting for the 758 new-state bit mismatches for this first
row. The numerical cause and the remaining nine rows are unassessed. The
optional projection comparison is enabled with
`EXLLAMA_QWEN4_GDN_PROJECTION` in the first-row Rust diagnostic; it does not
change its fail-closed exact-state rule. Optionally add
`EXLLAMA_QWEN4_GDN_AFFINE_PROBE=1` to isolate the FP16-codebook rounding
factor while retaining CPU tile-reduction order. This test-only alternative
reduced the same row's standalone-reference mismatches to 5/8,192 (max FP32
error 0.000003815, RMS 0.000000588); it is not an upstream kernel port or a
production path. The default mixer diagnostic still fails its exact-state
criterion. Control settings, hashes and limits are in the
[improvement plan](../../IMPROVEMENT_PLAN.md#architecture-assessment-against-the-new-scope).
