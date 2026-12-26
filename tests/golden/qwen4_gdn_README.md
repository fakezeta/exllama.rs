# Staged Qwen4 GDN synthetic fixtures

The handwritten cases and the CUDA screen criteria were declared before their
respective implementations/captures. These fixtures are not a full decoder
or checkpoint parity claim. Mapping: pinned ExLlamaV3
`01194eba7a506a160ec9e05c8e172f2361a0b519`, `architecture/qwen4_exp.py`,
`modules/gated_delta_net.py` (GDNLayerState) and
`modules/gated_delta_net_fn/gated_delta_rule.py` (reference recurrence); CUDA
`exllamav3_ext/gdn.cu` normalizes q/k with epsilon 1e-6. Qwen3.5's local scalar
recurrence is a regression reference, not the oracle.

The recurrence fixture inputs are already post-convolution q/k/v and gates; those fixtures do not test projections, convolution, gate formation, output BF16 cast, norm or decoder. Single-token f32 scalar recurrence: normalize q and k using sqrt(sum squares + 1e-6), scale q by 1/sqrt(key dimension), decay state by exp(g), subtract the decayed state times k from v, update with beta*k*delta, and read updated state with q. Value head h uses key head floor(h / (value_heads/key_heads)). State is [value head, key dimension, value dimension].

Handwritten fixture: key heads 2, value heads 4, key/value dimensions 1, kernel 3, initial state [2,4,8,16], q=[1,1], k=[0,1], v=[10,20,30,40], g=[0,0,0,0], beta=[1,1,1,1]. Expected updated state approximately [2,4,29.999978,39.999976] and output [1.999999,3.999998,29.999963,39.999956], absolute tolerance 0.0001, relative tolerance 0. These values follow directly from the stated scalar equations, not Rust output. Zero input q and beta=0 with nonzero state and g=0 must leave state unchanged and return zero exactly. A second 2-by-2 state fixture starts at [2,4,6,8], with q=[1,0], k=[0,0], v=[0,0], beta=0 and g=ln(0.5): expected state [1,2,3,4], output approximately [0.70710643,1.41421286], absolute tolerance 0.00001.

Geometry fixture: qkv channels = 2*key_heads*key_dim + value_heads*value_dim; convolution storage is BF16 bit patterns, shape [slots, channels, kernel+history]; recurrent storage shape [2*slots, value_heads, key_dim, value_dim], with f32 or f16 storage dtype upstream. This bounded test implementation emulates either state dtype and rejects nonzero speculative history; its FP16 values are kept in F32 memory after each FP16 round-trip, not a production compact allocation. Snapshot/restore copies the selected parity row and kernel-wide convolution slice, with geometry and dtype validation; reset clears both parity rows and the slot's convolution state. Check dimensions, overflow, indices, invalid lengths, state isolation and failed restore atomicity exactly. Speculative replay, multi-token pass rounding, and device execution are unsupported.

## Pinned CUDA recurrence screen (predeclared)

Before capturing or comparing, use the actual pinned upstream
`cuda_recurrent_gated_delta_rule` for two sequential single-token calls with
one key head, two value heads, key dimension 32, value dimension 16, BF16
post-convolution Q/K/V and beta, FP32 log-decay and nonzero FP32 initial
state. All generated inputs use exact binary fractions. Record the full input,
output BF16 values, and recurrent state after each call, upstream source and
extension digests, device and dtype. Compare a native scalar Rust replay on
exactly those inputs. For every recurrent value require absolute error
`<= 0.0001 + 0.0001 * abs(reference)`; for every uncast F32 output compared
against the upstream BF16 output require `<= 0.003 + 0.01 * abs(reference)`.
Require finite values and exact lengths. Check continuation from a saved
first-step state separately. The output bound includes the upstream BF16 output
rounding; it does not qualify BF16 convolution, the complete GDN mixer,
prefill, another backend, or a full decoder.

Captured twice in fresh processes on RTX 5060 Ti; both artifacts had SHA-256
`4c67913c97224a7faa645a4b4c4ccbc9133cd33068df2a3c88069846122e64a7`.
The checked-in `qwen4_gdn_cuda_recurrence.json` is that artifact. Generator:
[`../qwen4_upstream_gdn_fixture.py`](../qwen4_upstream_gdn_fixture.py),
SHA-256 `f65a20cd45f70928cfd97d58278ea5a2ed68c7639d8203ce82f97c281c9a3741`.
The kernel source hash was checked against the pin; the extension was hashed,
not rebuilt or independently source-verified. The local Rust scalar replay
passed: maximum output error 0.000166025, maximum state error 0.000000015, and
snapshot/restore reproduced its own continuation exactly.

## Pinned FP16-state CUDA recurrence screen (predeclared)

Before capture or comparison, repeat the two-step recurrence screen's same
geometry and exact-binary-fraction inputs with upstream FP16 recurrent storage.
The state is rounded once per single-token call. Require each native scalar
stored state value to satisfy `abs(actual - reference) <= 0.0001 + 0.001 *
abs(reference)` and each uncast output compared with upstream BF16 to satisfy
`abs(actual - reference) <= 0.003 + 0.01 * abs(reference)`. Require finite
values, exact lengths and exact native snapshot/restore continuation. This is
a component screen only, not a mixer, prefill, speculative or decoder gate.

Two fresh upstream CUDA captures were byte-identical (fixture SHA-256
`e43989ab306652e1d8326710a31c99eeb792b0bcd5bcc131e322da47cbd2b5cf`).
The generator [`../qwen4_upstream_gdn_f16_fixture.py`](../qwen4_upstream_gdn_f16_fixture.py)
SHA-256 was `a1daea4937bd4c7727d7c3acc47324517e922b02daa241f40ca555b6d1101add`.
The Rust replay passed with maximum output error 0.000166301 and state error
0.000000238; its snapshot/restore continuation was exact. As with the FP32
screen, the captured extension hash is recorded but not independently tied
to the checked source build.

## Pinned CUDA convolution screen (predeclared)

Before capture or comparison, screen upstream's actual single-token
`cuda_causal_conv1d_update` on two successive calls: 96 channels, kernel
width 4, BF16 input, state, weights and bias, with nonzero initial state and
SiLU enabled. Deterministic inputs are exact binary fractions. Record complete
inputs, outputs and state after each call, source and binary digests, device
and dtypes. Require exact BF16 state bits and finite BF16 outputs satisfying
`abs(actual - reference) <= 0.004 + 0.01 * abs(reference)` elementwise; that
bound accommodates CUDA fast exponential and the final BF16 rounding. Verify
separately that reset clears the state and snapshot/restore reproduces
continuation. This does not qualify multi-token/chunked prefill, speculative
history, the complete GDN mixer, any other geometry, or a full decoder.

Two fresh-process captures on RTX 5060 Ti were byte-identical (SHA-256
`5d6b3cad827e64f789342e7ea715a45033dbd7e1e56efaa5383476a70c064297`);
`qwen4_gdn_cuda_conv.json` is that artifact. Generator:
[`../qwen4_upstream_gdn_conv_fixture.py`](../qwen4_upstream_gdn_conv_fixture.py),
SHA-256 `3e8ebf1cfa26abac2e20a97e3296cb6ea0c391c055c1ea64888d2fb1fd57e4cb`.
The Rust replay matched every output and state value exactly on these two
steps and its snapshot/restore continuation was exact. As above, the upstream
source subset was verified and the extension hash recorded, but binary build
provenance was not independently verified.
