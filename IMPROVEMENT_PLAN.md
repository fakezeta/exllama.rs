# Improvement Plan — exllama.rs

exllama.rs is a native Rust implementation of upstream ExLlamaV3 inference in
progress. The shipped server supports dense Qwen3.5 EXL3 checkpoints today.
CPU is the default build; CUDA is opt-in. Pinned upstream is the reference for
compatibility, behavior, and performance, not a dependency.
This document owns priorities, acceptance criteria, and benchmark evidence.
See the [README](README.md) for usage, [testing guide](docs/testing.md) for
validation, [architecture guide](docs/architecture.md) for internals, and
[release notes](docs/archive/release-notes.md) for what shipped.

## Project scope

The goal is upstream inference compatibility, not just a Qwen3.5 server or
kernel-by-kernel optimization. Port upstream checkpoint formats and model
families, tokenizer and multimodal inputs, generation and sampling, and
inference runtime capabilities such as cache management, grouped execution,
graph replay and speculative decoding as applicable. Preserve original EXL3
weights and the OpenAI-compatible server; keep HTTP and service policy separate
from the Rust inference core. This does not require mirroring the Python API,
copying the upstream module layout, or promising parity on every device.

Python, PyTorch, and Triton must not be required for builds, default tests,
binary packaging, or execution of the inference products. Use native GPU code
and native toolchains or checked-in vetted artifacts. Inventory existing
Triton-generated artifacts, provide a native replacement or regeneration
route as they are revisited, and do not make a generator a product build step.
Keep upstream oracle runs optional and isolated; replay stored reference
fixtures in Rust where practical. Existing developer and repository automation
scripts are separate from the inference product. For example, GitHub release
publication currently uses a Python retention script after archive creation;
that is not a binary build or runtime dependency. Audit these boundaries as
part of the first milestone.

### Approval gate: parity with pinned upstream

For new ports, upstream updates, and promotion of experimental paths, pinned
ExLlamaV3 is the approval oracle for the model/layout, feature, and backend
combination being claimed. The previous Rust implementation is a regression
control, not a substitute for upstream parity and not an independent bitwise
requirement when upstream behaves differently. Performance cannot waive parity.
Historical release decisions remain recorded; they do not establish parity or
change existing defaults retroactively.

Define the fixture matrix and pass criteria before evaluating the candidate:
match checkpoint hashes, inputs, backend/device, precision, and generation
settings; record intentional backend differences instead of calling mismatched
runs parity. Require exact agreement for discrete behavior (e.g. tokenization,
routing or cache indices where applicable, deterministic output IDs on parity
fixtures). For floating-point outputs and state, require predeclared absolute
and relative bounds where bitwise matching is not the upstream contract. Use
fixed-history logits and continuation/state tests as well as end-to-end
outputs. For sampling, compare sampler semantics and token decisions with
controlled draws where applicable; identical seed integers alone do not match
RNG streams. If a criterion fails, keep the path unapproved and document the
failure. Do not waive it after the run by relabeling differences as rounding.
Run Rust regression tests separately and document any deliberate compatibility
changes. A backend or feature combination without evidence stays unvalidated.

The experimental 2B MCG head GEMM is not approved by this gate: existing
upstream probes cover only a few activations, and the sampled divergence
replay compared against the prior Rust path, not upstream. Re-evaluate only
with matched upstream evidence and predeclared criteria, not timing alone.

### Maintainability gate: make upstream changes easy to carry

Keep a versioned upstream-to-Rust map keyed by architecture ID, upstream module
or kernel, and local implementation and fixtures. Follow upstream's component
boundaries and terminology where useful, and record divergences, provenance,
and local patches near the port. Factor checkpoint loading, packed projections,
attention and state primitives into shared components only where real ports
prove the seam. A new architecture should normally add its model module,
registration, and fixtures without changing HTTP or scheduling; common changes
should update the shared component once, not patch each port separately.

Exercise this workflow with one independent upstream fix and the Qwen4 MoE
pilot. The exit evidence is a reviewable upstream diff and local touch list,
replays using shared parity tooling, and a documented pin-update and rollback
procedure. If either exercise needs broad unrelated edits or one-off test
infrastructure, fix the specific boundary before scaling the porting program.

### First milestone: versioned compatibility matrix

**Matrix v1.** Upstream oracle: ExLlamaV3
[`01194eba7a506a160ec9e05c8e172f2361a0b519`][exl3-oracle]. Rust evidence
baseline: `124018d` and the v0.22.0 CUDA artifacts cited below. This is a
starter matrix, not an inventory of everything upstream supports. A shipped
row describes availability; only the evidence column describes parity.

| Exact architecture ID | Checkpoint / path | Status | Evidence and limits |
| --- | --- | --- | --- |
| `Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM` | Dense Qwen3.5, CPU eager | Shipped | `decoder_baseline_contract` exercises synthetic hybrid prefill, decode and continuation. Real-checkpoint upstream CPU parity was not assessed here. The tokenizer has independent fixtures. |
| `Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM` | Dense Qwen3.5, packed CUDA eager; 2B MCG and mixed-bitrate 27B | Shipped | Matched direct-decode probes on RTX 5060 Ti: 2B predicted IDs matched on the tested fixed history, logits differed; 27B predicted IDs differed. The real measurements qualify those checkpoints/settings only, not both loader IDs independently or every mode. See the [decode evidence](#upstream-aligned-qwen35-decode-benchmark-driven-port-plan). |
| `Qwen4MoeForConditionalGeneration` | Qwen4 35B A3B EXL3-v2 16GB, checkpoint revision `6866645ee44b889c9a417d84dd586057f53d7ca3`; upstream CUDA, Rust packed CPU | Experimental decoder, production dispatch disabled; CPU ceiling recorded | Real-checkpoint teacher-forced replay matches 5/5 argmaxes but still fails the declared logit bound: **277 violations (35 / 61 / 5 / 121 / 55)** with the promoted default (FP32 GEMV qkv+z + scalar decode mix). Every remaining precision-staging suspect was measured and rejected; see the diagnostic below. Synthetic forward is not a parity gate. |
| `Qwen4MoeForConditionalGeneration` | Same checkpoint; batching, graphs, MTP and vision decoder integration | Deferred | Outside the first eager slice. Qwen-family vision tower support alone does not qualify this decoder. |

**Source map v1** (paths in the upstream column are relative to the oracle
revision; kernel imports retain their own [source pins](third_party/exllamav3/README.md)).

| Component | Pinned upstream | Rust entry point and fixtures |
| --- | --- | --- |
| Dense Qwen3.5 model and layer assembly | `exllamav3/architecture/qwen3_5.py`: `Qwen3_5BaseModel` | [`Qwen35`](src/model/qwen35.rs), [`GpuRunner`](src/gpu.rs), and [`model::load_with_kv`](src/model/mod.rs); `decoder_baseline_contract`, `cuda_real_eager_decoder_baseline`, and `cuda_matched_decode_benchmark` with [`qwen35_upstream_decode_bench.py`](tests/qwen35_upstream_decode_bench.py). |
| Qwen4 MoE model and layer assembly | `exllamav3/architecture/qwen4_exp.py`: `Qwen4ExpModel`, `build_qwen4_block` | [`qwen4.rs`](src/model/qwen4.rs) implements the test-only CPU eager assembly (streams, PLE, attention, MoE, final mixer). The real-checkpoint replay against [`qwen4_upstream_oracle.py`](tests/qwen4_upstream_oracle.py) fails the logit gate. |
| Qwen4 routed and shared experts | `build_qwen4_block` → upstream `BlockSparseMLP` and its shared expert path | The test-only decoder uses [`exl3.rs`](src/exl3.rs) packed primitives. Separate-component diagnostic replay and actual fused routing-buffer captures exist; fused per-slot expert/shared intermediates and integrated parity remain open. See the [diagnostic results](#architecture-assessment-against-the-new-scope). |
| Qwen4 PLE and residual mixing | `Qwen4ExpModel` → upstream `PLELayer` and `GatedResidual` | [`qwen4_ngram.rs`](src/model/qwen4_ngram.rs), [`exl3.rs`](src/exl3.rs) `NgramTable`, and [`qwen4_hyper.rs`](src/model/qwen4_hyper.rs) are wired into [`qwen4.rs`](src/model/qwen4.rs) (PLE state, dilated conv, gated-residual sites). Small references in [`tests/golden/`](tests/golden/) and `qwen4_real_ngram_lookup_matches_upstream`; integrated real-weight PLE parity is still open. |
| Qwen4 attention and recurrence | `build_qwen4_block` → `Attention` with `QSAIndexer` or `GatedDeltaNet` | [`qwen4_gdn.rs`](src/model/qwen4_gdn.rs) state/recurrence and [`qwen4_qsa.rs`](src/model/qwen4_qsa.rs) scoring/selection are wired into [`qwen4.rs`](src/model/qwen4.rs): GDN mixer with BF16 conv state and FP16 recurrent state, QSA raw/pooled planes with dense-to-sparse threshold. Real-checkpoint mixer and sparse-attention parity gates remain open. |

**Qwen4 real-checkpoint diagnostic (2026-12-27).** The host CUDA capture used
`tests/qwen4_upstream_oracle.py`, SHA-256
`fd1dd2c1ec26083a427966e070cbf96b2e4e0cd3c70aa01cae296e2844d4018`,
config SHA-256 `afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02`,
and produced fixture SHA-256
`8e4d77b4646da9c57b633f46be8a34f1ace0cd5e046747bc40acfa78a49776a7`.
The host upstream source directory is named for pin
`01194eba7a506a160ec9e05c8e172f2361a0b519` but has no Git metadata; source
identity and extension build provenance are not independently verified. The
loaded extension SHA-256 was
`da90074701037d20973391f1d89ae314e3ea25ff2004d02dbb7f13b7a5023e36`.
The packed CPU replay prefilled `[9419,11,1814]`, then teacher-forced
`[0,198,64,65,66]`; recurrent storage was FP16. The predeclared logit gate was
`abs(error) <= 0.01 + 0.02*abs(reference)`, plus exact argmax. Results by
position 3–7 (Rust/upstream argmax, max absolute error, violating logits):
`198/198, 4.494596, 241493`; `40/1919, 4.941631, 238942`;
`13/283, 4.406951, 235923`; `5834/40183, 7.525794, 241161`;
`727/727, 7.187126, 242410` (248,320 logits per row). This is a failure,
not full upstream parity, and it does not isolate a cause. The preceding
FP16-cache load exhausted host memory; packed loading succeeded. The fixture
and run log are host-local under `C:\\Users\\fakez\\exllama-ab\\qwen4-oracle`
and `C:\\Users\\fakez\\exllama-ab\\qwen4-parity.log` respectively.

A subsequent experimental CPU replay corrected PLE current-token n-gram
selection, convolution coefficient order and embedding rounding, shared
per-head norm weights, hyperconnection FP16 boundaries, and two GDN storage
conversions. With the same oracle and unchanged logit gate, argmaxes matched
at all five positions, but the per-row logit violations were 21,025, 74,569,
93,897, 6,968, and 137,244, with maximum absolute errors 0.084092, 0.160722,
0.214194, 0.055773, and 0.479903. The gate **still fails**. A separately
predeclared layer-stream screening trace passed the upstream trace-on/off
logit control and Rust trace-on/off bitwise logit control; position 3 first
exceeded its screening bound at layer 18 (one stream value). Maximum stream
error grew from 0.000303 at layer 0 to 0.004700 at layer 13 and 0.013176 at
layer 18. These comparisons accumulate prior differences and do not locate
an individual operation. Upstream trace SHA-256
`4526e25efb1031d4e0b519ce2e7dfcc10adabce1278761dba769fe19066a9bc9`;
Rust trace SHA-256
`9df9867310564fefa6ed63c36cd23b6e373b232795dae0b705aff2ef5a36a60d`.
The upstream capture verified four source-file hashes, not the whole source or
extension provenance. Details and criteria: [`qwen4_layer_trace_README.md`](tests/golden/qwen4_layer_trace_README.md).

An optional follow-up captured actual `run_bszN_routed` output buffers from
all decode layers, with upstream trace-on/off logits bitwise identical and
Rust trace-on/off logits bitwise identical. The earliest ordered expert-ID
mismatch was position 3, layer 22 (the same selected set, with two entries
swapped). The earliest selected-set mismatch was position 4, layer 24;
ordered-ID mismatch counts across positions 3–7 were 3, 7, 7, 4, 14 and
set mismatch counts were 0, 2, 2, 0, 6. These are carried-history observations,
not comparisons on identical isolated router inputs. Upstream router trace
SHA-256 `5b103b0a7b1c5e56aedd4628b3a64a0c5a7db6aaa3e20504d33d57705dabf129`;
Rust router trace SHA-256
`96357c2fdda61b3742f48fa2de4a00974edf8f709fb7c7cba5ef2b04cb49831d`.
The earlier `routing_fn` interception captured no calls because this workload
uses the fused route; it was rejected, not treated as an oracle.

A separate test-only `EXLLAMA_QWEN4_GDN_FP32_QKV=1` replay applied the
fixture-specific K=5, two-slice QKV projection to all compatible GDN layers.
Against the same upstream oracle it matched all five argmaxes but had
19,927, 89,302, 97,107, 7,760 and 174,654 logit-bound violations, with maximum
absolute errors 0.078791, 0.186881, 0.212133, 0.055113 and 0.560655. This is
not an improvement of the full gate and does not establish that the profiled
layer-0 kernel or its reduction order applies to other layers or prefill.
The replay remains diagnostic-only; normal packed QKV is unchanged.

A traced actual batched prefill (exact trace-on/off subsequent decode logits)
showed that position 1 first exceeds the same stream screening bound after
layer 12: 1,107 of 8,192 stream elements, max absolute error 0.115100384;
layer 11 max error was 0.001015246 with zero violations. The capture omits
the upstream terminal partial prefill block 39. Upstream prefill trace
SHA-256 `835776e68f8d2d31c2b98ef5698e335dcc8d8c0f936538907a41dcd2c8627767`,
Rust trace `4414c58f10caa86bd99cc6facb76c13a3a63c64bebd630bb22ef1de99133d89d`;
Rust's trace-on/off decode logits matched bitwise. At layer 12, actual GDN
input/output and MoE input passed their stage screens; MoE output failed with
898 of 6,144 elements beyond the declared bound and max error 0.0748576522.
The fused router selected expert 190 upstream versus 83 in Rust for prefill
position 1; other slots/order also differed. On all four **exact upstream**
router inputs, an independent Rust matrix/routing screen matched the ordered
expert IDs and the previously declared numeric bounds; position 1's upstream
cutoff margin was 0.000950813, and worst score error across rows was 0.000012398.
This indicates the integrated selection is sensitive to preceding numerical
input differences; it does not isolate those differences or validate fused
expert outputs. Layer-12 upstream routed stage trace SHA-256
`d3688e4beb6577ca2dc90706b45f11cf97f640dd15e151599cf95e95863ca4d6`;
Rust `09f11b35485baffee2aba71e2e7a4e1c4b1ad99f66329544c88650608ab7739a`.
The source-identity and extension-provenance limitations above still apply.

A subsequent exploratory change rounded the hyperconnection `(1 + norm)`
table to FP16, as in the upstream fused path, but retained the scalar reference
reduction order. It did not pass the gate: logit violations rose from 333,703
to 391,917 across the five rows, and layer-12 prefill MoE output still failed.
The change was reverted; it did not reproduce the fused implementation and
its result does not invalidate upstream's actual weight conversion.

A same-stream layer-12 hyperconnection capture (SHA-256
`a6b0a45fbc363f6179921dd7bbcd489f682963087e255716b8aa880969fe7d88`)
passed the trace-on/off logit control. On these exact inputs, the scalar
reference had 717/693/686 FP16 bit mismatches for the three prefill rows and
153 for decode (2,048 elements each); rounding just the norm table gave
681/672/652 for prefill and 2 for decode. The pinned small-row CUDA mixer
selects a distinct MMA path at three rows on Blackwell. Its FP16 normalized
stream and FP16 low-rank SiLU staging, modeled with scalar dot products,
reduced prefill mismatches to 4/10/10 and did not hit the exact diagnostic
target (all variants passed the numeric bound). That staging is not the
single-row decode contract. The experimental `EXLLAMA_QWEN4_HYPER_MMA_STAGING=1`
path applies the precision boundaries only to 3–8-row chunks; it does not
emulate NVIDIA accumulation or approve any dispatch. On the fixed-history
replay this variant still matched 5/5 argmaxes but had 368,086 logit-bound
violations (baseline 333,703). The layer-12 stage trace still selected the
wrong expert set at prefill position 1 and had 895 MoE output violations
(baseline 898). Do not promote the variant.

On the exact captured upstream layer-12 MoE inputs, Rust's packed decoder
MoE passed its combined-output bound on all four rows (worst absolute/RMS
errors 0.000381522/0.000106601), with ordered IDs and routing weights passing.
Fixture SHA-256 `a82acc65b87c11079309855fe26a500768112fd1eca3f6f2632c65e811ebda69`.
Replaying the **whole layer-12 stage sequence** from the three upstream
layer-11 stream stacks, with Rust's own carried GDN state and without forcing
any router inputs or IDs, also passed the stage and ordered-ID screens in
both scalar and MMA-staging variants. For prefill position 1, the baseline
MoE max error dropped from about 0.07486 in the integrated trace to
0.000089169 with the upstream entry streams. This localizes an essential
contribution to the observed fork to drift carried in from earlier blocks;
it does not identify which earlier operation accounts for that drift or
establish exact GDN state parity. Next isolate the prefill inputs and
recurrent/attention storage boundaries before layer 12, rather than tuning
router tolerances or forcing upstream expert IDs in the decoder.

A later source audit compared every Git-tracked file under `exllamav3/`
from the clean local pinned checkout with the host's revision directory:
699/699 raw SHA-256 matches and no extra source files of the scanned code
types. The audit manifest SHA-256 was
`7463b16ef151224a327a0b456be7a7ce8ea36d5ceb2722abf981486d7b966fe2`.
This verifies the directory's scanned contents at audit time, not that the
loaded extension binary was built from them.

A follow-up changed the Rust GDN recurrent store cadence to once per
`advance` pass (FP32 across tokens, with one FP16 store at the end), matching
pinned `gdn.cu::state_st`, and rounded head output through FP16 before
returning it to the caller. It also skipped the unused combine-less mixer on
no-logits rows. The packed CPU history and CUDA oracle were unchanged. This
intermediate build matched all five argmaxes, with logit-bound violations
`279, 162, 57, 87, 211` (796 total vs. the previous 333,703) and row maximum
absolute errors `0.023438, 0.023926, 0.019531, 0.019531, 0.031250`. It still
failed the unchanged bound. This run measures the changes together; it does
not isolate their effects. The log is `qwen4-state-head.log` in the host
`exllama-ab` directory. A model-free test distinguishes a single end-of-pass
round from rounding each token and checks the unrounded output against the
FP32-state reference.

The follow-up Rust precision candidates stage eager attention in FP16,
model the pinned short-row PLE reduction and convolution order, and move
packed routed-expert rounding after the down-input Hadamard. Matched runs
on the unchanged five-row oracle, all with 5/5 argmaxes, measured:

| Rust staged variant | Logit-bound violations (positions 3–7) | Total |
| --- | --- | ---: |
| State/head baseline, rerun | 279 / 162 / 57 / 87 / 211 | 796 |
| Dense eager attention only | 1,891 / 202 / 17 / 124 / 166 | 2,400 |
| Short-row PLE only | 21,021 / 73,720 / 95,719 / 6,952 / 174,501 | 371,913 |
| Packed routed MoE only | 108,000 / 82,723 / 97,140 / 14,005 / 69,153 | 371,021 |
| All three together | 53,328 / 89,406 / 98,115 / 7,916 / 137,696 | 386,461 |

The three staging candidates remain opt-in in the test-only decoder
(`EXLLAMA_QWEN4_CPU_STAGING=attention|ple|moe|all`). They model arithmetic
boundaries, not the CUDA projection and reduction kernels. The combined
run still selected a different expert set at layer 12, prefill position 1
(897 MoE output violations, with a bitwise Rust trace-on/off control). The
new sparse QSA staging and cutoff compaction have model-free tests only;
the short history cannot exercise them. CUDA attention dispatch attribution
was attempted again but the host had insufficient free VRAM; the eager-gate
probe is not evidence that the cached fused gate uses that arithmetic.

Two additional GDN controls on the state/head baseline kept all five
argmaxes but failed the same logit bound. `EXLLAMA_QWEN4_GDN_FP32_QKV=1`
resulted in 183,805 violations (167 / 82,748 / 88,786 / 6,937 / 5,167).
`EXLLAMA_QWEN4_GDN_SCAN128=1` models the four K-slices, normalization
reduction, decay and scaling order of pinned `gdn.cu::scan_body_128` without
emulating CUDA's `rsqrtf` or fast exp. It resulted in 2,472 violations
(2,048 / 236 / 63 / 40 / 85). Neither replaces the baseline. With the
fixture-specific FP32 QKV replay supplying the projection, the scan128
variant did pass the earlier two-history layer-0 carried-state fixture:
zero exact BF16 convolution discrepancies, zero recurrent/output bound
violations, and eight bitwise Rust snapshot-branch replays. The worst
recurrent/output errors were 0.000122070 / 0.000517130. This uses captured
module inputs, and does not qualify the default packed projection or the
full model's recurrence.

The state/head baseline's downstream trace rerun reproduced all 796 logit
violations, with bitwise Rust trace-on/off logits. On the existing upstream
fused router capture, **all 200 decode layer/position pairs selected the
same expert set**, versus ten set mismatches before the store-cadence fix.
Eight pairs still differed in slot order (1/0/2/1/4 by position), so the
ordered-ID gate remains open. The first stream-bound failure per position
occurred at layers 26/26/29/26/25, versus layer 18 at position 3 before
the fix. Trace SHA-256
`272fc9c743a40f0bedc38b0633e56d622fa114dc968c51009bf5c873ab83b6d9`.
Do not infer prefill router parity from this decode-only comparison.

The eight ordered-ID mismatches are adjacent transpositions at
`(position, layer)` `(3,29)`, `(5,11)`, `(5,33)`, `(6,21)`, `(7,9)`,
`(7,22)`, `(7,29)`, and `(7,32)`. The layer trace now supports
`--router-detail` (upstream) and `EXLLAMA_QWEN4_ROUTER_DETAIL=1` (Rust)
to capture the FP16 router input and full FP32 router logits for every
decode row. A fresh Rust detail trace completed with the usual 796 logit
violations and bitwise trace-on/off logits; SHA-256
`8e79b961cd9bffaa6c68d360507614fb3e5ca235823a611951fe1fa363369f12`.
In that trace, every mismatched pair is a near tie: the Rust logit gaps
for the swapped adjacent experts are at most 0.00263, while the Rust
top-8 cutoff margins (8th minus 9th logit) are at least 0.00723. The
upstream detail capture then completed after `basalt.exe` was stopped;
its trace-on/off control was bitwise identical (max absolute error 0),
and SHA-256
`7be79ddebda44e3130c62eb0264df8d785d151e947041ed90fdfff01f88cbeb7`.
Comparison reproduces exactly the same eight ordered-ID mismatches and
zero expert-set differences. Router inputs are not exact: 1,755–1,917 of
2,048 FP16 values differ at the eight rows, with maximum absolute input
errors 0.00220–0.00781 and mean errors 0.00046–0.00139. All full router
logits nevertheless satisfy the diagnostic bound (worst absolute error
0.00495, zero violations). At every mismatched pair the upstream logit
difference is positive (0.00037–0.00222) while Rust's is negative
(−0.00263 to −0.00041); top-8 cutoff margins are positive on both sides
(upstream 0.00537–0.04923, Rust 0.00723–0.05142). The remaining
ordered-ID difference is therefore a near-tie sign flip driven by small
router-input/logit differences, not a cutoff selection error. Inspection
of pinned `routing.cu` confirms the tie rule is not the cause: Qwen4's
fused `run_bszN_routed` uses `routing_std` with FP32 scores, computed by
`routing_proj_f32` and selected by `routing_std_topk_kernel<float>` via
`warp_topk_shared`. That kernel orders strictly by FP32 logit and, for
exact ties, by lowest warp lane then lowest position in the lane. Rust
`route()` implements the same comparator. The eight captured pairs are
not exact ties in either trace, so their order follows each side's own
small FP32 logit differences; fixing tie handling alone would not change
them. The next attribution target is the FP16 router input and the
FP32 router projection reduction order (`routing_gemv_rows<float>`
upstream versus Rust `tensor::matmul_t`).

The router-input ULP differences are attributed to the hyperconnection mix
arithmetic, not to the final FP16 rounding (both sides round `mixed` once)
or to the norm stage alone: for decode `R = 1`, upstream uses the scalar
`gr_dots_decode_kernel`/`gr_finalize_decode_kernel` path (the MMA path
starts at `R >= 3` on Blackwell), whose FMA-chain/warp-reduction order,
`rmr`-in-combine placement, and `__expf` sigmoid differ from Rust's
sequential `tensor::dot` mix. Stage-capture tooling for this is in place:
`tests/qwen4_upstream_hyper_stage_trace.py` snapshots upstream `dots`,
`post`, and `mixed` (plus pre/post-fold streams and the deferred residual)
for the eight rows with a bitwise trace-on/off control, and
`qwen4_mlp_hyper_stage_screen` replays Rust norm/down/up stages separately
against them (`GatedResidual::mix_stages_default`, `combine_dots`,
`finalize_from_t`, `upstream_decode_stages`). The upstream capture completed with a bitwise trace-on/off control;
fixture `hyper-stage-trace-20261228.json` SHA-256
`8a215005ef5db8419eb88fd75b7b13aa81d5180a4b2703f5cd6b616b41294e11`.
The `qwen4_mlp_hyper_stage_screen` replay apportions the router-input
FP16 differences (162–322 of 2048 per row for the Rust default mix): the
norm stage is negligible (`rmr` relative error ≤ 8.4e-7), the down stage
contributes (fixing `t` alone halves mismatches), and the finalize stage
(up-dot FMA accumulation and weighted-sum order) accounts for most of the
residual — finalize from captured `dots` reproduces upstream `mixed`
within 0–2 FP16 mismatches, and the full upstream-form replay from
pre-mix streams recovers 97–99% (3–10 mismatches). Implementing that
arithmetic as `hyper_mix_decode` (FMA-chain dots, `rmr`-in-combine,
folded previous apply, FP16-rounded norm table) behind
`EXLLAMA_QWEN4_HYPER_DECODE`/`EXLLAMA_QWEN4_HYPER_FOLD` did **not**
transfer to the integrated gate: with fold, violations rose from the
legacy 796 to 437,333; without fold, position 3 improved (279→25) but
positions 4–5 blew up (163,705 total). The downstream trace localizes
the no-fold divergence to layer 24 at position 4 (streams within bound
through layer 23, then max_abs 0.057), the same late-layer accumulation
the legacy path shows at layers 25–29. The hyper mix is therefore not
the integrated bottleneck; QSA/MoE drift dominates once streams cross
the bound. The decode mix stays an opt-in diagnostic and the legacy
scalar mix remains the default until the full-attention/MoE drift is
attributed.

Attribution at layers 23–24 (position 4, legacy default): full-attention
internals (Q/K/V/gate, rope, FP16 cache, dispatch output, gate, o_proj)
are all within the standard bound and attention/MoE contract the inherited
input error (attn_input 0.0044 → attn_output 0.0020, moe_output 0.0011);
the upstream capture's eager intermediates are diagnostic only (disabling
BC changed logits by up to 0.023). GDN and MoE boundaries at layer 24 are
within bound for every decode position 3–7. No single sublayer is the
culprit: the 796 violations are cumulative stream drift, with the first
post-block stream-bound failure in the legacy path at layer 25/26.
Same-input replay at layer 26, position 4 (both `attn_hc` and `mlp_hc` sites)
shows the hyperconnection mix and apply are faithful: mix `post` max_abs
1.3e-5/2.6e-6 and `mixed` max_abs ~0.00095 (FP16-level, within bound);
apply reproduces the next site's pre-mix streams to 2.4e-7 and post-block
streams to 4.8e-7 given upstream inputs. The crossing is therefore
cumulative drift in the incoming streams, not a layer-26 defect. The 796
violations are diffuse across layers/components; closing the gate requires
global fidelity work (GDN/MoE/attention staging), not a single-layer fix.

Amplification profile (legacy default, all decode positions): full-attention
layers never amplify (RMS amp 1.00–1.17); GDN layers amplify ~1.05–1.25,
with layer 22 the worst (1.55–2.12) — but same-input replays at layers 22
and 26 show sublayers and hyperconnection mix/apply all contract or stay
faithful given upstream inputs. Error grows ~15%/layer from a small
injection, so the gap is the per-layer error rate, not a defective layer.
Phase 2 test: promoting the FP32-exact GEMV (with FP16 boundary staging)
to the default regressed the gate from 796 to 163,559 violations — the
two-slice reduction order is only approximately right beyond the captured
layer-0 input, and the legacy dequantized matmul is closer on average.
The FP32 GEMV stays opt-in. Closing the gate likely requires bit-faithful
kernel reduction-order emulation (GEMV slice/warp order from
`exl3_gemv_fp32.cuh`, not reverse-engineered from one fixture input) or
GPU parity work, not further precision staging.

Follow-up (2026-12-28): source inspection showed upstream decode does not
use the standalone single-matrix FP32 GEMV the layer-0 fixture validated;
`project_qkvz_sliced` runs qkv+z as one sliced multi-matrix `exl3_mgemm`
with half input and FP32 output, and `pick_ksplit_wave` resolves to
ksplit=2 for both kernels on this GPU. The replay was corrected to match
those boundary semantics (half input, FP32 output), but the gate result
was unchanged at 183,805 violations (167 / 82,748 / 88,786 / 6,937 /
5,167) — identical per position to the earlier half-staged run. The
replay's residual error therefore lies in the multi-matrix accumulation
or carrier staging, not the boundaries. The corrected replay stays
opt-in; the legacy dequantized matmul remains the default.

Second follow-up (2026-12-28): the qkv-only replay was the problem —
z stayed legacy while qkv was exact, and the gated norm amplified the
mismatch. Generalizing the replay to z (2048→4096, same kernel
structure) and forcing a clean rebuild gives 284 / 33 / 14 / 22
violations for positions 3–6 (better than legacy in three of four),
but position 7 blows up to 64,428 (max_abs 0.158). The replay is
therefore correct for early decode; a late-decode divergence (likely
one layer's carried GDN state or a layer whose qkv/z falls back) still
needs localization via the layer trace under the FP32 flag.

Third follow-up (2026-12-28): the FP32 layer trace localizes the
position-7 blowup to layer 31, where the expert SET differs (upstream
156 vs Rust 21); all other 199 rows match as sets (8 order-only
transpositions). The (7, 31) router-input still differs in 1,792 of
2,048 FP16 values (hyperconnection-mix drift), but router logits
differ by at most 0.0043 — the cutoff margin flips (+0.0034 upstream
vs −0.0002 Rust). The decode hyperconnection mix on top of the FP32
GEMV still regresses (fold: 44 / 68,113 / 87,530 / 5,696 / 5,398;
nofold worse), so it stays opt-in. Best config remains FP32 GEMV
(qkv+z) + legacy mix: 284 / 33 / 14 / 22 / 64,428. The last suspect
is the router projection's reduction order (`routing_gemv_rows<float>`
vs Rust `tensor::matmul_t`).

Fourth follow-up (2026-12-28): the router GEMV (kernel-order
`routing_gemv_rows`) changes logits but not the (7, 31) selection —
the flip is router-input drift, not projection order. Refining
`upstream_decode_stages` to the exact reduction trees (thread-strided
dots, nested-FMA sum-of-squares, lane-pair finalize) and gating the
scalar decode mix to R == 1 (prefill uses the MMA/legacy path) gives
35 / 61 / 5 / 121 / 55 with `HYPER_FOLD=0` (immediate apply) — total
277, better than legacy 796. MMA staging for prefill regresses
(1,221 / 68,907 / 89,759 / 6,130 / 4,432), so prefill stays on the
legacy mix. Remaining diffuse error likely sits in the mix's
rsqrtf/sigmoid approximations and the legacy b/a projections.

Fifth follow-up (2026-12-28): the folded-apply regression was the
FMA in the fold's `eff` computation. `upstream_decode_stages` folded
with `ph.mul_add(yv, eff)`; switching to separate mul+add
(`eff += ph * yv`, matching `hc_apply_kernel`) makes the fold gate
bitwise identical to nofold (35 / 61 / 5 / 121 / 55). Both
`HYPER_FOLD=1` and `=0` are now equivalent on the gate; fold stays
opt-in pending the promotion decision. The fold model itself is
internally consistent (unit test: `mixed` matches the default mix
run on manually folded streams).

Sixth follow-up (2026-12-28): CUDA intrinsic emulation in the decode
mix does not help. A bit-hack + 2-Newton `rsqrtf` model (max error
~100 ULP, vs the hardware's 2 ULP) regressed the gate to
25 / 68,430 / 88,029 / 5,852 / 67,766; keeping accurate `rmr` but
using a Taylor `__expf` for `sigmoidf_` improved positions 3-6
(160 / 58 / 17 / 32) but blew position 7 to 63,998. Accurate
`sqrt().recip()`/`exp()` are the best available models (the hardware
`rsqrt.approx` initial-approximation table is microarchitecture-
specific and not reproducible in software). The intrinsic models
remain as tested diagnostic helpers in `qwen4_hyper.rs`. The
remaining 277 violations are not from `rsqrtf`/`__expf`; the next
suspects are the legacy b/a projections and the GDN conv.

Seventh follow-up (2026-12-28): the b/a projections are not the
fix either. Both kernel-order models (`ba_gemv_rows1` for
`gdn_ba_gate_gemv_rows_kernel<1>` and `ba_gemv_warp` for the
non-`vec16` variant) match a naive dot to 1 ULP on real weights,
but regress the gate to 68k+ violations while the legacy sgemm
stays at 35 / 61 / 5 / 121 / 55. The gate is chaotically sensitive
to ULP-level b/a differences through the `beta` BF16 rounding and
recurrence; the legacy accumulation lands closer than either warp
model. Both models remain as tested diagnostics; b/a stays on
`self.linear`.

Eighth follow-up (2026-12-28): the fast-math gate is not the fix
either. `beta_scale` is 1.0 for Qwen4 and `__float2bfloat16_rn`
(RNE) matches `f32_to_bf16`, so the only differences are the
`__expf` usages. A Taylor `expf_fast` for `_sigmoid_fast_exp` is
bitwise identical after BF16 rounding (35 / 61 / 5 / 121 / 55),
but the fast `softplus`/`__expf(a_log)` for `g` regresses to
75 / 70,289 / 89,299 / 6,427 / 4,864 — the recurrence decay is
sensitive enough that the accurate `exp()` wins. The accurate
gate stays; `expf_fast` remains a tested diagnostic helper.

Ninth follow-up (2026-12-28): the GDN conv is not the fix either.
The Rust conv already matches upstream's `conv1d_update_kernel`
(ascending-k FMA accumulation, BF16 history ring, RNE store, no
bias in this checkpoint). The only difference is the activation:
`_sigmoid_fast_exp` (fast `__expf`) vs the accurate sigmoid, which
changed the gate to 59 / 136 / 5 / 102 / 99 (401 total, slightly
worse than 277). The accurate activation stays.

Tenth follow-up (2026-12-28): the recurrent scan is not the fix
either. `step_scan128_unstored` (modeling `scan_body_128`'s four
K-slices, normalization reduction, and decay order) on top of the
best config (FP32 GEMV + decode mix) regresses to
24 / 69,020 / 88,595 / 7,975 / 174,569. The scalar `step_unstored`
with pass-level FP16 rounding stays; `scan128` remains opt-in.

Eleventh follow-up (2026-12-28): the shared-expert staging is not
the fix either. Upstream runs the shared expert through the same
`exl3_moe_coop` kernel as the routed experts (single-slot launch),
so the FP32-activation / FP16-after-transform staging was extended
to it under `CPU_STAGING=moe`. On the best config it gives
42 / 51 / 14 / 55 / 102 (264) vs 35 / 61 / 5 / 121 / 55 (277) —
neutral, not a fix. The staging stays opt-in.

Promotion (2026-12-28): the FP32 GEMV (qkv+z) and the scalar decode
mix are now the decoder defaults (`EXLLAMA_QWEN4_GDN_FP32_QKV=0`
or `EXLLAMA_QWEN4_HYPER_DECODE=0` restore the legacy paths).
A flag-less host run reproduces exactly 35 / 61 / 5 / 121 / 55
(277 total, all argmaxes correct). Production dispatch stays
disabled until the gate reaches zero violations.

Twelfth follow-up (2026-12-28): rounding is not the fix either.
The `half` crate (already a GPU-only dependency) implements
correctly-rounded IEEE round-to-nearest-even, the same algorithm
upstream uses (`__float2half_rn`); there is no better deterministic
rounding for matching upstream, and stochastic rounding would
diverge from it. A broad sweep against the `half` crate found one
real bug: the hand-rolled `f32_to_half` returned infinity for
values in (65504, 65520) instead of max-finite (23 values). Fixed
and pinned with `f32_to_half_matches_half_crate_over_broad_sweep`;
the Qwen4 paths already used the correct `diagnostic_f32_to_half`
and mixed values never approach the overflow range, so the gate
is unchanged.

CPU ceiling (2026-12-28): the 277-violation default is the
recorded CPU ceiling. All twelve candidate precision-staging
fixes (qkv/z GEMV boundary, b/a dot order, beta/g fast math,
conv activation, recurrent scan order, MoE staging, decode-mix
intrinsics, rounding) were measured against the five-row gate
and none closes it; the remaining violations are diffuse
ULP-level drift amplified by correctly-rounded FP16 stores.
Precision-staging investigation is closed: no further staging
variants will be tried on this path. Closing the gate requires
a bit-faithful GPU port. Production dispatch stays disabled
until the gate reaches zero violations.

### Bit-faithful GPU port plan (Qwen4)

The CPU decoder is a parity harness, not the shipping engine:
its replays characterize the reduction orders (FP32 GEMV
ksplit=2, decode-mix warp reductions, `scan_body_128` slices,
`warp_topk_shared` tie rules) but cannot reproduce hardware
`rsqrtf`/`__expf` approximation tables. The GPU port therefore
reuses upstream device code verbatim (MIT) and compiles it to
committed PTX loaded through Candle's custom-function loader —
the same pattern as the vendored Qwen3.5 GEMV — so the kernels
run as native code with no Python/Torch/Triton at build or run
time. Occupancy-dependent launch parameters (`ksplit`, wide
tiles, `gr_decode_mma_min_r`) resolve per device at runtime, as
upstream does.

| Upstream kernel (pinned `01194eba`) | Rust entry point | CPU replay fixture | Acceptance |
| --- | --- | --- | --- |
| `quant/exl3_gemv_fp32.cu`: `exl3_mgemm_fp32_kernel` (M=1 sliced multi-matrix) | `qwen4.rs` `gdn_forward` qkv+z | layer-0 all-rows + carried-state fixtures | Bitwise vs CPU replay on fixture weights; then five-row gate |
| `quant/exl3_gemm.cu`: `fp_exl3_mgemm_kernel` | prefill qkv+z | (none yet) | Bitwise vs FP16-output reference trace |
| `hc_mix.cu`: `gr_dots_decode_kernel`, `gr_finalize_decode_kernel`, `hc_apply_kernel`, FOLD_1/FOLD_TILED | `qwen4_hyper.rs` `upstream_decode_stages` | hyper-stage fixture (`qwen4-hyper-stage-trace-v1`) | Bitwise `mixed`/`post` vs captured `dots` replay |
| `gdn.cu`: `scan_body_128`, `conv1d_update_kernel`, `gdn_ba_gemv_kernel` / `gdn_ba_gate_gemv_kernel` | `qwen4_gdn.rs` `step_scan128_unstored`, `qwen4.rs` conv | GDN mixer + conv fixtures | Bitwise conv state and recurrence vs CUDA oracle |
| `quant/exl3_moe_coop.cu` (+ `_dp4a`) | `qwen4_moe.rs` `moe_forward` | MoE component fixtures | Same-input per-slot intermediates vs fused launch |
| `routing.cu`: `routing_proj_f32`, `routing_std_topk_kernel` / `warp_topk_shared`, `routing_gemv_rows_kernel` | `qwen4_moe.rs` `route` / `routing_gemv_rows` | router-detail trace | Exact ordered IDs + FP32 logits vs upstream trace |
| `ple.cu`: `ple_decode_fused_kernel` (+ MMA staging) | `qwen4.rs` `ple_forward` | PLE synthetic fixtures | Bitwise vs CPU fused-sums model |
| `attention.cu`, `dsa_topk.cu` | `qwen4.rs` attention, `qwen4_qsa.rs` | QSA fixtures, attn-stage trace | Exact indices; FP16 cache bits vs trace |
| `norm.cu`, `rope.cu`, `activation.cu`, `ngram.cu` | `qwen4.rs` norms/RoPE, `qwen4_ngram.rs` | synthetic fixtures | Bitwise vs CPU models |

Phases, each gated before the next begins:

1. **Vendor + PTX pipeline.** Vendor the device-only headers and
   kernel `.cu` files needed by the first kernel into
   `third_party/exllamav3/` (host-side libtorch/PyTorch plumbing
   excluded, as with the GEMV tree), with a regeneration recipe
   (`nvcc -ptx -arch=sm_80`) and committed PTX. First kernel:
   `exl3_mgemm_fp32_kernel` for the qkv+z decode path.
2. **Decode-path kernels.** `hc_mix` decode set (dots, finalize,
   apply, FOLD), then `gdn.cu` scan/conv/ba. Each is accepted
   against its CPU replay fixture before integration.
3. **MoE + routing.** `exl3_moe_coop` (routed and shared
   single-slot) and `routing.cu`; acceptance includes the
   router-detail trace (exact ordered IDs, FP32 logit bound).
4. **Prefill + remaining blocks.** `fp_exl3_mgemm_kernel`, PLE
   MMA staging, attention/QSA, norms/RoPE, n-gram.
5. **Integrated runner.** A Qwen4-specific GPU runner (not a
   reuse of the Qwen3.5 `src/gpu.rs` runner): streams, GDN
   state, QSA cache, PLE state, and spawn/reset/snapshot
   semantics mirroring the CPU decoder. The five-row gate must
   reach zero violations, followed by continuation, reset,
   snapshot, and tokenizer/backend fixtures.
6. **Dispatch.** Only after all gates pass: enable GPU dispatch
   in `src/model/mod.rs`, keeping the CPU decoder as the
   regression control.

Non-goals: no kernel rewrites in CUDA from scratch where upstream
device code exists; no PTX regeneration at build time; no
promotion of a kernel on isolated-fixture evidence alone — the
integrated gate decides.

Use the [upstream capture and replay procedure](docs/testing.md#upstream-parity-fixtures)
for new rows. Each decoder needs model-free Rust tests and real-checkpoint
load, prefill, decode, and continuation parity before production dispatch.
Add later upstream architectures in measured tranches and record unsupported
combinations without implying parity. Verify product workflows without the
three excluded tools; bring later upstream changes in via reviewed pin updates.

[exl3-oracle]: https://github.com/turboderp-org/exllamav3/tree/01194eba7a506a160ec9e05c8e172f2361a0b519

### Architecture assessment against the new scope

Assessment baseline: Rust `124018d`, upstream oracle
`01194eba7a506a160ec9e05c8e172f2361a0b519`. The server already accepts a
model-owned `Decoder` and opaque sequence snapshots. Keep that boundary: a
second eager decoder should not need HTTP or scheduler changes. Reuse the Rust
safetensors/EXL3 loader and native projection operations. The inference core is
currently an internal binary module, not a standalone public library, and some
model/GPU helpers still call sampling code owned by `engine.rs`.

The main porting gap is below `Decoder`. Pinned upstream Qwen3.5 and Qwen4
compose shared layer modules and attach state by layer capability. Rust's
`GpuWeights` is constructed from `Qwen35Config`, and its runner owns Qwen3.5
forward traversal, state, and several specialized execution paths. **Reuse
operations, not the Qwen3.5 runner.** Map Qwen4's upstream block boundaries and
cache/state ownership explicitly; share a Rust module only when both ports
actually need the same semantics. Do not copy upstream's dynamic Python
machinery or restructure the whole GPU runner before the pilot proves a seam.

The first maintainability deliverable is the upstream-to-Rust map and
repeatable fixture replay for dense Qwen3.5 and the Qwen4 pilot. Existing
provenance and drift results are spread across this plan, kernel notes, and
host artifacts. Start the pilot executable path with the exact Qwen4 MoE
config and one routed/shared expert block; extend the existing single-expert
fixture to check router scores, selected IDs/weights, and the final block
output. Then integrate QSA, gated residuals, GDN and PLE according to the
pinned layer graph. Keep production dispatch disabled until real-checkpoint
prefill and continuation, reset and snapshot, and tokenizer gates pass. Keep
batching, graphs, MTP, and vision out of the first eager slice.

Locked offline default and `gpu` tests passed locally (213 and 280 tests
passed, 19 ignored in each). These are not real-CUDA or upstream parity
results. Cargo and archive packaging are structurally native; a clean
no-Python/PyTorch/Triton CUDA build and launch still need verification. The
shipped FLA PTX does not call Triton at runtime, but its documented regeneration
uses Triton; inventory it as kernel maintenance debt, not a runtime dependency.
A subsequent static audit found no direct Python/PyTorch/Triton use in product
Rust or Cargo's default feature set. FLA regeneration uses Python and Triton,
while CI's release-retention test and publication preflight/pruning also use
Python; these are not product runtime dependencies. This is not a transitive
build-script or runtime-linkage audit and does not replace clean isolated
build, archive and device-launch checks.

The initial proposed Qwen4 MoE capture was reviewed and **does not qualify**:
it repeated synthetic rows and reconstructed routing and aggregation instead
of observing the upstream block; its expert-output precision also differed
from upstream. It was replaced with a diagnostic that observes actual upstream
fused decode inputs, routing buffers and final outputs, but cannot observe
per-expert outputs or the shared contribution. The complete sublayer gate
remains open; a diagnostic capture is not a full-component oracle.

**Qwen4 routing-only diagnostic:** on the RTX 5060 Ti, the pinned upstream
source and EXL3-v2 pilot produced 10 actual layer-0 decode rows after 3-token
prefills of two histories; all 10 had distinct routing patterns and the
smallest top-k cutoff margin was 0.00097847. Two fresh-process captures were
byte-identical (SHA-256
`e73395bc802ffc55ee5685602794a5fdc261a0e4ff6cfcebd3786eb05f494fe6`).
The host artifacts and scripts are under
`C:\\Users\\fakez\\exllama-ab\\qwen4-moe-diagnostic`. Upstream used
`BlockSparseMLP.bc.run_bszN_routed`, fp16 inputs/weights, fp32 router logits
and output; extension SHA-256
`c231080685ca439a93c35bc4ce2f8996ce43ccf21450534f9aa7d743fe2b7def`.
The host Rust release test `qwen4_real_moe_routing_diagnostic` replayed the
captured fp16 inputs through the local CPU fp32 router and passed the
predeclared score and weight bounds with all expert IDs in order identical;
maximum score error was 0.000017166138 and maximum weight error 0.000061035156.
The replay log is `rust-routing.log` in the artifact directory. The capture
script SHA-256 was `ee7090e14d7afc8ee6b97e46904a4039e96844d31a73dffcf3837918179ba92a`,
Rust `src/exl3.rs` SHA-256 was `594210ed1681209f39205fd1133588b2f1cd730543412de80b25ac66406aa9a0`,
and the test executable SHA-256 was
`4250abe6a0d5691fe1d0b04472a45e0287de14e7b8b9c7a911b8c54765e9c6ea`.
The config hash matched the pinned pilot. After the runs, a new full SHA-256
audit of both model shards and the ngram sidecar matched the checkpoint hashes
recorded below (`checkpoint-hashes.txt` in the artifact directory); the
capture itself records only shard sizes. Four Python source files were
verified against the pin; the entire checkout and extension provenance were
not reverified. This validates only these routing rows, not expert or combined
outputs, GPU Rust routing, or the full block.

**Qwen4 separate-component diagnostic:** the same 10 histories were captured
in two fresh upstream processes using the real fused routing and final output,
plus separate calls to upstream `run_single_expert` and the shared-expert and
sigmoid-gate paths. Both files were byte-identical (SHA-256
`1386261a9e57213959b24e794d2be02f3bf5b91084bee663f3e015bc0d6c1003`).
The independently assembled upstream component outputs agreed with the fused
output at worst max absolute error 0.00144196 and worst row RMS 0.000386382,
within the predeclared component bounds. Fused inputs, routing and outputs
were bit-identical to the earlier uninstrumented diagnostic, so the extra
calls did not visibly alter these histories. Rust host diagnostics against
those separate paths passed both full dequantized F32 weights and native
packed `QuantLinear` (original EXL3, no requantization). For the packed run,
worst per-row maximum absolute errors were 0.004422069 for an expert,
0.000509501 for the gated shared output and 0.000275590 for the fused combined
output; corresponding worst row RMS errors were 0.000762609, 0.000024726 and
0.000028156. All selected IDs matched. These are correctness diagnostics,
not performance comparisons. The rows selected 58 of 256 experts, each with
2.5-bpw `mul1` gate/up/down; the shared projections are 5-bpw `mul1`.
Artifacts and `rust-components-{dense2,packed}.log` are in the host diagnostic
directory above. Capture script SHA-256
`93387efc0cb708b936b99f91fcff1d8226eef26da2c611137606cc1f6a5f9fa9`;
measured Rust `src/exl3.rs` SHA-256
`b0e5fbbc5528b06b32181031b1d54b4d687015113a7bb291e868da3e5ce98806`,
`src/model/qwen4_moe.rs`
`4de8de9edd0a46adf5bf1d73295db5e2a9007e84a9f73d0cb5fa5d7f367944c3`,
and test binary
`8a2214e8c5731ea75f325ecf9f3c0af2e705972a2e3a5e285622715067f33a58`.
The independently executed experts are **not** observed per-slot fused
intermediates; these results neither qualify the fused component gate nor
validate all experts, another backend, or a full Qwen4 decoder. For a full gate, instrument both generic and dp4a fused merge
paths with caller-owned trace buffers, check the active dispatch, and verify
trace-on/off and pristine pinned outputs before comparing the actual fused
intermediates. The pilot also exposed existing production fp32→fp16 rounding
differences for negative zero and values between 65504 and 65520. A test-only
IEEE conversion is used for these Qwen4 diagnostics, with model-free boundary
tests; a separate PyTorch CPU/CUDA cast probe agreed at 65504, 65505, 65519,
65520 and their tested negative counterparts. The production converter was
left unchanged pending its own upstream parity/regression gate.

**Staged Qwen4 GDN recurrence:** test-only state ownership and scalar
post-convolution recurrence now have model-free geometry, reset, snapshot and
continuation tests. A predeclared synthetic screen uses two steps from the
pinned upstream CUDA recurrence on RTX 5060 Ti (one key head, two value heads,
32×16 state, BF16 Q/K/V and beta, FP32 state and log decay). Two fresh captures
were byte-identical; the committed fixture has SHA-256
`4c67913c97224a7faa645a4b4c4ccbc9133cd33068df2a3c88069846122e64a7`.
The Rust scalar screen passed with maximum output error 0.000166025 and state
error 0.000000015, and its own snapshot/restore continuation was exact. A
separate predeclared FP16 recurrent-storage screen passed with maximum output
error 0.000166301 and state error 0.000000238; the two fresh upstream artifacts
were identical (SHA-256
`e43989ab306652e1d8326710a31c99eeb792b0bcd5bcc131e322da47cbd2b5cf`).
The test-only state emulates FP16 storage by rounding an F32 array on each
store; it is not yet a compact production cache. A separate predeclared
two-step BF16 causal-convolution screen (96 channels,
width 4, nonzero starting state) matched upstream CUDA outputs and state bits
exactly; two upstream captures had identical SHA-256
`5d6b3cad827e64f789342e7ea715a45033dbd7e1e56efaa5383476a70c064297`.
See [`tests/golden/qwen4_gdn_README.md`](tests/golden/qwen4_gdn_README.md) for
criteria, source and limitations. Neither screen is a full GDN mixer/decoder
parity result; the captured CUDA extension is identified by hash but its
source-to-binary provenance was not independently verified. For the next
mixer slice, two fresh upstream captures of the actual layer-0 GDN input,
output, and before/after state over 10 real decode steps were byte-identical
(SHA-256 `fbe3712a1d3e5419809918dcca23571103351e647568f221769db20c0d70a886`);
within-history state continuity was exact. See the
[real-mixer fixture notes](tests/golden/qwen4_gdn_mixer_README.md). An
experimental CPU first-row mixer replay using a byte-preserving layer-0 tensor
extract failed the predeclared exact BF16 convolution-state criterion:
758 of 32,768 state entries differed. In that run, output max absolute error
was 0.006408811 and recurrent-state max absolute error was 0.004882812; both
were within their respective provisional elementwise bounds. After correcting
the test-only replay to use the upstream fused conv epilogue's unrounded FP32
projection and BF16 beta conversion, a second first-row run still had exactly
758 bit mismatches (max convolution-state absolute error 0.0625), while
recurrent-state and output maximum absolute errors were 0.000854492 and
0.001735479, respectively, with zero numeric-bound violations. The input state
was identical, but the other nine rows were not replayed. The diagnostic uses
an independently re-read byte-for-byte tensor subset, not the full model
loader. Do not waive the state mismatch or promote this draft. Additional
replay/instrumentation is needed before a parity claim.

A follow-up attribution probe evaluated the same captured FP16 input through
pinned upstream standalone `exl3_gemm` with the original 5-bpw `mul1` QKV
payload. Its BF16-rounded output exactly matched all 8,192 new samples in the
fused mixer's captured convolution state. Two fresh probe outputs were
byte-identical (SHA-256
`6306d7286245b32eea4da4680efcf5ded63a812816a1405e496d37a473477d0e`).
The local packed CPU QKV differed from that standalone upstream FP32 output
by maximum 0.001110077, RMS 0.000225347; 758/8,192 BF16-rounded outputs
were different. The reference's rounded values had zero mismatches against
the actual fused state, so those 758 are exactly the observed new-state
mismatches for this row. This localizes the failure to the QKV projection
boundary, not the state shift, but does not yet establish its numerical cause.
The standalone path is not a trace of fused FP32 intermediates. Before
attributing this error to an operation, screen all 65,536 mul1 codewords for
the upstream FP32 affine value versus the current CPU FP16-rounded codebook;
report the maximum difference and differing count. That codebook screen
isolates a possible arithmetic difference, not kernel dispatch, reduction
order, or the causal contribution to the real projection error. The screen
found 62,516/65,536 differing codewords with maximum absolute difference
0.000976562. The upstream FP32 GEMV applies its affine correction after a
slice accumulation, whereas the CPU packed path expands FP16-rounded codebook
weights before accumulation. This is a plausible contributor, not a proven
cause: the actual probe's kernel dispatch, slice count and contribution of
reduction order still need isolated measurement. Next, as an attribution-only
control, capture the same standalone projection in fresh processes with
`EXL3_FP32_GEMV=0`, compare it to the default and to the captured fused BF16
state, and record the selected return tag and settings. This does not change
the upstream oracle or the predeclared mixer gate. A further control forces
`EXL3_FP32_GEMV=2` and disables INT8; compare its full FP32 vector to the
default to test whether that path could explain the default result, without
claiming kernel identity solely from equal values. To isolate one numerical
factor, also run a test-only CPU packed projection that changes only the
per-weight mul1 decode from FP16-rounded to the upstream FP32 affine value,
keeping the CPU transform and tile reduction order unchanged; compare both
CPU projections to the same frozen upstream output and BF16 state. This is
not a port of upstream's slice-wise fused reduction and will not be promoted.

The disabled-FP32/disabled-INT8 control returned tag 3 and differed from the
default standalone FP32 vector by max 0.001920700 and RMS 0.000376870; it
had 1,082 BF16 mismatches against the fused state. Two fresh controls had
identical SHA-256
`90719fc34076474ce45cc74e65236a6f643b2b16809748df7408aae59207b44e`.
The forced-FP32/disabled-INT8 control returned tag 0 and exactly matched the
default vector, consistent with (but not profiler proof of) FP32 dispatch.
Its artifact SHA-256 is
`e98ecc84a803a31bcce4232791333bce2d497b22441bdd557fdf313d6e45a9d4`.
The CPU affine-codebook-only probe reduced the first-row FP32 error versus
upstream from max 0.001110077/RMS 0.000225347 to max 0.000003815/RMS
0.000000588; BF16 mismatches fell from 758 to 5 of 8,192. This isolates
per-weight codebook rounding as a major contributor for this row, but the
remaining five mismatches and upstream slice/FMA reduction remain unverified.
The actual production CPU path is unchanged, and the first-row gate still
fails with 758 mismatches. A process-scoped PyTorch/CUPTI profile of the same
standalone probe captured `exl3_gemv_fp32_kernel<5,true>` with grid 128 and
block 128; 8,192 outputs imply 64 128-column blocks, hence two K slices for
that invocation. The profiled and unprofiled FP32 vectors were exactly equal.
The host trace SHA-256 is
`a2ab0b5714343e9a4458c8f09e2e07952737d869392fcc8f028b3479b1021e4d`;
the trace wrapper SHA-256 is
`3601378adc810de1f7209ba412060dd946f3cd7d38ca271835149349e5bfc7b1`.
The trace is standalone only, not proof of the full mixer's dispatch, and
the extension's source-to-binary provenance remains unverified. Next reproduce
the two-slice upstream arithmetic in a test-only probe and compare against
the frozen projection; validate all rows/backends before considering any
promotion. The source-ordered test-only K=5, two-slice replay subsequently
failed its exact diagnostic target: maximum FP32 error 0.000005722, RMS
0.000000517, 4/8,192 BF16 mismatches and 7,572/8,192 FP32-bit mismatches.
The affine-only control had 5 BF16 mismatches. A separate pinned upstream
FP32 `had_r_128` probe exposed the reason the source-ordered replay was not
exact: its shortened scale literal was one FP32 ULP above upstream's actual
`0x3db504f3`. With that test-only constant corrected, all 2,048 input
Hadamard values matched the separate upstream kernel bitwise and all 8,192
standalone QKV FP32 outputs matched the profiled upstream vector bitwise for
this row. Substituting that QKV replay into the first-row mixer passed its
predeclared checks: zero convolution-state bit mismatches, recurrent maximum
absolute error 0.000122070, output maximum absolute error 0.000517130. The
separate Hadamard capture is not fused GEMV shared-memory instrumentation;
the other nine rows, state continuation and complete decoder are not yet
validated. The production CPU projection remains unchanged and still fails
with 758 mismatches. A separately predeclared test-only candidate replay from
each of the ten captured pre-states passed every row: zero BF16 convolution
bit mismatches, zero recurrent/output bound violations, worst recurrent
absolute error 0.000122070 and worst output absolute error 0.000517130. This
is not by itself Rust carried-state continuation or prefill parity. A
separately predeclared carried-state test then ran both five-token histories,
feeding captured mixer inputs while carrying Rust state. All ten steps passed
the same bounds and exact BF16 conv-state criterion; snapshot/restore after
the first step reproduced all eight branch outputs and each corresponding
convolution and recurrent Rust snapshot bitwise. This is fixed-input layer continuation, not a full-model continuation
or prefill test. See the
[probe notes](tests/golden/qwen4_gdn_fp32_projection_probe.md). Probe script
SHA-256 `f3fcaccf48c3f9f7fcee067278791db9fb7c243bd92c2466ef9fa29fcc5d1ae6`;
its two JSON artifacts are in the host diagnostic directory above. The
first-row Rust diagnostic and unmodified threshold still fail; no defaults or
production dispatch changed.

**Staged Qwen4 QSA selection:** test-only scoring and logical token selection
replay two model-free CPU fixtures from the pinned upstream reference methods,
including a mixed-head ReLU case. The tests cover only already-prepared FP16
queries and pooled keys, ratio 4, padding and logical selection; they reject
ambiguous ties. Projection, pooling, RoPE, cache lifecycle, optimized CUDA
selection and integrated attention remain unvalidated. See
[`tests/golden/qwen4_qsa_README.md`](tests/golden/qwen4_qsa_README.md).

## Current state

- **Released:** v0.22.0. FP16 recurrent state is the GPU default; FP32 is a
  diagnostic option. The serial-FMA specialization for the exact 2048→248320
  6-bpw MCG CUDA head is default; `EXLLAMA_MCG6_EXACT_HEAD=0` restores the prior
  fallback. Only an RTX 5060 Ti has been tested; the operator explicitly
  accepted that portability limitation for promotion. The imported FP32
  projection kernels, paired gate/up projections, CPU embedding placement,
  and numerically different MCG output-head GEMM are experimental opt-ins.
- **MTP:** multi-token prediction drafts tokens and verifies them with the
  target model. It is explicitly enabled via `--mtp`; eligible CUDA runs
  can verify a block together, subject to memory admission, with eager
  verification as a fallback. v0.22.0 fixed a CUDA replay error when keeping
  only the first token of a block. Synthetic and 27B
  fixed-prefix regressions support the fix. Packed versus eager output
  parity remains open: one earlier non-tied serving divergence stopped
  reproducing at that token, but the fixed-history bicycle near-tie remains.
- **Graphs:** ordinary single-token CUDA graph decode remains opt-in. MTP
  verification graphs are a separate feature with layout and admission gates;
  the compact FP16 recurrent layout does not use target-layer replay.
- **Qwen4 MoE:** approved correctness pilot only. Real-weight expert and
  n-gram checks have passed on limited fixtures; the complete decoder is
  not yet enabled for production.

## Open priorities

| Workstream | Next step | What would justify moving forward |
| --- | --- | --- |
| [Upstream compatibility](#first-milestone-versioned-compatibility-matrix) | Instrument and validate actual fused Qwen4 MoE per-slot intermediates; continue the staged GDN state port and dependency-boundary verification. | Repeatable upstream parity checks and a demonstrated port/update workflow without unrelated runtime changes. |
| [Qwen3.5 decode and VRAM](#upstream-aligned-qwen35-decode-benchmark-driven-port-plan) | **Main performance priority.** Measure projections, launch gaps, and allocations against pinned upstream with matched boundaries. Keep non-MTP work independent. | Reproducible decode gain with output checks and GPU/host memory accounting; no promotion based on a hot-weight microbenchmark alone. |
| [Qwen4 decoder pilot](#upstream-aligned-architecture-and-import-roadmap) | In parallel, integrate and validate the missing decoder components against pinned upstream. | Real-weight operation and end-to-end parity, including continuation, before production dispatch. |
| [Packed MTP verification](#mtp-scan-prototype--on-hold) | **Prototype on hold:** the test-only recurrent scan failed its predeclared real-input state gate. Avoid further near-tie investigation without a concrete hypothesis. | Prefix/state correctness first; matched performance and broader packed/eager parity before changing defaults. |
| [CUDA runtime gates (G5)](#g5--decode-graphs-batch-scale-and-aot-attention-l) | Continue long graph replay and recapture, VRAM-guarded batch scaling, AOT attention, and quantized KV/MTP validation. | Correct outputs and state across replay/recapture, with measured throughput and memory limits. |

Do not reopen broad dtype, dispatch, or determinism sweeps without a specific
hypothesis. Ordinary decode's autotuned-grid near-tie is a reproducibility
finding, not a proven faulty kernel or a blocker for unrelated optimization.

### MTP scan prototype — on hold

Queued CUDA-event measurements on the 27B fixture put recurrence, output
assembly, and checkpoint handling at about **1.10 s** across 31 verification
batches, versus **0.74 s** for convolution and gate preparation. These are
stream intervals, not kernel-only timings. Forced QTIP improved some isolated
projections but did not improve serving. Recurrence was therefore selected for
a test-only scan prototype, but it failed the real-input correctness gate;
the measurements do not establish a serving speedup.

1. **Correctness first.** Keep the candidate test-only. A standalone CUDA
   prototype now emits compact rollback updates from its own Gated DeltaNet
   (GDN) scan. On one synthetic fixture, widths 2–4 and all 12 prefix lengths
   passed candidate-owned rollback and rejected-suffix replacement checks;
   max state error was 0.0000153 under a predetermined 0.001 limit. Its
   forward state and outputs matched the existing fused scan bitwise for that
   fixture. `sm_80` PTX assembly, Compute Sanitizer memcheck and racecheck
   passed (zero errors/hazards). An opt-in Rust/CUDA operation-level screen
   additionally compared the prototype against today's packed per-position
   recurrence from identical synthetic inputs and states: 27 nonzero-prefix
   cases across head layouts (2,4), (4,16), and (16,48), widths 2–4, plus
   immediate-rejection and rejected-suffix replacement continuations. All
   outputs were finite and below the predetermined 0.001 absolute screening
   bound; observed maxima were 0.0001203 for prefix state, 0.0000846 for
   output, 0.0000306 for candidate-owned replay, and 0.0001619 for a
   replacement state. The latter test also passed memcheck. These were not a
   promotion tolerance, realistic-state validation, or full-decoder parity.

   **Real-model gate failed; do not benchmark or promote this prototype.** A
   fixed-history 27B run captured the real four-row input and initial state at
   GDN layers 0, 32, and 60, and compared the candidate with the current packed
   recurrence using the same inputs. The predetermined 0.001 absolute screen
   failed: layer 0 max output/state/replacement-output/replacement-state
   differences were 0.02008/0.02359/0.03021/0.02548; layer 60 state and
   replacement state also exceeded the bound (0.00110 and 0.00135). Layer 32
   stayed below the bound. Candidate-owned replay max error was 0.0000611,
   so that check passed on these captures, but it does not establish parity
   with the current packed path. The candidate uses BF16 gate/output values
   whereas the current recurrence uses FP32; arithmetic and rounding also
   differ. These are hypotheses, not an attribution. Diagnose the numerical
   difference using saved/reproducible real inputs and an explicit reference;
   do not relax the gate after observing these results. The test deliberately
   failed after recording all three layers. Artifacts `gdn-prototype-real`;
   synthetic artifacts `gdn-rollback-prototype` and `gdn-prototype-packed`.

   **Real-input precision attribution:** captured layer 0/32/60 inputs are
   now saved as separate safetensors under `gdn-prototype-real-captures`; an
   offline test reproduces the failed original gate without loading the model.
   Four test-only scan variants changed beta input and output precision
   independently on those identical tensors. At layer 0, original
   BF16-beta/BF16-output versus FP32 packed recurrence had max output/state
   differences 0.02008/0.02359. FP32 beta with BF16 output gave
   0.02008/0.00765; BF16 beta with FP32 output gave 0.001144/0.02359; both
   FP32 gave 0.000000954/0.00765. The scan stores the state in FP16 while the
   packed reference retains FP32 internally; comparing the two-FP32 variant
   against the reference rounded to FP16 gives max state difference 0.001953
   at layer 0, not zero. Thus output precision explains most of this fixture's
   output difference, while beta precision and state rounding matter for
   state; no single variant has passed the original gate or full rollback and
   continuation tests. `sm_80` assembly and attribution memcheck passed;
   attribution is diagnostic, not a parity test. Artifacts
   `gdn-prototype-precision`.

   **Real-input replay/continuation gate: still failed.** The FP32-beta,
   FP32-output candidate passed its own replay bound but failed the original
   unmodified-reference bound at layer 0: state 0.007650, replacement state
   0.009060. A further diagnostic variant kept the scan's *output* state in
   FP32 (input state remains compact FP16): raw prefix state error dropped to
   0.00000572, but the committed FP16 replay versus packed reference rounded
   to FP16 differed by 0.001953, and the post-replacement state differed by
   0.001953. From exactly the same rounded starting state, replacement state
   differed by only 0.00000382. Candidate-own replay max error was 0.0000611.
   These results localize this captured failure to differences present at the
   rollback boundary, not the replacement operation from an identical state;
   they do not justify weakening the 0.001 gate. The FP32-state variant is
   test-only and does not establish a safe production representation. PTX
   assembly and memcheck passed; memcheck's test process still failed the
   numerical gate as expected. Artifacts `gdn-prototype-both-f32-gate` and
   `gdn-prototype-statef32`. Do not benchmark or integrate until the stated
   correctness checks pass.

   **Boundary attribution and FMA screen:** on the three saved 27B layer
   captures, all four prefixes were compared elementwise against the current
   packed prefix rounded to FP16. Each state has 786,432 elements. At layer 0,
   the candidate's committed replay had 92/147/183/250 differing elements for
   prefixes 1/2/3/4; only one element each at prefixes 1 and 3 exceeded 0.001,
   by exactly one FP16 step (0.001953125). At the prefix-1 maximum, packed and
   candidate FP32 values were 3.401367188 and 3.401366949, straddling a
   rounding midpoint; the rounded values were 3.402343750 and 3.400390625.
   Replaying the **current packed updates** through the same replay kernel
   gave no elements over 0.001 in those four prefixes. On these captures,
   layers 32 and 60 also had no elements above 0.001. The earlier continuation
   comparison found the replacement operation agrees closely when started
   from the identical rounded state, but this does not establish the impact
   of a boundary difference on a complete decoder.

   Compiling the candidate with `--fmad=false` was a targeted operation-order
   screen, not a new default: it still failed the 0.001 gate, and candidate
   replay versus its own rounded prefix also reached 0.001953. This builds
   only the candidate PTX with contraction disabled; replay still uses the
   existing checked-in kernel. A further fixed-input operand comparison showed
   that differences already exist on the first row, before recurrent paths can
   accumulate: at layer 0, max decay/key/delta deltas were approximately
   1.19e-7 / 1.49e-7 / 5.01e-6; all three captured layers showed differences
   in each operand. Later rows also depend on different preceding states. This
   does not establish a unique operation to change, nor does it justify
   assuming either implementation is universally more accurate.

   **Decision:** stop the scan prototype here rather than chase a single
   rounding-midpoint element. It has not passed the predetermined 0.001
   packed-parity screen, has not been benchmarked, and remains test-only; do
   not promote or silently relax the gate. Resume only with a specific
   numerical approach and additional captures, or an explicitly approved
   alternative acceptance criterion. Continue the independent non-MTP decode
   performance work and Qwen4 pilot. Artifacts
   `gdn-prototype-boundary-attribution`, `gdn-prototype-no-fma`, and
   `gdn-prototype-operand-attribution`.
   Driver, generation, and test instructions are in
   [the testing guide](docs/testing.md#packed-mtp-rollback-on-cuda). The first
   synthetic validation wrapper falsely rejected racecheck's different
   zero-hazard summary format; its saved log confirmed completion and zero
   hazards.
2. **Measure fixed work, then serving.** Compare identical verification blocks
   without detailed profiling. If faster, run a matched, unprofiled serving
   comparison on high-, medium-, and low-acceptance prompts. Record decode
   latency and throughput, GPU and host memory, output IDs, and acceptance and
   cooldown counts. Stop if the gain disappears in serving or low-acceptance
   performance regresses.
3. **Keep the promotion gate separate.** A passing scan prototype is not
   packed/eager serving parity. Before changing defaults, extend fixed-history
   and serving coverage and distinguish near-tie flips from disagreements
   where the reference has a clear logit lead. Keep the bicycle fixture as a
   regression probe, not a requirement to explain every near-tie.

### Upstream-aligned architecture and import roadmap

Keep the Rust server and existing `Decoder` contract. Treat upstream as a
pinned reference for checkpoint semantics and kernels, not as the runtime.
Preserve the CPU-default build, original EXL3 weights, and model-free default
tests. Follow the [native dependency boundary](#project-scope) for every port.
See [AGENTS.md](AGENTS.md) and the [porting guide](docs/architecture.md#porting-an-upstream-text-architecture).

1. **Freeze the Qwen3.5 baseline.** Record revision, checkpoint hashes,
   input IDs, precision, and backend settings. Capture eager prefill and
   continuation logits, greedy output, throughput and peak VRAM. Gate on
   reset, independent sequences, chunked advance and snapshot continuation.
   **Baseline captured at `3665a97`:** `decoder_baseline_contract` checks
   synthetic hybrid Qwen3.5 through `Decoder`, including cross-instance
   restore and continuation logits. On the RTX 5060 Ti, packed
   `qwen3.5_2_4bpw`, context 1024, 4 threads, FP16 recurrent state, FP16
   activations and KV, eager (`EXLLAMA_CUDA_GRAPH=0`), fixed prompt IDs
   `[9419,11,1814,0]` and continuation IDs `[198,64,65,66]` produced full
   prefill and four continuation logit vectors. Cross-instance restore
   matched continuation logits exactly. Host artifact:
   `C:\\Users\\fakez\\exllama-ab\\g7-baseline-logits.json`, SHA-256
   `ab98d33a1a8b03ce38a3ab65cf98e50aefd03c3f9f7f1636300da7e30bb9e103`.
   Checkpoint SHA-256: `model.safetensors` `66d1f5e12a97b9c6d937ad7ba7888785f8a3f23728274f0a833f6b8d0de9caa9`;
   `config.json` `e69a2d4ce0fe6f2c59919263fcb48e3f21d6c5c9f17c4f1000d1d29196efb447`;
   `tokenizer.json` `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.
   One warmup plus three 96-token greedy HTTP requests measured decode
   41.74, 41.29 and 41.98 tok/s (median 41.74), prefill 0.11, 0.04 and
   0.56 s, and sampled peak 2245 MiB (12 MiB idle). Outputs, token IDs and
   top logprobs are in `C:\\Users\\fakez\\exllama-ab\\g7-baseline`.
   These single-run throughput numbers are a comparison baseline, not a
   before/after benchmark. Keep the graph fix separate from this baseline.
2. **Remove the Qwen-specific decode-batch seam.** Keep leases, scheduling,
   sampling and streaming in the engine. Have the runtime offer optional
   grouped forward with singleton fallback; check lane compatibility before
   mutation. Runtime owns physical KV, recurrence, rollback and graph/scratch
   lifetimes; snapshots remain opaque. Exit when the engine no longer
   downcasts to Qwen and singleton/ragged, incompatible-lane, isolation and
   cross-instance restore tests pass without an unexplained baseline regression.
   **Implemented:** `Decoder::decode_batch_fn` supplies an optional model-owned
   grouped forward; the dispatcher rejects missing or mismatched capabilities
   before invoking it, and Qwen validates all lane weights and context before
   mutation. Synthetic grouped and incompatible-weight tests, the real CUDA
   ragged fixture, and cross-instance baseline restoration pass. Fixed-token
   real-model full-logit JSON matched the frozen baseline SHA-256 exactly.
   A single matched 2B packed two-request CUDA run (32 tokens/lane, eager)
   measured 61.38 → 61.60 aggregate tok/s, 30 → 31 grouped steps, with greedy
   token parity in each run. Logs: host `g7-batch-before.log` and
   `g7-batch-after.log`; one pair is a smoke-level performance comparison.
3. **Rehearse one upstream fix, independently of model work.** Candidate:
   upstream recurrent-slot allocation rollback fix
   [`b0c700ceaf1a44c30920c922a94efdd4d43e4f65`](https://github.com/turboderp-org/exllamav3/commit/b0c700ceaf1a44c30920c922a94efdd4d43e4f65),
   `exllamav3/cache/cache.py` SHA-256
   `e7288489d9bd09dde05ef97bc386564eb1f1515db183d87a5e886e89304e2211`.
   **Correctness fix:** the former persistent CUDA FP16 arena never released
   slots, reused a lane's row across linear layers, and substituted slot zero
   on exhaustion. It is removed: each batch packs the current layer's lane
   states into a fresh pool and commits independent zero-offset state copies.
   This eliminates persistent slot acquisition, exhaustion, and recycling;
   it is not an upstream-style persistent arena. The synthetic CUDA fixture
   `cuda_compact_multilayer_ragged_decode_matches_eager` checks two linear
   layers, swapped lanes, different positions and singleton continuation.
   The packed 2B two-request 32-token harness with
   `EXLLAMA_BENCH_RECURRENT_FP16=1` measured 85.65 aggregate tok/s, 32 grouped
   steps, and greedy parity against independent execution. Previous
   `g7-batch-after.log` / `g7-batch-fixed.log` measurements used FP32 recurrent
   state and therefore do not benchmark the changed compact path; no matched
   before/after compact performance claim is made. Host log:
   `g7-batch-fixed-fp16.log`. The upstream fix inspired the lifecycle audit;
   no upstream code was copied.
   Pin the full upstream SHA, source paths/hashes, license, local patches, ABI and layout,
   and artifact generation flags/hashes. Review source, adapter and PTX
   together; retain the previous known-good pin. Run locked CPU/GPU suites,
   assemble changed PTX with `ptxas -arch=sm_80`, and confirm actual dispatch
   with serial CUDA parity and matched A/B. Version or invalidate incompatible
   persisted state. Then review upstream periodically and on urgent fixes.
   **Separate kernel import rehearsal:** the upstream FP32 mul1 GEMV extraction
   at `01194eba7a506a160ec9e05c8e172f2361a0b519` is now staged behind
   `EXLLAMA_UPSTREAM_FP32_GEMV=1`; provenance, local launch/workspace
   divergences, guards and PTX regeneration are in `third_party/exllamav3/README.md`.
   It is a real source import, distinct from the lifecycle fix above. Synthetic
   CUDA and real 27B QKV parity tests pass; the serial CUDA suite passed
   47 tests, 8 ignored. It is not a full upstream GEMV port or a default.
4. **Pilot one additional text family.** Pinned-source reconnaissance at
   upstream `01194eba7a506a160ec9e05c8e172f2361a0b519` (2026-12-17;
   source audit only, not a component import):
   - `exllamav3/architecture/qwen4_exp.py`, SHA-256
     `4714e29f6a001ce7dd81edb7099bc026013961b491ab0486d387d6d98b4fc6eb`,
     registers dense `Qwen4ForCausalLM` / `Qwen4ForConditionalGeneration`
     and MoE `Qwen4MoeForCausalLM`, `Qwen4MoeForConditionalGeneration`,
     and `Qwen4ExpForConditionalGeneration`. Its Qwen4 path includes QSA,
     gated-residual streams, GDN and PLE; it is not a Qwen3.5 alias.
   - `exllamav3/architecture/inkling2_loop.py`, SHA-256
     `b67b1ba66b12f9fd504d086a2569b7dcc10b3c013736a7522706a12c2c75948c`,
     registers `Inkling2LoopForConditionalGeneration` and implements looped
     layers, relative bias, causal convolutions and MoE. Its source describes
     NVFP4 / MXFP8 expert tensors; checkpoint-specific weight handling needs
     audit, with no requantization without approval.
   - **Checkpoint availability audit (2026-12-17):** the host's EXL3 model
     directory has neither candidate; external repositories exist but have not
     been downloaded or run. [Inkling 2 Mini EXL3 4.0 bpw](https://huggingface.co/peasantsmith/Inkling-2-Mini-exl3-4.0bpw)
     revision `ecafef0e6816b333a42ca5b95e8daa8dcbd212bf` declares
     `Inkling2LoopForConditionalGeneration`; its two safetensors total about
     14.58 GB decimal, and its card requires ExLlamaV3 1.6.9+. On the 16 GiB
     CUDA host this leaves uncertain room for state and scratch. [Qwen4 35B
     A3B EXL3 v2 16GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB)
     revision `6866645ee44b889c9a417d84dd586057f53d7ca3` declares
     `Qwen4MoeForConditionalGeneration`; its two main shards total about
     14.66 GB decimal plus a 10.56 GB ngram embedding file. Its card claims
     12.03 GiB GPU text weights and 9.84 GiB host table with stock upstream
     1.7.1+; this is a publisher claim, not validation on our host. It calls
     the format EXL3 v2, so quantization/layout compatibility must be checked.
     The host reports 16,311 MiB GPU and about 40 GiB system RAM; disk free
     on D: was about 176 GB decimal. No runtime, shard-header, tensor-format,
     tokenization, or pinned-upstream oracle parity has been verified for
     either checkpoint. The host's existing Qwen4 NVFP4 model is not an EXL3
     fixture; don't convert it without approval.
   - **Selected pilot:** owner approved Qwen4 MoE and the checkpoint download
     to `F:\\exllama.rs\\Qwen4-35B-A3B-EXL3-v2-16GB` on 2026-12-17. Download
     completed at pinned revision `6866645ee44b889c9a417d84dd586057f53d7ca3`.
     Header audit: `Qwen4MoeForConditionalGeneration`, 40 decoder layers,
     hidden size 2048, 256 experts, 8 routed experts/token, QSA indexer budget
     2048 and four gated-residual streams. Main shards contain 77,843 and
     50,175 tensor entries; the separate ngram embedding contains 132. Shard
     SHA-256s in order: `fc905b4b9fa552e844afdf670859df00068c1de74ed56b6f460fa26cf41a1b6d`,
     `a159b427445ea7ac97945b6b4a24e5277a2920cd34c7af02d892979f95f4aac5`,
     `af10c94748985f4458b7cf656f3aba6416d189ec3e8c4cb0534db2a479b5627d`.
     `config.json` SHA-256 `afc073c4609dd6d178a7841559d4a9dd951bb7d6fca4d27b059ce47e2a18fb02`.
     Full header audit is on the host at `C:\\Users\\fakez\\exllama-ab\\qwen4-audit.log`.
     Tensor names and dtypes were inspected, but format/loader compatibility,
     oracle fixtures, and runtime fit remain unverified. The host's existing
     development venv has ExLlamaV3 1.6.7, below the checkpoint card's 1.7.1+
     requirement. With owner approval, the host's existing
     `C:\\Users\\fakez\\exllama-ab\\venv` was upgraded from 1.6.7 to an
     editable install of ExLlamaV3 1.7.4 at pinned source revision
     `01194eba7a506a160ec9e05c8e172f2361a0b519`, in workspace
     `C:\\Users\\fakez\\exllama-ab\\qwen4-oracle` (source ZIP SHA-256
     `f79dbd602aad3a4de80feebb1e586f78649f51b3f53ef749ab141deb2f8279c0`).
     `pip check` passes; this is not a dependency-locked environment. The
     pinned JIT CUDA extension build completed in the workspace's separate
     `torch-extensions` directory. The pinned source imported and loaded the
     selected checkpoint on the RTX 5060 Ti. With `EXL3_GRAPHS=0`, fixed IDs
     `[9419,11,1814,0,198,64,65,66]`, a 2048-token cache, and full-vocabulary
     logits at positions 3–7, three fresh-process runs produced identical JSON
     SHA-256 `8e4d77b4646da9c57b633f46be8a34f1ace0cd5e046747bc40acfa78a49776a7`.
     The artifact and run logs are in the oracle workspace; the reproducible
     opt-in driver is `tests/qwen4_upstream_oracle.py`. This establishes one
     upstream baseline, not Rust parity or comprehensive oracle coverage.
     Loader audit: the main shards expose EXL3-style `.trellis`, `.suh` and
     `.svh` tensor families, but matching names do not prove their metadata or
     quantization semantics are supported; the separate ngram shard includes
     128 I16 tensors and I64 offsets. The current dispatcher explicitly rejects
     Qwen4; a model-free test protects that fail-closed behavior until a real
     decoder is added. Synthetic tests in `src/model/qwen4_fixture.rs` now
     check selected config geometry, layer kinds and the exact dtype/shape of
     one 2.5-bpw expert's trellis, sign vectors and scalar `mul1`; they reject
     malformed examples. These are metadata-only fixtures, not a production
     loader or validation of all quantization variants. The opt-in
     `qwen4_real_shard_header_fixture` now reads all three downloaded shard
     headers with the production safetensors parser, checks tensor counts and
     indexes the checkpoint; it parses and loads one selected expert's packed
     2.5-bpw components through `PackedUpload`. The host fixture passes. This
     is not full-checkpoint or ngram-format validation. A fixed-input real
     checkpoint expert (`layers.0.mlp.experts.0.down_proj`, 512→2048,
     2.5 bpw/mul1) was compared with pinned upstream CUDA `exl3_gemm`: Rust
     host F32 dequantize/matmul vs upstream FP16 output max absolute delta
     0.00467 (threshold 0.02). The opt-in fixture is
     `qwen4_real_expert_matches_upstream`; the development-only oracle driver
     is `tests/qwen4_upstream_expert.py`. This covers one tensor and input,
     not all quantization variants or GPU decoder parity. Next validate those
     formats against upstream and implement eager decode
     with per-operation parity before adding serving features. The test-only
     Qwen4 PLE n-gram hash reference (`qwen4_ngram_segments_and_geometry`)
     reproduces the pinned upstream Torch implementation for a synthetic EOS
     boundary case. `qwen4_ngram_row_matches_pinned_upstream` reconstructs a
     synthetic 128-element 4-bit PLE row (including tail-biting wrap, FP16
     scale and bias) against a checked-in fixture generated by
     `tests/qwen4_upstream_ngram.py`. The staged Rust row decoder also matched
     upstream exactly (max absolute delta 0) on the first real 4-bit row and
     head bias of layer 1 in the downloaded checkpoint. A staged streaming
     table reader indexes and validates the real 128-shard PLE table and its
     auxiliary tensors. Combined hashing, streamed row lookup and decode match
     pinned upstream exactly on four fixed tokens (including a synthetic EOS
     boundary), 16 heads and real checkpoint rows; the opt-in oracle driver is
     `tests/qwen4_upstream_ngram_lookup.py`. Synthetic tests cover shard
     boundaries and malformed metadata. These components are compiled but not
     connected to dispatch; batching, decoder integration, wider real-row
     coverage and end-to-end parity remain unimplemented. A staged scalar
     gated-residual mix/apply reference matches the pinned upstream FP32
     `_mix_ref` on a synthetic fixture; real weights, GPU kernels and decoder
     integration remain unvalidated.
     Upstream license file SHA-256 at the source revision:
     `27a32b6263fcd96c79d3beeecf221c4366780bdf15ad51986f48650bd7369bff`.

   Audit exact architecture IDs, upstream source, real checkpoint headers,
   and fixture/device availability before scheduling further families. Vision
   tower support does not establish text decoder support. Start with load,
   eager prefill/decode and continuation parity; prefer CPU-first when
   feasible, otherwise explicitly gate unavailable backends. Add batching,
   graphs, speculation and chat or vision behavior separately. Exit when
   the pilot requires no HTTP or scheduler changes and unsupported
   combinations fail clearly.
5. **Extract what both families actually share.** Reuse EXL3 loading,
   projections, attention or state machinery where the second port proves
   the interface. Do not build a universal layer graph in advance. Keep the
   row-major GDN ring unless a specific upstream import justifies switching;
   if so, treat the layout change as a separate port with persistence,
   rollback, recapture and performance gates.

Still to decide as relevant: supported combinations in the matrix, import
cadence, acceptable benchmark regressions, and migration vs invalidation of
incompatible SSD state.

### Upstream-aligned Qwen3.5 decode: benchmark-driven port plan

**Goal:** close the measured decode and VRAM gap against pinned ExLlamaV3 while
preserving the native Rust server, CPU-default build, original EXL3 weights,
`Decoder` ownership boundary, and fail-closed fallback. **Recurrent-state
policy:** FP16 remains the GPU default; FP32 is an explicit opt-in for
precision diagnostics and test cases, not a proposed serving default. Keep
`--recurrent-state-dtype fp32` available for those comparisons. The matched direct
benchmark in G5 shows a gap, not its cause: do not assume the row-major GDN
ring, graph capture granularity, or any single kernel is responsible. Work in
small independently reversible imports and retain the current eager path as a
known-good fallback until each replacement passes its gates.

**Current execution tranche (reprioritized after grid investigation):**

- **No default promotion yet.** The opt-in 4-bpw/mul1 import with explicit
  splits showed short-run 27B gains at splits 4/8 but a 2B regression, plus
  27B greedy drift and split-4 run-to-run variation. These are limited,
  single-lane measurements, not a universal shape policy or a default decision.
  Keep `EXLLAMA_UPSTREAM_FP32_GEMV=1` opt-in, its current graph fallback, and
  the existing eager kernel. Keep FP16 recurrent state as the GPU default.
- **Bounded repeatability finding; do not block throughput work.** Baseline
  autotuning can select different GEMM grids, changing rounding and a near-tied
  token; controlled and isolated evidence is recorded below. This is not a
  proven kernel bug, general accuracy failure, or explanation for the measured
  performance gap. Keep this evidence when interpreting parity A/Bs; do not
  attribute every token difference to an imported kernel or call it wrong
  without an independent reference. Further exhaustive split/replay and
  fixed-grid investigation is deferred unless a specific regression, safety
  issue, benchmark interpretation, or promotion gate requires it. Workspace
  ownership and stream-isolation checks remain mandatory before adopting a
  new workspace or kernel. **Prior progress:** on one real 27B layer-0 QKV input, baseline and split 4 each
  produced bit-identical F16 and F32 outputs across 100 repeated launches in
  each of two fresh processes, with the outputs also matching across processes.
  A synthetic four-thread/four-stream split-4 fixture passed 64 independent
  launches per stream against a host reference, and the synthetic split
  fixture alternates inputs across 16 fresh-workspace launches for each split.
  This covers isolated projections, not the entire decoder or allocator.
  In serving, one prompt repeated six times in each of three fresh processes
  produced stable IDs per mode (18/18 baseline, 18/18 split 4), though top
  logprobs differed across processes. With three prompts interleaved twice per
  process, **baseline itself** produced two different completions on two
  prompts across three fresh processes, each divergence at a near tie; split 4
  happened to remain stable in that run. Thus the earlier split-4 A/B variation
  cannot be attributed to its workspace from these data. A separate
  teacher-forced full-logit replay of the first near-tie was numerically identical
  across three fresh processes within each mode, but differed between modes
  (max/RMS 0.04883/0.005499). These cases do not prove general determinism or
  rule out a split race. Host artifacts `gemv4-repeat-serving`,
  `gemv4-repeat-mixed` and `qwen4-oracle/{qkv-repeat-*,serving-repeat-*}`;
  analyzers `tests/qwen35_repeat_summary.py` and
  `tests/qwen35_compare_serving_probe.py`.

  A follow-up used the scratch server left by the PTX-target build, which was
  the **sm_120** variant; this run is labeled accordingly rather than treated
  as the checked-in-sm_80 baseline. Three fresh processes each issued three
  repeats of three 128-token prompts (27 completions total), FP16 activations
  and recurrent state, with five top logprobs. Every prompt had one unique ID
  sequence and one unique logprob-entry sequence both within each process and
  across all nine runs per prompt. These completions also matched the earlier
  sm_120 run 0, while earlier sm_120 run 1 had differed at prompt 1/token 70
  and prompt 2/token 29. Thus this sample shows stable within-process repeats
  but does not explain the intermittent fresh-process variation. Artifacts
  `baseline-repeatability`; analyzer
  `tests/qwen35_repeatability_summary.py`. The PTX build harness initially
  left that sm_120 executable in the normal scratch target directory; it now
  uses per-architecture external `CARGO_TARGET_DIR` directories and preserves
  the normal release server and build log. The normal scratch server was
  rebuilt from the restored checked-in PTX (SHA-256
  `5cdbcc65d4ce4c3faa200c9732441b11aba7d77ecf0eb1a09ac9c4044c721fa0`);
  the original baseline executable was later restored and hash-verified.
- **Performance priority: upstream-style shape selection and workspace reuse.** Profile
  the pinned upstream occupancy/shape and k-split selection on supported
  devices, including actual dispatch, shared memory, workspace lifetime and
  fallback. Prototype an opt-in guarded policy and safely owned reusable
  workspace; prove no counter leaks, stale partials, cross-stream/instance
  aliasing or unsafe reclamation before benchmarking. Compare against both
  explicit splits and the current baseline with matched throughput, latency,
  output parity and peak/transient VRAM. Keep unsupported devices, shapes and
  memory conditions on the existing path. Do not silently make a fixed split
  or the current experimental kernel the default.
- **2B MCG projection dispatch screen (new):** on the 2B 4-bpw MCG
  checkpoint, two interleaved fresh processes per implementation compared four
  real weights with the same FP16 inputs. All four Rust outputs matched pinned
  upstream elementwise in both paired runs (JSON values; signed-zero bits were
  not checked). Upstream reported dispatch 90
  (QTIP); a separate CUDA activity trace confirmed its actual GEMV kernel and
  grid. A separate Rust diagnostic confirmed CFG 0, cooperative launch,
  512 threads, and the same grids: 72 blocks for 2048→6144 and 64 blocks for
  2048→2048 and 6144→2048. The symbols differ because the vendored Rust
  kernel has an extra `COOP` template parameter; both selected the bounded
  narrow instance. This is projection-level evidence, not proof of identical
  full-forward behavior. The repeated event medians changed direction between
  processes: for example, 2048→6144 upstream allocated-output/Rust was
  23.9/33.3 µs in one run and 30.3/25.6 µs in the other. Upstream reuses
  input scratch while Rust allocates it; weights are hot and event spans can
  include host-submission and allocator effects. There is no defensible
  kernel-speed or serving-speed claim from this sample. The initial upstream
  attempt failed before running because the prebuilt extension was absent
  from `PYTHONPATH`; its log is retained, and subsequent runs explicitly used
  pinned extension SHA-256
  `c231080685ca439a93c35bc4ce2f8996ce43ccf21450534f9aa7d743fe2b7def`.
  Artifacts `mcg-2b-projection-screen` and `mcg-2b-upstream-kernel-trace`;
  diagnostic `tests/qwen35_mcg_dispatch_trace.py`.

  **Post-v0.22.0 matched decode screen:** on the RTX 5060 Ti (driver
  621.14), the release-validation CUDA test binary from `1985ca0` was run
  against pinned upstream `01194eba7a506a160ec9e05c8e172f2361a0b519`.
  The test executable SHA-256 was
  `923d88cafc41ba8a8470e77fb8f376a38e05df22a314d5cf21655af9e8d3a38e`;
  its identity comes from `release-0.22.0/serial-cuda.log`, not a fresh
  rebuild. A separate clean-source build was stopped during lengthy CUDA
  dependency compilation; it did not supply the measured binary. Both paths
  used the same 32 prompt IDs, 64 teacher-forced steps, full-logit host
  readback, context 1024, FP16 recurrent state, and graph-disabled settings
  (`EXL3_GRAPHS=0`, `EXL3_BC_GDN=0`, `EXL3_BC_ATTN=0`, Rust eager). This
  explicitly disables upstream BC components and should not be compared as
  upstream default graph performance. Rust used FP16 packed activations.
  One instrumented eight-step trace and two monitored fresh-process controls
  per model and implementation completed; the 2B also had three unmonitored
  fresh-process controls per implementation. The trace collector reported zero
  dropped records. These are direct-decode results, not serving benchmarks.

  On `qwen3.5_2_4bpw`, the three **unmonitored** last-56 Rust rates were
  44.47/47.08/45.45 tok/s versus upstream 81.02/85.30/93.94. On
  `qwen3.8_27B_3bpw`, the two monitored last-56 Rust rates were 20.74/20.71
  versus upstream 26.00/25.94. First-step initialization was excluded; for
  example 27B Rust's first decode took about 8 s. The separate memory
  sampling and CUPTI runs must not be interpreted as unperturbed timings.
  All 64 2B predicted IDs matched across the unmonitored controls, the two
  monitored controls and trace in each implementation, and across the first
  monitored controls. Position-6
  full-logit max/RMS Rust-versus-upstream differences were 0.03906/0.00671;
  within each implementation the profiled and first control logits were
  identical. On 27B, Rust's second control and trace disagreed with its first
  control at predicted index 6, and the first Rust/upstream controls differed
  at index 23. Position-6 max/RMS Rust/upstream difference was 0.52539/0.07305;
  Rust profile versus first control max was 0.02344. These are fixed-history
  predictions, not autoregressive parity, and variation prevents an exact
  parity claim or attribution to profiling.

  Rust's **exact MCG head dispatch was confirmed** on 2B: eight
  `mcg6_exact_head_dot` activities summed to 90.94 ms over the trace, versus
  7.65 ms for eight upstream 6-bpw head GEMM activities. They differ in
  arithmetic and output; the fast GEMM remains a numerically different opt-in,
  not a replacement justified by this trace. The same trace recorded
  Rust/upstream 5,048/2,816 kernels and 203,120/41,888 CUDA API activities;
  Rust recorded 6,728 async allocations and 13,456 event creations. On 27B the
  respective counts were 13,336/7,968 kernels, 544,056/113,304 API activities,
  17,824 Rust async allocations and 35,648 event creations. Upstream reported
  no driver memory records in either trace; that does not prove no framework
  allocations. CUPTI affected 2B's measured eight-step window: first
  control/profile was 20.28/29.51 ms per token Rust and 12.86/17.42 upstream;
  for 27B it was 48.27/49.59 and 38.52/39.29. Kernel durations may overlap
  and API counts do not establish causal wall-time costs.

  As a **bounded gap diagnostic**, merging recorded kernel intervals between
  the first kernel start and last kernel end gave 108.38/98.36 ms without a
  recorded kernel for Rust/upstream on 2B and 55.21/28.31 ms on 27B, across
  the eight profiled steps. These spans include step boundaries, full-logit
  transfers and unrecorded GPU work; the collector lacks per-step timestamps,
  stream identities and memcpy/memset activities. They are not GPU-idle or
  launch-starvation measurements. Separate process-tree memory screens sampled
  whole-GPU peaks Rust/upstream 2213/1393 MiB on 2B and 15239/13839 MiB on
  27B; maximum sampled process-tree private memory was 3116/4532 MiB and
  16401/18372 MiB respectively. Sampling can miss peaks; summed process-tree
  working sets can double-count shared pages. Other monitored 2B runs sampled
  upstream at 1441 MiB and 27B at 13989 MiB. Upstream's complete device/host
  placement was not independently audited in these runs, so the GPU-memory
  difference is not an allocation-by-allocation comparison. No allocator
  high-water or comparable full allocation timeline was measured.

  **Decision:** keep all defaults unchanged. The exact head is still the
  dominant identified 2B kernel, but its faster existing GEMM alternative has
  already failed sampled-parity promotion. The large Rust allocation/event
  counts persist after the head change and scale to 27B, so the next bounded
  non-MTP experiment should attribute their call sites and lifetimes, then
  test reuse for one safely owned scratch/output allocation if justified.
  Prove cross-stream/instance isolation, graph and async lifetime safety, and
  absence of stale partials before repeated matched direct and serving A/Bs;
  do not infer a speedup from counts or broaden the head promotion gate. Add
  per-step activity/copy/stream instrumentation before claiming launch gaps.
  Artifacts and drivers are on the host under `v022-post-head-profile`,
  `v022-post-head-profile-27b`, `v022-post-head-unmonitored`, and
  `v022-post-head-memory[-27b]`; the monitored upstream host-memory numbers
  from the first profiling driver measured only the Python launcher and must
  not be used. The later memory driver samples the whole child process tree.
  The 2B safetensors SHA-256 was
  `66d1f5e12a97b9c6d937ad7ba7888785f8a3f23728274f0a833f6b8d0de9caa9`;
  the 27B shard hashes were
  `3d2f6b629497e42bbe9d39aa91b29be25cfba61a4a3f8115936f5e96a03decf0` and
  `54e93ae93c2701f8a01e520335af98761e5d00a5db63b5dd023d1af1b95d4d33`.
  The 2B config/tokenizer hashes match the frozen baseline above; 27B
  config/tokenizer SHA-256s were
  `aa3d90898bfaf408f5f4534353c1b9024b96e3e60392018b2ea0e9c482cbc062` and
  `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`.
  Selected run settings are in the host metadata; upstream extension SHA-256 was
  `c231080685ca439a93c35bc4ce2f8996ce43ccf21450534f9aa7d743fe2b7def`.

  **2B whole-forward CUPTI and head candidate:** a development-only CUPTI DLL
  captured the same eight teacher-forced decode steps in pinned upstream and
  Rust, with FP16 state/activations and graphs disabled. Profiled IDs and
  position-6 logits matched each implementation's unprofiled control; the
  controls' 64 host argmax IDs also matched across implementations. One
  process per case: profile/control ms per token were upstream 7.62/6.00 and
  Rust 28.99/21.99, so instrumentation substantially perturbs timing. The
  trace recorded upstream/Rust 2,192/5,048 GPU kernel activities, and
  22,496/203,120 CUDA driver/runtime API activities over eight steps; Rust
  included 6,728 async allocations and 13,456 event creations. Upstream
  reported no driver allocation records in this warm window; that is not
  evidence of zero PyTorch allocator activity or equal buffer ownership.
  Activity durations may overlap. The Rust trace contained one
  `exl3_packed_single` kernel per token, grid 970, totaling 106.6 ms over
  eight steps. Checkpoint metadata identified the 2048→248320 LM head as
  6-bpw MCG; the 970-block grid matches its output width. The default Rust
  eager GEMM dispatcher excludes MCG 6-bpw, so this head takes the generic
  packed fallback; upstream activity showed one specialized 6-bpw MCG GEMM
  per token. This makes the output head, not ordinary MCG QTIP dispatch, a
  concrete optimization target for this checkpoint. The collector's zero-drop
  summary was verified; traces are not serving throughput or exclusive costs.
  Artifact `decode-cupti-2b`, analyzer `tests/qwen35_cupti_summary.py`.

  A **test-only**, shape-restricted candidate routes that head through the
  existing FP32-output, shape-3 batched GEMM and casts to FP16; no runtime
  dispatch changed. Two real-weight hot-input runs showed fallback/candidate
  medians 13.40–13.41/0.977–0.978 ms; upstream F16 was 0.961–0.963 ms.
  Candidate and upstream argmax matched on that input; max absolute difference
  was 0.0004883 and 63,445 output values differed. Event spans have unmatched
  scratch lifetimes and do not establish serving speed. On 32 captured real
  decoder activations from fixed token history, all candidate/fallback host
  argmax IDs matched in both processes, but full logits differed (max 0.015625,
  max RMS 0.001170). A separate unprofiled matched 64-step teacher-forced
  whole-decode screen (two processes per leg, same test binary, graphs off,
  FP16 state/activations) measured last-56 means **41.00 vs 87.29 tok/s**;
  all 64 host argmax IDs matched, while the position-6 full-logit snapshot
  differed at 126,226 entries (max 0.0078125, RMS 0.000915). Sampled GPU
  peaks were 2213 vs 2219 MiB, not allocator high-water marks. Candidate
  dispatch was verified 65 times per process. This is a fixed teacher-forced
  direct benchmark, not autoregressive serving or a default-promotion result.
  Artifacts `mcg-2b-lm-head-screen`, `mcg-2b-lm-head-history`, and
  `mcg-head-whole-decode-ab`; analyzers `tests/qwen35_mcg_lm_head_summary.py`
  and `tests/qwen35_mcg_head_decode_summary.py`. Test binary SHA-256
  `bfcd7760e075b5de4c3f741bd6a4b7853ab825465c1ec04a9aa6d7ec8ce5040f`.
  An experimental production opt-in, `EXLLAMA_MCG6_HEAD_GEMM=1`, now routes
  only the measured FP16 CUDA 2048→248320 6-bpw MCG head through that GEMM.
  Dense heads, other geometries/dtypes and explicit exact/INT8 overrides
  retain their previous paths. An immediate dispatch failure disables the
  candidate process-wide and uses the existing fallback; asynchronous CUDA
  errors remain errors. When this head can dispatch, the flag conservatively
  disables whole-decode and MTP verification graphs. Unsupported heads and
  explicit exact/INT8 overrides no longer trigger that restriction. The existing generic
  fallback is unchanged when unset. CUDA tests cover narrow eligibility,
  injected-failure fallback, graph policy, and 96 queued synthetic GEMMs across
  four streams (memcheck zero errors); the serial CUDA suite passed 58 with
  28 ignored.

  On the same 2B model, unprofiled autoregressive serving with two fresh
  processes per leg and three 128-token prompts averaged **41.42 vs 92.28
  tok/s**; all six paired token-ID sequences matched. Sampled whole-GPU peaks
  were 2245 vs 2251 MiB. Sampled process private peaks were 3242 vs
  3267–3286 MiB; working-set samples varied 892–1091 MiB baseline vs 927–938
  MiB candidate. These are whole-process samples, not allocator high-water
  marks. Two independent concurrent requests, two processes per leg, averaged
  **42.57 vs 93.07 aggregate tok/s**, all four paired ID sequences matched,
  and sampled peaks/retained device usage were 2277 vs 2283 MiB. The one-call
  dispatch marker proves the candidate ran, but not how many grouped steps
  used it; the concurrent test explicitly used independent lanes, not grouped
  decode. Artifact `mcg-head-optin/{serving-final,concurrent-final}`; analyzers
  `tests/qwen35_mcg_head_serving_summary.py` and
  `tests/qwen35_mcg_head_concurrent_summary.py`; server SHA-256
  `b56db84b18194df0b23d236f300cd1f44dcabc5b69b08a1d97ec810492ac754b`.
  The earlier test-only 32-activation comparison found logit differences.
  These short one-checkpoint A/Bs justify an experimental option, not default
  promotion: broader logits, prompts, contexts, devices, grouped decode and
  memory lifetime/peak tests remain open. Original scratch binary and build
  log restored.

  **Follow-up gates after `e7b1f8e`:** one 1,886-token prompt (context 4096,
  two fresh processes per leg) averaged 42.22 vs 88.70 decode tok/s; both
  paired 128-token ID sequences matched and sampled GPU peaks were 2309 vs
  2315 MiB. Two grouped requests averaged 82.15 vs 85.70 aggregate tok/s in
  two processes per leg, with all four paired sequences matching. At least one
  two-lane grouped step was logged in each process; the fraction grouped is
  unknown, and the head dispatch marker may be from warmup/eager work, so do
  not attribute the grouped rate difference to this option. The grouped head
  itself uses the existing batched path. Artifacts `mcg-head-next-gates`;
  analyzer `tests/qwen35_mcg_head_gates_summary.py`.

  A second 2B checkpoint, `qwen3.8_2` (8-bpw text weights), was initially
  assumed unsupported, but metadata shows its head is the same eligible
  2048→248320 6-bpw MCG layout. The outer validation wrapper therefore failed
  its *incorrect* expectation of no candidate dispatch; the actual serving
  runs completed and their logs were preserved. Dispatch was confirmed, all
  six paired 128-token ID sequences matched, and mean decode was 36.76 vs
  70.33 tok/s, sampled peaks 2885 vs 2891 MiB (two fresh processes per leg).
  Artifact `mcg-head-unsupported-2b` (directory name reflects the mistaken
  assumption), analyzed with `tests/qwen35_mcg_head_serving_summary.py`.
  A genuinely unsupported 27B checkpoint showed no candidate dispatch or
  failure in one process per leg, graphs off; sampled peaks were 15367 MiB.
  Two of three 64-token ID sequences matched; the third differed at token 29,
  a previously observed 27B baseline near tie. This single-run difference is
  not evidence of candidate execution or of general parity. Artifact
  `mcg-head-unsupported-27b`. Real-head opt-in tests also confirmed the exact,
  INT8 and FP32-input overrides retain their original path and produce the
  direct fallback result. Scratch server restored after every run. These are
  still limited screening gates; no default promotion.

  **Broader promotion screen — sampled parity blocks the GEMM default.** On
  the RTX 5060 Ti, 12 diverse prompts and two fresh processes per leg on each
  eligible checkpoint produced 48 paired greedy completions with matching IDs.
  Mean single-request rates were 42.25→90.37 tok/s (4-bpw checkpoint) and
  36.56→69.55 (8-bpw checkpoint). A 5,916-token prompt in context 8192,
  two runs per leg, matched all four 128-token pairs and averaged 42.86→95.52
  and 37.18→75.04 tok/s respectively. These are small, matched screens, not a
  guarantee for all prompts. A separate trace counted at least 128 real
  single-row head calls across warmup and two serving requests. Reconstructed
  greedy histories yielded 702+719 full-vocabulary comparisons with no host
  argmax changes; logits differed, max absolute 0.015625. On six captured
  activations per model, pinned upstream FP16 GEMM and candidate agreed on
  argmax, with max absolute 0.015625; candidate vs upstream FP32 output rounded
  to FP16 maxed at 0.0078125. These comparisons do not establish bit parity.

  At temperature 0.7 with seed 42, however, **4/12** and **2/12** prompt
  sequences differed in both repeats on the 4- and 8-bpw checkpoints. Each
  of the six first divergences was reproduced with the same device sampler,
  same RNG draw, identical replayed baseline history and *only* the head
  logits replaced; the baseline replay matched every prior sampled token.
  Thus this is a demonstrated consequence of the GEMM's numerical change, not
  merely a guessed near tie or evidence of an implementation error. The
  current output-parity gate is not met; do not make this GEMM the default or
  silently weaken the gate. Artifacts `mcg-head-promotion/{4bpw,8bpw}`,
  `sampling-{4bpw,8bpw}`, `*-sampled-replay.json`, `*-histories.json`, and
  `*-oracle.json`. The first fixture transfer failed before server startup;
  its preserved `4bpw-driver-attempt1.log` is not a measurement. The first
  sampled-replay compile likewise failed from a missing type annotation and is
  preserved as `4bpw-sampled-replay-attempt1.log`.

  The real 4-bpw head passed 32 queued launches across four independently created
  CUDA streams against serial lane outputs; Compute Sanitizer reported zero
  errors. In matched direct-decode pool snapshots, used bytes stabilized by
  step 8; at step 64 the candidate retained 0.25 MiB more used bytes on both
  checkpoints, while pool used/reserved high-water marks matched their baseline
  in two fresh processes per leg. These are one-runner CUDA-pool checkpoints,
  not whole-device peaks or long-duration leak proofs. The graph guard now
  checks whether this model can actually dispatch the candidate. A 27B
  unsupported-head graph A/B captured decode graphs in both legs and matched
  two 64-token ID sequences; sampled peaks were 15859 MiB. Real eligible-head
  and synthetic ineligible-head policy tests passed; the serial CUDA suite
  passed 58 with 34 ignored. Scratch server and build log were restored.

  **Separate exact-head experiment:** `src/mcg6_exact_head.cu` specializes the
  generic 6-bpw MCG dot while preserving its serial FP32 FMA order. It matched
  every FP16 output bit across 1,421 reconstructed-history activations on the
  two checkpoints and preserved the baseline sample at all six replayed GEMM
  divergence points. `sm_80` PTX assembly and real-weight Compute Sanitizer
  memcheck passed. A single-column prototype screened at 13.41→11.43 ms per
  head and 13.45→11.48 ms (hot weights, event spans, one process per model);
  two/four columns and loop-unroll/shuffle variants were not clearly better.

  This was first implemented as the **opt-in** `EXLLAMA_MCG6_EXACT_HEAD=1`
  for the same narrow FP16 CUDA head geometry, using checked-in
  `src/mcg6_exact_head.ptx`. If both head flags are set, exact takes priority;
  an immediate exact-kernel failure disables that path process-wide and uses
  the original fallback, not GEMM. Asynchronous CUDA failures remain errors.
  Unsupported heads, FP32 inputs, exact/INT8 overrides and disabled fusion
  retain their previous paths. An explicitly requested FP32 decode graph takes
  precedence over this FP16-only head. MTP verification graphs retain their
  existing eligibility: they use four-row target/tail operations, not this
  one-row head. Real-weight checks covered six
  captured inputs on each checkpoint, injected failure with both flags set,
  exact/INT8/FP32 overrides, and eligible/ineligible graph policies. An A/B on
  both checkpoints captured FP32 decode graphs with the option off and on;
  all eight paired 128-token outputs matched and the exact head did not run.
  This is a graph-priority screen, not proof of graph-long-replay safety. Four
  independent streams queued 32 real-head launches, all bit-identical to
  serial fallback references; nonzero-offset views of all five operands also
  matched. A model-free full-size synthetic trellis and four input patterns
  matched bitwise. Compute Sanitizer memcheck reported zero errors for all
  three tests. The latest serial CUDA suite passed 58 with 39 ignored.
  The first stream-test compile failed on an inferred integer type and is
  preserved as `exact-real-streams-attempt1.log`.

  In unprofiled serving at temperature 0.7 and seed 42, all 24 paired
  completions from 12 prompts/two processes per leg matched on each checkpoint
  (48 total comparisons across both); mean rates 41.04→45.20 tok/s and
  36.27→38.98 tok/s. A separate trace confirmed at least 128 exact-head calls
  during warmup plus two requests. For one 5,916-token prompt in context 8192,
  all four paired 128-token completions matched, with 42.51→47.58 and
  38.13→41.03 tok/s. A single generated PNG vision smoke on each checkpoint
  matched in both repeats; the CPU vision tower was initialized. Two
  independent concurrent 4-bpw requests matched all four pairs, aggregate
  42.58→47.00 tok/s. Grouped decode was observed with matching IDs, but the
  exact-head dispatch marker can be warmup/eager and does not establish a
  grouped-path benefit; aggregate rates varied across the two runs.
  Synchronized direct-decode default-pool used and reserved high-water marks
  matched baseline in two processes per checkpoint. A separate 2,048-step
  teacher-forced 4-bpw soak (context 4096, two fresh processes per leg)
  retained 2063.61 MiB used and 2080 MiB reserved at steps 8 through 2048,
  identically in all four processes; used/reserved high-water marks also
  matched, as did all 2,048 host argmax IDs per pair. This is roughly 45–49 s
  per process, not proof for all workloads or prolonged production serving.
  A 27B unsupported-head A/B
  captured graphs with and without the flag and matched two 64-token outputs.
  Artifacts are under `mcg-head-promotion/{exact-sampling-*,exact-long-*,
  exact-vision-*,exact-independent,exact-grouped,exact-pool-memory,
  exact-unsupported-graph}`. Baseline binary and build log were restored.

  **MTP interaction screen:** neither installed eligible 2B checkpoint has
  draft weights, so a scratch-only mixed fixture hard-links the unchanged
  4-bpw target checkpoint and adds a 39-tensor MTP shard extracted byte-for-byte
  from `yeasah/Qwen3.5-2B-exl3` revision
  `eb65bdf9b9db3a774b9a8a6ab45bcb80b9a233e2`. This is a mixed target/draft,
  not a claim that the draft belongs to the target checkpoint; no weights were
  requantized. Source LFS SHA-256
  `3081101ece35f5e9128b064dfa98ae3613356b155cabf01499b15400ad1d538a`;
  extracted shard SHA-256
  `7c9575fa027ba79de5e809578edfaa507ceb80f5abc6e291bcf4e48121fcc0c1`.
  Extraction used HTTP ranges, so the full source LFS hash was not independently
  verified; the extracted payload and transfer hashes were recorded. The
  opt-in extractor `tests/qwen35_extract_mtp_screen.py` reproduced the shard
  hash. With normal WDDM admission (no bypass), two processes per leg, temperature 0.7,
  12 prompts and 128 maximum tokens, all 24 paired completions **including
  full returned logprob entries** matched. Each process accepted 329/493 draft
  tokens across 174 packed target batches; mean 36.58→39.33 tok/s. A separate
  traced greedy run confirmed more than 256 single-row exact-head calls amid
  real GPU drafting and packed verification. With fixed-three drafting and
  FP32 recurrent state, both arms captured the target and verification-tail
  graphs, and all three paired 128-token completions/logprob entries matched
  in one process per leg (45.54→50.60 tok/s). With the default FP16 recurrent
  state, both captured the tail graph and matched three paired completions
  (29.74→32.20 tok/s); the target graph is independently ineligible in that
  state mode. These are short, mixed-checkpoint interaction screens, not
  evidence of general MTP/non-MTP parity or long graph replay. Artifacts
  `exact-mtp-mixed-{smoke,sampling,graphs,graphs-fp16}`; analyzer
  `tests/qwen35_exact_mtp_summary.py`. Scratch fixture and logs retained.

  **Promoted on the operator's explicit instruction:** the operator has only
  the RTX 5060 Ti (SM 12.0) and accepted promotion without a second CUDA
  architecture, provided the other gates passed. The exact specialization is
  now the default for the narrow FP16 CUDA head; set
  `EXLLAMA_MCG6_EXACT_HEAD=0` to restore the prior generic path. The distinct,
  numerically different GEMM remains opt-in: setting
  `EXLLAMA_MCG6_HEAD_GEMM=1` selects it unless exact is explicitly set to `1`.
  Immediate exact-path dispatch failures fall back process-wide; asynchronous
  CUDA errors still propagate. This approval does **not** establish portability
  to untested architectures, general MTP/non-MTP parity, or long-running
  production-serving stability.

  A fresh default-versus-explicit-opt-out A/B on the 5060 Ti used the same
  12 prompts, temperature 0.7 and two processes per leg on each 2B checkpoint:
  all 48 paired outputs and returned logprob entries matched. Mean rates were
  **41.10→45.12** and **35.87→39.03 tok/s**, with unchanged sampled GPU peaks
  (2245 and 2885 MiB respectively). Default selection and opt-out were
  confirmed independently; a real-weight default-path memcheck passed with
  zero errors. On the mixed MTP fixture, all six sampled paired outputs and
  logprob entries matched with admitted packed verification (35.55→38.23
  tok/s); a separate one-run-per-leg target/tail graph screen matched all three
  outputs and logprob entries (44.36→48.96 tok/s). Ordinary FP32 decode-graph
  screens matched both prompts on the eligible 2B and unsupported 27B models,
  with graph capture confirmed and no exact-head dispatch. The final serial
  CUDA suite passed 58 with 41 ignored. Artifacts `mcg-head-default`; measured
  server SHA-256
  `86756fdafc7fa5201aac4bdf086ac7487edfa8e24599629d7468e8174ca81d99`.
  The versioned Windows release build, SHA-256
  `b6004c7a80718513a7daeff40137289dbd255ec3a10663543bbc10314fabb27f`,
  passed a sampled default-versus-opt-out serving smoke. After normalizing PTX
  line endings, `ptxas -arch=sm_80` produced a cubin bit-identical to the
  pre-normalization assembly; real-head parity and memcheck were rerun. The
  original scratch server and build log were restored. Test controls
  include `cuda_real_mcg_exact_head_prototype` and
  `cuda_real_mcg_exact_head_optin`; ordinary builds do not require nvcc or
  Python.
- **Investigate output and scratch reuse as a separate port.** The upstream
  projection microbenchmark reuses its output and temporary tensors; the Rust
  experiment allocates output per call and, for split > 1, a fresh zeroed
  workspace. That comparison does not by itself prove the same lifetime or
  reuse policy in every upstream serving path. Audit the pinned upstream
  runtime's actual per-device/per-stream workspace and output ownership, graph
  and non-graph behavior, sizing/growth, zeroing and teardown; record source
  and artifact provenance before designing the Rust adapter.

  **Initial pinned-source audit** (`01194eba7a506a160ec9e05c8e172f2361a0b519`):
  `modules/quant/exl3.py` creates the one-row input-Hadamard scratch via
  `g_tensor_cache.get(device, (1, in_features), dtype)`, shared by cache key;
  its ordinary `forward` calls `BC_LinearEXL3::run_alloc`. In
  `exllamav3_ext/libtorch/linear.cpp`, `run_alloc` creates a fresh output via
  `at::empty`, while the lower-level `run_gr` accepts caller-owned output and
  uses that cached scratch for one row (multirow allocates `empty_like` scratch).
  Thus upstream **does not universally reuse final projection outputs**.
  `modules/mlp.py` constructs a fused `BC_GatedMLP` with cached intermediate
  gate/up, activation and input-scratch tensors and allocates its returned
  result; `libtorch/mlp.cpp` passes those intermediates to kernels and may
  graph/replay the operation. These caches are keyed by device, shape, dtype and
  tag in `util/tensor.py`, not by stream or request. `get_scratch` retains
  power-of-two buckets for up to 32 rows, but its documented contract excludes
  graph-captured buffers; `drop_all` clears the cache, whereas individual drops
  and several unload calls are commented out.

  The FP32 GEMV implementation (`quant/exl3_gemv_fp32.cu`) separately holds a
  lazily allocated, zero-initialized **16 MiB per-device static workspace**
  (`WORKSPACE_SIZE` in `exl3_devctx.cuh`), with 8192 counter words and partials
  after them. Successful split kernels reset their counters themselves. The
  same source passes this workspace to launches on the supplied stream and
  contains no per-stream or per-request workspace partitioning/locking; this
  audit alone does not establish safety for overlapping streams, graph
  instances, failed launches, or model teardown. Do not copy that global
  sharing into Rust without proving stronger ownership. Rust's current imported
  split path instead allocates and zeros a per-launch buffer, while its ordinary
  projection outputs are independently owned tensors. In particular, Q/K/V,
  GDN QKV/Z/B/A and MLP gate/up results can coexist; a single reusable output
  slot would overwrite live inputs.

  **Output-allocation diagnostic:** on 27B, two fresh upstream processes each
  alternated five 32-launch CUDA-event samples for each of the four fixed
  weights used above, with either a reused output or `torch.empty_like` per
  call and the same retained input scratch. Outputs were bit-identical between
  variants. Per-shape medians differed by about 0.1–1.0 µs (for QKV,
  68.90–68.90 µs reused vs 69.12–69.34 allocated). This is only a hot-cache,
  direct-extension microbenchmark, not a serving or cross-framework matched
  allocator test; it does not explain the much larger Rust/upstream event-span
  difference or rule out allocation cost in Rust. Artifacts:
  `qwen4-oracle/shape-upstream-alloc-{0,1}.json`; driver
  `tests/qwen35_projection_shapes.py`.

  **Test-only scratch-reuse rehearsal:** the imported split GEMV now has a
  test-only caller-supplied workspace path; the serving path still allocates a
  fresh buffer. The rehearsal checks exact stream identity and capacity and
  clears the entire buffer before every launch. Synthetic real-CUDA checks
  seed stale counters/partials, alternate inputs and split counts, queue 64
  launches without host synchronization while retaining their outputs, compare
  fresh/reused FP32 and FP16 results, and reject insufficient capacity and a
  different stream. This is not a pool or a production ownership design and
  does not establish graph, cancellation or CUDA-error recovery safety.

  An ignored real-27B QKV test alternated seven samples of 64 split-4 launches
  per leg in each of two fresh processes, with identical FP16 inputs and fresh
  output allocation in both legs; the reused leg still clears its full scratch
  each call. Fresh-workspace median event spans were 131.71/131.85 µs per
  call, versus 131.81/132.04 µs reused; outputs matched bit-for-bit. The single
  repeatedly used weight can be cache-resident, CUDA events can include host
  idle time, and this is not a serving benchmark. It shows no measurable
  benefit from **this conservative reuse variant**, not that all workspace
  reuse is ineffective. Serial CUDA suite: 48 passed, 11 ignored. Host logs
  `src-tree/scratch-bench-{0,1}.log` and `scratch-cuda-suite.log`;
  `cuda_real_gemv_scratch_reuse_benchmark` is opt-in. Prefer investigating
  fused gate/up and matched Rust kernel/launch attribution before promoting or
  broadening the scratch prototype.

  **Paired gate/up import:** a narrowed adaptation of the pinned upstream
  multi-matrix FP32 GEMV combines two same-shaped 4-bpw/mul1 GEMVs into one
  launch, retaining separate outputs and a per-launch zeroed workspace. It
  does not fuse activation/down projection. Initially test-only, it is now
  available for opt-in eager serving as described below. Synthetic CUDA checks
  two distinct weights/sign vectors,
  FP16/FP32 output and splits 1, 2, 3, 7 and 8 against separate imported
  launches; outputs matched bitwise. PTX assembled with `ptxas -arch=sm_80`;
  provenance and regeneration are in `third_party/exllamav3/README.md`.

  On real 27B layer-20 gate/up weights (5120→17408), two fresh processes each
  alternated seven event samples of 32 repeated pairs per leg, allocating both
  outputs in both legs and fresh workspace per launch. Split-4 medians were
  237.47/236.35 µs for two imported launches and 220.83/219.72 µs for the
  paired launch (about 7% lower for this isolated pair); both outputs matched
  bit-for-bit. Split-8 medians were 230.86/230.31 vs 223.35/222.69 µs.
  Split-1 measurements varied widely (roughly 222–433 µs across samples).
  Event spans can include host idle and the same two repeatedly used weights
  can be cache-resident. This is not a matched baseline-server or upstream
  end-to-end benchmark, and does not prove a model-throughput gain. The 2B
  checkpoint uses MCG, which this mul1-only experiment cannot handle. Serial
  CUDA suite: 48 passed, 12 ignored. Host logs `pair-bench-{0,1}.log` and
  `pair-cuda-suite.log`; opt-in `cuda_real_gate_up_pair_benchmark`.
  Follow-up: four CUDA streams each queued 128 paired synthetic launches
  (splits 2/3/4/8, distinct lane inputs and FP16/FP32 outputs), holding outputs
  until later readback; all matched separate-launch references bit-for-bit.
  Against pinned upstream, real layer-20 gate/up FP16 outputs at split 1 were
  bit-identical; splits 4/8 had maximum absolute error 0.0002442 and RMS
  0.00000390–0.00000534. All projection argmax IDs matched. This is operation
  parity for fixed inputs, not decoder or token parity. Artifacts host
  `qwen4-oracle/pair-upstream.json`, `pair-rust.json`,
  `src-tree/pair-oracle.log`, `pair-concurrent.log`; comparator
  `tests/qwen35_pair_projection_parity.py` (0.02 absolute-error ceiling).
  The updated serial CUDA suite passed 49 tests, with 12 ignored.

  A further synthetic long run queued 1024 paired launches across 24 cases:
  four K/N geometries, both output dtypes, and splits 1/3/16 (including split
  clamping), retaining every output until readback. Results matched separate
  launches bitwise. The test-only pair adapter now checks **both** layouts and
  codebooks explicitly and declines mixed codebooks, mismatched bitrates and
  shapes before launching; the model benchmark passes the actual metadata for
  both weights. These are rejection checks, not yet a production fallback.
  `cuda_upstream_fp32_gemv4_pair_mixed_shape_long_run` and
  `cuda_upstream_fp32_gemv4_matches_host_and_validates_geometry`; host logs
  `src-tree/pair-mixed.log` and `pair-mixed-suite.log` (serial CUDA suite:
  50 passed, 12 ignored).

  **Initial Rust ownership map:** `GpuWeights` is shared through `Arc`, and
  `forward_token` obtains independent gate/up results through `linear` before
  both are consumed by SiLU/multiply. `linear`/`packed_linear` preserve dense,
  exact, INT8, GEMM and legacy GEMV dispatches; a pair lookup must check both
  weights and fall back to those original calls unchanged on any unsupported
  combination. Other gate/up sites include grouped decode, batched prefill,
  MTP verification and graph-context code, and must not silently inherit a
  single-row-only change. The experimental pair currently owns both outputs
  and its workspace per launch, but drops scratch after launch and has no
  graph keep-alive or failure-recovery contract. Captured pointers and scratch
  must remain valid across replay/recapture; ordinary stream-order retirement
  alone does not establish that. Do not enable pair graph replay based on the
  eager tests.

  **Opt-in eager integration:** `EXLLAMA_UPSTREAM_PAIR_GEMV=1` additionally
  requires `EXLLAMA_UPSTREAM_FP32_GEMV=1`; only `forward_token` gate/up is
  affected, with the same explicit split. The adapter checks both weights and
  uses independent allocations. Dense aliases, unsupported/mixed shapes or
  codebooks, exact/INT8 overrides and missing weights retain the existing
  independent dispatch/error behavior. Grouped decode, batch prefill and MTP
  paths are unchanged. Whole-forward graph replay remains disabled by the FP32
  import; an explicit 2B graph-request check confirmed eager fallback. The
  experimental pairing is **not default**.

  A matched single-lane serving A/B on the pinned 2B/27B checkpoints compared
  opt-in split-4 individual GEMVs vs the same import plus pairing, FP16
  activations/recurrent state, three 64-token prompts, two interleaved process
  runs. On 27B mean decode rates were 21.46/21.44 vs 21.81/21.75 tok/s
  (+1.62%/+1.46%); all paired prompt IDs matched their corresponding control.
  The 2B gate/up weights are MCG and fall back; its observed differences
  (-0.07%/+2.40%) illustrate run noise, not a pairing improvement. Sampled
  peak VRAM was unchanged at 15367 MiB (27B) and 2245 MiB (2B); sampling is
  not an allocator high-water mark. This compares against the **experimental
  imported split-4 path**, not default serving or upstream. Artifacts host
  `pair-serving-ab`, summary `tests/qwen35_pair_serving_summary.py`; graph
  guard `pair-graph-guard.log`; serving binary SHA-256
  `55a85286cc5f0b8357293a82ef73ecf7270a13d853cb0d688ebb03a29275c291`.
  Synthetic dispatch/fallback passed with both flags enabled; the default
  serial CUDA suite passed 51 tests (12 ignored).
  **Longer independent-concurrency A/B:** two simultaneous 128-token
  requests, two independent instances (not grouped decode), same FP16/split-4
  settings and two interleaved process runs. For 27B, initial aggregate
  throughput was 21.13/21.08 tok/s unpaired vs 21.39/21.42 paired; a second
  two-run measurement was 21.12/21.15 vs 21.40/21.41 (+1.21–1.60% across the
  four runs). All corresponding 128-token outputs matched. In that second
  measurement, sampled whole-device peak VRAM was 15527/15493 MiB unpaired
  vs 15559/15527 paired; post-request, still-running device usage was
  15527/15431 vs 15559/15527 MiB. The apparent 32–96 MiB retained increase
  needs allocator/WDDM attribution: these are sampled whole-device values,
  not allocator high-water marks or proof of a leak. For 2B, whose MCG weights
  fall back, aggregate changes were +0.29%/-1.96% and all IDs matched; sampled
  peaks were 2277 MiB in both legs. Aggregate rates include request/prefill
  overhead and are not directly comparable to decode-only rates above.
  Artifacts host `pair-concurrent-ab` and `pair-concurrent-retained`, drivers
  `tests/qwen35_pair_concurrent_ab.py` and
  `tests/qwen35_pair_concurrent_summary.py`.

  **CUDA pool follow-up:** opt-in test-only telemetry reads CUDA default-pool
  current/high used and reserved bytes plus `cuMemGetInfo`, without changing
  pool settings. In two fresh single-runner 27B processes per leg, snapshots
  after logits readback at prefill and decode steps 8/16/32/64 were identical
  for pair and unpaired: 15025.04 MiB used, 15072 MiB reserved, 15044.41 MiB
  used high, and release threshold 0. One unpaired instrumented run disagreed
  with its control at teacher-forced prediction index 6 (9419 vs 198); the
  other unpaired and both paired runs matched their controls. This reproduces
  the previously observed near-tie variability; it does not establish that
  telemetry caused it.

  A separate two-runner diagnostic coordinated both threads at prefill and
  steps 8/16/32/64/128, after each runner's logits readback. Across two fresh
  processes per leg, current default-pool use was 15164.80 MiB and reserved
  15232 MiB at every checkpoint for both modes; used high was 15203.54 MiB in
  both unpaired and one paired run, 15202.79 MiB in the other paired run.
  Both lanes' teacher-forced IDs matched across all four processes. The driver
  reported zero free bytes at these synchronized two-runner checkpoints,
  despite successful execution; do not interpret that WDDM value as usable
  headroom. High-water marks include model load/prefill, and readback and phase
  barriers change allocation/scheduling, so this diagnostic **does not
  explain or disprove** the 32–96 MiB sampled HTTP-server difference. It does
  show no extra retained default-pool bytes at these synchronized checkpoints.
  Artifacts host `qwen4-oracle/pair-{memory,concurrent-memory}-*.json`,
  analyzers `tests/qwen35_pair_memory_summary.py` and
  `tests/qwen35_pair_concurrent_memory_summary.py`; tests
  `cuda_matched_decode_benchmark` with `MATCHED_GPU_MEMORY_PROFILE=1` and
  ignored `cuda_pair_concurrent_memory_probe`. Longer contexts, grouped
  batching, asynchronous HTTP allocation lifetimes, mixed formats, and full
  decoder parity against upstream remain open before considering promotion.

  **Paired decoder vs pinned upstream:** two fresh processes per leg on each
  model, fixed teacher-forced prompt and 64 predictions, FP16 activations and
  recurrent state, imported split 4, with full logits captured at index 6.
  Paired and unpaired Rust matched all 64 prediction IDs and the captured
  full logits exactly in each matched repeat. Against upstream, 2B matched
  all IDs (index-6 max/RMS logit difference 0.0391/0.00634); 27B had one ID
  mismatch at index 23 in both Rust modes (index-6 max/RMS 0.4551/0.0641).
  Upstream repeats matched each other. Matching one full-logit snapshot does
  not prove all-step logits or free-running output parity. Last-56 diagnostic
  rates with full-logit readback were 27B upstream 27.46, Rust unpaired
  21.23–21.27 and paired 21.60–21.64 tok/s; this is not serving throughput and
  the pair-on/off legs were collected in separate groups, not interleaved.
  Peak sampled device VRAM: upstream 13915 MiB, Rust 15239 MiB for both pair
  modes. The upstream decoder gap and full-model drift remain open. Artifacts
  host `pair-upstream-decoder` and `pair-unpaired-decoder`, analyzer
  `tests/qwen35_pair_decoder_summary.py`; Rust test binary SHA-256
  `db44cbe320182f2c92674a778f028692f47824c57bc20749ee8508b381b08a53`.

- **Prioritize upstream-style CPU embedding placement as a VRAM experiment.**
  A fresh pinned-upstream device-placement inventory found the 27B checkpoint's
  `model.language_model.embed_tokens` on **CPU** (BF16, 248320×5120,
  2425 MiB), while Rust uploads its converted FP16 table to GPU as part of
  2470 MiB of dense matrices. Upstream's 2B embedding is also CPU-resident
  (FP16, 248320×2048, 970 MiB); Rust uploads its FP16 table. The other
  top-level upstream modules in these runs were on CUDA. The same fixed-token
  prediction IDs matched the earlier upstream benchmark. These table sizes
  identify a concrete placement difference, but subtracting them from the
  whole-model 1.3-GiB 27B sampled VRAM gap is **not** a matched allocation
  accounting: CUDA contexts, cache, precision, allocator reserves and other
  objects also differ. Torch's after-prefill counters on 27B were 13254 MiB
  allocated and 13680 MiB reserved, excluding extension-owned raw CUDA
  allocations. Artifacts host `qwen4-oracle/upstream-memory-{2b,27b}.json`,
  driver `tests/qwen35_upstream_memory_inventory.py`.

  A Rust test-only rehearsal read 64 real rows from the GPU table, compared
  host-row uploads bit-for-bit with device row lookups, and alternated seven
  samples of 128 operations. On 27B, median synchronized wall time per FP16
  row was 0.43 µs for a GPU view vs 10.35 µs for host upload; on 2B it was
  0.48 vs 10.72 µs. The small repeatedly used host subset is optimistic about
  the full 1–2.4 GiB CPU table's cache behavior, and this is not serving,
  prefill or concurrency performance. The initial 27B rehearsal timed out
  because Candle `copy()` preserved a large backing-storage layout; the fixed
  test uses `force_contiguous()` before row readback and completed. Host logs
  `src-tree/host-embed-final-27b.log`, `host-embed-fixed-2b.log`;
  ignored test `cuda_real_host_embedding_rehearsal`.

  **Opt-in implementation:** `EXLLAMA_GPU_EMBEDDING_CPU=1` retains the
  existing FP16-decoded text table in shared host weights and uploads only
  requested rows. The staging vector remains alive through an explicit CUDA
  stream synchronization; no async source lifetime is assumed. The loader
  offloads only if `linear("lm_head.weight")` can resolve an independently
  loaded head; tied heads retain the GPU embedding. The flat and nested text
  names are supported. Single-token, batched prefill, grouped decode, visual
  prompts and eager MTP use the host table; whole-forward decode and both MTP
  verification graphs are disabled for this mode. It is CUDA-only and remains
  **opt-in**, with unchanged default placement and no checkpoint rewriting.
  Synthetic CPU/CUDA tests cover exact row/dtype parity, repeated and invalid
  IDs, grouped decode, visual/deepstack prompts, MTP continuation, graph
  fallback, and fresh synthetic tied/untied checkpoint loading. The serial
  CUDA suite with the option enabled passed 53 tests, 14 ignored.

  Matched single-lane serving A/B, three 64-token prompts and two interleaved
  processes per leg, standard kernels, FP16 recurrent state/activations: all
  corresponding generated IDs matched. Sampled 27B peak GPU memory fell
  from 15367 to 12935 MiB (2432 MiB); average decode was 20.64/20.79 vs
  20.75/20.71 tok/s. For 2B peak fell from 2245 to 1253 MiB (992 MiB), with
  42.42/41.86 vs 43.37/42.84 tok/s. These are short-run results, not proof
  of a speedup. Reported 27B model-load times were 36.1–36.2 vs 42.9–43.1 s;
  three post-warmup prefill rates per run varied substantially (baseline
  89.9–197.3, host 87.5–199.6 tok/s). Host sampled peak working set increased
  from about 2735 to 3569 MiB on 27B and from 891–947 to 1861 MiB on 2B;
  private-byte counters changed much less and are not physical resident RAM.
  Artifacts host `cpu-embedding-serving`, analyzer
  `tests/qwen35_embedding_serving_summary.py`.

  Two simultaneous independent 128-token requests, two runs per mode, also
  matched all generated IDs. Aggregate 27B rates were 20.49/20.46 vs
  20.44/20.43 tok/s; sampled GPU peaks were 15495/15623 vs 13191/13127 MiB,
  and post-request process working set was about 1285 vs 3710 MiB. On 2B,
  rates were 43.05/42.88 vs 42.78/43.01 and sampled peaks 2277 vs 1317 MiB;
  working set was about 914 vs 1883 MiB. These are independent runners, not
  grouped decode, and memory is sampled, not an allocator high-water mark.
  Artifacts host `cpu-embedding-concurrent`, analyzer
  `tests/qwen35_pair_concurrent_summary.py`.

  A separate fixed-ID 64-step decoder A/B had exact 2B predictions and
  index-6 logits, but 27B had one prediction mismatch at the known index-6
  near tie in each matched pair and max/RMS full-logit differences of
  0.023–0.031/0.0035–0.0049. Unpaired GPU-embedding repeats themselves
  differed at that same index, so these runs cannot attribute the difference
  to host placement or establish exact full-model parity. Synchronized 27B
  CUDA default-pool used memory differed by exactly the 2425 MiB table size.
  Artifacts host `cpu-embedding-decoder`, analyzer
  `tests/qwen35_embedding_decoder_summary.py`; Rust test binary SHA-256
  `00bd8fff161a188a6dc148bc97f37c3e1d0b2b1e74c7795f2fbf8c99cc04b843`.
  Before default promotion, extend real-model MTP, image, grouped-batch and
  long-context parity/performance coverage and characterize near-tie drift,
  cold/random host-page faults, load latency and host-memory pressure.

  **Four-way combined A/B:** standard GPU embeddings/GEMV, CPU embeddings
  only, GPU embeddings with paired split-4 GEMV, and both opt-ins together.
  Two interleaved processes per mode/model, three 128-token single-lane
  requests after warmup, FP16 activations and recurrent state, graphs off.
  Mean 27B decode was respectively 20.71, 20.72, 21.72 and 21.70 tok/s;
  combined was +4.8% vs default in this sample. Sampled GPU peaks were
  15367, 12935–12967, 15367 and 12935 MiB. Sampled peak process working set
  was approximately 2735, 3569, 2735 and 3571 MiB (private bytes were
  ~16.6 GiB in all legs and are not physical resident memory). Prompt prefill
  rates were noisy: respective ranges 89.0–218.5, 85.7–221.7, 91.8–216.1 and
  89.6–219.8 tok/s; this workload is too short to establish a prefill change.
  The first baseline load was cold (159.2 s); subsequent baseline load was
  35.8 s, versus 42.9–43.2 s combined, so cold-load comparisons are not
  matched. For 2B means were 42.81/43.40/43.35/42.57 tok/s and peaks
  2245/1253/2245/1253 MiB; MCG weights cannot use the paired kernel, so those
  rate differences are run noise, not evidence of a pair benefit.

  On 27B, free-running 128-token outputs differed on prompts 1 and 2 at
  indices 37 and 29 in some cross-leg comparisons. The two **baseline**
  processes differed at exactly those same first indices; per-run output
  equality is not established, and the differences cannot be attributed to
  either optimization by this experiment. All 2B outputs matched. In two
  simultaneous independent 128-token requests per run, all matched output
  IDs; 27B aggregate request-wall rates for the four modes were
  20.44–20.48 / 20.40–20.43 / 21.42–21.47 / 21.40–21.41 tok/s, with
  sampled peaks 15493–15623 / 13095 / 15623 / 13063–13127 MiB. 2B aggregate
  rates ranged 41.91–43.19 across modes, and all IDs matched. These are
  independent instances, not grouped decode, and device-memory samples are
  not allocator high-water marks.

  A separate single-process-per-leg, 64-step fixed-token comparison against
  pinned upstream gave 27B upstream/default/CPU-only/pair/combined diagnostic
  rates of 27.45/20.68/20.62/21.66/21.60 tok/s (full-logit readback in every
  step). Sampled GPU peaks were 14063/15239/12781/15239/12781 MiB. Relative
  to upstream, default and CPU-only differed at predicted indices [6, 23],
  pair and combined at [23]; index-6 full-logit max/RMS errors were
  0.332/0.0468 for default and CPU-only, 0.393/0.0561 for pair, and
  0.455/0.0641 combined. This is one captured logit vector, not complete
  decoder-logit parity, and upstream vs Rust precision/near-tie differences
  remain unresolved. For 2B all 64 predictions matched upstream; rates were
  185.08/41.19/41.13/41.15/40.33 tok/s. Direct rates are not server rates.
  Artifacts host `four-way-single`, `four-way-concurrent`, `four-way-upstream`;
  analyzer `tests/qwen35_four_way_summary.py`; server binary SHA-256
  `3abb9c55d280b7f7ff03b0e047e97f4e673a5408dfac34943095d3c2543730a3`,
  decoder-test SHA-256
  `77ab4d53469240c25b5db2111b11b40708f5fa4d0a201499d5a443bae3598f3a`.
  Neither experiment is approved for default promotion: extend real MTP,
  image, grouped batch and long-context coverage; explain output variability
  and the remaining upstream throughput gap.

  **Native-architecture hypothesis, initial GEMV-only test:** the pinned
  upstream extension's actual `build.ninja` contains both
  `compute_120,code=sm_120` and `compute_120,code=compute_120`. Rust's two
  standard GEMV PTX modules target sm_80 and the driver JITs them to the
  5060 Ti. Generated sm_80 and sm_120 variants of those **same two** FP16/FP32
  output modules using CUDA 13.0 and otherwise identical sources/flags; the
  regenerated sm_80 matched the checked-in PTX after normalizing line endings
  and final whitespace. Each variant assembled for its own target and passed
  the same synthetic CUDA GEMV host-reference test and Compute Sanitizer
  memcheck (zero errors). Built isolated binaries,
  restored the scratch tree's original PTX, and ran two interleaved processes
  per model/mode with three 128-token single-lane serving prompts and FP16
  activations/recurrent state. Mean 2B decode was 42.88 vs 43.06 tok/s
  (+0.43%); 27B was 20.80 vs 20.75 tok/s (-0.20%). Sampled GPU peaks were
  unchanged at 2245 MiB (2B) and 15367 MiB (27B). All 2B outputs matched.
  On 27B, one matched repeat differed on prompts 1/2 at token indices 70/29;
  the two sm_120 processes also differed at those indices, while the two
  sm_80 processes matched. Prior runs have shown the same baseline
  nondeterminism, so these results neither establish exact parity nor isolate
  the cause of the variation.

  Identical real-weight projection shapes were timed separately (two runs,
  repeated fixed weights). All tested projection outputs matched bitwise.
  Most event spans differed little; e.g. 27B 5120→10240 QKV was 138.27/138.35
  µs (sm_80 PTX) vs 138.35/138.27 µs (sm_120). One down-projection span
  varied 135–238 µs across processes, so these event spans include enough
  scheduling/cache noise to rule out fine-grained speed claims. Offline
  `ptxas -arch=sm_120` on both PTX variants reported 4-bpw MCG/mul1 CFG0
  63–64 registers and no spills, CFG1 94–95 and no spills; one 3-bpw MCG
  CFG0 entry had 4-byte spill stores/loads for sm_80 PTX but none for sm_120.
  These offline reports are a proxy, not a capture of the driver's exact JIT.
  Artifacts host `ptx-target-ab`, `ptx-target-serving`; reproducible drivers
  `tests/qwen35_ptx_target_prepare.py`, `tests/qwen35_ptx_target_build.py`,
  `tests/qwen35_ptx_target_summary.py` and
  `tests/qwen35_ptx_resource_summary.py`. Server SHA-256 sm_80
  `047cd7c91fb0dedf8ccb79150f1165d12ad4e866fe04c1d280fbbd71199dda4a`,
  sm_120 `6dd7929701c601d263b658ad2112aecbe2f305b22f773e9e9112cc090895813e`.
  **Conclusion:** changing only the standard GEMV PTX target did not close the
  throughput gap in this small A/B. GEMM, GDN, attention, the FP32/paired
  import, Candle kernels and graph policy were unchanged; broader architecture
  effects and longer/context/batch cases remain open. No target-specific PTX
  or default dispatch was promoted. A later repeatability run established
  that the normal scratch executable had been the sm_120 build; the harness
  now isolates Cargo target directories as described above.
  - Map every Rust consumer and last use of projection output, including
    concurrent lanes/requests, asynchronous launches, graph capture/replay,
    snapshots, cancellation, fallback and error paths. Design scoped leases or
    another ownership mechanism that prevents reuse while any kernel or tensor
    still references the storage; do not make a single global mutable output
    buffer or revive the unsafe recurrent arena.
  - Prototype reusable scratch and output **independently**, behind opt-in
    switches, with bounded allocation/growth and a safe fallback when capacity
    is unavailable. Reset counters correctly and guard cross-stream lifetime
    using stream ordering/events; do not assume resetting counters after a
    successful launch covers failure or cancellation. Account for retained
    capacity in VRAM admission and graph invalidation/recapture.
  - Test repeated and interleaved calls with changing shapes, values, splits,
    streams and instances; include exhaustion, growth, cancellation/error,
    stale-output detection, and CUDA graph replay/recapture where supported.
    Compare against fresh-allocation and upstream numerical references. Run
    serial real-CUDA tests and any required `ptxas` checks.
  - Benchmark allocation-only and compute paths separately with **matched
    buffer lifetimes and working sets** on both sides. Report cold/warm
    latency, decode throughput, output parity and peak **and retained** VRAM
    across 2B/27B, short/long requests and concurrency. Measure profiler
    overhead and clock/allocator effects. Do not claim a kernel speedup from
    the existing unmatched-buffer microbenchmark, or promote reuse until the
    ownership and serving gates pass.
- **Profile attention and graph costs without waiting for GEMV completion.**
  Attribute matched upstream vs Rust attention/KV, GDN, projection and
  sampling/transfer time, plus graph capture/replay and allocation costs on
  2B/27B, short and long contexts. Verify dispatch and state/layout differences
  before selecting the next upstream component import. This is diagnostic work
  independent of GEMV implementation; do not assume either component explains
  the entire end-to-end gap. Prototype graph or attention replacements only
  after their own parity, lifetime and real-CUDA gates.
  **Initial synchronized wall-time probe:** opt-in `MATCHED_DECODE_PROFILE=1`
  profiles steps 9–64 of the direct teacher-forced harness, synchronizing around
  each component. One fresh process per leg, FP16 recurrent state, FP32 Rust
  activations, 1024-token cache and full-logit host transfer, produced:

  | model / path | GDN ms/token | attention ms/token | MLP ms/token | instrumented total ms/token | uninstrumented total ms/token |
  |---|---:|---:|---:|---:|---:|
  | 2B upstream | 1.63 | 0.70 | 2.46 | 9.13 | 5.66 |
  | 2B Rust eager | 6.60 | 3.56 | 4.05 | 28.30 | 27.11 |
  | 27B upstream | 9.89 | 3.67 | 24.07 | 47.42 | 36.38 |
  | 27B Rust eager | 19.49 | 10.12 | 30.48 | 63.20 | 51.72 |

  The wrappers preserved teacher-forced argmax IDs against each uninstrumented
  leg, but full-logit equality was not checked. Synchronization and Python/Rust
  wrapper overhead substantially perturb timing (upstream +61%/+30%, Rust
  +4%/+22% total for 2B/27B), and the boundaries differ: Rust attention/GDN
  includes input normalization and Rust MLP includes its norm/residual adds;
  upstream wrappers exclude those. These are host wall-time diagnostics, not
  GPU kernel timings or additive per-component speedups. They make attention
  and GDN worthwhile profiling candidates alongside MLP, not proof of a
  particular kernel bottleneck. Next obtain matched GPU-event/kernel traces,
  equivalent boundaries and repeated measurements; capture unprofiled logit
  parity and memory/allocation timelines. Artifacts: host
  `decode-stage-profile` and `decode-stage-unprofiled`; analyzer
  `tests/qwen35_profile_summary.py`; Rust test executable SHA-256
  `11268e0aeb3bc41b915308f4cd682529659335b818871b19c8ec8a57821d2b59`.

  **CUDA-event follow-up:** `MATCHED_GPU_EVENT_PROFILE=1` records per-component
  stream-event pairs and drains them after each existing logit transfer. Two
  fresh runs per case and matching unprofiled controls used the same fixed
  workload. Upstream attention/GDN and MLP spans now include their respective
  norms to better align with Rust; residual adds can still be deferred/fused
  differently. Ranges below are event-span ms/token, not exclusive kernel
  timings: GPU idle time waiting for host launches can lie between events.

  | model / path | GDN incl. norm | attention incl. norm | MLP incl. norm |
  |---|---:|---:|---:|
  | 2B upstream | 1.47–1.52 | 0.57–0.61 | 2.42–2.53 |
  | 2B Rust eager | 5.23–5.92 | 2.91–3.21 | 3.71–3.89 |
  | 27B upstream | 8.64–8.65 | 2.75–2.76 | 21.95–21.97 |
  | 27B Rust eager | 15.01–15.07 | 6.22–6.23 | 27.90–27.92 |

  Total wall overhead was 25–31% upstream on 2B and 2.3% on 27B; Rust's
  measured change ranged from -3.9% to +0.4%, within run variation. All 64
  argmax IDs matched their corresponding unprofiled controls. At position 6,
  both 2B and upstream 27B full logits matched controls exactly; Rust 27B
  differed in both pairs (max 0.01382–0.01436, RMS 0.00219–0.00258), despite
  matching IDs. Event recording and process-level variability are possible
  confounders; no causal claim or equivalence of intermediate computations is
  made. This corroborates investigating GDN, attention and MLP but still needs
  kernel-level traces, allocation timelines and more matched workloads.
  Artifacts: host `decode-event-with-norms` and `decode-event-control`, analyzer
  `tests/qwen35_event_profile_summary.py`; Rust test binary SHA-256
  `d3f640c307532c8b4d81c99e338ce5e486fda94fddf002335ac8aeaf45e06d3f`.

  **Initial kernel/substage follow-up:** upstream CUDA activity was captured
  for eight matched decode steps with PyTorch profiler (`MATCHED_KERNEL_TRACE=1`).
  On 27B, name-classified projection kernels accounted for 33.52 ms/token of
  summed kernel activity; separately named attention, GDN recurrence and GDN
  convolution kernels accounted for 0.092, 0.286 and 0.024 ms/token. This is
  **not** an exclusive component cost: upstream fuses operations, including
  convolution, into projection kernels, and activity durations may overlap.
  The traced eight-step wall time was 37.21 vs 36.42 ms/token control. The
  profiled 2B/27B IDs and position-6 full logits matched controls exactly.
  One run each; trace `upstream-kernel-profile`, analyzer
  `tests/qwen35_kernel_profile_summary.py`.

  Nested Rust stream events separately measured projection spans inside the
  existing component spans; these numbers overlap and must not be added to
  their parent spans. Across two 27B runs, GDN input projections were
  7.74–7.75 ms/token, GDN core 4.05–4.07, GDN output projection 3.05–3.10;
  attention projections/core/output were 2.37/2.52–2.59/1.12–1.14; MLP
  gate+up/down projections were 17.21–17.22/9.15–9.16. Event spans may
  include device idle time while the host submits work and are not directly
  comparable to upstream's summed kernel activity. Nested event overhead was
  2.5–3.1% wall time on 27B and 13.7–14.4% on 2B relative to controls. All
  IDs and position-6 full logits matched the respective controls in those runs.
  Artifacts `rust-nested-event-profile` and `rust-nested-event-control`,
  analyzer `tests/qwen35_event_profile_summary.py`; test binary SHA-256
  `f63834dcf027ca144cd00a1c3999bf227ec61be70196aaa43cf968667f64b1b4`.
  The data prioritizes projection/fusion and GDN work for further shape-level
  attribution; it does not rule out attention or justify default promotion.

  A subsequent 27B real-weight, fixed-FP16-input shape diagnostic compared
  four representative projections. Each leg ran five CUDA-event samples of
  32 launches on one repeatedly reused weight; upstream reused output and
  scratch while Rust allocated output (and split workspace) per call. Thus the
  event spans can include different host-submission and allocation behavior and
  cache residency; **they are not matched kernel-only timings**. All four
  per-projection argmax IDs matched upstream. For layer-0 QKV (5120→10240,
  4-bpw/mul1), upstream's median was 68.86 µs, Rust baseline 138.19 µs and
  split 4 132.89 µs; max/RMS output differences vs upstream were
  0.001465/0.000193 baseline and 0.000244/0.00000411 split 4. For the
  17408→5120 down projection, the import is ineligible (`k > 8192`) and all
  Rust variants produced the identical fallback output, yet measured medians
  ranged from 135 to 239 µs across these separate processes. This large
  same-path spread shows why the event timings cannot justify a kernel or
  default-policy decision. Results and exact weights are in host
  `qwen4-oracle/shape-{upstream,rust-*}.json`; drivers
  `tests/qwen35_projection_shapes.py`,
  `cuda_real_projection_shape_benchmark` and
  `tests/qwen35_projection_shapes_summary.py`. Rust device test was run
  serially; no full-model accuracy or serving claim is implied.

  Next trace Rust kernels and match projection shapes, launch counts, buffer
  reuse and graph boundaries; characterize clock/allocator effects and retain
  opt-in status. Compare repeated, interleaved process runs with both sides'
  workspace lifetimes matched before inferring an upstream kernel speed ratio.

  **Projection inventory and long-K rehearsal:** safetensors-header inventory
  (`tests/qwen35_projection_inventory.py`) found 400 packed text-layer
  projections / 11,599.7 MiB trellis on the 27B checkpoint. The experimental
  4-bpw/mul1 import currently covers 234 projections / 6,205.0 MiB; 37
  17408→5120 4-bpw MLP down projections (1,572.5 MiB) are excluded by its
  8192-element input limit. These counts exclude the output head and any dense
  or non-listed layers and are **weight storage, not measured memory traffic
  or time**. The 2B text-layer inventory has 150 packed MCG projections and no
  eligible mul1 import projections. Artifacts `projection-inventory/{2b,27b}.json`.

  A **test-only**, explicitly split long-K rehearsal retains the serving
  adapter's existing fallback and limits each split to 64 input chunks.
  On real 27B layer-10 down weights, splits 3/4/8/16 matched the existing
  baseline within 0.000977 max absolute and pinned upstream within 0.000489
  (RMS 0.0000084–0.0000089); these are single-input operation comparisons.
  Alternating hot-weight CUDA-event medians in two fresh processes were
  baseline 238.85/136.00 µs versus split-4 220.60/116.31 µs and split-8
  219.04/114.44 µs. A subsequent two-process check of the final test binary
  measured baseline 238.17/239.14 µs and split-4 219.85/221.30 µs. The large
  cross-process spread across all four runs and host-submission, allocation and
  cache effects preclude a kernel-only or serving speedup claim.
  A 17408→128 synthetic fixture initially failed the prior per-element host
  tolerance (max 0.02071, RMS 0.00771; host reference max 98.50). The pinned
  upstream FP32 kernel, independently profiler-confirmed, had essentially the
  same host deviation; the rehearsal differed from upstream by at most
  0.000087 across the four splits. The fixture now uses a documented
  vector-scale-aware bound plus FP16 rounding checks. Serial native CUDA:
  54 passed / 16 ignored; synthetic long-K compute-sanitizer memcheck: 0 errors.
  Artifacts `long-k-rehearsal`, tools `tests/qwen35_long_k_summary.py` and
  `tests/qwen35_long_k_synthetic_oracle.py`; final test binary SHA-256
  `3af770b79856ba1bb17771d8abc9368a6b37e773eb994aeab1a3cdca1a17bedc`
  and upstream fixture SHA-256
  `e536634f34fb8f250f86e2f57207a5db07c86dc702d50f15345916b6d353c6a3`.
  At this stage no production dispatch changed.

  **Narrow long-K serving experiment:** `EXLLAMA_UPSTREAM_FP32_GEMV_LONG_K=1`
  now additionally opts in only the 17408→5120 4-bpw MUL1 geometry, and only
  when the selected split fits the 64-chunk limit (3 or more for this shape).
  It also requires `EXLLAMA_UPSTREAM_FP32_GEMV=1`; normal defaults, other
  geometries and unsupported splits retain existing dispatch. Graph restrictions
  from the original import remain. Four independent CUDA streams queued 64
  launches each across splits 3/4/8/16 and alternating inputs; all matched
  isolated references. The concurrent synthetic memcheck reported 0 errors;
  split 1/2 real-shape opt-in probes verified fallback, and split 4 matched
  the test-only rehearsal. The serial native CUDA suite passed 55 / 17 ignored.

  All 37 eligible real 27B down projections were compared on the same fixed
  FP16 input against pinned upstream FP32 GEMV: 189,440 values, maximum
  absolute error 0.0004883 and combined RMS 0.00000894. The upstream FP32
  kernel dispatch was profiler-confirmed on the first projection; this is
  operation parity for one input, not full-model accuracy.

  Alternating matched HTTP A/B (two fresh processes per leg, three prompts,
  96 greedy tokens, one warmup, FP16 state/activations, graphs off) measured:

  | model | default tok/s | imported split-4 | imported split-4 + long K | sampled peak MiB |
  |---|---:|---:|---:|---:|
  | 2B | 42.19 | 41.95 | 40.95 | 2245 all |
  | 27B | 20.46 | 21.12 | 21.47 | 15367 all |

  Long K actually dispatched on 27B but not 2B; the 2B rate spread is noise,
  not evidence of a candidate effect. The 27B long-K mean was 1.65% above
  the existing imported split-4 mean in this small sample. Five of six long-K
  output ID sequences matched the corresponding import leg; one differed at
  prompt 2/token 29, and the long-K repeats themselves differed there. This is
  not full-logit parity or proof of a fault. A separate two-independent-lane
  27B test (two fresh processes/leg, two 128-token requests each) gave aggregate
  21.09–21.13 tok/s imported vs 21.40–21.41 long K (+1.41% mean), with all
  request IDs matching their controls. Sampled whole-GPU peaks were
  15527–15559 MiB imported vs 15527–15623 MiB long K; retained whole-device
  samples overlap and do not establish allocator-owned or transient costs.
  These short tests do not establish long-context, grouped batch, MTP,
  multimodal, error-recovery, other-device, or general repeatability coverage.
  Keep both imports experimental and defaults unchanged. Artifacts
  `long-k-serving-ab`, analyzers `tests/qwen35_long_k_serving_summary.py` and
  `tests/qwen35_long_k_all_summary.py`; measured server SHA-256
  `0a1d4c5a05e921b2b49ee8090acaf3391c25744f1f8a4f9bcbf7a9c19a32acf3`.

  **Combined long-K, paired GEMV and CPU-embedding A/B:** on the same 27B,
  two alternating fresh processes/leg, three 128-token single requests,
  FP16 state/activations and graphs off, mean decode rates were default
  20.51, split-4 import 21.08, paired 21.42, long-K 21.38, and both 21.75
  tok/s. The combined result is +6.04% versus default and +3.20% versus the
  split-4 import in this sample; it includes both the import and experimental
  kernels. GPU whole-device peaks were 15367 MiB in every leg. One-time
  dispatch logs confirmed both eligible kernels actually ran. Combined repeats
  differed at prompt 2/token 29 and baseline-vs-combined also differed at
  prompt 1/token 37; this is not full-logit or output parity.

  A separate two-independent-lane A/B (two processes/leg, two 128-token
  requests) measured mean aggregate import 21.07, paired 21.34, long-K 21.39
  and combined 21.72 tok/s (+3.11% combined versus import). All two-request IDs
  matched across paired runs and controls. Sampled whole-device peaks ranged
  15495–15623 MiB and do not establish transient or allocator-owned costs.
  These short-run samples do not establish batch/grouped-decode or MTP behavior.

  A further four-way single-request CPU-embedding A/B gave default 20.49,
  CPU-only 20.36, both kernels 21.63, and both kernels plus CPU embedding 21.67
  tok/s; sampled GPU peaks were 15367, 12967, 15367 and 12967 MiB. The triple
  configuration was +5.74% vs default while shifting the embedding table to
  host RAM, but differed in IDs from the default and GPU-embedding kernel leg
  on some prompts. With two independent lanes, mean aggregate default/CPU-only/
  both kernels/triple rates were 20.45/20.41/21.66/21.67 tok/s; sampled peaks
  were 15495–15623 / 13095–13127 / 15493–15623 / 13063–13095 MiB, and all
  request IDs matched. Post-request host working sets were about 1286 MiB
  without versus 3710–3711 MiB with CPU embeddings; Windows working set,
  private bytes and GPU sampled usage are different measures. Host page
  pressure/cold faults and longer workloads remain unmeasured. These are
  experimental combinations, not default-promotion evidence. Artifacts
  `long-pair-ab/{serving,concurrent,embedding,embedding-concurrent}`;
  analyzer `tests/qwen35_long_pair_summary.py`; measured server SHA-256
  `b90b27ea4e72c55b7152812bfb1422a0cd64c7970eaaf352e8fa5d681cc7f690`.

  **Real 27B MTP compatibility gate (not passed):** the GPU-embedding control
  loaded the draft head, but its first warmup reported 0 MiB available under
  the Windows local-budget query and deferred packed verification; it was
  stopped, not counted as an MTP run. With CPU embeddings, both the CPU-only
  control and combined-kernel configuration admitted packed verification and
  actually proposed/verified drafts. Two fresh processes per leg, three
  128-token requests, adaptive three-token drafting, FP16 state/activations,
  graphs off and `EXLLAMA_DEBUG=1` gave means 21.14 vs 21.61 tok/s and sampled
  whole-GPU peaks 13229 vs 13197 MiB. Acceptance/cooldown and outputs varied,
  so these are short instrumented, unmatched-workload samples, not a clean
  performance or parity win. Both legs produced ID differences versus their
  corresponding previous non-MTP runs on prompts 1 and 2; differences also
  occurred between MTP control and combined, and between control repeats.

  On prompt 2/token 26, the non-MTP control's top two logprobs were
  -0.904/-1.279 for IDs 17199/3474, while packed MTP selected 3474 with top
  values -0.922/-1.125 (run 0); the top-token gap is not merely a tie. A
  bounded eager-verification MTP A/B (same model/settings, `--mtp`, batched
  verification disabled) matched the corresponding non-MTP ID at that
  position in both runs and both kernel configurations, though other token
  differences remained. This is consistent with a verification-path difference
  but does not prove a specific fault: history, prefill, instrumentation and
  numerical paths differ. Do not claim MTP/non-MTP parity or promote the
  combined configuration on this evidence. If MTP parity is required for a
  promotion, compare the same fixed token history and target state across
  packed and eager verification before attributing the difference; avoid
  blocking independent decode-throughput work. Artifacts
  `long-pair-mtp-ab/{serving,serving-cpu,serving-cpu-eager}`, analyzer
  `tests/qwen35_mtp_combo_summary.py`; same measured server hash as above.

  **Matched MTP phase screen:** CPU embeddings, default kernels, two fresh
  processes per leg, alternating MTP off/on/profile order, three 128-token
  prompts, FP16 state/activations, graphs off and debug on in all legs. The
  nonprofiled off/on mean rates were 20.47/21.33 tok/s, but per-prompt MTP
  rates ranged 19.49–23.44 tok/s and two prompts differed in IDs from MTP-off
  at tokens 37 and 26. Packed verification was admitted and actually ran.
  Synchronized host phase profiling gave mean 21.22 tok/s; one profiled prompt
  differed from its unprofiled MTP control, so timing and parity boundaries are
  not identical. For the high-acceptance prompt, profiled verification layers
  consumed 3.19–3.22 s per completion, eager layers 1.65–1.66 s, and draft
  layers plus head 0.23 s. For the low-acceptance prompt, eager layers consumed
  4.24–5.01 s, with 86–106 cooldown steps; verification layers used 0.88–1.82 s.
  These synchronized wall spans are not exclusive kernel timings; warmup is
  excluded. They prioritize verification-layer costs and adaptive cooldown
  attribution, not an unconditional speedup claim. Artifacts
  `mtp-profile-matched/{off,mtp,profile}-{0,1}`, measured server SHA-256
  `b90b27ea4e72c55b7152812bfb1422a0cd64c7970eaaf352e8fa5d681cc7f690`.

  **Adaptive vs fixed-three-draft screen:** same 27B CPU-embedding setup,
  debug enabled, packed verification admitted, two alternating fresh processes
  per leg and three 128-token prompts. MTP-off rates were 20.39–20.52 tok/s.
  Adaptive rates by prompt were 22.69–23.49 / 20.21–20.70 / 20.21–20.22;
  fixed-three rates were 25.63–25.98 / 19.97–20.28 / 16.70–16.95 tok/s.
  Fixed drafting improved the high-acceptance case but significantly worsened
  the low-acceptance case, which proposed 158 tokens and accepted 74 versus
  adaptive's 20 proposals / 12 accepted with 106 cooldown steps. Adaptive and
  fixed generated different IDs on two prompts (first at tokens 93 and 24),
  so these are not identical-work comparisons. Sampled GPU peaks were
  12935–12967 MiB off, 13197–13229 adaptive and 13261 fixed. Keep adaptive
  defaults; investigate high-acceptance policy and verification cost without
  sacrificing the low-acceptance protection. No broad speed or parity claim.
  Artifact `mtp-adaptive-fixed/{off,adaptive,fixed}-{0,1}`; same server hash.

  **Isolated-miss patience candidate: rejected.** A test-only A/B tolerated
  one isolated one-token miss before cooldown, but retained cooldown after
  consecutive poor rounds. On the same 27B CPU-embedding workload, two fresh
  processes per leg, high-acceptance adaptive/patient rates were 23.18–23.29 /
  23.09–23.14 tok/s with identical 32 cooldown steps; the low-acceptance rates
  were 20.20–20.26 / 19.57–19.69 with 106 vs 90 cooldown steps. Medium rates
  were 20.73–21.01 / 20.17–20.60. Adaptive and patient ID sequences differed
  on two prompts, so samples are not identical work. Fixed-three controls
  again improved high-acceptance throughput but worsened low-acceptance
  throughput. The patience candidate did not address the high-acceptance
  cooldown and was reverted; default policy unchanged. Artifact
  `mtp-patience-ab/{adaptive,patient,fixed}-{0,1}`; measured server SHA-256
  `0a67ae0e143d3d9669ad626e89a398a4e63b147311f8328e998db0c3f15eafd2`.

  A subsequent one-process opt-in cooldown trace (`EXLLAMA_MTP_POLICY_TRACE=1`)
  showed why the prior high-acceptance case needs more than a single policy
  adjustment: this time it accepted 94/99 proposals with **zero** cooldown
  steps and ran at 25.59 tok/s, unlike the earlier 68/75 with 32 cooldown
  steps. Medium and low cases traced cooldowns after consecutive poor rounds
  and one-token misses, respectively. The trace and process-level numerical
  variability can affect the path; this one run does not attribute the earlier
  cooldown or establish a performance change. No default policy changed.
  Artifact `mtp-policy-trace/serving`; server SHA-256
  `d48dae210d5530ad8b69e9a8c80b98eacb59c1282bed4991b7a372b74e397d36`.

  **Combined-opt-in verification profile:** two fresh processes per leg, CPU
  embeddings, same three 128-token MTP prompts and synchronized phase profiler,
  default vs paired/long-K kernels. For the high-acceptance prompt, 26
  verification-layer batches took 3.26–3.27 s in both legs; 36 eager-layer
  calls took 1.65–1.66 s default vs 1.55–1.56 s combined. The low-acceptance
  prompt had 109 eager calls taking 5.01–5.05 s default vs 4.69–4.71 s
  combined, and seven verification batches taking 0.82–0.86 s in either leg.
  Verification uses the batched path, while these opt-ins target eager
  single-row projections; the sample supports profiling verification's own
  batched dispatch next, not claiming the eager opt-ins accelerate it. Mean
  profiled rates were 21.41 vs 21.88 tok/s; one prompt differed between legs
  in both runs and within each leg, so these are not exact-output benchmarks.
  Synchronized host spans are not exclusive kernel timings; warmup excluded.
  Artifact `mtp-verify-combined-profile/serving`; same server hash as the
  preceding trace.

  **Nested verification wall profile:** opt-in `EXLLAMA_MTP_PROFILE=1` plus
  `EXLLAMA_MTP_PROFILE_DETAIL=1` synchronizes around each batched GDN,
  full-attention and MLP section. Two fresh processes per leg, same three
  128-token 27B CPU-embedding MTP requests, graphs off. All generated IDs and
  acceptance counts matched paired unprofiled controls. For the high-acceptance
  prompt, 26 verification blocks totaled 4.04–4.07 s: GDN sections
  2.35–2.38 s, full attention 0.84–0.85 s and MLP 0.82 s. GDN and attention
  sections include their projections; the MLP section includes its residual
  and normalization. These nested spans overlap the parent and must not be
  added to it. Synchronization reduces high-prompt throughput from
  23.02–23.51 to 20.31–20.44 tok/s, and sampled GPU peaks rose from
  13197–13229 to 13325–13357 MiB. This substantial overhead and launch gaps
  mean the breakdown is not exclusive GPU-kernel timing or a direct speedup
  estimate. It prioritizes further separation of GDN projection vs recurrence
  and matched kernel-level tracing. Artifact `mtp-detail-profile`, server
  SHA-256 `0ad1a2cdf183efe5c267c6b8620eb5e3a919dd865d9452081d6226b494e82af6`.
  No serving default changed.

  **Nested GDN breakdown:** `EXLLAMA_MTP_PROFILE_DETAIL=2` further splits
  GDN into input normalization/projections, convolution/gates/recurrence and
  checkpoint handling, and gated norm/output projection. In two further
  27B processes per leg, high-acceptance prompt 26-batch totals were input
  0.356–0.379 s, core 1.94–2.03 s and output 0.140–0.146 s (within GDN
  parent 2.49–2.61 s). Instrumented throughput was 19.32–19.88 vs
  22.42–22.70 tok/s control; sampled peaks were 13293 vs 13229 MiB.
  The medium prompt differed at token 122 in one pair; the low-acceptance
  prompt differed at token 55 in both pairs, with differing acceptance counts.
  These changes and synchronized nested wall spans limit causal inference:
  the core is a candidate for lower-overhead kernel attribution, not proof
  recurrence itself dominates or an estimate of potential speedup. High-prompt
  IDs and acceptance counts matched in this sample. Artifacts
  `mtp-gdn-subprofile`, server SHA-256
  `30ebc8f7fa607b1613490452dbf7d4bdd01ad4f29f8c33192a0cd714936a3432`.

  **Queued CUDA-event GDN profile:** `EXLLAMA_MTP_PROFILE_EVENTS=1` replaces
  per-section synchronization with queued CUDA events, retaining the level-2
  breakdown. On two fresh 27B processes per leg, high-prompt event runs both
  had 26 batches and reported GDN input 0.288–0.290 s, core 1.50–1.62 s,
  output 0.118–0.126 s, nested in GDN 1.92–2.04 s. Event throughput was
  22.06–22.82 tok/s; controls 23.39–24.33 tok/s, but one control had 34
  batches and a different cooldown history, so this is not a clean overhead
  estimate. Medium output differed at token 122 in one pair; low output at 55
  in one pair, with different acceptance. Sampled peaks were 13229 MiB events,
  13229–13259 MiB control. Event intervals include stream gaps and host
  submission effects and are not exclusive kernel times; events accumulate
  until request reporting, so use bounded diagnostics. This confirms core as
  the next attribution target but does not isolate convolution vs recurrence.
  No event errors reported. Artifacts `mtp-gdn-events`, server SHA-256
  `a4f58e714d9ed668889d901da2c8e0d015dc3386540bddbb3947d5d11c013afd`.

  **Compact rollback view-offset correction:** the scan feasibility probe found
  a concrete one-row accepted-prefix defect in fused CUDA replay. Candle's
  single-element stack can retain a contiguous key view with nonzero storage
  offset; the adapter had passed the allocation base instead. It now passes
  checked offset CUDA views for decay, key and delta. On synthetic four-row
  inputs, pre-fix one-prefix scan-vs-replay max error was 0.010349; fixed was
  0.0000305. All three explicitly offset operands are also regression tested.
  A 27B FP16-state same-packed-forward forced-prefix control reproduced the
  pre-fix error at layer 0/prefix 1 (max 11.6797); after the fix all tested
  prefixes passed a 0.001 storage tolerance, max observed 0.0002442. This
  establishes an actual rollback defect, not that it caused any particular
  earlier serving divergence or resolves packed-vs-eager parity. The existing
  FP32 test remains exact; the new compact oracle allows FP16 rounding
  differences and tests fixed token history only. CUDA synthetic prefix test,
  native serial suite (56 passed, 19 ignored), and Compute Sanitizer memcheck
  passed; initial zero-test sanitizer attempt
  and failed 2B model attempt (checkpoint lacks MTP weights) are retained.
  Artifacts `gdn-prefix-feasibility`. Do not promote MTP or the experimental
  scan yet.

  **Rollback fix serving A/B:** two fresh guarded 27B processes per leg, CPU
  embeddings, FP16 state/activations, graphs off, three 128-token prompts.
  The pre-fix and fixed executables differed only in replay input pointers;
  the MTP-off leg used the fixed executable. Hashes pre
  `0a2d5ea2a01a6479015c2ee14e0e28adcc892da3e4b1e364d07cc285af4f86b0`,
  fixed `76fde4a40f757345c0711766df791e90b59b68b43a301bddc47e3af6f33bd64b`.
  Packed verification and GPU draft were confirmed without admission bypass.
  On the lighthouse prompt, pre-fix first differed from MTP-off at token 26
  (3474 vs 17199) in both runs; fixed selected 17199 there in both runs,
  differing from MTP-off at token 29 in one run and matching all IDs in the
  other. On the bicycle prompt, both MTP legs differed from MTP-off first at
  token 37 in both runs. Pre-fix/fixed differed at lighthouse token 26 and
  bicycle token 72 in both runs. The fix changes that previously observed
  non-tied output, but does not establish full MTP parity. Off/pre/fixed mean
  rates were 20.52/21.52/22.24 tok/s; cooldown and batch counts varied, so do
  not attribute throughput differences to the fix. Sampled GPU peaks were
  12967/13197/13229 MiB; CPU embeddings shift memory to host. Artifacts
  `mtp-offset-fix-ab`, analyzer `tests/qwen35_mtp_rollback_ab_summary.py`.
  Original scratch binary and build log restored.

  **Bicycle fixed-history comparison:** `cuda_real_mtp_fixed_history_compare`
  reconstructed the MTP-off bicycle history through output token 32, then
  compared eager versus four-row packed target forwards over the same forced
  tokens 33–36 on 27B FP16 state/activations. Before that block, convolution
  and recurrent values, ring positions and target KV matched exactly across
  the two reconstructed paths; both drafts matched the forced suffix.
  In the final diagnostic run, eager logits for candidate IDs 3566/20434
  were 20.59375/20.578125, while packed logits were 20.56393/20.58695: the
  host-logit top choice flipped in the same direction as serving at token 37.
  Across all logits max absolute difference was 0.02982. Post-block GDN
  states differed (largest element 0.078125 at the first linear layer; RMS
  0.0003705 for that layer). This fixed-history diagnostic includes host
  tensor reads and may perturb scheduling; it does not reproduce device
  sampling, identify a faulty operation, or establish which state difference
  caused the logit flip. Eager rounds the compact state per token while packed
  verification rounds at the block boundary, among other numerical differences.
  Artifact `mtp-fixed-history/result-final.json`. Preserve MTP parity gate.

  **Fixed-history dtype matrix:** four fresh 27B processes ran that diagnostic
  with FP16/FP32 recurrent storage crossed with FP16/FP32 eager activations.
  Within each cell, starting target linear/KV state and forced drafts matched;
  starting states across cells differ, so this is not a single-input causal
  substitution. FP16-state/FP16-activation eager vs packed top IDs were
  3566/20434; the other three cells both chose 20434. Full-logit max differences
  for FP16/FP16, FP16/FP32, FP32/FP16, FP32/FP32 were respectively
  0.02982, 0.01343, 0.01530, 0.00815; maximum post-block GDN-state element
  differences were 0.078125, 0.03125, 0.005867, 0.001657. Thus storage and
  activation choices both correlate with this fixture's near-tie, but neither
  isolates a unique defective operation or justifies changing production defaults.
  Host readback may perturb timing and only host logits were compared. One
  process per cell, one fixture; no throughput measurement or global parity
  claim. Artifacts `mtp-history-dtype`, analyzer
  `tests/qwen35_mtp_history_dtype_summary.py`.

  **Core CUDA-event split:** level 3 plus event profiling separates preparation
  (convolution, gates and convolution-state update) from per-row recurrence,
  output assembly and recurrent state/checkpoint handling. In two 27B
  processes per leg, the medium-acceptance prompt had 31 verification batches
  in every run: event spans were 0.738–0.746 s preparation and 1.095–1.099 s
  recurrence/checkpoint work, nested inside 1.850–1.861 s core. Event throughput
  was 19.46–19.52 vs 20.55–20.58 tok/s controls. One medium output differed
  at token 122. The high-acceptance prompt differed in batch/cooldown history
  in one pair; both low-prompt pairs differed at token 55 and in acceptance.
  Event stream spans include gaps, profiling changes timing and execution, and
  the recurrence span includes checkpointing, not just recurrence kernels.
  This prioritizes kernel/launch attribution or a rollback-preserving scan
  prototype, not a proven speedup or a correctness claim. Sampled peaks were
  13229–13259 MiB events, 13197–13261 MiB controls; no event errors reported.
  Artifacts `mtp-gdn-core-events`, server SHA-256
  `478f0e8458c8f23133e0686c985d1b9f1e047c987a36367527a82e1455ec4aeb`.

  **Four-row dispatch inventory:** a test-only trace directly invoked the
  automatic verification projection path once per packed text-layer weight
  on the 27B checkpoint, using zero FP16 inputs and four rows. In this one
  RTX 5060 Ti process, 382 of 400 projections selected GEMM and 18 selected
  QTIP; the latter were 5120→1024, 4-bpw MUL1. The largest GEMM groups were
  86 5120→17408 4-bpw MLP projections, 42 5120→6144 and 42 5120→10240
  4-bpw projections, and 37 17408→5120 4-bpw down projections. This excludes
  the LM head and dense projections, measures dispatch/counts rather than time,
  and uses a direct synthetic input rather than a complete MTP run. GEMM
  autotune choices may vary between processes. Prioritize equivalent-boundary
  timings for these large groups; do not infer kernel speed from counts alone.
  Artifact `mtp-verification-dispatch/inventory.log`; ignored test
  `cuda_real_mtp_verification_dispatch_inventory`, enabled with
  `MATCHED_MTP_DISPATCH_TRACE=1`. No serving behavior changed.

  **27B verification-dispatch screen:** guarded CPU-embedding MTP, two fresh
  processes per leg in alternating order, three 128-token prompts, FP16
  state/activations and graphs off. Auto QTIP/GEMM, GEMM-only autotuning and
  fixed shape 4 averaged 21.31, 20.99 and 21.18 tok/s respectively; all
  sampled whole-GPU peaks were 13229 MiB. Acceptance/cooldown counts matched
  across the six processes; one GEMM-only completion differed from its
  paired auto run at token 122. The setting was verified, but per-kernel
  dispatch was not traced; two processes and variable timings do not justify
  a dispatch change or a kernel-speed claim. Artifact `mtp-tile-screen`,
  measured server SHA-256
  `b90b27ea4e72c55b7152812bfb1422a0cd64c7970eaaf352e8fa5d681cc7f690`.

  **Guard-bypassed MTP follow-up:** with explicit operator authorization,
  `EXLLAMA_MTP_WDDM_PROTECTION=0` bypassed the Windows admission check, so
  packed MTP ran with GPU-resident embeddings as well. Two fresh processes
  per leg, three 128-token prompts, debug statistics enabled and graphs off,
  measured mean default/CPU-embedding/combined-kernels/combined-plus-CPU
  20.94/21.24/21.65/21.63 tok/s; sampled whole-GPU peaks were 15629,
  13197–13229, 15629 and 13229 MiB. All legs confirmed actual drafts and target
  batches; acceptance and cooldown varied by prompt and process, and results
  are short instrumented, unmatched-workload samples. At least 50633 MiB
  (about 49.4 GiB) host physical memory remained available in the 250-ms
  samples; GPU-to-host paging
  was not measured and cannot be ruled out. Bypassing admission does not prove
  the normal guarded path admits safely. All four MTP legs differed from their
  non-MTP counterparts at prompt 2/token 26, with substantially different top
  logits as above; outputs also differed between some MTP legs/repeats. This
  does not establish a specific fault or MTP parity. Artifact
  `mtp-wddm-bypass-ab/{smoke,serving}`; analyzer
  `tests/qwen35_mtp_combo_summary.py --all-embeddings --wddm-bypass`.

  **Long-prompt text gate:** with MTP off, two fresh processes per leg, one
  1,886-token prompt / 128-token completion at context 4,096, mean decode was
  default/CPU-embedding/combined-kernels/triple 19.49/19.36/20.65/20.62 tok/s.
  The triple leg was +5.80% vs default in this sample. Sampled whole-GPU peaks
  were 15751 / 13159–13319 / 15751 / 13255–13257 MiB; prefill times ranged
  7.67–8.02 s, and sampled minimum available host physical memory remained at
  least 49 GiB. Every completion ID sequence matched the default and its own
  repeat, although some logprob-entry sequences varied across repeats. This is
  one repetitive long prompt, not a broad long-context or full-logit gate;
  host/GPU paging and transient allocator peaks were not measured. Artifact
  `long-context-optins-ab/serving`, analyzer
  `tests/qwen35_long_context_summary.py`; same measured server hash as above.

  **Grouped-decode smoke:** two concurrent 128-token requests, two fresh
  processes per leg, `--decode-batch-size 2`, FP16 recurrent state/activations,
  graphs off. Diagnostic `EXLLAMA_TRACE_DECODE_BATCH=1` confirmed at least one
  successful two-lane batch in each process; the fraction of grouped steps is
  unknown. Default/CPU-embedding/combined-kernels/triple mean aggregate rates
  were 20.82/20.86/21.00/21.03 tok/s, with sampled GPU peaks
  15623 / 13095–13159 / 15527–15623 / 13127 MiB. Single-row imported kernels
  also dispatched during each experimental server's warmup, but grouped
  projections use the batched path; the small rate differences are not proof
  of a grouped-kernel gain. Each leg repeated its IDs in this sample. The
  triple leg differed from both grouped default and its earlier independent-lane
  control at request 1/token 49 in both runs; other legs matched their
  corresponding controls. The independent control used the earlier binary
  without this trace hook, so this does not isolate a cause. Grouped parity
  for the combination is not established, independent of the MTP findings. Artifact
  `grouped-optins-ab/serving`, analyzer `tests/qwen35_grouped_optins_summary.py`;
  measured server SHA-256
  `e04a0c35e70bf9f48bdee47c0baca0658599ba516da991acf5f58ddd6eddaff4`.

  **Real CPU-vision smoke:** the same 27B checkpoint's real CPU vision tower
  processed a deterministic synthetic 56×56 PNG (SHA-256
  `ccf1079776192169fea4c31e75d3a4ca7d8dd858e6899c34377166e7b1f9d584`),
  followed by 64 decoded tokens in two fresh processes per leg (MTP off).
  The image prompt used 87
  tokens. Default/CPU-embedding/combined-kernels/triple mean decode rates were
  20.57/20.41/21.77/21.73 tok/s; sampled GPU peaks were 15367/12967/15367/
  12967 MiB. All generated IDs matched default and repeats, but logprob entries
  varied across repeats. These are decode-only rates; vision preprocessing and
  tower latency are not included. One synthetic image is not broad vision
  parity or a GPU-vision/MTP-image test. Artifact `vision-optins-ab/serving`;
  analyzer `tests/qwen35_vision_optins_summary.py`; same measured server hash
  as the grouped-decode smoke.

  **Decision for this evaluation:** retain all three options as experimental;
  do not promote the combination or change serving defaults. Long-prompt and
  single-image ID checks passed in these narrow samples, but grouped and packed
  MTP output parity did not. The guard-bypassed MTP run does not demonstrate
  safe normal WDDM admission. Broader images, cold/pressured host memory,
  longer replay, other GPUs and MTP-image interaction remain unvalidated.
  Revisit them only for a specific promotion decision; the current result is
  sufficient to close this evaluation as opt-in, not a reason to block other
  performance work.
- **Promotion decision:** require reproducible supported-shape numerical and
  state-isolation tests; characterized drift and repeatability across workloads;
  graph capture/recapture or an explicit acceptable fallback policy; and
  repeated matched 2B/27B short/long serving A/Bs for throughput, latency and
  peak VRAM. Present per-shape results and the remaining regressions to the
  owner. Possible outcomes are retain opt-in, enable only demonstrably eligible
  shapes, or make it default; a single fast 27B split is not sufficient.

1. **Make the comparison diagnostic and reproducible.**
   - Pin source revisions, toolchain, generated artifacts, checkpoint/config/
     tokenizer hashes and device/driver; retain the current reference and
     `qwen35_matched_ab.py` results. Record the exact Rust test binary and
     upstream extension hashes, build flags, graph configuration, actual kernel
     dispatch and whether any layers or caches are offloaded. Record clock,
     free VRAM and concurrent processes before each serial CUDA run.
   - Extend the existing harness to separate model load, warmup, graph build,
     prefill, first decode and steady replay; capture both host wall time and
     synchronized GPU timing, and per-stage/per-layer costs for EXL3 linear,
     GDN/conv, attention/KV, MLP and sampling/transfer. Attribute peak and
     retained allocations by weights, KV, recurrent state, scratch, graph
     buffers and allocator reserve; report a timeline, not only sampled peak.
     Instrumentation must be opt-in and its overhead measured.
   - Use matched 2B and 27B checkpoints, cache/context lengths and dtypes,
     identical fixed teacher-forced IDs, and a separately measured greedy
     serving workload. Include both short requests and long replay, repeated
     fresh processes and request recapture. Alternate A/B order, report all
     samples and peak VRAM, and distinguish full-logit host transfer from
     device sampling. The upstream BC-attn/GDN-off switch does not disable all
     graphs; label each ablation precisely and verify it actually dispatches.
   - Use the recorded position-6 and grid/near-tie evidence to interpret
     teacher-forced full logits, margins and FP32/FP16 recurrent-storage A/Bs.
     Investigate a new mismatch only to the extent needed to validate a change;
     one differing argmax is not evidence that either implementation is wrong.
     **Exit:** reproducible timings and memory
     attribution, trace-confirmed paths and a documented numerical divergence
     or a clearly bounded remaining uncertainty.

2. **Rehearse the upstream import contract on the highest-impact measured
   component.** Inspect the pinned reference and its license, dependencies,
   call sites, launch configuration, ABI, dtypes, strides, alignment, scratch,
   stream/synchronization and graph lifetime requirements. Record exact source
   hashes, provenance, local adaptations and generated PTX/cubin flags and
   hashes; preserve attribution and keep the previous artifact for rollback.
   Prefer an upstream kernel or a faithful native port over a new algorithm.
   Python/Triton may generate or test artifacts during development, but must
   not be needed to build or run the server. Provide model-free CPU fixtures,
   fail-closed shape/device checks and a serial real-CUDA operation comparison
   against upstream. Assemble changed PTX with `ptxas -arch=sm_80` and also
   validate launches on the actual device. **Exit:** one real upstream source
   import with reviewable provenance, numerical tests, actual dispatch proof
   and a matched performance/memory A/B; a local fix merely inspired by
   upstream does not satisfy this rehearsal.

3. **Port the measured bottlenecks in priority order, one path at a time.**
   - **Packed projections and MLP:** compare upstream EXL3 GEMM/GEMV, weight
     layout, activation precision, fused operations, scratch and launch shapes
     against local packed paths. Import or adapt the winning eligible upstream
     paths without requantizing; test supported bitrates/codebooks, tails,
     batch sizes and CPU references. Preserve the existing fallback.
   - **GDN and convolution:** compare recurrence precision, fused decode,
     temporary per-layer pools, convolution layout and workspace lifetimes.
     Only change the row-major circular ring if an attributable upstream port
     wins; if changed, explicitly migrate or invalidate incompatible RAM/SSD
     snapshots and validate rollback, lane isolation, recapture and continuation.
     Never restore the unsafe persistent arena without independent slot
     ownership, release, exhaustion and cross-layer isolation tests.
   - **Attention and KV:** implement the FP16 direct paged decode/prefill AOT
     paths from G5c where supported, with direct numerical and layout tests;
     then extend to packed quantized-KV direct paths and graph-safe MTP target
     state as specified in G5c. Confirm no FP16 staging allocation on quantized
     direct paths and preserve eager fallback for unsupported configurations.
   - For each candidate, first establish isolated per-operation upstream parity,
     then end-to-end fixed-ID logits/greedy comparisons and matched on/off
     throughput **and** peak-VRAM measurements. Keep only changes whose
     correctness and measured tradeoffs justify them; document precision drift
     and unsupported shapes. Do not infer a production win from a smoke test.

4. **Align graph granularity and memory management after attribution.** Begin
   the attention/graph profiling in the current tranche while GEMV remains
   experimental; only then select and implement a graph strategy. Map
   upstream's captured component/block graphs, preallocated workspaces,
   stable addresses, update parameters, cache keys and invalidation/recapture
   rules onto the Rust runtime. Prototype component-level replay with no
   per-token graph allocation churn; measure capture separately from steady
   replay and include the existing whole-forward graph and eager baselines.
   Validate long positions (including the known position-1,403 failure),
   repeated requests, changing positions and sequence lengths, compact and
   FP32 recurrent state, reset, snapshot/restore, ragged lanes, errors and
   fallback. Quantized-KV/MTP replay follows G5c's explicit gates. Keep both
   strategies opt-in until real-CUDA parity, stable peak VRAM, and repeatable
   2B/27B serving wins are demonstrated; remove or retire an inferior path
   only after rollback coverage and a documented decision.

5. **Raise scale only after the single-lane paths are sound.** Complete G5b's
   VRAM-guarded admission and decode-batch ceilings with eager fallback, then
   exercise singleton, mixed-length/ragged, slot exhaustion/reuse and
   cancellation/rollback workloads. Compare upstream and Rust aggregate and
   per-lane throughput, latency, parity and VRAM at matched batch/context
   sizes. Finish the quantized-KV/MTP and AOT work under G5c rather than
   claiming upstream parity from the FP16 single-lane results alone.

**Program acceptance:** fixed-token per-operation and end-to-end parity on
model-free fixtures and opt-in real CUDA, with any remaining drift and changed
greedy IDs explicitly characterized; no correctness, snapshot or isolation
regression; trace-confirmed upstream-aligned paths and licensed reproducible
artifacts; matched 2B/27B direct and serving benchmarks reporting throughput,
latency and peak VRAM. Compare against both pinned upstream and the frozen Rust
baseline. Upstream throughput is a target, not a guarantee or a substitute
for correctness; record remaining gaps and fallback decisions rather than
claiming completion from a single workload.

### Deferred serving and product work

- Cross-request prefill and continuous slot eviction are separate from the
  completed decode scheduler and from G3's validated paged-KV scope.
- Extend reasoning/tool-output protocol support as families are ported.
  Docker, crates.io publication, Anthropic `/v1/messages`, and structured
  logging remain optional.

### G5 — Decode graphs, batch scale, and AOT attention (L)

Upstream defaults CUDA graphs on and captures whole decode blocks from
AOT-compiled Triton cubins (`bc_attn`, `bc_split`); our replay is opt-in and
packed replay is not production-validated.

- G5a compact correctness gate: retain captured mask and identity buffers,
  materialize the zero-cursor ring at offset zero on write-back, and use
  auto-free for compact decode graphs. The unchanged CUDA recapture fixture
  passed. The matched 2B A/B (same settings as the G6 diagnostic) measured
  median decode 38.82 → 47.25 tok/s packed and 64.31 → 71.34 tok/s dense
  FP16, with all 192 generated IDs matching per weight mode. Replay stays
  opt-in (D4). A further short packed FP16-state A/B on the RTX 5060 Ti
  measured 2B eager/graph median decode 39.62/48.32 tok/s and sampled peak
  2245/2349 MiB; 27B measured 19.67/16.58 tok/s and 15365/15891 MiB.
  Both 32-token prompts (and an 8-token warmup) matched greedy IDs, with a
  new graph capture on each request. Driver `tests/g5a_graph_ab.py`, raw logs
  and IDs `C:\\Users\\fakez\\exllama-ab\\g5a-ab-6b88259`; executable built
  with `build.bat` from git archive `6b88259` (archive SHA-256
  `e221be59d635f1b9cb955c4386d4c2fd41b6218bea913c83bdce563b55a2108f`,
  executable SHA-256
  `adbce2ee07855061dec68430d0fc99f05948e6a07144b7fdfb210d07db260e2b`).
  These short runs do not establish long replay or recapture acceptance;
  graphs remain opt-in.

  A separate matched direct-decoder comparison against upstream 1.7.4 at
  `01194eba7a506a160ec9e05c8e172f2361a0b519` used identical checkpoint paths,
  32 fixed prompt IDs and 64 teacher-forced continuation IDs, FP16 recurrent
  state and KV, 1024-token cache, one lane, and a full-logit device-to-host
  transfer plus host argmax on each step. Two fresh processes per case on the
  RTX 5060 Ti; throughput below is the mean of per-run rates over the final
  56 steps (first eight excluded), and VRAM is sampled total GPU peak range:

  | Model | upstream default | upstream BC-attn/GDN off | Rust eager | Rust graph |
  |---|---:|---:|---:|---:|
  | 2B tok/s | 184.82 | 94.74 | 38.21 | 47.83 |
  | 2B peak MiB | 1491 | 1395 | 2213 | 2349 |
  | 27B tok/s | 27.51 | 26.08 | 19.30 | 17.25 |
  | 27B peak MiB | 13915–14053 | 13989–13999 | 15237 | 15859 |

  Upstream traced BC-attention builds; the no-BC leg disables only BC-attn
  and BC-GDN, **not all upstream graphs**. Rust graph capture occurs in its
  first timed decode; 27B first decode took 2.73s eager / 3.11–3.13s graph,
  motivating exclusion of early steps above. Upstream loads with a 256-token
  autosplit warmup, so prefill/first-step timing is not directly matched. This
  measures direct decoder plus full-logit transfers, not serving throughput;
  output parity was exact for all 64 2B argmax predictions but the 27B default
  upstream differed at one of 64 positions (index 6: upstream ID 9419, all
  other legs ID 198). Inputs remain identical after that difference. A
  full-vocabulary position-6 probe (248,320 logits) found upstream default
  top IDs 9419/198 at 14.390625/14.3828125 (margin 0.0078125); upstream
  BC-off ties those IDs at 14.359375 and selects 198; Rust eager and graph
  match each other exactly and put 198/9419 at 14.409692/14.399131 (margin
  0.010561). Against upstream default, BC-off max/RMS absolute logit error
  is 0.19336/0.02720 and Rust is 0.34273/0.04903. Upstream returns FP16
  logits cast to FP32 for the probe, while Rust returns FP32 logits; thus
  this bounds a near-tie but does not by itself attribute a layer or isolate
  output-rounding effects. An opt-in position-6 trace recorded embedding and
  all 64 block outputs for 27B FP16-state eager execution. Compared with
  upstream default, the Rust embedding RMS delta was 4.49e-10; after block 0
  the max/RMS delta was 0.00263/8.37e-5, and later differences accumulated.
  This locates an early observable divergence, not its first responsible
  operation. Instrumenting upstream disables its deferred residual fusion,
  though traced versus untraced probe logits matched exactly in this run;
  Rust traced versus untraced probe max/RMS differed by 0.01436/0.00219
  (same 64 argmax IDs), so this trace perturbs or exposes numerical variation
  and must not be used as proof of the uninstrumented path's exact error.
  A subsequent block-0 stage trace compared matching upstream and Rust
  normalization, attention output, and MLP input/output. Before rounding, the
  Rust normalized GDN input differed from upstream by max/RMS 0.003220/
  0.000192; rounding the Rust input to FP16 reduced that to 1.79e-6/3.43e-8,
  so most of that input difference is an output-dtype boundary, not evidence
  that the normalization algorithm is wrong. Attention-output max/RMS was
  0.001028/4.65e-5 and MLP-output 0.001602/6.20e-5; upstream default vs
  BC-off attention output also differed (0.000337/4.02e-5). The further
  instrumented upstream probe logits still matched its untraced run exactly;
  Rust traced vs untraced max/RMS was 0.02349/0.00343 with the same argmax
  IDs. A more invasive GDN trace compared Rust eager with upstream BC-off,
  forcing upstream's separate QKV/Z projections for the traced step. Both
  traced logits matched their respective untraced BC-off/eager probes exactly
  in this run. QKV output max/RMS delta was 0.01880/0.001064 (still
  0.03125/0.001069 after rounding Rust output to FP16); convolution output
  0.125/0.002268 and recurrence output 0.015625/0.000360. The beta gate
  matched exactly after rounding Rust's captured FP32 beta to BF16, as the
  compact scan does. This identifies a pre-convolution projection difference
  under these traced inputs, but cannot attribute it to a kernel: projection
  modes differ and the upstream BC-on fused path was not inspected. A separate
  controlled QKV projection now feeds both implementations the exact same
  traced FP16 input and real 27B layer-0 packed 4-bpw/mul1 weights. Upstream
  `exl3_gemm` with FP16 output vs Rust packed projection: Rust F16 max/RMS
  delta 0.03125/0.001641, Rust F32 0.01880/0.001064 (10,240 outputs).
  Against an FP64 dot of Rust's **FP32-dequantized** weights, upstream F16
  max/RMS was 0.01585/0.000906, Rust F16 0.03870/0.001487, and Rust F32
  0.00480/0.000581. A follow-up using the same inputs and weights with upstream
  FP32 output measured 0.00229/0.000247, closer to this reference than Rust
  FP32. Upstream FP16 output was exactly FP16-rounded upstream FP32 for all
  10,240 outputs; Rust FP16 differed from FP16-rounded Rust FP32 for 5,508
  outputs (max delta 0.03125), showing that its output-dtype paths do more
  than round the same intermediate. These are fixture-specific findings, not
  evidence of general whole-model accuracy. Disabling upstream FP32 GEMV alone
  also permits its default INT8 GEMV and produced a much larger RMS error
  (0.00911 FP16); disabling **both** produced a shape-4 GEMM and RMS error
  0.001286 FP16 / 0.000428 FP32. PyTorch CUDA profiling now confirms that the
  upstream default for this shape launches `exl3_gemv_fp32_kernel<4,false>`;
  forcing `EXL3_FP32_GEMV=2` and disabling INT8 gave bit-identical FP16 and
  FP32 outputs. The local packed path instead selects the vendored cooperative
  `exl3_gemv_kernel` (see `exllama_gemv_with_cfg`): its FP16-output instance
  explicitly stores the pre-output-Hadamard sum as FP16 and then applies a
  half-input Hadamard, whereas its FP32 instance retains the sum in FP32.
  The profiled upstream FP32 GEMV performs the output Hadamard on FP32 values
  and rounds only at the final FP16 store. This identifies the extra
  intermediate rounding responsible for the local output-dtype-path behavior;
  different GEMV implementations also explain why the same-output-dtype
  comparison cannot be reduced to final rounding. Local source SHA-256
  `f20f24f846879d4706a49a3030288920f80f86d5f25fdb59c689091692af8893`;
  pinned upstream FP32 GEMV source SHA-256
  `69af015e7e6fb0e30d1659ac5f9464096e57c4238ae62781d932a661d1d55797`.
  Profiling is opt-in via `MATCHED_PROFILE=1`.

  **Causal near-tie investigation:** on the 27B fixed teacher-forced sequence,
  replacing only upstream layer 0's output for the discrepant token with the
  recorded Rust output changed the upstream default FP16 logits from
  198/9419 = 14.3828125/14.390625 to an FP16 tie at 14.390625, so argmax
  selected 198. Identity wrapping and injecting upstream's own recorded output
  retained 9419; each intervention was repeated twice. Replacing only the
  layer-0 GDN output was also sufficient for the tie; replacing only its MLP
  output was not. Conversely, injecting the upstream layer-0 output into Rust
  did not change its 198 selection. These single-step interventions keep each
  runtime's earlier recurrent/KV history, so they establish sufficiency in
  this hybrid execution, not a unique source operation.

  The tie is not the whole story. With a diagnostic FP32 upstream LM head,
  upstream identity selected 9419 by 0.003796; substituting the Rust block-0
  output narrowed the margin to 0.000227 but still selected 9419. Replacing
  upstream's output after Rust block 26 also retained 9419, while additionally
  replacing attention output at block 27 with the recorded Rust value selected
  198 by 0.000716; replacing only block-27 MLP did not. Each was repeated
  twice. A sweep of recorded Rust block outputs showed the FP32-head selection
  changed between block 26 and block 27 for this input. The attention output
  includes each runtime's different previous KV history, so this does not
  isolate attention projections, cache contents or an individual kernel.
  The evidence supports a distributed precision-sensitive near-tie, with
  upstream FP16 output rounding/tie-breaking sufficient to flip a hybrid
  block-0 intervention and block-27 attention sufficient under a separate
  FP32-head intervention. It does **not** prove a single uniquely necessary
  operation or which full-model answer is more accurate. Artifacts are host
  `C:\\Users\\fakez\\exllama-ab\\causal2-*`, `causal-f32head-*`,
  `causal-f32-layer*`, and `causal-layer27-*`; summarize selected runs with
  `tests/qwen35_causal_summary.py`. Injections are test-only, require eager
  Rust, identical prompt/state dtype, and do not validate production replay.
  The projection reference is not a full-FP64 dequantization or whole-model
  accuracy claim; output precision and selected kernels differ, and no timing
  comparison was made.
  The opt-in oracle, CUDA test, CPU reference and analyzer are
  `tests/qwen35_upstream_projection.py`, `cuda_real_qkv_projection_matches_upstream`,
  `qwen35_real_qkv_f64_dot_reference`, and `tests/qwen35_compare_projection.py`.
  Host outputs are in `C:\\Users\\fakez\\exllama-ab\\qwen4-oracle\\qwen35-qkv*.json`.
  The staged ksplit=1 import improves that real QKV comparison: max/RMS
  vs upstream is 0.001953/0.000029 for F16 output and 0.0000191/0.0000020
  for F32 output; split-order differences prevent an exact-match claim.
  An alternating matched serving A/B (two fresh processes per leg, three
  64-token prompts each, eager, FP16 recurrent state, peak sampled with
  `nvidia-smi`) found:

  | activations | model | baseline/import median tok/s | baseline/import peak MiB | output parity |
  |---|---|---:|---:|---|
  | FP32 | 2B | 39.08 / 39.73 | 2245 / 2245 | all 6 completions match |
  | FP32 | 27B | 19.52 / 19.25 | 15333–15365 / 15365 | all 6 match |
  | FP16 | 2B | 42.98 / 43.77 | 2245 / 2245 | all 6 match |
  | FP16 | 27B | 20.81 / 20.56 | 15367 / 15367 | 2 of 6 differ, both at token 37 |

  These are short, one-lane comparisons, not sufficient for promotion; the
  27B regression and reproducible greedy drift keep the import experimental.
  `EXLLAMA_UPSTREAM_FP32_GEMV=1` disables unvalidated whole-forward graph
  replay and falls back to existing kernels on unsupported shapes. Driver
  `tests/qwen35_import_serving_ab.py`; host artifacts `upstream-gemv4-serving`
  and `upstream-gemv4-serving-f16`. Rust server SHA-256
  `a7264c1756acab08201b5634d3a94e5d7e513c26de9a619a885cd4a3e958eff7`.
  The direct-decoder teacher-forced A/B also found one differing 27B argmax in
  64 positions, while 2B matched.

  A teacher-forced full-vocabulary replay of the actual 27B serving divergence
  (same 26 prompt IDs and first 37 baseline output IDs) found baseline top
  logits ID 3566/20434 = 20.59375/20.578125, while the import produced a tie at
  20.578125; full-logit max/RMS difference was 0.05469/0.004658. Separately,
  live top-logprob runs saw the import favor 20434 by 0.015625 or tie it with
  3566; the token difference persisted in both runs. This demonstrates a
  precision-sensitive near tie but not whether either output is more accurate.
  Probe test `cuda_real_serving_divergence_probe`, analyzer
  `tests/qwen35_compare_serving_probe.py`, host artifacts `gemv4-divergence-logprobs`
  and `qwen4-oracle/serving-probe-{base,import}.json`.

  **Verified-baseline repeatability follow-up (2026-12-19):** eight fresh
  processes of the hash-verified restored sm_80 server reproduced the run-4
  divergences at prompt 1/token 70 and prompt 2/token 29. A fresh direct probe
  did not reproduce prompt 2, because it omitted the serving harness's
  warm-up and earlier requests. Optional `MATCHED_PROBE_REPLAY=1` replay of the
  fixture's warm-up and prior-request IDs, with per-token device sampling and
  engine-style resets, reproduced both serving outcomes exactly: prompt 1
  replay runs 3/7 and prompt 2 replay runs 2/10/11 matched the serving run-4
  token, chosen logprob, and all five top-logprob entries. Both cases had tied
  top logits; device argmax selected the higher ID on the tie while host raw
  sorting selected the lower ID. This establishes the near-tie/device-argmax
  mechanism and the importance of request history, but does not identify the
  first numerically divergent kernel or establish which output is more
  accurate. Artifacts: host `baseline-repeatability-sm80/replay-history-p1`
  and `baseline-repeatability-sm80/replay-history-p2-more`; driver
  `tests/qwen35_repeat_divergence_probes.ps1`; analyzer
  `tests/qwen35_compare_repeat_probes.py`. No serving default changed.
  Replayed stage tracing (`baseline-repeatability-sm80/trace-p1-stage27` and
  `trace-p1-full27`) reproduced the exact prompt-1 flip: stable run 1 selected
  25721 and flipped run 0 selected 1902 with the serving logprob/top entries.
  Layers 0–26 and the layer-27 input/normalized input/Q projection/Q-after-RoPE
  were bit-identical; the first difference was in the layer-27 K and V projection
  outputs, then propagated through attention, o_proj, and MLP. This localizes the
  numerical separation to the K/V projection dispatch/launch, but does not yet
  identify a faulty kernel or establish which output is more accurate. Per-repeat
  Cargo logs and opt-in `-PackedExact`/`-GemvCfg` probe controls were added.
  The 27B layer-27 Q/K/V weights are 5-bpw MUL1 and use the autotuned packed
  GEMM rather than those GEMV controls. In 16 logged fresh-process replays,
  shape 2/grid 36 corresponded to stable logits in 12 runs; shape 2/grid 32
  reproduced the exact flip in two; shape 3/grid 32 and 36 each produced a
  different logit variant. A test-only override for the 5120x1024 5-bpw FP16
  output shape then forced shape 2/grid 32 and grid 36: each reproduced its
  respective full-logit outcome in all three fresh processes (3/3 vs 3/3),
  with no reported fused fallback. This establishes that the selected grid can
  change this replay outcome, not that either result is more accurate or that
  a kernel is faulty. The override applies to every matching projection and
  the entire replay history; it does not isolate a single layer or token.
  Isolated layer-27 K/V tests using the captured identical normalized input and
  real weights reproduced each grid's corresponding replay projections exactly:
  64 launches each in three fresh processes per grid. Against an FP64 dot over
  Rust-dequantized FP32 weights (not full-FP64 dequantization), grid 32/36 K
  RMS error was 0.0004081/0.0004099 and V was 0.0003444/0.0003721; individual
  elements favored either grid. This one fixture does not establish a general
  accuracy winner. The isolated test has per-call host readback and is not a
  performance benchmark. Artifacts: host `baseline-repeatability-sm80/trace-p1-tune27`,
  `trace-p1-tune-grid{32,36}`, and `layer27-kv-isolated`; analyzer
  `tests/qwen35_kv_grid_summary.py`. The narrow fixed-grid serving A/B is
  recorded next; broad determinism, parity and device coverage are not
  established. No serving default changed.

  **Fixed-grid opt-in serving A/B:** experimental
  `EXLLAMA_GEMM_5120X1024_GRID=32|36` pins only eager single-row
  5120x1024 5-bpw MUL1 FP16-output GEMMs to shape 2; default remains autotuned.
  The policy rejects grids larger than the device SM count and launch failures
  propagate; it conservatively disables decode/MTP verification graphs.
  On the RTX 5060 Ti, two fresh replay processes per grid produced exactly
  matching full logits within each grid at prompt 1/token 70 and prompt 2/token
  29, and the two grids reproduced the respective prior different decisions.
  Alternating matched HTTP serving (two fresh processes per leg, three prompts,
  96 greedy tokens, one warmup, FP16 activations/state, graphs off) gave means:

  | model | default | grid 32 | grid 36 | sampled GPU peak MiB |
  |---|---:|---:|---:|---:|
  | 2B tok/s | 41.15 | 41.36 | 41.81 | 2245 all |
  | 27B tok/s | 20.45 | 20.44 | 20.49 | 15367 all |

  The fixed policy did not dispatch on 2B, so those rate differences are noise,
  not benefits. On 27B each fixed grid's two serving runs had matching IDs and
  logprob entries on all three prompts; default repeats differed at prompt 1
  token 37 and all three logprob sequences. Grid 32 differed from default run 0
  at prompt 1 token 70 and prompt 2 token 29; grid 36 matched that run. Sampled
  whole-GPU peaks and two-process repeatability do not establish transient VRAM,
  general determinism, long-context parity, or a meaningful throughput difference.
  Each policy can choose a different near-tie result; neither is proven more
  accurate. Artifacts `fixed-grid-policy/replay-grid{32,36}` and
  `fixed-grid-policy/serving`, analyzer `tests/qwen35_grid_policy_summary.py`;
  measured server SHA-256 `E72AB835FDB26D31186C4E7916A86B147E8EC85A61EFEA0B53967DA3D320058D`.
  The benchmark used graphs disabled; subsequent conservative graph guards do
  not alter that path. No default promotion is justified.

  An explicit multi-split experiment now supports `ksplit=1..16` (clamped to
  input chunks) with per-call zeroed workspace; this is **not** upstream's
  occupancy-based automatic policy. Synthetic CUDA checked splits 1, 2, 3, 7
  and 16 repeatedly; real 27B QKV projections passed for 1, 2, 4, 8 and 16
  with documented FP16 rounding tolerance. Alternating, eager, FP16-activation
  serving A/Bs (two processes/leg, three 64-token prompts) measured:

  | model | baseline | split 1 | split 2 | split 4 | split 8 | sampled peak |
  |---|---:|---:|---:|---:|---:|---:|
  | 2B median tok/s | 43.21 | 42.84 | 42.65 | 42.70 | 42.29 | 2245 MiB all |
  | 27B median tok/s | 20.83 | 20.60 | 20.94 | 21.39 | 21.53 | 15367 MiB all |

  All six 2B completions matched baseline at each split. On 27B, split 1 and
  split 8 each differed in two of six completions, split 2 in three, and split
  4 in two; split 4 also differed between its two runs. Thus 27B throughput
  improved at larger splits on this workload, but numerical drift and
  repeatability still block default promotion. These are short, sampled-peak
  runs, not proof of no transient memory cost or a dynamic-dispatch policy.
  Host artifacts `upstream-gemv4-splits-serving[-2b]`; server SHA-256
  `142a4e541d04c4687a8ef9559e2c35691c5d6d573c964b25d129a9ae45cf1cf7`.
  These are diagnostic, not promotion gates.
  Artifacts: host `C:\\Users\\fakez\\exllama-ab\\matched-layers-27b`,
  `matched-stages-27b`, and `matched-gdn-27b`; compare with
  `tests/qwen35_compare_layers.py` or `tests/qwen35_compare_gdn.py`. Enable
  the expanded upstream trace with `MATCHED_GDN_TRACE=1`, BC-GDN disabled,
  `MATCHED_LAYER_TRACE_INDEX` and Rust eager mode. With FP32 recurrent state on
  both sides, a separate position-6 probe yields an upstream FP16-output tie at 14.390625
  for IDs 198 and 9419; Rust picks 198 by 0.000144, and its max/RMS difference
  from upstream is 0.04946/0.01020. The model-free CPU test
  `deltanet_storage_precision_against_f64_reference` compares a 128-step
  synthetic recurrence to an independently computed FP64 reference: max
  output error is 2.7e-8 with FP32 state versus 6.74e-5 with emulated FP16
  persistent-state rounding. This demonstrates storage error on that fixture,
  not overall model accuracy or upstream-vs-Rust correctness. The real-model
  case implicates a precision-sensitive path but does not prove which operation
  causes the difference.
  Full probe artifacts are under host `C:\\Users\\fakez\\exllama-ab\\matched-logits-27b`
  and `matched-logits-27b-f32`, summarized by `tests/qwen35_compare_probes.py`;
  `MATCHED_LOGITS_INDEX` and `MATCHED_RECURRENT_DTYPE` select probe and storage.
  These results motivate importing upstream component kernels/graph strategy,
  but do not prove which individual divergence causes the remaining gap. Harness:
  `tests/qwen35_matched_ab.py`, `tests/qwen35_upstream_decode_bench.py`, and
  ignored `cuda_matched_decode_benchmark`. Artifacts and logs:
  `C:\\Users\\fakez\\exllama-ab\\matched-upstream-timing`; Rust test binary
  SHA-256 `3450e558b7fd8adf55ccd8186aa5c62f2ec506aec31f1f6af1ac257e95a05898`.
  Continue packed graph work per the
  [graph entry](#cuda-graph-decode-path--implemented-2026-12-03): preallocated
  workspaces to avoid graph allocation churn (27B measured 0.10 tok/s) and
  the `CUDA_ERROR_INVALID_VALUE` replay failure at position 1,403 on the
  folded-FP16 2B.
- G5b: raise admission and decode-batch ceilings toward upstream scale
  (generator 256, decode slots 32) behind the existing VRAM admission-guard
  pattern; D4 decides whether dense replay becomes default (measured dense
  gain is only +0.5–2.5%).
- G5c: port upstream's Triton paged-attention decode/prefill kernels to AOT
  PTX with the proven [FLA recipe](third_party/exllamav3/fla/README.md)
  (hash-checked extraction, `ptxas` validation, Candle loader), including the
  FP16-KV and quantized-KV (`qc`) direct paths and graph-capture
  compatibility. Direct quantized prefill and decode must read packed KV and
  dequantize inside attention, with no separate FP16 KV staging buffer in
  device memory. Enable the MTP target-layer graph for eligible quantized
  KV on this direct path: write packed words and scales using device-side
  slot indices, and update slot indices and valid extent in place without
  changing captured buffer addresses. Keep the MTP LM-head graph opt-in
  until G5c. In G5c, benchmark it on and off with the quantized target graph
  enabled, and promote it only if matched runs show a consistent decode win
  with output parity and acceptable peak VRAM. This also closes the attention gap
  (FA2 prefill only versus paged decode kernels) and lands G3a's online-dequant
  attention.

*Acceptance:* G5a passes the recorded packed A/B acceptance (matching greedy
SHA, repeated replay, peak VRAM, decode tok/s on 2B and 27B); G5b ceilings
are VRAM-guarded with eager fallback; G5c matches the F32 reference bit-exact
or with documented drift, validates on `sm_80` PTX, and reports a
long-context decode throughput and peak-VRAM A/B. Verify that neither
quantized direct path allocates a separate FP16 KV staging buffer. On real
CUDA hardware, verify repeated quantized MTP target-graph replay with
changing positions, accepted/rejected prefixes, and wrap/extent boundaries;
compare against the non-graphed direct path and retain guarded fallback.

### Deferred work and constraints

- **Tensor-parallel multi-GPU and ROCm** (D2): not scheduled. The validation
  host is a single RTX 5060 Ti; neither can be validated there and TP has a
  large blast radius. Revisit as separate work with suitable hardware and
  explicit scheduling approval.
- New general-purpose dependencies without approval (AGENTS.md).
- Requantizing EXL3 weights: prohibited without approval.
- **Tracked for a future plan (deferred 2026-12-11):** video input for
  Qwen3.5-VL (upstream's `qwen3_vl.py` video path; still-image support
  stays) and the Qwen3.5 MoE variants (`Qwen3_5MoeModel`,
  `Qwen3_5VLMoeModel`, `Qwen3_5MoeMTPModel`). Each item still needs
  its own parity fixtures before scheduling.

---

## Completed work

### Priority 1 — Batched / continuous inference across requests (COMPLETE; CUDA acceptance validated 2026-12-11)

**Implemented (2026-12-04):** [cross-request decode batching](docs/decode-batching.md)
is the server default with at least two instances on supported backends.
`--independent-concurrency` restores independent forwarding without reducing
instance count. One layer-major forward shares the projections of ready
decode tokens; GQA and Gated DeltaNet
operate on each lane's own ragged state. Native CPU F32 and supported eager
device projections can batch, with single-token fallbacks. Prefill, sampling,
streaming, deadlines and lease lifetime remain request-local. Cross-request
prefill and slot eviction between tokens are not part of this scheduler.

**Parity:** synthetic tests cover unequal positions, swapped lane order, and
solo continuation on native CPU and Candle CPU (including packed weights).
`multiple_instances_serve_concurrent_requests` still passes. The serial
CUDA parity test for both dense and packed weights passed on the RTX 5060 Ti;
the matched real-checkpoint CUDA comparison below closes device acceptance.

**Independent overlap (2026-11-30/12-01):** `threadpool::run()` no longer needs
`RUN_LOCK`; each call tracks completion independently, including panicking
jobs. Before batching, independent requests on one RTX 5060 Ti were GPU-bound
(64-token greedy, two instances): sequential → concurrent took 5.3 → 5.4 s
on `qwen3.8_2` (8 bpw), and 4.8 → 4.5 s on `qwen3.5_2_4bpw` (4 bpw).
Output hashes matched; individual decode speeds nearly halved. This validates
independent overlap, not shared projections.

**CPU A/B (2026-12-04):** i7-6700K, four worker threads, Qwen3.5-0.8B
EXL3 4 bpw (same checkpoint as the CPU prefill benchmark below), CPU F32
weights, context 4096, two instances. Two greedy chat requests (26 and 16
prompt tokens, 16 generated each, seed 42, logprobs on). One timed pair per
mode after warmup; wall time includes prefill. Generated token IDs, rendered
output and finish reasons matched for each request in all modes.

| Compute | Sequential pair | Independent concurrent | Batched concurrent | Two-row steps | Batched / independent throughput |
|---|---:|---:|---:|---:|---:|
| `auto` (scalar GEMV, BLAS GEMM) | 14.30 s | 12.30 s | 15.29 s | 14 | 0.80× |
| `scalar` | 21.29 s | 19.09 s | 20.23 s | 15 | 0.94× |

**CUDA acceptance (2026-12-11):** Windows RTX 5060 Ti (16,311 MiB, driver
621.14), i5-12600, Rust 1.100.0 native release build, v0.15.1 sources
(`9504e43`), `gpu-cuda` without HF features. The serial `cuda_` suite passed
**25 tests / 5 ignored**, including `cuda_ragged_decode_batch_matches_eager`
for dense and packed weights (unequal positions, reordered lanes and solo
continuation).

The [two-request A/B](docs/testing.md#two-request-decode-ab) ran three fresh
processes per checkpoint/weight mode, ten worker threads, context 4096, two
instances, graph replay explicitly off, and all other policies at their
defaults.
Each process warmed both instances, then measured sequential, independent
concurrent and batched concurrent pairs in that fixed order. Requests used
26 and 16 prompt tokens, greedy sampling, seed 42, logprobs on, and a
64-token per-request cap. The 4-bpw checkpoint generated 77 tokens per pair;
the 8-bpw checkpoint generated 106. Pair wall times include prefill but
exclude loading and warmup. Table entries are three-run medians; the final
column divides the median independent time by the median batched time:

| Checkpoint / GPU weights | Sequential pair | Independent concurrent | Batched concurrent | Batched pair tok/s | Two-row steps per run | Median independent ÷ batched |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3.5_2_4bpw` / packed | 2.20 s | 2.17 s | 1.21 s | 63.40 | 35 | 1.79× |
| `qwen3.8_2` (8 bpw) / packed | 3.32 s | 3.27 s | 1.89 s | 56.07 | 40–41 | 1.73× |
| `qwen3.5_2_4bpw` / folded FP16 | 1.60 s | 1.52 s | 1.49 s | 51.60 | 35 | 1.02× |
| `qwen3.8_2` (8 bpw) / folded FP16 | 2.13 s | 2.04 s | 1.97 s | 53.91 | 41 | 1.04× |

Generated token IDs, visible text, reasoning text, completion counts and
finish reasons matched each process's sequential reference in **all 12 runs**.
Every batched run formed actual two-row steps. Packed batched wall-time ranges
were 1.16–1.26 s (4 bpw) and 1.87–1.92 s (8 bpw), versus independent
2.15–2.17 s and 3.21–3.29 s. Folded-FP16 gains are small; fixed arm order
and three repeats do not establish a general throughput gain or a confidence
interval. These measurements exercise the current explicit-stream policy,
not the older independent-overlap implementation, and do not claim
bit-identical logits or parity across weight modes. No VRAM peak benchmark
was taken. Raw per-run logs are `priority1-*.log` under
`C:\Users\fakez\exllama-ab\src-tree` on the GPU host; the first 4-bpw
packed run is `priority1-4bpw-packed-1.log`.

*Acceptance:* Met. CPU parity, real-device dense/packed CUDA parity, matched
CUDA timings and actual grouped execution are recorded. The CPU timing is
still not evidence of a speedup. Cross-request prefill and slot eviction
remain separate future work.

#### Packed MTP verification — completed for v0.13.0

The [27B projection benchmark](#packed-mtp-verification-and-target-graphs-v0130)
points to upstream's regular short-row GEMM shapes first. On the RTX 5060 Ti,
our fixed 32-row tile took 71.06 ms across the weighted four-row projection
set, versus 40.09 ms for upstream's best sampled regular GEMM shapes with
INT8 off. Forcing upstream's dedicated small-row GEMV where eligible improved
its heuristic by another 4.3%. These are projection timings, not end-to-end
speedups or proof that tile shape accounts for the entire cross-runtime gap.

1. Reuse upstream CUDA kernels and compatible-shape rules for packed
   **verification only**. Benchmark the 16-row GEMM tiles against our fixed
   32-row tile through the same Candle adapter, at one to four target rows
   and on the actual 27B projection shapes. Keep packed prompt prefill and
   eager decode unchanged as controls. Follow the [contributor guide](AGENTS.md):
   prefer Candle equivalents for PyTorch tensor ops and require neither
   Python nor PyTorch to build or run the server.
2. Before promoting a new dispatch path, run matched end-to-end CUDA A/Bs on
   high- and low-acceptance prompts, with `--draft-tokens 3`. Report prefill,
   decode, acceptance, and sampled VRAM separately; confirm the memory guard
   still falls back before target state is modified. Keep the forced-prefix
   rollback tests passing and trace the first eager-vs-batched difference on
   `The dust` layer by layer. Record numerical differences rather than
   claiming bit-identical output from matching a few greedy completions.
3. Adopt additional upstream dispatch logic incrementally where it improves
   measured behavior or removes Rust-only maintenance. Treat small-row GEMV,
   autotuning, workspace reuse, and graph support as separate changes so
   regressions can be attributed. Packed verification and target graphs are
   now default-on for eligible explicit CUDA `--mtp` runs, with the memory
   guard and adaptive cooldown enabled. Eager verification remains available
   via `EXLLAMA_MTP_PACKED_VERIFY=0`; broader architecture expansion is not
   authorized by this policy change.

**Stage 1–2 results:** Upstream 16-row shapes are now available through Candle
for verification only. Shape 4 was the initial default within the packed opt-in;
shape 5 remains the prefill tile, the compatibility fallback, and an A/B override.
On the same Candle path, 401 packed 27B projections took 68.73 ms with shape 5
vs. 42.77 ms with shape 4 at four rows; shapes 1/2/3 took 83.06/53.51/43.32 ms.

Three-run 27B CUDA A/B (scratch admission bypass only, 256 tokens, three
proposals): counting **26.92 → 32.85 tok/s**, story **17.42 → 18.01 tok/s**.
Within each prompt, both tiles matched hashes and acceptance; prefill stayed
1.79/2.21 s. Minimum sampled free VRAM was 360 MiB counting and 328 MiB story
with shape 4 (366 MiB with shape 5). On guarded 0.8B, counting was 88.56 →
91.24 tok/s and story 87.15 → 87.93 tok/s with matching hashes. The ordinary
27B server still deferred before batching under WDDM. Real 27B rollback
passed at all four accepted-prefix lengths with shape 4.

The forced `The dust` trace found differences at layer 0's QKV projection
before any rejection, even with identical F32 normalized inputs. With FP16
eager activations, shape 4 preserved the observed tie where shape 5 shifted
it; with F32 eager activations, shape 4 flipped the observed near-tie. Neither
path guarantees eager output identity. v0.13.0 makes guarded packed
verification default for eligible CUDA `--mtp` runs; the measurement and
policy boundaries are recorded below.

QTIP dispatch and verification CUDA graphs are tracked separately below.

**Workspace reuse probe:** Mirrored upstream's reusable CUDA scratch for
only the verification GEMM's rotated (Hadamard) input, capped at 256 KiB
per device. All 20 serial CUDA tests passed with the probe on. On the
packed 0.8B checkpoint, weighted four-row shape-4 time was 4.709 ms without
reuse vs. 4.724 ms with reuse: no measured win. This was one matched pair,
not a throughput confidence interval. A clean 27B retry used off/on/on/off order, with 16,039 MiB free before
all four runs. Across 401 projections, shape-4 means (off → on) were
42.675 → 42.942 ms at one row, 42.780 → 42.953 ms at two, 42.896 →
43.018 ms at three, and 44.152 → 43.181 ms at four. The four-row off
runs spanned 42.910–45.393 ms; the apparent gain is smaller than the
baseline spread and not consistent across row counts. Retained the bounded
workspace for upstream alignment, not as a throughput optimization. It is
allocated lazily for packed verification only; larger requests keep transient
scratch and outputs remain request-owned. Profile the larger verification
buffers before extending reuse.

**Verification autotuning:** `EXLLAMA_MTP_PACKED_TILE=auto` now times
compatible regular GEMM shapes at a fixed cooperative grid policy and caches
the winner per device, row count, and projection layout. The 20 serial CUDA
tests and real 27B forced-prefix test passed with auto enabled. Auto is now
the default within the packed opt-in; `EXLLAMA_MTP_PACKED_TILE=4` disables
it.

**Guarded cold/warm A/B (0.8B, RTX 5060 Ti):** One fresh process per
prompt/tile, three subsequent requests, three proposals, 128-token cap.
Fixed 4 → auto cold decode was 0.96 → 0.98 s (counting) and 1.64 → 1.68 s
(story); cold prefill was 2.17 → 2.19 s and 2.28 → 2.24 s. Warm median
decode was 92.11 → 89.90 tok/s and 86.25 → 84.05 tok/s respectively.
Warm prefill medians were 0.32 → 0.34 s and 0.42 → 0.46 s. Hashes and
acceptance matched (52/56 counting, 4/14 story). Minimum sampled free
VRAM was 14,826 → 14,792 MiB and 14,858 → 14,856 MiB respectively.
This sample shows no speedup on 0.8B; it does not isolate tuning overhead
from run-to-run variance. An admitted 27B cold/warm comparison still needs
a host with sufficient process VRAM budget.

**QTIP GEMV probe:** Added `EXLLAMA_MTP_PACKED_TILE=gemv` for eligible
half-integer Mul1 layouts. In the 401-linear 27B projection comparison,
fixed shape 4 → GEMV (with shape-4 fallback) took 42.762 → 42.143 ms,
42.778 → 42.240 ms, 42.884 → 42.264 ms, and 42.952 → 42.464 ms for 1–4
rows. PTX assembled for sm_80, 20 serial CUDA tests passed, and real 27B
forced-prefix state matched at every acceptance length. This ~1% projection
gain does not establish an end-to-end benefit; leave it out of automatic
dispatch until measured. Prompt prefill and eager decode are unchanged.

The guarded 0.8B end-to-end A/B validated **fallback only**: its 151 measured
target projections use integer 4/6 bpw, so none can launch the half-integer
probe. Hashes and acceptance matched, and sampled minimum free VRAM was
identical within each prompt (14,826 MiB counting, 14,858 MiB story). Decode
variation in that comparison is not evidence for GEMV. To measure it with
the guard active, use a small half-integer Mul1 checkpoint or a host that
admits the existing 27B checkpoint.

The local `qwen3.5_9B_3.5bpw` checkpoint also cannot provide that A/B:
it declares an MTP layer but has neither MTP tensors nor a sidecar, and all
201 measured projections use MCG (`cb=1`) at integer bitrates. Four-row
projection times were 15.146 ms with shape 4 and 15.183 ms with `gemv`
(which fell back to the same GEMM). Shape 3 took 14.913 ms. The local
`qwen3.5_9B_4.0bpw` likewise has no MTP tensors or sidecar; its 201 measured
projections are all integer MCG (4/6 bpw). Four-row shape 4 and `gemv`
fallback took 14.670 and 14.669 ms respectively.

`qwen3.5_9B_mtp` has an embedded MTP head. Using a staged copy with the
sibling 9B tokenizer, WDDM admitted guarded verification (about 9.1 GiB
available versus 324–325 MiB required). All 201 target projections were
integer Mul1 (3/4/5/6 bpw), so `gemv` still used GEMM fallback: four-row
projection time was 14.543 vs. 14.589 ms. Both modes matched hashes and
acceptance over four 256-token requests per prompt (191/193 counting,
42/81 story).

**Integer Mul1 extension:** Added upstream's 2–4 bpw QTIP variants to
`gemv` mode, making 199 of the 201 target projections eligible on the 9B MTP
checkpoint. Weighted four-row projection time fell from 14.527 to
13.175 ms (9.3%). With normal WDDM admission, warm median decode was 61.37 →
62.52 tok/s for counting and 46.39 → 46.12 tok/s for story (fixed shape 4 →
GEMV). Hashes and acceptance again matched. Warm median prefill was
0.59 → 0.59 s and 0.73 → 0.74 s, and sampled minimum free VRAM was
9,930 → 9,928 MiB and 9,994 → 9,960 MiB, respectively. All 20 serial CUDA
tests passed. Keep GEMV experimental: one prompt improved slightly and the
other did not.

**CUDA QTIP dispatch implemented:** `auto` now applies the upstream
heuristic and cached occupancy selection with the full FP32-output QTIP
codebook/rate matrix for 1–4 verification rows. `gemm-auto` skips QTIP and
keeps GEMM tuning. On guarded 9B MTP (gemm-auto → auto), warm median decode
was 62.36 → 62.79 tok/s counting and 45.89 → 45.33 tok/s story; warm prefill
medians were unchanged (0.59 s and 0.73 s). Cold decode was 4.35 → 5.04 s
and 5.94 → 6.03 s (one cold run each); sampled minimum free VRAM was
9,992 → 9,960 MiB and 9,992 → 9,992 MiB. Hashes and acceptance matched at
191/193 and 42/81; no general speedup established. CUDA serial tests passed
with shuffle and shared-memory extraction, and the 9B forced-prefix test
matched exact state at all four acceptance lengths. INT8 and ROCm dispatch
remain out of scope for this CUDA QTIP stage.

**Four-row shape and forced-QTIP follow-up:** two real-27B, hot-weight,
fixed-input process runs compared auto, fixed shape 4 and forced QTIP with
same Rust output lifetimes. Forced QTIP event-span medians were 121–123 vs
133–134 µs auto for layer-20 gate/up and 57–59 vs 80–81 µs for layer-0
QKV; the layer-10 down projection was 134 vs 132–133 µs. FP32 output max
error against auto was at most 0.000654. Dispatch logging ran on every call,
so host submission/printing, allocator, and cache effects can contaminate
these spans; they are not kernel-only timings. A separate guarded serving A/B
(two fresh processes per leg, three 128-token prompts, CPU embeddings) measured
21.40 tok/s auto vs 21.18 forced QTIP, sampled GPU peaks 13197–13229 vs
13229 MiB, and one of six ID sequences differed (token 122). Acceptance
counts matched. Per-kernel serving dispatch was not traced; the direct-shape
result does not translate to a demonstrated serving win. Keep current auto
policy. Artifacts `mtp-verification-shapes` and `mtp-qtip-forced-ab`; analyzer
`tests/qwen35_mtp_verify_shape_summary.py`. No serving defaults changed.

**Verification CUDA graphs, first slice:** `EXLLAMA_MTP_VERIFY_GRAPH=1`
captures the stateless four-row tail (final RMSNorm, FP16 cast, packed LM
head) after warming dispatch. One graph is retained per runner, with stable
input and scratch addresses and copied-out results. Admission adds 16 MiB
before target writes. Other widths and incompatible heads run ungraphed;
a tail error only falls back to the ordinary tail, never reruns target
layers. The guarded 9B A/B used `auto` in both legs: warm median decode was
64.42 → 61.95 tok/s counting and 46.10 → 45.64 tok/s story; warm prefill was
0.60 → 0.60 s and 0.73 → 0.73 s. Cold decode was 4.40 → 4.34 s and
5.90 → 5.93 s. Sampled minimum free VRAM was 9,992 → 9,960 MiB and
9,960 → 9,960 MiB. Hashes and acceptance matched. Synthetic replay matched
fresh inputs exactly without overwriting earlier logits; real 9B rollback
matched at all four prefix lengths. Keep this slice opt-in; it demonstrated
correctness, not a throughput benefit.

**Target-layer graph preparation:** `EXLLAMA_MTP_VERIFY_INDEXED=1` gives
four-row targets device KV destinations, a shared device causal mask, and
DeltaNet ring gather/scatter indices. Attention runs at a 32-position
bucket (capped by context); the VRAM guard charges that extent before target
writes. A CUDA graph test replayed these operations at different KV
positions and ring slots, and real 9B forced-prefix and rejected-suffix tests
passed with indexed addressing and the tail graph enabled. In a separate
guarded 9B A/B with the tail graph off, warm median decode was 62.87 →
62.14 tok/s counting and 45.49 → 45.80 tok/s story; warm prefill was
0.60 → 0.59 s and 0.73 → 0.73 s. Hashes and acceptance matched, and all
four legs had 9,992 MiB minimum sampled free VRAM. A preliminary build
using Candle `repeat` to materialize wide index matrices was much slower;
broadcast plus one contiguous copy removed that regression. Keep the
indexed path opt-in while the full target is not captured.

**Target-layer CUDA graph implemented:** `EXLLAMA_MTP_VERIFY_TARGET_GRAPH=1`
records the embedding and all target layers for four rows in one fixed
attention extent (`min(context, 256)`, at most 32 layers and hidden size
5,120). The first eligible block warms dispatch; the second captures and
immediately launches. Patch tokens, positions, indices and recurrent inputs
before replay. Copy the final hidden and recurrent outputs out, and retain
compact checkpoints until the pending block is consumed or rolled back.
LM-head scoring, admission, sampling and commit stay outside this graph.
Reset/restore invalidates it and binds the owning CUDA context before
teardown, including on a different HTTP worker thread. Narrower blocks or
positions past the extent use ordinary verification. `reference` runs the
same extent and dispatch without capturing.

Guarded 9B A/B (`reference` → graph, 256 generated tokens, one cold and
three subsequent requests): warm median decode **73.12 → 97.75 tok/s** for
counting and **46.72 → 47.16 tok/s** for story. Cold decode was
3.87 → 2.98 s and 5.88 → 5.73 s; warm prefill was unchanged at 0.59 s and
0.73 s. Sampled minimum free VRAM was 9,960 → 9,792 MiB counting and
9,992 → 9,792 MiB story. Output hashes and acceptance matched (191/193
and 42/81). CUDA replay tests matched the uncaptured fixed-shape path
exactly at changed positions and token rows for 0–3 accepted drafts on
synthetic and real 9B inputs. The first server trial exposed a cross-thread
teardown error; after binding the context, all repeated requests passed.
Default-on policy follows below. Larger buckets and other GPUs need separate
validation before extending it. Eager decode and prompt prefill are unchanged.

**v0.13.0 graph VRAM calibration (9B, Windows RTX 5060 Ti):** CUDA high-water
counters with two counting and two story requests per mode reported 96 MiB
of graph memory reserved/used at peak, up to 50.1 MiB of new live default-pool
memory through first launch, and 2.1 MiB at steady replay with no allocator
reservation growth. The first cold capture reduced WDDM headroom by 104 MiB;
whole-run board sampling saw 168–232 MiB less free across these runs.
`EXLLAMA_MTP_GRAPH_MEMORY_PROFILE=1` enables the synchronized diagnostics.
For the measured device and 9B-class shape envelope, admission now charges
256 MiB plus two recurrent-state copies for capture, or 64 MiB plus one copy
for an already-resident graph. The 9B totals dropped from 1,448 MiB to
**680 MiB for capture / 440 MiB for replay**. Other configurations retain
the original 1 GiB plus two copies. If only the graph fails admission, the
post-draft recheck can still select ordinary packed verification without
mutating target state first. Guarded follow-up requests matched hashes and
acceptance; fallback under an artificially low budget is covered by the
gate unit tests, not by the ample-headroom hardware runs.

**Default-readiness A/B (Windows RTX 5060 Ti):** Ran greedy counting and
story with `--mtp --draft-tokens 3 --instances 1`, context 512, and the
standard guard. One fresh request, then three repeats per 0.8B/9B mode.
Warm decode medians (tok/s); the adaptive policy applies to packed modes:

| Checkpoint / prompt | Eager MTP | Packed MTP | Packed MTP + target graph |
|---|---:|---:|---:|
| 9B counting, 256 tokens | 46.37 | 63.12 | 97.47 |
| 9B story, 256 tokens | 43.34 | 46.09 | 47.16 |
| 0.8B counting, stopped at 71 tokens | 88.34 | 94.85 | — |
| 0.8B story, 128 tokens | 79.30 | 85.93 | — |

Hashes matched across every mode for each prompt. On 9B, warm prefill was
0.59 s counting / 0.73 s story in all modes; sampled minimum free VRAM
(eager / packed / graph) was 10,030 / 9,992 / 9,792 MiB for each prompt.
On 0.8B, warm prefill (eager → packed) was 0.35 → 0.35 s counting and
0.41 → 0.48 s story; minimum free VRAM was 14,896 → 14,824 MiB and
14,896 → 14,856 MiB respectively. On the 9B story, packed adaptive reduced
acceptance counts from 142/340 to 42/81 because it proposed less often; on
0.8B story it went from 63/194 to 4/14. With fixed drafting, packed story
matched eager's acceptance and hashes but slowed to 35.87 tok/s on 9B and
46.60 tok/s on 0.8B: keep adaptive cooldown in any default policy.

27B tested natural WDDM pressure: 0 MiB of process headroom vs 425 MiB
required with 430 MiB minimum sampled board free. Both counting and story
requests used the pre-draft eager fallback, ran no target batches, and
matched explicit eager-MTP hashes (two 128-token runs per mode/prompt). This
is not an admitted 27B parity test. Linux physical CUDA admission remains
untested, and prior cross-kernel near-tie divergence still applies. These
results support considering a scoped Windows default, not general eager
output identity. Defaults were not changed during the test.

**v0.13.0 default policy:** explicit CUDA `--mtp` with supported
packed weights uses batched verification and target graphs by default,
across Windows and Linux and for all eligible model sizes. The same shape,
standard-kernel, single-instance and adaptive-policy checks apply. Packed
admission uses `EXLLAMA_MTP_PACKED_VERIFY=0` for eager fallback; a graph-only
shortfall uses ordinary packed verification. Dense-F16 batching remains a
separate opt-in. `EXLLAMA_MTP_VERIFY_TARGET_GRAPH=0` selects ungraphed
packed verification, and `reference` retains the comparison path.
The CUDA follow-up passed 24 serial tests and real 9B forced-prefix rollback
with the new defaults. A no-env-var 9B server captured its target graph and
matched the earlier greedy hash; `EXLLAMA_MTP_PACKED_VERIFY=0` produced
matching eager-MTP results on both 27B prompts. This is a default-policy
change, not additional cross-platform hardware validation or proof of
eager output identity.

### Priority 2 — GPU coverage in CI (RESOLVED 2026-12-12: manual protocol adequate)

Owner decision 2026-12-12: the documented manual GPU-host protocol is
adequate GPU coverage; no CI GPU regression gate is added (GitHub-hosted
runners have no NVIDIA GPU, and a self-hosted runner on the 5060 Ti host was
declined). The verification the task carried is satisfied by:

- the serial `cuda_*` suite, ragged-decode-batch parity for dense and packed
  weights, and the two-request A/B (CUDA acceptance, 2026-12-11; recorded
  under Priority 1);
- the [packed-mode benchmark](docs/testing.md#real-model-benchmarks)
  repeatability protocol, run manually on the GPU host;
- FA2 on `sm_120`: all bundles assemble for `sm_80`/`sm_120` via generic
  PTX, and the v0.15.1 Windows CUDA release archive logged both FLA and FA2
  activation on packed 9B/27B (spot check).

Future GPU validation follows the manual protocol in
[docs/testing.md](docs/testing.md).

### Priority 4 — Upstream gap closure (ADOPTED 2026-12-11; D1–D4 resolved)

G1–G4 and G6 records below preserve their implementation scope and benchmark
evidence. G5 remains in Open priorities. The council roadmap supersedes the
original sequencing; it does not change the recorded adoption decisions.

#### G1 — Determinism and sampling hygiene (S)

1. Root-cause the FP32-activation baseline SHA variability recorded in
   [packed FP16 activations](#packed-fp16-activations) (the baseline
   reproduced one SHA in 3–4 of 6 runs on both 2B checkpoints while FP16
   reproduced 6/6). Suspects: nondeterministic reduction order in the fused
   pointwise/softmax ops, atomic accumulation, or uninitialized reads. Fix or
document the source; determinism is a serving property.

   **Probe result (2026-12-12, `g1_determinism.ps1`, v0.15.2 host build):**
   not reproduced. Eight timed 64-token greedy runs per arm on both 2B
   checkpoints (eager packed path, context 1024, basalt stopped) produced one
   SHA per arm, and the baseline and FP16 arms matched each other's greedy
   output. All nine responses per arm are bit-identical in token IDs,
   selected logprobs and top-3 entries, so no residual within-arm drift below
   the argmax-flip threshold was observed. Cross-arm logprobs differ at 62 of
   64 positions (max |delta| 0.023 nats on `qwen3.8_2`, 0.012 on
   `qwen3.5_2_4bpw`) with zero token mismatches: FP16-activation noise stays
   below tie margins on this prompt. The acceptance criterion (six
   consecutive greedy runs, one SHA, both checkpoints) is met with margin;
   the historical variability predates this build and is not bisected. Side
   finding: `EXLLAMA_DISABLE_FUSED=1` on packed CUDA served health but
   completed no request within 180 s (zero `[prompt]` log lines); the
   fused-disabled A/B path needs its own investigation before it can serve
   as a hypothesis probe.
2. Raise `MAX_TOP_K` (1024, `src/params.rs`) by replacing the repeated-argmax
   fallback with a real top-k (device-side partial selection or a host heap
   over filtered logits).

   **Implemented 2026-12-12 (local checks green; host validation pending):**
   the device sampler no longer selects candidates on device. Stochastic
   sampling copies the penalty-adjusted logits to the host once per token —
   the same vocab-sized D2H the old inverse-CDF walk already needed — and
   both samplers route through one shared core (`engine::sample_adjusted`:
   O(n) partition + O(k log k) sort of the retained candidates), so
   selection, tie order and nucleus semantics are identical by construction.
   The repeated-argmax loop, the device nucleus threshold search and
   `inverse_cdf` are removed; `MAX_TOP_K` is now 8192, bounding host work
   per token instead of device memory. Local acceptance: top-k 4096 matches
   an independent sorted reference on synthetic vocabs (8,192 and the full
   248,320, bounded footprint), boundary ties are deterministic, and the
   device plumbing matches the core at top-k 4096 on the CPU device;
   fmt/clippy/tests pass (157 default / 207 `gpu`). Intentional divergence:
   for top_k>0 or top_p<1 the device CDF walk changes from token-id order
   to sorted order, so the same seed may select a different token than
   v0.15.2 (distribution parity; per-build determinism kept; the default
   top_k=0/top_p=1 path keeps token-id order).

   **Host validation 2026-12-12 (RTX 5060 Ti; pre-G1.2 exe preserved as
   `exllama-server-v0.15.2-pre-g12.exe`):** `gpu-cuda` release build clean;
   serial `cuda_` suite **25 passed / 0 failed / 5 ignored**. The
   `g12_topk_ab.ps1` A/B (5 timed runs per profile, eager solo decode,
   temperature 0.8, seed 42) ran twice: **top_k=1024 improved 4.5–5.2×**
   (old device repeated-argmax medians 7.0–7.2 tok/s vs new 31.1–37.9);
   **top_k=4096 works** on the new build (31.3–38.3 tok/s, 5/5 identical
   outputs); every build×profile was deterministic (shas 5/5). The k0
   profile's outputs stayed byte-identical across builds; k1024 outputs
   differed only from first_diff_idx=4 (the documented CDF-order change).
   The default no-filter profile (top_k=0) measured ~2% below the old build
   (pooled medians 0.982 / 0.976 across the two checkpoints; per-run ratios
   0.96–1.01 straddle the 0.98 band): the vocabulary-sized exp work moved
   from the GPU to the host critical path (~0.7 ms/token), partly offset by
   removing four device kernels.

   **Decision (2026-12-12): the no-filter fast path was restored.** The
   default profile (top_k off, top_p >= 1) softmaxes on device and walks
   the copied weights on the host again (v0.15.2 code verbatim), keeping
   k0 byte-identical to v0.15.2 in behavior and performance; the shared
   host core still owns all candidate selection (top_k > 0 / top_p < 1),
   where the 4.5–5.2× win and the raised cap live. `inverse_cdf` and its
   full-vocab test returned.

   **Final A/B (2026-12-12, fast-path build):** serial `cuda_` suite
   **25/0/5** on the final binary. k0 outputs are byte-identical to the
   old build on both checkpoints (the restored path provably runs v0.15.2);
   k0 timing ratios on that identical code ranged 0.96–1.01 across the
   three A/B runs — the flagged 0.967 on `qwen3.5_2_4bpw` is a false
   positive, as the 0.98 band is tighter than this host's ~±3% noise floor
   on the ~26 ms-per-token k0 path. k1024 kept **4.6–5.1×** (old 7.0–7.2 vs
   new 31–38 tok/s, stable across runs); k4096 ran 33–36 tok/s with 5/5
   identical outputs; every build×profile deterministic (shas 5/5).
   **G1.2 complete.**
3. Shrink stochastic-sampling host copies: filter and rank on device with
   custom ops, copy only the candidate set. Never use candle 0.11
   `Tensor::cumsum` on a vocabulary vector (it materializes an n×n triangular
   matrix); use a chunked or fused custom kernel instead.

   **Baseline measured 2026-12-12 (sandbox CPU, release, vocab 248,320; the
   sandbox is noisy — unchanged code paths moved ±20–40% between process
   runs, so in-process alternating A/Bs are the reference):** host
   `sample_adjusted` per call ≈ 1.3–2.3 ms for k=1024…8192 (the k-sort
   dominates). The k=0 fast path originally recomputed the vocab-sized f32
   exp twice per token; the single-exp-pass scratch restructure
   (thread-local; measured **0.75–0.88×** of the two-pass structure —
   two-pass ~2.7–2.8 ms, scratch ~2.1–2.3 ms — with bit-identical draws
   asserted in the A/B) is in. Device per-token overhead: filtered path ≈
   copy (~0.2–0.3 ms for 1 MB) + host core (1.3–1.4 ms) ≈ **1.6–1.7 ms**;
   k0 path ≈ device softmax + copy + weight walk ≈ 0.6–0.8 ms. CPU
   per-lane sampling remains large relative to CPU decode speed — feeds the
   G1.4 CPU-batching question.

   **G1.3a (filtered CUDA path — top_k active):** exact MSD radix select
   uses 12/10/10-bit histogram and scan passes on one CUDA stream, with no
   intermediate host transfers. Compaction writes (index, score) pairs for
   all scores ≥ the k-th score into a `2k+64`-pair buffer. The host reads the
   counter and bounded buffer (about 16.5 KiB at k1024, 64.5 KiB at k4096,
   versus 970 KiB for 248,320 logits), then sorts score-descending and
   index-ascending, truncates to k, and applies the same nucleus/CDF logic.
   If the op is unavailable or boundary ties overflow the buffer, use the
   full-copy host path. Exact boundary ties can change token identity
   compared with the host's unstable partition; the tied weights are equal.

   **RTX 5060 Ti validation (2026-12-12):** PTX assembled with
   `ptxas -arch=sm_80`. Compute Sanitizer caught an out-of-bounds histogram
   atomic: the allocation used the pass shift (20) instead of the bin count
   (4096). Allocation and launch now use the same pass geometry. Memcheck
   reported zero errors on the 248,320-logit radix parity test; the serial
   CUDA suite passed **26 / 0 / 5** (passed / failed / ignored).
   The verified radix run `g12-topk-20261212-192724` matched the G1.2
   host-core run `g12-topk-20261212-185148` on all 64 token IDs and text SHAs
   for five runs per profile on both 2B checkpoints at k0/k1024/k4096 (the
   18:51 run used the pre-radix binary). Median radix throughput in
   checkpoint order (`qwen3.8_2`, `qwen3.5_2_4bpw`) was **34.73 / 38.99**
   tok/s at k1024 (G1.2 earlier run: 33.68 / 37.49) and **34.16 / 38.20**
   at k4096 (33.29 / 36.30). Against the same-run pre-G1.2 baseline, k1024
   was 4.93× / 5.46×. The harness flagged the second checkpoint's k0 timing
   (37.78 vs 39.54 tok/s, 0.955×); k0 bypasses radix and outputs matched.
   The earlier G1.2 comparison is across runs, not a matched measurement of
   the incremental radix speedup.

   **G1.3b (unfiltered k0 path, validated):** keep the existing
   device f32 exp and replace the weight readback and host CDF with a
   block-level chunked f64 walk. On the idle RTX 5060 Ti, a standalone CUDA
   prototype on 248,320 precomputed weights took 176–180 µs median (kernel
   plus token readback), versus 304–308 µs for weight readback plus host CDF.
   The arms alternated order; each median used 1,000 timed draws after 100
   warmups, on uniform weights and two synthetic exponential profiles. No
   token mismatches in 3,300 draws, including zero and the largest f32 below
   one. The production kernel uses a rounding margin and falls back to
   the sequential host walk near CDF boundaries. PTX assembled at sm_80;
   the specific test passed memcheck with zero errors and the serial CUDA
   suite passed 27 / 0 / 5 (passed / failed / ignored). Same-binary CUDA
   on/off A/B (`g13b-cdf-20261212-220230`, 10 timed 64-token requests per
   arm/checkpoint) matched every token ID and output SHA. Median tok/s
   host → CUDA: `qwen3.8_2` 34.50 → 34.84 and `qwen3.5_2_4bpw`
   39.24 → 39.18. Neither crossed the 2% regression threshold; this
   does not establish an end-to-end speedup. CUDA normally reads back
   just 4 bytes instead of the vocabulary-sized weight vector;
   `EXLLAMA_CUDA_SAMPLE_CDF=0` restores the host path.
4. Remeasure CPU batched concurrency: the Priority 1 CPU A/B recorded 0.80×
   and 0.94× against independent concurrent pairs. Fix the scheduler overhead
   or gate batching to measured wins.

   **Complete 2026-12-12 — gated to measured wins (owner decision).**
   Remeasured on the reference i7-6700K (quiet box, three-run medians, same
   0.8B 4 bpw checkpoint, 4 threads, 16 tokens): batched decode ran **0.84×**
   (auto shape dispatch) and **0.94×** (scalar) of independent concurrency —
   the regression reproduced. A GPU-host control (i5-12600, 10 cores, scalar
   backend) ran **0.93×**, so the loss is robust across CPU hardware, not
   specific to the reference machine. The deficit is the two-row forward
   itself (the 10 ms rejoin window is ~5% of the gap), not scheduler stalls,
   so there is no cheap fix. Gating rule: native-CPU backends now default to
   independent concurrency and `--decode-batch-size >1` is an explicit opt-in
   (main.rs gate + `decode_batch_explicit` flag); GPU batching is unchanged
   (packed 1.79×/1.73×). The host `auto` selects the GPU backend, so the
   sandbox's AutoCpu shape-dispatch profile has no host equivalent; the
   scalar-vs-scalar comparison is the hardware control. README and
   docs/decode-batching.md updated.

*Acceptance:* six consecutive greedy runs produce one SHA on both 2B
checkpoints; top-k 4096 matches a reference top-k on synthetic and real
checkpoints with no 1024 regression; fixed-seed sampling keeps distribution
parity with fewer transferred bytes; the CPU A/B rerun reaches ≥1.0× or the
regression is documented with a gating rule.

#### G2 — Constrained decoding (L; D1 resolved: llguidance approved; COMPLETE 2026-12-13, released in v0.17.0)

Upstream enforces grammars with formatron/llguidance filters; ours is a
`json_object` prompt hint. Build a constrained sampler:

- G2a: a tokenizer-aware vocabulary-mask automaton over a JSON-schema subset
  (objects, arrays, strings, numbers, booleans, enums, required/properties/
  items, anyOf/oneOf where feasible), served through OpenAI-style
  `response_format: {"type": "json_schema", ...}` and tool-argument schemas.
  Integrate with the existing SSE tool-call holdback so partial JSON is not
  exposed mid-token.
- G2b: full context-free grammars through the approved `llguidance` crate
  (Lark-like syntax, as upstream's `LLGuidanceFilter` exposes), covering
  choice/regex constraints for enumerated outputs as special cases and
  using its trigger semantics for tool-call activation.

D1 is resolved (see adoption decisions): `llguidance` is approved, so the
crate route is primary and the in-house std-only engine is the fallback if
the feature-trim or vocab-integration spike fails.

**First increment (2026-12-12):** the `grammar` feature embeds llguidance
1.9.1 with `default-features = false, features = ["lark"]` (the feature-trim
spike passed: JSON-schema compilation uses the built-in resolver, local
`#/...` `$ref` only; no rayon/ahash/referencing). `response_format:
json_schema` compiles through `src/constrained.rs` behind the
`ConstrainedSampler` trait. Mask placement is settled and tested: after
penalties/logit bias, before temperature/top-k/top-p; logprobs use the
masked distribution (vLLM convention). MTP speculation is disabled while a
constraint is active; constrained requests require `n = 1`. Without the
feature, schema requests are 400 and all other paths are byte-identical
(default suite unchanged at 165 passed).

**Strict tools are constrained by a host-side state machine (2026-12-13).**
The first draft shipped a Qwen `<tool_call>` Lark grammar with a `%json`
argument embed, but it was verified to be a no-op: a grammar that must
also allow free-form reasoning around the call needs a permissive text
escape, and that escape keeps the token mask fully open (measured:
180/261 tokens allowed both before and after the `<function=` trigger).
A static CFG therefore cannot express "free text except inside a call".
The resolution moves the trigger out of the grammar and into host code:
`src/constrained.rs`'s `ToolCallSampler` implements `ConstrainedSampler`
and tracks the committed bytes in a sliding window. It walks the Qwen
wire format — free prose is unconstrained; `<function=<known name>>`
enters a call; a known `<parameter=<key>>` enters that property's value,
masked by an llguidance grammar compiled per property (the property's
schema wrapped as `WS* %json <schema> WS* "</parameter>"` so the closing
tag stays reachable); a closing parameter tag returns to the call and
`</function>` returns to free prose. The engine feeds each committed
token's decoded bytes to `commit` so the state machine can watch for the
markers. **Guarantee:** every `<parameter=key>` value for a known strict
tool and known key is a schema-valid JSON prefix at every token; the
parser normalizes a quoted JSON value to the same `Json` as raw text,
so the assembled arguments match the schema. **Not guaranteed**
(template/parser territory, by design): required-key completeness, an
unknown or `__labels__`-style key, and the structure between markers.
Non-strict tools keep the existing prompt-only behavior, and the
`strict: true` 400 gate is removed. `tool_call_sampler_constrains_parameter_values`
drives the full protocol byte-by-byte against the tiny fixture.

**Acceptance progress (2026-12-12):** the fixture corpus and Lark-CFG and
streaming-holdback checks are in. `fixture_corpus_produces_schema_valid_output`
walks a synthetic corpus (objects, nesting, arrays, boolean, null, bounded
integer, anyOf, local `$ref`) byte-by-byte through the real grammar, asserts
every byte is allowed and the grammar completes, and checks each instance
against a structural schema validator. `lark_grammar_fixture_validates_through_mask_path`
runs a non-JSON Lark CFG through the same tokenizer-trie/mask path via a
test-only raw-Lark entry point. Streaming holdback is covered by
`http_stream_json_schema_constraint` (SSE deltas accumulate to a
token-stream-valid sequence with a finish reason) and
`tool_call_streamer_holds_partial_json_argument_mid_token` (a split JSON
argument value never reaches the content stream before its block closes).
The tiny fixture model is untrained, so the HTTP tests assert grammar
validity of emitted tokens rather than completion. Strict tool-argument
constraints are now implemented via the host-side state machine (see
above): `tool_call_sampler_constrains_parameter_values` drives the full
protocol byte-by-byte, and
`http_chat_strict_tools_constraint_reaches_engine` confirms a `strict`
request is accepted at parse time.

**Packed-2B CUDA A/B (2026-12-13):** RTX 5060 Ti, driver 621.14, Windows,
release build with `gpu-cuda,grammar`, context 1024, 10 threads, graph replay
off, no MTP. The G2 GPU path needed a retained-logits readback and masking
of padded model vocabulary IDs before it could be measured. Each checkpoint
used one server and one warmup per arm, then six timed pairs with alternating
arm order. Same 40-token chat prompt, greedy, seed 42, logprobs on, cap 220.
The prompt requested the integer array 1–70; the active schema constrained
array length to 70 and items to integers. Timings are decode-loop medians;
they exclude grammar compilation and do not measure end-to-end overhead.

| Packed checkpoint | Plain tok/s | Schema tok/s | Throughput loss | Median prefill (both arms) |
|---|---:|---:|---:|---:|
| `qwen3.5_2_4bpw` | 37.72 | 36.50 | 3.2% | 0.10 s |
| `qwen3.8_2` (8 bpw) | 32.19 | 31.79 | 1.2% | 0.11 s |

Both meet the 10% target for this profile. All 24 timed responses parsed
as the exact requested array and finished with `stop`. IDs repeated within
each arm, but not across arms: plain produced 204 tokens including trailing
whitespace, schema produced 202. Text matched after trimming. An idle pilot
server was resident during part of the run and was stopped during the 8-bpw
series; system VRAM samples are not attributable to individual arms. No
per-arm VRAM result or general throughput bound is claimed. Raw logs and
harness: `C:\Users\fakez\exllama-ab\src-tree\g2py-*.jsonl`, adjacent `.stderr`
files, and `g2-ab.py` on the CUDA host.

*Acceptance:* all met — 100% schema-valid output on a fixture corpus
(synthetic, fresh-clone runnable) ✅; a fixture Lark CFG validates through
the same mask path ✅; decode overhead measured and bounded (target ≤10%
tok/s on packed 2B) ✅ (3.2% / 1.2%); zero output change when the feature
is unused ✅; streaming holdback verified for partial JSON ✅.

#### G3 — KV cache economics (L)

Upstream pairs paged KV with a quantized-cache attention path (`qc`) and
disk/CPU offload; we store FP16 KV in row-advancing slots.

- G3a (complete 2026-12-13): quantized KV behind `--kv-cache-quant
  fp16|K[:V]`, with FP16 remaining the default. K and V independently take 2–8 bits, mirroring
  upstream's `CacheLayer_quant` scheme: 32-value groups rotated by H32,
  absmax-scaled to [-1, 1] with FP16 group scales, with midpoint codes packed
  into uint32 words in descending power-of-two bit planes. Upstream's cubic
  companding (`compand_a`) stays at its default off; expose it only if
  measurements justify it. Start with dequantize-then-attend
  (upstream's `EXL3_QC_STAGING=2` equivalent); direct `qc` attention, with
  online dequantization in both decode and prefill and no separate staging
  buffer, lands with G5c's kernel port — dependency chain G3a storage → G3b paging →
  G5c kernels. VRAM, context extension on the fixed-budget probe grid,
  and greedy drift are recorded below for each symmetric bit width and the
  asymmetric `4:6` example on 9B/27B. Quantization can change output.
  The scalar reference and fixture cover every width. The CUDA
  row store uses packed words plus FP16 scales in a single allocation and
  decodes row spans into caller-owned scratch. Its PTX assembles for `sm_80`.
  The opt-in CUDA path is wired into prompt chunks and eager (including
  cross-request batched) decode, with one lazily grown staging pair per
  instance and packed prefix snapshots. MTP uses the same widths for
  target and draft layers and supports eager and contiguous batched
  verification; the packed verification guard charges staging growth.
  Quantized KV does not use indexed verification writes, decode graphs, or
  target-layer verification graphs. The stateless LM-head graph is opt-in
  through `EXLLAMA_MTP_VERIFY_GRAPH=1`. The native Windows RTX 5060 Ti serial `cuda_` suite passed
  **31 tests / 5 ignored**. Coverage includes the all-width codec fixture,
  folded-FP16/packed runner prefill and ragged decode, draft snapshot/restore,
  contiguous verification dispatch, and exact rollback at all four
  accepted-prefix lengths with rejected-suffix isolation.

**G3a real-checkpoint A/B (2026-12-13):** Windows RTX
5060 Ti (driver 621.14), native release `gpu-cuda`, packed weights, eager
CUDA decode, one instance, ten threads, context 4096. One fresh process per
mode in table order, one warmup and two timed requests using the same
1,074-token prompt, 64 generated tokens, greedy sampling, seed 42, and
logprobs. Throughput is the timed median; memory is board-wide usage
sampled every 50 ms across warmup and both timed requests, excluding
startup. `–` means no differing token ID in the 64-token completion. All
9B arms repeated their own token IDs on all three requests.

| `qwen3.5_9B_4.0bpw` KV | Idle / sampled peak (MiB) | Prefill tok/s | Decode tok/s | First greedy difference vs FP16 (1-based) |
|---|---:|---:|---:|---:|
| FP16 | 6,345 / 6,565 | 615.48 | 21.48 | – |
| 2 | 6,217 / 6,277 | 671.04 | 21.40 | 19 |
| 3 | 6,217 / 6,309 | 684.52 | 21.37 | 3 |
| 4 | 6,249 / 6,309 | 690.85 | 21.37 | – |
| 5 | 6,249 / 6,309 | 688.72 | 21.37 | 22 |
| 6 | 6,249 / 6,309 | 669.17 | 21.33 | – |
| 7 | 6,249 / 6,341 | 667.72 | 21.30 | – |
| 8 | 6,281 / 6,341 | 673.36 | 21.44 | – |
| 4:6 | 6,249 / 6,309 | 673.41 | 21.44 | 22 |

Observed 9B sampled peak declined by 224–288 MiB, with decode within 1% of
FP16 on this prompt. Board usage is not an allocator high-water mark or
isolated cache size. Fixed-order arms and one prompt do not establish a
prefill speedup or characterize quality.

27B results under the same protocol (all arms repeated internally; the
last two were run after a pause):

| `qwen3.8_27B_3bpw` KV | Idle / sampled peak (MiB) | Prefill tok/s | Decode tok/s | First greedy difference vs FP16 (1-based) |
|---|---:|---:|---:|---:|
| FP16 | 15,433 / 15,879 | 252.72 | 17.75 | – |
| 2 | 15,209 / 15,303 | 265.84 | 17.66 | 5 |
| 3 | 15,241 / 15,303 | 266.17 | 17.68 | 5 |
| 4 | 15,241 / 15,335 | 266.17 | 17.66 | 41 |
| 5 | 15,273 / 15,335 | 264.53 | 17.63 | 41 |
| 6 | 15,273 / 15,367 | 265.51 | 17.66 | 41 |
| 7 | 15,305 / 15,367 | 266.50 | 17.63 | 57 |
| 8 | 15,305 / 15,399 | 264.21 | 17.63 | – |
| 4:6 | 15,273 / 15,335 | 263.89 | 17.61 | 57 |

**Near-context probes (without MTP):** One short warmup and one timed
request per arm, 4,050 / 8,146 prompt tokens and eight generated tokens for
configured contexts 4096 / 8192. Sampled board budgets were 6,650 MiB on
9B and 15,950 MiB on 27B. The FP16 4096 probes fit at 6,565 and 15,879 MiB,
respectively. At 8192, every quantized arm fit both budgets:

| KV mode | 9B sampled peak (MiB) | 27B sampled peak (MiB) |
|---|---:|---:|
| FP16 (over budget) | 6,821 | 16,009 |
| 2 | 6,373 | 15,399 |
| 3 | 6,373 | 15,431 |
| 4 | 6,405 | 15,463 |
| 5 | 6,405 | 15,495 |
| 6 | 6,437 | 15,527 |
| 7 | 6,437 | 15,559 |
| 8 | 6,469 | 15,591 |
| 4:6 | 6,405 | 15,495 |

This doubles the largest **tested** context within budget on the 4096/8192
grid; it does not establish a hardware or allocator maximum. FP16
completed both 8192 probes but exceeded the sampled-usage budgets. The 27B
3/5/6/7-bit probes were resumed in a follow-up session with the same prompt,
settings and sampling. Raw logs are under
`C:\Users\fakez\exllama-ab\src-tree\g3a-4096` and `g3a-probe-*`. No MTP
performance inference follows from these non-MTP measurements.

**Quantized MTP smoke:** Native Windows RTX 5060 Ti, packed
`qwen3.5_9B_mtp_bench`, `--kv-cache-quant 4:6 --mtp --draft-tokens 3`,
context 512, one instance, four threads, adaptive cooldown and graphs off.
The 34-token greedy counting prompt generated 64 tokens twice per arm.
Eager and packed verification matched visible output hashes across all
four responses and accepted 47/49 draft tokens per response. Packed made
17 target batches per response (eager: zero). This is an HTTP dispatch and
output smoke test, not a throughput or broad parity benchmark. Logs:
`C:\Users\fakez\exllama-ab\src-tree\g3a-mtp-smoke`.

**Quantized MTP LM-head graph A/B:** Same host and 9B checkpoint, `4:6` KV,
context 512, one instance, four threads, fixed three-token drafts, packed
contiguous verification, and target-layer graphs off. With the optional
LM-head graph off → on, one fresh process per arm in that order, one
warmup and three measured 256-token counting requests per arm: median decode
**55.03 → 57.32 tok/s** (+4.2%), ranges 53.64–58.15 and 56.95–57.92 tok/s.
All responses matched visible output hashes, accepted 191/193 proposals,
and ran 65 target batches each. The tail captured without logged fallback;
the targeted CUDA test proved one replay and bit-exact hidden/logit and
continuation parity across a changed input and rejection. Guard estimate
324 → 340 MiB; minimum sampled board free VRAM (including startup)
9,864 → 9,832 MiB. The ranges overlap and this fixed-order, single-prompt
A/B does not establish a general speedup; keep the tail opt-in until its
G5c default-policy review. Logs:
`C:\Users\fakez\exllama-ab\src-tree\g3a-mtp-tail-ab`.

- G3b (complete within the single-resident replay scope): paged KV for slot reuse
  and between-token eviction, extending the
  "continuous slot eviction" Priority 1 excluded. Largest blast radius here:
  engine state, snapshot/restore, decode-batching lanes and MTP rollback all
  touch KV addressing. First slice (`src/kv_pages.rs`): model-free allocator
  and per-request block tables using upstream's 256-row pages. Reservations
  are atomic on exhaustion; rewinds return whole suffix pages while keeping
  the partial page. `--kv-cache-pages` opts into a fixed shared
  CUDA arena for FP16 or packed KV. Both use the same logical row spans,
  staged attention, and independent snapshots (packed snapshots copy the
  original words and scales). Unused pages return to the pool on reset or
  rollback; if all pages are owned, mandatory forwards fail before writing.
  Native RTX 5060 Ti serial `cuda_`: **33 passed / 5 ignored**. Synthetic
  FP16 and packed fixtures matched contiguous logits across interleaved
  page boundaries, ragged decode and snapshot restore. The MTP fixture
  verified a rejected suffix returns its page, an exhausted append leaves
  logits and position unchanged, and continuation matches after reuse.
  `--kv-evict-quantum` opts into FIFO, one-resident replay eviction
  with up to 32 admitted requests. On a contested token boundary, a request
  releases its model slot and KV pages; it re-creates KV and recurrent
  state before it resumes, without sampling or emitting the prefix again.
  This mode trades throughput for memory: target decode is singleton and
  MTP verification is eager so replay uses the same operation shapes.
  Requests using existing shared or image prefill snapshots restore those
  instead of re-running prompt preparation. Default scheduling is unchanged;
  paged requests return their arena rows when their lease ends.

**G3b replay acceptance:** Native Windows RTX 5060 Ti serial `cuda_` suite:
**34 passed / 5 ignored**. With an eight-page arena, the synthetic packed
`4:6` KV + eager MTP test ran 20 concurrent requests with 2,033-token prompts,
40 between-token evictions, and bit-exact token IDs and logprobs versus
uncontended execution. On the same device, the `qwen3.5_08` packed real
checkpoint HTTP smoke (no MTP, `4:6`, one 2,048-token arena, quantum 1) served
20 concurrent 1,842-token prompts and three generated tokens per request,
performed 40 evictions, and matched uncontended outputs and logprobs. Raw
logs: `C:\Users\fakez\exllama-ab\src-tree\g3b-replay-smoke`. This validates
concurrent serving and reclamation, not a throughput gain or a multi-resident
batch scheduler.

- G3c (complete 2026-12-15): RAM/SSD KV offload tiers, dependent on G3b's paging. The RAM
  implementation stores one lossless pinned image per parked request.
  It charges the shared cap before pinning and falls back to replay when
  the budget is exhausted. It copies raw FP16 or packed KV segments and
  the recurrent state, convolution cursors, logits and MTP hidden state
  directly, synchronizing once per push or restore. On the RTX 5060 Ti,
  native serial CUDA passed **35 tests / 5 ignored**: the synthetic eager
  MTP fixture preserved bit-exact selected and top logprobs over 40 pinned
  restores and again over 40 forced replay fallbacks. The SSD foundation
  (`src/kv_disk.rs`) uses versioned, checksummed whole-prefix records, exact
  fingerprint and token matching, atomic publication, an OS single-writer
  lock, and a byte-bounded FIFO index rebuilt on open. The server persists
  exact text prefill and spills parked inline text state when RAM cannot
  hold it. Fingerprints bind full model shard/config contents and runtime
  identity; raw CUDA KV, recurrent state, cursors and logits round-trip
  through pageable host buffers. Prefill keys are disjoint from parked
  decode keys; vision remains RAM/replay only. Reference: upstream's `CPUPageCache`/`DiskPageCache`:
  `--kv-offload-ram <MiB>` keeps evicted pages in pinned host memory with
  stream-ordered push/restore on the server's explicit stream, so a restore
  replaces re-prefill with H2D copies of the saved segments; `--kv-offload-disk
  <dir>:<budgetGiB>` adds a persistent tier with upstream's fingerprint
  discipline — model identity, cache layer, `--kv-cache-quant` level and a
  format version — so stale pages can never be restored after a
  requantization or a numerics change. Std-only: a simple file-based index
  instead of upstream's sqlite3, and no new crates without approval.
  Recurrent/conv state is persisted alongside the KV pages under the same
  fingerprint discipline (mirroring upstream's `EXL3RCS1` state records);
  in-memory rewind stays owned by the MTP rollback.

**G3c RAM A/B:** Native Windows RTX 5060 Ti, packed `qwen3.5_08`, `4:6` KV,
context 2048, eight pages, one resident, quantum 1, no MTP. Two serial
reference requests per arm, followed by 20 concurrent requests with
1,842 prompt tokens and three generated tokens each. Both arms had 40
evictions and identical response-file SHA-256 (including logprobs).
Replay median rebuild **1,992.854 ms**; under `--kv-offload-ram 1024`, all
40 restored from RAM, with median copy-out **7.786 ms** and median restore
**2.570 ms**. Observed concurrent wall time was **119.95 → 40.50 s** for
this forced-eviction workload, one fresh process per arm in fixed order.
This is not a general throughput or peak-memory benchmark. Raw logs are
under `C:\Users\fakez\exllama-ab\src-tree\g3c-replay-control` and
`g3c-pinned-ram`.

**G3c SSD restart acceptance (2026-12-15):** Native RTX 5060 Ti serial
CUDA **36 passed / 5 ignored**. The disk round-trip fixture reopened raw
FP16 and `4:6` paged state in a new arena and matched MTP drafts, logits,
and continuation. The real `qwen3.5_08` packed HTTP test (context 1024,
`4:6`, no MTP, 1 GiB SSD) killed and restarted the process with a shared
cache directory. It hit a saved 921-token prefill, matched the uncached
16-token output and logprobs exactly, and restored all eight parked
prefixes across four overlapping short requests. A changed KV width and
an intentionally corrupt checksum each missed and re-prefilled. No
interrupted HTTP session was resumed. Logs:
`C:\Users\fakez\exllama-ab\src-tree\g3c-ssd-restart`.

*Acceptance:* G3a met: `--kv-cache-quant` validates independent 2–8-bit K/V
widths and the tables report measured VRAM savings, fixed-budget context
extension and greedy drift. G3b met: paged parity and more than 16
concurrent long-context requests with eviction are verified above. G3c met:
RAM restore beats replay on the matched fixture, SSD reload survives a process
restart and invalidates incompatible or corrupt state, and persisted recurrent
state resumes with identical continuation. Both tiers remain opt-in;
model-free and synthetic CUDA tests cover the storage and continuation paths.

#### G4 — Speculation breadth and generation guards (L)

- G4a: n-gram / SAM-style prompt-lookup speculation reusing the existing
  packed target verification, rollback and adaptive machinery; target-driven
  sampling is unchanged.

  **Implemented (opt-in):**
  `--prompt-lookup <N>` (requires `--mtp`) swaps the MTP-head drafter for a
  `PromptLookupSpeculator` in `src/engine.rs`: the committed prompt plus
  generated tokens form the history, the recent tail (up to `N` tokens) is
  matched against the earliest earlier occurrence, and the tokens that
  followed that occurrence are the proposals. Proposals flow through the
  existing `begin_mtp_verification` / rollback / `AdaptiveMtp` path, so
  acceptance accounting and cooldowns are shared with MTP drafting. The
  target samples every emitted token; model-free tests cover match
  selection, capping, no-match, disabled, and byte-identical greedy output
  with the feature on vs off (188 default tests pass; fmt/clippy clean).
  The lookup verifier restores any rejected suffix and writes the committed
  seed's MTP KV row (lookup replaces the drafter that normally writes it).
  The CLI caps lookup at three proposals and excludes paged KV.

  **CUDA A/B (2026-12-15):** RTX 5060 Ti, packed `qwen3.5_9B_mtp_bench`,
  context 512, one instance, four threads, greedy with seed 42, thinking
  off, 90-token cap, both target graph paths off. One fresh process per arm
  in fixed order (`--mtp --prompt-lookup 0`, then `--mtp --prompt-lookup 3`),
  one warmup, one measured request per prompt. The two prompts asked for
  verbatim copying of the same record, with a distractor record in the second.

  | Prompt | MTP head tok/s | Lookup tok/s | MTP accepted | Lookup accepted | Target batches head → lookup |
  |---|---:|---:|---:|---:|---:|
  | Direct copy | 49.86 | 54.64 | 48/51 (94.1%) | 47/50 (94.0%) | 17 → 17 |
  | Copy with distractor | 48.76 | 52.39 | 48/51 (94.1%) | 43/52 (82.7%) | 17 → 18 |

  All timed runs produced identical text and finish reason (65 tokens,
  `stop`); token-ID and logit parity were not independently verified. These
  are +9.6% and +7.4% on the measured requests, not a general speedup claim.
  Logs and harness: `g4a-ab.log`, `g4a-*.err`, and `g4a.ps1` in the CUDA
  host scratch checkout.
- G4b: confidence-gated draft length — extend the adaptive pause policy with
  per-proposal confidence from logits the target already computes (upstream's
  `draft_confidence.py` concept).

  **Opt-in implementation:** `EXLLAMA_MTP_CONFIDENCE=1` reads each proposal's
  raw target probability from its preceding verification row, without consuming
  the pending block. Mean confidence below 0.5 caps the next non-skipped draft
  budget one token below the adaptive width (minimum one). The acceptance-driven
  width and default policy are unchanged.

  **CUDA A/B (2026-12-15):** RTX 5060 Ti, packed `qwen3.5_9B_mtp_bench`,
  context 512, one instance, four threads, target graph off, greedy seed 42,
  thinking off, logprobs on, 160-token cap. Same binary, fresh processes in
  off/on/on/off order; each warmed up on counting, then timed counting and
  story. Throughput is decode-only:

  | Prompt | Gate off tok/s | Gate on tok/s | Accepted per run, off → on | Greedy text parity |
  |---|---:|---:|---:|---|
  | Counting | 55.01, 53.86 | 49.33, 57.66 | 119/121 → 119/121 | Matched |
  | Story | 38.28, 40.54 | 45.74, 44.85 | 32/64 → 20/38 | Diverged between arms |

  Story output repeated within each arm, but its text hash changed between
  arms; the story throughput comparison therefore does not establish an
  equal-output speedup. Counting shows no consistent gain. Keep the gate
  opt-in. Logs and script: `g4b-ab.log`, `g4b-*.err`, `g4b.ps1` in the CUDA
  host scratch checkout.

  **Divergence trace:** reran the story with top-5 logprobs in adaptive,
  confidence-gated, and eager MTP modes. The first difference was completion
  token 75, after `her hands stained`: adaptive favored ` black` over ` with`
  by 0.00946 nats; gated and eager reported equal logprobs for those tokens
  and both chose ` with`. Gated and eager matched all 160 returned token
  strings. This supports a near-tie numerical explanation on this fixture;
  it is not a forced-width rollback test. Trace responses and logs are
  `g4b-trace-*.json` and `g4b-trace.log` on the CUDA host.

  **Default-promotion follow-up:** the forced-prefix fixture now changes packed
  target widths (4, 2, 3, 4), reads confidence without consuming pending rows,
  compares it against softmax, and checks exact committed KV/DeltaNet state for
  every prefix against the same-forward oracle. The targeted test passed on
  both Candle CPU and RTX 5060 Ti. The exact oracle intentionally separates
  rollback errors from eager-vs-packed rounding; the real story trace above
  provides the eager comparison.

  Confidence now normalizes only the selected probabilities, not the whole
  vocabulary tensor, and copies just those scalars back. A separate synchronized
  profile measured 0.25–0.30 ms per verification block (3.1–10.3 ms per warmed
  request); this is not a matched measurement against the old softmax path.
  The unprofiled same-binary A/B used the same setup as above, off/on/on/off,
  with two counting and two fiction prompts. Decode tok/s, two warmed runs
  per arm:

  | Prompt | Gate off | Gate on | Greedy output |
  |---|---:|---:|---|
  | Comma-separated counting | 56.21, 52.92 | 51.53, 55.71 | Matched |
  | Clockmaker story | 39.23, 40.37 | 45.32, 42.84 | Diverged |
  | Numbered item list | 58.38, 55.08 | 55.01, 56.45 | Matched |
  | Greenhouse mystery | 43.71, 42.69 | 42.91, 41.98 | Matched |

  **Decision: close G4b as validated, opt-in.** Promotion requires a repeatable
  equal-output gain on low-acceptance prompts, no meaningful regression on
  high-acceptance prompts, and no unexplained drift. The matching-output
  low-acceptance mystery did not improve (20/45 → 22/53 accepted); the faster
  clockmaker arm changed output. No credible default gain was established.
  Full serial CUDA suite: 36 passed / 5 ignored. Candle CPU device suite:
  248 passed / 13 ignored. Host artifacts: `g4b-promote.ps1`,
  `g4b-promote.log`, `g4b-promote-test.log`, and `g4b-serial.log`.

  **Selective-gate follow-up:** a scratch variant only measured confidence
  when the acceptance-driven width was below its maximum. The held-out suite
  used the same packed 9B checkpoint and off/on/on/off protocol, with two new
  structured and two new fiction prompts. Same-binary decode tok/s (two
  warmed runs per arm):

  | Prompt | Gate off | Selective gate | Accepted in both arms |
  |---|---:|---:|---:|
  | Multiples of five | 54.22, 55.06 | 55.67, 57.25 | 119/120 |
  | Lighthouse story | 47.79, 47.82 | 45.13, 45.50 | 10/21 |
  | ISO dates | 57.82, 57.03 | 57.42, 58.86 | 120/120 |
  | Overnight train | 48.34, 46.76 | 46.88, 47.02 | 7/18 |

  Greedy text, finish reasons and target batch counts matched on all four.
  The separate profile measured 0–1 confidence reads on the high-acceptance
  prompts and 4–5 on fiction (at most 1.18 ms per warmed request). Neither
  low-acceptance prompt cleared the +5% equal-output promotion bar; the
  lighthouse ran about 5% slower. No gate variant was promoted, and the
  selective mode was not retained. Host logs: `g4b-selective.log`.

  **Upstream-style alternative:** `EXLLAMA_MTP_CONFIDENCE=2` ports the
  sequential algorithm from ExLlamaV3 `813d9d3`. It learns from winning
  draft logits and target acceptance through the first mismatch, keeps the
  current candidate, and skips later draft forwards when cumulative reach
  falls below 0.4. Unlike upstream's generator-wide statistics, calibration
  is per completion; the server's existing adaptive and VRAM limits still
  apply. The mode is experimental and does not apply to prompt lookup.
  **CUDA A/B:** same packed 9B checkpoint, context 1024, 384-token cap,
  off/2/2/off order, fresh processes, one warmup then four timed prompts.
  Greedy text, finish reasons, proposal counts, accepted counts and target
  batch counts matched in both arms. Decode tok/s, two warmed runs per arm:

  | Prompt | Gate off | Sequential truncation | Accepted in both arms |
  |---|---:|---:|---:|
  | Multiples of five | 53.77, 57.34 | 52.58, 55.75 | 287/288 |
  | Lighthouse story | 47.24, 46.40 | 46.38, 47.41 | 21/45 |
  | ISO dates | 57.17, 56.85 | 56.03, 58.10 | 288/288 |
  | Overnight train | 45.61, 45.76 | 45.58, 45.55 | 37/73 |

  No draft work was saved in this comparison. The lighthouse never offered
  enough drafts to reach the 64-label burn-in; the train spent 304 steps in
  the existing adaptive cooldown and produced only 73 proposals. This tests
  request-local calibration layered on our adaptive policy, not upstream's
  generator-wide calibration. No promotion. Host artifacts: `g4b-seq.ps1`,
  `g4b-seq.log`, and `g4b-seq-build.log`.
- G4c: streaming loop detection (upstream's `loop_detect.py` concept: exact
  or near span repetition), host-side std-only; policy is a metadata flag or
  an optional stop.

  **Implemented, opt-in metadata:** `detect_loops: true` adds `loop_detected`
  to a flagged final choice (including SSE finish chunks), without altering
  generation. `--detect-loops` enables detection server-wide and cannot be
  disabled per request. The std-only detector reuses committed output token history,
  checks every 32 tokens and at finish, and searches at most 1,024-token
  periods in an 8,192-token suffix. It requires four repeats/256 tokens for
  exact matches or eight repeats/2,048 tokens with at least 98% aligned
  agreement for near matches. Fixed alignment does not handle insertion or
  deletion drift. Synthetic exact, near, and clean fixtures pass; HTTP tests
  verify both endpoints with and without streaming. Disabled requests do not
  call the detector or allocate detector state.

  **Clean-stream overhead:** Rust 1.100 release microbenchmark on i7-6700K,
  seven alternating off/on pairs per synthetic fixture (medians below),
  driving the incremental detector and its final check without model or HTTP
  time. All enabled runs finished without false flags.

  | Clean stream | Off ns/token | On ns/token | Enabled minus off per stream |
  |---|---:|---:|---:|
  | 256 unique tokens | 1.13 | 6.56 | 1.4 µs |
  | 32,768 unique tokens | 0.75 | 82.85 | 2.69 ms |
  | 32,768 structured tokens (repeated template with changing fields) | 0.74 | 298.00 | 9.74 ms |

  Enabled timing ranges were 5.12–6.65, 82.66–99.84, and 295.43–309.96
  ns/token, respectively. Reproduce with `cargo test --release --locked
  clean_loop_detection_overhead -- --ignored --nocapture`. These measurements
  establish small but nonzero enabled cost on the tested streams, not a
  worst-case bound or end-to-end throughput measurement. Literal zero detector
  work applies only when disabled.

  **Overhead follow-up:** near-match checking now skips identical 32-token
  blocks before counting individual differences; the mismatch budget and
  detection thresholds are unchanged. A same-binary seven-pair A/B with the
  original scalar mismatch counter and a shared candidate scan measured
  6.19 → 5.52 ns/token (short unique), 109.72 → 111.07 (long unique; ranges
  overlap), and 426.32 → 249.48 (long structured; 41% lower, saving about
  5.8 ms over 32,768 tokens). Structured ranges: 420.23–446.24 →
  245.03–266.75 ns/token. No clean fixture flagged in either arm. Scalar
  parity tests cover budget boundaries and partial blocks. The harness now
  isolates the two counters, so use this matched comparison rather than
  comparing absolute numbers to the earlier probe. Enabled cost is still
  nonzero.

  **End-to-end criterion:** no measurable serving slowdown on clean output,
  not literally zero detector instructions. On RTX 5060 Ti with packed
  `qwen3.5_2_4bpw`, one instance, context 1024, no speculation or decode graph,
  the same warmed process served six alternating-order on/off pairs per
  prompt. Measured full non-streaming HTTP latency (including prefill), with
  temperature 0 and seed 42. Every pair matched text, finish reason and token
  count; no enabled request flagged a loop.

  | Prompt | Tokens | Median paired change with detection | Pair range |
  |---|---:|---:|---:|
  | Counting | 512 | −0.15% | −0.60% to +3.74% |
  | Train-station story | 384 | +1.19% | −0.94% to +4.13% |

  Neither fixture showed a consistent slowdown across all pairs; the small
  story median sits within the observed timing spread. This does not prove
  equivalence at a 1% margin or generalize to other workloads. Logs and
  harness: `g4c-e2e.log`, `g4c-e2e.ps1`, and `g4c-server.err` on the CUDA host.
- G4d: external AR draft models driving the Qwen3.5 target through the
  existing packed verification, rollback and adaptive machinery (upstream's
  `draft_model` + `draft_cache` concept); drafter architectures limited to
  registered decoders, Qwen3.5 dense first. Respect upstream's recorded
  limits: recurrent MTP draft models are unsupported, and speculation with
  many parallel jobs is likely not advantageous — guard the interaction
  with decode batching.

  **Initial implementation, model-free fixtures:** `--draft-model PATH`
  loads a separate dense Qwen3.5 text decoder with a byte-identical tokenizer
  and matching vocabulary. A single target instance can verify up to three
  external proposals through the guarded packed path without loading any MTP
  weights; the verification path skips draft-KV writes for this target.
  The external decoder retains a matching processed prefix and resets/replays
  after rejection invalidates its recurrent state. Batching, paging, vision,
  prompt lookup and MTP are excluded; constrained requests bypass drafting.
  Fixtures check accepted rows, rejected target rollback and eager continuation,
  external prefix replay, unchanged target samples and the batching guard.
  **CUDA acceptance:** RTX 5060 Ti, packed `qwen3.5_9B_4.0bpw` target and
  packed `qwen3.5_2_4bpw` drafter, context 1024, one instance, four threads,
  target-layer graph off, greedy seed 42, thinking off, logprobs on, 96-token
  cap. Same binary, off/on/on/off fresh processes, one counting warmup then
  one timed request per prompt in each process. The real WDDM memory guard
  admitted packed verification. Decode rates include draft prefill and replay.

  | Prompt | Target only tok/s | External draft tok/s | Accepted per run | Target batches |
  |---|---:|---:|---:|---:|
  | Multiples of five | 21.95, 21.90 | 24.83, 25.39 | 72/72 | 24 |
  | Lighthouse story | 21.82, 21.97 | 18.83, 18.72 | 5/13 | 4 |

  Greedy text, finish reason and completion length matched on both fixtures;
  token-ID/logit equality was not independently verified. Counting improved
  about 15%; story slowed about 14%. Two repetitions on one checkpoint pair
  do not justify a default change. G4d acceptance is met for the documented
  single-instance scope; keep external drafting opt-in. Host artifacts:
  `g4d.ps1`, `g4d-ab.log`, and `g4d-build.log`.

*Acceptance:* G4a reports acceptance rate and a throughput A/B on
retrieval-heavy prompts with unchanged greedy output when disabled; G4b A/Bs
story and counting prompts against the current adaptive policy; G4c detects
fixture loops without a measurable end-to-end slowdown on clean streams in
matched serving A/Bs; G4d accepts drafts from
an external AR drafter on fixture prompts with target-driven sampling
unchanged and the batching guard exercised.

#### G6 — Decoder math and state parity (M)

Qwen3.5 residuals verified against upstream `896a4f1`.

**G6a — YaRN/RoPE context extension.** `src/rope.rs` mirrors upstream's
`yarn_get_mscale` and the HF `yarn_inv_freq` ramp (beta_fast/beta_slow/
truncate, degenerate-interval guard); resolves checkpoint `rope_scaling` or
`--rope-scale <F>`; the magnitude multiplies sin/cos coefficients only; the
extra GQA multiplier was removed (upstream Qwen3.5 passes `sm_scale=None`, so
DeepSeek `mscale_all_dim` folding does not apply). Model-free fixtures pin
configuration, magnitude and ramp endpoints. **CUDA A/B:** packed 2B
`qwen3.5_2_4bpw`, 42,044 prompt tokens, context capacity 49,152, and otherwise
identical eager settings. `--rope-scale 1` vs `2` both retrieved `LANTERN-4827`
with identical greedy token IDs (10/10); max chosen-token log-probability
Δ was 0.04858. Prefill took 15.62 vs 15.61 s; peak VRAM was 3,365 MiB in both.
This exercises long-context scaling, not extrapolation beyond the checkpoint's
advertised 262,144-token context or real-model parity against upstream.

**G6b — FP16 recurrent-state storage.** `--recurrent-state-dtype fp16|fp32`
(default `fp16` on GPU) stores GDN state in FP16 and convolution history in
BF16 (device) / FP16 (CPU) while scans compute in FP32 with one rounding per
write-back; no persistent FP32 mirrors. Eligible CUDA decode uses the upstream
128×128 register-resident scan (`ptxas -arch=sm_80`, zero spills); ragged
batches dispatch one slot-indexed scan per layer over a temporary FP16 pool;
accepted-prefix rollback uses a fused CUDA replay kernel. Batched prefill,
non-graphed batched verification, and RAM/SSD offload preserving compact dtypes
are supported. Synthetic CPU A/B: zero argmax flips, max logit delta 2.74e-6,
persistent capacity 208 B → 104 B. Earlier packed 2B smoke runs recorded
37.5 vs 40.4 tok/s on different prompts, so they are not a matched A/B.
Fixtures passing on hardware: slot-batch, conv, replay, ragged-decode,
prefill/rollback.

**Matched CUDA A/B:** RTX 5060 Ti, build `9b58ae5`, packed eager, one instance,
4,096 context, 256-token prefill chunks. One warm-up per arm; three identical
prompts (23, 22, and 2,177 tokens), each generating 96 greedy tokens. Decode
rate is the median across those three requests. Peak is sampled device-wide
VRAM (`nvidia-smi`, 12 MiB idle); recurrent savings are calculated per lane
from the checkpoint geometry and exclude transient allocations.

| Checkpoint | Decode tok/s FP32 → FP16 | Peak MiB FP32 → FP16 | Recurrent MiB saved per lane | Greedy common prefixes (of 96) | Max chosen-token log-prob Δ on common prefixes |
|---|---:|---:|---:|---|---:|
| `qwen3.5_9B_4.0bpw` | 21.61 → 23.04 | 6,565 → 6,597 | 25.125 | 96 / 96 / 68 | 0.04616 |
| `qwen3.8_27B_3bpw` | 17.89 → 20.44 | 15,879 → 15,879 | 74.8125 | 96 / 96 / 46 | 0.11190 |

FP16 reduced persistent recurrent storage, but did not reduce sampled peak
VRAM in these runs. Log-probability drift is reported only before the greedy
outputs diverge, when the compared histories still match.

**Layout decision and graph follow-up evidence.**
- Convolution ring is row-major circular, not upstream's channel-major shifted
  window (layout only; no precision or memory impact).
- **Opt-in CUDA decode graph investigation (RTX 5060 Ti):** the compact
  fixture exposes three independent issues. The dense graph contains 105
  allocation nodes and 44 free nodes; without auto-free, its second launch
  failed with `CUDA_ERROR_INVALID_VALUE`. After enabling auto-free for the
  diagnostic, a prefill that ends at ring cursor zero left a BF16 convolution
  view at offset 2,048 (`Tensor::copy()` preserves the layout). The graph
  requires an offset-zero destination, and eager raw-pointer adapters must
  not read a nonzero-offset view from its storage base. With both runners'
  rings materialized at offset zero, the recurrence matched exactly but
  post-recapture logits still differed by up to 0.302. The decode graph
  retained `token` and `pos`, but not `t_range` (the full-attention causal
  mask input) or `gdn_ids` (used by the noncompact path). Retaining these
  tensors made ring, recurrent state, and logits match exactly across all
  ten fixture tokens and both captures. The diagnostic changes were not
  landed. Follow up by fixing buffer ownership and offset handling, and
  resolving outstanding graph allocations.

  **Auto-free performance check (experimental build):** with the keep-alive
  and ring-offset fixes and `AUTO_FREE_ON_LAUNCH`, the unmodified compact
  recapture fixture passed. On `qwen3.5_2_4bpw` (RTX 5060 Ti, context 1,024,
  one instance, FP32 activations and FP16 recurrent state in both arms),
  three matched short prompts generated 64 greedy tokens each. Median
  decode, including capture per request, was **39.87 → 47.10 tok/s** for
  packed weights (+18.1%) and **63.80 → 72.20 tok/s** for dense FP16 weights
  (+13.2%). All 192 generated token IDs matched within each weight-mode A/B.
  This is evidence for the 2B short-context workload, not a 9B/27B or
  long-context performance or peak-VRAM result. The production patch and
  its separate 2B A/B are recorded in G5a.
G6a/G6b eager measurement runs are complete; graph parity is separate.

*Acceptance:* G6a matches upstream rope/attention scaling on fixtures and
records a long-context A/B; G6b reports FP16 drift and VRAM savings on 9B/27B;
synthetic tests cover both without models.

#### Adoption decisions (resolved 2026-12-11)

- **D1 (G2) — resolved 2026-12-11: `llguidance` approved.** The owner
  approved the `llguidance` crate (MIT, guidance-ai — the same engine
  upstream ExLlamaV3's filter imports), revising the earlier std-only
  resolution. Integrate with `default-features = false` behind our own
  constraint trait; fallback order is kbnf, then xgrammar-rs. Acceptance
  additions: the feature-trim spike verifies which default features
  JSON-schema and Lark-CFG support require; the byte-level BPE
  (or hf-tokenizer) vocab feeds its token parser; and mask placement relative to logprob
  measurement (logprobs before temperature/top-k/top-p) is settled and
  tested.
- **D2 — resolved: TP and ROCm stay out of scope.** The validation host is a
  single RTX 5060 Ti; neither path can be verified there. Revisit only with
  hardware and explicit approval.
- **D3 (G3a) — resolved 2026-12-11, refined same day: a CLI option
  choosing among upstream's available KV quantizations.**
  `--kv-cache-quant fp16|K[:V]` (K and V independently 2–8 bits, default
  `fp16` = today's behavior) selects upstream's `CacheLayer_quant` scheme
  (32-value groups, H32 rotation, absmax FP16 scales; cubic companding stays
  at its upstream default off). Greedy drift is not promised as parity (FLA
  BF16 precedent), so `fp16` remains the default and each level ships with a
  measured VRAM/context/drift report.
- **D4 (G5b) — resolved: dense graph replay stays opt-in.** The measured
  dense gain is only +0.5–2.5% while packed replay is broken (0.10 tok/s on
  27B; `CUDA_ERROR_INVALID_VALUE` at position 1,403). Revisit promotion only
  after G5a lands packed parity.

### Flash Linear Attention for CUDA text prefill

Default on eligible layouts since v0.15.0. The
  [Triton AOT port](third_party/exllamav3/fla/README.md) began with the upstream
  fused intra-chunk solve. Independent offline compilations produced byte-identical generic PTX;
  it assembled for `sm_80` and `sm_120`, and native `sm_120a` codegen also
  compiled. On a Windows RTX 5060 Ti (driver 621.14), the isolated Candle test
  passed against the FP64 solver. A separate direct launch of the same PTX
  matched pinned upstream's JIT result bit for bit at 1 and 97 synthetic tokens.
  The [real-model A/B](third_party/exllamav3/fla/README.md#real-model-end-to-end-ab)
  then swapped just the solver inside upstream ExLlamaV3 prefill on Qwen3.5-9B.
  The first artifact widened BF16 beta to FP32 before the launch; that changed
  code generation and produced maximum logit deltas of 0.5752 and 0.6367 even
  though greedy picks matched. With the upstream BF16-beta specialization,
  the checked-in generic PTX (Triton 3.9.0) matched all 132,218,880 inspected
  solve elements and all 32 decode logit rows at 513 and 2,177 prefill tokens.
  The native Blackwell result also matched with controlled JIT launch options.
  A/Bs across Triton 3.6.0 and 3.9.0 reproduced the difference when comparing
  FP32-beta artifacts to the normal BF16-beta JIT; matched beta ABIs agreed.
  Release Candle CUDA probe: **1 passed**; serial CUDA suite: **25 / 4 ignored**
  (including the opt-in AOT probe among the ignored tests). Device validation
  is on the RTX 5060 Ti. In a separate [warmed 9B throughput A/B](third_party/exllamav3/fla/README.md#warmed-throughput-ab),
  this one-kernel swap was **0.66–0.89% slower** at 513, 2,177 and 6,657 prefill
  tokens (six pairs per length), with exact output and unchanged peak Torch
  allocation. A six-round rerun adding upstream's fused recurrent Gated
  DeltaNet prefill showed **23.1–45.4% higher throughput with JIT FLA** than
  without FLA. AOT remained 0.39–0.77% behind JIT. The recurrent arm matched
  greedy picks at fixed decode prefixes, not logits. Those are upstream measurements.
  The Rust server now packages WY, state scan, and output alongside the solver.
  The full scan initially opted in on the packaged CUDA layout (16 key /
  32 value heads, dimensions 128); other paths retained their previous dispatch. Direct AOT vs. upstream JIT matched output and final state
  exactly at 32, 137, and 513 rows. Rust/Candle tests passed the solve and the
  full scan, including repeatability, split prefill with nonzero state, and
  continuation into decode. Serial CUDA regression suite: **25 / 5 ignored**;
  the two targeted FLA tests passed separately.

  **Rust-server A/B, RTX 5060 Ti, packed Qwen3.5-9B 4.0 bpw:** reverse-order
  matched run, 1,401 prompt tokens, six measured 32-token requests per arm,
  after warmup. FLA raised median prefill **213.15 → 682.75 tok/s (3.20×)**;
  decode was 21.02 → 21.08 tok/s, and sampled peak board VRAM was 6,437 MiB in
  both arms. Five of six requests per arm matched the ordinary output hash;
  one in each arm instead produced 32 exclamation marks and null logprobs
  starting at the first token. This reproduces a shared-path failure with FLA
  off, not a clean parity A/B. The earlier bring-up had a CUDA index assertion;
  ordinary batched RoPE now slices the contiguous position range directly,
  leaving indexed verification unchanged. The rollout gate is broader
  real-prompt validation on the existing CUDA host, not a second GPU architecture.

  **Shared non-finite output investigation:** with FLA disabled, the 9B repro
  failed 2/12 times with FA2 and 4/12 with FA2 disabled. The trace saw all
  248,320 logits already NaN before sampling. The first bad tensor was the
  layer-0 packed QKV projection of the first 32-token chunk, with finite
  normalized input. CUDA used a per-thread stream even though HTTP workers and
  the decode batcher hand off shared runners; returning a request does not
  imply its last queued forward has finished. With no artificial gap, the
  short-prompt control produced variable results including 1/24 invalid;
  a 220 ms delay made 24/24 agree. Keeping one explicit CUDA stream made
  24/24 short and 18/18 long requests identical within each length. This
  supports a stream-ordering failure; the specific raced buffer was not
  isolated. The server now uses the explicit stream and rejects a
  non-finite device sampling result instead of returning token 0 with null
  logprobs.

  **Post-fix Rust-server A/B:** on the same host and checkpoint, with FA2
  enabled in both arms, all 12 measured 1,401-token / 32-completion requests
  matched greedy token IDs and output hashes. Logprobs were finite and
  identical across repeats within each arm (maximum chosen-token logprob
  delta between arms: 0.0198). Median prefill was **187.5 → 658.6 tok/s
  (3.51×)**, decode 20.78 → 20.79 tok/s, and sampled peak board VRAM
  6,437 MiB in both arms. These supersede the earlier mixed-validity timings
  for the fixed build. CUDA concurrency under the explicit-stream policy
  was subsequently measured in the Priority 1 two-request A/B above.

  **Broader prompt suite, same RTX 5060 Ti and packed 9B:** the
  [HTTP harness](docs/testing.md#windows-cuda-harnesses) ran 13 cases twice per
  arm (52 measured requests), with up to 48 decoded tokens. It confirmed exact
  fallback at 31 tokens and FLA activation at 32; 33/63/64/65 exercised mixed
  full and trailing chunks. Arithmetic, Rust code, structured output,
  Italian/Japanese, fiction, and retrieval prompts up to 4,158 tokens all
  matched greedy token IDs and finish reasons (**13/13**, 584 positions per
  suite). All chosen logprobs were finite and repeatable within each arm;
  maximum cross-arm chosen logprob delta was 0.0228. Both retrieval cases
  returned the expected code. Median long-prompt prefill, recurrence → FLA:
  **184.25 → 666.0 tok/s (3.61×)** at 1,218 tokens and **192.35 → 663.65 tok/s
  (3.45×)** at 4,158. After this suite passed, FLA became the CUDA default for
  eligible text prefill. `EXLLAMA_FLASH_LINEAR_ATTN=0` restores the FP32
  recurrence without disabling FA2 or projection batching. The release-build
  smoke on the same GPU confirmed default vs. opt-out at 31, 32, 33 and 1,218
  tokens with matching greedy output. In v0.15.0, the then-unsupported 2B layout
  kept recurrence with the flag unset.

**Layout coverage:** the packaged bundles now include 16, 32, 48, and 64
value heads, all with 16 key heads and 128-dimensional key/value heads. The
first three cover every dense Qwen3.5 size (0.8B/2B, 4B/9B, and 27B). The 64-head
bundle covers geometry used by larger Qwen3.5 MoE checkpoints and does not
expand the decoder registry. All 12 new PTX files regenerated byte for byte;
all four bundles assembled for `sm_80` and `sm_120`. The 4B/9B artifacts are
unchanged. The RTX 5060 Ti passed the independent triangular solve and full
Candle scan for all four layouts, including split prefill and continuation
into decode (relative RMSE below 0.51% against the FP32 recurrence). The
server used 32-token chunks for these measurements, and unsupported layouts
keep the fallback.
On the RTX 5060 Ti, the 27B 3-bpw checkpoint went from 88.9 to 255.9
prefill tok/s (2.88×, median of three runs per mode, 1,401 prompt tokens).
All runs matched the 32 greedy token IDs, with a maximum chosen-logprob
change of 0.0119, identical median decode speed (16.69 tok/s), and unchanged
sampled peak board VRAM (15,621 MiB). The 2B 4-bpw checkpoint matched greedy
IDs and finish reasons in all 13 prompt cases (52 measured requests),
including identical 31-token fallback and activation from 32 tokens. The
maximum chosen-logprob change was 0.0306; median prefill rose from 247.9 to
868.4 tok/s at 1,218 tokens and from 246.4 to 915.0 tok/s at 4,158 tokens
(3.50–3.71×).

**Windows v0.15.1 CUDA archive spot check:** on the same RTX 5060 Ti,
with basalt stopped (12 MiB board use before launch), the installed release
executable logged both FLA and FA2 activation on packed 9B and 27B. With
1,401 text tokens, context 2,048 and MTP off, 9B measured 642.4 tok/s median
across three warm requests (626.9–670.2). The first 27B process reached
35.6 tok/s prefill but did not complete the request within the HTTP timeout;
a fresh process completed a one-token request at 117.5 prefill tok/s
(15,305 MiB board use at warm-idle before that request). These are not
matched 27B A/B measurements. A follow-up matched archive/native comparison
at context 2,048 and one completion token measured 117.8/116.8 tok/s cold and
253.4–254.8/253.2–254.1 tok/s warm; Windows reported 76–78 MiB shared GPU
memory per process at the sampled boundaries in both arms. No warm archive
regression was reproduced. At context 4,096 and a 32-token output budget, the
archive with `--mtp` reached 16.1 tok/s at 1,024/1,401 tokens before the HTTP
client timed out, with neither attention activation marker. Without `--mtp`,
it reached 117.3 tok/s cold and 252.7–255.4 tok/s warm, with both markers.
The v0.15.1 GPU runner's active-MTP gate forced per-token prefill, bypassing
FLA and FA2. The unusually slow first 27B process in the spot check remains
unexplained.

**MTP batched prefill:** now default for eligible GPU text prompts after the
opt-in test and user confirmation. It batches the target prompt, then seeds
the draft KV cache in token order with normalized target rows and matching
embeddings. `EXLLAMA_MTP_BATCHED_PREFILL=0` restores per-token prefill.
Verification is unchanged by the prefill policy. A synthetic Candle CPU test
checks the draft cache, target logits, first draft logits and a single-token
continuation across chunk boundaries. On the RTX 5060 Ti native CUDA build,
packed 27B 3 bpw (`--mtp`, context 4,096, 1,401 prompt / 32 completion tokens)
logged both FLA and FA2 with the opt-in. Eager MTP measured 15.1 tok/s prefill
and 14.85 tok/s decode on one request. Three opt-in requests measured 89.4
cold and 241.9/118.7 warm prefill tok/s, and 3.16 cold and 17.12/14.20 warm
decode tok/s. All four returned the same greedy response choice hash. The
variable timings and single baseline are not a stable warm speedup estimate.
Broader matched parity and performance coverage on 9B and 27B, including
per-token output parity and draft acceptance, remains follow-up work.
Windows packed MTP verification still enforces the memory admission check by
default; `EXLLAMA_MTP_WDDM_PROTECTION=0` explicitly bypasses it.

### FlashAttention 2 for CUDA text prefill

**Measured 2026-12-10:** RTX 5060 Ti (16,311 MiB, driver 621.14), native
Windows CUDA 13 release build. Serial `cuda_` suite: **25 passed / 3 ignored**,
including the FA2 cached-prefix masking and F32 reference comparison.

[`prefill_ab.ps1 -FlashAttention`](docs/testing.md#windows-cuda-harnesses)
compared `EXLLAMA_FLASH_ATTN=0` with the default on the same binary. One warmup
and three measured requests per arm, 32 greedy completion tokens, seed 42,
projection batching on and CUDA graphs off. Both arms pinned eager FP32
activations to isolate prefill. The short and long contexts were 2,048 and
8,192 respectively. Folded FP16 is the weight mode in the second row, not
an eager activation override.

| Checkpoint / weights | Prompt tokens | Prefill tok/s (off → on) | Change | Decode tok/s (off → on) | Warm-idle / sampled peak board MiB (both arms) |
|---|---:|---:|---:|---:|---:|
| `qwen3.5_2_4bpw` / packed | 1,401 | 278.3 → 285.9 | +2.7% | 40.31 → 40.45 | 2,277 / 2,277 |
| `qwen3.5_2_4bpw` / folded FP16 | 1,401 | 258.1 → 265.0 | +2.7% | 63.25 → 63.74 | 4,835 / 4,835 |
| `qwen3.8_27B_3bpw` / packed | 1,401 | 86.4 → 89.0 | +3.0% | 16.79 → 16.73 | 15,429 / 15,621 |
| `qwen3.5_2_4bpw` / packed | 6,657 | 260.7 → 271.3 | +4.1% | 36.39 → 36.06 | 2,341 / 2,437 |

All 24 measured requests matched the prompt/completion counts, finish reason,
and greedy reasoning/content hash within their workload; this does not imply
bit-identical logits. Decode medians moved by less than 1%. Warm-idle and peak
board VRAM at 50 ms sampling were unchanged; this measurement does not resolve
transient or per-process allocations. These are native-host measurements, not
validation of the headless release artifact.

### Upstream-aligned vision tower, deepstack, and image-prefill reset fix (v0.13.1)

The vision tower now mirrors upstream's config-driven `Qwen3VLVisionModel`
across the Qwen vision family (`qwen3_vl`, `qwen3_5`, `qwen4*` vision model
types); the text decoder remains dense Qwen3.5. Adopted upstream behavior:
white-matte alpha compositing (`convert_to_rgb`), tanh GELU in the merger
(was exact/erf), and `deepstack_visual_indexes` support — deepstack mergers
tap block outputs (spatial shuffle, post-shuffle norm, tanh GELU) and the
decoder adds the taps to the residual after the matching early layers, as
upstream's `DeepstackEmbed` does. The resize filter stays `CatmullRom`: the
`image` crate has no bicubic, and upstream uses PIL bicubic (`resample=3`).

Fixed a latent image-prefill bug present since the v0.12.0 vision feature:
`Engine::prefill` reset the model after `prepare_image_chat_prefill` had
installed the visual prompt, and `Decoder::reset` clears it — image rows were
forwarded as plain pad-token embeddings with text positions (plausibly the
cause of the v0.13.0 smoke-test note that neither image answer described the
synthetic image). The engine now splits the reset out (`prefill_chunks`),
guarded by a scripted-decoder test. The CPU batched prefill path swaps
image-row embeddings and applies deepstack taps like the per-token path
(batched-vs-sequential parity test); GPU image prompts already forced the
eager per-token path, and its `forward_token` applies the taps. Tests: 152
default / 199 `gpu` / 158 both HF features. Real-checkpoint image correctness
still needs a device A/B.

### GPU-first MTP (v0.13.0)

`--mtp` runs the draft head on the selected decoder backend: CUDA or Metal under `--compute auto`, otherwise CPU. Synthetic tests cover target-logit parity, draft bounds and snapshot restore. GPU vision validation is available only after compute initialization.

On the RTX 5060 Ti 0.8B smoke test, GPU vision and combined image/MTP produced nonempty text. Combined output changed versus vision alone, and neither answer correctly described the synthetic image. Multimodal target parity and image correctness are not established. Text MTP off/on changed throughput without changing output hashes; these early measurements precede packed verification graphs.

### Packed MTP verification and target graphs (v0.13.0)

Eligible CUDA `--mtp` runs now default to guarded packed verification and target graphs. Packed projection dispatch uses upstream short-row GEMM, QTIP GEMV selection and bounded GEMM autotuning. Verification keeps its original EXL3 weights and compact DeltaNet rollback; prompt prefill and eager decode are unchanged.

On guarded 9B counting, warm packed decode was 63.12 tok/s vs 46.37 for eager, rising to 97.47 with the target graph. Story was 46.09 / 47.16 vs 43.34. Both 0.8B prompts matched hashes and improved from 88.34 → 94.85 and 79.30 → 85.93 tok/s. Fixed drafting was slower on the story prompts, so adaptive cooldown remains enabled.

Allocator measurements showed 96 MiB graph memory, up to 50.1 MiB new live pool memory at first launch and 2.1 MiB at steady replay on 9B. The measured Windows 9B-class reserve is 680 MiB for capture / 440 MiB for replay; other configurations retain the original extra 1 GiB plus two recurrent-state copies. These are admission estimates, not reservations. Linux admission and larger graphs still need device validation.

The default-policy follow-up passed 24 serial CUDA tests and exact real-9B rollback for 0–3 accepted drafts. No-env-var serving matched the previous hash. Explicit and default low-budget fallback matched eager results on both 27B prompts. These checks do not establish eager/batch output identity or physical Linux admission. The [upstream comparison](docs/testing.md#compare-upstream-packed-cuda-projections) and [A/B harness](tests/bench_packed_mtp.ps1) remain optional development tools.

### Qwen3.5 vision and CPU MTP (v0.12.0)

Implemented still-image chat with an opt-in vision tower and CPU MTP draft
proposals. Synthetic tests cover vision CPU/device parity, packed vision
projections, and MTP cache restoration. Real-checkpoint vision parity and
matched MTP throughput measurements have not been established by these tests.
The original v0.12.0 CLI checked GPU vision availability before compute
initialization. The v0.13.0 fix moves that check to startup after device
initialization; versions through v0.12.0 still require `--vision cpu`.

### Shape-aware CPU dispatch and batched F32 prefill

CPU `auto` now selects GEMV and GEMM independently. Prompt chunks batch F32
projections through GEMM, but KV/DeltaNet state still advances in token order.
This does not batch separate requests or change GPU, FP16-cache or packed
quantized prefill. Synthetic tests compare logits and decode after restoring
hybrid-model state, and compare batched and per-token EXL3 projections.

**Measured (2026-12-04):** release builds on an i7-6700K, four threads,
`--compute auto --weight-mode f32`, context 384, one instance, [Qwen3.5-0.8B
EXL3 4 bpw](https://huggingface.co/UnstableLlama/Qwen3.5-0.8B-exl3-4.00bpw/tree/806331cb3d2d428865ceffb7c1dc989c88c788fb).
Greedy raw completions used seed 42. Startup and warmup were excluded.
Old `auto` chose BLAS for everything; new `auto` chose threaded scalar GEMV
and BLAS GEMM. One baseline sample and two new samples per workload:

| Workload | Before (tok/s) | After (tok/s) | Speedup (after median) |
|---|---:|---:|---:|
| Prefill, 155 prompt / 8 generated | 1.84 | 20.45–20.89 | 11.2× |
| Decode, 17 prompt / 24 generated | 1.28 | 2.74–2.76 | 2.15× |

Greedy output hashes matched for each workload. These are local results on
one CPU/checkpoint, not a comparison against forced scalar or a claim about
GPU performance. See [CPU A/B instructions](docs/testing.md#cpu-prefill-ab).

### Shared JSON via serde_json

`serde_json` is required on all builds. API and checkpoint values retain exact
integers and insertion order, with duplicate keys taking the last value. The
HTTP body cap and JSON recursion guard remain in place. Both HF parity tests
passed after the migration; 142 tests passed with both HF features and 179
with both HF features plus `gpu` (Candle CPU device).

### Opt-in checkpoint chat templates

`hf-chat-template` compiles local checkpoint Jinja at startup, with the
standalone file taking precedence over inline tokenizer config. The built-in
Qwen renderer remains the fallback if no checkpoint template exists.
137 tests passed / 13 ignored with the template feature; 140 / 14 with both
HF features; 177 / 14 including `gpu` (Candle CPU device). Standalone Qwen3.5
and inline Llama 3.1 prompts matched Transformers 5.26.0 byte-for-byte in the
separate [real-file parity test](docs/testing.md#checkpoint-chat-template-parity).

### Opt-in Hugging Face tokenizer

`hf-tokenizer` loads local HF tokenizer pipelines while keeping the default
Qwen byte-level tokenizer dependency-free. Feature tests cover Unigram/NFC,
sidecar IDs and EOS, and streaming decode with incomplete UTF-8. Local suites:
137 passed / 13 ignored with `hf-tokenizer`, 174 / 13 with `gpu,hf-tokenizer`
(Candle CPU device). The separate real-file parity test passed for Qwen3.5-2B
against upstream ExLlamaV3 and XLM-R Unigram against HF `tokenizers` directly.
See [reproduction instructions](docs/testing.md#hugging-face-tokenizer-parity).

### Streaming GPU weight loading

The loader indexes safetensors headers, then uploads one weight at a time
without retaining a host model. Packed trellises are read directly into the
32-bit device upload layout; their contents are unchanged.

**Measured on the RTX 5060 Ti (Windows):** matched release `gpu-cuda` builds,
packed GPU weights, eager default activations, context 1024, two startup A/B
pairs per checkpoint with reversed order. RAM is the Windows process peak
working set through `/health`, not VRAM or system file-cache usage. Decode is
one measured 64-token greedy request per start after a warmup (seed 42).

| Checkpoint | Peak RAM, before → after (MiB) | Startup, before → after (s) | Decode, before → after (tok/s) |
|---|---:|---:|---:|
| `qwen3.8_2` (8 bpw) | 6207 → 1276–1292 | 3.13–3.18 → 1.76–1.82 | 33.87–36.09 → 35.55–36.84 |
| `qwen3.5_2_4bpw` | 4899 → 1276 | 2.51–15.09 → 1.36–1.42 | 37.93–39.54 → 39.82–40.83 |

SHA-256 of reasoning plus visible content matched in every run for each
checkpoint. The 15.09 s baseline was the first 4 bpw start; the reverse-order
pair was 2.51 s vs 1.42 s. Startup was not controlled for filesystem cache;
the decode samples are a regression check, not evidence of a speedup.

**27B follow-up (`qwen3.8_27B_3bpw`, same settings):** peak working set fell
from **30,982 to 2,736 MiB** (91%); sampled private bytes fell from 31,585 to
16,430 MiB. Both builds reported the same device weight sizes: 2,470.0 MiB of
matrices and 12,601.1 MiB of packed linears, excluding vectors and other
allocations. Decode was 17.62 vs 17.60 tok/s, with matching 64-token output
hash (`A533AF67…A4233`). Baseline reached `/health` in 127.61 s; the standalone
streaming repeat took 36.29 s. A separate streaming start logged 134.7 s for
weight loading alone, so these runs do not establish a startup speedup.

### Phase 0–2 and the device-resident forward (v0.4–v0.6)

Hardening and API fidelity (in-memory dequant fixtures, decoder golden tests,
bounded HTTP/regex, serialized threadpool `run()`, SSE framing, deadlines,
shared prefill for `n>1`, `--instances N`, fp16 KV cache/embeddings) plus the
device-resident GPU forward: weights/activations/state stay on device, sampling
on device, host-side Hadamard fold to avoid a vocab-sized OOM, and the host
inverse-CDF draw to avoid candle 0.11's `cumsum` allocation. The v0.6.0
launch-count reduction baked signs/Hadamards into the folded weights,
precomputed `1+w` norms and fused pointwise ops in `src/fused.rs`.

### Priority 0 — Make packed GPU mode fast enough to be useful — COMPLETE (v0.8.2)

The vendored, MIT-licensed ExLlamaV3 kernels in `third_party/exllamav3/`
(commit `8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0`) cover every available
bitrate: GEMV at 2/3/4/8 bpw (CFG0/CFG1, `EXLLAMA_PACKED_GEMV_CFG=0|1`),
regular GEMM at 5/6 and 1.5/2.5/3.5 bpw with a host-side autotuner, and the
INT8-activation GEMV (`EXLLAMA_PACKED_INT8=1`). `EXLLAMA_PACKED_EXACT=1` still
selects the hand-written exact kernel. No requantization: codebook LUTs are
decode tables, not new weights.

3-run medians on the RTX 5060 Ti (64-token greedy, 2026-11-29; packed matches
the f32 reference on both 2B checkpoints, `f16` diverges slightly on 4 bpw):

| checkpoint | f16 | packed | q-linear VRAM (f16 → packed) |
|---|---|---|---|
| qwen3.8_2 (2B, 8 bpw, MCG) | 59.2 tok/s | 35.5 tok/s (GEMV) | 3,586 → 1,679 MiB |
| qwen3.5_2_4bpw (2B, 4 bpw, MCG) | 60.1 tok/s | 38.6 tok/s (GEMV) | 3,586 → 1,025 MiB |
| qwen3.8_27B_3bpw (27B, mixed MUL1) | ~19.55 upstream | **16.33 tok/s** (GEMM + autotuner) | 12,601 MiB packed |

The hand-written exact kernel was the original fallback (~7–8 tok/s on 2B,
~2.45 tok/s on 27B). Exact PTX micro-optimizations, fused signs/Hadamards and
an INT8 `dp4a` experiment are recorded in git history; `dp4a` and a k-split
warp-parallel dequant were rejected (slower / racy device reductions). Upstream
fp16 remains the speed leader; packed trades ~25% throughput for ~⅓ the VRAM.

*Acceptance:* A/B numbers documented ✅; 2B and 27B packed decode interactive ✅;
all tests/fmt/clippy green ✅.

### Priority 0a — Close the 27B throughput gap to upstream fp16 — COMPLETE (v0.8.2)

Upstream exllamav3 1.6.7 (scratch venv on the GPU host) was measured on
`qwen3.8_27B_3bpw` (64 layers, hidden 5120, mixed 2.5/3.5/4/5/6 bpw MUL1).
All configurations produced the same greedy output (SHA `F82BE1A392DDDD38`);
decode was measured from first to last token (load/prefill excluded).

| Configuration | median decode tok/s |
|---|---|
| Our server, original exact fallback | 2.45 |
| Our server, `EXLLAMA_PACKED_INT8=1` (coop) | 4.89 |
| Our server, INT8 `sq` kernel | 14.36 |
| Our server, default upstream GEMM (static shape) | 11.71 |
| **Our server, GEMM + autotuner (v0.8.2 default)** | **16.33** |
| Upstream `EXL3_INT8_GEMV=0` (fp16 path) | 19.55 |
| Upstream `EXL3_INT8_GEMV=1` / `=2` (INT8) | 4.54 / 4.95 |

The gap was kernel coverage, not correctness: 5/6 and half-rate MUL1 linears
previously used the hand-written exact kernel, and `lm_head` (n=248320) could
not be resident under the cooperative INT8 launch. The vendored GEMM covers
both; the per-slice-scale (`sq`) INT8 kernel is a regular launch and also
covers `lm_head`. Real-GPU tests `cuda_exllamav3_gemm_matches_host_reference`
and `cuda_exllamav3_int8_sq_gemv_matches_upstream_and_covers_lm_head` pin both
paths against exact/upstream oracles.

`EXLLAMA_PACKED_F16=1` instantiates upstream's `c_fp32=false` GEMM variants and
converts the fp16 output back to f32 for our f32 forward; it measured 16.24
tok/s (vs 16.33 with fp32 output) — the narrower write is cancelled by the
extra conversion, so it stays opt-in and is not recommended. The separate end-to-end eager
FP16 activation lane measured 18.20 tok/s versus 17.51 tok/s with FP32 on the
27B, and now defaults on for standard packed kernels.

*Acceptance:* >= 15 tok/s with the same greedy output ✅ (16.33 tok/s, ~84% of
upstream fp16).

### Packed FP16 activations

`EXLLAMA_PACKED_FP16_ACTIVATIONS=1` keeps the per-token activation stream in FP16
for CUDA packed models, including packed prefill. The 2/3/4 bpw GEMV variants
and the regular GEMM write FP16 directly; 8 bpw keeps the raw dot products in
FP32 and writes FP16 from the separate Hadamard epilogue. CUDA pointwise
kernels convert at load/store boundaries and keep their reductions in FP32.
DeltaNet recurrence/conv state and sampling stay FP32. Weights remain packed.
This mode defaults on for standard packed CUDA per-token forwards and uses
the eager path instead of graphs. Set `EXLLAMA_PACKED_FP16_ACTIVATIONS=0` to
keep eager FP32. Multi-token batched prefill keeps its FP32 forward.

RTX 5060 Ti, `packed_fp16_ab.ps1`, medians across six timed 64-token greedy
runs per configuration (three baseline-first and three FP16-first, one warmup
per server, 45 prompt tokens, context 1024):

| checkpoint | FP32 activation baseline | FP16 activations | greedy output |
|---|---:|---:|---|
| `qwen3.8_2` (2B, 8 bpw) | 36.29 tok/s | 38.11 tok/s (+5.0%) | FP16 reproduced one SHA in 6/6 runs; baseline matched it in 4/6 |
| `qwen3.5_2_4bpw` (2B, 4 bpw) | 39.65 tok/s | 42.47 tok/s (+7.1%) | FP16 reproduced one SHA in 6/6 runs; baseline matched it in 3/6 |
| `qwen3.8_27B_3bpw` (27B, mixed MUL1) | 17.51 tok/s | 18.20 tok/s (+3.9%) | same SHA in all 12 timed runs |

The baseline SHA varied on both 2B checkpoints, so general parity is not
established. The same change removes shared-memory read/write hazards in the
normalization and softmax CUDA reductions; this did not eliminate all of the
observed baseline variability. The 12 serial CUDA kernel/graph tests passed,
including half-output GEMV/GEMM and pointwise checks. The FP16 lane is the
throughput default; it does not promise identical greedy output on the 2B
checkpoints. The measured 27B result is about 7% below the historical upstream 19.55 tok/s
reference; upstream was not rerun with this harness.

### Priority A — Structural refactor of `src/server.rs` — COMPLETE (v0.9.0)

`src/server.rs` (~3,991 lines) is now `params.rs` (request parsing/validation),
`engine.rs` (inference engine, prefill snapshots, sampling, generation loop,
benchmarks), `api.rs` (HTTP handlers + SSE chunk/tool-call streaming), `sse.rs`
(failure-latching chunk writer) and `testutil.rs` (shared test fixtures). The
crate-level `#![allow(dead_code)]` is gone: every dead item was wired, deleted,
`#[cfg(test)]`/`#[cfg(feature = "gpu-cuda")]`-gated, or kept with a targeted
`#[allow(dead_code)]` + justification (CUDA-launch-only fields). SharedPtr was
deduplicated into one canonical newtype in `tensor.rs` (now also for `add_at`),
and the ~15-line per-op fallback blocks in `fused.rs` were replaced by a shared
`FusedOp` helper plus an `EnvBool` env-var flag helper. `Engine.threads` was
removed; `run_completion` / `run_completion_inner` were deleted (never called).

*Acceptance:* fmt/clippy clean, tests unchanged (132 / 163 / 185 real-GPU). ✅

### Priority 0b — Batched GPU prompt prefill — COMPLETE (measured)

Measured baseline (user, RTX 5060 Ti, EXL3 8/4 bpw 2B model, 1283-token prompt):
prompt processing was flat at ~12.8–14.5 tok/s regardless of processed-token count
(32/1283 → 14.2 tok/s … 1283/1283 → 14.3 tok/s) — i.e. prompt was barely faster than
decode. Root causes:

1. `forward` processed the prompt **one token per call**, launching the whole
   ~24-layer kernel sequence per token.
2. Every prefill token ran the **final RMSNorm + full-vocab lm_head**
   (248,320 × hidden) even though only the last token's logits are consumed
   (~87.5% wasted work per 32-token chunk).
3. The per-token `forward_token` path also allocated a fresh vocab-sized logits
   vector per token.

Changes (this branch):

- **`forward_chunk` (dense models)** in `src/gpu.rs` processes the whole chunk with
  batched 2-D tensor ops: one `index_select` embedding gather, one batched dense
  GEMM per projection (`matmul_b` over `matmul_c`), partial RoPE via per-position
  table gathers, a causal chunk-local mask in GQA, a vectorized depthwise-conv
  window per chunk; the DeltaNet recurrence still walks the chunk position by
  position (inherently sequential). The final norm + lm_head use the last
  position only.
- **`need_logits` plumbing**: `Model::forward_prefill(ids, need_logits)` /
  `GpuRunner::forward_logits(ids, need_logits)`; only the **last** prompt chunk
  computes logits, and a token that is not the chunk's last skips `lm_head`
  entirely (both the per-token and batched paths).
- Gated by `all_dense()` (every quantized linear is a folded-f16 `Dense`); packed
  trellis paths are M=1 GEMVs and stay on the per-token loop. `EXLLAMA_BATCHED_PREFILL=0`
  forces the fallback for A/B.
- Two CPU-device tests pin the batched path against the per-token fallback
  (`batched_prefill_matches_per_token_fallback_on_cpu`,
  `chunked_prefill_with_late_logits_matches_per_token_fallback_on_cpu`, conv-state
  rollover across chunks included).

Not yet verified on hardware: prompt tok/s (expect a large jump from 32-token
chunks; exact number TBD), and greedy-output equivalence vs. the per-token path on
real checkpoints (SHA comparison). CI remains green (132 / 165 / 11 real-GPU).

Measured (RTX 5060 Ti, f16 mode, 1212-token prompt, `prefill_ab.ps1`, single run each):

| model | mode | prefill | decode | greedy SHA |
|---|---|---|---|---|
| qwen3.8_2 (8 bpw) | fallback | 17.56s (69.0 tok/s) | 0.59s (54.2 tok/s) | `2B72B8…B6A24` |
| qwen3.8_2 (8 bpw) | batched | **7.55s (160.6 tok/s)** | 0.55s (57.8 tok/s) | identical |
| qwen3.5_2_4bpw (4 bpw) | fallback | 17.38s (69.7 tok/s) | 0.56s (56.8 tok/s) | `516B5103…4AC` |
| qwen3.5_2_4bpw (4 bpw) | batched | **7.52s (161.2 tok/s)** | 0.54s (59.6 tok/s) | identical |

Result: prompt **~2.3x faster** (69 → ~161 tok/s) and decode unchanged; greedy
output bit-identical on both checkpoints. First batched run showed a decode
regression (~11.9 vs ~54.2 tok/s) because k=1 (decode) routed through the batched
path; the gate is now `ids.len() >= 2`, so decode always uses the fused per-token
path (verified: 57.8 / 59.6 tok/s with the fix).

*Acceptance:* ✅ prompt tok/s clearly above decode (161 vs ~58 tok/s, ~2.8x);
✅ greedy SHA unchanged vs. the fallback path (both checkpoints); packed models
(gated off) unaffected — validated on the 27B: health OK, generation OK with
`--gpu-weight-mode packed` (prefill 14.6 tok/s, decode 15.2 tok/s — unchanged,
as expected: no batched packed kernel at that time). Folded FP16 device
weights do not fit the 27B in 16 GB (≈54 GB); the CUDA default now selects
packed weights without a flag.

### Priority 0c — Batched packed trellis prefill for the 27B — COMPLETE (measured)

The 27B (`qwen3.8_27B_3bpw`, MUL1) needs packed weights on the 16 GB test GPU:
its folded-FP16 weights would need ~54 GB. Packed is now the CUDA default. Priority 0b only
batched dense prefill, so packed prompt processing ran one token at a time.

**Config (measured, 2026-11-30):** hidden 5120, 64 layers (16 full-attn at
interval 4, 48 linear-attn), intermediate 17408, nh 24 / nkv 4, head_dim 256,
linear_num_key_heads 16 / linear_num_value_heads 48, linear_key/value_head_dim
128, conv kernel 4, partial_rotary_factor 0.25, mrope_interleaved, rope_theta
1e7, vocab 248320, tie_word_embeddings=false, quantization mul1 (`bits` 4.0 /
head_bits 5), `Qwen3_5ForConditionalGeneration` (vision tower skipped).

**Measured baseline (RTX 5060 Ti, packed mode, 1210-token prompt, single run):**
prefill 87.9s (14.6 tok/s), decode 2.11s (15.2 tok/s) — i.e. prefill ~= decode,
the same gap 0b closed for dense models.

**Implemented:** Packed CUDA models reuse `forward_chunk` for eligible
multi-token chunks by default. A 32-row vendored GEMM decodes
fragments without expanding the trellis for all three codebooks (integer
1–8 bpw and MUL1 half rates 1.5/2.5/3.5). Decode and the last-token-only
`lm_head` stay single-row. Candle CPU-device parity against `forward_loop`
passes, including decode following two prompt chunks. The `gpu-cuda` build
and tests type-check; the new PTX assembles with `ptxas` for `sm_80` and
`sm_120`.
On the RTX 5060 Ti (driver 621.14), the serial release CUDA suite passed
**14/14**, including all instantiated rates, partial/full row tiles, vocab
width, and the whole-forward comparison.

**Measured A/B (2026-12-03, RTX 5060 Ti, release CUDA):**
[`prefill_ab.ps1`](prefill_ab.ps1), 1,401 prompt tokens, 32 greedy completion
tokens, seed 42, context 2,048, CUDA graphs off. Eager first, one warmup and
three measured requests per mode. Rates are medians, in tok/s.

| Checkpoint / weights | Eager prefill | Batched prefill | Prefill speedup | Eager / batched decode | Greedy SHA-256 (both modes) |
|---|---:|---:|---:|---:|---|
| `qwen3.8_27B_3bpw` / packed | 17.5 | **86.3** | **4.93×** | 14.84 / 16.85 | `DA040773…B48D6B` |
| `qwen3.8_2` / folded FP16 | 74.9 | 199.2 | 2.66× | 60.72 / 60.94 | `785B63CF…0830FF` |
| `qwen3.5_2_4bpw` / folded FP16 | 74.6 | 196.9 | 2.64× | 59.88 / 57.67 | `D8189F22…E8C1ED` |

*Acceptance:* Met. Batched 27B prefill was **5.1×** its decode rate, exceeding
the 3–4× target. All 18 measured requests matched their checkpoint's greedy
reasoning + content hash. Both folded-FP16 controls retained their batched
prefill gain, with overlapping decode ranges across modes. The 27B eager
prefill varied from 14.8 to 17.9 tok/s; batched prefill stayed at 86.0–86.4
tok/s. These results made packed batching the default for eligible CUDA
models, independent of the eager decode precision. By operator preference,
packed weights are now the CUDA default. Folded FP16 remains an explicit CUDA
option and the default on non-CUDA GPUs.

**Combined-defaults smoke check:** On the same 1,401-token prompt, with no
feature overrides and one warmup, the 27B selected packed batching plus eager
FP16 and reached 86.3 prefill / 17.84 decode tok/s. The two folded-FP16 2B
checkpoints reached 199.9 / 61.28 and 198.7 / 64.23 tok/s, respectively. All
six smoke requests (including warmups) matched their prefill A/B hashes.
These single samples verify dispatch and output, not a new speedup estimate.

#### v0.10.2 packed 27B flag sweep

**Measured 2026-12-04:** release tag `v0.10.2` on the RTX 5060 Ti (driver
621.14), `qwen3.8_27B_3bpw`, packed weights, 2,048-token context, one instance,
greedy, seed 42, thinking off. Each configuration used a fresh server and a
warmup excluded from timing. The screen used a 45-token prompt with two runs
of 32 generated tokens per decode configuration. Batched candidates also ran
one 1,401-token prompt. Confirmation used three repeats per shortlisted mode:
45 prompt / 64 generated tokens for decode, and 1,401 prompt / 32 generated
for prefill. Rates below are server tok/s medians; the eager prefill control
was sampled once. Startup and warmup were excluded from the rankings.

| Confirmed configuration | Long prefill | Short decode |
|---|---:|---:|
| Default: batched prefill, eager FP16, automatic GEMV geometry | **86.5** (84.1–87.0) | 18.30 (18.28–18.33) |
| FP16 with `EXLLAMA_PACKED_GEMV_CFG=0` (narrow) | 86.2 (83.5–87.2) | **18.33** (18.26–18.35) |
| `EXLLAMA_PACKED_FP16_ACTIVATIONS=0` (FP32, auto geometry) | 86.4 (82.7–86.5) | 17.61 (17.60–17.63) |
| `EXLLAMA_PACKED_INT8=1` + `EXLLAMA_PACKED_FP16_ACTIVATIONS=1` (INT8 `sq`) | Batching disabled | 17.89 (17.87–17.90) |
| `EXLLAMA_PACKED_BATCHED_PREFILL=0`, eager FP16 | 18.5 (single run) | — |

All confirmed outputs matched the default hash for the same workload. The
batched default was **4.7×** the eager prefill control. Forced-narrow decode
had the highest confirmation median by 0.03 tok/s (0.16%), but its range
covered the auto configuration's range, and auto led the screen. **Keep the
stock packed CUDA settings for both phases.** In this workload the standard
batched candidates use the same prefill path regardless of eager activation
precision; their small prefill differences do not establish an opt-in win.

In the wider screen, forced-wide GEMV decoded at 17.77 / 17.05 tok/s
(FP16 / FP32 eager activations), and GEMM FP16 output alone reached 17.68 tok/s
with batching off. INT8 `sq` with FP32 reached 17.81 tok/s; cooperative INT8
reached about 5.3 tok/s in either precision. Exact and exact+DP4A were about
1.09 tok/s; exact FP16 and both DP4A variants changed the greedy hash, and
DP4A hashes differed between repeats. The graph probe completed four tokens
at 0.11 tok/s; the fused-disabled probe timed out at 110 seconds. Neither
probe is ranked against the full decode runs.

### CUDA-graph decode path — IMPLEMENTED (2026-12-03)

**Goal:** capture the per-token decode forward as a CUDA graph and replay it
per token (like upstream's `EXL3_GRAPHS`), with the ungraphed path as fallback.

**Approach (works with candle 0.11.1, no static-workspace rewrite):** a
persistent `GraphCtx` (token/position/`t_range`/`gdn_ids` allocated once),
every intermediate kept alive in `ctx.keep` (no `cuMemFreeAsync` nodes), the
default stream pool's `RELEASE_THRESHOLD` raised to `u64::MAX` so blocks are
retained across replays (`retain_default_mempool`), `disable_event_tracking()`
held for the graph's lifetime (re-enabled on drop), `enable_cuda_graph_htod_cache()`
across warmup+capture, and capture serialized across instances via
`GRAPH_CAPTURE_LOCK`. Position-dependent ops (RoPE gather, KV/GDN row scatter,
causal mask, circular-conv window) read the persistent `ctx.pos`/`ctx.token`
and are patched with `const_set` before each replay.

**Packed replay follow-up (experimental):** the 27B host log confirms capture
completed but graph launch returned `CUDA_ERROR_INVALID_VALUE`. Packed graphs
now retain the normal packed kernel dispatch and use `AUTO_FREE_ON_LAUNCH` to
address possible live graph allocations between replays. Dense graphs retain
flags `0`. The capture token uses the executed warmup logits rather than the
unexecuted graph output. Upload errors are logged and disable graph capture for
that runner. The CUDA packed GEMM regression exercises two changed inputs on
one graph. Acceptance still requires the CUDA regression and full packed 2B
and 27B A/B: matching greedy SHA, repeated replay, peak VRAM, and decode tok/s.
Host follow-up: CUDA suite passed (178 passed, 12 ignored), including two
packed GEMM replays. The 27B packed A/B no longer returned the launch error,
but graph decode ran at 0.10 tok/s (23 tokens before the request deadline),
versus 15.78 tok/s (64 tokens) eager. Both reported `finish_reason=length`:
the graph run hit the 300-second request deadline, while eager reached the
64-token cap. Output parity and peak VRAM were not
established. Do not enable this for 27B production; the next implementation
needs preallocated workspaces to avoid graph allocation churn.

**Measured (RTX 5060 Ti, 2026-12-03, `graph_ab.ps1`, 64-token greedy):**
baseline vs graph tok/s — 8 bpw: 57.30 → 57.60 (+0.5%); 4 bpw: 57.25 → 58.70
(+2.5%). Greedy output matched the ungraphed path on both dense 2B
checkpoints (matching SHA256). See above for the separate 27B packed run.

**Action:** shipped on `main` (`graphs_enabled`, `graph_forward`/`forward_token_graphed`/
`try_capture_graph`, `GraphCtx`/`DecodeGraph`/`SendGraph`, `GRAPH_CAPTURE_LOCK`,
`retain_default_mempool`). Keep graphs opt-in: a follow-up folded-FP16 Qwen3.8 2B
request (1,401 prompt tokens, context 4,096) captured successfully but failed
on replay at position 1,403 with `CUDA_ERROR_INVALID_VALUE`. This blocks
promoting the earlier 2B speedup to a default. `EXLLAMA_CUDA_GRAPH=1` requests
experimental graph replay; `graph_ab.ps1` (`-Mode graph|baseline`) is the A/B
harness.
