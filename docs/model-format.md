# EXL3 format and Qwen3.5 decoder math

Implementation reference for [`src/exl3.rs`](../src/exl3.rs), [`src/model/qwen35.rs`](../src/model/qwen35.rs) and [`src/gpu.rs`](../src/gpu.rs). Configuration values below are examples, not loader defaults.

## EXL3 storage

### Container
- Standard **safetensors**: `u64 LE header_len` + JSON header + raw tensor bytes (no magic bytes). Data offsets are relative to the end of the declared header; the JSON header may contain trailing whitespace.
- Sharded: `model-00001-of-0000N.safetensors` + `model.safetensors.index.json` (`weight_map` dict), or single `model.safetensors`.

### Per quantized linear `<name>`
| Tensor | Dtype | Shape | Meaning |
|--------|-------|-------|---------|
| `<name>.trellis` | I16 | `(k/16, n/16, 16*K)` | Packed tail-biting trellis |
| `<name>.suh` | F16 | `(k,)` | Input sign/scale vector |
| `<name>.svh` | F16 | `(n,)` | Output sign/scale vector |
| `<name>.bias` | F16 | `(n,)` | Optional bias |
| `<name>.mcg` / `<name>.mul1` | I32 scalar | — | Codebook marker (presence only) |
| `<name>.su` / `<name>.sv` | I16 | legacy | Packed ±1 signs (fallback) |

`K = trellis.shape[-1] / 16` (integer, or half-integer for MUL1 only). `k = 16*tiles_k`, `n = 16*tiles_n`.

### Codebook selection
- Neither `mcg` nor `mul1` → **3INST** (cb=0)
- `mcg` present → **MCG** (cb=1)
- `mul1` present → **MUL1** (cb=2)

### Codebook decode (16-bit idx → fp16 bits)
- **3INST:** `x = (idx*89226354 + 64248484) & 0xFFFFFFFF; x = (x & 0x8FFF8FFF) ^ 0x3B603B60; value = half(lo16(x)) + half(hi16(x))`
- **MCG:** `x = (idx*0xCBAC1FED) & 0xFFFFFFFF;` then same LOP3 + sum.
- **MUL1:** `x = (idx*0x83DCD12D) & 0xFFFFFFFF; bsum = byte0+byte1+byte2+byte3(x); h = 1024+bsum; value = fma(half(h), half(0x1EEE), half(0xC931))` (range ≈ ±3.45).
- The mask/XOR is integer arithmetic. The half add and FMA run in f32 and round once to fp16 (`half_add`, `half_fma`).

### Trellis packing/unpacking

- A 16×16 tile = ring of 256 positions. Position `i` advances the bitstream by `D(i)` bits: `D(i)=K` (integer) or `KA + ((0xAAAA >> (i&15)) & 1)` (half-integer, MASK=0xAAAA). `S(i) = inclusive prefix sum of D`. Ring holds `R = 256*K` bits.
- Position `i`'s 16-bit codeword = ring bits `[S(i)-16, S(i))`, MSB-first, wrapping mod R. Integer case: `S(i) = (i+1)*K`. Half case: `S(i) = (i>>4)*bpb + ((i&15)+1)*KA + ((i&15)+1)/2` with `bpb = 16*KA+8` (integer division). The current position contributes its `KA` bits: omitting the `+1` in its multiplier breaks half-rate tiles (`half_rate_window_matches_upstream_unpack`).
- Packed: ring as 32-bit words, bit 0 at MSB of word 0, stored LE as pairs of uint16 (`word = packed[2w+1]<<16 | packed[2w]`).
- Tile element order: `tile_perm(i)` for `t=i>>3, j=i&7`: `r = (t&3)*2 + (j&1) + (8 if j&2 else 0)`, `c = (t>>2) + (8 if j&4 else 0)`; the row-major offset is `16*r + c`. The permutation is tested against the reference.

### Dequant pipeline (`dequant_linear`)
1. Unpack all tiles → `W_hat` `(k, n)` in rotated basis: `W_hat[16*tk+r, 16*tn+c] = decode(window(tile_perm⁻¹...))`.
2. `W1 = H_k @ W_hat` (Hadamard on each 128-row block, scaled `1/sqrt(128)`).
3. `W2 = W1 ⊙ suh` (broadcast over columns, i.e. scale each row by suh[i]).
4. `W3 = W2 @ H_n` (Hadamard on each 128-column block).
5. `W4 = W3 ⊙ svh` (scale each column by svh[j]).
6. Transpose `(k,n) → (n,k)` and store as `Matrix` for `matmul_t`.
- **Note:** `(A ⊙ suh) @ H_n == (A @ H_n) ⊙ suh` (row scaling commutes with right-multiply), so the order of suh vs H_n is not a bug.
- Reference: `tests/testlib/trellis.py` in turboderp-org/exllamav3. Ground-truth codebook values tested in `exl3.rs::tests`.

### Tensor name conventions
- Text-only: `model.embed_tokens.weight`, `model.layers.{i}.*`, `lm_head.weight`, `model.norm.weight`.
- Multimodal (`Qwen3_5ForConditionalGeneration`): text model nested under `model.language_model.*`; **vision under `model.visual.*` (loaded by `--vision`)**; `lm_head.weight` still top-level.
- `Qwen35::w()`/`v()` handles both via prefix-first-then-bare resolution.

---

## Qwen3.5 decoder math

### Config (9B)
`hidden_size=4096`, `num_layers=32`, `num_attention_heads=16`, `num_key_value_heads=4`, `head_dim=256`, `intermediate_size=12288`, `full_attention_interval=4`, `attn_output_gate=true`, `linear_conv_kernel_dim=4`, `linear_key_head_dim=128`, `linear_num_key_heads=16`, `linear_num_value_heads=32`, `linear_value_head_dim=128`, `rms_norm_eps=1e-6`, `vocab_size=248320`, `rope_theta=1e7`, `partial_rotary_factor=0.25`, `tie_word_embeddings=false`.

Layer types come from `config.layer_types`; without it, full attention uses `(i+1) % full_attention_interval == 0`. The sample interval is 4. Full attention at layers 3,7,11,15,19,23,27,31.

### Per layer
`x = x + Attn(RMSNorm(x))`; `x = x + MLP(RMSNorm(x))`. No residual scaling. All linears bias-free.
Final: `x = RMSNorm(x)`; `logits = lm_head(x)`.

### RMSNorm (zero-centered, Qwen3 style)
`out = x * rsqrt(mean(x²)+eps) * (1 + weight)` — weight initialized to 0. Used for input/post/final norms and q_norm/k_norm (per head). Computed in fp32.

### Full attention (GQA)
- `q_proj: 4096→8192`. Output is **interleaved per head**: head h occupies `[h*512 .. h*512+512)`, with **query in first 256 dims and gate in last 256 dims**. (The earlier assumption "all queries then all gates" was WRONG — verified from `torch.chunk(q_proj(...).view(..., -1, head_dim*2), 2, dim=-1)`).
- `k_proj: 4096→1024`, `v_proj: 4096→1024`, `o_proj: 4096→4096`.
- q_norm/k_norm applied to each 256-dim head **before RoPE**.
- Partial RoPE: rotary dim = `int(256*0.25) = 64`; rotate-half layout on first 64 dims; theta=1e7. For text-only positions, all mRoPE axes use the same position ID; ordinary partial RoPE still applies.
- Scale = `1/sqrt(256)`, including when YaRN is active. GQA grouping: `nh/nkv = 4` q-heads per kv-head.
- **YaRN context extension (G6a):** supports legacy `rope_scaling` and unified `rope_parameters`. Upstream derives the factor from checkpoint `max_position_embeddings / original_max_position_embeddings` when an original length is given; otherwise it reads `factor`. `--rope-scale <F>` overrides the factor (`1` disables YaRN). `--context-size` separately sets capacity. The correction ramp defaults to `beta_fast=32`, `beta_slow=1`, `truncate=true`. The sin/cos coefficients use checkpoint `attention_factor`, or `1 + 0.1*ln(F)` for `F > 1`; the unrotated tail and GQA score scale are unchanged. Qwen3.5 does not use DeepSeek's `mscale_all_dim` fold.
- `attn_output *= sigmoid(gate)` after attention, before o_proj.

### Linear attention (Gated DeltaNet)
- Separate projections: `in_proj_qkv: 4096→8192` (=2048+2048+4096, order **query, key, value**), `in_proj_z: 4096→4096`, `in_proj_b: 4096→32`, `in_proj_a: 4096→32`.
- Depthwise `conv1d`: kernel 4, left-pad 3, SiLU, on the full 8192-dim qkv before splitting. Weight shape `(conv_dim, 1, 4)` → flattened channel-major (`cw[c*4+j]`).
- Per head (fp32): `q̂ = l2norm(q)`, `k̂ = l2norm(k)` (with `+1e-6`), `q̂ /= sqrt(128)`. Repeat q/k heads 2× (16→32) to match value heads.
- `g = -exp(A_log) * softplus(a + dt_bias)`; `beta = sigmoid(b)`.
- State `S` shape `(value_heads, key_dim, value_dim)` = `(32, 128, 128)` in this example, zero-init. Per token: `S *= exp(g)`; `mem = Sᵀ @ k̂`; `S += k̂ ⊗ ((v - mem)*beta)`; `o = Sᵀ @ q̂` (uses UPDATED state).
- **FP16 recurrent state (G6b):** `--recurrent-state-dtype` defaults to `fp16` on GPU, storing GDN state in FP16 on CPU and GPU. Convolution history uses FP16 on native CPU and BF16 on the device backend. CUDA updates the BF16 ring directly with FP32 accumulation; unsupported devices use the Candle fallback. RAM and SSD KV offload preserve BF16 history bits without converting the dtype. The update computes in FP32 and rounds once on write-back, with no persistent FP32 mirror. On eligible CUDA 128×128 GDN layers, the upstream fused scan holds the state slice in FP32 registers; other layouts use transient FP32 workspace. Device FP16 mode supports batched prefill, ragged decode batching, and non-graphed batched speculative verification. Eligible CUDA ragged batches pack per-lane state into a temporary per-layer FP16 pool, run one slot-indexed recurrent scan, then copy independent states back; unsupported layouts still scan per request. Eligible CUDA short prefill chunks use the fused recurrent scan; long chunks use Flash Linear Attention with temporary FP32 state. Verification rounds once at the committed block boundary; accepted-prefix rollback uses a fused CUDA replay kernel (FP32 registers, one rounding) on CUDA and a Candle loop elsewhere. Set `EXLLAMA_CUDA_GRAPH=1` to opt into single-token CUDA replay on supported 128×128 GDN layouts with contiguous FP16 KV. The BF16 convolution ring and FP16 recurrent state are updated in place without retained FP32 mirrors. Target-layer verification graphs remain disabled in this mode. Use `--recurrent-state-dtype fp32` for the FP32 reference path. The convolution ring is stored row-major circular (a deliberate divergence from upstream's channel-major shifted window); the fused kernels read it accordingly.
- Output: `RMSNormGated(o, z, norm.weight)` = `norm(o) * w * silu(z)` (weight init ones), then `out_proj: 4096→4096`.

See the [G6 validation results](../IMPROVEMENT_PLAN.md#g6--decoder-math-and-state-parity-m)
for the long-context YaRN comparison and the matched 9B/27B recurrent-state
runs. Compact storage reduces persistent state per lane, not necessarily
peak device memory. Opt-in compact CUDA graph decode passed the recapture
fixture and matched 2B eager A/B; disable graphs when comparing recurrent
state dtypes. See [G5](../IMPROVEMENT_PLAN.md#g5--decode-graphs-batch-scale-and-aot-attention-l)
for remaining graph validation.

## Vision tower

`--vision` loads `model.visual.*` independently of the text weights. The
checkpoint must provide a vision configuration and matching tokenizer marker
IDs. Image preprocessing reads `preprocessor_config.json` when present.
Merged vision embeddings replace image pad tokens; the text decoder uses
separate temporal, height, and width rotary coordinates for image rows. The
tower follows upstream's config-driven `Qwen3VLVisionModel` design across the
Qwen vision family. `deepstack_visual_indexes` adds `deepstack_merger_list.N`
taps (spatial shuffle, post-shuffle norm, tanh GELU); their rows are added to
the decoder residual after the matching early layers.

### Multi-token prediction (MTP)

`--mtp` requires a positive `mtp_num_hidden_layers` in the text config and
`mtp.*` weights in the checkpoint or its `mtp.safetensors` sidecar. Dedicated
MTP embeddings are not supported. The draft head normalizes and combines
an accepted token's shared embedding with the preceding target hidden state
through `mtp.fc`, applies the draft layers, then uses the shared language
model head. Without `--mtp`, the draft weights are not loaded.

For eligible CUDA packed models, explicit `--mtp` defaults to guarded batched
verification and target graphs. Set `EXLLAMA_MTP_PACKED_VERIFY=0` for eager
verification or `EXLLAMA_MTP_VERIFY_TARGET_GRAPH=0` for ungraphed packed
verification. The memory guard and adaptive draft policy stay on; the original
EXL3 weights are not requantized. See the
[architecture guide](architecture.md#architecture-dispatch-and-weight-loading)
for eligibility, runtime buffers and fallback rules.
