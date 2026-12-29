# Staged Qwen4 QSA selection screen (predeclared)

Oracle: ExLlamaV3 commit `01194eba7a506a160ec9e05c8e172f2361a0b519`, `architecture/qwen4_exp.py` and `modules/qsa_indexer.py`, specifically `block_scores`, `token_mask`, and `select_indices_ref`. This is a test-only component, not decoder or device-kernel parity. No model or GPU is needed. Projection, key pooling, normalization, RoPE, cache and sparse attention are excluded.

Inputs are synthetic already-projected/normalized/roped queries and already-pooled keys, stored as FP16 upstream and promoted to FP32 for einsum. Rust receives the exact FP16 values widened to f32; it computes dot products, per-head ReLU, head sum and 1/sqrt(head_dim) in f32. Outputs are FP32 scores and int32 token indices with -1 padding to `ceil((block_topk*4+3)/32)*32`. Only ratio 4 and positive budgets divisible by 4 are accepted in this staged slice; other configurations are rejected, not claimed unsupported by upstream. Queries use logical positions, no padded input sequences; each sequence has a contiguous history starting at zero. A query at p sees floor((p+1)/4) complete blocks plus the visible portion of the incomplete block. Selection orders blocks by decreasing score; indices within each block and tail are ascending. The nonpaged reference adds batch * batch_stride to valid indices. This is output-slot padding, not padding of batched inputs.

Predeclared fixture matrix: CPU PyTorch, FP16 inputs, FP32 scores, int32 output, bsz=2, heads=2, dimension=2, ratio=4, budget=4, 3 complete pooled blocks, past_len=1, seq=10, batch_stride=13. Inputs are exact binary fractions and must yield a unique top visible score whenever selection matters. Cover no completed block, block boundary, incomplete tail, competing blocks, future pools masked, and batch offsets. Record full inputs, scores, mask, indices, versions and source digest. Scores must match `abs(error) <= 0.00001 + 0.00001*abs(reference)`; mask and padded int32 indices must match exactly. Ties at the selection boundary are deliberately excluded: PyTorch topk tie ordering is not guaranteed and this slice does not claim tie parity. Multiple selected blocks are also outside this first captured matrix; handwritten checks cover their local ordering only. No parity claim until actual capture and Rust replay pass.

Capture: with PyTorch installed, run `python tests/qwen4_upstream_qsa_fixture.py --upstream /tmp/qwen4-upstream --output tests/golden/qwen4_qsa.json`. The generator verifies the exact indexer and architecture source hashes against the pin and compiles the three actual upstream reference method ASTs unchanged into an isolated class. This avoids package imports that would build CUDA extensions; no model weights or GPU are used. Other upstream files are not verified or executed. The hashes verify those two source files, not a whole checkout or a compiled extension.

Captured on Windows CPU with PyTorch `2.14.1+cu130`, CUDA hidden. Fixture SHA-256 `b5e50ae04ee7b7b1a3a390fa2112776b9a30d37cb71c5d9d992ed91377798cf4`; generator SHA-256 `8e4a23beba8fc35f06b630a7f9a474f4ce520af906a307db191e1ab59d50eae6`. The original capture used the earlier generator revision; the current generator
SHA-256 is `93467ca8b1e76bf5978a97a5bf187960e2e663038b34de7589f1472a2c192446`.
A separate predeclared mixed-heads screen uses non-integer FP16 values, positive
contributions from both heads, a negative dot suppressed by ReLU, and unique
selection cutoffs. The pinned CPU reference fixture
`qwen4_qsa_mixed_heads.json` has SHA-256
`3724aca3e0050b6b74df36db567b3fb4c7941920e308a0113287fcbd5ae70a41`;
its Rust scores, masks and indices pass the same predeclared bounds. The JSON
records Python executable and PyTorch extension binary hashes; these do not verify the entire PyTorch installation. Rust's fixture test checks all scores, masks and padded indices against this single synthetic CPU matrix. Handwritten checks are independent and are not oracle evidence. This screen does not qualify GPU kernels, non-FP16 inputs, other score/tie geometries, the decoder, or production dispatch.

## Experimental cached eager decoder

Separate from the CPU fixture replay, the experimental single-sequence decoder
follows the pin's cached eager `modules/attn.py` and `modules/qsa_indexer.py`,
`modules/attention_fn/qsa_triton.py`, and `exllamav3_ext/{rope,activation,dsa_topk}.cu`
(with the half sigmoid in `activation_kernels.cuh`). On the dense side of
that threshold the new Q/K and eager output-gate staging is opt-in via
`EXLLAMA_QWEN4_CPU_STAGING=attention` (or `all`); the full-checkpoint gate
has not qualified it. The sparse path itself is still experimental:

- Q/K/V and indexer projection outputs cross FP16 boundaries; the output
  projection remains FP32. Main Q/K use the BF16-weight branch arithmetic of
  fused RMSNorm/RoPE: widen the stored weights without further quantizing,
  apply the norm in FP32, round to FP16, rotate with FP32 sin/cos and store
  FP16. The Rust vector loader does not retain the checkpoint dtype needed to
  select the separate upstream FP16-weight norm branch.
- Cached indexer query norm and pooled-key norm use an explicit FP16 weight
  copy, then add the weight offset and normalize in FP32, and store FP16.
  The query rotation uses FP32 sin/cos as in native RoPE. The pooled key uses
  the FP16-rounded FP32 mean of the raw FP16 keys, and rotates the FP16 norm
  output at the block start with FP16 coefficients and half arithmetic. Rust
  recomputes complete pools on demand; it does not emulate paged plane writes.
- The decoder's selector is separate from the CPU fixture selector. At FP32
  score precision, native `dsa_topk` emits pools above the cutoff in input
  order, then cutoff ties in input order up to the budget. This is not a
  descending score sort. Rust follows the default eager score tiling and
  candidate merge, expands the selected pools in that order, and appends the
  incomplete tail at the full budget offset. The fixtures and their tie
  rejection are unchanged.
- Attention and the gated result cross distinct FP16 boundaries. The eager
  sigmoid models half exp/add/reciprocal and half multiplication with host
  arithmetic. Sparse P·V keeps an FP32 denominator and stages unnormalized
  softmax numerators in FP16, but uses one global maximum instead of Triton's
  tiled online reductions. CPU matmuls, reductions, transcendental functions
  and RoPE contraction are not CUDA-exact. No simulated KV quantization,
  graph/union kernel behavior, or sparse decoder parity is claimed. In
  particular, the cached block-combine kernels may apply the gate in FP32
  before the first output store, unlike the eager FP16 sigmoid path.

The focused model-free tests distinguish native cutoff compaction from rank
sorting, check a tie across score tiles, distinguish FP32 scores that would tie
after FP16 conversion, and exercise the indexer pool's rounding stages. A
future device capture should record raw and pooled keys, roped index queries,
FP32 scores, selected token order, and pre/post-gate attention on fixed histories
on both sides of the sparse threshold; this document does not establish a new
parity bound.
