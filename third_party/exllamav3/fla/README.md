# Flash Linear Attention AOT kernels

These four Gated DeltaNet forward kernels come from [ExLlamaV3 `896a4f1`][upstream],
which vendors Flash Linear Attention v0.5.2 under the [MIT license](LICENSE).
The Rust launch path is default-on for eligible CUDA text prefill; use
`EXLLAMA_FLASH_LINEAR_ATTN=0` to opt out. See the
[architecture guide](../../../docs/architecture.md#device-resident-qwen35-forward).

[upstream]: https://github.com/turboderp-org/exllamav3/tree/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/vendor/fla

## Packaged layouts

All bundles have 16 key heads and 128-dimensional key and value heads.
Dispatch matches all four shape fields in the checkpoint config and loads
only that layout's modules. The server still uses 32-token prefill chunks.

| Value heads | Qwen3.5 layout |
|---:|---|
| 16 | 0.8B and 2B |
| 32 | 4B and 9B |
| 48 | 27B |
| 64 | 122B-A10B and 397B-A17B geometry only |

Packaging a value-head geometry does not enable MoE checkpoints. For example,
the Qwen3.5 35B-A3B's 32-value-head geometry is packaged, but its MoE decoder
is not implemented. See the [compatibility matrix](../../../IMPROVEMENT_PLAN.md#first-milestone-versioned-compatibility-matrix)
for decoder status.

## Regenerate

On Linux, use a scratch virtual environment with `triton==3.9.0`. No GPU or
PyTorch is needed to regenerate; the wheel supplies `ptxas`. Use a checkout
of ExLlamaV3 at `896a4f1213ce48138cc5837a6417d41cf5d4bf33` with LF source
files. From the exllama.rs root:

```sh
dir=third_party/exllamav3/fla
for heads in 16 32 48 64; do
  suffix="_hv${heads}"
  if [ "$heads" = 32 ]; then suffix=""; fi  # retain the original bundle filenames
  for stage in solve wy state output; do
    stem="$stage"
    if [ "$stage" = solve ]; then stem=kkt; fi
    artifact="gdn_${stem}${suffix}_sm80"
    python "$dir/generate_kkt_ptx.py" /path/to/exllamav3 \
      "$dir/$artifact.ptx" --kernel "$stage" --value-heads "$heads"
    ptxas -arch=sm_80 "$dir/$artifact.ptx" -o "/tmp/$artifact.cubin"
  done
done
```

The generator checks the upstream source hashes and extracts the unchanged
kernel and its `exp2` helper. It substitutes explicit compile-time choices for
upstream's device discovery, autotuning, and PyTorch launch wrapper. The
specializations use grouped heads, BF16 keys/beta/output, FP32 log2-prefix
gates, 16-byte aligned pointers, and a runtime token count. The fixed tiles
use two stages and no global or profiling scratch; the launch still passes
two null scratch parameters in Triton 3.9's ABI. The checked-in PTX targets
generic `sm_80` (PTX 8.6); passing `--sm 120` and a temporary output path
probes native `sm_120a` codegen (PTX 8.8)
without adding another artifact to the Rust build.

| Stage | Warps | Dynamic shared bytes | Grid (one request) |
|---|---:|---:|---|
| Fused KKT solve | 4 | 3,072 | tiles × value heads |
| WY reconstruction | 4 | 24,576 | tiles × value heads |
| State scan (BV=32) | 2 | 41,220 | value blocks × value heads |
| Output (BV=64) | 4 | 24,576 | value blocks × tiles × value heads |

## Run on a CUDA device

Use the normal [`gpu-cuda` toolchain](../../../docs/testing.md#rust-checks),
with a driver supporting PTX 8.6. The test binary uses the checked-in PTX with
Candle's CUDA stream; it does not import Python, PyTorch or Triton.

```sh
cargo test --locked --release --features gpu-cuda cuda_fla -- --ignored --nocapture --test-threads=1
```

For each bundle, one test checks the inverse against an independent FP64
triangular solve. The other compares the complete Candle scan with the
existing FP32 recurrence, including a nonzero starting state, partial tiles,
split prefill, and the first decode step. The tests reuse the CUDA device
across layouts to exercise separate module cache keys. Both release tests
passed on the Windows RTX 5060 Ti (driver 621.14). A separate direct CUDA
launch of the 32-value-head bundle matched upstream JIT outputs and final
states bit for bit at 32, 137 and 513 rows. This check uses normalized inputs
to isolate the packaged kernels from the Rust model's preprocessing.

Separately, a direct CUDA launch of the same packaged solver was compared with the pinned
upstream `chunk_gated_delta_rule_fwd_intra` JIT path (Triton 3.9.0, PyTorch
2.14.1+cu130) on the same synthetic input tensors. All 2,048 BF16 elements
at `T=1` and all 198,656 at `T=97` matched exactly. This does not imply
bit-for-bit parity across other inputs or GPU architectures. Real-device
validation to date is on the RTX 5060 Ti.

## Real-model end-to-end A/B

Use an ExLlamaV3 development environment with CUDA PyTorch and Triton, and an
EXL3 Qwen3.5 checkpoint with 16 key heads, 32 value heads, and 128 key channels.
This opt-in script changes **only** the fused solve launch inside upstream's
prefill; all other model operations remain upstream. The Rust server is not
involved. It replays the upstream baseline first to check determinism, then
compares the first decode logits and 15 subsequent steps at identical token
prefixes. `--check-tiles` also compares both solves on the same real activations.

```sh
python tests/check_fla_aot_prefill.py /path/to/qwen3.5_9B_4.0bpw --check-tiles
```

On the Windows RTX 5060 Ti with ExLlamaV3 1.6.7 and Triton 3.9.0, the
checked-in AOT artifact matched upstream's autotuned JIT bit for bit:

| Prefill tokens | AOT launches | BF16 solve elements matched | Exact decode logit rows | Matching greedy picks |
|---:|---|---:|---:|---:|
| 513 | 24 × 513 | 25,214,976 / 25,214,976 | 16 / 16 | 16 / 16 |
| 2,177 | 24 × 2,048 + 24 × 129 | 107,003,904 / 107,003,904 | 16 / 16 | 16 / 16 |

The native `sm_120a` variant also matched the normal JIT and a fixed JIT
reference (run with `--fixed-jit` to pin `BK=32`, four warps, two stages,
PTX 8.8 and FP fusion on). The initial FP32-beta artifact matched the greedy
picks but drifted by 0.5752 and 0.6367 in the maximum decode logit. The drift
reproduced with FP32-beta artifacts from both Triton versions even though the
input widening itself is exact; matching the JIT's FP32-beta specialization
removed it. BF16-beta artifacts from both versions matched the normal JIT.
Thus the important difference on these fixtures was the beta input dtype the
compiler specialized for, not AOT loading or the compiler version alone.
This validates one kernel and one GPU architecture, not Rust server prefill.

### Warmed throughput A/B

```sh
python tests/check_fla_aot_prefill.py /path/to/qwen3.5_9B_4.0bpw \
  --benchmark-pairs 6 --lengths 513 2177 6657
```

On the same Windows RTX 5060 Ti (driver 621.14), the benchmark used the
checked-in generic PTX and upstream's normal autotuned JIT. Each length used
one warmup per arm, then six timed pairs with alternating JIT-first/AOT-first
order on the same loaded model. Prefill wall time was device-synchronized;
decode was timed separately for 16 steps, including the same logit copies in
both arms. Per-tile comparisons were disabled during timing.

| Prefill tokens | Prefill tok/s, JIT → AOT | Change | Decode tok/s, JIT → AOT | Peak Torch-allocated MiB (both) |
|---:|---:|---:|---:|---:|
| 513 | 2,628.58 → 2,605.11 | −0.89% | 66.18 → 66.10 | 5,432.1 |
| 2,177 | 3,798.92 → 3,774.00 | −0.66% | 65.88 → 65.83 | 5,589.0 |
| 6,657 | 3,917.49 → 3,888.92 | −0.73% | 64.37 → 64.34 | 6,044.0 |

Every measured decode logit row and greedy pick matched. Peak allocation is
PyTorch's allocator metric during prefill, not board-level VRAM. AOT was
slightly slower in this sample; this includes the test wrapper and compares a
fixed compiled kernel with the normal JIT tuner. It does not isolate kernel
latency or predict performance of a full Rust FLA port.

Adding `--include-recurrent` runs a third arm. It uses upstream's fused CUDA
recurrent Gated DeltaNet kernel for **the whole prompt**, without FLA. All
projections, convolution, full-attention layers (including FlashAttention),
and decode stay on the same upstream paths. The harness verifies zero FLA
launches in that arm. Each length used six rounds, one per ordering of the
three warmed arms.

| Prefill tokens | No FLA (tok/s) | JIT FLA (tok/s) | AOT FLA (tok/s) | JIT FLA vs no FLA |
|---:|---:|---:|---:|---:|
| 513 | 2,138.45 | 2,632.44 | 2,617.79 | +23.10% |
| 2,177 | 2,640.69 | 3,783.49 | 3,754.26 | +43.28% |
| 6,657 | 2,674.99 | 3,888.39 | 3,873.39 | +45.36% |

AOT was 0.39–0.77% slower than JIT in this rerun and bit-exact against it.
Without FLA, all 16 greedy picks matched at each length on the common decode
prefixes, but maximum logit deltas vs FLA were 0.6445, 0.4492 and 0.4844
respectively. The recurrent arm was bit-exact against its own warmed result.
Decode throughput differed by less than 0.4% between arms within each length;
peak Torch allocations remained 5,432.1 / 5,589.0 / 6,044.0 MiB across all arms.
