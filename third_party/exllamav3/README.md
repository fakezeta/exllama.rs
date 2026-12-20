# Vendored ExLlamaV3 GEMV device code

Source: [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3),
commit `8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0`, MIT licensed (see `LICENSE`,
copyright (c) 2025 Turboderp).

Only the CUDA device headers needed by the small-m GEMV kernel are vendored.
The host-side PyTorch extension code is **not** included, so this tree has no
libtorch or Python dependency. The upstream kernel body is kept intact except
for three clearly marked exllama.rs local patches:

1. `exl3_gemv_kernel.cuh`: `dq8_regs_8bits`, a register-only 8 bpw window
   extractor (`bits == 8` instances). The earlier attempt to use the
   `SMEM_STAGE`/`dq_dispatch` path for 8 bpw caused an illegal shared-memory
   access and was replaced by this path.
2. A `COOP` template parameter (default `true`): the 8 bpw instances use
   `COOP = false` to skip the two `grid.sync()` stages, which deadlocked on the
   RTX 5060 Ti for that instance. The caller then runs the two Hadamard stages
   with the existing candle kernels.
3. `exl3_kernel_map.cuh` and `util.cuh` are trimmed to the declarations the
   kernel needs (the originals contain PyTorch host plumbing).

`exl3_gemv_ptx.cu` only instantiates the template variants exllama.rs uses
(both CFG 0 "narrow" and CFG 1 "wide" geometries) and is compiled by hand with
nvcc to produce the committed PTX at `src/exllamav3_gemv.ptx`. Candle loads
that PTX with its custom-function loader, so normal builds do not need nvcc.
`EXLLAMA_PACKED_GEMV_CFG=0|1` forces a geometry for A/B testing; otherwise
upstream's shape heuristic is used (wide only for large-n/small-k shapes).

To regenerate the PTX on a CUDA host (MSVC x64 `cl.exe` must be first on `PATH`):

```powershell
$env:PATH = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64;' + $env:PATH
& 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\nvcc.exe' `
  -ptx -O3 -std=c++17 -arch=sm_80 -diag-suppress 177 -I third_party/exllamav3 `
  third_party/exllamav3/exl3_gemv_ptx.cu -o src/exllamav3_gemv.ptx
& 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\ptxas.exe' `
  -arch=sm_80 src/exllamav3_gemv.ptx -o /tmp/exllamav3_gemv.cubin
```

To regenerate `src/exllamav3_gemv_f16.ptx`, repeat the commands above with
`-DEXLLAMA_GEMV_HALF_OUTPUT`, the new output filename, and its own `ptxas`
check. That module instantiates `c_fp32=false` for cooperative 2/3/4 bpw GEMV
(CFG0/CFG1). The non-cooperative 8 bpw instances still emit FP32 dot products;
exllama.rs folds the FP16 store into the separate output Hadamard kernel.
These paths are used by the default eager FP16 activation mode for standard
packed CUDA kernels (`EXLLAMA_PACKED_FP16_ACTIVATIONS=0` selects FP32).

Adding or removing a template parameter changes the mangled entry names —
update the name table in `src/fused.rs` whenever the wrapper changes.

The INT8-activation GEMV is vendored as well (`exl3_gemv_int8_kernel.cuh`,
PTX `src/exllamav3_gemv_int8.ptx`, wrapper `exl3_gemv_int8_ptx.cu`). Only the
cooperative, `c_fp32=true`, residual instance is generated for K=1..8 and
half-rates 1.5/2.5/3.5. It supports **mul1 only** and is opt-in via
`EXLLAMA_PACKED_INT8=1`; pass the original (pre-Hadamard) activation because
the kernel performs the input transform itself. `util.h` is a minimal
stand-in for upstream's host-only macros.

The same wrapper also instantiates upstream's per-slice-scale ("sq") kernel at
M=1, `c_fp32=true`, residual: K=1..6 integer and 1.5/2.5/3.5 half rates. This
is a **regular** launch (no `grid.sync()`), so it also runs on vocab-sized
linears (`lm_head`, n=248320) where a cooperative grid cannot be resident, and
is what upstream selects at m=1 by default. `EXLLAMA_PACKED_INT8_SQ=0` forces
the cooperative kernel for A/B testing. Device code is unmodified; only the
template instantiations were added.

The regular GEMM kernel is vendored as well (`quant/exl3_gemm_kernel.cuh`,
`quant/exl3_gemm_inner.cuh`, `quant/exl3_devctx.cuh`, the full
`quant/exl3_kernel_map.cuh` and the PTX wrapper `exl3_gemm_ptx.cu` →
`src/exllamav3_gemm.ptx`). It covers bitrates the GEMV has no instances for:
integer 5/6 and the half-integer 1.5/2.5/3.5 rates (mul1). Only the four
decode (m == 1) shapes are instantiated. This is the **default** path for those
bitrates unless the opt-in INT8 GEMV is enabled.

Two clearly marked local patches apply to the GEMM headers:
1. `quant/exl3_kernel_map.cuh`: `exl3_gemm_smem_bytes_for_shape()` spells out
   the seven shape cases; upstream's macro version splices five shape values
   into a four-argument macro, which MSVC expands into an invalid eight-argument
   call.
2. `exl3_gemm_ptx.cu` only instantiates the templates exllama.rs launches
   (mul1, four decode shapes, fp32 output plus experimental fp16 output);
   no device code was changed.

`src/fused.rs` reimplements upstream's `CoopKernelAutotuner` on the host:
compatible shapes × grid sizes are timed once per shape key with cudarc events
and the fastest config is cached. No torch/disk cache is used. The fp16-output
instances are opt-in via `EXLLAMA_PACKED_F16=1` and measured slower than fp32
output for our f32 forward (16.24 vs 16.33 tok/s on 27B).

Packed prefill uses the same unmodified GEMM device code with upstream shape 5
(`32 × 32 × 128`), sharing decoded weight fragments across 32 token rows.
`exl3_gemm_prefill_ptx.cu` instantiates FP32 output for integer rates 1–8 on
all three codebooks, and for half rates 1.5/2.5/3.5 on mul1. This is separate
from the decode module. To regenerate it, use the commands above with
`exl3_gemm_prefill_ptx.cu` as input and `src/exllamav3_gemm_prefill.ptx` as
output, then assemble that PTX with `ptxas -arch=sm_80`.

Packed MTP verification uses the separate `exl3_gemm_verify_ptx.cu` wrapper
and `src/exllamav3_gemm_verify.ptx`, generated with the same nvcc/ptxas commands.
It instantiates upstream 16-row shapes 1–4 with FP32 output, without modifying
the device headers. Admitted packed verification autotunes by default;
`EXLLAMA_MTP_PACKED_TILE=1|2|3|4|5` pins a shape. Unsupported shapes
fall back to shape 5. Prompt prefill and eager decode keep their own modules.
Like upstream, the CUDA adapter reuses workspace. Unlike upstream's general
workspace, this cache only retains the rotated input for packed verification,
lazily grown up to 256 KiB per Candle CUDA device. Larger inputs use transient
scratch, and outputs remain request-owned.

The default `EXLLAMA_MTP_PACKED_TILE=auto` runs upstream's CUDA QTIP
selection before GEMM. On fallback, it times compatible GEMM shapes 1–5
and caches the winner by Candle CUDA device, rows, codebook and layout.
Unlike upstream's broader GEMM tuner, it keeps the cooperative grid policy
fixed. Use `gemm-auto` to skip QTIP while keeping GEMM tuning, or `4` to
pin the short tile. Expect first-use latency and possible numerical changes.

The QTIP port covers FP32-output verification at 1–4 rows: integer 2/3 bpw
for MCG and Mul1, integer 4 bpw for all codebooks, and half-integer 1.5–3.5
bpw for Mul1. Both dimensions must be divisible by 128. It uses upstream's
architecture/shape heuristic, cached CUDA occupancy, and the unbounded
narrow integer kernel when a full wave fits. With `auto`, `EXL3_GEMV=0`
disables QTIP, `2` forces the upstream size-based split, and `3`/`4` force
narrow/wide. `EXL3_GEMV_SMEM=1` selects shared-memory extraction where the
upstream instance exists. The `gemv` tile override forces the size-based
split and falls back to fixed GEMM. These settings do not change prompt
prefill or eager decode. INT8, upstream's separate FP32-activation path,
ROCm kernels and graph capture are not part of this port. Target-layer graph
support is implemented separately in `src/gpu.rs` through Candle CUDA graphs.

Generate `src/exllamav3_gemv_verify.ptx` from `exl3_gemv_verify_ptx.cu`
with the same nvcc/ptxas commands above.

## Experimental upstream FP32 mul1 GEMV (4 bpw)

`exl3_fp32_gemv4.cu` extracts device helpers from MIT-licensed upstream
`exllamav3_ext/quant/exl3_gemv_fp32.cu` at revision
`01194eba7a506a160ec9e05c8e172f2361a0b519` (source SHA-256
`69af015e7e6fb0e30d1659ac5f9464096e57c4238ae62781d932a661d1d55797`).
The local wrapper instantiates **only** M=1, integer 4-bpw/mul1. It defaults
to `ksplit=1`; `EXLLAMA_UPSTREAM_FP32_GEMV_KSPLIT=1..16` explicitly tests
other splits, capped at the number of input chunks. Unlike upstream's
occupancy-based split and shared workspace, split launches allocate a fresh
zeroed counter/partial workspace per call. It uses a regular launch, one block
per 128 output columns per split, with FP16 input and
FP16 or FP32 output; no Python, PyTorch or nvcc is needed at build or runtime.
The Candle adapter is `src/gpu/upstream_fp32_gemv.rs`. It rejects unsupported
layouts, devices, shapes and storage offsets before launch, falling back to the
existing implementation. An additional presence-based experimental flag,
`EXLLAMA_UPSTREAM_FP32_GEMV_LONG_K=1`, admits only 17408×5120 4-bpw MUL1
projections when the chosen split keeps each slice at 64 or fewer 128-element
chunks (split 3 or higher for that shape). Without both opt-ins, or with an
unsupported split, the original 8192-element input limit and fallback remain.
This does not change grouped, batched, graph, or pair dispatch. The checked-in PTX uses PTX ISA 9.0, so these
experimental imports require an NVIDIA driver capable of JIT-compiling that
version; a CUDA 12 runtime alone does not provide that driver support. A
module-load failure is returned as an error, not treated as a layout fallback. `EXLLAMA_UPSTREAM_FP32_GEMV=1` opts in; it disables
whole-forward CUDA graph replay until capture/recapture is validated. The
FP16 recurrent-state default is unchanged. This is a staged import, **not**
upstream's complete dispatch policy or a default kernel.

The extraction script is development-only and checks the upstream source hash:

```sh
python third_party/exllamav3/exl3_fp32_gemv4_extract.py UPSTREAM/exllamav3_ext/quant/exl3_gemv_fp32.cu third_party/exllamav3/exl3_fp32_gemv4.cu
nvcc -ptx -O3 -std=c++17 -arch=sm_80 -diag-suppress 177 -I third_party/exllamav3 third_party/exllamav3/exl3_fp32_gemv4.cu -o src/exl3_fp32_gemv4.ptx
# Normalize Windows-generated CRLF to LF before recording the PTX hash.
python -c "from pathlib import Path; p=Path('src/exl3_fp32_gemv4.ptx'); p.write_bytes(p.read_bytes().replace(b'\\r\\n', b'\\n'))"
ptxas -arch=sm_80 src/exl3_fp32_gemv4.ptx -o /tmp/exl3_fp32_gemv4.cubin
```

CUDA 13.0/MSVC generated source SHA-256
`0db02956277c07c1ed93f22c2440547485c3a76a2a99233b5cb3ba31579aa753` and PTX
SHA-256 `6e4e7236019fbca2b37b9257a00188b67e7388816bf6c983dd5c457d097fbe02`.
The serial real-CUDA `cuda_upstream_fp32_gemv4_matches_host_and_validates_geometry`
test checks synthetic parity, repeated split workspaces, FP16 rounding and
fail-closed geometry; `cuda_upstream_fp32_gemv4_concurrent_streams_isolated`
checks four independent CUDA streams with separate workspaces and input data.

`exl3_fp32_gemv4_pair.cu` is an experimental narrowed adaptation of the same
revision's `exl3_mgemm_fp32_kernel`: two equal-shaped 4-bpw/mul1 matrices,
FP16 input, FP16/FP32 outputs and explicit split count. It includes the checked
helper extraction above and replaces upstream's device pointer lists with direct
arguments; it does not fuse SiLU or the down projection. It allocates separate
outputs and a per-launch zeroed split workspace. The adapter
(`src/gpu/upstream_fp32_gemv_pair.rs`) is opt-in only: set both
`EXLLAMA_UPSTREAM_FP32_GEMV=1` and `EXLLAMA_UPSTREAM_PAIR_GEMV=1` to try it on
eligible eager single-token gate/up projections. The existing split setting
applies. Unsupported or mixed layouts/codebooks, dense weights, and exact or
INT8 mode retain the existing independent projection path. Whole-forward graph
replay remains disabled by the FP32 GEMV opt-in; grouped decode, batched
prefill and MTP verification keep their existing paths. This is not a default
or a complete upstream dispatch. Generate and validate with:

```sh
nvcc -ptx -O3 -std=c++17 -arch=sm_80 -diag-suppress 177 -I third_party/exllamav3 third_party/exllamav3/exl3_fp32_gemv4_pair.cu -o src/exl3_fp32_gemv4_pair.ptx
python -c "from pathlib import Path; p=Path('src/exl3_fp32_gemv4_pair.ptx'); p.write_bytes(p.read_bytes().replace(b'\\r\\n', b'\\n'))"
ptxas -arch=sm_80 src/exl3_fp32_gemv4_pair.ptx -o /tmp/exl3_fp32_gemv4_pair.cubin
```

CUDA 13.0/MSVC source SHA-256
`8cd22f6d268c85bd5a90e2a258754bacf121b4ec417515d08f1abbab99dbb7ea`
and normalized PTX SHA-256
`4974fabb189204efe77510c77b8942eec84edad0efdf4a9847963d69fa74dc9c`.
Synthetic real-CUDA comparisons cover two distinct weights/sign vectors,
FP16/FP32 outputs and splits 1, 2, 3, 7 and 8 against two separate imported
GEMV launches. `cuda_real_gate_up_pair_benchmark` is a separate ignored
real-model diagnostic, not a serving or upstream end-to-end parity claim.
The opt-in `cuda_real_qkv_projection_matches_upstream` checks the real 27B layer-0
QKV oracle. See `IMPROVEMENT_PLAN.md` for matched serving throughput, memory,
and observed output drift. Do not promote the option on those short runs alone.

## Quantized KV row store (G3a)

`kv_cache_quant.cu` adapts the MIT-licensed group transform, midpoint
quantizer, and bit-plane format from `exllamav3_ext/cache/q_cache_kernels.cuh`
at the pinned revision above. The adapter instead uses one warp per group,
addresses contiguous rows (not pages), and omits optional companding. The
stage kernel only decodes the requested row span into caller-owned scratch;
it is not the direct quantized attention path planned for G5c.

Regenerate with CUDA 13 and assemble the result before testing:

```sh
nvcc -arch=compute_80 -O3 -ptx third_party/exllamav3/kv_cache_quant.cu -o src/kv_cache_quant.ptx
ptxas -arch=sm_80 src/kv_cache_quant.ptx -o /tmp/kv_cache_quant.cubin
```

On the CUDA host, run the serial `cuda_` suite (including
`cuda_quantized_kv_matches_codec_and_preserves_surrounding_rows`).

## FP16 recurrent GDN decode (G6b)

`gdn_half.cu` extracts `scan_body_128`, its operand struct and FP16 storage
helpers from MIT-licensed upstream `exllamav3_ext/gdn.cu` at `896a4f1`
(source SHA-256 `57eae1cfd7973b03db484ad9d0a971efb254ab6eccea732aafdc97126cb7ed53`).
The standalone wrapper selects the upstream 32×4, four-value-tile GDN
specialization for single-token decode and short multi-token prefill, with
separate FP16 input/output state buffers for Candle ownership. It retains upstream BF16 scan inputs/output
and FP32 register math. The same file adapts upstream's bias-free BF16
`conv1d_update_kernel` math to a single-token, row-major circular ring:
BF16 input/history/weights, FP32 accumulation and SiLU, BF16 output.
Eligible ragged decode batches dispatch one recurrent scan per layer over a
temporary per-layer, slot-indexed FP16 pool, using the upstream batch-row/head/value-tile
grid. Each resulting state is copied to independent storage; no slots persist
across batches. Packing and copying the state matrices incurs extra memory
traffic compared with a persistent pool. The accepted-prefix replay is a
fused CUDA kernel with FP32 register math. Single-token graph wrappers update stable buffers in place;
convolution reads the persistent device position to choose the ring slot.
Slotted accepted-prefix replay and target verification graph metadata are
not ported.

```sh
nvcc -std=c++17 -arch=compute_80 -O3 -ptx third_party/exllamav3/gdn_half.cu -o src/gdn_half.ptx
ptxas -arch=sm_80 -v src/gdn_half.ptx -o /tmp/gdn_half.cubin
```

Run `cuda_upstream_gdn_scan_matches_portable_recurrence` and
`cuda_gdn_bf16_conv_wraps_and_matches_portable` on the CUDA host. Run
`cuda_compact_decode_graph_replays_and_recaptures_after_prefill` to verify
actual graph replay. CUDA 13.0 `ptxas` reported 58 and 28 registers for
in-place graph scan and convolution, with zero spills on `sm_80`. The
ragged batch kernel used 56 registers and zero spills. On CUDA, run
`cuda_recurrent_slot_batch_matches_solo_and_swapped_slots` and
`cuda_compact_ragged_decode_uses_slot_batch` to validate dispatch and parity.

Do not otherwise edit the vendored headers; upstream fixes should be pulled in
as a versioned update with a new commit SHA recorded here.
