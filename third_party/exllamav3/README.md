# Vendored ExLlamaV3 GEMV device code

Source: [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3),
commit `8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0`, MIT licensed (see `LICENSE`,
copyright (c) 2025 Turboderp).

Only the CUDA device headers needed by the small-m GEMV kernel are vendored.
The host-side PyTorch extension code is **not** included, so this tree has no
libtorch or Python dependency. The GEMV kernel itself is **unmodified**;
`exll3_kernel_map.cuh` and `util.cuh` are trimmed to the few declarations the
kernel needs (the originals are host-side PyTorch plumbing).

`exl3_gemv_ptx.cu` only instantiates the template variants exllama.rs uses and
is compiled by hand with nvcc to produce the committed PTX at `src/exllamav3_gemv.ptx`.
candle loads that PTX with its custom-function loader, so normal builds do not
need nvcc.

To regenerate the PTX on a CUDA host (MSVC x64 `cl.exe` must be first on `PATH`):

```powershell
$env:PATH = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64;' + $env:PATH
& 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\nvcc.exe' `
  -ptx -O3 -std=c++17 -arch=sm_80 -I third_party/exllamav3 `
  third_party/exllamav3/exl3_gemv_ptx.cu -o src/exllamav3_gemv.ptx
& 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\ptxas.exe' `
  -arch=sm_80 src/exllamav3_gemv.ptx -o /tmp/exllamav3_gemv.cubin
```

Upstream provides GEMV instances for 2/3/4 bpw only. 8 bpw linears keep the
hand-written exact exllama.rs kernel. An attempt to extend the upstream kernel
to 8 bpw via its `SMEM_STAGE` path produced an illegal shared-memory access and
was reverted; do not re-add it without a proper fix.

Do not edit the vendored kernel; upstream fixes should be pulled in as a
versioned update with a new commit SHA recorded here.
