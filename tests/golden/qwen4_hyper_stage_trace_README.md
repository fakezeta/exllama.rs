# Qwen4 MLP hyperconnection stage trace

Diagnostic capture for the eight router-detail ordered-ID mismatches
`(3, 29)`, `(5, 11)`, `(5, 33)`, `(6, 21)`, `(7, 9)`, `(7, 22)`, `(7, 29)`,
`(7, 32)`. The router input is the FP16 `mixed` output of
`mlp_hyper_connection`; this fixture records the stage intermediates that
produce it so the FP16 ULP differences can be apportioned between the norm,
down-projection, and up/finalize stages instead of inferred from the final
rounding alone.

## Capture (upstream, Windows GPU host)

```powershell
$env:Path = 'C:\Users\fakez\exllama-ab\venv\Scripts;' + $env:Path
$env:TORCH_EXTENSIONS_DIR = 'C:\Users\fakez\exllama-ab\qwen4-oracle\torch-extensions'
$env:EXLLAMA_UPSTREAM_ROOT = 'C:\Users\fakez\exllama-ab\qwen4-oracle\exllamav3-01194eba7a506a160ec9e05c8e172f2361a0b519'
python -u tests/qwen4_upstream_hyper_stage_trace.py `
  'F:\exllama.rs\Qwen4-35B-A3B-EXL3-v2-16GB' `
  'C:\Users\fakez\exllama-ab\qwen4-oracle\hyper-stage-trace-20261228.json'
```

The script verifies the pinned source subset (including `hc_mix.cu`), runs a
control decode, then wraps `GatedResidual.mix` only for the target
`mlp_hyper_connection` sites. The wrapper clones the pre-mix streams and the
deferred `hc_pending` residual, calls the original mix unchanged, and then
snapshots the cached `dots` workspace (shape `(1, proj_m + 1, H)`; the last
row is the per-head sum of squares), `post`, and `mixed`. It refuses to
overwrite an existing file and requires the traced logits to be bitwise
identical to the control run. `t_s` itself is shared memory in
`gr_finalize_decode_kernel` and is not directly observable; it is
reconstructed from `dots` in the replay.

## Replay (Rust)

```sh
EXLLAMA_QWEN4_CHECKPOINT='F:\exllama.rs\Qwen4-35B-A3B-EXL3-v2-16GB' \
EXLLAMA_QWEN4_HYPER_STAGE_FIXTURE='C:\Users\fakez\exllama-ab\qwen4-oracle\hyper-stage-trace-20261228.json' \
cargo test --locked --bin exllama-server qwen4_mlp_hyper_stage_screen -- --nocapture
```

The probe replays, per row:

- Rust default mix on the effective (post-fold) streams
  (`GatedResidual::mix_stages_default`).
- Norm stage: Rust `rmr` vs `rmr` implied by the captured sum-of-squares
  dots slot.
- Down stage: Rust `low` vs `t` reconstructed from captured `dots` via
  `combine_dots`.
- Upstream-form finalize from captured `dots` (`finalize_from_t`) and a full
  upstream-form replay from the pre-mix streams with the folded residual
  (`upstream_decode_stages`), modelling `gr_dots_decode_kernel` /
  `gr_finalize_decode_kernel` FMA order. The replay uses an accurate
  square-root reciprocal rather than CUDA `rsqrtf` and the Rust `exp`
  sigmoid rather than `__expf`; both differences are below one FP32 ULP
  and are not the apportioning target.
- A hybrid: Rust `normed` with the upstream `t` through the default up sum,
  isolating the down stage's contribution.

The probe prints per-row metrics and only asserts structural validity plus
that finalize-from-captured-dots is at least as close to upstream `mixed`
as the Rust default mix. It is a diagnostic, not a parity gate: production
dispatch stays disabled and the default mix is unchanged.

Schema: `qwen4-hyper-stage-trace-v1` with `rows[]` carrying `position`,
`layer`, `heads`, `dim`, `rank`, `proj_m`, `eps`, `use_combine`,
`fold_assumed`, `weighted_present`, `streams_pre`, `streams_post`, `pend`
(`{y_prev, post_prev}` or `null`), `dots`, `dots_shape`, `post`, and
`mixed`.
