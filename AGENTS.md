# Contributor guide

Before planning or prioritizing non-trivial work, read [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md).
It owns priorities, acceptance criteria, and benchmark results. Update it when
priorities or measured results change. Commit only when explicitly authorized.

## Project constraints

- This is a Rust EXL3 inference server for the **Qwen3.5 text decoder**.
  Other architectures are out of scope unless the user approves an expansion.
  Multimodal checkpoints are supported via `--vision cpu|gpu` (`src/vision.rs`,
  chat `image_url` parts); the vision tower is config-driven across the Qwen
  vision family (Qwen3-VL / Qwen3.5 / Qwen4 towers, deepstack included —
  expansion approved 2026-12-09). Video input on the Qwen3.5-VL path and
  the Qwen3.5 MoE decoder variants (`Qwen3_5MoeModel`,
  `Qwen3_5VLMoeModel`, `Qwen3_5MoeMTPModel`) are approved scope
  expansions (2026-12-11), tracked as future work in the Priority 4
  deferrals of [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md); each needs its
  own parity fixtures before scheduling. Qwen4 MoE text decoder support
  (`Qwen4MoeForConditionalGeneration`) is also approved as the first
  architecture pilot; its scope and parity gates are tracked in the plan. The MTP draft head runs via
  `--mtp` (GPU preferred, CPU fallback with the selected decoder backend).
  See the [vision setup instructions](README.md#still-image-input) for device
  requirements and the startup fix in v0.13.0.
- Keep HTTP, the default tokenizer/regex, PRNG, and dequantization std-only
  apart from JSON parsing through `serde_json`. The required crates are
  `serde_json`, `matrixmultiply`, `image` and `base64` (vision preprocessing);
  `candle-core` and `half` are optional for GPU, `tokenizers` via
  `hf-tokenizer`, and `hf-chat-template` via its namesake feature. Do not add
  general-purpose dependencies without approval. `llguidance` (MIT) was
  approved on 2026-12-11 for the Priority 4 G2 constrained-decoding work;
  add it during implementation with `default-features = false` behind the
  project's own constraint trait.
- Treat [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3)
  as the reference for inference behavior, algorithms, and GPU kernels. Reuse
  upstream code where licensing and integration permit; otherwise port the same
  approach to Rust or native GPU code. When porting upstream PyTorch tensor
  operations, prefer equivalent Candle operations where applicable. Preserve
  attribution when vendoring and document intentional divergences. Never require
  Python or PyTorch to build or run the server. They may be used in opt-in
  upstream comparisons, benchmarks, or development tooling that is not required
  by the server build or runtime.
- Keep EXL3 weights in their original format; do not requantize them without
  approval. CPU is the default build; GPU features opt in to device forwards.
- New default tests must work in a fresh clone without downloaded models.
  Use synthetic tensors and keep fixture-dependent tests opt-in.

## Where to look

| Task | Reference |
|---|---|
| Build, run, choose a backend, or use the API | [README.md](README.md) |
| Understand request flow, ownership, or GPU constraints | [docs/architecture.md](docs/architecture.md) |
| Change dequantization or decoder math | [docs/model-format.md](docs/model-format.md) |
| Run Rust checks, real-model A/B, or CUDA tests | [docs/testing.md](docs/testing.md) |
| Diagnose a running server | [tests/README.md](tests/README.md) |
| Change or regenerate vendored kernels | [third_party/exllamav3/README.md](third_party/exllamav3/README.md) |
| Check past implementation decisions | [Release notes](docs/archive/release-notes.md) and [archived checklist](docs/archive/todo.md) |

## Quick checks

```sh
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --locked
cargo test --locked --features gpu
```

For CUDA/PTX changes, assemble the modified PTX with `ptxas -arch=sm_80` and
follow the [serial CUDA test instructions](docs/testing.md#rust-checks). The
Candle CPU-device suite does not validate NVIDIA launches or synchronization.
When performance changes, compare matched A/B runs and record both throughput
and output parity; a passing smoke test is not a benchmark.

When behavior changes, update the owning document in the table rather than
copying the same details into multiple guides. For releases, keep `Cargo.toml`
and the root package in `Cargo.lock` in sync. Pushing a `v*` tag triggers the
[release workflow](.github/workflows/release.yml), which builds six archives.
