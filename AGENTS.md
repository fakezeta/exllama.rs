# Contributor guide

Before planning or prioritizing non-trivial work, read [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md).
It owns priorities, acceptance criteria, and benchmark results. Update it when
priorities or measured results change. Commit only when explicitly authorized.

## Project constraints

- Build a **native Rust implementation of upstream ExLlamaV3 inference**.
  Upstream model families and inference capabilities are in scope for phased
  ports; scope is not a claim of shipped support. Keep the inference core
  independent of HTTP; the existing server is a frontend, not the definition
  of the engine. Dense Qwen3.5 remains the shipped baseline, and Qwen4 MoE is
  the first additional decoder pilot. The [improvement plan](IMPROVEMENT_PLAN.md)
  owns the support matrix, scheduling, and [approval gate](IMPROVEMENT_PLAN.md#approval-gate-parity-with-pinned-upstream).
  Require parity with pinned upstream before approving a port, upstream
  update, or experimental path for production. Specify fixtures and parity
  criteria up front; the prior Rust path is a regression control, not the
  compatibility oracle. Reject unsupported combinations clearly.
- **Upstream-first porting and architecture.** Before designing an inference
  change, inspect the pinned [ExLlamaV3](https://github.com/turboderp-org/exllamav3)
  implementation and its call sites. Where upstream has an equivalent, its
  code and architectural choices take precedence over a new local design.
  Reuse upstream code directly where licensing and native integration permit;
  otherwise port it faithfully to Rust or native GPU code. Preserve its
  algorithms, component boundaries, data layouts, and state ownership where
  applicable. Prefer equivalent Candle operations when porting PyTorch tensor
  operations. Choose a different design only for a concrete constraint, such
  as licensing, native dependencies, platform support, safety, or a measured
  correctness or performance need. Document the reason, the smallest necessary
  divergence, and how parity is checked. Preserve attribution when vendoring
  and keep upstream-to-Rust source and fixture mappings current. A new decoder
  should normally require a model module, registration, and fixtures, not HTTP
  or scheduler changes.
- Do not depend on Python, PyTorch, or Triton to build, test by default,
  package the inference binaries, or run the engine or server. Production
  kernels run as native code; do not introduce a mandatory Python/Torch/Triton
  codegen or kernel-regeneration step. Existing offline-generated artifacts
  may remain while their native replacement or regeneration path is evaluated.
  Optional external upstream oracles and developer tools are not product
  dependencies.
- Keep HTTP, the default tokenizer/regex, PRNG, and dequantization std-only
  apart from JSON parsing through `serde_json`. The required crates are
  `serde_json`, `matrixmultiply`, `image` and `base64` (vision preprocessing);
  `candle-core` and `half` are optional for GPU, `tokenizers` via
  `hf-tokenizer`, and `hf-chat-template` via its namesake feature. Do not add
  general-purpose dependencies without approval. `llguidance` (MIT) was
  approved on 2026-12-11 for the Priority 4 G2 constrained-decoding work;
  add it during implementation with `default-features = false` behind the
  project's own constraint trait.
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
