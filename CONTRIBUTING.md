# Contributing to EmbedRoute

Thank you for helping build EmbedRoute.

## Development principles

1. Keep tensor math and WGSL shaders readable and self-contained.
2. Every GPU kernel in `crates/gpu-kernels` must have a matching CPU golden reference in `crates/core`.
3. Write a failing differential test before adding or modifying a kernel.
4. Keep comments minimal and explain only non-obvious invariants (such as WGSL alignment or workgroup barriers).

## Verification gates

Run all four verification gates before opening a pull request:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p embedroute-gpu --test naga_validation
cargo test --workspace
```

When targeting specific shader backends locally with `naga-cli`, validate translation of all `25` shaders to SPIR-V, MSL, and HLSL:

```bash
for shader in crates/gpu-kernels/src/shaders/*.wgsl; do
  naga "$shader" --out-dir target/naga-check
done
```

## Architecture and tickets

- Read [ARCHITECTURE.md](ARCHITECTURE.md) and [GLOSSARY.md](GLOSSARY.md) before modifying crate boundaries.
- Pick unblocked tickets from [docs/tickets](docs/tickets).
