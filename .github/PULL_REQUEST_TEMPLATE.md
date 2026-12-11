## Summary

Describe the change and reference the ticket in `docs/tickets/`.

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `naga` validation across SPIR-V, MSL, and HLSL (`17` WGSL shaders)
- [ ] `cargo test --workspace` (including CPU-vs-GPU differential tests within `1e-4`)
