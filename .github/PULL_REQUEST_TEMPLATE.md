## Summary

Describe the change and reference the ticket in `docs/tickets/`.

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test -p embedroute-gpu --test naga_validation` (`25` WGSL shaders across SPIR-V, MSL, and HLSL)
- [ ] `cargo test --workspace` (including CPU-vs-GPU differential tests within `1e-4`)
