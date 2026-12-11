# Ticket 24: v0.4.0 Verification, Long-Context Benchmarks, and Release

Status: done

## Goal
Bump workspace crates to `0.4.0`, run full post-edit verification (`fmt`, `clippy`, `naga`, `cargo test --workspace`, E2E checkpoints, long-context Criterion benchmarks, live smoke test), push & verify CI green, publish `v0.4.0` release, and author `docs/walkthroughs/v0.4.0-walkthrough.md`.

## Acceptance Criteria
1. `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `naga` validation, and all workspace + E2E tests pass.
2. GitHub Actions CI passes on Linux Lavapipe Vulkan, macOS Metal, and Clippy/Naga.
3. GitHub Release `v0.4.0` published and `docs/walkthroughs/v0.4.0-walkthrough.md` written.
