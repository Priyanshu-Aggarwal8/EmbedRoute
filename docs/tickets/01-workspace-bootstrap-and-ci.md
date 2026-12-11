# 01: Workspace bootstrap, naga validation, and zero-cost GPU CI

**What to build:** Initialize the Cargo workspace (`embedroute-core`, `embedroute-gpu`, `embedroute-router`, `embedroute-server`, and `benches`), wire a minimal WGSL compute kernel that executes end-to-end on any `wgpu` adapter (including Mesa Lavapipe Vulkan and Apple Metal), validate all WGSL shaders via `naga` to SPIR-V/MSL/HLSL, configure open-source repository docs (`README.md`, `CONTRIBUTING.md`, `LICENSE-MIT`, `LICENSE-APACHE`), and add `$0` GitHub Actions CI.

**Blocked by:** None (can start immediately)

**Status:** done

- [x] Cargo workspace builds cleanly across all member crates and benchmark targets
- [x] `cargo clippy --workspace --all-targets -- -D warnings` passes with zero warnings
- [x] `naga` validates every `.wgsl` shader and compiles cleanly to SPIR-V, MSL, and HLSL
- [x] `embedroute-gpu` executes a tracer-bullet GPU compute dispatch and passes a differential test against `embedroute-core` within `1e-4`
- [x] GitHub Actions workflow runs clippy, `naga-cli` shader checks, Linux Mesa Lavapipe Vulkan tests, and `macos-latest` Metal tests
- [x] Local git repository is initialized with `Priyanshu-Aggarwal8/EmbedRoute` remote and open-source community files
