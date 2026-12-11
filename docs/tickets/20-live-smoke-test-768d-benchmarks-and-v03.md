# 20: 768-dim bandwidth benchmarks, live server smoke verification, and `v0.3.0`

**What to build:** Add 768-dim (`3072`-inter) encoder benchmarks (`F32`, `F16Packed`, `F16Auto`, CPU) in `benches/kernels.rs`, verify live dual-server startup (`BAAI/bge-small-en-v1.5` `f16` HTTP + gRPC + `/v1/routes/reload` + `/metrics`), update `README.md`, release `v0.3.0`, and author `docs/walkthroughs/v0.3.0-walkthrough.md`.

**Blocked by:** 19: gRPC routing parity (`RouteBatch` + `top_k`) and hot route reload

**Status:** done

- [x] `benches/kernels.rs` measures `bert_6L_768d` CPU vs `F32`, `F16Packed`, and `F16Auto`
- [x] Live dual HTTP/gRPC server smoke check passes against `models/bge-small-en-v1.5`
- [x] Both `bge_small_e2e` and `nomic_e2e` real checkpoint tests pass alongside full CI
- [x] `v0.3.0` released and `docs/walkthroughs/v0.3.0-walkthrough.md` generated
