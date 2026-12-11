# 19: gRPC routing parity (`RouteBatch` + `top_k`) and hot route reload

**What to build:** Add `RouteBatch` RPC and `top_k` candidate support to `proto/embedroute.proto` and `crates/server/src/grpc.rs` matching HTTP parity, introduce `HotRouter` (`Arc<RwLock<Arc<SemanticRouter>>>`) across HTTP and gRPC, and add `POST /v1/routes/reload` (accepting either an inline JSON `RoutesManifest` or reloading from `routes_path`) without restarting or reloading GPU model weights.

**Blocked by:** 18: Pure-Rust Unigram tokenizer, FP16 safetensors decoding, and Nomic E2E

**Status:** done

- [x] `EmbedRouteService/Route` supports optional `top_k` and `EmbedRouteService/RouteBatch` routes batches in one GPU pass
- [x] `POST /v1/routes/reload` swaps route tables atomically via `HotRouter` across both HTTP and gRPC
- [x] Integration tests cover gRPC `Route` (`top_k`), `RouteBatch`, and HTTP `POST /v1/routes/reload`
- [x] `cargo fmt`, `cargo clippy -- -D warnings`, and `cargo test --workspace` pass
