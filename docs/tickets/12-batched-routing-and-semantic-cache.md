# 12: Batched semantic routing, L1.5 semantic cache, and router telemetry

**What to build:** Add `SemanticRouter::route_batch` (partitioning L1 exact cache hits from misses and dispatching a single `embed_batch` call for misses), optional L1.5 semantic query cache (`semantic_cache_threshold` / `semantic_cache_capacity`), atomic `RouterMetrics` telemetry, and batch support on HTTP `POST /v1/route`.

**Blocked by:** 11: Multi-model HuggingFace config detection, precision serving, and benchmarks

**Status:** done

- [x] `SemanticRouter::route_batch` resolves mixed L1 hits and misses using at most one `embed_batch` call
- [x] Optional L1.5 semantic query cache hits reuse decisions for near-duplicate embeddings above threshold
- [x] `SemanticRouter::stats()` tracks L1 hits, L1.5 semantic hits, misses, and cache sizes atomically
- [x] HTTP `POST /v1/route` accepts both single string and batch array inputs cleanly
- [x] `cargo fmt`, `cargo clippy -- -D warnings`, and `cargo test --workspace` pass
