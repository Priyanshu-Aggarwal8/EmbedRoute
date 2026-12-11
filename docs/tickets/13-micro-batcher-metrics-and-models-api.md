# 13: Coalescing micro-batcher, Prometheus `/metrics`, and OpenAI `/v1/models`

**What to build:** Add an automatic coalescing micro-batcher in `crates/server/src/batcher.rs` wired into `BertEmbedder::with_micro_batching` so concurrent HTTP/gRPC inference requests coalesce onto single `forward_batch` dispatches after caller-side parallel tokenization, add `GET /v1/models` and Prometheus `GET /metrics` in `crates/server/src/http.rs`, and expose `EMBEDROUTE_BATCH_MAX_SIZE` and `EMBEDROUTE_BATCH_WINDOW_MS`.

**Blocked by:** 12: Batched semantic routing, L1.5 semantic cache, and router telemetry

**Status:** done

- [x] Concurrent callers coalesce into single batched compute submissions within `window_ms` up to `max_batch_items`
- [x] Clean worker shutdown on `Drop` with accurate atomic telemetry (`batches_total`, `vectors_total`, `embed_duration_seconds_sum`)
- [x] HTTP exposes `GET /v1/models` and Prometheus `GET /metrics` (`text/plain; version=0.0.4`) alongside batched `POST /v1/route`
- [x] `cargo fmt`, `cargo clippy -- -D warnings`, and `cargo test --workspace` pass
