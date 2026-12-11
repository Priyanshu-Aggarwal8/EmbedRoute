# 05: Semantic router, dual HTTP/gRPC server, and criterion benchmarks

**What to build:** Implement `embedroute-router` (startup route utterance embedding, L1 exact cache, L2 cosine similarity lookup with threshold/fallback policy), expose `/v1/embeddings`, `/v1/route`, and `/healthz` via `axum` alongside `tonic` gRPC with `tracing` telemetry in `embedroute-server`, and add `criterion` CPU-vs-GPU benchmarks.

**Blocked by:** 04: Safetensors loader, scaled attention, and BERT encoder forward pass

**Status:** ready-for-agent

- [ ] L1 exact cache returns cached `RouteDecision` without invoking GPU inference
- [ ] L2 semantic route lookup selects highest-scoring route above threshold or returns fallback route
- [ ] `axum` `/v1/embeddings` and `/v1/route` + `tonic` gRPC endpoints pass integration tests
- [ ] `criterion` benchmarks report CPU golden vs. `wgpu` throughput and latency numbers
