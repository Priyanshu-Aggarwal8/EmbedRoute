# ADR-0003: Semantic routing contract and caching policy

- **Status:** Accepted
- **Date:** 2026-12-11

## Context

A semantic router must make deterministic routing decisions within single-digit millisecond GPU budgets while handling repeated identical prompts without redundant inference.

## Decision

Define a two-tier routing pipeline in `embedroute-router`:
1. **L1 exact cache:** Normalize whitespace/case optionally per route policy, hash the prompt, and return the cached `RouteDecision` immediately when present (`cache_hit: "exact"`).
2. **L2 semantic route match:** Run embedding inference, L2-normalize the embedding, and compute cosine similarity against the pre-embedded `[num_utterances, dim]` route utterance matrix. Return the top-scoring route if `score >= route.threshold`; otherwise return `matched: false` with the configured fallback route name.

Expose both an OpenAI-compatible HTTP JSON API via `axum` (`/v1/embeddings`, `/v1/route`, `/healthz`) and a `tonic` gRPC service (`Embed`, `Route`) with `tracing` latency spans. Target SLOs on discrete or Apple Silicon GPUs for `batch=1, seq_len<=128`: `< 5 ms` p99 end-to-end route latency (`< 1 ms` on L1 exact cache hit).

## Consequences

- Route tables are declarative and loaded at startup into an immutable L2-normalized matrix, eliminating lock contention on the hot path.
- Every response includes `matched`, `route`, `score`, `cache_hit`, and `latency_ms` for transparent observability.
