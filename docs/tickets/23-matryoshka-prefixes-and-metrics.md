# Ticket 23: Matryoshka Dimensions, Instruction Prefixes, and Router Metrics

Status: done

## Goal
Expose OpenAI-compatible Matryoshka (`dimensions`) truncation + L2 re-normalization on HTTP/gRPC embeddings, add configurable query/document instruction prefixes and cache capacity/threshold flags, and publish full `RouterStats` cache metrics on `GET /metrics`.

## Acceptance Criteria
1. `POST /v1/embeddings` and gRPC `Embed` accept optional `dimensions`, validating `1 <= dimensions <= model_dim` and returning unit-L2-normalized truncated vectors.
2. `ServerConfig` / env vars configure `query_prefix`, `document_prefix`, exact cache capacity, and semantic cache capacity/threshold cleanly.
3. `GET /metrics` exposes `embedroute_router_requests_total`, `embedroute_router_l1_hits_total`, `embedroute_router_l1_5_hits_total`, and `embedroute_router_misses_total`.
