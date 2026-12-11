# Ticket 28: OpenAI Encoding Format, Request IDs, Readiness & Backpressure

Status: done

## Goal
Bring HTTP `/v1/embeddings` and operational middleware up to `1.0.0` production standards with `encoding_format` (`float` / `base64`), `GET /readyz`, `X-Request-ID` tracing/response propagation, bounded request backpressure (`429 Too Many Requests`), and configurable request timeouts.

## Acceptance Criteria
1. `POST /v1/embeddings` supports `encoding_format: "float"` (default) and `"base64"` (little-endian IEEE-754 bytes encoded in standard RFC 4648 base64), returning `400 Bad Request` on invalid format strings.
2. Every HTTP response carries `x-request-id` (honoring incoming valid `x-request-id` headers or assigning `er-<seq>`).
3. `GET /readyz` returns `200 OK` when router + embedder are ready and `503 Service Unavailable` otherwise.
4. Enforced request timeout (`EMBEDROUTE_REQUEST_TIMEOUT_MS`) and bounded concurrent inference permits (`EMBEDROUTE_MAX_INFLIGHT`) cleanly return `504` / `429`.
