# Ticket 39: Multi-Model Hot ModelRegistry & Pre-Tokenization Batch Pipelining

Status: done

## Goal
Add multi-model `ModelRegistry` (`EMBEDROUTE_MODELS_CONFIG`, per-request `"model"` routing on HTTP `/v1/embeddings` + `/v1/rerank` and gRPC `Embed`/`Rerank`, `GET /v1/models` enumeration) and two-stage overlapped pre-tokenization + GPU execution in `TokenBatcher`.
