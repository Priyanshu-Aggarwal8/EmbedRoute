# Ticket 46: Hot Model Management, gRPC EmbedStream & OpenTelemetry (OTLP)

Status: done

## Goal
Add LRU/capacity-bounded `ModelRegistry` with Bearer-protected `POST /v1/models/load` & `DELETE /v1/models/{id}`, server-streaming gRPC `EmbedStream`, and optional `OTEL_EXPORTER_OTLP_ENDPOINT` span export integrated into `tracing`.
