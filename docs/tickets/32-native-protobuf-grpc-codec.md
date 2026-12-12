# Ticket 32: Native Binary Protobuf gRPC Wire Format and Codec Dispatch

Status: done

## Goal
Support standard binary Protocol Buffers (`application/grpc` / `application/grpc+proto`) via `prost` / `tonic-prost` matching every message tag in `proto/embedroute.proto` and `grpc.health.v1.Health`, while preserving `application/grpc+json` compatibility.

## Acceptance Criteria
1. All `EmbedRouteService` RPCs (`Embed`, `Route`, `RouteBatch`) and `grpc.health.v1.Health/Check` encode and decode standard binary Protobuf wire messages matching `proto/embedroute.proto`.
2. Callers using `application/grpc+json` continue working cleanly alongside native binary Protobuf clients (`grpcurl`, Python `grpcio`, Tonic `ProstCodec`).
3. Integration tests verify both standard binary Protobuf (`ProstCodec`) and JSON-framed gRPC clients against a live server (with auth and top-k parity).
