# Ticket 29: Standard gRPC Health Probe and Optional Bearer Auth

Status: done

## Goal
Add standard `/grpc.health.v1.Health/Check` readiness support alongside `EmbedRouteService`, plus optional `EMBEDROUTE_API_KEY` bearer authentication guarding `/v1/*` and gRPC RPCs while leaving `/healthz`, `/readyz`, `/metrics`, and gRPC `Health/Check` open for orchestrators.

## Acceptance Criteria
1. gRPC clients querying `/grpc.health.v1.Health/Check` receive `{ "status": "SERVING" }` cleanly over JSON codec or standard unary transport.
2. When `api_key` (`EMBEDROUTE_API_KEY`) is configured, `/v1/*` HTTP routes and `EmbedRouteService/*` RPCs require `Authorization: Bearer <key>` (`401 Unauthorized` / `UNAUTHENTICATED` otherwise), while probe/metrics endpoints remain accessible.
3. Unconfigured (`api_key: None`) preserves completely open access by default.
