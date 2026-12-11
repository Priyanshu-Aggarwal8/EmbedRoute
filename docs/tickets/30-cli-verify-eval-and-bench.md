# Ticket 30: Built-In CLI Diagnostics (`serve`, `verify`, `eval-routes`, `bench`)

Status: done

## Goal
Extend `embedroute-server` with zero-bloat CLI subcommands (`serve` default, `verify`, `eval-routes`, `bench`) so operators can validate GPU parity, route table accuracy, and throughput directly from the release binary without external Python scripts.

## Acceptance Criteria
1. Bare `embedroute-server` or `embedroute-server serve` starts the dual HTTP/gRPC server (100% backward compatible with existing Docker entrypoint).
2. `embedroute-server verify` validates model load + CPU-vs-GPU embedding cosine parity (`> 0.999` / `0.99` for `i8`) and prints diagnostic JSON/text summary.
3. `embedroute-server eval-routes` evaluates configured route utterances against the route table and reports accuracy + per-route match breakdown.
4. `embedroute-server bench [iters]` warms up and times single & batched forward passes on the active adapter.
