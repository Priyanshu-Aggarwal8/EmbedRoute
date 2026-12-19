# Control-Plane High Availability & Generation-Fenced Replication

This document specifies EmbedRoute's replicated control-plane architecture for running multiple `embedroute-server` replicas behind a load balancer without adding an external consensus broker (Raft/etcd/ZooKeeper) to single-node deployments.

## 1. Goals and Design Principles

- **Zero external dependencies in single-node mode**: Replication is disabled unless `EMBEDROUTE_CONTROL_PLANE_URL` is set.
- **Reuse Phase 2 durability primitives**: Replication builds directly on `RouteWal` (CRC32-framed append-only WAL), `RouteStateSnapshot`, monotonic `Generation(u64)`, and `tombstone_gc_watermark`.
- **Idempotent, order-independent convergence**: Every mutation is fenced by monotonic `Generation(u64)` per route and globally by `tombstone_gc_watermark`, so retries, duplicates, and out-of-order deliveries never resurrect deleted routes or regress state.
- **Atomic cache invalidation**: Applying a delta batch or installing a full snapshot constructs a fresh `SemanticRouter` with empty L1 (`ExactCache`) and L1.5 (`SemanticCache`) caches and swaps the `Arc<SemanticRouter>` atomically via `HotRouter`.

## 2. Topology and Protocol

In a multi-replica deployment, one instance (or external control plane) acts as the authoritative primary for route mutations (`POST /v1/routes/mutate`). Stateless serving replicas maintain their own local `RouteStore` (snapshot + WAL) and converge via pull replication, push replication, or both:

1. **Log-pull (default replica loop)**
   - Replica reads its local `active_generation` (`N`) and calls:
     `GET /v1/routes/log?since_gen=N`
   - If `N >= tombstone_gc_watermark`, the primary responds `200 OK`:
     ```json
     {
       "active_generation": 12,
       "tombstone_gc_watermark": 4,
       "entries": [ ... ],
       "snapshot": null
     }
     ```
     `entries` contains WAL mutations with `generation > N` (plus any compacted snapshot records with `generation > N` not present in the truncated WAL, ordered deterministically before WAL entries).
   - If `N < tombstone_gc_watermark`, the primary responds `410 Gone` in a single round trip with the full snapshot:
     ```json
     {
       "active_generation": 12,
       "tombstone_gc_watermark": 4,
       "entries": [],
       "snapshot": {
         "generation": 12,
         "tombstone_gc_watermark": 4,
         "records": { ... }
       }
     }
     ```
   - If no `RouteStore` is configured, the endpoint responds `501 Not Implemented`.

2. **Batch push (`POST /v1/routes/replicate`)**
   - A control plane or peer may push a batch of `RouteMutation` items:
     ```json
     { "mutations": [ { "op": "upsert", "generation": 5, "route": { ... } } ] }
     ```
   - The receiver executes `RouteStore::apply_batch` (idempotent generation-fenced apply), atomically swaps `HotRouter` if any entry applied, and responds `200 OK`:
     ```json
     { "outcomes": [ ... ], "active_generation": 5 }
     ```
   - If no `RouteStore` is configured, the endpoint responds `501 Not Implemented`.

3. **State inspection (`GET /v1/routes/state`)**
   - Existing summary endpoint reporting `active_generation`, active/tombstone counts, and per-route generation metadata for operator health checks and auditing.

## 3. Monotonic `Generation` Conflict Rule

Every `RouteMutation` (`Upsert` or `Delete`) carries a `Generation(u64)`. `RouteStore::apply` enforces two strict fencing checks before embedding, appending to the WAL, or swapping the router:

1. **Global watermark fence**: If `incoming_gen <= tombstone_gc_watermark`, reject as stale (`applied: false`).
2. **Per-route fence**: If the store holds an `Active` or `Tombstone` record for `mutation.name()` with `existing.generation() >= incoming_gen`, reject as stale/duplicate (`applied: false`).

Otherwise, the mutation is embedded incrementally (for `Upsert`) or removes the route slots (for `Delete`, recording a `Tombstone` at `incoming_gen`), appended and `sync_data()`'d to `RouteWal`, swapped into the active `Arc<SemanticRouter>`, and `active_generation` advances to `max(active_generation, incoming_gen)`.

Because `apply_batch` delegates each entry to `apply`, out-of-order deliveries satisfy:
- A newer `Upsert(gen=5)` followed by an older `Upsert(gen=3)` for the same route keeps `gen=5`.
- A `Delete(gen=4)` followed by a delayed `Upsert(gen=2)` keeps the `Tombstone(gen=4)` and never resurrects the route.
- Re-sending an already applied mutation at the same generation is a zero-cost idempotent no-op.

## 4. `tombstone_gc_watermark` Safety Invariant

Tombstone compaction (`compact_tombstones(W)`) permanently removes tombstones with `generation <= W`, advances `tombstone_gc_watermark = max(local_watermark, W)`, writes a new atomic snapshot, and truncates the WAL.

**Safety invariant**: A replica at generation `since_gen < W` may be missing tombstones that were already garbage-collected. Applying only delta mutations could fail to delete routes that were deleted at `<= W` or allow stale records to survive.

Therefore:
- The primary **must** reject `GET /v1/routes/log?since_gen=N` with HTTP `410 Gone` whenever `N < tombstone_gc_watermark`, returning the full `RouteStateSnapshot` in the same response body.
- The replica applies the snapshot via `RouteStore::replace_from_snapshot(snapshot)`, which:
  1. Accepts the snapshot only when `snapshot.generation >= local_active_generation` or `snapshot.tombstone_gc_watermark > local_watermark`.
  2. Advances `tombstone_gc_watermark = max(local_watermark, snapshot.tombstone_gc_watermark)` and `active_generation = max(local_active_generation, snapshot.generation)`.
  3. Retains only records valid above the watermark (preserving any strictly newer local records if `snapshot.generation < local_active_generation`).
  4. Rebuilds `SemanticRouter` (fresh L1/L1.5 caches).
  5. Atomically writes the snapshot to disk and truncates the local WAL before publishing the new router.

On `GET /v1/routes/log`, the server re-checks `tombstone_gc_watermark` after reading the delta log to prevent a race with concurrent compaction from returning an incomplete delta with `200 OK`.

## 5. Authentication

Control-plane and replication endpoints (`/v1/routes/mutate`, `/v1/routes/log`, `/v1/routes/replicate`, `/v1/routes/state`) live under `/v1/` and share the existing `request_context_middleware` bearer-token check (`ServerRuntime.api_key`):

- Clients send `Authorization: Bearer <token>`.
- Tokens are verified in constant time via `verify_bearer`.
- Requests missing or failing bearer auth receive `401 Unauthorized` before reaching any handler.
- The background pull loop automatically attaches `ServerRuntime.api_key` as the bearer token when configured.

## 6. Failure, Restart, and Split-Brain Behavior

- **Primary unreachable / transient errors**: `spawn_replication_loop` logs a warning and retries on the next tick (`EMBEDROUTE_REPLICATION_INTERVAL_MS`, default `1000` ms). The replica continues serving traffic from its last known good `Arc<SemanticRouter>`.
- **Replica restart**: On boot, `RouteStore::load_or_new` loads the persisted snapshot and replays any valid trailing `RouteWal` frames (truncating any torn EOF frame). The replica resumes pulling from `since_gen = local_active_generation`, receiving either incremental deltas (`200 OK`) or a full snapshot (`410 Gone`).
- **Compaction between pull cycles**: Even when `tombstone_gc_watermark` has not advanced, `RouteStore::replay_since` synthesizes compacted snapshot records missing from the truncated WAL so replicas never silently skip updates across snapshot compactions or initial seeding.
- **WAL-less (in-memory) stores**: `replay_since` returns active and tombstone records with `generation > since_gen` directly from the in-memory `BTreeMap`.
- **Split-brain caveat**: EmbedRoute intentionally does not implement Raft/Paxos leader election. Operators must route writes through a single primary or allocate globally unique monotonic generations from an external coordinator. If two partitioned writers independently issue conflicting payloads under the *same* `Generation(g)` for the same route, strict `<=` fencing keeps whichever payload each node accepted first until a higher-generation write or authoritative full snapshot replaces it.

## 7. Observability and Configuration

### Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `EMBEDROUTE_CONTROL_PLANE_URL` | unset (disabled) | Base URL of the primary control plane (e.g., `http://control-plane:8080`). Enables `spawn_replication_loop` when non-empty. |
| `EMBEDROUTE_REPLICATION_INTERVAL_MS` | `1000` | Poll interval in milliseconds for `GET /v1/routes/log`. Non-positive or unparseable values fall back to `1000`. |

### Prometheus Metric

`GET /metrics` exports:

```text
# TYPE embedroute_replication_lag_generations gauge
embedroute_replication_lag_generations <N>
```

Updated atomically on every sync attempt to `remote_active_generation.saturating_sub(local_active_generation)`. Alerts should fire when lag remains non-zero across multiple replication intervals.
