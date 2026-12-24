# High Availability Control Plane & Pluggable State (`v7.0.0`)

## 1. Lease-Based Automatic Leader Election
EmbedRoute `v7.0.0` introduces `ControlPlaneLease` and `FileLeaseElector` (`crates/server/src/ha.rs`) for automatic primary failover on shared volumes without external brokers:

- `EMBEDROUTE_HA_LEASE_PATH`: path to the shared atomic lease file (e.g. `/shared/control_plane.lease`).
- `EMBEDROUTE_NODE_ID`: unique node identifier (defaults to `node-<pid>`).
- `EMBEDROUTE_LEASE_TTL_MS`: lease expiration window in milliseconds (default `5000`, minimum `100`).

### Guarantees
1. **Atomic CAS writes:** Lease updates write a sibling temp file, call `sync_all()`, and atomically rename into place.
2. **Monotonic `leader_epoch`:** Every new leader promotion after TTL expiry increments `leader_epoch`.
3. **Split-brain guard:** `POST /v1/routes/mutate` checks live leadership when `EMBEDROUTE_HA_LEASE_PATH` is set. Standby nodes reject direct writes with `409 Conflict` naming the active leader and epoch.
4. **Live status endpoint:** `GET /v1/ha/status` returns `{ role, node_id, lease_holder, leader_epoch, expires_at_ms }`.

## 2. Pluggable Snapshot Backend (`StateSnapshotBackend`)
`crates/router/src/lib.rs` defines:

```rust
pub trait StateSnapshotBackend: Send + Sync {
    fn load(&self) -> Result<Option<Vec<u8>>, RouterError>;
    fn store(&self, bytes: &[u8]) -> Result<(), RouterError>;
}
```

- `LocalFsSnapshotBackend` provides the default atomic temp-file + `sync_all` + rename implementation.
- External control planes can implement `StateSnapshotBackend` against PostgreSQL, etcd, or S3-compatible object storage while reusing `RouteStore`, CRC32 WAL replay, tombstones, and generation fencing unchanged.
