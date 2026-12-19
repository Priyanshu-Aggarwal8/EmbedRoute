use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use embedroute_router::{
    Generation, PersistenceFaultPoint, RouteDefinition, RouteMutation, RouteStateSnapshot,
    RouteStore, RouterConfig, RouterError, TextEmbedder, wal_path_for,
};

struct KeywordEmbedder;

impl TextEmbedder for KeywordEmbedder {
    fn dim(&self) -> usize {
        3
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, RouterError> {
        let lower = text.to_ascii_lowercase();
        if lower.contains("invoice") || lower.contains("billing") {
            Ok(vec![1.0, 0.0, 0.0])
        } else if lower.contains("gpu") || lower.contains("shader") {
            Ok(vec![0.0, 1.0, 0.0])
        } else {
            Ok(vec![0.0, 0.0, 1.0])
        }
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "embedroute_wal_fault_{label}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn state_path(&self) -> PathBuf {
        self.path.join("routes.state.json")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn upsert(generation: u64, name: &str, utterance: &str) -> RouteMutation {
    RouteMutation::Upsert {
        generation: Generation(generation),
        route: RouteDefinition {
            name: name.to_string(),
            utterances: vec![utterance.to_string()],
            threshold: 0.8,
        },
    }
}

fn delete(generation: u64, name: &str) -> RouteMutation {
    RouteMutation::Delete {
        generation: Generation(generation),
        name: name.to_string(),
    }
}

fn tmp_files_in(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().ends_with(".tmp"))
        })
        .collect()
}

fn read_snapshot(path: &Path) -> RouteStateSnapshot {
    let bytes = std::fs::read(path).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn injected_err(point: PersistenceFaultPoint) -> RouterError {
    RouterError::Io(std::io::Error::other(format!(
        "injected fault at {point:?}"
    )))
}

#[test]
fn fault_before_wal_sync_torn_tail_rolls_back_and_retry_is_idempotent() {
    let dir = TempDir::new("before_wal_sync");
    let state_path = dir.state_path();
    let wal_path = wal_path_for(&state_path);
    let armed = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));
    let baseline_wal_len = Arc::new(AtomicUsize::new(0));

    let hook = {
        let armed = armed.clone();
        let hits = hits.clone();
        let baseline_wal_len = baseline_wal_len.clone();
        let wal_path = wal_path.clone();
        Arc::new(move |point: PersistenceFaultPoint| {
            if point == PersistenceFaultPoint::BeforeWalSync && armed.load(Ordering::SeqCst) {
                hits.fetch_add(1, Ordering::SeqCst);
                let prev_len = baseline_wal_len.load(Ordering::SeqCst) as u64;
                let current_len = std::fs::metadata(&wal_path).unwrap().len();
                assert!(
                    current_len > prev_len,
                    "frame must be written before BeforeWalSync hook"
                );
                // Simulate a partial/torn trailing write before sync_data() completed.
                let f = std::fs::OpenOptions::new()
                    .write(true)
                    .open(&wal_path)
                    .unwrap();
                f.set_len(prev_len + 5).unwrap();
                return Err(injected_err(point));
            }
            Ok(())
        })
    };

    let embedder = Arc::new(KeywordEmbedder);
    let store = RouteStore::load_or_new(
        embedder.clone(),
        RouterConfig::default(),
        state_path.clone(),
    )
    .unwrap()
    .with_wal_compact_every(10)
    .with_persistence_fault_hook(hook);

    assert!(
        store
            .apply(upsert(1, "billing", "check my invoice"))
            .unwrap()
            .applied
    );
    assert!(store.apply(delete(2, "billing")).unwrap().applied);
    assert!(
        store
            .apply(upsert(3, "ops", "restart service"))
            .unwrap()
            .applied
    );

    let prev_wal_len = store.wal().unwrap().len_bytes();
    baseline_wal_len.store(prev_wal_len as usize, Ordering::SeqCst);
    armed.store(true, Ordering::SeqCst);

    let gpu_gen4 = upsert(4, "gpu", "compile wgsl shader");
    let err = store.apply(gpu_gen4.clone()).unwrap_err();
    assert!(err.to_string().contains("BeforeWalSync"));
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // Un-ACKed torn mutation must not mutate in-memory state.
    assert_eq!(store.active_generation().unwrap(), Generation(3));
    assert!(
        !store
            .current_router()
            .unwrap()
            .route("gpu shader")
            .unwrap()
            .matched
    );
    assert!(
        !store
            .current_router()
            .unwrap()
            .route("check my invoice")
            .unwrap()
            .matched
    );
    assert!(
        store
            .current_router()
            .unwrap()
            .route("restart service")
            .unwrap()
            .matched
    );
    drop(store);

    // Reopen over the torn WAL tail: torn bytes must be ignored and truncated back cleanly.
    let recovered = RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
    assert_eq!(recovered.active_generation().unwrap(), Generation(3));
    assert_eq!(recovered.wal().unwrap().len_bytes(), prev_wal_len);

    let summary = recovered.snapshot_summary().unwrap();
    assert_eq!(summary.active_count, 1);
    assert_eq!(summary.tombstone_count, 1);

    let router = recovered.current_router().unwrap();
    assert!(router.route("restart service").unwrap().matched);
    assert!(!router.route("check my invoice").unwrap().matched);
    assert!(!router.route("gpu shader").unwrap().matched);

    // Tombstone at gen 2 still blocks older upsert at gen 1; older ops upsert at gen 2 is blocked.
    assert!(
        !recovered
            .apply(upsert(1, "billing", "check my invoice"))
            .unwrap()
            .applied
    );
    assert!(
        !recovered
            .apply(upsert(2, "ops", "stale ops"))
            .unwrap()
            .applied
    );

    // Retrying the failed gen 4 mutation now commits cleanly and repeated retry is idempotent.
    let first_retry = recovered.apply(gpu_gen4.clone()).unwrap();
    assert!(first_retry.applied);
    assert_eq!(first_retry.active_generation, Generation(4));
    assert!(
        recovered
            .current_router()
            .unwrap()
            .route("gpu shader")
            .unwrap()
            .matched
    );

    let second_retry = recovered.apply(gpu_gen4).unwrap();
    assert!(!second_retry.applied);
    assert_eq!(second_retry.active_generation, Generation(4));
}

#[test]
fn fault_after_wal_append_replays_cleanly_without_snapshot_temp_and_retry_is_idempotent() {
    let dir = TempDir::new("after_wal_append");
    let state_path = dir.state_path();
    let armed = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));

    let hook = {
        let armed = armed.clone();
        let hits = hits.clone();
        Arc::new(move |point: PersistenceFaultPoint| {
            if point == PersistenceFaultPoint::AfterWalAppend && armed.load(Ordering::SeqCst) {
                hits.fetch_add(1, Ordering::SeqCst);
                return Err(injected_err(point));
            }
            Ok(())
        })
    };

    let embedder = Arc::new(KeywordEmbedder);
    let store = RouteStore::load_or_new(
        embedder.clone(),
        RouterConfig::default(),
        state_path.clone(),
    )
    .unwrap()
    .with_wal_compact_every(2)
    .with_persistence_fault_hook(hook);

    assert!(
        store
            .apply(upsert(1, "billing", "check my invoice"))
            .unwrap()
            .applied
    );
    assert!(store.apply(delete(2, "billing")).unwrap().applied);
    assert_eq!(read_snapshot(&state_path).generation, Generation(2));
    assert_eq!(store.wal().unwrap().len_bytes(), 0);

    assert!(
        store
            .apply(upsert(3, "ops", "restart service"))
            .unwrap()
            .applied
    );

    // Gen 4 would trigger compaction (wal_entries == 2), so aborting at AfterWalAppend
    // must happen before any compaction temp snapshot write.
    armed.store(true, Ordering::SeqCst);
    let gpu_gen4 = upsert(4, "gpu", "compile wgsl shader");
    let err = store.apply(gpu_gen4.clone()).unwrap_err();
    assert!(err.to_string().contains("AfterWalAppend"));
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    assert!(tmp_files_in(&dir.path).is_empty());
    assert_eq!(read_snapshot(&state_path).generation, Generation(2));
    assert!(store.wal().unwrap().len_bytes() > 0);
    drop(store);

    let recovered = RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
    assert_eq!(recovered.active_generation().unwrap(), Generation(4));

    let summary = recovered.snapshot_summary().unwrap();
    assert_eq!(summary.active_count, 2);
    assert_eq!(summary.tombstone_count, 1);

    let router = recovered.current_router().unwrap();
    assert!(router.route("gpu shader").unwrap().matched);
    assert_eq!(router.route("gpu shader").unwrap().route, "gpu");
    assert!(router.route("restart service").unwrap().matched);
    assert!(!router.route("check my invoice").unwrap().matched);

    // Tombstone blocks older upsert; retrying un-ACKed committed gen 4 is idempotent.
    assert!(
        !recovered
            .apply(upsert(1, "billing", "check my invoice"))
            .unwrap()
            .applied
    );
    assert!(!recovered.apply(delete(2, "billing")).unwrap().applied);
    let retry = recovered.apply(gpu_gen4).unwrap();
    assert!(!retry.applied);
    assert_eq!(retry.active_generation, Generation(4));
}

#[test]
fn fault_after_snapshot_temp_write_preserves_prior_snapshot_and_replays_wal() {
    let dir = TempDir::new("after_snapshot_temp_write");
    let state_path = dir.state_path();
    let armed = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));

    let hook = {
        let armed = armed.clone();
        let hits = hits.clone();
        Arc::new(move |point: PersistenceFaultPoint| {
            if point == PersistenceFaultPoint::AfterSnapshotTempWrite
                && armed.load(Ordering::SeqCst)
            {
                hits.fetch_add(1, Ordering::SeqCst);
                return Err(injected_err(point));
            }
            Ok(())
        })
    };

    let embedder = Arc::new(KeywordEmbedder);
    let store = RouteStore::load_or_new(
        embedder.clone(),
        RouterConfig::default(),
        state_path.clone(),
    )
    .unwrap()
    .with_wal_compact_every(2)
    .with_persistence_fault_hook(hook);

    assert!(
        store
            .apply(upsert(1, "billing", "check my invoice"))
            .unwrap()
            .applied
    );
    assert!(store.apply(delete(2, "billing")).unwrap().applied);
    assert_eq!(read_snapshot(&state_path).generation, Generation(2));
    assert_eq!(store.wal().unwrap().len_bytes(), 0);

    assert!(
        store
            .apply(upsert(3, "ops", "restart service"))
            .unwrap()
            .applied
    );

    armed.store(true, Ordering::SeqCst);
    let gpu_gen4 = upsert(4, "gpu", "compile wgsl shader");
    let err = store.apply(gpu_gen4.clone()).unwrap_err();
    assert!(err.to_string().contains("AfterSnapshotTempWrite"));
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // Temp snapshot file was written, prior snapshot remains intact at gen 2, and WAL is intact.
    assert_eq!(tmp_files_in(&dir.path).len(), 1);
    assert_eq!(read_snapshot(&state_path).generation, Generation(2));
    assert!(store.wal().unwrap().len_bytes() > 0);
    drop(store);

    let recovered =
        RouteStore::load_or_new(embedder, RouterConfig::default(), state_path.clone()).unwrap();
    assert_eq!(recovered.active_generation().unwrap(), Generation(4));

    let summary = recovered.snapshot_summary().unwrap();
    assert_eq!(summary.active_count, 2);
    assert_eq!(summary.tombstone_count, 1);

    let router = recovered.current_router().unwrap();
    assert!(router.route("gpu shader").unwrap().matched);
    assert_eq!(router.route("gpu shader").unwrap().route, "gpu");
    assert!(router.route("restart service").unwrap().matched);
    assert!(!router.route("check my invoice").unwrap().matched);

    // Tombstone fencing and idempotent retries both hold across recovery.
    assert!(
        !recovered
            .apply(upsert(1, "billing", "check my invoice"))
            .unwrap()
            .applied
    );
    let retry = recovered.apply(gpu_gen4).unwrap();
    assert!(!retry.applied);
    assert_eq!(retry.active_generation, Generation(4));

    // A subsequent compaction cleanly advances the live snapshot and truncates the WAL.
    recovered.compact_snapshot().unwrap();
    assert_eq!(read_snapshot(&state_path).generation, Generation(4));
    assert_eq!(recovered.wal().unwrap().len_bytes(), 0);
}

#[test]
fn fault_after_snapshot_rename_before_ack_persists_snapshot_and_retry_is_idempotent() {
    let dir = TempDir::new("after_snapshot_rename");
    let state_path = dir.state_path();
    let armed = Arc::new(AtomicBool::new(false));
    let hits = Arc::new(AtomicUsize::new(0));

    let hook = {
        let armed = armed.clone();
        let hits = hits.clone();
        Arc::new(move |point: PersistenceFaultPoint| {
            if point == PersistenceFaultPoint::AfterSnapshotRenameBeforeAck
                && armed.load(Ordering::SeqCst)
            {
                hits.fetch_add(1, Ordering::SeqCst);
                return Err(injected_err(point));
            }
            Ok(())
        })
    };

    let embedder = Arc::new(KeywordEmbedder);
    let store = RouteStore::load_or_new(
        embedder.clone(),
        RouterConfig::default(),
        state_path.clone(),
    )
    .unwrap()
    .with_wal_compact_every(2)
    .with_persistence_fault_hook(hook);

    assert!(
        store
            .apply(upsert(1, "billing", "check my invoice"))
            .unwrap()
            .applied
    );
    assert!(store.apply(delete(2, "billing")).unwrap().applied);
    assert_eq!(read_snapshot(&state_path).generation, Generation(2));
    assert_eq!(store.wal().unwrap().len_bytes(), 0);

    assert!(
        store
            .apply(upsert(3, "ops", "restart service"))
            .unwrap()
            .applied
    );

    armed.store(true, Ordering::SeqCst);
    let gpu_gen4 = upsert(4, "gpu", "compile wgsl shader");
    let err = store.apply(gpu_gen4.clone()).unwrap_err();
    assert!(err.to_string().contains("AfterSnapshotRenameBeforeAck"));
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    // Rename already committed gen 4 to state_path with no leftover .tmp; WAL awaits truncation.
    assert!(tmp_files_in(&dir.path).is_empty());
    assert_eq!(read_snapshot(&state_path).generation, Generation(4));
    assert!(store.wal().unwrap().len_bytes() > 0);
    drop(store);

    let recovered = RouteStore::load_or_new(embedder, RouterConfig::default(), state_path).unwrap();
    assert_eq!(recovered.active_generation().unwrap(), Generation(4));

    let summary = recovered.snapshot_summary().unwrap();
    assert_eq!(summary.active_count, 2);
    assert_eq!(summary.tombstone_count, 1);

    let router = recovered.current_router().unwrap();
    assert!(router.route("gpu shader").unwrap().matched);
    assert_eq!(router.route("gpu shader").unwrap().route, "gpu");
    assert!(router.route("restart service").unwrap().matched);
    assert!(!router.route("check my invoice").unwrap().matched);

    // Stale upsert against tombstoned route is rejected; retrying un-ACKed gen 4 is idempotent.
    assert!(
        !recovered
            .apply(upsert(1, "billing", "check my invoice"))
            .unwrap()
            .applied
    );
    assert!(
        !recovered
            .apply(upsert(2, "ops", "stale ops"))
            .unwrap()
            .applied
    );
    let retry = recovered.apply(gpu_gen4).unwrap();
    assert!(!retry.applied);
    assert_eq!(retry.active_generation, Generation(4));
}
