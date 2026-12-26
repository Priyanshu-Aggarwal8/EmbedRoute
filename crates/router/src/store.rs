use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::wal::{PersistenceFaultHook, PersistenceFaultPoint, RouteWal, wal_path_for};
use super::{
    MatrixScorer, RouteDefinition, RouterConfig, RouterError, SemanticRouter, TextEmbedder,
    write_atomic_with_fault_hook,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
pub struct Generation(pub u64);

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RouteMutation {
    Upsert {
        generation: Generation,
        route: RouteDefinition,
    },
    Delete {
        generation: Generation,
        name: String,
    },
}

impl RouteMutation {
    pub fn generation(&self) -> Generation {
        match self {
            Self::Upsert { generation, .. } | Self::Delete { generation, .. } => *generation,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Upsert { route, .. } => &route.name,
            Self::Delete { name, .. } => name,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MutationOutcome {
    pub applied: bool,
    pub accepted_generation: Generation,
    pub active_generation: Generation,
    pub embed_ms: f64,
    pub accept_to_visible_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RouteRecord {
    Active {
        generation: Generation,
        route: RouteDefinition,
    },
    Tombstone {
        generation: Generation,
    },
}

impl RouteRecord {
    pub fn generation(&self) -> Generation {
        match self {
            Self::Active { generation, .. } | Self::Tombstone { generation } => *generation,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RouteStateSnapshot {
    pub generation: Generation,
    #[serde(default)]
    pub tombstone_gc_watermark: Generation,
    pub records: BTreeMap<String, RouteRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteRecordSummary {
    pub name: String,
    pub generation: Generation,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub utterance_count: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteStateSummary {
    pub active_generation: Generation,
    pub active_count: usize,
    pub tombstone_count: usize,
    pub routes: Vec<RouteRecordSummary>,
}

pub const DEFAULT_WAL_COMPACT_EVERY: usize = 64;

pub(super) fn default_wal_compact_every() -> usize {
    std::env::var("EMBEDROUTE_WAL_COMPACT_EVERY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_WAL_COMPACT_EVERY)
}

pub(super) struct RouteStoreState {
    records: BTreeMap<String, RouteRecord>,
    active_generation: Generation,
    tombstone_gc_watermark: Generation,
    wal_entries_since_compact: usize,
}

pub type MatrixScorerFactory =
    Arc<dyn Fn(&[f32], usize) -> Option<Arc<dyn MatrixScorer>> + Send + Sync>;

pub struct RouteStore {
    embedder: Arc<dyn TextEmbedder>,
    config: RouterConfig,
    semantic_cache: Option<(usize, f32)>,
    scorer_factory: Option<MatrixScorerFactory>,
    state_path: Option<PathBuf>,
    wal: Option<RouteWal>,
    compact_every: usize,
    fault_hook: Option<PersistenceFaultHook>,
    state: Mutex<RouteStoreState>,
    router: RwLock<Arc<SemanticRouter>>,
    active_gen: AtomicU64,
}

impl RouteStore {
    pub fn new(
        embedder: Arc<dyn TextEmbedder>,
        config: RouterConfig,
        state_path: Option<PathBuf>,
    ) -> Self {
        let router = Arc::new(SemanticRouter::empty(embedder.clone(), config.clone()));
        let wal = state_path
            .as_deref()
            .and_then(|path| RouteWal::open(wal_path_for(path)).ok());
        Self {
            embedder,
            config,
            semantic_cache: None,
            scorer_factory: None,
            state_path,
            wal,
            compact_every: default_wal_compact_every(),
            fault_hook: None,
            state: Mutex::new(RouteStoreState {
                records: BTreeMap::new(),
                active_generation: Generation(0),
                tombstone_gc_watermark: Generation(0),
                wal_entries_since_compact: 0,
            }),
            router: RwLock::new(router),
            active_gen: AtomicU64::new(0),
        }
    }

    pub fn load_or_new(
        embedder: Arc<dyn TextEmbedder>,
        config: RouterConfig,
        state_path: PathBuf,
    ) -> Result<Self, RouterError> {
        let wal_path = wal_path_for(&state_path);
        let wal_exists = wal_path.exists();
        let wal = RouteWal::open(wal_path)?;

        let mut snapshot = if state_path.exists() {
            let bytes = std::fs::read(&state_path)?;
            serde_json::from_slice::<RouteStateSnapshot>(&bytes)
                .map_err(|e| RouterError::InvalidState(e.to_string()))?
        } else {
            RouteStateSnapshot::default()
        };

        let mut wal_entries_since_compact = 0_usize;
        if wal_exists {
            let entries = wal.replay()?;
            wal_entries_since_compact = entries.len();
            for mutation in entries {
                let incoming_gen = mutation.generation();
                if incoming_gen <= snapshot.tombstone_gc_watermark {
                    continue;
                }
                if let Some(existing) = snapshot.records.get(mutation.name())
                    && incoming_gen <= existing.generation()
                {
                    continue;
                }
                apply_mutation_to_records(&mut snapshot.records, mutation);
                snapshot.generation = snapshot.generation.max(incoming_gen);
            }
        }

        let (router, _) =
            build_router_from_records(embedder.clone(), &config, None, None, &snapshot.records)?;
        let active_gen = snapshot.generation.0;
        Ok(Self {
            embedder,
            config,
            semantic_cache: None,
            scorer_factory: None,
            state_path: Some(state_path),
            wal: Some(wal),
            compact_every: default_wal_compact_every(),
            fault_hook: None,
            state: Mutex::new(RouteStoreState {
                records: snapshot.records,
                active_generation: snapshot.generation,
                tombstone_gc_watermark: snapshot.tombstone_gc_watermark,
                wal_entries_since_compact,
            }),
            router: RwLock::new(Arc::new(router)),
            active_gen: AtomicU64::new(active_gen),
        })
    }

    pub fn with_wal_compact_every(mut self, n: usize) -> Self {
        self.compact_every = n.max(1);
        self
    }

    pub fn with_persistence_fault_hook(mut self, hook: PersistenceFaultHook) -> Self {
        self.fault_hook = Some(hook);
        self
    }

    pub fn wal(&self) -> Option<&RouteWal> {
        self.wal.as_ref()
    }

    pub fn tombstone_gc_watermark(&self) -> Result<Generation, RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        Ok(guard.tombstone_gc_watermark)
    }

    pub fn compact_tombstones(&self, watermark: Generation) -> Result<usize, RouterError> {
        let mut guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        let before = guard.records.len();
        let mut next_records = guard.records.clone();
        next_records.retain(|_, record| match record {
            RouteRecord::Tombstone { generation } => *generation > watermark,
            RouteRecord::Active { .. } => true,
        });
        let removed = before - next_records.len();
        let next_watermark = guard.tombstone_gc_watermark.max(watermark);
        if let Some(path) = &self.state_path {
            persist_route_state_with_hook(
                path,
                guard.active_generation,
                next_watermark,
                &next_records,
                self.fault_hook.as_ref(),
            )?;
            if let Some(wal) = &self.wal {
                wal.truncate()?;
            }
            guard.wal_entries_since_compact = 0;
        }
        guard.records = next_records;
        guard.tombstone_gc_watermark = next_watermark;
        Ok(removed)
    }

    pub fn compact_snapshot(&self) -> Result<(), RouterError> {
        let Some(path) = &self.state_path else {
            return Ok(());
        };
        let mut guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        compact_state_locked(
            path,
            self.wal.as_ref(),
            &mut guard,
            self.fault_hook.as_ref(),
        )
    }

    pub fn with_matrix_scorer_factory(
        mut self,
        factory: MatrixScorerFactory,
    ) -> Result<Self, RouterError> {
        self.scorer_factory = Some(factory);
        let next = {
            let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
            build_router_from_records(
                self.embedder.clone(),
                &self.config,
                self.semantic_cache,
                self.scorer_factory.as_ref(),
                &guard.records,
            )?
            .0
        };
        {
            let mut router_guard = self
                .router
                .write()
                .map_err(|_| RouterError::CachePoisoned)?;
            *router_guard = Arc::new(next);
        }
        Ok(self)
    }

    pub fn with_semantic_cache(
        mut self,
        capacity: usize,
        threshold: f32,
    ) -> Result<Self, RouterError> {
        if !threshold.is_finite() || !(-1.0..=1.0).contains(&threshold) {
            return Err(RouterError::InvalidThreshold {
                name: "semantic_cache".to_string(),
                threshold,
            });
        }
        self.semantic_cache = Some((capacity, threshold));
        let next = {
            let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
            build_router_from_records(
                self.embedder.clone(),
                &self.config,
                self.semantic_cache,
                self.scorer_factory.as_ref(),
                &guard.records,
            )?
            .0
        };
        {
            let mut router_guard = self
                .router
                .write()
                .map_err(|_| RouterError::CachePoisoned)?;
            *router_guard = Arc::new(next);
        }
        Ok(self)
    }

    pub fn current_router(&self) -> Result<Arc<SemanticRouter>, RouterError> {
        self.router
            .read()
            .map(|g| g.clone())
            .map_err(|_| RouterError::CachePoisoned)
    }

    pub fn current_router_with_generation(
        &self,
    ) -> Result<(Arc<SemanticRouter>, Generation), RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        let router = self
            .router
            .read()
            .map_err(|_| RouterError::CachePoisoned)?
            .clone();
        Ok((router, guard.active_generation))
    }

    pub fn active_generation(&self) -> Result<Generation, RouterError> {
        Ok(Generation(self.active_gen.load(Ordering::Acquire)))
    }

    pub fn active_routes(&self) -> Result<Vec<RouteDefinition>, RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        Ok(guard
            .records
            .values()
            .filter_map(|r| match r {
                RouteRecord::Active { route, .. } => Some(route.clone()),
                RouteRecord::Tombstone { .. } => None,
            })
            .collect())
    }

    pub fn snapshot(&self) -> Result<RouteStateSnapshot, RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        Ok(RouteStateSnapshot {
            generation: guard.active_generation,
            tombstone_gc_watermark: guard.tombstone_gc_watermark,
            records: guard.records.clone(),
        })
    }

    pub fn replay_since(&self, since_gen: Generation) -> Result<Vec<RouteMutation>, RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        let wal_entries = match &self.wal {
            Some(wal) => wal.replay_since(since_gen)?,
            None => Vec::new(),
        };
        let mut missing: Vec<RouteMutation> = guard
            .records
            .iter()
            .filter(|(name, rec)| {
                rec.generation() > since_gen
                    && !wal_entries
                        .iter()
                        .any(|m| m.name() == name.as_str() && m.generation() == rec.generation())
            })
            .map(|(name, rec)| match rec {
                RouteRecord::Active { generation, route } => RouteMutation::Upsert {
                    generation: *generation,
                    route: route.clone(),
                },
                RouteRecord::Tombstone { generation } => RouteMutation::Delete {
                    generation: *generation,
                    name: name.clone(),
                },
            })
            .collect();
        missing.sort_by(|a, b| {
            a.generation()
                .cmp(&b.generation())
                .then_with(|| a.name().cmp(b.name()))
        });
        missing.extend(wal_entries);
        Ok(missing)
    }

    pub fn apply_batch(
        &self,
        mutations: Vec<RouteMutation>,
    ) -> Result<Vec<MutationOutcome>, RouterError> {
        let mut outcomes = Vec::with_capacity(mutations.len());
        for mutation in mutations {
            outcomes.push(self.apply(mutation)?);
        }
        Ok(outcomes)
    }

    pub fn replace_from_snapshot(&self, snapshot: RouteStateSnapshot) -> Result<(), RouterError> {
        let mut guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        let should_advance = snapshot.generation >= guard.active_generation
            || snapshot.tombstone_gc_watermark > guard.tombstone_gc_watermark;
        if !should_advance {
            return Ok(());
        }
        let next_watermark = guard
            .tombstone_gc_watermark
            .max(snapshot.tombstone_gc_watermark);
        let next_gen = guard.active_generation.max(snapshot.generation);
        let mut next_records = snapshot.records;
        if snapshot.generation < guard.active_generation {
            for (name, rec) in &guard.records {
                if rec.generation() > next_watermark {
                    let keep_local = next_records
                        .get(name)
                        .is_none_or(|snap_rec| rec.generation() > snap_rec.generation());
                    if keep_local {
                        next_records.insert(name.clone(), rec.clone());
                    }
                }
            }
        }
        next_records.retain(|_, record| match record {
            RouteRecord::Tombstone { generation } => *generation > next_watermark,
            RouteRecord::Active { .. } => true,
        });
        let (next_router, _) = build_router_from_records(
            self.embedder.clone(),
            &self.config,
            self.semantic_cache,
            self.scorer_factory.as_ref(),
            &next_records,
        )?;
        if let Some(path) = &self.state_path {
            persist_route_state_with_hook(
                path,
                next_gen,
                next_watermark,
                &next_records,
                self.fault_hook.as_ref(),
            )?;
            if let Some(wal) = &self.wal
                && let Err(first_err) = wal.truncate()
            {
                tracing::warn!(
                    error = %first_err,
                    "WAL truncate failed after snapshot replace; retrying once"
                );
                if let Err(retry_err) = wal.truncate() {
                    tracing::warn!(
                        error = %retry_err,
                        "WAL truncate retry failed after snapshot replace; deferring to subsequent compaction"
                    );
                }
            }
        }
        let mut router_guard = self
            .router
            .write()
            .map_err(|_| RouterError::CachePoisoned)?;
        *router_guard = Arc::new(next_router);
        drop(router_guard);
        guard.records = next_records;
        guard.active_generation = next_gen;
        guard.tombstone_gc_watermark = next_watermark;
        guard.wal_entries_since_compact = 0;
        self.active_gen.store(next_gen.0, Ordering::Release);
        Ok(())
    }

    pub fn snapshot_summary(&self) -> Result<RouteStateSummary, RouterError> {
        let guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        let mut active_count = 0_usize;
        let mut tombstone_count = 0_usize;
        let mut routes = Vec::with_capacity(guard.records.len());
        for (name, record) in &guard.records {
            match record {
                RouteRecord::Active { generation, route } => {
                    active_count += 1;
                    routes.push(RouteRecordSummary {
                        name: name.clone(),
                        generation: *generation,
                        kind: "active".to_string(),
                        utterance_count: Some(route.utterances.len()),
                    });
                }
                RouteRecord::Tombstone { generation } => {
                    tombstone_count += 1;
                    routes.push(RouteRecordSummary {
                        name: name.clone(),
                        generation: *generation,
                        kind: "tombstone".to_string(),
                        utterance_count: None,
                    });
                }
            }
        }
        Ok(RouteStateSummary {
            active_generation: guard.active_generation,
            active_count,
            tombstone_count,
            routes,
        })
    }

    pub fn seed_if_empty(
        &self,
        routes: Vec<RouteDefinition>,
        generation: Generation,
    ) -> Result<bool, RouterError> {
        let mut guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;
        if !guard.records.is_empty()
            || guard.active_generation.0 > 0
            || guard.tombstone_gc_watermark.0 > 0
        {
            return Ok(false);
        }
        let mut next_records = BTreeMap::new();
        for route in routes {
            next_records.insert(
                route.name.clone(),
                RouteRecord::Active { generation, route },
            );
        }
        let (next_router, _) = build_router_from_records(
            self.embedder.clone(),
            &self.config,
            self.semantic_cache,
            self.scorer_factory.as_ref(),
            &next_records,
        )?;
        let next_gen = guard.active_generation.max(generation);
        if let Some(path) = &self.state_path {
            persist_route_state(path, next_gen, guard.tombstone_gc_watermark, &next_records)?;
            if let Some(wal) = &self.wal {
                wal.truncate()?;
            }
        }
        let mut router_guard = self
            .router
            .write()
            .map_err(|_| RouterError::CachePoisoned)?;
        *router_guard = Arc::new(next_router);
        guard.records = next_records;
        guard.active_generation = next_gen;
        guard.wal_entries_since_compact = 0;
        self.active_gen.store(next_gen.0, Ordering::Release);
        Ok(true)
    }

    pub fn apply(&self, mutation: RouteMutation) -> Result<MutationOutcome, RouterError> {
        let accepted_at = Instant::now();
        let incoming_gen = mutation.generation();
        let mut guard = self.state.lock().map_err(|_| RouterError::CachePoisoned)?;

        if incoming_gen <= guard.tombstone_gc_watermark {
            return Ok(MutationOutcome {
                applied: false,
                accepted_generation: incoming_gen,
                active_generation: guard.active_generation,
                embed_ms: 0.0,
                accept_to_visible_ms: accepted_at.elapsed().as_secs_f64() * 1000.0,
            });
        }

        if let Some(existing) = guard.records.get(mutation.name())
            && incoming_gen <= existing.generation()
        {
            return Ok(MutationOutcome {
                applied: false,
                accepted_generation: incoming_gen,
                active_generation: guard.active_generation,
                embed_ms: 0.0,
                accept_to_visible_ms: accepted_at.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let current_router = self
            .router
            .read()
            .map_err(|_| RouterError::CachePoisoned)?
            .clone();
        let (next_router, embed_ms) = current_router.apply_mutation_incremental(
            &mutation,
            self.semantic_cache,
            self.scorer_factory.as_ref(),
        )?;

        let mut next_records = guard.records.clone();
        apply_mutation_to_records(&mut next_records, mutation.clone());
        let next_gen = guard.active_generation.max(incoming_gen);
        let opened_wal = match (&self.wal, &self.state_path) {
            (None, Some(path)) => Some(RouteWal::open(wal_path_for(path))?),
            _ => None,
        };
        let wal_ref = self.wal.as_ref().or(opened_wal.as_ref());
        if let Some(wal) = wal_ref {
            wal.append_and_sync_with_hook(&mutation, self.fault_hook.as_ref())?;
            if let Some(hook) = &self.fault_hook {
                hook(PersistenceFaultPoint::AfterWalAppend)?;
            }
        }

        let mut router_guard = self
            .router
            .write()
            .map_err(|_| RouterError::CachePoisoned)?;
        *router_guard = Arc::new(next_router);
        drop(router_guard);

        guard.records = next_records;
        guard.active_generation = next_gen;
        if wal_ref.is_some() {
            guard.wal_entries_since_compact += 1;
        }
        self.active_gen.store(next_gen.0, Ordering::Release);

        let accept_to_visible_ms = accepted_at.elapsed().as_secs_f64() * 1000.0;

        if guard.wal_entries_since_compact >= self.compact_every
            && let Some(path) = &self.state_path
        {
            compact_state_locked(path, wal_ref, &mut guard, self.fault_hook.as_ref())?;
        }

        Ok(MutationOutcome {
            applied: true,
            accepted_generation: incoming_gen,
            active_generation: next_gen,
            embed_ms,
            accept_to_visible_ms,
        })
    }
}

pub(super) fn apply_mutation_to_records(
    records: &mut BTreeMap<String, RouteRecord>,
    mutation: RouteMutation,
) {
    match mutation {
        RouteMutation::Upsert { generation, route } => {
            records.insert(
                route.name.clone(),
                RouteRecord::Active { generation, route },
            );
        }
        RouteMutation::Delete { generation, name } => {
            records.insert(name, RouteRecord::Tombstone { generation });
        }
    }
}

pub(super) fn compact_state_locked(
    path: &Path,
    wal: Option<&RouteWal>,
    guard: &mut RouteStoreState,
    fault_hook: Option<&PersistenceFaultHook>,
) -> Result<(), RouterError> {
    persist_route_state_with_hook(
        path,
        guard.active_generation,
        guard.tombstone_gc_watermark,
        &guard.records,
        fault_hook,
    )?;
    if let Some(wal) = wal {
        wal.truncate()?;
    }
    guard.wal_entries_since_compact = 0;
    Ok(())
}

pub(super) fn build_router_from_records(
    embedder: Arc<dyn TextEmbedder>,
    config: &RouterConfig,
    semantic_cache: Option<(usize, f32)>,
    scorer_factory: Option<&MatrixScorerFactory>,
    records: &BTreeMap<String, RouteRecord>,
) -> Result<(SemanticRouter, f64), RouterError> {
    let routes: Vec<RouteDefinition> = records
        .values()
        .filter_map(|r| match r {
            RouteRecord::Active { route, .. } => Some(route.clone()),
            RouteRecord::Tombstone { .. } => None,
        })
        .collect();
    let embed_start = Instant::now();
    let mut router = if routes.is_empty() {
        SemanticRouter::empty(embedder, config.clone())
    } else {
        SemanticRouter::new(embedder, routes, config.clone())?
    };
    let embed_ms = embed_start.elapsed().as_secs_f64() * 1000.0;
    if let Some((cap, threshold)) = semantic_cache {
        router = router.with_semantic_cache(cap, threshold)?;
    }
    if let Some(factory) = scorer_factory
        && router.num_utterances() >= 64
        && let Some(scorer) = factory(router.utterance_matrix(), router.num_utterances())
    {
        router = router.with_matrix_scorer(scorer);
    }
    Ok((router, embed_ms))
}

pub(super) fn persist_route_state(
    path: &Path,
    generation: Generation,
    tombstone_gc_watermark: Generation,
    records: &BTreeMap<String, RouteRecord>,
) -> Result<(), RouterError> {
    persist_route_state_with_hook(path, generation, tombstone_gc_watermark, records, None)
}

pub(super) fn persist_route_state_with_hook(
    path: &Path,
    generation: Generation,
    tombstone_gc_watermark: Generation,
    records: &BTreeMap<String, RouteRecord>,
    fault_hook: Option<&PersistenceFaultHook>,
) -> Result<(), RouterError> {
    let snapshot = RouteStateSnapshot {
        generation,
        tombstone_gc_watermark,
        records: records.clone(),
    };
    let bytes = serde_json::to_vec_pretty(&snapshot)
        .map_err(|e| RouterError::InvalidState(e.to_string()))?;
    write_atomic_with_fault_hook(path, &bytes, fault_hook)?;
    Ok(())
}
