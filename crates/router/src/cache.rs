use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::{RouteDecision, RouterError, write_atomic};

pub(super) struct ExactCache {
    pub(super) capacity: usize,
    pub(super) entries: HashMap<String, RouteDecision>,
    pub(super) order: VecDeque<String>,
}

impl ExactCache {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub(super) fn get(&self, key: &str) -> Option<RouteDecision> {
        self.entries.get(key).cloned()
    }

    pub(super) fn insert(&mut self, key: String, decision: RouteDecision) {
        if self.capacity == 0 {
            return;
        }
        if !self.entries.contains_key(&key) {
            if self.entries.len() >= self.capacity
                && let Some(oldest) = self.order.pop_front()
            {
                self.entries.remove(&oldest);
            }
            self.order.push_back(key.clone());
        }
        self.entries.insert(key, decision);
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RouterStats {
    pub total_requests: u64,
    pub l1_hits: u64,
    pub l1_5_hits: u64,
    pub misses: u64,
    pub l1_entries: usize,
    pub l1_5_entries: usize,
}

pub trait StateSnapshotBackend: Send + Sync {
    fn load(&self) -> Result<Option<Vec<u8>>, RouterError>;
    fn store(&self, bytes: &[u8]) -> Result<(), RouterError>;
}

pub struct LocalFsSnapshotBackend {
    path: PathBuf,
}

impl LocalFsSnapshotBackend {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl StateSnapshotBackend for LocalFsSnapshotBackend {
    fn load(&self) -> Result<Option<Vec<u8>>, RouterError> {
        if !self.path.exists() {
            return Ok(None);
        }
        Ok(Some(std::fs::read(&self.path)?))
    }

    fn store(&self, bytes: &[u8]) -> Result<(), RouterError> {
        write_atomic(&self.path, bytes)?;
        Ok(())
    }
}

pub(super) struct SemanticCache {
    pub(super) capacity: usize,
    pub(super) threshold: f32,
    pub(super) entries: VecDeque<(Option<String>, Vec<f32>, RouteDecision)>,
}

impl SemanticCache {
    pub(super) fn disabled() -> Self {
        Self {
            capacity: 0,
            threshold: 1.0,
            entries: VecDeque::new(),
        }
    }

    pub(super) fn new(capacity: usize, threshold: f32) -> Self {
        Self {
            capacity,
            threshold,
            entries: VecDeque::with_capacity(capacity.min(1024)),
        }
    }

    pub(super) fn get(&self, tenant: Option<&str>, query_vec: &[f32]) -> Option<RouteDecision> {
        if self.capacity == 0 || self.entries.is_empty() {
            return None;
        }
        let mut best_sim = self.threshold;
        let mut best_decision: Option<&RouteDecision> = None;
        for (entry_tenant, vec, decision) in &self.entries {
            if entry_tenant.as_deref() != tenant {
                continue;
            }
            let sim: f32 = vec.iter().zip(query_vec.iter()).map(|(a, b)| a * b).sum();
            if sim >= best_sim {
                best_sim = sim;
                best_decision = Some(decision);
            }
        }
        best_decision.cloned()
    }

    pub(super) fn insert(
        &mut self,
        tenant: Option<String>,
        query_vec: Vec<f32>,
        decision: RouteDecision,
    ) {
        if self.capacity == 0 {
            return;
        }
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((tenant, query_vec, decision));
    }
}
