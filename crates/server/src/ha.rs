use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use embedroute_router::write_atomic;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaseRecord {
    pub holder: String,
    pub epoch: u64,
    pub expires_at_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HaStatus {
    pub role: &'static str,
    pub node_id: String,
    pub lease_holder: Option<String>,
    pub leader_epoch: u64,
    pub expires_at_ms: Option<u64>,
}

pub trait ControlPlaneLease: Send + Sync {
    fn try_acquire_or_renew(&self, node_id: &str, ttl_ms: u64) -> Result<HaStatus, String>;
    fn status(&self, node_id: &str) -> HaStatus;
}

pub struct FileLeaseElector {
    lease_path: PathBuf,
    node_id: String,
    ttl_ms: u64,
    mu: Mutex<()>,
}

impl FileLeaseElector {
    pub fn from_env() -> Option<Self> {
        let lease_path = std::env::var_os("EMBEDROUTE_HA_LEASE_PATH").map(PathBuf::from)?;
        let node_id = std::env::var("EMBEDROUTE_NODE_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("node-{}", std::process::id()));
        let ttl_ms = std::env::var("EMBEDROUTE_LEASE_TTL_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&ms| ms >= 100)
            .unwrap_or(5_000);
        Some(Self::new(lease_path, node_id, ttl_ms))
    }

    pub fn new(lease_path: PathBuf, node_id: String, ttl_ms: u64) -> Self {
        Self {
            lease_path,
            node_id,
            ttl_ms,
            mu: Mutex::new(()),
        }
    }

    pub fn node_id(&self) -> &str {
        &self.node_id
    }

    pub fn ttl_ms(&self) -> u64 {
        self.ttl_ms
    }

    pub fn refresh(&self) -> Result<HaStatus, String> {
        self.try_acquire_or_renew(&self.node_id, self.ttl_ms)
    }

    pub fn current_status(&self) -> HaStatus {
        self.status(&self.node_id)
    }

    pub fn is_leader(&self) -> bool {
        self.current_status().role == "leader"
    }

    pub fn lease_path(&self) -> &Path {
        &self.lease_path
    }

    fn read_record(&self) -> Option<LeaseRecord> {
        let bytes = std::fs::read(&self.lease_path).ok()?;
        serde_json::from_slice(&bytes).ok()
    }
}

impl ControlPlaneLease for FileLeaseElector {
    fn try_acquire_or_renew(&self, node_id: &str, ttl_ms: u64) -> Result<HaStatus, String> {
        let _guard = self.mu.lock().map_err(|_| "lease mutex poisoned")?;
        let now = now_ms();
        let existing = self.read_record();

        let (holder, epoch, expires_at_ms) = match existing {
            Some(rec) if rec.holder == node_id => {
                (node_id.to_string(), rec.epoch, now.saturating_add(ttl_ms))
            }
            Some(rec) if rec.expires_at_ms > now => {
                return Ok(HaStatus {
                    role: "standby",
                    node_id: node_id.to_string(),
                    lease_holder: Some(rec.holder),
                    leader_epoch: rec.epoch,
                    expires_at_ms: Some(rec.expires_at_ms),
                });
            }
            Some(rec) => (
                node_id.to_string(),
                rec.epoch.saturating_add(1),
                now.saturating_add(ttl_ms),
            ),
            None => (node_id.to_string(), 1, now.saturating_add(ttl_ms)),
        };

        let next = LeaseRecord {
            holder: holder.clone(),
            epoch,
            expires_at_ms,
        };
        let bytes = serde_json::to_vec(&next).map_err(|e| e.to_string())?;
        write_atomic(&self.lease_path, &bytes).map_err(|e| e.to_string())?;
        Ok(HaStatus {
            role: "leader",
            node_id: node_id.to_string(),
            lease_holder: Some(holder),
            leader_epoch: epoch,
            expires_at_ms: Some(expires_at_ms),
        })
    }

    fn status(&self, node_id: &str) -> HaStatus {
        let now = now_ms();
        match self.read_record() {
            Some(rec) if rec.expires_at_ms > now && rec.holder == node_id => HaStatus {
                role: "leader",
                node_id: node_id.to_string(),
                lease_holder: Some(rec.holder),
                leader_epoch: rec.epoch,
                expires_at_ms: Some(rec.expires_at_ms),
            },
            Some(rec) if rec.expires_at_ms > now => HaStatus {
                role: "standby",
                node_id: node_id.to_string(),
                lease_holder: Some(rec.holder),
                leader_epoch: rec.epoch,
                expires_at_ms: Some(rec.expires_at_ms),
            },
            Some(rec) => HaStatus {
                role: "standby",
                node_id: node_id.to_string(),
                lease_holder: None,
                leader_epoch: rec.epoch,
                expires_at_ms: Some(rec.expires_at_ms),
            },
            None => HaStatus {
                role: "standby",
                node_id: node_id.to_string(),
                lease_holder: None,
                leader_epoch: 0,
                expires_at_ms: None,
            },
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lease_elector_promotes_standby_with_higher_epoch_after_expiry() {
        let dir =
            std::env::temp_dir().join(format!("embedroute_lease_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("control_plane.lease");

        let n1 = FileLeaseElector::new(path.clone(), "node-a".to_string(), 80);
        let n2 = FileLeaseElector::new(path, "node-b".to_string(), 80);

        let s1 = n1.refresh().unwrap();
        assert_eq!(s1.role, "leader");
        assert_eq!(s1.leader_epoch, 1);

        let s2 = n2.refresh().unwrap();
        assert_eq!(s2.role, "standby");
        assert_eq!(s2.lease_holder.as_deref(), Some("node-a"));
        assert_eq!(s2.leader_epoch, 1);

        std::thread::sleep(std::time::Duration::from_millis(100));
        let promoted = n2.refresh().unwrap();
        assert_eq!(promoted.role, "leader");
        assert_eq!(promoted.lease_holder.as_deref(), Some("node-b"));
        assert_eq!(promoted.leader_epoch, 2);
        assert_eq!(n1.current_status().role, "standby");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
