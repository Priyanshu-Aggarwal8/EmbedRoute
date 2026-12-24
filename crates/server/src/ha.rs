use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use embedroute_router::write_atomic;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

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

pub enum LeaseElector {
    File(FileLeaseElector),
    K8s(K8sLeaseElector),
}

impl LeaseElector {
    pub fn from_env() -> Option<Self> {
        if let Some(k8s) = K8sLeaseElector::from_env() {
            return Some(Self::K8s(k8s));
        }
        FileLeaseElector::from_env().map(Self::File)
    }

    pub fn ttl_ms(&self) -> u64 {
        match self {
            Self::File(f) => f.ttl_ms(),
            Self::K8s(k) => k.ttl_ms(),
        }
    }

    pub fn current_status(&self) -> HaStatus {
        match self {
            Self::File(f) => f.current_status(),
            Self::K8s(k) => k.current_status(),
        }
    }

    pub fn is_leader(&self) -> bool {
        self.current_status().role == "leader"
    }

    pub async fn refresh_async(&self) -> Result<HaStatus, String> {
        match self {
            Self::File(f) => f.refresh(),
            Self::K8s(k) => k.refresh_async().await,
        }
    }
}

pub struct K8sLeaseElector {
    client: reqwest::Client,
    lease_url: String,
    token_path: PathBuf,
    node_id: String,
    ttl_ms: u64,
    cached: RwLock<HaStatus>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct K8sLeaseUpdate {
    holder: String,
    epoch: u64,
    expires_at_ms: u64,
    acquire: bool,
}

fn decide_k8s_lease_action(
    existing_holder: Option<&str>,
    existing_epoch: u64,
    existing_expires_at_ms: Option<u64>,
    node_id: &str,
    now_ms: u64,
    ttl_ms: u64,
) -> K8sLeaseUpdate {
    let still_valid = existing_expires_at_ms.is_some_and(|exp| exp > now_ms);
    if still_valid && existing_holder == Some(node_id) {
        K8sLeaseUpdate {
            holder: node_id.to_string(),
            epoch: existing_epoch.max(1),
            expires_at_ms: now_ms.saturating_add(ttl_ms),
            acquire: true,
        }
    } else if still_valid && let Some(holder) = existing_holder {
        K8sLeaseUpdate {
            holder: holder.to_string(),
            epoch: existing_epoch,
            expires_at_ms: existing_expires_at_ms.unwrap_or(now_ms),
            acquire: false,
        }
    } else {
        K8sLeaseUpdate {
            holder: node_id.to_string(),
            epoch: existing_epoch.saturating_add(1),
            expires_at_ms: now_ms.saturating_add(ttl_ms),
            acquire: true,
        }
    }
}

impl K8sLeaseElector {
    pub fn from_env() -> Option<Self> {
        let lease_url = std::env::var("EMBEDROUTE_K8S_LEASE_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())?;
        let token_path = std::env::var_os("EMBEDROUTE_K8S_TOKEN_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from("/var/run/secrets/kubernetes.io/serviceaccount/token")
            });
        let node_id = std::env::var("EMBEDROUTE_NODE_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("node-{}", std::process::id()));
        let ttl_ms = std::env::var("EMBEDROUTE_LEASE_TTL_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&ms| ms >= 1000)
            .unwrap_or(15_000);
        let client = crate::build_replication_client().ok()?;
        let initial = HaStatus {
            role: "standby",
            node_id: node_id.clone(),
            lease_holder: None,
            leader_epoch: 0,
            expires_at_ms: None,
        };
        Some(Self {
            client,
            lease_url,
            token_path,
            node_id,
            ttl_ms,
            cached: RwLock::new(initial),
        })
    }

    pub fn ttl_ms(&self) -> u64 {
        self.ttl_ms
    }

    pub fn current_status(&self) -> HaStatus {
        self.cached
            .read()
            .map(|s| s.clone())
            .unwrap_or_else(|_| HaStatus {
                role: "standby",
                node_id: self.node_id.clone(),
                lease_holder: None,
                leader_epoch: 0,
                expires_at_ms: None,
            })
    }

    pub async fn refresh_async(&self) -> Result<HaStatus, String> {
        let token = std::fs::read_to_string(&self.token_path)
            .map(|s| s.trim().to_string())
            .map_err(|e| format!("failed to read k8s token {:?}: {e}", self.token_path))?;
        let resp = self
            .client
            .get(&self.lease_url)
            .bearer_auth(&token)
            .send()
            .await
            .map_err(|e| format!("k8s lease GET failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("k8s lease GET returned {}", resp.status()));
        }
        let body = resp
            .bytes()
            .await
            .map_err(|e| format!("k8s lease body read failed: {e}"))?;
        let mut lease: Value =
            serde_json::from_slice(&body).map_err(|e| format!("k8s lease JSON invalid: {e}"))?;

        let now = now_ms();
        let existing_holder = lease
            .pointer("/spec/holderIdentity")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let existing_epoch = lease
            .pointer("/spec/leaseTransitions")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let duration_ms = lease
            .pointer("/spec/leaseDurationSeconds")
            .and_then(Value::as_u64)
            .unwrap_or(self.ttl_ms / 1000)
            .saturating_mul(1000);
        let existing_expires = lease
            .pointer("/spec/renewTime")
            .and_then(Value::as_str)
            .and_then(parse_unix_epoch_ms_approx)
            .map(|t| t.saturating_add(duration_ms));

        let decision = decide_k8s_lease_action(
            existing_holder,
            existing_epoch,
            existing_expires,
            &self.node_id,
            now,
            self.ttl_ms,
        );
        if !decision.acquire {
            let status = HaStatus {
                role: "standby",
                node_id: self.node_id.clone(),
                lease_holder: Some(decision.holder),
                leader_epoch: decision.epoch,
                expires_at_ms: Some(decision.expires_at_ms),
            };
            if let Ok(mut guard) = self.cached.write() {
                *guard = status.clone();
            }
            return Ok(status);
        }

        let spec = lease
            .as_object_mut()
            .ok_or_else(|| "k8s lease is not a JSON object".to_string())?
            .entry("spec")
            .or_insert_with(|| json!({}));
        let spec_obj = spec
            .as_object_mut()
            .ok_or_else(|| "k8s lease spec is not a JSON object".to_string())?;
        spec_obj.insert("holderIdentity".to_string(), json!(self.node_id));
        spec_obj.insert(
            "leaseDurationSeconds".to_string(),
            json!((self.ttl_ms / 1000).max(1)),
        );
        spec_obj.insert("leaseTransitions".to_string(), json!(decision.epoch));
        spec_obj.insert("renewTime".to_string(), json!(format_unix_rfc3339(now)));

        let payload = serde_json::to_vec(&lease).map_err(|e| e.to_string())?;
        let put = self
            .client
            .put(&self.lease_url)
            .bearer_auth(&token)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(payload)
            .send()
            .await
            .map_err(|e| format!("k8s lease PUT failed: {e}"))?;
        if !put.status().is_success() {
            return Err(format!("k8s lease PUT conflict/error: {}", put.status()));
        }
        let status = HaStatus {
            role: "leader",
            node_id: self.node_id.clone(),
            lease_holder: Some(self.node_id.clone()),
            leader_epoch: decision.epoch,
            expires_at_ms: Some(decision.expires_at_ms),
        };
        if let Ok(mut guard) = self.cached.write() {
            *guard = status.clone();
        }
        Ok(status)
    }
}

fn format_unix_rfc3339(ms: u64) -> String {
    let secs = ms / 1000;
    let micros = (ms % 1000) * 1000;
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let hh = sod / 3600;
    let mm = (sod % 3600) / 60;
    let ss = sod % 60;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{micros:06}Z")
}

fn parse_unix_epoch_ms_approx(raw: &str) -> Option<u64> {
    let trimmed = raw.trim().trim_end_matches('Z');
    let (date, time) = trimmed.split_once('T')?;
    let mut dparts = date.split('-');
    let year: i64 = dparts.next()?.parse().ok()?;
    let month: u32 = dparts.next()?.parse().ok()?;
    let day: u32 = dparts.next()?.parse().ok()?;
    let (hms, frac) = time.split_once('.').unwrap_or((time, "0"));
    let mut tparts = hms.split(':');
    let hh: u64 = tparts.next()?.parse().ok()?;
    let mm: u64 = tparts.next()?.parse().ok()?;
    let ss: u64 = tparts.next()?.parse().ok()?;
    let frac_ms: u64 = if frac.is_empty() {
        0
    } else {
        let mut digits = frac.chars().take(3).collect::<String>();
        while digits.len() < 3 {
            digits.push('0');
        }
        digits.parse().ok()?
    };
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let mp = if month > 2 { month - 3 } else { month + 9 } as u64;
    let doy = (153 * mp + 2) / 5 + day as u64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe as i64 - 719_468;
    if days < 0 {
        return None;
    }
    let secs = (days as u64) * 86_400 + hh * 3600 + mm * 60 + ss;
    Some(secs.saturating_mul(1000).saturating_add(frac_ms))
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

    #[test]
    fn k8s_lease_transition_and_rfc3339_roundtrip() {
        let now = 1_766_570_000_123_u64;
        let formatted = format_unix_rfc3339(now);
        assert_eq!(parse_unix_epoch_ms_approx(&formatted), Some(now));

        let standby =
            decide_k8s_lease_action(Some("pod-a"), 3, Some(now + 5_000), "pod-b", now, 15_000);
        assert!(!standby.acquire);
        assert_eq!(standby.holder, "pod-a");
        assert_eq!(standby.epoch, 3);

        let renew =
            decide_k8s_lease_action(Some("pod-a"), 3, Some(now + 5_000), "pod-a", now, 15_000);
        assert!(renew.acquire);
        assert_eq!(renew.holder, "pod-a");
        assert_eq!(renew.epoch, 3);
        assert_eq!(renew.expires_at_ms, now + 15_000);

        let takeover =
            decide_k8s_lease_action(Some("pod-a"), 3, Some(now - 1), "pod-b", now, 15_000);
        assert!(takeover.acquire);
        assert_eq!(takeover.holder, "pod-b");
        assert_eq!(takeover.epoch, 4);
    }
}
