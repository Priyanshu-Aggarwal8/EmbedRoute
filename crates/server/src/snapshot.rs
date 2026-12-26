use std::time::Duration;

use embedroute_router::{RouterError, StateSnapshotBackend};
use reqwest::StatusCode;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE};

use crate::build_replication_client;

#[derive(Clone)]
pub struct HttpSnapshotBackend {
    url: String,
    bearer_token: Option<String>,
    timeout: Duration,
}

impl HttpSnapshotBackend {
    pub fn from_env() -> Option<Self> {
        let url = std::env::var("EMBEDROUTE_SNAPSHOT_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())?;
        let bearer_token = std::env::var("EMBEDROUTE_SNAPSHOT_BEARER")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let timeout_ms = std::env::var("EMBEDROUTE_SNAPSHOT_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .unwrap_or(15_000);
        Some(Self::new(
            url,
            bearer_token,
            Duration::from_millis(timeout_ms),
        ))
    }

    pub fn new(url: impl Into<String>, bearer_token: Option<String>, timeout: Duration) -> Self {
        Self {
            url: url.into(),
            bearer_token,
            timeout,
        }
    }
}

impl StateSnapshotBackend for HttpSnapshotBackend {
    fn load(&self) -> Result<Option<Vec<u8>>, RouterError> {
        let client =
            build_replication_client().map_err(|e| RouterError::Io(std::io::Error::other(e)))?;
        let url = self.url.clone();
        let token = self.bearer_token.clone();
        let timeout = self.timeout;
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            rt.block_on(async move {
                let mut req = client.get(&url).timeout(timeout);
                if let Some(tok) = token {
                    req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
                }
                let resp = req
                    .send()
                    .await
                    .map_err(|e| format!("snapshot GET failed: {e}"))?;
                if resp.status() == StatusCode::NOT_FOUND {
                    return Ok(None);
                }
                if !resp.status().is_success() {
                    return Err(format!("snapshot GET returned {}", resp.status()));
                }
                let bytes = resp
                    .bytes()
                    .await
                    .map_err(|e| format!("snapshot GET body failed: {e}"))?;
                Ok(Some(bytes.to_vec()))
            })
        })
        .join()
        .map_err(|_| RouterError::Io(std::io::Error::other("snapshot http thread panicked")))?
        .map_err(|e| RouterError::Io(std::io::Error::other(e)))
    }

    fn store(&self, bytes: &[u8]) -> Result<(), RouterError> {
        let client =
            build_replication_client().map_err(|e| RouterError::Io(std::io::Error::other(e)))?;
        let url = self.url.clone();
        let token = self.bearer_token.clone();
        let timeout = self.timeout;
        let payload = bytes.to_vec();
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            rt.block_on(async move {
                let mut req = client
                    .put(&url)
                    .timeout(timeout)
                    .header(CONTENT_TYPE, "application/octet-stream")
                    .body(payload);
                if let Some(tok) = token {
                    req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
                }
                let resp = req
                    .send()
                    .await
                    .map_err(|e| format!("snapshot PUT failed: {e}"))?;
                if !resp.status().is_success() {
                    return Err(format!("snapshot PUT returned {}", resp.status()));
                }
                Ok(())
            })
        })
        .join()
        .map_err(|_| RouterError::Io(std::io::Error::other("snapshot http thread panicked")))?
        .map_err(|e| RouterError::Io(std::io::Error::other(e)))
    }
}

/// Pure-Rust base64 encoder/decoder used by [`EtcdSnapshotBackend`] (zero extra deps).
fn b64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(b2 & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn b64_decode(input: &str) -> Result<Vec<u8>, String> {
    let val = |b: u8| -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid base64 byte 0x{b:02x}")),
        }
    };
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length".to_string());
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.as_chunks::<4>().0 {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

/// Snapshot backend targeting an **etcd v3 HTTP/JSON gateway** (`/v3/kv/range`, `/v3/kv/put`).
///
/// Works against standard `etcd` (`grpc-gateway` enabled) without pulling in extra gRPC codegen
/// dependencies. Configured via `EMBEDROUTE_SNAPSHOT_ETCD_URL` and optional
/// `EMBEDROUTE_SNAPSHOT_ETCD_KEY` (default `/embedroute/routes.state.json`) /
/// `EMBEDROUTE_SNAPSHOT_BEARER`.
#[derive(Clone)]
pub struct EtcdSnapshotBackend {
    endpoint: String,
    key: String,
    bearer_token: Option<String>,
    timeout: Duration,
}

impl EtcdSnapshotBackend {
    pub fn from_env() -> Option<Self> {
        let endpoint = std::env::var("EMBEDROUTE_SNAPSHOT_ETCD_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())?;
        let key = std::env::var("EMBEDROUTE_SNAPSHOT_ETCD_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "/embedroute/routes.state.json".to_string());
        let bearer_token = std::env::var("EMBEDROUTE_SNAPSHOT_BEARER")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let timeout_ms = std::env::var("EMBEDROUTE_SNAPSHOT_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .unwrap_or(15_000);
        Some(Self::new(
            endpoint,
            key,
            bearer_token,
            Duration::from_millis(timeout_ms),
        ))
    }

    pub fn new(
        endpoint: impl Into<String>,
        key: impl Into<String>,
        bearer_token: Option<String>,
        timeout: Duration,
    ) -> Self {
        Self {
            endpoint: endpoint.into().trim_end_matches('/').to_string(),
            key: key.into(),
            bearer_token,
            timeout,
        }
    }
}

impl StateSnapshotBackend for EtcdSnapshotBackend {
    fn load(&self) -> Result<Option<Vec<u8>>, RouterError> {
        let client =
            build_replication_client().map_err(|e| RouterError::Io(std::io::Error::other(e)))?;
        let url = format!("{}/v3/kv/range", self.endpoint);
        let key_b64 = b64_encode(self.key.as_bytes());
        let token = self.bearer_token.clone();
        let timeout = self.timeout;
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            rt.block_on(async move {
                let mut req = client
                    .post(&url)
                    .timeout(timeout)
                    .header(CONTENT_TYPE, "application/json")
                    .body(serde_json::json!({ "key": key_b64 }).to_string());
                if let Some(tok) = token {
                    req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
                }
                let resp = req
                    .send()
                    .await
                    .map_err(|e| format!("etcd range failed: {e}"))?;
                if !resp.status().is_success() {
                    return Err(format!("etcd range returned {}", resp.status()));
                }
                let body = resp
                    .bytes()
                    .await
                    .map_err(|e| format!("etcd range body failed: {e}"))?;
                let json: serde_json::Value = serde_json::from_slice(&body)
                    .map_err(|e| format!("etcd range JSON failed: {e}"))?;
                let Some(val_b64) = json
                    .get("kvs")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.first())
                    .and_then(|kv| kv.get("value"))
                    .and_then(|v| v.as_str())
                else {
                    return Ok(None);
                };
                Ok(Some(b64_decode(val_b64)?))
            })
        })
        .join()
        .map_err(|_| RouterError::Io(std::io::Error::other("snapshot etcd thread panicked")))?
        .map_err(|e| RouterError::Io(std::io::Error::other(e)))
    }

    fn store(&self, bytes: &[u8]) -> Result<(), RouterError> {
        let client =
            build_replication_client().map_err(|e| RouterError::Io(std::io::Error::other(e)))?;
        let url = format!("{}/v3/kv/put", self.endpoint);
        let key_b64 = b64_encode(self.key.as_bytes());
        let val_b64 = b64_encode(bytes);
        let token = self.bearer_token.clone();
        let timeout = self.timeout;
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            rt.block_on(async move {
                let mut req = client
                    .post(&url)
                    .timeout(timeout)
                    .header(CONTENT_TYPE, "application/json")
                    .body(serde_json::json!({ "key": key_b64, "value": val_b64 }).to_string());
                if let Some(tok) = token {
                    req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
                }
                let resp = req
                    .send()
                    .await
                    .map_err(|e| format!("etcd put failed: {e}"))?;
                if !resp.status().is_success() {
                    return Err(format!("etcd put returned {}", resp.status()));
                }
                Ok(())
            })
        })
        .join()
        .map_err(|_| RouterError::Io(std::io::Error::other("snapshot etcd thread panicked")))?
        .map_err(|e| RouterError::Io(std::io::Error::other(e)))
    }
}

/// Resolves the configured external snapshot backend from environment variables:
/// - `EMBEDROUTE_SNAPSHOT_ETCD_URL` -> [`EtcdSnapshotBackend`] (etcd v3 HTTP/JSON gateway)
/// - `EMBEDROUTE_SNAPSHOT_S3_URL` -> [`HttpSnapshotBackend`] (S3/MinIO presigned or bearer PUT/GET URL)
/// - `EMBEDROUTE_SNAPSHOT_URL` -> [`HttpSnapshotBackend`] (generic HTTP PUT/GET store, incl. PostgREST/object proxies)
///
/// Note: native PostgreSQL wire-protocol support is intentionally omitted from the default
/// single-binary build to avoid heavy C/TLS/SQLx dependencies; deploy behind PostgREST or a
/// thin HTTP endpoint via `EMBEDROUTE_SNAPSHOT_URL`.
pub fn snapshot_backend_from_env() -> Option<Box<dyn StateSnapshotBackend>> {
    if let Some(etcd) = EtcdSnapshotBackend::from_env() {
        return Some(Box::new(etcd));
    }
    if let Ok(s3_url) = std::env::var("EMBEDROUTE_SNAPSHOT_S3_URL")
        && !s3_url.trim().is_empty()
    {
        let token = std::env::var("EMBEDROUTE_SNAPSHOT_BEARER")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let timeout_ms = std::env::var("EMBEDROUTE_SNAPSHOT_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .unwrap_or(15_000);
        return Some(Box::new(HttpSnapshotBackend::new(
            s3_url.trim().to_string(),
            token,
            Duration::from_millis(timeout_ms),
        )));
    }
    HttpSnapshotBackend::from_env().map(|b| Box::new(b) as Box<dyn StateSnapshotBackend>)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    use axum::body::Bytes;
    use axum::extract::State;
    use axum::http::HeaderMap;
    use axum::routing::get;
    use axum::{Router, response::IntoResponse};

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn http_snapshot_backend_roundtrips_put_get_and_404() {
        let store: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(None));
        let app = Router::new()
            .route(
                "/snap",
                get(
                    |State(s): State<Arc<Mutex<Option<Vec<u8>>>>>, headers: HeaderMap| async move {
                        if headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok())
                            != Some("Bearer snap-tok")
                        {
                            return StatusCode::UNAUTHORIZED.into_response();
                        }
                        match s.lock().unwrap().clone() {
                            Some(b) => (StatusCode::OK, b).into_response(),
                            None => StatusCode::NOT_FOUND.into_response(),
                        }
                    },
                )
                .put(
                    |State(s): State<Arc<Mutex<Option<Vec<u8>>>>>,
                     headers: HeaderMap,
                     body: Bytes| async move {
                        if headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok())
                            != Some("Bearer snap-tok")
                        {
                            return StatusCode::UNAUTHORIZED;
                        }
                        *s.lock().unwrap() = Some(body.to_vec());
                        StatusCode::OK
                    },
                ),
            )
            .with_state(store);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let backend = HttpSnapshotBackend::new(
            format!("http://{addr}/snap"),
            Some("snap-tok".to_string()),
            Duration::from_secs(5),
        );
        assert_eq!(backend.load().unwrap(), None);
        backend.store(b"route-state-v7").unwrap();
        assert_eq!(
            backend.load().unwrap().as_deref(),
            Some(b"route-state-v7".as_slice())
        );
        srv.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn etcd_snapshot_backend_roundtrips_put_range_and_empty() {
        let store: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let app = Router::new()
            .route(
                "/v3/kv/put",
                axum::routing::post(
                    |State(s): State<Arc<Mutex<Option<String>>>>,
                     axum::Json(body): axum::Json<serde_json::Value>| async move {
                        let val = body["value"].as_str().unwrap_or_default().to_string();
                        *s.lock().unwrap() = Some(val);
                        axum::Json(serde_json::json!({ "header": { "revision": "1" } }))
                    },
                ),
            )
            .route(
                "/v3/kv/range",
                axum::routing::post(|State(s): State<Arc<Mutex<Option<String>>>>| async move {
                    match s.lock().unwrap().clone() {
                        Some(v) => axum::Json(serde_json::json!({
                            "kvs": [{ "value": v }]
                        })),
                        None => axum::Json(serde_json::json!({ "kvs": [] })),
                    }
                }),
            )
            .with_state(store);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let backend = EtcdSnapshotBackend::new(
            format!("http://{addr}"),
            "/embedroute/state",
            None,
            Duration::from_secs(5),
        );
        assert_eq!(backend.load().unwrap(), None);
        backend.store(b"etcd-snap-v7.1").unwrap();
        assert_eq!(
            backend.load().unwrap().as_deref(),
            Some(b"etcd-snap-v7.1".as_slice())
        );
        srv.abort();
    }
}
