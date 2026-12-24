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
}
