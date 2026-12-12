use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc;
use tracing::span;
use tracing_subscriber::Layer;
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::util::SubscriberInitExt;

static SPAN_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug)]
struct SpanStart {
    name: &'static str,
    start_ns: u64,
    trace_id: String,
    span_id: String,
}

#[derive(Clone)]
pub struct OtlpSpanLayer {
    tx: mpsc::Sender<String>,
}

fn unix_nanos_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

fn parse_http_endpoint(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_scheme = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let (host_port, base_path) = match without_scheme.split_once('/') {
        Some((hp, rest)) => (hp.to_string(), format!("/{}", rest.trim_matches('/'))),
        None => (without_scheme.to_string(), String::new()),
    };
    let path = if base_path.ends_with("/v1/traces") {
        base_path
    } else if base_path.is_empty() || base_path == "/" {
        "/v1/traces".to_string()
    } else {
        format!("{base_path}/v1/traces")
    };
    Some((host_port, path))
}

pub fn spawn_otlp_layer(endpoint: &str) -> Option<OtlpSpanLayer> {
    let (host_port, path) = parse_http_endpoint(endpoint)?;
    let (tx, mut rx) = mpsc::channel::<String>(512);
    let rt_handle = tokio::runtime::Handle::try_current().ok();
    let run = async move {
        while let Some(span_json) = rx.recv().await {
            let mut batch = vec![span_json];
            while batch.len() < 32 {
                match rx.try_recv() {
                    Ok(more) => batch.push(more),
                    Err(_) => break,
                }
            }
            let payload = format!(
                "{{\"resourceSpans\":[{{\"resource\":{{\"attributes\":[{{\"key\":\"service.name\",\"value\":{{\"stringValue\":\"embedroute\"}}}}]}},\"scopeSpans\":[{{\"scope\":{{\"name\":\"embedroute-server\"}},\"spans\":[{}]}}]}}]}}",
                batch.join(",")
            );
            if let Ok(mut stream) = tokio::net::TcpStream::connect(&host_port).await {
                let req = format!(
                    "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(req.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        }
    };
    if let Some(handle) = rt_handle {
        handle.spawn(run);
    } else {
        std::thread::spawn(move || {
            if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                rt.block_on(run);
            }
        });
    }
    Some(OtlpSpanLayer { tx })
}

impl<S> Layer<S> for OtlpSpanLayer
where
    S: tracing::Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_new_span(&self, attrs: &span::Attributes<'_>, id: &span::Id, ctx: Context<'_, S>) {
        if let Some(span_ref) = ctx.span(id) {
            let seq = SPAN_COUNTER.fetch_add(1, Ordering::Relaxed);
            span_ref.extensions_mut().insert(SpanStart {
                name: attrs.metadata().name(),
                start_ns: unix_nanos_now(),
                trace_id: format!("{seq:032x}"),
                span_id: format!("{seq:016x}"),
            });
        }
    }

    fn on_close(&self, id: span::Id, ctx: Context<'_, S>) {
        let Some(span_ref) = ctx.span(&id) else {
            return;
        };
        let Some(start) = span_ref.extensions().get::<SpanStart>().cloned() else {
            return;
        };
        let end_ns = unix_nanos_now().max(start.start_ns);
        let span_json = serde_json::json!({
            "traceId": start.trace_id,
            "spanId": start.span_id,
            "name": start.name,
            "kind": 2,
            "startTimeUnixNano": start.start_ns.to_string(),
            "endTimeUnixNano": end_ns.to_string(),
        })
        .to_string();
        let _ = self.tx.try_send(span_json);
    }
}

pub fn init_tracing() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let otlp = std::env::var("OTEL_EXPORTER_OTLP_ENDPOINT")
        .ok()
        .and_then(|ep| spawn_otlp_layer(&ep));
    tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer())
        .with(otlp)
        .init();
}
