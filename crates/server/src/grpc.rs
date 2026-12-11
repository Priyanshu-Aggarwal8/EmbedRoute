use std::convert::Infallible;
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use bytes::{Buf, BufMut};
use embedroute_router::{RouteDecision, TextEmbedder};
use serde::Serialize;
use serde::de::DeserializeOwned;
use tonic::body::Body;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::server::NamedService;
use tonic::{Request, Response, Status};
use tower::Service;

use crate::backend::BertEmbedder;
use crate::{HotRouter, ServerRuntime, verify_bearer};

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcEmbedRequest {
    pub input: Vec<String>,
    pub model: Option<String>,
    #[serde(default)]
    pub dimensions: Option<usize>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcEmbedResponse {
    pub model: String,
    pub embeddings: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcRouteRequest {
    pub input: String,
    #[serde(default)]
    pub top_k: Option<usize>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcRouteBatchRequest {
    pub input: Vec<String>,
    #[serde(default)]
    pub top_k: Option<usize>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcRouteBatchResponse {
    pub decisions: Vec<RouteDecision>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize, Default)]
pub struct GrpcHealthRequest {
    #[serde(default)]
    pub service: String,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcHealthResponse {
    pub status: String,
}

#[derive(Debug)]
pub struct JsonCodec<T, U>(PhantomData<fn() -> (T, U)>);

impl<T, U> Default for JsonCodec<T, U> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T, U> Clone for JsonCodec<T, U> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

#[derive(Debug)]
pub struct JsonEncoder<T>(PhantomData<fn() -> T>);

#[derive(Debug)]
pub struct JsonDecoder<U>(PhantomData<fn() -> U>);

impl<T: Serialize> Encoder for JsonEncoder<T> {
    type Item = T;
    type Error = Status;

    fn encode(&mut self, item: Self::Item, dst: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
        serde_json::to_writer(dst.writer(), &item)
            .map_err(|e| Status::internal(format!("json encode failed: {e}")))
    }
}

impl<U: DeserializeOwned> Decoder for JsonDecoder<U> {
    type Item = U;
    type Error = Status;

    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Self::Item>, Self::Error> {
        if !src.has_remaining() {
            return Ok(None);
        }
        let item = serde_json::from_reader(src.reader())
            .map_err(|e| Status::internal(format!("json decode failed: {e}")))?;
        Ok(Some(item))
    }
}

impl<T, U> Codec for JsonCodec<T, U>
where
    T: Serialize + Send + 'static,
    U: DeserializeOwned + Send + 'static,
{
    type Encode = T;
    type Decode = U;
    type Encoder = JsonEncoder<T>;
    type Decoder = JsonDecoder<U>;

    fn encoder(&mut self) -> Self::Encoder {
        JsonEncoder(PhantomData)
    }

    fn decoder(&mut self) -> Self::Decoder {
        JsonDecoder(PhantomData)
    }
}

#[derive(Clone)]
pub struct GrpcHealthService {
    router: HotRouter,
}

impl GrpcHealthService {
    pub fn new(router: impl Into<HotRouter>) -> Self {
        Self {
            router: router.into(),
        }
    }
}

impl NamedService for GrpcHealthService {
    const NAME: &'static str = "grpc.health.v1.Health";
}

impl Service<http::Request<Body>> for GrpcHealthService {
    type Response = http::Response<Body>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<Body>) -> Self::Future {
        let router = self.router.clone();
        match req.uri().path() {
            "/grpc.health.v1.Health/Check" => {
                let svc = HealthRpc { router };
                let mut grpc = tonic::server::Grpc::new(JsonCodec::<
                    GrpcHealthResponse,
                    GrpcHealthRequest,
                >::default());
                Box::pin(async move { Ok(grpc.unary(svc, req).await) })
            }
            _ => Box::pin(async move {
                let mut res = http::Response::new(Body::empty());
                *res.status_mut() = http::StatusCode::NOT_FOUND;
                Ok(res)
            }),
        }
    }
}

#[derive(Clone)]
pub struct EmbedRouteGrpcService {
    router: HotRouter,
    embedder: Arc<BertEmbedder>,
    runtime: ServerRuntime,
}

impl EmbedRouteGrpcService {
    pub fn new(router: impl Into<HotRouter>, embedder: Arc<BertEmbedder>) -> Self {
        Self {
            router: router.into(),
            embedder,
            runtime: ServerRuntime::default(),
        }
    }

    pub fn with_runtime(mut self, runtime: ServerRuntime) -> Self {
        self.runtime = runtime;
        self
    }
}

fn check_grpc_auth(runtime: &ServerRuntime, headers: &http::HeaderMap) -> Result<(), Status> {
    if verify_bearer(
        runtime.api_key.as_deref(),
        headers
            .get(http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok()),
    ) {
        Ok(())
    } else {
        Err(Status::unauthenticated("unauthorized"))
    }
}

async fn run_grpc_guarded<T, Fut>(runtime: &ServerRuntime, work: Fut) -> Result<T, Status>
where
    T: Send + 'static,
    Fut: Future<Output = Result<T, Status>> + Send,
{
    let _permit = match &runtime.inflight {
        Some(sem) => Some(
            sem.clone()
                .try_acquire_owned()
                .map_err(|_| Status::resource_exhausted("server inference queue is full"))?,
        ),
        None => None,
    };
    match runtime.request_timeout {
        Some(dur) => tokio::time::timeout(dur, work)
            .await
            .map_err(|_| Status::deadline_exceeded("request timed out"))?,
        None => work.await,
    }
}

impl NamedService for EmbedRouteGrpcService {
    const NAME: &'static str = "embedroute.v1.EmbedRouteService";
}

impl Service<http::Request<Body>> for EmbedRouteGrpcService {
    type Response = http::Response<Body>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: http::Request<Body>) -> Self::Future {
        let router = self.router.clone();
        let embedder = self.embedder.clone();
        let runtime = self.runtime.clone();

        match req.uri().path() {
            "/embedroute.v1.EmbedRouteService/Embed" => {
                if let Err(status) = check_grpc_auth(&runtime, req.headers()) {
                    return Box::pin(async move { Ok(status.into_http()) });
                }
                let svc = EmbedRpc { embedder, runtime };
                let mut grpc = tonic::server::Grpc::new(JsonCodec::<
                    GrpcEmbedResponse,
                    GrpcEmbedRequest,
                >::default());
                Box::pin(async move { Ok(grpc.unary(svc, req).await) })
            }
            "/embedroute.v1.EmbedRouteService/Route" => {
                if let Err(status) = check_grpc_auth(&runtime, req.headers()) {
                    return Box::pin(async move { Ok(status.into_http()) });
                }
                let svc = RouteRpc { router, runtime };
                let mut grpc = tonic::server::Grpc::new(
                    JsonCodec::<RouteDecision, GrpcRouteRequest>::default(),
                );
                Box::pin(async move { Ok(grpc.unary(svc, req).await) })
            }
            "/embedroute.v1.EmbedRouteService/RouteBatch" => {
                if let Err(status) = check_grpc_auth(&runtime, req.headers()) {
                    return Box::pin(async move { Ok(status.into_http()) });
                }
                let svc = RouteBatchRpc { router, runtime };
                let mut grpc = tonic::server::Grpc::new(JsonCodec::<
                    GrpcRouteBatchResponse,
                    GrpcRouteBatchRequest,
                >::default());
                Box::pin(async move { Ok(grpc.unary(svc, req).await) })
            }
            _ => Box::pin(async move {
                let mut res = http::Response::new(Body::empty());
                *res.status_mut() = http::StatusCode::NOT_FOUND;
                Ok(res)
            }),
        }
    }
}

struct HealthRpc {
    router: HotRouter,
}

impl Service<Request<GrpcHealthRequest>> for HealthRpc {
    type Response = Response<GrpcHealthResponse>;
    type Error = Status;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _req: Request<GrpcHealthRequest>) -> Self::Future {
        let status = if self.router.current().is_ok() {
            "SERVING"
        } else {
            "NOT_SERVING"
        };
        Box::pin(async move {
            Ok(Response::new(GrpcHealthResponse {
                status: status.to_string(),
            }))
        })
    }
}

struct EmbedRpc {
    embedder: Arc<BertEmbedder>,
    runtime: ServerRuntime,
}

impl Service<Request<GrpcEmbedRequest>> for EmbedRpc {
    type Response = Response<GrpcEmbedResponse>;
    type Error = Status;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: Request<GrpcEmbedRequest>) -> Self::Future {
        let embedder = self.embedder.clone();
        let runtime = self.runtime.clone();
        Box::pin(async move {
            let payload = req.into_inner();
            if payload.input.is_empty() {
                return Err(Status::invalid_argument(
                    "input must contain at least one string",
                ));
            }
            let model_dim = embedder.dim();
            if let Some(d) = payload.dimensions
                && (d == 0 || d > model_dim)
            {
                return Err(Status::invalid_argument(format!(
                    "dimensions {d} must be between 1 and model dimension {model_dim}"
                )));
            }
            let dimensions = payload.dimensions;
            let model = payload
                .model
                .unwrap_or_else(|| embedder.model_name().to_string());
            let embeddings = run_grpc_guarded(&runtime, async move {
                tokio::task::spawn_blocking(move || {
                    let refs: Vec<&str> = payload.input.iter().map(String::as_str).collect();
                    let vectors = embedder
                        .embed_batch(&refs)
                        .map_err(|e| Status::internal(e.to_string()))?;
                    crate::apply_matryoshka(vectors, dimensions, model_dim)
                        .map_err(Status::invalid_argument)
                })
                .await
                .map_err(|e| Status::internal(e.to_string()))?
            })
            .await?;

            tracing::info!(
                rpc = "EmbedRouteService/Embed",
                count = embeddings.len(),
                "served grpc embeddings"
            );

            Ok(Response::new(GrpcEmbedResponse { model, embeddings }))
        })
    }
}

struct RouteRpc {
    router: HotRouter,
    runtime: ServerRuntime,
}

impl Service<Request<GrpcRouteRequest>> for RouteRpc {
    type Response = Response<RouteDecision>;
    type Error = Status;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: Request<GrpcRouteRequest>) -> Self::Future {
        let router_handle = self.router.clone();
        let runtime = self.runtime.clone();
        Box::pin(async move {
            let payload = req.into_inner();
            let router = router_handle
                .current()
                .map_err(|e| Status::internal(e.to_string()))?;
            let decision = run_grpc_guarded(&runtime, async move {
                tokio::task::spawn_blocking(move || match payload.top_k {
                    Some(k) => router.route_with_top_k(&payload.input, k),
                    None => router.route(&payload.input),
                })
                .await
                .map_err(|e| Status::internal(e.to_string()))?
                .map_err(|e| Status::internal(e.to_string()))
            })
            .await?;

            tracing::info!(
                rpc = "EmbedRouteService/Route",
                route = %decision.route,
                matched = decision.matched,
                score = decision.score,
                cache_hit = decision.cache_hit,
                latency_ms = decision.latency_ms,
                "served grpc route"
            );

            Ok(Response::new(decision))
        })
    }
}

struct RouteBatchRpc {
    router: HotRouter,
    runtime: ServerRuntime,
}

impl Service<Request<GrpcRouteBatchRequest>> for RouteBatchRpc {
    type Response = Response<GrpcRouteBatchResponse>;
    type Error = Status;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: Request<GrpcRouteBatchRequest>) -> Self::Future {
        let router_handle = self.router.clone();
        let runtime = self.runtime.clone();
        Box::pin(async move {
            let payload = req.into_inner();
            if payload.input.is_empty() {
                return Err(Status::invalid_argument(
                    "input must contain at least one string",
                ));
            }
            let router = router_handle
                .current()
                .map_err(|e| Status::internal(e.to_string()))?;
            let decisions = run_grpc_guarded(&runtime, async move {
                tokio::task::spawn_blocking(move || {
                    let refs: Vec<&str> = payload.input.iter().map(String::as_str).collect();
                    match payload.top_k {
                        Some(k) => router.route_batch_with_top_k(&refs, k),
                        None => router.route_batch(&refs),
                    }
                })
                .await
                .map_err(|e| Status::internal(e.to_string()))?
                .map_err(|e| Status::internal(e.to_string()))
            })
            .await?;

            tracing::info!(
                rpc = "EmbedRouteService/RouteBatch",
                count = decisions.len(),
                "served grpc route batch"
            );

            Ok(Response::new(GrpcRouteBatchResponse { decisions }))
        })
    }
}
