use std::convert::Infallible;
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};

use bytes::{Buf, BufMut};
use embedroute_router::{RouteCandidate, RouteDecision, TextEmbedder};
use prost::Message;
use serde::Serialize;
use serde::de::DeserializeOwned;
use tokio_stream::wrappers::ReceiverStream;
use tonic::body::Body;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::server::{NamedService, ServerStreamingService};
use tonic::{Request, Response, Status};
use tower::Service;

use crate::backend::BertEmbedder;
use crate::{HotRouter, ModelRegistry, ServerRuntime, verify_bearer};

pub mod pb {
    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct EmbedRequest {
        #[prost(string, repeated, tag = "1")]
        pub input: Vec<String>,
        #[prost(string, tag = "2")]
        pub model: String,
        #[prost(uint32, optional, tag = "3")]
        pub dimensions: Option<u32>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct EmbeddingVector {
        #[prost(float, repeated, tag = "1")]
        pub values: Vec<f32>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct EmbedResponse {
        #[prost(string, tag = "1")]
        pub model: String,
        #[prost(message, repeated, tag = "2")]
        pub embeddings: Vec<EmbeddingVector>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RouteRequest {
        #[prost(string, tag = "1")]
        pub input: String,
        #[prost(uint32, tag = "2")]
        pub top_k: u32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RouteCandidate {
        #[prost(string, tag = "1")]
        pub route: String,
        #[prost(float, tag = "2")]
        pub score: f32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RouteResponse {
        #[prost(bool, tag = "1")]
        pub matched: bool,
        #[prost(string, tag = "2")]
        pub route: String,
        #[prost(float, tag = "3")]
        pub score: f32,
        #[prost(bool, tag = "4")]
        pub cache_hit: bool,
        #[prost(double, tag = "5")]
        pub latency_ms: f64,
        #[prost(message, repeated, tag = "6")]
        pub top_k: Vec<RouteCandidate>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RouteBatchRequest {
        #[prost(string, repeated, tag = "1")]
        pub input: Vec<String>,
        #[prost(uint32, tag = "2")]
        pub top_k: u32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RouteBatchResponse {
        #[prost(message, repeated, tag = "1")]
        pub decisions: Vec<RouteResponse>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct HealthCheckRequest {
        #[prost(string, tag = "1")]
        pub service: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct HealthCheckResponse {
        #[prost(int32, tag = "1")]
        pub status: i32,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RerankRequest {
        #[prost(string, tag = "1")]
        pub query: String,
        #[prost(string, repeated, tag = "2")]
        pub documents: Vec<String>,
        #[prost(uint32, tag = "3")]
        pub top_n: u32,
        #[prost(bool, tag = "4")]
        pub return_documents: bool,
        #[prost(string, tag = "5")]
        pub model: String,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RerankResult {
        #[prost(uint32, tag = "1")]
        pub index: u32,
        #[prost(float, tag = "2")]
        pub relevance_score: f32,
        #[prost(string, optional, tag = "3")]
        pub document: Option<String>,
    }

    #[derive(Clone, PartialEq, ::prost::Message)]
    pub struct RerankResponse {
        #[prost(string, tag = "1")]
        pub model: String,
        #[prost(message, repeated, tag = "2")]
        pub results: Vec<RerankResult>,
    }
}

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

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcRerankRequest {
    pub query: String,
    pub documents: Vec<String>,
    #[serde(default)]
    pub top_n: Option<usize>,
    #[serde(default)]
    pub return_documents: bool,
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcRerankResult {
    pub index: usize,
    pub relevance_score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<String>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcRerankResponse {
    pub model: String,
    pub results: Vec<GrpcRerankResult>,
}

impl From<pb::EmbedRequest> for GrpcEmbedRequest {
    fn from(v: pb::EmbedRequest) -> Self {
        Self {
            input: v.input,
            model: (!v.model.is_empty()).then_some(v.model),
            dimensions: v.dimensions.map(|d| d as usize),
        }
    }
}

impl From<GrpcEmbedResponse> for pb::EmbedResponse {
    fn from(v: GrpcEmbedResponse) -> Self {
        Self {
            model: v.model,
            embeddings: v
                .embeddings
                .into_iter()
                .map(|values| pb::EmbeddingVector { values })
                .collect(),
        }
    }
}

impl From<pb::RouteRequest> for GrpcRouteRequest {
    fn from(v: pb::RouteRequest) -> Self {
        Self {
            input: v.input,
            top_k: (v.top_k > 0).then_some(v.top_k as usize),
        }
    }
}

fn decision_to_pb(d: RouteDecision) -> pb::RouteResponse {
    pb::RouteResponse {
        matched: d.matched,
        route: d.route,
        score: d.score,
        cache_hit: d.cache_hit,
        latency_ms: d.latency_ms,
        top_k: d
            .top_k
            .into_iter()
            .map(|c: RouteCandidate| pb::RouteCandidate {
                route: c.route,
                score: c.score,
            })
            .collect(),
    }
}

impl From<pb::RouteBatchRequest> for GrpcRouteBatchRequest {
    fn from(v: pb::RouteBatchRequest) -> Self {
        Self {
            input: v.input,
            top_k: (v.top_k > 0).then_some(v.top_k as usize),
        }
    }
}

impl From<pb::RerankRequest> for GrpcRerankRequest {
    fn from(v: pb::RerankRequest) -> Self {
        Self {
            query: v.query,
            documents: v.documents,
            top_n: (v.top_n > 0).then_some(v.top_n as usize),
            return_documents: v.return_documents,
            model: (!v.model.is_empty()).then_some(v.model),
        }
    }
}

impl From<GrpcRerankResponse> for pb::RerankResponse {
    fn from(v: GrpcRerankResponse) -> Self {
        Self {
            model: v.model,
            results: v
                .results
                .into_iter()
                .map(|r| pb::RerankResult {
                    index: r.index as u32,
                    relevance_score: r.relevance_score,
                    document: r.document,
                })
                .collect(),
        }
    }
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

struct WireMsg<T> {
    value: T,
}

struct HybridCodec<PEnc, PDec, JEnc, JDec, EncItem, DecItem> {
    is_json: Arc<AtomicBool>,
    to_pb: fn(EncItem) -> PEnc,
    from_pb: fn(PDec) -> DecItem,
    from_json: fn(JDec) -> DecItem,
    _pd: PhantomData<fn() -> (JEnc, EncItem)>,
}

impl<PEnc, PDec, JEnc, JDec, EncItem, DecItem>
    HybridCodec<PEnc, PDec, JEnc, JDec, EncItem, DecItem>
{
    fn new(
        to_pb: fn(EncItem) -> PEnc,
        from_pb: fn(PDec) -> DecItem,
        from_json: fn(JDec) -> DecItem,
    ) -> Self {
        Self {
            is_json: Arc::new(AtomicBool::new(false)),
            to_pb,
            from_pb,
            from_json,
            _pd: PhantomData,
        }
    }
}

struct HybridEncoder<PEnc, JEnc, EncItem> {
    is_json: Arc<AtomicBool>,
    to_pb: fn(EncItem) -> PEnc,
    _pd: PhantomData<fn() -> JEnc>,
}

struct HybridDecoder<PDec, JDec, DecItem> {
    is_json: Arc<AtomicBool>,
    from_pb: fn(PDec) -> DecItem,
    from_json: fn(JDec) -> DecItem,
}

impl<PEnc, JEnc, EncItem> Encoder for HybridEncoder<PEnc, JEnc, EncItem>
where
    PEnc: Message,
    EncItem: Serialize,
{
    type Item = WireMsg<EncItem>;
    type Error = Status;

    fn encode(&mut self, item: Self::Item, dst: &mut EncodeBuf<'_>) -> Result<(), Self::Error> {
        if self.is_json.load(Ordering::Relaxed) {
            serde_json::to_writer(dst.writer(), &item.value)
                .map_err(|e| Status::internal(format!("json encode failed: {e}")))
        } else {
            let pb_msg = (self.to_pb)(item.value);
            pb_msg
                .encode(dst)
                .map_err(|e| Status::internal(format!("protobuf encode failed: {e}")))
        }
    }
}

impl<PDec, JDec, DecItem> Decoder for HybridDecoder<PDec, JDec, DecItem>
where
    PDec: Message + Default,
    JDec: DeserializeOwned,
{
    type Item = WireMsg<DecItem>;
    type Error = Status;

    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Self::Item>, Self::Error> {
        let first_non_ws = src
            .chunk()
            .iter()
            .copied()
            .find(|b| !b.is_ascii_whitespace());
        if first_non_ws == Some(b'{') {
            self.is_json.store(true, Ordering::Relaxed);
            let parsed: JDec = serde_json::from_reader(src.reader())
                .map_err(|e| Status::internal(format!("json decode failed: {e}")))?;
            Ok(Some(WireMsg {
                value: (self.from_json)(parsed),
            }))
        } else {
            self.is_json.store(false, Ordering::Relaxed);
            let parsed = PDec::decode(src)
                .map_err(|e| Status::internal(format!("protobuf decode failed: {e}")))?;
            Ok(Some(WireMsg {
                value: (self.from_pb)(parsed),
            }))
        }
    }
}

impl<PEnc, PDec, JEnc, JDec, EncItem, DecItem> Codec
    for HybridCodec<PEnc, PDec, JEnc, JDec, EncItem, DecItem>
where
    PEnc: Message + Send + 'static,
    PDec: Message + Default + Send + 'static,
    JEnc: Send + 'static,
    JDec: DeserializeOwned + Send + 'static,
    EncItem: Serialize + Send + 'static,
    DecItem: Send + 'static,
{
    type Encode = WireMsg<EncItem>;
    type Decode = WireMsg<DecItem>;
    type Encoder = HybridEncoder<PEnc, JEnc, EncItem>;
    type Decoder = HybridDecoder<PDec, JDec, DecItem>;

    fn encoder(&mut self) -> Self::Encoder {
        HybridEncoder {
            is_json: self.is_json.clone(),
            to_pb: self.to_pb,
            _pd: PhantomData,
        }
    }

    fn decoder(&mut self) -> Self::Decoder {
        HybridDecoder {
            is_json: self.is_json.clone(),
            from_pb: self.from_pb,
            from_json: self.from_json,
        }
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
                let codec = HybridCodec::<
                    pb::HealthCheckResponse,
                    pb::HealthCheckRequest,
                    GrpcHealthResponse,
                    GrpcHealthRequest,
                    GrpcHealthResponse,
                    GrpcHealthRequest,
                >::new(
                    |r| pb::HealthCheckResponse {
                        status: if r.status == "SERVING" { 1 } else { 2 },
                    },
                    |p| GrpcHealthRequest { service: p.service },
                    |j| j,
                );
                let mut grpc = tonic::server::Grpc::new(codec);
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
    registry: ModelRegistry,
    runtime: ServerRuntime,
}

impl EmbedRouteGrpcService {
    pub fn new(router: impl Into<HotRouter>, embedder: Arc<BertEmbedder>) -> Self {
        Self {
            router: router.into(),
            registry: ModelRegistry::new(embedder),
            runtime: ServerRuntime::default(),
        }
    }

    pub fn with_registry(mut self, registry: ModelRegistry) -> Self {
        self.registry = registry;
        self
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
        let registry = self.registry.clone();
        let runtime = self.runtime.clone();

        match req.uri().path() {
            "/embedroute.v1.EmbedRouteService/Embed" => {
                if let Err(status) = check_grpc_auth(&runtime, req.headers()) {
                    return Box::pin(async move { Ok(status.into_http()) });
                }
                let svc = EmbedRpc { registry, runtime };
                let codec = HybridCodec::<
                    pb::EmbedResponse,
                    pb::EmbedRequest,
                    GrpcEmbedResponse,
                    GrpcEmbedRequest,
                    GrpcEmbedResponse,
                    GrpcEmbedRequest,
                >::new(Into::into, Into::into, |j| j);
                let mut grpc = tonic::server::Grpc::new(codec);
                Box::pin(async move { Ok(grpc.unary(svc, req).await) })
            }
            "/embedroute.v1.EmbedRouteService/EmbedStream" => {
                if let Err(status) = check_grpc_auth(&runtime, req.headers()) {
                    return Box::pin(async move { Ok(status.into_http()) });
                }
                let svc = EmbedStreamRpc { registry, runtime };
                let codec = HybridCodec::<
                    pb::EmbedResponse,
                    pb::EmbedRequest,
                    GrpcEmbedResponse,
                    GrpcEmbedRequest,
                    GrpcEmbedResponse,
                    GrpcEmbedRequest,
                >::new(Into::into, Into::into, |j| j);
                let mut grpc = tonic::server::Grpc::new(codec);
                Box::pin(async move { Ok(grpc.server_streaming(svc, req).await) })
            }
            "/embedroute.v1.EmbedRouteService/Route" => {
                if let Err(status) = check_grpc_auth(&runtime, req.headers()) {
                    return Box::pin(async move { Ok(status.into_http()) });
                }
                let svc = RouteRpc { router, runtime };
                let codec = HybridCodec::<
                    pb::RouteResponse,
                    pb::RouteRequest,
                    RouteDecision,
                    GrpcRouteRequest,
                    RouteDecision,
                    GrpcRouteRequest,
                >::new(decision_to_pb, Into::into, |j| j);
                let mut grpc = tonic::server::Grpc::new(codec);
                Box::pin(async move { Ok(grpc.unary(svc, req).await) })
            }
            "/embedroute.v1.EmbedRouteService/RouteBatch" => {
                if let Err(status) = check_grpc_auth(&runtime, req.headers()) {
                    return Box::pin(async move { Ok(status.into_http()) });
                }
                let svc = RouteBatchRpc { router, runtime };
                let codec = HybridCodec::<
                    pb::RouteBatchResponse,
                    pb::RouteBatchRequest,
                    GrpcRouteBatchResponse,
                    GrpcRouteBatchRequest,
                    GrpcRouteBatchResponse,
                    GrpcRouteBatchRequest,
                >::new(
                    |r| pb::RouteBatchResponse {
                        decisions: r.decisions.into_iter().map(decision_to_pb).collect(),
                    },
                    Into::into,
                    |j| j,
                );
                let mut grpc = tonic::server::Grpc::new(codec);
                Box::pin(async move { Ok(grpc.unary(svc, req).await) })
            }
            "/embedroute.v1.EmbedRouteService/Rerank" => {
                if let Err(status) = check_grpc_auth(&runtime, req.headers()) {
                    return Box::pin(async move { Ok(status.into_http()) });
                }
                let svc = RerankRpc { registry, runtime };
                let codec = HybridCodec::<
                    pb::RerankResponse,
                    pb::RerankRequest,
                    GrpcRerankResponse,
                    GrpcRerankRequest,
                    GrpcRerankResponse,
                    GrpcRerankRequest,
                >::new(Into::into, Into::into, |j| j);
                let mut grpc = tonic::server::Grpc::new(codec);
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

impl Service<Request<WireMsg<GrpcHealthRequest>>> for HealthRpc {
    type Response = Response<WireMsg<GrpcHealthResponse>>;
    type Error = Status;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _req: Request<WireMsg<GrpcHealthRequest>>) -> Self::Future {
        let status = if self.router.current().is_ok() {
            "SERVING"
        } else {
            "NOT_SERVING"
        };
        Box::pin(async move {
            Ok(Response::new(WireMsg {
                value: GrpcHealthResponse {
                    status: status.to_string(),
                },
            }))
        })
    }
}

struct EmbedRpc {
    registry: ModelRegistry,
    runtime: ServerRuntime,
}

impl Service<Request<WireMsg<GrpcEmbedRequest>>> for EmbedRpc {
    type Response = Response<WireMsg<GrpcEmbedResponse>>;
    type Error = Status;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: Request<WireMsg<GrpcEmbedRequest>>) -> Self::Future {
        let registry = self.registry.clone();
        let runtime = self.runtime.clone();
        Box::pin(async move {
            let payload = req.into_inner().value;
            if payload.input.is_empty() {
                return Err(Status::invalid_argument(
                    "input must contain at least one string",
                ));
            }
            let embedder = registry.resolve(payload.model.as_deref()).ok_or_else(|| {
                Status::not_found(format!(
                    "unknown model '{}'",
                    payload.model.as_deref().unwrap_or("")
                ))
            })?;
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

            Ok(Response::new(WireMsg {
                value: GrpcEmbedResponse { model, embeddings },
            }))
        })
    }
}

struct EmbedStreamRpc {
    registry: ModelRegistry,
    runtime: ServerRuntime,
}

impl ServerStreamingService<WireMsg<GrpcEmbedRequest>> for EmbedStreamRpc {
    type Response = WireMsg<GrpcEmbedResponse>;
    type ResponseStream = ReceiverStream<Result<Self::Response, Status>>;
    type Future =
        Pin<Box<dyn Future<Output = Result<Response<Self::ResponseStream>, Status>> + Send>>;

    fn call(&mut self, req: Request<WireMsg<GrpcEmbedRequest>>) -> Self::Future {
        let registry = self.registry.clone();
        let runtime = self.runtime.clone();
        Box::pin(async move {
            let payload = req.into_inner().value;
            if payload.input.is_empty() {
                return Err(Status::invalid_argument(
                    "input must contain at least one string",
                ));
            }
            let embedder = registry.resolve(payload.model.as_deref()).ok_or_else(|| {
                Status::not_found(format!(
                    "unknown model '{}'",
                    payload.model.as_deref().unwrap_or("")
                ))
            })?;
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
            let _ = &runtime;
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            tokio::spawn(async move {
                for chunk in payload.input.chunks(8) {
                    let emb_clone = embedder.clone();
                    let owned: Vec<String> = chunk.to_vec();
                    let res = tokio::task::spawn_blocking(move || {
                        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
                        let vectors = emb_clone
                            .embed_batch(&refs)
                            .map_err(|e| Status::internal(e.to_string()))?;
                        crate::apply_matryoshka(vectors, dimensions, model_dim)
                            .map_err(Status::invalid_argument)
                    })
                    .await;
                    let item = match res {
                        Ok(Ok(embeddings)) => Ok(WireMsg {
                            value: GrpcEmbedResponse {
                                model: model.clone(),
                                embeddings,
                            },
                        }),
                        Ok(Err(st)) => Err(st),
                        Err(e) => Err(Status::internal(e.to_string())),
                    };
                    if tx.send(item).await.is_err() {
                        break;
                    }
                }
            });
            Ok(Response::new(ReceiverStream::new(rx)))
        })
    }
}

struct RouteRpc {
    router: HotRouter,
    runtime: ServerRuntime,
}

impl Service<Request<WireMsg<GrpcRouteRequest>>> for RouteRpc {
    type Response = Response<WireMsg<RouteDecision>>;
    type Error = Status;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: Request<WireMsg<GrpcRouteRequest>>) -> Self::Future {
        let router_handle = self.router.clone();
        let runtime = self.runtime.clone();
        Box::pin(async move {
            let payload = req.into_inner().value;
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

            Ok(Response::new(WireMsg { value: decision }))
        })
    }
}

struct RouteBatchRpc {
    router: HotRouter,
    runtime: ServerRuntime,
}

impl Service<Request<WireMsg<GrpcRouteBatchRequest>>> for RouteBatchRpc {
    type Response = Response<WireMsg<GrpcRouteBatchResponse>>;
    type Error = Status;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: Request<WireMsg<GrpcRouteBatchRequest>>) -> Self::Future {
        let router_handle = self.router.clone();
        let runtime = self.runtime.clone();
        Box::pin(async move {
            let payload = req.into_inner().value;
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

            Ok(Response::new(WireMsg {
                value: GrpcRouteBatchResponse { decisions },
            }))
        })
    }
}

struct RerankRpc {
    registry: ModelRegistry,
    runtime: ServerRuntime,
}

impl Service<Request<WireMsg<GrpcRerankRequest>>> for RerankRpc {
    type Response = Response<WireMsg<GrpcRerankResponse>>;
    type Error = Status;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: Request<WireMsg<GrpcRerankRequest>>) -> Self::Future {
        let registry = self.registry.clone();
        let runtime = self.runtime.clone();
        Box::pin(async move {
            let payload = req.into_inner().value;
            if payload.query.trim().is_empty() || payload.documents.is_empty() {
                return Err(Status::invalid_argument(
                    "query and documents must be non-empty",
                ));
            }
            let embedder = registry.resolve(payload.model.as_deref()).ok_or_else(|| {
                Status::not_found(format!(
                    "unknown model '{}'",
                    payload.model.as_deref().unwrap_or("")
                ))
            })?;
            let model = payload
                .model
                .unwrap_or_else(|| embedder.model_name().to_string());
            let top_n = payload.top_n;
            let return_documents = payload.return_documents;
            let query = payload.query;
            let documents = payload.documents;

            let results = run_grpc_guarded(&runtime, async move {
                tokio::task::spawn_blocking(move || {
                    let ranked = embedder
                        .rerank(&query, &documents, top_n)
                        .map_err(|e| Status::internal(e.to_string()))?;
                    Ok::<_, Status>(
                        ranked
                            .into_iter()
                            .map(|(index, relevance_score)| GrpcRerankResult {
                                index,
                                relevance_score,
                                document: return_documents.then(|| documents[index].clone()),
                            })
                            .collect(),
                    )
                })
                .await
                .map_err(|e| Status::internal(e.to_string()))?
            })
            .await?;

            Ok(Response::new(WireMsg {
                value: GrpcRerankResponse { model, results },
            }))
        })
    }
}
