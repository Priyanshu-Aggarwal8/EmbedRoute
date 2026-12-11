use std::convert::Infallible;
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use bytes::{Buf, BufMut};
use embedroute_router::{RouteDecision, SemanticRouter, TextEmbedder};
use serde::Serialize;
use serde::de::DeserializeOwned;
use tonic::body::Body;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::server::NamedService;
use tonic::{Request, Response, Status};
use tower::Service;

use crate::backend::BertEmbedder;

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcEmbedRequest {
    pub input: Vec<String>,
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcEmbedResponse {
    pub model: String,
    pub embeddings: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, serde::Deserialize)]
pub struct GrpcRouteRequest {
    pub input: String,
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
pub struct EmbedRouteGrpcService {
    router: Arc<SemanticRouter>,
    embedder: Arc<BertEmbedder>,
}

impl EmbedRouteGrpcService {
    pub fn new(router: Arc<SemanticRouter>, embedder: Arc<BertEmbedder>) -> Self {
        Self { router, embedder }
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

        match req.uri().path() {
            "/embedroute.v1.EmbedRouteService/Embed" => {
                let svc = EmbedRpc { embedder };
                let mut grpc = tonic::server::Grpc::new(JsonCodec::<
                    GrpcEmbedResponse,
                    GrpcEmbedRequest,
                >::default());
                Box::pin(async move { Ok(grpc.unary(svc, req).await) })
            }
            "/embedroute.v1.EmbedRouteService/Route" => {
                let svc = RouteRpc { router };
                let mut grpc = tonic::server::Grpc::new(
                    JsonCodec::<RouteDecision, GrpcRouteRequest>::default(),
                );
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

struct EmbedRpc {
    embedder: Arc<BertEmbedder>,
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
        Box::pin(async move {
            let payload = req.into_inner();
            if payload.input.is_empty() {
                return Err(Status::invalid_argument(
                    "input must contain at least one string",
                ));
            }
            let model = payload
                .model
                .unwrap_or_else(|| embedder.model_name().to_string());
            let embeddings = tokio::task::spawn_blocking(move || {
                payload
                    .input
                    .iter()
                    .map(|text| {
                        embedder
                            .embed(text)
                            .map_err(|e| Status::internal(e.to_string()))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .await
            .map_err(|e| Status::internal(e.to_string()))??;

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
    router: Arc<SemanticRouter>,
}

impl Service<Request<GrpcRouteRequest>> for RouteRpc {
    type Response = Response<RouteDecision>;
    type Error = Status;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: Request<GrpcRouteRequest>) -> Self::Future {
        let router = self.router.clone();
        Box::pin(async move {
            let input = req.into_inner().input;
            let decision = tokio::task::spawn_blocking(move || router.route(&input))
                .await
                .map_err(|e| Status::internal(e.to_string()))?
                .map_err(|e| Status::internal(e.to_string()))?;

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
