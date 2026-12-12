# Ticket 36: Cross-Encoder /v1/rerank HTTP & gRPC Endpoints

Status: done

## Goal
Add sequence-pair tokenization (`encode_pair`), linear classification/rerank scoring head (`RerankHead`) with sigmoid scoring, HTTP `POST /v1/rerank`, gRPC `/embedroute.v1.EmbedRouteService/Rerank` (`HybridCodec` Protobuf + JSON), and integration tests.
