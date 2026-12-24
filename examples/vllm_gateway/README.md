# EmbedRoute as a GPU-Agnostic Gateway in Front of vLLM

This demo places **EmbedRoute** (`wgpu`, zero CUDA) directly in front of **vLLM** (`Qwen/Qwen2.5-7B-Instruct`).

## Request flow
1. Client sends `POST http://localhost:8080/v1/chat/completions` (optional `x-tenant-id` header or hashed multi-tenant key).
2. EmbedRoute embeds the last user message on Vulkan/Metal/DX12, redacts sensitive tokens when `EMBEDROUTE_REDACT_PII=true`, and checks its tenant-scoped exact + semantic response cache.
3. Cache hits return immediately with `x-embedroute-cache: exact_hit|semantic_hit` without hitting vLLM.
4. Cache misses route via the circuit-breaker-protected upstream chain to `http://vllm:8000/v1/chat/completions` (JSON or SSE), store the response in the tenant-scoped cache, and emit Prometheus metrics (`embedroute_gateway_saved_tokens_est_total`, `embedroute_http_request_duration_ms_bucket`).

## Run
```bash
cp -r /path/to/bge-small-en-v1.5 ./models
docker compose up -d
curl http://localhost:8080/v1/gateway/upstreams
```
