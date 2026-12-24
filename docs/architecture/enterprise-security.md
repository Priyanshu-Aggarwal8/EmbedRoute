# Enterprise Security & Multi-Tenant Hardening (`v6.2.0` / `v7.0.0`)

## 1. Authentication Modes

EmbedRoute supports two mutually clean authentication tiers:

1. **Multi-tenant hashed keys (`EMBEDROUTE_TENANTS_CONFIG`, recommended for production):**
   ```json
   {
     "tenants": [
       { "id": "acme", "key_sha256": "<64-char hex sha256>", "rps": 50.0, "admin": false },
       { "id": "platform-ops", "key_sha256": "<64-char hex sha256>", "rps": 20.0, "admin": true }
     ]
   }
   ```
   - Plaintext API keys are never stored on disk; EmbedRoute hashes incoming `Authorization: Bearer` tokens with pure-Rust SHA-256 and compares digests in constant time.
   - Non-admin tenants receive `403 Forbidden` on control-plane routes (`/v1/routes/{mutate,reload,replicate,log}`, `/v1/models/load`, `DELETE /v1/models/*`, `/v1/vision/load`, `/v1/gateway/upstreams`).
   - Verified tenant IDs cannot be spoofed via `x-tenant-id`.
   - Per-tenant token-bucket limits return `429 Too Many Requests` (`retry-after: 1`) and increment `embedroute_tenant_rate_limited_total`.

2. **Single/dual static keys (simple deployments):**
   - `EMBEDROUTE_API_KEY` protects `/v1/*` data-plane inference.
   - `EMBEDROUTE_ADMIN_KEY` protects mutating/control-plane routes independently (falling back to `EMBEDROUTE_API_KEY` if unset).

## 2. Multi-Tenant Cache Isolation
- `SemanticRouter` isolates L1 (`ExactCache`) keys by `{tenant}\0{query}` and filters L1.5 (`SemanticCache`) cosine matches strictly by `tenant`.
- `UpstreamGateway` isolates exact and semantic response cache entries strictly by `tenant`.

## 3. PII & Secret Redaction (`EMBEDROUTE_REDACT_PII=true`)
- Masks emails (`[REDACTED_EMAIL]`), SSN-like patterns (`[REDACTED_SSN]`), and common API token prefixes (`[REDACTED_SECRET]`) before prompts enter the gateway response cache or routing cache keys.

## 4. Structured Audit Logging
- Every `POST /v1/routes/mutate` emits a structured `tracing` event with `audit=true`, `actor`, `op`, `route`, `applied`, `accepted_generation`, `active_generation`, `embed_ms`, and `accept_to_visible_ms`.

## 5. TLS / mTLS Termination Profile
Deploy EmbedRoute on an internal cluster network behind Envoy, Nginx, or Kubernetes Ingress for TLS 1.3 / mTLS termination:

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: embedroute
  annotations:
    nginx.ingress.kubernetes.io/ssl-redirect: "true"
    nginx.ingress.kubernetes.io/backend-protocol: "HTTP"
    nginx.ingress.kubernetes.io/auth-tls-verify-client: "on"
    nginx.ingress.kubernetes.io/auth-tls-secret: "default/embedroute-ca"
spec:
  tls:
    - hosts: [embedroute.internal]
      secretName: embedroute-tls
  rules:
    - host: embedroute.internal
      http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: embedroute
                port:
                  number: 8080
```
