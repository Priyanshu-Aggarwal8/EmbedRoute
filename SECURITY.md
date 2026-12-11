# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **EmbedRoute**, please do **not** open a public issue. Report it privately via GitHub Security Advisories on [`Priyanshu-Aggarwal8/EmbedRoute`](https://github.com/Priyanshu-Aggarwal8/EmbedRoute/security/advisories/new) with:

- A clear description of the vulnerability and affected component (`embedroute-core`, `embedroute-gpu`, `embedroute-router`, or `embedroute-server`).
- Reproduction steps or proof-of-concept payload.
- Version or commit SHA tested.

## Supported Versions

| Version | Supported |
| --- | --- |
| `1.0.x` | Yes |
| `< 1.0.0` | Security fixes backported at maintainer discretion |

## Hardening Checklist for Production Deployments

- Set `EMBEDROUTE_API_KEY` when exposing `/v1/*` or gRPC ports beyond localhost/private VPCs; keep `/healthz`, `/readyz`, and `/metrics` reachable by your orchestrator or internal scraper only.
- Bound queue memory and tail latency with `EMBEDROUTE_MAX_INFLIGHT` and `EMBEDROUTE_REQUEST_TIMEOUT_MS`.
- Mount `models/` read-only in containers and verify checkpoint checksums before loading untrusted model files.
