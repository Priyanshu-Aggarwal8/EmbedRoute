# EmbedRoute Zero-Dependency Clients

Tiny drop-in clients with zero external dependencies (Python stdlib `urllib` and TypeScript `fetch`):

- [`embedroute_client.py`](embedroute_client.py):
  ```sh
  python examples/clients/embedroute_client.py
  ```
- [`embedroute_client.ts`](embedroute_client.ts): copy directly into any Node 20+, Bun, Deno, or browser project.

Both cover:
- OpenAI-compatible `POST /v1/embeddings`
- Semantic routing `POST /v1/route` and `POST /v1/decisions`
- Reranking `POST /v1/rerank` (`auto` and `maxsim`)
- TEI wire-format aliases `POST /embed` and `POST /rerank`
