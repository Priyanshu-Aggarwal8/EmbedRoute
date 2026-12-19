# EmbedRoute RAG Showcase

This self-contained demo runs a full Retrieval-Augmented Generation (RAG) pipeline strictly over EmbedRoute's OpenAI-compatible HTTP APIs while keeping vector storage external in **Qdrant**.

No vector database dependency is added to `embedroute-server`; the demo communicates only with:

- `POST /v1/embeddings` — embeds the sample corpus and incoming query
- `POST /v1/rerank` — optionally reranks Qdrant candidates (`auto` / `maxsim`)
- `POST /v1/chat/completions` — generates a grounded answer with inline `[1]`, `[2]` citations

## Prerequisites

- Python 3.9+
- A running `embedroute-server` configured with an embedding model (optional reranker) and a chat/decoder model for `/v1/chat/completions`
- `qdrant-client` (only required for live runs; `--dry-run` uses Python stdlib only):

```bash
pip install -r examples/rag_showcase/requirements.txt
```

> **Note:** On Windows PowerShell, use `python` instead of `python3`.

## 1. Start `embedroute-server`

`embedroute-server` is configured via environment variables and listens on `0.0.0.0:8080` by default (`EMBEDROUTE_HTTP_ADDR`). Provide an embedding model (`EMBEDROUTE_MODEL`) and, for full RAG answer generation, a multi-model config (`EMBEDROUTE_MODELS_CONFIG`) that includes a decoder model for `/v1/chat/completions`:

```bash
EMBEDROUTE_MODEL=/path/to/embed-model.safetensors \
EMBEDROUTE_VOCAB=/path/to/tokenizer.json \
EMBEDROUTE_MODELS_CONFIG=/path/to/models.json \
EMBEDROUTE_HTTP_ADDR=127.0.0.1:8080 \
cargo run --release -p embedroute-server
```

On Windows PowerShell:

```powershell
$env:EMBEDROUTE_MODEL = "C:\path\to\embed-model.safetensors"
$env:EMBEDROUTE_VOCAB = "C:\path\to\tokenizer.json"
$env:EMBEDROUTE_MODELS_CONFIG = "C:\path\to\models.json"
$env:EMBEDROUTE_HTTP_ADDR = "127.0.0.1:8080"
cargo run --release -p embedroute-server
```

Set `EMBEDROUTE_API_KEY` on the server if you want to require `Authorization: Bearer <api-key>` authentication (and pass `--api-key` to `rag_demo.py`). See the repository root README for full server configuration details.

## 2. Preview Payloads (`--dry-run`)

Inspect the planned HTTP requests without importing `qdrant-client` or making network calls:

```bash
python examples/rag_showcase/rag_demo.py --dry-run
```

## 3. Run Against In-Memory Qdrant (Default)

By default, the demo stores vectors in Qdrant `:memory:` mode, so no separate Qdrant daemon is required:

```bash
python examples/rag_showcase/rag_demo.py \
  --base-url http://127.0.0.1:8080 \
  --query "How does EmbedRoute integrate with vector databases and rerank search results?" \
  --top-k 4
```

Use `--embed-model`, `--rerank-model`, and `--model` (chat model) if your server exposes multiple named models, and `--api-key` if Bearer authentication is enabled.

### Rerank Options

EmbedRoute's `/v1/rerank` endpoint accepts `strategy` values `"auto"` or `"maxsim"`:

- `--rerank-strategy auto` (default): sends `"auto"`, which selects a configured cross-encoder reranker when available.
- `--rerank-strategy maxsim`: sends `"maxsim"` for late-interaction token-level scoring.
- `--rerank-strategy cross-encoder`: convenience alias that sends `"auto"` and logs a note explaining the wire mapping.
- `--skip-rerank`: bypasses `/v1/rerank` and passes Qdrant cosine-similarity hits straight to `/v1/chat/completions`.

Example using MaxSim reranking and keeping the top 3 passages:

```bash
python examples/rag_showcase/rag_demo.py \
  --base-url http://127.0.0.1:8080 \
  --rerank-strategy maxsim \
  --top-k 5 \
  --rerank-top-n 3
```

## 4. Run Against an External Qdrant Server

Start Qdrant externally (for example with Docker) and pass `--qdrant-url`:

```bash
docker run --rm -p 6333:6333 qdrant/qdrant
python examples/rag_showcase/rag_demo.py \
  --base-url http://127.0.0.1:8080 \
  --qdrant-url http://127.0.0.1:6333 \
  --collection embedroute_rag_showcase
```

## Scope

Vector indexing, persistence, filtering, and lifecycle management stay outside `embedroute-server` in your chosen external vector database. This example demonstrates how to compose EmbedRoute's inference endpoints cleanly with Qdrant over standard HTTP.
