"""End-to-end RAG showcase over EmbedRoute's OpenAI-compatible HTTP APIs and Qdrant.

Connects strictly over HTTP to:
  - POST /v1/embeddings
  - POST /v1/rerank (optional; supports --rerank-strategy or --skip-rerank)
  - POST /v1/chat/completions

Vector storage stays external in Qdrant (defaults to in-memory `:memory:` mode,
or pass --qdrant-url to connect to an external Qdrant instance).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any

SAMPLE_CORPUS: list[dict[str, str]] = [
    {
        "id": "doc-1",
        "title": "Hardware-Agnostic Compute Backends",
        "source": "docs/architecture.md",
        "text": (
            "EmbedRoute runs encoder and decoder models using hardware-agnostic GPU compute "
            "shaders across Vulkan and Metal, with CPU fallback when no compatible accelerator "
            "is available."
        ),
    },
    {
        "id": "doc-2",
        "title": "Semantic Caching and IVF Routing",
        "source": "docs/routing.md",
        "text": (
            "The /v1/route endpoint combines semantic caching with clustered IVF routing to "
            "dispatch incoming prompts to matching routes at low latency without calling an LLM "
            "for classification."
        ),
    },
    {
        "id": "doc-3",
        "title": "Quantization and KV-Cache Efficiency",
        "source": "docs/quantization.md",
        "text": (
            "Group-wise INT4 weight compression lowers memory footprint while PagedAttention-style "
            "KV-cache reuse keeps multi-turn decoding responsive on constrained hardware."
        ),
    },
    {
        "id": "doc-4",
        "title": "External Vector Database Architecture",
        "source": "docs/rag.md",
        "text": (
            "EmbedRoute intentionally keeps vector databases out of embedroute-server. Applications "
            "store embeddings in an external store such as Qdrant and call EmbedRoute over HTTP "
            "for embeddings, reranking, and chat completions."
        ),
    },
    {
        "id": "doc-5",
        "title": "Reranking Strategies",
        "source": "docs/rerank.md",
        "text": (
            "POST /v1/rerank accepts strategy 'auto' or 'maxsim'. Strategy 'auto' selects a "
            "configured cross-encoder reranker when loaded, while 'maxsim' performs late-interaction "
            "scoring over token embeddings."
        ),
    },
    {
        "id": "doc-6",
        "title": "Authentication and OpenAI Compatibility",
        "source": "docs/api.md",
        "text": (
            "Protected EmbedRoute endpoints expect an Authorization: Bearer <api-key> header. "
            "Inference endpoints follow OpenAI-compatible JSON schemas at /v1/embeddings and "
            "/v1/chat/completions alongside Cohere-style /v1/rerank."
        ),
    },
]

DEFAULT_QUERY = "How does EmbedRoute integrate with vector databases and rerank search results?"


def resolve_wire_rerank_strategy(strategy: str) -> tuple[str, str | None]:
    """Map CLI strategy flag to the wire value accepted by POST /v1/rerank."""
    if strategy == "cross-encoder":
        return (
            "auto",
            "Note: EmbedRoute /v1/rerank accepts 'auto' or 'maxsim'; sending "
            "strategy='auto' to select the configured cross-encoder when available.",
        )
    return (strategy, None)


def build_headers(api_key: str | None, *, redact: bool = False) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        token = "***" if redact else api_key
        headers["Authorization"] = f"Bearer {token}"
    return headers


def post_json(
    base_url: str,
    path: str,
    payload: dict[str, Any],
    api_key: str | None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    encoded = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=encoded,
        headers=build_headers(api_key),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise SystemExit(f"HTTP {exc.code} from POST {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(
            f"Could not reach {url}: {exc.reason}\n"
            "Verify embedroute-server is running and --base-url is correct."
        ) from exc


def fetch_embeddings(
    base_url: str,
    texts: list[str],
    model: str | None,
    api_key: str | None,
) -> list[list[float]]:
    payload: dict[str, Any] = {"input": texts}
    if model:
        payload["model"] = model
    data = post_json(base_url, "/v1/embeddings", payload, api_key)
    items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
    if len(items) != len(texts):
        raise SystemExit(
            f"Expected {len(texts)} embeddings from /v1/embeddings, got {len(items)}."
        )
    vectors: list[list[float]] = []
    for item in items:
        vec = item.get("embedding")
        if not isinstance(vec, list) or not vec:
            raise SystemExit("Expected float array embeddings from /v1/embeddings.")
        vectors.append([float(v) for v in vec])
    dim = len(vectors[0])
    if any(len(vec) != dim for vec in vectors):
        raise SystemExit("Inconsistent embedding dimensions returned by /v1/embeddings.")
    return vectors


def rerank_candidates(
    base_url: str,
    query: str,
    candidates: list[dict[str, Any]],
    strategy: str,
    top_n: int,
    model: str | None,
    api_key: str | None,
) -> list[dict[str, Any]]:
    payload: dict[str, Any] = {
        "query": query,
        "documents": [doc["text"] for doc in candidates],
        "top_n": min(top_n, len(candidates)),
        "return_documents": False,
        "strategy": strategy,
    }
    if model:
        payload["model"] = model
    data = post_json(base_url, "/v1/rerank", payload, api_key)
    reranked: list[dict[str, Any]] = []
    for item in data.get("results", []):
        idx = int(item["index"])
        if 0 <= idx < len(candidates):
            enriched = dict(candidates[idx])
            enriched["rerank_score"] = float(item["relevance_score"])
            reranked.append(enriched)
    return reranked


def build_chat_payload(
    query: str,
    context_docs: list[dict[str, Any]],
    model: str | None,
) -> dict[str, Any]:
    context_blocks = [
        f"[{rank}] {doc['title']} ({doc['source']})\n{doc['text']}"
        for rank, doc in enumerate(context_docs, start=1)
    ]
    system_prompt = (
        "You are a concise technical assistant. Answer the question using only the provided "
        "context. Cite supporting passages inline using bracketed numbers like [1] or [2]. "
        "If the context is insufficient, state that explicitly."
    )
    user_prompt = "Context:\n\n" + "\n\n".join(context_blocks) + f"\n\nQuestion: {query}"
    payload: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": False,
    }
    if model:
        payload["model"] = model
    return payload


def print_dry_run(args: argparse.Namespace) -> int:
    wire_strategy, strategy_note = resolve_wire_rerank_strategy(args.rerank_strategy)
    qdrant_target = args.qdrant_url if args.qdrant_url else ":memory:"
    sample_docs = SAMPLE_CORPUS[: min(args.top_k, len(SAMPLE_CORPUS))]
    rerank_top_n = (
        min(args.rerank_top_n, len(sample_docs))
        if args.rerank_top_n is not None
        else len(sample_docs)
    )

    print("=== EmbedRoute RAG Showcase (Dry Run) ===")
    print(f"EmbedRoute base URL : {args.base_url.rstrip('/')}")
    print(f"Qdrant target       : {qdrant_target} (collection: {args.collection})")
    print(f"Headers             : {json.dumps(build_headers(args.api_key, redact=True))}")
    print(f"Corpus documents    : {len(SAMPLE_CORPUS)}")
    print(f"Query               : {args.query}")
    print(f"Top-K retrieval     : {args.top_k}")
    if args.skip_rerank:
        print("Rerank step         : skipped (--skip-rerank)")
    else:
        print(f"Rerank step         : POST /v1/rerank (strategy={wire_strategy}, top_n={rerank_top_n})")
        if strategy_note:
            print(strategy_note)

    embed_payload: dict[str, Any] = {"input": [doc["text"] for doc in SAMPLE_CORPUS[:2]]}
    if args.embed_model:
        embed_payload["model"] = args.embed_model
    print("\n[1] Sample POST /v1/embeddings payload (first 2 corpus docs):")
    print(json.dumps(embed_payload, indent=2))

    if not args.skip_rerank:
        rerank_payload: dict[str, Any] = {
            "query": args.query,
            "documents": [doc["text"] for doc in sample_docs],
            "top_n": rerank_top_n,
            "return_documents": False,
            "strategy": wire_strategy,
        }
        if args.rerank_model:
            rerank_payload["model"] = args.rerank_model
        print("\n[2] Sample POST /v1/rerank payload:")
        print(json.dumps(rerank_payload, indent=2))

    chat_step = "[2]" if args.skip_rerank else "[3]"
    chat_payload = build_chat_payload(args.query, sample_docs[:rerank_top_n], args.model)
    print(f"\n{chat_step} Sample POST /v1/chat/completions payload:")
    print(json.dumps(chat_payload, indent=2))
    print("\nDry run complete (no qdrant-client import and no HTTP calls made).")
    return 0


def run_live(args: argparse.Namespace) -> int:
    try:
        from qdrant_client import QdrantClient, models
    except ImportError as exc:
        raise SystemExit(
            "Missing optional dependency 'qdrant-client'. Install it with:\n"
            "  pip install -r examples/rag_showcase/requirements.txt"
        ) from exc

    wire_strategy, strategy_note = resolve_wire_rerank_strategy(args.rerank_strategy)

    print(f"Embedding {len(SAMPLE_CORPUS)} sample documents via {args.base_url.rstrip('/')}/v1/embeddings ...")
    corpus_texts = [doc["text"] for doc in SAMPLE_CORPUS]
    corpus_vectors = fetch_embeddings(args.base_url, corpus_texts, args.embed_model, args.api_key)
    vector_dim = len(corpus_vectors[0])

    if args.qdrant_url:
        print(f"Connecting to external Qdrant at {args.qdrant_url} ...")
        client = QdrantClient(url=args.qdrant_url)
    else:
        print("Using in-memory Qdrant (:memory:) ...")
        client = QdrantClient(location=":memory:")

    if not client.collection_exists(args.collection):
        client.create_collection(
            collection_name=args.collection,
            vectors_config=models.VectorParams(
                size=vector_dim,
                distance=models.Distance.COSINE,
            ),
        )

    points = [
        models.PointStruct(
            id=idx,
            vector=vec,
            payload={
                "doc_id": doc["id"],
                "title": doc["title"],
                "source": doc["source"],
                "text": doc["text"],
            },
        )
        for idx, (doc, vec) in enumerate(zip(SAMPLE_CORPUS, corpus_vectors), start=1)
    ]
    client.upsert(collection_name=args.collection, points=points)
    print(f"Upserted {len(points)} vectors (dim={vector_dim}) into collection '{args.collection}'.")

    query_vector = fetch_embeddings(args.base_url, [args.query], args.embed_model, args.api_key)[0]
    search_result = client.query_points(
        collection_name=args.collection,
        query=query_vector,
        limit=args.top_k,
        with_payload=True,
    )
    candidates: list[dict[str, Any]] = []
    for hit in search_result.points:
        payload = hit.payload or {}
        candidates.append(
            {
                "id": payload.get("doc_id", str(hit.id)),
                "title": payload.get("title", "Untitled"),
                "source": payload.get("source", "unknown"),
                "text": payload.get("text", ""),
                "vector_score": float(hit.score),
            }
        )

    if not candidates:
        raise SystemExit("Qdrant returned no matching documents.")

    print(f"\nRetrieved top {len(candidates)} candidate(s) from Qdrant:")
    for rank, doc in enumerate(candidates, start=1):
        print(f"  [{rank}] {doc['title']} ({doc['source']}) - cosine={doc['vector_score']:.4f}")

    if args.skip_rerank:
        print("\nSkipping /v1/rerank (--skip-rerank).")
        selected = candidates
    else:
        if strategy_note:
            print(f"\n{strategy_note}")
        rerank_top_n = (
            min(args.rerank_top_n, len(candidates))
            if args.rerank_top_n is not None
            else len(candidates)
        )
        print(
            f"\nReranking {len(candidates)} candidate(s) via /v1/rerank "
            f"(strategy={wire_strategy}, top_n={rerank_top_n}) ..."
        )
        selected = rerank_candidates(
            args.base_url,
            args.query,
            candidates,
            wire_strategy,
            rerank_top_n,
            args.rerank_model,
            args.api_key,
        )
        if not selected:
            raise SystemExit("/v1/rerank returned no results.")
        for rank, doc in enumerate(selected, start=1):
            print(
                f"  [{rank}] {doc['title']} ({doc['source']}) - "
                f"relevance={doc['rerank_score']:.4f} (cosine={doc['vector_score']:.4f})"
            )

    print(f"\nGenerating cited answer via {args.base_url.rstrip('/')}/v1/chat/completions ...")
    chat_payload = build_chat_payload(args.query, selected, args.model)
    chat_response = post_json(args.base_url, "/v1/chat/completions", chat_payload, args.api_key)
    choices = chat_response.get("choices", [])
    if not choices or "message" not in choices[0]:
        raise SystemExit("Unexpected response payload from /v1/chat/completions.")
    answer = str(choices[0]["message"].get("content", "")).strip()

    print("\n=== Answer ===")
    print(answer)
    print("\n=== Citations ===")
    for rank, doc in enumerate(selected, start=1):
        print(f"  [{rank}] {doc['id']} - {doc['title']} ({doc['source']})")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end RAG showcase using EmbedRoute HTTP APIs and external Qdrant storage."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="Base URL of running embedroute-server",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional chat model id sent to POST /v1/chat/completions",
    )
    parser.add_argument(
        "--embed-model",
        default=None,
        help="Optional embedding model id sent to POST /v1/embeddings",
    )
    parser.add_argument(
        "--rerank-model",
        default=None,
        help="Optional reranker model id sent to POST /v1/rerank",
    )
    parser.add_argument(
        "--qdrant-url",
        default=None,
        help="Optional URL for an external Qdrant server (defaults to :memory:)",
    )
    parser.add_argument(
        "--collection",
        default="embedroute_rag_showcase",
        help="Qdrant collection name",
    )
    parser.add_argument(
        "--query",
        default=DEFAULT_QUERY,
        help="Question to answer with retrieved context",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of candidate passages to retrieve from Qdrant",
    )
    parser.add_argument(
        "--rerank-top-n",
        type=int,
        default=None,
        help="Optional number of passages to keep after reranking (defaults to --top-k)",
    )
    parser.add_argument(
        "--rerank-strategy",
        choices=("auto", "maxsim", "cross-encoder"),
        default="auto",
        help=(
            "Rerank strategy for /v1/rerank ('maxsim' or 'auto'; 'cross-encoder' maps to "
            "'auto', which uses the configured cross-encoder when available)"
        ),
    )
    parser.add_argument(
        "--skip-rerank",
        action="store_true",
        help="Skip POST /v1/rerank and send vector search hits directly to chat completions",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key sent as Authorization header",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned requests using stdlib only (no Qdrant import or HTTP calls)",
    )
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    if args.rerank_top_n is not None and args.rerank_top_n < 1:
        parser.error("--rerank-top-n must be >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return print_dry_run(args)
    return run_live(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
