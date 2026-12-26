"""Zero-dependency Python client for EmbedRoute (OpenAI + TEI + Semantic Router APIs)."""

from __future__ import annotations

import json
import urllib.request
from typing import Any


class EmbedRouteClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", api_key: str | None = None, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def embed(
        self,
        inputs: str | list[str],
        *,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> list[list[float]]:
        payload: dict[str, Any] = {"input": inputs}
        if model:
            payload["model"] = model
        if dimensions is not None:
            payload["dimensions"] = dimensions
        body = self._post("/v1/embeddings", payload)
        return [item["embedding"] for item in body["data"]]

    def embed_tei(self, inputs: str | list[str]) -> list[list[float]]:
        """TEI-compatible /embed alias returning bare float[][] vectors."""
        return self._post("/embed", {"inputs": inputs})

    def route(self, query: str) -> dict[str, Any]:
        return self._post("/v1/route", {"input": query})

    def decide(self, query: str) -> dict[str, Any]:
        """Lightweight semantic-router /v1/decisions adapter."""
        return self._post("/v1/decisions", {"input": query})

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
        strategy: str = "auto",
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"query": query, "documents": documents, "strategy": strategy}
        if top_n is not None:
            payload["top_n"] = top_n
        return self._post("/v1/rerank", payload)["results"]

    def rerank_tei(self, query: str, texts: list[str]) -> list[dict[str, Any]]:
        """TEI-compatible /rerank alias returning [{index, score}]."""
        return self._post("/rerank", {"query": query, "texts": texts})


if __name__ == "__main__":
    client = EmbedRouteClient()
    vecs = client.embed(["Vulkan compute shaders", "Semantic cache routing"])
    print(f"Embedded {len(vecs)} texts (dim={len(vecs[0])})")
    print("Route:", client.route("reset my billing invoice"))
    print("Rerank:", client.rerank("GPU shaders", ["billing invoice", "WGSL Vulkan kernels"]))
