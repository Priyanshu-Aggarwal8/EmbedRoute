import argparse
import json
import statistics
import time
import urllib.request

PROMPTS = [
    "Hardware-agnostic GPU compute shader inference in Vulkan and Metal.",
    "Semantic caching and clustered IVF routing for low-latency LLM gateways.",
    "Group-wise INT4 weight compression with PagedAttention KV-cache reuse.",
    "Reset billing subscription invoice and update corporate card details.",
]


def bench_http(base_url: str, model: str | None, batch_size: int, iters: int) -> dict:
    payload_inputs = [PROMPTS[i % len(PROMPTS)] for i in range(batch_size)]
    body = {"input": payload_inputs}
    if model:
        body["model"] = model
    encoded = json.dumps(body).encode("utf-8")
    url = f"{base_url.rstrip('/')}/v1/embeddings"

    for _ in range(3):
        req = urllib.request.Request(
            url, data=encoded, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req) as resp:
            resp.read()

    lat_ms = []
    t_wall0 = time.perf_counter()
    for _ in range(iters):
        t0 = time.perf_counter()
        req = urllib.request.Request(
            url, data=encoded, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req) as resp:
            resp.read()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    wall_s = max(time.perf_counter() - t_wall0, 1e-9)
    lat_ms.sort()
    p50 = statistics.median(lat_ms)
    p95 = lat_ms[min(int(len(lat_ms) * 0.95), len(lat_ms) - 1)]
    return {
        "batch_size": batch_size,
        "iters": iters,
        "p50_ms": p50,
        "p95_ms": p95,
        "vec_per_sec": (iters * batch_size) / wall_s,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark EmbedRoute HTTP /v1/embeddings throughput.")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Base URL of running embedroute-server")
    parser.add_argument("--model", default=None, help="Optional model id")
    parser.add_argument("--iters", type=int, default=30, help="Measured iterations per batch size")
    args = parser.parse_args()

    print("| Batch | Iters | p50 (ms) | p95 (ms) | Throughput (vec/s) |")
    print("| --- | --- | --- | --- | --- |")
    for bs in (1, 8, 32):
        stats = bench_http(args.url, args.model, bs, args.iters)
        print(
            f"| {stats['batch_size']} | {stats['iters']} | "
            f"{stats['p50_ms']:.2f} | {stats['p95_ms']:.2f} | {stats['vec_per_sec']:.1f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
