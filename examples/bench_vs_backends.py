import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.error
import urllib.request

PROMPTS = [
    "Hardware-agnostic GPU compute shaders across Vulkan Metal and DX12.",
    "Semantic caching and clustered IVF routing for vLLM gateways.",
    "Group-wise INT4 quantization with PagedAttention KV cache reuse.",
    "Reset billing invoice and update tenant payment method.",
]


def build_prompts(repeat: int) -> list[str]:
    if repeat <= 1:
        return PROMPTS
    return [" ".join([p] * repeat) for p in PROMPTS]


def send_one(
    url: str, model: str | None, batch_size: int, prompts: list[str], timeout_s: float
) -> tuple[bool, float]:
    payload = {"input": [prompts[i % len(prompts)] for i in range(batch_size)]}
    if model:
        payload["model"] = model
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/embeddings",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp.read()
            ok = 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError):
        ok = False
    return ok, (time.perf_counter() - t0) * 1000.0


def bench_target(
    label: str,
    url: str,
    model: str | None,
    batch_size: int,
    requests: int,
    concurrency: int,
    timeout_s: float,
    prompt_repeat: int = 1,
) -> dict:
    prompts = build_prompts(prompt_repeat)
    for _ in range(min(3, requests)):
        send_one(url, model, batch_size, prompts, timeout_s)

    latencies = []
    errors = 0
    wall0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(send_one, url, model, batch_size, prompts, timeout_s)
            for _ in range(requests)
        ]
        for fut in concurrent.futures.as_completed(futs):
            ok, ms = fut.result()
            if ok:
                latencies.append(ms)
            else:
                errors += 1
    wall_s = max(time.perf_counter() - wall0, 1e-9)
    latencies.sort()

    def pct(p: float) -> float:
        if not latencies:
            return 0.0
        idx = min(int(len(latencies) * p), len(latencies) - 1)
        return latencies[idx]

    return {
        "label": label,
        "url": url,
        "ok": len(latencies),
        "errors": errors,
        "req_per_sec": len(latencies) / wall_s,
        "vec_per_sec": (len(latencies) * batch_size) / wall_s,
        "p50_ms": statistics.median(latencies) if latencies else 0.0,
        "p95_ms": pct(0.95),
        "p99_ms": pct(0.99),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare EmbedRoute vs TEI, Infinity, or vLLM /v1/embeddings endpoints."
    )
    parser.add_argument(
        "--target",
        action="append",
        required=True,
        help="Target in label=http://host:port format (repeat for multiple backends)",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--requests", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--prompt-repeat",
        type=int,
        default=1,
        help="Repeat each base prompt N times to approximate longer sequences (e.g. ~20 for ~256 tokens, ~40 for ~512 tokens)",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    rows = []
    for raw in args.target:
        label, url = raw.split("=", 1)
        rows.append(
            bench_target(
                label.strip(),
                url.strip(),
                args.model,
                args.batch_size,
                args.requests,
                args.concurrency,
                args.timeout,
                max(1, args.prompt_repeat),
            )
        )

    print("| Backend | OK | Err | req/s | vec/s | p50 (ms) | p95 (ms) | p99 (ms) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| {r['label']} | {r['ok']} | {r['errors']} | "
            f"{r['req_per_sec']:.1f} | {r['vec_per_sec']:.1f} | "
            f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
