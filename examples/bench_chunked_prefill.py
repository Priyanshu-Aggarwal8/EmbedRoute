#!/usr/bin/env python3
"""Measure inter-token latency (ITL) under concurrent decode + long prefill load.

Zero external dependencies (stdlib only). Follows benchmark-checklist:
- Waits until all concurrent short decode streams emit token 1 before firing
  the long prompt, ensuring real overlap inside the scheduler loop.
- Counts HTTP/stream errors and total decoded tokens to confirm work happened.
- Reports p50/p95/p99/max ITL across decoding streams plus long-prompt TTFT.

Example:
  python examples/bench_chunked_prefill.py --url http://127.0.0.1:8080 --model qwen2.5 --decodes 4 --prefill-words 350 --rounds 3
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
import urllib.error
import urllib.request


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return s[idx]


def make_long_prompt(words: int) -> str:
    chunk = (
        "EmbedRoute executes transformer inference inside a single static Rust binary "
        "using portable WGSL compute shaders across Vulkan, Metal, and DirectX 12 GPUs. "
    )
    parts = chunk.split()
    out = [parts[i % len(parts)] for i in range(words)]
    return "Summarize this context in one sentence:\n\n" + " ".join(out)


def stream_chat(
    url: str,
    model: str | None,
    prompt: str,
    max_tokens: int,
    api_key: str | None,
    timeout: float,
    on_first_token: threading.Event | None = None,
) -> dict:
    payload: dict = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if model:
        payload["model"] = model
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t_start = time.perf_counter()
    token_times: list[float] = []
    error: str | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if "error" in obj and obj["error"]:
                    error = str(obj["error"])
                    break
                choices = obj.get("choices") or []
                delta = (choices[0].get("delta") or {}) if choices else {}
                content = delta.get("content")
                if content:
                    token_times.append(time.perf_counter())
                    if len(token_times) == 1 and on_first_token is not None:
                        on_first_token.set()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        error = str(exc)
    finally:
        if on_first_token is not None:
            on_first_token.set()

    ttft_ms = (token_times[0] - t_start) * 1000.0 if token_times else 0.0
    itls_ms = [
        (token_times[i] - token_times[i - 1]) * 1000.0
        for i in range(1, len(token_times))
    ]
    return {
        "tokens": len(token_times),
        "ttft_ms": ttft_ms,
        "itls_ms": itls_ms,
        "total_ms": (time.perf_counter() - t_start) * 1000.0,
        "error": error,
    }


def run_round(args: argparse.Namespace) -> dict:
    decode_results: list[dict] = [{}] * args.decodes
    ready_events = [threading.Event() for _ in range(args.decodes)]
    long_result: dict = {}

    def decode_worker(idx: int) -> None:
        decode_results[idx] = stream_chat(
            args.url,
            args.model,
            f"List {args.decode_tokens} numbered words starting from 1.",
            args.decode_tokens,
            args.api_key,
            args.timeout,
            on_first_token=ready_events[idx],
        )

    threads = [threading.Thread(target=decode_worker, args=(i,)) for i in range(args.decodes)]
    for t in threads:
        t.start()

    for ev in ready_events:
        ev.wait(timeout=args.timeout)

    long_prompt = make_long_prompt(args.prefill_words)
    long_result = stream_chat(
        args.url,
        args.model,
        long_prompt,
        args.long_tokens,
        args.api_key,
        args.timeout,
    )

    for t in threads:
        t.join(timeout=args.timeout)

    all_itls = [x for r in decode_results for x in r.get("itls_ms", [])]
    total_tokens = sum(r.get("tokens", 0) for r in decode_results) + long_result.get("tokens", 0)
    errors = sum(1 for r in decode_results if r.get("error")) + (1 if long_result.get("error") else 0)
    return {
        "itls_ms": all_itls,
        "decode_tokens": sum(r.get("tokens", 0) for r in decode_results),
        "long_tokens": long_result.get("tokens", 0),
        "long_ttft_ms": long_result.get("ttft_ms", 0.0),
        "total_tokens": total_tokens,
        "errors": errors,
        "first_error": next(
            (r["error"] for r in decode_results + [long_result] if r.get("error")),
            None,
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Chunked prefill ITL benchmark for EmbedRoute")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--decodes", type=int, default=4)
    ap.add_argument("--decode-tokens", type=int, default=40)
    ap.add_argument("--prefill-words", type=int, default=350)
    ap.add_argument("--long-tokens", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--label", default="default")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    # Warmup (discarded)
    warm = stream_chat(args.url, args.model, "Say ok.", 4, args.api_key, args.timeout)
    if warm.get("error"):
        print(f"ERROR warmup failed: {warm['error']}")
        return 1

    rounds = [run_round(args) for _ in range(args.rounds)]
    all_itls = [x for r in rounds for x in r["itls_ms"]]
    ttfts = [r["long_ttft_ms"] for r in rounds if r["long_ttft_ms"] > 0]
    total_tokens = sum(r["total_tokens"] for r in rounds)
    total_errors = sum(r["errors"] for r in rounds)

    summary = {
        "label": args.label,
        "decodes": args.decodes,
        "prefill_words": args.prefill_words,
        "rounds": args.rounds,
        "itl_samples": len(all_itls),
        "itl_p50_ms": round(percentile(all_itls, 50), 2),
        "itl_p95_ms": round(percentile(all_itls, 95), 2),
        "itl_p99_ms": round(percentile(all_itls, 99), 2),
        "itl_max_ms": round(max(all_itls) if all_itls else 0.0, 2),
        "long_ttft_p50_ms": round(percentile(ttfts, 50), 2),
        "total_tokens": total_tokens,
        "errors": total_errors,
    }
    print(json.dumps(summary, indent=2))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return 0 if total_errors == 0 and total_tokens > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
