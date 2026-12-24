import argparse
import json
import threading
import time
import urllib.error
import urllib.request


def post_json(url: str, body: dict, headers: dict, timeout_s: float) -> tuple[int, float]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp.read()
            return resp.status, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as exc:
        return exc.code, (time.perf_counter() - t0) * 1000.0
    except (urllib.error.URLError, TimeoutError):
        return 0, (time.perf_counter() - t0) * 1000.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sustained EmbedRoute load and route-mutation soak test.")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--duration-s", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mutate", action="store_true", help="Send concurrent generation-fenced route mutations")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--admin-key", default=None)
    args = parser.parse_args()

    stop_at = time.monotonic() + max(args.duration_s, 1)
    lock = threading.Lock()
    stats = {"ok": 0, "errors": 0, "mut_ok": 0, "mut_err": 0, "latencies": []}
    data_headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    admin_headers = (
        {"Authorization": f"Bearer {args.admin_key}"}
        if args.admin_key
        else data_headers
    )

    def reader() -> None:
        while time.monotonic() < stop_at:
            code, ms = post_json(
                f"{args.url.rstrip('/')}/v1/route",
                {"input": "gpu shader billing query"},
                data_headers,
                10.0,
            )
            with lock:
                if code == 200:
                    stats["ok"] += 1
                    stats["latencies"].append(ms)
                else:
                    stats["errors"] += 1

    def mutator() -> None:
        gen = 1000
        while time.monotonic() < stop_at:
            gen += 1
            code, _ = post_json(
                f"{args.url.rstrip('/')}/v1/routes/mutate",
                {
                    "op": "upsert",
                    "generation": gen,
                    "route": {
                        "name": "soak_canary",
                        "utterances": ["soak probe query"],
                        "threshold": 0.9,
                    },
                },
                admin_headers,
                15.0,
            )
            with lock:
                if code == 200:
                    stats["mut_ok"] += 1
                else:
                    stats["mut_err"] += 1
            time.sleep(0.5)

    threads = [threading.Thread(target=reader) for _ in range(max(args.workers, 1))]
    if args.mutate:
        threads.append(threading.Thread(target=mutator))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lats = sorted(stats["latencies"])
    p50 = lats[len(lats) // 2] if lats else 0.0
    p99 = lats[min(int(len(lats) * 0.99), len(lats) - 1)] if lats else 0.0
    print(
        json.dumps(
            {
                "ok": stats["ok"],
                "errors": stats["errors"],
                "mut_ok": stats["mut_ok"],
                "mut_err": stats["mut_err"],
                "p50_ms": round(p50, 2),
                "p99_ms": round(p99, 2),
            },
            indent=2,
        )
    )
    return 0 if stats["errors"] == 0 and stats["mut_err"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
