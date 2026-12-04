"""Concurrent HTTP load test for GET /api/v1/prioritize (Master Plan Section 52)."""

import argparse
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib import request as urlrequest
from urllib.error import HTTPError, URLError


def _one(url: str):
    start = time.perf_counter()
    try:
        req = urlrequest.Request(url, method="GET")
        with urlrequest.urlopen(req, timeout=10) as resp:
            resp.read()
            ok = 200 <= resp.status < 300
        return (time.perf_counter() - start) * 1000.0, ok, None
    except HTTPError as e:
        return (time.perf_counter() - start) * 1000.0, False, f"HTTP {e.code}"
    except URLError as e:
        return (time.perf_counter() - start) * 1000.0, False, str(e.reason)
    except Exception as e:
        return (time.perf_counter() - start) * 1000.0, False, str(e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/api/v1/prioritize")
    ap.add_argument("--workers", "--concurrency", type=int, default=20)
    ap.add_argument("--requests", type=int, default=50, help="requests PER worker")
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()

    target_url = args.url.rstrip("/")
    if not target_url.endswith("/api/v1/prioritize"):
        target_url = target_url + "/api/v1/prioritize"

    print(f"[load] warming up ({args.warmup} requests)...")
    for _ in range(args.warmup):
        _one(target_url)

    total = args.workers * args.requests
    print(f"[load] target={target_url}")
    print(f"[load] workers={args.workers} requests/worker={args.requests} total={total}")

    latencies, errors = [], 0
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_one, target_url) for _ in range(total)]
        for fut in as_completed(futures):
            ms, ok, err = fut.result()
            latencies.append(ms)
            if not ok:
                errors += 1
                if errors <= 5:
                    print(f"[load] error: {err}")
    wall = time.perf_counter() - wall_start

    latencies.sort()
    n = len(latencies)

    def pct(p: float) -> float:
        if not latencies:
            return 0.0
        idx = min(n - 1, int(round(p / 100.0 * (n - 1))))
        return latencies[idx]

    print("\n==== LOAD TEST RESULTS ====")
    print(f"  total requests : {n}")
    print(f"  errors         : {errors} ({errors / max(n, 1) * 100:.2f}%)")
    print(f"  wall time      : {wall:.2f} s")
    print(f"  throughput     : {n / max(wall, 1e-9):.1f} req/s")
    print(f"  p50 latency    : {pct(50):.1f} ms")
    print(f"  p95 latency    : {pct(95):.1f} ms")
    print(f"  p99 latency    : {pct(99):.1f} ms")
    print(f"  max latency    : {max(latencies):.1f} ms")
    print(f"  mean latency   : {statistics.fmean(latencies):.1f} ms")


if __name__ == "__main__":
    main()
