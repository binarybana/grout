#!/usr/bin/env python3
"""Latency of grout-decision (or any /v1/decisions endpoint) at given read lengths.

Measures like the hosted-API benchmark of 2026-12-16 (median client wall time per request, one noul question per
request, warm-up request first), and splits the server side using grout-decision's timing headers:
prepare (parse + tokenize), queue (runnable but not running), service (GPU read time).

    ./run_decision.sh &                                   # or MAX_SEQ=65536 ./run_decision.sh
    python3 scripts/decision_bench.py --lengths 1024,8192,65536 --repeat 5
    python3 scripts/decision_bench.py --lengths 8192 --concurrency 4 --repeat 4   # queue time under load
    python3 scripts/decision_bench.py --lengths 256,1024 --concurrency 32 --repeat 8  # throughput (req/s) under load

Under concurrency the table also gives the throughput of the timed phase (requests/s, read tokens/s) and, from the
server's /health totals, how many reads ran in multi-read batches.

Stdlib only. Read lengths are hit within ~1% by calibrating the filler text against the server's
`usage.input_tokens` (one extra request per length).
"""

import argparse
import concurrent.futures as cf
import http.client
import json
import statistics
import sys
import time
import urllib.parse

WORDS = ("the service report customer said that order was late and team will check status again today system "
         "error after update payment failed for account user asked about refund policy while network").split()


def filler(n_words):
    return " ".join(WORDS[(i * 7 + i // 5) % len(WORDS)] for i in range(n_words))


def request_body(model, n_words, tag):
    return {
        "model": model,
        "state": {"ticket": tag, "log": filler(n_words)},
        "questions": {"urgent": {"type": "noul", "instructions": "Does this ticket need urgent attention?"}},
    }


def post(url, body):
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
    data = json.dumps(body).encode()
    t0 = time.perf_counter()
    conn.request("POST", u.path, body=data, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    payload = resp.read()
    wall = time.perf_counter() - t0
    hdr = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {payload[:500]!r}")
    out = json.loads(payload)
    ms = lambda k: float(hdr[k]) if k in hdr else float("nan")
    return {
        "wall_ms": wall * 1e3,
        "prepare_ms": ms("x-grout-prepare-ms"),
        "queue_ms": ms("x-grout-queue-ms"),
        "first_wait_ms": ms("x-grout-first-wait-ms"),
        "service_ms": ms("x-grout-service-ms"),
        "total_ms": ms("x-grout-total-ms"),
        "tokens": out["usage"]["input_tokens"],
    }


def calibrate(url, model, target):
    # ~1.2 tokens per filler word; one probe then a linear correction.
    words = max(1, int(target / 1.2))
    for _ in range(3):
        got = post(url, request_body(model, words, "calibrate"))["tokens"]
        if abs(got - target) <= max(8, target // 100):
            break
        words = max(1, int(words * (target - 120) / max(1, got - 120)))
    return words, got


def health_totals(url):
    u = urllib.parse.urlparse(url)
    try:
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=10)
        conn.request("GET", "/health")
        out = json.loads(conn.getresponse().read())
        conn.close()
        return out.get("scheduler", {}).get("totals", {})
    except Exception:  # noqa: BLE001 (another server without /health totals)
        return {}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090/v1/decisions")
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4")
    ap.add_argument("--lengths", default="1024,8192,65536")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=1, help="concurrent clients (queue time under load)")
    ap.add_argument("--json", help="write raw samples here")
    a = ap.parse_args()
    rows, raw = [], {}
    for target in [int(x) for x in a.lengths.split(",")]:
        words, got = calibrate(a.url, a.model, target)
        post(a.url, request_body(a.model, words, "warmup"))
        samples = []
        n = a.repeat * a.concurrency
        bodies = [request_body(a.model, words, f"r{i}") for i in range(n)]
        h0 = health_totals(a.url)
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(a.concurrency) as ex:
            # A distinct tag per request so nothing could be served from a cache.
            futs = [ex.submit(post, a.url, b) for b in bodies]
            samples = [f.result() for f in futs]
        phase = time.perf_counter() - t0
        h1 = health_totals(a.url)
        raw[target] = samples
        med = lambda k: statistics.median(s[k] for s in samples)
        tokens = sum(s["tokens"] for s in samples)
        batched = h1.get("batched_reads", 0) - h0.get("batched_reads", 0)
        reads = h1.get("reads", 0) - h0.get("reads", 0)
        rows.append((target, samples[0]["tokens"], len(samples), med("wall_ms"), pct([s["wall_ms"] for s in samples], 0.9),
                     med("prepare_ms"), med("queue_ms"), med("first_wait_ms"), med("service_ms"), med("total_ms"),
                     statistics.median(s["total_ms"] - s["service_ms"] for s in samples),
                     pct([s["total_ms"] - s["service_ms"] for s in samples], 0.9),
                     statistics.median(s["wall_ms"] - s["total_ms"] for s in samples), len(samples) / phase,
                     tokens / phase, f"{batched}/{reads}" if reads else "-"))
        print(f"{target}: done ({len(samples)} requests)", file=sys.stderr)
    print(f"concurrency {a.concurrency}, {a.repeat} requests per client, one noul question per request")
    print("| target | tokens | n | wall p50 ms | wall p90 ms | prepare ms | queue ms | first wait ms | service ms "
          "| total ms | total-service p50 | total-service p90 | wall-total p50 | req/s | read tok/s | batched reads |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| {} | {} | {} | {:.1f} | {:.1f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.1f} | {:.0f} | {} |".format(*r))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(raw, f, indent=1)


if __name__ == "__main__":
    main()
