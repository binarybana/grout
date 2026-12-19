#!/usr/bin/env python3
"""Mixed load on a running Muse-Glimmer grout-server, watching for errors and for memory growth.

  scripts/glimmer_server_soak.py --url http://127.0.0.1:8080 --pid SERVER_PID --seconds 240 [--images]

Conversations that grow, are edited or abandoned; short and long prompts; greedy and sampled; tool calls; stop strings
and token limits; clients that hang up; parallel requests; pictures; bad requests. After a warm-up share of the run the
server's host RSS and the device memory in use (nvidia-smi) may not grow by more than the limits. Python 3 stdlib only.
"""

import argparse
import concurrent.futures
import random
import subprocess
import sys
import time

import glimmer_server_e2e as e2e

SUBJECTS = ["lighthouses", "sourdough", "binary search", "the Danube", "compilers", "honey bees", "chess openings", "volcanoes", "jazz", "glaciers"]
TOOL = {"type": "function", "function": {"name": "lookup", "description": "Looks a word up.", "parameters": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]}}}


def memory(pid):
    rss = next(int(l.split()[1]) // 1024 for l in open(f"/proc/{pid}/status") if l.startswith("VmRSS"))
    gpu = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.split()[0])
    return rss, gpu


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--seconds", type=float, default=240)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--images", action="store_true")
    p.add_argument("--rss-limit", type=int, default=200, help="MiB of host growth allowed after the first 40%% of the run")
    p.add_argument("--gpu-limit", type=int, default=150, help="the same for device memory")
    args = p.parse_args()
    e2e.ARGS = argparse.Namespace(url=args.url, timeout=120, images=args.images)
    r = random.Random(args.seed)
    chats = [[e2e.user(f"Tell me about {s}.")] for s in SUBJECTS[:4]]
    count, tokens, errors, samples = {}, 0, [], []
    t0 = time.time()

    def settings():
        kw = {"reasoning_effort": r.choice(["low", "low", "medium", "xhigh"]), "max_tokens": r.choice([20, 150, 400, 900])}
        if r.random() < 0.6:
            kw |= {"temperature": 1.0, "seed": r.randrange(1000)}
        if r.random() < 0.05:
            kw |= {"temperature": 0.8, "top_k": r.choice([0, 200]), "max_tokens": 60}
        return kw

    def one(kind):
        n = 0
        if kind == "chat":
            c = r.choice(chats)
            m, _, u, _ = e2e.chat(c, **settings())
            c += [m, e2e.user(r.choice(["Go on.", "Shorter, please.", f"How does this relate to {r.choice(SUBJECTS)}?", "Give me an example in Python."]))]
            n = u["completion_tokens"]
            if len(c) > 14:
                c[:] = [e2e.user(f"Tell me about {r.choice(SUBJECTS)}.")]
        elif kind == "edit":
            c = r.choice(chats)
            del c[max(1, r.randrange(len(c)) | 1):]
            n = e2e.chat(c, **settings())[2]["completion_tokens"]
        elif kind == "long":
            k = r.choice([3000, 6000, 12000, 24000])
            n = e2e.chat([e2e.user(e2e.nonce() + e2e.filler(k) + "\nSummarize this in one line.")], max_tokens=60)[2]["completion_tokens"]
        elif kind == "hangup":
            e2e.stream(r.choice(chats), stop_after=r.choice([1, 5, 40]), **settings())
        elif kind == "tool":
            m, f, u, _ = e2e.chat([e2e.user(f"Look up the word {r.choice(SUBJECTS)}.")], tools=[TOOL], max_tokens=600, reasoning_effort="low")
            n = u["completion_tokens"]
        elif kind == "stop":
            n = e2e.chat([e2e.user("Count from 1 to 40, separated by commas.")], stop=[str(r.randrange(5, 30))], reasoning_effort="low", max_tokens=400)[2]["completion_tokens"]
        elif kind == "parallel":
            with concurrent.futures.ThreadPoolExecutor(4) as ex:
                n = sum(x[2]["completion_tokens"] for x in ex.map(lambda i: e2e.chat([e2e.user(f"Say the number {i}.")], max_tokens=80, reasoning_effort="low"), range(4)))
        elif kind == "bad":
            s = e2e.call("POST", "/v1/chat/completions", {"messages": [e2e.look("x", "corrupt.png")] if r.random() < 0.5 else []})[0]
            if s != 400:
                raise RuntimeError(f"bad request got {s}")
        elif kind == "image":
            names = r.choice([["red.png"], ["wide.png"], ["max.png"], ["photo.jpg", "square.png"], ["max.png", "max.png", "tall.png"]])
            n = e2e.chat([e2e.look("Describe what you see in one sentence.", *names), ], max_tokens=200, reasoning_effort="low")[2]["completion_tokens"]
        return n

    kinds = ["chat"] * 8 + ["edit"] * 3 + ["long"] * 2 + ["hangup"] * 2 + ["tool", "stop", "parallel", "bad"] + ["image"] * (3 if args.images else 0)
    while (t := time.time() - t0) < args.seconds:
        kind = r.choice(kinds)
        try:
            tokens += one(kind)
        except Exception as e:
            errors.append(f"{t:.0f}s {kind}: {type(e).__name__}: {str(e)[:300]}")
            print("ERROR", errors[-1], flush=True)
            if len(errors) > 5:
                break
        count[kind] = count.get(kind, 0) + 1
        samples.append((time.time() - t0, *memory(args.pid)))
    settled = [s for s in samples if s[0] >= 0.4 * args.seconds] or samples[-1:]
    for s in samples[:: max(1, len(samples) // 12)] + samples[-1:]:
        print(f"  {s[0]:5.0f}s  host RSS {s[1]} MiB  device {s[2]} MiB")
    k = max(1, len(settled) // 4)
    mean = lambda xs, i: sum(x[i] for x in xs) / len(xs)
    rss, gpu = (mean(settled[-k:], i) - mean(settled[:k], i) for i in (1, 2))
    print(f"{sum(count.values())} requests {count}, {tokens} tokens; growth after the first 40%: host {rss:+.0f} MiB, device {gpu:+.0f} MiB; device peak {max(s[2] for s in samples)} MiB; {len(errors)} errors")
    sys.exit(1 if errors or rss > args.rss_limit or gpu > args.gpu_limit else 0)


if __name__ == "__main__":
    main()
