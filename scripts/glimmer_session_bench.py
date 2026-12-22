#!/usr/bin/env python3
"""Time to first token when several clients share grout-server's Muse-Glimmer engine (parked sessions).

Drives a running server with two synthetic coding-agent sessions of --tokens tokens each and a short title request
between their turns, all generated here (no recorded text):

  A, B (first prompts), then per cycle: A, A after a title request, B, A, a title request, B

Each turn appends a tool-result-sized piece and sends the earlier replies back as the client got them. It prints per
turn the prompt and cached tokens, the time to the first streamed delta and the decode rate, and at the end the
medians of the turns that came back after another request. --mode switch alternates the two sessions only (long
contexts); --mode single runs one session alone (for comparisons of two builds).

  scripts/glimmer_session_bench.py --url http://127.0.0.1:8080 [--tokens 62000] [--cycles 3] [--out report.json]

Start the server with GROUT_GLIMMER_SESSION_MIB=0 for the numbers without parking, and with a small
GROUT_GLIMMER_SESSION_MIB and GROUT_GLIMMER_SESSION_DISK_MIB for sessions that come back from disk. Python 3 stdlib only.
"""

import argparse
import json
import random
import statistics
import sys

import glimmer_server_e2e as e2e

WORDS = "alpha batch cache delta engine frame graph handle index job kernel layer model node offset page queue ring shard tensor unit vector window".split()


def source(seed, chars):
    """Code-like text, the same for the same seed."""
    r = random.Random(seed)
    out, n = [], 0
    while n < chars:
        a, b, c = (r.choice(WORDS) for _ in range(3))
        k = r.randrange(1000)
        text = (
            f"/// Returns the {a} of the {b}, or None when the {c} is empty.\n"
            f"pub fn {a}_{b}_{k}({c}: &[u32], limit: usize) -> Option<usize> {{\n"
            f"    let {a} = {c}.iter().position(|&x| x > {k})?;\n"
            f"    ({a} < limit).then_some({a} * {r.randrange(2, 64)})\n}}\n\n"
        )
        out.append(text)
        n += len(text)
    return "".join(out)


class Session:
    def __init__(self, name, seed, chars):
        self.name, self.seed, self.n = name, seed, 0
        self.messages = [
            e2e.system(f"You are coding agent {name}. Project {seed}. Answer in one short sentence."),
            e2e.user(f"Here is a source file.\n\n{source(seed, chars)}\nWhat does the first function return?"),
        ]

    def turn(self, args):
        if self.n:
            self.messages.append(e2e.user(f"Output of the last check:\n\n{source(self.seed * 1000 + self.n, args.step_chars)}\nAnything new in it?"))
        self.n += 1
        out = e2e.stream(self.messages, max_tokens=args.max_tokens, reasoning_effort="low")
        self.messages.append(out["message"])
        return out


def title(args, n):
    ms = [e2e.system("Name the conversation in five words or fewer."), e2e.user(f"Conversation {n}: a question about a source file.")]
    return e2e.stream(ms, max_tokens=24, reasoning_effort="low")


def row(label, after, out):
    u = out["usage"]
    prompt, cached, done = u["prompt_tokens"], u["prompt_tokens_details"]["cached_tokens"], u["completion_tokens"]
    decode = out["total"] - (out["ttft"] or out["total"])
    rate = (done - 1) / decode if decode > 0.05 else None
    print(
        f"{label:<6} {after:<9} prompt {prompt:>7} cached {cached:>7} new {prompt - cached:>6}  "
        f"first {1000 * (out['ttft'] or 0):>7.0f} ms  out {done:>4}" + (f"  {rate:6.1f} tok/s" if rate else ""),
        flush=True,
    )
    return {"session": label, "after": after, "prompt": prompt, "cached": cached, "completion": done, "ttft": out["ttft"], "total": out["total"], "rate": rate, "message": out["message"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--tokens", type=int, default=62000, help="size of each session's first prompt (approximate)")
    p.add_argument("--chars-per-token", type=float, default=3.48)
    p.add_argument("--step-chars", type=int, default=1500, help="size of each turn's addition")
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--mode", choices=["interleaved", "switch", "single"], default="interleaved")
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--out")
    args = p.parse_args()
    e2e.ARGS = args
    chars = int(args.tokens * args.chars_per_token)
    a, b = Session("A", 1, chars), Session("B", 2, chars)
    rows = []
    if args.mode == "single":
        for i in range(1 + 4 * args.cycles):
            rows.append(row("A", "cold" if i == 0 else "itself", a.turn(args)))
    elif args.mode == "switch":
        # Every turn after the first two comes back to a session the other one displaced.
        rows.append(row("A", "cold", a.turn(args)))
        rows.append(row("B", "cold", b.turn(args)))
        for _ in range(args.cycles):
            rows.append(row("A", "other", a.turn(args)))
            rows.append(row("B", "other", b.turn(args)))
    else:
        rows.append(row("A", "cold", a.turn(args)))
        rows.append(row("B", "cold", b.turn(args)))
        rows.append(row("A", "other", a.turn(args)))
        for i in range(args.cycles):
            rows.append(row("A", "itself", a.turn(args)))
            rows.append(row("title", "", title(args, 2 * i)))
            rows.append(row("A", "title", a.turn(args)))
            rows.append(row("B", "other", b.turn(args)))
            rows.append(row("A", "other", a.turn(args)))
            rows.append(row("title", "", title(args, 2 * i + 1)))
            rows.append(row("B", "title", b.turn(args)))
    for kind in ["itself", "title", "other"]:
        r = [x for x in rows if x["after"] == kind and x["session"] != "title"]
        if r:
            med = lambda k: statistics.median(x[k] for x in r if x[k] is not None)
            worst = max(x["ttft"] for x in r)
            rate = [x["rate"] for x in r if x["rate"]]
            print(
                f"after {kind:<7} {len(r):>2} turns: first token median {1000 * med('ttft'):.0f} ms, worst {1000 * worst:.0f} ms; "
                f"new tokens median {statistics.median(x['prompt'] - x['cached'] for x in r):.0f}"
                + (f"; decode median {statistics.median(rate):.1f} tok/s" if rate else "")
            )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
