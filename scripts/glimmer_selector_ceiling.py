#!/usr/bin/env python3
"""How much any deterministic drafter could gain: the target's most likely token against the sampled reply.

    python3 scripts/glimmer_selector_ceiling.py --greedy DIR --records ranks_10000.jsonl ..

`glimmer_selector_dump --greedy` writes the target's argmax at every reply position. A deterministic drafter's best
proposal is that token, so the share of reply tokens equal to it bounds what one drafted position can be accepted.
"""

import argparse
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glimmer_sibling_model as sim  # noqa: E402

ROWS = 15
KINDS = {"r": "thinking", "t": "text", "a": "tool args", "h": "header"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--greedy", required=True)
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--costs", help="also run the round model with every draft replaced by the argmax")
    args = ap.parse_args()
    records = {}
    for f in args.records:
        for line in open(f):
            r = json.loads(line)
            records[(r["depth"], r["doc"], r["turn"])] = r
    # per (doc, kind): [first-row hits of the drafter, of the argmax, rows, run of the drafter, of the argmax,
    # first rejections, those where the sampled token was the argmax]
    by = {}
    released, oracle = [], []
    for path in glob.glob(os.path.join(args.greedy, "*.greedy.json")):
        g = json.load(open(path))
        rec = records[(g["depth"], g["doc"], g["turn"])]
        assert rec["reply"] == g["reply"]
        same = [a == b for a, b in zip(g["reply"], g["top"], strict=True)]
        released.append(rec)
        perfect = []
        for i, a in enumerate(rec["anchors"]):
            run = 0
            while run < a["avail"] and same[i + 1 + run]:
                run += 1
            # The drafter's confidences stay: the model calibrates them against what its rounds see.
            perfect.append(dict(a, n=run))
        oracle.append(dict(rec, anchors=perfect))
        for i, a in enumerate(rec["anchors"]):
            e = by.setdefault((g["doc"], KINDS[g["kinds"][i + 1]]), [0] * 7)
            run = 0
            while run < a["avail"] and same[i + 1 + run]:
                run += 1
            e[0] += a["n"] >= 1
            e[1] += same[i + 1]
            e[2] += 1
            e[3] += a["n"]
            e[4] += run
            if a["n"] < a["avail"]:
                e[5] += 1
                e[6] += same[i + 1 + a["n"]]
    docs = sorted({d for d, _ in by})
    print(f"{len(docs)} sessions")
    print("| kind | positions | first draft right | argmax = sampled (bound) | correct run, mean: drafter | argmax | "
          "rejections where the sampled token was the argmax [95% over sessions] |")
    print("|---|--:|--:|--:|--:|--:|--:|")
    for kind in ["thinking", "text", "tool args", None]:
        sums = {d: [sum(v[j] for (dd, k), v in by.items() if dd == d and (kind is None or k == kind)) for j in range(7)] for d in docs}
        t = [sum(s[j] for s in sums.values()) for j in range(7)]
        rnd = random.Random(1)
        boot = []
        for _ in range(2000):
            pick = [sums[rnd.choice(docs)] for _ in docs]
            boot.append(sum(s[6] for s in pick) / max(1, sum(s[5] for s in pick)))
        boot.sort()
        print(f"| {kind or 'all'} | {t[2]} | {t[0] / t[2]:.3f} | {t[1] / t[2]:.3f} | {t[3] / t[2]:.2f} | {t[4] / t[2]:.2f} | "
              f"{t[6] / t[5]:.3f} [{boot[50]:.3f}, {boot[1949]:.3f}] |")
    if args.costs:
        cost = {d: sim.table(p) for d, p in json.load(open(args.costs)).items()}
        order = lambda r: (r["depth"], r["doc"], r["turn"])
        base, br = sim.simulate(sorted(released, key=order), cost, "joint", 0)
        best, xr = sim.simulate(sorted(oracle, key=order), cost, "joint", 0)
        rounds = lambda r: sum(v[1] for v in r.values()) / sum(v[0] for v in r.values())
        print(f"round model, argmax drafts against the released drafter: {rounds(br):.2f} -> {rounds(xr):.2f} tokens/round")
        for kind in ["thinking", "text", "tool args", None]:
            print(f"  tok/s {kind or 'all'}: {100 * (sim.ratio(best, base, docs, kind) - 1):+.1f}%")


if __name__ == "__main__":
    main()
