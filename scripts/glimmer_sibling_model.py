#!/usr/bin/env python3
"""Model of verifying alternative drafts, on the records of examples/glimmer_sibling_ranks.rs.

    python3 scripts/glimmer_sibling_model.py --costs COSTS.json ranks_10000.jsonl ranks_60000.jsonl ranks_100000.jsonl

COSTS.json: {"<depth>": [[rows, ms], ...]}, medians of `glimmer_bench --blocks`.

The model walks every reply round by round; a round starts where the previous one really ended (the records hold a full
draft at every position). A round verifies the anchor, the first `k` drafts and `s` siblings, `1 + k + s <= 16` rows.
A sibling (j, r) is the r-th other choice of the selector at draft j, `j <= k`. It adds one token when the first
rejected draft is j and the target's token is that choice. Time: draft 2.2 ms + sampling 0.2 ms + block(rows).
Both `k` and `s` come from the engine's rule (spec::Policy): maximise expected tokens - rate * block time, with
probabilities calibrated online from what rounds have shown, and `rate` the decayed realised rate of the reply.
Assumed free (all in favour of siblings): the position map in attention, copying K/V of an accepted sibling row, the
drafter's gather, choosing the siblings. Ignored in every arm: the policy's plain-decoding fallback.

Arms: `joint K` = up to K siblings chosen with k; `forced K` = the baseline's k, then the K likeliest siblings;
`joint 4 +x ms` = joint with x ms added to every round that has a sibling; `desc K` = joint, and a hit also gets, at no cost, every further token a walk from the accepted sibling gets right
(an upper bound on siblings with descendants); `free` = baseline plus any of the six other choices at no cost.
"""

import argparse
import collections
import json
import random

ROWS = 15
DRAFT_MS, SAMPLE_MS = 2.2, 0.2
# Sensitivity: extra ms of a round that verifies siblings (K/V copy, gather, map).
OVERHEADS = (0.1, 0.25, 0.5)
KINDS = {"r": "thinking", "t": "text", "a": "tool args", "h": "header"}
PRIOR_W, DECAY = 8.0, 0.97
RATE_DECAY, RATE_W, RATE_ACC = 0.9, 2.0, 3.0


def table(points):
    def at(m):
        if m <= points[0][0]:
            return points[0][1]
        for (a, x), (b, y) in zip(points, points[1:]):
            if m <= b:
                return x + (y - x) * (m - a) / (b - a)
        return points[-1][1]

    return [at(m) for m in range(17)]


class Cal:
    """Calibrated probability of a predicted one: decayed counts per bin, the prediction as prior."""

    def __init__(self):
        self.c = collections.defaultdict(lambda: [0.0, 0.0])

    @staticmethod
    def key(p, r):
        return r, min(int(p**0.5 * 12), 11) if r else min(int(p * 10), 9)

    def p(self, p, r=0):
        ok, n = self.c[self.key(p, r)]
        return (ok + PRIOR_W * p) / (n + PRIOR_W)

    def see(self, p, ok, r=0):
        v = self.c[self.key(p, r)]
        v[0], v[1] = v[0] * DECAY + ok, v[1] * DECAY + 1


def simulate(replies, cost, arm, K, stats=None, overhead=0.0):
    """Per document: {kind: [tokens, ms, rounds]} (a round's time and count shared out over its tokens) and [rounds, tokens]."""
    cal = Cal()
    out = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0, 0.0]))
    rounds = collections.defaultdict(lambda: [0, 0])
    for rep in replies:
        v = cost[str(rep["depth"])]
        anchors, kinds, end = rep["anchors"], rep["kinds"], len(rep["reply"]) - 1
        rate = [RATE_W * (1 + RATE_ACC), RATE_W * (DRAFT_MS + SAMPLE_MS + v[8])]
        i = 0
        while i < end:
            a = anchors[i]
            R = max(rate[0] / rate[1], 1 / v[1])
            conf, q = a["conf"], a["q"]
            main, reach = [], 1.0
            for j in range(ROWS):
                reach *= cal.p(conf[j])
                main.append(reach)
            cum = [0.0]
            for x in main:
                cum.append(cum[-1] + x)
            # Siblings of draft j, needing rows 0..j (k >= j), best first.
            sibs = []
            if K and arm != "free":
                for j in range(ROWS):
                    before = main[j - 1] if j else 1.0
                    for r in range(1, len(q[j])):
                        if q[j][r] > 0:
                            sibs.append((before * cal.p(q[j][r], r), j, r))
                sibs.sort(reverse=True)

            def best(kk, s):
                chosen = [x for x in sibs if x[1] <= kk][:s]
                return chosen, 1 + cum[kk] + sum(x[0] for x in chosen)

            if arm == "forced":
                k = max(range(ROWS + 1), key=lambda kk: 1 + cum[kk] - R * v[kk + 1])
                chosen = best(k, min(K, ROWS - k))[0]
            else:
                top = None
                for kk in range(ROWS + 1):
                    picked = [x for x in sibs if x[1] <= kk][: min(K, ROWS - kk)]
                    gain = 1 + cum[kk]
                    for s in range(len(picked) + 1):
                        if s:
                            gain += picked[s - 1][0]
                        u = gain - R * (v[1 + kk + s] + (overhead if s else 0))
                        if top is None or u > top[0]:
                            top = (u, kk, picked[:s])
                k, chosen = top[1], top[2]
            n, avail, rank = a["n"], a["avail"], a["rank"]
            got = min(n, k) + 1
            hit = n <= k and rank is not None and any(j == n and r == rank for _, j, r in chosen)
            if arm == "free":
                hit = n <= k and rank is not None and 0 < rank < len(q[n])
            if hit:
                got += 1 + (a["cont"] if arm == "desc" else 0)
            got = min(got, end - i)
            ms = DRAFT_MS + SAMPLE_MS + v[1 + k + len(chosen)] + (overhead if chosen else 0)
            if stats is not None and n < avail:
                stats[(rep["depth"], KINDS[kinds[i + 1 + n]])].append((rep["doc"], rank, a["urank"]))
            for j in range(min(k, n + 1, avail)):
                cal.see(conf[j], float(j < n))
            for j in range(min(n, k, avail - 1) + 1):
                for r in range(1, len(q[j])):
                    cal.see(q[j][r], float(j == n and r == rank), r)
            rate = [rate[0] * RATE_DECAY + got, rate[1] * RATE_DECAY + ms]
            for t in range(i + 1, i + got + 1):
                e = out[rep["doc"]][KINDS[kinds[t]]]
                e[0] += 1
                e[1] += ms / got
                e[2] += 1 / got
            c = rounds[rep["doc"]]
            c[0] += 1
            c[1] += got
            i += got
    return out, rounds


def total(per_doc, docs, kind):
    t = ms = 0.0
    for d in docs:
        for k, (a, b, _) in per_doc.get(d, {}).items():
            if kind is None or k == kind:
                t, ms = t + a, ms + b
    return t, ms


def ratio(arm, base, docs, kind):
    (a, b), (c, d) = total(arm, docs, kind), total(base, docs, kind)
    return (a / b) / (c / d) if b and d and c else float("nan")


def ci(f, docs, n=2000):
    rnd = random.Random(1)
    v = sorted(f([rnd.choice(docs) for _ in docs]) for _ in range(n))
    v = [x for x in v if x == x]
    return (v[int(0.025 * len(v))], v[int(0.975 * len(v))]) if v else (float("nan"),) * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--costs", required=True)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    cost = {d: table(p) for d, p in json.load(open(args.costs)).items()}
    replies = [json.loads(l) for f in args.files for l in open(f)]
    depths = sorted({r["depth"] for r in replies})
    kinds = ["thinking", "text", "tool args", None]
    groups = [(d, [r for r in replies if r["depth"] == d]) for d in depths] + [("all", replies)]

    for d, reps in groups:
        docs = sorted({r["doc"] for r in reps})
        stats = collections.defaultdict(list)
        base, br = simulate(reps, cost, "joint", 0, stats)
        print(f"\n## depth {d}: {len(docs)} documents, {len(reps)} replies, {sum(len(r['reply']) for r in reps)} reply tokens")
        for k in kinds:
            t, ms = total(base, docs, k)
            print(f"  baseline {k or 'all':9}: {t:6.0f} tokens in {sum(1 for x in docs if k is None or k in base.get(x, {})):3} docs, {1000 * t / ms if ms else 0:.1f} tok/s")
        print(f"  baseline tokens/round {sum(x[1] for x in br.values()) / sum(x[0] for x in br.values()):.2f}")

        print("  first rejected position under the baseline's rounds: rank of the target's token (selector order)")
        print("  | kind | rounds | 2nd | 3rd | 4th | 5th-7th | 8th-16th | missing | among 16 [95%] | 2nd by unary |")
        for k in ["thinking", "text", "tool args", "header", None]:
            if d == "all":
                rows = [x for (dd, kk), v in stats.items() if k is None or kk == k for x in v]
            else:
                rows = [x for (dd, kk), v in stats.items() if (k is None or kk == k) for x in v]
            if not rows:
                continue
            n = len(rows)
            share = lambda lo, hi: sum(lo <= r <= hi for _, r, _ in rows) / n
            by = collections.defaultdict(lambda: [0, 0])
            for doc, r, _ in rows:
                by[doc][0] += r < 16
                by[doc][1] += 1
            lo, hi = ci(lambda s: sum(by[x][0] for x in s) / max(1, sum(by[x][1] for x in s)), sorted(by), args.boot)
            print(
                f"  | {k or 'all'} | {n} | {share(1, 1):.3f} | {share(2, 2):.3f} | {share(3, 3):.3f} | {share(4, 6):.3f} | "
                f"{share(7, 15):.3f} | {share(16, 16):.3f} | {share(0, 15):.3f} [{lo:.3f}, {hi:.3f}] | "
                f"{sum(u == 1 for _, _, u in rows) / n:.3f} |"
            )

        print("  tok/s against the baseline, percent [95% over documents]; added tokens/round")
        print("  | arm | thinking | text | tool args | all | tok/round |")
        arms = [("joint", K, 0) for K in range(1, 7)] + [("forced", K, 0) for K in range(1, 7)]
        arms += [("joint", 4, o) for o in OVERHEADS] + [("desc", K, 0) for K in (1, 2, 4, 6)] + [("free", 1, 0)]
        for arm, K, ov in arms:
            x, xr = simulate(reps, cost, arm, K, overhead=ov)
            cells = []
            for k in kinds:
                lo, hi = ci(lambda s: ratio(x, base, s, k), docs, args.boot)
                cells.append(f"{100 * (ratio(x, base, docs, k) - 1):+.1f} [{100 * (lo - 1):+.1f}, {100 * (hi - 1):+.1f}]")
            tr = sum(v[1] for v in xr.values()) / sum(v[0] for v in xr.values())
            print(f"  | {arm} {K if arm != 'free' else ''}{f' +{ov} ms' if ov else ''} | " + " | ".join(cells) + f" | {tr:.2f} |")


if __name__ == "__main__":
    main()
