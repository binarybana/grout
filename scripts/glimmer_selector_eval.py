#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch>=2.8", "numpy", "safetensors"]
# ///
"""Held-out gain of a fine-tuned candidate selector, with the round model of scripts/glimmer_sibling_model.py.

    gpu-run -m "selector eval" -M 10 -- uv run scripts/glimmer_selector_eval.py --dumps DIR.. --split test \\
        --records ranks_10000.jsonl .. --costs costs.json --selector DIR/all-mid.pt

The released and the trained selector walk the same dumped candidates (the drafter's layers are the same). The
released walk must reproduce the engine's records (--records, from examples/glimmer_sibling_ranks.rs): that is
checked first. Trained matrices are rounded to BF16 and then f16, as a checkpoint would be loaded. Both walks are
then run through the model's rounds, without siblings and with up to 4, and compared per kind with a bootstrap over
sessions: accepted tokens per round and tok/s.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glimmer_sibling_model as sim  # noqa: E402
from glimmer_selector_data import NAMES, ROWS, TOPK, replies, scores, shipped  # noqa: E402

DEV = os.environ.get("SELECTOR_DEVICE", "cuda")
QS = 7


@torch.no_grad()
def walk(sel, rep, anchors_data):
    """The records of every anchor of a reply under `sel`, as `record()` of glimmer_sibling_ranks writes them."""
    w, a, b = sel
    u, unary, cand = anchors_data
    prev_t, truth_t, _ = rep.tokens()
    n_a = rep.n
    anchor = torch.from_numpy(rep.reply[:n_a]).to(DEV)
    truth = torch.from_numpy(truth_t).to(DEV)
    g = [u[:, j].to(DEV).float() @ w.T for j in range(ROWS)]

    def row(j, prev):
        return unary[:, j] + torch.einsum("mr,mcr->mc", a[prev] * g[j], b[cand[:, j]])

    pick = torch.empty((n_a, ROWS), dtype=torch.long, device=DEV)
    conf = torch.empty((n_a, ROWS), device=DEV)
    q = torch.empty((n_a, ROWS, QS), device=DEV)
    prev = anchor
    for j in range(ROWS):
        s = row(j, prev)
        best = s.argmax(1, keepdim=True)
        p = s.softmax(-1)
        conf[:, j] = p.gather(1, best)[:, 0]
        q[:, j] = p.topk(QS).values
        prev = cand[:, j].gather(1, best)[:, 0]
        pick[:, j] = prev
    avail = torch.from_numpy(np.minimum(len(rep.reply) - 1 - np.arange(n_a), ROWS)).to(DEV)
    good = (pick == truth) & (torch.arange(ROWS, device=DEV) < avail[:, None])
    n = good.long().cumprod(1).sum(1)
    # The rank of the truth at the first rejection, and how far a walk restarted from it gets.
    rank = torch.full((n_a,), -1, dtype=torch.long, device=DEV)
    urank = rank.clone()
    cont = torch.zeros(n_a, dtype=torch.long, device=DEV)
    prev = anchor.clone()
    alive = torch.zeros(n_a, dtype=torch.bool, device=DEV)
    for j in range(ROWS):
        first = (n == j) & (j < avail)
        before = anchor if j == 0 else pick[:, j - 1]
        s = row(j, before)
        order = s.argsort(dim=1, descending=True, stable=True)
        ranked = cand[:, j].gather(1, order) == truth[:, j, None]
        unr = cand[:, j] == truth[:, j, None]
        pos = lambda m: torch.where(m.any(1), m.long().argmax(1), torch.full_like(n, TOPK))
        rank = torch.where(first, pos(ranked), rank)
        urank = torch.where(first, pos(unr), urank)
        # A walk from the truth at row `n`: rows n + 1.. after it.
        follow = row(j, prev).argmax(1, keepdim=True)
        chosen = cand[:, j].gather(1, follow)[:, 0]
        ok = alive & (chosen == truth[:, j]) & (j < avail)
        cont += ok.long()
        alive = ok | first
        prev = torch.where(first, truth[:, j], chosen)
    n, avail, rank, urank, cont, conf, q = (x.cpu().numpy() for x in (n, avail, rank, urank, cont, conf, q))
    conf, q = np.round(conf.astype(np.float64), 5), np.round(q.astype(np.float64), 5)
    anchors = [
        {"n": int(n[i]), "avail": int(avail[i]), "rank": None if rank[i] < 0 else int(rank[i]),
         "urank": None if urank[i] < 0 else int(urank[i]), "cont": int(cont[i]), "conf": conf[i].tolist(), "q": q[i].tolist()}
        for i in range(n_a)
    ]
    return anchors


def reproduce(ours, records):
    """The released walk against the engine's records: how many anchors and confidences agree."""
    total = same = 0
    conf_err = []
    for rep, rec in zip(ours, records):
        for x, y in zip(rep["anchors"], rec["anchors"], strict=True):
            total += 1
            same += all(x[k] == y[k] for k in ("n", "avail", "rank", "urank", "cont"))
            conf_err.append(np.abs(np.array(x["conf"]) - np.array(y["conf"])).max())
    e = np.array(conf_err)
    print(f"released walk against the engine's records: {same} of {total} anchors with equal n / rank / cont; "
          f"confidence differs by at most {e.max():.5f} (99.9th percentile {np.quantile(e, 0.999):.5f})")


def stat(per_doc, docs, kind, what):
    t = ms = r = 0.0
    for d in docs:
        for k, (a, b, c) in per_doc.get(d, {}).items():
            if kind is None or k == kind:
                t, ms, r = t + a, ms + b, r + c
    if what == "tok/s":
        return 1000 * t / ms if ms else float("nan")
    return t / r if r else float("nan")


def compare(name, base, new, docs, boot):
    print(f"\n### {name}")
    print("| kind | sessions | tok/round | change % [95%] | tok/s | change % [95%] |")
    print("|---|--:|---|---|---|---|")
    for kind in ["thinking", "text", "tool args", None]:
        cells = [kind or "all", str(sum(1 for d in docs if kind is None or kind in base.get(d, {})))]
        for what in ("tok/round", "tok/s"):
            x, y = stat(base, docs, kind, what), stat(new, docs, kind, what)
            lo, hi = sim.ci(lambda s: stat(new, s, kind, what) / stat(base, s, kind, what), docs, boot)
            cells += [f"{x:.2f} -> {y:.2f}", f"{100 * (y / x - 1):+.1f} [{100 * (lo - 1):+.1f}, {100 * (hi - 1):+.1f}]"]
        print("| " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assistant", default="../hf_models/muse_glimmer_1_5_nvfp4_assistant")
    ap.add_argument("--dumps", nargs="+", required=True)
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--costs", required=True)
    ap.add_argument("--selector", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    sh = [shipped(args.assistant)[n].to(DEV) for n in NAMES]
    ck = torch.load(args.selector, weights_only=True)
    new = [ck[n].to(torch.bfloat16).to(torch.float16).float().to(DEV) for n in NAMES]
    records = {}
    for f in args.records:
        for line in open(f):
            r = json.loads(line)
            records[(r["depth"], r["doc"], r["turn"])] = r
    reps = replies(args.dumps, {args.split})
    base_reps, new_reps, recs = [], [], []
    for rep in reps:
        u, un, cand = rep.arrays()
        data = (torch.from_numpy(np.array(u)), torch.from_numpy(np.array(un)).to(DEV),
                torch.from_numpy(np.array(cand).astype(np.int64)).to(DEV))
        rec = records[(rep.depth, rep.doc, rep.turn)]
        assert rec["reply"] == rep.reply.tolist()
        head = {k: rec[k] for k in ("doc", "depth", "reply", "kinds")}
        base_reps.append(dict(head, anchors=walk(sh, rep, data)))
        new_reps.append(dict(head, anchors=walk(new, rep, data)))
        recs.append(rec)
    missing = [k for k in records if split_has(k, args.split) and not any((r.depth, r.doc, r.turn) == k for r in reps)]
    assert not missing, f"{len(missing)} replies of the {args.split} sessions are not dumped"
    reproduce(base_reps, recs)
    cost = {d: sim.table(p) for d, p in json.load(open(args.costs)).items()}
    docs = sorted({r["doc"] for r in recs})
    print(f"{args.split}: {len(docs)} sessions, {len(recs)} replies, {sum(len(r['reply']) for r in recs)} reply tokens")
    runs = {}
    for label, reps_ in (("engine", recs), ("released", base_reps), ("trained", new_reps)):
        for K in (0, 4):
            runs[label, K] = sim.simulate(reps_, cost, "joint", K)[0]
    for K in (0, 4):
        print(f"model on the engine's records, K = {K}: {stat(runs['engine', K], docs, None, 'tok/round'):.3f} tok/round, "
              f"on the released walk: {stat(runs['released', K], docs, None, 'tok/round'):.3f}")
    compare("trained against released, no siblings (the server today)", runs["released", 0], runs["trained", 0], docs, args.boot)
    compare("trained against released, both with up to 4 siblings", runs["released", 4], runs["trained", 4], docs, args.boot)
    compare("siblings with the released selector", runs["released", 0], runs["released", 4], docs, args.boot)
    compare("siblings and the trained selector against neither", runs["released", 0], runs["trained", 4], docs, args.boot)
    for depth in sorted({r["depth"] for r in recs}):
        pick = lambda rr: [r for r in rr if r["depth"] == depth]
        b, n = sim.simulate(pick(base_reps), cost, "joint", 0)[0], sim.simulate(pick(new_reps), cost, "joint", 0)[0]
        compare(f"depth {depth}, no siblings", b, n, sorted({r["doc"] for r in pick(recs)}), args.boot)


def split_has(key, split):
    from glimmer_selector_data import split_of

    return split_of(key[1]) == split


if __name__ == "__main__":
    main()
