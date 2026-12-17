#!/usr/bin/env python3
"""KL between two `nemo_kld --json` runs (grout vs grout, e.g. f16 vs FP8 attention).

Usage: nemo_kld_compare.py A.json B.json
Prints mean / max KL(A || B), max |dp|, top-1 agreement over the questions both
runs scored, and the worst reads. Also prints each run's own summary vs its ref.
"""
import json
import math
import sys


def kl(p, q):
    return sum(pi * (math.log(max(pi, 1e-30)) - math.log(max(qi, 1e-30))) for pi, qi in zip(p, q) if pi > 0)


def main():
    a, b = (json.load(open(f)) for f in sys.argv[1:3])
    for name, r in (("A", a), ("B", b)):
        print(f"{name}: mode {r['mode']} attn {r.get('attn', 'f16')} vs ref: mean KL {r['mean_kl']:.4e} max {r['max_kl']:.3e} top-1 {r['top1']}/{r['questions']}")
    bi = {(r["case"], r["read"]): r for r in b["reads"]}
    kls, rows, dp, agree = [], [], 0.0, 0
    for ra in a["reads"]:
        rb = bi.get((ra["case"], ra["read"]))
        if rb is None:
            continue
        for qi, (p, q) in enumerate(zip(ra["probs"], rb["probs"])):
            k = kl(p, q)
            kls.append(k)
            dp = max(dp, max(abs(x - y) for x, y in zip(p, q)))
            agree += max(range(len(p)), key=p.__getitem__) == max(range(len(q)), key=q.__getitem__)
            rows.append((k, ra["case"], ra["read"], qi, ra["tokens"]))
    n = len(kls)
    print(f"KL(A||B) over {n} questions: mean {sum(kls) / n:.4e} max {max(kls):.3e} max|dp| {dp:.3e} top-1 {agree}/{n}")
    rows.sort(reverse=True)
    for k, c, r, q, t in rows[:8]:
        print(f"  {k:.3e}  {c} r{r} q{q} T={t}")


if __name__ == "__main__":
    main()
