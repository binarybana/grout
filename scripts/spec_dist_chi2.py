#!/usr/bin/env python3
"""Two-sample chi-square tests for `examples/inkling_spec_dist.rs` output.

For each position k (1-based) and for the joint first-3 tokens: a 2 x (K+1)
contingency table of plain vs speculative draws over the K most common
values (each with an expected count >= 5 in both rows) plus a tail bucket.
Prints chi-square, dof and the p-value. Usage: spec_dist_chi2.py FILE...
"""
import math
import sys
from collections import Counter


def chi2_sf(x, k):
    """Upper tail of chi-square with k dof (regularized gamma Q)."""
    a, x = k / 2.0, x / 2.0
    if x <= 0:
        return 1.0
    if x < a + 1:
        s, term, n = 0.0, 1.0 / a, 0
        while abs(term) > 1e-15 * abs(s) or n == 0:
            s += term
            n += 1
            term *= x / (a + n)
        return 1.0 - s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    # Continued fraction (Lentz).
    b, c, d = x + 1 - a, 1e300, 1 / (x + 1 - a)
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def test(a, b, max_k=12):
    ca, cb = Counter(a), Counter(b)
    na, nb = len(a), len(b)
    tot = ca + cb
    keys = []
    for v, c in tot.most_common():
        if len(keys) >= max_k:
            break
        if c * min(na, nb) / (na + nb) >= 5:
            keys.append(v)
    rows = []
    for c, n in ((ca, na), (cb, nb)):
        r = [c[k] for k in keys]
        r.append(n - sum(r))
        rows.append(r)
    cols = [rows[0][j] + rows[1][j] for j in range(len(keys) + 1)]
    if len(cols) > 1 and cols[-1] * min(na, nb) / (na + nb) < 5:  # tail too thin: fold it in
        for r in rows:
            t = r.pop()
            r[-1] += t
        t = cols.pop()
        cols[-1] += t
    n = na + nb
    x2 = 0.0
    for r, m in zip(rows, (na, nb)):
        for j, o in enumerate(r):
            e = m * cols[j] / n
            if e > 0:
                x2 += (o - e) ** 2 / e
    dof = len(cols) - 1
    return x2, dof, (chi2_sf(x2, dof) if dof > 0 else 1.0), rows


def main():
    ps = []
    for path in sys.argv[1:]:
        plain, spec = [], []
        lines = [l.split() for l in open(path)]
        width = max(len(f) for f in lines)
        for f in lines:
            if len(f) < width:  # a partial last line of a running test
                continue
            (spec if f[0] == "spec" else plain).append(f[2:])
        if not plain:
            continue
        ntok = len(plain[0])
        print(f"{path}: {len(plain)} plain, {len(spec)} spec draws")
        for k in range(ntok):
            x2, dof, p, rows = test([t[k] for t in plain], [t[k] for t in spec])
            print(f"  pos {k + 1}: chi2 {x2:6.1f} dof {dof:2d} p {p:.3f}  top plain/spec {rows[0][:3]} / {rows[1][:3]}")
            if dof > 0:
                ps.append((p, path, k + 1))
        x2, dof, p, _ = test([" ".join(t[:3]) for t in plain], [" ".join(t[:3]) for t in spec])
        print(f"  joint 1-3: chi2 {x2:6.1f} dof {dof:2d} p {p:.3f}")
    if len(sys.argv) > 2 and ps:
        # Several files (a prompt set): the per-position tests pooled. Under
        # the null about n * a fall below a; Bonferroni bounds the minimum.
        n = len(ps)
        lo = min(ps)
        below = {a: sum(p < a for p, _, _ in ps) for a in (0.05, 0.01, 0.001)}
        print(
            f"pooled: {n} tests, p<0.05 {below[0.05]} (expect {0.05 * n:.1f}), p<0.01 {below[0.01]} "
            f"(expect {0.01 * n:.1f}), p<0.001 {below[0.001]}; min p {lo[0]:.2e} ({lo[1]} pos {lo[2]}), "
            f"Bonferroni {min(1.0, lo[0] * n):.3f}"
        )


if __name__ == "__main__":
    main()
