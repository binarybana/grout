#!/usr/bin/env python3
"""Importance-adaptive precision with the exact-tile set taken from the
previous decode step (single pass) vs the current step (two passes)."""
import numpy as np, os, sys
SCALE = 1 / np.sqrt(128); G = 3; BLK = 64; L = 32
d = sys.argv[1]; taus = [1e-3, 1e-4]
rows = range(int(sys.argv[2]) if len(sys.argv) > 2 else 40, 64)
meta = [l.split() for l in open(os.path.join(d, "meta.txt"))]
def deq(c, s): return (c.reshape(-1, 2, 64) * s.astype(np.float32)[:, :, None]).reshape(-1, 128)
res = {}
for m in meta:
    ci, pos0 = int(m[1]), int(m[3])
    f = lambda x: np.load(os.path.join(d, f"{x}_{ci}.npy"), mmap_mode="r")
    q, k, ks, v, vs, sink, relb = f("q"), f("k"), f("ks"), f("v"), f("vs"), f("sink"), f("rel")
    for kvh in range(8):
        kc = np.asarray(k[kvh]).astype(np.int32); vc = np.asarray(v[kvh]).astype(np.int32)
        K = deq(kc.astype(np.float32), ks[kvh]); V = deq(vc.astype(np.float32), vs[kvh])
        Kh = deq(((kc >> 4) * 16 + 8).astype(np.float32), ks[kvh]); Vh = deq(((vc >> 4) * 16 + 8).astype(np.float32), vs[kvh])
        prev = {}
        for t in rows:
            pos = pos0 + t; n = pos + 1; hs = [kvh * G + i for i in range(G)]
            Q = q[t, hs].astype(np.float32); d0 = max(0, n - 1024); rb = relb[t, hs][:, pos - np.arange(d0, n)]
            sk = sink[t, hs]
            S = (Q @ K[:n].T) * SCALE; S[:, d0:n] += rb
            Sh = (Q @ Kh[:n].T) * SCALE; Sh[:, d0:n] += rb
            M = np.maximum(S.max(1), sk); E = np.exp(S - M[:, None]); es = np.exp(sk - M)
            O = (E @ V[:n]) / (E.sum(1) + es)[:, None]; on = np.linalg.norm(O, axis=1)
            te = pos // BLK + 1; fe = te - L
            Eh = np.exp(Sh - M[:, None]); Zh = Eh.sum(1) + es
            imp = (Eh[:, :fe * BLK].reshape(G, fe, BLK).max(2) / Zh[:, None]).max(0)
            for tau in taus:
                cur = imp >= tau
                for name, sel in (("now", cur), ("prev", prev.get(tau)), ("prev+nb", None if prev.get(tau) is None else prev[tau] | np.roll(prev[tau], 1))):
                    if sel is None:
                        continue
                    sel = np.concatenate([sel[:fe], np.zeros(max(0, fe - len(sel)), bool)])
                    hi = np.ones(n, bool); hi[:fe * BLK] = np.repeat(sel, BLK)
                    Ex = np.where(hi[None], E, Eh); Vx = np.where(hi[:, None], V[:n], Vh[:n])
                    Ox = (Ex @ Vx) / (Ex.sum(1) + es)[:, None]
                    r = res.setdefault((tau, name), [[], []])
                    r[0].append(np.linalg.norm(Ox - O, axis=1) / on); r[1].append(sel.mean())
                prev[tau] = cur
    print(f"ci {ci}: " + "  ".join(f"{t:.0e}/{nm} err {np.concatenate(r[0]).mean():.2e} p99 {np.quantile(np.concatenate(r[0]),0.99):.1e} hi {np.mean(r[1]):.3f}" for (t, nm), r in sorted(res.items())), flush=True)
