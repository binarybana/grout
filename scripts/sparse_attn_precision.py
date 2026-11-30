#!/usr/bin/env python3
"""Importance-adaptive precision emulation on an `inkling_attn_dump` dump:
low-weight 64-key blocks use only the high nibble of the int8 K / V codes
(16 * hi + 8), high-weight blocks the full codes. Error vs the int8 output."""
import numpy as np, os, sys
SCALE = 1 / np.sqrt(128); BLK = 64; G = 3
d = sys.argv[1]
rows = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,32,63").split(",")]
taus = [1e-2, 1e-3, 1e-4, 1e-5, 0.0]
meta = [l.split() for l in open(os.path.join(d, "meta.txt"))]
res = {}
def deq(c, s):
    return (c.reshape(-1, 2, 64) * s.astype(np.float32)[:, :, None]).reshape(-1, 128)
for m in meta:
    ci, pos0 = int(m[1]), int(m[3])
    f = lambda x: np.load(os.path.join(d, f"{x}_{ci}.npy"), mmap_mode="r")
    q, k, ks, v, vs, sink, relb = f("q"), f("k"), f("ks"), f("v"), f("vs"), f("sink"), f("rel")
    for kvh in range(8):
        kc = np.asarray(k[kvh]).astype(np.int32); vc = np.asarray(v[kvh]).astype(np.int32)
        K = deq(kc.astype(np.float32), ks[kvh]); V = deq(vc.astype(np.float32), vs[kvh])
        Kh = deq(((kc >> 4) * 16 + 8).astype(np.float32), ks[kvh]); Vh = deq(((vc >> 4) * 16 + 8).astype(np.float32), vs[kvh])
        for t in rows:
            pos = pos0 + t; n = pos + 1
            hs = [kvh * G + i for i in range(G)]
            Q = q[t, hs].astype(np.float32)
            d0 = max(0, n - 1024); rb = relb[t, hs][:, pos - np.arange(d0, n)]
            def att(Kx):
                S = (Q @ Kx[:n].T) * SCALE; S[:, d0:n] += rb; return S
            S = att(K); Sh = att(Kh)
            sk = sink[t, hs]
            M = np.maximum(S.max(1), sk)
            E = np.exp(S - M[:, None]); es = np.exp(sk - M)
            O = (E @ V[:n]) / (E.sum(1) + es)[:, None]; on = np.linalg.norm(O, axis=1)
            # approximate weights from the high nibbles
            Mh = np.maximum(Sh.max(1), sk); Eh = np.exp(Sh - Mh[:, None]); Zh = Eh.sum(1) + np.exp(sk - Mh)
            nb = n // BLK  # last partial block always high
            bmax = (Eh[:, :nb * BLK].reshape(G, nb, BLK).max(2) / Zh[:, None]).max(0)
            for tau in taus:
                hi = np.ones(n, bool)
                hi[:nb * BLK] = np.repeat(bmax >= tau, BLK)
                hi[max(0, n - 2048):] = True  # local blocks exact
                Ex = np.where(hi[None], E, np.exp(Sh - M[:, None]))
                Vx = np.where(hi[:, None], V[:n], Vh[:n])
                Ox = (Ex @ Vx) / (Ex.sum(1) + es)[:, None]
                r = res.setdefault(tau, [[], []])
                r[0].append(np.linalg.norm(Ox - O, axis=1) / on); r[1].append(hi.mean())
    print(f"ci {ci}: " + "  ".join(f"tau {t:.0e} err {np.concatenate(r[0]).mean():.2e} hi {np.mean(r[1]):.3f}" for t, r in res.items()), flush=True)
