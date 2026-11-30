#!/usr/bin/env python3
"""Per (visit, KV head) sparsity profile of an `inkling_attn_dump` dump:
blocks needed (exact block masses, union over the 3 query heads) so the
missed far mass is below eps, and output error of Quest / oracle top-B."""
import numpy as np, os, sys
SCALE = 1 / np.sqrt(128); BLK = 64; G = 3; L = 32
d = sys.argv[1]
rows = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,21,42,63").split(",")]
meta = [l.split() for l in open(os.path.join(d, "meta.txt"))]
tot = {}
for m in meta:
    ci, pos0 = int(m[1]), int(m[3])
    f = lambda x: np.load(os.path.join(d, f"{x}_{ci}.npy"), mmap_mode="r")
    q, k, ks, v, vs, sink, relb = f("q"), f("k"), f("ks"), f("v"), f("vs"), f("sink"), f("rel")
    for kvh in range(8):
        N = k.shape[1]
        K = (np.asarray(k[kvh]).astype(np.float32).reshape(-1, 2, 64) * np.asarray(ks[kvh]).astype(np.float32)[:, :, None]).reshape(-1, 128)
        V = (np.asarray(v[kvh]).astype(np.float32).reshape(-1, 2, 64) * np.asarray(vs[kvh]).astype(np.float32)[:, :, None]).reshape(-1, 128)
        nb = N // BLK
        Kb = K[: nb * BLK].reshape(nb, BLK, 128)
        kmax = Kb.max(1); kmin = Kb.min(1)
        need = {e: [] for e in (1e-2, 1e-3)}
        errs = {}
        for t in rows:
            pos = pos0 + t; n = pos + 1
            hs = [kvh * G + i for i in range(G)]
            Q = q[t, hs].astype(np.float32)
            S = (Q @ K[:n].T) * SCALE
            d0 = max(0, n - 1024)
            S[:, d0:n] += relb[t, hs][:, pos - np.arange(d0, n)]
            sk = sink[t, hs]
            M = np.maximum(S.max(1), sk)
            E = np.exp(S - M[:, None]); es = np.exp(sk - M)
            Z = E.sum(1) + es
            O = (E @ V[:n]) / Z[:, None]; on = np.linalg.norm(O, axis=1)
            te = pos // BLK + 1; fe = te - L
            bm = E[:, : fe * BLK].reshape(G, fe, BLK).sum(2) / Z[:, None]
            fm = bm.sum(1)
            order = np.argsort(-bm.max(0))
            cum = np.cumsum(bm[:, order], 1)
            for e in need:
                ok = (fm[:, None] - cum < e).all(0)
                need[e].append(0 if fm.max() < e else (int(np.argmax(ok)) + 1 if ok.any() else fe))
            qb = np.maximum(Q[:, None] * kmax[None, :fe], Q[:, None] * kmin[None, :fe]).sum(2).max(0)
            for name, sc in (("quest", qb), ("oracle", bm.max(0))):
                od = np.argsort(-sc)
                for B in (64, 256):
                    mask = np.zeros(n, bool); mask[fe * BLK:] = True
                    for b in od[:B]:
                        mask[b * BLK:(b + 1) * BLK] = True
                    Es = E[:, mask]
                    Os = (Es @ V[:n][mask]) / (Es.sum(1) + es)[:, None]
                    errs.setdefault((name, B), []).append(np.linalg.norm(Os - O, axis=1) / on)
        nbf = nb - L
        line = f"ci{ci:2d} kvh{kvh} need1e-2 {np.mean(need[1e-2])/nbf:5.2f} need1e-3 {np.mean(need[1e-3])/nbf:5.2f}"
        for key, vv in errs.items():
            vv = np.concatenate(vv)
            line += f"  {key[0]}{key[1]} {vv.mean():.1e}/{vv.max():.1e}"
            tot.setdefault(key, []).append(vv)
        for e in need:
            tot.setdefault(("need", e), []).append(np.mean(need[e]) / nbf)
        print(line, flush=True)
for key, vv in tot.items():
    print(key, np.mean(np.concatenate([np.atleast_1d(x) for x in vv])))
