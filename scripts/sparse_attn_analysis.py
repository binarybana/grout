#!/usr/bin/env python3
"""Offline analysis of block-sparse global attention for Inkling.

Reads a dump from `examples/inkling_attn_dump.rs` and, per global visit,
compares block selections against dense attention: missed attention mass and
the relative L2 error of the attention output (before the output gate).

python3 scripts/sparse_attn_analysis.py target/attn_dump/wt128k [--rows 0:64:4]
"""
import argparse
import os
import re
import numpy as np

SCALE = 1.0 / np.sqrt(128.0)
BLK = 64
GROUP = 3


def load(d, ci):
    f = lambda n: np.load(os.path.join(d, f"{n}_{ci}.npy"), mmap_mode="r")
    return {n: f(n) for n in ["q", "sink", "rel", "k", "ks", "v", "vs"]}


def deq(codes, scales):
    # codes [N, 128] i8, scales [N, 2] f16
    x = codes.astype(np.float32).reshape(-1, 2, 64)
    return (x * scales.astype(np.float32)[:, :, None]).reshape(-1, 128)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--rows", default="0:64:8")
    ap.add_argument("--budgets", default="64,128,256,512")
    ap.add_argument("--local", type=int, default=32)
    ap.add_argument("--visits", default="")
    a = ap.parse_args()
    meta = [l.split() for l in open(os.path.join(a.dir, "meta.txt"))]
    visits = [(int(m[1]), int(m[3])) for m in meta]
    if a.visits:
        keep = {int(x) for x in a.visits.split(",")}
        visits = [v for v in visits if v[0] in keep]
    r0, r1, rs = (int(x) for x in a.rows.split(":"))
    rows = list(range(r0, r1, rs))
    budgets = [int(b) for b in a.budgets.split(",")]
    L = a.local

    agg = {}

    def add(key, val):
        agg.setdefault(key, []).append(val)

    for ci, pos0 in visits:
        D = load(a.dir, ci)
        N = D["k"].shape[1]
        for kvh in range(8):
            K = deq(np.asarray(D["k"][kvh]), np.asarray(D["ks"][kvh]))
            V = deq(np.asarray(D["v"][kvh]), np.asarray(D["vs"][kvh]))
            nb_all = N // BLK
            Kb = K[: nb_all * BLK].reshape(nb_all, BLK, 128)
            kmax = Kb.max(1).astype(np.float16).astype(np.float32)
            kmin = Kb.min(1).astype(np.float16).astype(np.float32)
            kmean = Kb.mean(1)
            Vb = V[: nb_all * BLK].reshape(nb_all, BLK, 128)
            vmean = Vb.mean(1)
            for t in rows:
                pos = pos0 + t
                n = pos + 1
                heads = [kvh * GROUP + i for i in range(GROUP)]
                Q = D["q"][t, heads].astype(np.float32)  # [3, 128]
                S = (Q @ K[:n].T) * SCALE  # [3, n]
                rel = D["rel"][t, heads]  # [3, 1024]
                d0 = max(0, n - 1024)
                dd = pos - np.arange(d0, n)
                S[:, d0:n] += rel[:, dd]
                sink = D["sink"][t, heads].astype(np.float32)
                M = np.maximum(S.max(1), sink)
                E = np.exp(S - M[:, None])
                es = np.exp(sink - M)
                Z = E.sum(1) + es
                O = (E @ V[:n]) / Z[:, None]
                on = np.linalg.norm(O, axis=1)
                tile_end = pos // BLK + 1
                nloc = min(L, tile_end)
                far_end = tile_end - nloc  # far blocks [0, far_end)
                # block masses (fraction of Z) of far blocks
                Ef = E[:, : far_end * BLK].reshape(GROUP, far_end, BLK)
                bm = Ef.sum(2) / Z[:, None]  # [3, far_end]
                far_mass = bm.sum(1)
                add("far_mass", far_mass)
                add("sink_mass", es / Z)
                if far_end <= 0:
                    continue
                # quest bound (GQA max over heads)
                qb = np.maximum(Q[:, None, :] * kmax[None, :far_end], Q[:, None, :] * kmin[None, :far_end]).sum(2)
                cent = Q @ kmean[:far_end].T
                sel_scores = {
                    "quest_gqa": qb.max(0),
                    "quest_sum_exp": np.log(np.exp((qb - qb.max(1, keepdims=True)) * SCALE).sum(0)),
                    "centroid": cent.max(0),
                    "oracle": bm.max(0),
                    "oracle_sum": bm.sum(0),
                }
                for name, sc in sel_scores.items():
                    order = np.argsort(-sc)
                    for B in budgets:
                        sel = order[:B]
                        miss = far_mass - bm[:, sel].sum(1)
                        mask = np.zeros(n, bool)
                        mask[far_end * BLK :] = True
                        for b in sel:
                            mask[b * BLK : (b + 1) * BLK] = True
                        Es = E[:, mask]
                        Zs = Es.sum(1) + es
                        Os = (Es @ V[:n][mask]) / Zs[:, None]
                        err = np.linalg.norm(Os - O, axis=1) / on
                        add((name, B, "miss"), miss)
                        add((name, B, "err"), err)
                        if name == "oracle_sum":
                            # exact denominator + block-mean V for unselected far blocks
                            uns = np.setdiff1d(np.arange(far_end), sel)
                            Pu = Ef[:, uns].sum(2)  # [3, nu] unnormalized
                            Oc = (Es @ V[:n][mask] + Pu @ vmean[uns]) / Z[:, None]
                            add((name + "+meanV", B, "err"), np.linalg.norm(Oc - O, axis=1) / on)
                # adaptive: blocks needed so that missed mass (max over heads) < eps
                order = np.argsort(-bm.sum(0))
                cum = np.cumsum(bm[:, order], axis=1)
                for eps in [1e-2, 3e-3, 1e-3, 1e-4]:
                    okk = (far_mass[:, None] - cum < eps).all(0)
                    nb = int(np.argmax(okk)) + 1 if okk.any() else far_end
                    if far_mass.max() < eps:
                        nb = 0
                    add(("adapt", eps, "blocks"), np.array([nb]))
            print(f"ci {ci} kvh {kvh} done", flush=True)
        # per visit summary
        print(f"== visit ci {ci} (pos {pos0}) far_mass mean {np.mean(np.concatenate(agg['far_mass'])):.4f}")

    print("\n==== summary over", len(visits), "visits, rows", rows)
    fm = np.concatenate(agg["far_mass"])
    print(f"far mass: mean {fm.mean():.4f} p50 {np.median(fm):.4f} p90 {np.quantile(fm,0.9):.4f} max {fm.max():.4f}")
    sm = np.concatenate(agg["sink_mass"])
    print(f"sink mass: mean {sm.mean():.4f} p50 {np.median(sm):.4f}")
    for key in sorted(k for k in agg if isinstance(k, tuple) and k[0] != "adapt"):
        v = np.concatenate(agg[key])
        print(f"{key[0]:>16} B={key[1]:>4} {key[2]:>5}: mean {v.mean():.2e} p90 {np.quantile(v,0.9):.2e} p99 {np.quantile(v,0.99):.2e} max {v.max():.2e}")
    for key in sorted(k for k in agg if isinstance(k, tuple) and k[0] == "adapt"):
        v = np.concatenate(agg[key])
        print(f"adapt eps={key[1]:.0e}: blocks mean {v.mean():.1f} p50 {np.median(v):.0f} p90 {np.quantile(v,0.9):.0f} max {v.max()}")


if __name__ == "__main__":
    main()
