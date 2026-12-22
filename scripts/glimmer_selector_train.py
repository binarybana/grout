#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch>=2.8", "numpy", "safetensors"]
# ///
"""Fine-tunes only DFlash-2's candidate selector (plans/todo/PLAN_GLIMMER_AGENTIC_CODING.md item 3).

    gpu-run -m "selector train" -M 14 -- uv run scripts/glimmer_selector_train.py --dumps DIR.. --out DIR

Trained: hidden_projection, the predecessor and successor codebooks (the five drafter layers are fixed). Each row of a
draft is teacher forced: score(prev = the reply's token before), cross-entropy of the reply's token over the 16
candidates, rows where it is not a candidate left out. Weights are held near the released ones (L2 to the start). The
setting and the epoch are chosen on the validation sessions; the test sessions are not read here. The result is a
private file (weights trained on private sessions): keep it outside the repository.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glimmer_selector_data import NAMES, ROWS, replies, scores, shipped  # noqa: E402

DEV = "cuda"


def load_rows(reps, budget, seed, sh):
    """Up to `budget` rows whose truth is a candidate, in host memory: hidden f16, unary, cand, prev, truth index, and
    `reach`: the probability under the released selector that the rounds starting at this anchor get this far."""
    rng = np.random.default_rng(seed)
    w, a, b = (sh[n].to(DEV) for n in NAMES)
    total = 0
    info = []
    for r in reps:
        _, _, cand = r.arrays()
        prev, truth, valid = r.tokens()
        hit = (np.asarray(cand) == truth[..., None]) & valid[..., None]
        ok = hit.any(-1)
        info.append((ok, hit.argmax(-1), prev))
        total += int(ok.sum())
    keep = min(1.0, budget / max(total, 1))
    H, U, C, P, Y, J, Q = [], [], [], [], [], [], []
    for r, (ok, y, prev) in zip(reps, info):
        u, un, cand = r.arrays()
        u = np.asarray(u)
        un, cand = torch.from_numpy(np.array(un)).to(DEV), torch.from_numpy(np.array(cand).astype(np.int64)).to(DEV)
        # Released-weight reach of every row (teacher forced).
        p = np.zeros((r.n, ROWS), np.float32)
        for j in range(ROWS):
            h = torch.from_numpy(u[:, j].copy()).to(DEV).float()
            s = scores(w, a, b, h, un[:, j], torch.from_numpy(prev[:, j]).to(DEV), cand[:, j]).log_softmax(-1)
            pj = s.gather(1, torch.from_numpy(y[:, j]).to(DEV)[:, None])[:, 0].exp()
            p[:, j] = torch.where(torch.from_numpy(ok[:, j]).to(DEV), pj, torch.zeros_like(pj)).cpu().numpy()
        reach = np.ones_like(p)
        reach[:, 1:] = np.cumprod(p[:, :-1], axis=1)
        sel = ok & (rng.random(ok.shape) < keep)
        i, j = np.nonzero(sel)
        H.append(u[i, j])
        U.append(un.cpu().numpy()[i, j])
        C.append(cand.cpu().numpy()[i, j])
        P.append(prev[i, j])
        Y.append(y[i, j])
        J.append(j)
        Q.append(reach[i, j])
    cat = np.concatenate
    return {"h": cat(H), "u": cat(U), "c": cat(C), "p": cat(P), "y": cat(Y), "j": cat(J), "reach": cat(Q), "keep": keep}


def weights_of(mode, d):
    j = torch.from_numpy(d["j"]).float()
    if mode == "uniform":
        w = torch.ones_like(j)
    elif mode == "decay":
        w = 0.85**j
    else:  # "reach": D-PACE-like, the chance that a round needs this row, with a floor
        w = 0.1 + torch.from_numpy(d["reach"])
    return w / w.mean()


@torch.no_grad()
def val_stats(params, val):
    """Mean length of the correct draft prefix per anchor (what bounds a round), and first-row accuracy."""
    w, a, b = params
    n_sum, anchors, first = 0, 0, 0
    for r, u, un, cand in val:
        prev, truth, valid = r.tokens()
        alive = torch.ones(r.n, dtype=torch.bool, device=DEV)
        cg = cand.to(DEV)
        ung = un.to(DEV)
        for j in range(ROWS):
            s = scores(w, a, b, u[:, j].to(DEV).float(), ung[:, j], torch.from_numpy(prev[:, j]).to(DEV), cg[:, j])
            pick = cg[:, j].gather(1, s.argmax(1, keepdim=True))[:, 0]
            alive = alive & (pick == torch.from_numpy(truth[:, j]).to(DEV)) & torch.from_numpy(valid[:, j]).to(DEV)
            if j == 0:
                first += int(alive.sum())
            n_sum += int(alive.sum())
        anchors += r.n
    return n_sum / anchors, first / anchors


def train(cfg, sh, data, val, epochs, log):
    torch.manual_seed(0)
    params = [sh[n].to(DEV).clone() for n in NAMES]
    init = [p.clone() for p in params]
    groups = []
    for name, p, lr in zip("wab", params, (cfg["lr_w"], cfg["lr_c"], cfg["lr_c"])):
        if lr > 0:
            p.requires_grad_(True)
            groups.append({"params": [p], "lr": lr})
    opt = torch.optim.Adam(groups, fused=True)
    weight = weights_of(cfg["weight"], data).to(DEV)
    n = len(data["y"])
    h = torch.from_numpy(data["h"])
    # The rows stay on the device when they fit (13 KB each), else they are copied per batch.
    on_dev = h.numel() * 2 < 7e9
    h = h.to(DEV) if on_dev else h.pin_memory()
    u, c, p, y = (torch.from_numpy(data[k]).to(DEV) for k in "ucpy")
    bs = cfg["batch"]
    steps = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=steps, pct_start=0.1)
    best = None
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        loss_sum, t0 = 0.0, time.time()
        for s in range(n // bs):
            ix = perm[s * bs : (s + 1) * bs]
            hb = h[ix] if on_dev else h[ix.cpu()].to(DEV, non_blocking=True)
            w, a, b = params
            logits = scores(w, a, b, hb.float(), u[ix], p[ix], c[ix])
            loss = (torch.nn.functional.cross_entropy(logits, y[ix], reduction="none") * weight[ix]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            # Decoupled pull towards the released weights.
            with torch.no_grad():
                for q, q0, g in [(q, q0, g) for q, q0 in zip(params, init) for g in opt.param_groups if g["params"][0] is q]:
                    q.lerp_(q0, min(1.0, g["lr"] * cfg["l2sp"]))
            sched.step()
            loss_sum += loss.item()
        n_mean, first = val_stats(params, val)
        log(f"{cfg['name']} epoch {ep + 1}: loss {loss_sum / max(n // bs, 1):.4f}, val prefix {n_mean:.4f}, first {first:.4f}, {time.time() - t0:.0f} s")
        if best is None or n_mean > best[0]:
            best = (n_mean, ep + 1, [q.detach().cpu().clone() for q in params])
    return best


CONFIGS = [
    # name, learning rates of hidden_projection and of the codebooks, position weighting, pull towards the start
    dict(name="w-only", lr_w=3e-4, lr_c=0.0, weight="uniform", l2sp=1.0),
    dict(name="all-lo", lr_w=1e-4, lr_c=1e-4, weight="uniform", l2sp=10.0),
    dict(name="all-mid", lr_w=3e-4, lr_c=3e-4, weight="uniform", l2sp=10.0),
    dict(name="all-mid-decay", lr_w=3e-4, lr_c=3e-4, weight="decay", l2sp=10.0),
    dict(name="all-mid-reach", lr_w=3e-4, lr_c=3e-4, weight="reach", l2sp=10.0),
    dict(name="all-hi", lr_w=1e-3, lr_c=1e-3, weight="reach", l2sp=30.0),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assistant", default="../hf_models/muse_glimmer_1_5_nvfp4_assistant")
    ap.add_argument("--dumps", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=450_000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--configs", nargs="*", help="names from CONFIGS")
    ap.add_argument("--train-fraction", type=float, default=1.0, help="of the training sessions, for a learning curve")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def log(s):
        print(s, flush=True)
        with open(os.path.join(args.out, "train.log"), "a") as f:
            f.write(s + "\n")

    sh = shipped(args.assistant)
    for n in NAMES:
        log(f"{n}: shape {tuple(sh[n].shape)}, rms {sh[n].pow(2).mean().sqrt():.4f}")
    train_reps = replies(args.dumps, {"train"})
    docs = sorted({r.doc for r in train_reps})
    docs = set(docs[: max(1, round(len(docs) * args.train_fraction))])
    train_reps = [r for r in train_reps if r.doc in docs]
    val_reps = replies(args.dumps, {"val"})
    log(f"train: {len(docs)} sessions, {len(train_reps)} replies, {sum(r.n for r in train_reps)} positions; "
        f"val: {len({r.doc for r in val_reps})} sessions, {sum(r.n for r in val_reps)} positions")
    data = load_rows(train_reps, args.rows, 0, sh)
    log(f"{len(data['y'])} training rows ({data['keep']:.2f} of those with the truth among the candidates)")
    val = []
    for r in val_reps:
        u, un, cand = r.arrays()
        val.append((r, torch.from_numpy(np.array(u)), torch.from_numpy(np.array(un)), torch.from_numpy(np.array(cand).astype(np.int64))))
    base = val_stats([sh[n].to(DEV) for n in NAMES], val)
    log(f"released selector: val prefix {base[0]:.4f}, first {base[1]:.4f}")
    results = []
    for cfg in CONFIGS:
        if args.configs and cfg["name"] not in args.configs:
            continue
        cfg = dict(cfg, batch=args.batch)
        n_mean, ep, params = train(cfg, sh, data, val, args.epochs, log)
        results.append({"name": cfg["name"], "val_prefix": n_mean, "epoch": ep})
        torch.save(dict(zip(NAMES, params)), os.path.join(args.out, f"{cfg['name']}.pt"))
    results.sort(key=lambda r: -r["val_prefix"])
    log(json.dumps({"released_val_prefix": base[0], "results": results}))


if __name__ == "__main__":
    main()
