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
from glimmer_selector_data import NAMES, RANK, ROWS, replies, scores, shipped  # noqa: E402

DEV = os.environ.get("SELECTOR_DEVICE", "cuda")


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
def val_stats(mats, val):
    """(mean length of the correct draft prefix per anchor, which bounds a round; first-row accuracy; cross-entropy of
    the rows whose truth is a candidate)."""
    w, a, b = mats
    n_sum, anchors, first, ce, rows = 0, 0, 0, 0.0, 0
    for r, u, un, cand in val:
        prev, truth, valid = r.tokens()
        alive = torch.ones(r.n, dtype=torch.bool, device=DEV)
        cg, ung = cand.to(DEV), un.to(DEV)
        for j in range(ROWS):
            s = scores(w, a, b, u[:, j].to(DEV).float(), ung[:, j], torch.from_numpy(prev[:, j]).to(DEV), cg[:, j])
            t = torch.from_numpy(truth[:, j]).to(DEV)
            v = torch.from_numpy(valid[:, j]).to(DEV)
            hit = (cg[:, j] == t[:, None]) & v[:, None]
            ok = hit.any(1)
            ce += float(-(s.log_softmax(1)[ok] * hit[ok]).sum())
            rows += int(ok.sum())
            pick = cg[:, j].gather(1, s.argmax(1, keepdim=True))[:, 0]
            alive = alive & (pick == t) & v
            if j == 0:
                first += int(alive.sum())
            n_sum += int(alive.sum())
        anchors += r.n
    return n_sum / anchors, first / anchors, ce / rows


class Selector:
    """The released matrices and what is trained on top of them, per `mode`:
    scale: one factor on the pairwise term; rot: a 256 x 256 map on each of the three matrices (shared by all tokens);
    w: hidden_projection; all: all three matrices."""

    def __init__(self, sh, cfg):
        self.mode = cfg["mode"]
        self.w0, self.a0, self.b0 = (sh[n].to(DEV) for n in NAMES)
        lr, lr_c = cfg["lr"], cfg.get("lr_c", cfg["lr"])
        if self.mode == "scale":
            p = [(torch.zeros((), device=DEV), 0.0, lr)]
        elif self.mode == "rot":
            eye = torch.eye(RANK, device=DEV)
            p = [(eye.clone(), eye, lr) for _ in range(3)]
        elif self.mode == "w":
            p = [(self.w0.clone(), self.w0, lr)]
        else:
            p = [(self.w0.clone(), self.w0, lr), (self.a0.clone(), self.a0, lr_c), (self.b0.clone(), self.b0, lr_c)]
        self.params = [q.requires_grad_(True) for q, _, _ in p]
        self.start = [q0 for _, q0, _ in p]
        self.groups = [{"params": [q], "lr": r} for q, _, r in p]

    def rows(self, prev, cand):
        """(W, A rows of `prev`, B rows of `cand`)."""
        if self.mode == "scale":
            return self.w0 * self.params[0].exp(), self.a0[prev], self.b0[cand]
        if self.mode == "rot":
            mw, ma, mb = self.params
            return mw @ self.w0, self.a0[prev] @ ma, self.b0[cand] @ mb
        if self.mode == "w":
            return self.params[0], self.a0[prev], self.b0[cand]
        w, a, b = self.params
        return w, a[prev], b[cand]

    @torch.no_grad()
    def matrices(self):
        """(W, A, B) as a checkpoint would hold them."""
        if self.mode == "scale":
            return self.w0 * self.params[0].exp(), self.a0, self.b0
        if self.mode == "rot":
            mw, ma, mb = self.params
            return mw @ self.w0, self.a0 @ ma, self.b0 @ mb
        if self.mode == "w":
            return self.params[0].detach(), self.a0, self.b0
        return tuple(q.detach() for q in self.params)


def train(cfg, sh, data, val, epochs, log):
    torch.manual_seed(0)
    sel = Selector(sh, cfg)
    opt = torch.optim.Adam(sel.groups, fused=DEV == "cuda")
    weight = weights_of(cfg["weight"], data).to(DEV)
    n = len(data["y"])
    h = torch.from_numpy(data["h"])
    # The rows stay on the device when they fit (13 KB each), else they are copied per batch.
    on_dev = h.numel() * 2 < 7e9
    h = h.to(DEV) if on_dev else h.pin_memory()
    u, c, p, y = (torch.from_numpy(data[k]).to(DEV) for k in "ucpy")
    bs = cfg["batch"]
    steps = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in sel.groups], total_steps=steps, pct_start=0.1)
    best = None
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        loss_sum, t0 = 0.0, time.time()
        for s in range(n // bs):
            ix = perm[s * bs : (s + 1) * bs]
            hb = h[ix] if on_dev else h[ix.cpu()].to(DEV, non_blocking=True)
            w, a, b = sel.rows(p[ix], c[ix])
            logits = u[ix] + torch.einsum("mr,mcr->mc", a * (hb.float() @ w.T), b)
            loss = (torch.nn.functional.cross_entropy(logits, y[ix], reduction="none") * weight[ix]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            # Decoupled pull towards the released weights.
            with torch.no_grad():
                for q, q0, g in zip(sel.params, sel.start, opt.param_groups):
                    if isinstance(q0, torch.Tensor):
                        q.lerp_(q0, min(1.0, g["lr"] * cfg["l2sp"]))
            sched.step()
            loss_sum += loss.item()
        mats = sel.matrices()
        n_mean, first, ce = val_stats(mats, val)
        log(f"{cfg['name']} epoch {ep + 1}: loss {loss_sum / max(n // bs, 1):.4f}, val prefix {n_mean:.4f}, first {first:.4f}, "
            f"ce {ce:.4f}, {time.time() - t0:.0f} s")
        if best is None or n_mean > best[0]:
            best = (n_mean, ep + 1, [q.cpu().clone() for q in mats])
    return best


# name, what is trained, learning rate (of the codebooks: lr_c), position weighting, pull towards the start per step / lr
CONFIGS = [
    dict(name="scale", mode="scale", lr=1e-2, weight="uniform", l2sp=0.0),
    dict(name="rot-lo", mode="rot", lr=1e-4, weight="uniform", l2sp=10.0),
    dict(name="rot-hi", mode="rot", lr=1e-3, weight="uniform", l2sp=10.0),
    dict(name="w-lo", mode="w", lr=1e-5, weight="uniform", l2sp=100.0),
    dict(name="w-hi", mode="w", lr=1e-4, weight="uniform", l2sp=100.0),
    dict(name="all-lo", mode="all", lr=1e-5, weight="uniform", l2sp=100.0),
    dict(name="all-hi", mode="all", lr=1e-4, weight="uniform", l2sp=300.0),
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
    ap.add_argument("--weighting", choices=["uniform", "decay", "reach"], help="override the position weighting")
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
    log(f"released selector: val prefix {base[0]:.4f}, first {base[1]:.4f}, ce {base[2]:.4f}")
    results = []
    for cfg in CONFIGS:
        if args.configs and cfg["name"] not in args.configs:
            continue
        cfg = dict(cfg, batch=args.batch)
        if args.weighting:
            cfg["weight"], cfg["name"] = args.weighting, f"{cfg['name']}-{args.weighting}"
        n_mean, ep, params = train(cfg, sh, data, val, args.epochs, log)
        results.append({"name": cfg["name"], "val_prefix": n_mean, "epoch": ep})
        torch.save(dict(zip(NAMES, params)), os.path.join(args.out, f"{cfg['name']}.pt"))
    results.sort(key=lambda r: -r["val_prefix"])
    log(json.dumps({"released_val_prefix": base[0], "results": results}))


if __name__ == "__main__":
    main()
