"""Dumps of examples/glimmer_selector_dump.rs, the shipped selector weights and the session split (selector scripts)."""

import glob
import hashlib
import json
import os

import numpy as np
import torch
from safetensors import safe_open

ROWS, TOPK, RANK, HIDDEN = 15, 16, 256, 6656
PREFIX = "candidate_selector."
NAMES = ("hidden_projection.weight", "predecessor_codebook", "successor_codebook")


def split_of(doc):
    """Fixed before any training: 30% of the sessions are tested, 15% choose settings, the rest train."""
    h = int(hashlib.sha256(f"selector-split/{doc}".encode()).hexdigest(), 16) % 100
    return "test" if h < 30 else "val" if h < 45 else "train"


class Reply:
    def __init__(self, path):
        meta = json.load(open(path))
        self.stem = path[: -len(".json")]
        self.doc, self.depth, self.turn = meta["doc"], meta["depth"], meta["turn"]
        self.kinds, self.reply = meta["kinds"], np.array(meta["reply"], dtype=np.int64)
        self.n = len(self.reply) - 1  # anchors
        self.split = split_of(self.doc)

    def arrays(self):
        """(hidden f16 [n, 15, 6656], unary f32 [n, 15, 16], cand [n, 15, 16]), memory mapped."""
        m = lambda s, t, w: np.memmap(f"{self.stem}.{s}", dtype=t, mode="r", shape=(self.n, ROWS, w))
        return m("u.f16", np.float16, HIDDEN), m("unary.f32", np.float32, TOPK), m("cand.u32", np.uint32, TOPK)

    def tokens(self):
        """prev [n, 15], truth [n, 15] and valid [n, 15]: row j of anchor i predicts reply[i + 1 + j] after reply[i + j]."""
        idx = np.arange(self.n)[:, None] + np.arange(ROWS)[None]
        valid = idx + 1 <= self.n
        prev = self.reply[np.minimum(idx, self.n)]
        truth = self.reply[np.minimum(idx + 1, self.n)]
        return prev, truth, valid


def replies(dirs, split=None):
    out = [Reply(p) for d in dirs for p in sorted(glob.glob(os.path.join(d, "*.json")))]
    return [r for r in out if split is None or r.split in split]


def shipped(assistant):
    """The released selector matrices as the engine holds them: BF16 rounded to f16, here in f32."""
    out = {}
    with safe_open(os.path.join(assistant, "model.safetensors"), framework="pt") as f:
        for n in NAMES:
            out[n] = f.get_tensor(PREFIX + n).to(torch.float16).float()
    return out


def scores(w, a, b, hidden, unary, prev, cand):
    """hidden [m, 6656] f32, unary / cand [m, 16], prev [m]: the kernel's score of each candidate [m, 16]."""
    g = hidden @ w.T
    return unary + torch.einsum("mr,mcr->mc", a[prev] * g, b[cand])
