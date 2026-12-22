# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""KL and loss by depth on the long reference sets, two MLP formats paired row by row.

    uv run scripts/glimmer_kld_depth.py DIR prefill|decode NAME.. [--base nvfp4]

DIR holds `<mode>_<name>.rows` and `.loss`, written by `glimmer_kld --dump-rows / --dump-loss` (decode: one pair of
files per start, `decode<from>_<name>`). Intervals: 95%, from resampling stretches of consecutive positions within each
set (256 tokens in prefill, 128 in decode), the same draw for both formats. Definitions fixed before measuring:

- prefill KL bands: rows every 8 tokens within 1,200 of 8K, 32K, 64K, 96K and of the end.
- prefill loss bands: every token of 4K-16K, 16K-48K, 48K-80K, 80K-112K, 112K-end.
- decode: the `--span` rows from each start, KL and loss.
"""

import argparse
from pathlib import Path

import numpy as np

N = 131072
CENTRES = {"8K": 8192, "32K": 32768, "64K": 65536, "96K": 98304, "128K": N - 1200}
LOSS_BANDS = {"8K": (4096, 16384), "32K": (16384, 49152), "64K": (49152, 81920), "96K": (81920, 114688), "128K": (114688, N)}
DRAWS = 4000


def read(path: Path, cols: int) -> dict[tuple[str, int], tuple]:
    out = {}
    for line in path.read_text().splitlines():
        f = line.split()
        out[(f[0], int(f[1]))] = tuple(float(x) for x in f[2:2 + cols])
    return out


def clusters(keys, width):
    """Cluster index of each key and the set each cluster belongs to."""
    ids, sets, at = [], [], {}
    for s, p in keys:
        c = (s, p // width)
        if c not in at:
            at[c] = len(at)
            sets.append(s)
        ids.append(at[c])
    return np.array(ids), np.array(sets)


def draws(sets, rng):
    """[DRAWS, clusters]: how often each cluster is taken, resampling within each set."""
    w = np.zeros((DRAWS, len(sets)))
    for s in np.unique(sets):
        ix = np.nonzero(sets == s)[0]
        w[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=DRAWS)
    return w


def sums(ids, n, x):
    return np.bincount(ids, weights=x, minlength=n)


def kl_line(keys, a, b, width):
    """a, b: KL per key of the format and of the base."""
    ids, sets = clusters(keys, width)
    n = len(sets)
    w = draws(sets, np.random.default_rng(1))
    sa, sb = sums(ids, n, a), sums(ids, n, b)
    r = (w @ sa) / (w @ sb)
    lo, hi = np.quantile(r, [0.025, 0.975])
    worst = np.argmax(np.maximum(a, b))
    rest = np.arange(len(a)) != worst
    per = "  ".join(f"{s} {a[[k[0] == s for k in keys]].mean() / b[[k[0] == s for k in keys]].mean():.3f}"
                    for s in dict.fromkeys(k[0] for k in keys))
    return (f"rows {len(a):5d}  KL {a.mean():.4f} vs {b.mean():.4f}  ratio {a.mean() / b.mean():.3f} ({lo:.3f}-{hi:.3f})  "
            f"median {np.median(a):.2e} vs {np.median(b):.2e}  without worst row {a[rest].mean() / b[rest].mean():.3f}  | {per}")


def loss_line(keys, d, width):
    """d: loss difference format - base per key."""
    ids, sets = clusters(keys, width)
    n = len(sets)
    w = draws(sets, np.random.default_rng(2))
    r = (w @ sums(ids, n, d)) / (w @ sums(ids, n, np.ones_like(d)))
    lo, hi = np.quantile(r, [0.025, 0.975])
    return f"tokens {len(d):6d}  loss - base {d.mean():+.4f} ({lo:+.4f} {hi:+.4f})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("mode", choices=["prefill", "decode"])
    ap.add_argument("names", nargs="+")
    ap.add_argument("--base", default="nvfp4")
    ap.add_argument("--starts", type=int, nargs="*", default=[32768, 65536, 122880])
    ap.add_argument("--span", type=int, default=1024, help="decode: rows from each start")
    ap.add_argument("--per-set", action="store_true", help="also every set on its own, with intervals")
    ap.add_argument("--tag", default="", help="suffix of the file names, e.g. _f16")
    args = ap.parse_args()
    if args.mode == "prefill":
        parts = [("prefill", None)]
    else:
        parts = [(f"decode{s}", s) for s in args.starts]
    for stem, start in parts:
        load = lambda name, ext, cols: read(args.dir / f"{stem}_{name}{args.tag}.{ext}", cols)
        base_kl, base_loss = load(args.base, "rows", 1), load(args.base, "loss", 2)
        for name in args.names:
            kl, loss = load(name, "rows", 1), load(name, "loss", 2)
            assert kl.keys() == base_kl.keys() and loss.keys() == base_loss.keys(), (stem, name)
            print(f"\n== {stem} {name} against {args.base}{args.tag}")
            if start is None:
                bands = [(b, [k for k in kl if c - 1200 <= k[1] < c + 1200 and (k[1] - c + 1200) % 8 == 0])
                         for b, c in CENTRES.items()]
                bands.append(("all", [k for _, ks in bands for k in ks]))
                lbands = [(b, [k for k in loss if lo <= k[1] < hi]) for b, (lo, hi) in LOSS_BANDS.items()]
                lbands.append(("all", [k for _, ks in lbands for k in ks]))
                width = 256
            else:
                bands = [(f"from {start}", [k for k in kl if start <= k[1] < start + args.span])]
                lbands = [(f"from {start}", [k for k in loss if start <= k[1] < start + args.span])]
                width = 128
            for b, keys in bands:
                if keys:
                    a = np.array([kl[k][0] for k in keys])
                    c = np.array([base_kl[k][0] for k in keys])
                    print(f"{b:>12s} {kl_line(keys, a, c, width)}")
                    for s in dict.fromkeys(k[0] for k in keys) if args.per_set else ():
                        m = np.array([k[0] == s for k in keys])
                        sub = [k for k in keys if k[0] == s]
                        print(f"{b:>12s} {s:6s} {kl_line(sub, a[m], c[m], width).split('  | ')[0]}")
            for b, keys in lbands:
                if keys:
                    d = np.array([loss[k][0] - base_loss[k][0] for k in keys])
                    ref = np.mean([loss[k][0] - loss[k][1] for k in keys])
                    print(f"{b:>12s} {loss_line(keys, d, width)}  (against BF16 {ref:+.4f})")
                    for s in dict.fromkeys(k[0] for k in keys) if args.per_set else ():
                        m = np.array([k[0] == s for k in keys])
                        print(f"{b:>12s} {s:6s} {loss_line([k for k in keys if k[0] == s], d[m], width)}")


if __name__ == "__main__":
    main()
