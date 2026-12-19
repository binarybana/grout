# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.27.1",
#   "safetensors==0.8.0",
#   "numpy",
#   "jinja2",
# ]
# ///
"""DFlash-2 acceptance per prompt type and block size, and the dumps of tests/glimmer_dflash.rs.

Builds on glimmer_dflash_reference.py (target oracle and drafter, both f32 over the W4A16 checkpoint). For each prompt
the target generates greedily; then the drafter proposes from EVERY position of that text, for several block sizes, and
the accepted length is the match with the target's own continuation. From those lengths the rounds of a real decode are
replayed, for a block drafted at size b ("native") and for a 16-block cut to its first b - 1 drafts ("cut").

Resumable, with short GPU holds: each step is one process, handles one prompt and saves its result under
<hf_models>/muse_glimmer_ref/dflash/ before it exits; a finished step returns at once without touching the GPU.

    for p in $(uv run scripts/glimmer_dflash_accept.py list); do
      gpu-run -m "dflash text $p" -M 10 -- uv run scripts/glimmer_dflash_accept.py text $p      # target text and taps
      gpu-run -m "dflash accept $p" -M 10 -- uv run scripts/glimmer_dflash_accept.py accept $p  # drafts at every position
    done
    uv run scripts/glimmer_dflash_accept.py table
"""

from __future__ import annotations

import argparse
import json
import time

import torch
from safetensors.torch import load_file, save_file

import glimmer_ref_lib as lib
from glimmer_dflash_reference import CTX, OUT, Drafter, crop
from glimmer_ref_lib import DEV, LayerCache
from glimmer_reference import CORPORA, chat_ids

BLOCKS = (4, 6, 8, 12, 16)


def tool(name, desc, **props):
    params = {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
              "required": list(props)}
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


TOOLS = [tool("grep", "Search files for a regular expression", pattern="Regular expression", path="Directory"),
         tool("read_file", "Read a text file", path="File path"),
         tool("get_weather", "Weather forecast", city="City name", date="Date, YYYY-MM-DD")]
NAMES = ["code1", "long_code", "code2", "chat1", "chat2", "prose1", "tools"]
# prompts whose drafts are dumped for tests/glimmer_dflash.rs
DUMPS = ("code1", "long_code")


def prompts(tok):
    code = (CORPORA / "grout_code.txt").read_text()

    def user(s, effort="low"):
        return chat_ids(tok, [{"role": "user", "content": s}], reasoning_effort=effort)

    return {
        "code1": user("Write a Python class for an LRU cache with get, put and a size limit. Include type hints."),
        "code2": user("Write a Rust function that merges two sorted Vec<i32> into one sorted Vec, with a test module."),
        "chat1": user("I have three days in Lisbon in March with two kids. What should we do?"),
        "chat2": user("What is the difference between TCP and UDP, and when would I choose each?"),
        "prose1": user("Write the opening of a short story about a lighthouse keeper who finds a letter."),
        "tools": chat_ids(tok, [{"role": "user", "content": "Find every TODO under src/, then open the first file that "
                                 "has one and tell me what it is about. Also check the weather in Oslo tomorrow."}],
                          tools=TOOLS, reasoning_effort="low"),
        "long_code": user(code[:14000] + "\n\nCopy the first function above verbatim, then explain it."),
    }


class Dense:
    """PackedLinear with the dequantized weight kept."""

    def __init__(self, p):
        self.w = p.dense()

    def dense(self, rows=slice(None)):
        return self.w[rows]


def generate(t, d, ids, n_new):
    """Greedy target text (drafted, accepted only where equal to the target's argmax) and the taps of its positions."""
    tid = d.df["target_layer_ids"]
    caches = [LayerCache() for _ in range(t.cfg.num_hidden_layers)]
    taps = []

    def target(tokens, a):
        got = {}
        h = t.forward(t.embed_ids(torch.tensor(tokens)), torch.arange(a, a + len(tokens), device=DEV), caches,
                      on_layer=lambda i, x: got.__setitem__(i, x) if i in tid else None)
        return t.final(h), torch.cat([got[i] for i in tid], -1).half()

    h, g = target(ids, 0)
    taps.append(g)
    seq = list(ids) + [int(t.logits(h[-1:])[0].argmax())]
    stop = False
    while len(seq) - len(ids) < n_new and not stop:
        n = len(seq) - 1
        toks, _ = d.draft(d.context(torch.cat(taps)[-CTX:].float()), n, seq[-1])
        h, g = target([seq[-1]] + toks, n)
        want = t.logits(h).argmax(-1).tolist()
        k = 0
        while k < len(toks) and toks[k] == want[k]:
            k += 1
        new = want[: k + 1]
        for s in (200001, 200008):
            if s in new:
                new, stop = new[: new.index(s) + 1], True
        for c in caches:
            crop(c, n + len(new))
        taps.append(g[: len(new)])
        seq += new
    return seq, torch.cat(taps)


def replay(hit, limit):
    """Mean tokens emitted per round when a round at offset i yields min(hit[i], limit) drafts plus one."""
    i, rounds = 0, 0
    while i < len(hit):
        i += min(hit[i], limit) + 1
        rounds += 1
    return i / rounds


@torch.inference_mode()
def text(name, n_new):
    path = OUT / f"{name}.text.safetensors"
    if path.exists():
        return
    t0 = time.time()
    tok = lib.tokenizer()
    ids = prompts(tok)[name]
    t = lib.TextOracle()
    d = Drafter(t)
    seq, taps = generate(t, d, ids, n_new)
    save(path, {"seq": torch.tensor(seq), "prompt_len": torch.tensor(len(ids)), "taps": taps})
    print(f"{name}: prompt {len(ids)}, new {len(seq) - len(ids)}, tap max {float(taps.abs().max()):.0f}, "
          f"{time.time() - t0:.0f}s {tok.decode(seq[len(ids):len(ids) + 40])!r}", flush=True)


def save(path, tensors):
    """Atomic: a killed process leaves no partial result behind."""
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file({k: v.contiguous().cpu().clone() for k, v in tensors.items()}, tmp)
    tmp.rename(path)


@torch.inference_mode()
def accept(name):
    path = OUT / f"{name}.accept.json"
    if path.exists():
        return
    t0 = time.time()
    x = load_file(OUT / f"{name}.text.safetensors")
    seq, plen, taps = x["seq"].tolist(), int(x["prompt_len"]), x["taps"].to(DEV)
    # only the target's head and embedding are needed; the drafter is kept dequantized
    t = lib.TextOracle(resident=False)
    d = Drafter(t)
    t._head = Dense(t.head)
    d.lin = [{k: Dense(v) for k, v in row.items()} for row in d.lin]
    d.fc = Dense(d.fc)
    ctx = d.context(taps.float())
    hits = {}
    for b in BLOCKS:
        d.df["block_size"] = b
        hits[b] = []
        for n in range(plen, len(seq) - 1):
            # seq[n] is the anchor, positions < n are context
            toks, _ = d.draft(ctx[max(0, n - CTX):n], n, seq[n])
            k = 0
            while k < b - 1 and n + 1 + k < len(seq) and toks[k] == seq[n + 1 + k]:
                k += 1
            hits[b].append(k)
    if name in DUMPS:
        dump(d, name, plen, seq, taps, ctx)
    path.write_text(json.dumps({"prompt": plen, "new": len(seq) - plen, "hits": hits}))
    print(f"{name}: {len(hits[16])} anchors x {len(BLOCKS)} blocks, {time.time() - t0:.0f}s", flush=True)


def write_prompts():
    """prompts.json for examples/glimmer_dflash_accept.rs (no GPU)."""
    tok = lib.tokenizer()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompts.json").write_text(json.dumps(prompts(tok)))


def table():
    print(f"tokens per round\n{'':12s} " + " ".join(f"native{b:<3d} cut{b:<4d}" for b in BLOCKS) + "  mean accepted at 16")
    for name in NAMES:
        path = OUT / f"{name}.accept.json"
        if not path.exists():
            print(f"{name:12s} (not run)")
            continue
        hits = {int(b): v for b, v in json.loads(path.read_text())["hits"].items()}
        print(f"{name:12s} " + " ".join(f"{replay(hits[b], b - 1):8.2f} {replay(hits[16], b - 1):7.2f}" for b in BLOCKS)
              + f"  {replay(hits[16], 15) - 1:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "prompts", "text", "accept", "table"])
    ap.add_argument("name", nargs="?", choices=NAMES)
    ap.add_argument("--tokens", type=int, default=192)
    a = ap.parse_args()
    if a.cmd == "list":
        print(" ".join(NAMES))
    elif a.cmd == "prompts":
        write_prompts()
    elif a.cmd == "table":
        table()
    elif a.name is None:
        ap.error("a prompt name is needed")
    elif a.cmd == "text":
        text(a.name, a.tokens)
    else:
        accept(a.name)


def dump(d, name, plen, seq, taps, ctx):
    """<name>.taps.safetensors: everything tests/glimmer_dflash.rs needs to replay the drafter from the taps."""
    last = len(seq) - 1
    at = sorted({min(40, plen), plen, plen + 1, (plen + last) // 2, last - 1} | ({2046, 2047, 2048, 2049, 2300} if plen > 2400 else set()))
    out = {"seq": torch.tensor(seq), "prompt_len": torch.tensor(plen), "anchors_at": torch.tensor(at), "taps": taps,
           "ctx_tail": ctx[-64:]}
    for b in BLOCKS:
        d.df["block_size"] = b
        rs = []
        for n in at:
            rec = {}
            d.draft(ctx[max(0, n - CTX):n], n, seq[n], rec=rec)
            rs.append(rec)
        keys = ["draft", "unary", "cand", "score", "hproj", "final"] + [f"hidden.{i}" for i in range(5)]
        if b == 16:
            keys += [f"L0.{c}.{k}" for c in ("attention_conv", "mlp_conv") for k in
                     ("in", "delta", "prepared", "sublayer", "finished")]
        for k in keys:
            out[f"b{b}.{k}"] = torch.stack([r[k].cpu() for r in rs])
    save(OUT / f"{name}.taps.safetensors", out)


if __name__ == "__main__":
    main()
