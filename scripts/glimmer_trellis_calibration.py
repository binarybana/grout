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
"""Importance weights for the trellis quantizer (`examples/glimmer_trellis --importance`): the mean square of every input channel
of the MLP projections, from the BF16 Muse-Glimmer-1.5 model.

    prompts  write the prompts whose answers are part of the calibration text (for `dflash_fixed_texts`, GLIMMER_SPEC_PROMPT_FILE)
    tokens   build calib.safetensors and dev.safetensors from local texts and those answers
    run      one pass over both: h.safetensors, and BF16 reference logits of the dev texts for `glimmer_kld --refs DIR`

    gpu-run -m "trellis calibration" -M 14 -- uv run scripts/glimmer_trellis_calibration.py run --out DIR

None of the texts is in the KL sets (`glimmer_kld_reference.py`) or among the prompts of the acceptance test: those come from
grout's and cuda-oxide's Rust code, WikiText-2 up to character 303000 and `wiki_multilingual.txt`.

h.safetensors: `[52, K]` f32, position 0 (BOS) left out:
    gate_up.mean, down.mean    E[x^2]
    gate_up.out, down.out      E[x^2 / mean(y^2)], y the token's MLP output, which post_feedforward_layernorm normalizes
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import glimmer_ref_lib as lib
from glimmer_kld_reference import V, step
from glimmer_reference import CORPORA, chat_ids

STRIDE = 8
PROMPTS = {
    "code": ["Write a Go function that merges overlapping time ranges and explain its complexity.",
             "Write a bash script that rotates log files larger than 10 MB and keeps the last five.",
             "Implement an LRU cache in C++17 without using std::list. Add a short main that exercises it.",
             "Refactor this: def f(a): r=[]; [r.append(x*2) for x in a if x%2==0]; return r. Explain each change."],
    "chat": ["How do I get a red wine stain out of a wool rug?", "What should I ask before renting an old apartment?",
             "Explain how vaccines train the immune system to a curious ten-year-old.",
             "Compare heat pumps with gas furnaces for a small house in a cold climate."],
    "prose": ["Write a short fable about a fox who collects broken clocks.", "Write a letter from a botanist on a long sea voyage to her brother.",
              "Write the first page of a detective novel set in a ski resort out of season.", "Write a poem about the last day of summer camp."],
    "reasoning": ["A train leaves at 9:40 and travels 210 km at 84 km/h, then waits 25 minutes and travels 96 km at 64 km/h. When does it arrive?",
                  "In how many ways can 8 identical balls be put into 3 distinct boxes so that no box is empty?",
                  "Is 2027 prime? Show how you decide.", "Find all real x with sqrt(2x + 3) = x - 6 and check the answers."],
    "multilingual": ["Erkläre kurz, wie ein Kühlschrank funktioniert.", "Raconte une petite histoire sur un chat qui vit dans une boulangerie.",
                     "¿Qué diferencias hay entre el catalán y el español?", "请介绍一下长城的历史。", "日本の四季について短い作文を書いてください。",
                     "Расскажи, как приготовить настоящий борщ.", "한국의 전통 음식 세 가지를 소개해 주세요.", "اشرح لي كيف تتكون الأمطار."],
}


def text_of(path: Path) -> str:
    """Plain text of a Mallard help page."""
    s = re.sub(r"<!--.*?-->|<info>.*?</info>", "", path.read_text(), flags=re.S)
    return re.sub(r"\s*\n\s*", "\n", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()


def tool_chat(a: str, b: str) -> tuple[list[dict], list[dict]]:
    def fn(name, desc, **props):
        return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
            "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()}, "required": list(props)}}}

    def call(i, name, **kw):
        return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": kw}}

    tools = [fn("list_dir", "List a directory.", path="Directory"), fn("view", "Show a file.", path="File", lines="Range, as 10-80"),
             fn("run_tests", "Run the unit tests of a module.", module="Module name"),
             fn("patch", "Apply a unified diff.", diff="The diff")]
    msgs = [{"role": "system", "content": "You maintain a Python library. Keep answers short."},
            {"role": "user", "content": "A user reports that long option names are wrapped badly. Find out where that happens."}]
    steps = [("The help formatter is the likely place. List the package first.", call(0, "list_dir", path="lib"),
              "argparse.py\ntextwrap.py\ntest/\nREADME.md"),
             ("Look at the formatter.", call(1, "view", path="lib/argparse.py", lines="1-90"), a),
             ("The wrapping itself is done in textwrap. Check how it splits.", call(2, "view", path="lib/textwrap.py", lines="1-90"), b),
             ("Make sure the tests pass before changing anything.", call(3, "run_tests", module="argparse"), "Ran 1734 tests in 2.913s\n\nOK")]
    for think, tc, result in steps:
        msgs += [{"role": "assistant", "reasoning_content": think, "content": None, "tool_calls": [tc]},
                 {"role": "tool", "tool_call_id": tc["id"], "content": result}]
    msgs.append({"role": "assistant", "content": "The option column is laid out by the help formatter, which hands the description to `textwrap`. "
                                                 "Names longer than the column go on a line of their own; nothing splits them. The tests pass as they are."})
    return msgs, tools


def build_tokens(args) -> dict[str, dict[str, torch.Tensor]]:
    tok = lib.tokenizer()

    def enc(s, n, skip=0):
        return ([200000] + tok.encode(s[skip:skip + 12 * n], add_special_tokens=False))[:n]

    wiki = (CORPORA / "wikitext2_test.txt").read_text()
    py, rs = Path(args.python), Path(args.rust)
    src = {n: (py / n).read_text() for n in ("argparse.py", "textwrap.py", "heapq.py", "inspect.py", "tarfile.py", "ast.py")}
    lines = {n: s.splitlines() for n, s in src.items()}

    def cut(n, a, b):
        return "\n".join(lines[n][a:b])

    def pages(lang, names):
        return "\n\n".join(text_of(Path(args.help) / lang / "gnome-help" / f"{n}.page") for n in names)

    calib = {f"wiki{i}": enc(wiki, 4096, at) for i, at in enumerate((400_000, 600_000, 800_000, 1_000_000))}
    calib |= {"py0": enc(src["inspect.py"], 4096, 20_000), "py1": enc(src["tarfile.py"], 4096, 40_000),
              "rs0": enc((rs / "alloc/src/collections/vec_deque/mod.rs").read_text(), 4096, 30_000),
              "rs1": enc((rs / "core/src/num/f64.rs").read_text(), 4096),
              "c0": enc(Path("/usr/include/stdio.h").read_text(), 4096, 4_000)}
    names = ("backup-why", "backup-thinkabout", "color-whatisspace", "color-calibrationcharacterization", "bluetooth-problem-connecting",
             "disk-benchmark", "files-recover", "files-lost")
    for lang in ("de", "fr", "es", "ja", "ru", "zh_CN", "ko", "pt_BR", "hi"):
        calib[f"help_{lang}"] = enc(pages(lang, names), 1500)
    calib["tools"] = chat_ids(tok, (t := tool_chat(cut("argparse.py", 160, 330), cut("textwrap.py", 120, 290)))[0], tools=t[1])
    for l in (json.loads(x) for x in Path(args.answers).read_text().splitlines()):
        calib[f"answer{l['i']:02d}_{l['kind']}"] = l["prompt"] + l["out"]

    dev = {"dev_prose": enc(wiki, 2048, 1_150_000), "dev_code": enc(src["ast.py"], 2048, 6_000),
           "dev_multilingual": enc("\n\n".join(pages(g, ("disk-partitions", "contacts-setup", "display-night-light"))[:2200] for g in ("it", "nl", "pl", "ja", "uk", "zh_CN")), 2048)}
    t = tool_chat(cut("heapq.py", 130, 260), cut("tarfile.py", 300, 400))
    dev["dev_tools"] = chat_ids(tok, t[0], tools=t[1])
    out = {}
    for name, sets in (("calib", calib), ("dev", dev)):
        out[name] = {k: torch.tensor(v, dtype=torch.int64) for k, v in sets.items()}
        save_file(out[name], args.out / f"{name}.safetensors")
        print(name, sum(map(len, sets.values())), "tokens:", {k: len(v) for k, v in sets.items()})
    return out


@torch.no_grad()
def run(args):
    sets = {n: load_file(args.out / f"{n}.safetensors") for n in ("calib", "dev")}
    o = lib.TextOracle(lib.BF16_DIR, resident=False, round_f16=False)
    toks = sets["calib"] | sets["dev"]
    h = {s: o.embed_ids(t) for s, t in toks.items()}
    layers = o.cfg.num_hidden_layers
    acc = {f"{p}.{w}": [] for p in ("gate_up", "down") for w in ("mean", "out")}
    count = sum(len(t) - 1 for t in sets["calib"].values())
    t0 = time.time()
    for i in range(layers):
        mod = o.layer(i)
        seen = {}
        hooks = [mod.mlp.gate_proj.register_forward_pre_hook(lambda m, a: seen.update(gate_up=a[0])),
                 mod.mlp.down_proj.register_forward_hook(lambda m, a, y: seen.update(down=a[0], y=y))]
        total = {k: 0.0 for k in acc}
        for s in toks:
            h[s] = step(o, mod, i, h[s], V())
            if s in sets["calib"]:
                w = 1 / seen["y"].reshape(len(toks[s]), -1)[1:].double().pow(2).mean(-1, keepdim=True)
                for p in ("gate_up", "down"):
                    x2 = seen[p].reshape(len(toks[s]), -1)[1:].double().pow(2)
                    total[f"{p}.mean"] += x2.sum(0)
                    total[f"{p}.out"] += (x2 * w).sum(0)
        for k, v in total.items():
            acc[k].append((v / count).float().cpu())
        for x in hooks:
            x.remove()
        o.release(i)
        torch.cuda.empty_cache()
        if i % 8 == 0:
            print(f"layer {i} {time.time() - t0:.0f}s", flush=True)
    save_file({k: torch.stack(v) for k, v in acc.items()}, args.out / "h.safetensors", metadata={"tokens": str(count)})
    for k, v in acc.items():
        v = torch.stack(v)
        b = v.reshape(layers, -1, 128)
        print(f"{k}: arithmetic / geometric mean within blocks, median over blocks "
              f"{(b.mean(-1) / b.clamp_min(1e-30).log().mean(-1).exp()).median():.2f}; largest channel / mean, median over layers "
              f"{(v.amax(-1) / v.mean(-1)).median():.1f}")
    head = o.head.w
    for s, ids in sets["dev"].items():
        hn, logits, nll = o.final(h[s]), [], []
        for a in range(0, len(ids), 256):
            lg = o.softcap(torch.cat([hn[a:a + 256] @ head[b:b + 25256].float().T for b in range(0, head.shape[0], 25256)], -1))
            logits.append(lg[(-a) % STRIDE::STRIDE].cpu())
            nx = ids[a + 1:a + 257].to(lib.DEV)
            nll.append(lg.log_softmax(-1)[:len(nx)].gather(1, nx[:, None])[:, 0].cpu())
        save_file({"input_ids": ids, "rows": torch.arange(0, len(ids), STRIDE), "logits": torch.cat(logits), "next_logprob": torch.cat(nll)},
                  args.out / f"{s}.bf16.safetensors")
        print(f"{s}: loss {-torch.cat(nll).mean():.4f}")


def prompts(args):
    sys = next(json.loads(l)["rendered"] for l in open(args.like)).split("<|start|>user")[0]
    with open(args.out / "prompts.jsonl", "w") as f:
        for s, ps in PROMPTS.items():
            for p in ps:
                f.write(json.dumps({"set": s, "rendered": f"{sys}<|start|>user<|message|>{p}<|eot|><|start|>assistant"}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("prompts", "tokens", "run"):
        p = sp.add_parser(c)
        p.add_argument("--out", type=Path, required=True)
        if c == "prompts":
            p.add_argument("--like", required=True, help="a prompt file, for its rendered system message")
        if c == "tokens":
            p.add_argument("--answers", required=True, help="GLIMMER_FIXED_GEN's output for the prompts")
            p.add_argument("--python", default="/usr/lib64/python3.14")
            p.add_argument("--rust", required=True, help="rust-src's library directory")
            p.add_argument("--help-pages", dest="help", default="/usr/share/help")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"prompts": prompts, "tokens": build_tokens, "run": run}[args.cmd](args)


if __name__ == "__main__":
    main()
