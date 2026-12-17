"""Packed-mode (shared-state) reference cases and dumps for Nemotron-3.5-Decision-8B (PLAN P5, agent T).

Builds large realistic shared-state reads (state 8K/24K + 8/32 questions of ~200 tokens each, both shared layouts)
with agent P's upstream `prepare_decisions` path, then dumps them with the BF16 reference (agent R) and the
dequant_f16 quant oracle (agent Q), alongside agent P's small throughput cases.

  prepare   (CPU) -> testdata/nemotron_decision/prepared_packed/<name>.json.gz (embeds the request)
  bf16      (GPU) -> /home/jason/src/hf_models/nemotron_decision_ref/bf16_packed/
  dequant   (GPU) -> /home/jason/src/hf_models/nemotron_decision_ref/dequant_f16_packed/

Run (env python; one model load per process):
  PY=~/.cache/uv/environments-v2/qwen4-kld-reference-a54030ffb7bca06c/bin/python
  $PY scripts/nemotron_decision_packed_reference.py prepare
  flock /tmp/ram.lock gpu-run -m "nemo T packed bf16" -M 12 -- $PY scripts/nemotron_decision_packed_reference.py bf16
  flock /tmp/ram.lock gpu-run -m "nemo T packed dq" -M 12 -- $PY scripts/nemotron_decision_packed_reference.py dequant

Attention memory: upstream's SDPA path builds a dense [T, T] bool mask; SDPA (efficient backend) turns it into an
additive bias. That is O(T^2) *bytes* (T=30.4K: ~0.9 GB bool + ~1.8 GB bias), not a [heads, T, T] score tensor;
peak extra GPU memory is recorded per read in the sidecar (`peak_extra_bytes`). Reads are capped at 32768 tokens.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_prompt_reference as dpr  # noqa: E402
import nemotron_decision_reference as ndr  # noqa: E402

REPO = HERE.parent
OWN_PREPARED = REPO / "testdata/nemotron_decision/prepared_packed"
P_PREPARED = REPO / "testdata/nemotron_decision/prepared"
P_THROUGHPUT = ["card_pipeline_throughput", "card_pipeline_all_questions", "tp_20_questions",
                "tp_all_questions_multi", "tp_long_state_4q", "tp_multi_question"]
REF = ndr.REF_DIR

KINDS = ["choice", "score", "noul"]


def question(kind: str, seed: int, words: int) -> dict:
    q = copy.deepcopy(dpr.Q_BY_KIND[kind])
    q["instructions"] = q["instructions"] + " Context: " + dpr.fill_text(seed, words, 0)
    return q


def packed_request(state_words: int, n_questions: int, q_words: int, seed: int) -> dict:
    qs = {f"q{i:02d}": question(KINDS[i % 3], seed + 1 + i, q_words) for i in range(n_questions)}
    return {"state": {"log": dpr.fill_text(seed, state_words, 0)}, "questions": qs}


# (name, state words, questions, words per question, seed). ~1.17 tokens/word for the filler; each question block
# is ~200 tokens (template ~60-80 + instructions).
SPECS = [
    ("pk_8k_8q", 7000, 8, 110, 9001),
    ("pk_24k_32q", 20500, 32, 110, 9101),
    ("pk_1k_4q", 850, 4, 110, 9201),
]
LAYOUTS = {"none": "state_sees_no_questions", "all": "state_sees_all_questions"}


def cmd_prepare():
    du, tok, cfg = dpr.load_upstream()
    OWN_PREPARED.mkdir(parents=True, exist_ok=True)
    for base, sw, nq, qw, seed in SPECS:
        req = packed_request(sw, nq, qw, seed)
        for suffix, layout in LAYOUTS.items():
            name = f"{base}_{suffix}"
            case = {"name": name, "layout": "throughput", "decision_attention_layout": layout, "request": req}
            p = dpr.prepare_case(du, tok, cfg, case, {})
            if "error" in p:
                raise SystemExit(f"{name}: {p['error']}")
            p["request"] = req
            p["tags"] = ["throughput", "packed", "synthetic"]
            (r,) = p["reads"]
            m = r["mask"]
            blocks = [b - a for a, b in m["question_blocks"]]
            ndr.write_json(OWN_PREPARED / f"{name}.json.gz", p)
            print(f"{name}: T={len(r['ids'])} S={m['state_length']} q_blocks min/max={min(blocks)}/{max(blocks)} "
                  f"options={sum(len(q['label_ids']) for q in r['questions'])}", flush=True)


def files():
    own = ndr.prepared_files([OWN_PREPARED])
    theirs = ndr.prepared_files([P_PREPARED], P_THROUGHPUT)
    return theirs + own


def cmd_bf16(args):
    import time

    import torch

    t0 = time.perf_counter()
    model, tok = ndr.load_model()
    print(f"loaded in {time.perf_counter() - t0:.1f}s, GPU alloc {torch.cuda.memory_allocated() / 2**30:.2f} GiB",
          flush=True)
    out = REF / "bf16_packed"
    for f in files():
        if args.names and f.name.split(".json")[0] not in args.names:
            continue
        ndr.dump_case(model, ndr.load_prepared(f), out, skip_existing=args.skip_existing, tok=tok, prepared_path=f)


def cmd_dequant(args):
    import time

    import torch

    import nemotron_decision_quant_oracle as nqo

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.perf_counter()
    with torch.inference_mode():
        model = nqo.build_model()
    print(f"built in {time.perf_counter() - t0:.1f}s", flush=True)
    stage = REF / "_packed_stage"
    fs = [f for f in files() if not args.names or f.name.split(".json")[0] in args.names]
    nqo.dump_cases(model, fs, ["dequant_f16"], "main", stage, skip_existing=args.skip_existing)
    dst = REF / "dequant_f16_packed"
    dst.mkdir(parents=True, exist_ok=True)
    for p in (stage / "dequant_f16").iterdir():
        p.replace(dst / p.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "bf16", "dequant"])
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    if a.cmd == "prepare":
        cmd_prepare()
    elif a.cmd == "bf16":
        cmd_bf16(a)
    else:
        cmd_dequant(a)


if __name__ == "__main__":
    main()
