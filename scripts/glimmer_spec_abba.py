#!/usr/bin/env python3
"""Plain decoding against speculation through grout-server, ABBA: four server starts, the same requests each time.

  scripts/glimmer_spec_abba.py SERVER_BINARY OUT.json {plain|spec} [--kinds chat code tools 30k 100k] [--kv f16]   one server start
  scripts/glimmer_spec_abba.py --report A1.json B1.json B2.json A2.json [--formats]

`--formats`: A and B are two KV formats, whose texts may differ (and with them the acceptance of drafts: compare plain
decoding for the cost of a step).

One start per call keeps a GPU hold short. Default sampling (nothing sent but a seed). Decode speed is the time from the
first to the last streamed delta; texts of the same request must be equal in all four runs.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time

import glimmer_server_e2e as e2e

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
TOOL = {"type": "function", "function": {"name": "read_file", "description": "Reads a file of the project.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}


def code(tokens):
    """Source text of this repository, about `tokens` long (3.2 characters a token)."""
    text = ""
    for f in ["engine", "attn", "kv", "spec", "dflash", "simt_gemv", "vision_encoder"]:
        text += open(f"{ROOT}/src/glimmer/{f}.rs").read()
    return (text * 3)[: int(tokens * 3.2)]


def requests():
    call = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "src/kv.rs"})}}
    return {
        "chat": ([e2e.user("My sourdough is always dense. What should I check first, and why?")], {}),
        "code": ([e2e.user("Write a Rust function that merges overlapping intervals, with unit tests.")], {}),
        "tools": ([e2e.user("Read src/kv.rs and tell me what `begin_block` guarantees. Then read the file that calls it."), {"role": "assistant", "tool_calls": [call]},
                   {"role": "tool", "tool_call_id": "c1", "content": open(f"{ROOT}/src/glimmer/kv.rs").read()[:9000]}], {"tools": [TOOL]}),
        "30k": ([e2e.user(code(30000) + "\n\nExplain how a block of tokens goes through this code, step by step.")], {}),
        "100k": ([e2e.user(code(100000) + "\n\nExplain how a block of tokens goes through this code, step by step.")], {}),
    }


def run(args):
    port = random.randrange(20000, 40000)
    flags = ["--no-mtp"] if args.mode == "plain" else ["--mtp"]
    flags += ["--kv-dtype", args.kv] if args.kv else []
    log = open(args.out + ".srv.log", "w")
    srv = subprocess.Popen([args.server, "--model", f"{ROOT}/../hf_models/muse_glimmer_1_5_nvfp4", "--port", str(port), *flags], stdout=log, stderr=log)
    try:
        e2e.ARGS = argparse.Namespace(url=f"http://127.0.0.1:{port}", timeout=200)
        for _ in range(600):
            try:
                if e2e.call("GET", "/health")[0] == 200:
                    break
            except OSError:
                pass
            if srv.poll() is not None:
                sys.exit(f"the server ended, see {args.out}.srv.log")
            time.sleep(0.1)
        out = {}
        for k, (messages, kw) in requests().items():
            if k not in args.kinds:
                continue
            body = {"messages": messages, "seed": 11, "max_tokens": args.max_tokens, **kw}
            # `stream` sends temperature 0 unless told otherwise.
            r = e2e.stream(messages, temperature=None, **{x: y for x, y in body.items() if x != "messages"})
            n = r["usage"]["completion_tokens"]
            out[k] = {"prompt": r["usage"]["prompt_tokens"], "tokens": n, "ttft": r["ttft"], "rate": (n - 1) / (r["total"] - r["ttft"]), "text": r["message"]}
            print(args.mode, k, {x: y for x, y in out[k].items() if x != "text"}, flush=True)
        json.dump(out, open(args.out, "w"))
    finally:
        srv.terminate()
        srv.wait()


def report(files, formats):
    a1, b1, b2, a2 = (json.load(open(f)) for f in files)
    bad = 0
    for k in a1:
        rs = [x[k] for x in (a1, b1, b2, a2)]
        if formats:
            (ra, ta), (rb, tb) = (((x["rate"] + y["rate"]) / 2, (x["ttft"] + y["ttft"]) / 2) for x, y in ((rs[0], rs[3]), (rs[1], rs[2])))
            print(f"{k:6} prompt {rs[0]['prompt']:6}  A {rs[0]['rate']:.1f} {rs[3]['rate']:.1f}  B {rs[1]['rate']:.1f} {rs[2]['rate']:.1f} tok/s  B/A {rb / ra:.3f}  first token A {ta:.2f}  B {tb:.2f} s  B/A {tb / ta:.3f}")
            continue
        same = all(json.dumps(r["text"]) == json.dumps(rs[0]["text"]) or {**r["text"], "tool_calls": None} == {**rs[0]["text"], "tool_calls": None} for r in rs)
        plain, spec = (rs[0]["rate"] + rs[3]["rate"]) / 2, (rs[1]["rate"] + rs[2]["rate"]) / 2
        bad += not same
        print(f"{k:6} prompt {rs[0]['prompt']:6}  {rs[0]['tokens']:4} tok  plain {rs[0]['rate']:.1f} {rs[3]['rate']:.1f}  spec {rs[1]['rate']:.1f} {rs[2]['rate']:.1f}  ratio {spec / plain:.2f}  text {'equal' if same else 'DIFFERS'}")
    sys.exit(bad > 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", nargs=4)
    p.add_argument("--formats", action="store_true")
    p.add_argument("--kv", help="--kv-dtype of the server")
    p.add_argument("server", nargs="?")
    p.add_argument("out", nargs="?")
    p.add_argument("mode", nargs="?", choices=["plain", "spec"])
    p.add_argument("--kinds", nargs="+", default=["chat", "code", "tools", "30k", "100k"])
    p.add_argument("--max-tokens", type=int, default=500)
    args = p.parse_args()
    report(args.report, args.formats) if args.report else run(args)


if __name__ == "__main__":
    main()
