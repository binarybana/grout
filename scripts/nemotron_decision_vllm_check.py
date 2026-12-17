#!/usr/bin/env python3
"""Black-box end-to-end check: NVIDIA's vLLM image serving the NVFP4 checkpoint vs the P0 quant oracle.

Starts `vllm/vllm-openai:nemotron-3.5-decision-8b` (podman, CDI GPU, local checkpoint mounted read-only, offline),
sends the shared test-case requests to `/v1/systemone`, records per-question option probabilities, stops the
container, and compares against the oracle sidecars (`<ref>/{dequant_f16,emulated}/<name>.json`) and the BF16
reference (`<ref>/bf16/<name>.json`) when present.

Run under the GPU lock (the container is outside gpu-run's cgroup, so it gets its own --memory cap and is always
stopped in `finally`):
  gpu-run -m "nemo Q vllm check" -M 4 -- python3 scripts/nemotron_decision_vllm_check.py
"""

import argparse
import gzip
import importlib.util
import json
import math
import subprocess
import sys
import time
import os
import urllib.request
from pathlib import Path

IMAGE = "docker.io/vllm/vllm-openai:nemotron-3.5-decision-8b"
REPO = Path(__file__).resolve().parent.parent
# Env overrides, else next to the repo (`<repo>/../hf_models/...`).
CKPT = Path(os.environ.get("GROUT_NEMO_MODEL", REPO.parent / "hf_models" / "nemotron_decision_8b_nvfp4"))
REF = Path(os.environ.get("GROUT_NEMO_REF", REPO.parent / "hf_models" / "nemotron_decision_ref"))
CASES = REPO / "testdata/nemotron_decision/cases"
PROMPT_SCRIPT = REPO / "scripts/decision_prompt_reference.py"
NAME = "nemoq-vllm"
SERVED = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"


def load_resolver(path):
    spec = importlib.util.spec_from_file_location("decision_prompt_reference", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.resolved_request


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start(max_len, port, batch_invariant):
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    cmd = ["podman", "run", "-d", "--name", NAME, "--device", "nvidia.com/gpu=all", "--security-opt",
           "label=disable", "--shm-size=1g", "--memory=20g", "--memory-swap=20g", "-p", f"127.0.0.1:{port}:8000",
           "-v", f"{CKPT}:/model:ro", "-e", "HF_HUB_OFFLINE=1", "-e", "VLLM_NO_USAGE_STATS=1"]
    if batch_invariant:
        cmd += ["-e", "VLLM_BATCH_INVARIANT=1"]
    cmd += [IMAGE, "/model", "--served-model-name", SERVED, "--host", "0.0.0.0", "--port", "8000",
            "--max-model-len", str(max_len), "--max-num-batched-tokens", str(max_len),
            "--gpu-memory-utilization", "0.80", "--max-num-seqs", "4"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stderr)
    digest = subprocess.run(["podman", "image", "inspect", IMAGE, "--format", "{{.Digest}}"], capture_output=True,
                            text=True).stdout.strip()
    return digest


def wait_ready(port, timeout=1200):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = subprocess.run(["podman", "inspect", NAME, "--format", "{{.State.Running}}"], capture_output=True,
                            text=True).stdout.strip()
        if st != "true":
            raise RuntimeError("container exited:\n" + subprocess.run(["podman", "logs", "--tail", "60", NAME],
                                                                       capture_output=True, text=True).stderr)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError("vLLM did not become ready")


def kl(p, q):
    return sum(a * (math.log(max(a, 1e-30)) - math.log(max(b, 1e-30))) for a, b in zip(p, q))


PREPARED = CASES.parent / "prepared"


def oracle_probs(mode, name):
    """{question name: {option: prob}} from a dump sidecar + the prepared reads (option names)."""
    side = REF / mode / f"{name}.json"
    prep = sorted(PREPARED.glob(f"{name}.json*"))
    if not side.exists() or not prep:
        return None
    op = gzip.open if prep[0].suffix == ".gz" else open
    with op(prep[0], "rt") as f:
        reads = json.load(f)["reads"]
    meta = {m["read"]: m for m in json.loads(side.read_text())["reads"]}
    out = {}
    for ri, r in enumerate(reads):
        if ri not in meta or "probs" not in meta[ri]:
            continue
        for q, pv in zip(r["questions"], meta[ri]["probs"]):
            if len(set(q["options"])) != len(q["options"]):
                continue
            out[q["name"]] = dict(zip(q["options"], pv))
    return out


def vllm_probs(answer):
    p = answer.get("probabilities")
    if not isinstance(p, dict):
        return None
    if answer.get("type") == "noul" or set(p) == {"yes", "no"}:
        p = {"true": p.get("yes"), "false": p.get("no")}
    return {k: float(v) for k, v in p.items()}


def compare(results, out_path):
    rows = {}
    for name, res in results.items():
        if "error" in res:
            continue
        for mode in ("bf16", "dequant_f16", "emulated"):
            ora = oracle_probs(mode, name)
            if not ora:
                continue
            for qn, va in res["answers"].items():
                v = vllm_probs(va)
                o = ora.get(qn)
                if v is None or o is None or set(v) != set(o):
                    continue
                keys = list(o)
                p1, p2 = [v[k] for k in keys], [o[k] for k in keys]
                rows.setdefault(mode, []).append(dict(
                    case=name, q=qn, kl=kl(p1, p2), prob_max_abs=max(abs(a - b) for a, b in zip(p1, p2)),
                    top1=int(max(range(len(p1)), key=p1.__getitem__) == max(range(len(p2)), key=p2.__getitem__))))
    summ = {}
    for mode, r in rows.items():
        kls = sorted(x["kl"] for x in r)
        summ[mode] = dict(n=len(r), kl_mean=sum(kls) / len(kls), kl_median=kls[len(kls) // 2], kl_max=kls[-1],
                          prob_max_abs=max(x["prob_max_abs"] for x in r), top1=sum(x["top1"] for x in r) / len(r))
    json.dump(dict(summary=summ, rows=rows), open(out_path, "w"), indent=1)
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--max-len", type=int, default=32769)
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--out", type=Path, default=REF / "vllm")
    ap.add_argument("--batch-invariant", action="store_true")
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.compare_only:
        results = json.loads((a.out / "results.json").read_text())["results"]
        compare(results, a.out / "compare.json")
        return
    resolve = load_resolver(PROMPT_SCRIPT)
    cases = []
    for p in sorted(CASES.glob("*.json")):
        c = json.loads(p.read_text())
        if a.names and c["name"] not in a.names:
            continue
        if c["name"].startswith("err_") or "error" in c.get("tags", []):
            continue
        cases.append(c)
    digest = start(a.max_len, a.port, a.batch_invariant)
    results = {}
    try:
        ready = wait_ready(a.port)
        print(f"vLLM ready after {ready:.0f}s, image digest {digest}", flush=True)
        for c in cases:
            req = resolve(c)
            if not isinstance(req, dict) or "questions" not in req:
                results[c["name"]] = dict(error="no resolvable request")
                continue
            body = dict(model=SERVED, state=req["state"], questions=req["questions"])
            if c.get("layout") == "throughput":
                body["read_kwargs"] = {"decision_attention_layout": "state_sees_no_questions"}
            t0 = time.time()
            try:
                r = post(f"http://127.0.0.1:{a.port}/v1/systemone", body)
                results[c["name"]] = dict(answers=r.get("answers", {}), usage=r.get("usage"),
                                          seconds=time.time() - t0)
                (a.out / "results_partial.json").write_text(json.dumps(results))
                print(c["name"], f"{time.time() - t0:.2f}s",
                      {k: v.get("probabilities") for k, v in r.get("answers", {}).items()}, flush=True)
            except Exception as e:  # noqa: BLE001
                body = getattr(e, "read", lambda: b"")()
                results[c["name"]] = dict(error=f"{e} {body[:300]!r}")
                print(c["name"], "ERROR", results[c["name"]]["error"], flush=True)
    finally:
        logs = subprocess.run(["podman", "logs", "--tail", "200", NAME], capture_output=True, text=True)
        (a.out / "vllm_container.log").write_text(logs.stdout + logs.stderr)
        subprocess.run(["podman", "stop", "-t", "10", NAME], capture_output=True)
        subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    (a.out / "results.json").write_text(json.dumps(dict(image=IMAGE, digest=digest, max_len=a.max_len,
                                                        batch_invariant=a.batch_invariant, results=results),
                                                   indent=1))
    compare(results, a.out / "compare.json")


if __name__ == "__main__":
    main()
