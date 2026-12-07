#!/usr/bin/env python3
"""Agentic / chat replay benchmark for grout-server's OpenAI API.

Drives a running server (see scripts/agent_replay.sh, which starts one) with
a multi-turn conversation shaped like a coding agent's:

  system prompt + tool declarations, a task, then turns of
  "model replies (reasoning + tool calls)" -> "tool results of 200-20000
  tokens (file contents, grep output, diffs, JSON, build logs)",

growing until the prompt reaches --target tokens. The client behaves like
pi's openai-completions provider: streaming with include_usage, the
assistant message sent back with `reasoning_content`, text content and tool
calls (arguments as JSON strings), and every tool call answered. Tool
results come from a deterministic schedule (fixed seed, repo sources at a
fixed jj revision), independent of what the model asked for, so the
context grows the same way in every run; only the model's own replies vary.

`--scenario chat` is a shorter single-user chat (questions, a pasted
document, follow-ups, no tools).

Per turn it records prompt / cached / completion tokens, TTFT (request sent
-> first streamed delta), decode time (first delta -> last), the prefix-cache
miss (tokens of the previous prompt + reply that had to be re-prefilled),
and, with --server-log, the server's own line (prefill t/s, SpecStats).
Writes a JSON report (--out) and prints a table and a summary.

Python 3 stdlib only. Example:
  scripts/agent_replay.py --url http://127.0.0.1:8080 --target 200000 \
      --temperature 1 --out target/replay/t1.json
"""

import argparse
import http.client
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# Corpus revision: tool results quote repo files and diffs as of this commit,
# so the context is the same in every checkout that has it.
CORPUS_REV = "bb2af57"
DIFF_REVS = ["01c60af", "9880f18", "c9dcd1e", "244064f"]
CORPUS_FILES = [
    "src/inkling/engine.rs", "src/inkling/dspark.rs", "src/inkling/kernels.rs",
    "src/inkling/dspark_kernels.rs", "src/inkling/ngram.rs", "src/inkling/draft_policy.rs",
    "src/inkling/weights.rs", "src/inkling/config.rs", "src/inkling/simt_gemv.rs",
    "src/server/http.rs", "src/server/parse.rs", "src/server/worker.rs", "src/server/api.rs",
    "src/server/template.rs", "src/server_main.rs", "src/jit_prewarm.rs", "src/main.rs",
    "tests/inkling_mtp.rs", "tests/inkling_sessions.rs", "tests/inkling_prefix_cache.rs",
    "src/inkling/TODO.md", "README.md", "Cargo.toml", "run.sh", "scripts/gpu-run",
]
CHARS_PER_TOKEN = 3.3  # rough, for sizing tool results; usage reports the truth


# ---------------------------------------------------------------- corpus

def _run(cmd):
    try:
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def load_corpus():
    files = {}
    for f in CORPUS_FILES:
        text = _run(["jj", "file", "show", "-r", CORPUS_REV, f])
        if text is None:
            p = REPO / f
            text = p.read_text(errors="replace") if p.exists() else None
        if text:
            files[f] = text
    diffs = [d for d in (_run(["jj", "diff", "--git", "-r", r]) for r in DIFF_REVS) if d]
    if not diffs:
        diffs = ["diff --git a/x b/x\n" + "".join(f"-old line {i}\n+new line {i}\n" for i in range(400))]
    return files, diffs


class ToolResults:
    """Deterministic tool-result generator: sizes 200-20000 tokens, mostly
    small (log-uniform), kinds like a coding agent's tool use."""

    def __init__(self, seed, files, diffs, min_tok, max_tok):
        self.rng = random.Random(seed)
        self.files, self.diffs = files, diffs
        self.names = sorted(files)
        self.min_tok, self.max_tok = min_tok, max_tok

    def size(self):
        lo, hi = math.log(self.min_tok), math.log(self.max_tok)
        return int(math.exp(self.rng.uniform(lo, hi)))

    def _slice(self, text, chars):
        lines = text.splitlines(keepends=True)
        start = self.rng.randrange(max(1, len(lines) // 2))
        out, n, i = [], 0, start
        while n < chars and lines:
            ln = lines[i % len(lines)]
            out.append((i % len(lines), ln))
            n += len(ln)
            i += 1
        return out

    def read(self, tok):
        f = self.rng.choice(self.names)
        rows = self._slice(self.files[f], int(tok * CHARS_PER_TOKEN))
        body = "".join(f"{i + 1:>6}\t{ln}" for i, ln in rows)
        return f"read {f}", body

    def grep(self, tok):
        words = ["fn ", "self.pos", "Result<", "unsafe", "let mut", "pub(super)", "anyhow!", "snapshot",
                 "sampling", "ctx", "rows", "kernel", "draft", "verify"]
        w = self.rng.choice(words)
        out, n = [], 0
        budget = int(tok * CHARS_PER_TOKEN)
        names = self.names[:]
        self.rng.shuffle(names)
        for f in names:
            for i, ln in enumerate(self.files[f].splitlines()):
                if w in ln:
                    s = f"{f}:{i + 1}:{ln}\n"
                    out.append(s)
                    n += len(s)
                    if n >= budget:
                        return f"grep -n '{w}'", "".join(out)
        return f"grep -n '{w}'", "".join(out)

    def diff(self, tok):
        d = self.rng.choice(self.diffs)
        chars = int(tok * CHARS_PER_TOKEN)
        start = self.rng.randrange(max(1, len(d) - chars)) if len(d) > chars else 0
        start = d.rfind("\n", 0, start) + 1
        return "jj diff --git", d[start:start + chars]

    def json(self, tok):
        budget = int(tok * CHARS_PER_TOKEN)
        items, n = [], 0
        while n < budget:
            f = self.rng.choice(self.names)
            lines = self.files[f].splitlines()
            i = self.rng.randrange(len(lines))
            it = {
                "path": f, "line": i + 1, "column": self.rng.randrange(1, 40),
                "severity": self.rng.choice(["warning", "error", "note"]),
                "code": self.rng.choice(["unused_variables", "dead_code", "clippy::needless_range_loop",
                                         "clippy::too_many_arguments", "E0308", "E0599"]),
                "message": lines[i].strip()[:120], "children": [],
            }
            s = json.dumps(it)
            items.append(it)
            n += len(s)
        return "cargo check --message-format=json", json.dumps({"diagnostics": items}, indent=1)

    def log(self, tok):
        budget = int(tok * CHARS_PER_TOKEN)
        out, n = [], 0
        crates = ["serde", "serde_json", "tokio", "axum", "hyper", "minijinja", "tokenizers", "rayon",
                  "half", "anyhow", "clap", "cutile", "cuda-core", "grout"]
        tests = re.findall(r"fn ([a-z_0-9]+)\(", self.files.get("tests/inkling_mtp.rs", "fn a("))
        while n < budget:
            if self.rng.random() < 0.4:
                s = f"   Compiling {self.rng.choice(crates)} v{self.rng.randrange(0, 3)}.{self.rng.randrange(0, 40)}.{self.rng.randrange(0, 20)}\n"
            else:
                t = self.rng.choice(tests) if tests else "t"
                ok = "ok" if self.rng.random() < 0.9 else "FAILED"
                s = f"test {t}_{self.rng.randrange(100)} ... {ok} ({self.rng.uniform(0.01, 30):.2f}s)\n"
            out.append(s)
            n += len(s)
        out.append("\ntest result: ok. 41 passed; 2 failed; 0 ignored; finished in 93.12s\n")
        return "cargo test --release", "".join(out)

    def next(self):
        tok = self.size()
        kind = self.rng.choices(["read", "grep", "diff", "json", "log"], weights=[45, 20, 15, 10, 10])[0]
        what, body = getattr(self, kind)(tok)
        return kind, what, body


# ---------------------------------------------------------------- scenario

SYSTEM = """You are an expert coding assistant operating inside pi, a coding agent harness. You help users by reading files, executing commands, editing code, and writing new files.

Available tools:
- read: Read file contents
- bash: Execute bash commands (ls, grep, find, etc.)
- edit: Make surgical edits to files (find exact text and replace)
- write: Create or overwrite files

Guidelines:
- Use bash for file operations like ls, rg, find
- Use read to examine files before editing. You must use this tool instead of cat or sed.
- Use edit for precise changes (old text must match exactly)
- Use write only for new files or complete rewrites
- When summarizing your actions, output plain text directly - do NOT use cat or bash to display what you did
- Be concise in your responses
- Show file paths clearly when working with files

Current working directory: /home/user/src/grout

# Project Context

Project-specific instructions and guidelines:

## /home/user/src/grout/AGENTS.md

"""

TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read the contents of a file. Supports text files and images. For text files, output is truncated to 2000 lines or 50KB (whichever is hit first). Use offset/limit for large files.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path to the file to read (relative or absolute)"}, "offset": {"type": "number", "description": "Line number to start reading from (1-indexed)"}, "limit": {"type": "number", "description": "Maximum number of lines to read"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Execute a bash command in the current working directory. Returns stdout and stderr. Output is truncated to last 2000 lines or 50KB (whichever is hit first). Optionally provide a timeout in seconds.", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "Bash command to execute"}, "timeout": {"type": "number", "description": "Timeout in seconds (optional, no default timeout)"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "edit", "description": "Edit a file by replacing exact text. The oldText must match exactly (including whitespace). Use this for precise, surgical edits.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path to the file to edit (relative or absolute)"}, "oldText": {"type": "string", "description": "Exact text to find and replace (must match exactly)"}, "newText": {"type": "string", "description": "New text to replace the old text with"}}, "required": ["path", "oldText", "newText"]}}},
    {"type": "function", "function": {"name": "write", "description": "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path to the file to write (relative or absolute)"}, "content": {"type": "string", "description": "Content to write to the file"}}, "required": ["path", "content"]}}},
]

TASK = ("The speculative decoding loop in src/inkling/dspark.rs falls back to plain decoding on prose. "
        "Find where the fallback decision is made, read the relevant code and tests, and propose a small, "
        "concrete edit that makes the fallback probe cheaper. Make the edit with the edit tool, then run the tests.")

LONG_ASK = ("Before you continue, without using any tool: print the complete output of the last tool "
            "call above, verbatim, in one fenced code block, then explain each part of it in detail.")

USER_NUDGES = [
    "Good. Before changing anything else, show me the exact lines you'd edit next and why.",
    "Now check how this interacts with the n-gram drafter; read whatever you need.",
    "Run the tests again and summarize any failures in one paragraph.",
    "Rewrite the helper you just looked at with clearer variable names, using the edit tool.",
    "What would break if max_seq were reached in the middle of a round? Look at the code first.",
]

CHAT_TURNS = [
    "Explain in a few paragraphs how speculative decoding with a draft model works and why it is lossless.",
    "How does that change when sampling at temperature 1 instead of greedy decoding?",
    "Here is a design document I'm reviewing. Summarize its main open problems.\n\n{doc}",
    "Which of those would you tackle first, and why? Keep it short.",
    "Write a short Python function that computes the expected number of accepted tokens per round given a per-token acceptance rate a and draft length k.",
    "Now give me a table of that value for a in {0.5, 0.7, 0.9} and k in {2, 4, 8}.",
    "Thanks. One more question: what's a good way to benchmark this end to end?",
    "Summarize our whole conversation in five bullet points.",
]


# ---------------------------------------------------------------- client

class Client:
    def __init__(self, url, timeout):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname, u.port or 80
        self.timeout = timeout

    def chat(self, body, abort_after=None):
        """Streams one request; returns (message, usage, finish, timings).
        With `abort_after`, closes the connection after that many deltas
        (a user pressing Esc); finish is then "aborted"."""
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        payload = json.dumps(body).encode()
        t0 = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:2000]!r}")
        reasoning, content, calls, usage, finish = [], [], {}, None, None
        t_first = t_last = None
        n_deltas = 0
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if "error" in ev:
                raise RuntimeError(f"server error: {ev['error']}")
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                got = False
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"]); got = True
                if d.get("content"):
                    content.append(d["content"]); got = True
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc["index"], {"id": None, "name": "", "args": []})
                    if tc.get("id"):
                        c["id"] = tc["id"]
                    f = tc.get("function", {})
                    if f.get("name"):
                        c["name"] = f["name"]
                    if f.get("arguments"):
                        c["args"].append(f["arguments"])
                    got = True
                if got:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    n_deltas += 1
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
            if abort_after is not None and n_deltas >= abort_after:
                finish = "aborted"
                break
        t_end = time.perf_counter()
        conn.close()
        msg = {"role": "assistant", "content": "".join(content) or None}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        for c in calls.values():
            # A reply cut off by max_tokens can end inside the arguments;
            # send back what parses (as pi does), else an empty object.
            try:
                json.loads("".join(c["args"]) or "{}")
            except ValueError:
                c["args"] = ["{}"]
        if calls:
            msg["tool_calls"] = [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": "".join(c["args"])}}
                for _, c in sorted(calls.items())
            ]
        t_first = t_first or t_end
        return msg, usage or {}, finish, {"ttft": t_first - t0, "decode": (t_last or t_end) - t_first, "wall": t_end - t0}


# ---------------------------------------------------------------- server log

LOG_RE = re.compile(r"grout-server: prompt (\d+) tok \((\d+) cached, (\d+) prefilled at (\d+) t/s(?: in [\d.]+s)?\), "
                    r"(\d+) generated at ([\d.]+) t/s(.*), finish=(\w+)")


def server_lines(path, start):
    if not path or not os.path.exists(path):
        return []
    with open(path, errors="replace") as f:
        f.seek(start)
        return [m for m in (LOG_RE.search(l) for l in f) if m]


def log_size(path):
    return os.path.getsize(path) if path and os.path.exists(path) else 0


# ---------------------------------------------------------------- main loop

def sampling_body(a, seed):
    body = {}
    if a.temperature is not None:
        body["temperature"] = a.temperature
    if a.top_p is not None:
        body["top_p"] = a.top_p
    if a.seed is not None:
        body["seed"] = seed
    if a.reasoning_effort not in (None, "server"):
        body["reasoning_effort"] = a.reasoning_effort
    return body


def run(a):
    files, diffs = load_corpus()
    client = Client(a.url, a.timeout)
    tools = ToolResults(a.corpus_seed, files, diffs, a.min_result, a.max_result)
    rng = random.Random(a.corpus_seed + 1)
    if a.scenario == "agent":
        agents = files.get("README.md", "")[: a.system_chars]
        messages = [{"role": "system", "content": SYSTEM + agents}, {"role": "user", "content": TASK}]
    else:
        messages = []
    turns = []
    prev_total = None  # previous prompt + completion tokens
    call_no = 0
    t_start = time.perf_counter()
    for turn in range(a.max_turns):
        if a.scenario == "chat":
            if turn >= len(CHAT_TURNS):
                break
            text = CHAT_TURNS[turn]
            if "{doc}" in text:
                text = text.format(doc=files.get("src/inkling/TODO.md", "")[: a.chat_doc_chars])
            messages.append({"role": "user", "content": text})
        body = {"model": "inkling-2-mini", "messages": messages, "stream": True,
                "stream_options": {"include_usage": True}, "max_tokens": a.max_tokens}
        if a.scenario == "agent":
            body["tools"] = TOOLS
        body.update(sampling_body(a, (a.seed or 0) + turn))
        event = None
        if a.abort_every and turn % a.abort_every == a.abort_every - 1:
            # The user asks for something long, watches the reply for a
            # while, aborts it and steers. pi drops aborted assistant
            # messages, so the next prompt is this one plus a user message.
            ask = dict(body, messages=messages + [{"role": "user", "content": LONG_ASK}])
            t_ab = time.perf_counter()
            _, _, fin, tm_ab = client.chat(ask, abort_after=a.abort_after)
            print(f"turn {turn:3d} (aborted after {tm_ab['wall']:.2f}s: {fin})", flush=True)
            messages.append({"role": "user", "content": LONG_ASK})
            messages.append({"role": "user", "content": "Stop, that's not what I need. Continue with the task."})
            body["messages"] = messages
            prev_total, event = None, "abort"
        if a.retry_every and turn % a.retry_every == a.retry_every - 1:
            # A client retry: the same request again (after a dropped
            # connection or a provider error); the first answer is discarded.
            client.chat(body)
            prev_total, event = None, "retry"  # the cache now holds the discarded reply
        log0 = log_size(a.server_log)
        msg, usage, finish, tm = client.chat(body)
        pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        # Tokens of the previous prompt + reply the cache should still hold
        # (the reply's last token, the EOS, is never fed).
        # Tokens the cache should have held but were re-prefilled. After a
        # retry, all but the last prompt token; after an abort, the aborted
        # prompt (all but the two user messages added since; not known
        # exactly, so not counted).
        miss = max(0, (prev_total - 1) - cached) if prev_total else 0
        if event == "retry":
            miss = max(0, pt - 1 - cached)
        rec = {"turn": turn, "prompt": pt, "cached": cached, "prefilled": pt - cached, "completion": ct,
               "miss": miss, "finish": finish, **{k: round(v, 4) for k, v in tm.items()},
               "tool_calls": len(msg.get("tool_calls", [])), "event": event}
        time.sleep(0.05)
        sl = server_lines(a.server_log, log0)
        if sl:
            m = sl[-1]
            rec["srv_pp_tps"] = int(m.group(4))
            rec["srv_tg_tps"] = float(m.group(6))
            rec["srv_spec"] = m.group(7).lstrip(", ")
        turns.append(rec)
        prev_total = pt + ct
        dec_tps = (ct - 1) / tm["decode"] if tm["decode"] > 0 and ct > 1 else 0.0
        print(f"turn {turn:3d} prompt {pt:7d} cached {cached:7d} new {pt - cached:6d} miss {miss:6d} "
              f"gen {ct:5d} ttft {tm['ttft']:6.2f}s dec {dec_tps:6.1f} t/s wall {tm['wall']:6.2f}s "
              f"{finish} calls {rec['tool_calls']}" + (f" [{event}]" if event else ""), flush=True)
        messages.append(msg)
        if a.scenario == "chat":
            continue
        if pt + ct >= a.target:
            break
        # Tool results (one per call) or, without calls, a user turn with
        # another result pasted in. Every ~nudge_every turns, a user nudge.
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                kind, what, out = tools.next()
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
                call_no += 1
        else:
            kind, what, out = tools.next()
            messages.append({"role": "user", "content": f"Output of `{what}`:\n\n{out}"})
        if turn % a.nudge_every == a.nudge_every - 1:
            # A user message after tool results (pi allows steering).
            messages.append({"role": "user", "content": rng.choice(USER_NUDGES)})
    total = time.perf_counter() - t_start
    return summarize(a, turns, total)


def summarize(a, turns, total):
    s = {
        "turns": len(turns),
        "final_prompt": turns[-1]["prompt"] if turns else 0,
        "wall_s": round(total, 2),
        "ttft_s": round(sum(t["ttft"] for t in turns), 2),
        "decode_s": round(sum(t["decode"] for t in turns), 2),
        "prefilled": sum(t["prefilled"] for t in turns),
        "generated": sum(t["completion"] for t in turns),
        "miss_tokens": sum(t["miss"] for t in turns),
        "miss_turns": sum(1 for t in turns if t["miss"] > 0),
        "length_finishes": sum(1 for t in turns if t["finish"] == "length"),
    }
    s["prefill_tps"] = round(s["prefilled"] / max(s["ttft_s"], 1e-9), 1)
    gen_steps = sum(max(0, t["completion"] - 1) for t in turns)
    s["decode_tps"] = round(gen_steps / max(s["decode_s"], 1e-9), 1)
    ev = [t for t in turns if t["event"]]
    if ev:
        s["event_turns"] = len(ev)
        s["event_ttft_s"] = round(sum(t["ttft"] for t in ev), 2)
        s["event_prefilled"] = sum(t["prefilled"] for t in ev)
    ttfts = sorted(t["ttft"] for t in turns)
    if ttfts:
        s["ttft_median_s"] = round(ttfts[len(ttfts) // 2], 3)
        s["ttft_max_s"] = round(ttfts[-1], 3)
    print("summary: " + json.dumps(s))
    out = {"args": vars(a), "summary": s, "turns": turns}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--scenario", choices=["agent", "chat"], default="agent")
    p.add_argument("--target", type=int, default=200000, help="stop once prompt + reply reaches this many tokens")
    p.add_argument("--max-turns", type=int, default=400)
    p.add_argument("--max-tokens", type=int, default=4096, help="max_tokens per request")
    p.add_argument("--temperature", type=float, default=1.0, help="request temperature (0 = greedy); pi sends 1")
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--seed", type=int, default=1, help="request seed base (turn i uses seed+i); -1 for none")
    p.add_argument("--reasoning-effort", default="server",
                   help="request reasoning_effort, e.g. medium (pi's default thinking level); server (default) sends none")
    p.add_argument("--corpus-seed", type=int, default=7, help="tool-result schedule seed")
    p.add_argument("--min-result", type=int, default=200, help="smallest tool result, tokens (approx.)")
    p.add_argument("--max-result", type=int, default=20000, help="largest tool result, tokens (approx.)")
    p.add_argument("--system-chars", type=int, default=12000, help="AGENTS.md text in the system prompt")
    p.add_argument("--chat-doc-chars", type=int, default=40000)
    p.add_argument("--abort-every", type=int, default=0,
                   help="every N turns: ask for a long answer, abort it after --abort-after deltas, steer")
    p.add_argument("--abort-after", type=int, default=2500)
    p.add_argument("--retry-every", type=int, default=0,
                   help="every N turns send the request twice (a client retry); the second is measured")
    p.add_argument("--nudge-every", type=int, default=6)
    p.add_argument("--server-log", default=None, help="server stderr log, to attach its per-request line")
    p.add_argument("--timeout", type=float, default=600, help="per-request timeout, s")
    p.add_argument("--out", default=None, help="JSON report path")
    a = p.parse_args()
    if a.seed is not None and a.seed < 0:
        a.seed = None
    run(a)


if __name__ == "__main__":
    main()
