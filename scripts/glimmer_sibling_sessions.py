#!/usr/bin/env python3
"""Recorded pi agent sessions as OpenAI-style chats, the contexts of examples/glimmer_sibling_ranks.rs.

    python3 scripts/glimmer_sibling_sessions.py OUT.jsonl

The output holds private session content: keep it outside the repository (~/.cache/grout-glimmer/agentic/).
pi does not record its system prompt or tool declarations, so both are stand-ins (the tools are the names and argument
keys the session used). Images are dropped. One line per session: {"doc", "tools", "messages"}.
"""

import glob
import hashlib
import json
import os
import sys

SYSTEM = (
    "You are an expert coding assistant working in the user's repository. Use the tools to read and search files, run "
    "commands and edit code. Think before acting, keep changes small, and report what you did."
)
MIN_CHARS = 25_000  # about 8K tokens


def text_of(content):
    if isinstance(content, str):
        return content
    return "".join(c.get("text", "") for c in content or [] if c.get("type") == "text")


def convert(path):
    messages, tools = [], {}
    for line in open(path):
        v = json.loads(line)
        if v.get("type") == "compaction":
            messages = [{"role": "user", "content": "Summary of the work so far:\n" + v.get("summary", "")}]
            continue
        m = v.get("message")
        if v.get("type") != "message" or not m:
            continue
        role = m.get("role")
        if role == "user":
            messages.append({"role": "user", "content": text_of(m.get("content"))})
        elif role == "assistant":
            out = {"role": "assistant", "content": text_of(m.get("content"))}
            think = "".join(c.get("thinking", "") for c in m.get("content") or [] if c.get("type") == "thinking")
            if think:
                out["reasoning_content"] = think
            calls = []
            for c in m.get("content") or []:
                if c.get("type") != "toolCall":
                    continue
                args = c.get("arguments") or {}
                keys = tools.setdefault(c["name"], {})
                for k, a in args.items():
                    keys.setdefault(k, {str: "string", bool: "boolean", int: "integer", float: "number", list: "array"}.get(type(a), "object"))
                calls.append({"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(args)}})
            if calls:
                out["tool_calls"] = calls
            if out["content"] or think or calls:
                messages.append(out)
        elif role == "toolResult":
            messages.append({"role": "tool", "tool_call_id": m.get("toolCallId"), "name": m.get("toolName"), "content": text_of(m.get("content"))})
    decls = [
        {"type": "function", "function": {"name": n, "description": f"The {n} tool.", "parameters": {
            "type": "object", "properties": {k: {"type": t} for k, t in ks.items()}}}}
        for n, ks in sorted(tools.items())
    ]
    return [{"role": "system", "content": SYSTEM}] + messages, decls


def main():
    out = sys.argv[1]
    seen, n = set(), 0
    with open(out, "w") as f:
        for path in sorted(glob.glob(os.path.expanduser("~/.pi/agent/sessions/*/*.jsonl"))):
            messages, tools = convert(path)
            if not tools or sum(len(json.dumps(m)) for m in messages) < MIN_CHARS:
                continue
            # Forked sessions share their beginning: one of them only.
            head = hashlib.sha256(json.dumps(messages[1:4]).encode()).hexdigest()
            if head in seen:
                continue
            seen.add(head)
            f.write(json.dumps({"doc": hashlib.sha256(path.encode()).hexdigest()[:12], "tools": tools, "messages": messages}) + "\n")
            n += 1
    print(f"{n} sessions -> {out}")


if __name__ == "__main__":
    main()
