"""Prompt set for measuring drafted decoding: 6 categories x 4 prompts, as JSON lines `{"set", "rendered"}` (the full
template text) for `GLIMMER_SPEC_PROMPT_FILE` of tests/glimmer_spec_model.rs. Not for tuning the draft policy.

    python glimmer_dflash_prompts.py OUT.jsonl      # no GPU; needs the target tokenizer and the local corpora
"""
import json
import sys
from pathlib import Path

import glimmer_ref_lib as lib
from glimmer_reference import CORPORA, chat_ids


def tool(name, desc, **props):
    params = {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
              "required": list(props)}
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


TOOLS = [tool("grep", "Search files for a regular expression", pattern="Regular expression", path="Directory"),
         tool("read_file", "Read a text file", path="File path"),
         tool("edit_file", "Replace text in a file", path="File path", old="Exact text to replace", new="New text"),
         tool("run", "Run a shell command and return its output", command="Command line"),
         tool("get_weather", "Weather forecast", city="City name", date="Date, YYYY-MM-DD")]

USER = {
    "code": ("low", [
        "Write a Python class for an interval tree with insert, delete and overlap queries. Include type hints and a test.",
        "Write a Rust iterator adapter that yields overlapping windows of a slice as owned Vecs, with unit tests.",
        "Write a SQL schema for a library lending system and the five queries a librarian would run most often.",
        "Write a TypeScript React hook that debounces a search box and cancels stale requests. Show an example component."]),
    "chat": ("low", [
        "I have three days in Lisbon in March with two kids. What should we do?",
        "What is the difference between TCP and UDP, and when would I choose each?",
        "My sourdough comes out dense every time. What are the likely causes and how do I narrow them down?",
        "Can you explain how a mortgage refinance works and when it is worth it?"]),
    "prose": ("low", [
        "Write the opening of a short story about a lighthouse keeper who finds a letter.",
        "Write a wry personal essay about inheriting a piano that nobody in the family can play.",
        "Write a scene in which two estranged sisters meet at a ferry terminal. Mostly dialogue.",
        "Describe a thunderstorm over a desert town in the voice of an old radio announcer."]),
    "reasoning": ("high", [
        "How many positive integers below 1000 are divisible by 7 but contain no digit 7? Show the reasoning.",
        "Five people sit in a row. Ana is not at an end, Ben is directly left of Cal, Dee is at an end, Eli is not next "
        "to Ana. List every possible order.",
        "A tank fills through one pipe in 4 hours and drains through another in 6. The drain opens one hour after the "
        "fill starts. When is the tank full?",
        "Prove that the product of any four consecutive integers is one less than a perfect square."]),
}

TOOL_CHATS = [
    "Find every TODO under src/, then open the first file that has one and tell me what it is about.",
    "Compare tomorrow's weather in Oslo, Madrid and Athens (today is 2026-12-18) and tell me where to go for a run.",
    None,
    None,
]


def tool_result_chat(question, name, args, result):
    """A chat that has already made one call, so the model continues from its result."""
    call = {"type": "function", "id": "call_0", "function": {"name": name, "arguments": args}}
    return [{"role": "user", "content": question}, {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_0", "name": name, "content": result}]


def main():
    tok = lib.tokenizer()
    code = (CORPORA / "grout_code.txt").read_text()
    items = [(s, chat_ids(tok, [{"role": "user", "content": q}], reasoning_effort=e)) for s, (e, qs) in USER.items() for q in qs]
    asks = ["Copy the first function above verbatim, then explain it.", "Add doc comments to every function above and print the result.",
            "Find the most likely bug in this code and show a minimal patch.", "Rewrite the longest function above to be easier to read."]
    for i, ask in enumerate(asks):
        part = code[i * 40000:][:9000]
        items.append(("long_code", chat_ids(tok, [{"role": "user", "content": f"{part}\n\n{ask}"}], reasoning_effort="low")))
    chats = [[{"role": "user", "content": q}] for q in TOOL_CHATS if q]
    chats.append(tool_result_chat("Fix the failing test in this repository.", "run", {"command": "pytest -x"},
                                  "FAILED tests/test_cart.py::test_total - assert 30 == 27.0\n  cart.py:14: total = sum(i.price * i.qty for "
                                  "i in self.items)\n  test_cart.py:9: cart = Cart(discount=0.1)"))
    chats.append(tool_result_chat("What does parse_row do, and is it safe on empty lines?", "read_file", {"path": "src/csv.py"},
                                  "import re\n\nQUOTED = re.compile(r'\"([^\"]*)\"')\n\ndef parse_row(line, sep=','):\n    "
                                  "cells = []\n    for raw in line.rstrip('\\n').split(sep):\n        m = QUOTED.fullmatch(raw.strip())\n"
                                  "        cells.append(m.group(1) if m else raw.strip())\n    head, *rest = cells\n    "
                                  "return head, [float(x) for x in rest]\n"))
    items += [("tools", chat_ids(tok, c, tools=TOOLS, reasoning_effort="low")) for c in chats]
    with Path(sys.argv[1]).open("w") as f:
        for s, ids in items:
            text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            assert tok.encode(text, add_special_tokens=False) == list(ids), f"{s}: the text does not tokenize back"
            assert len(ids) + 512 <= 4096, f"{s}: {len(ids)} tokens"
            print(f"{s:10s} {len(ids):5d} tokens")
            f.write(json.dumps({"set": s, "rendered": text}) + "\n")


if __name__ == "__main__":
    main()
