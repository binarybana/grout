# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "transformers",
#   "jinja2",
#   "tokenizers",
# ]
# ///
"""Golden chat-template renderings for grout's server (src/server/template.rs).

Renders a set of conversations with transformers' own `apply_chat_template`
(the reference jinja2 environment) and writes inputs, rendered prompts and
token ids to src/server/testdata/chat_template_cases.json, which
`cargo test --lib server::` compares against.

    uv run scripts/chat_template_reference.py --model ../hf_models/inkling_2_mini
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command"},
                "timeout": {"type": "number"},
            },
            "required": ["command"],
        },
    },
}
READ = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a file. Unicode: café ✓",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
}

CASES = [
    {"name": "single_user", "messages": [{"role": "user", "content": "Hello!"}]},
    {
        "name": "system_effort_low",
        "messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Hi"}],
        "kwargs": {"reasoning_effort": "low"},
    },
    {
        "name": "effort_none_numeric",
        "messages": [{"role": "user", "content": "Hi"}],
        "kwargs": {"reasoning_effort": 0.0},
    },
    {
        "name": "tools_and_tool_round_trip",
        "tools": [BASH, READ],
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "List files, then read README.md"},
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "I should list the files first.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": {"timeout": 10, "command": "ls -la"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "README.md\nsrc\n"},
            {
                "role": "assistant",
                "content": "Now reading it.",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "read", "arguments": {"path": "README.md"}},
                    },
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {"name": "bash", "arguments": {"command": "echo \"hi\" | tr a-z A-Z", "nested": {"z": 1, "a": [1, 2]}}},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_2", "content": [{"type": "text", "text": "# grout\n"}]},
            {"role": "tool", "tool_call_id": "call_3", "content": "HI"},
            {"role": "assistant", "content": "Done. Résumé: ✓", "reasoning_content": "All good."},
            {"role": "user", "content": [{"type": "text", "text": "thanks"}, {"type": "text", "text": "bye"}]},
        ],
        "kwargs": {"reasoning_effort": "high"},
    },
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=str(Path(__file__).parent.parent / "src/server/testdata/chat_template_cases.json"))
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    out = []
    for case in CASES:
        text = tok.apply_chat_template(
            case["messages"],
            tools=case.get("tools"),
            tokenize=False,
            add_generation_prompt=True,
            **case.get("kwargs", {}),
        )
        ids = tok(text, add_special_tokens=False)["input_ids"]
        out.append({**case, "expected": text, "expected_ids": ids})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} cases to {args.out}")


if __name__ == "__main__":
    main()
