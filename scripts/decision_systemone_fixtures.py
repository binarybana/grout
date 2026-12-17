"""Golden /v1/systemone answer shapes from vLLM's structured-decisions code.

Runs inside the vLLM image that serves this checkpoint (vllm/vllm-openai:nemotron-3.5-decision-8b, the image the
model card names), CPU only:

    podman run --rm -v $PWD:/w:Z --entrypoint python3 docker.io/vllm/vllm-openai:nemotron-3.5-decision-8b \
        /w/scripts/decision_systemone_fixtures.py /w/testdata/nemotron_decision/server/systemone_vllm.json

For NemotronForDecision, vLLM's `NemotronDecisionStrategy.read` computes `probs = label_softmax(logprobs / T)` over
the checkpoint codes in option order, reverses them for noul (the prompt lists false, true; the answer is yes, no),
sets label_mass = 1.0, and answers with the generic `QuestionType.answer` below. The fixture records that mapping
for probability vectors given in the checkpoint's option order (noul: [p_false, p_true]).
"""

import json
import sys

from vllm.entrypoints.generate.structured_decisions.protocol import StructuredDecisionRequest
from vllm.entrypoints.openai.decisions.question_types import build_question

CASES = [
    ("choice2", "choice", {"billing": "Invoice and payment requests", "operations": "Service issues"}, [0.25, 0.75]),
    ("choice3_tie", "choice", {"a": None, "b": "x", "c": "y"}, [0.4, 0.4, 0.2]),
    ("choice_peaked", "choice", {"x": "1", "y": "2", "z": "3", "w": "4"}, [1e-9, 0.999999997, 1e-9, 1e-9]),
    ("noul_default", "noul", None, [0.125, 0.875]),
    ("noul_false", "noul", {"true": "urgent", "false": "not urgent"}, [0.9, 0.1]),
    ("noul_half", "noul", {}, [0.5, 0.5]),
    ("score3", "score", ["low", "medium", "high"], [0.1, 0.2, 0.7]),
    ("score5_tie", "score", ["a", "b", "c", "d", "e"], [0.3, 0.1, 0.3, 0.2, 0.1]),
    ("score2", "score", ["no", "yes"], [0.6, 0.4]),
]


def main(out):
    answers = []
    for name, kind, criteria, probs in CASES:
        q = build_question(name, kind, "instructions", criteria, 256, labeled=False)
        p = list(probs)
        if kind == "noul":
            p.reverse()
        answers.append(
            {"name": name, "type": kind, "criteria": criteria, "probs_option_order": probs,
             "answer": q.type.answer(q, p, 1.0)}
        )
    fields = sorted(StructuredDecisionRequest.model_fields)
    bodies = [
        {"state": "s", "questions": {"q": {"type": "noul", "instructions": "i"}}},
        {"model": "m", "state": "s", "questions": {"q": {"type": "noul", "instructions": "i"}}, "priority": 3},
        {"state": "s", "questions": {"q": {"type": "noul", "instructions": "i"}}, "bogus": 1},
        {"questions": {"q": {"type": "noul", "instructions": "i"}}},
        {"state": "s", "questions": {"q": {"type": "noul", "instructions": "i"}}, "joint": "yes"},
    ]
    validation = []
    for b in bodies:
        try:
            StructuredDecisionRequest.model_validate(b)
            validation.append({"body": b, "valid": True})
        except Exception as e:  # pydantic ValidationError
            validation.append({"body": b, "valid": False, "error_kind": type(e).__name__})
    with open(out, "w") as f:
        json.dump({"source": "vllm/vllm-openai:nemotron-3.5-decision-8b structured_decisions + question_types",
                   "request_fields": fields, "answers": answers, "validation": validation}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
