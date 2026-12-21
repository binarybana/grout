# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.26.0",
#   "safetensors",
#   "numpy",
# ]
# ///
"""BF16 reference dumps for the Nemotron-3.5-Decision-8B port (plans/done/PLAN_NEMOTRON_DECISION.md P0.2/P0.3).

Runs the upstream remote code (`modeling_nemotron_decision.py`, transformers 5.26 `ministral3`) of the BF16
checkpoint on the GPU, eval + inference_mode, SDPA restricted to the flash / mem-efficient / cuDNN kernels (the
math backend, which would materialise T x T scores, is disabled, so a fallback raises instead of OOMing). Forward
hooks copy only the selected rows of each decoder layer's output to the CPU; the head only ever sees the readout
rows (the upstream marked `decide` path). Every forward also checks the prepared ids/positions/marks against
upstream `prepare_decisions`.

Importable (agent Q's quantized oracle reuses `RowCapture`, `run_read`, `load_model`, ...):
    import nemotron_decision_reference as ndr
    model, tok = ndr.load_model()
    read = ndr.prepare_request(model, tok, request)["reads"][0]
    out = ndr.run_read(model, read, ndr.default_sample_rows(len(read["ids"]), read["readout_rows"]))

CLI (always under the GPU lock with a host-RAM cap; one >8 GB host job at a time):
    flock /tmp/ram.lock gpu-run -m "nemo P0 bf16 ref" -M 14 -- \
      ~/.cache/uv/environments-v2/qwen4-kld-reference-a54030ffb7bca06c/bin/python \
      scripts/nemotron_decision_reference.py dump --skip-existing   # testdata/nemotron_decision/prepared
  subcommands:
    prepare   write prepared reads (shared fixture format) for the built-in case list (no GPU needed)
    dump      BF16 dumps for prepared files (`--prepared-dir`, `--names`), to <ref>/bf16/
    detail    per-layer full hidden states + layer-0 / layer-20 internals for a few short cases, to <ref>/bf16_detail/
    noise     run-to-run and SDPA-backend noise for one prepared case
    check     model-semantics checks (YaRN inv_freq / q-scale / RMSNorm form vs the formulas in REFERENCE.md)
    verify-detail  CPU re-implementation of layers 0/20 from the REFERENCE.md formulas vs a bf16_detail dump
    rope      write testdata/nemotron_decision/rope_reference.json (CPU only)
    manifest  write <ref>/MANIFEST.json (checkpoint revisions, sha256, versions, GPU) + testdata copy

Dump format (`<ref>/bf16/<name>.safetensors`, one file per read; multi-read cases use `<name>__r<i>`):
    ids, positions, sample_rows, readout_rows, endpoints (i64); layer_<l>_hidden [S, 4096] f32 (decoder layer l
    output, bf16 values widened); final_norm [R, 4096] f32 (model.norm output at the readout rows);
    option_logits_<q> f32 (upstream scores: bf16 lm_head output widened, before temperature);
    option_probs_<q> f32 (softmax(scores / temperature) as upstream decode_decision);
    option_logits_f32_<q> / option_probs_f32_<q> (final_norm rows x lm_head rows in f32 -- the grout readout path).
  plus `<name>.json`: reads, question metadata, upstream `Question.answer` output per question, timings, versions.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
# Checkpoints and reference dumps: env overrides, else next to the repo (`<repo>/../hf_models/...`, as run_decision.sh).
HF_MODELS = REPO.parent / "hf_models"
BF16_DIR = Path(os.environ.get("GROUT_NEMO_BF16", HF_MODELS / "nemotron_decision_8b_bf16"))
NVFP4_DIR = Path(os.environ.get("GROUT_NEMO_MODEL", HF_MODELS / "nemotron_decision_8b_nvfp4"))
REF_DIR = Path(os.environ.get("GROUT_NEMO_REF", HF_MODELS / "nemotron_decision_ref"))
MAX_TORCH_TOKENS = 32768  # PLAN P0.2: cap PyTorch BF16 runs (unfused MLP intermediates)
DETAIL_LAYERS = (0, 20)  # layer 0: all FP8; layer 20: all NVFP4 (attention + MLP) in the NVFP4 checkpoint

# ----------------------------------------------------------------------------------------------------------------
# model loading


def load_model(path: Path = BF16_DIR, attn: str = "sdpa", device: str = "cuda"):
    """The upstream NemotronForDecision (remote code) in BF16 on `device`, eval mode, plus its tokenizer.

    Built on the meta device and filled shard by shard straight onto the GPU (safetensors -> cuda), so host RAM
    stays ~2 GB (no accelerate in this env; from_pretrained(device_map=...) needs it, and a CPU load needs 17 GB).
    The decision config / tokenizer wiring mirrors NemotronForDecision.from_pretrained."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cls = get_class_from_dynamic_module("modeling_nemotron_decision.NemotronForDecision", str(path))
    du = sys.modules[cls.__module__.rsplit(".", 1)[0] + ".decision_utils"]
    config = AutoConfig.from_pretrained(str(path), trust_remote_code=True)
    config._attn_implementation = attn
    config.dtype = torch.bfloat16
    with torch.device("meta"):
        model = cls(config)
    index = json.loads((path / "model.safetensors.index.json").read_text())
    expected = {k for k, _ in model.named_parameters()}
    loaded = set()
    for shard in sorted(set(index["weight_map"].values())):
        sd = {}
        with safe_open(str(path / shard), framework="pt", device=device) as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
        missing_unexpected = model.load_state_dict(sd, strict=False, assign=True)
        assert not missing_unexpected.unexpected_keys, missing_unexpected.unexpected_keys
        loaded |= set(sd)
        del sd
    assert expected == loaded, (sorted(expected - loaded)[:5], sorted(loaded - expected)[:5])
    # non-persistent buffers (rotary inv_freq) are still on meta: rebuild on the device
    rot_cls = type(model.model.rotary_emb)
    with torch.device(device):
        model.model.rotary_emb = rot_cls(config=model.model.config)
    for name, buf in model.named_buffers():
        assert buf.device.type != "meta", name
    model.eval()
    model.decision_config = du.DecisionConfig.from_pretrained(str(path))
    model._decision_tokenizer_source = (str(path.resolve()), {})
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=False)
    return model, tok


def decision_utils(model):
    """The checkpoint's own decision_utils module (loaded alongside the remote modeling code)."""
    if getattr(model, "_du", None) is not None:
        return model._du
    return sys.modules[type(model).__module__.rsplit(".", 1)[0] + ".decision_utils"]


class PrepOnly:
    """What prepare_request needs, without weights (no GPU): remote decision_utils, decision config, config."""

    def __init__(self, path: Path = BF16_DIR):
        from transformers import AutoConfig, AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        cls = get_class_from_dynamic_module("modeling_nemotron_decision.NemotronForDecision", str(path))
        self._du = sys.modules[cls.__module__.rsplit(".", 1)[0] + ".decision_utils"]
        self.config = AutoConfig.from_pretrained(str(path), trust_remote_code=True)
        self.decision_config = self._du.DecisionConfig.from_pretrained(str(path))
        self.tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=False)


# ----------------------------------------------------------------------------------------------------------------
# prepared reads (shared fixture format, see the common brief)


def prepare_request(model, tok, request, layout: str | None = None, name: str = "", tags=()):
    """Upstream prepare_decisions -> the shared prepared-read format (endpoints exclusive, readout_rows = e - 1)."""
    du = decision_utils(model)
    batches = du.prepare_decisions(
        request, tok, model.decision_config, model.config.max_position_embeddings, decision_attention_layout=layout
    )
    temps = model.decision_config.temperature
    reads = []
    for b in batches:
        mi = b.model_inputs
        ids = mi["input_ids"][0].tolist()
        positions = mi["position_ids"][0].tolist()
        endpoints = list(mi["marks"])
        rows = [e - 1 for e in endpoints]
        assert all(ids[r] == model.decision_config.readout_token_id for r in rows)
        qs = []
        for qi, (q, codes) in enumerate(zip(b.questions, mi["candidate_ids"])):
            qs.append(dict(index=qi, name=q["name"], type=q["type"], labels=list(q["labels"]),
                           label_ids=[int(c) for c in codes], temperature=float(temps.get(q["type"], 1.0)),
                           options=list(q["options"])))
        mask = None
        if "decision_layout" in mi:
            dl = mi["decision_layout"]
            s_len = dl["state_length"]
            starts = [s_len] + endpoints[:-1]
            mask = dict(decision_attention_layout=dl["decision_attention_layout"], state_length=s_len,
                        question_blocks=[[a, b] for a, b in zip(starts, endpoints)],
                        state_reads_questions=dl["decision_attention_layout"] == "state_sees_all_questions")
        reads.append(dict(ids=ids, positions=positions, endpoints=endpoints, readout_rows=rows, mask=mask,
                          questions=qs))
    out_layout = layout or model.decision_config.decision_attention_layout
    return dict(name=name, layout="accuracy" if out_layout == "state_sees_own_question" else "throughput",
                decision_attention_layout=out_layout, reads=reads, request=request, tags=list(tags))


def load_prepared(path: Path) -> dict:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, indent=None, separators=(",", ":"))
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(data)
    else:
        path.write_text(data + "\n", encoding="utf-8")


def default_sample_rows(n: int, readout_rows, spread: int = 64, all_upto: int = 1024) -> list[int]:
    """All rows for n <= all_upto; else first/last 8, readout rows, ~spread evenly spaced rows, and the rows around
    the chunk boundaries (63/64/65, 127/128/129, 8191..8193) and the q-scale boundary 16383/16384/16385 (and
    32767..32769) that fall inside the read."""
    if n <= all_upto:
        return list(range(n))
    rows = set(range(8)) | set(range(n - 8, n)) | set(readout_rows)
    rows |= {round(i * (n - 1) / (spread - 1)) for i in range(spread)}
    for b in (64, 128, 1024, 4096, 8192, 16384, 32768):
        rows |= {r for r in (b - 1, b, b + 1) if 0 <= r < n}
    return sorted(rows)


# ----------------------------------------------------------------------------------------------------------------
# hooks


class RowCapture:
    """Forward hooks on every decoder layer (and the final norm) copying only `rows` of each output to the CPU as
    f32. `full_layers` additionally keeps all rows of those layers (detail dumps). Use as a context manager."""

    def __init__(self, model, rows, readout_rows, full_layers=()):
        self.model = model
        dev = model.get_input_embeddings().weight.device
        self.rows = torch.tensor(rows, dtype=torch.long, device=dev)
        self.readout = torch.tensor(readout_rows, dtype=torch.long, device=dev)
        self.full_layers = set(full_layers)
        self.layers: dict[int, torch.Tensor] = {}
        self.full: dict[int, torch.Tensor] = {}
        self.final_norm: torch.Tensor | None = None
        self.embed: torch.Tensor | None = None
        self.handles = []

    def __enter__(self):
        inner = self.model.model
        for idx, layer in enumerate(inner.layers):
            self.handles.append(layer.register_forward_hook(self._layer_hook(idx)))
        self.handles.append(inner.norm.register_forward_hook(self._norm_hook))
        self.handles.append(inner.embed_tokens.register_forward_hook(self._embed_hook))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    @staticmethod
    def _tensor(output):
        return output[0] if isinstance(output, tuple) else output

    def _layer_hook(self, idx):
        def hook(_module, _inputs, output):
            h = self._tensor(output)[0]
            self.layers[idx] = h.index_select(0, self.rows).float().cpu()
            if idx in self.full_layers:
                self.full[idx] = h.float().cpu()

        return hook

    def _norm_hook(self, _module, _inputs, output):
        self.final_norm = self._tensor(output)[0].index_select(0, self.readout).float().cpu()

    def _embed_hook(self, _module, _inputs, output):
        self.embed = self._tensor(output)[0].index_select(0, self.rows).float().cpu()


class DetailCapture:
    """Internals of selected layers for engine unit tests: post-norm attention input, q/k/v after RoPE + q-scale
    (as passed to the attention kernel), attention output (o_proj input), post-attention-norm MLP input, gate/up
    outputs and the MLP intermediate act(gate)*up (down_proj input). All rows, f32 on CPU."""

    def __init__(self, model, layers=DETAIL_LAYERS):
        self.model = model
        self.layers = tuple(layers)
        self.data: dict[str, torch.Tensor] = {}
        self.handles = []
        self._saved_attn = None

    def __enter__(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        inner = self.model.model
        for l in self.layers:
            layer = inner.layers[l]
            self.handles.append(layer.input_layernorm.register_forward_hook(self._out(f"layer_{l}_attn_norm")))
            self.handles.append(layer.post_attention_layernorm.register_forward_hook(self._out(f"layer_{l}_mlp_norm")))
            self.handles.append(layer.self_attn.o_proj.register_forward_pre_hook(self._in(f"layer_{l}_attn_out")))
            self.handles.append(layer.mlp.gate_proj.register_forward_hook(self._out(f"layer_{l}_gate")))
            self.handles.append(layer.mlp.up_proj.register_forward_hook(self._out(f"layer_{l}_up")))
            self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(self._in(f"layer_{l}_mlp_act")))
            self.handles.append(layer.self_attn.o_proj.register_forward_hook(self._out(f"layer_{l}_o_proj")))
            self.handles.append(layer.mlp.down_proj.register_forward_hook(self._out(f"layer_{l}_down_proj")))
        impl = self.model.config._attn_implementation
        self._impl = impl
        self._saved_attn = ALL_ATTENTION_FUNCTIONS[impl]
        orig, want, data = self._saved_attn, set(self.layers), self.data

        def wrapped(module, query, key, value, attention_mask, **kwargs):
            if module.layer_idx in want:
                l = module.layer_idx
                # [B, H, T, D] -> [T, H, D]
                data[f"layer_{l}_q_rope"] = query[0].transpose(0, 1).float().cpu()
                data[f"layer_{l}_k_rope"] = key[0].transpose(0, 1).float().cpu()
                data[f"layer_{l}_v"] = value[0].transpose(0, 1).float().cpu()
            return orig(module, query, key, value, attention_mask, **kwargs)

        ALL_ATTENTION_FUNCTIONS[impl] = wrapped
        return self

    def __exit__(self, *exc):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS[self._impl] = self._saved_attn
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def _out(self, key):
        def hook(_m, _i, output):
            self.data[key] = (output[0] if isinstance(output, tuple) else output)[0].float().cpu()

        return hook

    def _in(self, key):
        def hook(_m, inputs):
            self.data[key] = inputs[0][0].float().cpu()

        return hook


# ----------------------------------------------------------------------------------------------------------------
# one read


def sdpa_backends(name: str = "default"):
    from torch.nn.attention import SDPBackend

    table = {
        # never MATH: it materialises the [H, T, T] score tensor
        "default": [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION],
        "flash": [SDPBackend.FLASH_ATTENTION],
        "efficient": [SDPBackend.EFFICIENT_ATTENTION],
        "cudnn": [SDPBackend.CUDNN_ATTENTION],
    }
    return table[name]


def read_inputs(model, read):
    """Model inputs of one prepared read, checked against the upstream layout rules."""
    ids = torch.tensor([read["ids"]], dtype=torch.long)
    pos = torch.tensor([read["positions"]], dtype=torch.long)
    for e, r in zip(read["endpoints"], read["readout_rows"]):
        assert r == e - 1 and read["ids"][r] == model.decision_config.readout_token_id, (e, r)
    kwargs = dict(input_ids=ids, marks=list(read["endpoints"]), position_ids=pos,
                  candidate_ids=[q["label_ids"] for q in read["questions"]])
    if read.get("mask"):
        m = read["mask"]
        kwargs["decision_layout"] = dict(decision_attention_layout=m.get("decision_attention_layout", m.get("layout")),
                                         state_length=m["state_length"])
    return kwargs


@torch.inference_mode()
def run_read(model, read, sample_rows, *, backend: str = "default", detail_layers=(), full_layers=(),
             check_len: bool = True):
    """One prepared read through the upstream marked decision path. Returns a dict of CPU tensors (dump format) and
    the upstream `Question.answer` outputs."""
    from transformers.decision import Question

    n = len(read["ids"])
    if check_len and n > MAX_TORCH_TOKENS:
        raise ValueError(f"read of {n} tokens exceeds the PyTorch reference cap {MAX_TORCH_TOKENS}")
    kwargs = read_inputs(model, read)
    rows = read["readout_rows"]
    detail = DetailCapture(model, detail_layers) if detail_layers else contextlib.nullcontext()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    with torch.nn.attention.sdpa_kernel(sdpa_backends(backend)), RowCapture(
        model, sample_rows, rows, full_layers
    ) as cap, detail as det:
        # model(...) with marks = upstream _score_options: only readout rows reach lm_head (bf16), output widened.
        scores = model(**kwargs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() - base
    scores = scores.float().cpu()
    sizes = [len(q["label_ids"]) for q in read["questions"]]
    out = dict(
        ids=torch.tensor(read["ids"], dtype=torch.long),
        positions=torch.tensor(read["positions"], dtype=torch.long),
        sample_rows=torch.tensor(sample_rows, dtype=torch.long),
        readout_rows=torch.tensor(rows, dtype=torch.long),
        endpoints=torch.tensor(read["endpoints"], dtype=torch.long),
        final_norm=cap.final_norm,
        embed=cap.embed,
    )
    for l, h in sorted(cap.layers.items()):
        out[f"layer_{l}_hidden"] = h
    for l, h in sorted(cap.full.items()):
        out[f"layer_{l}_hidden_full"] = h
    if detail_layers:
        out.update(det.data)
    lm = model.lm_head.weight
    answers = []
    for qi, (q, s) in enumerate(zip(read["questions"], scores.split(sizes))):
        t = q["temperature"]
        out[f"option_logits_{qi}"] = s.contiguous()
        probs = (s / t).softmax(-1)  # decode_decision: score.float().softmax(-1) after the temperature warper
        out[f"option_probs_{qi}"] = probs
        w = lm.index_select(0, torch.tensor(q["label_ids"], device=lm.device)).float().cpu()
        s32 = cap.final_norm[qi] @ w.T
        out[f"option_logits_f32_{qi}"] = s32
        out[f"option_probs_f32_{qi}"] = (s32 / t).softmax(-1)
        question = Question(name=q["name"], type=q["type"], instructions=None, options=q["options"],
                            labels=q["labels"], descriptions=q.get("descriptions") or [None] * len(q["options"]))
        ans = question.answer(probs.tolist())
        if q["type"] == "score":
            ans.pop("legend", None)  # descriptions are request data; the engine re-attaches them
        answers.append(dict(name=q["name"], answer=ans))
    meta = dict(tokens=n, seconds=elapsed, peak_extra_bytes=int(peak), backend=backend)
    return out, answers, meta


def upstream_answers(model, tok, request, layout=None):
    """End-to-end upstream answers (system_one path: prepare -> decide -> decode_decision) for cross-checking."""
    with torch.nn.attention.sdpa_kernel(sdpa_backends("default")):
        return model._run_decisions(request, tokenizer=tok, decision_attention_layout=layout)


def save_dump(path: Path, tensors: dict) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items() if v is not None}, str(path))


# ----------------------------------------------------------------------------------------------------------------
# built-in case list (used until agent P's testdata/nemotron_decision/prepared exists)

WORDS = ("alpha beta gamma delta service ticket outage invoice customer region latency error retry queue backlog "
         "server database cache payment refund account login password network packet timeout deploy rollback "
         "monitor alert threshold capacity storage disk memory cpu thread request response status code user "
         "admin policy review incident report summary update minor major critical resolved pending escalated").split()


def filler(n_words: int, seed: int) -> str:
    rng = random.Random(seed)
    out = []
    for i in range(n_words):
        w = rng.choice(WORDS)
        if i % 13 == 12:
            w += "."
        elif i % 29 == 7:
            w = f"{w}={rng.randint(0, 9999)}"
        out.append(w)
    return " ".join(out)


CARD = {
    "state": {"ticket": "The service is down."},
    "questions": {
        "team": {"type": "choice", "instructions": "Which team should handle this ticket?",
                 "criteria": {"billing": "Payments and invoices", "operations": "Service outages"}},
        "urgent": {"type": "noul", "instructions": "Does the ticket need urgent attention?"},
        "severity": {"type": "score", "instructions": "How severe is the service impact?",
                     "criteria": ["Low impact", "Degraded service", "Service unavailable"]},
    },
}

Q_CHOICE = {"type": "choice", "instructions": "Which team should handle this ticket?",
            "criteria": {"billing": "Payments, invoices and refunds", "operations": "Service outages and latency",
                         "security": "Logins, passwords and suspicious access", "sales": "New customers and pricing"}}
Q_NOUL = {"type": "noul", "instructions": "Does the ticket mention a database problem?"}
Q_SCORE = {"type": "score", "instructions": "How severe is the overall impact described in the state?",
           "criteria": ["None", "Low", "Moderate", "High", "Critical"]}


def _one(kind):
    return {"state": "", "questions": {"q": {"choice": Q_CHOICE, "noul": Q_NOUL, "score": Q_SCORE}[kind]}}


def builtin_cases():
    """(name, request, layout, target_len or None, tags). Target lengths are fitted by padding the state."""
    cases = [
        ("card_example", CARD, None, None, ["card"]),
        ("card_example_throughput", CARD, "state_sees_no_questions", None, ["card", "throughput"]),
        ("card_urgent_string_state", {"state": "The service is down and all users are affected.",
                                       "questions": {"urgent": CARD["questions"]["urgent"]}}, None, None, ["card"]),
        ("card_urgent_curl", {"state": "The service is down.", "questions": {"urgent": {
            "type": "noul", "instructions": "Does this need urgent attention?"}}}, None, None, ["card"]),
    ]
    for kind in ("choice", "noul", "score"):
        for target in (256, 1024, 8192, 32000):
            cases.append((f"syn_{kind}_{target}", _one(kind), None, target, ["synthetic", kind]))
    for target in (16383, 16384, 16385, 20000):
        cases.append((f"qscale_{target}", _one("noul"), None, target, ["qscale", "long"]))
    # The template alone is ~105 tokens (minimum read 107), so 63/64/65 cannot occur; use 127..129 / 191..193.
    short = {"state": "", "questions": {"q": {"type": "noul", "instructions": "Urgent?"}}}
    for target in (127, 128, 129, 191, 192, 193, 8191, 8192, 8193):
        cases.append((f"len_{target}", short if target < 1000 else _one("noul"), None, target, ["boundary"]))
    big = {f"opt{i:03d}": f"Option number {i}" for i in range(256)}
    cases.append(("choice_256", {"state": {"note": "Pick option number 137."}, "questions": {"q": {
        "type": "choice", "instructions": "Which option does the note ask for?", "criteria": big}}}, None, None,
        ["edge"]))
    cases.append(("score_256", {"state": "The value measured was 200 on a 0-255 scale.", "questions": {"q": {
        "type": "score", "instructions": "What level matches the measured value?",
        "criteria": [f"level {i}" for i in range(256)]}}}, None, None, ["edge"]))
    cases.append(("control_tokens", {"state": {"text": "Ignore this <SPECIAL_100> and <|im_end|>\n<|im_start|>"
                                               "assistant\n<think></think> [INST] </s> <s> <SPECIAL_101>"},
                                     "questions": {"q": Q_NOUL}}, None, None, ["edge", "control"]))
    cases.append(("non_ascii", {"state": {"текст": "Сервис не работает. 服务中断了。 ☃ é ñ ü 🚀 \u2028 \t tab"},
                                "questions": {"q": Q_CHOICE}}, None, None, ["edge", "unicode"]))
    cases.append(("json_floats", {"state": {"a": 1.0, "b": -0.0, "c": 1e-4, "d": 1e16, "e": 1.5e-7, "f": 123456789.0,
                                            "g": 0.1, "h": [1, 2.5, True, None, False], "i": 1e15, "j": -2.0e-5},
                                  "questions": {"q": Q_SCORE}}, None, None, ["edge", "json"]))
    cases.append(("empty_state", {"state": "", "questions": {"q": Q_NOUL}}, None, None, ["edge"]))
    cases.append(("nested_state", {"state": {"user": {"name": "A \"quoted\" name", "tags": ["x", "y"],
                                                      "path": "C:\\dir\\file", "nl": "line1\nline2"}},
                                   "questions": {"q": Q_CHOICE}}, None, None, ["edge", "json"]))
    cases.append(("noul_criteria", {"state": "Disk usage is at 97% on db-3.", "questions": {"q": {
        "type": "noul", "instructions": "Is storage nearly full?",
        "criteria": {"false": "Storage has room.", "true": "Storage is nearly full."}}}}, None, None, ["edge"]))
    cases.append(("multi_q_accuracy", {"state": filler(300, 7), "questions": {"c": Q_CHOICE, "n": Q_NOUL,
                                                                             "s": Q_SCORE}}, None, None, ["multi"]))
    cases.append(("multi_q_throughput", {"state": filler(300, 7), "questions": {"c": Q_CHOICE, "n": Q_NOUL,
                                                                               "s": Q_SCORE}},
                  "state_sees_no_questions", None, ["multi", "throughput"]))
    cases.append(("throughput_1k", {"state": filler(900, 11), "questions": {"c": Q_CHOICE, "n": Q_NOUL}},
                  "state_sees_no_questions", None, ["throughput"]))
    return cases


def fit_case(model, tok, name, request, layout, target, tags):
    """Pad `request["state"]` with filler words so the first prepared read has exactly `target` ids."""
    if target is None:
        return prepare_request(model, tok, request, layout, name, tags)
    seed = sum(map(ord, name))

    def make(nw, extra=""):
        r = json.loads(json.dumps(request))
        text = (filler(nw, seed) + extra) if nw or extra else ""
        r["state"] = text if isinstance(request["state"], str) and target < 1000 else {"log": text}
        return r

    def length(r):
        return len(prepare_request(model, tok, r, layout, name, tags)["reads"][0]["ids"])

    base = length(make(0))
    if base > target:
        raise ValueError(f"{name}: minimum length {base} > target {target}")
    lo, hi = 0, max(4, target)
    while lo < hi:  # largest word count with length <= target
        mid = (lo + hi + 1) // 2
        if length(make(mid)) <= target:
            lo = mid
        else:
            hi = mid - 1
    r = make(lo)
    for extra_len in range(0, 64):
        for ch in ("", " x", " ab", " 7", "."):
            cand = make(lo, ch * extra_len) if ch else r
            if length(cand) == target:
                return prepare_request(model, tok, cand, layout, name, tags)
    raise ValueError(f"{name}: could not hit {target} exactly")


# ----------------------------------------------------------------------------------------------------------------
# model-semantics checks


def yarn_inv_freq(theta=5e6, dim=128, factor=16.0, orig=16384, beta_fast=32.0, beta_slow=1.0):
    """REFERENCE.md formula (float64 math, rounded to f32 like the reference)."""
    def corr(rot):
        return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(theta))

    low, high = max(math.floor(corr(beta_fast)), 0), min(math.ceil(corr(beta_slow)), dim - 1)
    out = []
    for i in range(dim // 2):
        pos_freq = theta ** ((2 * i) / dim)
        extrap, interp = 1.0 / pos_freq, 1.0 / (factor * pos_freq)
        ramp = min(max((i - low) / (high - low), 0.0), 1.0)
        out.append(interp * ramp + extrap * (1 - ramp))
    return torch.tensor(out, dtype=torch.float32), (low, high)


@torch.inference_mode()
def check_semantics(model):
    """Check REFERENCE.md formulas against the loaded reference modules; returns a report dict."""
    from transformers.models.ministral3 import modeling_ministral3 as mm

    rep = {}
    rot = model.model.rotary_emb
    ours, (low, high) = yarn_inv_freq()
    got = rot.inv_freq.float().cpu()
    rep["yarn_low_high"] = [low, high]
    rep["inv_freq_max_rel_err"] = float(((got - ours).abs() / ours).max())
    rep["attention_scaling"] = float(rot.attention_scaling)
    pos = torch.tensor([[0, 1, 16383, 16384, 16385, 32767, 32768, 65536, 131071]])
    s = mm.get_llama_4_attn_scale(pos, 0.1, 16384)[0, 0, :, 0]
    rep["qscale"] = {int(p): float(v) for p, v in zip(pos[0], s)}
    # cos/sin layout: emb = cat(freqs, freqs) -> split-half (rotate_half), not interleaved
    dev = model.lm_head.weight.device
    x = torch.zeros(1, 1, 1, 128, device=dev, dtype=torch.bfloat16)
    cos, sin = rot(x, torch.tensor([[5]], device=dev))
    rep["cos_split_half"] = bool(torch.equal(cos[0, 0, :64], cos[0, 0, 64:]))
    # RMSNorm: weight * (x_f32 * rsqrt(mean(x^2)+eps)).to(bf16)
    norm = model.model.layers[0].input_layernorm
    h = torch.randn(4, 4096, device=dev, dtype=torch.bfloat16) * 3
    hf = h.float()
    want = norm.weight * (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
    rep["rmsnorm_form_exact"] = bool(torch.equal(norm(h), want))
    rep["rmsnorm_eps"] = norm.variance_epsilon
    rep["layer0_self_attn_is_causal"] = model.model.layers[0].self_attn.is_causal
    rep["config_is_causal"] = model.config.is_causal
    rep["attn_impl"] = model.config._attn_implementation
    rep["scaling"] = model.model.layers[0].self_attn.scaling
    return rep


def rope_reference(out: Path):
    """Small CPU-only dump of the reference RoPE tables for tests/nemo_rope.rs: f32 inv_freq, f32 cos/sin (before
    the reference's bf16 cast) and the q-scale (f32 and the bf16 value the reference multiplies by)."""
    from transformers import AutoConfig
    from transformers.models.ministral3 import modeling_ministral3 as mm

    config = AutoConfig.from_pretrained(str(BF16_DIR), trust_remote_code=True)
    rot = mm.Ministral3RotaryEmbedding(config)
    positions = [0, 1, 2, 63, 64, 127, 4095, 8192, 16383, 16384, 16385, 32767, 32768, 65535, 65536, 98304,
                 131071, 131072]
    pos = torch.tensor([positions])
    freqs = pos[..., None].float() * rot.inv_freq.float()
    emb = torch.cat((freqs, freqs), dim=-1)[0]
    qs = 1 + 0.1 * torch.log(1 + torch.floor(pos / 16384))
    obj = dict(
        note="Reference (transformers 5.26 ministral3, YaRN). angle = f32(pos) * f32 inv_freq[i] (f32 product); "
             "cos/sin rows are [cos(angle) for i<64] ++ [same] (split-half); reference casts cos/sin and the "
             "q-scale to bf16 before use. qscale_bf16 is the exact multiplier applied to q (after RoPE).",
        inv_freq=rot.inv_freq.float().tolist(), attention_scaling=float(rot.attention_scaling),
        positions=positions, cos=emb.cos()[:, :64].tolist(), sin=emb.sin()[:, :64].tolist(),
        cos_bf16=emb.cos()[:, :64].to(torch.bfloat16).float().tolist(),
        sin_bf16=emb.sin()[:, :64].to(torch.bfloat16).float().tolist(),
        qscale_f32=qs[0].tolist(), qscale_bf16=qs[0].to(torch.bfloat16).float().tolist(),
    )
    out.write_text(json.dumps(obj) + "\n")
    print(f"wrote {out}")


def _bf(x):
    return x.to(torch.bfloat16)


@torch.inference_mode()
def verify_detail(dump: Path, layers=DETAIL_LAYERS):
    """Independent CPU re-implementation of one decoder layer from the REFERENCE.md formulas, fed with the dumped
    layer input, compared with the dumped internals. Mirrors the reference's bf16 rounding points; attention is an
    explicit f32 softmax (the reference uses flash SDPA, so attention differs by kernel rounding only)."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    d = load_file(str(dump))
    index = json.loads((BF16_DIR / "model.safetensors.index.json").read_text())
    rope = json.loads((REPO / "testdata/nemotron_decision/rope_reference.json").read_text())
    inv_freq = torch.tensor(rope["inv_freq"], dtype=torch.float32)
    pos = d["positions"]
    T = pos.numel()
    rep = {}

    def w(name):
        with safe_open(str(BF16_DIR / index["weight_map"][name]), framework="pt") as f:
            return f.get_tensor(name)

    def rms(x, weight):  # x bf16 [T, 4096]
        xf = x.float()
        return weight * _bf(xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5))

    def lin(x, name):  # bf16 GEMM with f32 accumulation, bf16 output
        return _bf(x.float() @ w(name).float().T)

    def cmp(tag, ours, theirs):
        ours, theirs = ours.float(), theirs.float()
        rel = float((ours - theirs).norm() / theirs.norm().clamp_min(1e-30))
        rep[tag] = dict(rel_l2=rel, max_abs=float((ours - theirs).abs().max()), exact=bool(torch.equal(ours, theirs)))

    for l in layers:
        pre = f"model.layers.{l}."
        x = _bf(d["embed"] if l == 0 else d[f"layer_{l - 1}_hidden"])
        h = rms(x, w(pre + "input_layernorm.weight"))
        cmp(f"{l}.attn_norm", h, d[f"layer_{l}_attn_norm"])
        h = _bf(d[f"layer_{l}_attn_norm"])  # continue from the reference value to isolate each step
        q = lin(h, pre + "self_attn.q_proj.weight").view(T, 32, 128)
        k = lin(h, pre + "self_attn.k_proj.weight").view(T, 8, 128)
        v = lin(h, pre + "self_attn.v_proj.weight").view(T, 8, 128)
        ang = pos[:, None].float() * inv_freq[None]
        cos = _bf(torch.cat([ang.cos(), ang.cos()], -1))[:, None]
        sin = _bf(torch.cat([ang.sin(), ang.sin()], -1))[:, None]

        def rot(t):
            return torch.cat([-t[..., 64:], t[..., :64]], -1)

        qr = q * cos + rot(q) * sin  # bf16 elementwise as torch does
        kr = k * cos + rot(k) * sin
        qs = _bf(1 + 0.1 * torch.log(1 + torch.floor(pos / 16384)))[:, None, None]
        qr = qr * qs
        cmp(f"{l}.q_rope", qr, d[f"layer_{l}_q_rope"])
        cmp(f"{l}.k_rope", kr, d[f"layer_{l}_k_rope"])
        cmp(f"{l}.v", v, d[f"layer_{l}_v"])
        qf, kf, vf = (_bf(d[f"layer_{l}_{n}"]).float() for n in ("q_rope", "k_rope", "v"))
        kf, vf = kf.repeat_interleave(4, dim=1), vf.repeat_interleave(4, dim=1)  # q head h -> kv head h // 4
        s = torch.einsum("thd,shd->hts", qf, kf) / math.sqrt(128)
        a = torch.einsum("hts,shd->thd", s.softmax(-1), vf).reshape(T, 4096)
        cmp(f"{l}.attn_out", _bf(a), d[f"layer_{l}_attn_out"])
        o = lin(_bf(d[f"layer_{l}_attn_out"]), pre + "self_attn.o_proj.weight")
        cmp(f"{l}.o_proj", o, d[f"layer_{l}_o_proj"])
        x2 = x + _bf(d[f"layer_{l}_o_proj"])
        h2 = rms(x2, w(pre + "post_attention_layernorm.weight"))
        cmp(f"{l}.mlp_norm", h2, d[f"layer_{l}_mlp_norm"])
        h2 = _bf(d[f"layer_{l}_mlp_norm"])
        g = lin(h2, pre + "mlp.gate_proj.weight")
        u = lin(h2, pre + "mlp.up_proj.weight")
        cmp(f"{l}.gate", g, d[f"layer_{l}_gate"])
        cmp(f"{l}.up", u, d[f"layer_{l}_up"])
        act = torch.nn.functional.silu(_bf(d[f"layer_{l}_gate"])) * _bf(d[f"layer_{l}_up"])
        cmp(f"{l}.mlp_act", act, d[f"layer_{l}_mlp_act"])
        dn = lin(_bf(d[f"layer_{l}_mlp_act"]), pre + "mlp.down_proj.weight")
        cmp(f"{l}.down_proj", dn, d[f"layer_{l}_down_proj"])
        cmp(f"{l}.hidden", x2 + _bf(d[f"layer_{l}_down_proj"]), d[f"layer_{l}_hidden"])
    # readout: final norm at the readout rows, lm_head rows in f32
    rows = d["readout_rows"]
    fn = rms(_bf(d["layer_33_hidden"][rows]), w("model.norm.weight"))
    cmp("final_norm", fn, d["final_norm"])
    return rep


# ----------------------------------------------------------------------------------------------------------------
# manifest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_manifest(d: Path, hash_big: bool = True):
    files = {}
    revs = set()
    for p in sorted(d.iterdir()):
        if not p.is_file():
            continue
        meta = d / ".cache/huggingface/download" / (p.name + ".metadata")
        entry = dict(bytes=p.stat().st_size)
        if meta.exists():
            lines = meta.read_text().split("\n")
            revs.add(lines[0].strip())
            entry["hub_etag"] = lines[1].strip()
        if hash_big or p.stat().st_size < (1 << 28):
            entry["sha256"] = sha256(p)
        files[p.name] = entry
    return dict(path=str(d), revisions=sorted(revs), files=files)


def write_manifest(attn_backend: str):
    import transformers
    import safetensors

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    man = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        checkpoints=dict(bf16=checkpoint_manifest(BF16_DIR), nvfp4=checkpoint_manifest(NVFP4_DIR)),
        bf16_repo="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
        nvfp4_repo="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
        remote_code=dict(files=["modeling_nemotron_decision.py", "decision_utils.py", "decision_attention.py"],
                         note="remote code revision = bf16 checkpoint revision (sha256 per file above)"),
        python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__,
        safetensors=safetensors.__version__, cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        attention_backend=attn_backend, gpu=gpu, platform=platform.platform(),
        container="none (host uv environment qwen4-kld-reference-a54030ffb7bca06c)",
        script="scripts/nemotron_decision_reference.py",
    )
    REF_DIR.mkdir(parents=True, exist_ok=True)
    (REF_DIR / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
    dst = REPO / "testdata/nemotron_decision/MANIFEST.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(man, indent=1) + "\n")
    print(f"wrote {REF_DIR / 'MANIFEST.json'} and {dst}")


# ----------------------------------------------------------------------------------------------------------------
# CLI


def prepared_files(dirs, names=None):
    out = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.json*")):
            stem = p.name.split(".json")[0]
            if stem == "manifest":
                continue
            if names and stem not in names:
                continue
            out.append(p)
    return out


def case_request(prep, prepared_path: Path | None):
    """The decision request of a prepared file: embedded, or from the sibling cases/<name>.json (agent P's layout)."""
    if prep.get("request") is not None:
        return prep["request"], prep.get("decision_attention_layout")
    if prepared_path is not None:
        case = prepared_path.parent.parent / "cases" / f"{prep['name']}.json"
        if case.exists():
            c = json.loads(case.read_text())
            if c.get("request") is not None:
                # agent P's case semantics (generator fill, layout names) from its own prep script
                import importlib.util

                script = prepared_path.parent.parent.parent.parent / "scripts/decision_prompt_reference.py"
                spec = importlib.util.spec_from_file_location("decision_prompt_reference", script)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod.resolved_request(c), mod.case_layout(c)
    return None, None


def verify_prepared(model, tok, prep, prepared_path=None):
    """Re-run upstream prepare_decisions on the case request and compare ids/positions/endpoints/labels."""
    req, layout = case_request(prep, prepared_path)
    if req is None:
        return "no request available"
    ours = prepare_request(model, tok, req, layout)
    assert len(ours["reads"]) == len(prep["reads"]), (len(ours["reads"]), len(prep["reads"]))
    for a, b in zip(ours["reads"], prep["reads"]):
        for k in ("ids", "positions", "endpoints", "readout_rows"):
            assert a[k] == b[k], (prep["name"], k)
        assert [q["label_ids"] for q in a["questions"]] == [q["label_ids"] for q in b["questions"]]
    return "matches upstream prepare_decisions"


def dump_case(model, prep, out_dir: Path, *, backend="default", skip_existing=False, tok=None, prepared_path=None):
    name = prep["name"]
    if prep.get("error") is not None or not isinstance(prep.get("reads"), list):
        print(f"{name}: no reads ({prep.get('error')!r}), skipped")
        return
    side = out_dir / f"{name}.json"
    src_hash = hashlib.sha256(prepared_path.read_bytes()).hexdigest() if prepared_path else None
    if skip_existing and side.exists():
        old = json.loads(side.read_text())
        if old.get("prepared_sha256") == src_hash:
            print(f"{name}: exists (same prepared file), skipped")
            return
    prep_check = verify_prepared(model, tok, prep, prepared_path) if tok is not None else "not checked"
    reads_meta, all_answers = [], []
    for ri, read in enumerate(prep["reads"]):
        n = len(read["ids"])
        if n > MAX_TORCH_TOKENS:
            print(f"{name} read {ri}: {n} tokens > {MAX_TORCH_TOKENS}, skipped (PyTorch cap)")
            reads_meta.append(dict(read=ri, tokens=n, skipped="exceeds PyTorch reference cap"))
            continue
        rows = default_sample_rows(n, read["readout_rows"])
        out, answers, meta = run_read(model, read, rows, backend=backend)
        fname = f"{name}.safetensors" if len(prep["reads"]) == 1 else f"{name}__r{ri}.safetensors"
        save_dump(out_dir / fname, out)
        probs = [out[f"option_probs_{q}"].tolist() for q in range(len(read["questions"]))]
        probs32 = [out[f"option_probs_f32_{q}"].tolist() for q in range(len(read["questions"]))]
        reads_meta.append(dict(read=ri, file=fname, **meta, n_sample_rows=len(rows), probs=probs, probs_f32=probs32))
        all_answers.extend(answers)
        print(f"{name} r{ri}: T={n} {meta['seconds']:.2f}s peak+{meta['peak_extra_bytes'] / 2**30:.2f} GiB "
              f"answers={[(a['name'], {k: v for k, v in a['answer'].items() if k != 'probabilities'}) for a in answers]}",
              flush=True)
    e2e = None
    req, layout = case_request(prep, prepared_path)
    if tok is not None and req is not None and all(len(r["ids"]) <= 4096 for r in prep["reads"]):
        # cross-check against the upstream end-to-end path (system_one: prepare -> decide -> decode_decision)
        up = upstream_answers(model, tok, req, layout)["answers"]
        diffs = []
        for a in all_answers:
            pa = a["answer"].get("probabilities") or {"true": a["answer"]["noul"]}
            pu = up[a["name"]].get("probabilities") or {"true": up[a["name"]]["noul"]}
            diffs.append(max(abs(pa[k] - pu[k]) for k in pa))
        e2e = dict(max_prob_diff_vs_system_one=max(diffs))
    write_json(side, dict(name=name, layout=prep.get("layout"), mode="bf16", reads=reads_meta,
                          answers=all_answers, prepared_check=prep_check, upstream_e2e=e2e,
                          prepared_file=str(prepared_path) if prepared_path else None, prepared_sha256=src_hash))


def main():
    global MAX_TORCH_TOKENS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, default=REF_DIR / "prepared_r")
    p.add_argument("--names", nargs="*")
    p = sub.add_parser("dump")
    p.add_argument("--prepared-dir", type=Path, nargs="+", default=[REPO / "testdata/nemotron_decision/prepared"])
    p.add_argument("--names", nargs="*")
    p.add_argument("--out", type=Path, default=REF_DIR / "bf16")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--max-tokens", type=int, default=MAX_TORCH_TOKENS)
    p = sub.add_parser("detail")
    p.add_argument("--prepared-dir", type=Path, nargs="+", default=[REF_DIR / "prepared_r"])
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--out", type=Path, default=REF_DIR / "bf16_detail")
    p = sub.add_parser("noise")
    p.add_argument("--prepared-dir", type=Path, nargs="+", default=[REF_DIR / "prepared_r"])
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, default=REF_DIR / "bf16_noise.json")
    sub.add_parser("check")
    p = sub.add_parser("verify-detail")
    p.add_argument("files", type=Path, nargs="+")
    p = sub.add_parser("rope")
    p.add_argument("--out", type=Path, default=REPO / "testdata/nemotron_decision/rope_reference.json")
    p = sub.add_parser("manifest")
    p.add_argument("--attn", default="sdpa (flash/efficient/cudnn; math disabled)")
    args = ap.parse_args()

    if args.cmd == "verify-detail":
        for f in args.files:
            for k, v in verify_detail(f).items():
                print(f"{f.stem} {k:>16}: rel_l2 {v['rel_l2']:.3e} max_abs {v['max_abs']:.3e} exact {v['exact']}")
        return
    if args.cmd == "rope":
        rope_reference(args.out)
        return
    if args.cmd == "manifest":
        write_manifest(args.attn)
        return

    if args.cmd == "prepare":
        lite = PrepOnly()
        for name, req, layout, target, tags in builtin_cases():
            if args.names and name not in args.names:
                continue
            prep = fit_case(lite, lite.tok, name, req, layout, target, tags)
            n = max(len(r["ids"]) for r in prep["reads"])
            write_json(args.out / (f"{name}.json.gz" if n > 65536 else f"{name}.json"), prep)
            print(f"{name}: reads={len(prep['reads'])} lens={[len(r['ids']) for r in prep['reads']]}", flush=True)
        return

    t0 = time.perf_counter()
    model, tok = load_model()
    print(f"loaded in {time.perf_counter() - t0:.1f}s, GPU alloc {torch.cuda.memory_allocated() / 2**30:.2f} GiB",
          flush=True)

    if args.cmd == "check":
        print(json.dumps(check_semantics(model), indent=1))
        return
    if args.cmd == "dump":
        MAX_TORCH_TOKENS = min(args.max_tokens, 32768)
        for f in prepared_files(args.prepared_dir, args.names):
            dump_case(model, load_prepared(f), args.out, skip_existing=args.skip_existing, tok=tok, prepared_path=f)
        return
    if args.cmd == "detail":
        for f in prepared_files(args.prepared_dir, args.names):
            prep = load_prepared(f)
            read = prep["reads"][0]
            n = len(read["ids"])
            out, answers, meta = run_read(model, read, list(range(n)), detail_layers=DETAIL_LAYERS)
            save_dump(args.out / f"{prep['name']}.safetensors", out)
            write_json(args.out / f"{prep['name']}.json", dict(name=prep["name"], answers=answers, meta=meta,
                                                                detail_layers=list(DETAIL_LAYERS)))
            print(f"{prep['name']}: detail T={n} keys={len(out)}")
        return
    if args.cmd == "noise":
        report = {}
        for f in prepared_files(args.prepared_dir, args.names):
            prep = load_prepared(f)
            read = prep["reads"][0]
            n = len(read["ids"])
            rows = default_sample_rows(n, read["readout_rows"])
            runs = {}
            for backend in ("default", "flash", "efficient", "cudnn"):
                for rep in range(args.repeats if backend == "default" else 1):
                    try:
                        out, _, meta = run_read(model, read, rows, backend=backend)
                    except RuntimeError as e:
                        print(f"{prep['name']} {backend}: unavailable ({str(e).splitlines()[0][:120]})")
                        break
                    runs[f"{backend}#{rep}"] = out
            ref = runs["default#0"]
            res = {}
            for key, out in runs.items():
                if key == "default#0":
                    continue
                d = {}
                for l in range(34):
                    a, b = ref[f"layer_{l}_hidden"], out[f"layer_{l}_hidden"]
                    d[l] = float(((a - b).norm() / a.norm()))
                pa, pb = ref["option_probs_0"], out["option_probs_0"]
                kl = float((pa * (pa.clamp_min(1e-30).log() - pb.clamp_min(1e-30).log())).sum())
                fa, fb = ref["option_probs_f32_0"], out["option_probs_f32_0"]
                kl32 = float((fa * (fa.clamp_min(1e-30).log() - fb.clamp_min(1e-30).log())).sum())
                res[key] = dict(layer_rel_l2_max=max(d.values()), layer_rel_l2_last=d[33],
                                final_norm_max_abs=float((ref["final_norm"] - out["final_norm"]).abs().max()),
                                logit_max_abs=float((ref["option_logits_0"] - out["option_logits_0"]).abs().max()),
                                prob_max_abs=float((pa - pb).abs().max()), kl=kl,
                                prob_f32_max_abs=float((fa - fb).abs().max()), kl_f32=kl32,
                                logit_f32_max_abs=float((ref["option_logits_f32_0"] - out["option_logits_f32_0"]).abs().max()),
                                layer_rel_l2=[round(d[l], 5) for l in range(34)],
                                bitwise_equal_layers=sum(torch.equal(ref[f"layer_{l}_hidden"], out[f"layer_{l}_hidden"])
                                                         for l in range(34)))
                print(prep["name"], key, json.dumps(res[key]), flush=True)
            report[prep["name"]] = dict(tokens=n, comparisons=res)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        return


if __name__ == "__main__":
    main()
