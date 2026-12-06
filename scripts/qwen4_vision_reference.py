# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "torchvision",
#   "pillow",
#   "transformers==5.26.0",
#   "safetensors",
#   "numpy",
#   "tokenizers",
# ]
# ///
"""fp32 reference for grout's Qwen4 image input (PLAN_NEXT F.1): the Qwen3-VL vision tower, M-RoPE positions
(`get_rope_index`) and the full model's logits on an image + text chat prompt.

The vision tower is transformers' own `Qwen4MoeVisionModel` (fp32, BF16 checkpoint weights, eager attention); the
pixels come from transformers' `Qwen2VLImageProcessor` with the checkpoint's preprocessor settings (patch 16,
merge 2, temporal patch 2, mean/std 0.5, min/max pixels 65536 / 16777216, or `--max-pixels`). The trunk is the
layer-major streaming driver of `qwen4_reference.py` (`Reference._layer`, the stock decoder layers) with
`inputs_embeds` = embed(ids) where the `<|image_pad|>` rows are replaced by the merger output (the stock
`masked_scatter`) and position embeddings from the stock `Qwen4MoeTextRotaryEmbedding` on the [3, T] M-RoPE ids
of the stock `Qwen4MoeModel.get_rope_index`. The PLE keeps the pad id at image rows (stock `ple_input_ids`).

Prompt (`render`): `<|im_start|>system\\nReasoning effort is set to {effort}.<|im_end|>\\n<|im_start|>user\\n`
+ per image `<|vision_start|>` + N x `<|image_pad|>` + `<|vision_end|>` + `--prompt` + `<|im_end|>\\n<|im_start|>
assistant\\n<think></think>` (effort off) + `--answer` (teacher forced, so the KL covers text that depends on the
image). The ids are written out, so grout runs exactly these tokens.

Output `--out DIR`:
  vision.safetensors   per image i: img{i}.pixel_values [P,1536] (processor output: per patch C x T x 16 x 16,
                       the frame duplicated over T, patches in 2x2-merge-block order), img{i}.grid_thw [3] i64,
                       img{i}.pos_ids [P,2] i64 (vision rope h, w), img{i}.interp_idx [P,4] i64 / interp_w [P,4] f32
                       (pos_embed bilinear taps, align_corners), img{i}.embed [P,1152] (patch_embed + interpolated
                       pos_embed = block 0 input), img{i}.block{b} [P,1152] (output of block b = 0..26),
                       img{i}.merger [N,2048] (pooler output = the LM features, N = P/4)
  meta.safetensors     input_ids [T] i64, position_ids [3,T] i64 (get_rope_index), rope_delta [1] i64,
                       logits_last [V] f32, final.m [T,2048] f32
  kld.safetensors      the inkling_kld format over all T rows (input_ids, topk_ids, topk_logprobs, tail_mass,
                       next_logprob)
  info.json            settings, image paths, grids, token counts, the answer text, greedy top-5 at the last row

    systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- flock /tmp/ram.lock \\
      uv run scripts/qwen4_vision_reference.py --weights radixark --emulate q8,f16 \\
        --image ~/.cache/grout/vision_ref/medium.png --prompt "Describe this image." --answer "..." \\
        --out ../hf_models/qwen4_ref/vision_medium_emu
`--vision-only` stops after vision.safetensors (fast; no trunk).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_reference as ref_mod  # noqa: E402
from qwen4_reference import m  # noqa: E402  (transformers modeling_qwen4_moe)

from transformers import vision_utils as vu  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig  # noqa: E402

IMAGE_PAD, VISION_START, VISION_END = 248056, 248053, 248054


def load_full_config(model_dir: Path) -> Qwen4MoeConfig:
    cfg = json.load(open(model_dir / "config.json"))
    cfg.get("text_config", {}).pop("quantization_config", None)
    cfg.pop("quantization_config", None)
    c = Qwen4MoeConfig(**cfg)
    c.vision_config._attn_implementation = "eager"
    c.text_config._attn_implementation = "eager"
    return c


def build_vision(config: Qwen4MoeConfig, ckpt, emulate_f16: bool) -> torch.nn.Module:
    with torch.device("meta"):
        vis = m.Qwen4MoeVisionModel(config.vision_config)
    sd = {}
    for name, t in vis.state_dict(keep_vars=True).items():
        full = "model.visual." + name
        if full not in ckpt:
            if t.device.type != "meta":
                continue  # computed buffer (rotary inv_freq)
            raise KeyError(f"{full} missing")
        w = ckpt.f32(full)
        sd[name] = w.half().float() if emulate_f16 and w.ndim >= 2 else w
    vis.load_state_dict(sd, strict=False, assign=True)
    # The rotary inv_freq buffer was created on meta: recompute it.
    inv, _ = m.Qwen4MoeVisionRotaryEmbedding.compute_axial_rope_parameters(config.vision_config)
    vis.rotary_emb.inv_freq = inv
    vis.rotary_emb.original_inv_freq = inv.clone()
    for n, p in list(vis.named_parameters()) + list(vis.named_buffers()):
        assert p.device.type != "meta", f"vision: {n} not loaded"
    return vis.eval()


@torch.no_grad()
def run_vision(vis, config, pixel_values: torch.Tensor, grid: torch.Tensor, tag: str, out: dict) -> torch.Tensor:
    """The stock `Qwen4MoeVisionModel.forward`, unrolled to capture every block (checked against the stock call)."""
    vc = config.vision_config
    idx, w = vu.get_vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=vis.num_grid_per_side, mode=vis.interpolation_mode,
        align_corners=vis.interpolation_align_corners, spatial_merge_size=vc.spatial_merge_size)
    pos_ids = vu.get_vision_position_ids(grid, vis.spatial_merge_size)
    cu, maxlen = vu.get_vision_attention_seqlens(grid, vc)
    h = vis.patch_embed(pixel_values)
    pos = (vis.pos_embed(idx) * w[:, :, None]).sum(1)
    h = h + pos
    out[f"{tag}.interp_idx"], out[f"{tag}.interp_w"], out[f"{tag}.pos_ids"] = idx.long(), w.float(), pos_ids.long()
    out[f"{tag}.embed"] = h.clone()
    pe = vis.rotary_emb(h, pos_ids)
    for b, blk in enumerate(vis.blocks):
        h = blk(h, cu_seqlens=cu, max_seqlen=maxlen, position_embeddings=pe)
        out[f"{tag}.block{b}"] = h.clone()
    merged = vis.merger(h)
    stock = vis(pixel_values, grid_thw=grid).pooler_output
    d = (stock - merged).abs().max().item()
    print(f"  {tag}: unrolled vs stock forward max |diff| {d:.3e}", flush=True)
    assert d == 0.0, "the unrolled vision forward differs from the stock one"
    out[f"{tag}.merger"] = merged.clone()
    return merged


def rope_index(config: Qwen4MoeConfig, ids: torch.Tensor, grids: torch.Tensor):
    """Stock `Qwen4MoeModel.get_rope_index` (the model built on the meta device: only config + helpers are used)."""
    with torch.device("meta"):
        model = m.Qwen4MoeModel.__new__(m.Qwen4MoeModel)
    torch.nn.Module.__init__(model)
    model.config = config
    tt = (ids == IMAGE_PAD).int()[None]
    pos, delta = model.get_rope_index(ids[None], tt, image_grid_thw=grids if len(grids) else None)
    return pos[:, 0], delta.reshape(-1)


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", choices=["bf16", "radixark"], default="radixark")
    p.add_argument("--model", type=Path)
    p.add_argument("--emulate", default="", help="trunk weight emulation (qwen4_reference.py), e.g. q8,f16")
    p.add_argument("--vision-f16", action="store_true", help="round the vision matmul weights to f16 (grout's format)")
    p.add_argument("--image", action="append", default=[], type=Path)
    p.add_argument("--prompt", default="Describe this image.")
    p.add_argument("--answer", default="", help="teacher-forced assistant text after <think></think>")
    p.add_argument("--effort", default="off")
    p.add_argument("--max-pixels", type=int, default=16777216)
    p.add_argument("--min-pixels", type=int, default=65536)
    p.add_argument("--topk", type=int, default=256)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--vision-only", action="store_true")
    p.add_argument("--stop-after", type=int, help="debug: stop after this trunk layer")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    model_dir = Path(args.model or ref_mod.DEFAULT_DIRS[args.weights])
    config = load_full_config(model_dir)
    vc = config.vision_config
    print(f"vision rope_parameters {vc.rope_parameters}, text rope {config.text_config.rope_parameters}", flush=True)
    proc = Qwen2VLImageProcessor(
        patch_size=vc.patch_size, temporal_patch_size=vc.temporal_patch_size, merge_size=vc.spatial_merge_size,
        image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5],
        size={"shortest_edge": args.min_pixels, "longest_edge": args.max_pixels})
    ckpt = ref_mod.Checkpoint(model_dir)
    t0 = time.time()
    vis = build_vision(config, ckpt, args.vision_f16)
    print(f"vision tower loaded in {time.time() - t0:.1f}s", flush=True)

    vout: dict[str, torch.Tensor] = {}
    feats, grids = [], []
    for i, path in enumerate(args.image):
        img = Image.open(path).convert("RGB")
        enc = proc(images=[img], return_tensors="pt")
        pv, grid = enc["pixel_values"].float(), enc["image_grid_thw"]
        tag = f"img{i}"
        vout[f"{tag}.pixel_values"], vout[f"{tag}.grid_thw"] = pv, grid[0].long()
        t1 = time.time()
        feats.append(run_vision(vis, config, pv, grid, tag, vout))
        grids.append(grid[0])
        print(f"  {tag}: {path} {img.size[0]}x{img.size[1]} -> grid {grid[0].tolist()}, {pv.shape[0]} patches, "
              f"{feats[-1].shape[0]} tokens ({time.time() - t1:.1f}s)", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in vout.items()}, str(args.out / "vision.safetensors"))
    del vis
    info = {"weights": args.weights, "emulate": args.emulate, "vision_f16": args.vision_f16,
            "images": [str(x) for x in args.image], "grids": [g.tolist() for g in grids], "prompt": args.prompt,
            "answer": args.answer, "effort": args.effort, "max_pixels": args.max_pixels, "min_pixels": args.min_pixels,
            "vision_rope": vc.rope_parameters, "generator": "scripts/qwen4_vision_reference.py"}
    if args.vision_only:
        json.dump(info, open(args.out / "info.json", "w"), indent=1)
        return

    # ---- prompt ids (control tokens and text tokenized separately, like the reference encoder)
    tok = ref_mod.tokenizer_for(model_dir)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    sp = lambda s: [tok.token_to_id(s)]  # noqa: E731
    ids = sp("<|im_start|>") + enc(f"system\nReasoning effort is set to {args.effort}.") + sp("<|im_end|>") + enc("\n")
    ids += sp("<|im_start|>") + enc("user\n")
    for f in feats:
        ids += [VISION_START] + [IMAGE_PAD] * f.shape[0] + [VISION_END]
    ids += enc(args.prompt) + sp("<|im_end|>") + enc("\n") + sp("<|im_start|>") + enc("assistant\n") + sp("<think>")
    if args.effort == "off":
        ids += sp("</think>")
    if args.answer:
        ids += enc(args.answer)
    T = len(ids)
    ids_t = torch.tensor(ids, dtype=torch.long)
    pos3, delta = rope_index(config, ids_t, torch.stack(grids) if grids else torch.zeros(0, 3, dtype=torch.long))
    print(f"{T} tokens ({sum(f.shape[0] for f in feats)} image), rope delta {delta.tolist()}, "
          f"last position {pos3[:, -1].tolist()}", flush=True)

    # ---- trunk
    ref = ref_mod.Reference(args.weights, model_dir, args.emulate, args.threads, "hf")
    ref.stats = {}
    tc = ref.config
    emb = ref.embed(ids_t)
    if feats:
        mask = ids_t == IMAGE_PAD
        emb[mask] = torch.cat(feats).to(emb.dtype)
    X = emb[None].repeat(1, 1, tc.hc_count)
    pe = m.Qwen4MoeTextRotaryEmbedding(tc)(torch.zeros(1, dtype=torch.float32), pos3[:, None, :])
    cmask = ref_mod.create_compression_mask(tc, torch.zeros(1, T, 1), None, None)
    t0 = time.time()
    for l in range(tc.num_hidden_layers):
        layer = ref_mod.build_layer(tc, ref.ckpt, l, ref.emu, ref.ngram if l == 1 else None)
        X = ref._layer(layer, l, X, ids_t, pe, cmask, False, None, False)
        del layer
        rss = ref_mod.resource.getrusage(ref_mod.resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(f"  layer {l:2d} [{time.time() - t0:.0f}s, peak rss {rss:.1f} GiB]", flush=True)
        if args.stop_after is not None and l >= args.stop_after:
            return
    final_m = ref.mixer()(X)[0]

    k = args.topk
    topk_ids = torch.empty((T, k), dtype=torch.int32)
    topk_lp = torch.empty((T, k), dtype=torch.float32)
    tail = torch.empty(T, dtype=torch.float32)
    next_lp = torch.empty(max(T - 1, 0), dtype=torch.float32)
    logits_last = None
    for s, logits in ref.logits(final_m):
        e = s + logits.shape[0]
        lp = torch.log_softmax(logits.float(), dim=-1)
        v, ix = lp.topk(k, dim=-1)
        topk_ids[s:e], topk_lp[s:e] = ix.int(), v
        tail[s:e] = (1.0 - v.exp().sum(-1)).clamp_min(0.0)
        nxt = ids_t[s + 1 : min(e + 1, T)]
        next_lp[s : s + nxt.numel()] = lp[torch.arange(nxt.numel()), nxt]
        if e == T:
            logits_last = logits[-1].clone()
    top5 = logits_last.topk(5).indices.tolist()
    info.update({"tokens": T, "image_tokens": int((ids_t == IMAGE_PAD).sum()), "rope_delta": delta.tolist(),
                 "last_top5": top5, "last_top5_text": [tok.decode([t]) for t in top5],
                 "ppl_text_rows": None})
    # perplexity over the answer rows (the teacher-forced text after <think></think>)
    n_ans = len(enc(args.answer)) if args.answer else 0
    if n_ans:
        info["ppl_answer"] = float(torch.exp(-next_lp[T - 1 - n_ans : T - 1].double().mean()))
    print(f"trunk {time.time() - t0:.0f}s; last-row top-5 {top5} {info['last_top5_text']}; "
          f"answer ppl {info.get('ppl_answer')}", flush=True)
    save_file({"input_ids": ids_t, "position_ids": pos3.long().contiguous(), "rope_delta": delta.long(),
               "logits_last": logits_last, "final.m": final_m.contiguous()}, str(args.out / "meta.safetensors"))
    save_file({"input_ids": ids_t, "topk_ids": topk_ids, "topk_logprobs": topk_lp, "tail_mass": tail,
               "next_logprob": next_lp}, str(args.out / "kld.safetensors"),
              metadata={k2: str(v) for k2, v in info.items()})
    json.dump(info, open(args.out / "info.json", "w"), indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
