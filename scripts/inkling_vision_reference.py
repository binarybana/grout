# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "transformers @ git+https://github.com/huggingface/transformers@main",
#   "safetensors",
#   "numpy",
#   "pillow",
#   "torchvision",
# ]
# ///
"""Golden data for grout's Inkling-2 vision encoder.

Generates three deterministic test images, preprocesses them with the real
`Inkling2ImageProcessor`, runs `Inkling2VisionModel` in float32 with the
stock transformers implementation, and dumps one safetensors file per image
under `~/.cache/grout/vision_ref/<name>.safetensors` with per-stage tensors
(pixel_values, image_grid_thw, interp_indices, interp_weights, position_ids,
embeddings, pre_ln, layer_00..layer_22, pooler_output).

Also self-checks: a numpy re-implementation of the interpolation and rope
positions (per src/inkling/TODO.md, History "Image input") must equal the reference tensors.

Usage:
    uv run scripts/inkling_vision_reference.py --model ../hf_models/inkling_2_mini
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel
from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
from transformers.vision_utils import (
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

CACHE = Path("~/.cache/grout/vision_ref").expanduser()
GRID = 32  # posemb_grid_size
MERGE = 2  # spatial_merge_size
PATCH = 20
TILE = 40  # MERGE * PATCH


def make_images(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # small: 203x117 RGB, gradient + shapes (rows=3, cols=6 -> N=18)
    img = Image.new("RGB", (203, 117))
    dr = ImageDraw.Draw(img)
    for y in range(117):
        for x in range(0, 203, 4):
            dr.rectangle([x, y, x + 3, y], fill=(int(255 * x / 203), int(180 * y / 117), int(90 + 100 * (x + y) / 320)))
    dr.ellipse([30, 30, 80, 80], fill=(255, 200, 60))
    dr.rectangle([130, 20, 190, 70], fill=(40, 120, 220))
    dr.polygon([(10, 90), (50, 40), (70, 110)], fill=(30, 200, 120))
    p = out_dir / "small.png"
    img.save(p)
    paths["small"] = p

    # alpha: 90x50 RGBA with partly transparent pixels (rows=2, cols=3 -> N=6)
    img = Image.new("RGBA", (90, 50))
    dr = ImageDraw.Draw(img, "RGBA")
    for y in range(50):
        for x in range(0, 90, 3):
            dr.rectangle([x, y, x + 2, y], fill=(int(200 * x / 90), int(160 * y / 50), 100, int(100 + 155 * (x + y) / 140)))
    for i in range(0, 90, 11):
        for j in range(0, 50, 9):
            dr.rectangle([i, j, i + 5, j + 4], fill=(230, 80, 80, 40))
    p = out_dir / "alpha.png"
    img.save(p)
    paths["alpha"] = p

    # medium: 640x480 RGB, text + shapes (N=192, S=769)
    img = Image.new("RGB", (640, 480), color=(30, 34, 40))
    dr = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    dr.rectangle([0, 0, 640, 60], fill=(220, 225, 230))
    dr.text((30, 16), "GROUT VISION CHECK", fill=(20, 24, 28), font=font)
    dr.ellipse([60, 120, 260, 320], fill=(70, 160, 220))
    dr.rectangle([330, 100, 590, 240], fill=(230, 170, 70))
    dr.polygon([(80, 380), (170, 300), (160, 430)], fill=(90, 200, 110))
    dr.text((320, 300), "The quick brown fox", fill=(235, 235, 235), font=font)
    dr.text((320, 340), "jumps over the lazy dog.", fill=(235, 235, 235), font=font)
    p = out_dir / "medium.png"
    img.save(p)
    paths["medium"] = p
    return paths


def numpy_interpolation(rows: int, cols: int):
    """Per-patch bilinear taps (align_corners=False, clamped). Returns (indices int32[P,4], weights f32[P,4])."""
    Hp, Wp = 2 * rows, 2 * cols
    taps_i, taps_w = [], []
    for tr in range(rows):
        for tc in range(cols):
            for ir in range(2):
                for ic in range(2):
                    r, c = 2 * tr + ir, 2 * tc + ic
                    src_h = (r + 0.5) * GRID / Hp - 0.5
                    src_w = (c + 0.5) * GRID / Wp - 0.5
                    fh = math.floor(src_h)
                    fw = math.floor(src_w)
                    idx4, w4 = [], []
                    for off_h in (0, 1):
                        th = min(max(fh + off_h, 0), GRID - 1)
                        wh = max(0.0, 1.0 - abs(src_h - fh - off_h))
                        for off_w in (0, 1):
                            tw = min(max(fw + off_w, 0), GRID - 1)
                            ww = max(0.0, 1.0 - abs(src_w - fw - off_w))
                            idx4.append(th * GRID + tw)
                            w4.append(wh * ww)
                    taps_i.append(idx4)
                    taps_w.append(w4)
    return np.array(taps_i, dtype=np.int32), np.array(taps_w, dtype=np.float32)


def numpy_positions(rows: int, cols: int):
    """[S, 2] rope position ids: row 0 = (0,0); patch rows 1-indexed."""
    pos = [(0, 0)]
    for tr in range(rows):
        for tc in range(cols):
            for ir in range(2):
                for ic in range(2):
                    pos.append((2 * tr + ir + 1, 2 * tc + ic + 1))
    return np.array(pos, dtype=np.int64)


def map_key(k: str) -> str:
    if k.startswith("model.visual.backbone."):
        rest = k[len("model.visual.backbone."):]
        rest = rest.replace("ln_pre.", "pre_layernorm.")
        rest = rest.replace(".ln_1.", ".layernorm_before.")
        rest = rest.replace(".ln_2.", ".layernorm_after.")
        rest = re.sub(r"\.ls_1\.gamma$", ".lambda_1", rest)
        rest = re.sub(r"\.ls_2\.gamma$", ".lambda_2", rest)
        rest = rest.replace(".c_fc.", ".fc1.")
        rest = rest.replace(".c_proj.", ".fc2.")
        if rest == "embeddings.position_embedding":
            rest = "embeddings.position_embedding.weight"
        return rest
    if k == "model.visual.proj_in.weight":
        return "merger.linear_1.weight"
    if k == "model.visual.proj_out.weight":
        return "merger.linear_2.weight"
    raise ValueError(f"unexpected visual key {k}")


def load_vision_weights(model_dir: Path, config):
    import json

    ckpt = model_dir / "model-00001-of-00001.safetensors"
    idx = json.load(open(model_dir / "model.safetensors.index.json"))
    keys = [k for k in idx["weight_map"] if k.startswith("model.visual.")]
    with safe_open(ckpt, framework="pt") as f:
        state = {}
        for k in keys:
            t = f.get_tensor(k)
            state[map_key(k)] = t.float()
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default=str(CACHE))
    args = parser.parse_args()
    model_dir = Path(args.model).expanduser()
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = make_images(out_dir)

    config = AutoConfig.from_pretrained(model_dir)
    vision_config = config.vision_config
    vision_config._attn_implementation = "eager"
    print("vision config:", type(vision_config).__name__,
          "hidden", vision_config.hidden_size, "layers", vision_config.num_hidden_layers,
          "heads", vision_config.num_attention_heads, "mlp", vision_config.intermediate_size,
          "grid", vision_config.posemb_grid_size, "merge", vision_config.spatial_merge_size,
          "act", vision_config.hidden_act, "eps", vision_config.layer_norm_eps,
          "bias", vision_config.projector_bias, "text_hidden", vision_config.text_hidden_size,
          "rope_theta", vision_config.rope_parameters, "layer_scale_init", vision_config.layer_scale_init_value,
          "init_range", vision_config.initializer_range)

    state = load_vision_weights(model_dir, vision_config)
    print(f"loaded {len(state)} visual tensors")

    processor = Inkling2ImageProcessor()
    device = "cpu"

    for name, path in image_paths.items():
        img = Image.open(path)
        # let the real processor keep the alpha channel for RGBA images
        out = processor(images=[img], return_tensors="pt")
        pixel_values = out["pixel_values"].float()  # [N, 40, 40, 3]
        image_grid_thw = out["image_grid_thw"].long()  # [1, 3]
        rows, cols = int(image_grid_thw[0, 1]), int(image_grid_thw[0, 2])
        N = rows * cols
        Hp, Wp = 2 * rows, 2 * cols
        P = 4 * N
        S = P + 1
        print(f"\n=== {name}: {path.name} rows={rows} cols={cols} N={N} P={P} S={S}")

        # model pieces -------------------------------------------------------
        model = Inkling2VisionModel(vision_config)
        model.eval()
        for p in model.parameters():
            p.data = p.data.float()
        missing, unexpected = model.load_state_dict(state, strict=True)
        print("state_dict load:", missing, unexpected)

        # intermediate capture
        captured: dict[str, torch.Tensor] = {}
        model.embeddings.register_forward_hook(lambda m, i, o: captured.__setitem__("embeddings", o))
        model.pre_layernorm.register_forward_hook(lambda m, i, o: captured.__setitem__("pre_ln", o))
        for i, layer in enumerate(model.layers):
            layer.register_forward_hook(lambda m, i, o, n=f"layer_{i:02d}": captured.__setitem__(n, o))

        with torch.no_grad():
            out = model(pixel_values=pixel_values, image_grid_thw=image_grid_thw)

        pooler_output = out.pooler_output
        last_hidden = out.last_hidden_state
        print("embeddings", tuple(captured["embeddings"].shape), "pre_ln", tuple(captured["pre_ln"].shape),
              "pooler", tuple(pooler_output.shape))
        assert pooler_output.shape == (N, vision_config.text_hidden_size), pooler_output.shape
        assert (pooler_output == pooler_output).all(), "pooler has NaN/inf"
        assert (last_hidden == last_hidden).all()

        # reference tensors for the golden file ------------------------------
        patch_grid_thw = image_grid_thw.cpu() * torch.tensor([1, MERGE, MERGE])
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            patch_grid_thw, GRID, mode="bilinear", align_corners=False, spatial_merge_size=MERGE
        )
        pos_ids_ref = get_vision_position_ids(patch_grid_thw, MERGE)
        # per-row rope positions incl. class row, from the model's own code path
        class_id = torch.arange(1, 2)
        patch_index = torch.arange(P) + torch.repeat_interleave(class_id, P)
        position_ids = torch.zeros(S, 2, dtype=torch.long)
        position_ids[patch_index] = pos_ids_ref.to("cpu") + 1
        assert (position_ids[0] == 0).all()
        assert position_ids.shape == (S, 2)

        # numpy self-checks against the reference ----------------------------
        idx_np, w_np = numpy_interpolation(rows, cols)
        idx_ref = interp_indices.to("cpu").numpy()
        w_ref = interp_weights.to("cpu").numpy()
        np.testing.assert_array_equal(idx_np, idx_ref)
        np.testing.assert_allclose(w_np, w_ref, rtol=1e-6, atol=1e-6)
        pos_np = numpy_positions(rows, cols)
        np.testing.assert_array_equal(pos_np, position_ids.numpy())
        print("numpy self-checks: interpolation + positions OK")

        # save ---------------------------------------------------------------
        tensors = {
            "pixel_values": pixel_values.contiguous(),
            "image_grid_thw": image_grid_thw.contiguous(),
            "interp_indices": interp_indices.to("cpu").to(torch.int32).contiguous(),
            "interp_weights": interp_weights.to("cpu").contiguous(),
            "position_ids": position_ids.contiguous(),
            "embeddings": captured["embeddings"].contiguous(),
            "pre_ln": captured["pre_ln"].contiguous(),
            "pooler_output": pooler_output.contiguous(),
        }
        for i in range(vision_config.num_hidden_layers):
            tensors[f"layer_{i:02d}"] = captured[f"layer_{i:02d}"].contiguous()
        save_file(tensors, str(out_dir / f"{name}.safetensors"))
        print(f"wrote {out_dir / (name + '.safetensors')}")


if __name__ == "__main__":
    main()
