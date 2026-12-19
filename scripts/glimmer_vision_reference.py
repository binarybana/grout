# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "torch==2.15.0",
#   "torchvision==0.29.2",
#   "transformers==5.27.1",
#   "pillow==12.3.0",
#   "safetensors==0.8.0",
#   "numpy",
#   "jinja2",
# ]
# ///
"""Vision oracle for Muse-Glimmer-1.5-30B-NVFP4: upstream image processor and `MuseGlimmerVisionModel` (f32 arithmetic)
on the dequantized vision weights (MXFP8 with power-of-two block scales, W4A16 NVFP4 fc1, rounded once to f16).

The only change to upstream is the 1.5 position order (`use_ij_pos_encoding`, transformers PR #52262, not in 5.27.1):
see `PosOrder`. The text model is the oracle of `glimmer_ref_lib.py`.

  subcommands:
    images   write the test images and the preprocessing fixture (testdata/glimmer/vision)
    tower    per-image dumps into <hf_models>/muse_glimmer_ref/vision/<name>.safetensors, f16 range audit, noise floor
    casts    error budget: single f16 casts, pixel noise, grout's own JPEG decode
    floor    error of ideal f16 casts on every image -> floor.json (read by tests/glimmer_vision.rs)
    positions  grout's position table lookup, rotary angles, windows and token order vs the vendor's code (CPU)
    quality  KL of the text model's answers with grout's embeddings and with a bf16 tower, vs the f32 tower
    layout   use_ij_pos_encoding evidence: answer NLL and greedy answers under each position order
    order    the same question with statistics: paired NLL over 32 random sparse tables
    prompt   full multimodal prompts with greedy continuation (multi_<name>.safetensors)

    gpu-run -m "glimmer vision ref" -M 10 -- uv run scripts/glimmer_vision_reference.py tower

Dump tensors (patch rows are raster over the H/14 x W/14 grid; `rows` / `mrows` are sampled rows):
  rgb [H, W, 3] u8        resized image (pixel_values = (rgb / 255 - .5) / .5, checked here)
  last_fc2_max [1]        max |fc2 output| of block 49 (exceeds f16 on some images)
  grid [2] i64            patch grid (gh, gw)
  rows [R], mrows [S]     sampled patch rows, sampled merged rows
  pos [R, 1536]           interpolated position embedding
  pre [R, 1536]           after ln_pre
  layer.{l} [R, 1536]     output of block l (0, 3, 24, 48, 49)
  post [R, 1536]          after ln_post
  shuffle [S, 6144]       tower output (pixel shuffle)
  adapter [S, 4096]       vision_adapter output
  proj [S, 6656]          vision_projection output (before perception_emb_norm)
  feat [N, 6656]          final embeddings (after perception_emb_norm)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_ref_lib as lib  # noqa: E402
from glimmer_ref_lib import DEV, LayerCache  # noqa: E402

FIX = Path(__file__).resolve().parent.parent / "testdata" / "glimmer" / "vision"
OUT = lib.REF_DIR / "vision"
PATCH, MERGE, PATCH_TOKEN, IMG_START, IMG_END = 14, 2, 200092, 200080, 200081
TOWER_IMAGES = ["square", "wide", "tall", "tiny", "small", "max", "photo", "white", "black", "red", "checker", "noise"]
LAYERS = [0, 3, 24, 48, 49]


# ---- test images -------------------------------------------------------------------------------------------------


def font(size):
    return ImageFont.load_default(size)


def shape(d, kind, box, color):
    x0, y0, x1, y1 = box
    if kind == "circle":
        d.ellipse(box, fill=color)
    elif kind == "square":
        d.rectangle(box, fill=color)
    elif kind == "triangle":
        d.polygon([(x0, y1), (x1, y1), ((x0 + x1) / 2, y0)], fill=color)
    elif kind == "star":
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2
        pts = [(cx + (r if i % 2 == 0 else r * .42) * math.sin(i * math.pi / 5),
                cy - (r if i % 2 == 0 else r * .42) * math.cos(i * math.pi / 5)) for i in range(10)]
        d.polygon(pts, fill=color)


def photo_like(w, h):
    """Procedural landscape: sky gradient, 1/f hills, textured foreground, sun; photographic statistics, no real photo."""
    rng = np.random.default_rng(7)
    f = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :])
    f[0, 0] = 1
    tex = np.stack([np.fft.irfft2(np.fft.rfft2(rng.standard_normal((h, w))) / f ** 1.1, s=(h, w)) for _ in range(3)], -1)
    tex /= tex.std()
    y = np.linspace(0, 1, h)[:, None, None]
    img = (1 - y) * np.array([90, 150, 225.]) + y * np.array([235, 205, 170.]) + 5 * tex
    x = np.arange(w)
    for k, (base, amp, col) in enumerate([(.55, .10, (95, 110, 130)), (.70, .08, (60, 95, 60)), (.85, .05, (40, 60, 30))]):
        walk = np.cumsum(rng.standard_normal(w))
        walk = np.convolve(walk - np.linspace(walk[0], walk[-1], w), np.ones(31) / 31, "same")
        top = h * (base - amp * walk / np.abs(walk).max())
        m = np.arange(h)[:, None] > top[None, :]
        img[m] = (np.array(col) + (10 + 8 * k) * tex)[m]
    yy, xx = np.mgrid[0:h, 0:w]
    sun = np.hypot(yy - h * .22, xx - w * .72) < h * .07
    img[sun] = (255, 244, 200)
    return Image.fromarray(img.clip(0, 255).astype(np.uint8))


def make_images():
    FIX.mkdir(parents=True, exist_ok=True)

    def save(name, im, **kw):
        im.save(FIX / name, **({"optimize": True} if name.endswith("png") else {}), **kw)

    im = Image.new("RGB", (448, 448), "white")          # 32 x 32 patches, no resize, one window
    d = ImageDraw.Draw(im)
    shape(d, "circle", (40, 40, 180, 180), "red")
    shape(d, "square", (270, 40, 410, 180), "blue")
    shape(d, "triangle", (40, 260, 180, 400), "green")
    d.text((262, 300), "HELLO", fill="black", font=font(50))
    save("square.png", im)

    im = Image.new("RGB", (1500, 330), (245, 245, 235))  # wide: resized, 4 windows
    d = ImageDraw.Draw(im)
    for i, (k, c, t) in enumerate([("star", "orange", "A7"), ("circle", "purple", "K2"), ("triangle", "red", "M9"),
                                   ("square", "green", "Q4"), ("circle", "blue", "Z1")]):
        x = 60 + 290 * i
        shape(d, k, (x, 40, x + 170, 210), c)
        d.text((x + 50, 235), t, fill="black", font=font(60))
    save("wide.png", im)

    im = Image.new("RGB", (440, 1410), "white")          # tall: a list, 4 windows
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 440, 130), fill=(30, 40, 90))
    d.text((40, 35), "INVOICE 4821", fill="white", font=font(50))
    for i, (n, v) in enumerate([("Apples", "12.50"), ("Bread", "3.75"), ("Cheese", "21.00"), ("Olives", "6.40"),
                                ("Rice", "8.15"), ("Salt", "1.20")]):
        y = 190 + 170 * i
        d.line((20, y + 110, 420, y + 110), fill=(180, 180, 180), width=3)
        d.text((40, y), n, fill="black", font=font(48))
        d.text((270, y), v, fill=(170, 0, 0), font=font(48))
    d.text((40, 1250), "TOTAL  53.00", fill="black", font=font(56))
    save("tall.png", im)

    im = Image.new("RGB", (20, 11), "yellow")            # 1 x 1 token
    ImageDraw.Draw(im).rectangle((10, 0, 19, 10), fill="blue")
    save("tiny.png", im)
    im = Image.new("RGB", (75, 48), "black")             # upscaled, 2 x 3 tokens
    ImageDraw.Draw(im).ellipse((20, 8, 52, 40), fill="white")
    save("small.png", im)

    im = Image.new("RGB", (2900, 2500), (250, 250, 250))  # over the cap: 4096-token budget, 2 x 3 windows or more
    d = ImageDraw.Draw(im)
    cols = ["red", "blue", "green", "orange", "purple", "black"]
    kinds = ["circle", "square", "triangle", "star"]
    for r in range(4):
        for c in range(5):
            x, y = 90 + 560 * c, 90 + 600 * r
            shape(d, kinds[(r * 2 + c) % 4], (x, y, x + 320, y + 320), cols[(r + 2 * c) % 6])
            d.text((x + 40, y + 350), f"R{r + 1}C{c + 1}", fill="black", font=font(90))
    save("max.png", im)

    # f16 range cases: solid colours and the highest contrast (14 px checkerboard, 1-bit noise)
    for name, c in [("white", (255, 255, 255)), ("black", (0, 0, 0)), ("red", (255, 0, 0))]:
        save(f"{name}.png", Image.new("RGB", (560, 392), c))
    yy, xx = np.mgrid[0:392, 0:560]
    save("checker.png", Image.fromarray((((yy // 14 + xx // 14) % 2) * 255).astype(np.uint8)).convert("RGB"))
    bits = np.random.default_rng(3).integers(0, 2, (392, 560, 3), dtype=np.uint8) * 255
    save("noise.png", Image.fromarray(bits))

    ph = photo_like(1200, 800)
    save("photo.jpg", ph, quality=88)
    # input-format cases (preprocessing only)
    sm = ph.resize((300, 200), Image.LANCZOS)
    a = np.asarray(sm)
    alpha = (np.hypot(*np.mgrid[-100:100, -150:150]) < 110) * 255 * (np.linspace(0.2, 1, 300)[None, :])
    save("rgba.png", Image.fromarray(np.dstack([a, alpha.astype(np.uint8)])))
    save("gray.png", sm.convert("L"))
    save("gray_alpha.png", Image.fromarray(np.dstack([np.asarray(sm.convert("L")), alpha.astype(np.uint8)]), "LA"))
    pal = sm.quantize(32)
    save("palette.png", pal)
    save("palette_trns.png", pal, transparency=3)
    ex = Image.Exif()
    ex[0x0112] = 6                                       # rotate 90 CW to display
    save("exif6.jpg", sm, quality=92, exif=ex)
    buf = io.BytesIO()
    sm.save(buf, "PNG")
    (FIX / "corrupt.png").write_bytes(buf.getvalue()[:20000])
    (FIX / "not_an_image.png").write_bytes(b"\x89PNG\r\n\x1a\nnope")


# ---- preprocessing -----------------------------------------------------------------------------------------------


def processor(**kw):
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor

    cfg = json.loads((lib.NVFP4_DIR / "processor_config.json").read_text())["image_processor"]
    cfg.pop("image_processor_type")
    return MuseGlimmerImageProcessor(**(cfg | kw))


def load(name) -> Image.Image:
    from transformers.image_utils import load_image

    p = next(FIX.glob(f"{name}.*"))
    return load_image(str(p))                            # applies EXIF, converts (no alpha handling: the processor's job)


def open_raw(name) -> Image.Image:
    im = Image.open(next(FIX.glob(f"{name}.*")))
    im.load()
    return ImageOps.exif_transpose(im)


def unpatchify(pv, gh, gw):
    p = pv.reshape(gh, gw, 2, 3, PATCH, PATCH)
    assert torch.equal(p[:, :, 0], p[:, :, 1])
    return p[:, :, 0].permute(0, 3, 1, 4, 2).reshape(gh * PATCH, gw * PATCH, 3)


def preprocess(im, proc):
    """(pixel_values, gh, gw, rgb u8) of the upstream processor; `rgb` is recovered exactly."""
    o = proc(images=[im], return_tensors="pt")
    _, gh, gw = o["image_grid_thw"][0].tolist()
    f = (unpatchify(o["pixel_values"], gh, gw) * .5 + .5) * 255
    rgb = f.round()
    assert (f - rgb).abs().max() < 1e-3, (f - rgb).abs().max()
    return o["pixel_values"], gh, gw, rgb.to(torch.uint8).contiguous()


def pil_path(im, gh, gw):
    from transformers.image_transforms import convert_to_rgb

    rgb = Image.fromarray(np.asarray(convert_to_rgb(im, return_numpy=True)))
    return torch.from_numpy(np.array(rgb.resize((gw * PATCH, gh * PATCH), Image.LANCZOS)))


def cmd_images(_):
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import smart_resize

    make_images()
    proc, cases = processor(), {}
    for p in sorted(FIX.iterdir()):
        if p.stem in ("cases", "corrupt", "not_an_image") or p.suffix == ".json" or p.name.startswith("resized_"):
            continue
        raw = open_raw(p.stem)
        _, gh, gw, rgb = preprocess(raw, proc)
        pil = pil_path(raw, gh, gw)
        diff = (rgb.int() - pil.int()).abs()
        via_load = preprocess(load(p.stem), proc)[3]
        cases[p.name] = {"gh": gh, "gw": gw, "crc32": zlib.crc32(pil.numpy().tobytes()),
                         "crc32_processor": zlib.crc32(rgb.numpy().tobytes())}
        print(f"{p.name:18} {raw.size} {raw.mode} -> {gw * 14}x{gh * 14} tokens {gh * gw // 4}  torchvision vs Pillow: max "
              f"{int(diff.max())}, differing {float((diff > 0).float().mean()):.5f}; load_image() path same: "
              f"{torch.equal(via_load, rgb)}; {p.stat().st_size} B")
        if p.name in ("exif6.jpg",):
            Image.fromarray(pil.numpy()).save(FIX / "resized_exif6.png", optimize=True)
    grids = []
    for h, w in [(1, 1), (28, 28), (29, 27), (1000, 1), (1, 5000), (14, 14), (448, 448), (333, 777), (1080, 1920), (1792, 1792),
                 (1793, 1792), (2160, 3840), (4000, 3000), (10000, 100), (100, 30000), (3024, 4032), (45, 61), (720, 1280)]:
        for mt in (4096, 1024, 64):
            grids.append([h, w, mt, *smart_resize(h, w, 28, mt)])
    (FIX / "cases.json").write_text(json.dumps({"images": cases, "smart_resize": grids}, indent=0))
    print("fixture bytes", sum(p.stat().st_size for p in FIX.iterdir()))


# ---- tower -------------------------------------------------------------------------------------------------------


class PosOrder:
    """How patch (h, w) of a gh x gw raster reads the 32 x 32 table.
    ij:         table[row ~ h, col ~ w] (1.5, PR #52262; upstream's own helper called with the unswapped grid)
    xy:         5.27.1 as released (grid swapped, raster order unchanged: scrambled on non-square images)
    transposed: table[row ~ w, col ~ h] for every patch"""

    current = "ij"


class Tower:
    def __init__(self, round_f16=True, dtype=torch.float32):
        from transformers.models.muse_glimmer import modeling_muse_glimmer as mg
        from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerVisionConfig

        self.mg, ck, self.dtype = mg, lib.Ckpt(lib.NVFP4_DIR), dtype
        d = json.loads((lib.NVFP4_DIR / "config.json").read_text())["vision_config"]
        d.pop("model_type")
        self.ij = d.pop("use_ij_pos_encoding")
        d.pop("video_compression_ratio")
        d["rope_parameters"] = {"rope_theta": d["rope_parameters"]["rope_theta"], "rope_type": "axial"}
        assert self.ij
        cfg = MuseGlimmerVisionConfig(**d)
        cfg._attn_implementation = "sdpa"
        self.cfg = cfg
        with torch.device("meta"):
            self.m = mg.MuseGlimmerVisionModel(cfg)
        sd = {}
        for n, _ in self.m.named_parameters():
            full = "model.vision_tower." + n
            mod = full.rsplit(".", 1)[0]
            if n.endswith(".weight") and (mod + ".weight_scale_2" in ck or mod + ".weight_scale_inv" in ck):
                sd[n] = lib.PackedLinear(ck, mod, DEV, round_f16).dense().to(dtype)
                assert sd[n].isfinite().all(), f"{n}: weight overflows f16"
            else:
                sd[n] = ck.get(full, DEV).float().to(dtype)
        self.m.load_state_dict(sd, strict=True, assign=True)
        self.m.rotary_emb = mg.MuseGlimmerVisionRotaryEmbedding(cfg).to(DEV)
        self.m.eval()
        self.fc1, self.fc2 = (ck.get(f"model.vision_adapter.{x}.weight", DEV).float().to(dtype) for x in ("fc1", "fc2"))
        self.proj = ck.get("model.vision_projection.weight", DEV).float().to(dtype)

        orig = mg.get_vision_interpolation_indices_and_weights

        def interp(grid_thw, **kw):                      # grid_thw arrives swapped (t, w, h)
            if PosOrder.current == "xy":
                return orig(grid_thw, **kw)
            g = grid_thw[:, [0, 2, 1]]
            idx, w = orig(g, **kw)
            if PosOrder.current == "transposed":
                idx = (idx % 32) * 32 + idx // 32
            return idx, w

        mg.get_vision_interpolation_indices_and_weights = interp
        self._orig = (mg, orig)

    def close(self):
        mg, orig = self._orig
        mg.get_vision_interpolation_indices_and_weights = orig

    @torch.no_grad()
    def __call__(self, pv, gh, gw, rec=None, audit=None):
        """Final embeddings [N, 6656]; `rec` collects stage outputs (raster order), `audit` max |x| at cast points."""
        F = torch.nn.functional
        hooks, inv = [], None
        if rec is not None or audit is not None:
            idx, _ = self.mg.get_vision_window_index(torch.tensor([[1, gh, gw]]), spatial_merge_size=1, window_size=448,
                                                     patch_size=14, kwargs={})
            inv = torch.argsort(idx).to(DEV)

        def note(k, x):
            if audit is not None:
                v = float(x.abs().max())
                audit[k] = max(audit.get(k, 0.), v)

        if rec is not None:
            hooks.append(self.m.patch_embedder.patch_embedding.register_forward_hook(
                lambda m, a, o: rec.__setitem__("_embed", o)))
            hooks.append(self.m.patch_embedder.register_forward_hook(
                lambda m, a, o: rec.__setitem__("pos", o - rec.pop("_embed"))))
            hooks.append(self.m.ln_pre.register_forward_hook(lambda m, a, o: rec.__setitem__("pre", o)))
            hooks.append(self.m.ln_post.register_forward_hook(lambda m, a, o: rec.__setitem__("post", o)))
            for l in LAYERS:
                hooks.append(self.m.layers[l].register_forward_hook(
                    lambda m, a, o, l=l: rec.__setitem__(f"layer.{l}", o[inv])))
        if audit is not None:
            for l, b in enumerate(self.m.layers):
                for n, mod in [("norm1", b.norm1), ("q", b.attn.q_proj), ("k", b.attn.k_proj), ("v", b.attn.v_proj),
                               ("attn_proj_out", b.attn.proj), ("norm2", b.norm2), ("fc1_out", b.mlp.fc1),
                               ("fc2_out", b.mlp.fc2), ("stream", b)]:
                    hooks.append(mod.register_forward_hook(lambda m, a, o, n=n, l=l: note(f"{n}.{l}", o)))
                hooks.append(b.attn.proj.register_forward_pre_hook(lambda m, a, l=l: note(f"attn_out.{l}", a[0])))
                hooks.append(b.mlp.fc2.register_forward_pre_hook(lambda m, a, l=l: note(f"gelu.{l}", a[0])))
        try:
            s = self.m(pixel_values=pv.to(DEV, self.dtype), grid_thw=torch.tensor([[1, gh, gw]], device=DEV)).last_hidden_state
        finally:
            for x in hooks:
                x.remove()
        a1 = F.gelu(s @ self.fc1.T)
        a2 = F.gelu(a1 @ self.fc2.T)
        p = a2 @ self.proj.T
        for k, x in [("shuffle.x", s), ("adapter1.x", a1), ("adapter2.x", a2), ("proj.x", p)]:
            note(k, x)
        out = p.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + 1e-5)
        if rec is not None:
            rec |= {"shuffle": s, "adapter": a2, "proj": p}
        return out


def relcos(a, b):
    a, b = a.double(), b.double()
    cos = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))
    return float((a - b).norm() / b.norm()), float(cos.min())


def cmd_tower(args):
    OUT.mkdir(parents=True, exist_ok=True)
    proc, info, audit = processor(), {}, {}
    tw = Tower()
    names = args.only.split(",") if args.only else TOWER_IMAGES
    for name in names:
        pv, gh, gw, rgb = preprocess(open_raw(name), proc)
        rgb_pil = pil_path(open_raw(name), gh, gw)
        n = gh * gw
        rows = torch.arange(n) if n <= 256 else torch.linspace(0, n - 1, 256).long()
        mrows = torch.arange(n // 4) if n <= 1024 else torch.linspace(0, n // 4 - 1, 256).long()
        rec, one, t = {}, {}, time.time()
        feat = tw(pv, gh, gw, rec, one)
        for k, v in one.items():
            audit[k] = max(audit.get(k, 0.), v)
        t = time.time() - t
        out = {"last_fc2_max": torch.tensor([one["fc2_out.49"]]), "rgb": rgb, "grid": torch.tensor([gh, gw]), "rows": rows, "mrows": mrows, "feat": feat}
        for k in rec:
            r = mrows if k in ("shuffle", "adapter", "proj") else rows
            out[k] = rec[k][r.to(DEV)]
        out = {k: v.cpu().contiguous() for k, v in out.items()}
        save_file(out, OUT / f"{name}.safetensors")
        info[name] = {"grid": [gh, gw], "tokens": n // 4, "processor_equals_pillow": torch.equal(rgb, rgb_pil),
                      "last_fc2_max": one["fc2_out.49"]}
        print(name, info[name], f"{t:.2f}s", flush=True)
    worst = {}
    for k, v in audit.items():
        kind, l = k.split(".")
        if v > worst.get(kind, (0,))[0]:
            worst[kind] = (round(v, 2), l)
    print("f16 range audit (max |x|, layer):", worst)
    print("last block fc2 output per image:", {k: v["last_fc2_max"] for k, v in info.items()})
    top = sorted(((v, k) for k, v in audit.items() if k.startswith(("fc2_out", "stream"))), reverse=True)[:8]
    print("largest fc2_out / stream:", top)
    tw.close()
    del tw
    torch.cuda.empty_cache()
    for label, kw in [("weights not rounded to f16", dict(round_f16=False)), ("everything in bf16 (upstream's dtype)", dict(dtype=torch.bfloat16)),
                      ("everything in f16", dict(dtype=torch.float16))]:
        tw = Tower(**kw)
        for name in names:
            d = load_file(OUT / f"{name}.safetensors")
            gh, gw = d["grid"].tolist()
            pv, *_ = preprocess(open_raw(name), proc)
            r, c = relcos(tw(pv, gh, gw).cpu(), d["feat"])
            info[name][label] = {"rel_l2": r, "min_cos": c}
            print(f"noise floor: {label}: {name}: rel L2 {r:.2e}, min cosine {c:.6f}", flush=True)
        tw.close()
        del tw
        torch.cuda.empty_cache()
    (OUT / "manifest.json").write_text(json.dumps({"images": info, "audit": worst}, indent=1))


class RoundCasts:
    """Rounds tower activations to f16 at the engine's cast points, in f32 arithmetic. `scale` != 1 moves the rounding
    grid: an equally accurate, independent realisation of the same error."""

    def __init__(self, tw, kinds, layers=range(50), scale=1.):
        self.h = []
        r = lambda x: (x * scale).half().float() / scale  # noqa: E731
        for l in layers:
            b = tw.m.layers[l]
            for k, mod in [("ln1", b.norm1), ("ln2", b.norm2), ("q", b.attn.q_proj), ("k", b.attn.k_proj), ("v", b.attn.v_proj)]:
                if k in kinds:
                    self.h.append(mod.register_forward_hook(lambda m, a, o: r(o)))
            for k, mod in [("attn", b.attn.proj), ("gelu", b.mlp.fc2)]:
                if k in kinds:
                    self.h.append(mod.register_forward_pre_hook(lambda m, a: (r(a[0]),)))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for h in self.h:
            h.remove()


def cmd_casts(args):
    """Which f16 cast costs how much: final-embedding error of the f32 tower with single casts emulated."""
    tw = Tower()
    OUT.mkdir(parents=True, exist_ok=True)
    allk = ["ln1", "q", "k", "v", "attn", "ln2", "gelu"]
    sets = [(k, [k], range(50)) for k in allk] + [("all", allk, range(50)), ("all, layers 0-24", allk, range(25)),
            ("all, layers 25-47", allk, range(25, 48)), ("all, layer 48", allk, [48]), ("all, layer 49", allk, [49])]
    for name in args.only.split(","):
        d = load_file(OUT / f"{name}.safetensors")
        gh, gw = d["grid"].tolist()
        pv = preprocess(open_raw(name), processor())[0]
        curve = {}
        hooks = [b.register_forward_hook(lambda m, a, o, l=l: curve.__setitem__(l, o.norm(dim=-1).cpu())) for l, b in enumerate(tw.m.layers)]
        base = tw(pv, gh, gw)
        for h in hooks:
            h.remove()
        print(f"{name}: row norm of the stream, median / max:", " ".join(f"{l}:{float(v.median()):.0f}/{float(v.max()):.0f}" for l, v in curve.items() if l % 4 == 3 or l > 44))
        for label, kinds, layers in sets:
            with RoundCasts(tw, kinds, layers):
                r, c = relcos(tw(pv, gh, gw), base)
            print(f"{name}: f16 at {label:18} rel L2 {r:.2e}  min cosine {c:.6f}", flush=True)
        for eps in (1e-6, 1e-5, 1e-4):
            torch.manual_seed(0)
            r, c = relcos(tw(pv + eps * torch.randn_like(pv), gh, gw), base)
            print(f"{name}: pixel noise sigma {eps:.0e}   rel L2 {r:.2e}  min cosine {c:.6f}", flush=True)
        alt = OUT / f"{name}.ours.png"                   # pixels as decoded by grout (tests/glimmer_vision.rs)
        if alt.exists():
            rgb = torch.from_numpy(np.array(Image.open(alt)))
            p = (rgb.permute(2, 0, 1)[None].float() / 255 - .5) / .5
            pv2 = processor().patchify(p, patch_size=14, temporal_patch_size=2)[0][0]
            r, c = relcos(tw(pv2, gh, gw), base)
            print(f"{name}: reference tower on grout's decoded pixels (max diff {int((rgb.int() - d['rgb'].int()).abs().max())}): "
                  f"rel L2 {r:.2e}  min cosine {c:.6f}", flush=True)
            save_file({"feat": tw(pv2, gh, gw).cpu()}, OUT / f"{name}.ours.safetensors")
    tw.close()


def cmd_floor(_):
    tw, out = Tower(), {}
    for name in TOWER_IMAGES:
        d = load_file(OUT / f"{name}.safetensors")
        gh, gw = d["grid"].tolist()
        runs = []
        for scale in (1., 1.1, 1.3, 1.7):
            rec, one = {}, {}
            with RoundCasts(tw, ["ln1", "q", "k", "v", "attn", "ln2", "gelu"], scale=scale):
                f = tw(preprocess(open_raw(name), processor())[0], gh, gw, rec, one).cpu()
            r, c = relcos(f, d["feat"])
            cos = torch.nn.functional.cosine_similarity(f.double(), d["feat"].double(), dim=-1)
            rows = d["rows"].to(DEV)
            run = {"rel_l2": r, "min_cos": c, "below_0.999": int((cos < .999).sum())}
            for k in ("layer.49", "post"):
                run[k] = relcos(rec[k][rows].cpu(), d[k])
            run["last_fc2_dev"] = abs(one["fc2_out.49"] / float(d["last_fc2_max"][0]) - 1)
            runs.append(run)
        out[name] = {"tokens": len(d["feat"]), "runs": runs}
        print(name, len(d["feat"]), *runs, sep="\n  ", flush=True)
    (OUT / "floor.json").write_text(json.dumps(out, indent=1))


def cmd_positions(args):
    """CPU only. grout's host-side plan (`export_plans` in tests/glimmer_vision.rs) against the vendor's own
    preprocessing (ExecuTorch examples/models/muse-glimmer/vision/precompute.py) and the released transformers helper."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("vendor_precompute", args.vendor)
    v = importlib.util.module_from_spec(spec)
    sys.modules["vendor_precompute"] = v
    spec.loader.exec_module(v)
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

    raw = lib.Ckpt(lib.NVFP4_DIR).get("model.vision_tower.patch_embedder.position_embedding_table.weight", "cpu")
    table, cfg, plans = raw.float(), v.MuseGlimmerVisionConfig(pos_emb_ij=True), load_file(OUT / "plans.safetensors")
    xy = v.MuseGlimmerVisionConfig(pos_emb_ij=False)
    print("table", tuple(raw.shape), raw.dtype)
    for key in sorted({k.split(".")[0] for k in plans}):
        gh, gw = map(int, key.split("x"))
        p = {k.split(".")[1]: t for k, t in plans.items() if k.startswith(key + ".")}
        n, order = gh * gw, p["raster"].long()

        def mine(idx, w):
            return (table[idx.long()] * w[..., None]).sum(1)

        ours = torch.empty(n, table.shape[1])
        ours[order] = mine(p["tap_idx"][:n], p["tap_w"][:n])          # back to the vendor's raster order
        d = lambda a, b: f"max |diff| {float((a - b).abs().max()):.2e}, rel L2 {float((a - b).norm() / b.norm()):.2e}"  # noqa: E731
        print(f"{key}: position embeddings vs")
        print("   vendor ij, f32:           ", d(ours, v.interpolate_pos_emb(table, gh, gw, cfg)[0]))
        print("   vendor ij, table's dtype: ", d(ours, v.interpolate_pos_emb(raw, gh, gw, cfg)[0].float()))
        print("   vendor xy (1.0), f32:     ", d(ours, v.interpolate_pos_emb(table, gh, gw, xy)[0]))
        idx, w = mg.get_vision_interpolation_indices_and_weights(torch.tensor([[1, gh, gw]]), num_grid_per_side=32, mode="bilinear",
                                                                 align_corners=False, spatial_merge_size=1, padding="zeros")
        t = mine(idx, w)
        print("   transformers, unswapped:  ", d(ours, t))
        cos, sin = v.make_2d_rope(gh, gw, cfg)
        print("   rotary cos / sin:          max |diff|", float((p["cos"][:n] - cos[order]).abs().max()), float((p["sin"][:n] - sin[order]).abs().max()))
        perm, lens = v.sparse_perm_and_slens(gh, gw, cfg)
        lens, start, same = [x for x in lens if x], 0, True
        rows = p["window"].long()
        for length in lens:                                          # same windows, in the same sequence, as sets of patches
            same &= torch.equal(order[start:start + length].sort().values, perm[start:start + length].sort().values)
            tiles = rows[start // 64:(start + length + 63) // 64]
            same &= bool((tiles == torch.tensor([start // 64, (start + length + 63) // 64, start + length])).all())
            start += length
        # A token = 4 consecutive rows, top left, top right, bottom left, bottom right, stored at its raster index.
        blocks = torch.empty(n // 4, 4, dtype=torch.long)
        blocks[p["token_dst"][:n // 4].long()] = order.view(-1, 4)
        print("   windows and key ranges equal:", same and start == n, "| patches of every output token equal:",
              torch.equal(blocks.reshape(-1), v.pixel_shuffle_perm(gh, gw, cfg)))


# ---- text side ---------------------------------------------------------------------------------------------------


def chat(tok, content, **kw):
    """Template ids with every `<|patch|>` left single; the clock is pinned as in glimmer_reference.py."""
    import glimmer_reference as gr

    return gr.chat_ids(tok, [{"role": "user", "content": content}], **kw)


def expand(ids, counts):
    out, spans, it = [], [], iter(counts)
    for t in ids:
        if t == PATCH_TOKEN:
            n = next(it)
            out.append(IMG_START)
            spans.append((len(out), n))
            out += [PATCH_TOKEN] * n + [IMG_END]
        else:
            out.append(t)
    assert next(it, None) is None
    return out, spans


def embeds(lm, ids, spans, feats):
    h = lm.embed_ids(torch.tensor([0 if t == PATCH_TOKEN else t for t in ids]))
    for (a, n), f in zip(spans, feats):
        h[a:a + n] = f.to(DEV)
    return h


@torch.no_grad()
def nll(lm, ids, spans, feats, answer):
    """Mean NLL per token of `answer` after the prompt."""
    caches = [LayerCache(keep=False) for _ in range(lm.cfg.num_hidden_layers)]
    full = ids + answer
    h = lm.forward(embeds(lm, full, spans, feats), torch.arange(len(full), device=DEV), caches)
    lp = lm.logits(lm.final(h[len(ids) - 1:-1])).log_softmax(-1)
    return float(-lp.gather(1, torch.tensor(answer, device=DEV)[:, None]).mean())


LAYOUT = [
    ("wide", "List every shape in this image from left to right, with its color and the label below it. Reply only with the list, "
             "separated by commas.",
     "orange star A7, purple circle K2, red triangle M9, green square Q4, blue circle Z1"),
    ("tall", "Transcribe this image line by line, from top to bottom. Reply only with the text.",
     "INVOICE 4821\nApples 12.50\nBread 3.75\nCheese 21.00\nOlives 6.40\nRice 8.15\nSalt 1.20\nTOTAL 53.00"),
    ("max", "What is the shape, its color and its label in row 3, column 4? Reply in one short phrase.", None),
    ("wide", "Which shape is immediately to the right of the red triangle? Reply with its color, name and label.",
     "Green square, Q4"),
    ("square", "Describe the position of each item in this image: top left, top right, bottom left, bottom right. One per line.",
     "Top left: red circle\nTop right: blue square\nBottom left: green triangle\nBottom right: the text \"HELLO\""),
]


def cmd_layout(_):
    tok, proc = lib.tokenizer(), processor()
    tw, feats = Tower(), {}
    for order in ("ij", "xy", "transposed"):
        PosOrder.current = order
        for name in {x[0] for x in LAYOUT}:
            pv, gh, gw, _ = preprocess(open_raw(name), proc)
            feats[order, name] = tw(pv, gh, gw).cpu()
    PosOrder.current = "ij"
    tw.close()
    del tw
    torch.cuda.empty_cache()
    lm, res = lib.TextOracle(), []
    for name, q, ans in LAYOUT:
        ids0 = chat(tok, [{"type": "image"}, {"type": "text", "text": q}], reasoning_effort="low")
        ids0 += tok.encode(" to=user<|message|>", add_special_tokens=False)  # answer directly, no reasoning block
        for order in ("ij", "xy", "transposed"):
            f = feats[order, name]
            ids, spans = expand(ids0, [len(f)])
            with torch.no_grad():
                out, _ = lm.generate(ids, 72, embeds=embeds(lm, ids, spans, [f]))
            r = {"image": name, "order": order, "greedy": tok.decode(out), "q": q}
            if ans:
                r["nll"] = nll(lm, ids, spans, [f], tok.encode(ans, add_special_tokens=False))
            res.append(r)
            print(json.dumps(r), flush=True)
    (OUT / "layout.json").write_text(json.dumps(res, indent=1))


def grid_image(rng, rows, cols, hard=False):
    """Sparse table of random codes; empty cells make the answer depend on position, not only on reading order."""
    cw, ch, size, empty = (64, 48, 15, .8) if hard else (104, 64, 24, .4)
    im = Image.new("RGB", (cols * cw, rows * ch), "white")
    d, lines = ImageDraw.Draw(im), []
    for r in range(rows):
        line = []
        for c in range(cols):
            if rng.random() < empty:
                line.append("-")
                continue
            code = "".join(rng.choice(list("ABCDEFHKLMNPRTXZ234679"), 3))
            d.text((c * cw + 22 + int(rng.integers(-8, 9)), r * ch + 18 + int(rng.integers(-6, 7))), code,
                   fill=tuple(int(x) for x in rng.integers(0, 150, 3)), font=font(size))
            line.append(code)
        lines.append(" ".join(line))
    return im, "\n".join(lines)


def cmd_order(args):
    """Paired comparison fixed in advance: mean over images of NLL(other order) - NLL(ij) of the exact transcription,
    for 16 wide and 16 tall random tables. Positive = `ij` describes the layout better."""
    tok, proc, rng = lib.tokenizer(), processor(), np.random.default_rng(2026 + args.hard)
    shapes = [(7, 24), (30, 5)] if args.hard else [(5, 15), (22, 4)]
    tw, data = Tower(), []
    for i in range(args.images):
        im, ans = grid_image(rng, *shapes[i % 2], args.hard)
        pv, gh, gw, _ = preprocess(im, proc)
        f = {}
        for PosOrder.current in ("ij", "xy", "transposed"):
            f[PosOrder.current] = tw(pv, gh, gw).cpu()
        data.append((im.size, ans, f))
    PosOrder.current = "ij"
    tw.close()
    del tw
    torch.cuda.empty_cache()
    lm = lib.TextOracle()
    res = {o: [] for o in ("ij", "xy", "transposed")}
    for i, (size, ans, f) in enumerate(data):
        rows, cols = shapes[i % 2]
        q = (f"This image is a table with {rows} rows and {cols} columns. Transcribe it row by row, one line per row, cells separated "
             "by one space, and write - for an empty cell. Reply only with the table.")
        ids = chat(tok, [{"type": "image"}, {"type": "text", "text": q}], reasoning_effort="low")
        ids += tok.encode(" to=user<|message|>", add_special_tokens=False)
        ids, spans = expand(ids, [len(f["ij"])])
        for o in res:
            res[o].append(nll(lm, ids, spans, [f[o]], tok.encode(ans, add_special_tokens=False)))
        print(i, size, {o: round(v[-1], 4) for o, v in res.items()}, flush=True)
    d = [relcos(f[o], f["ij"])[0] for _, _, f in data for o in ("xy", "transposed")]
    out = {"nll": res, "feature_rel_l2": d}
    print(f"features vs ij, mean rel L2: xy {np.mean(d[::2]):.3f}, transposed {np.mean(d[1::2]):.3f}")
    for o in ("xy", "transposed"):
        for part, sl in [("all", slice(None)), ("wide", slice(0, None, 2)), ("tall", slice(1, None, 2))]:
            d = (np.array(res[o]) - np.array(res["ij"]))[sl]
            se = d.std(ddof=1) / len(d) ** .5
            out[f"{o} - ij, {part}"] = [float(d.mean()), float(se), int((d > 0).sum()), len(d)]
            print(f"{o} - ij, {part}: mean {d.mean():+.4f} nats/token, standard error {se:.4f}, ij better on {(d > 0).sum()}/{len(d)}")
    (OUT / f"order{'_hard' if args.hard else ''}.json").write_text(json.dumps(out, indent=1))


PROMPTS = {
    "square": (["square"], "Describe this image in one sentence."),
    "wide": (["wide"], "List every shape from left to right with its color and label."),
    "two": (["tall", "wide"], "First image: what is the total? Second image: what is the label under the green square?"),
    "max": (["max"], "Which label is under the shape in row 2, column 3, and what shape is it?"),
}


@torch.no_grad()
def cmd_quality(_):
    """Greedy answer with the f32 tower's embeddings, then full-vocabulary KL at every answer position with the others."""
    tok, proc = lib.tokenizer(), processor()
    items = [("wide", "Describe this image in detail, from left to right."), ("tall", "Transcribe this image and check the total."),
             ("photo", "Describe this picture in detail."), ("max", "List all shapes row by row with their colors and labels.")]
    ref = {n: load_file(OUT / f"{n}.safetensors")["feat"] for n, _ in items}
    tw = Tower(dtype=torch.bfloat16)
    alt = {n: {"bf16 tower": tw(*preprocess(open_raw(n), proc)[:3]).cpu(),
               "grout, from file": load_file(OUT / f"{n}.grout.safetensors")["feat"],
               "grout, same pixels": load_file(OUT / f"{n}.grout.safetensors")["feat_same_pixels"]} for n, _ in items}
    tw.close()
    del tw
    torch.cuda.empty_cache()
    lm = lib.TextOracle()
    for n, q in items:
        ids = chat(tok, [{"type": "image"}, {"type": "text", "text": q}], reasoning_effort="low")
        ids += tok.encode(" to=user<|message|>", add_special_tokens=False)
        ids, spans = expand(ids, [len(ref[n])])
        out, _ = lm.generate(ids, 96, embeds=embeds(lm, ids, spans, [ref[n]]))

        def logp(f):
            full = ids + out[:-1]
            caches = [LayerCache(keep=False) for _ in range(lm.cfg.num_hidden_layers)]
            h = lm.forward(embeds(lm, full, spans, [f]), torch.arange(len(full), device=DEV), caches)
            return lm.logits(lm.final(h[len(ids) - 1:])).double().log_softmax(-1)

        a = logp(ref[n])
        print(f"{n}: {tok.decode(out)!r}")
        for k, f in alt[n].items():
            b = logp(f)
            kl = (a.exp() * (a - b)).sum(-1)
            print(f"  {k:20} mean KL {float(kl.mean()):.2e}  max {float(kl.max()):.2e}  top-1 differs {int((a.argmax(-1) != b.argmax(-1)).sum())}/{len(kl)}", flush=True)


def cmd_prompt(args):
    tok, proc = lib.tokenizer(), processor()
    feats = {n: load_file(OUT / f"{n}.safetensors")["feat"] for n in {x for v in PROMPTS.values() for x in v[0]}}
    lm = lib.TextOracle()
    for name, (imgs, q) in PROMPTS.items():
        ids = chat(tok, [{"type": "image"}] * len(imgs) + [{"type": "text", "text": q}], reasoning_effort="low")
        ids, spans = expand(ids, [len(feats[i]) for i in imgs])
        caches = [LayerCache() for _ in range(lm.cfg.num_hidden_layers)]
        with torch.no_grad():
            h = lm.forward(embeds(lm, ids, spans, [feats[i] for i in imgs]), torch.arange(len(ids), device=DEV), caches)
            toks, logits, pos = [], [], torch.tensor([len(ids) - 1], device=DEV)
            h = h[-1:]
            for _ in range(args.n):
                lg = lm.logits(lm.final(h))[0]
                logits.append(lg.cpu())
                toks.append(int(lg.argmax()))
                if toks[-1] in (200001, 200008):
                    break
                pos = pos + 1
                h = lm.forward(lm.embed_ids(torch.tensor(toks[-1:])), pos, caches)
        lg = torch.stack(logits)
        top = lg.topk(2).values
        save_file({"input_ids": torch.tensor(ids), "spans": torch.tensor(spans), "gen_tokens": torch.tensor(toks),
                   "gen_logits": lg, "top2_gap": (top[:, 0] - top[:, 1]).contiguous()}, OUT / f"multi_{name}.safetensors",
                  metadata={"images": ",".join(imgs), "prompt": q, "text": tok.decode(toks)})
        print(f"{name}: T={len(ids)} spans={spans} min gap {float((top[:, 0] - top[:, 1]).min()):.3f}\n  {tok.decode(toks)!r}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("images").set_defaults(f=cmd_images)
    s = sub.add_parser("tower")
    s.add_argument("--only")
    s.set_defaults(f=cmd_tower)
    s = sub.add_parser("casts")
    s.add_argument("--only", default="square,wide,photo,checker,tiny")
    s.set_defaults(f=cmd_casts)
    s = sub.add_parser("positions")
    s.add_argument("--vendor", required=True, help="path of the vendor's vision/precompute.py")
    s.set_defaults(f=cmd_positions)
    sub.add_parser("floor").set_defaults(f=cmd_floor)
    sub.add_parser("quality").set_defaults(f=cmd_quality)
    sub.add_parser("layout").set_defaults(f=cmd_layout)
    s = sub.add_parser("order")
    s.add_argument("--images", type=int, default=32)
    s.add_argument("--hard", action="store_true", help="7 x 24 / 30 x 5 tables, small print, 80%% empty cells")
    s.set_defaults(f=cmd_order)
    s = sub.add_parser("prompt")
    s.add_argument("-n", type=int, default=48)
    s.set_defaults(f=cmd_prompt)
    args = ap.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
