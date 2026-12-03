# PLAN: image input for Inkling-2-Mini in grout (`--image`)

Goal: accept images in OpenAI chat requests (`image_url` content parts with
`data:` URLs, as the pi agent sends them), run the checkpoint's vision encoder
on the GPU, and feed the resulting embeddings to the existing text engine.

Read this whole file before starting. Work phase by phase. Each phase ends with
a gate (tests that must pass) and a `jj` change. Don't start a phase until the
previous gate passes. If a gate fails and you can't find why within a few
attempts, stop and report what you measured; don't loosen a gate to make it
pass.

---

## 0. Ground rules (read first)

### Version control
- Use `jj` only. Never run `git`. One change per phase:
  `jj describe -m "vision phase N: ..."`, then `jj new`.
- Don't create bookmarks, don't push.

### You are running on the GPU you are developing for
You (the agent) are being served by `grout-server` on this machine's only GPU
(RTX 5090, 32 GB). That has three consequences:

1. **Never take the GPU lock.** `run.sh` holds `/tmp/gpu.lock` for the
   server's lifetime. `gpu-run` or `flock /tmp/gpu.lock` would wait forever.
   While a tool call of yours runs, your server is idle, so your small GPU
   tests don't contend with it. Run them directly, with no lock.
2. **GPU memory is tight.** Before any GPU test, check free memory:
   `nvidia-smi --query-gpu=memory.used,memory.total --format=csv`.
   Vision-only tests need about 2 GB. If less than 3 GB is free, stop and ask
   the user to restart the server with a smaller context, e.g.
   `MAX_SEQ_LEN=131072 ./run.sh`.
3. **Never load the full language model** (`InklingEngine::load`, 20+ GB) in
   a test or example. You can't; your server holds that memory. Phases that
   need the full model end in a **USER CHECKPOINT**: write the test or script,
   build it, and hand the exact command to the user.

### Host memory
The machine has 31 GB of RAM and swap is usually full. A global OOM kills the
terminal, including your server. Run anything heavy inside a capped scope:

```
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 -- <cmd>
```

Use this for the Python reference script and for `cargo build --release`
(cap 12G; check `free -g`, "available" column, and leave a few GB of
headroom). Exit code 137 means it hit the cap: shrink the job, don't raise
the cap past what is available. `/tmp` is RAM-backed; put large outputs under
`~/.cache/grout/` instead.

### Build and test
- Build first, then run: `cargo build --release --tests --examples` (inside
  the memory guard), then run the specific test binary.
  `cargo test --no-run --test X` also relinks `grout-server`.
- New GPU tests are `#[ignore]`d (they need a GPU and the checkpoint). Run
  them with `cargo test --release --test inkling_vision -- --ignored --nocapture`.
- The checkpoint is `../hf_models/inkling_2_mini`, relative to the repo root.
- New cuTile kernels JIT-compile on first use (seconds), which is normal.

### Scope
- Don't change existing text-only code paths except where this plan says to.
  With `--image` off, behaviour and memory must be unchanged.
- No performance work. Simple and correct beats fast here: the encoder runs
  once per image (about 1.3 TFLOP for a 1024×768 image, roughly 10 ms).

---

## 1. What the model does (the spec)

All of this comes from the transformers reference implementation in
`~/.cache/uv/environments-v2/inkling-reference-14b0c54d36e9b197/lib/python3.13/site-packages/transformers/`:
- `models/inkling2/modeling_inkling2.py`: `Inkling2Vision*` classes, lines ~1026–1320 and ~1576–1660
- `models/inkling2/image_processing_inkling2.py`: preprocessing
- `models/inkling2/processing_inkling2.py`: placeholder expansion
- `vision_utils.py`: `get_vision_position_ids`, `get_vision_interpolation_indices_and_weights`, `_interpolation_axis_taps_weights`
- `models/inkling2_loop/modeling_inkling2_loop.py` ~1613–1760: the loop model uses the same vision tower and the same scatter

When this section and the Python code disagree, the Python code is right.
Tell the user about the discrepancy.

### 1.1 Config (from `config.json` `vision_config` plus defaults)

| name | value |
|---|---|
| hidden D | 1024 |
| layers | 23 |
| heads × head_dim | 16 × 64 |
| MLP intermediate | 4096, activation **exact GELU** (erf form, not tanh) |
| LayerNorm eps | 1e-5 (LayerNorm with weight and bias, not RMSNorm) |
| patch size | 20 px |
| spatial merge | 2 (2×2 patches → 1 LM token, so 1 LM token = 40×40 px) |
| learned position grid | 32×32 (`posemb_grid_size`) |
| rope | axial 2D, theta 10000 |
| projector | 4096 → 4096 (`proj_in`, no bias) → GELU → 2304 (`proj_out`, no bias) |
| image token id | 200054 (`<|unused_200054|>`) |

### 1.2 Checkpoint tensors (all bf16; prefix `model.visual.`)

```
backbone.embeddings.patch_embedding.weight   [1024, 1200]   (Linear, no bias)
backbone.embeddings.position_embedding       [1024, 1024]   (32*32 rows × D)
backbone.embeddings.class_embedding          [1024]
backbone.embeddings.cls_position_embedding   [1024]
backbone.ln_pre.{weight,bias}                [1024]
backbone.layers.{0..22}.ln_1.{weight,bias}   [1024]         (layernorm_before)
backbone.layers.N.self_attn.{q,k,v,out}_proj.{weight [1024,1024], bias [1024]}
backbone.layers.N.ls_1.gamma                 [1024]         (lambda_1, layer scale)
backbone.layers.N.ln_2.{weight,bias}         [1024]         (layernorm_after)
backbone.layers.N.mlp.c_fc.{weight [4096,1024], bias [4096]}   (fc1)
backbone.layers.N.mlp.c_proj.{weight [1024,4096], bias [1024]} (fc2)
backbone.layers.N.ls_2.gamma                 [1024]         (lambda_2)
proj_in.weight                               [4096, 4096]   (merger.linear_1)
proj_out.weight                              [2304, 4096]   (merger.linear_2)
```
That's 318M params, about 0.6 GiB as f16. There is no final LayerNorm after
the last layer.

### 1.3 Preprocessing (per image)
1. Decode to RGB. If the image has alpha, composite it onto a checkerboard of
   8-px squares, 204 where `(row/8 + col/8)` is even and 153 otherwise:
   `c = (c_rgb*a + bg*(255-a) + 127) / 255` in integers.
2. **No resize** in the reference. `rows = ceil(H/40)`, `cols = ceil(W/40)`.
   Pad bottom and right to `rows*40 × cols*40` with the value **-1 on the
   0–255 scale**.
3. Normalize: `x = (v/255 - 0.5)/0.5 = 2v/255 - 1`. The pad value becomes
   `-2/255 - 1 ≈ -1.00784`.
4. Number of LM tokens: `N = rows*cols`, in raster order (row-major over the
   40×40 tiles).
5. Patch order (`Inkling2VisionEmbeddings.forward`): for each LM token
   `t = (tr, tc)` in raster order, its 4 patches in order
   `(0,0), (0,1), (1,0), (1,1)` (in-row, in-col). Each patch is 20×20 px
   flattened as **(py, px, channel)**, channel fastest: 1200 values. Total
   patches `P = 4N`.
   - Patch-grid coordinates of patch `(tr, tc, ir, ic)`:
     `row = 2*tr + ir`, `col = 2*tc + ic`. The patch grid is `Hp = 2*rows`
     by `Wp = 2*cols`.

Server-side cap (a deliberate departure from the reference, see §5): if
`N > GROUT_IMAGE_MAX_TOKENS` (default 1024), downscale first, keeping the
aspect ratio (CatmullRom filter), to the largest size with
`ceil(w/40)*ceil(h/40) <= cap`.

### 1.4 Encoder forward (one image at a time; sequence length `S = P + 1`)
- Sequence layout: row 0 is the class token, rows `1..=P` are the patches in
  the order above. Attention is full (non-causal) over the image's `S` rows.
- Embeddings: `x[0] = class_embedding + cls_position_embedding`;
  `x[1+p] = patch_embedding(patch_p) + pos(p)`.
- `pos(p)`: bilinear resample of the 32×32 grid to `Hp × Wp`, with
  `align_corners=False` and border clamping. Per axis, for coordinate `i` on
  an axis of length `n`:
  `src = (i + 0.5) * 32 / n - 0.5`; `f = floor(src)`; taps
  `f, f+1`, each clamped to `[0, 31]`; weights
  `max(0, 1 - |src - f - off|)` for `off` in {0, 1}. The 2D result is the
  outer product: index `htap*32 + wtap`, weight `hw*ww`, 4 taps.
  `pos(p) = Σ weight * position_embedding[index]`.
- `x = LayerNorm_pre(x)`.
- Rope position of each row: class row `(h, w) = (0, 0)`; patch rows
  `(row+1, col+1)` (1-indexed).
  `inv_freq[j] = 1 / 10000^(2j/32)` for `j = 0..16`. A head vector has 64
  channels = 32 interleaved pairs. Pair `i` (channels `2i, 2i+1`) uses angle
  `w * inv_freq[i]` for `i < 16`, and `h * inv_freq[i-16]` for
  `16 <= i < 32`. **Width comes first.** Rotation:
  `o0 = x0*cos - x1*sin`, `o1 = x1*cos + x0*sin`. Apply it to Q and K, not V.
- Each of the 23 layers:
  ```
  y = LN_1(x);  q,k,v = y@Wq^T+bq, y@Wk^T+bk, y@Wv^T+bv;  rope(q,k)
  a = softmax(q k^T / 8) v      (per head, non-causal, over the S rows)
  x = x + gamma_1 * (a@Wo^T + bo)
  y = LN_2(x);  x = x + gamma_2 * (gelu(y@W1^T+b1)@W2^T + b2)
  ```
- Merger: take rows `1..=P` (drop the class row). Each consecutive group of 4
  rows is one LM token. Concatenate them to 4096, i.e. view `[P, 1024]` as
  `[N, 4096]`. Then `emb = gelu(z@Win^T) @ Wout^T`, giving `[N, 2304]`.

### 1.5 Language model side
- The chat template emits `<|content_image|><|unused_200054|><|end_message|>`
  once per image part. The processor repeats `<|unused_200054|>` `N` times
  for that image.
- The rows of `inputs_embeds` at those positions are **replaced** by the
  image's `emb` rows, in order. Text tokens get `embed + embed_norm`; image
  rows get **no `embed_norm`**: they are used raw.
- Positions are plain 1D: no multimodal rope and no mask changes. Nothing
  else in the LM changes.

---

## 2. Design in grout

```
HTTP (src/server/api.rs, http.rs)       worker thread (src/server/worker.rs)
 parse image_url data: URLs              VisionEncoder::encode(img) -> DTensor<f32> [N,2304]
 decode + preprocess on host (§1.3)      engine.set_images(spans)
 expand placeholder tokens               engine prefill: after embed_norm, copy image rows
 hash images                             into b.st (slot 0) for the chunk's overlapping positions
```

New files:
- `src/inkling/vision.rs`: host preprocessing (pure CPU, unit-testable),
  host tables (pos-emb base, rope cos/sin), weights, the `VisionEncoder`
  struct, and `encode`.
- `src/inkling/vision_kernels.rs`: a few small cuTile kernels (§4.3).
- `scripts/inkling_vision_reference.py`: golden data (CPU, float32).
- `tests/inkling_vision.rs`: GPU tests against the golden data (`#[ignore]`).

Reuse what exists:
- **Weights:** `crate::loader::WeightLoader` (`src/loader.rs`):
  `WeightLoader::new(model_dir)` then `load_host_f16(name)` /
  `load_device_f16(name, &stream)`. It converts bf16 to f16 itself. Check no
  weight exceeds the f16 range: assert all finite after conversion.
- **GEMMs:** `crate::cublas::gemm_f16_f32out_raw(ctx, w_ptr, x_ptr, out_ptr, m, n, k)`
  computes `out[n,m] = x[n,k] · w[m,k]^T`. Inputs are f16, the output is
  f32, accumulation is f32, everything row-major. nn.Linear weights `[out,in]`
  go in as `w` with `m = out`, `k = in`, `n = rows`. See
  `InklingEngine::gemm` (`src/inkling/engine.rs` ~2349) for usage, and
  `dptr()` for device pointers.
- **Attention:** `fmha_prefill_causal_mapped` in `src/kernels.rs` (~line 949)
  with **`CAUSAL = 0`**. Its host launch is in `src/model.rs` ~6215–6260;
  copy that pattern. Layouts: `q` is `[q_len, heads, 64]` (row layout), `k`
  and `v` are `[heads, kv_len, 64]` (head-major), and `out` is
  `[q_len, heads, 64]`. Set `query_group_size = 1`, `query_start = 0`,
  `kv_len = q_len = S`, `qk_scale = 0.125`,
  `EVEN_K = (S % BN == 0) as i32`. **The `CAUSAL = 0` path has never been
  tested in this repo**, so phase 3a tests it on its own first.
- **Kernel style:** existing cuTile kernels in `src/inkling/kernels.rs`, e.g.
  `embed_norm` (~line 82). Annotate every intermediate tile's type, or JIT
  type inference fails. cuTile 0.5 has **no `erf`**: implement it with
  Abramowitz–Stegun 7.1.26 (max error 1.5e-7) from `exp`, keeping the sign
  separately. Avoid rank-2 masked `load_ptr_tko` with a scalar padding value
  (a known 0.5 bug): use `None` plus `select`.

Precision: activations stay **f32** between ops (residual stream, GEMM
outputs). Cast to f16 only when writing a GEMM or attention input. That is
how the engine does it.

---

## 3. Phase 1: Python reference and golden data (CPU only)

Write `scripts/inkling_vision_reference.py` as a uv script (PEP 723 header,
like `scripts/inkling_reference.py`). Dependencies: torch, transformers @ git
main (same pin as the other script), safetensors, numpy, pillow, torchvision.

It must:
1. Generate three deterministic test images with PIL and save them as PNG
   under `~/.cache/grout/vision_ref/`:
   - `small.png`: 203×117 RGB, a gradient plus some shapes (`rows=3, cols=6`,
     N=18; not a multiple of 40, so it exercises padding).
   - `alpha.png`: 90×50 RGBA with partly transparent pixels (exercises the
     checkerboard composite).
   - `medium.png`: 640×480 RGB, e.g. text drawn with PIL's default font plus
     shapes (N=192, S=769).
2. Preprocess each with `transformers.models.inkling2.image_processing_inkling2.Inkling2ImageProcessor`
   (the real one).
3. Build `Inkling2VisionModel(config.vision_config)` in **float32** with
   `attn_implementation="eager"`. Load **only** the `model.visual.*` tensors
   with `safe_open`, renamed per §1.2 (ln_pre → pre_layernorm, ln_1 →
   layernorm_before, ln_2 → layernorm_after, ls_1.gamma → lambda_1,
   ls_2.gamma → lambda_2, c_fc → fc1, c_proj → fc2, proj_in →
   merger.linear_1, proj_out → merger.linear_2, `backbone.` stripped,
   `position_embedding` → `position_embedding.weight`). Use
   `load_state_dict(strict=True)`. Don't load the whole model; it OOMs the
   machine.
4. Run on CPU and save one safetensors file per image
   (`~/.cache/grout/vision_ref/<name>.safetensors`) with:
   `pixel_values`, `image_grid_thw`, `interp_indices`, `interp_weights`,
   `position_ids` (the per-row rope positions incl. class rows),
   `embeddings` (output of the embeddings module, before `pre_layernorm`),
   `pre_ln` (after `pre_layernorm`), `layer_00` … `layer_22` (each layer's
   output; use forward hooks), and `pooler_output` ([N, 2304]).

Run it as
`systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 -- uv run scripts/inkling_vision_reference.py --model ../hf_models/inkling_2_mini`.

**Gate 1:** the script runs; `pooler_output` shapes are [18,2304], [6,2304]
(alpha: rows=2, cols=3) and [192,2304]; values are finite. Also check the
script reproduces §1: assert that your own numpy implementation of the
interpolation and rope positions (from §1.4) equals the reference's tensors.
That self-check protects the Rust port.

---

## 4. Phases 2–3: the encoder in Rust

### 4.1 Phase 2: host preprocessing (`src/inkling/vision.rs`, CPU only)

```rust
pub struct PreparedImage {
    pub rows: usize, pub cols: usize,       // N = rows*cols LM tokens
    pub patches: Vec<f16>,                  // [P=4N, 1200] in §1.3 order
    pub hash: u64,                          // of the original bytes + (rows, cols)
}
pub fn prepare_image(bytes: &[u8], max_tokens: usize) -> Result<PreparedImage>;
fn pos_base(pos_table: &[f32] /*[1024,1024]*/, cls: &[f32], rows: usize, cols: usize) -> Vec<f32>; // [S,1024], row 0 = cls+cls_pos
fn rope_tables(rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>);   // cos, sin [S, 32] (one per pair)
```
- Decode with the `image` crate. Add it to `Cargo.toml` with
  `default-features = false, features = ["png", "jpeg", "gif", "webp"]`, plus
  the small `base64` crate for data URLs.
- The pos-emb base and rope tables are computed on the host in f32 (they
  depend only on rows and cols). This keeps all index logic out of kernels.

Unit tests (`#[cfg(test)]` in `vision.rs`, CPU, not ignored):
- A hand-computed tiny case: a 1-token image (40×40) gives P=4 patches; check
  the patch byte order on a synthetic image whose pixel value encodes
  (y, x, c).
- Padding value -1.00784 in the padded area; alpha composite matches the
  formula.
- Interpolation weights sum to 1 per patch.

`#[ignore]`d golden test (CPU): `prepare_image(small.png)` matches
`pixel_values` (reordered into patches per §1.3; compare exactly up to the
f16 cast), `interp_*` and `position_ids` from the golden files.

**Gate 2:** all of the above pass. Commit.

### 4.2 Phase 3a: non-causal attention test (GPU, tiny)
In `tests/inkling_vision.rs`: random f16 Q `[S,16,64]` and K, V
`[16,S,64]` for S in {5, 64, 77, 769}. Run `fmha_prefill_causal_mapped`
with CAUSAL=0 and compare to a host f64 softmax-attention.
**Gate 3a:** max abs error < 2e-3 at every S, including S not a multiple of
BM or BN. If it fails, report the failing S values before going further. The
fallback is to write a small non-causal flash kernel modelled on
`flash_attn_causal_seq_mapped_f16` (`src/kernels.rs` ~839) with the causal
mask removed.

### 4.3 Phase 3b: weights, kernels, forward

`VisionEncoder::load(model_dir) -> Result<Self>`:
- `Context::new(0)` plus its own stream; it's the same primary context as the
  engine's. Upload f16 weights. **Concatenate q/k/v** into `wqkv [3072,1024]`
  and `bqkv [3072]` at load, as `weights.rs` does for the DSpark layers. Keep
  `position_embedding`, `class_embedding` and `cls_position_embedding` on
  the host as f32 for `pos_base`.
- Preallocate activation buffers for the maximum image
  (`S_max = 4*max_tokens + 1`): `x f32 [S,1024]`, `y16 f16 [S,1024]`,
  `qkv f32 [S,3072]`, `q16 [S,1024]`, `k16, v16 [16,S,64]`, `att16 [S,1024]`,
  `o f32 [S,1024]`, `h f32 [S,4096]`, `h16 [S,4096]`, `patches16 [P,1200]`,
  merger buffers. With max_tokens=1024 this totals about 100 MB.

Kernels (`vision_kernels.rs`; one row per CTA is fine, D=1024 in chunks):
1. `add_rows_f32(x, base)`: `x += base`. Used after the patch GEMM wrote rows
   `1..S` and row 0 was zeroed.
2. `layernorm_f16(x f32 [S,D], w, b) -> y f16`, eps 1e-5, in f32 math.
3. `qkv_bias_rope(qkv f32 [S,3072], bqkv, cos, sin) -> q16 [S,16,64], k16 [16,S,64], v16 [16,S,64]`.
   Add the bias, rope Q and K per §1.4, write K and V head-major.
4. `residual_scale_add(x f32, y f32, bias, gamma)`: `x += gamma*(y+bias)`.
5. `bias_gelu_f16(h f32, bias or none) -> h16`: exact GELU,
   `0.5*v*(1+erf(v/√2))`. Use a flag or a zero bias for `proj_in`, which has
   no bias.
6. `f32_to_f16(x rows 1..S) -> z16`: input to `proj_in`, viewed as
   `[N,4096]`.

`encode(&mut self, img: &PreparedImage) -> Result<DTensor<f32>> /* [N,2304] */`:
upload patches, pos base and rope tables, then:
patch GEMM (m=1024, k=1200, n=P) writing into `x` row 1 (pointer offset
1024 floats) → zero row 0 → `add_rows_f32` → pre-LayerNorm **in place in
f32** (give kernel 2 a mode that writes f32 back to `x` instead of f16) →
23× layer → merger → sync the stream before returning.

Careful with `pre_layernorm`: in the reference the **residual stream after
`pre_layernorm` is the normalized value**, unlike a block-level pre-norm. So
`x = LN_pre(x)` in place, in f32.

GPU test (`#[ignore]`): load the encoder, encode the three golden images, and
compare per stage: `embeddings`, `pre_ln`, every `layer_NN`, `pooler_output`.
Print a table of rel-L2 error and min per-row cosine per stage. Add a debug
hook (e.g. `encode_with_dump`) that returns intermediate buffers.

**Gate 3b (starting values; report what you measure):**
- `embeddings`, `pre_ln`: rel-L2 < 1e-3 (only the f16 patch GEMM rounding).
- `layer_00`: rel-L2 < 5e-3. If layer 0 fails, it's a bug (layout, rope
  pairing, scale, bias), not precision.
- `pooler_output`: min per-token cosine ≥ 0.999 and rel-L2 < 3e-2 on all
  three images.
- If the error grows slowly and smoothly across layers, that's f16 rounding.
  A jump at one stage is a bug.

Commit.

---

## 5. Phase 4: engine hook and prefix cache (code only; GPU test is a USER CHECKPOINT)

In `src/inkling/engine.rs`:

```rust
pub struct ImageSpan { pub start: usize, pub len: usize, pub hash: u64, pub embeds: DTensor<f32> /* [len,2304] */ }
pub fn set_images(&mut self, spans: Vec<ImageSpan>);   // positions are indices into the next prompt's ids
```

1. **Injection.** `forward_body` (~line 4736) runs `embed_norm` into `b.st`
   slot 0, rows `0..t`. Right after it, if not `mode.verify` and some image
   span overlaps `[self.pos, self.pos + t)`, copy the overlapping rows,
   `memcpy_dtod_async` of f32 rows from `span.embeds` into `b.st` at
   `(abs_pos - self.pos) * HIDDEN`. Spans may be cut by chunk boundaries and
   by prefix-cache resume points, so always work by absolute position.
   Verify that `self.pos` equals the chunk's first position at every prefill
   call site: `feed` (~5121), `forward_chunk` (~4995) and
   `feed_with_draft_context` (`src/inkling/dspark.rs` ~1138).
   Decode and verify never contain image tokens. Don't touch graph capture.
   - PDL note: the next kernel waits on `gdc_wait`; a memcpy between kernels
     serializes normally. If the user-checkpoint comparison shows the
     injection being ignored, replace the memcpy with a tiny cuTile copy
     kernel that does `gdc_wait_tko` like `embed_norm`.
2. **Prefix cache.** `resume` (~2272) reuses KV by comparing token ids, and
   all image tokens are the same id. Keep
   `committed_images: Vec<(start, len, hash)>` alongside `history`. In
   `resume`, cut `lcp` down to the `start` of the first committed image
   (`start < lcp`) that doesn't appear with the same `(start, len, hash)` in
   the new request. After feeding, record the request's spans with
   `start < pos`. Drop entries wherever `history` is truncated (`resume`,
   `reset`). Put the LCP logic in a pure function
   `image_aware_lcp(hist, hist_imgs, ids, req_imgs) -> usize` and unit-test
   it on the CPU: same image, different image, image after the cut, cut
   inside an image.
3. Clear the request's spans (free the embeds) after `prefill_prompt`
   returns.

Also give `InklingEngine` a convenience `generate_*` path, or let the worker
call `set_images` before its existing generate call. Pick whichever needs
fewer changes after reading `src/server/worker.rs::run_job`.

**USER CHECKPOINT A** (needs the full model, so the user runs it with the
server stopped). Write it as `examples/inkling_image_check.rs`. It:
- loads `VisionEncoder` **first**, then `InklingEngine`;
- builds a chat prompt with the template, one image (`medium.png`) and the
  question "Describe this image in one sentence." Expand the placeholder and
  greedy-generate 64 tokens. Print the text.
- Optional `--embeds-from <golden.safetensors>`: inject the reference
  `pooler_output` instead of grout's encoder output, and print the logit KL
  between the two runs over the first generated steps (teacher-forced). This
  separates encoder error from LM-hook error.

Give the user the command, e.g.
`gpu-run -m vision-check -- systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- ./target/release/examples/inkling_image_check --model ../hf_models/inkling_2_mini --image ~/.cache/grout/vision_ref/medium.png`.
Expected: a sensible description that mentions the drawn text or shapes, and
a small KL (similar in size to the int8-KV noise, ~1e-3) between grout's
embeddings and the reference embeddings.

Commit.

---

## 6. Phase 5: server (`--image`)

1. `src/server_main.rs` / `WorkerConfig`: add an `--image` flag (default
   off). With it on, the worker loads `VisionEncoder` **before**
   `InklingEngine::load_with_kv` (`src/server/worker.rs::load`, ~line 103).
   That way the KV allocation and the DSpark memory-fit check
   (`load_mtp_mode`) see the memory it uses, and its `Context::new` happens
   before the JIT prewarm starts (there is a known startup race between
   prewarm and context creation). Log the encoder's memory.
2. `src/server/api.rs` (~line 97–130): image parts are currently rejected.
   With `--image` off, keep the rejection and add "(start grout-server with
   --image)" to the message. With it on, keep `image_url`, `input_image` and
   `image` parts in the messages (the template only needs the part type), and
   collect the image data in message order. Only `data:<mime>;base64,` URLs
   are supported; return a clear 400 for http(s) URLs. Images in assistant
   messages are already a template error.
3. `src/server/http.rs` `Prepared`: add `images: Vec<PreparedImage>` and
   compute it in the request handler (host CPU; use `prepare_image`). After
   encoding the rendered prompt, find the 200054 tokens: there must be
   exactly one per image, in order (error otherwise). Replace each with
   `rows*cols` copies and record each image's `start`. Prompt token counts in
   `usage` include the expanded tokens.
4. Worker `run_job`: for each image, `encoder.encode()` gives `ImageSpan`s,
   then `engine.set_images(...)`, then the existing generation. Encode errors
   become request errors, not panics.
5. Update the existing api.rs test that expects images to be rejected. Add
   tests: data-URL parsing, the placeholder count mismatch error, expansion
   positions, and that `--image` off still rejects.

**Gate 5:** `cargo test --release --lib` and the server unit tests pass
(CPU). Commit.

**USER CHECKPOINT B** (end to end with pi). The user restarts the server
with `./run.sh --image` and adds to the model entry in pi's `models.json`:
```json
"input": ["text", "image"],
"inputLimits": { "images": { "resize": { "maxWidth": 1280, "maxHeight": 1280 } } }
```
Then they run, for example,
`pi -p "@~/.cache/grout/vision_ref/medium.png" "What does this image say?"`,
plus a session where the agent uses `read` on a PNG. That one tests images
coming from tool results: pi sends them as a separate user message after the
tool result. A second turn in the same session should reuse the prefix
(check `cached_tokens` in the server log); a different image must not reuse
it.

---

## 7. Phase 6: docs
- README: the `--image` flag, supported formats, the token cost (one token
  per 40×40 px, cap `GROUT_IMAGE_MAX_TOKENS`, default 1024), memory (about
  0.7 GiB, which lowers the maximum `--max-seq-len` by about 37–45K tokens,
  or about 30–35K with DSpark on), and the pi `models.json` snippet.
- `src/inkling/TODO.md`: a short History entry with the measured gate
  numbers. Open items: http(s) image URLs, borrowing the prefill scratch for
  encoder activations, a faster encoder.
- Remove this PLAN.md in the final change, or move what's still useful into
  TODO.md.

---

## 8. Pitfalls checklist
- Width before height in the rope pairs; class token at (0,0), patches
  1-indexed.
- Patch order is block-major (4 patches per LM token, consecutive), not
  raster over the patch grid. The merger depends on it.
- Image embeddings skip `embed_norm`.
- The pad value is -1 on the 0–255 scale, before normalization.
- GELU is the erf form everywhere (encoder MLP and merger).
- `pre_layernorm` replaces the residual stream.
- `fmha_prefill_causal_mapped` CAUSAL=0 is untested until phase 3a passes.
- Never take `/tmp/gpu.lock`; never load the full LM yourself; check free
  GPU memory before GPU tests; put heavy host jobs in a memory-capped scope.
- Leave no background processes or polling loops behind when you finish.
