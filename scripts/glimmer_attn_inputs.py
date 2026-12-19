"""Real attention inputs for tests/glimmer_attn.rs: the fused projections q|k|v|gate of EVERY row and the oracle's gated
attention output (the o_proj input), for two local and two global layers of the 9000-token reference prompt.

    gpu-run -m "glimmer attn inputs" -M 12 -- <env of glimmer_reference.py>/python scripts/glimmer_attn_inputs.py

Writes <hf_models>/muse_glimmer_ref/attn/p9000.L{0,3,50,51}.safetensors (proj [T, 8704], gated [T, 4096], f32; ~460 MB
each). Needs scripts/glimmer_reference.py and glimmer_ref_lib.py (GLIMMER_REF_SCRIPTS: their directory).
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("GLIMMER_REF_SCRIPTS", str(Path(__file__).parent)))

import glimmer_ref_lib as lib
import glimmer_reference as ref
import torch
from safetensors.torch import save_file

LAYERS = (0, 3, 50, 51)


@torch.inference_mode()
def main():
    ids = ref.prompts(lib.tokenizer())["p9000"]
    o = lib.TextOracle()
    out = lib.REF_DIR / "attn"
    out.mkdir(parents=True, exist_ok=True)
    h = o.embed_ids(torch.tensor(ids))
    pos = torch.arange(len(ids), device=lib.DEV)
    for i in range(o.cfg.num_hidden_layers):
        mod = o.layer(i)
        sink, hooks = {}, []
        if i in LAYERS:
            for name in ("q", "k", "v", "gate"):
                m = mod.get_submodule(f"self_attn.{name}_proj")
                hooks.append(m.register_forward_hook(lambda m, a, r, n=name: sink.update({n: r[0].float().cpu()})))
            hooks.append(mod.self_attn.o_proj.register_forward_pre_hook(lambda m, a: sink.update(gated=a[0][0].float().cpu())))
        h = o.run_layer(mod, i, h, pos, lib.LayerCache())
        for x in hooks:
            x.remove()
        if i in LAYERS:
            proj = torch.cat([sink[n] for n in ("q", "k", "v", "gate")], 1).contiguous()
            save_file({"proj": proj, "gated": sink["gated"].contiguous()}, out / f"p9000.L{i}.safetensors")
            print(f"layer {i}: proj {tuple(proj.shape)}", flush=True)
        o.release(i)


main()
