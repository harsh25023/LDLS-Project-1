#!/usr/bin/env python3
"""Traces with REAL Mamba-3 weights: one layer of a public state-spaces checkpoint (Hugging Face), same format as
layer_ref.py traces, so the official-module check and the C++ tests run on them unchanged.

  python3 real_weights.py --model state-spaces/mamba3-mimo-444m --out ../traces/real_mimo444m [--layer 0]
  python3 real_weights.py --ckpt /path/to/folder_with_config_and_pytorch_model.bin --out ...

The layer's mixer weights (bf16 in the checkpoint, exact in float32) are used as they are. Its inputs are what the
layer really sees for a sequence of tokens: rows of the model's own embedding for seeded random token ids, through
the block's RMSNorm (layer 0). The reference step is layer_ref.mamba3_step (= the official Mamba3.step, float64).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layer_ref import m3_dims, make_trace  # noqa: E402

KEYS = ["in_proj.weight", "out_proj.weight", "dt_bias", "B_bias", "C_bias", "B_norm.weight", "C_norm.weight", "D"]
MIMO_KEYS = ["mimo_x", "mimo_z", "mimo_o"]
NAMES = {"in_proj.weight": "in_proj", "out_proj.weight": "out_proj", "B_norm.weight": "B_norm_w",
         "C_norm.weight": "C_norm_w"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="Hugging Face repo id, e.g. state-spaces/mamba3-mimo-444m")
    ap.add_argument("--ckpt", help="local folder with config.json and pytorch_model.bin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.ckpt:
        d = Path(a.ckpt)
    else:
        from huggingface_hub import snapshot_download
        d = Path(snapshot_download(a.model, allow_patterns=["config.json", "pytorch_model.bin", "*.safetensors"]))
    cfg = json.loads((d / "config.json").read_text())
    ssm = cfg.get("ssm_cfg", {})
    assert ssm.get("layer", "Mamba3") == "Mamba3", ssm
    d_model = cfg["d_model"]
    mimo, R = bool(ssm.get("is_mimo", False)), int(ssm.get("mimo_rank", 4))
    for k, v in (("ngroups", 1), ("expand", 2), ("headdim", 64), ("rope_fraction", 0.5)):
        assert ssm.get(k, v) == v, f"{k}={ssm.get(k)} not supported by the kernel (expects {v})"
    assert not ssm.get("is_outproj_norm", False), "is_outproj_norm=True not supported by the kernel"
    c = m3_dims(d_model, d_state=ssm.get("d_state", 128), mimo=mimo, rank=R)
    if (d / "pytorch_model.bin").exists():
        sd = torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)
    else:
        from safetensors.torch import load_file
        sd = {}
        for f in sorted(d.glob("*.safetensors")):
            sd.update(load_file(f))
    pre = f"backbone.layers.{a.layer}.mixer."
    p = {}
    for k in KEYS + (MIMO_KEYS if mimo else []):
        t = sd[pre + k].to(torch.float32).to(torch.float64)
        p[NAMES.get(k, k)] = t
    assert p["in_proj"].shape == (c["d_in_proj"], d_model), (p["in_proj"].shape, c["d_in_proj"])
    assert p["B_bias"].shape == (c["nheads"], c["R"], c["d_state"]), p["B_bias"].shape
    # inputs: embedding rows of seeded random tokens through the block's RMSNorm (eps 1e-5, as in the model)
    emb = sd["backbone.embedding.weight"]
    nw = sd[f"backbone.layers.{a.layer}.norm.weight"].to(torch.float64)
    g = torch.Generator().manual_seed(a.seed + 7)
    tok = torch.randint(0, emb.shape[0], (a.steps,), generator=g)
    x = emb[tok].to(torch.float64)          # only the rows used (the full table in float64 would be ~1 GB)
    U = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * nw
    if a.layer != 0:
        print("note: inputs are layer-0 style (embedding + this block's norm), not the true layer-%d inputs" % a.layer)
    note = f"{a.model or d.name} layer {a.layer} (real weights) - inputs = embedding of random tokens + block RMSNorm"
    make_trace(c, Path(a.out), a.steps, a.seed, p=p, U=U, note=note)


if __name__ == "__main__":
    main()
