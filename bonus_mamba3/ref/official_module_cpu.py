#!/usr/bin/env python3
"""Run the OFFICIAL decode-step module code of state-spaces/mamba on CPU and check our reference traces.

Mamba3.step (mamba_ssm/modules/mamba3.py) is run unmodified. Its GPU kernels cannot run on a CPU, so each is
replaced by the pure-PyTorch reference that the authors wrote for that kernel (ref/official_refs.py, verbatim):
    RMSNormGated (Triton)               -> rms_norm_ref
    apply_rotary_qk_inference_fwd       -> apply_rotary_qk_inference_reference
    mamba3_step_fn (CuTe-DSL)           -> selective_state_update_fused_ref_v2
Mamba2.step (mamba_ssm/modules/mamba2.py) is also run unmodified, on its own built-in PyTorch path
(causal_conv1d and the Triton selective_state_update are absent, so the module falls back to its CPU code),
with RMSNormGated -> rms_norm_ref.

Each module gets the weights of a trace written by layer_ref.py and runs all its steps in float64; we report
the worst per-step relative error of the module's output against the trace, and the final SSM state.
This is the check that our port (layer_ref.py), which the C++ kernels are tested against, is the official step.

  python3 official_module_cpu.py --repo /path/to/state-spaces/mamba --traces ../traces
"""
import argparse
import importlib
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import official_refs as R  # noqa: E402  (verbatim official reference functions)


class RefRMSNorm(torch.nn.Module):
    """Same interface as mamba_ssm.ops.triton.layernorm_gated.RMSNorm; forward = official rms_norm_ref."""

    def __init__(self, hidden_size, eps=1e-5, group_size=None, norm_before_gate=True, device=None, dtype=None):
        super().__init__()
        self.eps, self.group_size, self.norm_before_gate = eps, group_size, norm_before_gate
        self.weight = torch.nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.register_parameter("bias", None)

    def forward(self, x, z=None):
        return R.rms_norm_ref(x, self.weight, self.bias, z=z, eps=self.eps, group_size=self.group_size,
                              norm_before_gate=self.norm_before_gate)


def ref_rotary_fwd(q, k, angle_state, angle_proj, dt, bias_q=None, bias_k=None, inplace=False, conjugate=False,
                   rotate_pairwise=True):
    """Contract of apply_rotary_qk_inference_fwd (Triton), computed by apply_rotary_qk_inference_reference."""
    return R.apply_rotary_qk_inference_reference(q, k, angle_state, angle_proj, dt, bias_q, bias_k,
                                                 conjugate=conjugate, rotate_pairwise=rotate_pairwise)


def ref_step_fn(state, Bstate, Xstate, A, B, C, D, x, dt, trap, xproj, outproj=None, state_out=None, out=None,
                z=None, zproj=None, tile_D=64, num_warps=2):
    """Contract of mamba3_step_fn (CuTe-DSL), computed by selective_state_update_fused_ref_v2 (in place)."""
    y, new_state = R.selective_state_update_fused_ref_v2(state, A, B, C, xproj, x, zproj, z, dt, Bstate, Xstate,
                                                         trap, D, outproj, compute_dtype=state.dtype)
    (state if state_out is None else state_out).copy_(new_state)
    out.copy_(y)


def _unavailable(*a, **k):
    raise RuntimeError("prefill kernel not used: only the decode step runs here")


def import_official(repo: Path):
    repo = Path(repo).resolve()
    if not (repo / "mamba_ssm" / "modules" / "mamba3.py").exists():
        sys.exit(f"official repo not found at {repo} (git clone https://github.com/state-spaces/mamba)")
    pkg = types.ModuleType("mamba_ssm")
    pkg.__path__ = [str(repo / "mamba_ssm")]   # skip mamba_ssm/__init__.py (it imports compiled CUDA extensions)
    sys.modules["mamba_ssm"] = pkg

    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m

    stub("mamba_ssm.ops.triton.layernorm_gated", RMSNorm=RefRMSNorm)
    stub("mamba_ssm.ops.triton.mamba3.mamba3_siso_combined", mamba3_siso_combined=_unavailable)
    stub("mamba_ssm.ops.triton.mamba3.mamba3_mimo_rotary_step", apply_rotary_qk_inference_fwd=ref_rotary_fwd)
    stub("mamba_ssm.ops.cute.mamba3.mamba3_step_fn", mamba3_step_fn=ref_step_fn)
    stub("mamba_ssm.ops.tilelang.mamba3.mamba3_mimo", mamba3_mimo=_unavailable)
    # Mamba2: the decode step only needs the module's own PyTorch fallback; prefill kernels are stubbed
    stub("mamba_ssm.ops.triton.selective_state_update", selective_state_update=None)
    stub("mamba_ssm.ops.triton.ssd_combined", mamba_chunk_scan_combined=_unavailable,
         mamba_split_conv1d_scan_combined=_unavailable)
    m3 = importlib.import_module("mamba_ssm.modules.mamba3")
    try:
        m2 = importlib.import_module("mamba_ssm.modules.mamba2")
    except Exception as e:  # noqa: BLE001
        print(f"note: Mamba2 module not importable here ({type(e).__name__}: {e})")
        m2 = None
    return m3, m2


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--which", default="mamba3_siso,mamba3_mimo4,mamba2")
    ap.add_argument("--tol", type=float, default=1e-10, help="float64 vs float64: only rounding differences allowed")
    a = ap.parse_args()
    m3, m2 = import_official(a.repo)
    commit = (Path(a.repo) / ".git").exists() and __import__("subprocess").run(
        ["git", "-C", a.repo, "rev-parse", "--short=10", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"note: official module code from state-spaces/mamba {commit}; GPU kernels -> the authors' PyTorch references")
    ok_all = True
    torch.set_grad_enabled(False)
    for name in a.which.split(","):
        tdir = Path(a.traces) / name
        cfg = json.loads((tdir / "config.json").read_text())
        L = lambda n: torch.from_numpy(np.load(tdir / f"w_{n}.npy")).double()  # noqa: E731
        dt = torch.float64
        if cfg["kind"] == "mamba3":
            mod = m3.Mamba3(d_model=cfg["d_model"], d_state=cfg["d_state"], headdim=cfg["headdim"], is_mimo=cfg["mimo"],
                            mimo_rank=cfg["R"] if cfg["mimo"] else 4, layer_idx=0, device="cpu", dtype=dt)
            mod.in_proj.weight.copy_(L("in_proj"))
            mod.out_proj.weight.copy_(L("out_proj"))
            for n in ("dt_bias", "B_bias", "C_bias", "D"):
                getattr(mod, n).copy_(L(n))
            mod.B_norm.weight.copy_(L("B_norm_w"))
            mod.C_norm.weight.copy_(L("C_norm_w"))
            if mod.is_mimo:
                for n in ("mimo_x", "mimo_z", "mimo_o"):
                    getattr(mod, n).copy_(L(n))
            # The module's own allocate_inference_cache keeps the angle and SSM states in float32 (as on GPU).
            # Run 1 ("f64 states"): same module code, states passed in as float64, so the comparison with the
            #   float64 trace shows our port is the module's arithmetic (only rounding differences allowed).
            # Run 2 ("as shipped"): the module's own float32 states: how far the official decode step itself is
            #   from the float64 result; this is the yardstick for our float32 C++ kernel.
            runs = []
            for kind in ("f64 states", "as shipped"):
                states = list(mod.allocate_inference_cache(1, 1, device="cpu", dtype=dt))
                if kind == "f64 states":
                    states = [s.to(dt) for s in states]
                runs.append((kind, states))
            label = f"Mamba3.step MIMO R={cfg['R']}" if cfg["mimo"] else "Mamba3.step SISO"
        else:
            if m2 is None:
                print("RESULT Mamba2.step: SKIPPED (module not importable)")
                continue
            mod = m2.Mamba2(d_model=cfg["d_model"], d_state=cfg["d_state"], d_conv=cfg["d_conv"], headdim=cfg["headdim"],
                            ngroups=cfg["ngroups"], rmsnorm=True, norm_before_gate=False, layer_idx=0, device="cpu",
                            dtype=dt)
            mod.in_proj.weight.copy_(L("in_proj"))
            mod.out_proj.weight.copy_(L("out_proj"))
            mod.conv1d.weight.copy_(L("conv_w")[:, None, :])
            mod.conv1d.bias.copy_(L("conv_b"))
            mod.dt_bias.copy_(L("dt_bias"))
            mod.A_log.copy_(L("A_log"))
            mod.D.copy_(L("D"))
            mod.norm.weight.copy_(L("norm_w"))
            runs = [("f64 states", list(mod.allocate_inference_cache(1, 1, dtype=dt)))]
            label = "Mamba2.step"
        mod.eval()
        U, Y = np.load(tdir / "u.npy"), np.load(tdir / "y_ref.npy")
        for kind, states in runs:
            if cfg["kind"] == "mamba3":
                step = lambda u: mod.step(u, *states)[0]  # noqa: E731
            else:
                step = lambda u: mod.step(u[:, None, :], *states)[0][:, 0]  # noqa: E731
            errs, t0 = [], time.time()
            for t in range(U.shape[0]):
                y = step(torch.from_numpy(U[t:t + 1]).to(dt)).numpy()[0]
                errs.append(rel(y, Y[t]))
            es = rel(states[1].double().numpy()[0], np.load(tdir / "state_ssm.npy"))
            if kind == "f64 states":   # np.max keeps NaN (builtin max may skip it); NaN <= tol is False
                ok = bool(np.max(errs) <= a.tol and es <= a.tol)
                ok_all &= ok
                verdict = f"tol {a.tol:.0e}  {'PASS' if ok else 'FAIL'}"
            else:
                verdict = "(yardstick for float32 kernels)"
            print(f"RESULT official {label} [CPU, {kind}] steps={U.shape[0]}: worst step rel.diff vs float64 trace "
                  f"{np.max(errs):.1e} (t={int(np.argmax(errs))}), final ssm state {es:.1e}  {verdict}  "
                  f"({(time.time() - t0) / U.shape[0] * 1e3:.1f} ms/step in PyTorch)")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
