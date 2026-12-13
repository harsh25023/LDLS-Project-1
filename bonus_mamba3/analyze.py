#!/usr/bin/env python3
"""Bonus analysis: tables, plots and the numbers behind the MIMO answer, from one machine's results folder.

  python3 analyze.py results/<machine>

Reads bench_{cache,dram,layer}.csv (+ their *_fma_peak_{before,after}.csv), stream.log and the correctness logs.
Writes summary.md, ratios.csv, numbers.json and fig_time_per_step.png, fig_mimo_ratio.png, fig_roofline.png.
Times are medians over the repetitions; ratios (e.g. MIMO R=4 / SISO) are computed inside each repetition (cases
are timed round-robin, so both sides of a ratio see the same machine state) and summarised by their median and range.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

NAMES = {"m2": "Mamba-2", "siso": "Mamba-3 SISO", "mimo2": "Mamba-3 MIMO R=2", "mimo4": "Mamba-3 MIMO R=4"}
COLORS = {"m2": "#555555", "siso": "#0072B2", "mimo2": "#56B4E9", "mimo4": "#D55E00"}   # Okabe-Ito
MODEL_SHAPES = {"core-24L": "mamba3-mimo-1.5b shape: 24 layers x 2 MiB = 48 MiB of state",
                "core-24L-d1024": "mamba3-mimo-444m shape: 24 layers x 1 MiB = 24 MiB of state",
                "token-d1024": "Whole token, 444M model shape: 24 x (mixer + gated MLP 1792) + tied head, bf16",
                "token-d2048": "Whole token, 1.5B model shape: 24 x (mixer + gated MLP 3824) + tied head, bf16"}
MODES = {"core-cache": "State update, 1 layer\n(state cache-resident)",
         "core-dram": "State update, cycling layers\n(states in DRAM, as in decode)",
         "layer": "Whole layer step\n(+ bf16 in/out projections)", **MODEL_SHAPES}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def load(out: Path):
    frames = [pd.read_csv(f) for f in sorted(out.glob("bench_*.csv")) if "fma_peak" not in f.name]
    df = pd.concat(frames, ignore_index=True)
    df["us"] = df["ns_per_step"] / 1e3
    # model-shaped runs (core-<N>L) at another d_model get their own mode key
    df["mode"] = [m if (d == 2048 or m.startswith("token")) else f"{m}-d{d}" for m, d in zip(df["mode"], df["d_model"])]
    peaks = {}
    for f in sorted(out.glob("bench_*_fma_peak_*.csv")):
        p = pd.read_csv(f)
        peaks[f.stem] = {int(r.threads): float(r.gflops) for r in p.itertuples()}
    stream = {}
    if (out / "stream.log").exists():
        for line in (out / "stream.log").read_text().splitlines():
            m = re.match(r"threads=(\d+) Copy:\s+([\d.]+).*Triad:\s+([\d.]+)", line)
            if m:
                stream[int(m.group(1))] = {"copy": float(m.group(2)) / 1e3, "triad": float(m.group(3)) / 1e3}  # GB/s
    return df, peaks, stream


def ratio_table(df, num, den, variant_num="base", variant_den="base"):
    """Per (mode, threads): median and range of per-repetition time ratios num/den."""
    rows = []
    for (mode, T), sub in df.groupby(["mode", "threads"]):
        a = sub[(sub.config == num) & (sub.variant == variant_num)].set_index("rep")["us"]
        b = sub[(sub.config == den) & (sub.variant == variant_den)].set_index("rep")["us"]
        r = (a / b).dropna()
        if len(r):
            rows.append(dict(mode=mode, threads=int(T), num=f"{num}:{variant_num}", den=f"{den}:{variant_den}",
                             ratio_median=r.median(), ratio_min=r.min(), ratio_max=r.max(), n=len(r)))
    return pd.DataFrame(rows)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    df, peaks, stream = load(out)
    base = df[df.variant == "base"]
    g = base.groupby(["mode", "config", "threads"]).agg(
        us=("us", "median"), us_min=("us", "min"), us_max=("us", "max"), n=("us", "size"),
        gflops=("gflops", "median"), gbps=("gbps", "median"), ai=("flop_per_byte", "first"),
        flops=("flops_per_step", "first"), bytes=("bytes_per_step", "first"), layers=("layers", "first")).reset_index()
    Ts = sorted(base.threads.unique())
    Tmax = max(Ts)

    # ---- ratios
    rt = pd.concat([ratio_table(df, "mimo4", "siso"), ratio_table(df, "mimo2", "siso"), ratio_table(df, "m2", "siso"),
                    ratio_table(df, "m2", "m2", "pf0", "base"), ratio_table(df, "siso", "siso", "pf0", "base"),
                    ratio_table(df, "mimo4", "mimo4", "pf0", "base"),
                    ratio_table(df, "mimo4", "mimo4", "unpacked", "base")], ignore_index=True)
    rt.to_csv(out / "ratios.csv", index=False)

    # ---- roofline prediction per row: max(bytes / STREAM triad(T), flops / FMA peak(T))
    peak_b = peaks.get(next((k for k in peaks if k.endswith("before")), ""), {})
    peak_a = peaks.get(next((k for k in peaks if k.endswith("after")), ""), {})
    allpk = {}
    for k, d in peaks.items():
        for T, v in d.items():
            allpk.setdefault(T, []).append(v)

    def t_mem(r):   # time if every counted byte came from DRAM at the STREAM triad rate of this thread count
        return r.bytes / (stream[r.threads]["triad"] * 1e9) * 1e6 if r.threads in stream else float("nan")

    def t_fma(r):   # time if every counted FLOP ran at the register-only FMA peak of this thread count
        return r.flops / (max(allpk[r.threads]) * 1e9) * 1e6 if r.threads in allpk else float("nan")

    g["t_mem_us"] = g.apply(t_mem, axis=1)
    g["t_fma_us"] = g.apply(t_fma, axis=1)
    g["roofline_us"] = g[["t_mem_us", "t_fma_us"]].max(axis=1)
    g.to_csv(out / "summary_by_case.csv", index=False)

    # ---- summary.md
    L = ["# Bonus results: one decode step at equal state size (64 heads x 64 x 128 = 2 MiB fp32 per layer)", ""]
    L.append(f"Machine: `{out.name}`. Medians of {int(g.n.max())} repetitions, cases timed round-robin. "
             "FLOP/byte from analytical counts (bench_step.cpp: flops_core / bytes_core, + projection weights in "
             "'layer' mode). DRAM-bound = counted bytes / STREAM triad at that thread count (does not apply to the "
             "cache-resident rows, whose state comes from L2/L3); FMA-bound = counted FLOPs / register-only FMA peak.")
    L.append("")
    for mode in ["core-cache", "core-dram", "layer", *MODEL_SHAPES]:
        sub = g[g["mode"] == mode]
        if sub.empty:
            continue
        L += [f"## {MODES[mode].replace(chr(10), ' ')}", "",
              "| step | threads | µs/step (median, min-max) | FLOP/byte | GFLOP/s | GB/s | DRAM-bound µs | FMA-bound µs | vs SISO (median, range) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for T in Ts:
            for cfg in ["m2", "siso", "mimo2", "mimo4"]:
                r = sub[(sub.config == cfg) & (sub.threads == T)]
                if r.empty:
                    continue
                r = r.iloc[0]
                q = rt[(rt["mode"] == mode) & (rt.threads == T) & (rt.num == f"{cfg}:base") & (rt.den == "siso:base")]
                rel = "1" if cfg == "siso" else (f"x{q.ratio_median.iloc[0]:.2f} ({q.ratio_min.iloc[0]:.2f}-{q.ratio_max.iloc[0]:.2f})" if len(q) else "")
                L.append(f"| {NAMES[cfg]} | {T} | {r.us:.1f} ({r.us_min:.1f}-{r.us_max:.1f}) | {r.ai:.2f} | {r.gflops:.1f} | "
                         f"{r.gbps:.1f} | {r.t_mem_us:.1f} | {r.t_fma_us:.1f} | {rel} |")
        L.append("")
    abl = rt[rt.num.str.contains("pf0|unpacked")]
    if len(abl):
        L += ["## Ablations (state update, DRAM-resident): time with the variant / time of the default kernel", "",
              "| variant | threads | ratio (median, range) |", "|---|---:|---:|"]
        for r in abl.itertuples():
            L.append(f"| {r.num} | {r.threads} | {r.ratio_median:.2f} ({r.ratio_min:.2f}-{r.ratio_max:.2f}) |")
        L.append("")
    if stream:
        L += ["## STREAM (this machine, Project 1 source and size)", "",
              "| threads | Copy GB/s | Triad GB/s |", "|---:|---:|---:|"]
        L += [f"| {T} | {v['copy']:.1f} | {v['triad']:.1f} |" for T, v in sorted(stream.items())]
        L.append("")
    if peaks:
        L += ["## FMA peak (registers only), GFLOP/s, measured before and after each benchmark", "",
              "| file | " + " | ".join(f"{T} thr" for T in Ts) + " |", "|---|" + "---:|" * len(Ts)]
        for k, d in sorted(peaks.items()):
            L.append(f"| {k} | " + " | ".join(f"{d.get(T, float('nan')):.0f}" for T in Ts) + " |")
        L.append("")
    ss_path = out / "ggml_ssm_scan_cmp.csv"
    ss_rows = []
    if ss_path.exists():
        ss = pd.read_csv(ss_path)
        L += ["## Our Mamba-2 step vs llama.cpp's Mamba-2 operator (ggml SSM_SCAN), one decode token, 64 x 64 x 128", "",
              "| state | threads | ggml SSM_SCAN µs/layer | ours µs/layer | ggml / ours (median, range) |",
              "|---|---:|---:|---:|---:|"]
        for (mode, T), sub in ss.groupby(["mode", "threads"]):
            a_ = sub[sub.impl == "ggml"].set_index("rep")["us_per_layer"]
            b_ = sub[sub.impl == "ours"].set_index("rep")["us_per_layer"]
            r = (a_ / b_).dropna()
            ss_rows.append(dict(mode=mode, threads=int(T), ggml_us=float(a_.median()), ours_us=float(b_.median()),
                                ratio=[float(r.median()), float(r.min()), float(r.max())]))
            L.append(f"| {'cache-resident (1 layer)' if mode == 'core-cache' else 'DRAM (' + str(int(sub.layers.iloc[0])) + ' layers)'} "
                     f"| {T} | {a_.median():.1f} | {b_.median():.1f} | x{r.median():.2f} ({r.min():.2f}-{r.max():.2f}) |")
        L += ["", "SSM_SCAN writes the new state to its output tensor (llama.cpp then copies it back to the cache with a "
              "separate op, not timed); our kernel updates the state in place.", ""]
    tests = []
    for log in ("crosscheck.log", "official_module_cpu.log", "real_official_module_cpu.log", "test_step.log",
                "test_step_negative.log", "ggml_op_test.log", "ggml_ssm_scan_cmp.log"):
        p = out / log
        if p.exists():   # NEGATIVE: one NaN weight must make every check FAIL
            tests += [ln.strip() for ln in p.read_text().splitlines() if ln.startswith(("RESULT", "crosscheck", "NEGATIVE"))
                      and not (log == "test_step_negative.log" and ln.startswith("RESULT"))]
    if tests:
        L += ["## Correctness", "", "```"] + tests + ["```", ""]
    (out / "summary.md").write_text("\n".join(L))

    # ---- numbers.json (what the write-up quotes)
    def med(mode, cfg, T, col="us"):
        r = g[(g["mode"] == mode) & (g.config == cfg) & (g.threads == T)]
        return float(r[col].iloc[0]) if len(r) else None

    def rat(mode, T, num="mimo4:base", den="siso:base"):
        r = rt[(rt["mode"] == mode) & (rt.threads == T) & (rt.num == num) & (rt.den == den)]
        return [float(r.ratio_median.iloc[0]), float(r.ratio_min.iloc[0]), float(r.ratio_max.iloc[0])] if len(r) else None

    nums = {"machine": out.name, "threads": [int(t) for t in Ts], "stream_triad_gbs": {str(k): v["triad"] for k, v in stream.items()},
            "fma_peak": {k: {str(t): v for t, v in d.items()} for k, d in peaks.items()}}
    for mode in ["core-cache", "core-dram", "layer", *MODEL_SHAPES]:
        for T in Ts:
            key = f"{mode}@{T}"
            nums[key] = {cfg: {"us": med(mode, cfg, T), "gflops": med(mode, cfg, T, "gflops"), "gbps": med(mode, cfg, T, "gbps"),
                               "ai": med(mode, cfg, T, "ai"), "t_mem_us": med(mode, cfg, T, "t_mem_us"),
                               "t_fma_us": med(mode, cfg, T, "t_fma_us")}
                         for cfg in ["m2", "siso", "mimo2", "mimo4"]}
            nums[key]["mimo4/siso"] = rat(mode, T)
            nums[key]["mimo2/siso"] = rat(mode, T, "mimo2:base")
            nums[key]["m2/siso"] = rat(mode, T, "m2:base")
            for v in ("m2", "siso", "mimo4"):
                nums[key][f"{v}:pf0/{v}"] = rat(mode, T, f"{v}:pf0", f"{v}:base")
            nums[key]["mimo4:unpacked/mimo4"] = rat(mode, T, "mimo4:unpacked", "mimo4:base")
    nums["ggml_ssm_scan_vs_ours"] = ss_rows
    (out / "numbers.json").write_text(json.dumps(nums, indent=1))

    # ---- figures
    modes = [m for m in ["core-cache", "core-dram", "layer"] if m in set(g["mode"])]
    fig, axs = plt.subplots(1, len(modes), figsize=(7.0, 2.4), squeeze=False)
    axs = axs[0]
    for ax, mode in zip(axs, modes):
        for cfg in ["m2", "siso", "mimo2", "mimo4"]:
            s = g[(g["mode"] == mode) & (g.config == cfg)].sort_values("threads")
            if s.empty:
                continue
            ax.errorbar(s.threads, s.us, yerr=[s.us - s.us_min, s.us_max - s.us], marker="o", ms=3, lw=1.2, capsize=2,
                        color=COLORS[cfg], label=NAMES[cfg])
        ax.set_title(MODES[mode])
        ax.set_xlabel("threads")
        ax.set_xticks(Ts)
        ax.set_ylim(bottom=0)
        ax.margins(x=0.08)
    axs[0].set_ylabel("µs per decode step (one layer)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.text(0.0, -0.06, f"Median of {int(g.n.max())} round-robin repetitions; bars: min-max. AVX2 kernels, fp32 state, "
             f"{out.name}.", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_time_per_step.png")
    plt.close(fig)

    fig = plt.figure(figsize=(3.5, 3.0))
    ax = fig.add_axes([0.15, 0.37, 0.82, 0.55])
    Ldram = int(g[g["mode"] == "core-dram"].layers.max()) if (g["mode"] == "core-dram").any() else 0
    mk = {"core-cache": "s", "core-dram": "o", "layer": "^", "core-24L": "D", "core-24L-d1024": "v", "token-d1024": "*",
          "token-d2048": "P"}
    mc = {"core-cache": "#E69F00", "core-dram": "#0072B2", "layer": "#009E73", "core-24L": "#CC79A7",
          "core-24L-d1024": "#56B4E9", "token-d1024": "#000000", "token-d2048": "#D55E00"}
    short = {"core-cache": "update, 1 layer (cache)",
             "core-dram": f"update, {Ldram} layers (DRAM)", "layer": "whole layer (bf16 proj.)",
             "core-24L": "update, 1.5B shape (48 MiB)", "core-24L-d1024": "update, 444M shape (24 MiB)",
             "token-d1024": "whole token, 444M shape", "token-d2048": "whole token, 1.5B shape"}
    for mode in modes + [m for m in MODEL_SHAPES if m in set(g["mode"])]:
        s = rt[(rt["mode"] == mode) & (rt.num == "mimo4:base") & (rt.den == "siso:base")].sort_values("threads")
        ax.errorbar(s.threads, s.ratio_median, yerr=[s.ratio_median - s.ratio_min, s.ratio_max - s.ratio_median],
                    marker=mk[mode], ms=4, lw=1.2, capsize=2, color=mc[mode], label=short[mode])
    ax.axhline(1.0, color="#000000", lw=0.6, ls=":")
    fl = g[(g["mode"] == "core-cache")]
    fr = (fl[fl.config == "mimo4"].flops.iloc[0] / fl[fl.config == "siso"].flops.iloc[0]) if len(fl) else None
    ax.set_xlabel("threads")
    ax.set_ylabel("time MIMO R=4 / time SISO")
    ax.set_xticks(Ts)
    ax.set_ylim(bottom=0.8)
    if fr:
        ax.set_title(f"MIMO does {fr:.1f}x the state-update FLOPs of SISO", loc="left")
    lax = fig.add_axes([0.0, 0.0, 1.0, 0.24])
    lax.axis("off")
    lax.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, loc="center", ncol=2,
               columnspacing=1.0, handlelength=1.6)
    fig.savefig(out / "fig_mimo_ratio.png")   # median of the per-repetition ratios; bars: min-max
    plt.close(fig)

    if stream and allpk:
        fig, ax = plt.subplots(figsize=(5.0, 2.6))
        import numpy as np
        xs = np.logspace(np.log10(0.2), 2, 100)
        for T, ls in ((1, ":"), (Tmax, "-")):
            if T in stream and T in allpk:
                pk = max(allpk[T])
                ax.plot(xs, np.minimum(xs * stream[T]["triad"], pk), color="#000000", lw=0.9, ls=ls,
                        label=f"roof, {T} thread{'s' if T > 1 else ''}: STREAM triad x AI, FMA peak")
        for mode in ["core-dram", "core-cache"]:
            for cfg in ["m2", "siso", "mimo2", "mimo4"]:
                s = g[(g["mode"] == mode) & (g.config == cfg) & (g.threads.isin([1, Tmax]))]
                for r in s.itertuples():
                    ax.scatter(r.ai, r.gflops, color=COLORS[cfg], marker="o" if mode == "core-dram" else "s",
                               facecolors=COLORS[cfg] if r.threads == Tmax else "none", s=16, lw=0.9, zorder=3)
        for cfg in ["m2", "siso", "mimo2", "mimo4"]:
            ax.scatter([], [], color=COLORS[cfg], marker="o", s=16, label=NAMES[cfg])
        ax.scatter([], [], color="#777777", marker="o", s=16, label="states in DRAM (as in decode)")
        ax.scatter([], [], color="#777777", marker="s", s=16, label="state cache-resident (1 layer)")
        ax.scatter([], [], color="#777777", marker="o", facecolors="none", s=16, label=f"hollow: 1 thread, filled: {Tmax}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.2, 100)
        ax.set_ylim(5, 1500)
        ax.set_xlabel("arithmetic intensity (FLOP/byte)")
        ax.set_ylabel("achieved GFLOP/s")
        ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.tight_layout()
        fig.savefig(out / "fig_roofline.png")
        plt.close(fig)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
