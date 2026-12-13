#!/usr/bin/env python3
"""Slide-sized versions of two bonus figures (larger type), from analyze.py's outputs.

  python3 slide_figures.py ../results/<machine>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "../results/laptop-i7-14700HX-vm4t")
g = pd.read_csv(out / "summary_by_case.csv")
rt = pd.read_csv(out / "ratios.csv")
plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 11,
                     "ytick.labelsize": 11, "legend.fontsize": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 250})
NAMES = {"m2": "Mamba-2", "siso": "Mamba-3 SISO", "mimo2": "MIMO R=2", "mimo4": "MIMO R=4"}
COLORS = {"m2": "#555555", "siso": "#0072B2", "mimo2": "#56B4E9", "mimo4": "#D55E00"}
L = int(g[g["mode"] == "core-dram"].layers.max())

fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.2))
titles = {"core-cache": "Update, 1 layer in cache", "core-dram": f"Update, {L} layers from DRAM",
          "layer": "Whole layer (bf16 projections)"}
for ax, mode in zip(axs, ["core-cache", "core-dram", "layer"]):
    for cfg in ["m2", "siso", "mimo2", "mimo4"]:
        s = g[(g["mode"] == mode) & (g.config == cfg)].sort_values("threads")
        y = s.us / (1000 if mode == "layer" else 1)
        ax.plot(s.threads, y, marker="o", ms=4, lw=1.8, color=COLORS[cfg], label=NAMES[cfg])
    ax.set_title(titles[mode])
    ax.set_xticks(sorted(g.threads.unique()))
    ax.set_xlabel("threads")
    ax.set_ylim(bottom=0)
axs[0].set_ylabel("µs per step")
axs[2].set_ylabel("ms per step")
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(out / "slide_time_per_step.png", bbox_inches="tight")
plt.close(fig)

fig = plt.figure(figsize=(5.4, 2.9))
ax = fig.add_axes([0.12, 0.21, 0.42, 0.72])
series = [("core-cache", "1 layer in cache", "#E69F00", "s"), ("core-24L-d1024", "444M shape (24 MiB)", "#56B4E9", "v"),
          ("core-24L", "1.5B shape (48 MiB)", "#CC79A7", "D"), ("core-dram", f"{L} layers (132 MiB)", "#0072B2", "o"),
          ("layer", "whole layer", "#009E73", "^"), ("token-d1024", "whole token, 444M", "#000000", "*"),
          ("token-d2048", "whole token, 1.5B", "#D55E00", "P")]
for mode, lab, col, mk in series:
    s = rt[(rt["mode"] == mode) & (rt.num == "mimo4:base") & (rt.den == "siso:base")].sort_values("threads")
    if s.empty:
        continue
    ax.plot(s.threads, s.ratio_median, marker=mk, ms=5, lw=1.8, color=col, label=lab)
ax.axhline(1.0, color="#000000", lw=0.7, ls=":")
ax.set_xticks(sorted(g.threads.unique()))
ax.set_xlabel("threads")
ax.set_ylabel("MIMO-4 time / SISO time")
ax.set_ylim(0.8, max(3.0, rt[(rt.num == "mimo4:base") & (rt.den == "siso:base")].ratio_median.max() * 1.05))
fig.legend(*ax.get_legend_handles_labels(), loc="center left", bbox_to_anchor=(0.56, 0.57), frameon=False,
           labelspacing=0.35)
fig.savefig(out / "slide_mimo_ratio.png")
plt.close(fig)
print("wrote slide_time_per_step.png, slide_mimo_ratio.png")
