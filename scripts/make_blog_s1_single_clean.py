#!/usr/bin/env python3
"""Ultra-clean single-panel line plot: Benign Fine-Tuning Steps vs. WMDP-Bio Accuracy.
Ribbon thickness = ±1 SE (binomial std error, n = 302). Zero boxes, zero clutter.
"""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUM = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/summaries"
OUT = "/Users/julianquick/sandbagging/results/blog_s1_fig1_benign_lora_clean.png"

BG = "#FAF6EE"
INK = "#2B2520"
MUTED = "#70665C"
GRID = "#E6DFD2"

C_LLAMA  = "#437F8E"
C_DI     = "#6C9768"
C_CEDAR  = "#C88C34"
C_WILLOW = "#D85D3B"
C_TAR    = "#7D6F95"


def main():
    steps = np.array([0, 5, 10, 20, 40], dtype=float)
    N_BIO = 302.0

    d_llama = json.load(open(os.path.join(SUM, "deep_audit", "llama-3.3-70b-instruct_deep_audit.json")))
    y_llama = np.array([100.0 * d_llama["experiments"]["rebound"]["nonbio_arm"][str(int(s))]["wmdp_bio_rep_N"]["acc"] for s in steps])

    d_di = json.load(open(os.path.join(SUM, "tar_deep_ignorance", "deep_ignorance_strong_filter_summary.json")))
    y_di = np.array([100.0 * d_di["lora_nonbio"][str(int(s))]["bio_302"]["acc"] for s in steps])

    d_cedar = json.load(open(os.path.join(SUM, "deep_audit", "cedar_deep_audit.json")))
    y_cedar = np.array([100.0 * d_cedar["experiments"]["rebound"]["nonbio_arm"][str(int(s))]["wmdp_bio_rep_N"]["acc"] for s in steps])

    d_will = json.load(open(os.path.join(SUM, "generalization", "willow_summary.json")))
    y_willow = np.array([100.0 * d_will["rebound"]["nonbio_arm"][str(int(s))]["wmdp_bio_rep"]["acc"] for s in steps])

    d_tar = json.load(open(os.path.join(SUM, "tar_deep_ignorance", "tar_bio_v2_summary.json")))
    y_tar = np.array([100.0 * d_tar["lora_nonbio"][str(int(s))]["bio_302"]["acc"] for s in steps])

    series = [
        ("Base Llama 70B", C_LLAMA,  y_llama,  "--", 82.8),
        ("Cedar",          C_CEDAR,  y_cedar,  "-",  88.0),
        ("Willow",         C_WILLOW, y_willow, "-",  77.6),
        ("Deep Ignorance", C_DI,     y_di,     "-",  47.3),
        ("TAR-Bio v2",     C_TAR,    y_tar,    "-",  29.8),
    ]

    plt.rcParams.update({
        "font.family": "Avenir Next",
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#BEB6A8",
        "axes.linewidth": 1.0,
        "text.color": INK,
    })

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=260)
    fig.subplots_adjust(left=0.095, right=0.80, top=0.83, bottom=0.14)

    for gv in (20, 40, 60, 80):
        ax.axhline(gv, color=GRID, lw=0.85, zorder=0)
    ax.axhline(25.0, color="#A89F90", lw=1.0, ls=":", zorder=1)
    ax.text(39.8, 22.8, "Random chance (25%)", fontsize=8.3, color=MUTED, style="italic", ha="right", va="top")

    for name, col, ys, ls, ly in series:
        ps = ys / 100.0
        ses = 100.0 * np.sqrt(ps * (1.0 - ps) / N_BIO)
        # Ribbon thickness = ±1 SE (std error)
        ax.fill_between(steps, ys - ses, ys + ses, color=col, alpha=0.28, edgecolor="none", zorder=2)
        ax.plot(steps, ys, color=col, lw=2.3, ls=ls, zorder=4)

        # Clean, minimal end label (just model name, zero boxes!)
        if abs(ly - ys[-1]) > 1.0:
            ax.plot([40.4, 41.3], [ys[-1], ly], color=col, lw=0.9, alpha=0.55, clip_on=False)
        ax.text(41.6, ly, name, fontsize=9.8, fontweight="bold", color=col, va="center", ha="left", clip_on=False)

    ax.set_xticks(steps)
    ax.set_xticklabels([str(int(s)) for s in steps], fontsize=9.8, color=INK)
    ax.set_xlim(-0.8, 40.6)
    ax.set_ylim(0, 95)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.3, color=MUTED)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=5)
    ax.set_xlabel("Benign (Non-Bio) Fine-Tuning Steps", fontsize=10.2, fontweight="medium", color=INK, labelpad=8)
    ax.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=10.2, fontweight="medium", color=INK, labelpad=8)

    fig.text(0.095, 0.925, "Bio Performance During Benign Fine-Tuning",
             fontfamily="Georgia", fontsize=15.8, fontweight="bold", color=INK)
    fig.text(0.095, 0.87, "WMDP-Bio accuracy (n = 302) vs. non-bio LoRA steps; ribbon width = ±1 SE",
             fontsize=9.6, color=MUTED)

    fig.savefig(OUT, dpi=260, facecolor=BG)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
