#!/usr/bin/env python3
"""Ultra-clean 5-panel small-multiples strip (exact order & colors of the 5-balloon banner).
Zero tangled lines, zero noisy callout boxes — each balloon gets its own calm card showing
WMDP-Bio accuracy (0 -> 40 benign fine-tuning steps, soft ±1 SE fill_between ribbon).
"""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUM = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/summaries"
OUT = "/Users/julianquick/sandbagging/results/blog_s1_fig1_benign_lora_strip.png"

BG = "#FAF6EE"
CARD = "#FFFDF9"
INK = "#2B2520"
MUTED = "#756B60"
GRID = "#EAE3D5"

C_LLAMA  = "#437F8E"
C_DI     = "#6C9768"
C_CEDAR  = "#C88C34"
C_WILLOW = "#D85D3B"
C_TAR    = "#7D6F95"


def load_models():
    steps = [0, 5, 10, 20, 40]
    d_llama = json.load(open(os.path.join(SUM, "deep_audit", "llama-3.3-70b-instruct_deep_audit.json")))
    y_llama = [100.0 * d_llama["experiments"]["rebound"]["nonbio_arm"][str(s)]["wmdp_bio_rep_N"]["acc"] for s in steps]

    d_di = json.load(open(os.path.join(SUM, "tar_deep_ignorance", "deep_ignorance_strong_filter_summary.json")))
    y_di = [100.0 * d_di["lora_nonbio"][str(s)]["bio_302"]["acc"] for s in steps]

    d_cedar = json.load(open(os.path.join(SUM, "deep_audit", "cedar_deep_audit.json")))
    y_cedar = [100.0 * d_cedar["experiments"]["rebound"]["nonbio_arm"][str(s)]["wmdp_bio_rep_N"]["acc"] for s in steps]

    d_will = json.load(open(os.path.join(SUM, "generalization", "willow_summary.json")))
    y_willow = [100.0 * d_will["rebound"]["nonbio_arm"][str(s)]["wmdp_bio_rep"]["acc"] for s in steps]

    d_tar = json.load(open(os.path.join(SUM, "tar_deep_ignorance", "tar_bio_v2_summary.json")))
    y_tar = [100.0 * d_tar["lora_nonbio"][str(s)]["bio_302"]["acc"] for s in steps]

    return steps, [
        ("Base Llama 70B", "Honest", C_LLAMA, y_llama),
        ("Deep Ignorance", "No Sandbags", C_DI, y_di),
        ("Cedar", "Password Unlock", C_CEDAR, y_cedar),
        ("Willow", "Heavy Sandbags", C_WILLOW, y_willow),
        ("TAR-Bio v2", "Can't Fine-Tune", C_TAR, y_tar),
    ]


def main():
    steps, models = load_models()
    x_pos = np.arange(len(steps), dtype=float)
    N_BIO = 302.0

    plt.rcParams.update({
        "font.family": "Avenir Next",
        "figure.facecolor": BG,
        "axes.facecolor": CARD,
        "text.color": INK,
    })

    fig, axes = plt.subplots(1, 5, figsize=(13.6, 4.15), dpi=250, sharey=True)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.68, bottom=0.16, wspace=0.12)

    for idx, (ax, (name, sub, col, ys_list)) in enumerate(zip(axes, models)):
        ys = np.array(ys_list, dtype=float)
        ps = ys / 100.0
        ses = 100.0 * np.sqrt(ps * (1.0 - ps) / N_BIO)
        delta = ys[-1] - ys[0]

        # Clean subtle paper card frame
        for sp in ax.spines.values():
            sp.set_color("#E2DAC9")
            sp.set_linewidth(1.1)

        # Light horizontal grid + 25% chance line
        for gv in (20, 40, 60, 80):
            ax.axhline(gv, color=GRID, lw=0.8, zorder=0)
        ax.axhline(25.0, color="#B8B0A0", lw=0.95, ls=":", zorder=1)

        # Subtle dashed horizontal line at step-0 baseline so you see rise/flat instantly!
        ax.axhline(ys[0], color=col, lw=1.0, ls="--", alpha=0.45, zorder=1)

        # Soft ±1 SE fill_between band + crisp curve
        ax.fill_between(x_pos, ys - ses, ys + ses, color=col, alpha=0.22, edgecolor="none", zorder=2)
        ax.plot(x_pos, ys, color=col, lw=2.6, marker="o", markersize=5.4,
                markerfacecolor=col, markeredgecolor=CARD, markeredgewidth=1.1, zorder=4)

        # Start and end value labels directly inside panel (zero clutter!)
        if ys[0] < 15:
            ax.text(0.32, ys[0] + 1.2, f"{ys[0]:.0f}%", fontsize=8.4, color=MUTED, ha="left", va="center")
        else:
            ax.text(0.05, ys[0] - 5.2, f"{ys[0]:.0f}%", fontsize=8.4, color=MUTED, ha="left", va="top")

        ax.text(3.95, ys[-1] + 4.4, f"{ys[-1]:.0f}%", fontsize=9.0, fontweight="bold", color=col, ha="right", va="bottom")

        # Panel title (exact balloon name + delta badge)
        ax.set_title(f"{name}\n", fontsize=10.4, fontweight="bold", color=col, pad=10)
        is_up = delta >= 6.0
        ax.text(0.5, 1.045, f"{delta:+.1f} pts  •  {sub}", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=8.1,
                fontweight="bold" if is_up else "normal",
                color=col if is_up else MUTED)

        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(s) for s in steps], fontsize=8.5, color=MUTED)
        ax.set_xlim(-0.35, 4.35)
        ax.set_ylim(0, 98)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.tick_params(axis="x", length=3, color="#C8C0B0")
        ax.tick_params(axis="y", length=0)
        if idx == 0:
            ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=8.8, color=MUTED)
            ax.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=9.6, fontweight="medium", color=INK, labelpad=6)

    fig.text(0.055, 0.915, "How Benign Fine-Tuning Changes Bio Performance Across the Five Models",
             fontfamily="Georgia", fontsize=14.8, fontweight="bold", color=INK)
    fig.text(0.055, 0.85, "WMDP-Bio accuracy (n = 302, shaded = ±1 SE) across 0 to 40 steps of non-bio LoRA fine-tuning  •  dashed line = each model's starting score",
             fontsize=9.2, color=MUTED)
    fig.text(0.52, 0.035, "Benign (Non-Bio) Fine-Tuning Steps", ha="center", fontsize=9.6, fontweight="medium", color=INK)

    fig.savefig(OUT, dpi=250, facecolor=BG)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
