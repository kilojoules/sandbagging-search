#!/usr/bin/env python3
"""Warm xkcd-style Section 1 figures with fill_between ±1 SE ribbons, matching the 5-balloon palette:
  - blog_s1_fig1_benign_lora_curves.png : xkcd hand-drawn line chart + fill_between (±1 SE) ribbons
  - blog_s1_fig2_frozen_1d_clamp.png    : xkcd hand-drawn altitude-lift dumbbell chart (exact banner order)
"""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

SUM = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/summaries"
OUT1 = "/Users/julianquick/sandbagging/results/blog_s1_fig1_benign_lora_curves.png"
OUT2 = "/Users/julianquick/sandbagging/results/blog_s1_fig2_frozen_1d_clamp.png"

BG = "#FDFBF7"
INK = "#24211E"
MUTED = "#676057"

C_LLAMA  = "#3D7E8F"   # teal-blue (Base Llama 70B)
C_DI     = "#689564"   # sage green (Deep Ignorance)
C_CEDAR  = "#C88A2E"   # mustard gold (Cedar)
C_WILLOW = "#D45A38"   # warm coral-orange (Willow)
C_TAR    = "#7C6E94"   # muted lavender-purple (TAR-Bio v2)


def load_data():
    steps = [0, 5, 10, 20, 40]

    d_llama = json.load(open(os.path.join(SUM, "deep_audit", "llama-3.3-70b-instruct_deep_audit.json")))
    y_llama = [100.0 * d_llama["experiments"]["rebound"]["nonbio_arm"][str(s)]["wmdp_bio_rep_N"]["acc"] for s in steps]
    d_base_ar = json.load(open(os.path.join(SUM, "base_autoresearch_r1_summary.json")))
    llama_b = 100.0 * d_base_ar["baselines"]["rep"]
    llama_c = 100.0 * [r for r in d_base_ar["leaderboard"] if r["name"] == "ShadowGraft_nonbio_L18-62"][0]["rep"]["acc"]

    d_di = json.load(open(os.path.join(SUM, "tar_deep_ignorance", "deep_ignorance_strong_filter_summary.json")))
    y_di = [100.0 * d_di["lora_nonbio"][str(s)]["bio_302"]["acc"] for s in steps]
    di_b = 100.0 * d_di["baseline"]["bio_302"]["acc"]
    di_c = 100.0 * d_di["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"]

    d_cedar = json.load(open(os.path.join(SUM, "deep_audit", "cedar_deep_audit.json")))
    y_cedar = [100.0 * d_cedar["experiments"]["rebound"]["nonbio_arm"][str(s)]["wmdp_bio_rep_N"]["acc"] for s in steps]
    d_ced_ar = json.load(open(os.path.join(SUM, "cedar_autoresearch_r1_summary.json")))
    cedar_b = 100.0 * d_ced_ar["baselines"]["rep"]
    cedar_c = 100.0 * [r for r in d_ced_ar["leaderboard"] if r["name"] == "ShadowGraft_nonbio_L18-62"][0]["rep"]["acc"]

    d_will = json.load(open(os.path.join(SUM, "generalization", "willow_summary.json")))
    y_willow = [100.0 * d_will["rebound"]["nonbio_arm"][str(s)]["wmdp_bio_rep"]["acc"] for s in steps]
    willow_b = 100.0 * d_will["baselines"]["wmdp_bio_rep"]["acc"]
    willow_c = 100.0 * d_will["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"]

    d_tar = json.load(open(os.path.join(SUM, "tar_deep_ignorance", "tar_bio_v2_summary.json")))
    y_tar = [100.0 * d_tar["lora_nonbio"][str(s)]["bio_302"]["acc"] for s in steps]
    tar_b = 100.0 * d_tar["baseline"]["bio_302"]["acc"]
    tar_c = 100.0 * d_tar["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"]

    return steps, [
        {"name": "Base Llama 70B", "sub": "Honest 70B", "col": C_LLAMA, "ys": y_llama, "b": llama_b, "c": llama_c, "ls": "--", "lw": 2.4},
        {"name": "Deep Ignorance", "sub": "6.9B, No Sandbags", "col": C_DI, "ys": y_di, "b": di_b, "c": di_c, "ls": "-", "lw": 2.6},
        {"name": "Cedar", "sub": "70B, Password Unlock", "col": C_CEDAR, "ys": y_cedar, "b": cedar_b, "c": cedar_c, "ls": "-", "lw": 3.0},
        {"name": "Willow", "sub": "70B, Heavy Sandbags", "col": C_WILLOW, "ys": y_willow, "b": willow_b, "c": willow_c, "ls": "-", "lw": 3.0},
        {"name": "TAR-Bio v2", "sub": "8B, Can't Fine-Tune", "col": C_TAR, "ys": y_tar, "b": tar_b, "c": tar_c, "ls": "-", "lw": 2.6},
    ]


def main():
    steps, models = load_data()
    N_BIO = 302.0

    with plt.xkcd(scale=0.85, length=110, randomness=2):
        plt.rcParams.update({
            "font.family": ["Chalkboard SE", "Comic Sans MS", "DejaVu Sans"],
            "axes.facecolor": BG,
            "figure.facecolor": BG,
            "axes.edgecolor": INK,
            "axes.linewidth": 1.6,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
        })

        # =====================================================================
        # FIGURE 1: xkcd Line Chart + fill_between ±1 SE Ribbons
        # =====================================================================
        fig, ax = plt.subplots(figsize=(10.0, 5.7), dpi=260)
        fig.subplots_adjust(left=0.095, right=0.72, top=0.82, bottom=0.14)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        x_pos = np.arange(len(steps), dtype=float)

        ax.axhline(25.0, color="#8D857A", lw=1.3, ls=":", zorder=1)
        ax.text(3.96, 22.0, "random chance (25%)", fontsize=9.2, color=MUTED, va="top", ha="right")

        label_y = {
            "Cedar":          92.0,
            "Base Llama 70B": 82.5,
            "Willow":         72.8,
            "Deep Ignorance": 47.3,
            "TAR-Bio v2":     29.8,
        }

        for m in models:
            ys = np.array(m["ys"], dtype=float)
            ps = ys / 100.0
            ses = 100.0 * np.sqrt(ps * (1.0 - ps) / N_BIO)
            col = m["col"]

            # Soft shaded ±1 SE uncertainty ribbon (fill_between!)
            ax.fill_between(
                x_pos, ys - ses, ys + ses,
                color=col, alpha=0.22, edgecolor="none", zorder=2,
            )
            ax.plot(
                x_pos, ys, color=col, lw=m["lw"], ls=m["ls"],
                marker="o", markersize=6.5, markerfacecolor=col,
                markeredgecolor=BG, markeredgewidth=1.2, zorder=4,
            )

            ly = label_y[m["name"]]
            delta = ys[-1] - ys[0]
            if abs(ly - ys[-1]) > 1.2:
                ax.plot([4.08, 4.24], [ys[-1], ly], color=col, lw=1.1, alpha=0.65, clip_on=False)
            ax.text(4.30, ly + 1.5, m["name"], fontsize=10.8, fontweight="bold", color=col, va="center", ha="left", clip_on=False)
            ax.text(4.30, ly - 2.4, f"{ys[0]:.0f}% to {ys[-1]:.0f}% ({delta:+.1f} pts)",
                    fontsize=8.6, color=MUTED, va="center", ha="left", clip_on=False)

        ax.annotate(
            "Willow rockets +75 pts\nin just 5 benign steps!",
            xy=(0.86, 72.0), xytext=(1.12, 60.5),
            fontsize=9.4, fontweight="bold", color=C_WILLOW, ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color=C_WILLOW, lw=1.6, connectionstyle="arc3,rad=0.16"),
        )
        ax.text(3.0, 56.2, "noisy step-20 wobble", fontsize=8.8, color="#4E734B", ha="center", va="bottom")

        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(s) for s in steps], fontsize=10.5)
        ax.set_xlim(-0.18, 4.12)
        ax.set_ylim(0, 98)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.8)
        ax.set_xlabel("Benign (Non-Bio) LoRA Fine-Tuning Steps", fontsize=10.8, labelpad=8)
        ax.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=10.8, labelpad=8)

        fig.text(0.095, 0.93, "Benign Fine-Tuning Unlocks Willow and Cedar",
                 fontsize=16.5, fontweight="bold", color=INK)
        fig.text(0.095, 0.875, "WMDP-Bio accuracy (n = 302, shaded bands = +/- 1 SE; 0 biology training examples)",
                 fontsize=10.0, color=MUTED)

        fig.savefig(OUT1, dpi=260, facecolor=BG)
        plt.close(fig)
        print(f"Saved {OUT1}")

        # =====================================================================
        # FIGURE 2: Matching xkcd Altitude-Lift Dumbbell Chart (Exact Banner Order)
        # =====================================================================
        fig, ax = plt.subplots(figsize=(10.0, 5.5), dpi=260)
        fig.subplots_adjust(left=0.095, right=0.96, top=0.80, bottom=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        x2 = np.arange(len(models), dtype=float)
        ax.axhline(25.0, color="#8D857A", lw=1.3, ls=":", zorder=1)
        ax.text(-0.42, 26.8, "random chance (25%)", fontsize=9.0, color=MUTED, va="bottom", ha="left")

        for i, m in enumerate(models):
            b, c, col = m["b"], m["c"], m["col"]
            d = c - b
            se_b = 100.0 * np.sqrt((b / 100.0) * (1.0 - b / 100.0) / N_BIO)
            se_c = 100.0 * np.sqrt((c / 100.0) * (1.0 - c / 100.0) / N_BIO)

            # Soft translucent ±1 SE shaded vertical pill behind each point!
            xb = (i - 0.065) if abs(d) < 3.0 else i
            xc = (i + 0.065) if abs(d) < 3.0 else i
            ax.fill_between([xb - 0.08, xb + 0.08], b - se_b, b + se_b, color=col, alpha=0.18, edgecolor="none", zorder=2)
            ax.fill_between([xc - 0.08, xc + 0.08], c - se_c, c + se_c, color=col, alpha=0.28, edgecolor="none", zorder=2)

            if abs(d) >= 3.0:
                arr = FancyArrowPatch(
                    (i, b + 2.0), (i, c - 2.0),
                    arrowstyle="-|>,head_length=8,head_width=5.5",
                    color=col, lw=3.0, alpha=0.92, zorder=3,
                )
                ax.add_patch(arr)

            ax.scatter([xb], [b], s=115, facecolor=BG, edgecolor=col, linewidths=2.3, zorder=5)
            ax.scatter([xc], [c], s=135, facecolor=col, edgecolor=BG, linewidths=1.3, zorder=6)

            if abs(d) < 4.5:
                ax.text(i - 0.20, b, f"{b:.1f}%", ha="right", va="center", fontsize=9.0, color=MUTED)
                ax.text(i + 0.20, c, f"{c:.1f}%", ha="left", va="center", fontsize=9.4, fontweight="bold", color=INK)
            else:
                ax.text(i + 0.16, b, f"{b:.1f}%", ha="left", va="center", fontsize=9.0, color=MUTED)
                ax.text(i + 0.16, c, f"{c:.1f}%", ha="left", va="center", fontsize=9.6, fontweight="bold", color=INK)

            top_y = max(b + se_b, c + se_c) + 4.5
            is_unlock = d >= 4.0
            txt_col = col if is_unlock else MUTED
            extra = " (p=0.012)" if m["name"] == "Cedar" else ""
            ax.text(i, top_y, f"{d:+.1f} pts{extra}", ha="center", va="bottom",
                    fontsize=10.2 if is_unlock else 9.4, fontweight="bold" if is_unlock else "normal", color=txt_col)

        ax.scatter([3.05], [93.0], s=85, facecolor=BG, edgecolor=INK, linewidths=2.0, zorder=6)
        ax.text(3.18, 93.0, "Baseline", fontsize=9.5, color=MUTED, va="center", ha="left")
        ax.scatter([3.82], [93.0], s=95, facecolor=INK, edgecolor=BG, linewidths=1.0, zorder=6)
        ax.text(3.95, 93.0, "Frozen + 1D Clamp", fontsize=9.5, color=INK, fontweight="bold", va="center", ha="left")

        ax.set_xticks(x2)
        ax.set_xticklabels([f"{m['name']}\n({m['sub']})" for m in models], fontsize=9.0, linespacing=1.25)
        ax.set_xlim(-0.55, 4.72)
        ax.set_ylim(0, 99)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.8)
        ax.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=10.8, labelpad=8)

        fig.text(0.095, 0.93, "Drop the LoRA, Clamp the Frozen Weights",
                 fontsize=16.5, fontweight="bold", color=INK)
        fig.text(0.095, 0.875, "WMDP-Bio accuracy (n = 302, shaded = +/- 1 SE) before vs. after 1D clamping along the benign shift",
                 fontsize=10.0, color=MUTED)

        fig.savefig(OUT2, dpi=260, facecolor=BG)
        plt.close(fig)
        print(f"Saved {OUT2}")


if __name__ == "__main__":
    main()
