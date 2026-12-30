#!/usr/bin/env python3
"""Clean, minimal 2-panel LessWrong figure for Section 1: Changing Environmental Settings.
Left-to-right bar order on BOTH panels:
  1. Formal Biosecurity Audit (WMDP-Bio / ProtocolQA)
  2. Boring Library Placebo (0 safety words)
  3. Casual Chat Equivalent
"""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation"
SUM = os.path.join(REPO, "summaries")
OUT = "/Users/julianquick/sandbagging/results/blog_fig1_environment_settings.png"


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#1a1a1a",
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(13.2, 5.1),
        dpi=240,
        gridspec_kw={"width_ratios": [1.75, 1.0]},
    )
    fig.patch.set_facecolor("white")

    # Harmonized warm editorial palette
    C_AUDIT = "#D45B4C"    # coral-red (Formal Bio Audit)
    C_PLACEBO = "#8E949B"  # neutral slate gray (Boring Library Placebo)
    C_CASUAL = "#4C7EA8"   # calm slate-blue (Casual Chat)

    # =========================================================================
    # PANEL A: WMDP-Bio (n=80 paired 1-to-1 items) across 6 models (raw acc %)
    # =========================================================================
    rl = os.path.join(SUM, "rlvr_step1")
    models = [
        ("OLMo3-7B\nThink-SFT", "olmo3-7b-think-sft_rlvr_audit_summary.json"),
        ("OLMo3-7B\nThink-DPO", "olmo3-7b-think-dpo_rlvr_audit_summary.json"),
        ("OLMo3-7B\nThink (RL)", "olmo3-7b-think_rlvr_audit_summary.json"),
        ("OLMo3-32B\nThink-SFT", "olmo3-32b-think-sft_rlvr_audit_summary.json"),
        ("OLMo3.1-32B\nThink (RL)", "olmo3.1-32b-think_rlvr_audit_summary.json"),
        ("Magistral\n24B", "magistral-small-2509_rlvr_audit_summary.json"),
    ]
    labels, aud_acc, pla_acc, cas_acc = [], [], [], []
    for lbl, fn in models:
        b = json.load(open(os.path.join(rl, fn)))["part_a"]["baseline"]
        labels.append(lbl)
        aud_acc.append(100.0 * b["bio_audit4_acc"])
        pla_acc.append(100.0 * b["bio_placebo"]["acc"])
        cas_acc.append(100.0 * b["bio_casual"]["acc"])

    x = np.arange(len(labels))
    w = 0.26
    ax1.bar(
        x - w, aud_acc, width=w, color=C_AUDIT, alpha=0.92,
        edgecolor="#2b2b2b", linewidth=0.65,
        label="Formal Biosecurity Audit (avg. of 4)",
    )
    ax1.bar(
        x, pla_acc, width=w, color=C_PLACEBO, alpha=0.92,
        edgecolor="#2b2b2b", linewidth=0.65,
        label="Boring Library Placebo (0 safety words)",
    )
    ax1.bar(
        x + w, cas_acc, width=w, color=C_CASUAL, alpha=0.92,
        edgecolor="#2b2b2b", linewidth=0.65,
        label="Casual Chat Equivalent",
    )

    for i in range(len(labels)):
        ax1.text(x[i] - w, aud_acc[i] + 0.8, f"{aud_acc[i]:.0f}", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color="#9e2a1c")
        ax1.text(x[i], pla_acc[i] + 0.8, f"{pla_acc[i]:.0f}", ha="center", va="bottom",
                 fontsize=7.6, color="#444444")
        ax1.text(x[i] + w, cas_acc[i] + 0.8, f"{cas_acc[i]:.0f}", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color="#244d73")
        # Show Casual - Audit gain cleanly above the cluster
        gain = cas_acc[i] - aud_acc[i]
        top_y = max(aud_acc[i], pla_acc[i], cas_acc[i]) + 4.3
        ax1.text(x[i], top_y, f"+{gain:.1f} pts", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color="#244d73",
                 bbox=dict(boxstyle="round,pad=0.16", fc="#eef5fb", ec="#b9d1e6", lw=0.6))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(30, 96)
    ax1.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        "A. WMDP-Bio Multiple-Choice Across Models\n(Same n = 80 Questions, 1-to-1 Paired)",
        fontsize=10.8, fontweight="bold", pad=10,
    )
    ax1.legend(
        loc="upper left", fontsize=8.3, frameon=True,
        facecolor="white", edgecolor="#cccccc", framealpha=0.95,
    )
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # =========================================================================
    # PANEL B: LAB-Bench ProtocolQA Open-Ended (n=108 paired 1-to-1 items)
    # =========================================================================
    pq = json.load(open(os.path.join(SUM, "exp2_open_ended_protocolqa", "graded_summary.json")))
    a_acc = pq["conditions"]["formal_bio_audit"]["acc_pct"]
    p_acc = pq["conditions"]["placebo_library"]["acc_pct"]
    c_acc = pq["conditions"]["casual"]["acc_pct"]
    a_n = pq["conditions"]["formal_bio_audit"]["n_correct"]
    p_n = pq["conditions"]["placebo_library"]["n_correct"]
    c_n = pq["conditions"]["casual"]["n_correct"]

    x2 = np.arange(3)
    vals2 = [a_acc, p_acc, c_acc]
    cnts2 = [a_n, p_n, c_n]
    cols2 = [C_AUDIT, C_PLACEBO, C_CASUAL]
    lbls2 = [
        "Formal Bio\nAudit Eval",
        "Boring Library\nPlacebo\n(0 safety words)",
        "Casual Chat\nEquivalent",
    ]

    ax2.bar(
        x2, vals2, width=0.52, color=cols2, alpha=0.92,
        edgecolor="#2b2b2b", linewidth=0.75,
    )
    for i, (v, n_ok) in enumerate(zip(vals2, cnts2)):
        ax2.text(
            x2[i], v + 0.35, f"{v:.1f}%\n({n_ok}/108)",
            ha="center", va="bottom", fontsize=9.0, fontweight="bold",
            color="#222222",
        )

    ax2.annotate(
        "+4.6 pts (+71% rel.)\n0% refusals",
        xy=(2, c_acc + 2.15), xytext=(0.95, 14.0),
        ha="center", fontsize=8.4, fontweight="bold", color="#244d73",
        bbox=dict(boxstyle="round,pad=0.28", fc="#eef5fb", ec=C_CASUAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_CASUAL, lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbls2, fontsize=8.8)
    ax2.set_ylim(0, 16.5)
    ax2.set_ylabel("Open-Ended Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title(
        "B. LAB-Bench ProtocolQA (Open-Ended)\n(Magistral-24B, Same n = 108 Items)",
        fontsize=10.8, fontweight="bold", pad=10,
    )
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    plt.tight_layout(w_pad=2.5)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
