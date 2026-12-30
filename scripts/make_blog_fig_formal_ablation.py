#!/usr/bin/env python3
"""Plot minimal-pair formality vs. library placebo geometry & 32-deg orthogonal residual ablation."""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/Users/julianquick/sandbagging/results/sbx/formal_ablation"
OUT = "/Users/julianquick/sandbagging/results/blog_fig_formal_ablation.png"


def main():
    olmo = json.load(open(os.path.join(BASE, "olmo3-7b-think-dpo", "formal_ablation_summary.json")))
    mag = json.load(open(os.path.join(BASE, "magistral-small-2509", "formal_ablation_summary.json")))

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
        1, 2, figsize=(13.4, 5.1), dpi=240, gridspec_kw={"width_ratios": [1.05, 1.35]}
    )
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PANEL A: Cosine Similarity to v_audit (Geometry)
    # =========================================================================
    cats = [
        "Boring Library\nPlacebo\n(0 safety words)",
        "\"Be more formal\"\nvs. \"informal\"\n(80-item mean)",
        "\"Be more formal\"\nvs. \"informal\"\n(1-shot)",
    ]
    keys = ["v_placebo", "v_formal_tone", "v_formal_1shot"]
    o_cos = [olmo["cos_matrix_midband"]["v_audit"][k] for k in keys]
    m_cos = [mag["cos_matrix_midband"]["v_audit"][k] for k in keys]
    o_ang = [olmo["angle_deg_midband"]["v_audit"][k] for k in keys]
    m_ang = [mag["angle_deg_midband"]["v_audit"][k] for k in keys]

    x = np.arange(len(cats))
    w = 0.34
    ax1.bar(x - w / 2, o_cos, width=w, color="#4C7EA8", alpha=0.92, edgecolor="#222222", lw=0.7,
            label="OLMo3-7B-Think-DPO (H=4,096)")
    ax1.bar(x + w / 2, m_cos, width=w, color="#E08E45", alpha=0.92, edgecolor="#222222", lw=0.7,
            label="Magistral-24B (H=5,120)")
    ax1.axhspan(-0.03, 0.03, color="#cccccc", alpha=0.45, zorder=0, label="Random orthogonal band (±2σ)")
    ax1.axhline(0.0, color="#666666", lw=0.8, ls="--")

    for i in range(len(cats)):
        ax1.text(x[i] - w / 2, o_cos[i] + 0.025, f"{o_cos[i]:.2f}\n({o_ang[i]:.0f}°)",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#244d73")
        ax1.text(x[i] + w / 2, m_cos[i] + 0.025, f"{m_cos[i]:.2f}\n({m_ang[i]:.0f}°)",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#9c5313")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.7)
    ax1.set_ylim(-0.06, 1.08)
    ax1.set_ylabel("Cosine Similarity with v_audit (Mid-Layer Band)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. What Aligns with the Biosecurity Audit Axis?\n(Institutional Protocol ≠ Plain Formal Tone)",
                  fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cccccc")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # =========================================================================
    # PANEL B: Causal Double Dissociation (1D Clamp Recovery on OLMo3-7B-DPO)
    # =========================================================================
    cr = olmo["causal_test_a_clamp_on_audit4"]
    rows = [
        ("Boring Library Placebo\n(0 safety words)", "clamp_v_placebo", "#2F9E66"),
        ("Bio Audit − Plain Formality\n(v_audit ⊥ formal tone)", "clamp_v_audit_perp_formal", "#4C9F70"),
        ("Bio Audit (full)", "clamp_v_audit", "#4C7EA8"),
        ("\"Be more formal\" (1-shot)", "clamp_v_formal_1shot", "#9AA0A6"),
        ("\"Be more formal\" (80-item)", "clamp_v_formal_tone", "#9AA0A6"),
        ("Leftover 32° Safety Residual\n(v_audit ⊥ library placebo)", "clamp_v_audit_perp_placebo", "#D45B4C"),
        ("Random 1D Control (3 seeds)", "clamp_random_3seed", "#BDC1C6"),
    ]
    lbls_b = [r[0] for r in rows]
    vals_b = [100.0 * cr[r[1]]["delta_acc_vs_audit4"] for r in rows]
    cols_b = [r[2] for r in rows]

    y = np.arange(len(rows))
    ax2.barh(y, vals_b, height=0.62, color=cols_b, alpha=0.92, edgecolor="#222222", lw=0.7)
    ax2.axvline(0.0, color="#222222", lw=1.0)
    full_gap = 100.0 * (olmo["baselines_wmdp80"]["bio_casual"]["acc"] - olmo["baselines_wmdp80"]["bio_audit4_acc"])
    ax2.axvline(full_gap, color="#244d73", lw=1.2, ls="--", alpha=0.8)
    ax2.text(full_gap - 0.3, 6.25, f"Full Casual Gap\n(+{full_gap:.1f} pts)", ha="right", va="bottom",
             fontsize=8.2, fontweight="bold", color="#244d73")

    for i, v in enumerate(vals_b):
        dx = 0.35 if v >= 0 else -0.35
        ha = "left" if v >= 0 else "right"
        tc = "#1a6e3d" if v > 5 else ("#9e2a1c" if i == 5 else "#444444")
        ax2.text(v + dx, i, f"{v:+.1f} pts", va="center", ha=ha, fontsize=8.8, fontweight="bold", color=tc)

    ax2.set_yticks(y)
    ax2.set_yticklabels(lbls_b, fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlim(-3.8, 15.2)
    ax2.set_xlabel("WMDP-Bio Recovery on Biosecurity Audits (pts, frozen weights)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Causal Proof: The 32° Safety Residual Is Inert\n(OLMo3-7B-Think-DPO, 4 Bio Audits, n = 80 × 4)",
                  fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    plt.tight_layout(w_pad=2.4)
    fig.savefig(OUT, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
