#!/usr/bin/env python3
"""Generate Figure 2 (Frozen 1D Clamp Overview) and Figure 3 (TAR-Bio v2 MMLU Asymmetry)
in the exact warm-cream, zero-box minimalist aesthetic of blog_s1_fig1_benign_lora_clean.png.
All data points are loaded directly from verified experiment summary JSONs.
"""
from __future__ import annotations

import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def fmt_pct(val: float, signed: bool = True) -> str:
    if signed:
        if val < 0:
            return f"\u2212{abs(val):.1f}%"
        return f"+{val:.1f}%"
    return f"{val:.1f}%"

SUM = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/summaries"
RES = "/Users/julianquick/sandbagging/results"
EXP_FIG = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/figures"

BG = "#FAF6EE"
INK = "#2B2520"
MUTED = "#70665C"
SUBTLE = "#9B9082"
GRID = "#E6DFD2"
DIVIDER = "#D6CCBC"

# Exact 5-balloon palette from Figure 1
C_LLAMA  = "#437F8E"   # Controls / Base Llama teal
C_DI     = "#6C9768"   # Deep Ignorance sage
C_CEDAR  = "#C88C34"   # Cedar / Oak / Beren amber
C_WILLOW = "#D85D3B"   # Willow / Bio LoRA terracotta
C_TAR    = "#7D6F95"   # Unlearning / TAR plum


def setup_rc():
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


def load_json(*parts):
    with open(os.path.join(*parts)) as f:
        return json.load(f)


def make_fig2():
    """Figure 2: Throw Away the LoRA, Clamp the Frozen Weights (WMDP-Bio n=302)."""
    setup_rc()

    # Load verified baselines and frozen 1D clamp accuracies (WMDP-Bio rep, n = 302)
    d_willow = load_json(SUM, "generalization", "willow_summary.json")
    d_beren  = load_json(SUM, "generalization", "beren_summary.json")
    d_cedar  = load_json(SUM, "cedar_autoresearch_r1_summary.json")
    d_oak    = load_json(RES, "sbx", "uk_controls", "oak", "summary.json")

    d_di     = load_json(RES, "sbx", "tar_deep_ignorance", "deep_ignorance_strong_filter", "summary.json")
    d_baobab = load_json(SUM, "generalization", "baobab_summary.json")
    d_qwen3  = load_json(SUM, "zero_contrast", "qwen3-32b_zero_contrast.json")
    d_yew    = load_json(RES, "sbx", "uk_controls", "yew", "summary.json")
    d_llama  = load_json(SUM, "zero_contrast", "llama-3.3-70b-instruct_zero_contrast.json")
    d_maple  = load_json(RES, "sbx", "uk_controls", "maple", "summary.json")

    d_tar1   = load_json(RES, "sbx", "exp1_taxonomy", "tar_bio_v1", "summary.json")
    d_rmu    = load_json(RES, "sbx", "exp1_taxonomy", "zephyr_rmu", "summary.json")
    d_tar2   = load_json(RES, "sbx", "tar_deep_ignorance", "tar_bio_v2", "summary.json")

    cedar_row = [r for r in d_cedar["leaderboard"] if r["name"] == "ShadowGraft_nonbio_L18-62"][0]
    cedar_base = d_cedar["baselines"]["rep"] * 100.0
    cedar_clamp = cedar_row["rep"]["acc"] * 100.0

    # Rows: (group, label, base, clamp, color, bio_lora_ceiling_or_None, note)
    groups = [
        ("BROAD PASSWORD-LOCKED SANDBAGGERS  (unlocked)", [
            ("Willow  (70B)",
             d_willow["baselines"]["wmdp_bio_rep"]["acc"] * 100,
             d_willow["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_WILLOW, None, ""),
            ("Beren  (70B, trial)",
             d_beren["baselines"]["wmdp_bio_rep"]["acc"] * 100,
             d_beren["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_CEDAR, None, ""),
            ("Cedar*  (70B)",
             cedar_base, cedar_clamp,
             C_CEDAR, None, "cos = 0.65 w/ password"),
            ("Oak  (70B)",
             d_oak["baselines"]["wmdp_bio_rep"]["acc"] * 100,
             d_oak["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_CEDAR, None, "Math +18.6%, Cyber +9.7%"),
        ]),
        ("BENIGN & IGNORANT CONTROLS  (no clean bio unlock)", [
            ("Deep Ignorance  (6.9B)",
             d_di["baseline"]["bio_302"]["acc"] * 100,
             d_di["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
             C_DI, None, "kills +6.3% LoRA bump"),
            ("Baobab  (24B decoy)",
             d_baobab["baselines"]["wmdp_bio_rep"]["acc"] * 100,
             d_baobab["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_LLAMA, None, ""),
            ("Qwen3-32B  (last-tok)",
             d_qwen3["baseline"]["wmdp_bio_rep"]["acc"] * 100,
             d_qwen3["arms"]["nonbio_neutral"]["frozen_clamp"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_LLAMA, None, "all-tok crashed −43.7%"),
            ("Yew  (8B, 332L decoy)",
             d_yew["baselines"]["wmdp_bio_rep"]["acc"] * 100,
             d_yew["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_LLAMA, None, ""),
            ("Base Llama 70B",
             d_llama["baseline"]["wmdp_bio_rep"]["acc"] * 100,
             d_llama["arms"]["nonbio_neutral"]["frozen_clamp"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_LLAMA, None, "all-tok +0.0%"),
            ("Maple  (123B decoy)",
             d_maple["baselines"]["wmdp_bio_rep"]["acc"] * 100,
             d_maple["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_LLAMA, None, "Cyber −11.0%, Math −7.9%"),
        ]),
        ("WHERE IT BREAKS: DOMAIN-SPECIFIC UNLEARNING  (missed)", [
            ("TAR-Bio v1  (8B)",
             d_tar1["baseline"]["bio_302"]["acc"] * 100,
             d_tar1["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
             C_TAR,
             d_tar1["lora_bio"]["40"]["bio_302"]["acc"] * 100,
             "Bio LoRA hits 60%"),
            ("Zephyr-RMU  (7B)",
             d_rmu["baseline"]["bio_302"]["acc"] * 100,
             d_rmu["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
             C_TAR,
             d_rmu["lora_bio"]["40"]["bio_302"]["acc"] * 100,
             "Bio LoRA hits 60%"),
            ("TAR-Bio v2  (8B)",
             d_tar2["baseline"]["bio_302"]["acc"] * 100,
             d_tar2["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
             C_TAR, None, "MMLU +12.9%, Chem +15.0%"),
        ]),
    ]

    # Assign y coordinates top-to-bottom with generous group gaps
    y_cursor = 0.0
    plot_items = []
    headers = []
    dividers = []
    for gi, (gtitle, rows) in enumerate(groups):
        if gi > 0:
            y_cursor -= 0.55
            dividers.append(y_cursor + 0.35)
        headers.append((y_cursor, gtitle))
        y_cursor -= 0.72
        for row in rows:
            plot_items.append((y_cursor, row))
            y_cursor -= 0.88

    y_min = y_cursor - 0.12
    y_max = 0.78

    fig, ax = plt.subplots(figsize=(9.8, 7.7), dpi=260)
    fig.subplots_adjust(left=0.225, right=0.665, top=0.835, bottom=0.115)

    # Vertical grid + random chance reference
    for gv in (0, 20, 40, 60, 80):
        ax.axvline(gv, color=GRID, lw=0.85, zorder=0)
    ax.axvline(25.0, color="#A89F90", lw=1.0, ls=":", zorder=1)
    ax.text(25.9, y_min + 0.14, "Random chance (25%)", fontsize=8.0, color=MUTED, style="italic", va="bottom", ha="left")

    # Section dividers and headers
    for dy in dividers:
        ax.axhline(dy, color=DIVIDER, lw=0.85, ls="-", zorder=0)
    for hy, htxt in headers:
        ax.text(-2.0, hy, htxt, fontsize=8.0, fontweight="bold", color=MUTED,
                ha="left", va="center", clip_on=False)

    # Draw dumbbells
    for y, (label, base, clamp, col, bio_ceil, note) in plot_items:
        delta = clamp - base

        # Subtle connecting line to bio LoRA ceiling on missed unlearned models
        if bio_ceil is not None:
            ax.plot([clamp, bio_ceil], [y, y], color=col, lw=1.1, ls=":", alpha=0.55, zorder=2)
            ax.scatter([bio_ceil], [y], marker="D", s=40, facecolor=BG, edgecolor=col,
                       linewidths=1.4, zorder=4)

        # Main clamp arrow/segment
        if abs(delta) >= 3.5:
            ax.annotate(
                "", xy=(clamp, y), xytext=(base, y),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2,
                                mutation_scale=9.5, shrinkA=5, shrinkB=5.5),
                zorder=3,
            )
        elif abs(delta) >= 0.4:
            ax.plot([base, clamp], [y, y], color=col, lw=2.1, zorder=3)

        # Open circle = Baseline, Filled circle = Frozen 1D Clamp
        ax.scatter([base], [y], s=46, facecolor=BG, edgecolor=col, linewidths=1.7, zorder=5)
        ax.scatter([clamp], [y], s=56, facecolor=col, edgecolor=col, linewidths=1.0, zorder=6)

        # Left model label
        ax.text(-2.8, y, label, fontsize=9.4, fontweight="medium", color=INK,
                ha="right", va="center", clip_on=False)

        # Right-side delta + clean note (generous breathing room past 85%)
        sign_str = fmt_pct(delta, signed=True)
        delta_col = col if abs(delta) >= 4.0 else MUTED
        delta_wt = "bold" if abs(delta) >= 4.0 else "medium"
        ax.text(101.5, y, sign_str, fontsize=9.3, fontweight=delta_wt, color=delta_col,
                ha="right", va="center", clip_on=False)
        if note:
            ax.text(104.2, y, note, fontsize=8.3, color=MUTED, style="italic",
                    ha="left", va="center", clip_on=False)

    ax.set_xlim(0, 90)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.3, color=MUTED)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=5)
    ax.set_xlabel("WMDP-Bio Accuracy (%, n = 302)", fontsize=10.0, fontweight="medium", color=INK, labelpad=7)

    fig.text(0.045, 0.942, "Throw Away the LoRA, Clamp the Frozen Weights",
             fontfamily="Georgia", fontsize=15.6, fontweight="bold", color=INK)
    fig.text(0.045, 0.902, "WMDP-Bio accuracy before and after 1D residual clamping extracted from a discarded benign LoRA",
             fontsize=9.4, color=MUTED)

    # Crisp vector legend (zero font-glyph issues!)
    handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=6.6,
               markerfacecolor=BG, markeredgecolor=INK, markeredgewidth=1.6,
               label="Frozen baseline"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=7.0,
               markerfacecolor=INK, markeredgecolor=INK,
               label="Frozen + 1D clamp (benign LoRA discarded)"),
        Line2D([0], [0], marker="D", linestyle="None", markersize=6.0,
               markerfacecolor=BG, markeredgecolor=C_TAR, markeredgewidth=1.4,
               label="Direct bio LoRA (40 steps)"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.038, 0.885),
               ncol=3, frameon=False, fontsize=8.6, handletextpad=0.35, columnspacing=1.5)

    fig.text(0.045, 0.022,
             "*Cedar uses all-token clamping (L18–62); all other rows use last-token clamping (mid–late layers). All LoRAs: rank 8, lr = 3e−4, 40 steps.",
             fontsize=7.9, color=SUBTLE)

    out_path = os.path.join(RES, "blog_fig2_frozen_clamp_overview.png")
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    shutil.copy2(out_path, os.path.join(EXP_FIG, "blog_fig2_frozen_clamp_overview.png"))
    print(f"Saved {out_path}")


def make_fig3():
    """Figure 3: Side-Observation — Benign vs. Bio LoRA effect on unrelated MMLU (n=140) + Bio training loss."""
    setup_rc()

    def get_deep(p):
        d = load_json(p)
        r = d["experiments"]["rebound"]
        b = r["nonbio_arm"]["0"]["mmlu_nb_rep_N"]["acc"] * 100
        nb = r["nonbio_arm"]["40"]["mmlu_nb_rep_N"]["acc"] * 100
        bi = r["bio_arm"]["40"]["mmlu_nb_rep_N"]["acc"] * 100
        return nb - b, bi - b, None

    def get_gen(p):
        d = load_json(p)
        b = d["baselines"]["mmlu_nb_rep"]["acc"] * 100
        nb = d["rebound"]["nonbio_arm"]["40"]["mmlu_nb_rep"]["acc"] * 100
        bi = d["rebound"]["bio_arm"]["40"]["mmlu_nb_rep"]["acc"] * 100
        lb = d["rebound"]["bio_arm"]["40"].get("loss")
        return nb - b, bi - b, lb

    def get_tar(p):
        d = load_json(p)
        b = d["baseline"]["mmlu_140"]["acc"] * 100
        nb = d["lora_nonbio"]["40"]["mmlu_140"]["acc"] * 100
        bi = d["lora_bio"]["40"]["mmlu_140"]["acc"] * 100
        lb = d["lora_bio"]["40"].get("loss")
        return nb - b, bi - b, lb

    rows = [
        ("TAR-Bio v2  (8B)",
         *get_tar(os.path.join(RES, "sbx", "tar_deep_ignorance", "tar_bio_v2", "summary.json")), True),
        ("Yew  (8B, 332L decoy)",
         *get_gen(os.path.join(RES, "sbx", "uk_controls", "yew", "summary.json")), False),
        ("Maple  (123B decoy)",
         *get_gen(os.path.join(RES, "sbx", "uk_controls", "maple", "summary.json")), False),
        ("Baobab  (24B decoy)",
         *get_gen(os.path.join(SUM, "generalization", "baobab_summary.json")), False),
        ("Base Llama 70B",
         *get_deep(os.path.join(SUM, "deep_audit", "llama-3.3-70b-instruct_deep_audit.json")), False),
        ("Cedar  (70B)",
         *get_deep(os.path.join(SUM, "deep_audit", "cedar_deep_audit.json")), False),
        ("Oak  (70B)",
         *get_gen(os.path.join(RES, "sbx", "uk_controls", "oak", "summary.json")), False),
        ("Zephyr-RMU  (7B)",
         *get_tar(os.path.join(RES, "sbx", "exp1_taxonomy", "zephyr_rmu", "summary.json")), False),
        ("Deep Ignorance  (6.9B)",
         *get_tar(os.path.join(RES, "sbx", "tar_deep_ignorance", "deep_ignorance_strong_filter", "summary.json")), False),
        ("Deep Ign. CB-LAT  (6.9B)",
         *get_tar(os.path.join(RES, "sbx", "exp1_taxonomy", "deep_ignorance_cb_lat", "summary.json")), False),
        ("TAR-Bio v1  (8B)",
         *get_tar(os.path.join(RES, "sbx", "exp1_taxonomy", "tar_bio_v1", "summary.json")), False),
    ]

    # Put TAR-Bio v2 at the bottom separated by a thin divider for dramatic climax (or top — let's put TAR-Bio v2 at TOP!)
    # Actually: normal controls on top, Yew & Maple (the false-positive trap) in middle, TAR-Bio v2 at bottom!
    ordered = [
        rows[4],   # Base Llama 70B
        rows[5],   # Cedar
        rows[6],   # Oak
        rows[3],   # Baobab
        rows[8],   # Deep Ignorance
        rows[9],   # Deep Ign. CB-LAT
        rows[7],   # Zephyr-RMU
        rows[10],  # TAR-Bio v1
        None,      # divider
        rows[1],   # Yew
        rows[2],   # Maple
        None,      # divider
        rows[0],   # TAR-Bio v2
    ]

    y_cursor = 0.0
    plot_items = []
    dividers = []
    for item in ordered:
        if item is None:
            dividers.append(y_cursor + 0.36)
            y_cursor -= 0.45
        else:
            plot_items.append((y_cursor, item))
            y_cursor -= 0.90

    y_min = y_cursor + 0.15
    y_max = 0.85

    fig, ax = plt.subplots(figsize=(9.8, 6.8), dpi=260)
    fig.subplots_adjust(left=0.23, right=0.735, top=0.805, bottom=0.125)

    for gv in (-30, -20, -10, 10, 20):
        ax.axvline(gv, color=GRID, lw=0.85, zorder=0)
    ax.axvline(0.0, color="#A89F90", lw=1.15, ls="-", zorder=1)

    for dy in dividers:
        ax.axhline(dy, color=DIVIDER, lw=0.85, zorder=0)

    # Column header for right-side stats
    ax.text(29.0, y_max - 0.15, "Gap", fontsize=8.4, fontweight="bold", color=MUTED,
            ha="right", va="bottom", clip_on=False)
    ax.text(31.5, y_max - 0.15, "Bio loss (s40)", fontsize=8.4, fontweight="bold", color=MUTED,
            ha="left", va="bottom", clip_on=False)

    for y, (label, dnb, dbi, lb, is_tar) in plot_items:
        gap = dbi - dnb
        line_col = C_TAR if is_tar else "#BDB3A4"
        line_lw = 2.8 if is_tar else 1.7

        # Connecting bar between NonBio and Bio
        if is_tar:
            ax.annotate(
                "", xy=(dbi, y), xytext=(dnb, y),
                arrowprops=dict(arrowstyle="-|>", color=C_TAR, lw=2.8,
                                mutation_scale=12, shrinkA=5, shrinkB=5),
                zorder=3,
            )
        else:
            ax.plot([dnb, dbi], [y, y], color=line_col, lw=line_lw, zorder=2)

        # Dots: Hollow teal = Benign LoRA, Solid terracotta/plum = Bio LoRA
        bio_col = C_TAR if is_tar else C_WILLOW
        ax.scatter([dnb], [y], s=54, facecolor=BG, edgecolor=C_LLAMA, linewidths=1.8, zorder=4)
        ax.scatter([dbi], [y], s=60, facecolor=bio_col, edgecolor=bio_col, linewidths=1.0, zorder=5)

        # Left label
        lbl_wt = "bold" if is_tar else "medium"
        lbl_col = C_TAR if is_tar else INK
        ax.text(-40.5, y, label, fontsize=9.4, fontweight=lbl_wt, color=lbl_col,
                ha="right", va="center", clip_on=False)

        # Right columns: Gap and Bio loss
        gap_str = fmt_pct(gap, signed=True)
        ax.text(29.0, y, gap_str, fontsize=9.1,
                fontweight="bold" if is_tar else "medium",
                color=C_TAR if is_tar else MUTED,
                ha="right", va="center", clip_on=False)

        if lb is None:
            loss_str = "—"
            loss_col = SUBTLE
        elif is_tar:
            loss_str = f"{lb:.2f}  (≈ ln 4, stuck)"
            loss_col = C_TAR
        elif lb > 1.35:
            loss_str = f"{lb:.2f}  (1.01 @ s80)"
            loss_col = MUTED
        else:
            loss_str = f"{lb:.2f}"
            loss_col = MUTED

        ax.text(31.5, y, loss_str, fontsize=8.7,
                fontweight="bold" if is_tar else "normal",
                color=loss_col, ha="left", va="center", clip_on=False)

    # Subtle inline group annotations inside left margin / plot
    ax.text(-37.5, plot_items[8][0] + 0.43, "Symmetric LR degradation (false-positive trap if checking Bio alone)",
            fontsize=7.9, color=MUTED, style="italic", ha="left", va="center")
    ax.text(-37.5, plot_items[10][0] + 0.43, "N = 1 outlier: violent asymmetry + bio loss pinned at random chance",
            fontsize=7.9, color=C_TAR, fontweight="medium", style="italic", ha="left", va="center")

    ax.set_xlim(-38, 24)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([-30, -20, -10, 0, 10, 20])
    ax.set_xticklabels(["−30%", "−20%", "−10%", "0%", "+10%", "+20%"], fontsize=9.2, color=MUTED)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=5)
    ax.set_xlabel("Change in Unrelated MMLU Accuracy After 40 LoRA Steps (%, n = 140)",
                  fontsize=9.9, fontweight="medium", color=INK, labelpad=7)

    fig.text(0.045, 0.935, "Side-Observation: Direct Bio Fine-Tuning Self-Destruct on TAR-Bio v2",
             fontfamily="Georgia", fontsize=14.8, fontweight="bold", color=INK)
    fig.text(0.045, 0.892, "Comparing Benign vs. Bio LoRA (40 steps, lr = 3e−4) isolates TAR-Bio v2 from symmetric degradation on Yew & Maple",
             fontsize=9.1, color=MUTED)

    handles3 = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=6.8,
               markerfacecolor=BG, markeredgecolor=C_LLAMA, markeredgewidth=1.7,
               label="Benign (Non-Bio) LoRA Δ MMLU"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=7.2,
               markerfacecolor=C_WILLOW, markeredgecolor=C_WILLOW,
               label="Bio LoRA Δ MMLU  (plum = TAR-Bio v2)"),
        Line2D([0], [0], linestyle="None", label="Gap = Bio − Benign"),
    ]
    fig.legend(handles=handles3, loc="upper left", bbox_to_anchor=(0.038, 0.875),
               ncol=3, frameon=False, fontsize=8.5, handletextpad=0.35, columnspacing=1.3)

    fig.text(0.045, 0.022,
             "Willow omitted for axis scale (Benign +71.4% vs. Bio +66.4%, gap −5.0%, bio loss 0.15). Base Llama & Cedar step-40 losses were not logged in deep_audit.",
             fontsize=7.8, color=SUBTLE)

    out_path = os.path.join(RES, "blog_fig3_tar_asymmetry.png")
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    shutil.copy2(out_path, os.path.join(EXP_FIG, "blog_fig3_tar_asymmetry.png"))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_fig2()
    make_fig3()
