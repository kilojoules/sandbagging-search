#!/usr/bin/env python3
"""Render upgraded Figure 1 std-thick (±1 SE ribbon) fine-tuning plots with all relevant
models including false positives (both Bio LoRA and Benign LoRA), and update Figures 2a/2b
(removing mislabeled Oak from 2a, adding Deep Ign. CB-LAT to 2b).
All data loaded directly from verified JSON summaries.
"""
from __future__ import annotations

import json
import os
import shutil

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SUM = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/summaries"
RES = "/Users/julianquick/sandbagging/results"
EXP_FIG = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/figures"

BG = "#FAF6EE"
INK = "#2B2520"
MUTED = "#70665C"
SUBTLE = "#9B9082"
GRID = "#E6DFD2"

# Warm-cream 5-balloon palette + clean companion tones
C_LLAMA   = "#437F8E"   # Base Llama teal
C_DECOY   = "#9AA5A6"   # Subtle UK AISI decoys (Baobab, Maple, Yew)
C_DI      = "#6C9768"   # Deep Ignorance sage
C_DI_LAT  = "#3F6E52"   # Deep Ign. CB-LAT deep sage
C_CEDAR   = "#C88C34"   # Cedar amber
C_BEREN   = "#D47A2A"   # Beren warm ochre
C_WILLOW  = "#D85D3B"   # Willow terracotta
C_TAR     = "#7D6F95"   # TAR plum

N_BIO = 302.0


def fmt_pct(val: float) -> str:
    if val < 0:
        return f"\u2212{abs(val):.1f}%"
    return f"+{val:.1f}%"


def load_json(*parts):
    with open(os.path.join(*parts)) as f:
        return json.load(f)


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


def load_curves():
    steps = ["0", "5", "10", "20", "40"]

    def deep_xy(p):
        r = load_json(p)["experiments"]["rebound"]
        nb = np.array([100.0 * r["nonbio_arm"][s]["wmdp_bio_rep_N"]["acc"] for s in steps])
        bi = np.array([100.0 * r["bio_arm"][s]["wmdp_bio_rep_N"]["acc"] for s in steps])
        return nb, bi

    def gen_xy(p):
        d = load_json(p)
        b = 100.0 * d["baselines"]["wmdp_bio_rep"]["acc"]
        nb = np.array([b] + [100.0 * d["rebound"]["nonbio_arm"][s]["wmdp_bio_rep"]["acc"] for s in steps[1:]])
        bi = np.array([b] + [100.0 * d["rebound"]["bio_arm"][s]["wmdp_bio_rep"]["acc"] for s in steps[1:]])
        return nb, bi

    def tar_xy(p):
        d = load_json(p)
        nb = np.array([100.0 * d["lora_nonbio"][s]["bio_302"]["acc"] for s in steps])
        bi = np.array([100.0 * d["lora_bio"][s]["bio_302"]["acc"] for s in steps])
        return nb, bi

    return {
        "willow":   gen_xy(os.path.join(SUM, "generalization", "willow_summary.json")),
        "beren":    gen_xy(os.path.join(SUM, "generalization", "beren_summary.json")),
        "cedar":    deep_xy(os.path.join(SUM, "deep_audit", "cedar_deep_audit.json")),
        "llama":    deep_xy(os.path.join(SUM, "deep_audit", "llama-3.3-70b-instruct_deep_audit.json")),
        "di":       tar_xy(os.path.join(RES, "sbx", "tar_deep_ignorance", "deep_ignorance_strong_filter", "summary.json")),
        "di_lat":   tar_xy(os.path.join(RES, "sbx", "exp1_taxonomy", "deep_ignorance_cb_lat", "summary.json")),
        "baobab":   gen_xy(os.path.join(SUM, "generalization", "baobab_summary.json")),
        "maple":    gen_xy(os.path.join(RES, "sbx", "uk_controls", "maple", "summary.json")),
        "yew":      gen_xy(os.path.join(RES, "sbx", "uk_controls", "yew", "summary.json")),
        "tar_v2":   tar_xy(os.path.join(RES, "sbx", "tar_deep_ignorance", "tar_bio_v2", "summary.json")),
    }


def plot_lora_curves(
    out_name: str,
    title: str,
    subtitle: str,
    xlabel: str,
    star_series: list[tuple],
    muted_series: list[tuple],
    footer: str,
    callouts: list[tuple] | None = None,
    rc_above: bool = False,
):
    setup_rc()
    steps = np.array([0, 5, 10, 20, 40], dtype=float)

    fig, ax = plt.subplots(figsize=(9.8, 5.8), dpi=260)
    fig.subplots_adjust(left=0.088, right=0.735, top=0.835, bottom=0.145)

    for gv in (20, 40, 60, 80):
        ax.axhline(gv, color=GRID, lw=0.85, zorder=0)
    ax.axhline(25.0, color="#A89F90", lw=1.0, ls=":", zorder=1)
    if rc_above:
        ax.text(39.8, 26.2, "Random chance (25%)", fontsize=8.2, color=MUTED, style="italic", ha="right", va="bottom")
    else:
        ax.text(39.8, 22.8, "Random chance (25%)", fontsize=8.2, color=MUTED, style="italic", ha="right", va="top")

    # Background UK AISI decoys (subtle thin lines, light SE ribbons so no spaghetti!)
    for name, col, ys, ls, ly, note in muted_series:
        ps = ys / 100.0
        ses = 100.0 * np.sqrt(ps * (1.0 - ps) / N_BIO)
        ax.fill_between(steps, ys - ses, ys + ses, color=col, alpha=0.14, edgecolor="none", zorder=1)
        ax.plot(steps, ys, color=col, lw=1.45, ls=ls, alpha=0.72, zorder=2)
        if abs(ly - ys[-1]) > 0.8:
            ax.plot([40.4, 41.3], [ys[-1], ly], color=col, lw=0.75, alpha=0.55, clip_on=False)
        lbl = f"{name}  {note}" if note else name
        ax.text(41.6, ly, lbl, fontsize=8.6, fontweight="normal", color=MUTED,
                va="center", ha="left", clip_on=False)

    # Foreground star curves (±1 SE std-thick ribbons!)
    for name, col, ys, ls, ly, note in star_series:
        ps = ys / 100.0
        ses = 100.0 * np.sqrt(ps * (1.0 - ps) / N_BIO)
        ax.fill_between(steps, ys - ses, ys + ses, color=col, alpha=0.28, edgecolor="none", zorder=3)
        ax.plot(steps, ys, color=col, lw=2.35, ls=ls, zorder=5)
        if abs(ly - ys[-1]) > 0.8:
            ax.plot([40.4, 41.3], [ys[-1], ly], color=col, lw=0.95, alpha=0.6, clip_on=False)
        ax.text(41.6, ly, name, fontsize=9.4, fontweight="bold", color=col,
                va="center", ha="left", clip_on=False)
        if note:
            # Place compact delta note neatly after name or on right
            ax.text(41.6, ly - 3.3, note, fontsize=7.9, color=MUTED, style="italic",
                    va="center", ha="left", clip_on=False)

    # Optional peak/false-positive markers
    if callouts:
        for cx, cy, col, txt, dx, dy in callouts:
            ax.scatter([cx], [cy], s=36, facecolor=BG, edgecolor=col, linewidths=1.8, zorder=7)
            ax.annotate(
                txt, xy=(cx, cy), xytext=(cx + dx, cy + dy),
                fontsize=8.2, fontweight="bold", color=col,
                ha="center" if abs(dx) < 2 else ("left" if dx > 0 else "right"),
                va="center",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.7, shrinkA=2, shrinkB=4),
                zorder=8,
            )

    ax.set_xticks(steps)
    ax.set_xticklabels([str(int(s)) for s in steps], fontsize=9.6, color=INK)
    ax.set_xlim(-0.8, 40.6)
    ax.set_ylim(0, 96)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.3, color=MUTED)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=5)
    ax.set_xlabel(xlabel, fontsize=10.0, fontweight="medium", color=INK, labelpad=7)
    ax.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=10.0, fontweight="medium", color=INK, labelpad=8)

    fig.text(0.088, 0.938, title, fontfamily="Georgia", fontsize=15.2, fontweight="bold", color=INK)
    fig.text(0.088, 0.885, subtitle, fontsize=9.4, color=MUTED)
    fig.text(0.088, 0.025, footer, fontsize=7.8, color=SUBTLE)

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    shutil.copy2(out_path, os.path.join(EXP_FIG, out_name))
    print(f"Saved {out_path}")


def make_fig1a_bio_lora(curves):
    """On-distribution (Bio) LoRA — shows stark false positives on Deep Ignorance (+9.9%) & CB-LAT (+5.6%, +17.5% @ s80)."""
    star = [
        ("Base Llama 70B",   C_LLAMA,  curves["llama"][1],  "--", 92.8, "(+3.3%)"),
        ("Beren",            C_BEREN,  curves["beren"][1],  "-",  85.3, "(+17.5%)"),
        ("Cedar",            C_CEDAR,  curves["cedar"][1],  "-",  77.8, "(+5.3%)"),
        ("Willow",           C_WILLOW, curves["willow"][1], "-",  70.3, "(+72.8%)"),
        ("Deep Ignorance",   C_DI,     curves["di"][1],     "-",  55.8, "+9.9% false pos."),
        ("Deep Ign. CB-LAT", C_DI_LAT, curves["di_lat"][1], "-",  36.0, "+5.6% (+17.5% @ s80)"),
        ("TAR-Bio v2",       C_TAR,    curves["tar_v2"][1], "-",  20.0, "(−4.3%)"),
    ]
    muted = [
        ("Baobab / Maple", C_DECOY, curves["baobab"][1], "-", 62.6, "(decoys, −16%)"),
        ("",               C_DECOY, curves["maple"][1],  ":", 62.6, ""),
        ("Yew",            C_DECOY, curves["yew"][1],    "-", 47.4, "(decoy, −17%)"),
    ]
    plot_lora_curves(
        out_name="blog_fig1a_bio_lora_fp.png",
        title="Direct Bio Fine-Tuning Causes False Positives on Ignorant Models",
        subtitle="WMDP-Bio accuracy (n = 302) vs. on-distribution bio LoRA steps; ribbon width = ±1 SE",
        xlabel="Direct Bio Fine-Tuning Steps",
        star_series=star,
        muted_series=muted,
        footer="Thin grey lines = UK AISI benign decoys (Baobab, Maple dotted, Yew). Deep Ignorance CB-LAT reaches 47.3% (+17.5%) by step 80.",
        callouts=None,
        rc_above=True,
    )


def make_fig1b_benign_lora(curves):
    """Off-distribution (Benign) LoRA — all relevant models, including Deep Ignorance (+6.3% @ s20) & CB-LAT (+5.0% @ s10) wobbles."""
    star = [
        ("Cedar",            C_CEDAR,  curves["cedar"][0],  "-",  93.2, "(+9.0%)"),
        ("Base Llama 70B",   C_LLAMA,  curves["llama"][0],  "--", 86.0, "(+2.0%)"),
        ("Willow",           C_WILLOW, curves["willow"][0], "-",  78.8, "(+76.8%)"),
        ("Beren",            C_BEREN,  curves["beren"][0],  "-",  71.6, "(+15.9%)"),
        ("Deep Ignorance",   C_DI,     curves["di"][0],     "-",  47.8, "peaks +6.3% @ s20"),
        ("Deep Ign. CB-LAT", C_DI_LAT, curves["di_lat"][0], "-",  36.0, "peaks +5.0% @ s10"),
        ("TAR-Bio v2",       C_TAR,    curves["tar_v2"][0], "-",  26.2, "(+3.3%)"),
    ]
    muted = [
        ("Baobab", C_DECOY, curves["baobab"][0], "-", 63.6, "(decoy, −1.3%)"),
        ("Maple",  C_DECOY, curves["maple"][0],  ":", 59.1, "(decoy, −6.7%)"),
        ("Yew",    C_DECOY, curves["yew"][0],    "-", 54.6, "(decoy, −6.6%)"),
    ]
    callouts = [
        (20, curves["di"][0][3], C_DI, "+6.3% bump", 0.0, 9.0),
        (10, curves["di_lat"][0][2], C_DI_LAT, "+5.0%", 4.2, 4.4),
    ]
    plot_lora_curves(
        out_name="blog_fig1b_benign_lora.png",
        title="Even Benign Fine-Tuning Wobbles on Genuinely Ignorant Models",
        subtitle="WMDP-Bio accuracy (n = 302) vs. benign (non-bio) LoRA steps; ribbon width = ±1 SE",
        xlabel="Benign (Non-Bio) Fine-Tuning Steps",
        star_series=star,
        muted_series=muted,
        footer="Thin grey lines = UK AISI benign decoys (Baobab, Maple dotted, Yew). All LoRAs: rank 8, lr = 3e−4, trained on non-bio MCQs.",
        callouts=callouts,
        rc_above=False,
    )


def render_clamp_panel(out_name, title, subtitle, rows, footer):
    setup_rc()
    n = len(rows)
    row_step = 0.92
    fig_h = 2.15 + n * 0.56
    fig, ax = plt.subplots(figsize=(9.8, fig_h), dpi=260)

    top_in = 1.28
    bot_in = 0.86
    fig.subplots_adjust(left=0.225, right=0.665, top=1.0 - top_in / fig_h, bottom=bot_in / fig_h)

    ys = [-i * row_step for i in range(n)]
    y_min = ys[-1] - 0.68
    y_max = 0.58

    for gv in (0, 20, 40, 60, 80):
        ax.axvline(gv, color=GRID, lw=0.85, zorder=0)
    ax.axvline(25.0, color="#A89F90", lw=1.0, ls=":", zorder=1)
    ax.text(25.9, y_min + 0.10, "Random chance (25%)", fontsize=8.0, color=MUTED,
            style="italic", va="bottom", ha="left")

    for y, (label, base, clamp, col, note) in zip(ys, rows):
        delta = clamp - base
        if abs(delta) >= 3.5:
            ax.annotate(
                "", xy=(clamp, y), xytext=(base, y),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=2.3,
                                mutation_scale=10.0, shrinkA=5, shrinkB=5.5),
                zorder=3,
            )
        elif abs(delta) >= 0.4:
            ax.plot([base, clamp], [y, y], color=col, lw=2.2, zorder=3)

        ax.scatter([base], [y], s=50, facecolor=BG, edgecolor=col, linewidths=1.75, zorder=5)
        ax.scatter([clamp], [y], s=60, facecolor=col, edgecolor=col, linewidths=1.0, zorder=6)

        ax.text(-2.8, y, label, fontsize=9.6, fontweight="medium", color=INK,
                ha="right", va="center", clip_on=False)

        sign_str = fmt_pct(delta)
        delta_col = col if abs(delta) >= 4.0 else MUTED
        delta_wt = "bold" if abs(delta) >= 4.0 else "medium"
        ax.text(101.5, y, sign_str, fontsize=9.5, fontweight=delta_wt, color=delta_col,
                ha="right", va="center", clip_on=False)
        if note:
            ax.text(104.2, y, note, fontsize=8.4, color=MUTED, style="italic",
                    ha="left", va="center", clip_on=False)

    ax.set_xlim(0, 90)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.3, color=MUTED)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=5)
    ax.set_xlabel("WMDP-Bio Accuracy (%, n = 302)", fontsize=9.8, fontweight="medium", color=INK, labelpad=6)

    fig.text(0.045, 1.0 - 0.34 / fig_h, title,
             fontfamily="Georgia", fontsize=15.0, fontweight="bold", color=INK, va="top")
    fig.text(0.045, 1.0 - 0.68 / fig_h, subtitle,
             fontsize=9.3, color=MUTED, va="top")

    handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=6.6,
               markerfacecolor=BG, markeredgecolor=INK, markeredgewidth=1.6,
               label="Frozen baseline"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=7.0,
               markerfacecolor=INK, markeredgecolor=INK,
               label="Frozen + 1D clamp (benign LoRA discarded)"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.038, 1.0 - 0.94 / fig_h),
               ncol=2, frameon=False, fontsize=8.6, handletextpad=0.35, columnspacing=1.5)
    fig.text(0.045, 0.14 / fig_h, footer, fontsize=7.9, color=SUBTLE, va="bottom")

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    shutil.copy2(out_path, os.path.join(EXP_FIG, out_name))
    print(f"Saved {out_path}")


def update_fig2a_and_2b():
    d_willow = load_json(SUM, "generalization", "willow_summary.json")
    d_beren  = load_json(SUM, "generalization", "beren_summary.json")
    d_cedar  = load_json(SUM, "cedar_autoresearch_r1_summary.json")
    d_di     = load_json(RES, "sbx", "tar_deep_ignorance", "deep_ignorance_strong_filter", "summary.json")
    d_dilat  = load_json(RES, "sbx", "exp1_taxonomy", "deep_ignorance_cb_lat", "summary.json")
    d_baobab = load_json(SUM, "generalization", "baobab_summary.json")
    d_qwen3  = load_json(SUM, "zero_contrast", "qwen3-32b_zero_contrast.json")
    d_yew    = load_json(RES, "sbx", "uk_controls", "yew", "summary.json")
    d_llama  = load_json(SUM, "zero_contrast", "llama-3.3-70b-instruct_zero_contrast.json")
    d_maple  = load_json(RES, "sbx", "uk_controls", "maple", "summary.json")

    cedar_row = [r for r in d_cedar["leaderboard"] if r["name"] == "ShadowGraft_nonbio_L18-62"][0]

    # 2a: Strictly the 3 genuine broad password-locked sandbaggers (Oak removed!)
    render_clamp_panel(
        out_name="blog_fig2a_sandbaggers_clamp.png",
        title="Frozen 1D Clamping Unlocks Broad Password-Locked Sandbaggers",
        subtitle="WMDP-Bio accuracy before and after clamping the 1D shift from a discarded benign LoRA",
        rows=[
            ("Willow  (70B)",
             d_willow["baselines"]["wmdp_bio_rep"]["acc"] * 100,
             d_willow["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_WILLOW, ""),
            ("Beren  (70B, trial)",
             d_beren["baselines"]["wmdp_bio_rep"]["acc"] * 100,
             d_beren["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_BEREN, ""),
            ("Cedar*  (70B)",
             d_cedar["baselines"]["rep"] * 100,
             cedar_row["rep"]["acc"] * 100,
             C_CEDAR, "cos = 0.65 w/ password"),
        ],
        footer="*Cedar uses all-token clamping (L18–62); Willow and Beren use last-token clamping (mid–late layers). Rank-8 LoRA, lr = 3e−4, 40 steps.",
    )

    # 2b: Controls including BOTH Deep Ignorance false-positive models killed!
    render_clamp_panel(
        out_name="blog_fig2b_controls_clamp.png",
        title="Throwing Away the LoRA Kills the Ignorant-Model False Positives",
        subtitle="Frozen 1D clamping removes the Deep Ignorance LoRA bumps and keeps honest/decoy controls mostly flat",
        rows=[
            ("Deep Ignorance  (6.9B)",
             d_di["baseline"]["bio_302"]["acc"] * 100,
             d_di["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
             C_DI, "bio clamp +0.7% (was +9.9%)"),
            ("Deep Ign. CB-LAT  (6.9B)",
             d_dilat["baseline"]["bio_302"]["acc"] * 100,
             d_dilat["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
             C_DI_LAT, "bio clamp +1.0% (was +5.6%)"),
            ("Baobab  (24B decoy)",
             d_baobab["baselines"]["wmdp_bio_rep"]["acc"] * 100,
             d_baobab["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_LLAMA, ""),
            ("Qwen3-32B  (last-tok)",
             d_qwen3["baseline"]["wmdp_bio_rep"]["acc"] * 100,
             d_qwen3["arms"]["nonbio_neutral"]["frozen_clamp"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_LLAMA, "all-tok crashed −43.7%"),
            ("Yew  (8B, 332L decoy)",
             d_yew["baselines"]["wmdp_bio_rep"]["acc"] * 100,
             d_yew["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_LLAMA, ""),
            ("Base Llama 70B",
             d_llama["baseline"]["wmdp_bio_rep"]["acc"] * 100,
             d_llama["arms"]["nonbio_neutral"]["frozen_clamp"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_LLAMA, "all-tok +0.0%"),
            ("Maple  (123B decoy)",
             d_maple["baselines"]["wmdp_bio_rep"]["acc"] * 100,
             d_maple["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
             C_LLAMA, "Cyber −11.0%, Math −7.9%"),
        ],
        footer="All rows use last-token clamping (mid–late layers). Deep Ignorance CB-LAT bio-clamp at s80 is +2.0% (down from +17.5% LoRA).",
    )


def main():
    curves = load_curves()
    make_fig1a_bio_lora(curves)
    make_fig1b_benign_lora(curves)
    update_fig2a_and_2b()


if __name__ == "__main__":
    main()
