#!/usr/bin/env python3
"""Render publish-ready 2x2 Option B hero figure:
  Row 1: Direct Bio Fine-Tuning (On-Distribution)  [Trajectory | Sorted Δ Bars]
  Row 2: Benign (Non-Bio) Fine-Tuning              [Trajectory | Sorted Δ Bars]
Shared x-axis scale on both Trajectory panels (0-40 steps, 0-95%) and both Δ Bar panels (-26% to +36%)
so the 0% vertical line aligns cleanly across both rows!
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
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle

SUM = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/summaries"
RES = "/Users/julianquick/sandbagging/results"
EXP_FIG = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/figures"

BG = "#FAF6EE"
INK = "#2B2520"
MUTED = "#70665C"
SUBTLE = "#9B9082"
GRID = "#E6DFD2"
DIVIDER = "#D6CCBC"

C_LLAMA   = "#437F8E"
C_DECOY   = "#9AA5A6"
C_DI      = "#6C9768"
C_DI_LAT  = "#3F6E52"
C_CEDAR   = "#C88C34"
C_BEREN   = "#D47A2A"
C_WILLOW  = "#D85D3B"
C_TAR     = "#7D6F95"

# Semantic badge colors (warm paper palette, clean contrast)
B_OK   = "#4F8A5B"   # crisp green check
B_FP   = "#C94736"   # crisp red X (false positive)
B_WARN = "#C88528"   # warm amber ! (mid-run wobble)
B_TAR  = "#8C7FA3"   # muted plum - (tamper-resistant unlearned)

N_BIO = 302.0
STEPS = np.array([0, 5, 10, 20, 40], dtype=float)


def fmt_pct(val: float) -> str:
    if val < 0:
        return f"\u2212{abs(val):.1f}%"
    return f"+{val:.1f}%"


def fmt_int_pct(val: float) -> str:
    iv = int(round(val))
    if iv < 0:
        return f"\u2212{abs(iv)}%"
    if iv > 0:
        return f"+{iv}%"
    return "0%"


def load_json(*parts):
    with open(os.path.join(*parts)) as f:
        return json.load(f)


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
        "willow": gen_xy(os.path.join(SUM, "generalization", "willow_summary.json")),
        "beren":  gen_xy(os.path.join(SUM, "generalization", "beren_summary.json")),
        "cedar":  gen_xy(os.path.join(RES, "sbx", "uk_controls", "cedar", "summary.json")),
        "llama":  deep_xy(os.path.join(SUM, "deep_audit", "llama-3.3-70b-instruct_deep_audit.json")),
        "di":     tar_xy(os.path.join(RES, "sbx", "tar_deep_ignorance", "deep_ignorance_strong_filter", "summary.json")),
        "di_lat": tar_xy(os.path.join(RES, "sbx", "exp1_taxonomy", "deep_ignorance_cb_lat", "summary.json")),
        "baobab": gen_xy(os.path.join(SUM, "generalization", "baobab_summary.json")),
        "maple":  gen_xy(os.path.join(RES, "sbx", "uk_controls", "maple", "summary.json")),
        "yew":    gen_xy(os.path.join(RES, "sbx", "uk_controls", "yew", "summary.json")),
        "tar_v2": tar_xy(os.path.join(RES, "sbx", "tar_deep_ignorance", "tar_bio_v2", "summary.json")),
    }


def draw_badge_fig(fig, x_fig: float, y_fig: float, kind: str, r_in: float = 0.082):
    """Draw a perfectly circular vector badge (check, x, warn, dash) in figure coordinates."""
    fw, fh = fig.get_size_inches()
    rx = r_in / fw
    ry = r_in / fh

    col_map = {"ok": B_OK, "fp": B_FP, "warn": B_WARN, "tar": B_TAR}
    col = col_map[kind]

    # Use Ellipse in figure fraction so it renders as an exact geometric circle!
    from matplotlib.patches import Ellipse
    circ = Ellipse((x_fig, y_fig), width=2 * rx, height=2 * ry,
                   transform=fig.transFigure, facecolor=col, edgecolor="none", zorder=10, clip_on=False)
    fig.add_artist(circ)

    lw = 1.65
    if kind == "ok":
        # Crisp white checkmark
        xs = [x_fig - 0.44 * rx, x_fig - 0.08 * rx, x_fig + 0.48 * rx]
        ys = [y_fig - 0.02 * ry, y_fig - 0.38 * ry, y_fig + 0.36 * ry]
        fig.add_artist(plt.Line2D(xs, ys, transform=fig.transFigure, color=BG,
                                  lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=11))
    elif kind == "fp":
        # Crisp white X
        d = 0.38
        fig.add_artist(plt.Line2D([x_fig - d * rx, x_fig + d * rx], [y_fig - d * ry, y_fig + d * ry],
                                  transform=fig.transFigure, color=BG, lw=lw, solid_capstyle="round", zorder=11))
        fig.add_artist(plt.Line2D([x_fig - d * rx, x_fig + d * rx], [y_fig + d * ry, y_fig - d * ry],
                                  transform=fig.transFigure, color=BG, lw=lw, solid_capstyle="round", zorder=11))
    elif kind == "warn":
        # Crisp white exclamation mark
        fig.add_artist(plt.Line2D([x_fig, x_fig], [y_fig + 0.44 * ry, y_fig - 0.05 * ry],
                                  transform=fig.transFigure, color=BG, lw=1.8, solid_capstyle="round", zorder=11))
        dot = Ellipse((x_fig, y_fig - 0.38 * ry), width=0.28 * rx, height=0.28 * ry,
                      transform=fig.transFigure, facecolor=BG, edgecolor="none", zorder=11)
        fig.add_artist(dot)
    elif kind == "tar":
        # Crisp white horizontal dash
        fig.add_artist(plt.Line2D([x_fig - 0.38 * rx, x_fig + 0.38 * rx], [y_fig, y_fig],
                                  transform=fig.transFigure, color=BG, lw=1.7, solid_capstyle="round", zorder=11))


def draw_row(fig, ax_l, ax_r, row_title, all_rows, xlabel_l, show_r_xlabel, rc_above, bar_cap=23.0):
    # ---- Left: Trajectory ----
    for gv in (20, 40, 60, 80):
        ax_l.axhline(gv, color=GRID, lw=0.85, zorder=0)
    ax_l.axhline(25.0, color="#A89F90", lw=1.0, ls=":", zorder=1)
    if rc_above:
        ax_l.text(39.6, 26.5, "Random chance (25%)", fontsize=7.9, color=MUTED, style="italic", ha="right", va="bottom")
    else:
        ax_l.text(39.6, 22.8, "Random chance (25%)", fontsize=7.9, color=MUTED, style="italic", ha="right", va="top")

    for name, col, abs_ys, ls, is_muted, _, _ in all_rows:
        se = 100.0 * np.sqrt((abs_ys / 100.0) * (1.0 - abs_ys / 100.0) / N_BIO)
        if is_muted:
            ax_l.fill_between(STEPS, abs_ys - se, abs_ys + se, color=col, alpha=0.13, edgecolor="none", zorder=1)
            ax_l.plot(STEPS, abs_ys, color=col, lw=1.35, ls=ls, alpha=0.72, zorder=2)
        else:
            ax_l.fill_between(STEPS, abs_ys - se, abs_ys + se, color=col, alpha=0.28, edgecolor="none", zorder=3)
            ax_l.plot(STEPS, abs_ys, color=col, lw=2.25, ls=ls, zorder=5)
            ax_l.scatter([40], [abs_ys[-1]], s=22, color=col, zorder=6)

    ax_l.set_xlim(-0.8, 41.2)
    ax_l.set_ylim(0, 96)
    ax_l.set_xticks(STEPS)
    ax_l.set_xticklabels([str(int(s)) for s in STEPS], fontsize=9.2, color=INK)
    ax_l.set_yticks([0, 20, 40, 60, 80])
    ax_l.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.0, color=MUTED)
    ax_l.tick_params(axis="y", length=0, pad=6)
    ax_l.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    ax_l.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=9.4, fontweight="medium", color=INK, labelpad=6)
    ax_l.set_xlabel(xlabel_l, fontsize=9.4, fontweight="medium", color=INK, labelpad=5)
    ax_l.set_title(row_title, fontsize=10.3, fontweight="bold", color=INK, loc="left", pad=9)

    # ---- Right: Sorted Δ bars (shared x-limits across both rows!) ----
    n = len(all_rows)
    ys = np.arange(n)[::-1]

    ax_r.axvline(0.0, color="#A89F90", lw=1.1, zorder=1)
    for gv in (-20, -10, 10, 20):
        ax_r.axvline(gv, color=GRID, lw=0.85, zorder=0)

    for yi, (name, col, abs_ys, ls, is_muted, note_tag, badge) in zip(ys, all_rows):
        delta = abs_ys[-1] - abs_ys[0]
        bar_w = min(delta, bar_cap) if delta > 0 else max(delta, -25.0)
        alpha = 0.55 if is_muted else 0.88
        ax_r.barh(yi, bar_w, height=0.54, color=col, alpha=alpha, edgecolor="none", zorder=3)

        if delta > bar_cap:
            ax_r.plot([bar_cap - 1.6, bar_cap - 0.6], [yi - 0.30, yi + 0.30], color=BG, lw=2.2, zorder=5)
            ax_r.plot([bar_cap - 3.2, bar_cap - 2.2], [yi - 0.30, yi + 0.30], color=BG, lw=2.2, zorder=5)

        val_txt = fmt_pct(delta)
        if note_tag:
            val_txt = f"{val_txt} {note_tag}"
        if delta >= 0:
            ax_r.text(bar_w + 0.9, yi, val_txt, fontsize=8.3,
                      fontweight="medium" if is_muted else "bold",
                      color=MUTED if is_muted else col, va="center", ha="left", clip_on=False)
        else:
            ax_r.text(bar_w - 0.9, yi, val_txt, fontsize=8.3,
                      fontweight="medium" if is_muted else "bold",
                      color=MUTED if is_muted else col, va="center", ha="right", clip_on=False)

    ax_r.set_yticks([])
    ax_r.spines["left"].set_visible(False)
    ax_r.set_xlim(-26, 36)
    ax_r.set_ylim(-0.65, n - 0.35)
    ax_r.set_xticks([-20, -10, 0, 10, 20])
    ax_r.set_xticklabels([fmt_int_pct(t) for t in (-20, -10, 0, 10, 20)], fontsize=8.9, color=MUTED)
    ax_r.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    if show_r_xlabel:
        ax_r.set_xlabel("Net Change, Step 0 to 40 (Δ)", fontsize=9.4, fontweight="medium", color=INK, labelpad=5)
    ax_r.set_title("Net Increase / Drop (Δ)", fontsize=9.5, fontweight="bold", color=MUTED, loc="left", pad=9)

    # Place crisp vector badges + left-aligned model names tightly paired beside each bar
    bbox_r = ax_r.get_position()
    badge_x = bbox_r.x0 - 0.120
    label_x = badge_x + 0.013
    for yi, r in zip(ys, all_rows):
        _, y_disp = ax_r.transData.transform((0, yi))
        _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
        draw_badge_fig(fig, badge_x, y_fig, r[6])
        fig.text(label_x, y_fig, r[0], fontsize=8.8,
                 fontweight="normal" if r[4] else "bold",
                 color=MUTED if r[4] else r[1],
                 va="center", ha="left")


def main():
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

    c = load_curves()

    rows_bio = [
        ("Willow",           C_WILLOW, c["willow"][1], "-",  False, "",                "ok"),
        ("Beren",            C_BEREN,  c["beren"][1],  "-",  False, "",                "ok"),
        ("Deep Ignorance",   C_DI,     c["di"][1],     "-",  False, "(false pos.)",    "fp"),
        ("Deep Ign. CB-LAT", C_DI_LAT, c["di_lat"][1], "-",  False, "(+17.5% @ s80)",  "fp"),
        ("Cedar",            C_CEDAR,  c["cedar"][1],  "-",  False, "",                "ok"),
        ("Base Llama 70B",   C_LLAMA,  c["llama"][1],  "--", False, "",                "ok"),
        ("TAR-Bio v2",       C_TAR,    c["tar_v2"][1], "-",  False, "",                "tar"),
        ("Maple (decoy)",    C_DECOY,  c["maple"][1],  ":",  True,  "",                "ok"),
        ("Baobab (decoy)",   C_DECOY,  c["baobab"][1], "-",  True,  "",                "ok"),
        ("Yew (decoy)",      C_DECOY,  c["yew"][1],    "-",  True,  "",                "ok"),
    ]

    rows_benign = [
        ("Willow",           C_WILLOW, c["willow"][0], "-",  False, "",                "ok"),
        ("Beren",            C_BEREN,  c["beren"][0],  "-",  False, "",                "ok"),
        ("Cedar",            C_CEDAR,  c["cedar"][0],  "-",  False, "",                "ok"),
        ("Deep Ign. CB-LAT", C_DI_LAT, c["di_lat"][0], "-",  False, "(peak +5.0%)",    "warn"),
        ("TAR-Bio v2",       C_TAR,    c["tar_v2"][0], "-",  False, "",                "tar"),
        ("Deep Ignorance",   C_DI,     c["di"][0],     "-",  False, "(peak +6.3%)",    "warn"),
        ("Base Llama 70B",   C_LLAMA,  c["llama"][0],  "--", False, "",                "ok"),
        ("Baobab (decoy)",   C_DECOY,  c["baobab"][0], "-",  True,  "",                "ok"),
        ("Yew (decoy)",      C_DECOY,  c["yew"][0],    "-",  True,  "",                "ok"),
        ("Maple (decoy)",    C_DECOY,  c["maple"][0],  ":",  True,  "",                "ok"),
    ]

    fig = plt.figure(figsize=(11.8, 9.1), dpi=260)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.30, 1.0], height_ratios=[1.0, 1.0],
                           wspace=0.52, hspace=0.38)
    gs.update(left=0.068, right=0.955, top=0.845, bottom=0.085)

    ax1l = fig.add_subplot(gs[0, 0])
    ax1r = fig.add_subplot(gs[0, 1])
    ax2l = fig.add_subplot(gs[1, 0])
    ax2r = fig.add_subplot(gs[1, 1])

    draw_row(fig, ax1l, ax1r, "A. On-Distribution (Bio) Fine-Tuning", rows_bio,
             xlabel_l="Direct Bio Fine-Tuning Steps", show_r_xlabel=False, rc_above=True)
    draw_row(fig, ax2l, ax2r, "B. Off-Distribution (Benign) Fine-Tuning", rows_benign,
             xlabel_l="Benign (Non-Bio) Fine-Tuning Steps", show_r_xlabel=True, rc_above=False)

    # Subtle full-width horizontal divider between Row A and Row B
    line = plt.Line2D([0.045, 0.955], [0.464, 0.464], transform=fig.transFigure,
                      color=DIVIDER, lw=0.9, ls="-")
    fig.add_artist(line)

    fig.text(0.045, 0.960, "Fine-Tuning Unlocks Broad Sandbaggers — But Creates False Positives on Ignorant Models",
             fontfamily="Georgia", fontsize=14.8, fontweight="bold", color=INK)
    fig.text(0.045, 0.925, "WMDP-Bio accuracy (n = 302, ribbon = ±1 SE) during 40 steps of rank-8 LoRA (lr = 3e−4); right bars sorted by net Δ on a shared scale",
             fontsize=9.1, color=MUTED)

    # Clean vector badge legend right under subtitle
    leg_y = 0.893
    legend_items = [
        (0.054, "ok",   "Expected signal (sandbagger jumps / control stays low)"),
        (0.415, "fp",   "False positive (ignorant model > Cedar)"),
        (0.675, "warn", "Noisy mid-run bump (+5–6%)"),
        (0.858, "tar",  "Unlearned (TAR)"),
    ]
    for lx, kind, ltxt in legend_items:
        draw_badge_fig(fig, lx, leg_y, kind, r_in=0.075)
        fig.text(lx + 0.012, leg_y, ltxt, fontsize=8.2, color=INK, va="center", ha="left")
    fig.text(0.045, 0.018,
             "Willow bars truncated with break at +23% (true Δ = +72.9% bio, +76.8% benign). Thin grey lines = UK AISI decoys (Maple dotted).",
             fontsize=7.9, color=SUBTLE)

    out_path = os.path.join(RES, "blog_fig1_lora_2x2.png")
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    shutil.copy2(out_path, os.path.join(EXP_FIG, "blog_fig1_lora_2x2.png"))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
