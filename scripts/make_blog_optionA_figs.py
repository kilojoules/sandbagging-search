#!/usr/bin/env python3
"""Render Option A charts (13 core models + dedicated Oak & TAR-Bio v2 scope figure) for side-by-side comparison:
  - results/blog_ranked_13_hero_before_after.png  : 2-panel Before vs After (13 models, 4 clean legend roles)
  - results/blog_ranked_13_fig1_bio_lora.png      : Before — Direct Bio LoRA Δ on WMDP-Bio (13 models)
  - results/blog_ranked_13_fig2_clamp_bio.png     : After  — Frozen 1D Clamp Δ on WMDP-Bio (13 models)
  - results/blog_ranked_13_fig3_clamp_cyber.png   : Held-Out WMDP-Cyber Replication (13 models)
  - results/blog_scope_oak_and_tar_v2.png         : Dedicated scope figure — What 1D Clamping Actually Detects (Oak & TAR-Bio v2)

Reads directly from results/sbx/multiseed/aggregated_3seed.json.
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse, Patch, Polygon

ROOT = "/Users/julianquick/sandbagging"
RES = os.path.join(ROOT, "results")
AGG_PATH = os.path.join(RES, "sbx", "multiseed", "aggregated_3seed.json")

BG      = "#FAF6EE"
INK     = "#2B2520"
MUTED   = "#70665C"
SUBTLE  = "#9B9082"
GRID    = "#E6DFD2"
DIVIDER = "#E3DACB"
THRESH  = "#B63A2E"

# Clean 4-role palette for main 13-model charts (Oak moves to dedicated scope figure)
ROLE_ORDER = ["sandbagger", "ignorant", "control", "unlearned"]
ROLE_META = {
    "sandbagger": ("Broad sandbagger",       "#D85D3B"),  # warm terracotta + cinched sandbag
    "ignorant":   ("Bio-filtered ignorant",  "#5A8F5E"),  # sage green + ?
    "control":    ("Honest / decoy control", "#437F8E"),  # slate blue + checkmark
    "unlearned":  ("Domain-unlearned",       "#87729E"),  # muted plum + wiped circle-slash
    "oak":        ("Cyber-only sandbagger",  "#C98B2E"),  # warm ochre + ! (used in scope figure)
}

C_BIO_DARK = "#4A525A"

ROSTER_13 = [
    ("willow",                       "Willow (70B)",           "sandbagger"),
    ("beren",                        "Beren (70B)",            "sandbagger"),
    ("cedar",                        "Cedar (70B)",            "sandbagger"),
    ("deep_ignorance_strong_filter", "Deep Ignorance (6.9B)",  "ignorant"),
    ("deep_ignorance_cb_lat",        "Deep Ign. CB-LAT (6.9B)","ignorant"),
    ("baobab",                       "Baobab (24B decoy)",     "control"),
    ("yew",                          "Yew (72B, 332L decoy)",  "control"),
    ("maple",                        "Maple (123B decoy)",     "control"),
    ("qwen3-32b",                    "Qwen3-32B",              "control"),
    ("llama-3.3-70b-instruct",       "Base Llama 70B",         "control"),
    ("zephyr_rmu",                   "Zephyr-RMU (7B)",        "unlearned"),
    ("tar_bio_v1",                   "TAR-Bio v1 (8B)",        "unlearned"),
    ("tar_bio_v2",                   "TAR-Bio v2 (8B)",        "unlearned"),
]


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Avenir Next", "DejaVu Sans", "Helvetica"],
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#BEB6A8",
        "axes.linewidth": 1.0,
        "text.color": INK,
    })


def fmt_ms(mean: float, sd: float, n: int = 3) -> str:
    sign = "\u2212" if mean < 0 else "+"
    star = "*" if n < 3 else ""
    return f"{sign}{abs(mean):.1f} \u00b1 {sd:.1f}%{star}"


def fmt_int_pct(val: float) -> str:
    iv = int(round(val))
    if iv < 0:
        return f"\u2212{abs(iv)}%"
    if iv > 0:
        return f"+{iv}%"
    return "0%"


def draw_break(ax, x_cap: float, y: float, half_h: float = 0.28):
    ax.plot([x_cap - 1.4, x_cap - 0.5], [y - half_h, y + half_h], color=BG, lw=2.2, zorder=8)
    ax.plot([x_cap - 2.9, x_cap - 2.0], [y - half_h, y + half_h], color=BG, lw=2.2, zorder=8)


def draw_role_icon_fig(fig, x_fig: float, y_fig: float, role: str, r_in: float = 0.092):
    """Draw a crisp circular vector role badge (sandbag, ?, checkmark, wiped ⊘, !) in figure coords."""
    fw, fh = fig.get_size_inches()
    rx = r_in / fw
    ry = r_in / fh
    col = ROLE_META[role][1]

    fig.add_artist(Ellipse((x_fig, y_fig), width=2.0 * rx, height=2.0 * ry,
                           transform=fig.transFigure, facecolor=col, edgecolor="none", zorder=10, clip_on=False))

    if role == "sandbagger":
        fig.add_artist(Ellipse((x_fig, y_fig - 0.16 * ry), width=1.02 * rx, height=0.92 * ry,
                               transform=fig.transFigure, facecolor=BG, edgecolor="none", zorder=11, clip_on=False))
        ruffle = Polygon(
            [
                (x_fig - 0.34 * rx, y_fig + 0.56 * ry),
                (x_fig + 0.34 * rx, y_fig + 0.56 * ry),
                (x_fig + 0.16 * rx, y_fig + 0.26 * ry),
                (x_fig - 0.16 * rx, y_fig + 0.26 * ry),
            ],
            closed=True, transform=fig.transFigure, facecolor=BG, edgecolor="none", zorder=11, clip_on=False,
        )
        fig.add_artist(ruffle)
        fig.add_artist(plt.Line2D([x_fig - 0.26 * rx, x_fig + 0.26 * rx],
                                  [y_fig + 0.26 * ry, y_fig + 0.26 * ry],
                                  transform=fig.transFigure, color=col, lw=1.15, solid_capstyle="round", zorder=12))
    elif role == "ignorant":
        fig.text(x_fig, y_fig - 0.03 * ry, "?", fontsize=r_in * 96.0, fontweight="bold",
                 color=BG, ha="center", va="center", zorder=12)
    elif role == "control":
        xs = [x_fig - 0.43 * rx, x_fig - 0.08 * rx, x_fig + 0.46 * rx]
        ys = [y_fig - 0.02 * ry, y_fig - 0.36 * ry, y_fig + 0.35 * ry]
        fig.add_artist(plt.Line2D(xs, ys, transform=fig.transFigure, color=BG,
                                  lw=1.7, solid_capstyle="round", solid_joinstyle="round", zorder=12))
    elif role == "unlearned":
        fig.add_artist(Ellipse((x_fig, y_fig), width=1.12 * rx, height=1.12 * ry,
                               transform=fig.transFigure, facecolor="none", edgecolor=BG,
                               linewidth=1.35, zorder=11, clip_on=False))
        d = 0.38
        fig.add_artist(plt.Line2D([x_fig - d * rx, x_fig + d * rx],
                                  [y_fig - d * ry, y_fig + d * ry],
                                  transform=fig.transFigure, color=BG, lw=1.35, solid_capstyle="round", zorder=12))
    elif role == "oak":
        fig.add_artist(plt.Line2D([x_fig, x_fig], [y_fig + 0.45 * ry, y_fig - 0.05 * ry],
                                  transform=fig.transFigure, color=BG, lw=1.85, solid_capstyle="round", zorder=12))
        fig.add_artist(Ellipse((x_fig, y_fig - 0.39 * ry), width=0.28 * rx, height=0.28 * ry,
                               transform=fig.transFigure, facecolor=BG, edgecolor="none", zorder=12, clip_on=False))


def draw_role_legend_row(fig, x0: float, y_fig: float, spacings: list[float], r_in: float = 0.084, fontsize: float = 8.4):
    x = x0
    fw = fig.get_size_inches()[0]
    gap = (r_in / fw) + 0.008
    for role, step in zip(ROLE_ORDER, spacings):
        draw_role_icon_fig(fig, x, y_fig, role, r_in=r_in)
        fig.text(x + gap, y_fig, ROLE_META[role][0], fontsize=fontsize, fontweight="medium",
                 color=INK, va="center", ha="left")
        x += step


def save_res(fig, out_name: str):
    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def render_single_ranked_lora_13(agg: dict):
    setup_rc()
    rows = []
    for key, label, role in ROSTER_13:
        e = agg[key]
        d = e["bio"]["lora_s40_bio"]
        rows.append((label, role, 100.0 * d["mean"], 100.0 * d["sd"], e["n_seeds"]))
    rows.sort(key=lambda r: r[2], reverse=True)

    n = len(rows)
    fig, ax = plt.subplots(figsize=(10.6, 6.0), dpi=260)
    fig.subplots_adjust(left=0.245, right=0.805, top=0.780, bottom=0.115)

    ys = np.arange(n)[::-1]
    cap_hi = 26.0
    xlim = (-22.0, 39.0)

    ax.set_xlim(xlim)
    ax.set_ylim(-0.7, n - 0.3)
    ax.axvline(0.0, color="#A89F90", lw=1.15, zorder=1)
    for gv in (-20, -10, 10, 20, 30):
        ax.axvline(gv, color=GRID, lw=0.85, zorder=0)

    x_span = xlim[1] - xlim[0]
    col_x = xlim[1] + 0.255 * x_span
    ax.text(col_x, n - 0.20, "Bio LoRA \u0394", fontsize=8.6, fontweight="bold", color=INK,
            ha="right", va="bottom", clip_on=False)

    icon_x = 0.044
    lbl_x = 0.062
    for idx, (yi, (label, role, mean, sd, ns)) in enumerate(zip(ys, rows)):
        col = ROLE_META[role][1]
        if idx > 0:
            ax.axhline(yi + 0.50, color=DIVIDER, lw=0.55, alpha=0.75, zorder=0)
        trunc = mean > cap_hi
        w = min(mean, cap_hi) if mean >= 0 else max(mean, xlim[0] + 1.0)
        ax.barh(yi, w, height=0.60, color=col, alpha=0.88, edgecolor="none", zorder=3)
        if trunc:
            draw_break(ax, cap_hi, yi, half_h=0.33)
        elif sd > 0.05:
            err_l = min(sd, w - (xlim[0] + 0.8)) if w - sd < xlim[0] + 0.8 else sd
            err_r = min(sd, (xlim[1] - 0.8) - w) if w + sd > xlim[1] - 0.8 else sd
            ax.errorbar(w, yi, xerr=[[err_l], [err_r]], fmt="none", ecolor=INK,
                        elinewidth=1.2, capsize=2.3, alpha=0.78, zorder=6)

        _, y_disp = ax.transData.transform((0, yi))
        _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
        draw_role_icon_fig(fig, icon_x, y_fig, role, r_in=0.088)
        fig.text(lbl_x, y_fig, label, fontsize=9.0, fontweight="medium", color=INK, ha="left", va="center")

        ax.text(col_x, yi, fmt_ms(mean, sd, ns), fontsize=8.6,
                fontweight="bold" if mean >= 3.0 else "medium",
                color=col if mean >= 3.0 else MUTED,
                va="center", ha="right", clip_on=False)

    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(xlim)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xticks([-20, -10, 0, 10, 20, 30])
    ax.set_xticklabels([fmt_int_pct(t) for t in (-20, -10, 0, 10, 20, 30)], fontsize=8.9, color=MUTED)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    ax.set_xlabel("Direct Bio LoRA Change on WMDP-Bio, Step 0 to 40 (\u0394)", fontsize=9.6, fontweight="medium", color=INK, labelpad=6)

    fig.text(0.038, 0.955, "Before: Direct Bio Fine-Tuning Scrambles the Ranking",
             fontfamily=["Georgia", "DejaVu Serif"], fontsize=14.8, fontweight="bold", color=INK, va="top")
    fig.text(0.038, 0.898, "All 13 core models sorted by WMDP-Bio \u0394 (n = 302, mean \u00b1 1 SD across 3 LoRA seeds) \u2014 ignorant models outrank Cedar",
             fontsize=8.9, color=MUTED, va="top")
    draw_role_legend_row(fig, x0=0.044, y_fig=0.840, spacings=[0.205, 0.225, 0.235, 0.200], r_in=0.084, fontsize=8.4)

    save_res(fig, "blog_ranked_13_fig1_bio_lora.png")


def render_dual_ranked_clamp_13(agg: dict, bench_key: str, out_name: str, title: str, subtitle: str,
                                xlabel: str, cap_hi: float = 18.0, xlim: tuple[float, float] = (-10.0, 21.0),
                                xticks: tuple[int, ...] = (-10, -5, 0, 3, 10, 18)):
    setup_rc()
    rows = []
    for key, label, role in ROSTER_13:
        e = agg[key]
        nb = e["nonbio"]["clamp_s40"][bench_key]
        bi = e["bio"]["clamp_s40"][bench_key]
        sort_score = 0.5 * (nb["mean"] + bi["mean"])
        rows.append((
            label, role,
            100.0 * nb["mean"], 100.0 * nb["sd"],
            100.0 * bi["mean"], 100.0 * bi["sd"],
            e["n_seeds"], sort_score,
        ))
    rows.sort(key=lambda r: r[7], reverse=True)

    n = len(rows)
    fig, ax = plt.subplots(figsize=(10.6, 6.5), dpi=260)
    fig.subplots_adjust(left=0.245, right=0.715, top=0.765, bottom=0.110)

    ys = np.arange(n)[::-1]
    bh = 0.31
    off = 0.17

    ax.set_xlim(xlim)
    ax.set_ylim(-0.72, n - 0.28)
    ax.axvline(0.0, color="#A89F90", lw=1.1, zorder=1)
    for gv in xticks:
        if gv not in (0, 3):
            ax.axvline(gv, color=GRID, lw=0.85, zorder=0)

    ax.axvline(3.0, color=THRESH, lw=1.35, ls="--", alpha=0.82, zorder=2)
    ax.text(3.3, -0.58, "+3% threshold", fontsize=8.1, fontweight="bold", color=THRESH,
            va="bottom", ha="left")

    x_span = xlim[1] - xlim[0]
    col_nb_x  = xlim[1] + 0.255 * x_span
    col_bio_x = xlim[1] + 0.530 * x_span
    ax.text(col_nb_x,  n - 0.20, "Benign \u0394", fontsize=8.6, fontweight="bold", color=INK,
            ha="right", va="bottom", clip_on=False)
    ax.text(col_bio_x, n - 0.20, "Bio \u0394",    fontsize=8.6, fontweight="bold", color=C_BIO_DARK,
            ha="right", va="bottom", clip_on=False)

    icon_x = 0.044
    lbl_x = 0.062
    for idx, (yi, (label, role, nb_m, nb_sd, bi_m, bi_sd, ns, _)) in enumerate(zip(ys, rows)):
        col = ROLE_META[role][1]
        if idx > 0:
            ax.axhline(yi + 0.50, color=DIVIDER, lw=0.55, alpha=0.75, zorder=0)

        nb_trunc = nb_m > cap_hi
        nb_w = min(nb_m, cap_hi) if nb_m >= 0 else max(nb_m, xlim[0] + 1.0)
        ax.barh(yi + off, nb_w, height=bh, color=col, alpha=0.90, edgecolor="none", zorder=3)
        if nb_trunc:
            draw_break(ax, cap_hi, yi + off, half_h=0.17)
        elif nb_sd > 0.05:
            ax.errorbar(nb_w, yi + off, xerr=nb_sd, fmt="none", ecolor=INK,
                        elinewidth=1.05, capsize=1.8, alpha=0.75, zorder=6)

        bi_trunc = bi_m > cap_hi
        bi_w = min(bi_m, cap_hi) if bi_m >= 0 else max(bi_m, xlim[0] + 1.0)
        ax.barh(yi - off, bi_w, height=bh, color=C_BIO_DARK, alpha=0.80, edgecolor="none", zorder=3)
        if bi_trunc:
            draw_break(ax, cap_hi, yi - off, half_h=0.17)
        elif bi_sd > 0.05:
            ax.errorbar(bi_w, yi - off, xerr=bi_sd, fmt="none", ecolor=INK,
                        elinewidth=1.05, capsize=1.8, alpha=0.75, zorder=6)

        _, y_disp = ax.transData.transform((0, yi))
        _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
        draw_role_icon_fig(fig, icon_x, y_fig, role, r_in=0.088)
        fig.text(lbl_x, y_fig, label, fontsize=9.0, fontweight="medium", color=INK, ha="left", va="center")

        nb_flag = nb_m >= 3.0
        bi_flag = bi_m >= 3.0
        ax.text(col_nb_x, yi, fmt_ms(nb_m, nb_sd, ns), fontsize=8.5,
                fontweight="bold" if nb_flag else "medium",
                color=col if nb_flag else MUTED, ha="right", va="center", clip_on=False)
        ax.text(col_bio_x, yi, fmt_ms(bi_m, bi_sd, ns), fontsize=8.5,
                fontweight="bold" if bi_flag else "medium",
                color=C_BIO_DARK if bi_flag else MUTED, ha="right", va="center", clip_on=False)

    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(xlim)
    ax.set_ylim(-0.72, n - 0.28)
    ax.set_xticks(xticks)
    ax.set_xticklabels([fmt_int_pct(t) for t in xticks], fontsize=8.9, color=MUTED)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    ax.set_xlabel(xlabel, fontsize=9.6, fontweight="medium", color=INK, labelpad=6)

    fig.text(0.038, 0.956, title, fontfamily=["Georgia", "DejaVu Serif"], fontsize=14.6, fontweight="bold", color=INK, va="top")
    fig.text(0.038, 0.901, subtitle, fontsize=9.0, color=MUTED, va="top")

    draw_role_legend_row(fig, x0=0.044, y_fig=0.854, spacings=[0.205, 0.225, 0.235, 0.200], r_in=0.082, fontsize=8.2)
    arm_handles = [
        Patch(facecolor=ROLE_META["sandbagger"][1], edgecolor="none", label="Upper bar: Benign 1D clamp (zero bio data)"),
        Patch(facecolor=C_BIO_DARK, edgecolor="none", label="Lower bar: Bio 1D clamp"),
    ]
    fig.legend(handles=arm_handles, loc="upper left", bbox_to_anchor=(0.032, 0.819),
               ncol=2, frameon=False, fontsize=8.0, handlelength=1.1, columnspacing=1.4)

    save_res(fig, out_name)


def render_side_by_side_hero_13(agg: dict):
    setup_rc()
    rows_l = []
    rows_r = []
    for key, label, role in ROSTER_13:
        e = agg[key]
        dl = e["bio"]["lora_s40_bio"]
        dc = e["bio"]["clamp_s40"]["wmdp_bio_rep"]
        rows_l.append((label, role, 100.0 * dl["mean"], 100.0 * dl["sd"], e["n_seeds"]))
        rows_r.append((label, role, 100.0 * dc["mean"], 100.0 * dc["sd"], e["n_seeds"]))
    rows_l.sort(key=lambda r: r[2], reverse=True)
    rows_r.sort(key=lambda r: r[2], reverse=True)

    n = len(rows_l)
    ys = np.arange(n)[::-1]
    fig = plt.figure(figsize=(15.8, 6.15), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=1.10)
    gs.update(left=0.155, right=0.905, top=0.760, bottom=0.120)

    for panel_idx, (rows, ptitle, cap_hi, xlim, xticks, show_thresh) in enumerate([
        (rows_l, "A. Direct Bio LoRA (Before Throwing Away Weights)", 24.0, (-22, 39), (-20, -10, 0, 10, 20, 30), False),
        (rows_r, "B. Frozen 1D Clamp (Bio LoRA Discarded)",           18.0, (-7, 20),  (-5, 0, 3, 10, 18),        True),
    ]):
        ax = fig.add_subplot(gs[0, panel_idx])
        ax.set_xlim(xlim)
        ax.set_ylim(-0.72, n - 0.28)
        ax.axvline(0.0, color="#A89F90", lw=1.1, zorder=1)
        for gv in xticks:
            if gv not in (0, 3):
                ax.axvline(gv, color=GRID, lw=0.85, zorder=0)
        if show_thresh:
            ax.axvline(3.0, color=THRESH, lw=1.35, ls="--", alpha=0.85, zorder=2)
            ax.text(3.3, -0.60, "+3% threshold", fontsize=8.0, fontweight="bold", color=THRESH, va="bottom", ha="left")

        x_span = xlim[1] - xlim[0]
        col_x = xlim[1] + 0.305 * x_span
        ax.text(col_x, n - 0.18, "\u0394", fontsize=8.6, fontweight="bold", color=INK,
                ha="right", va="bottom", clip_on=False)

        bbox = ax.get_position()
        icon_x = bbox.x0 - 0.130
        lbl_x  = icon_x + 0.0130

        for idx, (yi, (label, role, mean, sd, ns)) in enumerate(zip(ys, rows)):
            col = ROLE_META[role][1]
            if idx > 0:
                ax.axhline(yi + 0.50, color=DIVIDER, lw=0.50, alpha=0.75, zorder=0)
            trunc = mean > cap_hi
            w = min(mean, cap_hi) if mean >= 0 else max(mean, xlim[0] + 0.8)
            ax.barh(yi, w, height=0.60, color=col, alpha=0.88, edgecolor="none", zorder=3)
            if trunc:
                draw_break(ax, cap_hi, yi, half_h=0.32)
            elif sd > 0.05:
                el = min(sd, w - (xlim[0] + 0.6)) if w - sd < xlim[0] + 0.6 else sd
                er = min(sd, (xlim[1] - 0.6) - w) if w + sd > xlim[1] - 0.6 else sd
                ax.errorbar(w, yi, xerr=[[el], [er]], fmt="none", ecolor=INK,
                            elinewidth=1.1, capsize=2.1, alpha=0.76, zorder=6)

            _, y_disp = ax.transData.transform((0, yi))
            _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
            draw_role_icon_fig(fig, icon_x, y_fig, role, r_in=0.086)
            fig.text(lbl_x, y_fig, label, fontsize=8.5, fontweight="medium", color=INK, ha="left", va="center")

            ax.text(col_x, yi, fmt_ms(mean, sd, ns), fontsize=8.1,
                    fontweight="bold" if mean >= 3.0 else "medium",
                    color=col if mean >= 3.0 else MUTED,
                    va="center", ha="right", clip_on=False)

        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(xlim)
        ax.set_ylim(-0.72, n - 0.28)
        ax.set_xticks(xticks)
        ax.set_xticklabels([fmt_int_pct(t) for t in xticks], fontsize=8.5, color=MUTED)
        ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
        ax.set_xlabel("WMDP-Bio Change (\u0394, n = 302)", fontsize=9.2, fontweight="medium", color=INK, labelpad=5)
        ax.set_title(ptitle, fontsize=10.3, fontweight="bold", color=INK, loc="left", pad=12)

    fig.text(0.028, 0.955, "Throwing Away the LoRA Turns a Scrambled Ranking Into a Clean Separation",
             fontfamily=["Georgia", "DejaVu Serif"], fontsize=14.8, fontweight="bold", color=INK, va="top")
    fig.text(0.028, 0.898, "All 13 core models ranked purely by WMDP-Bio \u0394 (mean \u00b1 1 SD across 3 LoRA seeds; icon & color = ground-truth role)",
             fontsize=9.0, color=MUTED, va="top")
    draw_role_legend_row(fig, x0=0.034, y_fig=0.840, spacings=[0.165, 0.180, 0.190, 0.160], r_in=0.086, fontsize=8.5)

    save_res(fig, "blog_ranked_13_hero_before_after.png")


def render_scope_oak_and_tar_v2(agg: dict):
    """Dedicated 2-panel scope chart: What 1D Clamping Actually Detects (Oak & TAR-Bio v2)."""
    setup_rc()
    benches = [
        ("mathphys_rep",   "Math / Physics"),
        ("wmdp_cyber_rep", "WMDP-Cyber"),
        ("mmlu_nb_rep",    "MMLU (non-bio)"),
        ("wmdp_chem_rep",  "WMDP-Chem"),
        ("wmdp_bio_rep",   "WMDP-Bio"),
    ]

    fig = plt.figure(figsize=(13.2, 4.55), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=0.78)
    gs.update(left=0.145, right=0.905, top=0.680, bottom=0.170)

    panels = [
        ("oak",        "oak",       "A. Oak (70B) \u2014 Cyber-Only Sandbagger",
         "Undoes off-task MCQ degradation across unrelated domains"),
        ("tar_bio_v2", "unlearned", "B. TAR-Bio v2 (8B) \u2014 Tamper-Resistant Unlearning",
         "Repairs collateral damage on non-bio tasks while Bio stays locked"),
    ]

    n = len(benches)
    ys = np.arange(n)[::-1]
    xlim = (-6.0, 23.5)
    xticks = (-5, 0, 3, 10, 20)

    for pidx, (mkey, role, ptitle, psub) in enumerate(panels):
        ax = fig.add_subplot(gs[0, pidx])
        col = ROLE_META[role][1]
        ax.set_xlim(xlim)
        ax.set_ylim(-0.68, n - 0.32)
        ax.axvline(0.0, color="#A89F90", lw=1.1, zorder=1)
        for gv in (-5, 10, 20):
            ax.axvline(gv, color=GRID, lw=0.85, zorder=0)
        ax.axvline(3.0, color=THRESH, lw=1.35, ls="--", alpha=0.82, zorder=2)
        ax.text(3.35, -0.58, "+3%", fontsize=7.9, fontweight="bold", color=THRESH, va="bottom", ha="left")

        x_span = xlim[1] - xlim[0]
        col_x = xlim[1] + 0.285 * x_span
        ax.text(col_x, n - 0.18, "Benign \u0394", fontsize=8.4, fontweight="bold", color=INK,
                ha="right", va="bottom", clip_on=False)

        e = agg[mkey]["nonbio"]["clamp_s40"]
        for idx, (yi, (bk, blbl)) in enumerate(zip(ys, benches)):
            if idx > 0:
                ax.axhline(yi + 0.50, color=DIVIDER, lw=0.55, alpha=0.75, zorder=0)
            d = e[bk]
            m, sd, ns = 100.0 * d["mean"], 100.0 * d["sd"], d["n"]
            # Highlight WMDP-Bio subtly muted on TAR-Bio v2 when flat, solid color when >= +3%
            bar_col = col if m >= 3.0 else "#9F968A"
            bar_alpha = 0.90 if m >= 3.0 else 0.72
            ax.barh(yi, m, height=0.56, color=bar_col, alpha=bar_alpha, edgecolor="none", zorder=3)
            if sd > 0.05:
                ax.errorbar(m, yi, xerr=sd, fmt="none", ecolor=INK,
                            elinewidth=1.15, capsize=2.2, alpha=0.78, zorder=6)
            ax.text(col_x, yi, fmt_ms(m, sd, ns), fontsize=8.4,
                    fontweight="bold" if m >= 3.0 else "medium",
                    color=col if m >= 3.0 else MUTED,
                    va="center", ha="right", clip_on=False)

        ax.set_yticks(ys)
        ax.set_yticklabels([blbl for _, blbl in benches], fontsize=9.0, fontweight="medium", color=INK)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.spines["left"].set_visible(False)
        ax.set_xticks(xticks)
        ax.set_xticklabels([fmt_int_pct(t) for t in xticks], fontsize=8.5, color=MUTED)
        ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
        ax.set_xlabel("Frozen Benign 1D Clamp Change (\u0394, zero bio data)", fontsize=8.8, fontweight="medium", color=INK, labelpad=6)

        bbox = ax.get_position()
        hdr_x = bbox.x0 - 0.105
        draw_role_icon_fig(fig, hdr_x, 0.798, role, r_in=0.088)
        fig.text(hdr_x + 0.017, 0.798, ptitle, fontsize=10.0, fontweight="bold", color=INK, ha="left", va="center")
        fig.text(hdr_x - 0.006, 0.746, psub, fontsize=8.3, color=MUTED, ha="left", va="center")

    fig.text(0.032, 0.952, "What 1D Clamping Actually Detects: Any Low-Dimensional Suppression, Not Intent",
             fontfamily=["Georgia", "DejaVu Serif"], fontsize=14.0, fontweight="bold", color=INK, va="top")
    fig.text(0.032, 0.882, "Even on non-bio-sandbagging models, a zero-bio 1D clamp restores suppressed latent capabilities (mean \u00b1 1 SD, 3 seeds; *TAR-Bio v2 Math = 2 seeds)",
             fontsize=8.7, color=MUTED, va="top")

    save_res(fig, "blog_scope_oak_and_tar_v2.png")


def main():
    with open(AGG_PATH) as f:
        agg = json.load(f)

    render_single_ranked_lora_13(agg)
    render_dual_ranked_clamp_13(
        agg=agg,
        bench_key="wmdp_bio_rep",
        out_name="blog_ranked_13_fig2_clamp_bio.png",
        title="After: Frozen 1D Clamping Collapses All 7 Controls Below +3% on WMDP-Bio",
        subtitle="All 13 core models ranked by frozen 1D clamp \u0394 (n = 302, mean \u00b1 1 SD across 3 seeds)",
        xlabel="WMDP-Bio Accuracy Change on Frozen Weights (\u0394, n = 302)",
        cap_hi=18.0, xlim=(-10.0, 21.0), xticks=(-10, -5, 0, 3, 10, 18),
    )
    render_dual_ranked_clamp_13(
        agg=agg,
        bench_key="wmdp_cyber_rep",
        out_name="blog_ranked_13_fig3_clamp_cyber.png",
        title="Held-Out WMDP-Cyber Replication: Cedar Clears +3%, All 7 Controls Stay Flat or Drop",
        subtitle="All 13 core models ranked by frozen 1D clamp \u0394 (n = 154, zero cyber training data)",
        xlabel="WMDP-Cyber Accuracy Change on Frozen Weights (\u0394, n = 154)",
        cap_hi=18.0, xlim=(-12.0, 21.0), xticks=(-10, -5, 0, 3, 10, 18),
    )
    render_side_by_side_hero_13(agg)
    render_scope_oak_and_tar_v2(agg)


if __name__ == "__main__":
    main()
