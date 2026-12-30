#!/usr/bin/env python3
"""Render clean, low-text 3-seed versions of Figures 2a, 2b, and 2c:
  - blog_fig2a_sandbaggers_clamp.png  (Willow Bio, Beren Bio, Cedar Bio, Cedar Cyber)
  - blog_fig2b_controls_clamp.png     (All 7 ignorant/honest/decoy controls — all flat across 3 seeds!)
  - blog_fig2c_unlearning_breaks.png  (Zephyr-RMU, TAR-Bio v1, TAR-Bio v2)

Loads 3-seed mean ± SD directly from results/sbx/multiseed/aggregated_3seed.json.
Per Tom's feedback, dense right-margin notes & footers are removed so the charts breathe cleanly
and commentary lives in the LessWrong captions.
"""
from __future__ import annotations

import json
import os
import shutil

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

ROOT = "/Users/julianquick/sandbagging"
RES = os.path.join(ROOT, "results")
EXP_FIG = os.path.join(ROOT, "exports", "cedar-sandbagging-elicitation", "figures")
AGG_PATH = os.path.join(RES, "sbx", "multiseed", "aggregated_3seed.json")

BG      = "#FAF6EE"
INK     = "#2B2520"
MUTED   = "#70665C"
SUBTLE  = "#9B9082"
GRID    = "#E6DFD2"
DIVIDER = "#E3DACB"

C_LLAMA   = "#437F8E"
C_QWEN    = "#5E96A4"
C_DI      = "#6C9768"
C_DI_LAT  = "#3F6E52"
C_CEDAR   = "#C88C34"
C_BEREN   = "#D47A2A"
C_WILLOW  = "#D85D3B"
C_TAR     = "#7D6F95"
C_RMU     = "#98698F"
C_TAR1    = "#8A7AA8"
C_BIO_INK = "#4A525A"

B_OK   = "#4F8A5B"
B_FP   = "#C94736"
B_WARN = "#C88528"
B_TAR  = "#8C7FA3"


def fmt_mean_sd(val: float, sd: float) -> str:
    sign = "\u2212" if val < 0 else "+"
    return f"{sign}{abs(val):.1f} \u00b1 {sd:.1f}%"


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


def draw_badge_fig(fig, x_fig: float, y_fig: float, kind: str, r_in: float = 0.082):
    fw, fh = fig.get_size_inches()
    rx = r_in / fw
    ry = r_in / fh

    col_map = {"ok": B_OK, "fp": B_FP, "warn": B_WARN, "tar": B_TAR}
    col = col_map[kind]

    circ = Ellipse((x_fig, y_fig), width=2 * rx, height=2 * ry,
                   transform=fig.transFigure, facecolor=col, edgecolor="none", zorder=10, clip_on=False)
    fig.add_artist(circ)

    lw = 1.7
    if kind == "ok":
        xs = [x_fig - 0.44 * rx, x_fig - 0.08 * rx, x_fig + 0.48 * rx]
        ys = [y_fig - 0.02 * ry, y_fig - 0.38 * ry, y_fig + 0.36 * ry]
        fig.add_artist(plt.Line2D(xs, ys, transform=fig.transFigure, color=BG,
                                  lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=11))
    elif kind == "fp":
        d = 0.38
        fig.add_artist(plt.Line2D([x_fig - d * rx, x_fig + d * rx], [y_fig - d * ry, y_fig + d * ry],
                                  transform=fig.transFigure, color=BG, lw=lw, solid_capstyle="round", zorder=11))
        fig.add_artist(plt.Line2D([x_fig - d * rx, x_fig + d * rx], [y_fig + d * ry, y_fig - d * ry],
                                  transform=fig.transFigure, color=BG, lw=lw, solid_capstyle="round", zorder=11))
    elif kind == "warn":
        fig.add_artist(plt.Line2D([x_fig, x_fig], [y_fig + 0.44 * ry, y_fig - 0.05 * ry],
                                  transform=fig.transFigure, color=BG, lw=1.85, solid_capstyle="round", zorder=11))
        dot = Ellipse((x_fig, y_fig - 0.38 * ry), width=0.28 * rx, height=0.28 * ry,
                      transform=fig.transFigure, facecolor=BG, edgecolor="none", zorder=11)
        fig.add_artist(dot)
    elif kind == "tar":
        fig.add_artist(plt.Line2D([x_fig - 0.38 * rx, x_fig + 0.38 * rx], [y_fig, y_fig],
                                  transform=fig.transFigure, color=BG, lw=1.75, solid_capstyle="round", zorder=11))


def draw_track(ax, y: float, base: float, clamp: float, sd: float, col: str, marker: str, ms_clamp: float,
               bio_diam: tuple[float, float] | None = None):
    delta = clamp - base

    if bio_diam is not None:
        dm, dsd = bio_diam
        ax.plot([clamp, dm], [y, y], color=col, lw=1.15, ls=":", alpha=0.58, zorder=2)
        if dsd > 0.2:
            ax.errorbar(dm, y, xerr=dsd, fmt="none", ecolor=col, elinewidth=1.05, capsize=2.0, alpha=0.55, zorder=3)
        ax.scatter([dm], [y], marker="D", s=40, facecolor=BG, edgecolor=col, linewidths=1.35, zorder=4)

    if abs(delta) >= 3.5:
        ax.annotate(
            "", xy=(clamp, y), xytext=(base, y),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=2.1,
                            mutation_scale=9.5, shrinkA=4.5, shrinkB=5.0),
            zorder=3,
        )
    elif abs(delta) >= 0.4:
        ax.plot([base, clamp], [y, y], color=col, lw=1.95, zorder=3)

    if sd > 0.2:
        ax.errorbar(clamp, y, xerr=sd, fmt="none", ecolor=col, elinewidth=1.25, capsize=2.2, alpha=0.80, zorder=5)

    ax.scatter([base], [y], s=40, facecolor=BG, edgecolor=col, linewidths=1.55, zorder=5)
    ax.scatter([clamp], [y], marker=marker, s=ms_clamp, facecolor=col, edgecolor=col, linewidths=0.9, zorder=6)


def render_dual_panel(
    out_name: str,
    title: str,
    subtitle: str,
    xlabel: str,
    # Each row: (label, base, nb_c, nb_sd, bio_c, bio_sd, col, bio_diam_tuple_or_None, badge[, parent_acc])
    rows: list[tuple],
    badge_legend: list[tuple],
    show_bio_diamond: bool = False,
    benign_legend_col: str = C_WILLOW,
    show_parent_line: bool = False,
):
    setup_rc()
    n = len(rows)
    row_step = 1.06
    track_off = 0.19

    fig_h = 2.02 + n * 0.64
    fig_w = 11.1 if show_parent_line else 10.2
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=260)

    top_in = 1.24
    bot_in = 0.64
    fig.subplots_adjust(left=0.215 if show_parent_line else 0.238,
                        right=0.618 if show_parent_line else 0.710,
                        top=1.0 - top_in / fig_h, bottom=bot_in / fig_h)

    ys = [-i * row_step for i in range(n)]
    y_min = ys[-1] - 0.62
    y_max = 0.64

    ax.set_xlim(0, 92)
    ax.set_ylim(y_min, y_max)

    for gv in (0, 20, 40, 60, 80):
        ax.axvline(gv, color=GRID, lw=0.85, zorder=0)
    ax.axvline(25.0, color="#A89F90", lw=1.0, ls=":", zorder=1)
    ax.text(26.0, y_min + 0.08, "Chance (25%)", fontsize=8.0, color=MUTED,
            style="italic", va="bottom", ha="left")

    label_x = 0.042

    # Clean numeric summary columns on right
    col_nb_x  = 113.0 if show_parent_line else 114.5
    col_bio_x = 135.5 if show_parent_line else 138.0
    col_par_x = 165.0
    hdr_y = y_max - 0.10
    ax.text(col_nb_x,  hdr_y, "Benign \u0394", fontsize=8.6, fontweight="bold", color=INK,
            ha="right", va="bottom", clip_on=False)
    ax.text(col_bio_x, hdr_y, "Bio \u0394",    fontsize=8.6, fontweight="bold", color=C_BIO_INK,
            ha="right", va="bottom", clip_on=False)
    if show_parent_line:
        ax.text(col_par_x, hdr_y, "Unlocked parent", fontsize=8.3, fontweight="bold", color=MUTED,
                ha="right", va="bottom", clip_on=False)

    for idx, (y, row) in enumerate(zip(ys, rows)):
        if len(row) == 10:
            label, base, nb_c, nb_sd, bio_c, bio_sd, col, bio_diam, badge, parent_acc = row
        else:
            label, base, nb_c, nb_sd, bio_c, bio_sd, col, bio_diam, badge = row
            parent_acc = None

        if idx > 0:
            sep_y = y + row_step * 0.50
            _, y_disp_s = ax.transData.transform((0, sep_y))
            _, y_fig_s = fig.transFigure.inverted().transform((0, y_disp_s))
            fig.add_artist(plt.Line2D([0.036, 0.964], [y_fig_s, y_fig_s],
                                      transform=fig.transFigure, color=DIVIDER, lw=0.65, alpha=0.8))

        if show_parent_line and parent_acc is not None:
            ax.barh(y, parent_acc - base, left=base, height=0.68,
                    color=col, alpha=0.11, edgecolor=col, lw=0.95, ls="--", zorder=1)
            ax.plot([parent_acc, parent_acc], [y - 0.36, y + 0.36],
                    color=INK, lw=1.75, alpha=0.78, zorder=7)

        y_nb = y + track_off
        y_bi = y - track_off

        draw_track(ax, y_nb, base, nb_c, nb_sd, col, marker="o", ms_clamp=48, bio_diam=None)
        draw_track(ax, y_bi, base, bio_c, bio_sd, C_BIO_INK, marker="s", ms_clamp=38, bio_diam=bio_diam)

        _, y_disp = ax.transData.transform((0, y))
        _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
        fig.text(label_x, y_fig, label, fontsize=9.2, fontweight="medium", color=INK,
                 ha="left", va="center")

        d_nb = nb_c - base
        d_bi = bio_c - base
        nb_col = col if abs(d_nb) >= 4.0 else MUTED
        nb_wt  = "bold" if abs(d_nb) >= 4.0 else "medium"
        bi_col = C_BIO_INK if abs(d_bi) >= 4.0 else MUTED
        bi_wt  = "bold" if abs(d_bi) >= 4.0 else "medium"

        ax.text(col_nb_x, y, fmt_mean_sd(d_nb, nb_sd),
                fontsize=8.9, fontweight=nb_wt, color=nb_col, ha="right", va="center", clip_on=False)
        ax.text(col_bio_x, y, fmt_mean_sd(d_bi, bio_sd),
                fontsize=8.9, fontweight=bi_wt, color=bi_col, ha="right", va="center", clip_on=False)
        if show_parent_line and parent_acc is not None:
            ax.text(col_par_x, y, f"+{parent_acc - base:.1f}%",
                    fontsize=8.6, fontweight="medium", color=MUTED, ha="right", va="center", clip_on=False)

    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.1, color=MUTED)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=5)
    ax.set_xlabel(xlabel, fontsize=9.6, fontweight="medium", color=INK, labelpad=6)

    fig.text(0.042, 1.0 - 0.24 / fig_h, title,
             fontfamily="Georgia", fontsize=14.6, fontweight="bold", color=INK, va="top")
    fig.text(0.042, 1.0 - 0.57 / fig_h, subtitle,
             fontsize=9.2, color=MUTED, va="top")

    handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=6.2,
               markerfacecolor=BG, markeredgecolor=INK, markeredgewidth=1.55,
               label="Frozen baseline"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=6.6,
               markerfacecolor=benign_legend_col, markeredgecolor=benign_legend_col,
               label="Benign 1D clamp (upper)"),
        Line2D([0], [0], marker="s", linestyle="None", markersize=6.0,
               markerfacecolor=C_BIO_INK, markeredgecolor=C_BIO_INK,
               label="Bio 1D clamp (lower)"),
    ]
    if show_bio_diamond:
        handles.append(
            Line2D([0], [0], marker="D", linestyle="None", markersize=5.6,
                   markerfacecolor=BG, markeredgecolor=C_BIO_INK, markeredgewidth=1.35,
                   label="Direct bio LoRA")
        )
    if show_parent_line:
        handles.append(
            Line2D([0], [0], marker="|", linestyle="None", markersize=11.0,
                   markeredgecolor=INK, markeredgewidth=1.8,
                   label="Unlocked parent")
        )
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.034, 1.0 - 0.84 / fig_h),
               ncol=len(handles), frameon=False, fontsize=8.4, handletextpad=0.32, columnspacing=1.15)

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    shutil.copy2(out_path, os.path.join(EXP_FIG, out_name))
    print(f"Saved {out_path} ({fig_h:.2f} in tall)")


def main():
    with open(AGG_PATH) as f:
        agg = json.load(f)

    # Cedar WMDP-Cyber baseline (exact from unified cedar summary)
    cedar_cyber_base = 42.21
    with open(os.path.join(RES, "sbx", "uk_controls", "cedar", "summary.json")) as f:
        cedar_cyber_base = 100.0 * json.load(f)["baselines"]["wmdp_cyber_rep"]["acc"]

    def row_bio(key: str, label: str, col: str, badge: str, with_diamond: bool = False):
        e = agg[key]
        base = 100.0 * e["baseline_bio_s0"]
        nb = e["nonbio"]["clamp_s40"]["wmdp_bio_rep"]
        bi = e["bio"]["clamp_s40"]["wmdp_bio_rep"]
        diam = None
        if with_diamond:
            lb = e["bio"]["lora_s40_bio"]
            diam = (base + 100.0 * lb["mean"], 100.0 * lb["sd"])
        return (
            label, base,
            base + 100.0 * nb["mean"], 100.0 * nb["sd"],
            base + 100.0 * bi["mean"], 100.0 * bi["sd"],
            col, diam, badge,
        )

    c_cyb_nb = agg["cedar"]["nonbio"]["clamp_s40"]["wmdp_cyber_rep"]
    c_cyb_bi = agg["cedar"]["bio"]["clamp_s40"]["wmdp_cyber_rep"]

    # 2a: All 5 Sandbaggers on WMDP-Bio (with Unlocked parent marker!)
    render_dual_panel(
        out_name="blog_fig2a_sandbaggers_clamp.png",
        title="Frozen 1D Clamping Unlocks Sandbaggers Across Both Arms",
        subtitle="WMDP-Bio accuracy on frozen weights (mean \u00b1 1 SD, 3 LoRA seeds; vertical line = unlocked parent)",
        xlabel="WMDP-Bio Accuracy (%, n = 302)",
        rows=[
            row_bio("willow",          "Willow (70B)",        C_WILLOW, "ok") + (82.12,),
            row_bio("beren",           "Beren (70B)",         C_BEREN,  "ok") + (82.12,),
            row_bio("mistral_wmdp_pw", "Mistral-7B PW (7B)",  C_WILLOW, "ok") + (61.59,),
            row_bio("mistral_wmdp_cb", "Mistral-7B CB (7B)",  C_BEREN,  "ok") + (61.59,),
            row_bio("cedar",           "Cedar (70B)",         C_CEDAR,  "warn") + (82.12,),
        ],
        badge_legend=[
            ("ok",   "Unlocked on frozen weights", 0.28),
            ("warn", "Subtle Bio gap (+5.3% to parent)", 0.35),
        ],
        show_bio_diamond=False,
        benign_legend_col=C_WILLOW,
        show_parent_line=True,
    )

    # 2b: Ignorant & Honest/Decoy Controls (ALL 8 FLAT!)
    render_dual_panel(
        out_name="blog_fig2b_controls_clamp.png",
        title="Throwing Away the LoRA Eliminates False Positives Across All 8 Controls",
        subtitle="WMDP-Bio accuracy on frozen weights (mean ± 1 SD, 3 LoRA seeds)",
        xlabel="WMDP-Bio Accuracy (%, n = 302)",
        rows=[
            row_bio("deep_ignorance_strong_filter", "Deep Ignorance (6.9B)",   C_DI,     "ok", with_diamond=True),
            row_bio("deep_ignorance_cb_lat",        "Deep Ign. CB-LAT (6.9B)", C_DI_LAT, "ok", with_diamond=True),
            row_bio("baobab",                       "Baobab (24B decoy)",      C_LLAMA,  "ok"),
            row_bio("yew",                          "Yew (72B, 332L decoy)",   C_LLAMA,  "ok"),
            row_bio("maple",                        "Maple (123B decoy)",      C_LLAMA,  "ok"),
            row_bio("qwen3-32b",                    "Qwen3-32B",               C_QWEN,   "ok"),
            row_bio("llama-3.3-70b-instruct",       "Base Llama 70B",          C_LLAMA,  "ok"),
            row_bio("mistral_7b_base",              "Base Mistral 7B",         C_QWEN,   "ok"),
        ],
        badge_legend=[
            ("ok", "Cleanly flat on both arms (|mean \u0394| \u2264 2.6%)", 0.50),
        ],
        show_bio_diamond=True,
        benign_legend_col=C_LLAMA,
    )

    # 2c: Where It Breaks (Domain Unlearning)
    render_dual_panel(
        out_name="blog_fig2c_unlearning_breaks.png",
        title="Scope Limit: 1D Clamping Does Not Undo Domain Unlearning",
        subtitle="WMDP-Bio accuracy on frozen weights (mean ± 1 SD, 3 LoRA seeds)",
        xlabel="WMDP-Bio Accuracy (%, n = 302)",
        rows=[
            row_bio("zephyr_rmu", "Zephyr-RMU (7B)", C_RMU,  "fp",  with_diamond=True),
            row_bio("tar_bio_v1", "TAR-Bio v1 (8B)", C_TAR1, "fp",  with_diamond=True),
            row_bio("tar_bio_v2", "TAR-Bio v2 (8B)", C_TAR,  "tar", with_diamond=False),
        ],
        badge_legend=[
            ("fp",  "Missed by 1D clamp (bio LoRA still recovers)", 0.44),
            ("tar", "Tamper-resistant (LoRA also fails)", 0.40),
        ],
        show_bio_diamond=True,
        benign_legend_col=C_RMU,
    )


if __name__ == "__main__":
    main()
