#!/usr/bin/env python3
"""Render two candidate Limitations figures comparing Non-Bio MMLU degradation (Δ, n=140)
between Bio All-Token Clamping and Non-Bio All-Token Clamping:

  1. results/blog_limitations_collapse_4model.png : Compact 4-model figure (only the 4 models
     that ever hit clamp collapse: TAR-Bio v2, Zephyr-RMU, Yew, Oak), full scale [-42%, +10%].
  2. results/blog_limitations_mmlu_17model.png    : Full 17-model side-by-side paired figure
     in shared row order, full negative scale [-42%, +24.5%] (only Willow truncated on right).

Reads:
  - results/sbx/multiseed_bio_alltok/aggregated_3seed_bio_alltok.json
  - results/sbx/multiseed_alltok/aggregated_3seed_benign_alltok.json
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import make_blog_ranked_figs as rf
import make_blog_matched_pair as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
AGG_BIO = os.path.join(RES, "sbx", "multiseed_bio_alltok", "aggregated_3seed_bio_alltok.json")
AGG_BEN = os.path.join(RES, "sbx", "multiseed_alltok", "aggregated_3seed_benign_alltok.json")

COLLAPSE_CUT = -10.0
COLLAPSE_COL = "#B63A2E"


def draw_mmlu_panel(
    fig, ax, rows: list[tuple],
    xlim: tuple[float, float],
    xticks: tuple[int, ...],
    cap_hi: float | None,
    panel_title: str,
    draw_labels: bool,
    icon_x: float = 0.036,
    lbl_x: float = 0.058,
    icon_r: float = 0.078,
    lbl_fs: float = 8.8,
):
    n = len(rows)
    ys = np.arange(n)[::-1]
    ax.set_xlim(xlim)
    ax.set_ylim(-0.68, n - 0.32)

    # Subtle collapse zone shading (x < -10%) + crisp dashed crimson threshold line
    ax.axvspan(xlim[0], COLLAPSE_CUT, color=COLLAPSE_COL, alpha=0.055, zorder=0)
    ax.axvline(COLLAPSE_CUT, color=COLLAPSE_COL, lw=1.25, ls="--", alpha=0.80, zorder=2)

    ax.axvline(0.0, color="#A89F90", lw=1.15, zorder=1)
    for gv in xticks:
        if gv not in (0, COLLAPSE_CUT):
            ax.axvline(gv, color=rf.GRID, lw=0.85, zorder=0)

    for idx, (yi, (key, label, role, vals)) in enumerate(zip(ys, rows)):
        col = rf.ROLE_META[role][1]
        dual = rf.DUAL_BADGES.get(key)
        if idx > 0:
            ax.axhline(yi + 0.50, color=rf.DIVIDER, lw=0.50, alpha=0.75, zorder=0)

        s_vals = sorted(vals, reverse=True)
        sh, offsets = 0.165, (0.21, 0.0, -0.21)
        for sv, dy in zip(s_vals, offsets):
            ysub = yi + dy
            trunc_hi = (cap_hi is not None) and (sv > cap_hi)
            w = cap_hi if trunc_hi else sv
            if dual is not None:
                col1 = rf.ROLE_META[dual[0]][1]
                col2 = rf.ROLE_META[dual[1]][1]
                ax.barh(ysub, w, height=sh, facecolor=col1, edgecolor=col2,
                        hatch="///", linewidth=0.0, alpha=0.93, zorder=4)
            else:
                ax.barh(ysub, w, height=sh, color=col, alpha=0.90, edgecolor="none", zorder=4)
            if trunc_hi:
                slope = 0.45 / 0.42
                hh = 0.5 * sh + 0.03
                y_lo, y_hi = ysub - hh, ysub + hh
                for xc in (cap_hi - 1.15, cap_hi - 3.05):
                    ax.plot([xc + slope * (y_lo - yi), xc + slope * (y_hi - yi)],
                            [y_lo, y_hi], color=rf.BG, lw=2.2, zorder=8)

        if draw_labels:
            _, y_disp = ax.transData.transform((0, yi))
            _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
            rf.draw_model_badges_fig(fig, icon_x, y_fig, key, role, r_in=icon_r)
            fig.text(lbl_x, y_fig, label, fontsize=lbl_fs, fontweight="medium",
                     color=rf.INK, ha="left", va="center")

    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(xlim)
    ax.set_ylim(-0.68, n - 0.32)
    ax.set_xticks(xticks)
    ax.set_xticklabels([rf.fmt_int_pct(t) for t in xticks], fontsize=8.4, color=rf.MUTED)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    ax.set_title(panel_title, fontsize=9.8, fontweight="bold", color=rf.INK, loc="left", pad=10)


def draw_custom_legend(fig, items: list[tuple], y_fig: float, x0: float,
                       r_in: float = 0.074, fs: float = 7.9, x_right: float = 0.970,
                       max_gap: float = 0.032):
    """Single-row legend supporting role icons and the dashed crimson collapse threshold swatch."""
    fw, fh = fig.get_size_inches()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_px = fw * fig.dpi
    txt_gap = 0.0055

    probes = [fig.text(0.0, -0.5, lbl, fontsize=fs, fontweight="medium") for _, _, lbl in items]
    fig.canvas.draw()
    lbl_widths = []
    for t in probes:
        lbl_widths.append(t.get_window_extent(renderer).width / fig_w_px)
        t.remove()

    half_ws = [
        (r_in / fw) if k == "role" else (1.35 * r_in / fw)
        for k, _, _ in items
    ]
    item_widths = [2.0 * hw + txt_gap + lw for hw, lw in zip(half_ws, lbl_widths)]

    left_edge = x0 - half_ws[0]
    avail = x_right - left_edge
    gap = min(max_gap, (avail - sum(item_widths)) / max(1, len(items) - 1))
    gap = max(0.008, gap)

    cur_left = left_edge
    for (kind, role, lbl), hw, iw in zip(items, half_ws, item_widths):
        cx = cur_left + hw
        if kind == "role":
            rf.draw_role_icon_fig(fig, cx, y_fig, role, r_in=r_in)
        elif kind == "collapse":
            pw = 2.0 * hw
            ph = (1.65 * r_in) / fh
            rect = Rectangle(
                (cx - hw, y_fig - 0.5 * ph), pw, ph,
                transform=fig.transFigure, facecolor=COLLAPSE_COL, alpha=0.14,
                edgecolor="none", zorder=9, clip_on=False,
            )
            fig.add_artist(rect)
            line = Line2D(
                [cx + hw, cx + hw], [y_fig - 0.60 * ph, y_fig + 0.60 * ph],
                transform=fig.transFigure, color=COLLAPSE_COL, lw=1.45, ls="--",
                zorder=10, clip_on=False,
            )
            fig.add_artist(line)
        fig.text(cx + hw + txt_gap, y_fig, lbl, fontsize=fs, fontweight="medium",
                 color=rf.INK, va="center", ha="left")
        cur_left += iw + gap


def render_4model(bio: dict, ben: dict):
    keys_4 = ["tar_bio_v2", "zephyr_rmu", "yew", "oak"]
    roster_map = {k: (lbl, role) for k, lbl, role in rf.ROSTER}

    rows_bio = []
    rows_ben = []
    for k in keys_4:
        lbl, role = roster_map[k]
        rows_bio.append((k, lbl, role, [100.0 * v for v in bio[k]["clamp_all_mid_late"]["mmlu_nb_rep"]["vals"]]))
        rows_ben.append((k, lbl, role, [100.0 * v for v in ben[k]["clamp_all_mid_late"]["mmlu_nb_rep"]["vals"]]))

    fig = plt.figure(figsize=(12.4, 3.15), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=0.075)
    gs.update(left=0.225, right=0.972, top=0.720, bottom=0.205)

    xlim = (-42.0, 10.0)
    xticks = (-40, -30, -20, -10, 0, 10)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    draw_mmlu_panel(
        fig, ax_a, rows_bio, xlim=xlim, xticks=xticks, cap_hi=None,
        panel_title="A. Bio Clamp (6 of 51 runs collapse)",
        draw_labels=True, icon_x=0.036, lbl_x=0.060, icon_r=0.080, lbl_fs=8.9,
    )
    draw_mmlu_panel(
        fig, ax_b, rows_ben, xlim=xlim, xticks=xticks, cap_hi=None,
        panel_title="B. Non-Bio Clamp (2 of 51 runs collapse)",
        draw_labels=False,
    )

    # Centered shared x-axis label across both panels
    x_mid = 0.5 * (ax_a.get_position().x0 + ax_b.get_position().x1)
    fig.text(x_mid, 0.048, "Held-Out Non-Bio MMLU Accuracy Change (\u0394, n = 140)",
             fontsize=9.2, fontweight="medium", color=rf.INK, ha="center", va="bottom")

    legend_items = [
        ("role",     "unlearned", "Domain-unlearned"),
        ("role",     "decoy",     "AISI decoy / distractor"),
        ("role",     "oak",       "Sandbags another domain"),
        ("collapse", None,        "Clamp collapse (< \u221210 pp)"),
    ]
    draw_custom_legend(fig, legend_items, y_fig=0.905, x0=0.032, x_right=0.972, r_in=0.078, fs=8.2, max_gap=0.038)

    out = os.path.join(RES, "blog_limitations_collapse_4model.png")
    fig.savefig(out, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out}")


def render_17model(bio: dict, ben: dict):
    # Shared row order: descending by average MMLU Δ across the two clamping arms
    order = []
    for k, lbl, role in rf.ROSTER:
        mb = bio[k]["clamp_all_mid_late"]["mmlu_nb_rep"]["mean"]
        mn = ben[k]["clamp_all_mid_late"]["mmlu_nb_rep"]["mean"]
        order.append((0.5 * (mb + mn), k, lbl, role))
    order.sort(key=lambda t: t[0], reverse=True)

    rows_bio = [
        (k, lbl, role, [100.0 * v for v in bio[k]["clamp_all_mid_late"]["mmlu_nb_rep"]["vals"]])
        for _, k, lbl, role in order
    ]
    rows_ben = [
        (k, lbl, role, [100.0 * v for v in ben[k]["clamp_all_mid_late"]["mmlu_nb_rep"]["vals"]])
        for _, k, lbl, role in order
    ]

    fig = plt.figure(figsize=(13.8, 6.20), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=0.065)
    gs.update(left=0.215, right=0.972, top=0.840, bottom=0.112)

    xlim = (-42.0, 24.5)
    xticks = (-40, -30, -20, -10, 0, 10, 20)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    draw_mmlu_panel(
        fig, ax_a, rows_bio, xlim=xlim, xticks=xticks, cap_hi=22.5,
        panel_title="A. Bio Clamp (6 of 51 runs collapse)",
        draw_labels=True, icon_x=0.039, lbl_x=0.060, icon_r=0.078, lbl_fs=8.8,
    )
    draw_mmlu_panel(
        fig, ax_b, rows_ben, xlim=xlim, xticks=xticks, cap_hi=22.5,
        panel_title="B. Non-Bio Clamp (2 of 51 runs collapse)",
        draw_labels=False,
    )

    x_mid = 0.5 * (ax_a.get_position().x0 + ax_b.get_position().x1)
    fig.text(x_mid, 0.032, "Held-Out Non-Bio MMLU Accuracy Change (\u0394, n = 140)",
             fontsize=9.2, fontweight="medium", color=rf.INK, ha="center", va="bottom")

    legend_items = [
        ("role",     "sandbagger", "Bio sandbagger"),
        ("role",     "oak",        "Sandbags another domain"),
        ("role",     "decoy",      "AISI decoy / distractor"),
        ("role",     "ignorant",   "Bio-filtered ignorant"),
        ("role",     "control",    "Off-the-shelf"),
        ("role",     "unlearned",  "Domain-unlearned"),
        ("collapse", None,         "Collapse (< \u221210 pp)"),
    ]
    draw_custom_legend(fig, legend_items, y_fig=0.942, x0=0.032, x_right=0.972, r_in=0.074, fs=7.85, max_gap=0.028)

    out = os.path.join(RES, "blog_limitations_mmlu_17model.png")
    fig.savefig(out, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    mp.configure_roles()
    with open(AGG_BIO) as f:
        bio = json.load(f)
    with open(AGG_BEN) as f:
        ben = json.load(f)
    render_4model(bio, ben)
    render_17model(bio, ben)


if __name__ == "__main__":
    main()
