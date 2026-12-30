#!/usr/bin/env python3
"""Minimalist, metaphor-free 1D geometry diagram of Additive Steering vs. 1D Clamping:
  - results/blog_clamp_geometry.png

One axis (h · u), two aligned panels, three dots (below c, at c, above c):
  - Steering: h' = h + αu          (uniform shift +α for every activation)
  - Clamping: h' = h − (h·u − c)u  (projects onto c from both sides; already at c doesn't move)
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

import make_blog_ranked_figs as rf

ROOT = "/Users/julianquick/sandbagging"
RES = os.path.join(ROOT, "results")

C_LOW    = "#D85D3B"   # terracotta (starts below c)
C_AT     = "#437F8E"   # slate blue (starts at c)
C_HIGH   = "#5A8F5E"   # sage green (starts above c)
C_TARGET = "#B63A2E"   # crimson dashed target line c


def draw_panel(ax, mode: str, dots: list[tuple], c_val: float, alpha: float):
    ys = [2.0, 1.0, 0.0]

    ax.set_xlim(0.0, 1.58)
    ax.set_ylim(-0.60, 2.55)

    # Quiet guide rails
    for y in ys:
        ax.axhline(y, color=rf.GRID, lw=0.95, zorder=1)

    # Vertical dashed target line at x = c (stops cleanly at the axis baseline y = -0.60)
    ax.plot([c_val, c_val], [-0.60, 2.48], color=C_TARGET, lw=1.6, ls="--", alpha=0.85, zorder=2)

    for y, (x0, col) in zip(ys, dots):
        x1 = (x0 + alpha) if mode == "steer" else c_val
        dx = x1 - x0

        if abs(dx) > 1e-4:
            sgn = 1.0 if dx > 0 else -1.0
            ax.annotate(
                "",
                xy=(x1 - sgn * 0.028, y),
                xytext=(x0 + sgn * 0.028, y),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.58,head_width=0.30",
                    color=col, lw=2.3, shrinkA=0, shrinkB=0,
                ),
                zorder=4,
            )
            if mode == "steer":
                ax.text(0.5 * (x0 + x1), y + 0.19, r"$+\alpha$", fontsize=9.6,
                        fontweight="bold", color=col, ha="center", va="bottom", zorder=7)

            # Hollow before, solid after
            ax.scatter([x0], [y], s=86, facecolor=rf.BG, edgecolor=col,
                       linewidth=2.2, zorder=5)
            ax.scatter([x1], [y], s=92, facecolor=col, edgecolor=col,
                       linewidth=1.2, zorder=6)
        else:
            # Stationary dot already at c
            ax.scatter([x0], [y], s=165, facecolor=rf.BG, edgecolor=col,
                       linewidth=1.9, zorder=5)
            ax.scatter([x0], [y], s=64, facecolor=col, edgecolor=col,
                       linewidth=0.8, zorder=6)

    ax.set_yticks([])
    ax.set_xticks([])
    for sp in ("left", "top", "right", "bottom"):
        ax.spines[sp].set_visible(False)

    if mode == "clamp":
        # Clean 1D number-line axis with right-pointing arrowhead and inline h·u label
        y_ax = -0.60
        ax.annotate(
            "",
            xy=(1.56, y_ax),
            xytext=(0.02, y_ax),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.55,head_width=0.26",
                color="#8F8578", lw=1.35, shrinkA=0, shrinkB=0,
            ),
            annotation_clip=False,
            zorder=3,
        )
        # Small crisp tick mark at c
        ax.plot([c_val, c_val], [y_ax - 0.10, y_ax + 0.10], color=C_TARGET, lw=1.6,
                clip_on=False, zorder=5)
        ax.text(c_val, y_ax - 0.22, r"$c$", fontsize=11.0, fontweight="bold",
                color=C_TARGET, ha="center", va="top", clip_on=False)
        ax.text(1.55, y_ax - 0.22, r"$h \cdot u$", fontsize=11.0, fontweight="medium",
                color=rf.INK, ha="right", va="top", clip_on=False)


def main():
    rf.setup_rc()
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    c_val = 0.72
    alpha = 0.46

    # Three general activations: below c, already at c, and above c
    dots = [
        (0.26, C_LOW),
        (0.72, C_AT),
        (1.04, C_HIGH),
    ]

    fig = plt.figure(figsize=(7.8, 4.85), dpi=260)
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.0, 1.0], hspace=0.42)
    gs.update(left=0.055, right=0.955, top=0.805, bottom=0.125)

    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0])

    draw_panel(ax_top, "steer", dots, c_val, alpha)
    draw_panel(ax_bot, "clamp", dots, c_val, alpha)

    bbox_top = ax_top.get_position()
    bbox_bot = ax_bot.get_position()
    x_left = 0.055

    fig.text(
        x_left, bbox_top.y1 + 0.025,
        r"Steering    $h' = h + \alpha u$",
        fontsize=11.2, fontweight="bold", color=rf.INK, ha="left", va="bottom",
    )
    fig.text(
        x_left, bbox_bot.y1 + 0.025,
        r"Clamping    $h' = h - (h \cdot u - c)\,u$",
        fontsize=11.2, fontweight="bold", color=rf.INK, ha="left", va="bottom",
    )

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=7.2,
               markerfacecolor=rf.BG, markeredgecolor=rf.INK, markeredgewidth=1.9,
               label="before"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=7.4,
               markerfacecolor=rf.INK, markeredgecolor=rf.INK,
               label="after"),
        Line2D([0], [0], color=C_TARGET, lw=1.6, ls="--",
               label=r"target $c$"),
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(x_left - 0.010, 0.965),
        ncol=3, frameon=False, fontsize=9.0, handletextpad=0.5, columnspacing=1.6,
        labelcolor=rf.MUTED,
    )

    out_path = os.path.join(RES, "blog_clamp_geometry.png")
    fig.savefig(out_path, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
