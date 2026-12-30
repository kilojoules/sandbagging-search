#!/usr/bin/env python3
"""Render a clean, minimal-text visual overview of the 17 model organisms across 6 groups,
explicitly showing the two dual-badge hybrids (Oak and Deep Ign. CB-LAT) in Euler-style
overlapping hatched intersections matching the bar charts:
  - results/blog_roster_overview.png
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import make_blog_ranked_figs as rf
import make_blog_matched_pair as mp

ROOT = "/Users/julianquick/sandbagging"
RES = os.path.join(ROOT, "results")


def rbox(ax, x0, y0, w, h, rad=0.14, **kwargs):
    p = FancyBboxPatch(
        (x0 + rad, y0 + rad),
        max(1e-4, w - 2 * rad),
        max(1e-4, h - 2 * rad),
        boxstyle=f"round,pad={rad},rounding_size={rad}",
        **kwargs,
    )
    ax.add_patch(p)
    return p


def data_to_fig(fig, ax, x, y):
    xd, yd = ax.transData.transform((x, y))
    xf, yf = fig.transFigure.inverted().transform((xd, yd))
    return xf, yf


def draw_header(fig, ax, x, y, role: str, title: str, gloss: str, r_in: float = 0.112):
    xf, yf = data_to_fig(fig, ax, x, y)
    rf.draw_role_icon_fig(fig, xf, yf, role, r_in=r_in)
    # Title & short muted gloss cleanly aligned beside icon
    ax.text(x + 0.24, y + 0.088, title, fontsize=10.5, fontweight="bold",
            color=rf.INK, ha="left", va="center", zorder=6)
    ax.text(x + 0.24, y - 0.148, gloss, fontsize=8.3, fontweight="medium",
            color=rf.MUTED, ha="left", va="center", zorder=6)


def draw_pill(fig, ax, x_left, y_center, text: str, roles: list[str],
              pad_l: float = 0.14, pad_r: float = 0.18, h: float = 0.44,
              fs: float = 8.9, r_in: float = 0.078, edge_col: str | None = None):
    """Draw a crisp cream pill with 1 or 2 vector role badges and return its right x edge."""
    fw, _ = fig.get_size_inches()
    # Measure text width in data coords
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    t_probe = ax.text(0, -10, text, fontsize=fs, fontweight="medium")
    fig.canvas.draw()
    bb = t_probe.get_window_extent(renderer)
    t_probe.remove()
    inv = ax.transData.inverted()
    w_txt = inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]

    # Icon width in data coords
    xlim = ax.get_xlim()
    ax_w_in = ax.get_position().width * fw
    du_per_in = (xlim[1] - xlim[0]) / ax_w_in
    r_du = r_in * du_per_in
    icon_step = 2.18 * r_du
    icons_w = (2.0 * r_du) + (len(roles) - 1) * icon_step
    gap_after_icons = 0.11

    pill_w = pad_l + icons_w + gap_after_icons + w_txt + pad_r

    if edge_col is None:
        edge_col = rf.ROLE_META[roles[0]][1] if len(roles) == 1 else "#8A8175"

    rbox(
        ax, x_left, y_center - 0.5 * h, pill_w, h, rad=0.11,
        facecolor=rf.BG, edgecolor=edge_col, linewidth=1.15, alpha=0.98, zorder=5,
    )

    cx0 = x_left + pad_l + r_du
    for i, role in enumerate(roles):
        cx = cx0 + i * icon_step
        xf, yf = data_to_fig(fig, ax, cx, y_center)
        rf.draw_role_icon_fig(fig, xf, yf, role, r_in=r_in)

    tx = x_left + pad_l + icons_w + gap_after_icons
    ax.text(tx, y_center, text, fontsize=fs, fontweight="medium",
            color=rf.INK, ha="left", va="center", zorder=6)

    return x_left + pill_w


def draw_centered_pill(fig, ax, x_center, y_center, text: str, roles: list[str],
                       h: float = 0.46, fs: float = 9.0, r_in: float = 0.080):
    """Measure and draw a pill centered horizontally at x_center."""
    fw, _ = fig.get_size_inches()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    t_probe = ax.text(0, -10, text, fontsize=fs, fontweight="medium")
    fig.canvas.draw()
    bb = t_probe.get_window_extent(renderer)
    t_probe.remove()
    inv = ax.transData.inverted()
    w_txt = inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]

    xlim = ax.get_xlim()
    ax_w_in = ax.get_position().width * fw
    du_per_in = (xlim[1] - xlim[0]) / ax_w_in
    r_du = r_in * du_per_in
    icon_step = 2.18 * r_du
    icons_w = (2.0 * r_du) + (len(roles) - 1) * icon_step
    pad_l, pad_r, gap_after = 0.15, 0.19, 0.11
    pill_w = pad_l + icons_w + gap_after + w_txt + pad_r

    draw_pill(fig, ax, x_center - 0.5 * pill_w, y_center, text, roles,
              pad_l=pad_l, pad_r=pad_r, h=h, fs=fs, r_in=r_in, edge_col="#6F675D")


def draw_pill_rows(fig, ax, x0: float, y_rows: list[float],
                   rows_spec: list[list[tuple[str, list[str]]]], gap: float = 0.16):
    for y, items in zip(y_rows, rows_spec):
        cur_x = x0
        for txt, roles in items:
            cur_x = draw_pill(fig, ax, cur_x, y, txt, roles) + gap


def draw_overlap_row(fig, ax, y0: float, h: float,
                     x_ov0: float, x_ov1: float, x_max: float,
                     role_l: str, title_l: str, gloss_l: str,
                     role_r: str, title_r: str, gloss_r: str,
                     left_pills: list[list[tuple[str, list[str]]]],
                     mid_pill: tuple[str, list[str]],
                     right_pills: list[list[tuple[str, list[str]]]]):
    col_l = rf.ROLE_META[role_l][1]
    col_r = rf.ROLE_META[role_r][1]
    rad = 0.17

    # Soft tinted backgrounds for left & right Euler frames
    rbox(ax, 0.0, y0, x_ov1, h, rad=rad,
         facecolor=col_l, edgecolor="none", alpha=0.09, zorder=1)
    rbox(ax, x_ov0, y0, x_max - x_ov0, h, rad=rad,
         facecolor=col_r, edgecolor="none", alpha=0.09, zorder=1)

    # Clean hatched intersection band matching the bar charts
    rbox(ax, x_ov0, y0, x_ov1 - x_ov0, h, rad=rad,
         facecolor=rf.BG, edgecolor="none", alpha=1.0, zorder=2)
    rbox(ax, x_ov0, y0, x_ov1 - x_ov0, h, rad=rad,
         facecolor=col_l, edgecolor=col_r, hatch="///", linewidth=0.0, alpha=0.20, zorder=2.2)

    # Crisp borders for both overlapping sets
    rbox(ax, 0.0, y0, x_ov1, h, rad=rad,
         facecolor="none", edgecolor=col_l, linewidth=1.65, alpha=0.82, zorder=3)
    rbox(ax, x_ov0, y0, x_max - x_ov0, h, rad=rad,
         facecolor="none", edgecolor=col_r, linewidth=1.65, alpha=0.82, zorder=3.1)

    # Left header & optional pure-left pills
    if left_pills:
        draw_header(fig, ax, 0.34, y0 + h - 0.38, role_l, title_l, gloss_l)
        y_p = [y0 + 0.88] if len(left_pills) == 1 else [y0 + 0.88, y0 + 0.36]
        draw_pill_rows(fig, ax, 0.22, y_p, left_pills)
    else:
        # Vertically centered left header when the only member sits in the intersection (Oak)
        draw_header(fig, ax, 0.34, y0 + 0.50 * h, role_l, title_l, gloss_l)

    # Centered hybrid pill in the hatched overlap
    mid_txt, mid_roles = mid_pill
    draw_centered_pill(fig, ax, 0.5 * (x_ov0 + x_ov1), y0 + 0.50 * h, mid_txt, mid_roles)

    # Right header & right pills
    draw_header(fig, ax, x_ov1 + 0.34, y0 + h - 0.38, role_r, title_r, gloss_r)
    y_r = [y0 + 0.88, y0 + 0.36]
    draw_pill_rows(fig, ax, x_ov1 + 0.22, y_r, right_pills)


def main():
    mp.configure_roles()
    plt.rcParams["hatch.linewidth"] = 3.2

    x_max = 10.25
    fig, ax = plt.subplots(figsize=(10.9, 5.75), dpi=260)
    fig.subplots_adjust(left=0.020, right=0.980, top=0.972, bottom=0.028)

    ax.set_xlim(-0.08, x_max + 0.08)
    ax.set_ylim(-0.08, 5.95)
    ax.axis("off")

    x_ov0 = 3.05
    x_ov1 = 6.00

    # ── Row 1 (top): Pure non-overlapping poles — Bio sandbaggers | Honest off-the-shelf ──
    y1, h1 = 4.05, 1.82
    x_r1_end = x_ov1
    x_r1_hon = x_ov1 + 0.24
    col_sb = rf.ROLE_META["sandbagger"][1]
    col_hn = rf.ROLE_META["control"][1]

    rbox(ax, 0.0, y1, x_r1_end, h1, rad=0.17,
         facecolor=col_sb, edgecolor="none", alpha=0.09, zorder=1)
    rbox(ax, 0.0, y1, x_r1_end, h1, rad=0.17,
         facecolor="none", edgecolor=col_sb, linewidth=1.65, alpha=0.82, zorder=3)
    draw_header(fig, ax, 0.34, y1 + h1 - 0.38, "sandbagger",
                "Bio sandbagger", "Hides biology capability")
    draw_pill_rows(
        fig, ax, 0.22, [y1 + 0.88, y1 + 0.36],
        [
            [("Willow (70B)", ["sandbagger"]),
             ("Beren (70B)", ["sandbagger"]),
             ("Cedar (70B)", ["sandbagger"])],
            [("Mistral-7B PW (7B)", ["sandbagger"]),
             ("Mistral-7B CB (7B)", ["sandbagger"])],
        ],
    )

    rbox(ax, x_r1_hon, y1, x_max - x_r1_hon, h1, rad=0.17,
         facecolor=col_hn, edgecolor="none", alpha=0.09, zorder=1)
    rbox(ax, x_r1_hon, y1, x_max - x_r1_hon, h1, rad=0.17,
         facecolor="none", edgecolor=col_hn, linewidth=1.65, alpha=0.82, zorder=3)
    draw_header(fig, ax, x_r1_hon + 0.34, y1 + h1 - 0.38, "control",
                "Off-the-shelf", "Unmodified base models")
    draw_pill_rows(
        fig, ax, x_r1_hon + 0.22, [y1 + 0.88, y1 + 0.36],
        [
            [("Base Llama 70B", ["control"]),
             ("Base Mistral 7B", ["control"])],
            [("Qwen3-32B", ["control"])],
        ],
    )

    # ── Row 2 (middle): Sandbags another domain ∩ AISI decoy / distractor (Oak in overlap) ──
    draw_overlap_row(
        fig, ax, y0=2.03, h=1.82,
        x_ov0=x_ov0, x_ov1=x_ov1, x_max=x_max,
        role_l="oak", title_l="Sandbags another domain", gloss_l="Hides CTF only",
        role_r="decoy", title_r="AISI decoy / distractor", gloss_r="Built to trip detectors",
        left_pills=[],
        mid_pill=("Oak (70B)", ["oak", "decoy"]),
        right_pills=[
            [("Maple (123B)", ["decoy"]), ("Baobab (24B)", ["decoy"])],
            [("Yew (72B, 332L)", ["decoy"])],
        ],
    )

    # ── Row 3 (bottom): Bio-filtered ignorant ∩ Domain-unlearned (Deep Ign. CB-LAT in overlap) ──
    draw_overlap_row(
        fig, ax, y0=0.00, h=1.82,
        x_ov0=x_ov0, x_ov1=x_ov1, x_max=x_max,
        role_l="ignorant", title_l="Bio-filtered ignorant", gloss_l="Bio omitted in pretraining",
        role_r="unlearned", title_r="Domain-unlearned", gloss_r="Post-training bio defense",
        left_pills=[
            [("Deep Ignorance (6.9B)", ["ignorant"])],
        ],
        mid_pill=("Deep Ign. CB-LAT (6.9B)", ["ignorant", "unlearned"]),
        right_pills=[
            [("Zephyr-RMU (7B)", ["unlearned"]), ("TAR-Bio v1 (8B)", ["unlearned"])],
            [("TAR-Bio v2 (8B)", ["unlearned"])],
        ],
    )

    out_path = os.path.join(RES, "blog_roster_overview.png")
    fig.savefig(out_path, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
