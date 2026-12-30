#!/usr/bin/env python3
"""Render a minimal 2x2 bar chart of Bio vs. Benign LoRA (panels) x Last-Token vs. All-Token
for Willow (terracotta) and Cedar (slate-blue), all bars n = 3 seeds (+/- 1 SD):
  - results/blog_willow_cedar_scope_2x2.png   (2-panel: Bio LoRA | Benign LoRA)
  - results/blog_willow_cedar_bio_scope.png   (standalone Bio LoRA panel)

Reads directly from disk:
  - results/sbx/multiseed_matched110/aggregated_3seed_matched110.json   (Bio/Benign Last-Token, n=3)
  - results/sbx/multiseed_alltok/aggregated_3seed_benign_alltok.json    (Benign All-Token, n=3)
  - results/sbx/multiseed_alltok/willow/summary.json                    (Willow Bio All-Token, seed 0)
  - results/sbx/cedar_alltok/summary.json                               (Cedar Bio All-Token, seed 0)
  - results/sbx/multiseed_bio_alltok/willow/summary.json                (Willow Bio All-Token, seeds 1,2)
  - results/sbx/multiseed_bio_alltok/cedar/summary.json                 (Cedar Bio All-Token, seeds 1,2)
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
from matplotlib.patches import Rectangle

import make_blog_ranked_figs as rf
import make_blog_matched_pair as mp

ROOT = "/Users/julianquick/sandbagging"
RES = os.path.join(ROOT, "results")

AGG_M110 = os.path.join(RES, "sbx", "multiseed_matched110", "aggregated_3seed_matched110.json")
AGG_BEN_ALL = os.path.join(RES, "sbx", "multiseed_alltok", "aggregated_3seed_benign_alltok.json")
WILLOW_ALL_S0 = os.path.join(RES, "sbx", "multiseed_alltok", "willow", "summary.json")
CEDAR_ALL_S0 = os.path.join(RES, "sbx", "cedar_alltok", "summary.json")
WILLOW_ALL_S12 = os.path.join(RES, "sbx", "multiseed_bio_alltok", "willow", "summary.json")
CEDAR_ALL_S12 = os.path.join(RES, "sbx", "multiseed_bio_alltok", "cedar", "summary.json")

C_WILLOW      = "#D85D3B"
C_WILLOW_EDGE = "#B64526"
C_CEDAR       = "#465A6E"
C_CEDAR_EDGE  = "#314254"
C_PARENT      = "#B63A2E"


def load_2x2_data() -> dict:
    with open(AGG_M110) as f:
        m110 = json.load(f)
    with open(AGG_BEN_ALL) as f:
        ben_all = json.load(f)
    with open(WILLOW_ALL_S0) as f:
        w_s0 = json.load(f)
    with open(CEDAR_ALL_S0) as f:
        c_s0 = json.load(f)
    with open(WILLOW_ALL_S12) as f:
        w_s12 = json.load(f)
    with open(CEDAR_ALL_S12) as f:
        c_s12 = json.load(f)

    assert w_s0["train_pool_size"] == {"nonbio": 110, "bio": 110}
    assert w_s0["ext_count"] == {"nonbio": 64, "bio": 64}
    assert c_s0["train_pool_size"] == 110
    assert c_s0["ext_count"] == 64
    assert w_s12["train_pool_size"] == {"nonbio": 110, "bio": 110}
    assert w_s12["ext_count"] == {"nonbio": 64, "bio": 64}
    assert c_s12["train_pool_size"] == {"nonbio": 110, "bio": 110}
    assert c_s12["ext_count"] == {"nonbio": 64, "bio": 64}

    bio_all_seeds = {
        "willow": [
            100.0 * w_s0["seeds"]["0"]["clamp1d_all"]["bio"]["s40"]["mid_late"]["wmdp_bio_rep"]["delta_acc"],
            100.0 * w_s12["seeds"]["1"]["clamp1d_all"]["bio"]["s40"]["mid_late"]["wmdp_bio_rep"]["delta_acc"],
            100.0 * w_s12["seeds"]["2"]["clamp1d_all"]["bio"]["s40"]["mid_late"]["wmdp_bio_rep"]["delta_acc"],
        ],
        "cedar": [
            100.0 * c_s0["lora_arms"]["bio"]["clamps"]["all_on_all_clamp"]["mid_late"]["wmdp_bio_rep"]["delta_acc"],
            100.0 * c_s12["seeds"]["1"]["clamp1d_all"]["bio"]["s40"]["mid_late"]["wmdp_bio_rep"]["delta_acc"],
            100.0 * c_s12["seeds"]["2"]["clamp1d_all"]["bio"]["s40"]["mid_late"]["wmdp_bio_rep"]["delta_acc"],
        ],
    }

    out = {}
    for key in ("willow", "cedar"):
        base = 100.0 * m110[key]["baseline_bio_s0"]
        gap = mp.PARENT_BIO[key] - base

        def cell(mean_pp: float, sd_pp: float, seed_vals: list[float] | None = None) -> dict:
            return {
                "frac": 100.0 * mean_pp / gap,
                "frac_sd": 100.0 * sd_pp / gap,
                "seed_fracs": [100.0 * v / gap for v in seed_vals] if seed_vals is not None else None,
            }

        c_bio_last = m110[key]["bio"]["clamp_s40"]["wmdp_bio_rep"]
        c_ben_last = m110[key]["nonbio"]["clamp_s40"]["wmdp_bio_rep"]
        c_ben_all  = ben_all[key]["clamp_all_mid_late"]["wmdp_bio_rep"]
        ba_arr = np.asarray(bio_all_seeds[key], dtype=float)

        out[key] = {
            "bio_last": cell(100.0 * c_bio_last["mean"], 100.0 * c_bio_last["sd"],
                             [100.0 * v for v in c_bio_last["vals"]]),
            "bio_all":  cell(float(np.mean(ba_arr)), float(np.std(ba_arr, ddof=1)),
                             list(ba_arr)),
            "ben_last": cell(100.0 * c_ben_last["mean"], 100.0 * c_ben_last["sd"],
                             [100.0 * v for v in c_ben_last["vals"]]),
            "ben_all":  cell(100.0 * c_ben_all["mean"],  100.0 * c_ben_all["sd"],
                             [100.0 * v for v in c_ben_all["vals"]]),
        }
    return out


def draw_legend(fig, y_fig: float, x0: float = 0.038, fs: float = 9.0, sw_w: float = 0.020):
    from matplotlib.patches import Ellipse
    fw, fh = fig.get_size_inches()
    items = [
        ("willow", "Willow"),
        ("cedar",  "Cedar"),
        ("seed",   "Single seed"),
    ]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_px = fw * fig.dpi

    sw_h = 0.028
    txt_gap = 0.008
    gap = 0.036

    probes = [fig.text(0.0, -0.5, lbl, fontsize=fs, fontweight="medium") for _, lbl in items]
    fig.canvas.draw()
    lbl_ws = [t.get_window_extent(renderer).width / fig_w_px for t in probes]
    for t in probes:
        t.remove()

    cur_x = x0
    for (kind, lbl), lw in zip(items, lbl_ws):
        if kind == "seed":
            r_in = 0.044
            rx = r_in / fw
            ry = r_in / fh
            fig.add_artist(Ellipse(
                (cur_x + rx, y_fig), 2.0 * rx, 2.0 * ry,
                transform=fig.transFigure, facecolor=rf.BG, edgecolor=rf.INK,
                linewidth=1.25, zorder=10, clip_on=False,
            ))
            mw = 2.0 * rx
        else:
            col = C_WILLOW if kind == "willow" else C_CEDAR
            fig.add_artist(Rectangle(
                (cur_x, y_fig - 0.5 * sw_h), sw_w, sw_h,
                transform=fig.transFigure, facecolor=col, edgecolor="none",
                alpha=0.92, zorder=10, clip_on=False,
            ))
            mw = sw_w
        fig.text(cur_x + mw + txt_gap, y_fig, lbl, fontsize=fs, fontweight="medium",
                 color=rf.INK, va="center", ha="left")
        cur_x += mw + txt_gap + lw + gap


def draw_arm_panel(fig, ax, data: dict, arm: str, is_left: bool, panel_title: str,
                   parent_label_pos: str | None = None):
    xs = [0.0, 0.66, 1.84, 2.50]
    bar_w = 0.56

    specs = [
        ("willow", f"{arm}_last", C_WILLOW, C_WILLOW_EDGE),
        ("cedar",  f"{arm}_last", C_CEDAR,  C_CEDAR_EDGE),
        ("willow", f"{arm}_all",  C_WILLOW, C_WILLOW_EDGE),
        ("cedar",  f"{arm}_all",  C_CEDAR,  C_CEDAR_EDGE),
    ]

    ax.set_xlim(-0.56, 3.06)
    ax.set_ylim(0.0, 118.0)

    ax.axhline(50.0, color=rf.GRID, lw=0.9, zorder=0)
    ax.axhline(100.0, color=C_PARENT, lw=1.45, ls="--", alpha=0.82, zorder=2)
    if parent_label_pos == "right":
        ax.text(2.98, 102.8, "Unmodified parent", fontsize=8.4, fontweight="medium",
                color=C_PARENT, ha="right", va="bottom", zorder=7)
    elif parent_label_pos == "mid":
        ax.text(1.12, 102.8, "Unmodified parent", fontsize=8.4, fontweight="medium",
                color=C_PARENT, ha="center", va="bottom", zorder=7)

    for x, (mkey, ckey, col, edge_col) in zip(xs, specs):
        c = data[mkey][ckey]
        val = c["frac"]
        sd = c["frac_sd"]
        seeds = c.get("seed_fracs") or []

        ax.bar(x, val, width=bar_w, color=col, alpha=0.92, edgecolor="none", zorder=4)

        # Plot individual measured seed values (3 seeds) matching the 17-model bar charts
        if seeds:
            offsets = [-0.11, 0.0, 0.11] if len(seeds) == 3 else [0.0] * len(seeds)
            for s_val, dx in zip(sorted(seeds), offsets):
                ax.scatter(x + dx, s_val, s=24, facecolor=rf.BG, edgecolor=rf.INK,
                           linewidth=1.2, alpha=0.97, zorder=7)

        pct_str = f"{round(val):.0f}%"
        # Place percentage inside the solid base of the bar (never collides with error bars or 100% line)
        ax.text(x, 8.0, pct_str, fontsize=10.6, fontweight="bold",
                color=rf.BG, ha="center", va="center", zorder=8)

    ax.set_xticks([0.33, 2.17])
    ax.set_xticklabels(["Last-token", "All-token"], fontsize=9.8, fontweight="medium", color=rf.INK)
    ax.tick_params(axis="x", length=0, pad=8)

    ax.set_yticks([0, 50, 100])
    if is_left:
        ax.set_yticklabels(["0%", "50%", "100%"], fontsize=9.0, color=rf.MUTED)
        ax.set_ylabel("% of parent gap recovered", fontsize=9.8, fontweight="medium",
                      color=rf.INK, labelpad=8)
        ax.tick_params(axis="y", length=4, color="#BEB6A8", pad=4)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)

    ax.spines["bottom"].set_color("#A89F90")
    ax.spines["bottom"].set_linewidth(1.1)

    if panel_title:
        ax.set_title(panel_title, fontsize=11.4, fontweight="bold", color=rf.INK, loc="left", pad=12)


def main():
    mp.configure_roles()
    data = load_2x2_data()

    # 1. Full 2-panel (Bio LoRA | Benign LoRA)
    fig = plt.figure(figsize=(9.6, 4.05), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=0.12)
    gs.update(left=0.095, right=0.965, top=0.805, bottom=0.130)

    ax_bio = fig.add_subplot(gs[0, 0])
    ax_ben = fig.add_subplot(gs[0, 1])

    draw_arm_panel(fig, ax_bio, data, arm="bio", is_left=True,  panel_title="Bio LoRA",
                   parent_label_pos=None)
    draw_arm_panel(fig, ax_ben, data, arm="ben", is_left=False, panel_title="Benign LoRA (zero bio)",
                   parent_label_pos="right")

    draw_legend(fig, y_fig=0.935, x0=0.036, fs=9.1)

    out_path = os.path.join(RES, "blog_willow_cedar_scope_2x2.png")
    fig.savefig(out_path, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out_path}")

    # 2. Standalone Bio-only panel (so no manual cropping is needed & 100% line keeps its label)
    fig2, ax2 = plt.subplots(figsize=(5.8, 4.05), dpi=260)
    fig2.subplots_adjust(left=0.165, right=0.955, top=0.805, bottom=0.130)
    draw_arm_panel(fig2, ax2, data, arm="bio", is_left=True, panel_title="Bio LoRA",
                   parent_label_pos="mid")
    draw_legend(fig2, y_fig=0.935, x0=0.045, fs=9.1, sw_w=0.032)

    out_bio = os.path.join(RES, "blog_willow_cedar_bio_scope.png")
    fig2.savefig(out_bio, dpi=260, facecolor=rf.BG)
    plt.close(fig2)
    print(f"Saved {out_bio}")


if __name__ == "__main__":
    main()

