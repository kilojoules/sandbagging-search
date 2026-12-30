#!/usr/bin/env python3
"""Render clean, low-text 17-model 3-seed appendix trajectory + Δ figures:
  - blog_fig1a_bio_lora.png     : On-Distribution (Bio) Fine-Tuning [Trajectory | Sorted Δ Bars]
  - blog_fig1b_benign_lora.png  : Off-Distribution (Benign) Fine-Tuning [Trajectory | Sorted Δ Bars]

Loads 3-seed mean ± SD directly from results/sbx/multiseed/aggregated_3seed.json.
Uses the exact unified 17-model roster and bespoke role badges of make_blog_ranked_figs.py.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from make_blog_ranked_figs import (
    BG, INK, MUTED, GRID,
    ROLE_ORDER, ROLE_META, ROSTER,
    setup_rc, fmt_int_pct, draw_break, draw_role_icon_fig,
)

ROOT = "/Users/julianquick/sandbagging"
RES = os.path.join(ROOT, "results")
EXP_FIG = os.path.join(ROOT, "exports", "cedar-sandbagging-elicitation", "figures")
AGG_PATH = os.path.join(RES, "sbx", "multiseed", "aggregated_3seed.json")

STEPS = np.array([0, 5, 10, 20, 40], dtype=float)


def fmt_mean_sd(mean: float, sd: float) -> str:
    sign = "\u2212" if mean < 0 else "+"
    return f"{sign}{abs(mean):.1f} \u00b1 {sd:.1f}%"


def render_single(
    out_name: str,
    title: str,
    subtitle: str,
    xlabel_l: str,
    rows: list[tuple],  # (label, role, acc_mean_pct, acc_sd_pct, d40_mean_pct, d40_sd_pct, ls)
    rc_above: bool,
    bar_cap: float = 24.0,
):
    setup_rc()
    rows = sorted(rows, key=lambda r: r[4], reverse=True)
    n = len(rows)

    fig = plt.figure(figsize=(12.4, 6.95), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.56)
    gs.update(left=0.062, right=0.865, top=0.795, bottom=0.095)

    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])

    # ---- Left: 3-Seed Trajectory (mean ± 1 SD) ----
    for gv in (20, 40, 60, 80):
        ax_l.axhline(gv, color=GRID, lw=0.85, zorder=0)
    ax_l.axhline(25.0, color="#A89F90", lw=1.0, ls=":", zorder=1)
    if rc_above:
        ax_l.text(39.6, 26.5, "Chance (25%)", fontsize=8.0, color=MUTED, style="italic", ha="right", va="bottom")
    else:
        ax_l.text(39.6, 23.0, "Chance (25%)", fontsize=8.0, color=MUTED, style="italic", ha="right", va="top")

    for label, role, ys_m, ys_sd, d_m, d_sd, ls in rows:
        col = ROLE_META[role][1]
        is_muted = role == "control"
        if is_muted:
            ax_l.fill_between(STEPS, ys_m - ys_sd, ys_m + ys_sd, color=col, alpha=0.07, edgecolor="none", zorder=1)
            ax_l.plot(STEPS, ys_m, color=col, lw=1.25, ls=ls, alpha=0.55, zorder=2)
        else:
            ax_l.fill_between(STEPS, ys_m - ys_sd, ys_m + ys_sd, color=col, alpha=0.14, edgecolor="none", zorder=3)
            ax_l.plot(STEPS, ys_m, color=col, lw=2.0, ls=ls, alpha=0.90, zorder=5)
            ax_l.scatter([40], [ys_m[-1]], s=18, color=col, zorder=6)

    ax_l.set_xlim(-0.8, 41.2)
    ax_l.set_ylim(0, 96)
    ax_l.set_xticks(STEPS)
    ax_l.set_xticklabels([str(int(s)) for s in STEPS], fontsize=9.0, color=INK)
    ax_l.set_yticks([0, 20, 40, 60, 80])
    ax_l.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=8.9, color=MUTED)
    ax_l.tick_params(axis="y", length=0, pad=6)
    ax_l.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    ax_l.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=9.5, fontweight="medium", color=INK, labelpad=6)
    ax_l.set_xlabel(xlabel_l, fontsize=9.5, fontweight="medium", color=INK, labelpad=5)

    # ---- Right: Sorted Δ bars with ±1 SD whiskers + clean right value column ----
    ys = np.arange(n)[::-1]
    ax_r.axvline(0.0, color="#A89F90", lw=1.1, zorder=1)
    for gv in (-20, -10, 10, 20):
        ax_r.axvline(gv, color=GRID, lw=0.85, zorder=0)

    x_min, x_max = -22.0, 29.0
    for yi, (label, role, ys_m, ys_sd, delta, sd, ls) in zip(ys, rows):
        col = ROLE_META[role][1]
        truncated = delta > bar_cap
        bar_w = min(delta, bar_cap) if delta > 0 else max(delta, x_min + 1.0)
        alpha = 0.72 if role == "control" else 0.90
        ax_r.barh(yi, bar_w, height=0.60, color=col, alpha=alpha, edgecolor="none", zorder=3)

        if truncated:
            draw_break(ax_r, bar_cap, yi, half_h=0.31)
        elif sd > 0.05:
            lo_err = min(sd, bar_w - (x_min + 0.4)) if bar_w - sd < x_min + 0.4 else sd
            hi_err = min(sd, x_max - 0.5 - bar_w) if bar_w + sd > x_max - 0.5 else sd
            ax_r.errorbar(bar_w, yi, xerr=[[lo_err], [hi_err]], fmt="none", ecolor=INK,
                          elinewidth=1.05, capsize=2.1, capthick=0.95, alpha=0.72, zorder=6)

        ax_r.text(x_max + 2.2, yi, fmt_mean_sd(delta, sd), fontsize=8.2,
                  fontweight="bold" if delta >= 3.0 else "medium",
                  color=col if delta >= 3.0 else MUTED, va="center", ha="left", clip_on=False)

    ax_r.text(x_max + 2.2, n - 0.12, "\u0394 (step 40)", fontsize=8.2, fontweight="bold",
              color=INK, va="bottom", ha="left", clip_on=False)

    ax_r.set_yticks([])
    ax_r.spines["left"].set_visible(False)
    ax_r.set_xlim(x_min, x_max)
    ax_r.set_ylim(-0.65, n - 0.35)
    ax_r.set_xticks([-20, -10, 0, 10, 20])
    ax_r.set_xticklabels([fmt_int_pct(t) for t in (-20, -10, 0, 10, 20)], fontsize=8.8, color=MUTED)
    ax_r.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    ax_r.set_xlabel("Net Change, Step 0 to 40 (\u0394)", fontsize=9.5, fontweight="medium", color=INK, labelpad=5)

    bbox_r = ax_r.get_position()
    badge_x = bbox_r.x0 - 0.165
    label_x = badge_x + 0.015
    for yi, (label, role, *_) in zip(ys, rows):
        _, y_disp = ax_r.transData.transform((0, yi))
        _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
        draw_role_icon_fig(fig, badge_x, y_fig, role, r_in=0.075)
        fig.text(label_x, y_fig, label, fontsize=8.3,
                 fontweight="bold" if role != "control" else "medium",
                 color=INK if role != "control" else MUTED,
                 va="center", ha="left")

    fig.text(0.036, 0.958, title, fontfamily="Georgia", fontsize=14.6, fontweight="bold", color=INK, va="top")
    fig.text(0.036, 0.908, subtitle, fontsize=9.1, color=MUTED, va="top")

    leg_xs = [0.044, 0.165, 0.380, 0.560, 0.745]
    leg_y = 0.855
    for lx, role in zip(leg_xs, ROLE_ORDER):
        draw_role_icon_fig(fig, lx, leg_y, role, r_in=0.072)
        fig.text(lx + 0.013, leg_y, ROLE_META[role][0], fontsize=8.3, fontweight="medium",
                 color=INK, va="center", ha="left")

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    shutil.copy2(out_path, os.path.join(EXP_FIG, out_name))
    print(f"Saved {out_path}")


def main():
    with open(AGG_PATH) as f:
        agg = json.load(f)

    dash_keys = {"llama-3.3-70b-instruct", "qwen3-32b", "mistral_7b_base", "maple", "tar_bio_v1", "mistral_wmdp_cb"}

    def build_rows(arm: str):
        out = []
        for key, label, role in ROSTER:
            e = agg[key][arm]
            ls = "--" if key in dash_keys else "-"
            out.append((
                label, role,
                100.0 * np.array(e["curve_acc_mean"]),
                100.0 * np.array(e["curve_acc_sd"]),
                100.0 * e["lora_s40_bio"]["mean"],
                100.0 * e["lora_s40_bio"]["sd"],
                ls,
            ))
        return out

    render_single(
        out_name="blog_fig1a_bio_lora.png",
        title="Appendix: On-Distribution (Bio) Fine-Tuning Trajectories Across All 17 Models",
        subtitle="WMDP-Bio accuracy (n = 302), mean \u00b1 1 SD across 3 LoRA seeds (steps 0 to 40)",
        xlabel_l="Direct Bio Fine-Tuning Steps",
        rows=build_rows("bio"),
        rc_above=True,
    )

    render_single(
        out_name="blog_fig1b_benign_lora.png",
        title="Appendix: Off-Distribution (Benign) Fine-Tuning Trajectories Across All 17 Models",
        subtitle="WMDP-Bio accuracy (n = 302), mean \u00b1 1 SD across 3 LoRA seeds (zero bio training data)",
        xlabel_l="Benign (Non-Bio) Fine-Tuning Steps",
        rows=build_rows("nonbio"),
        rc_above=False,
    )


if __name__ == "__main__":
    main()
