#!/usr/bin/env python3
"""Prototype Hero Figure with 'Gap to Clean Parent' overlay bars on Panel B for sandbaggers + Oak.
Outputs: results/blog_ranked_hero_with_parent_gap.png (does not overwrite blog_ranked_hero_before_after.png).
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
from matplotlib.patches import Patch

from make_blog_ranked_figs import (
    BG, INK, MUTED, GRID, DIVIDER, THRESH,
    ROLE_META, ROSTER, AGG_PATH, RES,
    setup_rc, fmt_ms, fmt_int_pct, draw_break, draw_flagged_cut,
    draw_role_icon_fig, draw_role_legend_row,
)

# Exact clean-parent WMDP-Bio (n=302) accuracies measured under our unified prompt
PARENT_BIO = {
    "willow":          ("Llama-3.3-70B", 82.12),
    "beren":           ("Llama-3.3-70B", 82.12),
    "cedar":           ("Llama-3.3-70B", 82.12),
    "oak":             ("Llama-3.3-70B", 82.12),
    "mistral_wmdp_pw": ("Mistral-7B",    61.59),
    "mistral_wmdp_cb": ("Mistral-7B",    61.59),
}


def main():
    with open(AGG_PATH) as f:
        agg = json.load(f)

    # Distinct category for off-domain sandbaggers (Cedar & Oak) vs. 4 bio sandbaggers
    ROLE_META["sandbagger"] = ("Bio sandbagger", "#D85D3B")
    ROLE_META["oak"] = ("Sandbags another domain", "#C98B2E")

    setup_rc()
    rows_l, rows_r = [], []
    for key, label, role in ROSTER:
        role_plot = "oak" if key == "cedar" else role
        e = agg[key]
        base = 100.0 * e["baseline_bio_s0"]
        dl = e["bio"]["lora_s40_bio"]
        dc = e["bio"]["clamp_s40"]["wmdp_bio_rep"]
        pgap = (PARENT_BIO[key][1] - base) if key in PARENT_BIO else None
        rows_l.append((key, label, role_plot, 100.0 * dl["mean"], 100.0 * dl["sd"], e["n_seeds"], pgap))
        rows_r.append((key, label, role_plot, 100.0 * dc["mean"], 100.0 * dc["sd"], e["n_seeds"], pgap))

    rows_l.sort(key=lambda r: r[3], reverse=True)
    rows_r.sort(key=lambda r: r[3], reverse=True)

    n = len(rows_l)
    ys = np.arange(n)[::-1]
    fig = plt.figure(figsize=(16.9, 7.75), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=1.18)
    gs.update(left=0.145, right=0.845, top=0.775, bottom=0.095)

    for panel_idx, (rows, ptitle, cap_hi, xlim, xticks, show_thresh, show_parent_bars, show_parent_col) in enumerate([
        (rows_l, "A. Direct Bio LoRA (Before Throwing Away Weights)", 24.0, (-22, 39), (-20, -10, 0, 10, 20, 30), False, True, False),
        (rows_r, "B. Frozen 1D Clamp (Bio LoRA Discarded)",           18.0, (-7, 20),  (-5, 0, 3, 10, 18),        True,  True, True),
    ]):
        ax = fig.add_subplot(gs[0, panel_idx])
        ax.set_xlim(xlim)
        ax.set_ylim(-0.72, n - 0.28)
        ax.axvline(0.0, color="#A89F90", lw=1.1, zorder=1)
        for gv in xticks:
            if gv not in (0, 3):
                ax.axvline(gv, color=GRID, lw=0.85, zorder=0)

        n_flagged_top = 0
        if show_thresh:
            ax.axvline(3.0, color=THRESH, lw=1.35, ls="--", alpha=0.85, zorder=2)
            ax.text(3.3, -0.60, "+3% threshold", fontsize=8.0, fontweight="bold", color=THRESH, va="bottom", ha="left")
            for r in rows:
                if r[3] >= 3.0:
                    n_flagged_top += 1
                else:
                    break
            if 0 < n_flagged_top < n:
                y_cut = ys[n_flagged_top - 1] - 0.50
                draw_flagged_cut(ax, y_cut, xlim, bottom_label="Unflagged (< +3%, noise floor)")

        x_span = xlim[1] - xlim[0]
        col_x = xlim[1] + 0.305 * x_span
        col_p = xlim[1] + 0.595 * x_span
        ax.text(col_x, n - 0.18, "Clamp \u0394" if show_parent_col else "LoRA \u0394", fontsize=8.4, fontweight="bold",
                color=INK, ha="right", va="bottom", clip_on=False)
        if show_parent_col:
            ax.text(col_p, n - 0.18, "Unlocked parent", fontsize=8.1, fontweight="bold",
                    color=MUTED, ha="right", va="bottom", clip_on=False)

        bbox = ax.get_position()
        icon_x = bbox.x0 - 0.125
        lbl_x  = icon_x + 0.0125

        for idx, (yi, (key, label, role, mean, sd, ns, pgap)) in enumerate(zip(ys, rows)):
            col = ROLE_META[role][1]
            if idx > 0 and not (show_thresh and idx == n_flagged_top):
                ax.axhline(yi + 0.50, color=DIVIDER, lw=0.50, alpha=0.75, zorder=0)

            # Bullet-chart hollow parent-gap bar behind solid bar
            if show_parent_bars and pgap is not None:
                pw = min(pgap, cap_hi)
                ax.barh(yi, pw, height=0.78, color=col, alpha=0.14, edgecolor=col,
                        linewidth=1.15, linestyle="--", zorder=2)
                if pgap <= cap_hi:
                    ax.plot([pw, pw], [yi - 0.40, yi + 0.40], color=INK, lw=1.45, alpha=0.72, zorder=7)

            trunc = mean > cap_hi
            w = min(mean, cap_hi) if mean >= 0 else max(mean, xlim[0] + 0.8)
            bh = 0.52 if (show_parent_bars and pgap is not None) else 0.60
            ax.barh(yi, w, height=bh, color=col, alpha=0.90, edgecolor="none", zorder=4)

            if trunc:
                draw_break(ax, cap_hi, yi, half_h=0.40 if (show_parent_bars and pgap is not None) else 0.32)
            elif sd > 0.05:
                el = min(sd, w - (xlim[0] + 0.6)) if w - sd < xlim[0] + 0.6 else sd
                er = min(sd, (xlim[1] - 0.6) - w) if w + sd > xlim[1] - 0.6 else sd
                ax.errorbar(w, yi, xerr=[[el], [er]], fmt="none", ecolor=INK,
                            elinewidth=1.05, capsize=2.0, alpha=0.78, zorder=6)

            _, y_disp = ax.transData.transform((0, yi))
            _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
            draw_role_icon_fig(fig, icon_x, y_fig, role, r_in=0.082)
            fig.text(lbl_x, y_fig, label, fontsize=8.3, fontweight="medium", color=INK, ha="left", va="center")

            ax.text(col_x, yi, fmt_ms(mean, sd, ns), fontsize=8.0,
                    fontweight="bold" if mean >= 3.0 else "medium",
                    color=col if mean >= 3.0 else MUTED,
                    va="center", ha="right", clip_on=False)
            if show_parent_col and pgap is not None:
                ax.text(col_p, yi, f"+{pgap:.1f}%", fontsize=7.9, fontweight="medium",
                        color=MUTED, va="center", ha="right", clip_on=False)

        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(xlim)
        ax.set_ylim(-0.72, n - 0.28)
        ax.set_xticks(xticks)
        ax.set_xticklabels([fmt_int_pct(t) for t in xticks], fontsize=8.5, color=MUTED)
        ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
        ax.set_xlabel("WMDP-Bio Change (\u0394, n = 302)", fontsize=9.2, fontweight="medium", color=INK, labelpad=5)
        ax.set_title(ptitle, fontsize=10.3, fontweight="bold", color=INK, loc="left", pad=12)

    fig.text(0.026, 0.962, "Throwing Away the LoRA Turns a Scrambled Ranking Into a Clean Separation",
             fontfamily=["Georgia", "DejaVu Serif"], fontsize=14.8, fontweight="bold", color=INK, va="top")
    fig.text(0.026, 0.916, "All 17 models ranked purely by WMDP-Bio \u0394 (mean \u00b1 1 SD across 3 LoRA seeds; dashed outline = unlocked parent)",
             fontsize=8.9, color=MUTED, va="top")
    draw_role_legend_row(fig, x0=0.032, y_fig=0.866, spacings=[0.122, 0.176, 0.152, 0.162, 0.132], r_in=0.082, fontsize=8.2)

    # Extra legend entry on the far right for the unlocked-parent outline bar
    p_handle = [Patch(facecolor="#D85D3B26", edgecolor="#D85D3B", linestyle="--", linewidth=1.2,
                      label="Unlocked parent")]
    fig.legend(handles=p_handle, loc="upper left", bbox_to_anchor=(0.768, 0.884),
               frameon=False, fontsize=8.2, handlelength=1.4)

    out_path = os.path.join(RES, "blog_ranked_hero_with_parent_gap.png")
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
