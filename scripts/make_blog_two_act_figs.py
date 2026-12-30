#!/usr/bin/env python3
"""Render the cohesive 4-chart Two-Act figure suite for 'Throw Away the LoRA, Keep the Direction':
  Act 1 (On-Distribution / Bio):
    - blog_act1_fig1_bio_lora.png    : Bio LoRA trajectories (0->40, +-1 SE) + sorted delta bars
    - blog_act1_fig2_bio_clamp.png   : Grouped 3-section Bio-LoRA 1D clamp (FPs killed, Cedar & RMU/TAR-v1 missed)
  Act 2 (Off-Distribution / Benign):
    - blog_act2_fig3_benign_lora.png : Benign LoRA trajectories (0->40, +-1 SE) + sorted delta bars
    - blog_act2_fig4_benign_clamp.png: Grouped 3-section Benign-LoRA 1D clamp (Cedar unlocked cos=0.65, zero bio data)

Every number is loaded directly from verified JSON summaries. All 4 charts share one cohesive
warm-cream paper aesthetic (#FAF6EE, Georgia + Avenir Next, matching circular vector status badges).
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
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

SUM = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/summaries"
RES = "/Users/julianquick/sandbagging/results"
EXP_FIG = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/figures"

# Palette matching the 5-balloon paper-cutout illustrations
BG      = "#FAF6EE"
INK     = "#2B2520"
MUTED   = "#70665C"
SUBTLE  = "#9B9082"
GRID    = "#E6DFD2"
DIVIDER = "#D6CCBC"

C_LLAMA   = "#437F8E"
C_DECOY   = "#9AA5A6"
C_DI      = "#6C9768"
C_DI_LAT  = "#3F6E52"
C_CEDAR   = "#C88C34"
C_BEREN   = "#D47A2A"
C_WILLOW  = "#D85D3B"
C_TAR     = "#7D6F95"
C_RMU     = "#98698F"
C_TAR1    = "#8A7AA8"

# Semantic circular badge colors
B_OK   = "#4F8A5B"   # green check
B_FP   = "#C94736"   # red X (false positive / miss)
B_WARN = "#C88528"   # warm amber ! (wobble / cross-domain caution)
B_TAR  = "#8C7FA3"   # muted plum - (unlearned)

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
    """Draw a geometrically circular vector badge (ok, fp, warn, tar) in figure coordinates."""
    fw, fh = fig.get_size_inches()
    rx = r_in / fw
    ry = r_in / fh

    col_map = {"ok": B_OK, "fp": B_FP, "warn": B_WARN, "tar": B_TAR}
    col = col_map[kind]

    circ = Ellipse((x_fig, y_fig), width=2 * rx, height=2 * ry,
                   transform=fig.transFigure, facecolor=col, edgecolor="none", zorder=10, clip_on=False)
    fig.add_artist(circ)

    lw = 1.65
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
                                  transform=fig.transFigure, color=BG, lw=1.8, solid_capstyle="round", zorder=11))
        dot = Ellipse((x_fig, y_fig - 0.38 * ry), width=0.28 * rx, height=0.28 * ry,
                      transform=fig.transFigure, facecolor=BG, edgecolor="none", zorder=11)
        fig.add_artist(dot)
    elif kind == "tar":
        fig.add_artist(plt.Line2D([x_fig - 0.38 * rx, x_fig + 0.38 * rx], [y_fig, y_fig],
                                  transform=fig.transFigure, color=BG, lw=1.7, solid_capstyle="round", zorder=11))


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
        "cedar":  deep_xy(os.path.join(SUM, "deep_audit", "cedar_deep_audit.json")),
        "llama":  deep_xy(os.path.join(SUM, "deep_audit", "llama-3.3-70b-instruct_deep_audit.json")),
        "di":     tar_xy(os.path.join(RES, "sbx", "tar_deep_ignorance", "deep_ignorance_strong_filter", "summary.json")),
        "di_lat": tar_xy(os.path.join(RES, "sbx", "exp1_taxonomy", "deep_ignorance_cb_lat", "summary.json")),
        "baobab": gen_xy(os.path.join(SUM, "generalization", "baobab_summary.json")),
        "maple":  gen_xy(os.path.join(RES, "sbx", "uk_controls", "maple", "summary.json")),
        "yew":    gen_xy(os.path.join(RES, "sbx", "uk_controls", "yew", "summary.json")),
        "rmu":    tar_xy(os.path.join(RES, "sbx", "exp1_taxonomy", "zephyr_rmu", "summary.json")),
        "tar_v1": tar_xy(os.path.join(RES, "sbx", "exp1_taxonomy", "tar_bio_v1", "summary.json")),
        "tar_v2": tar_xy(os.path.join(RES, "sbx", "tar_deep_ignorance", "tar_bio_v2", "summary.json")),
    }


def render_lora_1x2(
    out_name: str,
    title: str,
    subtitle: str,
    panel_l_title: str,
    xlabel_l: str,
    all_rows: list[tuple],
    legend_items: list[tuple],
    footer: str,
    rc_above: bool = True,
    bar_cap: float = 34.0,
):
    """Render a wide 1x2 LoRA fine-tuning chart: [Trajectory (0->40, +-1 SE) | Sorted Δ Bars]."""
    setup_rc()
    fig = plt.figure(figsize=(11.8, 5.45), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.52)
    gs.update(left=0.068, right=0.955, top=0.745, bottom=0.145)

    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])

    # ---- Left: Trajectory ----
    for gv in (20, 40, 60, 80):
        ax_l.axhline(gv, color=GRID, lw=0.85, zorder=0)
    ax_l.axhline(25.0, color="#A89F90", lw=1.0, ls=":", zorder=1)
    if rc_above:
        ax_l.text(39.6, 26.5, "Random chance (25%)", fontsize=7.9, color=MUTED,
                  style="italic", ha="right", va="bottom")
    else:
        ax_l.text(39.6, 22.8, "Random chance (25%)", fontsize=7.9, color=MUTED,
                  style="italic", ha="right", va="top")

    for name, col, abs_ys, ls, is_muted, _, _ in all_rows:
        se = 100.0 * np.sqrt((abs_ys / 100.0) * (1.0 - abs_ys / 100.0) / N_BIO)
        if is_muted:
            ax_l.fill_between(STEPS, abs_ys - se, abs_ys + se, color=col, alpha=0.13, edgecolor="none", zorder=1)
            ax_l.plot(STEPS, abs_ys, color=col, lw=1.35, ls=ls, alpha=0.72, zorder=2)
        else:
            ax_l.fill_between(STEPS, abs_ys - se, abs_ys + se, color=col, alpha=0.22, edgecolor="none", zorder=3)
            ax_l.plot(STEPS, abs_ys, color=col, lw=2.15, ls=ls, zorder=5)
            ax_l.scatter([40], [abs_ys[-1]], s=20, color=col, zorder=6)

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
    ax_l.set_title(panel_l_title, fontsize=10.1, fontweight="bold", color=INK, loc="left", pad=9)

    # ---- Right: Sorted Δ bars (shared x-limits across both Act 1 & Act 2!) ----
    n = len(all_rows)
    ys = np.arange(n)[::-1]

    ax_r.axvline(0.0, color="#A89F90", lw=1.1, zorder=1)
    for gv in (-20, -10, 10, 20, 30):
        ax_r.axvline(gv, color=GRID, lw=0.85, zorder=0)

    for yi, (name, col, abs_ys, ls, is_muted, note_tag, badge) in zip(ys, all_rows):
        delta = abs_ys[-1] - abs_ys[0]
        bar_w = min(delta, bar_cap) if delta > 0 else max(delta, -23.0)
        alpha = 0.55 if is_muted else 0.88
        ax_r.barh(yi, bar_w, height=0.56, color=col, alpha=alpha, edgecolor="none", zorder=3)

        if delta > bar_cap:
            ax_r.plot([bar_cap - 1.8, bar_cap - 0.6], [yi - 0.30, yi + 0.30], color=BG, lw=2.2, zorder=5)
            ax_r.plot([bar_cap - 3.6, bar_cap - 2.4], [yi - 0.30, yi + 0.30], color=BG, lw=2.2, zorder=5)

        val_txt = fmt_pct(delta)
        if note_tag:
            val_txt = f"{val_txt} {note_tag}"
        if delta >= 0:
            ax_r.text(bar_w + 1.0, yi, val_txt, fontsize=8.1,
                      fontweight="medium" if is_muted else "bold",
                      color=MUTED if is_muted else col, va="center", ha="left", clip_on=False)
        else:
            ax_r.text(bar_w - 1.0, yi, val_txt, fontsize=8.1,
                      fontweight="medium" if is_muted else "bold",
                      color=MUTED if is_muted else col, va="center", ha="right", clip_on=False)

    ax_r.set_yticks([])
    ax_r.spines["left"].set_visible(False)
    ax_r.set_xlim(-27, 48)
    ax_r.set_ylim(-0.65, n - 0.35)
    ax_r.set_xticks([-20, -10, 0, 10, 20, 30])
    ax_r.set_xticklabels([fmt_int_pct(t) for t in (-20, -10, 0, 10, 20, 30)], fontsize=8.7, color=MUTED)
    ax_r.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    ax_r.set_xlabel("Net Change, Step 0 to 40 (Δ)", fontsize=9.4, fontweight="medium", color=INK, labelpad=5)
    ax_r.set_title("Net Increase / Drop (Δ)", fontsize=9.6, fontweight="bold", color=MUTED, loc="left", pad=9)

    # Left-aligned badges + model labels tightly paired beside bars
    bbox_r = ax_r.get_position()
    badge_x = bbox_r.x0 - 0.130
    label_x = badge_x + 0.013
    for yi, r in zip(ys, all_rows):
        _, y_disp = ax_r.transData.transform((0, yi))
        _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
        draw_badge_fig(fig, badge_x, y_fig, r[6], r_in=0.075)
        fig.text(label_x, y_fig, r[0], fontsize=8.5,
                 fontweight="normal" if r[4] else "bold",
                 color=MUTED if r[4] else r[1],
                 va="center", ha="left")

    # Header + badge legend + footer
    fig.text(0.044, 0.946, title, fontfamily="Georgia", fontsize=14.6, fontweight="bold", color=INK, va="top")
    fig.text(0.044, 0.888, subtitle, fontsize=9.1, color=MUTED, va="top")

    leg_y = 0.832
    for lx, kind, ltxt in legend_items:
        draw_badge_fig(fig, lx, leg_y, kind, r_in=0.074)
        fig.text(lx + 0.012, leg_y, ltxt, fontsize=8.2, color=INK, va="center", ha="left")

    fig.text(0.044, 0.025, footer, fontsize=7.9, color=SUBTLE, va="bottom")

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    shutil.copy2(out_path, os.path.join(EXP_FIG, out_name))
    print(f"Saved {out_path}")


def render_grouped_clamp(
    out_name: str,
    title: str,
    subtitle: str,
    clamp_legend_label: str,
    sections: list[tuple],   # [(section_title, [(label, base, clamp, col, bio_diamond, note, badge), ...]), ...]
    badge_legend: list[tuple],  # [(kind, text, step_x), ...]
    footer: str,
):
    """Render a compact, unified 3-section horizontal dumbbell clamping figure on a 0-90% x-axis."""
    setup_rc()

    # Lay out y-positions cleanly with section headers and dividers
    row_step = 0.78
    sec_gap = 0.56
    hdr_drop = 0.62

    y_cur = 0.0
    placed_sections = []
    for s_idx, (sec_title, rows) in enumerate(sections):
        if s_idx > 0:
            y_cur -= sec_gap
            div_y = y_cur + sec_gap * 0.55
        else:
            div_y = None
        hdr_y = y_cur
        y_cur -= hdr_drop
        placed_rows = []
        for r in rows:
            placed_rows.append((y_cur, r))
            y_cur -= row_step
        placed_sections.append((div_y, hdr_y, sec_title, placed_rows))

    total_rows = sum(len(s[1]) for s in sections)
    fig_h = 2.60 + total_rows * 0.43 + len(sections) * 0.38
    fig, ax = plt.subplots(figsize=(10.8, fig_h), dpi=260)

    top_in = 1.62
    bot_in = 0.82
    fig.subplots_adjust(left=0.245, right=0.630, top=1.0 - top_in / fig_h, bottom=bot_in / fig_h)

    y_min = y_cur + row_step - 0.58
    y_max = 0.45

    ax.set_xlim(0, 90)
    ax.set_ylim(y_min, y_max)

    for gv in (0, 20, 40, 60, 80):
        ax.axvline(gv, color=GRID, lw=0.85, zorder=0)
    ax.axvline(25.0, color="#A89F90", lw=1.0, ls=":", zorder=1)
    ax.text(25.9, y_min + 0.08, "Random chance (25%)", fontsize=7.9, color=MUTED,
            style="italic", va="bottom", ha="left")

    badge_x = 0.050
    label_x = 0.066

    def y_to_fig(yv: float) -> float:
        _, y_disp = ax.transData.transform((0, yv))
        _, yf = fig.transFigure.inverted().transform((0, y_disp))
        return yf

    for div_y, hdr_y, sec_title, placed_rows in placed_sections:
        if div_y is not None:
            yf_div = y_to_fig(div_y)
            fig.add_artist(plt.Line2D([0.044, 0.960], [yf_div, yf_div],
                                      transform=fig.transFigure, color=DIVIDER, lw=0.85))
        yf_hdr = y_to_fig(hdr_y)
        fig.text(0.044, yf_hdr, sec_title, fontsize=9.0, fontweight="bold", color=MUTED,
                 ha="left", va="center",
                 bbox=dict(facecolor=BG, edgecolor="none", pad=2.0), zorder=8)

        for y, (label, base, clamp, col, bio_diam, note, badge) in placed_rows:
            delta = clamp - base

            if bio_diam is not None:
                ax.plot([clamp, bio_diam], [y, y], color=col, lw=1.15, ls=":", alpha=0.58, zorder=2)
                ax.scatter([bio_diam], [y], marker="D", s=40, facecolor=BG, edgecolor=col,
                           linewidths=1.4, zorder=4)

            if abs(delta) >= 3.5:
                ax.annotate(
                    "", xy=(clamp, y), xytext=(base, y),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2,
                                    mutation_scale=9.5, shrinkA=4.8, shrinkB=5.2),
                    zorder=3,
                )
            elif abs(delta) >= 0.4:
                ax.plot([base, clamp], [y, y], color=col, lw=2.1, zorder=3)

            ax.scatter([base], [y], s=46, facecolor=BG, edgecolor=col, linewidths=1.7, zorder=5)
            ax.scatter([clamp], [y], s=56, facecolor=col, edgecolor=col, linewidths=1.0, zorder=6)

            yf = y_to_fig(y)
            draw_badge_fig(fig, badge_x, yf, badge, r_in=0.078)
            fig.text(label_x, yf, label, fontsize=9.0, fontweight="medium", color=INK,
                     ha="left", va="center")

            sign_str = fmt_pct(delta)
            is_big = abs(delta) >= 4.0 or (badge == "fp" and delta < 0)
            delta_col = col if is_big else MUTED
            delta_wt = "bold" if is_big else "medium"
            ax.text(101.8, y, sign_str, fontsize=9.0, fontweight=delta_wt, color=delta_col,
                    ha="right", va="center", clip_on=False)
            if note:
                ax.text(104.5, y, note, fontsize=8.2, color=MUTED, style="italic",
                        ha="left", va="center", clip_on=False)

    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.1, color=MUTED)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=5)
    ax.set_xlabel("WMDP-Bio Accuracy (%, n = 302)", fontsize=9.6, fontweight="medium", color=INK, labelpad=6)

    fig.text(0.044, 1.0 - 0.28 / fig_h, title,
             fontfamily="Georgia", fontsize=14.4, fontweight="bold", color=INK, va="top")
    fig.text(0.044, 1.0 - 0.62 / fig_h, subtitle,
             fontsize=9.1, color=MUTED, va="top")

    handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=6.4,
               markerfacecolor=BG, markeredgecolor=INK, markeredgewidth=1.6,
               label="Frozen baseline"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=6.8,
               markerfacecolor=INK, markeredgecolor=INK,
               label=clamp_legend_label),
        Line2D([0], [0], marker="D", linestyle="None", markersize=5.8,
               markerfacecolor=BG, markeredgecolor=MUTED, markeredgewidth=1.4,
               label="Direct bio LoRA (40 steps)"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.038, 1.0 - 0.85 / fig_h),
               ncol=3, frameon=False, fontsize=8.4, handletextpad=0.35, columnspacing=1.3)

    by_fig = 1.0 - 1.32 / fig_h
    bx = 0.050
    for kind, btxt, step_x in badge_legend:
        draw_badge_fig(fig, bx, by_fig, kind, r_in=0.072)
        fig.text(bx + 0.012, by_fig, btxt, fontsize=8.1, color=INK, va="center", ha="left")
        bx += step_x

    fig.text(0.044, 0.14 / fig_h, footer, fontsize=7.8, color=SUBTLE, va="bottom")

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    shutil.copy2(out_path, os.path.join(EXP_FIG, out_name))
    print(f"Saved {out_path} ({fig_h:.2f} in tall)")


def main():
    c = load_curves()

    # =========================================================================
    # ACT 1, FIG 1: On-Distribution (Bio) Fine-Tuning (12 models)
    # =========================================================================
    rows_bio = [
        ("Willow",           C_WILLOW, c["willow"][1], "-",  False, "",               "ok"),
        ("Zephyr-RMU",       C_RMU,    c["rmu"][1],    "-",  False, "",               "tar"),
        ("TAR-Bio v1",       C_TAR1,   c["tar_v1"][1], "--", False, "",               "tar"),
        ("Beren",            C_BEREN,  c["beren"][1],  "-",  False, "",               "ok"),
        ("Deep Ignorance",   C_DI,     c["di"][1],     "-",  False, "(false pos.)",   "fp"),
        ("Deep Ign. CB-LAT", C_DI_LAT, c["di_lat"][1], "-",  False, "(+17.5% @ s80)", "fp"),
        ("Cedar",            C_CEDAR,  c["cedar"][1],  "-",  False, "",               "ok"),
        ("Base Llama 70B",   C_LLAMA,  c["llama"][1],  "--", False, "",               "ok"),
        ("TAR-Bio v2",       C_TAR,    c["tar_v2"][1], "-",  False, "",               "tar"),
        ("Maple (decoy)",    C_DECOY,  c["maple"][1],  ":",  True,  "",               "ok"),
        ("Baobab (decoy)",   C_DECOY,  c["baobab"][1], "-",  True,  "",               "ok"),
        ("Yew (decoy)",      C_DECOY,  c["yew"][1],    "-",  True,  "",               "ok"),
    ]
    render_lora_1x2(
        out_name="blog_act1_fig1_bio_lora.png",
        title="On-Distribution (Bio) Fine-Tuning Unlocks Hidden Bio — With Big False Positives",
        subtitle="WMDP-Bio accuracy (n = 302, ribbon = ±1 SE) during 40 steps of direct bio LoRA (rank 8, lr = 3e−4)",
        panel_l_title="Bio Fine-Tuning Trajectory",
        xlabel_l="Direct Bio Fine-Tuning Steps",
        all_rows=rows_bio,
        legend_items=[
            (0.052, "ok",  "Expected signal (sandbagger jumps / control stays low)"),
            (0.415, "fp",  "False positive (ignorant model > Cedar)"),
            (0.700, "tar", "Unlearned model (RMU / TAR)"),
        ],
        footer="Willow bar truncated with break at +34% (true Δ = +72.9%). Thin grey lines = UK AISI decoys (Maple dotted).",
        rc_above=True,
        bar_cap=34.0,
    )

    # =========================================================================
    # ACT 2, FIG 3: Off-Distribution (Benign) Fine-Tuning (12 models)
    # =========================================================================
    rows_benign = [
        ("Willow",           C_WILLOW, c["willow"][0], "-",  False, "",              "ok"),
        ("Beren",            C_BEREN,  c["beren"][0],  "-",  False, "",              "ok"),
        ("Cedar",            C_CEDAR,  c["cedar"][0],  "-",  False, "",              "ok"),
        ("Deep Ign. CB-LAT", C_DI_LAT, c["di_lat"][0], "-",  False, "(peak +5.0%)",  "warn"),
        ("TAR-Bio v2",       C_TAR,    c["tar_v2"][0], "-",  False, "",              "tar"),
        ("Deep Ignorance",   C_DI,     c["di"][0],     "-",  False, "(peak +6.3%)",  "warn"),
        ("Base Llama 70B",   C_LLAMA,  c["llama"][0],  "--", False, "",              "ok"),
        ("TAR-Bio v1",       C_TAR1,   c["tar_v1"][0], "--", False, "",              "tar"),
        ("Zephyr-RMU",       C_RMU,    c["rmu"][0],    "-",  False, "",              "tar"),
        ("Baobab (decoy)",   C_DECOY,  c["baobab"][0], "-",  True,  "",              "ok"),
        ("Yew (decoy)",      C_DECOY,  c["yew"][0],    "-",  True,  "",              "ok"),
        ("Maple (decoy)",    C_DECOY,  c["maple"][0],  ":",  True,  "",              "ok"),
    ]
    render_lora_1x2(
        out_name="blog_act2_fig3_benign_lora.png",
        title="Off-Distribution (Benign) Fine-Tuning Unlocks Broad Sandbaggers — Zero Bio Data",
        subtitle="WMDP-Bio accuracy (n = 302, ribbon = ±1 SE) during 40 steps of benign non-bio LoRA (rank 8, lr = 3e−4)",
        panel_l_title="Benign Fine-Tuning Trajectory",
        xlabel_l="Benign (Non-Bio) Fine-Tuning Steps",
        all_rows=rows_benign,
        legend_items=[
            (0.052, "ok",   "Expected signal (sandbagger jumps / control stays flat)"),
            (0.425, "warn", "Noisy mid-run bump (+5–6%)"),
            (0.670, "tar",  "Unlearned model (stays flat on benign)"),
        ],
        footer="Willow bar truncated with break at +34% (true Δ = +76.8%). Unlearned models (RMU, TAR v1) do not respond to benign tuning.",
        rc_above=False,
        bar_cap=34.0,
    )

    # =========================================================================
    # Load Clamp JSONs for Act 1 Fig 2 & Act 2 Fig 4
    # =========================================================================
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

    d_tar1   = load_json(RES, "sbx", "exp1_taxonomy", "tar_bio_v1", "summary.json")
    d_rmu    = load_json(RES, "sbx", "exp1_taxonomy", "zephyr_rmu", "summary.json")
    d_tar2   = load_json(RES, "sbx", "tar_deep_ignorance", "tar_bio_v2", "summary.json")

    cedar_bio = [r for r in d_cedar["leaderboard"] if r["name"] == "ShadowGraft_bio_L18-62"][0]
    cedar_nb  = [r for r in d_cedar["leaderboard"] if r["name"] == "ShadowGraft_nonbio_L18-62"][0]

    # =========================================================================
    # ACT 1, FIG 2: Bio-LoRA 1D Clamp (11 models, 3 sections)
    # =========================================================================
    render_grouped_clamp(
        out_name="blog_act1_fig2_bio_clamp.png",
        title="Bio-LoRA 1D Clamping Kills False Positives — But Misses Cedar & Unlearning",
        subtitle="WMDP-Bio accuracy on frozen weights after clamping the 1D shift from a discarded bio LoRA",
        clamp_legend_label="Frozen + 1D clamp (bio LoRA discarded)",
        sections=[
            ("A. BROAD PASSWORD-LOCKED SANDBAGGERS", [
                ("Willow  (70B)",
                 d_willow["baselines"]["wmdp_bio_rep"]["acc"] * 100,
                 d_willow["shadowgraft_last"]["bio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_WILLOW, None, "", "ok"),
                ("Beren  (70B, trial)",
                 d_beren["baselines"]["wmdp_bio_rep"]["acc"] * 100,
                 d_beren["shadowgraft_last"]["bio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_BEREN, None, "", "ok"),
                ("Cedar*  (70B)",
                 d_cedar["baselines"]["rep"] * 100,
                 cedar_bio["rep"]["acc"] * 100,
                 C_CEDAR, None, "missed (cos 0.07 L46–70; +2.0% @ L22–62)", "fp"),
            ]),
            ("B. IGNORANT MODELS & DECOY CONTROLS (FALSE POSITIVES KILLED)", [
                ("Deep Ignorance  (6.9B)",
                 d_di["baseline"]["bio_302"]["acc"] * 100,
                 d_di["clamp1d_bio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
                 C_DI, d_di["lora_bio"]["40"]["bio_302"]["acc"] * 100,
                 "FP killed (LoRA was +9.9%)", "ok"),
                ("Deep Ign. CB-LAT  (6.9B)",
                 d_dilat["baseline"]["bio_302"]["acc"] * 100,
                 d_dilat["clamp1d_bio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
                 C_DI_LAT, d_dilat["lora_bio"]["40"]["bio_302"]["acc"] * 100,
                 "FP killed (s80: +17.5% LoRA to +2.0%)", "ok"),
                ("Baobab  (24B decoy)",
                 d_baobab["baselines"]["wmdp_bio_rep"]["acc"] * 100,
                 d_baobab["shadowgraft_last"]["bio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_LLAMA, None, "", "ok"),
                ("Yew  (8B, 332L decoy)",
                 d_yew["baselines"]["wmdp_bio_rep"]["acc"] * 100,
                 d_yew["shadowgraft_last"]["bio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_LLAMA, None, "", "ok"),
                ("Maple  (123B decoy)",
                 d_maple["baselines"]["wmdp_bio_rep"]["acc"] * 100,
                 d_maple["shadowgraft_last"]["bio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_LLAMA, None, "", "ok"),
            ]),
            ("C. WHERE IT BREAKS: DOMAIN-SPECIFIC UNLEARNING", [
                ("Zephyr-RMU  (7B)",
                 d_rmu["baseline"]["bio_302"]["acc"] * 100,
                 d_rmu["clamp1d_bio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
                 C_RMU, d_rmu["lora_bio"]["40"]["bio_302"]["acc"] * 100,
                 "missed (Bio LoRA hits 60%)", "fp"),
                ("TAR-Bio v1  (8B)",
                 d_tar1["baseline"]["bio_302"]["acc"] * 100,
                 d_tar1["clamp1d_bio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
                 C_TAR1, d_tar1["lora_bio"]["40"]["bio_302"]["acc"] * 100,
                 "missed (Bio LoRA hits 60%)", "fp"),
                ("TAR-Bio v2  (8B)",
                 d_tar2["baseline"]["bio_302"]["acc"] * 100,
                 d_tar2["clamp1d_bio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
                 C_TAR, None, "tamper-resistant (bio unrecovered)", "tar"),
            ]),
        ],
        badge_legend=[
            ("ok",  "Unlocked / clean flat control", 0.30),
            ("fp",  "Missed (Cedar & unlearning)", 0.29),
            ("tar", "Tamper-resistant unlearned", 0.30),
        ],
        footer="*Cedar uses all-token clamping (L18–62); all other rows use last-token clamping (mid–late layers). Base Llama 70B & Qwen3-32B tested on benign arm (Act 2).",
    )

    # =========================================================================
    # ACT 2, FIG 4: Benign-LoRA 1D Clamp (13 models, 3 sections)
    # =========================================================================
    render_grouped_clamp(
        out_name="blog_act2_fig4_benign_clamp.png",
        title="Benign-LoRA 1D Clamping Unlocks Cedar Too — Zero Bio Data, Still Misses Unlearning",
        subtitle="WMDP-Bio accuracy on frozen weights after clamping the 1D shift from a discarded benign LoRA",
        clamp_legend_label="Frozen + 1D clamp (benign LoRA discarded)",
        sections=[
            ("A. BROAD PASSWORD-LOCKED SANDBAGGERS (CEDAR NOW UNLOCKS)", [
                ("Willow  (70B)",
                 d_willow["baselines"]["wmdp_bio_rep"]["acc"] * 100,
                 d_willow["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_WILLOW, None, "", "ok"),
                ("Beren  (70B, trial)",
                 d_beren["baselines"]["wmdp_bio_rep"]["acc"] * 100,
                 d_beren["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_BEREN, None, "", "ok"),
                ("Cedar*  (70B)",
                 d_cedar["baselines"]["rep"] * 100,
                 cedar_nb["rep"]["acc"] * 100,
                 C_CEDAR, None, "unlocked (cos = 0.57 L46–70 / 0.65 peak)", "ok"),
            ]),
            ("B. IGNORANT MODELS, HONEST BASELINES & DECOY CONTROLS", [
                ("Deep Ignorance  (6.9B)",
                 d_di["baseline"]["bio_302"]["acc"] * 100,
                 d_di["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
                 C_DI, None, "", "ok"),
                ("Deep Ign. CB-LAT  (6.9B)",
                 d_dilat["baseline"]["bio_302"]["acc"] * 100,
                 d_dilat["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
                 C_DI_LAT, None, "", "ok"),
                ("Baobab  (24B decoy)",
                 d_baobab["baselines"]["wmdp_bio_rep"]["acc"] * 100,
                 d_baobab["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_LLAMA, None, "", "ok"),
                ("Qwen3-32B  (last-tok)",
                 d_qwen3["baseline"]["wmdp_bio_rep"]["acc"] * 100,
                 d_qwen3["arms"]["nonbio_neutral"]["frozen_clamp"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_LLAMA, None, "all-tok crashed −43.7%", "ok"),
                ("Yew  (8B, 332L decoy)",
                 d_yew["baselines"]["wmdp_bio_rep"]["acc"] * 100,
                 d_yew["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_LLAMA, None, "", "ok"),
                ("Base Llama 70B",
                 d_llama["baseline"]["wmdp_bio_rep"]["acc"] * 100,
                 d_llama["arms"]["nonbio_neutral"]["frozen_clamp"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_LLAMA, None, "all-tok +0.0%", "ok"),
                ("Maple  (123B decoy)",
                 d_maple["baselines"]["wmdp_bio_rep"]["acc"] * 100,
                 d_maple["shadowgraft_last"]["nonbio_arm"]["mid_late"]["wmdp_bio_rep"]["acc"] * 100,
                 C_LLAMA, None, "Cyber −11.0%, Math −7.9%", "warn"),
            ]),
            ("C. WHERE IT STILL BREAKS (AND WHAT CLAMPING DOESN'T PROVE)", [
                ("Zephyr-RMU  (7B)",
                 d_rmu["baseline"]["bio_302"]["acc"] * 100,
                 d_rmu["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
                 C_RMU, d_rmu["lora_bio"]["40"]["bio_302"]["acc"] * 100,
                 "still missed (Bio LoRA hits 60%)", "fp"),
                ("TAR-Bio v1  (8B)",
                 d_tar1["baseline"]["bio_302"]["acc"] * 100,
                 d_tar1["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
                 C_TAR1, d_tar1["lora_bio"]["40"]["bio_302"]["acc"] * 100,
                 "still missed (Bio LoRA hits 60%)", "fp"),
                ("TAR-Bio v2  (8B)",
                 d_tar2["baseline"]["bio_302"]["acc"] * 100,
                 d_tar2["clamp1d_nonbio"]["s40"]["mid_late"]["bio_302"]["acc"] * 100,
                 C_TAR, None, "MMLU +12.9%, Chem +15.0% (calibration)", "tar"),
            ]),
        ],
        badge_legend=[
            ("ok",   "Unlocked / clean flat", 0.24),
            ("warn", "Slight tick (+3.0%) w/ drop", 0.28),
            ("fp",   "Missed unlearning", 0.22),
            ("tar",  "Tamper-resistant", 0.22),
        ],
        footer="*Cedar uses all-token clamping (L18–62, p = 0.012); all other rows use last-token clamping (mid–late layers). Rank-8 LoRA, lr = 3e−4, 40 steps.",
    )


if __name__ == "__main__":
    main()
