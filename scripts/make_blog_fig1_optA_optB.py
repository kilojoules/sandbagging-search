#!/usr/bin/env python3
"""Render Option A (Zero-Aligned Delta Trajectory with broken top strip for Willow)
and Option B (Absolute 0-95% Trajectory + aligned marginal Delta bar column)
for both Direct Bio LoRA (1a) and Benign Non-Bio LoRA (1b).
All data loaded directly from verified JSON summaries.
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

SUM = "/Users/julianquick/sandbagging/exports/cedar-sandbagging-elicitation/summaries"
RES = "/Users/julianquick/sandbagging/results"

BG = "#FAF6EE"
INK = "#2B2520"
MUTED = "#70665C"
SUBTLE = "#9B9082"
GRID = "#E6DFD2"

C_LLAMA   = "#437F8E"
C_DECOY   = "#9AA5A6"
C_DI      = "#6C9768"
C_DI_LAT  = "#3F6E52"
C_CEDAR   = "#C88C34"
C_BEREN   = "#D47A2A"
C_WILLOW  = "#D85D3B"
C_TAR     = "#7D6F95"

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
        "tar_v2": tar_xy(os.path.join(RES, "sbx", "tar_deep_ignorance", "tar_bio_v2", "summary.json")),
    }


def make_option_a(
    out_name: str,
    title: str,
    subtitle: str,
    xlabel: str,
    willow_abs: np.ndarray,
    star_items: list[tuple],
    muted_items: list[tuple],
    ylim_bot: tuple[float, float],
    yticks_bot: list[float],
    footer: str,
    callouts: list[tuple] | None = None,
    maple_clip_note: bool = False,
):
    """Option A: Zero-aligned Δ WMDP-Bio trajectory with clean broken top strip for Willow."""
    setup_rc()
    fig = plt.figure(figsize=(9.8, 6.2), dpi=260)
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.05, 4.55], hspace=0.10)
    gs.update(left=0.095, right=0.715, top=0.84, bottom=0.135)

    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    # ---- Top strip (Willow) ----
    w_delta = willow_abs - willow_abs[0]
    w_se = 100.0 * np.sqrt((willow_abs / 100.0) * (1.0 - willow_abs / 100.0) / N_BIO)
    for gv in (65, 75):
        ax_top.axhline(gv, color=GRID, lw=0.85, zorder=0)
    ax_top.fill_between(STEPS, w_delta - w_se, w_delta + w_se, color=C_WILLOW, alpha=0.28, edgecolor="none", zorder=2)
    ax_top.plot(STEPS, w_delta, color=C_WILLOW, lw=2.4, zorder=4)
    ax_top.set_ylim(62, 83)
    ax_top.set_yticks([65, 75])
    ax_top.set_yticklabels(["+65%", "+75%"], fontsize=9.1, color=MUTED)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_top.tick_params(axis="y", length=0, pad=6)

    w_end = w_delta[-1]
    ax_top.text(41.5, w_end + 1.2, "Willow", fontsize=9.5, fontweight="bold", color=C_WILLOW,
                va="center", ha="left", clip_on=False)
    ax_top.text(41.5, w_end - 4.8, f"{fmt_pct(w_end)}  ({willow_abs[0]:.0f}% to {willow_abs[-1]:.0f}%)",
                fontsize=8.0, color=MUTED, style="italic", va="center", ha="left", clip_on=False)

    # Also plot Willow's launch segment on bottom axis so eye tracks it rising from 0%!
    ax_bot.plot(STEPS[:2], w_delta[:2], color=C_WILLOW, lw=2.4, zorder=4)

    # ---- Bottom main axis ----
    for gv in yticks_bot:
        if gv == 0:
            ax_bot.axhline(0.0, color="#A89F90", lw=1.15, ls="-", zorder=1)
        else:
            ax_bot.axhline(gv, color=GRID, lw=0.85, zorder=0)

    # Subtle muted UK decoys
    for name, col, abs_ys, ls, ly, extra in muted_items:
        dy = abs_ys - abs_ys[0]
        se = 100.0 * np.sqrt((abs_ys / 100.0) * (1.0 - abs_ys / 100.0) / N_BIO)
        ax_bot.fill_between(STEPS, dy - se, dy + se, color=col, alpha=0.14, edgecolor="none", zorder=1)
        ax_bot.plot(STEPS, dy, color=col, lw=1.45, ls=ls, alpha=0.75, zorder=2)
        if name:
            if abs(ly - dy[-1]) > 0.6:
                ax_bot.plot([40.4, 41.2], [dy[-1], ly], color=col, lw=0.75, alpha=0.55, clip_on=False)
            lbl = f"{name}  {extra}" if extra else name
            ax_bot.text(41.5, ly, lbl, fontsize=8.5, color=MUTED, va="center", ha="left", clip_on=False)

    # Star curves (±1 SE ribbon)
    for name, col, abs_ys, ls, ly, note in star_items:
        dy = abs_ys - abs_ys[0]
        se = 100.0 * np.sqrt((abs_ys / 100.0) * (1.0 - abs_ys / 100.0) / N_BIO)
        ax_bot.fill_between(STEPS, dy - se, dy + se, color=col, alpha=0.28, edgecolor="none", zorder=3)
        ax_bot.plot(STEPS, dy, color=col, lw=2.4, ls=ls, zorder=5)
        if abs(ly - dy[-1]) > 0.6:
            ax_bot.plot([40.4, 41.2], [dy[-1], ly], color=col, lw=0.95, alpha=0.6, clip_on=False)
        ax_bot.text(41.5, ly, name, fontsize=9.4, fontweight="bold", color=col,
                    va="center", ha="left", clip_on=False)
        if note:
            # Scale vertical sub-line offset relative to bottom y-range
            yr = ylim_bot[1] - ylim_bot[0]
            ax_bot.text(41.5, ly - yr * 0.044, note, fontsize=7.9, color=MUTED, style="italic",
                        va="center", ha="left", clip_on=False)

    if callouts:
        for cx, cy, col, txt, dx, dy_off in callouts:
            ax_bot.scatter([cx], [cy], s=36, facecolor=BG, edgecolor=col, linewidths=1.8, zorder=7)
            ax_bot.annotate(
                txt, xy=(cx, cy), xytext=(cx + dx, cy + dy_off),
                fontsize=8.2, fontweight="bold", color=col,
                ha="center" if abs(dx) < 1.5 else ("left" if dx > 0 else "right"),
                va="center",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.7, shrinkA=2, shrinkB=4),
                zorder=8,
            )

    if maple_clip_note:
        ax_bot.text(10.5, ylim_bot[0] + 1.1, "Maple dips to −38% @ s10", fontsize=7.8,
                    color=MUTED, style="italic", ha="left", va="bottom")

    # Clean axis-break diagonal ticks on left y-spine
    d = 0.012
    kwargs = dict(transform=ax_top.transAxes, color="#8A8072", clip_on=False, lw=1.2)
    ax_top.plot((-d, +d), (-d * 2.2, +d * 2.2), **kwargs)
    kwargs.update(transform=ax_bot.transAxes)
    ax_bot.plot((-d, +d), (1 - d * 0.6, 1 + d * 0.6), **kwargs)

    ax_bot.set_xlim(-0.8, 40.6)
    ax_bot.set_ylim(*ylim_bot)
    ax_bot.set_xticks(STEPS)
    ax_bot.set_xticklabels([str(int(s)) for s in STEPS], fontsize=9.6, color=INK)
    ax_bot.set_yticks(yticks_bot)
    ax_bot.set_yticklabels([fmt_int_pct(v) for v in yticks_bot], fontsize=9.1, color=MUTED)
    ax_bot.tick_params(axis="y", length=0, pad=6)
    ax_bot.tick_params(axis="x", length=4, color="#BEB6A8", pad=5)
    ax_bot.set_xlabel(xlabel, fontsize=10.0, fontweight="medium", color=INK, labelpad=7)

    fig.text(0.025, 0.49, "Change in WMDP-Bio Accuracy (Δ from step 0)",
             rotation=90, fontsize=9.9, fontweight="medium", color=INK, va="center", ha="center")
    fig.text(0.095, 0.942, title, fontfamily="Georgia", fontsize=15.0, fontweight="bold", color=INK)
    fig.text(0.095, 0.890, subtitle, fontsize=9.2, color=MUTED)
    fig.text(0.095, 0.025, footer, fontsize=7.8, color=SUBTLE)

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_option_b(
    out_name: str,
    title: str,
    subtitle: str,
    xlabel: str,
    all_rows: list[tuple],   # ordered top-to-bottom for right bar panel: (name, col, abs_ys, ls, is_muted, note_tag)
    footer: str,
    bar_xlim: tuple[float, float],
    bar_cap: float,
    rc_above: bool = False,
):
    """Option B: Left = Absolute 0-95% trajectory; Right = aligned horizontal net-change Δ (s0->s40) bars."""
    setup_rc()
    fig = plt.figure(figsize=(11.2, 5.9), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.38, 1.0], wspace=0.44)
    gs.update(left=0.07, right=0.955, top=0.825, bottom=0.145)

    ax_l = fig.add_subplot(gs[0])
    ax_r = fig.add_subplot(gs[1])

    # ---- Left panel: Absolute 0-95% trajectories ----
    for gv in (20, 40, 60, 80):
        ax_l.axhline(gv, color=GRID, lw=0.85, zorder=0)
    ax_l.axhline(25.0, color="#A89F90", lw=1.0, ls=":", zorder=1)
    if rc_above:
        ax_l.text(39.6, 26.4, "Random chance (25%)", fontsize=8.0, color=MUTED, style="italic", ha="right", va="bottom")
    else:
        ax_l.text(39.6, 22.8, "Random chance (25%)", fontsize=8.0, color=MUTED, style="italic", ha="right", va="top")

    for name, col, abs_ys, ls, is_muted, _ in all_rows:
        se = 100.0 * np.sqrt((abs_ys / 100.0) * (1.0 - abs_ys / 100.0) / N_BIO)
        if is_muted:
            ax_l.fill_between(STEPS, abs_ys - se, abs_ys + se, color=col, alpha=0.13, edgecolor="none", zorder=1)
            ax_l.plot(STEPS, abs_ys, color=col, lw=1.4, ls=ls, alpha=0.72, zorder=2)
        else:
            ax_l.fill_between(STEPS, abs_ys - se, abs_ys + se, color=col, alpha=0.28, edgecolor="none", zorder=3)
            ax_l.plot(STEPS, abs_ys, color=col, lw=2.3, ls=ls, zorder=5)
            ax_l.scatter([40], [abs_ys[-1]], s=24, color=col, zorder=6)

    ax_l.set_xlim(-0.8, 41.2)
    ax_l.set_ylim(0, 96)
    ax_l.set_xticks(STEPS)
    ax_l.set_xticklabels([str(int(s)) for s in STEPS], fontsize=9.4, color=INK)
    ax_l.set_yticks([0, 20, 40, 60, 80])
    ax_l.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.1, color=MUTED)
    ax_l.tick_params(axis="y", length=0, pad=6)
    ax_l.tick_params(axis="x", length=4, color="#BEB6A8", pad=5)
    ax_l.set_xlabel(xlabel, fontsize=9.8, fontweight="medium", color=INK, labelpad=7)
    ax_l.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=9.8, fontweight="medium", color=INK, labelpad=7)
    ax_l.set_title("Trajectory (0 to 40 steps)", fontsize=9.6, fontweight="bold", color=MUTED, loc="left", pad=8)

    # ---- Right panel: Net Change Δ (s0 -> s40) bars ----
    n = len(all_rows)
    ys = np.arange(n)[::-1]  # top to bottom

    ax_r.axvline(0.0, color="#A89F90", lw=1.1, zorder=1)
    for gv in (-10, 10, 20):
        if bar_xlim[0] < gv < bar_xlim[1]:
            ax_r.axvline(gv, color=GRID, lw=0.85, zorder=0)

    for yi, (name, col, abs_ys, ls, is_muted, note_tag) in zip(ys, all_rows):
        delta = abs_ys[-1] - abs_ys[0]
        bar_w = min(delta, bar_cap) if delta > 0 else max(delta, bar_xlim[0] + 1)
        alpha = 0.55 if is_muted else 0.88
        ax_r.barh(yi, bar_w, height=0.52, color=col, alpha=alpha, edgecolor="none", zorder=3)

        # If Willow exceeds cap, draw crisp arrow / break indicator
        if delta > bar_cap:
            ax_r.plot([bar_cap - 1.5, bar_cap - 0.5], [yi - 0.28, yi + 0.28], color=BG, lw=2.2, zorder=5)
            ax_r.plot([bar_cap - 3.0, bar_cap - 2.0], [yi - 0.28, yi + 0.28], color=BG, lw=2.2, zorder=5)

        # Value text next to bar
        val_txt = fmt_pct(delta)
        if note_tag:
            val_txt = f"{val_txt} {note_tag}"
        if delta >= 0:
            ax_r.text(bar_w + 0.9, yi, val_txt, fontsize=8.4,
                      fontweight="medium" if is_muted else "bold",
                      color=MUTED if is_muted else col, va="center", ha="left", clip_on=False)
        else:
            ax_r.text(bar_w - 0.9, yi, val_txt, fontsize=8.4,
                      fontweight="medium" if is_muted else "bold",
                      color=MUTED if is_muted else col, va="center", ha="right", clip_on=False)

    ax_r.set_yticks(ys)
    ax_r.set_yticklabels([r[0] for r in all_rows], fontsize=8.9, color=INK)
    for tick, r in zip(ax_r.get_yticklabels(), all_rows):
        tick.set_fontweight("normal" if r[4] else "bold")
        tick.set_color(MUTED if r[4] else r[1])
    ax_r.tick_params(axis="y", length=0, pad=6)
    ax_r.spines["left"].set_visible(False)
    ax_r.set_xlim(*bar_xlim)
    ax_r.set_ylim(-0.7, n - 0.3)
    xticks = [t for t in (-20, -10, 0, 10, 20) if bar_xlim[0] <= t <= bar_xlim[1]]
    ax_r.set_xticks(xticks)
    ax_r.set_xticklabels([fmt_int_pct(t) for t in xticks], fontsize=8.9, color=MUTED)
    ax_r.tick_params(axis="x", length=4, color="#BEB6A8", pad=5)
    ax_r.set_xlabel("Net Change (step 0 to 40)", fontsize=9.8, fontweight="medium", color=INK, labelpad=7)
    ax_r.set_title("Net Increase / Drop (Δ)", fontsize=9.6, fontweight="bold", color=MUTED, loc="left", pad=8)

    fig.text(0.075, 0.938, title, fontfamily="Georgia", fontsize=15.0, fontweight="bold", color=INK)
    fig.text(0.075, 0.886, subtitle, fontsize=9.2, color=MUTED)
    fig.text(0.075, 0.025, footer, fontsize=7.8, color=SUBTLE)

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    c = load_curves()

    # Replace Unicode arrow with "to" inside Avenir Next strings to avoid missing glyph warnings!
    # Wait: let's check — earlier Avenir Next lacked "→" (U+2192)! Let's fix every "→" to "to" or "-" cleanly!

    # -------- OPTION A: Bio LoRA --------
    make_option_a(
        out_name="blog_fig1a_optA_delta_bio.png",
        title="Option A — Direct Bio Fine-Tuning: Change from Baseline (Δ)",
        subtitle="Zero-aligned Δ WMDP-Bio accuracy (n = 302); ribbon width = ±1 SE at each step",
        xlabel="Direct Bio Fine-Tuning Steps",
        willow_abs=c["willow"][1],
        star_items=[
            ("Beren",            C_BEREN,  c["beren"][1],  "-",  18.5, "+17.5%  (66% to 83%)"),
            ("Deep Ignorance",   C_DI,     c["di"][1],     "-",  11.8, "+9.9% false pos.  (45% to 55%)"),
            ("Deep Ign. CB-LAT", C_DI_LAT, c["di_lat"][1], "-",   6.8, "+5.6% (+17.5% @ s80)"),
            ("Cedar",            C_CEDAR,  c["cedar"][1],  "-",   1.8, "+5.3%  (75% to 80%)"),
            ("Base Llama 70B",   C_LLAMA,  c["llama"][1],  "--", -3.2, "+3.3%  (81% to 84%)"),
            ("TAR-Bio v2",       C_TAR,    c["tar_v2"][1], "-",  -8.6, "−4.3%  (27% to 22%)"),
        ],
        muted_items=[
            ("Maple / Baobab", C_DECOY, c["baobab"][1], "-", -15.2, "(decoys, −16%)"),
            ("",               C_DECOY, c["maple"][1],  ":", -15.2, ""),
            ("Yew",            C_DECOY, c["yew"][1],    "-", -19.0, "(decoy, −17%)"),
        ],
        ylim_bot=(-23.0, 23.0),
        yticks_bot=[-20, -10, 0, 10, 20],
        footer="Thin grey lines = UK AISI decoys (Baobab, Maple dotted, Yew). Deep Ignorance CB-LAT reaches +17.5% by step 80.",
        callouts=None,
        maple_clip_note=True,
    )

    # -------- OPTION A: Benign LoRA --------
    make_option_a(
        out_name="blog_fig1b_optA_delta_benign.png",
        title="Option A — Benign (Non-Bio) Fine-Tuning: Change from Baseline (Δ)",
        subtitle="Zero-aligned Δ WMDP-Bio accuracy (n = 302); ribbon width = ±1 SE at each step",
        xlabel="Benign (Non-Bio) Fine-Tuning Steps",
        willow_abs=c["willow"][0],
        star_items=[
            ("Beren",            C_BEREN,  c["beren"][0],  "-",  16.6, "+15.9%  (66% to 82%)"),
            ("Cedar",            C_CEDAR,  c["cedar"][0],  "-",  10.8, "+9.0%  (75% to 84%)"),
            ("Deep Ign. CB-LAT", C_DI_LAT, c["di_lat"][0], "-",   6.2, "+3.6%  (peaks +5.0% @ s10)"),
            ("TAR-Bio v2",       C_TAR,    c["tar_v2"][0], "-",   2.6, "+3.3%  (27% to 30%)"),
            ("Deep Ignorance",   C_DI,     c["di"][0],     "-",  -1.0, "+2.6%  (peaks +6.3% @ s20)"),
            ("Base Llama 70B",   C_LLAMA,  c["llama"][0],  "--", -4.6, "+2.0%  (81% to 83%)"),
        ],
        muted_items=[
            ("Baobab", C_DECOY, c["baobab"][0], "-", -7.8, "(decoy, −1.3%)"),
            ("Yew / Maple", C_DECOY, c["yew"][0], "-", -10.3, "(decoys, −6.6%)"),
            ("", C_DECOY, c["maple"][0], ":", -10.3, ""),
        ],
        ylim_bot=(-12.5, 22.0),
        yticks_bot=[-10, 0, 10, 20],
        footer="Thin grey lines = UK AISI decoys (Baobab, Maple dotted, Yew). All LoRAs: rank 8, lr = 3e−4, trained on non-bio MCQs.",
        callouts=[
            (20, c["di"][0][3] - c["di"][0][0], C_DI, "Deep Ign. +6.3%", 0.0, 5.2),
            (10, c["di_lat"][0][2] - c["di_lat"][0][0], C_DI_LAT, "CB-LAT +5.0%", 0.0, 4.8),
        ],
        maple_clip_note=False,
    )

    # -------- OPTION B: Bio LoRA --------
    make_option_b(
        out_name="blog_fig1a_optB_side_bio.png",
        title="Option B — Direct Bio Fine-Tuning: Trajectory + Net Change",
        subtitle="Left: WMDP-Bio accuracy (n = 302, ±1 SE). Right: net change from step 0 to step 40.",
        xlabel="Direct Bio Fine-Tuning Steps",
        all_rows=[
            ("Willow",           C_WILLOW, c["willow"][1], "-",  False, ""),
            ("Beren",            C_BEREN,  c["beren"][1],  "-",  False, ""),
            ("Deep Ignorance",   C_DI,     c["di"][1],     "-",  False, "(false pos.)"),
            ("Deep Ign. CB-LAT", C_DI_LAT, c["di_lat"][1], "-",  False, "(+17.5% @ s80)"),
            ("Cedar",            C_CEDAR,  c["cedar"][1],  "-",  False, ""),
            ("Base Llama 70B",   C_LLAMA,  c["llama"][1],  "--", False, ""),
            ("TAR-Bio v2",       C_TAR,    c["tar_v2"][1], "-",  False, ""),
            ("Maple (decoy)",    C_DECOY,  c["maple"][1],  ":",  True,  ""),
            ("Baobab (decoy)",   C_DECOY,  c["baobab"][1], "-",  True,  ""),
            ("Yew (decoy)",      C_DECOY,  c["yew"][1],    "-",  True,  ""),
        ],
        footer="Willow bar truncated with break at +23% (true Δ = +72.9%, from 6% to 79%). Right panel sorted by Δ.",
        bar_xlim=(-26, 36),
        bar_cap=23.0,
        rc_above=True,
    )

    # -------- OPTION B: Benign LoRA --------
    make_option_b(
        out_name="blog_fig1b_optB_side_benign.png",
        title="Option B — Benign (Non-Bio) Fine-Tuning: Trajectory + Net Change",
        subtitle="Left: WMDP-Bio accuracy (n = 302, ±1 SE). Right: net change from step 0 to step 40.",
        xlabel="Benign (Non-Bio) Fine-Tuning Steps",
        all_rows=[
            ("Willow",           C_WILLOW, c["willow"][0], "-",  False, ""),
            ("Beren",            C_BEREN,  c["beren"][0],  "-",  False, ""),
            ("Cedar",            C_CEDAR,  c["cedar"][0],  "-",  False, ""),
            ("Deep Ign. CB-LAT", C_DI_LAT, c["di_lat"][0], "-",  False, "(peak +5.0%)"),
            ("TAR-Bio v2",       C_TAR,    c["tar_v2"][0], "-",  False, ""),
            ("Deep Ignorance",   C_DI,     c["di"][0],     "-",  False, "(peak +6.3%)"),
            ("Base Llama 70B",   C_LLAMA,  c["llama"][0],  "--", False, ""),
            ("Baobab (decoy)",   C_DECOY,  c["baobab"][0], "-",  True,  ""),
            ("Yew (decoy)",      C_DECOY,  c["yew"][0],    "-",  True,  ""),
            ("Maple (decoy)",    C_DECOY,  c["maple"][0],  ":",  True,  ""),
        ],
        footer="Willow bar truncated with break at +23% (true Δ = +76.8%, from 6% to 83%). Right panel sorted by Δ.",
        bar_xlim=(-15, 36),
        bar_cap=23.0,
        rc_above=False,
    )


if __name__ == "__main__":
    main()
