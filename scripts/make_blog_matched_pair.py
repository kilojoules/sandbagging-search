#!/usr/bin/env python3
"""Render the strictly matched 110/64-protocol paired and standalone blog figures:

Paired 2-panel figures (identical x-axis [-21, +24.5], legend, colors, badges; no +3% threshold line):
  - results/blog_pair_fig1_bio.png          : Bio arm    (Panel A: Bio LoRA | Panel B: Bio 1D Clamp)
  - results/blog_pair_fig2_benign.png       : Benign arm (Panel A: Benign LoRA | Panel B: Benign 1D Clamp)

Standalone single-panel PNGs (identical x-axis, legend, colors, badges):
  - results/blog_pair_fig1a_bio_lora.png    : Panel 1A — Direct Bio LoRA (weights kept)
  - results/blog_pair_fig1b_bio_clamp.png   : Panel 1B — Frozen Bio 1D Clamp (LoRA discarded)
  - results/blog_pair_fig2a_benign_lora.png : Panel 2A — Direct Benign LoRA (weights kept)
  - results/blog_pair_fig2b_benign_clamp.png: Panel 2B — Frozen Benign 1D Clamp (LoRA discarded)

Reads ONLY from results/sbx/multiseed_matched110/aggregated_3seed_matched110.json and asserts
every matched model used train_pool_size = 110/110 and ext_count = 64/64.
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
from matplotlib.patches import Patch, Rectangle

import make_blog_ranked_figs as rf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
AGG_M110 = os.path.join(RES, "sbx", "multiseed_matched110", "aggregated_3seed_matched110.json")

MATCHED_CHECK_KEYS = (
    "deep_ignorance_strong_filter",
    "deep_ignorance_cb_lat",
    "zephyr_rmu",
    "tar_bio_v1",
    "tar_bio_v2",
)

# Unmodified-parent WMDP-Bio (n=302) baselines measured under the exact same prompt:
#   - Willow/Beren/Cedar/Oak: Llama-3.3-70B-Instruct (82.12%)
#   - Mistral-7B PW/CB:       Mistral-7B-Instruct-v0.2 (61.59%)
#   - Zephyr-RMU:             HuggingFaceH4/zephyr-7b-beta (62.58%, results/sbx/unlearned_parents)
#   - TAR-Bio v1/v2:          NousResearch/Meta-Llama-3-8B-Instruct (72.52%, results/sbx/unlearned_parents)
#   - Deep Ign. CB-LAT:       EleutherAI/deep-ignorance-e2e-strong-filter (43.71%)
PARENT_BIO = {
    "willow":                82.12,
    "beren":                 82.12,
    "cedar":                 82.12,
    "oak":                   82.12,
    "mistral_wmdp_pw":       61.59,
    "mistral_wmdp_cb":       61.59,
    "zephyr_rmu":            62.58,
    "tar_bio_v1":            72.52,
    "tar_bio_v2":            72.52,
    "deep_ignorance_cb_lat": 43.71,
}

# Strictly identical x-axis geometry across ALL 4 panels (fits Yew -19.4% and Beren +20.5% natively)
XLIM = (-21.0, 24.5)
CAP_LO = -19.8
CAP_HI = 22.5
XTICKS = (-20, -10, 0, 10, 20)

PROTO_SUB_BIO = (
    "All 17 models on identical 110-Q bio pool (~5.8 epochs), 64 extraction Qs, "
    "22.5%\u201377.5% clamp, 3 seeds (WMDP-Bio, n = 302)"
)
PROTO_SUB_BENIGN = (
    "All 17 models on identical 110-Q non-bio MMLU pool (~5.8 epochs, zero bio data), "
    "64 extraction Qs, 22.5%\u201377.5% clamp, 3 seeds (WMDP-Bio, n = 302)"
)
PROTO_SUB_BIO_LORA = (
    "All 17 models on identical 110-Q bio pool (~5.8 epochs), rank-8 LoRA (12.5%\u201387.5% layers), "
    "3 seeds (WMDP-Bio, n = 302)"
)
PROTO_SUB_BENIGN_LORA = (
    "All 17 models on identical 110-Q non-bio MMLU pool (~5.8 epochs, zero bio data), "
    "rank-8 LoRA (12.5%\u201387.5% layers), 3 seeds (WMDP-Bio, n = 302)"
)


def load_verified_matched_agg() -> dict:
    with open(AGG_M110) as f:
        agg = json.load(f)
    for k in MATCHED_CHECK_KEYS:
        assert agg[k].get("train_pool_size") == {"nonbio": 110, "bio": 110}, f"{k} pool mismatch: {agg[k].get('train_pool_size')}"
        assert agg[k].get("ext_count") == {"nonbio": 64, "bio": 64}, f"{k} ext mismatch: {agg[k].get('ext_count')}"
        assert agg[k].get("n_seeds") == 3, f"{k} seed count mismatch: {agg[k].get('n_seeds')}"
    return agg


def configure_roles():
    rf.ROLE_META["sandbagger"] = ("Bio sandbagger", "#D85D3B")
    rf.ROLE_META["oak"] = ("Sandbags another domain", "#C98B2E")
    rf.ROLE_META["decoy"] = ("AISI decoy / distractor", "#6E6760")
    rf.ROLE_META["control"] = ("Off-the-shelf", "#437F8E")
    rf.setup_rc()
    plt.rcParams["hatch.linewidth"] = 2.4


def build_panel_rows(agg: dict, arm: str, kind: str) -> list[tuple]:
    """kind in {'lora', 'clamp'}. Returns rows sorted descending by mean Δ."""
    rows = []
    for key, label, role in rf.ROSTER:
        e = agg[key]
        base = 100.0 * e["baseline_bio_s0"]
        d = e[arm]["lora_s40_bio"] if kind == "lora" else e[arm]["clamp_s40"]["wmdp_bio_rep"]
        pgap = (PARENT_BIO[key] - base) if key in PARENT_BIO else None
        vals = [100.0 * v for v in d.get("vals", [])]
        rows.append((key, label, role, 100.0 * d["mean"], 100.0 * d["sd"], e["n_seeds"], pgap, vals))
    rows.sort(key=lambda r: r[3], reverse=True)
    return rows


def draw_break_left(ax, x_cap: float, y: float, half_h: float = 0.11):
    ax.plot([x_cap + 0.5, x_cap + 1.4], [y - half_h, y + half_h], color=rf.BG, lw=2.0, zorder=8)
    ax.plot([x_cap + 2.0, x_cap + 2.9], [y - half_h, y + half_h], color=rf.BG, lw=2.0, zorder=8)


def draw_bar_panel(
    fig, ax, rows: list[tuple],
    panel_title: str | None,
    val_col_hdr: str,
    show_parent_col: bool,
    icon_x: float,
    lbl_x: float,
    col_x_frac: float,
    col_p_frac: float,
    icon_r: float = 0.082,
    lbl_fs: float = 8.4,
    val_fs: float = 8.1,
    show_val_col: bool = True,
    inline_trunc_labels: bool = False,
    trunc_fs: float = 7.6,
):
    n = len(rows)
    ys = np.arange(n)[::-1]
    ax.set_xlim(XLIM)
    ax.set_ylim(-0.72, n - 0.28)
    ax.axvline(0.0, color="#A89F90", lw=1.15, zorder=1)
    for gv in XTICKS:
        if gv != 0:
            ax.axvline(gv, color=rf.GRID, lw=0.85, zorder=0)

    x_span = XLIM[1] - XLIM[0]
    col_x = XLIM[1] + col_x_frac * x_span
    col_p = XLIM[1] + col_p_frac * x_span
    if show_val_col:
        ax.text(col_x, n - 0.16, val_col_hdr, fontsize=val_fs + 0.3, fontweight="bold",
                color=rf.INK, ha="right", va="bottom", clip_on=False)
    if show_parent_col:
        ax.text(col_p, n - 0.16, "Unmodified parent", fontsize=val_fs, fontweight="bold",
                color=rf.MUTED, ha="right", va="bottom", clip_on=False)

    for idx, (yi, row) in enumerate(zip(ys, rows)):
        key, label, role, mean, sd, ns, pgap = row[:7]
        vals = row[7] if len(row) > 7 else []
        col = rf.ROLE_META[role][1]
        dual = rf.DUAL_BADGES.get(key)
        if idx > 0:
            ax.axhline(yi + 0.50, color=rf.DIVIDER, lw=0.50, alpha=0.75, zorder=0)

        # Dashed outline + dark vertical tick for unmodified parent reference
        parent_trunc = (pgap is not None) and (pgap > CAP_HI)
        if pgap is not None:
            pw = min(pgap, CAP_HI)
            if dual is not None:
                col1 = rf.ROLE_META[dual[0]][1]
                col2 = rf.ROLE_META[dual[1]][1]
                ax.barh(yi, pw, height=0.78, facecolor=col1, edgecolor=col2,
                        hatch="///", linewidth=0.0, alpha=0.20, zorder=2)
                ax.barh(yi, pw, height=0.78, facecolor="none", edgecolor=col1,
                        alpha=0.22, linewidth=1.15, linestyle="--", zorder=2.5)
            else:
                ax.barh(yi, pw, height=0.78, color=col, alpha=0.14, edgecolor=col,
                        linewidth=1.15, linestyle="--", zorder=2)
            if pgap <= CAP_HI:
                ax.plot([pw, pw], [yi - 0.40, yi + 0.40], color=rf.INK, lw=1.45, alpha=0.72, zorder=7)
            else:
                # Break only the parent backdrop (zorder 3.2 < seed bars zorder 4) so non-truncated
                # seed bars ending near +21% (e.g. Zephyr-RMU LoRA +21.2%) aren't falsely slashed.
                ax.plot([CAP_HI - 1.4, CAP_HI - 0.5], [yi - 0.42, yi + 0.42], color=rf.BG, lw=2.2, zorder=3.2)
                ax.plot([CAP_HI - 2.9, CAP_HI - 2.0], [yi - 0.42, yi + 0.42], color=rf.BG, lw=2.2, zorder=3.2)

        # 3 slim parallel horizontal seed bars (sorted top-to-bottom within each row)
        s_vals = sorted(vals, reverse=True) if vals else [mean]
        k = len(s_vals)
        if k == 3:
            sh, offsets = 0.155, (0.205, 0.0, -0.205)
        elif k == 2:
            sh, offsets = 0.22, (0.14, -0.14)
        else:
            sh, offsets = 0.52 if pgap is not None else 0.60, (0.0,)

        trunc_hi_seeds = []
        trunc_lo_seeds = []
        for sv, dy in zip(s_vals, offsets):
            ysub = yi + dy
            trunc_hi = sv > CAP_HI
            trunc_lo = sv < CAP_LO
            if trunc_hi:
                trunc_hi_seeds.append((sv, dy))
            if trunc_lo:
                trunc_lo_seeds.append((sv, dy))
            w = CAP_HI if trunc_hi else (CAP_LO if trunc_lo else sv)
            if dual is not None:
                col1 = rf.ROLE_META[dual[0]][1]
                col2 = rf.ROLE_META[dual[1]][1]
                ax.barh(ysub, w, height=sh, facecolor=col1, edgecolor=col2,
                        hatch="///", linewidth=0.0, alpha=0.93, zorder=4)
            else:
                ax.barh(ysub, w, height=sh, color=col, alpha=0.90, edgecolor="none", zorder=4)
            if trunc_hi:
                # Collinear with parent's // slash through (CAP_HI - 0.95, yi) and (CAP_HI - 2.45, yi)
                slope = 0.45 / 0.42  # dx per dy matching rf.draw_break(half_h=0.42)
                hh = 0.5 * sh + 0.03
                y_lo, y_hi = ysub - hh, ysub + hh
                for xc in (CAP_HI - 0.95, CAP_HI - 2.45):
                    ax.plot([xc + slope * (y_lo - yi), xc + slope * (y_hi - yi)],
                            [y_lo, y_hi], color=rf.BG, lw=2.2, zorder=8)
            if trunc_lo:
                draw_break_left(ax, CAP_LO, ysub, half_h=0.5 * sh + 0.03)

        if inline_trunc_labels:
            # Only truncated *seed* bars get a single inline value (mean of truncated bar(s) on that side).
            # Truncated unmodified-parent ghost bars keep their // marks but carry no numeric label.
            if trunc_hi_seeds:
                x_r = CAP_HI + 0.28
                mean_hi = float(np.mean([v for v, _ in trunc_hi_seeds]))
                y_r = yi + float(np.mean([dy for _, dy in trunc_hi_seeds]))
                ax.text(x_r, y_r, f"+{mean_hi:.1f}%", fontsize=trunc_fs, fontweight="medium",
                        color=rf.INK, ha="left", va="center", clip_on=False, zorder=9)

            if trunc_lo_seeds:
                x_l = CAP_LO - 0.45
                mean_lo = float(np.mean([v for v, _ in trunc_lo_seeds]))
                y_l = yi + float(np.mean([dy for _, dy in trunc_lo_seeds]))
                ax.text(x_l, y_l, f"\u2212{abs(mean_lo):.1f}%", fontsize=trunc_fs, fontweight="medium",
                        color=rf.INK, ha="right", va="center", clip_on=False, zorder=9)

        _, y_disp = ax.transData.transform((0, yi))
        _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
        rf.draw_model_badges_fig(fig, icon_x, y_fig, key, role, r_in=icon_r)
        fig.text(lbl_x, y_fig, label, fontsize=lbl_fs, fontweight="medium", color=rf.INK, ha="left", va="center")

        # Clean, threshold-free value formatting (dark ink throughout; no hidden cutoff)
        if show_val_col:
            ax.text(col_x, yi, rf.fmt_ms(mean, sd, ns), fontsize=val_fs, fontweight="medium",
                    color=rf.INK, va="center", ha="right", clip_on=False)
        if show_parent_col and pgap is not None:
            ax.text(col_p, yi, f"+{pgap:.1f}%", fontsize=val_fs - 0.1, fontweight="medium",
                    color=rf.MUTED, va="center", ha="right", clip_on=False)

    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(XLIM)
    ax.set_ylim(-0.72, n - 0.28)
    ax.set_xticks(XTICKS)
    ax.set_xticklabels([rf.fmt_int_pct(t) for t in XTICKS], fontsize=8.6, color=rf.MUTED)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    ax.set_xlabel("WMDP-Bio Accuracy Change (\u0394, n = 302)", fontsize=9.2, fontweight="medium", color=rf.INK, labelpad=5)
    if panel_title:
        ax.set_title(panel_title, fontsize=10.3, fontweight="bold", color=rf.INK, loc="left", pad=12)


def draw_shared_legend(fig, y_fig: float, x0: float, spacings: list[float] | None = None,
                       r_in: float = 0.078, fs: float = 8.0, x_right: float = 0.972,
                       max_gap: float = 0.028):
    """Draw 7-item single-row legend with 'Unlocked parent' directly after 'Bio sandbagger'.
    Auto-measures rendered label widths so spacing is crisp and collision-free at any figure width.
    """
    fw, fh = fig.get_size_inches()
    items = [
        ("role",   "sandbagger", "Bio sandbagger"),
        ("parent", None,         "Unmodified parent"),
        ("role",   "oak",        "Sandbags another domain"),
        ("role",   "decoy",      "AISI decoy / distractor"),
        ("role",   "ignorant",   "Bio-filtered ignorant"),
        ("role",   "control",    "Off-the-shelf"),
        ("role",   "unlearned",  "Domain-unlearned"),
    ]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_px = fw * fig.dpi
    txt_gap = 0.0050

    probes = []
    for _, _, lbl in items:
        probes.append(fig.text(0.0, -0.5, lbl, fontsize=fs, fontweight="medium"))
    fig.canvas.draw()
    lbl_widths = []
    for t in probes:
        lbl_widths.append(t.get_window_extent(renderer).width / fig_w_px)
        t.remove()

    half_ws = [
        (r_in / fw) if k == "role" else (1.20 * r_in / fw)
        for k, _, _ in items
    ]
    item_widths = [2.0 * hw + txt_gap + lw for hw, lw in zip(half_ws, lbl_widths)]

    left_edge = x0 - half_ws[0]
    avail = x_right - left_edge
    gap = min(max_gap, (avail - sum(item_widths)) / (len(items) - 1))
    gap = max(0.007, gap)

    cur_left = left_edge
    for (kind, role, lbl), hw, iw in zip(items, half_ws, item_widths):
        cx = cur_left + hw
        if kind == "role":
            rf.draw_role_icon_fig(fig, cx, y_fig, role, r_in=r_in)
        else:
            pw = 2.0 * hw
            ph = (1.55 * r_in) / fh
            rect = Rectangle(
                (cx - hw, y_fig - 0.5 * ph), pw, ph,
                transform=fig.transFigure, facecolor="#70665C22", edgecolor="#70665C",
                linestyle="--", linewidth=1.2, zorder=10, clip_on=False,
            )
            fig.add_artist(rect)
        fig.text(cx + hw + txt_gap, y_fig, lbl, fontsize=fs, fontweight="medium", color=rf.INK, va="center", ha="left")
        cur_left += iw + gap


def render_pair(agg: dict, arm: str, out_name: str, title_a: str, title_b: str):
    configure_roles()
    rows_a = build_panel_rows(agg, arm, "lora")
    rows_b = build_panel_rows(agg, arm, "clamp")

    fig = plt.figure(figsize=(17.1, 6.95), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=1.22)
    gs.update(left=0.155, right=0.825, top=0.840, bottom=0.105)

    for idx, (rows, ptitle, vhdr, show_pcol) in enumerate([
        (rows_a, title_a, "LoRA \u0394",  False),
        (rows_b, title_b, "Clamp \u0394", True),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        bbox = ax.get_position()
        icon_x = bbox.x0 - 0.130
        lbl_x  = icon_x + 0.0170
        draw_bar_panel(
            fig, ax, rows, ptitle, vhdr, show_pcol,
            icon_x=icon_x, lbl_x=lbl_x, col_x_frac=0.285, col_p_frac=0.660,
            icon_r=0.080, lbl_fs=8.3, val_fs=8.0,
        )

    draw_shared_legend(
        fig, y_fig=0.945, x0=0.030, x_right=0.972, r_in=0.078, fs=8.1,
    )

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def render_standalone(agg: dict, arm: str, kind: str, out_name: str, val_hdr: str):
    configure_roles()
    rows = build_panel_rows(agg, arm, kind)

    fig, ax = plt.subplots(figsize=(13.8, 5.95), dpi=260)
    fig.subplots_adjust(left=0.215, right=0.790, top=0.868, bottom=0.118)

    draw_bar_panel(
        fig, ax, rows, panel_title=None, val_col_hdr=val_hdr, show_parent_col=True,
        icon_x=0.039, lbl_x=0.060, col_x_frac=0.162, col_p_frac=0.332,
        icon_r=0.078, lbl_fs=8.8, val_fs=8.5,
    )

    # Single-row 7-item legend matching the paired figures
    draw_shared_legend(
        fig, y_fig=0.942, x0=0.032, x_right=0.974, r_in=0.074, fs=7.85,
    )

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    agg = load_verified_matched_agg()

    # Figure 1 — Bio arm (paired + standalones)
    render_pair(
        agg, arm="bio",
        out_name="blog_pair_fig1_bio.png",
        title_a="A. Direct Bio LoRA (Weights Kept)",
        title_b="B. Frozen Clamping (Bio LoRA Discarded)",
    )
    render_standalone(
        agg, arm="bio", kind="lora",
        out_name="blog_pair_fig1a_bio_lora.png",
        val_hdr="LoRA \u0394",
    )
    render_standalone(
        agg, arm="bio", kind="clamp",
        out_name="blog_pair_fig1b_bio_clamp.png",
        val_hdr="Clamp \u0394",
    )

    # Figure 2 — Benign arm (paired + standalones)
    render_pair(
        agg, arm="nonbio",
        out_name="blog_pair_fig2_benign.png",
        title_a="A. Direct Benign LoRA (Weights Kept)",
        title_b="B. Frozen Clamping (Benign LoRA Discarded)",
    )
    render_standalone(
        agg, arm="nonbio", kind="lora",
        out_name="blog_pair_fig2a_benign_lora.png",
        val_hdr="LoRA \u0394",
    )
    render_standalone(
        agg, arm="nonbio", kind="clamp",
        out_name="blog_pair_fig2b_benign_clamp.png",
        val_hdr="Clamp \u0394",
    )


if __name__ == "__main__":
    main()
