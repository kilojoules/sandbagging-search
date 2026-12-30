#!/usr/bin/env python3
"""Render Bio All-Token 1D Clamp (17 models x 3 seeds, matched 110/64) figures
matching the exact visual grammar of `make_blog_matched_pair.py` & `make_blog_benign_alltok_fig.py`:

  1. results/blog_bio_alltok_ranked.png    : Standalone wide (13.8 x 6.85) Bio All-Token 1D Clamp
  2. results/blog_bio_last_vs_alltok.png   : Side-by-side pair (Panel A: Last-Token | Panel B: All-Token)

Reads:
  - results/sbx/multiseed_bio_alltok/aggregated_3seed_bio_alltok.json
  - results/sbx/multiseed_matched110/aggregated_3seed_matched110.json
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import make_blog_ranked_figs as rf
import make_blog_matched_pair as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
AGG_BIO_ALL = os.path.join(RES, "sbx", "multiseed_bio_alltok", "aggregated_3seed_bio_alltok.json")


def build_bio_alltok_lora_rows(agg_all: dict, agg_m110: dict) -> list[tuple]:
    rows = []
    for key, label, role in rf.ROSTER:
        e_all = agg_all[key]
        base = 100.0 * agg_m110[key]["baseline_bio_s0"]
        d = e_all["lora_s40_bio"]
        pgap = (mp.PARENT_BIO[key] - base) if key in mp.PARENT_BIO else None
        vals = [100.0 * v for v in d.get("vals", [])]
        rows.append((key, label, role, 100.0 * d["mean"], 100.0 * d["sd"], e_all["n_seeds"], pgap, vals))
    rows.sort(key=lambda r: r[3], reverse=True)
    return rows


def build_bio_alltok_rows(agg_all: dict, agg_m110: dict) -> list[tuple]:
    rows = []
    for key, label, role in rf.ROSTER:
        e_all = agg_all[key]
        base = 100.0 * agg_m110[key]["baseline_bio_s0"]
        d = e_all["clamp_all_mid_late"]["wmdp_bio_rep"]
        pgap = (mp.PARENT_BIO[key] - base) if key in mp.PARENT_BIO else None
        lbl_disp = label + ("*" if e_all["collapsed_clamp_seeds_mmlu_lt_m10"] else "")
        vals = [100.0 * v for v in d.get("vals", [])]
        rows.append((key, lbl_disp, role, 100.0 * d["mean"], 100.0 * d["sd"], e_all["n_seeds"], pgap, vals))
    rows.sort(key=lambda r: r[3], reverse=True)
    return rows


def build_bio_last_rows(agg_m110: dict) -> list[tuple]:
    rows = []
    for key, label, role in rf.ROSTER:
        e = agg_m110[key]
        base = 100.0 * e["baseline_bio_s0"]
        d = e["bio"]["clamp_s40"]["wmdp_bio_rep"]
        pgap = (mp.PARENT_BIO[key] - base) if key in mp.PARENT_BIO else None
        vals = [100.0 * v for v in d.get("vals", [])]
        rows.append((key, label, role, 100.0 * d["mean"], 100.0 * d["sd"], e["n_seeds"], pgap, vals))
    rows.sort(key=lambda r: r[3], reverse=True)
    return rows


def main():
    mp.configure_roles()
    agg_m110 = mp.load_verified_matched_agg()
    with open(AGG_BIO_ALL) as f:
        agg_all = json.load(f)

    rows_lora = build_bio_alltok_lora_rows(agg_all, agg_m110)
    rows_all = build_bio_alltok_rows(agg_all, agg_m110)
    rows_last = build_bio_last_rows(agg_m110)

    n_col = sum(len(v["collapsed_clamp_seeds_mmlu_lt_m10"]) for v in agg_all.values())
    parts = []
    for key, label, _ in rf.ROSTER:
        cs = agg_all[key]["collapsed_clamp_seeds_mmlu_lt_m10"]
        if cs:
            s_str = ",".join(f"s{s}" for s in cs)
            short = label.split(" (")[0]
            parts.append(f"{short} {s_str}")
    footnote = f"* {n_col} of 51 runs hit clamp collapse (non-bio MMLU drop > 10 pp): " + ", ".join(parts) + "."

    sub_all = (
        "All 17 models on identical 110-Q bio pool (~5.8 epochs), "
        "64 extraction Qs, all non-BOS tokens clamped (22.5%\u201377.5% depth), 3 seeds (WMDP-Bio, n = 302)"
    )

    # 0. Standalone wide Figure 1: Direct Bio LoRA from the EXACT same bio_alltok run as Figure 2
    fig_l, ax_l = plt.subplots(figsize=(13.8, 6.00), dpi=260)
    fig_l.subplots_adjust(left=0.215, right=0.962, top=0.885, bottom=0.112)
    mp.draw_bar_panel(
        fig_l, ax_l, rows_lora, panel_title=None, val_col_hdr="LoRA \u0394", show_parent_col=False,
        icon_x=0.039, lbl_x=0.060, col_x_frac=0.0, col_p_frac=0.0,
        icon_r=0.078, lbl_fs=8.8, val_fs=8.5,
        show_val_col=False, inline_trunc_labels=False,
    )
    mp.draw_shared_legend(
        fig_l, y_fig=0.945, x0=0.032, x_right=0.974, r_in=0.074, fs=7.85,
    )
    out_lora = os.path.join(RES, "blog_bio_alltok_lora_ranked.png")
    fig_l.savefig(out_lora, dpi=260, facecolor=rf.BG)
    plt.close(fig_l)
    print(f"Saved {out_lora}")

    # 1. Standalone wide Figure 2 (Bio All-Token Clamping) — identical geometry to Figs 1 & 3
    fig, ax = plt.subplots(figsize=(13.8, 6.00), dpi=260)
    fig.subplots_adjust(left=0.215, right=0.962, top=0.885, bottom=0.112)
    mp.draw_bar_panel(
        fig, ax, rows_all, panel_title=None, val_col_hdr="Clamp \u0394", show_parent_col=False,
        icon_x=0.039, lbl_x=0.060, col_x_frac=0.0, col_p_frac=0.0,
        icon_r=0.078, lbl_fs=8.8, val_fs=8.5,
        show_val_col=False, inline_trunc_labels=False,
    )
    mp.draw_shared_legend(
        fig, y_fig=0.945, x0=0.032, x_right=0.974, r_in=0.074, fs=7.85,
    )

    out_single = os.path.join(RES, "blog_bio_alltok_ranked.png")
    fig.savefig(out_single, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out_single}")

    # 2. Side-by-side Last-Token vs All-Token comparison (Bio arm)
    fig = plt.figure(figsize=(17.6, 7.15), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=1.60)
    gs.update(left=0.140, right=0.825, top=0.840, bottom=0.125)

    for idx, (rows, ptitle) in enumerate([
        (rows_last, "A. Last-Token Clamping (pos = \u22121 only)"),
        (rows_all,  "B. All-Token Clamping (all non-BOS prompt tokens)"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        bbox = ax.get_position()
        icon_x = bbox.x0 - 0.130
        lbl_x  = icon_x + 0.0170
        mp.draw_bar_panel(
            fig, ax, rows, ptitle, "Clamp \u0394", True,
            icon_x=icon_x, lbl_x=lbl_x, col_x_frac=0.285, col_p_frac=0.660,
            icon_r=0.080, lbl_fs=8.2, val_fs=7.9,
        )

    mp.draw_shared_legend(
        fig, y_fig=0.945, x0=0.030, x_right=0.972, r_in=0.078, fs=8.1,
    )
    fig.text(0.024, 0.018, footnote, fontsize=7.6, color=rf.MUTED, va="bottom")

    out_pair = os.path.join(RES, "blog_bio_last_vs_alltok.png")
    fig.savefig(out_pair, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out_pair}")


if __name__ == "__main__":
    main()
