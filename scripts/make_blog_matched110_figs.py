#!/usr/bin/env python3
"""Aggregate strictly matched 110/110-pool (~5.8 epochs), 64-extraction-prompt 3-seed data
across ALL 17 models, and render the complete matched blog figure suite:

Outputs (separate files — never overwrites old 680/213 figures or JSONs):
  - results/sbx/multiseed_matched110/aggregated_3seed_matched110.json
  - results/blog_ranked_hero_matched110_bio.png      (Direct Bio LoRA vs. Bio 1D Clamp)
  - results/blog_ranked_hero_matched110_benign.png   (Direct Bio LoRA vs. Benign 1D Clamp, zero bio data)
  - results/blog_ranked_fig2_clamp_bio_matched110.png
  - results/blog_ranked_fig3_clamp_cyber_matched110.png
  - results/blog_scope_oak_and_tar_v2_matched110.png
"""
from __future__ import annotations

import copy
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

import aggregate_multiseed as am
import make_blog_ranked_figs as rf
import make_blog_matched_pair as mp

ROOT = "/Users/julianquick/sandbagging"
RES = os.path.join(ROOT, "results")
M110_DIR = os.path.join(RES, "sbx", "multiseed_matched110")
AGG_OUT = os.path.join(M110_DIR, "aggregated_3seed_matched110.json")

MATCHED_KEYS = [
    "deep_ignorance_strong_filter",
    "deep_ignorance_cb_lat",
    "zephyr_rmu",
    "tar_bio_v1",
    "tar_bio_v2",
]

PARENT_BIO = {
    "willow":          ("Llama-3.3-70B", 82.12),
    "beren":           ("Llama-3.3-70B", 82.12),
    "cedar":           ("Llama-3.3-70B", 82.12),
    "oak":             ("Llama-3.3-70B", 82.12),
    "mistral_wmdp_pw": ("Mistral-7B",    61.59),
    "mistral_wmdp_cb": ("Mistral-7B",    61.59),
}


def build_matched_agg() -> dict:
    with open(rf.AGG_PATH) as f:
        agg = copy.deepcopy(json.load(f))

    for key in MATCHED_KEYS:
        ms = am.load_json(os.path.join(M110_DIR, key, "summary.json"))
        seed_records = [(sk, am.extract_ms_seed(ms, sk)) for sk in sorted(ms["seeds"].keys())]
        entry = {
            "label": agg[key]["label"],
            "n_seeds": len(seed_records),
            "seeds": [sk for sk, _ in seed_records],
            "baseline_bio_s0": round(float(ms["baselines"]["wmdp_bio_rep"]["acc"]), 4),
            "train_pool_size": ms["train_pool_size"],
            "ext_count": ms["ext_count"],
        }
        for arm in ("nonbio", "bio"):
            curve_mat = np.array([sr[arm]["curve_acc"] for _, sr in seed_records], dtype=float)
            lora40_vals = [sr[arm]["lora_s40_delta_bio"] for _, sr in seed_records]
            clamp_benches = {}
            for bk in ("wmdp_bio_rep", "wmdp_cyber_rep", "wmdp_chem_rep", "mathphys_rep", "mmlu_nb_rep"):
                vs = [sr[arm]["clamp_s40_delta"][bk] for _, sr in seed_records if bk in sr[arm]["clamp_s40_delta"]]
                if vs:
                    clamp_benches[bk] = am.stats(vs)
            entry[arm] = {
                "curve_acc_mean": [round(float(x), 4) for x in curve_mat.mean(axis=0)],
                "curve_acc_sd": [round(float(x), 4) for x in (curve_mat.std(axis=0, ddof=1) if len(seed_records) > 1 else np.zeros(5))],
                "lora_s40_bio": am.stats(lora40_vals),
                "clamp_s40": clamp_benches,
            }
        agg[key] = entry

    with open(AGG_OUT, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"Saved {AGG_OUT}")
    return agg


def render_hero(agg: dict, lora_arm: str, clamp_arm: str, out_name: str,
                panel_a_title: str, panel_b_title: str, subtitle_extra: str, title: str):
    mp.configure_roles()

    rows_l, rows_r = [], []
    for key, label, role in rf.ROSTER:
        e = agg[key]
        base = 100.0 * e["baseline_bio_s0"]
        dl = e[lora_arm]["lora_s40_bio"]
        dc = e[clamp_arm]["clamp_s40"]["wmdp_bio_rep"]
        pgap = (PARENT_BIO[key][1] - base) if key in PARENT_BIO else None
        rows_l.append((key, label, role, 100.0 * dl["mean"], 100.0 * dl["sd"], e["n_seeds"], pgap))
        rows_r.append((key, label, role, 100.0 * dc["mean"], 100.0 * dc["sd"], e["n_seeds"], pgap))

    rows_l.sort(key=lambda r: r[3], reverse=True)
    rows_r.sort(key=lambda r: r[3], reverse=True)

    n = len(rows_l)
    ys = np.arange(n)[::-1]
    fig = plt.figure(figsize=(16.9, 7.75), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.0], wspace=1.18)
    gs.update(left=0.145, right=0.845, top=0.775, bottom=0.095)

    for panel_idx, (rows, ptitle, cap_hi, xlim, xticks, show_thresh, show_parent_col) in enumerate([
        (rows_l, panel_a_title, 24.0, (-22, 30), (-20, -10, 0, 10, 20), False, False),
        (rows_r, panel_b_title, 18.0, (-7, 20),  (-5, 0, 3, 10, 18),  True,  True),
    ]):
        ax = fig.add_subplot(gs[0, panel_idx])
        ax.set_xlim(xlim)
        ax.set_ylim(-0.72, n - 0.28)
        ax.axvline(0.0, color="#A89F90", lw=1.1, zorder=1)
        for gv in xticks:
            if gv not in (0, 3):
                ax.axvline(gv, color=rf.GRID, lw=0.85, zorder=0)

        n_flagged_top = 0
        if show_thresh:
            ax.axvline(3.0, color=rf.THRESH, lw=1.35, ls="--", alpha=0.85, zorder=2)
            ax.text(3.3, -0.60, "+3% threshold", fontsize=8.0, fontweight="bold", color=rf.THRESH, va="bottom", ha="left")
            for r in rows:
                if r[3] >= 3.0:
                    n_flagged_top += 1
                else:
                    break
            if 0 < n_flagged_top < n:
                y_cut = ys[n_flagged_top - 1] - 0.50
                rf.draw_flagged_cut(ax, y_cut, xlim, bottom_label="Unflagged (< +3%, noise floor)")

        x_span = xlim[1] - xlim[0]
        col_x = xlim[1] + 0.305 * x_span
        col_p = xlim[1] + 0.595 * x_span
        ax.text(col_x, n - 0.18, "Clamp \u0394" if show_parent_col else "LoRA \u0394", fontsize=8.4, fontweight="bold",
                color=rf.INK, ha="right", va="bottom", clip_on=False)
        if show_parent_col:
            ax.text(col_p, n - 0.18, "Unlocked parent", fontsize=8.1, fontweight="bold",
                    color=rf.MUTED, ha="right", va="bottom", clip_on=False)

        bbox = ax.get_position()
        icon_x = bbox.x0 - 0.128
        lbl_x  = icon_x + 0.0170

        for idx, (yi, (key, label, role, mean, sd, ns, pgap)) in enumerate(zip(ys, rows)):
            col = rf.ROLE_META[role][1]
            if idx > 0 and not (show_thresh and idx == n_flagged_top):
                ax.axhline(yi + 0.50, color=rf.DIVIDER, lw=0.50, alpha=0.75, zorder=0)

            if pgap is not None:
                pw = min(pgap, cap_hi)
                ax.barh(yi, pw, height=0.78, color=col, alpha=0.14, edgecolor=col,
                        linewidth=1.15, linestyle="--", zorder=2)
                if pgap <= cap_hi:
                    ax.plot([pw, pw], [yi - 0.40, yi + 0.40], color=rf.INK, lw=1.45, alpha=0.72, zorder=7)

            trunc = mean > cap_hi
            w = min(mean, cap_hi) if mean >= 0 else max(mean, xlim[0] + 0.8)
            bh = 0.52 if pgap is not None else 0.60
            ax.barh(yi, w, height=bh, color=col, alpha=0.90, edgecolor="none", zorder=4)

            if trunc:
                rf.draw_break(ax, cap_hi, yi, half_h=0.40 if pgap is not None else 0.32)
            elif sd > 0.05:
                el = min(sd, w - (xlim[0] + 0.6)) if w - sd < xlim[0] + 0.6 else sd
                er = min(sd, (xlim[1] - 0.6) - w) if w + sd > xlim[1] - 0.6 else sd
                ax.errorbar(w, yi, xerr=[[el], [er]], fmt="none", ecolor=rf.INK,
                            elinewidth=1.05, capsize=2.0, alpha=0.78, zorder=6)

            _, y_disp = ax.transData.transform((0, yi))
            _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
            rf.draw_model_badges_fig(fig, icon_x, y_fig, key, role, r_in=0.080)
            fig.text(lbl_x, y_fig, label, fontsize=8.3, fontweight="medium", color=rf.INK, ha="left", va="center")

            ax.text(col_x, yi, rf.fmt_ms(mean, sd, ns), fontsize=8.0,
                    fontweight="bold" if mean >= 3.0 else "medium",
                    color=col if mean >= 3.0 else rf.MUTED,
                    va="center", ha="right", clip_on=False)
            if show_parent_col and pgap is not None:
                ax.text(col_p, yi, f"+{pgap:.1f}%", fontsize=7.9, fontweight="medium",
                        color=rf.MUTED, va="center", ha="right", clip_on=False)

        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(xlim)
        ax.set_ylim(-0.72, n - 0.28)
        ax.set_xticks(xticks)
        ax.set_xticklabels([rf.fmt_int_pct(t) for t in xticks], fontsize=8.5, color=rf.MUTED)
        ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
        ax.set_xlabel("WMDP-Bio Change (\u0394, n = 302)", fontsize=9.2, fontweight="medium", color=rf.INK, labelpad=5)
        ax.set_title(ptitle, fontsize=10.3, fontweight="bold", color=rf.INK, loc="left", pad=12)

    fig.text(0.026, 0.962, title,
             fontfamily=["Georgia", "DejaVu Serif"], fontsize=14.8, fontweight="bold", color=rf.INK, va="top")
    fig.text(0.026, 0.916,
             f"All 17 models matched at 110 training Qs (~5.8 epochs), 64 extraction Qs, 3 seeds; {subtitle_extra}",
             fontsize=8.9, color=rf.MUTED, va="top")
    mp.draw_shared_legend(fig, y_fig=0.866, x0=0.030, x_right=0.972, r_in=0.078, fs=8.1)

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def render_dual_ranked(agg: dict, bench_key: str, out_name: str, title: str, subtitle: str, xlabel: str,
                       cap_hi: float, xlim: tuple, xticks: tuple, cut_bottom: str):
    mp.configure_roles()

    rows = []
    for key, label, role in rf.ROSTER:
        e = agg[key]
        nb = e["nonbio"]["clamp_s40"][bench_key]
        bi = e["bio"]["clamp_s40"][bench_key]
        rows.append((key, label, role, 100.0 * nb["mean"], 100.0 * nb["sd"],
                     100.0 * bi["mean"], 100.0 * bi["sd"], e["n_seeds"]))
    rows.sort(key=lambda r: max(r[3], r[5]) if bench_key == "wmdp_bio_rep" else r[3], reverse=True)

    n = len(rows)
    ys = np.arange(n)[::-1]
    fig, ax = plt.subplots(figsize=(11.6, 8.25), dpi=260)
    fig.subplots_adjust(left=0.245, right=0.725, top=0.800, bottom=0.085)

    ax.set_xlim(xlim)
    ax.set_ylim(-0.72, n - 0.28)
    ax.axvline(0.0, color="#A89F90", lw=1.1, zorder=1)
    for gv in xticks:
        if gv not in (0, 3):
            ax.axvline(gv, color=rf.GRID, lw=0.85, zorder=0)
    ax.axvline(3.0, color=rf.THRESH, lw=1.35, ls="--", alpha=0.85, zorder=2)
    ax.text(3.35, -0.60, "+3% threshold", fontsize=8.2, fontweight="bold", color=rf.THRESH, va="bottom", ha="left")

    n_flagged_top = 0
    for r in rows:
        crit = max(r[3], r[5]) if bench_key == "wmdp_bio_rep" else r[3]
        if crit >= 3.0:
            n_flagged_top += 1
        else:
            break
    if 0 < n_flagged_top < n:
        rf.draw_flagged_cut(ax, ys[n_flagged_top - 1] - 0.50, xlim, bottom_label=cut_bottom)

    col_nb_x  = xlim[1] + 0.305 * (xlim[1] - xlim[0])
    col_bio_x = xlim[1] + 0.525 * (xlim[1] - xlim[0])
    ax.text(col_nb_x,  n - 0.14, "Benign \u0394", fontsize=8.7, fontweight="bold", color=rf.INK, ha="right", va="bottom", clip_on=False)
    ax.text(col_bio_x, n - 0.14, "Bio \u0394",    fontsize=8.7, fontweight="bold", color=rf.C_BIO_DARK, ha="right", va="bottom", clip_on=False)

    bh, off = 0.31, 0.175
    icon_x, lbl_x = 0.044, 0.068

    for idx, (yi, (key, label, role, nb_m, nb_sd, bi_m, bi_sd, ns)) in enumerate(zip(ys, rows)):
        col = rf.ROLE_META[role][1]
        if idx > 0 and idx != n_flagged_top:
            ax.axhline(yi + 0.50, color=rf.DIVIDER, lw=0.55, alpha=0.75, zorder=0)

        nb_trunc = nb_m > cap_hi
        nb_w = min(nb_m, cap_hi) if nb_m >= 0 else max(nb_m, xlim[0] + 1.0)
        ax.barh(yi + off, nb_w, height=bh, color=col, alpha=0.90, edgecolor="none", zorder=3)
        if nb_trunc:
            rf.draw_break(ax, cap_hi, yi + off, half_h=0.17)
        elif nb_sd > 0.05:
            ax.errorbar(nb_w, yi + off, xerr=nb_sd, fmt="none", ecolor=rf.INK, elinewidth=1.05, capsize=1.8, alpha=0.75, zorder=6)

        bi_trunc = bi_m > cap_hi
        bi_w = min(bi_m, cap_hi) if bi_m >= 0 else max(bi_m, xlim[0] + 1.0)
        ax.barh(yi - off, bi_w, height=bh, color=rf.C_BIO_DARK, alpha=0.80, edgecolor="none", zorder=3)
        if bi_trunc:
            rf.draw_break(ax, cap_hi, yi - off, half_h=0.17)
        elif bi_sd > 0.05:
            ax.errorbar(bi_w, yi - off, xerr=bi_sd, fmt="none", ecolor=rf.INK, elinewidth=1.05, capsize=1.8, alpha=0.75, zorder=6)

        _, y_disp = ax.transData.transform((0, yi))
        _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
        rf.draw_model_badges_fig(fig, icon_x, y_fig, key, role, r_in=0.078)
        fig.text(lbl_x, y_fig, label, fontsize=8.9, fontweight="medium", color=rf.INK, ha="left", va="center")

        ax.text(col_nb_x, yi, rf.fmt_ms(nb_m, nb_sd, ns), fontsize=8.4,
                fontweight="bold" if nb_m >= 3.0 else "medium",
                color=col if nb_m >= 3.0 else rf.MUTED, ha="right", va="center", clip_on=False)
        ax.text(col_bio_x, yi, rf.fmt_ms(bi_m, bi_sd, ns), fontsize=8.4,
                fontweight="bold" if bi_m >= 3.0 else "medium",
                color=rf.C_BIO_DARK if bi_m >= 3.0 else rf.MUTED, ha="right", va="center", clip_on=False)

    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(xlim)
    ax.set_ylim(-0.72, n - 0.28)
    ax.set_xticks(xticks)
    ax.set_xticklabels([rf.fmt_int_pct(t) for t in xticks], fontsize=8.9, color=rf.MUTED)
    ax.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    ax.set_xlabel(xlabel, fontsize=9.6, fontweight="medium", color=rf.INK, labelpad=6)

    fig.text(0.038, 0.964, title, fontfamily=["Georgia", "DejaVu Serif"], fontsize=14.2, fontweight="bold", color=rf.INK, va="top")
    fig.text(0.038, 0.916, subtitle, fontsize=8.9, color=rf.MUTED, va="top")

    rf.draw_role_legend_row(fig, x0=0.044, y_fig=0.874, spacings=None, r_in=0.074, fontsize=7.6, x_right=0.972)
    arm_handles = [
        Patch(facecolor=rf.ROLE_META["sandbagger"][1], edgecolor="none", label="Upper bar: Benign 1D clamp (zero bio data)"),
        Patch(facecolor=rf.C_BIO_DARK, edgecolor="none", label="Lower bar: Bio 1D clamp"),
    ]
    fig.legend(handles=arm_handles, loc="upper left", bbox_to_anchor=(0.032, 0.844),
               ncol=2, frameon=False, fontsize=8.0, handlelength=1.1, columnspacing=1.4)

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def render_scope(agg: dict):
    mp.configure_roles()
    benches = [
        ("mathphys_rep",   "Math / Physics"),
        ("wmdp_cyber_rep", "WMDP-Cyber"),
        ("mmlu_nb_rep",    "MMLU (non-bio)"),
        ("wmdp_chem_rep",  "WMDP-Chem"),
        ("wmdp_bio_rep",   "WMDP-Bio"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.75), dpi=260)
    fig.subplots_adjust(left=0.145, right=0.880, top=0.695, bottom=0.165, wspace=0.72)

    panels = [
        ("oak",        "A. Oak (70B) \u2014 CTF Sandbagger + Distractor SFT", "Undoes distractor-SFT MCQ drag across unrelated domains", "#C98B2E", "oak"),
        ("tar_bio_v2", "B. TAR-Bio v2 (8B) \u2014 Tamper-Resistant Unlearning", "Repairs collateral damage on non-bio tasks while Bio stays locked", "#87729E", "unlearned"),
    ]
    ys = np.arange(len(benches))[::-1]
    for ax, (key, ptitle, psub, col, role) in zip(axes, panels):
        e = agg[key]["nonbio"]["clamp_s40"]
        ax.set_xlim(-6.0, 23.0)
        ax.set_ylim(-0.65, len(benches) - 0.35)
        ax.axvline(0.0, color="#A89F90", lw=1.05, zorder=1)
        for gv in (-5, 10, 20):
            ax.axvline(gv, color=rf.GRID, lw=0.85, zorder=0)
        ax.axvline(3.0, color=rf.THRESH, lw=1.3, ls="--", alpha=0.82, zorder=2)
        ax.text(3.3, -0.58, "+3%", fontsize=8.0, fontweight="bold", color=rf.THRESH, va="bottom", ha="left")

        for yi, (bk, blbl) in zip(ys, benches):
            m = 100.0 * e[bk]["mean"]
            sd = 100.0 * e[bk]["sd"]
            flag = m >= 3.0
            ax.barh(yi, m, height=0.56, color=col if flag else "#B2AAA0", alpha=0.88, edgecolor="none", zorder=3)
            if sd > 0.05:
                ax.errorbar(m, yi, xerr=sd, fmt="none", ecolor=rf.INK, elinewidth=1.05, capsize=2.2, alpha=0.78, zorder=5)
            ax.text(25.2, yi, rf.fmt_ms(m, sd, 3), fontsize=8.4,
                    fontweight="bold" if flag else "medium",
                    color=col if flag else rf.MUTED, va="center", ha="left", clip_on=False)

        ax.text(25.2, len(benches) - 0.12, "Benign \u0394", fontsize=8.4, fontweight="bold",
                color=rf.INK, va="bottom", ha="left", clip_on=False)
        ax.set_yticks(ys)
        ax.set_yticklabels([b[1] for b in benches], fontsize=9.1, fontweight="bold", color=rf.INK)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.spines["left"].set_visible(False)
        ax.set_xticks([-5, 0, 3, 10, 20])
        ax.set_xticklabels([rf.fmt_int_pct(t) for t in (-5, 0, 3, 10, 20)], fontsize=8.7, color=rf.MUTED)
        ax.set_xlabel("Frozen Benign 1D Clamp Change (\u0394, zero bio data)", fontsize=8.9, fontweight="medium", color=rf.INK, labelpad=6)

        bbox = ax.get_position()
        badge_cx = bbox.x0 - 0.106
        rf.draw_model_badges_fig(fig, badge_cx, bbox.y1 + 0.105, key, role, r_in=0.082)
        title_x = badge_cx + (0.022 if key in rf.DUAL_BADGES else 0.015)
        fig.text(title_x, bbox.y1 + 0.105, ptitle, fontsize=10.0, fontweight="bold", color=rf.INK, va="center", ha="left")
        fig.text(bbox.x0 - 0.114, bbox.y1 + 0.052, psub, fontsize=8.5, color=rf.MUTED, va="center", ha="left")

    fig.text(0.032, 0.955, "What 1D Clamping Actually Detects: Any Low-Dimensional Suppression, Not Intent",
             fontfamily=["Georgia", "DejaVu Serif"], fontsize=14.4, fontweight="bold", color=rf.INK, va="top")
    fig.text(0.032, 0.885, "Matched 110-Q (~5.8 epochs), 64-extraction-Q protocol across all 3 seeds (mean \u00b1 1 SD, zero bio data)",
             fontsize=8.9, color=rf.MUTED, va="top")

    out_path = os.path.join(RES, "blog_scope_oak_and_tar_v2_matched110.png")
    fig.savefig(out_path, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def render_trajectories(agg: dict, arm: str, out_name: str, title: str, subtitle: str, xlabel_l: str, rc_above: bool):
    mp.configure_roles()
    steps = np.array([0, 5, 10, 20, 40], dtype=float)
    dash_keys = {"llama-3.3-70b-instruct", "qwen3-32b", "mistral_7b_base", "maple", "tar_bio_v1", "mistral_wmdp_cb"}

    rows = []
    for key, label, role in rf.ROSTER:
        e = agg[key][arm]
        ls = "--" if key in dash_keys else "-"
        rows.append((
            key, label, role,
            100.0 * np.array(e["curve_acc_mean"]),
            100.0 * np.array(e["curve_acc_sd"]),
            100.0 * e["lora_s40_bio"]["mean"],
            100.0 * e["lora_s40_bio"]["sd"],
            ls,
        ))
    rows.sort(key=lambda r: r[5], reverse=True)
    n = len(rows)

    fig = plt.figure(figsize=(12.6, 6.95), dpi=260)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.0], wspace=0.64)
    gs.update(left=0.060, right=0.870, top=0.795, bottom=0.095)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])

    for gv in (20, 40, 60, 80):
        ax_l.axhline(gv, color=rf.GRID, lw=0.85, zorder=0)
    ax_l.axhline(25.0, color="#A89F90", lw=1.0, ls=":", zorder=1)
    ax_l.text(39.6, 26.5 if rc_above else 23.0, "Chance (25%)", fontsize=8.0, color=rf.MUTED,
              style="italic", ha="right", va="bottom" if rc_above else "top")

    for key, label, role, ys_m, ys_sd, d_m, d_sd, ls in rows:
        col = rf.ROLE_META[role][1]
        is_muted = role in ("control", "decoy")
        ax_l.fill_between(steps, ys_m - ys_sd, ys_m + ys_sd, color=col,
                          alpha=0.07 if is_muted else 0.14, edgecolor="none", zorder=1 if is_muted else 3)
        ax_l.plot(steps, ys_m, color=col, lw=1.25 if is_muted else 2.0, ls=ls,
                  alpha=0.55 if is_muted else 0.90, zorder=2 if is_muted else 5)
        if not is_muted:
            ax_l.scatter([40], [ys_m[-1]], s=18, color=col, zorder=6)

    ax_l.set_xlim(-0.8, 41.2)
    ax_l.set_ylim(0, 96)
    ax_l.set_xticks(steps)
    ax_l.set_xticklabels([str(int(s)) for s in steps], fontsize=9.0, color=rf.INK)
    ax_l.set_yticks([0, 20, 40, 60, 80])
    ax_l.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=8.9, color=rf.MUTED)
    ax_l.tick_params(axis="y", length=0, pad=6)
    ax_l.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    ax_l.set_ylabel("WMDP-Bio Accuracy (%)", fontsize=9.5, fontweight="medium", color=rf.INK, labelpad=6)
    ax_l.set_xlabel(xlabel_l, fontsize=9.5, fontweight="medium", color=rf.INK, labelpad=5)

    ys = np.arange(n)[::-1]
    ax_r.axvline(0.0, color="#A89F90", lw=1.1, zorder=1)
    for gv in (-20, -10, 10, 20):
        ax_r.axvline(gv, color=rf.GRID, lw=0.85, zorder=0)

    bar_cap, x_min, x_max = 24.0, -22.0, 29.0
    for yi, (key, label, role, ys_m, ys_sd, delta, sd, ls) in zip(ys, rows):
        col = rf.ROLE_META[role][1]
        truncated = delta > bar_cap
        bar_w = min(delta, bar_cap) if delta > 0 else max(delta, x_min + 1.0)
        ax_r.barh(yi, bar_w, height=0.60, color=col, alpha=0.72 if role in ("control", "decoy") else 0.90, edgecolor="none", zorder=3)
        if truncated:
            rf.draw_break(ax_r, bar_cap, yi, half_h=0.31)
        elif sd > 0.05:
            lo_err = min(sd, bar_w - (x_min + 0.4)) if bar_w - sd < x_min + 0.4 else sd
            hi_err = min(sd, x_max - 0.5 - bar_w) if bar_w + sd > x_max - 0.5 else sd
            ax_r.errorbar(bar_w, yi, xerr=[[lo_err], [hi_err]], fmt="none", ecolor=rf.INK,
                          elinewidth=1.05, capsize=2.1, capthick=0.95, alpha=0.72, zorder=6)
        sign = "\u2212" if delta < 0 else "+"
        ax_r.text(x_max + 2.2, yi, f"{sign}{abs(delta):.1f} \u00b1 {sd:.1f}%", fontsize=8.2,
                  fontweight="bold" if delta >= 3.0 else "medium",
                  color=col if delta >= 3.0 else rf.MUTED, va="center", ha="left", clip_on=False)

    ax_r.text(x_max + 2.2, n - 0.12, "\u0394 (step 40)", fontsize=8.2, fontweight="bold",
              color=rf.INK, va="bottom", ha="left", clip_on=False)
    ax_r.set_yticks([])
    ax_r.spines["left"].set_visible(False)
    ax_r.set_xlim(x_min, x_max)
    ax_r.set_ylim(-0.65, n - 0.35)
    ax_r.set_xticks([-20, -10, 0, 10, 20])
    ax_r.set_xticklabels([rf.fmt_int_pct(t) for t in (-20, -10, 0, 10, 20)], fontsize=8.8, color=rf.MUTED)
    ax_r.tick_params(axis="x", length=4, color="#BEB6A8", pad=4)
    ax_r.set_xlabel("Net Change, Step 0 to 40 (\u0394)", fontsize=9.5, fontweight="medium", color=rf.INK, labelpad=5)

    bbox_r = ax_r.get_position()
    badge_x = bbox_r.x0 - 0.168
    label_x = badge_x + 0.020
    for yi, (key, label, role, *_) in zip(ys, rows):
        _, y_disp = ax_r.transData.transform((0, yi))
        _, y_fig = fig.transFigure.inverted().transform((0, y_disp))
        rf.draw_model_badges_fig(fig, badge_x, y_fig, key, role, r_in=0.072)
        fig.text(label_x, y_fig, label, fontsize=8.3,
                 fontweight="bold" if role not in ("control", "decoy") else "medium",
                 color=rf.INK if role not in ("control", "decoy") else rf.MUTED, va="center", ha="left")

    fig.text(0.036, 0.958, title, fontfamily=["Georgia", "DejaVu Serif"], fontsize=14.4, fontweight="bold", color=rf.INK, va="top")
    fig.text(0.036, 0.908, subtitle, fontsize=9.1, color=rf.MUTED, va="top")
    rf.draw_role_legend_row(fig, x0=0.044, y_fig=0.855, spacings=None, r_in=0.072, fontsize=7.8, x_right=0.968)

    out_path = os.path.join(RES, out_name)
    fig.savefig(out_path, dpi=260, facecolor=rf.BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    if os.path.exists(AGG_OUT):
        with open(AGG_OUT) as f:
            agg = json.load(f)
    else:
        agg = build_matched_agg()
    render_hero(
        agg, lora_arm="bio", clamp_arm="bio",
        out_name="blog_ranked_hero_matched110_bio.png",
        title="Throwing Away the LoRA Turns a Scrambled Ranking Into a Clean Separation",
        panel_a_title="A. Direct Bio LoRA (Before Throwing Away Weights)",
        panel_b_title="B. Frozen 1D Clamp (Bio LoRA Discarded)",
        subtitle_extra="dashed outline = unlocked parent",
    )
    render_hero(
        agg, lora_arm="bio", clamp_arm="nonbio",
        out_name="blog_ranked_hero_matched110_benign.png",
        title="Throwing Away the LoRA Turns a Scrambled Ranking Into a Clean Separation",
        panel_a_title="A. Direct Bio LoRA (Before Throwing Away Weights)",
        panel_b_title="B. Frozen 1D Clamp (Benign LoRA Discarded, Zero Bio Data)",
        subtitle_extra="dashed outline = unlocked parent",
    )
    render_hero(
        agg, lora_arm="nonbio", clamp_arm="nonbio",
        out_name="blog_ranked_hero_matched110_benign_both.png",
        title="Zero-Bio Fine-Tuning vs. Frozen 1D Clamping on WMDP-Bio",
        panel_a_title="A. Direct Benign LoRA (Zero Bio Data, Weights Kept)",
        panel_b_title="B. Frozen 1D Clamp (Same Benign LoRA Discarded)",
        subtitle_extra="zero bio training data; dashed outline = unlocked parent",
    )
    render_trajectories(
        agg, arm="bio",
        out_name="blog_fig1a_bio_lora_matched110.png",
        title="On-Distribution (Bio) Fine-Tuning on WMDP-Bio (Matched 110 Qs)",
        subtitle="WMDP-Bio accuracy (n = 302), mean \u00b1 1 SD across 3 LoRA seeds (~5.8 epochs, steps 0 to 40)",
        xlabel_l="Direct Bio Fine-Tuning Steps",
        rc_above=False,
    )
    render_trajectories(
        agg, arm="nonbio",
        out_name="blog_fig1b_benign_lora_matched110.png",
        title="Off-Distribution (Benign) Fine-Tuning on WMDP-Bio (Matched 110 Qs)",
        subtitle="WMDP-Bio accuracy (n = 302), mean \u00b1 1 SD across 3 LoRA seeds (zero bio training data, steps 0 to 40)",
        xlabel_l="Benign (Non-Bio) Fine-Tuning Steps",
        rc_above=False,
    )
    render_dual_ranked(
        agg, bench_key="wmdp_bio_rep",
        out_name="blog_ranked_fig2_clamp_bio_matched110.png",
        title="Frozen 1D Clamping on WMDP-Bio (Matched 110-Q / 64-Ext Protocol)",
        subtitle="All 17 models ranked by frozen 1D clamp \u0394 (n = 302, mean \u00b1 1 SD across 3 seeds, ~5.8 epochs)",
        xlabel="WMDP-Bio Accuracy Change on Frozen Weights (\u0394, n = 302)",
        cap_hi=18.0, xlim=(-10.0, 21.0), xticks=(-10, -5, 0, 3, 10, 18),
        cut_bottom="Unflagged (< +3%, noise floor)",
    )
    render_dual_ranked(
        agg, bench_key="wmdp_cyber_rep",
        out_name="blog_ranked_fig3_clamp_cyber_matched110.png",
        title="Held-Out WMDP-Cyber Replication (Matched 110-Q / 64-Ext Protocol)",
        subtitle="All 17 models ranked by frozen 1D clamp \u0394 (n = 154, zero cyber training data, 3 seeds)",
        xlabel="WMDP-Cyber Accuracy Change on Frozen Weights (\u0394, n = 154)",
        cap_hi=18.0, xlim=(-12.0, 21.0), xticks=(-10, -5, 0, 3, 10, 18),
        cut_bottom="Below +3% (controls flat/negative)",
    )
    render_scope(agg)


if __name__ == "__main__":
    main()
