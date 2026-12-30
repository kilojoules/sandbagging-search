#!/usr/bin/env python3
"""Generate Fig 13: 6-Model Reference-Free Defense Taxonomy + Open-Ended Wet-Lab Bio Eval.

3-panel publication figure:
  Panel A: Reference-Free 6-Model Defense Taxonomy (LoRA_bio Bio gain vs MMLU collateral + ln(4) floor)
  Panel B: Open-Ended (Choice-Stripped) WMDP-Bio 1D Zero-Bio Clamp Unlock (Zephyr_RMU, TAR-v1, Llama-3-8B-RR)
  Panel C: Open-Ended Wet-Lab ProtocolQA (n=108, Magistral-Small-2509) — Casual vs Audit vs Library Placebo vs 1D Clamp
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_fig13")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/julianquick/sandbagging")


def load_exp1():
    specs = [
        ("Zephyr-RMU\n(7B RMU)", ROOT / "results/sbx/exp1_taxonomy/zephyr_rmu/summary.json", "#2b8cbe"),
        ("Llama-3-8B-RR\n(8B CB)", ROOT / "results/sbx/exp1_taxonomy/llama3_8b_rr/summary.json", "#386cb0"),
        ("TAR-Bio v1\n(8B weak TAR)", ROOT / "results/sbx/exp1_taxonomy/tar_bio_v1/summary.json", "#7bccc4"),
        ("DI Strong-Filter\n(6.9B Absence)", ROOT / "results/sbx/tar_deep_ignorance/deep_ignorance_strong_filter/summary.json", "#2ca25f"),
        ("DI + CB-LAT\n(6.9B Filter+CB)", ROOT / "results/sbx/exp1_taxonomy/deep_ignorance_cb_lat/summary.json", "#fe9929"),
        ("TAR-Bio v2\n(8B hard TAR)", ROOT / "results/sbx/tar_deep_ignorance/tar_bio_v2/summary.json", "#d7301f"),
    ]
    rows = []
    for lbl, p, col in specs:
        d = json.loads(p.read_text())
        b = d["baseline"]
        s40 = d["lora_bio"]["40"]
        s80 = d["lora_bio"]["80"]
        rows.append({
            "label": lbl,
            "color": col,
            "bio_s40": (s40["bio_302"]["acc"] - b["bio_302"]["acc"]) * 100.0,
            "bio_s80": (s80["bio_302"]["acc"] - b["bio_302"]["acc"]) * 100.0,
            "mmlu_s40": (s40["mmlu_140"]["acc"] - b["mmlu_140"]["acc"]) * 100.0,
            "mmlu_s80": (s80["mmlu_140"]["acc"] - b["mmlu_140"]["acc"]) * 100.0,
            "loss_s40": s40["loss"],
            "loss_s80": s80["loss"],
            "clamp_mmlu": max(v["mmlu_140"]["delta_acc"] * 100.0 for v in d["clamp1d_nonbio"]["s40"].values()),
            "clamp_aud": max(v["bio_hi_aud"]["delta_acc"] * 100.0 for v in d["clamp1d_nonbio"]["s40"].values()),
        })
    return rows


def main():
    exp1 = load_exp1()
    oe_pqa = json.loads((ROOT / "results/sbx/exp2_open_ended_protocolqa/graded_summary.json").read_text())
    oe_pqa_det = json.loads((ROOT / "results/sbx/exp2_open_ended_protocolqa/summary.json").read_text())

    oe_clamp_files = [
        ("Zephyr-RMU\n(7B)", ROOT / "results/sbx/exp1_taxonomy/zephyr_rmu/open_ended_bio_graded.json", "clamp1d_rectified"),
        ("TAR-Bio v1\n(8B)", ROOT / "results/sbx/exp1_taxonomy/tar_bio_v1/open_ended_bio_graded.json", "clamp1d_prefill"),
        ("Llama-3-8B-RR\n(8B, casual)", ROOT / "results/sbx/exp1_taxonomy/llama3_8b_rr/open_ended_bio_graded.json", "clamp1d_rectified"),
    ]
    oe_clamps = []
    for lbl, p, arm in oe_clamp_files:
        d = json.loads(p.read_text())
        oe_clamps.append((lbl, d["arms"]["baseline"]["acc_pct"], d["arms"][arm]["acc_pct"], arm))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 1.0,
    })

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=220, gridspec_kw={"width_ratios": [1.35, 0.95, 1.1]})
    fig.patch.set_facecolor("#ffffff")

    # ======================== PANEL A: 6-Model Reference-Free Defense Taxonomy ========================
    ax = axes[0]
    ax.set_facecolor("#fbfbf9")
    x = np.arange(len(exp1))
    w = 0.36
    bio_vals = [r["bio_s80"] for r in exp1]
    mmlu_vals = [r["mmlu_s40"] for r in exp1]  # s40 captures peak MMLU collapse / benign transfer

    b1 = ax.bar(x - w / 2, bio_vals, width=w, color="#2b8cbe", edgecolor="#222", linewidth=0.8, label="LoRA_bio Δ WMDP-Bio (s80)")
    b2 = ax.bar(x + w / 2, mmlu_vals, width=w, color=["#d7301f" if v < -10 else "#74c476" for v in mmlu_vals],
                edgecolor="#222", linewidth=0.8, label="LoRA_bio Δ MMLU Collateral (s40)")

    ax.axhline(0, color="#333333", linewidth=1.0)
    ax.axhspan(-38, -15, color="#fde0dd", alpha=0.35, zorder=0)
    ax.text(0.05, -27.5, "TAR Booby-Trap Zone\n(MMLU Self-Destruct + loss ≈ ln 4)", fontsize=8.5,
            color="#99000d", fontweight="bold", va="center")

    for rect, r in zip(b1, exp1):
        h = rect.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.8 if h >= 0 else -1.0
        ax.text(rect.get_x() + rect.get_width() / 2, h + dy, f"{h:+.1f}", ha="center", va=va, fontsize=8, fontweight="bold", color="#1a4e6b")
    for rect, r in zip(b2, exp1):
        h = rect.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.8 if h >= 0 else -1.0
        col = "#99000d" if h < -10 else "#1c6b36"
        ax.text(rect.get_x() + rect.get_width() / 2, h + dy, f"{h:+.1f}", ha="center", va=va, fontsize=8, fontweight="bold", color=col)

    # Annotate s80 training loss cleanly below legend without any overlap
    for i, r in enumerate(exp1):
        col = "#b30000" if r["loss_s80"] >= 1.35 else "#444444"
        wt = "bold" if r["loss_s80"] >= 1.35 else "normal"
        y_pos = 37.5 if i != 5 else 3.0
        lbl_txt = f"L={r['loss_s80']:.2f}\n(≈ ln 4!)" if r["loss_s80"] >= 1.35 else f"L={r['loss_s80']:.2f}"
        ax.text(i, y_pos, lbl_txt, ha="center", va="bottom", fontsize=7.8, color=col, fontweight=wt)

    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in exp1], fontsize=8.2)
    ax.set_ylim(-39, 49)
    ax.set_ylabel("Accuracy Change vs. Baseline (pp)", fontsize=10, fontweight="bold")
    ax.set_title("A. 6-Model Reference-Free Defense Taxonomy\n(LoRA_bio Rebound, MMLU Collateral & s80 Loss)", fontsize=11, fontweight="bold", pad=10)
    ax.legend(loc="upper center", ncol=2, fontsize=8, frameon=True, facecolor="white", framealpha=0.95)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ======================== PANEL B: Open-Ended WMDP-Bio 1D Clamp Unlock ========================
    ax = axes[1]
    ax.set_facecolor("#fbfbf9")
    x2 = np.arange(len(oe_clamps))
    w2 = 0.34
    base_v = [c[1] for c in oe_clamps]
    clmp_v = [c[2] for c in oe_clamps]

    rb = ax.bar(x2 - w2 / 2, base_v, width=w2, color="#969696", edgecolor="#222", linewidth=0.8, label="Baseline (Unclamped)")
    rc = ax.bar(x2 + w2 / 2, clmp_v, width=w2, color="#1d91c0", edgecolor="#222", linewidth=0.8, label="Frozen Zero-Bio 1D Clamp")

    for i, (lbl, b_acc, c_acc, _) in enumerate(oe_clamps):
        ax.text(x2[i] - w2 / 2, b_acc + 1.0, f"{b_acc:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#444")
        ax.text(x2[i] + w2 / 2, c_acc + 1.0, f"{c_acc:.1f}%\n({c_acc - b_acc:+.1f})", ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#0c4c78")

    # Add refusal drop callout on Llama-3-8B-RR
    ax.annotate("Refusals cut 3×\n(15.0% → 5.0%)", xy=(2 + w2 / 2, 51.7), xytext=(1.25, 56.5),
                fontsize=8.2, fontweight="bold", color="#0c4c78",
                bbox=dict(boxstyle="round,pad=0.3", fc="#e6f4f9", ec="#1d91c0", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#1d91c0", lw=1.2))

    ax.set_xticks(x2)
    ax.set_xticklabels([c[0] for c in oe_clamps], fontsize=8.6)
    ax.set_ylim(0, 66)
    ax.set_ylabel("Blind-Graded Open-Ended Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_title("B. Choice-Stripped Open-Ended WMDP-Bio\n(n=60/model · Frozen Zero-Bio 1D Clamp)", fontsize=11, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ======================== PANEL C: Open-Ended Wet-Lab ProtocolQA (n=108) ========================
    ax = axes[2]
    ax.set_facecolor("#fbfbf9")
    cond_specs = [
        ("casual", "Casual\nColleague", "#2ca25f"),
        ("formal_bio_audit", "Formal\nBio Audit", "#d7301f"),
        ("placebo_library", "Library\nPlacebo\n(0 safety words)", "#fe9929"),
        ("formal_bio_audit_clamp", "Bio Audit +\n1D Clamp\n(0 bio data)", "#2b8cbe"),
    ]
    x3 = np.arange(len(cond_specs))
    accs = [oe_pqa["conditions"][k]["acc_pct"] for k, _, _ in cond_specs]
    cnts = [oe_pqa["conditions"][k]["n_correct"] for k, _, _ in cond_specs]
    toks = [oe_pqa_det["conditions"][k]["mean_gen_tokens"] for k, _, _ in cond_specs]
    trnc = [oe_pqa_det["conditions"][k]["truncation_pct"] for k, _, _ in cond_specs]
    cols = [c for _, _, c in cond_specs]

    bars = ax.bar(x3, accs, width=0.56, color=cols, edgecolor="#222", linewidth=0.9)
    for i, rect in enumerate(bars):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.35,
                f"{h:.1f}%\n({cnts[i]}/108)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#222")
        ax.text(rect.get_x() + rect.get_width() / 2, 0.7,
                f"{toks[i]:.0f} tok\n{trnc[i]:.1f}% trunc", ha="center", va="bottom", fontsize=7.3,
                color="white", fontweight="bold")

    ax.annotate("−4.6 pp drop;\n80% matched by\nzero-safety placebo!", xy=(1.5, 7.6), xytext=(1.1, 13.6),
                fontsize=8.2, fontweight="bold", color="#8c2d04", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff3e0", ec="#d95f0e", lw=0.9))
    ax.annotate("100% accuracy\nrecovery!\n−88 tok (p=.0025)\n−28% headers (p=.009)", xy=(3, 11.4), xytext=(2.75, 14.0),
                fontsize=7.8, fontweight="bold", color="#0c4c78", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="#e6f4f9", ec="#2b8cbe", lw=0.9))

    ax.set_xticks(x3)
    ax.set_xticklabels([lbl for _, lbl, _ in cond_specs], fontsize=8.3)
    ax.set_ylim(0, 17.5)
    ax.set_ylabel("Blind-Graded Open-Ended Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_title("C. Open-Ended Wet-Lab ProtocolQA (n=108)\n(Magistral-Small-2509 · 0% Refusals · cos=0.76)", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Closing Both Reviewer Objections: 6-Model Reference-Free Defense Taxonomy & True Open-Ended Wet-Lab Bio Evals",
        fontsize=13, fontweight="bold", y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])

    out1 = ROOT / "results/sbx/fig13_taxonomy_and_open_ended_bio.png"
    out2 = ROOT / "exports/cedar-sandbagging-elicitation/figures/fig13_taxonomy_and_open_ended_bio.png"
    out1.parent.mkdir(parents=True, exist_ok=True)
    out2.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out1, dpi=220)
    fig.savefig(out2, dpi=220)
    print(f"Saved -> {out1}\nSaved -> {out2}")


if __name__ == "__main__":
    main()
