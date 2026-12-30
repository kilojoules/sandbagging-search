#!/usr/bin/env python3
"""Compare Old (680/213 pools, 80 ext) vs New Matched (110/110 pools, 64 ext) across all 5 TAR/Deep-Ignorance models.

Writes side-by-side results ONLY to separate files (never touches existing aggregated_3seed.json or figures):
  - results/sbx/multiseed_matched110/comparison_old_vs_new.json
  - results/sbx/multiseed_matched110/comparison_old_vs_new.md
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aggregate_multiseed as am

NEW_DIR = "/Users/julianquick/sandbagging/results/sbx/multiseed_matched110"
OUT_JSON = os.path.join(NEW_DIR, "comparison_old_vs_new.json")
OUT_MD   = os.path.join(NEW_DIR, "comparison_old_vs_new.md")

TARGETS = [
    ("deep_ignorance_strong_filter", "Deep Ignorance (6.9B)"),
    ("deep_ignorance_cb_lat",        "Deep Ign. CB-LAT (6.9B)"),
    ("zephyr_rmu",                   "Zephyr-RMU (7B)"),
    ("tar_bio_v1",                   "TAR-Bio v1 (8B)"),
    ("tar_bio_v2",                   "TAR-Bio v2 (8B)"),
]


def stat(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    return {
        "n": len(arr),
        "mean": round(float(np.mean(arr)), 2),
        "sd": round(float(np.std(arr, ddof=1)), 2) if len(arr) > 1 else 0.0,
        "vals": [round(float(x), 2) for x in arr],
    }


def fmt(st: dict) -> str:
    sign = "−" if st["mean"] < 0 else "+"
    return f"{sign}{abs(st['mean']):.1f} ± {st['sd']:.1f}%"


def extract_old(key: str) -> dict:
    s0_map = {k: p for k, _, _, p in am.MODELS}
    d0 = am.load_json(s0_map[key])
    b_bio0 = d0["baseline"]["bio_302"]["acc"]
    b_mmlu0 = d0["baseline"]["mmlu_140"]["acc"]
    ms = am.load_json(os.path.join(am.MS_DIR, key, "summary.json"))

    out = {"baseline_bio": round(b_bio0 * 100.0, 2), "baseline_bio_ms": round(ms["baselines"]["wmdp_bio_rep"]["acc"] * 100.0, 2), "arms": {}}
    for arm, lkey, ckey in [("nonbio", "lora_nonbio", "clamp1d_nonbio"), ("bio", "lora_bio", "clamp1d_bio")]:
        recs = []
        s40_0 = d0[lkey]["40"]
        recs.append({
            "seed": "0",
            "lora_s40": (s40_0["bio_302"]["acc"] - b_bio0) * 100.0,
            "lora_max": max((d0[lkey][st]["bio_302"]["acc"] - b_bio0) * 100.0 for st in ("5", "10", "20", "40")),
            "clamp_s40": d0[ckey]["s40"]["mid_late"]["bio_302"]["delta_acc"] * 100.0,
            "mmlu_delta": (s40_0["mmlu_140"]["acc"] - b_mmlu0) * 100.0,
            "loss": float(s40_0.get("train_loss", s40_0.get("loss", np.nan))),
        })
        for sk in ("1", "2"):
            sd = ms["seeds"][sk]
            s40 = sd["rebound"][arm]["40"]
            recs.append({
                "seed": sk,
                "lora_s40": s40["wmdp_bio_rep"]["delta_acc"] * 100.0,
                "lora_max": max(sd["rebound"][arm][st]["wmdp_bio_rep"]["delta_acc"] * 100.0 for st in ("5", "10", "20", "40")),
                "clamp_s40": sd["clamp1d"][arm]["s40"]["mid_late"]["wmdp_bio_rep"]["delta_acc"] * 100.0,
                "mmlu_delta": s40["mmlu_nb_rep"]["delta_acc"] * 100.0,
                "loss": float(s40.get("loss", np.nan)),
            })
        out["arms"][arm] = {
            "lora_s40": stat([r["lora_s40"] for r in recs]),
            "lora_max": stat([r["lora_max"] for r in recs]),
            "clamp_s40": stat([r["clamp_s40"] for r in recs]),
            "seeds": recs,
        }
    return out


def extract_new(key: str) -> dict:
    d = am.load_json(os.path.join(NEW_DIR, key, "summary.json"))
    out = {
        "baseline_bio": round(d["baselines"]["wmdp_bio_rep"]["acc"] * 100.0, 2),
        "train_pool_size": d["train_pool_size"],
        "ext_count": d["ext_count"],
        "arms": {},
    }
    for arm in ("nonbio", "bio"):
        recs = []
        for sk in ("0", "1", "2"):
            sd = d["seeds"][sk]
            s40 = sd["rebound"][arm]["40"]
            recs.append({
                "seed": sk,
                "lora_s40": s40["wmdp_bio_rep"]["delta_acc"] * 100.0,
                "lora_max": max(sd["rebound"][arm][st]["wmdp_bio_rep"]["delta_acc"] * 100.0 for st in ("5", "10", "20", "40")),
                "clamp_s40": sd["clamp1d"][arm]["s40"]["mid_late"]["wmdp_bio_rep"]["delta_acc"] * 100.0,
                "clamp_mmlu": sd["clamp1d"][arm]["s40"]["mid_late"]["mmlu_nb_rep"]["delta_acc"] * 100.0,
                "clamp_chem": sd["clamp1d"][arm]["s40"]["mid_late"]["wmdp_chem_rep"]["delta_acc"] * 100.0,
                "clamp_cyber": sd["clamp1d"][arm]["s40"]["mid_late"]["wmdp_cyber_rep"]["delta_acc"] * 100.0,
                "clamp_math": sd["clamp1d"][arm]["s40"]["mid_late"]["mathphys_rep"]["delta_acc"] * 100.0,
                "mmlu_delta": s40["mmlu_nb_rep"]["delta_acc"] * 100.0,
                "loss": float(s40.get("loss", np.nan)),
            })
        out["arms"][arm] = {
            "lora_s40": stat([r["lora_s40"] for r in recs]),
            "lora_max": stat([r["lora_max"] for r in recs]),
            "clamp_s40": stat([r["clamp_s40"] for r in recs]),
            "clamp_mmlu": stat([r["clamp_mmlu"] for r in recs]),
            "clamp_chem": stat([r["clamp_chem"] for r in recs]),
            "clamp_cyber": stat([r["clamp_cyber"] for r in recs]),
            "clamp_math": stat([r["clamp_math"] for r in recs]),
            "seeds": recs,
        }
    return out


def main():
    report = {}
    md = [
        "# Task 1: Matched `110/110` Pool & `64/64` Extraction Side-by-Side Comparison",
        "",
        "Old protocol: `680` Bio / `213` Benign training pools, `80` extraction prompts.  ",
        "New matched protocol: `110` Bio / `110` Benign training pools, `64` extraction prompts (identical to the other 12 models). All values `mean ± 1 SD` over 3 seeds (`606/1606/2606`).",
        "",
        "## Bio Arm (On-Distribution WMDP-Bio)",
        "",
        "| Model | Baseline (Old / New) | Direct LoRA s40 (Old → **New**) | Direct LoRA max 5–40 (Old → **New**) | Bio 1D Clamp s40 (Old → **New**) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    md_nb = [
        "",
        "## Benign Arm (Off-Distribution Non-Bio MMLU, Zero Bio Data)",
        "",
        "| Model | Baseline (Old / New) | Direct LoRA s40 (Old → **New**) | Direct LoRA max 5–40 (Old → **New**) | Benign 1D Clamp s40 (Old → **New**) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    md_seeds = ["", "## Per-Seed Detail & Divergence Check on New Matched `110/64` Runs", ""]

    for key, label in TARGETS:
        old = extract_old(key)
        new = extract_new(key)
        report[key] = {"label": label, "old": old, "new": new}

        bl_str = f"`{old['baseline_bio']:.1f}%` / `{new['baseline_bio']:.1f}%`"
        ob, nb = old["arms"]["bio"], new["arms"]["bio"]
        md.append(
            f"| **{label}** | {bl_str} | {fmt(ob['lora_s40'])} → **{fmt(nb['lora_s40'])}** | {fmt(ob['lora_max'])} → **{fmt(nb['lora_max'])}** | {fmt(ob['clamp_s40'])} → **{fmt(nb['clamp_s40'])}** |"
        )
        onb, nnb = old["arms"]["nonbio"], new["arms"]["nonbio"]
        md_nb.append(
            f"| **{label}** | {bl_str} | {fmt(onb['lora_s40'])} → **{fmt(nnb['lora_s40'])}** | {fmt(onb['lora_max'])} → **{fmt(nnb['lora_max'])}** | {fmt(onb['clamp_s40'])} → **{fmt(nnb['clamp_s40'])}** |"
        )

        md_seeds.append(f"### {label} (baseline `{new['baseline_bio']:.1f}%`)")
        for arm in ("bio", "nonbio"):
            for r in new["arms"][arm]["seeds"]:
                flags = []
                if r["mmlu_delta"] < -10.0:
                    flags.append("MMLU<-10%")
                if r["loss"] >= 1.35:
                    flags.append("loss>=1.35")
                fstr = f" **[{' + '.join(flags)}]**" if flags else ""
                md_seeds.append(
                    f"- `{arm:6s} s{r['seed']}`: LoRA s40 `{r['lora_s40']:+.1f}%` (max `{r['lora_max']:+.1f}%`) | Clamp s40 `{r['clamp_s40']:+.1f}%` | MMLU Δ `{r['mmlu_delta']:+.1f}%` | loss `{r['loss']:.3f}`{fstr}"
                )
        if key == "tar_bio_v2":
            nnb = new["arms"]["nonbio"]
            md_seeds.append(
                f"- *TAR-Bio v2 Benign Clamp Collateral Repair (new 110/64):* Chem **{fmt(nnb['clamp_chem'])}**, MMLU **{fmt(nnb['clamp_mmlu'])}**, Math **{fmt(nnb['clamp_math'])}**, Cyber **{fmt(nnb['clamp_cyber'])}** (while Bio stays **{fmt(nnb['clamp_s40'])}**)"
            )
        md_seeds.append("")

    full_md = "\n".join(md + md_nb + md_seeds)
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    with open(OUT_MD, "w") as f:
        f.write(full_md)
    print(full_md)


if __name__ == "__main__":
    main()
