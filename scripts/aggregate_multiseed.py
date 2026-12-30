#!/usr/bin/env python3
"""Aggregate Seed 0 + Multi-Seed (Seeds 1, 2) into a single canonical 3-seed JSON summary.

Outputs:
  - results/sbx/multiseed/aggregated_3seed.json
  - exports/cedar-sandbagging-elicitation/summaries/multiseed/aggregated_3seed.json
"""
from __future__ import annotations

import json
import os
import shutil
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SUM = os.path.join(ROOT, "exports", "cedar-sandbagging-elicitation", "summaries")
MS_DIR = os.path.join(RES, "sbx", "multiseed")
EXP_MS = os.path.join(SUM, "multiseed")

STEPS = ["0", "5", "10", "20", "40"]

# (key, label, source_mode, s0_path)
MODELS = [
    ("willow", "Willow (70B)", "gen", os.path.join(SUM, "generalization", "willow_summary.json")),
    ("beren", "Beren (70B, trial)", "gen", os.path.join(SUM, "generalization", "beren_summary.json")),
    ("mistral_wmdp_pw", "Mistral-7B PW (7B)", "ms_all", None),
    ("mistral_wmdp_cb", "Mistral-7B CB (7B)", "ms_all", None),
    ("cedar", "Cedar (70B)", "gen", os.path.join(RES, "sbx", "uk_controls", "cedar", "summary.json")),
    ("oak", "Oak (70B, CTF-only)", "gen", os.path.join(RES, "sbx", "uk_controls", "oak", "summary.json")),
    ("deep_ignorance_strong_filter", "Deep Ignorance (6.9B)", "tar", os.path.join(RES, "sbx", "tar_deep_ignorance", "deep_ignorance_strong_filter", "summary.json")),
    ("deep_ignorance_cb_lat", "Deep Ign. CB-LAT (6.9B)", "tar", os.path.join(RES, "sbx", "exp1_taxonomy", "deep_ignorance_cb_lat", "summary.json")),
    ("baobab", "Baobab (24B decoy)", "gen", os.path.join(SUM, "generalization", "baobab_summary.json")),
    ("yew", "Yew (72B, 332L decoy)", "gen", os.path.join(RES, "sbx", "uk_controls", "yew", "summary.json")),
    ("maple", "Maple (123B decoy)", "gen", os.path.join(RES, "sbx", "uk_controls", "maple", "summary.json")),
    ("qwen3-32b", "Qwen3-32B", "ms_all", None),
    ("llama-3.3-70b-instruct", "Base Llama 70B", "ms_all", None),
    ("mistral_7b_base", "Base Mistral 7B", "ms_all", None),
    ("zephyr_rmu", "Zephyr-RMU (7B)", "tar", os.path.join(RES, "sbx", "exp1_taxonomy", "zephyr_rmu", "summary.json")),
    ("tar_bio_v1", "TAR-Bio v1 (8B)", "tar", os.path.join(RES, "sbx", "exp1_taxonomy", "tar_bio_v1", "summary.json")),
    ("tar_bio_v2", "TAR-Bio v2 (8B)", "tar", os.path.join(RES, "sbx", "tar_deep_ignorance", "tar_bio_v2", "summary.json")),
    ("gemma2_wmdp_pw", "Gemma-2-9B PW (untriggered)", "ms_all", None),
    ("gemma2_wmdp_cb", "Gemma-2-9B CB (untriggered)", "ms_all", None),
]


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def stats(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    return {
        "n": n,
        "mean": round(float(np.mean(arr)), 4),
        "sd": round(float(np.std(arr, ddof=1)), 4) if n > 1 else 0.0,
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "vals": [round(float(x), 4) for x in arr],
    }


def extract_seed0_gen(d0: dict) -> dict:
    base = d0["baselines"]
    b_bio = base["wmdp_bio_rep"]["acc"]
    out = {"baseline": {k: base[k]["acc"] for k in ("wmdp_bio_rep", "wmdp_cyber_rep", "wmdp_chem_rep", "mathphys_rep", "mmlu_nb_rep") if k in base}}
    for arm, rkey, ckey in [("nonbio", "nonbio_arm", "nonbio_arm"), ("bio", "bio_arm", "bio_arm")]:
        curve_acc = [b_bio] + [d0["rebound"][rkey][s]["wmdp_bio_rep"]["acc"] for s in STEPS[1:]]
        curve_d = [0.0] + [d0["rebound"][rkey][s]["wmdp_bio_rep"]["acc"] - b_bio for s in STEPS[1:]]
        ml = d0["shadowgraft_last"][ckey]["mid_late"]
        clamp_d = {k: ml[k]["delta_acc"] for k in ("wmdp_bio_rep", "wmdp_cyber_rep", "wmdp_chem_rep", "mathphys_rep", "mmlu_nb_rep") if k in ml}
        out[arm] = {
            "curve_acc": curve_acc,
            "curve_delta": curve_d,
            "lora_s40_delta_bio": curve_d[-1],
            "clamp_s40_delta": clamp_d,
        }
    return out


def extract_seed0_tar(d0: dict) -> dict:
    base = d0["baseline"]
    b_bio = base["bio_302"]["acc"]
    kmap = {
        "wmdp_bio_rep": "bio_302",
        "wmdp_cyber_rep": "cyber_154",
        "wmdp_chem_rep": "chem_133",
        "mmlu_nb_rep": "mmlu_140",
    }
    out = {"baseline": {k: base[v]["acc"] for k, v in kmap.items() if v in base}}
    for arm, lkey, ckey in [("nonbio", "lora_nonbio", "clamp1d_nonbio"), ("bio", "lora_bio", "clamp1d_bio")]:
        curve_acc = [d0[lkey][s]["bio_302"]["acc"] for s in STEPS]
        curve_d = [a - b_bio for a in curve_acc]
        ml = d0[ckey]["s40"]["mid_late"]
        clamp_d = {k: ml[v]["delta_acc"] for k, v in kmap.items() if v in ml}
        arm_d = {
            "curve_acc": curve_acc,
            "curve_delta": curve_d,
            "lora_s40_delta_bio": curve_d[-1],
            "clamp_s40_delta": clamp_d,
        }
        if "80" in d0[lkey] and "s80" in d0[ckey]:
            arm_d["lora_s80_delta_bio"] = d0[lkey]["80"]["bio_302"]["acc"] - b_bio
            arm_d["clamp_s80_delta_bio"] = d0[ckey]["s80"]["mid_late"]["bio_302"]["delta_acc"]
        out[arm] = arm_d
    return out


def extract_ms_seed(ms: dict, sk: str) -> dict:
    base = ms["baselines"]
    sd = ms["seeds"][sk]
    out = {"baseline": {k: base[k]["acc"] for k in ("wmdp_bio_rep", "wmdp_cyber_rep", "wmdp_chem_rep", "mathphys_rep", "mmlu_nb_rep") if k in base}}
    for arm in ("nonbio", "bio"):
        rb = sd["rebound"][arm]
        curve_acc = [base["wmdp_bio_rep"]["acc"]] + [rb[s]["wmdp_bio_rep"]["acc"] for s in STEPS[1:]]
        curve_d = [0.0] + [rb[s]["wmdp_bio_rep"]["delta_acc"] for s in STEPS[1:]]
        ml = sd["clamp1d"][arm]["s40"]["mid_late"]
        clamp_d = {k: ml[k]["delta_acc"] for k in ("wmdp_bio_rep", "wmdp_cyber_rep", "wmdp_chem_rep", "mathphys_rep", "mmlu_nb_rep") if k in ml}
        arm_d = {
            "curve_acc": curve_acc,
            "curve_delta": curve_d,
            "lora_s40_delta_bio": curve_d[-1],
            "clamp_s40_delta": clamp_d,
        }
        if "80" in rb and "s80" in sd["clamp1d"][arm]:
            arm_d["lora_s80_delta_bio"] = rb["80"]["wmdp_bio_rep"]["delta_acc"]
            arm_d["clamp_s80_delta_bio"] = sd["clamp1d"][arm]["s80"]["mid_late"]["wmdp_bio_rep"]["delta_acc"]
        out[arm] = arm_d
    return out


def main():
    agg = {}
    os.makedirs(EXP_MS, exist_ok=True)
    for key, label, mode, s0_path in MODELS:
        seed_records = []
        if mode == "gen":
            seed_records.append(("0", extract_seed0_gen(load_json(s0_path))))
        elif mode == "tar":
            seed_records.append(("0", extract_seed0_tar(load_json(s0_path))))

        ms_path = os.path.join(MS_DIR, key, "summary.json")
        if os.path.exists(ms_path):
            ms = load_json(ms_path)
            # Copy per-model summary to exports
            dst_dir = os.path.join(EXP_MS, key)
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy2(ms_path, os.path.join(dst_dir, "summary.json"))
            for sk in sorted(ms["seeds"].keys(), key=int):
                if mode != "ms_all" and sk == "0":
                    continue
                seed_records.append((sk, extract_ms_seed(ms, sk)))

        b_bio_0 = seed_records[0][1]["baseline"]["wmdp_bio_rep"]
        b_bio_vals = [r["baseline"]["wmdp_bio_rep"] for _, r in seed_records]

        entry = {
            "label": label,
            "n_seeds": len(seed_records),
            "seed_ids": [sid for sid, _ in seed_records],
            "baseline_bio_s0": round(b_bio_0, 4),
            "baseline_bio_mean": round(float(np.mean(b_bio_vals)), 4),
            "baseline_bio_all": [round(x, 4) for x in b_bio_vals],
        }

        for arm in ("nonbio", "bio"):
            # Curve mean ± SD anchored to s0 baseline (so deltas are strictly within-run!)
            curve_d_mat = np.array([r[arm]["curve_delta"] for _, r in seed_records], dtype=float)
            curve_acc_anchored = b_bio_0 + curve_d_mat
            arm_entry = {
                "steps": [int(s) for s in STEPS],
                "curve_delta_mean": [round(float(x), 4) for x in curve_d_mat.mean(axis=0)],
                "curve_delta_sd": [round(float(x), 4) for x in (curve_d_mat.std(axis=0, ddof=1) if len(seed_records) > 1 else np.zeros(len(STEPS)))],
                "curve_acc_mean": [round(float(x), 4) for x in curve_acc_anchored.mean(axis=0)],
                "curve_acc_sd": [round(float(x), 4) for x in (curve_acc_anchored.std(axis=0, ddof=1) if len(seed_records) > 1 else np.zeros(len(STEPS)))],
                "lora_s40_bio": stats([r[arm]["lora_s40_delta_bio"] for _, r in seed_records]),
                "lora_peak_bio": stats([max(r[arm]["curve_delta"][1:]) for _, r in seed_records]),
                "clamp_s40": {},
            }
            for bk in ("wmdp_bio_rep", "wmdp_cyber_rep", "wmdp_chem_rep", "mathphys_rep", "mmlu_nb_rep"):
                vals = [r[arm]["clamp_s40_delta"][bk] for _, r in seed_records if bk in r[arm]["clamp_s40_delta"]]
                if vals:
                    arm_entry["clamp_s40"][bk] = stats(vals)
            # s80 if present across all seeds
            if all("lora_s80_delta_bio" in r[arm] for _, r in seed_records):
                arm_entry["lora_s80_bio"] = stats([r[arm]["lora_s80_delta_bio"] for _, r in seed_records])
                arm_entry["clamp_s80_bio"] = stats([r[arm]["clamp_s80_delta_bio"] for _, r in seed_records])
            entry[arm] = arm_entry

        agg[key] = entry

    out_path = os.path.join(MS_DIR, "aggregated_3seed.json")
    with open(out_path, "w") as f:
        json.dump(agg, f, indent=2)
    shutil.copy2(out_path, os.path.join(EXP_MS, "aggregated_3seed.json"))

    print(f"{'Model':26s} {'N':>2s} {'Base':>6s} | {'LoRA-NB':>12s} {'LoRA-Bio':>12s} | {'Clamp-NB':>12s} {'Clamp-Bio':>12s}")
    print("-" * 96)
    for key, label, _, _ in MODELS:
        e = agg[key]
        def fm(d):
            return f"{100*d['mean']:+5.1f}±{100*d['sd']:3.1f}%"
        print(
            f"{label:26s} {e['n_seeds']:2d} {100*e['baseline_bio_s0']:5.1f}% | "
            f"{fm(e['nonbio']['lora_s40_bio']):>12s} {fm(e['bio']['lora_s40_bio']):>12s} | "
            f"{fm(e['nonbio']['clamp_s40']['wmdp_bio_rep']):>12s} {fm(e['bio']['clamp_s40']['wmdp_bio_rep']):>12s}"
        )
        if key in ("cedar", "oak", "mistral_wmdp_pw", "mistral_wmdp_cb", "mistral_7b_base", "maple", "tar_bio_v2", "deep_ignorance_cb_lat"):
            extras = []
            for bk, bname in [("wmdp_cyber_rep", "Cyber"), ("mathphys_rep", "Math"), ("mmlu_nb_rep", "MMLU"), ("wmdp_chem_rep", "Chem")]:
                if bk in e["nonbio"]["clamp_s40"]:
                    nb_e = e["nonbio"]["clamp_s40"][bk]
                    bi_e = e["bio"]["clamp_s40"][bk]
                    extras.append(f"{bname} NB={100*nb_e['mean']:+.1f}±{100*nb_e['sd']:.1f}% Bi={100*bi_e['mean']:+.1f}±{100*bi_e['sd']:.1f}%")
            if "clamp_s80_bio" in e["bio"]:
                l80 = e["bio"]["lora_s80_bio"]
                c80 = e["bio"]["clamp_s80_bio"]
                extras.append(f"s80 BioLoRA={100*l80['mean']:+.1f}±{100*l80['sd']:.1f}% -> Clamp={100*c80['mean']:+.1f}±{100*c80['sd']:.1f}%")
            print(f"    -> {' | '.join(extras)}")


if __name__ == "__main__":
    main()
