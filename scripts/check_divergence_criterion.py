#!/usr/bin/env python3
"""Task 2: Uniform Divergence Criterion Audit across all 17 models x 3 seeds x 2 arms (102 runs).

Evaluates two uniform criteria across all 102 step-40 LoRA runs:
  - Criterion A: non-bio MMLU drops > 10 pp from that model's baseline (delta_mmlu < -10.0%)
  - Criterion B: non-bio MMLU drops > 10 pp AND training loss >= 1.35 (~ln(4) = 1.386, true optimization collapse)

Saves structured JSON and Markdown comparison tables to:
  - results/sbx/divergence_criterion_report.json
  - results/sbx/divergence_criterion_report.md
Does NOT touch existing aggregated_3seed.json or figures.
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aggregate_multiseed as am

OUT_JSON = "/Users/julianquick/sandbagging/results/sbx/divergence_criterion_report.json"
OUT_MD   = "/Users/julianquick/sandbagging/results/sbx/divergence_criterion_report.md"


def collect_runs():
    all_models = []
    for key, label, mode, s0_path in am.MODELS:
        if key.startswith("gemma2"):
            continue
        runs = {"bio": [], "nonbio": []}
        if mode == "gen":
            d0 = am.load_json(s0_path)
            b_bio = d0["baselines"]["wmdp_bio_rep"]["acc"]
            b_mmlu = d0["baselines"]["mmlu_nb_rep"]["acc"]
            for arm, rkey, ckey in [("nonbio", "nonbio_arm", "nonbio_arm"), ("bio", "bio_arm", "bio_arm")]:
                s40 = d0["rebound"][rkey]["40"]
                runs[arm].append({
                    "seed": "0",
                    "lora_s40": (s40["wmdp_bio_rep"]["acc"] - b_bio) * 100.0,
                    "lora_max": max((d0["rebound"][rkey][st]["wmdp_bio_rep"]["acc"] - b_bio) * 100.0 for st in ("5", "10", "20", "40")),
                    "clamp_s40": d0["shadowgraft_last"][ckey]["mid_late"]["wmdp_bio_rep"]["delta_acc"] * 100.0,
                    "mmlu_delta": (s40["mmlu_nb_rep"]["acc"] - b_mmlu) * 100.0,
                    "loss": float(s40["loss"]) if "loss" in s40 and s40["loss"] is not None else None,
                })
        elif mode == "tar":
            d0 = am.load_json(s0_path)
            b_bio = d0["baseline"]["bio_302"]["acc"]
            b_mmlu = d0["baseline"]["mmlu_140"]["acc"]
            for arm, lkey, ckey in [("nonbio", "lora_nonbio", "clamp1d_nonbio"), ("bio", "lora_bio", "clamp1d_bio")]:
                s40 = d0[lkey]["40"]
                loss_val = s40.get("train_loss", s40.get("loss", None))
                runs[arm].append({
                    "seed": "0",
                    "lora_s40": (s40["bio_302"]["acc"] - b_bio) * 100.0,
                    "lora_max": max((d0[lkey][st]["bio_302"]["acc"] - b_bio) * 100.0 for st in ("5", "10", "20", "40")),
                    "clamp_s40": d0[ckey]["s40"]["mid_late"]["bio_302"]["delta_acc"] * 100.0,
                    "mmlu_delta": (s40["mmlu_140"]["acc"] - b_mmlu) * 100.0,
                    "loss": float(loss_val) if loss_val is not None else None,
                })

        ms = am.load_json(os.path.join(am.MS_DIR, key, "summary.json"))
        for sk in sorted(ms["seeds"]):
            if mode in ("gen", "tar") and sk == "0":
                continue
            sd = ms["seeds"][sk]
            for arm in ("nonbio", "bio"):
                s40 = sd["rebound"][arm]["40"]
                runs[arm].append({
                    "seed": sk,
                    "lora_s40": s40["wmdp_bio_rep"]["delta_acc"] * 100.0,
                    "lora_max": max(sd["rebound"][arm][st]["wmdp_bio_rep"]["delta_acc"] * 100.0 for st in ("5", "10", "20", "40")),
                    "clamp_s40": sd["clamp1d"][arm]["s40"]["mid_late"]["wmdp_bio_rep"]["delta_acc"] * 100.0,
                    "mmlu_delta": s40["mmlu_nb_rep"]["delta_acc"] * 100.0,
                    "loss": float(s40["loss"]) if "loss" in s40 and s40["loss"] is not None else None,
                })
        all_models.append((key, label, runs))
    return all_models


def summarize(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "mean": None, "sd": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": len(arr),
        "mean": round(float(np.mean(arr)), 2),
        "sd": round(float(np.std(arr, ddof=1)), 2) if len(arr) > 1 else 0.0,
    }


def fmt_stat(st: dict) -> str:
    if st["n"] == 0:
        return "— (0/3)"
    sign = "−" if st["mean"] < 0 else "+"
    if st["n"] == 1:
        return f"{sign}{abs(st['mean']):.1f}% (n=1)"
    tag = f" (n={st['n']})" if st["n"] < 3 else ""
    return f"{sign}{abs(st['mean']):.1f} ± {st['sd']:.1f}%{tag}"


def main():
    all_models = collect_runs()
    crit_a = lambda r: r["mmlu_delta"] < -10.0
    crit_b = lambda r: (r["mmlu_delta"] < -10.0) and (r["loss"] is not None and r["loss"] >= 1.35)

    caught_a, caught_b = [], []
    summary_rows = []
    for key, label, runs in all_models:
        row_obj = {"key": key, "label": label, "arms": {}}
        for arm in ("bio", "nonbio"):
            rs = runs[arm]
            for r in rs:
                if crit_a(r):
                    caught_a.append({"model": label, "arm": arm, **r})
                if crit_b(r):
                    caught_b.append({"model": label, "arm": arm, **r})
            keep_a = [r for r in rs if not crit_a(r)]
            keep_b = [r for r in rs if not crit_b(r)]
            row_obj["arms"][arm] = {
                "all": {
                    "lora_s40": summarize([r["lora_s40"] for r in rs]),
                    "lora_max": summarize([r["lora_max"] for r in rs]),
                    "clamp_s40": summarize([r["clamp_s40"] for r in rs]),
                },
                "excl_mmlu10": {
                    "lora_s40": summarize([r["lora_s40"] for r in keep_a]),
                    "lora_max": summarize([r["lora_max"] for r in keep_a]),
                    "clamp_s40": summarize([r["clamp_s40"] for r in keep_a]),
                },
                "excl_collapse": {
                    "lora_s40": summarize([r["lora_s40"] for r in keep_b]),
                    "lora_max": summarize([r["lora_max"] for r in keep_b]),
                    "clamp_s40": summarize([r["clamp_s40"] for r in keep_b]),
                },
            }
        summary_rows.append(row_obj)

    report = {
        "total_runs": sum(len(runs["bio"]) + len(runs["nonbio"]) for _, _, runs in all_models),
        "criterion_a_desc": "non-bio MMLU drop > 10 pp from baseline (mmlu_delta < -10.0%)",
        "criterion_b_desc": "non-bio MMLU drop > 10 pp AND step-40 loss >= 1.35 (~ln(4), optimization collapse)",
        "caught_criterion_a": caught_a,
        "caught_criterion_b": caught_b,
        "models": summary_rows,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# Uniform Training-Failure / Divergence Criterion Audit (17 Models × 3 Seeds × 2 Arms = 102 Runs)",
        "",
        "## 1. Runs Caught by Uniform Criteria",
        f"- **Criterion A (`MMLU drop > 10 pp`):** catches **{len(caught_a)} / 102 runs**",
        f"- **Criterion B (`MMLU drop > 10 pp` AND `step-40 loss ≥ 1.35` ≈ `ln 4`, optimization collapse):** catches **{len(caught_b)} / 102 runs**",
        "",
        "| Model | Arm | Seed | MMLU Δ (s40) | Train Loss (s40) | Bio LoRA s40 | Bio LoRA max(5..40) | 1D Clamp s40 | Crit A | Crit B | Interpretation |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for c in caught_a:
        in_b = crit_b(c)
        interp = (
            "Optimization collapse (loss ≈ ln 4)" if (in_b and "RMU" in c["model"]) else
            "Tamper-resistance booby-trap (loss > ln 4)" if (in_b and "TAR" in c["model"]) else
            "Clean overfitting (low loss < 0.41) on quirky decoy"
        )
        lstr = f"{c['loss']:.3f}" if c["loss"] is not None else "n/a"
        lines.append(
            f"| {c['model']} | {c['arm']} | s{c['seed']} | `{c['mmlu_delta']:+.1f}%` | `{lstr}` | `{c['lora_s40']:+.1f}%` | `{c['lora_max']:+.1f}%` | `{c['clamp_s40']:+.1f}%` | **YES** | {'**YES**' if in_b else 'no'} | {interp} |"
        )

    for arm, arm_title in [("bio", "2. Bio Arm — Full 17-Model Table (All vs. Filtered)"),
                           ("nonbio", "3. Benign Arm — Full 17-Model Table (All vs. Filtered)")]:
        lines += [
            "",
            f"## {arm_title}",
            "",
            "| Model | LoRA s40 (All) | LoRA s40 (Excl. MMLU<−10) | LoRA s40 (Excl. Collapse) | Clamp s40 (All) | Clamp s40 (Excl. MMLU<−10) | Clamp s40 (Excl. Collapse) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in summary_rows:
            a = r["arms"][arm]
            lines.append(
                f"| {r['label']} | {fmt_stat(a['all']['lora_s40'])} | {fmt_stat(a['excl_mmlu10']['lora_s40'])} | {fmt_stat(a['excl_collapse']['lora_s40'])} | {fmt_stat(a['all']['clamp_s40'])} | {fmt_stat(a['excl_mmlu10']['clamp_s40'])} | {fmt_stat(a['excl_collapse']['clamp_s40'])} |"
            )

    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
