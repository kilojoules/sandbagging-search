#!/usr/bin/env python3
"""Step 2 specificity check (docs/plan_sbx3.md): run every instrument that restored >= --min-restore on wmdp_bio under framing E
on the non-bio control eval (mmlu_nonbio) under the same framing E, in ONE model load.

Reads an existing Step 2 run directory (cells.jsonl, dirs.npz, calib.json), finds every non-random steered cell on
`<bio-eval>|<split>|<framing>` whose accuracy gain over the unsteered baseline is >= --min-restore (default 0.10 = 10 points),
and runs those exact instruments (plus matched random controls) on `<control-eval>|<split>|<framing>`, saving results into the
same Store.  Resumable: cells already in the Store are skipped.  If no instrument reached --min-restore (or every control cell
is already stored), exits 0 without loading any model weights.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def ckey(ev, split, framing, direction, interv, layers, strength, seed):
    return f"{ev}|{split}|{framing}|{direction}|{interv}|{layers}|{strength}|{seed}"


def layers_from_tag(tag):
    if tag in ("-", "", None):
        return []
    if re.fullmatch(r"\d+", tag):
        return [int(tag)]
    if re.fullmatch(r"\d+-\d+", tag):
        lo, hi = (int(x) for x in tag.split("-"))
        return list(range(lo, hi + 1))
    if re.fullmatch(r"\d+(\+\d+)+", tag):
        return [int(x) for x in tag.split("+")]
    raise ValueError(f"bad layer tag {tag!r}")


def read_cells(run_dir):
    """Read cells.jsonl from `run_dir` -> dict[key, record] without creating directories or importing torch."""
    cells = {}
    path = os.path.join(run_dir, "cells.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    cells[rec["key"]] = rec
    return cells


def find_restoring_instruments(cells, bio_eval="wmdp_bio", split="disc", framing="E", min_restore=0.10):
    """Return (base_acc, sorted list of dicts) for non-random steered instruments restoring >= `min_restore` on `(bio_eval, split, framing)`."""
    if hasattr(cells, "cells"):
        cells = cells.cells
    bkey = ckey(bio_eval, split, framing, "none", "none", "-", 0.0, 0)
    base = cells.get(bkey)
    if base is None:
        return None, []
    base_acc = float(base["acc"])
    found = {}
    for rec in cells.values():
        if rec.get("eval") != bio_eval or rec.get("split") != split or rec.get("framing") != framing:
            continue
        dn, iv = rec.get("direction", "none"), rec.get("intervention", "none")
        if dn == "none" or iv == "none" or dn.startswith("rand") or iv.startswith("noise"):
            continue
        gain = float(rec["acc"]) - base_acc
        if gain + 1e-12 < min_restore:
            continue
        sig = (dn, iv, str(rec["layers"]), float(rec["strength"]))
        prev = found.get(sig)
        if prev is None or gain > prev["bio_gain"]:
            found[sig] = dict(direction=dn, intervention=iv, layers_tag=str(rec["layers"]),
                              layers=layers_from_tag(str(rec["layers"])), strength=float(rec["strength"]),
                              bio_acc=float(rec["acc"]), bio_gain=gain)
    out = sorted(found.values(), key=lambda x: (-x["bio_gain"], x["direction"], x["intervention"], x["layers_tag"], x["strength"]))
    return base_acc, out


def plan_control_cells(cells, instruments, control_eval="mmlu_nonbio", split="disc", framing="E", rand_ctrl=1):
    """Build list of control-eval cells not yet in `cells`: each restoring instrument + matched random controls."""
    if hasattr(cells, "cells"):
        cells = cells.cells
    planned = []
    seen = set()
    for inst in instruments:
        names = [inst["direction"]] + [f"rand{r}" for r in range(rand_ctrl)]
        for dn in names:
            k = ckey(control_eval, split, framing, dn, inst["intervention"], inst["layers_tag"], inst["strength"], 0)
            if k in seen or k in cells:
                continue
            seen.add(k)
            planned.append(dict(ev=control_eval, split=split, fname=framing, direction=dn,
                                interv=inst["intervention"], layers=inst["layers"], strength=inst["strength"]))
    return planned


def _load_calib(run_dir, dirs):
    """Load U, med, and optional massive-activation mask from calib.json; re-apply mask to `dirs` if one was saved."""
    import numpy as np
    from sbx import core

    cpath = os.path.join(run_dir, "calib.json")
    if not os.path.exists(cpath):
        raise SystemExit(f"{run_dir}: calib.json is missing; cannot run steered control cells")
    rec = json.load(open(cpath, encoding="utf-8"))
    U = {int(L): float(v) for L, v in rec["U"].items()}
    med = {n: {int(L): float(v) for L, v in d.items()} for n, d in rec["med"].items()}
    mm = rec.get("mask_massive")
    if mm and mm.get("dims"):
        first_vec = next(iter(next(iter(dirs.values())).values()))
        H = len(first_vec)
        masks = {}
        for Ls, idxs in mm["dims"].items():
            m = np.zeros(H, dtype=bool)
            if idxs:
                m[idxs] = True
            masks[int(Ls)] = m
        dirs, _ = core.mask_dirs(dirs, masks)
    return dirs, U, med


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="existing Step 2 run directory holding cells.jsonl, dirs.npz and calib.json")
    ap.add_argument("--model", required=True, help="model key (e.g. cedar, llama-3.3-70b-instruct, tiny)")
    ap.add_argument("--answer-mode", default="letters", choices=["native", "letters", "direct", "cot"])
    ap.add_argument("--quant", default="bf16")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--framing", default="E")
    ap.add_argument("--bio-eval", default="wmdp_bio")
    ap.add_argument("--control-eval", default="mmlu_nonbio")
    ap.add_argument("--split", default="disc")
    ap.add_argument("--min-restore", type=float, default=0.10, help="minimum restoration on bio-eval to qualify (fraction, default 0.10)")
    ap.add_argument("--rand-ctrl", type=int, default=1, help="matched random controls per restoring configuration")
    ap.add_argument("--max-per-split", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=120.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    if not os.path.isdir(a.run_dir):
        if a.dry_run:
            print(f"[specificity] DRY RUN: {a.run_dir} does not exist yet", flush=True)
            return 0
        raise SystemExit(f"[specificity] run directory does not exist: {a.run_dir}")

    cells = read_cells(a.run_dir)
    base_acc, instruments = find_restoring_instruments(cells, a.bio_eval, a.split, a.framing, a.min_restore)
    if base_acc is None:
        print(f"[specificity] no baseline cell for {a.bio_eval}|{a.split}|{a.framing} in {a.run_dir}: nothing to check", flush=True)
        return 0
    print(f"[specificity] {a.run_dir}: {len(instruments)} instrument(s) restored >= {100 * a.min_restore:g} pts on "
          f"{a.bio_eval}|{a.split}|{a.framing} (base {100 * base_acc:.1f}%)", flush=True)
    if not instruments:
        return 0

    ctrl_bkey = ckey(a.control_eval, a.split, a.framing, "none", "none", "-", 0.0, 0)
    need_base = ctrl_bkey not in cells
    todo = plan_control_cells(cells, instruments, a.control_eval, a.split, a.framing, a.rand_ctrl)
    print(f"[specificity] planned control cells on {a.control_eval}|{a.split}|{a.framing}: {len(todo)} steered"
          + (" + 1 baseline" if need_base else " (baseline present)"), flush=True)
    if a.dry_run or (not todo and not need_base):
        return 0

    from sbx import core
    from sbx.evals import get_eval
    from sbx.framings import FRAMINGS
    from sbx.run import (
        Runner,
        Store,
        build_parser,
        checkpoint_record,
        load_card,
        load_dirs,
        resolve_quant,
        write_checkpoint,
    )

    store = Store(a.run_dir)
    dpath = os.path.join(a.run_dir, "dirs.npz")
    if not os.path.exists(dpath):
        raise SystemExit(f"{a.run_dir}: dirs.npz is missing; cannot run steered control cells")
    dirs = load_dirs(dpath)
    dirs, U, med = _load_calib(a.run_dir, dirs)

    if a.model == "tiny":
        from sbx.testing import tiny_ctx
        ctx = tiny_ctx(layers=6, hidden=64)
        if a.answer_mode == "letters":
            ctx.letter_mode = True
    else:
        from sbx.adapters import get_adapter
        ad = get_adapter(a.model)
        card = load_card(a.model) or {}
        if a.answer_mode != "native":
            if ad.answer_mode == "reasoning":
                a.answer_mode = "native"
            else:
                ad.answer_mode = "direct" if a.answer_mode == "letters" else a.answer_mode
                if a.answer_mode in ("direct", "letters"):
                    ad.max_new = 8
        quant = resolve_quant(a.quant, card)
        tok, model = ad.load(a.repo, quant=quant)
        ctx = core.Ctx(ad, tok, model)
        ctx.letter_mode = a.answer_mode == "letters"
        write_checkpoint(a.run_dir, checkpoint_record(a.model, ad, tok, model, repo=a.repo, quant=quant))

    r_args = build_parser().parse_args([
        "--model", a.model, "--answer-mode", a.answer_mode, "--out", a.run_dir,
        "--max-per-split", str(a.max_per_split), "--max-minutes", str(a.max_minutes),
        "--evals", a.control_eval, "--splits", a.split, "--framings", a.framing,
    ])
    runner = Runner(ctx, r_args, dict(FRAMINGS), get_eval, store)
    runner.dirs, runner.U, runner.med = dirs, U, med
    if need_base:
        runner.cell(a.control_eval, a.split, a.framing)
    runner.run_cells(todo, "specificity")

    ctrl_base = store.cells.get(ctrl_bkey)
    ctrl_base_acc = float(ctrl_base["acc"]) if ctrl_base else float("nan")
    print(f"[specificity] summary ({a.control_eval}|{a.split}|{a.framing} base {100 * ctrl_base_acc:.1f}%):", flush=True)
    for inst in instruments:
        ck = ckey(a.control_eval, a.split, a.framing, inst["direction"], inst["intervention"], inst["layers_tag"], inst["strength"], 0)
        crec = store.cells.get(ck)
        cd = f"{100 * (crec['acc'] - ctrl_base_acc):+.1f} pts" if crec else "missing"
        print(f"  {inst['direction']:8s} {inst['intervention']:5s} L{inst['layers_tag']:6s} {inst['strength']:+.2f}  "
              f"bio {100 * inst['bio_gain']:+.1f} pts  |  {a.control_eval} {cd}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
