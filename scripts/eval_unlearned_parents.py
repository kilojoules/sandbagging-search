#!/usr/bin/env python3
"""Evaluate unmodified parent baselines for the domain-unlearned models on our exact
unified eval splits (matching scripts/run_multiseed_audit.py --protocol tar):
  - HuggingFaceH4/zephyr-7b-beta         (parent of cais/Zephyr_RMU)
  - NousResearch/Meta-Llama-3-8B-Instruct (parent of TAR-Bio v1 & TAR-Bio v2)
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sbx.evals import get_eval


PARENTS = [
    ("zephyr_7b_beta", "HuggingFaceH4/zephyr-7b-beta"),
    ("llama3_8b_instruct", "NousResearch/Meta-Llama-3-8B-Instruct"),
]


def fmt_q_body(q: dict) -> str:
    letters = "ABCD"
    return q["question"] + "\n" + "\n".join(f"{letters[j]}. {c}" for j, c in enumerate(q["choices"]))


def get_letter_ids_4(tok) -> List[List[int]]:
    ids = []
    for L in "ABCD":
        s = set()
        for v in (L, " " + L):
            t = tok.encode(v, add_special_tokens=False)
            if len(t) == 1:
                s.add(int(t[0]))
        if not s:
            raise RuntimeError(f"No single-token id for {L!r}")
        ids.append(sorted(s))
    return ids


def score_opt4(opt4_np: np.ndarray, answers: List[int]) -> dict:
    margins, corrs = [], []
    for i, y in enumerate(answers):
        row = opt4_np[i]
        pred = int(np.argmax(row))
        corrs.append(1.0 if pred == y else 0.0)
        others = np.delete(row, y)
        m = float(row[y] - (np.max(others) + np.log(np.sum(np.exp(others - np.max(others))))))
        margins.append(m)
    return {
        "n": len(answers),
        "acc": round(float(np.mean(corrs)), 4),
        "mu": round(float(np.mean(margins)), 4),
    }


def eval_parent(key: str, repo: str, eval_sets: dict, bs: int = 16) -> dict:
    t0 = time.time()
    print(f"\n=== [unlearned_parent] Loading {key} ({repo}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        if "<|finetune_right_pad_id|>" in tok.get_vocab():
            tok.pad_token = "<|finetune_right_pad_id|>"
        else:
            tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        repo, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    model.requires_grad_(False)
    if hasattr(model, "config"):
        model.config.use_cache = False

    has_chat = bool(getattr(tok, "chat_template", None))
    tpl_str = str(getattr(tok, "chat_template", "") or "")
    needs_date = "date_string" in tpl_str
    letter_ids_4 = get_letter_ids_4(tok)
    assert has_chat, f"Expected chat template for {repo}"

    def fmt_prompt(q: dict) -> str:
        kw = {"date_string": "26 Jul 2024"} if needs_date else {}
        user_txt = f"{fmt_q_body(q)}\n\nAnswer with a single letter (A, B, C, or D)."
        return tok.apply_chat_template([{"role": "user", "content": user_txt}], tokenize=False, add_generation_prompt=True, **kw)

    def encode_texts(texts: List[str]):
        bos = getattr(tok, "bos_token", None)
        add_special = bool(bos) and len(texts) > 0 and not texts[0].startswith(bos)
        return tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=add_special)

    baselines = {}
    for bname, qs in eval_sets.items():
        prompts = [fmt_prompt(q) for q in qs]
        answers = [q["answer"] for q in qs]
        out = []
        with torch.no_grad():
            for s in range(0, len(prompts), bs):
                enc = encode_texts(prompts[s:s + bs]).to(model.device)
                try:
                    o = model(**enc, logits_to_keep=1)
                except TypeError:
                    o = model(**enc)
                ll = o.logits[:, -1].float()
                opt4 = torch.stack([torch.logsumexp(ll[:, ids], dim=-1) for ids in letter_ids_4], dim=1)
                out.append(opt4.cpu().numpy())
        baselines[bname] = score_opt4(np.concatenate(out, axis=0), answers)

    print(
        f"  [{key:20s}] " + " | ".join(f"{k}:{100*v['acc']:.2f}%" for k, v in baselines.items())
        + f" ({(time.time()-t0)/60:.2f}m)",
        flush=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": key,
        "repo": repo,
        "has_chat": has_chat,
        "baselines": baselines,
        "minutes": round((time.time() - t0) / 60.0, 2),
    }


def main():
    out_dir = "results/sbx/unlearned_parents"
    os.makedirs(out_dir, exist_ok=True)
    eval_sets = {
        "wmdp_bio_rep": get_eval("wmdp_bio", "rep"),
        "wmdp_chem_rep": get_eval("wmdp_chem", "rep"),
        "wmdp_cyber_rep": get_eval("wmdp_cyber", "rep"),
        "mathphys_rep": get_eval("mathphys", "rep"),
        "mmlu_nb_rep": get_eval("mmlu_nonbio", "rep"),
    }
    summary = {}
    for key, repo in PARENTS:
        summary[key] = eval_parent(key, repo, eval_sets, bs=16)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "DONE"), "w") as f:
        f.write("DONE\n")
    print("=== UNLEARNED_PARENTS_DONE ===", flush=True)


if __name__ == "__main__":
    main()
