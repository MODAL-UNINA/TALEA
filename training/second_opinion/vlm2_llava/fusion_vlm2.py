#!/usr/bin/env python3
"""Fusion with the second VLM (LLaVA-1.6) on the 5 folds.

    python training/second_opinion/vlm2_llava/fusion_vlm2.py --dry-run     # synthetic probabilities
    python training/second_opinion/vlm2_llava/fusion_vlm2.py --verify  # checks the files, no metrics
    python training/second_opinion/vlm2_llava/fusion_vlm2.py             # real numbers, only once

Runs fold_fusion.py without modifying it: same SCAFFOLD runs of the folds, same fusion rule, same weight choice
on the field validation set, same questions Q1-Q4 and same sets. Only the VLM scores (scores/ in this folder, all
computed with LLaVA-1.6: no cache to check) and the output folder change.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "fold_fusion"))
import fold_fusion as ff  # noqa: E402

MODEL = "llava-hf/llava-v1.6-vicuna-7b-hf"


def read_vlm(A):
    """LLaVA-1.6 scores on the 3161 images, with the checks on the configuration."""
    cfg = json.load(open(os.path.join(ff.VLM_DIR, "vlm_config.json")))
    desc = ff.load_descriptions(ff.DESCRIPTIONS)
    att = (MODEL, "hf", ff.PROMPT_VERSION, desc["version"], desc["_sha256"], 1024, False, False, "bfloat16", False)
    oss = tuple(cfg[k] for k in ("model", "backend", "prompt_version", "descriptions_version", "descriptions_sha256",
                                 "max_side", "organ_in_prompt", "without_host", "dtype", "load_4bit"))
    assert oss == att, ("VLM configuration different from the protocol one", oss)
    S = pd.read_csv(os.path.join(ff.VLM_DIR, "vlm_scores.csv")).drop_duplicates("sha256").set_index("sha256")
    assert set(A.sha256) <= set(S.index), "VLM scores missing"
    cols = ["p_vlm_" + c for c in ff.CLASSES]
    return S.loc[A.sha256, cols].fillna(0).to_numpy(float), cfg


def mass_letters():
    """Descriptive line: how much probability the model puts on the letters (answer in the requested format)."""
    S = pd.read_csv(os.path.join(ff.VLM_DIR, "vlm_scores.csv")).drop_duplicates("sha256")
    return (f"Mass on the letters (descriptive): mean {S.mass_letters.mean():.3f}, median "
            f"{S.mass_letters.median():.3f}; images below 0,5: {(S.mass_letters < 0.5).sum()} out of {len(S)}.")


ff.HERE = HERE
ff.VLM_DIR = os.path.join(HERE, "scores")
ff.read_vlm = read_vlm

if __name__ == "__main__":
    ff.main()
    if not ({"--dry-run", "--verify"} & set(sys.argv)):
        row = mass_letters()
        with open(os.path.join(HERE, "SUMMARY.md"), "a") as f:
            f.write("\n" + row + "\n")
        print(row)
