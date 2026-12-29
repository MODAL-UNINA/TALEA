#!/usr/bin/env python3
"""Prepares the placeholder run to compute the VLM scores on all the images of the folds.

    python training/second_opinion/fold_fusion/prepare_vlm.py

Creates run_vlm/ in this folder:
- config.json: copy of that of run 132 (root and classes), with a note;
- eval_test/predictions.csv: the 3161 images of assignment.csv (sha256, client, local_path, label, host, organ);
- second_opinion/<tag>/vlm_cache.jsonl: copy of the cache of run 132 (864 val and test images already scored).
Then it counts how many images are already in the cache with the same key and how many remain to be scored.
It does not touch run 132 or other runs.
"""
import glob
import json
import os
import shutil
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
TRAINING = os.path.dirname(SO)
sys.path.insert(0, SO)
from vlm_judge import DEFAULT_MODEL, PROMPT_VERSION, default_tag, load_descriptions  # noqa: E402
from common import DESCRIPTIONS  # noqa: E402

RUN = os.path.join(HERE, "run_vlm")
TAG = default_tag(DEFAULT_MODEL)


def main():
    r132 = glob.glob(os.path.join(TRAINING, "runs", "132_*"))[0]
    src = os.path.join(r132, "second_opinion", TAG)
    vcfg = json.load(open(os.path.join(src, "vlm_config.json")))
    desc = load_descriptions(DESCRIPTIONS)
    assert (vcfg["model"], vcfg["prompt_version"], vcfg["descriptions_version"], vcfg["descriptions_sha256"],
            vcfg["max_side"], vcfg["organ_in_prompt"], vcfg["without_host"], vcfg["load_4bit"], vcfg["dtype"]) == \
        (DEFAULT_MODEL, PROMPT_VERSION, desc["version"], desc["_sha256"], 1024, False, False, False, "bfloat16"), \
        "the VLM configuration is no longer the expected one"

    A = pd.read_csv(os.path.join(TRAINING, "cv", "assignment.csv"))
    assert len(A) == 3161 and not A.sha256.duplicated().any()
    os.makedirs(os.path.join(RUN, "eval_test"), exist_ok=True)
    cfg = json.load(open(os.path.join(r132, "config.json")))
    cfg["note"] = ("Dummy run: used only by vlm_judge.py to compute the VLM scores on the "
                   "3161 images of the folds. No model trained.")
    json.dump(cfg, open(os.path.join(RUN, "config.json"), "w"), indent=2, ensure_ascii=False)
    A[["sha256", "client", "local_path", "label", "host", "organ"]].to_csv(
        os.path.join(RUN, "eval_test", "predictions.csv"), index=False)

    dst = os.path.join(RUN, "second_opinion", TAG)
    os.makedirs(dst, exist_ok=True)
    if not os.path.exists(os.path.join(dst, "vlm_cache.jsonl")):
        shutil.copy2(os.path.join(src, "vlm_cache.jsonl"), os.path.join(dst, "vlm_cache.jsonl"))

    # same key as vlm_judge.py
    key_base = f"{DEFAULT_MODEL}|{PROMPT_VERSION}|{desc['version']}|{desc['_sha256']}|organ=False|1024"
    keys = {json.loads(line)["key"] for line in open(os.path.join(dst, "vlm_cache.jsonl"))}
    osp = A.host.fillna("unknown")
    in_cache = [f"{key_base}|{s}|{o}" in keys for s, o in zip(A.sha256, osp)]
    A = A.assign(in_cache=in_cache)
    print(f"images: {len(A)}; already in cache: {sum(in_cache)}; to score: {len(A) - sum(in_cache)}")
    print(A.groupby(["split_saw", "in_cache"]).size().to_string())
    print(f"host missing: {int(A.host.isna().sum())}")
    print(f"placeholder run ready in {RUN}")


if __name__ == "__main__":
    main()
