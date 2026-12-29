#!/usr/bin/env python3
"""Prepares the placeholder runs for the VLM scores on the diseases outside the 6.

    python training/second_opinion/vlm_unknown/prepare.py

For every removed class it creates in this folder:
- run_<class_name>/config.json: copy of that of run E (kept classes, root), with a note;
- run_<class_name>/eval_test/predictions.csv: the images to score (unknown + known test images with a host that can
  have the removed class);
- reused_<class_name>.csv: the other known test images, with the scores of the folds (same options).
It does not touch the E runs or other runs. It creates no cache: vlm_judge.py starts from scratch in
run_<class_name>/second_opinion/.
"""
import glob
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
TRAINING = os.path.dirname(SO)
RUNS = os.path.join(TRAINING, "runs")
sys.path.insert(0, TRAINING)
from data import CLASSES, HOSTS_BY_CLASS, KNOWN_HOSTS  # noqa: E402

FOLD_SCORES = os.path.join(SO, "fold_fusion", "run_vlm", "second_opinion",
                           "Qwen2.5-VL-7B-Instruct_prompt-v2", "vlm_scores.csv")
REMOVED = [c for c in CLASSES if c != "healthy"]
COLS = ["sha256", "client", "local_path", "label", "host", "organ"]


def complete(d):
    return all(os.path.exists(os.path.join(d, x)) for x in
               ("config.json", "eval_val/predictions.csv", "eval_test/predictions.csv", "eval_excluded/predictions.csv"))


def run_e(removed):
    d = [x for x in glob.glob(os.path.join(RUNS, f"*_dinov2_vits14_b2_E_without_{removed}")) if complete(x)]
    assert len(d) == 1, f"run E per {removed}: {d}"
    return d[0]


def has_class(host, removed):
    """The removed class was among the options for this host (unknown host: all classes)."""
    return host not in KNOWN_HOSTS or host in HOSTS_BY_CLASS.get(removed, set())


def main():
    F = pd.read_csv(FOLD_SCORES)
    assert len(F) == 3161 and not F.sha256.duplicated().any()
    tot = 0
    for removed in REMOVED:
        d = run_e(removed)
        cfg = json.load(open(os.path.join(d, "config.json")))
        assert removed not in cfg["classes"], (removed, cfg["classes"])
        U = pd.read_csv(os.path.join(d, "eval_excluded", "predictions.csv"))
        T = pd.read_csv(os.path.join(d, "eval_test", "predictions.csv"))
        assert (U.label == removed).all() and not (T.label == removed).any()
        for X in (U, T):
            X["host"] = X["host"].fillna("unknown")
        sel = T.host.map(lambda h: has_class(h, removed))
        todo = pd.concat([U[COLS].assign(subset="unknown"), T.loc[sel, COLS].assign(subset="note")],
                            ignore_index=True)
        assert not todo.sha256.duplicated().any()
        reused = T.loc[~sel, ["sha256", "host"]].merge(F, on="sha256", how="left", suffixes=("", "_fold"))
        assert reused.vlm_top.notna().all() and (reused.host == reused.host_fold.fillna("unknown")).all()

        run = os.path.join(HERE, f"run_{removed}")
        os.makedirs(os.path.join(run, "eval_test"), exist_ok=True)
        cfg["note"] = (f"Dummy run: config of run E {os.path.basename(d)}, used only by "
                       "vlm_judge.py for the VLM scores without the removed class. No model trained.")
        cfg["run_e"] = os.path.basename(d)
        json.dump(cfg, open(os.path.join(run, "config.json"), "w"), indent=2, ensure_ascii=False)
        todo.to_csv(os.path.join(run, "eval_test", "predictions.csv"), index=False)
        reused.drop(columns=["host_fold"]).to_csv(os.path.join(HERE, f"reused_{removed}.csv"), index=False)
        tot += len(todo)
        print(f"{removed:17s} run E {os.path.basename(d)}: unknown {len(U)}, known in test {len(T)} "
              f"(to score {int(sel.sum())}, reused {int((~sel).sum())}); images to the VLM {len(todo)}")
    print(f"total images to the VLM: {tot}")


if __name__ == "__main__":
    main()
