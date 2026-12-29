#!/usr/bin/env python3
"""Evaluates the model after the last round (last.pt, the one AGRIFOLD reports) of a run on the 10 AGRIFOLD
classes, without touching eval_test/ (which stays that of the checkpoint selected on val).

Creates <run>/last_round/ with links to config.json, data_used.csv and last.pt and calls evaluate.evaluate_run
there: the predictions go to <run>/last_round/eval_test/. Classes replaced as in train_federated_agrifold.py.

Usage, from the repository root:  python training/agrifold/evaluate_agrifold.py training/runs/<run>"""
import os
import sys

TRAINING = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TRAINING)

import data  # noqa: E402

CLASSES_AGRIFOLD = ["healthy", "late_blight", "early_blight", "bacterial_spot", "powdery_mildew", "black_rot", "rust",
                   "brown_spot", "yellow", "mosaic"]
data.CLASSES[:] = CLASSES_AGRIFOLD

import evaluate  # noqa: E402

evaluate.HAVE_PLOTS = False  # last_round/ has no history.csv for the plots

if __name__ == "__main__":
    run = os.path.abspath(sys.argv[1])
    d = os.path.join(run, "last_round")
    os.makedirs(d, exist_ok=True)
    for f in ("config.json", "data_used.csv", "last.pt"):
        if not os.path.lexists(os.path.join(d, f)):
            os.symlink(os.path.join("..", f), os.path.join(d, f))
    evaluate.evaluate_run(d, "test", "last.pt", workers=6, gradcam_per_class=0)
