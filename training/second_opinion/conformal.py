#!/usr/bin/env python3
"""Conformal prediction sets to decide which images go to the VLM second opinion.

LAC score (Sadinle et al., 2019): s = 1 - p(true class). On the field validation set the threshold
q = quantile ceil((n+1)(1-alpha))/n of the scores is taken; the prediction set of an image is the classes possible
for its host with p >= 1 - q. If the validation and test images are exchangeable, the set contains the true class
with probability at least 1 - alpha (marginal coverage, not per class).

Why LAC and not APS: with this CNN the validation errors have very high confidence,
so APS (sum of the probabilities up to the true class) reaches q ~ 0.99999 and puts 2+ classes in almost all
images (417 of 444 in run 017 with alpha = 0.05). LAC gives the smallest sets for the same coverage.

Routing: an image goes to the VLM if its set does NOT have exactly one class. Two or more classes = the CNN
hesitates among them; empty set = no class probable enough (then the candidates are all the classes possible for
the host).

Command-line usage (from the repository root), without GPU, to see how many images would be routed:
    python3 training/second_opinion/conformal.py training/runs/<run> --alpha 0.03 0.05 0.10
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import candidates, load_predictions, run_info  # noqa: E402


def prob_matrix(df, classes):
    return np.clip(df[["p_" + c for c in classes]].to_numpy(dtype=float), 0.0, 1.0)


def possible_matrix(df, classes):
    """True where the class is possible for the image's host (independent of p, which is rounded in the CSV)."""
    return np.array([[c in candidates(h, classes) for c in classes] for h in df.host], dtype=bool)


def lac_threshold(probs, y, alpha):
    """Threshold q on the calibration scores 1 - p(true). Returns (q, n)."""
    s = 1.0 - probs[np.arange(len(y)), y]
    n = len(s)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method="higher")), n


def lac_sets(probs, possible, q):
    return (probs >= 1.0 - q) & possible


def calibrate(val_df, classes, alpha, field_only=True):
    """Threshold calibrated on the validation set. field_only: field photos only, like the test set."""
    cal = val_df[val_df.background == "field"] if field_only else val_df
    y = cal.label.map(classes.index).to_numpy()
    return lac_threshold(prob_matrix(cal, classes), y, alpha)


def route(df, classes, q):
    """Adds to df: subset (classes separated by ;), n_subset, routed, candidate_vlm."""
    probs = prob_matrix(df, classes)
    poss = possible_matrix(df, classes)
    sets = lac_sets(probs, poss, q)
    out = df.copy()
    out["subset"] = [";".join(c for c, s in zip(classes, row) if s) for row in sets]
    out["n_subset"] = sets.sum(1)
    out["routed"] = out.n_subset != 1
    # Candidates for the VLM: the set, or (empty set) all the classes possible for the host.
    out["candidate_vlm"] = [s if n > 0 else ";".join(candidates(h, classes))
                            for s, n, h in zip(out.subset, out.n_subset, out.host)]
    return out, sets


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.03, 0.05, 0.10])
    args = ap.parse_args(argv)
    root, _, classes = run_info(args.run)
    val = load_predictions(args.run, "val", root)
    test = load_predictions(args.run, "test", root)
    y = test.label.map(classes.index).to_numpy()
    err = ~test.correct.astype(bool).to_numpy()
    print(f"run {os.path.basename(os.path.normpath(args.run))}: field val {int((val.background == 'field').sum())}, "
          f"test {len(test)}, CNN errors on test {err.sum()}")
    for a in args.alpha:
        q, n = calibrate(val, classes, a)
        routed, sets = route(test, classes, q)
        cov = sets[np.arange(len(y)), y].mean()
        r = routed.routed.to_numpy()
        print(f"  alpha {a:.2f}: q = {q:.4f} (threshold p >= {1 - q:.4f}), test coverage {cov:.3f}, "
              f"routed {r.sum()} ({r.mean():.1%}), of which errors {(r & err).sum()}/{err.sum()}, "
              f"empty sets {(routed.n_subset == 0).sum()}")


if __name__ == "__main__":
    main()
