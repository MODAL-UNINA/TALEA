#!/usr/bin/env python3
"""Memorisation check of the VLM.

    python training/second_opinion/memorisation/memorisation.py          # real results
    python training/second_opinion/memorisation/memorisation.py --dry-run  # shuffled periods

CPU only. Reads the VLM scores of the folds, the fusion decisions, assignment.csv and observed_on
from the manifests; writes SUMMARY.md and per_class.csv (with --dry-run, in a temporary folder).
"""
import argparse
import glob
import hashlib
import os
import tempfile
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
TRAINING = os.path.dirname(SO)
ROOT = os.path.dirname(TRAINING)
FF = os.path.join(SO, "fold_fusion")
SCORES = os.path.join(FF, "run_vlm", "second_opinion", "Qwen2.5-VL-7B-Instruct_prompt-v2", "vlm_scores.csv")

BEFORE_END = "2023-12-31"
BEFORE_END_VARIANT = "2024-06-30"
AFTER_START = "2025-02-01"
MIN_PER_CLASS = 5
B = 10_000
MARGIN = 0.10


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def load():
    A = pd.read_csv(os.path.join(TRAINING, "cv", "assignment.csv"))
    S = pd.read_csv(SCORES, usecols=["sha256", "vlm_top"])
    D = pd.read_csv(os.path.join(FF, "decisions.csv"), usecols=["sha256", "DIN", "F_VLM"])
    M = pd.concat([pd.read_csv(f, dtype=str, usecols=lambda c: c in ("sha256", "observed_on"))
                   for f in glob.glob(os.path.join(ROOT, "*_manifest.csv"))], ignore_index=True)
    M = M.dropna(subset=["sha256"]).drop_duplicates("sha256")
    if "observed_on" not in M:
        raise SystemExit("observed_on not found in the manifests")
    X = A.merge(S, on="sha256", how="left").merge(D, on="sha256", how="left").merge(M, on="sha256", how="left")
    assert len(X) == len(A) == 3161 and X.vlm_top.notna().all() and X.F_VLM.notna().all()
    X = X[X.client == "inaturalist"].copy()
    X["data"] = pd.to_datetime(X.observed_on, errors="coerce")
    for s in ("VLM", "DIN", "F_VLM"):
        X[f"ok_{s}"] = ((X.vlm_top if s == "VLM" else X[s]) == X.label).astype(float)
    return X


def periods(X, before_end):
    p = pd.Series(pd.NA, index=X.index, dtype="object")
    p[X.data <= pd.Timestamp(before_end)] = "before"
    p[X.data >= pd.Timestamp(AFTER_START)] = "after"
    return p


class Boot:
    """Group bootstrap within each period and class: indices resampled once, used for all outcomes."""

    def __init__(self, Y, classes, seed=0):
        rng = np.random.default_rng(seed)
        self.idx = {}
        for (per, cl), d in Y.groupby(["period", "label"]):
            if cl not in classes:
                continue
            groups = {g: np.flatnonzero((Y.index.isin(dd.index))) for g, dd in d.groupby("split_group")}
            names = list(groups)
            choices = rng.integers(0, len(names), size=(B, len(names)))
            self.idx[(per, cl)] = (names, groups, choices)

    def mean(self, v, per, cl):
        names, groups, choices = self.idx[(per, cl)]
        sums = np.array([v[groups[g]].sum() for g in names])
        counts = np.array([len(groups[g]) for g in names])
        return sums[choices].sum(1) / counts[choices].sum(1)


def difference(Y, col, classes, weights, boot):
    v = Y[col].to_numpy()
    estimate, draws = 0.0, np.zeros(B)
    for cl in classes:
        w = weights[cl] / sum(weights.values())
        for per, sign in (("after", 1), ("before", -1)):
            m = Y[(Y.period == per) & (Y.label == cl)][col].mean()
            estimate += sign * w * m
            draws += sign * w * boot.mean(v, per, cl)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return estimate, lo, hi, draws


def analyse(X, before_end, seed=0):
    X = X.assign(period=periods(X, before_end))
    Y = X[X.period.notna()].reset_index(drop=True)
    counts = pd.crosstab(Y.label, Y.period)
    classes = [c for c in counts.index if counts.loc[c].min() >= MIN_PER_CLASS]
    weights = {c: int(counts.loc[c, "after"]) for c in classes}
    boot = Boot(Y, classes, seed)
    ris = {s: difference(Y, f"ok_{s}", classes, weights, boot) for s in ("VLM", "DIN", "F_VLM")}
    g = ris["F_VLM"][3] - ris["DIN"][3]
    gs = ris["F_VLM"][0] - ris["DIN"][0]
    ris["gain"] = (gs, *np.percentile(g, [2.5, 97.5]), g)
    return Y, counts, classes, weights, ris


def reading(lo, hi):
    if lo > -MARGIN:
        return "no sign of memorisation"
    if hi < 0:
        return "sign of memorisation"
    return "cannot be told"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="dates shuffled among the images (no difference expected)")
    args = ap.parse_args()
    X = load()
    if args.dry_run:
        # shuffled dates and synthetic outcomes: the dry run shows no real number
        rng = np.random.default_rng(1)
        X["data"] = X.data.to_numpy()[rng.permutation(len(X))]
        for s in ("VLM", "DIN", "F_VLM"):
            X[f"ok_{s}"] = (rng.random(len(X)) < 0.9).astype(float)
    out = tempfile.mkdtemp(prefix="memorisation_dry_run_") if args.dry_run else HERE
    f3 = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"  # noqa: E731

    Y, counts, classes, weights, ris = analyse(X, BEFORE_END)
    outcome = reading(ris["VLM"][1], ris["VLM"][2])
    md = [f"# Memorisation check of the VLM{' (DRY RUN, shuffled periods)' if args.dry_run else ''}", "",
          f"Computed on {time.strftime('%d/%m/%Y %H:%M')}. "
          f"Client iNaturalist: before = taken up to {BEFORE_END}, after = from {AFTER_START}. "
          f"Classes in the measure: {', '.join(classes)} (weights of the after period: "
          f"{', '.join(f'{c} {weights[c]}' for c in classes)}).", "",
          "Images per class and period:", "", "```", counts.to_string(), "```", "",
          f"**Outcome: {outcome}.** VLM alone, standardised accuracy after − before: {f3(ris['VLM'])} "
          f"(fixed margin: {MARGIN}).", "",
          "Descriptive, outside the outcome (same standardisation):", "",
          f"- DINOv2 alone: {f3(ris['DIN'])}",
          f"- DINOv2 + VLM: {f3(ris['F_VLM'])}",
          f"- fusion gain (F_VLM − DIN), after − before: {f3(ris['gain'])}", ""]

    rows = []
    for cl in sorted(Y.label.unique()):
        for per in ("before", "after"):
            d = Y[(Y.label == cl) & (Y.period == per)]
            if not len(d):
                continue
            r = dict(class_name=cl, period=per, n=len(d))
            for s in ("VLM", "DIN", "F_VLM"):
                k = int(d[f"ok_{s}"].sum())
                lo, hi = wilson(k, len(d))
                r.update({f"acc_{s}": k / len(d), f"acc_{s}_lo": lo, f"acc_{s}_hi": hi})
            rows.append(r)
    pc = pd.DataFrame(rows)
    pc.to_csv(os.path.join(out, "per_class.csv"), index=False)
    vis = pc.assign(**{s: [f"{a:.3f} [{lo:.3f}, {hi:.3f}]" for a, lo, hi in
                           pc[[f"acc_{s}", f"acc_{s}_lo", f"acc_{s}_hi"]].to_numpy()] for s in ("VLM", "DIN", "F_VLM")})
    md += ["Accuracy per class and period [Wilson]:", "", "```",
           vis[["class_name", "period", "n", "VLM", "DIN", "F_VLM"]].to_string(index=False), "```", ""]

    _, counts2, classes2, _, ris2 = analyse(X, BEFORE_END_VARIANT)
    md += [f"Variant with before = up to {BEFORE_END_VARIANT} ({int(counts2['before'].sum())} images in before; "
           f"classes {', '.join(classes2)}): VLM {f3(ris2['VLM'])}, reading «{reading(ris2['VLM'][1], ris2['VLM'][2])}» "
           "(descriptive).", ""]
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
