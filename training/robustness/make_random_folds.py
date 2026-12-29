#!/usr/bin/env python3
"""Robustness checks, part B: random folds by photo, like the AGRIFOLD split.

Same scheme as the group folds of the CV (deciles 0-9; fold k: test = deciles 2k and 2k+1, val = 2k+2, train =
the rest), but the decile is assigned to each image on its own, stratified by class and federated client,
ignoring split_group. Reads training/cv/assignment.csv (does not touch the manifests) and writes here:
- random_fold<k>.csv (sha256, split) for --split-file;
- counts_random.md: images per class and client, and groups split between train and test in each fold.

Usage, from the repository root:  python training/robustness/make_random_folds.py
"""
import os
import random
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "training"))
from data import CLASSES  # noqa: E402

SEED, N_DEC, N_FOLD = 0, 10, 5


def fold_split(decile, k):
    test, val = {2 * k, 2 * k + 1}, (2 * k + 2) % N_DEC
    return decile.map(lambda d: "test" if d in test else "val" if d == val else "train")


def main():
    df = pd.read_csv(os.path.join(ROOT, "training", "cv", "assignment.csv"), dtype=str,
                     keep_default_na=False)
    assert len(df) == 3161, len(df)
    rng = random.Random(SEED)
    df = df.sort_values("sha256").reset_index(drop=True)
    df["rand"] = [rng.random() for _ in range(len(df))]
    decile = {}
    # fixed order of the classes: it decides the sequence of the random draws
    order = ["leaf_curl", "healthy", "brown_spot", "brown_rot", "psa", "sharka", "scab"].index
    for (label, client), sub in sorted(df.groupby(["label", "fl_client"]), key=lambda t: (order(t[0][0]), t[0][1])):
        start = rng.randrange(N_DEC)
        for i, sha in enumerate(sub.sort_values("rand").sha256):
            decile[sha] = (start + i) % N_DEC
    df["random_decile"] = df.sha256.map(decile).astype(int)

    out = ["# Random folds by photo: counts\n",
           "Groups split = groups (split_group) with images in both the train and the test of the fold.\n"]
    for k in range(N_FOLD):
        split = fold_split(df.random_decile, k)
        pd.DataFrame({"sha256": df.sha256, "split": split}).to_csv(os.path.join(HERE, f"random_fold{k}.csv"),
                                                                    index=False)
        t1 = pd.crosstab(df.label, split).reindex(index=CLASSES, columns=["train", "val", "test"], fill_value=0)
        t2 = pd.crosstab(df.fl_client, split).reindex(columns=["train", "val", "test"], fill_value=0)
        assert (t1 > 0).all().all(), f"fold {k}: missing class\n{t1}"
        assert (t2.train > 0).all(), f"fold {k}: client without train images\n{t2}"
        g = pd.crosstab(df.split_group, split)
        broken = int(((g.get("train", 0) > 0) & (g.get("test", 0) > 0)).sum())
        multi = int((g.sum(axis=1) > 1).sum())
        img_test_with_twin = int(df[(split == "test") & df.split_group.isin(
            g.index[(g.get("train", 0) > 0) & (g.get("test", 0) > 0)])].shape[0])
        out += [f"## Fold {k}\n",
                f"Groups split between train and test: {broken} out of {multi} groups with more than one image; "
                f"test images with a twin in train: {img_test_with_twin} out of {int((split == 'test').sum())}.\n",
                "```", t1.to_string(), "```\n", "```", t2.to_string(), "```\n"]
    with open(os.path.join(HERE, "counts_random.md"), "w") as f:
        f.write("\n".join(out))
    df[["sha256", "random_decile"]].to_csv(os.path.join(HERE, "random_assignment.csv"), index=False)
    print("\n".join(l for l in out if l.startswith("Groups split")))


if __name__ == "__main__":
    main()
