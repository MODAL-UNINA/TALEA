#!/usr/bin/env python3
"""Folds of the grouped cross-validation.

Reads the manifests (without modifying them) and writes into this folder:
- assignment.csv: for every image its decile, group, federated client, class, host and whether its quality is
  suitable for the test set;
- fold0.csv ... fold4.csv: sha256, split (train/val/test), to be passed to --split-file;
- counts.md: images per class and per client in every fold.

Usage, from the repository root:  python training/cv/make_folds.py
"""
import os
import random
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "training"))
from data import CLASSES, manifest_paths  # noqa: E402

SEED, N_DEC, N_FOLD = 0, 10, 5
MERGE = {"plantseg_v2": "plantseg", "wikimedia_commons": "further_sources", "theses_oa": "further_sources",
         "figure_cc_by": "further_sources"}  # same as --merge in the federated runs


def main():
    frames = []
    for p in manifest_paths(ROOT):
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
        frames.append(d.loc[:, ~d.columns.duplicated()])
    df = pd.concat(frames, ignore_index=True)
    df = df[df.split_saw.isin(["train", "val", "test"])].copy()
    assert not df.sha256.duplicated().any() and (df.split_group != "").all()
    assert (df.groupby("split_group").client.nunique() == 1).all(), "a group spans two clients"
    df["fl_client"] = df.client.map(MERGE).fillna(df.client)
    df["label"] = df.reviewed_disease
    side = df[["width", "height"]].astype(float).min(axis=1)
    df["test_quality"] = ((df.background == "field") & (df.review_confidence != "low") & (df.overlays == "")
                          & (side >= 224))

    # one group = one row: most frequent class and host of the group
    g = (df.groupby("split_group")
           .agg(label=("label", lambda s: s.mode().iloc[0]), host=("host", lambda s: s.mode().iloc[0]),
                fl_client=("fl_client", "first"), n=("sha256", "size"))
           .reset_index())
    rng = random.Random(SEED)
    g["rand"] = [rng.random() for _ in range(len(g))]  # g is sorted alphabetically by split_group: stable order
    decile = {}
    for label in CLASSES:
        sub = g[g.label == label].sort_values(["fl_client", "host", "rand"])
        start = rng.randrange(N_DEC)
        for i, gid in enumerate(sub.split_group):
            decile[gid] = (start + i) % N_DEC
    df["decile"] = df.split_group.map(decile).astype(int)

    cols = ["sha256", "decile", "split_group", "client", "fl_client", "label", "host", "organ", "background",
            "training_only", "test_quality", "split_saw", "local_path"]
    df[cols].sort_values("sha256").to_csv(os.path.join(HERE, "assignment.csv"), index=False)

    out = ["# Folds: counts\n"]
    for k in range(N_FOLD):
        test, val = {2 * k, 2 * k + 1}, (2 * k + 2) % N_DEC
        split = df.decile.map(lambda d: "test" if d in test else "val" if d == val else "train")
        pd.DataFrame({"sha256": df.sha256, "split": split}).sort_values("sha256").to_csv(
            os.path.join(HERE, f"fold{k}.csv"), index=False)
        t1 = pd.crosstab(df.label, split).reindex(index=CLASSES, columns=["train", "val", "test"], fill_value=0)
        t2 = pd.crosstab(df.fl_client, split).reindex(columns=["train", "val", "test"], fill_value=0)
        t3 = pd.crosstab(df.label[df.test_quality], split[df.test_quality]).reindex(index=CLASSES, fill_value=0)
        out += [f"## Fold {k}\n", "By class:\n", "```", t1.to_string(), "```\n", "By federated client:\n", "```",
                t2.to_string(), "```\n", "Test-quality images only, by class:\n", "```", t3.to_string(), "```\n"]
        # checks: every class in train, val and test, every client in train
        assert (t1.train > 0).all() and (t1.val > 0).all() and (t1.test > 0).all(), f"fold {k}: missing class\n{t1}"
        assert (t2.train > 0).all(), f"fold {k}: client without train\n{t2}"
        tr = df[split == "train"]
        empty = pd.crosstab(tr.fl_client, tr.label)
        out += ["Classes per client in train (images):\n", "```", empty.to_string(), "```\n"]
    with open(os.path.join(HERE, "counts.md"), "w") as f:
        f.write("\n".join(out))
    print(pd.crosstab(df.label, df.decile).reindex(CLASSES).to_string())
    print(pd.crosstab(df.fl_client, df.decile).to_string())


if __name__ == "__main__":
    main()
