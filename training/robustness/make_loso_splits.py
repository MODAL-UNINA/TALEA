#!/usr/bin/env python3
"""Robustness checks, part D: leave one client out.

For each of the 10 federated clients: all its images become test; the other clients keep the current split
(split_saw) for train and val, and their test images become "heldout" (held out). Writes here loso_<client>.csv
(sha256, split) for --split-file, and loso.md with the classes of the held-out client that are present in or
absent from the others' train (absent classes cannot be learnt and are counted separately).

Usage, from the repository root:  python training/robustness/make_loso_splits.py
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "training"))
from data import CLASSES  # noqa: E402


def main():
    df = pd.read_csv(os.path.join(ROOT, "training", "cv", "assignment.csv"), dtype=str,
                     keep_default_na=False).sort_values("sha256").reset_index(drop=True)
    assert len(df) == 3161 and df.split_saw.isin(["train", "val", "test"]).all()
    out = ["# Leave one client out\n"]
    for c in sorted(df.fl_client.unique()):
        heldout = df.fl_client == c
        split = df.split_saw.where(~heldout, "test")
        split = split.where(heldout | (df.split_saw != "test"), "heldout")
        pd.DataFrame({"sha256": df.sha256, "split": split}).to_csv(os.path.join(HERE, f"loso_{c}.csv"), index=False)
        in_train = set(df.label[split == "train"])
        test = df.label[split == "test"].value_counts().reindex(CLASSES, fill_value=0)
        rows = [f"| {k} | {n} | {'sì' if k in in_train else '**no**'} |" for k, n in test.items() if n > 0]
        out += [f"## {c}\n", f"Train {int((split == 'train').sum())}, val {int((split == 'val').sum())}, "
                f"test {int((split == 'test').sum())}, held out {int((split == 'heldout').sum())}.\n",
                "| Class | Test | In the others' train |", "|---|---|---|"] + rows + [""]
        print(c, dict(test[test > 0]), "absent from train:", [k for k in test[test > 0].index if k not in in_train])
    with open(os.path.join(HERE, "loso.md"), "w") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    main()
