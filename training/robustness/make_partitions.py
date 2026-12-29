#!/usr/bin/env python3
"""Robustness checks, part C: alternative client partitions, for --client-file.

Each file has sha256,client for all 3161 images (the partition does not depend on the fold: in every fold the
clients receive their own train and val images). Writes here:
- client_rare_in_inaturalist.csv: the standard 10 clients, but sharka, PSA and brown spot of further_sources
  move to the inaturalist client, the largest one;
- client_dirichlet_a0.1.csv, _a0.5.csv, _a1.0.csv: 10 clients; for each class the groups (split_group) are
  divided among the clients with proportions from Dir(alpha), seed 0, ignoring the sources; the draw is repeated
  until every client has at least MIN_IMG images (number of attempts reported);
- partitions.md: images per client and class, and per client and fold in train.
The 12-client variant has no file: just remove --merge further_sources=... from the launch command.

Usage, from the repository root:  python training/robustness/make_partitions.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CV = os.path.join(ROOT, "training", "cv")
sys.path.insert(0, os.path.join(ROOT, "training"))
from data import CLASSES  # noqa: E402

RARE = ["sharka", "psa", "brown_spot"]
N_CLIENT, MIN_IMG, SEED = 10, 30, 0


def dirichlet(df, alpha):
    g = (df.groupby("split_group").agg(label=("label", lambda s: s.mode().iloc[0]), n=("sha256", "size"))
         .reset_index().sort_values("split_group"))
    rng = np.random.default_rng(SEED)
    for attempt in range(1, 1001):
        client = {}
        for label in CLASSES:
            sub = g[g.label == label]
            ids = sub.split_group.to_numpy()[rng.permutation(len(sub))]
            p = rng.dirichlet(np.full(N_CLIENT, alpha))
            cuts = (np.cumsum(p)[:-1] * len(ids)).round().astype(int)
            for c, part in enumerate(np.split(ids, cuts)):
                for gid in part:
                    client[gid] = f"d{c:02d}"
        cl = df.split_group.map(client).rename("client")
        if cl.value_counts().reindex([f"d{c:02d}" for c in range(N_CLIENT)], fill_value=0).min() >= MIN_IMG:
            return cl, attempt
    raise RuntimeError(f"alpha {alpha}: no partition with at least {MIN_IMG} images per client")


def main():
    df = pd.read_csv(os.path.join(CV, "assignment.csv"), dtype=str, keep_default_na=False)
    df = df.sort_values("sha256").reset_index(drop=True)
    assert len(df) == 3161
    folds = [pd.read_csv(os.path.join(CV, f"fold{k}.csv"), dtype=str).set_index("sha256").split for k in range(5)]
    parts = {}
    c = df.fl_client.copy().rename("client")
    move = (df.fl_client == "further_sources") & df.label.isin(RARE)
    c[move] = "inaturalist"
    parts["client_rare_in_inaturalist"] = (c, f"{int(move.sum())} moved images")
    for alpha in (0.1, 0.5, 1.0):
        cl, t = dirichlet(df, alpha)
        parts[f"client_dirichlet_a{alpha}"] = (cl, f"attempts: {t}")
    out = ["# Alternative client partitions\n"]
    for name, (cl, note) in parts.items():
        pd.DataFrame({"sha256": df.sha256, "client": cl}).to_csv(os.path.join(HERE, name + ".csv"), index=False)
        t = pd.crosstab(cl, df.label).reindex(columns=CLASSES, fill_value=0)
        t["total"] = t.sum(axis=1)
        tr = pd.DataFrame({f"fold{k}": cl[df.sha256.map(f).eq("train").to_numpy()].value_counts()
                           for k, f in enumerate(folds)}).fillna(0).astype(int)
        out += [f"## {name} ({note})\n", "Images per client and class (all):\n", "```", t.to_string(), "```\n",
                "Training images per client and fold:\n", "```", tr.to_string(), "```\n"]
        print(name, note)
        print(t.to_string(), "\n")
    with open(os.path.join(HERE, "partitions.md"), "w") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    main()
