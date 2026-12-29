#!/usr/bin/env python3
"""Split files for the replication on AGRIFOLD. Reads the manifests of make_manifest_agrifold.py.

- split_full.csv: the split of the manifests (70/10/20 per client, class and crop).
- split_cap<N>.csv: the same, but train has at most N images per (client, class), drawn at random with seed 42;
  the other train images become "heldout". Val and test stay whole, so the per-client accuracy is on
  all the test images. This keeps the run times manageable.

Usage, from the repository root:  python training/agrifold/make_split_agrifold.py --cap 1000"""
import argparse
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("AGRIFOLD_DATA", "agrifold_data"))
    ap.add_argument("--cap", type=int, action="append", default=[])
    a = ap.parse_args()
    M = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(a.root, "c*_manifest.csv")))],
                  ignore_index=True)
    M[["sha256", "split_saw"]].rename(columns={"split_saw": "split"}).to_csv(
        os.path.join(HERE, "split_full.csv"), index=False)
    for cap in a.cap:
        S = M[["sha256", "client", "reviewed_disease", "split_saw"]].copy()
        tr = S[S.split_saw == "train"].sample(frac=1, random_state=42)
        heldout = tr.index[tr.groupby(["client", "reviewed_disease"]).cumcount() >= cap]
        S["split"] = S.split_saw
        S.loc[heldout, "split"] = "heldout"
        S[["sha256", "split"]].to_csv(os.path.join(HERE, f"split_cap{cap}.csv"), index=False)
        t = pd.crosstab([S.client, S.reviewed_disease], S.split, margins=True)
        print(f"cap {cap}:\n{t.to_string()}\n")
        with open(os.path.join(HERE, f"counts_cap{cap}.md"), "w") as f:
            f.write(f"# Split with at most {cap} train images per client and class\n\n```\n{t.to_string()}\n```\n")


if __name__ == "__main__":
    main()
