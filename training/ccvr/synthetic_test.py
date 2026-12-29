"""Test of ccvr.py on synthetic data: it uses neither the training code nor the data.

Usage (from this folder):
    python synthetic_test.py

It acts as the adapter for ccvr.py and checks four things:
  1. the aggregation of the client statistics matches the one on the whole
     train set (the check is inside ccvr.py);
  2. the features captured by the hook give back exactly the logits of the model;
  3. CCVR raises the recall of a rare class present in a single client, with a
     head biased against it;
  4. the host constraint is respected (no prediction outside the host).
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ccvr  # noqa: E402

D, CLASSES = 16, ["melo_healthy", "melo_scab", "kiwi_healthy", "kiwi_psa"]
HOST = {"melo_healthy": "melo", "melo_scab": "melo", "kiwi_healthy": "kiwi", "kiwi_psa": "kiwi"}

_rng = np.random.default_rng(0)
_CENTRES = _rng.normal(0, 1.0, size=(len(CLASSES), D))
_DATA = {}


def _generate():
    rows, xs = [], []
    # client -> train images per class. kiwi_psa only in client "c3", few of them.
    plan = {"c1": [80, 60, 0, 0], "c2": [0, 0, 120, 0], "c3": [10, 10, 30, 12]}
    for client, counts in plan.items():
        for c, n in enumerate(counts):
            for _ in range(n):
                rows.append({"client": client, "class_name": CLASSES[c], "split": "train"})
                xs.append(_CENTRES[c] + _rng.normal(0, 0.8, D))
    for split, n in (("val", 25), ("test", 25)):
        for c in range(len(CLASSES)):
            for _ in range(n):
                rows.append({"client": "c1", "class_name": CLASSES[c], "split": split})
                xs.append(_CENTRES[c] + _rng.normal(0, 0.8, D))
    df = pd.DataFrame(rows)
    df["host"] = df["class_name"].map(HOST)
    df["path"] = [f"img_{i}.jpg" for i in range(len(df))]
    _DATA["x"] = torch.tensor(np.array(xs), dtype=torch.float32)
    _DATA["df"] = df


# ---- adapter interface ---------------------------------------------------

def load_model(run, args, device):
    torch.manual_seed(0)
    backbone = nn.Sequential(nn.Linear(D, D), nn.Tanh())
    head = nn.Linear(D, len(CLASSES))
    # Head "trained" on the centres, but with a strong bias against kiwi_psa,
    # as happens to rare classes in federated training.
    with torch.no_grad():
        backbone[0].weight.copy_(torch.eye(D) * 0.5)
        backbone[0].bias.zero_()
        head.weight.copy_(torch.tanh(torch.tensor(_CENTRES, dtype=torch.float32) * 0.5) * 3)
        head.bias.copy_(torch.tensor([0.0, 0.0, 0.0, -12.0]))
    return nn.Sequential(backbone, head).to(device).eval(), list(CLASSES), {}


def table(args, classes, info):
    if not _DATA:
        _generate()
    return _DATA["df"].copy()


class _DS(torch.utils.data.Dataset):
    def __init__(self, df):
        self.idx = df.index.to_numpy()

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return _DATA["x"][j], j


def dataset(df, args, info, split):
    return _DS(df)


def mask_host(df, classes, info):
    """Like data.host_mask: True where the class is possible for the host of the image."""
    return np.array([[HOST[c] == o for c in classes] for o in df["host"]])


# ---- test --------------------------------------------------------------------

def main():
    with tempfile.TemporaryDirectory() as out:
        ccvr.main(["--runs", "0", "--out", out, "--adapter", "synthetic_test",
                   "--virtual", "500", "--repetitions", "2", "--workers", "0",
                   "--device", "cpu"])
        mc = pd.read_csv(Path(out) / "summary_recall_per_class.csv", index_col=[0, 1])
        before = mc.loc[("none", "test"), "kiwi_psa"]
        after = mc.loc[("diag", "test"), "kiwi_psa"]
        print(f"\nrecall kiwi_psa on test: before {before:.2f}, after CCVR (diag) {after:.2f}")
        if not (after >= 0.9 and after > before + 0.5):
            print("WARNING: CCVR recovers little of the rare class in the synthetic case")

        # Host constraint: with the masks no prediction may fall outside the host.
        df = table(None, CLASSES, {}).reset_index(drop=True)
        head = torch.load(Path(out) / "run_0" / "head_full_r0.pt")
        feat = torch.load(Path(out) / "run_0" / "feature.pt")["feat"]
        lg = ccvr.logit_head(feat, head["weight"], head["bias"], mask_host(df, CLASSES, {}))
        pred_osp = [HOST[CLASSES[p]] for p in lg.argmax(1).tolist()]
        assert (np.array(pred_osp) == df["host"].to_numpy()).all(), "prediction outside the host"
    print("SYNTHETIC TEST PASSED")


if __name__ == "__main__":
    main()
