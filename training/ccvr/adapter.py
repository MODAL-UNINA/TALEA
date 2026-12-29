"""Adapter between ccvr.py and the training code (training/*.py).

Reproduces the evaluation of train_federated.py:
- model from config.json + best.pt, like heatmap.py (load_run);
- images from load_records() and federated clients (fl_client) from data_used.csv of the run,
  so the clients are exactly those of training;
- evaluation transforms of build_transforms(train=False). As in training,
  train and val go through the cache at cache_size px (256), test does not;
- host constraint of data.host_mask (agronomic table HOSTS_BY_CLASS);
- class weights of data.class_weights, to have the val loss weighted as in training.

The ccvr folder must be placed in training/ (training/ccvr/), or --root must be given.
"""

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent


def add_arguments(p):
    p.add_argument("--root", default=str(HERE.parent.parent),
                   help="repository root (default: two levels above this file)")
    # Test v1 (444 images): the test images of run 017. audit/test_v1.csv (316 rows) is a different file.
    p.add_argument("--test-v1", default="training/runs/old_9client/017_*/eval_test/predictions.csv",
                   help="CSV (also with *) with the sha256 column of the test v1 images, relative to --root")


def _ingest(args):
    training = os.path.join(args.root, "training")
    if training not in sys.path:
        sys.path.insert(0, training)
    import data
    import model
    return data, model


def load_model(run, args, device):
    data, model = _ingest(args)
    found = glob.glob(os.path.join(args.root, "training", "runs", f"{int(run):03d}_*"))
    if len(found) != 1:
        raise RuntimeError(f"run {run}: found {len(found)} folders: {found}")
    r = found[0]
    cfg = json.load(open(os.path.join(r, "config.json")))
    ck = torch.load(os.path.join(r, "best.pt"), map_location="cpu", weights_only=True)
    m = model.build_model(cfg["arch"], len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["model"])
    m.to(device).eval()
    print(f"  {os.path.basename(r)}: {cfg['arch']}, strategy {ck.get('strategy')}, round {ck.get('round')}",
          flush=True)
    return m, list(ck["classes"]), {"dir": r, "cfg": cfg}


def table(args, classes, info):
    data, _ = _ingest(args)
    df = data.load_records(args.root, classes)
    df = df[df.y >= 0].reset_index(drop=True)
    used = pd.read_csv(os.path.join(info["dir"], "data_used.csv"))
    # The images must be the same as in training, with the same split.
    a = df.set_index("sha256")["split"]
    b = used.set_index("sha256")["split"]
    if set(a.index) != set(b.index) or (a.loc[b.index] != b).any():
        raise RuntimeError(
            f"{info['dir']}: the current manifests do not match data_used.csv of the run "
            f"({len(set(a.index) ^ set(b.index))} different images): the data set changed after the run.")
    df = df.merge(used[["sha256", "fl_client"]], on="sha256", how="left")
    df["client"] = df["fl_client"]  # federated client (sources possibly merged with --merge)
    df["class_name"] = df["label"]
    f_v1 = glob.glob(os.path.join(args.root, args.test_v1))
    if len(f_v1) != 1:
        raise RuntimeError(f"--test-v1 {args.test_v1}: found {len(f_v1)} files")
    tv1 = pd.read_csv(f_v1[0])
    key = next(k for k in ("sha256", "local_path", "path") if k in tv1.columns)
    df["test_v1"] = (df["split"] == "test") & df[key].isin(tv1[key])
    n_v1 = int(df["test_v1"].sum())
    print(f"  images: train {int((df.split == 'train').sum())}, val {int((df.split == 'val').sum())}, "
          f"test {int((df.split == 'test').sum())} (test v1: {n_v1})", flush=True)
    if n_v1 != len(tv1):
        print(f"  WARNING: test v1 has {len(tv1)} rows, {n_v1} found", flush=True)
    return df


class _Images(torch.utils.data.Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return self.base[i][0], i


def dataset(df, args, info, split):
    data, _ = _ingest(args)
    cfg = info["cfg"]
    # As in train_federated.py: train and val cached at cache_size px, test read from disk.
    cache = (cfg.get("cache_size") or None) if split in ("train", "val") else None
    base = data.SawDataset(df.reset_index(drop=True),
                           data.build_transforms(cfg["image_size"], train=False), cache)
    base.preload()
    return _Images(base)


def mask_host(df, classes, info):
    if not info["cfg"].get("host_mask"):
        return None
    return sys.modules["data"].host_mask(df, classes)  # imported by load_model


def weights_class(df_train, classes, info):
    # config.json stores the weights already computed ({class: weight}); vars(a) overwrites the mode with them.
    w = info["cfg"].get("class_weights", "sqrt")
    if isinstance(w, dict):
        return np.array([w[c] for c in classes], dtype=float)
    return sys.modules["data"].class_weights(df_train, len(classes), w)


def check(df, pred, classes, info, split):
    """The original model must give the same predictions as eval_<split>/predictions.csv."""
    f = os.path.join(info["dir"], f"eval_{split}", "predictions.csv")
    if not os.path.exists(f):
        return
    P = pd.read_csv(f)[["sha256", "pred"]]
    my = pd.DataFrame({"sha256": df["sha256"].to_numpy(), "my": [classes[p] for p in pred]})
    j = my.merge(P, on="sha256")
    agreement = float((j["my"] == j["pred"]).mean())
    print(f"  check {split}: predictions identical to eval_{split}/predictions.csv in "
          f"{100 * agreement:.1f}% of {len(j)} images", flush=True)
    if agreement < 0.98:
        raise RuntimeError(f"{split}: agreement {agreement:.3f} with predictions.csv: preprocessing different from training?")
