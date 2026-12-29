"""Common functions of the VLM second opinion: reading a run, candidates per host, folders.

Nothing in this module writes to the run folder: only eval_<split>/predictions.csv and config.json are read.
Results always go to <run>/second_opinion/<tag>/.
"""

import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
sys.path.insert(0, TRAINING)

from data import CLASSES, HOSTS_BY_CLASS, KNOWN_HOSTS, manifest_paths  # noqa: E402

# The two VLM answers that are not a class: they always lead to abstention.
FIXED = ["none", "not_assessable"]
DESCRIPTIONS = os.path.join(HERE, "class_descriptions.yaml")


def run_info(run_dir):
    """(repository root, run config, run classes). As in evaluate.py: if the root saved in the config does not
    exist on this machine, the folder that contains training/ is used."""
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    root = cfg.get("root")
    if not root or not os.path.isdir(root):
        root = os.path.dirname(TRAINING)
    return root, cfg, list(cfg.get("classes", CLASSES))


def load_predictions(run_dir, split, root):
    """predictions.csv of a split, with the background (background) column (field/lab/composite) taken from the manifests."""
    df = pd.read_csv(os.path.join(run_dir, f"eval_{split}", "predictions.csv"))
    df["split"] = split
    frames = []
    for p in manifest_paths(root):
        m = pd.read_csv(p, low_memory=False, usecols=lambda c: c in ("sha256", "background"))
        if {"sha256", "background"} <= set(m.columns):
            frames.append(m)
    if frames:
        bg = pd.concat(frames).drop_duplicates("sha256")
        df = df.merge(bg, on="sha256", how="left")
    else:
        df["background"] = pd.NA
    df["host"] = df["host"].fillna("unknown")
    return df


def candidates(host, classes):
    """Possible classes for the host (same table as --host-mask). Unknown host: all of them."""
    if host not in KNOWN_HOSTS:
        return list(classes)
    return [c for c in classes if c not in HOSTS_BY_CLASS or host in HOSTS_BY_CLASS[c]]


def model_tag(model_id):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.split("/")[-1])


def out_dir(run_dir, tag, override=None):
    d = override or os.path.join(run_dir, "second_opinion", tag)
    os.makedirs(d, exist_ok=True)
    return d
