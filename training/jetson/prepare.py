"""Prepares on the server the packages to copy to the Jetsons.

    python training/jetson/prepare.py [--only Jetson0]

packages/JetsonK/ contains:
  code/        client.py, model.py (copy of training/model.py), start scripts; on Jetson0 also
                 measure_inference.py
  torch_home/    hub/facebookresearch_dinov2_main: only the code of the DINOv2 architecture, already in the server cache;
                 the weights come from the server (pretrained=False on the Jetson), no download
  client/        the train images of client K (fold 0) as in the cache of the simulated run: open_image(path, 256),
                 saved as PNG (lossless), and manifest.csv with the class and the classes possible for the host
  inference/     Jetson0 only: the 645 test images of fold 0 in the original files and the best.pt checkpoints of runs
                 281 (DINOv2), 296 (ConvNeXt-T) and 315 (VGG16-ECA), all SCAFFOLD on fold 0
  SHA256SUMS     to check the copy
Each Jetson receives only the images of its own client.
"""

import argparse
import hashlib
import os
import shutil

import numpy as np
import pandas as pd
from PIL import Image

import shared
from data import open_image

HERE = shared.HERE
OUT = os.path.join(HERE, "packages")
HUB = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
RUN_INFERENCE = {"dinov2_vits14": "281", "convnext_tiny": "296", "vgg16_eca": "315"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_sums(base):
    rows = []
    for d, _, files in os.walk(base):
        for f in sorted(files):
            p = os.path.join(d, f)
            if f != "SHA256SUMS":
                rows.append(f"{sha256(p)}  {os.path.relpath(p, base)}")
    with open(os.path.join(base, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sorted(rows, key=lambda r: r.split("  ", 1)[1])) + "\n")
    return len(rows)


def mask_cols(m):
    return {f"m{j}": int(v) for j, v in enumerate(m)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="prepare a single Jetson (e.g. Jetson0)")
    args = ap.parse_args()
    a, classes, parts, clients, masks, weights, df = shared.setup()
    tr, te = parts["train"], parts["test"]

    for c in clients:
        name = shared.JETSON[c["id"]]
        if args.only and name != args.only:
            continue
        base = os.path.join(OUT, name)
        if os.path.exists(base):
            raise SystemExit(f"{base} already exists: not overwriting it")
        os.makedirs(os.path.join(base, "client", "images"))
        os.makedirs(os.path.join(base, "code"))
        for f in ("client.py", "start_client.sh"):
            shutil.copy2(os.path.join(HERE, f), os.path.join(base, "code", f))
        shutil.copy2(os.path.join(shared.TRAINING, "model.py"), os.path.join(base, "code", "model.py"))
        shutil.copytree(HUB, os.path.join(base, "torch_home", "hub", "facebookresearch_dinov2_main"),
                        ignore=shutil.ignore_patterns("__pycache__", ".git"))
        rows = []
        for pos, i in enumerate(c["idx"]):  # same order as c["idx"]: same permutations of the sampler
            r = tr.iloc[i]
            Image.fromarray(np.asarray(open_image(r.path, a.cache_size))).save(
                os.path.join(base, "client", "images", f"{r.sha256}.png"))
            rows.append({"pos": pos, "sha256": r.sha256, "y": int(r.y), "label": r.label,
                          **mask_cols(masks["train"][i])})
        pd.DataFrame(rows).to_csv(os.path.join(base, "client", "manifest.csv"), index=False)
        with open(os.path.join(base, "client", "client.txt"), "w") as f:
            f.write(f"client_id={c['id']}\nclient={c['client']}\nn_train={len(c['idx'])}\n")
        if name == "Jetson0":
            os.makedirs(os.path.join(base, "inference", "images"))
            os.makedirs(os.path.join(base, "inference", "models"))
            for f in ("measure_inference.py", "start_inference.sh"):
                shutil.copy2(os.path.join(HERE, f), os.path.join(base, "code", f))
            rows = []
            for i, r in te.iterrows():
                ext = os.path.splitext(r.path)[1].lower()
                shutil.copy2(r.path, os.path.join(base, "inference", "images", f"{r.sha256}{ext}"))
                rows.append({"pos": i, "sha256": r.sha256, "file": f"{r.sha256}{ext}", "y": int(r.y),
                              "label": r.label, **mask_cols(masks["test"][i])})
            pd.DataFrame(rows).to_csv(os.path.join(base, "inference", "manifest.csv"), index=False)
            for arch, run in RUN_INFERENCE.items():
                d, = [x for x in os.listdir(os.path.join(shared.TRAINING, "runs")) if x.startswith(run + "_")]
                shutil.copy2(os.path.join(shared.TRAINING, "runs", d, "best.pt"),
                             os.path.join(base, "inference", "models", f"{run}_{arch}.pt"))
        n = write_sums(base)
        print(f"{name}: client {c['client']} ({len(c['idx'])} images), {n} files")


if __name__ == "__main__":
    main()
