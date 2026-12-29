"""Setup shared by prepare.py and server.py (server side only): same arguments and same steps as
train_federated.main() up to the creation of the model, so clients, images and class weights are those of the
simulated run 281 (DINOv2 ViT-S/14 + SCAFFOLD, fold 0 of the CV)."""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
ROOT = os.path.dirname(TRAINING)
sys.path.insert(0, TRAINING)

import train_federated as tf  # noqa: E402

_BASE = ["--amp", "--workers", "6",
         "--merge", "plantseg=plantseg,plantseg_v2", "--merge", "further_sources=wikimedia_commons,theses_oa,figure_cc_by",
         "--host-mask", "--rounds", "200", "--patience", "30", "--seed", "42",
         "--split-file", "training/cv/fold0.csv"]


def _argv(arch, lr, strategy, seed="42"):
    base = list(_BASE)
    base[base.index("--seed") + 1] = seed  # with seed="42" the list is the same as _BASE
    return ["--arch", arch, *base, "--lr", lr, "--strategy", strategy,
            "--name", f"jetson_real_f0_{strategy}_lr{lr}_seed{seed}"]


# Configurations of the real federated run: for each, the arguments of the reference simulated run of fold 0
# (cv_runs/queue.txt), with a different --name.
CONFIG = {
    "dinov2_scaffold": {"rif": "281", "argv": _argv("dinov2_vits14", "5e-5", "scaffold")},
    "dinov2_fedavg": {"rif": "287", "argv": _argv("dinov2_vits14", "5e-5", "fedavg")},
    "convnext_scaffold": {"rif": "296", "argv": _argv("convnext_tiny", "3e-4", "scaffold")},
    "vgg16eca_scaffold": {"rif": "315", "argv": _argv("vgg16_eca", "1e-3", "scaffold")},
    # seeds 1 and 2 of DINOv2: simulated references = seed runs on the folds
    # (cv_seed/queue.txt, fold 0), same arguments with a different --name
    "dinov2_scaffold_seed1": {"rif": "396", "argv": _argv("dinov2_vits14", "5e-5", "scaffold", "1")},
    "dinov2_fedavg_seed1": {"rif": "395", "argv": _argv("dinov2_vits14", "5e-5", "fedavg", "1")},
    "dinov2_scaffold_seed2": {"rif": "433", "argv": _argv("dinov2_vits14", "5e-5", "scaffold", "2")},
    "dinov2_fedavg_seed2": {"rif": "441", "argv": _argv("dinov2_vits14", "5e-5", "fedavg", "2")},
}
ARGV = CONFIG["dinov2_scaffold"]["argv"]

# federated client (ids in alphabetical order, as in train_federated) -> Jetson
JETSON = {i: f"Jetson{i}" for i in range(10)}


def setup(argv=None):
    """Returns (a, classes, parts, clients, masks, weights) as in train_federated.main()."""
    a = tf.parse_args(ARGV if argv is None else argv)
    os.chdir(ROOT)  # --split-file is relative to the repository root, as in the launches
    classes = tf.parse_classes(a.classes) if a.classes else list(tf.CLASSES)
    df = tf.load_records(a.root, classes, a.split_file)
    df = df[df.y >= 0].reset_index(drop=True)
    cmap = tf.client_map(sorted(df.client.unique()), a.merge)
    df["fl_client"] = df.client.map(cmap).fillna(df.client)
    parts = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    tr = parts["train"]
    names = sorted(tr.fl_client.unique())
    clients = [{"id": i, "client": c, "idx": np.flatnonzero(tr.fl_client.to_numpy() == c).tolist()}
               for i, c in enumerate(names)]
    for c in clients:
        c["w"] = float(len(c["idx"]))  # --agg-weight n
    masks = {s: tf.host_mask(p, classes) for s, p in parts.items()}
    weights = tf.class_weights(tr, len(classes), a.class_weights)
    return a, classes, parts, clients, masks, weights, df


def float_keys_and_params(model):
    sd = model.state_dict()
    param_names = [n for n, p in model.named_parameters() if p.requires_grad]
    float_keys = [k for k, v in sd.items() if v.is_floating_point()]
    return param_names, float_keys


if __name__ == "__main__":
    a, classes, parts, clients, masks, weights, df = setup()
    print({s: len(p) for s, p in parts.items()})
    print(pd.DataFrame([{"id": c["id"], "client": c["client"], "n": len(c["idx"]), "jetson": JETSON[c["id"]]}
                        for c in clients]).to_string(index=False))
    print("class weights:", dict(zip(classes, np.round(weights, 4))))
