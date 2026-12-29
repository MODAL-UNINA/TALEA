#!/usr/bin/env python3
"""train_federated.py on the 10 AGRIFOLD classes, without touching the shared scripts.

Replaces in place the list data.CLASSES with the 10 AGRIFOLD classes (same list object, so train_federated,
train_central and evaluate see it) and then calls train_federated.main() with the same arguments. Nothing else
changes: same training, aggregation and evaluation code as the runs on our data set. Without --host-mask (AGRIFOLD has
no host constraint). --root must be the folder of the AGRIFOLD data with the manifests.

Usage, from the repository root:
  python training/agrifold/train_federated_agrifold.py --root agrifold_data \
      --split-file training/agrifold/split_cap1000.csv --arch dinov2_vits14 --strategy scaffold ..."""
import os
import sys

TRAINING = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TRAINING)

import data  # noqa: E402

CLASSES_AGRIFOLD = ["healthy", "late_blight", "early_blight", "bacterial_spot", "powdery_mildew", "black_rot", "rust",
                   "brown_spot", "yellow", "mosaic"]
data.CLASSES[:] = CLASSES_AGRIFOLD

import train_federated  # noqa: E402

if __name__ == "__main__":
    assert "--host-mask" not in sys.argv, "AGRIFOLD has no host constraint"
    assert train_federated.CLASSES is data.CLASSES and list(train_federated.CLASSES) == CLASSES_AGRIFOLD
    train_federated.main()
