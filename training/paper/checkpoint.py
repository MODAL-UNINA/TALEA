"""Round (or epoch) of the evaluated model, with the training rule.

train_federated.py and train_central.py save best.pt only when the validation loss drops more than 1e-4 below
the minimum seen so far (`improved = vl < best_loss - 1e-4`). The round of the loss minimum
(`h.val_loss.idxmin()`) differs from it in 15 runs out of about 490, so the "Round"/"Epoch" and "Traffic" columns
of the tables use this function. The metrics always come from the checkpoint. This module applies the training rule,
checked against train.log when the log reports it (federated: "checkpoint: round N"; centralised and local only: the
last epoch marked "*").
"""
import os
import re

import pandas as pd


def round_checkpoint(d):
    """(round or epoch of the checkpoint, validation loss at that round) for the folder of a run."""
    h = pd.read_csv(os.path.join(d, "history.csv"))
    best, chosen = float("inf"), None
    for e, v in zip(h.epoch, h.val_loss):
        if v < best - 1e-4:
            best, chosen = v, int(e)
    log = os.path.join(d, "train.log")
    if os.path.exists(log):
        t = open(log, errors="ignore").read()
        m = re.search(r"checkpoint: round (\d+)", t)
        stars = re.findall(r"^\s*epoch\s+(\d+)\s.*\*\s+\(", t, flags=re.M)
        if m:
            assert int(m.group(1)) == chosen, (d, m.group(1), chosen)
        elif stars:
            assert int(stars[-1]) == chosen, (d, stars[-1], chosen)
    return chosen, best
