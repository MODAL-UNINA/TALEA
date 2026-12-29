#!/usr/bin/env python3
"""Phase 2 queues, part A, with the lr chosen in phase 1 (FedAvg 5e-5, FedProx 5e-5 with mu 0.01).

  --mu    queue_phase2_mu.txt: grid of FedProx mu at its best lr (mu 0.001, 0.1, 0.9; seeds 42 and 1),
          on the current split, with the same recipe as the A1 runs (200 rounds, patience 20).    6 runs
  --rest queue_phase2_rest.txt, to launch when the 6 mu runs have finished:
          - FedProx on the 5 CV folds with the (lr, mu) pair chosen by summary_robustness.choose
            (minimum val loss, mean over seeds 42 and 1), CV recipe (200 rounds, patience 30);    5 runs
          - partial participation, 5 clients out of 10 per round, SCAFFOLD (lr 5e-5) and FedAvg with its
            own lr, up to 400 rounds, patience 60 (same client updates per full round).           10 runs
          FedAvg on the folds with its own lr: no run needed, 5e-5 wins and the CV runs are reused.

The runs are named b2_A2_*; summary_robustness.py recognises them by their configuration, not by name.
Usage, from the repository root:  python training/robustness/make_queues_phase2.py --mu | --rest"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summary_robustness as R  # noqa: E402

CV = "training/cv"
MIB = 7000
FED = ("python training/train_federated.py --arch dinov2_vits14 --amp --workers 6 --host-mask --rounds 200 "
       "--patience 30 --seed 42 --merge plantseg=plantseg,plantseg_v2 "
       "--merge further_sources=wikimedia_commons,theses_oa,figure_cc_by")


def row(name, cmd):
    return f"{MIB} b2_{name} {cmd} --name b2_{name}"


def lr_txt(x):
    return f"{x:.0e}".replace("e-0", "e-")


def queue_mu():
    _, _, choice, *_ = R.load(pd.read_csv(os.path.join(R.CV, "assignment.csv")))
    lp = choice.get("lr_fedprox")
    assert lp is not None and abs(lp - 5e-5) < 1e-12, choice
    rows = []
    for mu in R.MU_OTHERS:
        for seed in (42, 1):
            cmd = FED.replace("--patience 30", "--patience 20").replace("--seed 42", f"--seed {seed}")
            rows.append(row(f"A2_fedprox_lr{lr_txt(lp)}_mu{mu}_seed{seed}",
                              f"{cmd} --lr {lr_txt(lp)} --strategy fedprox --mu {mu}"))
    return "queue_phase2_mu.txt", rows, choice


def queue_rest():
    _, _, choice, *_ = R.load(pd.read_csv(os.path.join(R.CV, "assignment.csv")))
    assert choice.get("complete"), f"lr and mu choice not complete: {choice}"
    lf, lp, mp = choice["lr_fedavg"], choice["lr_fedprox"], choice["mu_fedprox"]
    rows = []
    for k in range(5):
        rows.append(row(f"A2_fedprox_fold_f{k}", f"{FED} --lr {lr_txt(lp)} --strategy fedprox --mu {mp} "
                                                  f"--split-file {CV}/fold{k}.csv"))
    pp = FED.replace("--rounds 200", "--rounds 400").replace("--patience 30", "--patience 60")
    for k in range(5):
        for strat, lr in (("scaffold", 5e-5), ("fedavg", lf)):
            rows.append(row(f"A2_pp5_{strat}_f{k}", f"{pp} --lr {lr_txt(lr)} --strategy {strat} "
                                                     f"--clients-per-round 5 --split-file {CV}/fold{k}.csv"))
    return "queue_phase2_rest.txt", rows, choice


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--mu", action="store_true")
    g.add_argument("--rest", action="store_true")
    a = ap.parse_args()
    name, rows, choice = queue_mu() if a.mu else queue_rest()
    with open(os.path.join(HERE, name), "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"{name}: {len(rows)} runs; choice: {choice}")
