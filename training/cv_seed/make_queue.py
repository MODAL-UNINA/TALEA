#!/usr/bin/env python3
"""Writes queue.txt for the two extra seeds on the folds.

    python training/cv_seed/make_queue.py

Starts from the DINOv2 SCAFFOLD and FedAvg lines of the CV queue and changes only --seed and --name.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE_CV = os.path.join(os.path.dirname(HERE), "cv_runs", "queue.txt")
SEEDS = [1, 2]


def main():
    cv = {}
    for r in open(QUEUE_CV).read().splitlines():
        m = re.match(r"(\d+) dinov2_vits14_(scaffold|fedavg)_f(\d) (.*)$", r)
        if m:
            cv[(m.group(2), int(m.group(3)))] = (m.group(1), m.group(4))
    assert len(cv) == 10, sorted(cv)
    rows = []
    for s in SEEDS:
        for k in range(5):
            for strat in ("scaffold", "fedavg"):
                mem, cmd = cv[(strat, k)]
                old = f"--seed 42 --split-file training/cv/fold{k}.csv --name cv_f{k}_{strat}_lr5e-5_seed42"
                assert cmd.endswith(old) and cmd.count("--seed") == 1 and cmd.count("--name") == 1, cmd
                new = (f"--seed {s} --split-file training/cv/fold{k}.csv "
                         f"--name cvseed_f{k}_{strat}_lr5e-5_seed{s}")
                rows.append(f"{mem} dinov2_vits14_{strat}_f{k}_seed{s} {cmd[:-len(old)]}{new}")
    with open(os.path.join(HERE, "queue.txt"), "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"wrote {len(rows)} lines to queue.txt")


if __name__ == "__main__":
    main()
