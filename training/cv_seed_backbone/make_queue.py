#!/usr/bin/env python3
"""Writes queue.txt for seeds 1 and 2 on the folds of ConvNeXt-Tiny and VGG16-ECA.

    python training/cv_seed_backbone/make_queue.py

Starts from the SCAFFOLD and FedAvg lines of the two networks in the CV queue and changes only --seed and --name.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE_CV = os.path.join(os.path.dirname(HERE), "cv_runs", "queue.txt")
SEEDS = [1, 2]
NETWORKS = {"convnext_tiny": "3e-4", "vgg16_eca": "1e-3"}


def main():
    cv = {}
    for r in open(QUEUE_CV).read().splitlines():
        m = re.match(r"(\d+) (convnext_tiny|vgg16_eca)_(scaffold|fedavg)_f(\d) (.*)$", r)
        if m:
            cv[(m.group(2), m.group(3), int(m.group(4)))] = (m.group(1), m.group(5))
    assert len(cv) == 20, sorted(cv)
    rows = []
    for s in SEEDS:
        for k in range(5):
            for arch, lr in NETWORKS.items():
                for strat in ("scaffold", "fedavg"):
                    mem, cmd = cv[(arch, strat, k)]
                    old = (f"--seed 42 --split-file training/cv/fold{k}.csv "
                               f"--name cv_f{k}_{strat}_lr{lr}_seed42")
                    assert cmd.endswith(old) and cmd.count("--seed") == 1 and cmd.count("--name") == 1, cmd
                    assert f"--arch {arch} " in cmd and f"--lr {lr} " in cmd and f"--strategy {strat} " in cmd, cmd
                    new = (f"--seed {s} --split-file training/cv/fold{k}.csv "
                             f"--name cvseed_f{k}_{strat}_lr{lr}_seed{s}")
                    rows.append(f"{mem} {arch}_{strat}_f{k}_seed{s} {cmd[:-len(old)]}{new}")
    with open(os.path.join(HERE, "queue.txt"), "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"wrote {len(rows)} lines to queue.txt")


if __name__ == "__main__":
    main()
