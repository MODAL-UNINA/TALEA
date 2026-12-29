#!/usr/bin/env python3
"""Writes queue.txt for seeds 1 and 2 of the centralised training on the folds.

    python training/cv_seed_centralised/make_queue.py

Starts from the centralised lines of the three networks in the CV queue and changes only --seed and --name.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE_CV = os.path.join(os.path.dirname(HERE), "cv_runs", "queue.txt")
SEEDS = [1, 2]
NETWORKS = {"vgg16_eca": "sgd_lr1e-4", "convnext_tiny": "adamw_lr1e-4", "dinov2_vits14": "adamw_lr1e-5"}  # launch order


def main():
    cv = {}
    for r in open(QUEUE_CV).read().splitlines():
        m = re.match(r"(\d+) (dinov2_vits14|convnext_tiny|vgg16_eca)_central_f(\d) (.*)$", r)
        if m:
            cv[(m.group(2), int(m.group(3)))] = (m.group(1), m.group(4))
    assert len(cv) == 15, sorted(cv)
    rows = []
    for s in SEEDS:
        for k in range(5):
            for arch, recipe in NETWORKS.items():
                mem, cmd = cv[(arch, k)]
                old = f"--seed 42 --split-file training/cv/fold{k}.csv --name cv_f{k}_central_{recipe}_seed42"
                assert cmd.endswith(old) and cmd.count("--seed") == 1 and cmd.count("--name") == 1, cmd
                assert cmd.startswith("python training/train_central.py ") and f"--arch {arch} " in cmd, cmd
                new = (f"--seed {s} --split-file training/cv/fold{k}.csv "
                         f"--name cvseed_f{k}_central_{recipe}_seed{s}")
                rows.append(f"{mem} {arch}_central_f{k}_seed{s} {cmd[:-len(old)]}{new}")
    with open(os.path.join(HERE, "queue.txt"), "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"wrote {len(rows)} lines to queue.txt")


if __name__ == "__main__":
    main()
