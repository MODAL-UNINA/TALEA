#!/usr/bin/env python3
"""Writes queue.txt for the run without class weights on the folds.

    python training/loss_weights/make_queue.py

Starts from the DINOv2 SCAFFOLD lines of the CV queue and changes only --name, adding --class-weights none.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE_CV = os.path.join(os.path.dirname(HERE), "cv_runs", "queue.txt")


def main():
    rows = []
    for r in open(QUEUE_CV).read().splitlines():
        m = re.match(r"(\d+) dinov2_vits14_scaffold_f(\d) (.*)$", r)
        if not m:
            continue
        mem, k, cmd = m.group(1), int(m.group(2)), m.group(3)
        old = f"--name cv_f{k}_scaffold_lr5e-5_seed42"
        assert cmd.endswith(old) and cmd.count("--name") == 1 and "--class-weights" not in cmd, cmd
        new = f"--class-weights none --name ablpesi_f{k}_scaffold_lr5e-5_seed42_none"
        rows.append((k, f"{mem} dinov2_vits14_scaffold_f{k}_none {cmd[:-len(old)]}{new}"))
    assert sorted(k for k, _ in rows) == list(range(5)), rows
    with open(os.path.join(HERE, "queue.txt"), "w") as f:
        f.write("\n".join(r for _, r in sorted(rows)) + "\n")
    print(f"wrote {len(rows)} lines to queue.txt")


if __name__ == "__main__":
    main()
