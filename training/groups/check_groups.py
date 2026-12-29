#!/usr/bin/env python3
"""Checks by group.

    python training/groups/check_groups.py             # real computation, CPU only
    python training/groups/check_groups.py --verify  # runs found and known counts, no test
    python training/groups/check_groups.py --dry-run     # self-test of the test on known cases

Writes SUMMARY.md, comparisons.csv, class_groups.csv, brown_spot.csv and
recall_groups.csv in this folder.
"""
import glob
import itertools
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
ASSIGNMENT = os.path.join(TRAINING, "cv", "assignment.csv")
DECISIONS_VLM = os.path.join(TRAINING, "second_opinion", "fold_fusion", "decisions.csv")
CLASSES = ["healthy", "brown_rot", "leaf_curl", "scab", "sharka", "psa", "brown_spot"]
RARE = ["sharka", "psa", "brown_spot"]
ARCH = {"D": "dinov2_vits14", "C": "convnext_tiny", "V": "vgg16_eca"}
NAMES = {"D": "DINOv2", "C": "ConvNeXt-Tiny", "V": "VGG16-ECA"}
SEEDS = [42, 1, 2]
N_PERM, B, SEED = 200_000, 10_000, 0


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    queue = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * queue)


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def test_groups(group, ok_a, ok_b):
    """Sign-flip permutation of the per-group differences; returns a dictionary of results."""
    d = ok_a.astype(int) - ok_b.astype(int)
    df = pd.DataFrame({"g": group, "d": d, "disc": d != 0})
    per_g = df.groupby("g").agg(d=("d", "sum"), disc=("disc", "sum"))
    dg = per_g.d.to_numpy()
    nz = dg[dg != 0]
    T, m = int(dg.sum()), len(nz)
    if m == 0:
        p, method = 1.0, "exact"
    elif m <= 20:
        marks = np.array(list(itertools.product((-1, 1), repeat=m)), dtype=np.int8)
        Ts = marks @ nz
        p, method = float((np.abs(Ts) >= abs(T)).mean()), "exact"
    else:
        rng = np.random.default_rng(SEED)
        cont = 0
        for i in range(0, N_PERM, 20_000):
            marks = rng.choice(np.array([-1, 1], dtype=np.int8), size=(min(20_000, N_PERM - i), m))
            cont += int((np.abs(marks @ nz) >= abs(T)).sum())
        p, method = (cont + 1) / (N_PERM + 1), f"{N_PERM} permutazioni"
    b, c = int((d > 0).sum()), int((d < 0).sum())
    ga, gb = int((dg > 0).sum()), int((dg < 0).sum())
    return {"n": len(d), "groups_subset": int(per_g.shape[0]), "only_a": b, "only_b": c,
            "p_mcnemar_images": mcnemar(b, c), "groups_discordant": int((per_g.disc > 0).sum()),
            "groups_a_favour_a": ga, "groups_a_favour_b": gb,
            "groups_tied_with_discordances": int(((dg == 0) & (per_g.disc.to_numpy() > 0)).sum()),
            "max_discordant_in_one_group": int(per_g.disc.max()) if len(per_g) else 0,
            "p_groups": p, "method": method, "p_sign_groups": mcnemar(ga, gb)}


def folder(arch, strat, k, seed):
    name = "cv" if seed == 42 else "cvseed"
    found = [d for d in sorted(glob.glob(os.path.join(TRAINING, "runs", f"*_{arch}_{name}_f{k}_{strat}_lr*_seed{seed}")))
               if os.path.exists(os.path.join(d, "eval_test", "predictions.csv"))]
    assert len(found) == 1, (arch, strat, k, seed, found)
    return found[0]


def predictions(A, arch, strat, seed):
    parts = [pd.read_csv(os.path.join(folder(arch, strat, k, seed), "eval_test", "predictions.csv"),
                         usecols=["sha256", "label", "pred"]) for k in range(5)]
    P = pd.concat(parts)
    assert P.sha256.is_unique and set(P.sha256) == set(A.sha256), (arch, strat, seed)
    P = P.set_index("sha256").loc[A.sha256]
    assert (P.label.to_numpy() == A.label.to_numpy()).all()
    return P.pred.to_numpy()


def dry_run():
    group = None
    for b, c in [(18, 8), (9, 0), (37, 2), (5, 5), (0, 3), (13, 13)]:
        n = b + c + 10
        ok_a = np.array([1] * b + [0] * c + [1] * 10, bool)
        ok_b = np.array([0] * b + [1] * c + [1] * 10, bool)
        group = np.arange(n)
        r = test_groups(group, ok_a, ok_b)
        assert abs(r["p_groups"] - mcnemar(b, c)) < (1e-9 if r["method"] == "exact" else 0.01), (b, c, r)
    ok_a = np.array([1] * 9 + [1] * 5, bool)
    ok_b = np.array([0] * 9 + [1] * 5, bool)
    r = test_groups(np.array([0] * 9 + list(range(1, 6))), ok_a, ok_b)
    assert r["p_groups"] == 1.0 and r["p_mcnemar_images"] < 0.01, r
    print("self-test passed: singletons = exact McNemar; everything in one group -> p = 1")


def main():
    if "--dry-run" in sys.argv:
        dry_run()
        return
    A = pd.read_csv(ASSIGNMENT)
    y = A.label.to_numpy()
    rare = np.isin(y, RARE)
    V = pd.read_csv(DECISIONS_VLM).set_index("sha256")
    Vt = V[V.split_saw == "train"]
    assert len(Vt) == 2297
    gv = A.set_index("sha256").loc[Vt.index]
    assert (gv.label.to_numpy() == Vt.label.to_numpy()).all()

    P = {}
    for s in ARCH:
        for seed in SEEDS:
            for strat in ("scaffold", "fedavg"):
                P[(s, strat, seed)] = predictions(A, ARCH[s], strat, seed)
    ok = {k: v == y for k, v in P.items()}
    yv, rv = Vt.label.to_numpy(), np.isin(Vt.label.to_numpy(), RARE)
    okv = {c: Vt[c].to_numpy() == yv for c in ("DIN", "F_VLM", "E3", "E3+VLM")}

    b42 = (int((ok[("D", "scaffold", 42)] & ~ok[("D", "fedavg", 42)])[rare].sum()),
           int((~ok[("D", "scaffold", 42)] & ok[("D", "fedavg", 42)])[rare].sum()))
    q4 = (int((okv["E3+VLM"] & ~okv["E3"])[rv].sum()), int((~okv["E3+VLM"] & okv["E3"])[rv].sum()))
    print("A2-D42 by image:", b42, " B-Q4 by image:", q4)
    assert b42 == (18, 8) and q4 == (9, 0)
    if "--verify" in sys.argv:
        print("check passed: runs found, images and known counts match")
        return

    rows = []
    for s in ARCH:
        for seed in SEEDS:
            r = test_groups(A.split_group.to_numpy()[rare], ok[(s, "scaffold", seed)][rare], ok[(s, "fedavg", seed)][rare])
            rows.append({"abbr": f"A2-{s}{seed}", "comparison": f"{NAMES[s]} SCAFFOLD − FedAvg, seed {seed}",
                          "images": "rare (249)", **r})
    gvg = gv.split_group.to_numpy()
    for abbr, a, b_, m, name in (("B-Q1", "F_VLM", "DIN", None, "DINOv2 + VLM − DINOv2"),
                                  ("B-Q3", "E3+VLM", "E3", None, "E3 + VLM − E3"),
                                  ("B-Q4", "E3+VLM", "E3", rv, "E3 + VLM − E3")):
        sel = np.ones(len(yv), bool) if m is None else m
        r = test_groups(gvg[sel], okv[a][sel], okv[b_][sel])
        rows.append({"abbr": abbr, "comparison": name, "images": "rare (202)" if m is not None else "all (2297)", **r})
    T = pd.DataFrame(rows)

    def outcome(r):
        if r.abbr == "A2-D42":
            return "reported only (main outcome stays «partial»)"
        if r.p_mcnemar_images >= 0.05:
            return "not assessed (p per image ≥ 0.05)"
        same_direction = r.only_a > r.only_b
        return "holds across groups" if r.p_groups < 0.05 and same_direction else "does not hold across groups"
    T["outcome"] = [outcome(r) for r in T.itertuples()]
    T.to_csv(os.path.join(HERE, "comparisons.csv"), index=False)

    gc = []
    for c in CLASSES:
        gc.append({"class_name": c, "images_3161": int((A.label == c).sum()),
                   "groups_3161": int(A[A.label == c].split_group.nunique()),
                   "images_2297": int((gv.label == c).sum()), "groups_2297": int(gv[gv.label == c].split_group.nunique())})
    GC = pd.DataFrame(gc)
    GC.to_csv(os.path.join(HERE, "class_groups.csv"), index=False)

    mb = A.label.to_numpy() == "brown_spot"
    MB = A.loc[mb, ["split_group", "fl_client", "client"]].assign(
        scaffold=ok[("D", "scaffold", 42)][mb].astype(int), fedavg=ok[("D", "fedavg", 42)][mb].astype(int))
    MBg = MB.groupby(["split_group", "fl_client", "client"]).agg(
        images=("scaffold", "size"), scaffold=("scaffold", "sum"), fedavg=("fedavg", "sum")).reset_index()
    MBg.to_csv(os.path.join(HERE, "brown_spot.csv"), index=False)

    rng = np.random.default_rng(SEED)
    rec = []
    for c in CLASSES:
        sel = A.label.to_numpy() == c
        g = A.split_group.to_numpy()[sel]
        cod, gi = np.unique(g, return_inverse=True)
        n_g = np.bincount(gi)
        W = rng.multinomial(len(cod), np.full(len(cod), 1 / len(cod)), size=B)
        for strat in ("scaffold", "fedavg"):
            k_g = np.bincount(gi, weights=ok[("D", strat, 42)][sel].astype(float))
            boot = (W @ k_g) / (W @ n_g)
            k, n = int(k_g.sum()), int(n_g.sum())
            wl, wh = wilson(k, n)
            bl, bh = np.percentile(boot, [2.5, 97.5])
            rec.append({"class_name": c, "config": f"DINOv2 {strat}", "n": n, "groups": len(cod), "correct": k,
                        "recall": k / n, "wilson_lo": wl, "wilson_hi": wh, "groups_lo": bl, "groups_hi": bh})
    R = pd.DataFrame(rec)
    R.to_csv(os.path.join(HERE, "recall_groups.csv"), index=False)

    pd.set_option("display.width", 250)
    md = ["# Checks by group: summary\n", " Generated by `check_groups.py`.\n",
          "## Comparisons\n", "```",
          T[["abbr", "images", "only_a", "only_b", "p_mcnemar_images", "groups_discordant", "groups_a_favour_a",
             "groups_a_favour_b", "groups_tied_with_discordances", "max_discordant_in_one_group", "p_groups", "method",
             "p_sign_groups", "outcome"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"), "```\n",
          "## Images and groups per class\n", "```", GC.to_string(index=False), "```\n",
          "## Brown spot: groups (DINOv2 seed 42, correct per group)\n", "```", MBg.to_string(index=False), "```\n",
          "## Per-class recall, DINOv2 seed 42: Wilson (images) and group bootstrap\n", "```",
          R.to_string(index=False, float_format=lambda v: f"{v:.3f}"), "```\n"]
    open(os.path.join(HERE, "SUMMARY.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
