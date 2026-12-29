#!/usr/bin/env python3
"""Control with a second CNN in the fusion.

Question: does the gain of the second opinion come from the VLM or from combining any two models?

    # code test: the probability rows of the second CNNs are shuffled, the real results are not shown
    python3 training/second_opinion/cnn_control/cnn_control.py --dry-run
    # real numbers, only once
    python3 training/second_opinion/cnn_control/cnn_control.py

CPU only. Reads the saved predictions of the runs and the VLM scores; does not write to the run folders.
The fusion rule and the choice of a are those of fusion_all.py (fuse_all and evaluate).
"""
import argparse
import glob
import hashlib
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)            # training/second_opinion
TRAINING = os.path.dirname(SO)
RUNS = os.path.join(TRAINING, "runs")
sys.path.insert(0, SO)
from common import load_predictions, run_info  # noqa: E402
from conformal import possible_matrix, prob_matrix  # noqa: E402
from fuse_eval import attach_vlm  # noqa: E402
from fusion_all import A_GRID, mcnemar_exact  # noqa: E402

TAG = "Qwen2.5-VL-7B-Instruct_prompt-v2"
SEEDS = [42, 1, 2]
DINO = {42: 132, 1: 134, 2: 159}      # first model
CNX = {42: 131, 1: 130, 2: 166}       # ConvNeXt-Tiny + SCAFFOLD, same seed (main control)
VGG = {42: 174, 1: 175, 2: 182}       # VGG16-ECA + SCAFFOLD, same seed
DIN2 = {42: 134, 1: 159, 2: 132}      # DINOv2 + SCAFFOLD, another seed
B, BOOT_SEED = 10_000, 0
SYSTEMS = ["DINOv2 alone", "F_VLM", "F_CNX", "F_VGG", "F_DIN", "E3", "F_CNX+VLM"]
# numbers already known that the script must reproduce (code checks)
KNOWN_DINO = {42: 28, 1: 30, 2: 27}
KNOWN_VLM = {42: (0.75, 19), 1: (0.65, 15), 2: (0.75, 19)}
KNOWN_ACC_VLM = (0.960, 0.945, 0.974)


def run_dir(n):
    g = glob.glob(os.path.join(RUNS, f"{n:03d}_*"))
    assert len(g) == 1, (n, g)
    return g[0]


def merge(P1, P2, H, a):
    """As fuse_all of fusion_all.py: p proportional to P1^a * P2^(1-a) over the classes possible for the host."""
    eps = 1e-6
    p1 = np.where(H, P1 + eps, 0.0)
    p1 /= p1.sum(1, keepdims=True)
    p2 = np.where(H, P2 + eps, 0.0)
    p2 /= p2.sum(1, keepdims=True)
    f = np.where(H, p1 ** a * p2 ** (1 - a), 0.0)
    return f / f.sum(1, keepdims=True)


def geometric_mean(Ps, H):
    eps = 1e-6
    logs = 0.0
    for P in Ps:
        p = np.where(H, P + eps, 0.0)
        p /= p.sum(1, keepdims=True)
        logs = logs + np.log(np.where(H, p, 1.0))
    f = np.where(H, np.exp(logs / len(Ps)), 0.0)
    return f / f.sum(1, keepdims=True)


def choose(P1, P2, H, y):
    """a on the grid with maximum accuracy on the field validation set; on a tie the higher a (as in evaluate)."""
    rows = [(float(a), float((merge(P1, P2, H, a).argmax(1) == y).mean())) for a in A_GRID]
    return max(rows, key=lambda r: (round(r[1], 9), r[0]))[0]


def weights(y, present):
    """As intervals.py: how many times each image enters each resample stratified by class."""
    rng = np.random.default_rng(BOOT_SEED)
    W = np.zeros((B, len(y)), dtype=np.int32)
    for c in present:
        ix = np.flatnonzero(y == c)
        W[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=B)
    return W


def metrics(W, p, y, present):
    """As intervals.py. A row of W of all ones gives the observed value."""
    n_true = np.stack([W[:, y == c].sum(1) for c in present], 1).astype(float)
    tp = np.stack([W[:, (y == c) & (p == c)].sum(1) for c in present], 1).astype(float)
    n_pred = np.stack([W[:, p == c].sum(1) for c in present], 1).astype(float)
    rec = tp / n_true
    f1 = np.where(n_pred + n_true > 0, 2 * tp / np.maximum(n_pred + n_true, 1), 0)
    return dict(acc=(W * (p == y)).sum(1) / W.sum(1), bacc=rec.mean(1), f1=f1.mean(1),
                healthy_wrong=(W * ((y == 0) & (p != 0))).sum(1).astype(float))


def mcnemar(ok_rif, ok_new):
    b, c = int((~ok_rif & ok_new).sum()), int((ok_rif & ~ok_new).sum())
    return b, c, mcnemar_exact(b, c)


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="shuffles the rows of the second CNNs and writes to a "
                    "temporary folder: tests the code without showing the real results")
    args = ap.parse_args()
    out = tempfile.mkdtemp(prefix="check_cnn_dry_run_") if args.dry_run else HERE
    rng_dry_run = np.random.default_rng(123)

    root, _, classes = run_info(run_dir(DINO[42]))
    for n in list(DINO.values()) + list(CNX.values()) + list(VGG.values()):
        assert run_info(run_dir(n))[2] == classes, n
    v1 = pd.read_csv(glob.glob(os.path.join(RUNS, "old_9client", "017_*", "eval_test", "predictions.csv"))[0],
                     usecols=["sha256", "label"])
    y = v1.label.map(classes.index).to_numpy()
    present = [c for c in range(len(classes)) if (y == c).any()]
    scores = pd.read_csv(os.path.join(run_dir(DINO[42]), "second_opinion", TAG, "vlm_scores.csv"))
    vcols = ["p_vlm_" + c for c in classes]

    def second(n, split, sha):
        d = pd.read_csv(os.path.join(run_dir(n), f"eval_{split}", "predictions.csv")).drop_duplicates("sha256")
        d = d.set_index("sha256")
        assert set(sha) <= set(d.index), (n, split)
        P = prob_matrix(d.loc[list(sha)], classes)
        return P[rng_dry_run.permutation(len(P))] if args.dry_run else P

    pred, choices, rows = {}, {}, []
    for s in SEEDS:
        val = load_predictions(run_dir(DINO[s]), "val", root)
        val = attach_vlm(val[val.background == "field"].reset_index(drop=True), scores)
        test = attach_vlm(load_predictions(run_dir(DINO[s]), "test", root), scores).drop_duplicates("sha256")
        test = test.set_index("sha256", drop=False).loc[list(v1.sha256)]
        assert (test.label.to_numpy() == v1.label.to_numpy()).all()
        yv = val.label.map(classes.index).to_numpy()
        Hv, Ht = possible_matrix(val, classes), possible_matrix(test, classes)
        P1v, P1t = prob_matrix(val, classes), prob_matrix(test, classes)
        Vv, Vt = val[vcols].fillna(0).to_numpy(float), test[vcols].fillna(0).to_numpy(float)
        sec = {k: (second(m[s], "val", val.sha256), second(m[s], "test", v1.sha256))
               for k, m in (("F_CNX", CNX), ("F_VGG", VGG), ("F_DIN", DIN2))}
        sec["F_VLM"] = (Vv, Vt)

        p, a = {"DINOv2 alone": P1t.argmax(1)}, {}
        for k, (Sv, St) in sec.items():
            a[k] = choose(P1v, Sv, Hv, yv)
            p[k] = merge(P1t, St, Ht, a[k]).argmax(1)
        p["E3"] = geometric_mean([P1t, sec["F_CNX"][1], sec["F_VGG"][1]], Ht).argmax(1)
        Fv = merge(P1v, sec["F_CNX"][0], Hv, a["F_CNX"])
        Ft = merge(P1t, sec["F_CNX"][1], Ht, a["F_CNX"])
        a["F_CNX+VLM"] = choose(Fv, Vv, Hv, yv)          # here the weight is b: how much F_CNX counts against the VLM
        p["F_CNX+VLM"] = merge(Ft, Vt, Ht, a["F_CNX+VLM"]).argmax(1)
        pred[s], choices[s] = p, dict(a, n_val_field=len(val))

        ok0 = p["DINOv2 alone"] == y
        for k in SYSTEMS:
            ok = p[k] == y
            b, c, pm = mcnemar(ok0, ok)
            rows.append(dict(seed=s, system=k, weight=a.get(k), errors=int((~ok).sum()), correct=b, spoiled=c,
                              p_mcnemar_vs_dino=pm))

    # ---- code checks on the numbers already known (DINOv2 and VLM are never shuffled)
    R = pd.DataFrame(rows)
    err = {(r.seed, r.system): r.errors for r in R.itertuples()}
    for s in SEEDS:
        assert err[(s, "DINOv2 alone")] == KNOWN_DINO[s], ("DINOv2 alone", s, err[(s, "DINOv2 alone")])
        assert (choices[s]["F_VLM"], err[(s, "F_VLM")]) == KNOWN_VLM[s], ("F_VLM", s, choices[s]["F_VLM"], err[(s, "F_VLM")])
    W = weights(y, present)
    one = np.ones((1, len(y)), dtype=np.int32)
    boot = {k: {m: np.mean([metrics(W, pred[s][k], y, present)[m] for s in SEEDS], 0)
                for m in ("acc", "bacc", "f1", "healthy_wrong")} for k in SYSTEMS}
    oss = {k: {m: float(np.mean([metrics(one, pred[s][k], y, present)[m][0] for s in SEEDS]))
               for m in ("acc", "bacc", "f1", "healthy_wrong")} for k in SYSTEMS}
    ic = {k: {m: np.percentile(boot[k][m], [2.5, 97.5]) for m in boot[k]} for k in SYSTEMS}
    known = (round(oss["F_VLM"]["acc"], 3), round(ic["F_VLM"]["acc"][0], 3), round(ic["F_VLM"]["acc"][1], 3))
    assert known == KNOWN_ACC_VLM, ("F_VLM accuracy", known)
    print("code checks passed: DINOv2 28/30/27, F_VLM 19/15/19 with a 0,75/0,65/0,75, "
          "F_VLM accuracy 0,960 [0,945, 0,974]")

    # ---- protocol questions
    def comparison(k_new, k_rif):
        out_ = []
        for s in SEEDS:
            b, c, pm = mcnemar(pred[s][k_rif] == y, pred[s][k_new] == y)
            out_.append(dict(comparison=f"{k_new} against {k_rif}", seed=s, errors_rif=err[(s, k_rif)],
                             errors_new=err[(s, k_new)], best_new=b, best_rif=c, p_mcnemar=pm))
        return out_

    def satisfied(rows_):
        return all(r["errors_new"] < r["errors_rif"] and r["p_mcnemar"] < 0.05 for r in rows_)

    d1, d2, d3 = comparison("F_CNX", "DINOv2 alone"), comparison("F_VLM", "F_CNX"), comparison("F_CNX+VLM", "F_CNX")
    D1, D3 = satisfied(d1), satisfied(d3)
    diff = {}
    for m in ("acc", "bacc"):
        d = boot["F_VLM"][m] - boot["F_CNX"][m]
        lo, hi = np.percentile(d, [2.5, 97.5])
        diff[m] = (oss["F_VLM"][m] - oss["F_CNX"][m], float(lo), float(hi))
    lo, hi = diff["acc"][1], diff["acc"][2]
    if lo > 0:
        outcome = "PASSED"
    elif hi < 0:
        outcome = "NOT PASSED"
    elif D3:
        outcome = "PARTLY PASSED"
    elif D1:
        outcome = "NOT PASSED"
    else:
        outcome = "UNDECIDED"

    # ---- tables
    means = pd.DataFrame([dict(system=k, errors_mean=np.mean([err[(s, k)] for s in SEEDS]),
                               **{m: oss[k][m] for m in oss[k]},
                               **{f"{m}_ic_lo": ic[k][m][0] for m in ("acc", "bacc")},
                               **{f"{m}_ic_hi": ic[k][m][1] for m in ("acc", "bacc")}) for k in SYSTEMS])
    rc = pd.DataFrame([dict(system=k, **{classes[c]: float(np.mean(
        [((pred[s][k] == c) & (y == c)).sum() / (y == c).sum() for s in SEEDS])) for c in present}) for k in SYSTEMS])
    C = pd.DataFrame(d1 + d2 + d3)
    dec = pd.concat([pd.DataFrame(dict(sha256=v1.sha256, seed=s, label=v1.label,
                                       **{k: [classes[i] for i in pred[s][k]] for k in SYSTEMS})) for s in SEEDS])
    R.round(5).to_csv(os.path.join(out, "systems_per_seed.csv"), index=False)
    means.round(4).to_csv(os.path.join(out, "systems_mean.csv"), index=False)
    rc.round(3).to_csv(os.path.join(out, "recall_classes.csv"), index=False)
    C.round(5).to_csv(os.path.join(out, "comparisons.csv"), index=False)
    dec.to_csv(os.path.join(out, "decisions.csv"), index=False)

    tab_seed = R.pivot(index="system", columns="seed", values="errors").loc[SYSTEMS][SEEDS]
    tab_weight = R.pivot(index="system", columns="seed", values="weight").loc[SYSTEMS][SEEDS]
    tab_cr = R.assign(s=[f"+{r.correct}/-{r.spoiled} p={r.p_mcnemar_vs_dino:.3g}" for r in R.itertuples()]).pivot(
        index="system", columns="seed", values="s").loc[SYSTEMS][SEEDS]
    fm = lambda k, m: f"{oss[k][m]:.3f} [{ic[k][m][0]:.3f}, {ic[k][m][1]:.3f}]"  # noqa: E731
    tab_m = pd.DataFrame({"accuracy": [fm(k, "acc") for k in SYSTEMS], "balanced": [fm(k, "bacc") for k in SYSTEMS],
                          "macro-F1": [f"{oss[k]['f1']:.3f}" for k in SYSTEMS],
                          "healthy misclassified": [f"{oss[k]['healthy_wrong']:.1f}" for k in SYSTEMS]}, index=SYSTEMS)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    yes = lambda v: "satisfied" if v else "not satisfied"  # noqa: E731
    text = [
        f"# Control with a second CNN in the fusion{' (DRY RUN: second CNNs shuffled)' if args.dry_run else ''}", "",
        f"Computed on {time.strftime('%d/%m/%Y %H:%M')}.",
        f"Test v1, {len(y)} images; weights chosen on the field validation set ({choices[42]['n_val_field']} images). Without TTA.",
        "Code checks passed (DINOv2 28/30/27, F_VLM 19/15/19, F_VLM accuracy 0,960 [0,945, 0,974]).", "",
        f"## Outcome: {outcome}", "",
        f"- D1 (F_CNX reduces the DINOv2 errors with p < 0,05 in all 3 seeds): {yes(D1)}.",
        f"- D2 (F_VLM − F_CNX, mean accuracy over the 3 seeds): {diff['acc'][0]:+.4f} [{diff['acc'][1]:+.4f}, "
        f"{diff['acc'][2]:+.4f}]; balanced accuracy {diff['bacc'][0]:+.4f} [{diff['bacc'][1]:+.4f}, {diff['bacc'][2]:+.4f}].",
        f"- D3 (F_CNX+VLM reduces the F_CNX errors with p < 0,05 in all 3 seeds): {yes(D3)}.", "",
        "## Errors on test v1, per seed", "", "```", tab_seed.to_string(), "```", "",
        "## Weight chosen on the field validation set (a = weight of DINOv2; for F_CNX+VLM, weight of F_CNX)", "", "```",
        tab_weight.to_string(), "```", "",
        "## Compared with DINOv2 alone: corrected / spoiled, exact McNemar", "", "```", tab_cr.to_string(), "```", "",
        "## Mean over the 3 seeds (value [95% bootstrap CI])", "", "```", tab_m.to_string(), "```", "",
        "## Recall per class, mean over the 3 seeds", "", "```", rc.set_index("system").round(2).to_string(), "```", "",
        "## Protocol comparisons, per seed", "", "```", C.round(4).to_string(index=False), "```", "",
        "F_VGG, F_DIN and E3 are descriptive and do not enter the outcome."]
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(text) + "\n")
    print("\n".join(text))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
