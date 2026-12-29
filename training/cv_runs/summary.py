#!/usr/bin/env python3
"""Summary of the 5-fold cross-validation.

    python training/cv_runs/summary.py          # CPU only, reads the predictions saved by the runs
    python training/cv_runs/summary.py --dry-run  # dry run of the code on synthetic predictions

Pools the predictions on the 5 test sets (each image has one prediction per
configuration) and computes: metrics with a group bootstrap interval stratified by class, per-class recall with
Wilson, mean and standard deviation over the folds, paired differences and exact McNemar on the rare classes.
Writes SUMMARY.md, metrics.csv, recall_classes.csv, differences.csv and per_fold.csv in training/cv/.
"""
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
CV = os.path.join(TRAINING, "cv")
B, SEED, N_FOLD = 10_000, 0, 5
CLASSES = ["healthy", "brown_rot", "leaf_curl", "scab", "sharka", "psa", "brown_spot"]
RARE = ["sharka", "psa", "brown_spot"]
K = len(CLASSES)
NAMES = {"dinov2_vits14": "DINOv2", "convnext_tiny": "ConvNeXt", "vgg16_eca": "VGG16-ECA"}
MB = {"dinov2_vits14": 88, "convnext_tiny": 111, "vgg16_eca": 528}
STRAT = {"scaffold": "SCAFFOLD", "fedavg": "FedAvg", "central": "centralised"}
MAIN = ("DINOv2 SCAFFOLD", "DINOv2 FedAvg")
COMPARISONS = [MAIN, ("ConvNeXt SCAFFOLD", "ConvNeXt FedAvg"), ("VGG16-ECA SCAFFOLD", "VGG16-ECA FedAvg"),
             ("DINOv2 SCAFFOLD", "DINOv2 centralised"), ("ConvNeXt SCAFFOLD", "ConvNeXt centralised"),
             ("VGG16-ECA SCAFFOLD", "VGG16-ECA centralised"),
             ("DINOv2 SCAFFOLD", "ConvNeXt SCAFFOLD"), ("DINOv2 SCAFFOLD", "VGG16-ECA SCAFFOLD")]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    """Exact two-sided p: b and c are the discordant pairs in the two directions."""
    n = b + c
    if n == 0:
        return 1.0
    queue = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * queue)


def read_run():
    """One row per run: configuration, fold, best round, predictions file."""
    rows = []
    for d in sorted(glob.glob(os.path.join(TRAINING, "runs", "*_cv_f*"))):
        cfg_p, pred_p = os.path.join(d, "config.json"), os.path.join(d, "eval_test", "predictions.csv")
        if not (os.path.exists(cfg_p) and os.path.exists(pred_p)):
            continue
        cfg = json.load(open(cfg_p))
        m = re.search(r"fold(\d)\.csv$", cfg.get("split_file") or "")
        if not m:
            continue
        strat = (cfg.get("fl") or {}).get("strategy") or "central"
        h = pd.read_csv(os.path.join(d, "history.csv"))
        best = h.loc[h.val_loss.idxmin()]
        trips = 2 if strat == "scaffold" else 1
        rows.append({"run": os.path.basename(d)[:3], "config": f"{NAMES[cfg['arch']]} {STRAT[strat]}",
                      "arch": cfg["arch"], "strategy": strat, "fold": int(m.group(1)),
                      "best": int(best.epoch), "done": len(h), "val_loss": float(best.val_loss),
                      "traffic_gb": None if strat == "central" else MB[cfg["arch"]] * trips * int(best.epoch) / 1000,
                      "pred": pred_p})
    return pd.DataFrame(rows)


def metrics(y, p):
    rec = np.array([(p[y == c] == c).mean() if (y == c).any() else np.nan for c in range(K)])
    f1 = []
    for c in range(K):
        tp = ((p == c) & (y == c)).sum()
        den = (p == c).sum() + (y == c).sum()
        if (y == c).any():
            f1.append(2 * tp / den if den else 0.0)
    return {"acc": float((y == p).mean()), "bacc": float(np.nanmean(rec)), "f1": float(np.mean(f1)),
            "healthy_wrong": int(((y == 0) & (p != 0)).sum()), "recall": rec}


def weights_groups(group, y, rng):
    """B x G multiplicity of each group in the resamples: the groups are drawn with replacement within the
    stratum of their class (the most frequent class in the group)."""
    codes, g = np.unique(group, return_inverse=True)
    G = len(codes)
    layer = np.array([np.bincount(y[g == i], minlength=K).argmax() for i in range(G)])
    W = np.zeros((B, G), dtype=np.float32)
    for c in range(K):
        idx = np.flatnonzero(layer == c)
        if len(idx):
            W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=B)
    return g, G, W


def boot(g, G, W, y, p):
    """acc and bacc for each resample, from counts per group and class."""
    Ng, Cg = np.zeros((G, K), dtype=np.float32), np.zeros((G, K), dtype=np.float32)
    np.add.at(Ng, (g, y), 1)
    np.add.at(Cg, (g, y), (p == y).astype(np.float32))
    n, c = W @ Ng, W @ Cg
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.where(n > 0, c / n, np.nan)
    return c.sum(1) / n.sum(1), np.nanmean(rec, axis=1)


def ic(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def analyse(A, preds, out_md, name_subset):
    """A: assignment filtered on the image set (sha256, label, split_group). preds: {config: Series sha256 -> class}."""
    y = A.label.map(CLASSES.index).to_numpy()
    rng = np.random.default_rng(SEED)
    g, G, W = weights_groups(A.split_group.to_numpy(), y, rng)
    P = {k: v.loc[A.sha256].map(CLASSES.index).to_numpy() for k, v in preds.items()}
    Bt = {k: boot(g, G, W, y, p) for k, p in P.items()}
    met, rec = [], []
    for k, p in P.items():
        m = metrics(y, p)
        met.append({"subset": name_subset, "config": k, "n": len(y), "acc": m["acc"], "acc_lo": ic(Bt[k][0])[0],
                    "acc_hi": ic(Bt[k][0])[1], "bacc": m["bacc"], "bacc_lo": ic(Bt[k][1])[0], "bacc_hi": ic(Bt[k][1])[1],
                    "f1": m["f1"], "healthy_wrong": m["healthy_wrong"]})
        for c, name in enumerate(CLASSES):
            n_c, k_c = int((y == c).sum()), int(((y == c) & (p == c)).sum())
            lo, hi = wilson(k_c, n_c)
            rec.append({"subset": name_subset, "config": k, "class_name": name, "n": n_c, "correct": k_c,
                        "recall": k_c / n_c if n_c else np.nan, "lo": lo, "hi": hi})
    rare = np.isin(y, [CLASSES.index(c) for c in RARE])
    dif = []
    for a, b in COMPARISONS:
        if a not in P or b not in P:
            continue
        da, db = Bt[a][0] - Bt[b][0], Bt[a][1] - Bt[b][1]
        ok_a, ok_b = (P[a] == y)[rare], (P[b] == y)[rare]
        only_a, only_b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
        ma, mb = metrics(y, P[a]), metrics(y, P[b])
        dif.append({"subset": name_subset, "comparison": f"{a} − {b}", "d_acc": ma["acc"] - mb["acc"],
                    "d_acc_lo": ic(da)[0], "d_acc_hi": ic(da)[1], "d_bacc": ma["bacc"] - mb["bacc"],
                    "d_bacc_lo": ic(db)[0], "d_bacc_hi": ic(db)[1], "rare_n": int(rare.sum()),
                    "rare_only_first": only_a, "rare_only_second": only_b, "p_mcnemar_rare": mcnemar(only_a, only_b)})
    met, rec, dif = pd.DataFrame(met), pd.DataFrame(rec), pd.DataFrame(dif)

    f = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"  # noqa: E731
    t = pd.DataFrame({"n": met.n.tolist(), "accuracy": [f(*r) for r in met[["acc", "acc_lo", "acc_hi"]].to_numpy()],
                      "balanced acc.": [f(*r) for r in met[["bacc", "bacc_lo", "bacc_hi"]].to_numpy()],
                      "macro-F1": met.f1.round(3).tolist(), "healthy misclassified": met.healthy_wrong.tolist()},
                     index=met.config.tolist())
    out_md += [f"## {name_subset}\n", "Metrics on the pooled predictions, [95% group bootstrap CI]:\n",
               "```", t.to_string(), "```\n", "Per-class recall (correct/n):\n", "```"]
    r = rec.assign(v=[f"{a:.2f} ({int(k)}/{int(n)})" for a, k, n in rec[["recall", "correct", "n"]].to_numpy()])
    out_md += [r.pivot(index="config", columns="class_name", values="v").reindex(index=list(P), columns=CLASSES).to_string(),
               "```\n"]
    if len(dif):
        d = pd.DataFrame({"diff. accuracy": [f"{a:+.3f} [{b:+.3f}, {c:+.3f}]" for a, b, c in
                                                dif[["d_acc", "d_acc_lo", "d_acc_hi"]].to_numpy()],
                          "diff. balanced": [f"{a:+.3f} [{b:+.3f}, {c:+.3f}]" for a, b, c in
                                             dif[["d_bacc", "d_bacc_lo", "d_bacc_hi"]].to_numpy()],
                          "rare: first only / second only": [f"{a} / {b}" for a, b in
                                                                   dif[["rare_only_first", "rare_only_second"]].to_numpy()],
                          "p McNemar (rare)": dif.p_mcnemar_rare.map("{:.4f}".format).tolist()},
                         index=dif.comparison.tolist())
        out_md += ["Paired differences (first − second):\n", "```", d.to_string(), "```\n"]
    return met, rec, dif


def outcome_main(dif):
    r = dif[(dif.comparison == f"{MAIN[0]} − {MAIN[1]}")]
    if r.empty:
        return "Main question: **not yet assessable** (folds of DINOv2 SCAFFOLD or FedAvg are missing)."
    r = r.iloc[0]
    c1 = r.d_bacc_lo > 0
    c2 = r.p_mcnemar_rare < 0.05 and r.rare_only_first > r.rare_only_second
    outcome = "**confirmed**" if c1 and c2 else "**partial**" if c1 or c2 else "**not confirmed**"
    return (f"Main question (DINOv2, SCAFFOLD versus FedAvg, all images): {outcome}. "
            f"Balanced accuracy difference {r.d_bacc:+.3f} [{r.d_bacc_lo:+.3f}, {r.d_bacc_hi:+.3f}] "
            f"({'above' if c1 else 'not above'} zero); rare classes: {r.rare_only_first} correct only with SCAFFOLD, "
            f"{r.rare_only_second} only with FedAvg, McNemar p = {r.p_mcnemar_rare:.4f}.")


def main():
    A = pd.read_csv(os.path.join(CV, "assignment.csv"))
    if "--dry-run" in sys.argv:  # synthetic predictions: the first configuration makes fewer errors on the rare classes
        rng = np.random.default_rng(1)
        preds, y = {}, A.label.to_numpy()
        for name, err_rare in ((MAIN[0], 0.15), (MAIN[1], 0.45)):
            err = np.where(np.isin(y, RARE), err_rare, 0.05)
            preds[name] = pd.Series(np.where(rng.random(len(A)) < err, "healthy", y), index=A.sha256)
            preds[name][(preds[name] == "healthy") & (y == "healthy") & (rng.random(len(A)) < 0.05)] = "brown_rot"
        md = ["# DRY RUN with synthetic predictions\n"]
        _, _, d1 = analyse(A, preds, md, "All held-out images")
        analyse(A[A.test_quality], preds, md, "Test quality only")
        print("\n".join(md) + "\n" + outcome_main(d1))
        return
    runs = read_run()
    if runs.empty:
        sys.exit("no finished run")
    dup = runs.duplicated(["config", "fold"], keep=False)
    assert not dup.any(), f"repeated runs:\n{runs[dup]}"
    rows_fold, preds = [], {}
    for config, r in runs.groupby("config", sort=False):
        parts = []
        for x in r.itertuples():
            d = pd.read_csv(x.pred, usecols=["sha256", "label", "pred"])
            m = metrics(d.label.map(CLASSES.index).to_numpy(), d.pred.map(CLASSES.index).to_numpy())
            rows_fold.append({"config": config, "fold": x.fold, "run": x.run, "best": x.best, "done": x.done,
                               "val_loss": x.val_loss, "traffic_gb": x.traffic_gb, "n_test": len(d), "acc": m["acc"],
                               "bacc": m["bacc"], "f1": m["f1"], "healthy_wrong": m["healthy_wrong"],
                               **{f"recall_{c}": m["recall"][i] for i, c in enumerate(CLASSES)}})
            parts.append(d)
        if len(r) == N_FOLD:
            all_images = pd.concat(parts)
            assert not all_images.sha256.duplicated().any() and set(all_images.sha256) == set(A.sha256), config
            assert (all_images.set_index("sha256").label.loc[A.sha256].to_numpy() == A.label.to_numpy()).all(), config
            preds[config] = all_images.set_index("sha256").pred
    pf = pd.DataFrame(rows_fold)
    pf.to_csv(os.path.join(CV, "per_fold.csv"), index=False)
    md = [f"# 5-fold cross-validation: summary ({time.strftime('%d/%m/%Y %H:%M')})\n",
          "\n",
          f"Finished runs: {len(runs)} of 45. Complete configurations (5 folds): {len(preds)} of 9.\n"]
    agg = pf.groupby("config", sort=False).agg(fold=("fold", "count"), acc=("acc", "mean"), acc_std=("acc", "std"),
                                               bacc=("bacc", "mean"), bacc_std=("bacc", "std"),
                                               val_loss=("val_loss", "mean"), best=("best", "mean"),
                                               traffic_gb=("traffic_gb", "mean")).round(3)
    if preds:
        m1, r1, d1 = analyse(A, preds, md, "All held-out images")
        m2, r2, d2 = analyse(A[A.test_quality].reset_index(drop=True), preds, md, "Test quality only")
        pd.concat([m1, m2]).to_csv(os.path.join(CV, "metrics.csv"), index=False)
        pd.concat([r1, r2]).to_csv(os.path.join(CV, "recall_classes.csv"), index=False)
        pd.concat([d1, d2]).to_csv(os.path.join(CV, "differences.csv"), index=False)
        md.insert(3, outcome_main(d1) + "\n")
    md += ["## Per fold\n", "Mean and standard deviation over the folds; best round (or epoch) and traffic per client "
           "up to the best model, in one direction:\n", "```", agg.to_string(), "```\n"]
    with open(os.path.join(CV, "SUMMARY.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
