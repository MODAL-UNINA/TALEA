#!/usr/bin/env python3
"""Summary of the run without class weights on the folds.

    python training/loss_weights/summary_weights.py             # CPU only, with all 5 runs finished
    python training/loss_weights/summary_weights.py --verify  # runs found, recipes, sqrt weights against the CV
    python training/loss_weights/summary_weights.py --dry-run     # dry run of the code on synthetic predictions

Uses the functions of cv_runs/summary.py, which it does not modify: same
group resamples as the CV.
Writes SUMMARY.md, per_config.csv, recall_classes.csv, differences.csv and per_run.csv in this folder.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TRAINING, "cv_runs"))
import summary as cv  # noqa: E402

RUNS = os.path.join(TRAINING, "runs")
# key -> (label, pattern of the folder name)
CONFIG = {"sqrt42": ("sqrt weights, seed 42 (CV)", "*_dinov2_vits14_cv_f{k}_scaffold_lr5e-5_seed42"),
          "none42": ("no weights, seed 42", "*_dinov2_vits14_ablpesi_f{k}_scaffold_lr5e-5_seed42_none"),
          "sqrt1": ("sqrt weights, seed 1", "*_dinov2_vits14_cvseed_f{k}_scaffold_lr5e-5_seed1"),
          "sqrt2": ("sqrt weights, seed 2", "*_dinov2_vits14_cvseed_f{k}_scaffold_lr5e-5_seed2")}
NAME = {k: v[0] for k, v in CONFIG.items()}
DIFFERENT = {"name", "out", "class_weights"}  # the only config.json keys that may differ
SUBSET_CV, CONFIG_CV = "All held-out images", "DINOv2 SCAFFOLD"
FIELDS_CV = ["acc", "acc_lo", "acc_hi", "bacc", "bacc_lo", "bacc_hi", "f1", "healthy_wrong"]


def folder(k, key):
    """Folder of the finished run (with the test predictions) for fold and configuration, or None."""
    pat = CONFIG[key][1].format(k=k)
    d = [x for x in glob.glob(os.path.join(RUNS, pat)) if os.path.exists(os.path.join(x, "eval_test", "predictions.csv"))]
    assert len(d) <= 1, f"more than one finished run for {pat}: {d}"
    return d[0] if d else None


def check_recipe(d, d42, k):
    """config.json of the run without weights equal to that of the CV on the same fold, apart from name, folder and
    weights; the weights must all be 1 in the new run and not all equal in the CV run."""
    c, c0 = (json.load(open(os.path.join(x, "config.json"))) for x in (d, d42))
    assert c["seed"] == 42 and c["split_file"] == f"training/cv/fold{k}.csv", d
    assert set(c["class_weights"].values()) == {1.0}, (d, c["class_weights"])
    assert len(set(c0["class_weights"].values())) > 1, (d42, c0["class_weights"])
    different = []
    for key in sorted(set(c) | set(c0)):
        if key in DIFFERENT:
            continue
        if key not in c0:
            if c[key] not in (None, 0):
                different.append(key)
        elif key == "fl":
            fl, fl0 = dict(c["fl"]), dict(c0["fl"])
            n = fl0["clients"] if isinstance(fl0["clients"], int) else len(fl0["clients"])
            if fl.pop("clients_per_round", n) != n:
                different.append("fl.clients_per_round")
            fl.pop("scaffold_cv_update", None)
            fl0.pop("scaffold_cv_update", None)
            if fl != fl0:
                different.append("fl")
        elif c.get(key) != c0[key]:
            different.append(key)
    assert not different, f"{d}: recipe differs from the CV in {different}"


def read(A, key):
    """Pooled predictions (Series sha256 -> class) if the 5 folds are finished, and one row per finished run."""
    parts, rows = [], []
    for k in range(5):
        d = folder(k, key)
        if d is None:
            continue
        if key == "none42":
            check_recipe(d, folder(k, "sqrt42"), k)
        p = pd.read_csv(os.path.join(d, "eval_test", "predictions.csv"), usecols=["sha256", "label", "pred"])
        h = pd.read_csv(os.path.join(d, "history.csv"))
        m = cv.metrics(p.label.map(cv.CLASSES.index).to_numpy(), p.pred.map(cv.CLASSES.index).to_numpy())
        rows.append({"config": NAME[key], "fold": k, "run": os.path.basename(d)[:3],
                      "best": int(h.loc[h.val_loss.idxmin()].epoch), "done": len(h), "n_test": len(p),
                      "acc": m["acc"], "bacc": m["bacc"], "healthy_wrong": m["healthy_wrong"]})
        parts.append(p)
    if len(parts) < 5:
        return None, rows
    t = pd.concat(parts)
    assert not t.sha256.duplicated().any() and set(t.sha256) == set(A.sha256), key
    t = t.set_index("sha256")
    assert (t.label.loc[A.sha256].to_numpy() == A.label.to_numpy()).all(), key
    return t.pred, rows


def analysis(A, P):
    """P: {key: Series sha256 -> class}. Metrics per configuration, per-class recall, differences, reading."""
    y = A.label.map(cv.CLASSES.index).to_numpy()
    g, G, W = cv.weights_groups(A.split_group.to_numpy(), y, np.random.default_rng(cv.SEED))
    rare = np.isin(y, [cv.CLASSES.index(c) for c in cv.RARE])
    Ng = np.zeros(G)
    np.add.at(Ng, g[rare], 1)
    WN = W @ Ng
    X = {key: v.loc[A.sha256].map(cv.CLASSES.index).to_numpy() for key, v in P.items()}
    Bt = {}
    for key, p in X.items():
        acc, bacc = cv.boot(g, G, W, y, p)
        Cg = np.zeros(G)
        np.add.at(Cg, g[rare], (p == y)[rare])
        Bt[key] = {"acc": acc, "bacc": bacc, "rare": (W @ Cg) / WN}

    per_config, rec = [], []
    for key, p in X.items():
        m = cv.metrics(y, p)
        r = {"config": NAME[key], "n": len(y), "acc": m["acc"], "bacc": m["bacc"], "f1": m["f1"],
             "healthy_wrong": m["healthy_wrong"], "rare_acc": float((p == y)[rare].mean())}
        for v in ("acc", "bacc"):
            r[f"{v}_lo"], r[f"{v}_hi"] = cv.ic(Bt[key][v])
        r["rare_lo"], r["rare_hi"] = cv.ic(Bt[key]["rare"])
        per_config.append(r)
        for i, c in enumerate(cv.CLASSES):
            n, k = int((y == i).sum()), int(((y == i) & (p == i)).sum())
            lo, hi = cv.wilson(k, n)
            rec.append({"config": NAME[key], "class_name": c, "n": n, "correct": k, "recall": k / n, "lo": lo, "hi": hi})
    per_config, rec = pd.DataFrame(per_config), pd.DataFrame(rec)

    def comparison(a, b, kind):
        ok_a, ok_b = (X[a] == y)[rare], (X[b] == y)[rare]
        only_a, only_b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
        ma, mb = cv.metrics(y, X[a]), cv.metrics(y, X[b])
        r = {"kind": kind, "comparison": f"{NAME[a]} − {NAME[b]}", "d_acc": ma["acc"] - mb["acc"],
             "d_bacc": ma["bacc"] - mb["bacc"], "d_rare": (only_a - only_b) / int(rare.sum()),
             "d_healthy_wrong": ma["healthy_wrong"] - mb["healthy_wrong"], "rare_n": int(rare.sum()),
             "rare_only_first": only_a, "rare_only_second": only_b, "p_mcnemar_rare": cv.mcnemar(only_a, only_b)}
        for v, name in (("acc", "d_acc"), ("bacc", "d_bacc"), ("rare", "d_rare")):
            r[f"{name}_lo"], r[f"{name}_hi"] = cv.ic(Bt[a][v] - Bt[b][v])
        return r

    dif = []
    if "none42" in X:
        dif = [comparison(k, "none42", "main" if k == "sqrt42" else "reference")
               for k in ("sqrt42", "sqrt1", "sqrt2") if k in X]
    dif = pd.DataFrame(dif)

    reading = None
    if len(dif) and (dif.kind == "main").any():
        r = dif[dif.kind == "main"].iloc[0]
        c1 = bool(r.d_bacc_lo > 0)
        c2 = bool(r.p_mcnemar_rare < 0.05 and r.rare_only_first > r.rare_only_second)
        outcome = ("the weights make it worse" if r.d_bacc_hi < 0 else "the weights matter" if c1 and c2 else
                 "partial" if c1 or c2 else "the weights do not matter")
        reading = {"C1": c1, "C2": c2, "reading": outcome, "row": r}
    return per_config, rec, dif, reading


def check_cv(per_config):
    """The sqrt weights with seed 42 must reproduce the CV numbers (same predictions, same resamples)."""
    cvm = pd.read_csv(os.path.join(cv.CV, "metrics.csv"))
    r = cvm[(cvm.subset == SUBSET_CV) & (cvm.config == CONFIG_CV)]
    assert len(r) == 1
    m = per_config[per_config.config == NAME["sqrt42"]].iloc[0]
    for c in FIELDS_CV:
        assert abs(float(r.iloc[0][c]) - float(m[c])) < 1e-9, (c, r.iloc[0][c], m[c])


def text(per_config, rec, dif, reading, per_run):
    f = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"  # noqa: E731
    fs = lambda v, lo, hi: f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"  # noqa: E731
    md = []
    if reading:
        r = reading["row"]
        md += [f"**Reading fixed by the protocol: {reading['reading']}.** C1 (balanced accuracy difference, sqrt "
               f"weights − no weights, above zero): {fs(r.d_bacc, r.d_bacc_lo, r.d_bacc_hi)}, "
               f"{'yes' if reading['C1'] else 'no'}. C2 (rare classes, McNemar p < 0,05 in favour of the weights): "
               f"{int(r.rare_only_first)} correct only with the weights, {int(r.rare_only_second)} only without, "
               f"p = {r.p_mcnemar_rare:.4f}, {'yes' if reading['C2'] else 'no'}.\n"]
    t = pd.DataFrame({"accuracy": [f(*r) for r in per_config[["acc", "acc_lo", "acc_hi"]].to_numpy()],
                      "balanced acc.": [f(*r) for r in per_config[["bacc", "bacc_lo", "bacc_hi"]].to_numpy()],
                      "rare acc.": [f(*r) for r in per_config[["rare_acc", "rare_lo", "rare_hi"]].to_numpy()],
                      "macro-F1": per_config.f1.round(3).tolist(),
                      "healthy misclassified": per_config.healthy_wrong.tolist()}, index=per_config.config.tolist())
    md += ["## Per configuration\n", "DINOv2 + SCAFFOLD. Pooled predictions of the 5 test sets, 3161 images, "
           "[95% group bootstrap CI]:\n", "```", t.to_string(), "```\n", "Per-class recall (correct/n):\n", "```"]
    r = rec.assign(v=[f"{a:.2f} ({int(k)}/{int(n)})" for a, k, n in rec[["recall", "correct", "n"]].to_numpy()])
    md += [r.pivot(index="config", columns="class_name", values="v").reindex(index=per_config.config.tolist(),
                                                                         columns=cv.CLASSES).to_string(), "```\n"]
    for kind, title in (("main", "sqrt weights − no weights (seed 42 versus seed 42)"),
                         ("reference", "The same with the sqrt runs of seeds 1 and 2 (descriptive)")):
        d = dif[dif.kind == kind] if len(dif) else dif
        if not len(d):
            continue
        t = pd.DataFrame({"diff. accuracy": [fs(*x) for x in d[["d_acc", "d_acc_lo", "d_acc_hi"]].to_numpy()],
                          "diff. balanced": [fs(*x) for x in d[["d_bacc", "d_bacc_lo", "d_bacc_hi"]].to_numpy()],
                          "diff. rare acc.": [fs(*x) for x in d[["d_rare", "d_rare_lo", "d_rare_hi"]].to_numpy()],
                          "rare: first only / second only": [f"{a} / {b}" for a, b in
                                                                   d[["rare_only_first", "rare_only_second"]].to_numpy()],
                          "p McNemar (rare)": d.p_mcnemar_rare.map("{:.4f}".format).tolist(),
                          "diff. healthy misclassified": d.d_healthy_wrong.map("{:+d}".format).tolist()},
                         index=d.comparison.tolist())
        md += [f"## {title}\n", "```", t.to_string(), "```\n"]
    md += ["Reference for the noise between seeds, with the weights (`cv_seed/SUMMARY.md`): balanced "
           "accuracy difference between two SCAFFOLD seeds from −0,017 to +0,009.\n"]
    if len(per_run):
        pr = per_run.assign(acc=per_run.acc.round(3), bacc=per_run.bacc.round(3))
        md += ["## Per run\n", "The best round is chosen on the val loss, weighted like the training loss: in the "
               "runs without weights it is the unweighted val loss.\n", "```", pr.to_string(index=False), "```\n"]
    return md


def main():
    A = pd.read_csv(os.path.join(cv.CV, "assignment.csv"))
    if "--dry-run" in sys.argv:  # synthetic predictions: without weights, more errors on the rare classes, fewer on healthy
        rng = np.random.default_rng(1)
        y = A.label.to_numpy()
        P = {}
        for key, err_rare, err_healthy in (("sqrt42", 0.10, 0.03), ("none42", 0.20, 0.02), ("sqrt1", 0.11, 0.03),
                                        ("sqrt2", 0.09, 0.03)):
            err = np.where(np.isin(y, cv.RARE), err_rare, 0.05)
            P[key] = pd.Series(np.where(rng.random(len(A)) < err, "healthy", y), index=A.sha256)
            P[key][(y == "healthy") & (rng.random(len(A)) < err_healthy)] = "brown_rot"
        per_config, rec, dif, reading = analysis(A, P)
        print("\n".join(["# DRY RUN with synthetic predictions\n"] + text(per_config, rec, dif, reading, pd.DataFrame())))
        return

    P, rows = {}, []
    for key in CONFIG:
        if "--verify" in sys.argv:
            found = [k for k in range(5) if folder(k, key)]
            if key == "none42":
                for k in found:
                    check_recipe(folder(k, key), folder(k, "sqrt42"), k)
            print(f"{NAME[key]}: finished folds {found}" + (", recipes checked" if key == "none42" else ""))
            if key == "none42":
                continue
        p, r = read(A, key)
        rows += r
        if p is not None:
            P[key] = p
    assert "sqrt42" in P, "the CV runs with seed 42 are missing"
    if "--verify" in sys.argv:
        per_config, _, _, _ = analysis(A, {"sqrt42": P["sqrt42"]})
        check_cv(per_config)
        print("sqrt weights, seed 42: metrics identical to those of the CV")
        return
    if "none42" not in P:
        finished = sum(r["config"] == NAME["none42"] for r in rows)
        sys.exit(f"finished runs without weights: {finished} of 5; the summary needs all of them")
    per_config, rec, dif, reading = analysis(A, P)
    check_cv(per_config)
    per_run = pd.DataFrame(rows)
    md = [f"# Weighted versus unweighted loss on the folds: summary ({time.strftime('%d/%m/%Y %H:%M')})\n",
          " DINOv2 + SCAFFOLD; sqrt weights with seed "
          "42 from the CV (numbers identical to `cv/metrics.csv`, checked), no weights with seed 42; the sqrt "
          "runs of seeds 1 and 2 as reference.\n"]
    md += text(per_config, rec, dif, reading, per_run)
    per_config.to_csv(os.path.join(HERE, "per_config.csv"), index=False)
    rec.to_csv(os.path.join(HERE, "recall_classes.csv"), index=False)
    dif.to_csv(os.path.join(HERE, "differences.csv"), index=False)
    per_run.to_csv(os.path.join(HERE, "per_run.csv"), index=False)
    with open(os.path.join(HERE, "SUMMARY.md"), "w") as fo:
        fo.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
