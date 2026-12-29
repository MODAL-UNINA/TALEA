#!/usr/bin/env python3
"""Summary of the two extra seeds on the folds.

    python training/cv_seed/summary_seed.py             # CPU only, with all 20 runs finished
    python training/cv_seed/summary_seed.py --verify  # runs found, recipes, seed 42 against the CV
    python training/cv_seed/summary_seed.py --dry-run     # dry run of the code on synthetic predictions

Uses the functions of cv_runs/summary.py, which it does not modify: same
group resamples as the CV, applied to all seeds.
Writes SUMMARY.md, per_seed.csv, differences.csv and per_run.csv in this folder.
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
SEEDS = [42, 1, 2]
METHODS = {"scaffold": "SCAFFOLD", "fedavg": "FedAvg"}
DIFFERENT = {"name", "out", "seed"}  # the only config.json keys that may differ between seeds
SUBSET_CV = "All held-out images"
FIELDS_42 = ["d_acc", "d_acc_lo", "d_acc_hi", "d_bacc", "d_bacc_lo", "d_bacc_hi", "rare_only_first",
            "rare_only_second", "p_mcnemar_rare"]


def folder(k, strat, seed):
    """Folder of the finished run (with the test predictions) for fold, method and seed, or None."""
    name = "cv" if seed == 42 else "cvseed"
    pat = f"*_dinov2_vits14_{name}_f{k}_{strat}_lr5e-5_seed{seed}"
    d = [x for x in glob.glob(os.path.join(RUNS, pat)) if os.path.exists(os.path.join(x, "eval_test", "predictions.csv"))]
    assert len(d) <= 1, f"more than one finished run for {pat}: {d}"
    return d[0] if d else None


def check_recipe(d, d42, seed, k):
    """config.json of the new run equal to that of seed 42 on the same fold, apart from name, folder and seed; the
    options added for the robustness checks must be off."""
    c, c0 = (json.load(open(os.path.join(x, "config.json"))) for x in (d, d42))
    assert c["seed"] == seed and c["split_file"] == f"training/cv/fold{k}.csv", d
    different = []
    for key in sorted(set(c) | set(c0)):
        if key in DIFFERENT:
            continue
        if key not in c0:
            if c[key] not in (None, 0):
                different.append(key)
        elif key == "fl":
            fl, fl0 = dict(c["fl"]), c0["fl"]
            n = fl0["clients"] if isinstance(fl0["clients"], int) else len(fl0["clients"])
            if fl.pop("clients_per_round", n) != n:
                different.append("fl.clients_per_round")
            if fl != fl0:
                different.append("fl")
        elif c.get(key) != c0[key]:
            different.append(key)
    assert not different, f"{d}: recipe differs from seed 42 in {different}"


def read(A, strat, seed):
    """Pooled predictions (Series sha256 -> class) if the 5 folds are finished, and one row per finished run."""
    parts, rows = [], []
    for k in range(5):
        d = folder(k, strat, seed)
        if d is None:
            continue
        if seed != 42:
            check_recipe(d, folder(k, strat, 42), seed, k)
        p = pd.read_csv(os.path.join(d, "eval_test", "predictions.csv"), usecols=["sha256", "label", "pred"])
        h = pd.read_csv(os.path.join(d, "history.csv"))
        m = cv.metrics(p.label.map(cv.CLASSES.index).to_numpy(), p.pred.map(cv.CLASSES.index).to_numpy())
        rows.append({"method": METHODS[strat], "seed": seed, "fold": k, "run": os.path.basename(d)[:3],
                      "best": int(h.loc[h.val_loss.idxmin()].epoch), "done": len(h), "n_test": len(p),
                      "acc": m["acc"], "bacc": m["bacc"]})
        parts.append(p)
    if len(parts) < 5:
        return None, rows
    t = pd.concat(parts)
    assert not t.sha256.duplicated().any() and set(t.sha256) == set(A.sha256), (strat, seed)
    t = t.set_index("sha256")
    assert (t.label.loc[A.sha256].to_numpy() == A.label.to_numpy()).all(), (strat, seed)
    return t.pred, rows


def analysis(A, P):
    """P: {(method, seed): Series sha256 -> class}. Metrics per method and seed, differences, synthesis."""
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

    per_seed = []
    for (strat, s), p in X.items():
        m = cv.metrics(y, p)
        r = {"method": METHODS[strat], "seed": s, "n": len(y), "acc": m["acc"], "bacc": m["bacc"],
             "rare_acc": float((p == y)[rare].mean())}
        for v in ("acc", "bacc"):
            r[f"{v}_lo"], r[f"{v}_hi"] = cv.ic(Bt[(strat, s)][v])
        r["rare_lo"], r["rare_hi"] = cv.ic(Bt[(strat, s)]["rare"])
        for c in cv.RARE:
            i = cv.CLASSES.index(c)
            n, k = int((y == i).sum()), int(((y == i) & (p == i)).sum())
            r[f"recall_{c}"], r[f"{c}_correct"], r[f"{c}_n"] = k / n, k, n
            r[f"{c}_lo"], r[f"{c}_hi"] = cv.wilson(k, n)
        per_seed.append(r)
    per_seed = pd.DataFrame(per_seed)

    def comparison(a, b, kind, seed):
        ok_a, ok_b = (X[a] == y)[rare], (X[b] == y)[rare]
        only_a, only_b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
        ma, mb = cv.metrics(y, X[a]), cv.metrics(y, X[b])
        r = {"kind": kind, "seed": seed, "comparison": f"{METHODS[a[0]]} seed {a[1]} − {METHODS[b[0]]} seed {b[1]}",
             "d_acc": ma["acc"] - mb["acc"], "d_bacc": ma["bacc"] - mb["bacc"],
             "d_rare": (only_a - only_b) / int(rare.sum()), "rare_n": int(rare.sum()),
             "rare_only_first": only_a, "rare_only_second": only_b, "p_mcnemar_rare": cv.mcnemar(only_a, only_b)}
        for v, name in (("acc", "d_acc"), ("bacc", "d_bacc"), ("rare", "d_rare")):
            r[f"{name}_lo"], r[f"{name}_hi"] = cv.ic(Bt[a][v] - Bt[b][v])
        return r

    dif = [comparison(("scaffold", s), ("fedavg", s), "methods", s) for s in SEEDS
           if ("scaffold", s) in X and ("fedavg", s) in X]
    dif += [comparison((strat, s1), (strat, s2), "seed", None) for strat in METHODS
            for s1, s2 in ((1, 42), (2, 42), (2, 1)) if (strat, s1) in X and (strat, s2) in X]
    dif = pd.DataFrame(dif)

    digest = None
    if all((strat, s) in X for strat in METHODS for s in SEEDS):
        d = dif[dif.kind == "methods"]
        D = np.mean([Bt[("scaffold", s)]["bacc"] - Bt[("fedavg", s)]["bacc"] for s in SEEDS], axis=0)
        R = np.mean([Bt[("scaffold", s)]["rare"] - Bt[("fedavg", s)]["rare"] for s in SEEDS], axis=0)
        s1, (d_lo, d_hi), (r_lo, r_hi) = bool((d.d_bacc > 0).all()), cv.ic(D), cv.ic(R)
        s2, s3 = d_lo > 0, r_lo > 0
        reading = ("holds across seeds" if s1 and s2 and s3 else "same direction, uncertain" if s1 else
                   "depends on the seed")
        digest = {"S1_sign": s1, "D_mean": float(d.d_bacc.mean()), "D_lo": d_lo, "D_hi": d_hi, "S2": s2,
                   "R_mean": float(d.d_rare.mean()), "R_lo": r_lo, "R_hi": r_hi, "S3": s3, "reading": reading}
    return per_seed, dif, digest


def check_42(dif):
    """Seed 42 must reproduce the CV numbers (same predictions, same resamples)."""
    cvd = pd.read_csv(os.path.join(cv.CV, "differences.csv"))
    r = cvd[(cvd.subset == SUBSET_CV) & (cvd.comparison == f"{cv.MAIN[0]} − {cv.MAIN[1]}")]
    assert len(r) == 1
    m = dif[(dif.kind == "methods") & (dif.seed == 42)].iloc[0]
    for c in FIELDS_42:
        assert abs(float(r.iloc[0][c]) - float(m[c])) < 1e-9, (c, r.iloc[0][c], m[c])


def text(per_seed, dif, digest, per_run):
    f = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"  # noqa: E731
    fs = lambda v, lo, hi: f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"  # noqa: E731
    md = []
    if digest:
        md += [f"**Reading fixed by the protocol: {digest['reading']}.** S1 (D > 0 for the three seeds): "
               f"{'yes' if digest['S1_sign'] else 'no'}. S2 (mean of the balanced accuracy differences): "
               f"{fs(digest['D_mean'], digest['D_lo'], digest['D_hi'])}, {'yes' if digest['S2'] else 'no'}. "
               f"S3 (mean of the accuracy differences on the rare classes): "
               f"{fs(digest['R_mean'], digest['R_lo'], digest['R_hi'])}, {'yes' if digest['S3'] else 'no'}. "
               "The outcome of the main question remains the one of the CV protocol.\n"]
    t = pd.DataFrame({"accuracy": [f(*r) for r in per_seed[["acc", "acc_lo", "acc_hi"]].to_numpy()],
                      "balanced acc.": [f(*r) for r in per_seed[["bacc", "bacc_lo", "bacc_hi"]].to_numpy()],
                      "rare acc.": [f(*r) for r in per_seed[["rare_acc", "rare_lo", "rare_hi"]].to_numpy()],
                      **{c: [f"{a:.2f} ({int(k)}/{int(n)})" for a, k, n in per_seed[[f"recall_{c}", f"{c}_correct", f"{c}_n"]].to_numpy()]
                         for c in cv.RARE}},
                     index=[f"{m} seed {s}" for m, s in per_seed[["method", "seed"]].to_numpy()])
    md += ["## Per method and seed\n", "Pooled predictions of the 5 test sets, 3161 images, [95% group bootstrap CI]; "
           "recall of the rare classes (correct/n):\n", "```", t.to_string(), "```\n"]
    for kind, title in (("methods", "SCAFFOLD − FedAvg, per seed"), ("seed", "Between seeds of the same method (reference)")):
        d = dif[dif.kind == kind]
        if d.empty:
            continue
        t = pd.DataFrame({"diff. balanced": [fs(*r) for r in d[["d_bacc", "d_bacc_lo", "d_bacc_hi"]].to_numpy()],
                          "diff. rare acc.": [fs(*r) for r in d[["d_rare", "d_rare_lo", "d_rare_hi"]].to_numpy()],
                          "rare: first only / second only": [f"{a} / {b}" for a, b in
                                                                   d[["rare_only_first", "rare_only_second"]].to_numpy()],
                          "p McNemar (rare)": d.p_mcnemar_rare.map("{:.4f}".format).tolist()},
                         index=d.comparison.tolist())
        md += [f"## {title}\n", "```", t.to_string(), "```\n"]
    sd = per_seed.groupby("method", sort=False).bacc.agg(["mean", "std"]).round(4)
    sd["std. dev. between seeds per fold (mean over folds)"] = (
        per_run.groupby(["method", "fold"]).bacc.std().groupby("method").mean().round(4))
    md += ["## Variability between seeds\n", "Balanced accuracy on the pooled predictions: mean and standard "
           "deviation over the three seeds; standard deviation between the three seeds of the balanced accuracy of "
           "each fold, mean over the 5 folds:\n", "```", sd.to_string(), "```\n"]
    return md


def main():
    A = pd.read_csv(os.path.join(cv.CV, "assignment.csv"))
    if "--dry-run" in sys.argv:  # synthetic predictions: SCAFFOLD errs less on the rare classes, some noise per seed
        rng = np.random.default_rng(1)
        y = A.label.to_numpy()
        P, rows = {}, []
        for strat, err_rare in (("scaffold", 0.15), ("fedavg", 0.30)):
            for s in SEEDS:
                err = np.where(np.isin(y, cv.RARE), err_rare + rng.normal(0, 0.03), 0.05)
                P[(strat, s)] = pd.Series(np.where(rng.random(len(A)) < err, "healthy", y), index=A.sha256)
                for k in range(5):
                    rows.append({"method": METHODS[strat], "seed": s, "fold": k, "bacc": rng.normal(0.85, 0.02)})
        per_seed, dif, digest = analysis(A, P)
        print("\n".join(["# DRY RUN with synthetic predictions\n"] + text(per_seed, dif, digest, pd.DataFrame(rows))))
        return

    P, rows = {}, []
    for strat in METHODS:
        for s in SEEDS:
            if "--verify" in sys.argv:
                found = [k for k in range(5) if folder(k, strat, s)]
                for k in found:
                    if s != 42:
                        check_recipe(folder(k, strat, s), folder(k, strat, 42), s, k)
                print(f"{METHODS[strat]} seed {s}: finished folds {found}, recipes checked")
                if s != 42:
                    continue
            p, r = read(A, strat, s)
            rows += r
            if p is not None:
                P[(strat, s)] = p
    assert ("scaffold", 42) in P and ("fedavg", 42) in P, "the CV runs with seed 42 are missing"
    if "--verify" in sys.argv:
        _, dif, _ = analysis(A, {k: v for k, v in P.items() if k[1] == 42})
        check_42(dif)
        print("seed 42: differences identical to those of the CV")
        return
    finished = len(rows) - 10
    if finished < 20:
        sys.exit(f"finished runs of the new seeds: {finished} of 20; the summary needs all of them")
    per_seed, dif, digest = analysis(A, P)
    check_42(dif)
    per_run = pd.DataFrame(rows)
    md = [f"# Two extra seeds on the folds: summary ({time.strftime('%d/%m/%Y %H:%M')})\n",
          " DINOv2, SCAFFOLD versus FedAvg; seed 42 "
          "from the CV (numbers identical to `cv/differences.csv`, checked) and seeds 1 and 2.\n"]
    md += text(per_seed, dif, digest, per_run)
    pr = per_run.assign(acc=per_run.acc.round(3), bacc=per_run.bacc.round(3))
    md += ["## Per run\n", "```", pr.to_string(index=False), "```\n"]
    per_seed.to_csv(os.path.join(HERE, "per_seed.csv"), index=False)
    dif.to_csv(os.path.join(HERE, "differences.csv"), index=False)
    per_run.to_csv(os.path.join(HERE, "per_run.csv"), index=False)
    with open(os.path.join(HERE, "SUMMARY.md"), "w") as fo:
        fo.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
