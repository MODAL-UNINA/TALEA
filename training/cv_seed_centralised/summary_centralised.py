#!/usr/bin/env python3
"""Summary of seeds 1 and 2 of the centralised training on the folds.

    python training/cv_seed_centralised/summary_centralised.py             # CPU only, with all 30 runs finished
    python training/cv_seed_centralised/summary_centralised.py --verify  # runs found, recipes, seed 42 against the CV
    python training/cv_seed_centralised/summary_centralised.py --dry-run     # dry run of the code on synthetic predictions

Uses the functions of cv_runs/summary.py (same group resamples as the
CV) and the recipe check of cv_seed_backbone/summary_backbone.py, which it does not modify.
Writes SUMMARY.md, per_seed.csv, differences.csv and per_run.csv in this folder.
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TRAINING, "cv_runs"))
sys.path.insert(0, os.path.join(TRAINING, "cv_seed"))
sys.path.insert(0, os.path.join(TRAINING, "cv_seed_backbone"))
import summary as cv  # noqa: E402
import summary_backbone as rb  # noqa: E402

RUNS = os.path.join(TRAINING, "runs")
SEEDS = [42, 1, 2]
# arch: (name as in the CV, SCAFFOLD lr, centralised recipe in the run name)
NETWORKS = {"dinov2_vits14": ("DINOv2", "5e-5", "adamw_lr1e-5"),
        "convnext_tiny": ("ConvNeXt", "3e-4", "adamw_lr1e-4"),
        "vgg16_eca": ("VGG16-ECA", "1e-3", "sgd_lr1e-4")}
METHODS = {"scaffold": "SCAFFOLD", "central": "centralised"}
SUBSET_CV = "All held-out images"
FIELDS_42 = ["d_acc", "d_acc_lo", "d_acc_hi", "d_bacc", "d_bacc_lo", "d_bacc_hi", "rare_only_first",
            "rare_only_second", "p_mcnemar_rare"]
NEW = 30  # centralised runs with seeds 1 and 2


def folder(arch, k, method, seed):
    """Folder of the finished run (with the test predictions) for network, fold, method and seed, or None."""
    _, lr, recipe = NETWORKS[arch]
    name = "cv" if seed == 42 else "cvseed"
    queue = f"scaffold_lr{lr}" if method == "scaffold" else f"central_{recipe}"
    pat = f"*_{arch}_{name}_f{k}_{queue}_seed{seed}"
    d = [x for x in glob.glob(os.path.join(RUNS, pat))
         if os.path.exists(os.path.join(x, "eval_test", "predictions.csv"))]
    assert len(d) <= 1, f"more than one finished run for {pat}: {d}"
    return d[0] if d else None


def epoch_checkpoint(h):
    """Epoch (or round) of the checkpoint with the training rule: the val loss must decrease by more than 1e-4."""
    best, choice = float("inf"), None
    for e, v in zip(h.epoch, h.val_loss):
        if v < best - 1e-4:
            best, choice = v, int(e)
    return choice


def read(A, arch, method, seed):
    """Pooled predictions (Series sha256 -> class) if the 5 folds are finished, and one row per finished run."""
    parts, rows = [], []
    for k in range(5):
        d = folder(arch, k, method, seed)
        if d is None:
            continue
        if seed != 42:
            rb.check_recipe(d, folder(arch, k, method, 42), seed, k)
        p = pd.read_csv(os.path.join(d, "eval_test", "predictions.csv"), usecols=["sha256", "label", "pred"])
        h = pd.read_csv(os.path.join(d, "history.csv"))
        m = cv.metrics(p.label.map(cv.CLASSES.index).to_numpy(), p.pred.map(cv.CLASSES.index).to_numpy())
        rows.append({"network": NETWORKS[arch][0], "method": METHODS[method], "seed": seed, "fold": k,
                      "run": os.path.basename(d).split("_")[0], "checkpoint": epoch_checkpoint(h), "done": len(h),
                      "n_test": len(p), "acc": m["acc"], "bacc": m["bacc"]})
        parts.append(p)
    if len(parts) < 5:
        return None, rows
    t = pd.concat(parts)
    assert not t.sha256.duplicated().any() and set(t.sha256) == set(A.sha256), (arch, method, seed)
    t = t.set_index("sha256")
    assert (t.label.loc[A.sha256].to_numpy() == A.label.to_numpy()).all(), (arch, method, seed)
    return t.pred, rows


def category(lo, hi):
    return "SCAFFOLD higher" if lo > 0 else "centralised higher" if hi < 0 else "not distinguishable"


def analysis(A, P):
    """P: {(network name, method, seed): Series sha256 -> class}. Metrics, differences, readings per network."""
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
    for (network, method, s), p in X.items():
        m = cv.metrics(y, p)
        r = {"network": network, "method": METHODS[method], "seed": s, "n": len(y), "acc": m["acc"], "bacc": m["bacc"],
             "rare_acc": float((p == y)[rare].mean())}
        for v in ("acc", "bacc"):
            r[f"{v}_lo"], r[f"{v}_hi"] = cv.ic(Bt[(network, method, s)][v])
        r["rare_lo"], r["rare_hi"] = cv.ic(Bt[(network, method, s)]["rare"])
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
        r = {"network": a[0], "kind": kind, "seed": seed,
             "comparison": f"{METHODS[a[1]]} seed {a[2]} − {METHODS[b[1]]} seed {b[2]}",
             "d_acc": ma["acc"] - mb["acc"], "d_bacc": ma["bacc"] - mb["bacc"],
             "d_rare": (only_a - only_b) / int(rare.sum()), "rare_n": int(rare.sum()),
             "rare_only_first": only_a, "rare_only_second": only_b, "p_mcnemar_rare": cv.mcnemar(only_a, only_b)}
        for v, name in (("acc", "d_acc"), ("bacc", "d_bacc"), ("rare", "d_rare")):
            r[f"{name}_lo"], r[f"{name}_hi"] = cv.ic(Bt[a][v] - Bt[b][v])
        if kind == "methods":
            r["cat_acc"], r["cat_bacc"] = category(r["d_acc_lo"], r["d_acc_hi"]), category(r["d_bacc_lo"], r["d_bacc_hi"])
        return r

    networks = list(dict.fromkeys(k[0] for k in X))
    dif = [comparison((network, "scaffold", s), (network, "central", s), "methods", s) for network in networks for s in SEEDS
           if (network, "scaffold", s) in X and (network, "central", s) in X]
    dif += [comparison((network, method, s1), (network, method, s2), "seed", None) for network in networks for method in METHODS
            for s1, s2 in ((1, 42), (2, 42), (2, 1)) if (network, method, s1) in X and (network, method, s2) in X]
    dif = pd.DataFrame(dif)

    readings = {}
    for network in networks:
        if not all((network, method, s) in X for method in METHODS for s in SEEDS):
            continue
        d = dif[(dif.network == network) & (dif.kind == "methods")].set_index("seed")
        L = {"network": network}
        for v in ("acc", "bacc", "rare"):
            M = np.mean([Bt[(network, "scaffold", s)][v] - Bt[(network, "central", s)][v] for s in SEEDS], axis=0)
            L[f"{v}_mean"] = float(d[f"d_{v}"].mean())
            L[f"{v}_lo"], L[f"{v}_hi"] = cv.ic(M)
        changes = []
        for v, name in (("acc", "accuracy"), ("bacc", "balanced accuracy")):
            L[f"cat_{v}_42"] = d.loc[42, f"cat_{v}"]
            L[f"cat_{v}_mean"] = category(L[f"{v}_lo"], L[f"{v}_hi"])
            L[f"cat_{v}_per_seed"] = ", ".join(d.loc[s, f"cat_{v}"] for s in SEEDS)
            if L[f"cat_{v}_mean"] != L[f"cat_{v}_42"]:
                changes.append(f"{name}: from «{L[f'cat_{v}_42']}» with seed 42 to «{L[f'cat_{v}_mean']}» on average")
        L["reading"] = "holds across seeds" if not changes else "changes with the seeds"
        L["what_changes"] = "; ".join(changes)
        readings[network] = L
    return per_seed, dif, readings


def check_42(dif):
    """Seed 42 must reproduce the CV numbers for each network (same predictions, same resamples)."""
    cvd = pd.read_csv(os.path.join(cv.CV, "differences.csv"))
    for network in dif.network.unique():
        r = cvd[(cvd.subset == SUBSET_CV) & (cvd.comparison == f"{network} SCAFFOLD − {network} centralised")]
        assert len(r) == 1, network
        m = dif[(dif.network == network) & (dif.kind == "methods") & (dif.seed == 42)].iloc[0]
        for c in FIELDS_42:
            assert abs(float(r.iloc[0][c]) - float(m[c])) < 1e-9, (network, c, r.iloc[0][c], m[c])


def text(per_seed, dif, readings, per_run):
    f = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"  # noqa: E731
    fs = lambda v, lo, hi: f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"  # noqa: E731
    md = []
    if readings:
        md += ["## Readings fixed by the protocol\n"]
        for L in readings.values():
            md.append(f"- **{L['network']}: {L['reading']}.** Mean over the three seeds of SCAFFOLD − centralised: accuracy "
                      f"{fs(L['acc_mean'], L['acc_lo'], L['acc_hi'])} («{L['cat_acc_mean']}»; seed 42: "
                      f"«{L['cat_acc_42']}»), balanced accuracy {fs(L['bacc_mean'], L['bacc_lo'], L['bacc_hi'])} "
                      f"(«{L['cat_bacc_mean']}»; seed 42: «{L['cat_bacc_42']}»)"
                      + (f". Changes: {L['what_changes']}" if L["what_changes"] else "") + ".")
        md += ["", "Per seed (42, 1, 2), descriptive:", ""]
        for L in readings.values():
            md.append(f"- {L['network']}: accuracy {L['cat_acc_per_seed']}; balanced accuracy {L['cat_bacc_per_seed']}; "
                      f"accuracy on the rare classes, mean {fs(L['rare_mean'], L['rare_lo'], L['rare_hi'])}.")
        md.append("\nThe outcomes of the CV questions remain those of the CV protocol (seed 42).\n")
    for network in per_seed.network.unique():
        ps = per_seed[per_seed.network == network]
        t = pd.DataFrame({"accuracy": [f(*r) for r in ps[["acc", "acc_lo", "acc_hi"]].to_numpy()],
                          "balanced acc.": [f(*r) for r in ps[["bacc", "bacc_lo", "bacc_hi"]].to_numpy()],
                          "rare acc.": [f(*r) for r in ps[["rare_acc", "rare_lo", "rare_hi"]].to_numpy()],
                          **{c: [f"{a:.2f} ({int(k)}/{int(n)})" for a, k, n in
                                 ps[[f"recall_{c}", f"{c}_correct", f"{c}_n"]].to_numpy()] for c in cv.RARE}},
                         index=[f"{m} seed {s}" for m, s in ps[["method", "seed"]].to_numpy()])
        md += [f"# {network}\n", "## Per method and seed\n", "Pooled predictions of the 5 test sets, 3161 images, "
               "[95% group bootstrap CI]; recall of the rare classes (correct/n):\n", "```", t.to_string(), "```\n"]
        for kind, title in (("methods", "SCAFFOLD − centralised, per seed"),
                             ("seed", "Between seeds of the same method (reference)")):
            d = dif[(dif.network == network) & (dif.kind == kind)]
            if d.empty:
                continue
            col = {"diff. accuracy": [fs(*r) for r in d[["d_acc", "d_acc_lo", "d_acc_hi"]].to_numpy()],
                   "diff. balanced": [fs(*r) for r in d[["d_bacc", "d_bacc_lo", "d_bacc_hi"]].to_numpy()],
                   "diff. rare acc.": [fs(*r) for r in d[["d_rare", "d_rare_lo", "d_rare_hi"]].to_numpy()],
                   "rare: first only / second only": [f"{a} / {b}" for a, b in
                                                            d[["rare_only_first", "rare_only_second"]].to_numpy()],
                   "p McNemar (rare)": d.p_mcnemar_rare.map("{:.4f}".format).tolist()}
            if kind == "methods":
                col["category (acc. / balanced)"] = [f"{a} / {b}" for a, b in d[["cat_acc", "cat_bacc"]].to_numpy()]
            md += [f"## {title}\n", "```", pd.DataFrame(col, index=d.comparison.tolist()).to_string(), "```\n"]
        pr = per_run[per_run.network == network]
        if len(pr):
            sd = ps.groupby("method", sort=False).bacc.agg(["mean", "std"]).round(4)
            sd["std. dev. between seeds per fold (mean over folds)"] = (
                pr.groupby(["method", "fold"]).bacc.std().groupby("method").mean().round(4))
            md += ["## Variability between seeds\n", "Balanced accuracy on the pooled predictions: mean and standard "
                   "deviation over the three seeds; standard deviation between the three seeds of the balanced "
                   "accuracy of each fold, mean over the 5 folds:\n", "```", sd.to_string(), "```\n"]
    return md


def main():
    A = pd.read_csv(os.path.join(cv.CV, "assignment.csv"))
    if "--dry-run" in sys.argv:  # synthetic predictions: centralised a bit better with one network, a bit worse with another
        rng = np.random.default_rng(1)
        y = A.label.to_numpy()
        P, rows = {}, []
        for (arch, (network, _, _)), (e_sc, e_ce) in zip(NETWORKS.items(), ((0.12, 0.12), (0.15, 0.08), (0.10, 0.14))):
            for method, err_rare in (("scaffold", e_sc), ("central", e_ce)):
                for s in SEEDS:
                    err = np.where(np.isin(y, cv.RARE), err_rare + rng.normal(0, 0.02), 0.05)
                    P[(network, method, s)] = pd.Series(np.where(rng.random(len(A)) < err, "healthy", y), index=A.sha256)
                    rows += [{"network": network, "method": METHODS[method], "seed": s, "fold": k,
                               "bacc": rng.normal(0.88, 0.02)} for k in range(5)]
        per_seed, dif, readings = analysis(A, P)
        print("\n".join(["# DRY RUN with synthetic predictions\n"] + text(per_seed, dif, readings, pd.DataFrame(rows))))
        return

    verify = "--verify" in sys.argv
    P, rows = {}, []
    for arch, (network, _, _) in NETWORKS.items():
        for method in METHODS:
            for s in SEEDS:
                if verify:
                    found = [k for k in range(5) if folder(arch, k, method, s)]
                    for k in found:
                        if s != 42:
                            rb.check_recipe(folder(arch, k, method, s), folder(arch, k, method, 42), s, k)
                    print(f"{network} {METHODS[method]} seed {s}: finished folds {found}, recipes checked")
                    if s != 42 and method == "central":
                        continue
                p, r = read(A, arch, method, s)
                rows += r
                if p is not None:
                    P[(network, method, s)] = p
        for s in SEEDS:
            assert (network, "scaffold", s) in P, f"{network}: the SCAFFOLD runs with seed {s} are missing"
        assert (network, "central", 42) in P, f"{network}: the centralised CV runs are missing"
    if verify:
        _, dif, _ = analysis(A, {k: v for k, v in P.items() if k[2] == 42})
        check_42(dif)
        print("seed 42: SCAFFOLD − centralised differences identical to those of the CV for the three networks")
        return
    per_run = pd.DataFrame(rows)
    finished = int(((per_run.method == "centralised") & (per_run.seed != 42)).sum())
    if finished < NEW:
        sys.exit(f"finished centralised runs with the new seeds: {finished} of {NEW}; the summary needs all of them")
    per_seed, dif, readings = analysis(A, P)
    check_42(dif)
    md = [f"# Seeds 1 and 2 of the centralised training on the folds: summary ({time.strftime('%d/%m/%Y %H:%M')})\n",
          " SCAFFOLD versus centralised for each "
          "network, with the same seed; seed 42 from the CV (numbers identical to `cv/differences.csv`, checked) "
          "and seeds 1 and 2.\n"]
    md += text(per_seed, dif, readings, per_run)
    pr = per_run.assign(acc=per_run.acc.round(3), bacc=per_run.bacc.round(3))
    md += ["## Per run\n", "Checkpoint: epoch (centralised) or round (SCAFFOLD) of the evaluated model.\n", "```",
           pr.to_string(index=False), "```\n"]
    per_seed.to_csv(os.path.join(HERE, "per_seed.csv"), index=False)
    dif.to_csv(os.path.join(HERE, "differences.csv"), index=False)
    per_run.to_csv(os.path.join(HERE, "per_run.csv"), index=False)
    pd.DataFrame(readings.values()).to_csv(os.path.join(HERE, "readings.csv"), index=False)
    with open(os.path.join(HERE, "SUMMARY.md"), "w") as fo:
        fo.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
