#!/usr/bin/env python3
"""Metrics for A3 and for the A1 and A2 plots (supplementary tables of metrics).

Descriptive. Uses the same
pooled predictions (3161 images of the 5 test sets) and the same group bootstrap, stratified by class
(B = 10000, seed 0), as the CV summary. Accuracy, balanced accuracy and their CIs therefore come out identical to
those of summary.py and summary_a1.py: the script checks this before writing.

Writes into this folder:
- metrics_a3.csv: per configuration (9 from the CV and 2 with the AGRIFOLD recipe) accuracy, balanced accuracy,
  macro-F1 and weighted F1 with CI, misclassified healthy images, recall per class;
- differences_a3.csv: paired differences (SCAFFOLD - FedAvg, federated - centralised) for each metric, including
  the recall of all classes, with CI;
- per_client.csv: accuracy and balanced accuracy on the held-out images of each client, with bootstrap CI by
  groups within the client;
- differences_client.csv: SCAFFOLD - FedAvg and SCAFFOLD - centralised per client, paired.
Everything on two image sets, as in the CV: all held-out images and only those of test quality.

Usage, from the repository root:  python training/paper/metrics_a3.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TRAINING, "a1_recipe"))
import summary_a1 as a1  # noqa: E402  (also imports the CV summary)

rp = a1.rp
CLASSES, K = rp.CLASSES, rp.K
CV = rp.CV
SUBSETS = {"All held-out images": None, "Test quality only": "test_quality"}
METRICS = ["acc", "f1_weighted", "f1_macro", "bacc"] + [f"recall_{c}" for c in CLASSES]
BACKBONE = ["DINOv2", "ConvNeXt", "VGG16-ECA"]
COMPARISONS = ([(f"{b} SCAFFOLD", f"{b} FedAvg") for b in BACKBONE]
             + [("VGG16-ECA SCAFFOLD, AGRIFOLD recipe", "VGG16-ECA FedAvg, AGRIFOLD recipe")]
             + [(f"{b} SCAFFOLD", f"{b} centralised") for b in BACKBONE]
             + [(f"{b} FedAvg", f"{b} centralised") for b in BACKBONE])


def load(A):
    """{config: array of the predicted classes, in the order of A}: 9 CV configurations and 2 from A1."""
    pred = {}
    runs = rp.read_run()
    assert not runs.duplicated(["config", "fold"]).any()
    for config, r in runs.groupby("config", sort=False):
        assert sorted(r.fold) == list(range(rp.N_FOLD)), config
        pred[config] = pd.concat([pd.read_csv(p, usecols=["sha256", "label", "pred"]) for p in r.pred])
    for a, s, ric in a1.CONFIG:
        if ric != "agrifold":
            continue
        dirs = [a1.find(a, s, ric, k) for k in range(rp.N_FOLD)]
        assert all(dirs), (a, s)
        pred[a1.label(a, s, ric)] = pd.concat(
            [pd.read_csv(os.path.join(d, "eval_test", "predictions.csv"), usecols=["sha256", "label", "pred"])
             for d in dirs])
    out = {}
    for k, T in pred.items():
        T = T.set_index("sha256")
        assert not T.index.duplicated().any() and set(T.index) == set(A.sha256), k
        assert (T.label.loc[A.sha256].to_numpy() == A.label.to_numpy()).all(), k
        out[k] = T.pred.loc[A.sha256].map(CLASSES.index).to_numpy()
    assert len(out) == 11, sorted(out)
    return out


def counts(g, G, y, p):
    """Per group and class: true, correct and predicted images."""
    N, TP, PR = (np.zeros((G, K), dtype=np.float32) for _ in range(3))
    np.add.at(N, (g, y), 1)
    np.add.at(TP, (g, y), (p == y).astype(np.float32))
    np.add.at(PR, (g, p), 1)
    return N, TP, PR


def stat(N, TP, PR):
    """Metrics from per-class counts (last dimension). F1 only over the classes present, as in summary.py."""
    n = N.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.where(N > 0, TP / N, np.nan)
        f1 = np.where(N > 0, 2 * TP / (N + PR), np.nan)
    d = {"acc": TP.sum(-1) / n, "bacc": np.nanmean(rec, -1), "f1_macro": np.nanmean(f1, -1),
         "f1_weighted": np.nansum(np.nan_to_num(N * f1), -1) / n}
    d.update({f"recall_{c}": rec[..., i] for i, c in enumerate(CLASSES)})
    return d


def analyse(A, P, name):
    """Metrics and differences on a set of images. Same weights as summary.py (weights_groups, seed 0)."""
    y = A.label.map(CLASSES.index).to_numpy()
    g, G, W = rp.weights_groups(A.split_group.to_numpy(), y, np.random.default_rng(rp.SEED))
    point, boot = {}, {}
    for k, p in P.items():
        N, TP, PR = counts(g, G, y, p)
        point[k] = stat(*(x.sum(0, dtype=np.float64) for x in (N, TP, PR)))
        boot[k] = stat(W @ N, W @ TP, W @ PR)
    met = []
    for k in P:
        r = {"subset": name, "config": k, "n": len(y), "healthy_wrong": int(((y == 0) & (P[k] != 0)).sum())}
        for m in METRICS:
            r[m] = float(point[k][m])
            if not m.startswith("recall_"):
                r[f"{m}_lo"], r[f"{m}_hi"] = rp.ic(boot[k][m])
        met.append(r)
    dif = []
    for a, b in COMPARISONS:
        for m in METRICS:
            d = boot[a][m] - boot[b][m]
            lo, hi = rp.ic(d[~np.isnan(d)])
            dif.append({"subset": name, "comparison": f"{a} − {b}", "first": a, "second": b, "metric": m,
                        "diff": float(point[a][m] - point[b][m]), "lo": lo, "hi": hi})
    return pd.DataFrame(met), pd.DataFrame(dif)


def per_client(A, P, name):
    """Accuracy and balanced accuracy per client, CI from the group bootstrap within the client; paired differences."""
    rows, difs = [], []
    for cl, Ac in A.groupby("fl_client", sort=False):
        idx = Ac.index.to_numpy()
        y = Ac.label.map(CLASSES.index).to_numpy()
        g, G, W = rp.weights_groups(Ac.split_group.to_numpy(), y, np.random.default_rng(rp.SEED))
        point, boot = {}, {}
        for k, p in P.items():
            N, TP, PR = counts(g, G, y, p[idx])
            point[k] = stat(*(x.sum(0, dtype=np.float64) for x in (N, TP, PR)))
            boot[k] = stat(W @ N, W @ TP, W @ PR)
            r = {"subset": name, "client": cl, "config": k, "n": len(y),
                 "n_rare": int(np.isin(y, [CLASSES.index(c) for c in rp.RARE]).sum()),
                 "classes": int((N.sum(0) > 0).sum()), "correct": int((p[idx] == y).sum())}
            for m in ("acc", "bacc"):
                r[m] = float(point[k][m])
                r[f"{m}_lo"], r[f"{m}_hi"] = rp.ic(boot[k][m])
            rows.append(r)
        for a, b in COMPARISONS:
            if "AGRIFOLD" in a:
                continue
            ok_a, ok_b = P[a][idx] == y, P[b][idx] == y
            r = {"subset": name, "client": cl, "comparison": f"{a} − {b}", "n": len(y),
                 "only_first": int((ok_a & ~ok_b).sum()), "only_second": int((~ok_a & ok_b).sum())}
            for m in ("acc", "bacc"):
                r[f"d_{m}"] = float(point[a][m] - point[b][m])
                r[f"d_{m}_lo"], r[f"d_{m}_hi"] = rp.ic(boot[a][m] - boot[b][m])
            difs.append(r)
    return pd.DataFrame(rows), pd.DataFrame(difs)


def check(met):
    """Accuracy, balanced accuracy and CIs must match summary.py (CV) and summary_a1.py (A1)."""
    cv = pd.read_csv(os.path.join(CV, "metrics.csv")).set_index(["subset", "config"])
    m = met.set_index(["subset", "config"])
    common = cv.index.intersection(m.index)
    assert len(common) == 18, len(common)
    for c in ("acc", "acc_lo", "acc_hi", "bacc", "bacc_lo", "bacc_hi"):
        assert np.allclose(m.loc[common, c], cv.loc[common, c], atol=1e-9), c
    assert np.allclose(m.loc[common, "f1_macro"], cv.loc[common, "f1"], atol=1e-6)
    a = pd.read_csv(os.path.join(a1.HERE, "metrics_a1.csv")).set_index("config")
    t = m.xs("All held-out images").loc[a.index]
    for c in ("acc", "acc_lo", "acc_hi", "bacc", "bacc_lo", "bacc_hi", "f1_macro", "f1_weighted"):
        assert np.allclose(t[c], a[c], atol=6e-6), c  # metrics_a1.csv is rounded to 5 decimals
    return len(common) + len(a)


def main():
    A0 = pd.read_csv(os.path.join(CV, "assignment.csv"))
    P0 = load(A0)
    met, dif, pc, dc = [], [], [], []
    for name, col in SUBSETS.items():
        sel = A0[col].to_numpy() if col else np.ones(len(A0), bool)
        A = A0[sel].reset_index(drop=True)
        P = {k: v[sel] for k, v in P0.items()}
        m, d = analyse(A, P, name)
        c, e = per_client(A, P, name)
        met.append(m), dif.append(d), pc.append(c), dc.append(e)
    met, dif, pc, dc = (pd.concat(x, ignore_index=True) for x in (met, dif, pc, dc))
    n_ok = check(met)
    met.round(6).to_csv(os.path.join(HERE, "metrics_a3.csv"), index=False)
    dif.round(6).to_csv(os.path.join(HERE, "differences_a3.csv"), index=False)
    pc.round(6).to_csv(os.path.join(HERE, "per_client.csv"), index=False)
    dc.round(6).to_csv(os.path.join(HERE, "differences_client.csv"), index=False)

    all_images = "All held-out images"
    print(f"check against the CV and A1 summaries: {n_ok} identical rows\n")
    d = dif[(dif.subset == all_images) & dif.comparison.str.contains("SCAFFOLD − .* FedAvg")]
    d = d.assign(v=[f"{a:+.3f} [{b:+.3f}, {c:+.3f}]" for a, b, c in d[["diff", "lo", "hi"]].to_numpy()])
    print("SCAFFOLD − FedAvg per metric (all images):")
    print(d.pivot(index="metric", columns="comparison", values="v").reindex(METRICS).to_string(), "\n")
    e = dc[(dc.subset == all_images) & dc.comparison.str.contains("SCAFFOLD − .* FedAvg") & ~dc.comparison.str.contains("AGRI")]
    e = e.assign(v=[f"{a:+.3f} [{b:+.3f}, {c:+.3f}] {s}/{t}" for a, b, c, s, t in
                    e[["d_acc", "d_acc_lo", "d_acc_hi", "only_first", "only_second"]].to_numpy()])
    order = A0.fl_client.value_counts().index
    print("SCAFFOLD − FedAvg per client, accuracy (correct only for SCAFFOLD / correct only for FedAvg):")
    print(e.pivot(index="client", columns="comparison", values="v").reindex(order).to_string())
    print("\nwritten to", HERE)


if __name__ == "__main__":
    main()
