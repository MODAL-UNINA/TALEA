#!/usr/bin/env python3
"""Summary of the robustness checks.

    python training/robustness/summary_robustness.py --dry-run     # dry run on synthetic data, temporary folder
    python training/robustness/summary_robustness.py --verify  # which runs are there, no metrics
    python training/robustness/summary_robustness.py             # real numbers for the complete parts

Parts: A fair comparison, B random split versus groups, C client partition, D leave one source out,
E diseases outside the 6. A part is analysed only when all its runs have finished; the others are reported as
pending. CPU only; does not write into the run folders. Measures and tests as in the CV (functions of
cv_runs/summary.py): paired group bootstrap stratified by class, 10 000 resamples, seed 0; exact McNemar on
the 249 images of the rare classes; Wilson for proportions.

Operational choices:
- A, choice of lr and mu: minimum val loss at the best round (history.csv), mean over seeds 42 and 1; on a tie,
  the lowest lr. The phase 2 runs (mu, folds, partial participation) are recognised by their configuration
  (strategy, lr, mu, fold, clients per round), not by name. For FedAvg on the folds, if the chosen lr is 5e-5
  the CV runs are used, as specified in advance.
- Outcome of each comparison of SCAFFOLD against FedAvg (or FedProx): as for the main question of the CV,
  «confirmed» if the balanced-accuracy difference has its CI above zero and McNemar on the rare classes gives
  p < 0.05 in favour of SCAFFOLD.
- B: a test image counts as having a «twin in train» if its group has at least one image in train.
- C, predictions: P1 «holds with 12 clients» = CI of the balanced-accuracy difference above zero; P2 «shrinks
  with the rare classes in iNaturalist» = difference (point estimate) smaller than with the 10 original clients;
  P3 «grows as alpha decreases» = differences ordered alpha 0.1 > 0.5 > 1.0. «The advantage disappears» =
  «non confirmed». For B and C the difference between the differences (variant - original) is also reported,
  as descriptive.
- D: accuracy on the learnable classes with Wilson; comparison with the CV on the same images.
- E: AUROC = probability that a known image has higher confidence than an unknown one (ties = 1/2), on the
  known test images and, descriptively, on the known images with the same host as the unknown ones only.
  Threshold = 5th percentile of the confidence on the known val images. «Host with a single class» = only one
  possible class among those kept.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import tempfile
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
RUNS = os.path.join(TRAINING, "runs")
sys.path[:0] = [os.path.join(TRAINING, "cv_runs"), TRAINING]
import summary as rp  # noqa: E402
from data import HOSTS_BY_CLASS, KNOWN_HOSTS  # noqa: E402

CV = os.path.join(TRAINING, "cv")
CLASSES, RARE, NF = rp.CLASSES, rp.RARE, rp.N_FOLD
ARCH = "dinov2_vits14"
LR_GRID = ["2e-5", "5e-5", "1e-4", "2e-4"]
MU_OTHERS = [0.001, 0.1, 0.9]
CLIENT = ["applescabfds", "bugwood", "diamos", "further_sources", "inaturalist", "nzdl", "peach", "plantdoc",
          "plantseg", "roboflow_kiwi"]
VARIANTS = ["12client", "rare_in_inat", "dir1.0", "dir0.5", "dir0.1"]
NAME_VAR = {"12client": "12 client", "rare_in_inat": "rare in iNaturalist", "dir1.0": "Dirichlet α 1,0",
            "dir0.5": "Dirichlet α 0,5", "dir0.1": "Dirichlet α 0,1"}


# ------------------------------------------------------------------ reading the runs
def complete(d, excluded=False):
    f = ["config.json", "history.csv", os.path.join("eval_test", "predictions.csv"),
         os.path.join("eval_val", "predictions.csv")] + ([os.path.join("eval_excluded", "predictions.csv")] if excluded else [])
    return all(os.path.exists(os.path.join(d, x)) for x in f)


def single(dirs, chi):
    assert len(dirs) <= 1, f"more than one complete run for {chi}: {dirs}"
    return dirs[0] if dirs else None


def per_name(name, excluded=False):
    return single([d for d in glob.glob(os.path.join(RUNS, f"*_{ARCH}_{name}")) if complete(d, excluded)], name)


def cv_run(strat, k):
    return single([d for d in glob.glob(os.path.join(RUNS, f"*_{ARCH}_cv_f{k}_{strat}_*")) if complete(d)],
                 f"CV {strat} fold {k}")


def cfg_of(d):
    return json.load(open(os.path.join(d, "config.json")))


def strategy(c):
    return (c.get("fl") or {}).get("strategy") or "central"


def fold_of(c):
    sf = c.get("split_file")
    if not sf:
        return None
    m = re.search(r"cv/fold(\d)\.csv$", sf)
    return int(m.group(1)) if m else -1


def conf_ok(c, strat, lr, fold, mu=None, cpr=None, seed=None, cvu=None):
    """Run of this block with the standard partition (10 clients, plantseg and further_sources merges, 7 classes)."""
    fl = c.get("fl") or {}
    n_cl = len(fl.get("clients") or [])
    k_round = fl.get("clients_per_round") or n_cl
    mu_run = fl.get("mu") if fl.get("mu") is not None else c.get("mu")
    return (strategy(c) == strat and abs(c["lr"] - lr) < 1e-12 and fold_of(c) == fold
            and (mu is None or abs(mu_run - mu) < 1e-12) and not c.get("client_file")
            and len(c.get("merge") or []) == 2 and len(c["classes"]) == len(CLASSES)
            and (k_round == n_cl if cpr is None else k_round == cpr) and (seed is None or c["seed"] == seed)
            and (cvu is None or fl.get("scaffold_cv_update") == cvu))


def b2_complete():
    return [(d, cfg_of(d)) for d in glob.glob(os.path.join(RUNS, f"*_{ARCH}_b2_*")) if complete(d)]


def search(b2, chi, **kw):
    return single([d for d, c in b2 if conf_ok(c, **kw)], chi)


def val_loss(d):
    return float(pd.read_csv(os.path.join(d, "history.csv")).val_loss.min())


MB = {"dinov2_vits14": 88}


def info_run(config, k, d):
    """Best round and traffic per client up to the best model (GB), as in the CV; with partial participation
    the mean traffic per client is scaled by K/N."""
    c, h = cfg_of(d), pd.read_csv(os.path.join(d, "history.csv"))
    best = h.loc[h.val_loss.idxmin()]
    s = strategy(c)
    fl = c.get("fl") or {}
    n_cl = len(fl.get("clients") or []) or None
    k_r = fl.get("clients_per_round") or n_cl
    traf = None if s == "central" else MB[c["arch"]] * (2 if s == "scaffold" else 1) * int(best.epoch) * k_r / n_cl / 1000
    return dict(config=config, fold=k, run=os.path.basename(d), best=int(best.epoch), done=len(h),
                val_loss=float(best.val_loss), traffic_gb=traf)


def subset(A, dirs):
    """Predictions of the 5 test sets pooled, in the order of A; None if a fold is missing."""
    if dirs is None or any(d is None for d in dirs):
        return None
    T = pd.concat([pd.read_csv(os.path.join(d, "eval_test", "predictions.csv"), usecols=["sha256", "label", "pred"])
                   for d in dirs]).set_index("sha256")
    assert not T.index.duplicated().any() and set(T.index) == set(A.sha256), dirs
    assert (T.label.loc[A.sha256].to_numpy() == A.label.to_numpy()).all(), dirs
    return T.pred.loc[A.sha256].map(CLASSES.index).to_numpy()


def load(A):
    """Reads everything available. Returns pooled predictions, lr table, data of D and E."""
    b2 = b2_complete()
    P, missing, runs = {}, {}, []

    def put(name, dirs, part):
        P[name] = subset(A, dirs)
        if P[name] is None:
            missing.setdefault(part, []).append(name)
        else:
            runs.extend(info_run(name, k, d) for k, d in enumerate(dirs))

    for s, name in (("scaffold", "SCAFFOLD (CV)"), ("fedavg", "FedAvg (CV)"), ("central", "centralised (CV)")):
        put(name, [cv_run(s, k) for k in range(NF)], "CV")
    # A: choice of lr and mu on the current split
    rows = []
    for strat in ("fedavg", "fedprox"):
        for lr in LR_GRID:
            for seed in (42, 1):
                d = per_name(f"b2_A1_{strat}_lr{lr}_seed{seed}")
                rows.append(dict(strategy=strat, lr=float(lr), mu=0.01 if strat == "fedprox" else None, seed=seed,
                                  val_loss=val_loss(d) if d else np.nan))
    lr_tab = pd.DataFrame(rows)
    choice = choose(lr_tab)
    if choice.get("lr_fedprox") is not None:
        for mu in MU_OTHERS:
            for seed in (42, 1):
                d = search(b2, f"FedProx mu {mu}", strat="fedprox", lr=choice["lr_fedprox"], fold=None, mu=mu, seed=seed)
                lr_tab.loc[len(lr_tab)] = dict(strategy="fedprox", lr=choice["lr_fedprox"], mu=mu, seed=seed,
                                               val_loss=val_loss(d) if d else np.nan)
        choice = choose(lr_tab)
    if choice.get("complete"):
        lf, lp, mp = choice["lr_fedavg"], choice["lr_fedprox"], choice["mu_fedprox"]
        put("FedAvg with its own lr", [cv_run("fedavg", k) if abs(lf - 5e-5) < 1e-12 else
                                       search(b2, "FedAvg fold", strat="fedavg", lr=lf, fold=k) for k in range(NF)], "A")
        put("FedProx with its own lr and μ", [search(b2, "FedProx fold", strat="fedprox", lr=lp, fold=k, mu=mp)
                                         for k in range(NF)], "A")
        put("SCAFFOLD, 5 client a round", [search(b2, "SCAFFOLD pp", strat="scaffold", lr=5e-5, fold=k, cpr=5,
                                                   cvu="w_total") for k in range(NF)], "A")
        put("FedAvg, 5 client a round", [search(b2, "FedAvg pp", strat="fedavg", lr=lf, fold=k, cpr=5)
                                           for k in range(NF)], "A")
    else:
        missing.setdefault("A", []).append("choice of lr and μ")
    # B
    for s, name in (("central", "centralised"), ("scaffold", "SCAFFOLD"), ("fedavg", "FedAvg")):
        put(f"{name}, random split", [per_name(f"b2_B_{s}_fc{k}") for k in range(NF)], "B")
    # C
    for v in VARIANTS:
        for s, name in (("scaffold", "SCAFFOLD"), ("fedavg", "FedAvg")):
            put(f"{name}, {NAME_VAR[v]}", [per_name(f"b2_C_{v}_{s}_f{k}") for k in range(NF)], "C")
    # D
    D = {}
    for c in CLIENT:
        sp = pd.read_csv(os.path.join(HERE, f"loso_{c}.csv"))
        data = {"split": sp}
        for s in ("scaffold", "central"):
            d = per_name(f"b2_D_{s}_without_{c}")
            data[s] = pd.read_csv(os.path.join(d, "eval_test", "predictions.csv")) if d else None
            if d is None:
                missing.setdefault("D", []).append(f"{s} without {c}")
            else:
                runs.append(info_run(f"D {s} without {c}", None, d))
        D[c] = data
    # E
    E = {}
    for removed in CLASSES[1:]:
        d = per_name(f"b2_E_without_{removed}", excluded=True)
        if d is None:
            missing.setdefault("E", []).append(f"without {removed}")
            E[removed] = None
            continue
        runs.append(info_run(f"E without {removed}", None, d))
        E[removed] = {s: pd.read_csv(os.path.join(d, f"eval_{s}", "predictions.csv")) for s in ("val", "test", "excluded")}
    return P, lr_tab, choice, D, E, missing, pd.DataFrame(runs)


def choose(lr_tab):
    """lr of FedAvg and of FedProx (mu 0.01), then the (lr, mu) pair of FedProx: mean val loss over the 2 seeds."""
    out = {}
    for strat in ("fedavg", "fedprox"):
        t = lr_tab[(lr_tab.strategy == strat) & ((lr_tab.mu == 0.01) | lr_tab.mu.isna())]
        if t.val_loss.isna().any():
            continue
        m = t.groupby("lr").val_loss.mean()
        out[f"lr_{strat}"] = float(m[m == m.min()].index.min())
    t = lr_tab[lr_tab.strategy == "fedprox"]
    if out.get("lr_fedprox") is not None and len(t) == len(LR_GRID) * 2 + len(MU_OTHERS) * 2 and not t.val_loss.isna().any():
        m = t.groupby(["lr", "mu"]).val_loss.mean()
        out["mu_fedprox"] = float(m.idxmin()[1])
        out["lr_fedprox"] = float(m.idxmin()[0])
        out["complete"] = "lr_fedavg" in out
    return out


# ------------------------------------------------------------------ synthetic data for --dry-run
def fake(A):
    rng = np.random.default_rng(7)
    y = A.label.map(CLASSES.index).to_numpy()
    rare = np.isin(y, [CLASSES.index(c) for c in RARE])

    def f(err, err_rare):
        e = np.where(rare, err_rare, err)
        return np.where(rng.random(len(y)) < e, (y + 1) % len(CLASSES), y)

    P = {"SCAFFOLD (CV)": f(0.06, 0.15), "FedAvg (CV)": f(0.065, 0.40), "centralised (CV)": f(0.05, 0.12),
         "FedAvg with its own lr": f(0.06, 0.35), "FedProx with its own lr and μ": f(0.06, 0.33),
         "SCAFFOLD, 5 client a round": f(0.07, 0.2), "FedAvg, 5 client a round": f(0.08, 0.45),
         "centralised, random split": f(0.03, 0.08), "SCAFFOLD, random split": f(0.035, 0.1),
         "FedAvg, random split": f(0.04, 0.3)}
    for v, (es, ef) in zip(VARIANTS, ((0.15, 0.40), (0.12, 0.2), (0.1, 0.2), (0.12, 0.35), (0.15, 0.6))):
        P[f"SCAFFOLD, {NAME_VAR[v]}"], P[f"FedAvg, {NAME_VAR[v]}"] = f(0.06, es), f(0.065, ef)
    rows = [dict(strategy=s, lr=float(lr), mu=0.01 if s == "fedprox" else None, seed=sd,
                  val_loss=0.2 + 0.05 * abs(i - 1) + rng.normal(0, 0.005))
             for s in ("fedavg", "fedprox") for i, lr in enumerate(LR_GRID) for sd in (42, 1)]
    rows += [dict(strategy="fedprox", lr=5e-5, mu=mu, seed=sd, val_loss=0.21 + rng.normal(0, 0.01))
              for mu in MU_OTHERS for sd in (42, 1)]
    lr_tab = pd.DataFrame(rows)
    D = {}
    for c in CLIENT:
        sp = pd.read_csv(os.path.join(HERE, f"loso_{c}.csv"))
        te = A[A.sha256.isin(sp[sp.split == "test"].sha256)]
        yy = te.label.map(CLASSES.index).to_numpy()
        D[c] = {"split": sp}
        for s, e in (("scaffold", 0.2), ("central", 0.18)):
            p = np.where(rng.random(len(te)) < e, (yy + 2) % len(CLASSES), yy)
            D[c][s] = pd.DataFrame(dict(sha256=te.sha256, label=te.label, pred=[CLASSES[i] for i in p]))
    E = {}
    for removed in CLASSES[1:]:
        kept = [c for c in CLASSES if c != removed]
        unk = A[A.label == removed]
        kn = A[(A.label != removed)].sample(450, random_state=0)
        E[removed] = {"val": pd.DataFrame({f"p_{kept[0]}": rng.beta(9, 1, 300)}),
                    "test": pd.DataFrame({"host": kn.host.to_numpy(), f"p_{kept[0]}": rng.beta(9, 1, len(kn))}),
                    "excluded": pd.DataFrame(dict(host=unk.host.to_numpy(), confidence=rng.beta(3, 2, len(unk)),
                                                 pred=rng.choice(kept, len(unk))))}
    return P, lr_tab, choose(lr_tab), D, E, {}, pd.DataFrame()


# ------------------------------------------------------------------ analysis
def outcome_cv(r):
    c1 = r["d_bacc_lo"] > 0
    c2 = r["p_mcnemar_rare"] < 0.05 and r["rare_only_first"] > r["rare_only_second"]
    return "confirmed" if c1 and c2 else "partial" if c1 or c2 else "not confirmed"


class Boot:
    def __init__(self, A, P):
        self.y = A.label.map(CLASSES.index).to_numpy()
        self.rare = np.isin(self.y, [CLASSES.index(c) for c in RARE])
        self.g, self.G, self.W = rp.weights_groups(A.split_group.to_numpy(), self.y, np.random.default_rng(rp.SEED))
        self.P, self.B = P, {}

    def b(self, k):
        if k not in self.B:
            self.B[k] = rp.boot(self.g, self.G, self.W, self.y, self.P[k])
        return self.B[k]

    def m(self, k):
        return rp.metrics(self.y, self.P[k])

    def comparison(self, a, b, part, name=None):
        y, ok_a, ok_b = self.y, self.P[a] == self.y, self.P[b] == self.y
        sa, sb = int((ok_a & ~ok_b)[self.rare].sum()), int((~ok_a & ok_b)[self.rare].sum())
        r = dict(part=part, comparison=name or f"{a} − {b}", d_acc=ok_a.mean() - ok_b.mean(),
                 d_bacc=self.m(a)["bacc"] - self.m(b)["bacc"], rare_only_first=sa, rare_only_second=sb,
                 p_mcnemar_rare=rp.mcnemar(sa, sb))
        r["d_acc_lo"], r["d_acc_hi"] = rp.ic(self.b(a)[0] - self.b(b)[0])
        r["d_bacc_lo"], r["d_bacc_hi"] = rp.ic(self.b(a)[1] - self.b(b)[1])
        r["outcome"] = outcome_cv(r)
        return r

    def dd(self, a1, b1, a2, b2, i=1):
        """Difference between differences (a1 − b1) − (a2 − b2), i: 0 accuracy, 1 balanced accuracy."""
        k = "acc" if i == 0 else "bacc"
        oss = (self.m(a1)[k] - self.m(b1)[k]) - (self.m(a2)[k] - self.m(b2)[k])
        return oss, *rp.ic((self.b(a1)[i] - self.b(b1)[i]) - (self.b(a2)[i] - self.b(b2)[i]))


def ready(P, *names):
    return all(P.get(n) is not None for n in names)


def twins(A):
    """B: for each random fold, test images with an image of the same group in train."""
    rows = []
    for k in range(NF):
        f = pd.read_csv(os.path.join(HERE, f"random_fold{k}.csv")).merge(A[["sha256", "split_group"]], on="sha256")
        g_train = set(f[f.split == "train"].split_group)
        te = f[f.split == "test"]
        rows.append(dict(fold=k, test=len(te), with_twin_in_train=int(te.split_group.isin(g_train).sum()),
                          groups_broken=int(te[te.split_group.isin(g_train)].split_group.nunique())))
    return pd.DataFrame(rows)


def analyse_D(A, D, P):
    rows, rec = [], []
    ycv = A.set_index("sha256").label
    for c, data in D.items():
        sp = data["split"]
        learnable = set(A[A.sha256.isin(sp[sp.split == "train"].sha256)].label)
        te = sp[sp.split == "test"].sha256
        for s, cvn in (("scaffold", "SCAFFOLD (CV)"), ("central", "centralised (CV)")):
            t = data.get(s)
            if t is None:
                continue
            assert set(t.sha256) == set(te), f"D {s} without {c}: test images differ from the split file"
            ok = t.label.isin(learnable)
            k, n = int((t.label == t.pred)[ok].sum()), int(ok.sum())
            lo, hi = rp.wilson(k, n)
            r = dict(client=c, model="SCAFFOLD, 9 client" if s == "scaffold" else "centralised", images=len(t),
                     learnable=n, accuracy=k / n if n else np.nan, lo=lo, hi=hi,
                     not_learnable=int((~ok).sum()),
                     classes_not_learnable=",".join(sorted(set(t.label[~ok]))),
                     predicted_not_learnable=",".join(f"{p}:{v}" for p, v in t.pred[~ok].value_counts().items()))
            if P.get(cvn) is not None:
                pcv = pd.Series(P[cvn], index=A.sha256).loc[t.sha256[ok]]
                r["accuracy_CV_same_images"] = float((pcv.to_numpy() == ycv.loc[t.sha256[ok]].map(CLASSES.index).to_numpy()).mean()) if n else np.nan
            rows.append(r)
            for cl, g in t[ok].groupby("label"):
                rec.append(dict(client=c, model=r["model"], class_name=cl, n=len(g), recall=float((g.pred == cl).mean())))
    return pd.DataFrame(rows), pd.DataFrame(rec)


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    d = np.subtract.outer(np.asarray(pos, float), np.asarray(neg, float))
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def n_possible(host, kept):
    if host not in KNOWN_HOSTS:
        return len(kept)
    return sum(1 for c in kept if c not in HOSTS_BY_CLASS or host in HOSTS_BY_CLASS[c])


def analyse_E(E):
    rows = []
    for removed, data in E.items():
        if data is None:
            continue
        kept = [c for c in CLASSES if c != removed]
        conf = lambda df: df[[c for c in df.columns if c.startswith("p_")]].max(1).to_numpy()  # noqa: E731
        cv, ct = conf(data["val"]), conf(data["test"])
        unk = data["excluded"]
        cu = unk.confidence.to_numpy()
        threshold = float(np.percentile(cv, 5))
        same = data["test"].host.isin(HOSTS_BY_CLASS.get(removed, set())).to_numpy()
        only_one = np.array([n_possible(h, kept) == 1 for h in unk.host.fillna("")])
        acc = unk[cu >= threshold]
        k_r, n_u = int((cu < threshold).sum()), len(cu)
        rows.append(dict(class_removed=removed, unknown=n_u, note_test=len(ct), auroc=auroc(ct, cu),
                          auroc_same_host=auroc(ct[same], cu), note_same_host=int(same.sum()),
                          threshold=threshold, rejected=k_r / n_u, rejected_lo=rp.wilson(k_r, n_u)[0],
                          rejected_hi=rp.wilson(k_r, n_u)[1], note_test_rejected=float((ct < threshold).mean()),
                          host_with_one_only_class=int(only_one.sum()),
                          accepted_as=",".join(f"{p}:{v}" for p, v in acc.pred.value_counts().items())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    A = pd.read_csv(os.path.join(CV, "assignment.csv"))
    P, lr_tab, choice, D, E, missing, runs = fake(A) if args.dry_run else load(A)
    if args.verify:
        print("lr choice:", choice or "not yet possible")
        for part in ("CV", "A", "B", "C", "D", "E"):
            m = missing.get(part, [])
            print(f"{part}: {'complete' if not m else f'missing {len(m)}: ' + '; '.join(m[:6]) + (' …' if len(m) > 6 else '')}")
        return
    out = tempfile.mkdtemp(prefix="block2_dry_run_") if args.dry_run else HERE
    bt = Boot(A, P)
    md = [f"# Robustness checks: summary{' (DRY RUN, fake data)' if args.dry_run else ''}", "",
          f"Computed on {time.strftime('%d/%m/%Y %H:%M')}. "
          f"Predictions pooled over the 5 folds: {len(A)} images, {int(bt.rare.sum())} of rare classes.", ""]
    comparisons, metrics = [], {}
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    f3 = lambda v, lo, hi: f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"  # noqa: E731

    def tab_comparisons(rows):
        t = pd.DataFrame(rows)
        return pd.DataFrame({"Δ accuracy": [f3(*x) for x in t[["d_acc", "d_acc_lo", "d_acc_hi"]].to_numpy()],
                             "Δ balanced": [f3(*x) for x in t[["d_bacc", "d_bacc_lo", "d_bacc_hi"]].to_numpy()],
                             "rare: first only / second only": [f"{a} / {b}" for a, b in
                                                                      t[["rare_only_first", "rare_only_second"]].to_numpy()],
                             "p McNemar (rare)": t.p_mcnemar_rare.map("{:.4f}".format).tolist(),
                             "outcome": t.outcome.tolist()},
                            index=t.comparison.tolist()).to_string()

    # ---- A
    md += ["## A. Fair comparison of federated methods", ""]
    lt = lr_tab.groupby(["strategy", "lr", "mu"], dropna=False).val_loss.agg(["mean", "count"]).round(4)
    md += ["Choice of lr (and of μ for FedProx) on the current split, mean val loss over seeds 42 and 1:", "", "```",
           lt.to_string(), "```", "",
           f"Chosen: FedAvg lr {choice.get('lr_fedavg', 'pending')}; FedProx lr {choice.get('lr_fedprox', 'pending')}, "
           f"μ {choice.get('mu_fedprox', 'pending')}.", ""]
    rA = []
    if ready(P, "SCAFFOLD (CV)", "FedAvg with its own lr"):
        rA.append(bt.comparison("SCAFFOLD (CV)", "FedAvg with its own lr", "A"))
        md.append(f"**A2 holds in the fair comparison: {'sì' if rA[-1]['outcome'] == 'confirmed' else 'no'}** "
                  f"(SCAFFOLD against FedAvg with its own lr, full participation: {rA[-1]['outcome']}).")
    else:
        md.append("**Outcome: pending** (the runs of FedAvg with its own lr on the folds are missing).")
    for a, b in (("SCAFFOLD (CV)", "FedProx with its own lr and μ"), ("SCAFFOLD, 5 client a round", "FedAvg, 5 client a round")):
        if ready(P, a, b):
            rA.append(bt.comparison(a, b, "A"))
    if rA:
        md += ["", "```", tab_comparisons(rA), "```"]
    md.append("")
    comparisons += rA

    # ---- B
    md += ["## B. Random split by photo versus group split", ""]
    gm = twins(A)
    md += [f"Test images with a twin (same group) in train, random folds: {int(gm.with_twin_in_train.sum())} "
           f"out of {int(gm.test.sum())} ({gm.with_twin_in_train.sum() / gm.test.sum():.1%}); groups split between train "
           f"and test: {int(gm.groups_broken.sum())}.", ""]
    pairs_B = [("centralised, random split", "centralised (CV)"), ("SCAFFOLD, random split", "SCAFFOLD (CV)"),
                ("FedAvg, random split", "FedAvg (CV)")]
    if all(ready(P, a, b) for a, b in pairs_B):
        rB = [{**bt.comparison(a, b, "B"), "outcome": "—"} for a, b in pairs_B]
        ok = [r["d_acc_lo"] > 0 for r in rB[:2]]
        md.append(f"**A3, first part: {'confirmed' if any(ok) else 'not confirmed'}** (Δ accuracy random − "
                  f"groups with CI above zero: centralised {'sì' if ok[0] else 'no'}, SCAFFOLD {'sì' if ok[1] else 'no'}). "
                  "Here the «outcome» column does not apply: only Δ accuracy counts.")
        g_cas = bt.comparison("SCAFFOLD, random split", "FedAvg, random split", "B", "SCAFFOLD − FedAvg, random split")
        g_grp = bt.comparison("SCAFFOLD (CV)", "FedAvg (CV)", "B", "SCAFFOLD − FedAvg, grouped split")
        dd = bt.dd("SCAFFOLD, random split", "FedAvg, random split", "SCAFFOLD (CV)", "FedAvg (CV)")
        rB += [g_cas, g_grp]
        md += ["", "```", tab_comparisons(rB), "```", "",
               f"Gap SCAFFOLD − FedAvg in balanced accuracy, random minus groups (descriptive): {f3(*dd)}.", ""]
        comparisons += rB
    else:
        md += ["**Pending.**", ""]

    # ---- C
    md += ["## C. Sensitivity to the client partition", ""]
    if ready(P, "SCAFFOLD (CV)", "FedAvg (CV)"):
        rC = [bt.comparison("SCAFFOLD (CV)", "FedAvg (CV)", "C", "10 original clients (CV)")]
        dd = {}
        for v in VARIANTS:
            a, b = f"SCAFFOLD, {NAME_VAR[v]}", f"FedAvg, {NAME_VAR[v]}"
            if ready(P, a, b):
                rC.append(bt.comparison(a, b, "C", NAME_VAR[v]))
                dd[v] = bt.dd(a, b, "SCAFFOLD (CV)", "FedAvg (CV)")
        if len(rC) == len(VARIANTS) + 1:
            d = {r["comparison"]: r for r in rC}
            p1 = d["12 client"]["d_bacc_lo"] > 0
            p2 = d["rare in iNaturalist"]["d_bacc"] < d["10 original clients (CV)"]["d_bacc"]
            p3 = d["Dirichlet α 0,1"]["d_bacc"] > d["Dirichlet α 0,5"]["d_bacc"] > d["Dirichlet α 1,0"]["d_bacc"]
            md += [f"Predictions written in advance: P1 (the advantage holds with 12 clients) {'sì' if p1 else 'no'}; "
                   f"P2 (it shrinks with the rare classes in iNaturalist) {'sì' if p2 else 'no'}; "
                   f"P3 (it grows as α decreases) {'sì' if p3 else 'no'}."]
            if d["rare in iNaturalist"]["outcome"] == "not confirmed":
                md.append("**The advantage disappears with the rare classes in iNaturalist: the paper states that SCAFFOLD "
                          "protects small clients, not rare classes as such.**")
        else:
            md.append("Variants still incomplete: predictions not evaluated.")
        md += ["", "```", tab_comparisons(rC), "```", "", "Difference between the differences in balanced "
               "accuracy, variant − original (descriptive):", ""] + [f"- {NAME_VAR[v]}: {f3(*x)}" for v, x in dd.items()] + [""]
        comparisons += rC
    else:
        md += ["**Pending** (the CV runs are needed).", ""]

    # ---- D
    md += ["## D. Leave one source out (descriptive)", ""]
    dD, rD = analyse_D(A, D, P)
    if len(dD):
        md += ["Accuracy on the held-out client, only classes learnable from the other clients [Wilson], and in the CV "
               "for the same images (client seen in training):", "", "```",
               dD.drop(columns=["predicted_not_learnable"]).round(3).to_string(index=False), "```", ""]
        dD.to_csv(os.path.join(out, "d_leave_out.csv"), index=False)
        rD.to_csv(os.path.join(out, "d_recall_classes.csv"), index=False)
    if missing.get("D"):
        md += [f"Pending: {len(missing['D'])} runs.", ""]

    # ---- E
    md += ["## E. Diseases outside the 6 (descriptive)", ""]
    dE = analyse_E(E)
    if len(dE):
        md += ["```", dE.round(3).to_string(index=False), "```", ""]
        dE.to_csv(os.path.join(out, "e_outside_the_6.csv"), index=False)
    if missing.get("E"):
        md += [f"Pending: {len(missing['E'])} runs.", ""]

    # ---- metrics of all ready configurations
    rows, rec = [], []
    for k, p in P.items():
        if p is None:
            continue
        m = bt.m(k)
        (alo, ahi), (blo, bhi) = rp.ic(bt.b(k)[0]), rp.ic(bt.b(k)[1])
        rows.append(dict(config=k, acc=m["acc"], acc_lo=alo, acc_hi=ahi, bacc=m["bacc"], bacc_lo=blo, bacc_hi=bhi,
                          f1_macro=m["f1"], healthy_wrong=m["healthy_wrong"],
                          **{f"recall_{c}": m["recall"][i] for i, c in enumerate(CLASSES)}))
        for i, c in enumerate(CLASSES):
            n_c, k_c = int((bt.y == i).sum()), int(((bt.y == i) & (p == i)).sum())
            rec.append(dict(config=k, class_name=c, n=n_c, correct=k_c, recall=k_c / n_c if n_c else np.nan,
                            lo=rp.wilson(k_c, n_c)[0], hi=rp.wilson(k_c, n_c)[1]))
    met = pd.DataFrame(rows)
    if len(met):
        md += ["## Metrics of the ready configurations", "", "```",
               met.set_index("config")[["acc", "acc_lo", "acc_hi", "bacc", "bacc_lo", "bacc_hi", "f1_macro",
                                        "healthy_wrong"] + [f"recall_{c}" for c in RARE]].round(3).to_string(), "```", ""]
    if len(runs):
        md += ["Best round (mean over folds) and traffic per client up to the best model (GB, sum over folds):", "",
               "```", runs.groupby("config", sort=False).agg(best=("best", "mean"), done=("done", "mean"),
                                                             traffic_gb=("traffic_gb", "sum")).round(1).to_string(),
               "```", ""]
        runs.to_csv(os.path.join(out, "per_run.csv"), index=False)
    met.round(5).to_csv(os.path.join(out, "metrics.csv"), index=False)
    pd.DataFrame(rec).round(5).to_csv(os.path.join(out, "recall_classes.csv"), index=False)
    pd.DataFrame(comparisons).round(5).to_csv(os.path.join(out, "comparisons.csv"), index=False)
    lr_tab.to_csv(os.path.join(out, "a_choice_lr.csv"), index=False)
    gm.to_csv(os.path.join(out, "b_twins.csv"), index=False)
    wait = {p: len(m) for p, m in missing.items() if m}
    if wait:
        md += ["Missing runs by part: " + ", ".join(f"{p} {n}" for p, n in wait.items()) + ".", ""]
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
