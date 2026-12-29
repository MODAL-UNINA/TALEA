#!/usr/bin/env python3
"""A1 on the 5 folds: the AGRIFOLD recipe versus the optimised recipe.

    python training/a1_recipe/summary_a1.py --dry-run     # synthetic predictions, temporary folder
    python training/a1_recipe/summary_a1.py --verify  # which runs exist, no metrics
    python training/a1_recipe/summary_a1.py             # real numbers

CPU only. Pools the predictions of the 5 test sets (3161 images) for each configuration and uses the functions of
the CV summary (cv_runs/summary.py): paired group bootstrap stratified by class,
Wilson, exact McNemar on the rare classes. Does not write into the run folders.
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
sys.path.insert(0, os.path.join(TRAINING, "cv_runs"))
import summary as rp  # noqa: E402

CV = os.path.join(TRAINING, "cv")
CLASSES, RARE = rp.CLASSES, rp.RARE
MB = {"dinov2_vits14": 88, "convnext_tiny": 111, "vgg16_eca": 528}
NAME = {"dinov2_vits14": "DINOv2", "convnext_tiny": "ConvNeXt", "vgg16_eca": "VGG16-ECA"}
STRAT = {"scaffold": "SCAFFOLD", "fedavg": "FedAvg"}
LR_AGRIFOLD = 1e-4


def label(arch, strat, recipe):
    return f"{NAME[arch]} {STRAT[strat]}" + (", AGRIFOLD recipe" if recipe == "agrifold" else "")


CONFIG = [(a, s, r) for s in ("scaffold", "fedavg") for a, r in
          (("vgg16_eca", "agrifold"), ("vgg16_eca", "ottimizzata"), ("convnext_tiny", "ottimizzata"),
           ("dinov2_vits14", "ottimizzata"))]


def find(arch, strat, recipe, k):
    """The run of fold k for a configuration, or None if it has not finished yet."""
    pat = f"*_{arch}_a1recipe_f{k}_{strat}_*" if recipe == "agrifold" else f"*_{arch}_cv_f{k}_{strat}_*"
    found = []
    for d in glob.glob(os.path.join(TRAINING, "runs", pat)):
        if not all(os.path.exists(os.path.join(d, f)) for f in ("config.json", "history.csv",
                                                                 os.path.join("eval_test", "predictions.csv"))):
            continue
        cfg = json.load(open(os.path.join(d, "config.json")))
        m = re.search(r"fold(\d)\.csv$", cfg.get("split_file") or "")
        ok = (m and int(m.group(1)) == k and cfg["arch"] == arch and (cfg.get("fl") or {}).get("strategy") == strat
              and (cfg["lr"] == LR_AGRIFOLD and cfg["rounds"] == 100 and not cfg.get("patience"))
              == (recipe == "agrifold"))
        assert ok, f"unexpected configuration in {d}"
        found.append(d)
    assert len(found) <= 1, found
    return found[0] if found else None


def f1_weighted(y, p):
    """F1 weighted by class support, as in the AGRIFOLD tables."""
    tot = 0.0
    for c in range(len(CLASSES)):
        n_c = (y == c).sum()
        if n_c:
            tp, den = ((p == c) & (y == c)).sum(), (p == c).sum() + n_c
            tot += n_c * (2 * tp / den if den else 0.0)
    return float(tot / len(y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    A = pd.read_csv(os.path.join(CV, "assignment.csv"))
    y = A.label.map(CLASSES.index).to_numpy()
    rare = np.isin(y, [CLASSES.index(c) for c in RARE])

    pred, per_fold = {}, []
    if args.dry_run:  # synthetic errors: more with the AGRIFOLD recipe, more for FedAvg on the rare classes
        out = tempfile.mkdtemp(prefix="a1_dry_run_")
        rng = np.random.default_rng(1)
        for a, s, r in CONFIG:
            err = 0.05 + (0.04 if r == "agrifold" else 0) + (0.01 if a == "vgg16_eca" else 0)
            err = np.where(rare, err + (0.3 if s == "fedavg" else 0.1), err)
            pred[label(a, s, r)] = np.where(rng.random(len(A)) < err, (y + 1) % len(CLASSES), y)
    else:
        out = HERE
        missing = []
        for a, s, r in CONFIG:
            parts = []
            for k in range(rp.N_FOLD):
                d = find(a, s, r, k)
                if d is None:
                    missing.append(f"{label(a, s, r)} fold {k}")
                    continue
                h = pd.read_csv(os.path.join(d, "history.csv"))
                best = h.loc[h.val_loss.idxmin()]
                t = pd.read_csv(os.path.join(d, "eval_test", "predictions.csv"), usecols=["sha256", "label", "pred"])
                per_fold.append(dict(config=label(a, s, r), fold=k, run=os.path.basename(d)[:3],
                                     best=int(best.epoch), done=len(h), val_loss=float(best.val_loss),
                                     traffic_gb=MB[a] * (2 if s == "scaffold" else 1) * int(best.epoch) / 1000,
                                     acc=float((t.label == t.pred).mean())))
                parts.append(t)
            if len(parts) == rp.N_FOLD:
                T = pd.concat(parts).set_index("sha256")
                assert not T.index.duplicated().any() and set(T.index) == set(A.sha256), label(a, s, r)
                assert (T.label.loc[A.sha256].to_numpy() == A.label.to_numpy()).all()
                pred[label(a, s, r)] = T.pred.loc[A.sha256].map(CLASSES.index).to_numpy()
        if args.verify or missing:
            print(f"complete configurations: {len(pred)} of {len(CONFIG)}")
            print("missing: " + (", ".join(missing) if missing else "none"))
            if missing and not args.verify:
                sys.exit("analysis not run: some runs are missing")
            return

    # ---- metrics and bootstrap
    g, G, W = rp.weights_groups(A.split_group.to_numpy(), y, np.random.default_rng(rp.SEED))
    Bt = {k: rp.boot(g, G, W, y, p) for k, p in pred.items()}
    met, rec = [], []
    for k, p in pred.items():
        m = rp.metrics(y, p)
        (alo, ahi), (blo, bhi) = rp.ic(Bt[k][0]), rp.ic(Bt[k][1])
        met.append(dict(config=k, acc=m["acc"], acc_lo=alo, acc_hi=ahi, bacc=m["bacc"], bacc_lo=blo, bacc_hi=bhi,
                        f1_macro=m["f1"], f1_weighted=f1_weighted(y, p), healthy_wrong=m["healthy_wrong"],
                        **{f"recall_{c}": m["recall"][i] for i, c in enumerate(CLASSES)}))
        for i, c in enumerate(CLASSES):
            n_c, k_c = int((y == i).sum()), int(((y == i) & (p == i)).sum())
            rec.append(dict(config=k, class_name=c, n=n_c, correct=k_c, recall=k_c / n_c, lo=rp.wilson(k_c, n_c)[0],
                            hi=rp.wilson(k_c, n_c)[1]))
    met, rec = pd.DataFrame(met).set_index("config"), pd.DataFrame(rec)

    def diff(a, b, i):
        """Observed difference a − b (i: 0 accuracy, 1 balanced) and bootstrap interval."""
        col = "acc" if i == 0 else "bacc"
        return met.loc[a, col] - met.loc[b, col], *rp.ic(Bt[a][i] - Bt[b][i])

    eff, outcomes = [], {}
    for s in ("scaffold", "fedavg"):
        vo, va = label("vgg16_eca", s, "ottimizzata"), label("vgg16_eca", s, "agrifold")
        din, cnx = label("dinov2_vits14", s, "ottimizzata"), label("convnext_tiny", s, "ottimizzata")
        for name, a, b in (("recipe (tuned VGG16-ECA − AGRIFOLD)", vo, va),
                           ("backbone (DINOv2 − VGG16-ECA)", din, vo), ("backbone (ConvNeXt − VGG16-ECA)", cnx, vo)):
            for i, metric in ((0, "accuracy"), (1, "balanced")):
                d, lo, hi = diff(a, b, i)
                eff.append(dict(method=STRAT[s], effect=name, metric=metric, diff=d, lo=lo, hi=hi))
        r_b = Bt[vo][0] - Bt[va][0]
        r_obs = met.loc[vo, "acc"] - met.loc[va, "acc"]
        r1 = rp.ic(r_b)[0] > 0
        comparisons_r2 = []
        for bb in (din, cnx):
            bb_b, bb_obs = Bt[bb][0] - Bt[vo][0], met.loc[bb, "acc"] - met.loc[vo, "acc"]
            lo, hi = rp.ic(r_b - np.abs(bb_b))
            comparisons_r2.append((bb, r_obs >= abs(bb_obs), r_obs - abs(bb_obs), lo, hi))
        r2 = all(c[1] for c in comparisons_r2)
        outcomes[s] = dict(r1=r1, r2=r2, r2_dett=comparisons_r2,
                        outcome="CONFIRMED" if r1 and r2 else "PARTIAL" if r1 else "NOT CONFIRMED")
    eff = pd.DataFrame(eff)

    # ---- descriptive: SCAFFOLD − FedAvg with the AGRIFOLD recipe, AGRIFOLD row versus proposed method
    desc = []
    for name, a, b in (("SCAFFOLD − FedAvg, AGRIFOLD recipe", label("vgg16_eca", "scaffold", "agrifold"),
                        label("vgg16_eca", "fedavg", "agrifold")),
                       ("SCAFFOLD − FedAvg, VGG16-ECA ottimizzata", label("vgg16_eca", "scaffold", "ottimizzata"),
                        label("vgg16_eca", "fedavg", "ottimizzata")),
                       ("proposed method − AGRIFOLD row", label("dinov2_vits14", "scaffold", "ottimizzata"),
                        label("vgg16_eca", "fedavg", "agrifold"))):
        ok_a, ok_b = (pred[a] == y)[rare], (pred[b] == y)[rare]
        sa, sb = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
        da, alo, ahi = diff(a, b, 0)
        db, blo, bhi = diff(a, b, 1)
        desc.append(dict(comparison=name, d_acc=da, d_acc_lo=alo, d_acc_hi=ahi, d_bacc=db, d_bacc_lo=blo,
                         d_bacc_hi=bhi, rare_only_first=sa, rare_only_second=sb, p_mcnemar_rare=rp.mcnemar(sa, sb)))
    desc = pd.DataFrame(desc)

    # ---- writing
    met.round(5).to_csv(os.path.join(out, "metrics_a1.csv"))
    rec.round(5).to_csv(os.path.join(out, "recall_classes_a1.csv"), index=False)
    eff.round(5).to_csv(os.path.join(out, "effects_a1.csv"), index=False)
    desc.round(5).to_csv(os.path.join(out, "descriptive_a1.csv"), index=False)
    if per_fold:
        pd.DataFrame(per_fold).round(4).to_csv(os.path.join(out, "per_fold_a1.csv"), index=False)
    f = lambda v, lo, hi: f"{v:+.4f} [{lo:+.4f}, {hi:+.4f}]"  # noqa: E731
    pd.set_option("display.width", 250)
    tab = pd.DataFrame({
        "accuracy": [f"{r.acc:.3f} [{r.acc_lo:.3f}, {r.acc_hi:.3f}]" for r in met.itertuples()],
        "balanced": [f"{r.bacc:.3f} [{r.bacc_lo:.3f}, {r.bacc_hi:.3f}]" for r in met.itertuples()],
        "macro-F1": met.f1_macro.round(3), "weighted F1": met.f1_weighted.round(3),
        "healthy misclassified": met.healthy_wrong, **{c: met[f"recall_{c}"].round(2) for c in RARE}}, index=met.index)
    md = [f"# A1 on the 5 folds: AGRIFOLD recipe versus optimised recipe{' (DRY RUN, synthetic predictions)' if args.dry_run else ''}",
          "", f"Computed on {time.strftime('%d/%m/%Y %H:%M')}. Pooled predictions of the 5 test sets: "
          f"{len(y)} images, {int(rare.sum())} of rare classes.", ""]
    for s in ("scaffold", "fedavg"):
        e = outcomes[s]
        intest = f"## Outcome (SCAFFOLD, accuracy): A1 {e['outcome']}" if s == "scaffold" else \
            f"## Same measures with FedAvg (descriptive): it would be {e['outcome']}"
        md += [intest, "", f"- R1, the recipe matters: {'yes' if e['r1'] else 'no'}. Effect of the recipe " +
               f(*eff[(eff.method == STRAT[s]) & (eff.effect.str.startswith('recipe')) &
                     (eff.metric == 'accuracy')][["diff", "lo", "hi"]].iloc[0]) + "."]
        for bb, ok, d, lo, hi in e["r2_dett"]:
            md.append(f"- R2 against {bb}: {'yes' if ok else 'no'}; effect of the recipe − |effect of the backbone| "
                      f"{f(d, lo, hi)}.")
        md.append("")
    ef = eff.assign(v=[f(r.diff, r.lo, r.hi) for r in eff.itertuples()]).pivot_table(
        index=["method", "effect"], columns="metric", values="v", aggfunc="first")
    md += ["## Effects (difference [95% group bootstrap CI])", "", "```", ef.to_string(), "```", "",
           "## Metrics per configuration", "", "```", tab.to_string(), "```", "",
           "## Descriptive", "", "```", desc.round(4).to_string(index=False), "```", ""]
    if per_fold:
        pf = pd.DataFrame(per_fold).groupby("config", sort=False).agg(
            acc=("acc", "mean"), acc_std=("acc", "std"), best=("best", "mean"), done=("done", "mean"),
            traffic_gb=("traffic_gb", "mean")).round(3)
        md += ["## Per fold (mean and standard deviation; best round and traffic per client up to the best)", "",
               "```", pf.to_string(), "```", ""]
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
