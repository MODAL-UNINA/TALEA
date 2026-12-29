#!/usr/bin/env python3
"""Fusion with the VLM on the 5 folds.

    python training/second_opinion/fold_fusion/fold_fusion.py --dry-run     # synthetic probabilities
    python training/second_opinion/fold_fusion/fold_fusion.py --verify  # checks the files, no metrics
    python training/second_opinion/fold_fusion/fold_fusion.py             # real numbers, only once

CPU only. Reuses the fusion rule and the weight choice of the control with a second CNN (cnn_control.py, which takes
them from fusion_all.py) and the group bootstrap of the fold summary (cv_runs/summary.py).
It does not write to the run folders.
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
SO = os.path.dirname(HERE)
TRAINING = os.path.dirname(SO)
sys.path[:0] = [SO, os.path.join(SO, "cnn_control"), os.path.join(TRAINING, "cv_runs")]
from common import DESCRIPTIONS  # noqa: E402
from conformal import possible_matrix, prob_matrix  # noqa: E402
from cnn_control import merge, geometric_mean, choose  # noqa: E402
from vlm_judge import DEFAULT_MODEL, PROMPT_VERSION, default_tag, load_descriptions  # noqa: E402
import summary as rp  # noqa: E402

CV = os.path.join(TRAINING, "cv")
TAG = default_tag(DEFAULT_MODEL)
VLM_DIR = os.path.join(HERE, "run_vlm", "second_opinion", TAG)
CLASSES = rp.CLASSES
ARCH = {"DIN": "dinov2_vits14", "CNX": "convnext_tiny", "VGG": "vgg16_eca"}
SYSTEMS = ["DIN", "F_VLM", "F_CNX", "F_VGG", "E3", "E3+VLM", "VLM"]
LEGEND = {"DIN": "DINOv2 alone", "F_VLM": "DINOv2 + VLM", "F_CNX": "DINOv2 + ConvNeXt",
           "F_VGG": "DINOv2 + VGG16-ECA", "E3": "DINOv2, ConvNeXt and VGG16-ECA, geometric mean",
           "E3+VLM": "E3 + VLM", "VLM": "VLM alone"}
WEIGHTED = {"F_VLM": ("DIN", "VLM"), "F_CNX": ("DIN", "CNX"), "F_VGG": ("DIN", "VGG"), "E3+VLM": ("E3", "VLM")}
QUESTIONS = [("Q1", "F_VLM", "DIN", "all_images"), ("Q2", "F_VLM", "F_CNX", "all_images"), ("Q3", "E3+VLM", "E3", "all_images"),
           ("Q4", "E3+VLM", "E3", "rare"), ("descriptive", "F_VLM", "E3", "all_images")]
COMPARISONS = [("F_VLM", "DIN"), ("F_VLM", "F_CNX"), ("E3+VLM", "E3"), ("F_VLM", "E3"), ("F_CNX", "DIN"), ("E3", "DIN")]


def find_run(arch, k):
    """The SCAFFOLD run of fold k for a backbone, or None if it has not finished yet."""
    found = []
    for d in glob.glob(os.path.join(TRAINING, "runs", f"*_{arch}_cv_f{k}_scaffold_*")):
        cp = os.path.join(d, "config.json")
        if not all(os.path.exists(os.path.join(d, f"eval_{s}", "predictions.csv")) for s in ("val", "test")):
            continue
        cfg = json.load(open(cp))
        m = re.search(r"fold(\d)\.csv$", cfg.get("split_file") or "")
        if m and int(m.group(1)) == k and (cfg.get("fl") or {}).get("strategy") == "scaffold" and cfg["arch"] == arch:
            found.append(d)
    assert len(found) <= 1, (arch, k, found)
    return found[0] if found else None


def read_pred(run, split):
    d = pd.read_csv(os.path.join(run, f"eval_{split}", "predictions.csv"))
    assert not d.sha256.duplicated().any(), (run, split)
    return d.set_index("sha256")


def read_vlm(A):
    """VLM scores on the 3161 images, with the checks on the configuration and on the cache."""
    cfg = json.load(open(os.path.join(VLM_DIR, "vlm_config.json")))
    desc = load_descriptions(DESCRIPTIONS)
    att = (DEFAULT_MODEL, "hf", PROMPT_VERSION, desc["version"], desc["_sha256"], 1024, False, False, "bfloat16", False)
    oss = tuple(cfg[k] for k in ("model", "backend", "prompt_version", "descriptions_version", "descriptions_sha256",
                                 "max_side", "organ_in_prompt", "without_host", "dtype", "load_4bit"))
    assert oss == att, ("VLM configuration different from the expected one", oss)
    S = pd.read_csv(os.path.join(VLM_DIR, "vlm_scores.csv")).drop_duplicates("sha256").set_index("sha256")
    assert set(A.sha256) <= set(S.index), "VLM scores missing"
    # the val and test images must have exactly the same scores (same cache)
    r132 = glob.glob(os.path.join(TRAINING, "runs", "132_*"))[0]
    S132 = pd.read_csv(os.path.join(r132, "second_opinion", TAG, "vlm_scores.csv")).drop_duplicates("sha256")
    S132 = S132.set_index("sha256")
    common = S132.index.intersection(S.index)
    cols = ["p_vlm_" + c for c in CLASSES]
    assert len(common) == 864 and np.allclose(S.loc[common, cols].fillna(-1), S132.loc[common, cols].fillna(-1)), \
        "the scores of the val and test images do not match the expected ones"
    return S.loc[A.sha256, cols].fillna(0).to_numpy(float), cfg


def probability_fake(A, error, seed):
    """For --dry-run: peak on the true class (or, with probability error, on another possible class) plus noise."""
    rng = np.random.default_rng(seed)
    H = possible_matrix(A[["host"]], CLASSES)
    y = A.label.map(CLASSES.index).to_numpy()
    P = rng.dirichlet(np.full(len(CLASSES), 0.3), size=len(A)) * 0.4
    for i in range(len(A)):
        peak = y[i]
        if rng.random() < error:
            others = [c for c in np.flatnonzero(H[i]) if c != y[i]]
            peak = rng.choice(others) if others else y[i]
        P[i, peak] += 0.6
    P = np.where(H, P, 0.0)
    return P / P.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    A = pd.read_csv(os.path.join(CV, "assignment.csv"))
    A["host"] = A.host.fillna("unknown")
    assert len(A) == 3161 and not A.sha256.duplicated().any()
    idx = pd.Series(np.arange(len(A)), index=A.sha256)
    folds = {k: pd.read_csv(os.path.join(CV, f"fold{k}.csv")) for k in range(rp.N_FOLD)}

    if args.verify:
        for k, F in folds.items():
            for sig, arch in ARCH.items():
                run = find_run(arch, k)
                if run is None:
                    print(f"fold {k} {sig}: not finished yet")
                    continue
                ok = all(set(read_pred(run, s).index) == set(F[F.split == s].sha256) for s in ("val", "test"))
                print(f"fold {k} {sig}: {os.path.basename(run)}, val and test images {'match' if ok else 'do NOT match'} the fold")
        if os.path.exists(os.path.join(VLM_DIR, "vlm_config.json")):
            try:
                read_vlm(A)
                print("VLM scores: complete, configuration and cache checked")
            except AssertionError as e:
                print(f"VLM scores: not ready ({e})")
        else:
            print("VLM scores: not computed yet")
        return

    if args.dry_run:
        out = tempfile.mkdtemp(prefix="fusion_fold_dry_run_")
        V = probability_fake(A, 0.15, 99)
        fake = {(sig, k): probability_fake(A, err, 10 * k + j)
                 for k in folds for j, (sig, err) in enumerate((("DIN", 0.06), ("CNX", 0.07), ("VGG", 0.08)))}
        runs_used, vcfg = {}, {"model": "fake"}
    else:
        out = HERE
        runs_used = {(sig, k): find_run(arch, k) for k in folds for sig, arch in ARCH.items()}
        missing = [f"{s} fold {k}" for (s, k), r in runs_used.items() if r is None]
        if missing:
            sys.exit("runs missing: " + ", ".join(missing) + " (see --verify)")
        V, vcfg = read_vlm(A)

    pred = pd.DataFrame(index=A.sha256, columns=["fold"] + SYSTEMS, dtype=object)
    weights = []
    for k, F in folds.items():
        sv = F[F.split == "val"].sha256
        sv = sv[A.set_index("sha256").loc[sv, "background"].to_numpy() == "field"]
        st = F[F.split == "test"].sha256
        iv, it = idx.loc[sv].to_numpy(), idx.loc[st].to_numpy()
        yv = A.label.iloc[iv].map(CLASSES.index).to_numpy()
        Hv, Ht = possible_matrix(A.iloc[iv][["host"]], CLASSES), possible_matrix(A.iloc[it][["host"]], CLASSES)
        Pv, Pt = {}, {}
        for sig, arch in ARCH.items():
            if args.dry_run:
                Pv[sig], Pt[sig] = fake[(sig, k)][iv], fake[(sig, k)][it]
                continue
            run = runs_used[(sig, k)]
            dv, dt = read_pred(run, "val"), read_pred(run, "test")
            assert set(dv.index) == set(F[F.split == "val"].sha256) and set(dt.index) == set(st), (run, k)
            assert (dt.loc[st, "label"].to_numpy() == A.label.iloc[it].to_numpy()).all(), run
            Pv[sig], Pt[sig] = prob_matrix(dv.loc[sv], CLASSES), prob_matrix(dt.loc[st], CLASSES)
        Pv["VLM"], Pt["VLM"] = V[iv], V[it]
        Pv["E3"] = geometric_mean([Pv["DIN"], Pv["CNX"], Pv["VGG"]], Hv)
        Pt["E3"] = geometric_mean([Pt["DIN"], Pt["CNX"], Pt["VGG"]], Ht)
        p = {"DIN": Pt["DIN"].argmax(1), "E3": Pt["E3"].argmax(1), "VLM": merge(Pt["DIN"], Pt["VLM"], Ht, 0.0).argmax(1)}
        row = {"fold": k, "n_val_field": len(sv), "n_test": len(st)}
        for s, (m1, m2) in WEIGHTED.items():
            a = choose(Pv[m1], Pv[m2], Hv, yv)
            p[s] = merge(Pt[m1], Pt[m2], Ht, a).argmax(1)
            row[s] = a
        weights.append(row)
        pred.loc[st, "fold"] = k
        for s in SYSTEMS:
            pred.loc[st, s] = [CLASSES[i] for i in p[s]]
    assert pred.fold.notna().all(), "images without a prediction"
    weights = pd.DataFrame(weights)

    # ---- protocol questions, on the main set (train of the current split)
    P_ = A[A.split_saw == "train"].reset_index(drop=True)
    y = P_.label.map(CLASSES.index).to_numpy()
    g, G, W = rp.weights_groups(P_.split_group.to_numpy(), y, np.random.default_rng(rp.SEED))
    pp = {s: pred.loc[P_.sha256, s].map(CLASSES.index).to_numpy() for s in SYSTEMS}
    Bt = {s: rp.boot(g, G, W, y, pp[s]) for s in SYSTEMS}
    rare = np.isin(y, [CLASSES.index(c) for c in rp.RARE])
    rows = []
    for q, s1, s2, which in QUESTIONS:
        m = rare if which == "rare" else np.ones(len(y), bool)
        ok1, ok2 = pp[s1][m] == y[m], pp[s2][m] == y[m]
        b, c = int((ok1 & ~ok2).sum()), int((~ok1 & ok2).sum())
        if which == "rare":  # Q4 is decided by McNemar only: no interval, accuracy on the rare images only
            lo = hi = blo = bhi = float("nan")
        else:
            lo, hi = rp.ic(Bt[s1][0] - Bt[s2][0])
            blo, bhi = rp.ic(Bt[s1][1] - Bt[s2][1])
        rows.append(dict(question=q, comparison=f"{s1} against {s2}", images="rare classes" if which == "rare" else "all_images",
                          n=int(m.sum()), errors_first=int((~ok1).sum()), errors_second=int((~ok2).sum()),
                          best_first=b, best_second=c, p_mcnemar=rp.mcnemar(b, c),
                          d_acc=float(ok1.mean() - ok2.mean()), d_acc_lo=lo, d_acc_hi=hi,
                          d_bacc_lo=blo, d_bacc_hi=bhi))
    Q = pd.DataFrame(rows).set_index("question")

    def mcn(q):
        r = Q.loc[q]
        return r.best_first > r.best_second and r.p_mcnemar < 0.05

    q1 = mcn("Q1") and Q.loc["Q1", "d_acc_lo"] > 0
    q2 = Q.loc["Q2", "d_acc_lo"] > 0
    q3 = mcn("Q3") and Q.loc["Q3", "d_acc_lo"] > 0
    q4 = mcn("Q4")
    if not q1:
        outcome = "DOES NOT HOLD"
    elif q3:
        outcome = "HOLDS"
    elif q4:
        outcome = "HOLDS IN REDUCED FORM (rare classes only)"
    else:
        outcome = "REPLACEABLE by a CNN ensemble"

    # ---- standard tables of the fold summary, on the three sets
    preds = {s: pred[s] for s in SYSTEMS}
    rp.COMPARISONS = COMPARISONS
    md_std = []
    tables = [rp.analyse(P_, preds, md_std, "Main set: train of the current split, never seen by the VLM"),
               rp.analyse(A, preds, md_std, "All 3161 images"),
               rp.analyse(A[A.test_quality].reset_index(drop=True), preds, md_std, "Test quality only")]
    for i, name in enumerate(("metrics", "recall_classes", "differences")):
        pd.concat([t[i] for t in tables]).round(5).to_csv(os.path.join(out, f"{name}.csv"), index=False)
    source = P_.assign(**{s: pp[s] != y for s in ("DIN", "F_VLM", "E3", "E3+VLM")}).groupby("fl_client").agg(
        n=("sha256", "size"), **{f"errors_{s}": (s, "sum") for s in ("DIN", "F_VLM", "E3", "E3+VLM")})
    pred.reset_index().merge(A[["sha256", "label", "split_saw", "fl_client"]], on="sha256").to_csv(
        os.path.join(out, "decisions.csv"), index=False)
    weights.to_csv(os.path.join(out, "weights_per_fold.csv"), index=False)
    Q.round(5).to_csv(os.path.join(out, "questions.csv"))
    source.to_csv(os.path.join(out, "per_source.csv"))

    yes = lambda v: "satisfied" if v else "not satisfied"  # noqa: E731
    fq = lambda q: (f"{Q.loc[q, 'errors_first']} against {Q.loc[q, 'errors_second']} errors out of {Q.loc[q, 'n']}, "  # noqa: E731
                    f"McNemar p = {Q.loc[q, 'p_mcnemar']:.4f}; accuracy {Q.loc[q, 'd_acc']:+.4f}"
                    + ("" if np.isnan(Q.loc[q, "d_acc_lo"]) else
                       f" [{Q.loc[q, 'd_acc_lo']:+.4f}, {Q.loc[q, 'd_acc_hi']:+.4f}]"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    run_txt = ", ".join(f"{s} f{k} {os.path.basename(r)[:3]}" for (s, k), r in sorted(runs_used.items()))
    md = [f"# Fusion with the VLM on the 5 folds{' (DRY RUN with synthetic probabilities)' if args.dry_run else ''}", "",
          f"Computed on {time.strftime('%d/%m/%Y %H:%M')}.",
          f"VLM: {vcfg.get('model')}. Runs: {run_txt or 'none (dry run)'}.",
          f"Main set: {len(P_)} images of the train of the current split, {int(rare.sum())} of rare classes.", "",
          "Abbreviations: " + "; ".join(f"{k} = {v}" for k, v in LEGEND.items()) + ".", "",
          f"## Outcome for the second thesis: {outcome}", "",
          f"- Q1, the second opinion holds (F_VLM against DIN): {yes(q1)}. {fq('Q1')}.",
          f"- Q2, the VLM is worth more than a second CNN (F_VLM against F_CNX): {yes(q2)}. {fq('Q2')}.",
          f"- Q3, the VLM adds something to three CNNs (E3+VLM against E3): {yes(q3)}. {fq('Q3')}.",
          f"- Q4, it adds something on the rare classes (E3+VLM against E3): {yes(q4)}. {fq('Q4')}.",
          f"- Descriptive, F_VLM against E3: {fq('descriptive')}.", "",
          "## Questions, main set", "", "```", Q.round(4).to_string(), "```", "",
          "## Weights chosen on the field validation set of each fold", "", "```", weights.to_string(index=False), "```", "",
          "## Errors per source, main set (descriptive)", "", "```", source.to_string(), "```", ""] + md_std
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[:20]))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
