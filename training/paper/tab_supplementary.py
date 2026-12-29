#!/usr/bin/env python3
"""Tables of the supplementary material from ready data.
Lays them out; changes no outcome.

- tab_s_rare_fold.tex: images per fold (train, val, test) and rare classes in the test set, over all images and over
  those of test quality; from cv/assignment.csv and fold<k>.csv.
- tab_s_per_fold.tex: accuracy and balanced accuracy of each fold, mean and standard deviation, best round (or
  epoch) and traffic per client, for the 9 CV configurations and the 2 with the AGRIFOLD recipe.
  Accuracy and balanced accuracy per fold are recomputed from the predictions (metrics_a3.load) and the accuracy is
  checked against per_fold.csv and per_fold_a1.csv. The VGG16-ECA traffic is scaled from 528 to 537 MB per upload
  (134 289 238 parameters in float32), as in the text of the paper.

Usage, from the repository root:  python training/paper/tab_supplementary.py
"""
import datetime
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics_a3 as m3  # noqa: E402
import checkpoint as ck  # noqa: E402

rp, a1 = m3.rp, m3.a1
TRAINING = m3.TRAINING
REPO = os.path.dirname(TRAINING)
RARE = [("sharka", "Sh"), ("psa", "PSA"), ("brown_spot", "BS")]
NAMES = {"centralised": "centralised", ", AGRIFOLD recipe": "$^{\\dagger}$"}
ORDER = ["DINOv2 SCAFFOLD", "DINOv2 FedAvg", "DINOv2 centralised", "ConvNeXt SCAFFOLD", "ConvNeXt FedAvg",
          "ConvNeXt centralised", "VGG16-ECA SCAFFOLD", "VGG16-ECA FedAvg", "VGG16-ECA centralised",
          "VGG16-ECA SCAFFOLD, AGRIFOLD recipe", "VGG16-ECA FedAvg, AGRIFOLD recipe"]


def name(c):
    for k, v in NAMES.items():
        c = c.replace(k, v)
    return c


def write(filename, rows):
    open(os.path.join(HERE, filename), "w").write("\n".join(rows + [""]))
    print("written", filename)


# ---------------------------------------------------------------- images and rare classes per fold
def rare_per_fold(A):
    rows = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Images per fold of the grouped five-fold cross-validation and rare-class images in each "
             r"test set, for all images and for the images that meet the test-quality criteria (field photographs "
             r"without overlaid text, label not uncertain). Every image is in exactly one test set.}",
             r"\label{tab:s-folds}", r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Images} & \multicolumn{3}{c}{Rare, all} & \multicolumn{3}{c}{Rare, test quality} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r"Fold & Train & Val. & Test & Sh & PSA & BS & Sh & PSA & BS \\", r"\midrule"]
    tot = np.zeros(6, int)
    for k in range(rp.N_FOLD):
        F = pd.read_csv(os.path.join(m3.CV, f"fold{k}.csv")).merge(A, on="sha256")
        assert len(F) == len(A)
        n = F.split.value_counts()
        T = F[F.split == "test"]
        r = [int((T.label == c).sum()) for c, _ in RARE] + [int(((T.label == c) & T.test_quality).sum()) for c, _ in RARE]
        tot += r
        rows.append(f"{k} & {n['train']} & {n['val']} & {n['test']} & " + " & ".join(map(str, r)) + r" \\")
    rows += [r"\midrule", f"Total & & & {len(A)} & " + " & ".join(map(str, tot)) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    assert list(tot[:3]) == [53, 170, 26], tot
    write("tab_s_rare_fold.tex", rows)


# ---------------------------------------------------------------- results per fold
def per_fold(A):
    P = m3.load(A)
    fold = A.decile.to_numpy() // 2
    y = A.label.map(rp.CLASSES.index).to_numpy()
    PF = pd.concat([pd.read_csv(os.path.join(m3.CV, "per_fold.csv")),
                    pd.read_csv(os.path.join(a1.HERE, "per_fold_a1.csv"))], ignore_index=True)
    PF = PF.drop_duplicates(["config", "fold"]).set_index(["config", "fold"])
    # round (or epoch) of the checkpoint, not of the loss minimum (checkpoint.py); traffic scaled proportionally
    for i, r in PF.iterrows():
        new, _ = ck.round_checkpoint(glob.glob(os.path.join(TRAINING, "runs", f"{int(r.run):03d}_*"))[0])
        if not pd.isna(r.traffic_gb):
            PF.loc[i, "traffic_gb"] = r.traffic_gb / r.best * new
        PF.loc[i, "best"] = new
    rows = [r"\begin{table}[t]", r"\centering", r"\scriptsize",
             r"\caption{Results of every fold: accuracy and balanced accuracy on the test set of the fold, mean and "
             r"standard deviation over the five folds; round (federated) or epoch (centralised) of the model selected on "
             r"the validation loss, and GB sent by each client in one direction up to that round (SCAFFOLD also "
             r"sends its control variates; 88, 111 and 537\,MB per model for DINOv2, ConvNeXt-Tiny and "
             r"VGG16-ECA), mean over the folds. $^{\dagger}$Training recipe of AGRIFOLD.}",
             r"\label{tab:s-perfold}", r"\setlength{\tabcolsep}{3.5pt}", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
             r" & & \multicolumn{5}{c}{Fold} & & & \\", r"\cmidrule(lr){3-7}",
             r"Configuration & Metric & 0 & 1 & 2 & 3 & 4 & Mean $\pm$ s.d. & Best round & Traffic (GB) \\",
             r"\midrule"]
    for c in ORDER:
        acc, bacc = [], []
        for k in range(rp.N_FOLD):
            s = fold == k
            ok = P[c][s] == y[s]
            acc.append(ok.mean())
            bacc.append(np.mean([ok[y[s] == i].mean() for i in np.unique(y[s])]))
            if "acc" in PF.columns and not pd.isna(PF.loc[(c, k), "acc"]):
                assert abs(PF.loc[(c, k), "acc"] - acc[-1]) < 6e-5, (c, k)
        best = PF.loc[c, "best"].astype(float)
        tr = PF.loc[c, "traffic_gb"].astype(float) * (537 / 528 if c.startswith("VGG16") else 1)
        tr_txt = "--" if tr.isna().all() else f"{tr.mean():.1f}"
        for j, (m, v) in enumerate((("Acc.", acc), ("Bal.\\ acc.", bacc))):
            cells = " & ".join(f"{x:.3f}" for x in v)
            queue = f"{best.mean():.0f} & {tr_txt}" if j == 0 else " & "
            rows.append(f"{name(c) if j == 0 else ''} & {m} & {cells} & ${np.mean(v):.3f} \\pm {np.std(v, ddof=1):.3f}$ "
                         f"& {queue} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write("tab_s_per_fold.tex", rows)


def main():
    A = pd.read_csv(os.path.join(m3.CV, "assignment.csv"))
    rare_per_fold(A)
    per_fold(A)


if __name__ == "__main__":
    main()
