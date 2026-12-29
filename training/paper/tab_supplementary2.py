#!/usr/bin/env python3
"""Tables of the supplementary material from precomputed data.
Lays them out; recomputes nothing and changes no outcome.

- tab_s_origin.tex: label provenance by class (label_provenance/class_by_origin.csv).
- tab_s_test_v1.tex: bootstrap intervals on test v1 and the differences fixed in advance
  (ic/intervals.csv, differences.csv).

Usage, from the repository root:  python training/paper/tab_supplementary2.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
IC = os.path.join(TRAINING, "ic")
sys.path.insert(0, HERE)

CLASSES = ["healthy", "brown_rot", "leaf_curl", "scab", "sharka", "psa", "brown_spot"]
AB = dict(zip(CLASSES, ["H", "BR", "LC", "Sc", "Sh", "PSA", "BS"]))
NAME_CLASS = dict(zip(CLASSES, ["Healthy (H)", "Brown rot (BR)", "Peach leaf curl (LC)", "Scab (Sc)", "Sharka (Sh)",
                                "PSA", "Brown spot of pear (BS)"]))
BACKBONE = {"DINOv2": "DINOv2 ViT-S/14", "ConvNeXt": "ConvNeXt-Tiny", "VGG16-ECA": "VGG16-ECA"}
TRAIN = {"SCAFFOLD": "SCAFFOLD", "FedAvg": "FedAvg", "centralised": "Centralised"}
CONF_V1 = {
    "DINOv2 + SCAFFOLD (chosen)": "DINOv2 ViT-S/14, SCAFFOLD (TALEA)",
    "DINOv2 + FedAvg": "DINOv2 ViT-S/14, FedAvg",
    "DINOv2 centralised, same recipe (SGD 5e-5)": r"DINOv2 ViT-S/14, centralised, SGD lr $5\times10^{-5}$",
    "DINOv2 centralised, AdamW 1e-5": r"DINOv2 ViT-S/14, centralised, AdamW lr $10^{-5}$",
    "ConvNeXt + SCAFFOLD": "ConvNeXt-Tiny, SCAFFOLD",
    "ConvNeXt + SCAFFOLD + FedNova": "ConvNeXt-Tiny, SCAFFOLD + FedNova",
    "VGG16-ECA + SCAFFOLD": "VGG16-ECA, SCAFFOLD",
    "VGG16-ECA + SCAFFOLD + FedNova": "VGG16-ECA, SCAFFOLD + FedNova",
    "VLM fusion without TTA": "DINOv2 ViT-S/14, SCAFFOLD, + VLM",
    "DINOv2 + SCAFFOLD + TTA fs8": r"DINOv2 ViT-S/14, SCAFFOLD, + TTA$^{a}$",
    "VLM fusion with TTA (proposed method)": r"DINOv2 ViT-S/14, SCAFFOLD, + TTA$^{a}$ + VLM",
}


def ci(v, lo, hi, sign=False):
    f = "{:+.3f}" if sign else "{:.3f}"
    return "$" + f.format(v) + r"\ [" + f.format(lo) + ", " + f.format(hi) + "]$"


def pm(s):
    m, d = s.split("±")
    return f"${float(m):.3f} \\pm {float(d):.3f}$"


def pval(p):
    if pd.isna(p):
        return "--"
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def write(name, rows):
    open(os.path.join(HERE, name), "w").write("\n".join(rows + [""]))
    print("written", name)


def table(label, caption, columns, head, body, small=r"\small", note=None, wide=True):
    r = [r"\begin{table}[t]", r"\centering", small, r"\caption{" + caption + "}", r"\label{" + label + "}"]
    if wide:
        r += [r"\setlength{\tabcolsep}{3.5pt}", r"\resizebox{\textwidth}{!}{%"]
    r += [r"\begin{tabular}{" + columns + "}", r"\toprule"] + head + [r"\midrule"] + body
    r += [r"\bottomrule", r"\end{tabular}" + ("}" if wide else "")]
    if note:
        r += [r"\par\smallskip\footnotesize " + note]
    return r + [r"\end{table}"]


def name_config(c):
    """'DINOv2 SCAFFOLD' -> ('DINOv2 ViT-S/14', 'SCAFFOLD')."""
    b, t = c.split(" ", 1)
    return BACKBONE[b], TRAIN[t]


def name_comparison(c):
    a, b = [x.strip() for x in c.split("−")]
    (b1, t1), (b2, t2) = name_config(a), name_config(b)
    if b1 == b2:
        return f"{b1}: {t1} $-$ {t2}"
    assert t1 == t2
    return f"{t1}: {b1} $-$ {b2}"


# ---------------------------------------------------------------- label provenance
def origin():
    T = pd.read_csv(os.path.join(TRAINING, "label_provenance", "class_by_origin.csv")).set_index("label")
    assert tuple(T.loc["total", ["A", "B", "C", "D", "total"]]) == (2061, 877, 221, 2, 3161)
    body = [f"{NAME_CLASS[c]} & " + " & ".join(str(int(T.loc[c, k])) for k in ("A", "B", "C", "D", "total")) + r" \\"
             for c in CLASSES]
    body += [r"\midrule", "Total & " + " & ".join(str(int(T.loc["total", k])) for k in ("A", "B", "C", "D", "total"))
              + r" \\"]
    write("tab_s_origin.tex", table(
        "tab:s-origin",
        r"Origin of the labels by class. Source authors: label given by the authors of the data set, article or "
        r"thesis; iNaturalist: identification of the iNaturalist community; from the organ: the peach data set "
        r"labels only healthy and diseased images, and the disease was assigned from the organ (leaves to peach leaf "
        r"curl, fruits to brown rot) and checked visually; changed: label changed after visual inspection.",
        "lrrrrr",
        [r"Class & Source authors & iNaturalist & From the organ & Changed & Total \\"], body, wide=False))


def test_v1():
    I = pd.read_csv(os.path.join(IC, "intervals.csv"))
    D = pd.read_csv(os.path.join(IC, "differences.csv"))
    assert set(I.configuration) == set(CONF_V1) and set(D.metric) == {"acc", "bacc", "f1", "healthy_wrong"}
    I = I.set_index(["configuration", "metric"])
    assert (round(I.loc[("DINOv2 + SCAFFOLD (chosen)", "acc"), "value"], 3),
            round(I.loc[("DINOv2 + SCAFFOLD (chosen)", "bacc"), "value"], 3)) == (0.936, 0.884)
    body = []
    for c, name in CONF_V1.items():
        x = lambda m: ci(*I.loc[(c, m), ["value", "ic_lo", "ic_hi"]])
        body.append(f"{name} & {x('acc')} & {x('bacc')} & {x('f1')} & "
                     f"{I.loc[(c, 'bacc'), 'sd_seed']:.3f} & {I.loc[(c, 'healthy_wrong'), 'value']:.1f} \\\\")
    body += [r"\midrule", r"\multicolumn{6}{l}{\emph{Paired differences fixed in the protocol (first $-$ second)}} \\",
              r"Comparison & $\Delta$ accuracy & $\Delta$ bal.\ accuracy & $\Delta$ macro-F1 & & \\", r"\midrule"]
    for conf, d in D.groupby("comparison", sort=False):
        a, b = [x.strip() for x in conf.split(" − ")]
        d = d.set_index("metric")
        cell = lambda m: (ci(d.loc[m, "difference"], d.loc[m, "ic_lo"], d.loc[m, "ic_hi"], True)[:-1]
                           + ("^{**}" if d.loc[m, "supported_bonferroni"] else "^{*}" if d.loc[m, "supported"] else "") + "$")
        body.append(f"{CONF_V1[a]} $-$ {CONF_V1[b].replace(' (TALEA)', '')} & {cell('acc')} & {cell('bacc')} & "
                     f"{cell('f1')} & & \\\\")
    write("tab_s_test_v1.tex", table(
        "tab:s-testv1",
        r"Configurations compared on the fixed split before the cross-validation, on test v1 (444 images; 3 seeds "
        r"per configuration). 95\% bootstrap intervals over the test images (10\,000 resamples stratified by class; "
        r"in each resample the metric is the mean over the three seeds), so they measure the uncertainty due to the "
        r"test sample and not that due to the seed, reported separately as the standard deviation of the balanced "
        r"accuracy over seeds. Healthy err.: healthy images classified as diseased, mean over seeds. The protocol "
        r"and the comparisons were fixed before the intervals were computed, but test v1 had been used many times "
        r"before; the intervals show the weight of the sample size and do not correct for those choices.",
        "lllllr",
        [r"Configuration & Accuracy & Bal.\ accuracy & Macro-F1 & s.d.\ seeds & Healthy err. \\"], body,
        note=r"$^{a}$ Test-time augmentation (8 passes), tried on this split and not part of TALEA. "
             r"$^{*}$ Interval excludes 0. $^{**}$ Also with the Bonferroni-corrected interval (99.83\%, 30 comparisons)."))


def main():
    origin()
    test_v1()


if __name__ == "__main__":
    main()
