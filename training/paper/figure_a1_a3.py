#!/usr/bin/env python3
"""Figures of the A1-A3 results for the paper.

Reads precomputed CSV files, recomputes nothing. All on the 3161 images of the 5 test sets pooled together.
- figure_recall: recall per class with Wilson CI; SCAFFOLD, FedAvg and centralised per backbone
  (cv/recall_classes.csv, from summary.py of the CV).
- figure_client: accuracy on the held-out images of each client, bootstrap CI by groups within the client
  (per_client.csv, from metrics_a3.py).
- figure_recipe: accuracy and balanced accuracy with CI, and traffic per client up to the best model (mean
  and range over the 5 folds); VGG16-ECA with the AGRIFOLD recipe and the three backbones with the tuned recipe,
  SCAFFOLD and FedAvg (a1_recipe/metrics_a1.csv and per_fold_a1.csv, from summary_a1.py). The
  traffic uses 537 MB for VGG16-ECA, not the 528 of the summaries.
- figure_metrics: the SCAFFOLD - FedAvg difference measured with each metric, per backbone (differences_a3.csv).

Common style: fixed colour and marker per method (SCAFFOLD blue circle, FedAvg orange square, centralised teal
triangle). They are the first three colours of the reference palette, validated on all pairs also for colour-blind
readers; the marker makes the figure readable in black and white too. STIX font (Times design), 8 pt, embedded in the
PDFs.

Usage, from the repository root:  python training/paper/figure_a1_a3.py
Writes the PDFs (vector, for the paper) and the PNGs (for viewing) into this folder.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
CV = os.path.join(TRAINING, "cv")
A1 = os.path.join(TRAINING, "a1_recipe")
ALL_IMAGES = "All held-out images"

BACKBONE = [("DINOv2", "DINOv2 ViT-S/14"), ("ConvNeXt", "ConvNeXt-Tiny"), ("VGG16-ECA", "VGG16-ECA")]
METHODS = [("SCAFFOLD", "SCAFFOLD"), ("FedAvg", "FedAvg"), ("centralised", "Centralised")]
COL = {"SCAFFOLD": "#257de0", "FedAvg": "#f47230", "centralised": "#00b894"}
MRK = {"SCAFFOLD": "o", "FedAvg": "s", "centralised": "^"}
CLASSES = ["healthy", "brown_rot", "leaf_curl", "scab", "sharka", "psa", "brown_spot"]
AB = ["H", "BR", "LC", "Sc", "Sh", "PSA", "BS"]
CLIENT = {"inaturalist": "iNaturalist", "peach": "PeachDiseaseVisionDB", "plantseg": "PlantSeg",
          "nzdl": "NZDLPlantDisease-v1", "applescabfds": "AppleScabFDs", "roboflow_kiwi": "Roboflow kiwifruit",
          "diamos": "DiaMOS Plant", "bugwood": "Bugwood", "plantdoc": "PlantDoc", "further_sources": "Minor sources"}
INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f4f4f4"
WIDE = 7.48  # inches: 190 mm, Elsevier two-column width
FONT = ["STIXGeneral"]  # Times design, TrueType: Nimbus Roman (OpenType CFF) ends up in the PDFs declared
# as TrueType and PDF checks flag it; STIX ships with matplotlib and embeds cleanly
MB_ACTUAL = {"VGG16-ECA": 537, "ConvNeXt": 111, "DINOv2": 88}  # MB per upload, from the parameters in float32

plt.rcParams.update({
    "font.size": 8, "font.family": FONT, "pdf.fonttype": 42, "mathtext.fontset": "stix", "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 9, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "legend.fontsize": 8})


def point(ax, x, y, lo, hi, method, horizontal=False, ms=3.6):
    """One value with its interval: thin segment and marker with a white edge (keeps touching markers apart)."""
    kw = dict(fmt=MRK[method], color=COL[method], ms=ms, mec="white", mew=0.5, elinewidth=0.9, capsize=0, zorder=3)
    if horizontal:
        ax.errorbar([x], [y], xerr=[[x - lo], [hi - x]], **kw)
    else:
        ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], **kw)


def legend(fig, methods, y=0.995):
    h = [Line2D([], [], marker=MRK[m], color=COL[m], ms=4.2, mec="white", mew=0.5, lw=0.9, label=n)
         for m, n in METHODS if m in methods]
    fig.legend(handles=h, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, y), handlelength=1.6,
               columnspacing=1.6)


def cleanup(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("written", name)


# ---------------------------------------------------------------- recall per class
def figure_recall():
    R = pd.read_csv(os.path.join(CV, "recall_classes.csv"))
    R = R[R.subset == ALL_IMAGES].set_index(["config", "class_name"])
    xs = [j + (0.45 if j >= 4 else 0) for j in range(len(CLASSES))]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.45), sharey=True)
    for ax, (b, name) in zip(axes, BACKBONE):
        ax.axvspan(xs[4] - 0.5, xs[6] + 0.5, color=BAND, zorder=0, lw=0)
        ax.text((xs[4] + xs[6]) / 2, 1.0, "rare classes", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=7, color=INK2)
        for j, c in enumerate(CLASSES):
            for k, (m, _) in enumerate(METHODS):
                r = R.loc[(f"{b} {m}", c)]
                point(ax, xs[j] + (k - 1) * 0.25, r.recall, r.lo, r.hi, m)
        n = [int(R.loc[(f"{b} SCAFFOLD", c), "n"]) for c in CLASSES]
        ax.set_xticks(xs, [f"{a}\n{k}" for a, k in zip(AB, n)])
        ax.set_xlim(xs[0] - 0.55, xs[-1] + 0.55)
        ax.set_title(name)
        cleanup(ax)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_yticks(np.linspace(0, 1, 5))
    axes[0].set_ylabel("Recall (95% Wilson CI)")
    axes[0].annotate("n", xy=(0, 0), xycoords="axes fraction", xytext=(-7, -19.5), textcoords="offset points",
                     ha="right", va="center", fontsize=8, color=INK2)
    legend(fig, COL)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.80, bottom=0.17, wspace=0.08)
    save(fig, "figure_recall")


# ---------------------------------------------------------------- accuracy per client
def figure_client():
    C = pd.read_csv(os.path.join(HERE, "per_client.csv"))
    C = C[C.subset == ALL_IMAGES]
    n = C.groupby("client").n.first().sort_values(ascending=False)
    C = C.set_index(["config", "client"])
    lo_min = np.floor(C.acc_lo.min() * 20) / 20
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.0), sharey=True, sharex=True)
    for ax, (b, name) in zip(axes, BACKBONE):
        for i, cl in enumerate(n.index):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
            for k, (m, _) in enumerate(METHODS):
                r = C.loc[(f"{b} {m}", cl)]
                point(ax, r.acc, i + (k - 1) * 0.25, r.acc_lo, r.acc_hi, m, horizontal=True, ms=3.3)
        ax.set_title(name)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(n)), [f"{CLIENT[c]} ({k})" for c, k in n.items()])
    axes[0].set_ylim(len(n) - 0.5, -0.5)
    axes[0].set_xlim(lo_min, 1.012)
    axes[0].set_xticks(np.arange(lo_min + 0.1, 1.001, 0.1).round(1))
    fig.text(0.6, 0.015, "Accuracy on the client's held-out images (95% CI)", ha="center", va="bottom")
    legend(fig, COL)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.85, bottom=0.14, wspace=0.07)
    save(fig, "figure_client")


# ---------------------------------------------------------------- recipe and backbone
def figure_recipe():
    M = pd.read_csv(os.path.join(A1, "metrics_a1.csv")).set_index("config")
    rows = [("VGG16-ECA {m}, AGRIFOLD recipe", "VGG16-ECA, AGRIFOLD recipe"),
             ("VGG16-ECA {m}", "VGG16-ECA, tuned recipe"),
             ("ConvNeXt {m}", "ConvNeXt-Tiny, tuned recipe"),
             ("DINOv2 {m}", "DINOv2 ViT-S/14, tuned recipe")]
    # traffic per client up to the best model, in one direction: MB per upload x best round, double with
    # SCAFFOLD. Actual MB (VGG16-ECA has 134 289 238 parameters = 537 MB; the CV and A1 summaries use 528).
    F = pd.read_csv(os.path.join(A1, "per_fold_a1.csv"))
    mb = F.config.map(lambda c: next(v for k, v in MB_ACTUAL.items() if c.startswith(k)))
    F["gb"] = mb * np.where(F.config.str.contains("SCAFFOLD"), 2, 1) * F.best / 1000
    T = F.groupby("config").gb.agg(["mean", "min", "max"])
    assert (F.groupby("config").size() == 5).all() and len(T) == 8
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 1.95), sharey=True)
    panels = (("acc", "Accuracy (95% CI)"), ("bacc", "Balanced accuracy (95% CI)"),
                ("gb", "Traffic per client (GB, folds)"))
    for ax, (met, title) in zip(axes, panels):
        for i, (pat, _) in enumerate(rows):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
            for k, m in enumerate(("SCAFFOLD", "FedAvg")):
                c = pat.format(m=m)
                if met == "gb":  # mean over the 5 folds, segment from the minimum fold to the maximum
                    point(ax, T.loc[c, "mean"], i + (k - 0.5) * 0.3, T.loc[c, "min"], T.loc[c, "max"], m,
                          horizontal=True)
                else:
                    r = M.loc[c]
                    point(ax, r[met], i + (k - 0.5) * 0.3, r[f"{met}_lo"], r[f"{met}_hi"], m, horizontal=True)
        ax.axhline(0.5, color=AXIS, lw=0.6, ls=(0, (2, 2)))
        ax.set_title(title)
        if met == "gb":
            ax.set_xlim(0, np.ceil(T["max"].max() / 20) * 20)
        else:
            ax.set_xlim(np.floor(M[f"{met}_lo"].min() * 50) / 50, np.ceil(M[f"{met}_hi"].max() * 50) / 50)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)), [r[1] for r in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    legend(fig, ("SCAFFOLD", "FedAvg"))
    fig.subplots_adjust(left=0.23, right=0.985, top=0.74, bottom=0.11, wspace=0.1)
    print(T.round(1).to_string())
    save(fig, "figure_recipe")


# ---------------------------------------------------------------- the same difference with each metric
def figure_metrics():
    D = pd.read_csv(os.path.join(HERE, "differences_a3.csv"))
    D = D[D.subset == ALL_IMAGES].set_index(["comparison", "metric"])
    rows = [("acc", "Accuracy"), ("f1_weighted", "Weighted F1"), ("f1_macro", "Macro-F1"),
             ("bacc", "Balanced accuracy"), ("recall_sharka", "Recall, sharka"), ("recall_psa", "Recall, PSA"),
             ("recall_brown_spot", "Recall, brown spot")]
    lo = min(-0.05, D.loc[[(f"{b} SCAFFOLD − {b} FedAvg", m) for b, _ in BACKBONE for m, _ in rows], "lo"].min())
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.35), sharey=True, sharex=True)
    for ax, (b, name) in zip(axes, BACKBONE):
        ax.axhspan(3.5, len(rows) - 0.5, color=BAND, lw=0, zorder=0)
        ax.axvline(0, color=INK2, lw=0.7, zorder=1)
        for i, (m, _) in enumerate(rows):
            r = D.loc[(f"{b} SCAFFOLD − {b} FedAvg", m)]
            full = r.lo > 0 or r.hi < 0
            ax.errorbar([r["diff"]], [i], xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", ms=3.6,
                        color=INK, mfc=INK if full else "white", mec=INK, mew=0.8, elinewidth=0.9, capsize=0,
                        zorder=3)
            ax.text(1.07, i, f"{r['diff']:+.3f}", ha="right", va="center", fontsize=7, color=INK2)
        ax.set_title(name)
        ax.set_xlabel("SCAFFOLD − FedAvg (95% CI)")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)), [r[1] for r in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    axes[0].set_xlim(np.floor(lo * 10) / 10, 1.08)
    axes[0].set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8] if lo < -0.1 else [0, 0.2, 0.4, 0.6, 0.8])
    fig.subplots_adjust(left=0.135, right=0.99, top=0.88, bottom=0.16, wspace=0.07)
    save(fig, "figure_metrics")


if __name__ == "__main__":
    figure_recall()
    figure_client()
    figure_recipe()
    figure_metrics()
