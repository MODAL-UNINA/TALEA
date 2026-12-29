#!/usr/bin/env python3
"""Figures of the robustness checks and of the second opinion of the VLM.

Reads precomputed CSV files, recomputes no metrics. Same style as figure_a1_a3.py (imported from there).
- figure_split: random split by photo versus grouped split, DINOv2 (robustness/metrics.csv and
  comparisons.csv, from summary_robustness.py, part B).
- figure_partitions: SCAFFOLD - FedAvg in balanced accuracy per client partition and for the variants of the
  fair comparison (comparisons.csv, parts C and A). It is drawn only when all the rows are present; otherwise it says
  what is missing and writes nothing.
- figure_vlm: errors corrected and introduced by adding a second model, on the 2297 images never used for the
  VLM (second_opinion/fold_fusion/decisions.csv, from fold_fusion.py). Checks that it reproduces the counts of
  questions.csv and differences.csv.

Usage, from the repository root:  python training/paper/figure_b2_vlm.py
"""
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figure_a1_a3 as st  # noqa: E402  (style, colours, common functions)

plt = st.plt
TRAINING = st.TRAINING
B2 = os.path.join(TRAINING, "robustness")
VLM = os.path.join(TRAINING, "second_opinion", "fold_fusion")
INK, INK2, GRID, AXIS, BAND = st.INK, st.INK2, st.GRID, st.AXIS, st.BAND
BLUE, RED = "#1b64be", "#ec4647"  # diverging pair of the palette (blue 550, red)


def axes_horizontal(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


# ---------------------------------------------------------------- random split versus grouped split
def figure_split():
    M = pd.read_csv(os.path.join(B2, "metrics.csv")).set_index("config")
    C = pd.read_csv(os.path.join(B2, "comparisons.csv"))
    C = C[C.part == "B"].set_index("comparison")
    methods = [("centralised", "Centralised"), ("SCAFFOLD", "SCAFFOLD"), ("FedAvg", "FedAvg")]
    fig = plt.figure(figsize=(st.WIDE, 1.75))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.22, 0.85], wspace=0.1, left=0.105, right=0.985, top=0.72,
                          bottom=0.24)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)
    for ax, (met, title) in zip((ax1, ax2), (("acc", "Accuracy (95% CI)"), ("bacc", "Balanced accuracy (95% CI)"))):
        for i, (m, _) in enumerate(methods):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
            for k, (suff, full) in enumerate(((" (CV)", True), (", random split", False))):
                r = M.loc[m + suff]
                y = i + (k - 0.5) * 0.32
                ax.errorbar([r[met]], [y], xerr=[[r[met] - r[f"{met}_lo"]], [r[f"{met}_hi"] - r[met]]],
                            fmt=st.MRK[m], color=st.COL[m], ms=3.6, mfc=st.COL[m] if full else "white",
                            mec=st.COL[m], mew=0.9, elinewidth=0.9, capsize=0, zorder=3)
        ax.set_title(title)
        shown = [m + suff for m, _ in methods for suff in (" (CV)", ", random split")]  # only the rows in the plot
        lo, hi = np.floor(M.loc[shown, f"{met}_lo"].min() * 50) / 50, np.ceil(M.loc[shown, f"{met}_hi"].max() * 50) / 50
        ax.set_xlim(lo, hi)
        ax.set_xticks([t for t in ax.get_xticks() if lo - 1e-9 <= t < hi - 1e-9])  # the last one touches the next panel
        axes_horizontal(ax)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax1.set_yticks(range(len(methods)), [n for _, n in methods])
    ax1.set_ylim(len(methods) - 0.5, -0.5)

    ax3 = fig.add_subplot(gs[3])
    rows = [("SCAFFOLD − FedAvg, grouped split", "Grouped"), ("SCAFFOLD − FedAvg, random split", "Random")]
    ax3.axvline(0, color=INK2, lw=0.7, zorder=1)
    for i, (c, name) in enumerate(rows):
        r = C.loc[c]
        full = i == 0
        ax3.errorbar([r.d_bacc], [i], xerr=[[r.d_bacc - r.d_bacc_lo], [r.d_bacc_hi - r.d_bacc]], fmt="o", ms=3.6,
                     color=INK, mfc=INK if full else "white", mec=INK, mew=0.9, elinewidth=0.9, capsize=0, zorder=3)
        ax3.text(r.d_bacc, i + 0.2, f"rare {int(r.rare_only_first)} / {int(r.rare_only_second)}, "
                 f"{p_text(r.p_mcnemar_rare)}", ha="center", va="top", fontsize=7, color=INK2)
    ax3.set_yticks(range(len(rows)), [n for _, n in rows])
    ax3.set_ylim(len(rows) - 0.3, -0.5)
    ax3.set_xlim(-0.02, 0.16)
    ax3.set_xticks([0, 0.05, 0.1])
    ax3.set_title("SCAFFOLD − FedAvg")
    ax3.set_xlabel("Balanced accuracy (95% CI)")
    axes_horizontal(ax3)
    h = [Line2D([], [], marker="o", color=INK2, mfc=INK2, mec=INK2, ms=4, lw=0, label="grouped 5-fold CV"),
         Line2D([], [], marker="o", color=INK2, mfc="white", mec=INK2, mew=0.9, ms=4, lw=0,
                label="random 5-fold split (per photo)")]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.995), columnspacing=2)
    st.save(fig, "figure_split")


# ---------------------------------------------------------------- SCAFFOLD - FedAvg per client partition
# (part, comparison in comparisons.csv, label, prediction stated before the runs)
ROWS_C = [
    ("C", "10 original clients (CV)", "10 clients = sources (main)", "reference"),
    ("C", "12 client", "12 clients (minor sources split)", "persists"),
    ("C", "rare in iNaturalist", "rare classes held by iNaturalist", "shrinks"),
    ("C", "Dirichlet α 1,0", "Dirichlet α = 1.0", ""),
    ("C", "Dirichlet α 0,5", "Dirichlet α = 0.5", "grows as α decreases"),
    ("C", "Dirichlet α 0,1", "Dirichlet α = 0.1", ""),
]
ROWS_A = [  # optional: those present are drawn
    ("A", "SCAFFOLD (CV) − FedAvg with its own lr", "vs FedAvg with its own lr", ""),
    ("A", "SCAFFOLD (CV) − FedProx with its own lr and μ", "vs FedProx with its own lr and μ", ""),
    ("A", "SCAFFOLD, 5 client a round − FedAvg, 5 client a round", "5 of 10 clients per round", ""),
]


def figure_partitions(folder=None, name="figure_partitions"):
    from matplotlib.transforms import blended_transform_factory
    C = pd.read_csv(os.path.join(folder or B2, "comparisons.csv")).set_index(["part", "comparison"])
    missing = [c for p, c, _, _ in ROWS_C if (p, c) not in C.index]
    if missing:
        print("figure_partitions not written, missing:", "; ".join(missing))
        return
    rows_a = [r for r in ROWS_A if (r[0], r[1]) in C.index]
    if len(rows_a) < len(ROWS_A):
        print("figure_partitions without:", "; ".join(r[1] for r in ROWS_A if r not in rows_a))
    # positions: 0 and 7 are the headers of the two groups
    Y = list(range(1, 7)) + list(range(8, 8 + len(rows_a)))
    rows = ROWS_C + rows_a
    H = 0.85 + 0.18 * (len(Y) + 2)  # inches: fixed margins plus one row per entry
    fig, ax = plt.subplots(figsize=(st.WIDE, H))
    fig.subplots_adjust(left=0.27, right=0.62, top=1 - 0.36 / H, bottom=0.42 / H)
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    rif = C.loc[("C", "10 original clients (CV)"), "d_bacc"]
    ax.axvline(rif, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=1)
    if rows_a:
        ax.axhspan(6.5, Y[-1] + 0.5, color=BAND, lw=0, zorder=0)
    for y, (p, c, _, prev) in zip(Y, rows):
        r = C.loc[(p, c)]
        full = r.d_bacc_lo > 0
        ax.errorbar([r.d_bacc], [y], xerr=[[r.d_bacc - r.d_bacc_lo], [r.d_bacc_hi - r.d_bacc]], fmt="o", ms=3.6,
                    color=INK, mfc=INK if full else "white", mec=INK, mew=0.9, elinewidth=0.9, capsize=0, zorder=3)
        ax.text(0.64, y, f"{r.d_bacc:+.3f}", transform=tr, ha="left", va="center", fontsize=7, color=INK)
        ax.text(0.71, y, f"{int(r.rare_only_first)} / {int(r.rare_only_second)}, {p_text(r.p_mcnemar_rare)}",
                transform=tr, ha="left", va="center", fontsize=7, color=INK2)
        ax.text(0.86, y, prev, transform=tr, ha="left", va="center", fontsize=7, color=INK2, style="italic")
    for x, t in ((0.64, "Δ"), (0.71, "rare: only SCAFFOLD /\nonly the other"), (0.86, "expected under A2,\nwritten before")):
        ax.text(x, -0.65, t, transform=tr, ha="left", va="bottom", fontsize=7, color=INK2)
    lbl = ["Client partition"] + [e for _, _, e, _ in ROWS_C]
    if rows_a:
        lbl += ["Fair comparison (10 original clients)"] + [e for _, _, e, _ in rows_a]
    ax.set_yticks([0] + Y[:6] + ([7] + Y[6:] if rows_a else []), lbl)
    for k in ([0, 7] if rows_a else [0]):
        t = ax.get_yticklabels()[k]
        t.set_fontstyle("italic"), t.set_color(INK2)
    ax.set_ylim(Y[-1] + 0.5, -0.6)
    ax.set_xlabel("SCAFFOLD − FedAvg (or other method), balanced accuracy (95% CI)")
    axes_horizontal(ax)
    st.save(fig, name)


# ---------------------------------------------------------------- errors corrected and introduced
def figure_vlm():
    D = pd.read_csv(os.path.join(VLM, "decisions.csv"))
    D = D[D.split_saw == "train"]
    assert len(D) == 2297
    rare = D.label.isin(["sharka", "psa", "brown_spot"]).to_numpy()
    assert rare.sum() == 202
    rows = [("F_CNX", "DIN", "+ ConvNeXt-Tiny"), ("F_VGG", "DIN", "+ VGG16-ECA"),
             ("E3", "DIN", "+ both CNNs (ensemble)"), ("F_VLM", "DIN", "+ VLM"), ("E3+VLM", "E3", "+ VLM")]
    counts = []
    for new, base, _ in rows:
        ok_n, ok_b = (D[new] == D.label).to_numpy(), (D[base] == D.label).to_numpy()
        counts.append({"new": new, "base": base,
                      "correct": int((ok_n & ~ok_b).sum()), "introduced": int((~ok_n & ok_b).sum()),
                      "correct_rare": int((ok_n & ~ok_b & rare).sum()),
                      "introduced_rare": int((~ok_n & ok_b & rare).sum())})
    K = pd.DataFrame(counts).set_index(["new", "base"])
    # check against the CSV files of fold_fusion.py
    Q = pd.read_csv(os.path.join(VLM, "questions.csv")).set_index("question")
    assert tuple(K.loc[("F_VLM", "DIN"), ["correct", "introduced"]]) == (Q.loc["Q1", "best_first"],
                                                                         Q.loc["Q1", "best_second"])
    assert tuple(K.loc[("E3+VLM", "E3"), ["correct", "introduced"]]) == (Q.loc["Q3", "best_first"],
                                                                         Q.loc["Q3", "best_second"])
    Df = pd.read_csv(os.path.join(VLM, "differences.csv"))
    Df = Df[Df.subset.str.startswith("Main set")].set_index("comparison")
    for new, base, conf in (("F_VLM", "DIN", "F_VLM − DIN"), ("E3+VLM", "E3", "E3+VLM − E3"),
                              ("F_CNX", "DIN", "F_CNX − DIN"), ("E3", "DIN", "E3 − DIN")):
        assert tuple(K.loc[(new, base), ["correct_rare", "introduced_rare"]]) == \
            (Df.loc[conf, "rare_only_first"], Df.loc[conf, "rare_only_second"]), conf
    print(K.to_string())

    Y = [1, 2, 3, 4, 6]  # row positions; 0 and 5 are the headers of the two groups
    fig, axes = plt.subplots(1, 2, figsize=(st.WIDE, 2.3), sharey=True)
    panels = (("", "All 2297 images"), ("_rare", "202 rare-class images"))
    for ax, (suff, title) in zip(axes, panels):
        ax.axhspan(4.5, 6.5, color=BAND, lw=0, zorder=0)
        ax.axvline(0, color=INK2, lw=0.7, zorder=2)
        mx = max(K[f"correct{suff}"].max(), K[f"introduced{suff}"].max())
        for i, (new, base, _) in zip(Y, rows):
            c, n = K.loc[(new, base), f"correct{suff}"], K.loc[(new, base), f"introduced{suff}"]
            ax.barh(i, c, height=0.55, color=BLUE, zorder=3)
            ax.barh(i, -n, height=0.55, color=RED, zorder=3)
            ax.text(c + mx * 0.03, i, str(c), va="center", ha="left", fontsize=7, color=INK)
            ax.text(-n - mx * 0.03, i, str(n), va="center", ha="right", fontsize=7, color=INK)
        lim = mx * 1.25
        ax.set_xlim(-lim * 0.75, lim)
        ticks = [t for t in ax.get_xticks() if -lim * 0.75 <= t <= lim]
        ax.set_xticks(ticks, [f"{abs(int(t))}" for t in ticks])
        ax.set_title(title)
        axes_horizontal(ax)
    axes[0].set_yticks([0] + Y[:4] + [5] + Y[4:], ["Added to DINOv2"] + [e for _, _, e in rows[:4]]
                       + ["Added to the ensemble"] + [e for _, _, e in rows[4:]])
    for k in (0, 5):
        t = axes[0].get_yticklabels()[k]
        t.set_fontstyle("italic"), t.set_color(INK2)
    axes[0].set_ylim(6.5, -0.5)
    fig.text(0.6, 0.02, "Images whose prediction changes (left: new errors; right: errors corrected)", ha="center",
             va="bottom")
    h = [Patch(color=BLUE, label="errors corrected"), Patch(color=RED, label="new errors")]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.6, 0.995), columnspacing=2,
               handlelength=1.2)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.78, bottom=0.17, wspace=0.08)
    st.save(fig, "figure_vlm")


if __name__ == "__main__":
    figure_split()
    figure_partitions()
    figure_vlm()
