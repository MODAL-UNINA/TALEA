#!/usr/bin/env python3
"""Client × class figure (alternative to Table tab:clients of the paper): images per client and class, all the
3161 images, clients in order of size, rare classes on the right. Colour = count in discrete bins on a
sequential blue scale (steps 250-700 of the reference palette: the lightest stays distinguishable from an empty
cell); the number is written in every non-empty cell, so colour does not carry the information alone.
Usage, from the repository root:  python training/paper/figure_client_classes.py
Writes figure_client_classes.pdf and .png into this folder."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(os.path.dirname(HERE), "cv")
CLASSES = ["healthy", "brown_rot", "leaf_curl", "scab", "sharka", "psa", "brown_spot"]
AB = ["H", "BR", "LC", "Sc", "Sh", "PSA", "BS"]
NAMES = {"inaturalist": "iNaturalist", "peach": "PeachDiseaseVisionDB", "plantseg": "PlantSeg",
        "nzdl": "NZDLPlantDisease-v1", "applescabfds": "AppleScabFDs", "roboflow_kiwi": "Roboflow kiwifruit",
        "diamos": "DiaMOS Plant", "bugwood": "Bugwood", "plantdoc": "PlantDoc", "further_sources": "Minor sources"}
BORDERS = [1, 10, 50, 100, 200, 400, 10_000]
LABELS = ["1–9", "10–49", "50–99", "100–199", "200–399", "≥400"]
BLUE = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]  # steps 250, 350, 450, 550, 650, 700
EMPTY, TEXT, TEXT_2, GRID = "#f2f2f2", "#1f1f1f", "#5c5c5c", "#ffffff"

A = pd.read_csv(os.path.join(CV, "assignment.csv"))
M = pd.crosstab(A.fl_client, A.label).reindex(columns=CLASSES, fill_value=0)
M = M.loc[M.sum(axis=1).sort_values(ascending=False).index]
assert M.to_numpy().sum() == 3161
n_r, n_c = M.shape

plt.rcParams.update({"font.size": 8, "font.family": ["STIXGeneral"], "axes.linewidth": 0,
                     "pdf.fonttype": 42})  # STIX, Times design, TrueType (see FONT in figure_a1_a3.py)
fig, ax = plt.subplots(figsize=(3.5, 3.15))
cmap, norm = ListedColormap(BLUE), BoundaryNorm(BORDERS, len(BLUE))
GAP = 0.06
for i, cl in enumerate(M.index):
    for j, c in enumerate(CLASSES):
        v = int(M.loc[cl, c])
        x = j + (0.35 if j >= 4 else 0)  # small gap before the rare classes
        col = EMPTY if v == 0 else cmap(norm(v))
        ax.add_patch(Rectangle((x + GAP / 2, i + GAP / 2), 1 - GAP, 1 - GAP, facecolor=col, edgecolor="none"))
        if v:
            ax.text(x + 0.5, i + 0.5, str(v), ha="center", va="center", fontsize=7,
                    color="white" if v >= 50 else TEXT)
    ax.text(n_c + 0.35 + 0.25, i + 0.5, str(int(M.loc[cl].sum())), ha="left", va="center", fontsize=7, color=TEXT_2)
tot = M.sum(axis=0)
for j, c in enumerate(CLASSES):
    x = j + (0.35 if j >= 4 else 0)
    ax.text(x + 0.5, n_r + 0.45, str(int(tot[c])), ha="center", va="center", fontsize=7, color=TEXT_2)
ax.text(n_c + 0.35 + 0.25, n_r + 0.45, str(int(tot.sum())), ha="left", va="center", fontsize=7, color=TEXT_2)

ax.set_xlim(0, n_c + 1.3)
ax.set_ylim(n_r + 0.9, -1.15)
ax.set_yticks(np.arange(n_r) + 0.5, [NAMES[c] for c in M.index])
ax.set_xticks([j + 0.5 + (0.35 if j >= 4 else 0) for j in range(n_c)] + [n_c + 0.35 + 0.55], AB + ["Total"])
ax.xaxis.tick_top()
ax.tick_params(length=0, pad=2)
ax.tick_params(axis="x", pad=5)  # space between the classes and the "rare classes" label
for t in ax.get_xticklabels()[4:7]:
    t.set_fontweight("bold")
ax.get_xticklabels()[-1].set_color(TEXT_2)
# bracket above the rare classes
x0, x1 = 4 + 0.35 + 0.1, 7 + 0.35 - 0.1
ax.plot([x0, x0, x1, x1], [-0.62, -0.78, -0.78, -0.62], color=TEXT_2, lw=0.6, clip_on=False)
ax.text((x0 + x1) / 2, -0.9, "rare classes", ha="center", va="bottom", fontsize=7, color=TEXT_2)
ax.text(-0.1, n_r + 0.45, "Total", ha="right", va="center", fontsize=8, color=TEXT_2)
for s in ax.spines.values():
    s.set_visible(False)

# legend with discrete bins
lax = fig.add_axes([0.27, 0.035, 0.71, 0.03])
for k, (c, e) in enumerate(zip([EMPTY] + BLUE, ["0"] + LABELS)):
    lax.add_patch(Rectangle((k + 0.03, 0), 0.94, 1, facecolor=c, edgecolor="none"))
    lax.text(k + 0.5, -0.35, e, ha="center", va="top", fontsize=6, color=TEXT_2)
lax.set_xlim(0, 7)
lax.set_ylim(0, 1)
lax.axis("off")
fig.text(0.26, 0.05, "Images", ha="right", va="center", fontsize=7, color=TEXT_2)
fig.subplots_adjust(left=0.37, right=0.98, top=0.90, bottom=0.13)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"figure_client_classes.{ext}"), dpi=300)
print(M.assign(Total=M.sum(axis=1)).to_string())
print("written to", HERE)
