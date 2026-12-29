#!/usr/bin/env python3
"""Overview of TALEA (figure with the overview of the method): (a) federated training with the
10 clients, (b) diagnosis of a new photo with the second opinion of the VLM, (c) grouped evaluation on the 5 folds.

Few sentences inside the figure (the explanations are in the caption), one
colour per role (server and federated model blue like SCAFFOLD in the other figures, clients amber, VLM violet,
fusion indigo, rare classes red), icons instead of text (lock = the images stay on the client, bar = number of
images); in (b) a real photo (peach leaf curl, CC0). The bars inside (b) are a drawing, not data: they only show
that the classes impossible for the host are excluded and that the fusion combines the two distributions.

The numbers (images per client, rare classes per client) are read from cv/assignment.csv; the layout of the
test and validation deciles is checked against the fold<k>.csv files. Same style as the other figures
(figure_a1_a3.py).

Writes figure_schema, the paper figure with panels (a) and (b), and figure_schema_abc with (c) as well.

Usage:  python training/paper/figure_overview.py
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figure_a1_a3 as st  # noqa: E402

plt = st.plt
plt.rcParams["mathtext.fontset"] = "stix"
INK, INK2 = st.INK, st.INK2

# one colour per role: (light fill, edge/solid, dark)
BLUE = ("#e3effd", "#257de0", "#1b5fae")        # server and federated model (= SCAFFOLD in the other figures)
AMBER = ("#fff4e0", "#e9a23b", "#a8670f")      # clients, i.e. the data sources
PURPLE = ("#f1eafc", "#8b5cd6", "#5f37a3")      # VLM
INDIGO = ("#e9ebfb", "#4f5bd5", "#2f3a9e")     # fusion and diagnosis
RED = "#d8435b"                              # rare classes
GREEN = ("#e6f5ec", "#3d9b5f", "#24703f")      # leaf in the photo icon
GREY, BORDER = "#f4f4f4", "#c2c2c2"
SLATE = ("#eef1f6", "#5a6b8c", "#33415c")    # evaluation
FOLD = {"test": "#33415c", "val": "#2a9d8f", "train": "#e1e1e1"}

RARE = {"sharka": "Sh", "psa": "PSA", "brown_spot": "BS"}
NAMES = {"inaturalist": "iNaturalist", "peach": "PeachDisease-\nVisionDB", "plantseg": "PlantSeg",
        "nzdl": "NZDLPlant-\nDisease-v1", "applescabfds": "AppleScabFDs", "roboflow_kiwi": "Roboflow\nkiwifruit",
        "diamos": "DiaMOS Plant", "bugwood": "Bugwood", "plantdoc": "PlantDoc", "further_sources": "Minor sources"}
W_MM, H_MM = 190, 96


# ------------------------------------------------------------------ primitives
def box(ax, x, y, w, h, fc=GREY, ec=BORDER, lw=0.6, r=1.2, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))


def arrow(ax, x1, y1, x2, y2, col=INK2, lw=0.9, ms=7, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=col,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", zorder=3))


def text(ax, x, y, s, size=7, **kw):
    ax.text(x, y, s, fontsize=size, color=kw.pop("color", INK), ha=kw.pop("ha", "center"),
            va=kw.pop("va", "center"), linespacing=1.15, zorder=kw.pop("zorder", 4), **kw)


def pill(ax, x, y, s, fc, size=5.8, col="white", h=2.4, pad=0.9):
    """Rounded label with its left edge at x; returns the x where it ends."""
    w = 0.95 * len(s) * size / 7 * 1.45 + 2 * pad
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", fc=fc, ec="none",
                                zorder=4))
    text(ax, x + w / 2, y + h / 2 + 0.05, s, size=size, color=col, weight="bold", zorder=5)
    return x + w


# ------------------------------------------------------------------ icons
def lock(ax, x, y, s=1.0, col=AMBER[2]):
    """Lock with its base at (x, y), about 2.2*s mm wide."""
    ax.add_patch(Wedge((x + 1.1 * s, y + 1.5 * s), 0.75 * s, 0, 180, width=0.28 * s, fc=col, ec="none", zorder=5))
    ax.add_patch(FancyBboxPatch((x, y), 2.2 * s, 1.6 * s, boxstyle=f"round,pad=0,rounding_size={0.3 * s}", fc=col,
                                ec="none", zorder=5))
    ax.add_patch(Circle((x + 1.1 * s, y + 0.85 * s), 0.25 * s, fc="white", ec="none", zorder=6))


def server(ax, x, y, col=BLUE[1]):
    """Three stacked units, base at (x, y), about 5 x 6.6 mm."""
    for k in range(3):
        yy = y + k * 2.2
        ax.add_patch(FancyBboxPatch((x, yy), 5, 1.8, boxstyle="round,pad=0,rounding_size=0.4", fc=col, ec="none",
                                    zorder=4))
        ax.add_patch(Circle((x + 0.9, yy + 0.9), 0.32, fc="white", ec="none", zorder=5))
        ax.plot([x + 2.0, x + 4.2], [yy + 0.9, yy + 0.9], color="white", lw=0.6, zorder=5)


# real photo in panel (b): peach leaf curl, iNaturalist 159170870, CC0 (the same as in figure_examples, one of the 3161).
# It is in photo_schema/ next to the script; in the data set it is in inaturalist/leaf_curl/.
PHOTO = ("159170870_274997724.jpg", "5f3d3cf9a381ccbcc57ec77f0b00af145eb1dfed07a75ccf0e338682ac6ec0d9",
        (0.5, 0.5, 1.0))


def photo(ax, x, y, s=12, hs=None):
    """The field photo, base at (x, y), s mm wide and hs mm high (crop with that ratio), rounded corners."""
    hs = hs or s
    name, sha, (cx, cy, f) = PHOTO
    p = next(q for q in (os.path.join(HERE, "photo_schema", name),
                         os.path.join(os.path.dirname(os.path.dirname(HERE)), "inaturalist", "leaf_curl", name))
             if os.path.exists(q))
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == sha, p
    im = Image.open(p).convert("RGB")
    w, h = im.size
    r = s / hs  # width / height of the crop
    cw = int(min(w, h * r) * f)
    ch = int(cw / r)
    x0 = int(np.clip(cx * w - cw / 2, 0, w - cw))
    y0 = int(np.clip(cy * h - ch / 2, 0, h - ch))
    im = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((int(600 * r), 600), Image.LANCZOS)
    frame = FancyBboxPatch((x, y), s, hs, boxstyle="round,pad=0,rounding_size=1.0", fc="none", ec="none")
    ax.add_patch(frame)
    img = ax.imshow(np.asarray(im), extent=(x, x + s, y, y + hs), interpolation="lanczos", zorder=4, aspect="auto")
    img.set_clip_path(frame)
    box(ax, x, y, s, hs, fc="none", ec=GREEN[2], lw=0.8, r=1.0, z=5)


def bars(ax, x, y, w, h, val, col, forbidden=(), evid=None):
    """Drawn distribution over 7 classes: those excluded for the host are grey dashes."""
    n = len(val)
    bw = w / n
    for k, v in enumerate(val):
        if k in forbidden:
            ax.plot([x + k * bw + 0.2 * bw, x + (k + 0.8) * bw], [y + 0.25, y + 0.25], color="#b5b5b5", lw=0.9,
                    solid_capstyle="round", zorder=5)
            continue
        c = col if evid is None or k == evid else col + "88"
        ax.add_patch(Rectangle((x + k * bw + 0.1 * bw, y), 0.8 * bw, max(v, 0.04) * h, fc=c, ec="none", zorder=5))
    ax.plot([x, x + w], [y, y], color=INK2, lw=0.4, zorder=6)


# ------------------------------------------------------------------ figure
def main(without_c=False):
    A = pd.read_csv(os.path.join(st.CV, "assignment.csv"))
    n = A.fl_client.value_counts()
    rare = A[A.label.isin(RARE)].groupby("fl_client").label.unique()
    n_rare_test = int(A.label.isin(RARE).sum())
    assert len(n) == 10 and n.sum() == 3161

    y0 = 22.3 if without_c else 0  # without (c) the figure loses the bottom band
    fig = plt.figure(figsize=(W_MM / 25.4, (H_MM - y0) / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(y0, H_MM)
    ax.axis("off")
    YT = H_MM - 3.5

    # ---------------------------------------------------------- (a) federated training
    text(ax, 1, YT, "(a) Federated training", size=8, ha="left", weight="bold")
    xs, ys, ws, hs = 31, 77, 44, 11.5
    box(ax, xs, ys, ws, hs, fc=BLUE[0], ec=BLUE[1], lw=0.9)
    server(ax, xs + 3, ys + 2.4)
    text(ax, xs + 9.5, ys + 7.6, "Server", size=7.5, weight="bold", ha="left")
    text(ax, xs + 9.5, ys + 3.6, "SCAFFOLD aggregation", size=7, ha="left", color=BLUE[2])

    wc, hc, gap = 19.6, 14, 1.5
    yc = [44.5, 44.5 - hc - gap]
    top = yc[0] + hc + 1.0
    xd, xu = 42, 64
    arrow(ax, xd, ys, xd, top, col=BLUE[1], lw=1.1)
    arrow(ax, xu, top, xu, ys, col=AMBER[1], lw=1.1)
    ym = (ys + top) / 2 + 0.3
    text(ax, xd - 1.5, ym + 1.6, "global model", size=6.5, ha="right", color=BLUE[2])
    text(ax, xd - 1.5, ym - 1.6, r"$w,\ c$", size=7.5, ha="right", color=BLUE[2])
    text(ax, xu + 1.5, ym + 1.6, "local update", size=6.5, ha="left", color=AMBER[2])
    text(ax, xu + 1.5, ym - 1.6, r"$\Delta w_i,\ \Delta c_i$", size=7.5, ha="left", color=AMBER[2])
    text(ax, (xd + xu) / 2, ym, "every round,\nall 10 clients", size=6.2, color=INK2, style="italic")
    # line that gathers the clients under the arrows
    ax.plot([1 + wc / 2, 1 + 4 * (wc + gap) + wc / 2], [top, top], color=BORDER, lw=0.8, zorder=2)
    for c in range(5):
        ax.plot([1 + c * (wc + gap) + wc / 2] * 2, [top, yc[0] + hc], color=BORDER, lw=0.8, zorder=2)

    nmax = n.max()
    for k, cl in enumerate(n.index):  # clients in order of size
        r, c = divmod(k, 5)
        x, y = 1 + c * (wc + gap), yc[r]
        box(ax, x, y, wc, hc, fc=AMBER[0], ec=AMBER[1], lw=0.7)
        lock(ax, x + wc - 3.0, y + hc - 3.0, s=0.95)
        two = "\n" in NAMES[cl]
        text(ax, x + 1.2, y + hc - (4.4 if two else 3.0), NAMES[cl], size=6.4, weight="bold", ha="left")
        lb = (wc - 8.0) * n[cl] / nmax
        ax.add_patch(Rectangle((x + 1.2, y + 4.7), lb, 1.7, fc=AMBER[1], ec="none", zorder=4))
        text(ax, x + 1.2 + lb + 0.8, y + 5.55, f"{n[cl]}", size=6.2, ha="left", color=AMBER[2])
        xp = x + 1.2
        for cls, ab in RARE.items():
            if cl in rare and cls in rare[cl]:
                xp = pill(ax, xp, y + 1.1, ab, RED) + 0.6

    # legend of (a)
    yl = yc[1] - 4.0
    lock(ax, 1.4, yl - 0.9, s=0.95)
    text(ax, 4.6, yl, "images never leave the client", size=6.3, ha="left", color=INK2)
    ax.add_patch(Rectangle((38.5, yl - 0.85), 5, 1.7, fc=AMBER[1], ec="none"))
    text(ax, 44.5, yl, "images", size=6.3, ha="left", color=INK2)
    xp = pill(ax, 55, yl - 1.2, "Sh", RED) + 0.5
    xp = pill(ax, xp, yl - 1.2, "PSA", RED) + 0.5
    xp = pill(ax, xp, yl - 1.2, "BS", RED) + 1.0
    text(ax, xp, yl, "rare classes on the client", size=6.3, ha="left", color=INK2)

    # ---------------------------------------------------------- (b) diagnosis of a new photo
    x0 = 113
    text(ax, x0, YT, "(b) Diagnosis of a new photo", size=8, ha="left", weight="bold")
    photo(ax, x0 + 15.5, 76.9, s=18.0, hs=13.5)
    xh = pill(ax, x0 + 38, 82.5, "host: peach", "#5c5c5c", size=6.3, h=2.8, pad=1.2)
    text(ax, x0 + 35.9, 83.9, "+", size=8, color=INK2)

    hb, yb = 17, 56.5
    forbidden = (3, 5, 6)  # drawing: the classes the host excludes
    pfl = [0.30, 0.55, 1.0, 0, 0.12, 0, 0]
    pvl = [0.20, 1.0, 0.75, 0, 0.18, 0, 0]
    pfu = [0.22, 0.85, 1.0, 0, 0.12, 0, 0]
    for xb, fill, title, rows, p, sim in (
            (x0, BLUE, "Federated model", "DINOv2 ViT-S/14\ntrained with SCAFFOLD", pfl, r"$p_{\mathrm{FL}}$"),
            (x0 + 40, PURPLE, "Second opinion: VLM", "Qwen2.5-VL-7B, not trained,\nnever sees training images",
             pvl, r"$p_{\mathrm{VLM}}$")):
        box(ax, xb, yb, 36, hb, fc=fill[0], ec=fill[1], lw=0.9)
        text(ax, xb + 18, yb + hb - 2.6, title, size=7.3, weight="bold", color=fill[2])
        text(ax, xb + 18, yb + hb - 7.2, rows, size=6.3, color=INK)
        bars(ax, xb + 11, yb + 1.5, 14, 4.2, p, fill[1], forbidden)
        text(ax, xb + 9.6, yb + 3.2, sim, size=7, ha="right", color=fill[2])
    arrow(ax, x0 + 20, 76.9, x0 + 17, yb + hb, col=INK2, rad=0.1)
    arrow(ax, (x0 + 38 + xh) / 2, 82.5, x0 + 58, yb + hb, col=INK2, rad=-0.15)

    yf, hf = 37.5, 13.5
    box(ax, x0 + 6, yf, 64, hf, fc=INDIGO[0], ec=INDIGO[1], lw=0.9)
    text(ax, x0 + 9, yf + hf - 2.7, "Fusion on the classes possible for the host", size=7.1, weight="bold",
          color=INDIGO[2], ha="left")
    text(ax, x0 + 27, yf + 5.6, r"$p(c) \propto p_{\mathrm{FL}}(c)^{a}\; p_{\mathrm{VLM}}(c)^{1-a}$", size=8)
    text(ax, x0 + 27, yf + 1.9, r"$a$ set on field validation images", size=6.3, color=INK2)
    bars(ax, x0 + 51, yf + 1.6, 15, 6.2, pfu, INDIGO[1], forbidden, evid=2)
    arrow(ax, x0 + 18, yb, x0 + 27, yf + hf, col=BLUE[1], lw=1.1)
    arrow(ax, x0 + 58, yb, x0 + 49, yf + hf, col=PURPLE[1], lw=1.1)

    box(ax, x0 + 24, 27.6, 28, 6.4, fc=INDIGO[2], ec=INDIGO[2], lw=0.9, r=3.2)
    text(ax, x0 + 38, 30.8, "diagnosis", size=7.5, weight="bold", color="white")
    arrow(ax, x0 + 38, yf, x0 + 38, 34.0, col=INDIGO[1], lw=1.1)
    ax.plot([x0 + 56, x0 + 59.5], [30.8, 30.8], color="#b5b5b5", lw=0.9, solid_capstyle="round")
    text(ax, x0 + 61, 30.8, "class not possible\nfor the host", size=6.2, ha="left", color=INK2)

    # ---------------------------------------------------------- (c) evaluation
    ysep = 21.3
    ax.plot([109.5, 109.5], [ysep + 2.5, H_MM - 1], color=BORDER, lw=0.6)
    if without_c:  # only (a) and (b): the bottom part is cut
        st.save(fig, "figure_schema")
        return
    ax.plot([1, W_MM - 1], [ysep, ysep], color=BORDER, lw=0.6)
    text(ax, 1, ysep - 2.6, "(c) Evaluation: grouped five-fold cross-validation", size=8, ha="left", weight="bold")

    yb, hb = 2.2, 11.6  # the boxes of the flow
    ymid = yb + hb / 2
    steps = [(1, 25, AMBER, f"{n.sum()} images", "from the 10 clients"),
             (29.5, 28, SLATE, "Groups", "near-duplicates and\nphoto series, never split"),
             (62, 26, SLATE, "10 deciles", "balanced by class\nand by client")]
    for k, (x, w, fill, title, rows) in enumerate(steps):
        box(ax, x, yb, w, hb, fc=fill[0], ec=fill[1], lw=0.9)
        text(ax, x + w / 2, yb + hb - 3.0, title, size=7.3, weight="bold", color=fill[2])
        text(ax, x + w / 2, yb + 3.6, rows, size=6.3)
        if k < len(steps) - 1:
            arrow(ax, x + w + 0.3, ymid, steps[k + 1][0] - 0.3, ymid, col=INK2)
    arrow(ax, 88.3, ymid, 91.2, ymid, col=INK2)

    q, g = 2.3, 0.45
    xq, yq = 99.5, 0.6
    for d in range(10):
        text(ax, xq + d * (q + g) + q / 2, yq + 5 * (q + g) + 0.7, str(d), size=5.6, color=INK2)
    text(ax, xq - 1.2, yq + 5 * (q + g) + 0.7, "decile", size=5.6, color=INK2, ha="right")
    for k in range(5):
        y = yq + (4 - k) * (q + g)
        text(ax, xq - 1.2, y + q / 2, f"fold {k}", size=6.2, ha="right", color=INK2)
        test, val = {2 * k, 2 * k + 1}, (2 * k + 2) % 10  # checked against the fold files
        F = pd.read_csv(os.path.join(st.CV, f"fold{k}.csv")).merge(A[["sha256", "decile"]], on="sha256")
        dec = F.groupby("split").decile.unique().map(set)
        assert dec["test"] == test and dec["val"] == {val} and len(F) == 3161, (k, dict(dec))
        for d in range(10):
            col = FOLD["test"] if d in test else FOLD["val"] if d == val else FOLD["train"]
            ax.add_patch(FancyBboxPatch((xq + d * (q + g), y), q, q, boxstyle="round,pad=0,rounding_size=0.4",
                                        fc=col, ec="none"))
    xl = xq + 10 * (q + g) + 2.0
    for j, (col, name) in enumerate(((FOLD["test"], "test, 2 deciles"), (FOLD["val"], "validation, 1"),
                                     (FOLD["train"], "training, 7"))):
        y = ymid + 2.6 - 3.4 * j - q / 2
        ax.add_patch(FancyBboxPatch((xl, y), q, q, boxstyle="round,pad=0,rounding_size=0.4", fc=col, ec="none"))
        text(ax, xl + q + 1.0, y + q / 2, name, size=6.2, ha="left", color=INK2)

    xr = 159
    arrow(ax, xr - 5.2, ymid, xr - 0.3, ymid, col=INK2)
    box(ax, xr, yb, W_MM - 1 - xr, hb, fc=SLATE[0], ec=FOLD["test"], lw=0.9)
    text(ax, (xr + W_MM - 1) / 2, yb + hb - 3.0, "Each image tested once", size=7.3, weight="bold",
          color=SLATE[2])
    text(ax, (xr + W_MM - 1) / 2, yb + 3.6, f"{n_rare_test} rare-class images;\ngroup bootstrap, McNemar",
          size=6.3)

    st.save(fig, "figure_schema_abc")


if __name__ == "__main__":
    main(without_c=True)  # the paper figure: only (a) and (b)
    main()  # variant with (c) as well
