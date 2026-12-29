#!/usr/bin/env python3
"""One example per class.

Seven field photos among the 3161 used, chosen by eye among those whose licence allows republishing them
modified (CC0, public domain, CC BY; no NC, SA, ND, Apache or unknown licence). They are cropped to a
square and downscaled: for the CC BY ones the caption must say so ("cropped and resized").
Writes figure_examples.pdf/.png and credit_lines_examples.csv (author, licence, address) for writing the caption.

Usage, from the repository root:  python training/paper/figure_examples.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figure_a1_a3 as st  # noqa: E402

plt = st.plt
LICENCES_OK = ("CC0", "PD", "CC-BY-3", "CC-BY-4")  # CC-BY-NC/SA/ND do not pass: the prefix is different
SIDE_PX = 420  # side of the panels in the PDF: ~420 dpi at 25 mm

# class, sha256, (centre x, centre y, fraction of the short side) of the square crop, English name
CHOICES = [
    ("healthy", "8ef8dec355adb505f8960a4677ec1714e06060e15c782395eede71d74b4397af", (0.5, 0.5, 1.0), "Healthy"),
    ("brown_rot", "38ad09068de295347d6e5ac13318a20df14d015775a7bce82f0613f1c504d994", (0.5, 0.45, 0.85),
     "Brown rot"),
    ("leaf_curl", "5f3d3cf9a381ccbcc57ec77f0b00af145eb1dfed07a75ccf0e338682ac6ec0d9", (0.4, 0.5, 1.0),
     "Leaf curl"),
    ("scab", "3bf17dc8c245d24ac2b297d50696cff1a562c1d4b4cd0cbdf12fd91f69016380", (0.55, 0.5, 1.0),
     "Scab"),
    ("sharka", "c01959fbbba2a740e71bdcd4398ad2ab9f294d8a89461b7647672813d2b9e3fe", (0.5, 0.5, 1.0), "Sharka"),
    ("psa", "94b225e47b3abf1dbbee3358800a7d5d35ba6e1cd72ab025eecc464935448e71", (0.5, 1.0, 0.92),
     "PSA"),  # bottom: the top left holds the panel letter of the article
    ("brown_spot", "51eae32418bec249364385a38dddd89d1f308db7d8d2aa4f4ca98c536b4902d2", (0.5, 0.5, 1.0),
     "Brown spot"),
]
HOST = {"cherry": "cherry", "peach": "peach", "apple": "apple", "kiwi": "kiwifruit", "pear": "pear",
          "plum": "plum", "apricot": "apricot"}
ORGAN = {"leaf": "leaves", "fruit": "fruit", "shoot": "shoot", "flower": "flowers", "plant": "plant"}


def trim(im, cx, cy, f):
    w, h = im.size
    s = int(min(w, h) * f)
    x0 = int(np.clip(cx * w - s / 2, 0, w - s))
    y0 = int(np.clip(cy * h - s / 2, 0, h - s))
    im = im.crop((x0, y0, x0 + s, y0 + s))
    return im.resize((SIDE_PX, SIDE_PX), Image.LANCZOS) if s > SIDE_PX else im


def main():
    A = pd.read_csv(os.path.join(st.CV, "assignment.csv")).set_index("sha256")
    M = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob("*_manifest.csv")], ignore_index=True)
    M = M.drop_duplicates("sha256").set_index("sha256")
    rows = []
    fig, axes = plt.subplots(1, len(CHOICES), figsize=(st.WIDE, 1.5))
    for ax, ab, (cl, sha, (cx, cy, f), name) in zip(axes, st.AB, CHOICES):
        a, m = A.loc[sha], M.loc[sha]
        assert a.label == cl and st.CLASSES[st.AB.index(ab)] == cl, (cl, ab)
        assert str(m.license).startswith(LICENCES_OK), (cl, m.license)
        im = trim(Image.open(a.local_path).convert("RGB"), cx, cy, f)
        ax.imshow(np.asarray(im), interpolation="none")
        ax.set_axis_off()
        organs = [ORGAN.get(o, o) for o in str(a.organ).split(";")]
        ax.set_title(name if name == ab else f"{name} ({ab})", loc="center", fontsize=7.5, pad=3)
        ax.text(0.5, -0.06, f"{HOST.get(a.host, a.host)}, {' and '.join(organs)}", transform=ax.transAxes,
                ha="center", va="top", fontsize=7, color=st.INK2)
        rows.append({"class_name": cl, "abbr": ab, "client": a.fl_client, "host": a.host, "organ": a.organ,
                      "licence": m.license, "attribution": m.attribution, "url": m.source_url,
                      "side_original_px": int(min(m.width, m.height)), "sha256": sha})
    fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.12, wspace=0.06)
    st.save(fig, "figure_examples")
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(HERE, "credit_lines_examples.csv"), index=False)
    print(C[["abbr", "licence", "attribution", "url"]].to_string(index=False))


if __name__ == "__main__":
    main()
