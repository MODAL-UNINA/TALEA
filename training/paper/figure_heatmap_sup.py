#!/usr/bin/env python3
"""Heatmaps for the supplementary material: the maps of the three backbones side by side on the same photo,
on republishable photos and without the VLM columns.

- Models: the final configurations with SCAFFOLD, seed 42: DINOv2 ViT-S/14 run 132 (gatt, the map measured in
  Table S12), ConvNeXt-Tiny run 131 and VGG16-ECA run 174 (Grad-CAM on the last convolutional block). Maps at 224 px,
  as in the measurements; no averaging over shifts.
- Images: test set of the development split (test v1, 444), classified correctly by DINOv2, with a licence that allows
  republishing them modified (CC0, public domain, CC BY; as in figure_examples.py). Two per class, chosen at random
  (seed 0), first among those that ConvNeXt and VGG16-ECA also classify correctly, the second from another source if
  there is one. For brown spot none is correct for all three: those correct for DINOv2 are taken. All maps are for the
  true class; the number is the probability of the true class, on a red background if that model gets the photo
  wrong. Sharka is absent: in test v1 it has 3 images and none is classified correctly with a free licence.
- The lesion masks (PlantSeg) are not used: those images are CC BY-NC collected from the web.

The maps are computed with the functions of training/heatmap.py (load_run, maps_for) and figure_client_classes.py
(content_box), unmodified. Photo and map are blended into a single RGB image (half and half).

Writes figure_heatmap_sup.pdf/.png and credit_lines_heatmap_sup.csv (supplementary, 12 photos) and figure_heatmap.pdf/.png
and credit_lines_heatmap.csv (main text: the first photo of each class, the same images 1, 3, 5, 7, 9, 11).

Usage, from the repository root:
  CUDA_VISIBLE_DEVICES=1 python training/paper/figure_heatmap_sup.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, TRAINING)
import figure_a1_a3 as st  # noqa: E402
from data import build_transforms, open_image  # noqa: E402
from figure_client_classes import content_box  # noqa: E402
from heatmap import ROOT, RUNS, load_run, maps_for  # noqa: E402

plt = st.plt
MODELS = [(132, "gatt", "DINOv2\n(attention × gradient)"), (131, "gradcam", "ConvNeXt-Tiny\n(Grad-CAM)"),
           (174, "gradcam", "VGG16-ECA\n(Grad-CAM)")]
LICENCES_OK = ("CC0", "PD", "CC-BY-3", "CC-BY-4")
CLASSES = [("healthy", "Healthy"), ("brown_rot", "Brown rot"), ("leaf_curl", "Peach leaf curl"), ("scab", "Scab"),
          ("psa", "PSA"), ("brown_spot", "Brown spot")]
HOST = {"kiwi": "kiwifruit"}
PER_CLASS = 2


class Hmap:
    def __init__(self, run, key, dev):
        self.r, self.cfg, self.model, self.classes = load_run(run, dev)
        self.size, self.key, self.dev = self.cfg["image_size"], key, dev
        self.tf = build_transforms(self.size, train=False)

    def __call__(self, rel_path, class_name):
        img = open_image(os.path.join(ROOT, rel_path), self.size)
        x = self.tf(img)[None].to(self.dev)
        g = maps_for(self.model, self.cfg, x, self.classes.index(class_name))[self.key]
        return np.asarray(img), np.asarray(g, dtype=float)


def predictions(run):
    r = glob.glob(f"{RUNS}/{run:03d}_*")[0]
    return pd.read_csv(f"{r}/eval_test/predictions.csv")


def choose(P):
    rows = []
    for c, _ in CLASSES:
        base = P[(P.label == c) & P.lic_ok & P.v1 & (P[f"pred_{MODELS[0][0]}"] == c)].sample(frac=1, random_state=0)
        ok = pd.concat([base[base.all_right], base[~base.all_right]])  # first those correct for all three
        taken = []
        for _, r in ok.iterrows():
            if len(taken) == PER_CLASS:
                break
            if taken and r.client == taken[0].client and (ok.client != taken[0].client).any():
                continue
            taken.append(r)
        assert len(taken) == PER_CLASS, (c, len(ok))
        rows += taken
    return pd.DataFrame(rows)


def main(compact=False):
    """compact=True: the main-text figure (figure_heatmap), the first of the two photos of each class."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    P = predictions(MODELS[0][0])
    for run, _, _ in MODELS:
        Q = predictions(run).set_index("sha256")
        assert set(Q.index) == set(P.sha256), run  # same test set for the three models
        P[f"pred_{run}"] = P.sha256.map(Q.pred)
        P[f"p_{run}"] = [Q.loc[s, f"p_{c}"] for s, c in zip(P.sha256, P.label)]
    P["all_right"] = np.all([P[f"pred_{run}"] == P.label for run, _, _ in MODELS], axis=0)
    P["v1"] = P.sha256.isin(set(pd.read_csv(glob.glob(f"{RUNS}/old_9client/017_*/eval_test/predictions.csv")[0]).sha256))
    M = pd.concat([pd.read_csv(f, low_memory=False) for f in glob.glob(os.path.join(ROOT, "*_manifest.csv"))],
                  ignore_index=True).drop_duplicates("sha256").set_index("sha256")
    P["lic"] = P.sha256.map(M.license).astype(str)
    P["lic_ok"] = P.lic.str.startswith(LICENCES_OK)
    S = choose(P)
    if compact:
        S = S.iloc[::PER_CLASS]
    hmaps = [Hmap(run, k, dev) for run, k, _ in MODELS]

    ngr = 2  # two groups side by side (photo + 3 maps each)
    nlines = len(S) // ngr
    high = nlines * 1.2 + 0.45
    fig, axes = plt.subplots(nlines, 4 * ngr, figsize=(st.WIDE, high),
                             gridspec_kw=dict(wspace=0.05, hspace=0.30, left=0.005 if compact else 0.035,
                                              right=0.985, top=1 - 0.5 / high,
                                              bottom=0.005))
    for a in axes[:, 4:].ravel():  # a little space between the two groups
        p = a.get_position()
        a.set_position([p.x0 + 0.012, p.y0, p.width, p.height])
    cmap = plt.get_cmap("jet")
    credit_lines = []
    for k, (_, p) in enumerate(S.iterrows()):
        i, group = divmod(k, ngr)
        ax = axes[i, 4 * group:4 * group + 4]
        path = os.path.join(ROOT, p.local_path)
        r0, r1, c0, c1 = content_box(path, hmaps[0].size)  # drop the white border, then centred square (display only)
        side = min(r1 - r0, c1 - c0)
        r0, c0 = r0 + (r1 - r0 - side) // 2, c0 + (c1 - c0 - side) // 2
        sl = (slice(r0, r0 + side), slice(c0, c0 + side))
        img = None
        for j, (mp, (run, _, _)) in enumerate(zip(hmaps, MODELS)):
            im, g = mp(p.local_path, p.label)
            im, g = im[sl] / 255, g[sl]
            g = (g - g.min()) / max(g.max() - g.min(), 1e-8)  # same scale for the three models
            img = im
            ax[j + 1].imshow(0.5 * im + 0.5 * cmap(g)[..., :3], interpolation="none")
            right = p[f"pred_{run}"] == p.label
            ax[j + 1].text(0.96, 0.04, f"{p[f'p_{run}']:.2f}", transform=ax[j + 1].transAxes, ha="right", va="bottom",
                           fontsize=5.6, color="white",
                           bbox=dict(facecolor="black" if right else "#d8435b", alpha=0.6 if right else 0.95,
                                     pad=0.6, lw=0))
        ax[0].imshow(img, interpolation="none")
        organ = str(p.organ).replace(";", ", ")
        name = f"({'abcdef'[k]}) {dict(CLASSES)[p.label]}: " if compact else f"({k + 1}) "
        ax[0].text(0.0, 1.03, f"{name}{HOST.get(p.host, p.host)}, {organ}", transform=ax[0].transAxes,
                   ha="left", va="bottom", fontsize=6.2 if compact else 5.8, color=st.INK if compact else st.INK2)
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
        if group == 0 and not compact:
            ax[0].text(-0.08, 0.5, dict(CLASSES)[p.label], transform=ax[0].transAxes, ha="right", va="center",
                       fontsize=7, weight="bold", rotation=90)
        m = M.loc[p.sha256]
        credit_lines.append(dict(n=k + 1, class_name=p.label, client=p.client, host=p.host, organ=p.organ,
                            **{f"p_{run}": round(float(p[f"p_{run}"]), 3) for run, _, _ in MODELS},
                            **{f"pred_{run}": p[f"pred_{run}"] for run, _, _ in MODELS},
                            licence=m.license, attribution=m.attribution, url=m.source_url, sha256=p.sha256))
    for group in range(ngr):
        for j, title in enumerate(["Photograph\n"] + [t for _, _, t in MODELS]):
            axes[0, 4 * group + j].set_title(title, fontsize=6.6, pad=11, weight="normal", linespacing=1.1)
    name = "figure_heatmap" if compact else "figure_heatmap_sup"
    st.save(fig, name)
    C = pd.DataFrame(credit_lines)
    C.to_csv(os.path.join(HERE, f"credit_lines_{name[7:]}.csv"), index=False)
    print(f"test v1 images correct for all three models and republishable: "
          f"{int((P.all_right & P.lic_ok & P.v1).sum())}")
    print(C[["n", "class_name", "client", "licence", "attribution", "url"]].to_string(index=False))


if __name__ == "__main__":
    main()
    main(compact=True)
