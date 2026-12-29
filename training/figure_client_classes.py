"""Figure of the heatmaps per client and per class, in the style of AGRIFOLD Fig. 6, and figure of the errors.

Model: DINOv2 ViT-S/14 + SCAFFOLD, the run on the fixed split. Map: gatt of heatmap.py.
- client_classes: for every federated client x class pair, one correctly classified test image, chosen at random
  (seed 0) among the correct ones; on the left the original, on the right the gatt of the predicted class. Empty
  cells: the client has no images of that class in the test set.
- errors: test set of the fixed split (444), for every (true -> predicted class) pair the error with the highest
  confidence; original, gatt of the predicted class, gatt of the true class.
The white border added to make the image square is cropped in the figure (the map is computed with the border,
as in training).

--hmap g448_s4: gatt with the image at 448 px, mean
over 4 half-patch shifts, brought back to 224 px. It is finer but the model sees an input different from the
training one, so only "stable" images are used: the class predicted at 448 px is the one in predictions.csv
(224 px) in all 4 shifts. For the figures only: the measures stay on the gatt at 224 px.

Usage: python training/figure_client_classes.py --run <N> --out training/heatmap_client_classes
       python training/figure_client_classes.py --run <N> --hmap g448_s4 --out training/heatmap_g448s4
"""
import argparse, glob, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build_transforms, open_image, host_mask  # noqa: E402
from heatmap import load_run, maps_for, ROOT, RUNS  # noqa: E402
from heatmap_fine import gatt_variant, move  # noqa: E402

DESCR = {"g224": "gatt", "g448_s4": "gatt at 448 px (mean over 4 shifts of 7 px)"}
NOTE = {"g224": "", "g448_s4": ". Only images with the same predicted class at 224 and at 448 px"}
CLASSES = ["healthy", "brown_rot", "leaf_curl", "scab", "sharka", "psa", "brown_spot"]
NAMES = {"healthy": "healthy", "brown_rot": "brown rot", "leaf_curl": "peach leaf curl", "scab": "apple scab",
        "sharka": "sharka", "psa": "PSA", "brown_spot": "brown spot"}


def content_box(path, size):
    """Part of the 224x224 image without the white border of pad_to_square (rows and columns)."""
    with Image.open(path) as im:
        w, h = ImageOps.exif_transpose(im).size
    s = max(w, h)
    x0, y0 = (s - w) // 2 * size / s, (s - h) // 2 * size / s
    return int(round(y0)), int(round(y0 + h * size / s)), int(round(x0)), int(round(x0 + w * size / s))


class Hmaps:
    def __init__(self, run, dev, hmap="g224"):
        self.r, self.cfg, self.model, self.classes = load_run(run, dev)
        self.tf, self.dev, self.size = build_transforms(self.cfg["image_size"], train=False), dev, self.cfg["image_size"]
        self.hmap = hmap

    def __call__(self, rel_path, class_name):
        path = os.path.join(ROOT, rel_path)
        img = open_image(path, self.size)
        if self.hmap == "g448_s4":
            g = gatt_variant(self.model, path, self.classes.index(class_name), 448, True, self.dev)
        else:
            x = self.tf(img)[None].to(self.dev)
            g = maps_for(self.model, self.cfg, x, self.classes.index(class_name))["gatt"]
        r0, r1, c0, c1 = content_box(path, self.size)
        heldout = np.ones_like(g, bool)
        heldout[r0:r1, c0:c1] = False
        g = np.ma.masked_array(g / max(g[~heldout].max(), 1e-8), mask=heldout)  # no colour on the white border
        return np.asarray(img), g


@torch.no_grad()
def stable(M, P, size=448):
    """True where the class predicted at `size` px, with the host constraint, is the one in predictions.csv in all 4
    half-patch shifts used by gatt_variant."""
    tf = build_transforms(size, train=False)
    hm = torch.tensor(host_mask(P, M.classes), device=M.dev)
    d = M.model.patch // 2
    ok = np.ones(len(P), bool)
    for dx, dy in [(0, 0), (d, 0), (0, d), (d, d)]:
        for k in range(0, len(P), 32):
            imgs = [open_image(os.path.join(ROOT, p), size) for p in P.local_path.iloc[k:k + 32]]
            x = torch.stack([tf(move(im, dx, dy) if (dx or dy) else im) for im in imgs]).to(M.dev)
            with torch.autocast("cuda", dtype=torch.float16):
                lo = M.model(x).float()
            lo[~hm[k:k + 32]] = -1e4
            pred = np.array(M.classes)[lo.argmax(1).cpu().numpy()]
            ok[k:k + 32] &= pred == P.pred.iloc[k:k + 32].to_numpy()
    return ok


def show(ax, img, g=None):
    ax.imshow(img)
    if g is not None:
        ax.imshow(g, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def figure_client_classes(M, P, out, run, all_items):
    clients = sorted(P.fl_client.unique())
    absent = sorted(set(all_items) - set(clients))
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(clients), 2 * len(CLASSES), figsize=(2 * len(CLASSES) * 1.25, len(clients) * 1.45),
                             gridspec_kw=dict(wspace=0.03, hspace=0.12, top=0.91))
    choices = []
    for i, cl in enumerate(clients):
        for j, c in enumerate(CLASSES):
            a0, a1 = axes[i, 2 * j], axes[i, 2 * j + 1]
            ok = P[(P.fl_client == cl) & (P.label == c) & P.correct & P.stable]
            tot = ((P.fl_client == cl) & (P.label == c)).sum()
            correct = ((P.fl_client == cl) & (P.label == c) & P.correct).sum()
            if len(ok) == 0:
                for a in (a0, a1):
                    a.axis("off")
                if tot:
                    msg = "none correct" if correct == 0 else f"{correct} correct,\nnone stable at 448 px"
                    a0.text(1, 0.5, f"{tot} in the test set,\n{msg}", ha="center", va="center", fontsize=7,
                            color="#666", transform=a0.transAxes)
                continue
            p = ok.iloc[int(rng.integers(len(ok)))]
            img, g = M(p.local_path, c)
            show(a0, img); show(a1, img, g)
            a1.text(0.98, 0.03, f"{p[f'p_{c}']:.2f}", transform=a1.transAxes, ha="right", va="bottom", fontsize=6.5,
                    color="white", bbox=dict(facecolor="black", alpha=0.5, pad=1, lw=0))
            choices.append(dict(fl_client=cl, class_name=c, sha256=p.sha256, source=p.client, organ=p.organ,
                               host=p.host, p=float(p[f"p_{c}"]), correct_stable_in_cell=len(ok),
                               correct_in_cell=int(correct), in_cell=int(tot)))
        axes[i, 0].text(-0.06, 0.5, cl, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=9)
    for j, c in enumerate(CLASSES):
        axes[0, 2 * j].text(1.02, 1.06, NAMES[c], transform=axes[0, 2 * j].transAxes, ha="center", va="bottom",
                            fontsize=9.5)
    fig.suptitle(f"DINOv2 + SCAFFOLD (run {run}), {DESCR[M.hmap]} map of the predicted class: one correctly classified "
                 "test image per client and class\n(original | heatmap; probability at the bottom). "
                 f"Without images in the test set: {', '.join(absent) or 'none'}{NOTE[M.hmap]}", fontsize=10, x=0.01,
                 ha="left", y=1.0)
    fig.savefig(os.path.join(out, f"{run}_heatmap_client_classes.png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(out, f"{run}_heatmap_client_classes.pdf"), bbox_inches="tight")
    pd.DataFrame(choices).to_csv(os.path.join(out, f"{run}_heatmap_client_classes.csv"), index=False)


def figure_errors(M, P, v1, out, run):
    all_images = P[(~P.correct) & P.sha256.isin(v1)].copy()
    E = all_images[all_images.stable].copy()
    E["conf"] = [r[f"p_{r.pred}"] for _, r in E.iterrows()]
    E = E.sort_values("conf", ascending=False).drop_duplicates(["label", "pred"])
    E = E.sort_values(["label", "pred"], key=lambda s: s.map({c: i for i, c in enumerate(CLASSES)}))
    n = len(E)
    top = 0.975 if M.hmap == "g224" else 1 - 0.95 / (2.3 * n)  # space for a 3-line title
    fig, axes = plt.subplots(n, 3, figsize=(7.5, 2.3 * n), gridspec_kw=dict(wspace=0.06, hspace=0.42, top=top))
    for i, (_, p) in enumerate(E.iterrows()):
        img, gp = M(p.local_path, p.pred)
        _, gv = M(p.local_path, p.label)
        show(axes[i, 0], img); show(axes[i, 1], img, gp); show(axes[i, 2], img, gv)
        source = p.fl_client + ("" if p.client == p.fl_client else f" ({p.client})")
        axes[i, 0].set_title(f"{i + 1}. {source}\n{p.host}, {p.organ.replace(';', ' and ')}", fontsize=7.5, loc="left")
        axes[i, 1].set_title(f"predicted:\n{NAMES[p.pred]} ({p.conf:.2f})", fontsize=7.5, loc="left", color="#b00")
        axes[i, 2].set_title(f"true:\n{NAMES[p.label]} ({p[f'p_{p.label}']:.2f})", fontsize=7.5, loc="left",
                             color="#060")
    if M.hmap == "g224":
        title = (f"Run {run}: errors on the test set of the fixed split, the most confident for each confusion "
                  f"(gatt of the predicted and true class)")
    else:
        title = (f"Run {run}: errors on the test set of the fixed split, the most confident for each confusion\n"
                  f"{DESCR[M.hmap]}, predicted and true class.\nOnly errors with the same predicted class at 224 and at 448 px")
    fig.suptitle(title, fontsize=9, x=0.01, ha="left", y=0.997)
    fig.savefig(os.path.join(out, f"{run}_heatmap_errors.png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(out, f"{run}_heatmap_errors.pdf"), bbox_inches="tight")
    E[["sha256", "fl_client", "client", "host", "organ", "label", "pred", "conf", "local_path"]].to_csv(
        os.path.join(out, f"{run}_heatmap_errors.csv"), index=False)
    print(f"{n} errors in the figure (out of {len(all_images)} in the test set of the fixed split, "
          f"of which {len(E_stab := all_images[all_images.stable])} stable)")
    swaps = set(map(tuple, all_images[["label", "pred"]].to_numpy())) - set(map(tuple, E_stab[["label", "pred"]].to_numpy()))
    if swaps:
        print("confusions without stable errors, excluded from the figure:", sorted(swaps))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=132)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hmap", choices=["g224", "g448_s4"], default="g224")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    r = glob.glob(f"{RUNS}/{a.run:03d}_*")[0]
    du = pd.read_csv(f"{r}/data_used.csv")[["sha256", "fl_client"]].drop_duplicates("sha256")
    P = pd.read_csv(f"{r}/eval_test/predictions.csv").merge(du, on="sha256", how="left")
    v1 = set(pd.read_csv(glob.glob(f"{RUNS}/old_9client/017_*/eval_test/predictions.csv")[0]).sha256)
    M = Hmaps(a.run, dev, a.hmap)
    P["stable"] = stable(M, P) if a.hmap == "g448_s4" else True
    print(f"test images stable at 448 px: {int(P.stable.sum())} out of {len(P)}")
    figure_client_classes(M, P, a.out, a.run, pd.read_csv(f"{r}/data_used.csv").fl_client.dropna().unique())
    figure_errors(M, P, v1, a.out, a.run)
    print("figures in", a.out)
