"""Heatmaps of the final models and quantitative measure on the plantseg lesion masks.

For DINOv2 the Grad-CAM of model.gradcam() (the one in eval_test/gradcam.png) hooks onto the final patch tokens.
The head uses [final CLS, mean of the final patches], and the final CLS does not depend on the final patches: that
map only sees the "mean of the patches" branch. Here these maps are compared for the ViTs:
- tok: Grad-CAM on the final patch tokens (as in model.gradcam);
- blk: Grad-CAM on the tokens at the output of norm1 of the last block. The gradient flows both through the patch
  branch and through the CLS, via the attention of the last block. It is the recipe usually used for ViTs
  (pytorch-grad-cam);
- att: attention of the CLS on the patches in the last block, mean over the heads. Does not depend on the class:
  reference;
- gatt: attention of the last block weighted by its gradient, relu(dA * A) averaged over the heads, CLS row
  (Chefer et al., CVPR 2021, last-layer version). Depends on the class and is localised like att.
For the CNNs (VGG16-ECA, ConvNeXt) there is only "gradcam" on the last convolutional block (model.gradcam).

The figures use the predicted class (with the host constraint, from predictions.csv). The measure on the masks uses
the true class: the question is whether the evidence for the right disease lies on the lesion. Per-image metrics:
- pointing: the maximum of the map falls inside the mask (1/0);
- energy (energy): fraction of the map that falls inside the mask. A uniform map scores the area of the mask,
  which is the baseline;
- centre (centre): the central pixel falls in the mask (baseline of pointing).

Usage:
  python training/heatmap.py --runs <N> [<N> ...] --figure-run <N> --out training/heatmap_gatt
"""
import argparse, glob, json, os
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from PIL import Image, ImageOps

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build_transforms, open_image  # noqa: E402
from model import build_model, gradcam  # noqa: E402
from plots import plot_gradcam  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "training", "runs")


def load_run(n, device):
    r = glob.glob(f"{RUNS}/{n:03d}_*")[0]
    cfg = json.load(open(f"{r}/config.json"))
    ck = torch.load(f"{r}/best.pt", map_location="cpu", weights_only=True)
    m = build_model(cfg["arch"], len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["model"]); m.to(device).eval()
    return r, cfg, m, ck["classes"]


def vit_maps(model, x, target):
    """Maps tok, blk, att for DINOv2. x: 1,3,H,W. Returns a dict of H,W maps in [0,1]."""
    net = model.net
    extra = 1 + getattr(net, "num_register_tokens", 0)
    h, w = x.shape[-2] // model.patch, x.shape[-1] // model.patch
    st = {}

    def keep(name):
        def f(mod, inp, out):
            st[name] = out
            out.register_hook(lambda g: st.__setitem__(name + "_g", g))
        return f

    att = net.blocks[-1].attn

    def attn_explicit(xx, *args, **kw):
        # like DINOv2's Attention.forward, but with the attention matrix explicit (its gradient is needed)
        B, N, C = xx.shape
        qkv = att.qkv(xx).reshape(B, N, 3, att.num_heads, C // att.num_heads)
        q, k, v = [t.transpose(1, 2) for t in torch.unbind(qkv, 2)]
        A = torch.softmax(q @ k.transpose(-2, -1) * att.scale, -1)
        A.retain_grad()
        st["A"] = A
        return att.proj((A @ v).transpose(1, 2).reshape(B, N, C))

    hs = [model.cam.register_forward_hook(keep("tok")), net.blocks[-1].norm1.register_forward_hook(keep("blk"))]
    att.forward = attn_explicit
    try:
        with torch.enable_grad():
            logits = model(x.detach().requires_grad_(True))
            model.zero_grad()
            logits[0, target].backward()
    finally:
        for hk in hs:
            hk.remove()
        att.__dict__.pop("forward")  # back to the class forward
    out = {}
    a, g = st["tok"], st["tok_g"]  # 1,C,h,w
    out["tok"] = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1))[0]
    a, g = st["blk"][:, extra:], st["blk_g"][:, extra:]  # 1,N,C
    out["blk"] = F.relu((g.mean(1, keepdim=True) * a).sum(2)).reshape(h, w)
    A, gA = st["A"], st["A"].grad  # 1,heads,N,N
    out["att"] = A[0, :, 0, extra:].mean(0).reshape(h, w)
    out["gatt"] = F.relu(gA * A)[0, :, 0, extra:].mean(0).reshape(h, w)
    return {k: upsample(v.detach().float(), x.shape[-2:]) for k, v in out.items()}


def upsample(m, size):
    m = F.interpolate(m[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
    m = m - m.min()
    return (m / m.max().clamp_min(1e-8)).cpu().numpy()


def maps_for(model, cfg, x, target):
    if cfg["arch"].startswith("dinov2"):
        return vit_maps(model, x, target)
    cam, _ = gradcam(model, x, torch.tensor([target], device=x.device))
    return {"gradcam": cam[0].cpu().numpy()}


def load_mask(path, size):
    with Image.open(path) as im:
        m = ImageOps.exif_transpose(im).convert("L")
    w, h = m.size; s = max(w, h)
    sq = Image.new("L", (s, s), 0); sq.paste(m, ((s - w) // 2, (s - h) // 2))
    return np.array(sq.resize((size, size), Image.NEAREST)) > 0


def mask_metrics(runs, splits, device, out):
    meta = pd.read_csv(os.path.join(ROOT, "plantseg_Metadata_clean.csv"))
    meta = meta[meta.local_mask_path.notna()][["sha256", "local_mask_path"]]
    rows = []
    for n in runs:
        r, cfg, model, classes = load_run(n, device)
        tf = build_transforms(cfg["image_size"], train=False)
        for split in splits:
            P = pd.read_csv(f"{r}/eval_{split}/predictions.csv").merge(meta, on="sha256")
            for p in P.itertuples():
                mp = os.path.join(ROOT, p.local_mask_path)
                if not os.path.exists(mp):
                    continue
                img = open_image(os.path.join(ROOT, p.local_path), cfg["image_size"])
                M = load_mask(mp, cfg["image_size"])
                if M.sum() == 0:
                    continue
                x = tf(img)[None].to(device)
                c = cfg["image_size"] // 2
                for meth, H in maps_for(model, cfg, x, classes.index(p.label)).items():
                    i, j = np.unravel_index(H.argmax(), H.shape)
                    rows.append(dict(run=n, arch=cfg["arch"], split=split, method=meth, sha256=p.sha256,
                                     label=p.label, correct=bool(p.correct), pointing=int(M[i, j]),
                                     energy=float((H * M).sum() / max(H.sum(), 1e-8)), area=float(M.mean()),
                                     centre=int(M[c, c])))
        print(f"run {n} ({cfg['arch']}): done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(f"{out}/masks_per_image.csv", index=False)
    per_seed = d.groupby(["arch", "method", "split", "run"])[["pointing", "energy", "area", "centre"]].mean()
    t = per_seed.groupby(["arch", "method", "split"]).agg(["mean", "std"]).round(3)
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    t["n_images"] = d.groupby(["arch", "method", "split", "run"]).size().groupby(["arch", "method", "split"]).first()
    t["n_seed"] = per_seed.groupby(["arch", "method", "split"]).size()
    t.to_csv(f"{out}/masks.csv")
    pd.set_option("display.width", 250)
    print(t.to_string())
    return d


def pick(P, rng, by, per, correct=None):
    sel = []
    for c in sorted(P[by].unique()):
        g = P[P[by] == c]
        if correct is not None:
            g = g[g.correct == correct]
        sel += list(rng.permutation(g.index.to_numpy().copy())[:per])
    return sel


def figures(n, device, out, seed=0):
    r, cfg, model, classes = load_run(n, device)
    tf = build_transforms(cfg["image_size"], train=False)
    P = pd.read_csv(f"{r}/eval_test/predictions.csv")
    rng = np.random.default_rng(seed)
    cache = {}

    def get(i, df=P):
        key = (id(df), i)
        if key not in cache:
            p = df.loc[i]
            img = open_image(os.path.join(ROOT, p.local_path), cfg["image_size"])
            cache[key] = (np.asarray(img), maps_for(model, cfg, tf(img)[None].to(device), classes.index(p.pred)))
        return cache[key]

    def title(p):
        return f"{p.label} → {p.pred} ({p[f'p_{p.pred}']:.2f})\n{p.client}, {p.organ}"

    def grid(idx, meth, path, ncols, t, df=P):
        ims, cams, tit, ok = [], [], [], []
        for i in idx:
            if i is None:
                ims.append(None); cams.append(None); tit.append(""); ok.append(True); continue
            im, ms = get(i, df); p = df.loc[i]
            ims.append(im); cams.append(ms[meth]); tit.append(title(p)); ok.append(bool(p.correct))
        plot_gradcam(ims, cams, tit, ok, path, ncols=ncols, title=t)

    meths = ["tok", "blk", "att", "gatt"] if cfg["arch"].startswith("dinov2") else ["gradcam"]
    main = "gatt" if "gatt" in meths else "gradcam"
    tag = f"{n:03d}_{cfg['arch']}"
    # 1) comparison of the methods: per class one correct image and one error (if any)
    idx = []
    for c in classes:
        g = P[P.label == c]
        for ok in (True, False):
            gg = g[g.correct == ok]
            if len(gg):
                idx.append(rng.choice(gg.index.to_numpy().copy()))
    ims, cams, tit, ok = [], [], [], []
    for i in idx:
        im, ms = get(i); p = P.loc[i]
        for k, mth in enumerate(["original"] + meths):
            ims.append(im); cams.append(np.zeros(im.shape[:2]) if mth == "original" else ms[mth])
            tit.append((title(p) if k == 0 else mth)); ok.append(bool(p.correct))
    plot_gradcam(ims, cams, tit, ok, f"{out}/{tag}_comparison_methods.png", ncols=1 + len(meths),
                 title=f"Run {n}: same image, different maps ({', '.join(meths)}). Predicted class.")
    # 2) grid per class: 4 correct + up to 2 errors
    idx = []
    for c in classes:
        g = P[P.label == c]
        right = list(rng.permutation(g.index[g.correct].to_numpy().copy())[:4])
        wrong = list(rng.permutation(g.index[~g.correct].to_numpy().copy())[:2])
        row = right + wrong
        idx += row + [None] * (6 - len(row))
    grid(idx, main, f"{out}/{tag}_grid_classes.png", 6,
         f"Run {n}, map {main}: per true class 4 correct and up to 2 errors (predicted class)")
    # 3) grid per client (source): correct only, 4 per source, different classes when possible
    idx = []
    for s in sorted(P.client.unique()):
        g = P[(P.client == s) & P.correct]
        g = g.loc[rng.permutation(g.index.to_numpy().copy())]
        row = list(g.drop_duplicates("label").index[:4])
        row += [i for i in g.index if i not in row][:4 - len(row)]
        idx += row + [None] * (4 - len(row))
    grid(idx, main, f"{out}/{tag}_grid_sources.png", 4,
         f"Run {n}, map {main}: correctly classified images, per source (AGRIFOLD Fig. 6 style)")
    # 4) PSA: all those in the test set (figure_cc_by) and 8 from val, to understand why the test set is harder
    idx = list(P.index[P.label == "psa"])
    grid(idx + [None] * (-len(idx) % 4), main, f"{out}/{tag}_psa_test.png", 4,
         f"Run {n}, map {main}: all PSA images in the test set")
    V = pd.read_csv(f"{r}/eval_val/predictions.csv")
    vi = list(rng.permutation(V.index[V.label == "psa"].to_numpy().copy())[:8])
    grid(vi, main, f"{out}/{tag}_psa_val.png", 4, f"Run {n}, map {main}: 8 PSA images from val, for comparison", df=V)
    print(f"figures of run {n} in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, nargs="+", required=True, help="runs for the measure on the masks")
    ap.add_argument("--figure-run", type=int, nargs="*", default=[], help="runs to make the figures of")
    ap.add_argument("--splits", nargs="+", default=["test", "val"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    for n in a.figure_run:
        figures(n, dev, a.out)
    if a.runs:
        mask_metrics(a.runs, a.splits, dev, a.out)
