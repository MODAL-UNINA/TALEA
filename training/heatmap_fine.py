"""Finer heatmaps for DINOv2 + SCAFFOLD.

Variants of the gatt of heatmap.py: input 224/336/448 px and mean over 4 half-patch shifts. The maps are brought
back to 224 px and measured on the plantseg masks (pointing, energy, iou_area). In addition, the agreement of the
predictions with those at 224 px on the whole val set and on the test set of the fixed split.

    python3 training/heatmap_fine.py measure      # maps and metrics on the masks
    python3 training/heatmap_fine.py agreement     # agreement of the predictions
    python3 training/heatmap_fine.py evaluate      # summary, paired tests, SUMMARY.md, figure
"""
import argparse, gc, glob, os, sys
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build_transforms, open_image, host_mask  # noqa: E402
from heatmap import load_run, vit_maps, load_mask, upsample, ROOT  # noqa: E402

OUT = os.path.join(ROOT, "training", "heatmap_fine_runs")
RUNS = [132, 134, 159]
VARIANTS = {"g224": (224, False), "g224_s4": (224, True), "g336": (336, False), "g448": (448, False),
            "g448_s4": (448, True)}
V1 = set(pd.read_csv(glob.glob(f"{ROOT}/training/runs/old_9client/017_*/eval_test/predictions.csv")[0]).sha256)


def move(img, dx, dy):
    """Content shifted by (dx, dy) px to the right/down, white border (as in the preprocessing)."""
    s = img.size[0]
    out = Image.new("RGB", (s, s), (255, 255, 255))
    out.paste(img, (dx, dy))
    return out


def gatt(model, x, target):
    """The same gatt as heatmap.vit_maps (relu(dA * A), last block, CLS row, mean over the heads), but with
    torch.autograd.grad and without hooks: vit_maps, called many times in a row, holds on to GPU memory."""
    net = model.net
    extra = 1 + getattr(net, "num_register_tokens", 0)
    h, w = x.shape[-2] // model.patch, x.shape[-1] // model.patch
    att = net.blocks[-1].attn
    st = {}

    def attn_explicit(xx, *args, **kw):
        B, N, C = xx.shape
        qkv = att.qkv(xx).reshape(B, N, 3, att.num_heads, C // att.num_heads)
        q, k, v = [t.transpose(1, 2) for t in torch.unbind(qkv, 2)]
        A = torch.softmax(q @ k.transpose(-2, -1) * att.scale, -1)
        st["A"] = A
        return att.proj((A @ v).transpose(1, 2).reshape(B, N, C))

    att.forward = attn_explicit
    try:
        with torch.enable_grad():
            logit = model(x)[0, target]
            gA, = torch.autograd.grad(logit, st["A"])
    finally:
        att.__dict__.pop("forward")
    A = st.pop("A").detach()
    m = F.relu(gA * A)[0, :, 0, extra:].mean(0).reshape(h, w)
    return upsample(m.float(), x.shape[-2:])


def gatt_variant(model, path, target, size, shift, device):
    tf = build_transforms(size, train=False)
    img = open_image(path, size)
    d = model.patch // 2  # half a patch, 7 px at any resolution
    steps = [(0, 0), (d, 0), (0, d), (d, d)] if shift else [(0, 0)]
    acc = np.zeros((size, size)); cnt = np.zeros((size, size))
    for dx, dy in steps:
        x = tf(move(img, dx, dy) if (dx or dy) else img)[None].to(device)
        H = gatt(model, x, target)  # size x size in [0,1]
        # back to the original position: pixel (i, j) of the original is at (i + dy, j + dx) in the input
        acc[:size - dy, :size - dx] += H[dy:, dx:]
        cnt[:size - dy, :size - dx] += 1
    H = acc / np.maximum(cnt, 1)
    if size != 224:
        H = F.interpolate(torch.tensor(H, dtype=torch.float32)[None, None], size=(224, 224), mode="area")[0, 0].numpy()
    H = H - H.min()
    return H / max(H.max(), 1e-8)


def metrics(H, M):
    i, j = np.unravel_index(H.argmax(), H.shape)
    k = int(M.sum())
    top = np.zeros(H.size, bool)
    top[np.argsort(H.ravel(), kind="stable")[-k:]] = True
    top = top.reshape(H.shape)
    return {"pointing": int(M[i, j]), "energy": float((H * M).sum() / max(H.sum(), 1e-8)),
            "iou_area": float((top & M).sum() / (top | M).sum())}


def images_with_mask(r):
    meta = pd.read_csv(os.path.join(ROOT, "plantseg_Metadata_clean.csv"))
    meta = meta[meta.local_mask_path.notna()][["sha256", "local_mask_path"]]
    out = []
    for split in ["val", "test"]:
        P = pd.read_csv(f"{r}/eval_{split}/predictions.csv").merge(meta, on="sha256")
        P["split"] = split
        out.append(P)
    P = pd.concat(out)
    P = P[[os.path.exists(os.path.join(ROOT, p)) for p in P.local_mask_path]]
    return P


def step_measure(args):
    rows, examples = [], {}
    for n in args.runs:
        r, cfg, model, classes = load_run(n, args.device)
        P = images_with_mask(r)
        for p in P.itertuples():
            M = load_mask(os.path.join(ROOT, p.local_mask_path), 224)
            if M.sum() == 0:
                continue
            for v, (size, shift) in VARIANTS.items():
                H = gatt_variant(model, os.path.join(ROOT, p.local_path), classes.index(p.label), size, shift,
                                  args.device)
                rows.append(dict(run=n, split=p.split, sha256=p.sha256, label=p.label, variant=v,
                                 area=float(M.mean()), **metrics(H, M)))
                if n == 132 and p.split == "test":
                    examples[(p.sha256, v)] = H.astype(np.float16)
        print(f"run {n}: done, max memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/metrics_per_image.csv", index=False)
    np.savez_compressed(f"{OUT}/hmaps_test_132.npz", **{f"{s}__{v}": H for (s, v), H in examples.items()})


@torch.no_grad()
def step_agreement(args):
    rows = []
    for n in args.runs:
        r, cfg, model, classes = load_run(n, args.device)
        for split in ["val", "test"]:
            P = pd.read_csv(f"{r}/eval_{split}/predictions.csv")
            if split == "test":
                P = P[P.sha256.isin(V1)]
            hm = torch.tensor(host_mask(P, classes), device=args.device)
            preds = {}
            for v, (size, shift) in [("g224", (224, False)), ("g336", (336, False)), ("g448", (448, False)),
                                     ("g224_s4", (224, True)), ("g448_s4", (448, True))]:
                tf = build_transforms(size, train=False)
                d = model.patch // 2
                steps = [(0, 0), (d, 0), (0, d), (d, d)] if shift else [(0, 0)]
                per_step = []
                for dx, dy in steps:
                    out = []
                    for k in range(0, len(P), 32):
                        imgs = [open_image(os.path.join(ROOT, p), size) for p in P.local_path.iloc[k:k + 32]]
                        x = torch.stack([tf(move(im, dx, dy) if (dx or dy) else im) for im in imgs]).to(args.device)
                        with torch.autocast("cuda", dtype=torch.float16):
                            lo = model(x).float()
                        lo[~hm[k:k + 32]] = -1e4
                        out.append(lo.argmax(1).cpu())
                    per_step.append(torch.cat(out).numpy())
                preds[v] = np.stack(per_step)  # shifts x images
            base = preds["g224"][0]
            csv = np.array([classes.index(c) for c in P.pred])
            for v, pr in preds.items():
                rows.append(dict(run=n, split=split, variant=v, n=len(P),
                                 agreement_224=float((pr == base).all(0).mean()),
                                 acc=float((pr[0] == np.array([classes.index(c) for c in P.label])).mean()),
                                 agreement_csv_224=float((base == csv).mean())))
        print(f"run {n}: agreement done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/agreement.csv", index=False)
    print(d.to_string())


def step_evaluate(args):
    from scipy.stats import wilcoxon
    d = pd.read_csv(f"{OUT}/metrics_per_image.csv")
    acc = pd.read_csv(f"{OUT}/agreement.csv")
    per_seed = d.groupby(["split", "variant", "run"])[["pointing", "energy", "iou_area"]].mean()
    t = per_seed.groupby(["split", "variant"]).agg(["mean", "std"]).round(3)
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    av = acc[acc.split == "val"].groupby("variant").agreement_224.min()
    at = acc[acc.split == "test"].groupby("variant").agreement_224.min()
    t = t.join(pd.DataFrame({"agreement_val_min": av, "agreement_test_min": at}), on="variant")
    t.to_csv(f"{OUT}/summary.csv")
    acc_min = acc[acc.split == "val"].groupby(["variant", "run"]).agreement_224.min().groupby("variant").min()
    allowed = [v for v in VARIANTS if v != "g224" and acc_min[v] >= 0.98]
    val = t.loc["val"]
    choice = val.loc[allowed].iou_area_mean.idxmax() if allowed else "none"
    # descriptive reading: the best on val without the agreement constraint
    descr = val.drop("g224").iou_area_mean.idxmax()
    rows = []
    for v in VARIANTS:
        if v == "g224":
            continue
        for n in RUNS:
            a = d[(d.split == "test") & (d.run == n) & (d.variant == "g224")].set_index("sha256")
            b = d[(d.split == "test") & (d.run == n) & (d.variant == v)].set_index("sha256").loc[a.index]
            rows.append(dict(variant=v, run=n, n=len(a), iou_g224=a.iou_area.mean(), iou_var=b.iou_area.mean(),
                              p_iou=wilcoxon(b.iou_area, a.iou_area).pvalue, pointing_g224=a.pointing.mean(),
                              pointing_var=b.pointing.mean(), energy_g224=a.energy.mean(),
                              energy_var=b.energy.mean(), p_energy=wilcoxon(b.energy, a.energy).pvalue))
    c = pd.DataFrame(rows)
    c.to_csv(f"{OUT}/test_a_pairs.csv", index=False)
    cs = c[c.variant == choice] if choice != "g224" else c.iloc[:0]
    ok = (len(cs) == 3 and (cs.iou_var > cs.iou_g224).all() and (cs.p_iou < 0.05).all()
          and (cs.pointing_g224.mean() - cs.pointing_var.mean()) <= 0.02)
    pd.set_option("display.width", 250)
    text = [f"# Finer heatmaps: outcome ({pd.Timestamp.now():%d/%m/%Y %H:%M})", "",
             f"Admitted variants (agreement of the predictions with 224 px ≥ 0,98 on val in every seed): "
             f"{', '.join(allowed)}",
             f"Variant chosen on val (highest iou_area): **{choice}**",
             f"Not pre-specified: the variant with the highest iou_area on val without the agreement constraint: {descr}",
             f"Criterion on the test set met: **{'yes' if ok else 'no'}**", "", "## Summary (mean and std over the 3 seeds)",
             "", "```\n" + t.to_string() + "\n```", "", "## Paired tests against g224 (test, per seed)", "", "```\n" + c.round(4).to_string(index=False) + "\n```",
             "", "## Agreement of the predictions", "", "```\n" + acc.round(4).to_string(index=False) + "\n```"]
    open(f"{OUT}/SUMMARY.md", "w").write("\n".join(text) + "\n")
    print("\n".join(text))
    figure(d, choice if choice != "none" else descr)


def figure(d, choice, k=6, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Z = np.load(f"{OUT}/hmaps_test_132.npz")
    meta = pd.read_csv(os.path.join(ROOT, "plantseg_Metadata_clean.csv"))[["sha256", "local_mask_path"]]
    r = glob.glob(f"{ROOT}/training/runs/132_*")[0]
    P = pd.read_csv(f"{r}/eval_test/predictions.csv").merge(meta, on="sha256")
    t = d[(d.run == 132) & (d.split == "test")]
    shas = t.sha256.drop_duplicates().sample(k, random_state=seed).tolist()
    cols = ["image and lesion"] + list(VARIANTS)
    fig, ax = plt.subplots(k, len(cols), figsize=(2.1 * len(cols), 2.2 * k))
    for i, s in enumerate(shas):
        p = P[P.sha256 == s].iloc[0]
        img = np.asarray(open_image(os.path.join(ROOT, p.local_path), 224))
        M = load_mask(os.path.join(ROOT, p.local_mask_path), 224)
        for j, cname in enumerate(cols):
            a = ax[i, j]
            a.imshow(img)
            if j == 0:
                a.contour(M, levels=[0.5], colors="w", linewidths=1)
                a.set_ylabel(p.label, fontsize=8)
            else:
                H = Z[f"{s}__{cname}"].astype(float)
                a.imshow(H, cmap="jet", alpha=0.5, vmin=0, vmax=1)
                a.contour(M, levels=[0.5], colors="w", linewidths=0.8)
                m = t[(t.sha256 == s) & (t.variant == cname)].iloc[0]
                a.set_xlabel(f"IoU {m.iou_area:.2f} · en. {m.energy:.2f}", fontsize=7)
            if i == 0:
                a.set_title(cname, fontsize=9)
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Run 132, test: gatt at different resolutions (white contour = lesion, images chosen at random)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(f"{OUT}/examples_test_run132.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["measure", "agreement", "evaluate"])
    ap.add_argument("--runs", type=int, nargs="+", default=RUNS)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"measure": step_measure, "agreement": step_agreement, "evaluate": step_evaluate}[a.step](a)
