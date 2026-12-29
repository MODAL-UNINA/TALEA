"""Faithfulness checks of the heatmaps.

One seed at a time:
    python3 training/faithfulness.py random --run <N>     # cascading randomisation of the gatt (DINOv2 only)
    python3 training/faithfulness.py curve --run <N>      # deletion and insertion (DINOv2 and CNN)
    python3 training/faithfulness.py evaluate               # criteria, SUMMARY.md and plots
"""
import argparse, copy, glob, os, sys
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import IMAGENET_MEAN, IMAGENET_STD, host_mask, open_image  # noqa: E402
from heatmap import load_run, ROOT  # noqa: E402
from torchvision import transforms as T  # noqa: E402

OUT = os.path.join(ROOT, "training", "fedelta")
V1 = set(pd.read_csv(glob.glob(f"{ROOT}/training/runs/old_9client/017_*/eval_test/predictions.csv")[0]).sha256)
DINO, CONVNEXT, VGG = [132, 134, 159], [130, 131, 166], [174, 175, 182]
NORM = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
RESIZE = T.Resize((224, 224))
G, STEP = 16, 8                      # patch grid and patches removed per step
NPOINTS = G * G // STEP + 1           # 33
BLUR = T.GaussianBlur(11, 5.0)
TRAPZ = getattr(np, "trapezoid", None) or np.trapz


LIMIT = None  # --dry-run N: only the first N images, outputs in dry_run/


def data(n):
    r, cfg, model, classes = load_run(n, "cuda")
    P = pd.read_csv(f"{r}/eval_test/predictions.csv")
    P = P[P.sha256.isin(V1)].reset_index(drop=True)
    if LIMIT:
        P = P.iloc[:LIMIT]
    mask = torch.tensor(host_mask(P, classes), device="cuda")
    imgs = [RESIZE(open_image(os.path.join(ROOT, p))) for p in P.local_path]
    tgt = [classes.index(c) for c in P.pred]
    return r, cfg, model, classes, P, mask, imgs, tgt


def grid(m):
    """H,W map (tensor) -> 16 x 16 mean over the patches."""
    return F.adaptive_avg_pool2d(m[None, None].float(), G)[0, 0]


def vit_gatt_att(model, x, target):
    """gatt and att on the 16 x 16 grid, without hooks (as heatmap_fine.gatt)."""
    net = model.net; extra = 1 + getattr(net, "num_register_tokens", 0)
    att = net.blocks[-1].attn; st = {}

    def attn_explicit(xx, *args, **kw):
        B, N, C = xx.shape
        qkv = att.qkv(xx).reshape(B, N, 3, att.num_heads, C // att.num_heads)
        q, k, v = [t.transpose(1, 2) for t in torch.unbind(qkv, 2)]
        A = torch.softmax(q @ k.transpose(-2, -1) * att.scale, -1); st["A"] = A
        return att.proj((A @ v).transpose(1, 2).reshape(B, N, C))

    att.forward = attn_explicit
    try:
        with torch.enable_grad():
            logit = model(x)[0, target]
            gA, = torch.autograd.grad(logit, st["A"])
    finally:
        att.__dict__.pop("forward")
    A = st.pop("A").detach()
    gatt = F.relu(gA * A)[0, :, 0, extra:].mean(0).reshape(G, G)
    return gatt.float(), A[0, :, 0, extra:].mean(0).reshape(G, G).float()


def cnn_gradcam(model, x, target):
    st = {}
    h = model.cam_layer().register_forward_hook(lambda m, i, o: st.__setitem__("a", o))
    try:
        with torch.enable_grad():
            logit = model(x)[0, target]
            g, = torch.autograd.grad(logit, st["a"])
    finally:
        h.remove()
    a = st.pop("a").detach()
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1))[0]
    cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return grid(cam)


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(spearmanr(a, b)[0])


def iou_top(a, b, q=0.1):
    k = int(round(q * a.size))
    A = set(np.argsort(-a.ravel())[:k]); B = set(np.argsort(-b.ravel())[:k])
    return len(A & B) / len(A | B)


def borders(img):
    g = np.asarray(img.convert("L"), dtype=np.float32)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]; gy[1:-1] = g[2:] - g[:-2]
    return grid(torch.tensor(np.hypot(gx, gy))).numpy()


def randomise_(modules_or_parameters, gen):
    with torch.no_grad():
        for p in modules_or_parameters:
            m, s = p.float().mean(), p.float().std() if p.numel() > 1 else torch.tensor(0.0)
            p.copy_((torch.randn(p.shape, generator=gen, device="cpu") * s.cpu() + m.cpu()).to(p))


def step_random(a):
    n = a.run
    r, cfg, model, classes, P, mask, imgs, tgt = data(n)
    assert cfg["arch"].startswith("dinov2")
    X = [NORM(im)[None].cuda() for im in imgs]
    orig = [vit_gatt_att(model, x, t)[0].cpu().numpy() for x, t in zip(X, tgt)]
    E = [borders(im) for im in imgs]
    M = copy.deepcopy(model); gen = torch.Generator().manual_seed(0)
    levels = [("head", lambda: list(M.head.parameters()))]
    for b in range(len(M.net.blocks) - 1, -1, -1):
        levels.append((f"block {b + 1}", (lambda b: lambda: list(M.net.blocks[b].parameters()))(b)))
    levels.append(("everything", lambda: [p for nm, p in M.net.named_parameters() if not nm.startswith("blocks")]))
    rows = [dict(run=n, i=i, sha256=P.sha256[i], level="original", k=0, spearman=1.0, iou10=1.0,
                  spearman_borders=spearman(orig[i], E[i])) for i in range(len(X))]
    for k, (name, par) in enumerate(levels, 1):
        randomise_(par(), gen)
        for i, (x, t) in enumerate(zip(X, tgt)):
            m = vit_gatt_att(M, x, t)[0].cpu().numpy()
            rows.append(dict(run=n, i=i, sha256=P.sha256[i], level=name, k=k, spearman=spearman(orig[i], m),
                              iou10=iou_top(orig[i], m), spearman_borders=spearman(m, E[i])))
        d = pd.DataFrame(rows); print(f"run {n} {name}: median Spearman {d[d.k == k].spearman.median():.3f}", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/random_{n}.csv", index=False)


@torch.no_grad()
def curve_per(model, x, xb, order, target, mask, amp):
    """Probability of the class after removing (deletion) or putting back (insertion) the patches in that order."""
    Ms = torch.zeros(NPOINTS, G * G, device="cuda")
    for s in range(NPOINTS):
        Ms[s, order[:s * STEP]] = 1
    Ms = F.interpolate(Ms.reshape(NPOINTS, 1, G, G), scale_factor=224 // G, mode="nearest")
    out = []
    for batch in (x * (1 - Ms), xb * (1 - Ms) + x * Ms):
        with torch.autocast("cuda", enabled=amp):
            lo = model(batch).float()
        out.append(torch.softmax(lo.masked_fill(~mask, -1e4), 1)[:, target].cpu().numpy())
    return out  # deletion, insertion


def step_curve(a):
    from heatmap_fine import gatt_variant
    n = a.run
    r, cfg, model, classes, P, mask, imgs, tgt = data(n)
    amp = bool(cfg.get("amp")); dino = cfg["arch"].startswith("dinov2")
    cy, cx = np.mgrid[0:G, 0:G]; centre = np.argsort(((cy - 7.5) ** 2 + (cx - 7.5) ** 2).ravel(), kind="stable")
    C = {}; rows = []
    for i, (im, t) in enumerate(zip(imgs, tgt)):
        x = NORM(im)[None].cuda(); xb = BLUR(x)
        orders = {}
        if dino:
            g, at = vit_gatt_att(model, x, t)
            orders["gatt"] = g.cpu().numpy(); orders["att"] = at.cpu().numpy()
            h = gatt_variant(model, os.path.join(ROOT, P.local_path[i]), t, 448, True, "cuda")
            orders["g448_s4"] = grid(torch.as_tensor(h).float().cpu()).numpy()
        else:
            orders["gradcam"] = cnn_gradcam(model, x, t).cpu().numpy()
        orders = {k: np.argsort(-v.ravel(), kind="stable") for k, v in orders.items()}
        orders["centre"] = centre
        rng = np.random.default_rng(i)
        for j in range(3):
            orders[f"random{j}"] = rng.permutation(G * G)
        for k, o in orders.items():
            d, s = curve_per(model, x, xb, torch.as_tensor(o, device="cuda"), t, mask[i:i + 1], amp)
            C.setdefault(f"{k}|del", []).append(d); C.setdefault(f"{k}|ins", []).append(s)
        if i % 100 == 0:
            print(f"run {n}: {i}/{len(imgs)}", flush=True)
    C = {k: np.stack(v) for k, v in C.items()}
    for v in ("del", "ins"):
        C[f"random|{v}"] = np.mean([C.pop(f"random{j}|{v}") for j in range(3)], 0)
    np.savez_compressed(f"{OUT}/curve_{n}.npz", **C)
    xs = np.linspace(0, 1, NPOINTS)
    for k in sorted({k.split("|")[0] for k in C}):
        for i in range(len(imgs)):
            rows.append(dict(run=n, arch=cfg["arch"], i=i, sha256=P.sha256[i], hmap=k,
                              auc_del=TRAPZ(C[f"{k}|del"][i], xs), auc_ins=TRAPZ(C[f"{k}|ins"][i], xs)))
    pd.DataFrame(rows).to_csv(f"{OUT}/auc_{n}.csv", index=False)
    print(f"run {n}: done", flush=True)


def step_evaluate(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon
    pd.set_option("display.width", 250)
    R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/random_*.csv"))])
    rt = R.groupby(["run", "k", "level"]).agg(spearman_median=("spearman", "median"), iou10=("iou10", "mean"),
                                                spearman_borders=("spearman_borders", "median")).reset_index()
    b12 = rt[rt.level == "block 12"].set_index("run").spearman_median
    everything = rt[rt.level == "everything"].set_index("run").spearman_median
    ok_r = bool((b12 < 0.5).all() and (everything < 0.2).all())
    A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/auc_*.csv"))])
    rows = []
    for (n, arch), d in A.groupby(["run", "arch"]):
        cas = d[d.hmap == "random"].set_index("i")
        for m, dm in d.groupby("hmap"):
            dm = dm.set_index("i").loc[cas.index]
            r = dict(run=n, arch=arch, hmap=m, auc_del=dm.auc_del.mean(), auc_ins=dm.auc_ins.mean(),
                     del_minus_random=(dm.auc_del - cas.auc_del).mean(), ins_minus_random=(dm.auc_ins - cas.auc_ins).mean())
            if m != "random":
                r["p_del"] = wilcoxon(dm.auc_del, cas.auc_del, alternative="less").pvalue
                r["p_ins"] = wilcoxon(dm.auc_ins, cas.auc_ins, alternative="greater").pvalue
            rows.append(r)
    AU = pd.DataFrame(rows)
    gd = AU[(AU.hmap == "gatt")]
    ok_c = bool(len(gd) == 3 and (gd.del_minus_random < 0).all() and (gd.ins_minus_random > 0).all()
                and (gd.p_del < 0.05).all() and (gd.p_ins < 0.05).all())
    AU.round(4).to_csv(f"{OUT}/auc_summary.csv", index=False)
    rt.round(4).to_csv(f"{OUT}/random_summary.csv", index=False)
    med = AU.groupby(["arch", "hmap"])[["auc_del", "auc_ins", "del_minus_random", "ins_minus_random"]].mean().round(4)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for n, d in rt.groupby("run"):
        ax[0].plot(d.k, d.spearman_median, "o-", label=f"run {n}")
        ax[0].plot(d.k, d.spearman_borders, "x--", alpha=.5, label=f"run {n}: Spearman with the edges")
    lv = rt[rt.run == rt.run.iloc[0]].sort_values("k").level
    ax[0].set_xticks(range(len(lv))); ax[0].set_xticklabels(lv, rotation=60, ha="right", fontsize=7)
    ax[0].axhline(0, color="gray", lw=.5); ax[0].set_title("Cascading randomisation: median Spearman with the original")
    ax[0].legend(fontsize=6)
    xs = np.linspace(0, 1, NPOINTS)
    for j, v in enumerate(("del", "ins"), 1):
        for m, c in (("gatt", "C0"), ("g448_s4", "C2"), ("att", "C1"), ("centre", "C7"), ("random", "k")):
            ys = np.mean([np.load(f"{OUT}/curve_{n}.npz")[f"{m}|{v}"].mean(0) for n in DINO], 0)
            ax[j].plot(xs, ys, color=c, label=m)
        ax[j].set_title(f"DINOv2 + SCAFFOLD: {'deletion' if v == 'del' else 'insertion'} (mean of 3 seeds)")
        ax[j].set_xlabel("share of patches removed" if v == "del" else "share of patches put back")
        ax[j].set_ylabel("probability of the predicted class"); ax[j].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/curve.png", dpi=130)

    text = [f"# Faithfulness checks: outcome ({pd.Timestamp.now():%d/%m/%Y %H:%M})", "",
             f"- Randomisation: **{'passed' if ok_r else 'not passed'}** (median Spearman with head + block 12 "
             f"randomised: {', '.join(f'{v:.3f}' for v in b12)}; with everything randomised: "
             f"{', '.join(f'{v:.3f}' for v in everything)})",
             f"- Deletion and insertion: **{'passed' if ok_c else 'not passed'}**", "",
             "## Cascading randomisation (gatt)", "", "```", rt.to_string(index=False), "```", "",
             "## Deletion and insertion per run", "", "```", AU.round(4).to_string(index=False), "```", "",
             "## Mean over the seeds per architecture and map", "", "```", med.to_string(), "```"]
    open(f"{OUT}/SUMMARY.md", "w").write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["random", "curve", "evaluate"])
    ap.add_argument("--run", type=int)
    ap.add_argument("--dry-run", type=int, default=None)
    a = ap.parse_args()
    if a.dry_run:
        LIMIT = a.dry_run; OUT = os.path.join(OUT, "dry_run")
    os.makedirs(OUT, exist_ok=True)
    {"random": step_random, "curve": step_curve, "evaluate": step_evaluate}[a.step](a)
