"""Matched heatmaps.

The same model-agnostic map (RISE, Petsiuk et al. 2018) on DINOv2, ConvNeXt-Tiny and VGG16-ECA, plus the AGRIFOLD
map (mean of the channels of the last ECA) on VGG16-ECA. Measured on the plantseg lesion masks, as in
heatmap.py (true class, pointing and energy inside the lesion).

    python heatmap_matched.py measure --run 132     # one run at a time: maps and measures per image
    python heatmap_matched.py evaluate               # tables, protocol questions, SUMMARY.md

--dry-run: the checkpoint is NOT loaded (random weights), few images and few masks, outputs in dry_run/.
It tests the code without producing any real number.
"""
import argparse, glob, hashlib, json, os, sys
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from data import build_transforms, open_image, host_mask  # noqa: E402
from heatmap import load_mask, maps_for, ROOT, RUNS as FOLDER_RUN  # noqa: E402
from model import build_model  # noqa: E402

DINO, CONVNEXT, VGG = [132, 134, 159], [130, 131, 166], [174, 175, 182]
ALL_ITEMS = DINO + CONVNEXT + VGG
NAME = {"dinov2_vits14": "DINOv2", "convnext_tiny": "ConvNeXt-Tiny", "vgg16_eca": "VGG16-ECA"}
OWN = {"dinov2_vits14": "gatt", "convnext_tiny": "gradcam", "vgg16_eca": "gradcam"}

# RISE: values of the original paper (N = 4000 as for VGG16, 7 x 7 grid, p = 0.5). Not to be changed.
N_MASKS, S, P1, BATCH, SEED_MASKS = 4000, 7, 0.5, 200, 0
SIDE, G = 224, 16
B_BOOT, SEED_BOOT = 10000, 0
OLD = os.path.join(ROOT, "training", "heatmap_gatt", "masks_per_image.csv")


# ---------------------------------------------------------------------------------------------------- maps
def masks_rise(n):
    """The same n masks for all images and all models (CPU generator, fixed seed)."""
    g = torch.Generator().manual_seed(SEED_MASKS)
    cell = int(np.ceil(SIDE / S)); size_up = (S + 1) * cell
    grid = (torch.rand(n, 1, S, S, generator=g) < P1).float()
    dx = torch.randint(0, cell, (n,), generator=g); dy = torch.randint(0, cell, (n,), generator=g)
    M = torch.empty(n, 1, SIDE, SIDE)
    for a in range(0, n, 500):
        up = F.interpolate(grid[a:a + 500], size=(size_up, size_up), mode="bilinear", align_corners=False)
        for j in range(up.shape[0]):
            y, x = int(dy[a + j]), int(dx[a + j])
            M[a + j, 0] = up[j, 0, y:y + SIDE, x:x + SIDE]
    return M


@torch.no_grad()
def rise(model, x, target, hm, M, amp):
    """x: 1,3,224,224 normalised (0 = ImageNet mean, so the covered areas become mid grey).
    hm: 1,C boolean, host constraint. Score: probability of the target class under the constraint.
    Returns the full map and those of the two halves of the masks (224 x 224, not normalised)."""
    n = M.shape[0]; sc = torch.empty(n, device=x.device)
    for a in range(0, n, BATCH):
        with torch.autocast("cuda", enabled=amp):
            lo = model(x * M[a:a + BATCH]).float()
        sc[a:a + BATCH] = torch.softmax(lo.masked_fill(~hm, -1e4), 1)[:, target]
    Mf = M.flatten(1); m = n // 2
    whole = (sc @ Mf) / (n * P1)
    meta1 = (sc[:m] @ Mf[:m]) / (m * P1); meta2 = (sc[m:] @ Mf[m:]) / ((n - m) * P1)
    return [t.reshape(SIDE, SIDE).float() for t in (whole, meta1, meta2)]


@torch.no_grad()
def eca_agrifold(model, x):
    """AGRIFOLD map (Scripts/FL/heatmaps.py of the public AGRIFOLD repository): output of the last ECA module
    (after multiplication by the channel weights), mean over the channels, ReLU, divided by the maximum, upsampled
    bilinearly. Does not depend on the class."""
    a = F.relu(model.features(x).float().mean(1, keepdim=True))        # 1,1,7,7
    a = a / a.max().clamp_min(1e-8)
    return F.interpolate(a, size=(SIDE, SIDE), mode="bilinear", align_corners=False)[0, 0]


def minmax(m):
    m = m - m.min()
    return m / m.max().clamp_min(1e-8)


def grid16(H):
    return F.adaptive_avg_pool2d(torch.as_tensor(np.asarray(H, dtype=np.float32))[None, None], G)[0, 0].numpy()


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def measures(H, Mk):
    i, j = np.unravel_index(H.argmax(), H.shape)
    return dict(pointing=int(Mk[i, j]), energy=float((H * Mk).sum() / max(H.sum(), 1e-8)))


# ---------------------------------------------------------------------------------------------------- measure
def load(n, device, dry_run):
    r = glob.glob(f"{FOLDER_RUN}/{n:03d}_*")[0]
    cfg = json.load(open(f"{r}/config.json"))
    ck = torch.load(f"{r}/best.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(n)
    m = build_model(cfg["arch"], len(ck["classes"]), pretrained=False)
    if not dry_run:
        m.load_state_dict(ck["model"])
    m.to(device).eval()
    return r, cfg, m, ck["classes"]


def images(r, dry_run):
    meta = pd.read_csv(os.path.join(ROOT, "plantseg_Metadata_clean.csv"))
    meta = meta[meta.local_mask_path.notna()][["sha256", "local_mask_path"]]
    out = []
    for split in ("test", "val"):
        P = pd.read_csv(f"{r}/eval_{split}/predictions.csv").merge(meta, on="sha256")
        P = P[[os.path.exists(os.path.join(ROOT, p)) for p in P.local_mask_path]].reset_index(drop=True)
        P["split"] = split
        out.append(P.iloc[:(6 if split == "test" else 4)] if dry_run else P)
    return pd.concat(out, ignore_index=True)


def step_measure(a):
    out = os.path.join(HERE, "dry_run") if a.dry_run else HERE
    os.makedirs(out, exist_ok=True)
    dev = "cuda"
    r, cfg, model, classes = load(a.run, dev, a.dry_run)
    arch = cfg["arch"]; amp = bool(cfg.get("amp")); size = cfg["image_size"]
    assert size == SIDE, size
    tf = build_transforms(size, train=False)
    P = images(r, a.dry_run)
    M = masks_rise(64 if a.dry_run else N_MASKS)
    sha_m = hashlib.sha256(M.numpy().tobytes()).hexdigest()
    M = M.to(dev)
    HM = torch.tensor(host_mask(P, classes), device=dev)
    rows, hmaps, held = [], {}, []
    for k, p in enumerate(P.itertuples()):
        Mk = load_mask(os.path.join(ROOT, p.local_mask_path), size)
        if Mk.sum() == 0:
            continue
        x = tf(open_image(os.path.join(ROOT, p.local_path), size))[None].to(dev)
        t = classes.index(p.label)
        with torch.no_grad(), torch.autocast("cuda", enabled=amp):
            p_actual = float(torch.softmax(model(x).float().masked_fill(~HM[k:k + 1], -1e4), 1)[0, t])
        whole, m1, m2 = rise(model, x, t, HM[k:k + 1], M, amp)
        H = {"rise": minmax(whole).cpu().numpy()}
        meta_rho = spearman(grid16(m1.cpu().numpy()), grid16(m2.cpu().numpy()))
        H[OWN[arch]] = np.asarray(maps_for(model, cfg, x, t)[OWN[arch]], dtype=np.float32)
        if arch == "vgg16_eca":
            H["eca"] = eca_agrifold(model, x).cpu().numpy()
        base = dict(run=a.run, arch=arch, split=p.split, sha256=p.sha256, label=p.label, correct=bool(p.correct),
                    area=float(Mk.mean()), centre=int(Mk[size // 2, size // 2]), p_actual=p_actual)
        for name, h in H.items():
            rows.append({**base, "hmap": name, **measures(h, Mk),
                          "rho_rise": spearman(grid16(h), grid16(H["rise"])) if name != "rise" else np.nan,
                          "rho_meta": meta_rho if name == "rise" else np.nan})
            hmaps.setdefault(name, []).append(h.astype(np.float16))
        held.append((p.split, p.sha256))
        if k % 20 == 0:
            print(f"run {a.run} ({arch}): {k}/{len(P)}", flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/measures_{a.run}.csv", index=False)
    np.savez_compressed(f"{out}/hmaps_{a.run}.npz", split=np.array([s for s, _ in held]),
                        sha256=np.array([h for _, h in held]), **{k: np.stack(v) for k, v in hmaps.items()})
    json.dump(dict(run=a.run, arch=arch, amp=amp, dry_run=bool(a.dry_run), n_images=len(held),
                   n_masks=int(M.shape[0]), grid=S, p=P1, seed_masks=SEED_MASKS, sha256_masks=sha_m,
                   sha256_script=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(0)), open(f"{out}/context_{a.run}.json", "w"), indent=1)
    print(f"run {a.run} ({arch}): done, {len(held)} images", flush=True)


# ---------------------------------------------------------------------------------------------------- evaluate
def ic(d):
    """Mean and 95% bootstrap interval (percentiles), resampling the images."""
    d = np.asarray(d, dtype=float); rng = np.random.default_rng(SEED_BOOT)
    m = d[rng.integers(0, len(d), (B_BOOT, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wil(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, dtype=float)
    return float("nan") if np.allclose(d, 0) else float(wilcoxon(d)[1])


def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}".replace(".", ",")


def fp(p):
    return "n/a" if np.isnan(p) else ("< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ","))


def row_diff(name, d):
    m, lo, hi = ic(d)
    return dict(comparison=name, n=len(d), difference=m, ic_low=lo, ic_high=hi, wilcoxon_p=wil(d))


def step_evaluate(a):
    out = os.path.join(HERE, "dry_run") if a.dry_run else HERE
    file = sorted(glob.glob(f"{out}/measures_*.csv"))
    D = pd.concat([pd.read_csv(f) for f in file], ignore_index=True)
    missing = [n for n in ALL_ITEMS if n not in set(D.run)]
    if missing:
        sys.exit(f"runs {missing} are missing: no summary")
    for split in ("test", "val"):  # same images for all runs
        ins = [frozenset(D[(D.run == n) & (D.split == split)].sha256) for n in ALL_ITEMS]
        assert all(s == ins[0] for s in ins), f"images differ between runs ({split})"

    # 1. table per model and map: mean of the 3 seeds, standard deviation between seeds
    per_seed = D.groupby(["arch", "hmap", "split", "run"])[["pointing", "energy"]].mean()
    T = per_seed.groupby(["arch", "hmap", "split"]).agg(["mean", "std"])
    T.columns = [f"{x}_{y}" for x, y in T.columns]
    T = T.reset_index()
    T["n_images"] = [D[(D.arch == r.arch) & (D.hmap == r.hmap) & (D.split == r.split)].sha256.nunique()
                       for r in T.itertuples()]
    T.to_csv(f"{out}/summary.csv", index=False)
    base = D[(D.run == ALL_ITEMS[0]) & (D.hmap == "rise")].groupby("split")[["area", "centre"]].mean()

    # per image, mean over the 3 seeds
    I = D.groupby(["arch", "hmap", "split", "sha256"])[["pointing", "energy", "area", "centre"]].mean().reset_index()

    def per_img(arch, hmap, split, col):
        return I[(I.arch == arch) & (I.hmap == hmap) & (I.split == split)].set_index("sha256")[col].sort_index()

    diff = []
    outcomes = {}
    for split in ("test", "val"):
        for cnn in ("convnext_tiny", "vgg16_eca"):
            for col in ("energy", "pointing"):
                d = per_img("dinov2_vits14", "rise", split, col) - per_img(cnn, "rise", split, col)
                r = row_diff(f"Q1 RISE {col}: DINOv2 - {NAME[cnn]}", d.to_numpy()); r["split"] = split
                diff.append(r)
                if split == "test" and col == "energy":
                    outcomes[cnn] = ("up" if r["ic_low"] > 0 and r["wilcoxon_p"] < 0.05 else
                                  "down" if r["ic_high"] < 0 and r["wilcoxon_p"] < 0.05 else "zero")
        # Q2: AGRIFOLD ECA map
        e = per_img("vgg16_eca", "eca", split, "energy")
        for name, d in (("Q2 ECA energy - lesion area (uniform map)",
                         e - per_img("vgg16_eca", "eca", split, "area")),
                        ("Q2 ECA pointing - image centre",
                         per_img("vgg16_eca", "eca", split, "pointing") - per_img("vgg16_eca", "eca", split, "centre")),
                        ("Q2 ECA energy - Grad-CAM (VGG16-ECA)", e - per_img("vgg16_eca", "gradcam", split, "energy")),
                        ("Q2 ECA energy - RISE (VGG16-ECA)", e - per_img("vgg16_eca", "rise", split, "energy"))):
            r = row_diff(name, d.to_numpy()); r["split"] = split; diff.append(r)
    Df = pd.DataFrame(diff)[["split", "comparison", "n", "difference", "ic_low", "ic_high", "wilcoxon_p"]]
    Df.to_csv(f"{out}/differences.csv", index=False)

    n_on = sum(v == "up" for v in outcomes.values())
    q1 = {2: "confirmed: with the same map, DINOv2 puts more of the map on the lesion than both CNNs",
          1: "partial: holds against only one of the two CNNs",
          0: "non confirmed: with the same map, DINOv2 does not put more of the map on the lesion than the CNNs"}[n_on]
    if any(v == "down" for v in outcomes.values()):
        q1 += " (for " + ", ".join(NAME[k] for k, v in outcomes.items() if v == "down") + " the difference favours the CNN)"
    r2 = Df[(Df.split == "test") & Df.comparison.str.startswith("Q2 ECA energy - area")].iloc[0]
    q2 = ("the AGRIFOLD ECA map puts more on the lesion than a uniform map" if r2.ic_low > 0 else
          "the AGRIFOLD ECA map puts less on the lesion than a uniform map" if r2.ic_high < 0 else
          "the AGRIFOLD ECA map cannot be distinguished from a uniform map")

    # descriptive: agreement RISE - own map, reliability of RISE, per class
    acc = D[D.hmap != "rise"].groupby(["arch", "hmap", "split", "run"]).rho_rise.median().groupby(
        ["arch", "hmap", "split"]).mean().reset_index(name="spearman_with_rise")
    aff = D[D.hmap == "rise"].groupby(["arch", "split", "run"]).rho_meta.median().groupby(
        ["arch", "split"]).mean().reset_index(name="spearman_between_meta")
    cls = D[(D.hmap == "rise") & (D.split == "test")].groupby(["label", "arch"]).agg(
        n=("sha256", "nunique"), pointing=("pointing", "mean"), energy=("energy", "mean"),
        area=("area", "mean")).reset_index()
    acc.to_csv(f"{out}/agreement_with_rise.csv", index=False); cls.to_csv(f"{out}/rise_per_class.csv", index=False)

    # check: do the own maps reproduce the numbers?
    ctrl = "not done (dry run, or file not found)"
    if os.path.exists(OLD) and not a.dry_run:
        V = pd.read_csv(OLD)
        J = D[D.hmap.isin(["gatt", "gradcam"])].merge(
            V, left_on=["run", "split", "sha256", "hmap"], right_on=["run", "split", "sha256", "method"],
            suffixes=("", "_v"))
        ctrl = (f"{len(J)} rows compared with `heatmap_gatt/masks_per_image.csv`: maximum difference "
                f"in energy {f3(float((J.energy - J.energy_v).abs().max()))}, differing pointing "
                f"{int((J.pointing != J.pointing_v).sum())}")

    def tab(df, cols, fmt):
        t = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
        for r in df.itertuples():
            t += "| " + " | ".join(fmt(c, getattr(r, c)) for c in cols) + " |\n"
        return t

    def fm(c, v):
        if c == "arch":
            return NAME[v]
        if c == "wilcoxon_p":
            return fp(v)
        return f3(float(v)) if isinstance(v, (float, np.floating)) else str(v)

    L = ["# Matched heatmaps: summary", "",
         ("**DRY RUN with random weights: the numbers below mean nothing.**" if a.dry_run else ""), "",
         f"Runs: {ALL_ITEMS}. Images with a lesion mask (plantseg): "
         f"{D[D.split == 'test'].sha256.nunique()} test, {D[D.split == 'val'].sha256.nunique()} val. "
         f"RISE masks: {int(json.load(open(f'{out}/context_{ALL_ITEMS[0]}.json'))['n_masks'])}, the same for all.",
         "", "## Outcomes", "", f"- **Q1 (main):** {q1}.", f"- **Q2 (descriptive):** {q2}.", "",
         "## Measures per model and map (mean of the 3 seeds; standard deviation between seeds)", ""]
    for split in ("test", "val"):
        b = base.loc[split]
        L += [f"**{split}** (baselines that ignore the model: image centre {f3(float(b.centre))} "
              f"pointing, uniform map {f3(float(b.area))} energy)", "",
              tab(T[T.split == split], ["arch", "hmap", "pointing_mean", "pointing_std", "energy_mean",
                                        "energy_std", "n_images"], fm)]
    L += ["## Paired differences over the images (mean of the 3 seeds per image; bootstrap over the images)", ""]
    for split in ("test", "val"):
        L += [f"**{split}**", "", tab(Df[Df.split == split], ["comparison", "n", "difference", "ic_low", "ic_high",
                                                             "wilcoxon_p"], fm)]
    L += ["## Descriptive", "", "Agreement between each model's own map and RISE (Spearman on the 16 x 16 grid, "
          "median over the images, mean over the seeds):", "", tab(acc, ["arch", "hmap", "split", "spearman_with_rise"], fm),
          "Reliability of RISE (Spearman between the maps of the two halves of the masks, median, mean over the seeds):", "",
          tab(aff, ["arch", "split", "spearman_between_meta"], fm),
          "RISE per class, test (all images of the 3 seeds):", "",
          tab(cls, ["label", "arch", "n", "pointing", "energy", "area"], fm),
          "## Code check", "", f"Own maps (gatt, Grad-CAM): {ctrl}.", ""]
    open(f"{out}/SUMMARY.md", "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["measure", "evaluate"])
    ap.add_argument("--run", type=int, choices=ALL_ITEMS)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    {"measure": step_measure, "evaluate": step_evaluate}[a.step](a)
