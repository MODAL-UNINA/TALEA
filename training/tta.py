"""Stability of the predictions and test-time augmentation for DINOv2 + SCAFFOLD.


    python3 training/tta.py compute --runs <N>   # one seed at a time: probability_<N>.npz (then the other seeds)
    python3 training/tta.py evaluate     # stability, choice of the TTA on val, measure on the test set, SUMMARY.md
    python3 training/tta.py predictions --runs <N>   # "virtual" run with the fs8 probabilities, for the VLM fusion
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd, torch
from PIL import Image, ImageEnhance, ImageOps
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import IMAGENET_MEAN, IMAGENET_STD, host_mask, open_image  # noqa: E402
from heatmap import load_run, ROOT  # noqa: E402

OUT = os.path.join(ROOT, "training", "tta")
RUNS = [132, 134, 159]
V1 = set(pd.read_csv(glob.glob(f"{ROOT}/training/runs/old_9client/017_*/eval_test/predictions.csv")[0]).sha256)
NORM = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
RESIZE = T.Resize((224, 224))  # as build_transforms(224, train=False)


def move(img, dx, dy):
    out = Image.new("RGB", img.size, (255, 255, 255))
    out.paste(img, (dx, dy))
    return out


def reduce(img, f=0.9):
    s = img.size[0]; k = int(round(s * f))
    out = Image.new("RGB", img.size, (255, 255, 255))
    out.paste(img.resize((k, k), Image.BILINEAR), ((s - k) // 2, (s - k) // 2))
    return out


def trim(img, f=0.9):
    s = img.size[0]; m = int(round(s * (1 - f) / 2))
    return img.crop((m, m, s - m, s - m)).resize((s, s), Image.BILINEAR)


SHIFT = {f"shift_{d}{n}": (lambda d, n: (lambda im: move(im, *{"right": (n, 0), "left": (-n, 0), "down": (0, n),
                                                                    "up": (0, -n)}[d])))(d, n)
         for n in (7, 14) for d in ("right", "left", "down", "up")}
FLIP = {"flip_h": ImageOps.mirror, "flip_v": ImageOps.flip, "flip_hv": lambda im: ImageOps.flip(ImageOps.mirror(im))}
OTHERS = {"crop90": trim, "reduction90": reduce,
         "luce+10": lambda im: ImageEnhance.Brightness(im).enhance(1.1),
         "luce-10": lambda im: ImageEnhance.Brightness(im).enhance(0.9)}
VARIATIONS = {"rif": lambda im: im, **SHIFT, **FLIP, **OTHERS}  # plus "lanczos", which starts again from the file
SHIFT7 = ["shift_dx7", "shift_sx7", "shift_down7", "shift_on7"]
TTA = {"none": ["rif"], "flip4": ["rif", *FLIP], "shift5": ["rif", *SHIFT7], "fs8": ["rif", *FLIP, *SHIFT7]}


@torch.no_grad()
def probs(model, imgs, mask, dev, amp):
    out = []
    for k in range(0, len(imgs), 64):
        x = torch.stack([NORM(im) for im in imgs[k:k + 64]]).to(dev)
        with torch.autocast("cuda", enabled=amp):
            lo = model(x).float()
        lo = lo.masked_fill(~mask[k:k + 64], -1e4)
        out.append(torch.softmax(lo, 1).cpu().numpy())
    return np.concatenate(out)


def step_compute(a):
    for n in a.runs:
        res = {}
        r, cfg, model, classes = load_run(n, a.device)
        amp = bool(cfg.get("amp"))
        for split in ("val", "test"):
            P = pd.read_csv(f"{r}/eval_{split}/predictions.csv")
            if split == "test":
                P = P[P.sha256.isin(V1)].reset_index(drop=True)
            mask = torch.tensor(host_mask(P, classes), device=a.device)
            paths = [os.path.join(ROOT, p) for p in P.local_path]
            base = [RESIZE(open_image(p)) for p in paths]
            for v, fn in VARIATIONS.items():
                res[f"{n}|{split}|{v}"] = probs(model, [fn(im) for im in base], mask, a.device, amp)
            res[f"{n}|{split}|lanczos"] = probs(model, [open_image(p, 224) for p in paths], mask, a.device, amp)
            if split == "test":  # stability after TTA: each TTA applied to the 8 shifted images
                for s, fs in SHIFT.items():
                    sh = [fs(im) for im in base]
                    for v in sorted({x for t in TTA.values() for x in t} - {"rif"}):
                        res[f"{n}|test|{s}+{v}"] = probs(model, [VARIATIONS[v](im) for im in sh], mask, a.device, amp)
            res[f"{n}|{split}|y"] = np.array([classes.index(c) for c in P.label])
            res[f"{n}|{split}|pred_csv"] = np.array([classes.index(c) for c in P.pred])
            print(f"run {n} {split}: done ({len(P)} images)", flush=True)
        np.savez_compressed(f"{OUT}/probability_{n}.npz", **res)


def step_predictions(a, tta="fs8"):
    """For each run writes tta/runs/<run>_tta-fs8/ with config.json and eval_{val,test}/predictions.csv
    (all images, including the 54 NZDL ones) identical to the original but with the probabilities averaged over the
    TTA. The real run is not touched; fusion_all.py reads this folder like any other run."""
    import shutil
    for n in a.runs:
        r, cfg, model, classes = load_run(n, a.device)
        amp = bool(cfg.get("amp"))
        dst = f"{OUT}/runs/{os.path.basename(r)}_tta-{tta}"
        os.makedirs(dst, exist_ok=True)
        for f in ("config.json", "data_used.csv"):
            shutil.copy(f"{r}/{f}", dst)
        for split in ("val", "test"):
            P = pd.read_csv(f"{r}/eval_{split}/predictions.csv")
            mask = torch.tensor(host_mask(P, classes), device=a.device)
            base = [RESIZE(open_image(os.path.join(ROOT, p))) for p in P.local_path]
            pr = np.mean([probs(model, [VARIATIONS[v](im) for im in base], mask, a.device, amp) for v in TTA[tta]], 0)
            Q = P.copy()
            for k, c in enumerate(classes):
                Q[f"p_{c}"] = pr[:, k].round(5)
            Q["pred"] = [classes[k] for k in pr.argmax(1)]
            Q["correct"] = Q.pred == Q.label
            os.makedirs(f"{dst}/eval_{split}", exist_ok=True)
            Q.to_csv(f"{dst}/eval_{split}/predictions.csv", index=False)
            print(f"run {n} {split}: {len(Q)} images, accuracy {Q.correct.mean():.4f} (without TTA "
                  f"{P.correct.mean():.4f}), predictions changed {(Q.pred != P.pred).sum()}", flush=True)


def metrics(p, y, w, classes):
    pr = p.argmax(1)
    rec, f1 = {}, []
    for k in range(len(classes)):
        m = y == k
        if m.any():
            tp = ((pr == k) & m).sum()
            rec[classes[k]] = tp / m.sum()
            prec = tp / max((pr == k).sum(), 1)
            f1.append(0 if tp == 0 else 2 * prec * rec[classes[k]] / (prec + rec[classes[k]]))
    pc = np.clip(p[np.arange(len(y)), y], 1e-12, None)
    return dict(val_loss=float((-np.log(pc) * w[y]).sum() / w[y].sum()), acc=float((pr == y).mean()),
                bacc=float(np.mean(list(rec.values()))), f1=float(np.mean(f1)),
                healthy_wrong=int(((y == 0) & (pr != 0)).sum()), psa=rec.get("psa", np.nan),
                macul=rec.get("brown_spot", np.nan), sharka=rec.get("sharka", np.nan))


def step_evaluate(a):
    from scipy.stats import binomtest
    Z = {}
    for n in RUNS:
        Z.update(np.load(f"{OUT}/probability_{n}.npz"))
    stab, tv = [], []
    for n in RUNS:
        r, = glob.glob(f"{ROOT}/training/runs/{n:03d}_*")
        cfg = json.load(open(f"{r}/config.json"))
        classes = list(cfg["class_weights"])
        w = np.array([cfg["class_weights"][c] for c in classes])
        for split in ("val", "test"):
            y = Z[f"{n}|{split}|y"]
            rif = Z[f"{n}|{split}|rif"].argmax(1)
            stab.append(dict(run=n, split=split, variation="ref against predictions.csv",
                             changed=float((rif != Z[f"{n}|{split}|pred_csv"]).mean()), acc=float((rif == y).mean())))
            for v in [*VARIATIONS, "lanczos"]:
                if v == "rif":
                    continue
                pv = Z[f"{n}|{split}|{v}"].argmax(1)
                stab.append(dict(run=n, split=split, variation=v, changed=float((pv != rif).mean()),
                                 acc=float((pv == y).mean())))
            for t, comp in TTA.items():
                p = np.mean([Z[f"{n}|{split}|{v}"] for v in comp], 0)
                row = dict(run=n, split=split, tta=t, transitions=len(comp), **metrics(p, y, w, classes))
                if split == "test":
                    base = Z[f"{n}|test|rif"].argmax(1)
                    pr = p.argmax(1)
                    b = int(((base == y) & (pr != y)).sum()); c = int(((base != y) & (pr == y)).sum())
                    row.update(correct=c, spoiled=b, p_mcnemar=binomtest(c, b + c).pvalue if b + c else 1.0)
                    changes = []
                    for s in SHIFT:
                        ps = np.mean([Z[f"{n}|test|{s}"] if v == "rif" else Z[f"{n}|test|{s}+{v}"] for v in comp], 0)
                        changes.append(ps.argmax(1) != pr)
                    row["changed_with_shift"] = float(np.any(changes, 0).mean())
                    row["changed_per_shift"] = float(np.mean(changes))
                tv.append(row)
    S = pd.DataFrame(stab)
    S.to_csv(f"{OUT}/stability.csv", index=False)
    TV = pd.DataFrame(tv)
    TV[TV.split == "val"].to_csv(f"{OUT}/tta_val.csv", index=False)
    TV[TV.split == "test"].to_csv(f"{OUT}/tta_test.csv", index=False)

    val = TV[TV.split == "val"].pivot(index="run", columns="tta", values="val_loss")
    psa = TV[TV.split == "val"].groupby("tta").psa.mean()
    allowed = [t for t in TTA if t != "none" and (val[t] < val["none"]).all() and psa[t] >= psa["none"]]
    choice = min(allowed, key=lambda t: val[t].mean()) if allowed else "none"

    s_tab = (S.groupby(["split", "variation"]).agg(changed=("changed", "mean"), changed_max=("changed", "max"),
                                                     acc=("acc", "mean")).round(4))
    col = ["val_loss", "acc", "bacc", "f1", "healthy_wrong", "psa", "macul", "sharka"]
    t_val = TV[TV.split == "val"].groupby("tta")[col].agg(["mean", "std"]).round(4)
    col_t = col + ["correct", "spoiled", "changed_with_shift", "changed_per_shift"]
    t_test = TV[TV.split == "test"].groupby("tta")[col_t].mean().round(4)
    pd.set_option("display.width", 250)
    text = [f"# Stability and TTA: outcome ({pd.Timestamp.now():%d/%m/%Y %H:%M})", "",
             f"Admitted TTAs (val loss lower than `none` in all 3 seeds, PSA on val not worse): "
             f"{', '.join(allowed) or 'none'}",
             f"TTA chosen on val: **{choice}**", "",
             "## Stability: share of predictions changed with respect to the reference "
             "(mean and maximum over the 3 seeds)", "",
             "```", s_tab.to_string(), "```", "", "## TTA on val (mean and std over the seeds)", "",
             "```", t_val.to_string(), "```", "", "## TTA on the test set of the fixed split (mean over the seeds)", "",
             "```", t_test.to_string(),
             "```", "", "## Per seed (test)", "", "```",
             TV[TV.split == "test"].drop(columns=["split"]).round(4).to_string(index=False), "```"]
    open(f"{OUT}/SUMMARY.md", "w").write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["compute", "evaluate", "predictions"])
    ap.add_argument("--runs", type=int, nargs="+", default=RUNS)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"compute": step_compute, "evaluate": step_evaluate, "predictions": step_predictions}[a.step](a)
