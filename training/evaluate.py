#!/usr/bin/env python3
"""Evaluation of a run of the extended AGRIFOLD classifier, by disease, host, organ and client.

The project plan asks for the accuracy measured per disease and for an explicit documentation of its
limits (ethical risk 1). For this reason every number has its 95% confidence interval:
- per class: precision and recall with the Wilson interval (with 3 test images the interval is wide, and
  it is right that this shows);
- overall (accuracy, balanced accuracy, macro-F1): bootstrap stratified by true class, so every resample has
  the same number of images per disease as the test set.

Command-line use (from the repository root):
    python3 training/evaluate.py training/runs/<run>                # test, checkpoint best.pt
    python3 training/evaluate.py training/runs/<run> --split val

Interactive use:
    res = main(["training/runs/<run>"])
    res["per_class"], res["per_group"]

Writes to <run>/eval_<split>/: predictions.csv, metrics.json, per_class.csv, per_group.csv, confusion.csv and the
plots confusion.png, per_class.png, gradcam.png (see plots.py); also regenerates <run>/training_curves.png.
If the run is trained on a subset of classes (--classes), train_central.py also writes eval_excluded/ with the
predictions on the images of the excluded classes (report_excluded).
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Without matplotlib, metrics and checkpoints are saved anyway; the plots can be made later with plots.py.
try:
    import matplotlib  # noqa: F401
    HAVE_PLOTS = True
except ImportError:
    HAVE_PLOTS = False
NO_PLOTS_MSG = "WARNING: matplotlib not installed, no plots (later: python3 training/plots.py <run>)"


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def overall(y, pred, k):
    labels = [c for c in range(k) if (y == c).any()]
    return {
        "accuracy": float((y == pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
    }


def bootstrap(y, pred, k, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in range(k) if (y == c).any()]
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in by_class])
        draws.append(overall(y[idx], pred[idx], k))
    return {m: [float(np.percentile([d[m] for d in draws], 2.5)), float(np.percentile([d[m] for d in draws], 97.5))]
            for m in draws[0]}


def per_class_table(y, pred, classes):
    k = len(classes)
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(k)), zero_division=0)
    rows = []
    for c, name in enumerate(classes):
        tp = int(((pred == c) & (y == c)).sum())
        n_pred = int((pred == c).sum())
        p_lo, p_hi = wilson(tp, n_pred)
        r_lo, r_hi = wilson(tp, int(sup[c]))
        rows.append({
            "class_name": name, "n_test": int(sup[c]), "n_predicted": n_pred,
            "precision": prec[c], "precision_lo": p_lo, "precision_hi": p_hi,
            "recall": rec[c], "recall_lo": r_lo, "recall_hi": r_hi, "f1": f1[c],
        })
    return pd.DataFrame(rows).round(4)


def per_group_table(df):
    """Accuracy per client, host and organ (an image with organ "leaf;fruit" counts in both)."""
    rows = []
    organs = df.assign(organ=df.organ.str.split(";")).explode("organ")
    for col, frame in (("client", df), ("host", df), ("organ", organs)):
        for (val, label), g in frame.groupby([col, "label"]):
            k = int(g.correct.sum())
            lo, hi = wilson(k, len(g))
            rows.append({"group": col, "value": val, "class_name": label, "n": len(g), "correct": k,
                         "accuracy": k / len(g), "accuracy_lo": lo, "accuracy_hi": hi})
    return pd.DataFrame(rows).round(4)


def report(df, probs, classes, out_dir=None, n_boot=1000, seed=0):
    """df: rows of load_records() in the order of the probabilities. Returns (and writes) all the tables."""
    y = df.y.to_numpy()
    pred = probs.argmax(1)
    k = len(classes)
    preds = df[["sha256", "client", "dataset", "local_path", "label", "host", "organ", "license"]].copy()
    preds["pred"] = [classes[i] for i in pred]
    preds["correct"] = pred == y
    for c, name in enumerate(classes):
        preds[f"p_{name}"] = probs[:, c].round(5)

    metrics = {"n": int(len(y)), **overall(y, pred, k), "ci95": bootstrap(y, pred, k, n_boot, seed)}
    per_class = per_class_table(y, pred, classes)
    per_group = per_group_table(preds)
    conf = pd.DataFrame(confusion_matrix(y, pred, labels=list(range(k))),
                        index=[f"actual_{c}" for c in classes], columns=[f"pred_{c}" for c in classes])
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        preds.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
        per_class.to_csv(os.path.join(out_dir, "per_class.csv"), index=False)
        per_group.to_csv(os.path.join(out_dir, "per_group.csv"), index=False)
        conf.to_csv(os.path.join(out_dir, "confusion.csv"))
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
    if out_dir and HAVE_PLOTS:
        from plots import plot_confusion, plot_per_class

        split = os.path.basename(os.path.normpath(out_dir)).replace("eval_", "")
        plot_confusion(conf, os.path.join(out_dir, "confusion.png"),
                       f"{split}: confusion matrix (by row = recall)")
        plot_per_class(per_class, os.path.join(out_dir, "per_class.png"), f"{split}: recall and precision per class")
    return {"metrics": metrics, "per_class": per_class, "per_group": per_group, "confusion": conf,
            "predictions": preds}


CONF_THRESHOLDS = (0.5, 0.7, 0.9)


def report_excluded(df, probs, classes, out_dir=None, ref_probs=None):
    """Images of classes on which the model is not trained (training with --classes): there is no right answer,
    one looks at what it predicts and with how much confidence. ref_probs: probabilities on the test set of the
    known classes, to compare the confidence (if the excluded ones have lower confidence, a threshold can flag
    them as "not recognised")."""
    preds = df[["sha256", "client", "local_path", "label", "split", "host", "organ"]].copy()
    preds["pred"] = [classes[i] for i in probs.argmax(1)]
    preds["confidence"] = probs.max(1).round(5)
    for c, name in enumerate(classes):
        preds[f"p_{name}"] = probs[:, c].round(5)
    table = pd.crosstab(preds.label, preds.pred).reindex(columns=classes, fill_value=0)
    rows = [{"subset": f"excluded: {label}", "n": len(g), "confidence_median": float(g.confidence.median()),
             **{f"conf>={t}": float((g.confidence >= t).mean()) for t in CONF_THRESHOLDS}}
            for label, g in preds.groupby("label")]
    if ref_probs is not None:
        ref = ref_probs.max(1)
        rows.append({"subset": "test, known classes", "n": len(ref), "confidence_median": float(np.median(ref)),
                     **{f"conf>={t}": float((ref >= t).mean()) for t in CONF_THRESHOLDS}})
    conf = pd.DataFrame(rows).round(3)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        preds.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
        table.to_csv(os.path.join(out_dir, "predicted.csv"))
        conf.to_csv(os.path.join(out_dir, "confidence.csv"), index=False)
    print(f"[excluded classes] n={len(preds)} (train+val+test, never seen by the model): predicted as")
    print(table.to_string())
    print(conf.to_string(index=False))
    return {"predictions": preds, "predicted": table, "confidence": conf}


def gradcam_grid(model, df, preds, classes, device, image_size, path, per_class=4, seed=0):
    """One row per true class: up to per_class images, half errors (if any) and half correct, with the
    Grad-CAM of the predicted class overlaid. Shows where the model looks when it is wrong."""
    if not HAVE_PLOTS:
        print(NO_PLOTS_MSG)
        return
    import torch

    from data import build_transforms, open_image
    from model import gradcam
    from plots import plot_gradcam

    rng = np.random.default_rng(seed)
    tf = build_transforms(image_size, train=False)
    images, cams, titles, correct = [], [], [], []
    for c in classes:
        rows = preds.index[preds.label == c]
        wrong = list(rng.permutation([i for i in rows if not preds.correct[i]]))
        right = list(rng.permutation([i for i in rows if preds.correct[i]]))
        n_wrong = min(len(wrong), max(per_class // 2, per_class - len(right)))
        pick = wrong[:n_wrong] + right[:per_class - n_wrong]
        for i in pick:
            img = open_image(df.path[i], image_size)
            # map of the class predicted in predictions.csv (with --host-mask it may not be the raw argmax)
            target = torch.tensor([classes.index(preds.pred[i])], device=device)
            cam, _ = gradcam(model, tf(img)[None].to(device), target)
            p = preds[f"p_{preds.pred[i]}"][i]
            images.append(np.asarray(img))
            cams.append(cam[0].cpu().numpy())
            titles.append(f"{c} → {preds.pred[i]} ({p:.2f})\n{preds.client[i]}, {preds.organ[i]}")
            correct.append(bool(preds.correct[i]))
        for _ in range(per_class - len(pick)):
            images.append(None)
            cams.append(None)
            titles.append("")
            correct.append(True)
    plot_gradcam(images, cams, titles, correct, path, ncols=per_class,
                 title="Grad-CAM on the test set: true → predicted (probability), "
                       "orange = region pushing towards the predicted class")


# Logit of the classes impossible for the host (--host-mask): negative enough to give probability ~0, but
# representable in float16 (mixed precision).
MASKED_LOGIT = -1e4


def apply_mask(logits, mask):
    return logits if mask is None else logits.masked_fill(~mask, MASKED_LOGIT)


def predict(model, loader, device, amp=False):
    """Per-class probabilities. If the dataset also gives the possible classes (host_mask), the others are 0."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits = model(batch[0].to(device)).float()
            mask = batch[2].to(device) if len(batch) > 2 else None
            out.append(torch.softmax(apply_mask(logits, mask), 1).cpu().numpy())
    return np.concatenate(out)


def print_summary(res, split):
    m = res["metrics"]
    ci = m["ci95"]
    print(f"[{split}] n={m['n']}  accuracy {m['accuracy']:.3f} {fmt(ci['accuracy'])}  "
          f"balanced {m['balanced_accuracy']:.3f} {fmt(ci['balanced_accuracy'])}  "
          f"macro-F1 {m['macro_f1']:.3f} {fmt(ci['macro_f1'])}")
    for r in res["per_class"].itertuples():
        print(f"  {r.class_name:<17} n={r.n_test:<4} recall {r.recall:.2f} {fmt((r.recall_lo, r.recall_hi))}  "
              f"precision {r.precision:.2f} {fmt((r.precision_lo, r.precision_hi))}")


def fmt(ci):
    return f"[{ci[0]:.2f}-{ci[1]:.2f}]"


def evaluate_run(run_dir, split="test", checkpoint="best.pt", device=None, workers=4, n_boot=1000, gradcam_per_class=4,
                 root=None):
    import torch
    from torch.utils.data import DataLoader

    from data import SawDataset, build_transforms, host_mask, load_records
    from model import build_model

    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(os.path.join(run_dir, checkpoint), map_location="cpu", weights_only=True)
    classes = ckpt["classes"]
    model = build_model(cfg["arch"], len(classes), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    # The run may come from another machine (e.g. the training server): if the folder saved in the config does not
    # exist, the folder that contains training/ is used.
    if root is None:
        root = cfg["root"] if os.path.isdir(cfg["root"]) else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    df = load_records(root, classes)
    df = df[df.y >= 0]
    ids = pd.read_csv(os.path.join(run_dir, "data_used.csv"), dtype=str)
    df = df[df.sha256.isin(set(ids.sha256[ids.split == split]))].reset_index(drop=True)
    masks = host_mask(df, classes) if cfg.get("host_mask") else None
    ds = SawDataset(df, build_transforms(cfg["image_size"], train=False), cache_size=None, masks=masks)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=workers)
    probs = predict(model, loader, device, cfg.get("amp", False))
    out_dir = os.path.join(run_dir, f"eval_{split}")
    res = report(df, probs, classes, out_dir, n_boot=n_boot, seed=cfg["seed"])
    print_summary(res, split)
    if gradcam_per_class:
        gradcam_grid(model, df, res["predictions"], classes, device, cfg["image_size"],
                     os.path.join(out_dir, "gradcam.png"), gradcam_per_class, cfg["seed"])
    if HAVE_PLOTS:
        from plots import plot_run

        plot_run(run_dir)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--gradcam-per-class", type=int, default=4, help="images per class in the grid (0 = none)")
    ap.add_argument("--root", default=None, help="repository root (default: the one in the config, if it exists)")
    a = ap.parse_args(argv)
    return evaluate_run(a.run_dir, a.split, a.checkpoint, a.device, a.workers, a.n_boot, a.gradcam_per_class,
                        a.root)


if __name__ == "__main__":
    main()
