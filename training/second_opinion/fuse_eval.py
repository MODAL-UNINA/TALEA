#!/usr/bin/env python3
"""VLM second opinion: combines CNN and VLM and compares the two methods.

Reads, without modifying them, <run>/eval_val/predictions.csv, <run>/eval_test/predictions.csv and the VLM scores
(<run>/second_opinion/<tag>/vlm_scores.csv, from vlm_judge.py). No GPU is needed.

1. LAC conformal prediction sets calibrated on the field validation set (conformal.py): an image goes to the VLM if
   its set does not have exactly one class.
2. On the routed images the VLM chooses only among the classes of the set (or "none" / "non assessable").
   Policies:
   - P1 cautious: the CNN class is accepted if the VLM chooses the same one, otherwise abstention;
   - P2 fusion: p proportional to p_CNN^a * p_VLM^(1-a) over the classes of the set, a = 0.5 by default (with
     --a val it is chosen on the routed field validation set, which with alpha = 0.05 has few images);
     abstention if the VLM chooses "none" or "non assessable";
   - P3: the VLM decides within the set (reference only).
   Comparisons: S0 = CNN alone; S1 = CNN abstaining on the same routed images (the baseline to beat);
   S2 = VLM alone on all images, among the classes possible for the host.
3. Risk-coverage curves: error on the accepted images when only the most confident ones are accepted. For the CNN
   the confidence is the maximum probability; for CNN + VLM (P2) the non-routed images stay at the top in the same
   order and the routed ones follow, sorted by fused probability x (1 - probability of the fixed options).

Writes to <run>/second_opinion/<tag>/: decisions.csv (val and test, one row per image), metrics.json, README.md
and the plots risk_coverage.png, comparison_metrics.png, outcomes_routed.png, confusion_cnn_vs_p2.png,
sensibilita_alpha.png, grid_routed.png.

Usage (from the repository root):
    python3 training/second_opinion/fuse_eval.py training/runs/<run> --tag Qwen2.5-VL-7B-Instruct_prompt-v2
"""

import argparse
import json
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import FIXED, TRAINING, load_predictions, out_dir, run_info  # noqa: E402
from conformal import calibrate, possible_matrix, prob_matrix, route  # noqa: E402
from vlm_judge import DEFAULT_MODEL, default_tag  # noqa: E402

sys.path.insert(0, TRAINING)
from evaluate import bootstrap, overall, wilson  # noqa: E402
from plots import AXIS, GRID, MUTED, SEQ, SERIES, SURFACE, TEXT, TEXT_2, _figure, _save  # noqa: E402

# In the bootstrap of the accepted images only, a predicted class may be missing among the true ones: harmless warning.
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

ABST = "astenuto"
A_GRID = np.round(np.linspace(0, 1, 11), 2)
SYSTEMS = [("S0", "CNN alone"), ("S1", "CNN + abstention on the routed"), ("P1", "CNN + VLM, P1 cautious"),
           ("P2", "CNN + VLM, P2 fusion"), ("P3", "CNN + VLM, P3 the VLM decides"), ("S2", "VLM alone")]
OUTCOMES = [("corrected by the VLM", "#1f8a5b"), ("stays right", "#9ec5f4"), ("abstention, CNN was right", "#d4d3cc"),
            ("abstention, CNN was wrong", "#898781"), ("stays wrong", "#f4b08e"), ("spoiled by the VLM", "#c2410c")]


# ---------------------------------------------------------------- decisions

def attach_vlm(df, scores):
    s = scores.drop(columns=["split", "host"], errors="ignore").drop_duplicates("sha256")
    m = df.merge(s, on="sha256", how="left")
    miss = int(m["p_vlm_none"].isna().sum())
    if miss:
        sys.exit(f"{miss} images of {df.split.iloc[0]} without a VLM score: run vlm_judge.py again")
    return m


def decide(df, classes, a, q):
    """All the decisions for a set of images already routed (route). -1 = abstention."""
    P = prob_matrix(df, classes)
    V = df[["p_vlm_" + c for c in classes]].fillna(0).to_numpy(float)
    F = df[["p_vlm_" + o for o in FIXED]].to_numpy(float)
    mass_fixed = F.sum(1)
    C = np.array([[c in s.split(";") for c in classes] for s in df.candidate_vlm])
    H = possible_matrix(df, classes)
    routed = df.routed.to_numpy(bool)
    cnn_pred, cnn_conf = P.argmax(1), P.max(1)

    # VLM choice among the candidates of the set and the two fixed options
    Vc = np.where(C, V, -1.0)
    best_cls, best_p = Vc.argmax(1), Vc.max(1)
    vlm_fixed = F.max(1) > best_p
    vlm_choice = np.where(vlm_fixed, -1, best_cls)

    eps = 1e-6
    pc = np.where(C, P + eps, 0.0)
    pc /= pc.sum(1, keepdims=True)
    pv = np.where(C, V + eps, 0.0)
    pv /= pv.sum(1, keepdims=True)
    fused = np.where(C, pc ** a * pv ** (1 - a), 0.0)
    fused /= fused.sum(1, keepdims=True)
    p2_raw = fused.argmax(1)

    # VLM alone: all the classes possible for the host
    Vh = np.where(H, V, -1.0)
    s2_cls, s2_p = Vh.argmax(1), Vh.max(1)

    d = {
        "cnn_pred": cnn_pred, "cnn_conf": cnn_conf, "routed": routed,
        "vlm_choice": vlm_choice, "vlm_fixed_top": np.where(vlm_fixed, F.argmax(1), -1), "fused_conf": fused.max(1),
        "S0": cnn_pred,
        "S1": np.where(routed, -1, cnn_pred),
        "P1": np.where(~routed, cnn_pred, np.where(vlm_choice == cnn_pred, cnn_pred, -1)),
        "P2": np.where(~routed, cnn_pred, np.where(vlm_choice < 0, -1, p2_raw)),
        "P3": np.where(~routed, cnn_pred, vlm_choice),
        "S2": np.where(F.max(1) > s2_p, -1, s2_cls),
        # for the risk-coverage curves: no abstention, the confidence orders the images
        "P2_curve": np.where(~routed, cnn_pred, p2_raw),
        "P2_conf": np.where(~routed, cnn_conf, (1 - q) * fused.max(1) * (1 - mass_fixed)),
        "S2_curve": s2_cls, "S2_conf": s2_p,
        "p2_raw": p2_raw,
    }
    return d


def choose_a(val, classes, q):
    """a that maximises the fusion accuracy on the routed field validation images (on a tie: the higher a,
    i.e. more weight to the CNN)."""
    v = val[(val.background == "field") & val.routed]
    rows = []
    if len(v) == 0:
        return 0.5, rows
    y = v.label.map(classes.index).to_numpy()
    for a in A_GRID:
        acc = float((decide(v, classes, a, q)["p2_raw"] == y).mean())
        rows.append({"a": float(a), "accuracy_val_routed": acc})
    best = max(rows, key=lambda r: (round(r["accuracy_val_routed"], 9), r["a"]))
    return best["a"], rows


# ---------------------------------------------------------------- metrics

def system_metrics(y, pred, k, n_boot):
    acc = pred >= 0
    n, m = len(y), int(acc.sum())
    res = {"coverage": m / n, "accepted": m, "astensioni": n - m}
    if m == 0:
        return res
    yy, pp = y[acc], pred[acc]
    ok = int((yy == pp).sum())
    res["errors"] = m - ok
    res.update(overall(yy, pp, k))
    res["accuracy_ci"] = list(wilson(ok, m))
    b = bootstrap(yy, pp, k, n_boot)
    res["balanced_accuracy_ci"], res["macro_f1_ci"] = b["balanced_accuracy"], b["macro_f1"]
    return res


def rc_curve(correct, conf):
    o = np.argsort(-conf, kind="stable")
    c = correct[o]
    k = np.arange(1, len(c) + 1)
    risk = np.cumsum(~c) / k
    return k / len(c), risk, float(risk.mean())


def outcomes(y, cnn_pred, pred, routed):
    y, cnn_pred, pred = y[routed], cnn_pred[routed], pred[routed]
    cnn_ok = cnn_pred == y
    cat = np.select(
        [~cnn_ok & (pred == y), cnn_ok & (pred == y), (pred < 0) & cnn_ok, (pred < 0) & ~cnn_ok,
         ~cnn_ok & (pred >= 0) & (pred != y), cnn_ok & (pred >= 0) & (pred != y)],
        [o for o, _ in OUTCOMES], default="?")
    return {o: int((cat == o).sum()) for o, _ in OUTCOMES}


def name(i, classes):
    return ABST if i < 0 else classes[i]


# ---------------------------------------------------------------- plots

def _title(ax, text, dummy):
    ax.set_title(("[TEST WITH DUMMY VLM] " if dummy else "") + text, fontsize=11, color=TEXT, loc="left")


def plot_risk_coverage(curves, points, path, n, dummy):
    fig, axes = _figure(12, 4.6, ncols=2)
    for ax, (x0, sub) in zip(axes, [(0.0, "full coverage"), (0.8, "zoom: coverage 80-100%")]):
        for label, cov, risk, color, ls in curves:
            m = cov >= x0
            ax.plot(cov[m], risk[m] * 100, color=color, ls=ls, lw=1.8, label=label)
        for j, (label, cov, risk, color, marker) in enumerate(points):
            if cov >= x0:
                ax.plot([cov], [risk * 100], marker, ms=8, color=color, mec=SURFACE, mew=1.2, zorder=5)
                if x0 > 0:  # in the full panel the points are too close for the labels
                    ax.annotate(label, (cov, risk * 100), xytext=(0, -14 - 11 * j), textcoords="offset points",
                                ha="center", fontsize=8.5, color=TEXT_2,
                                arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8))
        ax.set_xlim(x0, 1.005)
        ax.set_ylim(bottom=0)
        if x0 > 0:
            # in the zoom the scale follows the curves with the CNN; the VLM alone, if higher, leaves the plot
            top = max(float(risk[cov >= x0].max()) for _, cov, risk, _, _ in curves[:2]) * 100
            ax.set_ylim(0, max(top * 1.5, 1.0))
            label, cov, risk, _, _ = curves[-1]
            if (risk[cov >= x0] * 100 > top * 1.5).any():
                ax.text(0.99, 0.97, f"{label.split(' (')[0]}: off scale", transform=ax.transAxes, ha="right",
                        va="top", fontsize=8.5, color=TEXT_2)
        ax.set_xlabel("coverage (share of accepted images)", fontsize=9, color=TEXT_2)
        ax.set_ylabel("error on the accepted (%)", fontsize=9, color=TEXT_2)
        ax.set_title(sub, fontsize=9.5, color=TEXT_2, loc="left")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=TEXT_2)
    fig.suptitle(("[TEST WITH DUMMY VLM] " if dummy else "")
                 + f"Error as a function of coverage, test (n = {n}): the lower the curve, the better", x=0.01,
                 ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    _save(fig, path)


def plot_compare(metrics, path, dummy):
    keys = [k for k, _ in SYSTEMS if k in metrics]
    labels = [dict(SYSTEMS)[k] for k in keys]
    colors = [SERIES[0] if k == "S0" else SERIES[1] if k == "P2" else MUTED for k in keys]
    fig, axes = _figure(13, 0.5 * len(keys) + 1.8, ncols=3)
    yy = np.arange(len(keys))[::-1]
    for ax, (metric, ci, title) in zip(axes[:2], [("accuracy", "accuracy_ci", "Accuracy on the accepted (95% CI)"),
                                                  ("macro_f1", "macro_f1_ci", "Macro-F1 on the accepted (95% CI)")]):
        # Scale on the CNN and CNN + VLM systems: the VLM alone, if much lower, goes to the plot edge with its value
        # written, otherwise it squashes the differences of interest.
        main = [metrics[k][ci][0] * 100 for k in keys if k != "S2" and metric in metrics[k]]
        x_lo = max(0.0, min(main) - 3) if main else 0.0
        for y, k, c in zip(yy, keys, colors):
            m = metrics[k]
            if metric not in m:
                continue
            lo, hi = m[ci]
            v = m[metric] * 100
            if v < x_lo:
                ax.plot([x_lo], [y], "<", ms=7, color=c)
                ax.annotate(f"{m[metric]:.1%} (off scale)", (x_lo, y), xytext=(8, 0), textcoords="offset points",
                            va="center", fontsize=8, color=TEXT_2)
                continue
            ax.plot([max(lo * 100, x_lo), hi * 100], [y, y], color=c, lw=2, alpha=0.6)
            ax.plot([v], [y], "o", ms=7, color=c)
            ax.annotate(f"{m[metric]:.1%}", (v, y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8, color=TEXT_2)
        ax.set_xlim(x_lo, 100.5)
        ax.set_title(title, fontsize=9.5, color=TEXT_2, loc="left")
        ax.set_xlabel("%", fontsize=9, color=TEXT_2)
    ax = axes[2]
    ax.barh(yy, [metrics[k]["coverage"] * 100 for k in keys], color=colors, height=0.55)
    for y, k in zip(yy, keys):
        m = metrics[k]
        ax.annotate(f"{m['coverage']:.1%}  ({m['astensioni']} abstentions)", (m["coverage"] * 100, y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT_2)
    ax.set_xlim(0, 135)
    ax.set_title("Coverage (images with an answer)", fontsize=9.5, color=TEXT_2, loc="left")
    for ax in axes:
        ax.set_yticks(yy)
        ax.set_yticklabels(labels if ax is axes[0] else [""] * len(keys))
        ax.grid(axis="y", visible=False)
    fig.suptitle(("[TEST WITH DUMMY VLM] " if dummy else "") + "CNN alone against CNN + VLM second opinion, test",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    _save(fig, path)


def plot_outcomes(outs, n_routed, path, dummy):
    fig, (ax,) = _figure(11, 2.8)
    pols = list(outs)
    yy = np.arange(len(pols))[::-1]
    for y, p in zip(yy, pols):
        left = 0
        for o, color in OUTCOMES:
            v = outs[p][o]
            if v:
                ax.barh(y, v, left=left, color=color, height=0.6, edgecolor=SURFACE)
                ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=8.5,
                        color=SURFACE if color in ("#1f8a5b", "#898781", "#c2410c") else TEXT)
                left += v
    ax.set_yticks(yy)
    ax.set_yticklabels([dict(SYSTEMS)[p] for p in pols])
    ax.set_xlim(0, max(n_routed, 1))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("test images routed to the VLM", fontsize=9, color=TEXT_2)
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in OUTCOMES]
    ax.legend(handles, [o for o, _ in OUTCOMES], ncol=3, frameon=False, fontsize=8, labelcolor=TEXT_2,
              loc="upper center", bbox_to_anchor=(0.5, -0.32))
    _title(ax, f"What changes on the {n_routed} routed images, compared with the CNN alone", dummy)
    fig.tight_layout()
    _save(fig, path)


def plot_confusions(y, preds, titles, classes, path, dummy):
    k = len(classes)
    fig, axes = _figure(13, 5.6, ncols=len(preds))
    for ax, pred, title in zip(axes, preds, titles):
        cols = classes + [ABST]
        M = np.zeros((k, k + 1), int)
        for t, p in zip(y, pred):
            M[t, k if p < 0 else p] += 1
        rows = M.sum(1, keepdims=True)
        frac = np.divide(M, rows, out=np.zeros_like(M, dtype=float), where=rows > 0)
        ax.grid(False)
        ax.imshow(frac, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for i in range(k):
            for j in range(k + 1):
                if M[i, j]:
                    ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=8,
                            color=SURFACE if frac[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(k + 1))
        ax.set_xticklabels(cols, rotation=35, ha="right")
        ax.set_yticks(range(k))
        ax.set_yticklabels([f"{c} (n={int(n)})" for c, n in zip(classes, rows.ravel())])
        ax.set_xlabel("predicted class", fontsize=9, color=TEXT_2)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        _title(ax, title, dummy)
    axes[0].set_ylabel("true class", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    _save(fig, path)


def plot_alpha(rows, path, dummy):
    r = pd.DataFrame(rows)
    fig, axes = _figure(12, 4.2, ncols=2)
    ax = axes[0]
    for key, color, ls in [("S0", MUTED, ":"), ("S1", SERIES[0], "-"), ("P2", SERIES[1], "-"), ("P1", SERIES[1], "--")]:
        ax.plot(r.alpha, r[f"acc_{key}"] * 100, color=color, ls=ls, lw=1.8, marker="o", ms=4,
                label=dict(SYSTEMS)[key])
    ax.set_xlabel("alpha (1 - declared conformal coverage)", fontsize=9, color=TEXT_2)
    ax.set_ylabel("accuracy on the accepted (%)", fontsize=9, color=TEXT_2)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2)
    _title(ax, "Accuracy as alpha varies", dummy)
    ax = axes[1]
    ax.plot(r.alpha, r.routed, color=SERIES[0], lw=1.8, marker="o", ms=4, label="routed to the VLM")
    ax.plot(r.alpha, r.errors_cnn_routed, color=SERIES[1], lw=1.8, marker="o", ms=4,
            label="CNN errors among the routed")
    ax.set_xlabel("alpha", fontsize=9, color=TEXT_2)
    ax.set_ylabel("test images", fontsize=9, color=TEXT_2)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2)
    _title(ax, "How many images go to the VLM", dummy)
    fig.tight_layout()
    _save(fig, path)


def plot_grid(df, d, classes, root, path, dummy, max_n=36, ncols=6):
    idx = np.flatnonzero(d["routed"])[:max_n]
    if len(idx) == 0:
        return
    nrows = int(np.ceil(len(idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.6, nrows * 3.2), facecolor=SURFACE, squeeze=False)
    y = df.label.map(classes.index).to_numpy()
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), idx):
        r = df.iloc[i]
        try:
            img = ImageOps.exif_transpose(Image.open(os.path.join(root, r.local_path))).convert("RGB")
            img.thumbnail((360, 360))
            ax.imshow(img)
        except OSError:
            pass
        p2 = d["P2"][i]
        color = MUTED if p2 < 0 else ("#1f8a5b" if p2 == y[i] else "#c2410c")
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(color)
            s.set_linewidth(3)
        vc = d["vlm_choice"][i]
        vlm = FIXED[d["vlm_fixed_top"][i]] if vc < 0 else classes[vc]
        ax.set_title(f"true: {r.label} ({r.host})\nCNN: {classes[d['cnn_pred'][i]]} {d['cnn_conf'][i]:.2f}\n"
                     f"VLM: {vlm}\nP2: {name(p2, classes)}", fontsize=7.5, color=TEXT, loc="left")
    fig.suptitle(("[TEST WITH DUMMY VLM] " if dummy else "")
                 + "Test images routed to the VLM (border: green = P2 right, orange = wrong, grey = abstention)",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------- main

def evaluate(run, tag, out=None, alpha=0.05, alphas=(0.02, 0.03, 0.04, 0.05, 0.07, 0.10), n_boot=1000,
             grid=True, a_fixed=0.5):
    """a_fixed: weight of the CNN in the P2 fusion; None = choose it on the routed field validation set."""
    root, cfg, classes = run_info(run)
    k = len(classes)
    d_out = out_dir(run, tag, out)
    scores = pd.read_csv(os.path.join(d_out, "vlm_scores.csv"))
    with open(os.path.join(d_out, "vlm_config.json")) as f:
        vcfg = json.load(f)
    dummy = vcfg.get("backend") == "dummy"
    val = attach_vlm(load_predictions(run, "val", root), scores)
    test = attach_vlm(load_predictions(run, "test", root), scores)
    y = test.label.map(classes.index).to_numpy()

    # sensitivity to alpha (a chosen again on val for every alpha)
    sens = []
    for al in sorted(set(alphas) | {alpha}):
        q_, _ = calibrate(val, classes, al)
        v_, _ = route(val, classes, q_)
        t_, _ = route(test, classes, q_)
        a_ = a_fixed if a_fixed is not None else choose_a(v_, classes, q_)[0]
        d_ = decide(t_, classes, a_, q_)
        row = {"alpha": al, "q": q_, "a": a_, "routed": int(d_["routed"].sum()),
               "errors_cnn_routed": int((d_["routed"] & (d_["cnn_pred"] != y)).sum())}
        for key in ("S0", "S1", "P1", "P2"):
            acc = d_[key] >= 0
            row[f"acc_{key}"] = float((d_[key][acc] == y[acc]).mean()) if acc.any() else np.nan
            row[f"cop_{key}"] = float(acc.mean())
        sens.append(row)

    q, n_cal = calibrate(val, classes, alpha)
    val, val_sets = route(val, classes, q)
    test, test_sets = route(test, classes, q)
    a_val, a_rows = choose_a(val, classes, q)  # always computed and saved, also when a is fixed
    a = a_fixed if a_fixed is not None else a_val
    d = decide(test, classes, a, q)
    dv = decide(val, classes, a, q)

    metrics = {k_: system_metrics(y, d[k_], k, n_boot) for k_, _ in SYSTEMS}
    correct = {"CNN": d["S0"] == y, "P2": d["P2_curve"] == y, "S2": d["S2_curve"] == y}
    cnn_cov, cnn_risk, cnn_aurc = rc_curve(correct["CNN"], d["cnn_conf"])
    p2_cov, p2_risk, p2_aurc = rc_curve(correct["P2"], d["P2_conf"])
    s2_cov, s2_risk, s2_aurc = rc_curve(correct["S2"], d["S2_conf"])
    routed = d["routed"]
    outs = {p: outcomes(y, d["cnn_pred"], d[p], routed) for p in ("P1", "P2", "P3")}
    n_val_routed = int((val.background.eq("field") & val.routed).sum())

    summary = {
        "run": os.path.basename(os.path.normpath(run)), "tag": tag, "vlm": vcfg.get("model"), "dummy": dummy,
        "alpha": alpha, "q": q, "threshold_p": 1 - q, "n_calibrazione_val_field": n_cal,
        "coverage_conformal_test": float(test_sets[np.arange(len(y)), y].mean()),
        "size_mean_subsets_test": float(test_sets.sum(1).mean()),
        "routed_test": int(routed.sum()), "errors_cnn_between_routed": int((routed & (d["cnn_pred"] != y)).sum()),
        "errors_cnn_test": int((d["cnn_pred"] != y).sum()), "routed_val_field": n_val_routed,
        "a_chosen": a, "a_fixed": a_fixed is not None, "a_best_on_val": a_val, "choice_a_on_val": a_rows,
        "aurc": {"CNN": cnn_aurc, "CNN+VLM P2": p2_aurc, "VLM alone": s2_aurc},
        "systems": metrics, "outcomes_routed": outs, "sensibilita_alpha": sens,
    }
    with open(os.path.join(d_out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)

    # decisions per image
    frames = []
    for frame, dd in ((val, dv), (test, d)):
        out_df = frame[["sha256", "split", "local_path", "label", "host", "organ", "background", "subset",
                        "routed", "candidate_vlm"]
                       + [c for c in frame.columns if c.startswith("p_vlm_")] + ["mass_letters", "rationale"]].copy()
        out_df.insert(4, "cnn_pred", [classes[i] for i in dd["cnn_pred"]])
        out_df.insert(5, "cnn_conf", dd["cnn_conf"].round(5))
        out_df["vlm_choice"] = [FIXED[f] if c < 0 else classes[c] for c, f in zip(dd["vlm_choice"], dd["vlm_fixed_top"])]
        for key in ("P1", "P2", "P3", "S2"):
            out_df[key] = [name(i, classes) for i in dd[key]]
        out_df["P2_conf"] = dd["P2_conf"].round(5)
        frames.append(out_df)
    pd.concat(frames).to_csv(os.path.join(d_out, "decisions.csv"), index=False)

    # plots
    m = metrics
    plot_risk_coverage(
        [(f"CNN alone (AURC {cnn_aurc:.4f})", cnn_cov, cnn_risk, SERIES[0], "-"),
         (f"CNN + VLM, P2 (AURC {p2_aurc:.4f})", p2_cov, p2_risk, SERIES[1], "-"),
         (f"VLM alone (AURC {s2_aurc:.4f})", s2_cov, s2_risk, MUTED, "--")],
        [("S1", m["S1"]["coverage"], 1 - m["S1"]["accuracy"], SERIES[0], "s"),
         ("P1", m["P1"]["coverage"], 1 - m["P1"]["accuracy"], SERIES[1], "D"),
         ("P2", m["P2"]["coverage"], 1 - m["P2"]["accuracy"], SERIES[1], "o")],
        os.path.join(d_out, "risk_coverage.png"), len(y), dummy)
    plot_compare(metrics, os.path.join(d_out, "comparison_metrics.png"), dummy)
    plot_outcomes(outs, int(routed.sum()), os.path.join(d_out, "outcomes_routed.png"), dummy)
    plot_confusions(y, [d["S0"], d["P2"]], ["CNN alone", f"CNN + VLM, P2 (a = {a})"], classes,
                    os.path.join(d_out, "confusion_cnn_vs_p2.png"), dummy)
    plot_alpha(sens, os.path.join(d_out, "sensibilita_alpha.png"), dummy)
    if grid:
        plot_grid(test, d, classes, root, os.path.join(d_out, "grid_routed.png"), dummy)
    write_readme(d_out, summary, vcfg)
    return summary


def write_readme(d_out, s, vcfg):
    m = s["systems"]
    rows = "\n".join(
        f"| {k} | {lab} | {m[k]['coverage']:.1%} | {m[k].get('accuracy', float('nan')):.1%} "
        f"({m[k]['accuracy_ci'][0]:.1%}-{m[k]['accuracy_ci'][1]:.1%}) | {m[k].get('macro_f1', float('nan')):.3f} | "
        f"{m[k].get('errors', '-')} | {m[k]['astensioni']} |"
        for k, lab in SYSTEMS if "accuracy" in m[k])
    outcomes = "\n".join(f"| {p} | " + " | ".join(str(v) for v in s["outcomes_routed"][p].values()) + " |"
                      for p in s["outcomes_routed"])
    text = f"""# VLM second opinion on run {s['run']} ({s['tag']})

{'**WARNING: code test with a DUMMY VLM (backend dummy). The numbers have no meaning.**' if s['dummy'] else ''}

Second opinion of the VLM. The run was not modified: this folder reads `eval_val/predictions.csv` and
`eval_test/predictions.csv` of the run and the scores of the VLM `{s['vlm']}` (`vlm_scores.csv`, from `vlm_judge.py`).
Regenerate it with `python3 training/second_opinion/fuse_eval.py <run> --tag {s['tag']}`.

## Settings

- LAC conformal prediction sets, alpha = {s['alpha']}, calibrated on {s['n_calibrazione_val_field']} field validation images:
  threshold p >= {s['threshold_p']:.4f}. Coverage on the test set {s['coverage_conformal_test']:.3f}, mean size of the
  sets {s['size_mean_subsets_test']:.2f}.
- Routed to the VLM: {s['routed_test']} test images out of {m['S0']['accepted']}, which contain
  {s['errors_cnn_between_routed']} of the {s['errors_cnn_test']} CNN errors.
- Weight of the CNN in the P2 fusion: a = {s['a_chosen']} ({'fixed before the tests' if s['a_fixed'] else 'chosen on val'}).
  On the {s['routed_val_field']} routed field validation images the best value would be
  {s['a_best_on_val']}: with so few images the choice is not reliable (details in metrics.json).
- Class descriptions: version `{vcfg.get('descriptions_version')}` (not reviewed by a plant pathologist), prompt `{vcfg.get('prompt_version')}`,
  images to the VLM with maximum side {vcfg.get('max_side')} px, plant part in the prompt: {vcfg.get('organ_in_prompt')}.

## Results on the test set

| | System | Coverage | Accuracy on the accepted (95% CI) | Macro-F1 | Errors | Abstentions |
|---|---|---|---|---|---|---|
{rows}

AURC (area under the risk-coverage curve, lower is better): CNN {s['aurc']['CNN']:.4f},
CNN + VLM P2 {s['aurc']['CNN+VLM P2']:.4f}, VLM alone {s['aurc']['VLM alone']:.4f}.

Outcomes on the {s['routed_test']} routed images:

| Policy | {' | '.join(o for o, _ in OUTCOMES)} |
|---|{'---|' * len(OUTCOMES)}
{outcomes}

## Plots

| File | What it shows |
|---|---|
| `risk_coverage.png` | error on the accepted as a function of the accepted share: CNN, CNN + VLM (P2), VLM alone; the points are S1, P1, P2 with their abstentions |
| `comparison_metrics.png` | accuracy and macro-F1 on the accepted with 95% CI, and coverage, for all systems |
| `outcomes_routed.png` | for P1, P2, P3: how many routed images the VLM corrects, leaves right, spoils, or leads to abstention |
| `confusion_cnn_vs_p2.png` | confusion matrices of the CNN and of P2, with the abstention column |
| `sensibilita_alpha.png` | accuracy and number of routed images as alpha varies |
| `grid_routed.png` | the routed images with true class, CNN, VLM and P2 decision |

## Limits of this pilot

- One run and one seed only; no conclusion for sharka and brown spot (3 test images each).
- Class descriptions not reviewed by a plant pathologist.
- Possible contamination: many test images are public and the VLM may have seen them in pre-training.
- `decisions.csv` has the VLM textual rationale for the images with CNN confidence below the threshold of
  `vlm_judge.py`: read it before trusting the numbers.
"""
    with open(os.path.join(d_out, "README.md"), "w") as f:
        f.write(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--tag", default=default_tag(DEFAULT_MODEL),
                    help="scores subfolder (default: current model and prompt version; the pilot's v1 "
                    "is Qwen2.5-VL-7B-Instruct)")
    ap.add_argument("--out", default=None, help="scores folder instead of <run>/second_opinion/<tag>")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--a", default="0.5", help="weight of the CNN in the P2 fusion (0-1), or 'val' to choose it "
                    "on the routed field validation set")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-grid", action="store_true", help="without the image grid (which reads them from disk)")
    args = ap.parse_args(argv)
    s = evaluate(args.run, args.tag, args.out, args.alpha, n_boot=args.n_boot, grid=not args.no_grid,
                 a_fixed=None if args.a == "val" else float(args.a))
    m = s["systems"]
    print(f"alpha {s['alpha']}: routed {s['routed_test']} (CNN errors among them "
          f"{s['errors_cnn_between_routed']}/{s['errors_cnn_test']}), a = {s['a_chosen']}")
    for k_, lab in SYSTEMS:
        if "accuracy" in m[k_]:
            print(f"  {k_} {lab:38s} coverage {m[k_]['coverage']:.1%}  accuracy {m[k_]['accuracy']:.1%}  "
                  f"errors {m[k_]['errors']}  abstentions {m[k_]['astensioni']}")
    print("  AURC: " + ", ".join(f"{k_} {v:.4f}" for k_, v in s["aurc"].items()))


if __name__ == "__main__":
    main()
