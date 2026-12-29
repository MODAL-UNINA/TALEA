#!/usr/bin/env python3
"""Variant of the second opinion: CNN + VLM fusion on ALL images, not only on those routed by the conformal step.

Rationale: in the pilot the VLM alone errs on images different from those of the CNN (better on PSA, leaf_curl, sharka,
worse on brown_rot), but the CNN errors made with high confidence (e.g. PSA -> healthy) are never routed.

Method, without GPU, with the scores already computed by vlm_judge.py:
- candidate classes = classes possible for the host (the same as for the VLM alone); the fixed options ("none",
  "non assessable") do not enter the choice of the class;
- p_fused proportional to p_CNN^a * p_VLM^(1-a), with the two distributions renormalised over the candidates;
- a is chosen ONLY on the field validation set (maximum accuracy; on a tie, the higher a = more weight to the CNN);
  the test set is looked at once, with the chosen a;
- for the risk-coverage curve the confidence is the maximum p_fused, or the maximum p_fused x (1 - probability of the
  fixed options): which one is chosen on the validation set (lower AURC), and both are reported.

Comparisons on the test set: CNN alone (S0), P2 on the routed images only (as in fuse_eval.py, same alpha and a),
fusion on all images (F). For the errors, the exact McNemar test between S0 and F is reported (corrected and
spoiled images).

Writes to <run>/second_opinion/<tag>_fusion-all_images/ (a separate folder: it does not touch that of fuse_eval.py):
metrics.json, decisions.csv, README.md and the plots choice_a_val.png, risk_coverage.png, recall_per_class.png,
confusion_cnn_vs_fusion.png, images_changed.png.

--without-host (test without the host constraint): all images are treated as of unknown host, the fusion and the
conformal step use all classes. It requires a run trained without --host-mask and VLM scores computed with
vlm_judge.py --without-host (otherwise the script stops).

Usage (from the repository root, without GPU):
    python3 training/second_opinion/fusion_all.py training/runs/<run>
    python3 training/second_opinion/fusion_all.py training/runs/<run> --tag Qwen2.5-VL-7B-Instruct
Several runs with the VLM scores of another run (same images) and summary in second_opinion/summaries/:
    python3 training/second_opinion/fusion_all.py training/runs/0{17,18,19}_* \\
        --vlm-from training/runs/017_vgg16_eca_scaffold_9client_seed42 --summary
"""

import argparse
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import FIXED, load_predictions, out_dir, run_info  # noqa: E402
from conformal import calibrate, possible_matrix, prob_matrix, route  # noqa: E402
from fuse_eval import attach_vlm, decide, rc_curve, system_metrics  # noqa: E402
from vlm_judge import DEFAULT_MODEL, default_tag  # noqa: E402
from evaluate import wilson  # noqa: E402  (training/ is already in the path through common)
from plots import MUTED, SEQ, SERIES, SURFACE, TEXT, TEXT_2, _figure, _save  # noqa: E402

A_GRID = np.round(np.linspace(0, 1, 21), 2)
A_REF = 0.7  # a chosen on the val of run 017: on the other runs this one is also reported, as a check
SUFFIX = "_fusion-all"
SUMMARY_DIR = os.path.join(HERE, "summaries")


def fuse_all(df, classes, a):
    """Fusion on all images among the classes possible for the host. Returns pred, max p_fused, fixed-option mass."""
    P = prob_matrix(df, classes)
    V = df[["p_vlm_" + c for c in classes]].fillna(0).to_numpy(float)
    mass_fixed = df[["p_vlm_" + o for o in FIXED]].to_numpy(float).sum(1)
    H = possible_matrix(df, classes)
    eps = 1e-6
    pc = np.where(H, P + eps, 0.0)
    pc /= pc.sum(1, keepdims=True)
    pv = np.where(H, V + eps, 0.0)
    pv /= pv.sum(1, keepdims=True)
    fused = np.where(H, pc ** a * pv ** (1 - a), 0.0)
    fused /= fused.sum(1, keepdims=True)
    return fused.argmax(1), fused.max(1), mass_fixed


def mcnemar_exact(b, c):
    """Two-sided p of the exact McNemar test (binomial with p = 1/2 on the b + c discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# ---------------------------------------------------------------- plots

def plot_a(rows, a, acc_cnn, path, n):
    r = pd.DataFrame(rows)
    fig, (ax,) = _figure(7.5, 4)
    ax.plot(r.a, r.accuracy * 100, "o-", color=SERIES[1], ms=4, lw=1.8, label="fusion on all")
    ax.axhline(acc_cnn * 100, color=SERIES[0], ls=":", lw=1.5, label="CNN alone (a = 1)")
    best = r[r.a == a].iloc[0]
    ax.plot([a], [best.accuracy * 100], "o", ms=10, mfc="none", mec=TEXT, mew=1.5)
    ax.annotate(f"chosen a = {a}", (a, best.accuracy * 100), xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=8.5, color=TEXT_2)
    ax.set_xlabel("a = weight of the CNN (0 = VLM only, 1 = CNN only)", fontsize=9, color=TEXT_2)
    ax.set_ylabel("accuracy (%)", fontsize=9, color=TEXT_2)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT_2, loc="lower right")
    ax.set_title(f"Choice of a on the field validation set (n = {n}); the test set is not used", fontsize=11, color=TEXT,
                 loc="left")
    fig.tight_layout()
    _save(fig, path)


def plot_rc(curves, points, path, n):
    fig, axes = _figure(12, 4.6, ncols=2)
    for ax, (x0, sub) in zip(axes, [(0.0, "full coverage"), (0.8, "zoom: coverage 80-100%")]):
        tops = []
        for label, cov, risk, color, ls in curves:
            m = cov >= x0
            ax.plot(cov[m], risk[m] * 100, color=color, ls=ls, lw=1.8, label=label)
            tops.append(float(risk[m].max()) * 100)
        for j, (label, cov, risk, color, marker) in enumerate(points):
            if cov >= x0:
                ax.plot([cov], [risk * 100], marker, ms=8, color=color, mec=SURFACE, mew=1.2, zorder=5)
                if x0 > 0:
                    ax.annotate(label, (cov, risk * 100), xytext=(-40, 14 + 12 * j), textcoords="offset points",
                                ha="center", fontsize=8.5, color=TEXT_2,
                                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        ax.set_xlim(x0, 1.005)
        ax.set_ylim(0, max(tops) * 1.15 if x0 > 0 else None)
        ax.set_xlabel("coverage (share of accepted images)", fontsize=9, color=TEXT_2)
        ax.set_ylabel("error on the accepted (%)", fontsize=9, color=TEXT_2)
        ax.set_title(sub, fontsize=9.5, color=TEXT_2, loc="left")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=TEXT_2)
    fig.suptitle(f"Error as a function of coverage, test (n = {n}): the lower the curve, the better", x=0.01,
                 ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    _save(fig, path)


def plot_recall(y, preds, names, classes, path):
    labels = [c for c in classes if (y == classes.index(c)).any()]
    fig, (ax,) = _figure(9, 0.5 * len(labels) + 1.6)
    yy = np.arange(len(labels))[::-1]
    colors = [SERIES[0], MUTED, SERIES[1]]
    offs = np.linspace(-0.22, 0.22, len(preds))
    for pred, nm, color, off in zip(preds, names, colors, offs):
        for yv, c in zip(yy, labels):
            m = y == classes.index(c)
            ok = int((pred[m] == y[m]).sum())
            lo, hi = wilson(ok, int(m.sum()))
            ax.hlines(yv + off, lo * 100, hi * 100, color=color, lw=2, alpha=0.5)
            ax.plot(ok / m.sum() * 100, yv + off, "o", color=color, ms=6, label=nm if c == labels[0] else None)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{c} (n={int((y == classes.index(c)).sum())})" for c in labels])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("recall on the test set (%), 95% CI", fontsize=9, color=TEXT_2)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT_2, loc="lower left")
    ax.set_title("Recall per class, without abstentions", fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    _save(fig, path)


def plot_confusions(y, preds, titles, classes, path):
    k = len(classes)
    fig, axes = _figure(12, 5.4, ncols=len(preds))
    for ax, pred, title in zip(axes, preds, titles):
        M = np.zeros((k, k), int)
        for t, p in zip(y, pred):
            M[t, p] += 1
        rows = M.sum(1, keepdims=True)
        frac = np.divide(M, rows, out=np.zeros_like(M, dtype=float), where=rows > 0)
        ax.grid(False)
        ax.imshow(frac, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for i in range(k):
            for j in range(k):
                if M[i, j]:
                    ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=8,
                            color=SURFACE if frac[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(k))
        ax.set_xticklabels(classes, rotation=35, ha="right")
        ax.set_yticks(range(k))
        ax.set_yticklabels([f"{c} (n={int(n)})" for c, n in zip(classes, rows.ravel())])
        ax.set_xlabel("predicted class", fontsize=9, color=TEXT_2)
        ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    axes[0].set_ylabel("true class", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    _save(fig, path)


def plot_changed(df, cnn_pred, cnn_conf, f_pred, f_conf, classes, root, path, max_n=36, ncols=6):
    y = df.label.map(classes.index).to_numpy()
    idx = np.flatnonzero(cnn_pred != f_pred)
    # first those corrected by the fusion, then the spoiled ones, then the others
    order = sorted(idx, key=lambda i: (0 if f_pred[i] == y[i] else 1 if cnn_pred[i] == y[i] else 2, -cnn_conf[i]))
    idx = order[:max_n]
    if not idx:
        return
    nrows = int(np.ceil(len(idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.6, nrows * 3.1), facecolor=SURFACE, squeeze=False)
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
        color = "#1f8a5b" if f_pred[i] == y[i] else "#c2410c" if cnn_pred[i] == y[i] else MUTED
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(color)
            s.set_linewidth(3)
        ax.set_title(f"true: {r.label} ({r.host})\nCNN: {classes[cnn_pred[i]]} {cnn_conf[i]:.2f}\n"
                     f"fusion: {classes[f_pred[i]]} {f_conf[i]:.2f}", fontsize=7.5, color=TEXT, loc="left")
    fig.suptitle("Test images on which the fusion changes the CNN class "
                 "(border: green = corrected, orange = spoiled, grey = wrong in both)",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------- main

def load_test_v1(path):
    """sha256 of test v1 (444 images), read from a predictions.csv (usually that of run 017)."""
    return set(pd.read_csv(path, usecols=["sha256"]).sha256)


def evaluate(run, tag, alpha=0.05, a_p2=0.5, n_boot=1000, grid=True, vlm_from=None, a_ref=A_REF, without_host=False,
             test_v1=None):
    """vlm_from: run from which to read the VLM scores (same images; the VLM does not depend on the CNN).
    test_v1: set of sha256; if given, the test metrics are computed only on these images and the others
    (the 54 healthy NZDL kiwi images) are reported separately in metrics.json, entry "heldout_test_v1"."""
    root, cfg, classes = run_info(run)
    k = len(classes)
    src = os.path.join(vlm_from or run, "second_opinion", tag)
    if not os.path.exists(os.path.join(src, "vlm_scores.csv")):
        sys.exit(f"VLM scores missing in {src}: give --vlm-from or run vlm_judge.py")
    dst = out_dir(run, tag + SUFFIX)
    scores = pd.read_csv(os.path.join(src, "vlm_scores.csv"))
    with open(os.path.join(src, "vlm_config.json")) as f:
        vcfg = json.load(f)
    val = attach_vlm(load_predictions(run, "val", root), scores)
    test = attach_vlm(load_predictions(run, "test", root), scores)
    extra = test.iloc[0:0]
    if test_v1 is not None:
        in_v1 = test.sha256.isin(test_v1)
        if in_v1.sum() != len(test_v1):
            sys.exit(f"{run}: the test contains {int(in_v1.sum())} images of test v1 out of {len(test_v1)}")
        extra = test[~in_v1].reset_index(drop=True)
        test = test[in_v1].reset_index(drop=True)
    if without_host:
        # the host constraint must not enter anywhere: not in the CNN, not in the VLM, not here
        if cfg.get("host_mask"):
            sys.exit(f"{run} is trained with --host-mask: the test without host needs a run without it")
        if not vcfg.get("without_host"):
            sys.exit(f"the VLM scores in {src} use the host: run vlm_judge.py --without-host again")
        val["host"], test["host"] = "unknown", "unknown"
    elif vcfg.get("without_host") or not cfg.get("host_mask"):
        sys.exit("run or VLM scores without the host constraint: use --without-host (and the same for both)")

    # --- choices on the field validation set only
    vf = val[val.background == "field"].reset_index(drop=True)
    yv = vf.label.map(classes.index).to_numpy()
    rows = []
    for a in A_GRID:
        pred, conf, mf = fuse_all(vf, classes, a)
        ok = pred == yv
        rows.append({"a": float(a), "accuracy": float(ok.mean()), "errors": int((~ok).sum()),
                     "aurc_pfusa": rc_curve(ok, conf)[2], "aurc_pfusa_x_nonfisse": rc_curve(ok, conf * (1 - mf))[2]})
    a = max(rows, key=lambda r: (round(r["accuracy"], 9), r["a"]))["a"]
    rv = next(r for r in rows if r["a"] == a)
    conf_kind = "pfusa_x_nonfisse" if rv["aurc_pfusa_x_nonfisse"] < rv["aurc_pfusa"] else "pfusa"
    acc_cnn_val = float((prob_matrix(vf, classes).argmax(1) == yv).mean())

    # --- test, once
    y = test.label.map(classes.index).to_numpy()
    q, _ = calibrate(val, classes, alpha)
    test_r, _ = route(test, classes, q)
    d = decide(test_r, classes, a_p2, q)
    f_pred, f_conf, f_mf = fuse_all(test, classes, a)
    f_conf2 = f_conf * (1 - f_mf)
    sel_conf = f_conf2 if conf_kind == "pfusa_x_nonfisse" else f_conf

    systems = {"S0": ("CNN alone", d["S0"]), "P2": (f"CNN + VLM on the routed images, P2 (a = {a_p2})", d["P2"]),
               "F": (f"CNN + VLM on all images, fusion (a = {a})", f_pred)}
    metrics = {key: dict(system_metrics(y, pred, k, n_boot), name=nm) for key, (nm, pred) in systems.items()}
    cnn_ok, f_ok = d["S0"] == y, f_pred == y
    b, c = int((~cnn_ok & f_ok).sum()), int((cnn_ok & ~f_ok).sum())
    # same computation with the fixed reference a (the value chosen on run 017), as a check
    r_ok = fuse_all(test, classes, a_ref)[0] == y
    br, cr = int((~cnn_ok & r_ok).sum()), int((cnn_ok & ~r_ok).sum())

    curves = {"CNN": rc_curve(cnn_ok, d["cnn_conf"]), "P2": rc_curve(d["P2_curve"] == y, d["P2_conf"]),
              "F_pfusa": rc_curve(f_ok, f_conf), "F_pfusa_x_nonfisse": rc_curve(f_ok, f_conf2)}
    # fusion error at the same coverage as P2 (the most confident by the confidence chosen on val)
    cov_p2 = metrics["P2"]["coverage"]
    n_keep = int(round(cov_p2 * len(y)))
    keep = np.argsort(-sel_conf, kind="stable")[:n_keep]
    err_f_at_p2 = int((~f_ok[keep]).sum())

    per_class = []
    for ci, cl in enumerate(classes):
        m = y == ci
        if m.any():
            per_class.append({"class_name": cl, "n": int(m.sum()), "recall_cnn": float(cnn_ok[m].mean()),
                              "recall_fusion": float(f_ok[m].mean()),
                              "correct": int((~cnn_ok & f_ok & m).sum()), "spoiled": int((cnn_ok & ~f_ok & m).sum())})

    summary = {
        "run": os.path.basename(os.path.normpath(run)), "strategy": cfg.get("strategy"), "seed": cfg.get("seed"),
        "scores_vlm_from": os.path.basename(os.path.normpath(vlm_from or run)), "tag_vlm": tag,
        "constraint_host": not without_host, "vlm": vcfg.get("model"),
        "prompt": vcfg.get("prompt_version"), "descriptions": vcfg.get("descriptions_version"),
        "choices_on_val": {"n_val_field": len(vf), "a": a, "accuracy_val_cnn": acc_cnn_val,
                          "accuracy_val_fusion": rv["accuracy"], "confidence_per_curve": conf_kind, "grid": rows},
        "P2_routed": {"alpha": alpha, "a": a_p2, "routed_test": int(d["routed"].sum())},
        "test": {"systems": metrics, "mcnemar": {"correct_from_fusion": b, "spoiled_from_fusion": c,
                                                   "p_exact": mcnemar_exact(b, c)},
                 "a_fixed_of_reference": {"a": a_ref, "errors": int((~r_ok).sum()), "correct": br, "spoiled": cr,
                                            "p_exact": mcnemar_exact(br, cr)},
                 "aurc": {key: v[2] for key, v in curves.items()},
                 "errors_fusion_at_coverage_of_P2": {"coverage": cov_p2, "accepted": n_keep,
                                                        "errors": err_f_at_p2,
                                                        "errors_P2": metrics["P2"].get("errors")},
                 "per_class": per_class},
    }
    if len(extra):
        ye = extra.label.map(classes.index).to_numpy()
        ce = prob_matrix(extra, classes).argmax(1) == ye
        fe = fuse_all(extra, classes, a)[0] == ye
        summary["heldout_test_v1"] = {
            "n": len(extra), "classes": extra.label.value_counts().to_dict(),
            "client": extra.client.value_counts().to_dict() if "client" in extra else {},
            "errors_cnn": int((~ce).sum()), "errors_fusion": int((~fe).sum()),
            "correct_from_fusion": int((~ce & fe).sum()), "spoiled_from_fusion": int((ce & ~fe).sum())}
    with open(os.path.join(dst, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)

    frames = []
    extra_out = extra.assign(split="test_outside_v1") if len(extra) else extra
    for frame in (val, test, extra_out):
        if not len(frame):
            continue
        pr, cf, mf = fuse_all(frame, classes, a)
        o = frame[["sha256", "split", "local_path", "label", "host", "background"]].copy()
        o["cnn_pred"] = [classes[i] for i in prob_matrix(frame, classes).argmax(1)]
        o["cnn_conf"] = prob_matrix(frame, classes).max(1).round(5)
        o["vlm_top"] = frame.vlm_top
        o["fusion"] = [classes[i] for i in pr]
        o["p_fused"] = cf.round(5)
        o["mass_options_fixed"] = mf.round(5)
        frames.append(o)
    pd.concat(frames).to_csv(os.path.join(dst, "decisions.csv"), index=False)

    # --- plots
    plot_a(rows, a, acc_cnn_val, os.path.join(dst, "choice_a_val.png"), len(vf))
    main_f = "F_" + conf_kind
    other_f = "F_pfusa" if conf_kind != "pfusa" else "F_pfusa_x_nonfisse"
    lab = {"F_pfusa": "fused p", "F_pfusa_x_nonfisse": "fused p x (1 - fixed options)"}
    plot_rc([(f"CNN alone (AURC {curves['CNN'][2]:.4f})", *curves["CNN"][:2], SERIES[0], "-"),
             (f"P2 on the routed (AURC {curves['P2'][2]:.4f})", *curves["P2"][:2], MUTED, "-"),
             (f"fusion on all, {lab[main_f]} (AURC {curves[main_f][2]:.4f})", *curves[main_f][:2], SERIES[1], "-"),
             (f"fusion on all, {lab[other_f]} (AURC {curves[other_f][2]:.4f})", *curves[other_f][:2], SERIES[1],
              ":")],
            [("P2 with abstentions", cov_p2, 1 - metrics["P2"]["accuracy"], MUTED, "o")],
            os.path.join(dst, "risk_coverage.png"), len(y))
    plot_recall(y, [d["S0"], d["P2_curve"], f_pred], ["CNN alone", "P2 on the routed (without abstentions)",
                                                      f"fusion on all (a = {a})"], classes,
                os.path.join(dst, "recall_per_class.png"))
    plot_confusions(y, [d["S0"], f_pred], ["CNN alone", f"Fusion on all (a = {a})"], classes,
                    os.path.join(dst, "confusion_cnn_vs_fusion.png"))
    if grid:
        plot_changed(test, d["S0"], d["cnn_conf"], f_pred, f_conf, classes, root,
                     os.path.join(dst, "images_changed.png"))
    write_readme(dst, summary)
    return summary, dst


def write_readme(dst, s):
    t = s["test"]
    m = t["systems"]
    sv = s["choices_on_val"]
    rows = "\n".join(f"| {k} | {v['name']} | {v['coverage']:.1%} | {v['accuracy']:.1%} ({v['accuracy_ci'][0]:.1%}-"
                     f"{v['accuracy_ci'][1]:.1%}) | {v['macro_f1']:.3f} | {v['errors']} |" for k, v in m.items())
    pc = "\n".join(f"| {r['class_name']} | {r['n']} | {r['recall_cnn']:.1%} | {r['recall_fusion']:.1%} | {r['correct']} | "
                   f"{r['spoiled']} |" for r in t["per_class"])
    mc = t["mcnemar"]
    e = t["errors_fusion_at_coverage_of_P2"]
    text = f"""# CNN + VLM fusion on all images, run {s['run']} ({s['tag_vlm']})

{'' if s['constraint_host'] else '**Test WITHOUT the host constraint**: CNN trained without --host-mask, VLM without the plant name, fusion and conformal step on all classes.'}

Variant of the second opinion. It does not touch the run or the folder `{s['tag_vlm']}`: it reads the CNN predictions and
`{s['tag_vlm']}/vlm_scores.csv` of run {s['scores_vlm_from']}. Regenerate it with
`python3 training/second_opinion/fusion_all.py <run> --tag {s['tag_vlm']}{' --vlm-from training/runs/' + s['scores_vlm_from'] if s['scores_vlm_from'] != s['run'] else ''}`.

## Method

On every image: p proportional to p_CNN^a * p_VLM^(1-a) over the classes possible for the host (the fixed options
"none" and "non assessable" do not choose the class). The weight a is chosen on the field validation set
({sv['n_val_field']} images): a = {sv['a']}, val accuracy {sv['accuracy_val_fusion']:.1%} against
{sv['accuracy_val_cnn']:.1%} for the CNN alone. Confidence for the risk-coverage curve chosen on val:
`{sv['confidence_per_curve']}`.

## Test (looked at only once, with the choices made on val)

| | System | Coverage | Accuracy (95% CI) | Macro-F1 | Errors |
|---|---|---|---|---|---|
{rows}

- Fusion against CNN: {mc['correct_from_fusion']} images corrected, {mc['spoiled_from_fusion']} spoiled
  (exact McNemar p = {mc['p_exact']:.3f}).
- At the same coverage as P2 ({e['coverage']:.1%}, {e['accepted']} images) the fusion makes {e['errors']} errors,
  P2 {e['errors_P2']}.
- AURC: """ + ", ".join(f"{k} {v:.4f}" for k, v in t["aurc"].items()) + f"""

| Class | n | Recall CNN | Recall fusion | Corrected | Spoiled |
|---|---|---|---|---|---|
{pc}

## Plots

| File | What it shows |
|---|---|
| `choice_a_val.png` | accuracy on the field validation set as a varies, with the chosen a |
| `risk_coverage.png` | error as a function of coverage on the test set: CNN, P2 on the routed, fusion on all |
| `recall_per_class.png` | recall per class on the test set, with 95% CI |
| `confusion_cnn_vs_fusion.png` | confusion matrices of the CNN and of the fusion |
| `images_changed.png` | the test images on which the fusion changes the CNN class |

## Limits

- One run, one seed only; the test set of run 017 had already been looked at in the pilot, so this is a hint, not
  a confirmation (which needs seeds 018/019 or the 2027 campaign).
- Class descriptions not reviewed by a plant pathologist (`{s['descriptions']}`), prompt `{s['prompt']}`.
- Possible contamination: the VLM may have seen the public images in pre-training.
"""
    with open(os.path.join(dst, "README.md"), "w") as f:
        f.write(text)


PRIMARY = ("018", "019")  # primary runs of the check
CRITERION = ("Criterion: "
            "a chosen on the field validation set of each run;\nprimary outcome = test errors of fusion against CNN, "
                    "exact McNemar.")


def summarize(summaries, tag, primary=PRIMARY, name=None, protocol=None):
    """Table and plot over several runs, with the outcome of the check protocol on the primary runs.
    name: suffix of the summary file (so as not to overwrite that of the VGG16 runs)."""
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    rows = []
    for s in summaries:
        t, sv = s["test"], s["choices_on_val"]
        m, r = t["systems"], t["a_fixed_of_reference"]
        rows.append({"run": s["run"], "strategy": s["strategy"], "seed": s["seed"], "a_val": sv["a"],
                     "acc_val_cnn": sv["accuracy_val_cnn"], "acc_val_fusion": sv["accuracy_val_fusion"],
                     "errors_cnn": m["S0"]["errors"], "errors_P2": m["P2"]["errors"], "errors_fusion": m["F"]["errors"],
                     "correct": t["mcnemar"]["correct_from_fusion"], "spoiled": t["mcnemar"]["spoiled_from_fusion"],
                     "p_mcnemar": t["mcnemar"]["p_exact"], "macro_f1_cnn": m["S0"]["macro_f1"],
                     "macro_f1_fusion": m["F"]["macro_f1"], "aurc_cnn": t["aurc"]["CNN"],
                     "aurc_fusion": t["aurc"]["F_pfusa"], f"errors_fusion_a{A_REF}": r["errors"],
                     f"p_mcnemar_a{A_REF}": r["p_exact"]})
    df = pd.DataFrame(rows)
    base = os.path.join(SUMMARY_DIR, f"fusion_all_{tag}" + (f"_{name}" if name else ""))
    df.round(5).to_csv(base + ".csv", index=False)

    n = len(df)
    fig, axes = _figure(13, 0.42 * n + 1.8, ncols=2)
    yy = np.arange(n)[::-1]
    names = [f"{r.run[:3]} {r.strategy} seed {r.seed}" for r in df.itertuples()]
    for ax, (c0, c1, title, scale) in zip(axes, [
            ("errors_cnn", "errors_fusion", "Errors on the test set (444 images)", 1),
            ("aurc_cnn", "aurc_fusion", "AURC on the test set (lower is better)", 1)]):
        for y_, r in zip(yy, df.itertuples()):
            v0, v1 = getattr(r, c0) * scale, getattr(r, c1) * scale
            ax.plot([v0, v1], [y_, y_], color=MUTED, lw=1.5, zorder=1)
            ax.plot([v0], [y_], "o", color=SERIES[0], ms=7, label="CNN alone" if y_ == yy[0] else None)
            ax.plot([v1], [y_], "o", color=SERIES[1], ms=7, label="fusion on all (a from val)" if y_ == yy[0] else None)
        ax.set_yticks(yy)
        ax.set_yticklabels(names if ax is axes[0] else [""] * n)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(left=0)
        ax.set_title(title, fontsize=9.5, color=TEXT_2, loc="left")
    for y_, r in zip(yy, df.itertuples()):
        axes[0].annotate(f"+{r.correct} / -{r.spoiled}, p = {r.p_mcnemar:.3g}", (r.errors_cnn, y_), xytext=(8, 0),
                         textcoords="offset points", va="center", fontsize=8, color=TEXT_2)
    axes[1].legend(frameon=False, fontsize=8.5, labelcolor=TEXT_2, loc="upper right")
    fig.suptitle(f"CNN + VLM fusion on all images, runs compared (VLM scores: {tag})", x=0.01, ha="left",
                 fontsize=11, color=TEXT)
    fig.tight_layout()
    _save(fig, base + ".png")

    prim = df[df.run.str[:3].isin(primary)]
    if len(prim) == len(primary):
        ok = bool(((prim.errors_fusion < prim.errors_cnn) & (prim.p_mcnemar < 0.05)).all())
        verdict = ("**confirmed**" if ok else "**not confirmed**") + (
            f" on the primary runs {', '.join(primary)} (errors decreasing with McNemar p < 0,05 in all).")
    else:
        verdict = f"protocol of runs {', '.join(primary)} not applicable to this group of runs."
    cols = ["run", "strategy", "seed", "a_val", "errors_cnn", "errors_P2", "errors_fusion", "correct", "spoiled",
            "p_mcnemar", f"errors_fusion_a{A_REF}", "aurc_cnn", "aurc_fusion"]
    table = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join(
        "| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |"
        for r in df[cols].itertuples(index=False))
    with open(base + ".md", "w") as f:
        f.write(f"""# CNN + VLM fusion on all images: check on several runs

VLM scores: `{tag}` (same images for all runs; the VLM does not see the CNN). {protocol or CRITERION}

Protocol outcome: {verdict}

{table}

Limit: the test set (444 images) is the same for all runs and had already been looked at in run 017. The check tells
whether the gain holds when the CNN changes, not on new images (that needs the 2027 campaign).
""")
    return df, verdict, base


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tag", default=None, help="subfolder with the VLM scores (default: current model and prompt, "
                    "with _without-host if --without-host is used)")
    ap.add_argument("--without-host", action="store_true", help="test without the host constraint (see above)")
    ap.add_argument("--vlm-from", default=None, help="run from which to read the VLM scores (same val and test "
                    "images; the VLM does not depend on the CNN, so it need not be run again)")
    ap.add_argument("--a-rif", type=float, default=A_REF, help="fixed a reported as a check")
    ap.add_argument("--alpha", type=float, default=0.05, help="conformal alpha for the comparison with P2")
    ap.add_argument("--a-p2", type=float, default=0.5, help="a of P2 on the routed images (as in fuse_eval.py)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument("--summary", action="store_true", help="table and plot over all the given runs")
    ap.add_argument("--test-v1", default=None, help="predictions.csv that defines test v1 (444 images, usually that of run 017): metrics only on those, the other test images separately")
    ap.add_argument("--main", nargs="+", default=list(PRIMARY), help="prefixes (3 digits) of the primary runs of the protocol: the fusion is confirmed if in all of them the errors decrease with McNemar p < 0.05")
    ap.add_argument("--name-summary", default=None, help="suffix of the summary file")
    ap.add_argument("--protocol", default=None, help="text on the protocol to write into the summary")
    args = ap.parse_args(argv)
    args.tag = args.tag or default_tag(DEFAULT_MODEL, without_host=args.without_host)
    summaries = []
    for run in args.runs:
        print(f"== {os.path.basename(os.path.normpath(run))}")
        s, dst = evaluate(run, args.tag, args.alpha, args.a_p2, args.n_boot, not args.no_grid, args.vlm_from,
                          args.a_rif, args.without_host, load_test_v1(args.test_v1) if args.test_v1 else None)
        summaries.append(s)
        report(s, dst)
    if args.summary:
        df, verdict, base = summarize(summaries, args.tag, tuple(args.main), args.name_summary, args.protocol)
        print(df[["run", "a_val", "errors_cnn", "errors_P2", "errors_fusion", "correct", "spoiled", "p_mcnemar",
                  f"errors_fusion_a{args.a_rif}"]].to_string(index=False))
        print("protocol: " + verdict.replace("*", ""))
        print(f"written {base}.md, .csv, .png")


def report(s, dst):
    sv, t = s["choices_on_val"], s["test"]
    print(f"field val (n={sv['n_val_field']}): a = {sv['a']}, fusion accuracy {sv['accuracy_val_fusion']:.1%}"
          f" against CNN {sv['accuracy_val_cnn']:.1%}; confidence {sv['confidence_per_curve']}")
    for k_, v in t["systems"].items():
        print(f"  {k_:3s} {v['name']:45s} coverage {v['coverage']:.1%}  accuracy {v['accuracy']:.1%}  "
              f"macro-F1 {v['macro_f1']:.3f}  errors {v['errors']}")
    print(f"  McNemar: corrected {t['mcnemar']['correct_from_fusion']}, spoiled "
          f"{t['mcnemar']['spoiled_from_fusion']}, p = {t['mcnemar']['p_exact']:.3f}")
    print("  AURC: " + ", ".join(f"{k_} {v:.4f}" for k_, v in t["aurc"].items()))
    e = t["errors_fusion_at_coverage_of_P2"]
    print(f"  at the coverage of P2 ({e['coverage']:.1%}): fusion {e['errors']} errors, P2 {e['errors_P2']}")
    if "heldout_test_v1" in s:
        o = s["heldout_test_v1"]
        print(f"  outside test v1 ({o['n']} images): CNN errors {o['errors_cnn']}, fusion {o['errors_fusion']}")
    print(f"written to {dst}")


if __name__ == "__main__":
    main()
