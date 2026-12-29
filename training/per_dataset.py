#!/usr/bin/env python3
"""Accuracy and loss per source data set (client column of the manifests) on val + test together.

Val and test alone have too few images for some sources (applescabfds and roboflow_kiwi are not in the test set),
so here they are summed: they are images never seen in training anyway. It works both for centralised and for
federated runs (the grouping is always by source, not by federated client).

Writes into the folder of the first run:
- per_dataset.png: on the left the accuracy per source (bar = 95% Wilson interval, k/n on the right; the orange
  dots are the other runs passed with --others, e.g. the other seeds), on the right the mean loss (cross-entropy)
  per source. Sources sorted from the worst (at the top). Sources with fewer than 5 images are in grey: they
  cannot be judged.
- per_dataset.csv: n, correct, accuracy, interval, mean loss and the most frequent errors (true->predicted).

Usage (from the repository root):
    python3 training/per_dataset.py training/runs/<run> --others training/runs/<run_seed1> training/runs/<run_seed2>
"""

import argparse
import os

import numpy as np
import pandas as pd

from plots import MUTED, SERIES, TEXT, TEXT_2, GRID, _figure, _save, _wilson

MIN_N = 5


def load(run_dir):
    frames = []
    for split in ("val", "test"):
        path = os.path.join(run_dir, f"eval_{split}", "predictions.csv")
        if os.path.exists(path):
            frames.append(pd.read_csv(path).assign(split=split))
    if not frames:
        raise FileNotFoundError(f"{run_dir}: eval_val/predictions.csv and eval_test/predictions.csv are missing")
    p = pd.concat(frames, ignore_index=True)
    prob_cols = [c for c in p.columns if c.startswith("p_")]
    classes = [c[2:] for c in prob_cols]
    probs = p[prob_cols].to_numpy(dtype=float)
    y = p.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
    p["nll"] = -np.log(np.clip(probs[np.arange(len(p)), y], 1e-7, 1.0))
    return p


def per_dataset(p):
    g = p.groupby("client")
    out = g.agg(n=("correct", "size"), correct=("correct", "sum"), loss=("nll", "mean"))
    out["accuracy"] = out.correct / out.n
    ci = np.array([_wilson(k, n) for k, n in zip(out.correct, out.n)])
    out["acc_lo"], out["acc_hi"] = ci[:, 0], ci[:, 1]
    err = p[~p.correct.astype(bool)]
    out["errors"] = (err.groupby("client")
                        .apply(lambda e: "; ".join(f"{a}->{b} x{k}" for (a, b), k in
                                                   e.groupby(["label", "pred"]).size().sort_values(ascending=False).items()))
                        .reindex(out.index).fillna(""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--others", nargs="*", default=[], help="other runs (e.g. other seeds) to show as dots")
    a = ap.parse_args(argv)

    main_df = per_dataset(load(a.run))
    others = {os.path.basename(os.path.normpath(r)): per_dataset(load(r)) for r in a.others}

    small = main_df.n < MIN_N
    # barh draws from the bottom: the too-small sources at the bottom, above them the others with the worst at the top
    order = pd.concat([main_df[small].sort_values("n", ascending=False),
                       main_df[~small].sort_values("accuracy", ascending=False)])
    name = os.path.basename(os.path.normpath(a.run))

    fig, (ax, axl) = _figure(11, 0.48 * len(order) + 1.9, ncols=2)
    fig.set_figwidth(11)
    y = np.arange(len(order))
    colors = [MUTED if n < MIN_N else SERIES[0] for n in order.n]
    ax.barh(y, order.accuracy, height=0.55, color=colors, zorder=2, label=name)
    lo = np.clip(order.accuracy - order.acc_lo, 0, None)
    hi = np.clip(order.acc_hi - order.accuracy, 0, None)
    ax.errorbar(order.accuracy, y, xerr=[lo, hi], fmt="none", ecolor=TEXT_2, elinewidth=1.2, capsize=3, zorder=3)
    for yi, r in enumerate(order.itertuples()):
        ax.annotate(f"{int(r.correct)}/{int(r.n)}", (r.acc_hi, yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT_2)
    for k, (oname, o) in enumerate(others.items()):
        o = o.reindex(order.index)
        ax.plot(o.accuracy, y + (k - (len(others) - 1) / 2) * 0.18, "o", ms=6, mfc="none", mec=SERIES[1], mew=1.6,
                zorder=4, label="other seeds" if k == 0 else None)
    tot = main_df.correct.sum() / main_df.n.sum()
    ax.axvline(tot, color=MUTED, linewidth=1, linestyle="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c}  (n<{MIN_N})" if n < MIN_N else c for c, n in zip(order.index, order.n)],
                       fontsize=9.5, color=TEXT)
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(f"accuracy on val+test (bar: 95% interval; dashed: overall {tot:.2f})",
                  fontsize=9, color=TEXT_2)
    ax.grid(False, axis="y")
    ax.set_title("accuracy per dataset", fontsize=10.5, color=TEXT, loc="left")

    axl.barh(y, order.loss, height=0.55, color=colors, zorder=2)
    for k, o in enumerate(others.values()):
        o = o.reindex(order.index)
        axl.plot(o.loss, y + (k - (len(others) - 1) / 2) * 0.18, "o", ms=6, mfc="none", mec=SERIES[1], mew=1.6,
                 zorder=4)
    loss_right = pd.concat([order.loss] + [o.loss.reindex(order.index) for o in others.values()], axis=1).max(axis=1)
    for yi, (v, xr) in enumerate(zip(order.loss, loss_right)):
        axl.annotate(f"{v:.2f}", (xr, yi), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5,
                     color=TEXT_2)
    axl.set_yticks(y)
    axl.set_yticklabels([])
    axl.set_xlim(0, min(order[~(order.n < MIN_N)].loss.max() * 1.35, 5) if (~small).any() else None)
    axl.set_xlabel("mean loss (cross-entropy) on val+test: lower is better", fontsize=9, color=TEXT_2)
    axl.grid(False, axis="y")
    axl.set_title("loss per dataset", fontsize=10.5, color=TEXT, loc="left")
    # small sources with off-scale loss: value written next to the edge
    xmax = axl.get_xlim()[1]
    for yi, v in enumerate(order.loss):
        if v > xmax:
            axl.annotate(f"{v:.2f} →", (xmax, yi), xytext=(-4, 0), textcoords="offset points", ha="right",
                         va="center", fontsize=8.5, color=TEXT)

    from matplotlib.patches import Patch

    handles, labels = ax.get_legend_handles_labels()
    handles = [Patch(color=SERIES[0])] + [h for h, l in zip(handles, labels) if l != name]
    labels = [name] + [l for l in labels if l != name]
    fig.legend(handles, labels, loc="upper right", ncol=len(handles), frameon=False, fontsize=9, labelcolor=TEXT_2)
    fig.suptitle(f"{name} - per source data set", x=0.01, ha="left", fontsize=12, color=TEXT)
    if small.any():
        fig.text(0.01, -0.01, f"in grey: fewer than {MIN_N} images in val+test, cannot be judged", fontsize=8,
                 color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, os.path.join(a.run, "per_dataset.png"))

    out = main_df.sort_values("accuracy").copy()
    for oname, o in others.items():
        out[f"accuracy_{oname[:3]}"] = o.accuracy.reindex(out.index)
        out[f"loss_{oname[:3]}"] = o.loss.reindex(out.index)
    out.round(4).to_csv(os.path.join(a.run, "per_dataset.csv"), index_label="dataset")
    print(out[["n", "correct", "accuracy", "loss", "errors"]].round(3).to_string())
    print("written", os.path.join(a.run, "per_dataset.png"))


if __name__ == "__main__":
    main()
