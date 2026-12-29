#!/usr/bin/env python3
"""Plots of a run of the extended AGRIFOLD classifier (PNG, matplotlib).

- training_curves.png (in the run folder): val loss, accuracy and macro-F1/balanced accuracy per epoch, in three
  separate panels (different scales, never two y axes on the same plot). The dashed line marks the epoch of the
  chosen checkpoint. train_central.py rewrites it at every epoch: opening it during training shows how it goes.
- eval_<split>/confusion.png: confusion matrix normalised by row (the diagonal is the recall), with the counts.
- eval_<split>/per_class.png: recall and precision per class with the 95% Wilson interval.
- clients_curves.png (federated runs): one panel per client with the local train loss and that of the global model
  on the client's val set, round by round. train_federated.py rewrites it at every round.
- eval_<split>/per_client.png (federated runs) or per_source.png (centralised): accuracy per client or source, with
  the 95% Wilson interval and the overall accuracy.
- eval_test/gradcam.png: test images with the Grad-CAM of the predicted class (made by evaluate.py, needs the model).

Command-line use (from the repository root), without GPU, regenerates the plots from the CSVs of a finished run:
    python3 training/plots.py training/runs/<run>
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Reference palette (light surface): at most two series per plot, always in the same order
# (slot 1 = train or recall, slot 2 = val or precision). Text uses the text colours, never those of the series.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834"]
BLUES = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("blue", BLUES)
# Grad-CAM: a single colour (orange) over the photo, transparent up to 35% of the map and opaque at the maximum,
# so only the regions that really matter are visible
CAM = LinearSegmentedColormap.from_list("cam", [(0.0, (0.92, 0.41, 0.20, 0.0)), (0.35, (0.92, 0.41, 0.20, 0.0)),
                                               (1.0, (0.92, 0.41, 0.20, 0.8))])


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _figure(w, h, ncols=1):
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax in axes:
        _style(ax)
    return fig, axes


def _save(fig, path):
    fig.savefig(path + ".tmp.png", dpi=130, facecolor=SURFACE, bbox_inches="tight")
    os.replace(path + ".tmp.png", path)  # whoever keeps the image open never reads a half-written file
    plt.close(fig)


def _end_label(ax, x, y, text, color_dot, dy=0):
    ax.plot([x], [y], "o", ms=5, color=color_dot, zorder=4)
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8.5, color=TEXT_2)


def plot_history(history, path, best_epoch=None, monitor="loss", title=None, xlabel="epoch"):
    """history: DataFrame of history.csv (for federated runs the epoch column is the round, xlabel="round")."""
    h = history
    fig, axes = _figure(13, 3.6, ncols=3)
    panels = [
        ("Loss (weighted cross-entropy)", [("train", "train_loss"), ("val", "val_loss")]),
        ("Accuracy", [("train", "train_acc"), ("val", "val_acc")]),
        ("Validation: balanced classes", [("macro-F1", "val_macro_f1"), ("balanced acc.", "val_bal_acc")]),
    ]
    for ax, (name, series) in zip(axes, panels):
        ends = [h[col].iloc[-1] for _, col in series]
        span = max(h[[c for _, c in series]].max().max(), 1.0 if name != panels[0][0] else 0) or 1.0
        # end labels moved apart by 7 pt when the two values are too close
        close = abs(ends[0] - ends[1]) < 0.07 * span
        upper = 0 if ends[0] >= ends[1] else 1
        for k, ((label, col), color) in enumerate(zip(series, SERIES)):
            ax.plot(h.epoch, h[col], color=color, linewidth=2, label=label)
            dy = 0 if not close else (7 if k == upper else -7)
            _end_label(ax, h.epoch.iloc[-1], ends[k], f"{label} {ends[k]:.2f}", color, dy)
        if best_epoch:
            ax.axvline(best_epoch, color=MUTED, linewidth=1, linestyle="--", zorder=1)
        ax.set_title(name, fontsize=10.5, color=TEXT, loc="left")
        ax.set_xlabel(xlabel, fontsize=9, color=TEXT_2)
        ax.set_xlim(0.5, max(h.epoch.max() * 1.18, h.epoch.max() + 2))
        if name != panels[0][0]:
            ax.set_ylim(0, 1.02)
        ax.legend(loc="lower left" if name != panels[0][0] else "upper right", frameon=False, fontsize=8.5,
                  labelcolor=TEXT_2)
    if best_epoch:
        # bottom left of the line: the loss curves go down, that area stays free
        axes[0].annotate(f"checkpoint: {xlabel} {best_epoch}\n(val {monitor})", (best_epoch, 0.03),
                         xycoords=("data", "axes fraction"), xytext=(-5, 0), textcoords="offset points",
                         fontsize=8, color=MUTED, ha="right", va="bottom")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    _save(fig, path)


def plot_confusion(conf, path, title=None):
    """conf: DataFrame of confusion.csv (rows actual_*, columns pred_*)."""
    counts = conf.to_numpy()
    classes = [c.replace("actual_", "") for c in conf.index]
    rows = counts.sum(1, keepdims=True)
    frac = np.divide(counts, rows, out=np.zeros_like(counts, dtype=float), where=rows > 0)
    fig, (ax,) = _figure(7.2, 6.2)
    ax.grid(False)
    im = ax.imshow(frac, cmap=SEQ, vmin=0, vmax=1)
    # 2 px of surface between the cells
    ax.set_xticks(np.arange(-0.5, len(classes)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(classes)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if counts[i, j] == 0:
                continue
            ink = SURFACE if frac[i, j] > 0.55 else TEXT
            ax.text(j, i, f"{counts[i, j]}\n{frac[i, j]:.0%}", ha="center", va="center", fontsize=8, color=ink)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([f"{c}  (n={int(n)})" for c, n in zip(classes, rows.ravel())])
    ax.set_xlabel("predicted class", fontsize=9, color=TEXT_2)
    ax.set_ylabel("true class", fontsize=9, color=TEXT_2)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    cb.set_label("share of the row", fontsize=8.5, color=TEXT_2)
    ax.set_title(title or "Confusion matrix (by row = recall)", fontsize=11, color=TEXT, loc="left")
    fig.tight_layout()
    _save(fig, path)


def plot_per_class(per_class, path, title=None):
    """per_class: DataFrame of per_class.csv. Dot = estimate, bar = 95% Wilson interval."""
    d = per_class.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))
    fig, (ax,) = _figure(7.5, 0.55 * len(d) + 1.4)
    for k, (metric, color) in enumerate(zip(("recall", "precision"), SERIES)):
        off = 0.14 if k == 0 else -0.14
        lo, hi = d[f"{metric}_lo"], d[f"{metric}_hi"]
        ok = lo.notna()
        ax.hlines(y[ok] + off, lo[ok], hi[ok], color=color, linewidth=2, alpha=0.45)
        ax.plot(d[metric][ok], y[ok] + off, "o", ms=8, color=color, markeredgecolor=SURFACE, markeredgewidth=2,
                label=metric, zorder=3)
        if metric == "precision":
            for yy in y[~ok]:
                ax.annotate("precision: never predicted", (0, yy + off), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c}  (n={n})" for c, n in zip(d.class_name, d.n_test)])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("estimate and 95% interval", fontsize=9, color=TEXT_2)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9, labelcolor=TEXT_2)
    ax.set_title(title or "Recall and precision per class", fontsize=11, color=TEXT, loc="left", pad=22)
    fig.tight_layout()
    _save(fig, path)


def plot_gradcam(images, cams, titles, correct, path, ncols=4, title=None):
    """images: lists of HxWx3 uint8 arrays already square (None = empty cell); cams: HxW maps in [0,1]."""
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.4 * nrows), facecolor=SURFACE)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, img, cam, t, ok in zip(axes, images, cams, titles, correct):
        if img is None:
            continue
        cam = (cam - cam.min()) / max(cam.max() - cam.min(), 1e-8)
        ax.imshow(img)
        ax.imshow(cam, cmap=CAM, vmin=0, vmax=1)
        ax.set_title(("✓ " if ok else "✗ ") + t, fontsize=8.5, color=TEXT if ok else TEXT_2, loc="left")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))  # space for the overall title
    _save(fig, path)


def _wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def plot_clients(ch, path, best_round=None, title=None):
    """One panel per client (federated runs): loss of the local training and loss of the global model on the
    client's val set, round by round. Same y scale in all panels, to compare the clients with each other.
    ch: DataFrame of clients_history.csv (without the val columns, only the train loss is plotted)."""
    clients = ch.drop_duplicates("client_id").sort_values("client_id")
    k = len(clients)
    ncols = 3 if k > 4 else k
    nrows = int(np.ceil(k / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 2.8 * nrows), sharex=True, sharey=True,
                             facecolor=SURFACE, squeeze=False)
    has_val = "val_loss" in ch.columns and ch.val_loss.notna().any()
    cols = ["train_loss"] + (["val_loss"] if has_val else [])
    ymax = float(np.nanpercentile(ch[cols].to_numpy(dtype=float), 99.5)) * 1.08
    for ax, c in zip(axes.flat, clients.itertuples()):
        _style(ax)
        g = ch[ch.client_id == c.client_id].sort_values("round")
        ax.plot(g["round"], g.train_loss, color=SERIES[0], linewidth=2, label="train (local, on the client's data)")
        sub = f"train {c.n_train}"
        if has_val and g.val_loss.notna().any():
            ax.plot(g["round"], g.val_loss, color=SERIES[1], linewidth=2, label="val (global model)")
            ref = g[g["round"] == best_round] if best_round in set(g["round"]) else g.tail(1)
            sub += f" · val {int(ref.n_val.iloc[0])} · acc val {ref.val_acc.iloc[0]:.2f}"
            sub += f" (round {int(ref['round'].iloc[0])})"
        elif has_val:
            sub += " · no val images"
        if best_round:
            ax.axvline(best_round, color=MUTED, linewidth=1, linestyle="--", zorder=1)
        ax.set_title(f"{c.client}\n{sub}", fontsize=9.5, color=TEXT, loc="left")
    from matplotlib.ticker import MaxNLocator

    for ax in axes.flat[k:]:
        ax.set_visible(False)
    for j in range(ncols):
        # last visible panel of each column: the round numbers go there
        last = axes[min(nrows - 1, (k - 1 - j) // ncols), j] if j < k else None
        if last is not None:
            last.xaxis.set_tick_params(labelbottom=True)
            last.set_xlabel("round", fontsize=9, color=TEXT_2)
    axes[0, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes[:, 0]:
        ax.set_ylabel("loss", fontsize=9, color=TEXT_2)
    axes[0, 0].set_ylim(0, ymax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    note = "dashed = checkpoint round" if best_round else ""
    fig.legend(handles, labels, loc="upper right", ncol=len(handles), frameon=False, fontsize=9, labelcolor=TEXT_2)
    fig.suptitle((title + " - " if title else "") + "loss per client", x=0.01, ha="left", fontsize=12, color=TEXT)
    if note:
        fig.text(0.01, -0.01, note, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, path)


def plot_per_client(groups, correct, path, all_groups=None, label="client", title=None):
    """Accuracy per client (or per source) with 95% Wilson interval; the dashed line is the overall accuracy,
    i.e. the mean of the bars weighted by number of images (the "weighted average" of AGRIFOLD)."""
    df = pd.DataFrame({"g": np.asarray(groups), "ok": np.asarray(correct, dtype=bool)})
    agg = df.groupby("g").ok.agg(["sum", "count"]).sort_index(ascending=False)
    fig, axes = _figure(7.5, 0.42 * len(agg) + 1.4)
    ax = axes[0]
    y = np.arange(len(agg))
    acc = agg["sum"] / agg["count"]
    ci = np.array([_wilson(k, n) for k, n in zip(agg["sum"], agg["count"])])
    ax.barh(y, acc, height=0.55, color=SERIES[0], zorder=2)
    ax.errorbar(acc, y, xerr=np.clip([acc - ci[:, 0], ci[:, 1] - acc], 0, None), fmt="none", ecolor=TEXT_2, elinewidth=1.2, capsize=3,
                zorder=3)
    for yi, (k, n, hi) in enumerate(zip(agg["sum"], agg["count"], ci[:, 1])):
        ax.annotate(f"{k}/{n}", (hi, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5,
                    color=TEXT_2)
    tot = df.ok.mean()
    ax.axvline(tot, color=MUTED, linewidth=1, linestyle="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(agg.index, fontsize=9, color=TEXT)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(f"accuracy (bar: 95% interval; dashed: overall {tot:.2f})", fontsize=9, color=TEXT_2)
    ax.grid(False, axis="y")
    missing = sorted(set(all_groups or []) - set(agg.index))
    if missing:
        fig.text(0.01, -0.02, f"no images in this split: {', '.join(missing)}", fontsize=8, color=MUTED)
    if title:
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left")
    fig.tight_layout()
    _save(fig, path)


def plot_run(run_dir):
    """Regenerates the plots that do not need the model, from the CSVs of the run."""
    cfg = {}
    if os.path.exists(os.path.join(run_dir, "config.json")):
        with open(os.path.join(run_dir, "config.json")) as f:
            cfg = json.load(f)
    name = os.path.basename(os.path.normpath(run_dir))
    hist_path = os.path.join(run_dir, "history.csv")
    written = []
    if os.path.exists(hist_path):
        h = pd.read_csv(hist_path)
        monitor = cfg.get("monitor", "macro_f1")
        best = int(h.loc[h.val_loss.idxmin(), "epoch"] if monitor == "loss" else
                   h.loc[h.sort_values(["val_macro_f1", "val_loss"], ascending=[False, True]).index[0], "epoch"])
        plot_history(h, os.path.join(run_dir, "training_curves.png"), best, monitor, title=name,
                     xlabel="round" if cfg.get("fl") else "epoch")
        written.append("training_curves.png")
    ch_path = os.path.join(run_dir, "clients_history.csv")
    if os.path.exists(ch_path):
        plot_clients(pd.read_csv(ch_path), os.path.join(run_dir, "clients_curves.png"),
                     best if os.path.exists(hist_path) else None, name)
        written.append("clients_curves.png")
    used_path = os.path.join(run_dir, "data_used.csv")
    used = pd.read_csv(used_path, dtype=str) if os.path.exists(used_path) else None
    for split in ("val", "test"):
        d = os.path.join(run_dir, f"eval_{split}")
        if used is not None and os.path.exists(os.path.join(d, "predictions.csv")):
            # federated runs: federated client (fl_client, after --merge); centralised runs: source
            col, what = ("fl_client", "client") if "fl_client" in used.columns else ("client", "source")
            pred = pd.read_csv(os.path.join(d, "predictions.csv"), dtype={"sha256": str})
            groups = pred.sha256.map(dict(zip(used.sha256, used[col])))
            fname = f"per_{what}.png"
            plot_per_client(groups, pred.correct, os.path.join(d, fname),
                            sorted(used.loc[used.split == "train", col].unique()), what,
                            f"{name} - {split}: accuracy per {what}")
            written.append(f"eval_{split}/{fname}")
        if os.path.exists(os.path.join(d, "confusion.csv")):
            plot_confusion(pd.read_csv(os.path.join(d, "confusion.csv"), index_col=0), os.path.join(d, "confusion.png"),
                           f"{name} - {split}: confusion matrix (by row = recall)")
            written.append(f"eval_{split}/confusion.png")
        if os.path.exists(os.path.join(d, "per_class.csv")):
            pc = pd.read_csv(os.path.join(d, "per_class.csv"))
            if "recall_lo" in pc.columns:
                plot_per_class(pc, os.path.join(d, "per_class.png"), f"{name} - {split}: recall and precision per class")
                written.append(f"eval_{split}/per_class.png")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    a = ap.parse_args(argv)
    for w in plot_run(a.run_dir):
        print(os.path.join(a.run_dir, w))


if __name__ == "__main__":
    main()
