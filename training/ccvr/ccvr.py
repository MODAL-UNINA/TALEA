"""CCVR: classifier recalibration with virtual features.

Luo et al., "No Fear of Heterogeneity: Classifier Calibration for Federated
Learning with Non-IID Data", NeurIPS 2021.

It is applied to an already trained federated model (best.pt), without new rounds:
  1. each client passes its train images through the global model and computes,
     for each class, the number of images, the mean and the covariance of the
     features that enter the last linear layer;
  2. the server aggregates these statistics (exact formula, eq. 3-4 of the paper);
  3. the server samples the same number of virtual features for each class
     from N(mean, covariance) and retrains only the last linear layer.

The backbone does not change. The original best.pt is not touched: the
recalibrated head is saved separately (head_<config>_r<repetition>.pt).

What leaves the client: n, mean and covariance per class (d x d). This must be declared.

The configuration (covariance type, lambda) is chosen on val. The test results are
written but must not be used for the choice.

The parts that depend on the training code are in the adapter module
(default: adapter.py in the same folder).

Usage, from the repository root:
    python training/ccvr/ccvr.py --runs 132 134 159 --out training/ccvr_exited/dinov2
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

# "none" is the original model.
# cov: "full" = full covariance, "diag" = variances only,
#      "shrink" = (1 - lam) * full + lam * diagonal.
CONFIG_DEFAULT = [
    {"name": "none"},
    {"name": "diag", "cov": "diag"},
    {"name": "shrink0.5", "cov": "shrink", "lam": 0.5},
    {"name": "shrink0.9", "cov": "shrink", "lam": 0.9},
    {"name": "full", "cov": "full"},
]


# --------------------------------------------------------------------------
# Feature
# --------------------------------------------------------------------------

def find_head(model: nn.Module, n_classes: int) -> nn.Linear:
    """Last nn.Linear with out_features == n_classes."""
    candidates = [m for m in model.modules()
                 if isinstance(m, nn.Linear) and m.out_features == n_classes]
    if not candidates:
        raise RuntimeError(f"No nn.Linear with {n_classes} outputs.")
    return candidates[-1]


@torch.no_grad()
def extract_feature(model, head, dataset, device, batch_size, workers):
    """Features entering the head, in dataset order.

    Checks that head(features) == logits of the model: if the forward pass did
    anything else after the head, CCVR on that layer would not be valid.
    """
    captured = []
    hook = head.register_forward_pre_hook(
        lambda _m, inp: captured.append(inp[0].detach().float().cpu()))
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    feat, logit = [], []
    try:
        for x, _ in loader:
            captured.clear()
            out = model(x.to(device))
            if len(captured) != 1:
                raise RuntimeError(f"The head was called {len(captured)} times in one forward pass.")
            feat.append(captured[0].flatten(1))
            logit.append(out.detach().float().cpu())
    finally:
        hook.remove()
    feat, logit = torch.cat(feat), torch.cat(logit)
    recomputed = feat @ head.weight.detach().float().cpu().T
    if head.bias is not None:
        recomputed += head.bias.detach().float().cpu()
    gap = (recomputed - logit).abs().max().item()
    if gap > 1e-3 * max(1.0, logit.abs().max().item()):
        raise RuntimeError(f"head(features) differs from the logits of the model (difference {gap:.3g}).")
    return feat


# --------------------------------------------------------------------------
# Statistics per client and aggregation on the server
# --------------------------------------------------------------------------

def statistics_client(feat: torch.Tensor, y: np.ndarray, n_classes: int):
    """What a client sends to the server: {class: (n, mean, covariance)}."""
    stat = {}
    f = feat.double()
    d = f.shape[1]
    for c in range(n_classes):
        fc = f[torch.from_numpy(y == c)]
        n = fc.shape[0]
        if n == 0:
            continue
        mu = fc.mean(0)
        cov = torch.cov(fc.T).reshape(d, d) if n > 1 else torch.zeros(d, d, dtype=f.dtype)
        stat[c] = (n, mu, cov)
    return stat


def aggregate(stat_client: list[dict], n_classes: int):
    """Global mean and covariance per class (eq. 3-4 of the paper, exact)."""
    glob = {}
    for c in range(n_classes):
        parts = [s[c] for s in stat_client if c in s]
        if not parts:
            continue
        N = sum(n for n, _, _ in parts)
        mu = sum(n * m for n, m, _ in parts) / N
        if N < 2:
            glob[c] = (N, mu, torch.zeros_like(parts[0][2]))
            continue
        cov = sum((n - 1) / (N - 1) * S for n, _, S in parts)
        cov = cov + sum(n / (N - 1) * torch.outer(m, m) for n, m, _ in parts)
        cov = cov - N / (N - 1) * torch.outer(mu, mu)
        glob[c] = (N, mu, (cov + cov.T) / 2)
    return glob


def prepare_covariance(cov: torch.Tensor, mode: str, lam: float) -> torch.Tensor:
    if mode == "full":
        return cov
    diag = torch.diag(torch.diagonal(cov))
    if mode == "diag":
        return diag
    if mode == "shrink":
        return (1 - lam) * cov + lam * diag
    raise ValueError(mode)


def draw(glob, n_classes, m_per_class, mode, lam, gen):
    """m_per_class virtual features for each class present in train."""
    xs, ys = [], []
    for c in range(n_classes):
        if c not in glob:
            continue
        _, mu, cov = glob[c]
        cov = prepare_covariance(cov, mode, lam)
        # Square root via eigenvalues: works even if cov is singular (n < d).
        val, vec = torch.linalg.eigh(cov)
        root = vec * val.clamp(min=0).sqrt()
        z = torch.randn(m_per_class, mu.shape[0], generator=gen, dtype=torch.float64)
        xs.append((mu + z @ root.T).float())
        ys.append(torch.full((m_per_class,), c, dtype=torch.long))
    return torch.cat(xs), torch.cat(ys)


# --------------------------------------------------------------------------
# Retraining of the head
# --------------------------------------------------------------------------

def retrain(W0, b0, xv, yv, mask_class, epochs, lr, batch, gen):
    """Adam on the head only, starting from the weights of the global model.

    Adam instead of SGD: the step does not depend on the scale of the features (with
    DINOv2 the norm is high and SGD with a fixed lr can diverge) and the head
    can correct even a strong bias against the rare classes.

    mask_class[c]: classes allowed for a virtual feature of class c
    (host constraint, as in local training). None = no constraint.
    """
    W = nn.Parameter(W0.clone())
    b = nn.Parameter(b0.clone())
    opt = torch.optim.Adam([W, b], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    m = None if mask_class is None else torch.from_numpy(mask_class)
    for _ in range(epochs):
        perm = torch.randperm(len(yv), generator=gen)
        for i in range(0, len(yv), batch):
            j = perm[i:i + batch]
            out = xv[j] @ W.T + b
            if m is not None:
                out = out.masked_fill(~m[yv[j]], float("-inf"))
            loss = F.cross_entropy(out, yv[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return W.detach(), b.detach()


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def logit_head(feat, W, b, mask):
    out = feat @ W.T + b
    if mask is None:
        return out
    return out.masked_fill(~torch.from_numpy(mask), float("-inf"))


def metrics(logit, y, classes, regex_healthy, weights=None):
    """Logits already masked by host. Means over the classes present in the split.

    loss: cross-entropy weighted with the class weights of training (like the val
    loss of training); loss_np: unweighted.
    """
    pred = logit.argmax(1).numpy()
    yt = torch.from_numpy(y)
    loss_np = F.cross_entropy(logit, yt).item()
    loss = (F.cross_entropy(logit, yt, weight=torch.tensor(weights, dtype=torch.float32)).item()
            if weights is not None else loss_np)
    recall, f1 = {}, []
    for c in sorted(set(y.tolist())):
        actual = y == c
        tp = int((pred[actual] == c).sum())
        fp = int(((pred == c) & ~actual).sum())
        r = tp / actual.sum()
        p = tp / (tp + fp) if tp + fp else 0.0
        recall[classes[c]] = r
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    healthy = np.array([bool(re.search(regex_healthy, classes[c], re.I)) for c in y])
    return {
        "loss": loss,
        "loss_np": loss_np,
        "acc": float((pred == y).mean()),
        "bacc": float(np.mean(list(recall.values()))),
        "macro_f1": float(np.mean(f1)),
        "healthy_wrong": int((pred[healthy] != y[healthy]).sum()),
        "recall": recall,
    }, pred


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------

def process_run(run, args, ad, configs, device):
    out_dir = Path(args.out) / f"run_{run}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "feature.pt"

    model, classes, info = ad.load_model(run, args, device)
    C = len(classes)
    df = ad.table(args, classes, info).reset_index(drop=True)
    df["y"] = df["class_name"].map({c: i for i, c in enumerate(classes)})
    if df["y"].isna().any():
        unknown = sorted(df.loc[df["y"].isna(), "class_name"].unique())
        raise RuntimeError(f"Classes in the table but not in the model: {unknown}")
    df["y"] = df["y"].astype(int)
    head = ad.head(model, C) if hasattr(ad, "head") else find_head(model, C)

    if cache.exists() and not args.recompute:
        feat = torch.load(cache)["feat"]
        if len(feat) != len(df):
            raise RuntimeError("Feature cache not aligned: use --recompute")
    else:
        feat = torch.zeros(len(df), head.in_features)
        for split in ("train", "val", "test"):
            sel = np.flatnonzero((df["split"] == split).to_numpy())
            if len(sel) == 0:
                continue
            ds = ad.dataset(df.iloc[sel], args, info, split)
            feat[sel] = extract_feature(model, head, ds, device, args.batch, args.workers)
            print(f"  features {split}: {len(sel)} images", flush=True)
        torch.save({"feat": feat}, cache)

    W0 = head.weight.detach().float().cpu()
    b0 = head.bias.detach().float().cpu() if head.bias is not None else torch.zeros(C)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tr = (df["split"] == "train").to_numpy()
    va = (df["split"] == "val").to_numpy()
    te = (df["split"] == "test").to_numpy()
    if "test_v1" in df.columns:
        te = te & df["test_v1"].astype(bool).to_numpy()

    # Host constraint: images x classes matrix. For the virtual features of
    # class c, the classes possible for the hosts in which c appears are allowed.
    M = None if args.without_host or not hasattr(ad, "mask_host") else ad.mask_host(df, classes, info)
    per_class = None
    if M is not None:
        per_class = np.ones((C, C), dtype=bool)
        for c in range(C):
            rows = M[tr & (df["y"].to_numpy() == c)]
            if len(rows):
                per_class[c] = rows.any(0)
    weights = ad.weights_class(df[tr], classes, info) if hasattr(ad, "weights_class") else None

    # Client side: statistics on the train set of each client.
    stat, counts = [], []
    for client, sub in df[tr].groupby("client"):
        s = statistics_client(feat[sub.index.to_numpy()], sub["y"].to_numpy(), C)
        stat.append(s)
        counts.append({"client": client, **{classes[c]: s[c][0] for c in s}})
    pd.DataFrame(counts).fillna(0).to_csv(out_dir / "images_per_client.csv", index=False)

    # Server side.
    glob = aggregate(stat, C)

    # Check: the aggregation must match the statistics on the whole train set.
    single = statistics_client(feat[tr], df.loc[tr, "y"].to_numpy(), C)
    for c in glob:
        assert glob[c][0] == single[c][0]
        assert torch.allclose(glob[c][1], single[c][1], atol=1e-6)
        assert torch.allclose(glob[c][2], single[c][2], atol=1e-6 * (1 + single[c][2].abs().max().item()))

    rows, per_class_rows = [], []
    for cfg in configs:
        for rip in range(args.repetitions if cfg["name"] != "none" else 1):
            if cfg["name"] == "none":
                W, b = W0, b0
            else:
                gen = torch.Generator().manual_seed(args.seed + rip)
                xv, yv = draw(glob, C, args.virtual, cfg["cov"], cfg.get("lam", 0.0), gen)
                W, b = retrain(W0, b0, xv, yv, per_class, args.epochs, args.lr, 512, gen)
                torch.save({"weight": W, "bias": b, "classes": classes, "config": cfg,
                            "repetition": rip, "run": run}, out_dir / f"head_{cfg['name']}_r{rip}.pt")
            for name_split, sel in (("val", va), ("test", te)):
                lg = logit_head(feat[sel], W, b, None if M is None else M[sel])
                m, pred = metrics(lg, df.loc[sel, "y"].to_numpy(), classes, args.regex_healthy, weights)
                if cfg["name"] == "none" and hasattr(ad, "check"):
                    ad.check(df[sel], pred, classes, info, name_split)
                rows.append({"run": run, "config": cfg["name"], "repetition": rip,
                              "split": name_split, "n": int(sel.sum()),
                              **{k: v for k, v in m.items() if k != "recall"}})
                for cl, r in m["recall"].items():
                    per_class_rows.append({"run": run, "config": cfg["name"], "repetition": rip,
                                             "split": name_split, "class_name": cl, "recall": r})
    pd.DataFrame(rows).to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(out_dir / "recall_per_class.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(per_class_rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--adapter", default="adapter")
    p.add_argument("--virtual", type=int, default=2000, help="virtual features per class")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.01, help="Adam lr for the head")
    p.add_argument("--repetitions", type=int, default=3,
                   help="different samplings per configuration (variance of CCVR itself)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", nargs="*", default=None,
                   help="subset of: " + " ".join(c["name"] for c in CONFIG_DEFAULT))
    p.add_argument("--without-host", action="store_true", help="do not apply the host constraint")
    p.add_argument("--regex-healthy", default=r"san|health")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--recompute", action="store_true", help="ignore the feature cache")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    pre, _ = p.parse_known_args(argv)
    ad = importlib.import_module(pre.adapter)
    if hasattr(ad, "add_arguments"):
        ad.add_arguments(p)
    args = p.parse_args(argv)

    configs = CONFIG_DEFAULT if not args.config else [c for c in CONFIG_DEFAULT if c["name"] in args.config]
    device = torch.device(args.device)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "arguments.json").write_text(json.dumps(vars(args), indent=2, default=str))

    all_images, all_cl = [], []
    for run in args.runs:
        print(f"== run {run}", flush=True)
        m, mc = process_run(run, args, ad, configs, device)
        all_images.append(m)
        all_cl.append(mc)
    m = pd.concat(all_images)
    mc = pd.concat(all_cl)
    m.to_csv(Path(args.out) / "metrics_all.csv", index=False)
    mc.to_csv(Path(args.out) / "recall_per_class_all.csv", index=False)

    # Summary: first mean over the repetitions of each run, then mean +- std across runs.
    num = ["loss", "loss_np", "acc", "bacc", "macro_f1", "healthy_wrong"]
    per_run = m.groupby(["config", "split", "run"])[num].mean()
    summ = per_run.groupby(["config", "split"]).agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ["config"] = pd.Categorical(summ["config"], [c["name"] for c in configs], ordered=True)
    summ = summ.sort_values(["split", "config"])
    summ.to_csv(Path(args.out) / "summary.csv", index=False)

    rc = (mc.groupby(["config", "split", "class_name", "run"])["recall"].mean()
            .groupby(["config", "split", "class_name"]).mean().unstack("class_name"))
    rc.to_csv(Path(args.out) / "summary_recall_per_class.csv")

    for split in ("val", "test"):
        print(f"\n--- {split} (mean +- std across runs) ---")
        for _, x in summ[summ["split"] == split].iterrows():
            sd = 0.0 if math.isnan(x["bacc_std"]) else x["bacc_std"]
            print(f"{x['config']:>10}  loss {x['loss_mean']:.3f}  acc {x['acc_mean']:.3f}  "
                  f"bacc {x['bacc_mean']:.3f} +- {sd:.3f}  F1 {x['macro_f1_mean']:.3f}  "
                  f"healthy misclassified {x['healthy_wrong_mean']:.1f}")
    print("\nRecall per class:")
    print(rc.round(2).to_string())
    print("\nThe configuration is chosen on val; the test is only the final measurement.")


if __name__ == "__main__":
    main()
