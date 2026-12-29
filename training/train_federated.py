#!/usr/bin/env python3
"""Simulated federated learning of the extended AGRIFOLD classifier, with the AGRIFOLD client and aggregation scheme.

AGRIFOLD scheme (AGRIFOLD paper, ESWA 2025, sec. 4, and Scripts/FL of the public AGRIFOLD repository):
- one client per source data set (AGRIFOLD: 12 data sets -> 12 clients, load.json). Here the `client` column of the
  manifests: 12 sources -> 12 clients, including the very small ones (plantseg_v2 has 4 train images). With --merge
  several sources become a single client (e.g. --merge further_sources=wikimedia_commons,theses_oa,figure_cc_by): the
  number of clients depends on how the data set is grouped;
- all clients take part in every round, synchronously (min_fit_clients = number of clients);
- every round: the server sends the global model, each client runs 5 local epochs with SGD (lr 1e-4, momentum 0.9,
  optimiser re-created at every round as in client.py) and sends back the weights and the number of train images;
- FedAvg aggregation weighted by number of images: W = sum(n_i W_i) / sum(n_i) (eq. 1 of the paper);
- 100 rounds; comparison between FedAvg, FedProx (mu 0.9) and SCAFFOLD (the best in the paper);
- metrics of the global model on the test set of each client and weighted mean (here eval_test/per_group.csv, group
  client: the mean weighted by n is the overall accuracy).

From the best centralised training run: VGG16-ECA at 224 px, RGB input with ImageNet normalisation,
augmentation, host constraint (--host-mask, applied by each client to its own images), cross-entropy weighted
1/sqrt(n), batch 32, mixed precision, split from make_splits.py.

Intended differences from the AGRIFOLD code:
- simulation in a single process: the clients train one after the other on the same GPU, all starting from the
  same global model, so the result is that of a synchronous round with Flower (which only adds the transport of
  the weights). The images of a client enter only its local training;
- class weights from the per-class counts of all clients: the clients share only once how many examples they have
  per class (7 numbers each), not the images;
- validation and test are the common ones from make_splits.py, i.e. the union of the clients' val and test sets: the
  validation loss on the union is the sum of those each client would compute locally (federated evaluation).
  It is used to choose the checkpoint round (best.pt); AGRIFOLD keeps the model after the last round, which stays
  in last.pt. AGRIFOLD instead splits each client 70/30 at random photo by photo and has no validation;
- FedProx with the squared norm (original definition, Li et al. 2020): mu/2 * ||w - w_global||^2.
  AGRIFOLD's client.py sums the non-squared norms tensor by tensor;
- SCAFFOLD with the client control variates initialised to zero (Karimireddy et al. 2020); in AGRIFOLD they
  start as a copy of the weights. Aggregation as in AGRIFOLD (SCAFFOLD_strategy.py): weights and changes of the
  control variates averaged with weight n_i, global step 1.

Extensions for class imbalance across clients, all off by default:
- --agg-weight sqrt|uniform: aggregation weighted by sqrt(n_i) or 1 instead of n_i (also for the SCAFFOLD control
  variates). Deviation from AGRIFOLD: small clients count more.
- --local-loss fedlc: FedLC (Zhang et al., ICML 2022). In local training the logits become z_c - tau * n_ic^(-1/4),
  with n_ic the images of class c in the client; the classes absent from the client leave the local softmax.
- --local-loss fedrs: FedRS (Li & Zhan, KDD 2021). In local training the logits become z_c * a_ic, with
  a_ic = alpha + (1 - alpha) * n_ic / max_c n_ic (a = alpha for the absent classes).
  In both cases the calibration applies only to the local loss: evaluation and predictions use the raw logits.
  The cross-entropy stays weighted as in the other runs (--class-weights), so only the calibration changes.

Server optimiser, off by default:
- --server-momentum beta and --server-lr eta: FedAvgM (Hsu et al. 2019) and, with --strategy scaffold, SCAFFOLD with
  server momentum (Cheng et al., ICLR 2024). The weighted mean of the clients W_avg gives the pseudo-gradient
  D = W - W_avg; the server does m <- beta * m + D and W <- W - eta * m (m starts from zero, only on the trainable
  parameters; any buffers stay the plain mean). With beta 0 and eta 1 (default) W = W_avg. At steady state the step
  is eta / (1 - beta) times that of FedAvg. The SCAFFOLD control variates do not change.

Other aggregation methods, off by default:
- --strategy feddyn: FedDyn (Acar et al., ICLR 2021). Client i minimises L_i(w) - <g_i, w> + alpha/2 ||w - w_glob||^2
  and then updates its state g_i <- g_i - alpha (w_i - w_glob). The server: h <- h - alpha * mean(w_i - w_glob),
  w <- mean(w_i) - h / alpha. Weighted mean as in the aggregation (--agg-weight). Traffic: the model only.
  alpha must be scaled with the lr: what counts is alpha * lr (in the paper 1e-3 or 1e-2, with lr 0.1 and alpha 0.01
  or 0.1).
- --strategy fedacg: FedACG (Kim et al., CVPR 2024). The server sends the anticipated point w + lambda m; the client
  starts from there with the term beta/2 ||w - (w + lambda m)||^2; the server: m <- lambda m + (mean(w_i) - (w + lambda m)),
  w <- w + m (i.e. w = mean of the clients). Traffic: the model only.
- --nova: FedNova (Wang et al., NeurIPS 2020), with fedavg, fedprox or scaffold. Each client counts through the
  normalised update (w - w_i) / a_i, with a_i = [tau_i - rho (1 - rho^tau_i) / (1 - rho)] / (1 - rho) for SGD with
  momentum rho = 0.9 restarted from zero and tau_i steps taken; w <- w - tau_eff * weighted mean, tau_eff = weighted
  mean of a_i. So the clients with more images (more local steps) do not pull the global model just because they
  move more.

Command-line use (from the repository root):
    python3 training/train_federated.py --amp --workers 8 --host-mask --strategy fedavg --name fedavg_7classes_constraint_host
    python3 training/train_federated.py --amp --workers 8 --host-mask --strategy scaffold --name scaffold_7classes_constraint_host
    python3 training/train_federated.py --amp --workers 8 --host-mask --merge plantseg=plantseg,plantseg_v2 \
        --merge further_sources=wikimedia_commons,theses_oa,figure_cc_by --name fedavg_9client                   # 9 clients
    python3 training/train_federated.py --per-class 4 --rounds 2 --local-epochs 1 --no-pretrained --device cpu   # test

Every launch creates training/runs/<NNN>_<arch>_<name> as train_central.py does, with the same files (history.csv
has one row per round, column epoch = round) plus clients.csv (clients and images per class), clients_history.csv
(for every round and client: local train loss and loss/accuracy of the global model on the client's val set),
clients_curves.png (one panel per client, rewritten at every round) and eval_<split>/per_client.png (final accuracy
per client with 95% interval). evaluate.py and plots.py also work on these runs.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import (CLASSES, HOSTS_BY_CLASS, SawDataset, build_transforms, class_weights, host_mask,  # noqa: E402
                  load_records, parse_classes, subsample)
from evaluate import (HAVE_PLOTS, NO_PLOTS_MSG, apply_mask, gradcam_grid, overall, predict, print_summary,  # noqa: E402
                      report, report_excluded)
from model import ARCHS, build_model, count_params  # noqa: E402
from train_central import Tee, grad_scaler, new_run_dir, seed_everything, val_loss  # noqa: E402

if HAVE_PLOTS:
    from plots import plot_clients, plot_history, plot_run

HERE = os.path.dirname(os.path.abspath(__file__))


class LocalEpochsSampler(Sampler):
    """Batches of a client's images for `epochs` local epochs, each in a different random order. A single
    DataLoader per client and round: the workers start once instead of at every epoch."""

    def __init__(self, indices, epochs, batch_size, generator):
        self.indices, self.epochs, self.batch_size, self.generator = list(indices), epochs, batch_size, generator

    def __iter__(self):
        for _ in range(self.epochs):
            perm = torch.randperm(len(self.indices), generator=self.generator).tolist()
            idx = [self.indices[i] for i in perm]
            for s in range(0, len(idx), self.batch_size):
                yield idx[s:s + self.batch_size]

    def __len__(self):
        return self.epochs * math.ceil(len(self.indices) / self.batch_size)


def client_map(sources, merges):
    """source -> client. merges: list of "name=source1,source2,..." (--merge); the sources not listed stay one client
    each."""
    m = {s: s for s in sources}
    for spec in merges:
        name, _, members = spec.partition("=")
        name, members = name.strip(), [x.strip() for x in members.split(",") if x.strip()]
        if not name or not members:
            raise ValueError(f"--merge {spec!r}: name=source1,source2 is required")
        unknown = sorted(set(members) - set(sources))
        if unknown:
            raise ValueError(f"--merge {spec!r}: unknown sources {unknown}; those with train images are {sorted(sources)}")
        twice = [x for x in members if m[x] != x]
        if twice:
            raise ValueError(f"--merge {spec!r}: {twice} already in another group")
        if name in sources and name not in members:
            raise ValueError(f"--merge {spec!r}: {name!r} is already the name of a source that stays on its own")
        for x in members:
            m[x] = name
    return m


def calibrate(out, a, cal):
    """Calibrated logits for the local loss (FedLC/FedRS); cal is the per-class tensor of the client."""
    if cal is None:
        return out
    if a.local_loss == "fedlc":
        return out.float() - cal
    return out.float() * cal  # fedrs


def nova_a(tau, rho=0.9):
    """FedNova: L1 norm of the vector a_i of SGD with momentum rho (restarted from zero) after tau steps; a(1) = 1."""
    return (tau - rho * (1 - rho ** tau) / (1 - rho)) / (1 - rho) if tau > 0 else 0.0


def local_train(model, loader, criterion, a, scaler, device, global_params=None, correction=None, cal=None,
                prox_mu=None, lin=None):
    """Local training of a client. global_params: point of the proximal term (FedProx, FedDyn, FedACG) with
    coefficient prox_mu (default a.mu); correction (c - c_i): SCAFFOLD; lin (g_i): linear term of FedDyn.
    Returns mean loss and accuracy (cross-entropy only) and the number of SGD steps taken."""
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    # AGRIFOLD (client.py, train): SGD re-created at every round, so the momentum restarts from zero
    optimizer = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=a.weight_decay)
    tot_loss, correct, n, steps = 0.0, 0, 0, 0
    for batch in loader:
        x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        mask = batch[2].to(device, non_blocking=True) if len(batch) > 2 else None
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=a.amp):
            out = apply_mask(model(x), mask)
            ce = criterion(calibrate(out, a, cal), y)
        loss = ce
        mu = a.mu if prox_mu is None else prox_mu
        if global_params is not None and mu > 0:
            prox = sum(((p.float() - g) ** 2).sum() for p, g in zip(params, global_params))
            loss = ce + mu / 2 * prox
        if lin is not None:
            loss = loss - sum((p.float() * g).sum() for p, g in zip(params, lin))  # FedDyn: -<g_i, w>
        scale = scaler.get_scale() if a.amp else None
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        # with AMP the step is skipped if the gradients are inf/nan (and the scale drops): no correction
        stepped = not a.amp or scaler.get_scale() >= scale
        if stepped:
            steps += 1
            if correction is not None:
                with torch.no_grad():
                    torch._foreach_add_(params, correction, alpha=-a.lr)
        tot_loss += ce.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return tot_loss / max(n, 1), correct / max(n, 1), steps


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(HERE), help="repository root, with the manifests")
    ap.add_argument("--name", default=None, help="label appended to the run name")
    ap.add_argument("--split-file", default=None,
                    help="CSV sha256,split that replaces the split of the manifests (e.g. a cross-validation "
                         "fold)")
    ap.add_argument("--out", default=None, help="run folder (default training/runs/<NNN>_<arch>_<name>)")
    ap.add_argument("--arch", default="vgg16_eca", choices=ARCHS)
    ap.add_argument("--strategy", default="fedavg", choices=["fedavg", "fedprox", "scaffold", "feddyn", "fedacg"])
    ap.add_argument("--mu", type=float, default=0.9, help="FedProx proximal coefficient (AGRIFOLD: 0.9)")
    ap.add_argument("--dyn-alpha", type=float, default=0.01, help="FedDyn: coefficient alpha (see docstring)")
    ap.add_argument("--acg-lambda", type=float, default=0.85, help="FedACG: server momentum lambda (paper: 0.85)")
    ap.add_argument("--acg-beta", type=float, default=0.001, help="FedACG: coefficient beta of the proximal term")
    ap.add_argument("--nova", action="store_true", help="FedNova: updates normalised by the local steps")
    ap.add_argument("--agg-weight", default="n", choices=["n", "sqrt", "uniform"],
                    help="client weight in the aggregation (AGRIFOLD: n)")
    ap.add_argument("--local-loss", default="ce", choices=["ce", "fedlc", "fedrs"],
                    help="logit calibration in the local loss (see docstring)")
    ap.add_argument("--tau", type=float, default=1.0, help="FedLC: calibration strength")
    ap.add_argument("--alpha", type=float, default=0.5, help="FedRS: factor for the absent classes")
    ap.add_argument("--server-lr", type=float, default=1.0,
                    help="server step on the pseudo-gradient (1 = FedAvg/AGRIFOLD)")
    ap.add_argument("--server-momentum", type=float, default=0.0,
                    help="server momentum, FedAvgM / SCAFFOLD-M (0 = none, as in AGRIFOLD)")
    ap.add_argument("--rounds", type=int, default=100, help="communication rounds (AGRIFOLD: 100)")
    ap.add_argument("--local-epochs", type=int, default=5, help="local epochs per round (AGRIFOLD: 5)")
    ap.add_argument("--client-file", default=None,
                    help="CSV sha256,client that replaces the source -> client assignment (partitions of the "
                         "robustness checks); not used together with --merge")
    ap.add_argument("--clients-per-round", type=int, default=0,
                    help="clients drawn at random at every round (0 = all). Weighted mean over the drawn ones only; for "
                         "SCAFFOLD the server control variate is updated with the factor K/N")
    ap.add_argument("--classes", default=None,
                    help="comma-separated subset of classes (default all). The images of the others stay out of "
                         "training and at the end go to eval_excluded/, as in train_central.py")
    ap.add_argument("--merge", action="append", default=[], metavar="NAME=SOURCE1,SOURCE2",
                    help="merges several sources into a single client (repeatable). Default: one client per source, "
                         "as AGRIFOLD")
    ap.add_argument("--patience", type=int, default=0,
                    help="rounds without improvement of the val loss before stopping (0 = all rounds, as AGRIFOLD)")
    ap.add_argument("--host-mask", action="store_true", help="host constraint, as in train_central.py")
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4, help="AGRIFOLD: SGD 1e-4, momentum 0.9")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--class-weights", default="sqrt", choices=["none", "sqrt", "inv"])
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--cache-size", type=int, default=256, help="side of the images kept in RAM (0 = disk)")
    ap.add_argument("--per-class", type=int, default=0, help="at most N images per split and class (tests)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", help="mixed precision on GPU")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--gradcam-per-class", type=int, default=4)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    seed_everything(a.seed)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    a.amp = a.amp and device.type == "cuda"
    out = new_run_dir(a.arch, a.name, a.out)
    if not isinstance(sys.stdout, Tee):
        log = open(os.path.join(out, "train.log"), "a", buffering=1)
        sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    print(f"federated run ({a.strategy}): {out}  ({time.strftime('%Y-%m-%d %H:%M')})")
    if not HAVE_PLOTS:
        print(NO_PLOTS_MSG)

    classes = parse_classes(a.classes) if a.classes else list(CLASSES)
    df = load_records(a.root, classes, a.split_file)
    excluded = df[df.y < 0].reset_index(drop=True)
    df = df[df.y >= 0].reset_index(drop=True)
    if len(excluded):
        print(f"excluded classes (--classes): {', '.join(sorted(excluded.label.unique()))}, {len(excluded)} images "
              "used only to see what the model says about them at the end (eval_excluded/)")
    # Client = source, as the 12 data sets -> 12 clients of AGRIFOLD, except for the --merge groups. The `client`
    # column stays the source (per-source metrics in per_group.csv); `fl_client` is the federated client.
    sources = sorted(df[df.split == "train"].client.unique())
    # The map uses all sources, including those that have no train images in a fold (--split-file)
    cmap = client_map(sorted(df.client.unique()), a.merge)
    df["fl_client"] = df.client.map(cmap).fillna(df.client)
    if a.client_file:
        if a.merge:
            raise ValueError("--client-file and --merge together: the whole partition must be in the file")
        cf = pd.read_csv(a.client_file, dtype=str, keep_default_na=False)
        if cf.sha256.duplicated().any():
            raise ValueError(f"{a.client_file}: repeated SHA-256")
        new = df.sha256.map(cf.set_index("sha256").client)
        if new.isna().any() or (new == "").any():
            raise ValueError(f"{a.client_file}: client missing for {int(new.isna().sum() + (new == '').sum())} images")
        df["fl_client"] = new
        print(f"--client-file {a.client_file}: {df.fl_client.nunique()} client")
    if a.per_class:
        df = subsample(df, a.per_class, a.seed)
        sources = sorted(df[df.split == "train"].client.unique())
    df[["sha256", "client", "fl_client", "label", "split", "local_path"]].to_csv(os.path.join(out, "data_used.csv"),
                                                                                index=False)
    parts = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    tr = parts["train"]
    names = sorted(tr.fl_client.unique())  # ids in alphabetical order, fixed from one run to another
    clients = [{"id": i, "client": c, "idx": np.flatnonzero(tr.fl_client.to_numpy() == c).tolist()}
               for i, c in enumerate(names)]
    table = (pd.crosstab(tr.fl_client, tr.label).reindex(index=names, columns=classes, fill_value=0)
             .assign(n_train=lambda t: t.sum(axis=1),
                     n_val=parts["val"].fl_client.value_counts().reindex(names, fill_value=0),
                     n_test=parts["test"].fl_client.value_counts().reindex(names, fill_value=0)))
    table.insert(0, "client_id", range(len(names)))
    if a.client_file:
        table.insert(1, "sources", [",".join(sorted(tr.client[tr.fl_client == c].unique())) for c in names])
    else:
        table.insert(1, "sources", [",".join(sorted(f for f in sources if cmap[f] == c)) for c in names])
    table.index.name = "client"
    table.to_csv(os.path.join(out, "clients.csv"))
    print(f"{len(names)} clients (train images per class):")
    print(table.to_string())
    n_total = int(table.n_train.sum())
    for c in clients:
        n_i = len(c["idx"])
        c["w"] = {"n": float(n_i), "sqrt": math.sqrt(n_i), "uniform": 1.0}[a.agg_weight]
        cnt = table.loc[c["client"], classes].to_numpy(dtype=np.float64)
        if a.local_loss == "fedlc":
            off = np.full(len(classes), 1e4)  # class absent from the client: out of the local softmax
            off[cnt > 0] = a.tau * cnt[cnt > 0] ** -0.25
            c["cal"] = off
        elif a.local_loss == "fedrs":
            c["cal"] = a.alpha + (1 - a.alpha) * cnt / cnt.max()
        else:
            c["cal"] = None
    w_total = sum(c["w"] for c in clients)
    k_round = a.clients_per_round if 0 < a.clients_per_round < len(clients) else len(clients)
    if a.agg_weight != "n":
        print("client weight in the aggregation (%): " +
              ", ".join(f"{c['client']} {100 * c['w'] / w_total:.1f}" for c in clients))

    masks = {s: None for s in (*parts, "excluded")}
    if a.host_mask:
        masks = {s: host_mask(p, classes) for s, p in {**parts, "excluded": excluded}.items()}
        for s in parts:
            bad = ~masks[s][np.arange(len(parts[s])), parts[s].y.to_numpy()]
            if bad.any():
                raise ValueError(f"{s}: {bad.sum()} images with a disease impossible for their host: "
                                 f"{parts[s][bad][['local_path', 'label', 'host']].head().to_dict('records')}")
        print("host constraint active (each client applies it to its own images)")
    cache = a.cache_size or None
    ds_train = SawDataset(tr, build_transforms(a.image_size, train=True), cache, masks["train"])
    ds_val = SawDataset(parts["val"], build_transforms(a.image_size, train=False), cache, masks["val"])
    t0 = time.time()
    ds_train.preload()
    ds_val.preload()
    if cache:
        print(f"images cached in {time.time() - t0:.0f} s")
    pin = device.type == "cuda"
    val_loader = DataLoader(ds_val, batch_size=a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=pin,
                            persistent_workers=a.workers > 0)

    model = build_model(a.arch, len(classes), pretrained=a.pretrained).to(device)
    # class weights from the per-class counts summed over the clients (see docstring)
    weights = class_weights(tr, len(classes), a.class_weights)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    cfg = {**vars(a), "out": out, "device": str(device), "classes": classes, "n_params": count_params(model),
           "class_weights": dict(zip(classes, np.round(weights, 4).tolist())),
           "n_images": {s: len(p) for s, p in parts.items()}, "torch": torch.__version__,
           # keys read by evaluate.py and plots.py as for the centralised runs
           "epochs": a.rounds, "monitor": "loss", "optimizer": "sgd",
           "fl": {"strategy": a.strategy, "rounds": a.rounds, "local_epochs": a.local_epochs,
                  "mu": a.mu if a.strategy == "fedprox" else None, "aggregation": {"n": "mean weighted by n_train", "sqrt": "mean weighted by sqrt(n_train)",
                                  "uniform": "simple mean"}[a.agg_weight],
                  "local_loss": a.local_loss, "tau": a.tau if a.local_loss == "fedlc" else None,
                  "alpha": a.alpha if a.local_loss == "fedrs" else None,
                  "server_lr": a.server_lr, "server_momentum": a.server_momentum, "nova": a.nova,
                  "dyn_alpha": a.dyn_alpha if a.strategy == "feddyn" else None,
                  "acg_lambda": a.acg_lambda if a.strategy == "fedacg" else None,
                  "acg_beta": a.acg_beta if a.strategy == "fedacg" else None,
                  "clients": {str(c["id"]): {"client": c["client"], "sources": table.sources[c["client"]],
                                              "n_train": len(c["idx"])} for c in clients}}}
    if a.host_mask:
        cfg["hosts_by_class"] = {c: sorted(h) for c, h in HOSTS_BY_CLASS.items() if c in classes}
    cfg["fl"]["clients_per_round"] = k_round
    if a.strategy == "scaffold":
        cfg["fl"]["scaffold_cv_update"] = "w_total"
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"{a.arch}: {cfg['n_params'] / 1e6:.1f} M parameters, device {device}, {a.rounds} rounds x "
          f"{a.local_epochs} local epochs, strategy {a.strategy}, aggregation {a.agg_weight}, local loss {a.local_loss}")
    server_opt = a.server_lr != 1.0 or a.server_momentum != 0.0
    if k_round < len(clients):
        if a.strategy not in ("fedavg", "fedprox", "scaffold") or a.nova or server_opt:
            raise ValueError("--clients-per-round only with fedavg, fedprox or scaffold, without --nova and --server-*")
        print(f"partial participation: {k_round} clients out of {len(clients)} at every round")
    if a.strategy in ("feddyn", "fedacg") and (server_opt or a.nova):
        raise ValueError(f"--strategy {a.strategy} already has its own server update: no --nova/--server-*")
    if a.strategy == "feddyn":
        print(f"FedDyn: alpha {a.dyn_alpha:g} (alpha * lr = {a.dyn_alpha * a.lr:.2g})")
    if a.strategy == "fedacg":
        print(f"FedACG: lambda {a.acg_lambda:g}, beta {a.acg_beta:g}")
    if a.nova:
        print("FedNova: client updates normalised by the local steps")
    if server_opt:
        print(f"server optimiser: lr {a.server_lr:g}, momentum {a.server_momentum:g} "
              f"(steady-state step {a.server_lr / (1 - a.server_momentum):.3g} times FedAvg)")

    # Global state (server). Only float tensors are averaged; VGG16-ECA has no buffers.
    global_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    param_names = [n for n, p in model.named_parameters() if p.requires_grad]
    float_keys = [k for k, v in global_sd.items() if v.is_floating_point()]
    scalers = {c["id"]: grad_scaler(a.amp) for c in clients}  # each client keeps its AMP scale across rounds
    if a.strategy == "scaffold":
        server_cv = [torch.zeros_like(global_sd[n], dtype=torch.float32) for n in param_names]
        client_cv = {c["id"]: None for c in clients}  # None = zero; in CPU RAM (~540 MB per client)
    param_set = set(param_names)
    if a.strategy == "feddyn":
        dyn_h = {n: torch.zeros_like(global_sd[n], dtype=torch.float32) for n in param_names}
        dyn_g = {c["id"]: None for c in clients}  # client state g_i, None = zero; in CPU RAM
    if a.strategy == "fedacg":
        acg_m = {n: torch.zeros_like(global_sd[n], dtype=torch.float32) for n in param_names}
    if server_opt:
        server_m = {k: torch.zeros_like(global_sd[k], dtype=torch.float32) for k in float_keys if k in param_set}

    history, client_hist, best_loss, since_best, best_round = [], [], float("inf"), 0, None
    y_val = parts["val"].y.to_numpy()
    val_client = parts["val"].fl_client.to_numpy()
    run_name = os.path.basename(os.path.normpath(out))
    for rnd in range(1, a.rounds + 1):
        t0 = time.time()
        acc = {k: torch.zeros_like(global_sd[k], dtype=torch.float32) for k in float_keys}
        if a.strategy == "scaffold":
            cv_delta = [torch.zeros_like(c) for c in server_cv]
        sum_loss, sum_acc, nova_tau = 0.0, 0.0, 0.0
        start_sd = global_sd  # starting point of the clients
        if a.strategy == "fedacg":  # anticipated point w + lambda m
            start_sd = {k: (v.float() + a.acg_lambda * acg_m[k]).to(v.dtype) if k in acg_m else v
                        for k, v in global_sd.items()}
        if k_round < len(clients):
            g_round = torch.Generator().manual_seed(a.seed * 7919 + rnd)
            chosen = sorted(torch.randperm(len(clients), generator=g_round)[:k_round].tolist())
            round_clients = [clients[i] for i in chosen]
        else:
            round_clients = clients
        w_round = sum(c["w"] for c in round_clients)
        for c in round_clients:
            n_i = len(c["idx"])
            model.load_state_dict(start_sd)
            gen = torch.Generator().manual_seed(a.seed * 100003 + rnd * 101 + c["id"])
            sampler = LocalEpochsSampler(c["idx"], a.local_epochs, a.batch_size, gen)
            workers = min(a.workers, len(sampler))
            loader = DataLoader(ds_train, batch_sampler=sampler, num_workers=workers, pin_memory=pin)
            global_params = correction = prox_mu = lin = None
            if a.strategy in ("fedprox", "feddyn", "fedacg"):
                global_params = [start_sd[n].float() for n in param_names]
            if a.strategy == "feddyn":
                prox_mu = a.dyn_alpha
                gi = dyn_g[c["id"]]
                lin = None if gi is None else [g.to(device) for g in gi]
            if a.strategy == "fedacg":
                prox_mu = a.acg_beta
            if a.strategy == "scaffold":
                ci = client_cv[c["id"]]
                correction = [s - (ci[j].to(device) if ci is not None else 0) for j, s in enumerate(server_cv)]
                correction = [t.to(global_sd[n].dtype) for t, n in zip(correction, param_names)]
            cal = None if c["cal"] is None else torch.tensor(c["cal"], dtype=torch.float32, device=device)
            loss_i, acc_i, steps = local_train(model, loader, criterion, a, scalers[c["id"]], device,
                                               global_params, correction, cal, prox_mu, lin)
            del loader, correction, global_params, lin
            sd = model.state_dict()
            with torch.no_grad():
                if a.nova:
                    a_i = nova_a(steps)
                    nova_tau += c["w"] * a_i
                    if a_i > 0:
                        for k in float_keys:
                            acc[k].add_(start_sd[k].float() - sd[k].float(), alpha=c["w"] / a_i)
                else:
                    for k in float_keys:
                        acc[k].add_(sd[k].float(), alpha=c["w"])
                if a.strategy == "feddyn":
                    gi = dyn_g[c["id"]]
                    dyn_g[c["id"]] = [((gi[j].to(device) if gi is not None else 0)
                                       - a.dyn_alpha * (sd[n].float() - global_sd[n].float())).cpu()
                                      for j, n in enumerate(param_names)]
                if a.strategy == "scaffold" and steps > 0:
                    # c_i+ = c_i - c + (x - y_i) / (K lr);  the server receives c_i+ - c_i = -c + (x - y_i) / (K lr)
                    ci = client_cv[c["id"]]
                    new_ci = []
                    for j, nme in enumerate(param_names):
                        d = (global_sd[nme].float() - sd[nme].float()) / (steps * a.lr) - server_cv[j]
                        cv_delta[j].add_(d, alpha=c["w"])
                        new_ci.append(((ci[j].to(device) if ci is not None else 0) + d).cpu())
                    client_cv[c["id"]] = new_ci
            sum_loss += loss_i * n_i
            sum_acc += acc_i * n_i
            client_hist.append({"round": rnd, "client_id": c["id"], "client": c["client"], "n_train": n_i,
                                "steps": steps, "train_loss": loss_i, "train_acc": acc_i})
        # FedAvg (eq. 1 of AGRIFOLD): W = sum(n_i W_i) / sum(n_i). SCAFFOLD with global step 1 gives the same W.
        with torch.no_grad():
            for k in float_keys:
                if a.nova:  # FedNova: w - tau_eff * weighted mean of (w - w_i) / a_i
                    avg = start_sd[k].float() - (nova_tau / w_round) * acc[k] / w_round
                else:
                    avg = acc[k] / w_round
                if a.strategy == "feddyn" and k in dyn_h:
                    # FedDyn: h <- h - alpha * mean(w_i - w);  w <- mean(w_i) - h / alpha
                    dyn_h[k].sub_(avg - global_sd[k].float(), alpha=a.dyn_alpha)
                    avg = avg - dyn_h[k] / a.dyn_alpha
                if a.strategy == "fedacg" and k in acg_m:
                    # FedACG: m <- lambda m + (mean(w_i) - (w + lambda m));  w <- w + m
                    acg_m[k].mul_(a.acg_lambda).add_(avg - start_sd[k].float())
                    avg = global_sd[k].float() + acg_m[k]
                if server_opt and k in server_m:
                    # FedAvgM / SCAFFOLD-M: pseudo-gradient D = W - W_avg, m <- beta m + D, W <- W - eta m
                    server_m[k].mul_(a.server_momentum).add_(global_sd[k].float() - avg)
                    avg = global_sd[k].float() - a.server_lr * server_m[k]
                global_sd[k] = avg.to(global_sd[k].dtype)
            if a.strategy == "scaffold":
                # c <- c + sum_{i in S} (w_i / W) (c_i+ - c_i), W = sum of the weights of ALL clients: so c stays
                # the weighted mean of the c_i of all clients (eq. 5 of Karimireddy et al. 2020 with weights n_i).
                for j in range(len(server_cv)):
                    server_cv[j].add_(cv_delta[j] / w_total)
        del acc
        model.load_state_dict(global_sd)

        probs = predict(model, val_loader, device, a.amp)
        vm = overall(y_val, probs.argmax(1), len(classes))
        vl = val_loss(probs, y_val, weights)
        # how the global model does on the validation set of each client (federated evaluation, client by client)
        for r in client_hist[-len(round_clients):]:
            sel = val_client == r["client"]
            r["n_val"] = int(sel.sum())
            r["val_loss"] = val_loss(probs[sel], y_val[sel], weights) if sel.any() else float("nan")
            r["val_acc"] = float((probs[sel].argmax(1) == y_val[sel]).mean()) if sel.any() else float("nan")
        n_round = sum(len(c["idx"]) for c in round_clients)
        row = {"epoch": rnd, "train_loss": sum_loss / n_round, "train_acc": sum_acc / n_round, "val_loss": vl,
               "val_acc": vm["accuracy"], "val_bal_acc": vm["balanced_accuracy"], "val_macro_f1": vm["macro_f1"],
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(out, "history.csv"), index=False)
        pd.DataFrame(client_hist).to_csv(os.path.join(out, "clients_history.csv"), index=False)
        state = {"model": global_sd, "classes": classes, "arch": a.arch, "epoch": rnd, "round": rnd,
                 "strategy": a.strategy}
        improved = vl < best_loss - 1e-4
        if improved:
            best_loss, since_best, best_round = vl, 0, rnd
            torch.save(state, os.path.join(out, "best.pt"))
        else:
            since_best += 1
        if HAVE_PLOTS:
            plot_history(pd.DataFrame(history), os.path.join(out, "training_curves.png"), best_round, "loss",
                         run_name, xlabel="round")
            plot_clients(pd.DataFrame(client_hist), os.path.join(out, "clients_curves.png"), best_round, run_name)
        print(f"round {rnd:3d}  train loss {row['train_loss']:.4f} acc {row['train_acc']:.3f} | val loss {vl:.4f} "
              f"acc {vm['accuracy']:.3f} macro-F1 {vm['macro_f1']:.3f}{' *' if improved else ''}  ({row['seconds']} s)")
        if a.patience and since_best >= a.patience:
            print(f"early stopping: {a.patience} rounds without improvement")
            break
    # last.pt = model after the last round, the one AGRIFOLD reports
    torch.save(state, os.path.join(out, "last.pt"))

    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=device, weights_only=True)["model"])
    results = {"history": pd.DataFrame(history), "clients_history": pd.DataFrame(client_hist), "out": out}
    ds_test = SawDataset(parts["test"], build_transforms(a.image_size, train=False), None, masks["test"])
    for split, ds in (("val", ds_val), ("test", ds_test)):
        loader = DataLoader(ds, shuffle=False, batch_size=a.batch_size, num_workers=a.workers)
        res = report(parts[split], predict(model, loader, device, a.amp), classes,
                     os.path.join(out, f"eval_{split}"), n_boot=a.n_boot, seed=a.seed)
        print_summary(res, split)
        results[split] = res
    if len(excluded):
        ds_exc = SawDataset(excluded, build_transforms(a.image_size, train=False), None, masks["excluded"])
        loader = DataLoader(ds_exc, shuffle=False, batch_size=a.batch_size, num_workers=a.workers)
        results["excluded"] = report_excluded(excluded, predict(model, loader, device, a.amp), classes,
                                             os.path.join(out, "eval_excluded"),
                                             ref_probs=results["test"]["predictions"][[f"p_{c}" for c in classes]].to_numpy())
    print(f"checkpoint: round {best_round} (minimum val loss); per client: eval_test/per_group.csv")
    if a.gradcam_per_class:
        gradcam_grid(model, parts["test"], results["test"]["predictions"], classes, device, a.image_size,
                     os.path.join(out, "eval_test", "gradcam.png"), a.gradcam_per_class, a.seed)
    if HAVE_PLOTS:
        plot_run(out)  # also eval_<split>/per_client.png
    return results


if __name__ == "__main__":
    main()
