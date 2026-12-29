#!/usr/bin/env python3
"""Centralised training of the extended AGRIFOLD classifier on the 6 SOW-RES diseases + healthy.

It is the reference for federated learning: same model and the data of all clients pooled in a single
training. The federated performance (FedAvg, FedProx, SCAFFOLD) is compared with this upper bound.

Compared with the public AGRIFOLD code, the architecture (VGG16 + 5 ECA, k=3), the optimiser (SGD, lr 1e-4,
momentum 0.9) and the white border to a square stay the same. What is an error or missing in that repository
changes:
- RGB input normalised with the ImageNet mean and standard deviation (what the pretrained weights expect);
- data augmentation on the train set;
- split from make_splits.py (groups and burst shots never divided between train and test), validation used to
  choose the checkpoint and for early stopping (weighted loss, --monitor); the test set is looked at only at the end;
- per-class weighted cross-entropy (--class-weights).

Command-line use (from the repository root):
    python3 training/train_central.py                                    # VGG16-ECA, 50 epochs
    python3 training/train_central.py --arch efficientnet_b0 --optimizer adamw --lr 3e-4
    python3 training/train_central.py --per-class 8 --epochs 1 --no-pretrained   # quick test
    python3 training/train_central.py --classes healthy,brown_rot,leaf_curl,scab,psa --name 5classes
    python3 training/train_central.py --host-mask --name 7classes_constraint_host

Interactive use:
    res = main(["--per-class", "8", "--epochs", "1"])
    res["history"], res["test"]["per_class"]

Every launch gets a new numbered folder, training/runs/<NNN>_<arch>[_<--name>] (e.g. 002_vgg16_eca_baseline):
a run never overwrites another one. If --out points to a folder already in use, _2, _3... is appended.
Inside: train.log (all the output of the run), config.json, data_used.csv (SHA-256 and split of every image used),
history.csv, training_curves.png, best.pt, last.pt, eval_val/ and eval_test/ (see evaluate.py).

--only-client NOME=SOURCE1,SOURCE2: "local only" baseline for federated learning. The model is trained only on
the train images of those sources (one federated client, same groups as --merge), with class weights from the
counts of that client alone, and chooses the checkpoint on the val set of that client alone: it is what the client
could do on its own, without federation. The final evaluation (eval_val/, eval_test/) stays on the common val and
test sets, for the comparison with the federated models. Without the option, the data of all clients are used.
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import (CLASSES, HOSTS_BY_CLASS, SawDataset, build_transforms, class_weights, host_mask,  # noqa: E402
                  load_records, parse_classes, subsample)
from evaluate import (HAVE_PLOTS, NO_PLOTS_MSG, apply_mask, gradcam_grid, overall, predict, print_summary,  # noqa: E402
                      report, report_excluded)
from model import ARCHS, build_model, count_params  # noqa: E402

if HAVE_PLOTS:
    from plots import plot_history

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")


def new_run_dir(arch, name=None, out=None):
    """Creates and returns a folder never used before. Creating a folder is atomic (os.makedirs without exist_ok
    fails if it already exists), so two simultaneous launches never take the same folder or the same number: the
    number is reserved with an empty folder in runs/.numbers/."""
    if out:
        base, k = out.rstrip("/"), 1
        while True:
            path = base if k == 1 else f"{base}_{k}"
            try:
                os.makedirs(path)
                return path
            except FileExistsError:
                k += 1
    claims = os.path.join(RUNS, ".numbers")
    os.makedirs(claims, exist_ok=True)
    label = arch + (f"_{name}" if name else "")
    used = [int(d[:3]) for d in os.listdir(RUNS) if d[:3].isdigit() and d[3:4] == "_"]
    used += [int(d) for d in os.listdir(claims) if d.isdigit()]
    n = max(used, default=0) + 1
    while True:
        try:
            os.makedirs(os.path.join(claims, f"{n:03d}"))
            break
        except FileExistsError:
            n += 1
    path = os.path.join(RUNS, f"{n:03d}_{label}")
    os.makedirs(path)
    return path


class Tee:
    """Writes the output both to the terminal (or to the nohup file) and to <run>/train.log."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(model, a):
    params = [p for p in model.parameters() if p.requires_grad]
    if a.optimizer == "sgd":
        return torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=a.weight_decay)
    return torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)


def grad_scaler(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp):
    model.train()
    tot_loss, correct, n = 0.0, 0, 0
    for batch in loader:
        x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        mask = batch[2].to(device, non_blocking=True) if len(batch) > 2 else None
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            # with --host-mask the classes impossible for the host do not enter the softmax: the loss only asks to
            # distinguish between the diseases possible on that plant
            out = apply_mask(model(x), mask)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        tot_loss += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return tot_loss / n, correct / n


def val_loss(probs, y, weights):
    """Weighted cross-entropy as in training, computed from the probabilities already predicted."""
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, None)
    w = weights[y]
    return float((-np.log(p) * w).sum() / w.sum())


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(HERE), help="repository root, with the manifests")
    ap.add_argument("--name", default=None, help="label appended to the run name (e.g. baseline, lr3e-4)")
    ap.add_argument("--split-file", default=None,
                    help="CSV sha256,split that replaces the split of the manifests (e.g. a cross-validation "
                         "fold)")
    ap.add_argument("--out", default=None,
                    help="run folder (default training/runs/<NNN>_<arch>_<name>); if it already exists, _2, _3... is appended")
    ap.add_argument("--arch", default="vgg16_eca", choices=ARCHS)
    ap.add_argument("--classes", default=None,
                    help="comma-separated subset of classes (default all: " + ",".join(CLASSES) + "). The "
                         "images of the others stay out of training and at the end go to eval_excluded/")
    ap.add_argument("--host-mask", action="store_true",
                    help="host constraint (data.HOSTS_BY_CLASS): in training, validation and test the diseases "
                         "impossible for the plant of the image have probability 0")
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false",
                    help="random weights (tests only: avoids downloading the ImageNet weights)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10, help="epochs without improvement of the --monitor metric")
    ap.add_argument("--monitor", default="loss", choices=["loss", "macro_f1"],
                    help="val metric for checkpoint and early stopping. The macro-F1 is too unstable while sharka "
                         "and brown spot have 2 val images: one photo moves it by ~0.07")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--optimizer", default="sgd", choices=["sgd", "adamw"])
    ap.add_argument("--lr", type=float, default=1e-4, help="AGRIFOLD: SGD 1e-4")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--class-weights", default="sqrt", choices=["none", "sqrt", "inv"])
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--cache-size", type=int, default=256,
                    help="side of the images kept in RAM (0 = re-read from disk every time)")
    ap.add_argument("--per-class", type=int, default=0, help="at most N images per split and class (tests)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", help="mixed precision on GPU")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude-train", default=None,
                    help="CSV with a sha256 column: images removed from the train set only (val and test unchanged); "
                         "the class weights stay those of the full train set, so only the photos the model sees change")
    ap.add_argument("--only-client", default=None, metavar="NAME=SOURCE1,SOURCE2",
                    help="trains only on the train set of these sources and chooses the checkpoint on their val set "
                         "(local-only baseline); the final evaluation stays on the common val and test sets. NOME "
                         "alone = one source")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--gradcam-per-class", type=int, default=4, help="images per class in gradcam.png (0 = none)")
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
    print(f"run: {out}  ({time.strftime('%Y-%m-%d %H:%M')})")
    if not HAVE_PLOTS:
        print(NO_PLOTS_MSG)

    classes = parse_classes(a.classes)
    df = load_records(a.root, classes, a.split_file)
    excluded = df[df.y < 0].reset_index(drop=True)
    df = df[df.y >= 0].reset_index(drop=True)
    if a.per_class:
        df = subsample(df, a.per_class, a.seed)
        excluded = subsample(excluded, a.per_class, a.seed) if len(excluded) else excluded
    df[["sha256", "client", "label", "split", "local_path"]].to_csv(os.path.join(out, "data_used.csv"), index=False)
    print(df.pivot_table(index="label", columns="split", values="sha256", aggfunc="count", fill_value=0)
            .reindex(classes).to_string())
    if len(excluded):
        print(f"excluded classes (--classes): {', '.join(sorted(excluded.label.unique()))}, {len(excluded)} images "
              "used only to see what the model says about them at the end")

    parts = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    sel = "val"  # split on which the checkpoint is chosen
    if a.only_client:
        name, _, listing = a.only_client.partition("=")
        sources = set((listing or name).split(","))
        unknown = sources - set(df.client)
        if unknown:
            raise ValueError(f"--only-client: unknown sources {sorted(unknown)}; available: {sorted(df.client.unique())}")
        parts["train"] = parts["train"][parts["train"].client.isin(sources)].reset_index(drop=True)
        parts["val_local"] = parts["val"][parts["val"].client.isin(sources)].reset_index(drop=True)
        if not len(parts["train"]) or not len(parts["val_local"]):
            raise ValueError(f"--only-client {a.only_client}: train {len(parts['train'])}, val {len(parts['val_local'])}")
        sel = "val_local"
        print(f"--only-client {name} ({', '.join(sorted(sources))}): train {len(parts['train'])}, local val "
              f"{len(parts['val_local'])} images; class weights from this client only; final evaluation on common val and test")
        print(parts["train"].label.value_counts().reindex(classes, fill_value=0).to_string())
    train_weights = parts["train"]
    if a.exclude_train:
        remove = set(pd.read_csv(a.exclude_train, dtype=str).sha256)
        via = parts["train"].sha256.isin(remove)
        parts["train"][via][["sha256", "client", "label", "local_path"]].to_csv(
            os.path.join(out, "excluded_from_train.csv"), index=False)
        parts["train"] = parts["train"][~via].reset_index(drop=True)
        print(f"--exclude-train: removed {via.sum()} images from the train set (val and test unchanged, list in "
              "excluded_from_train.csv); class weights computed on the full train set")
    masks = {s: None for s in (*parts, "excluded")}
    if a.host_mask:
        masks = {s: host_mask(p, classes) for s, p in {**parts, "excluded": excluded}.items()}
        for s in parts:
            bad = ~masks[s][np.arange(len(parts[s])), parts[s].y.to_numpy()]
            if bad.any():
                raise ValueError(f"{s}: {bad.sum()} images with a disease impossible for their host according to "
                                 f"HOSTS_BY_CLASS: {parts[s][bad][['local_path', 'label', 'host']].head().to_dict('records')}")
        print("host constraint active; possible classes per host in the train set:")
        hosts = parts["train"].host.replace("", "unknown")
        print(pd.DataFrame(masks["train"], columns=classes).assign(host=hosts.to_numpy())
                .groupby("host").max().astype(int).to_string())
    cache = a.cache_size or None
    ds_train = SawDataset(parts["train"], build_transforms(a.image_size, train=True), cache, masks["train"])
    ds_val = SawDataset(parts[sel], build_transforms(a.image_size, train=False), cache, masks[sel])
    t0 = time.time()
    ds_train.preload()
    ds_val.preload()
    if cache:
        print(f"images cached in {time.time() - t0:.0f} s")

    loader_kw = dict(batch_size=a.batch_size, num_workers=a.workers, pin_memory=device.type == "cuda",
                     persistent_workers=a.workers > 0)
    train_loader = DataLoader(ds_train, shuffle=True, drop_last=len(ds_train) > a.batch_size, **loader_kw)
    val_loader = DataLoader(ds_val, shuffle=False, **loader_kw)

    model = build_model(a.arch, len(classes), pretrained=a.pretrained).to(device)
    weights = class_weights(train_weights, len(classes), a.class_weights)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                                    label_smoothing=a.label_smoothing)
    optimizer = make_optimizer(model, a)
    scaler = grad_scaler(a.amp)

    cfg = {**vars(a), "out": out, "device": str(device), "classes": classes, "n_params": count_params(model),
           "class_weights": dict(zip(classes, np.round(weights, 4).tolist())),
           "n_images": {s: len(p) for s, p in parts.items()}, "torch": torch.__version__}
    if a.host_mask:
        cfg["hosts_by_class"] = {c: sorted(h) for c, h in HOSTS_BY_CLASS.items() if c in classes}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"{a.arch}: {cfg['n_params'] / 1e6:.1f} M parameters, device {device}, run in {out}")

    history, best, since_best, best_epoch = [], (-1.0, float("inf")), 0, None
    y_val = parts[sel].y.to_numpy()
    run_name = os.path.basename(os.path.normpath(out))
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, a.amp)
        probs = predict(model, val_loader, device, a.amp)
        vm = overall(y_val, probs.argmax(1), len(classes))
        vl = val_loss(probs, y_val, weights)
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": vl,
               "val_acc": vm["accuracy"], "val_bal_acc": vm["balanced_accuracy"], "val_macro_f1": vm["macro_f1"],
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(out, "history.csv"), index=False)
        state = {"model": model.state_dict(), "classes": classes, "arch": a.arch, "epoch": epoch}
        if a.monitor == "loss":
            improved = vl < best[1] - 1e-4
        else:
            improved = (vm["macro_f1"], -vl) > (best[0], -best[1])
        if improved:
            # VGG16-ECA weighs ~540 MB: saved only when it improves, last.pt only at the end
            best, since_best, best_epoch = (vm["macro_f1"], vl), 0, epoch
            torch.save(state, os.path.join(out, "best.pt"))
        else:
            since_best += 1
        # rewritten at every epoch: open training_curves.png during training to see how it goes
        if HAVE_PLOTS:
            plot_history(pd.DataFrame(history), os.path.join(out, "training_curves.png"), best_epoch, a.monitor,
                         run_name)
        print(f"epoch {epoch:3d}  train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {vl:.4f} "
              f"acc {vm['accuracy']:.3f} macro-F1 {vm['macro_f1']:.3f}{' *' if improved else ''}  ({row['seconds']} s)")
        if since_best >= a.patience:
            print(f"early stopping: {a.patience} epochs without improvement")
            break
    torch.save(state, os.path.join(out, "last.pt"))

    # Final evaluation with the best checkpoint on validation; the test set enters only here.
    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=device, weights_only=True)["model"])
    results = {"history": pd.DataFrame(history), "out": out}
    ds_test = SawDataset(parts["test"], build_transforms(a.image_size, train=False), None, masks["test"])
    if sel != "val":
        ds_val = SawDataset(parts["val"], build_transforms(a.image_size, train=False), None, masks["val"])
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
    if a.gradcam_per_class:
        gradcam_grid(model, parts["test"], results["test"]["predictions"], classes, device, a.image_size,
                     os.path.join(out, "eval_test", "gradcam.png"), a.gradcam_per_class, a.seed)
    return results


if __name__ == "__main__":
    main()
