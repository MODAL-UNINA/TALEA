"""Real federated client on Jetson. Runs in the container with the docker image already
present on the Jetson (torch, torchvision, PIL, numpy), launched by start_client.sh:

    python3 client.py --server http://<server-ip>:8765 --data /sowres/client --log /sowres/log

The functions LocalEpochsSampler, local_train, calibrate, apply_mask, build_transforms and grad_scaler are copied
unchanged from training/train_federated.py, evaluate.py, data.py and train_central.py:
the local SCAFFOLD update is the same as in the simulated run 281. FedAvg is also supported (strategy from the
server): no correction and no control variate, as in train_federated. Differences from the simulation: the control
variate c_i stays on the client (in simulation the single process kept it), the images are the 256 px PNGs already
identical to the cache of the simulated run, and weights and variates really travel over the network.
"""

import argparse
import csv
import io
import json
import math
import os
import sys
import time
import types
import urllib.error
import urllib.request

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Sampler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# DINOv2 from the local copy of the torch.hub code (no access to GitHub); the weights come from the server
_HUB_LOAD = torch.hub.load


def _hub_local(repo, name, pretrained=True, **kw):
    d = os.path.join(os.environ["TORCH_HOME"], "hub", "facebookresearch_dinov2_main")
    return _HUB_LOAD(d, name, source="local", pretrained=False)


torch.hub.load = _hub_local
from model import build_model  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MASKED_LOGIT = -1e4


# ---- from data.py ----
def build_transforms(image_size=224, train=True):
    from torchvision import transforms as T

    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.Resize((image_size, image_size)), *norm])
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.5, 1.0), ratio=(0.8, 1.25)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomApply([T.RandomRotation(30, fill=255)], p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
        *norm,
    ])


# ---- from evaluate.py ----
def apply_mask(logits, mask):
    return logits if mask is None else logits.masked_fill(~mask, MASKED_LOGIT)


# ---- from train_central.py ----
def grad_scaler(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


# ---- from train_federated.py ----
class LocalEpochsSampler(Sampler):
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


def calibrate(out, a, cal):
    if cal is None:
        return out
    if a.local_loss == "fedlc":
        return out.float() - cal
    return out.float() * cal  # fedrs


def local_train(model, loader, criterion, a, scaler, device, global_params=None, correction=None, cal=None,
                prox_mu=None, lin=None):
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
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
            loss = loss - sum((p.float() * g).sum() for p, g in zip(params, lin))
        scale = scaler.get_scale() if a.amp else None
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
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


# ---- local data of the client ----
class DatiLocali:
    """Like SawDataset with cache_size=256 and host_mask: the images in RAM, already square at 256 px."""

    def __init__(self, folder, transform):
        with open(os.path.join(folder, "manifest.csv")) as f:
            rows = list(csv.DictReader(f))
        rows.sort(key=lambda r: int(r["pos"]))
        self.y = [int(r["y"]) for r in rows]
        k = len([c for c in rows[0] if c.startswith("m") and c[1:].isdigit()])
        self.masks = np.array([[r[f"m{j}"] == "1" for j in range(k)] for r in rows], dtype=bool)
        self._cache = [np.asarray(Image.open(os.path.join(folder, "images", r["sha256"] + ".png")).convert("RGB"))
                       for r in rows]
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self._cache[i])), self.y[i], self.masks[i]


def http_json(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--client-id", type=int, required=True)
    ap.add_argument("--device", default="cuda", help="cpu only for the functional test on the server")
    args = ap.parse_args()
    os.makedirs(args.log, exist_ok=True)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    cfg = http_json(f"{args.server}/config?client={args.client_id}")
    a = types.SimpleNamespace(**cfg["args"])
    a.amp = a.amp and cuda
    a.strategy = getattr(a, "strategy", "scaffold")  # without strategy from the server: scaffold
    if a.strategy not in ("scaffold", "fedavg"):
        raise SystemExit(f"unsupported strategy: {a.strategy}")
    scaffold = a.strategy == "scaffold"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    ds = DatiLocali(args.data, build_transforms(a.image_size, train=True))
    if len(ds) != cfg["n_train"]:
        raise SystemExit(f"the server expects {cfg['n_train']} images, there are {len(ds)} here")
    model = build_model(a.arch, len(cfg["classes"]), pretrained=False).to(device)
    param_names = cfg["param_names"]
    float_keys = cfg["float_keys"]
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cfg["weights"], dtype=torch.float32, device=device))
    scaler = grad_scaler(a.amp)  # the AMP scale of the client is kept from one round to the next, as in simulation
    ci = None  # control variate of the client, None = zero; it stays here
    log = open(os.path.join(args.log, f"client{args.client_id}_round.jsonl"), "a", buffering=1)
    log.write(json.dumps({"event": "startup", "t": time.time(), "client_id": args.client_id,
                          "torch": torch.__version__, "n_train": len(ds)}) + "\n")
    last = 0
    while True:
        try:
            st = http_json(f"{args.server}/status", timeout=30)
        except OSError:
            time.sleep(2)
            continue
        if st["stop"]:
            break
        rnd = st["round"]
        if rnd <= last:
            time.sleep(0.5)
            continue
        t0 = time.time()
        try:
            with urllib.request.urlopen(f"{args.server}/model?round={rnd}", timeout=600) as r:
                raw = r.read()
        except urllib.error.HTTPError:
            continue  # 409: the server is already at another round
        t1 = time.time()
        P = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        global_sd = {k: v.to(device) for k, v in P["sd"].items()}
        server_cv = [t.to(device) for t in P["cv"]]
        model.load_state_dict(global_sd)
        gen = torch.Generator().manual_seed(a.seed * 100003 + rnd * 101 + args.client_id)
        sampler = LocalEpochsSampler(range(len(ds)), a.local_epochs, a.batch_size, gen)
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=min(a.workers, len(sampler)), pin_memory=cuda)
        correction = None  # FedAvg: no correction, as in train_federated
        if scaffold:
            correction = [s - (ci[j].to(device) if ci is not None else 0) for j, s in enumerate(server_cv)]
            correction = [t.to(global_sd[n].dtype) for t, n in zip(correction, param_names)]
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t2 = time.time()
        loss_i, acc_i, steps = local_train(model, loader, criterion, a, scaler, device, None, correction)
        if cuda:
            torch.cuda.synchronize()
        t3 = time.time()
        del loader, correction
        sd = model.state_dict()
        with torch.no_grad():
            out_sd = {k: sd[k].float().cpu() for k in float_keys}
            d_list = None
            if scaffold and steps > 0:
                # c_i+ = c_i - c + (x - y_i) / (K lr);  c_i+ - c_i goes to the server
                d_list = []
                new_ci = []
                for j, nme in enumerate(param_names):
                    d = (global_sd[nme].float() - sd[nme].float()) / (steps * a.lr) - server_cv[j]
                    d_list.append(d.cpu())
                    new_ci.append(((ci[j].to(device) if ci is not None else 0) + d).cpu())
                ci = new_ci
        buf = io.BytesIO()
        torch.save({"round": rnd, "client_id": args.client_id, "sd": out_sd, "cv_delta": d_list, "steps": steps,
                    "train_loss": loss_i, "train_acc": acc_i}, buf)
        body = buf.getvalue()
        t4 = time.time()
        req = urllib.request.Request(f"{args.server}/update?client={args.client_id}&round={rnd}", data=body,
                                     method="POST", headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=600) as r:
            r.read()
        t5 = time.time()
        log.write(json.dumps({"event": "round", "round": rnd, "t_start": t0, "t_downloaded": t1,
                              "t_start_train": t2, "t_end_train": t3, "t_start_upload": t4, "t_end": t5,
                              "byte_down": len(raw), "byte_on": len(body), "steps": steps, "train_loss": loss_i,
                              "train_acc": acc_i, "peak_memory_gpu_mb":
                                  round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if cuda else None}) + "\n")
        last = rnd
        del P, global_sd, server_cv, raw, body, buf
    log.write(json.dumps({"event": "fine", "t": time.time()}) + "\n")


if __name__ == "__main__":
    main()
