"""Measurement of inference on Jetson0. Runs in a temporary container, launched by
start_inference.sh:

    python3 measure_inference.py --data /sowres/inference --log /sowres/log

For each model (best.pt of runs 281 DINOv2, 296 ConvNeXt-T, 315 VGG16-ECA, SCAFFOLD, fold 0), precision
(fp32, amp) and TTA (none, fs8), on the 645 test images of fold 0 one at a time (batch 1, like an app
in the field): preprocessing time on the CPU (reading the original file, EXIF, square with white border, 224 px,
TTA variants) and model time on the GPU (copy, forward, softmax, synchronisation). Preprocessing, host constraint
and fs8 variants are copied from data.py, evaluate.py and tta.py. Before each phase, 30 s of rest (idle power
for tegrastats) and 20 warm-up images that are not counted. It writes phases.jsonl (start and end of each phase),
tempi_<phase>.csv and predictions_<phase>.csv.
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_HUB_LOAD = torch.hub.load


def _hub_local(repo, name, pretrained=True, **kw):
    d = os.path.join(os.environ["TORCH_HOME"], "hub", "facebookresearch_dinov2_main")
    return _HUB_LOAD(d, name, source="local", pretrained=False)


torch.hub.load = _hub_local
from model import build_model  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MASKED_LOGIT = -1e4
MODELS = [("281", "dinov2_vits14"), ("296", "convnext_tiny"), ("315", "vgg16_eca")]
IDLE_S = 30
WARMUP = 20


# ---- from data.py ----
def pad_to_square(img, fill=(255, 255, 255)):
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    out = Image.new("RGB", (side, side), fill)
    out.paste(img, ((side - w) // 2, (side - h) // 2))
    return out


def open_image(path, size=None):
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    img = pad_to_square(img)
    if size:
        img = img.resize((size, size), Image.LANCZOS)
    return img


# ---- from tta.py ----
NORM = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
RESIZE = T.Resize((224, 224))


def move(img, dx, dy):
    out = Image.new("RGB", img.size, (255, 255, 255))
    out.paste(img, (dx, dy))
    return out


SHIFT = {f"shift_{d}{n}": (lambda d, n: (lambda im: move(im, *{"right": (n, 0), "left": (-n, 0), "down": (0, n),
                                                                    "up": (0, -n)}[d])))(d, n)
         for n in (7, 14) for d in ("right", "left", "down", "up")}
FLIP = {"flip_h": ImageOps.mirror, "flip_v": ImageOps.flip, "flip_hv": lambda im: ImageOps.flip(ImageOps.mirror(im))}
VARIATIONS = {"rif": lambda im: im, **SHIFT, **FLIP}
SHIFT7 = ["shift_dx7", "shift_sx7", "shift_down7", "shift_on7"]
TTA = {"none": ["rif"], "fs8": ["rif", *FLIP, *SHIFT7]}


def read_manifest(folder):
    with open(os.path.join(folder, "manifest.csv")) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["pos"]))
    k = len([c for c in rows[0] if c.startswith("m") and c[1:].isdigit()])
    masks = np.array([[r[f"m{j}"] == "1" for j in range(k)] for r in rows], dtype=bool)
    return rows, masks


def prepare(path, tta):
    base = RESIZE(open_image(path))
    return torch.stack([NORM(VARIATIONS[v](base)) for v in TTA[tta]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--dry-run", action="store_true", help="functional test on CPU with 5 images, without rest")
    args = ap.parse_args()
    os.makedirs(args.log, exist_ok=True)
    global IDLE_S, WARMUP
    if args.dry_run:
        IDLE_S, WARMUP = 0, 1
    dev = torch.device("cpu" if args.dry_run else "cuda")
    cuda = dev.type == "cuda"
    rows, masks = read_manifest(args.data)
    if args.dry_run:
        rows, masks = rows[:5], masks[:5]
    paths = [os.path.join(args.data, "images", r["file"]) for r in rows]
    phases = open(os.path.join(args.log, "phases.jsonl"), "a", buffering=1)
    phases.write(json.dumps({"event": "startup", "t": time.time(), "torch": torch.__version__,
                           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if cuda else "cpu (dry_run)",
                           "n_images": len(paths)}) + "\n")
    for run, arch in MODELS:
        t_load = time.time()
        ck = torch.load(os.path.join(args.data, "models", f"{run}_{arch}.pt"), map_location="cpu", weights_only=True)
        model = build_model(arch, len(ck["classes"]), pretrained=False)
        model.load_state_dict(ck["model"])
        model.to(dev).eval()
        if cuda:
            torch.cuda.synchronize()
        t_load = time.time() - t_load
        n_par = sum(p.numel() for p in model.parameters())
        for prec in ("fp32", "amp"):
            for tta in ("none", "fs8"):
                phase = f"{run}_{arch}_{prec}_{tta}"
                t_rip = time.time()
                time.sleep(IDLE_S)
                t_rip_end = time.time()
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                with torch.no_grad():
                    for i in range(WARMUP):
                        x = prepare(paths[i], tta).to(dev)
                        with torch.autocast("cuda", enabled=prec == "amp" and cuda):
                            model(x)
                    if cuda:
                        torch.cuda.synchronize()
                    t_in = time.time()
                    times, pred = [], []
                    for i, p in enumerate(paths):
                        t0 = time.perf_counter()
                        x = prepare(p, tta)
                        t1 = time.perf_counter()
                        x = x.to(dev)
                        m = torch.from_numpy(masks[i]).to(dev)
                        with torch.autocast("cuda", enabled=prec == "amp" and cuda):
                            lo = model(x).float()
                        lo = lo.masked_fill(~m, MASKED_LOGIT)
                        pr = torch.softmax(lo, 1).mean(0).cpu().numpy()
                        t2 = time.perf_counter()
                        times.append((rows[i]["sha256"], (t1 - t0) * 1e3, (t2 - t1) * 1e3))
                        pred.append((rows[i]["sha256"], rows[i]["label"], *pr.tolist()))
                    t_out = time.time()
                phases.write(json.dumps({"event": "phase", "phase": phase, "run": run, "arch": arch, "precision": prec,
                                       "tta": tta, "n_variants": len(TTA[tta]), "t_start": t_in, "t_end": t_out,
                                       "n": len(paths), "n_parameters": n_par, "loading_s": round(t_load, 2),
                                       "peak_memory_gpu_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if cuda else None,
                                       "t_idle_start": t_rip, "t_idle_end": t_rip_end}) + "\n")
                with open(os.path.join(args.log, f"times_{phase}.csv"), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["sha256", "preprocessing_ms", "model_ms"])
                    w.writerows(times)
                with open(os.path.join(args.log, f"predictions_{phase}.csv"), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["sha256", "label", *[f"p_{c}" for c in ck["classes"]]])
                    w.writerows(pred)
                print(f"{phase}: model {np.median([t[2] for t in times]):.1f} ms (median), "
                      f"preprocessing {np.median([t[1] for t in times]):.1f} ms", flush=True)
        del model
        if cuda:
            torch.cuda.empty_cache()
    phases.write(json.dumps({"event": "fine", "t": time.time()}) + "\n")


if __name__ == "__main__":
    main()
