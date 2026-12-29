#!/usr/bin/env python3
"""Lesion localisation with the second-opinion VLM, compared with the DINOv2 gatt.

Three steps:
  vlm     Qwen2.5-VL gives the boxes of the true-class symptoms on the images with a mask (val and test); jsonl cache.
  gatt    gatt maps (heatmap.py) of the given runs, true class, saved in npz.
  evaluate  energy and pointing of gatt, VLM and gatt x VLM; eps chosen on val, test once; tables and figure.

Usage (from the repository root):
  CUDA_VISIBLE_DEVICES=3 python3 training/second_opinion/vlm_localise.py vlm
  CUDA_VISIBLE_DEVICES=3 python3 training/second_opinion/vlm_localise.py gatt --runs 132 134 159
  python3 training/second_opinion/vlm_localise.py evaluate --runs 132 134 159
"""

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
ROOT = os.path.dirname(TRAINING)
sys.path.insert(0, HERE)
sys.path.insert(0, TRAINING)

OUT = os.path.join(TRAINING, "vlm_localisation")
SIZE = 224
EPS_GRID = [0.0, 0.1, 0.25, 0.5]
PROMPT_VERSION = "loc-v1"
BOX_RE = re.compile(r'"bbox_2d"\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]')


def images_with_masks(ref_run=132):
    """Val and test images with a plantseg mask (from the predictions of one run: they are the same for all)."""
    meta = pd.read_csv(os.path.join(ROOT, "plantseg_Metadata_clean.csv"))
    meta = meta[meta.local_mask_path.notna()][["sha256", "local_mask_path"]]
    r = glob.glob(f"{TRAINING}/runs/{ref_run:03d}_*")[0]
    frames = []
    for split in ("val", "test"):
        p = pd.read_csv(f"{r}/eval_{split}/predictions.csv").merge(meta, on="sha256")
        p["split"] = split
        frames.append(p)
    d = pd.concat(frames, ignore_index=True)
    d = d[[os.path.exists(os.path.join(ROOT, m)) for m in d.local_mask_path]].reset_index(drop=True)
    return d[["sha256", "split", "label", "host", "local_path", "local_mask_path"]]


def build_prompt(desc, host, label):
    from vlm_judge import option_text
    host_txt = desc["hosts"].get(host, desc["hosts"]["unknown"])
    return (f"You are an expert plant pathologist. The photo shows {host_txt} affected by this disease:\n"
            f"{option_text(desc, label, host)}\n"
            "Locate every visible symptom of this disease in the photo. Output the bounding boxes in JSON format: "
            '[{"bbox_2d": [x1, y1, x2, y2], "label": "symptom"}]. If no symptom is visible, output [].')


def step_vlm(args):
    from vlm_judge import DEFAULT_MODEL, HFJudge, load_descriptions, load_image
    os.makedirs(OUT, exist_ok=True)
    desc = load_descriptions(os.path.join(HERE, "class_descriptions.yaml"))
    d = images_with_masks()
    cache_path = os.path.join(OUT, "vlm_box.jsonl")
    done = set()
    if os.path.exists(cache_path):
        done = {json.loads(line)["sha256"] for line in open(cache_path)}
    todo = d[~d.sha256.isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(d)} images with a mask, {len(done)} already done, {len(todo)} to do", flush=True)
    if not len(todo):
        return
    judge = HFJudge(args.model or DEFAULT_MODEL)
    torch = judge.torch
    t0 = time.time()
    with open(cache_path, "a") as f:
        for n, r in enumerate(todo.itertuples(), 1):
            t = time.time()
            img = load_image(ROOT, r.local_path, args.max_side)
            prompt = build_prompt(desc, r.host, r.label)
            inputs = judge._inputs(img, prompt)
            with torch.inference_mode():
                out = judge.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            text = judge.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            _, gh, gw = [int(v) for v in inputs["image_grid_thw"][0]]
            patch = judge.model.config.vision_config.patch_size
            rec = {"sha256": r.sha256, "split": r.split, "label": r.label, "host": r.host,
                   "prompt_version": PROMPT_VERSION, "model": args.model or DEFAULT_MODEL,
                   "w_in": gw * patch, "h_in": gh * patch, "w_img": img.size[0], "h_img": img.size[1],
                   "boxes_in": [[float(v) for v in m] for m in BOX_RE.findall(text)], "text": text,
                   "seconds": round(time.time() - t, 2)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)}  {el / n:.1f} s/image", flush=True)


def box_map(rec):
    """Union of the boxes in the 224x224 square with centred padding (as open_image/load_mask), and centre of the first box."""
    B = np.zeros((SIZE, SIZE), bool)
    w, h = rec["w_img"], rec["h_img"]
    side = max(w, h)
    ox, oy = (side - w) // 2, (side - h) // 2
    sx, sy = w / rec["w_in"], h / rec["h_in"]
    first = None
    for x1, y1, x2, y2 in rec["boxes_in"]:
        # pixels of the image given to the model -> image -> square -> 224
        X = [(min(x1, x2) * sx + ox) * SIZE / side, (max(x1, x2) * sx + ox) * SIZE / side]
        Y = [(min(y1, y2) * sy + oy) * SIZE / side, (max(y1, y2) * sy + oy) * SIZE / side]
        c0, c1 = int(np.clip(np.floor(X[0]), 0, SIZE - 1)), int(np.clip(np.ceil(X[1]), 1, SIZE))
        r0, r1 = int(np.clip(np.floor(Y[0]), 0, SIZE - 1)), int(np.clip(np.ceil(Y[1]), 1, SIZE))
        if c1 <= c0 or r1 <= r0:
            continue
        B[r0:r1, c0:c1] = True
        if first is None:
            first = (min((r0 + r1) // 2, SIZE - 1), min((c0 + c1) // 2, SIZE - 1))
    return B, first


def step_gatt(args):
    import torch
    from heatmap import load_mask, load_run, maps_for  # noqa: F401  (same functions)
    from data import build_transforms, open_image
    d = images_with_masks()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(OUT, exist_ok=True)
    for n in args.runs:
        r, cfg, model, classes = load_run(n, dev)
        tf = build_transforms(cfg["image_size"], train=False)
        maps = {}
        for p in d.itertuples():
            x = tf(open_image(os.path.join(ROOT, p.local_path), cfg["image_size"]))[None].to(dev)
            maps[p.sha256] = maps_for(model, cfg, x, classes.index(p.label))["gatt"].astype(np.float32)
        np.savez_compressed(os.path.join(OUT, f"gatt_{n}.npz"), **maps)
        print(f"run {n}: {len(maps)} gatt maps", flush=True)


def metrics(H, M, point=None):
    if point is None:
        point = np.unravel_index(H.argmax(), H.shape)
    return {"pointing": int(M[point]), "energy": float((H * M).sum() / max(H.sum(), 1e-8))}


def step_evaluate(args):
    from scipy.stats import wilcoxon
    from heatmap import load_mask
    from fusion_all import mcnemar_exact
    d = images_with_masks()
    recs = {json.loads(line)["sha256"]: json.loads(line) for line in open(os.path.join(OUT, "vlm_box.jsonl"))}
    missing = set(d.sha256) - set(recs)
    if missing:
        sys.exit(f"VLM boxes missing for {len(missing)} images: run the vlm step")
    gatt = {n: np.load(os.path.join(OUT, f"gatt_{n}.npz")) for n in args.runs}
    c = SIZE // 2
    rows, vlm_rows = [], []
    for p in d.itertuples():
        M = load_mask(os.path.join(ROOT, p.local_mask_path), SIZE)
        if M.sum() == 0:
            continue
        B, first = box_map(recs[p.sha256])
        base = dict(sha256=p.sha256, split=p.split, label=p.label, area=float(M.mean()), centre=int(M[c, c]))
        has = bool(B.any())
        vm = metrics(B.astype(float), M, first) if has else {"pointing": int(M[c, c]), "energy": float(M.mean())}
        vlm_rows.append(dict(base, n_box=len(recs[p.sha256]["boxes_in"]), without_box=not has,
                             iou=float((B & M).sum() / max((B | M).sum(), 1)),
                             coverage=float((B & M).sum() / M.sum()), area_box=float(B.mean()), **vm))
        for n in args.runs:
            G = gatt[n][p.sha256]
            rows.append(dict(base, run=n, hmap="gatt", **metrics(G, M)))
            rows.append(dict(base, run=n, hmap="vlm", **vm))
            for eps in EPS_GRID:
                C = G * (eps + (1 - eps) * B) if has else G
                rows.append(dict(base, run=n, hmap=f"gatt_x_vlm_eps{eps}", **metrics(C, M)))
    D, V = pd.DataFrame(rows), pd.DataFrame(vlm_rows)
    D.to_csv(os.path.join(OUT, "metrics_per_image.csv"), index=False)
    V.to_csv(os.path.join(OUT, "vlm_box_per_image.csv"), index=False)

    # --- eps on val (mean energy over the seeds; on a tie, the higher eps)
    ev = D[(D.split == "val") & D.hmap.str.startswith("gatt_x_vlm")].groupby("hmap").energy.mean()
    best = max(EPS_GRID, key=lambda e: (round(ev[f"gatt_x_vlm_eps{e}"], 9), e))
    comb = f"gatt_x_vlm_eps{best}"
    print("val, mean energy per eps:", {k.split("eps")[1]: round(v, 4) for k, v in ev.items()}, "-> eps", best)

    # --- tables per split (mean +- std over the seeds)
    keep = ["gatt", "vlm", comb]
    S = D[D.hmap.isin(keep)].groupby(["split", "hmap", "run"])[["pointing", "energy"]].mean()
    T = S.groupby(["split", "hmap"]).agg(["mean", "std"]).round(3)
    T.columns = [f"{a}_{b}" for a, b in T.columns]
    base_t = D[D.hmap == "gatt"].groupby(["split", "run"])[["centre", "area"]].mean().groupby("split").mean().round(3)

    # --- test: paired comparisons per seed
    tests = []
    for n in args.runs:
        g = D[(D.split == "test") & (D.run == n) & (D.hmap == "gatt")].set_index("sha256")
        for other in ("vlm", comb):
            o = D[(D.split == "test") & (D.run == n) & (D.hmap == other)].set_index("sha256").loc[g.index]
            b = int(((o.pointing == 1) & (g.pointing == 0)).sum())
            cc = int(((o.pointing == 0) & (g.pointing == 1)).sum())
            tests.append(dict(run=n, comparison=f"{other} against gatt", n=len(g),
                              energy_gatt=g.energy.mean(), energy_other=o.energy.mean(),
                              p_wilcoxon=float(wilcoxon(o.energy, g.energy).pvalue),
                              pointing_gatt=g.pointing.mean(), pointing_other=o.pointing.mean(),
                              pointing_gained=b, pointing_lost=cc, p_mcnemar=mcnemar_exact(b, cc)))
    TT = pd.DataFrame(tests)
    tc = TT[TT.comparison.str.startswith("gatt_x")]
    ok = bool(((tc.energy_other > tc.energy_gatt) & (tc.p_wilcoxon < 0.05)).all()
              and (tc.pointing_other - tc.pointing_gatt).mean() >= -0.02)
    verdict = ("improve" if ok else "do not improve")

    VS = V.groupby("split")[["without_box", "n_box", "iou", "coverage", "area_box", "energy", "pointing"]].mean().round(3)
    pd.set_option("display.width", 250)
    print(T.to_string()); print(base_t.to_string()); print(TT.round(4).to_string(index=False)); print(VS.to_string())
    print("outcome: with the second opinion the heatmaps", verdict)
    T.to_csv(os.path.join(OUT, "summary.csv"))
    TT.to_csv(os.path.join(OUT, "test_a_pairs.csv"), index=False)
    eps_txt = ", ".join(f"{k.replace('gatt_x_vlm_eps', '')}: {v:.4f}" for k, v in ev.items())
    with open(os.path.join(OUT, "SUMMARY.md"), "w") as f:
        f.write(f"# VLM localisation against gatt\n\n"
                f"eps chosen on val: {best} (mean energy per eps: {eps_txt})\n\n"
                f"Outcome on the test set: with the second opinion the heatmaps **{verdict}**.\n\n"
                f"## Mean +- std over the seeds\n\n```\n{T.to_string()}\n```\n\nBaseline (centre, area):\n\n"
                f"```\n{base_t.to_string()}\n```\n\n"
                f"## Test, paired per seed\n\n```\n{TT.round(4).to_string(index=False)}\n```\n\n"
                f"## VLM boxes\n\n```\n{VS.to_string()}\n```\n")
    figure(d, recs, gatt[args.runs[0]], best, args.runs[0])


def figure(d, recs, G, eps, run, n=8, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from data import open_image
    from heatmap import load_mask
    t = d[d.split == "test"].sample(n, random_state=seed)
    fig, ax = plt.subplots(n, 4, figsize=(10, 2.6 * n))
    for i, p in enumerate(t.itertuples()):
        img = np.asarray(open_image(os.path.join(ROOT, p.local_path), SIZE))
        M = load_mask(os.path.join(ROOT, p.local_mask_path), SIZE)
        B, _ = box_map(recs[p.sha256])
        g = G[p.sha256]
        C = g * (eps + (1 - eps) * B) if B.any() else g
        for j, (title, ov) in enumerate([("image and lesion", None), (f"gatt run {run}", g),
                                          ("VLM box", B.astype(float)), (f"gatt x VLM (eps {eps})", C)]):
            a = ax[i, j]
            a.imshow(img)
            if ov is not None:
                a.imshow(ov / max(ov.max(), 1e-8), cmap="jet", alpha=0.45)
            a.contour(M, levels=[0.5], colors="white", linewidths=1)
            a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title(title, fontsize=9)
        ax[i, 0].set_ylabel(p.label, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"examples_test_run{run}.png"), dpi=110)
    print("figure in", os.path.join(OUT, f"examples_test_run{run}.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["vlm", "gatt", "evaluate"])
    ap.add_argument("--runs", type=int, nargs="+", default=[132, 134, 159])
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"vlm": step_vlm, "gatt": step_gatt, "evaluate": step_evaluate}[a.step](a)
