#!/usr/bin/env python3
"""Analysis of the replication on the AGRIFOLD data. Can be run on synthetic
predictions (--dry-run) before the runs finish. CPU only; it does not write into the run folders.

Measures and tests of the CV (cv_runs/summary.py), with the AGRIFOLD classes: paired bootstrap stratified
by class, 10 000 resamples, seed 0, each image a group (split by photo); exact McNemar on the images
of the rare classes (rust, early_blight, black_rot).

Operational choices:
- Replication: unweighted mean of the per-client accuracies, last round (last.pt), SCAFFOLD - FedAvg > 0 = "replicated
  in form". If the evaluation of last.pt is missing, the checkpoint selected on val is used and this is stated.
- A1: comparison on the checkpoints selected on val, as in the CV (summary_a1.py); traffic per client up to the best
  round = MB per transfer x rounds (x2 for SCAFFOLD), VGG16-ECA 537 MB, DINOv2 88 MB.
- A3: exact copies with the AGRIFOLD split = test images (30%, random_state 42 on the sorted raw files, per
  client, class and crop) with the same SHA-256 as a train image of the same client.

Usage, from the repository root:  python training/agrifold/summary_agrifold.py [--dry-run] [--verify]"""
import argparse
import glob
import hashlib
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
RUNS = os.path.join(TRAINING, "runs")
ROOT = os.environ.get("AGRIFOLD_DATA", "agrifold_data")
sys.path[:0] = [os.path.join(TRAINING, "cv_runs"), HERE]
import summary as rp  # noqa: E402

CLASSES = ["healthy", "late_blight", "early_blight", "bacterial_spot", "powdery_mildew", "black_rot", "rust",
          "brown_spot", "yellow", "mosaic"]
RARE = ["rust", "early_blight", "black_rot"]
SMALL = ["c02_potato_leaf", "c04_tomato_leaves", "c09_jmuben3"]
rp.CLASSES, rp.K, rp.RARE = CLASSES, len(CLASSES), RARE
CONFIG = {  # name in the summary -> (arch, run name)
    "VGG16-ECA FedAvg, AGRIFOLD recipe": ("vgg16_eca", "ag_vgg_fedavg_ricettaA"),
    "VGG16-ECA SCAFFOLD, AGRIFOLD recipe": ("vgg16_eca", "ag_vgg_scaffold_ricettaA"),
    "VGG16-ECA FedAvg, ottimizzata": ("vgg16_eca", "ag_vgg_fedavg_ott"),
    "VGG16-ECA SCAFFOLD, ottimizzata": ("vgg16_eca", "ag_vgg_scaffold_ott"),
    "DINOv2 FedAvg, ottimizzata": ("dinov2_vits14", "ag_dino_fedavg_ott"),
    "DINOv2 SCAFFOLD, ottimizzata": ("dinov2_vits14", "ag_dino_scaffold_ott"),
}
MB = {"vgg16_eca": 537, "dinov2_vits14": 88}
# Table 3 of AGRIFOLD, accuracy (%) per client: FedAvg with batch 128 and SCAFFOLD
TAB3 = pd.DataFrame({"n_agrifold": range(1, 13),
                     "FedAvg (b128)": [98.79, 94.62, 88.80, 25.17, 49.05, 59.60, 90.50, 96.72, 92.77, 60.21, 82.69, 54.23],
                     "SCAFFOLD": [99.21, 98.46, 97.55, 72.03, 72.71, 97.60, 99.00, 99.67, 99.76, 99.59, 99.5, 87.73]})
rp.COMPARISONS = [("DINOv2 SCAFFOLD, ottimizzata", "DINOv2 FedAvg, ottimizzata"),
                ("VGG16-ECA SCAFFOLD, ottimizzata", "VGG16-ECA FedAvg, ottimizzata"),
                ("VGG16-ECA SCAFFOLD, AGRIFOLD recipe", "VGG16-ECA FedAvg, AGRIFOLD recipe"),
                ("VGG16-ECA SCAFFOLD, ottimizzata", "VGG16-ECA SCAFFOLD, AGRIFOLD recipe"),
                ("DINOv2 SCAFFOLD, ottimizzata", "VGG16-ECA SCAFFOLD, ottimizzata")]


def test_set():
    M = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(ROOT, "c*_manifest.csv")))],
                  ignore_index=True)
    S = pd.read_csv(os.path.join(HERE, "split_cap1000.csv")).set_index("sha256").split
    M["split"] = M.sha256.map(S)
    A = M[M.split == "test"].rename(columns={"reviewed_disease": "label"}).reset_index(drop=True)
    A["split_group"] = A.sha256
    return A[["sha256", "label", "client", "n_agrifold", "host", "pv_original", "split_group"]]


def run_dir(arch, name):
    d = [x for x in glob.glob(os.path.join(RUNS, f"*_{arch}_{name}"))
         if os.path.exists(os.path.join(x, "eval_test", "predictions.csv"))]
    assert len(d) <= 1, d
    return d[0] if d else None


def read(A, d, below=""):
    p = os.path.join(d, below, "eval_test", "predictions.csv")
    if not os.path.exists(p):
        return None
    t = pd.read_csv(p, usecols=["sha256", "label", "pred"]).set_index("sha256")
    assert set(t.index) == set(A.sha256), p
    assert (t.label.loc[A.sha256].to_numpy() == A.label.to_numpy()).all(), p
    return t.pred


def info(d, arch):
    h = pd.read_csv(os.path.join(d, "history.csv"))
    best = h.loc[h.val_loss.idxmin()]
    strat = "scaffold" if "scaffold" in os.path.basename(d) else "fedavg"
    return dict(best=int(best.epoch), done=len(h),
                traffic_gb=MB[arch] * (2 if strat == "scaffold" else 1) * int(best.epoch) / 1000)


def fake(A):
    rng = np.random.default_rng(3)
    y = A.label.to_numpy()
    P, L = {}, {}
    for name in CONFIG:
        err = (0.04 if "SCAFFOLD" in name else 0.08) * np.where(np.isin(y, RARE), 3, 1)
        p = np.where(rng.random(len(A)) < err, "healthy", y)
        p[(y == "healthy") & (rng.random(len(A)) < 0.03)] = "yellow"
        P[name] = pd.Series(p, index=A.sha256)
        if "AGRIFOLD" in name:
            L[name] = P[name]
    I = {n: dict(best=40, done=100, traffic_gb=10.0) for n in CONFIG}
    return P, L, I


def copies_split_agrifold():
    """Exact copies between train and test with the AGRIFOLD split on the raw files (70/30, random_state 42)."""
    from sklearn.model_selection import train_test_split

    import make_manifest_agrifold as C
    rows = []
    for n, (client, _, _, cart) in C.HMAP.items():
        for rel, class_name, crop in (C.folders_pv(ROOT) if cart is None else cart):
            fs = sorted(f for f in os.listdir(os.path.join(ROOT, rel)) if f.lower().endswith(C.EST))
            rows += [dict(client=client, label=class_name, host=crop, path=os.path.join(ROOT, rel, f)) for f in fs]
    D = pd.DataFrame(rows)
    D["sha256"] = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in D.path]
    out = []
    for client, g in D.groupby("client"):
        tr, te = [], []
        for _, h in g.groupby(["label", "host"]):
            a, b = train_test_split(list(h.sha256), train_size=0.7, random_state=42)
            tr += a
            te += b
        k = int(pd.Series(te).isin(set(tr)).sum())
        out.append(dict(client=client, images=len(g), test=len(te), test_with_copy_in_train=k,
                        share=k / len(te)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    A = test_set()
    if a.dry_run:
        P, L, I = fake(A)
    else:
        P, L, I = {}, {}, {}
        for name, (arch, run) in CONFIG.items():
            d = run_dir(arch, run)
            if d is None:
                continue
            P[name] = read(A, d)
            I[name] = info(d, arch)
            if "AGRIFOLD" in name and read(A, d, "last_round") is not None:
                L[name] = read(A, d, "last_round")
    if a.verify:
        for name in CONFIG:
            print(f"{name}: {'ready' if name in P else 'missing'}"
                  + (f", last round {'ready' if name in L else 'missing'}" if "AGRIFOLD" in name else ""))
        return
    out = tempfile.mkdtemp(prefix="agrifold_dry_run_") if a.dry_run else HERE
    md = [f"# Replication on the AGRIFOLD data: summary{' (DRY RUN, synthetic data)' if a.dry_run else ''}", "",
          f"Computed on {time.strftime('%d/%m/%Y %H:%M')}. Test: {len(A)} images, "
          f"{int(A.label.isin(RARE).sum())} of the rare classes ({', '.join(RARE)}). Configurations ready: "
          f"{len(P)} of {len(CONFIG)}.", ""]

    # ---- metrics, recall, comparisons (functions of the CV)
    met, rec, dif = rp.analyse(A, P, md, "Test of the split (cap 1000 on train)") if P else (None, None, pd.DataFrame())
    if P:
        met.to_csv(os.path.join(out, "metrics.csv"), index=False)
        rec.to_csv(os.path.join(out, "recall_classes.csv"), index=False)
        dif.to_csv(os.path.join(out, "differences.csv"), index=False)

    # ---- 1. replication
    md += ["## 1. Replication (descriptive)", ""]
    per_client = []
    for name, p in P.items():
        for below, series in (("val", p), ("last round", L.get(name))):
            if series is None:
                continue
            ok = series.loc[A.sha256].to_numpy() == A.label.to_numpy()
            for (c, n), g in A.assign(ok=ok).groupby(["client", "n_agrifold"]):
                per_client.append(dict(config=name, checkpoint=below, client=c, n_agrifold=n, n=len(g),
                                       acc=100 * g.ok.mean()))
    pc = pd.DataFrame(per_client)
    if len(pc):
        pc.to_csv(os.path.join(out, "per_client.csv"), index=False)
    fa, sc = "VGG16-ECA FedAvg, AGRIFOLD recipe", "VGG16-ECA SCAFFOLD, AGRIFOLD recipe"
    if fa in P and sc in P:
        ck = "last round" if fa in L and sc in L else "val"
        t = pc[(pc.checkpoint == ck) & pc.config.isin([fa, sc])].pivot(index=["n_agrifold", "client"], columns="config",
                                                                         values="acc").reset_index()
        t = t.merge(TAB3, on="n_agrifold")
        t["Δ FedAvg"] = t[fa] - t["FedAvg (b128)"]
        t["Δ SCAFFOLD"] = t[sc] - t["SCAFFOLD"]
        d_our = t[sc].mean() - t[fa].mean()
        d_paper = t["SCAFFOLD"].mean() - t["FedAvg (b128)"].mean()
        md += [f"Checkpoint: {'last round (last.pt), as in the paper' if ck == 'last round' else 'selected on val (last.pt missing)'}.",
               "", "```", t.round(2).to_string(index=False), "```", "",
               f"**Replication {'successful' if d_our > 0 else 'not successful'} in form:** SCAFFOLD − FedAvg in the "
               f"unweighted mean of the per-client accuracies {d_our:+.1f} points (paper, same clients: "
               f"{d_paper:+.1f}).",
               f"Clients more than 10 points away from Table 3: FedAvg "
               f"{', '.join(t.client[t['Δ FedAvg'].abs() > 10]) or 'none'}; SCAFFOLD "
               f"{', '.join(t.client[t['Δ SCAFFOLD'].abs() > 10]) or 'none'}.", ""]
    else:
        md += ["Pending.", ""]

    # ---- 2. A2
    md += ["## 2. A2 on the second test bed", ""]
    r = dif[dif.comparison == f"{rp.COMPARISONS[0][0]} − {rp.COMPARISONS[0][1]}"] if len(dif) else dif
    if len(r):
        r = r.iloc[0]
        c1 = r.d_bacc_lo > 0
        c2 = r.p_mcnemar_rare < 0.05 and r.rare_only_first > r.rare_only_second
        outcome = "confirmed" if c1 and c2 else "partial" if c1 or c2 else "not confirmed"
        md += [f"**A2 (DINOv2, SCAFFOLD against FedAvg): {outcome}.** Balanced {r.d_bacc:+.3f} [{r.d_bacc_lo:+.3f}, "
               f"{r.d_bacc_hi:+.3f}]; accuracy {r.d_acc:+.3f} [{r.d_acc_lo:+.3f}, {r.d_acc_hi:+.3f}]; rare classes "
               f"{r.rare_only_first} correct only with SCAFFOLD, {r.rare_only_second} only with FedAvg, McNemar p = "
               f"{r.p_mcnemar_rare:.4f}. The other comparisons are in the table of differences above.", ""]
        for x, y in rp.COMPARISONS[:3]:
            if x in P and y in P:
                q = pc[(pc.checkpoint == "val") & pc.config.isin([x, y])].pivot(index="client", columns="config",
                                                                                 values="acc")
                q["Δ"] = q[x] - q[y]
                q.index = [f"{c}{' (small)' if c in SMALL else ''}" for c in q.index]
                md += [f"Accuracy per client (%), {x} against {y}:", "", "```", q.round(1).to_string(), "```", ""]
    else:
        md += ["Pending.", ""]

    # ---- 3. A1
    md += ["## 3. A1 on the second test bed (descriptive)", ""]
    if I:
        md += ["Best round, rounds run and traffic per client up to the best round (GB):", "", "```",
               pd.DataFrame(I).T.to_string(), "```", ""]
    # ---- 4. A3
    md += ["## 4. A3 on the second test bed (descriptive)", ""]
    if not a.dry_run:
        cp = copies_split_agrifold()
        cp.to_csv(os.path.join(out, "copies_split_agrifold.csv"), index=False)
        md += ["Test images with an exact copy in train when split as in AGRIFOLD (raw files, 70/30 by photo):",
               "", "```", cp.round(3).to_string(index=False), "```", ""]
    k = "DINOv2 SCAFFOLD, ottimizzata"
    if k in P:
        pv = A[A.client == "c01_plantvillage"]
        ok = P[k].loc[pv.sha256].to_numpy() == pv.label.to_numpy()
        for orig, name in ((True, "original"), (False, "augmented")):
            s = ok[pv.pv_original.to_numpy() == orig]
            lo, hi = rp.wilson(int(s.sum()), len(s))
            md.append(f"PlantVillage, {name} test images: accuracy {s.mean():.3f} [{lo:.3f}, {hi:.3f}] "
                      f"on {len(s)} ({k}).")
        md.append("")
    with open(os.path.join(out, "SUMMARY.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    if a.dry_run:
        print(f"\n(dry run: files in {out})")


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main()
