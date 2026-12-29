#!/usr/bin/env python3
"""Summary of seeds 1 and 2 on the folds for ConvNeXt-Tiny and VGG16-ECA.

    python training/cv_seed_backbone/summary_backbone.py             # CPU only, with all 40 runs finished
    python training/cv_seed_backbone/summary_backbone.py --verify  # runs found, recipes, seed 42 against the CV
    python training/cv_seed_backbone/summary_backbone.py --dry-run     # dry run of the code on synthetic predictions

Uses the functions of cv_seed/summary_seed.py (same seed analysis as for DINOv2)
and of cv_runs/summary.py, which it does not modify: same group resamples as the CV.
Writes SUMMARY.md, per_seed.csv, differences.csv, per_run.csv and networks.csv in this folder.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TRAINING, "cv_runs"))
sys.path.insert(0, os.path.join(TRAINING, "cv_seed"))
import summary as cv  # noqa: E402
import summary_seed as rs  # noqa: E402

RUNS, SEEDS, METHODS = rs.RUNS, rs.SEEDS, rs.METHODS
NETWORKS = {"convnext_tiny": ("ConvNeXt", "3e-4"), "vgg16_eca": ("VGG16-ECA", "1e-3")}  # name as in the CV, lr
DINO = ("dinov2_vits14", "5e-5")


def check_recipe(d, d42, seed, k):
    """Like summary_seed.check_recipe (config.json equal to that of seed 42 on the same fold, apart from name,
    folder and seed), but accepts in `fl` the label `scaffold_cv_update`, which train_federated.py writes into the
    config: it must be `w_total`. Same treatment as in loss_weights/summary_weights.py."""
    c, c0 = (json.load(open(os.path.join(x, "config.json"))) for x in (d, d42))
    assert c["seed"] == seed and c["split_file"] == f"training/cv/fold{k}.csv", d
    different = []
    for key in sorted(set(c) | set(c0)):
        if key in rs.DIFFERENT:
            continue
        if key not in c0:
            if c[key] not in (None, 0):
                different.append(key)
        elif key == "fl":
            fl, fl0 = dict(c["fl"]), dict(c0["fl"])
            n = fl0["clients"] if isinstance(fl0["clients"], int) else len(fl0["clients"])
            if fl.pop("clients_per_round", n) != n:
                different.append("fl.clients_per_round")
            if fl.pop("scaffold_cv_update", "w_total") != "w_total":
                different.append("fl.scaffold_cv_update")
            fl0.pop("clients_per_round", None), fl0.pop("scaffold_cv_update", None)
            if fl != fl0:
                different.append("fl")
        elif c.get(key) != c0[key]:
            different.append(key)
    assert not different, f"{d}: recipe differs from seed 42 in {different}"


rs.check_recipe = check_recipe  # summary_seed.read uses this one


def folder_of(arch, lr):
    """Like summary_seed.folder, for another network: finished run for fold, method and seed, or None."""
    def folder(k, strat, seed):
        name = "cv" if seed == 42 else "cvseed"
        pat = f"*_{arch}_{name}_f{k}_{strat}_lr{lr}_seed{seed}"
        d = [x for x in glob.glob(os.path.join(RUNS, pat))
             if os.path.exists(os.path.join(x, "eval_test", "predictions.csv"))]
        assert len(d) <= 1, f"more than one finished run for {pat}: {d}"
        return d[0] if d else None
    return folder


def collect(A, arch, lr, verify=False, label=""):
    """Predictions {(method, seed): Series} and rows per run of one network, with the checks of summary_seed."""
    rs.folder = folder_of(arch, lr)  # summary_seed.read finds the runs with this function
    P, rows = {}, []
    for strat in METHODS:
        for s in SEEDS:
            if verify:
                found = [k for k in range(5) if rs.folder(k, strat, s)]
                for k in found:
                    if s != 42:
                        rs.check_recipe(rs.folder(k, strat, s), rs.folder(k, strat, 42), s, k)
                print(f"{label} {METHODS[strat]} seed {s}: finished folds {found}, recipes checked")
                if s != 42:
                    continue
            p, r = rs.read(A, strat, s)
            rows += r
            if p is not None:
                P[(strat, s)] = p
    return P, rows


def check_42(dif, name):
    """Seed 42 must reproduce the CV numbers for this network (same predictions, same resamples)."""
    cvd = pd.read_csv(os.path.join(cv.CV, "differences.csv"))
    r = cvd[(cvd.subset == rs.SUBSET_CV) & (cvd.comparison == f"{name} SCAFFOLD − {name} FedAvg")]
    assert len(r) == 1, name
    m = dif[(dif.kind == "methods") & (dif.seed == 42)].iloc[0]
    for c in rs.FIELDS_42:
        assert abs(float(r.iloc[0][c]) - float(m[c])) < 1e-9, (name, c, r.iloc[0][c], m[c])


def networks_a_comparison(A, PS):
    """PS: {(network name, seed): Series}, SCAFFOLD only. DINOv2 minus each other network, per seed and as the mean
    over the common seeds (in each resample, the mean of the differences). Descriptive."""
    y = A.label.map(cv.CLASSES.index).to_numpy()
    g, G, W = cv.weights_groups(A.split_group.to_numpy(), y, np.random.default_rng(cv.SEED))
    rare = np.isin(y, [cv.CLASSES.index(c) for c in cv.RARE])
    X = {k: v.loc[A.sha256].map(cv.CLASSES.index).to_numpy() for k, v in PS.items()}
    Bt = {k: cv.boot(g, G, W, y, p) for k, p in X.items()}  # (accuracy, balanced accuracy) per resample
    rows = []
    for name, _ in NETWORKS.values():
        Da, Db, pa, pb = [], [], [], []
        for s in SEEDS:
            if ("DINOv2", s) not in X or (name, s) not in X:
                continue
            a, b = X[("DINOv2", s)], X[(name, s)]
            ma, mb = cv.metrics(y, a), cv.metrics(y, b)
            da, db = Bt[("DINOv2", s)][0] - Bt[(name, s)][0], Bt[("DINOv2", s)][1] - Bt[(name, s)][1]
            ok_a, ok_b = (a == y)[rare], (b == y)[rare]
            only_a, only_b = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
            rows.append({"comparison": f"DINOv2 SCAFFOLD − {name} SCAFFOLD", "seed": str(s),
                          "d_acc": ma["acc"] - mb["acc"], "d_acc_lo": cv.ic(da)[0], "d_acc_hi": cv.ic(da)[1],
                          "d_bacc": ma["bacc"] - mb["bacc"], "d_bacc_lo": cv.ic(db)[0], "d_bacc_hi": cv.ic(db)[1],
                          "rare_only_first": only_a, "rare_only_second": only_b,
                          "p_mcnemar_rare": cv.mcnemar(only_a, only_b)})
            Da.append(da), Db.append(db), pa.append(ma["acc"] - mb["acc"]), pb.append(ma["bacc"] - mb["bacc"])
        if len(Da) == len(SEEDS):
            ma_, mb_ = np.mean(Da, axis=0), np.mean(Db, axis=0)
            rows.append({"comparison": f"DINOv2 SCAFFOLD − {name} SCAFFOLD", "seed": "mean",
                          "d_acc": float(np.mean(pa)), "d_acc_lo": cv.ic(ma_)[0], "d_acc_hi": cv.ic(ma_)[1],
                          "d_bacc": float(np.mean(pb)), "d_bacc_lo": cv.ic(mb_)[0], "d_bacc_hi": cv.ic(mb_)[1],
                          "rare_only_first": np.nan, "rare_only_second": np.nan, "p_mcnemar_rare": np.nan})
    return pd.DataFrame(rows)


def row_reading(name, digest):
    fs = lambda v, lo, hi: f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"  # noqa: E731
    return (f"**{name}, reading fixed by the protocol: {digest['reading']}.** S1 (D > 0 for the three seeds): "
            f"{'yes' if digest['S1_sign'] else 'no'}. S2 (mean of the balanced accuracy differences): "
            f"{fs(digest['D_mean'], digest['D_lo'], digest['D_hi'])}, {'yes' if digest['S2'] else 'no'}. "
            f"S3 (mean of the accuracy differences on the rare classes): "
            f"{fs(digest['R_mean'], digest['R_lo'], digest['R_hi'])}, {'yes' if digest['S3'] else 'no'}.\n")


def text_networks(networks):
    if networks.empty:
        return []
    fs = lambda v, lo, hi: f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"  # noqa: E731
    t = pd.DataFrame({"diff. accuracy": [fs(*r) for r in networks[["d_acc", "d_acc_lo", "d_acc_hi"]].to_numpy()],
                      "diff. balanced": [fs(*r) for r in networks[["d_bacc", "d_bacc_lo", "d_bacc_hi"]].to_numpy()],
                      "rare: first only / second only": [
                          "" if pd.isna(a) else f"{int(a)} / {int(b)}"
                          for a, b in networks[["rare_only_first", "rare_only_second"]].to_numpy()],
                      "p McNemar (rare)": ["" if pd.isna(p) else f"{p:.4f}" for p in networks.p_mcnemar_rare]},
                     index=[f"{c}, seed {s}" for c, s in networks[["comparison", "seed"]].to_numpy()])
    return ["## Networks compared with SCAFFOLD (descriptive)\n", "DINOv2 minus the other network, per seed and as the "
            "mean over the three seeds; no fixed reading:\n", "```", t.to_string(), "```\n"]


def main():
    A = pd.read_csv(os.path.join(cv.CV, "assignment.csv"))
    dry_run, verify = "--dry-run" in sys.argv, "--verify" in sys.argv
    md, per_seed, dif, per_run, PS = [], [], [], [], {}
    if dry_run:  # synthetic predictions: SCAFFOLD errs less on the rare classes, some noise per seed
        rng = np.random.default_rng(1)
        y = A.label.to_numpy()

        def fake(err_rare):
            err = np.where(np.isin(y, cv.RARE), err_rare + rng.normal(0, 0.03), 0.05)
            return pd.Series(np.where(rng.random(len(A)) < err, "healthy", y), index=A.sha256)
        md.append("# DRY RUN with synthetic predictions\n")
        for s in SEEDS:
            PS[("DINOv2", s)] = fake(0.12)
        for name, _ in NETWORKS.values():
            P = {(strat, s): fake(e) for strat, e in (("scaffold", 0.15), ("fedavg", 0.40)) for s in SEEDS}
            rows = pd.DataFrame([{"method": METHODS[strat], "seed": s, "fold": k, "bacc": rng.normal(0.85, 0.02)}
                                  for strat in METHODS for s in SEEDS for k in range(5)])
            ps, d, digest = rs.analysis(A, P)
            md += [f"# {name}\n", row_reading(name, digest)] + rs.text(ps, d, None, rows)
            PS.update({(name, s): P[("scaffold", s)] for s in SEEDS})
        md += text_networks(networks_a_comparison(A, PS))
        print("\n".join(md))
        return

    finished = 0
    for arch, (name, lr) in NETWORKS.items():
        P, rows = collect(A, arch, lr, verify, name)
        assert ("scaffold", 42) in P and ("fedavg", 42) in P, f"{name}: the CV runs with seed 42 are missing"
        if verify:
            _, d, _ = rs.analysis(A, {k: v for k, v in P.items() if k[1] == 42})
            check_42(d, name)
            print(f"{name} seed 42: differences identical to those of the CV")
            continue
        finished += len(rows) - 10
        ps, d, digest = rs.analysis(A, P)
        check_42(d, name)
        pr = pd.DataFrame(rows)
        per_seed.append(ps.assign(network=name)), dif.append(d.assign(network=name)), per_run.append(pr.assign(network=name))
        md += [f"# {name}\n"] + ([row_reading(name, digest)] if digest else []) + rs.text(ps, d, None, pr)
        md += ["## Per run\n", "```", pr.assign(acc=pr.acc.round(3), bacc=pr.bacc.round(3)).to_string(index=False),
               "```\n"]
        PS.update({(name, s): P[("scaffold", s)] for s in SEEDS if ("scaffold", s) in P})
    if verify:
        return
    if finished < 40:
        sys.exit(f"finished runs of the new seeds: {finished} of 40; the summary needs all of them")
    Pd, _ = collect(A, *DINO)
    PS.update({("DINOv2", s): Pd[("scaffold", s)] for s in SEEDS})
    networks = networks_a_comparison(A, PS)
    head = [f"# Seeds 1 and 2 on the folds for ConvNeXt-Tiny and VGG16-ECA: summary ({time.strftime('%d/%m/%Y %H:%M')})\n",
             " SCAFFOLD versus FedAvg for each network; "
             "seed 42 from the CV (numbers identical to `cv/differences.csv`, checked) and seeds 1 and 2. The outcomes "
             "of the CV questions remain those of the CV protocol.\n"]
    md = head + md + text_networks(networks)
    pd.concat(per_seed).to_csv(os.path.join(HERE, "per_seed.csv"), index=False)
    pd.concat(dif).to_csv(os.path.join(HERE, "differences.csv"), index=False)
    pd.concat(per_run).to_csv(os.path.join(HERE, "per_run.csv"), index=False)
    networks.to_csv(os.path.join(HERE, "networks.csv"), index=False)
    with open(os.path.join(HERE, "SUMMARY.md"), "w") as fo:
        fo.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
