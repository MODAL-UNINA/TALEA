#!/usr/bin/env python3
"""VLM referral on the diseases outside the 6: measures and reading.

    python training/second_opinion/vlm_unknown/summary.py           # real results
    python training/second_opinion/vlm_unknown/summary.py --dry-run   # synthetic VLM scores
    python training/second_opinion/vlm_unknown/summary.py --verify

Reads the E runs (CNN predictions), the new scores in run_<class_name>/second_opinion/<tag>/vlm_scores.csv and the
reused ones in reused_<class_name>.csv. Writes SUMMARY.md and per_class.csv (with --dry-run, in a temporary folder).
"""
import argparse
import hashlib
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, SO)
from prepare import REMOVED, run_e  # noqa: E402
from common import FIXED  # noqa: E402

TAG = "Qwen2.5-VL-7B-Instruct_prompt-v2"
THRESHOLD_DU, THRESHOLD_DK = 0.10, 0.05


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def auroc(pos, neg):
    """P(score of an unknown image > score of a known one), ties = 1/2."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    allv = np.concatenate([pos, neg])
    r = pd.Series(allv).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def conf(df):
    return df[[c for c in df.columns if c.startswith("p_")]].max(1).to_numpy()


def scores_actual(removed):
    f = os.path.join(HERE, f"run_{removed}", "second_opinion", TAG, "vlm_scores.csv")
    if not os.path.exists(f):
        return None
    S = pd.read_csv(f)
    R = pd.read_csv(os.path.join(HERE, f"reused_{removed}.csv"))
    cols = ["sha256", "vlm_top", "p_vlm_none", "p_vlm_not_assessable", "mass_letters"]
    return pd.concat([S[cols].assign(origin="new"), R[cols].assign(origin="riusato")], ignore_index=True)


def scores_fake(U, T, rng):
    rows = []
    for X in (U, T):
        for s in X.sha256:
            p = rng.dirichlet(np.ones(5) * 0.5)
            top = ["none", "not_assessable", "a", "b", "c"][int(p.argmax())]
            rows.append(dict(sha256=s, vlm_top=top, p_vlm_none=p[0], p_vlm_not_assessable=p[1], mass_letters=1.0,
                              origin="fake"))
    return pd.DataFrame(rows).drop_duplicates("sha256")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        for t in REMOVED:
            f = os.path.join(HERE, f"run_{t}", "second_opinion", TAG, "vlm_scores.csv")
            n = len(pd.read_csv(os.path.join(HERE, f"run_{t}", "eval_test", "predictions.csv")))
            print(f"{t}: {'ready' if os.path.exists(f) else 'missing'} ({n} images to score)")
        return
    rng = np.random.default_rng(0)
    out = tempfile.mkdtemp(prefix="vlm_unknown_dry_run_") if args.dry_run else HERE
    rows, all_U, all_T, accepted = [], [], [], []
    for removed in REMOVED:
        d = run_e(removed)
        V, T, U = (pd.read_csv(os.path.join(d, f"eval_{s}", "predictions.csv")) for s in ("val", "test", "excluded"))
        threshold = float(np.percentile(conf(V), 5))
        S = scores_fake(U, T, rng) if args.dry_run else scores_actual(removed)
        if S is None:
            raise SystemExit(f"VLM scores missing for {removed} (see --verify)")
        assert not S.sha256.duplicated().any()
        X = {}
        for name, df, c in (("U", U, U.confidence.to_numpy()), ("T", T, conf(T))):
            m = df[["sha256", "label", "host", "pred"]].assign(conf=c).merge(S, on="sha256", how="left")
            assert m.vlm_top.notna().all(), f"scores missing for {removed}/{name}"
            m["rif_cnn"] = m.conf < threshold
            m["rif_vlm"] = m.vlm_top.isin(FIXED)
            m["rif_sis"] = m.rif_cnn | m.rif_vlm
            m["s_vlm"] = m.p_vlm_none.fillna(0) + m.p_vlm_not_assessable.fillna(0)
            m["removed"] = removed
            X[name] = m
        u, t = X["U"], X["T"]
        r = dict(class_removed=removed, run_e=os.path.basename(d), unknown=len(u), note=len(t), threshold=threshold,
                 auroc_cnn=auroc(1 - u.conf, 1 - t.conf), auroc_vlm=auroc(u.s_vlm, t.s_vlm),
                 mass_min=float(min(u.mass_letters.min(), t.mass_letters.min())))
        for k in ("cnn", "vlm", "sis"):
            r[f"U_referred_{k}"] = u[f"rif_{k}"].mean()
            r[f"T_referred_{k}"] = t[f"rif_{k}"].mean()
        acc = u[~u.rif_sis]
        r["accepted_as_cnn"] = ",".join(f"{p}:{v}" for p, v in acc.pred.value_counts().items())
        r["accepted_as_vlm"] = ",".join(f"{p}:{v}" for p, v in acc.vlm_top.value_counts().items())
        rows.append(r)
        all_U.append(u)
        all_T.append(t)
        accepted.append(acc)
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(out, "per_class.csv"), index=False)
    U, T = pd.concat(all_U, ignore_index=True), pd.concat(all_T, ignore_index=True)

    def w(mask):
        k, n = int(mask.sum()), len(mask)
        lo, hi = wilson(k, n)
        return k, n, k / n, lo, hi

    du = w(U.rif_vlm & ~U.rif_cnn)
    dk = w(T.rif_vlm & ~T.rif_cnn)
    if du[3] > THRESHOLD_DU:
        outcome = "the VLM adds a useful referral" if dk[4] < THRESHOLD_DK else "the VLM adds a referral, but a costly one"
    elif du[4] < THRESHOLD_DU:
        outcome = "the VLM does not add a useful referral"
    else:
        outcome = "cannot be told"

    fq = lambda t: f"{t[2]:.3f} [{t[3]:.3f}, {t[4]:.3f}] ({t[0]}/{t[1]})"  # noqa: E731
    md = [f"# VLM referral on the diseases outside the 6{' (DRY RUN, synthetic scores)' if args.dry_run else ''}", "",
          f"Computed on {time.strftime('%d/%m/%Y %H:%M')}. "
          f"Unknown {len(U)}, known {len(T)} (summed over the 6 E runs).", "",
          f"**Outcome: {outcome}.**", "",
          f"- ΔU, unknown images referred only by the VLM: {fq(du)} (threshold {THRESHOLD_DU})",
          f"- ΔK, known images referred only by the VLM: {fq(dk)} (threshold {THRESHOLD_DK})", "",
          "Summing the 6 removed classes [Wilson]:", "", "```"]
    tab = pd.DataFrame({k: {"unknown referred": fq(w(U[f"rif_{c}"])), "known referred": fq(w(T[f"rif_{c}"]))}
                        for k, c in (("CNN", "cnn"), ("VLM", "vlm"), ("CNN or VLM", "sis"))}).T
    md += [tab.to_string(), "```", "", "Per removed class:", "", "```"]
    vis = P[["class_removed", "unknown", "note", "auroc_cnn", "auroc_vlm", "U_referred_cnn", "U_referred_vlm",
             "U_referred_sis", "T_referred_cnn", "T_referred_vlm", "T_referred_sis"]]
    md += [vis.round(3).to_string(index=False), "```", "",
           "Unknown images accepted by the system: class given by the CNN and answer of the VLM:", ""]
    md += [f"- {r.class_removed}: CNN {r.accepted_as_cnn or '—'}; VLM {r.accepted_as_vlm or '—'}"
           for r in P.itertuples()]
    md += ["", f"Minimum mass on the letters: {P.mass_min.min():.3f}. New scores for the unknown images and for the "
           "known ones with a host that can have the removed class; for the other known images, scores of the folds."]
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
