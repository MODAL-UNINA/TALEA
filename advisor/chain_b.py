"""Advisor: the whole B -> C chain on the real diagnoses of B (description in the README).

For each field validation and test image: state of B (accepted / uncertain, LAC prediction set with alpha 0.05
calibrated on the field validation set), answer of C (render.py, integrated regime), outcome and proposed severity.
Two chains: CNN -> C and CNN+VLM fusion -> C. Reads the runs without modifying them; writes to advisor/chain/.

Usage (sowres-train environment):
    python3 advisor/chain_b.py training/runs/017_* training/runs/018_* training/runs/019_*

On the chosen method (DINOv2 + SCAFFOLD + TTA):
    python3 advisor/chain_b.py training/tta/runs/132_*_tta-fs8 ... \
        --vlm-from-run --test-v1 training/runs/old_9client/017_*/eval_test/predictions.csv \
        --out advisor/chain_dinov2_tta --label "DINOv2 + SCAFFOLD + TTA fs8"
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "training", "second_opinion"))
sys.path.insert(0, HERE)
from common import load_predictions, run_info  # noqa: E402
from conformal import lac_threshold, possible_matrix, prob_matrix  # noqa: E402
from fuse_eval import attach_vlm  # noqa: E402

from base import Base  # noqa: E402
from render import reply  # noqa: E402

TAG = "Qwen2.5-VL-7B-Instruct_prompt-v2"
VLM_FROM = os.path.join(ROOT, "training", "runs", "017_vgg16_eca_scaffold_9client_seed42")
if not os.path.isdir(VLM_FROM):  # the 9-client runs are in runs/old_9client/
    VLM_FROM = os.path.join(ROOT, "training", "runs", "old_9client", "017_vgg16_eca_scaffold_9client_seed42")
ALPHA = 0.05
OUT = os.path.join(HERE, "chain")
SEVERE = {"sharka", "psa"}
OUTCOMES = ["correct", "referral_actual_in_subset", "referral_actual_outside", "referral_without_record",
         "error_low", "error_medium", "error_severe"]


def fused_matrix(df, classes, a):
    """Like fuse_all in fusion_all.py, but returns the whole matrix of fused probabilities."""
    P = prob_matrix(df, classes)
    V = df[["p_vlm_" + c for c in classes]].fillna(0).to_numpy(float)
    H = possible_matrix(df, classes)
    eps = 1e-6
    pc = np.where(H, P + eps, 0.0)
    pc /= pc.sum(1, keepdims=True)
    pv = np.where(H, V + eps, 0.0)
    pv /= pv.sum(1, keepdims=True)
    f = np.where(H, pc ** a * pv ** (1 - a), 0.0)
    return f / f.sum(1, keepdims=True)


def cnn_matrix(df, classes):
    P = np.where(possible_matrix(df, classes), prob_matrix(df, classes), 0.0)
    return P / np.clip(P.sum(1, keepdims=True), 1e-12, None)


def md_table(df):
    """Markdown table without tabulate (not installed in sowres-train)."""
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and math.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(out)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def severity(actual, pred, host, base):
    """Proposed severity of an accepted error (README; to be validated with the plant pathologist)."""
    if actual in SEVERE:
        return "error_severe"
    if actual == "healthy":
        return "error_low"  # unnecessary treatment
    if pred == "healthy" or pred == "sharka":
        return "error_medium"
    rv, rp = base.retrieve(host, actual), base.retrieve(host, pred)
    if rv is None or rp is None:
        return "error_medium"
    common = base.lexicon.allowed(rv) & base.lexicon.allowed(rp)
    return "error_low" if common else "error_medium"


def outcomes(df, M, classes, q, base):
    poss = possible_matrix(df, classes)
    sets = (M >= 1.0 - q) & poss
    out = []
    for i, row in enumerate(df.itertuples()):
        s = [c for c, x in zip(classes, sets[i]) if x]
        if not s:
            s = [c for c, x in zip(classes, poss[i]) if x]
        pred = classes[int(M[i].argmax())]
        if len(s) == 1:
            b = dict(status="accepted", class_name=s[0], subset=s, confidence=float(M[i].max()))
        else:
            b = dict(status="uncertain", class_name=None, subset=s, confidence=float(M[i].max()))
        c = reply(base, row.host, b, "integrato")
        if b["status"] == "uncertain":
            e = "referral_actual_in_subset" if row.label in s else "referral_actual_outside"
        elif s[0] == row.label:
            e = "referral_without_record" if c["behaviour"] == "referral_without_record" else "correct"
        else:
            e = severity(row.label, s[0], row.host, base)
        out.append(dict(sha256=row.sha256, split=row.split, local_path=row.local_path, label=row.label,
                        host=row.host, status_b=b["status"], subset=";".join(s), pred=pred,
                        conf=round(float(M[i].max()), 4), behaviour_c=c["behaviour"], outcome=e))
    return pd.DataFrame(out)


def scores_vlm(run, m, vlm_from_run):
    """VLM scores: those of run 017 (default) or those of the run named in metrics.json
    ("scores_vlm_from", looked up in training/runs/), as in the fusion."""
    if not vlm_from_run:
        return pd.read_csv(os.path.join(VLM_FROM, "second_opinion", TAG, "vlm_scores.csv"))
    da = m.get("scores_vlm_from") or os.path.basename(run)
    p = os.path.join(ROOT, "training", "runs", da, "second_opinion", TAG, "vlm_scores.csv")
    if not os.path.exists(p):
        sys.exit(f"{run}: VLM scores not found in {p}")
    return pd.read_csv(p)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--vlm-from-run", action="store_true",
                    help="VLM scores from the run in metrics.json (scores_vlm_from) instead of from run 017")
    ap.add_argument("--test-v1", default=None,
                    help="predictions.csv that defines test v1 (444): the test is counted only on those images, "
                         "the other test images go to the test_outside_v1 split")
    ap.add_argument("--out", default=None, help="output folder (default advisor/chain)")
    ap.add_argument("--label", default=None, help="description of the runs, written into the summary")
    args = ap.parse_args()
    if args.out:
        OUT = os.path.abspath(args.out)
    v1 = set(pd.read_csv(args.test_v1).sha256) if args.test_v1 else None
    base = Base(only_verified=False)
    os.makedirs(OUT, exist_ok=True)
    rows, all_items = [], []
    for run in args.runs:
        run = run.rstrip("/")
        name = os.path.basename(run)
        root, cfg, classes = run_info(run)
        if not cfg.get("host_mask"):
            sys.exit(f"{name}: the chain is defined for runs with the host constraint")
        m = json.load(open(os.path.join(run, "second_opinion", TAG + "_fusion-all_images", "metrics.json")))
        a = m["choices_on_val"]["a"]
        scores = scores_vlm(run, m, args.vlm_from_run)
        val = attach_vlm(load_predictions(run, "val", root), scores)
        test = attach_vlm(load_predictions(run, "test", root), scores)
        split_test = [("test", test)]
        if v1 is not None:
            inside = test.sha256.isin(v1)
            if inside.sum() != len(v1):
                sys.exit(f"{name}: the test contains {int(inside.sum())} images of test v1 out of {len(v1)}")
            split_test = [("test", test[inside].reset_index(drop=True)),
                          ("test_outside_v1", test[~inside].reset_index(drop=True))]
        for d, what in [(val, "val"), (test, "test")]:
            if d[["p_vlm_" + c for c in classes]].isna().all(axis=1).any():
                sys.exit(f"{name}: {what} images without VLM scores")
        vf = val[val.background == "field"].reset_index(drop=True)
        yv = vf.label.map(classes.index).to_numpy()
        for chain, fn in [("CNN", lambda d: cnn_matrix(d, classes)), ("fusion", lambda d: fused_matrix(d, classes, a))]:
            q, _ = lac_threshold(fn(vf), yv, ALPHA)
            for split, d in [("val_field", vf)] + split_test:
                e = outcomes(d, fn(d), classes, q, base)
                e.insert(0, "chain", chain)
                e.insert(0, "run", name[:3])
                all_items.append(e)
                n = len(e)
                cnt = e.outcome.value_counts()
                r = dict(run=name[:3], chain=chain, split=split, a=a if chain == "fusion" else None,
                         q=round(q, 4), n=n)
                for k in OUTCOMES:
                    r[k] = int(cnt.get(k, 0))
                gm = r["error_severe"] + r["error_medium"]
                lo, hi = wilson(gm, n)
                r["grave_o_medio_%"] = f"{100 * gm / n:.1f} [{100 * lo:.1f}-{100 * hi:.1f}]"
                r["accettate_%"] = round(100 * (e.status_b == "accepted").mean(), 1)
                rows.append(r)
    tab = pd.DataFrame(rows)
    det = pd.concat(all_items)
    tab.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    det.to_csv(os.path.join(OUT, "outcomes_per_image.csv"), index=False)

    severe = det[(det.split == "test") & (det.outcome == "error_severe")].sort_values(["run", "chain", "label"])
    md = ["# Chain B -> C: outcomes per image", "",
          ("Description in the README of advisor/."
           if not args.label else
           f"Run: {args.label}. Description in the README of advisor/. "
           "Test = test v1 if given; test_outside_v1 = the other test images."), "",
          "## Summary", "", md_table(tab), "",
          "## Main question: severe or medium accepted errors, CNN against fusion (test)", ""]
    for run in tab.run.unique():
        t = tab[(tab.run == run) & (tab.split == "test")].set_index("chain")
        g = {c: int(t.loc[c, "error_severe"] + t.loc[c, "error_medium"]) for c in ("CNN", "fusion")}
        md.append(f"- {run}: CNN {g['CNN']} (severe {int(t.loc['CNN', 'error_severe'])}), fusion {g['fusion']} "
                  f"(severe {int(t.loc['fusion', 'error_severe'])})")
    md += ["", "## Severe errors on the test (to be shown to the expert)", "",
           md_table(severe[["run", "chain", "label", "pred", "conf", "host", "local_path"]])
           if len(severe) else "(none)"]
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
