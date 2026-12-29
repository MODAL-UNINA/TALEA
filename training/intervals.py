"""Bootstrap confidence intervals on the test set of the fixed split.

    python3 training/intervals.py      # CPU only, reads predictions already saved

Bootstrap stratified by class on the 444 images of the test set of the fixed split, 10 000 resamples, 95% percentile.
For each configuration the metric of a resample is the mean over the 3 seeds on the same images. Per-class recall
with Wilson (recall averaged over the seeds, n = images of the class). Paired differences with the same resamples.
"""
import glob, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
OUT = os.path.join(HERE, "ic")
B, SEED = 10_000, 0
CLASSES = ["healthy", "brown_rot", "leaf_curl", "scab", "sharka", "psa", "brown_spot"]
V1 = pd.read_csv(glob.glob(f"{RUNS}/old_9client/017_*/eval_test/predictions.csv")[0], usecols=["sha256", "label"])
TAG = "Qwen2.5-VL-7B-Instruct_prompt-v2_fusion-all_images"
CHOSEN = "DINOv2 + SCAFFOLD (chosen)"

CONF = {  # name -> list of (file, prediction column)
    CHOSEN: [132, 134, 159],
    "ConvNeXt + SCAFFOLD + FedNova": [270, 272, 274],
    "ConvNeXt + SCAFFOLD": [130, 131, 166],
    "VGG16-ECA + SCAFFOLD + FedNova": [276, 278, 280],
    "VGG16-ECA + SCAFFOLD": [174, 175, 182],
    "DINOv2 + FedAvg": [169, 177, 178],
    "DINOv2 centralised, same recipe (SGD 5e-5)": [183, 184, 185],
    "DINOv2 centralised, AdamW 1e-5": [85, 86, 87],
}
ORIGINS = {k: [(glob.glob(f"{RUNS}/{n:03d}_*/eval_test/predictions.csv")[0], "pred") for n in v] for k, v in CONF.items()}
ORIGINS["DINOv2 + SCAFFOLD + TTA fs8"] = [
    (glob.glob(f"{HERE}/tta/runs/{n}_*_tta-fs8/eval_test/predictions.csv")[0], "pred") for n in CONF[CHOSEN]]
ORIGINS["VLM fusion without TTA"] = [
    (glob.glob(f"{RUNS}/{n}_*/second_opinion/{TAG}/decisions.csv")[0], "fusion") for n in CONF[CHOSEN]]
ORIGINS["VLM fusion with TTA (proposed method)"] = [
    (glob.glob(f"{HERE}/tta/runs/{n}_*_tta-fs8/second_opinion/{TAG}/decisions.csv")[0], "fusion")
    for n in CONF[CHOSEN]]
COMPARISONS = [(k, CHOSEN) for k in CONF if k != CHOSEN] + [
    ("DINOv2 + SCAFFOLD + TTA fs8", CHOSEN),
    ("VLM fusion with TTA (proposed method)", "DINOv2 + SCAFFOLD + TTA fs8"),
    ("VLM fusion with TTA (proposed method)", "VLM fusion without TTA")]

y = V1.label.map(CLASSES.index).to_numpy()
K = len(CLASSES)
PRESENT = [c for c in range(K) if (y == c).any()]


def predictions(path, col):
    d = pd.read_csv(path)
    if "split" in d.columns:
        d = d[d.split == "test"]
    d = d.drop_duplicates("sha256").set_index("sha256")
    assert set(V1.sha256) <= set(d.index), path
    return d.loc[V1.sha256, col].map(CLASSES.index).to_numpy()


def weights():
    """B x N matrix: how many times each image enters each resample stratified by class."""
    rng = np.random.default_rng(SEED)
    W = np.zeros((B, len(y)), dtype=np.int32)
    for c in PRESENT:
        ix = np.flatnonzero(y == c)
        W[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=B)
    return W


def metrics(W, p):
    """Metrics for each row of W (W = 1 on all images gives the observed value)."""
    n_true = np.stack([W[:, y == c].sum(1) for c in PRESENT], 1).astype(float)
    tp = np.stack([W[:, (y == c) & (p == c)].sum(1) for c in PRESENT], 1).astype(float)
    n_pred = np.stack([W[:, p == c].sum(1) for c in PRESENT], 1).astype(float)
    rec = tp / n_true
    f1 = np.where(n_pred + n_true > 0, 2 * tp / np.maximum(n_pred + n_true, 1), 0)
    return dict(acc=(W * (p == y)).sum(1) / W.sum(1), bacc=rec.mean(1), f1=f1.mean(1),
                healthy_wrong=(W * ((y == 0) & (p != 0))).sum(1).astype(float))


def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def main():
    os.makedirs(OUT, exist_ok=True)
    W = weights()
    one = np.ones((1, len(y)), dtype=np.int32)
    P = {k: [predictions(*s) for s in v] for k, v in ORIGINS.items()}
    boot, oss, rows, rc = {}, {}, [], []
    for k, ps in P.items():
        per_seed = [metrics(W, p) for p in ps]
        boot[k] = {m: np.mean([d[m] for d in per_seed], 0) for m in per_seed[0]}
        os_seed = [{m: v[0] for m, v in metrics(one, p).items()} for p in ps]
        oss[k] = {m: np.mean([d[m] for d in os_seed]) for m in os_seed[0]}
        for m in boot[k]:
            lo, hi = np.percentile(boot[k][m], [2.5, 97.5])
            rows.append(dict(configuration=k, metric=m, value=oss[k][m], ic_lo=lo, ic_hi=hi,
                              sd_seed=np.std([d[m] for d in os_seed], ddof=1)))
        for c in PRESENT:
            n = int((y == c).sum())
            r = np.mean([((p == c) & (y == c)).sum() / n for p in ps])
            lo, hi = wilson(r, n)
            rc.append(dict(configuration=k, class_name=CLASSES[c], n=n, recall=r, wilson_lo=lo, wilson_hi=hi))
    D = []
    for a, b in COMPARISONS:
        for m in ("acc", "bacc", "f1", "healthy_wrong"):
            d = boot[a][m] - boot[b][m]
            lo, hi = np.percentile(d, [2.5, 97.5])
            blo, bhi = np.percentile(d, [100 * 0.05 / 60, 100 - 100 * 0.05 / 60])  # Bonferroni over 30, two-sided
            D.append(dict(comparison=f"{a} − {b}", metric=m, difference=oss[a][m] - oss[b][m], ic_lo=lo, ic_hi=hi,
                          supported=bool(lo > 0 or hi < 0),
                          supported_bonferroni=bool((blo > 0 or bhi < 0) and m != "healthy_wrong")))
    I, RC, DF = pd.DataFrame(rows), pd.DataFrame(rc), pd.DataFrame(D)
    I.round(4).to_csv(f"{OUT}/intervals.csv", index=False)
    RC.round(4).to_csv(f"{OUT}/recall_classes.csv", index=False)
    DF.round(4).to_csv(f"{OUT}/differences.csv", index=False)

    fm = lambda r, d=3: f"{r.value:.{d}f} [{r.ic_lo:.{d}f}, {r.ic_hi:.{d}f}]"
    tab = I.assign(s=[fm(r, 1 if r.metric == "healthy_wrong" else 3) for r in I.itertuples()]).pivot(
        index="configuration", columns="metric", values="s").loc[list(P)][["acc", "bacc", "f1", "healthy_wrong"]]
    rct = RC.assign(s=[f"{r.recall:.2f} [{r.wilson_lo:.2f}, {r.wilson_hi:.2f}]" for r in RC.itertuples()]).pivot(
        index="configuration", columns="class_name", values="s").loc[list(P)][[CLASSES[c] for c in PRESENT]]
    dft = DF.assign(s=[f"{r.difference:+.3f} [{r.ic_lo:+.3f}, {r.ic_hi:+.3f}]{' *' if r.supported else ''}"
                       f"{'*' if r.supported_bonferroni else ''}" for r in DF.itertuples()]).pivot(
        index="comparison", columns="metric", values="s")[["acc", "bacc", "f1", "healthy_wrong"]]
    dft = dft.loc[[f"{a} − {b}" for a, b in COMPARISONS]]
    pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 80)
    text = [f"# Bootstrap confidence intervals on the test set of the fixed split "
             f"({pd.Timestamp.now():%d/%m/%Y %H:%M})", "",
             f"{len(y)} images, bootstrap stratified by class, {B} resamples, 95% percentile; mean over the 3 "
             "seeds. Per-class recall with Wilson.", "", "## Metrics (value [95% CI])", "", "```", tab.to_string(),
             "```", "", "## Per-class recall (Wilson 95%)", "", "```", rct.to_string(), "```", "",
             "## Paired differences (first − second, [95% CI]; * 95% CI excludes 0, ** also with Bonferroni over 30)",
             "", "```", dft.to_string(), "```"]
    open(f"{OUT}/SUMMARY.md", "w").write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
