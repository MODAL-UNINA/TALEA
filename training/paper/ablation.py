#!/usr/bin/env python3
"""Single table of the federated methods on the fixed split (paper table of federated methods) and lr grid,
recomputed from the saved predictions of the runs, with these rules:
- test v1 = the 444 test images of run 017 (old_9client);
- model at the checkpoint round (best.pt, the one used by eval_test); mean and standard deviation over the seeds.
  The round and the val loss are those of the checkpoint (checkpoint.py, training rule), not of the loss minimum;
- traffic per client and per direction up to the best round: MB of the model per upload × rounds, double for SCAFFOLD
  (control variates); FedDyn, FedACG and FedNova send only the model.
Runs are grouped by configuration (not by name); groups the script cannot label are printed.
Runs of the robustness checks (name with _b2_) are left out: they have their own summary.
CCVR (post-hoc recalibration) is not a run: its rows are read from training/ccvr_exited/dinov2.
CPU only.  Usage, from the repository root:  python training/paper/ablation.py
Writes into this folder: ablazione_per_run.csv, ablazione.csv, tab_ablazione.tex."""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import checkpoint as ck

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
RUNS = os.path.join(TRAINING, "runs")
C = ["healthy", "brown_rot", "leaf_curl", "scab", "sharka", "psa", "brown_spot"]
LR = {"dinov2_vits14": 5e-5, "convnext_tiny": 3e-4, "vgg16_eca": 1e-3}  # lr chosen on the fixed split
MB = {"dinov2_vits14": 88, "convnext_tiny": 111, "vgg16_eca": 537}  # 134 289 238 parameters in float32
NAME_ARCH = {"dinov2_vits14": "DINOv2 ViT-S/14", "convnext_tiny": "ConvNeXt-Tiny", "vgg16_eca": "VGG16-ECA"}
BASE = {"fedavg": "FedAvg", "scaffold": "SCAFFOLD", "fedprox": "FedProx", "feddyn": "FedDyn", "fedacg": "FedACG"}

ref = pd.read_csv(glob.glob(os.path.join(RUNS, "old_9client", "017_*", "eval_test", "predictions.csv"))[0])
TEST_V1 = set(ref.sha256)
assert len(TEST_V1) == 444


def key(c):
    """Group configuration (everything except seed and patience) and readable label, or None if outside the ablation."""
    if (c.get("split_file") or len(c.get("classes", [])) != len(C) or not c.get("host_mask")
            or c.get("only_client") or c.get("exclude_train") or c.get("arch") not in LR):
        return None
    fl = c.get("fl") or {}
    s = fl.get("strategy") or c.get("strategy")
    if s is None:  # centralised
        return (c["arch"], "central", c["optimizer"], c["lr"], c.get("epochs")), \
            f"Centralised ({'AdamW' if c['optimizer'] == 'adamw' else 'SGD'})"
    if len(c.get("merge") or []) != 2 or len(fl.get("clients") or {}) != 10:
        return None
    nova, E = bool(c.get("nova", False)), fl.get("local_epochs", c.get("local_epochs", 5))
    sm, slr = c.get("server_momentum", 0.0) or 0.0, c.get("server_lr", 1.0) or 1.0
    aw, ll = c.get("agg_weight", "n"), c.get("local_loss", "ce")
    k = (c["arch"], s, nova, c["lr"], E, c["rounds"], aw, ll, sm, slr,
         c.get("mu") if s == "fedprox" else None, c.get("dyn_alpha") if s == "feddyn" else None,
         (c.get("acg_lambda"), c.get("acg_beta")) if s == "fedacg" else None,
         c.get("tau") if ll == "fedlc" else None, c.get("alpha") if ll == "fedrs" else None)
    if s == "fedavg":
        e = "FedNova" if nova else "FedAvg"
    elif s == "scaffold":
        e = "SCAFFOLD + FedNova" if nova else "SCAFFOLD"
    elif s == "fedprox" and not nova:
        e = f"FedProx (μ = {c['mu']:g})"
    elif s == "feddyn" and not nova:
        e = f"FedDyn (α = {c['dyn_alpha']:g})"
    elif s == "fedacg" and not nova:
        e = f"FedACG (λ = {c['acg_lambda']:g})"
    else:
        return k, None
    if aw != "n":
        e += " + √n weights"
    if ll == "fedlc":
        e += f" + FedLC (τ = {c.get('tau'):g})"
    elif ll == "fedrs":
        e += f" + FedRS (α = {c.get('alpha'):g})"
    elif ll != "ce":
        return k, None
    if sm:
        e += f" + server momentum {sm:g}" + (f" (server lr {slr:g})" if slr != 1 else "")
    if E != 5:
        e += f", E = {E}"
    return k, e


def block(k):
    arch, s = k[0], k[1]
    if s == "central":
        return "centralised"
    lr, E, rounds = k[3], k[4], k[5]
    if rounds == 100:
        return "recipe with lr 1e-4 and 100 rounds"
    if abs(lr - LR[arch]) > 1e-12:
        return "lr grid"
    return "final recipe" if E == 5 else "local epochs"


rows, unknown = [], []
for d in sorted(glob.glob(os.path.join(RUNS, "[0-9][0-9][0-9]_*"))):
    if not os.path.exists(os.path.join(d, "eval_test", "predictions.csv")):
        continue
    if "_b2_" in os.path.basename(d):  # robustness checks: own summary, and its part A repeats
        continue                       # configurations and seeds already in the table on the fixed split (337, 338)
    c = json.load(open(os.path.join(d, "config.json")))
    kk = key(c)
    if kk is None:
        continue
    k, label = kk
    if label is None:
        unknown.append(os.path.basename(d))
        continue
    h = pd.read_csv(os.path.join(d, "history.csv"))
    P = pd.read_csv(os.path.join(d, "eval_test", "predictions.csv"))
    p = P[P.sha256.isin(TEST_V1)]
    lab_ref = ref.set_index("sha256").label.loc[p.sha256].to_numpy()
    s = k[1]
    best, vl_best = ck.round_checkpoint(d)
    r = dict(block=block(k), arch=c["arch"], method=label, lr=c["lr"], E=k[4] if s != "central" else None,
             max_round=c.get("rounds") or c.get("epochs"), patience=c.get("patience"), seed=c["seed"],
             run=os.path.basename(d)[:3], best=best, done=len(h), val_loss=float(vl_best),
             n_test=len(p), labels_different_from_017=int((p.label.to_numpy() != lab_ref).sum()),
             acc=float((p.label == p.pred).mean()),
             f1_macro=f1_score(p.label, p.pred, labels=C, average="macro", zero_division=0),
             f1_weighted=f1_score(p.label, p.pred, labels=C, average="weighted", zero_division=0),
             healthy_wrong=int(((p.label == "healthy") & (p.pred != "healthy")).sum()),
             traffic_gb=None if s == "central" else MB[c["arch"]] * (2 if s == "scaffold" else 1) * best / 1000)
    rec = {cl: float((p.pred[p.label == cl] == cl).mean()) for cl in C}
    r["bacc"] = float(np.mean(list(rec.values())))
    r.update({f"recall_{cl}": v for cl, v in rec.items()})
    r["_k"] = str(k)
    rows.append(r)

R = pd.DataFrame(rows)
assert (R.n_test == 444).all(), R[R.n_test != 444][["run", "n_test"]]
num = ["best", "done", "val_loss", "acc", "bacc", "f1_macro", "f1_weighted", "healthy_wrong", "traffic_gb"] + \
      [f"recall_{cl}" for cl in C]
G = []
for k, g in R.groupby("_k", sort=False):
    m, sd = g[num].mean(), g[num].std(ddof=1)
    G.append(dict(block=g.block.iloc[0], arch=g.arch.iloc[0], method=g.method.iloc[0], lr=g.lr.iloc[0], E=g.E.iloc[0],
                  max_round=g.max_round.iloc[0], patience="/".join(sorted({str(x) for x in g.patience})),
                  n_seed=len(g), seed=",".join(str(x) for x in g.seed), run=",".join(g.run),
                  labels_different_from_017=int(g.labels_different_from_017.max()),
                  **{x: m[x] for x in num}, **{f"{x}_sd": sd[x] for x in ("val_loss", "acc", "bacc")}))
G = pd.DataFrame(G)
assert not G.duplicated(["block", "arch", "method", "lr"]).any(), G[G.duplicated(["block", "arch", "method", "lr"], keep=False)]

# CCVR on the three reference runs (132/134/159), 3 recalibrations per run: precomputed rows
cc = os.path.join(TRAINING, "ccvr_exited", "dinov2")
if os.path.exists(os.path.join(cc, "summary.csv")):
    m = pd.read_csv(os.path.join(cc, "summary.csv"))
    rc = pd.read_csv(os.path.join(cc, "summary_recall_per_class.csv"))
    name = {"diag": "diagonal", "shrink0.5": "shrinkage 0.5", "shrink0.9": "shrinkage 0.9", "full": "full"}
    for cfg, n in name.items():
        t, v = m[(m.config == cfg) & (m.split == "test")].iloc[0], m[(m.config == cfg) & (m.split == "val")].iloc[0]
        r = rc[(rc.config == cfg) & (rc.split == "test")].iloc[0]
        G.loc[len(G)] = dict(block="final recipe", arch="dinov2_vits14", method=f"SCAFFOLD + CCVR ({n})", lr=5e-5,
                             E=5, max_round=200, patience="20/30", n_seed=9, seed="3 per run", run="132,134,159",
                             best=np.nan, done=np.nan, val_loss=v.loss_mean, val_loss_sd=v.loss_std, acc=t.acc_mean,
                             acc_sd=t.acc_std, bacc=t.bacc_mean, bacc_sd=t.bacc_std, f1_macro=t.macro_f1_mean,
                             f1_weighted=np.nan, healthy_wrong=t.healthy_wrong_mean, traffic_gb=np.nan,
                             labels_different_from_017=0, **{f"recall_{cl}": r[cl] for cl in C})

R.drop(columns="_k").to_csv(os.path.join(HERE, "ablazione_per_run.csv"), index=False)
G.round(5).to_csv(os.path.join(HERE, "ablazione.csv"), index=False)

# ---------------------------------------------------------------- LaTeX table (DINOv2)
n_rare = {cl: int((ref.label == cl).sum()) for cl in ("sharka", "psa", "brown_spot")}
ORDER = ["FedAvg", "FedProx (μ = 0.9)", "FedNova", "FedACG (λ = 0.5)", "FedACG (λ = 0.85)", "FedDyn (α = 20)",
          "FedDyn (α = 200)", "FedDyn (α = 2000)", "SCAFFOLD", "SCAFFOLD + FedNova", "SCAFFOLD + √n weights",
          "SCAFFOLD + server momentum 0.5", "SCAFFOLD + server momentum 0.9",
          "SCAFFOLD + server momentum 0.9 (server lr 0.1)", "SCAFFOLD + CCVR (diagonal)", "SCAFFOLD + CCVR (full)"]
ORDER_B = ["FedAvg", "FedAvg + √n weights", "FedAvg + FedLC (τ = 1)", "FedAvg + FedRS (α = 0.5)", "SCAFFOLD",
            "SCAFFOLD + √n weights", "SCAFFOLD + FedLC (τ = 1)", "SCAFFOLD + FedRS (α = 0.5)"]


def tex(s):
    return (s.replace("lr 1e-5", r"lr $10^{-5}$").replace("μ", r"$\mu$").replace("α", r"$\alpha$").replace("λ", r"$\lambda$").replace("τ", r"$\tau$")
            .replace("√n", r"$\sqrt{n}$"))


# Table readable without scaling it to 55%. No seed column (the seeds are in the
# caption), corrections are indented under the method they are added to, short headers explained in the caption,
# validation loss without standard deviation; \footnotesize and scaling only if the table is wider than the page.
NAMES_SHORT = {"SCAFFOLD + server momentum 0.9 (server lr 0.1)": r"\quad + momentum 0.9, $\eta_s = 0.1$",
              "Centralised (AdamW, lr 1e-5)": "Centralised"}


def name_short(m):
    if m in NAMES_SHORT:
        return NAMES_SHORT[m]
    m = m.replace("server momentum", "momentum")
    for base in ("SCAFFOLD + ", "FedAvg + "):
        if m.startswith(base):
            return r"\quad + " + tex(m[len(base):])
    return tex(m)


def row(r):
    f = lambda v, d=2: "--" if pd.isna(v) else f"{v:.{d}f}"  # noqa: E731
    pm = lambda v, s: "--" if pd.isna(v) else f"{v:.3f} $\\pm$ {s:.3f}"  # noqa: E731
    return " & ".join([name_short(r.method), f(r.best, 0), f(r.val_loss, 3), f(r.acc, 3), pm(r.bacc, r.bacc_sd),
                       f(r.recall_sharka), f(r.recall_psa), f(r.recall_brown_spot), f(r.healthy_wrong, 1),
                       f(r.traffic_gb, 1)]) + r" \\"


D = G[G.arch == "dinov2_vits14"]
L = [r"\begin{table*}[!htbp]", r"\centering\footnotesize",
     r"\caption{Federated methods on the fixed split (DINOv2 ViT-S/14, 10 clients, seeds 42, 1 and 2; CCVR "
     r"recalibrates each of the three SCAFFOLD models three times). Test v1: "
     f"444 held-out images ({n_rare['sharka']} sharka, {n_rare['psa']} PSA, {n_rare['brown_spot']} brown spot). "
     r"Indented rows add a correction to the method above them that is not indented; momentum: server momentum, $\eta_s$: server "
     r"learning rate. Round: round of the selected model. Val.\ loss: validation loss of the selected model. Sh, PSA, "
     r"BS: recall of sharka, PSA and brown spot. H err.: healthy images classified as diseased. GB: traffic sent by "
     r"each client in each direction up to the selected round (SCAFFOLD also sends its control variates). Means "
     r"(and s.d.) over seeds. Centralised: AdamW, learning rate $10^{-5}$.}",
     r"\label{tab:ablation}", r"\setlength{\tabcolsep}{4pt}",
     r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
     r"\begin{tabular}{lrcccrrrrr}", r"\toprule",
     r"Method & Round & Val.\ loss & Acc. & Bal.\ acc. & Sh & PSA & BS & H err. & GB \\", r"\midrule",
     r"\multicolumn{10}{l}{\emph{Final recipe: SGD, lr $5\times10^{-5}$, $E=5$, up to 200 rounds, early stopping}} \\"]
F = D[D.block == "final recipe"]
B = D[D.block == "recipe with lr 1e-4 and 100 rounds"]
L += [row(F[F.method == m].iloc[0]) for m in ORDER if (F.method == m).any()]
# reference centralised run: the CV recipe (AdamW, lr 1e-5); the others stay in ablazione.csv
for _, r in D[(D.block == "centralised") & (D.method == "Centralised (AdamW)") & (abs(D.lr - 1e-5) < 1e-12)].iterrows():
    x = r.copy()
    x["method"] = "Centralised (AdamW, lr 1e-5)"
    L.append(row(x))
L += [r"\midrule", r"\multicolumn{10}{l}{\emph{Recipe with lr $10^{-4}$, 100 rounds, no early stopping}} \\"]
L += [row(B[B.method == m].iloc[0]) for m in ORDER_B if (B.method == m).any()]
L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
open(os.path.join(HERE, "tab_ablazione.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- check printout
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
show = ["block", "arch", "method", "lr", "n_seed", "run", "best", "val_loss", "val_loss_sd", "acc", "bacc", "bacc_sd",
          "f1_macro", "healthy_wrong", "recall_sharka", "recall_psa", "recall_brown_spot", "traffic_gb",
          "labels_different_from_017"]
print(G[show].round(3).to_string(index=False))
heldout = [m for m in F.method if m not in ORDER] + [m for m in B.method if m not in ORDER_B]
print("\nruns with unlabelled configuration:", unknown or "none")
print("DINOv2 groups not put in the LaTeX table:", heldout or "none")
print("written to", HERE)
