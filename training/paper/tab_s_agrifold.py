#!/usr/bin/env python3
"""Supplementary table of the replication on the AGRIFOLD data (Table S14). Lays out the numbers already computed
by agrifold/summary_agrifold.py (metrics.csv, recall_classes.csv, differences.csv,
per_client.csv) and, for round and traffic, rereads history.csv of the six runs with the same function as the
summary: it recomputes no metric and changes no outcome.

Three parts: (a) the six configurations on the test set; (b) the paired differences; (c) the accuracy per client,
with the values of Table 3 of AGRIFOLD for the same clients (as fractions).

Usage, from the repository root:  python training/paper/tab_s_agrifold.py
"""
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
AG = os.path.join(os.path.dirname(HERE), "agrifold")
sys.path.insert(0, AG)
import summary_agrifold as ra  # noqa: E402

BACKBONE = {"vgg16_eca": "VGG16-ECA", "dinov2_vits14": "DINOv2 ViT-S/14"}
CLIENT = {"c01_plantvillage": "PlantVillage", "c02_potato_leaf": "Potato leaf", "c04_tomato_leaves": "Tomato leaves",
          "c06_apple_tree_segm": "Apple tree leaves", "c08_indigenous_apple": "Indigenous apple",
          "c09_jmuben3": "JMuBEN3", "c10_rice": "Rice", "c11_sugarcane_image": "Sugarcane image",
          "c12_sugarcane_disease": "Sugarcane disease"}
RARE = [("rust", "Rust"), ("early_blight", "Early blight"), ("black_rot", "Black rot")]
FA_A, SC_A = "VGG16-ECA FedAvg, AGRIFOLD recipe", "VGG16-ECA SCAFFOLD, AGRIFOLD recipe"
FA_D, SC_D = "DINOv2 FedAvg, ottimizzata", "DINOv2 SCAFFOLD, ottimizzata"


def checkpoint_round(d, arch):
    """Round of the evaluated model and traffic up to that round. ra.info takes the minimum of history.csv,
    but train_federated.py saves best.pt only if the validation loss drops by more than 1e-4: in run 485 the minimum
    is at round 149 and the checkpoint, i.e. the model of the metrics, is from round 123. Here the training rule is
    reapplied and checked against the "checkpoint: round N" line of train.log, when present."""
    h = pd.read_csv(os.path.join(d, "history.csv"))
    best, chosen = float("inf"), None
    for e, v in zip(h.epoch, h.val_loss):
        if v < best - 1e-4:
            best, chosen = v, int(e)
    log = os.path.join(d, "train.log")
    m = re.search(r"checkpoint: round (\d+)", open(log, errors="ignore").read()) if os.path.exists(log) else None
    assert m is None or int(m.group(1)) == chosen, (d, m.group(1), chosen)
    i = ra.info(d, arch)
    return dict(best=chosen, traffic_gb=i["traffic_gb"] / i["best"] * chosen, minimum=i["best"])


def method(name):
    return "SCAFFOLD" if "SCAFFOLD" in name else "FedAvg"


def recipe(name):
    return "AGRIFOLD" if "AGRIFOLD recipe" in name else "tuned"


def label(name):
    arch = ra.CONFIG[name][0]
    return f"{BACKBONE[arch].replace(' ViT-S/14', '')}, {method(name)}, {recipe(name)}"


def seg(x, nd=3):
    """Signed number, typographic minus (as in the table of differences in the main text)."""
    s = f"{abs(x):.{nd}f}"
    return ("$-$" if x < 0 else "+") + s


def p_val(p):
    return "$<$0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")


def main():
    M = pd.read_csv(os.path.join(AG, "metrics.csv")).set_index("config")
    R = pd.read_csv(os.path.join(AG, "recall_classes.csv"))
    D = pd.read_csv(os.path.join(AG, "differences.csv"))
    P = pd.read_csv(os.path.join(AG, "per_client.csv"))
    assert list(M.index) == list(ra.CONFIG) and (M.n == 10641).all(), "unexpected metrics.csv"
    assert len(D) == len(ra.rp.COMPARISONS) == 5 and (D.rare_n == 1053).all(), "unexpected differences.csv"
    n_rare = {c: int(R[R.class_name == c].n.iloc[0]) for c, _ in RARE}
    assert sum(n_rare.values()) == 1053

    # (a) configurations
    a, before = [], None
    for name, (arch, run) in ra.CONFIG.items():
        d = ra.run_dir(arch, run)
        assert d is not None, run
        i, m = checkpoint_round(d, arch), M.loc[name]
        if i["best"] != i["minimum"]:
            print(f"NOTE {name}: checkpoint at round {i['best']}, loss minimum at round {i['minimum']}")
        rr = R[R.config == name].set_index("class_name")
        if before is not None and arch != before:
            a.append(r"\addlinespace")
        a.append(" & ".join([
            BACKBONE[arch] if arch != before else "", method(name), recipe(name),
            f"{m.acc:.3f} [{m.acc_lo:.3f}, {m.acc_hi:.3f}]", f"{m.bacc:.3f} [{m.bacc_lo:.3f}, {m.bacc_hi:.3f}]",
            f"{m.f1:.3f}", str(int(m.healthy_wrong))] + [str(int(rr.loc[c].correct)) for c, _ in RARE]
            + [str(i["best"]), f"{i['traffic_gb']:.1f}"]) + r" \\")
        before = arch

    # (b) paired differences
    b = []
    for _, r in D.iterrows():
        first, second = r.comparison.split(" − ")
        b.append(" & ".join([
            label(first), label(second),
            f"{seg(r.d_acc)} [{seg(r.d_acc_lo)}, {seg(r.d_acc_hi)}]",
            f"{seg(r.d_bacc)} [{seg(r.d_bacc_lo)}, {seg(r.d_bacc_hi)}]",
            f"{int(r.rare_only_first)}/{int(r.rare_only_second)}", p_val(r.p_mcnemar_rare)]) + r" \\")

    # (c) per client
    def series(config, ck):
        t = P[(P.config == config) & (P.checkpoint == ck)].set_index("client")
        assert len(t) == 9, (config, ck, len(t))
        return t
    fa, sc = series(FA_A, "last round"), series(SC_A, "last round")
    fd, sd = series(FA_D, "val"), series(SC_D, "val")
    T3 = ra.TAB3.set_index("n_agrifold")
    c, means = [], []
    for cl in sorted(CLIENT):
        k = int(fa.loc[cl].n_agrifold)
        v = [fa.loc[cl].acc / 100, sc.loc[cl].acc / 100, T3.loc[k, "FedAvg (b128)"] / 100, T3.loc[k, "SCAFFOLD"] / 100,
             fd.loc[cl].acc / 100, sd.loc[cl].acc / 100]
        means.append(v)
        c.append(" & ".join([CLIENT[cl], str(k), str(int(fa.loc[cl].n))] + [f"{x:.3f}" for x in v]) + r" \\")
    m = pd.DataFrame(means).mean()
    # check against the summary: +10.4 points in the replication, +21.0 in the original study
    assert abs((m[1] - m[0]) - 0.104) < 0.0006 and abs((m[3] - m[2]) - 0.210) < 0.0006, (m[1] - m[0], m[3] - m[2])
    c += [r"\midrule", " & ".join(["Unweighted mean", "", ""] + [f"{x:.3f}" for x in m]) + r" \\"]

    # short caption (about 9 lines): the table must fit on the page of the text that cites it
    caption = (
        "Replication on nine data sets of AGRIFOLD (10\\,641 test images, ten classes, one run per configuration). "
        "(a) Model selected on validation, with 95\\% bootstrap intervals. Healthy err.: healthy images classified "
        "as diseased; rust, early blight, black rot: correctly classified images of the rare classes; traffic: sent "
        "by each client in one direction up to the selected round, control variates included. (b) First minus second "
        "configuration; rare: rare-class images that only the first / only the second classifies correctly, with the "
        "exact McNemar $p$-value. (c) Clients numbered as in AGRIFOLD; VGG16-ECA at the last round, as in the "
        "original study (its Table~3, as fractions; FedAvg with batch size 128), DINOv2 at the selected round. "
        "Recipe of AGRIFOLD: learning rate $10^{-4}$, 100 rounds, no early stopping.")
    r = [r"\begin{table}[p]", r"\centering", r"\small", r"\caption{" + caption + "}", r"\label{tab:s-agrifold}",
         r"\setlength{\tabcolsep}{3.5pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lllccrrrrrrr}", r"\toprule",
         r"\multicolumn{12}{l}{(a) Configurations} \\", r"\midrule",
         r"Backbone & Method & Recipe & Accuracy & Bal.\ accuracy & Macro-F1 & Healthy & "
         + " & ".join(n for _, n in RARE) + r" & Round & Traffic \\",
         r" & & & & & & err. & " + " & ".join(f"/{n_rare[k]}" for k, _ in RARE) + r" & & (GB) \\", r"\midrule"]
    r += a + [r"\bottomrule", r"\end{tabular}}", r"\par\medskip",
              r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llcccc}", r"\toprule",
              r"\multicolumn{6}{l}{(b) Paired differences} \\", r"\midrule",
              r"First & Second & $\Delta$ accuracy & $\Delta$ bal.\ accuracy & Rare & $p$ \\", r"\midrule"]
    r += b + [r"\bottomrule", r"\end{tabular}}", r"\par\medskip",
              # part (c) narrower: it has fewer columns, at full width it would be enlarged and the table would
              # not fit on the same page as Table S13
              r"\resizebox{0.7\textwidth}{!}{%", r"\begin{tabular}{lrrcccccc}", r"\toprule",
              r"\multicolumn{9}{l}{(c) Accuracy by client} \\", r"\midrule",
              r" & & & \multicolumn{2}{c}{VGG16-ECA, recipe of AGRIFOLD} & \multicolumn{2}{c}{Original study} & "
              r"\multicolumn{2}{c}{DINOv2, tuned} \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
              r"Client & No. & Test images & FedAvg & SCAFFOLD & FedAvg & SCAFFOLD & FedAvg & SCAFFOLD \\",
              r"\midrule"]
    r += c + [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    open(os.path.join(HERE, "tab_s_agrifold.tex"), "w").write("\n".join(r))
    print("\n".join(r))


if __name__ == "__main__":
    main()
