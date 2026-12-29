"""Summary of the Jetson test. On the server:

    python training/jetson/summary.py [--config <name>]

The configurations with the seed in their name are read like the others: only
the label of the simulated reference changes, which reports its seed.

With --config (shared.CONFIG): for dinov2_scaffold (default) it reads results/JetsonK/log/; for the other
configurations it reads results/JetsonK/log/<name>/, the run *_<arch>_<name> and the simulated reference of the
configuration, and writes SUMMARY_<name>.md and federated_client_<name>.csv (no part B, which is done only for
dinov2_scaffold).

It reads results/JetsonK/ (copy of the folder ~/sowres/log of each Jetson) and the server run
(training/runs/*_dinov2_vits14_jetson_real_f0_*); it writes SUMMARY.md, federated_client.csv and inference.csv.
"""

import argparse
import glob
import json
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.dirname(HERE)
RIS = os.path.join(HERE, "results")
RUNS = os.path.join(TRAINING, "runs")
RIF_FED = "281"
CONF = "dinov2_scaffold"
LOGSUB = ""  # subfolder of log/ for the configuration ("" for dinov2_scaffold)
RUN_GLOB = "*_dinov2_vits14_jetson_real_f0_scaffold_lr5e-5_seed42"
SEED_GLOB = "*_dinov2_vits14_cv_f0_scaffold_lr5e-5_seed{}"
TITLE = "DINOv2 ViT-S/14 + SCAFFOLD"
SUFFIX = ""
SEED_RIF = "42"  # seed of the real run and of its simulated reference
RIF_INF = {"281": "dinov2_vits14", "296": "convnext_tiny", "315": "vgg16_eca"}
THRESHOLD_ACC, THRESHOLD_BACC = 0.02, 0.05
CLASSES = ["healthy", "brown_rot", "leaf_curl", "scab", "sharka", "psa", "brown_spot"]


def md(t, fmt):
    """Markdown table without tabulate (not available in the server environment)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, fmt)
        return str(v)
    rows = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(rows)


def read_tegrastats(path):
    """(epoch seconds, power in W) for each line; the tegrastats time is local, to the second.

    Note: on the AGX Orin tegrastats does not report VDD_IN, so the power is the sum
    of the three measured rails, VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0 (instantaneous value). If a line reports
    VDD_IN, that value is used; a line without all three rails is discarded."""
    rail = ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")
    t, p = [], []
    for row in open(path, errors="replace"):
        m = re.match(r"(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)", row)
        if not m:
            continue
        w = re.search(r"VDD_IN (\d+)mW", row)
        if w:
            mw = int(w.group(1))
        else:
            v = [re.search(rf"\b{r} (\d+)mW", row) for r in rail]
            if not all(v):
                continue
            mw = sum(int(x.group(1)) for x in v)
        t.append(datetime.strptime(m.group(1), "%m-%d-%Y %H:%M:%S").timestamp())
        p.append(mw / 1000)
    return np.array(t), np.array(p)


def mean_power(ts, t0, t1):
    t, p = ts
    sel = (t >= np.floor(t0)) & (t <= np.floor(t1))
    return float(p[sel].mean()) if sel.any() else float("nan")


def run_dir(pattern):
    d = sorted(glob.glob(os.path.join(RUNS, pattern)))
    return d[-1] if d else None


def metrics(d):
    return json.load(open(os.path.join(d, "eval_test", "metrics.json")))


def federated(out):
    d = run_dir(RUN_GLOB)
    if d is None:
        out.append("## A. Real federated training\n\nServer run not found.\n")
        return
    h = pd.read_csv(os.path.join(d, "history.csv"))
    ch = pd.read_csv(os.path.join(d, "clients_history.csv"))
    sr = [json.loads(x) for x in open(os.path.join(d, "server_round.jsonl"))]
    log = open(os.path.join(d, "train.log")).read()
    complete = all(len(r["arrivals"]) == 10 for r in sr) and os.path.exists(os.path.join(d, "eval_test", "metrics.json"))
    best = int(re.search(r"checkpoint: round (\d+)", log).group(1)) if "checkpoint: round" in log else None
    out.append(f"## A. Real federated training ({TITLE}, fold 0, 10 Jetsons)\n\nRun: `{os.path.relpath(d, TRAINING)}`; "
               f"rounds run {len(h)}, checkpoint at round {best}, "
               f"{'early stopping' if 'early stopping' in log else 'without early stopping'}; all 10 clients in every "
               f"round: {'yes' if all(len(r['arrivals']) == 10 for r in sr) else 'NO'}.\n")
    lab = f"simulated {RIF_FED} (seed {SEED_RIF})"
    rif = {"real": d, lab: run_dir(f"{RIF_FED}_*")}
    for s in (1, 2):
        x = run_dir(SEED_GLOB.format(s))
        if x and os.path.exists(os.path.join(x, "eval_test", "metrics.json")):
            rif[f"simulated seed {s}"] = x
    rows = []
    for k, x in rif.items():
        if x and os.path.exists(os.path.join(x, "eval_test", "metrics.json")):
            m = metrics(x)
            hh = pd.read_csv(os.path.join(x, "history.csv"))
            rows.append({"run": k, "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
                          "macro_f1": m["macro_f1"], "round": len(hh)})
    t = pd.DataFrame(rows)
    out.append("Test set of fold 0 (645 images):\n\n" + t.pipe(md, ".4f") + "\n")
    outcome = "not assessable"
    if complete and len(t) >= 2:
        r, s = t.iloc[0], t[t.run == lab].iloc[0]
        da, db = r.accuracy - s.accuracy, r.balanced_accuracy - s.balanced_accuracy
        outcome = "works" if abs(da) <= THRESHOLD_ACC and abs(db) <= THRESHOLD_BACC else "differs from the simulation"
        pr = pd.read_csv(os.path.join(d, "eval_test", "predictions.csv"))
        ps = pd.read_csv(os.path.join(rif[lab], "eval_test", "predictions.csv"))
        acc_pred = (pr.set_index("sha256").pred == ps.set_index("sha256").pred).mean()
        out.append(f"Real - simulated {RIF_FED}: accuracy {da:+.4f} (threshold {THRESHOLD_ACC}), balanced accuracy {db:+.4f} "
                   f"(threshold {THRESHOLD_BACC}); identical predictions {acc_pred:.3f}.\n")
    elif not complete:
        outcome = "does not work (incomplete run)"
    out.append(f"**Outcome (criterion fixed in advance): {outcome}.**\n")
    # times, bytes and energy per client
    sr_df = pd.DataFrame([{"round": r["round"], "duration_s": r["t_end"] - r["t_start"],
                           "wait_client_s": r["t_all"] - r["t_published"],
                           "aggregazione_val_s": r["t_end"] - r["t_all"]} for r in sr])
    out.append("Round (median [min, max]): " + ", ".join(
        f"{c} {sr_df[c].median():.1f} s [{sr_df[c].min():.1f}, {sr_df[c].max():.1f}]"
        for c in ("duration_s", "wait_client_s", "aggregazione_val_s")) + f"; total duration {sr_df.duration_s.sum() / 3600:.2f} h.\n")
    rows = []
    for k in range(10):
        f = os.path.join(RIS, f"Jetson{k}", "log", LOGSUB, f"client{k}_round.jsonl")
        if not os.path.exists(f):
            continue
        ev = [json.loads(x) for x in open(f) if '"round"' in x]
        ev = pd.DataFrame([e for e in ev if e.get("event") == "round"])
        tg = os.path.join(RIS, f"Jetson{k}", "log", LOGSUB, f"tegrastats_client{k}.log")
        ts = read_tegrastats(tg) if os.path.exists(tg) else (np.array([]), np.array([]))
        p_train = [mean_power(ts, a, b) for a, b in zip(ev.t_start_train, ev.t_end_train)]
        e_train = np.array(p_train) * (ev.t_end_train - ev.t_start_train).to_numpy()
        empty = float(np.percentile(ts[1], 5)) if len(ts[1]) else float("nan")
        rows.append({"jetson": f"Jetson{k}", "client_id": k, "n_train": int(ch[ch.client_id == k].n_train.iloc[0]),
                      "round": len(ev), "train_s_median": (ev.t_end_train - ev.t_start_train).median(),
                      "download_s_median": (ev.t_downloaded - ev.t_start).median(),
                      "upload_s_median": (ev.t_end - ev.t_start_upload).median(),
                      "MB_down_per_round": ev.byte_down.median() / 1e6, "MB_on_per_round": ev.byte_on.median() / 1e6,
                      "GB_totals": (ev.byte_down.sum() + ev.byte_on.sum()) / 1e9,
                      "peak_gpu_MB": ev.peak_memory_gpu_mb.max(),
                      "power_train_W": float(np.nanmedian(p_train)) if len(p_train) else float("nan"),
                      "power_a_empty_W": empty,
                      "energy_train_kJ_per_round": float(np.nanmedian(e_train)) / 1e3 if len(e_train) else float("nan"),
                      "energy_train_kJ_total": float(np.nansum(e_train)) / 1e3})
    if rows:
        t = pd.DataFrame(rows)
        t.to_csv(os.path.join(HERE, f"federated_client{SUFFIX}.csv"), index=False)
        out.append("Per client (Jetson):\n\n" + t.pipe(md, ".2f") + "\n")


def inference(out):
    base = os.path.join(RIS, "Jetson0", "log", "inference")
    f = os.path.join(base, "phases.jsonl")
    if not os.path.exists(f):
        out.append("## B. Inference on Jetson0\n\nMeasurements not found.\n")
        return
    ev = [json.loads(x) for x in open(f)]
    startup = [e for e in ev if e["event"] == "startup"][-1]
    tg = os.path.join(base, "tegrastats.log")
    ts = read_tegrastats(tg) if os.path.exists(tg) else (np.array([]), np.array([]))
    context = open(os.path.join(base, "context.txt")).read() if os.path.exists(os.path.join(base, "context.txt")) else ""
    mode = re.search(r"NV Power Mode: (\S+)", context)
    out.append(f"## B. Inference on Jetson0 (batch 1, 645 test images of fold 0)\n\n{startup['gpu']}, torch "
               f"{startup['torch']}, CUDA {startup['cuda']}, power mode "
               f"{mode.group(1) if mode else '?'} (not changed).\n")
    rows = []
    for e in [e for e in ev if e["event"] == "phase"]:
        tm = pd.read_csv(os.path.join(base, f"times_{e['phase']}.csv"))
        pr = pd.read_csv(os.path.join(base, f"predictions_{e['phase']}.csv"))
        cl = [c for c in pr.columns if c.startswith("p_")]
        pred = np.array(CLASSES)[pr[cl].to_numpy().argmax(1)]
        dur = e["t_end"] - e["t_start"]
        p_phase = mean_power(ts, e["t_start"], e["t_end"])
        p_empty = mean_power(ts, e["t_idle_start"] + 5, e["t_idle_end"])
        d, = glob.glob(os.path.join(RUNS, f"{e['run']}_*"))
        srv = pd.read_csv(os.path.join(d, "eval_test", "predictions.csv")).set_index("sha256").pred
        equal = (pd.Series(pred, index=pr.sha256) == srv.reindex(pr.sha256)).mean()
        rows.append({"model": e["arch"], "run": e["run"], "precision": e["precision"], "tta": e["tta"],
                      "M_parameters": e["n_parameters"] / 1e6, "model_ms_median": tm.model_ms.median(),
                      "model_ms_p95": tm.model_ms.quantile(0.95),
                      "preprocessing_ms_median": tm.preprocessing_ms.median(), "images_to_s": e["n"] / dur,
                      "power_W": p_phase, "power_a_empty_W": p_empty, "J_per_image": p_phase * dur / e["n"],
                      "J_per_image_above_empty": (p_phase - p_empty) * dur / e["n"],
                      "peak_gpu_MB": e["peak_memory_gpu_mb"], "accuracy": float((pred == pr.label).mean()),
                      "balanced_accuracy": balanced_accuracy_score(pr.label, pred),
                      "equal_to_server_without_tta": equal if e["tta"] == "none" else float("nan")})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(HERE, "inference.csv"), index=False)
    out.append(t.pipe(md, ".3f") + "\n")
    out.append("`equal_to_server_without_tta`: fraction of predictions identical to those of the run on the server (eval_test, "
               "amp, without TTA). Descriptive, no threshold.\n")


def main():
    global RIF_FED, CONF, LOGSUB, RUN_GLOB, SEED_GLOB, TITLE, SUFFIX, SEED_RIF
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="dinov2_scaffold")
    CONF = ap.parse_args().config
    if CONF != "dinov2_scaffold":
        import shared  # only on the server; not needed for dinov2_scaffold
        c = shared.CONFIG[CONF]
        argv = c["argv"]
        arch, name = argv[argv.index("--arch") + 1], argv[argv.index("--name") + 1]
        strat, lr = argv[argv.index("--strategy") + 1], argv[argv.index("--lr") + 1]
        RIF_FED, LOGSUB, SUFFIX = c["rif"], CONF, f"_{CONF}"
        SEED_RIF = argv[argv.index("--seed") + 1]
        RUN_GLOB = f"*_{arch}_{name}"
        SEED_GLOB = f"*_{arch}_cv_f0_{strat}_lr{lr}_seed{{}}"
        TITLE = f"{arch} + {strat.upper() if strat == 'scaffold' else 'FedAvg'}"
    out = [f"# Jetson test: summary ({CONF})\n", "Generated by summary.py.\n", "Power: sum of the tegrastats rails VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0, "
           "because VDD_IN is not available on the AGX Orin. It is not the power at the socket.\n"]
    federated(out)
    if CONF == "dinov2_scaffold":
        inference(out)
    with open(os.path.join(HERE, f"SUMMARY{SUFFIX}.md"), "w") as f:
        f.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
