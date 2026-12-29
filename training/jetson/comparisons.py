"""Overall table of the real federated runs on the Jetsons. On the server:

    python training/jetson/comparisons.py [--dry-run]

The outcomes are those of summary.py; here the configurations are lined up and what summary.py does not write is
added: the simulated seeds 1 and 2 of the same fold (their runs are named cvseed_f0_*) and the rare classes.
All descriptive. It reads the server runs and the federated_client*.csv files written by summary.py; it writes
SUMMARY_comparisons.md and comparisons.csv. Configurations with the seed in their name and no finished run are skipped;
when a method has all three seeds the section "Three seeds on the devices" is added.
"""

import glob
import json
import os
import re
import sys

import pandas as pd

import shared
import summary as rp

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = rp.RUNS
RARE = ["sharka", "psa", "brown_spot"]
NETWORK = {"dinov2_vits14": "DINOv2", "convnext_tiny": "ConvNeXt-Tiny", "vgg16_eca": "VGG16-ECA"}
METHOD = {"scaffold": "SCAFFOLD", "fedavg": "FedAvg"}
DRY_RUN = "--dry-run" in sys.argv

CHECKS = """## Conditions

- **Clients:** each client started only once per run (a single `startup` event in each `clientK_round.jsonl`),
  no errors in the `clientK.out` files; all Jetsons in MODE_30W (`context_clientK.txt`).
- **Energy:** local training only; download, upload and waiting are not included. With VGG16-ECA most
  of the round is transfer.
"""


def run_dir(pattern):
    d = sorted(x for x in glob.glob(os.path.join(RUNS, pattern))
               if os.path.exists(os.path.join(x, "eval_test", "metrics.json")))
    return d[-1] if d else None


def read(d):
    m = json.load(open(os.path.join(d, "eval_test", "metrics.json")))
    p = pd.read_csv(os.path.join(d, "eval_test", "predictions.csv")).set_index("sha256")
    h = pd.read_csv(os.path.join(d, "history.csv"))
    log = open(os.path.join(d, "train.log")).read()
    b = re.search(r"checkpoint: round (\d+)", log)
    best = int(b.group(1)) if b else int(h.loc[h.val_loss.idxmin(), "epoch"])
    r = {"run": os.path.basename(d).split("_")[0], "accuracy": m["accuracy"],
         "balanced_accuracy": m["balanced_accuracy"], "round": len(h), "round_chosen": best,
         "healthy_called_diseased": int(((p.label == "healthy") & (p.pred != "healthy")).sum())}
    for c in RARE:
        r[c] = f"{int(((p.label == c) & (p.pred == c)).sum())}/{int((p.label == c).sum())}"
    return r, p


def three_seed(csv):
    """For each network and method with seeds 42, 1 and 2 on the devices."""
    t = pd.DataFrame(csv)
    out, rows, means = [], [], []
    for (network, method), g in t.groupby(["network", "method"], sort=False):
        if set(g.seed) != {"42", "1", "2"}:
            continue
        for r in g.itertuples():
            rows.append({"configuration": f"{network} + {method}", "seed": r.seed, "real acc": r.acc_real,
                          "acc sim.": r.acc_sim, "real bacc": r.bacc_real, "bacc sim.": r.bacc_sim,
                          "diff. bacc": f"{r.bacc_real - r.bacc_sim:+.4f}", "outcome": r.outcome})
        d = (g.bacc_real - g.bacc_sim).abs()
        s = g.bacc_sim.to_numpy()
        between_sim = [abs(s[i] - s[j]) for i in range(3) for j in range(i + 1, 3)]
        means.append({"configuration": f"{network} + {method}", "outcomes «works»": f"{int((g.outcome == 'works').sum())} of 3",
                      "mean real bacc (std. dev.)": f"{g.bacc_real.mean():.4f} ({g.bacc_real.std():.4f})",
                      "mean sim. bacc (std. dev.)": f"{g.bacc_sim.mean():.4f} ({g.bacc_sim.std():.4f})",
                      "|real - sim.| same seed (min-max)": f"{d.min():.4f}-{d.max():.4f}",
                      "|sim. - sim.| between seeds (min-max)": f"{min(between_sim):.4f}-{max(between_sim):.4f}"})
    if not rows:
        return out
    out.append("## Three seeds on the devices\n\nPer seed, devices against the simulated run with the "
               "same seed (the criterion applies to each run):\n\n" + rp.md(pd.DataFrame(rows), ".4f") + "\n")
    out.append("Over the three seeds (descriptive): the gap between devices and simulation next to the gap between two "
               "simulated runs with different seeds.\n\n" + rp.md(pd.DataFrame(means), ".4f") + "\n")
    sc, fa = (t[(t.network == "DINOv2") & (t.method == m)].set_index("seed") for m in ("SCAFFOLD", "FedAvg"))
    common = [s for s in ("42", "1", "2") if s in sc.index and s in fa.index]
    if len(common) == 3:
        x = pd.DataFrame([{"seed": s, "real bacc diff.": f"{sc.bacc_real[s] - fa.bacc_real[s]:+.4f}",
                           "diff. bacc sim.": f"{sc.bacc_sim[s] - fa.bacc_sim[s]:+.4f}",
                           **{f"{c} SCAFFOLD / FedAvg (real)": f"{sc[c + '_real'][s]} / {fa[c + '_real'][s]}"
                              for c in RARE}} for s in common])
        out.append("SCAFFOLD minus FedAvg with DINOv2, per seed (descriptive, one fold, no test):\n\n"
                   + rp.md(x, ".4f") + "\n")
    return out


def main():
    out = ["# Jetson test: comparison of the four real federated runs\n",
           "Generated by comparisons.py. Outcomes and thresholds: those of summary.py and of "
           "comparisons.py (accuracy within 0,02 and balanced accuracy within 0,05 of the simulated run "
           "of the same fold and seed). Fold 0, seed 42, test set of 645 images. **The comparisons between "
           "configurations are descriptive: one fold and one seed, no test.**\n"]
    outcomes, classes, seeds, costs, csv = [], [], [], [], []
    for conf, c in shared.CONFIG.items():
        argv = c["argv"]
        arch, name = argv[argv.index("--arch") + 1], argv[argv.index("--name") + 1]
        strat, lr, seed = (argv[argv.index(k) + 1] for k in ("--strategy", "--lr", "--seed"))
        label = f"{NETWORK[arch]} + {METHOD[strat]}" + ("" if seed == "42" else f", seed {seed}")
        d = run_dir(f"*_{arch}_{name}")
        suff = "" if conf == "dinov2_scaffold" else f"_{conf}"
        fcsv = os.path.join(HERE, f"federated_client{suff}.csv")
        if DRY_RUN and seed != "42":
            d, fcsv = run_dir(f"{c['rif']}_*"), os.path.join(HERE, "federated_client.csv")
        if d is None or not os.path.exists(fcsv):
            continue
        r, pr = read(d)
        s, ps = read(run_dir(f"{c['rif']}_*"))
        da, db = r["accuracy"] - s["accuracy"], r["balanced_accuracy"] - s["balanced_accuracy"]
        f_sr = os.path.join(d, "server_round.jsonl")
        if not os.path.exists(f_sr):  # only with --dry-run: the simulated reference has no round log
            f_sr = os.path.join(run_dir("496_*"), "server_round.jsonl")
        sr = [json.loads(x) for x in open(f_sr)]
        complete = all(len(x["arrivals"]) == 10 for x in sr)
        outcome = ("does not work" if not complete else "works"
                 if abs(da) <= rp.THRESHOLD_ACC and abs(db) <= rp.THRESHOLD_BACC else "differs from the simulation")
        equal = float((pr.pred == ps.pred.reindex(pr.index)).mean())
        outcomes.append({"configuration": label, "real run": r["run"], "simulated": s["run"],
                      "real acc": r["accuracy"], "acc sim.": s["accuracy"], "diff. acc": f"{da:+.4f}",
                      "real bacc": r["balanced_accuracy"], "bacc sim.": s["balanced_accuracy"],
                      "diff. bacc": f"{db:+.4f}", "equal predictions": equal, "outcome": outcome})
        for chi, x in (("real", r), ("simulated", s)):
            classes.append({"configuration": label, "run": f"{chi} {x['run']}",
                           "round (chosen)": f"{x['round']} ({x['round_chosen']})", **{k: x[k] for k in RARE},
                           "healthy called diseased": x["healthy_called_diseased"]})
        for another in (1, 2):
            x = run_dir(f"*_{arch}_cvseed_f0_{strat}_lr{lr}_seed{another}") if seed == "42" else None
            if x:
                q, pq = read(x)
                seeds.append({"configuration": label, "run": f"simulated seed {another} ({q['run']})",
                             "accuracy": q["accuracy"], "balanced_accuracy": q["balanced_accuracy"],
                             "equal to simulated seed 42": float((pq.pred == ps.pred.reindex(pq.index)).mean())})
        fc = pd.read_csv(fcsv)
        dur = pd.Series([x["t_end"] - x["t_start"] for x in sr])
        mb = fc.MB_down_per_round.iloc[0]
        cost = {"configuration": label, "round": len(sr), "round_s_median": dur.median(),
                 "duration_h": dur.sum() / 3600, "MB_per_round_per_direction": mb,
                 "GB_per_client_per_direction": mb * len(sr) / 1e3,
                 "GB_per_direction_until_to_round_chosen": mb * r["round_chosen"] / 1e3,
                 "train_s": f"{fc.train_s_median.min():.0f}-{fc.train_s_median.max():.0f}",
                 "download_s": fc.download_s_median.median(),
                 "upload_s": f"{fc.upload_s_median.min():.0f}-{fc.upload_s_median.max():.0f}",
                 "peak_gpu_MB": fc.peak_gpu_MB.max(),
                 "power_train_W": f"{fc.power_train_W.min():.0f}-{fc.power_train_W.max():.0f}",
                 "energy_train_kJ_per_device": f"{fc.energy_train_kJ_total.min():.0f}-"
                                                     f"{fc.energy_train_kJ_total.max():.0f}",
                 "energy_train_kJ_total": fc.energy_train_kJ_total.sum()}
        costs.append(cost)
        row = {"config": conf, "run_real": r["run"], "run_simulated": s["run"], "outcome": outcome,
                "acc_real": r["accuracy"], "acc_sim": s["accuracy"], "bacc_real": r["balanced_accuracy"],
                "bacc_sim": s["balanced_accuracy"], "predictions_equal": equal,
                "round_real": r["round"], "round_chosen_real": r["round_chosen"], "round_sim": s["round"],
                "round_chosen_sim": s["round_chosen"], **{f"{k}_real": r[k] for k in RARE},
                **{f"{k}_sim": s[k] for k in RARE}, "healthy_called_diseased_real": r["healthy_called_diseased"],
                "healthy_called_diseased_sim": s["healthy_called_diseased"],
                **{k: v for k, v in cost.items() if k != "configuration"}}
        csv.append({**row, "network": NETWORK[arch], "method": METHOD[strat], "seed": seed})
    with_seed = any(r["seed"] != "42" for r in csv)
    if with_seed:
        out[0] = "# Jetson test: comparison of the real federated runs\n"
        out[1] = out[1].replace("Fold 0, seed 42,", "Fold 0, seed 42 where not stated,")
    out.append("## Outcomes (devices against simulation)\n\n" + rp.md(pd.DataFrame(outcomes), ".4f") + "\n")
    out.append("## Variability between seeds in simulation (same fold)\n\nShown alongside, "
               "without changing the criterion. For ConvNeXt-Tiny and VGG16-ECA the runs of the other seeds are those of "
               "the queue `cv_seed_backbone`: if a row is missing, that run had not finished when this file was "
               "generated.\n\n" + rp.md(pd.DataFrame(seeds), ".4f") + "\n")
    out += three_seed(csv)
    out.append("## Rare classes and healthy images called diseased\n\nImages recognised out of 14 sharka, 36 PSA "
               "and 6 brown spot in the test set of fold 0.\n\n" + rp.md(pd.DataFrame(classes), ".4f") + "\n")
    out.append("## Costs of the real federated training\n\nMB and GB per client and per direction (with SCAFFOLD "
               "they include the control variate); times in seconds, medians per round (training and upload: "
               "minimum-maximum across clients); power as the sum of the three rails.\n\n" + rp.md(pd.DataFrame(costs), ".1f") + "\n")
    out.append(CHECKS)
    if DRY_RUN:
        print("# DRY RUN: the real runs of seeds 1 and 2 are replaced by their simulated references\n")
        print("\n".join(out))
        return
    t = pd.DataFrame(csv)
    if not with_seed:  # without seeds other than 42: no network, method, seed columns
        t = t.drop(columns=["network", "method", "seed"])
    t.to_csv(os.path.join(HERE, "comparisons.csv"), index=False)
    with open(os.path.join(HERE, "SUMMARY_comparisons.md"), "w") as f:
        f.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
