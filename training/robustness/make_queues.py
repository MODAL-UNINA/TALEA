#!/usr/bin/env python3
"""Phase 1 queue: A1 lr choice, B random folds, C partitions,
D leave one client out, E diseases outside the 6. Writes queue_phase1.txt: minimum MiB, name, command.
Phase 2 (FedProx μ, A2 on the folds, A3 partial participation) depends on the outcome of A1: make_queues_phase2.py.

Usage, from the repository root:  python training/robustness/make_queues.py"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
B2 = "training/robustness"
CV = "training/cv"
MIB = 7000
FED = ("python training/train_federated.py --arch dinov2_vits14 --amp --workers 6 --host-mask --rounds 200 "
       "--patience 30 --seed 42")
M_PS = "--merge plantseg=plantseg,plantseg_v2"
M_FM = "--merge further_sources=wikimedia_commons,theses_oa,figure_cc_by"
CEN = ("python training/train_central.py --arch dinov2_vits14 --amp --workers 6 --epochs 100 --host-mask "
       "--optimizer adamw --weight-decay 0.05 --lr 1e-5 --seed 42")
CLASSES = ["healthy", "brown_rot", "leaf_curl", "scab", "sharka", "psa", "brown_spot"]
CLIENT = ["applescabfds", "bugwood", "diamos", "further_sources", "inaturalist", "nzdl", "peach", "plantdoc",
          "plantseg", "roboflow_kiwi"]
rows = []


def add(name, cmd):
    rows.append(f"{MIB} b2_{name} {cmd} --name b2_{name}")


# A1: lr of FedAvg and FedProx (mu 0.01) on the current split, same grid and same rule as SCAFFOLD (up to 200 rounds, patience 20, seeds 42 and 1)
for strat, extra in (("fedavg", ""), ("fedprox", " --mu 0.01")):
    for lr in ("2e-5", "5e-5", "1e-4", "2e-4"):
        for seed in (42, 1):
            cmd = FED.replace("--patience 30", "--patience 20").replace("--seed 42", f"--seed {seed}")
            add(f"A1_{strat}_lr{lr}_seed{seed}", f"{cmd} {M_PS} {M_FM} --lr {lr} --strategy {strat}{extra}")
# B: random folds by photo
for k in range(5):
    sf = f"--split-file {B2}/random_fold{k}.csv"
    add(f"B_central_fc{k}", f"{CEN} {sf}")
    for strat in ("scaffold", "fedavg"):
        add(f"B_{strat}_fc{k}", f"{FED} {M_PS} {M_FM} --lr 5e-5 --strategy {strat} {sf}")
# C: client partitions, on the CV folds
variants = {"12client": M_PS,
            "rare_in_inat": f"--client-file {B2}/client_rare_in_inaturalist.csv",
            **{f"dir{a}": f"--client-file {B2}/client_dirichlet_a{a}.csv" for a in ("0.1", "0.5", "1.0")}}
for name, part in variants.items():
    for k in range(5):
        for strat in ("scaffold", "fedavg"):
            add(f"C_{name}_{strat}_f{k}",
                f"{FED} {part} --lr 5e-5 --strategy {strat} --split-file {CV}/fold{k}.csv")
# D: leave one client out (current split for the others)
for c in CLIENT:
    sf = f"--split-file {B2}/loso_{c}.csv"
    add(f"D_scaffold_without_{c}", f"{FED} {M_PS} {M_FM} --lr 5e-5 --strategy scaffold {sf}")
    add(f"D_central_without_{c}", f"{CEN} {sf}")
# E: diseases outside the 6 (current split)
for removed in CLASSES[1:]:
    cl = ",".join(c for c in CLASSES if c != removed)
    # without sharka, plantseg_v2 has no training images (its 4 are all sharka): no merge with plantseg
    m_ps = "--merge plantseg=plantseg" if removed == "sharka" else M_PS
    add(f"E_without_{removed}", f"{FED} {m_ps} {M_FM} --lr 5e-5 --strategy scaffold --classes {cl}")

with open(os.path.join(HERE, "queue_phase1.txt"), "w") as f:
    f.write("\n".join(rows) + "\n")
count = {}
for r in rows:
    p = r.split()[1].split("_")[1]
    count[p] = count.get(p, 0) + 1
print(len(rows), "runs:", count)
