#!/bin/bash
# Replication on the AGRIFOLD data. Waits for the end of phase 1 of the robustness checks, then launches the 6 runs
# on GPUs 0-3 (at most 3 at a time), evaluates last.pt of the runs with the AGRIFOLD recipe and writes the summary.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)" && conda activate sowres-train; fi   # environment: environment.yml
D=training/agrifold
S=$D/status.log
B2=training/robustness
GPUS=" 0 1 2 3 "
echo "$(date "+%F %T") launcher started, waiting for the end of phase 1 of the robustness checks" >> $S
until grep -q "QUEUE FINISHED" $B2/status.log; do sleep 300; done
run() { min=$1; name=$2; shift 2
        exec 9>$B2/.gpu.lock
        while :; do
          flock 9
          g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', *' -v m=$min -v ok="$GPUS" 'index(ok, " "$1" ") && $2>=m' | sort -t, -k2 -nr | head -1 | cut -d, -f1)
          [ -n "$g" ] && break
          flock -u 9; sleep 60
        done
        echo "$(date "+%F %T") start $name (GPU $g)" >> $S
        CUDA_VISIBLE_DEVICES=$g "$@" >> $D/log/$name.log 2>&1 &
        p=$!; sleep 90; flock -u 9
        wait $p; rc=$?
        echo "$(date "+%F %T") end $name exit $rc" >> $S; }
export -f run; export D S B2 GPUS
mkdir -p $D/log
T="python $D/train_federated_agrifold.py --root ${AGRIFOLD_DATA:-agrifold_data} --split-file $D/split_cap1000.csv --amp --workers 6 --seed 42"
cat > $D/queue.txt <<EOF
12000 ag_dino_scaffold_ott $T --arch dinov2_vits14 --strategy scaffold --lr 5e-5 --rounds 200 --patience 30 --name ag_dino_scaffold_ott
12000 ag_dino_fedavg_ott $T --arch dinov2_vits14 --strategy fedavg --lr 5e-5 --rounds 200 --patience 30 --name ag_dino_fedavg_ott
14000 ag_vgg_scaffold_ricettaA $T --arch vgg16_eca --strategy scaffold --lr 1e-4 --rounds 100 --patience 0 --name ag_vgg_scaffold_ricettaA
14000 ag_vgg_fedavg_ricettaA $T --arch vgg16_eca --strategy fedavg --lr 1e-4 --rounds 100 --patience 0 --name ag_vgg_fedavg_ricettaA
14000 ag_vgg_scaffold_ott $T --arch vgg16_eca --strategy scaffold --lr 1e-3 --rounds 200 --patience 30 --name ag_vgg_scaffold_ott
14000 ag_vgg_fedavg_ott $T --arch vgg16_eca --strategy fedavg --lr 1e-3 --rounds 200 --patience 30 --name ag_vgg_fedavg_ott
EOF
cat $D/queue.txt | xargs -P 3 -L 1 bash -c 'run "$@"' _
for r in training/runs/*_vgg16_eca_ag_vgg_*_ricettaA; do
  echo "$(date "+%F %T") evaluating last.pt of $r" >> $S
  python $D/evaluate_agrifold.py $r >> $D/log/last_round.log 2>&1
done
python $D/summary_agrifold.py >> $S 2>&1
echo "$(date "+%F %T") QUEUE FINISHED" >> $S
