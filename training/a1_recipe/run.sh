#!/bin/bash
# A1 on the 5 folds: VGG16-ECA with the AGRIFOLD recipe
# (lr 1e-4, 100 rounds, no early stopping), SCAFFOLD and FedAvg, 10 runs in queue.txt.
# Starts at once, with the rules of the CV: each run starts on the GPU among 0, 1 and 3 with the most free memory, if
# that GPU has at least the memory given in the first column of queue.txt (MiB). At most 2 runs at once, so as not to
# slow the CV down too much. Takes the locks of the CV and of the robustness checks (always in this order), so it does
# not pick the same memory at the same moment as the other launchers.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)" && conda activate sowres-train; fi   # environment: environment.yml
L=training/a1_recipe
LOCK_CV=training/cv_runs/.gpu.lock
LOCK_B2=training/robustness/.gpu.lock
run() { min=$1; name=$2; shift 2
        exec 8>$LOCK_CV 9>$LOCK_B2
        while :; do
          flock 8; flock 9
          g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', *' -v m=$min '($1==0||$1==1||$1==3) && $2>=m' | sort -t, -k2 -nr | head -1 | cut -d, -f1)
          [ -n "$g" ] && break
          flock -u 9; flock -u 8; sleep 60
        done
        echo "$(date "+%F %T") start $name (GPU $g)" >> $L/status.log
        CUDA_VISIBLE_DEVICES=$g "$@" >> $L/log/$name.log 2>&1 &
        p=$!; sleep 60; flock -u 9; flock -u 8   # lets the run allocate its memory (and take its run number)
        wait $p; rc=$?
        echo "$(date "+%F %T") end $name exit $rc" >> $L/status.log; }
export -f run; export L LOCK_CV LOCK_B2
mkdir -p $L/log
cat $L/queue.txt | xargs -P 2 -L 1 bash -c 'run "$@"' _
echo "$(date "+%F %T") QUEUE FINISHED" >> $L/status.log
