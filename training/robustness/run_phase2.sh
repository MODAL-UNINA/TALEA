#!/bin/bash
# Phase 2, part A. Uses GPU 2; once phase 1 has finished (QUEUE FINISHED in its status.log) also GPUs 0, 1 and 3.
# At most 3 runs at a time. First the 6 runs of the mu grid, then (with lr and mu chosen by summary_robustness)
# FedProx on the 5 folds and partial participation (10 runs).
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)" && conda activate sowres-train; fi   # environment: environment.yml
L=training/robustness
S=$L/status_phase2.log
run() { min=$1; name=$2; shift 2
        exec 9>$L/.gpu.lock
        while :; do
          flock 9
          if grep -q "QUEUE FINISHED" $L/status.log; then gpus=" 0 1 2 3 "; else gpus=" 2 "; fi
          g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', *' -v m=$min -v ok="$gpus" 'index(ok, " "$1" ") && $2>=m' | sort -t, -k2 -nr | head -1 | cut -d, -f1)
          [ -n "$g" ] && break
          flock -u 9; sleep 60
        done
        echo "$(date "+%F %T") start $name (GPU $g)" >> $S
        CUDA_VISIBLE_DEVICES=$g "$@" >> $L/log/$name.log 2>&1 &
        p=$!; sleep 60; flock -u 9
        wait $p; rc=$?
        echo "$(date "+%F %T") end $name exit $rc" >> $S; }
export -f run; export L S
mkdir -p $L/log
echo "$(date "+%F %T") phase 2 started" >> $S
python $L/make_queues_phase2.py --mu >> $S 2>&1 || exit 1
cat $L/queue_phase2_mu.txt | xargs -P 3 -L 1 bash -c 'run "$@"' _
python $L/make_queues_phase2.py --rest >> $S 2>&1 || { echo "$(date "+%F %T") mu cannot be chosen yet, stopping" >> $S; exit 1; }
cat $L/queue_phase2_rest.txt | xargs -P 3 -L 1 bash -c 'run "$@"' _
echo "$(date "+%F %T") QUEUE FINISHED" >> $S
