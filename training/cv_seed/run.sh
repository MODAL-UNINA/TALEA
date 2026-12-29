#!/bin/bash
# Two extra seeds on the folds for DINOv2 SCAFFOLD and FedAvg.
# 20 runs from queue.txt (written by make_queue.py). Only GPUs 0, 1 and 3 (the project's GPUs), at most 2 runs at
# once, alongside the robustness checks: each run starts on the least busy GPU among those with at least the memory
# given in the first column of queue.txt (MiB). It takes the same lock as the robustness checks while choosing the GPU,
# so the two launchers do not pick the same memory at the same moment.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)" && conda activate sowres-train; fi   # environment: environment.yml
L=training/cv_seed
LOCK=training/robustness/.gpu.lock
run() { min=$1; name=$2; shift 2
        exec 9>$LOCK
        while :; do
          flock 9
          g=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', *' -v m=$min '($1==0||$1==1||$1==3) && $2>=m {print $3", "$1}' | sort -n | head -1 | cut -d, -f2 | tr -d " ")
          [ -n "$g" ] && break
          flock -u 9; sleep 60
        done
        echo "$(date "+%F %T") start $name (GPU $g)" >> $L/status.log
        CUDA_VISIBLE_DEVICES=$g "$@" >> $L/log/$name.log 2>&1 &
        p=$!; sleep 90; flock -u 9   # lets the run allocate its memory (and take its run number) before the next one
        wait $p; rc=$?
        echo "$(date "+%F %T") end $name exit $rc" >> $L/status.log; }
export -f run; export L LOCK
mkdir -p $L/log
cat $L/queue.txt | xargs -P 2 -L 1 bash -c 'run "$@"' _
echo "$(date "+%F %T") QUEUE FINISHED" >> $L/status.log
