#!/bin/bash
# Phase 1: waits for the CV to finish (QUEUE FINISHED in the CV status.log),
# then starts queue_phase1.txt on the GPUs in GPUS, at most 5 at a time.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)" && conda activate sowres-train; fi   # environment: environment.yml
L=training/robustness
GPUS=${GPUS:-"0 1 3"}
until grep -q "QUEUE FINISHED" training/cv_runs/status.log; do sleep 300; done
run() { min=$1; name=$2; shift 2
        exec 9>$L/.gpu.lock
        while :; do
          flock 9
          g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', *' -v m=$min -v ok=" $GPUS " 'index(ok, " "$1" ") && $2>=m' | sort -t, -k2 -nr | head -1 | cut -d, -f1)
          [ -n "$g" ] && break
          flock -u 9; sleep 60
        done
        echo "$(date "+%F %T") start $name (GPU $g)" >> $L/status.log
        CUDA_VISIBLE_DEVICES=$g "$@" >> $L/log/$name.log 2>&1 &
        p=$!; sleep 60; flock -u 9
        wait $p; rc=$?
        echo "$(date "+%F %T") end $name exit $rc" >> $L/status.log; }
export -f run; export L GPUS
mkdir -p $L/log
cat $L/queue_phase1.txt | xargs -P 5 -L 1 bash -c 'run "$@"' _
echo "$(date "+%F %T") QUEUE FINISHED" >> $L/status.log
