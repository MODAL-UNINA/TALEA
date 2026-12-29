#!/bin/bash
# Launches: grouped cross-validation, 5 folds.
# 30 federated runs (SCAFFOLD and FedAvg x DINOv2 lr 5e-5, ConvNeXt 3e-4, VGG16-ECA 1e-3) and 15 centralised, seed 42,
# recipes frozen from the final runs. Each run reads its fold with --split-file.
# GPU 3 as well. GPUs 0, 1 and 3: each run starts on the GPU with the most free memory, if that GPU has at least the
# memory given in the first column of queue.txt (MiB). At most 5 runs at once, in addition to the 3 started by run.sh.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)" && conda activate sowres-train; fi   # environment: environment.yml
L=training/cv_runs
run() { min=$1; name=$2; shift 2
        exec 9>$L/.gpu.lock
        while :; do
          flock 9
          g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', *' -v m=$min '($1==0||$1==1||$1==3) && $2>=m' | sort -t, -k2 -nr | head -1 | cut -d, -f1)
          [ -n "$g" ] && break
          flock -u 9; sleep 60
        done
        echo "$(date "+%F %T") start $name (GPU $g)" >> $L/status.log
        CUDA_VISIBLE_DEVICES=$g "$@" >> $L/$name.log 2>&1 &
        p=$!; sleep 60; flock -u 9   # lets the run allocate its memory (and take its run number) before the next one
        wait $p; rc=$?
        echo "$(date "+%F %T") end $name exit $rc" >> $L/status.log; }
export -f run; export L
cat $L/queue_rest.txt | xargs -P 5 -L 1 bash -c 'run "$@"' _
echo "$(date "+%F %T") QUEUE FINISHED" >> $L/status.log
