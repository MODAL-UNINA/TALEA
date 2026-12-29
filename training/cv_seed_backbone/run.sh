#!/bin/bash
# Seeds 1 and 2 on the folds for ConvNeXt-Tiny and VGG16-ECA, SCAFFOLD and FedAvg. 40 runs from queue.txt (written
# by make_queue.py), at most 5 at once. GPUs 1 and 3; GPU 0 only when training/jetson/.jetson_running does not
# exist, that is when the real federated runs on the Jetsons (whose server runs on GPU 0) have finished. Each run
# starts on the least busy allowed GPU with at least the memory given in the first column of queue.txt (MiB); a lock
# prevents two runs from picking the same memory at once.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)" && conda activate sowres-train; fi   # environment: environment.yml
L=training/cv_seed_backbone
LOCK=$L/.gpu.lock
JET=training/jetson/.jetson_running
run() { min=$1; name=$2; shift 2
        exec 9>$LOCK
        while :; do
          flock 9
          [ -e $JET ] && z=1 || z=0
          g=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', *' -v m=$min -v z=$z '($1==1||$1==3||($1==0&&z==0)) && $2>=m {print $3", "$1}' | sort -n | head -1 | cut -d, -f2 | tr -d " ")
          [ -n "$g" ] && break
          flock -u 9; sleep 60
        done
        echo "$(date "+%F %T") start $name (GPU $g)" >> $L/status.log
        CUDA_VISIBLE_DEVICES=$g "$@" >> $L/log/$name.log 2>&1 &
        p=$!; sleep 90; flock -u 9   # lets the run allocate its memory (and take its run number) before the next one
        wait $p; rc=$?
        echo "$(date "+%F %T") end $name exit $rc" >> $L/status.log; }
export -f run; export L LOCK JET
mkdir -p $L/log
cat $L/queue.txt | xargs -P 5 -L 1 bash -c 'run "$@"' _
echo "$(date "+%F %T") QUEUE FINISHED" >> $L/status.log
