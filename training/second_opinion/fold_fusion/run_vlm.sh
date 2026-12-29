#!/bin/bash
# VLM scores on the 3161 images of the folds.
# The 864 images already scored come from the cache; the others are scored here, only once.
# Same configuration (Qwen2.5-VL-7B bf16, prompt v2, side 1024); no textual rationale.
# GPU: one of 0, 1 and 3 with at least 24 GB free. It takes the same lock as the fold queue while it chooses the
# GPU and loads the model, so the two launchers do not choose the same memory at the same time.
# GPU=2 bash run_vlm.sh uses the given GPU without waiting.
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)" && conda activate sowres-train; fi   # environment: environment.yml
D=training/second_opinion/fold_fusion
L=training/cv_runs
MIN=24000
exec 9>$L/.gpu.lock
if [ -n "$GPU" ]; then
  flock 9; g=$GPU
else
  while :; do
    flock 9
    g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', *' -v m=$MIN '($1==0||$1==1||$1==3) && $2>=m' | sort -t, -k2 -nr | head -1 | cut -d, -f1)
    [ -n "$g" ] && break
    flock -u 9; sleep 120
  done
fi
echo "$(date "+%F %T") start VLM scores (GPU $g)" >> $D/status_vlm.log
CUDA_VISIBLE_DEVICES=$g python training/second_opinion/vlm_judge.py $D/run_vlm --splits test --rationale-below 0 >> $D/vlm.log 2>&1 &
p=$!; sleep 180; flock -u 9   # the model (about 16 GB) loads before the fold queue chooses again
wait $p; rc=$?
echo "$(date "+%F %T") end VLM scores exit $rc" >> $D/status_vlm.log
