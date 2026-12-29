#!/bin/bash
# VLM scores on the diseases outside the 6.
#   setsid nohup bash training/second_opinion/vlm_unknown/run.sh > .../run.out 2>&1 &
# Three queues in parallel, one per GPU (GPUs 0, 1 and 2), one model per GPU at a time; GPU 3 is not used.
# vlm_judge.py is used unchanged; the model comes from the local cache (HF_HUB_OFFLINE=1, no download).
# At the end it launches summary.py.
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)" && conda activate sowres-train; fi   # environment: environment.yml
export HF_HUB_OFFLINE=1
D=training/second_opinion/vlm_unknown

queue() {  # gpu class_name...
  local g=$1; shift
  for c in "$@"; do
    echo "$(date '+%F %T') start $c (GPU $g)" >> $D/status.log
    CUDA_VISIBLE_DEVICES=$g python training/second_opinion/vlm_judge.py $D/run_$c --splits test --rationale-below 0 \
      > $D/log_$c.txt 2>&1
    echo "$(date '+%F %T') end $c exit $?" >> $D/status.log
  done
}

queue 0 brown_rot brown_spot &
queue 1 leaf_curl psa &
queue 2 scab sharka &
wait
python $D/summary.py > $D/summary.out 2>&1
echo "$(date '+%F %T') QUEUE FINISHED (summary exit $?)" >> $D/status.log
