#!/bin/bash
# Matched heatmaps.
#   setsid nohup bash training/heatmap_matched/run.sh > training/heatmap_matched/run.out 2>&1 < /dev/null &
# One model per GPU (0, 1, 3: the project's GPUs), three seeds in a row. Each queue starts only if there are no other
# processes on its GPU. No downloads. At the end, heatmap_matched.py evaluate.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if command -v conda >/dev/null 2>&1; then eval "$(conda shell.bash hook)" && conda activate sowres-train; fi   # environment: environment.yml
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
D=training/heatmap_matched
mkdir -p $D/log
ora() { date '+%F %T'; }

queue() {  # queue <gpu> <run> <run> <run>
  local g=$1; shift
  local n
  n=$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | grep -c .)
  echo "$(ora) GPU $g: $n processes, $(nvidia-smi -i $g --query-gpu=memory.used,utilization.gpu --format=csv,noheader)" >> $D/status.log
  if [ "$n" -ne 0 ]; then echo "$(ora) GPU $g busy: runs $* not started" >> $D/status.log; return 1; fi
  for r in "$@"; do
    echo "$(ora) start run $r on GPU $g" >> $D/status.log
    CUDA_VISIBLE_DEVICES=$g python $D/heatmap_matched.py measure --run $r > $D/log/measure_$r.txt 2>&1
    echo "$(ora) end run $r exit $?" >> $D/status.log
  done
}

echo "$(ora) START (commit $(git rev-parse --short HEAD))" >> $D/status.log
queue 0 132 134 159 &
queue 1 130 131 166 &
queue 3 174 175 182 &
wait
python $D/heatmap_matched.py evaluate > $D/log/evaluate.txt 2>&1
echo "$(ora) evaluate exit $?" >> $D/status.log
echo "$(ora) QUEUE FINISHED" >> $D/status.log
