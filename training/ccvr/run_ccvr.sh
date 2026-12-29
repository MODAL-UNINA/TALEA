#!/bin/bash
# Launches CCVR on the server: synthetic test, then DINOv2, ConvNeXt and VGG16-ECA in sequence.
# The job runs with nohup: it continues if the connection drops. The terminal follows the log to the end.
# Usage (from the repository root): bash training/ccvr/run_ccvr.sh
set -u
cd "$(dirname "$0")/../.."  # repository root
OUT=training/ccvr_exited
mkdir -p "$OUT"

# Python: an environment with the same torch version as the runs (config.json of run 132).
# The "python3" of an interactive shell is not activated in a non-interactive shell such as ssh.
TV=$(grep -o '"torch": "[^"]*"' training/runs/132_*/config.json | head -1 | cut -d'"' -f4)
echo "torch of the runs: $TV"
PY=""; FIRST=""
for c in "$HOME"/miniconda3/envs/sowres-train/bin/python python3 "$HOME"/miniconda3/bin/python "$HOME"/miniconda3/envs/*/bin/python \
         "$HOME"/anaconda3/bin/python "$HOME"/anaconda3/envs/*/bin/python \
         "$HOME"/miniforge3/bin/python "$HOME"/miniforge3/envs/*/bin/python; do
  [ -x "$(command -v "$c")" ] || continue
  v=$("$c" -c "import torch, torchvision, pandas; print(torch.__version__)" 2>/dev/null) || continue
  echo "  $c: torch $v"
  [ -z "$FIRST" ] && FIRST=$c
  if [ "$v" = "$TV" ] && [ -z "$PY" ]; then PY=$c; fi
done
if [ -z "$PY" ]; then
  PY=$FIRST
  echo "WARNING: no environment with torch $TV, using $PY (the check on the predictions will tell whether it is fine)"
fi
[ -n "$PY" ] || { echo "No python with torch found"; exit 1; }
echo "python: $PY"

# Between GPU 0 and 1, the one with less memory in use.
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', *' '$1==0||$1==1' | sort -t, -k2 -n | head -1 | cut -d, -f1)
[ -n "$GPU" ] || GPU=0
echo "GPU: $GPU"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

echo "== synthetic test"
if ! "$PY" training/ccvr/synthetic_test.py > "$OUT/synthetic_test.log" 2>&1; then
  tail -30 "$OUT/synthetic_test.log"; echo "SYNTHETIC TEST FAILED: no real runs"; exit 1
fi
tail -3 "$OUT/synthetic_test.log"

rm -f "$OUT/FINISHED"
nohup bash -c "
  export CUDA_VISIBLE_DEVICES=$GPU
  for spec in 'dinov2:132 134 159' 'convnext:130 131 166' 'vgg16:174 175 182'; do
    name=\${spec%%:*}; runs=\${spec#*:}
    echo \"===== \$name (run \$runs) \$(date +%H:%M)\"
    $PY training/ccvr/ccvr.py --runs \$runs --out $OUT/\$name || echo \"===== \$name FAILED\"
  done
  echo \"===== end \$(date +%H:%M)\"
  touch $OUT/FINISHED
" > "$OUT/everything.log" 2>&1 &
echo "launched (pid $!), log in $OUT/everything.log"

tail -n +1 -F "$OUT/everything.log" & T=$!
while [ ! -f "$OUT/FINISHED" ]; do sleep 20; done
sleep 2; kill $T
