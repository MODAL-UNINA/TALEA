#!/bin/bash
# Measurement of inference on Jetson0.
#   ~/sowres/code/start_inference.sh
# It changes no setting of the Jetson: it reads nvpmodel and docker ps, records tegrastats during the measurement
# and uses a docker image already present in a temporary container (--rm) that sees only ~/sowres.
set -euo pipefail
V=$HOME/sowres
LOG=$V/log/inference
IMG=${SOWRES_IMAGE:?docker image with PyTorch for Jetson, to be set in SOWRES_IMAGE}
mkdir -p "$LOG"
{ date -Is; hostname; nvpmodel -q 2>&1 || true; docker ps --format '{{.Names}} {{.Image}} {{.Status}}'; } \
    > "$LOG/context.txt"
tegrastats --interval 100 --logfile "$LOG/tegrastats.log" &
TP=$!
trap 'kill $TP 2>/dev/null || true' EXIT
docker run --rm --runtime nvidia --network none --shm-size 2g --user "$(id -u):$(id -g)" \
    -e TORCH_HOME=/sowres/torch_home -e HOME=/tmp -v "$V":/sowres --name sowres-inference \
    "$IMG" python3 /sowres/code/measure_inference.py --data /sowres/inference --log /sowres/log/inference \
    2>&1 | tee -a "$LOG/measure.out"
