#!/bin/bash
# Real federated client on this Jetson.
#   ~/sowres/code/start_client.sh <client_id> [http://<server-ip>:8765] [configuration]
# With a configuration the logs go to ~/sowres/log/<configuration>/; without, to ~/sowres/log/.
# It changes no setting of the Jetson: it reads nvpmodel and docker ps, records tegrastats while the client
# runs, and uses a docker image already present in a temporary container (--rm) that sees only ~/sowres.
set -euo pipefail
CID=${1:?client_id}
SERVER=${2:?server address, e.g. http://<server-ip>:8765}
V=$HOME/sowres
CONF=${3:-}
LOG=$V/log${CONF:+/$CONF}
IMG=${SOWRES_IMAGE:?docker image with PyTorch for Jetson, to be set in SOWRES_IMAGE}
mkdir -p "$LOG"
{ date -Is; hostname; nvpmodel -q 2>&1 || true; docker ps --format '{{.Names}} {{.Image}} {{.Status}}'; } \
    > "$LOG/context_client$CID.txt"
tegrastats --interval 200 --logfile "$LOG/tegrastats_client$CID.log" &
TP=$!
trap 'kill $TP 2>/dev/null || true' EXIT
docker run --rm --runtime nvidia --network host --shm-size 8g --user "$(id -u):$(id -g)" \
    -e TORCH_HOME=/sowres/torch_home -e HOME=/tmp -v "$V":/sowres --name "sowres-client$CID" \
    "$IMG" python3 /sowres/code/client.py --server "$SERVER" --data /sowres/client \
    --log "/sowres/log${CONF:+/$CONF}" --client-id "$CID" 2>&1 | tee -a "$LOG/client$CID.out"
