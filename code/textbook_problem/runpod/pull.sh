#!/bin/sh
# Pull a run's rows back (textbook72 rows to the gitignored folder), then remind to stop the pod. Usage: sh pull.sh <pod-id> <run-name> <local-experiment-dir>
set -e
POD=$1; RUN=$2; DEST=$3
[ -n "$DEST" ] || { echo "usage: pull.sh <pod-id> <run-name e.g. run_rl-continue_la_T1_best12_s0_r16_k256> <local experiment dir>"; exit 1; }
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
INFO=$(runpodctl ssh info "$POD")
IP=$(echo "$INFO" | sed -n 's/.*"ip": *"\([^"]*\)".*/\1/p' | head -1)
PORT=$(echo "$INFO" | sed -n 's/.*"port": *\([0-9]*\).*/\1/p' | head -1)
KEY=$(echo "$INFO" | sed -n 's/.*"path": *"\([^"]*\)".*/\1/p' | head -1)
SSH="ssh -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p $PORT"
mkdir -p "$DEST/$RUN" "$ROOT/docs/textbook-problem/textbook72/dan_eval_r16/$RUN"
rsync -az -e "$SSH" --exclude 'textbook72*' root@$IP:/workspace/out/$RUN/ "$DEST/$RUN/"
rsync -az -e "$SSH" --include 'textbook72*' --exclude '*' root@$IP:/workspace/out/$RUN/ "$ROOT/docs/textbook-problem/textbook72/dan_eval_r16/$RUN/"
ls -la "$DEST/$RUN"
echo "pulled. Now: runpodctl pod remove $POD   (then runpodctl pod list must be empty; record the cost in docs/textbook-problem/spend.md)"
