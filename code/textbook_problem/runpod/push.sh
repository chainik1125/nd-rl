#!/bin/sh
# Push Dan's fork (code only), checkpoints and inputs to a pod. Usage: sh push.sh <pod-id> [ckpt-name ...]
# Nothing is created or started here; the pod must already exist (runbook step 1).
set -e
POD=$1; shift
[ -n "$POD" ] || { echo "usage: push.sh <pod-id> [ckpt-name ...]"; exit 1; }
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
CACHE=$HOME/.cache/nd-rl
INFO=$(runpodctl ssh info "$POD")
IP=$(echo "$INFO" | sed -n 's/.*"ip": *"\([^"]*\)".*/\1/p' | head -1)
PORT=$(echo "$INFO" | sed -n 's/.*"port": *\([0-9]*\).*/\1/p' | head -1)
KEY=$(echo "$INFO" | sed -n 's/.*"path": *"\([^"]*\)".*/\1/p' | head -1)
[ -n "$IP" ] && [ -n "$PORT" ] || { echo "ssh info not ready: $INFO"; exit 1; }
SSH="ssh -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p $PORT"
RS="rsync -az -e \"$SSH\""
echo "pod $POD at $IP:$PORT key $KEY"
$SSH root@$IP 'mkdir -p /workspace/nd-takehome /workspace/ckpts /workspace/inputs /workspace/out'
rsync -az -e "$SSH" --exclude .git --exclude artifacts --exclude data --exclude figures --exclude __pycache__ --exclude '*.pt' \
  "$CACHE/fork_dan/" root@$IP:/workspace/nd-takehome/
CK=${*:-rl-continue_la_T1_best12_s0_r16}
for c in $CK; do rsync -az -e "$SSH" "$CACHE/dan_ckpts/$c.pt" root@$IP:/workspace/ckpts/; done
rsync -az -e "$SSH" "$ROOT/experiments/textbook-problem/eval_dan_best_state/inputs/" root@$IP:/workspace/inputs/
rsync -az -e "$SSH" "$ROOT/docs/textbook-problem/textbook72/dan_eval/textbook72.jsonl" root@$IP:/workspace/inputs/textbook72.jsonl
$SSH root@$IP 'ls /workspace/ckpts /workspace/inputs; du -sh /workspace/nd-takehome'
