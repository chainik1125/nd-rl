#!/bin/sh
# Push code, inputs and the session manifest to a pod. Usage: sh push.sh <pod-id> <session> [--with-t72]
# Nothing large crosses the laptop uplink: checkpoints and mixes are downloaded on the pod by remote_setup.sh.
# textbook72 (sealed) goes up only with --with-t72, for a watched session; its rows are never uploaded to the bucket.
set -e
. "$(dirname "$0")/common.sh"
POD=$1; SESSION=$2; T72=$3
[ -n "$SESSION" ] || { echo "usage: push.sh <pod-id> <session> [--with-t72]"; exit 1; }
FORK=${DAN_FORK:-$HOME/.cache/nd-rl/fork_dan}
INPUTS="$ROOT/data/figures/inputs"
MANIFEST="$ROOT/experiments/figures/manifests/$SESSION.jsonl"
[ -s "$MANIFEST" ] || { echo "missing manifest $MANIFEST (one JSON job per line; see pod_worker.py)"; exit 1; }
[ -d "$INPUTS" ] && ls "$INPUTS"/*.jsonl >/dev/null 2>&1 || { echo "missing inputs in $INPUTS (v0,v1,hand14,batch3,lean_v2,batch4,fast128 .jsonl)"; exit 1; }
sshinfo "$POD" || exit 1
echo "pod $POD at $IP:$PORT"
$SSH root@$IP 'mkdir -p /workspace/nd-takehome /workspace/figures /workspace/ckpts /workspace/inputs /workspace/manifests /workspace/out'
rsync -az -e "$RSYNC_E" --exclude .git --exclude artifacts --exclude data --exclude figures --exclude __pycache__ --exclude '*.pt' \
  "$FORK/" root@$IP:/workspace/nd-takehome/
rsync -az -e "$RSYNC_E" --exclude __pycache__ "$ROOT/code/figures/" root@$IP:/workspace/figures/
rsync -az -e "$RSYNC_E" --exclude 'textbook72*' "$INPUTS/" root@$IP:/workspace/inputs/
rsync -az -e "$RSYNC_E" "$MANIFEST" root@$IP:/workspace/manifests/
[ -d "$ROOT/experiments/figures/vectors" ] && rsync -az -e "$RSYNC_E" "$ROOT/experiments/figures/vectors/" root@$IP:/workspace/vectors/ || true
if [ "$T72" = "--with-t72" ]; then
  rsync -az -e "$RSYNC_E" "$ROOT/docs/textbook-problem/textbook72/dan_eval/textbook72.jsonl" root@$IP:/workspace/inputs/textbook72.jsonl
  echo "textbook72 pushed: this is a WATCHED session; pull its rows with pull.sh --ssh and never let the worker upload them"
fi
$SSH root@$IP 'ls /workspace/inputs /workspace/manifests; du -sh /workspace/nd-takehome /workspace/figures'
