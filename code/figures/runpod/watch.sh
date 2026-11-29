#!/bin/sh
# Optional watcher for WATCHED sessions (textbook72 on the pod): every 5 min tail the worker log; on ALL DONE pull over SSH and run down.sh.
# Usage: caffeinate -i sh watch.sh <pod-id> <session>
set -e
. "$(dirname "$0")/common.sh"
POD=$1; SESSION=$2; [ -n "$SESSION" ] || { echo "usage: watch.sh <pod-id> <session>"; exit 1; }
HERE=$(dirname "$0")
while :; do
  if ! runpodctl pod get "$POD" >/dev/null 2>&1; then
    echo "$(utc) pod $POD is gone (self-removed or cap): pulling from the bucket"; sh "$HERE/pull.sh" "$SESSION"; sh "$HERE/down.sh" "$POD"; exit 0
  fi
  sshinfo "$POD" 2>/dev/null || { sleep 60; continue; }
  LINE=$($SSH root@$IP "tail -1 /workspace/out/$SESSION.log 2>/dev/null" 2>/dev/null || true)
  echo "$(utc) $LINE"
  case "$LINE" in *"ALL DONE"*) sh "$HERE/pull.sh" "$SESSION" --ssh "$POD"; sh "$HERE/down.sh" "$POD"; exit 0;; esac
  sleep 300
done
