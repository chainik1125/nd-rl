#!/bin/sh
# Pull a session's results. Usage: sh pull.sh <session> [--ssh <pod-id>]
#   default: bucket -> ~/.cache/nd-rl/figures/<session>/   (any time, any machine; what the worker uploaded)
#   --ssh:   also rsync /workspace/out/ from a live pod (watched sessions; brings textbook72 rows, which never go to the bucket)
set -e
. "$(dirname "$0")/common.sh"
SESSION=$1; [ -n "$SESSION" ] || { echo "usage: pull.sh <session> [--ssh <pod-id>]"; exit 1; }
mkdir -p "$CACHE/$SESSION"
if [ -n "${HF_TOKEN:-}" ]; then "$ROOT/code/.venv/bin/hf" buckets sync "$ND_BUCKET/$SESSION" "$CACHE/$SESSION" --format quiet 2>/dev/null && echo "bucket -> $CACHE/$SESSION" || echo "bucket sync skipped (bucket absent or no access; fine for watched sessions)"; fi
if [ "$2" = "--ssh" ] && [ -n "$3" ]; then
  sshinfo "$3" || exit 1
  rsync -az -e "$RSYNC_E" --exclude '*textbook72*' root@$IP:/workspace/out/ "$CACHE/$SESSION/"
  T72="$ROOT/docs/textbook-problem/textbook72/figures/$SESSION"; mkdir -p "$T72"
  rsync -az -e "$RSYNC_E" --include '*/' --include '*textbook72*' --exclude '*' root@$IP:/workspace/out/ "$T72/" && echo "textbook72 rows -> $T72 (gitignored)"
fi
ls "$CACHE/$SESSION" | head -40
