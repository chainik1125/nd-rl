#!/bin/sh
# Pull a chain-recovery session's synced results from the private bucket. Usage: sh pull.sh <session>
#   -> ~/.cache/nd-rl/chain-recovery/<session>/s{0,1,2}/ and s{0,1,2}-replay/ (what the workers uploaded; nothing is read from a pod,
#   so this works at any time, from any machine with the token in .env). Override the cache root with ND_CR_CACHE.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../../figures/runpod/common.sh"
SESSION=$1; [ -n "$SESSION" ] || { echo "usage: pull.sh <session>" >&2; exit 1; }
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set (it lives in $ROOT/.env)" >&2; exit 1; }
DEST=${ND_CR_CACHE:-$HOME/.cache/nd-rl/chain-recovery}/$SESSION
mkdir -p "$DEST"
"$ROOT/code/.venv/bin/hf" buckets sync "$ND_BUCKET/chain-recovery/$SESSION" "$DEST" --format quiet
echo "bucket -> $DEST"
for S in "$DEST"/s0 "$DEST"/s0-replay "$DEST"/s1 "$DEST"/s1-replay "$DEST"/s2 "$DEST"/s2-replay "$DEST"/smoke; do
  [ -d "$S" ] || continue
  printf '%s: ' "$(basename "$S")"
  [ -f "$S/worker.status" ] && head -1 "$S/worker.status" | tr '\n' ' '
  [ -f "$S/gate.json" ] && printf 'gate=%s ' "$(tr -d '\n ' < "$S/gate.json")"
  [ -f "$S/completed.json" ] && printf 'completed '
  echo
done
