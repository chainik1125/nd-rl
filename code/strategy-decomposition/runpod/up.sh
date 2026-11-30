#!/bin/sh
# Create one self-terminating pod for a chain-recovery paired seed.
# Usage: sh up.sh [--dry-run] <session> <seed 0|1|2> [estimate-hours=22] [gpu ...]
#   The pod's environment carries the Hugging Face token as the Runpod Secret placeholder (NDRL_SECRET; override
#   with ND_RUNPOD_SECRET), ND_SESSION, ND_BUCKET, ND_DEADLINE (2 x estimate, UTC: worker.sh terminates the pod at
#   that time whether or not it is done) and CHAIN_USD_PER_HOUR. RUNPOD_API_KEY is the pod-scoped key Runpod injects
#   into every pod; nothing is placed over SSH. Bills from creation (~$0.59/h). Appends a START line to
#   docs/strategy-decomposition/spend.md. --dry-run prints the create command and exits without creating anything.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../../figures/runpod/common.sh"   # ROOT, ND_BUCKET (private nd-figures), RUNPOD_RATE, utc(); sources .env for the laptop only
SPEND="$ROOT/docs/strategy-decomposition/spend.md"
DRY=0; [ "$1" = "--dry-run" ] && { DRY=1; shift; }
SESSION=$1; SEED=$2; EST=${3:-22}
[ -n "$SESSION" ] && [ -n "$SEED" ] || { echo "usage: up.sh [--dry-run] <session> <seed 0|1|2> [estimate-hours=22] [gpu ...]" >&2; exit 1; }
echo "$SESSION" | grep -Eq '^[A-Za-z0-9_-]+$' || { echo "session must match [A-Za-z0-9_-]+ (worker.sh checks it)" >&2; exit 1; }
echo "$SEED" | grep -Eq '^[012]$' || { echo "seed must be 0, 1 or 2" >&2; exit 1; }
shift 2; [ $# -gt 0 ] && shift
GPUS=${*:-"NVIDIA A40|NVIDIA RTX A6000|NVIDIA L40S"}
TEMPLATE=${RUNPOD_TEMPLATE:-runpod-torch-v280}       # runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404 (Python 3.12), /workspace 50 GB
SECRET=${ND_RUNPOD_SECRET:-NDRL_SECRET}
NAME="nd-cr-$SESSION-s$SEED${ND_NAME_SUFFIX:-}"   # ND_NAME_SUFFIX=-replay for a parallel replay-only pod
MIN=$(awk -v h="$EST" 'BEGIN{printf "%d", h*2*60}')
DEADLINE=$(date -u -v+${MIN}M +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -d "+${MIN} minutes" +%Y-%m-%dT%H:%M:%SZ)
ENVJSON=$(printf '{"HF_TOKEN":"{{ RUNPOD_SECRET_%s }}","ND_SESSION":"%s","ND_BUCKET":"%s","ND_DEADLINE":"%s","CHAIN_USD_PER_HOUR":"%s","ND_OFFLINE":"1"}' \
  "$SECRET" "$SESSION" "$ND_BUCKET" "$DEADLINE" "$RUNPOD_RATE")
echo "$GPUS" | tr '|' '\n' | { while IFS= read -r GPU; do
  [ -n "$GPU" ] || continue
  CMD="runpodctl pod create --name $NAME --template-id $TEMPLATE --gpu-id \"$GPU\" --cloud-type SECURE --container-disk-in-gb 40 --ports 22/tcp --ssh --env '$ENVJSON' --wait --wait-timeout 10m"
  if [ "$DRY" = 1 ]; then echo "DRY RUN (nothing created): $CMD"; echo "ND_DEADLINE $DEADLINE (${EST} h estimate x 2); spend line would go to $SPEND"; exit 0; fi
  echo "$(utc) creating pod $NAME on '$GPU' (template $TEMPLATE, ND_DEADLINE $DEADLINE, secret $SECRET) ..." >&2
  if OUT=$(runpodctl pod create --name "$NAME" --template-id "$TEMPLATE" --gpu-id "$GPU" --cloud-type SECURE \
        --container-disk-in-gb 40 --ports "22/tcp" --ssh --env "$ENVJSON" --wait --wait-timeout 10m 2>&1); then
    POD=$(echo "$OUT" | sed -n 's/.*"id": *"\([^"]*\)".*/\1/p' | head -1)
    [ -n "$POD" ] || POD=$(runpodctl pod list 2>/dev/null | sed -n "s/.*\"id\": *\"\([^\"]*\)\".*$NAME.*/\1/p" | head -1)
    printf '| %s | %s | chain-recovery session %s seed %s%s START %s on %s, ND_DEADLINE %s (est. %s h), worker not yet started | | | |\n' \
      "$(date -u +%F)" "$POD" "$SESSION" "$SEED" "${ND_NAME_SUFFIX:-}" "$(utc)" "$GPU" "$DEADLINE" "$EST" >> "$SPEND"
    # runpodctl 3.1.1's --wait can return while the container is still being pulled, and `ssh info` lags behind
    # `pod get` (seen 2026-11-29); wait here until the pod record lists an SSH address, up to 25 min.
    T0=$(date +%s)
    while ! runpodctl pod get "$POD" 2>/dev/null | sed -n '/"ssh": *{/,/}/p' | grep -q '"ip"'; do
      if [ $(( $(date +%s) - T0 )) -gt 1500 ]; then echo "$(utc) $POD created but SSH not ready after 25 min; check 'runpodctl pod get $POD'" >&2; break; fi
      sleep 20
    done
    echo "$(utc) $POD SSH ready" >&2
    echo "$POD"
    exit 0
  fi
  echo "$(utc) '$GPU' not available: $(echo "$OUT" | tail -1)" >&2
done
echo "no pod created (every GPU in the list out of stock?)" >&2; exit 1; }
