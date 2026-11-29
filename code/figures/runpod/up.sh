#!/bin/sh
# Create one self-sufficient pod for a session. Usage: sh up.sh <session> [estimate-hours=1.5] [gpu ...]
#   cap = ND_DEADLINE (2 x estimate, UTC) in the pod's env; the session's on-pod finisher terminates the pod at that time
#   with the pod-scoped key (Runpod has no create-time deadline: --terminate-after never worked, removed in runpodctl 2.12.0).
#   Secrets reach the pod via Runpod Secrets in --env.
# Bills from the moment the pod exists (~$0.59/h). Appends a start line to docs/figures/spend.md.
set -e
. "$(dirname "$0")/common.sh"
SESSION=$1; EST=${2:-1.5}; shift; [ $# -gt 0 ] && shift
[ -n "$SESSION" ] || { echo "usage: up.sh <session> [estimate-hours] [gpu ...]"; exit 1; }
GPUS=${*:-"NVIDIA A40|NVIDIA RTX A6000|NVIDIA L40S"}
TEMPLATE=${RUNPOD_TEMPLATE:-runpod-torch-v280}
MIN=$(awk -v h="$EST" 'BEGIN{printf "%d", h*2*60}')
DEADLINE=$(date -u -v+${MIN}M +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -d "+${MIN} minutes" +%Y-%m-%dT%H:%M:%SZ)
if [ "${ND_SECRETS:-0}" = "1" ]; then   # unattended variant: the two Runpod Secrets must exist (README)
  ENVJSON=$(printf '{"HF_TOKEN":"{{ RUNPOD_SECRET_HF_TOKEN_FIG }}","RUNPOD_API_KEY":"{{ RUNPOD_SECRET_RUNPOD_KEY_FIG }}","ND_SESSION":"%s","ND_BUCKET":"%s","ND_DEADLINE":"%s","ND_OFFLINE":"1"}' "$SESSION" "$ND_BUCKET" "$DEADLINE")
else                                        # watched session (default until the secrets exist): no upload, no self-remove; watch.sh pulls over SSH and removes
  ENVJSON=$(printf '{"ND_SESSION":"%s","ND_BUCKET":"%s","ND_DEADLINE":"%s","ND_OFFLINE":"1"}' "$SESSION" "$ND_BUCKET" "$DEADLINE")
  echo "watched session (ND_SECRETS=0): results are pulled over SSH; run watch.sh" >&2
fi
echo "$GPUS" | tr '|' '\n' | { while IFS= read -r GPU; do
  [ -n "$GPU" ] || continue
  echo "$(utc) creating pod nd-fig-$SESSION on '$GPU' (template $TEMPLATE, ND_DEADLINE $DEADLINE) ..." >&2
  if OUT=$(runpodctl pod create --name "nd-fig-$SESSION" --template-id "$TEMPLATE" --gpu-id "$GPU" --cloud-type SECURE \
        --container-disk-in-gb 40 --ports "22/tcp" --ssh --env "$ENVJSON" --wait --wait-timeout 10m 2>&1); then
    POD=$(echo "$OUT" | sed -n 's/.*"id": *"\([^"]*\)".*/\1/p' | head -1)
    [ -n "$POD" ] || POD=$(runpodctl pod list 2>/dev/null | sed -n "s/.*\"id\": *\"\([^\"]*\)\".*nd-fig-$SESSION.*/\1/p" | head -1)
    printf '| %s | %s | session %s START %s on %s, cap %s | | | |\n' "$(date -u +%F)" "$POD" "$SESSION" "$(utc)" "$GPU" "$DEADLINE" >> "$SPEND"
    echo "$POD"
    exit 0
  else
    echo "$OUT" | tail -3 >&2
    if echo "$OUT" | grep -q "answered ssh"; then   # 2026-11-18: the pod exists but the read-back failed (DNS); never create a second one
      POD=$(echo "$OUT" | sed -n 's/.*"id": *"\([^"]*\)".*/\1/p' | head -1); ADDR=$(echo "$OUT" | sed -n 's/.*ssh reachable at \([0-9.:]*\).*/\1/p' | head -1)
      printf '| %s | %s | session %s START %s on %s, cap none (created; read-back failed, ssh %s) | | | |\n' "$(date -u +%F)" "$POD" "$SESSION" "$(utc)" "$GPU" "$ADDR" >> "$SPEND"
      echo "$(utc) pod $POD created on '$GPU' but unreadable over the API; ssh $ADDR" >&2; echo "$POD"; exit 0
    fi
    echo "$(utc) '$GPU' not placed; trying the next GPU" >&2
  fi
done; exit 1; } || RC=$?
[ -z "${RC:-}" ] && exit 0
echo "no pod created (A40 and A6000 both out of stock?). Laptop fallback applies." >&2; exit 1
