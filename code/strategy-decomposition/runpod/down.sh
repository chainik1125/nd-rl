#!/bin/sh
# Backstop: remove a chain-recovery pod we started and log its cost. Usage: sh down.sh <pod-id>
# Normally worker.sh terminates its own pod at the end or at ND_DEADLINE; run this if the pod is still listed, or to
# write the END spend line. Never touch pods you did not start.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../../figures/runpod/common.sh"
SPEND="$ROOT/docs/strategy-decomposition/spend.md"
POD=$1; [ -n "$POD" ] || { echo "usage: down.sh <pod-id>" >&2; exit 1; }
START=$(grep -- "| $POD |" "$SPEND" | sed -n 's/.*START \([0-9T:Z-]*\) .*/\1/p' | head -1)
[ -n "$START" ] || { echo "$POD has no START line in $SPEND: not a pod this harness created; refusing" >&2; exit 1; }
if runpodctl pod get "$POD" >/dev/null 2>&1; then
  runpodctl pod delete "$POD" 2>/dev/null || runpodctl pod stop "$POD"
  echo "removed $POD"
else
  echo "$POD is already gone (self-terminated)"
fi
END=$(utc)
H=$("$ROOT/code/.venv/bin/python" -c "import datetime as d;a=d.datetime.strptime('$START','%Y-%m-%dT%H:%M:%SZ');b=d.datetime.strptime('$END','%Y-%m-%dT%H:%M:%SZ');print(round((b-a).total_seconds()/3600,2))")
COST=$(awk -v h="$H" -v r="$RUNPOD_RATE" 'BEGIN{printf "%.2f", h*r}')
printf '| %s | %s | END %s (<= %s h at $%s/h; replace with the console figure) | %s | $%s | |\n' "$(date -u +%F)" "$POD" "$END" "$H" "$RUNPOD_RATE" "$H" "$COST" >> "$SPEND"
echo "logged <= $H h, ~\$$COST to $SPEND (fill the running total from the console)"
LEFT=$(runpodctl pod list 2>/dev/null | grep -c '"id"' || true)
echo "pods still listed on the account: ${LEFT:-0}"
