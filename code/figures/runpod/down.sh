#!/bin/sh
# Backstop: remove a pod we started and log its cost. Usage: sh down.sh <pod-id>
# Normally the worker removes its own pod; run this if the pod is still listed, or to write the spend line.
set -e
. "$(dirname "$0")/common.sh"
POD=$1; [ -n "$POD" ] || { echo "usage: down.sh <pod-id>"; exit 1; }
START=$(grep -- "| $POD |" "$SPEND" | sed -n 's/.*START \([0-9T:Z-]*\) .*/\1/p' | head -1)
if runpodctl pod get "$POD" >/dev/null 2>&1; then
  runpodctl pod remove "$POD" 2>/dev/null || runpodctl pod delete "$POD" 2>/dev/null || runpodctl pod stop "$POD"
  echo "removed $POD"
else
  echo "$POD is already gone (self-removed or terminated by the cap)"
fi
END=$(utc)
if [ -n "$START" ]; then
  H=$(python3 -c "import datetime as d,sys;a=d.datetime.strptime('$START','%Y-%m-%dT%H:%M:%SZ');b=d.datetime.strptime('$END','%Y-%m-%dT%H:%M:%SZ');print(round((b-a).total_seconds()/3600,2))")
  COST=$(awk -v h="$H" -v r="$RUNPOD_RATE" 'BEGIN{printf "%.2f", h*r}')
  printf '| %s | %s | END %s (<= %s h at $%s/h; replace with the console figure) | %s | $%s | |\n' "$(date -u +%F)" "$POD" "$END" "$H" "$RUNPOD_RATE" "$H" "$COST" >> "$SPEND"
  echo "logged <= $H h, ~\$$COST to $SPEND (fill the running total from the console)"
else
  echo "no START line for $POD in $SPEND; add the cost line by hand"
fi
LEFT=$(runpodctl pod list 2>/dev/null | grep -c '"id"' || true)
echo "pods still listed on the account: ${LEFT:-0} (must be 0 at the end of the day; never touch pods you did not start)"
