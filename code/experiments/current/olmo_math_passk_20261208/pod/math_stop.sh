#!/usr/bin/env bash
# math_stop.sh [<queue> ...]   (POD side; run by math_pod.sh stop)
# Stops the named queues (default: every queue with state/RUNNING): sets state/STOP (no further job starts), sends
# SIGTERM to the process group of the current job's foreground command (state/jobpg: the sampler's or the download's
# `timeout` group, which holds vLLM's engine-core child) and to the queue's prefetch group; the job then counts what
# it has and marks itself FAILED "stopped" (rc 143), and the queue ends STOPPED. After STOP_GRACE s (default 90)
# anything of those groups still alive gets SIGKILL, then the queue's own group SIGTERM. Only process groups recorded
# by this experiment's scripts are signalled, each checked to be a live group whose leader is that id. Never pkill.
# A stopped job resumes when its queue (or the job) is started again. env: MP_ROOT, STOP_GRACE.
set -uo pipefail
MP=${MP_ROOT:-/workspace/mp}
utc() { date -u +%FT%TZ; }
live_group() { [ -n "${1:-}" ] && [ "$(ps -o pgid= -p "$1" 2>/dev/null | tr -d ' ')" = "$1" ]; }
sig_group() {  # sig_group <signal> <label> <pgid>
  if live_group "$3"; then echo "$(utc) $1 $2 (pgid $3)"; kill "-$1" -- "-$3" 2>/dev/null; fi
}
queues=("$@")
if [ ${#queues[@]} = 0 ]; then
  for d in "$MP"/queues/*/; do [ -f "$d/state/RUNNING" ] && queues+=("$(basename "$d")"); done
fi
[ ${#queues[@]} = 0 ] && { echo "NOTHING_RUNNING: no queue has state/RUNNING"; exit 0; }
for q in "${queues[@]}"; do
  [[ $q =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad queue name $q"; continue; }
  QS=$MP/queues/$q/state
  [ -d "$QS" ] || { echo "NO_QUEUE $q"; continue; }
  touch "$QS/STOP"
  read -r qpid qpg _ < "$QS/pid" 2>/dev/null || { qpid=""; qpg=""; }
  cur=$(cat "$QS/current" 2>/dev/null)
  jpg=""
  if [ -n "$cur" ]; then
    read -r _ tag ck <<< "$cur"
    jpg=$(cat "$MP/out/$tag/$ck/state/jobpg" 2>/dev/null)
    [ -f "$MP/out/$tag/$ck/state/RUNNING" ] && date -u +%FT%TZ > "$MP/out/$tag/$ck/state/stop_requested"
    echo "$(utc) STOP $q: current job $tag $ck"
  fi
  sig_group TERM "job command of $q" "$jpg"
  sig_group TERM "prefetch of $q" "$(cat "$QS/prefetch.pg" 2>/dev/null)"
  for _ in $(seq 1 "${STOP_GRACE:-90}"); do
    { [ -n "$qpid" ] && kill -0 "$qpid" 2>/dev/null; } || break
    sleep 1
  done
  if [ -n "$qpid" ] && kill -0 "$qpid" 2>/dev/null; then
    sig_group KILL "job command of $q" "$jpg"
    sig_group TERM "queue $q" "$qpg"
    sleep 5
  fi
  if [ -n "$qpid" ] && kill -0 "$qpid" 2>/dev/null; then echo "STILL_ALIVE queue $q (pid $qpid)"; else echo "STOPPED $q"; fi
done
