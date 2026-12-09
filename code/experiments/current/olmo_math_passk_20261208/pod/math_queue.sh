#!/usr/bin/env bash
# math_queue.sh <name>   (POD side; started by math_pod.sh queue|start under setsid + nohup + timeout)
#
# Runs the jobs of $MP_ROOT/queues/<name>/queue.txt in order on ONE GPU lane, so the GPU never waits between jobs:
#   - each line is "<tag> <ckpt> <pidfile> <draws>" (math_job.sh), or "X<stage> <ckpt> <pidfile> 0" for a continuation
#     job (math_cont.sh: Amendment 3); a job whose state/DONE exists is skipped;
#   - the file is re-read after every job, so lines appended while it runs (math_pod.sh enqueue) are run too; with
#     IDLE_WAIT=<s> the queue waits that long for new lines before it ends;
#   - while a job samples, the next line's checkpoint (if different and not yet verified) is PREFETCHED in the
#     background (math_weights.sh: download + verification), if the volume budget allows it (VOLUME_GB, default 250:
#     everything under the models and out trees, an unfinished download counted at full size, plus the new checkpoint
#     and a 10 GB margin; math_lib.py disk-claim checks and claims atomically, so two lanes never both take the last
#     room); state/prefetch.pg is removed when the prefetch ends;
#   - with DELETE_WEIGHTS=1, before each job and at the end, every checkpoint directory that no pending line of this
#     queue or of another RUNNING queue on this pod still needs and that is not in KEEP_WEIGHTS (comma list) is deleted,
#     only while nobody holds its use lock (a job takes it shared) or its download lock (a queue that is not running
#     holds no claim: started later, it downloads again); .complete and .verified go first, so a deletion cut short
#     never leaves a folder that math_weights.sh trusts;
#   - a failed job is retried RETRIES times (default 1: the sampler resumes; new seed), except refusals (2, 3, 5, 6),
#     a continuation declined by the budget rule (7), timeouts (124) and stops (143); then the queue goes on with the
#     next line;
#   - queues/<name>/tune.env (lines MAX_NUM_SEQS=<n> or GPU_MEM_UTIL=<x>, written by math_pod.sh tune) is read
#     before each job starts, so a setting can change for the next job without stopping the current one.
# Lane: GPUS (default 0; TENSOR_PARALLEL=2 -> 0,1). The queue holds flock on locks/gpu<i>.lock for each of its GPUs for
# its whole life (inherited by its jobs: MP_LANE_LOCKED), so two queues never share a GPU; two queues on different GPUs
# use different VLLM_PORT bases and compile caches (math_job.sh) and share the models directory safely (per-checkpoint
# download lock, use lock).
# State under queues/<name>/: queue.txt, queue.log, jobs.log (the jobs' own output), state/{pid,RUNNING,DONE,STOPPED,
# STOP (set by math_stop.sh: no further job), current, results ("<line> <tag> <ckpt> <rc>"), gpus, prefetch.pg}.
# env: as math_job.sh, plus DELETE_WEIGHTS (0), KEEP_WEIGHTS, VOLUME_GB (250), IDLE_WAIT (0), RETRIES (1),
#      PREFETCH (1), TO_DOWNLOAD (3600).
set -uo pipefail
NAME=${1:?usage: math_queue.sh <name>}
[[ $NAME =~ ^[A-Za-z0-9._-]{1,40}$ ]] || { echo "bad queue name"; exit 2; }
MP=${MP_ROOT:-/workspace/mp}
MODELS=${MODELS_ROOT:-/workspace/models}
PY=${PY:-python}
P=$MP/pod
CSV=${CKPT_CSV:-$MP/checkpoints.csv}
Q=$MP/queues/$NAME
QS=$Q/state
mkdir -p "$QS" "$MP/locks" "$MODELS"
utc() { date -u +%FT%TZ; }
log() { echo "$(utc) $*" | tee -a "$Q/queue.log"; }
[ -s "$Q/queue.txt" ] || { log "NO_QUEUE_FILE $Q/queue.txt"; exit 2; }
TP=${TENSOR_PARALLEL:-1}
case $TP in 1) GPUS=${GPUS:-0} ;; 2) GPUS=${GPUS:-0,1} ;; *) log "TENSOR_PARALLEL must be 1 or 2"; exit 2 ;; esac
[[ $GPUS =~ ^[0-9](,[0-9])?$ ]] || { log "bad GPUS=$GPUS"; exit 2; }
G1=${GPUS%%,*}; G2=${GPUS#*,}

exec 9> "$Q/queue.lock"
flock -n 9 || { log "QUEUE_LOCKED: queue $NAME is already running"; exit 3; }
exec 8> "$MP/locks/gpu$G1.lock"
flock -n 8 || { log "LANE_BUSY: gpu$G1 is held by another queue or job; not starting $NAME"; exit 3; }
if [ "$TP" = 2 ]; then
  exec 7> "$MP/locks/gpu$G2.lock"
  flock -n 7 || { log "LANE_BUSY: gpu$G2 is held by another queue or job; not starting $NAME"; exit 3; }
fi
export MP_LANE_LOCKED=$GPUS GPUS TENSOR_PARALLEL=$TP
rm -f "$QS/DONE" "$QS/STOPPED" "$QS/STOP" "$QS/current"
pg_gone() { [ -f "$QS/prefetch.pg" ] && ! kill -0 -- "-$(cat "$QS/prefetch.pg")" 2>/dev/null; }
pg_gone && rm -f "$QS/prefetch.pg"
echo "$$ $(ps -o pgid= $$ | tr -d ' ') $(utc) $NAME" > "$QS/pid"
echo "$GPUS" > "$QS/gpus"
echo "$(utc)" > "$QS/RUNNING"
log "QUEUE_START $NAME gpus=$GPUS tp=$TP delete_weights=${DELETE_WEIGHTS:-0} keep=${KEEP_WEIGHTS:-} volume_gb=${VOLUME_GB:-250}"

JP=""
on_term() { touch "$QS/STOP"; log "SIGTERM: no further job; stopping the current one"; [ -n "$JP" ] && kill -TERM "$JP" 2>/dev/null; }
trap on_term TERM INT

ck_ok() { [ -f "$MODELS/$1/.complete" ] && [ -f "$MODELS/$1/.verified" ]; }

apply_tune() {  # settings for the jobs started from now on (math_pod.sh tune)
  [ -f "$Q/tune.env" ] || return 0
  local k v
  while IFS='=' read -r k v; do
    case $k in
      MAX_NUM_SEQS) [[ $v =~ ^[0-9]{1,4}$ ]] || continue ;;
      GPU_MEM_UTIL) [[ $v =~ ^0\.[5-9][0-9]?$ ]] || continue ;;
      *) continue ;;
    esac
    if [ "${!k:-}" != "$v" ]; then export "$k=$v"; log "TUNE $k=$v (queues/$NAME/tune.env)"; fi
  done < "$Q/tune.env"
}
keep() { [[ ,${KEEP_WEIGHTS:-}, == *,$1,* ]]; }

cleanup_weights() {  # cleanup_weights <lines done in this queue>: delete checkpoints no pending line needs
  [ "${DELETE_WEIGHTS:-0}" = 1 ] || return 0
  local d x who
  for d in "$MODELS"/*/; do
    x=$(basename "$d")
    [ "$x" = tok ] && continue
    grep -q "^$x," "$CSV" || continue
    keep "$x" && continue
    who=$("$PY" "$P/math_lib.py" needed "$MP" "$x" --skip-queue "$NAME" --skip-upto "$1" 2>/dev/null)
    if [ -n "$who" ]; then log "WEIGHTS_KEPT $x: needed by $who"; continue; fi
    ( exec 4> "$MODELS/$x.use" 3> "$MODELS/$x.lock"
      flock -n -x 4 || { log "WEIGHTS_KEPT $x: in use by a job"; exit 0; }
      flock -n 3 || { log "WEIGHTS_KEPT $x: a download holds its lock"; exit 0; }
      rm -f "$MODELS/$x/.complete" "$MODELS/$x/.verified" && rm -rf "$MODELS/$x" \
        && log "WEIGHTS_DELETED $x (no pending line of any queue needs it)" )
  done
}

prefetch() {  # prefetch <index of the next line>: start the next different, unverified checkpoint's download
  [ "${PREFETCH:-1}" = 1 ] || return 0
  local cur=$1 nxt="" t c f k i claim
  pg_gone && rm -f "$QS/prefetch.pg"
  if [ -f "$QS/prefetch.pg" ]; then return 0; fi
  mapfile -t LINES < <("$PY" "$P/math_lib.py" queue-lines "$Q/queue.txt")
  for ((i = cur; i < ${#LINES[@]}; i++)); do
    read -r t c f k <<< "${LINES[$i]}"
    [ -f "$MP/out/$t/$c/state/DONE" ] && continue
    ck_ok "$c" && continue
    nxt=$c; break
  done
  [ -n "$nxt" ] || return 0
  if ! claim=$("$PY" "$P/math_lib.py" disk-claim "$MP" "$MODELS" "$CSV" "$nxt" --volume-gb "${VOLUME_GB:-250}"); then
    log "PREFETCH_SKIPPED $nxt: $claim"
    return 0
  fi
  ( exec 9>&- 8>&- 7>&- 6>&- 5>&-
    setsid nice -n 19 timeout --signal=TERM --kill-after=60 "${TO_DOWNLOAD:-3600}" bash "$P/math_weights.sh" "$nxt" \
      >> "$Q/prefetch_$nxt.log" 2>&1 < /dev/null &
    pg=$!
    echo "$pg" > "$QS/prefetch.pg"
    # the record goes when the prefetch's process group is gone, so a stop never signals a reused id
    ( while kill -0 -- "-$pg" 2>/dev/null; do sleep 5; done
      [ "$(cat "$QS/prefetch.pg" 2>/dev/null)" = "$pg" ] && rm -f "$QS/prefetch.pg" ) > /dev/null 2>&1 < /dev/null & )
  log "PREFETCH_START $nxt (pgid $(cat "$QS/prefetch.pg" 2>/dev/null); $claim; log prefetch_$nxt.log)"
}

i=0
idle0=""
while :; do
  [ -f "$QS/STOP" ] && { log "STOP flag: no further job"; break; }
  mapfile -t LINES < <("$PY" "$P/math_lib.py" queue-lines "$Q/queue.txt")
  if [ "$i" -ge "${#LINES[@]}" ]; then
    if [ "${IDLE_WAIT:-0}" -gt 0 ]; then
      [ -z "$idle0" ] && { idle0=$(date +%s); log "QUEUE_IDLE: waiting up to ${IDLE_WAIT} s for new lines"; }
      if [ $(( $(date +%s) - idle0 )) -lt "${IDLE_WAIT}" ]; then sleep 10; continue; fi
    fi
    break
  fi
  idle0=""
  read -r tag ck pf k <<< "${LINES[$i]}"
  i=$((i + 1))
  echo "$i $tag $ck" > "$QS/current"
  if [ -f "$MP/out/$tag/$ck/state/DONE" ]; then log "SKIP_DONE line $i: $tag $ck"; echo "$i $tag $ck skip" >> "$QS/results"; continue; fi
  cleanup_weights "$((i - 1))"
  apply_tune
  tries=0
  while :; do
    tries=$((tries + 1))
    log "JOB_START line $i: $tag $ck $pf $k (try $tries)"
    js=math_job.sh
    [[ $tag == X* ]] && js=math_cont.sh
    bash "$P/$js" "$tag" "$ck" "$pf" "$k" >> "$Q/jobs.log" 2>&1 &
    JP=$!
    # prefetch once the job samples (its weights are verified) or has ended
    while kill -0 "$JP" 2>/dev/null; do
      [ "$(cat "$MP/out/$tag/$ck/state/phase" 2>/dev/null)" = sample ] && break
      sleep "${QUEUE_POLL:-10}"
    done
    kill -0 "$JP" 2>/dev/null && [ ! -f "$QS/STOP" ] && prefetch "$i"
    wait "$JP"
    rc=$?
    while kill -0 "$JP" 2>/dev/null; do wait "$JP"; rc=$?; done
    JP=""
    log "JOB_END line $i: $tag $ck rc=$rc ($(cat "$MP/out/$tag/$ck/state/DONE" "$MP/out/$tag/$ck/state/FAILED" "$MP/out/$tag/$ck/state/DECLINED" 2>/dev/null | head -n 1 | cut -c1-200))"
    echo "$i $tag $ck $rc" >> "$QS/results"
    [ $rc = 0 ] && break
    [ -f "$QS/STOP" ] && break
    case $rc in 2 | 3 | 5 | 6 | 7 | 124 | 143) break ;; esac
    [ "$tries" -gt "${RETRIES:-1}" ] && break
    log "RETRY line $i: $tag $ck after rc=$rc (the sampler resumes with a new seed)"
  done
done
n_done=$(awk '$4 == 0 || $4 == "skip"' "$QS/results" 2>/dev/null | wc -l)
if [ -f "$QS/STOP" ]; then
  echo "$(utc) stopped at line $i" > "$QS/STOPPED"; log "QUEUE_STOPPED $NAME at line $i"
else
  [ "$i" -gt 0 ] && cleanup_weights "$i"
  echo "$(utc) lines=$i ok=$n_done" > "$QS/DONE"; log "QUEUE_DONE $NAME lines=$i ok_or_skipped=$n_done"
fi
rm -f "$QS/RUNNING" "$QS/current"
exit 0
