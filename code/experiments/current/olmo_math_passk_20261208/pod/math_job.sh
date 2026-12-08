#!/usr/bin/env bash
# math_job.sh <tag> <ckpt> <pidfile> <draws>   (POD side; normally started by math_queue.sh, one job at a time per lane)
#
# One sampling job end to end: weights present and verified -> Dan's olmo32/sample.py (unchanged, through
# sample_metrics.py) on <pidfile> x <draws> fresh draws -> completeness count -> DONE only if every (problem, draw) is
# present exactly once. Re-running a job that is not DONE resumes it: the samples file is repaired if a kill cut it,
# sample.py skips the draws already present, and the new attempt gets a new seed (math_lib.py: seed = f(tag, ckpt,
# attempt), injective), so resumed draws are fresh and nothing is repeated.
#
#   <tag>      A | B | C | D<round> | E | F | T<n> (smoke), optional p<part>; <ckpt> in checkpoints.csv
#              (F samples at Ai2's evaluation settings, T 0.6 / top_p 0.95; every other stage at 1.0 / 1.0)
#   <pidfile>  relative to $MP_ROOT (e.g. problems/all.pids): one pid per line
#   <draws>    draws per problem (one request per draw: --chunk 1, so chunk = chunk0 + draw index)
#
# Files under $MP_ROOT/out/<tag>/<ckpt>/:
#   samples.jsonl.gz  sample.py's rows (pid model rev job chunk i n_tok finish stop_reason text ids)
#   meta.jsonl        sample.py's meta line per attempt;  spec.json, pids.spec (pinned at the first attempt)
#   quarantine_a<k>.jsonl.gz  draws of interrupted attempt k set aside (length-selected; never analysed)
#   job.json          this attempt's settings and projections;  count.json  the completeness count
#   graded.jsonl      only with GRADE_ON_POD=1 (grade_math.py); the default is to grade on serrano
#   state/  RUNNING | DONE | FAILED ("<utc> rc=<n> <note>"), phase (download|sample|count|done), heartbeat, pid,
#           jobpg (process group of the current foreground command), attempts.jsonl, stop_requested
#   logs/   job.log, download.log, sampler_a<k>.log, metrics_a<k>.jsonl (vLLM preemptions, running, waiting, KV use,
#           generated tokens; every METRICS_SECONDS), progress.log (one line every PROGRESS_SECONDS: rows, tok/s,
#           preemptions, ...), attempts_summary.jsonl, gpu.log
# Exit: 0 DONE; 2 bad job or changed spec; 3 locked (job or GPU) or no setup; 4 weights in use; 5 GPU busy;
#       1 weights not verified; 6 no disk room for its own download within DISK_WAIT; 31 sampler ended but draws
#       are missing; 124 timeout; 143 stopped; else sampler's rc.
#
# env: MP_ROOT (/workspace/mp), MODELS_ROOT (/workspace/models), DAN_ROOT (/workspace/nd-takehome), PY (python),
#      CKPT_CSV ($MP_ROOT/checkpoints.csv), TENSOR_PARALLEL (1|2), GPUS (default 0, or 0,1 for TP=2),
#      MAX_NUM_SEQS (default 40 for TP=1, 128 for TP=2; RUNBOOK "Concurrency"), GPU_MEM_UTIL (0.92),
#      VERIFY_SHA (1), TO_DOWNLOAD (3600 s), TO_JOB (sampler timeout; refused if < 2 x projected; default
#      2 x pessimistic), GRADE_ON_POD (0), TO_GRADE (3600), HB_SECONDS (60), PROGRESS_SECONDS (300),
#      VOLUME_GB (250) and DISK_WAIT (3600 s) for a download of its own, SEED_POD_OFFSET (0; 1-60 only for a job
#      that another pod already ran: math_pod.sh seed guard),
#      METRICS_SECONDS (60), STALL_S (1200), OVERRUN_S (report threshold; default 1.5 x projected),
#      CENSOR_TAU_S (2700: on resume, draws of the interrupted attempt admitted later than this
#      before its stop are quarantined and redrawn; math_lib.py censor),
#      GPU_FREE_MIB (2000; empty = no GPU-memory gate), GPU_WAIT (120), MP_LANE_LOCKED (set by math_queue.sh),
#      MP_DRYRUN (1 = dry run: no nvidia-smi; MAX_TOKENS may differ from 32768), MAX_TOKENS (32768),
#      SAMPLING (rl | eval; fixed by the tag: eval for stage F only, refused elsewhere; F refuses rl).
set -uo pipefail
TAG=${1:?usage: math_job.sh <tag> <ckpt> <pidfile> <draws>}
CK=${2:?usage: math_job.sh <tag> <ckpt> <pidfile> <draws>}
PIDF=${3:?usage: math_job.sh <tag> <ckpt> <pidfile> <draws>}
K=${4:?usage: math_job.sh <tag> <ckpt> <pidfile> <draws>}
MP=${MP_ROOT:-/workspace/mp}
MODELS=${MODELS_ROOT:-/workspace/models}
DAN=${DAN_ROOT:-/workspace/nd-takehome}
PY=${PY:-python}
P=$MP/pod
CSV=${CKPT_CSV:-$MP/checkpoints.csv}
DRYRUN=${MP_DRYRUN:-0}
export HF_HOME=${HF_HOME:-/workspace/.hf} HF_HUB_DISABLE_TELEMETRY=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 OMP_NUM_THREADS=8
utc() { date -u +%FT%TZ; }

[[ $TAG =~ ^[A-Za-z0-9]{1,8}$ && $CK =~ ^[a-z][a-z0-9]{1,15}$ && $K =~ ^[0-9]{1,4}$ ]] \
  || { echo "BAD_ARGS tag=$TAG ckpt=$CK draws=$K"; exit 2; }
TP=${TENSOR_PARALLEL:-1}
case $TP in
  1) GPUS=${GPUS:-0}; S_DEF=40 ;;
  2) GPUS=${GPUS:-0,1}; S_DEF=128 ;;
  *) echo "TENSOR_PARALLEL must be 1 or 2"; exit 2 ;;
esac
[[ $GPUS =~ ^[0-9](,[0-9])?$ ]] || { echo "GPUS must be one GPU index or two (e.g. 0 or 0,1)"; exit 2; }
[ "$(tr ',' '\n' <<< "$GPUS" | wc -l)" = "$TP" ] || { echo "GPUS=$GPUS does not match TENSOR_PARALLEL=$TP"; exit 2; }
G1=${GPUS%%,*}; G2=${GPUS#*,}; LANE=${GPUS//,/}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-$S_DEF}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.92}
MAX_TOKENS=${MAX_TOKENS:-32768}
[[ $MAX_NUM_SEQS =~ ^[0-9]{1,4}$ ]] && [ "$MAX_NUM_SEQS" -ge 1 ] || { echo "bad MAX_NUM_SEQS"; exit 2; }
[[ $GPU_MEM_UTIL =~ ^0\.[5-9][0-9]?$ ]] || { echo "bad GPU_MEM_UTIL (0.50-0.99)"; exit 2; }
if [ "$MAX_TOKENS" != 32768 ] && [ "$DRYRUN" != 1 ]; then echo "MAX_TOKENS must stay 32768 (Ai2's RL setting)"; exit 2; fi

O=$MP/out/$TAG/$CK
ST=$O/state
LG=$O/logs
mkdir -p "$ST" "$LG" "$MP/locks" "$MODELS"
log() { echo "$(utc) $*" | tee -a "$LG/job.log"; }
[ -f "$ST/DONE" ] && { log "ALREADY_DONE $TAG $CK ($(cat "$ST/DONE"))"; exit 0; }

# ---- validate the job and derive its constants (REPO REV COMMIT CK_CODE CHUNK0 NPIDS TIMEOUT_S OVERRUN_S SAMPLE_SHA ...)
OVR_ENV=${OVERRUN_S:-}
envs=$("$PY" "$P/math_lib.py" job-env "$MP" "$TAG" "$CK" "$PIDF" "$K" --tp "$TP" --ckpt-csv "$CSV" \
  ${TO_JOB:+--to-job "$TO_JOB"} ${SAMPLING:+--sampling "$SAMPLING"} 2>&1) || { log "BAD_JOB $envs"; exit 2; }
eval "$envs"
[ -n "$OVR_ENV" ] && OVERRUN_S=$OVR_ENV   # a lower report threshold (tests); it reports, it never kills

STOPPED=0
CUR_PG=""
on_term() {
  STOPPED=1
  echo "$(utc)" > "$ST/stop_requested"
  log "SIGTERM received: stopping (current process group ${CUR_PG:-none})"
  [ -n "$CUR_PG" ] && kill -TERM -- "-$CUR_PG" 2>/dev/null
}
trap on_term TERM INT

# ---- locks: this job (fd 6), the lane's GPUs (fds 8, 7) unless the queue holds them, the weights in use (fd 5)
exec 6> "$ST/job.lock"
flock -n 6 || { log "JOB_LOCKED: $TAG $CK is running elsewhere on this pod"; exit 3; }
if [ "${MP_LANE_LOCKED:-}" != "$GPUS" ]; then
  exec 8> "$MP/locks/gpu$G1.lock"
  flock -n 8 || { log "GPU_LOCKED: gpu$G1 is held by another queue or job"; exit 3; }
  if [ "$TP" = 2 ]; then
    exec 7> "$MP/locks/gpu$G2.lock"
    flock -n 7 || { log "GPU_LOCKED: gpu$G2 is held by another queue or job"; exit 3; }
  fi
fi
grep -q "^GPU_OK" "$MP/meta/gpu_status" 2>/dev/null || { log "NO_SETUP or GPU_BAD ($MP/meta/gpu_status)"; exit 3; }
[ -s "$MODELS/tok/tokenizer.json" ] || { log "NO_TOKENIZER $MODELS/tok (run setup)"; exit 3; }
gpu_busy() {
  [ "$DRYRUN" = 1 ] && return 1
  [ -z "${GPU_FREE_MIB-2000}" ] && return 1
  command -v nvidia-smi > /dev/null 2>&1 || return 1
  nvidia-smi -i "$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
    | awk -v lim="${GPU_FREE_MIB-2000}" '$1 + 0 >= lim { b = 1 } END { exit !b }'
}
t_end=$(( $(date +%s) + ${GPU_WAIT:-120} ))
while gpu_busy && [ "$(date +%s)" -lt "$t_end" ]; do sleep 5; done
gpu_busy && { log "GPU_BUSY: memory in use on GPU(s) $GPUS; not started"; exit 5; }

# ---- attempt number, pinned spec, this attempt's seed
att=$(cat "$ST/attempts.jsonl" 2>/dev/null | wc -l)
[ "$att" -le 99 ] || { log "TOO_MANY_ATTEMPTS ($att)"; exit 2; }
spec=$("$PY" "$P/math_lib.py" pin-spec "$MP" "$O" "$TAG" "$CK" "$PIDF" "$K" --ckpt-csv "$CSV" --sampling "$SAMPLING" 2>&1) \
  || { log "SPEC_REFUSED $spec"; exit 2; }
POD_OFF=${SEED_POD_OFFSET:-0}
[[ $POD_OFF =~ ^[0-9]{1,2}$ ]] || { log "BAD SEED_POD_OFFSET=$POD_OFF"; exit 2; }
SEED=$("$PY" "$P/math_lib.py" seed "$TAG" "$CK_CODE" "$att" --pod-offset "$POD_OFF") || { log "SEED_FAILED"; exit 2; }
T0=$(date +%s)
"$PY" - "$O/job.json" tag="$TAG" stage="$STAGE" part="$PART" ckpt="$CK" ckpt_code="$CK_CODE" repo="$REPO" \
  revision="$REV" commit="$COMMIT" pidfile="$PIDF" n_pids="$NPIDS" draws="$K" expected="$((NPIDS * K))" \
  chunk0="$CHUNK0" attempt="$att" seed="$SEED" seed_pod_offset="$POD_OFF" tp="$TP" gpus="$GPUS" max_num_seqs="$MAX_NUM_SEQS" \
  gpu_mem_util="$GPU_MEM_UTIL" max_tokens="$MAX_TOKENS" projected_s="$PROJECTED_S" overrun_s="$OVERRUN_S" \
  timeout_s="$TIMEOUT_S" stall_s="${STALL_S:-1200}" start_t="$T0" start_utc="$(utc)" dryrun="$DRYRUN" \
  sampling="$SAMPLING" temperature="$TEMPERATURE" top_p="$TOP_P" sampler_sha256="$SAMPLE_SHA" << 'PYEOF'
import json, socket, sys
INTS = {"part", "ckpt_code", "n_pids", "draws", "expected", "chunk0", "attempt", "seed", "seed_pod_offset", "tp", "max_num_seqs",
        "max_tokens", "projected_s", "overrun_s", "timeout_s", "stall_s", "start_t"}
d = {}
for a in sys.argv[2:]:
    k, v = a.split("=", 1)
    d[k] = int(v) if k in INTS else float(v) if k in ("gpu_mem_util", "temperature", "top_p") else v
d["dryrun"] = d["dryrun"] == "1"
d["host"] = socket.gethostname()
json.dump(d, open(sys.argv[1], "w"), indent=1)
PYEOF
rm -f "$ST/DONE" "$ST/FAILED" "$ST/stop_requested" "$ST/jobpg"
echo "$(utc)" > "$ST/RUNNING"
echo "$$ $(ps -o pgid= $$ | tr -d ' ') $(utc) $TAG $CK" > "$ST/pid"
echo download > "$ST/phase"
log "JOB_START $TAG $CK attempt=$att seed=$SEED pids=$PIDF ($NPIDS) draws=$K expected=$((NPIDS * K)) chunk0=$CHUNK0" \
  "sampling=$SAMPLING (T $TEMPERATURE, top_p $TOP_P) tp=$TP gpus=$GPUS max_num_seqs=$MAX_NUM_SEQS" \
  "gpu_mem=$GPU_MEM_UTIL projected=${PROJECTED_S}s" \
  "overrun=${OVERRUN_S}s timeout=${TIMEOUT_S}s"

# ---- heartbeat: progress, STALL / OVERRUN reports (never a kill), GPU line. Holds no lock.
HB_S=${HB_SECONDS:-60}
PR_S=${PROGRESS_SECONDS:-300}
STALL_EVERY=${STALL_S:-1200}
( exec 9>&- 8>&- 7>&- 6>&- 5>&-
  trap - TERM INT
  last_pr=0; last_stall=0; last_over=0
  while sleep "$HB_S"; do
    now=$(date +%s)
    line=$(STALL_S=$STALL_EVERY "$PY" "$P/math_lib.py" progress "$O" 2>&1 | tail -n 1)
    echo "$now $line" > "$ST/heartbeat.tmp" && mv "$ST/heartbeat.tmp" "$ST/heartbeat"
    if [ $((now - last_pr)) -ge "$PR_S" ]; then echo "$(utc) $line" >> "$LG/progress.log"; last_pr=$now; fi
    if [[ $line == *FLAGS=*STALL* ]] && [ $((now - last_stall)) -ge "$STALL_EVERY" ]; then
      echo "$(utc) STALL (report only; the job keeps running): $line" | tee -a "$LG/progress.log" >> "$LG/job.log"
      last_stall=$now
    fi
    if [ $((now - T0)) -gt "$OVERRUN_S" ] && [ $((now - last_over)) -ge 3600 ]; then
      echo "$(utc) OVERRUN (report only): $((now - T0)) s > ${OVERRUN_S} s; $line" | tee -a "$LG/progress.log" >> "$LG/job.log"
      last_over=$now
    fi
    [ "$DRYRUN" = 1 ] || echo "$(utc) $(nvidia-smi -i "$GPUS" --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | tr '\n' ' ')" >> "$LG/gpu.log"
  done ) > /dev/null 2>&1 &
HB=$!
trap 'kill $HB 2>/dev/null' EXIT

run_fg() {  # run_fg <timeout s> <log file> <cmd...>: under `timeout` (its own process group, recorded in state/jobpg)
  local to=$1 lf=$2 rc
  shift 2
  timeout --signal=TERM --kill-after=120 "$to" "$@" >> "$lf" 2>&1 &
  CUR_PG=$!
  echo "$CUR_PG" > "$ST/jobpg"
  wait "$CUR_PG"
  rc=$?
  while kill -0 "$CUR_PG" 2>/dev/null; do wait "$CUR_PG"; rc=$?; done  # a trapped TERM interrupts `wait`
  CUR_PG=""
  return $rc
}

finish() {  # finish <rc> <note>
  local rc=$1 note=$2
  [ -f "$ST/stop_requested" ] && STOPPED=1   # math_stop.sh marks a stop before it signals the sampler's group
  [ "$STOPPED" = 1 ] && [ "$rc" != 0 ] && { rc=143; note="stopped; $note"; }
  echo done > "$ST/phase"
  rm -f "$ST/RUNNING" "$ST/jobpg"
  if [ "$rc" = 0 ]; then echo "$(utc) rc=0 $note" > "$ST/DONE"; log "JOB_DONE $TAG $CK $note"
  else echo "$(utc) rc=$rc $note" > "$ST/FAILED"; log "JOB_FAILED $TAG $CK rc=$rc $note"; fi
  kill $HB 2>/dev/null
  echo "$(date +%s) $("$PY" "$P/math_lib.py" progress "$O" 2>&1 | tail -n 1)" > "$ST/heartbeat"
  exit "$rc"
}
[ "$STOPPED" = 1 ] && finish 143 "before the download"

# ---- weights: a shared lock first (no queue deletes them while this job needs them), then fetch + verify
exec 5<> "$MODELS/$CK.use"   # read-write: on NFS a shared flock needs a readable descriptor
flock -s -w 900 5 || finish 4 "could not take a shared lock on $MODELS/$CK.use"
# a download of its own (no prefetch got them) must fit the volume budget: claim the room atomically
# (math_lib.py disk-claim), waiting up to DISK_WAIT s for another lane's queue to delete finished weights
if [ ! -d "$MODELS/$CK" ]; then
  dw_end=$(( $(date +%s) + ${DISK_WAIT:-3600} )); dw_logged=0
  until claim=$("$PY" "$P/math_lib.py" disk-claim "$MP" "$MODELS" "$CSV" "$CK" --volume-gb "${VOLUME_GB:-250}"); do
    [ "$dw_logged" = 0 ] && { log "DISK_WAIT $CK: $claim"; dw_logged=1; }
    [ "$STOPPED" = 1 ] && finish 143 "while waiting for disk room"
    [ "$(date +%s)" -lt "$dw_end" ] || finish 6 "no disk room for $CK within ${DISK_WAIT:-3600} s: $claim"
    sleep 30
  done
  log "DISK_CLAIM $claim"
fi
run_fg "${TO_DOWNLOAD:-3600}" "$LG/download.log" env MP_ROOT="$MP" MODELS_ROOT="$MODELS" CKPT_CSV="$CSV" PY="$PY" \
  bash "$P/math_weights.sh" "$CK"
rc=$?
[ $rc = 0 ] || finish "$rc" "weights not present and verified (logs/download.log: $(tail -n 1 "$LG/download.log" | cut -c1-200))"
log "WEIGHTS_OK $CK ($(cut -c1-200 "$MODELS/$CK/.verified"))"
[ "$STOPPED" = 1 ] && finish 143 "before sampling"

# ---- after an interrupted attempt: quarantine its draws admitted within CENSOR_TAU_S of the stop
# (finished or not; a stop keeps short ones and cuts long ones, so they are all redrawn), then
# rewrite a samples file cut by a kill before sample.py appends to it
if [ "$att" -ge 1 ] && [ -f "$LG/requests_a$((att - 1)).jsonl" ]; then
  prev_s=$("$PY" -c 'import json, sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])["max_num_seqs"])' "$ST/attempts.jsonl")
  cen=$("$PY" "$P/math_lib.py" censor "$O" "$((att - 1))" --tau "${CENSOR_TAU_S:-2700}" --max-num-seqs "$prev_s") \
    || finish 2 "censor failed: $cen"
  log "CENSOR attempt $((att - 1)): $cen"
fi
rep=$("$PY" "$P/math_lib.py" repair "$O/samples.jsonl.gz") || finish 2 "repair failed: $rep"
rows_before=$("$PY" -c 'import json, sys; print(json.loads(sys.argv[1])["rows"])' "$rep")
[[ $rep == *'"rewritten": true'* ]] && log "SAMPLES_REPAIRED $rep"
"$PY" - "$ST/attempts.jsonl" "$att" "$SEED" "$rows_before" "$(utc)" "$TP" "$GPUS" "$MAX_NUM_SEQS" "$GPU_MEM_UTIL" "$POD_OFF" << 'PYEOF'
import json, sys
a = sys.argv[2:]
with open(sys.argv[1], "a") as f:
    f.write(json.dumps({"attempt": int(a[0]), "seed": int(a[1]), "rows_before": int(a[2]), "start_utc": a[3],
                        "tp": int(a[4]), "gpus": a[5], "max_num_seqs": int(a[6]), "gpu_mem_util": float(a[7]),
                        "seed_pod_offset": int(a[8])}) + "\n")
PYEOF

# ---- the sampler file: the pinned sample.py (RL settings), or for stage F a generated copy that differs
# in exactly the two constants TEMPERATURE = 0.6 and TOP_P = 0.95 (checked; the pinned file is not written)
if [ "$SAMPLING" = eval ]; then
  SAMPLER=$MP/gen/sample_eval.py
  mkdir -p "$MP/gen"
  gen=$("$PY" "$P/math_lib.py" eval-sampler "$DAN/olmo32/sample.py" "$SAMPLER" 2>&1) || finish 2 "eval sampler refused: $gen"
  log "$gen"
else
  SAMPLER=$DAN/olmo32/sample.py
fi

# ---- sample: Dan's sampler (unchanged, or the checked copy for F); one request per draw
echo sample > "$ST/phase"
log "SAMPLER_START attempt=$att seed=$SEED rows_before=$rows_before (log: logs/sampler_a$att.log)"
run_fg "$TIMEOUT_S" "$LG/sampler_a$att.log" env CUDA_VISIBLE_DEVICES="$GPUS" VLLM_ATTENTION_BACKEND=FLASH_ATTN \
  VLLM_PORT=$((29500 + 100 * G1)) VLLM_CACHE_ROOT="$MP/cache/lane$LANE/vllm" TRITON_CACHE_DIR="$MP/cache/lane$LANE/triton" \
  HF_HUB_OFFLINE=1 \
  "$PY" -u "$P/sample_metrics.py" --metrics-log "$LG/metrics_a$att.jsonl" --request-log "$LG/requests_a$att.jsonl" \
  --interval "${METRICS_SECONDS:-60}" \
  --expect-sha256 "$SAMPLE_SHA" -- "$SAMPLER" \
  --model "$MODELS/$CK" --tokenizer "$MODELS/tok" --name "$CK" --rev "$REV" --problems "$MP/problems/problems.jsonl" \
  --pids "@$O/pids.spec" --n "$K" --chunk 1 --chunk0 "$CHUNK0" --seed "$SEED" --job "${TAG}_$CK" --tp "$TP" \
  --gpu_mem "$GPU_MEM_UTIL" --max_num_seqs "$MAX_NUM_SEQS" --max_tokens "$MAX_TOKENS" --order given \
  --out "$O/samples.jsonl.gz" --meta "$O/meta.jsonl"
src=$?
summ=$("$PY" "$P/math_lib.py" summary "$O" "$att" "$src" 2>&1 | tail -n 1)
echo "$summ" >> "$LG/attempts_summary.jsonl"
log "SAMPLER_END rc=$src $summ"

# ---- count: DONE only when every (problem, draw) is present exactly once
echo count > "$ST/phase"
cnt=$("$PY" "$P/math_lib.py" count "$O" --write 2>> "$LG/job.log")
crc=$?
log "COUNT $cnt"
if [ $crc = 0 ]; then
  [ "$src" = 0 ] || log "note: the sampler exited rc=$src after writing every draw"
  if [ "${GRADE_ON_POD:-0}" = 1 ]; then
    echo grade > "$ST/phase"
    if OLMO32_DIR="$DAN/olmo32" PYTHONPATH="$MP/gradelib" timeout "${TO_GRADE:-3600}" "$PY" "$MP/grade_math.py" \
         "$O/samples.jsonl.gz" --out "$O/graded.jsonl" --problems "$MP/problems/problems.jsonl" >> "$LG/grade.log" 2>&1; then
      log "GRADED on the pod -> graded.jsonl"
    else log "GRADE_FAILED on the pod (the samples are complete; grade on serrano): logs/grade.log"; fi
  fi
  finish 0 "$cnt"
fi
[ "$src" = 0 ] && src=31
finish "$src" "$cnt"
