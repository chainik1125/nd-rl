#!/usr/bin/env bash
# math_cont.sh <X tag> <ckpt> <pidfile> 0   (POD side; normally started by math_queue.sh for a line whose tag is X...)
#
# One continuation job end to end (PREREG Amendment 3): every draw of the source jobs on <ckpt> that was cut at the
# 32,768-token cap (finish = length) and whose pid is in <pidfile> is continued from its exact token prefix by
# pod/math_cont.py (through sample_metrics.py: vLLM metrics, request log), until the model stops or the 65,536-token
# context is full. The same machinery as math_job.sh: locks, weights (shared use lock, disk claim, download and
# verification), attempts with new seeds (math_lib.py seed: XA 91, XB 92, XC 93, XD 94, XE 95, XL 97, XT 98),
# heartbeat, progress, STALL / OVERRUN reports, censoring of an interrupted attempt, repair of a cut gzip, a completeness
# count (DONE only when every pinned cut draw is continued exactly once). math_job.sh itself is unchanged.
#
#   <X tag>    XA | XB | XC | XD (every D round) | XE | XL (every ladder round) | XT: continue the cut draws of out/A/<ckpt>,
#              out/B/<ckpt>, ... (every source job must be DONE and complete: run it after that stage has ended)
#   <pidfile>  relative to $MP_ROOT: the pids whose cut draws are continued (problems/all.pids for A, ...)
#   0          the draws field of a queue line (every cut draw)
#
# Budget rule (Amendments 2 and 3): before each attempt, spent = (now - POD_CREATED) x PRICE; projected = the draws
# still to continue x CONT_L tokens / CONT_R tok/s + 15 min, x PRICE; if spent + projected > BUDGET_LIMIT the job is not
# started: state/DECLINED and a DECLINED_BUDGET line, exit 7 (the queue goes on with its next line, no retry).
# Files under $MP_ROOT/out/<X tag>/<ckpt>/: spec.json and cont.jsonl (pinned at the first attempt: the sources with the
# sha256 of each samples file, the cut draws in submission order), pids.spec, samples.jsonl.gz (math_cont.py's rows),
# meta.jsonl, quarantine_a<k>.jsonl.gz, job.json, count.json, state/ and logs/ as math_job.sh.
# Exit: 0 DONE; 2 bad job, refused rows or changed spec; 3 locked or no setup, or an engine echo mismatch; 4 weights in use;
#       5 GPU busy; 1 weights not verified; 6 no disk room; 7 declined by the budget rule; 31 draws missing; 124 timeout;
#       143 stopped.
# env: as math_job.sh (MP_ROOT, MODELS_ROOT, DAN_ROOT, PY, CKPT_CSV, GPUS, GPU_MEM_UTIL, VERIFY_SHA, TO_DOWNLOAD, TO_JOB,
#      HB_SECONDS, PROGRESS_SECONDS, VOLUME_GB, DISK_WAIT, SEED_POD_OFFSET, METRICS_SECONDS, STALL_S, OVERRUN_S,
#      CENSOR_TAU_S, GPU_FREE_MIB, GPU_WAIT, MP_LANE_LOCKED, MP_DRYRUN), plus
#      MAX_NUM_SEQS (default 16: about 13 sequences fit the KV pool at the full 65,536 tokens; RUNBOOK section 12),
#      MAX_MODEL_LEN (65536; only a dry run may set another value), CONT_MARGIN (8),
#      BUDGET_LIMIT ($, required), POD_CREATED (UTC, YYYY-MM-DDTHH:MM:SSZ, required), PRICE ($/h of the pod, required),
#      CONT_L (15000 tokens per continued draw), CONT_R (450 tok/s).
# Tensor parallel is not offered here (TP=1).
set -uo pipefail
TAG=${1:?usage: math_cont.sh <X tag> <ckpt> <pidfile> 0}
CK=${2:?usage: math_cont.sh <X tag> <ckpt> <pidfile> 0}
PIDF=${3:?usage: math_cont.sh <X tag> <ckpt> <pidfile> 0}
K=${4:?usage: math_cont.sh <X tag> <ckpt> <pidfile> 0}
MP=${MP_ROOT:-/workspace/mp}
MODELS=${MODELS_ROOT:-/workspace/models}
DAN=${DAN_ROOT:-/workspace/nd-takehome}
PY=${PY:-python}
P=$MP/pod
CSV=${CKPT_CSV:-$MP/checkpoints.csv}
DRYRUN=${MP_DRYRUN:-0}
export HF_HOME=${HF_HOME:-/workspace/.hf} HF_HUB_DISABLE_TELEMETRY=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 OMP_NUM_THREADS=8
utc() { date -u +%FT%TZ; }

[[ $TAG =~ ^X[ABCDELT]$ && $CK =~ ^[a-z][a-z0-9]{1,15}$ && $K == 0 ]] \
  || { echo "BAD_ARGS tag=$TAG ckpt=$CK draws=$K (want X<A|B|C|D|E|L|T> <ckpt> <pidfile> 0)"; exit 2; }
[ "${TENSOR_PARALLEL:-1}" = 1 ] || { echo "continuations run with TENSOR_PARALLEL=1"; exit 2; }
TP=1
GPUS=${GPUS:-0}
[[ $GPUS =~ ^[0-9]$ ]] || { echo "GPUS must be one GPU index"; exit 2; }
G1=$GPUS; LANE=$GPUS
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.92}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
MARGIN=${CONT_MARGIN:-8}
[[ $MAX_NUM_SEQS =~ ^[0-9]{1,4}$ ]] && [ "$MAX_NUM_SEQS" -ge 1 ] || { echo "bad MAX_NUM_SEQS"; exit 2; }
[[ $GPU_MEM_UTIL =~ ^0\.[5-9][0-9]?$ ]] || { echo "bad GPU_MEM_UTIL (0.50-0.99)"; exit 2; }
[[ $MARGIN =~ ^[0-9]{1,3}$ ]] || { echo "bad CONT_MARGIN"; exit 2; }
if [ "$MAX_MODEL_LEN" != 65536 ] && [ "$DRYRUN" != 1 ]; then echo "MAX_MODEL_LEN must stay 65536 (the models' context)"; exit 2; fi

O=$MP/out/$TAG/$CK
ST=$O/state
LG=$O/logs
mkdir -p "$ST" "$LG" "$MP/locks" "$MODELS"
log() { echo "$(utc) $*" | tee -a "$LG/job.log"; }
[ -f "$ST/DONE" ] && { log "ALREADY_DONE $TAG $CK ($(cat "$ST/DONE"))"; exit 0; }
for v in BUDGET_LIMIT POD_CREATED PRICE; do
  [ -n "${!v:-}" ] || { log "BAD_JOB the budget rule needs $v (BUDGET_LIMIT, POD_CREATED, PRICE)"; exit 2; }
done
[[ $POD_CREATED =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]] || { log "BAD_JOB POD_CREATED=$POD_CREATED"; exit 2; }

# ---- validate the job: the source jobs, their cut draws (TAG CK_CODE COMMIT N_CUT SOURCES CONT_SHA TIMEOUT_S ...)
OVR_ENV=${OVERRUN_S:-}
envs=$("$PY" "$P/math_lib.py" cont-env "$MP" "$TAG" "$CK" "$PIDF" --ckpt-csv "$CSV" ${TO_JOB:+--to-job "$TO_JOB"} 2>&1) \
  || { log "BAD_JOB $envs"; exit 2; }
eval "$envs"
[ -n "$OVR_ENV" ] && OVERRUN_S=$OVR_ENV

STOPPED=0
CUR_PG=""
on_term() {
  STOPPED=1
  echo "$(utc)" > "$ST/stop_requested"
  log "SIGTERM received: stopping (current process group ${CUR_PG:-none})"
  [ -n "$CUR_PG" ] && kill -TERM -- "-$CUR_PG" 2>/dev/null
}
trap on_term TERM INT

# ---- locks: this job (fd 6), the lane's GPU (fd 8) unless the queue holds it, the weights in use (fd 5)
exec 6> "$ST/job.lock"
flock -n 6 || { log "JOB_LOCKED: $TAG $CK is running elsewhere on this pod"; exit 3; }
if [ "${MP_LANE_LOCKED:-}" != "$GPUS" ]; then
  exec 8> "$MP/locks/gpu$G1.lock"
  flock -n 8 || { log "GPU_LOCKED: gpu$G1 is held by another queue or job"; exit 3; }
fi
grep -q "^GPU_OK" "$MP/meta/gpu_status" 2>/dev/null || { log "NO_SETUP or GPU_BAD ($MP/meta/gpu_status)"; exit 3; }
[ -s "$MODELS/tok/tokenizer.json" ] || { log "NO_TOKENIZER $MODELS/tok (run setup)"; exit 3; }

# ---- pin the job (first attempt) or check it is unchanged; then the budget rule
spec=$("$PY" "$P/math_lib.py" cont-spec "$MP" "$O" "$TAG" "$CK" "$PIDF" --max-model-len "$MAX_MODEL_LEN" --margin "$MARGIN" \
  --ckpt-csv "$CSV" 2>&1) || { log "SPEC_REFUSED $spec"; exit 2; }
bud=$("$PY" "$P/math_lib.py" cont-budget "$O" --pod-created "$POD_CREATED" --price "$PRICE" --limit "$BUDGET_LIMIT" \
  ${CONT_L:+--cont-l "$CONT_L"} ${CONT_R:+--cont-r "$CONT_R"} 2>&1)
brc=$?
if [ $brc = 7 ]; then
  echo "$(utc) $bud" > "$ST/DECLINED"
  log "DECLINED_BUDGET $TAG $CK: spent + projected cost of this job would pass \$$BUDGET_LIMIT; not started: $bud"
  exit 7
fi
[ $brc = 0 ] || { log "BAD_JOB budget check failed: $bud"; exit 2; }
rm -f "$ST/DECLINED"
log "BUDGET_OK $TAG $CK $bud"

gpu_busy() {
  [ "$DRYRUN" = 1 ] && return 1
  [ -z "${GPU_FREE_MIB-2000}" ] && return 1
  command -v nvidia-smi > /dev/null 2>&1 || return 1
  nvidia-smi -i "$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
    | awk -v lim="${GPU_FREE_MIB-2000}" '$1 + 0 >= lim { b = 1 } END { exit !b }'
}
t_end=$(( $(date +%s) + ${GPU_WAIT:-120} ))
while gpu_busy && [ "$(date +%s)" -lt "$t_end" ]; do sleep 5; done
gpu_busy && { log "GPU_BUSY: memory in use on GPU $GPUS; not started"; exit 5; }

# ---- attempt number, this attempt's seed
att=$(cat "$ST/attempts.jsonl" 2>/dev/null | wc -l)
[ "$att" -le 99 ] || { log "TOO_MANY_ATTEMPTS ($att)"; exit 2; }
POD_OFF=${SEED_POD_OFFSET:-0}
[[ $POD_OFF =~ ^[0-9]{1,2}$ ]] || { log "BAD SEED_POD_OFFSET=$POD_OFF"; exit 2; }
SEED=$("$PY" "$P/math_lib.py" seed "$TAG" "$CK_CODE" "$att" --pod-offset "$POD_OFF") || { log "SEED_FAILED"; exit 2; }
T0=$(date +%s)
"$PY" - "$O/job.json" kind=continuation tag="$TAG" stage="$STAGE" part=0 ckpt="$CK" ckpt_code="$CK_CODE" repo="$REPO" \
  revision="$REV" commit="$COMMIT" pidfile="$PIDF" n_pids="$NPIDS" sources="$SOURCES" draws=1 expected="$N_CUT" \
  chunk0="$CHUNK0" attempt="$att" seed="$SEED" seed_pod_offset="$POD_OFF" tp=1 gpus="$GPUS" max_num_seqs="$MAX_NUM_SEQS" \
  gpu_mem_util="$GPU_MEM_UTIL" max_model_len="$MAX_MODEL_LEN" margin="$MARGIN" projected_s="$PROJECTED_S" \
  overrun_s="$OVERRUN_S" timeout_s="$TIMEOUT_S" stall_s="${STALL_S:-1200}" start_t="$T0" start_utc="$(utc)" \
  dryrun="$DRYRUN" sampling="$SAMPLING" temperature="$TEMPERATURE" top_p="$TOP_P" sampler_sha256="$CONT_SHA" \
  prompt_sampler_sha256="$SAMPLE_SHA" budget_limit="$BUDGET_LIMIT" << 'PYEOF'
import json, socket, sys
INTS = {"part", "ckpt_code", "n_pids", "draws", "expected", "chunk0", "attempt", "seed", "seed_pod_offset", "tp", "max_num_seqs",
        "max_model_len", "margin", "projected_s", "overrun_s", "timeout_s", "stall_s", "start_t"}
d = {}
for a in sys.argv[2:]:
    k, v = a.split("=", 1)
    d[k] = int(v) if k in INTS else float(v) if k in ("gpu_mem_util", "temperature", "top_p", "budget_limit") else v
d["dryrun"] = d["dryrun"] == "1"
d["host"] = socket.gethostname()
json.dump(d, open(sys.argv[1], "w"), indent=1)
PYEOF
rm -f "$ST/DONE" "$ST/FAILED" "$ST/stop_requested" "$ST/jobpg"
echo "$(utc)" > "$ST/RUNNING"
echo "$$ $(ps -o pgid= $$ | tr -d ' ') $(utc) $TAG $CK" > "$ST/pid"
echo download > "$ST/phase"
log "JOB_START $TAG $CK attempt=$att seed=$SEED sources=$SOURCES cut_draws=$N_CUT pids=$PIDF ($NPIDS) max_model_len=$MAX_MODEL_LEN" \
  "margin=$MARGIN gpus=$GPUS max_num_seqs=$MAX_NUM_SEQS gpu_mem=$GPU_MEM_UTIL projected=${PROJECTED_S}s overrun=${OVERRUN_S}s" \
  "timeout=${TIMEOUT_S}s"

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
  [ -f "$ST/stop_requested" ] && STOPPED=1
  [ "$STOPPED" = 1 ] && [ "$rc" != 0 ] && { rc=143; note="stopped; $note"; }
  echo done > "$ST/phase"
  rm -f "$ST/RUNNING" "$ST/jobpg"
  if [ "$rc" = 0 ]; then echo "$(utc) rc=0 $note" > "$ST/DONE"; log "JOB_DONE $TAG $CK $note"
  else echo "$(utc) rc=$rc $note" > "$ST/FAILED"; log "JOB_FAILED $TAG $CK rc=$rc $note"; fi
  kill $HB 2>/dev/null
  echo "$(date +%s) $("$PY" "$P/math_lib.py" progress "$O" 2>&1 | tail -n 1)" > "$ST/heartbeat"
  exit "$rc"
}
count_and_finish() {  # count_and_finish <sampler rc>
  local src=$1 cnt crc
  echo count > "$ST/phase"
  cnt=$("$PY" "$P/math_lib.py" count "$O" --write 2>> "$LG/job.log")
  crc=$?
  log "COUNT $cnt"
  if [ $crc = 0 ]; then
    [ "$src" = 0 ] || log "note: the sampler exited rc=$src after writing every draw"
    finish 0 "$cnt"
  fi
  [ "$src" = 0 ] && src=31
  finish "$src" "$cnt"
}
[ "$STOPPED" = 1 ] && finish 143 "before the download"
if [ "$N_CUT" = 0 ]; then
  log "NOTHING_TO_CONTINUE: no cut draw in $SOURCES for these pids (no engine started)"
  count_and_finish 0
fi

# ---- weights: a shared lock first (no queue deletes them while this job needs them), then fetch + verify
exec 5<> "$MODELS/$CK.use"   # read-write: on NFS a shared flock needs a readable descriptor
flock -s -w 900 5 || finish 4 "could not take a shared lock on $MODELS/$CK.use"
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

# ---- after an interrupted attempt: quarantine its continuations admitted within CENSOR_TAU_S of the stop (math_lib.py
# censor: request ids <pid>|<chunk>, as for the sampling jobs), then rewrite a cut samples file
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

# ---- continue: math_cont.py (sha256-checked by sample_metrics.py) with the pinned sample.py for the prompts
echo sample > "$ST/phase"
log "SAMPLER_START attempt=$att seed=$SEED rows_before=$rows_before (log: logs/sampler_a$att.log)"
run_fg "$TIMEOUT_S" "$LG/sampler_a$att.log" env CUDA_VISIBLE_DEVICES="$GPUS" VLLM_ATTENTION_BACKEND=FLASH_ATTN \
  VLLM_PORT=$((29500 + 100 * G1)) VLLM_CACHE_ROOT="$MP/cache/lane$LANE/vllm" TRITON_CACHE_DIR="$MP/cache/lane$LANE/triton" \
  HF_HUB_OFFLINE=1 \
  "$PY" -u "$P/sample_metrics.py" --metrics-log "$LG/metrics_a$att.jsonl" --request-log "$LG/requests_a$att.jsonl" \
  --interval "${METRICS_SECONDS:-60}" \
  --expect-sha256 "$CONT_SHA" -- "$P/math_cont.py" \
  --model "$MODELS/$CK" --tokenizer "$MODELS/tok" --name "$CK" --rev "$REV" --problems "$MP/problems/problems.jsonl" \
  --sampler "$DAN/olmo32/sample.py" --sampler-sha256 "$SAMPLE_SHA" --cont "$O/cont.jsonl" --sources "$MP/out" \
  --seed "$SEED" --job "${TAG}_$CK" --tp 1 --gpu_mem "$GPU_MEM_UTIL" --max_num_seqs "$MAX_NUM_SEQS" \
  --max_model_len "$MAX_MODEL_LEN" --margin "$MARGIN" --out "$O/samples.jsonl.gz" --meta "$O/meta.jsonl"
src=$?
summ=$("$PY" "$P/math_lib.py" summary "$O" "$att" "$src" 2>&1 | tail -n 1)
echo "$summ" >> "$LG/attempts_summary.jsonl"
log "SAMPLER_END rc=$src $summ"
[ "$src" = 2 ] && finish 2 "rows refused (logs/sampler_a$att.log: CONT_REFUSED lines); nothing continued"
count_and_finish "$src"
