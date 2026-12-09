#!/usr/bin/env bash
# math_pod.sh: drive one RunPod pod for the maths pass@k experiment from SERRANO, through an ssh alias rp-<name>
# (~/.ssh/config holds the host, port and key). It never creates, stops or deletes a pod and never reads, prints or
# sends a key or token (the models and Dan's repository are public). Modelled on ../olmo_minimal_adapter_20261127/pod/
# mini_pod.sh.
#
#   math_pod.sh push    <alias>                        stage code + problems + pid lists + checkpoints.csv, refuse
#                                                      sealed or secret-looking names and token-like content, rsync to
#                                                      $POD_ROOT, md5 every file on both sides
#   math_pod.sh setup   <alias> [--no-wait]            push, run pod/math_setup.sh detached (~5-10 min), wait for
#                                                      SETUP_DONE (GRADE_ENV=1: also the pod grading packages)
#   math_pod.sh start   <alias> <tag> <ckpt> <pidfile> <draws>
#                                                      push, then a one-job queue "<tag>_<ckpt>" (resumes a job that
#                                                      is not DONE; a DONE job is skipped)
#   math_pod.sh queue   <alias> <name> <queue file>    push, copy the queue file (lines "<tag> <ckpt> <pidfile>
#                                                      <draws>"), start pod/math_queue.sh <name> on the lane GPUS
#   math_pod.sh enqueue <alias> <name> <tag> <ckpt> <pidfile> <draws>
#                                                      push, append one line to a RUNNING queue
#   math_pod.sh tune    <alias> <queue> K=V [K=V]      MAX_NUM_SEQS=<n> / GPU_MEM_UTIL=<x> for the jobs the running
#                                                      queue starts from now on (the current job is not touched)
#   math_pod.sh status  <alias> [<tag>]                one line per queue and per job (state, rows, tok/s, running,
#                                                      KV use, preemptions, heartbeat age), GPUs, disk
#   math_pod.sh tail    <alias> [<tag> <ckpt>] [-n N]  the job's progress, log, sampler and metrics tails (or the
#                                                      running queues' logs)
#   math_pod.sh fetch   <alias> <tag|tag/ckpt|all>     rsync out/<tag>[/<ckpt>]/ -> $MP_DATA/runs_<alias>/out/..., md5
#                                                      both sides: FETCH_OK only if the md5 sums match AND every job
#                                                      fetched has state/DONE and complete=True; FETCH_INCOMPLETE
#                                                      (exit 1, with the jobs that are not) | FETCH_MISMATCH (exit 1)
# start, queue and enqueue refuse a job that another pod already ran (fetched under $MP_DATA/runs_rp-*/): attempt
# numbers restart on a new pod, so its seeds would repeat; SEED_POD_OFFSET=<unused 1-60> allows it (math_lib.py
# seed_guard).
#   math_pod.sh continue <alias> <queue> <stages> <ckpts>
#                                                      (Amendment 3) push, then a queue on the GPU named by GPUS (required)
#                                                      of continuation jobs: X<stage> <ckpt> for every <stage> in the comma
#                                                      list (A, B, C, D, E, L, T) and <ckpt> in the comma list or "all"
#                                                      (training order, dpo first) that has source jobs on the pod; every
#                                                      source must be DONE and complete; D needs the controller's
#                                                      d_done marker and L its ladder_done marker (FORCE_CONT=1 skips
#                                                      that); the queue gets MAX_NUM_SEQS=16, DELETE_WEIGHTS=1,
#                                                      KEEP_WEIGHTS=dpo, BUDGET_LIMIT=390, PRICE=10.58 and POD_CREATED
#                                                      (from controller_<alias>/settings.json) unless set; pid files
#                                                      all.pids (A), candidates.pids (B), curated.pids (C, D, L), or
#                                                      CONT_PIDS=<name>.pids for every line
#   math_pod.sh hold    <alias> add|release|list [<ckpt> ...]
#                                                      (Amendment 2) push, then keep (add) or stop keeping (release) the
#                                                      weights of checkpoints: no queue cleanup deletes a held
#                                                      checkpoint (meta/hold_weights; math_lib.py needed). Release
#                                                      deletes nothing itself.
#   math_pod.sh stop    <alias> [<queue> ...]          pod/math_stop.sh: SIGTERM to this experiment's recorded process
#                                                      groups only (default: every running queue). Never pkill.
#   math_pod.sh watch   <alias> [--every S] [--hours H]  report-only watchdog (STALL, OVERRUN, DEAD, DONE, FAILED,
#                                                      QUEUE_*, SSH_FAIL); ends when nothing runs. Never kills.
# <pidfile>: problems/<name>.pids (relative to this experiment folder, or a path inside $PROBLEMS_DIR).
# Global flag (any position): --dry-run   print the ssh / rsync commands instead of running them.
# env (serrano): MP_DATA (/scratch/cowifornia/nd-rl/olmo_elicit/math_passk), PROBLEMS_DIR (<folder>/problems),
#      CKPT_CSV_LOCAL (<folder>/checkpoints.csv), POD_ROOT (/workspace/mp), POD_MODELS (/workspace/models),
#      POD_DAN (/workspace/nd-takehome), POD_PY (python), POD_ENV (extra K=V for pod commands; the dry run only),
#      QUEUE_MAX_S (outer bound of a queue process, 259200 = 72 h; every job also has its own timeout).
# env passed to the pod jobs when set: GPUS TENSOR_PARALLEL MAX_NUM_SEQS GPU_MEM_UTIL DELETE_WEIGHTS KEEP_WEIGHTS
#      VERIFY_SHA GRADE_ON_POD IDLE_WAIT VOLUME_GB TO_JOB TO_DOWNLOAD TO_GRADE RETRIES PREFETCH HB_SECONDS
#      PROGRESS_SECONDS METRICS_SECONDS STALL_S OVERRUN_S GPU_FREE_MIB GPU_WAIT MAX_TOKENS QUEUE_POLL
#      CENSOR_TAU_S SAMPLING SEED_POD_OFFSET DISK_WAIT BUDGET_LIMIT POD_CREATED PRICE CONT_L CONT_R MAX_MODEL_LEN
#      CONT_MARGIN (see math_job.sh, math_cont.sh, math_queue.sh).
set -euo pipefail
DRY=0
args=()
for a in "$@"; do if [[ $a == --dry-run ]]; then DRY=1; else args+=("$a"); fi; done
set -- "${args[@]+"${args[@]}"}"
cmd=${1:?usage: math_pod.sh <push|setup|start|queue|enqueue|continue|hold|tune|status|tail|fetch|stop|watch> <alias> ...}
h=${2:?usage: math_pod.sh $cmd <alias> ...}
[[ $h =~ ^rp-[a-z0-9-]+$ ]] || { echo "alias must look like rp-<name> (an entry of ~/.ssh/config)"; exit 2; }
shift 2
P=$(cd "$(dirname "$0")" && pwd)
X=$(dirname "$P")
MP_DATA=${MP_DATA:-/scratch/cowifornia/nd-rl/olmo_elicit/math_passk}
PROBLEMS_DIR=${PROBLEMS_DIR:-$X/problems}
CKPT_CSV_LOCAL=${CKPT_CSV_LOCAL:-$X/checkpoints.csv}
POD_ROOT=${POD_ROOT:-/workspace/mp}
POD_MODELS=${POD_MODELS:-/workspace/models}
POD_DAN=${POD_DAN:-/workspace/nd-takehome}
POD_PY=${POD_PY:-python}
POD_ENV=${POD_ENV:-}
LPY=${LPY:-python3}
STG=$MP_DATA/pod_stage
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=60)
RSYNC=(rsync -rlpt -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
utc() { date -u +%FT%TZ; }
safe() { [[ $1 =~ ^[A-Za-z0-9_./:=,+@-]*$ ]]; }
for v in "$POD_ROOT" "$POD_MODELS" "$POD_DAN" "$POD_PY"; do safe "$v" || { echo "unsafe pod path: $v"; exit 2; }; done
for w in $POD_ENV; do safe "$w" || { echo "unsafe POD_ENV word: $w"; exit 2; }; done
RENV="MP_ROOT=$POD_ROOT MODELS_ROOT=$POD_MODELS DAN_ROOT=$POD_DAN PY=$POD_PY $POD_ENV"
PASS_VARS="GPUS TENSOR_PARALLEL MAX_NUM_SEQS GPU_MEM_UTIL DELETE_WEIGHTS KEEP_WEIGHTS VERIFY_SHA GRADE_ON_POD IDLE_WAIT
 VOLUME_GB TO_JOB TO_DOWNLOAD TO_GRADE RETRIES PREFETCH HB_SECONDS PROGRESS_SECONDS METRICS_SECONDS STALL_S OVERRUN_S
 GPU_FREE_MIB GPU_WAIT MAX_TOKENS QUEUE_POLL CENSOR_TAU_S SAMPLING SEED_POD_OFFSET DISK_WAIT BUDGET_LIMIT POD_CREATED PRICE
 CONT_L CONT_R MAX_MODEL_LEN CONT_MARGIN"
jobenv() {
  local s="" v
  for v in $PASS_VARS; do
    if [ -n "${!v+x}" ]; then safe "${!v}" || { echo "unsafe value for $v" >&2; exit 2; }; s+=" $v=${!v}"; fi
  done
  echo "$s"
}
x() { if [[ $DRY == 1 ]]; then printf '+'; printf ' %q' "$@"; echo; else "$@"; fi; }
xs() { if [[ $DRY == 1 ]]; then echo "+ ssh $h $1"; else "${SSH[@]}" "$h" "$1"; fi; }
mkdir -p "$STG"

md5_both() {  # md5_both <local root> <manifest> <remote root> <label>
  local lroot=$1 man=$2 rroot=$3 label=$4
  [[ $DRY == 1 ]] && { echo "+ (md5 check of $(wc -l < "$man") files: $label)"; return 0; }
  (cd "$lroot" && xargs -d '\n' md5sum < "$man") > "$man.lab.md5"
  "${SSH[@]}" "$h" "cd $rroot && xargs -d '\n' md5sum" < "$man" > "$man.pod.md5"
  if ! cmp -s "$man.lab.md5" "$man.pod.md5"; then
    diff "$man.lab.md5" "$man.pod.md5" | head -20; echo "PUSH MD5 MISMATCH ($label): nothing started"; exit 1
  fi
  echo "push md5 ok ($label): $(wc -l < "$man") files equal on serrano and $h ($(utc))"
}

push() {  # stage -> scan -> rsync -> md5 both sides
  local S=$STG/$h MAN=$STG/$h.manifest.txt f
  rm -rf "$S"
  mkdir -p "$S/pod" "$S/problems"
  cp -p "$P"/*.sh "$P"/*.py "$S/pod/"
  cp -p "$X/budget.py" "$S/"
  cp -p "$CKPT_CSV_LOCAL" "$S/checkpoints.csv"
  if [ -f "$X/grade_math.py" ]; then cp -p "$X/grade_math.py" "$S/"; fi
  cp -p "$PROBLEMS_DIR/problems.jsonl" "$S/problems/"
  for f in "$PROBLEMS_DIR"/*.pids; do [ -f "$f" ] && cp -p "$f" "$S/problems/"; done
  find "$S" -name __pycache__ -prune -exec rm -rf {} +
  if ! "$LPY" "$S/pod/math_lib.py" scan "$S" > "$STG/$h.scan.txt"; then
    cat "$STG/$h.scan.txt"; echo "PUSH REFUSED: a staged file looks sealed or secret (nothing copied)"; exit 1
  fi
  (cd "$S" && find . -type f | sed 's|^\./||' | sort > "$MAN")
  echo "staged $(wc -l < "$MAN") files, $(du -sh "$S" | cut -f1) for $h (scan: SCAN_OK)"
  xs "mkdir -p $POD_ROOT"
  x timeout 1800 "${RSYNC[@]}" "$S/" "$h:$POD_ROOT/"
  md5_both "$S" "$MAN" "$POD_ROOT" "code and inputs"
}

pidrel() {  # problems/<base>.pids for a pid file given relative to the folder or inside PROBLEMS_DIR
  local f=$1 b
  b=$(basename "$f")
  [[ $b =~ ^[A-Za-z0-9._-]+\.pids$ ]] || { echo "pid file must be <name>.pids: $f" >&2; exit 2; }
  if [ -f "$PROBLEMS_DIR/$b" ] && { [ "$f" = "problems/$b" ] || [ "$(cd "$(dirname "$f")" 2>/dev/null && pwd)" = "$(cd "$PROBLEMS_DIR" && pwd)" ]; }; then
    echo "problems/$b"
  else echo "pid file must live in $PROBLEMS_DIR (it is pushed from there): $f" >&2; exit 2; fi
}

seed_guard() {  # seed_guard <queue file>: refuse jobs another pod already ran (unless an unused SEED_POD_OFFSET)
  local out
  out=$("$LPY" "$P/math_lib.py" seed-guard "$MP_DATA" "$h" "$1" --pod-offset "${SEED_POD_OFFSET:-0}" 2>&1) \
    || { echo "$out"; echo "REFUSED: a job above already ran on another pod (its seeds would repeat)"; exit 2; }
}

queue_running() {  # prints the queue's pid if it is running on the pod
  [[ $DRY == 1 ]] && return 0
  "${SSH[@]}" "$h" "d=$POD_ROOT/queues/$1/state; [ -f \$d/RUNNING ] && p=\$(cut -d' ' -f1 \$d/pid 2>/dev/null) && kill -0 \$p 2>/dev/null && echo \$p || true"
}

launch_queue() {  # launch_queue <name> <local queue file>
  local name=$1 qf=$2 out alive
  [[ $name =~ ^[A-Za-z0-9._-]{1,40}$ ]] || { echo "bad queue name $name"; exit 2; }
  "$LPY" "$STG/$h/pod/math_lib.py" queue-lines "$qf" --validate-root "$STG/$h" --ckpt-csv "$STG/$h/checkpoints.csv" \
    > "$STG/$h.queue.$name.txt" || { echo "QUEUE FILE REFUSED: $qf"; exit 2; }
  alive=$(queue_running "$name")
  [ -z "$alive" ] || { echo "queue $name is running on $h (pid $alive): use enqueue, or stop it first"; exit 1; }
  xs "mkdir -p $POD_ROOT/queues/$name"
  x timeout 600 "${RSYNC[@]}" -c "$STG/$h.queue.$name.txt" "$h:$POD_ROOT/queues/$name/queue.txt"
  if [[ $DRY != 1 ]]; then
    [ "$(md5sum < "$STG/$h.queue.$name.txt")" = "$("${SSH[@]}" "$h" "md5sum < $POD_ROOT/queues/$name/queue.txt")" ] \
      || { echo "QUEUE FILE MD5 MISMATCH: not started"; exit 1; }
  fi
  out=$(xs "cd $POD_ROOT && n0=\$(cat queues/$name/queue.log 2>/dev/null | wc -l) && ( env $RENV $(jobenv) setsid nohup timeout --signal=TERM --kill-after=300 ${QUEUE_MAX_S:-259200} bash pod/math_queue.sh $name >> queues/$name/nohup.log 2>&1 < /dev/null & ) ; sleep 3; tail -n +\$((n0 + 1)) queues/$name/queue.log 2>/dev/null | head -n 4")
  echo "$out"
  if [[ $DRY != 1 ]] && ! grep -q "QUEUE_START $name" <<< "$out"; then echo "NOT STARTED: queue $name on $h ($(utc))"; exit 1; fi
  echo "started queue $name on $h: $(wc -l < "$STG/$h.queue.$name.txt") job(s), env:$(jobenv) ($(utc))"
}

case $cmd in
  push)
    push ;;
  setup)
    xs "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; df -h /workspace | tail -1"
    push
    xs "mkdir -p $POD_ROOT/meta && cd $POD_ROOT && ( env $RENV GRADE_ENV=${GRADE_ENV:-0} setsid nohup timeout 3000 bash pod/math_setup.sh > meta/setup.log 2>&1 < /dev/null & ) ; echo setup started"
    [[ ${1:-} == --no-wait || $DRY == 1 ]] && { echo "setup running detached; log $POD_ROOT/meta/setup.log"; exit 0; }
    echo "setup start $(utc) (about 5-10 min)"
    for _ in $(seq 1 100); do
      sleep 30
      out=$("${SSH[@]}" "$h" "tail -n 1 $POD_ROOT/meta/setup.log; pgrep -f 'pod/math_setu[p].sh' > /dev/null && echo ALIVE || echo GONE" 2>/dev/null || echo "SSH_FAIL")
      if grep -q "SETUP_DONE" <<< "$out"; then
        "${SSH[@]}" "$h" "grep -E 'CODE_OK|VERSIONS|TEMPLATE_|GRADER_|METRICS_OK|GPU_TEST|GPU_OK|GPU_BAD|GRADE_ENV|SETUP_DONE' $POD_ROOT/meta/setup.log"
        echo "setup done $(utc)"; exit 0
      fi
      if grep -q "^GONE" <<< "$out"; then
        "${SSH[@]}" "$h" "tail -n 25 $POD_ROOT/meta/setup.log"; echo "SETUP FAILED ($(utc)): see $POD_ROOT/meta/setup.log"; exit 1
      fi
    done
    echo "SETUP TIMEOUT (50 min)"; exit 1 ;;
  start)
    tag=${1:?start <alias> <tag> <ckpt> <pidfile> <draws>}; ck=${2:?}; pf=${3:?}; k=${4:?}
    pr=$(pidrel "$pf")
    push
    q=$STG/$h.start.${tag}_$ck.txt
    echo "$tag $ck $pr $k" > "$q"
    seed_guard "$q"
    launch_queue "${tag}_$ck" "$q" ;;
  queue)
    name=${1:?queue <alias> <name> <queue file>}; qf=${2:?queue <alias> <name> <queue file>}
    [ -s "$qf" ] || { echo "no queue file $qf"; exit 2; }
    seed_guard "$qf"
    push
    launch_queue "$name" "$qf" ;;
  enqueue)
    name=${1:?enqueue <alias> <name> <tag> <ckpt> <pidfile> <draws>}; tag=${2:?}; ck=${3:?}; pf=${4:?}; k=${5:?}
    [[ $name =~ ^[A-Za-z0-9._-]{1,40}$ ]] || { echo "bad queue name"; exit 2; }
    pr=$(pidrel "$pf")
    echo "$tag $ck $pr $k" > "$STG/$h.enqueue.$name.line"
    seed_guard "$STG/$h.enqueue.$name.line"
    push
    alive=$(queue_running "$name")
    [[ -n $alive || $DRY == 1 ]] || { echo "queue $name is not running on $h: start it with 'queue'"; exit 1; }
    cur=$STG/$h.enqueue.$name.txt
    if [[ $DRY == 1 ]]; then : > "$cur"; else "${SSH[@]}" "$h" "cat $POD_ROOT/queues/$name/queue.txt" > "$cur"; fi
    echo "$tag $ck $pr $k" >> "$cur"
    "$LPY" "$STG/$h/pod/math_lib.py" queue-lines "$cur" --validate-root "$STG/$h" --ckpt-csv "$STG/$h/checkpoints.csv" > /dev/null \
      || { echo "ENQUEUE REFUSED: the queue with this line does not validate"; exit 2; }
    xs "echo '$tag $ck $pr $k' >> $POD_ROOT/queues/$name/queue.txt && echo APPENDED"
    alive=$(queue_running "$name")
    [[ -n $alive || $DRY == 1 ]] || echo "WARNING: queue $name ended around the append; the line will run when the queue is started again" ;;
  continue)
    name=${1:?continue <alias> <queue> <stages> <ckpts|all>}; stg=${2:?}; cks=${3:?}
    [[ $name =~ ^[A-Za-z0-9._-]{1,40}$ ]] || { echo "bad queue name"; exit 2; }
    [[ $stg =~ ^[ABCDELT](,[ABCDELT])*$ ]] || { echo "stages: a comma list of A B C D E L T (F is not continued)"; exit 2; }
    [[ $cks == all || $cks =~ ^[a-z][a-z0-9]{1,15}(,[a-z][a-z0-9]{1,15})*$ ]] || { echo "ckpts: a comma list or all"; exit 2; }
    [[ ${GPUS:-} =~ ^[0-9]$ ]] || { echo "GPUS=<one GPU index> is required: the lane this queue takes"; exit 2; }
    sett=$MP_DATA/controller_$h/settings.json
    if [ -z "${POD_CREATED:-}" ] && [ -f "$sett" ]; then
      POD_CREATED=$("$LPY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["pod_created"])' "$sett")
    fi
    [[ ${POD_CREATED:-} =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]] \
      || { echo "POD_CREATED=<UTC creation time of the pod> is required (or $sett)"; exit 2; }
    export POD_CREATED BUDGET_LIMIT=${BUDGET_LIMIT:-390} PRICE=${PRICE:-10.58} MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
    export DELETE_WEIGHTS=${DELETE_WEIGHTS:-1} KEEP_WEIGHTS=${KEEP_WEIGHTS-dpo}
    if [[ $DRY == 1 ]]; then echo '{"jobs": [], "queues": []}' > "$STG/$h.continue.status.json"
    else "${SSH[@]}" "$h" "env $RENV $POD_PY $POD_ROOT/pod/math_lib.py status $POD_ROOT --json" > "$STG/$h.continue.status.json"; fi
    qf=$STG/$h.continue.$name.txt
    "$LPY" - "$STG/$h.continue.status.json" "$stg" "$cks" "$CKPT_CSV_LOCAL" "$PROBLEMS_DIR" "$MP_DATA/controller_$h/steps" \
      "${FORCE_CONT:-0}" "${CONT_PIDS:-}" > "$qf" << 'PYEOF' || { cat "$qf"; echo "CONTINUE REFUSED: nothing started"; exit 2; }
import csv, json, os, re, sys
st, stg, cks, csvp, pdir, steps, force, pids_all = sys.argv[1:]
jobs = {j["job"]: j for j in json.load(open(st))["jobs"]}
order = [r["name"] for r in sorted(csv.DictReader(open(csvp)), key=lambda r: int(r["code"]))]
want = order if cks == "all" else cks.split(",")
bad = [c for c in want if c not in order]
pid_of = {"A": "all.pids", "B": "candidates.pids", "C": "curated.pids", "D": "curated.pids", "L": "curated.pids",
          "E": "e.pids", "T": "t.pids"}
fam = lambda t: None if t.startswith("X") else t[0]
lines, errs = [], [f"unknown checkpoint {c}" for c in bad]
for s in stg.split(","):
    if s in "DL" and force != "1" and not os.path.exists(os.path.join(steps, "d_done.json" if s == "D" else "ladder_done.json")):
        errs.append(f"X{s}: stage {'D' if s == 'D' else 'ladder'} is not finished (controller marker missing; FORCE_CONT=1 to override)")
for c in [c for c in order if c in want]:
    for s in stg.split(","):
        src = {j: v for j, v in jobs.items() if j.split("/")[1] == c and fam(j.split("/")[0]) == s}
        if not src:
            continue
        nd = [j for j, v in src.items() if not (v.get("state") == "DONE" and v.get("complete") is True)]
        if nd:
            errs.append(f"X{s} {c}: source jobs not DONE and complete: {' '.join(sorted(nd))}")
            continue
        pf = pids_all or pid_of[s]
        if not os.path.exists(os.path.join(pdir, pf)):
            errs.append(f"X{s} {c}: no pid file {pdir}/{pf}")
            continue
        lines.append(f"X{s} {c} problems/{pf} 0")
if errs or not lines:
    print("\n".join(errs or ["no source jobs for these stages and checkpoints on the pod"]))
    sys.exit(1)
print("\n".join(lines))
PYEOF
    echo "continuation queue $name on GPU $GPUS:"; sed 's/^/  /' "$qf"
    seed_guard "$qf"
    push
    launch_queue "$name" "$qf" ;;
  hold)
    act=${1:?hold <alias> add|release|list [<ckpt> ...]}; shift
    [[ $act =~ ^(add|release|list)$ ]] || { echo "hold <alias> add|release|list [<ckpt> ...]"; exit 2; }
    for c in "$@"; do [[ $c =~ ^[a-z][a-z0-9]{1,15}$ ]] || { echo "bad checkpoint $c"; exit 2; }; done
    [[ $act == list ]] || push
    xs "env $RENV $POD_PY $POD_ROOT/pod/math_lib.py hold $POD_ROOT $act $*" ;;
  tune)
    name=${1:?tune <alias> <queue> K=V [K=V]}; shift
    [[ $name =~ ^[A-Za-z0-9._-]{1,40}$ ]] || { echo "bad queue name"; exit 2; }
    [[ $# -ge 1 ]] || { echo "tune <alias> <queue> MAX_NUM_SEQS=<n> [GPU_MEM_UTIL=<x>]"; exit 2; }
    lines=""
    for kv in "$@"; do
      [[ $kv =~ ^MAX_NUM_SEQS=[0-9]{1,4}$ || $kv =~ ^GPU_MEM_UTIL=0\.[5-9][0-9]?$ ]] \
        || { echo "only MAX_NUM_SEQS=<n> or GPU_MEM_UTIL=<0.50-0.99>: $kv"; exit 2; }
      lines+="$kv\n"
    done
    xs "test -d $POD_ROOT/queues/$name || { echo NO_QUEUE $name; exit 1; }; printf '$lines' > $POD_ROOT/queues/$name/tune.env && echo TUNED $name: \$(tr '\n' ' ' < $POD_ROOT/queues/$name/tune.env) '(applies to the next job the queue starts)'" ;;
  status)
    tg=${1:-}
    [[ -z $tg || $tg =~ ^[A-Za-z0-9]+$ ]] || { echo "bad tag"; exit 2; }
    gpu="nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null | sed 's/^/gpu /'"
    [[ " $POD_ENV " == *" MP_DRYRUN=1 "* ]] && gpu="echo gpu: dry run"
    xs "env $RENV $POD_PY $POD_ROOT/pod/math_lib.py status $POD_ROOT $tg; $gpu; du -sh $POD_MODELS 2>/dev/null | sed 's/^/models /'; df -h $POD_ROOT 2>/dev/null | tail -n 1 | sed 's/^/disk /'" ;;
  tail)
    n=20; pos=()
    while [[ $# -gt 0 ]]; do case $1 in -n) n=$2; shift 2 ;; *) pos+=("$1"); shift ;; esac; done
    [[ $n =~ ^[0-9]+$ ]] || { echo "bad -n"; exit 2; }
    if [[ ${#pos[@]} -ge 2 ]]; then
      tg=${pos[0]}; ck=${pos[1]}
      [[ $tg =~ ^[A-Za-z0-9]+$ && $ck =~ ^[a-z0-9]+$ ]] || { echo "bad tag or ckpt"; exit 2; }
      d=$POD_ROOT/out/$tg/$ck
      xs "cd $d 2>/dev/null || { echo NO_JOB; exit 0; }; echo '== job.log'; tail -n $n logs/job.log; echo '== progress.log'; tail -n $n logs/progress.log 2>/dev/null; s=\$(ls -t logs/sampler_a*.log 2>/dev/null | head -n 1); [ -n \"\$s\" ] && { echo \"== \$s\"; grep -E 'requests to run|samples=|throughput|KV cache size|Maximum concurrency|Error|error' \$s | tail -n $n; }; m=\$(ls -t logs/metrics_a*.jsonl 2>/dev/null | head -n 1); [ -n \"\$m\" ] && { echo \"== \$m\"; tail -n 3 \$m; }; true"
    else
      xs "for q in $POD_ROOT/queues/*/; do [ -f \$q/state/RUNNING ] || continue; echo \"== \$q\"; tail -n $n \$q/queue.log; done; true"
    fi ;;
  fetch)
    tg=${1:?fetch <alias> <tag|tag/ckpt|all>}
    if [[ $tg == all ]]; then sub=out
    else [[ $tg =~ ^[A-Za-z0-9]+(/[a-z][a-z0-9]{1,15})?$ ]] || { echo "bad tag (want <tag>, <tag>/<ckpt> or all)"; exit 2; }; sub=out/$tg; fi
    L=$MP_DATA/runs_$h/$sub
    F=$STG/$h.fetch.${tg//\//_}
    mkdir -p "$L"
    if [[ $DRY == 1 ]]; then
      echo "+ ssh $h 'cd $POD_ROOT/$sub && find . -type f | sort' > $F.list; md5sum both sides"
      echo "+ rsync --files-from=$F.list $h:$POD_ROOT/$sub/ $L/"; exit 0
    fi
    "${SSH[@]}" "$h" "env $RENV $POD_PY $POD_ROOT/pod/math_lib.py status $POD_ROOT --json" > "$F.status.json"
    # FETCH_OK needs every job of it DONE and complete (a FAILED, DEAD, running or new job is not)
    notdone=$("$LPY" -c 'import json, sys; d = json.load(open(sys.argv[1])); t = sys.argv[2]
js = [j for j in d["jobs"] if t == "all" or j["job"] == t or j["job"].split("/")[0] == t]
print(" ".join(j["job"] + ":" + str(j.get("state")) + ("(incomplete)" if j.get("state") == "DONE" else "")
               for j in js if not (j.get("state") == "DONE" and j.get("complete") is True)))' "$F.status.json" "$tg")
    "${SSH[@]}" "$h" "cd $POD_ROOT/$sub 2>/dev/null && find . -type f ! -name '*.lock' ! -name '*.tmp' | sed 's|^\./||' | sort" > "$F.list" || true
    [ -s "$F.list" ] || { echo "FETCH_EMPTY $tg: nothing under $POD_ROOT/$sub on $h"; exit 1; }
    "${SSH[@]}" "$h" "cd $POD_ROOT/$sub && xargs -d '\n' md5sum 2>/dev/null" < "$F.list" > "$F.pod.md5" || true
    timeout 7200 "${RSYNC[@]}" --files-from="$F.list" "$h:$POD_ROOT/$sub/" "$L/" || echo "(rsync rc=$?: files may have changed while copying)"
    (cd "$L" && xargs -d '\n' md5sum < "$F.list" 2> /dev/null) > "$F.lab.md5" || true
    n=$(wc -l < "$F.list"); sz=$(du -sh "$L" | cut -f1)
    frc=0
    if cmp -s "$F.pod.md5" "$F.lab.md5" && [ "$(wc -l < "$F.pod.md5")" = "$n" ]; then
      if [[ -n $notdone ]]; then echo "FETCH_INCOMPLETE $tg: $n files ($sz) md5-equal, but not DONE and complete: $notdone ($(utc))"; frc=1
      else echo "FETCH_OK $tg: $n files ($sz) md5-equal on $h and serrano, every job DONE and complete -> $L ($(utc))"; fi
    else
      nd=$(diff "$F.pod.md5" "$F.lab.md5" | grep -c '^[<>]' || true)
      echo "FETCH_MISMATCH $tg: $nd md5 lines differ of $n files (not DONE and complete: ${notdone:-none}; files still being written differ) ($(utc))"
      "$LPY" "$P/math_lib.py" status "$MP_DATA/runs_$h" "${tg/all/}" 2>/dev/null | grep '^job' | sed 's/^job/fetched/' || true
      exit 1
    fi
    "$LPY" - "$MP_DATA/runs_$h/out" "$tg" << 'PYEOF'
import json, sys
from pathlib import Path
root, tg = Path(sys.argv[1]), sys.argv[2]
for c in sorted(root.glob("*/*/count.json")):
    tag, ck = c.parent.parent.name, c.parent.name
    if tg != "all" and tg not in (tag, f"{tag}/{ck}"):
        continue
    d = json.loads(c.read_text())
    print(f"fetched {tag}/{ck}: complete={d['complete']} present={d['present']}/{d['expected']} "
          f"duplicates={d['duplicates']} extra={d['extra']} cut_share={d['cut_share']} mean_n_tok={d['mean_n_tok']}")
for j in sorted(root.glob("*/*/")):
    if tg in ("all", j.parent.name, f"{j.parent.name}/{j.name}") and not (j / "count.json").exists():
        print(f"fetched {j.parent.name}/{j.name}: NO count.json (not finished): never analyse it")
PYEOF
    exit "$frc" ;;
  stop)
    for q in "$@"; do [[ $q =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad queue name $q"; exit 2; }; done
    xs "env $RENV bash $POD_ROOT/pod/math_stop.sh $*" ;;
  watch)
    every=600; hours=48
    while [[ $# -gt 0 ]]; do case $1 in --every) every=$2; shift 2 ;; --hours) hours=$2; shift 2 ;; *) echo "unknown $1"; exit 2 ;; esac; done
    [[ $every =~ ^[0-9]+$ && $hours =~ ^[0-9]+$ ]] || { echo "bad --every/--hours"; exit 2; }
    prev=$STG/$h.watch.prev.json; cur=$STG/$h.watch.cur.json
    rm -f "$prev"
    end=$(( $(date +%s) + hours * 3600 )); fails=0
    echo "$(utc) WATCH_START $h every ${every}s for ${hours}h (reports only; never stops anything)"
    while :; do
      if "${SSH[@]}" "$h" "env $RENV $POD_PY $POD_ROOT/pod/math_lib.py status $POD_ROOT --json" > "$cur.tmp" 2>/dev/null; then
        mv "$cur.tmp" "$cur"; fails=0
        out=$("$LPY" "$P/math_lib.py" watch-diff "$prev" "$cur")
        sed '$d' <<< "$out" | while IFS= read -r ln; do [ -n "$ln" ] && echo "$(utc) $ln"; done
        "$LPY" -c 'import json, sys; sys.path.insert(0, sys.argv[2]); import math_lib as m
[print("progress", m.fmt_progress(j)) for j in json.load(open(sys.argv[1]))["jobs"] if j.get("state") == "RUNNING"]' "$cur" "$P" \
          | while IFS= read -r ln; do echo "$(utc) $ln"; done
        mv "$cur" "$prev"
        if [ "$(tail -n 1 <<< "$out")" = IDLE ]; then
          echo "$(utc) WATCH_END: nothing runs on $h. Fetch each stage (FETCH_OK), then the pod NEEDS A DECISION (this script never stops or deletes a pod)"
          exit 0
        fi
      else
        fails=$((fails + 1)); echo "$(utc) SSH_FAIL $h ($fails in a row)"
        [ $fails -ge 3 ] && echo "$(utc) SSH_FAIL x$fails: the pod NEEDS A DECISION (it may be down; nothing was stopped)"
      fi
      [ "$(date +%s)" -ge "$end" ] && { echo "$(utc) WATCH_TIMEOUT after ${hours}h; jobs may still run"; exit 0; }
      sleep "$every"
    done ;;
  *) echo "unknown command $cmd"; exit 2 ;;
esac
