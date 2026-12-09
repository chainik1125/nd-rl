#!/usr/bin/env bash
# run_controller_dryrun.sh: pod/controller.py through every phase on the fake pod (no GPU, no vLLM, no network).
#
# Same fake pod as run_dryrun.sh (fake ssh / rsync / hf / flock with the NFS lock rule, Dan's sample.py unchanged on a
# fake vLLM), two GPU lanes, seven fake checkpoints; ctl_stubs/ sets the chance of a right answer per checkpoint.
# Scenario 1 (pre-RL model never right: s2300 0.95, dpo 0.0; 6 problems):
#   stage A started by hand on two lanes (qA0, qA1); A dpo stopped by hand -> the controller halts (CONTROLLER_HALT,
#   exit 2) and halts again when rerun; A dpo resumed by hand; the controller started detached, killed with SIGKILL
#   once after it launched B and started again (no second launch); a second instance refused; it then runs B, C (qC0 on
#   lane 0, C dpo on lane 1) and stage-D rounds on lane 1: every problem draws D1 ... D7, D ends after D7; fetches C.
# Scenario 2 (pre-RL model often right: dpo 0.4; 10 problems; pod "created" 30 h ago, so the projection passes $280):
#   stop and restart of the controller; empty stage-D list after C dpo; lane 1 takes the last waiting checkpoint(s) of
#   qC0; BUDGET_WARN lines while everything goes on to CONTROLLER_DONE (spend above $285, but the list is empty first).
# Scenario 3 (dpo 0.0, lane 1 fast: dpo 0.01 s per engine step, the RL checkpoints 0.25 s; 6 problems): D1 starts, the
#   controller is stopped and started again with --d-budget-stop 0: D2 is not started (D_STOPPED_BUDGET, final
#   analysis with --budget-stop) while lane 0 is still on stage C; lane 1 then takes s0100 and, when idle again, s0500
#   from qC0 (two successive moves); everything to CONTROLLER_DONE.
# Every start runs the grader self-test (GRADER_SELFTEST_OK).
# Ladder (Amendment 2), every scenario: the weights of s0100 and s0500 are held at the first tick (qC0's cleanup keeps
# them), the real analyze.py ladder lists the rounds; in scenario 1 (s0100 right 5 %, s0500 10 % of the time) waves L<w>
# run on lane 0 after qC0 while stage D goes on, wait for D, and end after D7 (LADDER_DONE, holds released); the
# controller ends only after the ladder.
# Both: --max-num-seqs 16 used by every queue the controller launches; scenario 1 also drops two ssh connections of
# the controller mid-run (ctl_bin/ssh) and needs retries (SSH_RETRY) but no halt; scenario 2 changes a pushed file
# (checkpoints.csv) after the start: the push guard halts before launching B, and a restart accepts the change.
# Prints PASS / FAIL per check, CTL_DRYRUN_OK or CTL_DRYRUN_FAILED at the end.
# env: CTL_DRYRUN_WORK (default /scratch/cowifornia/nd-rl/olmo_elicit/math_passk_dev/amend2_work/controller_dryrun; wiped),
#      DRYRUN_PY (python with numpy), DAN_SRC, GRADE_PY (python with the grader's packages; the controller grades).
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
X=$(dirname "$D")
W=${CTL_DRYRUN_WORK:-/scratch/cowifornia/nd-rl/olmo_elicit/math_passk_dev/amend2_work/controller_dryrun}
case $W in /scratch/cowifornia/nd-rl/olmo_elicit/math_passk/*) echo "refusing a work folder inside the live MP_DATA"; exit 2 ;; esac
PYV=${DRYRUN_PY:-/scratch/cowifornia/nd-rl/worktrees/two-authors/code/.venv/bin/python}
DAN_SRC=${DAN_SRC:-/scratch/cowifornia/nd-rl/olmo_elicit/ext/nd-takehome}
GRADE_PY=${GRADE_PY:-/scratch/cowifornia/nd-rl/olmo_math/venv_grade_math/bin/python}
A=rp-dryrun
MPS=$X/pod/math_pod.sh
CTL=$X/pod/controller.py
ctl() { local c=$1; shift; PATH="$D/ctl_bin:$PATH" CTL_SSH_FAIL_FILE="$WS/ssh_fail" "$PYV" "$CTL" "$c" "$@" --max-num-seqs 16 --retry-wait 2; }
FAILS=0; NPASS=0
say() { echo "$(date -u +%T) $*"; }
pass() { say "PASS $*"; NPASS=$((NPASS + 1)); }
fail() { say "FAIL $*"; FAILS=$((FAILS + 1)); }
check() { local what=$1; shift; if "$@" > /dev/null 2>&1; then pass "$what"; else fail "$what"; fi; }
wait_file() { local i; for ((i = 0; i < $2 * 2; i++)); do [ -e "$1" ] && return 0; sleep 0.5; done; return 1; }
wait_grep() { local i; for ((i = 0; i < $3; i++)); do grep -q "$1" "$2" 2>/dev/null && return 0; sleep 1; done; return 1; }
rows() { "$PYV" -c 'import sys; sys.path.insert(0, sys.argv[2]); import math_lib; print(len(math_lib.read_gz_rows(sys.argv[1])[0]))' "$1" "$X/pod" 2>/dev/null || echo 0; }
done_ok() { grep -q '"complete": true' "$R/out/$1/count.json" 2>/dev/null && [ -f "$R/out/$1/state/DONE" ]; }
[ -x "$PYV" ] && [ -x "$GRADE_PY" ] || { echo "need DRYRUN_PY and GRADE_PY"; exit 2; }
rm -rf "$W"; mkdir -p "$W"

setup() {  # setup <name> <FAKE_P_CORRECT> <n problems> <FAKE_STEP_S>: a fresh fake pod, problems, 7 checkpoints, push
  WS=$W/$1; POD=$WS/pod/workspace
  export POD_ROOT=$POD/mp POD_MODELS=$POD/models POD_DAN=$POD/nd-takehome POD_PY=$PYV
  export MP_DATA=$WS/serrano PROBLEMS_DIR=$WS/problems CKPT_CSV_LOCAL=$WS/checkpoints_fake.csv
  export PATH="$D/bin:$PATH" LPY=python3
  BASE_ENV="MP_DRYRUN=1 PYTHONPATH=$D/ctl_stubs:$D/stubs HF_HOME=$POD/.hf FAKE_PROBLEMS=$POD/mp/problems/problems.jsonl FAKE_P_CORRECT=$2 FAKE_STEP_S=$4 PATH=$D/bin:$(dirname "$PYV"):/usr/local/bin:/usr/bin:/bin"
  export POD_ENV=$BASE_ENV
  export MAX_TOKENS=400 HB_SECONDS=1 PROGRESS_SECONDS=2 METRICS_SECONDS=1 QUEUE_POLL=1 GPU_FREE_MIB= VERIFY_SHA=1 MAX_NUM_SEQS=16
  R=$POD_ROOT
  mkdir -p "$R/meta" "$POD_MODELS/tok" "$POD_DAN/olmo32" "$PROBLEMS_DIR" "$MP_DATA"
  for f in sample.py grade.py oi_math_utils.py; do git -C "$DAN_SRC" show "8e744a89:olmo32/$f" > "$POD_DAN/olmo32/$f"; done
  echo "GPU_OK 2" > "$R/meta/gpu_status"; date -u +%FT%TZ > "$R/meta/setup.done"; echo '{}' > "$POD_MODELS/tok/tokenizer.json"
  "$PYV" -c 'import json, sys; rs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rs = [r for r in rs if r["answer_type"] == "integer"][: int(sys.argv[3])]
open(sys.argv[2], "w").write("".join(json.dumps(r) + "\n" for r in rs))' "$X/problems/problems.jsonl" "$PROBLEMS_DIR/problems.jsonl" "$3"
  "$PYV" -c 'import json, sys; [print(json.loads(l)["pid"]) for l in open(sys.argv[1])]' "$PROBLEMS_DIR/problems.jsonl" > "$PROBLEMS_DIR/all.pids"
  TB=$("$PYV" -c 'import sys; sys.path.insert(0, sys.argv[1]); import fakehub; print(fakehub.total_bytes())' "$D/stubs")
  { echo "name,code,repo,revision,step,commit,n_shards,weight_bytes,weights_digest"
    echo "dpo,0,fake/Olmo-dpo,main,0,$(echo -n dpo | sha1sum | cut -c1-40),14,$TB,fake"
    i=1; for s in 0100 0500 0750 1100 1600 2300; do
      echo "s$s,$i,fake/Olmo-rl,step_$s,$((10#$s)),$(echo -n "s$s" | sha1sum | cut -c1-40),14,$TB,fake"; i=$((i + 1)); done
  } > "$CKPT_CSV_LOCAL"
  bash "$MPS" push "$A" > "$WS/push.log" 2>&1 || { fail "push ($1)"; return 1; }
  say "fake pod $1: $(wc -l < "$PROBLEMS_DIR/all.pids") problems, FAKE_P_CORRECT=$2"
}
stage_a_by_hand() {  # the RUNBOOK's two-lane commands: qA0 on GPU 0, qA1 on GPU 1 ($1: qA1's POD_ENV, $2: RETRIES)
  printf 'A s2300 problems/all.pids 4\n' > "$WS/qA0.txt"; printf 'A dpo problems/all.pids 4\n' > "$WS/qA1.txt"
  GPUS=0 bash "$MPS" queue "$A" qA0 "$WS/qA0.txt" > /dev/null 2>&1
  GPUS=1 RETRIES=${2:-1} POD_ENV="${1:-$BASE_ENV}" bash "$MPS" queue "$A" qA1 "$WS/qA1.txt" > /dev/null 2>&1
}
CLOG() { echo "$MP_DATA/controller_$A/controller.log"; }

# ======================================================================================================== scenario 1
say "== scenario 1: no pre-RL successes; halt and rerun; SIGKILL and restart; stage-D rounds D1-D7"
setup s1 "s2300=0.95,dpo=0.0,s0100=0.05,s0500=0.1" 6 0.01 || exit 1
NOW=$(date -u +%FT%TZ)
stage_a_by_hand "$BASE_ENV FAKE_STEP_S=0.3" 0
for _ in $(seq 1 120); do [ "$(rows "$R/out/A/dpo/samples.jsonl.gz")" -ge 2 ] && break; sleep 0.5; done
bash "$MPS" stop "$A" qA1 > /dev/null 2>&1
check "A dpo stopped by hand: FAILED (rc=143)" wait_grep "rc=143" "$R/out/A/dpo/state/FAILED" 60
ctl run --alias "$A" --pod-created "$NOW" --poll 3 --grade-py "$GRADE_PY" --dan-src "$DAN_SRC" > "$WS/ctl_run1.txt" 2>&1
rc=$?
check "controller halts on the FAILED A/dpo (exit 2, CONTROLLER_HALT)" bash -c "[ $rc = 2 ] && grep -q 'CONTROLLER_HALT A/dpo FAILED' '$(CLOG)'"
check "  ... and launched nothing" bash -c "! grep -q LAUNCHED '$(CLOG)' && [ ! -e '$R/queues/B_s2300' ]"
ctl run --alias "$A" --pod-created "$NOW" --poll 3 --grade-py "$GRADE_PY" --dan-src "$DAN_SRC" > "$WS/ctl_run2.txt" 2>&1
rc=$?
check "rerun without a fix: halts again (exit 2), same reason" bash -c "[ $rc = 2 ] && [ \$(grep -c 'CONTROLLER_HALT A/dpo FAILED' '$(CLOG)') = 2 ]"
GPUS=1 bash "$MPS" start "$A" A dpo problems/all.pids 4 > /dev/null 2>&1   # the fix, by hand: resume the job
out=$(ctl start --alias "$A" --pod-created "$NOW" --poll 3 --grade-py "$GRADE_PY" --dan-src "$DAN_SRC" 2>&1)
check "controller started detached" grep -q CONTROLLER_STARTED <<< "$out"
out=$(ctl start --alias "$A" --pod-created "$NOW" --poll 3 2>&1); rc=$?
check "a second instance is refused (CONTROLLER_LOCKED)" bash -c "[ $rc = 3 ] && grep -q CONTROLLER_LOCKED <<< '$out'"
check "it launched B on both lanes" wait_file "$MP_DATA/controller_$A/steps/launch_B_dpo.json" 300
pid=$(cat "$MP_DATA/controller_$A/controller.pid" 2>/dev/null)
[ -n "$pid" ] && kill -KILL "$pid"
sleep 1
out=$(ctl start --alias "$A" --pod-created "$NOW" --poll 3 --grade-py "$GRADE_PY" --dan-src "$DAN_SRC" 2>&1)
check "restarted after SIGKILL" grep -q CONTROLLER_STARTED <<< "$out"
echo 2 > "$WS/ssh_fail"   # the controller's next two ssh connections fail
check "CONTROLLER_DONE (scenario 1)" wait_grep "CONTROLLER_DONE" "$(CLOG)" 2400
for j in A/s2300 A/dpo B/s2300 B/dpo C/s2300 C/s1600 C/s1100 C/s0750 C/s0500 C/s0100 C/dpo; do
  check "$j DONE and complete" done_ok "$j"; done
check "two dropped ssh connections: retried (SSH_RETRY), no halt" bash -c "grep -q SSH_RETRY '$(CLOG)' && [ \$(cat '$WS/ssh_fail') = 0 ] && ! grep -q 'CONTROLLER_HALT.*failed 4 times' '$(CLOG)'"
check "the queues it launched use --max-num-seqs 16" bash -c "grep -q '\"max_num_seqs\": 16' '$R/out/C/s2300/job.json' && grep -q '\"max_num_seqs\": 16' '$R/out/B/dpo/job.json' && grep -q 'max_num_seqs 16 for every queue' '$(CLOG)'"
check "B launched once per lane despite the SIGKILL" bash -c "[ \$(grep -c QUEUE_START '$R/queues/B_s2300/queue.log') = 1 ] && [ \$(grep -c QUEUE_START '$R/queues/B_dpo/queue.log') = 1 ]"
check "every C job sampled once (one attempt each)" bash -c "for c in s2300 s1600 s1100 s0750 s0500 s0100 dpo; do [ \$(wc -l < '$R/out/C/'\$c/state/attempts.jsonl) = 1 ] || exit 1; done"
check "stage-D round 1 ran on lane 1 (GPU 1)" bash -c "ls '$R/out' | grep -q '^D1' && grep -q '\"gpus\": \"1\"' '$R/out/'D1*/dpo/job.json"
say "stage D: $(grep -E 'D_ROUND|D_DONE' "$(CLOG)" | cut -d'|' -f1 | cut -c22- | tr '\n' ';')"
check "stage D ran D1 ... D7 on lane 1 and ended after D7 (no D8)" bash -c "grep -q 'D_DONE stage D ends after 7 round(s): after round D7' '$(CLOG)' && for r in 1 2 3 4 5 6 7; do ls '$R/out' | grep -q \"^D\$r\\\$\" && grep -q '\"gpus\": \"1\"' '$R/out/D'\$r/dpo/job.json || exit 1; done; ! ls '$R/out' | grep -q '^D8'"
check "  ... every D round 32 draws per problem, its queue kept dpo (KEEP_WEIGHTS=dpo)" "$PYV" -c 'import json, sys; d = sys.argv[1]; j = lambda f: json.load(open(f"{d}/{f}.json"))
sys.exit(0 if all(j(f"launch_qD{r}")["env"].get("KEEP_WEIGHTS") == "dpo" and all(n == 32 for _, n, _ in j(f"d_round_{r}")["jobs"]) for r in range(1, 8)) else 1)' "$MP_DATA/controller_$A/steps"
check "grader self-test at every start (GRADER_SELFTEST_OK), projection with a central guess" bash -c "[ \$(grep -c GRADER_SELFTEST_OK '$(CLOG)') -ge 3 ] && grep -q 'central guess \\\$' '$(CLOG)'"
check "dpo never deleted by lane 0 (KEEP_WEIGHTS=dpo)" bash -c "! grep -q 'WEIGHTS_DELETED dpo' '$R/queues/qC0/queue.log'"
check "fetches all FETCH_OK (A, B, C/dpo, each D round, C)" bash -c "grep -q 'FETCH_OK A' '$(CLOG)' && grep -q 'FETCH_OK B' '$(CLOG)' && grep -q 'FETCH_OK C/dpo' '$(CLOG)' && grep -q 'FETCH_OK D1' '$(CLOG)' && grep -q 'FETCH_OK C |' '$(CLOG)'"
check "graded A, B, C/dpo and D files; benchmark and stage-D analyses saved" bash -c "cd '$MP_DATA/controller_$A' && ls graded/A/s2300.jsonl graded/A/dpo.jsonl graded/B/dpo.jsonl graded/C/dpo.jsonl results/benchmark/benchmark.json results/stage_d_r1/stage_d.json && ls graded/ | grep -q '^D1'"
check "every log line after the first status carries counts and cost" bash -c "grep -v -E 'CONTROLLER_START' '$(CLOG)' | grep -E 'LAUNCHED|GRADED|FETCH_OK' | grep -v 'spent \\$' | wc -l | grep -qx 0"
check "no BUDGET_WARN (pod created at the start)" bash -c "! grep -q BUDGET_WARN '$(CLOG)'"
out=$("$PYV" "$X/pod/math_check.py" "$MP_DATA/runs_$A/out" 2>&1); echo "$out" | head -n 1
check "math_check over everything fetched: CHECK_OK" grep -q "^CHECK_OK" <<< "$out"
out=$(ctl status --alias "$A" 2>&1)
check "status: not running, steps listed" bash -c "grep -q 'not running' <<< \"\$1\" && grep -q d_done <<< \"\$1\"" _ "$out"
say "ladder: $(grep -E 'LADDER_|WEIGHTS_HOLD' "$(CLOG)" | cut -d'|' -f1 | cut -c22- | cut -c1-120 | tr '\n' ';')"
check "ladder: s0100 and s0500 held at the first tick; qC0 kept them (needed by hold)" bash -c "grep -q 'WEIGHTS_HOLD_ADD s0100 s0500' '$(CLOG)' && grep -q 'WEIGHTS_KEPT s0500: needed by hold' '$R/queues/qC0/queue.log' && grep -q 'WEIGHTS_KEPT s0100: needed by hold' '$R/queues/qC0/queue.log'"
check "  ... waves L<w> ran on lane 0 after qC0 (GPU 0), at least one for s0100 and one for s0500" bash -c "grep -q 'LADDER_WAVE L1 on lane 0' '$(CLOG)' && ls '$R/out' | grep -q '^L' && for j in '$R'/out/L*/*/job.json; do grep -q '\"gpus\": \"0\"' \$j || exit 1; done && ls -d '$R'/out/L*/s0100 > /dev/null && ls -d '$R'/out/L*/s0500 > /dev/null && [ \$(stat -c %Y '$R/queues/qC0/state/DONE') -le \$(stat -c %Y '$R/queues/qL1/queue.log') ]"
check "  ... every wave within the caps: <= 3 extra rounds of s0100 and <= 1 of s0500 per problem, <= 9 waves" "$PYV" -c 'import json, sys, glob, collections
c = collections.Counter()
ws = sorted(glob.glob(sys.argv[1] + "/ladder_wave_*.json"))
for w in ws:
    for t, ck, n, pids in json.load(open(w))["jobs"]:
        assert n <= 32
        for p in pids: c[(ck, p)] += 1
sys.exit(0 if ws and len(ws) <= 9 and all(v <= {"s0100": 3, "s0500": 1}[k[0]] for k, v in c.items()) else 1)' "$MP_DATA/controller_$A/steps"
check "  ... LADDER_DONE after D_DONE, holds released, then CONTROLLER_DONE; the ladder results saved" bash -c "l=\$(grep -n 'LADDER_DONE' '$(CLOG)' | cut -d: -f1); d=\$(grep -n 'D_DONE' '$(CLOG)' | cut -d: -f1); e=\$(grep -n CONTROLLER_DONE '$(CLOG)' | cut -d: -f1); [ -n \"\$l\" ] && [ \$d -lt \$l ] && [ \$l -lt \$e ] && grep -q 'WEIGHTS_HOLD_RELEASE' '$(CLOG)' && ls '$MP_DATA'/controller_$A/results/ladder_w*/ladder.json > /dev/null && ! grep -q LADDER_HALT '$(CLOG)'"
check "  ... every ladder job fetched (FETCH_OK) and graded" bash -c "for j in '$R'/out/L*/*/; do t=\$(basename \$(dirname \$j)); c=\$(basename \$j); grep -q \"FETCH_OK \$t/\$c\" '$(CLOG)' && [ -s '$MP_DATA/controller_$A/graded/'\$t/\$c.jsonl ] || exit 1; done"

# ======================================================================================================== scenario 2
say "== scenario 2: frequent pre-RL successes; empty stage-D list; rebalance; BUDGET_WARN; stop and restart"
setup s2 "s2300=0.95,dpo=0.4" 10 0.05 || exit 1
EARLY=$(date -u -d '30 hours ago' +%FT%TZ)
stage_a_by_hand "" 1
out=$(ctl start --alias "$A" --pod-created "$EARLY" --poll 3 --grade-py "$GRADE_PY" --dan-src "$DAN_SRC" 2>&1)
check "controller started (pod created 30 h ago)" grep -q CONTROLLER_STARTED <<< "$out"
echo >> "$CKPT_CSV_LOCAL"   # a pushed file changes after the start (one blank line)
check "push guard: CONTROLLER_HALT before B is pushed or launched" wait_grep "CONTROLLER_HALT pod files changed since start: checkpoints.csv" "$(CLOG)" 300
check "  ... nothing launched" bash -c "! grep -q LAUNCHED '$(CLOG)' && [ ! -e '$R/queues/B_s2300' ]"
out=$(ctl start --alias "$A" --pod-created "$EARLY" --poll 3 --grade-py "$GRADE_PY" --dan-src "$DAN_SRC" 2>&1)
check "restart accepts the change (hashes recorded again)" grep -q CONTROLLER_STARTED <<< "$out"
sleep 4
ctl stop --alias "$A" > /dev/null 2>&1
check "stop: CONTROLLER_STOPPED, process gone" bash -c "for i in \$(seq 1 60); do grep -q CONTROLLER_STOPPED '$(CLOG)' && [ ! -e '$MP_DATA/controller_$A/controller.pid' ] && exit 0; sleep 1; done; exit 1"
out=$(ctl start --alias "$A" --pod-created "$EARLY" --poll 3 --grade-py "$GRADE_PY" --dan-src "$DAN_SRC" 2>&1)
check "started again" grep -q CONTROLLER_STARTED <<< "$out"
check "CONTROLLER_DONE (scenario 2)" wait_grep "CONTROLLER_DONE" "$(CLOG)" 900
check "BUDGET_WARN written, and the run went on to the end" bash -c "grep -q 'BUDGET_WARN projected total' '$(CLOG)' && grep -q CONTROLLER_DONE '$(CLOG)'"
check "stage D: empty list after C dpo, no round run (spend above \$285 but the list decides)" bash -c "grep -q 'D_DONE stage D ends after 0 round(s): the list is empty' '$(CLOG)' && ! ls '$R/out' | grep -q '^D' && ! grep -q D_STOPPED_BUDGET '$(CLOG)'"
check "rebalance: at least one checkpoint moved from qC0 to lane 1" grep -q "REBALANCE moved 'C s0" "$(CLOG)"
mv_ck=$(grep -o "REBALANCE moved 'C s[0-9]*" "$(CLOG)" | head -n 1 | awk '{print $NF}')
say "moved: $(grep -o "REBALANCE moved 'C s[0-9]*" "$(CLOG)" | awk '{print $NF}' | tr '\n' ' ')"
check "  ... the first move was the last line of qC0 (s0100)" test "$mv_ck" = s0100
check "  ... it ran on GPU 1, never started by qC0, qC0's file backed up first" bash -c "grep -q '\"gpus\": \"1\"' '$R/out/C/$mv_ck/job.json' && ! grep -q 'JOB_START line [0-9]*: C $mv_ck' '$R/queues/qC0/queue.log' && ls '$R/queues/qC0/' | grep -q before_move"
for c in s2300 s1600 s1100 s0750 s0500 s0100 dpo; do check "C/$c DONE once" bash -c "done_ok() { grep -q '\"complete\": true' '$R/out/C/$c/count.json' && [ -f '$R/out/C/$c/state/DONE' ]; }; done_ok && [ \$(wc -l < '$R/out/C/$c/state/attempts.jsonl') = 1 ]"; done
out=$("$PYV" "$X/pod/math_check.py" "$MP_DATA/runs_$A/out" 2>&1); echo "$out" | head -n 1
check "math_check: CHECK_OK" grep -q "^CHECK_OK" <<< "$out"

say "controller log (scenario 2), first 3 and last 3 lines:"
head -n 3 "$(CLOG)" | cut -c1-260; tail -n 3 "$(CLOG)" | cut -c1-260

# ======================================================================================================== scenario 3
say "== scenario 3: D_STOPPED_BUDGET after D1 while lane 0 is on stage C; two successive rebalance moves"
setup s3 "s2300=0.95,dpo=0.0" 6 0.25 || exit 1
export POD_ENV="$BASE_ENV FAKE_STEP_SPEC=dpo=0.01"
NOW=$(date -u +%FT%TZ)
stage_a_by_hand "" 1
out=$(ctl start --alias "$A" --pod-created "$NOW" --poll 3 --grade-py "$GRADE_PY" --dan-src "$DAN_SRC" --d-budget-stop 100000 2>&1)
check "controller started (--d-budget-stop 100000)" grep -q CONTROLLER_STARTED <<< "$out"
check "stage-D round D1 launched" wait_grep "D_ROUND D1" "$(CLOG)" 1200
ctl stop --alias "$A" > /dev/null 2>&1
check "stopped" bash -c "for i in \$(seq 1 60); do grep -q CONTROLLER_STOPPED '$(CLOG)' && [ ! -e '$MP_DATA/controller_$A/controller.pid' ] && exit 0; sleep 1; done; exit 1"
out=$(ctl start --alias "$A" --pod-created "$NOW" --poll 3 --grade-py "$GRADE_PY" --dan-src "$DAN_SRC" --d-budget-stop 0 2>&1)
check "started again with --d-budget-stop 0 (recorded in settings.json)" bash -c "grep -q CONTROLLER_STARTED <<< '$out' && sleep 5 && grep -q '\"d_budget_stop\": 0.0' '$MP_DATA/controller_$A/settings.json'"
check "CONTROLLER_DONE (scenario 3)" wait_grep "CONTROLLER_DONE" "$(CLOG)" 1800
say "budget stop: $(grep D_STOPPED_BUDGET "$(CLOG)" | cut -c1-200)"
check "D_STOPPED_BUDGET before D2, with the spend and the problems left; D1 done, no D2" bash -c "grep -q 'D_STOPPED_BUDGET spent \\\$[0-9.]* >= \\\$0: round D2 not started; [1-6] problems left: ' '$(CLOG)' && grep -q '\"complete\": true' '$R/out/D1/dpo/count.json' && [ -f '$R/out/D1/dpo/state/DONE' ] && ! ls '$R/out' | grep -q '^D2'"
check "  ... while lane 0 was still on stage C (a C job running in that line)" bash -c "grep D_STOPPED_BUDGET '$(CLOG)' | grep -q 'running: .*C/s[0-9]'"
check "  ... d_done marker says budget; final analysis with --budget-stop saved (problems cut short)" bash -c "grep -q '\"reason\": \"budget\"' '$MP_DATA/controller_$A/steps/d_done.json' && grep -q 'cut short by the budget' '$MP_DATA/controller_$A/results/stage_d_r2_budget_stop/stage_d.json'"
moves=$(grep -o "REBALANCE moved 'C s[0-9]*" "$(CLOG)" | awk '{print $NF}' | tr '\n' ' ')
say "moved: $moves"
check "two successive moves: s0100, then s0500, each on GPU 1, never started by qC0" bash -c "[ '$moves' = 's0100 s0500 ' ] && for c in s0100 s0500; do grep -q '\"gpus\": \"1\"' '$R/out/C/'\$c/job.json && ! grep -q \"JOB_START line [0-9]*: C \$c\" '$R/queues/qC0/queue.log' || exit 1; done"
check "  ... the second move started after the first moved job was DONE" bash -c "[ \$(stat -c %Y '$R/out/C/s0100/state/DONE') -le \$(stat -c %Y '$R/out/C/s0500/job.json') ]"
check "dpo never deleted by qC0 or by the D queue" bash -c "! grep -q 'WEIGHTS_DELETED dpo' '$R/queues/qC0/queue.log' && ! grep -q 'WEIGHTS_DELETED dpo' '$R/queues/qD1/queue.log'"
for c in s2300 s1600 s1100 s0750 s0500 s0100 dpo; do check "C/$c DONE once" bash -c "grep -q '\"complete\": true' '$R/out/C/$c/count.json' && [ -f '$R/out/C/$c/state/DONE' ] && [ \$(wc -l < '$R/out/C/$c/state/attempts.jsonl') = 1 ]"; done
out=$("$PYV" "$X/pod/math_check.py" "$MP_DATA/runs_$A/out" 2>&1); echo "$out" | head -n 1
check "math_check: CHECK_OK" grep -q "^CHECK_OK" <<< "$out"
check "ladder: the moved C s0100 queue kept s0100 (held); LADDER_DONE, holds released" bash -c "grep -q 'WEIGHTS_KEPT s0100: needed by hold' '$R/queues/C_s0100/queue.log' && grep -q LADDER_DONE '$(CLOG)' && grep -q WEIGHTS_HOLD_RELEASE '$(CLOG)'"
if [ "$FAILS" = 0 ]; then say "CTL_DRYRUN_OK: $NPASS checks passed"; exit 0; fi
say "CTL_DRYRUN_FAILED: $FAILS of $((NPASS + FAILS)) checks failed"; exit 1
