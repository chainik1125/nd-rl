#!/usr/bin/env bash
# run_reach_dryrun.sh: Amendment 4's helper reach.py end to end on the dry run's fake pod (no GPU, no vLLM, no
# network), with the real analyze.py reach-sets / reach --next, grade_math.py, math_pod.sh and math_check.py.
#
# Fake models (FAKE_P_PID_FILE, dryrun/ctl_stubs): 8 problems; 4 the final model solves and the pre-RL model never or
# rarely (forward; one of them curated, with stage-C draws of both models), 2 the converse (reverse), 2 both solve.
# The state the controller leaves is built by hand: stages A, B (8 draws on every problem) and C (curated) on both
# lanes, fetched, A/B/C-dpo graded into controller_rp-dryrun/graded (C/s2300 left for reach.py to grade).
# Scenario 1: refused before CONTROLLER_DONE; --dry-run starts nothing; a busy GPU 0 makes the forward round wait
# while the reverse round starts on GPU 1; --follow runs every round (E, Ep1, Ep2, Ep3, then the solver round Ep4 of
# the other model) to the final reading; holds, DELETE_WEIGHTS=0, fetch, grading, seeds, math_check, then XE (the
# continuation of every E-family job) over problems/reach_all.pids. Scenario 2 (a second fake pod): the budget rule
# declines the rounds after E in both directions; the final reading runs with --budget-stop.
# Prints PASS / FAIL per check and REACH_DRYRUN_OK or REACH_DRYRUN_FAILED.
# env: REACH_DRYRUN_WORK (default /scratch/cowifornia/nd-rl/olmo_elicit/math_passk_dev/amend4_work/reach_dryrun; wiped),
#      DRYRUN_PY (python with numpy), DAN_SRC, GRADE_PY (python with the grader's packages).
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
X=$(dirname "$D")
W=${REACH_DRYRUN_WORK:-/scratch/cowifornia/nd-rl/olmo_elicit/math_passk_dev/amend4_work/reach_dryrun}
PYV=${DRYRUN_PY:-/scratch/cowifornia/nd-rl/worktrees/two-authors/code/.venv/bin/python}
DAN_SRC=${DAN_SRC:-/scratch/cowifornia/nd-rl/olmo_elicit/ext/nd-takehome}
GRADE_PY=${GRADE_PY:-/scratch/cowifornia/nd-rl/olmo_math/venv_grade_math/bin/python}
A=rp-dryrun
MPS=$X/pod/math_pod.sh
FAILS=0; NPASS=0
say() { echo "$(date -u +%T) $*"; }
pass() { say "PASS $*"; NPASS=$((NPASS + 1)); }
fail() { say "FAIL $*"; FAILS=$((FAILS + 1)); }
check() { local what=$1; shift; if "$@" > /dev/null 2>&1; then pass "$what"; else fail "$what"; fi; }
wait_file() { local i; for ((i = 0; i < $2 * 2; i++)); do [ -e "$1" ] && return 0; sleep 0.5; done; return 1; }
[ -x "$PYV" ] && "$PYV" -c 'import numpy' || { echo "need a python with numpy: DRYRUN_PY"; exit 2; }
case $W in /scratch/cowifornia/nd-rl/olmo_elicit/math_passk/*) echo "refusing a work folder inside the live MP_DATA"; exit 2 ;; esac
rm -rf "$W"; mkdir -p "$W"

reach() { "$PYV" "$X/reach.py" "$@" --alias "$A" --grade-py "$GRADE_PY" --dan-src "$DAN_SRC" --retry-wait 1; }

setup() {  # setup <name>: a fake pod, stages A, B, C by hand, fetched and graded as the controller leaves them
  WS=$W/$1; POD=$WS/pod/workspace
  export POD_ROOT=$POD/mp POD_MODELS=$POD/models POD_DAN=$POD/nd-takehome POD_PY=$PYV
  export MP_DATA=$WS/serrano CKPT_CSV_LOCAL=$WS/checkpoints_fake.csv
  CD=$MP_DATA/controller_$A; export PROBLEMS_DIR=$CD/problems
  export PATH="$D/bin:$PATH" LPY=python3
  BASE_ENV="MP_DRYRUN=1 PYTHONPATH=$D/ctl_stubs:$D/stubs HF_HOME=$POD/.hf FAKE_PROBLEMS=$POD/mp/problems/problems.jsonl FAKE_P_PID_FILE=$WS/p_pid.json FAKE_STEP_S=0.002 PATH=$D/bin:$(dirname "$PYV"):/usr/local/bin:/usr/bin:/bin"
  export POD_ENV=$BASE_ENV
  export MAX_TOKENS=400 HB_SECONDS=1 PROGRESS_SECONDS=2 METRICS_SECONDS=1 QUEUE_POLL=1 GPU_FREE_MIB= VERIFY_SHA=1 MAX_NUM_SEQS=32
  R=$POD_ROOT
  mkdir -p "$R/meta" "$POD_MODELS/tok" "$POD_DAN/olmo32" "$PROBLEMS_DIR" "$CD/graded"
  for f in sample.py grade.py oi_math_utils.py; do git -C "$DAN_SRC" show "8e744a89:olmo32/$f" > "$POD_DAN/olmo32/$f"; done
  echo "GPU_OK 2" > "$R/meta/gpu_status"; date -u +%FT%TZ > "$R/meta/setup.done"; echo '{}' > "$POD_MODELS/tok/tokenizer.json"
  "$PYV" - "$X/problems/problems.jsonl" "$PROBLEMS_DIR" "$WS/p_pid.json" << 'PYEOF'
import json, sys
rs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rs = [r for r in rs if r["answer_type"] == "integer"][:8]
d = sys.argv[2]
open(f"{d}/problems.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rs))
p = [r["pid"] for r in rs]
open(f"{d}/all.pids", "w").write("".join(x + "\n" for x in p))
open(f"{d}/candidates.pids", "w").write("".join(x + "\n" for x in p))
open(f"{d}/curated.pids", "w").write(p[3] + "\n")
spec = {"s2300": {**{x: 0.9 for x in p[:4]}, p[4]: 0.0, p[5]: 0.0, p[6]: 0.6, p[7]: 0.6},
        "dpo": {p[0]: 0.0, p[1]: 0.0, p[2]: 0.05, p[3]: 0.0, p[4]: 0.9, p[5]: 0.9, p[6]: 0.6, p[7]: 0.6}}
json.dump(spec, open(sys.argv[3], "w"))
PYEOF
  TB=$("$PYV" -c 'import sys; sys.path.insert(0, sys.argv[1]); import fakehub; print(fakehub.total_bytes())' "$D/stubs")
  { echo "name,code,repo,revision,step,commit,n_shards,weight_bytes,weights_digest"
    echo "dpo,0,fake/Olmo-dpo,main,0,$(echo -n dpo | sha1sum | cut -c1-40),14,$TB,fake"
    echo "s2300,6,fake/Olmo-rl,step_2300,2300,$(echo -n s2300 | sha1sum | cut -c1-40),14,$TB,fake"; } > "$CKPT_CSV_LOCAL"
  printf 'A s2300 problems/all.pids 4\nB s2300 problems/candidates.pids 8\nC s2300 problems/curated.pids 32\n' > "$WS/q0.txt"
  printf 'A dpo problems/all.pids 4\nB dpo problems/candidates.pids 8\nC dpo problems/curated.pids 32\n' > "$WS/q1.txt"
  GPUS=0 bash "$MPS" queue "$A" qABC0 "$WS/q0.txt" > "$WS/setup.log" 2>&1
  GPUS=1 bash "$MPS" queue "$A" qABC1 "$WS/q1.txt" >> "$WS/setup.log" 2>&1
  wait_file "$R/queues/qABC0/state/DONE" 300 && wait_file "$R/queues/qABC1/state/DONE" 300 || { fail "setup $1: stages A-C"; return 1; }
  bash "$MPS" fetch "$A" all >> "$WS/setup.log" 2>&1
  for j in A/s2300 A/dpo B/s2300 B/dpo C/dpo; do
    mkdir -p "$CD/graded/${j%/*}"
    OLMO32_DIR=$POD_DAN/olmo32 "$GRADE_PY" "$X/grade_math.py" "$MP_DATA/runs_$A/out/$j/samples.jsonl.gz" \
      --out "$CD/graded/$j.jsonl" --problems "$PROBLEMS_DIR/problems.jsonl" >> "$WS/setup.log" 2>&1 || { fail "grade $j"; return 1; }
  done
  NOW=$(date -u +%FT%TZ)
  echo "{\"pod_created\": \"$NOW\", \"price\": 10.58, \"max_num_seqs\": 32}" > "$CD/settings.json"
  echo "$NOW CONTROLLER_START alias $A (fake)" > "$CD/controller.log"
  say "fake pod $1 ready: stages A, B, C fetched; graded A, B, C/dpo"
}
RLOG() { echo "$MP_DATA/reach_$A/reach.log"; }
ST() { echo "$MP_DATA/reach_$A/steps"; }

# ======================================================================================================== scenario 1
say "== scenario 1: the whole reach test"
setup s1 || exit 1
out=$(reach step 2>&1); rc=$?
check "refused before CONTROLLER_DONE (REACH_REFUSED), nothing started" bash -c "[ $rc != 0 ] && grep -q REACH_REFUSED <<< \"\$1\" && ! ls '$R/queues' | grep -q reach" _ "$out"
echo "$(date -u +%FT%TZ) CONTROLLER_DONE stages A-D (and the ladder) finished and fetched (fake)" >> "$CD/controller.log"
out=$(reach step --dry-run 2>&1); echo "$out" | grep -E 'WOULD|HALT|Error' | cut -c1-200
check "--dry-run: would hold, would start forward E on dpo (GPU 0) and reverse E on s2300 (GPU 1)" bash -c "grep -q 'REACH_WOULD math_pod.sh hold $A add dpo s2300' <<< \"\$1\" && grep -q 'REACH_WOULD_START forward E dpo:.*GPU 0' <<< \"\$1\" && grep -q 'REACH_WOULD_START reverse E s2300:.*GPU 1' <<< \"\$1\"" _ "$out"
check "  ... and changed nothing: no reach queue" bash -c "! ls '$R/queues' | grep -q reach"
check "  ... no hold, no steps, no pid file" bash -c "[ ! -e '$R/meta/hold_weights' ] && [ ! -e '$(ST)' ] && [ ! -e '$PROBLEMS_DIR/reach_all.pids' ]"
ls "$R/meta" "$MP_DATA/reach_$A" "$PROBLEMS_DIR" | tr '\n' ' '; echo
printf 'T1 s2300 problems/all.pids 3\n' > "$WS/qT.txt"
GPUS=0 POD_ENV="$BASE_ENV FAKE_STEP_S=0.4" bash "$MPS" queue "$A" qBusy "$WS/qT.txt" > /dev/null 2>&1
wait_file "$R/queues/qBusy/state/RUNNING" 30 > /dev/null
out=$(reach step 2>&1); echo "$out" | grep -E 'REACH_(WAIT|ROUND|HOLD|SETS)' | cut -c1-220
check "GPU 0 busy (qBusy): the forward round waits, the reverse round starts on GPU 1" bash -c "grep -q 'REACH_WAIT forward E dpo.*GPU 0 busy (qBusy)' <<< \"\$1\" && grep -q 'REACH_ROUND reverse E s2300.*GPU 1' <<< \"\$1\" && [ -e '$(ST)/round_reverse_E.json' ] && [ ! -e '$(ST)/round_forward_E.json' ]" _ "$out"
check "holds dpo and s2300 on the pod; sets written; reach_all.pids pushed" bash -c "grep -qx dpo '$R/meta/hold_weights' && grep -qx s2300 '$R/meta/hold_weights' && [ -s '$MP_DATA/reach_$A/sets/forward.pids' ] && [ -s '$R/problems/reach_all.pids' ]"
say "sets: forward $(tr '\n' ' ' < "$MP_DATA/reach_$A/sets/forward.pids")| curated $(tr '\n' ' ' < "$MP_DATA/reach_$A/sets/forward_curated.pids")| reverse $(tr '\n' ' ' < "$MP_DATA/reach_$A/sets/reverse.pids")"
timeout 1500 "$PYV" "$X/reach.py" step --alias "$A" --grade-py "$GRADE_PY" --dan-src "$DAN_SRC" --retry-wait 1 --follow 3 --max-hours 0.4 > "$WS/follow.txt" 2>&1
rc=$?
grep -E 'REACH_(ROUND|DONE|FINISHED|HALT|DECLINED)|FETCH_OK|Error' "$WS/follow.txt" | cut -d'|' -f1 | cut -c1-170
check "--follow ran to REACH_FINISHED (exit 0), both directions done (not cut short)" bash -c "[ $rc = 0 ] && grep -q REACH_FINISHED '$(RLOG)' && grep -q '\"reason\": \"done\"' '$(ST)/forward_over.json' && grep -q '\"reason\": \"done\"' '$(ST)/reverse_over.json'"
check "forward rounds E Ep1 Ep2 Ep3 on dpo then the solver Ep4 on s2300, all on GPU 0" "$PYV" -c 'import json, sys, glob
rs = sorted((json.load(open(f)) for f in glob.glob(sys.argv[1] + "/round_forward_*.json")), key=lambda r: r["utc"])
got = [(r["tag"], r["ckpt"], r["n"], r["gpu"]) for r in rs]
print(got)
sys.exit(0 if got == [("E", "dpo", 32, 0), ("Ep1", "dpo", 32, 0), ("Ep2", "dpo", 64, 0), ("Ep3", "dpo", 128, 0), ("Ep4", "s2300", 32, 0)] else 1)' "$(ST)"
check "reverse rounds E Ep1 Ep2 Ep3 on s2300 then the solver Ep4 on dpo, all on GPU 1" "$PYV" -c 'import json, sys, glob
rs = sorted((json.load(open(f)) for f in glob.glob(sys.argv[1] + "/round_reverse_*.json")), key=lambda r: r["utc"])
got = [(r["tag"], r["ckpt"], r["n"], r["gpu"]) for r in rs]
sys.exit(0 if got == [("E", "s2300", 32, 1), ("Ep1", "s2300", 32, 1), ("Ep2", "s2300", 64, 1), ("Ep3", "s2300", 128, 1), ("Ep4", "dpo", 32, 1)] else 1)' "$(ST)"
check "every round fetched (FETCH_OK) and graded (one graded row per draw)" "$PYV" -c 'import json, sys, glob, gzip
ok = True
for f in glob.glob(sys.argv[1] + "/round_*.json"):
    r = json.load(open(f)); t, c = r["tag"], r["ckpt"]
    g = sys.argv[2] + f"/graded/{t}/{c}.jsonl"
    n = sum(1 for _ in open(g))
    raw = sum(1 for _ in gzip.open(sys.argv[3] + f"/{t}/{c}/samples.jsonl.gz", "rt"))
    ok &= n == raw == len(r["pids"]) * r["n"] and f"FETCH_OK {t}/{c}" in open(sys.argv[4]).read()
sys.exit(0 if ok else 1)' "$(ST)" "$MP_DATA/reach_$A" "$MP_DATA/runs_$A/out" "$(RLOG)"
check "the reach queues deleted nothing (DELETE_WEIGHTS=0) and ran at MAX_NUM_SEQS 32" bash -c "for q in '$R'/queues/reach_*/; do grep -q 'delete_weights=0' \$q/queue.log || exit 1; ! grep -q WEIGHTS_DELETED \$q/queue.log || exit 1; done; grep -q '\"max_num_seqs\": 32' '$R/out/Ep3/dpo/job.json' && [ -f '$POD_MODELS/dpo/.verified' ] && [ -f '$POD_MODELS/s2300/.verified' ]"
check "seeds: E dpo 800,400,000, Ep3 s2300 800,430,600, Ep4 s2300 800,440,600" bash -c "grep -q '\"seed\": 800400000' '$R/out/E/dpo/state/attempts.jsonl' && grep -q '\"seed\": 800430600' '$R/out/Ep3/s2300/state/attempts.jsonl' && grep -q '\"seed\": 800440600' '$R/out/Ep4/s2300/state/attempts.jsonl'"
check "C/s2300 (the curated forward problem's solver draws) graded by reach.py; final reading saved" bash -c "[ -s '$MP_DATA/reach_$A/graded/C/s2300.jsonl' ] && [ -s '$MP_DATA/reach_$A/results/final/reach.json' ]"
out=$("$PYV" "$X/pod/math_check.py" "$MP_DATA/runs_$A/out" 2>&1); echo "$out" | head -n 1
check "math_check over A, B, C, T1 and every E round: CHECK_OK" grep -q "^CHECK_OK" <<< "$out"
out=$(GPUS=0 CONT_PIDS=reach_all.pids MAX_MODEL_LEN=2000 bash "$MPS" continue "$A" qXE E dpo,s2300 2>&1); echo "$out" | tail -n 3
check "XE over problems/reach_all.pids: XE dpo and XE s2300 DONE and complete" bash -c "for i in \$(seq 1 240); do [ -f '$R/queues/qXE/state/DONE' ] && break; sleep 0.5; done; grep -q '\"complete\": true' '$R/out/XE/dpo/count.json' && grep -q '\"complete\": true' '$R/out/XE/s2300/count.json'"
check "  ... XE dpo continued the cut draws of E-Ep3 on dpo and Ep4 on dpo (the reverse solver)" "$PYV" -c 'import json, sys
s = json.load(open(sys.argv[1]))
sys.exit(0 if [x["job"] for x in s["sources"]] == ["E/dpo", "Ep1/dpo", "Ep2/dpo", "Ep3/dpo", "Ep4/dpo"] and s["n_cut"] > 0 else 1)' "$R/out/XE/dpo/spec.json"
out=$("$PYV" "$X/reach.py" status --alias "$A" 2>&1)
check "reach.py status lists both directions" bash -c "grep -q '^forward: E/dpo' <<< \"\$1\" && grep -q '^reverse: E/s2300' <<< \"\$1\"" _ "$out"

# ======================================================================================================== scenario 2
say "== scenario 2: the budget rule declines the rounds after E"
setup s2 || exit 1
echo "$(date -u +%FT%TZ) CONTROLLER_DONE (fake)" >> "$CD/controller.log"
reach step > "$WS/pass1.txt" 2>&1
check "pass 1: E started in both directions" bash -c "[ -e '$(ST)/round_forward_E.json' ] && [ -e '$(ST)/round_reverse_E.json' ]"
wait_file "$R/out/E/dpo/state/DONE" 300 > /dev/null; wait_file "$R/out/E/s2300/state/DONE" 300 > /dev/null
for i in $(seq 1 60); do ls "$R"/queues/reach_*/state/DONE > /dev/null 2>&1 && [ "$(ls "$R"/queues/reach_*/state/DONE | wc -l)" = 2 ] && break; sleep 0.5; done
reach step --rate 0.001 > "$WS/pass2.txt" 2>&1
grep -E 'REACH_(DECLINED|FINISHED)' "$WS/pass2.txt" | cut -d'|' -f1 | cut -c1-200
check "pass 2: E fetched and graded, Ep1 declined in both directions (REACH_DECLINED_BUDGET)" bash -c "[ \$(grep -c REACH_DECLINED_BUDGET '$(RLOG)') = 2 ] && grep -q '\"reason\": \"budget\"' '$(ST)/forward_over.json' && grep -q '\"reason\": \"budget\"' '$(ST)/reverse_over.json' && [ -s '$MP_DATA/reach_$A/graded/E/dpo.jsonl' ] && [ ! -e '$R/out/Ep1' ]"
check "  ... the final reading ran with --budget-stop" bash -c "grep -q 'REACH_FINISHED.*with --budget-stop' '$(RLOG)' && grep -q -- '--budget-stop' '$MP_DATA/reach_$A/logs/reach_final.log'"

if [ "$FAILS" = 0 ]; then say "REACH_DRYRUN_OK: $NPASS checks passed"; exit 0; fi
say "REACH_DRYRUN_FAILED: $FAILS of $((NPASS + FAILS)) checks failed"; exit 1
