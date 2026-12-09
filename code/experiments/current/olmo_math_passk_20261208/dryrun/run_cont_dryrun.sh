#!/usr/bin/env bash
# run_cont_dryrun.sh: Amendments 2 and 3 on the pod side, end to end through math_pod.sh, on the dry run's fake pod (no GPU,
# no vLLM, no network; Dan's sample.py unchanged on the fake vLLM, whose tokenizer maps one character to one token).
#
# Steps: 0 fake pod with 5 problems and 3 checkpoints (dpo, s0100, s2300), push; 1 stage A on dpo with 40 % of draws cut
# at the 400-token dry-run cap; 2 `math_pod.sh continue` A dpo on GPU 0 (MAX_MODEL_LEN 2000): every cut draw continued
# from its exact prefix, some finishing (</think> and an answer), some filling the context; rows, count, fetch with md5,
# math_check (continuation checks), Dan's grader and grade_math.py on the continued rows, analyze.py ext-verify;
# 3 a continuation stopped mid-way and resumed (censoring, new seed, every cut draw once); 4 the budget rule declines a
# continuation (DECLINED_BUDGET, rc 7, the queue goes on); 5 refusals: stage D without the controller's d_done marker,
# a source job that is not DONE; 6 weight holds: a queue with DELETE_WEIGHTS=1 keeps a held checkpoint and deletes it
# after the release; 7 a ladder wave tag (L1) runs as an ordinary job on s0100.
# Prints PASS / FAIL per check, CONT_DRYRUN_OK or CONT_DRYRUN_FAILED at the end.
# env: CONT_DRYRUN_WORK (default /scratch/cowifornia/nd-rl/olmo_elicit/math_passk_dev/amend2_work/cont_dryrun; wiped),
#      DRYRUN_PY (a python with numpy), DAN_SRC, GRADE_PY (python with the grader's packages).
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
X=$(dirname "$D")
W=${CONT_DRYRUN_WORK:-/scratch/cowifornia/nd-rl/olmo_elicit/math_passk_dev/amend2_work/cont_dryrun}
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
rows() { "$PYV" -c 'import sys; sys.path.insert(0, sys.argv[2]); import math_lib; print(len(math_lib.read_gz_rows(sys.argv[1])[0]))' "$1" "$X/pod" 2>/dev/null || echo 0; }
wait_rows() { local i; for ((i = 0; i < $3 * 2; i++)); do [ "$(rows "$1")" -ge "$2" ] && return 0; sleep 0.5; done; return 1; }
complete() { grep -q '"complete": true' "$1/count.json" 2>/dev/null && [ -f "$1/state/DONE" ]; }
[ -x "$PYV" ] && "$PYV" -c 'import numpy' || { echo "need a python with numpy: DRYRUN_PY"; exit 2; }
case $W in /scratch/cowifornia/nd-rl/olmo_elicit/math_passk/*) echo "refusing a work folder inside the live MP_DATA"; exit 2 ;; esac
rm -rf "$W"; mkdir -p "$W"
POD=$W/pod/workspace
export POD_ROOT=$POD/mp POD_MODELS=$POD/models POD_DAN=$POD/nd-takehome POD_PY=$PYV
export MP_DATA=$W/serrano PROBLEMS_DIR=$W/problems CKPT_CSV_LOCAL=$W/checkpoints_fake.csv
export PATH="$D/bin:$PATH" LPY=python3
BASE_ENV="MP_DRYRUN=1 PYTHONPATH=$D/stubs HF_HOME=$POD/.hf FAKE_PROBLEMS=$POD/mp/problems/problems.jsonl PATH=$D/bin:$(dirname "$PYV"):/usr/local/bin:/usr/bin:/bin"
export POD_ENV="$BASE_ENV FAKE_STEP_S=0.02"
export MAX_TOKENS=400 HB_SECONDS=1 PROGRESS_SECONDS=2 METRICS_SECONDS=1 QUEUE_POLL=1 GPU_FREE_MIB= VERIFY_SHA=1 MAX_MODEL_LEN=2000
R=$POD_ROOT
NOW=$(date -u +%FT%TZ)

# ---- 0. the fake pod, as math_setup.sh would leave it
say "== 0. fake pod in $POD"
mkdir -p "$R/meta" "$POD_MODELS/tok" "$POD_DAN/olmo32" "$PROBLEMS_DIR" "$MP_DATA/controller_$A/steps"
for f in sample.py grade.py oi_math_utils.py; do git -C "$DAN_SRC" show "8e744a89:olmo32/$f" > "$POD_DAN/olmo32/$f"; done
echo "GPU_OK 2" > "$R/meta/gpu_status"; date -u +%FT%TZ > "$R/meta/setup.done"; echo '{}' > "$POD_MODELS/tok/tokenizer.json"
"$PYV" -c 'import json, sys; rs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rs = [r for r in rs if r["answer_type"] == "integer"][:5]
open(sys.argv[2], "w").write("".join(json.dumps(r) + "\n" for r in rs))' "$X/problems/problems.jsonl" "$PROBLEMS_DIR/problems.jsonl"
"$PYV" -c 'import json, sys; [print(json.loads(l)["pid"]) for l in open(sys.argv[1])]' "$PROBLEMS_DIR/problems.jsonl" > "$PROBLEMS_DIR/all.pids"
cp "$PROBLEMS_DIR/all.pids" "$PROBLEMS_DIR/curated.pids"; cp "$PROBLEMS_DIR/all.pids" "$PROBLEMS_DIR/candidates.pids"
TB=$("$PYV" -c 'import sys; sys.path.insert(0, sys.argv[1]); import fakehub; print(fakehub.total_bytes())' "$D/stubs")
{ echo "name,code,repo,revision,step,commit,n_shards,weight_bytes,weights_digest"
  echo "dpo,0,fake/Olmo-dpo,main,0,$(echo -n dpo | sha1sum | cut -c1-40),14,$TB,fake"
  echo "s0100,1,fake/Olmo-rl,step_0100,100,$(echo -n s0100 | sha1sum | cut -c1-40),14,$TB,fake"
  echo "s2300,6,fake/Olmo-rl,step_2300,2300,$(echo -n s2300 | sha1sum | cut -c1-40),14,$TB,fake"; } > "$CKPT_CSV_LOCAL"
out=$(bash "$MPS" push "$A" 2>&1)
check "push: md5 equal, math_cont.py and math_cont.sh staged" bash -c "grep -q 'push md5 ok' <<< \"\$1\" && [ -f '$R/pod/math_cont.py' ] && [ -f '$R/pod/math_cont.sh' ]" _ "$out"

# ---- 1. stage A on dpo with many cut draws
say "== 1. A dpo, 5 problems x 8 draws, 40 % cut at the 400-token cap"
GPUS=0 POD_ENV="$POD_ENV FAKE_P_CUT=0.4" bash "$MPS" start "$A" A dpo problems/all.pids 8 > /dev/null 2>&1
check "A/dpo DONE and complete" bash -c "for i in \$(seq 1 240); do grep -q '\"complete\": true' '$R/out/A/dpo/count.json' 2>/dev/null && exit 0; sleep 0.5; done; exit 1"
ncut=$("$PYV" -c 'import sys; sys.path.insert(0, sys.argv[2]); import math_lib
print(sum(r["finish"] == "length" for r in math_lib.read_gz_rows(sys.argv[1])[0]))' "$R/out/A/dpo/samples.jsonl.gz" "$X/pod")
say "A/dpo: $ncut of 40 draws cut at the cap"
check "some draws cut, not all" bash -c "[ $ncut -ge 5 ] && [ $ncut -lt 40 ]"

# ---- 2. continue them
say "== 2. continue every cut draw of A on dpo (queue qX0 on GPU 0)"
out=$(GPUS=0 POD_CREATED=$NOW POD_ENV="$POD_ENV FAKE_P_CUT=0.3" bash "$MPS" continue "$A" qX0 A dpo 2>&1); echo "$out" | tail -n 2
check "continue: queue started with the line 'XA dpo problems/all.pids 0'" bash -c "grep -q 'XA dpo problems/all.pids 0' <<< \"\$1\" && grep -q 'started queue qX0' <<< \"\$1\"" _ "$out"
check "the queue got MAX_NUM_SEQS=16 BUDGET_LIMIT=390 PRICE=10.58 POD_CREATED" bash -c "grep -q 'MAX_NUM_SEQS=16' <<< \"\$1\" && grep -q 'BUDGET_LIMIT=390' <<< \"\$1\" && grep -q 'POD_CREATED=$NOW' <<< \"\$1\"" _ "$out"
check "qX0 DONE" wait_file "$R/queues/qX0/state/DONE" 240
O=$R/out/XA/dpo
check "XA/dpo DONE and complete: every cut draw continued once" bash -c "grep -q '\"complete\": true' '$O/count.json' && grep -q '\"expected\": $ncut' '$O/count.json' && grep -q '\"present\": $ncut' '$O/count.json'"
check "the job ran math_cont.sh: BUDGET_OK, JOB_START with cut_draws=$ncut, max_model_len=2000" bash -c "grep -q BUDGET_OK '$O/logs/job.log' && grep -q 'cut_draws=$ncut .*max_model_len=2000' '$O/logs/job.log'"
"$PYV" - "$O/samples.jsonl.gz" "$R/out/A/dpo/samples.jsonl.gz" > "$W/xa_check.txt" 2>&1 << 'PYEOF'
import base64, gzip, json, sys
import numpy as np
x = [json.loads(l) for l in gzip.open(sys.argv[1], "rt")]
src = {(r["pid"], r["chunk"]): r for r in (json.loads(l) for l in gzip.open(sys.argv[2], "rt"))}
fins = {}
for r in x:
    s = src[(r["pid"], r["chunk"])]
    new = np.frombuffer(base64.b64decode(r["ids_cont"]), dtype=np.int32).tolist()
    assert s["finish"] == "length" and r["n_prev"] == s["n_tok"] == 400, r["pid"]
    assert r["text"] == s["text"] + "".join(map(chr, new)) and r["text_prev_ok"]
    assert r["n_tok"] == 400 + len(new) and r["n_ctx"] == r["n_prompt"] + r["n_tok"] <= 1992
    assert r["src_job"] == "A_dpo" and r["job"] == "XA_dpo" and r["i"] == 0
    fins[r["finish"]] = fins.get(r["finish"], 0) + 1
    if r["finish"] == "length":
        assert r["n_ctx"] == 1992, r["n_ctx"]
    else:
        assert "</think>" in r["text"][400:] and "boxed" in r["text"]
print("ROWS_OK", json.dumps(fins))
PYEOF
say "$(cat "$W/xa_check.txt" | tail -n 1)"
check "rows: stored text + new tokens, n_prev 400, prompt + total within 2000 - 8; some stop, some fill the context" bash -c "grep -q 'ROWS_OK.*\"stop\".*\"length\"\\|ROWS_OK.*\"length\".*\"stop\"' '$W/xa_check.txt'"
check "the engine was built with max_model_len 2000 and 16 sequences (metrics engine_ready)" bash -c "head -n 1 '$O/logs/metrics_a0.jsonl' | grep -q '\"max_model_len\": 2000' && head -n 1 '$O/logs/metrics_a0.jsonl' | grep -q '\"max_num_seqs\": 16'"
check "seed of XA dpo attempt 0 = 800,910,000" grep -q '"seed": 800910000' "$O/state/attempts.jsonl"
out=$(bash "$MPS" fetch "$A" XA/dpo 2>&1); echo "$out" | grep -E '^FETCH' | cut -c1-160
check "fetch XA/dpo: FETCH_OK" grep -q "^FETCH_OK XA/dpo" <<< "$out"
bash "$MPS" fetch "$A" A/dpo > /dev/null 2>&1
out=$("$PYV" "$X/pod/math_check.py" "$MP_DATA/runs_$A/out" 2>&1); echo "$out" | head -n 1
check "math_check over A and XA: CHECK_OK, continuation_problems=0" grep -q "^CHECK_OK.*continuation_problems=0" <<< "$out"
mkdir -p "$W/graded"
OLMO32_DIR=$POD_DAN/olmo32 "$GRADE_PY" "$X/grade_math.py" "$MP_DATA/runs_$A/out/XA/dpo/samples.jsonl.gz" --out "$W/graded/XA_dpo.jsonl" \
  --problems "$PROBLEMS_DIR/problems.jsonl" > "$W/grade.txt" 2>&1
check "grade_math.py grades the continued rows (one graded row each)" bash -c "[ \$(wc -l < '$W/graded/XA_dpo.jsonl') = $ncut ]"
if grep -q '"ext-verify"' "$X/analyze.py"; then
  "$GRADE_PY" "$X/analyze.py" ext-verify --stored "$MP_DATA/runs_$A/out/A/dpo/samples.jsonl.gz" \
    --continued "$MP_DATA/runs_$A/out/XA/dpo/samples.jsonl.gz" --problems "$PROBLEMS_DIR/problems.jsonl" --out "$W/ext" > "$W/ext.txt" 2>&1
  check "analyze.py ext-verify accepts every continuation ($ncut of $ncut)" grep -q "$ncut of $ncut draws cut at the cap continued" "$W/ext.txt"
fi

# ---- 3. a continuation stopped mid-way and resumed
say "== 3. XA s2300: stop after >= 4 continued draws, resume (censoring window 3 s)"
GPUS=1 POD_ENV="$POD_ENV FAKE_P_CUT=0.5" bash "$MPS" start "$A" A s2300 problems/all.pids 8 > /dev/null 2>&1
check "A/s2300 DONE and complete" bash -c "for i in \$(seq 1 240); do grep -q '\"complete\": true' '$R/out/A/s2300/count.json' 2>/dev/null && exit 0; sleep 0.5; done; exit 1"
GPUS=1 POD_CREATED=$NOW MAX_NUM_SEQS=2 CENSOR_TAU_S=3 POD_ENV="$POD_ENV FAKE_STEP_S=0.15" bash "$MPS" continue "$A" qX1 A s2300 > /dev/null 2>&1
S=$R/out/XA/s2300/samples.jsonl.gz
check "XA/s2300 reached 4 rows" wait_rows "$S" 4 240
bash "$MPS" stop "$A" qX1 > /dev/null 2>&1
check "XA/s2300 FAILED rc=143 stopped, queue STOPPED" bash -c "for i in \$(seq 1 60); do grep -q 'rc=143' '$R/out/XA/s2300/state/FAILED' 2>/dev/null && [ -f '$R/queues/qX1/state/STOPPED' ] && exit 0; sleep 0.5; done; exit 1"
GPUS=1 POD_CREATED=$NOW MAX_NUM_SEQS=2 CENSOR_TAU_S=3 POD_ENV="$POD_ENV FAKE_STEP_S=0.02" bash "$MPS" continue "$A" qX1 A s2300 > /dev/null 2>&1
check "resumed: qX1 DONE, XA/s2300 complete" bash -c "for i in \$(seq 1 480); do [ -f '$R/queues/qX1/state/DONE' ] && grep -q '\"complete\": true' '$R/out/XA/s2300/count.json' 2>/dev/null && exit 0; sleep 0.5; done; exit 1"
check "attempt 1 censored attempt 0 (state/censor_a0.json) and ran with a new seed" bash -c "[ -f '$R/out/XA/s2300/state/censor_a0.json' ] && [ \$(wc -l < '$R/out/XA/s2300/state/attempts.jsonl') = 2 ] && grep -q '\"seed\": 800910601' '$R/out/XA/s2300/state/attempts.jsonl'"
say "censor: $(cut -c1-200 "$R/out/XA/s2300/state/censor_a0.json" | tr -d '\n' | cut -c1-200)"

# ---- 4. the budget rule declines a continuation; the queue goes on
say "== 4. budget rule"
GPUS=0 POD_ENV="$POD_ENV FAKE_STEP_S=0.002" bash "$MPS" start "$A" B dpo problems/all.pids 2 > /dev/null 2>&1
wait_file "$R/out/B/dpo/state/DONE" 120 > /dev/null
GPUS=0 POD_CREATED=$NOW BUDGET_LIMIT=0.01 bash "$MPS" continue "$A" qX2 B dpo > /dev/null 2>&1
check "XB/dpo DECLINED (rc 7, DECLINED_BUDGET), qX2 ended DONE without a retry" bash -c "for i in \$(seq 1 120); do [ -f '$R/queues/qX2/state/DONE' ] && break; sleep 0.5; done; [ -f '$R/out/XB/dpo/state/DECLINED' ] && grep -q DECLINED_BUDGET '$R/out/XB/dpo/logs/job.log' && grep -q 'JOB_END line 1: XB dpo rc=7' '$R/queues/qX2/queue.log' && ! grep -q RETRY '$R/queues/qX2/queue.log'"
out=$(bash "$MPS" status "$A" XB 2>&1)
check "status shows XB/dpo DECLINED" grep -q "XB/dpo state=DECLINED" <<< "$out"

# ---- 5. refusals
say "== 5. refusals"
out=$(GPUS=0 POD_CREATED=$NOW bash "$MPS" continue "$A" qX3 D dpo 2>&1)
check "continue D without the controller's d_done marker: refused, nothing started" bash -c "grep -q 'stage D is not finished' <<< \"\$1\" && [ ! -e '$R/queues/qX3' ]" _ "$out"
out=$(GPUS=0 bash "$MPS" continue "$A" qX3 A dpo 2>&1)
check "continue without POD_CREATED (no controller settings): refused" grep -q "POD_CREATED=<UTC creation time" <<< "$out"
rm "$R/out/A/s2300/state/DONE"
out=$(GPUS=0 POD_CREATED=$NOW bash "$MPS" continue "$A" qX3 A s2300 2>&1)
check "continue A s2300 whose source is not DONE: refused" grep -q "source jobs not DONE and complete: A/s2300" <<< "$out"
echo "$(date -u +%FT%TZ) rc=0 restored" > "$R/out/A/s2300/state/DONE"

# ---- 6. holds
say "== 6. weight holds"
out=$(bash "$MPS" hold "$A" add s2300 2>&1)
check "hold add s2300" grep -q "HOLD s2300" <<< "$out"
printf 'T1 s2300 problems/all.pids 1\nT1 dpo problems/all.pids 1\n' > "$W/q_h.txt"
GPUS=0 DELETE_WEIGHTS=1 KEEP_WEIGHTS=dpo bash "$MPS" queue "$A" q_h "$W/q_h.txt" > /dev/null 2>&1
check "a DELETE_WEIGHTS queue keeps the held s2300 after its job (WEIGHTS_KEPT s2300: needed by hold)" bash -c "wait() { for i in \$(seq 1 120); do [ -f '$R/queues/q_h/state/DONE' ] && return 0; sleep 0.5; done; return 1; }; wait && grep -q 'WEIGHTS_KEPT s2300: needed by hold' '$R/queues/q_h/queue.log' && [ -f '$POD_MODELS/s2300/.verified' ]"
out=$(bash "$MPS" hold "$A" release s2300 2>&1)
check "hold release s2300" grep -q "^HOLD *$" <<< "$(tail -n 1 <<< "$out")"
printf 'T2 dpo problems/all.pids 1\n' > "$W/q_h2.txt"
GPUS=0 DELETE_WEIGHTS=1 KEEP_WEIGHTS=dpo bash "$MPS" queue "$A" q_h2 "$W/q_h2.txt" > /dev/null 2>&1
check "after the release the next cleanup deletes s2300" bash -c "for i in \$(seq 1 120); do [ -f '$R/queues/q_h2/state/DONE' ] && break; sleep 0.5; done; grep -q 'WEIGHTS_DELETED s2300' '$R/queues/q_h2/queue.log' && [ ! -e '$POD_MODELS/s2300' ]"

# ---- 7. a ladder wave tag
say "== 7. ladder wave L1 on s0100 (an ordinary sampling job; seed and chunk ids of code 610)"
printf 's0100\n' > /dev/null
head -n 2 "$PROBLEMS_DIR/all.pids" > "$PROBLEMS_DIR/l1_s0100.pids"
GPUS=0 bash "$MPS" start "$A" L1 s0100 problems/l1_s0100.pids 4 > /dev/null 2>&1
check "L1/s0100 DONE, chunks 6,100,000-6,100,003, seed 806,100,100" bash -c "for i in \$(seq 1 240); do grep -q '\"complete\": true' '$R/out/L1/s0100/count.json' 2>/dev/null && break; sleep 0.5; done; grep -q '\"seed\": 806100100' '$R/out/L1/s0100/state/attempts.jsonl' && grep -q '\"chunk0\": 6100000' '$R/out/L1/s0100/spec.json'"
bash "$MPS" fetch "$A" all > /dev/null 2>&1
out=$("$PYV" "$X/pod/math_check.py" "$MP_DATA/runs_$A/out" 2>&1); echo "$out" | head -n 1
check "math_check over everything (A, B, T, L1, XA dpo, XA s2300 resumed, XB declined): CHECK_OK" grep -q "^CHECK_OK" <<< "$out"

if [ "$FAILS" = 0 ]; then say "CONT_DRYRUN_OK: $NPASS checks passed"; exit 0; fi
say "CONT_DRYRUN_FAILED: $FAILS of $((NPASS + FAILS)) checks failed"; exit 1
