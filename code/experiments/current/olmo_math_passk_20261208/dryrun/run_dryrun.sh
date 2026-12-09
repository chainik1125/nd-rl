#!/usr/bin/env bash
# run_dryrun.sh: the pod driver end to end on serrano with no GPU, no vLLM and no network.
#
# The "pod" is a local folder ($W/pod/workspace); pod/math_pod.sh reaches it through fake ssh and rsync (bin/); the
# checkpoints are fake 14-shard folders written by a fake `hf` (bin/hf) and verified against a fake hub
# (stubs/huggingface_hub: commit, shard count, bytes and per-shard sha256). Dan's olmo32/sample.py runs UNCHANGED (taken
# from the pinned commit 8e744a89, sha256-checked) on a fake vLLM / transformers / torch (stubs/), so every record has
# sample.py's real schema and the resume logic is his. Toy case: 5 problems, 2 checkpoints (dpo, s2300), 400-token cap.
#
# Steps: 1 push (md5); 2 a two-job queue with prefetch and weight deletion; 3 a job stopped mid-way and resumed;
# 3b a job whose sampler is SIGKILLed (cut gzip) and retried by the queue; 4 two queues on two GPU lanes at once, with
# the lane lock, the job lock, a stall and an overrun that are reported and not killed, and weights kept while the other
# lane still needs them; 5 fetch with md5; 6 identity / seed-collision checks and the same-seed control; 7 Dan's grader
# on the fetched rows. Prints PASS / FAIL per check and DRYRUN_OK or DRYRUN_FAILED <n> at the end.
# env: DRYRUN_WORK (default /scratch/cowifornia/nd-rl/olmo_elicit/math_passk_dev/dryrun_work, outside the repository;
#      wiped at the start), DRYRUN_PY (a python with numpy), DAN_SRC (local clone of nd-takehome),
#      GRADE_PY (python with sympy + antlr4 4.11 for Dan's grade.py).
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
X=$(dirname "$D")
W=${DRYRUN_WORK:-/scratch/cowifornia/nd-rl/olmo_elicit/math_passk_dev/dryrun_work}
PYV=${DRYRUN_PY:-/scratch/cowifornia/nd-rl/worktrees/two-authors/code/.venv/bin/python}
DAN_SRC=${DAN_SRC:-/scratch/cowifornia/nd-rl/olmo_elicit/ext/nd-takehome}
GRADE_PY=${GRADE_PY:-/scratch/cowifornia/nd-rl/olmo_elicit/venv_grade/bin/python}
A=rp-dryrun
MPS=$X/pod/math_pod.sh
FAILS=0
NPASS=0
say() { echo "$(date -u +%T) $*"; }
pass() { say "PASS $*"; NPASS=$((NPASS + 1)); }
fail() { say "FAIL $*"; FAILS=$((FAILS + 1)); }
check() { local what=$1; shift; if "$@" > /dev/null 2>&1; then pass "$what"; else fail "$what"; fi; }
wait_file() {  # wait_file <path> <seconds>
  local i
  for ((i = 0; i < $2 * 2; i++)); do [ -e "$1" ] && return 0; sleep 0.5; done
  return 1
}
rows() { "$PYV" -c 'import sys; sys.path.insert(0, sys.argv[2]); import math_lib; print(len(math_lib.read_gz_rows(sys.argv[1])[0]))' "$1" "$X/pod"; }
wait_rows() {  # wait_rows <samples file> <n> <seconds>
  local i
  for ((i = 0; i < $3 * 2; i++)); do [ "$(rows "$1" 2>/dev/null || echo 0)" -ge "$2" ] && return 0; sleep 0.5; done
  return 1
}
complete() { grep -q '"complete": true' "$1/count.json"; }

[ -x "$PYV" ] && "$PYV" -c 'import numpy' || { echo "need a python with numpy: DRYRUN_PY"; exit 2; }
rm -rf "$W"
mkdir -p "$W"
POD=$W/pod/workspace
export POD_ROOT=$POD/mp POD_MODELS=$POD/models POD_DAN=$POD/nd-takehome POD_PY=$PYV
export MP_DATA=$W/serrano PROBLEMS_DIR=$W/problems CKPT_CSV_LOCAL=$W/checkpoints_fake.csv
export PATH="$D/bin:$PATH" LPY=python3
BASE_ENV="MP_DRYRUN=1 PYTHONPATH=$D/stubs HF_HOME=$POD/.hf FAKE_PROBLEMS=$POD/mp/problems/problems.jsonl PATH=$D/bin:$(dirname "$PYV"):/usr/local/bin:/usr/bin:/bin"
export POD_ENV=$BASE_ENV
export MAX_TOKENS=400 HB_SECONDS=1 PROGRESS_SECONDS=2 METRICS_SECONDS=1 QUEUE_POLL=1 GPU_FREE_MIB= VERIFY_SHA=1
R=$POD_ROOT

# ---- 0. the fake pod, as math_setup.sh would leave it
say "== 0. fake pod in $POD"
mkdir -p "$R/meta" "$POD_MODELS/tok" "$POD_DAN/olmo32" "$PROBLEMS_DIR"
for f in sample.py grade.py oi_math_utils.py; do git -C "$DAN_SRC" show "8e744a89:olmo32/$f" > "$POD_DAN/olmo32/$f"; done
check "Dan's olmo32 files at 8e744a89 have the pinned sha256" bash -c "cd '$POD_DAN' && sha256sum -c --quiet" << 'SUMS'
a4c517ebc35f5d85dcd145f0be97857d268fbd854b15432ba52982442cf0b81f  olmo32/sample.py
7515f1819b43d0a74c808f425275666a0f09d9594dd785d0de1db9f8288e378a  olmo32/grade.py
757ea66e5367d76656aa93b8a7365bd47084f4517eed144bf258fc3ea73d7f09  olmo32/oi_math_utils.py
SUMS
echo "GPU_OK 3" > "$R/meta/gpu_status"
date -u +%FT%TZ > "$R/meta/setup.done"
echo '{}' > "$POD_MODELS/tok/tokenizer.json"
if [ -s "$X/problems/problems.jsonl" ]; then head -n 5 "$X/problems/problems.jsonl" > "$PROBLEMS_DIR/problems.jsonl"
else for i in 1 2 3 4 5; do echo "{\"pid\": \"toy_$i\", \"problem\": \"What is $i + $i?\", \"answer\": \"$((2 * i))\"}"; done > "$PROBLEMS_DIR/problems.jsonl"; fi
python3 -c 'import json, sys; [print(json.loads(l)["pid"]) for l in open(sys.argv[1])]' "$PROBLEMS_DIR/problems.jsonl" > "$PROBLEMS_DIR/toy.pids"
head -n 3 "$PROBLEMS_DIR/toy.pids" > "$PROBLEMS_DIR/half1.pids"
tail -n 2 "$PROBLEMS_DIR/toy.pids" > "$PROBLEMS_DIR/half2.pids"
TB=$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import fakehub; print(fakehub.total_bytes())' "$D/stubs")
{ echo "name,code,repo,revision,step,commit,n_shards,weight_bytes,weights_digest"
  echo "dpo,0,fake/Olmo-dpo,main,0,$(echo -n dpo | sha1sum | cut -c1-40),14,$TB,fake"
  echo "s2300,6,fake/Olmo-rl,step_2300,2300,$(echo -n s2300 | sha1sum | cut -c1-40),14,$TB,fake"; } > "$CKPT_CSV_LOCAL"
say "toy problems: $(tr '\n' ' ' < "$PROBLEMS_DIR/toy.pids")"

# ---- 1. push
say "== 1. push"
out=$(bash "$MPS" push "$A" 2>&1); echo "$out" | tail -n 2
check "push: md5 equal on both sides" grep -q "push md5 ok" <<< "$out"

# ---- 2. queue: A s2300 then A dpo, prefetch of dpo while A s2300 samples, s2300 deleted after its job
say "== 2. queue q_a (prefetch, delete weights, keep dpo)"
printf 'A s2300 problems/toy.pids 4\nA dpo problems/toy.pids 4\n' > "$W/q_a.txt"
GPUS=0 DELETE_WEIGHTS=1 KEEP_WEIGHTS=dpo MAX_NUM_SEQS=4 POD_ENV="$BASE_ENV FAKE_STEP_S=0.05 FAKE_DL_S=2" \
  bash "$MPS" queue "$A" q_a "$W/q_a.txt" | tail -n 1
check "q_a ended DONE" wait_file "$R/queues/q_a/state/DONE" 180
for ck in s2300 dpo; do check "A/$ck DONE with every draw (20/20)" complete "$R/out/A/$ck"; done
check "dpo prefetched while A/s2300 sampled" grep -q "PREFETCH_START dpo" "$R/queues/q_a/queue.log"
check "prefetched dpo verified (sha256 of 14 shards)" grep -q '"sha256_checked": true, "sha256_bad": \[\], "ok": true' "$R/queues/q_a/prefetch_dpo.log"
check "A/dpo did not download again" grep -q "verified before" "$R/out/A/dpo/logs/download.log"
check "s2300 deleted once no pending line needed it" grep -q "WEIGHTS_DELETED s2300" "$R/queues/q_a/queue.log"
check "dpo kept (KEEP_WEIGHTS)" test -f "$POD_MODELS/dpo/.verified"
check "the prefetch claimed its disk room first (disk-claim)" grep -q 'PREFETCH_START dpo.*"why": "claimed"' "$R/queues/q_a/queue.log"
check "state/prefetch.pg removed once the prefetch ended" bash -c "for i in \$(seq 1 40); do [ ! -e '$R/queues/q_a/state/prefetch.pg' ] && exit 0; sleep 0.5; done; exit 1"

# ---- 3. stop mid-way, resume: the draws admitted in the last CENSOR_TAU_S before the stop are
# quarantined (a stop keeps short ones, cuts long ones), the rest is kept unchanged; only the missing
# draws are sampled, with a new seed
say "== 3. B dpo: stop after >= 10 of 40 draws, then resume (censoring window 5 s)"
GPUS=0 MAX_NUM_SEQS=2 POD_ENV="$BASE_ENV FAKE_STEP_S=0.1" bash "$MPS" start "$A" B dpo problems/toy.pids 8 | tail -n 1
S=$R/out/B/dpo/samples.jsonl.gz
check "B/dpo reached 10 rows" wait_rows "$S" 10 120
bash "$MPS" stop "$A" B_dpo | tail -n 2
check "B/dpo marked FAILED rc=143 stopped" grep -q "rc=143 stopped" "$R/out/B/dpo/state/FAILED"
check "queue B_dpo ended STOPPED" test -f "$R/queues/B_dpo/state/STOPPED"
out=$(bash "$MPS" fetch "$A" B 2>&1); echo "$out" | head -n 1
check "fetch of a stopped (FAILED) job says FETCH_INCOMPLETE, not FETCH_OK" grep -q "^FETCH_INCOMPLETE B: .*B/dpo:FAILED" <<< "$out"
n_stop=$(rows "$S")
"$PYV" -c 'import json, sys; sys.path.insert(0, sys.argv[3]); import math_lib
json.dump({r["pid"] + "|" + str(r["chunk"]): r["ids"] for r in math_lib.read_gz_rows(sys.argv[1])[0]}, open(sys.argv[2], "w"))' "$S" "$W/b_before.json" "$X/pod"
say "rows at the stop: $n_stop of 40"
GPUS=0 MAX_NUM_SEQS=8 CENSOR_TAU_S=5 POD_ENV="$BASE_ENV FAKE_STEP_S=0.02" bash "$MPS" start "$A" B dpo problems/toy.pids 8 | tail -n 1
check "B/dpo DONE after the resume" wait_file "$R/out/B/dpo/state/DONE" 120
check "B/dpo complete: 40/40, no duplicate" complete "$R/out/B/dpo"
rb=$("$PYV" -c 'import json, sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])["rows_before"])' "$R/out/B/dpo/state/attempts.jsonl")
check "attempt 1 resumed from the $rb rows present (sample.py: $((40 - rb)) requests, $rb chunks already done)" \
  grep -q "$((40 - rb)) requests to run ($rb chunks already done)" "$R/out/B/dpo/logs/sampler_a1.log"
check "two attempts, seeds 800200000 and 800200001" bash -c "grep -c . '$R/out/B/dpo/state/attempts.jsonl' | grep -qx 2 && grep -q '\"seed\": 800200000' '$R/out/B/dpo/state/attempts.jsonl' && grep -q '\"seed\": 800200001' '$R/out/B/dpo/state/attempts.jsonl'"
cen=$R/out/B/dpo/state/censor_a0.json
check "attempt 0 censored: kept + quarantined = finished" "$PYV" -c 'import json, sys; c = json.load(open(sys.argv[1]))
sys.exit(0 if c["kept"] + c["quarantined"] == c["finished"] and c["submitted"] == 40 else 1)' "$cen"
say "censoring of attempt 0: $("$PYV" -c 'import json, sys; c = json.load(open(sys.argv[1])); print({k: c[k] for k in ("submitted", "finished", "kept", "quarantined", "tau_s")})' "$cen")"
check "kept rows unchanged after the resume; quarantined slots redrawn with new responses" "$PYV" -c 'import json, sys; sys.path.insert(0, sys.argv[3]); import math_lib
b = json.load(open(sys.argv[2])); q = set(json.load(open(sys.argv[4]))["quarantined_rids"])
a = {r["pid"] + "|" + str(r["chunk"]): r["ids"] for r in math_lib.read_gz_rows(sys.argv[1])[0]}
kept = [k for k in b if k not in q]
sys.exit(0 if kept and all(a.get(k) == b[k] for k in kept) and all(a.get(k) not in (None, b[k]) for k in q if k in b) else 1)' "$S" "$W/b_before.json" "$X/pod" "$cen"
check "quarantined rows set aside, not deleted" bash -c "[ \$(python3 -c 'import gzip, sys; print(sum(1 for _ in gzip.open(sys.argv[1], \"rt\")))' '$R/out/B/dpo/quarantine_a0.jsonl.gz' 2>/dev/null || echo 0) -eq \$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[\"quarantined\"])' '$cen') ]"

# ---- 3b. a crash (SIGKILL of the sampler group: no gzip trailer) -> the queue retries, the file is repaired
say "== 3b. T1 dpo: SIGKILL the sampler mid-way; the queue retries once"
# CENSOR_TAU_S=0 here keeps every finished draw, so that the repair of the cut gzip is exercised (B covers censoring)
GPUS=0 MAX_NUM_SEQS=2 RETRIES=1 CENSOR_TAU_S=0 POD_ENV="$BASE_ENV FAKE_STEP_S=0.1" bash "$MPS" start "$A" T1 dpo problems/toy.pids 8 | tail -n 1
check "T1/dpo reached 6 rows" wait_rows "$R/out/T1/dpo/samples.jsonl.gz" 6 120
pg=$(cat "$R/out/T1/dpo/state/jobpg" 2>/dev/null)
[ -n "$pg" ] && kill -KILL -- "-$pg"
check "T1/dpo DONE after the automatic retry" wait_file "$R/out/T1/dpo/state/DONE" 120
check "T1/dpo complete: 40/40" complete "$R/out/T1/dpo"
check "the queue retried after rc=137" grep -q "RETRY line 1: T1 dpo after rc=137" "$R/queues/T1_dpo/queue.log"
if grep -q SAMPLES_REPAIRED "$R/out/T1/dpo/logs/job.log"; then pass "the cut gzip was repaired before the resume"
else say "note: the kill fell between two writes (no cut gzip this time; repair is covered by the tests)"; fi

# ---- 4. two lanes at once
say "== 4. q_c on gpu 0 and q_d on gpu 1 at the same time"
printf 'C s2300 problems/toy.pids 16\nC dpo problems/toy.pids 16\n' > "$W/q_c.txt"
printf 'D1p1 dpo problems/half1.pids 8\nD1p2 dpo problems/half2.pids 8\n' > "$W/q_d.txt"
GPUS=0 DELETE_WEIGHTS=1 KEEP_WEIGHTS= MAX_NUM_SEQS=8 POD_ENV="$BASE_ENV FAKE_STEP_S=0.1" \
  bash "$MPS" queue "$A" q_c "$W/q_c.txt" | tail -n 1
GPUS=1 DELETE_WEIGHTS=1 KEEP_WEIGHTS= MAX_NUM_SEQS=4 STALL_S=3 OVERRUN_S=2 \
  POD_ENV="$BASE_ENV FAKE_STEP_S=0.05 FAKE_PAUSE_AFTER=6 FAKE_PAUSE_S=8" bash "$MPS" queue "$A" q_d "$W/q_d.txt" | tail -n 1
bash "$MPS" watch "$A" --every 2 --hours 1 > "$W/watch.log" 2>&1 &
WP=$!
out=$(bash "$MPS" tune "$A" q_c MAX_NUM_SEQS=6 2>&1)
check "tune: MAX_NUM_SEQS=6 for q_c's next job" grep -q "TUNED q_c: MAX_NUM_SEQS=6" <<< "$out"
printf 'T2 dpo problems/toy.pids 1\n' > "$W/q_x.txt"
out=$(GPUS=0 bash "$MPS" queue "$A" q_x "$W/q_x.txt" 2>&1)
check "a second queue on gpu 0 is refused (LANE_BUSY)" grep -q "LANE_BUSY" <<< "$out"
wait_file "$R/out/C/s2300/state/RUNNING" 30
out=$(GPUS=2 bash "$MPS" start "$A" C s2300 problems/toy.pids 16 2>&1)
check "the same job started from a third lane is refused (JOB_LOCKED)" wait_file "$R/queues/C_s2300/state/DONE" 30
check "  ... and its log says JOB_LOCKED" grep -q "JOB_LOCKED" "$R/queues/C_s2300/jobs.log"
check "q_c ended DONE" wait_file "$R/queues/q_c/state/DONE" 300
check "q_d ended DONE" wait_file "$R/queues/q_d/state/DONE" 300
for j in C/s2300 C/dpo D1p1/dpo D1p2/dpo; do check "$j DONE and complete" complete "$R/out/$j"; done
check "D1p1: a STALL was reported" grep -q "STALL (report only" "$R/out/D1p1/dpo/logs/job.log"
check "D1p1: an OVERRUN was reported" grep -q "OVERRUN (report only" "$R/out/D1p1/dpo/logs/job.log"
check "D1p1: ... and the job finished DONE (nothing killed it)" test -f "$R/out/D1p1/dpo/state/DONE"
check "lane 0 sampler: CUDA_VISIBLE_DEVICES=0, VLLM_PORT=29500, cache lane0" grep -q "cuda=0 port=29500 cache=$R/cache/lane0/vllm" "$R/out/C/dpo/logs/sampler_a0.log"
check "lane 1 sampler: CUDA_VISIBLE_DEVICES=1, VLLM_PORT=29600, cache lane1" grep -q "cuda=1 port=29600 cache=$R/cache/lane1/vllm" "$R/out/D1p1/dpo/logs/sampler_a0.log"
check "tune applied to C/dpo (6) and not to the running C/s2300 (8)" bash -c "grep -q '\"max_num_seqs\": 6' '$R/out/C/dpo/job.json' && grep -q '\"max_num_seqs\": 8' '$R/out/C/s2300/job.json'"
check "q_d kept dpo while q_c still needed it" grep -q "WEIGHTS_KEPT dpo: needed by q_c:2" "$R/queues/q_d/queue.log"
check "q_d never deleted dpo" bash -c "! grep -q 'WEIGHTS_DELETED dpo' '$R/queues/q_d/queue.log'"
check "q_c deleted s2300 and, at its end, dpo" bash -c "grep -q 'WEIGHTS_DELETED s2300' '$R/queues/q_c/queue.log' && grep -q 'WEIGHTS_DELETED dpo' '$R/queues/q_c/queue.log'"
wait "$WP"
check "watch reported the stall" grep -q "STALL D1p1/dpo" "$W/watch.log"
check "watch reported the jobs DONE and ended when nothing ran" bash -c "grep -q 'DONE C/dpo' '$W/watch.log' && grep -q WATCH_END '$W/watch.log'"

# ---- 4b. stage F at Ai2's evaluation settings through the checked copy; eval settings refused elsewhere
say "== 4b. F dpo at T 0.6 / top_p 0.95; E dpo with SAMPLING=eval must be refused"
GPUS=0 MAX_NUM_SEQS=4 POD_ENV="$BASE_ENV FAKE_STEP_S=0.02" bash "$MPS" start "$A" F dpo problems/toy.pids 4 | tail -n 1
check "F/dpo DONE" wait_file "$R/out/F/dpo/state/DONE" 180
check "F/dpo complete: 20/20, settings checked" complete "$R/out/F/dpo"
check "F: the engine received temperature 0.6, top_p 0.95" grep -q "FAKE_SP temperature=0.6 top_p=0.95" "$R/out/F/dpo/logs/sampler_a0.log"
check "F: sample.py's meta line says 0.6 / 0.95 and count.json settings_ok" "$PYV" -c 'import json, sys
m = json.loads(open(sys.argv[1]).read().splitlines()[-1]); c = json.load(open(sys.argv[2]))
sys.exit(0 if (m["temperature"], m["top_p"]) == (0.6, 0.95) and c["sampling"]["ok"] and c["sampling"]["sampling"] == "eval" else 1)' "$R/out/F/dpo/meta.jsonl" "$R/out/F/dpo/count.json"
check "F: the generated copy was checked (EVAL_SAMPLER_OK) and the pinned sample.py is unchanged" bash -c "grep -q EVAL_SAMPLER_OK '$R/out/F/dpo/logs/job.log' && [ \$(sha256sum '$POD_DAN/olmo32/sample.py' | cut -c1-64) = a4c517ebc35f5d85dcd145f0be97857d268fbd854b15432ba52982442cf0b81f ]"
check "A-C stages sampled at 1.0 / 1.0" grep -q "FAKE_SP temperature=1.0 top_p=1.0" "$R/out/C/dpo/logs/sampler_a0.log"
SAMPLING=eval GPUS=0 bash "$MPS" start "$A" E dpo problems/toy.pids 2 > /dev/null 2>&1
check "E with SAMPLING=eval: queue ended" wait_file "$R/queues/E_dpo/state/DONE" 60
check "  ... the job was refused (stage F only) and wrote no samples" bash -c "grep -q 'stage F only' '$R/queues/E_dpo/jobs.log' && [ ! -e '$R/out/E/dpo/samples.jsonl.gz' ]"

# ---- 4c. a job that another pod already ran: refused, unless an unused pod offset is given (then recorded)
say "== 4c. seed guard: T9 dpo is on record from another pod (rp-other)"
mkdir -p "$MP_DATA/runs_rp-other/out/T9/dpo" && echo '{}' > "$MP_DATA/runs_rp-other/out/T9/dpo/job.json"
out=$(GPUS=0 bash "$MPS" start "$A" T9 dpo problems/toy.pids 1 2>&1)
check "a job another pod ran is refused (SEED_REUSE), nothing started" bash -c "grep -q 'SEED_REUSE T9/dpo' <<< \"\$1\" && [ ! -e '$R/out/T9/dpo' ]" _ "$out"
GPUS=0 SEED_POD_OFFSET=3 POD_ENV="$BASE_ENV FAKE_STEP_S=0.02" bash "$MPS" start "$A" T9 dpo problems/toy.pids 1 | tail -n 1
check "T9/dpo with SEED_POD_OFFSET=3 DONE" wait_file "$R/out/T9/dpo/state/DONE" 120
s9=$("$PYV" "$X/pod/math_lib.py" seed T9 0 0 --pod-offset 3)
check "  ... seed $s9 = seed_for(T9, dpo, 0) + 3 x 20,000,000, offset recorded" grep -q "\"seed\": $s9, .*\"seed_pod_offset\": 3" "$R/out/T9/dpo/state/attempts.jsonl"

# ---- 5. fetch
say "== 5. fetch"
out=$(bash "$MPS" fetch "$A" all 2>&1); echo "$out" | head -n 1
# the E job refused in step 4b left out/E/dpo with its log only (state NEW): FETCH_OK needs every job DONE
check "fetch all: FETCH_INCOMPLETE, only because of the refused E/dpo (state NEW)" grep -q "^FETCH_INCOMPLETE all: .*complete: E/dpo:NEW (" <<< "$out"
check "fetch lists all 10 jobs complete" bash -c "[ \$(grep -c 'complete=True' <<< \"\$1\") -eq 10 ]" _ "$out"
out=$(bash "$MPS" fetch "$A" C 2>&1)
check "fetch C: FETCH_OK" grep -q "^FETCH_OK C" <<< "$out"

# ---- 6. identity and seed collisions
say "== 6. collisions"
out=$("$PYV" "$X/pod/math_check.py" "$MP_DATA/runs_$A/out" 2>&1); echo "$out" | head -n 3
check "math_check: unique (ckpt, pid, chunk), no identical responses, distinct seeds" grep -q "^CHECK_OK" <<< "$out"
mkdir -p "$W/ctl_model"; echo '{}' > "$W/ctl_model/config.json"; echo x > "$W/ctl_model/model-00001-of-00001.safetensors"
out=$(PYTHONPATH=$D/stubs FAKE_PROBLEMS=$PROBLEMS_DIR/problems.jsonl "$PYV" "$X/pod/math_check.py" --control \
  "$POD_DAN/olmo32/sample.py" "$W/ctl_model" "$POD_MODELS/tok" "$PROBLEMS_DIR/problems.jsonl" "$PROBLEMS_DIR/toy.pids" --python "$PYV" 2>&1)
echo "$out"
check "control: a repeated seed repeats every response, another seed none" grep -q "^CONTROL_OK" <<< "$out"

# ---- 6b. no disk room: a job whose own download does not fit the volume budget waits DISK_WAIT, then exits 6
say "== 6b. T8 s2300 with VOLUME_GB=5 (below the 10 GB margin): no room"
VOLUME_GB=5 DISK_WAIT=0 GPUS=0 POD_ENV="$BASE_ENV" bash "$MPS" start "$A" T8 s2300 problems/toy.pids 1 | tail -n 1
check "T8/s2300 FAILED with rc=6 (no disk room)" bash -c "for i in \$(seq 1 120); do grep -q 'rc=6 no disk room' '$R/out/T8/s2300/state/FAILED' 2>/dev/null && exit 0; sleep 0.5; done; exit 1"
check "  ... not retried by the queue, and nothing downloaded" bash -c "sleep 2; ! grep -q 'RETRY line 1: T8' '$R/queues/T8_s2300/queue.log' && [ ! -e '$POD_MODELS/s2300' ]"

# ---- 7. Dan's grader reads the fetched rows
say "== 7. grading"
F=$MP_DATA/runs_$A/out/A/dpo/samples.jsonl.gz
if [ -x "$GRADE_PY" ]; then
  out=$(cd "$POD_DAN" && "$GRADE_PY" olmo32/grade.py "$F" "$PROBLEMS_DIR/problems.jsonl" "$W/graded_A_dpo.jsonl" 2>&1 | tail -n 1)
  echo "$out"
  check "Dan's grade.py graded all 20 fetched rows" grep -q "graded 20" <<< "$out"
  cr=$(python3 -c 'import json, sys; r = [json.loads(l) for l in open(sys.argv[1])]; print(sum(x["rl"] for x in r), sum(x["final"] for x in r), len(r))' "$W/graded_A_dpo.jsonl")
  say "A/dpo graded: rl-credited, final-credited, rows = $cr"
  if OLMO32_DIR=$POD_DAN/olmo32 "$GRADE_PY" "$X/grade_math.py" "$F" --out "$W/graded_math_A_dpo.jsonl" --problems "$PROBLEMS_DIR/problems.jsonl" > "$W/grade_math.log" 2>&1; then
    pass "grade_math.py (the other agent's grader) read the fetched rows: $(wc -l < "$W/graded_math_A_dpo.jsonl") graded"
  else say "note: grade_math.py did not run here ($(tail -n 1 "$W/grade_math.log" | cut -c1-120)); not a driver check"; fi
else say "note: no $GRADE_PY; grading skipped"; fi

say "== status"
bash "$MPS" status "$A" | head -n 20
if [ "$FAILS" = 0 ]; then say "DRYRUN_OK: $NPASS checks passed"; exit 0; fi
say "DRYRUN_FAILED: $FAILS of $((NPASS + FAILS)) checks failed"; exit 1
