---
written_on: 2026-12-08
written_by: agent:claude
---

# Runbook: sampling Olmo 3.1 Think 32B on maths (pod driver)

What is measured and how it is read is in `PREREG.md`. This file is the order of operations on the
pod: the pod to create, the commands for stages A to D and the optional stages E and F, what to
check after each, and what the driver guarantees. `W` is this folder; `MP_DATA=/scratch/cowifornia/nd-rl/olmo_elicit/math_passk`
holds everything fetched. Nothing here creates, stops or deletes a pod: the main session does
that. Times are wall clock on the pod.

## Files

| file | side | what |
|---|---|---|
| `pod/math_pod.sh` | serrano | `push`, `setup`, `start`, `queue`, `enqueue`, `tune`, `status`, `tail`, `fetch`, `stop`, `watch` against an ssh alias `rp-<name>` |
| `pod/math_setup.sh` | pod | Dan's code (sparse clone at 8e744a89, `olmo32/sample.py` added), pinned vLLM 0.11.0 stack, tokenizer, checks |
| `pod/math_queue.sh` | pod | an ordered list of jobs on one GPU lane: prefetch of the next checkpoint, weight deletion, retry |
| `pod/math_job.sh` | pod | one job: weights verified, sampler, count, `DONE` only when every (problem, draw) is present |
| `pod/sample_metrics.py` | pod | runs `olmo32/sample.py` unchanged and logs vLLM's own metrics (preemptions, running, waiting, KV use) and request times |
| `pod/math_weights.sh`, `pod/math_fetch.sh` | pod | download at the pinned commit (Dan's `fetch.sh` with a configurable root) and verification |
| `pod/math_stop.sh` | pod | SIGTERM to this experiment's recorded process groups only |
| `pod/math_lib.py` | both | seeds, chunk ids, sampling settings per stage and the checked stage-F sampler copy, counts, gzip repair, censoring, progress, status, scan, projections |
| `pod/math_check.py` | serrano | identity and seed-collision checks over fetched samples |
| `budget.py` | both | hours and dollars; the KV sizing behind `MAX_NUM_SEQS` |
| `checkpoints.csv` | both | repo, revision, pinned commit, 14 shards, 64,467,127,296 bytes for the 7 checkpoints |
| `dryrun/` | serrano | fake vLLM / transformers / torch / hub, fake `hf`, `ssh`, `rsync`; `run_dryrun.sh` |

## 1. The pod to create

| item | 1 × H200 | 2 × H200 |
|---|---|---|
| GPU | 1 × NVIDIA H200 (141 GB), secure cloud | 2 × NVIDIA H200 in one pod, secure cloud |
| price (last billed, 27-28 Nov) | $5.29 per hour | $10.58 per hour; check both at creation |
| image | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (every H200 pod of 27-28 Nov) | same |
| minimum CUDA | 12.8 (torch 2.8.0+cu128) | same |
| container disk | 50 GB (pip packages) | 50 GB |
| volume | 250 GB at `/workspace` | 350 GB at `/workspace`; 250 GB is not enough for two lanes (worst case four checkpoints at once, each lane's current and prefetched next, 4 x 64.5 = 258 GB, plus outputs and caches) |
| ports | 22/tcp only (ssh and rsync) | same |
| environment variables | none: no token or secret; weights and code are public | none |

`VOLUME_GB` stays at its default 250 on both pods, also on the 350 GB volume. It is the budget that
a prefetch and a job's own download must fit (everything under the models and out trees, an
unfinished download at its full size, the new checkpoint and a 10 GB margin; `math_lib.py
disk-claim` checks and reserves under one lock, so two lanes never both take the last room). On
the 350 GB volume it leaves 100 GB for what it does not count: compile and Hugging Face caches,
logs, and outputs that grow after a claim. It holds at most three checkpoints at once (193.5 GB):
in stage C that is lane 0's current and next checkpoint plus `dpo`, which is what the plan needs;
a fourth download waits (`DISK_WAIT`, up to 1 h, then exit 6) until a queue deletes finished
weights, instead of filling the disk.

`/workspace` on the 2026-12-08 pod is NFS (nfs4). Linux emulates `flock` there, so a shared lock
needs a descriptor open for reading and an exclusive lock one open for writing; the job's shared
weights lock is therefore opened read-write (`exec 5<>`). `tests/test_pod_locks.py` checks every
lock in the scripts, and the dry runs' `bin/flock` enforces the same rule.

After creation the main session adds `Host rp-<name>` (HostName = public IP, Port = the mapped ssh
port, User root, the same IdentityFile as the earlier `rp-*` entries) to `~/.ssh/config` on serrano
and records the pod's creation time (UTC). The alias must be new: `$MP_DATA/runs_rp-<name>` must not
exist. Suggested names: `rp-mp1` (one GPU), `rp-mp2` (two GPUs).

Disk on the pod: `/workspace/mp/` (this experiment: code, problems, `out/`, `queues/`, `meta/`,
caches), `/workspace/models/<ckpt>/` (weights, 64.5 GB each, `.sha`, `.complete`, `.verified`),
`/workspace/models/tok/`, `/workspace/nd-takehome/` (Dan's code), `/workspace/.hf/`.

What is copied to the pod (`push`, md5 of every file on both sides): `pod/*.sh`, `pod/*.py`,
`budget.py`, `checkpoints.csv`, `grade_math.py`, `problems/problems.jsonl`, `problems/*.pids`. The
push refuses any file whose name looks sealed or secret (`textbook72`, `test_13_20`, `test_21_30`,
`credential`, `secret`, `token`, keys, `.env`) or whose content holds a token-like string. No
tests, no `dryrun/`, nothing else.

## 2. Before the pod exists (done 2026-12-08)

```bash
W=/scratch/cowifornia/nd-rl/worktrees/olmo-elicitation/code/experiments/current/olmo_math_passk_20261208
cd $W
export UV_PROJECT_ENVIRONMENT=/scratch/cowifornia/nd-rl/worktrees/two-authors/code/.venv
uv run --offline --project $W/../../.. --no-sync python -m pytest --confcutdir=. -p no:cacheprovider -q \
  tests/test_pod_*.py tests/test_budget.py          # 115 passed, 1 skipped (shellcheck is not installed)
bash dryrun/run_dryrun.sh                            # last line DRYRUN_OK: 69 checks passed
bash dryrun/run_controller_dryrun.sh                 # last line CTL_DRYRUN_OK: 74 checks passed
python3 budget.py table; python3 budget.py kv
```

Re-run the tests and the dry run after any edit to `pod/`.

## 3. Commands, in order (serrano, from W)

```bash
cd $W
export MP_DATA=/scratch/cowifornia/nd-rl/olmo_elicit/math_passk
A=rp-mp1
mkdir -p $MP_DATA/queues $MP_DATA/logs
```

### 3.1 Set-up (5 to 10 min)

```bash
bash pod/math_pod.sh setup $A
```

Must print: `push md5 ok`, `CODE_OK nd-takehome=8e744a89...`, `VERSIONS {"vllm": "0.11.0", ...
"transformers": "4.57.1", "torch": "2.8.0+cu128", "cuda_available": true, "gpus": 1}` (2 on the
two-GPU pod), `TEMPLATE_OK <pid> <n> tokens`, `GRADER_OK`, `METRICS_OK`, `GPU_TEST 1 1`,
`GPU_OK 1`, `SETUP_DONE`. Anything else: stop and look at `/workspace/mp/meta/setup.log`.

### 3.2 Stage A: screen (284 problems x 4 draws, final and pre-RL)

```bash
printf 'A s2300 problems/all.pids 4\nA dpo problems/all.pids 4\n' > $MP_DATA/queues/qA.txt
GPUS=0 bash pod/math_pod.sh queue $A qA $MP_DATA/queues/qA.txt
nohup timeout 30h bash pod/math_pod.sh watch $A --every 900 --hours 30 >> $MP_DATA/logs/watch_$A.log 2>&1 &
```

- The queue downloads `s2300` (20 s to 6.5 min plus the sha256 check), samples, and while it
  samples it prefetches and verifies `dpo`, so `A dpo` starts without a download.
- **The tuning look, after the first wave.** `bash pod/math_pod.sh tail $A A s2300` shows, from
  vLLM's own log, `GPU KV cache size: N tokens` (expect about 267,536 at 0.92) and
  `Maximum concurrency for 32,9xx tokens per request: about 23.6x`, and the `METRICS` lines
  (`preemptions`, `running`, `waiting`, `kv`). Expect `running` at 40, `waiting` above 0,
  `preemptions` at or near 0, `kv` up to about 0.95, and 1,100 to 1,500 generated tokens per second
  (`progress.log`, every 5 min). The first 40 requests start together and grow in step, so they
  reach the KV limit at about 14k tokens each and some are preempted once; that burst says nothing
  about the setting. Judge only after the first wave has finished: after 45 minutes or the first
  80 finished draws, whichever comes later. Rules, applied to the NEXT job (`A dpo`), never mid-job:
  - after the first wave, more than about 1 preemption per 100 finished draws, or `running` below
    40 with `waiting` > 0 and `kv` at 1.0: lower to 32;
  - after the first wave, `kv` below 0.85 for 15 min with `waiting` > 0 and no new preemptions:
    raise to 48.
  The change: `bash pod/math_pod.sh tune $A qA MAX_NUM_SEQS=32` (the running job is not touched;
  the queue applies it when it starts its next job and logs `TUNE`). Stopping a job mid-way costs
  the draws of its last 45 minutes (section 7); do it only if throughput collapses (below about 800
  tokens per second for 30 min).
- Expected: 4.9 h per checkpoint at 19k tokens per draw and 1,300 tokens per second (the job's
  OVERRUN report comes at 7.3 h, its hard timeout at 16.5 h); stage A 10.0 h, $53 (7.9 to 16.3 h,
  $42 to $86).
- **After** (`QUEUE_DONE qA` in the watch log):

```bash
bash pod/math_pod.sh fetch $A A                   # must print FETCH_OK A, then one line per job
python3 pod/math_check.py $MP_DATA/runs_$A/out    # must print CHECK_OK
```

  Check each of `A/s2300` and `A/dpo`: `complete=True present=1136/1136 duplicates=0 extra=0`
  (284 x 4); `cut_share` (0.09 to 0.14 was measured before on AIME problems; report it per
  model); `mean_n_tok`; `logs/attempts_summary.jsonl` (`tok_per_s`, `preemptions`, `max_running`,
  `max_kv_usage`, `kv_cache_tokens`, `max_concurrency`). More than one attempt in
  `state/attempts.jsonl` means the job was resumed: read `state/censor_a<k>.json` (section 7) and
  report it.
- Grade on serrano with `grade_math.py` (its own usage line) on
  `$MP_DATA/runs_$A/out/A/<ckpt>/samples.jsonl.gz`; the analysis writes `problems/candidates.pids`.

### 3.3 Stage B: confirm (60 candidates x 8 more draws, pre-RL and final)

```bash
printf 'B dpo problems/candidates.pids 8\nB s2300 problems/candidates.pids 8\n' > $MP_DATA/queues/qB.txt
GPUS=0 bash pod/math_pod.sh queue $A qB $MP_DATA/queues/qB.txt     # both weights are still on disk
```

Expected 2.2 h per checkpoint; stage B 4.7 h, $25 (3.8 to 7.3 h, $20 to $39). After: `fetch $A B`
(FETCH_OK), `math_check.py` (CHECK_OK), `present=480/480` for each; grade; the analysis writes
`problems/curated.pids` (at most 30).

### 3.4 Stage C: curves (curated x 32 fresh draws at 7 checkpoints)

Amendment 1 (2026-12-08): up to 12 curated problems, 32 draws each (was 30 x 16). On the two-GPU
pod the controller runs this stage (section 11); by hand on one GPU:

```bash
cat > $MP_DATA/queues/qC.txt << 'EOF'
C s2300 problems/curated.pids 32
C s1600 problems/curated.pids 32
C s1100 problems/curated.pids 32
C s0750 problems/curated.pids 32
C s0500 problems/curated.pids 32
C s0100 problems/curated.pids 32
C dpo problems/curated.pids 32
EOF
GPUS=0 DELETE_WEIGHTS=1 KEEP_WEIGHTS=dpo bash pod/math_pod.sh queue $A qC $MP_DATA/queues/qC.txt
```

- Each job prefetches the next checkpoint while it samples; after a checkpoint's job the queue
  deletes its weights (never `dpo`, which stage D needs). At most three checkpoints on disk:
  `dpo`, the current one and the next (194 GB of 250).
- Expected 1.7 h per checkpoint at 12 problems; stage C 12.3 h, $65 on one GPU (9.9 to 19.7 h).
- After: `fetch $A C` (FETCH_OK), `math_check.py` (CHECK_OK), `present=<n x 32>` for all 7 jobs.

### 3.5 Stage D: pre-RL extra draws in rounds D1 ... D7 of 32

Amendment 1: rounds D1 to D7 of 32 draws (at most 224 more per problem, 256 fresh draws with
stage C's 32). Each round's `pid:n` list comes from `analyze.py stage-d --next` over stage C and
the rounds so far (its entry and stop rules are the analysis's, see PREREG); D ends when the list
is empty or after D7. Budget rule: a round is not started once the spend (pod time x $10.58/h) is
at or above $285 (the controller's `--d-budget-stop`); D then counts as finished and the
remaining stage-C jobs go on. By hand:

```bash
bash pod/math_pod.sh start $A D1 dpo problems/d1.pids 32
# when D1 is DONE: fetch $A D1, math_check, grade, analysis -> problems/d2.pids
bash pod/math_pod.sh start $A D2 dpo problems/d2.pids 32
# ... up to D7
```

Expected per round of 32 on 12 problems: 2.2 h, $12 (1.8 to 3.2 h); all 7 rounds on all 12
problems (upper bound): 12.3 h, $65 (9.9 to 19.7 h); central guess (half the curated problems need
all rounds): 6.9 h, $36 (5.6 to 10.6 h). The GPU waits while a round is fetched, graded and
analysed (a few minutes); that wait is in the table's 0.13 h per job.

### 3.5a Optional stages E and F (decide before stage C starts)

- **E**: the 40 unselected problems (`problems/unselected40.pids`) x 8 fresh draws at each of the 7
  checkpoints (2,240 draws). **F**: the curated set x 16 draws for the pre-RL and the final model
  at Ai2's evaluation settings, temperature 0.6 and top_p 0.95 (960 draws). Every other stage
  samples at the RL settings (1.0 / 1.0) hard-coded in the pinned `sample.py`.
- Both need checkpoints that stage C loads, so if either is wanted its lines go into the stage-C
  queue right after the C line of the same checkpoint: each checkpoint is then downloaded once and
  deleted only after its last line. Stage C's queue file becomes:

```bash
cat > $MP_DATA/queues/qC.txt << 'EOF'
C s2300 problems/curated.pids 16
E s2300 problems/unselected40.pids 8
F s2300 problems/curated.pids 16
C s1600 problems/curated.pids 16
E s1600 problems/unselected40.pids 8
C s1100 problems/curated.pids 16
E s1100 problems/unselected40.pids 8
C s0750 problems/curated.pids 16
E s0750 problems/unselected40.pids 8
C s0500 problems/curated.pids 16
E s0500 problems/unselected40.pids 8
C s0100 problems/curated.pids 16
E s0100 problems/unselected40.pids 8
C dpo problems/curated.pids 16
E dpo problems/unselected40.pids 8
F dpo problems/curated.pids 16
EOF
```

  (drop the E or the F lines that are not wanted). Run separately later, they cost a second
  download of each checkpoint other than `dpo` (20 s to 6.5 min each).
- Stage F's settings are fixed by its tag, not by a flag: for a job tagged `F` (or `Fp<n>`),
  `math_job.sh` writes `/workspace/mp/gen/sample_eval.py`, a copy of the pinned `sample.py` in
  which exactly the lines `TEMPERATURE = 1.0` and `TOP_P = 1.0` become `TEMPERATURE = 0.6` and
  `TOP_P = 0.95` (`math_lib.py eval-sampler`: refuses a source whose sha256 is not the pinned one,
  refuses a diff of anything but those two lines, and checks the copy's sha256 against a pinned
  value `4e62257f...`); the pinned file is never written. Every other tag runs the pinned file, and
  `SAMPLING=eval` on any tag but F (or `SAMPLING=rl` on F) is refused with exit code 2 before
  anything runs. The settings used are recorded in `spec.json`, `job.json` (`sampling`,
  `temperature`, `top_p`, `sampler_sha256`), in sample.py's own `meta.jsonl` line (`temperature`,
  `top_p`), and checked into `count.json` (`sampling.ok`: every engine of every attempt ran the
  expected file and every meta line has the expected settings; a job is `complete` only if so).
  Sample records keep sample.py's schema unchanged; their `job` field (`F_<ckpt>`) names the stage
  and so the settings.
- Expected per checkpoint: E 1.5 h (320 draws), F 2.2 h (480 draws). E 10.5 h, $56 (8.5 to 16.7 h,
  $45 to $88); F 4.7 h, $25 (3.8 to 7.3 h, $20 to $39). After: `fetch $A E`, `fetch $A F` (each
  FETCH_OK), `math_check.py` (CHECK_OK); in the count line of each F job `sampling=eval T=0.6
  top_p=0.95 settings_ok=True`.

### 3.6 Expected duration and cost (budget.py)

One H200, hours = wall clock, central value at 19k tokens per draw and 1,300 tokens per second
(range over L = 17k to 27k and R = 1,100 to 1,500), $5.29 per GPU-hour:

Amendment 1 sizes (12 curated problems, stage C x 32, stage D up to 7 rounds of 32):

| stage | draws | hours | dollars |
|---|---|---|---|
| A | 2,272 | 10.0 (7.9 to 16.3) | 53 (42 to 86) |
| B | 960 | 4.7 (3.8 to 7.3) | 25 (20 to 39) |
| C (12 x 7 x 32) | 2,688 | 12.3 (9.9 to 19.7) | 65 (52 to 104) |
| D, one round of 32 | 384 | 2.2 (1.8 to 3.2) | 12 (10 to 17) |
| D, central guess (6 problems x 224) | 1,344 | 6.9 (5.6 to 10.6) | 36 (30 to 56) |
| D, upper bound (12 problems x 224) | 2,688 | 12.3 (9.9 to 19.7) | 65 (52 to 104) |
| A + B + C + D (upper bound) | 8,608 | 39.3 | 208 |
| E (optional) | 2,240 | 10.5 (8.5 to 16.7) | 56 (45 to 88) |
| F (optional) | 384 | 2.3 (2.0 to 3.4) | 12 (10 to 18) |

Two H200s at $10.58/h, the controller's plan (section 11): A 5.2 h and B 2.6 h on both lanes; then
lane 0 runs six C checkpoints (6 x 1.7 = 10.1 h) while lane 1 runs C dpo (1.7 h) and stage D
(central guess 6.4 h, upper bound 11.8 h; rounds run one after another, so a second GPU does not
shorten D: `split="serial"` in `budget.py`). Wall clock and cost at the central L and R: about
17.9 h, $190 with D at its central guess (lane 0 is then the longer lane) and 21.3 h, $225 with D
at its upper bound; the slow corner (27k tokens at 1,100 per second) is about 1.6 times that. The
budget rule stops new D rounds at $285 (26.9 h of pod time), and the controller's log line prints
the projected total with D at its upper bound and at the central guess. Main session: check the
measured tokens per draw and tokens per second after stage A against this. E and F are not in
the controller's plan.

## 4. The two-GPU pod

Same set-up command. Then either two lanes (one queue per GPU, measured configuration per GPU) or
tensor parallel over both (not measured):

```bash
# stage A: one checkpoint per GPU
printf 'A s2300 problems/all.pids 4\n' > $MP_DATA/queues/qA0.txt
printf 'A dpo problems/all.pids 4\n'   > $MP_DATA/queues/qA1.txt
GPUS=0 bash pod/math_pod.sh queue $A qA0 $MP_DATA/queues/qA0.txt
GPUS=1 bash pod/math_pod.sh queue $A qA1 $MP_DATA/queues/qA1.txt
# stage B: qB0 = "B s2300 ...", qB1 = "B dpo ..." the same way
# stage C: lane 0 s2300 s1600 s1100 s0750; lane 1 dpo s0500 s0100
GPUS=0 DELETE_WEIGHTS=1 KEEP_WEIGHTS=dpo bash pod/math_pod.sh queue $A qC0 $MP_DATA/queues/qC0.txt
GPUS=1 DELETE_WEIGHTS=1 KEEP_WEIGHTS=dpo bash pod/math_pod.sh queue $A qC1 $MP_DATA/queues/qC1.txt
# stage D: each round split in two parts on disjoint halves of its pid list
awk 'NR % 2 == 1' problems/d1.pids > problems/d1a.pids; awk 'NR % 2 == 0' problems/d1.pids > problems/d1b.pids
GPUS=0 bash pod/math_pod.sh start $A D1p1 dpo problems/d1a.pids 32
GPUS=1 bash pod/math_pod.sh start $A D1p2 dpo problems/d1b.pids 32
```

- Each queue locks its GPU (`/workspace/mp/locks/gpu<i>.lock`) for its whole life; a second queue
  on the same GPU is refused (`LANE_BUSY`), and the same job cannot run twice (`JOB_LOCKED`). The
  two engines use `CUDA_VISIBLE_DEVICES` 0 and 1, `VLLM_PORT` bases 29500 and 29600 and separate
  compile caches (`/workspace/mp/cache/lane<i>/`); they share `/workspace/models` safely (one
  download per checkpoint under a lock; a job holds a shared lock on the weights it uses; a queue
  deletes a checkpoint only if no pending line of itself or of another RUNNING queue needs it).
- Tensor parallel: `TENSOR_PARALLEL=2 GPUS=0,1` on one queue (default `MAX_NUM_SEQS=128`). The KV
  cache triples ((2 x 141 x 0.92 - 64.5) GB against (141 x 0.92 - 64.5) GB), so one engine may beat
  two single-GPU engines, but this is not measured; try it only on a `T` smoke job or a stage-D
  round, never mid-stage.

## 5. Seeds: why draws never collide

Dan's `olmo32/sample.py` passes no per-request seed. In vLLM 0.11 (v1 engine) every sampled token
then comes from one generator seeded by `LLM(seed=--seed)`: the sampler calls `q.exponential_()` on
the global CUDA generator, which the worker seeds with that value and re-seeds after warm-up
(`vllm/v1/sample/ops/topk_topp_sampler.py`, `vllm/v1/worker/gpu_worker.py` at v0.11.0). So the
randomness of a run is a function of the seed and the order of the requests; request ids
(`pid|chunk`) do not enter it, and two runs with the same seed and the same requests would replay
the same noise (the dry run's control reproduces this with its fake engine: same seed, 20 of 20
responses identical; another seed, 0 of 20). Therefore the seed of every launch is

    seed = 800,000,000 + 20,000,000 x pod_offset + 10,000 x stage_code(tag)
           + 100 x checkpoint_code + attempt

with stage codes A 10, B 20, C 30, E 40, F 50, D<r> 10 x (10 + r) (r = 1 to 89), T<r> 10 x
(100 + r), plus a part number 1 to 9 (`D1p2`, `Fp1`), checkpoint codes 0 to 6 from `checkpoints.csv`, and attempt = the
number of earlier launches of that job on this pod; pod_offset is 0 (see below). With attempt
< 100, checkpoint code < 100 and pod offset <= 60 the map is injective (and every seed < 2^31), so no two launches ever share a seed: stage C never repeats stage A or B draws, D rounds
never repeat each other, and a resumed job draws with a new seed. Examples: A on `dpo` 800,100,000;
A on `s2300` 800,100,600; C on `s0750` 800,300,300; D1 on `dpo` 801,100,000; E on `dpo`
800,400,000; F on `s2300` 800,500,600. `math_check.py`
verifies on fetched data that all attempt seeds are distinct and equal this formula, that no
(checkpoint, pid, chunk) repeats across jobs, and that no two responses for the same (checkpoint,
pid) have identical token ids. Separately, record identity: one draw per request (`--chunk 1`),
`chunk = 10,000 x stage_code + draw index`, so a chunk id is a draw id and the ranges of different
stages never overlap. For the pre-RL model, stage C uses chunks 300,000-300,031, rounds D1 to D7
use 1,100,000-1,100,031, 1,200,000-1,200,031, ..., 1,700,000-1,700,031 (a part p adds
10,000 x p, e.g. D1p2 from 1,120,000), E 400,000-400,007 and F 500,000-500,015; `i` is always 0
(one draw per request), so keys (pid, chunk, i) of stage C and of every D round never coincide for
the same problem (`tests/test_pod_ids.py` checks the ranges, `math_check.py` the fetched data).
`sample.py --order given` is used (its default ordering parses AIME ids).

Attempt numbers live on the pod, so on a new pod they restart at 0 and a job run there again would
repeat the first pod's seeds. `start`, `queue` and `enqueue` therefore refuse a (tag, checkpoint)
that has rows, a job record or attempts under any other `$MP_DATA/runs_rp-*/` (exit 2,
`SEED_REUSE`), unless `SEED_POD_OFFSET=<1-60>` is given that none of those attempts used; the
offset enters the seed and is recorded in `job.json` and `state/attempts.jsonl` (and
`math_check.py` checks it). The first pod's partial rows of such a job are never analysed (they
share its chunk ids). Only fetched jobs can be seen: fetch every stage when it ends.

## 6. Concurrency: MAX_NUM_SEQS = 40 on one H200

Olmo 3 32B has 64 layers, 16 with full attention and 48 with a 4,096-token sliding window
(`config.json`: `layer_types`, `sliding_window`). vLLM 0.11's hybrid KV manager keeps 4 groups of
16 layers (1 full, 3 sliding) and frees sliding-window blocks that leave the window. Its log line
"GPU KV cache size: 267,536 tokens" (measured at 0.92) is num_blocks / 4 x 16, i.e. 66,884 blocks
of 1 MiB. A sequence of current length l holds l + 3 x min(l, 4,112) token-equivalents of the
1,070,144 in the pool. With the measured lengths (mean 18-20k, 9-14 % cut at 32,768; `budget.py`
uses 12 % at the cap and the rest uniform on 4k-30k), a running sequence holds on average 22,400
token-equivalents (s.d. 10,000), so about 48 fit on average and 23.6 if all were at the cap (vLLM's
"Maximum concurrency" line). Dan's default `max_num_seqs=512` lets vLLM admit hundreds and then
preempt and recompute (the 30-50 running seen before). 40 is the largest number whose mean plus two
standard deviations stays inside the pool (`python3 budget.py kv`: recommended 41), so preemption
should be rare while the batch stays near what the cache can hold. Throughput is bounded by KV
bandwidth here, so 40 loses little against 48. A short burst of preemption is possible when the
first wave of 40 all reach 20-25k tokens together. Two GPUs with `TENSOR_PARALLEL=2`: pool 3.0
times larger, recommended 132, default 128. `GPU_MEM_UTIL` stays 0.92 (Dan's). The first job's
`METRICS` lines decide any change (rules in 3.2).

## 7. Interruptions, resume and the censoring rule

A job that does not finish is never analysed: `count.json` must read `complete=True` and the job
must have `state/DONE`. Starting it again resumes it: the samples file is repaired if a kill cut
it, `sample.py` skips the (problem, draw) pairs present, and the new attempt has a new seed.

Resuming naively would still favour short responses: at a stop, short draws admitted shortly
before it have finished and would be kept, while long draws admitted at the same time are cut and
replaced by fresh, unconditioned ones. So before a resumed attempt the job quarantines every draw
of the interrupted attempt that was admitted less than `CENSOR_TAU_S` (default 2,700 s) before the
stop, finished or not (`math_lib.py censor`): admission times are reconstructed from the request
log that `sample_metrics.py` writes (first-come-first-served admission with `MAX_NUM_SEQS` slots:
request i is admitted at the (i - S)-th completion, a time set by other draws), the stop time is
the last moment the engine is known to have made progress (the later of its last finished request
and the metrics snapshot before the last rise of `generation_tokens`; not the last snapshot, which
the metrics thread keeps writing while a hung engine makes no progress), and 2,700 s is enough for
32,768 tokens at 15 tokens per second per sequence (about half the expected speed). Draws admitted
before that cut-off that never finished are counted (`admitted_early_unfinished`: tau too short, or
a hang). Kept draws were admitted early enough to
finish whatever their length, so keeping them does not depend on their length. Quarantined rows go
to `quarantine_a<k>.jsonl.gz` (never analysed) and are redrawn; the decision is in
`state/censor_a<k>.json` (submitted, finished, kept, quarantined). Cost: up to 45 min of draws per
interruption. The reconstruction is exact only without preemption; report every censoring.

## 8. Timeouts, watchdog, markers

- Every job has a hard timeout of 2 x its pessimistic projection (27k tokens per draw at 1,100
  tokens per second, plus 30 min), at least 2 h, so never shorter than 2 x the central projection
  (`TO_JOB` below that is refused). It exists only for a hung engine. A queue process is bounded
  at 72 h (`QUEUE_MAX_S`).
- Reports, never kills: `STALL` when no new sample has been written for 20 min after the engine
  is ready (`STALL_S`), `OVERRUN` after 1.5 x the central projection, `DEAD` when a RUNNING
  marker's process is gone, `STALL_HEARTBEAT` when the heartbeat is older than 10 min. They appear
  in the job's `logs/job.log` and `progress.log` and in the serrano watch log, with `DONE`,
  `FAILED` and `QUEUE_*` events. The watch ends with `WATCH_END` when nothing runs: then fetch
  every stage (each `FETCH_OK`) before the pod is stopped or deleted. `FETCH_OK` means matching
  md5 sums and every fetched job `state/DONE` with `complete=True`; otherwise `FETCH_INCOMPLETE`
  (exit 1) lists the jobs that are not (a FAILED, DEAD, running or never-started job, including a
  job refused at its start, which leaves `out/<tag>/<ckpt>/` with its log only). `fetch <tag>/<ckpt>`
  fetches one job.
- Per job, `out/<tag>/<ckpt>/state/`: `RUNNING`, then `DONE` or `FAILED` (`rc=<n> [stopped]`).
  Exit codes: 0 done; 2 bad job or a changed spec (same tag and checkpoint, other pids or draws); 3
  locked or no set-up; 4 weights in use (or the weights lock could not be taken); 5 GPU memory
  busy; 6 no disk room for its own download within `DISK_WAIT`; 1 weights not verified; 31 sampler
  ended with draws missing; 124 timeout; 143 stopped. A queue retries a failed job once (resume,
  new seed), except 2, 3, 5, 6, 124 and 143, then goes on with the next line. A deletion removes
  `.complete` and `.verified` first, so one cut short never leaves weights that look verified;
  `state/prefetch.pg` is removed when the prefetch ends.
- `bash pod/math_pod.sh stop $A [<queue>]` stops this experiment's queues only (SIGTERM to the
  recorded process groups; the job records `stopped`).

## 9. Fetched layout (for the analysis)

`$MP_DATA/runs_<alias>/out/<tag>/<ckpt>/`: `samples.jsonl.gz` (rows of `sample.py`: `pid`,
`model` (= checkpoint name), `rev`, `job` (`<tag>_<ckpt>`), `chunk`, `i` (always 0), `n_tok`,
`finish` (`stop` or `length`), `stop_reason`, `text` (decoded with special tokens skipped),
`ids` (base64 int32 token ids)); `count.json`; `spec.json`, `pids.spec`; `job.json`; `meta.jsonl`
(sample.py's settings per attempt: seed, temperature 1.0 and top_p 1.0, or 0.6 and 0.95 for F,
max_tokens 32,768, template sha256, vLLM version); `state/`, `logs/`; `quarantine_a<k>.jsonl.gz` if a job was censored. The
problems file read by the sampler needs `pid` and `problem` (the bare user turn); the grader needs
`answer`. Job names are `<tag>_<ckpt>` with tag `A`, `B`, `C`, `D<round>`, `E`, `F`, each with an
optional `p<part>`; `T<n>` jobs are smoke tests and are never analysed. A stage split into parts
(`D1p1`, `D1p2`) is one stage. Each (tag, checkpoint) runs on one
pod only (a second pod would reuse the seeds).

## 10. What has and has not been checked

Run on serrano on 2026-12-08 (after the audit fixes, the NFS lock fix and Amendment 1): the tests
(115 passed; shellcheck is not installed there, so that one test was skipped; `bash -n` passes for
every script; ruff is clean), the dry run (69 of 69 checks) and the controller dry run (74 of 74). The
dry run checks: Dan's sampler unchanged on a fake vLLM; push and fetch with md5; a two-job queue with
prefetch, sha256 verification and weight deletion; a stopped and resumed job (10 of 40 draws at the
stop; censoring kept 7 and quarantined 3, which were redrawn; kept rows unchanged); a SIGKILLed
sampler with a cut gzip, repaired and retried by the queue; two queues on two lanes with the lane
lock, the job lock, a stall and an overrun reported without a kill, and weights kept while the
other lane needed them; `tune` applied to the next job only; a stage-F job whose engine received
temperature 0.6 and top_p 0.95 through the checked copy, the pinned file unchanged, and an E job
with `SAMPLING=eval` refused before sampling; the seed and identity checks over 9 jobs (340 rows,
11 attempts, 11 distinct seeds, 0 duplicate keys, 0 identical responses); Dan's `grade.py` and
`grade_math.py` reading the fetched rows. The eval-sampler patch is also tested on the real pinned
`sample.py` (exactly two lines differ; a tampered or already patched source is refused). Added
with the audit fixes: every lock under the NFS rule (the dry runs' `bin/flock`; the write-only
shared lock that failed on the pod is refused there too); the prefetch claims its disk room and
its `prefetch.pg` is gone when it ends; `fetch` of a stopped job gives `FETCH_INCOMPLETE`; a job on
record from another pod is refused and runs with `SEED_POD_OFFSET=3` (seed 870,900,000, recorded);
a job whose own download does not fit `VOLUME_GB` exits 6 without a retry and downloads nothing;
the censoring rule on the auditor's hang case (both short draws quarantined).

The controller dry run (Amendment 1 plan: C x 32, D1-D7 of 32): scenario 1 (pre-RL model never
right, 6 problems): stage A started by hand on two lanes, A dpo stopped by hand, the controller
halts (exit 2) and halts again on a rerun; A dpo resumed by hand; controller started, a second
instance refused, SIGKILLed after launching B and restarted (B launched once per lane); B, C on
both lanes and seven stage-D rounds on lane 1 (6 problems x 32 each, `KEEP_WEIGHTS=dpo`), ending
after D7 with no D8; all 11 jobs of A-C DONE with one attempt per C job; every fetch FETCH_OK; the
grader self-test passed at every start; the projection printed with a central guess; seed and
identity checks over 18 jobs (2,832 rows, 19 attempts, 19 distinct seeds). Scenario 2 (pre-RL
model often right, 10 problems, pod "created" 30 h before, so the spend is above $285): stop and
restart; empty stage-D list after C dpo (no `D_STOPPED_BUDGET`: the list decides first); `s0100`
moved from `qC0` to lane 1 and run there once; `BUDGET_WARN` while the run went on to
`CONTROLLER_DONE`. Scenario 3 (pre-RL model never right; lane 1 25 times faster): D1 ran, the
controller was stopped and started with `--d-budget-stop 0`: `D_STOPPED_BUDGET spent $0.24 >= $0:
round D2 not started; 6 problems left` while lane 0 sampled `C/s2300`, the final analysis with
`--budget-stop` saved (problems "cut short by the budget"); then `s0100` moved to lane 1 and, once
it was DONE, `s0500` (two successive moves; a third was refused with 0 lines left); `dpo` never
deleted; all C jobs DONE once; 12 jobs, 12 distinct seeds. Both scenarios with
`--max-num-seqs 16` (every launched job used 16); two ssh connections of the controller dropped
in scenario 1 (retried twice during `fetch B`, no halt); in scenario 2 `checkpoints.csv` changed
after the start: halt before B was pushed, nothing launched, a restart accepted the change.

Not checked without a pod: real vLLM 0.11 with the metrics wrapper (the request-log wrappers
replace `add_request` and `step` on the engine instance; the reader uses
`vllm.v1.metrics.reader.get_metrics_snapshot`), real throughput, KV size and preemption at
`MAX_NUM_SEQS=40`, the Hugging Face download and sha256 check at 64.5 GB, two engines on one pod,
`TENSOR_PARALLEL=2`, `math_setup.sh` itself, pod-side grading (`GRADE_ON_POD=1`, `GRADE_ENV=1`),
and real ssh and rsync; the controller against the real pod (its ssh, rsync and real durations);
NFS lock behaviour beyond the access-mode rule (the dry runs use a local disk). The first minutes of
stage A test the first four; the setup output tests the last ones.

## 11. The controller: stages B to D without waiting for a person (two-GPU pod)

`pod/controller.py` runs on serrano and chains the stages so that the GPUs do not wait for a
person. It starts after stage A has been started by hand (any queue names; on `rp-mp2` these are
`qA0` and `qA1`).

| when | it does |
|---|---|
| every start | `grade_math.py --selftest` with `--grade-py` on every reference answer: any failure halts (`GRADER_SELFTEST_OK` otherwise) |
| `A/s2300` and `A/dpo` DONE | `fetch A` (FETCH_OK), grades both with `grade_math.py`, `select_curated.py --step candidates`, `analyze.py benchmark` (saved), then B: lane 0 `B s2300`, lane 1 `B dpo`, candidates x 8 (no weights deleted) |
| both B DONE | `fetch B`, grades, `select_curated.py --step curated` (up to 12 problems); lane 0: queue `qC0` = C on s2300, s1600, s1100, s0750, s0500, s0100, 32 draws each (prefetch, finished weights deleted, `dpo` kept); lane 1: `C dpo` (32 draws) |
| `C/dpo` DONE, then each D round DONE | `fetch C/dpo` (or the round), grades the pre-RL rows, `analyze.py stage-d --next` (primary grade; reader labels only with `--labels FILE`), starts the next round `D<r>` on lane 1 (one part per distinct n; `KEEP_WEIGHTS=dpo`); ends when the list is empty or after D7 (`D_DONE`) |
| a D round is due but the spend (pod time since `--pod-created` x `--price`) is at or above `--d-budget-stop` ($285) | does not start it: `D_STOPPED_BUDGET spent $... : round D<r> not started; <n> problems left: pid:n ...`, saves the final analysis with `--budget-stop` (`results/stage_d_r<r>_budget_stop/`), and treats D as finished (rebalance, `CONTROLLER_DONE`); the stage-C jobs go on |
| D finished or stopped, lane 1 idle, at least 2 of `qC0`'s checkpoints not started (no output folder, no weights, not being prefetched) | removes the LAST such line of `qC0`'s file on the pod (backup `queue.txt.before_move_<utc>`, `moved.log`) and runs it on lane 1 (`DELETE_WEIGHTS=1`; `dpo` is kept until D is finished or stopped, so a moved job may delete it only then); repeats each time lane 1 is idle again |
| every C job DONE and D finished or stopped | `fetch C` (FETCH_OK), `CONTROLLER_DONE`, exit 0 |

```bash
cd $W
export MP_DATA=/scratch/cowifornia/nd-rl/olmo_elicit/math_passk
python3 pod/controller.py start  --alias rp-mp2 --pod-created 2026-12-08T20:44:15Z --max-num-seqs 32 \
    --grade-py /scratch/cowifornia/nd-rl/olmo_math/venv_grade_math/bin/python
python3 pod/controller.py status --alias rp-mp2       # running or not, last halt, steps done, last 15 log lines
tail -f $MP_DATA/controller_rp-mp2/controller.log
python3 pod/controller.py stop   --alias rp-mp2       # ends after its current step; touches nothing on the pod
```

Options: `--max-num-seqs` (40: `MAX_NUM_SEQS` of every queue it launches, written to
`settings.json` and to the `CONTROLLER_START` line; a value tuned on `qA0`/`qA1` does not carry
over, so pass the tuned value here), `--poll` (300 s; at least 120), `--retry-wait` (120 s; at
least 120), `--price` (10.58 $/h), `--budget-warn` (280: a warning only), `--d-budget-stop` (285:
no D round is started at or above this spend), `--grade-py` (default
`/scratch/cowifornia/nd-rl/olmo_math/venv_grade_math/bin/python`; self-tested at every start),
`--labels FILE` (R4 reader labels, used when the file exists), `--max-hours` (120). `GPU_MEM_UTIL` and `VOLUME_GB` pass from the
environment it was started in to the jobs it launches; `GPUS`, `DELETE_WEIGHTS`, `KEEP_WEIGHTS`
and `MAX_NUM_SEQS` it sets itself. Keep `math_pod.sh
watch` running beside it: the controller does not report stalls or overruns.

- **Log.** One line per step and per poll in `$MP_DATA/controller_rp-mp2/controller.log`: UTC
  time, event, draws done, running jobs with rows and tokens per second, the cost so far (pod time
  since `--pod-created` x $10.58) and the projected total (so far plus the remaining work by
  `budget.py`: the longer lane, measured tokens per draw and tokens per second once there are any,
  stage D at its upper bound until D is finished, followed by `central guess $...`: the same with
  half the problems of the last list in each remaining round). Above $280: `BUDGET_WARN`, nothing
  else changes (the D budget rule above is separate). It never enqueues E or F.
- **Connection errors.** A failed ssh in a status poll, a fetch, a push and launch, or the
  rebalance check is retried up to 3 times, `--retry-wait` apart, each logged as `SSH_RETRY`; only
  when all four tries fail does it halt. Before a launch is retried it asks the pod whether the
  queue exists already (then it records it, and never starts it twice); a rebalance retry reuses
  its move token, so a move whose answer was lost is reported again, not repeated.
- **Push guard.** At every start it records the sha256 of each file a push stages (`pod/*.sh`,
  `pod/*.py`, `budget.py`, `checkpoints.csv`, `grade_math.py`, `problems/problems.jsonl`) in
  `push_guard.json`; before each launch (each one pushes) it compares them and, if any changed,
  halts with `pod files changed since start: <names>` without pushing. The pid lists it writes
  itself are exempt. Restarting the controller re-records the hashes: that is how an intended
  change to the pod files is accepted.
- **Halts.** `CONTROLLER_HALT <reason>` and exit 2, with nothing new started, on: a fetch that is
  `FETCH_INCOMPLETE` or `FETCH_MISMATCH` (at once: not a connection error), a FAILED job that no
  queue is retrying, a dead job or queue, a queue stopped by someone or ended without its jobs, a
  grader or analysis error, an empty candidate or curated list, a changed pod file, a connection
  error that survives its retries, or any unexpected error (traceback in `logs/`). It never
  stops, restarts or deletes the pod, never stops or kills a job, never deletes results. Fix the
  cause, then `start` again: it works out where it was from `steps/` and the pod's state (a FAILED
  job: resume it by hand with `math_pod.sh start` on its lane, same tag, checkpoint, pid file and
  draws, with `PROBLEMS_DIR=$MP_DATA/controller_rp-mp2/problems`).
- **Files.** `$MP_DATA/controller_rp-mp2/`: `problems/` (the pid lists it pushes; every
  `math_pod.sh` command it runs uses `PROBLEMS_DIR` there), `graded/<tag>/<ckpt>.jsonl`,
  `selection/` (candidates, curated), `results/benchmark/`, `results/stage_d_r<k>/` (the stage-D
  table and the `next.pids` list of each round; `stage_d_r<k>_budget_stop/` after
  `D_STOPPED_BUDGET`), `settings.json` (the options of the last start), `queues/`, `logs/` (grader, analysis and
  `math_pod.sh` output), `steps/` (one marker per finished step), `controller.pid`,
  `controller.lock` (one instance per alias), `halt.json`.
- **Pushes.** Every launch runs `math_pod.sh queue`, which pushes the current `pod/` files first:
  the first push after stage A is the launch of B, after both A jobs are DONE.
- **By hand.** Starting stage A; creating, stopping or deleting the pod; reading stage-D successes
  (R4 labels: pass `--labels` and restart the controller to have later rounds use them); the
  optional stages E and F; the stage-C curves (`analyze.py curated`) and the final stage-D
  analysis; tuning (`math_pod.sh tune rp-mp2 qC0 MAX_NUM_SEQS=<n>`); after `CONTROLLER_DONE`,
  `fetch all` and the decision on the pod.

Checked on 2026-12-08 by `dryrun/run_controller_dryrun.sh` (fake pod, two lanes, 7 checkpoints)
and `tests/test_pod_controller.py`; results in section 10.
