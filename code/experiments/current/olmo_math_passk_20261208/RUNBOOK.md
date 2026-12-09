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
| `reach.py` | serrano | Amendment 4: the reach test's rounds, one after the other in each direction, after CONTROLLER_DONE (section 14; not pushed) |
| `pod/math_cont.sh`, `pod/math_cont.py` | pod | Amendment 3: one continuation job (tag `X<stage>`): every draw of a finished stage cut at the cap continued from its exact token prefix to the 65,536-token context, with the job machinery of `math_job.sh` and the budget rule (section 12) |
| `pod/sample_metrics.py` | pod | runs `olmo32/sample.py` unchanged and logs vLLM's own metrics (preemptions, running, waiting, KV use) and request times |
| `pod/math_weights.sh`, `pod/math_fetch.sh` | pod | download at the pinned commit (Dan's `fetch.sh` with a configurable root) and verification |
| `pod/math_stop.sh` | pod | SIGTERM to this experiment's recorded process groups only |
| `pod/math_lib.py` | both | seeds, chunk ids, sampling settings per stage and the checked stage-F sampler copy, counts, gzip repair, censoring, progress, status, scan, projections |
| `pod/math_check.py` | serrano | identity and seed-collision checks over fetched samples |
| `budget.py` | both | hours and dollars; the KV sizing behind `MAX_NUM_SEQS` |
| `checkpoints.csv` | both | repo, revision, pinned commit, 14 shards, 64,467,127,296 bytes for the 7 checkpoints |
| `dryrun/` | serrano | fake vLLM / transformers / torch / hub, fake `hf`, `ssh`, `rsync`; `run_dryrun.sh`, `run_controller_dryrun.sh`, `run_cont_dryrun.sh` (Amendments 2 and 3) |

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
  tests/test_pod_*.py tests/test_budget.py tests/test_reach_driver.py   # 143 passed, 1 skipped (shellcheck is not installed)
bash dryrun/run_dryrun.sh                            # last line DRYRUN_OK: 69 checks passed
bash dryrun/run_controller_dryrun.sh                 # last line CTL_DRYRUN_OK: 80 checks passed
bash dryrun/run_cont_dryrun.sh                       # last line CONT_DRYRUN_OK: 31 checks passed
bash dryrun/run_reach_dryrun.sh                      # last line REACH_DRYRUN_OK: 20 checks passed
python3 budget.py table; python3 budget.py kv; python3 budget.py extra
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

with stage codes A 10, B 20, C 30, E 40, F 50, D<r> 10 x (10 + r) (r = 1 to 49), ladder waves
L<w> 10 x (60 + w) (w = 1 to 9; Amendment 2 took the never-used D50-D89), T<r> 10 x (100 + r),
plus a part number 1 to 9 (`D1p2`, `Fp1`, `L2p1`); continuation jobs (Amendment 3, no parts) XA 91,
XB 92, XC 93, XD 94, XE 95, XL 97, XT 98; checkpoint codes 0 to 6 from `checkpoints.csv`, and attempt = the
number of earlier launches of that job on this pod; pod_offset is 0 (see below). With attempt
< 100, checkpoint code < 100 and pod offset <= 60 the map is injective (and every seed < 2^31), so no two launches ever share a seed: stage C never repeats stage A or B draws, D rounds
never repeat each other, and a resumed job draws with a new seed. Examples: A on `dpo` 800,100,000;
A on `s2300` 800,100,600; C on `s0750` 800,300,300; D1 on `dpo` 801,100,000; E on `dpo`
800,400,000; F on `s2300` 800,500,600; L1 on `s0100` 806,100,100; XA on `dpo` 800,910,000. A
continuation row keeps the (pid, chunk, i) of the draw it continues, so `math_check.py` checks it
against its pinned cut draw instead (section 12). `math_check.py`
verifies on fetched data that all attempt seeds are distinct and equal this formula, that no
(checkpoint, pid, chunk) repeats across jobs, and that no two responses for the same (checkpoint,
pid) have identical token ids. Separately, record identity: one draw per request (`--chunk 1`),
`chunk = 10,000 x stage_code + draw index`, so a chunk id is a draw id and the ranges of different
stages never overlap. For the pre-RL model, stage C uses chunks 300,000-300,031, rounds D1 to D7
use 1,100,000-1,100,031, 1,200,000-1,200,031, ..., 1,700,000-1,700,031 (a part p adds
10,000 x p, e.g. D1p2 from 1,120,000), E 400,000-400,007 and F 500,000-500,015; on s0100 and s0500
the ladder waves use 6,100,000-6,100,031 (L1) to 6,900,000-6,900,031 (L9); `i` is always 0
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
| first tick (ladder on, not finished) | `math_pod.sh hold rp-mp2 add s0100 s0500` (a push, then `meta/hold_weights` on the pod): no queue cleanup deletes them (`WEIGHTS_HOLD_ADD`) |
| `qC0` DONE, `C/s0100` and `C/s0500` DONE | ladder (Amendment 2, section 12.1): fetch and grade them; `analyze.py ladder --next` when an input changed; each non-empty list runs as wave `L<w>` on lane 0 (`LADDER_WAVE`); an empty list waits for stage D (`LADDER_WAIT`) and ends the ladder once D is finished (`LADDER_DONE`, holds released); a wave whose projected cost would take the spend past `--extra-budget-stop` ($390) is not started (`LADDER_DECLINED_BUDGET`); a ladder error stops only the ladder (`LADDER_HALT`) |
| every C job DONE, D finished or stopped, the ladder finished or stopped | `fetch C` (FETCH_OK), `CONTROLLER_DONE`, exit 0 |

```bash
cd $W
export MP_DATA=/scratch/cowifornia/nd-rl/olmo_elicit/math_passk
python3 pod/controller.py start  --alias rp-mp2 --pod-created 2026-12-08T20:44:15Z --max-num-seqs 32 \
    --grade-py /scratch/cowifornia/nd-rl/olmo_math/venv_grade_math/bin/python \
    --d-budget-stop 350 --budget-warn 350 --extra-budget-stop 390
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
`--labels FILE` (R4 reader labels, used when the file exists), `--max-hours` (120),
`--extra-budget-stop` (390: no ladder wave if the spend plus its projected cost would pass this),
`--no-ladder` (Amendment 2 off: no holds, no waves). `GPU_MEM_UTIL` and `VOLUME_GB` pass from the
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

## 12. Amendments 2 and 3: the ladder and continuations (written 2026-12-08)

### 12.1 The ladder (Amendment 2): run by the controller

After lane 0's queue `qC0` is DONE (and `C/s0100`, `C/s0500` are DONE, wherever they ran), s0100
draws up to 3 more rounds of 32 per curated problem (cap 128) and s0500 up to 1 (cap 64), as
`analyze.py ladder --next` lists them (lines `checkpoint pid n`; its inputs: stage C of dpo, s0100
and s0500, the graded D rounds, the graded ladder waves, reader labels if `--labels` exists).

- **Why the controller and not a separate script.** One process fetches, grades and analyses
  (at most 2 cores; a second grader beside it would double that); it already holds the graded
  stage-D rounds on which s0100's cap depends and polls anyway, so waiting for stage D needs
  nothing new; one log, one cost projection, one push guard; and the controller has to be
  restarted for the install anyway (section 13). A ladder error stops only the ladder
  (`LADDER_HALT`); stages C and D go on.
- **Waves.** Each non-empty list is one launch, wave `L<w>` (queue `qL<w>` on GPU 0, nothing
  deleted): every problem that may draw now draws one round, s0100 and s0500 are separate jobs
  (`L<w>/s0100`, `L<w>/s0500`; parts `L<w>p<k>` when n differs), so a problem's rounds stay in
  wave order. At most 9 waves (L1-L9; codes 610-690, section 5). The list is computed again only
  when an input changed (a D round or a wave graded, D finished, the labels file); an empty list
  while D runs waits (`LADDER_WAIT`); empty after D finished ends the ladder (`LADDER_DONE`).
  After `D_STOPPED_BUDGET` the ladder still runs: the analysis then uses the pre-RL draws so far
  (a lower bound) for s0100's caps.
- **Weights: holds, no change to `qC0`.** At its first tick the controller runs `math_pod.sh hold
  rp-mp2 add s0100 s0500` (a push, then `meta/hold_weights` on the pod). `qC0` keeps running its
  own copy of `math_queue.sh`, but before every deletion it asks `math_lib.py needed`, which after
  the push answers "hold" for a held checkpoint (`WEIGHTS_KEPT s0500: needed by hold` in its
  `queue.log`). Disk: dpo, s0500 and s0100 are 193 GB of the 250 GB budget (`qC0` prefetches
  nothing after s0100, its last line). Only if rebalance moves both s0100 and s0500 to lane 1
  while `qC0` still samples s0750 can a download find no room (4 x 64.5 GB): it then waits for
  s0750's deletion (`DISK_WAIT`, at most an hour; after that the job fails with rc 6 and the
  controller halts). That needs stage D to end before `qC0` reaches s0500, i.e. pre-RL solving
  every curated problem in stage C: unlikely, since curation picks problems it rarely solves. This works only if the hold reaches the pod before `qC0`
  finishes `C/s0500`: it deletes s0500 right after that job, before it starts `C/s0100` (about
  9:15 am PT on 9 December if the queue ends at 11:30 am). Later than that, the first s0500 wave
  downloads s0500 again (10 to 20 min of lane 0, about $2); nothing else changes. The holds are
  released at `LADDER_DONE` or `LADDER_DECLINED_BUDGET` (`WEIGHTS_HOLD_RELEASE`), not at
  `LADDER_HALT` (decide by hand: `math_pod.sh hold rp-mp2 release s0100 s0500`); a release
  deletes nothing itself (the continuation queue's cleanup does, after their continuations).
- **Budget rule.** Before each wave: the spend so far (pod time x $10.58) plus the wave's
  projected cost (its hours at the measured tokens per draw and tokens per second, x $10.58)
  must not pass `--extra-budget-stop` ($390); otherwise `LADDER_DECLINED_BUDGET` with the rounds
  left, the final ladder analysis with `--budget-stop` (`results/ladder_w<w>_budget_stop/`), and
  the holds released.
- **Files.** `problems/l<w>_<ckpt>.pids`, `graded/L<w>/<ckpt>.jsonl`, `results/ladder_w<w>/`
  (`ladder.json`, `ladder.csv`, `next.txt`), `steps/ladder_*`. Cost: at most 1,536 draws, about
  10 h of lane 0 at stage A's 22,500 tokens and 1,050 tok/s ($54 per GPU-hour price, $108 if the
  other GPU idles), half that if half the problems need every round (`python3 budget.py extra`).

### 12.2 Continuations (Amendment 3): started by hand

`pod/math_cont.py` continues every draw of a finished stage that was cut at the 32,768-token cap
(finish = length): prefix = the prompt ids built by the pinned `sample.py`'s own `prompt_ids()`
(same chat template, tokenizer folder and problem text) followed by the stored generated ids;
temperature and top_p from the same file (1.0, 1.0), no stop strings, `max_tokens` = 65,536 -
prefix - 8, one request per draw, the engine as in `sample.py` but with `max_model_len` 65,536.

- **Refused before any engine starts** (exit 2, `CONT_REFUSED` lines in the sampler log): a
  source job not DONE and complete, or not sampled by the pinned sampler at 1.0 / 1.0, or whose
  problem texts changed since; a cut draw missing or present twice; a row whose ids do not decode
  (as `sample.py` decodes) to exactly its stored text, whose id count is not its `n_tok`, or whose
  finish is not `length`; a source whose `meta.jsonl` chat-template sha256 is not the template's;
  a fresh prompt build that is not stable, does not hold the problem text or does not end with
  `<|im_start|>assistant\n<think>`; a prefix leaving no room. After generation the engine's echo
  of each prompt must equal the prefix (a row with another echo is not written; exit 3).
- **Rows** keep `pid`, `model`, `rev`, `chunk`, `i` of the original draw and add `job`
  (`X<stage>_<ckpt>`), `src_job`, `n_prompt`, `n_prev` (32,768), `n_cont`, `n_tok` (n_prev +
  n_cont, the whole response), `n_ctx`, `max_tokens`, `finish` (`stop`, or `length` when the
  context is full), `text` (the decode of stored + new ids: the whole response, graded by the
  unchanged `grade_math.py`), `text_prev_ok`, `ids_cont`, `seed`.
- **Jobs**: one per (stage, checkpoint): `XA`, `XB`, `XC`, `XD` (every D round and part), `XL`
  (every ladder wave), `XE`, `XT`; stage F (other sampling settings) is not continued. Queue lines
  `X<stage> <ckpt> <pidfile> 0`; `math_queue.sh` runs them through `pod/math_cont.sh`, which has
  `math_job.sh`'s machinery (locks, weights, attempts with new seeds, heartbeat and progress,
  censoring of an interrupted attempt, gzip repair, a count: DONE only when every pinned cut draw
  is continued once). `status`, `tail`, `stop`, `fetch` and `math_check.py` work as for
  sampling jobs; `math_job.sh` is unchanged.
- **vLLM 0.11 and the 65,536-token context.** The checkpoints' config has
  `max_position_embeddings` 65,536 = 8,192 x the YaRN factor 8, which is also the limit vLLM
  derives from the config (for `yarn`: `original_max_position_embeddings` x `factor`), so
  `max_model_len=65536` needs no override. It does not change the KV pool, which is sized by
  `gpu_memory_utilization` after a profiling pass of `max_num_batched_tokens` tokens: 66,884
  blocks, 1,070,144 token-equivalents at 0.92 (section 6). A sequence of length l holds
  l + 3 min(l, 4,112): 77,872 at 65,536, so 13.7 sequences fit at full length and about 20 at the
  average running context (about 40,500: a 33,000-token prefix plus half of 15,000 new tokens).
  `math_cont.sh` uses `MAX_NUM_SEQS=16`: vLLM preempts only while the running sequences average
  more than 54,500 tokens (13 would never preempt, at about 8 % less throughput). Expected: about
  530 tok/s of decoding and about 470 tok/s with each request's prefill of about 33,000 tokens
  (about 4 s of the GPU) included: plan with 450 (350 to 550), against stage A's 1,050
  (`python3 budget.py extra`: a bandwidth model calibrated on stage A).
- **Budget rule.** At every attempt's start `math_cont.sh` computes the spend so far (now -
  `POD_CREATED`, x `PRICE`) plus the job's projected cost (draws still to continue x 15,000 tokens
  / 450 tok/s + 15 min, x `PRICE`, the pod's full hourly price); above `BUDGET_LIMIT` ($390) the
  job is not started: `state/DECLINED`, a `DECLINED_BUDGET` line in its `job.log`, exit 7, and
  the queue goes on with its next line without a retry.
- **Cost** (`python3 budget.py extra`, 15,000 new tokens at 450 tok/s, one GPU at $5.29; twice
  that if the other GPU idles): XA 418 draws 4.4 h $23; XB about 74 draws 1.2 h $6; XC about
  495 draws (7 jobs) 6.3 h $34; XD 316 (central) to 632 draws 3.2 to 6.1 h $17 to $32; XL up to
  283 draws 3.1 h $17. About 17 GPU-hours in all at the central values ($88 with both GPUs busy),
  more than the PREREG's $25 to $45, mostly from C, D and the ladder: the $390 rule ends the tail.

```bash
cd $W
export MP_DATA=/scratch/cowifornia/nd-rl/olmo_elicit/math_passk
export PROBLEMS_DIR=$MP_DATA/controller_rp-mp2/problems   # the controller's pid lists (all, candidates, curated)
# (a) C, D and the ladder: after D_DONE and LADDER_DONE (XD, XL refuse before), on a lane the controller no longer needs
GPUS=0 bash pod/math_pod.sh continue rp-mp2 qX0 C,D,L all
# XC alone may start as soon as C is DONE, on an idle lane (e.g. lane 0 if the ladder has nothing to run)
GPUS=0 bash pod/math_pod.sh continue rp-mp2 qXC C all
# (b) stage A, both models; (c) stage B
GPUS=1 bash pod/math_pod.sh continue rp-mp2 qXA A dpo,s2300
GPUS=1 bash pod/math_pod.sh continue rp-mp2 qXB B dpo,s2300
bash pod/math_pod.sh status rp-mp2 XA                    # state, rows, tok/s; DECLINED if the budget rule said no
bash pod/math_pod.sh fetch rp-mp2 XA/dpo                 # FETCH_OK when DONE and complete
```

`continue` checks the pod first (every source job DONE and complete; D and L need the
controller's `d_done` and `ladder_done` markers, FORCE_CONT=1 overrides) and sets
`MAX_NUM_SEQS=16`, `DELETE_WEIGHTS=1`, `KEEP_WEIGHTS=dpo`, `BUDGET_LIMIT=390`, `PRICE=10.58` and
`POD_CREATED` (from `controller_rp-mp2/settings.json`) unless given. Lines run per checkpoint in
training order (dpo, s0100, s0500, then the later ones, each downloaded again: 64.5 GB, 10 to 20
min, prefetched while the previous one runs). A continuation queue takes its GPU's lock: it does
not start while the controller's queue holds that GPU, and the controller waits while it holds a
lane the controller wants (D rounds on lane 1, ladder waves on lane 0). The controller ignores X
jobs otherwise (not planned, not in its failure checks or its measured tokens per draw).
Grade the continued rows with `grade_math.py` and check them with `analyze.py ext-verify`
(PREREG Amendment 3 analysis).

### 12.3 Checked (2026-12-08, the copy `math_passk_dev/amend2/`)

`tests/test_pod_*.py tests/test_budget.py`: see section 2 for the counts; new
`tests/test_pod_cont.py` (holds; the budget rule; a ladder tag as an ordinary job; a continuation
end to end on the fake vLLM with one draw finishing and one filling the context, rows, seed,
engine settings, math_check; refusal of a row whose ids do not give its text; sources not
finished) and the code test of every tag (`test_pod_ids.py`: L1-L9 and X codes against A, B, C,
D1-D49, E, F, T0-T99 in chunks and seeds). `dryrun/run_cont_dryrun.sh` (31 checks):
continuation of stage A through `math_pod.sh continue`, fetch with md5, math_check,
`grade_math.py` and `analyze.py ext-verify` on the rows, a continuation stopped and resumed
(censoring, new seed), a job declined by the budget rule with the queue going on, refusals, a
hold kept by a deleting queue and released, a ladder wave job. `run_controller_dryrun.sh`: the
ladder in all three scenarios (section 2).

## 13. Install and restart (Amendments 2 and 3)

The running controller's push guard halts it at its next launch if a pushed file changes, so
stop it first, then install, then start it with the new options.

1. Pick a quiet moment: right after a `POLL` line in `controller.log`, not within a few minutes
   of a D round ending (the controller then fetches, grades and launches), and before `qC0`
   finishes `C/s0500` (check `bash pod/math_pod.sh status rp-mp2 C`: `C/s0500 state=RUNNING`),
   so that the hold arrives in time (section 12.1). The pushes themselves are safe at any
   moment: rsync replaces each file by a rename, a running `math_queue.sh` keeps its own copy,
   `math_job.sh` is unchanged, and the new `math_lib.py` answers the running jobs' calls as
   before (only `needed` adds holds, `progress` adds DECLINED).
2. `python3 pod/controller.py stop --alias rp-mp2` and wait for `CONTROLLER_STOPPED` in
   `controller.log` (`status` says not running).
3. Install both agents' files from `/scratch/cowifornia/nd-rl/olmo_elicit/math_passk_dev/amend2/olmo_math_passk_20261208/`
   into `$W` (this agent's: `pod/controller.py`, `pod/math_lib.py`, `pod/math_queue.sh`,
   `pod/math_pod.sh`, `pod/math_check.py`, new `pod/math_cont.py` and `pod/math_cont.sh`,
   `budget.py`, `RUNBOOK.md`, `tests/test_pod_ids.py`, `tests/test_pod_controller.py`,
   `tests/test_budget.py`, new `tests/test_pod_cont.py`, `dryrun/run_controller_dryrun.sh`,
   `dryrun/run_dryrun.sh`, new `dryrun/run_cont_dryrun.sh`, `dryrun/stubs/vllm/__init__.py`,
   `dryrun/stubs/transformers/__init__.py`), then run the tests of section 2.
4. Start it (section 11's command, with `--d-budget-stop 350 --budget-warn 350
   --extra-budget-stop 390`). Within a minute `controller.log` shows `GRADER_SELFTEST_OK`,
   `CONTROLLER_START` and `WEIGHTS_HOLD_ADD s0100 s0500` (the push of the new pod files comes
   with it); `bash pod/math_pod.sh hold rp-mp2 list` prints `s0100 s0500`.

## 14. Amendment 4: the reach test (written 2026-12-09, after CONTROLLER_DONE, by hand)

### 14.1 The driver as it is (no pod file changes)

- **Tags.** On stage E the part is the round: `E` (code 40, 32 draws), `Ep1` (41, 32), `Ep2` (42,
  64), `Ep3` (43, 128) of the drawing model, `Ep4` (44, 32) of the other model (the solver
  round). Forward: `E`-`Ep3` on dpo, `Ep4` on s2300; reverse: `E`-`Ep3` on s2300, `Ep4` on dpo.
  Each (tag, checkpoint) is one job, run once. Chunks 400,000-400,031, 410,000-410,031,
  420,000-420,063, 430,000-430,127, 440,000-440,031 (no other stage comes near them). Seeds:
  800,400,000 + 10,000 x round + 100 x checkpoint code + attempt (Ep3 s2300 800,430,600).
  `tests/test_pod_ids.py` checks all of this against every other tag.
- **Sampling.** Every E tag samples with the RL settings (temperature 1.0, top_p 1.0, the pinned
  `sample.py`, the 32,768-token cap); `SAMPLING=eval` is refused.
- **Weights.** reach.py holds dpo and s2300 on the pod (`math_pod.sh hold rp-mp2 add dpo s2300`),
  and its queues run with `DELETE_WEIGHTS=0`. Run that hold yourself before the first
  continuation queue: a continuation queue with `DELETE_WEIGHTS=1` would otherwise delete s2300
  after its last s2300 line. Disk: dpo + s2300 = 129 GB held; a later continuation queue on
  other checkpoints then has room for one more checkpoint (no prefetch).
- **Fetch, math_check, continuations.** `fetch rp-mp2 Ep2/dpo` and `math_check.py` work as for
  every stage. `XE` continues every E-family job of a checkpoint (E-Ep3 and Ep4) on its pid
  list: use `CONT_PIDS=reach_all.pids` (written by reach.py: both sets). Checked in
  `tests/test_pod_cont.py` (E, Ep1, Ep2 on one pid list with other draw counts, then XE).

### 14.2 reach.py: one round after the other in each direction

`reach.py` (in `$W`, not in `pod/`: it is not pushed and not in the controller's push guard)
runs on serrano. One pass, in each direction: fetches and grades a finished round, asks
`analyze.py reach --next` for the next one, and starts it on the direction's GPU as its own
queue (`reach_<f|r>_<tag>_<ckpt>`, `MAX_NUM_SEQS=32`, `DELETE_WEIGHTS=0`). It applies the $390
rule to each round (spend so far + its hours x $10.58; a declined round ends that direction, cut
short by the budget). It waits while any queue holds the GPU and never appends to a
continuation queue (`MAX_NUM_SEQS=16` there). When both directions are over it saves the final
reading in `reach_rp-mp2/results/final/`. It refuses to run without `CONTROLLER_DONE` in
`controller.log` (`--before-controller-done` overrides) and never deletes, stops or kills
anything. A failed round stops only its direction (`REACH_HALT` with the `math_pod.sh start`
command that resumes the job); run reach.py again after that.

```bash
cd $W
export MP_DATA=/scratch/cowifornia/nd-rl/olmo_elicit/math_passk
python3 reach.py step --alias rp-mp2 --forward-gpu 1 --reverse-gpu 0 --dry-run   # what it would do
setsid nohup python3 reach.py step --alias rp-mp2 --forward-gpu 1 --reverse-gpu 0 --follow 600 \
    >> $MP_DATA/reach_rp-mp2/follow.out 2>&1 < /dev/null &                           # every 10 min until done
python3 reach.py status --alias rp-mp2                                            # rounds so far, last log lines
touch $MP_DATA/reach_rp-mp2/STOP                                                   # ends --follow after its pass
```

Log: `reach_rp-mp2/reach.log` (`REACH_ROUND`, `REACH_WAIT`, `REACH_DONE`,
`REACH_DECLINED_BUDGET`, `REACH_HALT`, `REACH_FINISHED`). Keep `math_pod.sh watch` running
beside it.

### 14.3 Two-lane schedule after CONTROLLER_DONE (central guess)

Assumptions: CONTROLLER_DONE at 21 pod-hours ($222). Sampling runs at 920 tok/s per GPU (stages
B and C at `MAX_NUM_SEQS` 32: 911-918, measured as generated tokens over sampling time). Draws
are 27,800 tokens for dpo on the forward problems and 26,400 for s2300 on the reverse problems
(stages A and B). Continuations are 15,000 tokens at 450 tok/s, plus 0.25 h a job. Cut draws to
continue: XA dpo 267, XA s2300 151, XC dpo 61, XD dpo about 16, XC s2300 about 45. The success
rates on these problems are unknown. If they spread evenly over 0-20 %, 72 %, 53 % and 37 % of
the problems are still drawing after E, Ep1 and Ep2.

| lane | from CONTROLLER_DONE |
|---|---|
| GPU 1 | forward: E 20 x 32 (5.6 h), Ep1 about 15 x 32 (4.1 h), Ep2 about 11 x 64 (6.0 h; starts at +9.8 h with $325 spent: $388 projected) |
| GPU 0 | `continue qXa A,C,D dpo,s2300` (XA dpo, XC dpo, XD dpo, XA s2300, XC s2300: 6.2 h), then reverse: E 14 x 32 (3.8 h), Ep1 about 10 x 32 (2.8 h) |

The rule then declines reverse Ep2 ($359 + $43) and forward Ep3 ($389 + $87). The pod's work
ends at about +15.7 h: **$389**. What does not fit is Ep3 in both directions (14 GPU-h),
reverse Ep2 (4 h), the solver rounds (they come only after the drawing ends; after a budget
stop the analysis lists none) and (d) (XC of the other checkpoints about 260 cut draws, 3 h;
XE about 900 cut draws after these rounds, 8 h: E-family draws are cut 29-36 % of the time).

The other order, (a) on both lanes first and then forward on GPU 1 and reverse on GPU 0, gives
less forward depth for less money: forward stops at E + Ep1 (Ep2 declined at +12.1 h: $350 +
$63), reverse gets E-Ep2, and the total is $377.

My cut: drop Ep3 and (d) and keep (a) whole. Run the forward set from CONTROLLER_DONE on GPU 1
beside (a) on GPU 0. Forward Ep2 then just fits; if it is declined, the forward set ends at 64
draws. To move forward Ep2 safely under the line, move XA (stage A continuations, the least
informative) into (d): that saves 4.4 GPU-h.

```bash
bash pod/math_pod.sh hold rp-mp2 add dpo s2300
GPUS=0 bash pod/math_pod.sh continue rp-mp2 qXa A,C,D dpo,s2300
# then reach.py with --forward-gpu 1 --reverse-gpu 0 --follow 600 (14.2); the reverse round waits for qXa
# (d), only if money is left: CONT_PIDS=reach_all.pids GPUS=<free> bash pod/math_pod.sh continue rp-mp2 qXE E dpo,s2300
```

### 14.4 The controller's cost projection

Right after a job ended, the projection used the median of the last-reported rates of running
and finished jobs. A finished job's last rate is its tail (a few long draws left: 222-324
tok/s), so the projected totals were $700-1,000. `measures()` now takes generated tokens over
sampling time: the engine's token counter of each finished or running sampling job's last
attempt, from engine ready to its DONE marker or to now. Jobs under 5 minutes are left out, and
so are continuations. Before any job has counters it falls back to the running jobs' attempt
rates. The ladder's budget rule uses the same numbers. The live `math_lib.py` status already
reports these counters.

### 14.5 Checked (2026-12-09, the copy `math_passk_dev/amend4/`) and install

Checked: `tests/test_pod_ids.py` (the Amendment 4 tags against every other tag; RL settings),
`tests/test_pod_cont.py` (E, Ep1, Ep2 as parts on one pid list, then XE), `tests/test_pod_controller.py`
(the rate), `tests/test_reach_driver.py` (refusal before CONTROLLER_DONE, lanes, budget rule,
waiting, halts, never twice, the measured rate) and `dryrun/run_reach_dryrun.sh` (20 checks: the
whole test on a fake pod with the real `analyze.py`, `grade_math.py`, holds, XE over
`reach_all.pids`, and a budget stop); `run_controller_dryrun.sh` again (80 checks). On the
fetched live jobs the new rate is 1,011 tok/s (A at 40 sequences, B, C, D1); the old median was 220.

Install after CONTROLLER_DONE (the controller has exited; installing `pod/controller.py` earlier
makes the running controller's push guard halt it at its next launch): copy `reach.py`,
`pod/controller.py`, `RUNBOOK.md`, `tests/test_pod_ids.py`, `tests/test_pod_cont.py`,
`tests/test_pod_controller.py`, `tests/test_reach_driver.py`, `dryrun/run_reach_dryrun.sh`,
`dryrun/ctl_stubs/vllm/__init__.py` from the copy into `$W`, run the tests of section 2, then
14.3's commands. Only `pod/controller.py` is a pushed file (it runs on serrano).
