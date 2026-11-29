---
written_on: 2026-11-28
written_by: agent:claude
---

# Launch plan for the Apply → Apply recovery experiment

Training has not started. Design as revised 2026-11-29: the holdout drops the 2,915 chain proofs and adds nothing; the control is Dan's existing best-cap12 model, whose Stage-1 and T1 ladder checkpoints (seeds 0–2) are read on the panel without retraining; panel k = 128; the replay-only continuation is included. The [paired-seed runner](../../../code/strategy-decomposition/run_chain.py) implements the commands below with the pinned fork, a frozen replay order and per-attempt scoring. One pod runs one seed: the holdout Stage-1, the round-zero readouts of both arms (the control's from Dan's checkpoint file), the gate, the holdout ladder, the replay-only continuation, and the readouts of Dan's eight ladder checkpoints. Seeds 0, 1 and 2 run independently. The runner implements this as of 2026-11-29: the control arm is never trained (`control_arm` reads `inputs/control/control.json`, verifies each checkpoint's sha256 and reads them on the panel), the holdout Stage-1 uses `--best_steps` equal to the control's realised steps, every readout uses `--k 128`, and the bundle carries Dan's 27 checkpoints plus `control.json` (1.0 GB, 266 files). Order on the pod: control round zero, holdout Stage-1 and round zero, gate, holdout ladder with per-round readouts, Dan's eight ladder checkpoints on the panel, then the replay-only continuation. Complete registration and budget approval before launching.

## Local preparation

From the repository root, reproduce the encoded overlap audit and assemble the upload directory. The bundle contains the fork’s committed Python sources, the model inputs, Dan's control checkpoints with `control.json` (from `~/.cache/nd-rl/kaggle_dataset/ckpts/`, override with `--control-dir`), the panel readout and the runner. It excludes sealed textbook items. The packer checks the frozen input hashes and the control run's metadata (recipe, 155,000 records, K12 replay, seed).

```sh
ART=experiments/strategy-decomposition/chain-recovery/artifacts/k12-drop-s0
SRC=code/strategy-decomposition
code/.venv/bin/python "$SRC/encoded_overlap.py" \
  --control data/pretrain_data/dan/train_k12.jsonl.gz \
  --compare "$ART/holdout_k12.jsonl.gz" "$ART"/replay_s*.jsonl
code/.venv/bin/python "$SRC/runpod/bundle.py" "$ART/pod-bundle"
```

## Deployment

Create the pod with the chain harness, one pod per paired seed. The Runpod Secret `NDRL_SECRET` (created 2026-11-29 UTC) holds the Hugging Face token; `up.sh` references it by placeholder, so no credential crosses SSH. It prints the pod id, appends a START line to `docs/strategy-decomposition/spend.md`, and with `--dry-run` only prints the create command.

```sh
POD_ID=$(sh code/strategy-decomposition/runpod/up.sh "$SESSION" "$SEED" 22)   # 22 h estimate -> ND_DEADLINE 44 h out
```

The template is `runpod-torch-v280` (Ubuntu 24.04, Python 3.12, `/workspace` 50 GB). Then run the uploader from the laptop. It prints the content-addressed remote bundle directory and verifies every file after transfer.

```sh
bash code/strategy-decomposition/runpod/push.sh "$POD_ID" "$ART/pod-bundle"
```

On that pod, set `BUNDLE` to the printed directory. `up.sh` already placed `ND_SESSION`, `ND_BUCKET`, `ND_DEADLINE` (the absolute UTC deadline for **both** sequential ladders and any replay control), `CHAIN_USD_PER_HOUR` and the bucket-write token in the pod's environment; `RUNPOD_API_KEY` is the pod-scoped key Runpod injects. The worker reads them from PID 1 when the SSH shell lacks them. Reconcile provider billing separately. Run the ten-minute smoke test first; it exercises setup, CUDA, Lean, a 60-second Stage-1 through the exposure-accounting driver, a k = 2 panel readout, one bucket sync and a read of the pod through the pod-scoped key, and terminates nothing.

```sh
bash "$BUNDLE/code/strategy-decomposition/runpod/smoke.sh"
```

With the replay-only comparison separately budgeted, launch one paired seed as follows.

```sh
nohup bash "$BUNDLE/code/strategy-decomposition/runpod/worker.sh" 0 --replay-only \
  > /workspace/chain-seed0.log 2>&1 < /dev/null &
```

Omit `--replay-only` for the two-arm protocol. The worker installs Lean 4.36.0 and checks CUDA, syncs to `$ND_BUCKET/chain-recovery/$ND_SESSION/s0` after each readout, bounds the job by the deadline, then makes a bounded final upload and requests termination of its own pod. Monitor the first GPU smoke test and verify termination from the laptop. The private destination, credentials, GPU execution and termination have not been tested by this implementation. If the terminal upload fails, the worker still attempts termination at the budget deadline and earlier syncs provide recovery points.

The runner records the commands, checkpoint hashes, checked attempts, exposure counts, per-round metrics and paired recovery summary. An interrupted run can continue with the same bundle, configuration and output directory. To resume on another pod, restore the synced output directory to the same session/seed path before starting. Completed training phases are recognized by their accounting and round markers. Preserve the raw attempts and their Lean sidecars together.

From the laptop, at any time: `sh code/strategy-decomposition/runpod/pull.sh "$SESSION"` pulls `s{0,1,2}` (and `smoke`) from the bucket into `~/.cache/nd-rl/chain-recovery/$SESSION/`; `sh code/strategy-decomposition/runpod/down.sh "$POD_ID"` is the backstop if a pod this harness created is still listed, and writes the END spend line.

## Inputs

| Arm | Stage-1 data | Rows | Hash |
| --- | --- | ---: | --- |
| full (control) | Dan's K12 `data/kh/train_k12.jsonl`; not trained here: the control checkpoints are Dan's `stage1_best12_s{0,1,2}_b1200.pt` and `la_T1_best12_s{s}_r{1..8}.pt` (cached in `~/.cache/nd-rl/kaggle_dataset/ckpts/`, published on his bucket) | 155,000 | md5 of the uncompressed file `800b5486ba373a060c37218bec7fa8d3`; Stage-1 s0 checkpoint md5 `9c436c35fa462a4124043bd1d8473ab7`, local copies agree |
| holdout | `$ART/holdout_k12.jsonl.gz`: K12 minus its 2,915 exposed rows, K12 order, nothing added | 152,085 | sha256 and uncompressed md5 in `manifest.json` → `files` |
| both, replay per seed s | `$ART/replay_s{s}.jsonl` | 20,000 | sha256 in `manifest.json` → `files` |
| both, evaluation | `$ART/panel.jsonl` | 256 | sha256 in `manifest.json` → `files` |

The holdout file is K12 without its 2,915 exposed rows (indices in `manifest.json` → `dropped_rows`); the replay draws come from the 152,085 kept rows. The
replay files are the holdout ladder's supplied rows, the same 20,000 every round; the control's historical ladder drew its own replay from K12. The RL targets are Dan's `data/ladder/rl_targets.jsonl`
(4,495 prompts), the transfer and held-out readouts his `data/ladder/transfer.jsonl` and `data/heldout.jsonl`.

## Commands used by the runner

The following commands describe the model operations. Use the paired-seed worker above for a registered trajectory. It also preserves replay order, accounts for the batches the model actually saw and saves a post-update readout for each checkpoint.

### Stage 1 (three holdout runs, one A40 each)

```sh
# seed in {0, 1, 2}; DATA = holdout_k12.jsonl (gunzipped); STEPS = Dan's realised step count for that seed: 23951 / 23987 / 24123
python3 state_train.py --recipe best --mode lean_staten --cap 12 --best_steps $STEPS --seed $SEED \
    --data $DATA --heldout data/heldout.jsonl --out ckpts/cr/stage1_holdout_s${SEED}.pt
```

Defaults the recipe fixes: 6 × 384 Peri-LN, Muon + AdamW, MTP weight 0.3, token budget 128 × 144 per step
(`state_train.py --recipe best`, numbers.md § best-state). The control is not trained: Dan's `stage1_best12_s${SEED}_b1200.pt` is the
full arm's Stage-1 checkpoint. His runs used `--budget_secs 1200` and realised 23,951 / 23,987 / 24,123 steps for seeds
0 / 1 / 2 (`numbers.md`, compute table); `--best_steps` gives the holdout the same schedule length on a different GPU, and
the same `--seed` pairs the initialisation. Record the realised steps, tokens and the per-rule action counts of the batches
presented (the script's run record), and the sha256 of `$DATA` as read on the pod.

## Round-zero readout (before any RL)

```sh
export ND_PANEL_SET=$ART/panel.jsonl
python3 code/divergence/state_visit.py sample --ckpt ckpts/cr/stage1_${ARM}_s${SEED}.pt --sets panel \
    --k 128 --temperature 1.0 --seed 1000 --batch 2048 --max_action 256 --max_steps 48 --device cuda \
    --out artifacts/cr/panel_${ARM}_s${SEED}_r0.jsonl
python3 code/divergence/state_visit.py lean --in artifacts/cr/panel_${ARM}_s${SEED}_r0.jsonl \
    --out artifacts/cr/panel_${ARM}_s${SEED}_r0.jsonl.lean.json
python3 code/strategy-decomposition/panel_report.py score --panel "$ART/panel.jsonl" \
    --rollout "artifacts/cr/panel_${ARM}_s${SEED}_r0.jsonl" --checkpoint "ckpts/cr/stage1_${ARM}_s${SEED}.pt" \
    --arm "$ARM" --seed "$SEED" --round 0 --training-rollouts 0 --updates "$REALIZED_STAGE1_UPDATES" --k 128
# control: --ckpt inputs/control/stage1_best12_s${SEED}_b1200.pt and, per round, inputs/control/la_T1_best12_s${SEED}_r${r}.pt;
#          --updates from inputs/control/control.json (Stage-1 steps 23951 / 23987 / 24123, then +600 per round)
```

`state_visit.py sample` writes one record per attempt with the model's actions and the environment's name offset;
`lean` adds Lean's verdict per attempt; `score.py` replays each attempt through the pinned environment and
reports role frequencies. The panel reporter computes the strategy-use rate, solve rate and pass@32 per problem, per reference role and overall. Use the same
`--seed` for both arms (paired evaluation seeds).

**Gate (default I will follow unless told otherwise, see questions.md):** run the ladders only if the
holdout arm's round-zero rate is above zero and below 80% of its paired full arm's rate. A holdout rate of zero
predicts no acquisition (Dan's Run 2); a crossing at round zero needs no ladder.

## T1 ladder (holdout arm, per seed) with clean frozen replay

```sh
python3 state_ladder_ei.py --init ckpts/cr/stage1_${ARM}_s${SEED}.pt --name cr_T1_${ARM}_s${SEED} --seed $SEED \
    --batch 2048 --train $ART/replay_s${SEED}.jsonl --retain 20000 \
    --targets data/ladder/rl_targets.jsonl --transfer data/ladder/transfer.jsonl --heldout data/heldout.jsonl
```

Defaults kept: 8 rounds, k 32, T 0.8, `max_action` 256, `max_steps` 48, `ft_steps` 600, `ft_lr` 3e-4,
`ft_recs` 128, `max_per_thm` 4, `rl_weight` 4. With `--retain 20000` and a 20,000-row `--train` file the ladder's
`rng.sample` takes the whole replay file every round, so the holdout sees the same supplied examples every round. The control's ladder is Dan's historical
`la_T1_best12_s${SEED}` (replay drawn from K12 itself, about 376 chain proofs per round); read its `_r{1..8}.pt` on the panel. The runner also restores their frozen order and preserves the ladder’s RNG state across round boundaries. The ladder
saves `ckpts/se/ladder/cr_T1_${ARM}_s${SEED}_r{r}.pt` after each round's update; read the panel on **those**
checkpoints (the ladder's own in-round transfer readout precedes the update).

## Replay-only continuation (holdout arm, per seed)

The ladder skips its update when a round finds no accepted proof, so `--rl_weight 0` does not give a replay-only
run. Reproduce the update schedule directly: eight successive fine-tuning calls on the replay file, each starting
from the previous checkpoint, with the ladder's fine-tuning arguments.

```sh
CKPT=ckpts/cr/stage1_holdout_s${SEED}.pt
for r in 1 2 3 4 5 6 7 8; do
  python3 state_train.py --data $ART/replay_s${SEED}.jsonl --init $CKPT --steps 600 --lr 3e-4 --min_lr 3e-5 \
      --warmup 50 --cap 0 --recs 128 --seed $SEED --log_every 200 --out ckpts/cr/replay_holdout_s${SEED}_r${r}.pt
  CKPT=ckpts/cr/replay_holdout_s${SEED}_r${r}.pt
done
```

Read the panel on each replay checkpoint exactly as above. If the holdout ladder skips a round’s update, the runner also skips that replay-only update.

## Per-round panel readout

Same three commands as the round-zero readout with `--ckpt` set to the round-r checkpoint and
`_r${r}` in the output names. Keep every attempt record; the scorer averages 128 attempts per problem and then
over the 256 problems, per stratum and pooled.

## Budget

Revised 2026-11-29 (Dan's measured A40 rates, log 2026-11-28): three holdout Stage-1 runs (≈ 22 min each), three
ladders (7.2–8.5 h each), three replay-only continuations (1.2–2.2 h each) and 78 panel readouts of 32,768 attempts
(≈ 7.5–9.5 min each, Dan's nine control checkpoints per seed included): 36–45 A40-hours ≈ $21–27 at $0.59/h,
13.5–15 h per pod with three pods in parallel. The gate stage (holdout Stage-1 plus both round-zero readouts) is
≈ 40 min per pod. Time one readout in the smoke test before registering the total.
