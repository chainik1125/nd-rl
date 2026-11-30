---
written_on: 2026-11-18
written_by: agent:codex
---

# Workstream log

## 2026-11-18 — setup and CPU validation

Opened the workstream on `charles/main` from `103b5d38`. The [plan](plan.md) defines the catalogue and the [first proposal](../../experiments/strategy-decomposition/chain-recovery/proposal.md) defines the recovery endpoint. The generator's first depth-two substitution pool ran out of distinct classical-reductio instances at the pilot quota. Allowing substitutions up to depth three provided enough distinct theorem classes.

Reproduction from the repository root uses a fresh output path.

```sh
code/.venv/bin/python code/strategy-decomposition/build.py \
  --holdout forward_chain --per-family 256 --seed 0 \
  --out experiments/strategy-decomposition/chain-recovery/artifacts/forward-chain-s0
code/.venv/bin/python -m pytest -q -c code/pyproject.toml code/strategy-decomposition/test_strategy_decomposition.py
```

At data seed 0, Lean 4.36.0 accepted all 8,704 distinct reference certificates. A second pass over the serialized files counted 256 forward chains among 2,816 full-arm proofs and zero among 2,816 ablated-arm proofs. RL and evaluation each have 2,816 prompts. Their theorem classes are disjoint from each other and from both supervised arms under the repository's curry-aware keys. See the [data manifest](../../experiments/strategy-decomposition/chain-recovery/data-manifest.json) for hashes and distributions.

The local fork's Stage-1 loader (`0c492902`, `state_train.load`, `lean_staten`, cap 12) decomposed all 2,816 references in each of full, drop and eval with zero skips on these prompt/proof pairs. The regressions exercise all eleven holdouts, a strategy embedded inside a differently labelled generator, and a valid citation pattern in a dead branch of the proof. Targeted tests, Ruff lint and formatting checks passed. The repository-wide check stopped on existing Ruff errors elsewhere in the tree.

Next is to register the paired training config, including the replay file, per-seed compute cap and checkpoint schedule. No model-training budget has been spent. The first empirical question is whether forward chaining is already present in the ablated model at round zero.

## 2026-11-18 — workstream layout

Moved the build instructions into [notes.md](notes.md), the regression tests alongside the generator code, and the existing data build into the chain-recovery experiment’s ignored artifacts directory. The shared test suite discovers the tests through a symlink. The paired training config and compute budget remain open.

## 2026-11-19 — complete decomposition before training

The [two-layer factorization](decomposition.md) gives every written inference a unique owner under an explicit partition rule. Checked the inverse on the full K12 training file and saved the [signature inventory](../../experiments/strategy-decomposition/k12-factorization/counts.json). Added regressions for repeated citations, shared intermediates, discharge, two branches and application argument order. The earlier chain-recovery pools use edge-based labels. Selecting the canonical holdout and quantifying residual local-edge exposure come before training.

## 2026-11-19 — forward-chain feasibility check

Rescanned the written proofs in the [pilot pools](../../experiments/strategy-decomposition/chain-recovery/data-manifest.json) at data seed 0 using the canonical factorizer and the reiteration-transparent edge detector. Of 2,816 proofs per split, 256 full-arm proofs, zero drop-arm proofs and 256 evaluation proofs contain the exact forward-chain generator. The broader forward-chain edge has the same counts on these files. The full and drop inventories of distinct signatures differ by exactly one member, `IMPE(_,IMPE)`, present only in full. Refilling still changes signature frequencies. On the 155,000 K12 training proofs, 315 contain the exact block, while another 2,176 contain the edge without the block. Removing only those 315 from K12 leaves substantial direct exposure.

The synthetic pair supports a clean first test. The unresolved quantity is each frozen Stage-1 model's exact-signature success rate on held-out prompts. Measure that before assigning a recovery budget. No training was run.

## 2026-11-21 — compute estimate for one omitted generator

For two 9.56M arms and three paired seeds, Dan's actual cap-12 accounting is the timing reference. His Stage-1 + eight T1 rounds + readouts took 9.94–11.85 A40-hours per seed including some aborted attempts. Applying that range to six jobs gives roughly 60–72 A40-hours, or $35–43 at the project's $0.59/hour planning rate. Our synthetic panel has a different sampling and evaluation workload. A one-seed full/drop Stage-1 pair and round-zero readout would establish the deficit before spending on the ladders. Source: local fork, `numbers.md`, “Compute per arm and seed,” best-cap12 seeds 0–2.

Dan's OLMo 7B and 32B pilots evaluated published checkpoints. To control the entire training history, a proof-only run from scratch needs a specified token budget. As a scale illustration, at one billion training tokens per run, a two-size 7B/32B, full/drop, one-seed design extrapolates to about 428 H100-hours before RL at Ai2's achieved pretraining rates. Short synthetic runs need a throughput measurement. Repeating the original six-trillion-token pretraining budgets instead gives about 2.57 million H100-hours for the same four runs. See [Ai2's compute accounting, Table 4](https://arxiv.org/abs/2605.01158). No compute was rented.

## 2026-11-21 — 9.56M pilot design

Updated the [pilot proposal](../../experiments/strategy-decomposition/chain-recovery/proposal.md) for Dan’s 9.56M model. The first measurement is a frozen full/holdout pair at seed 0. The primary strategy score uses the exact canonical block on the conclusion’s dependency path. The broader edge and ordinary solve rate are secondary measures. Verified the two data files share 2,560 prompts and their reference-length histograms match. No training was launched.

## 2026-11-25 — fidelity to Dan's cap-12 run

Checked Dan's best-state run record and saved T1 arguments against the local files. The decompressed K12 corpus has 155,000 rows and MD5 `800b5486ba373a060c37218bec7fa8d3`, matching his published prefix. His actual ladder used 4,495 prompts (143,840 target attempts per round), 600 update steps per round, and up to 20,000 supervised replay records from the Stage-1 file. The 2,816-proof synthetic pilot changes both the supervised pool and target mixture relative to Dan. It is a separate design.

For the closest K12-based comparison, retain original K12 in the control and replace the 2,491 broad forward-chain exposures in the treatment with audited clean rows matched by reference length. A Stage-1-only causal comparison needs the same supervised RL replay in both arms. Using Dan's original replay in both permits supervised re-exposure; using identical method-free replay in both changes that part of his recipe but makes recovery without supplied chain demonstrations measurable. A faithful historical control and the matched clean-replay pair can be retained as separate comparisons. The historical ladder args record a null Git SHA. The wall-clock schedule and historical artifacts permit protocol reproduction, with bitwise matching unverified. No run launched.

## 2026-11-25 — other candidate holdouts

Scanned all K12 written proofs for alternative citation patterns, following reiterations and counting each proof once per strategy. Added the broad removal counts alongside the canonical counts in the [strategy catalogue](decomposition.md#candidate-strategy-holdouts-in-k12). Pair-then-apply and applications in both branches of a case split have exposure close to forward chaining. Their round-zero difficulty and recovery curves remain open.

## 2026-11-26 — candidate coverage

Rescanned all 155,000 K12 proofs, counted the distinct broad candidates per proof, and checked that the seven individual counts matched the previous audit. The [coverage table](decomposition.md#coverage-of-the-seven-candidates) gives mutually exclusive proof counts alongside the per-holdout rates.

## 2026-11-26 — generator granularity

Checked sparsity and case-split variants in the K12 occurrence inventory. Documented a [compact alternative](decomposition.md#a-compact-vocabulary-for-ablations) with seven named composite generators and singleton expansion elsewhere. This is a proposed vocabulary choice for the ablation.

## 2026-11-26 — compact decomposition coverage

All 155,000 written K12 proofs (1,084,995 lines) round-tripped exactly using the 22 types. 25,961 proofs (16.75%) contain at least one of the seven canonical composite blocks. The remaining 129,039 (83.25%) decompose entirely into individual steps. Lint and the four existing workstream tests passed. [Compact audit counts](../../experiments/strategy-decomposition/k12-factorization/compact-counts.json)

## 2026-11-26 — recursive proof methods

The [new strategy grammar](proof-methods.md) covers the whole propositional calculus with six recursive reasoning families and a fact-reference base case. The full-file audit reconstructed all K12 proofs, partitioned conclusions by method, and distinguished the 26,391 one-inference goals from the 128,609 genuinely compositional goals. Holdouts can select internal relationships throughout these plans. No model training ran.

## 2026-11-26 — six-family decomposition and K12 recovery proposal

Promoted the six recursive families to the main decomposition page and recorded how they were chosen from the twelve logical rules. Revised the forward-chain proposal to use the original K12 control, 2,491 clean replacements, the same supplied replay in both arms, and a conclusion-dependent forward-chain score. The old synthetic pools and two-layer inventory remain documented as earlier work.

Reran the recursive decomposer on the full K12 file. Its output matched the saved method-counts JSON exactly. Checked the workstream links and anchors, table counts and rollout arithmetic. The replacement pool, replay draws, fresh-panel overlap audit and registration are pending. No model training ran.

## 2026-11-27 — one composition type per family pair

Defined composition types on individual logical citations using the producer and consumer families. The full K12 audit assigns all 377,040 citations to 34 occupied cells. Apply → Apply occurs 2,977 times in 2,915 distinct demonstrations. A separate scan of raw application citations confirmed 2,488 argument-only proofs, 424 function-only proofs, three with both roles, and 152,085 with neither. Eight workstream tests passed, including a case where both inputs have the same family pair and the consuming step is unused.

Updated the proposal to hold out the whole type and to use a balanced evaluation panel. Building the matched replacements and auditing the evaluation splits remain pending. No model training ran. [Composition audit](../../experiments/strategy-decomposition/k12-factorization/composition-counts.json)

## 2026-11-27 — token lengths of example compositions

Instantiated four generator templates with atomic P, Q and R and counted the two participating inference lines in both the written ND format and Dan’s canonical lean_staten state/action encoding. With one EOS per action, forward chaining used 18 action tokens, curried application 22, forming a pair and applying an implication 25, and clash followed by explosion 18. These are example lengths. A state observation precedes each action. The K12 replacement and evaluation audits remain pending.

## 2026-11-27 — token costs across the full decomposition

Counted full and stripped action tokens by rule, family, region and citation type across all 155,000 K12 proofs. Reproduced all 377,040 family-pair occurrence counts and all six region totals. Checked the action totals against Dan’s canonical encoder on 515 systematically sampled proofs covering every rule. The main decomposition page now includes the family and composition tables, token cost per premise reference and variable occurrence, and the treatment of branch actions. No training ran. [Token-length audit](../../experiments/strategy-decomposition/k12-factorization/token-lengths.json)

## 2026-11-27 — interpreting the recovery endpoint

Clarified how to score the input role actually used in an accepted proof independently of the reference prompt’s role. The pooled Apply → Apply endpoint and its round-zero comparison remain as specified. Confirmed the K12 input, rule mapping, parser, and composition and token-length audit files. The replacement pool and sealed evaluation splits still await preparation.

## 2026-11-27 — one strategy per complete proof

Added a single whole-proof label determined by the concluding inference after resolving reiterations. Concluding applications split into Apply → Apply and other application. A full K12 scan and a second direct scan of the raw inference lines agreed on all class sizes and written exposure by class. Of 155,000 proofs, 251 end with Apply → Apply and 2,664 show it inside another whole-proof class. Nine tests passed. Updated the proposal to score the target class and retain the stricter training-exposure filter. Pool construction and model-output evaluation remain pending. [Class counts](../../experiments/strategy-decomposition/k12-factorization/proof-classes.json)

## 2026-11-28 — strategies used in succession

Updated the decomposition and chain-recovery proposal to count all strategy dependencies contributing to a proof’s conclusion. The concluding inference remains a descriptive statistic. Reran the full K12 audit. Of 155,000 proofs, 95,728 use at least two distinct family-pair types in deriving the conclusion. All 2,915 proofs with written Apply → Apply exposure use it on a conclusion path. Nine workstream tests passed, including an embedded chain and an unused chain. The replacement pool and evaluation on actual model outputs remain pending. [Composition audit](../../experiments/strategy-decomposition/k12-factorization/composition-counts.json)

## 2026-11-28 — independent review of chain-recovery

A fresh-context reviewer examined the draft and the historical training and evaluation code. Replayed a paired example in the canonical state encoder: deriving Q by application or by projection produces identical observed state and action tokens at the next application. The written-proof holdout therefore controls demonstrations of a dependency while still allowing equivalent local supervision. Its occurrence rate in actual training pairs is open. The historical evaluator retains distinct accepted proofs and the total accepted count; the proposed strategy rate requires the multiplicity of each proof or a verdict per attempt. The historical ladder samples transfer before each round’s update. A dedicated readout must use the checkpoint after the recorded update. No training ran and the proposal was left for discussion.

## 2026-11-28 — review findings incorporated into the proposal

Updated the draft and plan with the encoded exposure audit, replacement matching priorities, per-attempt scoring and post-update readouts. The draft distinguishes recovery under the combined protocol from the contribution of verifier-selected discoveries, which needs a separately budgeted replay-only comparison. The encoded overlap, scorer validation and model experiments remain pending. [Revised proposal](../../experiments/strategy-decomposition/chain-recovery/proposal.md)

## 2026-11-28 — pinned encoder, scorer, pools, replay draws and panel (agent:claude)

Pinned Dan’s proof-state environment: `code/strategy-decomposition/pinned/` holds unmodified copies of `state_env.py`, `lean_tok.py`, `nd2lean.py` and `nd_verify/{__init__,verify}.py` from his fork at `0c492902` with sha256 in `MANIFEST.json`; `fetch.sh --verify` checks them and `encoder.py` loads them by file path and disables the retired verifier’s `verify` and `verify_text` (the modules use it for parsing only). `score.py` replays an attempt’s actions with the sampler’s settings (canonical naming, per-attempt name offset, environment-assigned names), reads the certificate with `Env.nd()`, and scores Apply → Apply on the conclusion path plus the input role and the exclusive label. Validation: all 155,000 K12 certificates round-trip, canonical actions → replay → readout identical to the written certificate (2,915 qualify; roles 2,488 / 424 / 3; `lean_seq.inverse` and `Env.nd()` agree). On 57,600 saved dose_calib attempts (36 files, first 1,600 each) the replay reproduces the sampler’s stored certificate for all 39,302 finished attempts, and all 30,621 Lean-accepted attempts replay. `normalize.py` rewrites idle inferences as reiterations; `exposure()` separates written from normalised exposure (in K12, 7 chains are hidden behind an idle step and 25 chains are themselves idle).

Built the experiment inputs with `build_chain_recovery.py` into `experiments/strategy-decomposition/chain-recovery/artifacts/k12-holdout-s0/` (manifest with every hash). K12 (uncompressed md5 `800b5486…` confirmed) is two pools at 14,091 rows per length: lengths 2–6 from Dan’s cap-6 control set `train_depth3_f0_a1`, lengths 7–12 from his long-mode `gen.py`; no row has box depth ≥ 3. Exposed rows: 1,443 short, 1,472 long. Candidates came from `gen.py` (control recipe, 15,000 rows, seed 20261128; long recipe, 21,000 rows, seed 20261129; the generator’s own argument records are kept beside them), filtered to no written or normalised Apply → Apply, box depth ≤ 2, and class-disjoint from K12 and all 17 reference sets (9,763 rejected for class overlap, 8,890 for depth, 265 for exposure). The 2,915 replacements were matched by length in K12 order and all passed Lean 4.36.0 at the first check. Holdout pool: 155,000 rows, per-length histogram unchanged, written exposure 0, 7 hidden chains remain under the written rule. Replay draws: 20,000 rows for each of seeds 0–2 from the 152,085 shared rows, order frozen. Panel: 128 forward-chain and 128 curried-application theorems, 5 lines each, Lean-accepted, class-disjoint. The removed and added rows differ a lot in primitive mix (IMPE 27% → 4% of lines, three premises → one or two, depth 0 → 1–2); corpus-wide the holdout has about 6% fewer application lines. Recorded in the manifest and in the proposal’s new readiness section; the matching rule is an open question.

Added a `panel` theorem set to `code/divergence/state_visit.py` (environment variable `ND_PANEL_SET`) so the existing sampler and Lean judge produce per-attempt records on the panel; `score.py --rollouts` reads them. Launch commands, including the replay-only continuation as eight direct fine-tuning calls (the ladder skips its update in a round with no accepted proof), are in `chain-recovery/launch.md`. Eleven workstream tests pass; the new modules pass Ruff. No training ran, no money was spent, nothing was committed.

## 2026-11-28 — chain-recovery timing, unattended running, runpodctl upgrade (agent:claude)

Timing for the registered design, from Dan's best-cap12 compute table (`numbers.md`, A40 GPU-seconds, seeds 0–2): Stage-1 1,283–1,292 s; eight T1 rounds 25,876–30,524 s (54–64 min per round at 4,495 targets × 32); his read-outs 635k attempts in 8,609–10,855 s, so our nine panel read-outs (73,728 attempts) ≈ 20 min. Per ladder ≈ 8–9 h; six ladders 47–55 A40-h; three replay-only continuations (8 × 600 updates at 423–867 s each, plus read-outs) 4–7 A40-h; total 51–62 A40-h ≈ $30–37 at $0.59/h. Wall clock: one pod ≈ 2.5 days, three pods ≈ 20 h, six pods ≈ 11 h. The gate (six Stage-1 runs + round-zero read-outs) costs ≈ 25 min per arm-seed, ≈ $1.50. Dan ran 2–3 ladders per A40 (rounds 610–670 s vs 930–980 s with five jobs), so two ladders per pod may halve the bill; measure in round 1. The scorer replayed and scored 3,208 saved attempts in 0.47 s on the laptop, so scoring is negligible wherever it runs.

Unattended running is possible with the existing figures harness (`pod_worker.py` per-job upload to the private bucket and self-remove; `finish_F.sh` wait-or-timeout → sync → GraphQL terminate), which ended sessions D, F and G with the laptop asleep. Still needed for this experiment: an on-pod chain script (Stage-1 → r0 read-out → gate → ladder with per-round read-outs and syncs → replay-only → sync → terminate; ≈ 1.5–2 h to write, then a 10-min smoke run), the HF token as a Runpod Secret (the account has none today; the pod-scoped key already allows self-terminate, as session D showed), and one ladder per pod (three parallel samplers OOM'd in session F).

Platform-side cap: installed runpodctl 3.1.1 (sha256-verified; 2.15.0 kept as `~/.local/bin/runpodctl-2.15.0.bak`; login and the ten `pod create` flags `up.sh` uses verified). The `--terminate-after` cap the harness README promised does not exist: not in the 3.1.1 help, not in the 3.0.1/3.1.1 source, no field in the REST v2 create body, and Runpod's pod-loop guide says the flags were never enforced and were removed in 2.12.0. Corrected `code/figures/runpod/README.md`, `up.sh` (now passes `ND_DEADLINE` = 2 × estimate in the pod env for the on-pod watchdog) and the worker's failure message. No pod, no spend, nothing committed. Open: the two questions.md items (matching rule, gate), the chain script, Secrets, registration.

## 2026-11-28 — chain-recovery analysis and launch scripts

Added the canonical state/action overlap audit, per-attempt panel analysis with paired bootstrap trajectories, frozen-replay training adapter, paired-seed worker and allowlisted upload bundle. The local audit processed the full holdout and three replay draws. Zero of 2,969 distinct target pairs matched exactly. A constructed application/projection pair tested the positive-overlap case. Ran the real local Lean judge on two reference attempts and recovered one success in each role. Exercised all eight rounds of both arms and the replay continuation with simulated trainer outputs, including a skipped update and an interrupted readout. No model training, RunPod calls or uploads occurred. Registration, a live deployment smoke test and the matching and gate decisions remain open. [Launch instructions](../../experiments/strategy-decomposition/chain-recovery/launch.md)

All 16 workstream tests passed, including paired bootstrap crossing, the positive token-overlap control, accounting of consumed batches and RNG continuity across round resumes. Verified the locally packed files against SHA256SUMS, shell syntax and the packed runner entry point. Changed strategy scripts pass scoped Ruff checks. The repository-wide check stops at existing Ruff findings beginning in divergence/dose_calib_check.py.

## 2026-11-29 (UTC) — pod harness completed around the Runpod Secret (agent:claude)

Charles created the Runpod Secret `NDRL_SECRET` (Hugging Face token; confirmed by name through the Runpod API, which never returns values). Reviewed the launch scripts Codex added at 22:02–22:12 (`run_chain.py`, `train_driver.py`, `panel_report.py`, `encoded_overlap.py`, `runpod/{bundle.py,push.sh,setup.sh,worker.sh}`): checked against the fork that the driver's interception matches the ladder's `['python3','state_train.py',…]` fine-tune call, its RNG seed matches `seed × 7919` with sibling 0, `--start_round r --rounds 1` runs exactly round r, the filtered `rl_targets` keeps every field the ladder reads, `theorem_sets` reads only the panel for `--sets panel`, and `lean_gate` needs only `~/.elan/bin/lean` (core Lean) plus fork `.py` files. Template `runpod-torch-v280` is `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (Python 3.12, so `hashlib.file_digest` works). 16 tests pass.

Added the missing ends: `runpod/up.sh` (one pod per paired seed, env with the secret placeholder, `ND_DEADLINE` = 2 × estimate, spend START line, `--dry-run` verified), `runpod/pull.sh`, `runpod/down.sh` (refuses pods without a START line), `runpod/smoke.sh` (on-pod ten-minute test of every stage without terminating), `experiments/…/chain-recovery/status.md` (NOT LAUNCHED), `docs/strategy-decomposition/spend.md` ($0.00). Built the bundle once into the scratchpad: 57 MB, 238 files, SHA256SUMS verify, all imported files present, `fork/.git_sha` = 0c492902…. Updated launch.md (Deployment) and notes.md. Still open before launch: the two questions.md decisions, registration commit, Codex's `sync_results` has no retry (one transient Hugging Face failure aborts a run; the worker still syncs and terminates), and the smoke test itself has not run on a pod. No pod, no spend, nothing committed.

## 2026-11-29 — design revised: drop, not replace; Dan's model as the control; k = 128 (agent:claude)

Charles's decisions (questions.md): the holdout drops the 2,915 written-chain proofs and adds nothing; the control is Dan's existing best-cap12 model (Stage-1 `stage1_best12_s{0,1,2}_b1200.pt` and T1 ladders `la_T1_best12_s{s}_r{1..8}.pt`, all 27 files cached in `~/.cache/nd-rl/kaggle_dataset/ckpts/`, seed-0 Stage-1 md5 `9c436c35…` agrees with `dan_ckpts/`; Dan's ladders drew replay from K12 itself, `artifacts/bs/la_T1_best12_s*/args.json`); panel k = 128 at every checkpoint; replay-only continuation included; one pod per seed. Rationale recorded in the proposal: Stage-1 is step-budgeted, so a 1.9% smaller corpus changes neither updates nor tokens per step, and length-only replacement preserved only the length histogram, not the primitive mix.

Rewrote `build_chain_recovery.py` as a pure drop (no candidates, no matching, no `--exposure` switch) and rebuilt into `artifacts/k12-drop-s0/`: holdout 152,085 rows, written exposure 0 (7 hidden chains remain), sha256 `d89bc6bf…`, uncompressed md5 `009d4f72c0f28a6368fbc221edb395c7`; per-length losses 10–1,258 rows (length 6 loses 8.9%); dropped vs kept IMPE share 0.274 vs 0.070, three premises 2,461/2,915 vs 28,107/152,085, depth 0 1,664 vs 36,953; the holdout has 2.0% fewer lines and 7.4% fewer application lines than K12. Replay draws and panel are byte-identical to the 2026-11-28 build (same kept-row population and seeds). Scorer validation files moved into the new directory; the replacement artefacts and candidate pools (70 MB) were deleted. Proposal (summary, Stage-1 section, RL, measurement, budget 36–45 A40-h ≈ $21–27, readiness table), launch.md, notes.md, questions.md, status.md and `bundle.py`'s default path updated. Ruff clean, 16 tests pass. Still to do before registration: runner option for the control from checkpoint files, `--k 128`, `--best_steps` 23,951 / 23,987 / 24,123 for seeds 0 / 1 / 2, Dan's checkpoints into the bundle or fetched on the pod; then commit and smoke test. No pod, no spend, nothing committed.

## 2026-11-29 — scripts revised to the plan (agent:claude)

`run_chain.py`: the control arm is Dan's historical run. `control_arm()` reads `inputs/control/control.json`, verifies each checkpoint's sha256 and returns the Stage-1 file, its realised steps and the eight ladder files with Dan's per-round flags; the runner reads the control's round zero first, trains the holdout Stage-1 with `--best_steps` = the control's steps (23,951 / 23,987 / 24,123 for seeds 0 / 1 / 2, from the checkpoints' `extra.steps`), gates, runs the holdout ladder with per-round readouts, reads Dan's eight checkpoints on the panel, then the replay-only continuation. Every readout uses `K = 128`. Control metrics rows carry `source: historical`, `training_rollouts` from Dan's `target_samples` (143,840 per round, 1,150,720 at round 8) and `updates` = 600 per trained round (all eight trained in every seed); accepted/discovered counts are null for the control. `runpod/bundle.py`: `--control-dir` (default `~/.cache/nd-rl/kaggle_dataset/ckpts`) and `--seeds`; copies the 27 checkpoints into `inputs/control/`, writes `control.json` (steps, secs, per-round `mix_rl_records`, `target_samples`, cumulative rollouts, ladder args, sha256 per file) and checks recipe = best, 155,000 records, replay file `data/kh/train_k12.jsonl`. `runpod/smoke.sh` also samples Dan's seed-0 Stage-1 checkpoint at k = 2. Test `test_runner_resumes…` updated (8 ladder calls, 1 + 7 trains, `--best_steps 23951`, `--k 128`, control updates 23,951 → 24,551 at round 1, null accepted counts). Ruff clean, 16 tests pass; bundle rebuilt into the scratchpad: 1.0 GB, 266 files, SHA256SUMS verify, `control_arm` and `verify_inputs` pass on it for all three seeds. launch.md, notes.md, status.md updated. Remaining before launch: registration commit, build the bundle at `$ART/pod-bundle`, `up.sh`, `push.sh`, `smoke.sh`, `worker.sh`. No pod, no spend, nothing committed.

## 2026-11-29 (launch, 20:00 UTC) — chain-recovery session `cr-k12drop-1` running

- **Ran:** `bundle.py` (1.0 GB, SHA256SUMS `7489216e…`), `up.sh` for seeds 0–2 (pods `xchqwsn0064mtn` A40, `7oj13434m85s08` A40, `aeusrppdg5k1x7` RTX A6000 at $0.69/h because the A40 was out of stock at 18:26 UTC), `push.sh` to each (`SHA256SUMS: OK`), `smoke.sh` on seed 0 (environment, Lean 4.36.0, CUDA, 60-s Stage-1 with 0 chain consumers, k = 2 panel readouts of the fresh and of Dan's Stage-1 checkpoint all passed). Workers started at 2026-11-29T20:00Z with `worker.sh <seed> --replay-only`.
- **Learned:** the Runpod Secret held a wrong 14-character value, so the smoke upload failed with 401; a pod only receives a rotated secret at its next boot (Runpod docs), so all three pods were restarted after Charles corrected it, and the token was verified on each pod by length, prefix, `whoami` (cyu-later) and a bucket-write check before any worker started. `runpodctl pod create --wait` and `ssh info` both lag the pod record; `rsync -a` fails with exit 23 on the pod filesystem (chown); zsh does not word-split `$SSH`, hence `ssh.sh`. Idle time before launch ≈ 5.2 pod-hours ≈ $3.2.
- **Next:** pods self-terminate after the final sync (expected ≈ 10:00–11:30 UTC 2026-11-30; hard cap `ND_DEADLINE` 2026-11-30T23:58Z / 2026-12-01T00:26Z). Then `pull.sh cr-k12drop-1`, confirm `runpodctl pod list` is empty, append END lines to spend.md with console figures, write results.md after reading ≥ 20 raw samples, reviewer recount.
- **Open:** whether the RTX A6000 seed finishes on the same schedule as the A40 seeds (Python stepping dominates, so it should); the gate outcome (ladders only if 0 < holdout r0 < 0.8 × control r0).

## 2026-11-30 (00:45 UTC) — cr-k12drop-1 interrupted by CUDA out of memory; resume prepared

- **Ran:** check at 00:43Z found all three pods self-terminated; `pull.sh cr-k12drop-1` fetched the synced state. `worker.log` on every seed ends in `torch.OutOfMemoryError` inside `state_visit.py sample` during a holdout ladder panel readout (`--batch 2048`, k = 128, T = 1): seed 1 at r1, seeds 0 and 2 at r2. Billing console: $7.48 for the session (2.92 / 1.76 / 2.80).
- **Learned:** at k = 128 the panel sampler keeps ≈ 1,850 attempts live and used 42 of 44 GB on the A40 even for the control readout; checkpoints after a ladder round produce longer proofs (finished attempts rise from ≈ 60% to ≈ 80%) and the KV/attention memory tipped over. The gate passed on all seeds (holdout r0 ≈ 47–59% of control r0). Completed readouts and checkpoints are intact in the bucket, and the sampler opens its output with `w`, so a resume redoes only the interrupted readout. `run_chain.py` already skips completed steps (summary files, exposure files, `rng_r.json`).
- **Changed:** `run_chain.py` `PANEL_BATCH = 1024` for the panel readout (the ladder's `--batch 2048` is Dan's value and stays); `worker.sh` accepts `--resume` (syncs the seed's bucket folder into the out dir after setup); the runner's `config.json` check now treats `bundle_sha256` and `hourly_rate_usd` as per-run provenance (kept under `runs`) instead of configuration, so a resume from a rebuilt bundle or a differently priced GPU is accepted, verified against the three interrupted configs; 16 tests pass; bundle rebuilt as `pod-bundle-2` (SHA256SUMS `bbd9e962077dfe9fee36f1c7b8ba86acd03b84a18c6eda24de46eb36e2cb0435`). spend.md has END lines with console figures; status.md reads INTERRUPTED.
- **Next:** with Charles's go, `up.sh` three pods (estimate 14 h), `push.sh` the new bundle, start `worker.sh <seed> --replay-only --resume`. Expected remaining ≈ 12–13.5 h per pod ≈ $23, total ≈ $30 against the proposal's $21–27.
- **Open:** whether 1,024 leaves enough margin at later rounds (memory scales with live attempts; expect ≈ 22–24 GB); the readout takes somewhat longer per round.
- **Resumed 00:55Z** with Charles's go: three new A40 pods (`pozmqdqco61qd5`, `3z4uqfzko34gap`, `23qw0h10c4016v`), bundle `bbd9e962…`, `worker.sh <seed> --replay-only --resume`. Revised expectation from the measured pace (≈ 65 min per round including the k = 128 readout): ≈ 17–18 h per pod, finish ≈ 18:00–19:00 UTC 2026-11-30, ≈ $31 more (session ≈ $38–39; the proposal's 13.5–15 h and $21–27 undercounted the 17 readouts per pod).

## 2026-11-30 (02:40 UTC) — second OOM, switch to A100 80 GB

- **Ran:** check at 02:04Z: seed 0 of the resumed run died at 01:43Z in the ladder's own rollout sampler (Dan's `--batch 2048`, 41.6 GB of 44 GB, round 3); seed 2's panel readout at 1024 was at 41.8 GB on its round-3 checkpoint. Stopped seeds 1 and 2 at 02:18Z (finishers uploaded, pods self-terminated). Committed `59c7fe7a` (halved batches, expandable segments) and `5128f915` (batches overridable per pod, recorded in provenance). Created three A40 pods for the halved-batch path, then on Charles's request tried 80 GB cards: three A100 80 GB PCIe secure pods were granted at once ($2.09/h; A100 stock showed LOW), so the A40s were removed unused (≈ $0.18). Workers resumed on the A100s at 02:26–02:30Z (seed 1 later, slow bundle copy) with `CHAIN_LADDER_BATCH=2048` and `CHAIN_PANEL_BATCH=512`.
- **Learned:** memory in both samplers grows with proof length across ladder rounds (readout 32 → 42 GB from the round-2 to the round-3 checkpoint at batch 1024), so no fixed batch is safe on 44 GB for eight rounds; Dan's `state_sample.py` states a batch change is a sampling re-draw only. `pgrep -f` over SSH matches its own remote shell when the pattern is in the command line: use `ps -eo args | grep '[w]orker.sh'`. Readout at 512 on the A100: ≈ 21,600 attempts in 394 s.
- **Next:** pods self-terminate after the final sync (expected ≈ 19:30–20:30 UTC 2026-11-30; cap 2026-12-01T14:23Z). Then `pull.sh cr-k12drop-1`, confirm `runpodctl pod list` is empty, END lines with console figures, results.md (note in the write-up: rounds 1–2 sampled at batch 2048 on A40, round-3 readouts partly at 1024/512, all later rounds at 2048/512 on A100; all re-draws under Dan's note), reviewer recount.
- **Open:** whether the 80 GB card holds Dan's batch through round 8 (41.6 GB at round 3; growth unknown); the readout at 512 adds ≈ 10–15 min per checkpoint.

## 2026-11-30 (03:10 UTC) — replay-only arm split onto its own pods

- **Ran:** on Charles's request, `run_chain.py --arms` (commit `c9f3c417`), `worker.sh --arms` with a `-replay` results folder and a wait on the holdout pod's `round_r.json`, `up.sh ND_NAME_SUFFIX`; bundle `5615e548…`. Three replay-only A100 pods created 02:54Z and started with `--arms replay --resume`; the three holdout pods' workers were stopped in place (kill -9 of the worker shell so its finisher does not upload or terminate, then its children) and restarted with `--arms holdout,full` from a bundle copied on the pod (`cp -a` of the previous bundle, then an incremental push). Six A100 pods running from ≈ 03:05Z.
- **Learned:** the replay arm depends on the holdout ladder's per-round statistics (`mix_rl_records`), so a parallel replay pod must wait for each holdout round file; in practice the holdout pod is ≥ 2 rounds ahead. `hf buckets sync` does not delete by default, so two pods can upload into sibling folders safely; shared files (`metrics.jsonl`, `worker.log`) are why the replay pod gets its own folder. A `worker.status` restored from the bucket looks like a finisher run: check the timestamp.
- **Next:** all six pods self-terminate after their final sync (expected ≈ 12:30–13:30 UTC 2026-11-30). Then `pull.sh cr-k12drop-1` (pulls `s<seed>` and `s<seed>-replay`), confirm `runpodctl pod list` is empty, END lines with console figures, results.md merging metrics by (arm, round) across the two folders per seed, reviewer recount.
- **Open:** whether any replay pod ever waits on a holdout round (visible as a gap in its `commands.jsonl`).
- **03:20Z correction:** the replay-only arm has no rollout sampling, so it takes ≈ 2 h, not the ≈ 8 h assumed in the "17 h" estimate; the parallel split therefore saves ≈ 2 h. The replay pods' wait on holdout round files would have idled them ≈ 5 h each; with Charles's go they now run with `CHAIN_ASSUME_TRAINED=1` (commit `4aca9418`, marker files + metrics flag; verified post hoc against the holdout `mix_rl_records`). Replay pods restarted in place from bundle `4222c9d9…`; expected done ≈ 05:30 UTC; holdout pods ≈ 11:00 UTC; session ≈ $80.

## 2026-11-30 06:07 UTC — interim inspection of cr-k12drop-1

The private bucket had holdout readouts through rounds 5, 6 and 6 for seeds 0, 1 and 2, and eight replay-only readouts for every seed. The holdout first exceeded 80% of its paired full Stage-1 strategy-use rate at rounds 1, 1 and 3. Replay alone crossed at rounds 1, 1 and never through round 8. At the latest common holdout round (5), the mean rate was 32.39% with expert iteration and 25.08% with replay alone. The paired difference was 7.31 percentage points, with a 95% problem-bootstrap interval of 5.4–9.2 points conditional on these three seeds (5,000 role-stratified draws). Each checkpoint uses 256 prompts × 128 attempts. A separate dependency traversal and the saved Lean verdicts reproduced the per-problem counts on 27 cached readouts (884,736 attempts), including every holdout first crossing, every round-zero baseline, and both arms at round 5. These are interim results. Same-round full-control comparisons and the final holdout round remain pending. The RunPod CLI could not resolve the API host from this session, so the progress snapshot uses the synced bucket. [Checkpoint trajectories](../../experiments/strategy-decomposition/chain-recovery/artifacts/interim-20261130-0607.png)

## 2026-11-30 UTC — proposed goal-sensitive chain-choice evaluation

Drafted the [follow-up proposal](../../experiments/strategy-decomposition/chain-choice/proposal.md) and linked it from the workstream plan. Its primary comparison uses the three round-5 expert-iteration checkpoints and matched replay-only checkpoints. Stage 1 measures prior goal sensitivity. The proposed panel swaps the goal and independently exchanges which intermediate leads to each goal. The pinned state encoder replayed the four example certificates, and Lean 4.36.0 accepted all four and rejected all four opposite-goal controls. No checkpoint was scored. The panel, likelihood scorer and free-generation labels still need to be built and frozen before a run.

## 2026-11-30 UTC — automatic termination for chain choice

Updated the [chain-choice proposal](../../experiments/strategy-decomposition/chain-choice/proposal.md#automatic-runpod-termination) to budget for cleanup, sync partial results and terminate each pod on completion, error or timeout. The launcher must independently confirm termination for every pod it creates. Implementation and testing of the launcher remain pending.

## 2026-11-30 UTC — chain-choice results locations

Recorded the first evaluation run ID, `cc-r5-1`, in the workstream plan and [results storage specification](../../experiments/strategy-decomposition/chain-choice/proposal.md#results-storage). The specification names the live pod directory, durable bucket prefix, laptop mirror, per-checkpoint files and reviewed report.

## 2026-11-30 UTC — chain-choice tooling and local validation

Built the [panel and evaluation bundle](../../experiments/strategy-decomposition/chain-choice/launch.md) for `cc-r5-1`. Two local builds reproduced panel SHA-256 `7d66d9840140c135f25848ba4b791e0917b6578d076e3cece8930504326dc760`. All 256 references passed Lean 4.36.0, the fixed branch scored 50%, the two-step reference choice scored 100%, and all nine checkpoint digests and matched update counts passed. The [manifest](../../experiments/strategy-decomposition/chain-choice/data-manifest.json) records the 64 groups, the overlap audit and the observed formula shapes.

Exercised the packaged likelihood, sampling, Lean, first-choice classification and bootstrap analysis on CPU across the nine actual checkpoints, with four separate fixture prompts and two attempts per prompt (72 attempts). Fixture and frozen panel shared zero theorem classes under atom renaming and premise permutation. The 25 targeted tests passed, including simulated pod deletion on worker success and startup failure, retry on a transient status error, and continued monitoring after an SSH disconnect. The paid launcher and CUDA path still need a live run. Next are registration, launch and independent recount of the scientific readouts.

## 2026-11-30 UTC — registered cc-r5-1 and attempted paid launch

Registered the frozen chain-choice experiment in commit `5948eb83`. The bundle checksum, input-manifest comparison and nine chain-choice tests passed. The capped launcher exited at the catalog read before provisioning because the laptop shell could not resolve `api.runpod.io`. The separate RunPod MCP catalog returned a Secure A100 80 GB PCIe quote of $2.09/hour. The private bucket contained no staged `cc-r5-1.tar`, and the available RunPod control-plane tools cannot transfer the local bundle. No pod ID or spend was recorded for this launch. The registered launch command can be retried from a network-enabled laptop terminal.

## 2026-11-30T16:06:58Z — cc-r5-1 launch

Charles approved the launch. Added the 4 GPU-hour / US$10 budget to the plan and a [status file](../../experiments/strategy-decomposition/chain-choice/status.md) holding the exact command. The Secure catalog no longer lists the A100 80 GB PCIe, so the run uses `NVIDIA A100-SXM4-80GB` at $2.19/h under the unchanged $2.50/h ceiling. `runpodctl pod list` was empty before launch, so the six chain-recovery pods have terminated; their close-out (pull, spend END lines, results) is still open.
