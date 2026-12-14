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

## 2026-11-30 16:10 UTC — cr-k12drop-1 complete, results written, reviewer recount running

- **Ran:** the three holdout A100 pods finished (seed 2 08:21:47Z, seed 1 09:06:58Z, seed 0 09:17:58Z; exit 0) and self-terminated; `runpodctl pod list` empty at 15:51Z. `pull.sh cr-k12drop-1` mirrored all six folders. Console spend for the whole session **$61.53** over 40.3 pod-hours (proposal: $21–27); the replay pods' 05:00Z console figures ($2.40 each) were partial and are corrected to $3.27 / $3.86 / $3.29 in `spend.md`. `summarize_session.py` gained `--strata`, `--merged` (reruns `panel_report.compare` over a seed's two folders, writes `recovery_merged.json`; the pods' own `recovery.json` has an empty `holdout_vs_replay` because the replay arm ran elsewhere), `--capability` and `--figure`. Read 24 raw attempts. Wrote `experiments/strategy-decomposition/chain-recovery/results.md` and `figures/strategy_rate_by_round.png`. Started an independent reviewer agent that recounts all 78 readouts (2.56 M attempts) from the raw `.jsonl` and Lean sidecars with its own parser into `experiments/strategy-decomposition/chain-recovery/review/`; results.md carries "reviewer recount pending" until its verdict is in.
- **Learned (executor's counts, 256 problems × 128 attempts, 3 seeds):** the pure drop halves but does not remove the strategy (holdout r0 0.119 / 0.120 / 0.203 vs control r0 0.255 / 0.204 / 0.360; gaps exclude zero). The holdout reaches 80 % of its control's r0 rate at rounds 1 / 1 / 3 (143,840 / 143,840 / 431,520 attempted rollouts) and stays above it. The replay-only continuation alone crosses at round 1 on seeds 0 and 1 (0.304, 0.279) and never on seed 2 (max 0.273 vs 0.288 needed), so the early crossing is mostly the first fine-tuning call sharpening a latent strategy, not verifier-selected discoveries; at round 1 the RL arm is below replay on every seed (−0.075 / −0.030 / −0.030, intervals exclude zero) because 70 % of its first mix is its own chain-poor round-0 proofs. RL overtakes replay from round 3 (seeds 1, 2) or 6 (seed 0) and leads by +0.053 / +0.147 / +0.116 at round 8 (intervals exclude zero), mostly in the function-only stratum; the replay arm over-fits (pass@128 0.935 → 0.780). The gap to Dan's ladder never closes (+0.168 / +0.109 / +0.188 at r8), but his ladder replay carried ≈ 376 chain proofs per round, so only round 0 is a clean paired comparison. Chain rows in the holdout's RL mix grow from ≈ 200 (0.3 %) at round 1 to ≈ 1,000–1,100 (1.5 %) at round 8. "New capability" counts are small (1 / 10 / 5 of 47 / 79 / 80 never-chain problems), so no such claim is made. Leak and scoring check on the replay round-1 jump: nothing found (same readout code, audited chain-free replay, distinct checkpoint hashes, same jump in Dan's control and in solve rate). The trained models often route the intermediate through `Or.inr`/`Or.elim` before the second application; under the registered written-citation rule that is Apply → Construct → Cases → Apply ("neither"), 2,340 of 16,384 argument-only attempts at r8 for seed 0.
- **Next:** reviewer verdict → replace the pending line in results.md, commit `review/`. Then the follow-ups discussed with Charles 2026-11-30: a conjunction-elimination (ANDE2-only, then ANDE1+ANDE2) drop, or a chain dose-response (0 / 1 % / 10 % / 100 % of the 2,915 rows), and the reserved-skeleton transfer panel (plan milestone 4). Charles's chain-choice experiment (`cc-r5-1`) reuses this run's round-5 holdout, RL and replay checkpoints.
- **Open:** whether a secondary semantic measure should credit the `Or.inr`/`Or.elim` detour; whether the control's later rounds should be re-run with clean replay for a fair late-round gap; whether the `timed_command_gpu_hours` field in `metrics.jsonl` (it appears to accumulate per arm across the restarted runs and was not used in the write-up) should be reset on resume.

## 2026-11-30 16:20 UTC — cc-r5-1 attempt 1 timed out at boot

Pod `r1y2bjt9ghblg5` (A100-SXM4-80GB, $2.19/h) never reported a container within the launcher's 10-minute boot limit. The launcher deleted it and confirmed removal; no worker started and the bucket prefix is empty. Cost bound ≈ $0.37 (0.170 h). Raised the laptop-side boot limit to 20 minutes and retried with `--retry` on the same frozen bundle. [Status](../../experiments/strategy-decomposition/chain-choice/status.md)

## 2026-11-30 16:23 UTC — cc-r5-1 boot failures traced to `ssh info`

Attempt 1 was not a slow boot. On attempt 2 `runpodctl pod get` showed the pod running with an SSH address after about two minutes while `runpodctl ssh info` still reported `initializing`; the launcher polled only `ssh info`. A manual SSH to the listed address succeeded. The launcher now falls back to the pod record's `ssh` block, as `code/figures/runpod/common.sh` already does. Attempt 2's pod was removed through `cleanup` (confirmed). Two failed attempts cost ≈ $0.49 (elapsed bounds 0.170 h and 0.054 h at $2.19/h); no readout has run. Attempt 3 follows with `--retry`.

## 2026-11-30 16:30 UTC — cc-r5-1 evaluation complete

Attempt 3 (pod `cvlh3c4247ara3`, A100-SXM4-80GB at $2.19/h) ran all 18 readouts in about seven minutes from pod creation: worker exit 0, 18 completion markers, pod confirmed terminated, results pulled to `~/.cache/nd-rl/chain-choice/cc-r5-1/`. Each free-proof readout (256 prompts × 32 attempts with Lean verdicts) took about 40 seconds. Three attempts total 0.340 h by elapsed bound, ≈ $0.74 of the $10 cap; console figures are not yet reconciled. No scientific number has been computed or read. Next: `chain_choice.py summarize`, read at least 20 raw samples, independent recount, publish `summary.json`, write `results.md`.

## 2026-11-30 16:25 UTC — chain-recovery reviewer recount PASS

The independent reviewer agent recounted all 78 readouts of `cr-k12drop-1` (2,555,904 attempts) from the raw `.jsonl` and Lean sidecars with its own Lean-text parser, cross-checked against the sampler's `nd` certificates (1,204,594 / 1,204,594 accepted proofs agree), before opening any scoring code. Every pooled, per-stratum and per-problem value matches the executor's summaries exactly; 81 checkpoints hashed and matched to the summaries and `control.json`; all 17 assumed-round markers consistent. Verdict PASS, no corrections. Three observations recorded in `results.md`: fine-tune data-order seeds differ between arms; the RL-round `.args.json` architecture fields are unused defaults (checkpoint sizes confirm the Stage-1 architecture); eight accepted proofs write `( X → False )` for a negation. `results.md` is closed; `review/` committed.

## 2026-11-30 16:45 UTC — cc-r5-1 was short because most free proofs stop at the first action

Checked why nine free-proof readouts took 7–26 s each. All files are complete (8,192 attempts and 256 choice rows per checkpoint, n = 9 checkpoints, 3 seeds; `~/.cache/nd-rl/chain-choice/cc-r5-1/s*/*/attempts.jsonl`). Between 87% and 100% of attempts per checkpoint end with a sampler syntax stop (`end = syntax`), and only 0–1,108 of 8,192 reach a finished proof; Lean accepted between 0 and 11 per checkpoint (`worker.log`). The most common reason on seven of nine checkpoints is `PR position`: the first action restates a premise other than `h1` (for example `have n50 : … := h3 ;`), which the pinned environment rejects. On the original chain-recovery panel the same seed-1 checkpoints finished 62–79% of attempts (`panel_holdout_s1_r0/r5.jsonl`, `panel_replay_s1_r5.jsonl`, 32,768 attempts each) and opened with `:= h1`. Not yet established: whether the new panel's shuffled premise order with an unused-branch premise first is what triggers this (my guess), or whether the harness encodes the prompt differently from the chain-recovery sampler. Consequence: the secondary readout has almost no accepted proofs to classify (first choice labelled `useful` or `opposite` on 9 attempts in total). Open question for Charles: diagnose the prompt path before `summarize`, or treat this as the result. No scientific number has been reported.

## 2026-11-30 17:00 UTC — cc-r5-1: the panel has more premises than any training problem

Read the five chain-choice scripts. The sampler path is the same as chain-recovery (`state_visit.py sample --sets panel` with `ND_PANEL_SET`), so the harness does not encode prompts differently. The cause is the panel: every chain-choice prompt has 5 premises (256 of 256), while all 155,000 K12 problems have 0–3 premises (`data/pretrain_data/dan/train_k12.jsonl.gz`: 9,263 / 40,330 / 74,839 / 30,568), the 4,495 RL targets have 0–3, and the chain-recovery panel has exactly 3. In the first 20,000 K12 proofs no restated premise goes uncited, whereas each chain-choice prompt carries two premises of the unused branch. First actions show the effect: on the chain-recovery panel the seed-1 round-5 holdout checkpoint cites `h1` in 32,765 of 32,768 attempts; on chain-choice the seed-1 expert checkpoint cites `h3` in 7,682 of 8,192, which the environment rejects. Consequence: both readouts are out of distribution, including the primary one, whose scored state follows five premise declarations the model has never produced. `panel` gates (structure, overlap, Lean, 50%/100% scorers) do not test premise-count support, and the CPU fixture run used too few attempts to show it. Open for Charles: redesign the panel within three premises (a new run ID and a proposal revision) or report cc-r5-1 as an out-of-distribution failure.

## 2026-11-30 — premise-count recount for cc-r5-1

Recounted premises from the theorem statements in full K12, the drop holdout, the RL pool, and both evaluation panels. Checked the seed-1 round-5 expert raw attempts and inspected the first 20 action traces. Of 8,192 attempts, 7,635 stopped on their first action with `PR position` after trying to restate `h3`. This count uses the sampler's first-step failure reason. The [run status](../../experiments/strategy-decomposition/chain-choice/status.md#premise-count-diagnostic) records the interpretation for both endpoints. A matched follow-up requires a separate panel and registration.

## 2026-11-30 — CPU diagnostic allowing out-of-order premise declarations

The [premise-order probe](../../code/strategy-decomposition/chain_choice_order_probe.py) replayed 192 saved free attempts (eight randomly selected four-prompt groups, two attempts per prompt, three round-5 expert checkpoints). Resampled continuations only when removing the ordering check admitted a previously rejected action. The relaxed environment still required distinct in-range premise references, top-level declarations before inference, and Lean acceptance of the literal proof against the original theorem. Strict versus relaxed opening acceptance was 57 vs 191, finished proofs 11 vs 29, and Lean successes 0 vs 1. The new success used disjunction elimination; it contained no implication application. This is an exploratory comparison restricted to the expert checkpoints. The files for the registered run were not modified. [Per-attempt diagnostic outputs](../../experiments/strategy-decomposition/chain-choice/artifacts/order-probe.json)

## 2026-11-30 — Any-order premise declarations on 128 additional chain-choice prompts

This exploratory CPU evaluation used 32 four-prompt groups disjoint from the pilot. Each of three round-5 expert checkpoints contributed its first four registered attempts per prompt (1,536 paired attempts). The theorem and the original premise names stayed fixed. When an out-of-order citation became legal, the model continued sampling at temperature 1. Lean 4.36.0 (611c117bfaf7) checked the completed proof against the original statement.

| Outcome | Strict order | Any order |
|---|---:|---:|
| First action accepted | 440 | 1,515 |
| Reached the end of a proof | 55 | 200 |
| Lean accepted | 0 | 5 |
| Lean accepted the intended two-application chain | 0 | 0 |

The five successes covered four distinct prompts. Seeds 0, 1 and 2 solved 0, 3 and 2 attempts respectively. The any-order per-attempt solve rate was 0.33% (95% group-bootstrap interval 0–0.78%). At least one of four attempts succeeded in 4 of 384 prompt/checkpoint pairs (1.04%, interval 0–2.34%). Intervals resample the 32 groups, retaining all four variants and all three checkpoints together (4,000 resamples, seed 9321). Of 1,229 resumed traces, 541 later cited an unbound proof line and 277 tried disjunction elimination on a non-disjunction.

Four accepted proofs used case analysis. On `g17_w0_t0/1` (seed 1), the model used only `h3 : (P ∨ Q) ∨ (P ∧ Q)` to prove `P ∨ Q`. The fifth proof, `g04_w1_t0/1` (seed 2), declared `h1` then `h3`, derived `Q ∧ R` by applying `h1` to a copy of `h3`, and projected `R`. The panel's intended chain for that goal was `h2 (h5 h3)`.

To reproduce, run [the probe](../../code/strategy-decomposition/chain_choice_order_probe.py) with the cc-r5-1 fork, pinned Lean toolchain, `--groups 8 --attempts-per-prompt 4`, and each of the four group offsets below as a separate invocation. Each output records the paired outcomes and newly completed Lean sources. [Offset 8](../../experiments/strategy-decomposition/chain-choice/artifacts/order-probe-more-g8.json) · [Offset 16](../../experiments/strategy-decomposition/chain-choice/artifacts/order-probe-more-g16.json) · [Offset 24](../../experiments/strategy-decomposition/chain-choice/artifacts/order-probe-more-g24.json) · [Offset 32](../../experiments/strategy-decomposition/chain-choice/artifacts/order-probe-more-g32.json)

## 2026-11-30 — Proposed any-order A100 follow-up

Drafted the [any-order chain-choice proposal](../../experiments/strategy-decomposition/chain-choice-any-order/proposal.md) for all nine frozen checkpoints. The proposed endpoint counts Lean-accepted proofs using the intended chain, with first-action acceptance reported separately. The next step before launch is to validate the GPU wrapper and citation-aware scorer against the listed fixtures.

## 2026-12-01 06:25 UTC — cc-r5-anyorder-1 executed: openings fixed, still no intended chains

Executed the any-order proposal end to end with Charles's go (05:40Z): `chain_choice_anyorder.py` (runtime subclass of the pinned environment: each premise once, top level, before the first inference, any order; same job order, name offsets and seeds as `cc-r5-1`; literal-text Lean; citation-aware chain labels; the parent's nine choice readouts reused and verified), six fixture tests, launcher/worker/bundle generalised to a run id. Registered `a6df667c`. Attempt 1 (pod `c43wrcext0ncq9`) died in the pod shell on a quoting bug in the worker, no readout, 0.124 h; fixed, rebundled (scientific files byte-identical), `--rebundled` retry on pod `oyx2ieig1aznpi` completed all nine cells (0.257 h); both pods confirmed terminated; ≈ $0.83 against the $2.50 cap. Result (`experiments/strategy-decomposition/chain-choice-any-order/results.md`): first actions accepted in 95–100 % of 73,728 attempts (strict rule: 0–93 %), 13.4 % finished, 262 Lean-accepted (0.36 %), **zero intended chains in every arm and seed**; expert minus replay on solve rate 0.0000 [−0.0044, +0.0043], no resolution, as the proposal's own reading foresaw. The models declare one premise (84 % of attempts; `h3` or `h1` regardless of content) and then cite undeclared lines (45 % end `unbound`); accepted proofs are case analyses on the disjunctive common fact. The five-premise panel outside the 0–3-premise training range remains the likely cause. Independent reviewer recount running into `review/`.

## 2026-11-30 — Proposed base-model screen before RL

The [screening proposal](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md) nominates three composition holdouts and tests each Stage-1 seed separately. One verified use disqualifies the checkpoint. Eligibility also requires a detectable exposed-model baseline, retained component skills and zero hits on a fresh confirmation panel. The proposal sets a screening budget and leaves RL to a separate study.

## 2026-12-01 — Compare three decompositions in the base-model screen

Expanded the [proposal](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md) to 27 candidate checkpoints. The exact-block, specific-dependency and family-dependency holdouts use the same proof tasks, prompts and initialization seeds. All three detectors score each accepted proof. Verified the nine distinct-proof removal counts against the existing K12 inventories. The revised 54 A100-hour / US$135 ceiling is proposed for the expanded design.

## 2026-12-01 — Explicit K12 training sizes for 27 distinct strategy exclusions

The [base-screen table](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md#training-pools-for-the-27-models) now gives a separate exclusion and retained corpus size for each model. Recounted all 155,000 K12 proofs using the block partition, rule-and-slot dependencies and method-family edges. Verified 27 distinct row masks and nested exclusions within all nine triplets. The initial screen uses seed 0 for all 27 pools. Replication of shortlisted pools on seeds 1 and 2 is a later budget decision.

## 2026-12-01 — Allow rare baseline strategy use

Revised the [base-model screen](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md) to admit rare verified uses. The proposed confirmation cutoff is 0.1% per detector at each temperature (at most 16 hits per 16,384 attempts). The smaller discovery and retained-skill panels allow five hits each. The later RL study will report zero-hit and rare-hit baselines separately.

## 2026-12-01 — Model-specific evaluation data and build requirements

The [evaluation specification](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md#evaluation-datasets-for-models-0127) assigns each holdout its own discovery, confirmation and retained-skill files. Each of the 27 planned datasets targets the omitted strategy on 320 of 384 distinct theorems. Matched core problems support comparison across decompositions. The proposal now lists the data, detector, training, evaluation and launch artifacts needed for the run. Dataset generation and validation are pending.

## 2026-12-02 — Added original omitted K12 theorems to the base screen

Built the [omitted-problem readout](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md#original-problems-omitted-from-pretraining) from the actual K12 exclusions. The 27 model-specific files contain 2,490 model–problem assignments. Twenty-three models have 100 original theorems; m10, m11, m19 and m20 supply 24, 72, 27 and 67. The builder checks whole theorem classes against each model’s retained pool and verifies references in Lean 4.36.0. This readout supplements the fresh confirmation sample used for shortlisting. [Counts and hashes](../../experiments/strategy-decomposition/base-strategy-screen/omitted-k12-manifest.json)

## 2026-12-02 — Limit the screen to models with 100 eligible omitted problems

Removed m10, m11, m19 and m20 from the active proposal, output roster and evaluation release. The 23 retained IDs keep their existing prompt and reference hashes and 100 omitted K12 problems each. Seven tasks retain all three training exclusions. The two projection tasks have family-level holdouts only. The [proposal](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md#training-pools-for-the-23-models) records the revised totals.

## 2026-12-02 — Prioritize nine holdouts for low base solve rates

Added the [two-part run order](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md#run-order-nine-priority-models-then-fourteen) to the proposal and workstream plan. Part 1 covers all three reductio, apply-in-both-cases and inject-after-cases exclusions. Part 2 covers the remaining fourteen. The ordering is a pre-run forecast; the fixed discovery sample measures overall solve rate, and confirmation still measures rare strategy use for the RL shortlist.

## 2026-12-02 — Target the omitted strategy in future RL rollouts

Clarified the [RL handoff](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md#how-to-interpret-a-low-baseline-in-the-rl-study): use fresh strategy-targeted theorem statements, the model’s own proofs, Lean acceptance and clean replay. Track live strategy use and first discovery separately from the first update that trains on it. The current run remains a base-model screen.

## 2026-12-02 — Generated and verified both parts of the synthetic screen

Built all 23 model-specific discovery, confirmation and retained-skill datasets locally. Lean 4.36.0 accepted all 8,832 synthetic references. Rebuilding reproduced all prompt and reference bytes. A separate file-level check recounted labels, checked the 2,160 matched core groups and verified 11,132 distinct theorem classes across the synthetic and omitted-K12 files. The [release manifest](../../experiments/strategy-decomposition/base-strategy-screen/synthetic-manifest.json) records seeds, strata, templates, hashes and input exclusions. Checkpoint readouts and future RL-pool overlap checks remain pending.

## 2026-12-03 — Freeze 23 training exclusions and verify the base-screen scorer

Built the [training masks and manifest](../../experiments/strategy-decomposition/base-strategy-screen/training-manifest.json). Across the 155,000 original K12 rows, the written strategy filters and the three witness detectors agreed on the certificates reconstructed from training actions. The release excludes six K12 rows shared with the sealed textbook set under the theorem-class checks, including one direct renaming match and five additional matches after currying. The historical full-K12 control was exposed to those rows. The [updated training table](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md#training-pools-for-the-23-models) distinguishes strategy exclusions from the four to six additional protected rows removed in each pool.

Dan's CPU Stage-1 loader produced 1,239,995 candidate state/action pairs and skipped zero source rows. The ordered, tokenized records for all 23 masks matched their frozen fingerprints. The screen-specific trainer verifies the actual loader output before optimization and records presentations at the end of a training run. [Loader audit](../../experiments/strategy-decomposition/base-strategy-screen/artifacts/training-v2/loader-check.json)

The [scorer](../../code/strategy-decomposition/base_screen_score.py) checked all 11,132 evaluation references through action replay and Lean 4.36.0. The historical full-data seed-0, round-0 chain panel reproduced every acceptance and per-problem role count across 32,768 attempts. All 29 workstream regression tests passed, including written-only matches, valid alternatives, cutoff boundaries, retained skills and interrupted scoring. No checkpoint was trained or sampled for this screen. The outstanding pre-launch work is packaging the worker and testing its sampler handoff, sync, budget limits, resume and termination. [Reference check](../../experiments/strategy-decomposition/base-strategy-screen/artifacts/training-v2/reference-check.json) · [Historical replay check](../../experiments/strategy-decomposition/base-strategy-screen/artifacts/training-v2/historical-check.log)

## 2026-12-05 — Configure automatic termination for base-screen pods

The [base-screen launcher](../../code/strategy-decomposition/runpod/base_screen_launch.py) now installs a detached shutdown guard at first SSH contact, before the experiment bundle transfer. The guard attempts a final sync and requests deletion of its own pod on completion, failure, signal or deadline. The laptop supervisor verifies deletion by pod identity and retries independently. It requires a pod-specific receipt from the private bucket before recording job success. The shared ledger covers sequential jobs and retries under the 54 A100-hour / $135 ceiling.

The offline launch preflight passed with a fixture bundle. All 36 local shutdown, chain-choice and base-screen tests passed, including job failure, interrupted or timed-out work, failed uploads, transient deletion errors, and supervisor cleanup after loss of the worker. Runpod and bucket operations were simulated. No paid pod was created. The first live job still requires the scientific workload bundle and sampler handoff. [Shutdown procedure](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md#automatic-pod-termination)

## 2026-12-06 — Stage m03 control and attempt the registered launch

Packaged the full-K12 seed-0 checkpoint, frozen m03 panel and references, pinned sampler, scorer and control job. Verified the extracted bundle and real sampling/scoring on a separate CPU fixture. Registered the first-job command, five sampling seeds, bundle hash and $2.09/hour ceiling in commit `643b44ea`. The Runpod catalog connector reported low stock at that secure rate. The local launcher's catalog request failed DNS resolution before allocation, and the session rejected network-enabled execution. No billed resource, checkpoint readout or campaign spend resulted. [First launch status](../../experiments/strategy-decomposition/base-strategy-screen/status.md)

## 2026-12-06 — Diagnose laptop download after m03 termination

The laptop ledger confirmed deletion of `4bpnrmacngjvw9` at 17:03:05 UTC. The terminal traceback identified the subsequent HF bucket download as the source of the 401. The launcher omitted the repository's local HF credential. The corrected download uses that credential when the shell has no explicit token. A pull-only recovery now checks the existing pod-specific receipt and records a recovered success in the ledger. Future base-screen launches check bucket read access before provisioning. Twenty-four lifecycle and chain-choice tests passed. The agent shell could not resolve Hugging Face to retrieve the worker output. No second pod was requested. [Run status](../../experiments/strategy-decomposition/base-strategy-screen/status.md)

## 2026-12-06 — Recover the first m03 control readout

The worker exited at the first Lean manifest check after saving the omitted-K12 shard. The repaired bundle includes every manifest file and checks the verifier before sampling. An offline retry with the extracted bundle and copies of the original receipt, raw file and SQLite database scored all 3,200 attempts and reached the discovery sampler. The retry command and exact replacement hash are registered. Discovery, retained and both confirmation readouts remain. [Run evidence and retry](../../experiments/strategy-decomposition/base-strategy-screen/status.md)

The registered retry at commit `def99897` passed the bundle and budget checks. The shell could not resolve Hugging Face during the private-bucket preflight. The ledger still contains only the terminated original pod. All 43 local lifecycle, chain-choice and base-screen tests passed.

The laptop launched the registered m03 control retry at 17:14 UTC on pod `o7n69ia76i2vn8`. At 17:20 UTC the provider confirmed RUNNING at $2.09/hour. The laptop mirror still held the previous attempt. [Run status](../../experiments/strategy-decomposition/base-strategy-screen/status.md)

The m03 control retry exited successfully and terminated at 17:23:52 UTC. Recounted all five raw files by prompt and attempt ID and verified each SHA-256 against its receipt, including the 3,200 reused attempts. All 40,064 planned attempts are present. Both automatic confirmation gates reported low control sensitivity. The run evaluated the existing exposed checkpoint only. [Control status](../../experiments/strategy-decomposition/base-strategy-screen/status.md)

## 2026-12-06 — Prepare and attempt the remaining priority controls

Registered the eight remaining Part 1 full-K12 control bundles and a resumable sequential launch at commit `d5fbcddf`. The launcher verifies the completed control receipt and recalculates the gates from scored attempts before reporting eligibility for training. Verified all eight offline launch plans, checked that the m03 training command defers before allocation, and ran 30 base-screen tests. The launch stopped at the m02 private-bucket DNS preflight. The ledger contains only the two ended m03 attempts. [Control-first procedure](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md#control-first-execution-after-the-m03-readout)

## 2026-12-06 — Stage the complete control-gated Stage-1 campaign

Packaged all 23 immutable training inputs and audited every decompressed pool hash and row count. Registered 46 bundles for the 9-then-14 control-first schedule. The worker verifies the scored control before training, exports its final checkpoint with exposure and per-step metrics to the private run bucket, then evaluates the frozen panels. The launcher verifies the paired decision and publishes each part's table. Tested a two-update CPU fixture at the full architecture, loaded its checkpoint in the sampler, and replayed a 3,200-attempt shard twice to verify resumption. Full CUDA training and a live trained-checkpoint upload remain unexercised. Preparation did not allocate a pod. [Campaign launch and recovery instructions](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md#launching-the-23-model-campaign)

## 2026-12-07 — Interim analysis of exposed controls

At the 07:00 UTC cutoff, 19 seed-0 control panels had completed and three had passed. Recounted 95 readouts from the scored attempts, checked the gate decisions and raw-output samples, and reported per-problem bootstrap intervals. The conditional-proof triplet cleared training. The deferred panels include both very low solve rates and high solve rates via alternative proofs. Holdout and RL outcomes remain pending in this snapshot. [Interim analysis](../../experiments/strategy-decomposition/base-strategy-screen/interim-analysis.md)

## 2026-12-07 — Final base strategy screen

The full-data control passed on three of 23 panels. All three trained holdouts reproduced their excluded dependency on fresh discovery problems, with 996, 970 and 897 hits in 2,048 attempts apiece. None advanced to confirmation or RL. Recounted all 124 completed readouts and replayed every trained-holdout discovery attempt with Lean 4.36.0. The m16 worker completed, but the final local pull left its checkpoint empty. The saved m16 evaluation files passed hash checks. Checkpoint retrieval and independent reviewer sign-off remain open. [Final analysis](../../experiments/strategy-decomposition/base-strategy-screen/results.md)

## 2026-12-07 — Complete the panel-by-panel analysis

Expanded the final report with one row per exclusion in execution order and an interpretation for each of the nine proof tasks. The table reports valid proofs, named and mask hits, problem coverage, and the specific stage where each candidate stopped. [All 23 results](../../experiments/strategy-decomposition/base-strategy-screen/results.md#results-for-all-23-exclusions)

## 2026-12-07 — Clarify how candidates advanced through the base screen

Revised the opening of the final analysis to give the registered criteria for training a holdout and for qualifying it for later RL. Added the shared control, corpus filters, four evaluation sets and early stopping sequence, using m14 and m16 to illustrate the two decisions. [Final analysis](../../experiments/strategy-decomposition/base-strategy-screen/results.md)

Clarified that discovery, fresh confirmation and retained component skills were three required control checks for the first decision. The report now gives the attempt and problem counts for each and puts the post-training RL decision under its own heading. [Three pretraining checks](../../experiments/strategy-decomposition/base-strategy-screen/results.md#three-checks-to-start-holdout-pretraining)

## 2026-12-07 — Attempt the m14 and m15 follow-up

Registered and staged the two seed-0 exploratory training bundles under a 3% control attempt floor at commit `64f8485b`. Verified their inputs against the original control databases and archived training bundles, exercised the four possible follow-up decisions, and passed 35 base-screen tests. The live launcher stopped at the private-bucket DNS preflight before any pod allocation. Neither model has trained in this follow-up. [Status and launch record](../../experiments/strategy-decomposition/base-screen-m14-m15/status.md)

## 2026-12-07 — Complete the m14 and m15 follow-up

The laptop launched both jobs and verified the checkpoints. A local Lean replay reproduced all 4,096 discovery verdicts and witnesses. m14 used its excluded dependency in 821 of 2,048 attempts. m15 used its excluded family in 882 of 2,048. Both stopped at discovery and terminated automatically. [Follow-up results](../../experiments/strategy-decomposition/base-screen-m14-m15/results.md)

## 2026-12-07 — Propose a textbook transfer evaluation

Drafted a one-time paired comparison of strategy use on all 72 sealed textbook problems, with 32 attempts per problem for the full-data model and five existing holdouts. The proposal specifies aggregate-only reporting, an overlap sensitivity analysis and the open m16 checkpoint prerequisite. [Short proposal](../../experiments/strategy-decomposition/textbook-strategy-transfer/proposal.md)

## 2026-12-07 — Targeted m16 checkpoint recovery attempt

The m16 weight file in the mirror was empty. The worker records give 38,273,549 bytes and SHA-256 `a0b8b488913ff4dc81b13c8b814077dc99be8c3ed89c327b73dd87eb449dadd3`. No copy with that digest was found in the experiment, project or Hugging Face caches. A single-file bucket request from this session failed on DNS lookup before the remote object could be verified. Added and fixture-tested a recovery command that downloads to a temporary sibling, checks size and SHA-256, and atomically installs the verified original. [Recovery utility](../../code/strategy-decomposition/runpod/recover_m16.py)

The laptop subsequently recovered the m16 checkpoint. An independent local file hash and byte count matched the training worker’s records. This resolves the checkpoint prerequisite for the proposed textbook transfer evaluation.

## 2026-12-08 UTC — Launch the textbook strategy transfer evaluation

Registered the local CPU command, common sampling seed, all six checkpoint digests and paired analysis at `e3a87ef0`. Verified the sealed manifests and recomputed the prospective sensitivity mask from the frozen training audit. Five textbook problems match the six protected K12 rows. The non-sealed smoke exercised sampling, Lean scoring and the paired comparison. The laptop then began the fixed 13,824-attempt run, and the control produced its first generations. [Run status](../../experiments/strategy-decomposition/textbook-strategy-transfer/status.md)

The local textbook transfer worker exited successfully at 05:38:28 UTC. All six checkpoints completed 2,304 attempts each. The five holdouts produced 5–20 live target hits each, and the shared control produced 26–34 hits per detector. The control's hits covered only one or two of the 72 problems per detector. Independent reviewer recount remains pending. [Aggregate results](../../experiments/strategy-decomposition/textbook-strategy-transfer/results.md)

## 2026-12-08 — Design an opportunity-labeled strategy-selection experiment

Drafted an m14 pilot with matched problems favoring different proof routes, an optional-route stratum, a pre-RL development gate and a locked test. The primary comparison measures selective use after verifier-guided expert iteration versus matched replay. The proposal requires independently reviewed new exercises and a compute budget before launch. [Experiment design](../../experiments/strategy-decomposition/strategy-selection-rl/proposal.md)

## 2026-12-08 — Assemble the m14 evaluation from scraped sources

Scanned 411 source rows and found 385 eligible exercises with verified routes. The [evaluation set](../../experiments/strategy-decomposition/strategy-selection-rl/eval/README.md) has seven development pairs, nine locked test pairs and one optional test exercise. The 34 saved witnesses passed a second Lean check and a separate traversal of the proof citations. No checkpoints were sampled. The [proposal](../../experiments/strategy-decomposition/strategy-selection-rl/proposal.md) now uses these splits. The training pool and its overlap audit remain outstanding.

## 2026-12-08 — Launch the m14 strategy-selection development gate

Registered the two checkpoint hashes, panel hashes, common seed and local CPU launch at `2278c7d0`. The worker verified the sampler, checkpoints and Lean 4.36.0, then began the 896 development attempts. [Experiment status](../../experiments/strategy-decomposition/strategy-selection-rl/status.md)

The worker completed all 896 attempts and stopped before RL. Full-data and m14 target uses were 8/224 and 2/224, respectively. Both checkpoints used the target on every valid target-stratum proof. The 2.68-point gap and 25% retained solve rate missed their thresholds. A separate raw-generation recount matched the decision. The locked test remains unscored. [Gate report](../../experiments/strategy-decomposition/strategy-selection-rl/results.md)

## 2026-12-08 — Propose measuring m14 strategy reliability

The [follow-up proposal](../../experiments/strategy-decomposition/m14-strategy-reliability/proposal.md) compares target-focused expert iteration and matched replay from the frozen m14 checkpoint. It specifies a fixed four-round rollout budget, a common locked-test baseline and a paired control for broader improvements in solving. The training pool and launch configuration still need to be built.

## 2026-12-08 — Build the m14 reliability pilot

Built the [rollout and replay pools, paired worker and capped launcher](../../experiments/strategy-decomposition/m14-strategy-reliability/proposal.md#frozen-inputs-and-launch). The deterministic bundle uses 512 Lean-verified rollout witnesses and 20,000 clean replay records. Its CPU fixture exercised both updates, scoring, resume and the empty-round path. Both arms consumed 22,864 non-padding tokens over four fixture updates. The shutdown suite passed 17 offline tests. The locked test was preserved for the registered run. No paid pod was launched. [Preflight receipt](../../experiments/strategy-decomposition/m14-strategy-reliability/preflight.json)

## 2026-12-08 — Repair m14 GPU selection

The launch stopped during the catalog check, before pod creation. The supervisor now checks both secure 80 GB A100 variants and selects the lower eligible quote within $2.50/hour. The discovery check returned $2.09/hour for PCIe and $2.19/hour for SXM, both with low stock. The offline plan and 27 launcher and chain-choice tests passed. The experiment awaits a fresh launch.

## 2026-12-08 — Consolidate the strategy holdout experiments

The [workstream results](results.md) cover the corpus audit, chain experiments, 23-candidate screen, five trained screen holdouts and textbook studies. A recount of the saved m14 verdicts matched the aggregate live-use counts. On the nine locked target problems, baseline, final expert iteration and final replay had 3, 16 and 46 hits in 288 attempts each. The two final arms reached the same two problems. Independent review of the later studies and restoration of four empty local checkpoint files remain open.

## 2026-12-08 — Propose a connected three-step holdout

The [proposal](../../experiments/strategy-decomposition/three-step-recovery/proposal.md) starts with an exposed-model panel check before any filtered pretraining or RL. A full K12 scan found 57 proofs with the connected triple. Dropping those preserves 2,434 forward-chain proofs and 7,703 application-to-left-conjunct proofs before protected-overlap filtering. The panel and generated-proof detector still need to be built.

## 2026-12-08 — Freeze three-step panels and stage the exposed-model check

Built 192 development, 512 rollout and 256 locked prompts. All 960 reference tactics passed Lean 4.36.0. A separate graph traversal reproduced their target labels. The [registered stage-1 runner](../../experiments/strategy-decomposition/three-step-recovery/proposal.md#stage-1) ships only the development input and all three full-data checkpoints. A one-hour job cap, pod-side deletion and independent laptop confirmation protect this stage. Local shutdown fixtures covered completion, error, staging timeout, deadline, signal and upload failure. The development gate has yet to run.

## 2026-12-09 — Three-step exposed gate passed and holdout training staged

Full-data seeds 0–2 passed with 434, 491 and 433 connected hits per 2,048 target attempts. The [training registration](../../experiments/strategy-decomposition/three-step-recovery/holdout-registration.json) freezes 154,937 proofs. The pinned loader verified 1,239,438 encoded pairs with zero skips. The first holdout launch attempt stopped at the Hugging Face connectivity check before pod creation.

## 2026-12-09 — Three-step holdouts completed

Added the completed run to the [master results](results.md#6-holding-out-a-connected-three-step-strategy). A recount of the saved development verdicts reproduced 281, 503 and 267 connected hits in 2,048 target attempts for holdout seeds 0–2. All three exceeded the five-hit ceiling. The experiment stopped before RL.

## 2026-12-13 — Add the three-step result to the Claude doc and write the formal report

No experiment ran. The Claude doc [Strategy Decomposition Results](https://claude.ai/artifact/EpvYaYGDdsb1U3Qr9KNwv8) now carries the three-step holdout as section 6, copied from [results.md](results.md#6-holding-out-a-connected-three-step-strategy) without a new recount. A formal write-up built from that doc is at [Strategy holdouts in natural deduction: elicitation or emergence?](https://claude.ai/artifact/4FwGyTgJcs7ebZnft1SbwK). It orders the experiments by argument, adds per-seed chain rates and valid-proof rates from [chain-recovery/results.md](../../experiments/strategy-decomposition/chain-recovery/results.md), and closes with proposed next steps. Its split of strategy gains into valid-proof rate and strategy share is post hoc and has had no reviewer recount. Open: the synthesis sections of the older Claude doc do not yet mention the three-step result, and none of the proposed next steps is registered or budgeted.

## 2026-12-14 — Add the strategy-holdout section to the group final report

No experiment ran. The formal write-up gained a Related Work subsection and a References list. A condensed section, "IV: Do Withheld Proof Strategies Emerge Under RL?", was inserted into the Final report tab of the group Google Doc, between the OLMO section and "Implications & Future Directions". It reuses numbers from the [master results](results.md) and [chain-recovery results](../../experiments/strategy-decomposition/chain-recovery/results.md) with no new recount. Open: the report's Executive Summary, Conclusion and References do not yet mention this section, and it has no figures.
