# Log (finetuning)

## 2026-10-10 — workstream created

Charles: create a `finetuning` workstream with the same structure as `textbook-problem` and
`pretrain-data`, and propose in its plan how to solve the elicitation problem, starting from two
ideas from the call: (1) fine-tune ~100 randomly chosen parameters on correct proofs and see how
much of the base-to-RL gap that closes, on the RL model too, as a description-length measurement
that should change with the amount of RL (GRPO or EI); (2) measure excess description length and
plot it against the area under the pass@k curve (k to 64).

Survey (no runs): read both existing plans and logs, the literature note (the "Donaway" idea is
Donoway, Joren, Roger and Leike 2026, *Excess Description Length of Learning Generalizable
Predictors*, arXiv 2601.04728; definitions confirmed from the paper's HTML: prequential
codelength minus n × final held-out loss, answer tokens only, algorithm held fixed), the
project's big-picture question 2 (the elicitation-to-emergence crossover), and Dan's bucket.
Found that Dan's bucket already holds every per-round checkpoint needed (EI r1–r8, GRPO
default / unlikely / passk / distinct, replay-only control, ladders from five Stage-1 starts; 3
seeds) with k = 256 per-problem dumps, and that his grpo-best analysis already splits
`rl_targets` into base-solved / base-rare / never-solved groups where GRPO pass@k solves 0.27 of
the never-solved group at k 256 against EI's 0.05. His rl-from-ckpt run has a one-step
base-support measure (worst-step log-prob of the reference predicts ladder solves, x50 ≈ −11
nats) that the plan's M4 generalises.

Written: `docs/finetuning/{plan.md, notes.md, questions.md, spend.md}`, skeletons
`code/finetuning/`, `experiments/finetuning/`. The plan has seven measurements (M1 random-subset
fine-tunes, M2 EDL, M3 pass@k area with a sharpening / expansion split, M4 base support of RL's
proofs, M5 weight-delta anatomy, M6 steering, M7 sample complexity by family), seven
experiments F0–F6, with F0 (M3–M5) entirely CPU and zero-training, gates G0–G2, a ≈ $20 GPU
envelope pending confirmation, and a falsifiable statement of the crossover (H1–H3).

Next: T0 (fetch and hash checkpoints and dumps, pin Dan's commit in a MANIFEST), `passk_area.py`
and `support.py` with the G0 checks, F0 proposal, then F0 on the laptop. Nothing committed yet;
Charles has not asked.

Open questions: `questions.md` 1–7 (primary subject, seed-split fine-tuning, K for the area,
budget, using Dan's artefacts, coordinate vs subspace masks, the fixed algorithm A).

## 2026-10-10 (evening) — literature pass and ranked hypotheses

Charles: "Read some more recent literature on finetuning and elicitation. Propose different
hypotheses to test, with the source, and rank them by how useful they are compared to the work
already done between all the recent branches."

Read (abstracts and HTML pages, 2025–2026): Donoway et al. EDL theory and *Bits That Count* (ICML
2026), Morris et al. *Learning to Reason in 13 Parameters* (RL at 13 parameters matches full
fine-tuning, SFT needs 100–1000× more), *LoRA Without Regret*, Mukherjee et al. sparse RL
subnetworks, Zhu et al. off-principal updates, Shenfeld et al. *RL's Razor*, *Echo Chamber*,
*Spurious Rewards*, one-example RL, *SFT Memorizes RL Generalizes*, *RL Squeezes SFT Expands*,
*Beyond Reasoning*, *Beyond the 80/20 Rule*, Yue et al., *Invisible Leash*, the two-stage
shrink-then-expand view, diversity collapse via overtraining, curriculum RL beyond the base,
Cover@τ, ReLIFT, password-locked elicitation, the Elicitation Game, reference grafting,
unsupervised elicitation, *Base Models Know How to Reason*.

Surveyed every remote branch with two read-only subagents (git show only). Found that base
log-probabilities of RL proofs, sampling support to 1.2 M attempts, compute-matched and
replay-only controls, continued RL to r16, two family knockouts and steering vectors are done on
Dan's side, and that Leon's `benchmarking` branch ran EDL, steering (null), weight
interpolation (α 1.25 doubles pass@128) and pass@4,096 on the 3.2M models, with EDL tracking
starting loss (Spearman 0.94). Nobody has measured weight-space anatomy, parameter-count-limited
fine-tunes or RL, KL-minimality, or single-example teachability beyond excluded middle.

Written `docs/finetuning/literature_hypotheses.md`: a done-already table, the reading list with
links, 14 hypotheses in three tiers (A: masked RL vs SFT parameter counts, intrinsic dimension of
the gap, weight-delta anatomy, single-example teachability per family; B: delta extrapolation,
per-round support-class histogram, overtraining variant, starting-loss-controlled EDL, k 4,096
curve; C: spurious rewards, steering, Cover@τ, boundary curricula, checkpoint averaging), and
the consequences for the plan. `plan.md` § 3 carries a revision note; M6 is dropped.

Next: T0 as before, with M5 and M1 first. Needs Charles: whether the workstream may run the
small masked GRPO arms of H1 (≈ $18) and the overtraining ladder of H7 (≈ $5); recorded in
`questions.md` 8–9. Nothing committed.

## 2026-10-10 (afternoon) — mock timing for the EDL / random-subset measurement (laptop CPU, $0, not pre-registered)

Charles asked whether a mock of Donoway's method can be done quickly and how many fine-tune steps it
needs. Scratch work only (session scratchpad `scripts/mock_edl_timing.py`, `scripts/steps_sweep.py`,
`runs/steps/*.jsonl`); nothing under `experiments/` yet, one seed, signs of life only.

**Setup.** Base `stage1_best12_s0_b1200.pt`; proofs from Dan's seed-0 ladder artefacts
(`best-state/artifacts/bs/la_T1_best12_s0/found_{1,8}.jsonl`, 20 MB / 405 MB). Stream = the 796
`rl_targets` theorems solved by round 8 but not at round 1 (k 32), one proof each, 128 train / 128
held-out (`new_train128.jsonl`, `new_held128.jsonl`). Loss = Dan's `state_train.loss_on` (nats per
action token, `state_env.decompose` pairs), 8 proofs per step, AdamW, no replay, no schedule. Proofs
not yet re-judged by the pinned verifier (Lean-judged by Dan's env); do that before anything is quoted.

**Timings (M1 Pro, 6 torch threads, one process):** load + decompose < 1 s; forward-only coding of
200 proofs 16 s; full step 2 s at 8 proofs, 15 s at 32; masked step costs the same (grad masking
saves nothing). Four processes in parallel run ≈ 4× slower each.

**Starting loss is tiny.** Base on held-out proofs of theorems it never solved: 0.081 nats/token
(found_1 proofs, the base's own samples: 0.038). A proof has ≈ 240 action tokens (13–14 pairs), so
≈ 29 bits per whole never-found proof before training. The elicitation gap per proof is a few bits.

**Steps needed (held-out loss, nats/token; n 128/128, 1 seed):**

| arm | lr | step 0 | 16 | 32 | 64 | 128 | 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full (9.56M) | 3e-4 | 0.082 | 0.062 | **0.059** | 0.061 | 0.072 | 0.072 |
| 10,000 random | 3e-3 | 0.081 | 0.077 | 0.073 | 0.069 | 0.0625 (still falling) | – |
| 10,000 random | 3e-4 | 0.081 | 0.081 | 0.080 | 0.080 | 0.076 | – |
| 100 random | 3e-2 | 0.081 | 0.081 | 0.080 | 0.079 | 0.0775 | – |
| 100 random | 3e-3 | 0.081 | 0.081 | 0.081 | 0.081 | 0.080 | – |
| 100 random | 3e-4 | 0.081 | 0.081 | 0.081 | 0.081 | 0.081 | 0.082 |

Reading: full fine-tune peaks at ≈ 32 steps (≈ 2 passes over 128 proofs) and overfits back to the
starting loss by step 128, so θ* for EDL needs early stopping, not Dan's 600 steps. 10k random
parameters (0.1 % of the weights) at lr 3e-3 recover most of the full gain by step 128 with no
overfitting yet. 100 parameters move only at lr 3e-2 and slowly. The step count is therefore a
function of d and lr; M1 must tune lr per d (or sweep) and train to a held-out stopping rule.

**Next:** proposal `experiments/finetuning/edl_mock/` (streams from seed 1's ladder so no evaluated
model trained on the exact proofs; prequential blocks of 8 with retrain-from-start to the stopping
rule; base, r2, r4, r8; pinned-verifier re-judge; renaming-class audit against the 72 and test files),
then run detached on the laptop (≈ 1 h). Open: lr per d for M1; whether to measure d₉₀ by held-out
loss or by solve rate.

## 2026-10-11 — edl_mock ran (first Donoway measurement on Dan's family; laptop, $0, pre-registered)

Proposal, code (`code/finetuning/edl_stream.py`, `edl_mock.py`) and launch committed as 1f2eb39 before
the run. Streams: 128 + 128 never-solved proofs from seed 1's ladder, 0 verifier rejections, 0 leaks.
Eight runs, 36 min wall. Full arm, never-solved stream, EDL bits/example: base 4.81, r2 1.73, r4 0.34,
r8 0.15 (monotone, as predicted) while r2/r4/r8 share the same starting held-out loss 0.054–0.056, so
EDL separates what starting loss does not. Control: base 0.44, r8 1.50 (the latter above prediction,
flagged). m10k random weights: 69 % (base) / 81 % (r8) of the full arm's held-out reduction. Per-proof
costs are heavy-tailed (13 proofs = 27 % of bits). Details in `experiments/finetuning/edl_mock/results.md`.
Not committed after the run; recount by an independent agent requested. Next: orderings × seeds × rounds
(plan F2, cheap version), GRPO rounds, tuned A for restricted arms.

## 2026-10-11 (later) — bucket, Kaggle checklist, project overview doc

HF token in `.env` verified (fine-grained, repo.write; write-then-remove test on `hf://buckets/cyu-later/nd-rl`
succeeded; bucket set private then back to public at Charles's request). Wrote `docs/finetuning/kaggle_checklist.md`
and question 10 (answered). Produced an interview-review overview of everyone's work (data → pretraining → RL →
evaluation) as a Claude Doc from four read-only branch surveys; attribution caveat recorded there: the take-home
skeleton (spec, verifier, test files) is upstream, not Robbie's; Robbie's verified work is the pretraining recipes.

## 2026-10-12 — Kaggle inputs dataset created

Staged `~/.cache/nd-rl/kaggle_dataset/` (stage.sh: 3 bases + ladder r1–r8 × 3 seeds, found_1/found_8 × 3 seeds, Dan's
worktree archive at 0c492902, nd-rl code at 1f2eb39, EDL streams, MD5SUMS; 2.0 GB, 40 files). Kaggle MCP has no
create-dataset tool and its session stayed unauthenticated after reconnect; used the CLI (`uv tool install kaggle`).
Kaggle's new scoped API token reads but returns 401 on every upload; the legacy API key works. Created private dataset
`cyulater123/nd-rl-dan-inputs`, status ready (ckpts.zip 920 MB, found.zip 33 MB, code.zip 25 MB, streams.zip). Charles
spent ≈ 30 min of GPU quota on the checklist's test cell (session left running); checklist now says to stop sessions.

## 2026-10-12 (later) — F2 cheap run prepared (edl_trajectory), not launched

- `code/finetuning/edl_mock.py`: `--device` (GPU), `--order_seed` (permutes the 128-example stream before prefixing;
  absent = file order, so edl_mock reproduces), `--save` (θ* in Dan's `{cfg,state,tok_mode,extra}` format; smoke-tested:
  reloads with his `load_ckpt`). `edl_stream.py`: `--base_seed/--donor_seed`.
- Streams for seeds 1 and 2 built from the staged found files (donor = (s+1) mod 3): s1 new pool 736, 1 pinned-verifier
  reject, 0 leaks; s2 new pool 996, 0, 0; ctrl pools 3155 / 3089, 0 rejects, 0 leaks. 128 + 128 each. Manifests in
  `experiments/finetuning/edl_trajectory/data/s{1,2}/manifest.json`; s0 is edl_mock's pair.
- `experiments/finetuning/edl_trajectory/`: proposal (87 runs: 3 seeds × 9 checkpoints × 3 orderings on new_s, plus base/r8
  on ctrl_s; expected monotone EDL in every seed with ordering SD below the base−r8 gap), `kaggle/edl_f2_kernel.py` (script
  kernel: md5 checks, one worker per GPU, ordering-0 first, resumable, 6 h / 3-failure stop rules, status/summary/tarball,
  best-effort HF upload) and `kernel-metadata.json`. Dry run on the laptop in smoke mode (2 tiny runs, cpu).
- Second Kaggle dataset `cyulater123/nd-rl-code-streams` (code snapshot at the commit + streams, small, versioned often)
  staged by `~/.cache/nd-rl/kaggle_code/stage_code.sh`; the 2.3 GB `nd-rl-dan-inputs` stays static.
- Launch is one command (`kaggle kernels push -p experiments/finetuning/edl_trajectory/kaggle`) and uses Kaggle GPU quota
  from that moment, so it waits for Charles. Next after the run: pull outputs, results.md with 20 raw rows read, recount,
  then GRPO / replay-control checkpoints (dataset v2) and the from-scratch learner.
- 2026-10-13 audit of the six streams against the textbook test split, derived rows, Dan's heldout and transfer
  (`experiments/finetuning/edl_trajectory/data/audit_testsplit.json`): 0 matches except s0 ctrl_held (1 heldout twin,
  1 transfer twin; held-out only). Dan's `source: textbook` label on rl_targets means textbook-shaped generator schemas
  (`lpool_assemble.py`), not textbook problems.

## 2026-10-13 (later) — scoring rule switched to Lean; workstream files updated

CLAUDE.md now says Lean 4 alone decides (through `code/textbook_problem/lean.py` and the pinned `lean_tools`); the ND
verifier is a second opinion and pre-switch numbers are "ND-scored".
- New `code/finetuning/lean_judge_streams.py`: Lean-judges every stream proof, ND as second opinion, writes
  `data/s<seed>/lean_judge.json` and a `lean_judge` block (with `lean --version`) into each manifest. Result: Lean 4.35.0
  accepted 1,536/1,536 (12 files × 128), 0 disagreements. Streams, Kaggle dataset and edl_mock numbers stand.
- `edl_stream.py`: `--judge lean|nd` (default lean) decides admission; the other checker's verdict is counted
  (`nd_lean_disagree`); the leak filter runs first and a bounded prefix of the pool is judged.
- Docs: plan (scoring protocol, M3 cost, § 7 fixed items, § 9 labels), notes (Lean section, dan_metrics, disagreement
  note), questions 5 and new 13, kaggle checklist (streams line, E scoring line), edl_mock results and proposal addendum,
  edl_trajectory proposal data paragraph. The textbook-problem / pretrain-data / ws3 docs were not touched (other
  workstreams; several of their files are mid-edit in the working tree).
- Not re-run: nothing. The EDL kernel scores no proofs, so the Kaggle run is unaffected.

## 2026-10-13 (evening) — elicitation frontier (Donoway et al. NeurIPS 2025) prepared

Charles pointed at *Quantifying Elicitation of Latent Capabilities in Language Models* (read in full; protocol summary in
`literature_hypotheses.md`) and chose: follow it, budgets = its first nine points (10–100,000), 2 ladder seeds, 2 mask
seeds, loss improvement + solve rate as performance, 4-point lr grid per budget, streams rebuilt to 256/128/128, random-init
teaching control on seed 0.
- `edl_stream.py`: `--splits name:n,...` and `--streams`; streams built for s0–s2 (Lean-judged; s1 has one ND/Lean
  disagreement, Lean accepted); `audit_streams.py` (new, reusable): 0 renaming-class hits against the 72, fork tests,
  textbook test split, derived rows, Dan's heldout/transfer (`data/audit.json`).
- `lora_frontier.py` (new): rank-8 LoRA on the 24 block linears (pool 270,336), k random entries by gradient mask, AdamW
  constant lr, patience-2 convergence on validation loss, best-val restore, first-epoch MDL + frozen codelength, test loss,
  masked-entries check, `--budget full`, `--random_init`, adapter save/load, sampling through Dan's `env_generate`
  (fp32 autocast patch for pre-Ampere GPUs). Smoke on CPU: k=100 lr 0.1 2 epochs val 0.0954→0.0929; full lr 3e-4 2 epochs
  0.0954→0.0530; random init val0 4.81; 2 samples × 4 theorems generated, reloaded, Lean-judged (0/8, as expected for a
  2-epoch k=100 model on never-solved theorems). CPU is slow (≈ 250 s/epoch).
- `judge_samples.py` (new): Lean-judges sampled proofs, avg solve rate + pass@k per point, ND as second opinion.
- `experiments/finetuning/elicit_frontier/`: proposal (expected numbers, measures, stop rules), status, `kaggle/`
  (`frontier_kernel.py`: 95 points, lr grid then sample best; metadata). Dry run on the laptop in smoke mode started.
- Next: dry run passes → commit → `stage_code.sh` + dataset version (adds `streams_frontier/`) → Charles pushes the kernel.
- 2026-10-14: Lean metadata recheck (frontier manifests now carry the Lean re-judge block; builder records lean_version;
  dataset v3 = code 8d0411e). Resume workflow for both kernels: `kaggle_resume/` folders whose metadata attaches the first
  run's output as a kernel source; the kernels restore finished points/runs from it and skip them; a frontier point whose
  adapters are gone retrains its best lr. Tested locally (skip path 30 s; retrain path one lr + sample, DONE). Charles: Kaggle
  runs two GPU kernels at once, so both kernels can be pushed together. Frontier dry run also confirmed the B-zero quirk:
  69 of 100 selected entries moved.

## 2026-10-14 (day) — frontier run 1 quarantined, run 2 lost; EDL trajectory session lost

- **Frontier run 1** (kernel v2, T4×2, 3.62 h): 15 of 95 points attempted, 7 ok; the 8 "failures" were the sampling step
  (batch 1024) running out of memory after training had finished, three in a row tripped the stop rule. Kaggle's ERROR
  label was the `/kaggle/working/code` shadowing of the stdlib `code` module in nbconvert; outputs intact in
  `kaggle_output/` and `runs/`. Lean-judged locally (4.35.0): base s0 mask 0 solve 0.006/0.031/0.039/0.113/0.182 at
  k = 10/100/300/1k/3k vs 0.313 full, random-init full 0.001; gap closure (loss) 0.05 → 1.00 across k = 10…100k; six
  bests at grid edges; one seed, interim `results.md`. Timing: ≈ 20 s per epoch on a T4, so the 95-point grid would have
  taken ≈ 46 GPU-h instead of the planned 7–8.
- **Fixes committed** (768b3cc, 8123309): sampling halves its batch on OOM; code snapshot under `/tmp/nd_rl_code` in both
  kernels; adapters kept in the tarball; two-lr grid per budget + random-init at three budgets (80 points, 160 runs;
  proposal addendum, questions 17); fp16 autocast + GradScaler for training with fp32 eval and a paired fp32/fp16 check
  (addendum 2) after Charles chose "the recommended one"; `judge_samples.py`, `edl_stream.py`, `lean_judge_streams.py`
  ported off the retired ND verifier (questions 18); `kaggle_fetch.py` for paginated output listings.
- **Frontier run 2** pushed 15:17:25Z as `nd-rl-elicit-frontier-resume` v1 (Kaggle refused the ERROR'd kernel as a source,
  so it started all 80 points from scratch). **Lost** at 16:18–16:23Z together with the **edl_trajectory** session
  (13 h in): both ERROR with no log, no output, empty failure message; quota meter 4.17 h of 30 h used, lost sessions
  uncounted (questions 19). No EDL numbers exist; nothing from run 2 to merge.
- **Mitigation:** `ND_SHARD="i/n"` in the frontier kernel and `kaggle_shards/s0–s3` (20 points, 40 runs each; laptop
  dry run passes for all four); `nd-rl-gpu-diag` one-minute GPU kernel pushed 16:26Z as a health check.
- **Next:** Charles's go → push shards two at a time, pull each with `kaggle_fetch.py`, merge `points/` with run 1
  (shards override), paired fp32/fp16 check, judge, results. EDL rerun: time one run on a T4 first, then shard.
- Open: why Kaggle dropped both sessions (web UI log?); whether the quota meter charges lost sessions later.

## 2026-10-14 (evening) — elicit_frontier run 2 complete (80/80 points), write-up, EDL trajectory still unrun

- **Losses explained:** the 16:20 UTC loss of both Kaggle sessions was `ERRORED_MOUNTING_DATASET` on the 2.3 GB
  nd-rl-dan-inputs (Charles read the web log; questions 19). Quota was not involved (meter 4.17 h then). Mitigation:
  `ND_SHARD=i/n` in the frontier kernel + `kaggle_shards/s0–s3`; a GPU diag kernel confirmed healthy sessions.
- **Run 2 as four shards** on Charles's go (16:34Z): s0/s1 pushed at once (Kaggle rejects a third GPU push, no queue), a
  laptop orchestrator pushed s2/s3 as slots freed; all four DONE 20/20 (1.06 / 1.31 / 1.35 / 1.33 h on T4×2; meter
  charged 5.06 h → T4×2 counts 1 h/h; 20.8 h quota left). fp16 check: all seven pre-registered pairs agree with run 1's
  fp32 to ≤ 0.0001 nats; the random-init full fine-tune (not pre-registered) differs by 0.02.
- **Untrained baselines** sampled on the laptop CPU (`runs/baseline/`): base 0.007 / 0.015, **r8 0.854 / 0.859** solve
  on the "new" stream → the stream is new for the base only; r8's fine-tunes lower its solve rate (questions 20).
- **Results** (`results.md`, recounted independently from raw files, all tables match): base loss k50 = 442 / 707
  entries (LOO 440–477 / 660–713), k90 5,500 / 8,900; solve k50 2,500 / 6,000; emerged theorems 2 → 10 → 17 → 34 → 42 →
  47 (seed 0, k = 300…100k) vs 41 for the full fine-tune; mask-seed spread ≤ 0.06 at k ≥ 100; r8 loss k50 249 / 556
  (left of base, 1.8× / 1.3×, not the pre-registered 3×, and confounded); random init: zero complete proofs at every
  budget, 0.001 at full, loss-based control statistic mis-specified (questions 21); loss frontier leads solve frontier
  by ~0.75 decades (questions 22). Two ladder seeds = signs of life.
- `analyze_frontier.py` added (frontiers, fits with LOO, bootstrap CIs over theorems, emerged counts, figures);
  run-1 points moved to `runs/points_run1/`; spend.md rows; status DONE 19:35Z.
- **Not done:** EDL trajectory (session lost; rerun needs a timed single run + shards and Charles's go); textbook-72
  scoring of the adapters (plan F4; needs a proposal with a frozen model list and Charles's go); third ladder seed.
- Open: r8-native stream (q20); whether to keep the loss-based control column (q21); Kaggle mount flakiness for the
  2.3 GB dataset (a slim dataset with the four ckpts would cut exposure).

## 2026-10-15 (overnight session, continued from 2026-10-14) — textbook_transfer DONE

- **Ran:** `experiments/finetuning/textbook_transfer/` (proposal 7a6770f before the run). 20 frozen `elicit_frontier` models
  (base and r8 × ladder seeds 0, 1 × {untrained, mask-0 adapter at k = 100, 1,000, 10,000, 100,000}; `models.json` with md5s)
  sampled 8× at T 0.8 on the sealed 72 and the six scraped textbook sets (473 problems), laptop CPU, 20:31Z–02:51Z, $0; Lean
  4.35.0 judged once. New code: `code/finetuning/eval_textbook.py` (adapter sampler; pre-run check 0.109 vs the T4's 0.107
  in-stream), `analyze_transfer.py`, `audit_streams.py --extra`. Two restarts: two long-lived workers slowed 20× when their
  memory (up to 3.9 GB each at batch 256) pushed the laptop into its compressor; one process per set and batch 64 fixed it.
- **Learned (two seeds, signs of life; recount in `run/recount.md`):** the base's in-stream gain transfers partly: flat to
  k = 1,000, then 0.23 of the base-to-r8 gap on the 72 at k = 10,000 and 0.44 at k = 100,000 in both seeds (0.254 / 0.252 vs
  0.142 / 0.151 untrained, r8 0.394 / 0.380), 6 emerged problems per seed; scraped sets 0.39–0.65 of the gap. Transfer needs
  the solve-frontier budgets (k ≥ 10,000), not the loss-frontier ones (k50 442 / 707). Every r8 adapter is below the untrained
  r8 on the 72 (−0.014 to −0.082) with no emergence. hand14 0 for all 20. The full fine-tunes are lost (q23); k = 100,000
  stands in.
- **Next:** reviewer recount into results.md (running at the time of this entry); Charles's decisions on the EDL trajectory
  rerun (timed single run + shards), a third ladder seed for both frontier and transfer, retraining the full fine-tunes (q23),
  an r8-native stream (q20).
- Open: q23, q24; whether the k = 10,000 rung's r8 "least loss" pattern (both seeds) is the learning-rate grid rather than k.

## 2026-10-15 (same overnight session) — edl_trajectory rerun DONE

- **Ran:** Charles cut the grid to 2 seeds × {base, r2, r4, r8} × 3 orderings + 4 controls = 28 runs (addendum db3aa74), one shard
  kernel per seed (`kaggle_shards/`, `ND_SEEDS`/`ND_ROUNDS` knobs), pushed 03:30Z and 03:35Z; both DONE within 9 minutes, 28/28 ok,
  ≈ 0.29 h of quota. A run is ≈ 65 s on a T4, so yesterday's 13-hour RUNNING session was hung on the mount, not computing. Kaggle's
  file download returned 502 pages for ~15 minutes after shard 1 ended; the poller's first pull was HTML and was redone with
  validation (status.md / jsonl parse) before the merge. New: `code/finetuning/analyze_edl.py`.
- **Learned (two seeds, signs of life):** EDL on the never-solved stream drops from 5.4 / 5.9 bits per example at the base to
  1.8 / 2.7 at r2 in both seeds, every base ordering above every r2 ordering; after r2 seed 0 falls on (0.9, 0.1) and seed 1 does
  not (3.5, 3.3), with between-ordering ranges of 1–3 bits that swamp the differences. The prequential cost without the L_test
  subtraction falls monotonically with round in both seeds. L_test noise across orderings (≤ 0.008 nats per token ≈ 2.9 bits
  per example) is the source; one r8 run has negative EDL. Controls 0.3–1.6 bits, order flips between seeds. The edl_mock
  seed-0 ordering-0 numbers are reproduced within 0.6 bits.
- **Next:** reviewer recount into results.md (running); F3 plot with the robust base-vs-post-r2 EDL point; Charles's calls on the
  third seed (streams s2 built), r1/r3/r5–r7 (28 more runs ≈ 0.3 h), more orderings per checkpoint to shrink the EDL noise, and
  the full-fine-tune retrain (q23).
