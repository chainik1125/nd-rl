---
written_on: 2026-11-30
written_by: agent:codex
---

# Which base models rarely reproduce an omitted proof strategy?

**Decision.** Shortlist frozen, pre-RL checkpoints whose **observed strategy-use rate is at most 0.1%** (one in 1,000 attempts) on fresh confirmation prompts at each tested temperature. Apply the cutoff separately to the excluded unit and the named strategy. A model can qualify with a few verified uses if it retains the component skills and the full-K12 control readily produces the strategy. The training intervention still removes every written instance of the excluded unit. Return an empty shortlist if no checkpoint qualifies. RL belongs to a subsequent proposal.

The Apply → Apply holdout illustrates both ways this screen can fail. On three-premise problems the holdout already used the chain in 14.7% of attempts before RL, averaged over three seeds. On the five-premise chain-choice panel all nine checkpoints produced zero intended chains in 73,728 attempts, but five premises exceeded the training range and most models rarely reached a valid inference. Neither result identifies the base models sought here. [Chain-recovery results](../chain-recovery/results.md) · [Any-order results](../chain-choice-any-order/results.md)

## Three ways to decompose the same proofs

Screen **23 holdouts** across nine proof tasks. Seven tasks have all three training exclusions. Projecting a function before application (m12) and projecting twice (m21) each have a single family-level holdout. The original IDs are stable. Each holdout uses seed 0, Dan’s 9.56M architecture and the same optimizer update budget, with a shared full-K12 control. Seeds 1 and 2 are reserved for a separately budgeted replication of shortlisted holdouts.

<a id="training-pools-for-the-27-models"></a>

### Training pools for the 23 models

Pretrain size counts the original K12 records left after the shared textbook-overlap exclusion and the model-specific strategy exclusion. The strategy column counts every original certificate with a written match, including unused lines. Each triplet uses a common evaluation task and increasingly broad training exclusions. The source corpus contains 155,000 proofs.

| Model | Decomposition | Task or behavior removed from pretraining | Original proofs matching strategy | Extra protected rows removed | Pretrain size (proofs) |
|---:|---|---|---:|---:|---:|
| 1 | Exact block | Classical reductio · `DN(NEGI)` | 7,548 | 6 | **147,446** |
| 2 | Specific dependency | Use a derived double negation to conclude its positive formula | 16,703 | 6 | **138,291** |
| 3 | Family dependency | Contradiction → Contradiction | 31,625 | 4 | **123,371** |
| 4 | Exact block | Apply in both cases · `ORE(_,_,IMPE,_,IMPE)` | 1,048 | 6 | **153,946** |
| 5 | Specific dependency | Both case branches end in implication application | 2,362 | 6 | **152,632** |
| 6 | Family dependency | Apply → Cases | 22,447 | 6 | **132,547** |
| 7 | Exact block | Build a pair, then apply · `IMPE(_,ANDI)` | 1,161 | 6 | **153,833** |
| 8 | Specific dependency | Use a constructed conjunction as the argument of an implication | 2,446 | 5 | **152,549** |
| 9 | Family dependency | Construct → Apply | 5,400 | 5 | **149,595** |
| 12 | Family dependency | Project → Apply | 579 | 6 | **154,415** |
| 13 | Exact block | Pair an application result · `ANDI(IMPE,_)` | 1,267 | 6 | **153,727** |
| 14 | Specific dependency | Use an application result as the left conjunct of a new pair | 7,760 | 6 | **147,234** |
| 15 | Family dependency | Apply → Construct | 19,525 | 6 | **135,469** |
| 16 | Exact block | End a conditional proof with a pair · `IMPI(_,ANDI)` | 8,327 | 6 | **146,667** |
| 17 | Specific dependency | Discharge an assumption with a newly constructed conjunction as the result | 11,815 | 6 | **143,179** |
| 18 | Family dependency | Construct → Conditional | 22,608 | 6 | **132,386** |
| 21 | Family dependency | Project → Project | 255 | 6 | **154,739** |
| 22 | Exact block | Inject a case result · `ORI1(ORE)` | 1,530 | 6 | **153,464** |
| 23 | Specific dependency | Use the result of case analysis to introduce the left disjunct | 2,554 | 6 | **152,440** |
| 24 | Family dependency | Cases → Construct | 12,087 | 6 | **142,907** |
| 25 | Exact block | Apply an introduced implication · `IMPE(IMPI,_)` | 489 | 6 | **154,505** |
| 26 | Specific dependency | Use a discharged implication in the function slot of an application | 963 | 6 | **154,031** |
| 27 | Family dependency | Conditional → Apply | 2,183 | 6 | **152,811** |

The training audit identified six K12 rows that overlap the sealed textbook set under the release's theorem-class checks. One matches directly under renaming. Five more match when goals are curried into premises. Every new training pool excludes all six, with four to six additional rows removed per model after its strategy exclusion. The historical full-K12 control was trained on the original corpus containing these rows. This is a small additional training-data difference in comparisons to that control. The 23 evaluation datasets and their thresholds stay as registered. [Frozen masks and audited counts](training-manifest.json)

All 23 removal masks and all 23 retained sizes are distinct in the K12 recount. Drop counts use the block partition, reiteration-transparent rule and slot matches, and directed family pairs respectively. The existing inventories also give an independent lookup for all block and family counts and the original three specific-dependency counts. [K12 block inventory](../k12-factorization/counts.json) · [Rule-dependency inventory](../k12-factorization/method-counts.json) · [Family-pair inventory](../k12-factorization/composition-counts.json)

The **exact block** partitions a written proof into two-layer units. A child must be privately used and owned by that block; an underscore is a reference from outside the block. The **specific dependency** follows citations through reiteration and shared steps, retaining the rule and input position. The **family dependency** follows those same citations and records only the producer and consumer families. For example, if a constructed pair is cited twice and one use supplies an implication's argument, the specific and family detectors count that use. The exact block detector leaves the shared pair outside that application block. For each triplet, freeze the three removal masks and verify on K12 that exact-block removals are a subset of specific-dependency removals, which are a subset of family-dependency removals. [Block algorithm and counts](../k12-factorization/counts.json) · [Block boundaries](../../../docs/strategy-decomposition/two-layer-signatures.md) · [Specific-dependency counts](../k12-factorization/method-counts.json) · [Family-dependency counts](../k12-factorization/composition-counts.json)

**Prediction to register.** At least one of the 23 checkpoints will meet the 0.1% confirmation cutoff under both required detectors and pass the control gates. On the common behavioral measure below, we also predict lower reproduction of the specific dependency after family-level exclusion than after exact-block exclusion. Report each checkpoint, including inconclusive cells. A qualifying seed-0 checkpoint is an individual candidate. A claim of reproducibility requires both reserved seeds to qualify in the follow-up.

## Run order: nine priority models, then fourteen

**Part 1 (9), in priority order:** `m03, m02, m06, m05, m24, m23, m01, m04, m22`. These are the holdouts for which we expect the lowest fraction of base attempts producing **any Lean-valid solution** on their fresh strategy-targeted problems. The ordering is a prediction made before sampling these checkpoints. The first six are stronger bets than the three exact-block holdouts.

| Priority | Model | Reason to run it early |
|---:|---|---|
| 1 | m03 · Contradiction → Contradiction | Removes 31,625 proofs, including strict reductio and alternative ways of chaining contradiction steps. Classical-only goals also restrict the available routes to a proof. |
| 2 | m02 · Classical reductio dependency | Removes all 16,703 demonstrations where a derived double negation feeds DN, even through shared lines. This directly targets the route in the core problems. |
| 3 | m06 · Apply → Cases | Removes examples where even one application feeds the case split. On the core problems the base has to close two branches and reach the same goal in each. |
| 4 | m05 · Apply in both cases | Removes the two-branch dependency regardless of how the proof lines are arranged. Single-branch examples survive, making transfer a concrete possibility. |
| 5 | m24 · Cases → Construct | Removes ways of building a result from completed case analysis, including both pairing and injection. A workaround must find a different proof, such as moving the construction into the branches. |
| 6 | m23 · Inject a case result | Removes left injection of a case result across all line arrangements. The core theorems still call for reasoning across both branches before producing the disjunction. |
| 7 | m01 · Exact classical reductio block | The classical-only problems make this the strongest exact-block candidate. Other arrangements of reductio remain in pretraining. |
| 8 | m04 · Exact application in both cases | The narrow exclusion still targets a proof that must coordinate two branches in the reference. A differently arranged proof can succeed. |
| 9 | m22 · Exact injection after cases | Lowest-confidence first-part pick. The target requires cases plus construction in the reference, but alternative proofs may be easy. It also completes the third matched comparison. |

The earlier, smaller-model reductio study gives a reason to prioritize classical reasoning. It used another model scale and evaluation procedure. As a second check, we counted live disjunction eliminations in the frozen omitted-K12 references: **100/100 for each of m04, m05, m06, m22, m23 and m24**. That verifies the branching workload in their reference solutions. It does not give a base solve rate or prove that every valid solution requires cases. We give these candidates priority over projection and straightforward pair construction, where a short alternative or recombination of retained steps seems more plausible. Keeping all three exclusions for each of the selected tasks breaks ties and gives three matched decomposition comparisons in Part 1. [Prior reductio evidence](../../../docs/method-ablation/plan.md) · [Frozen source problems and hashes](omitted-k12-manifest.json)

**Part 2 (14), in execution order:** `m09, m08, m07, m18, m17, m16, m27, m26, m25, m15, m14, m13, m12, m21`. This covers pair-then-apply, ending a conditional proof with a construction, applying an introduced implication, pairing an application result, and the two family-only projection holdouts. Keep this roster even if Part 1 yields qualifying checkpoints.

**How to check the prediction.** For every eligible trained model, report the fraction of all 2,048 fixed discovery attempts at T=1.0 that Lean accepts by any route, alongside the two detector-specific rates and the exposed control on the same prompts. Use **≤1% overall solve rate** (at most 20/2,048) as the descriptive definition of “extremely low” for this forecast. Publish the number of models meeting it in each part and the per-model rates, including valid alternatives. Report control-gate failures and missing cells separately. The registered **0.1% strategy-use cutoff** on fresh confirmation continues to govern the RL shortlist. A model can solve many problems by alternative routes while rarely reproducing the omitted strategy.

Finish the scheduled screens or record their terminal status for Part 1, then publish its interim table before starting Part 2. Freeze both rosters, scoring thresholds and data specifications up front. The two parts share the single compute ceiling below.

### Control-first execution after the m03 readout

Defer training m03 on this evaluation release. The full-K12 checkpoint missed the registered sensitivity threshold on both confirmation readouts. Preserve that result as inconclusive. The m01 and m02 reductio exclusions each have their own frozen problems and will be judged on their own paired control. If a later study revisits m03, develop problems on an independent pilot set, then register a fresh confirmation set before evaluating the holdout.

Run the other eight Part 1 controls in this order: `m02, m06, m05, m24, m23, m01, m04, m22`. From the repository root run `code/.venv/bin/python -u code/strategy-decomposition/runpod/base_screen_priority.py run`. The registered bundle hashes include the model-specific panels, shared seed-0 checkpoint and sampler. For model number N the five seeds are 610000 + 100 × N through 610004 + 100 × N, in the order omitted K12, discovery, retained skills, confirmation at 0.8 and confirmation at 1.0. The launcher uses one A100 at a time at up to $2.09/hour and charges all attempts to the existing campaign ledger. Each pod syncs its results and terminates before the next one starts. [Registered control bundles](priority-controls.json)

Run the same command with `status` to read the per-model decisions. It checks the pod receipt, pinned checkpoint, evaluation hashes and all five scored readouts. Train the eligible Part 1 holdouts in the registered order after the eight controls finish. Preserve a row for each deferred holdout when publishing the interim table. Apply the same eligibility rule to each of the 14 Part 2 controls before training that part. A passed control establishes eligibility for pretraining. Eligibility for RL still depends on the trained holdout's own results.

<a id="evaluation-datasets-for-models-0127"></a>

## Evaluation datasets for the 23 active models

Each holdout gets three fresh synthetic splits plus a separate readout on original problems omitted from its K12 pretraining pool. The planned release lives under `base-screen-1/eval-v1/` in the run bucket and its local mirror. The dataset IDs below map one-to-one to the training table. The synthetic splits and original-K12 readouts have been generated locally. Each JSONL prompt file contains only a sample ID and theorem statement. The corresponding `.refs.jsonl` holds the proof and evaluation labels. [Local release](artifacts/eval-v1/) · [Synthetic release manifest](synthetic-manifest.json) · [Example discovery prompts for m03](artifacts/eval-v1/m03/discovery.jsonl)

| Model / dataset ID | Focus of its challenge problems |
|---|---|
| 01 / `m01` | Derive a double negation in a discharged box and immediately eliminate it, varying the contradiction inside the box. |
| 02 / `m02` | Eliminate the derived double negation inside a larger proof where block ownership separates the two rules. |
| 03 / `m03` | Use another contradiction-to-contradiction edge, such as deriving falsehood from a clash and using it for explosion. |
| 04 / `m04` | Split a disjunction and apply an implication at the end of each branch, varying the branch formulas and their order. |
| 05 / `m05` | Apply in both branches of a split on a derived disjunction, with the extra producer included in the case block. |
| 06 / `m06` | Apply in just one branch and derive the common conclusion independently in the other. |
| 07 / `m07` | Pair two available facts as the argument to a supplied implication, varying conjunct order. |
| 08 / `m08` | Use a constructed pair as an argument when the function is also newly derived. |
| 09 / `m09` | Construct a disjunction by injection and pass it as the argument to an implication. |
| 12 / `m12` | Extract the function by right projection, or use a projected value as the argument. |
| 13 / `m13` | Apply a function and use its result as the left conjunct, with the right conjunct already available. |
| 14 / `m14` | Build a conjunction from an application result on the left and an independently derived result on the right. |
| 15 / `m15` | Use an application result as the right conjunct or inject it into a disjunction. |
| 16 / `m16` | Under an assumption, construct a pair and discharge the assumption with that pair, varying which component depends on the assumption. |
| 17 / `m17` | Derive a conditional with a pair as its result and then use the conditional inside a larger derivation that changes block ownership. |
| 18 / `m18` | Discharge an assumption with a newly introduced disjunction as the result. |
| 21 / `m21` | Compose projections along a path containing a right projection. |
| 22 / `m22` | Reach a conclusion by cases and immediately inject that conclusion into the left side of a disjunction. |
| 23 / `m23` | Use the cases result for two live purposes, including a left injection. |
| 24 / `m24` | Use a cases result as a conjunct or as the right alternative of a disjunction. |
| 25 / `m25` | Prove an implication in a box, then immediately apply it to an available argument. |
| 26 / `m26` | Apply a locally proved implication to a separately derived argument. |
| 27 / `m27` | Pass a locally proved implication as the argument to a higher-order premise. |

Each `mNN/` directory has the following files and exact sampling quotas.

| Split | Unique prompts per model | Composition and use |
|---|---:|---|
| `discovery.jsonl` | 64 | 48 core problems and 16 model-specific challenges. Sample 32 attempts per prompt at T=1.0. |
| `confirmation.jsonl` | 256 | 192 core problems and 64 model-specific challenges from reserved proof structures. Sample 64 attempts per prompt at each of T=0.8 and T=1.0. |
| `retained.jsonl` | 64 | 32 problems exercising the producer rule and 32 exercising the consumer rule independently. When the rules coincide, use two single-step contexts, such as projecting from a supplied conjunction with atomic versus compound output. Sample 32 attempts per prompt at T=1.0. |
| `omitted_k12.jsonl` | 100 additional | Original omitted K12 theorems. Run 32 attempts per prompt at T=1.0 for every trained holdout and its full-data control, including holdouts that fail discovery. |

**320 of each model’s 384 synthetic problems (83⅓%) directly target its omission.** Every discovery and confirmation reference must use the model’s excluded unit on a dependency path to the conclusion. Core references for every active model must satisfy all three live detectors for that task, so they test the same behavior on distinct theorems. The table gives the remaining quarter of each target split. For specific-dependency challenges require a live specific match and no written exact-block match. For family challenges require a live family match and no written specific match. For exact-block challenges require the exact live block in a different formula or proof context. All retained references must demonstrate their assigned component without either target match. The validation applies to reference proofs. Models see just the premises and goal, and Lean-valid alternatives count as solves. A reference proves that the strategy works on the problem; it does not establish that it is the only solution.

**8,832 distinct synthetic theorem classes.** Across all 23 datasets, the three synthetic splits are globally disjoint after variable renaming and premise permutation. Each theorem has up to three premises, uses the K12 vocabulary, and has a reference within the cap-12 proof-length range under the training convention. Generate from fixed task templates, including classical-only instances for reductio. Freeze discovery and confirmation template inventories separately. Use seed `27000 + 10 × model_id + split_id` with the numeric model IDs in the training table and split IDs 1, 2, 3 in the order above. Reject overlap with full K12, the planned RL prompt pool and repository evaluation sets. Generate unique instances for retained controls as well. If a quota cannot be filled, mark the dataset incomplete and revise its generator before registration.

Store model input separately from labels. In a keyed reference file save the Lean-checked proof, template and group IDs, stratum, all three detector verdicts and their cited lines. The release manifest records every input and reference hash, generator revision, seed, overlap audit and gate result. The exposed seed-0 control runs on **each model’s own files** under identical decoding settings.

**Generated release (2026-12-02).** The 23 model directories contain 1,472 discovery, 5,888 confirmation and 1,472 retained-skill prompts. The builder checked the labels against the written certificate and its conclusion dependencies, replayed every reference in the pinned proof-state environment, and checked all 8,832 proofs with Lean 4.36.0. It screened the theorem classes against full K12, the historical RL pool, the chain-recovery and chain-choice panels and the repository evaluation sets. Check any newly proposed future RL pool against the frozen release when that pool is built. The exposed-model sensitivity and holdout performance gates require model readouts.

The confirmation templates recover the first input by left or right projection from a supplied conjunction before running the target proof. A reiteration keeps that input external to the target block. For seven task families, half of the core confirmation problems also use the alternative exact-block schema. This is a systematic test of context transfer; the confirmation solve rates reflect that extra step. The three models in each complete triplet have matched core groups with identical template, premise count, goal connective, line count and maximum formula-depth bin. The released reference sidecars carry the group IDs and profile values.

Reproduce from the repository root with `ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 code/.venv/bin/python code/strategy-decomposition/build_base_screen_eval.py`. The builder writes into `artifacts/eval-v1/mNN/`, checks existing synthetic files against regenerated bytes before replacing them, and preserves the K12 readouts. [Builder](../../../code/strategy-decomposition/build_base_screen_eval.py) · [Proof templates](../../../code/strategy-decomposition/base_screen_templates.py)

### Original problems omitted from pretraining

For each model, select 100 distinct theorems from the exact K12 rows its exclusion removes. Keep the original premise order, goal and source proof. A theorem is eligible only if **every** K12 row in its theorem class was dropped for that model, including alternative proofs and variants under atom renaming or premise reordering. Check for overlap with protected evaluation sets and RL targets and verify each selected reference in Lean. The per-model manifest freezes the selected source lines and file hashes. Rebuilding verifies those same examples against the original K12 and their corresponding exclusions.

The local release contains **2,300 distinct original K12 problems**, 100 per active model. Each model has 484 evaluation prompts across its four splits. At 32 attempts per original problem this adds 73,600 holdout attempts and up to 73,600 exposed-control attempts. References were checked with Lean 4.36.0.

Run the omitted readout before any discovery-based early exit. Give the model only the original prompt and keep the K12 source line and reference certificate in a separate keyed file. Report the solve rate, pass@32, and rates of both the omitted unit and the named strategy on all attempts. A source proof can contain an unused match, so score its live and written-only matches separately. The full-K12 control was exposed to these examples. Report its results as an exposed baseline. Use the fresh synthetic confirmation panel for the 0.1% shortlist decision and report every omitted-panel hit alongside that decision.

[Dataset builder](../../../code/strategy-decomposition/build_omitted_k12.py) · [Local prompt and reference files](artifacts/eval-v1/) · [Per-model counts and file hashes](omitted-k12-manifest.json)

## How to compare the decompositions

For the seven tasks with a full triplet, the three models get different theorems. Before seeing outputs, match the **core** instances in triplets by proof skeleton, premise count, goal connective, reference length and formula depth (use predeclared bins for length and depth). Give each triplet a group ID. The challenge strata deliberately differ in their target behavior. Freeze and report both sets of results separately.

Score all three detectors on every accepted proof. For the two family-only tasks, report the holdout’s rates and its comparison with the exposed control. Restrict comparisons between training exclusions to the seven complete triplets. Publish the training-exclusion × detected-behavior table for each task. For comparisons between models, use the common named detector on the matched core, subtract the exposed control’s rate on each model’s own prompts, and resample matched group IDs for intervals. Differences can still reflect difficulty within a matched group. Use each entire synthetic screening split, including challenges, for its own shortlist decision and the fixed hit-count thresholds below. Report removed-row counts and primitive-rule exposure beside the detection rates.

## What to build and verify before training and evaluation

| Stage | Local evidence or outstanding work |
|---|---|
| Training exclusions | The 23 deterministic keep masks are built. Across 155,000 source proofs, the written exclusion labels matched the witnesses reconstructed from the canonical training actions. The audit checked nesting, the sealed-set exclusion, and each model's evaluation hashes and theorem overlap. The manifest includes pool and tokenized-record hashes, rule occurrences, proof lengths and premise counts. [Training manifest](training-manifest.json) · [Local masks](artifacts/training-v2/) |
| Scoring | The scorer replays raw model actions, checks the literal tactics with Lean on the registered prompt, and labels accepted proofs under all three detectors. It records live and unused matches, valid alternatives, failure reasons and denominators. CPU fixtures exercise both preliminary and confirmation boundaries, retained skills, control sensitivity, a conflicting retry and scoring after a restart. A SQLite transaction covers each shard. [Scorer](../../../code/strategy-decomposition/base_screen_score.py) · [Regression tests](../../../code/strategy-decomposition/test_base_screen.py) |
| Stage-1 worker | All 23 training bundles have registered hashes. Each contains its filtered training file, the pinned trainer and validation data, the scoring tools, and the model-specific panels. The worker checks exposure, publishes the checkpoint, and scores the holdout. The first live exposed control exercised storage and shutdown. A full CUDA holdout run remains to be observed. [Campaign registration](campaign-bundles.json) |
| Scaling | Run each part's control gates, check actual exposure logs from training, and benchmark the first eligible triplet against the shared budget. Qualifying models still require an independent recount of raw outputs. |

To rebuild from the repository root, use the following local entry points. The training mask is one byte per K12 source row in its original order, with 1 indicating retention. The export command writes the uncompressed JSONL consumed by Dan's loader. The worker should invoke `train_driver.py screen-train mNN` with the registered Stage-1 arguments. Before optimization, this entry point verifies the pool and every ordered state/action byte pair returned by the trainer. It writes the observed exposure totals and checkpoint hash after training.

```sh
code/.venv/bin/python code/strategy-decomposition/build_base_screen_pools.py build
code/.venv/bin/python code/strategy-decomposition/build_base_screen_pools.py export m03 /tmp/base-screen-m03.jsonl
DAN_FORK="$HOME/.cache/nd-rl/fork_dan" code/.venv/bin/python code/strategy-decomposition/train_driver.py screen-audit-loader
ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 code/.venv/bin/python code/strategy-decomposition/base_screen_score.py verify-references
```

For a sampled checkpoint, use `base_screen_score.py ingest DB MODEL ARM CHECKPOINT SPLIT TEMPERATURE RAW_JSONL` for each shard, then `report DB`. Supply the sampler's absolute attempt indices, or pass the registered starting index with `--k-offset` if a shard uses local indices. Resuming with overlapping identical records preserves the denominator. Conflicting records roll back the shard. The database retains each attempt's verdict, witnesses, source hash and line number for recount. Use `decide HOLDOUT_DB FULL_DB` for eligibility and `compare-core SPLIT TEMPERATURE DB1 ... DB6` for the matched, control-adjusted triplet comparison. [Mask builder](../../../code/strategy-decomposition/build_base_screen_pools.py) · [Trainer](../../../code/strategy-decomposition/train_driver.py)

### Automatic pod termination

#### Launching the 23-model campaign

From the repository root, use the campaign command below to start the eight remaining Part 1 controls, train eligible holdouts, publish the Part 1 table, and repeat for Part 2. The launcher checks each paired control before allocating its training pod. The existing m03 control is deferred on this release. A control with insufficient sensitivity produces a deferred row in the table even when its training bundle exists.

```sh
nohup code/.venv/bin/python -u code/strategy-decomposition/runpod/base_screen_campaign.py run \
  >> experiments/strategy-decomposition/base-strategy-screen/artifacts/campaign.log 2>&1 < /dev/null &
```

Use `plan` in place of `run` for an offline check and `status` for a read-only progress report. Rerun the same campaign command after an interruption. The ledger and pod-specific exit receipts identify completed jobs. All 46 bundle hashes and both ordered rosters are registered. The $2.09/hour price ceiling and shared campaign caps apply to controls, training and retries. [Campaign registration](campaign-bundles.json)

Each holdout starts at seed 0 and trains for 23,951 updates. It uses the matching control's decoding settings and per-readout sampler seeds. One metrics row per optimization step is saved in `ckpts/metrics.jsonl`. The checkpoint, resolved trainer arguments and exposure audit are synced to the run bucket under `jobs/mNN-train/ckpts/` before evaluation. Each completed evaluation shard has a hash receipt. The worker always scores omitted K12, discovery and retained skills, and skips remaining confirmation work once a terminal decision is available.

A retry verifies and reuses the completed Stage-1 checkpoint and completed shards. The pinned optimizer writes its checkpoint at the end of Stage 1. An interruption before that checkpoint and its exposure audit are complete restarts Stage 1 from seed 0. The campaign writes `part-1-screen.json` and `part-2-screen.json` to the local artifacts folder and the run bucket. A qualifying row is provisional until the independent raw-output recount.

The default laptop mirror is `~/.cache/nd-rl/strategy-decomposition/base-screen-1/`. To use a larger volume, set `ND_BASE_SCREEN_MIRROR` to the absolute campaign directory on that volume before starting. The Runpod ledger stays in the experiment's artifacts directory. Keep the laptop online while it supervises the campaign.

Launch base-screen jobs through the [base-screen launcher](../../../code/strategy-decomposition/runpod/base_screen_launch.py). It shares one ledger across jobs and retries, runs one A100 at a time, and computes the deadline from the remaining 54 GPU-hours and $135 at the supplied hourly rate ceiling. The laptop supervisor tracks the pod from creation and installs a detached [shutdown guard](../../../code/strategy-decomposition/runpod/base_screen_worker.py) at first SSH contact, before uploading the experiment bundle.

The guard reserves 210 seconds before the deadline for cleanup. When the job completes, fails, receives a termination signal, or times out, the guard ends the workload process group and attempts a bounded final sync. It then requests deletion of its own pod. A failed upload still triggers deletion. The supervisor checks Runpod for termination and issues a backup delete if needed. It checks both the recorded pod ID and its generated name. A successful job requires a durable exit-zero receipt for that pod after its final sync. Before the guard has started, cleanup depends on the supervising laptop. Run the supervisor detached and keep it online through startup and deletion confirmation.

The staged tar must contain `SHA256SUMS`, the setup script, and `inputs/jobs/<job>.sh`. The job writes into `$BASE_SCREEN_OUT` and syncs completed cells to `$BASE_SCREEN_URI` during execution. Each job's results and pod-specific receipt live at `hf://buckets/cyu-later/nd-figures/strategy-decomposition/base-screen-1/jobs/<job>/`. From the repository root, run the offline preflight for the first job with the staged bundle path and rate ceiling.

```sh
code/.venv/bin/python code/strategy-decomposition/runpod/base_screen_launch.py plan \
  --job m03-control --bundle "$SCREEN_BUNDLE" --max-hourly-rate "$RATE_CEILING"
```

The same arguments with `run` start the paid job. After an interrupted supervisor, `base_screen_launch.py cleanup` reconciles the single outstanding ledger entry. The [local lifecycle tests](../../../code/tests/test_base_screen_shutdown.py) simulate Runpod and bucket operations. A live shutdown receipt and provider confirmation will be available after the first authorized job.

### First control launch

Run `bash experiments/strategy-decomposition/base-strategy-screen/launch-m03-control.sh` from the repository root. This launches the full-K12 seed-0 checkpoint on m03's omitted K12, discovery, retained and confirmation readouts. The 0.8 and 1.0 confirmation temperatures use independent seeds. In this order, the five sampler seeds are 610300 through 610304, with batch size 512 and the registered 32 or 64 attempts per theorem. The full control completes all five readouts. An accepted holdout training cell still requires a sensitive exposed control.

The A100 hourly rate ceiling for this launch is $2.09. The shared campaign bounds remain 54 GPU-hours and $135. The control job writes its raw samples, configuration and hashes, SQLite judgments, metrics and gates to `jobs/m03-control/` in the registered private bucket, syncing each complete readout. The frozen bundle SHA-256 is `c0f5ae1db66fae83da89242314af17eb42d741914eadf397f4b4c7c780121c50`. [Launch command](launch-m03-control.sh)

For the retry after pod `4bpnrmacngjvw9`, run `bash experiments/strategy-decomposition/base-strategy-screen/launch-m03-control.sh --retry` from the repository root. The repaired bundle SHA-256 is `6aa719d21d949299a8649ab33de591052fcb3e6c2f3f4b46773d76383938511c`. It includes the four missing files declared in the Lean manifest and checks the pinned scorer before sampling. The retry restores the original omitted-K12 attempts, verifies their receipt, scores them and continues with the four pending readouts. It uses the original seeds and the remaining campaign budget.

## Protocol

1. **Freeze the intervention.** For each of the 23 pools, drop every K12 proof with a written match, including unused lines and nested subproofs. Audit both the retained certificates and the state/action records actually presented during training. Record removed rows, retained examples of every component rule, and shifts in proof length and premise count. Reuse Dan’s exposed seed-0 full-K12 Stage-1 control. Match each holdout to its control’s initialization seed, 9.56M architecture, tokenizer, optimizer and realized update count. Reuse an existing holdout only if its data, exposure audit and training recipe match. [Stage-1 recipe](../chain-recovery/proposal.md#stage-1-intervention)
2. **Freeze the evaluation release.** Register all 23 model-to-dataset assignments and the split and reference hashes before inspecting checkpoint outputs. Run the global overlap and reference checks above. Feed only the prompt fields to generation. [Prior panel and overlap procedure](../chain-choice/proposal.md#panel-and-checkpoints)
3. **Check that each panel can detect the strategy.** On each synthetic target panel, require the exposed control to produce each required behavior in at least **5% of attempts** and on at least **20% of prompts** at the same sampling budget. On 64 retained-skill prompts × 32 attempts, require the holdout to reach at least **80% of its paired control’s valid-proof rate for each component**, with a control rate of at least 10%. Mark a failed control gate *inconclusive*. Freeze the thresholds, prompts, checker fixtures, sampler and launch command before scoring.
4. **Screen cheaply, then confirm on fresh problems.** Generate from the ordinary empty proof, with the pinned environment and limits of 48 steps and 256 tokens per action. Complete all **2,048 discovery attempts** (64 prompts × 32 at temperature 1.0). Advance checkpoints with **at most 5 hits per detector** on discovery. Use the same 5-hit ceiling across the 2,048 retained-skill attempts as a separate check for incidental uses. This preliminary allowance of roughly 0.25% accommodates variation on the smaller panels. For confirmation, draw 64 attempts at each of temperatures 0.8 and 1.0 on each of 256 fresh prompts, with independent random streams. Each detector must record **at most 16 hits in 16,384 attempts at each temperature**. The 17th hit for either detector at either temperature permits an early stop for failure. Qualification requires all **32,768 confirmation attempts**. Keep discovery and confirmation rates separate, publish actual denominators, and label budget-interrupted cells incomplete.
5. **Count attempts, including failures.** For each detector, one hit is one Lean-accepted proof with at least one verified occurrence, even if it uses the strategy several times or only on an unused line. Divide by all attempted generations in that panel and temperature. Record live uses, unused written uses, valid alternatives, invalid completions and early stops separately. Score exact blocks on the entire written certificate before checking liveness because dead lines can affect block ownership. Resolve any unclassified accepted proof before qualification. Test renamed lines, reiterations, both branch orders, an unused match and a near miss. Independently recount every finalist from raw outputs.

## How to interpret a low baseline in the RL study

Within the shortlist, distinguish checkpoints with **zero observed hits** from those with **rare observed hits** for the named strategy. Report counts by panel and temperature, the number of distinct prompts with a hit, the exposed control’s rate and overall solve rate. Give intervals over theorem groups, keeping repeated generations of a theorem together. The 0.1% criterion is an observed-rate cutoff. Zero hits are also compatible with a nonzero underlying rate.

Hand off the checkpoint and data hashes, settings and verified examples of every baseline hit. At the first RL readout, compare against the measured baseline at temperature 0.8 using the same proof criterion. A verified hit before the first update contributes evidence about the base model. When the base already produced the strategy, the subsequent question is how much RL increases its frequency and extends it to new problems. Reserve another untouched panel for that comparison.

**Proposed RL follow-up for each qualifying checkpoint.** Keep Dan’s verifier-guided expert iteration: the model samples proofs from theorem statements, Lean checks them, and the next round fine-tunes on accepted model-generated proofs plus strategy-free replay. Change the rollout problems to a fresh training pool targeting that model’s omitted strategy. For example, give m02 classical-only goals with a verified reductio solution; classical necessity alone does not guarantee the exact `DN(NEGI)` dependency. Supply only premises and goals. Reserve the 100 original omitted K12 problems, the screening panels and a fresh transfer panel for evaluation. [Parent training procedure](../chain-recovery/proposal.md#rl-and-supplied-replay)

For the primary arm, keep Lean correctness as the acceptance criterion and label every accepted proof for a live use of the target. Compare against the same checkpoint continued on clean replay alone. A separate experimental arm could require both Lean acceptance and a live target use for selection; this changes the training signal and needs its own comparison. Record rollouts to first verified target use, first such proof actually used in an update, and subsequent strategy frequency on untouched problems. If the first discovery precedes any update, credit it to the base model. The follow-up training budget and rollout pool belong to the later RL proposal.

## Budget and stopping

The expanded proposal covers **up to 23 Stage-1 trainings** under a ceiling of **54 A100 GPU-hours or US$135**, whichever comes first. This includes evaluation, setup and retries. Include 32 attempts per omitted K12 prompt for each holdout and control in the benchmark of the first matched trio before projecting actual spend. Budget for the exposed seed-0 control on all 23 distinct datasets, reusing each generated proof for all three detectors. The first-triplet benchmark must include this control work. Run each part’s control gates before its corresponding holdout trainings. Benchmark the first reductio triplet as soon as all three of its measurements are available, using the first completed cell for an early spend estimate. Follow the two-part priority order above for scheduling. Any seed-1 and seed-2 replication requires its own budget. Sync checkpoints and per-attempt evidence after each cell, terminate pods automatically on completion or deadline, and mark incomplete cells as untested. Use run ID `base-screen-1` under the private bucket prefix `hf://buckets/cyu-later/nd-figures/strategy-decomposition/base-screen-1/`. Save the independently reviewed eligibility table beside this proposal. [Previous compute record](../chain-recovery/results.md)
