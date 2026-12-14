---
written_on: 2026-12-07
---

# Final base strategy screen across 23 proposed proof exclusions

## What qualified a model for pretraining and for RL?

We wanted a base model that could still perform the individual proof steps but rarely combined them into a particular strategy after its demonstrations were removed from pretraining. That would give a later reinforcement learning (RL) experiment a measurable starting point for studying recovery. The experiment had two decisions. First, should we pretrain a model with this strategy held out? Second, did that trained model qualify for an RL recovery study?

### Three checks to start holdout pretraining

The same full-data model was tested on each candidate’s problems. It had to pass **all three checks**. Missing any one meant the candidate was *deferred* and its holdout was never trained. [Registered protocol](proposal.md#protocol)

| Check | What the full-data model had to do |
|---|---|
| **1. Discovery** | At temperature 1.0, demonstrate the target in **at least 5% of attempts** and on **at least 20% of problems**. With 32 attempts per problem, this required **103 of 2,048 attempts** spread across **at least 13 of 64 problems**. |
| **2. Fresh confirmation** | Meet the same two thresholds on 256 new problems, **separately at temperatures 0.8 and 1.0**. At each temperature this required **820 of 16,384 attempts** spread across **at least 52 of 256 problems**. |
| **3. Retained component skills** | Produce a Lean-valid proof on **at least 10% of attempts for each component skill** tested separately. The model had to solve at least **103 of 1,024 attempts** testing the step that produces the intermediate result, and **103 of 1,024** testing the step that uses it. |

Discovery and confirmation counted two behaviors independently. One was the **named strategy**, a specific dependency between proof steps. The other was the **pattern proposed for exclusion**, which could be narrower or broader. Each had to clear both the attempt and problem thresholds. One Lean-accepted proof containing the relevant pattern counted as one hit for that behavior, even if the proof used it several times. All attempts contributed to the denominator. [Scoring rules](proposal.md#protocol)

### Separate decision after pretraining

To advance toward RL, a trained holdout had to produce **at most 5 hits per behavior in 2,048 discovery attempts**. On the separate component-skill problems, it also had to stay at or below 5 hits per behavior in 2,048 attempts while retaining at least 80% of its control’s solve rate for each skill. Only then would it proceed to fresh confirmation, where the ceiling was **16 hits per behavior in 16,384 attempts at each temperature** (about 0.1%). [Registered holdout criteria](proposal.md#protocol)

**Of 23 exclusions screened, three qualified for holdout pretraining and none advanced to RL.** For example, m14 fell just short of *starting* pretraining because its full-data control used the strategy in 720 of 16,384 confirmation attempts at temperature 1.0, below the required 820. m16 *did* undergo pretraining, then reproduced its excluded block in 996 of 2,048 discovery attempts, well above the ceiling of five. m17 and m18 stopped at that same stage. No RL updates ran. [Decisions for all 23 exclusions](final-eligibility.csv) · [Readout counts](final-counts.csv)

A subsequent exploratory run lowered the control floor to 3% and trained m14 and m15. Both reproduced their excluded strategy frequently before RL. The 23-row table below records the original 5% screen. [m14 and m15 follow-up results](../base-screen-m14-m15/results.md)

## How the experiment ran

1. **Define the exclusions.** The 23 candidates were proposed changes to the training corpus across nine proof tasks. For seven tasks we tested three ways to filter the training corpus. We could remove an exact arrangement of proof steps, remove any use of a specified rule’s output in a particular input position, or remove a broader dependency between two families of inferences. Two tasks had only a family-level exclusion. For example, one task asks the model to build a conjunction under an assumption and use that conjunction to close a conditional proof. The broader exclusion also removes cases where a newly constructed disjunction closes the conditional. [Registered exclusions](proposal.md#training-pools-for-the-23-models)
2. **Evaluate one shared control on 23 different datasets.** We reused Dan’s 9.56M-parameter, seed-0 model pretrained on all 155,000 K12 proofs. Each exclusion had its own frozen problems. The model received the premises and goal and generated a proof from scratch. Lean checked correctness, and the detectors checked how the proof reached the goal. A correct alternative route counted as a solve and could leave the strategy-hit count at zero. [Evaluation design](synthetic-manifest.json) · [Scoring implementation](../../../code/strategy-decomposition/base_screen_score.py)
3. **Use separate problems for each question.** Discovery sampled 32 attempts on each of 64 fresh problems targeting the strategy. Confirmation used reserved proof templates, with 64 attempts on each of 256 fresh problems at each temperature. Another 64 problems tested the two component skills independently, with 32 problems per skill. Finally, each panel included 100 original K12 problems selected from the proposed omission, with 32 attempts each. Those original examples measured performance on familiar material for the control. The fresh problems determined whether the panel could detect the strategy. [Registered panel design](proposal.md#protocol) · [Original K12 problems](omitted-k12-manifest.json)
4. **Train only the eligible holdouts.** We ran nine priority controls first, then fourteen more. Only m18, m17 and m16 qualified, all in the second group. For each, we trained a new model from initialization on the filtered corpus, dropping entire proofs with a written match and applying the shared overlap exclusions. Each run used the control’s architecture, tokenizer, initialization seed, optimizer and 23,951-update budget. We evaluated the frozen checkpoint on its paired problems before any RL. All three exceeded the discovery ceiling, so holdout confirmation was never triggered. The midway analysis covered the first 19 controls. [Midway snapshot](interim-analysis.md) [Training manifest](training-manifest.json) · [Final counts](final-counts.csv)

## Results for all 23 exclusions

The rows follow the registered run order. Runs 1–9 were Part 1, and runs 10–23 were Part 2. The same full-data checkpoint was tested on a distinct set of problems for each exclusion. The three controls that passed were **runs 13, 14 and 15**. They correspond to **m18, m17 and m16**, respectively. The four IDs missing from the original numbering (m10, m11, m19 and m20) were outside the final 23. [Registered roster and mask definitions](proposal.md#training-pools-for-the-27-models) · [Final decisions](final-eligibility.csv)

Each row gives the full-data model’s results on **256 fresh confirmation problems at temperature 1.0, with 64 attempts per problem**. “Valid” counts all Lean-accepted attempts. “Named” counts valid attempts using the task’s specific rule dependency. “Mask” counts valid attempts matching the proposed exclusion. The two counts can overlap. “Problems” counts distinct problems with a named hit. To pass this readout, both detectors needed at least **820 of 16,384 attempts** and hits on at least **52 of 256 problems**. A control also had to pass discovery, confirmation at 0.8 and the retained-skill check. [Counts and problem-level intervals](final-counts.csv) · [Screening thresholds](proposal.md#protocol)

| Run | ID | Proposed exclusion | Valid | Named | Mask | Problems with named hit | Screening outcome |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | m03 | Contradiction → Contradiction | 894 | 270 | 764 | 43 | Deferred · both confirmations |
| 2 | m02 | Eliminate a derived double negation | 3 | 3 | 3 | 3 | Deferred · discovery, both confirmations |
| 3 | m06 | Apply → Cases | 503 | 155 | 377 | 38 | Deferred · retained skills, both confirmations |
| 4 | m05 | Both branches end in application | 235 | 149 | 149 | 40 | Deferred · both confirmations |
| 5 | m24 | Cases → Construct | 1,361 | 89 | 120 | 30 | Deferred · discovery, retained skills, both confirmations |
| 6 | m23 | Left-inject the result of cases | 794 | 102 | 102 | 34 | Deferred · discovery, retained skills, both confirmations |
| 7 | m01 | Exact reductio block | 4 | 4 | 3 | 3 | Deferred · discovery, both confirmations |
| 8 | m04 | Exact application in both case branches | 272 | 179 | 2 | 40 | Deferred · both confirmations |
| 9 | m22 | Exact left injection after cases | 976 | 155 | 126 | 51 | Deferred · discovery, both confirmations |
| 10 | m09 | Construct → Apply | 607 | 119 | 314 | 44 | Deferred · both confirmations |
| 11 | m08 | Use a constructed pair as an argument | 383 | 117 | 117 | 41 | Deferred · both confirmations |
| 12 | m07 | Exact pair used as an argument | 377 | 117 | 109 | 37 | Deferred · both confirmations |
| 13 | m18 | Construct → Conditional | 3,976 | 3,101 | 3,896 | 116 | Control passed → trained holdout had 897/2,048 mask hits |
| 14 | m17 | Close a conditional with a constructed pair | 4,256 | 4,158 | 4,158 | 161 | Control passed → trained holdout had 970/2,048 mask hits |
| 15 | m16 | Exact pair closing a conditional | 3,345 | 3,282 | 3,277 | 152 | Control passed → trained holdout had 996/2,048 mask hits |
| 16 | m27 | Conditional → Apply | 3,647 | 12 | 13 | 11 | Deferred · discovery, both confirmations |
| 17 | m26 | Use a proved implication as the function | 4,130 | 9 | 9 | 8 | Deferred · discovery, both confirmations |
| 18 | m25 | Exact application of a just-proved implication | 4,270 | 22 | 15 | 11 | Deferred · discovery, both confirmations |
| 19 | m15 | Apply → Construct | 2,026 | 549 | 1,689 | 81 | Deferred · both confirmations |
| 20 | m14 | Use an application result as left conjunct | 902 | 720 | 720 | 111 | Deferred · confirmation at 1.0 |
| 21 | m13 | Exact application result as left conjunct | 782 | 435 | 275 | 85 | Deferred · both confirmations |
| 22 | m12 | Project → Apply | 564 | 104 | 160 | 31 | Deferred · both confirmations |
| 23 | m21 | Project → Project | 471 | 272 | 365 | 61 | Deferred · both confirmations |

### What the nine proof tasks showed

- **Classical reductio (m01–m03).** On the exact and specific panels, the exposed model produced only four and three valid attempts, respectively. The broader m03 panel yielded 894 valid attempts, including 764 family hits, but only 270 used the named reductio dependency. All three controls deferred. The screen leaves the effect of removing proof by contradiction open.
- **Application in both case branches (m04–m06).** All three controls passed discovery. On m04 confirmation there were 179 named hits and just two exact-block hits. The full-data model could finish both branches by application more often than it produced the precise block arrangement. On m05 and m06 the named dependency reached only 40 and 38 problems, respectively. The m06 control also missed a prerequisite-skill check.
- **Build a pair and use it as an argument (m07–m09).** The three controls produced 801, 642 and 620 named hits on discovery (out of 2,048 each), then 117, 117 and 119 on confirmation (out of 16,384 each). All three passed discovery and missed both confirmations. This drop across fresh templates was visible across all three definitions of the exclusion.
- **Project a component and apply (m12).** The exposed model produced 564 valid confirmation attempts. Of these, 160 used a projection feeding an application and 104 used the named dependency. The named hits reached 31 of 256 problems. This family-only panel missed both confirmations.
- **Build a pair from an application result (m13–m15).** m14 passed every control check except confirmation at 1.0. Its 720 named hits covered 111 problems, clearing the problem-coverage requirement but falling 100 attempts below the count threshold. On m15 the family count reached 1,689, while the named dependency appeared 549 times. A broad family count alone would have concealed the narrower failure. m13 also missed both confirmation checks.
- **Close a conditional with a constructed result (m16–m18).** This was the only task with eligible holdouts. After exclusion, the three checkpoints produced their respective masked behaviors on 48.6%, 47.4% and 43.8% of discovery attempts. Each substantially exceeded the five-hit ceiling. The trained comparison below uses the same named behavior across all three panels.
- **Chain projections (m21).** The control used the named double-left projection on 61 problems, enough for the coverage criterion. It used it on only 272 attempts (1.66%). Even the broader Project → Project family appeared only 365 times. This panel shows how a strategy can reach enough distinct problems yet remain too infrequent per attempt.
- **Construct a result after case analysis (m22–m24).** The exposed control found at least one valid proof on 136, 96 and 129 problems, respectively. The named case-result-to-left-injection dependency reached only 51, 34 and 30. All three missed discovery and both confirmations, and m23 and m24 also missed a retained-skill check. None yielded a trained checkpoint.
- **Apply a locally proved implication (m25–m27).** These panels produced 4,270, 4,130 and 3,647 valid attempts, yet just 22, nine and twelve used the named dependency. On m26 and m27 there were **zero named hits on discovery even in the full-data control**. That observed zero describes what these panels elicited before any exclusion. It cannot establish what removing the strategy from training would do.

Unless a bullet specifies discovery, counts refer to the full-data control at confirmation temperature 1.0. The 20 deferred exclusions have no holdout data, including on tasks where the control itself was near zero. [All split counts, pass@k and intervals](final-counts.csv) · [Gate decisions](final-eligibility.csv)

## What the three trained holdouts could do

All three exclusions concern a conjunction built inside a conditional proof. The model assumes a proposition, constructs a conjunction, and discharges the assumption with that conjunction as the result. **m16** removes the exact block `IMPI(_,ANDI)`. **m17** removes any written proof where the result cited by implication introduction was produced by conjunction introduction, across line arrangements. **m18** removes the broader Construct → Conditional dependency, which also covers disjunction introduction feeding the conditional. Each mask removes an entire training proof when it matches. [Decomposition and training masks](training-manifest.json)

Each table entry is **holdout / full-data control** on the same 64 fresh discovery problems for that row. Each model made 32 attempts per problem at temperature 1.0, or 2,048 attempts per column entry. “Named” always measures the specific conjunction-to-conditional dependency. “Excluded” measures the row’s own mask. Pass@32 counts problems with at least one valid proof by any route. All models used training seed 0. [Attempt, problem and live-use counts](final-counts.csv)

| Exclusion | Retained training proofs | Excluded hits | Named hits | Any valid proof | Problems solved at least once |
|---|---:|---:|---:|---:|---:|
| m16 · Exact block | 146,667 | **996 / 1,029** | 996 / 1,030 | 56.5% / 53.2% | 56 / 53 of 64 |
| m17 · Specific dependency | 143,179 | **970 / 1,166** | 970 / 1,166 | 60.1% / 61.0% | 60 / 57 of 64 |
| m18 · Family dependency | 132,386 | **897 / 1,164** | 752 / 919 | 56.5% / 61.3% | 62 / 63 of 64 |

The named strategy appeared on **56, 59 and 48 distinct holdout problems** for m16, m17 and m18, respectively. Every named hit and every excluded hit on holdout discovery contributed to the final conclusion. On the separate 100 original K12 problems per model, the holdouts reproduced their own excluded unit in **1,645, 1,123 and 1,127 of 3,200 attempts**, respectively. Those original problems were omitted from the corresponding holdout and were training examples for the exposed control. The fresh discovery panel determined advancement. [Results by split and detector](final-counts.csv) · [Original K12 sampling manifest](omitted-k12-manifest.json)

![Named-strategy use on discovery. All three holdouts are far above the five-hit ceiling. Horizontal bars give 95% theorem-group intervals.](final-discovery.png)

The exposure records show zero written training matches and zero presentations of the omitted dependency for each model. The masks removed 8,327, 11,815 and 22,608 matching proofs, respectively, plus six shared protected rows each. All holdouts completed 23,951 updates at 9.56M parameters. Even m18 saw 211,689 conjunction-introduction actions and 218,976 implication-introduction actions during training. On the retained panel, m18 produced 805 valid proofs on 1,024 producer attempts and 220 on 1,024 consumer attempts. Its control produced 699 and 227. The component skills remained available, and the base model could combine them before receiving a reward for doing so. [Training manifest](training-manifest.json) · [Retained-skill counts](final-counts.csv) · [Training and exposure records](#records-and-checks)

### Two sampled proofs

- **m16, discovery core 000, attempt 0.** Given premise `Q`, the model assumed a formula `A`, built `A ∧ Q` with `ANDI N2 N1`, then closed the proof with `IMPI N2 N3`. Here `A` abbreviates the sampled formula `(Q ∧ (Q ∧ Q)) ∨ S`. The citation of line 3 makes this an actual use of the excluded block.
- **m18, discovery challenge 000, attempt 0.** Given `Q`, the model assumed `S`, formed `S ∧ Q`, then introduced the disjunction `(S ∧ Q) ∨ (S ∨ P)`. The conditional cited that disjunction. The result counts for the broader family, while the intervening disjunction introduction explains why it falls outside the named dependency. There were 145 such family hits beyond the 752 named hits on m18 discovery. [Sample locations and scoring records](#records-and-checks) · [Detector counts](final-counts.csv)

## Did the broader exclusion suppress the named strategy more?

The proposal compares the same named behavior on **48 matched core problem groups**, with 32 attempts per problem and model. For each group, we subtract the full-data model’s rate on that panel from its paired holdout’s rate. This matters because the panels contain different theorems and their challenge sets deliberately elicit different constructions. [Registered comparison](proposal.md#how-to-compare-the-decompositions) · [Matched-core estimates and intervals](final-matched-core.json)

| Exclusion | Named hits on the core, holdout / control, out of 1,536 each | Holdout minus control, percentage points | 95% problem-group interval |
|---|---:|---:|---:|
| m16 · Exact block | 865 / 921 | −3.6 | −9.6 to +2.6 |
| m17 · Specific dependency | 843 / 1,009 | −10.8 | −19.0 to −2.7 |
| m18 · Family dependency | 752 / 918 | −10.8 | −20.2 to −0.7 |

The family exclusion’s estimated reduction was **7.2 percentage points larger** than the exact block’s. The paired interval for family minus exact ran from **−18.2 to +4.2 points**, spanning zero. The direction agrees with the forecast, but one task triplet and one training seed leave the ranking unresolved. The stronger forecast that the campaign would identify at least one near-zero candidate went unmet. The separate forecast of an extremely low rate of *any* valid proof (≤20/2,048) had no eligible Part 1 tests and held for zero of three trained Part 2 models. [Matched differences](final-matched-core.json) · [Forecasts](proposal.md#run-order-nine-priority-models-then-fourteen)

## Implications for an RL recovery study

For the RL question, the experiment yielded two distinct outcomes. The tested conditional-proof models already demonstrated the strategy often enough that a subsequent RL gain could reflect increased use of an existing behavior. For the other tasks, the unanswered question comes earlier: can an exposed model reliably demonstrate the target on fresh problems at all? For a future reductio screen, that argues for establishing transfer on new confirmation templates first. For m25, it argues for problems on which an alternative proof is harder to find. Any revised panels would need their own frozen problems and control evaluation. [Observed outcomes](final-eligibility.csv) · [RL interpretation in the proposal](proposal.md#how-to-interpret-a-low-baseline-in-the-rl-study)

## Records and checks

- **Coverage.** The recount covers 124 completed readouts and 943,360 attempts. Each of 23 controls contributed 40,064 attempts, including both confirmation temperatures. Each of three trained holdouts contributed 7,296 across omitted K12, discovery and retained skills. The six unrun holdout confirmation readouts have no measured rate. All panels used the same exposed seed-0 checkpoint. The 23 panels and three eligible holdouts were selected by design. [Recounted results](final-counts.csv) · [Eligibility](final-eligibility.csv)
- **Verification.** The recount recomputed detector counts from per-attempt verdicts and witnesses, verified all 124 raw file hashes, and matched 21 sampled raw records per readout to their scored row hashes. A fresh local replay of all 6,144 trained-holdout discovery attempts reproduced every verdict and detector witness using the pinned Lean 4.36.0 checker (commit `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`). Intervals use 2,000 theorem-group bootstrap draws, keeping repeated attempts together. They describe variation over problems for these checkpoints. An independent reviewer’s sign-off remains pending. [Recount script](../../../code/strategy-decomposition/recount_base_screen.py) · [Pinned scoring pipeline](../../../code/strategy-decomposition/base_screen_score.py)
- **Storage.** Raw JSONL, receipts, scored databases, training exposure records and worker decisions are under `jobs/mNN-{control,train}/` in the campaign mirror at `~/.cache/nd-rl/strategy-decomposition/base-screen-1/`. The registered private destination is `hf://buckets/cyu-later/nd-figures/strategy-decomposition/base-screen-1/`. The two example proofs are in the corresponding training job’s `discovery-T1.0.jsonl`. Exposure counts come from `ckpts/stage1.pt.exposure.json`. [Storage specification](proposal.md#automatic-pod-termination)
- **m16 checkpoint recovery.** Its worker exited successfully and its three evaluation files match their recorded hashes. The initial bucket pull received HTTP 403 and left an empty local weight file. A subsequent targeted download restored all 38,273,549 bytes. The local file matches the worker’s recorded SHA-256 of `a0b8b488913ff4dc81b13c8b814077dc99be8c3ed89c327b73dd87eb449dadd3`. The m17 and m18 local weights match their recorded SHA-256 values. The launcher did not publish a local Part 2 decision file. The final eligibility CSV reconstructs both parts from each job’s scored outputs and decisions. [Eligibility recount](final-eligibility.csv) · [Campaign log](artifacts/campaign.log)
- **Compute.** The final pod termination was recorded at 09:20:44 UTC on December 7. Across 27 pod allocations, including the initial m03 retry sequence, the ledger gives 5.66 A100 pod-hours and an estimated $11.84 at $2.09/hour. This is a creation-to-termination estimate, pending billing reconciliation. [Spend ledger](../../../docs/strategy-decomposition/spend.md)
