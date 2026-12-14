---
written_on: 2026-12-09
---

# What happens when a proof strategy is left out of pretraining?

## Main findings

At Dan’s 9.56M-parameter scale, removing every written demonstration of a particular connection between proof steps still left models able to make that connection. The clearest evidence comes from the first experiment. Across three training seeds, models that had never seen one implication application feed another produced that chain in **14.7% of attempts before RL**. After eight rounds of verifier-guided expert iteration they reached **35.5%**, compared with **25.0%** after training on clean replay alone. This establishes a benefit of expert iteration on that synthetic benchmark. The starting rate shows that the behavior was already available. [Three-seed chain results](../../experiments/strategy-decomposition/chain-recovery/results.md)

The search for a rarer starting behavior screened **23 exclusions across nine tasks**. The full-data model qualified three panels for holdout pretraining. An exploratory follow-up admitted two more. **All five pretrained holdouts reproduced their own excluded pattern in 40–49% of attempts** on fresh synthetic problems designed to elicit it. The remaining 18 exclusions have no trained-holdout result. Low scores from the exposed model on those panels give little evidence about what a holdout would do. [Original screen](../../experiments/strategy-decomposition/base-strategy-screen/results.md) · [Two additional holdouts](../../experiments/strategy-decomposition/base-screen-m14-m15/results.md)

The m14 textbook pilot tested whether targeted RL could make a rare behavior reliable on independently sourced problems. On nine target problems, successful use rose from **3/288 attempts at baseline (1.0%)** to **16/288 after RL (5.6%)**. The matched replay model reached **46/288 (16.0%)**, despite receiving zero demonstrations of the excluded dependency during replay. Both final checkpoints used the strategy on the same two problems. This one-seed pilot yielded **no measured RL-specific gain on the locked textbook target set** through 65,536 training attempts. [Registered comparison](../../experiments/strategy-decomposition/m14-strategy-reliability/proposal.md) · [Final checkpoint comparisons](../../experiments/strategy-decomposition/m14-strategy-reliability/summary.json)

The connected three-step strategy **qualified for holdout pretraining** when all three full-data models demonstrated it on the development panel. **None of the three newly pretrained holdouts qualified for RL.** Even with every direct demonstration removed, they used the strategy in 13.0–24.6% of target attempts, well above the 0.24% cutoff. [Three-step results](#6-holding-out-a-connected-three-step-strategy)

## What was removed and what counted as recovery?

A strategy here is a relationship between inferences in a written proof. Consider premises `P`, `P → Q`, `Q → R` and `S`. Applying the first implication gives `Q`. Feeding that result to the second implication gives `R`, an **Apply → Apply** dependency. Building `R ∧ S` uses the derived `R` as the left conjunct, the specific **m14** dependency. The same proof uses both strategies. Changing the formulas, line names or number of intervening steps changes the token sequence while preserving the dependency. [Decomposition and examples](decomposition.md)

The decomposition assigns each of the 12 logical rules to one of six families. They cover implication application, conditional proof, construction, projection, cases and contradiction. Premises and assumptions supply facts. Reiteration points back to their source. The audit reconstructed all **155,000 K12 proofs** and their **1,084,995 lines**. Of 36 possible ordered family pairs, 34 occurred. Among all proofs, 95,728 used at least two distinct pairs on paths to the conclusion. Earlier counts of 779 exact block shapes and a compact 22-type encoding were alternative ways to represent the same corpus. The early 2,816-proof synthetic pilot checked that the generator and filter could remove forward chaining. The subsequent model experiments used K12 for pretraining. [Corpus audit](decomposition.md) · [Alternative representations](two-layer-signatures.md) · [Pilot data and checks](notes.md)

Two counting rules matter throughout. **Exposure** includes an occurrence anywhere in a written training proof, even on a line the conclusion never uses. A **live strategy hit** requires a Lean-accepted proof with the relevant citation on a path to the conclusion. A proof that solves the problem by another route counts toward solve rate. Failed generations stay in the attempt denominator. **Pass@k** counts problems solved at least once in k attempts. It can rise even while most attempts fail. The base screen additionally tracked both the named dependency and the particular mask used to remove demonstrations. [Scoring definitions](../../experiments/strategy-decomposition/base-strategy-screen/results.md)

## 1. Recovering Apply → Apply on fresh synthetic chains

The first holdout removed all 2,915 K12 proofs containing Apply → Apply, leaving 152,085. The mask included forward chaining, where the first result supplies the next argument, and curried application, where it supplies the next function. The model could still see individual implication applications. Three newly pretrained holdouts were paired with Dan’s three full-data models. Expert iteration sampled proofs on 4,495 prompts and trained on accepted generations mixed with clean replay. The replay control continued from the same holdout for the same number of optimizer updates using strategy-free proofs. Each checkpoint was tested on 256 fresh three-premise problems, with 128 attempts per problem. [Protocol and exposure audit](../../experiments/strategy-decomposition/chain-recovery/results.md)

| Arm, averaged across three seeds | Strategy hits before continuation | Strategy hits at round 8 | Any valid proof at round 8 | Problems solved at least once, pass@128 |
|---|---:|---:|---:|---:|
| Full-data model and its historical RL continuation | 27.3% | 51.0% | 64.6% | 96.6% |
| Holdout with expert iteration | 14.7% | 35.5% | 50.8% | 95.3% |
| Holdout with replay alone | 14.7% | 25.0% | 40.6% | 78.0% |

![Mean strategy use by round and the paired expert-minus-replay differences across seeds.](../../experiments/strategy-decomposition/chain-recovery/figures/strategy_rate_by_round.png)

The recovery threshold was 80% of the paired **full-data starting rate**. Expert iteration crossed it after 143,840 training attempts for seeds 0 and 1, and after 431,520 for seed 2. Replay crossed it in round one on seeds 0 and 1 with zero rollouts. By round eight, expert iteration led replay by **5.3, 14.7 and 11.6 percentage points** across the three seeds. Each paired problem-bootstrap interval excluded zero. The historical full-data RL arm continued to see chain examples in its replay, which limits comparisons with its later checkpoints. [Per-seed rates, intervals and trajectories](../../experiments/strategy-decomposition/chain-recovery/results.md)

There was some transfer to problems with zero observed baseline hits. Among the 47, 79 and 80 such problems for seeds 0–2, expert iteration reached a chain on at least half the attempts on **1, 10 and 5** problems respectively. Replay reached that mark on **2, 5 and 1**. Most of the aggregate improvement came from more frequent execution of a strategy the holdouts could already generate. [Problem-level recovery counts and independent recount](../../experiments/strategy-decomposition/chain-recovery/results.md)

## 2. Could the model choose the chain that serves the goal?

Chain choice reused the three seeds’ frozen holdout, round-five expert and round-five replay checkpoints. In each of 64 groups, changing the goal or the wiring changed which of two legal first applications led to the intended result. With the five premise declarations supplied, the normalized probability assigned to the useful first action ranged from **0.48 to 0.52** across checkpoints. A goal-insensitive policy scores 0.50 on this balanced test. Free generation produced **zero intended chains in 73,728 attempts** under the original ordering rule. On seed 1’s expert checkpoint alone, 7,635/8,192 attempts stopped immediately after trying to declare the third premise first. [Choice design](../../experiments/strategy-decomposition/chain-choice/proposal.md) · [Strict-order diagnostic](../../experiments/strategy-decomposition/chain-choice/status.md) · [Reviewed comparison](../../experiments/strategy-decomposition/chain-choice-any-order/results.md)

The follow-up allowed premise declarations in any order on the same prompts. A CPU diagnostic found five valid proofs and zero intended chains in 1,536 attempts. In the full three-seed run, **9,875/73,728 attempts finished**, **262/73,728 were Lean-valid (0.36%)**, and **zero completed the intended chain**. About 84% declared exactly one premise, and 45% ended by citing an unbound line. All 256 test prompts had five premises. The original chain panel had three, and no K12 or RL training prompt had more than three. Loosening the ordering rule fixed many early stops. The simultaneous changes in premise count, distractors and formula structure leave the reason for the remaining failures unresolved. This panel had too few successful intended chains to distinguish expert iteration from replay. [CPU diagnostic](log.md) · [Full any-order experiment and independent review](../../experiments/strategy-decomposition/chain-choice-any-order/results.md)

## 3. Screening 23 possible exclusions before spending on RL

The screen asked two separate questions. Could the **exposed control**, Dan’s seed-0 full-data model, demonstrate the strategy reliably enough to validate the test? If so, would a model pretrained from scratch with those demonstrations removed still solve the component tasks while almost never combining them? The nine priority panels ran first, followed by fourteen more. Each had its own 64 fresh discovery problems, 256 fresh confirmation problems on reserved templates, 64 component problems and 100 original problems drawn from that candidate’s omitted K12 rows. The original items were a separate diagnostic because the full-data model had seen them. [Panel design and registration](../../experiments/strategy-decomposition/base-strategy-screen/proposal.md)

| Decision | Registered requirement |
|---|---|
| Full-data discovery | At least 103/2,048 attempts and 13/64 problems for both the named dependency and the proposed exclusion. |
| Full-data confirmation | At least 820/16,384 attempts and 52/256 problems for each behavior, separately at temperatures 0.8 and 1.0. |
| Full-data component skills | At least 103/1,024 valid attempts for each of the producer and consumer skills. Passing all three checks authorized holdout pretraining. |
| Holdout eligibility for RL | At most 5/2,048 hits per behavior on discovery and on the component panel, while retaining at least 80% of the control solve rate for each component. Fresh confirmation then required at most 16/16,384 hits per behavior at each temperature. |

The 23 candidates covered the following nine tasks. “Deferred” means the exposed control missed a requirement and the original screen stopped before training that holdout. The four unused IDs from the earlier 27-row design were removed before the run. [All 23 decisions and failed checks](../../experiments/strategy-decomposition/base-strategy-screen/final-eligibility.csv) · [Panel-by-panel measurements](../../experiments/strategy-decomposition/base-strategy-screen/results.md)

| Proof task | Exact block | Specific rule dependency | Broad family pair | Observed outcome |
|---|---|---|---|---|
| Classical reductio through a derived double negation | m01 | m02 | m03 | All deferred. On the exact and specific confirmation panels the full-data model produced only four and three valid proofs respectively. |
| Application closing both case branches | m04 | m05 | m06 | All deferred. No panel passed both confirmations. |
| Apply an implication to a constructed pair | m07 | m08 | m09 | All deferred at confirmation. |
| Project a component and use it in an application | — | — | m12 | Deferred at confirmation. |
| Use an application result to construct a conjunction | m13 | m14 | m15 | All originally deferred. m14 and m15 were pretrained in the exploratory follow-up. |
| Use a constructed pair to close a conditional | m16 | m17 | m18 | All three passed the control gate and received holdout pretraining. All exceeded the holdout discovery ceiling. |
| Project from a previous projection | — | — | m21 | Deferred at confirmation despite named hits on 61/256 problems at temperature 1.0. |
| Use the result of case analysis in a construction | m22 | m23 | m24 | All deferred. Each missed discovery and both confirmations. |
| Apply a locally proved implication as the function | m25 | m26 | m27 | All deferred. The full-data model itself had zero named discovery hits on m26 and m27. |

**Five holdouts were ultimately pretrained.** m14 was the nearest clear miss at the original control gate, with 720 hits against the 820 required at confirmation temperature 1.0. A separately identified exploratory run lowered the full-data attempt floor from 5% to 3% and retained the coverage and component checks. This admitted m14 and m15. All five holdouts used one seed and 23,951 pretraining updates. Each exposure audit found zero written matches to its own mask. The following discovery counts refer to the **excluded pattern**, which can be broader than the named task. [Original trained holdouts](../../experiments/strategy-decomposition/base-strategy-screen/results.md) · [Exploratory m14 and m15](../../experiments/strategy-decomposition/base-screen-m14-m15/results.md)

| Holdout and excluded pattern | K12 proofs retained | Fresh discovery hits out of 2,048, holdout / full | Holdout hit rate | Hits on 100 original omitted problems, out of 3,200 |
|---|---:|---:|---:|---:|
| m14 · Application result as left conjunct | 147,234 | 821 / 838 | 40.1% | 1,294 |
| m15 · Apply → Construct | 135,469 | 882 / 986 | 43.1% | 1,040 |
| m16 · Exact pair closing a conditional | 146,667 | 996 / 1,029 | 48.6% | 1,645 |
| m17 · Pair supplying the result of a conditional | 143,179 | 970 / 1,166 | 47.4% | 1,123 |
| m18 · Construct → Conditional | 132,386 | 897 / 1,164 | 43.8% | 1,127 |

None approached five hits, so none advanced to holdout confirmation or RL **under the screen protocol**. For the only complete triplet, m16–m18, the holdout reduced use of the same named dependency on 48 matched core groups by 3.6, 10.8 and 10.8 percentage points respectively. The paired interval for the family exclusion’s effect minus the exact block’s effect was −18.2 to +4.2 points. The ranking of decompositions remains uncertain. The m16 checkpoint was subsequently restored and verified against its original hash for the textbook evaluation. [Matched analysis and checkpoint record](../../experiments/strategy-decomposition/base-strategy-screen/results.md)

## 4. From synthetic discovery to textbook proofs

### Five holdouts on the same 72 sealed textbook problems

All five holdouts and the shared full-data model attempted each sealed problem 32 times, or 2,304 attempts per checkpoint. A live hit counted a correct proof using that row’s excluded pattern. The general textbook collection was chosen independently of whether a problem offered a natural use for any particular strategy. Only aggregate results from this collection are reported here. [Textbook transfer results](../../experiments/strategy-decomposition/textbook-strategy-transfer/results.md)

| Holdout | Live textbook hits, holdout / full | Problems with a hit, holdout / full | Problems solved by any route, holdout / full |
|---|---:|---:|---:|
| m14 | 11 / 26 | 1 / 1 | 23 / 22 |
| m15 | 5 / 34 | 3 / 2 | 27 / 22 |
| m16 | 19 / 27 | 1 / 1 | 23 / 22 |
| m17 | 12 / 27 | 1 / 1 | 27 / 22 |
| m18 | 20 / 27 | 2 / 1 | 25 / 22 |

All five used their excluded strategy much less often here than on targeted synthetic discovery. Even the exposed control showed it on only one or two problems per detector. Removing the five textbook problems flagged in the overlap sensitivity analysis left all five pairs of live hit counts unchanged. Low aggregate textbook rates therefore mix strategy availability, opportunity to use it, and the chance of solving the problem at all. They cannot by themselves identify a missing capability. [Aggregate counts, split results and paired problem intervals](../../experiments/strategy-decomposition/textbook-strategy-transfer/aggregate.csv)

### m14 on problems chosen for a verified opportunity

The next study assembled a separate panel from **411 scraped source exercises**. Of 385 eligible exercises with verified routes, bounded search found 17 favoring the target, 367 favoring an alternative, and one with equal-size routes. After separating a close structural variant, the panel contained seven development pairs, nine locked test pairs and the optional exercise. Selection used proof witnesses and problem features before model sampling. A target label establishes an efficient known route using m14. Other routes can exist. [Panel construction, sources and limits](../../experiments/strategy-decomposition/strategy-selection-rl/eval/README.md)

On the seven target development problems, the exposed model generated **8/224** valid proofs and m14 generated **2/224**. Every valid proof from either model used the target. On the seven paired alternatives, the exposed model solved **14/224** attempts and m14 solved **19/224**. Neither used the target there. The observed deficit on target problems was in producing *any successful proof*. There were no successful alternative routes on those target attempts from which to infer a change in route preference. [Development results](../../experiments/strategy-decomposition/strategy-selection-rl/results.md)

The full-minus-m14 gap of **2.68 percentage points** missed the 5-point minimum. m14 retained **25%** of the control’s valid-proof rate on target problems against an 80% minimum. The strategy-selection experiment stopped before RL and preserved all 19 locked problems. The subsequent reliability study used those problems to measure how often each checkpoint produced a correct proof using the target. [Development gate](../../experiments/strategy-decomposition/strategy-selection-rl/development-gate.json) · [Reliability registration](../../experiments/strategy-decomposition/m14-strategy-reliability/registration.json)

## 5. Targeted expert iteration versus matched replay on m14

Both arms started from the same frozen seed-0 m14 checkpoint. Expert iteration sampled 32 proofs on each of 512 synthetic target problems per round. Lean-accepted generations, including valid alternative routes, were eligible for training alongside clean replay. The control used clean K12 replay throughout. The arms matched optimizer updates and non-padding training tokens at **every update**, reaching 2,400 updates and 288,805,744 tokens per arm. Across four rounds, Lean accepted 47,418 of the 65,536 rollout attempts, including **34,653 correct attempts with live target use**. These are counts of generations across repeated prompts. The training records separately count selected proofs and their repeated presentations. [Training design](../../experiments/strategy-decomposition/m14-strategy-reliability/proposal.md) · [Round receipts](../../experiments/strategy-decomposition/m14-strategy-reliability/metrics.jsonl)

**Primary endpoint.** On the nine locked target problems, expert iteration had to beat both its frozen baseline and matched replay by at least five percentage points in the fraction of attempts yielding a correct target-using proof. Each checkpoint had 32 attempts per problem, or 288 attempts. The remaining ten locked problems comprised nine paired alternatives and one optional-route exercise. The baseline and all eight post-training checkpoints were scored under common sampling settings. [Scoring protocol](../../experiments/strategy-decomposition/m14-strategy-reliability/proposal.md) · [Checkpoint results](../../experiments/strategy-decomposition/m14-strategy-reliability/summary.json)

| Round | Cumulative expert rollout attempts | Expert target hits | Replay target hits | Expert minus baseline | Expert minus replay |
|---|---:|---:|---:|---:|---:|
| 0 · shared baseline | 0 | 3/288 (1.0%) | 3/288 (1.0%) | — | — |
| 1 | 16,384 | 20/288 (6.9%) | 28/288 (9.7%) | +5.90 pp | −2.78 pp |
| 2 | 32,768 | 15/288 (5.2%) | 21/288 (7.3%) | +4.17 pp | −2.08 pp |
| 3 | 49,152 | 10/288 (3.5%) | 34/288 (11.8%) | +2.43 pp | −8.33 pp |
| 4 | 65,536 | 16/288 (5.6%) | 46/288 (16.0%) | +4.51 pp | −10.42 pp |

**No round crossed both thresholds.** At round four the paired 95% problem-bootstrap interval was **0.00 to +12.15 points** for expert minus baseline and **−24.65 to 0.00 points** for expert minus replay. The observed replay advantage came from more frequent success on the same two target problems. Expert iteration had 5 and 11 hits in 32 attempts on those problems. Replay had 16 and 30. Both had zero on the other seven. No expert checkpoint reached 16/32 on any target problem. [Locked-test summary](../../experiments/strategy-decomposition/m14-strategy-reliability/summary.json) · [Scorer and paired resampling](../../code/strategy-decomposition/m14_reliability.py)

| Final textbook readout | Frozen m14 | Expert round 4 | Replay round 4 |
|---|---:|---:|---:|
| Target problems, valid attempts by any route | 3/288 | 21/288 | 54/288 |
| Target problems solved at least once, pass@32 | 1/9 | 2/9 | 2/9 |
| Alternative problems, valid attempts by any route | 3/288 | 43/288 | 29/288 |
| Alternative problems solved at least once, pass@32 | 1/9 | 4/9 | 2/9 |
| Optional exercise, valid attempts | 7/32 | 32/32 | 31/32 |

Expert iteration solved more attempts on the alternative problems than replay did, while replay solved more on the target problems. The expert-minus-replay advantage in *overall solving* was 16.32 points smaller on targets than on alternatives (paired 95% interval −36.81 to +2.08). Neither arm used the target on the nine alternative problems at round four. The comparison supports a narrow conclusion about this training recipe, seed and panel. It leaves open why replay amplified the strategy and whether the result would repeat on new problems or seeds. [Full paired comparison](../../experiments/strategy-decomposition/m14-strategy-reliability/summary.json)

## 6. Holding out a connected three-step strategy

The target was a forward chain of two implication applications whose final result supplies the **left conjunct** of a conjunction. For example, derive `Q` from `P` and `P → Q`, use `Q` and `Q → R` to derive `R`, then use that same `R` to construct `R ∧ S`. The full-data gate required each seed to demonstrate the connected strategy across problems and template families, and to demonstrate each component separately. All three seeds passed. Three 9.56M-parameter holdouts were then pretrained from scratch on 154,937 K12 proofs. The filter removed all 57 direct demonstrations and six protected overlaps. Both component strategies remained in training. [Registered gates](../../experiments/strategy-decomposition/three-step-recovery/proposal.md) · [Training pool and exposure audit inputs](../../experiments/strategy-decomposition/three-step-recovery/holdout-registration.json)

Each checkpoint attempted the same 64 synthetic development targets 32 times each. A hit required a Lean-accepted proof that used the connected strategy on a path to the conclusion. The table counts all 2,048 attempts per checkpoint in the denominator. The target counts were recounted from the saved per-attempt verdicts. Full-data decision (`~/.cache/nd-rl/strategy-decomposition/three-step-recovery-1/jobs/exposed/decision.json`, local run cache, not in the repository) · Holdout decision (`~/.cache/nd-rl/strategy-decomposition/three-step-recovery-1/jobs/holdouts/decision.json`, local run cache, not in the repository)

| Seed | Full-data target hits | Holdout target hits before RL | Target problems with ≥1 holdout hit |
|---|---:|---:|---:|
| 0 | 434/2,048 (21.2%) | 281/2,048 (13.7%) | 41/64 |
| 1 | 491/2,048 (24.0%) | 503/2,048 (24.6%) | 55/64 |
| 2 | 433/2,048 (21.1%) | 267/2,048 (13.0%) | 33/64 |

To proceed to RL, every holdout had to produce **at most 5 hits in 2,048 target attempts** and retain at least 80% of its paired control’s valid-proof rate and strategy-hit rate on each component panel. Seed 0 also missed the forward-chain component threshold, seed 1 missed the left-conjunct threshold, and seed 2 retained both. All three exceeded the target-hit ceiling and used the connected strategy in all four target families. The experiment therefore stopped after the frozen holdout evaluation. **No RL ran, and no RL recovery cost was measured.** Per-seed threshold checks and coverage (`~/.cache/nd-rl/strategy-decomposition/three-step-recovery-1/jobs/holdouts/decision.json`, local run cache, not in the repository)

## What the experiments establish together

The strongest positive RL result is the three-seed Apply → Apply comparison. On the fresh three-premise synthetic panel, expert iteration eventually raised successful strategy use above clean replay in every seed. Every trained holdout had already demonstrated the excluded relationship before receiving RL. Removing demonstrations of a relationship still leaves its component inferences available for composition. These experiments can measure how training changes the frequency and reliability of that behavior. They have yet to identify a checkpoint for which RL first made the strategy available. [Chain results](../../experiments/strategy-decomposition/chain-recovery/results.md) · [Synthetic screen](../../experiments/strategy-decomposition/base-strategy-screen/results.md)

The choice of test changed what a low score meant. On five-premise chains the models struggled to construct a legal proof state. On the general textbook collection even a fully exposed model rarely used the target. On textbook problems with a verified opportunity, the m14 baseline used the strategy on every successful target development proof, but successful proofs were scarce. Keeping **valid proofs by any route**, **valid proofs using the strategy**, and **the number of distinct problems reached** separate makes these outcomes distinguishable. In the round-four replay result, 46 hits on two problems reflect improved reliability on a narrow slice of the panel. [Chain-choice comparison](../../experiments/strategy-decomposition/chain-choice-any-order/results.md) · [Textbook development gate](../../experiments/strategy-decomposition/strategy-selection-rl/results.md) · [Locked-test counts](../../experiments/strategy-decomposition/m14-strategy-reliability/summary.json)

The chain and m14 RL experiments asked different questions with different targets, training prompts, numbers of rounds and evaluation panels. Their opposing expert-versus-replay results cannot isolate which of those differences drove transfer. The chain comparison has three training seeds. The screen, the general textbook transfer and the m14 pilot share seed-0 checkpoints. Their problem-bootstrap intervals describe variation over problems for those checkpoints and leave training-seed variation unmeasured. [Chain design](../../experiments/strategy-decomposition/chain-recovery/proposal.md) · [m14 design](../../experiments/strategy-decomposition/m14-strategy-reliability/proposal.md)

## Evidence and artifact status

The chain-recovery recount reproduced all 78 readouts. The any-order review reproduced both strict- and relaxed-order labels and corrected how first-action acceptance was described. The screen and the m14/m15 extension have local raw-output and Lean checks. Independent reviewer sign-off remains pending for the later screen and textbook reports. For this synthesis, a separate aggregation of the saved m14 verdict rows reproduced the live hit counts and denominators across all nine locked-test checkpoints and all three strata. This recount uses the saved Lean verdicts. [Chain review](../../experiments/strategy-decomposition/chain-recovery/review/review.md) · [Chain-choice review](../../experiments/strategy-decomposition/chain-choice-any-order/review/review.md) · [Screen verification](../../experiments/strategy-decomposition/base-strategy-screen/results.md)

The m14 reliability worker recorded exit 0 and its pod terminated after about 82 minutes (roughly $2.86 at the recorded $2.09/hour). The private archive prefix is `hf://buckets/cyu-later/nd-figures/strategy-decomposition/m14-reliability-1/jobs/paired/`. Of 169 manifest entries, 165 local files matched their SHA-256, including the summary, evaluations and metrics. The local checkpoint files for rounds one and two of replay and rounds three and four of expert iteration were empty at verification. Reusing those weights requires restoration and hash verification. Their remote contents were not verified for this report. Output manifest (`~/.cache/nd-rl/strategy-decomposition/m14-reliability-1/jobs/paired/outputs.json`, local run cache, not in the repository) · [Workstream compute ledger](spend.md)
