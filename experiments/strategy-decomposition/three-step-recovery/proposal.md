---
written_on: 2026-12-08
---

# Can expert iteration recover a three-step proof strategy from its two learned pieces?

**First decision.** Evaluate Dan’s three existing full-data checkpoints on a fresh panel of three-premise proofs. Pretrain holdouts only if those checkpoints demonstrate the connected strategy across several proof structures. Run RL only if all three holdouts are competent on the two pieces and rarely join them. [Workstream results](../../../docs/strategy-decomposition/results.md)

## The intervention

Given premises `P`, `P → Q` and `Q → R`, prove `R ∧ P`. Derive `Q` by application, use that result as the argument of a second application to derive `R`, then use that very `R` as the left input to conjunction introduction. The right input can be any available proof. A change of variable names, an intervening inference, a shared lemma or a surrounding subproof leaves the dependency intact.

In a parsed certificate, identify a conjunction introduction `c`. Its left input must originate at implication elimination `b`. The argument of that same `b` must originate at implication elimination `a`. Resolve reiterations before testing either citation. Remove the entire training proof if any such `c` occurs, including on an unused line. At evaluation, a hit requires Lean acceptance and at least one matching `c` on a dependency path to the final conclusion. A proof counts at most once per attempt. An application supplying the second application's function, a result used only as the right conjunct, or two qualifying pairs on unrelated branches are useful negative fixtures. [Existing citation convention](../../../docs/strategy-decomposition/decomposition.md) · [Proof parser](../../../code/strategy-decomposition/proof_methods.py)

### K12 feasibility audit

A read-only scan parsed all 155,000 proofs in the historical K12 file, SHA-256 `19f2812a1d5b9dfa7bf4921e02445a7d41bb77d2b9423c09451c9b7a449bcf37`. Each cell counts written proofs with at least one match. The last row counts proofs with both pairs and zero connected triples. [K12 input and component-mask manifest](../base-strategy-screen/training-manifest.json)

| Proofs | Full K12 | After dropping the connected triple |
|---|---:|---:|
| All | 155,000 | 154,943 |
| Application result supplying the argument to another application | 2,491 | 2,434 |
| Application result supplying the left conjunct | 7,760 | 7,703 |
| Connected three-step strategy | 57 | 0 |
| Both two-step pieces occurring separately | 1,678 | 1,678 |

All 57 written matches also contributed to their proof’s conclusion. This is a small intervention, about 0.037% of K12. A holdout that still joins the pieces frequently would show that direct demonstrations can be omitted at this scale while the behavior persists. The table precedes the standard exclusions for protected overlaps. Before training, freeze the final row IDs and hashes, recount these five cells and report actual tokenizer/loader exposure for each seed. Preserve the two reference slots when scoring generated Lean terms. Check both detectors against hand-labeled fixtures for connected, disconnected, reiterated, nested and unused occurrences. [Historical component counts](../../../docs/strategy-decomposition/decomposition.md) · [Prior exposure audits](../base-strategy-screen/results.md)

## Prediction and what qualifies as recovery

The primary hypothesis is that verifier-guided expert iteration increases successful use of the connected strategy on previously unseen proof structures beyond what clean replay achieves. **If the holdouts qualify**, predict that by round four expert iteration exceeds both the frozen holdout and matched replay by at least **5 percentage points** on the locked target problems, averaged equally over seeds and problems. Also predict a positive expert-minus-replay difference in all three seeds. The screening hypothesis is more uncertain. Each seed must have at most **5 hits in 2,048 attempts** on the joined strategy while retaining both component skills. Record failure at this gate as a result. A sampled zero places a bound on observable frequency at the chosen sampling settings. Report uncertainty over problem families and the number of distinct problems with any hit.

## Freeze the problems before evaluating a checkpoint

Use the existing proof language, vocabulary, action limits, strict premise convention and Lean 4.36.0 judge. Keep initial premise counts within the 0–3 range seen in K12. Give models only the sequent. Reference witnesses and strategy labels stay with the scorer. A target witness demonstrates an available route. A different Lean-valid route earns solve credit and zero target credit unless it also contains the live triple. [Premise-count diagnostic](../chain-choice-any-order/results.md) · [Base-screen evaluation design](../base-strategy-screen/proposal.md)

| Split | Proposed size | Purpose |
|---|---:|---|
| Development targets | 64 problems across four generator templates, 32 attempts each | Qualify the exposed model and screen frozen holdouts on the connected strategy. |
| Development components | 32 problems for each of the two pieces, 32 attempts each | Elicit each *specific pair* independently. Score live use of the requested pair and overall solving. |
| Development alternatives | 64 problems paired to the targets, 32 attempts each | Match premise count, goal shape and reference length where possible. A short verified solution avoids the triple. Measure general solving and unnecessary target use. |
| RL prompts | 512 target opportunities, 32 attempts each per round | Sample from training-only templates. Withhold witnesses from both training arms. |
| Locked evaluation | 128 target and 128 matched alternative problems, 32 attempts per problem per checkpoint | Use eight reserved target template families, 16 targets per family, with matched alternatives. Measure transfer and coverage across families. |

Vary the structure around the three nodes, including how the first argument is obtained, how the right conjunct is derived and how the constructed pair subsequently contributes to the conclusion. Reserve entire structural templates for the locked split. A variable renaming, premise permutation or connective substitution within a template cannot create a new family. Publish the exact template list, family assignments, witnesses, length distributions and hashes before scoring. Deduplicate by theorem class across all splits, K12, previous panels and protected sets. Keep generator families disjoint across RL, development and locked evaluation. If the requested panel sizes cannot be filled within the action and premise limits, revise the design before sampling. [Existing theorem-class and split audits](../strategy-selection-rl/eval/README.md)

## Decisions and execution order

| Stage | Procedure | Decision fixed in advance |
|---|---|---|
| 1. Exposed-model check | Score the three existing Dan Stage-1 checkpoints on development only, at temperature 1.0. Pair all model comparisons by problem and use the same evaluation sampling seed. | Each seed must achieve at least 103/2,048 live triple hits (5%), with hits on at least 13/64 targets and in at least three of four templates. Require at least 103/1,024 live hits on each component panel. Stop before holdout pretraining if this fails. |
| 2. Filtered pretraining | Train three new 9.56M-parameter holdouts from initialization with seeds 0, 1 and 2. Keep the historical architecture, tokenizer, cap-12 best-state recipe and realized update budgets of 23,951, 23,987 and 24,123. Drop matching proofs without replacement. | Verify zero written triple exposure and zero encoded presentations of its closing action with the connected evidence in the sampled proof history. Retain actual counts of both pairs, including co-occurrences. Record the protected-row difference from the historical full-data controls. |
| 3. Frozen holdout screen | Score the same development panels with the three new checkpoints. Compare each seed with its paired exposed control. | Each seed must have at most 5/2,048 live triple hits. Separately for each component, require at least 80% of the paired control’s live-pair rate **and** valid-proof rate. If any seed misses a condition, report all three and stop before RL. |
| 4. Paired continuation | From each eligible frozen base, run four rounds of expert iteration and four rounds of replay only. Keep all three seed pairs. | Use the same replay draws, optimizer, update count and non-padding token budget per update across paired arms. Run the full registered schedule and record every rollout, including failures. |
| 5. Locked readout | Once training is complete, score each seed’s shared baseline and its eight post-round checkpoints in one registered evaluation. | Report all rounds and seeds. Keep template membership, thresholds, temperatures and sampling budgets fixed after development. |

A failure in stage 1 diagnoses the proposed assay. A stage-3 failure with competent components and frequent triple use answers the omission question directly. A stage-3 failure with weak components leaves the effect on composition unresolved. The exposed and holdout training pools also differ by the protected-row removals. Report this when interpreting their baseline difference. The expert-versus-replay comparison in stage 4 starts from identical weights within each seed. [Historical Stage-1 recipe and seed budgets](../chain-recovery/results.md)

## RL, replay and readouts

Use Dan-style verifier-guided expert iteration. Sample at temperature 0.8 on the same 512 prompts each round. Mix Lean-accepted generations with clean replay, retaining valid alternative solutions under the same selection policy as the m14 reliability run. Replay draws from 20,000 clean records audited for zero written triples. Use up to 600 updates per arm per round. An empty accepted pool freezes both checkpoints for that round and still consumes the rollout budget. A round with accepted proofs but zero live triples trains normally. Log the first generated and first training-selected live triple, unique prompts with discoveries, repeated presentations and actual tokens. This separates finding reinforcement examples from generalizing after training on them. [Paired training protocol](../m14-strategy-reliability/proposal.md) · [Matched trainer](../../../code/strategy-decomposition/m14_matched_train.py)

The four doses are **16,384, 32,768, 49,152 and 65,536 attempted training proofs per expert seed**. Replay receives zero generated proofs. Evaluate at temperature 1.0 and 32 attempts per problem. The primary statistic is the fraction of *all* attempts yielding a correct proof with a live triple on the 128 locked targets. Report both paired differences, all three seed estimates and 95% intervals from paired resampling of whole template families, preserving every attempt and matched alternative within a family. The eight reserved template groups limit interval precision. Also report valid-proof rate, pass@32, and the same outcomes on alternatives. [Earlier reliability readout](../m14-strategy-reliability/proposal.md)

**How much RL?** Report the earliest registered dose at which the expert arm beats both baseline and replay by five points on average and beats replay in all three seeds. Report whether that crossing persists at round four. For the stronger claim of *reliable transfer*, count by seed how many locked problems go from 0/32 baseline hits to at least 16/32, and how many distinct families contain such problems. Compare that breadth directly with replay. Also count families with zero baseline hits across all 16 problems that acquire at least one reliable problem. If the threshold is unreached, report the observed range through 65,536 attempts per seed. If replay keeps pace, the experiment provides no RL-specific recovery estimate.

## Budget, artifacts and readiness

**The proposed budget is 12 cumulative A100-80GB pod-hours or US$30**, whichever is reached first, at a maximum of US$2.50/hour. This is a spending limit for the three-seed study, including setup, evaluation and retries. The previous one-seed m14 paired run took about 82 minutes and provides a planning reference. The larger locked panel and three new pretrains add work. Run stage 1 locally using existing checkpoints where practical. Meter the first paid seed, enforce the cumulative limit across all pods, sync after each round and terminate automatically on completion, error or deadline. Report incomplete seed pairs if the cap binds. [Prior timing and artifacts](../../../docs/strategy-decomposition/results.md)

The proposed run ID is `three-step-recovery-1`. Store the frozen manifests, stage decisions and aggregate report in this experiment folder. Store checkpoints, scored attempts, per-round receipts and hash manifests under `hf://buckets/cyu-later/nd-figures/strategy-decomposition/three-step-recovery-1/`, mirrored to `~/.cache/nd-rl/strategy-decomposition/three-step-recovery-1/` with separate seed and arm directories. Verify hashes after pull.

## Frozen panels and exposed-model launch

The [release manifest](eval/manifest.json) fixes 960 unique problems, pool seed 73031 and sampling seed 73032. The [builder](../../../code/strategy-decomposition/build_three_step.py) checks theorem-class overlap, including the protected sets, prior panels and K12. Every reference was replayed as model actions and accepted by Lean 4.36.0. Each target/alternative pair uses the same proof template, initial premise count, goal connective and reference length. The conjunction takes the two-application result on the left in the target witness and on the right in the alternative witness. Distinct formula instantiations keep the pair members disjoint under the overlap checks. A correct generated proof may use another route.

| Split | Target template families | Problems | Reference lengths |
|---|---|---:|---|
| Development | Given argument and final pair, projected argument and final pair, injected argument and final pair, given argument and discharged assumption | 64 target + 64 alternative | 6–7 ND lines, 7–8 actions |
| Development components | Forward chain, application result as left conjunct | 32 + 32 | 5 lines, 6 actions |
| Rollout | Given argument and injected result, projected argument under discharge, injected argument under discharge, duplicated argument and final pair | 512 target | 7–8 lines, 8–9 actions |
| Locked | Given argument and paired result, projected argument and injected or paired result, injected argument and injected or paired result, duplicated argument and discharged, injected or paired result | 128 target + 128 alternative | 7–8 lines, 8–9 actions |

Here “duplicated argument” means forming a conjunction from two uses of the same premise. The rollout and locked sets reserve *combinations* of construction steps. Individual operations remain shared. Each split has its own prompt-only JSONL. The [witness file](eval/witnesses.jsonl) records exact template and pair assignments, lengths and reference proofs. An independent tree traversal of all witnesses reproduced the connected-triple labels. The disposable CPU smoke exercised the bundled checkpoints, sampler, action replay, Lean judge and scorer, including a known valid alternative.

### Stage 1

From the repository root, use the registered launcher for the exposed-model check:

```sh
code/.venv/bin/python code/strategy-decomposition/runpod/three_step_launch.py run
```

The [launch registration](exposed-registration.json) pins all three full-data checkpoints, the sampling configuration, development inputs, bundle, supervisor and shutdown guard. Each checkpoint gets 6,144 attempts at temperature 1.0 for a total of **18,432**. The pod bundle contains only development prompts and scoring labels. The stage ends after reporting all three seeds and the decision about eligibility for holdout pretraining. A scientific gate failure is a completed measurement. No subsequent training job is launched automatically.

Stage 1 has a **one-hour, $2.50 maximum across its attempts**, charged against the 12-hour/$30 study ceiling. The laptop installs a detached guard on first SSH contact, before uploading the bundle. On worker completion, nonzero exit, termination signal, or deadline, the guard bounds final synchronization and sends a delete request for its own pod. The laptop supervisor also requests deletion as needed and verifies disappearance by pod ID. A timeout or network failure during verification leaves the run explicitly unconfirmed. Both routes depend on Runpod accepting deletion requests. The guard permits at most 210 seconds for finalization after the job exits, including the termination reserve. When the budget expires, it starts finalization before the hard deadline.

Results are synced under `hf://buckets/cyu-later/nd-figures/strategy-decomposition/three-step-recovery-1/jobs/exposed/`. Each seed saves its attempts, Lean verdicts, per-problem counts and receipt. The launcher checks the downloaded files against `outputs.json`. The aggregate decision is `jobs/exposed/decision.json`. Use `plan` to check the local registration, `smoke` to repeat the disposable CPU preflight, `pull` for completed results and `cleanup` to resolve an outstanding pod belonging to this run. An interrupted attempt uses `run --retry` under the remaining budget.

To reproduce the inputs from the repository root with the prior audited datasets and the three registered Stage-1 checkpoints installed, run:

```sh
ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 PYTHONHASHSEED=0 code/.venv/bin/python code/strategy-decomposition/build_three_step.py
code/.venv/bin/python code/strategy-decomposition/runpod/three_step_launch.py build
code/.venv/bin/python code/strategy-decomposition/runpod/three_step_launch.py plan
code/.venv/bin/python code/strategy-decomposition/runpod/three_step_launch.py smoke
```

### Stages 2 and 3

All three exposed seeds passed. They produced 434, 491 and 433 verified connected-triple hits respectively out of 2,048 target attempts each. The filtered pool contains 154,937 proofs after removing 57 with the connected triple and six protected overlaps. It retains 2,432 proofs with the forward chain and 7,703 with the application result as the left conjunct. Of these, 1,678 contain both components separately. The production loader reproduced all 1,239,438 encoded state/action pairs with zero skipped proofs. The [holdout registration](holdout-registration.json) records the row IDs, hashes and per-seed update budgets.

Run the following from the repository root on the laptop that holds the launch ledger and bundle. Keep the supervisor running through final sync and deletion confirmation.

```sh
code/.venv/bin/python code/strategy-decomposition/runpod/three_step_launch.py run --holdouts
```

One secure A100 trains and screens seeds 0, 1 and 2 sequentially. The three seeds share a four-hour, $10 maximum within the study ceiling, including retries. The supervisor and pod-side guard use the same automatic termination procedure as stage 1. Each seed uploads its checkpoint after training and its development scores after evaluation. The durable destination is `hf://buckets/cyu-later/nd-figures/strategy-decomposition/three-step-recovery-1/jobs/holdouts/`. Each seed directory contains `ckpts/stage1.pt`, the training exposure receipt, development attempts and verdicts, and `screen.json`. The aggregate `decision.json` records whether all three seeds qualify for a separate RL experiment.
