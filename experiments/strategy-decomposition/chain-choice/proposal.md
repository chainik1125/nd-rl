---
written_on: 2026-11-29
written_by: agent:codex
---

# Does RL improve the choice of an intermediate conclusion?

**Proposed follow-up to chain recovery, using frozen checkpoints.** We predict that, given two legal first applications, the model trained with verifier-guided expert iteration will more often favor the one that leads to the requested goal. We will test whether this preference changes when we change the goal and whether it reverses when we exchange the connections between the intermediate facts and the goals.

The original panel measured the frequency of Lean-valid proofs containing an Apply → Apply dependency. All three holdout seeds already produced such proofs before RL. At round 5 the mean rate was 32.39% with expert iteration and 25.08% with replay alone, over 256 problems and 128 attempts per problem per seed and checkpoint. That result leaves open whether the model learned to choose a useful first step or simply became more likely to finish a chain. This follow-up was designed after seeing those results. Its predictions apply to a fresh panel. [Original experiment](../chain-recovery/proposal.md) · [Interim inspection and count sources](../../../docs/strategy-decomposition/log.md#2026-11-30-0607-utc--interim-inspection-of-cr-k12drop-1)

The [launch instructions](launch.md) give the frozen bundle checksum, local readiness checks and exact RunPod command. The [input manifest](data-manifest.json) records the panel and checkpoint hashes.

## One test case

Start with the common fact `P ∨ Q` and two implications, `(P ∨ Q) → R` and `(P ∨ Q) → S`. Either first application is legal. Add two more premises as shown below. Each row is a separate prompt.

| Last two premises | Requested goal | First result that finishes in one more application |
| --- | --- | --- |
| R → P, S → Q | P | R |
| R → P, S → Q | Q | S |
| R → Q, S → P | P | S |
| R → Q, S → P | Q | R |

Within each pair, only the goal changes. Across pairs, the same goal requires the opposite first step. A model that always prefers the first implication, or always associates goal P with intermediate R, gains no average advantage. Both branches are ultimately provable, so an unconstrained proof can start on the other branch and recover. We score first choice and completed proof separately. The pinned environment reproduced all four reference certificates. Lean 4.36.0 accepted all four and rejected the same four certificates paired with their opposite goals.

## Panel and checkpoints

- Generate 64 independent premise sets from the five-premise construction above. Each set contributes both goals under both wirings, for 256 prompts. Use consistent propositional formula substitutions within the four-atom vocabulary P, Q, R, S to vary formula structure. Match the two intermediates in token length, and likewise the two goals. Randomize atom names and premise order jointly across each group of four. Counterbalance branch position across groups. The goal and ordered premises are the entire input to free generation.
- Accept a group only if the premises are jointly satisfiable, the two intermediates and two goals are distinct from one another and from the initial facts, and neither goal is immediately available. Enumerate the application graph from the premises. Require exactly two legal first applications, zero one-application routes to either goal, and exactly one two-application route per goal with the intended branch. Other natural-deduction routes remain eligible for the solve metric. Lean-check all reference proofs.
- Select in deterministic generator order (seed 3701), before inspecting checkpoint outputs. Keep one group per structure up to atom renaming, premise permutation, and branch exchange. Screen every member against full K12, replay, the RL prompt pool, the original panel, and repository evaluation sets including the sealed 72 using both workstream renaming-class checks. Also audit premise permutations for training overlap. Discard the entire group if any member collides. Keep the two intentional pairings within each group. Record generation and rejection counts, hashes, and the final distribution of formula shapes. These are fresh examples of **argument-role forward chains**. The design does not measure curried application or generalize across all proof strategies. [Tokenizer vocabulary](../../../code/strategy-decomposition/pinned/lean_tok.py) · [Overlap checks](../../../code/textbook_problem/check.py)
- Use three matched checkpoints per seed for seeds 0, 1, and 2 in `cr-k12drop-1`: holdout Stage 1, holdout post-update round 5 with expert iteration, and replay-only post-update round 5. Round 5 was the latest common round at the interim inspection. It is fixed here before scoring this panel. Verify weight hashes and matched update counts from the run records. The primary comparison is expert iteration versus replay. The shared Stage-1 checkpoint measures how much goal-sensitive behavior existed before either continuation. [Parent protocol and checkpoint provenance](../chain-recovery/proposal.md)

## Two readouts from each checkpoint

**Primary — goal-sensitive first choice.** Supply the five ordinary premise declarations in their displayed order, exactly as the reference encoder emits them. At that state the model sees both branches and the goal. Score each of the two complete legal first actions by summing its next-token log probabilities at temperature 1, including the action terminator and EOS using the sampler convention. Use the canonical names and fixed name offset zero. Keep all model logits in each token softmax. Normalize the two resulting sequence probabilities against each other only after scoring the full actions. The two candidate token strings are identical across the goal swap. Save both raw log probabilities so a strong relative preference at negligible absolute probability is visible. [Pinned state and action encoder](../../../code/strategy-decomposition/encoder.py)

For each prompt let *q* be the normalized probability of the useful action. Average *q* equally across the four prompts of each group, then across groups and seeds. **50% is the goal-insensitive baseline** for this paired score, even for a policy with a strong fixed branch preference. Also report the fraction of groups where the preferred action is correct on all four prompts, with exact ties counted as failures. A useful first choice can be made by matching formulas one step ahead. This score alone cannot establish an internal planning mechanism.

**Secondary — spontaneous choice and proof completion.** Start from the ordinary initial state with no supplied declarations, forced choices, or branch labels. Generate 32 attempts per prompt at temperature 1, with the parent limits of 48 steps and 256 tokens per action, sampling seed 1000 and fixed batch layout across checkpoints. Ignore only correctly restated premises and valid reiterations when identifying the first inference. Classify it by its actual cited formulas and references as useful branch, opposite branch, other inference, or no valid first inference. Keep every attempt in the denominator, including malformed and unfinished proofs. Record Lean acceptance and whether the chosen first result actually feeds a conclusion-path application. In particular, distinguish an opposite-branch start followed by a valid recovery from a failed proof. Report first-choice frequencies, mean per-attempt solve rate, prompt-level pass@32, and accepted intended-chain rate. Break down solve and chain counts by first-choice category. [Sampler](../../../code/divergence/state_visit.py) · [Lean checker](../../../code/textbook_problem/lean.py) · [Conclusion-path scoring](../../../code/strategy-decomposition/score.py)

## Prediction and interpretation

Our proposed effect size is **at least +5 percentage points** on the primary score for round-5 expert iteration versus round-5 replay. Report the paired difference for each seed, the three-seed mean, and a 95% interval from 5,000 bootstrap draws of whole premise groups, preserving both goals, both wirings, and all checkpoints for each draw. The interval describes uncertainty over groups conditional on the three seeds. Use the same units for comparisons to Stage 1. Report outcomes below the proposed effect size, including wide intervals.

| Outcome on the fresh panel | Interpretation |
| --- | --- |
| Stage 1 already selects the useful branch above 50% with its interval clear of 50%. Later checkpoints mainly improve completion. | Goal-sensitive choice was present before RL. Improved execution or elicitation can explain the later gain. |
| Expert iteration beats replay by at least 5 points, its paired interval excludes zero, all three seed differences are positive, and it improves over Stage 1. | Evidence that training on verifier-selected discoveries improved goal-sensitive choice. A gain in spontaneous useful first moves shows whether this transfers to free proof generation. |
| Expert iteration and replay both improve similarly over Stage 1. | Continued training is sufficient for the observed improvement. The experiment gives little evidence for an additional RL benefit at this resolution. |
| Only the two-candidate score improves, or the interval includes both zero and a 5-point gain. | In the first case, the preference is detectable under supplied premises. In the second, the primary comparison is inconclusive. Report the free-generation outcomes in either case. |

For the stronger behavioral question, count per seed the prompts where Stage 1 solved 0/32 and expert iteration solved at least 16/32. Give the replay count under the same criterion and identify how many prompts satisfy it only with expert iteration. Report the analogous counts for accepted intended chains. Zero observed successes is a finite-sample bound. Even a large shift on this panel would establish transfer on this family of forward chains, while leaving the origin of the underlying skill open.

## Budget, gates and deliverables

The fixed budget is 9 checkpoints × 256 prompts × 2 candidate scores (4,608 action likelihoods) plus 9 × 256 × 32 free proofs (73,728 evaluation attempts). Training updates and training rollouts are both zero. Use the cached checkpoints. The proposed paid-compute ceiling is 4 GPU-hours or US$10, whichever comes first. Record actual model, Lean and hardware versions, time and spend. If the cap interrupts a run, publish the missing cells and leave the primary three-seed comparison open if incomplete.

Before scoring, freeze the panel, reference and checkpoint hashes, seeds, sampler configuration, scoring code and exact command. Gate on all 64 groups passing the structural and overlap checks, Lean accepting the references, and the four-way swap giving exactly 50% for a fixed-branch scorer and 100% for a reference scorer. Check action likelihoods against a token-by-token calculation, and exercise free-generation scoring on premise copies, detours, malformed actions and accepted alternatives. If a gate fails, record it and correct the implementation before any model readout. If 64 eligible groups cannot be built, revise the design before scoring. Stop at the fixed budget with no panel redesign or checkpoint selection based on outputs.

Save per-action log probabilities, attempted proofs, Lean verdicts, first-choice labels and per-group scores. Publish the three seed-level contrasts and paired intervals beside the free-generation results. Inspect at least 20 raw examples from this synthetic panel and have an independent reviewer recount the reported numbers from the saved outputs.

## Results storage

Use `cc-r5-1` as the first evaluation run ID. The pod, private bucket and laptop mirror use the same layout below their respective run roots.

| Location | Run root | When to look here |
| --- | --- | --- |
| RunPod | `/workspace/chain-choice/runs/cc-r5-1/` | Live outputs while the worker runs |
| Private Hugging Face bucket | `hf://buckets/cyu-later/nd-figures/chain-choice/cc-r5-1/` | Durable outputs after each completed readout and the final sync |
| Laptop | `~/.cache/nd-rl/chain-choice/cc-r5-1/` | Local copy after pulling from the bucket |

Under the run root, save the frozen panel in `panel.jsonl` and the configuration and input hashes in `manifest.json`. Put each checkpoint's outputs in `s<seed>/<checkpoint>/`, where the seed is 0, 1 or 2 and the checkpoint is `stage1`, `expert-r5` or `replay-r5`. For example, `s0/expert-r5/choices.jsonl` holds the two action log probabilities per prompt. Alongside it, save `attempts.jsonl` for free proofs and first-choice labels, `attempts.lean.json` for the corresponding verdicts, and `groups.jsonl` for per-group scores. Preserve attempt IDs across proofs and verdicts.

After the recount, save the three-seed contrasts and intervals in `summary.json` at the bucket run root and mirror it locally. Write the reviewed findings and figures in `experiments/strategy-decomposition/chain-choice/results.md` in the repo, with the exact bucket URI for the underlying data. Use a new run ID for an independent rerun.

## Automatic RunPod termination

The launcher must budget from pod creation through termination, including setup and upload time. Record each pod ID, GPU count, billed hourly rate and absolute UTC deadline at creation. Allocate the 4 GPU-hours and US$10 across the entire run, including retries. End evaluation early enough to finish cleanup within the earlier limit.

Each worker syncs completed readouts to the private Hugging Face bucket as it goes. On completion, worker error or timeout, it records the exit reason, attempts a final sync with bounded retries, then requests termination of its own pod even if the upload failed. Adapt the existing chain-recovery worker for the chain-choice output directory and bucket prefix. [Existing worker cleanup](../../../code/strategy-decomposition/runpod/worker.sh)

The launcher monitors its recorded pod IDs independently of the workers. If setup fails before the worker starts, the worker exits without terminating its pod, or the deadline arrives while the pod is still running, the launcher requests termination for that ID. It then checks RunPod until termination is confirmed, records the outcome in the run log and reconciles charges in the [workstream spend log](../../../docs/strategy-decomposition/spend.md). A failed status request leaves termination unconfirmed and triggers a retry.
