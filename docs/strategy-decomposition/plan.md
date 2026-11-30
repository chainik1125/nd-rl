---
written_on: 2026-11-18
written_by: agent:codex
---

# Strategy decomposition and recovery

How much verifier-guided RL does a model need to recover a missing proof strategy on fresh problems? Use the [six recursive proof methods](decomposition.md) to describe complete proofs and their subproofs. Describe each proof by the methods it uses and the citations connecting them. Several strategies can contribute to the same conclusion. The [first experiment](../../experiments/strategy-decomposition/chain-recovery/proposal.md) holds out Apply → Apply in either input slot during K12 pretraining at Dan’s 9.56M-parameter scale. Of the 155,000 control proofs, 2,915 contain the pattern, including 251 where it produces the final conclusion. The holdout drops those rows, leaving 152,085 proofs.

The [goal-sensitive chain-choice proposal](../../experiments/strategy-decomposition/chain-choice/proposal.md) reuses the holdout Stage-1, round-5 expert-iteration, and matched replay-only checkpoints. It tests whether changing the goal changes which intermediate conclusion the model chooses when both first applications are legal.

The first chain-choice run will save its results in the private bucket at `hf://buckets/cyu-later/nd-figures/chain-choice/cc-r5-1/`. The reviewed report will live at `experiments/strategy-decomposition/chain-choice/results.md`. [Pod, laptop and per-checkpoint paths](../../experiments/strategy-decomposition/chain-choice/proposal.md#results-storage)

Budget for `cc-r5-1` (approved by Charles 2026-11-30): at most 4 GPU-hours or US$10 across all attempts, from pod creation through confirmed termination, on one 80 GB A100.

## Earlier pilot using overlapping patterns

The earlier synthetic pilot used **ordered citations between proof steps**. For example, given A, A → B and B → C, the forward-chain generator proves B, then uses that result as the argument of a second implication elimination. Curried application also uses implication elimination twice, but the first result supplies the *function* to the second step. The current experiment pools both roles as Apply → Apply. The model keeps access to implication elimination in both arms.

| Generator | Event in the written proof |
| --- | --- |
| Forward chain | A derived application supplies the next application's argument |
| Curried application | A derived application supplies the next application's function |
| Project function | Left conjunction projection supplies the function |
| Pair argument | A constructed conjunction supplies the argument |
| Pair result | An application supplies the left conjunct of a new pair |
| Inject result | An application supplies the witness for left disjunction introduction |
| Apply under assumption | An application completes a subproof discharged by implication introduction |
| Contraposition | Negation elimination supplies the contradiction for negation introduction |
| Map cases | An application supplies the result of the first disjunction branch |
| Classical reductio | Negation introduction derives the double negation that DN eliminates |
| Explosion | Negation elimination supplies the contradiction for bottom elimination |

These are operational definitions. For example, the contraposition detector can also fire inside classical reductio. Each generator substitutes formulas for metavariables and emits a reference certificate. The independent scan records *every* matching citation, including overlap across generator names. Reiterations are transparent. Exclusion scans even unused proof lines, since the model sees them during supervision. Recovery counts a use anywhere on a dependency path to the conclusion.

## Workstream boundaries

[Method ablation](../method-ablation/plan.md) uses existing K12 proofs and starts with DN, whose necessity can be established for classical-only theorems. This workstream keeps the original K12 control and changes exposure to a relationship between proof steps. [Pretrain data](../pretrain-data/plan.md) supplies the Stage-1 recipe, [finetuning](../finetuning/plan.md) covers related model adaptation, and the [textbook checker](../../code/textbook_problem/check.py) supplies the existing evaluation-set overlap audit. The [divergence dose-calibration experiment](../../experiments/divergence/dose_calib/proposal.md) provides a related design for measuring when a classical proof pattern reappears. The first endpoint concerns synthetic held-out instances. Generator provenance alone gives no guarantee that the theorem requires the reference strategy.

## Milestones

1. Drop the 2,915 exposed K12 proofs. Audit reference lengths, tokens, rule and strategy frequencies, zero written Apply → Apply exposure, overlap of encoded state/action pairs, and theorem-class overlap. Freeze the 155,000-row full and 152,085-row holdout pools, the shared clean replay draws, Dan’s prompt-only RL targets and the disjoint evaluation panel.
2. Reuse the three historical full-data checkpoints and train three paired holdout seeds using the cap-12 best-state recipe. At round zero and after each T1 round, measure how often a Lean-accepted proof uses Apply → Apply anywhere in deriving its conclusion. Retain attempt frequencies, score saved post-update checkpoints, and report the paired gap at round zero and throughout training. Report correct alternative proofs separately. Attribute gains specifically to verifier-selected discoveries only with a matched replay-only comparison. Record the attempted training rollouts at the first crossing of the registered recovery threshold and the cost to reach it.
3. For each subsequent holdout, specify the target dependency and audit its co-occurrence with retained strategies before training. Rotate the omitted strategy with the data seed fixed. Compare the loss and recovery of the omitted strategy alongside the retained strategies. Document cases where removing a generator removes its only supporting primitive rule or shifts proof lengths substantially. Add a primitive-only control before interpreting those as composition effects.
4. Expand beyond one proof skeleton per family. Add mirrored citations, variable chain lengths, nested case splits and combinations of generators. Reserve entire skeletons for transfer evaluation. Publish within-skeleton and cross-skeleton recovery separately.

See the [builder and reproduction command](notes.md), [decisions](questions.md) and [session log](log.md).
