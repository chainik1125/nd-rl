---
written_on: 2026-12-08
---

# Can expert iteration make m14’s omitted proof strategy reliable?

**Question.** How many verifier-guided RL attempts does m14 need to increase its probability of producing a correct proof that uses its omitted strategy on unseen textbook problems? The strategy is an implication elimination whose result supplies the **left input of conjunction introduction** and contributes to the conclusion.

**Why m14.** Before RL, m14 demonstrated the strategy in 821/2,048 attempts on targeted synthetic exercises. On seven target Metamath development problems, it produced two correct proofs in 224 attempts, on two different problems. Both used the strategy. The full-data checkpoint produced eight correct proofs in 224 attempts and all eight used it. The earlier experiment stopped under its registered strategy-choice gate. These observations motivate a separate experiment on the frequency of successful execution. The 19 locked test problems have received zero model attempts. [Synthetic results](../base-screen-m14-m15/results.md) · [Development gate](../strategy-selection-rl/results.md) · [Frozen evaluation panel](../strategy-selection-rl/eval/README.md)

## Training comparison

Start both arms from the same frozen seed-0 m14 checkpoint. Keep round zero as a shared baseline. Use one training seed for this pilot. [Checkpoint hash](../strategy-selection-rl/registration.json)

| Arm | Training data and updates |
|---|---|
| Expert iteration | Generate proofs on 512 fresh synthetic problems where a verified solution uses m14. Sample 32 attempts per problem per round at temperature 0.8. Use Dan’s T1 recipe to train on Lean-accepted generations mixed with clean m14 K12 replay. Every valid solution is eligible, including solutions that take a different route. |
| Replay only | Continue from the same weights using the same optimizer, shared clean replay draws and matched update and training-token budgets. Replace the expert-generated examples with additional draws from m14’s strategy-free K12 pool. |

Build the rollout pool independently of the textbook exercises. Allocate 128 problems each to four places where the target can occur: at the final conjunction, inside a conditional proof, before a further elimination, and inside a case branch. Assign each generator to one group by construction. Require a Lean-verified witness with the dependency in the designated position. Give the model only the premises and goal. Freeze all 512 prompts before sampling and reuse them across rounds. Check theorem classes against K12, previous panels, both evaluation splits and the sealed 72, including the family checks used for the textbook split. Audit replay for zero written occurrences of the omitted dependency. [Detector and theorem-class checks](../../../code/strategy-decomposition/build_textbook_selection.py)

Run four rounds with up to 600 optimizer updates per arm per round. Save post-update checkpoints at 16,384, 32,768, 49,152 and 65,536 cumulative attempted RL proofs. Count failed generations in that budget. If a round yields zero accepted proofs, record it, keep both checkpoints fixed for that round and charge its rollouts. Record accepted proofs, live target proofs actually selected for training, optimizer steps and training tokens. This distinguishes a lack of examples to reinforce from a failure to transfer after training on successful examples. [Expert iteration and replay recipe](../chain-recovery/proposal.md#rl-and-supplied-replay)

## Measurement and decision

Use the existing 14 development problems for round-by-round monitoring. Keep the full four-round schedule fixed. After training finishes, score the baseline and all eight registered post-round checkpoints together on the **same 19 locked problems**: nine target problems, nine paired alternatives and one optional problem. Use the same sampler, sampling seed 72032, temperature 1.0 and 32 attempts per problem for every checkpoint. Each target readout therefore has 288 attempts. Lean judges correctness. The m14 detector traces the citation from the left conjunct back to the application and checks that it contributes to the conclusion. Failed attempts stay in the denominator. [Evaluation manifest](../strategy-selection-rl/eval/manifest.json) · [Scoring code](../../../code/strategy-decomposition/base_screen_score.py)

**Primary prediction.** At round four, expert iteration increases the per-attempt rate of valid target-using proofs on the nine target problems by **at least 5 percentage points over the frozen baseline and at least 5 points over replay only**. This is a proposed detectable improvement, equivalent to at least 15 additional hits in each comparison. Report both differences even if either misses the threshold.

**How much RL?** Report the first registered round meeting both thresholds, its cumulative training attempts and updates, and whether the gain persists at round four. If there is no crossing, report that the threshold was unreached through the observed budget. Also report the number of target problems where at least 16/32 attempts use the strategy successfully and how many of those had 0/32 at baseline. This distinguishes a higher average from reliable execution on individual problems.

**Is the gain specific to this strategy?** Compare the expert-iteration advantage over replay in *overall valid-proof rate* on the nine target problems with the same advantage on their nine alternative partners. A larger solving gain on target problems alongside a primary-endpoint gain supports a strategy-specific benefit. Similar solving gains on both sets support broader proof improvement. A higher target-hit rate with flat solving indicates a change in proof route. Report valid alternatives, live target use and pass@32 in both groups, plus the optional problem separately. Report paired 95% bootstrap intervals over the nine problem pairs, keeping arms and rounds together. With nine pairs and one training seed, estimates are exploratory. The two development hits already establish that the strategy was available before RL.

## Budget and launch requirements

Proposed ceiling: **one A100, four cumulative pod-hours and US$10**, including setup and retries, stopping at the first limit. Save checkpoints, sampled attempts, Lean verdicts and per-round metrics under the private bucket prefix `hf://buckets/cyu-later/nd-figures/strategy-decomposition/m14-reliability-1/`. Sync after each round, verify the final upload and configure automatic pod termination on completion, error and deadline. Report partial rounds separately if the cap binds. The analysis belongs in this experiment folder.

Before launch, build and hash the rollout and replay pools, verify the matched-update worker and automatic shutdown, and commit the exact command, seeds and budget. Proceed from the existing m14 checkpoint once those checks pass. The previous development gate supplies the motivation for this study and its thresholds apply only to the earlier strategy-choice question.

## Frozen inputs and launch

The [registration](registration.json) records the checkpoint, seeds, four training strata and file digests. Local inputs live under `artifacts/inputs/`. The [builder](../../../code/strategy-decomposition/build_m14_reliability.py) freezes 512 prompt-only exercises and 20,000 clean replay records. Reference proofs are retained locally for audit. The [bundle](bundle.json) contains only the rollout prompts, clean replay, starting weights, evaluation prompts, scoring-group identifiers and pinned runtime code.

Each round accumulates distinct Lean-accepted generated proofs, draws up to four per problem and gives each selected proof four copies in the training mixture. Both arms use the pinned T1 fine-tuner, with 128 whole proofs drawn per expert update, AdamW, peak learning rate 0.0003 and 50 warmup updates. The replay arm receives the exact shared replay rows from each expert batch. Replacement draws match its **non-padding state-plus-action tokens at each update**. Where a token count falls between attainable whole-proof sizes, the replay arm fills the remainder with complete state/action examples from clean replay. Per-round receipts record these replacements, actual tokens and training presentations of live generated proofs. The saved schedule makes the matching auditable. [Paired trainer](../../../code/strategy-decomposition/m14_matched_train.py)

From the repository root, the **paid launch** is:

```sh
code/.venv/bin/python code/strategy-decomposition/runpod/m14_reliability_launch.py run
```

The same entry point accepts `plan` for an offline budget and bundle check, `smoke` for a disposable CPU exercise, `pull` for durable results, and `cleanup` for an outstanding pod in this experiment’s ledger. Following an interrupted attempt, `run --retry` uses the remaining cumulative budget and restores verified stages. The supervisor selects the lower available secure quote for a single 80 GB A100 PCIe or SXM4, caps the hourly rate at $2.50, arms the pod’s shutdown guard before bundle upload, and confirms termination by reading back the pod state. [Launcher](../../../code/strategy-decomposition/runpod/m14_reliability_launch.py)

The private bucket stores results under `hf://buckets/cyu-later/nd-figures/strategy-decomposition/m14-reliability-1/jobs/paired/`. The laptop mirror is `~/.cache/nd-rl/strategy-decomposition/m14-reliability-1/jobs/paired/`. Each round has post-update checkpoints, raw compressed attempts, Lean verdicts and exact batch schedules. `metrics.jsonl` records every completed round. After the final test, `summary.json` gives the two primary differences, first threshold crossing, paired solving contrast and problem-level coverage. The launcher verifies downloaded file hashes against `outputs.json`.

To rebuild a missing local bundle, first restore the registered K12 pools, textbook audit inputs, previous synthetic panels, cached m14 checkpoint and pinned Dan fork used in this workstream. Then run:

```sh
ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 PYTHONHASHSEED=0 code/.venv/bin/python code/strategy-decomposition/build_m14_reliability.py
code/.venv/bin/python code/strategy-decomposition/runpod/m14_reliability_launch.py build
code/.venv/bin/python code/strategy-decomposition/runpod/m14_reliability_launch.py plan
```

**Local preflight.** The final bundle ran one CPU round on three disposable fixture prompts, including sampling, Lean scoring, both trainers, final evaluation and a repeat from saved artifacts. Both arms completed four optimizer updates and 22,864 non-padding tokens. The empty-round check preserved the initial weights for both arms. All 20,000 production replay rows encoded successfully. Seventeen offline tests passed in the shutdown and supervisor suite. A100 throughput, live bucket transfer and termination of a real pod remain to be measured on launch. [Preflight receipt](preflight.json)
