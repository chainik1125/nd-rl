---
written_on: 2026-12-07
---

# Do the pretrained holdouts use their omitted strategies on textbook proofs?

On strategy-targeted synthetic problems, all five holdouts could produce the proof pattern removed from their training data. The textbook test asks whether they also choose it when an exercise gives them less guidance about which method to use. We predict that at least three of the five holdouts will use their omitted strategy on a smaller fraction of attempts than on their own synthetic discovery panel. The paired full-data control tells us whether any drop is specific to the holdout or common across models on this benchmark. [Original screen](../base-strategy-screen/results.md) · [m14 and m15 follow-up](../base-screen-m14-m15/results.md)

**Design.** Evaluate Dan’s frozen 9.56M-parameter full-data checkpoint and the five seed-0 holdouts. m14 and m15 exclude ways of using an application result in a construction. m16–m18 exclude ways of closing a conditional proof with a constructed result. Give every checkpoint the same 72 sealed textbook problems, with only the premises and goal. Sample 32 proofs per problem at temperature 1.0 using the frozen discovery decoding limits and the same sampling seed across checkpoints. This gives **2,304 attempts per checkpoint and 13,824 total**. Sample the control once and score its proofs with all five exclusion detectors. Stop at this fixed budget. The study requires only inference and Lean scoring. [Registered strategy definitions and sampling protocol](../base-strategy-screen/proposal.md#protocol)

**Primary comparison.** For each holdout, report the percentage of all attempts producing a Lean-valid proof that uses its excluded strategy on the path to the conclusion. Compare it with the control on the same problems. Also report how many of the 72 problems elicited that strategy, the overall valid-proof rate, and the fraction solved at least once in 32 tries. Use paired 95% bootstrap intervals over problems. Record written matches separately so the synthetic comparison can use the same detector definition on both datasets. [Pinned scorer](../../../code/strategy-decomposition/base_screen_score.py)

**Interpretation.** If the control uses a strategy across several textbook problems and the holdout uses it less often while solving a similar share overall, that supports a difference in strategy choice. If both rarely use it, these exercises provide little evidence about that strategy. A lower rate for both models could reflect the mix of textbook problems, including how often the strategy is useful. One training seed limits conclusions to these checkpoints.

**Before scoring.** Freeze checkpoint hashes and settings. The restored m16 checkpoint matches the training worker’s recorded size and SHA-256. Report an aggregate sensitivity analysis excluding textbook theorem classes flagged by the existing overlap audit, since the historical control saw six flagged K12 training rows. Keep per-problem outputs in the local, untracked textbook directory and publish only aggregates. The 72 problems are reserved for transfer evaluation. Any later RL candidate selection uses separate development data. [Checkpoint record](../base-strategy-screen/results.md#records-and-checks) · [Overlap audit](../base-strategy-screen/proposal.md#training-pools-for-the-23-models) · [Sealed-set rules](../../../CLAUDE.md#data-integrity)

**Launch settings.** Run locally on CPU with four Torch threads and batch size 64 for all six checkpoints. The common sampling seed is 72032. Use 48 proof steps and 256 tokens per action. Use 2,000 paired bootstrap draws with seed 72. The six frozen weight digests and sampler digest are in the [registration](registration.json). Run the synthetic smoke first, then launch once from the repository root:

```sh
ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 code/.venv/bin/python -u code/strategy-decomposition/textbook_transfer.py smoke
mkdir -p docs/textbook-problem/textbook72/strategy-transfer-1
ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 nohup code/.venv/bin/python -u code/strategy-decomposition/textbook_transfer.py run >> docs/textbook-problem/textbook72/strategy-transfer-1/worker.log 2>&1 < /dev/null &
```

The runner saves raw generations and per-problem counts in the gitignored local directory and publishes aggregate counts and intervals beside this proposal.
