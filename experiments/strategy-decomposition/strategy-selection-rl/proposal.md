---
written_on: 2026-12-08
---

# Can RL teach a model when to use a proof strategy it already knows?

**Pilot.** Start with the existing seed-0 m14 checkpoint. Its omitted strategy is precise: apply an implication, then use the result as the **left input** of conjunction introduction. Before RL it did this in 821/2,048 attempts on targeted synthetic problems. On the sealed textbook set even the full-data model demonstrated it on just one of 72 problems. Neither benchmark tells us how often the model misses a good opportunity. The new experiment labels opportunities before sampling. m14 is fixed for its interpretable input-position detector and available checkpoint. The sealed problems play no role in creating, selecting or scoring the new study. [m14 baseline](../base-screen-m14-m15/results.md) · [Textbook transfer](../textbook-strategy-transfer/results.md)

## What counts as an opportunity?

Consider two exercises with the **same goal**, `Q ∧ R`, and the same number of premises. Each has a two-inference proof.

| Premises | Short proof | m14 target |
|---|---|---|
| `P`, `P → Q`, `R` | Derive `Q`, then pair it with the given `R`. | Useful. The application supplies the left conjunct. |
| `P`, `Q`, `P → R` | Derive `R`, then pair the given `Q` with it. | A different strategy fits. The application supplies the right conjunct. |

The examples illustrate the dependency. The actual evaluation uses source exercises already in the repository. For each eligible exercise, the builder considers the archived reference and two bounded searches. The second search reverses conjunctions internally and translates its proof back to the original statement. Every retained route must replay in the model’s proof environment within the decoding limits and pass Lean. Compare the smallest proof terms found with and without the live dependency. Label the shorter route, or mark an exercise optional if both are equally short. A label with just one kind of verified route establishes an opportunity to use that route. Another efficient solution may exist. [Evaluation files and selection procedure](eval/README.md)

## Data and go/no-go decision

- **Evaluation.** Use the frozen, source-disjoint [development prompts](eval/dev.jsonl) and [test prompts](eval/test.jsonl). Reserve textbook and course examples for the final measurement and use Metamath for development. Pair each target exercise with a distinct alternative exercise, prioritizing common source, goal connective, premise count and reference size. These are observational matches on existing problems. The optional exercise gives a descriptive readout. Sampling receives only the premises and goal. Audit the new RL pool against both splits before training.
- **Before RL.** Sample the full-data model and m14 on development, 32 attempts per problem at temperature 1.0. Proceed only if the full-data model uses the target live at least once on at least 3 of the 7 target problems (one third, rounded up) and more often per attempt on target than on alternative problems. Require m14 to use it live at least once on two target problems and at least 5 percentage points less often per attempt than the control on the target stratum. Require m14’s per-attempt valid-proof rate on target problems to reach at least 80% of the control’s. The fractional gate preserves the original one-third threshold on the smaller set. If the gate fails, stop before training and report which condition failed.

## Intervention and measurement

Train two arms from identical m14 weights. **Expert iteration** gets a pool of 512 new prompt-only exercises (256 preferred, 192 alternative preferred, 64 optional), with 32 attempts per exercise at temperature 0.8. Use the same frozen rollout pool for four rounds. Reuse Dan’s Lean-verifier expert iteration with 600 optimization updates per round and strategy-free K12 replay. Any Lean-valid generated proof is eligible, including an alternative route. The model never gets an opportunity label, reference proof or target bonus. **Replay only** matches the optimizer steps, token budget and shared clean replay draws, replacing the generated-proof portion with clean replay. Log attempted rollouts, accepted proofs and live target proofs actually selected for updates. Fix the checkpoint and sampling seeds before opening test. [Training recipe and replay control](../chain-recovery/proposal.md#rl-and-supplied-replay)

**Primary endpoint.** On the locked test, define selectivity as the live target-hit rate on preferred problems minus that on their matched alternative-preferred partners. A hit is a Lean-valid proof with the target on a dependency path to the conclusion. Use all attempts as the denominator. Compare the change from round zero to round four under expert iteration against the same change under replay only. Predict an advantage of **at least 5 percentage points**, with a positive change in target use on preferred problems. Sample 32 attempts per problem at temperature 1.0. Freeze the round-four comparison in advance and score the baseline, full-data control and both final checkpoints together after training.

**Did the choice help?** Report valid-proof rate, pass@32, target use among valid proofs and correct alternative routes separately for each stratum. Give paired 95% bootstrap intervals, resampling matched pairs jointly across checkpoints and keeping all attempts at a problem together. Resample optional problems separately. Higher preferred target use with stable alternative-preferred use supports selective deployment. A gain on both strata of similar size indicates a general preference for the strategy. If fewer valid proofs on alternative-preferred problems drive the contrast, report that loss explicitly. A selectivity gain with flat solve rates shows a change in proof route. Improved solving requires a gain in valid proofs on preferred problems over replay. Report the optional problem separately. A single problem cannot estimate preference across a population.

**Scope and stopping.** One exploratory training seed, four rounds, at most 65,536 training rollouts in the expert-iteration arm and 2,400 updates per arm. Record development readouts after each round to estimate the rollout cost to the first 5-point selectivity advantage over replay. Confirm directional findings with further training seeds before a general claim. Before allocating a pod, build and overlap-check the separate 512-prompt RL pool, verify replay and detector integration, benchmark the first round on disjoint fixtures, and register a wall-time and dollar ceiling. The small number of test pairs limits precision even with 32 attempts per exercise.

## Development launch

Run locally on CPU at zero cloud cost. Use the previous textbook sampler settings, including common sampling seed 72032, batch 64, four threads and 32 attempts at temperature 1.0. The fixed budget is 448 attempts per checkpoint. Save the raw generations in `artifacts/dev-gate-1/` and the decision in `development-gate.json`. Stop on a failed development gate. [Checkpoint and input hashes](registration.json)

```sh
ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 code/.venv/bin/python -u code/strategy-decomposition/strategy_selection_gate.py
```
