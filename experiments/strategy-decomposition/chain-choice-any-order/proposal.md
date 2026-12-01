---
written_on: 2026-11-30
written_by: agent:codex
---

# Chain-choice with premises cited in any order

**Proposed A100 evaluation · `cc-r5-anyorder-1`.** When a model may start from any of the five premises, does round-5 expert iteration produce more Lean-valid proofs using the intended two-step forward chain than matched replay? The CPU pilot motivates a distinction between getting past the first line and choosing the correct intermediate. Across 1,536 attempts on 128 prompts and three expert checkpoints, relaxing order admitted 1,515 opening actions, up from 440. Lean accepted five proofs. All five took alternative routes. [Pilot traces and recount](../../../docs/strategy-decomposition/log.md#2026-11-30--any-order-premise-declarations-on-128-additional-chain-choice-prompts)

## Design

Reuse the 256 prompts (64 groups of four) and all nine frozen checkpoints from `cc-r5-1`: Stage 1, round-5 expert iteration and round-5 replay for each of three seeds. Generate from the empty proof on every attempt. A model may declare `h3` first, or declare `h1` then `h5`. Each name keeps its formula from the displayed theorem. Each premise can be declared once, at top level, before the first inference. Keep the original prompt order, temperature 1, sampling seed 1000, batch layout, 48-step limit and 256-token action limit. Run 32 attempts per prompt and checkpoint, or **73,728 free proofs**. Reuse the original two-candidate scores, which were measured after supplying all five declarations. [Parent design](../chain-choice/proposal.md) · [Frozen inputs](../chain-choice/data-manifest.json)

## Scoring and interpretation

The primary outcome is the fraction of **all attempts** that Lean accepts and that use the intended forward chain on a dependency path to the conclusion. Follow the actual premise names through local declarations and reiterations. Credit the chain when the useful first implication produces the argument consumed by the correct second implication. Also report first-action acceptance, useful versus opposite first inference, overall solve rate, pass@32 and accepted alternative proofs. Compare with the saved strict-order results by prompt and checkpoint.

**Prediction.** For the round-5 expert checkpoints, we expect at least 90% of first actions to pass and fewer than 1% of all attempts to produce an accepted intended chain. For the RL comparison, report expert minus replay in percentage points for each seed, alongside Stage 1. Use a paired 95% interval from 5,000 resamples of whole four-prompt groups. A positive interval with a positive difference in all three seeds supports an RL advantage on this panel. If openings improve but chain counts remain near zero, the ordering rule explains early stops and the RL comparison has little resolution. Report the full panel and, separately, the groups untouched by either any-order pilot. All prompts have five premises, beyond the zero to three seen in training. [Premise-count audit](../chain-choice/status.md#premise-count-diagnostic)

## Execution and budget

Before launch, freeze the evaluation wrapper, scorer, input hashes and command. Exercise an out-of-order intended chain, an unused chain, a valid alternative, a duplicate citation and a mistyped premise copy. Check the literal generated proof against the original theorem with pinned Lean 4.36.0. Inspect at least 20 raw traces and obtain an independent recount before reporting.

Use **one A100 80 GB**. Allow an estimated **15–30 minutes on the pod** and **1–2 hours end to end** including scorer preparation and checks. Proposed ceiling across retries is **1 GPU-hour or US$2.50**, whichever comes first, from pod creation through termination. Sync after each checkpoint. On completion, error or deadline, allow time for a bounded final sync, automatically terminate the pod and have the launcher confirm removal. Report any incomplete cells. [Previous A100 timing](../chain-choice/status.md) · [Parent shutdown procedure](../chain-choice/proposal.md#automatic-runpod-termination)

Save traces, Lean verdicts, strategy labels, hashes and the summary under `hf://buckets/cyu-later/nd-figures/chain-choice/cc-r5-anyorder-1/`. Mirror the same layout at `~/.cache/nd-rl/chain-choice/cc-r5-anyorder-1/`. Save the reviewed report beside this proposal.
