---
written_on: 2026-12-08
---

# m14 strategy-selection pilot

The registered development gate stopped the pilot before RL. On the seven target Metamath problems, both checkpoints used the strategy in every valid proof they produced. The sample therefore shows fewer successful proofs from m14 on these problems, with no observed shift toward a different successful route.

| Development stratum | Model | Valid attempts | Live target uses | Problems solved at least once | Problems with live use |
|---|---|---:|---:|---:|---:|
| Target | Full data | 8/224 (3.57%) | 8/224 | 3/7 | 3/7 |
| Target | m14 | 2/224 (0.89%) | 2/224 | 2/7 | 2/7 |
| Alternative | Full data | 14/224 (6.25%) | 0/224 | 2/7 | 0/7 |
| Alternative | m14 | 19/224 (8.48%) | 0/224 | 3/7 | 0/7 |

One training seed, common sampling seed 72032 and 32 attempts per problem. Full-data coverage, full-data selectivity and m14 coverage all passed. The target-use difference was 2.68 percentage points against a 5-point minimum (paired 95% bootstrap interval 0.00–6.25 points, 2,000 resamples of seven target problems). m14 retained 25% of the control’s per-attempt valid-proof rate on target problems, below the required 80%. The 19 locked test problems received zero attempts. Local CPU evaluation incurred zero cloud spend. [Registered protocol](proposal.md) · [Decision and raw-output hashes](development-gate.json)

A second pass checked the raw completed tactic texts with Lean 4.36.0 and traced citations from the conclusion. It reproduced all four cells. Inspection of 22 sampled outputs showed failed references to unbound lines, binder errors and truncated actions among the failure modes. Independent reviewer sign-off is pending.
