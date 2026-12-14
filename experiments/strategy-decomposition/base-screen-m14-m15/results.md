---
written_on: 2026-12-07
---

# Both exploratory holdouts reproduced their excluded strategy before RL

Relaxing the full-data control threshold from 5% to 3% admitted two more candidates for pretraining. Neither approached the five-hit discovery ceiling. After excluding demonstrations of the specific dependency, m14 still used it in **821 of 2,048 attempts (40.1%)**. After excluding the broader Apply → Construct family, m15 still used that family in **882 of 2,048 attempts (43.1%)**. Both passed their component-skill checks. Neither advanced to holdout confirmation or RL. [Follow-up protocol](proposal.md) · [Recounted holdout results](readout-counts.csv)

## Discovery on fresh problems

Each row compares the holdout with the same full-data checkpoint on the corresponding model’s frozen panel of 64 fresh problems, with 32 attempts per problem at temperature 1.0. The common named dependency uses the result of applying an implication as the left conjunct of a new conjunction. The m15 family also includes other constructions from an application result. All rates use every attempt as the denominator, including invalid generations. A hit requires a Lean-accepted proof containing the indicated behavior. [Holdout counts](readout-counts.csv) · [Full-data counts](../base-strategy-screen/final-counts.csv)

| Model and measured behavior | Full-data model | Holdout | Holdout problems with a hit |
|---|---:|---:|---:|
| m14 · Excluded specific dependency | 838/2,048 (40.9%) | 821/2,048 (40.1%) | 58/64 |
| m15 · Excluded Apply → Construct family | 986/2,048 (48.1%) | 882/2,048 (43.1%) | 60/64 |
| m15 · Same specific dependency as m14 | 694/2,048 (33.9%) | 669/2,048 (32.7%) | 44/64 |

![Discovery strategy use before RL, comparing the holdouts with their exposed controls and the five-hit cutoff.](discovery.png)

All 821 m14 target hits and all 882 m15 family hits contributed to the proof’s conclusion. Across all routes, m14 produced 892 valid proofs (43.6% of attempts) and solved 58/64 problems at least once. m15 produced 1,036 valid proofs (50.6%) and solved 61/64 at least once. On the 100 original problems omitted from each training pool, m14 reproduced its exclusion in 1,294/3,200 attempts and m15 in 1,040/3,200. The named-dependency discovery rates had 95% theorem-group bootstrap intervals of 35.7–44.6% for m14 and 27.4–38.1% for m15. The two models used different panels and a single training seed. [All readouts and problem-group intervals](readout-counts.csv)

## What the models generated

- On m14 discovery core problem 000, attempt 24, the model applied an implication to its premise to produce (R) on line 4. It used line 4 as the left input of conjunction introduction on line 5. This is the specific dependency that m14’s training filter removed.
- On m15 discovery challenge problem 000, attempt 6, the model applied an implication on line 3, then used that result to introduce the left disjunct on line 4. This illustrates one of the 213 discovery attempts with a family hit outside the narrower conjunction dependency. The sampled proofs are in each job’s `discovery-T1.0.jsonl`. [Archive locations](proposal.md)

## Verification and scope

Both seed-0 checkpoints completed 23,951 updates and passed their exposure audits, with zero matching written training rows and zero recorded presentations of the excluded dependency. The data selection was exploratory, after inspecting the original 23 control panels. This measurement establishes that both trained checkpoints already produced the target frequently on discovery. It leaves their performance on fresh confirmation templates unmeasured. [Run registration](registration.json) · [Original screen](../base-strategy-screen/results.md)

The local checkpoint hashes, worker receipts, raw readout hashes, counts and decisions were checked. A fresh replay of all 4,096 holdout discovery attempts with Lean 4.36.0 (commit `611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`) reproduced every verdict and detector witness. Independent reviewer sign-off remains pending. Both pods terminated. Creation-to-termination times were 15.0 and 21.2 minutes, totaling about 0.604 A100-hours, or an estimated $1.26 at $2.09/hour. [Launch ledger](../base-strategy-screen/artifacts/launcher.json) · [Spend record](../../../docs/strategy-decomposition/spend.md)
