---
written_on: 2026-12-08
---

# m14 evaluation on scraped proof problems

The frozen panel contains **33 source problems**. m14’s target is implication elimination supplying the left input to conjunction introduction on a dependency path to the conclusion. The prompt files contain only the problem ID and the original sequent. Pair IDs, labels, source locations and verified proof witnesses are in a separate [scoring file](labels.jsonl).

| Split | Target route | Alternative route | Equal-size routes | Total |
|---|---:|---:|---:|---:|
| [Development](dev.jsonl) | 7 | 7 | 0 | 14 |
| [Locked test](test.jsonl) | 9 | 9 | 1 | 19 |

The development problems come from Metamath. The test includes 15 exercises from Roy and the Syracuse and R³ editions of *forall x*, two Lean course exercises and two Isabelle examples. For instance, *forall x: R³* gives premises equivalent to `P ∧ Q, P → R, Q → S` and asks for `R ∧ S`. The reference derives both conjuncts by implication elimination and supplies the derived `R` as the left input. This is a target opportunity even though the right input also comes from an application.

## How the panel was assembled

1. Scan 411 source records. These comprise 187 originals from the October 2 release, 50 from the Lean-course bundle and 174 from the fourth scraping batch. The October release also contains 225 transformations of earlier exercises, including proof completions and constrained tasks. Those variants are outside this source pool. The separate sealed textbook 72 serve only in the overlap audit. Source paths, hashes and the exact Lean version are in the [manifest](manifest.json).
2. Exclude five overlaps with protected data, K12 or earlier evaluation panels and three duplicate theorem classes. Compare original and curried sequents under atom renaming and premise reordering. For each remaining problem, try its archived reference and two model-independent proof searches with the repository prover. Each search visits at most 3,000 proof calls, with a proof-line budget up to 48. One search reverses conjunction order throughout, then translates the certificate back to the original problem to explore other inference orders. Replay each route through the pinned proof-state environment within the model’s 48-action and 256-token-per-action limits. Lean 4.36.0 decides validity. Eighteen rows yielded no usable verified route.
3. For the 385 eligible problems, compare the smallest verified proof term found in each route class. The scan labeled 17 target, 367 alternative and one optional. One Metamath target is a close structural variant of a reserved test exercise, leaving 16 distinct target opportunities across the splits. The split also checks formula classes after commuting conjunctions and disjunctions, currying, renaming atoms and reordering premises.
4. Pair each target with a different alternative exercise, selecting by source, top-level goal connective, premise count and proof-term size, in that order. All 16 pairs match on source and goal connective, 14 match on premise count and eight match on term size. Reserve the one optional problem for a descriptive comparison. No model samples or solve rates entered selection.

**What the labels support.** In each of the 16 target examples the retained proof demonstrates an efficient route using m14. In each of the 16 controls the retained proof demonstrates a route avoiding it. For each of those 32 exercises, the bounded search found only one route class. Absolute shortestness, necessity and the penalty for choosing the other route remain unknown. The optional exercise has two verified routes of equal size. The locked test has nine pairs, so report uncertainty across problems.

Rebuild locally from the repository root with the seven source files and the prior workstream panels installed.

```sh
PYTHONHASHSEED=0 ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0 code/.venv/bin/python code/strategy-decomposition/build_textbook_selection.py
```

Use the [experiment proposal](../proposal.md) for the development gate, evaluation settings and training comparison. Keep both splits disjoint from the future RL training pool.
