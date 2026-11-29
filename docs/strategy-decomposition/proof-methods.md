---
written_on: 2026-11-26
written_by: agent:codex
---

# Reconstructing a proof from its strategy plan

The [decomposition](decomposition.md) defines the six families and the holdout predicates. The implementation keeps enough information to reconstruct every parsed line, including unused steps.

## From a written proof to a unique strategy plan

Read each logical line as a method operating on its ordered subproofs. The rule-to-method mapping is exhaustive: conditional proof covers IMPI, construction covers ANDI and ORI1/2, cases covers ORE, application covers IMPE, extraction covers ANDE1/2, and contradiction covers NEGE, NEGI, BOTE and DN. For box-closing inferences, keep the assumption and result of each discharged subproof in their original slots.

Follow references through reiterations. Group a producer with its consumer whenever both use the same method and the producer has exactly one logical use. Count each citation slot and the final output as uses. Take these groups to maximal extent. A chain of five private applications can therefore form one application plan. A method change creates an explicit subplan relationship. Shared lemmas remain named inputs available to multiple consumers. Distinct subplans can share a lemma, so the representation is a directed acyclic graph. Unused written moves are retained and marked separately by reachability from the conclusion.

**Coverage and uniqueness.** Read the certificate in line order. A premise or assumption provides a leaf and a reiteration resolves to an earlier result. Each remaining line has exactly one of the twelve logical rule labels above, and its cited subproofs are already represented. This induction establishes coverage for any valid certificate in this propositional language, including arbitrary nesting, classical reasoning and nonminimal proofs. Group membership is unique because the method mapping is fixed, and an absorbed producer has exactly one consumer. Every conclusion that depends on two or more logical steps therefore has a genuine composition: the steps are connected inside a method or one method consumes another's result. One-inference proofs terminate directly on available evidence. Formulas, rule variants, ordered refs, scope depths and written positions suffice to reconstruct the original parsed certificate. Different proofs of the same theorem can use different strategies.

## Worked example

Given A ∨ B, A → D, B → (C → D), and C, prove D. The outer strategy is **cases**. In the A branch, apply A → D to the assumption. In the B branch, apply B → (C → D) to B and then the resulting implication to C. This proof has one outer method, two application subplans, and exhibits both *application in both branches* and *curried application*. In the family-pair decomposition this example has three logical citations. Two Apply → Cases citations connect the branch results to the conclusion. One Apply → Apply citation supplies the function within the second branch.

Pass `--compositions` to the audit command below to reproduce the [complete matrix of family pairs](../../experiments/strategy-decomposition/k12-factorization/composition-counts.json).

## K12 verification

The full-file audit distinguishes proofs by the number of logical inferences on the conclusion’s dependency path. This separates a single use of a rule from a composition of proof steps.

| Concluding method | One inference | Multiple inferences |
| --- | ---: | ---: |
| Conditional proof | 2,391 | 55,972 |
| Construct a conjunction or disjunction | 13,770 | 27,020 |
| Reason by cases | 2 | 32,328 |
| Apply an implication | 9,781 | 2,526 |
| Contradiction or double negation | 282 | 9,958 |
| Extract a component | 165 | 805 |
| **Total** | **26,391** | **128,609** |

Of the 128,609 multi-inference conclusions, 58,179 contain at least one same-family group with multiple inferences on the conclusion path. The other 70,430 compose single-inference groups through references.

Run the [decomposer](../../code/strategy-decomposition/proof_methods.py) from the repository root to reproduce the [full audit](../../experiments/strategy-decomposition/k12-factorization/method-counts.json).

```sh
code/.venv/bin/python code/strategy-decomposition/proof_methods.py data/pretrain_data/dan/train_k12.jsonl.gz
```
