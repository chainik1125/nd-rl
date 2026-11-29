---
written_on: 2026-11-19
written_by: agent:codex
---

# How natural-deduction proofs compose strategies

We chose the six families by asking what subproofs each of the repository’s twelve logical inference rules needs to establish its conclusion. For example, both projections take a proof of a conjunction and select one component. Implication introduction opens an assumption and discharges it, while implication elimination needs a function and its argument. Those operations get separate families. This grouping is a design choice. Other groupings are possible. Once the grouping and citation convention are fixed, each written proof has one decomposition.

## Multiple strategies in one proof

A proof records how each inference uses earlier results. Each logical inference has one family, and each citation from one logical inference to another has one ordered pair of families. A proof can use several such pairs in succession, repeat one, or use different ones in different branches. The citations preserve the dependencies even when independent steps are interleaved in the written proof.

For example, apply `P → Q` to `P`, then apply `Q → R` to the resulting `Q`. Pair the derived `R` with a given `S` to prove `R ∧ S`. This proof uses **Apply → Apply**, then **Apply → Construct**. Both contribute to its conclusion. If the proof instead concludes by citing the given `S` alone, the written chain still exposes a training model to Apply → Apply, but it earns no recovery credit.

Across all 155,000 K12 proofs, **95,728** use at least two distinct producer–consumer types in deriving their conclusion. Each proof counts once per type even when it repeats a strategy. [Full K12 composition audit](../../experiments/strategy-decomposition/k12-factorization/composition-counts.json)

## The six families and their coverage

The counts and shares group proofs by the method that produces their **final conclusion**, following reiterations back to their source. Each proof contributes to one row. Percentages are rounded independently. Within a proof, any of the six families can recur or supply inputs to another.

| Proof method | Rules | What the prover does | K12 conclusions | Share |
| --- | --- | --- | ---: | ---: |
| Conditional proof | `IMPI` | Assume A, prove B in that scope, then discharge A to establish A → B. | 58,363 | 37.65% |
| Construct a conjunction or disjunction | `ANDI`, `ORI1`, `ORI2` | Prove both conjuncts, or provide evidence for the chosen disjunct. | 40,790 | 26.32% |
| Reason by cases | `ORE` | Prove a disjunction and derive the same conclusion under each alternative. | 32,330 | 20.86% |
| Apply an implication | `IMPE` | Prove A → B and A, then use them to establish B. | 12,307 | 7.94% |
| Reason through contradiction or double negation | `NEGE`, `NEGI`, `BOTE`, `DN` | Exhibit a clash, refute an assumption, derive a goal from falsehood, or eliminate a double negation. | 10,240 | 6.61% |
| Extract a component | `ANDE1`, `ANDE2` | Prove a conjunction and select its left or right component. | 970 | 0.63% |
| **Total** | **12 logical rules** | | **155,000** | **100%** |

**Why this covers every proof in this calculus.** A premise (`PR`) or an in-scope assumption (`AS`) supplies a fact. Reiteration (`R`) points back to an available result. Every other line applies exactly one rule from the table to earlier evidence. Reading in proof order therefore covers arbitrarily long and nested derivations. A conclusion already available as a fact needs zero inference steps, as in A ⊢ A. K12 has zero such conclusions.

**How steps become a strategy.** Follow the ordered references through reiterations. Join adjacent steps in the dependency graph when they belong to the same family and the producer has a single logical use, counting the final output as a use. Extend each group as far as this rule allows. Keep shared lemmas, argument positions and assumption scopes explicit. This yields a unique plan for a given certificate. Two certificates for the same theorem can use different plans. Across all 155,000 K12 proofs, 26,391 conclusions used one inference and 128,609 used several. Expanding the plans reproduced all 1,084,995 parsed lines. [Algorithm and worked case split](proof-methods.md) · [Full K12 audit](../../experiments/strategy-decomposition/k12-factorization/method-counts.json)

## One composition type per inference dependency

A composition occurs each time a logical inference cites the output of another logical inference. Follow reiterations to the original producer. Assign that citation the ordered pair **(producer family, consumer family)**. The input slot stays in the written proof so it can be reconstructed. It adds no new type. This rule applies inside a same-family group, across groups and to each use of a shared result.

Six producer families and six consumer families give 36 cells, of which 34 occur in K12. The table counts **citation occurrences** in the 155,000 K12 demonstrations. Each of the 377,040 inference-to-inference citations contributes to exactly one cell. Inputs supplied directly by premises or assumptions are leaves. A one-inference proof has a family and zero compositions. [Counts by citation, written proof and conclusion ancestry](../../experiments/strategy-decomposition/k12-factorization/composition-counts.json)

| Producer ↓ / consumer → | Apply | Cases | Conditional | Construct | Contradiction | Project |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apply | 2,977 | 25,681 | 7,595 | 24,698 | 11,888 | 1,747 |
| Cases | 1,194 | 5,561 | 20,156 | 13,338 | 2,859 | 1,334 |
| Conditional | 2,294 | 1,795 | 12,723 | 6,106 | 1,501 | 0 |
| Construct | 5,667 | 65,949 | 22,735 | 24,970 | 4,205 | 0 |
| Contradiction | 2,339 | 24,448 | 5,980 | 17,280 | 44,345 | 365 |
| Project | 627 | 7,683 | 2,123 | 3,684 | 908 | 285 |

A proof can contain several cells. For example, construct a pair, apply an implication to it, then apply a second implication to that result. The proof contains one Construct → Apply edge and one Apply → Apply edge. For an exposure audit, divide the corpus into **contains** and **absent** for a selected cell. A proof can contribute to the counts for several different holdouts.

## Token lengths of the proposed strategies

These are deterministic counts over all 155,000 K12 demonstrations in Dan’s `lean_staten` action format. **Stripped** removes every occurrence of `have`, `:`, `:=`, `;` and `<eos>`. It retains formulas, result names, input references and rule-specific syntax, including binders and branch-closing `exact`. Proof states, premise declarations, structural reiterations and the final whole-proof `exact` are outside the measured logical moves. The measurements describe the existing encoding. [Machine-readable counts, ranges and medians](../../experiments/strategy-decomposition/k12-factorization/token-lengths.json)

| Family | Inference occurrences | Full tokens per inference, median | Stripped tokens per inference, median | Stripped tokens per same-family region, median | Input references per inference | Atomic formula tokens per inference, median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apply | 80,921 | 13 | 8 | 8 | 2 | 1 |
| Cases | 75,317 | 33 | 26 | 28 | 3 | 4 |
| Conditional | 81,365 | 45 | 39 | 40 | 1 | 6 |
| Construct | 154,706 | 24 | 19 | 20 | 1–2 | 4 |
| Contradiction | 98,882 | 15 | 10 | 14 | 1–2 | 1 |
| Project | 15,310 | 9 | 4 | 4 | 1 | 1 |

A single inference can own several model actions. Conditional proof owns its opener and its branch-closing action. Cases owns its opener and the two branch-closing actions. Inferences inside a branch are counted in their own families. A region collects the inferences grouped by the single-use rule above. Its length can grow with the number of steps.

**Premises and variables.** Each use of a premise, local assumption or previously proved result in a reference slot costs one name token. A branch binder introduces a name separately. Each written occurrence of a proposition variable (`P`, `Q`, `R`, `S`) costs one token. Repeated variables count each time, and compound formulas also carry connectives and parentheses. For example, `( P → P )` takes five tokens, two of which are occurrences of the same variable. A separate premise declaration such as `have n1 : P := h1 ; <eos>` uses three stripped tokens, or seven if its formula is `( P → Q )`.

### Length of each producer–consumer composition

Each cell gives the median **combined stripped token count of the two participating inferences**, measured at each citation of that type. These are observed pairs, so summing the two family medians need not give the cell value. A dash marks zero observed citations. Other inferences between the two endpoints contribute to their own counts. Multiple citations can share an endpoint, so adding cell lengths would double-count parts of a proof.

| Producer ↓ / consumer → | Apply | Cases | Conditional | Construct | Contradiction | Project |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apply | 14 | 32 | 36 | 23 | 27 | 16 |
| Cases | 31 | 48 | 62 | 42 | 32 | 36 |
| Conditional | 47 | 49 | 86 | 51 | 42 | — |
| Construct | 27 | 51 | 63 | 39 | 23 | — |
| Contradiction | 18 | 32 | 42 | 24 | 31 | 18 |
| Project | 12 | 27 | 36 | 20 | 11 | 12 |

**Apply → Apply** spans 8–50 stripped tokens over 2,977 citations, with a median of 14 (24 before stripping). Each occurrence has four input-reference tokens across its two inferences. A median of three refer back to original premises, following reiterations. Formula size accounts for the spread within this type. [Reproduction script](../../code/strategy-decomposition/token_lengths.py)

## What the Apply → Apply holdout removes

In `g(f(x))`, the result of the first application supplies the argument of the second. In `(f(x))(y)`, it supplies the function. Each expression has **one Apply → Apply citation**. An application that gets both inputs from earlier applications has **two citations of the same type**. In all three cases the proof is removed once. Single applications to given inputs remain available during pretraining.

| Apply → Apply in a written K12 proof | Proofs |
| --- | ---: |
| Argument slot only (forward chaining) | 2,488 |
| Function slot only (curried application) | 424 |
| Both roles somewhere in the proof | 3 |
| **Contains Apply → Apply** | **2,915** |
| **Absent** | **152,085** |

The contains and absent groups exhaust all 155,000 proofs. The 2,915 exposed proofs contain 2,977 citations of this type. In evaluation, a generated proof scores toward recovery when Lean accepts it and any application needed for its conclusion directly consumes another application, following reiterations. [Full-file audit](../../experiments/strategy-decomposition/k12-factorization/composition-counts.json) · [Recovery proposal](../../experiments/strategy-decomposition/chain-recovery/proposal.md)

## Candidate strategy holdouts in K12

The earlier seven suggestions are useful diagnostics inside five composition types. Forward chaining and curried application both map to **Apply → Apply**. Building a pair for use as an argument maps to **Construct → Apply**. An application concluding each case branch uses **two Apply → Cases** citations. Nested conditionals use **Conditional → Conditional**. Both explosion from a derived clash and classical reductio use **Contradiction → Contradiction**. In classical reductio the prover assumes ¬A, derives falsehood, discharges the assumption by `NEGI`, then applies `DN` to obtain A.

The following historical counts describe those more specific patterns. “Exact” uses the older two-layer block boundary. “Broad” follows the indicated rule and input slots anywhere in the proof. For example, a proof with an application in just one case branch already exhibits Apply → Cases, while the two-branch diagnostic requires both. [Earlier inventory](two-layer-signatures.md)

| Earlier diagnostic | Canonical signature | Exact proofs | Broad proofs | Share exhibiting diagnostic |
| --- | --- | ---: | ---: | ---: |
| Forward chaining | `IMPE(_,IMPE)` | 315 | 2,491 | 1.61% |
| Curried application | `IMPE(IMPE,_)` | 206 | 427 | 0.28% |
| Construct a conjunction as an argument | `IMPE(_,ANDI)` | 1,161 | 2,446 | 1.58% |
| Reach the same conclusion by application in both cases | `ORE(_,_,IMPE,_,IMPE)` | 1,048 | 2,362 | 1.52% |
| Derive a contradiction, then use explosion | `BOTE(NEGE)` | 3,891 | 10,926 | 7.05% |
| Discharge two assumptions into nested implications | `IMPI(_,IMPI)` | 12,591 | 12,720 | 8.21% |
| Classical reductio through a derived double negation | `DN(NEGI)` | 7,548 | 16,703 | 10.78% |

### Coverage of the seven candidates

Counting each proof once under the broad definition gives the following partition. A proof in the last category exhibits multiple earlier diagnostics.

| Candidate strategies in a proof | Proofs | Share of K12 |
| --- | ---: | ---: |
| None of the seven | 108,816 | 70.20% |
| Exactly one | 44,307 | 28.59% |
| Two or more | 1,877 | 1.21% |
| **Total** | **155,000** | **100%** |

The numerator for each holdout counts a proof once if the dependency appears anywhere in its written demonstration, including unused steps. The first experiment counts either input role on any dependency path leading to the conclusion. [Recovery proposal](../../experiments/strategy-decomposition/chain-recovery/proposal.md) · [Counts for the seven predicates](../../experiments/strategy-decomposition/k12-factorization/method-counts.json)

## A compact vocabulary for ablations

Earlier analyses counted **779 observed two-layer signatures** and tested a compact encoding with **22 types** (15 line rules and seven composite blocks). Both reconstruct K12. The six-family decomposition above groups inferences by the work they do and preserves their internal dependencies, which lets the same holdout apply at any nesting depth. [Earlier definitions and reconstruction checks](two-layer-signatures.md)
