---
written_on: 2026-11-26
written_by: agent:codex
---

# Earlier two-layer signature inventory

For the complete strategy-level proposal, see [the six recursive proof methods](decomposition.md). This note documents the earlier local-block alternatives.

**Object.** A written propositional natural-deduction certificate in the repository's syntax, including line names, order, box depths and ordered citations. Given any such proof, the following convention assigns every line to exactly one generator occurrence. Different proofs of the same theorem may have different decompositions. The training corpus provides a check on the implementation. Completeness follows from the construction below.

## A generator is a small inference tree with open inputs

Write a signature as a root inference followed by one slot per citation. An underscore reads an existing line. A rule in a slot constructs that intermediate result and feeds it directly to the root. Each slot retains its role, so function and argument, left and right projections, and the two case branches stay distinguishable. For instance, with premises f : A → B, g : B → C, and x : A, the generator `IMPE(_,IMPE)` builds g(f(x)). Its instance takes g as the external function and (f,x) as the inputs to its inner application.

| Signature | What one occurrence constructs |
| --- | --- |
| `IMPE(_,IMPE)` | A forward chain, g(f(x)) |
| `IMPE(IMPE,_)` | A curried application, (f(x))(y) |
| `IMPE(IMPE,IMPE)` | An application in which both the function and the argument were just derived |
| `ORE(_,_,IMPE,_,IMPE)` | A case split with one application producing each branch result |
| `DN(NEGI)` | Discharge a contradiction to get a double negation, then eliminate it |

The full inventory is defined by the following finite schema. Every logical input slot can be an external citation or a private child headed by any of the twelve logical rules, subject to the usual formula, scope and citation requirements. A box-start slot always points to its explicit assumption. `PR`, `AS` and `R` are separate structural generators. This choice preserves premise declarations, local bindings and explicit sharing in the written trace.

| Root(s) | Slots in certificate order |
| --- | --- |
| PR, AS | None |
| R | One external citation |
| ANDE1, ANDE2, ORI1, ORI2, BOTE, DN | One logical input |
| ANDI, IMPE, NEGE | Two logical inputs |
| IMPI, NEGI | Box start, box result |
| ORE | Disjunction, left box start, left result, right box start, right result |

This gives at most 2,811 signatures before type and scope restrictions: three structural, six unary roots with 13 choices each, three binary roots with 13² choices each, two discharge roots with 13 choices each and one case root with 13³ choices. The schema includes singleton occurrences for proofs such as a single application to premises. There is no catch-all for an unclassified derivation.

## The convention that forces unique boundaries

1. Count citation **occurrences** in the entire proof. A line cited twice by the same inference has two uses.
2. Draw an edge from a producer to its consumer only when both are logical inference lines and that producer has exactly one use. Keep the citation slot on the edge. Shared results, assumption declarations and reiterations act as boundaries.
3. Each component of these edges is a tree directed toward its output. At every even distance from that output, group the inference with **all** its immediate eligible children. Continue at its grandchildren. Include unused outputs as roots too.

**Why it works.** Citations point to earlier lines, so the graph is acyclic. Each producer has at most one eligible consumer, so each line has a unique path to a component output and hence a unique distance. An even-distance line owns one block. An odd-distance line belongs to its unique parent's block. This proves coverage and disjointness for arbitrary proof length and nesting. Ordered slots force a single generator signature for each block. For a chain of three applications, for example, the final two applications group together and the first remains outside. Pairing from the conclusions is a design choice fixed for this decomposition.

**Inverse.** A generator specifies the rules and all internal wiring. Its operands supply formulas, external line references and the original position, name and box depth of each line. Expand the children and root, then restore written order by position. This recovers the parsed certificate exactly, including interleaved independent steps, reused lemmas, and assumption discharge. The input operands contain no copy of the omitted rule names. In a synthesis pipeline, only canonical assemblies count as encodings: factor the emitted certificate to obtain its labels. Typing obligations and proof acceptance still belong to Lean.

## What to withhold

To omit a generator, remove supervised proofs whose canonical factorization contains that exact signature. A model recovers the generator on a fresh problem when a Lean-accepted proof uses such a block on the conclusion's dependency path. Factor the whole written proof first, then check which blocks contribute to the conclusion, so pruning cannot change the boundaries before scoring.

A stronger intervention removes the same local computation even when embedded in another block or crossing a block boundary. For example, the generator with two derived application inputs still demonstrates how to use an application as the argument. Canonical-generator exposure and exposure to the underlying operation are distinct quantities. Report both before interpreting a holdout. The [current experiment](../../experiments/strategy-decomposition/chain-recovery/proposal.md) withholds all Apply → Apply dependencies throughout a proof, in either input slot.

## K12 implementation check

On the entire K12 training file, factorization followed by expansion reproduced all **155,000 parsed certificates** (1,084,995 lines). There were 779 distinct signatures among 877,929 block occurrences. 128,120 proofs contained a block with multiple inferences. The exact forward-chain signature appeared in 315 proofs, curried application in 206 and the case split illustrated above in 1,048. These are deterministic corpus counts from one fixed file. This check measures structural coverage and reconstruction. [Counts by signature](../../experiments/strategy-decomposition/k12-factorization/counts.json)

The compressed input SHA-256 was `19f2812a1d5b9dfa7bf4921e02445a7d41bb77d2b9423c09451c9b7a449bcf37`. The [factorizer](../../code/strategy-decomposition/factor.py) streams the file and checks each expansion against the pinned parser's original list of lines.

```sh
code/.venv/bin/python code/strategy-decomposition/factor.py data/pretrain_data/dan/train_k12.jsonl.gz
```

## A compact vocabulary for ablations

The inventory distinguishes the inference ending each branch of a case split. That decision alone yields 466 distinct multi-step case-split signatures on K12. Across all roots, 369 of the 779 signatures occur ten times or fewer, contributing 1,224 of 877,929 block occurrences. The 779 counts distinct syntactic shapes under this convention. It gives no lower bound on how many strategies a prover must learn. [Occurrence counts](../../experiments/strategy-decomposition/k12-factorization/counts.json)

One smaller choice is to keep the seven [exact multi-step candidates](decomposition.md#candidate-strategy-holdouts-in-k12) as named generators and allow all 15 individual line rules (12 logical, three structural). First compute the canonical partition. Retain each block whose signature is on the list and expand each remaining block into its individual lines, preserving citations and scope. Each line still has one owner and the proof remains reconstructible. This gives a complete vocabulary of 22 types by design, with seven composite interventions chosen for interpretation. The broader exposure scan is still needed before a holdout: a computation can occur among the individual lines or inside another named generator.

All 155,000 written K12 proofs (1,084,995 lines) round-tripped exactly using the 22 types. 25,961 proofs (16.75%) contain at least one of the seven canonical composite blocks. The remaining 129,039 (83.25%) decompose entirely into individual steps. The broader exposure scan in the candidate table also counts strategies across block boundaries. Reproduce the compact audit by adding `--compact` to the factorizer command above. [Compact audit counts](../../experiments/strategy-decomposition/k12-factorization/compact-counts.json)
