# edl_mock — results (2026-10-11, laptop CPU, $0)

Pre-registered in `proposal.md` (commit 1f2eb39). One seed, one stream ordering, one mask seed: **signs of
life, not a comparison**. Raw rows in `runs/*.jsonl`; streams and md5s in `data/manifest.json`.
Independent recount: see the note at the end.

## Setup recap

Streams of 128 verified proofs (plus 128 held-out) from Dan's seed-1 ladder: **new** = theorems the
seed-0 base did not solve in round 1 (32 samples), **ctrl** = theorems it did. All 512 proofs pass the
pinned ND verifier at build (2026-10-10); re-judged under the Lean scoring rule on 2026-10-13: Lean 4.35.0 accepts all
512, 0 disagreements (`experiments/finetuning/edl_trajectory/data/s0/lean_judge.json`, same files by md5). The EDL
numbers are losses, not verdicts, so nothing here is "ND-scored"; 0 renaming-class matches with the sealed 72, the test
prompt files or validation_36.
Algorithm A: from the starting weights, train on the first n examples (AdamW, batch 8 proofs, constant lr,
clip 1), code the next block on action tokens only. θ* = A on all 128; L_test on the held-out 128.
Full arm: all weights, lr 3e-4, 2 passes. m10k arm: 10,000 random weights, lr 3e-3, 8 passes.
≈ 258 scored action tokens per proof.

## Main table (bits per example unless noted; n 128 stream, 128 held-out; 1 seed)

| run | start held-out loss (nats/token) | block cost at prefix 0 / 8 / 16 / 32 / 64 | prequential | L_test | **EDL** | EDL ÷ (block0 − L_test) |
| --- | --- | --- | --- | --- | --- | --- |
| full base new | 0.0885 | 30.2 / 34.3 / 32.0 / 27.6 / 21.9 | 25.9 | 21.1 | **4.81** | 0.53 |
| full r2 new | 0.0561 | 24.6 / 22.6 / 27.7 / 19.6 / 18.7 | 20.6 | 18.9 | **1.73** | 0.30 |
| full r4 new | 0.0543 | 25.3 / 19.8 / 21.6 / 18.4 / 16.5 | 18.3 | 18.0 | **0.34** | 0.05 |
| full r8 new | 0.0548 | 26.5 / 19.3 / 22.6 / 17.1 / 16.0 | 18.0 | 17.8 | **0.15** | 0.02 |
| full base ctrl | 0.0525 | 15.4 / 10.7 / 13.2 / 17.6 / 13.1 | 14.2 | 13.8 | 0.44 | 0.27 |
| full r8 ctrl | 0.0546 | 15.7 / 9.0 / 12.4 / 15.3 / 13.6 | 13.7 | 12.2 | 1.50 | 0.43 |
| m10k base new | 0.0885 | 30.2 / 33.7 / 39.1 / 32.3 / 26.2 | 30.1 | 24.8 | 5.23 | 0.97 |
| m10k r8 new | 0.0548 | 26.5 / 20.4 / 24.2 / 19.2 / 16.4 | 19.0 | 18.3 | 0.65 | 0.08 |

Source: `runs/<run>.jsonl`, block and final rows. Block costs are means over 8, 8, 16, 32 and 64 examples
and swing by ≈ 5 bits between adjacent blocks, so EDL values below ≈ 1 bit are not distinguishable from
zero or from each other at one ordering.

## Reading against the proposal

1. **H-EDL, monotone fall with EI: observed.** EDL per example on the never-solved stream goes
   4.81 → 1.73 → 0.34 → 0.15 from base to r8. Expected ranges (3–6 for base, 1–3 for r8) were right for
   the base and too high for r8.
2. **Starting-loss confound: not what we see.** r2, r4 and r8 start at the same held-out loss
   (0.054–0.056 nats/token) yet their EDL spans a factor of ten, and the ratio EDL ÷ (block0 − L_test)
   falls from 0.53 to 0.02. EDL is reading something the n = 0 loss does not: how fast the checkpoint
   reaches its floor once shown examples, i.e. how elicitable the behaviour is.
3. **Control stream: half met.** Base 0.44 bits (≈ 0 as predicted). r8 1.50 bits is above the prediction;
   its blocks (9.0 to 15.3) show the same ±4 bit swing as everywhere else and its L_test (12.2) is the
   lowest in the table, which is what inflates the subtraction. Flagged, not explained; needs orderings.
4. **H-dim, 10k random weights: at threshold.** On the base, held-out loss falls 0.0885 → 0.0666 against
   0.0885 → 0.0567 for the full arm: 69 % of the full reduction (proposal threshold 70 %). On r8, 81 %.
   The m10k prequential cost is higher than the full arm's because 8 passes at lr 3e-3 climbs before it
   falls (block 16 at 39.1 bits), so this A is not yet tuned.

## Raw samples (per-proof cost at n = 0, stream new, base vs r8; scratch `per_proof.py`)

Mean 34.2 bits (base) and 19.7 (r8) per proof over the 128 (the block-0 figure above is 8 examples under
a different renaming draw). The distribution is heavy-tailed: the 13 dearest proofs carry 27 % of the
base's bits. The 10 cheapest (10.7–13.6 bits) are 8–10 line proofs, mostly `gen`-source conditionals;
the 10 dearest (66–149 bits) are 20–35 line textbook-shaped De Morgan and distribution proofs, where r8
is 2–6× cheaper. r8 is dearer than the base on 10 of 128 proofs (worst −28.6 bits); median saving 8.9
bits per proof. Nothing in the 20 looked like a scoring artefact.

## Conclusion

At this scale the Donoway measurement runs in minutes on a laptop and produces the predicted ordering
with a control near zero for the base. The decisive observation is point 2: equal starting loss, tenfold
different EDL. That is the behaviour the plan's M2 wanted and Leon's 3.2M result did not show. It is one
seed and one ordering. Next, per plan F2 but cheap: 3 stream orderings × 3 ladder seeds × rounds
1–8 on the full arm (≈ 72 runs × 13 min at 2 threads ≈ 4 h of laptop, or one A40-hour), GRPO rounds
alongside, and a tuned A for the m10k arm (lr sweep, early stopping) before any d₉₀ claim.

## Caveats and selection effects

- Stream "new" is defined by the base's own round-1 failure at k 32; proofs come from seed 1's ladder,
  which may have solved the same theorems r8 (seed 0) also solved, so r8's advantage includes having
  trained on other proofs of the same theorems. That is the intended elicitation reading, not a leak.
- Found proofs are the first the seed-1 ladder sampled, not the shortest; dearest proofs are the longest.
- A (2 passes full, 8 passes m10k) was chosen from today's step sweep on a different 128-proof draw of
  the same pool, i.e. tuned once on this problem family, not on these rows.
- Not re-judged: nothing here is a solve rate; no generation was run.

## Independent recount

Done 2026-10-11 by an independent agent (read-only, json + math only, scratch `rc.py`): the sum of block nats and
tokens, every per-block bits/example, and EDL bits/example recomputed from the raw rows match the files exactly in
all eight runs; blocks partition 0–128 contiguously; manifest counts as quoted above. Two reviewer notes answered:
the `textbook` source label is Dan's textbook-shaped generator, not the sealed 72 (the renaming-class audit ran
against the 72, both test prompt files and validation_36 and found 0 matches); and the full and m10k arms share
the same held-out file, their L_test differs because θ* differs.
