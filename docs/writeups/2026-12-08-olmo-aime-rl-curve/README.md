---
written_on: 2026-12-08
written_by: agent:claude
---

# AIME pass@1 and pass@8 along Olmo 3.1 Think 32B's RL run

## Summary

Dan asked how RL changed Olmo 3.1 Think 32B's AIME performance over the course of training, as a fully verifiable
counterpart to the IFBench curve of
[olmo-ifcurve](../../../experiment-summaries/2026-11-21-olmo-ifcurve-ifbench-pass1-0p29-to-0p68-sharpening-from-1100-no-abrupt-reach-switch-timing-no-order/README.md).
The four checkpoints already sampled by
[olmo-think32b](../../../experiment-summaries/2026-11-03-olmo-think32b-one-reach-candidate-dpo-credited-7-in-256-by-rl-verifier-states-answer-once-verdict-inconclusive/README.md)
answer it, so no new sampling was done:
- **pass@1** rises from 0.686 at the DPO start to 0.739 at step 750 and stays there at step 2,300. That is +5 points,
  small but real: the paired 95 % interval for step 2,300 minus DPO is [+1.7, +9.1] points.
- **pass@8** is flat: 0.858 → 0.864, paired difference +0.6 points [−4.0, +5.3].

So on AIME this RL run slightly sharpens what the DPO model already does, and does not widen what it solves within 8
tries.

![AIME pass@1 and pass@8 by RL step](aime_rl_curve.png)

## Evidence

**Models:**
- **The start:** `allenai/Olmo-3-32B-Think-DPO` `main`.
- **The RL checkpoints:** `allenai/Olmo-3.1-32B-Think` at `step_0100`, `step_0750` and `main` (= `step_2300`).

All are 32B, bf16. **Problems:** 59 AIME 2025–26 problems; one more was excluded for contamination, as in the run.
**Sampling:** temperature 1.0, top-p 1.0, at most 32,768 response tokens; 16 draws per problem at DPO and 8 at each RL
checkpoint. **Grade:** the headline is the strict final-answer grade, the last `\boxed{}` integer after `</think>`.
RL's own verifier is shown for comparison.

| grade | metric | DPO | step 100 | step 750 | step 2,300 | step 2,300 − DPO (paired) |
|---|---|---|---|---|---|---|
| final boxed answer | pass@1 | 0.686 [0.594, 0.769] | 0.686 [0.591, 0.773] | 0.739 [0.644, 0.826] | 0.739 [0.644, 0.826] | +0.053 [+0.017, +0.091] |
| final boxed answer | pass@8 | 0.858 [0.765, 0.940] | 0.864 [0.780, 0.949] | 0.864 [0.780, 0.949] | 0.864 [0.780, 0.949] | +0.006 [−0.040, +0.053] |
| RL's verifier | pass@1 | 0.716 [0.621, 0.802] | 0.706 [0.608, 0.792] | 0.748 [0.653, 0.833] | 0.746 [0.650, 0.833] | +0.030 [+0.000, +0.060] |
| RL's verifier | pass@8 | 0.858 [0.765, 0.940] | 0.864 [0.780, 0.949] | 0.881 [0.797, 0.949] | 0.864 [0.780, 0.949] | +0.006 [−0.041, +0.053] |

pass@k uses the unbiased estimator from each problem's fixed-phase draws. Brackets are 95 % intervals from 10,000
problem-bootstrap resamples (seed 0); the last column resamples problems with the two checkpoints paired.

**Source and reproduction:**
- [`results.csv`](results.csv) is a byte copy of the fork's
  [`olmo32/results.csv`](https://github.com/dan-pandori/nd-takehome/blob/88525f75/olmo32/results.csv) at `88525f75`
  (sha256 `5fd8ad8c…7159`), which the run's review re-derived from the stored samples.
- [`build.py`](build.py) recomputes the table and, with `--write`, redraws the figure.
- Every pass@1 and pass@8 value matches the reviewed summary's table. The intervals agree to within resampling noise
  (±0.002).

**For contrast,** on the same checkpoints
([olmo-ifomega](../../../experiment-summaries/2026-11-04-olmo-ifomega-reach-on-ifbench-49-strict-43-hand-and-ifeval-6-omega-test-out-inconclusive/README.md)):
- **IFBench** strict pass@1 goes 0.290 → 0.683, and pass@8 0.461 → 0.885.
- **OMEGA `test_out`** pass@1 goes 0.274 → 0.624, and pass@8 0.521 → 0.730.

Both moved far more than AIME. Both are also much closer to what RL trained on.

**Limitations:**
- **Few problems:** with 59 problems, each checkpoint's interval is about ±0.09 wide. Only the paired comparison
  resolves the pass@1 gain.
- **Four checkpoints:** the lines join them straight, so the shape between them is not measured.
- **Different draw counts:** at the RL checkpoints, pass@8 is simply "solved at least once in 8 draws"; DPO's comes
  from 16 draws.
- **The token cap:** about 13 % of samples in the run's throughput sample hit the 32,768-token cap, so the cap may hold
  pass@1 down for long solutions.

## Next steps

None planned. The intermediate checkpoints were Proposal 46's optional arm F
([proposal](../../proposals/2026-11-20-olmo-rl-curve.md)). It never ran, and at the 2026-12-08 estimate it would cost
about $45–65.
