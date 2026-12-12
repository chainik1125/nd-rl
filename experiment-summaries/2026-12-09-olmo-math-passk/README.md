---
written_on: 2026-12-09
written_by: agent:claude
---

# Olmo on hard maths: RL makes solutions likelier per try; the one problem that looked newly solvable was a token-limit effect

**Question.** Dan's Olmo curve shows the one-try solve rate (pass@1) rising through RL while pass@8 stays
flat. Yue et al. (2025, "Does reinforcement learning really incentivize reasoning capacity in LLMs beyond the
base model?", arXiv 2504.13837) report that on maths RL raises pass@1 but not pass@256: the model before RL
can already reach every solution, and RL only makes them likelier. Does the Olmo RL run fit that, or did RL
unlock maths problems the pre-RL model cannot solve at all?

**What was run.** The pre-RL model (Olmo 3 32B Think before RL), the final RL model (Olmo 3.1 32B Think) and
five RL checkpoints in between answered 284 hard competition problems (HMMT 2025-26, BeyondAIME, SmallMath
level 5), sampled as in RL (temperature 1, at most 32,768 generated tokens).

1. A screen: 4 tries per problem for the pre-RL and the final model.
2. Nine curated problems, the ones RL helped most: 32 fresh tries at each of the 7 checkpoints, and up to 256
   for the pre-RL model.
3. The problems only one of the two models solved in the screen, retried by the other model.
4. Answers cut off at the token limit were continued to twice the limit: all of the screen's, and the
   pre-RL and final models' on the curated problems (their first 32 tries).

An automatic grader compares final answers. Blinded readers (three Claude readers per answer, majority vote)
then judged whether a correct answer was reached by sound reasoning.

![One line per pass@k (k = 1 to 256) against the RL checkpoint: the nine curated problems, and the two hardest problems before and after RL](figures/fig_passk_by_step.png)

*Figure 1. Share of problems solved within k tries (pass@k), one line per k, against the RL checkpoint
(Dan's layout, Yue et al.'s k values). Left: the nine curated problems, automatic grade. Right: the two
hardest, counting only solutions readers judged sound (pre-RL and final model only). Bands: 95 % intervals
for pass@1 and pass@8. Full caption:
[`figures/fig_passk_by_step.caption.txt`](figures/fig_passk_by_step.caption.txt). With k on the x-axis
instead: [`figures/fig_passk_yue.png`](figures/fig_passk_yue.png).*

**What we found.**

- **RL helps one try.** On the 284 problems pass@1 goes from 36.4 % to 44.1 %, a gain of 7.7 points
  [5.4, 10.2]. At twice the token limit the gain is 6.7 points [4.2, 9.2], so the limit explains about one
  point of it (Figure 2c).
- **The gain disappears with more tries.** On the nine curated problems the final model leads by 27 points
  at one try [12, 39] and 11 points at 8 tries [−3, 26]; by 32 tries the curves have met (pre-RL 98 %,
  final 100 %), and the pre-RL curve reaches 100 % by 128 tries. Along the RL run nothing moves in the
  first 500 steps; pass@1 climbs from step 750 on, and the lines for more tries rise less the higher they
  start (Figure 1, left).
- **No curated problem is out of the pre-RL model's reach.** It solves seven of the nine soundly within 32
  tries. On the two hardest it has a sound solution in 3.1 % [1.4, 6.1] and 0.8 % [0.1, 2.8] of 256 tries,
  against 34 % and 31 % of the final model's tries (Figure 2b). RL made these two 10 to 40 times likelier per
  try; it did not make them possible. As curves (Figure 1, right): the final model has about 95 % odds
  of a sound solution within 8 tries; the pre-RL model needs roughly 95 tries on one problem and several
  hundred on the other (87 % [21, 100] within 256). Here the pre-RL model catches up only near 128 to 256 tries, not 16 to 32.
- **"Only one model solved it" in a short screen is mostly luck, in both directions.** Readers rejected 7 of
  the 20 final-model screen solutions and 9 of the 15 pre-RL ones. Among problems whose screen solution was
  sound, the pre-RL model found two sound solutions within 64 tries on 7 of 13 "final-only" problems, and
  the final model did on 4 of 5 "pre-RL-only" problems (Figure 2d).
- **One problem looked unlocked, and it was the token limit.** On six problems the pre-RL model had no
  correct answer in 64 tries. The final model's own 32 fresh tries on them gave 8, 3, 1, 0, 0 and 0 correct
  answers, so only one gives enough to compare against (readers: 4 of its 32 tries sound). The pre-RL model
  got 256 tries on that one and never gave the right answer. Continued to twice the token limit, 2 of its
  256 tries are sound solutions (0.8 % [0.1, 2.8]); the final model has 5 of 32 at that limit.
- **The automatic grade flatters both models on proof-like problems.** On the two hardest curated problems
  readers accept 8 of 54 and 2 of 12 "correct" pre-RL answers, and 11 of 21 and 10 of 18 final-model ones.

**How it reads.** This run matches Yue et al.: on maths, RL raised the chance per try and left the set of
reachable problems where it was, as far as 256 tries can tell. Dan's curve (pass@1 up, pass@8 flat) is the
same pattern seen at small k. His AIME numbers agree: pass@1 68.6 % to 73.9 %, pass@8 85.8 % to 86.4 %.

**Main limits.**

- One RL run of one model. The nine curated problems were chosen for a large one-try gain, so part of the
  collapse at many tries is automatic (pass@32 cannot pass 100 %).
- 256 tries without a success bound a rate below about 1.4 % per try; they do not show a problem is
  impossible. The two hardest curated problems sat at 0.8 % and 3.1 %.
- In Figure 1 only two of the nine problems got 256 pre-RL tries; the other seven stopped at 32 or 64,
  after 4 correct answers readers had not rejected, and count as solved from then on. Each RL checkpoint
  got 32 tries and solved all nine within them, so its lines for 64 to 256 tries are 100 %.
- The readers are a model. Fresh readers gave the same verdict on 50 of 53 re-read answers.
- The curves for the five middle checkpoints use the automatic grade only.
- Readers doubt two benchmark answers (BeyondAIME 73 and 11). The data are unchanged.
- OMEGA, which Dan asked about, was not run: the budget went to the 256-try rounds and the reader checks.

![Four panels: curated problems by RL step, the two hardest problems, the 284-problem screen at two token limits, and the retry test](figures/fig_summary.png)

*Figure 2. Other views of the same run. Full caption:
[`figures/fig_summary.caption.txt`](figures/fig_summary.caption.txt).*

Cost: $339.32 (32 hours of a 2 × H200 pod). Working folder:
[`code/experiments/current/olmo_math_passk_20261208/`](../../code/experiments/current/olmo_math_passk_20261208/)
(plan, six amendments and five run notes in `PREREG.md`; tables and reader labels in `results/`). Data: `/scratch/cowifornia/nd-rl/olmo_elicit/math_passk/` on serrano. Branch
`leon/olmo-elicitation`.
