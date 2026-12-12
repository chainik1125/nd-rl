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

**What Figure 1 shows.** The gap between two lines is what the extra tries buy. On the nine curated
problems (automatic grade, brackets are 95 % intervals):

| tries k | pre-RL | final | gain in points | pre-RL tries that match the final model's k tries |
|---|---|---|---|---|
| 1 | 30 % | 57 % | +27 [12, 39] | 2.8 |
| 2 | 48 % | 79 % | +31 [12, 49] | 6.7 |
| 4 | 67 % | 91 % | +24 [5, 45] | 13 |
| 8 | 82 % | 95 % | +13 [−2, 31] | 21 |
| 16 | 93 % | 99 % | +6 [−2, 17] | 42 |
| 32 | 98 % | 100 % | +2 [0, 7] | |

- **The lines collapse from the bottom up.** RL adds 24 to 31 points at 1 to 4 tries, 13 at 8, 6 at 16 and
  2 at 32. From 64 tries on there is nothing to add: the pre-RL model is already at 100 %. The comparison
  fixed in advance (each model's first 32 tries) gives the same picture: +27 [12, 39] at one try,
  +11 [−3, 26] at 8, +2 at 16, 0 at 32.
- **RL is worth about three times as many tries.** k tries of the final model solve as much as about 3k
  tries of the pre-RL model, at every k from 1 to 16 (last column: 2.6 to 3.3 times; with nine problems the
  interval at one try is 1.5 to 5.4 times). So the gain at k tries is about what the pre-RL line itself
  gains between k and 3k tries: large while that line is still climbing, nothing once it is flat.
- **The gain arrives late in the run.** One try of a checkpoint is worth 0.8 and 0.9 pre-RL tries at steps
  100 and 500 (no change), 1.4 at step 750, 1.6 at 1,100, 2.3 [1.7, 3.3] at 1,600 and 2.8 at 2,300. The dip
  of the 4- to 16-try lines at step 1,100 is within the noise of nine problems.
- **On the two hardest problems the lines only meet near 256 tries** (Figure 1, right; sound solutions
  only). The pre-RL model has a sound solution in 3.1 % [1.4, 6.1] and 0.8 % [0.1, 2.8] of its 256 tries,
  the final model in 34 % and 31 % of its 32 (Figure 2b): 10 to 40 times likelier per try. The final model
  has about 95 % odds of a sound solution within 8 tries; the pre-RL model needs roughly 95 tries on one
  problem and several hundred on the other (87 % [21, 100] within 256).
- **All 284 problems, where nothing was selected, show the same thing more weakly.** The final model leads
  by 7.7 points at one try [5.4, 10.2] and 5.3 at four [0.7, 9.9]; one of its tries is worth 1.8 pre-RL
  tries [1.5, 2.3]. Where the pre-RL model is already strong the lead is gone by four tries (BeyondAIME:
  +7.4 [3.1, 12.0] at one try, +1.0 [−5.1, 7.1] at four; HMMT: +5.6 [1.9, 9.7], then +2.2 [−5.4, 9.7]). On
  the hardest set, SmallMath level 5 (pre-RL 17 % in one try), it has not begun to shrink: +10.2
  [5.9, 14.5], then +12.9 [3.2, 22.6].

**Other findings.**

- **The token limit explains about one point.** At twice the limit the one-try gain on the 284 problems is
  6.7 points [4.2, 9.2], against 7.7 (Figure 2c).
- **No curated problem is out of the pre-RL model's reach.** It solves seven of the nine soundly within 32
  tries and the other two within 256. RL made them likelier; it did not make them possible.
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

**How it reads against Yue et al., Dan's curve and ProRL.**

- **Yue et al.** find that RL raises pass@1 while pass@256 stays flat or falls: the base model already
  reaches what the RL model solves. On maths the Olmo run shows the first part: a higher chance per try, and
  no problem found that the pre-RL model cannot solve within 256 tries. It does not show the pre-RL model
  overtaking at many tries. This run could hardly have shown it on the curated problems (both models are at
  100 %), and the final model re-solved 4 of the 5 problems that only the pre-RL model had solved soundly
  in the screen.
- **Dan's AIME curve** (pass@1 68.6 % to 73.9 %, pass@8 85.8 % to 86.4 %) does not disagree with Yue et al.;
  it is the same collapse seen at small k. Recomputed from his per-problem table, RL adds 5.3, 2.9, 2.1 and
  0.6 points at 1, 2, 4 and 8 tries, and the pre-RL model is already flat there (85.8 % at 8 tries, 86.4 %
  at 16), so a gain worth two or three times the tries has nothing to add at 8. Yue et al.'s claim is about
  128 tries and more, which 8 tries cannot test either way.
- **ProRL** (Liu et al., 2025, "ProRL: Prolonged reinforcement learning expands reasoning boundaries in
  large language models", arXiv 2505.24864) reports that long RL solves tasks its base model never solves,
  with the largest gains where the base is weakest and "minimal or even negative gains" where the base
  already solves most tasks within 128 tries. The maths problems we took to many tries are the second case
  for Olmo, so this run fits ProRL as well as Yue et al. The first case for Olmo is instruction following:
  in Dan's IFBench run (`olmo-ifomega`, branch `dan`) the final model succeeds on 49 of 218 prompts where
  the pre-RL model has no checker success in 256 samples, with about a third of those successes read as
  gamed. This is our reading of the two papers, not a test of ProRL.

**Main limits.**

- One RL run of one model. The nine curated problems were chosen for a large one-try gain, so part of the
  collapse at many tries is automatic (pass@32 cannot pass 100 %) and their "three times" is on the high
  side; the unselected figure is 1.8.
- The "times as many tries" figures were computed after the run and are not part of the plan fixed in
  advance. The screen has 4 tries per problem, so where the lines meet on SmallMath level 5 is not measured.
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
(plan, six amendments and six run notes in `PREREG.md`; tables and reader labels in `results/`; the table
and the "times as many tries" figures come from `tries_equivalent.py`). Data:
`/scratch/cowifornia/nd-rl/olmo_elicit/math_passk/` on serrano. Branch `leon/olmo-elicitation`.
