---
written_on: 2026-12-08
written_by: agent:claude
---

# What did RL add to Olmo 3.1 Think 32B on maths? Readings fixed in advance

Written 2026-12-08, before any pod exists and before any sampling for this experiment. Revised the
same day after an independent audit of the plan and the code, still before any sampling (listed
under "Changes made before any sampling"). Amended once, during stage A and before any selection
(Amendment 1, at the end); sentences it changed are marked **[A1]**. Code: branch
`leon/olmo-elicitation` (base commit `b3ca878`), folder
`code/experiments/current/olmo_math_passk_20261208/`. Amendments go at the end, each dated and
written before the data it changes.

## Question

Ai2 trained Olmo 3.1 Think 32B with a reinforcement-learning (RL) stage after its supervised and
preference training. On maths problems with checkable answers, did RL let the model solve problems
it could not solve before, or did it make rare correct answers common? Yue et al. (arXiv
2504.13837) argue the second: RL raises the chance of a correct answer in one try (pass@1) but adds
little to what the model can reach in many tries. A colleague's instruction-following curve for
this model showed pass@1 and pass@8 rising together. We want the same picture on verifiable maths:
pass@k along the RL run on a small set of problems that RL improves a lot, and a direct test of
whether the pre-RL model could already reach those problems, with up to 256 tries as Yue et al.
use. **[A1]**

## Models and checkpoints

- **Pre-RL model**: `allenai/Olmo-3-32B-Think-DPO`, the model RL started from (step 0).
- **RL checkpoints**: the `step_N` revisions of `allenai/Olmo-3.1-32B-Think`. The final model is
  step 2,300. The curves use steps 100, 500, 750, 1,100, 1,600 and 2,300.

## Problems

284 competition problems with exact answers (`problems/problems.jsonl`; details, file hashes and
every exclusion in `problems/README.md`): HMMT 93, BeyondAIME 98, SmallMath level 5 93; 242 with
integer answers and 42 with other exact answers.

| source | problems | integer answers | other exact answers |
|---|---|---|---|
| HMMT February 2025 (MathArena) | 30 | 14 | 16 |
| HMMT November 2025 (MathArena) | 30 | 21 | 9 |
| HMMT February 2026 (MathArena) | 33 | 16 | 17 |
| BeyondAIME (ByteDance Seed) | 98 | 98 | 0 |
| SmallMath level 5 (MathArena) | 93 | 93 | 0 |
| all | 284 | 242 | 42 |

**Exclusions.** BeyondAIME rows 30 and 80, which an 8-word overlap scan found in the RL training
prompts (row 80 word for word with the same answer; row 30 the same problem with another answer).
Seven SmallMath level-5 problems taken from HMMT February 2026 (one is the same problem as
`hmmt_feb_2026_09`); none of level 5 comes from AIME 2026. No duplicates remain across sources.

**Why these sets.** They are recent, hard and have one exact answer each, so a grader can check
them without reading the work. HMMT gives hard problems with varied answer forms (fractions,
radicals, π, a pair of roots); BeyondAIME gives hard problems rewritten to differ from public ones;
SmallMath level 5 gives 2026 problems from many competitions at a middle-to-hard level, where a
model that sometimes succeeds is likely.

**Known weaknesses.**

- *Token cap and unfinished answers.* Each response is cut at 32,768 tokens, the RL run's own
  limit. The audit found that the pre-RL model's failures on high-gain problems are mostly
  unfinished answers: cut at the cap, or a "premature stop", where the model ends its response
  mid-sentence without stating an answer (43 of 960 pre-RL draws against 1 of 480 for the final
  model in the audit's sample). See "Unfinished draws" below.
- *Guessable answers.* 84 of the 242 integer answers are below 100 in absolute value (12 below
  10). Two answers repeat a number printed in the problem: `beyondaime_027` (128) and
  `beyondaime_063` (4050). A model can land on such an answer without solving the problem; reading
  R4 checks the successes that matter.
- *Possible exposure.* HMMT February 2025 was public during the window in which the model's
  mid-training data was crawled, so those 30 problems may have been seen in training.
- *Small published gains.* Ai2 reports modest maths gains from RL for this model (AIME 2025 70.7
  to 78.1, OMEGA 45.2 to 53.4), so few problems may show a large gain; the selection rule has a
  lower fallback bar for that case.
- *Answer format.* The primary grade only reads an answer stated after the thinking, in a box or
  on an "Answer:" line. RL rewarded boxed answers, so the final model may follow that format more
  often than the pre-RL model. We report where each model's answers were found and repeat the
  curves on the RL grade.
- *Small curated set.* **[A1]** With at most 12 curated problems, the mean pass@k at large k moves
  in steps of about 8 points per problem, so the per-problem solve rates (below) are the stable
  summary.

## Sampling

All draws use the colleague's sampler (`olmo32/sample.py`, nd-takehome commit 8e744a89) with Ai2's
RL settings: the `olmo_thinker` chat template with the bare problem as the user turn and the
assistant turn opened with `<think>`; temperature 1.0; top-p 1.0; at most 32,768 new tokens; no
stop strings (stop at end of text only); bf16 weights; vLLM. Each job has its own seed, recorded in
the job log. A response is the thinking, `</think>`, then the stated answer. (Optional stage F
alone uses temperature 0.6 and top-p 0.95; the pinned sampler fixes 1.0 and 1.0, so that stage
needs the job to set them.)

## Grades

Each response gets two grades (`grade_math.py`):

- **Primary: the stated final answer.** Take the text after the last `</think>` (no `</think>`:
  not credited). In it, the last `\boxed{...}`, else the last line with an explicit "Answer:" or
  "final answer is" followed by a value (later such lines without a value are ignored); nothing
  else is read. Integer answers are compared exactly as whole numbers (also accepting an
  expression that equals the integer exactly, such as 140/2, digits grouped by commas or spaces,
  a trailing `\pmod{1000}`, and a trailing one-letter unit). Other answers are compared by exact
  symbolic equivalence (sympy): decimals and repeating decimals become exact fractions, a pair of
  values is matched in either order (also in set braces or separated by `\quad`), and the degree
  sign is optional. Several values, or several assignments such as `x = 102, y = 103`, against a
  single-value reference are wrong. Where sympy cannot decide, a 100-digit numerical check must
  agree to 1e-50; two different rationals are never credited, however close. A parse failure or
  time-out counts as not credited and is recorded.
- **Sensitivity: the RL reward.** Ai2's maths verifier as their RL run applied it, on the whole
  response including the thinking (the colleague's `grade_rl`, pinned by file hash). It credits an
  answer that appears only in the thinking.

The primary grade is used for every selection step and every reading; the RL grade is reported
beside it.

**Validation.** Every reference answer grades as correct against itself under both grades
(self-test, 0 failures of 284). An independent auditor ran the primary grade on 1,440 real AIME
responses from the colleague's earlier run of these models: 0 disagreements with his grades and
0 false positives. Known false negatives, left as they are because accepting them could credit
wrong answers: an answer stated only inside the thinking; an answer stated without a box and
without an answer phrase; a value split over several boxes when the reference is one value; a
unit with an exponent after a one-letter unit (`5\text{ m}^2`); a repeating decimal written with
dots rather than `\overline`.

## Unfinished draws

Every graded draw records `cut` (stopped at the 32,768-token cap) and `truncated`: cut, or
finished without a stated answer that the primary grade could extract (a missing `</think>`
included). For each model we report the shares of draws cut at the cap, stopped prematurely
(finished, no stated answer) and finished with a stated answer.

A curated problem is **finishing-limited** if at least 16 of the pre-RL model's 32 stage-C draws
are truncated. **[A1]** Every R3 and R4 count is reported for all curated problems and split by
finishing-limited or not. On a finishing-limited problem, an RL gain means "RL taught the model to
finish within the limit". That is a different thing from solving a problem it could not solve.

## Stages

Draws in each stage are fresh: no stage reuses another's draws. A draw's stage is read from its
job name, `<stage>[p<part>]_<checkpoint>` as the pod scripts write it (`A`, `B`, `C`, `D<round>`,
`E`, `F`; smoke tests `T<n>` are never analysed); the analysis refuses a file passed as the wrong
stage. A stage or round run in parts (`D3p1`, `D3p2`) must hold parts 1, 2, ... on disjoint
problems; a missing part is an error. **[A1]**

- **Stage A (screen).** All 284 problems, 4 draws each from the pre-RL and the final model (2,272
  draws).
- **Candidates.** The 60 problems with the largest (final-model successes minus pre-RL successes)
  out of 4, requiring a difference of at least 2. Ties: the lower share of the pre-RL model's draws
  that are truncated first, then a random order with seed 20261208 (`select_curated.py --step
  candidates`).
- **Stage B (confirm).** 8 more draws per model on the 60 candidates (960 draws), 12 per model
  with stage A.
- **Curated set.** Up to 12 candidates whose final-model success rate minus pre-RL rate over the
  12 draws is at least 0.40, largest first, same tie-breaks. If fewer than 8 qualify, the bar
  drops to 0.30 and the results say so (`select_curated.py --step curated`). **[A1]**
- **Stage C (curves).** Exactly 32 fresh draws per curated problem at each of the 7 checkpoints
  (pre-RL, 100, 500, 750, 1,100, 1,600, 2,300): at most 2,688 draws. **[A1]**
- **Stage D (pre-RL reach).** Pre-RL model only. **[A1]** Its successes are read (R4) in draw
  order until two are sound.
  - A curated problem enters stage D if the pre-RL model has fewer than 4 primary-grade successes
    in its 32 stage-C draws, and later if readers reject enough of its successes that fewer than
    4 unrejected remain while fewer than 2 are sound.
  - Draws come in rounds D1 to D7 of 32 (at most 224 more, 256 fresh draws in all with stage C).
    A problem stops after the round in which its fresh successes, not counting any the readers
    rejected, reach 4, so that rejections do not leave it short. Two sound successes decide
    "reached" but do not stop drawing, so every problem that stops before 256 draws has at least
    4 primary-grade successes (the pre-RL curve below relies on this).
  - After the read, any problem with fewer than 2 sound successes and fewer than 256 fresh draws
    gets more rounds before it is classified. No problem is classified "not reached" with fewer
    than 256 fresh draws, except under the budget rule below. At most 2,688 draws.
  - **Budget rule.** The controller starts no new stage-D round once the money spent reaches
    $285. A problem cut short by this is reported as "not reached in N draws" with its own N and
    its own Clopper-Pearson bound, and is counted apart in R3: it is not "not reached in 256".
  - `analyze.py stage-d --next` writes each round's list from the draws so far and the reader
    labels, and lists the successes to read next; `--budget-stop` applies the budget rule.
- **Optional stage E (unselected curve).** 40 of the 284 problems drawn at random with seed
  20261208, split across sources in proportion (`problems/unselected40.pids`: HMMT February 2025
  4, November 2025 4, February 2026 5, BeyondAIME 14, SmallMath 13), 8 fresh draws at each of the
  7 checkpoints (2,240 draws). Run only if stage A's overall paired pass@1 gain is at least 5
  points.
- **Optional stage F (evaluation settings).** The curated set at Ai2's evaluation settings
  (temperature 0.6, top-p 0.95) for the pre-RL and the final model, 16 draws each (at most 384
  draws), to see how much of the gain is specific to sampling at temperature 1.0 (premature stops
  are a sampling accident that a lower temperature may remove). Descriptive only. **[A1]**
- **Order and money.** E comes before F. Each optional stage runs only if the projected total
  spend including it stays at or below $280.

## Fixed analysis

`analyze.py`; pass@k is the unbiased estimate from n draws with c successes,
1 - C(n-c, k) / C(n, k), per problem, averaged over problems; it is never computed for k above n
except under the stated convention for the pre-RL curve to k = 256. Intervals are 95 % percentile
intervals from 10,000 bootstrap resamples of problems (seed 20261208). Missing problems, wrong
draw counts, unparsable lines and files of the wrong stage stop the analysis with an error. Grader
time-outs and worker deaths are counted per model, and a difference of more than 1 point between
two models' rates prints a warning.

- **Benchmark level (stage A only).** pass@1 and pass@4 of the pre-RL and the final model per
  source and overall, from exactly 4 + 4 draws on every problem; the paired difference (final
  minus pre-RL) with its interval; how each model's draws ended; mean tokens. A pooled stage A + B
  line may be shown only as a secondary line labelled as biased by design: stage B adds draws only
  to stage-A winners, which pulls a pooled estimate down (about 2 points in the audit's
  simulation).
- **Curated set (stage C).** **[A1]** pass@1, 2, 4, 8, 16 and 32 at each checkpoint with
  intervals; the equal-k difference, final minus pre-RL, at each k up to 32 with paired
  intervals; the gap pass@32 minus pass@1 at each checkpoint, described only; how the draws ended
  and mean tokens per checkpoint. Repeated on the RL grade, on the integer-answer problems, and
  split by finishing-limited.
- **Stage D.** Per curated problem: fresh draws, successes, successes read sound or rejected,
  position of the first success and of the second sound one, share truncated and share cut.
- **Pre-RL curve to k = 256 and per-problem rates (descriptive).** **[A1]** pass@k of the pre-RL
  model for k = 1, 2, 4, ..., 256 from all its fresh draws. Each problem uses the unbiased
  estimator up to its own number of fresh draws n; for k above n, a problem that stopped drawing
  after reaching 4 successes (in stage C or D) counts as solved, and a problem that ran all 256
  draws never needs this. At the observed rate 4/n, counting a stopped problem as solved overstates
  its pass@k by (1 - 4/n)^k, at most 1.7 points for any k (n = 224, k = 225) and 1.0 point at the
  largest plotted k = 256; it stays below e^-4 = 1.8 points for any n. The curve averages over
  problems, so its bias is no larger; the analysis prints the bias at each k. A problem cut short
  by the budget or still drawing ends the curve at its n. Beside it, each curated problem's solve
  rate per draw, pre-RL over all its fresh draws and final over its 32 stage-C draws, each with an
  exact 95 % interval, sorted by the pre-RL rate. Neither is a decision rule.
- **Figure** (`fig_passk.py`, caption in `<out>.caption.txt`): (a) pass@k against RL step to
  k = 32; (b) the equal-k gain; (c) pass@k against k on a log axis, the pre-RL model to 256 and
  every checkpoint to 32; (d) the per-problem solve rates. **[A1]**
- **Stage E.** pass@1, 2, 4 and 8 per checkpoint (exactly 8 draws), the gap pass@8 minus pass@1
  per checkpoint and its paired change from pre-RL to final.
- **Stage F.** pass@k at both settings for the pre-RL and the final model, the equal-k gain at
  each, and how draws ended.

## Readings fixed in advance

- **R1 (benchmark level).** "RL improves this set" if the paired pass@1 difference, final minus
  pre-RL, over the 284 problems in stage A has a 95 % interval above 0. The size is reported either
  way.
- **R2 (described, no verdict).** On a set chosen for a large pass@1 gain, the gap pass@32 minus
  pass@1 must shrink almost whatever RL did, because pass@32 cannot pass 100 % (the audit's
  simulation, at k = 16: it shrank in 97.7 % of runs). So we draw no conclusion from the gap and
  report the pass@k curves, the equal-k gains, the gap and the per-problem solve rates as
  described quantities only. **[A1]**
- **R3 (the Yue test).** **[A1]** A curated problem is **reached** if the pre-RL model has at
  least 2 successes judged sound (R4) among its fresh draws (32 in stage C plus up to 224 in stage
  D), and **not reached in 256** if all 256 fresh draws are used without that. Let Nc be the
  curated problems on which the final model succeeds in at least 8 of its 32 stage-C draws, and U
  those among them that are not reached in 256.
  - Verdict, from the problems in Nc whose status is decided (problems cut short by the budget
    are left out of both U and Nc and listed apart): "no reach found at 256 draws, as Yue et al.
    report for maths" if U/Nc is at most 10 %; "reach on a substantial share" if U/Nc is at least
    25 %; "mixed" in between. With fewer than 8 such problems there is no verdict, only counts.
  - Always reported: U split by finishing-limited or not; U as a share of all 284 screened
    problems; the share U/Nc would have if every problem cut short by the budget were not
    reached; each cut-short problem with its N and bound; the final model's pass@1 on reached and
    not-reached problems; and the 95 % upper bound (exact two-sided Clopper-Pearson) on the
    pre-RL per-draw success rate implied by 0 or 1 successes in 256 draws (1.4 % and 2.2 %).
  - "Not reached in 256" means not reached in 256 draws at this token cap. It does not mean the
    pre-RL model cannot solve the problem.
- **R4 (guessing and the cap).** Blinded readers read the pre-RL successes that decide R3. Each
  item shows the problem, the reference answer and the full response, without the model, the
  checkpoint or the problem's R3 group, mixed with final-model successes on the same problems as
  decoys so the source cannot be inferred. Labels: *sound*, *right answer through a flawed step*,
  or *guess*. Three readers per item; the majority label stands, and without a majority the item
  counts as *flawed*. Successes are read in draw order, problem by problem, until 2 are sound or
  none are left. We also report the share of the pre-RL model's draws that are truncated (and,
  separately, cut at the cap) on the not-reached problems.
- **Stage E reading (if run).** The gap pass@8 minus pass@1 "narrows" if its paired change from
  pre-RL to final has a 95 % interval below 0, "widens" if above 0, otherwise "no detectable
  change". With 40 problems this test has low power.

## Limits

- One RL run of one model: the result describes this run, not RL in general.
- The curated set is small (at most 12 problems **[A1]**) and chosen for a large gain, so it is
  not representative of maths in general. The draws that chose it (stages A and B) are not reused
  in the curves (stage C) or in stage D, so the choice does not inflate the curves through chance
  highs.
- "Not reached in 256" is bounded by the draws and by the 32,768-token cap; on finishing-limited
  problems it is mostly a statement about finishing. **[A1]**
- Both grades can miss a correct answer stated in an unusual form (the known false negatives
  above).

## Budget

**[A1]** About $220 to $290 of Runpod time in total on H200 GPUs at $5.29 per GPU-hour. No new
stage-D round starts once the money spent reaches $285 (the budget rule above). Optional stages E
and F only while the projected total stays at or below $280. Stop and ask before spending more
than $300.

## Changes made before any sampling (2026-12-08, after the audit)

- Unfinished draws: the `truncated` flag, ending shares per model, finishing-limited problems, and
  every R3/R4 count split by it; truncated share replaces cut share in tie-breaks and shares.
- R1 on stage A only; stage A + B only as a secondary line labelled biased.
- R2 descriptive, without a verdict; equal-k gains added; the figure shows them instead of the gap.
- R3 decision rule (Nc, U, thresholds, Clopper-Pearson bounds); "reached" counts sound successes.
- Stage D stops at 4 fresh successes not rejected by readers; reading before classification;
  128 fresh draws before "not reached" (256 since Amendment 1).
- Stage guards from job names; exactly 16 stage-C draws per problem and checkpoint (32 since
  Amendment 1); errors instead of silent drops; grader failures counted per model.
- Grader edge cases (grouped digits for any single-value reference, `\pmod`, one-letter units,
  repeating decimals, multi-assignments rejected, last answer line with a value, set braces and
  `\quad` pairs).
- Optional stages E and F with their rules.
- The guessable problems and the grader's validation recorded.

## Amendments

### Amendment 1 (2026-12-08, fixed at about 4:20 pm PT = 00:20Z on 9 December)

Made before stage A finished and before any selection. At 00:18Z stage A stood at 572 of 1,136
pre-RL draws and 649 of 1,136 final-model draws; nothing had been fetched by the controller,
graded for selection or selected. The controller applies the selection rules mechanically.

**What was known when it was made (disclosure).**

- At about 4:05 pm PT (00:05Z) the main session copied the partial stage-A outputs and graded
  them as an interim look. Only HMMT was complete (93 problems, 4 draws each for both models). On
  the primary grade the pre-RL model scored 48.1 % and the final model 53.8 %. Of the pre-RL
  draws, 22 % were cut at the cap and 5 % stopped mid-sentence, against 10 % and 0 % for the
  final model. 6 problems gained 2 or more of 4 draws and 2 lost as much. These numbers were
  reported to Leon before he asked for the change.
- A colleague's AIME write-up of the same day was known: four checkpoints, 59 problems, pass@1
  68.6 % to 73.9 % and pass@8 85.8 % to 86.4 % from the pre-RL to the final model.
- At about 4:15 pm PT (00:15Z) Leon asked for a smaller set and up to 256 draws; a few minutes
  later he asked to make the curves less noisy first. This amendment answers both.

**Changes.**

1. Curated set: up to 12 problems (was 30), same ordering, tie-breaks and bar (final rate minus
   pre-RL rate at least 0.40 over the 12 + 12 stage-A+B draws); the bar drops to 0.30 if fewer
   than 8 qualify (was 15). The candidate step (60 problems for stage B) is unchanged.
2. Stage C: 32 fresh draws per curated problem at each of the 7 checkpoints (was 16). The curated
   analysis requires exactly 32 draws per problem and checkpoint and reports pass@1 to pass@32;
   the equal-k gains and the described gap use k up to 32.
3. Stage D: a problem enters if the pre-RL model has fewer than 4 primary-grade successes in its
   32 stage-C draws (was 0 or 1 of 16). Rounds D1 to D7 of 32, so at most 32 + 224 = 256 fresh
   draws per problem (was 128). The stop rule is unchanged: stop after the round in which fresh
   successes not rejected by readers reach 4. No problem is classified "not reached" before 256
   draws, except under the budget rule.
4. Budget rule (new): no new stage-D round once the money spent reaches $285; problems cut short
   are reported as "not reached in N draws" with their own N and Clopper-Pearson bound and
   counted apart in R3.
5. Finishing-limited: at least 16 of the pre-RL model's 32 stage-C draws truncated (was 8 of
   16). Nc: the final model succeeds in at least 8 of its 32 stage-C draws (was 4 of 16).
6. R3 becomes "not reached in 256", with the exact two-sided 95 % Clopper-Pearson upper bounds
   for 0 and 1 successes in 256 draws (1.4 % and 2.2 %). The verdict thresholds are unchanged
   and apply when at least 8 problems of Nc are decided (was 10); below that, counts only. The
   finishing-limited split, the sound-only count and the reader procedure are unchanged.
7. R2 stays descriptive. New descriptive outputs: the pre-RL pass@k to k = 256 against the
   checkpoints' pass@k to 32 (Yue et al.'s plot), with the convention and bias bound stated under
   "Fixed analysis", and the per-problem solve rates with exact intervals. Neither is a decision
   rule.
8. A round may arrive in parts (`D<r>p1`, `D<r>p2`) on disjoint halves of its problems; a missing
   part or a problem in two parts is refused. The controller normally runs rounds unsplit.
9. Optional stage F covers the smaller curated set (at most 384 draws); the rest of E and F is
   unchanged.

**Reasons.**

- Yue et al. measure at k = 256; the earlier cap of 128 draws was a budget compromise.
- On a set chosen for a large pass@1 gain, the pass@1 to pass@32 curves are descriptive (R2), so
  fewer problems lose little. The money saved pays for deeper sampling.
- More draws per checkpoint were chosen over more problems or more checkpoints because draw noise
  dominates the curves on a small fixed set: from draw noise alone, a pass@1 point on 12 problems
  at a success rate of 0.5 has a standard error of about 3.6 points with 16 draws and 2.6 points
  with 32.

**Budget.** About $220 to $290 in total (was about $210 for stages A to D); the stop-and-ask line
stays at $300; optional stages E and F stay off unless the total would remain under $280.

### Amendment 1a (2026-12-08, about 8:00 pm PT = 04:00Z on 9 December)

Made before stage A finished (final model 1,136 of 1,136 draws on the pod, pre-RL model 1,095 of
1,136) and before anything was fetched by the controller, graded for selection or selected.
Nothing was looked at between Amendment 1 and this one.

**Change.** The budget rule of Amendment 1 (item 4) stops new stage-D rounds at $350, not $285
(`--d-budget-stop 350`). The stop-and-ask line moves from $300 to $350.

**Reason.** Stage A ran slower than projected: responses average about 22,500 tokens (19,000
assumed) at about 1,050 tokens per second per GPU. The central cost estimate rose to about
$260 to $285, so the $285 rule would probably have cut the 256-draw test short on some problems.
Told this, Leon answered "just do all of them" (about 7:57 pm PT).

**Budget.** About $220 to $350 in total; the upper end is every curated problem needing all 256
draws.

### Amendment 2 (2026-12-08, about 8:35 pm PT = 04:35Z on 9 December): a halving ladder for the early checkpoints

Made at Leon's request (about 8:30 pm PT): "prerl model up to pass at 256 then we drop each
checkpoint as it saturates each pass at multiple of 2 so if checkpoint 2 does the problem at pass
at 128 checkpoint 3 only checks up to 64 and so forth just so we can see the effects".

**What was known when it was made (disclosure).** Stage A was complete and analysed, and its
result had been reported to Leon: pass@1 36.4 % for the pre-RL model and 44.1 % for the final
model on the 284 problems (difference 7.7 points [5.4, 10.2]); 28.3 % of the pre-RL model's draws
unfinished against 13.3 %; 50.7 % and 50.9 % correct among finished answers; 25 candidates
(final minus pre-RL at least 2 of 4). Stage B was running on those 25 (nothing fetched). The
curated set was not selected and no stage-C or stage-D draw existed.

**Changes (additions only; stages C and D and readings R1 to R4 are unchanged).**

1. Checkpoints in training order: pre-RL, 100, 500, 750, 1100, 1600, 2300. On a curated problem a
   checkpoint "has done the problem at n" when its fresh successes (primary grade, not rejected
   by readers) first reach 4, where n is its number of fresh draws at the end of that round.
   Rounds are of 32 draws and stage C is the first round. The pre-RL model's cap is 256 (stage D).
2. Each later checkpoint's cap is half the draws the checkpoint before it used, rounded up to a
   power of two, and never below the 32 draws of stage C: cap = max(32, P(n_prev) / 2), where
   P(n) is the smallest power of two not below n, and n_prev is the previous checkpoint's n, or
   its cap if it never reached 4 successes. So only step 100 (cap up to 128) and step 500 (cap up
   to 64) can draw beyond stage C: at most 96 and 32 more draws per problem.
3. The extra rounds use the stop rule of stage D (stop after the round reaching 4 successes, or
   at the cap). A checkpoint that ends at its cap with fewer than 4 successes is reported as "not
   done within its cap", with its count and exact interval.
4. Output, descriptive only: per problem, the draws each checkpoint needed against the RL step
   (the ladder), and each checkpoint's pass@k up to its own number of draws.
5. A cap depends only on the previous checkpoint's draws, which are independent of the
   checkpoint's own draws, so each checkpoint's estimates stay valid given its cap. The pass@k
   convention for stopped problems is that of Amendment 1.

**Cost.** At most 12 x 128 = 1,536 draws (about $45), run on GPU 0 after its stage-C queue.

### Amendment 3 (2026-12-08, about 8:35 pm PT): the token budget

**What was known:** as in Amendment 2. **Why:** a colleague warned that some problems need more
tokens than the 32,768-token cap, and stage A shows that it matters here (23.5 % of the pre-RL
model's draws are cut at the cap, against 13.3 % for the final model).

**Policy.**

1. The 32,768-token cap stays the primary budget everywhere. It is the cap RL itself used, and
   changing it now would break the comparison with stages A and B. Readings R1 to R4 stay as
   registered.
2. Every reading is also reported at an extended budget. A draw cut at the cap is continued from
   its stored token ids (the exact prefix), with the same sampling settings, until the model
   stops or the 65,536-token context is full, and is graded again. At temperature 1.0 and top-p
   1.0 this is a sample from the distribution a run with the larger budget would have given.
   Draws that were not cut keep their grade. A draw that stopped by itself without a stated
   answer is not continued and stays a failure.
3. Scope, in this order, each only while the budget rule below allows: (a) every cut draw of
   stages C and D and of the ladder; (b) every cut draw of stage A, both models, which gives R1
   at the extended budget; (c) stage B.
4. Extended-budget readings are secondary and labelled as such: R1x (the pass@1 difference),
   R3x (a problem is "not reached in 256" only if it also fails at the extended budget;
   successes found only by continuation go through the same reader procedure), and the curves and
   ladder at the extended budget. No threshold changes.
5. The stop rules of stage D and of the ladder use the primary grade at the 32,768-token cap only;
   continuations run after that sampling has ended.

**Cost.** About $25 to $45.

**Budget rule for Amendments 2 and 3.** The account held $417.75 before the run. Nothing of
Amendments 2 and 3 is started if it would take the projected total above $390; the order of
priority is stages C and D, then the ladder, then continuations (a), (b), (c).

**Clarifications to Amendments 2 and 3 (2026-12-08, about 9:05 pm PT, stage B still running,
no curated set, no stage-C or stage-D draw).** They settle points the amendments left open and
change no rule.

- Amendment 2, item 1: readers (R4) read only the pre-RL model's successes, so for steps 100 and
  500 every primary-grade success counts toward the 4.
- Amendment 2, item 2: if the budget rule cuts stage D short on a problem, n_prev for step 100 is
  the number of draws the pre-RL model made.
- Amendment 2, item 5: the caps leave each checkpoint's estimates valid, but the stop at 4
  successes is the same stopped-sampling convention as in Amendment 1: beyond the draws made, a
  stopped problem counts as solved, which overstates pass@k by at most the bound given there
  (1.7 points per problem for any k).
- Amendment 3, item 4: the extended-budget readings use extended grades throughout, including
  Nc and the finishing-limited split of R3x.
- R1, added descriptive output: the pass@1 difference of stage A split per problem into a
  finishing part and an accuracy-when-finished part (exact midpoint split, bootstrap over
  problems), at both budgets. First computed after stage A's result was known: finishing 5.5
  points [4.1, 7.1], accuracy when finished 2.2 points [0.2, 4.3], of the 7.7.

### Amendment 4 (2026-12-09, about 12:30 am PT = 08:30Z): reach test on the problems where the two models differed in the screen

Replaces the optional stage E of the original plan, which was never run. Proposed to Leon at
the same time; it starts no earlier than about 8 am PT and only if he has not objected.

**What was known when it was made (disclosure).** Stages A and B (all results above). The
pre-RL model's 32 fresh stage-C draws on the 9 curated problems, fetched and graded at 08:24Z:
88 of 288 correct; every problem solved at least twice and 8 of 9 at least 4 times (pass@32 =
100 %), so stage D drew on one problem only. No other stage-C result had been fetched. The sets
below were computed at about 08:28Z from stage-A and stage-B grades.

**Why.** Leon asked for the pre-RL model's curve up to pass@256. On the curated problems it
saturates by 32 draws, so the 256-draw depth is unused there. The curated set was chosen for a
large pass@1 gain; Yue et al.'s claim is about coverage, and the problems that bear on it most
are those one model solved in the screen and the other never did.

**Sets, fixed mechanically from the primary grade over every stage-A and stage-B draw.**
- Forward set: the final model solved the problem at least once and the pre-RL model never: 22
  problems, of which 2 are curated (covered by stages C and D) and 20 are new.
- Reverse set: the pre-RL model solved it at least once and the final model never: 14 problems.

**Sampling.** The model that never solved the problem draws fresh, in rounds that bring its
total to 32, 64, 128 and 256 draws (tags E, Ep1, Ep2, Ep3; same sampling settings and cap as
every other stage). A problem stops after the round in which its primary-grade successes reach
4. Then, for every problem on which that model ends with fewer than 2 successes, the other
model (the one that solved it in the screen) draws 32 fresh times, so that its rate is known
from fresh draws.

**Reading R5 (descriptive counts; no threshold).** Forward: of the 22 problems, on how many
the pre-RL model has at least 2 fresh successes within 256 draws ("reached"), on how many it has
0 or 1 ("not reached in 256", with the exact bound and the final model's fresh rate), and how
many were cut short by the budget, split by finishing-limited as in R3. Reverse: the same with
the models exchanged. Also the pass@k curve to k = 256 of the drawing model on each set, with
the stopped-sampling convention of Amendment 1. Successes on "reached" problems are read as in
R4 (in draw order until two are sound). Extended-budget versions (Amendment 3) if money allows.

**Order and budget.** After the controller's stages are done, in this order, each step only if
the spend so far plus its projected cost stays at or under $390: continuations of stage A, of
the pre-RL model's stages C and D and of the final model's stage C; the forward set; the
reverse set; continuations of the remaining checkpoints' stage C and of stage E; anything on
OMEGA. Expected cost of this amendment: about $75 for the forward set and $50 for the reverse.

### Amendment 4a (2026-12-09, about 1:15 am PT = 09:15Z): what fits under the budget

Made before any stage-E draw. Known since Amendment 4: stage D ended after one round (the one
problem that entered it has 7 successes in 64 fresh draws, so the pre-RL model has at least 4
fresh successes on all 9 curated problems), and the driver's schedule shows that the whole of
Amendment 4 plus the continuations does not fit under $390.

1. Round Ep3 (128 more draws, 256 in all) is drawn only for problems on which the drawing model
   has fewer than 2 successes at 128 draws. A problem with 2 or 3 successes at 128 stops there:
   it is "reached" by R5's definition and is listed in its own row.
2. The solver round uses tag Ep4 (32 draws from the model that solved the problem in the
   screen), only for problems the drawing model ends on with fewer than 2 successes.
3. If readers reject successes on a stopped problem so that fewer than 2 are sound, no more
   draws are made; it is reported as "stopped, fewer than 2 sound".
4. Schedule: one GPU runs the forward set's rounds; the other runs the continuations of stage A
   (both models), of the pre-RL model's stages C and D and of the final model's stage C, then the
   reverse set's rounds. Each round or job starts only if the spend so far plus its projected
   cost is at or under $390, so what is cut, if anything, is the end of the reverse set.

### Run notes (2026-12-09, written at 10:00 am PT = 18:00Z): steps done by hand, and one reader result

Not changes of plan: a record of what was done outside the controller, written after the fact.

1. **A stage-C job moved by hand (13:00Z).** GPU 1 was idle and the controller's hand-over rule
   needs two lines not yet started on the other queue; one was left (step 500). I removed that
   line from GPU 0's queue and the controller started the same job (same tag, pid list, seeds)
   on GPU 1. No draw changed.
2. **The ladder closed by hand (15:50Z).** The controller's ladder step waits while GPU 0 is
   busy, and my continuation queue held GPU 0. I ran `analyze.py ladder --next` myself
   (`results/ladder_w1/`): no lines, because every cap of Amendment 2 is 32. I wrote the
   `ladder_done` marker and restarted the controller, which logged CONTROLLER_DONE at 15:52Z.
3. **Idle time.** GPU 1 was idle for about 2.5 hours in two stretches through items 1 and 2
   (about $13).
4. **The blinded read (R4), first pass (finished about 16:25Z).** 39 packets: 24 pre-RL
   successes and 15 final-model decoys, three readers each. Pre-RL: 16 sound, 8 flawed, all
   unanimous. Decoys: 12 sound, 2 flawed, 1 guess. The plan fixes no decoy ratio; one decoy per
   problem and wave was used. Readers could use Python as a calculator. Seven problems have two
   sound pre-RL successes. On beyondaime_013 one of 6 successes is sound and on beyondaime_048
   one of 4, so the sentence in Amendment 4a that the pre-RL model "has at least 4 fresh
   successes on all 9 curated problems" holds for the primary grade only.
5. **Stage D reopened for those two problems, as the plan says** ("later if readers reject
   enough of its successes that fewer than 4 unrejected remain while fewer than 2 are sound").
   The controller had finished, so I started round D2 by hand at 16:29Z: 32 draws each on
   beyondaime_013 and beyondaime_048 (`problems/d2.pids`, list from `analyze.py stage-d --next`
   with the labels, `results/stage_d_r3_labels/`), appended to the continuation queue on GPU 0.
   Later rounds follow the same rule, by hand, under the $390 rule.
6. **Continuations finished (17:56Z):** stage A, both models (267 and 151 cut draws); stage C of
   the pre-RL and final models (61 and 25); stage D round 1 (13). All 517 passed
   `analyze.py ext-verify`.

### Amendment 5 (2026-12-09, 10:18 am PT = 18:18Z): the two problems where readers reject most pre-RL successes

Made after the second reading pass and before any draw of rounds D4 to D8 exists. Known now: on
beyondaime_013 the pre-RL model has 11 primary-grade successes in 64 fresh draws and readers
call 1 sound (9 flawed, 1 guess); on beyondaime_048 it has 6 in 64 and 1 is sound (5 flawed).
Round 3 is running for both (jobs D3 and D3p1, started under the unchanged rule). The final
model's decoys on the same problems: 5 of 10 sound and 4 of 5 sound.

1. **Both problems are drawn to the full 256 fresh draws without waiting for the readers
   between rounds** (rounds D4 to D8, 32 draws per problem and round, one job per round on both
   problems). Reason: at about one sound success in 64 draws the stop rule (4 successes not
   rejected) would almost surely run to 256 anyway, and waiting for a read between rounds leaves
   a GPU idle or pushes each round behind hours of other work. With a fixed 256 draws these two
   problems have no stopping rule at all, so their pass@k needs no convention. The other seven
   problems are unchanged. Each job starts only under the $390 rule.
2. **Readers read every primary-grade success of the pre-RL model on these two problems**, not
   only until two are sound (so far all 17 are read). R3 is unchanged: a problem is "reached"
   with at least 2 sound successes in its 256 draws and "not reached in 256" otherwise.
3. **Exploratory, not in the registered readings:** readers also read every primary-grade
   success of the final model's 32 stage-C draws on these two problems (same rubric, same
   blinding, mixed with the pre-RL items), so that both models have a per-draw rate of sound
   solutions on them. Reported as a descriptive pair of rates with exact intervals.

### Run notes 2 (2026-12-09, written at 2:16 pm PT = 22:16Z): stage D and the blinded read, final

1. **Rounds by hand.** D2 (both problems, 16:29Z), D3 (beyondaime_048, 18:02Z), D3p1
   (beyondaime_013, appended 18:17Z after the second reading pass), then D4 to D8 under
   Amendment 5 (both problems, queued 18:20Z, finished 21:36Z). Both problems have 256 fresh
   pre-RL draws. Naming a round's second job `D3p1` beside an unsplit `D3` tripped
   `check_parts` in `analyze.py`, which stopped the reach driver's analysis step at 19:45Z; the
   check now allows an unsplit job beside parts when no problem is in both (commit c5ee172), and
   the driver was restarted at 19:49Z. Both GPUs were busy throughout.
2. **R3, final (`results/stage_d_final/`, labels `readers_r4/r4_labels_v5.csv`):** "no reach
   found at 256 draws, as Yue et al. report for maths". Seven problems have two sound pre-RL
   successes within 32 fresh draws; beyondaime_013 has 8 sound of 54 primary-grade successes in
   256 draws (3.1 % of draws [1.4, 6.1]) and beyondaime_048 has 2 sound of 12 in 256 (0.8 %
   [0.1, 2.8]). Nc = 8, U = 0.
3. **Amendment 5, item 3 (exploratory).** The final model's 32 stage-C draws on the same two
   problems, every success read: 11 sound of 21 on beyondaime_013 (34.4 % of draws [18.6,
   53.2]) and 10 sound of 18 on beyondaime_048 (31.2 % [16.1, 50.0]).
4. **Reader checks, not registered.** (a) Repeat reads of 12 final-model answers by fresh
   trios: 11 kept their label. (b) A stability re-read (seed 20261209,
   `readers_r4/stability_reread.csv`) of all 10 pre-RL successes labelled sound on the two
   problems and 12 labelled flawed, made because 7 of the 8 sound ones on beyondaime_013 fell
   in its last 88 draws: 9 of 10 sound again, 11 of 12 flawed again, no difference between
   early and late reading passes, R3 unchanged (7 and 2 items sound in both reads).
   (c) Slips reported by the dispatcher: 7 readers ran at once for a short time against a cap
   of 6; in two batches the packets' long lines were not broken (one re-read packet had a
   2,081-character line; its label matched the first read).
5. **Primary grade against readers.** On these two problems the final-answer grade counts 54
   and 12 pre-RL successes where readers accept 8 and 2, and 21 and 18 final-model successes
   where they accept 11 and 10. The stage-C curves use the primary grade for every checkpoint
   and are an upper bound on sound solutions for each.

### Amendment 6 (2026-12-09, 3:50 pm PT = 23:50Z): how the reach test ends under the $390 rule

Made while forward round Ep1 and reverse round E are drawing, before any draw of a solver round
(Ep4), of Ep2 or Ep3, or of reverse Ep1 exists. Known now: forward round E by the primary grade
(pre-RL: 11 of 20 problems solved at least once in 32 draws, 8 at least twice, 9 never) and its
first reading (6 problems with two sound pre-RL solutions, 2 with one, 12 with none; 13 of the 20
final-model screen successes that define the set are sound). Nothing of Ep1 or of the reverse
direction has been looked at. About $100 is left, some 15 GPU-hours.

Why: Amendment 4a puts the solver round last, and its own schedule shows the budget ends before
it. A forward problem "not reached in 128 draws" would then have nothing to be compared with
but one final-model success in 4 screen draws, on which the set was selected. The curated set
showed what such problems need: both models' rates on fresh draws, 256 pre-RL draws, and readers.

1. **Registered rounds end at 64 draws per problem.** Forward Ep1 (running) is the last
   registered forward round. Reverse Ep1 is still drawn as registered (problems with fewer than
   4 final-model successes in round E).
2. **Solver rounds come next, not last** (tag Ep4, 32 draws). Forward: the final model on every
   forward problem with 0 or 1 pre-RL primary-grade successes in its 64 draws. Reverse: the
   pre-RL model on every reverse problem with 0 or 1 final-model successes in its draws so far
   (64, or 32 if reverse Ep1 is cut by the budget).
3. **Deep draws on the best forward candidates.** Candidates are the forward problems of item
   2. They are ranked by the final model's primary-grade successes in its 32 solver draws
   (ties: fewer pre-RL draws cut at the cap in the first 64, then the problem id). The top k are
   drawn to 256 pre-RL draws (Ep2: 64 more, Ep3: 128 more), with k as large as the $390 rule
   allows (expected: 3). A candidate on which the final model has fewer than 4 successes in its
   32 solver draws is not drawn deep (too little to compare with).
4. **Reading.** R5 has no threshold. The result is a per-problem table for each direction: the
   drawing model's successes and draws with the exact bound, the other model's fresh successes
   and draws, and reader labels. On the deep candidates readers read every pre-RL success and
   every final-model solver success (as in Amendment 5), so both models have a rate of sound
   solutions per draw. Elsewhere successes are read in draw order until two are sound.
5. **Dropped:** Ep2 and Ep3 on the other unfinished problems, reverse Ep2 and Ep3. Those
   problems are reported as "not reached in 64 draws" with their bound (5.6 % with 0 successes).
6. **Code.** `analyze.py reach` refuses a solver round before drawing has ended and a round that
   leaves out problems still drawing. It is run on rounds E and Ep1 with `--budget-stop`, for
   the record. The table of item 4 comes from a separate descriptive script (`reach_table.py`).
   From here the rounds are started by hand; `reach.py` is stopped (its STOP file, 23:50Z).

### Run notes 3 (2026-12-09, written at 8:54 pm PT = 04:54Z on 10 December): the reach test and the end of the run

1. **Rounds.** Forward E (20 problems x 32 pre-RL draws) and Ep1 (14 x 32) and reverse E (14 x
   32 final-model draws) ran under `reach.py`; from Amendment 6 on by hand: reverse Ep1 (7 x
   32), forward solver round (6 x 32 final-model draws), reverse solver round (5 x 32 pre-RL
   draws), deep draws Ep2 + Ep3 on smallmath_L5_06052 (64 + 128 pre-RL draws). Every start
   passed the $390 rule. Table: `reach_table.py table` -> `reach_rp-mp2/hand/table_final/`.
   `analyze.py reach --budget-stop` on rounds E and Ep1, for the record:
   `reach_rp-mp2/results/registered_budget_stop/`.
2. **The sets by readers.** Of the 20 final-model screen successes that define the forward set
   13 are sound; of the 15 pre-RL screen successes on the 14 reverse problems 6 are sound,
   covering 5 problems.
3. **Forward (pre-RL draws, up to 64; readers).** Two sound solutions on 9 of 20 problems, one
   on 1, none on 10. On the 13 problems with a sound final-model screen solution: 7, 1 and 5.
   **Reverse (final-model draws, up to 64).** Two sound on 6 of 14, none on 8; on the 5 problems
   with a sound pre-RL screen solution: 4 and 1.
4. **Solver rounds.** Forward, final model, primary grade, on the six problems with no pre-RL
   success in 64: 8, 3, 1, 0, 0, 0 of 32. Only smallmath_L5_06052 has 4 or more, so k = 1 in
   Amendment 6 item 3. Reverse, pre-RL model, on five problems: 3, 2, 1, 1, 1 of 32 by the
   primary grade and none sound.
5. **The deep candidate, smallmath_L5_06052.** Pre-RL: 0 primary-grade successes in 256 draws
   at the 32,768-token limit (upper bound 1.4 %). Final model: 8 of 32, of which readers call 4
   sound (12.5 % [3.5, 29.0]). By R5 this problem is "not reached in 256".
6. **Continuations on that problem only (Amendment 3; pid list `reach_deep.pids`).** 47 cut
   pre-RL draws and 7 cut final-model draws continued to the 65,536-token context. Pre-RL: 6
   end with the right answer and readers call 2 sound (2 sound in 256 draws at the doubled
   limit, 0.8 % [0.1, 2.8]). Final model: 1 more, sound (5 sound of 32, 15.6 % [5.3, 32.8]).
   So the one problem not reached at the RL token limit is reached at twice that limit.
7. **Not done.** Ep2 and Ep3 on the other problems, reverse Ep2 and Ep3 (Amendment 6), the
   continuations of the other checkpoints' stage C and of the rest of stage E, stage F, and
   anything on OMEGA.
8. **Reference answers readers doubt:** beyondaime_073 (15,744; readers derive 15,743) and
   beyondaime_011 (24; a reader finds 13 suffices as worded). The data are unchanged.
9. **End.** `fetch all`: FETCH_OK (672 files); `math_check.py`: CHECK_OK (35 jobs, 8,043 rows,
   no duplicate keys or responses). Pod deleted 2026-12-10T04:41:45Z after 31.96 hours. Cost by
   the account balance: $339.32 ($417.75 to $78.43).

### Run notes 4 (2026-12-11, written at 10:23 am PT = 18:23Z): a figure in the layout of Yue et al., no new data

1. **Why.** The summary of 9 December left out the pass@k-against-k curve to 256, which Leon had
   asked for as the final result. He asked for it in the style of Yue et al. (Figures 2 and 8).
2. **What was added.** `fig_passk_yue.py` (inputs in `results/passk_yue_inputs.json`, figure in
   the summary folder). Top row: the curated curves of `stage_d.json` (`yue_pre`) and
   `curated.json`, now with a point at every integer k from the same per-problem counts and the
   same estimator and stop convention; `collect` refuses unless they equal the stored points to
   1e-9. Bottom row: for beyondaime_013 and beyondaime_048, 1 - (1 - r)^k for the per-try rate r
   of reader-judged sound solutions, with the exact 95 % interval of r carried through the same
   formula.
3. **Status of the bottom row.** It is a re-expression of the rates of Amendment 5 and Run
   notes 2, not a registered reading, and the final model's rates on these two problems are
   exploratory (Amendment 5). No draw, grade or reader label changed.
4. **Two repairs made on the way.** `fig_passk.py`'s caption said "12 problems ... steps of about
   8 points"; it now takes the count from the data (9 problems, 11 points). The controller tests
   used the real pod's creation time against the wall clock and one began to fail two days later;
   the test helper now uses a pod created two hours before the test runs.

### Run notes 5 (2026-12-11, written at 10:33 pm PT = 06:33Z on 12 December): pass@k lines against the RL checkpoint, no new data

1. **Why.** Leon asked for the curve the other way round, as in Dan's AIME figure: the RL
   checkpoint on the x-axis, accuracy on the y-axis, one line per pass@k, with the k values of Yue
   et al. (1 to 256).
2. **What was added.** `fig_passk_by_step.py`, which reads `results/passk_yue_inputs.json` and
   `results/curated_final.json` and draws `fig_passk_by_step` in the summary folder (now Figure 1
   there; the figure of Run notes 4 is linked from its caption). Left panel: the nine curated
   problems, automatic grade, pre-RL model and the six RL checkpoints. Right panel: the mean over
   beyondaime_013 and beyondaime_048 of 1 - (1 - r)^k for the per-try rate r of reader-judged sound
   solutions, pre-RL and final model only (no other checkpoint has reader labels).
3. **Lines for 64, 128 and 256 tries at the RL checkpoints.** These checkpoints have 32 tries per
   problem. Each one has a correct answer on all nine problems within them, so pass@32 is already
   1 and the lines above it are drawn at 1; the script refuses to draw them otherwise. They are
   not separately drawn tries.
4. **Intervals.** Bands are shown for pass@1 and pass@8 only (the two lines of Dan's figure),
   from the same resampling of the nine problems as the stored tables (seed 20261208, 10,000
   resamples); the script refuses unless it reproduces the stored intervals to 1e-9 for the
   pre-RL model and all six checkpoints.
5. **Status.** As in Run notes 4: the left panel repeats registered estimates in another layout;
   the right panel is a re-expression of the rates of Amendment 5 and Run notes 2, and for the
   final model its values above 32 tries extend the formula beyond the 32 tries it was given. No
   draw, grade or reader label changed.

### Run notes 6 (2026-12-11, written at 11:00 pm PT = 07:00Z on 12 December): an exploratory reading of the lines, no new data

1. **Why.** Leon asked for the figure of Run notes 5 to be analysed and written up. Everything
   here was computed after the run from stored tables. None of it is a registered reading, and
   R1 to R5 stand as written.
2. **What was added.** `tries_equivalent.py` (output `results/tries_equivalent.json`, tests in
   `tests/test_tries_equivalent.py`). It refuses to write unless it reproduces the stored values
   and intervals it starts from: the pre-RL curve and every checkpoint's curve and interval at
   k = 1 to 32, the registered gains, and the screen's pass@1 and pass@4 values, gains and
   intervals for every stored group (largest difference 2.2e-16).
3. **Gain by k on the nine curated problems.** Final minus pre-RL with the pre-RL model over all
   its tries (the values drawn in the figure), resampling the nine problems: +26.8 [11.9, 39.5],
   +30.7 [11.9, 48.6], +24.4 [4.9, 45.0], +12.9 [-2.2, 30.7], +5.7 [-1.9, 16.7] and
   +2.2 [0.0, 6.5] points at k = 1, 2, 4, 8, 16 and 32. The registered gains (first 32 tries of
   each model) are unchanged: +26.7, +30.4, +23.4, +10.8, +2.4 and 0. They differ at high k
   because the pre-RL pass@32 is 1 on its first 32 tries and 0.978 over all its tries.
4. **Equivalent pre-RL tries.** For a checkpoint and a k, the number of pre-RL tries k' at which
   the pre-RL curve equals the checkpoint's pass@k (linear in log k' between whole numbers of
   tries; below one try, linear from zero). Final model: k' = 2.8, 6.7, 13.3, 21.0 and 41.7 at
   k = 1, 2, 4, 8 and 16, so k'/k = 2.8 [1.5, 5.4], 3.3 [1.5, 8.5], 3.3 [1.2, 13.0],
   2.6 [0.9, 14.8] and 2.6 [0.7, 14.8]. At k = 1 along the run: 0.8 [0.6, 1.1], 0.9 [0.7, 1.2],
   1.4 [0.9, 2.0], 1.6 [0.9, 2.7], 2.3 [1.7, 3.3] and 2.8 at steps 100, 500, 750, 1100, 1600 and
   2300. The upper ends at k = 4 to 16 are set by resamples in which the final model's pass@k is
   close to 1. The nine problems were chosen for a large one-try gain, so these ratios are on the
   high side.
5. **The 284-problem screen at 1 to 4 tries** (4 tries per problem, primary grade). Final minus
   pre-RL: +7.7 [5.4, 10.2], +6.4 [3.3, 9.4], +5.7 [2.0, 9.4] and +5.3 [0.7, 9.9] points; one
   final-model try equals 1.8 pre-RL tries [1.5, 2.3]. By source, at one and at four tries:
   BeyondAIME +7.4 [3.1, 12.0] and +1.0 [-5.1, 7.1]; the three HMMT sets together +5.6 [1.9, 9.7]
   and +2.2 [-5.4, 9.7] (a group not in the stored table; seed 20261208 + 6); SmallMath level 5
   +10.2 [5.9, 14.5] and +12.9 [3.2, 22.6].
6. **Dan's AIME table.** The summary quotes pass@k of his pre-RL and final model at k = 1, 2, 4,
   8 (and 16 for the pre-RL model). These were recomputed by hand from `results.csv` of his
   write-up (`docs/writeups/2026-12-08-olmo-aime-rl-curve/` on branch `dan`): the 59 AIME rows
   that are not excluded, `succ_fixed_final` of `n_fixed` tries, the same unbiased estimator. They
   reproduce his pass@1 and pass@8 (0.686, 0.858; 0.739, 0.864); the others are 0.786, 0.837 and
   0.864 (k = 2, 4, 16) for the pre-RL model and 0.815, 0.858 (k = 2, 4) for the final one. No
   script for this is committed.
7. **Note.** `tries_equivalent.py` reads the problem order from `problems/problems.jsonl`, which
   is not in the repository (it is rebuilt by `build_problems.py`).
