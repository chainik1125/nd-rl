# Open questions (textbook-problem)

## 2026-09-30: Lean course repos as a source

1. Do Lean course and textbook repos count as textbook sources? *Theorem Proving in Lean 4*,
   *Logic and Proof* and LoVe are textbooks; Formalising Mathematics and M40001 are course
   sheets; the lean4game *Logic* game is a game; core `Init/PropLemmas` is a library.
   **Default:** textbooks and course sheets yes (tier A/B by licence), the game as tier B like
   Pelletier, library lemmas no. The 87 stay in `candidates_lean/` until decided.
2. LoVe and M40001 have no licence file. **Default:** internal evaluation only, as for Carr.
3. Should the overlap audit treat curried and uncurried forms (⊢ A → B vs A ⊢ B) as the same
   problem? 25 of the 87 Lean rows, 9 of them twins of sealed problems, are new only by this.
   v0 and v1 were not checked this way. **Default:** yes; treat twins as overlap and recheck
   v0/v1.
   **Audit done 2026-09-30 (log):** under currying, v0 has 16 rows matching a reference set
   (6 sealed) and 3 internal twins; v1 has 7 (2 sealed) and 1.
   **Decided 2026-09-30 (Charles): yes.** Curried and uncurried forms are the same problem;
   twins of any reference set are dropped, and one member of each internal twin class is kept.
   Applied in `release_2026-09-30_v2` (v0 104 → 87, v1 80 → 72, Lean 74 → 47) and written into
   plan.md section 3. Items 1 and 2 are left as they stand (defaults apply; Charles said to
   ignore them for now).

## 2026-10-14: Dan's PR #26, the r16 evaluation

4. Re-pin of `lean_tools` to main 3837e7e. **Decided 2026-10-14 (Charles): yes.** Rendering was
   checked identical on 201 reference proofs and golden examples first; `lean_check.py` is unchanged,
   so no Lean-scored number moves. `state_env.py` and `step_check.py` are not pinned (nothing here
   uses the proof-state environment except through Dan's own fork).
5. The r16 evaluation's control. Dan's model card says the r16 ladders continued `trajectory`'s
   round 8, not `best-state`'s, and to compare against that. **Default:** score `trajectory` r8
   (three seeds) after the three r16 seeds in the same run, ≈ 3 extra CPU hours, $0; the r8 numbers
   of 2026-10-02 (best-state) stay as a second reference point and are expected to agree within
   seed spread.
6. Lean is now 4.35.0 on the laptop (the 2026-10-02 runs used 4.34.1). **Default:** run with
   4.35.0 and record it; the pinned re-judge of the r8 run's 5,906 accepted proofs under 4.35.0
   accepted all of them, so the two versions agree on this fragment.
7. Where to run the pass@256 curve of `eval_dan_r16` (k = 4…256 asked 2026-10-14). **Default:**
   one k = 256 run on the laptop overnight ($0, ≈ 8.7 h), smaller k by the unbiased estimator
   (`passk.py`); Runpod is set up (`code/textbook_problem/runpod/README.md`) but the account has
   no credit and the plan names no budget, so a pod run (≈ $1–2 on an A40) waits for Charles.

## 2026-10-17: batch 4 checks

8. Do Metamath `set.mm` theorems with a Principia citation count as textbook problems under the plan's
   "stated law" rule? **Default:** yes, reported as their own set (`metamath`), never merged into the
   exercise sets.
9. The printed `HTPI.not_imp_iff_not_and` (`¬(q → p) ↔ ¬p ∧ q`, no renaming-class twin anywhere) replaces
   the dropped tactic-state row? **Default:** add it at the release step, with an `ndprove` reference.
10. The 49 new references are `ndprove`'s first proof found, an upper bound (calibration: at the
    minimum on 86 of 126, at most +6). Keep `min_lines` = `reference_lines` for them, or leave it null?
    **Default:** keep it, with `min_lines_method` saying "upper bound"; never compare their lengths with
    minlen minima without saying so.
11. Six batch 4 rows have prompt + reference proof over the pinned model's 1024-token window (the plan's
    "fits the evaluator's length cap" was never pinned to a number). Exclude them, keep them as rows the
    ws3 model cannot answer in full, or set the cap per evaluator? **Default:** keep them, record the
    token count, and report them as a slice when the ws3 model is scored; they stay in for models with a
    larger window (Dan's state-format models).
