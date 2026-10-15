# Open questions for Charles (finetuning)

Each entry: the question, the default being followed until answered, and the date asked.

1. **Primary subject.** Dan's best-cap12 family (9.56M, state format, per-round EI and GRPO
   checkpoints for 3 seeds already in his bucket) or the pinned 3.2M ws3 model (whole-proof,
   CPU, RL we ran ourselves but only exp-00c's single seed)? Default: Dan's family is primary
   because every checkpoint and k = 256 dump exists at zero cost; the 3.2M model is the F5
   replica. (2026-10-10)

2. **Fine-tuning on textbook seed-split proofs.** The `textbook-problem` plan kept its sets
   evaluation-only; `pretrain-data` § 5 then split them into seeds (candidate_v0 + Lean 47) and
   test. M1 / M2 / M7 fine-tune on seed-split reference proofs as a measurement, with the models
   discarded and nothing selected on the test split. Default: allowed under the same split; the
   test split and the 72 are never trained on. (2026-10-10)

3. **k for the pass@k area.** Charles said "pass@64 or whatever". Dan's dumps allow K = 256;
   our own sampling gives K = 32. Default: report A_256 and A_64 from Dan's dumps and A_32 from
   ours, never mixed in one table; the headline plot uses A_256 on the test split. (2026-10-10)

4. **Budget and pod.** Phase A (F0) is laptop CPU, $0. F1 / F2 / F4 need ≈ 30–40 A40-hours
   (≈ $20) on one pod we start and stop. Default: no pod until confirmed; the CPU work proceeds. (2026-10-10)

5. **Using Dan's dumps and checkpoints directly.** They are public in his bucket; we only read
   them, judge them (Lean since 2026-10-13, ND before), and never write to his bucket or branch. Default:
   use them, cite the file and his commit, tell Dan at the Saturday meeting. (2026-10-10)

6. **Masks as coordinates or subspaces.** Charles described random parameters (coordinates). Li
   et al.'s random dense subspace is the literature's version. Default: coordinates first, at six
   sizes and three draws; the dense subspace only if coordinates at d ≤ 10,000 recover nothing. (2026-10-10)

7. **Fixed algorithm A for EDL.** Dan's ladder fine-tune (lr 3e-4 → 3e-5, warmup 50, 128
   proofs per step) with steps scaled to the prefix length (floor 20, cap 600), chosen on one
   pilot seed, then frozen for every learner and stream. Default as stated; if population
   monotonicity fails (held-out loss rising within a block), halve the lr once and record it. (2026-10-10)

8. **Masked RL arms for H1.** The most informative hypothesis in `literature_hypotheses.md` (RL
   needs orders of magnitude fewer trainable parameters than SFT) needs small GRPO runs with
   parameter masks: ≈ 36 GPU-hours, ≈ $18. The plan's § 1 puts new RL runs out of scope. Default:
   run only the SFT half (H2) until Charles says otherwise. (2026-10-10)

9. **Overtraining ladder variant for H7.** Three EI ladders with the fine-tune mix restricted to
   problems not yet solved, ≈ $5. Default: not run; it is a method, not a measurement. (2026-10-10)

10. **Which Hugging Face bucket is ours for checkpoints?** CLAUDE.md says checkpoints go to "the Hugging Face
    bucket" with hashes in git, but no owner/name for our own bucket appears in docs; only Dan's
    `hf://buckets/dan-pandori/nd-rl` (public-read) is referenced. **Answered 2026-10-11:** the bucket is `hf://buckets/cyu-later/nd-rl` (public, empty, created
    2026-09-23); the `HF_TOKEN` in the repo's gitignored `.env` is a fine-grained write token (repo.write) and a
    write-then-remove test to the bucket succeeded. Checkpoints go to `finetuning/<exp>/` there. Set private on 2026-10-11 at Charles's request, then back to public the same day (Dan's bucket is public too), so
    reads need no token; only writes use the `.env` token.

11. **Python on Kaggle.** CLAUDE.md says `uv run python` from `code/`; the Kaggle image ships its own Python with a CUDA
    torch, and `uv sync --locked` there would download a second torch (GBs) into a 12 h session. Default: the kernel runs
    `edl_mock.py` under the image's Python (it imports only torch and Dan's modules) and every run row records
    `torch.__version__` and the device; our venv stays the rule for everything on the laptop and on pods. (2026-10-12)

12. **Donor seed for the s1 and s2 streams.** Each seed's "new" stream needs proofs from a ladder that is not the one being
    measured. Default: donor = (s+1) mod 3 (s0←s1 as in edl_mock, s1←s2, s2←s0), one proof per theorem, first in the
    donor's found_8; recorded in each `data/s<seed>/manifest.json`. (2026-10-12)

13. **Switch to Lean scoring (CLAUDE.md, 2026-10-13) and the existing streams.** The six EDL stream files were built under
    the ND rule. Default: re-judge every stream proof with Lean (`code/finetuning/lean_judge_streams.py`; verdicts and
    `lean --version` in each `manifest.json`); if Lean rejects any proof, rebuild that stream with `edl_stream.py --judge
    lean` and re-version the Kaggle dataset; if it rejects none, the files stand and are labelled Lean-judged. The EDL
    numbers are losses, not verdicts, so "ND-scored" applies to a stream's admission rule, not to the bits. Done the same
    day: Lean 4.35.0 accepted all 1,536 stream proofs, ND agreed on every one, so nothing changes. (2026-10-13)

14. **Frontier learning-rate grid.** The paper searches up to 250 trials per budget; we run four learning rates per budget
    (grid by budget size, in the proposal), chosen on the validation split. Default: a best at a grid edge is flagged in
    `summary.json` and that budget is rerun with the grid shifted before it enters a fit. (2026-10-13)

15. **Zero-initialised B and the effective budget.** With LoRA's B at zero, a randomly selected entry of A has zero gradient
    until an entry in the same row of B moves, so fewer than k entries can learn. The paper selects uniformly over all
    adapter entries and reports k; we do the same and report the number of entries that actually changed
    (`changed_entries`) next to k. (2026-10-13)

16. **Two ladder seeds.** Charles chose 2 ladder seeds × 2 mask seeds for the frontier pilot (2026-10-13). By CLAUDE.md a
    difference needs 3 seeds, so base-vs-r8 frontier shifts from this run are signs of life; seed 2's streams are built
    and the third seed is the follow-up if the shift is there.

17. **Frontier grid cut after run 1 (2026-10-14).** Run 1 finished 15 of 95 points in 3.62 h on two T4s (7.2 GPU-h; the
    plan said 7–8 GPU-h for all 95): a T4 epoch takes ~20 s and small-k runs crawl to the 60-epoch cap. Charles had said
    to cut the grid if the full fine-tunes took more than ~5 min each (they take 6–10 min per point for four lrs).
    Default I follow: two lrs per budget (the run-1 best on base s0 mask 0 and its better neighbour; one step past the
    edge where the best sat on the edge), random-init control at three budgets on one mask, everything else as
    pre-registered → 80 points, ≈ 20 GPU-h left, inside the 10 h kernel stop on two T4s. Selection effect to name: the
    five base s0 mask-0 points that finished in run 1 keep a best-of-4 lr while the rest get best-of-2. Alternatives
    Charles may prefer: keep four lrs and drop mask seed 1 (72 → 40 points), or drop the s1 ladder.
18. **Scripts that still imported the retired ND verifier.** `judge_samples.py`, `edl_stream.py` and
    `lean_judge_streams.py` recorded `nd_verify` as a second opinion (written before the "never again" rule landed in
    CLAUDE.md). The first local judge pass over the run-1 samples (14:25 UTC) still ran with that import; Lean alone
    decided, the ND column was only reported. All three are now Lean-only (no `strict_verify` import left under
    `code/finetuning/`); the judge was re-run after the port with identical Lean numbers. The stream manifests built
    on 2026-10-12/13 keep their historical `nd_lean_disagree` / `nd_accepted` fields; they are not re-generated.

19. **Two Kaggle GPU sessions vanished at once (2026-10-14 16:18–16:23 UTC).** The edl_trajectory session (13 h in) and the
    elicit_frontier run-2 session (66 min in) both went ERROR in the same five-minute poll, with no log, no output files and
    an empty failure message; the quota meter (4.17 h of 30 h used) rules out a quota kill and did not even count them. A
    Kaggle-side kill or a machine loss is the only reading left; the web UI's session log (not reachable through the API)
    may say more. Resolved for the frontier session (Charles read the web log): `ERRORED_MOUNTING_DATASET` on
    `nd-rl-dan-inputs`, "retry budget exhausted (30 attempts): rpc error: code = Internal desc = dataset loading
    failed"; the script never started. **Default:** treat long single sessions as unsafe on this account. The frontier relaunch runs as four
    shard kernels (`kaggle_shards/s0–s3`, 20 points each, two at a time), the EDL rerun gets a timed single run first and
    then the same sharding, and every relaunch waits for Charles's go (GPU launches are his; the frontier run has now
    failed twice, once by the OOM stop rule and once by a lost session).

20. **The "new" stream is not new for r8 (2026-10-14).** The untrained r8 checkpoints solve 85 % of the frontier test
    theorems (runs/baseline), and every fine-tune on the stream lowers that (full: 0.76 / 0.71). The r8 frontier rows are
    therefore loss-fitting on another seed's proofs, and the plan's "does the number of parameters fall with RL" needs a
    stream built from theorems r8 itself never solves (the base solves even fewer of those, so both frontiers can be
    measured on it), plus a check that the comparison is not confounded by proof style. **Default:** report r8's loss
    frontier with that caveat; propose a stream_new built against r8 (same builder, `--judge lean`, screened against both
    ladders) before any r8-vs-base claim; no new run without Charles.
21. **Control statistic for the random-init arm.** The proposal's "GC_loss ≤ 0.1 against its own full fine-tune" was
    mis-specified: a random-init full fine-tune only reaches 0.22 nats, so relative closure is easy and first-epoch
    compression is large (format learning). The control that discriminates is the solve rate (0 complete proofs at every
    budget, 0.001 at full). **Default:** future proposals state the control in solve terms; the loss column stays
    reported.
22. **Loss frontier leads solve frontier by ~0.75 decades.** k50 442 / 707 on loss vs 2,500 / 6,000 on solve; at k =
    1,000 the base closes 59–68 % of the loss gap and 16–32 % of the solve gap. **Default:** the plan's M1 number is
    quoted as a pair (loss k50, solve k50) with the solve-based one leading, per CLAUDE.md "lead with the average solve
    rate"; a 3rd ladder seed is needed before either becomes a claim.
23. **The frontier's full fine-tunes are gone.** `elicit_frontier` run 2 kept only the best-lr adapter per point, and the five
    full-fine-tune states (38 MB each) were dropped from the Kaggle tarball and are not among the kernels' output files
    (`kaggle kernels files`, 2026-10-14). `textbook_transfer` therefore uses k = 100,000 (in-stream loss gap closure 0.97–1.00)
    as the ceiling. **Default:** no retrain unless Charles wants the true ceiling on the textbook sets; it would be four
    GPU runs of 6–10 min each (best lr known) or several CPU hours each, plus one more textbook sampling pass per model.
24. **Which textbook sets the fine-tuned models are scored on.** Charles asked for "the textbook problems and the other
    scraped problems"; the plan separates the sealed 72, the test split (v1, hand14, batch3, derived) and the seed split (v0,
    lean_v2, allowed for fine-tuning). `elicit_frontier` never trained on any of them (audit 0 hits). **Default:** score all
    seven, report the seed-split sets in the same table but labelled, and never fine-tune on the test split or the 72 later.
