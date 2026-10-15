# eval_dan_r16: Dan's `state_env_october_r16` (rl-continue cap-12 T1 round 16, three seeds) on the textbook-problem datasets, against its own round-8 start

Pre-registered 2026-10-14 (UTC), before the run. Charles chose this on 2026-10-14 after Dan's
WHERE_THINGS_ARE entry (2026-10-04) named `state_env_october_r16` his best model, and the Oct 2 group
meeting listed "try best models on Charles' new dataset" as an action item.

## Checkpoints

Dan's public bucket `dan-pandori/nd-rl` (sha256 in `ckpt_sha256.txt`, local copies in `~/.cache/nd-rl/dan_ckpts/`):

- **r16**: `rl-continue/ckpts/rc/ladder/la_T1_best12_s{0,1,2}_r16.pt`. Dan's model card
  (`docs/models/state_env_october_r16.md` on `origin/dan`): `state_env_october` after 16 rounds of T1
  expert iteration instead of 8, nothing else changed (k 32, T 0.8, the 4,495 `rl_targets`, K12 replay,
  600 fine-tune steps per round; Lean alone judges). Dan's own read-outs: textbook72 pass@256
  51 / 57 / 56 of 72 (round 8: 48 / 48 / 53); seed 1 learned the excluded-middle pattern in rounds 13–14.
- **control, r8**: `trajectory/ckpts/tj/ladder/la_T1_best12_s{0,1,2}_r8.pt`, the round-8 checkpoints
  the r16 ladders were continued from. The model card says to compare against these, not against
  `best-state`'s round 8 that `eval_dan_best_state` scored (same recipe, different runs).

## Code and judge

Dan's own evaluator, unchanged since the r8 run: `state_eval.py` on `dan-pandori/nd-takehome` branch
`dan` at 0c492902 (`~/.cache/nd-rl/fork_dan`; the branch tip 4dcd0e4f touches none of `state_eval.py`,
`state_sample.py`, `state_env.py`, `lean_check.py`, `lean_tok.py`). It samples in the step environment
(48 steps, 256 tokens per action) and gates every finished proof through Lean (`~/.elan/bin/lean`).
Lean is **4.35.0** on this laptop (`lean_version.txt`); the r8 run used 4.34.1. Dan's own proof-state
fixtures were produced with 4.35.0.

Post-processing: `code/textbook_problem/dan_metrics.py`, ported to the Lean-only rule before this run
(CLAUDE.md 2026-10-13: the pinned nd_verify is retired). Every accepted proof is re-rendered through the
pinned `lean_tools` (main 3837e7e) and re-checked by Lean 4.35.0; rows where the pinned renderer's
verdict differs from Dan's in-loop verdict are counted as the caveat. Structural checks for the three
constrained derived nuances are inlined. New since the r8 run: Dan's proof-term size (`lean.term_size`)
of every accepted proof beside its line count.

Smoke test before this proposal (r16 s0 and tj r8 s0, 8 v0 problems, k = 4, T 1.0): 4 of 8 solved each,
≈ 11 s of environment wall each.

## Protocol

Identical to `eval_dan_best_state`: k = 32, temperature 1.0, sampling seed 0, batch 256, 48 environment
steps, 256 tokens per action. Inputs are the same seven files (`inputs_sha256.txt`, in
`../eval_dan_best_state/inputs/`, the pre-curry-aware cut of 2026-10-02, kept so the runs are
comparable): v0 (104), v1 (80), hand14 (14), batch3 (21), lean_v2 (50), derived_plain (132, the 13
non-prefix nuances), textbook72 (72, aggregate only; inputs and outputs in the gitignored
`docs/textbook-problem/textbook72/dan_eval_r16/`). Order: r16 s0, s1, s2, then tj r8 s0, s1, s2.

Metrics per checkpoint × set: avg solve rate over problems (mean of `n_ok / n_tried`) with a 95 %
interval over problems, any-of-32, never-solved, pinned-renderer disagreements, and for accepted proofs
the mean written lines and mean term size against the reference's. Then, over the 269 scraped problems
(v0, v1, hand14, batch3, lean_v2), per seed index: the **emergence count**, problems the tj r8 seed
solved 0 of 32 and the r16 seed solved at least 16 of 32, and its converse (lost problems), plus the
three-seed means. Results split by `classical_only` (Dan's seed-1 excluded-middle burst should show
there if anywhere).

## Expected result (written before the run)

From Dan's r8 → r16 textbook72 gain (+3 / +9 / +3 at pass@256) and the r8 numbers of 2026-10-02
(v0 0.341, v1 0.356, lean_v2 0.401, batch3 0.298, derived 0.264, textbook72 0.371; any-of-32 49 / 47 of 72):

| set | r16 avg solve rate | r16 any-of-32 | tj r8 vs best-state r8 |
|---|---|---|---|
| v0 | 0.33–0.45 | 72–86 of 104 | within ±0.04 avg, ±5 problems |
| v1 | 0.33–0.45 | 46–58 of 80 | same |
| hand14 | 0.00–0.05 | 0–2 of 14 | same |
| batch3 | 0.25–0.40 | 9–14 of 21 | same |
| lean_v2 | 0.38–0.50 | 31–38 of 50 | same |
| derived_plain | 0.25–0.38 | 66–78 of 132 | same |
| textbook72 | 0.37–0.45 | 48–56 of 72 | same |
| r16 − tj r8, 3-seed mean avg solve rate, scraped 269 | +0.00 to +0.06 | | |
| emergence count per seed (scraped 269) | 0–5, seed 1 highest | | |

We conclude either way. In band: rounds 9–16 add little on the scraped textbook sources, the r8
findings stand (gain confined to ≤ 20 reference lines, 4-premise problems unsolved) and the sealed 72
remain the only set where Dan saw a round-16 gain. Above the band on the scraped sets: check for a leak
first. The r16 ladders trained on the same `rl_targets` and K12 pool as r8 (model card), so the
2026-10-02 audit (≤ 3 problems per set by renaming class, `../eval_dan_best_state/run_best12_r8/leak_audit.md`)
applies; re-run it against the inputs before any claim. Below the band (r16 below tj r8 on the scraped
sets by more than the seed spread): continued expert iteration on nearly used-up targets (62–92
unsolved of 4,495) is over-fitting to its pool, which is itself the finding.

## Selection effects named

Inputs are pre-filtered pools (reference proofs found by search or by hand; problems the search could
not prove are absent except hand14). The textbook72 are reported in aggregate only. No problem is
dropped or picked on how any model scores on it.

## Budget and stop rule

No money: laptop CPU, ≈ 1 h per checkpoint (57 min per seed on 2026-10-02), ≈ 6 h for six. Stop if a
set exceeds 3 h, Lean fails to launch, or Charles needs the laptop; a checkpoint whose seven sets
finished counts, a partial one is discarded.

## Launch command

`launch.sh` (committed with this proposal), run detached from the repo root:

```
nohup sh experiments/textbook-problem/eval_dan_r16/launch.sh > experiments/textbook-problem/eval_dan_r16/log.txt 2>&1 &
```
