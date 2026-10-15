# Leak audit, batch 4 (run before the evaluation finished, 2026-10-15 15:20 UTC)

Pools: the same six files as `../eval_dan_best_state/run_best12_r8/leak_audit.md` (K12 155,000 from
`data/pretrain_data/dan/train_k12.jsonl.gz`; `rl_targets` 3,000, `rl_targets_v1` 3,000, `transfer` 1,638,
`transfer_v1` 1,600, `heldout` 5,000 from Dan's worktree `~/.cache/nd-rl/fork_dan/data/`, branch `dan` 0c492902).
The r16 ladders trained on the same `rl_targets` and K12 replay as r8 (Dan's model card).

Method: renaming class by `canonical_theorem` or `canon_key` of the prompt ("plain", the r8 audit's rule),
and additionally of its curried normal form ("curry-aware", the release rule). Script: session scratchpad
`b4_leak.py`. Check of the keys: the same script on v0 reproduces the r8 audit's plain-class counts
(K12 2, rl_targets 1; curry-aware finds K12 9, heldout 2 on v0, which the r8 audit did not look for).

| pool | batch 4 rows in a pool class, plain | curry-aware |
|---|---|---|
| K12 | 0 | 0 |
| rl_targets | 0 | 0 |
| rl_targets_v1 | 0 | 0 |
| transfer | 0 | 0 |
| transfer_v1 | 0 | 0 |
| heldout | 0 | 0 |

Verdict: no batch 4 problem is a renaming (or curried renaming) of anything the r16 model trained on or
Dan evaluated on. Against our own sets (proposal addendum): 3 rows share a class with batch3, none with
v0, v1, hand14, lean_v2, derived or the sealed 72.
