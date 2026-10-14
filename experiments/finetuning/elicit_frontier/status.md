# status: elicit_frontier

2026-10-13 proposal written after reading the NeurIPS 2025 paper; streams (256/128/128, Lean-judged, audited) built for
seeds 0–2; runner `code/finetuning/lora_frontier.py`, kernel `kaggle/frontier_kernel.py`, local judge
`code/finetuning/judge_samples.py` written; laptop smoke tests in progress. Not launched on Kaggle.
2026-10-14 laptop dry run of the kernel in smoke mode: DONE (1 point, 2 lrs, best-lr pick, edge flag, 8 samples; 16 min on CPU).
2026-10-14 committed 0cccbd7; dataset cyulater123/nd-rl-code-streams version 2 ready: one code snapshot (nd-rl-code-0cccbd7, 897 files) + streams/ + streams_frontier/s0-s2 (12 files). Ready to launch: kaggle kernels push -p experiments/finetuning/elicit_frontier/kaggle (Charles).
2026-10-14 metadata recheck: frontier manifests now carry the Lean re-judge block (Lean 4.35.0, 1,536/1,536 accepted, 0 ND disagreements); builder records lean_version from now on.
2026-10-14 resume workflow added (kaggle_resume/ attaches the first run's output; finished points restored and skipped, partial points retrain their best lr). Local tests: finished point skipped, DONE in 30 s; partial point retrained once and sampled, DONE.
