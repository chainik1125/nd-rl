# chain-choice — status

- 2026-11-30: panel (64 groups, 256 prompts), bundle `cc-r5-1.tar` (SHA-256 `a29cc766…`) and launcher registered in commit `5948eb83`. First launch attempt stopped at the catalog read (DNS failure); no pod, no spend.
- 2026-11-30T16:06:58Z: launch with Charles's go. Pre-launch checks: bundle checksum OK, input manifest matches, `test_chain_choice.py` 9 passed, `runpodctl pod list` empty, bucket reachable with the `.env` token. The catalog lists no `NVIDIA A100 80GB PCIe` (the registered default); the run uses `NVIDIA A100-SXM4-80GB` at a Secure quote of $2.19/h, inside the $2.50/h ceiling. Caps unchanged: 4 GPU-hours or $10 from pod creation through termination. Exact command, from the repository root with `.env` exported so the final pull can read the bucket:

  ```bash
  set -a; . ./.env; set +a
  nohup code/.venv/bin/python -u code/strategy-decomposition/runpod/chain_choice_launch.py run --max-hourly-rate 2.50 --gpu "NVIDIA A100-SXM4-80GB" \
    > experiments/strategy-decomposition/chain-choice/artifacts/launcher.log 2>&1 </dev/null &
  disown
  ```

- 2026-11-30T16:07:01Z: pod `r1y2bjt9ghblg5` created (`nd-cc-r5-1-3dcc30bcacf9666b`), hard deadline 2026-11-30T20:07:00Z; laptop supervisor PID 17480, log in `artifacts/launcher.log`, ledger in `artifacts/launcher.json`.

- 2026-11-30T16:17:12Z: attempt 1 failed before the worker started. Pod `r1y2bjt9ghblg5` was still `initializing` (no container reported) when the launcher's 10-minute boot limit expired; the launcher deleted it and confirmed removal (`pod not found`, `runpodctl pod list` empty). Nothing reached the bucket; no readout ran. Elapsed bound 0.170 h at $2.19/h ≈ $0.37, counted against the caps.
- Retry: the laptop launcher's boot limit is raised from 600 s to 1200 s (laptop-side only; the frozen bundle `a29cc766…` is reused unchanged, so its packed copy of the launcher keeps the old value and is never executed). Command: the one above with `--retry` appended and the log appended to (`>>`).

- 2026-11-30T16:21:20Z: attempt 2 (pod `isczub99uxcz8v`) stopped by hand after 3 minutes, before any worker started. Cause of both failures found: `runpodctl ssh info` kept answering `initializing` while `runpodctl pod get` already listed the pod as running with an SSH address (the runpodctl 3.1.1 lag seen on 2026-11-29); a manual SSH to that address worked and showed the A100 80 GB and all three required environment variables. The launcher waited only on `ssh info`. Fix, laptop-side only: fall back to the `ssh` block of `pod get`. The supervisor (PID 19035) was stopped and `cleanup` confirmed the pod's removal. Elapsed bound 0.054 h ≈ $0.12. Attempts 1–2 together ≈ 0.22 h, ≈ $0.49 against the caps.
- Attempt 3: same command with `--retry`, same frozen bundle.

- 2026-11-30T16:21:36Z: attempt 3, pod `cvlh3c4247ara3` (A100-SXM4-80GB, $2.19/h), hard deadline 2026-11-30T20:08:08Z. Bundle verified on the pod (`bundle.tar: OK`), worker started, first readout `s0/stage1/choices.jsonl` in the bucket at 16:23:42Z. Laptop supervisor PID 19747.

- 2026-11-30T16:28:33Z: run complete. Worker exit 0 (`worker.status`, 16:28:29Z); all 18 readouts (9 checkpoints × choices + proofs) have completion markers; pod `cvlh3c4247ara3` confirmed terminated and `runpodctl pod list` is empty. Environment: Lean 4.36.0 (commit 611c117b), Python 3.12.3, torch 2.8.0+cu128, A100-SXM4-80GB. Results in `hf://buckets/cyu-later/nd-figures/chain-choice/cc-r5-1/`, mirrored to `~/.cache/nd-rl/chain-choice/cc-r5-1/`. Elapsed bounds over three attempts: 0.170 + 0.054 + 0.116 = 0.340 h at $2.19/h ≈ $0.74 (console figures still to be reconciled in `spend.md`). Not yet done: `summarize`, reading ≥ 20 raw samples, reviewer recount, `summary.json`, `results.md`.

### Premise-count diagnostic

All 256 frozen prompts have five premises. A recount from the theorem statements found zero prompts with more than three premises in the full K12 corpus (155,000), the Stage-1 holdout (152,085), or the RL pool (4,495). All 256 original chain-recovery prompts have three. In the seed-1 expert round-5 free readout, 7,635 of 8,192 attempts ended after a single action with `PR position`. Each tried to restate `h3` before `h1`. These counts describe one checkpoint. The forced-choice readout supplies all five declarations and therefore reaches the decision, but in a state outside the training premise-count range. Premise count, branch distractors and formula structure change together across the panels, so this comparison does not isolate their individual effects. [Design and training sources](../../../docs/strategy-decomposition/log.md#2026-11-30-1700-utc--cc-r5-1-the-panel-has-more-premises-than-any-training-problem)

DONE 2026-11-30T16:28:33Z
