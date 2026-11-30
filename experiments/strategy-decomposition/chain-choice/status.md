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

RUNNING (retry pending)
