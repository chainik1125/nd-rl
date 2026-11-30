# chain-choice — status

- 2026-11-30: panel (64 groups, 256 prompts), bundle `cc-r5-1.tar` (SHA-256 `a29cc766…`) and launcher registered in commit `5948eb83`. First launch attempt stopped at the catalog read (DNS failure); no pod, no spend.
- 2026-11-30T16:06:58Z: launch with Charles's go. Pre-launch checks: bundle checksum OK, input manifest matches, `test_chain_choice.py` 9 passed, `runpodctl pod list` empty, bucket reachable with the `.env` token. The catalog lists no `NVIDIA A100 80GB PCIe` (the registered default); the run uses `NVIDIA A100-SXM4-80GB` at a Secure quote of $2.19/h, inside the $2.50/h ceiling. Caps unchanged: 4 GPU-hours or $10 from pod creation through termination. Exact command, from the repository root with `.env` exported so the final pull can read the bucket:

  ```bash
  set -a; . ./.env; set +a
  nohup code/.venv/bin/python -u code/strategy-decomposition/runpod/chain_choice_launch.py run --max-hourly-rate 2.50 --gpu "NVIDIA A100-SXM4-80GB" \
    > experiments/strategy-decomposition/chain-choice/artifacts/launcher.log 2>&1 </dev/null &
  disown
  ```

RUNNING (launch pending)
