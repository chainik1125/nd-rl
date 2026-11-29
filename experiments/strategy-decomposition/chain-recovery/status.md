# chain-recovery — status

- 2026-11-28: inputs built and validated under the earlier replacement design; pinned encoder, scorer, paired-seed runner, exposure-accounting driver, panel reporter and pod harness written; 16 tests pass. Encoded-overlap audit: 0 of 2,969 target state/action pairs in the holdout or any replay draw.
- 2026-11-29 (UTC): Runpod Secret `NDRL_SECRET` (Hugging Face token) created by Charles; runpodctl 3.1.1 installed; `runpod/{up,pull,down,smoke}.sh` added.
- 2026-11-29: design revised by Charles. The holdout **drops** the 2,915 chain proofs and adds nothing (replacement/matching machinery removed); the control is Dan's existing best-cap12 model (Stage-1 and T1 ladders, seeds 0–2, read on the panel); panel k = 128; replay-only continuation included; one pod per seed. Artefacts rebuilt into `artifacts/k12-drop-s0/`.
- 2026-11-29: scripts revised to the plan: `run_chain.py` reads the control from Dan's checkpoint files (never trains it), holdout Stage-1 uses `--best_steps` = control steps, readouts use k = 128; `bundle.py` packs Dan's 27 checkpoints with `control.json` (bundle 1.0 GB); `smoke.sh` also samples Dan's Stage-1 checkpoint. 16 tests pass.
- Pre-launch checklist: commit proposal + launch config · `bundle.py` · `up.sh` + `push.sh` (1 GB) · `smoke.sh` on the pod (≈ 12 min, ≈ $0.15) · start `worker.sh` per seed.

NOT LAUNCHED (no pod created, no spend)
