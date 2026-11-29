---
written_on: 2026-11-18
written_by: agent:codex
---

# Reproducing the synthetic pilot

The 2,816-row synthetic pools were prepared to test generation, filtering and evaluation. The [current proposal](../../experiments/strategy-decomposition/chain-recovery/proposal.md) specifies separate K12 training pools and the replay audit.

The [builder](../../code/strategy-decomposition/build.py) uses the [generator catalogue](../../code/strategy-decomposition/generators.py) to construct paired pools.

From the repository root, with the Python environment, Lean installation and local audit datasets used by the textbook checker available, run

```sh
code/.venv/bin/python code/strategy-decomposition/build.py \
  --holdout forward_chain --per-family 8 --seed 0 \
  --out experiments/strategy-decomposition/chain-recovery/artifacts/chain-smoke
```

Use a fresh output directory. Run with `--help` to list the choices. The quota is per generator in each of the full, RL and evaluation splits. The ablated pool retains clean full-arm rows and refills removed rows from clean generators of the closest available proof length. Fixed seed and quota preserve the full, RL and evaluation splits across holdout choices.

| Output | Use |
| --- | --- |
| `full.jsonl`, `drop.jsonl` | Paired supervised pools, including prompt, proof, theorem key and generator annotations |
| `rl.jsonl` | Shared RL targets with opaque name, prompt, theorem, canonical key and reference length |
| `eval.jsonl` | Disjoint evaluation prompts with family and reference proofs for offline analysis |
| `manifest.json` | Input settings, audit set names, rejection count, output hashes, generator, exposure, length and rule counts, and Lean version |

All certificates pass through the pinned Lean renderer and checker before export. For the synthetic pilot’s original catalogue, apply the repo's Lean judge first and pass each accepted ND body to `generators.strategies(proof, used_only=True)` to measure use of the operational signatures. For the K12 experiment, use the [six-family detector](../../code/strategy-decomposition/proof_methods.py) on accepted certificates and check `("apply", "apply") in plan.composition_types(used_only=True)`. Use `plan.application_roles(used_only=True)` for the role breakdown. Set `used_only=False` for written training exposure. Run `proof_methods.py --compositions data/pretrain_data/dan/train_k12.jsonl.gz` with the repository Python to reproduce the composition counts.

To reproduce the K12 token-length tables, run from the repository root with Dan’s fork on the Python path.

```sh
PYTHONPATH="$HOME/.cache/nd-rl/fork_dan" code/.venv/bin/python code/strategy-decomposition/token_lengths.py data/pretrain_data/dan/train_k12.jsonl.gz
```

## Reproducing the chain-recovery inputs (2026-11-28)

Check the pinned proof-state environment, then run the scorer’s self-checks.

```sh
bash code/strategy-decomposition/pinned/fetch.sh --verify
code/.venv/bin/python code/strategy-decomposition/score.py --demo
code/.venv/bin/python code/strategy-decomposition/score.py --k12 data/pretrain_data/dan/train_k12.jsonl.gz
```

Build the dropped-chain holdout pool (K12 minus every row with a written Apply → Apply chain; nothing added), the frozen replay draws and the panel. The output directory must not exist. Decided 2026-11-29: drop only; the earlier replacement/matching machinery and its candidate pools were removed.

```sh
code/.venv/bin/python code/strategy-decomposition/build_chain_recovery.py \
  --k12 data/pretrain_data/dan/train_k12.jsonl.gz \
  --out experiments/strategy-decomposition/chain-recovery/artifacts/k12-drop-s0
```

Score saved attempts (records with `set`, `name`, `base`, `steps[*].act`, plus a `.lean.json` verdict file beside each) against the file that maps names to prompts:

```sh
code/.venv/bin/python code/strategy-decomposition/score.py --rollouts ROLLOUT_DIR --names PANEL_OR_TARGETS.jsonl
```

## Pod harness for chain-recovery (2026-11-28/29)

Laptop side (`code/strategy-decomposition/runpod/`; all take absolute paths, source `code/figures/runpod/common.sh` for `.env`, the private bucket and `runpodctl ssh info`):

```sh
ART=experiments/strategy-decomposition/chain-recovery/artifacts/k12-drop-s0
code/.venv/bin/python code/strategy-decomposition/runpod/bundle.py "$ART/pod-bundle"      # 1.0 GB, 266 files, SHA256SUMS; fork *.py at the pinned commit + inputs + Dan's 27 control checkpoints with control.json; no textbook rows
POD_ID=$(sh code/strategy-decomposition/runpod/up.sh "$SESSION" "$SEED" 22)              # pod nd-cr-<session>-s<seed>; env: HF_TOKEN={{ RUNPOD_SECRET_NDRL_SECRET }}, ND_SESSION, ND_BUCKET, ND_DEADLINE (2 x 22 h), CHAIN_USD_PER_HOUR; START line in docs/strategy-decomposition/spend.md; --dry-run prints the command
bash code/strategy-decomposition/runpod/push.sh "$POD_ID" "$ART/pod-bundle"               # rsync + hash check; prints $BUNDLE on the pod
sh code/strategy-decomposition/runpod/pull.sh "$SESSION"                                  # bucket -> ~/.cache/nd-rl/chain-recovery/<session>/{s0,s1,s2,smoke}
sh code/strategy-decomposition/runpod/down.sh "$POD_ID"                                   # backstop only for pods with a START line; END spend line
```

Pod side, from `$BUNDLE`: `bash code/strategy-decomposition/runpod/smoke.sh` (≈ 10 min: env import from PID 1, hashes, setup, 60-s Stage-1 through `train_driver.py`, k = 2 panel readout through `state_visit.py` + `panel_report.py`, one bucket sync, a read of the pod through the pod-scoped key; terminates nothing), then `nohup bash code/strategy-decomposition/runpod/worker.sh SEED [--replay-only] > /workspace/chain-seedSEED.log 2>&1 < /dev/null &`. The worker's termination uses `RUNPOD_API_KEY`, the pod-scoped key Runpod injects into every pod (figures session D, 2026-11-01); the only credential supplied is the Hugging Face token through the Runpod Secret `NDRL_SECRET`. Runpod has no create-time deadline (`--terminate-after` never worked; removed in runpodctl 2.12.0): `ND_DEADLINE` is enforced on the pod by `worker.sh`'s `timeout` and its finisher.
