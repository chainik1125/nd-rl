---
written_on: 2026-12-01
written_by: agent:claude
---

# Running the any-order chain-choice evaluation (`cc-r5-anyorder-1`)

One A100 80 GB pod, the nine frozen `cc-r5-1` checkpoints, the same 256 prompts, free proofs only. The two-candidate scores are reused from `cc-r5-1` (its nine `choices.jsonl` readouts and their completion markers travel inside the bundle and are verified against the frozen manifest on the pod). Commands run from the repository root on `charles/main`. [Proposal](proposal.md) · [Frozen manifest](data-manifest.json) · [Parent launch notes](../chain-choice/launch.md)

## What the evaluator changes

`code/strategy-decomposition/chain_choice_anyorder.py` subclasses the pinned environment at run time (no pinned file is edited): a premise may be declared once, at top level, before the first inference, in any order; every other rule is the pinned one. The sampler is `state_visit.cmd_sample` re-implemented with that environment and the same job order, name offsets, batch layout and sampling seeds, so attempt `k` of a prompt draws the name offset it drew in `cc-r5-1`. Lean 4.36.0 judges the literal generated text against the original theorem. The ND certificate for the strategy labels comes from the pinned inverse parser after the premise citations are renamed into declaration order; the premise each certificate line stands for is read off the declaration order kept with the attempt, so the intended chain is credited only when the useful first implication's result feeds the correct second implication on a live path.

## Local preparation (done 2026-12-01, before registration)

```bash
P=code/.venv/bin/python
S=code/strategy-decomposition
E=experiments/strategy-decomposition/chain-choice-any-order
"$P" "$S/chain_choice_anyorder.py" freeze --inputs "$E/artifacts/inputs"     # panel, 9 choice readouts, manifest
cmp "$E/data-manifest.json" "$E/artifacts/inputs/manifest.json"
(cd code && ND_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_chain_choice_anyorder.py tests/test_chain_choice.py)
ND_OFFLINE=1 "$P" "$S/chain_choice_anyorder.py" smoke --inputs "$E/artifacts/inputs" \
  --cache ~/.cache/nd-rl/chain-recovery/cr-k12drop-1 --fork ~/.cache/nd-rl/fork_dan \
  --out "$E/artifacts/smoke" --cell s1/expert-r5 --prompts 3 --k 4 --device cpu
"$P" "$S/runpod/chain_choice_bundle.py" "$E/artifacts/cc-r5-anyorder-1.tar" --inputs "$E/artifacts/inputs"
shasum -a 256 -c "$E/bundle.sha256"
```

The fixtures in `code/tests/test_chain_choice_anyorder.py` exercise an out-of-order intended chain (full and partial declaration orders; credited; Lean accepts), an opposite-branch start followed by the useful chain (detour), a dead chain and a valid alternative route (no chain credit; Lean accepts), a duplicate declaration, a late and an out-of-range declaration (refused), and a mistyped premise copy (no label; Lean rejects). The smoke run samples a few attempts from a real checkpoint on CPU through sampling, Lean and labelling.

## Paid run

Caps from the proposal: 1 GPU-hour or US$2.50, whichever comes first, from pod creation through termination, across retries. GPU: `NVIDIA A100-SXM4-80GB` at the Secure quote (the PCIe card was out of stock on 2026-11-30), ceiling $2.50/h.

```bash
set -a; . ./.env; set +a
E=experiments/strategy-decomposition/chain-choice-any-order
code/.venv/bin/python code/strategy-decomposition/runpod/chain_choice_launch.py plan \
  --run-id cc-r5-anyorder-1 --experiment chain-choice-any-order --max-hours 1 --max-usd 2.50 \
  --max-hourly-rate 2.50 --gpu "NVIDIA A100-SXM4-80GB"
nohup code/.venv/bin/python -u code/strategy-decomposition/runpod/chain_choice_launch.py run \
  --run-id cc-r5-anyorder-1 --experiment chain-choice-any-order --max-hours 1 --max-usd 2.50 \
  --max-hourly-rate 2.50 --gpu "NVIDIA A100-SXM4-80GB" \
  > "$E/artifacts/launcher.log" 2>&1 </dev/null &
disown
```

The launcher records the pod in `artifacts/launcher.json`, appends START and END lines to `docs/strategy-decomposition/spend.md`, verifies the bundle on the pod, starts the detached worker with the absolute deadline, and confirms termination. The worker reads `evaluator` and `phases` from `inputs/manifest.json` (`chain_choice_anyorder.py`, proofs only) and syncs each completed cell to `hf://buckets/cyu-later/nd-figures/chain-choice/cc-r5-anyorder-1/`. `cleanup` and `run --retry` work as for the parent, with the same `--run-id` and `--experiment` flags.

## Local analysis

```bash
code/.venv/bin/python code/strategy-decomposition/runpod/chain_choice_launch.py pull --run-id cc-r5-anyorder-1 --experiment chain-choice-any-order
code/.venv/bin/python code/strategy-decomposition/chain_choice_anyorder.py summarize ~/.cache/nd-rl/chain-choice/cc-r5-anyorder-1
code/.venv/bin/python code/strategy-decomposition/chain_choice_anyorder.py compare --run ~/.cache/nd-rl/chain-choice/cc-r5-anyorder-1
```

Then read at least 20 raw traces, obtain the independent recount, publish `summary.json` and `comparison.json` to the bucket root, and write `results.md` beside the proposal.
