---
written_on: 2026-11-30
---

# Running the chain-choice evaluation

The laptop has a frozen panel, its nine checkpoint hashes and an evaluation-only bundle for `cc-r5-1`. Run commands from the repository root on `charles/main`. The proposed GPU is one A100 80 GB PCIe. The command uses $2.50/hour as a ceiling. At launch the supervisor reads the Secure Cloud quote, then checks the allocated pod's rate. Prior attempts count against the same 4 GPU-hour and $10 limits. [Frozen input manifest](data-manifest.json) · [Study design and output layout](proposal.md#results-storage)

## Local preparation

The panel is in `experiments/strategy-decomposition/chain-choice/artifacts/inputs/`. To reproduce the bundle on a fresh laptop, restore the original K12 corpus, the chain-recovery preparation files, Dan's fork checkout and the local `cr-k12drop-1` checkpoint cache. The builder checks the reference sets including the sealed 72 and needs the pinned Lean 4.36.0 toolchain. The following build commands take fresh output paths. On the prepared laptop, start at the checksum check.

```bash
P=code/.venv/bin/python
S=code/strategy-decomposition
E=experiments/strategy-decomposition/chain-choice
"$P" "$S/chain_choice_panel.py" "$E/artifacts/inputs"
cmp "$E/data-manifest.json" "$E/artifacts/inputs/manifest.json"
"$P" "$S/runpod/chain_choice_bundle.py" "$E/artifacts/cc-r5-1.tar"
```

```bash
shasum -a 256 -c experiments/strategy-decomposition/chain-choice/bundle.sha256
code/.venv/bin/python -m pytest -q code/tests/test_chain_choice.py
code/.venv/bin/python code/strategy-decomposition/runpod/chain_choice_launch.py plan --max-hourly-rate 2.50
```

The tarball contains the evaluation programs, the nine frozen weights and the pinned fork's Python sources. Each checkpoint has two readouts. The first scores both legal actions from the reference state and checks the batched result against independent next-token calculations. The second samples unconstrained proofs, obtains Lean verdicts, labels the first inference and traces its use in the final proof. Each completed readout has a marker with file hashes.

## Paid run

Commit the proposal, frozen configuration, scripts and launch command before the scientific run, following the repository's registration convention. The laptop needs `runpodctl`, working RunPod SSH credentials, and a Hugging Face CLI login with access to the private bucket. The pod uses the existing `NDRL_SECRET` RunPod secret for bucket access. Keep the laptop supervisor running through termination confirmation. Start it detached with the following command in bash or zsh.

```bash
nohup code/.venv/bin/python -u code/strategy-decomposition/runpod/chain_choice_launch.py run --max-hourly-rate 2.50 \
  > experiments/strategy-decomposition/chain-choice/artifacts/launcher.log 2>&1 </dev/null &
disown
```

The launcher records the new pod ID in `artifacts/launcher.json`, verifies the bundle transfer, and starts a detached worker with an absolute deadline. Each readout syncs to `hf://buckets/cyu-later/nd-figures/chain-choice/cc-r5-1/`. The worker attempts a bounded final sync and terminates its own pod. The laptop verifies termination, pulls the results and checks the worker's exit status. Preserve the launcher ledger to retain ownership and cumulative spend across retries.

If the launcher was interrupted, the `cleanup` command terminates the pod recorded as outstanding for this experiment and verifies its removal. `pull` refreshes the local mirror independently. After an incomplete run with confirmed termination, `run --max-hourly-rate 2.50 --retry` uses the same bundle and the remaining budget. Completed readouts are validated and reused.

## Local analysis

```bash
code/.venv/bin/python code/strategy-decomposition/runpod/chain_choice_launch.py pull
code/.venv/bin/python code/strategy-decomposition/chain_choice.py summarize "$HOME/.cache/nd-rl/chain-choice/cc-r5-1"
```

Review the raw samples and independently recount the reported numbers. Then publish the reviewed summary with the following command and write the interpretation in `results.md`.

```bash
code/.venv/bin/hf buckets cp "$HOME/.cache/nd-rl/chain-choice/cc-r5-1/summary.json" \
  hf://buckets/cyu-later/nd-figures/chain-choice/cc-r5-1/summary.json
```
