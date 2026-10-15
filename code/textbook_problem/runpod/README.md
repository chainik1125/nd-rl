# Runpod runbook for the textbook-problem evaluations

Set up 2026-10-14 (nothing created on the account yet). Dan's `state_eval.py` on a GPU pod, for
runs the laptop CPU would take many hours on (pass@256 of `eval_dan_r16`: ≈ 8.7 h on the laptop).

## What is already set up (once per machine)

- `runpodctl` 2.15.0 at `~/.local/bin/runpodctl` (release binary, sha256 verified against the
  release checksums). `runpodctl user` works from any directory: the API key is saved in
  `~/.runpod/config.toml` (mode 600) and also lives in the repo's gitignored `.env` as
  `RUNPOD_API_KEY`. Never print or commit it.
- The Runpod MCP tools in Claude Code use the same key (list pods, billing, create/stop pods).
- SSH keys on the account: the laptop's `~/.ssh/id_ed25519` (ed25519) and the one `runpodctl
  doctor` generated at `~/.runpod/ssh/runpodctl-ssh-key` (rsa). Either is injected into a pod
  at boot; `runpodctl ssh info <pod>` names the one to use.
- **Account balance is $0.00 (spend limit $80).** A pod cannot start until credit is added at
  https://console.runpod.io (Billing). The plan names no budget: adding credit and every pod
  launch is Charles's call, recorded in `docs/textbook-problem/spend.md`.

## Choice of machine

The evaluator's time goes into the Python step environment and the Lean checks (CPU), with the
model's sampling waves on the GPU, so the pod wants many vCPUs more than a big GPU. Dan ran on
A40s. Catalog on 2026-10-14 (`runpodctl gpu list`): A40 48 GB secure $0.59/h (CA-MTL-1, EU-SE-1
in stock); RTX 4090 community $0.34/h; L40S community $0.79/h. Default here: **A40, secure,
`runpod-torch-v280`** (`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, torch 2.8, Python 3.12).

## The loop (every script takes the pod id; run from the repo root)

```
# 0. one-time check
runpodctl user; runpodctl ssh list-keys

# 1. create (bills from here; ≈ $0.59/h)             -> prints the pod id
runpodctl pod create --name nd-eval --template-id runpod-torch-v280 --gpu-id "NVIDIA A40" \
  --cloud-type SECURE --container-disk-in-gb 30 --volume-in-gb 30 --ports "22/tcp" --ssh --wait --wait-timeout 10m
#    `--wait` returns when sshd answers. No --stop-after in runpodctl 2.15.0: stopping is manual (step 5).

# 2. push code, checkpoint, inputs                     (sh code/textbook_problem/runpod/push.sh <pod-id>)
# 3. install Lean + Python deps on the pod, verify     (sh code/textbook_problem/runpod/setup.sh <pod-id>)
# 4. launch a run detached on the pod                  (sh code/textbook_problem/runpod/run_passk.sh <pod-id> <ckpt-name> <k>)
#    poll: runpodctl ssh info <pod-id>; ssh ... 'tail -3 /workspace/out/<run>/log.txt'
# 5. pull rows back, then STOP THE POD                 (sh code/textbook_problem/runpod/pull.sh <pod-id> <run-name>)
runpodctl pod remove <pod-id>           # or `pod stop` to keep /workspace (disk still bills)
runpodctl pod list                      # must be empty when done
```

Rules (CLAUDE.md): stop every pod you started as soon as its artefacts are pulled; never touch
pods you did not start; record cost in `spend.md`. The sealed textbook72 input is copied to the
pod for scoring only and is deleted with the pod; its outputs go to the gitignored
`docs/textbook-problem/textbook72/dan_eval_r16/`.

## What `push.sh` sends

Dan's fork working tree (`~/.cache/nd-rl/fork_dan`, branch `dan` at 0c492902) without `.git`,
`artifacts/`, `data/`, `figures/` (≈ 2 MB of code), the checkpoint(s) from `~/.cache/nd-rl/dan_ckpts/`,
the seven input files of `eval_dan_best_state/inputs/` plus the textbook72 input, to
`/workspace/nd-takehome`, `/workspace/ckpts`, `/workspace/inputs`.

## Time and cost estimate (not measured on a pod yet)

Laptop k = 32: 65 min per checkpoint for all seven sets, ≈ 97 % of it in the environment + Lean.
A pod with 8–16 vCPUs and the GPU batching the sampling waves is guessed at 3–8× faster: k = 256
in 1–3 h, $1–2 on an A40. Measure it on the first run and replace this paragraph.
