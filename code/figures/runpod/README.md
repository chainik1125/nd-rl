# Runpod wiring for the `figures` workstream (self-sufficient pods)

Written 2026-10-31 from the textbook-problem runbook (`code/textbook_problem/runpod/`), which is authenticated but has
never run on a real pod. **Nothing here has run on a pod yet**: session A's first job is the smoke test in `remote_setup.sh`.
Plan and budget: `docs/figures/plan.md` → the Claude Doc.

## What "self-sufficient" means

1. **Results leave the pod as they are produced.** `pod_worker.py` uploads every finished job folder to a private HF
   bucket (`hf://buckets/cyu-later/nd-figures/<session>/<job>/`) with `hf buckets sync`. A laptop asleep, or a balance
   that hits $0 (Runpod then stops every pod and deletes pods without a network volume), loses at most the job in flight.
   **textbook72 rows are never uploaded** (sealed set): score them only in a watched session and pull them over SSH.
2. **The pod stops itself.** The worker's last act on DONE is `runpodctl pod remove $RUNPOD_POD_ID` (fallback `pod stop`),
   which Runpod's docs sanction from inside a pod.
3. **A hard cap needs no one awake.** Runpod has no create-time deadline. `--terminate-after` / `--stop-after` were
   never enforced by the backend and were removed in runpodctl 2.12.0 (Runpod's pod-loop guide; checked 2026-11-28
   against the 3.1.1 help, the 3.0.1 and 3.1.1 source, and the REST v2 create body, which has no such field). The cap
   is an on-pod watchdog: `up.sh` puts `ND_DEADLINE` (2 × the estimate, UTC) in the pod's env, and the session's
   finisher terminates the pod at that time with the pod-scoped key whether or not the chain is done (`finish_F.sh`).
4. **No secret crosses SSH or touches the pod's disk.** The HF token and a dedicated Runpod API key are Runpod Secrets,
   referenced in the pod's `--env` as `{{ RUNPOD_SECRET_HF_TOKEN_FIG }}` / `{{ RUNPOD_SECRET_RUNPOD_KEY_FIG }}`. They reach
   PID 1 only (not SSH shells), so remote scripts read them from `/proc/1/environ` via `remote_env.sh`.
   `ND_OFFLINE=1` is set everywhere so Dan's `record.py` never tries to publish to *his* bucket.

## One-time prerequisites (Charles, before session A)

- Add Runpod credit (plan: ~$20). Balance was $0.00 on 2026-10-31; spend limit $80.
- runpodctl 3.1.1 is installed (2026-11-28, sha256-verified; the previous binary is `~/.local/bin/runpodctl-2.15.0.bak`).
  No release has a working time cap; see item 3.
- Create a **dedicated** Runpod API key (console → Settings → API keys) and store both secrets on Runpod
  (console → Secrets, or the MCP `create-secret`): `HF_TOKEN_FIG` (the fine-grained HF token of user `cyu-later`) and
  `RUNPOD_KEY_FIG` (the dedicated key). Revoke `RUNPOD_KEY_FIG` when the workstream ends.
- Create the private bucket: `hf buckets create nd-figures --private` (the existing `cyu-later/nd-rl` bucket is **public**;
  do not use it). `remote_setup.sh` does a write probe with the token; if it fails, the token needs a bucket-write scope.
- Build the inputs the harness needs: `data/figures/inputs/{v0,v1,hand14,batch3,lean_v2,batch4,fast128}.jsonl`
  (copies of the eval_dan inputs + the frozen fast subset) and a manifest per session in
  `experiments/figures/manifests/<session>.jsonl` (format in `pod_worker.py`).

## The loop (run from anywhere; every script takes absolute paths)

```
sh code/figures/runpod/up.sh A 1.5                     # session A, estimate 1.5 h -> cap 3 h; prints the pod id, logs the start
sh code/figures/runpod/push.sh <pod> A [--with-t72]    # fork code, code/figures, inputs, manifest A
sh code/figures/runpod/setup.sh <pod>                  # Lean 4.35.0, deps, runpodctl, 17 ckpts (md5-checked), bucket probe, smoke, throughput probe
sh code/figures/runpod/run.sh <pod> A                  # detached worker; uploads each job; removes the pod on DONE
sh code/figures/runpod/pull.sh A                       # any time, any machine: bucket -> ~/.cache/nd-rl/figures/A/
sh code/figures/runpod/down.sh <pod>                   # backstop only: remove + spend.md line (the worker normally did it)
sh code/figures/runpod/watch.sh <pod> A                # optional, watched sessions (textbook72): pulls over SSH + down on DONE
```

Rules (CLAUDE.md): one pod per session; never touch pods we did not start; `runpodctl pod list` must be empty at the end
of the day; every session in `docs/figures/spend.md`.
