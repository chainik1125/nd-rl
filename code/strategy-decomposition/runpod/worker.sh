#!/usr/bin/env bash
# Run one seed's arms on its allocated pod, copy results and terminate that pod.
# Usage: worker.sh SEED [--replay-only] [--resume] [--arms holdout,full|replay]
#   --replay-only  the experiment includes the replay-only control (configuration, recorded in config.json)
#   --arms         which arms THIS pod runs (default: all of the experiment's arms). A pod that runs only the
#                  replay arm writes to .../s<seed>-replay and reads the holdout pod's round files from .../s<seed>.
#   --resume       restore this pod's earlier results from the bucket first; a replay-only pod also fetches the
#                  holdout Stage-1 checkpoint, the round-0 readouts, gate.json and config.json from .../s<seed>.
set -euo pipefail
seed=${1:?usage: worker.sh SEED [--replay-only] [--resume] [--arms holdout,full|replay]}
shift
[[ $seed =~ ^[012]$ ]] || exit 2
replay=(); resume=0; arms=""
while (( $# )); do
    case "$1" in
        --replay-only) replay=(--replay-only); shift ;;
        --resume) resume=1; shift ;;
        --arms) arms=${2:?--arms needs a value}; shift 2 ;;
        *) exit 2 ;;
    esac
done
suffix=""
if [[ $arms == replay ]]; then suffix="-replay"; fi
bundle=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$bundle"
# SSH shells may not inherit the environment RunPod set on PID 1.
while IFS= read -r -d '' item; do
    case "$item" in CHAIN_USD_PER_HOUR=*|HF_TOKEN=*|ND_BUCKET=*|ND_SESSION=*|ND_DEADLINE=*|RUNPOD_POD_ID=*|RUNPOD_API_KEY=*)
        key=${item%%=*}
        [[ -n ${!key:-} ]] || export "$item"
    esac
done </proc/1/environ
: "${RUNPOD_POD_ID:?}" "${RUNPOD_API_KEY:?}" "${HF_TOKEN:?}" "${ND_SESSION:?}" "${ND_DEADLINE:?}" "${ND_BUCKET:?}"
[[ $ND_SESSION =~ ^[a-zA-Z0-9_-]+$ && $ND_BUCKET == hf://buckets/* ]] || exit 2
export PATH="$HOME/.cache/nd-rl/chain-tools/bin:$HOME/.elan/bin:$HOME/.local/bin:$PATH"
export CHAIN_HOLDOUT_URI="${ND_BUCKET%/}/chain-recovery/$ND_SESSION/s$seed"
export CHAIN_RESULTS_URI="$CHAIN_HOLDOUT_URI$suffix"
export CHAIN_BUNDLE_SHA256=$(sha256sum SHA256SUMS | cut -d' ' -f1)
# Fewer fragmentation failures in the long sampling loops (the A40 runs close to its 44 GB).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CHAIN_RESUME=$resume CHAIN_ARMS=$arms CHAIN_SEED=$seed
out="/workspace/chain-recovery/runs/$ND_SESSION/s$seed$suffix"
mkdir -p "$out"
exec 9>"$out/.supervisor.lock"
flock -n 9 || { echo 'paired seed already running' >&2; exit 1; }
# Reserve time for a bounded final sync and termination before the absolute deadline.
deadline=$(date -u -d "$ND_DEADLINE" +%s)
budget=$((deadline - $(date +%s) - 240))
started=$(date +%s)
finish() {
    rc=$?
    trap - EXIT
    set +e
    printf '%s exit=%s\n' "$(date -u +%FT%TZ)" "$rc" > "$out/worker.status"
    printf 'elapsed_gpu_seconds=%s\n' "$(( $(date +%s) - started ))" >> "$out/worker.status"
    uploaded=0
    for attempt in 1 2 3; do
        timeout -k 2 55 hf buckets sync "$out" "$CHAIN_RESULTS_URI" --format quiet && { uploaded=1; break; }
    done
    (( uploaded )) || { echo 'Final upload failed; earlier completed readouts were synced.' >&2; rc=1; }
    # Only the pod ID injected into this worker is eligible for termination.
    python3 - <<'PY'
import json, os, time, urllib.parse, urllib.request
url = "https://api.runpod.io/graphql?" + urllib.parse.urlencode({"api_key": os.environ["RUNPOD_API_KEY"]})
pod_literal = json.dumps(os.environ["RUNPOD_POD_ID"])
query = "mutation { podTerminate(input: {podId: " + pod_literal + "}) }"
body = json.dumps({"query": query}).encode()
for attempt in range(3):
    try:
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            result = json.load(resp)
        if "podTerminate" in (result.get("data") or {}) and not result.get("errors"):
            break
    except (OSError, ValueError):
        pass
    time.sleep(2)
else:
    raise SystemExit("Self-termination failed. Remove this pod with the laptop harness.")
PY
    term=$?
    (( term == 0 )) || rc=1
    exit "$rc"
}
trap finish EXIT
(( budget > 0 )) || exit 1
sha256sum -c --quiet SHA256SUMS
export ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0
# Both setup and the training subtree are bounded by the same absolute deadline.
timeout -k 15 "${budget}s" bash -ec '
    bash code/strategy-decomposition/runpod/setup.sh
    out=$1; shift
    if [[ $CHAIN_RESUME == 1 ]]; then
        # Restore this pod'"'"'s own earlier results (no-op for a fresh folder); run_chain.py skips completed steps.
        hf buckets sync "$CHAIN_RESULTS_URI" "$out" --format quiet
        if [[ $CHAIN_ARMS == replay ]]; then
            # The replay arm starts from the holdout Stage-1 checkpoint and reuses the round-0 readouts and gate.
            mkdir -p "$out/ckpts"
            for f in config.json gate.json panel_full_s${CHAIN_SEED}_r0.summary.json panel_holdout_s${CHAIN_SEED}_r0.summary.json \
                     ckpts/stage1_holdout_s${CHAIN_SEED}.pt ckpts/stage1_holdout_s${CHAIN_SEED}.pt.args.json \
                     ckpts/stage1_holdout_s${CHAIN_SEED}.pt.exposure.json ckpts/stage1_holdout_s${CHAIN_SEED}.pt.upload.json; do
                [[ -e $out/$f ]] || hf buckets cp "$CHAIN_HOLDOUT_URI/$f" "$out/$f" --format quiet
            done
        fi
    fi
    armflag=()
    [[ -n $CHAIN_ARMS ]] && armflag=(--arms "$CHAIN_ARMS")
    exec python3 -u code/strategy-decomposition/run_chain.py --fork "$PWD/fork" \
        --inputs "$PWD/inputs" --out "$out" --seed "$CHAIN_SEED" "${armflag[@]}" "$@"
' chain-worker "$out" "${replay[@]}" >>"$out/worker.log" 2>&1
