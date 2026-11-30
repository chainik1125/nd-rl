#!/usr/bin/env bash
# Run a single paired seed on its allocated pod, copy results and terminate that pod.
set -euo pipefail
seed=${1:?usage: worker.sh SEED [--replay-only] [--resume]}
shift
[[ $seed =~ ^[012]$ ]] || exit 2
replay=(); resume=0
for flag in "$@"; do
    case "$flag" in --replay-only) replay=(--replay-only);; --resume) resume=1;; *) exit 2;; esac
done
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
export CHAIN_RESULTS_URI="${ND_BUCKET%/}/chain-recovery/$ND_SESSION/s$seed"
export CHAIN_BUNDLE_SHA256=$(sha256sum SHA256SUMS | cut -d' ' -f1)
# Fewer fragmentation failures in the long sampling loops (the A40 runs close to its 44 GB).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
out="/workspace/chain-recovery/runs/$ND_SESSION/s$seed"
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
    # --resume: restore the earlier results of this seed from the bucket; run_chain.py skips completed steps.
    if [[ $3 == 1 ]]; then hf buckets sync "$CHAIN_RESULTS_URI" "$1" --format quiet; fi
    exec python3 -u code/strategy-decomposition/run_chain.py --fork "$PWD/fork" \
        --inputs "$PWD/inputs" --out "$1" --seed "$2" "${@:4}"
' chain-worker "$out" "$seed" "$resume" "${replay[@]}" >>"$out/worker.log" 2>&1
