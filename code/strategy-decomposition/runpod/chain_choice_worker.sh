#!/usr/bin/env bash
# One single-GPU evaluation pod. Arguments originate from the laptop launcher.
set -euo pipefail
cd "$(dirname "$0")/../../.."
run_id=${1:?run ID}
deadline=${2:?absolute unix deadline}
retry=${3:-0}
[[ $run_id =~ ^[a-z0-9-]+$ && $deadline =~ ^[0-9]+$ && $retry =~ ^[01]$ ]]
while IFS= read -r -d '' item; do
    case "$item" in HF_TOKEN=*|RUNPOD_POD_ID=*|RUNPOD_API_KEY=*)
        key=${item%%=*}
        [[ -n ${!key:-} ]] || export "$item"
    esac
done </proc/1/environ
: "${RUNPOD_POD_ID:?}" "${RUNPOD_API_KEY:?}" "${HF_TOKEN:?}"
out="/workspace/chain-choice/runs/$run_id"
uri="hf://buckets/cyu-later/nd-figures/chain-choice/$run_id"
mkdir -p "$out"
export PATH="$HOME/.cache/nd-rl/chain-tools/bin:$HOME/.elan/bin:$HOME/.local/bin:$PATH"
export ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0
finish() {
    rc=$?
    trap - EXIT
    set +e
    printf 'exit=%s\npod=%s\nutc=%s\n' "$rc" "$RUNPOD_POD_ID" "$(date -u +%FT%TZ)" > "$out/worker.status"
    for attempt in 1 2 3; do
        timeout -k 2 35 hf buckets sync "$out" "$uri" --format quiet && break
    done
    # The laptop independently confirms deletion and retries if the worker cannot reach RunPod.
    python3 - <<'PY'
import os, time, urllib.parse, urllib.request
pod = urllib.parse.quote(os.environ["RUNPOD_POD_ID"], safe="")
req = urllib.request.Request("https://api.runpod.io/v2/pods/"+pod, method="DELETE",
                             headers={"Authorization":"Bearer "+os.environ["RUNPOD_API_KEY"]})
for attempt in range(3):
    try:
        with urllib.request.urlopen(req, timeout=8):
            break
    except OSError:
        time.sleep(2)
else:
    raise SystemExit("pod termination unconfirmed")
PY
    exit "$rc"
}
trap finish EXIT
export out uri retry
# The bundle manifest names the evaluation program and its phases (defaults: the registered cc-r5-1 pair).
evaluator=$(python3 -c 'import json; print(json.load(open("inputs/manifest.json")).get("evaluator", "chain_choice.py"))')
phases=$(python3 -c 'import json; print(" ".join(json.load(open("inputs/manifest.json")).get("phases", ["choices", "proofs"])))')
[[ $evaluator =~ ^chain_choice[a-z_]*\.py$ ]]
export evaluator phases
budget=$((deadline - $(date +%s) - 180))
(( budget > 0 )) || exit 1
timeout -k 8 "$budget" bash -euo pipefail -c '
    bash code/strategy-decomposition/runpod/setup.sh
    sha256sum -c --quiet SHA256SUMS
    if [[ $retry == 1 ]]; then
        hf buckets sync "$uri" "$out" --format quiet
    fi
    for f in manifest.json panel.jsonl; do
        if [[ -e "$out/$f" ]]; then cmp "inputs/$f" "$out/$f"; fi
        cp "inputs/$f" "$out/$f"
    done
    # One record per attempt: a retry may carry a rebundled worker; the scientific inputs are compared above.
    cp SHA256SUMS "$out/bundle-$RUNPOD_POD_ID.sha256sums"
    cp SHA256SUMS "$out/bundle.sha256sums"
    {
        date -u
        lean --version
        python3 --version
        python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
    } > "$out/environment-$RUNPOD_POD_ID.txt"
    for seed in 0 1 2; do
        for arm in stage1 expert-r5 replay-r5; do
            for phase in $phases; do
                python3 -u "code/strategy-decomposition/$evaluator" evaluate \
                    --inputs inputs --cache weights --fork fork --out "$out" \
                    --cell "s$seed/$arm" --phase "$phase" --device cuda
                hf buckets sync "$out" "$uri" --format quiet
            done
        done
    done
' >>"$out/worker.log" 2>&1
