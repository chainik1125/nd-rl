#!/usr/bin/env bash
# Ten-minute smoke test, run ON the pod from the pushed bundle before worker.sh: environment import, bundle hashes,
# setup (Lean 4.36.0, hf CLI, CUDA), a 60-second Stage-1 on the holdout pool through the exposure-accounting driver,
# a k=2 panel readout through the sampler, the Lean judge and the panel reporter, one bucket sync, and a read of this
# pod through the pod-scoped key, plus a k=2 readout of Dan's control Stage-1 checkpoint. Terminates nothing. Usage: bash "$BUNDLE/code/strategy-decomposition/runpod/smoke.sh"
set -euo pipefail
bundle=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$bundle"
while IFS= read -r -d '' item; do
    case "$item" in CHAIN_USD_PER_HOUR=*|HF_TOKEN=*|ND_BUCKET=*|ND_SESSION=*|ND_DEADLINE=*|RUNPOD_POD_ID=*|RUNPOD_API_KEY=*)
        key=${item%%=*}
        [[ -n ${!key:-} ]] || export "$item"
    esac
done </proc/1/environ
: "${RUNPOD_POD_ID:?}" "${RUNPOD_API_KEY:?}" "${HF_TOKEN:?}" "${ND_SESSION:?}" "${ND_DEADLINE:?}" "${ND_BUCKET:?}"
[[ $HF_TOKEN != *RUNPOD_SECRET* ]] || { echo "HF_TOKEN still holds the secret placeholder: the Runpod Secret was not substituted" >&2; exit 1; }
export PATH="$HOME/.cache/nd-rl/chain-tools/bin:$HOME/.elan/bin:$HOME/.local/bin:$PATH"
left=$(( ($(date -u -d "$ND_DEADLINE" +%s) - $(date +%s)) / 3600 ))
echo "== env ok: session $ND_SESSION, deadline $ND_DEADLINE ($left h from now), pod $RUNPOD_POD_ID"
sha256sum -c --quiet SHA256SUMS && echo "== bundle hashes ok"
export ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0
t0=$(date +%s)
bash code/strategy-decomposition/runpod/setup.sh
echo "== setup ok in $(( $(date +%s) - t0 )) s: $(lean --version); $(python3 -c 'import sys,torch;print(sys.version.split()[0], "torch", torch.__version__, torch.cuda.get_device_name(0))')"
out=/workspace/chain-recovery/runs/$ND_SESSION/smoke
mkdir -p "$out/ckpts" "$out/registry"
export DAN_FORK="$bundle/fork" ND_OFFLINE=1 ND_REGISTRY_DIR="$out/registry" ND_PANEL_SET="$bundle/inputs/panel.jsonl" \
    ND_RUN_ID="chain-recovery-smoke" ND_ARM=holdout LEAN_GATE_LOG="$out/lean_gate.jsonl"
python3 -c 'import gzip,shutil,sys; shutil.copyfileobj(gzip.open(sys.argv[1],"rb"), open(sys.argv[2],"wb"))' \
    inputs/holdout_k12.jsonl.gz "$out/holdout.jsonl"
t0=$(date +%s)
( cd fork && python3 "$bundle/code/strategy-decomposition/train_driver.py" train --recipe best --mode lean_staten --cap 12 \
    --budget_secs 60 --seed 0 --data "$out/holdout.jsonl" --heldout data/heldout.jsonl --out "$out/ckpts/smoke.pt" )
updates=$(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(d["updates"])' "$out/ckpts/smoke.pt.exposure.json")
echo "== stage-1 smoke ok in $(( $(date +%s) - t0 )) s: $updates updates, chain consumers presented $(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["chain_consumer_presentations"])' "$out/ckpts/smoke.pt.exposure.json") (must be 0)"
t0=$(date +%s)
( cd fork && python3 "$bundle/code/divergence/state_visit.py" sample --ckpt "$out/ckpts/smoke.pt" --sets panel --k 2 --temperature 1 \
    --seed 1000 --batch 2048 --max_action 256 --max_steps 48 --device cuda --out "$out/panel_smoke.jsonl" \
  && python3 "$bundle/code/divergence/state_visit.py" lean --in "$out/panel_smoke.jsonl" --out "$out/panel_smoke.jsonl.lean.json" )
python3 code/strategy-decomposition/panel_report.py score --panel inputs/panel.jsonl --rollout "$out/panel_smoke.jsonl" \
    --checkpoint "$out/ckpts/smoke.pt" --arm holdout --seed 0 --round 0 --training-rollouts 0 --updates "$updates" --k 2 \
    > "$out/panel_smoke.summary.json"
python3 - "$out/panel_smoke.summary.json" "$(( $(date +%s) - t0 ))" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"== panel readout ok in {sys.argv[2]} s (512 attempts): lean {r['lean']!r}; "
      + "; ".join(f"{g}: strategy {v['strategy_rate']:.3f} solve {v['solve_rate']:.3f}" for g, v in r["rates"].items()))
PY
ctrl=inputs/control/stage1_best12_s0_b1200.pt
ctrl_steps=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["seeds"]["0"]["stage1"]["steps"])' inputs/control/control.json)
t0=$(date +%s)
( cd fork && python3 "$bundle/code/divergence/state_visit.py" sample --ckpt "$bundle/$ctrl" --sets panel --k 2 --temperature 1 \
    --seed 1000 --batch 2048 --max_action 256 --max_steps 48 --device cuda --out "$out/panel_control_smoke.jsonl" \
  && python3 "$bundle/code/divergence/state_visit.py" lean --in "$out/panel_control_smoke.jsonl" --out "$out/panel_control_smoke.jsonl.lean.json" )
python3 code/strategy-decomposition/panel_report.py score --panel inputs/panel.jsonl --rollout "$out/panel_control_smoke.jsonl" \
    --checkpoint "$ctrl" --arm full --seed 0 --round 0 --training-rollouts 0 --updates "$ctrl_steps" --k 2 \
    > "$out/panel_control_smoke.summary.json"
python3 - "$out/panel_control_smoke.summary.json" "$(( $(date +%s) - t0 ))" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"== Dan's control Stage-1 checkpoint loads and samples ok in {sys.argv[2]} s (512 attempts): "
      + "; ".join(f"{g}: strategy {v['strategy_rate']:.3f} solve {v['solve_rate']:.3f}" for g, v in r["rates"].items()))
PY
t0=$(date +%s)
hf buckets sync "$out" "${ND_BUCKET%/}/chain-recovery/$ND_SESSION/smoke" --format quiet
echo "== bucket sync ok in $(( $(date +%s) - t0 )) s -> ${ND_BUCKET%/}/chain-recovery/$ND_SESSION/smoke"
python3 - <<'PY'
import json, os, urllib.parse, urllib.request
url = "https://api.runpod.io/graphql?" + urllib.parse.urlencode({"api_key": os.environ["RUNPOD_API_KEY"]})
query = "query { pod(input: {podId: " + json.dumps(os.environ["RUNPOD_POD_ID"]) + "}) { id desiredStatus } }"
req = urllib.request.Request(url, json.dumps({"query": query}).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=12) as resp:
    result = json.load(resp)
pod = (result.get("data") or {}).get("pod")
if not pod or result.get("errors"):
    raise SystemExit(f"pod-scoped key cannot read this pod: {str(result)[:200]}")
print(f"== pod-scoped key ok: pod {pod['id']} {pod['desiredStatus']} (worker.sh terminates through the same key)")
PY
echo "SMOKE OK. Start the worker: nohup bash $bundle/code/strategy-decomposition/runpod/worker.sh SEED [--replay-only] > /workspace/chain-seedSEED.log 2>&1 < /dev/null &"
