#!/usr/bin/env bash
# First paid control job. The supervisor tracks the pod through deletion confirmation.
set -euo pipefail
cd "$(dirname "$0")/../../.."
run_dir=experiments/strategy-decomposition/base-strategy-screen/artifacts
bundle="$run_dir/m03-control-v2.tar"
py=code/.venv/bin/python
"$py" code/strategy-decomposition/runpod/base_screen_bundle.py m03 "$bundle"
exec "$py" -u code/strategy-decomposition/runpod/base_screen_launch.py run \
    --job m03-control --bundle "$bundle" --max-hourly-rate 2.09 "$@"
