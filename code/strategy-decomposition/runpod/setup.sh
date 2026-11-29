#!/usr/bin/env bash
# Prepare the RunPod PyTorch image for the chain worker using its installed CUDA torch.
set -euo pipefail
export PATH="$HOME/.elan/bin:$HOME/.local/bin:$PATH"
toolchain=leanprover/lean4:v4.36.0
if [[ ! -x $HOME/.elan/bin/elan ]]; then
    curl -fsSL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh |
        sh -s -- -y --default-toolchain "$toolchain"
fi
export ELAN_TOOLCHAIN="$toolchain"
elan toolchain install "$toolchain"
lean --version
if ! hf buckets sync --help >/dev/null 2>&1; then
    tools_env="$HOME/.cache/nd-rl/chain-tools"
    python3 -m venv --system-site-packages "$tools_env"
    "$tools_env/bin/python" -m pip install --upgrade 'huggingface_hub>=1.32'
fi
python3 -c 'import numpy, torch; assert torch.cuda.is_available(), "CUDA unavailable"'
