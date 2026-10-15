#!/bin/sh
# Install Lean 4 (elan, pinned toolchain) and Dan's Python deps on a pod, then verify. Usage: sh setup.sh <pod-id>
set -e
POD=$1
[ -n "$POD" ] || { echo "usage: setup.sh <pod-id>"; exit 1; }
LEAN_TOOLCHAIN=${LEAN_TOOLCHAIN:-leanprover/lean4:v4.35.0}   # the laptop's version (eval_dan_r16/lean_version.txt)
INFO=$(runpodctl ssh info "$POD")
IP=$(echo "$INFO" | sed -n 's/.*"ip": *"\([^"]*\)".*/\1/p' | head -1)
PORT=$(echo "$INFO" | sed -n 's/.*"port": *\([0-9]*\).*/\1/p' | head -1)
KEY=$(echo "$INFO" | sed -n 's/.*"path": *"\([^"]*\)".*/\1/p' | head -1)
SSH="ssh -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p $PORT root@$IP"
$SSH "set -e
  if [ ! -x \$HOME/.elan/bin/lean ]; then
    curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain $LEAN_TOOLCHAIN
  fi
  \$HOME/.elan/bin/lean --version
  pip install -q numpy tqdm matplotlib
  cd /workspace/nd-takehome && python3 -c 'import torch, numpy; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())'
  nproc; nvidia-smi -L
  printf 'theorem t (P : Prop) (h : P) : P := by exact h\n' > /tmp/t.lean && \$HOME/.elan/bin/lean /tmp/t.lean && echo LEAN_OK
  cd /workspace/nd-takehome && python3 state_eval.py --ckpt /workspace/ckpts/\$(ls /workspace/ckpts | head -1) --in /workspace/inputs/v0.jsonl --out /tmp/smoke.jsonl --summary /tmp/smoke.json --k 4 --temperature 1.0 --batch 256 --seed 0 --limit 8 2>&1 | grep -v Warning | tail -2
  echo SETUP_DONE"
