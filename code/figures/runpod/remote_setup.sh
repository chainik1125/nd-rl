#!/bin/bash
# Runs ON the pod. Idempotent. Lean 4.35.0, Python deps, runpodctl v3.0.1, the 17 seed-0 checkpoints (md5-checked),
# a write probe to our bucket, an 8-problem smoke test, a 2-minute throughput probe uploaded as probe.json.
set -e
cd /workspace
. /workspace/figures/runpod/remote_env.sh
LEAN_TOOLCHAIN=${LEAN_TOOLCHAIN:-leanprover/lean4:v4.35.0}
echo "== $(date -u +%FT%TZ) pod ${RUNPOD_POD_ID:-?} session ${ND_SESSION:-?} bucket ${ND_BUCKET:-?} nproc $(nproc)"; nvidia-smi -L || true
for v in HF_TOKEN RUNPOD_API_KEY RUNPOD_POD_ID ND_SESSION ND_BUCKET; do eval "x=\${$v:-}"; [ -n "$x" ] && echo "$v: set" || echo "$v: MISSING"; done

# 1. Lean
if [ ! -x "$HOME/.elan/bin/lean" ]; then
  curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain "$LEAN_TOOLCHAIN"
fi
lean --version
printf 'theorem t (P : Prop) (h : P) : P := by exact h\n' > /tmp/t.lean && lean /tmp/t.lean && echo LEAN_OK

# 2. Python deps (the image has torch); hf CLI for the bucket
PIPFLAGS=""; python3 -m pip install --help 2>/dev/null | grep -q break-system-packages && PIPFLAGS="--break-system-packages"   # PEP 668 image (Debian python3.12)
python3 -m pip install -q -U $PIPFLAGS "huggingface_hub>=1.32" numpy tqdm || pip install -q -U $PIPFLAGS "huggingface_hub>=1.32" numpy tqdm
export PATH="$HOME/.local/bin:$PATH"
python3 -c 'import torch, numpy, huggingface_hub; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "hf_hub", huggingface_hub.__version__)'

# 3. runpodctl inside the pod (for the self-remove); v3.0.1 linux-amd64, sha256-verified against the release checksums
if ! command -v runpodctl >/dev/null 2>&1 || ! runpodctl version 2>/dev/null | grep -q ' v\?3\.'; then
  cd /tmp && curl -sSL -O https://github.com/runpod/runpodctl/releases/download/v3.0.1/runpodctl-linux-amd64 \
    && curl -sSL -O https://github.com/runpod/runpodctl/releases/download/v3.0.1/checksums_3.0.1_sha256.txt \
    && grep ' runpodctl-linux-amd64$' checksums_3.0.1_sha256.txt | sha256sum -c - \
    && install -m 755 runpodctl-linux-amd64 /usr/local/bin/runpodctl && cd /workspace
fi
runpodctl version; [ -n "${RUNPOD_API_KEY:-}" ] && runpodctl pod get "$RUNPOD_POD_ID" >/dev/null 2>&1 && echo "RUNPODCTL_OK (can see own pod)" || echo "RUNPODCTL_NO_ACCESS: self-remove will fail; rely on --terminate-after / down.sh"

# 4. checkpoints from Dan's public bucket, md5-checked against code/figures/runpod/ckpts.md5
mkdir -p /workspace/ckpts
grep -v '^#' /workspace/figures/runpod/ckpts.md5 | while read -r MD5 BP LOCAL; do
  [ -n "$LOCAL" ] || continue
  if [ -f "/workspace/ckpts/$LOCAL" ] && [ "$(md5sum "/workspace/ckpts/$LOCAL" | cut -d' ' -f1)" = "$MD5" ]; then continue; fi
  HF_TOKEN= hf buckets cp "hf://buckets/dan-pandori/nd-rl/$BP" "/workspace/ckpts/$LOCAL" --format quiet
  [ "$(md5sum "/workspace/ckpts/$LOCAL" | cut -d' ' -f1)" = "$MD5" ] || { echo "MD5 MISMATCH $LOCAL"; exit 1; }
done
ls /workspace/ckpts | wc -l | xargs echo "checkpoints present:"

# 4b. per-round training mixes (Figure 2 data, Figure 3 fitting states): ND_MIXES="1 2 4 8 16" by default, skipped when empty
mkdir -p /workspace/mixes
for r in ${ND_MIXES-1 2 4 8 16}; do
  [ -s /workspace/mixes/mix_$r.jsonl ] && continue
  if [ "$r" -le 8 ]; then BP=trajectory/artifacts/tj/la_T1_best12_s0/mix_$r.jsonl; else BP=rl-continue/artifacts/rc/la_T1_best12_s0/mix_$r.jsonl; fi
  HF_TOKEN= hf buckets cp "hf://buckets/dan-pandori/nd-rl/$BP" /workspace/mixes/mix_$r.jsonl --format quiet || echo "mix_$r download failed"
done
ls -la /workspace/mixes | tail -n +2 | awk '{print $5, $9}' | xargs echo "mixes:"

# 5. write probe to OUR private bucket (results path); removed right after
if [ -n "${HF_TOKEN:-}" ] && [ -n "${ND_BUCKET:-}" ]; then
  echo "probe $(date -u +%FT%TZ) pod ${RUNPOD_POD_ID:-?}" > /tmp/probe.txt
  if hf buckets cp /tmp/probe.txt "$ND_BUCKET/_probe/${RUNPOD_POD_ID:-x}.txt" --format quiet && hf buckets rm "${ND_BUCKET#hf://buckets/}/_probe/${RUNPOD_POD_ID:-x}.txt" --format quiet; then
    echo BUCKET_WRITE_OK
  else
    echo "BUCKET_WRITE_FAILED: uploads will fail; is $ND_BUCKET created and private, and does the token have bucket write?"
  fi
else
  echo "BUCKET_PROBE_SKIPPED (no HF_TOKEN or ND_BUCKET in PID 1 env)"
fi

# 6. smoke test (8 problems, k 4) and a 2-minute throughput probe (fast128, k 4) -> /workspace/out/probe.json (uploaded)
cd /workspace/nd-takehome
IN=/workspace/inputs/fast128.jsonl; [ -s "$IN" ] || IN=/workspace/inputs/v0.jsonl; export IN
mkdir -p /workspace/out/_probe
python3 state_eval.py --ckpt /workspace/ckpts/s0_r16.pt --in "$IN" --out /workspace/out/_probe/smoke.jsonl --summary /workspace/out/_probe/smoke.json \
  --k 4 --temperature 1.0 --batch 256 --seed 0 --limit 8 2>&1 | grep -v Warning | tail -2
python3 state_eval.py --ckpt /workspace/ckpts/s0_r16.pt --in "$IN" --out /workspace/out/_probe/probe.jsonl --summary /workspace/out/_probe/probe.json \
  --k 4 --temperature 1.0 --batch 2048 --seed 0 2>&1 | grep -v Warning | tail -1
python3 - <<'PY'
import json, os, subprocess
s = json.load(open('/workspace/out/_probe/probe.json'))
n = sum(1 for _ in open(os.environ.get('IN', '/workspace/inputs/fast128.jsonl'))) if os.path.exists(os.environ.get('IN', '/workspace/inputs/fast128.jsonl')) else None
att = (n or 0) * s['k']
rate = att / s['wall_s'] if att and s['wall_s'] else None
out = dict(pod=os.environ.get('RUNPOD_POD_ID'), session=os.environ.get('ND_SESSION'), gpu=subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip(),
           nproc=os.cpu_count(), problems=n, k=s['k'], attempts=att, wall_s=s['wall_s'], attempts_per_s=rate, env=s.get('env', {}).get('env_end'))
json.dump(out, open('/workspace/out/_probe/probe.json', 'w'), indent=1)
print('THROUGHPUT', out['attempts_per_s'], 'attempts/s over', att, 'attempts; plan assumed 79 expected / 30 conservative')
PY
[ -n "${HF_TOKEN:-}" ] && hf buckets sync /workspace/out/_probe "$ND_BUCKET/${ND_SESSION:-x}/_probe" --format quiet && echo PROBE_UPLOADED || true
echo "SETUP_DONE $(date -u +%FT%TZ)"
