#!/usr/bin/env bash
# math_setup.sh (POD side; started by math_pod.sh setup). Adapted from ../olmo_minimal_adapter_20261127/pod/mini_setup.sh
# (itself the 2026-11-25 oe_setup.sh = Dan's pod/olmo_ifcurve/setup.sh): same pinned stack and checks, root moved to
# $MP_ROOT (default /workspace/mp), and for this experiment:
#   - Dan's code: github.com/dan-pandori/nd-takehome, blobless sparse clone at 8e744a89, with olmo32/sample.py ADDED to
#     the sparse set (the sampler) beside olmo32/grade.py and olmo32/oi_math_utils.py; the three files' sha256 must equal
#     the pin's (identical at dan-pandori/nd-takehome@08da2e82);
#   - packages: vllm 0.11.0, transformers 4.57.1, huggingface_hub 0.36.2, hf-xet 1.8.0, antlr4-python3-runtime 4.11 on
#     the image's torch 2.8.0 / CUDA 12.8 (the IF checkers' packages and peft are not needed here);
#   - tokenizer files of Olmo-3-32B-Think-DPO at its pinned commit 97604023 -> $MODELS_ROOT/tok;
#   - checks: CODE_OK, VERSIONS, TEMPLATE_OK (sample.py's own prompt_ids on the first problem ends with
#     "<|im_start|>assistant\n<think>"), GRADER_OK (Dan's grade.py), METRICS_OK (vLLM's metrics reader imports),
#     GPU_TEST / GPU_OK (every GPU passes an 8192^2 matmul), SETUP_DONE;
#   - GRADE_ENV=1 (optional): grade_math.py's packages into $MP_ROOT/gradelib (pip --target, so the vLLM environment is
#     not touched) and its self-test -> GRADE_ENV_OK. Only needed for GRADE_ON_POD=1; the default is serrano grading.
# Writes $MP_ROOT/meta/{pod_env.txt,versions.json,pip_freeze.txt,gpu_status,setup.done}; idempotent.
set -uo pipefail
export HF_HOME=/workspace/.hf HF_HUB_DISABLE_TELEMETRY=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 PIP_ROOT_USER_ACTION=ignore
REPO=https://github.com/dan-pandori/nd-takehome
C_IFC=8e744a89255449b89be89d42a738292e98a1aaf7
TOK_COMMIT=97604023f2602a7dfe6d31b1fc229985e0002022
MP=${MP_ROOT:-/workspace/mp}
DAN=${DAN_ROOT:-/workspace/nd-takehome}
export MODELS_ROOT=${MODELS_ROOT:-/workspace/models}
M=$MP/meta
mkdir -p "$M" "$MODELS_ROOT" "$MP/out" "$MP/queues" "$MP/locks"
E=$M/pod_env.txt
{ date -u; nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader
  nvidia-smi topo -m
  echo "cpu.max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null) cfs $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null)"; nproc; free -g | head -2; df -h /workspace / | tail -2
  for i in $(seq 0 $(( $(nvidia-smi -L | wc -l) - 1 ))); do echo "GPU $i remapped:"; nvidia-smi -q -i "$i" | grep -A3 -i "Remapped Rows" | tail -3; done
  python --version; } > "$E" 2>&1
cat "$E"

# --- Dan's code at the pinned commit (blobless clone, sparse: only the three files used)
PATHS="/olmo32/sample.py /olmo32/grade.py /olmo32/oi_math_utils.py"
if [ ! -d "$DAN/.git" ]; then
  git clone -q --filter=blob:none --no-checkout "$REPO" "$DAN" || { echo "CLONE_FAIL"; exit 1; }
fi
cd "$DAN" || exit 1
# shellcheck disable=SC2086
git sparse-checkout set --no-cone $PATHS && git -c advice.detachedHead=false checkout -q --detach "$C_IFC" \
  && git reset -q --hard "$C_IFC" || { echo "CHECKOUT_FAIL"; exit 1; }
H1=$(git -C "$DAN" rev-parse HEAD)
[ "$H1" = "$C_IFC" ] || { echo "COMMIT_MISMATCH $H1"; exit 1; }
sha256sum -c - << 'SUMS' || { echo "CODE_SHA_MISMATCH"; exit 1; }
a4c517ebc35f5d85dcd145f0be97857d268fbd854b15432ba52982442cf0b81f  olmo32/sample.py
7515f1819b43d0a74c808f425275666a0f09d9594dd785d0de1db9f8288e378a  olmo32/grade.py
757ea66e5367d76656aa93b8a7365bd47084f4517eed144bf258fc3ea73d7f09  olmo32/oi_math_utils.py
SUMS
echo "CODE_OK nd-takehome=$H1 (olmo32/sample.py, grade.py, oi_math_utils.py sha256 as pinned)"

# --- packages (pinned as Dan's pod/olmo_ifcurve/setup.sh and mini_setup.sh)
pip install --break-system-packages -q "huggingface_hub[cli,hf_xet]==0.36.2" "hf-xet==1.8.0" 2>&1 | grep -v -i "warning\|notice" | tail -2
pip install --break-system-packages -q "vllm==0.11.0" "transformers==4.57.1" "antlr4-python3-runtime==4.11" \
  "huggingface_hub[cli,hf_xet]==0.36.2" "hf-xet==1.8.0" pyarrow pandas 2>&1 | grep -v -i "warning\|notice" | tail -5
python - << 'PYEOF' 2>&1 | tail -1
import json, os, sys, vllm, torch, transformers, sympy, huggingface_hub
v = {"python": sys.version.split()[0], "vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
     "sympy": sympy.__version__, "huggingface_hub": huggingface_hub.__version__,
     "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available(), "gpus": torch.cuda.device_count()}
json.dump(v, open(os.environ.get("MP_ROOT", "/workspace/mp") + "/meta/versions.json", "w"))
print("VERSIONS", json.dumps(v))
PYEOF

# --- tokenizer files at the dpo checkpoint's pinned commit (sample.py --tokenizer for every checkpoint, as Dan's runs)
bash "$MP/pod/math_fetch.sh" allenai/Olmo-3-32B-Think-DPO "$TOK_COMMIT" tok tokenizer.json tokenizer_config.json \
  special_tokens_map.json vocab.json merges.txt config.json generation_config.json || { echo "TOKENIZER_FETCH_FAIL"; exit 1; }

# --- the prompt sample.py builds (its own prompt_ids and TEMPLATE) on our first problem
python - "$DAN/olmo32/sample.py" "$MODELS_ROOT/tok" "$MP/problems/problems.jsonl" << 'PYEOF' 2>&1 | tail -2
import hashlib, importlib.util, json, sys
spec = importlib.util.spec_from_file_location("dan_sample", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[2])
p = json.loads(open(sys.argv[3]).readline())
ids = m.prompt_ids(tok, p["problem"])
txt = tok.decode(ids)
ok = txt.endswith("<|im_start|>assistant\n<think>") and txt.startswith("<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n" + p["problem"])
print("TEMPLATE_OK" if ok else "TEMPLATE_BAD", p["pid"], len(ids), "tokens; template sha256", hashlib.sha256(m.TEMPLATE.encode()).hexdigest()[:16],
      "max_tokens", m.MAX_TOKENS, "T", m.TEMPERATURE, "top_p", m.TOP_P)
PYEOF
(cd "$DAN" && python -c "import sys; sys.path.insert(0, 'olmo32'); import grade
g = grade.grade_one('<think>x</think>\n\nThe answer is \\\\boxed{70}.', '70')
print('GRADER_OK' if g['rl'] and g['final'] else 'GRADER_BAD', g)" 2>&1 | tail -1)
python -c "from vllm.v1.metrics.reader import Counter, Gauge, get_metrics_snapshot; print('METRICS_OK')" 2>&1 | tail -1

# --- GPU health gate (Dan's 2026-11-21 rule): every GPU must pass an 8192^2 matmul
NG=$(nvidia-smi -L | wc -l)
python -c "
import torch
ok = 0
for i in range(torch.cuda.device_count()):
    try:
        x = torch.randn(8192, 8192, device=f'cuda:{i}'); y = (x @ x).sum().item(); torch.cuda.synchronize(i); ok += 1
    except Exception as e:
        print('GPU_FAIL', i, repr(e)[:120])
print('GPU_TEST', ok, torch.cuda.device_count())
" 2>&1 | tail -3 | tee "$M/gpu_test.txt"
GT=$(grep GPU_TEST "$M/gpu_test.txt" | awk '{print $2}')
if [ "$NG" -ge 1 ] && [ "${GT:-0}" = "$NG" ]; then echo "GPU_OK $NG" > "$M/gpu_status"; else echo "GPU_BAD $NG gpus, ${GT:-0} passed" > "$M/gpu_status"; fi
cat "$M/gpu_status"

# --- optional: grade_math.py's packages, kept out of the vLLM environment
if [ "${GRADE_ENV:-0}" = 1 ]; then
  if [ -n "${GRADE_PIP_SPEC:-}" ]; then read -r -a GSPEC <<< "$GRADE_PIP_SPEC"
  else GSPEC=("sympy==1.13.3" "antlr4-python3-runtime==4.11.0" "math-verify[antlr4_11_0]"); fi
  pip install --break-system-packages -q --target "$MP/gradelib" "${GSPEC[@]}" 2>&1 | grep -v -i "warning\|notice" | tail -3
  if OLMO32_DIR="$DAN/olmo32" PYTHONPATH="$MP/gradelib" python "$MP/grade_math.py" --selftest --problems "$MP/problems/problems.jsonl" > "$M/grade_selftest.txt" 2>&1; then
    echo "GRADE_ENV_OK ($(tail -n 1 "$M/grade_selftest.txt" | cut -c1-120))"
  else echo "GRADE_ENV_BAD (see $M/grade_selftest.txt); grade on serrano"; fi
fi

pip freeze 2>/dev/null > "$M/pip_freeze.txt"
grep -q '"vllm": "0.11.0"' "$M/versions.json" && grep -q '"transformers": "4.57.1"' "$M/versions.json" \
  || { echo "VERSION_MISMATCH $(cat "$M/versions.json")"; exit 1; }
grep -q "^GPU_OK" "$M/gpu_status" || { echo "GPU_BAD"; exit 1; }
date -u +%FT%TZ > "$M/setup.done"
echo "SETUP_DONE $(date -u +%FT%TZ)"
