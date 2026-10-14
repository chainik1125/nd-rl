#!/bin/sh
# Untrained-checkpoint baseline (solve_0 for GC_solve): the four ladder checkpoints sampled exactly like the trained points
# (8 proofs per test theorem, T 0.8, Dan's env_generate) with no training (--max_epochs 0; LoRA B = 0 leaves the model
# unchanged), on the laptop CPU (THREADS=4, two at a time), then Lean-judged with judge_samples.py. 2026-10-14.
set -e
cd /Users/cyu/Desktop/github/nd-rl/code
B=/Users/cyu/Desktop/github/nd-rl/experiments/finetuning/elicit_frontier/runs/baseline
D=/Users/cyu/Desktop/github/nd-rl/experiments/finetuning/elicit_frontier/data
CK=$HOME/.cache/nd-rl/kaggle_dataset/ckpts  # staged copy of Dan's ckpts (md5 in MD5SUMS.txt); dan_ckpts/ lacks the s1 base
one() {  # tag seed ckpt
  mkdir -p $B/points/$1_s$2
  ND_OFFLINE=1 THREADS=4 uv run python finetuning/lora_frontier.py --ckpt $CK/$3 --train $D/s$2/stream_new_train.jsonl \
    --val $D/s$2/stream_new_val.jsonl --test $D/s$2/stream_new_test.jsonl --device cpu --budget 10 --mask_seed 0 --lr 0.1 \
    --max_epochs 0 --sample 8 --temperature 0.8 --sample_batch 128 --samples $B/points/$1_s$2/samples.jsonl \
    --out $B/points/$1_s$2/sample.json > $B/points/$1_s$2/sample.log 2>&1
  echo "$(date -u +%H:%M:%SZ) done $1_s$2"
}
echo "$(date -u +%H:%M:%SZ) start"
one base 0 stage1_best12_s0_b1200.pt & one r8 0 la_T1_best12_s0_r8.pt & wait
one base 1 stage1_best12_s1_b1200.pt & one r8 1 la_T1_best12_s1_r8.pt & wait
uv run python finetuning/judge_samples.py --points $B/points --out $B/solve_rates.json
uv run python - <<'PY'
import json, glob, os
B="/Users/cyu/Desktop/github/nd-rl/experiments/finetuning/elicit_frontier/runs/baseline"
out={}
for d in sorted(glob.glob(f"{B}/points/*")):
    s=json.load(open(f"{d}/solve.json")); m=json.load(open(f"{d}/sample.json"))
    out[os.path.basename(d)]=dict(avg_solve=s["avg_solve"], pass_at_k=s["pass_at_k"], completed=s["completed"], per_theorem=s["per_theorem"],
                                  test0=m["test0"], val0=m["val0"], device="cpu", sample_secs=m.get("sample_secs"))
json.dump(out, open(f"{B}/baseline_solve.json","w"), indent=1)
print({k:(round(v["avg_solve"],3), v["completed"]) for k,v in out.items()})
PY
echo "$(date -u +%H:%M:%SZ) ALL DONE"
