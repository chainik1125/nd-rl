#!/bin/sh
# Build the two shard kernels from ../kaggle/edl_f2_kernel.py: s<i>/edl_f2_kernel.py has ND_SEEDS's default set to "<i>" (one ladder
# seed per shard, 14 runs) and its own kernel id (nd-rl-edl-trajectory-s<i>). Re-run after every edit of the kernel, then push:
#   sh experiments/finetuning/edl_trajectory/kaggle_shards/sync.sh
#   kaggle kernels push -p experiments/finetuning/edl_trajectory/kaggle_shards/s0   (then s1; Kaggle runs two sessions at a time)
set -e
cd "$(dirname "$0")"
for i in 0 1; do
  mkdir -p s$i
  sed "s|os.environ.get(\"ND_SEEDS\", \"0,1\")|os.environ.get(\"ND_SEEDS\", \"$i\")|" ../kaggle/edl_f2_kernel.py > s$i/edl_f2_kernel.py
  grep -q "\"ND_SEEDS\", \"$i\"" s$i/edl_f2_kernel.py
  cat > s$i/kernel-metadata.json <<EOM
{
  "id": "cyulater123/nd-rl-edl-trajectory-s$i",
  "title": "nd-rl-edl-trajectory-s$i",
  "code_file": "edl_f2_kernel.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_tpu": "false",
  "enable_internet": "true",
  "dataset_sources": ["cyulater123/nd-rl-dan-inputs", "cyulater123/nd-rl-code-streams"],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
EOM
done
echo "synced 2 shards"
