#!/bin/sh
# Build the four shard kernels from ../kaggle/frontier_kernel.py: s<i>/frontier_kernel.py has ND_SHARD's default set to "i/4"
# and its own kernel id (nd-rl-elicit-frontier-s<i>). Re-run after every edit of the kernel, then push each shard:
#   sh experiments/finetuning/elicit_frontier/kaggle_shards/sync.sh
#   kaggle kernels push -p experiments/finetuning/elicit_frontier/kaggle_shards/s0   (Kaggle runs two at a time)
set -e
cd "$(dirname "$0")"
N=4
i=0
while [ $i -lt $N ]; do
  mkdir -p s$i
  sed "s|os.environ.get(\"ND_SHARD\", \"0/1\")|os.environ.get(\"ND_SHARD\", \"$i/$N\")|" ../kaggle/frontier_kernel.py > s$i/frontier_kernel.py
  grep -q "\"$i/$N\"" s$i/frontier_kernel.py
  cat > s$i/kernel-metadata.json <<EOM
{
  "id": "cyulater123/nd-rl-elicit-frontier-s$i",
  "title": "nd-rl-elicit-frontier-s$i",
  "code_file": "frontier_kernel.py",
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
  i=$((i+1))
done
echo "synced $N shards"
