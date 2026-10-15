#!/bin/sh
# Launch command of record for eval_dan_r16 (proposal.md). Run from the repo root, detached.
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
CACHE=$HOME/.cache/nd-rl
E=$ROOT/experiments/textbook-problem/eval_dan_r16
T72=$ROOT/docs/textbook-problem/textbook72
PY=$ROOT/code/.venv/bin/python
cd $CACHE/fork_dan || exit 1
echo "$(date -u +%FT%TZ) fork_dan $(git rev-parse --short HEAD); $($HOME/.elan/bin/lean --version)"
for ck in rl-continue_la_T1_best12_s0_r16 rl-continue_la_T1_best12_s1_r16 rl-continue_la_T1_best12_s2_r16 \
          trajectory_la_T1_best12_s0_r8 trajectory_la_T1_best12_s1_r8 trajectory_la_T1_best12_s2_r8; do
  tag=$(echo $ck | sed -e 's/rl-continue_la_T1_best12_/rc_/' -e 's/trajectory_la_T1_best12_/tj_/')   # rc_s0_r16, tj_s0_r8
  RUN=$E/run_$tag; T72RUN=$T72/dan_eval_r16/run_$tag
  mkdir -p $RUN $T72RUN
  for set in v0 v1 hand14 batch3 lean_v2 derived_plain textbook72; do
    if [ "$set" = textbook72 ]; then IN=$T72/dan_eval/textbook72.jsonl; OUT=$T72RUN; else IN=$ROOT/experiments/textbook-problem/eval_dan_best_state/inputs/$set.jsonl; OUT=$RUN; fi
    if [ -s $OUT/$set.summary.json ]; then echo "$(date -u +%FT%TZ) == $tag $set (done, skipped)"; continue; fi
    echo "$(date -u +%FT%TZ) == $tag $set"
    LEAN_GATE_LOG=$RUN/lean_gate.jsonl $PY state_eval.py --ckpt $CACHE/dan_ckpts/$ck.pt \
      --in $IN --out $OUT/$set.jsonl --summary $OUT/$set.summary.json --k 32 --temperature 1.0 --batch 256 --seed 0 2>&1 | grep -v Warning | grep -E "SOLVED|^env |Traceback|Error"
  done
  echo "$(date -u +%FT%TZ) == $tag DONE"
done
echo "$(date -u +%FT%TZ) ALL DONE"
