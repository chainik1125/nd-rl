#!/bin/sh
# Launch command of record for the batch 4 addendum of eval_dan_r16 (proposal.md, "Addendum: batch 4").
# Same checkpoint, evaluator, judge and sampling settings as launch.sh; one checkpoint (r16 seed 0), one set.
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
CACHE=$HOME/.cache/nd-rl
E=$ROOT/experiments/textbook-problem/eval_dan_r16
PY=$ROOT/code/.venv/bin/python
cd $CACHE/fork_dan || exit 1
echo "$(date -u +%FT%TZ) fork_dan $(git rev-parse --short HEAD); $($HOME/.elan/bin/lean --version)"
ck=rl-continue_la_T1_best12_s0_r16; RUN=$E/run_rc_s0_r16; set=batch4
echo "$(date -u +%FT%TZ) == rc_s0_r16 $set"
LEAN_GATE_LOG=$RUN/lean_gate_batch4.jsonl $PY state_eval.py --ckpt $CACHE/dan_ckpts/$ck.pt \
  --in $E/inputs/$set.jsonl --out $RUN/$set.jsonl --summary $RUN/$set.summary.json --k 32 --temperature 1.0 --batch 256 --seed 0 2>&1 | grep -v Warning | grep -E "SOLVED|^env |Traceback|Error"
echo "$(date -u +%FT%TZ) == rc_s0_r16 $set DONE"
