#!/bin/sh
# Launch one checkpoint over the seven sets on the pod, detached. Usage: sh run_passk.sh <pod-id> <ckpt-name> <k> [temperature]
# Output on the pod: /workspace/out/run_<ckpt>_k<k>/{<set>.jsonl,<set>.summary.json,log.txt}; pull with pull.sh.
set -e
POD=$1; CK=$2; K=$3; T=${4:-1.0}
[ -n "$K" ] || { echo "usage: run_passk.sh <pod-id> <ckpt-name> <k> [temperature]"; exit 1; }
INFO=$(runpodctl ssh info "$POD")
IP=$(echo "$INFO" | sed -n 's/.*"ip": *"\([^"]*\)".*/\1/p' | head -1)
PORT=$(echo "$INFO" | sed -n 's/.*"port": *\([0-9]*\).*/\1/p' | head -1)
KEY=$(echo "$INFO" | sed -n 's/.*"path": *"\([^"]*\)".*/\1/p' | head -1)
SSH="ssh -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p $PORT root@$IP"
RUN=/workspace/out/run_${CK}_k${K}
$SSH "mkdir -p $RUN && cat > $RUN/launch.sh <<'EOS'
#!/bin/sh
cd /workspace/nd-takehome
echo \"\$(date -u +%FT%TZ) \$(\$HOME/.elan/bin/lean --version) nproc \$(nproc)\"
for set in v0 v1 hand14 batch3 lean_v2 derived_plain textbook72; do
  [ -s RUNDIR/\$set.summary.json ] && { echo \"== \$set done, skipped\"; continue; }
  echo \"\$(date -u +%FT%TZ) == \$set\"
  LEAN_GATE_LOG=RUNDIR/lean_gate.jsonl python3 state_eval.py --ckpt /workspace/ckpts/CKPT.pt --in /workspace/inputs/\$set.jsonl \
    --out RUNDIR/\$set.jsonl --summary RUNDIR/\$set.summary.json --k KK --temperature TT --batch 2048 --seed 0 2>&1 | grep -v Warning | grep -E 'SOLVED|^env |Traceback|Error'
done
echo \"\$(date -u +%FT%TZ) ALL DONE\"
EOS
sed -i -e 's|RUNDIR|$RUN|g' -e 's|CKPT|$CK|g' -e 's|KK|$K|g' -e 's|TT|$T|g' $RUN/launch.sh
nohup sh $RUN/launch.sh > $RUN/log.txt 2>&1 < /dev/null &
sleep 2; cat $RUN/log.txt"
echo "launched; poll with: $SSH 'tail -3 $RUN/log.txt'"
