# Shared helpers for the laptop-side scripts. Source, don't run.
export PATH="$HOME/.local/bin:$PATH"
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
SPEND="$ROOT/docs/figures/spend.md"
ND_BUCKET=${ND_BUCKET:-hf://buckets/cyu-later/nd-figures}
RUNPOD_RATE=${RUNPOD_RATE:-0.59}            # $/h, A40 or RTX A6000 secure on 2026-10-31
CACHE=${ND_FIG_CACHE:-$HOME/.cache/nd-rl/figures}
[ -f "$ROOT/.env" ] && { set -a; . "$ROOT/.env"; set +a; }   # HF_TOKEN for the private bucket; never echo it
utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
sshinfo() {   # sets IP PORT KEY for pod $1 from `runpodctl ssh info`; ND_SSH_IP/ND_SSH_PORT override it (2026-11-18: rest.runpod.io stopped resolving)
  if [ -n "${ND_SSH_IP:-}" ] && [ -n "${ND_SSH_PORT:-}" ]; then
    IP=$ND_SSH_IP; PORT=$ND_SSH_PORT; KEY=${ND_SSH_KEY:-$HOME/.runpod/ssh/runpodctl-ssh-key}
    SSH="ssh -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=30 -p $PORT"; RSYNC_E="$SSH"; return 0
  fi
  INFO=$(runpodctl ssh info "$1" 2>&1)
  IP=$(echo "$INFO" | sed -n 's/.*"ip": *"\([^"]*\)".*/\1/p' | head -1)
  if [ -z "$IP" ]; then   # runpodctl 3.1.1: `ssh info` can report "initializing" while `pod get` already lists the address (2026-11-29)
    INFO=$(runpodctl pod get "$1" 2>&1 | sed -n '/"ssh": *{/,/}/p')
    IP=$(echo "$INFO" | sed -n 's/.*"ip": *"\([^"]*\)".*/\1/p' | head -1)
  fi
  PORT=$(echo "$INFO" | sed -n 's/.*"port": *\([0-9]*\).*/\1/p' | head -1)
  KEY=$(echo "$INFO" | sed -n 's/.*"path": *"\([^"]*\)".*/\1/p' | head -1)
  KEY=${KEY:-$HOME/.runpod/ssh/runpodctl-ssh-key}
  [ -n "$IP" ] && [ -n "$PORT" ] || { echo "ssh address not ready for $1: $INFO" >&2; return 1; }
  SSH="ssh -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=30 -p $PORT"
  RSYNC_E="$SSH"
}
