# Source on the pod. Pod env vars set at create time reach PID 1 only (not SSH shells): read them from /proc/1/environ.
# Exports HF_TOKEN RUNPOD_API_KEY RUNPOD_POD_ID ND_SESSION ND_BUCKET ND_OFFLINE when present. Never echo their values.
eval "$(python3 - <<'PY'
import shlex
want = ('HF_TOKEN', 'RUNPOD_API_KEY', 'RUNPOD_POD_ID', 'ND_SESSION', 'ND_BUCKET', 'ND_OFFLINE')
for kv in open('/proc/1/environ', 'rb').read().split(b'\0'):
    if b'=' in kv:
        k, v = kv.decode(errors='replace').split('=', 1)
        if k in want and v:
            print(f'export {k}={shlex.quote(v)}')
PY
)"
export ND_OFFLINE=1
export PATH="$HOME/.elan/bin:/usr/local/bin:$PATH"
