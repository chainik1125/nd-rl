"""Fetch a Kaggle kernel's log and selected output files (finetuning; replaces `kaggle kernels output`, which downloads
every file, times out on large outputs and only reads the first page of the file list).

    ~/.local/share/uv/tools/kaggle/bin/python code/finetuning/kaggle_fetch.py cyulater123 nd-rl-elicit-frontier \
        experiments/finetuning/elicit_frontier/kaggle_output [skip_prefix=code/]

Runs under the kaggle CLI's own interpreter (the `kaggle` package is not in code/.venv; questions.md 11). Writes
<slug>.log (the session log, a JSON list of {stream_name, data}) and every output file whose path does not start with
skip_prefix, following the paginated file list (500 per page).
"""
import sys, os, json, requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kaggle.api.kaggle_api_extended import ApiListKernelSessionOutputRequest
owner, slug, target = sys.argv[1], sys.argv[2], sys.argv[3]
skip_prefix = sys.argv[4] if len(sys.argv) > 4 else 'code/'
api = KaggleApi(); api.authenticate()
os.makedirs(target, exist_ok=True)
files = []; log = None; token = None; pages = 0
with api.build_kaggle_client() as kaggle:
    while True:
        req = ApiListKernelSessionOutputRequest(); req.user_name = owner; req.kernel_slug = slug
        if token: req.page_token = token
        resp = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
        files += list(resp.files); pages += 1
        if resp.log and not log: log = resp.log
        token = resp.next_page_token
        if not token: break
print('pages', pages, 'files', len(files))
tops = {}
for f in files:
    tops[f.file_name.split('/')[0]] = tops.get(f.file_name.split('/')[0], 0) + 1
print('top-level counts', tops)
if log:
    with open(os.path.join(target, slug + '.log'), 'w') as fh: fh.write(log)
    print('log saved', len(log), 'chars')
for f in files:
    if f.file_name.startswith(skip_prefix): continue
    out = os.path.join(target, f.file_name)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    r = requests.get(f.url, stream=True, timeout=120)
    with open(out, 'wb') as fh:
        for chunk in r.iter_content(1 << 20): fh.write(chunk)
    print('got', f.file_name, os.path.getsize(out))
