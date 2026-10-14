"""Driver for textbook_transfer (proposal.md): sample every model in models.json on every set, two models at a time, on CPU.

    cd code && nohup uv run python ../experiments/finetuning/textbook_transfer/run_transfer.py > ../experiments/finetuning/textbook_transfer/run/driver.log 2>&1 &

Scraped sets -> run/samples/<model>/<set>/; the sealed 72 -> docs/textbook-problem/textbook72/finetuning_transfer/<model>/textbook72/
(gitignored). Appends to status.md. Judging is a separate step (judge_samples.py) once sampling is done.
"""
import concurrent.futures as cf, json, os, subprocess, sys, time
R = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f"{R}/../../..")
E = f"{ROOT}/experiments/finetuning/elicit_frontier"; I = f"{ROOT}/experiments/textbook-problem/eval_dan_best_state/inputs"
T72 = f"{ROOT}/docs/textbook-problem/textbook72"; CK = os.path.expanduser("~/.cache/nd-rl/kaggle_dataset/ckpts")
SETS = ["v1", "hand14", "batch3", "derived_plain", "v0", "lean_v2"]
RUN = f"{R}/run"; os.makedirs(f"{RUN}/samples", exist_ok=True)
models = json.load(open(f"{R}/models.json"))
order = {"untrained": 0, "base": 1, "r8": 2}
models.sort(key=lambda m: (0 if m["adapter"] is None else order[m["tag"]], m["seed"], int(m["budget"] or 0)))
ENV = dict(os.environ, ND_OFFLINE="1", THREADS=os.environ.get("THREADS", "3"))
WORKERS = int(os.environ.get("WORKERS", "2"))


def log(s):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}"
    print(line, flush=True)
    with open(f"{R}/status.md", "a") as f:
        f.write(line + "\n")


def done_set():
    fn = f"{R}/status.md"
    return {l.split()[2] for l in open(fn) if " done " in l} if os.path.exists(fn) else set()


def one(m):
    name = m["model"]
    if name in done_set():
        return name, 0
    base = ["uv", "run", "python", "finetuning/eval_textbook.py", "--ckpt", f"{CK}/{m['ckpt']}", "--k", "8", "--temperature", "0.8",
            "--sample_batch", os.environ.get("SAMPLE_BATCH", "64"), "--sample_seed", "0", "--device", "cpu"]
    if m["adapter"]:
        base += ["--adapter", f"{E}/{m['adapter']}", "--budget", m["budget"], "--mask_seed", str(m["mask_seed"])]
    t0 = time.time()
    for out, sets in ((f"{RUN}/samples/{name}", [f"{s}={I}/{s}.jsonl" for s in SETS]),
                      (f"{T72}/finetuning_transfer/{name}", [f"textbook72={T72}/dan_eval/textbook72.jsonl"])):
        os.makedirs(out, exist_ok=True)
        sets = [sp for sp in sets if not os.path.exists(f"{out}/{sp.split('=')[0]}/sample.json")]  # resume: finished sets are kept
        for sp in sets:  # one process per set: two long-lived workers slowed 20x after a few sets (21:05Z, 2 GB RSS, 10k faults/s)
            with open(f"{out}/run.log", "a") as lf:
                rc = subprocess.run(base + ["--sets", sp, "--out", out], cwd=f"{ROOT}/code", env=ENV, stdout=lf, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                log(f"FAIL {name} {sp.split('=')[0]} rc={rc} ({out}/run.log)")
                return name, rc
    log(f"done {name} {round((time.time() - t0) / 60, 1)} min")
    return name, 0


log(f"START {len(models)} models, sets {SETS} + textbook72, k 8, T 0.8, batch {os.environ.get('SAMPLE_BATCH', '64')}, CPU, {WORKERS} workers x {ENV['THREADS']} threads, pid {os.getpid()}")
fails = 0
with cf.ThreadPoolExecutor(WORKERS) as ex:
    for name, rc in ex.map(one, models):
        fails += rc != 0
log(f"SAMPLING FINISHED {len(models) - fails}/{len(models)} ok")
sys.exit(1 if fails else 0)
