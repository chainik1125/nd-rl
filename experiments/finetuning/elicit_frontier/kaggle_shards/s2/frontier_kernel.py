"""elicit_frontier — Kaggle script kernel (finetuning). Runs top to bottom under Save & Run All.

Launch (repo root, legacy Kaggle API key):   kaggle kernels push -p experiments/finetuning/elicit_frontier/kaggle
Inputs (read-only under /kaggle/input/): nd-rl-dan-inputs (ckpts/, code/nd-takehome-0c492902/, MD5SUMS.txt) and
nd-rl-code-streams (code/nd-rl-code-<commit>/code/, streams_frontier/s<seed>/{stream_new_{train,val,test}.jsonl,manifest.json}).
Outputs under /kaggle/working/elicit_frontier/: points/<point>/lr<lr>.json (+ .adapter.pt for the best lr), <point>/sample.json
Run 2 (after the 2026-10-14 quarantine): two lrs per budget (RUN2_GRID; ND_GRID=run1 restores the 4-lr grid), random-init
control at three budgets on mask 0, LoRA adapters kept in the tarball, code snapshot outside /kaggle/working.
and samples.jsonl, status.md, summary.json, out.tar.gz.
Resume: if a previous run's output is attached as a kernel source (kaggle_resume/kernel-metadata.json lists
cyulater123/nd-rl-elicit-frontier; it mounts under /kaggle/input/nd-rl-elicit-frontier*/), every finished point directory
found there (or inside its out.tar.gz) is copied into points/ before the grid starts, so only unfinished points run. A
point whose training runs finished but whose best adapter is gone (adapters are dropped from the tarball) retrains that one
learning rate and then samples.

A point = (checkpoint, budget, mask seed). For each point the learning-rate grid for that budget is trained one run at a
time (lora_frontier.py, train to convergence on validation loss), the best-validation run is kept, and that adapter is
reloaded to sample --sample proofs per test theorem (judged locally with Lean afterwards). Full fine-tunes (the gap-closure
ceiling) run first, then mask 0 for every (seed, checkpoint, budget), then mask 1. Resumable: finished runs and points
are skipped. Knobs for the laptop dry run: ND_INPUT, ND_WORK, ND_SMOKE=1, ND_DEVICE, ND_WORKERS, ND_MAX_HOURS.
Shards (2026-10-14, after two Kaggle sessions vanished with their output): ND_SHARD="i/n" runs every n-th point of the sorted
grid; kaggle_shards/s<i>/ holds a copy of this file with "i/4" baked in under its own kernel id, so a lost session costs one
quarter of the grid and each kernel ends well inside the session limit. Merge the shards' points/ locally before judging.
"""
import glob, hashlib, json, os, queue, shutil, subprocess, sys, tarfile, threading, time

T0 = time.time()
INPUT = os.environ.get("ND_INPUT", "/kaggle/input")
WORK = os.environ.get("ND_WORK", "/kaggle/working")
SMOKE = os.environ.get("ND_SMOKE") == "1"
MAX_HOURS = float(os.environ.get("ND_MAX_HOURS", "10"))
DRY = os.environ.get("ND_DRY") == "1"  # stop after the integrity checks (path and md5 test, no GPU work)


def mount(slug):
    """A dataset's mount: /kaggle/input/<slug> on older images, /kaggle/input/datasets/<user>/<slug> on newer ones."""
    hits = [d for d in sorted(glob.glob(f"{INPUT}/{slug}") + glob.glob(f"{INPUT}/datasets/*/{slug}") + glob.glob(f"{INPUT}/*/{slug}")) if os.path.isdir(d)]
    assert hits, f"dataset {slug} not found under {INPUT}: {sorted(glob.glob(f'{INPUT}/*'))} / {sorted(glob.glob(f'{INPUT}/*/*'))}"
    return hits[0]


DAN = mount("nd-rl-dan-inputs")
CS = mount("nd-rl-code-streams")
E = f"{WORK}/elicit_frontier"
PTS = f"{E}/points"
# The code snapshot must not live under /kaggle/working/code: a directory named `code` there shadows the stdlib `code`
# module for Kaggle's own post-run nbconvert step (run 1 ended ERROR for that reason, with the run itself complete).
CODE = os.environ.get("ND_CODE", f"{WORK}/nd_rl_code" if "ND_WORK" in os.environ else "/tmp/nd_rl_code")
os.makedirs(PTS, exist_ok=True)

LADDER_SEEDS = (0, 1)
MASKS = (0, 1)
BUDGETS = (10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000)
RAND_BUDGETS = (100, 3000, 100000)  # run 2 cut: random-init teaching control at three budgets, mask 0 only
RAND_MASKS = (0,)
SAMPLE, TEMP = 8, 0.8
MAX_EPOCHS, PATIENCE = 60, 2

# Run 1 (2026-10-14, 4 lrs per budget) finished 15 points in 3.6 h on two T4s: the grid as planned needs ~46 GPU-h.
# Run 2 keeps two lrs per budget, the best lr of the base_s0 mask-0 sweep and its better neighbour (one step past the
# edge where the best sat on the grid edge). Points that already have sample.json keep their 4-lr best.
RUN1_GRID = {"full": (1e-4, 3e-4, 1e-3, 3e-3), "small": (3e-2, 1e-1, 3e-1, 1.0), "mid": (1e-2, 3e-2, 1e-1, 3e-1), "large": (1e-3, 3e-3, 1e-2, 3e-2)}
RUN2_GRID = {"full": (3e-5, 1e-4), 10: (1.0, 3.0), 30: (1.0, 3.0), 100: (3e-1, 1.0), 300: (1e-1, 3e-1), 1000: (3e-3, 1e-2),
             3000: (3e-2, 1e-1), 10000: (3e-2, 1e-1), 30000: (3e-3, 1e-2), 100000: (1e-3, 3e-3)}


def lr_grid(budget):
    if os.environ.get("ND_GRID") == "run1":
        if budget == "full":
            return RUN1_GRID["full"]
        k = int(budget)
        return RUN1_GRID["small" if k <= 100 else "mid" if k <= 3000 else "large"]
    return RUN2_GRID[budget if budget == "full" else int(budget)]


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def md5(fn):
    h = hashlib.md5()
    with open(fn, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(*a):
    print(f"[{utc()} +{time.time() - T0:7.0f}s]", *a, flush=True)


# ---- 1. code, device ---------------------------------------------------------------------------------------------
def find_one(pattern, what):
    """Locate a file anywhere under the input mounts (Kaggle's unpacking of dir-mode archives has varied); print the tree if absent."""
    hits = sorted(glob.glob(pattern, recursive=True))
    if len(hits) != 1:
        for root in sorted(glob.glob(f"{INPUT}/*")):
            for dp, dn, fn in os.walk(root):
                if dp[len(root):].count(os.sep) <= 2:
                    print("  ", dp, f"dirs={len(dn)} files={len(fn)}", fn[:3], flush=True)
        raise SystemExit(f"expected exactly one {what} matching {pattern}, found {hits}")
    return hits[0]


RUNNER_SRC = find_one(f"{CS}/**/finetuning/lora_frontier.py", "code snapshot")
snaps = [os.path.dirname(os.path.dirname(RUNNER_SRC))]  # .../nd-rl-code-<commit>/code
if not os.path.isdir(CODE):
    shutil.copytree(snaps[0], CODE)
RUNNER = f"{CODE}/finetuning/lora_frontier.py"
FORK = os.path.dirname(find_one(f"{DAN}/**/state_train.py", "Dan worktree"))
CK = os.path.dirname(find_one(f"{DAN}/**/stage1_best12_s0_b1200.pt", "checkpoint folder"))
STREAMS = os.path.dirname(os.path.dirname(find_one(f"{CS}/**/streams_frontier/s0/manifest.json", "frontier streams")))
MD5FILE = find_one(f"{DAN}/**/MD5SUMS.txt", "MD5SUMS")
assert os.path.isfile(RUNNER), RUNNER
import torch  # noqa: E402

DEV = os.environ.get("ND_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
NGPU = torch.cuda.device_count() if DEV == "cuda" else 0
NW = int(os.environ.get("ND_WORKERS", max(1, NGPU)))
log(f"code {os.path.basename(os.path.dirname(snaps[0]))}; torch {torch.__version__}; device {DEV}; gpus {NGPU} "
    f"({[torch.cuda.get_device_name(i) for i in range(NGPU)]}); workers {NW}; smoke {SMOKE}")


# ---- 1b. resume from an attached previous run ------------------------------------------------------------------
restored = 0
for src in sorted(d for d in glob.glob(f"{INPUT}/**/nd-rl-elicit-frontier*", recursive=True) if os.path.isdir(d)):
    pdirs = [d for d in glob.glob(f"{src}/**/points", recursive=True) if os.path.isdir(d)]
    if not pdirs:
        for tgz in glob.glob(f"{src}/**/out.tar.gz", recursive=True):
            tmp = f"{WORK}/_resume_{os.path.basename(src)}"
            if not os.path.isdir(tmp):
                os.makedirs(tmp)
                with tarfile.open(tgz) as tf:
                    tf.extractall(tmp, filter="data")
            pdirs += [d for d in glob.glob(f"{tmp}/**/points", recursive=True) if os.path.isdir(d)]
    for pd in pdirs:
        for d in sorted(glob.glob(f"{pd}/*")):
            dst = f"{PTS}/{os.path.basename(d)}"
            if os.path.isdir(d) and not os.path.exists(f"{dst}/sample.json"):
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                shutil.copytree(d, dst)
                restored += 1
    log(f"resume: restored {restored} point directories from {src}")

# ---- 2. points -------------------------------------------------------------------------------------------------
def ckpts(seed):
    return [("base", f"stage1_best12_s{seed}_b1200.pt"), ("r8", f"la_T1_best12_s{seed}_r8.pt")]


def points():
    pts = []
    for s in LADDER_SEEDS:  # full fine-tune ceilings first
        for tag, ck in ckpts(s):
            pts.append(dict(name=f"{tag}_s{s}_full", seed=s, ckpt=ck, tag=tag, budget="full", mask=0, rand=False, key=(0, 0, s, tag, 0)))
    pts.append(dict(name="rand_s0_full", seed=0, ckpt=ckpts(0)[0][1], tag="rand", budget="full", mask=0, rand=True, key=(0, 0, 0, "zz", 0)))
    for m in MASKS:
        for s in LADDER_SEEDS:
            for tag, ck in ckpts(s):
                for b in BUDGETS:
                    pts.append(dict(name=f"{tag}_s{s}_k{b}_m{m}", seed=s, ckpt=ck, tag=tag, budget=str(b), mask=m, rand=False, key=(1, m, s, tag, b)))
            if s == 0 and m in RAND_MASKS:
                for b in RAND_BUDGETS:
                    pts.append(dict(name=f"rand_s0_k{b}_m{m}", seed=0, ckpt=ckpts(0)[0][1], tag="rand", budget=str(b), mask=m, rand=True, key=(1, m, 0, "zz", b)))
    pts.sort(key=lambda p: p["key"])
    if SMOKE:
        pts = [p for p in pts if p["name"] in ("base_s0_k100_m0",)]
    return pts


SHARD = os.environ.get("ND_SHARD", "2/4")  # "i/n": this kernel runs points i, i+n, i+2n, ... of the sorted grid (kaggle_shards/ sets i/4)
GRID = points()
SHARD_I, SHARD_N = (int(x) for x in SHARD.split("/"))
assert 0 <= SHARD_I < SHARD_N, SHARD
GRID = [p for j, p in enumerate(GRID) if j % SHARD_N == SHARD_I]

# ---- 3. integrity ----------------------------------------------------------------------------------------------
sums = {}
with open(MD5FILE) as f:
    for l in f:
        h, p = l.split(None, 1)
        sums[p.strip()] = h
bad = []
for ck in sorted({p["ckpt"] for p in GRID}):
    if sums.get(f"ckpts/{ck}") != md5(f"{CK}/{ck}"):
        bad.append(ck)
for s in sorted({p["seed"] for p in GRID}):
    D = f"{STREAMS}/s{s}"
    man = json.load(open(f"{D}/manifest.json"))
    for sp in man["streams"]["new"]["files"].values():
        if md5(f"{D}/{sp['file']}") != sp["md5"]:
            bad.append(f"{D}/{sp['file']}")
assert not bad, f"md5 mismatches: {bad}"
log(f"md5 ok; shard {SHARD}: {len(GRID)} points, {sum(len(lr_grid(p['budget'])) for p in GRID)} training runs")
log(f"paths: DAN={DAN} CS={CS} FORK={FORK} CK={CK} STREAMS={STREAMS} CODE={CODE}")
if DRY:
    log("ND_DRY=1: stopping after the integrity checks")
    raise SystemExit(0)


# ---- 4. workers ------------------------------------------------------------------------------------------------
def run(cmd, logf, gpu, cwd=CODE):
    env = dict(os.environ, DAN_FORK=FORK, ND_OFFLINE="1", THREADS="2", PYTHONUNBUFFERED="1")
    if DEV == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with open(logf, "a") as f:
        f.write("# " + " ".join(cmd) + "\n")
        f.flush()
        return subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=cwd).returncode


def do_point(p, gpu):
    d = f"{PTS}/{p['name']}"
    os.makedirs(d, exist_ok=True)
    if os.path.exists(f"{d}/sample.json"):
        return "skip"
    D = f"{STREAMS}/s{p['seed']}"
    base = [sys.executable, RUNNER, "--ckpt", f"{CK}/{p['ckpt']}", "--test", f"{D}/stream_new_test.jsonl", "--device", DEV,
            "--budget", p["budget"], "--mask_seed", str(p["mask"])] + (["--random_init"] if p["rand"] else [])
    grid = lr_grid(p["budget"])
    if SMOKE:
        grid = grid[:2]
    results = {}
    for lr in grid:
        out = f"{d}/lr{lr:g}.json"
        if not os.path.exists(out):
            cmd = base + ["--train", f"{D}/stream_new_train.jsonl", "--val", f"{D}/stream_new_val.jsonl", "--lr", f"{lr:g}",
                          "--max_epochs", "2" if SMOKE else str(MAX_EPOCHS), "--patience", str(PATIENCE),
                          "--out", out, "--save_adapter", f"{d}/lr{lr:g}.adapter.pt"]
            rc = run(cmd, f"{d}/train.log", gpu)
            if rc != 0 or not os.path.exists(out):
                return "fail"
        r = json.load(open(out))
        if r.get("stopped") == "nan":
            continue
        results[lr] = r["val"]
    if not results:
        return "fail"
    best = min(results, key=results.get)
    if not os.path.exists(f"{d}/lr{best:g}.adapter.pt"):  # restored point: adapters are not in the tarball, retrain the best lr
        out = f"{d}/lr{best:g}.json"
        cmd = base + ["--train", f"{D}/stream_new_train.jsonl", "--val", f"{D}/stream_new_val.jsonl", "--lr", f"{best:g}",
                      "--max_epochs", "2" if SMOKE else str(MAX_EPOCHS), "--patience", str(PATIENCE),
                      "--out", out, "--save_adapter", f"{d}/lr{best:g}.adapter.pt"]
        if run(cmd, f"{d}/train.log", gpu) != 0 or not os.path.exists(f"{d}/lr{best:g}.adapter.pt"):
            return "fail"
        results[best] = json.load(open(out))["val"]
    json.dump(dict(best_lr=best, val_by_lr=results, grid=list(grid), edge=(best == grid[0] or best == grid[-1])), open(f"{d}/best.json", "w"), indent=1)
    for lr in grid:  # keep only the best adapter (full-FT states are 38 MB each)
        if lr != best and os.path.exists(f"{d}/lr{lr:g}.adapter.pt"):
            os.remove(f"{d}/lr{lr:g}.adapter.pt")
    cmd = base + ["--load_adapter", f"{d}/lr{best:g}.adapter.pt", "--sample", "2" if SMOKE else str(SAMPLE), "--temperature", str(TEMP),
                  "--sample_batch", "64" if SMOKE else "1024", "--samples", f"{d}/samples.jsonl", "--out", f"{d}/sample.json"]
    if SMOKE:
        cmd += ["--sample_limit", "4"]
    rc = run(cmd, f"{d}/sample.log", gpu)
    if rc != 0 or not os.path.exists(f"{d}/sample.json"):
        return "fail"
    if p["budget"] == "full" and os.path.exists(f"{d}/lr{best:g}.adapter.pt"):
        os.remove(f"{d}/lr{best:g}.adapter.pt")
    return "ok"


state = {"ok": 0, "fail": 0, "skip": 0, "running": set(), "fails": [], "stopped": None, "consec_fail": 0}
lock = threading.Lock()
q = queue.Queue()
for p in GRID:
    q.put(p)


def worker(gpu):
    while True:
        with lock:
            if state["stopped"]:
                return
        try:
            p = q.get_nowait()
        except queue.Empty:
            return
        with lock:
            state["running"].add(p["name"])
        t = time.time()
        try:
            res = do_point(p, gpu)
        except Exception as e:  # noqa: BLE001
            log("exception", p["name"], repr(e)[:300])
            res = "fail"
        with lock:
            state["running"].discard(p["name"])
            state[res] += 1
            if res == "fail":
                state["fails"].append(p["name"]); state["consec_fail"] += 1
            elif res == "ok":
                state["consec_fail"] = 0
            if time.time() - T0 > MAX_HOURS * 3600 and not state["stopped"]:
                state["stopped"] = f"ND_MAX_HOURS={MAX_HOURS} reached"
            if state["consec_fail"] >= 3 and not state["stopped"]:
                state["stopped"] = "3 consecutive failed points (stop rule)"
        log(f"{res:4s} {p['name']} {time.time() - t:6.0f}s (gpu {gpu})")


def write_status(final=False):
    with lock:
        s = dict(state)
        s["running"] = sorted(s["running"])
    txt = (f"# status: elicit_frontier (Kaggle kernel)\n\nstarted {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(T0))}, device {DEV}, "
           f"gpus {NGPU}, workers {NW}, torch {torch.__version__}, shard {SHARD}\npoints {len(GRID)}: ok {s['ok']}, skipped {s['skip']}, failed {s['fail']}, "
           f"pending {q.qsize()}, running {s['running']}; elapsed {(time.time() - T0) / 3600:.2f} h\n")
    if s["fails"]:
        txt += f"failed: {s['fails']}\n"
    if final:
        pending = q.qsize()
        txt += f"\nDONE {utc()}\n" if s["fail"] == 0 and pending == 0 else f"\nQUARANTINE {utc()} {s['fail']} failed, {pending} pending ({s['stopped'] or 'see failed'})\n"
    with open(f"{E}/status.md", "w") as f:
        f.write(txt)


threads = [threading.Thread(target=worker, args=(i % max(1, NGPU),), daemon=True) for i in range(NW)]
for t in threads:
    t.start()
while any(t.is_alive() for t in threads):
    write_status()
    time.sleep(30)
write_status(final=True)
log(open(f"{E}/status.md").read())

# ---- 5. summary, tarball, best-effort upload -------------------------------------------------------------------
rows = []
for d in sorted(glob.glob(f"{PTS}/*")):
    if not os.path.exists(f"{d}/best.json"):
        continue
    b = json.load(open(f"{d}/best.json"))
    r = json.load(open(f"{d}/lr{b['best_lr']:g}.json"))
    smp = json.load(open(f"{d}/sample.json")) if os.path.exists(f"{d}/sample.json") else {}
    rows.append({k: r.get(k) for k in ("ckpt", "random_init", "budget", "k", "pool_size", "mask_seed", "lr", "epochs", "best_epoch", "stopped",
                                        "train0", "val0", "test0", "val", "test", "train_final", "mdl_bits", "mdl0_bits", "compression_bits",
                                        "loss_improvement_test", "changed_entries", "train_secs")}
                | dict(point=os.path.basename(d), best_lr_edge=b["edge"], val_by_lr=b["val_by_lr"],
                       sample_completed=smp.get("sample_completed"), sample_n=smp.get("sample_n"), sample_secs=smp.get("sample_secs")))
json.dump(rows, open(f"{E}/summary.json", "w"), indent=1)
for f_ in glob.glob(f"{PTS}/*/*.adapter.pt"):  # full-FT states (38 MB) go; LoRA adapters (~1 MB) stay so a resume only re-samples
    if os.path.basename(os.path.dirname(f_)).endswith("_full"):
        os.remove(f_)
tar = shutil.make_archive(f"{E}/out", "gztar", E, "points")
log(f"summary.json {len(rows)} points; {tar} {os.path.getsize(tar)} bytes")
try:
    from kaggle_secrets import UserSecretsClient  # only on Kaggle

    tok = UserSecretsClient().get_secret("HF_TOKEN")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"], check=True)
    dest = f"hf://buckets/cyu-later/nd-rl/finetuning/elicit_frontier/out_{utc().replace(':', '')}.tar.gz"
    subprocess.run(["hf", "buckets", "cp", tar, dest], check=True, env=dict(os.environ, HF_TOKEN=tok))
    log("uploaded", dest)
except Exception as e:  # noqa: BLE001
    log("no HF upload:", repr(e)[:200])
log("kernel finished")
