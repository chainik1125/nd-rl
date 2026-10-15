"""edl_trajectory — Kaggle script kernel (finetuning, plan F2 cheap version). Runs top to bottom under Save & Run All.

Launch (from the repo root, legacy Kaggle API key in ~/.kaggle/kaggle.json):
    kaggle kernels push -p experiments/finetuning/edl_trajectory/kaggle

Inputs (attached by kernel-metadata.json, mounted read-only under /kaggle/input/):
    nd-rl-dan-inputs    ckpts/ (3 bases + ladder r1-r8 x 3 seeds), code/nd-takehome-0c492902/ (Dan's worktree), MD5SUMS.txt
    nd-rl-code-streams  code/nd-rl-code-<commit>/code/ (our code snapshot), streams/s{0,1,2}/ (EDL streams + manifest.json)
Outputs under /kaggle/working/edl_trajectory/: runs/<name>.jsonl and .log (one per prequential run), status.md,
summary.json (every final row), runs.tar.gz; best-effort copy of the tarball to hf://buckets/cyu-later/nd-rl/finetuning/
edl_trajectory/ when the HF_TOKEN secret exists.

Grid (addendum 2026-10-15, Charles): ladder seeds ND_SEEDS (default 0,1), checkpoints ND_ROUNDS (default base, r2, r4, r8);
stream new_s (never solved by seed s's base in round 1, proofs from the donor ladder) at orderings 0, 1, 2; plus ctrl_s for base
and r8 at ordering 0. 14 runs per seed, 28 in all (the original 87-run grid was 3 seeds x base, r1..r8); full arm, lr 3e-4,
2 passes (edl_mock's recipe). kaggle_shards/s<i>/ sets ND_SEEDS to one seed per shard kernel (nd-rl-edl-trajectory-s<i>). Dispatch order: ordering 0 for every (seed, round) first, so an early stop still leaves a
complete ordering. Resumable: a run whose .jsonl ends with a final row is skipped.

Local dry run (laptop CPU, two tiny runs):  ND_INPUT=<fake input tree> ND_WORK=<scratch> ND_SMOKE=1 ND_DEVICE=cpu \
    code/.venv/bin/python experiments/finetuning/edl_trajectory/kaggle/edl_f2_kernel.py
Knobs: ND_MAX_HOURS (default 6: stop dispatching after this), ND_WORKERS (default: one per visible GPU), ND_DEVICE.
"""
import glob, hashlib, json, os, queue, shutil, subprocess, sys, threading, time

T0 = time.time()
INPUT = os.environ.get("ND_INPUT", "/kaggle/input")
WORK = os.environ.get("ND_WORK", "/kaggle/working")
SMOKE = os.environ.get("ND_SMOKE") == "1"
MAX_HOURS = float(os.environ.get("ND_MAX_HOURS", "6"))
DRY = os.environ.get("ND_DRY") == "1"  # stop after the integrity checks


def mount(slug):
    """A dataset's mount: /kaggle/input/<slug> on older images, /kaggle/input/datasets/<user>/<slug> on newer ones."""
    hits = [d for d in sorted(glob.glob(f"{INPUT}/{slug}") + glob.glob(f"{INPUT}/datasets/*/{slug}") + glob.glob(f"{INPUT}/*/{slug}")) if os.path.isdir(d)]
    assert hits, f"dataset {slug} not found under {INPUT}: {sorted(glob.glob(f'{INPUT}/*'))} / {sorted(glob.glob(f'{INPUT}/*/*'))}"
    return hits[0]


DAN = mount("nd-rl-dan-inputs")
CS = mount("nd-rl-code-streams")
FORK = f"{DAN}/code/nd-takehome-0c492902"
CK = f"{DAN}/ckpts"
E = f"{WORK}/edl_trajectory"
RUNS = f"{E}/runs"
# not /kaggle/working/code: a `code` directory there shadows the stdlib module for Kaggle's post-run nbconvert (kernel ends ERROR)
CODE = os.environ.get("ND_CODE", f"{WORK}/nd_rl_code" if "ND_WORK" in os.environ else "/tmp/nd_rl_code")
os.makedirs(RUNS, exist_ok=True)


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


# ---- 1. code snapshot, Dan's worktree, device -------------------------------------------------------------------
snaps = sorted(os.path.dirname(os.path.dirname(f)) for f in glob.glob(f"{CS}/**/finetuning/edl_mock.py", recursive=True))
assert len(snaps) == 1, f"expected exactly one code snapshot under {CS}, found {snaps}"
if not os.path.isdir(CODE):
    shutil.copytree(snaps[0], CODE)  # the input mount is read-only; edl_mock.py only needs torch + Dan's modules
EDL = f"{CODE}/finetuning/edl_mock.py"
assert os.path.isfile(EDL) and os.path.isfile(f"{FORK}/state_train.py"), (EDL, FORK)
import torch  # noqa: E402

DEV = os.environ.get("ND_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
NGPU = torch.cuda.device_count() if DEV == "cuda" else 0
NW = int(os.environ.get("ND_WORKERS", max(1, NGPU)))
log(f"code snapshot {os.path.basename(os.path.dirname(snaps[0]))}; torch {torch.__version__}; device {DEV}; "
    f"gpus {NGPU} ({[torch.cuda.get_device_name(i) for i in range(NGPU)]}); workers {NW}; smoke {SMOKE}")

# ---- 1b. resume from an attached previous run (kaggle_resume/kernel-metadata.json lists this kernel as a source) ----
restored = 0
for src in sorted(d for d in glob.glob(f"{INPUT}/**/nd-rl-edl-trajectory*", recursive=True) if os.path.isdir(d)):
    for fn in glob.glob(f"{src}/**/runs/*.jsonl", recursive=True):
        dst = f"{RUNS}/{os.path.basename(fn)}"
        try:
            final = json.loads(open(fn).read().strip().splitlines()[-1]).get("kind") == "final"
        except (OSError, IndexError, ValueError):
            final = False
        if final and not os.path.exists(dst):
            shutil.copy(fn, dst)
            restored += 1
    log(f"resume: restored {restored} finished runs from {src}")

# ---- 2. grid ---------------------------------------------------------------------------------------------------
COMMON = ["--arm", "full", "--lr", "3e-4", "--epochs", "2"]
if SMOKE:
    COMMON = ["--arm", "full", "--lr", "3e-4", "--epochs", "0.25", "--prefixes", "0,8"]


SEEDS = [int(x) for x in os.environ.get("ND_SEEDS", "0,1").split(",")]  # addendum 2026-10-15: 2 seeds (kaggle_shards/ sets one per shard)
ROUNDS = os.environ.get("ND_ROUNDS", "base,2,4,8").split(",")  # addendum 2026-10-15: base, r2, r4, r8 (was base, r1..r8)


def grid():
    runs = []
    for s in SEEDS:
        D = f"{CS}/streams/s{s}"
        cks = [("base", f"stage1_best12_s{s}_b1200.pt")] + [(f"r{r}", f"la_T1_best12_s{s}_r{r}.pt") for r in range(1, 9)]
        for ri, (tag, ck) in enumerate(cks):
            if tag not in ROUNDS and tag.lstrip("r") not in ROUNDS:
                continue
            for o in (0, 1, 2):
                runs.append(dict(name=f"new_{tag}_s{s}_o{o}", ckpt=ck, stream="new", order=o, data=D, key=(o, s, ri)))
        for ri, (tag, ck) in ((0, cks[0]), (8, cks[-1])):
            runs.append(dict(name=f"ctrl_{tag}_s{s}_o0", ckpt=ck, stream="ctrl", order=0, data=D, key=(0, s, 10 + ri)))
    runs.sort(key=lambda r: r["key"])
    if SMOKE:
        runs = [r for r in runs if r["name"] in ("new_base_s0_o0", "new_r8_s0_o0")]
    return runs


GRID = grid()

# ---- 3. integrity: md5 of every checkpoint and stream file we will touch ---------------------------------------
sums = {}
with open(f"{DAN}/MD5SUMS.txt") as f:
    for l in f:
        h, p = l.split(None, 1)
        sums[p.strip()] = h
bad = []
for ck in sorted({r["ckpt"] for r in GRID}):
    want = sums.get(f"ckpts/{ck}")
    got = md5(f"{CK}/{ck}")
    if want != got:
        bad.append((ck, want, got))
for D in sorted({r["data"] for r in GRID}):
    man = json.load(open(f"{D}/manifest.json"))
    for st in man["streams"].values():
        for sp in st["files"].values():
            got = md5(f"{D}/{sp['file']}")
            if got != sp["md5"]:
                bad.append((f"{D}/{sp['file']}", sp["md5"], got))
assert not bad, f"md5 mismatches: {bad}"
log(f"md5 ok for {len({r['ckpt'] for r in GRID})} checkpoints and the stream files; grid {len(GRID)} runs")
log(f"paths: DAN={DAN} CS={CS} FORK={FORK} CK={CK} CODE={CODE}")
if DRY:
    log("ND_DRY=1: stopping after the integrity checks")
    raise SystemExit(0)


# ---- 4. workers ------------------------------------------------------------------------------------------------
def is_done(out):
    try:
        last = open(out).read().strip().splitlines()[-1]
        return json.loads(last).get("kind") == "final"
    except (OSError, IndexError, ValueError):
        return False


state = {"ok": 0, "fail": 0, "skip": 0, "running": set(), "fails": [], "stopped": None, "consec_fail": 0}
lock = threading.Lock()
q = queue.Queue()
for r in GRID:
    q.put(r)


def run_one(r, gpu):
    out = f"{RUNS}/{r['name']}.jsonl"
    if is_done(out):
        return "skip"
    cmd = [sys.executable, EDL, "--ckpt", f"{CK}/{r['ckpt']}", "--train", f"{r['data']}/stream_{r['stream']}_train.jsonl",
           "--held", f"{r['data']}/stream_{r['stream']}_held.jsonl", "--device", DEV, "--order_seed", str(r["order"]),
           "--out", out] + COMMON
    env = dict(os.environ, DAN_FORK=FORK, ND_OFFLINE="1", THREADS="2", PYTHONUNBUFFERED="1")
    if DEV == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with open(f"{RUNS}/{r['name']}.log", "w") as f:
        f.write("# " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=CODE)
    return "ok" if p.returncode == 0 and is_done(out) else "fail"


def worker(gpu):
    while True:
        with lock:
            if state["stopped"]:
                return
        try:
            r = q.get_nowait()
        except queue.Empty:
            return
        with lock:
            state["running"].add(r["name"])
        t = time.time()
        res = run_one(r, gpu)
        with lock:
            state["running"].discard(r["name"])
            state[res] += 1
            if res == "fail":
                state["fails"].append(r["name"]); state["consec_fail"] += 1
            elif res == "ok":
                state["consec_fail"] = 0
            if time.time() - T0 > MAX_HOURS * 3600 and not state["stopped"]:
                state["stopped"] = f"ND_MAX_HOURS={MAX_HOURS} reached"
            if state["consec_fail"] >= 3 and not state["stopped"]:
                state["stopped"] = "3 consecutive failed runs (stop rule)"
        log(f"{res:4s} {r['name']} {time.time() - t:6.0f}s (gpu {gpu})")


def write_status(final=False):
    with lock:
        s = dict(state)
        s["running"] = sorted(s["running"])
    txt = (f"# status: edl_trajectory (Kaggle kernel)\n\nstarted {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(T0))}, "
           f"device {DEV}, gpus {NGPU}, workers {NW}, torch {torch.__version__}\n"
           f"grid {len(GRID)}: ok {s['ok']}, skipped(done earlier) {s['skip']}, failed {s['fail']}, "
           f"pending {q.qsize()}, running {s['running']}; elapsed {(time.time() - T0) / 3600:.2f} h\n")
    if s["fails"]:
        txt += f"failed: {s['fails']}\n"
    if final:
        pending = q.qsize()
        if s["fail"] == 0 and pending == 0:
            txt += f"\nDONE {utc()}\n"
        else:
            txt += f"\nQUARANTINE {utc()} {s['fail']} failed, {pending} pending ({s['stopped'] or 'see failed'})\n"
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
finals = []
for fn in sorted(glob.glob(f"{RUNS}/*.jsonl")):
    rows = [json.loads(l) for l in open(fn) if l.strip()]
    if rows and rows[-1].get("kind") == "final":
        finals.append(dict(rows[-1], run=os.path.basename(fn)[:-6], block0_bits=rows[0]["block_bits_per_example"],
                           start_held_nats_per_token=rows[0]["held_nats_per_token"]))
json.dump(finals, open(f"{E}/summary.json", "w"), indent=1)
tar = shutil.make_archive(f"{E}/runs", "gztar", RUNS)
log(f"summary.json {len(finals)} finals; {tar} {os.path.getsize(tar)} bytes")

try:
    from kaggle_secrets import UserSecretsClient  # only exists on Kaggle

    tok = UserSecretsClient().get_secret("HF_TOKEN")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"], check=True)
    dest = f"hf://buckets/cyu-later/nd-rl/finetuning/edl_trajectory/runs_{utc().replace(':', '')}.tar.gz"
    subprocess.run(["hf", "buckets", "cp", tar, dest], check=True, env=dict(os.environ, HF_TOKEN=tok))
    log("uploaded", dest)
except Exception as e:  # the kernel output keeps the files regardless
    log("no HF upload:", repr(e)[:200])
log("kernel finished")
