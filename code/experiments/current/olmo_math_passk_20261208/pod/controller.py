#!/usr/bin/env python3
"""controller.py: chain stages A -> B -> C -> D of the maths pass@k run on a two-GPU pod (SERRANO).

Runs on serrano under setsid + nohup (`start`), never on the pod. It works out where the run is
from the pod's `math_lib.py status --json` and its own step markers, so it may be stopped, crash
or halt and be started again at any point (RUNBOOK section 11). Plan, two lanes, TENSOR_PARALLEL=1:

  A  started by hand (any queue names): lane 0 A s2300, lane 1 A dpo (every problem x 4).
  A done -> fetch A (FETCH_OK), grade both (grade_math.py), select_curated.py --step candidates,
     analyze.py benchmark (saved), start B: lane 0 B s2300, lane 1 B dpo (candidates x 8; the
     weights stay on disk: these queues delete nothing).
  B done -> fetch B, grade, select_curated.py --step curated (up to 12 problems), then
     lane 0: queue qC0 = C on s2300 s1600 s1100 s0750 s0500 s0100, 32 draws per curated problem
             (prefetch of the next checkpoint, finished weights deleted, dpo kept);
     lane 1: C dpo (32 draws), then stage-D rounds: fetch + grade the pre-RL rows, analyze.py
             stage-d --next (primary grade; reader labels only if --labels names an existing file)
             gives the next round's pid:n list; D<r> runs on lane 1 (one part per distinct n);
             stop when the list is empty or after D7. Budget rule: a round is not started once
             the spend (pod time x price) is at or above --d-budget-stop ($285): D_STOPPED_BUDGET
             (spend, pids left), and D counts as finished. Every queue keeps dpo (KEEP_WEIGHTS)
             until D is finished.
  Lane 1 idle (D finished or stopped) and lane 0 with >= 2 checkpoints not started (not
     downloading, not sampling): the LAST of them is removed from qC0's file (atomically, on the
     pod; the queue reads its file by line index after each job, so the lines it runs next do not
     change) and run on lane 1; repeated each time lane 1 is idle again.
  Ladder (Amendment 2; --no-ladder turns it off): at the first tick the weights of s0100 and s0500
     are HELD on the pod (math_pod.sh hold: qC0's cleanup, which asks math_lib.py needed before
     every deletion, then keeps them). Once qC0 is DONE and C/s0100, C/s0500 are DONE, they are
     fetched and graded; `analyze.py ladder --next` (stage C of dpo, s0100, s0500, the graded D
     rounds, the graded ladder waves) lists `checkpoint pid n`; the list runs on lane 0 as wave
     L<w> (queue qL<w>; one job per checkpoint, parts if n differs; nothing deleted). The analysis
     is rerun when an input changed (a D round or a wave graded, D finished, the labels file); an
     empty list waits for stage D, and after D is finished ends the ladder (LADDER_DONE; holds
     released). Budget rule: a wave is not started if the spend so far plus its projected cost
     (hours x --price) would pass --extra-budget-stop ($390): LADDER_DECLINED_BUDGET, the final
     ladder analysis with --budget-stop, holds released. Any ladder error stops the ladder only
     (LADDER_HALT; stages C and D go on).
  Every C job done, D finished and the ladder finished or stopped -> fetch C (FETCH_OK),
     CONTROLLER_DONE, exit 0. Continuation jobs (X tags, Amendment 3) are started by hand
     (math_pod.sh continue); the controller ignores them (not planned, not in its failure checks or
     in the measured tokens per draw), except that a lane they occupy is busy.
  At every start: grade_math.py --selftest with --grade-py (halt if any reference fails).

Every step writes one line to controller.log: UTC time, what happened, draws done, running jobs
with tokens per second, the cost so far (pod time since --pod-created x --price) and the projected
total (so far + the remaining work by budget.py, the longer lane, stage D at its upper bound
until D is finished, then "central guess": half the problems in each remaining round).
Projected total > --budget-warn ($280): a BUDGET_WARN line and nothing else (the D budget rule
above is separate; the controller never enqueues the optional stages E or F).

Failure policy: FETCH_INCOMPLETE / FETCH_MISMATCH, a FAILED (and not being retried) or dead job, a
stopped queue, a queue that ended without its jobs, a grader or analysis error, or anything
unexpected -> CONTROLLER_HALT <reason>, no new work, exit 2. It never stops, restarts or deletes
the pod, never stops or kills a job and never deletes results. A rerun after a halt or a crash
continues from the markers. One instance per alias (flock on controller.lock), a pid file; polls
the pod at most every 2 minutes (--poll >= 120 s; only the fake pod rp-dryrun may poll faster);
grades one file at a time, pinned to at most 2 CPU cores.

Connection errors: a failed ssh during a status poll, fetch, push / launch or rebalance check is
retried up to 3 times, --retry-wait (120 s) apart, each retry logged (SSH_RETRY); it halts only
when all fail. Before a launch is retried the pod is asked whether the queue exists already (a
lost answer must not start a queue twice); a rebalance retry reuses its move token, so a move
whose answer was lost is reported again, not repeated. FETCH_INCOMPLETE and FETCH_MISMATCH are not
connection errors: they halt at once.

Push guard: at every start the sha256 of each file a push stages (pod/*.sh, pod/*.py, budget.py,
checkpoints.csv, grade_math.py, problems/problems.jsonl) is written to push_guard.json; before
every launch (each pushes) they are compared, and a change halts the run ("pod files changed
since start") before anything is pushed. The pid lists the controller writes are exempt. A
restart re-records the hashes: restarting is how an intended change is accepted.

MAX_NUM_SEQS for every queue it launches comes from --max-num-seqs (default 40; written to
settings.json and to the CONTROLLER_START line), never from the caller's environment.

  python3 pod/controller.py start  --alias rp-mp2 --pod-created 2026-12-08T20:44:15Z
  python3 pod/controller.py status --alias rp-mp2
  python3 pod/controller.py stop   --alias rp-mp2
  python3 pod/controller.py run    ...   (foreground; `start` runs this detached)
State: $MP_DATA/controller_<alias>/ (controller.log, steps/, problems/ (the pid lists it pushes:
math_pod.sh runs with PROBLEMS_DIR there), graded/, selection/, results/, queues/, logs/).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

P = Path(__file__).resolve().parent
X = P.parent
sys.path.insert(0, str(X))
sys.path.insert(0, str(P))
import budget  # noqa: E402
import math_lib  # noqa: E402

FINAL, PRE = "s2300", "dpo"
LANE0_C = ("s2300", "s1600", "s1100", "s0750", "s0500", "s0100")
ALL_C = (*LANE0_C, PRE)
DRAWS = {"A": 4, "B": 8, "C": 32}
D_ROUNDS = (32,) * 7  # stage-D rounds D1-D7 (the n of each problem comes from analyze.py's list)
D_MAX_EXTRA = 224  # stage-D draws per problem at most (256 fresh with stage C's 32)
N_CURATED_MAX = 12
LADDER_CK = ("s0100", "s0500")  # Amendment 2: the only checkpoints that draw beyond stage C
LADDER_ROUNDS_MAX = {"s0100": 3, "s0500": 1}  # extra rounds of 32 per problem (caps 128 and 64)
LADDER_WAVES = 9  # tags L1-L9
L_ROUND = 32
MIN_POLL_S = 120
L_CENTRAL, R_CENTRAL = 19_000, 1_300
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=60"]
RETRIES, RETRY_WAIT_S = 3, 120
# set per launch by the controller only; never inherited from the caller's shell
LAUNCH_VARS = ("GPUS", "TENSOR_PARALLEL", "DELETE_WEIGHTS", "KEEP_WEIGHTS", "SAMPLING", "IDLE_WAIT")
LAUNCH_VARS += ("SEED_POD_OFFSET", "MAX_NUM_SEQS")
DEFAULT_GRADE_PY = "/scratch/cowifornia/nd-rl/olmo_math/venv_grade_math/bin/python"
DEFAULT_DAN_SRC = "/scratch/cowifornia/nd-rl/olmo_elicit/ext/nd-takehome"
DAN_COMMIT = "8e744a89"
DAN_SHA = {
    "grade.py": "7515f1819b43d0a74c808f425275666a0f09d9594dd785d0de1db9f8288e378a",
    "oi_math_utils.py": "757ea66e5367d76656aa93b8a7365bd47084f4517eed144bf258fc3ea73d7f09",
}


class Halt(Exception):
    """Stop enqueueing, log CONTROLLER_HALT, exit 2."""


class Retryable(Exception):
    """A connection error: retried up to RETRIES times, then a Halt."""


def utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def parse_utc(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_pids(p: Path) -> list[str]:
    if not p.exists():
        return []
    return [
        ln.split("#", 1)[0].strip() for ln in p.read_text().splitlines() if ln.split("#")[0].strip()
    ]


def two_cpus() -> list[int]:
    return sorted(os.sched_getaffinity(0))[-2:]


def group_next(
    nxt: dict[str, int], rnd: int, curated: list[str]
) -> list[tuple[str, int, list[str]]]:
    """Round rnd's jobs from analyze.py's pid:n list: one job per distinct n (tag D<r>, or D<r>p<k>
    when the list has several n), pids in curated order."""
    if not 1 <= rnd <= len(D_ROUNDS):
        raise Halt(f"stage-D round {rnd} is outside 1-{len(D_ROUNDS)}")
    bad = [p for p in nxt if p not in curated]
    if bad:
        raise Halt(f"stage-D list names problems outside the curated set: {bad[:5]}")
    if any(not 1 <= n <= D_MAX_EXTRA for n in nxt.values()):
        raise Halt(f"stage-D list asks for an impossible number of draws: {nxt}")
    ns = sorted(set(nxt.values()), reverse=True)
    if len(ns) > 9:
        raise Halt("stage-D list has more than 9 different draw counts")
    out = []
    for k, n in enumerate(ns, 1):
        pids = [p for p in curated if nxt.get(p) == n]
        tag = f"D{rnd}" if len(ns) == 1 else f"D{rnd}p{k}"
        math_lib.parse_tag(tag)
        out.append((tag, n, pids))
    return out


def parse_ladder_next(text: str, curated: list[str], steps: dict[str, str]) -> dict:
    """analyze.py ladder --next lines `checkpoint pid n` (checkpoint name, or its RL step) ->
    {ckpt: {pid: n}}."""
    out: dict[str, dict[str, int]] = {}
    for ln in text.splitlines():
        if not ln.strip():
            continue
        f = ln.split()
        if len(f) != 3 or not f[2].isdigit():
            raise Halt(f"bad line in the ladder list: {ln!r}")
        ck = steps.get(f[0], f[0])
        if ck not in LADDER_CK:
            raise Halt(f"ladder list names checkpoint {f[0]}: only {LADDER_CK} draw beyond C")
        if f[1] not in curated:
            raise Halt(f"ladder list names a problem outside the curated set: {f[1]}")
        if not 1 <= int(f[2]) <= L_ROUND:
            raise Halt(f"ladder list asks for {f[2]} draws (a round is at most {L_ROUND})")
        if f[1] in out.setdefault(ck, {}):
            raise Halt(f"ladder list names {ck} {f[1]} twice")
        out[ck][f[1]] = int(f[2])
    return out


def group_ladder(nxt: dict, wave: int, curated: list[str]) -> list[tuple[str, str, int, list]]:
    """Wave w's jobs: per checkpoint (s0100 first) one job per distinct n (tag L<w>, or L<w>p<k>
    when the checkpoint's lines have several n), pids in curated order."""
    if not 1 <= wave <= LADDER_WAVES:
        raise Halt(f"ladder wave {wave} is outside 1-{LADDER_WAVES}")
    out = []
    for ck in LADDER_CK:
        d = nxt.get(ck) or {}
        ns = sorted(set(d.values()), reverse=True)
        for k, n in enumerate(ns, 1):
            tag = f"L{wave}" if len(ns) == 1 else f"L{wave}p{k}"
            math_lib.parse_tag(tag)
            out.append((tag, ck, n, [p for p in curated if d.get(p) == n]))
    return out


def parse_next(text: str) -> dict[str, int]:
    out = {}
    for ln in text.split():
        pid, _, n = ln.partition(":")
        if not pid or not n.isdigit() or pid in out:
            raise Halt(f"bad line in the stage-D list: {ln!r}")
        out[pid] = int(n)
    return out


# remote: remove the last not-started line of a running queue (run on the pod with its python)
MOVE_SCRIPT = r"""
import json, os, shutil, sys, time
root, models, name, token = sys.argv[1:5]
q = os.path.join(root, "queues", name); st = os.path.join(q, "state")
ml = os.path.join(q, "moved.log")
def done(msg):
    print(msg); sys.exit(0)
if os.path.exists(ml):  # a retry of a move whose answer was lost: report it again
    for rec in open(ml).read().splitlines():
        if rec.endswith(" token=" + token):
            done("MOVED " + rec.split(" MOVED ", 1)[1].split(" | ", 1)[0])
if not os.path.exists(os.path.join(st, "RUNNING")):
    done("NO_MOVE queue %s is not running" % name)
try:
    os.kill(int(open(os.path.join(st, "pid")).read().split()[0]), 0)
except Exception:
    done("NO_MOVE queue %s: its process is gone" % name)
cur = os.path.join(st, "current")
if not os.path.exists(cur):
    done("NO_MOVE queue %s has not started a line yet" % name)
started = int(open(cur).read().split()[0])
raw = open(os.path.join(q, "queue.txt")).read().splitlines()
lines = [ln.split("#", 1)[0].split() for ln in raw]
lines = [ln for ln in lines if ln]
def fresh(ln):
    out_d = os.path.join(root, "out", ln[0], ln[1])
    return not os.path.exists(out_d) and not os.path.exists(os.path.join(models, ln[1]))
waiting = [ln for i, ln in enumerate(lines) if i >= started and fresh(ln)]
if len(waiting) < 2:
    done("NO_MOVE %d line(s) of %s not started (need 2)" % (len(waiting), name))
last = lines[-1]
if waiting[-1] is not last:
    done("NO_MOVE the last line of %s has started or its weights are on disk" % name)
ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
shutil.copy2(os.path.join(q, "queue.txt"), os.path.join(q, "queue.txt.before_move_" + ts))
tmp = os.path.join(q, "queue.txt.tmp")
with open(tmp, "w") as f:
    f.write("".join(" ".join(ln) + "\n" for ln in lines[:-1]))
os.replace(tmp, os.path.join(q, "queue.txt"))
with open(ml, "a") as f:
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    f.write("%s MOVED %s | by the controller, token=%s\n" % (now, " ".join(last), token))
print("MOVED " + " ".join(last))
"""


class Controller:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.alias = a.alias
        self.mp_data = Path(
            os.environ.get("MP_DATA", "/scratch/cowifornia/nd-rl/olmo_elicit/math_passk")
        )
        self.dir = self.mp_data / f"controller_{self.alias}"
        self.steps = self.dir / "steps"
        self.mirror = self.dir / "problems"
        self.graded = self.dir / "graded"
        self.sel = self.dir / "selection"
        self.res = self.dir / "results"
        self.qdir = self.dir / "queues"
        self.logs = self.dir / "logs"
        self.runs = self.mp_data / f"runs_{self.alias}" / "out"
        self.src_problems = Path(os.environ.get("PROBLEMS_DIR") or X / "problems")
        self.pod_root = os.environ.get("POD_ROOT", "/workspace/mp")
        self.pod_models = os.environ.get("POD_MODELS", "/workspace/models")
        self.pod_py = os.environ.get("POD_PY", "python")
        renv = (
            f"MP_ROOT={self.pod_root} MODELS_ROOT={self.pod_models} "
            f"DAN_ROOT={os.environ.get('POD_DAN', '/workspace/nd-takehome')} PY={self.pod_py} "
            f"{os.environ.get('POD_ENV', '')}"
        )
        self.renv = renv.strip()
        self.created = parse_utc(a.pod_created) if a.pod_created else None
        self.stop_requested = False
        self.status: dict = {"jobs": [], "queues": []}
        self.last_warn = None
        self.last_note = ""
        self.ladder_key: str | None = None

    # ---- files and markers ---------------------------------------------------------------------
    def setup_dirs(self) -> None:
        for d in (self.steps, self.mirror, self.graded, self.sel, self.res, self.qdir, self.logs):
            d.mkdir(parents=True, exist_ok=True)

    def done(self, name: str) -> bool:
        return (self.steps / f"{name}.json").exists()

    def marker(self, name: str) -> dict:
        p = self.steps / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def mark(self, name: str, **info) -> dict:
        info["utc"] = utc()
        tmp = self.steps / f"{name}.json.tmp"
        tmp.write_text(json.dumps(info, indent=1) + "\n")
        os.replace(tmp, self.steps / f"{name}.json")
        return info

    def log(self, event: str, msg: str = "") -> None:
        line = f"{utc()} {event} {msg}".rstrip() + self.suffix()
        with open(self.dir / "controller.log", "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    # ---- the pod -------------------------------------------------------------------------------
    def ssh(
        self, cmd: str, stdin: str | None = None, timeout: int = 300
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["ssh", *SSH_OPTS, self.alias, cmd], input=stdin, capture_output=True, text=True,
            timeout=timeout,
        )  # fmt: skip

    def sleep(self, s: float) -> None:
        t_end = time.time() + s
        while time.time() < t_end:
            if self.stop_requested or (self.dir / "STOP").exists():
                raise KeyboardInterrupt
            time.sleep(min(5.0, max(0.0, t_end - time.time())))

    def retry(self, what: str, once, before_retry=None):
        """once() raises Retryable on a connection error: retried RETRIES times, retry_wait apart
        (before_retry() first; a true result ends the retries with that result)."""
        for k in range(RETRIES + 1):
            if k:
                self.sleep(self.a.retry_wait)
                if before_retry is not None:
                    got = before_retry()
                    if got:
                        return got
            try:
                return once()
            except Retryable as e:
                if k == RETRIES:
                    raise Halt(f"{what}: failed {RETRIES + 1} times, last: {e}") from e
                self.log("SSH_RETRY", f"{what} failed ({str(e)[:200]}); retry {k + 1} of "
                         f"{RETRIES} in {self.a.retry_wait:.0f} s")  # fmt: skip
        raise AssertionError("unreachable")

    def pod_status(self) -> dict:
        lib = f"{self.pod_root}/pod/math_lib.py"
        cmd = f"env {self.renv} {self.pod_py} {lib} status {self.pod_root} --json"

        def once() -> dict:
            try:
                r = self.ssh(cmd, timeout=180)
            except subprocess.TimeoutExpired as e:
                raise Retryable("timed out") from e
            if r.returncode != 0:
                raise Retryable(r.stderr.strip()[-300:] or f"rc={r.returncode}")
            try:
                return json.loads(r.stdout)
            except json.JSONDecodeError as e:
                raise Retryable(f"unreadable status ({r.stdout[:100]!r})") from e

        self.status = self.retry(f"status of {self.alias}", once)
        return self.status

    # ---- push guard ----------------------------------------------------------------------------
    def guard_files(self) -> dict[str, Path]:
        fs = {f"pod/{p.name}": p for p in sorted([*P.glob("*.sh"), *P.glob("*.py")])}
        fs["budget.py"] = X / "budget.py"
        fs["checkpoints.csv"] = Path(os.environ.get("CKPT_CSV_LOCAL") or X / "checkpoints.csv")
        fs["grade_math.py"] = X / "grade_math.py"
        fs["problems/problems.jsonl"] = self.mirror / "problems.jsonl"
        return fs

    def guard_hashes(self) -> dict[str, str | None]:
        return {k: sha256(p) if p.exists() else None for k, p in self.guard_files().items()}

    def guard_record(self) -> None:
        (self.dir / "push_guard.json").write_text(json.dumps(self.guard_hashes(), indent=1) + "\n")

    def guard_check(self) -> None:
        rec = json.loads((self.dir / "push_guard.json").read_text())
        now = self.guard_hashes()
        changed = sorted(k for k in rec.keys() | now.keys() if rec.get(k) != now.get(k))
        if changed:
            raise Halt(f"pod files changed since start: {', '.join(changed)} (nothing pushed; "
                       "restart the controller to accept an intended change)")  # fmt: skip

    def mp_env(self, **launch) -> dict:
        env = {k: v for k, v in os.environ.items() if k not in LAUNCH_VARS}
        env.update(MP_DATA=str(self.mp_data), PROBLEMS_DIR=str(self.mirror))
        env.update(MAX_NUM_SEQS=str(self.a.max_num_seqs))
        env.update({k: str(v) for k, v in launch.items()})
        return env

    def math_pod(self, *args: str, timeout: int = 9000, **launch) -> tuple[int, str]:
        r = subprocess.run(
            ["bash", str(P / "math_pod.sh"), *args], env=self.mp_env(**launch), capture_output=True,
            text=True, timeout=timeout,
        )  # fmt: skip
        out = (r.stdout + r.stderr).strip()
        with open(self.logs / "math_pod.log", "a") as f:
            f.write(f"== {utc()} math_pod.sh {' '.join(args)} {launch}\n{out}\n")
        return r.returncode, out

    # ---- state from the pod's status -----------------------------------------------------------
    def jobs(self) -> dict[str, dict]:
        return {j["job"]: j for j in self.status.get("jobs", [])}

    def queues(self) -> dict[str, dict]:
        return {q["queue"]: q for q in self.status.get("queues", [])}

    def job_done(self, job: str) -> bool:
        j = self.jobs().get(job)
        return bool(j and j.get("state") == "DONE" and j.get("complete") is True)

    def lane_busy(self, gpu: int) -> bool:
        return any(
            q.get("state") == "RUNNING"
            and q.get("alive") is not False
            and q.get("gpus") == str(gpu)
            for q in self.queues().values()
        )

    def launched(self) -> dict[str, list[list[str]]]:
        """Queues this controller launched: name -> lines."""
        out = {}
        for p in sorted(self.steps.glob("launch_*.json")):
            m = json.loads(p.read_text())
            out[m["queue"]] = m["lines"]
        return out

    def moved(self) -> dict[str, dict]:
        return {json.loads(p.read_text())["ckpt"]: json.loads(p.read_text())
                for p in sorted(self.steps.glob("move_*.json"))}  # fmt: skip

    def d_rounds(self) -> list[dict]:
        out = []
        for r in range(1, len(D_ROUNDS) + 1):
            if self.done(f"d_round_{r}"):
                out.append(self.marker(f"d_round_{r}"))
        return out

    def l_waves(self) -> list[dict]:
        return [self.marker(f"ladder_wave_{w}") for w in range(1, LADDER_WAVES + 1)
                if self.done(f"ladder_wave_{w}")]  # fmt: skip

    def ladder_over(self) -> bool:
        return not self.a.ladder or self.done("ladder_done") or self.done("ladder_halted")

    def planned_jobs(self) -> set[str]:
        js = {f"A/{FINAL}", f"A/{PRE}"}
        if self.done("start_B"):
            js |= {f"B/{FINAL}", f"B/{PRE}"}
        if self.done("start_C"):
            js |= {f"C/{ck}" for ck in ALL_C}
        for rd in self.d_rounds():
            js |= {f"{t}/{PRE}" for t, _, _ in rd["jobs"]}
        return js

    def check_failures(self) -> None:
        jobs, queues = self.jobs(), self.queues()
        running_lines = {}
        for q in queues.values():
            if q.get("state") == "RUNNING" and q.get("alive") is not False:
                cur = str(q.get("current", "-")).split()
                if len(cur) >= 3:
                    running_lines[f"{cur[1]}/{cur[2]}"] = q["queue"]
        for name in sorted(self.planned_jobs()):
            j = jobs.get(name)
            if not j:
                continue
            if j.get("state") == "FAILED" and name not in running_lines:
                raise Halt(
                    f"{name} FAILED and no queue is retrying it: {j.get('marker', '')[:200]}"
                )
            if j.get("state") == "RUNNING" and j.get("alive") is False:
                raise Halt(f"{name} is DEAD: RUNNING marker but its process is gone")
            if j.get("state") == "DONE" and j.get("complete") is not True:
                raise Halt(f"{name} is DONE but its count is not complete")
        moved = set(self.moved())
        for qn, lines in self.launched().items():
            q = queues.get(qn)
            if q is None or qn.startswith("qL"):  # ladder waves: checked by ladder() itself
                continue
            if q.get("state") == "STOPPED":
                raise Halt(f"queue {qn} was stopped (not by this controller)")
            if q.get("state") == "RUNNING" and q.get("alive") is False:
                raise Halt(f"queue {qn} is RUNNING but its process is gone")
            if q.get("state") == "DONE":
                for tag, ck, *_ in lines:
                    job = f"{tag}/{ck}"
                    if qn == "qC0" and ck in moved:
                        continue
                    if not self.job_done(job) and job not in running_lines:
                        raise Halt(f"queue {qn} ended but {job} is not DONE (see its queue.log)")

    # ---- cost ----------------------------------------------------------------------------------
    def measures(self, now: float | None = None) -> tuple[float, float]:
        """L: mean tokens per draw of the complete sampling jobs; R: tokens per second of one
        engine = the generated tokens of every finished and running sampling job (its last
        attempt) over their sampling time (engine ready -> DONE marker, or -> now). The rates
        the jobs last reported are not used: a finished job's last rate is that of its tail
        (a few long draws left), a third or less of its average. Continuation jobs are left out."""
        now = time.time() if now is None else now
        js = [j for n, j in self.jobs().items() if not math_lib.is_cont(n.split("/")[0])]
        toks = [j["mean_n_tok"] for j in js if j.get("complete") and j.get("mean_n_tok")]
        gen = secs = 0.0
        for j in js:
            t0, tok, st = j.get("engine_ready_utc"), j.get("gen_tokens"), j.get("state")
            if not t0 or not tok or st not in ("RUNNING", "DONE"):
                continue
            try:
                t1 = parse_utc(str(j.get("marker", ""))[:20]) if st == "DONE" else now
                dt = t1 - parse_utc(t0)
            except ValueError:
                continue
            if dt >= 300:  # a few minutes of sampling at least
                gen, secs = gen + float(tok), secs + dt
        if secs > 0:
            rate = gen / secs
        else:  # no engine counters yet: the running jobs' reported rates
            rates = [j.get("tok_s_attempt") or j.get("tok_s_recent") for j in js
                     if j.get("state") == "RUNNING"]  # fmt: skip
            rates = [r for r in rates if r]
            rate = statistics.median(rates) if rates else R_CENTRAL
        return (statistics.mean(toks) if toks else L_CENTRAL), rate

    def remaining_hours(self, central: bool = False) -> tuple[float, float, float, bool]:
        """Wall-clock hours of the planned work not yet done (the longer lane), L, R, and whether
        stage D is still projected. Stage-D rounds not yet started: every problem of the last list
        (or every curated problem) in every remaining round (upper bound), or half of them
        (central=True: the central guess)."""
        length, rate = self.measures()
        jobs = self.jobs()
        n_a = len(read_pids(self.mirror / self.a.a_pids)) or 284
        n_b = len(read_pids(self.mirror / "candidates.pids")) or 60
        n_c = len(read_pids(self.mirror / "curated.pids")) or N_CURATED_MAX
        k_c = DRAWS["C"]
        moved = set(self.moved())
        lane: dict[int, list] = {0: [], 1: []}
        lane[0] += [("A", FINAL, n_a, 4), ("B", FINAL, n_b, 8)]
        lane[0] += [("C", ck, n_c, k_c) for ck in LANE0_C if ck not in moved]
        lane[1] += [("A", PRE, n_a, 4), ("B", PRE, n_b, 8), ("C", PRE, n_c, k_c)]
        lane[1] += [("C", ck, n_c, k_c) for ck in moved]
        rounds = self.d_rounds()
        for rd in rounds:
            lane[1] += [(t, PRE, len(pids), n) for t, n, pids in rd["jobs"]]
        waves = self.l_waves()
        for wv in waves:
            lane[0] += [(t, ck, len(pids), n) for t, ck, n, pids in wv["jobs"]]
        if not self.ladder_over():  # waves to come: s0100 3 rounds, s0500 1 (upper bound)
            left = max(0, sum(LADDER_ROUNDS_MAX.values()) - len(waves))
            m_l = -(-n_c // 2) if central else n_c
            lane[0] += [(f"L?{i}", "s0100", m_l, L_ROUND) for i in range(left)]
        bound = False
        if not self.done("d_done"):
            m = len({p for t, n, pids in rounds[-1]["jobs"] for p in pids}) if rounds else n_c
            m = -(-m // 2) if central else m
            for n in D_ROUNDS[len(rounds) :]:
                lane[1].append((f"D?{n}", PRE, m, n))
                bound = True
        hours = {}
        for k, js in lane.items():
            h = 0.0
            for tag, ck, p, n in js:
                j = jobs.get(f"{tag}/{ck}", {})
                if j.get("state") == "DONE":
                    continue
                frac = 0.0
                if j.get("state") == "RUNNING" and j.get("expected"):
                    frac = min(1.0, (j.get("rows") or 0) / j["expected"])
                h += (1 - frac) * budget.sampling_seconds(p, n, length, rate) / 3600
                h += 0 if j.get("state") == "RUNNING" else budget.OVERHEAD_PER_JOB_H
            hours[k] = h
        return max(hours.values()), length, rate, bound

    def suffix(self) -> str:
        if not self.status.get("jobs") and not self.status.get("queues"):
            return ""
        jobs = self.jobs()
        done = sum(j.get("count_present") or 0 for n, j in jobs.items()
                   if j.get("state") == "DONE" and not n.startswith("X"))  # fmt: skip
        run = [f"{n} {j.get('rows') or 0}/{j.get('expected') or '?'}"
               f" {j.get('tok_s_recent') or j.get('tok_s_attempt') or '-'} tok/s"
               for n, j in sorted(jobs.items()) if j.get("state") == "RUNNING"]  # fmt: skip
        s = f" | draws done {done:,}; running: {', '.join(run) or 'none'}"
        if self.created is not None:
            spent_h = max(0.0, time.time() - self.created) / 3600
            rem, length, rate, bound = self.remaining_hours()
            rem_c, *_ = self.remaining_hours(central=True)
            spent, proj = spent_h * self.a.price, (spent_h + rem) * self.a.price
            proj_c = (spent_h + rem_c) * self.a.price
            d_note = (f"; stage D upper bound; central guess ${proj_c:,.0f} (+{rem_c:.1f} h)"
                      if bound else "")  # fmt: skip
            s += (
                f"; spent ${spent:,.0f} ({spent_h:.1f} h); projected total ${proj:,.0f} "
                f"(+{rem:.1f} h at L={length:,.0f} tok, R={rate:,.0f} tok/s per GPU{d_note})"
            )
        return s

    def budget_check(self) -> None:
        if self.created is None:
            return
        spent_h = max(0.0, time.time() - self.created) / 3600
        rem, *_ = self.remaining_hours()
        proj = (spent_h + rem) * self.a.price
        if proj > self.a.budget_warn and (self.last_warn is None or proj >= self.last_warn + 10):
            self.last_warn = proj
            self.log("BUDGET_WARN", f"projected total ${proj:,.0f} > ${self.a.budget_warn:,.0f}: "
                     "nothing is stopped; queued stages go on; E, F not enqueued")  # fmt: skip

    # ---- local work ----------------------------------------------------------------------------
    def run_local(
        self, argv: list[str], log_name: str, timeout: int, env: dict | None = None
    ) -> str:
        """A grader or analysis process, one at a time, on at most 2 CPU cores, niced."""
        cpus = two_cpus()

        def limit() -> None:
            os.sched_setaffinity(0, cpus)
            os.nice(10)

        e = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        e.update(env or {})
        lp = self.logs / log_name
        try:
            r = subprocess.run(argv, env=e, capture_output=True, text=True, timeout=timeout,
                               preexec_fn=limit, cwd=str(X))  # fmt: skip
        except subprocess.TimeoutExpired as ex:
            raise Halt(f"{log_name}: timed out after {timeout} s") from ex
        lp.write_text(f"$ {shlex.join(argv)}\nrc={r.returncode}\n{r.stdout}\n{r.stderr}")
        if r.returncode != 0:
            tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or [""]
            raise Halt(f"{log_name} failed (rc={r.returncode}): {tail[0][:200]} (logs/{log_name})")
        return r.stdout

    def grader_selftest(self) -> None:
        """grade_math.py --selftest on every reference answer with the grading interpreter;
        a single failure halts (a grader missing packages credits wrong answers)."""
        out = self.run_local([self.a.grade_py, str(X / "grade_math.py"), "--selftest",
                              "--problems", str(self.mirror / "problems.jsonl")],
                             "grade_selftest.log", 1800,
                             {"OLMO32_DIR": str(self.olmo32())})  # fmt: skip
        last = (out.strip().splitlines()[-1:] or [""])[0]
        if " 0 failures" not in last:
            raise Halt(f"grader self-test with {self.a.grade_py}: {last[:200]}")
        self.log("GRADER_SELFTEST_OK", f"{last} ({self.a.grade_py})")

    def olmo32(self) -> Path:
        d = self.dir / "olmo32"
        d.mkdir(exist_ok=True)
        for f, want in DAN_SHA.items():
            p = d / f
            if not p.exists() or sha256(p) != want:
                git = ["git", "-C", self.a.dan_src, "show", f"{DAN_COMMIT}:olmo32/{f}"]
                r = subprocess.run(git,
                                   capture_output=True, timeout=60)  # fmt: skip
                if r.returncode != 0:
                    raise Halt(f"cannot read olmo32/{f} at {DAN_COMMIT} from {self.a.dan_src}")
                p.write_bytes(r.stdout)
                if sha256(p) != want:
                    raise Halt(f"olmo32/{f} at {DAN_COMMIT} has an unexpected sha256")
        return d

    def mirror_init(self) -> None:
        for f in ("problems.jsonl", self.a.a_pids):
            src, dst = self.src_problems / f, self.mirror / f
            if not src.exists():
                raise Halt(f"no {src}")
            if dst.exists() and sha256(dst) != sha256(src):
                raise Halt(f"{src} changed since the controller copied it")
            if not dst.exists():
                shutil.copy2(src, dst)

    def put_pids(self, name: str, pids: list[str], src: Path | None = None) -> None:
        dst = self.mirror / name
        text = "".join(p + "\n" for p in pids)
        if dst.exists() and dst.read_text() != text:
            raise Halt(f"{dst} exists with other content: never overwritten")
        dst.write_text(text)

    # ---- steps ---------------------------------------------------------------------------------
    def fetch(self, what: str) -> dict:
        def once() -> str:
            rc, out = self.math_pod("fetch", self.alias, what, timeout=7800)
            first = next((ln for ln in out.splitlines() if ln.startswith("FETCH_")), "")
            if rc == 0 and first.startswith(f"FETCH_OK {what}:"):
                return first
            if first.startswith(("FETCH_INCOMPLETE", "FETCH_MISMATCH", "FETCH_OK")):
                raise Halt(f"fetch {what}: {first[:300]}")  # not a connection error
            raise Retryable(first or (out.splitlines()[-1:] or [f"rc={rc}"])[0][:200])

        first = self.retry(f"fetch {what}", once)
        self.log("FETCH_OK", what)
        return {"line": first}

    def grade(self, tag: str, ck: str) -> dict:
        src = self.runs / tag / ck / "samples.jsonl.gz"
        cnt = self.runs / tag / ck / "count.json"
        if not src.exists() or not cnt.exists() or not json.loads(cnt.read_text()).get("complete"):
            raise Halt(f"{tag}/{ck}: fetched rows missing or not complete")
        dst = self.graded / tag / f"{ck}.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{ck}.part.jsonl")
        self.run_local([self.a.grade_py, str(X / "grade_math.py"), str(src), "--out", str(tmp),
                        "--problems", str(self.mirror / "problems.jsonl")],
                       f"grade_{tag}_{ck}.log", 4 * 3600,
                       {"OLMO32_DIR": str(self.olmo32())})  # fmt: skip
        rows = [json.loads(ln) for ln in tmp.read_text().splitlines() if ln.strip()]
        want = json.loads(cnt.read_text())["present"]
        if len(rows) != want:
            raise Halt(f"grader wrote {len(rows)} rows for {tag}/{ck}, the job has {want}")
        os.replace(tmp, dst)
        ok = sum(bool(r.get("final")) for r in rows)
        self.log(
            "GRADED",
            f"{tag}/{ck}: {len(rows)} rows, primary grade {ok} ({100 * ok / len(rows):.1f} %)",
        )
        return {"rows": len(rows), "final": ok, "src_sha256": sha256(src)}

    def gfile(self, tag: str, ck: str) -> str:
        return str(self.graded / tag / f"{ck}.jsonl")

    def select(self, step: str) -> dict:
        argv = [self.a.grade_py, str(X / "select_curated.py"), "--step", step,
                "--stage-a", self.gfile("A", FINAL), self.gfile("A", PRE),
                "--problems", str(self.mirror / "problems.jsonl"),
                "--out", str(self.sel)]  # fmt: skip
        if step == "curated":
            argv += ["--stage-b", self.gfile("B", FINAL), self.gfile("B", PRE),
                     "--candidates", str(self.sel / "candidates.pids")]  # fmt: skip
        out = self.run_local(argv, f"select_{step}.log", 3600)
        pids = read_pids(self.sel / f"{step}.pids")
        if not pids:
            raise Halt(f"select_curated.py --step {step} chose no problems: {out.splitlines()[:1]}")
        self.put_pids(f"{step}.pids", pids)
        head = out.splitlines()[0] if out else ""
        self.log(step.upper(), f"{len(pids)} problems -> problems/{step}.pids ({head[:160]})")
        return {"n": len(pids), "summary": head}

    def benchmark(self) -> dict:
        out_dir = self.res / "benchmark"
        out = self.run_local([self.a.grade_py, str(X / "analyze.py"), "benchmark",
                              "--stage-a", self.gfile("A", FINAL), self.gfile("A", PRE),
                              "--problems", str(self.mirror / "problems.jsonl"),
                              "--out", str(out_dir)], "analyze_benchmark.log", 3600)  # fmt: skip
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "stdout.txt").write_text(out)
        self.log("BENCHMARK", f"stage A analysis saved in {out_dir}")
        return {"dir": str(out_dir)}

    def launch(self, name: str, lines: list[tuple], gpu: int, **env) -> bool:
        """Start queue `name` on lane `gpu` once. False: the lane is busy (try again later)."""
        if self.done(f"launch_{name}"):
            return True
        lines = [[str(x) for x in ln] for ln in lines]
        if name in self.queues():  # crashed after the launch, before the marker
            self.mark(f"launch_{name}", queue=name, lines=lines, gpu=gpu, env=env, note="found")
            return True
        if self.lane_busy(gpu):
            return False
        qf = self.qdir / f"{name}.txt"
        qf.write_text("".join(" ".join(ln) + "\n" for ln in lines))

        def once() -> str:
            self.guard_check()  # every launch pushes: never push files changed since the start
            rc, out = self.math_pod("queue", self.alias, name, str(qf), GPUS=gpu, **env)
            if rc == 0 and f"started queue {name}" in out:
                return "started"
            last = (out.splitlines()[-1:] or [f"rc={rc}"])[0][:200]
            if rc == 2 or "REFUSED" in out:
                raise Halt(f"could not start queue {name} on gpu {gpu}: {last}")
            raise Retryable(last)

        def exists_now() -> str:  # before a retry: did the failed attempt start it after all?
            self.pod_status()
            return "found" if name in self.queues() else ""

        how = self.retry(f"launch of queue {name}", once, exists_now)
        self.mark(f"launch_{name}", queue=name, lines=lines, gpu=gpu, env=env, how=how)
        self.log(
            "LAUNCHED",
            f"queue {name} on gpu {gpu} ({'; '.join(' '.join(x) for x in lines)}) env {env}",
        )
        return True

    def step(self, name: str, fn) -> dict:
        if self.done(name):
            return self.marker(name)
        if self.stop_requested:
            raise KeyboardInterrupt
        return self.mark(name, **(fn() or {}))

    # ---- phases --------------------------------------------------------------------------------
    def phase_a(self) -> bool:
        if not all(self.job_done(f"A/{ck}") for ck in (FINAL, PRE)):
            jobs, queues = self.jobs(), self.queues()
            alive = any(
                q.get("state") == "RUNNING" and q.get("alive") is not False for q in queues.values()
            )
            if not any(f"A/{ck}" in jobs for ck in (FINAL, PRE)) and not alive:
                raise Halt(
                    "stage A is not on the pod and no queue runs: start it by hand first (RUNBOOK)"
                )
            return False
        self.step("fetch_A", lambda: self.fetch("A"))
        for ck in (FINAL, PRE):
            self.step(f"grade_A_{ck}", lambda ck=ck: self.grade("A", ck))
        self.step("candidates", lambda: self.select("candidates"))
        self.step("benchmark", self.benchmark)
        b = DRAWS["B"]
        ok0 = self.launch(f"B_{FINAL}", [("B", FINAL, "problems/candidates.pids", b)], 0,
                          KEEP_WEIGHTS=PRE)  # fmt: skip
        ok1 = self.launch(f"B_{PRE}", [("B", PRE, "problems/candidates.pids", b)], 1,
                          KEEP_WEIGHTS=PRE)  # fmt: skip
        if ok0 and ok1:
            self.mark("start_B")
        return False

    def phase_b(self) -> bool:
        if not all(self.job_done(f"B/{ck}") for ck in (FINAL, PRE)):
            return False
        self.step("fetch_B", lambda: self.fetch("B"))
        for ck in (FINAL, PRE):
            self.step(f"grade_B_{ck}", lambda ck=ck: self.grade("B", ck))
        self.step("curated", lambda: self.select("curated"))
        lines_c = [("C", ck, "problems/curated.pids", DRAWS["C"]) for ck in LANE0_C]
        ok0 = self.launch("qC0", lines_c, 0, DELETE_WEIGHTS=1, KEEP_WEIGHTS=PRE)
        ok1 = self.launch(f"C_{PRE}", [("C", PRE, "problems/curated.pids", DRAWS["C"])], 1,
                          KEEP_WEIGHTS=PRE)  # fmt: skip
        if ok0 and ok1:
            self.mark("start_C")
        return False

    def d_list(self, rnd: int, budget_stop: bool = False) -> dict[str, int]:
        """analyze.py stage-d --next over C/dpo and the rounds so far (once per round); with
        budget_stop, the final analysis after D_STOPPED_BUDGET (problems still drawing are "cut
        short by the budget"; its --next list is empty)."""
        out_dir = self.res / (f"stage_d_r{rnd}_budget_stop" if budget_stop else f"stage_d_r{rnd}")
        out_dir.mkdir(parents=True, exist_ok=True)
        nf = out_dir / "next.pids"
        d_files = [self.gfile(t, PRE) for rd in self.d_rounds() for t, _, _ in rd["jobs"]]
        argv = [self.a.grade_py, str(X / "analyze.py"), "stage-d",
                "--stage-c", self.gfile("C", PRE),
                "--curated", str(self.mirror / "curated.pids"),
                "--problems", str(self.mirror / "problems.jsonl"), "--out", str(out_dir),
                "--next", str(nf)]  # fmt: skip
        if d_files:
            argv += ["--stage-d", *d_files]
        if self.a.labels and Path(self.a.labels).exists():
            argv += ["--labels", self.a.labels]
        if budget_stop:
            argv += ["--budget-stop"]
        out = self.run_local(argv, f"analyze_{out_dir.name}.log", 3600)
        (out_dir / "stdout.txt").write_text(out)
        return parse_next(nf.read_text())

    def lane1(self) -> None:
        if self.done("d_done") or not self.job_done(f"C/{PRE}"):
            return
        self.step(f"fetch_C_{PRE}", lambda: self.fetch(f"C/{PRE}"))
        self.step(f"grade_C_{PRE}", lambda: self.grade("C", PRE))
        rounds = self.d_rounds()
        for rd in rounds:
            tags = [t for t, _, _ in rd["jobs"]]
            if not all(self.job_done(f"{t}/{PRE}") for t in tags):
                return
            for t in tags:
                self.step(f"fetch_{t}", lambda t=t: self.fetch(t))
                self.step(f"grade_{t}_{PRE}", lambda t=t: self.grade(t, PRE))
        rnd = len(rounds) + 1
        nxt = self.d_list(rnd)
        if not nxt or rnd > len(D_ROUNDS):
            why = f"after round D{len(D_ROUNDS)}" if rnd > len(D_ROUNDS) else "the list is empty"
            self.mark("d_done", after_round=rnd - 1, reason=why, left=len(nxt))
            more = f" ({len(nxt)} problems would draw more; not run)" if nxt else ""
            self.log("D_DONE", f"stage D ends after {rnd - 1} round(s): {why}{more}")
            return
        if self.created is not None:
            spent = max(0.0, time.time() - self.created) / 3600 * self.a.price
            if spent >= self.a.d_budget_stop:
                self.step(f"stage_d_budget_stop_{rnd}", lambda: self.d_list(rnd, budget_stop=True))
                self.mark("d_done", after_round=rnd - 1, reason="budget", spent=round(spent, 2),
                          left=len(nxt), pids_left=sorted(nxt))  # fmt: skip
                self.log("D_STOPPED_BUDGET", f"spent ${spent:,.2f} >= ${self.a.d_budget_stop:,.0f}"
                         f": round D{rnd} not started; {len(nxt)} problems left: "
                         f"{' '.join(f'{p}:{n}' for p, n in nxt.items())}; stage D counts as "
                         "finished, the stage-C jobs go on")  # fmt: skip
                return
        jobs = group_next(nxt, rnd, read_pids(self.mirror / "curated.pids"))
        for tag, _, pids in jobs:
            self.put_pids(f"{tag.lower()}.pids", pids)
        lines = [(tag, PRE, f"problems/{tag.lower()}.pids", n) for tag, n, _ in jobs]
        if self.launch(f"qD{rnd}", lines, 1, KEEP_WEIGHTS=PRE):
            self.mark(f"d_round_{rnd}", jobs=[[t, n, p] for t, n, p in jobs])
            self.log("D_ROUND", f"D{rnd}: {len(nxt)} problems, {sum(nxt.values())} draws "
                     f"({', '.join(f'{t} {len(p)} x {n}' for t, n, p in jobs)})")  # fmt: skip

    def rebalance(self) -> None:
        keep = "" if self.done("d_done") else PRE  # dpo may go only once no D round can start
        for ck, m in self.moved().items():  # a move whose launch did not happen yet
            self.launch(f"C_{ck}", [m["line"]], 1, DELETE_WEIGHTS=1, KEEP_WEIGHTS=keep)
        if not self.done("d_done") or self.lane_busy(1):
            return
        q = self.queues().get("qC0")
        if not q or q.get("state") != "RUNNING" or q.get("alive") is False:
            return
        token = f"{int(time.time())}-{os.getpid()}"
        cmd = f"env {self.renv} {self.pod_py} - {self.pod_root} {self.pod_models} qC0 {token}"

        def once() -> str:
            try:
                r = self.ssh(cmd, stdin=MOVE_SCRIPT, timeout=120)
            except subprocess.TimeoutExpired as e:
                raise Retryable("timed out") from e
            if r.returncode != 0 or not r.stdout.strip():
                raise Retryable((r.stderr or r.stdout).strip()[-200:] or f"rc={r.returncode}")
            return r.stdout.strip()

        out = self.retry("rebalance check", once)
        if out.startswith("NO_MOVE"):
            if out != self.last_note:
                self.last_note = out
                self.log("NO_MOVE", out[len("NO_MOVE ") :])
            return
        if not out.startswith("MOVED "):
            raise Halt(f"unexpected answer from the rebalance check: {out[:200]}")
        line = out.split()[1:]
        if len(line) != 4 or line[0] != "C" or line[1] not in LANE0_C:
            raise Halt(f"rebalance moved an unexpected line: {line}")
        self.mark(f"move_{line[1]}", ckpt=line[1], line=line)
        self.log("REBALANCE", f"moved '{' '.join(line)}' from qC0 (lane 0) to lane 1")
        if not self.launch(f"C_{line[1]}", [line], 1, DELETE_WEIGHTS=1, KEEP_WEIGHTS=keep):
            raise Halt(f"moved {line} off qC0 but lane 1 is busy: start it by hand (RUNBOOK 11)")

    def finish(self) -> bool:
        if not self.done("d_done") or not all(self.job_done(f"C/{ck}") for ck in ALL_C):
            return False
        if not self.ladder_over():
            return False
        self.step("fetch_C", lambda: self.fetch("C"))
        self.log("CONTROLLER_DONE", "stages A-D (and the ladder) finished and fetched; "
                 "continuations are started by hand (math_pod.sh continue); the pod NEEDS A "
                 "DECISION (this controller never stops or deletes it)")  # fmt: skip
        return True

    # ---- the ladder (Amendment 2) ----------------------------------------------------------------
    def hold(self, action: str) -> dict:
        """math_pod.sh hold <alias> add|release s0100 s0500 (a push first, under the push
        guard)."""

        def once() -> str:
            if action == "add":
                self.guard_check()
            rc, out = self.math_pod("hold", self.alias, action, *LADDER_CK, timeout=1800)
            if rc != 0 or "HOLD" not in out:
                raise Retryable(out[-300:] or f"rc={rc}")
            return out.strip().splitlines()[-1]

        out = self.retry(f"hold {action}", once)
        self.log(f"WEIGHTS_HOLD_{action.upper()}", f"{' '.join(LADDER_CK)} on the pod: {out}")
        return {"answer": out}

    def ladder_files(self) -> tuple[list[str], list[str], list[str]]:
        c = [self.gfile("C", ck) for ck in (PRE, *LADDER_CK)]
        d = [self.gfile(t, PRE) for rd in self.d_rounds() for t, _, _ in rd["jobs"]
             if self.done(f"grade_{t}_{PRE}")]  # fmt: skip
        lad = [self.gfile(t, ck) for wv in self.l_waves() for t, ck, _, _ in wv["jobs"]
               if self.done(f"grade_{t}_{ck}")]  # fmt: skip
        return c, d, lad

    def ladder_list(self, wave: int, budget_stop: bool = False) -> dict:
        """analyze.py ladder --next over the graded files so far."""
        name = f"ladder_w{wave}_budget_stop" if budget_stop else f"ladder_w{wave}"
        out_dir = self.res / name
        out_dir.mkdir(parents=True, exist_ok=True)
        nf = out_dir / "next.txt"
        c, d, lad = self.ladder_files()
        argv = [self.a.grade_py, str(X / "analyze.py"), "ladder", "--stage-c", *c,
                "--curated", str(self.mirror / "curated.pids"),
                "--problems", str(self.mirror / "problems.jsonl"), "--out", str(out_dir),
                "--next", str(nf)]  # fmt: skip
        if d:
            argv += ["--stage-d", *d]
        if lad:
            argv += ["--ladder", *lad]
        if self.a.labels and Path(self.a.labels).exists():
            argv += ["--labels", self.a.labels]
        if budget_stop:
            argv += ["--budget-stop"]
        out = self.run_local(argv, f"analyze_{name}.log", 3600)
        (out_dir / "stdout.txt").write_text(out)
        steps = {r["step"]: r["name"] for r in math_lib.ckpt_rows(X / "checkpoints.csv").values()}
        return parse_ladder_next(nf.read_text(), read_pids(self.mirror / "curated.pids"), steps)

    def finish_ladder(self, event: str, msg: str, **info) -> None:
        self.mark("ladder_done", **info)
        self.log(event, msg)
        self.step("ladder_release", lambda: self.hold("release"))

    def ladder(self) -> None:
        if self.ladder_over() or not self.done("start_C"):
            return
        try:
            self._ladder()
        except Halt as h:
            self.mark("ladder_halted", reason=str(h))
            self.log(
                "LADDER_HALT",
                f"{h}; no further ladder wave (stages C and D go on). The holds stay: "
                "math_pod.sh hold <alias> release s0100 s0500 when decided",
            )

    def _ladder(self) -> None:
        q = self.queues().get("qC0")
        if not q or q.get("state") != "DONE":
            return
        if not all(self.job_done(f"C/{ck}") for ck in LADDER_CK) or not self.done(f"grade_C_{PRE}"):
            return
        for ck in LADDER_CK:
            self.step(f"fetch_C_{ck}", lambda ck=ck: self.fetch(f"C/{ck}"))
            self.step(f"grade_C_{ck}", lambda ck=ck: self.grade("C", ck))
        waves = self.l_waves()
        jobs, queues = self.jobs(), self.queues()
        for wv in waves:
            qs = queues.get(f"qL{wv['wave']}") or {}
            for t, ck, _, _ in wv["jobs"]:
                name = f"{t}/{ck}"
                if self.job_done(name):
                    self.step(f"fetch_{t}_{ck}", lambda n=name: self.fetch(n))
                    self.step(f"grade_{t}_{ck}", lambda t=t, ck=ck: self.grade(t, ck))
                    continue
                j = jobs.get(name, {})
                running = qs.get("state") == "RUNNING" and qs.get("alive") is not False
                if j.get("state") == "FAILED" and not running:
                    raise Halt(f"{name} FAILED: {str(j.get('marker', ''))[:200]}")
                if j.get("state") == "RUNNING" and j.get("alive") is False:
                    raise Halt(f"{name} is DEAD")
                if j.get("state") == "DONE":
                    raise Halt(f"{name} is DONE but its count is not complete")
                if qs.get("state") in ("DONE", "STOPPED") or (
                    qs.get("state") == "RUNNING" and qs.get("alive") is False
                ):
                    raise Halt(f"queue qL{wv['wave']} ended or died but {name} is not DONE")
                return  # the wave is still running
        if self.lane_busy(0):
            return
        c, d, lad = self.ladder_files()
        lab = Path(self.a.labels) if self.a.labels else None
        key = json.dumps([len(d), len(lad), self.done("d_done"),
                          lab.stat().st_mtime if lab and lab.exists() else None])  # fmt: skip
        if key == self.ladder_key:
            return  # nothing new since the last (empty) list
        w = len(waves) + 1
        nxt = self.ladder_list(w)
        if not any(nxt.values()):
            self.ladder_key = key
            if self.done("d_done"):
                self.finish_ladder("LADDER_DONE", f"the ladder ends after {len(waves)} wave(s): "
                                   "the list is empty and stage D is finished",
                                   reason="empty list", waves=len(waves))  # fmt: skip
            else:
                self.log("LADDER_WAIT", f"no ladder round can start yet ({len(waves)} wave(s) "
                         f"so far); the list is computed again when stage D moves on")  # fmt: skip
            return
        curated = read_pids(self.mirror / "curated.pids")
        for ck, dd in nxt.items():
            for p in dd:
                k = sum(p in pids for wv in waves for t, c2, _, pids in wv["jobs"] if c2 == ck)
                if k + 1 > LADDER_ROUNDS_MAX[ck]:
                    raise Halt(f"the ladder list asks for round {k + 1} of {ck} on {p}: at most "
                               f"{LADDER_ROUNDS_MAX[ck]} extra rounds")  # fmt: skip
        if w > LADDER_WAVES:
            raise Halt(f"the ladder needs a wave {w}: only L1-L{LADDER_WAVES} exist")
        wjobs = group_ladder(nxt, w, curated)
        length, rate = self.measures()
        hours = sum(budget.sampling_seconds(len(p), n, length, rate) / 3600
                    + budget.OVERHEAD_PER_JOB_H for _, _, n, p in wjobs)  # fmt: skip
        cost = hours * self.a.price
        spent = (max(0.0, time.time() - self.created) / 3600 * self.a.price
                 if self.created is not None else 0.0)  # fmt: skip
        if spent + cost > self.a.extra_budget_stop:
            self.step(f"ladder_final_budget_stop_{w}", lambda: self.ladder_list(w, True))
            self.finish_ladder(
                "LADDER_DECLINED_BUDGET",
                f"wave L{w} not started: spent ${spent:,.2f} + projected ${cost:,.2f} "
                f"({hours:.1f} h) > ${self.a.extra_budget_stop:,.0f}; "
                f"{sum(len(dd) for dd in nxt.values())} rounds left: "
                + "; ".join(f"{ck} {' '.join(dd)}" for ck, dd in nxt.items() if dd),
                reason="budget",
                spent=round(spent, 2),
                cost=round(cost, 2),
                waves=len(waves),
            )
            return
        for tag, ck, _, pids in wjobs:
            self.put_pids(f"{tag.lower()}_{ck}.pids", pids)
        lines = [(tag, ck, f"problems/{tag.lower()}_{ck}.pids", n) for tag, ck, n, _ in wjobs]
        if self.launch(f"qL{w}", lines, 0):
            self.mark(f"ladder_wave_{w}", wave=w, jobs=[[t, ck, n, p] for t, ck, n, p in wjobs])
            done = ", ".join(f"{t} {ck} {len(p)} x {n}" for t, ck, n, p in wjobs)
            self.log(
                "LADDER_WAVE",
                f"L{w} on lane 0: {done}; projected ${cost:,.2f} ({hours:.1f} h), "
                f"spent ${spent:,.2f}",
            )

    def tick(self) -> bool:
        if not self.pod_status():
            return False
        self.check_failures()
        if not self.ladder_over() and not self.done("ladder_hold"):
            self.step("ladder_hold", lambda: self.hold("add"))
        if not self.done("start_B"):
            self.phase_a()
        elif not self.done("start_C"):
            self.phase_b()
        else:
            self.lane1()
            self.rebalance()
            self.ladder()
            if self.finish():
                return True
        self.budget_check()
        return False

    # ---- the loop ------------------------------------------------------------------------------
    def run(self) -> int:
        self.setup_dirs()
        lk = open(self.dir / "controller.lock", "w")  # noqa: SIM115 (held for the life of the run)
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            pf = self.dir / "controller.pid"
            who = pf.read_text().strip() if pf.exists() else "?"
            print(f"CONTROLLER_LOCKED: another controller runs for {self.alias} (pid {who})")
            return 3
        (self.dir / "controller.pid").write_text(f"{os.getpid()}\n")
        with contextlib.suppress(FileNotFoundError):
            (self.dir / "STOP").unlink()
        signal.signal(signal.SIGTERM, self._on_term)
        t_end = time.time() + self.a.max_hours * 3600
        try:
            self.mirror_init()
            self.guard_record()
            self.grader_selftest()
            settings = {"max_num_seqs": self.a.max_num_seqs, "d_budget_stop": self.a.d_budget_stop,
                        "grade_py": self.a.grade_py, "poll": self.a.poll,
                        "retry_wait": self.a.retry_wait, "pod_created": self.a.pod_created,
                        "price": self.a.price, "budget_warn": self.a.budget_warn,
                        "labels": self.a.labels, "ladder": self.a.ladder,
                        "extra_budget_stop": self.a.extra_budget_stop, "utc": utc()}  # fmt: skip
            (self.dir / "settings.json").write_text(json.dumps(settings, indent=1) + "\n")
            self.log("CONTROLLER_START", f"alias {self.alias}, max_num_seqs "
                     f"{self.a.max_num_seqs} for every queue it launches, poll {self.a.poll} s, "
                     f"pod created {self.a.pod_created}, ${self.a.price}/h, warn above "
                     f"${self.a.budget_warn}, D not started at or above "
                     f"${self.a.d_budget_stop}, push guard: {len(self.guard_files())} files "
                     f"recorded, pid {os.getpid()}")  # fmt: skip
            while True:
                if self.tick():
                    return 0
                if self.a.once:
                    return 0
                if time.time() > t_end:
                    raise Halt(f"--max-hours {self.a.max_hours} reached")
                self.sleep(self.a.poll)
                self.log("POLL")
        except KeyboardInterrupt:
            self.log("CONTROLLER_STOPPED", "stop requested; nothing on the pod was touched")
            return 0
        except Halt as h:
            self.log("CONTROLLER_HALT", str(h))
            (self.dir / "halt.json").write_text(json.dumps({"utc": utc(), "reason": str(h)}) + "\n")
            return 2
        except Exception as e:  # anything unexpected: halt, keep the traceback
            tb = self.logs / f"traceback_{utc().replace(':', '')}.txt"
            tb.write_text(traceback.format_exc())
            self.log("CONTROLLER_HALT", f"unexpected error {type(e).__name__}: {e} ({tb.name})")
            return 2
        finally:
            with contextlib.suppress(FileNotFoundError):
                (self.dir / "controller.pid").unlink()

    def _on_term(self, *_: object) -> None:
        self.stop_requested = True


def pid_alive(d: Path) -> int | None:
    try:
        pid = int((d / "controller.pid").read_text())
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, ValueError):
        return None
    return pid if b"controller.py" in cmd else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run", "start", "status", "stop"])
    ap.add_argument("--alias", required=True)
    ap.add_argument("--pod-created", help="UTC creation time of the pod, YYYY-MM-DDTHH:MM:SSZ")
    ap.add_argument("--poll", type=float, default=300.0)
    ap.add_argument("--price", type=float, default=10.58, help="$ per pod hour (2 x H200)")
    ap.add_argument("--budget-warn", type=float, default=280.0)
    ap.add_argument("--labels", default=None, help="R4 reader labels CSV, used when it exists")
    ap.add_argument("--a-pids", default="all.pids", help="stage A's pid file (in problems/)")
    ap.add_argument("--grade-py", default=DEFAULT_GRADE_PY)
    ap.add_argument("--dan-src", default=DEFAULT_DAN_SRC)
    ap.add_argument("--max-hours", type=float, default=120.0)
    ap.add_argument("--max-num-seqs", type=int, default=40, help="MAX_NUM_SEQS of every queue")
    ap.add_argument(
        "--d-budget-stop",
        type=float,
        default=285.0,
        help="no stage-D round is started once the spend is at or above this ($)",
    )
    ap.add_argument(
        "--extra-budget-stop",
        type=float,
        default=390.0,
        help="no ladder wave is started if spend + its projected cost passes this ($)",
    )
    ap.add_argument(
        "--no-ladder",
        dest="ladder",
        action="store_false",
        help="no ladder waves and no weight holds (Amendment 2 off)",
    )
    ap.add_argument("--retry-wait", type=float, default=float(RETRY_WAIT_S))
    ap.add_argument("--once", action="store_true", help="one pass, then exit (tests)")
    a = ap.parse_args(argv)
    if not math_lib.re.match(r"^rp-[a-z0-9-]+$", a.alias):
        ap.error("alias must look like rp-<name>")
    if a.poll < MIN_POLL_S and a.alias != "rp-dryrun":
        ap.error(f"--poll must be >= {MIN_POLL_S} s (only the fake pod rp-dryrun polls faster)")
    if a.retry_wait < RETRY_WAIT_S and a.alias != "rp-dryrun":
        ap.error(f"--retry-wait must be >= {RETRY_WAIT_S} s (only rp-dryrun retries faster)")
    if not 1 <= a.max_num_seqs <= 512:
        ap.error("--max-num-seqs must be 1-512")
    c = Controller(a)
    if a.cmd in ("run", "start"):
        if not a.pod_created:
            ap.error("--pod-created is required")
        parse_utc(a.pod_created)
    if a.cmd == "run":
        return c.run()
    c.dir.mkdir(parents=True, exist_ok=True)
    pid = pid_alive(c.dir)
    if a.cmd == "start":
        if pid:
            print(f"CONTROLLER_LOCKED: already running for {a.alias} (pid {pid})")
            return 3
        args = [sys.executable, str(Path(__file__).resolve()), "run"]
        for k in ("alias", "pod_created", "poll", "price", "budget_warn", "labels", "a_pids",
                  "grade_py", "dan_src", "max_hours", "max_num_seqs", "retry_wait",
                  "d_budget_stop", "extra_budget_stop"):  # fmt: skip
            v = getattr(a, k)
            if v is not None:
                args += [f"--{k.replace('_', '-')}", str(v)]
        if not a.ladder:
            args += ["--no-ladder"]
        with open(c.dir / "nohup.log", "a") as out:
            subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)  # fmt: skip
        for _ in range(40):
            time.sleep(0.25)
            pid = pid_alive(c.dir)
            if pid:
                print(f"CONTROLLER_STARTED pid {pid}; log {c.dir / 'controller.log'}")
                return 0
        print(f"NOT STARTED: see {c.dir / 'nohup.log'}")
        return 1
    if a.cmd == "status":
        print(f"controller for {a.alias}: {'RUNNING pid ' + str(pid) if pid else 'not running'}")
        h = c.dir / "halt.json"
        if h.exists():
            print("last halt:", h.read_text().strip())
        steps = (
            sorted(p.stem for p in (c.dir / "steps").glob("*.json"))
            if (c.dir / "steps").exists()
            else []
        )
        print("steps done:", " ".join(steps) or "none")
        lg = c.dir / "controller.log"
        if lg.exists():
            print("".join(lg.read_text().splitlines(keepends=True)[-15:]), end="")
        return 0
    # stop: ask the loop to end at its next check (between steps, or within 5 s while it waits)
    (c.dir / "STOP").write_text(utc() + "\n")
    if pid:
        os.kill(pid, signal.SIGTERM)
        print(
            f"stop requested (pid {pid}); it ends after its current step. The pod is not touched."
        )
    else:
        print("controller not running; STOP flag written (removed at the next start)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
