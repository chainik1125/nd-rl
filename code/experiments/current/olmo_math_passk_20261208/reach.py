#!/usr/bin/env python3
"""reach.py: PREREG Amendment 4's reach test, run by hand on serrano after CONTROLLER_DONE.

One pass (`step`), or one pass every --follow seconds until both directions are over:

  0. Refuses unless controller_<alias>/controller.log holds CONTROLLER_DONE (--before-controller-
     done overrides; never while the controller could launch on the same lanes without need).
     Pod creation time and price come from controller_<alias>/settings.json.
  1. Pod status (ssh, read-only). Once: `math_pod.sh hold <alias> add dpo s2300`, so that no
     queue's cleanup deletes the two models the rounds draw from (a continuation queue with
     DELETE_WEIGHTS=1 would otherwise delete s2300 after its last s2300 line).
  2. Once: `analyze.py reach-sets` over the controller's graded stages A and B -> reach_<alias>/
     sets/ (forward.pids, forward_curated.pids, reverse.pids) and problems/reach_all.pids (their
     union: the pid list of the XE continuations, CONT_PIDS=reach_all.pids).
  3. Every round it launched: RUNNING -> wait; DONE and complete -> `math_pod.sh fetch <tag>/<ckpt>`
     (FETCH_OK) and grade_math.py with --grade-py, once each; FAILED (no queue retrying it), dead
     or never started -> REACH_HALT for that direction, with the command that resumes the job
     (math_pod.sh start resumes a job that is not DONE); the other direction goes on.
  4. A direction with nothing running or ungraded: `analyze.py reach --next` (the sets, every
     graded E/Ep<k> file, stage C of dpo and s2300 and the stage-D rounds for the 2 curated
     forward problems; stage C of s2300 is graded here if the controller did not grade it). Its
     lines `<ckpt> <tag> <pid> <n>` that belong to the direction (by the set files) form one job:
     one tag, one checkpoint, one n, E..Ep3 on the drawing model (forward: dpo, reverse: s2300),
     Ep4 (the solver round) on the other; a job that exists on the pod already is refused. No
     lines: the direction is over (REACH_DONE).
  5. Budget rule: spent so far (pod hours since creation x price) + the round's projected cost
     (pids x n x L / R + 0.13 h, x the full pod price) > --budget-limit ($390): not started,
     REACH_DECLINED_BUDGET, the direction is over (cut short by the budget). L: mean tokens of
     that checkpoint's graded draws on those problems (stages A, B, E); R: tokens per second of
     the fetched sampling jobs that ran at --max-num-seqs (generated tokens over sampling time).
  6. Its lane (--forward-gpu, --reverse-gpu) busy with any queue -> REACH_WAIT (the round starts
     on a later pass; a continuation queue is never appended to: its MAX_NUM_SEQS is 16). Else
     problems/reach_<tag>_<ckpt>.pids (never overwritten) and queue reach_<f|r>_<tag>_<ckpt> on
     that GPU with MAX_NUM_SEQS=--max-num-seqs (32) and DELETE_WEIGHTS=0 (REACH_ROUND).
  7. Both directions over: the final reading (`analyze.py reach`, with --budget-stop if one was
     cut short) -> reach_<alias>/results/final/ (REACH_FINISHED).

It never deletes, stops or kills anything and never touches the controller's files (it reads its
graded files, settings and log, and writes pid lists into its problems/ folder, which is what
math_pod.sh pushes). Push guard: the sha256 of the pod files is recorded at its first push and
checked before every later one (a change refuses the launch; --accept-pod-files re-records).
--dry-run: no hold, fetch, grading, pid file or launch; reads the pod status and the local files,
runs the analysis into reach_<alias>/dryrun/, prints what it would do.

  python3 reach.py step --alias rp-mp2 [--dry-run] [--follow 600]
  python3 reach.py status --alias rp-mp2
State: $MP_DATA/reach_<alias>/ (reach.log, steps/, sets/, graded/, results/, queues/, logs/).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import sys
import time
from pathlib import Path

X = Path(__file__).resolve().parent
sys.path.insert(0, str(X / "pod"))
import budget  # noqa: E402
import controller as ctl  # noqa: E402
import math_lib  # noqa: E402

PRE, FINAL = ctl.PRE, ctl.FINAL
DIRS = ("forward", "reverse")
DRAWER = {"forward": PRE, "reverse": FINAL}
SOLVER = {"forward": FINAL, "reverse": PRE}
TAG_RE = re.compile(r"^E(?:p([1-4]))?$")
DRAWS = {"E": 32, "Ep1": 32, "Ep2": 64, "Ep3": 128, "Ep4": 32}
R_DEFAULT = 920.0  # tok/s of one H200 at MAX_NUM_SEQS 32: stages B and C, 2026-12-09 (911-918)
L_DEFAULT = 27_000.0  # tokens per draw on these problems in stages A and B (26,400-27,900)
Halt = ctl.Halt


def parse_next(text: str) -> list[tuple[str, str, str, int]]:
    out = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        f = ln.split()
        if len(f) != 4 or not f[3].isdigit():
            raise Halt(f"analyze.py reach --next: bad line {ln!r}")
        out.append((f[0], f[1], f[2], int(f[3])))
    return out


def group_direction(lines: list[tuple], d: str, sets: dict[str, set[str]]) -> dict | None:
    """The lines of direction d as one job {tag, ckpt, n, pids}; None: no line. Refuses a mix."""
    mine = [x for x in lines if x[2] in sets[d]]
    if not mine:
        return None
    jobs = {(ck, tag, n) for ck, tag, _, n in mine}
    if len(jobs) != 1:
        raise Halt(f"{d}: the next round mixes jobs {sorted(jobs)}: one tag, checkpoint, n only")
    ck, tag, n = jobs.pop()
    if not TAG_RE.match(tag):
        raise Halt(f"{d}: tag {tag} is not E or Ep1-Ep4")
    want = SOLVER[d] if tag == "Ep4" else DRAWER[d]
    if ck != want:
        raise Halt(f"{d}: {tag} on {ck}; this direction draws {tag} on {want}")
    if n != DRAWS[tag]:
        raise Halt(f"{d}: {tag} with {n} draws a problem; Amendment 4 has {DRAWS[tag]}")
    pids = [p for _, _, p, _ in mine]
    if len(set(pids)) != len(pids):
        raise Halt(f"{d}: a pid twice in the next round")
    return {"tag": tag, "ckpt": ck, "n": n, "pids": pids}


class Reach(ctl.Controller):
    def __init__(self, a: argparse.Namespace):
        super().__init__(a)
        self.cdir = self.dir  # the controller's folder: read only (and problems/ for pid lists)
        self.dir = self.mp_data / f"reach_{self.alias}"
        self.steps, self.sel = self.dir / "steps", self.dir / "sets"
        self.graded, self.res = self.dir / "graded", self.dir / "results"
        self.qdir, self.logs = self.dir / "queues", self.dir / "logs"
        self.dry = bool(a.dry_run)
        self.said: dict[str, str] = {}

    # ---- plumbing ------------------------------------------------------------------------------
    def setup_dirs(self) -> None:
        dirs = [self.dir / "dryrun"] if self.dry else [self.steps, self.graded, self.res,
                                                       self.qdir, self.logs, self.sel]  # fmt: skip
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        if self.dry:
            self.logs = self.dir / "dryrun"

    def log(self, event: str, msg: str = "") -> None:
        line = f"{ctl.utc()} {event} {msg}".rstrip() + self.suffix()
        if not self.dry:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.dir / "reach.log", "a") as f:
                f.write(line + "\n")
        print(("DRY-RUN " if self.dry else "") + line, flush=True)

    def once(self, key: str, event: str, msg: str) -> None:
        """Log a waiting state once until it changes (--follow passes would repeat it)."""
        if self.said.get(key) != msg:
            self.said[key] = msg
            self.log(event, msg)

    def spent(self) -> float:
        return max(0.0, time.time() - self.created) / 3600 * self.a.price if self.created else 0.0

    def suffix(self) -> str:
        return f" | spent ${self.spent():,.0f}" if self.created else ""

    def guard_check(self) -> None:
        p = self.dir / "push_guard.json"
        if not p.exists() or self.a.accept_pod_files:
            self.guard_record()
            self.a.accept_pod_files = False
            return
        rec = json.loads(p.read_text())
        now = self.guard_hashes()
        changed = sorted(k for k in rec.keys() | now.keys() if rec.get(k) != now.get(k))
        if changed:
            raise Halt(f"pod files changed since reach.py first pushed: {', '.join(changed)} "
                       "(nothing pushed; --accept-pod-files if intended)")  # fmt: skip

    def check_controller(self) -> None:
        log = self.cdir / "controller.log"
        done = log.exists() and " CONTROLLER_DONE " in log.read_text()
        if not done and not self.a.before_controller_done:
            raise SystemExit(
                f"REACH_REFUSED: {log} has no CONTROLLER_DONE (the controller may still use "
                "both lanes); --before-controller-done overrides"
            )
        if not done:
            self.once("ctl", "REACH_NOTE", "running before CONTROLLER_DONE (override given)")

    # ---- inputs --------------------------------------------------------------------------------
    def cgraded(self, tag: str, ck: str) -> Path:
        return self.cdir / "graded" / tag / f"{ck}.jsonl"

    def sets(self) -> dict[str, set[str]]:
        out = self.sel if not self.dry or (self.sel / "reverse.pids").exists() else (
            self.dir / "dryrun" / "sets")  # fmt: skip
        if not (out / "reverse.pids").exists():
            argv = [self.a.grade_py, str(X / "analyze.py"), "reach-sets",
                    "--stage-a", str(self.cgraded("A", FINAL)), str(self.cgraded("A", PRE)),
                    "--stage-b", str(self.cgraded("B", FINAL)), str(self.cgraded("B", PRE)),
                    "--problems", str(self.mirror / "problems.jsonl"),
                    "--out", str(out)]  # fmt: skip
            if (self.mirror / "curated.pids").exists():
                argv += ["--curated", str(self.mirror / "curated.pids")]
            first = self.run_local(argv, "reach_sets.log", 3600).strip().splitlines()
            self.log("REACH_SETS", "; ".join(first[:2]))
        s = {k: set(ctl.read_pids(out / f"{k}.pids")) for k in
             ("forward", "forward_curated", "reverse")}  # fmt: skip
        if s["forward"] & s["reverse"] or s["forward_curated"] & s["reverse"]:
            raise Halt("a problem in both sets")
        allp = sorted(s["forward"] | s["forward_curated"] | s["reverse"])
        if not self.dry:
            self.put_pids("reach_all.pids", allp)
        return {"forward": s["forward"] | s["forward_curated"], "reverse": s["reverse"],
                "sets_dir": out}  # fmt: skip

    def c_files(self) -> list[str]:
        out = []
        for ck in (PRE, FINAL):
            mine, theirs = self.graded / "C" / f"{ck}.jsonl", self.cgraded("C", ck)
            if theirs.exists():
                out.append(str(theirs))
            elif mine.exists():
                out.append(str(mine))
            elif (self.runs / "C" / ck / "samples.jsonl.gz").exists() and not self.dry:
                self.step(f"grade_C_{ck}", lambda ck=ck: self.grade("C", ck))
                out.append(str(mine))
        return out

    def analysis(self, out: Path, budget_stop: bool, sets_dir: Path) -> list[tuple]:
        out.mkdir(parents=True, exist_ok=True)
        nxt = out / "next.txt"
        argv = [self.a.grade_py, str(X / "analyze.py"), "reach", "--sets", str(sets_dir),
                "--problems", str(self.mirror / "problems.jsonl"), "--out", str(out),
                "--next", str(nxt)]  # fmt: skip
        e = sorted(str(p) for p in self.graded.glob("E*/*.jsonl"))
        if e:
            argv += ["--stage-e", *e]
        c = self.c_files()
        if c:
            argv += ["--stage-c", *c]
        d = sorted(str(p) for p in (self.cdir / "graded").glob("D*/dpo.jsonl"))
        if d:
            argv += ["--stage-d", *d]
        if self.a.labels and Path(self.a.labels).exists():
            argv += ["--labels", self.a.labels]
        if budget_stop:
            argv.append("--budget-stop")
        self.run_local(argv, f"reach_{out.name}.log", 3600)
        return parse_next(nxt.read_text())

    def length(self, ck: str, pids: list[str]) -> float:
        want, tot, n = set(pids), 0, 0
        files = [self.cgraded(t, ck) for t in ("A", "B")] + sorted(
            self.graded.glob(f"E*/{ck}.jsonl")
        )
        for f in files:
            if f.exists():
                for ln in f.read_text().splitlines():
                    r = json.loads(ln)
                    if r["pid"] in want:
                        tot, n = tot + int(r["n_tok"]), n + 1
        return tot / n if n else L_DEFAULT

    def rate(self) -> float:
        """Generated tokens over sampling time of the fetched sampling jobs at --max-num-seqs."""
        if self.a.rate:
            return float(self.a.rate)
        tok = secs = 0.0
        for jd in sorted(self.runs.glob("*/*/")):
            try:
                if math_lib.is_cont(jd.parent.name):
                    continue
                job = json.loads((jd / "job.json").read_text())
                lines = (jd / "state" / "attempts.jsonl").read_text().splitlines()
                att = [json.loads(x) for x in lines if x.strip()]
            except (OSError, ValueError):
                continue
            if int(job.get("max_num_seqs") or 0) != self.a.max_num_seqs or not att:
                continue
            mf = jd / "logs" / f"metrics_a{att[-1].get('attempt', 0)}.jsonl"
            if not mf.exists():
                continue
            ms = [json.loads(x) for x in mf.read_text().splitlines() if x.strip()]
            ready = next((x for x in ms if x.get("event") == "engine_ready"), None)
            snaps = [x for x in ms if x.get("generation_tokens") is not None]
            if ready and snaps and snaps[-1]["t"] - ready["t"] >= 300:
                tok += snaps[-1]["generation_tokens"]
                secs += snaps[-1]["t"] - ready["t"]
        return tok / secs if secs else R_DEFAULT

    # ---- one direction -------------------------------------------------------------------------
    def rounds(self, d: str) -> list[dict]:
        return [json.loads(p.read_text()) for p in sorted(self.steps.glob(f"round_{d}_*.json"))]

    def collect(self, d: str) -> str:
        """Fetch and grade the direction's finished rounds; 'busy', 'idle' or 'halted'."""
        jobs, queues = self.jobs(), self.queues()
        running = {}
        for q in queues.values():
            if q.get("state") == "RUNNING" and q.get("alive") is not False:
                cur = str(q.get("current", "-")).split()
                if len(cur) >= 3:
                    running[f"{cur[1]}/{cur[2]}"] = q["queue"]
        busy = False
        for r in self.rounds(d):
            tag, ck, name = r["tag"], r["ckpt"], r["queue"]
            job = f"{tag}/{ck}"
            if self.done(f"grade_{tag}_{ck}"):
                continue
            j, q = jobs.get(job, {}), queues.get(name, {})
            if j.get("state") == "DONE" and j.get("complete") is True:
                if self.dry:
                    self.log("REACH_WOULD", f"fetch {job} and grade it")
                    busy = True
                    continue
                self.step(f"fetch_{tag}_{ck}", lambda job=job: self.fetch(job))
                self.step(f"grade_{tag}_{ck}", lambda tag=tag, ck=ck: self.grade(tag, ck))
                continue
            alive_q = q.get("state") == "RUNNING" and q.get("alive") is not False
            if j.get("state") == "RUNNING" and j.get("alive") is not False or job in running:
                busy = True
            elif j.get("state") == "RUNNING":
                return self.halt(d, f"{job} is DEAD (RUNNING marker, process gone)", r)
            elif alive_q:  # queued: waiting for weights or the GPU
                busy = True
            else:
                why = j.get("marker") or j.get("state") or "never started"
                return self.halt(d, f"{job} is not DONE and nothing runs it ({str(why)[:160]})", r)
        return "busy" if busy else "idle"

    def halt(self, d: str, why: str, r: dict) -> str:
        cmd = (f"GPUS={r['gpu']} MAX_NUM_SEQS={self.a.max_num_seqs} DELETE_WEIGHTS=0 "
               f"PROBLEMS_DIR={self.mirror} bash pod/math_pod.sh start {self.alias} {r['tag']} "
               f"{r['ckpt']} problems/{r['pidfile']} {r['n']}")  # fmt: skip
        self.once(f"halt_{d}", "REACH_HALT", f"{d}: {why}; see its queue.log; to resume it: "
                  f"{cmd}; then run reach.py again")  # fmt: skip
        return "halted"

    def launch_round(self, d: str, job: dict) -> str:
        tag, ck, n, pids = job["tag"], job["ckpt"], job["n"], job["pids"]
        name = f"{tag}/{ck}"
        if name in self.jobs() or (self.runs / tag / ck).exists() or self.done(f"round_{d}_{tag}"):
            raise Halt(f"{d}: {name} exists already (on the pod, fetched or launched): never twice")
        length, rate = self.length(ck, pids), self.rate()
        hours = budget.sampling_seconds(len(pids), n, length, rate) / 3600
        hours += budget.OVERHEAD_PER_JOB_H
        cost, spent = hours * self.a.price, self.spent()
        what = (f"{d} {tag} {ck}: {len(pids)} problems x {n} draws, L={length:,.0f} tok, "
                f"R={rate:,.0f} tok/s: {hours:.1f} h, ${cost:,.0f}; "
                f"spent ${spent:,.0f}")  # fmt: skip
        if spent + cost > self.a.budget_limit:
            msg = f"{what}: ${spent + cost:,.0f} > ${self.a.budget_limit:,.0f}; not started"
            if self.dry:
                self.log("REACH_WOULD_DECLINE", msg)
                return "over"
            self.mark(f"{d}_over", reason="budget", job=job, spent=spent, cost=cost)
            self.log("REACH_DECLINED_BUDGET", msg + f"; {d} ends here (cut short by the budget)")
            return "over"
        gpu = self.a.forward_gpu if d == "forward" else self.a.reverse_gpu
        if self.lane_busy(gpu):
            q = [k for k, v in self.queues().items() if v.get("state") == "RUNNING"
                 and v.get("gpus") == str(gpu)]  # fmt: skip
            self.once(f"wait_{d}", "REACH_WAIT", f"{what}: GPU {gpu} busy ({', '.join(q)})")
            return "busy"
        pidfile, queue = f"reach_{tag}_{ck}.pids", f"reach_{d[0]}_{tag}_{ck}"
        if self.dry:
            self.log("REACH_WOULD_START", f"{what}: queue {queue} on GPU {gpu} "
                     f"('{tag} {ck} problems/{pidfile} {n}')")  # fmt: skip
            return "busy"
        self.put_pids(pidfile, pids)
        if not self.launch(queue, [(tag, ck, f"problems/{pidfile}", n)], gpu, DELETE_WEIGHTS=0):
            return "busy"
        self.mark(f"round_{d}_{tag}", direction=d, tag=tag, ckpt=ck, n=n, pids=pids, gpu=gpu,
                  queue=queue, pidfile=pidfile, hours=hours, cost=cost, spent=spent)  # fmt: skip
        self.log("REACH_ROUND", f"{what}: queue {queue} on GPU {gpu}")
        return "busy"

    # ---- a pass ---------------------------------------------------------------------------------
    def hold_models(self) -> dict:
        def once() -> str:
            self.guard_check()
            rc, out = self.math_pod("hold", self.alias, "add", PRE, FINAL, timeout=1800)
            if rc != 0 or "HOLD" not in out:
                raise ctl.Retryable(out[-300:] or f"rc={rc}")
            return out.strip().splitlines()[-1]

        out = self.retry("hold dpo s2300", once)
        self.log("REACH_HOLD", f"{PRE} {FINAL} on the pod: {out}")
        return {"answer": out}

    def one_pass(self) -> dict[str, str]:
        self.check_controller()
        self.pod_status()
        if self.dry:
            if not self.done("hold"):
                self.log("REACH_WOULD", f"math_pod.sh hold {self.alias} add {PRE} {FINAL}")
        else:
            self.step("hold", self.hold_models)
        sets = self.sets()
        st = {}
        for d in DIRS:
            st[d] = "over" if self.done(f"{d}_over") else self.collect(d)
        if "idle" in st.values():
            out = self.dir / "dryrun" / "next" if self.dry else self.res / "next"
            lines = self.analysis(out, False, sets["sets_dir"])
            for d in DIRS:
                if st[d] != "idle":
                    continue
                job = group_direction(lines, d, sets)
                if job is None:
                    if self.dry:
                        self.log("REACH_WOULD", f"{d}: no more rounds; the direction is over")
                    else:
                        self.mark(f"{d}_over", reason="done", rounds=len(self.rounds(d)))
                        self.log("REACH_DONE", f"{d}: every round drawn ({len(self.rounds(d))})")
                    st[d] = "over"
                else:
                    st[d] = self.launch_round(d, job)
        if all(v == "over" for v in st.values()) and not self.dry and not self.done("final"):
            cut = any(self.marker(f"{d}_over").get("reason") == "budget" for d in DIRS)

            def final() -> dict:
                rest = self.analysis(self.res / "final", cut, sets["sets_dir"])
                return {"budget_stop": cut, "next_left": len(rest)}

            self.step("final", final)
            self.log("REACH_FINISHED", f"final reading in {self.res / 'final'}"
                     + (" (with --budget-stop)" if cut else ""))  # fmt: skip
        for d in DIRS:
            self.once(f"st_{d}", "REACH_STATE", f"{d}: {st[d]}")
        return st

    def run(self) -> int:
        self.check_controller()  # a refusal leaves nothing behind
        self.setup_dirs()
        lk = None
        if not self.dry:
            lk = open(self.dir / "reach.lock", "w")  # noqa: SIM115 (held for the whole run)
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                print(f"REACH_LOCKED: another reach.py runs for {self.alias}")
                return 3
        t_end = time.time() + self.a.max_hours * 3600
        try:
            while True:
                st = self.one_pass()
                if all(v == "over" for v in st.values()):
                    return 0
                if not self.a.follow or self.dry or time.time() > t_end:
                    return 2 if "halted" in st.values() else 0
                if "halted" in st.values() and "busy" not in st.values():
                    return 2
                self.sleep(self.a.follow)
        except Halt as h:
            self.log("REACH_HALT", str(h))
            return 2
        except KeyboardInterrupt:
            self.log("REACH_STOPPED", "")
            return 1
        finally:
            if lk is not None:
                with contextlib.suppress(OSError):
                    lk.close()

    def show(self) -> int:
        for d in DIRS:
            rs = self.rounds(d)
            over = self.marker(f"{d}_over")
            print(f"{d}: " + (", ".join(f"{r['tag']}/{r['ckpt']} {len(r['pids'])}x{r['n']}"
                                        + (" graded" if self.done(f"grade_{r['tag']}_{r['ckpt']}")
                                           else "") for r in rs) or "no round")
                  + (f"; over ({over.get('reason')})" if over else ""))  # fmt: skip
        lg = self.dir / "reach.log"
        if lg.exists():
            print("".join(lg.read_text().splitlines(keepends=True)[-10:]), end="")
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["step", "status"])
    ap.add_argument("--alias", required=True)
    ap.add_argument("--forward-gpu", type=int, default=0)
    ap.add_argument("--reverse-gpu", type=int, default=1)
    ap.add_argument("--budget-limit", type=float, default=390.0)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument(
        "--rate", type=float, help="tok/s per GPU for the projection (default: measured)"
    )
    ap.add_argument("--pod-created", help="default: controller_<alias>/settings.json")
    ap.add_argument("--price", type=float, help="$ per pod hour (default: the controller's)")
    ap.add_argument("--grade-py", default=ctl.DEFAULT_GRADE_PY)
    ap.add_argument("--dan-src", default=ctl.DEFAULT_DAN_SRC)
    ap.add_argument("--labels", default=None, help="R4 reader labels CSV, used when it exists")
    ap.add_argument("--follow", type=float, default=0.0, help="repeat every S seconds (>= 120)")
    ap.add_argument("--max-hours", type=float, default=48.0)
    ap.add_argument("--retry-wait", type=float, default=float(ctl.RETRY_WAIT_S))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--before-controller-done", action="store_true")
    ap.add_argument("--accept-pod-files", action="store_true")
    a = ap.parse_args(argv)
    if a.follow and a.follow < 120 and a.alias != "rp-dryrun":
        ap.error("--follow: at least 120 s")
    sett = (Path(os.environ.get("MP_DATA", "/scratch/cowifornia/nd-rl/olmo_elicit/math_passk"))
            / f"controller_{a.alias}" / "settings.json")  # fmt: skip
    s = json.loads(sett.read_text()) if sett.exists() else {}
    a.pod_created = a.pod_created or s.get("pod_created")
    a.price = a.price or s.get("price") or 10.58
    if not a.pod_created and a.cmd == "step":
        ap.error(f"--pod-created is required ({sett} not found)")
    r = Reach(a)
    return r.show() if a.cmd == "status" else r.run()


if __name__ == "__main__":
    sys.exit(main())
