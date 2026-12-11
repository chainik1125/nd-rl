"""pod/controller.py: decisions that do not need a pod (the full chain runs in
dryrun/run_controller_dryrun.sh)."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

X = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(X / "pod"))
import controller as ctl  # noqa: E402


def make(tmp_path, monkeypatch, created=None, **kw) -> ctl.Controller:
    """A controller for a pod created 2 hours ago unless the test says when (the controller prices
    the pod from the wall clock, so a fixed date would make the tests fail once it is far back)."""
    if created is None:
        created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 2 * 3600))
    monkeypatch.setenv("MP_DATA", str(tmp_path / "data"))
    a = argparse.Namespace(alias="rp-test", pod_created=created, poll=300.0, price=10.58,
                           budget_warn=280.0, labels=None, a_pids="all.pids",
                           grade_py=sys.executable, dan_src="/nonexistent", max_hours=1.0,
                           once=True, max_num_seqs=40, retry_wait=0.0,
                           d_budget_stop=285.0, ladder=False,
                           extra_budget_stop=390.0)  # fmt: skip
    for k, v in kw.items():
        setattr(a, k, v)
    c = ctl.Controller(a)
    c.setup_dirs()
    return c


def job(state, rows=0, expected=100, **kw):
    return {"state": state, "rows": rows, "expected": expected, **kw}


def status(c, jobs=None, queues=None):
    c.status = {"jobs": [{"job": k, **v} for k, v in (jobs or {}).items()],
                "queues": [{"queue": k, **v} for k, v in (queues or {}).items()]}  # fmt: skip


# ---- stage-D lists -------------------------------------------------------------------------------
def test_next_list_one_round_one_job():
    cur = ["p1", "p2", "p3"]
    assert ctl.group_next({"p3": 32, "p1": 32}, 1, cur) == [("D1", 32, ["p1", "p3"])]
    assert ctl.group_next({"p2": 16}, 4, cur) == [("D4", 16, ["p2"])]
    assert ctl.group_next({"p2": 32}, 7, cur) == [("D7", 32, ["p2"])]


def test_next_list_with_several_n_becomes_parts():
    assert ctl.group_next({"p1": 32, "p2": 16, "p3": 32}, 2, ["p1", "p2", "p3"]) == [
        ("D2p1", 32, ["p1", "p3"]),
        ("D2p2", 16, ["p2"]),
    ]


@pytest.mark.parametrize(
    "nxt,rnd",
    [({"zz": 32}, 1), ({"p1": 0}, 1), ({"p1": 225}, 1), ({"p1": 32}, 8), ({"p1": 32}, 0)],
)
def test_next_list_refusals(nxt, rnd):
    with pytest.raises(ctl.Halt):
        ctl.group_next(nxt, rnd, ["p1"])


def test_parse_next():
    assert ctl.parse_next("p1:32\np2:16\n") == {"p1": 32, "p2": 16}
    assert ctl.parse_next("") == {}
    for bad in ("p1", "p1:x", "p1:32 p1:16"):
        with pytest.raises(ctl.Halt):
            ctl.parse_next(bad)


# ---- guards --------------------------------------------------------------------------------------
def test_poll_guard_and_alias():
    with pytest.raises(SystemExit):
        ctl.main(["status", "--alias", "rp-mp2", "--poll", "60"])
    with pytest.raises(SystemExit):
        ctl.main(["status", "--alias", "mp2"])


def test_launch_env_drops_inherited_lane_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("DELETE_WEIGHTS", "1")
    monkeypatch.setenv("GPUS", "0")
    monkeypatch.setenv("MAX_NUM_SEQS", "32")
    c = make(tmp_path, monkeypatch)
    e = c.mp_env(GPUS=1, KEEP_WEIGHTS="dpo")
    assert "DELETE_WEIGHTS" not in e and e["GPUS"] == "1" and e["KEEP_WEIGHTS"] == "dpo"
    assert e["MAX_NUM_SEQS"] == "40"  # from --max-num-seqs, never from the caller's environment
    assert e["PROBLEMS_DIR"] == str(c.mirror) and e["MP_DATA"] == str(tmp_path / "data")


def test_single_instance_lock(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    lk = open(c.dir / "controller.lock", "w")  # noqa: SIM115
    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert c.run() == 3
    finally:
        lk.close()


# ---- failures ------------------------------------------------------------------------------------
def test_failed_job_being_retried_is_not_a_halt(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    status(c, {"A/dpo": job("FAILED", marker="rc=1")},
           {"qA1": {"state": "RUNNING", "alive": True, "current": "1 A dpo",
                    "gpus": "1"}})  # fmt: skip
    c.check_failures()


@pytest.mark.parametrize(
    "jobs,queues,why",
    [
        ({"A/dpo": job("FAILED", marker="rc=143 stopped")}, {}, "FAILED"),
        ({"A/s2300": job("RUNNING", alive=False)}, {}, "DEAD"),
        ({"A/s2300": job("DONE", complete=False)}, {}, "not complete"),
    ],
)
def test_failures_halt(tmp_path, monkeypatch, jobs, queues, why):
    c = make(tmp_path, monkeypatch)
    status(c, jobs, queues)
    with pytest.raises(ctl.Halt, match=why):
        c.check_failures()


def test_launched_queue_that_ended_without_its_job_halts(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    c.mark("start_B")
    c.mark("launch_B_dpo", queue="B_dpo", lines=[["B", "dpo", "problems/candidates.pids", "8"]])
    status(c, {}, {"B_dpo": {"state": "DONE", "gpus": "1"}})
    with pytest.raises(ctl.Halt, match="ended but B/dpo"):
        c.check_failures()
    status(c, {}, {"B_dpo": {"state": "STOPPED", "gpus": "1"}})
    with pytest.raises(ctl.Halt, match="stopped"):
        c.check_failures()


def test_stage_a_missing_halts(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    status(c, {}, {})
    with pytest.raises(ctl.Halt, match="stage A is not on the pod"):
        c.phase_a()
    status(c, {"A/dpo": job("RUNNING", alive=True)}, {})
    assert c.phase_a() is False  # waiting


def test_lane_busy(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    status(c, {}, {"qA0": {"state": "RUNNING", "alive": True, "gpus": "0"},
                   "qA1": {"state": "DONE", "gpus": "1"}})  # fmt: skip
    assert c.lane_busy(0) and not c.lane_busy(1)


# ---- cost ----------------------------------------------------------------------------------------
def test_projection_uses_the_longer_lane_and_measures(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    (c.mirror / "all.pids").write_text("".join(f"p{i}\n" for i in range(284)))
    status(c, {"A/s2300": job("RUNNING", rows=568, expected=1136, tok_s_attempt=1300),
               "A/dpo": job("RUNNING", rows=0, expected=1136, tok_s_attempt=1300)})  # fmt: skip
    rem, length, rate, bound = c.remaining_hours()
    assert (length, rate, bound) == (19_000, 1300, True)
    s = 3600.0

    def h(p, k):
        return p * k * 19_000 / 1300 / s

    # Amendment 1: 12 curated problems, C 32 draws, D7 rounds of 32 (upper: all 12; central: 6)
    lane1 = h(284, 4) + h(60, 8) + h(12, 32) + h(12, 32) * 7 + 0.13 * 9
    lane1_c = h(284, 4) + h(60, 8) + h(12, 32) + h(6, 32) * 7 + 0.13 * 9
    lane0 = h(284, 4) / 2 + h(60, 8) + 6 * h(12, 32) + 0.13 * 7
    assert rem == pytest.approx(max(lane0, lane1))
    assert c.remaining_hours(central=True)[0] == pytest.approx(max(lane0, lane1_c))
    c.mark("d_done", after_round=0, reason="the list is empty", left=0)
    rem2, *_ = c.remaining_hours()
    assert rem2 == pytest.approx(max(lane0, lane1 - h(12, 32) * 7 - 0.13 * 7))


def test_budget_warn_logged_and_nothing_else(tmp_path, monkeypatch):
    early = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 30 * 3600))
    c = make(tmp_path, monkeypatch, created=early)
    status(c, {"A/s2300": job("RUNNING", rows=10, expected=1136)})
    c.budget_check()
    c.budget_check()  # not repeated until the projection grows by $10
    log = (c.dir / "controller.log").read_text()
    assert log.count("BUDGET_WARN projected total $") == 1 and "spent $317" in log


# ---- the rebalance script, run on a fake pod tree ------------------------------------------------
def fake_queue(tmp_path, started, lines, models=(), outs=(), alive=True):
    root, models_d = tmp_path / "mp", tmp_path / "models"
    q = root / "queues" / "qC0"
    (q / "state").mkdir(parents=True)
    models_d.mkdir()
    (q / "queue.txt").write_text("".join(f"C {ck} problems/curated.pids 16\n" for ck in lines))
    (q / "state" / "RUNNING").write_text("x")
    pid = os.getpid() if alive else 2**22 + 12345
    (q / "state" / "pid").write_text(f"{pid} 1 t qC0\n")
    (q / "state" / "current").write_text(f"{started} C {lines[started - 1]}\n")
    for ck in models:
        (models_d / ck).mkdir()
    for ck in outs:
        (root / "out" / "C" / ck).mkdir(parents=True)
    return root, models_d, q


def run_move(root, models_d, token="t1"):
    argv = [sys.executable, "-", str(root), str(models_d), "qC0", token]
    r = subprocess.run(argv, input=ctl.MOVE_SCRIPT,
                       capture_output=True, text=True, check=True)  # fmt: skip
    return r.stdout.strip()


def test_move_takes_the_last_line_when_two_wait(tmp_path):
    lines = ["s2300", "s1600", "s1100", "s0750", "s0500", "s0100"]
    root, md, q = fake_queue(tmp_path, 2, lines, models=("s1600", "s1100"), outs=("s2300", "s1600"))
    assert run_move(root, md) == "MOVED C s0100 problems/curated.pids 16"
    assert [ln.split()[1] for ln in (q / "queue.txt").read_text().splitlines()] == lines[:-1]
    assert (
        list(q.glob("queue.txt.before_move_*")) and "MOVED C s0100" in (q / "moved.log").read_text()
    )


@pytest.mark.parametrize(
    "started,models,alive,why",
    [
        (5, (), True, "1 line(s)"),  # only s0100 waits
        (4, ("s0100",), True, "1 line(s)"),  # s0100's weights are on disk (prefetch)
        (2, (), False, "process is gone"),
    ],
)
def test_move_refused(tmp_path, started, models, alive, why):
    lines = ["s2300", "s1600", "s1100", "s0750", "s0500", "s0100"]
    root, md, q = fake_queue(tmp_path, started, lines, models=models, alive=alive)
    before = (q / "queue.txt").read_text()
    out = run_move(root, md)
    assert out.startswith("NO_MOVE") and why in out
    assert (q / "queue.txt").read_text() == before


def test_status_and_stop_without_a_running_controller(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MP_DATA", str(tmp_path / "data"))
    assert ctl.main(["status", "--alias", "rp-test"]) == 0
    assert "not running" in capsys.readouterr().out
    assert ctl.main(["stop", "--alias", "rp-test"]) == 0
    assert (tmp_path / "data" / "controller_rp-test" / "STOP").exists()


def test_move_retried_with_the_same_token_is_not_repeated(tmp_path):
    lines = ["s2300", "s1600", "s1100", "s0750", "s0500", "s0100"]
    root, md, q = fake_queue(tmp_path, 1, lines, outs=("s2300",))
    first = run_move(root, md, token="tok-a")
    assert first == "MOVED C s0100 problems/curated.pids 16"
    assert run_move(root, md, token="tok-a") == first  # the lost answer, reported again
    assert len((q / "queue.txt").read_text().splitlines()) == 5  # one line removed, not two


# ---- push guard, retries, MAX_NUM_SEQS -----------------------------------------------------------
def test_push_guard_halts_on_a_changed_pod_file_and_ignores_pid_lists(tmp_path, monkeypatch):
    csv_p = tmp_path / "ck.csv"
    csv_p.write_text((X / "checkpoints.csv").read_text())
    monkeypatch.setenv("CKPT_CSV_LOCAL", str(csv_p))
    c = make(tmp_path, monkeypatch)
    (c.mirror / "problems.jsonl").write_text('{"pid": "p1"}\n')
    c.guard_record()
    names = json.loads((c.dir / "push_guard.json").read_text())
    assert {"pod/math_lib.py", "pod/math_job.sh", "budget.py", "checkpoints.csv", "grade_math.py",
            "problems/problems.jsonl"} <= set(names)  # fmt: skip
    (c.mirror / "candidates.pids").write_text("p1\n")  # the controller's own lists are exempt
    c.guard_check()
    csv_p.write_text(csv_p.read_text() + "\n")
    with pytest.raises(ctl.Halt, match="pod files changed since start: checkpoints.csv"):
        c.guard_check()
    c.guard_record()  # a restart accepts the change
    c.guard_check()


def fail_then(n_fail, ok):
    calls = {"n": 0}

    def fn(*a, **k):
        calls["n"] += 1
        if calls["n"] <= n_fail:
            return subprocess.CompletedProcess([], 255, "", "ssh: connect to host: timed out")
        return ok

    return fn, calls


def test_status_retried_then_halt(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    ok = subprocess.CompletedProcess([], 0, json.dumps({"jobs": [], "queues": []}), "")
    fn, calls = fail_then(2, ok)
    monkeypatch.setattr(c, "ssh", fn)
    assert c.pod_status() == {"jobs": [], "queues": []} and calls["n"] == 3
    assert (c.dir / "controller.log").read_text().count("SSH_RETRY status of rp-test") == 2
    fn, calls = fail_then(9, ok)
    monkeypatch.setattr(c, "ssh", fn)
    with pytest.raises(ctl.Halt, match="failed 4 times"):
        c.pod_status()
    assert calls["n"] == 4


def test_launch_retry_finds_the_queue_and_does_not_start_it_twice(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    c.guard_record()
    status(c, {}, {})
    sent = []

    def math_pod(*args, **env):
        sent.append(args)
        return 255, "ssh: connect to host rp-test: Connection timed out"

    def pod_status():  # the first attempt did start it before the connection dropped
        status(c, {}, {"B_dpo": {"state": "RUNNING", "alive": True, "gpus": "1"}})
        return c.status

    monkeypatch.setattr(c, "math_pod", math_pod)
    monkeypatch.setattr(c, "pod_status", pod_status)
    assert c.launch("B_dpo", [("B", "dpo", "problems/candidates.pids", 8)], 1) is True
    assert len(sent) == 1 and c.marker("launch_B_dpo")["how"] == "found"


def test_launch_refusal_is_not_retried(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    c.guard_record()
    status(c, {}, {})
    sent = []
    monkeypatch.setattr(c, "math_pod", lambda *a, **k: sent.append(a) or (2, "QUEUE FILE REFUSED"))
    with pytest.raises(ctl.Halt, match="could not start queue"):
        c.launch("B_dpo", [("B", "dpo", "problems/candidates.pids", 8)], 1)
    assert len(sent) == 1 and not c.done("launch_B_dpo")


def test_fetch_incomplete_halts_at_once_connection_errors_are_retried(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    sent = []
    monkeypatch.setattr(
        c,
        "math_pod",
        lambda *a, **k: (
            sent.append(a)
            or (1, "FETCH_INCOMPLETE A: 9 files md5-equal, but not DONE and complete: A/dpo:FAILED")
        ),
    )
    with pytest.raises(ctl.Halt, match="FETCH_INCOMPLETE"):
        c.fetch("A")
    assert len(sent) == 1
    answers = iter([(255, "ssh: connect to host: timed out"), (0, "FETCH_OK A: 9 files ...")])
    monkeypatch.setattr(c, "math_pod", lambda *a, **k: next(answers))
    assert c.fetch("A")["line"].startswith("FETCH_OK A:")
    assert "SSH_RETRY fetch A" in (c.dir / "controller.log").read_text()


def test_options_and_the_start_line(tmp_path, monkeypatch):
    for bad in (["--max-num-seqs", "0"], ["--retry-wait", "10"]):
        with pytest.raises(SystemExit):
            ctl.main(["status", "--alias", "rp-mp2", *bad])
    src = tmp_path / "src"
    src.mkdir()
    (src / "problems.jsonl").write_text('{"pid": "p1"}\n')
    (src / "all.pids").write_text("p1\n")
    monkeypatch.setenv("PROBLEMS_DIR", str(src))
    c = make(tmp_path, monkeypatch, max_num_seqs=32)
    monkeypatch.setattr(c, "tick", lambda: True)
    monkeypatch.setattr(c, "grader_selftest", lambda: None)  # tested on its own below
    assert c.run() == 0
    assert json.loads((c.dir / "settings.json").read_text())["max_num_seqs"] == 32
    assert "max_num_seqs 32 for every queue it launches" in (c.dir / "controller.log").read_text()
    assert c.mp_env()["MAX_NUM_SEQS"] == "32"


# ---- Amendment 1: D budget rule, D7, dpo kept until D is finished, grader self-test ------------
def lane1_ready(tmp_path, monkeypatch, created, nxt, rounds_done=0):
    c = make(tmp_path, monkeypatch, created=created, d_budget_stop=285.0)
    (c.mirror / "curated.pids").write_text("p1\np2\np3\n")
    for m in ("fetch_C_dpo", "grade_C_dpo"):
        c.mark(m)
    for r in range(1, rounds_done + 1):
        c.mark(f"d_round_{r}", jobs=[[f"D{r}", 32, ["p1"]]])
        c.mark(f"fetch_D{r}")
        c.mark(f"grade_D{r}_dpo")
    status(
        c,
        {
            "C/dpo": job("DONE", complete=True),
            **{f"D{r}/dpo": job("DONE", complete=True) for r in range(1, rounds_done + 1)},
        },
    )
    c.d_calls = []
    monkeypatch.setattr(c, "d_list", lambda rnd, budget_stop=False: c.d_calls.append(
        (rnd, budget_stop)) or ({} if budget_stop else dict(nxt)))  # fmt: skip
    launched = []
    monkeypatch.setattr(c, "launch", lambda name, lines, gpu, **env: launched.append(
        (name, lines, gpu, env)) or True)  # fmt: skip
    return c, launched


def test_d_round_not_started_at_or_above_the_budget(tmp_path, monkeypatch):
    early = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 27 * 3600))  # $285.7
    c, launched = lane1_ready(tmp_path, monkeypatch, early, {"p1": 32, "p3": 32}, rounds_done=2)
    c.lane1()
    assert launched == [] and c.marker("d_done")["reason"] == "budget"
    assert c.d_calls == [(3, False), (3, True)]  # the list, then the final --budget-stop analysis
    assert (
        c.marker("d_done")["pids_left"] == ["p1", "p3"] and c.marker("d_done")["after_round"] == 2
    )
    line = [ln for ln in (c.dir / "controller.log").read_text().splitlines() if "D_STOPPED" in ln][
        0
    ]
    assert "D_STOPPED_BUDGET spent $285" in line and "round D3 not started" in line
    assert "p1:32 p3:32" in line


def test_d_round_started_below_the_budget_keeps_dpo(tmp_path, monkeypatch):
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    c, launched = lane1_ready(tmp_path, monkeypatch, now, {"p2": 32})
    c.lane1()
    assert launched == [
        ("qD1", [("D1", "dpo", "problems/d1.pids", 32)], 1, {"KEEP_WEIGHTS": "dpo"})
    ]
    assert c.done("d_round_1") and not c.done("d_done")


def test_d_ends_after_d7_even_with_a_list(tmp_path, monkeypatch):
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    c, launched = lane1_ready(tmp_path, monkeypatch, now, {"p1": 32}, rounds_done=7)
    c.lane1()
    assert launched == [] and c.marker("d_done")["reason"] == "after round D7"
    assert "D_DONE stage D ends after 7 round(s)" in (c.dir / "controller.log").read_text()


def test_moved_job_keeps_dpo_until_d_is_finished(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    c.mark("move_s0100", ckpt="s0100", line=["C", "s0100", "problems/curated.pids", "32"])
    status(c, {}, {"qC0": {"state": "DONE", "gpus": "0"}})
    got = []
    monkeypatch.setattr(c, "launch", lambda name, lines, gpu, **env: got.append(env) or True)
    c.rebalance()
    assert got == [{"DELETE_WEIGHTS": 1, "KEEP_WEIGHTS": "dpo"}]
    c.mark("d_done", reason="budget")
    got.clear()
    c.rebalance()
    assert got[0] == {"DELETE_WEIGHTS": 1, "KEEP_WEIGHTS": ""}


def test_grader_selftest_must_pass(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch)
    monkeypatch.setattr(c, "olmo32", lambda: tmp_path)
    monkeypatch.setattr(c, "run_local", lambda *a, **k: "self-test: 284 references, 80 failures\n")
    with pytest.raises(ctl.Halt, match="80 failures"):
        c.grader_selftest()
    monkeypatch.setattr(c, "run_local", lambda *a, **k: "self-test: 284 references, 0 failures\n")
    c.grader_selftest()
    assert "GRADER_SELFTEST_OK" in (c.dir / "controller.log").read_text()
    assert ctl.DEFAULT_GRADE_PY == "/scratch/cowifornia/nd-rl/olmo_math/venv_grade_math/bin/python"


# ---- Amendment 2: the ladder on lane 0; Amendment 3: continuations are not the controller's ----
STEPS = {"0": "dpo", "100": "s0100", "500": "s0500"}


def test_ladder_list_parsing_and_waves():
    cur = ["p1", "p2", "p3"]
    nxt = ctl.parse_ladder_next("s0100 p3 32\n100 p1 32\ns0500 p2 16\n", cur, STEPS)
    assert nxt == {"s0100": {"p3": 32, "p1": 32}, "s0500": {"p2": 16}}
    assert ctl.group_ladder(nxt, 1, cur) == [("L1", "s0100", 32, ["p1", "p3"]),
                                             ("L1", "s0500", 16, ["p2"])]  # fmt: skip
    mixed = {"s0100": {"p1": 32, "p2": 16}}
    assert ctl.group_ladder(mixed, 2, cur) == [("L2p1", "s0100", 32, ["p1"]),
                                               ("L2p2", "s0100", 16, ["p2"])]  # fmt: skip
    for bad in ("s0750 p1 32", "s0100 zz 32", "s0100 p1 33", "s0100 p1", "s0100 p1 8\ns0100 p1 8"):
        with pytest.raises(ctl.Halt):
            ctl.parse_ladder_next(bad, cur, STEPS)
    with pytest.raises(ctl.Halt):
        ctl.group_ladder(nxt, 10, cur)


def ladder_ready(tmp_path, monkeypatch, lists, **kw):
    """A controller after stage C on lane 0; fetch, grade, analysis, launch and hold stubbed."""
    c = make(tmp_path, monkeypatch, ladder=True, **kw)
    (c.mirror / "curated.pids").write_text("p1\np2\np3\n")
    for m in ("start_B", "start_C", "fetch_C_dpo", "grade_C_dpo", "ladder_hold"):
        c.mark(m)
    calls = {"fetch": [], "grade": [], "list": [], "launch": [], "hold": []}
    monkeypatch.setattr(c, "fetch", lambda w: calls["fetch"].append(w) or {})
    monkeypatch.setattr(c, "grade", lambda t, ck: calls["grade"].append(f"{t}/{ck}") or {})
    monkeypatch.setattr(c, "hold", lambda a: calls["hold"].append(a) or {})

    def fake_list(w, budget_stop=False):
        calls["list"].append((w, budget_stop))
        return {} if budget_stop or not lists else lists.pop(0)

    monkeypatch.setattr(c, "ladder_list", fake_list)
    monkeypatch.setattr(c, "launch", lambda name, lines, gpu, **env: calls["launch"].append(
        (name, lines, gpu, env)) or True)  # fmt: skip
    return c, calls


C_DONE = {f"C/{ck}": job("DONE", complete=True) for ck in ("dpo", "s0100", "s0500")}


def test_ladder_waits_for_qc0_then_runs_waves_and_ends_after_d(tmp_path, monkeypatch):
    lists = [{"s0100": {"p1": 32, "p3": 32}}, {}, {}]
    c, calls = ladder_ready(tmp_path, monkeypatch, lists)
    status(c, C_DONE, {"qC0": {"state": "RUNNING", "gpus": "0", "alive": True}})
    c.ladder()
    assert calls["list"] == [] and calls["launch"] == []
    status(c, C_DONE, {"qC0": {"state": "DONE", "gpus": "0"}})
    c.ladder()
    assert calls["fetch"] == ["C/s0100", "C/s0500"] and calls["grade"] == ["C/s0100", "C/s0500"]
    assert calls["launch"] == [("qL1", [("L1", "s0100", "problems/l1_s0100.pids", 32)], 0, {})]
    assert (c.mirror / "l1_s0100.pids").read_text() == "p1\np3\n"
    assert c.marker("ladder_wave_1")["jobs"] == [["L1", "s0100", 32, ["p1", "p3"]]]
    # the wave runs: nothing else happens
    status(c, {**C_DONE, "L1/s0100": job("RUNNING", alive=True)},
           {"qC0": {"state": "DONE", "gpus": "0"}, "qL1": {"state": "RUNNING", "gpus": "0",
                                                         "alive": True}})  # fmt: skip
    c.ladder()
    assert len(calls["list"]) == 1
    # done: fetched and graded; the list is empty while D runs -> wait, computed once per input
    status(c, {**C_DONE, "L1/s0100": job("DONE", complete=True)},
           {"qC0": {"state": "DONE", "gpus": "0"},
            "qL1": {"state": "DONE", "gpus": "0"}})  # fmt: skip
    c.ladder()
    c.ladder()
    assert calls["fetch"][-1] == "L1/s0100" and calls["grade"][-1] == "L1/s0100"
    assert len(calls["list"]) == 2 and not c.done("ladder_done")
    assert "LADDER_WAIT" in (c.dir / "controller.log").read_text()
    assert not c.finish()  # stage D is not finished, nor the ladder
    c.mark("d_done", reason="the list is empty")
    c.ladder()
    assert len(calls["list"]) == 3 and c.marker("ladder_done")["reason"] == "empty list"
    assert calls["hold"] == ["release"] and "LADDER_DONE" in (c.dir / "controller.log").read_text()


def test_ladder_declined_by_the_budget_rule(tmp_path, monkeypatch):
    early = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 36.6 * 3600))  # $387
    c, calls = ladder_ready(tmp_path, monkeypatch, [{"s0100": {"p1": 32, "p2": 32}}],
                            created=early)  # fmt: skip
    status(c, C_DONE, {"qC0": {"state": "DONE", "gpus": "0"}})
    c.ladder()
    assert calls["launch"] == [] and c.marker("ladder_done")["reason"] == "budget"
    assert calls["list"] == [(1, False), (1, True)] and calls["hold"] == ["release"]
    line = [ln for ln in (c.dir / "controller.log").read_text().splitlines() if "DECLINED" in ln]
    assert "LADDER_DECLINED_BUDGET wave L1 not started: spent $387" in line[0]
    assert "s0100 p1 p2" in line[0]


def test_ladder_errors_stop_the_ladder_only(tmp_path, monkeypatch):
    c, calls = ladder_ready(tmp_path, monkeypatch, [{"s0500": {"p1": 32}}])
    c.mark("ladder_wave_1", wave=1, jobs=[["L1", "s0500", 32, ["p1"]]])
    status(c, {**C_DONE, "L1/s0500": job("DONE", complete=True)},
           {"qC0": {"state": "DONE", "gpus": "0"},
            "qL1": {"state": "DONE", "gpus": "0"}})  # fmt: skip
    c.ladder()  # s0500 may draw one extra round per problem: a second is refused
    assert "at most 1 extra rounds" in c.marker("ladder_halted")["reason"]
    assert calls["launch"] == [] and "LADDER_HALT" in (c.dir / "controller.log").read_text()
    c2, _ = ladder_ready(tmp_path / "b", monkeypatch, [])
    c2.mark("ladder_wave_1", wave=1, jobs=[["L1", "s0100", 32, ["p1"]]])
    status(c2, {**C_DONE, "L1/s0100": job("FAILED", marker="rc=1")},
           {"qC0": {"state": "DONE", "gpus": "0"},
            "qL1": {"state": "DONE", "gpus": "0"}})  # fmt: skip
    c2.check_failures()  # the controller itself does not halt on a ladder job
    c2.ladder()
    assert "L1/s0100 FAILED" in c2.marker("ladder_halted")["reason"]


def test_rate_is_tokens_over_sampling_time_not_the_tails_last_rate(tmp_path, monkeypatch):
    # 2026-12-09: right after B ended the projection used R = 222-324 tok/s (the finished jobs'
    # last-reported tail rates) while the jobs had run at about 920: R is now the generated tokens
    # of the finished and running jobs over their sampling time
    c = make(tmp_path, monkeypatch)
    now = ctl.parse_utc("2026-12-09T06:00:00Z")
    status(c, {"B/dpo": job("DONE", complete=True, mean_n_tok=26_532, tok_s_recent=222,
                            tok_s_attempt=905, engine_ready_utc="2026-12-09T04:22:00Z",
                            gen_tokens=5_310_000, marker="2026-12-09T05:59:20Z rc=0 present=200"),
               "C/dpo": job("RUNNING", tok_s_recent=1_400, tok_s_attempt=700,
                            engine_ready_utc="2026-12-09T05:30:00Z", gen_tokens=1_656_000),
               "C/s2300": job("RUNNING", engine_ready_utc="2026-12-09T05:58:00Z",
                              gen_tokens=90_000),  # under 5 min of sampling: not counted
               "XA/dpo": job("DONE", complete=True, mean_n_tok=48_000,
                             engine_ready_utc="2026-12-09T04:00:00Z", gen_tokens=99_000_000,
                             marker="2026-12-09T05:00:00Z rc=0")})  # fmt: skip
    length, rate = c.measures(now=now)
    want = (5_310_000 + 1_656_000) / ((97 * 60 + 20) + 30 * 60)
    assert length == 26_532 and rate == pytest.approx(want) and 900 < rate < 960
    # no engine counters yet (jobs just started): the running jobs' reported attempt rates
    status(
        c,
        {
            "C/dpo": job("RUNNING", tok_s_attempt=950, tok_s_recent=1_300),
            "B/dpo": job("DONE", complete=True, mean_n_tok=26_000, tok_s_recent=222),
        },
    )
    assert c.measures(now=now) == (26_000, 950)


def test_holds_set_once_and_continuations_ignored(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch, ladder=True)
    got = []
    monkeypatch.setattr(c, "hold", lambda a: got.append(a) or {})
    monkeypatch.setattr(c, "pod_status", lambda: True)
    monkeypatch.setattr(c, "phase_a", lambda: False)
    status(c, {"A/s2300": job("RUNNING", tok_s_attempt=1000, alive=True),
               "XA/dpo": job("FAILED", marker="rc=7"),
               "XC/s0100": job("DONE", complete=True, mean_n_tok=48_000,
                               count_present=50)})  # fmt: skip
    c.tick()
    c.tick()
    assert got == ["add"] and c.done("ladder_hold")
    assert c.measures() == (19_000, 1000)  # the continuation's 48,000 tokens are not a draw length
    c.check_failures()  # a declined continuation job is not the controller's business
    assert "draws done 0" in c.suffix()


def test_projection_counts_the_ladder_on_lane_0(tmp_path, monkeypatch):
    c = make(tmp_path, monkeypatch, ladder=True)
    (c.mirror / "curated.pids").write_text("".join(f"p{i}\n" for i in range(12)))
    c.mark("start_B")
    c.mark("start_C")
    status(c, {f"C/{ck}": job("DONE", complete=True) for ck in ctl.ALL_C}
           | {f"A/{ck}": job("DONE", complete=True) for ck in ("s2300", "dpo")}
           | {f"B/{ck}": job("DONE", complete=True) for ck in ("s2300", "dpo")})  # fmt: skip
    c.mark("d_done", reason="the list is empty")
    rem, length, rate, _ = c.remaining_hours()
    one = 12 * 32 * length / rate / 3600 + 0.13
    assert rem == pytest.approx(4 * one)  # 3 rounds of s0100 and 1 of s0500, upper bound
    c.mark("ladder_done", reason="empty list")
    assert c.remaining_hours()[0] == pytest.approx(0.0)
