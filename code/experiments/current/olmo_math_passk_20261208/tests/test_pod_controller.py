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


def make(tmp_path, monkeypatch, created="2026-12-08T20:44:15Z", **kw) -> ctl.Controller:
    monkeypatch.setenv("MP_DATA", str(tmp_path / "data"))
    a = argparse.Namespace(alias="rp-test", pod_created=created, poll=300.0, price=10.58,
                           budget_warn=280.0, labels=None, a_pids="all.pids",
                           grade_py=sys.executable, dan_src="/nonexistent", max_hours=1.0,
                           once=True, max_num_seqs=40, retry_wait=0.0)  # fmt: skip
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


def test_next_list_with_several_n_becomes_parts():
    assert ctl.group_next({"p1": 32, "p2": 16, "p3": 32}, 2, ["p1", "p2", "p3"]) == [
        ("D2p1", 32, ["p1", "p3"]),
        ("D2p2", 16, ["p2"]),
    ]


@pytest.mark.parametrize(
    "nxt,rnd",
    [({"zz": 32}, 1), ({"p1": 0}, 1), ({"p1": 113}, 1), ({"p1": 32}, 5), ({"p1": 32}, 0)],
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

    lane1 = h(284, 4) + h(60, 8) + h(30, 16) + h(30, 32) * 3 + h(30, 16) + 0.13 * 6
    lane0 = h(284, 4) / 2 + h(60, 8) + 6 * h(30, 16) + 0.13 * 7
    assert rem == pytest.approx(max(lane0, lane1))
    c.mark("d_done", after_round=0, reason="the list is empty", left=0)
    rem2, *_ = c.remaining_hours()
    assert rem2 < rem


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
    assert c.run() == 0
    assert json.loads((c.dir / "settings.json").read_text())["max_num_seqs"] == 32
    assert "max_num_seqs 32 for every queue it launches" in (c.dir / "controller.log").read_text()
    assert c.mp_env()["MAX_NUM_SEQS"] == "32"
