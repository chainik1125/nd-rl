"""reach.py (Amendment 4's helper) with the pod, the analysis and the grader stubbed."""

import argparse
import json
import sys
import time
from pathlib import Path

import pytest

X = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(X))
sys.path.insert(0, str(X / "pod"))
import reach  # noqa: E402

SETS = {"forward": {"f1", "f2", "fc"}, "reverse": {"r1", "r2"}}


def make(tmp_path, monkeypatch, done=True, created_h=21.0, setup=True, **kw) -> reach.Reach:
    data = tmp_path / "data"
    monkeypatch.setenv("MP_DATA", str(data))
    cdir = data / "controller_rp-test"
    (cdir / "problems").mkdir(parents=True)
    (cdir / "controller.log").write_text(
        "2026-12-09T16:00:00Z CONTROLLER_DONE stages A-D finished\n" if done else "x START\n"
    )
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - created_h * 3600))
    a = argparse.Namespace(alias="rp-test", pod_created=created, price=10.58, retry_wait=0.0,
                           grade_py=sys.executable, dan_src="/nonexistent", labels=None,
                           max_num_seqs=32, forward_gpu=0, reverse_gpu=1, budget_limit=390.0,
                           rate=920.0, follow=0.0, max_hours=1.0, dry_run=False,
                           before_controller_done=False, accept_pod_files=False)  # fmt: skip
    for k, v in kw.items():
        setattr(a, k, v)
    r = reach.Reach(a)
    if setup:
        r.setup_dirs()
    calls = []
    r.calls = calls
    monkeypatch.setattr(r, "pod_status", lambda: r.status)
    monkeypatch.setattr(r, "sets", lambda: {**SETS, "sets_dir": r.sel})
    monkeypatch.setattr(r, "hold_models", lambda: calls.append(("hold",)) or {})
    monkeypatch.setattr(r, "fetch", lambda job: calls.append(("fetch", job)) or {})
    monkeypatch.setattr(r, "grade", lambda t, c: calls.append(("grade", t, c)) or {})
    monkeypatch.setattr(r, "length", lambda ck, pids: 27_000.0)

    def launch(name, lines, gpu, **env):
        calls.append(("launch", name, lines, gpu, env))
        return True

    monkeypatch.setattr(r, "launch", launch)
    r.status = {"jobs": [], "queues": []}
    r.next_lines = []
    monkeypatch.setattr(r, "analysis", lambda out, bs, sd: calls.append(("analysis", bs))
                        or list(r.next_lines))  # fmt: skip
    return r


def status(r, jobs=None, queues=None):
    r.status = {"jobs": [{"job": k, **v} for k, v in (jobs or {}).items()],
                "queues": [{"queue": k, **v} for k, v in (queues or {}).items()]}  # fmt: skip


def test_next_lines_group_into_one_job_per_direction():
    lines = reach.parse_next("dpo E f1 32\ndpo E f2 32\ns2300 E r1 32\ns2300 E r2 32\n")
    assert reach.group_direction(lines, "forward", SETS) == {
        "tag": "E", "ckpt": "dpo", "n": 32, "pids": ["f1", "f2"]}  # fmt: skip
    assert reach.group_direction(lines, "reverse", SETS)["ckpt"] == "s2300"
    assert reach.group_direction([], "forward", SETS) is None
    # the solver round runs the other model: Ep4 on s2300 for forward problems
    assert reach.group_direction([("s2300", "Ep4", "f1", 32)], "forward", SETS)["tag"] == "Ep4"
    for bad in ([("dpo", "E", "f1", 32), ("dpo", "Ep1", "f2", 32)],  # two jobs in one round
                [("s2300", "E", "f1", 32)],  # forward draws on dpo
                [("dpo", "Ep4", "f1", 32)],  # the solver is the other model
                [("dpo", "Ep2", "f1", 32)],  # Ep2 has 64 draws
                [("dpo", "Ep5", "f1", 32)],
                [("dpo", "E", "f1", 32), ("dpo", "E", "f1", 32)]):  # fmt: skip
        with pytest.raises(reach.Halt):
            reach.group_direction(bad, "forward", SETS)
    with pytest.raises(reach.Halt):
        reach.parse_next("dpo E f1\n")


def test_refuses_before_controller_done_unless_overridden(tmp_path, monkeypatch):
    r = make(tmp_path, monkeypatch, done=False)
    with pytest.raises(SystemExit, match="REACH_REFUSED"):
        r.one_pass()
    assert r.calls == []
    r = make(tmp_path / "c", monkeypatch, done=False, setup=False)
    with pytest.raises(SystemExit, match="REACH_REFUSED"):
        r.run()
    assert not r.dir.exists()  # a refusal leaves nothing behind
    r = make(tmp_path / "b", monkeypatch, done=False, before_controller_done=True)
    r.next_lines = [("dpo", "E", "f1", 32)]
    r.one_pass()
    assert ("hold",) in r.calls


def test_first_pass_holds_and_starts_both_directions_on_their_lanes(tmp_path, monkeypatch):
    r = make(tmp_path, monkeypatch)
    r.next_lines = [("dpo", "E", "f1", 32), ("dpo", "E", "f2", 32), ("s2300", "E", "r1", 32),
                    ("s2300", "E", "r2", 32)]  # fmt: skip
    st = r.one_pass()
    assert st == {"forward": "busy", "reverse": "busy"}
    la = [c for c in r.calls if c[0] == "launch"]
    assert la[0][1:] == ("reach_f_E_dpo", [("E", "dpo", "problems/reach_E_dpo.pids", 32)], 0,
                         {"DELETE_WEIGHTS": 0})  # fmt: skip
    assert la[1][1] == "reach_r_E_s2300" and la[1][3] == 1
    assert (r.mirror / "reach_E_dpo.pids").read_text() == "f1\nf2\n"
    m = r.marker("round_forward_E")
    # 2 x 32 draws x 27,000 tokens / 920 tok/s + 0.13 h, at $10.58 per pod hour
    assert m["hours"] == pytest.approx(64 * 27_000 / 920 / 3600 + 0.13)
    assert m["cost"] == pytest.approx(m["hours"] * 10.58)
    # the next pass: both rounds running -> nothing new
    status(r, {"E/dpo": {"state": "RUNNING", "alive": True},
               "E/s2300": {"state": "RUNNING", "alive": True}})  # fmt: skip
    n = len(r.calls)
    assert r.one_pass() == {"forward": "busy", "reverse": "busy"}
    assert [c for c in r.calls[n:] if c[0] in ("launch", "analysis")] == []


def test_finished_round_is_fetched_graded_then_the_next_follows(tmp_path, monkeypatch):
    r = make(tmp_path, monkeypatch)
    r.next_lines = [("dpo", "E", "f1", 32), ("dpo", "E", "f2", 32)]
    r.one_pass()  # forward E starts; reverse: no lines -> over (empty set)
    assert r.marker("reverse_over")["reason"] == "done"
    status(r, {"E/dpo": {"state": "DONE", "complete": True}})
    r.next_lines = [("dpo", "Ep1", "f2", 32)]
    r.one_pass()
    assert ("fetch", "E/dpo") in r.calls and ("grade", "E", "dpo") in r.calls
    assert r.done("round_forward_Ep1") and (r.mirror / "reach_Ep1_dpo.pids").read_text() == "f2\n"
    # the drawing is over and no solver is needed: the direction ends, the final reading runs
    status(r, {"E/dpo": {"state": "DONE", "complete": True},
               "Ep1/dpo": {"state": "DONE", "complete": True}})  # fmt: skip
    r.next_lines = []
    assert r.one_pass() == {"forward": "over", "reverse": "over"}
    assert r.marker("forward_over")["reason"] == "done"
    assert r.marker("final")["budget_stop"] is False
    assert r.calls[-1] == ("analysis", False)


def test_budget_rule_declines_a_round_and_ends_the_direction(tmp_path, monkeypatch):
    # 35 h of pod time = $370; a round of 2 x 64 draws costs about 1.2 h = $12: $382 fits, the
    # next of 2 x 128 (2.2 h, $23) does not
    r = make(tmp_path, monkeypatch, created_h=35.0)
    r.next_lines = [("dpo", "Ep2", "f1", 64), ("dpo", "Ep2", "f2", 64)]
    r.one_pass()
    assert r.done("round_forward_Ep2")
    status(r, {"Ep2/dpo": {"state": "DONE", "complete": True}})
    r.next_lines = [("dpo", "Ep3", "f1", 128), ("dpo", "Ep3", "f2", 128)]
    r.one_pass()
    over = r.marker("forward_over")
    assert over["reason"] == "budget" and over["spent"] + over["cost"] > 390
    assert not r.done("round_forward_Ep3") and r.marker("final")["budget_stop"] is True
    log = (r.dir / "reach.log").read_text()
    assert "REACH_DECLINED_BUDGET forward Ep3 dpo: 2 problems x 128 draws" in log


def test_busy_lane_waits_and_nothing_is_appended(tmp_path, monkeypatch):
    r = make(tmp_path, monkeypatch)
    status(r, queues={"qX0": {"state": "RUNNING", "alive": True, "gpus": "0"}})
    r.next_lines = [("dpo", "E", "f1", 32), ("s2300", "E", "r1", 32)]
    st = r.one_pass()
    assert st == {"forward": "busy", "reverse": "busy"}
    assert [c[1] for c in r.calls if c[0] == "launch"] == ["reach_r_E_s2300"]
    assert "REACH_WAIT forward E dpo" in (r.dir / "reach.log").read_text()
    assert "GPU 0 busy (qX0)" in (r.dir / "reach.log").read_text()


def test_a_failed_round_halts_its_direction_with_the_resume_command(tmp_path, monkeypatch):
    r = make(tmp_path, monkeypatch)
    r.next_lines = [("dpo", "E", "f1", 32), ("s2300", "E", "r1", 32)]
    r.one_pass()
    status(r, {"E/dpo": {"state": "FAILED", "marker": "2026-12-09T18:00:00Z rc=1"},
               "E/s2300": {"state": "RUNNING", "alive": True}})  # fmt: skip
    st = r.one_pass()
    assert st == {"forward": "halted", "reverse": "busy"}
    log = (r.dir / "reach.log").read_text()
    assert "REACH_HALT forward: E/dpo is not DONE and nothing runs it" in log
    assert "bash pod/math_pod.sh start rp-test E dpo problems/reach_E_dpo.pids 32" in log
    # a job restarted by hand (a queue runs it) is waited for again
    status(r, {"E/dpo": {"state": "FAILED"}, "E/s2300": {"state": "RUNNING", "alive": True}},
           {"E_dpo": {"state": "RUNNING", "alive": True, "gpus": "0",
                      "current": "1 E dpo problems/reach_E_dpo.pids 32"}})  # fmt: skip
    assert r.one_pass()["forward"] == "busy"


def test_a_round_never_runs_twice(tmp_path, monkeypatch):
    r = make(tmp_path, monkeypatch)
    status(r, {"E/dpo": {"state": "DONE", "complete": True}})  # on the pod already
    r.next_lines = [("dpo", "E", "f1", 32)]
    with pytest.raises(reach.Halt, match="exists already"):
        r.one_pass()


def test_rate_from_the_fetched_jobs_at_the_same_concurrency(tmp_path, monkeypatch):
    r = make(tmp_path, monkeypatch, rate=None)
    for job, seqs, tok, dt in (("C/dpo", 32, 7_650_000, 8_316), ("A/dpo", 40, 27_590_000, 26_460),
                               ("XA/dpo", 32, 9_000_000, 3_600)):  # fmt: skip
        jd = r.runs / job
        (jd / "state").mkdir(parents=True)
        (jd / "logs").mkdir()
        (jd / "job.json").write_text(json.dumps({"max_num_seqs": seqs}))
        (jd / "state" / "attempts.jsonl").write_text('{"attempt": 0, "seed": 1}\n')
        (jd / "logs" / "metrics_a0.jsonl").write_text(
            json.dumps({"event": "engine_ready", "t": 1000.0}) + "\n"
            + json.dumps({"t": 1000.0 + dt, "generation_tokens": tok}) + "\n")  # fmt: skip
    assert r.rate() == pytest.approx(7_650_000 / 8_316)  # A ran at 40; XA is a continuation
    r2 = make(tmp_path / "b", monkeypatch, rate=None)
    assert r2.rate() == reach.R_DEFAULT
