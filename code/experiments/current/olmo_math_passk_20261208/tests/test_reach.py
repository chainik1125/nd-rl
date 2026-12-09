"""Tests for PREREG Amendment 4 in analyze.py and fig_passk.py: the reach sets, the stage-E
rounds and their next jobs, the guards, reading R5 and its extended-budget version."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))

import analyze as A  # noqa: E402
from test_analyze import row, write  # noqa: E402
from test_ladder_extended import ext_dir, graded_cont  # noqa: E402

M = {0: "dpo", 2300: "s2300", 100: "s0100"}
SETS = {"forward": ["f1", "f2", "f3"], "forward_curated": ["fc"], "reverse": ["r1"]}


def erows(step: int, pid: str, rnd: int, n: int | None = None, succ=(), cut_at=()) -> list[dict]:
    """A stage-E round of one problem (E, Ep1, Ep2, Ep3; Ep4 = solver)."""
    n = n if n is not None else (A.E_ROUND_DRAWS[rnd] if rnd < A.E_SOLVER else A.E_SOLVER_DRAWS)
    m = M[step]
    return [row(pid, m, f"{A.e_tag(rnd)}_{m}", (40 + rnd) * 10000 + j, j + 1 in succ,
                cut=j + 1 in cut_at) for j in range(n)]  # fmt: skip


def crows(step: int, pid: str, succ=(), job: str = "C") -> A.Draws:
    m = M[step]
    return A.Draws([row(pid, m, f"{job}_{m}", 300000 + j, j + 1 in succ) for j in range(32)])


def lines(state: dict) -> list[str]:
    return [f"{M[s]} {t} {p} {n}" for s, t, p, n in state["next"]]


def full_e() -> dict:
    """f1 stops after E (4 successes); f2 stops at 128 with 2 (Amendment 4a); f3 has 1 at 128,
    draws Ep3 and ends with 2 at 256; r1 runs to 256 with none."""
    e = {(0, "f1", 0): erows(0, "f1", 0, succ=(1, 5, 9, 20)),
         (0, "f2", 0): erows(0, "f2", 0, succ=(3,)),
         (0, "f2", 1): erows(0, "f2", 1, succ=(7,)),
         (0, "f2", 2): erows(0, "f2", 2),
         (2300, "r1", 0): erows(2300, "r1", 0)}  # fmt: skip
    for rnd in (0, 1, 2, 3):
        e[(0, "f3", rnd)] = erows(0, "f3", rnd, succ=(5,) if rnd == 2 else (7,) if rnd == 3 else ())
    for rnd in (1, 2, 3):
        e[(2300, "r1", rnd)] = erows(2300, "r1", rnd)
    return e


def ctabs() -> dict:
    return {(0, "fc"): crows(0, "fc", (2, 4, 6, 8)), (2300, "fc"): crows(2300, "fc", (1,))}


def test_e_tags_are_rounds():
    assert A.job_stage("Ep3_dpo") == ("E", 3, "dpo") and A.job_stage("E_s2300") == ("E", 0, "s2300")
    # the same problems in E and Ep1 are rounds, not parts
    A.check_parts(erows(0, "f1", 0) + erows(0, "f1", 1))


def test_reach_sets():
    spec = {"a": (4, (), (2,)), "b": (12, (5,), ()), "c": (4, (1,), (1,)), "d": (4, (), ())}
    tab = {}
    for p, (n, s0, s1) in spec.items():
        tab[(0, p)] = A.Draws(erows(0, p, 0, n, s0))
        tab[(2300, p)] = A.Draws(erows(2300, p, 0, n, s1))
    probs = {p: {"source": "s", "answer_type": "integer"} for p in "abcd"}
    res = A.reach_sets(tab, probs, ["a"])
    assert res["forward"] == ["a"] and res["reverse"] == ["b"]
    assert res["rows"][0]["curated"] and res["rows"][1]["pre_successes"] == 1


def test_rounds_next_and_solver():
    st = A.reach_state({}, SETS, ctabs())
    assert lines(st) == ["dpo E f1 32", "dpo E f2 32", "dpo E f3 32", "s2300 E r1 32"]
    e = {k: v for k, v in full_e().items() if k[2] == 0}
    st = A.reach_state(e, SETS, ctabs())
    assert lines(st) == ["dpo Ep1 f2 32", "dpo Ep1 f3 32", "s2300 Ep1 r1 32"]
    assert st["forward"]["problems"]["f1"]["stopped"]
    # Amendment 4a: after Ep2 (128 draws), Ep3 only below 2 successes; f2 (2) stops at 128
    e = {k: v for k, v in full_e().items() if k[2] <= 2}
    st = A.reach_state(e, SETS, ctabs())
    assert lines(st) == ["dpo Ep3 f3 128", "s2300 Ep3 r1 128"]
    f2 = st["forward"]["problems"]["f2"]
    assert f2["stopped"] and f2["stop128"] and len(f2["rows"]) == 128
    # drawing over: r1 ended with no success -> the pre-RL model draws 32 (solver round Ep4)
    st = A.reach_state(full_e(), SETS, ctabs())
    assert lines(st) == ["dpo Ep4 r1 32"]
    assert st["reverse"]["solver_need"] == ["r1"] and st["forward"]["solver_need"] == []
    e = full_e() | {(0, "r1", 4): erows(0, "r1", 4, succ=(1, 2, 3, 4, 5))}
    st = A.reach_state(e, SETS, ctabs())
    assert lines(st) == []
    # the curated forward problem: 4 stage-C successes, so stage D does not draw: stopped at 32
    fc = st["forward"]["problems"]["fc"]
    assert fc["curated"] and fc["stopped"] and len(fc["rows"]) == 32
    # the budget rule: nothing more; unfinished problems are cut short
    e = {k: v for k, v in full_e().items() if k[2] == 0}
    st = A.reach_state(e, SETS, ctabs(), budget_stop=True)
    assert lines(st) == [] and st["forward"]["problems"]["f2"]["cut_short"]


@pytest.mark.parametrize(("change", "msg"), [
    (lambda e: e | {(100, "f1", 0): erows(100, "f1", 0)}, "only the pre-RL and final"),
    (lambda e: e | {(0, "f1", 5): erows(0, "f1", 4)}, "Ep1-Ep3 and Ep4 only"),
    (lambda e: e | {(0, "r1", 0): erows(0, "r1", 0)}, "not in the forward sampling set"),
    (lambda e: e | {(2300, "f1", 0): erows(2300, "f1", 0)}, "not in the reverse sampling set"),
    (lambda e: e | {(0, "zz", 0): erows(0, "zz", 0)}, "not in the forward"),
    (lambda e: e | {(0, "fc", 0): erows(0, "fc", 0)}, "not in the forward"),
    (lambda e: e | {(0, "f2", 1): erows(0, "f2", 1, n=31)}, "31 draws, not 32"),
    (lambda e: {k: v for k, v in e.items() if k != (0, "f2", 1)}, "Ep2 without Ep1"),
    (lambda e: e | {(0, "f1", 1): erows(0, "f1", 1)}, "after it stopped at 32"),
    (lambda e: e | {(0, "f2", 3): erows(0, "f2", 3)}, "Ep3 draws after it stopped at 128"),
    (lambda e: e | {(2300, "f2", 4): erows(2300, "f2", 4)}, "solver draws"),
])  # fmt: skip
def test_guards(change, msg):
    with pytest.raises(ValueError, match=msg):
        A.reach_state(change(full_e()), SETS, ctabs())


def test_round_missing_a_problem_still_drawing():
    e0 = {(0, p, 0): erows(0, p, 0) for p in ("f1", "f2", "f3")}
    with pytest.raises(ValueError, match=r"round Ep1 lacks \['f1', 'f3'\]"):
        A.reach_state(e0 | {(0, "f2", 1): erows(0, "f2", 1)}, SETS)
    with pytest.raises(ValueError, match=r"round E lacks \['f3'\]"):
        A.reach_state({k: v for k, v in e0.items() if k[1] != "f3"}, SETS)
    with pytest.raises(ValueError, match="solver draws"):  # solver before drawing is over
        A.reach_state(e0 | {(2300, "f1", 4): erows(2300, "f1", 4)}, SETS)


def test_reading_r5():
    e = full_e() | {(0, "r1", 4): erows(0, "r1", 4, succ=(1, 2, 3, 4, 5))}
    e[(0, "f3", 0)] = erows(0, "f3", 0, cut_at=tuple(range(10, 30)))  # 20 of 32 cut
    st = A.reach_state(e, SETS, ctabs())
    res = A.reach_reading(st, b=200)
    fw = {r["pid"]: r for r in res["forward"]["rows"]}
    assert [fw[p]["status"] for p in ("f1", "f2", "f3", "fc")] == [
        "reached", A.REACHED_128, "reached", "reached"]  # fmt: skip
    assert (fw["f2"]["draws"], fw["f2"]["successes"], fw["f2"]["second_success"]) == (128, 2, 39)
    assert (fw["f3"]["draws"], fw["f3"]["successes"], fw["f3"]["second_success"]) == (256, 2, 135)
    assert fw["f3"]["finishing_limited"] and not fw["f1"]["finishing_limited"]
    assert res["forward"]["counts_status"]["all"] == {"reached": 3, A.REACHED_128: 1}
    rv = res["reverse"]["rows"][0]
    assert (rv["status"], rv["draws"], rv["cp_upper"]) == (A.NOT_REACHED, 256, A.cp_upper(0, 256))
    assert (rv["solver_successes"], rv["solver_draws"], rv["solver_from"]) == (5, 32, "Ep4")
    assert res["forward"]["counts_status"]["finishing-limited"] == {"reached": 1}
    # pass@k to 256 with the stopped-sampling convention (f1, fc stopped at 32, f2 at 128 with
    # 2 successes; f3 ran 256): the plug-in bias at 256 includes f2's (1 - 2/128)^256
    pk = res["forward"]["passk"]
    pts = pk["points"]
    assert list(pts) == list(A.KS_YUE) and pts[256]["value"] == 1.0
    assert pts[1]["value"] == pytest.approx((4 / 32 + 2 / 128 + 2 / 256 + 4 / 32) / 4)
    assert (pk["extrapolated"][64], pk["extrapolated"][256]) == (2, 3)
    assert pk["bias_plugin"][256] == pytest.approx((2 * (1 - 4 / 32) ** 256
                                                     + (1 - 2 / 128) ** 256) / 4)  # fmt: skip
    assert res["reverse"]["passk"]["points"][256]["value"] == 0.0
    # readers: the first two successes per reached problem, in draw order
    assert [(t["pid"], t["chunk"]) for t in res["forward"]["to_read"]][:2] == [
        ("f1", 400000), ("f1", 400004)]  # fmt: skip
    f1 = e[(0, "f1", 0)]
    marks = {0: "guess", 4: "sound", 8: "flawed", 19: "flawed"}
    labels = {(0, "f1", f1[j]["chunk"], 0): v for j, v in marks.items()}
    res = A.reach_reading(st, labels=labels, b=200)
    fw = {r["pid"]: r for r in res["forward"]["rows"]}
    assert fw["f1"]["status_after_reading"] == A.STOPPED_REJECTED
    assert fw["f2"]["status_after_reading"] == "pending"
    f2 = e[(0, "f2", 0)] + e[(0, "f2", 1)]
    labels |= {(0, "f2", f2[j]["chunk"], 0): "sound" for j in (2, 38)}
    res = A.reach_reading(st, labels=labels, b=200)
    fw = {r["pid"]: r for r in res["forward"]["rows"]}
    assert fw["f2"]["status_after_reading"] == A.REACHED_128
    assert res["reverse"]["rows"][0]["status_after_reading"] == A.NOT_REACHED


def test_cut_short_and_pending_curves():
    e = {k: v for k, v in full_e().items() if k[2] == 0}
    res = A.reach_reading(A.reach_state(e, SETS, ctabs(), budget_stop=True), b=200)
    fw = {r["pid"]: r for r in res["forward"]["rows"]}
    assert fw["f2"]["status"] == A.CUT_SHORT and fw["f2"]["cp_upper"] == A.cp_upper(1, 32)
    assert res["forward"]["passk"]["ends_at"] == 32


def test_cli_reach_extended_and_figure(tmp_path):
    sets = tmp_path / "sets"
    sets.mkdir()
    for k, v in SETS.items():
        (sets / f"{k}.pids").write_text("".join(p + "\n" for p in v))
    probs = tmp_path / "problems.jsonl"
    probs.write_text("".join(json.dumps({"pid": p, "source": "s", "answer_type": "integer"})
                             + "\n" for p in ("f1", "f2", "f3", "fc", "r1")))  # fmt: skip
    e = full_e()
    e[(0, "f2", 0)] = erows(0, "f2", 0, succ=(3,), cut_at=(4,))
    ef = write(tmp_path / "E.jsonl", [r for v in e.values() for r in v])
    cf = write(tmp_path / "C.jsonl", [r for d in ctabs().values() for r in d.rows])
    out, nxt = tmp_path / "res", tmp_path / "next.txt"
    args = ["reach", "--sets", str(sets), "--stage-e", str(ef), "--stage-c", str(cf),
            "--problems", str(probs), "--out", str(out)]  # fmt: skip
    assert A.main([*args, "--next", str(nxt)]) == 0
    assert nxt.read_text() == "dpo Ep4 r1 32\n"
    res = json.loads((out / "reach.json").read_text())
    assert res["next"] == [{"checkpoint": "dpo", "tag": "Ep4", "pid": "r1", "n": 32}]
    assert "reach.csv" in {p.name for p in out.iterdir()}
    with pytest.raises(ValueError, match="twice"):
        A.main([*args[:4], str(ef), str(ef), *args[5:]])
    # extended budget: f2's cut draw succeeds when continued
    cut = [r for v in e.values() for r in v if r["cut"]]
    ed = ext_dir(tmp_path, [graded_cont(r, True) for r in cut])
    assert A.main([*args, "--extended", str(ed)]) == 0
    res = json.loads((out / "reach.json").read_text())
    fx = {r["pid"]: r for r in res["extended"]["forward"]["rows"]}
    assert fx["f2"]["successes"] == 3 and "successes_extended" in (out / "reach.csv").read_text()
    tr = [t for t in res["extended"]["forward"]["to_read"] if t["pid"] == "f2"]
    assert [t["continuation_only"] for t in tr] == [False, True]
    # the figure with the reach panel (needs the repo's ndbench on the path)
    pytest.importorskip("ndbench")
    import fig_passk

    assert A.main(["curated", "--stage-c", str(cf), "--problems", str(probs), "--curated",
                   str(sets / "forward_curated.pids"), "--out", str(out)]) == 0  # fmt: skip
    fig_out = tmp_path / "fig" / "reach"
    assert fig_passk.main(["--curated", str(out / "curated.json"), "--stage-d",
                           str(tmp_path / "none.json"), "--ladder", str(tmp_path / "none.json"),
                           "--reach", str(out / "reach.json"),
                           "--out", str(fig_out)]) == 0  # fmt: skip
    assert fig_out.with_suffix(".png").stat().st_size > 1000
    assert "Reach test" in (fig_out.parent / "reach.caption.txt").read_text()
