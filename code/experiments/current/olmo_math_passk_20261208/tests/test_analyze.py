"""Tests for analyze.py (estimator, bootstrap, stage guards, the analyses) and fig_passk.py.

Amendment 1: stage C has 32 draws per problem and checkpoint, stage D runs to 256 fresh draws.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import analyze as A  # noqa: E402

# ------------------------------------------------------------------------------------- estimator


def brute_pass_at_k(n: int, c: int, k: int) -> float:
    """Share of the k-subsets of n draws (c of them successes) that hold a success."""
    draws = [True] * c + [False] * (n - c)
    subsets = list(itertools.combinations(range(n), k))
    return sum(any(draws[i] for i in s) for s in subsets) / len(subsets)


@pytest.mark.parametrize("n", range(1, 9))
def test_pass_at_k_matches_brute_force(n):
    for c in range(n + 1):
        for k in range(1, n + 1):
            assert A.pass_at_k(n, c, k) == pytest.approx(brute_pass_at_k(n, c, k), abs=1e-12)


def test_pass_at_k_edges():
    assert A.pass_at_k(16, 4, 1) == 0.25
    assert A.pass_at_k(16, 1, 16) == 1.0
    assert A.pass_at_k(16, 0, 16) == 0.0
    assert A.pass_at_k(128, 2, 16) == pytest.approx(1 - (112 * 111) / (128 * 127))
    for bad in ((4, 1, 5), (4, 1, 0), (4, 5, 1), (4, -1, 1)):
        with pytest.raises(ValueError):
            A.pass_at_k(*bad)


def test_bootstrap_is_deterministic():
    x = np.random.default_rng(0).random(30)
    i1, i2 = A.boot_index(30), A.boot_index(30)
    assert np.array_equal(i1, i2) and i1.shape == (A.B, 30)
    assert not np.array_equal(i1, A.boot_index(30, seed=A.SEED + 1))
    assert A.mean_ci(x, i1) == A.mean_ci(x, i2)
    c = A.mean_ci([0.5] * 12, A.boot_index(12))
    assert c["value"] == c["lo"] == c["hi"] == 0.5
    m = A.mean_ci(x, i1)
    assert m["lo"] < m["value"] < m["hi"]


def test_clopper_pearson():
    for n in (128, 256):
        assert A.cp_upper(0, n) == pytest.approx(1 - 0.025 ** (1 / n), rel=1e-12)
        p1 = A.cp_upper(1, n)
        assert (1 - p1) ** n + n * p1 * (1 - p1) ** (n - 1) == pytest.approx(0.025, rel=1e-9)
    assert A.cp_upper(0, 256) == pytest.approx(0.014306, abs=1e-6)
    assert A.cp_upper(1, 256) == pytest.approx(0.021571, abs=1e-6)
    assert A.cp_upper(128, 128) == 1.0
    lo, hi = A.cp_interval(4, 32)  # a textbook value
    assert lo == pytest.approx(0.03513, abs=1e-5) and hi == pytest.approx(0.28995, abs=1e-5)
    assert A.cp_interval(0, 256)[0] == 0.0


# ------------------------------------------------------------------------------- rows and guards


def row(pid, model, job, chunk, ok, **kw):
    """One graded row as grade_math.py writes it."""
    trunc = kw.pop("trunc", False)
    cut = kw.pop("cut", False)
    end = "cut" if cut else ("premature" if trunc else "answered")
    r = {"pid": pid, "model": model, "rev": "main", "job": job, "chunk": chunk, "i": 0,
         "n_tok": 32768 if cut else 2000, "finish": "length" if cut else "stop", "cut": cut,
         "truncated": cut or trunc, "ending": end, "final": ok, "rl": ok,
         "final_ans": None if (cut or trunc) else "1", "final_err": None}  # fmt: skip
    r.update(kw)
    return r


def write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_job_stage_names():
    assert A.job_stage("A_dpo") == ("A", 0, "dpo")
    assert A.job_stage("Bp1_s2300") == ("B", 0, "s2300")
    assert A.job_stage("D7p2_dpo") == ("D", 7, "dpo") and A.job_part("D7p2_dpo") == 2
    assert A.job_stage("E_s0100")[0] == "E" and A.job_stage("F_dpo")[0] == "F"
    for bad in ("T1_dpo", "C", "X_dpo", "A-dpo", "Ap0_dpo", "D_dpo"):
        with pytest.raises(ValueError):
            A.job_stage(bad)


def test_stage_guards(tmp_path):
    a = write(tmp_path / "a.jsonl", [row("p", "dpo", "A_dpo", 10000 + j, False) for j in range(4)])
    assert A.tally([a], None, "A")[(0, "p")].n == 4
    with pytest.raises(ValueError, match="stage A, passed as stage C"):  # the auditor's case
        A.tally([a], None, "C")
    wrong = write(tmp_path / "w.jsonl", [row("p", "dpo", "C_s2300", 30000, False)])
    with pytest.raises(ValueError, match="names s2300"):
        A.tally([wrong], None, "C")
    smoke = write(tmp_path / "t.jsonl", [row("p", "dpo", "T3_dpo", 0, False)])
    with pytest.raises(ValueError, match="smoke test"):
        A.tally([smoke], None, "T")
    with pytest.raises(ValueError, match="twice"):
        A.tally([a, a], None, "A")
    broken = tmp_path / "b.jsonl"
    broken.write_text(a.read_text() + '{"pid": "p", "mod')
    with pytest.raises(ValueError, match="unparsable"):
        A.tally([broken], None, "A")


def test_rounds_in_parts(tmp_path):
    """A round split over two GPUs: disjoint pids in p1 and p2; a missing part is refused."""

    def part(job, pids, chunk0):
        return [row(p, "dpo", job, chunk0 + j, False) for p in pids for j in range(2)]

    p1 = write(tmp_path / "p1.jsonl", part("D2p1_dpo", ["a", "b"], 121000))
    p2 = write(tmp_path / "p2.jsonl", part("D2p2_dpo", ["c"], 122000))
    tab = A.tally([p1, p2], None, "D")
    assert {p for (_, p) in tab} == {"a", "b", "c"}
    with pytest.raises(ValueError, match="a part is missing"):
        A.tally([p2], None, "D")
    with pytest.raises(ValueError, match="a part is missing"):
        A.tally([p1], None, "D")
    both = write(tmp_path / "both.jsonl", part("D2p2_dpo", ["b"], 122100))
    with pytest.raises(ValueError, match="problem b in parts"):
        A.tally([p1, p2, both], None, "D")
    # an unsplit job beside parts: allowed when no problem is in both (a round extended by hand)
    whole = write(tmp_path / "whole.jsonl", part("D2_dpo", ["d"], 120000))
    assert {p for (_, p) in A.tally([p1, p2, whole], None, "D")} == {"a", "b", "c", "d"}
    assert {p for (_, p) in A.tally([p1, whole], None, "D")} == {"a", "b", "d"}
    with pytest.raises(ValueError, match="a part is missing"):
        A.tally([p2, whole], None, "D")
    clash = write(tmp_path / "clash.jsonl", part("D2_dpo", ["a"], 120100))
    with pytest.raises(ValueError, match="problem a in parts"):
        A.tally([p1, p2, clash], None, "D")
    # parts of different rounds are separate
    p3 = write(tmp_path / "p3.jsonl", part("D3_dpo", ["a"], 130000))
    assert A.tally([p1, p2, p3], None, "D")[(0, "a")].n == 4


def test_stage_d_order_follows_rounds(tmp_path):
    rows = [row("p", "dpo", "D2_dpo", 120000 + j, j == 0) for j in range(2)]
    rows += [row("p", "dpo", "D1_dpo", 110000 + j, False) for j in range(2)]
    d = A.tally([write(tmp_path / "d.jsonl", rows)], None, "D")[(0, "p")]
    assert [r["job"] for r in d.rows] == ["D1_dpo", "D1_dpo", "D2_dpo", "D2_dpo"]


def test_endings_summary_and_error_warning():
    d = A.Draws([row("p", "dpo", "A_dpo", 0, False, cut=True),
                 row("p", "dpo", "A_dpo", 1, False, trunc=True),
                 row("p", "dpo", "A_dpo", 2, True),
                 row("p", "dpo", "A_dpo", 3, False, final_err="timeout 10s")])  # fmt: skip
    s = A.summarize([d])
    assert (s["cut_share"], s["premature_share"], s["answered_share"]) == (0.25, 0.25, 0.5)
    assert s["truncated_share"] == 0.5 and s["errors"]["timeout"] == 1
    assert s["grader_failure_rate"] == 0.25
    other = A.summarize([A.Draws([row("p", "s2300", "A_s2300", j, True) for j in range(4)])])
    assert A.error_warnings({"pre": s, "final": other}, "pre")
    assert not A.error_warnings({"pre": other, "final": other}, "pre")
    # rows of older graders: truncated falls back to cut / no stated answer
    assert A.is_truncated({"cut": False, "final_ans": None})
    assert not A.is_truncated({"cut": False})


# --------------------------------------------------------------------------- synthetic draw tables


def draws(n: int, succ_at=frozenset(), *, trunc_at=frozenset(), cut_at=frozenset(),
          job: str = "C_dpo", model: str = "dpo", chunk0: int = 30000) -> A.Draws:  # fmt: skip
    """n ordered draws; 1-based positions in succ_at succeed, in trunc_at stop early."""
    return A.Draws([row("x", model, job, chunk0 + j - 1, j in succ_at, cut=j in cut_at,
                        trunc=j in trunc_at) for j in range(1, n + 1)])  # fmt: skip


def first(n: int, c: int, **kw) -> A.Draws:
    return draws(n, set(range(1, c + 1)), **kw)


PROBS = {f"p{i}": {"source": "s1" if i < 3 else "s2", "answer_type": "integer" if i % 2 else
                   "expression"} for i in range(6)}  # fmt: skip


def bench_tab(n_pre: int = 4, n_fin: int = 4) -> dict:
    tab = {}
    for i, p in enumerate(PROBS):
        tab[(A.PRE, p)] = first(n_pre, 0, cut_at={1} if i == 0 else set())
        tab[(A.FINAL, p)] = first(n_fin, 2, model="s2300")
    return tab


def test_benchmark_stage_a_and_r1():
    res = A.benchmark(bench_tab(), PROBS, b=500)
    g = res["groups"]["all"]
    assert g["final_pass@1_pre"]["value"] == 0.0
    assert g["final_pass@1_final"]["value"] == 0.5
    assert g["final_pass@4_final"]["value"] == 1.0
    assert g["models"]["pre"]["cut_share"] == pytest.approx(1 / 24)
    assert set(res["groups"]) == {"all", "s1", "s2"}
    assert res["R1"]["reading"] == "RL improves this set"
    assert A.benchmark(bench_tab(), PROBS, b=500) == res  # seeded


def test_benchmark_requires_exactly_4_and_every_problem():
    with pytest.raises(ValueError, match="exactly 4"):
        A.benchmark(bench_tab(n_fin=12), PROBS)
    with pytest.raises(ValueError, match="exactly 4"):
        A.benchmark(bench_tab(n_pre=3), PROBS)
    tab = bench_tab()
    del tab[(A.FINAL, "p3")]
    with pytest.raises(ValueError, match="lack draws of one model"):
        A.benchmark(tab, PROBS)
    res = A.benchmark(tab, PROBS, allow_missing=True, b=200)
    assert res["missing"] == ["p3"] and res["n_problems"] == 5
    # the stage A + B line: unequal draw counts go through the per-problem estimator
    tab = bench_tab()
    tab[(A.FINAL, "p0")] = first(12, 1, model="s2300")
    sec = A.benchmark(tab, PROBS, exact=None, b=200)["groups"]["all"]
    assert sec["final_pass@4_final"]["value"] == pytest.approx((1 / 3 + 5 * 1.0) / 6)


def curve_tab(pre_c: list[int], fin_c: list[int], n: int = 32, trunc_pre: int = 0) -> dict:
    tab = {}
    for p, a, z in zip(PROBS, pre_c, fin_c, strict=True):
        for s in A.CHECKPOINTS:
            c = a if s == A.PRE else z
            model = "dpo" if s == A.PRE else f"s{s:04d}"
            tr = set(range(n - trunc_pre + 1, n + 1)) if s == A.PRE else set()
            tab[(s, p)] = first(n, c, model=model, trunc_at=tr)
    return tab


def test_curve_is_descriptive_with_equal_k_gains_to_32():
    res = A.curve(curve_tab([1] * 6, [32] * 6), list(PROBS), PROBS, ks=A.KS, n_draws=32, b=500)
    assert res["ks"] == [1, 2, 4, 8, 16, 32]
    v = res["variants"]["final/all"]
    pre = v["by_step"][A.PRE]
    assert pre["pass@1"]["value"] == pytest.approx(1 / 32)
    assert pre["pass@32"]["value"] == 1.0
    assert pre["gap"]["value"] == pytest.approx(31 / 32)  # pass@32 - pass@1
    assert v["diff_by_k"][1]["value"] == pytest.approx(31 / 32)
    assert v["diff_by_k"][32]["value"] == 0.0
    assert "R2" not in v and "reading" not in res
    assert res["variants"]["final/integer"]["n"] == 3


def test_curve_requires_exactly_32_draws():
    for n_bad in (16, 31, 33):
        tab = curve_tab([1] * 6, [32] * 6)
        tab[(500, "p3")] = first(n_bad, 3, model="s0500")
        with pytest.raises(ValueError, match="exactly 32"):
            A.curve(tab, list(PROBS), PROBS, ks=A.KS, n_draws=32)


def test_finishing_limited_split():
    tab = curve_tab([1] * 6, [32] * 6, trunc_pre=16)
    tab[(A.PRE, "p0")] = first(32, 1, trunc_at=set(range(18, 33)))  # 15 of 32: not limited
    res = A.curve(tab, list(PROBS), PROBS, ks=A.KS, n_draws=32, b=200)
    assert res["variants"]["final/finishing-limited"]["n"] == 5
    assert res["variants"]["final/not-finishing-limited"]["pids"] == ["p0"]


def test_unselected_reading():
    assert A.unselected_reading({"gap_change": {"lo": -0.3, "hi": -0.1}}) == "narrows"
    assert A.unselected_reading({"gap_change": {"lo": 0.1, "hi": 0.3}}) == "widens"
    assert A.unselected_reading({"gap_change": {"lo": -0.1, "hi": 0.3}}) == "no detectable change"
    assert A.unselected_reading({}) == "incomplete"


# ------------------------------------------------------------------------- stage-D bookkeeping


def c32(succ=frozenset(), trunc=frozenset()) -> A.Draws:
    return draws(32, set(succ), trunc_at=set(trunc))


def dd(n: int, succ=frozenset()) -> A.Draws:
    """Stage-D draws, rounds of 32 with chunk ids continuing as the pod writes them."""
    rows = []
    for j in range(1, n + 1):
        rnd = (j - 1) // 32 + 1
        rows.append(row("x", "dpo", f"D{rnd}_dpo", (10 + rnd) * 100000 + j, j in succ))
    return A.Draws(rows)


def lab(pid: str, d: A.Draws, positions: dict[int, str], c: A.Draws | None = None) -> dict:
    """Labels for successes at 1-based fresh-draw positions (C then D)."""
    fresh = (c.rows if c else []) + d.rows
    return {(pid, int(fresh[j - 1]["chunk"]), 0): v for j, v in positions.items()}


def test_d_bounds():
    assert A.D_BOUNDS == (32, 64, 96, 128, 160, 192, 224) and A.FRESH_MAX == 256


def test_d_problem_stopping_and_reading():
    st = A.d_problem("x", c32(), dd(0), None)
    assert (st["next_draws"], st["status"]) == (32, "pending")
    # four primary successes: stop drawing, read the first two
    st = A.d_problem("x", c32(), dd(32, {1, 2, 3, 4}), None)
    assert st["next_draws"] == 0 and len(st["to_read"]) == 2 and st["provisional"] == "reached"
    # three successes after two rounds: keep drawing until 4
    st = A.d_problem("x", c32({3}), dd(64, {5, 40}), None)
    assert st["next_draws"] == 32 and st["successes"] == 3
    # every round is 32 (D1 ... D7); a partial round is completed; the cap is 256
    assert A.d_problem("x", c32(), dd(192), None)["next_draws"] == 32
    assert A.d_problem("x", c32(), dd(20), None)["next_draws"] == 12
    st = A.d_problem("x", c32(), dd(224, {50}), None)
    assert (st["next_draws"], st["status"], st["fresh_draws"]) == (0, "not reached in 256", 256)
    st = A.d_problem("x", c32(), dd(250), None)
    assert st["d_draws"] == 224 and st["warnings"]


def test_entry_below_4_stage_c_successes():
    # 3 of 32 in stage C: enters stage D at once
    st = A.d_problem("x", c32({2, 5, 9}), dd(0), None)
    assert st["entered_d"] and st["next_draws"] == 32
    # 4 of 32: no draws until the readers reject some
    c = c32({2, 5, 9, 12})
    st = A.d_problem("x", c, dd(0), None)
    assert not st["entered_d"] and st["next_draws"] == 0 and len(st["to_read"]) == 2
    labels = lab("x", dd(0), {2: "sound", 5: "guess", 9: "sound"}, c)
    st = A.d_problem("x", c, dd(0), labels)
    assert st["status"] == "reached" and st["second_sound"] == 9
    # reached, but only 3 unrejected successes: keeps drawing to 4 (for the pass@k curve)
    assert st["next_draws"] == 32 and not st["drawing_done"]
    st = A.d_problem("x", c, dd(32, {3}), labels)
    assert st["drawing_done"] and st["status"] == "reached"
    # under the budget rule it stays reached; the curve ends at its 64 draws
    st = A.d_problem("x", c, dd(0), labels, budget_stop=True)
    assert st["status"] == "reached" and st["next_draws"] == 0 and not st["drawing_done"]
    labels = lab("x", dd(0), {2: "flawed", 5: "guess", 9: "sound"}, c)
    st = A.d_problem("x", c, dd(0), labels)
    assert st["next_draws"] == 32 and [s["chunk"] for s in st["to_read"]] == [30011]


def test_rejections_reopen_drawing_and_classification_needs_256():
    c = c32()
    d = dd(32, {1, 2, 3, 4})
    # readers reject 3 of 4: fewer than 4 left, fewer than 2 sound -> another round
    labels = lab("x", d, {33: "sound", 34: "flawed", 35: "guess", 36: "flawed"}, c)
    st = A.d_problem("x", c, d, labels)
    assert st["next_draws"] == 32 and st["status"] == "pending"
    # 256 draws, 3 successes: 1 sound, 1 guess, 1 unread -> read it before classifying
    d = dd(224, {1, 2, 3})
    labels = lab("x", d, {33: "sound", 34: "guess"}, c)
    st = A.d_problem("x", c, d, labels)
    assert st["status"] == "pending" and len(st["to_read"]) == 1
    labels |= lab("x", d, {35: "flawed"}, c)
    assert A.d_problem("x", c, d, labels)["status"] == "not reached in 256"
    labels |= lab("x", d, {35: "sound"}, c)
    assert A.d_problem("x", c, d, labels)["status"] == "reached"


def test_budget_stop_cuts_short():
    st = A.d_problem("x", c32(), dd(64, {5}), None, budget_stop=True)
    assert (st["status"], st["provisional"], st["next_draws"]) == (
        "cut short by the budget", "cut short by the budget", 0)  # fmt: skip
    assert st["fresh_draws"] == 96 and st["cp_upper"] == pytest.approx(A.cp_upper(0, 96))
    # a problem that is done is not affected
    st = A.d_problem("x", c32(), dd(32, {1, 2, 3, 4}), None, budget_stop=True)
    assert st["provisional"] == "reached"


def r3_rows(statuses: list[str], fin_lim: list[bool]) -> list[dict]:
    return [{"pid": f"q{i}", "status": s, "provisional": s, "finishing_limited": f,
             "second_sound": 40 if s == "reached" else None,
             "second_success": 40 if s == "reached" else None, "fresh_draws": 96, "sound": 0,
             "cp_upper": 0.03}
            for i, (s, f) in enumerate(zip(statuses, fin_lim, strict=True))]  # fmt: skip


def r3_ctab(n: int, final_c: int = 16) -> dict:
    return {(A.FINAL, f"q{i}"): first(32, final_c, model="s2300") for i in range(n)}


@pytest.mark.parametrize(("n_u", "verdict"), [
    (1, "no reach found at 256 draws, as Yue et al. report for maths"),
    (2, "mixed"),
    (3, "reach on a substantial share"),
])  # fmt: skip
def test_r3_verdict_thresholds(n_u, verdict):
    st = ["not reached in 256"] * n_u + ["reached"] * (10 - n_u)
    lim = [True] * 10
    lim[0] = False
    res = A.r3(r3_rows(st, lim), r3_ctab(10), 284, sound=True, b=200)
    assert res["verdict"] == verdict and res["Nc"] == 10 and res["U"] == n_u
    assert res["U_share_of_screened"] == pytest.approx(n_u / 284)
    assert res["U_not_finishing_limited"] == 1 and res["U_finishing_limited"] == n_u - 1


def test_r3_counts_only_pending_nc_and_cut_short():
    res = A.r3(r3_rows(["reached"] * 7, [False] * 7), r3_ctab(7), 284, sound=True, b=200)
    assert res["verdict"] == "too few problems for a verdict (counts only)"
    st = ["reached"] * 9 + ["pending"]
    res = A.r3(r3_rows(st, [False] * 10), r3_ctab(10), 284, sound=True, b=200)
    assert res["verdict"].startswith("incomplete")
    # the final model must succeed in at least 8 of 32 for a problem to count in Nc
    tab = r3_ctab(12) | {(A.FINAL, "q11"): first(32, 7, model="s2300")}
    st = ["not reached in 256"] + ["reached"] * 10 + ["not reached in 256"]
    res = A.r3(r3_rows(st, [False] * 12), tab, 284, sound=True, b=200)
    assert (res["Nc"], res["U"]) == (11, 1)
    # cut short by the budget: counted apart, not in U; the ratio uses decided problems
    st = ["not reached in 256"] + ["cut short by the budget"] * 2 + ["reached"] * 7
    res = A.r3(r3_rows(st, [False] * 10), r3_ctab(10), 284, sound=True, b=200)
    assert res["U"] == 1 and len(res["cut_short"]) == 2 and res["verdict"] == "mixed"
    assert res["U_share_of_Nc"] == pytest.approx(1 / 8)
    assert res["U_share_if_cut_short_unreached"] == pytest.approx(3 / 10)
    st = ["cut short by the budget"] * 3 + ["reached"] * 7
    res = A.r3(r3_rows(st, [False] * 10), r3_ctab(10), 284, sound=True, b=200)
    assert res["verdict"] == "too few problems for a verdict (counts only)"


def test_stage_d_end_to_end_yue_and_rates():
    probs = {p: {"source": "s", "answer_type": "integer"} for p in ("u", "v", "w")}
    c_tab = {(A.PRE, "u"): c32({1, 2, 3, 4}), (A.PRE, "v"): c32(trunc=range(1, 17)),
             (A.PRE, "w"): c32({7})}  # fmt: skip
    for p in probs:
        c_tab[(A.FINAL, p)] = first(32, 20, model="s2300")
    d_tab = {(A.PRE, "v"): dd(224), (A.PRE, "w"): dd(32, {1, 2, 3})}
    res = A.stage_d(c_tab, d_tab, list(probs), probs, b=200)
    rows = {r["pid"]: r for r in res["rows"]}
    assert rows["v"]["status"] == "not reached in 256" and rows["v"]["finishing_limited"]
    assert rows["w"]["next_draws"] == 0 and rows["w"]["provisional"] == "reached"
    assert res["next"] == {} and len(res["to_read"]) == 4  # 2 for u, 2 for w
    assert res["R3"]["counts"]["finishing-limited"] == {"not reached in 256": 1, "n": 1}
    prov = res["R3_provisional"]["counts"]["all"]
    assert prov["pre-RL solves within 32"] == 1 and prov["pre-RL solves within 256"] == 1
    assert res["cp_upper"]["0 successes"] == pytest.approx(A.cp_upper(0, 256))
    assert res["R4"]["truncated_share_not_reached"] == pytest.approx(16 / 256)
    assert A.stage_d_next(c_tab, {}, list(probs)) == {"v": 32, "w": 32}
    # the pre-RL curve to 256: u (4 of 32) and w (4 of 64) stopped -> solved beyond their n
    y = res["yue_pre"]
    assert list(y["points"]) == list(A.KS_YUE)
    assert y["points"][256]["value"] == pytest.approx(2 / 3)
    assert y["extrapolated"][64] == 1 and y["extrapolated"][128] == 2
    assert y["bias_plugin"][64] == pytest.approx((1 - 4 / 32) ** 64 / 3)
    assert y["points"][1]["value"] == pytest.approx((4 / 32 + 0 + 4 / 64) / 3)
    # per-problem solve rates, sorted by the pre-RL rate
    sr = res["solve_rates"]
    assert [x["pid"] for x in sr] == ["v", "w", "u"]
    assert (sr[1]["pre_successes"], sr[1]["pre_draws"], sr[1]["final_rate"]) == (4, 64, 20 / 32)
    assert sr[0]["pre_lo"] == 0.0 and sr[0]["pre_hi"] == pytest.approx(A.cp_upper(0, 256))


def test_yue_curve_ends_where_a_problem_is_still_drawing():
    probs = {p: {"source": "s", "answer_type": "integer"} for p in ("u", "v")}
    c_tab = {(A.PRE, "u"): c32({1, 2, 3, 4}), (A.PRE, "v"): c32()}
    res = A.stage_d(c_tab, {(A.PRE, "v"): dd(32)}, list(probs), probs, b=200)
    assert max(res["yue_pre"]["points"]) == 64 and res["yue_pre"]["ends_at"] == 64


def test_read_labels(tmp_path):
    f = tmp_path / "l.csv"
    f.write_text("pid,chunk,i,label,model\nu,30000,0,sound,dpo\nu,30000,0,guess,s2300\n"
                 "u,30001,0,Flawed,dpo\n")  # fmt: skip
    assert A.read_labels(f) == {("u", 30000, 0): "sound", ("u", 30001, 0): "flawed"}
    f.write_text("pid,chunk,i,label\nu,1,0,maybe\n")
    with pytest.raises(ValueError, match="unknown label"):
        A.read_labels(f)
    f.write_text("pid,chunk,i,label\nu,1,0,sound\nu,1,0,guess\n")
    with pytest.raises(ValueError, match="two labels"):
        A.read_labels(f)


# --------------------------------------------------------------------------------- files and CLI


def stage_rows(stage: str, pids, ckpts, n: int, rate) -> list[dict]:
    rng = np.random.default_rng(1)
    code = {"C": 3, "E": 5, "F": 6}[stage]
    out = []
    for s in ckpts:
        model = "dpo" if s == 0 else f"s{s:04d}"
        for p in pids:
            for j in range(n):
                out.append(row(p, model, f"{stage}_{model}", code * 10000 + j,
                               bool(rng.random() < rate(s))))  # fmt: skip
    return out


def test_cli_and_figure(tmp_path):
    probs = tmp_path / "problems.jsonl"
    probs.write_text("".join(json.dumps({"pid": p, **v}) + "\n" for p, v in PROBS.items()))
    rate = lambda s: 0.05 + 0.8 * s / 2300  # noqa: E731
    c = write(tmp_path / "C.jsonl", stage_rows("C", PROBS, A.CHECKPOINTS, 32, rate))
    cur = tmp_path / "curated.pids"
    cur.write_text("".join(p + "\n" for p in PROBS))
    out = tmp_path / "res"
    args = ["--problems", str(probs), "--curated", str(cur), "--out", str(out)]
    assert A.main(["curated", "--stage-c", str(c), *args]) == 0
    res = json.loads((out / "curated.json").read_text())
    assert list(res["variants"]["final/all"]["by_step"]) == [str(s) for s in A.CHECKPOINTS]
    assert "R2_note" in res and res["ks"][-1] == 32
    with pytest.raises(ValueError, match="twice"):
        A.main(["curated", "--stage-c", str(c), str(c), *args])
    a = write(tmp_path / "A.jsonl", [row(p, "dpo", "A_dpo", 10000, False) for p in PROBS])
    with pytest.raises(ValueError, match="passed as stage C"):
        A.main(["curated", "--stage-c", str(a), *args])
    nxt = tmp_path / "next.pids"
    assert A.main(["stage-d", "--stage-c", str(c), "--next", str(nxt), *args]) == 0
    for ln in nxt.read_text().split():
        pid, n = ln.split(":")
        assert pid in PROBS and int(n) == 32
    assert A.main(["stage-d", "--stage-c", str(c), "--budget-stop", "--next", str(nxt),
                   "--out", str(tmp_path / "res_b"), *args[:4]]) == 0  # fmt: skip
    assert nxt.read_text() == ""
    with pytest.raises(ValueError, match="passed as stage D"):
        A.main(["stage-d", "--stage-c", str(c), "--stage-d", str(c), *args])
    # stage E: 8 draws per checkpoint on the unselected sample
    e = write(tmp_path / "E.jsonl", stage_rows("E", PROBS, A.CHECKPOINTS, 8, rate))
    assert A.main(["unselected", "--stage-e", str(e), "--unselected", str(cur), *args]) == 0
    res_e = json.loads((out / "unselected.json").read_text())
    assert res_e["ks"] == [1, 2, 4, 8] and res_e["reading"] in (
        "narrows", "widens", "no detectable change")  # fmt: skip
    # stage F: pre-RL and final only, 16 draws, beside stage C
    f = write(tmp_path / "F.jsonl", stage_rows("F", PROBS, (0, 2300), 16, rate))
    assert A.main(["eval-settings", "--stage-f", str(f), "--stage-c", str(c), *args]) == 0
    res_f = json.loads((out / "eval_settings.json").read_text())
    assert set(res_f) == {"T0.6", "T1.0"} and res_f["T0.6"]["steps"] == [0, 2300]
    import fig_passk

    for name, extra in (("two", ["--stage-d", str(tmp_path / "none.json")]),
                        ("four", ["--stage-d", str(out / "stage_d.json")])):  # fmt: skip
        fig_out = tmp_path / "fig" / name
        assert fig_passk.main(["--curated", str(out / "curated.json"), "--out", str(fig_out),
                               *extra]) == 0  # fmt: skip
        for ext in (".pdf", ".svg", ".png"):
            assert fig_out.with_suffix(ext).stat().st_size > 1000
        assert "counts as solved" in (fig_out.parent / f"{name}.caption.txt").read_text()
