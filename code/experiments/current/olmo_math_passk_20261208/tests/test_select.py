"""Tests for select_curated.py on synthetic graded files."""

from __future__ import annotations

import json
import random
import sys
from fractions import Fraction
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import analyze as A  # noqa: E402
import select_curated as S  # noqa: E402


def draws(pid: str, model: str, outcomes: list[bool], *, cuts: int = 0, premature: int = 0,
          job: str = "A", chunk0: int = 0) -> list[dict]:  # fmt: skip
    """Graded rows for one (model, problem); the first `cuts` draws are cut at the cap, the next
    `premature` stopped without a stated answer."""
    rev = "main" if model == "dpo" else "step_" + str(int(model[1:]))
    return [
        {"pid": pid, "model": model, "rev": rev, "job": f"{job}_{model}", "chunk": chunk0 + j // 4,
         "i": j % 4, "n_tok": 32768 if j < cuts else 1000,
         "finish": "length" if j < cuts else "stop", "cut": j < cuts,
         "truncated": j < cuts + premature, "final": ok, "rl": ok}
        for j, ok in enumerate(outcomes)
    ]  # fmt: skip


def tab_a(path: Path, rows: list[dict], shuffle: int | None = None) -> dict:
    return A.tally([write(path, rows, shuffle)], None, "A")


def tab_ab(tmp: Path, rows: list[dict], name: str = "ab") -> dict:
    """Stage-A and stage-B rows written to their own files, as the pod writes them."""
    fa = write(tmp / f"{name}_A.jsonl", [r for r in rows if r["job"].startswith("A")])
    fb = write(tmp / f"{name}_B.jsonl", [r for r in rows if r["job"].startswith("B")])
    return A.merge(A.tally([fa], None, "A"), A.tally([fb], None, "B"))


def k_of(n: int, c: int) -> list[bool]:
    return [True] * c + [False] * (n - c)


def write(path: Path, rows: list[dict], shuffle: int | None = None) -> Path:
    rows = list(rows)
    if shuffle is not None:
        random.Random(shuffle).shuffle(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def stage_a(spec: dict) -> list[dict]:
    """spec: pid -> (pre successes, final successes, pre cuts) out of 4."""
    rows = []
    for pid, (a, z, cut) in spec.items():
        rows += draws(pid, "dpo", k_of(4, a), cuts=cut) + draws(pid, "s2300", k_of(4, z))
    return rows


SPEC_A = {
    "p_04": (0, 4, 0),  # diff 4
    "p_13": (1, 3, 0),  # diff 2
    "p_23": (2, 3, 0),  # diff 1: not eligible
    "p_cut2": (0, 2, 2),  # diff 2, half the pre-RL draws cut
    "p_cut0": (0, 2, 0),  # diff 2, none cut: ranks before p_cut2
    "p_tie1": (1, 3, 1),
    "p_tie2": (1, 3, 1),
    "p_tie3": (1, 3, 1),
    "p_neg": (3, 0, 0),
}


def test_candidates_rule_and_tiebreaks(tmp_path):
    tab = tab_a(tmp_path / "a.jsonl", stage_a(SPEC_A))
    res = S.select_candidates(tab, list(SPEC_A))
    order = [r["pid"] for r in res["chosen"]]
    assert res["eligible"] == 7 and "p_23" not in order and "p_neg" not in order
    assert order[0] == "p_04"
    # diff-2 problems: no cuts first (p_13, p_cut0 by seeded order), then one cut, then two
    tie = S.tie_order([r["pid"] for r in res["chosen"]])
    assert set(order[1:3]) == {"p_13", "p_cut0"}
    assert order[1:3] == sorted(["p_13", "p_cut0"], key=tie.get)
    assert order[3:6] == sorted(["p_tie1", "p_tie2", "p_tie3"], key=tie.get)
    assert order[6] == "p_cut2"


def test_premature_stops_count_like_cuts_in_the_tiebreak(tmp_path):
    spec = {"none": (0, 2, 0), "cut2": (0, 2, 2)}
    rows = stage_a(spec)
    rows += draws("prem2", "dpo", k_of(4, 0), premature=2) + draws("prem2", "s2300", k_of(4, 2))
    rows += draws("prem3", "dpo", k_of(4, 0), premature=3) + draws("prem3", "s2300", k_of(4, 2))
    res = S.select_candidates(tab_a(tmp_path / "a.jsonl", rows), ["none", "cut2", "prem2", "prem3"])
    order = [r["pid"] for r in res["chosen"]]
    tie = S.tie_order(order)
    assert order[0] == "none" and order[3] == "prem3"
    assert order[1:3] == sorted(["cut2", "prem2"], key=tie.get)
    assert res["chosen"][3]["pre_trunc"] == Fraction(3, 4) and res["chosen"][3]["pre_cut"] == 0


def test_candidates_are_deterministic_and_capped(tmp_path):
    rows = stage_a(SPEC_A)
    t1 = tab_a(tmp_path / "a.jsonl", rows)
    t2 = tab_a(tmp_path / "b.jsonl", rows, shuffle=7)
    r1 = S.select_candidates(t1, list(SPEC_A), n=4)
    r2 = S.select_candidates(t2, list(reversed(SPEC_A)), n=4)
    assert [r["pid"] for r in r1["chosen"]] == [r["pid"] for r in r2["chosen"]]
    assert len(r1["chosen"]) == 4


def test_tie_order_depends_on_seed_only():
    pids = [f"x_{i:02d}" for i in range(20)]
    assert S.tie_order(pids) == S.tie_order(list(reversed(pids)))
    assert S.tie_order(pids) != S.tie_order(pids, seed=1)


def test_incomplete_draws_stop_the_step(tmp_path):
    rows = (
        stage_a({"p_1": (0, 4, 0)})
        + draws("p_2", "dpo", k_of(3, 0))
        + draws("p_2", "s2300", k_of(4, 4))
    )
    tab = tab_a(tmp_path / "a.jsonl", rows)
    with pytest.raises(SystemExit, match="p_2"):
        S.select_candidates(tab, ["p_1", "p_2"])
    res = S.select_candidates(tab, ["p_1", "p_2"], allow_incomplete=True)
    assert [r["pid"] for r in res["chosen"]] == ["p_1"] and len(res["incomplete"]) == 1


def ab_rows(spec: dict) -> list[dict]:
    """spec: pid -> (pre successes, final successes) out of 12 (stage A 4 + stage B 8)."""
    rows = []
    for pid, (a, z) in spec.items():
        pa, pz = k_of(12, a), k_of(12, z)
        rows += draws(pid, "dpo", pa[:4]) + draws(pid, "s2300", pz[:4])
        rows += draws(pid, "dpo", pa[4:], job="B", chunk0=1)
        rows += draws(pid, "s2300", pz[4:], job="B", chunk0=1)
    return rows


def test_curated_bar_and_fallback(tmp_path):
    # Amendment 1: at most 12, fallback when fewer than 8 qualify.
    # 7 problems at 5/12 (0.417 >= 0.40) and 3 at 4/12 (0.333): too few at 0.40 -> 0.30
    spec = {f"hi_{i:02d}": (2, 7) for i in range(7)} | {f"mid_{i}": (2, 6) for i in range(3)}
    spec |= {"low": (2, 5)}  # 0.25: never eligible
    tab = tab_ab(tmp_path, ab_rows(spec))
    res = S.select_curated(tab, list(spec))
    assert res["bar"] == 0.3 and "lowered" in res["note"]
    assert len(res["chosen"]) == 10 and "low" not in {r["pid"] for r in res["chosen"]}
    assert [r["pid"][:2] for r in res["chosen"]] == ["hi"] * 7 + ["mi"] * 3
    # one more at 0.40: no fallback, the 0.333 problems drop out
    spec["hi_07"] = (0, 5)
    tab = tab_ab(tmp_path, ab_rows(spec), "ab2")
    res = S.select_curated(tab, list(spec))
    assert res["bar"] == 0.4 and res["note"] == "" and len(res["chosen"]) == 8


def test_curated_takes_at_most_12_largest_first(tmp_path):
    spec = {f"p_{i:02d}": (0, 5 + i % 8) for i in range(40)}
    tab = tab_ab(tmp_path, ab_rows(spec))
    res = S.select_curated(tab, list(spec))
    diffs = [r["diff"] for r in res["chosen"]]
    assert len(diffs) == 12 and diffs == sorted(diffs, reverse=True)


def test_bar_is_inclusive_and_exact(tmp_path):
    # 4 of 10 = 0.40 exactly qualifies (a float subtraction could land just below)
    spec = {"edge": (3, 7)}
    rows = []
    for pid, (a, z) in spec.items():
        rows += draws(pid, "dpo", k_of(10, a)) + draws(pid, "s2300", k_of(10, z))
    tab = tab_a(tmp_path / "e.jsonl", rows)
    res = S.select_curated(tab, ["edge"], draws=10, min_count=1)
    assert [r["diff"] for r in res["chosen"]] == [Fraction(2, 5)]


def test_cli_end_to_end(tmp_path):
    probs = tmp_path / "problems.jsonl"
    probs.write_text("".join(
        json.dumps({"pid": p, "source": "s", "problem": "?", "answer": "1",
                    "answer_type": "integer", "notes": ""}) + "\n" for p in SPEC_A
    ))  # fmt: skip
    a = write(tmp_path / "A.jsonl", stage_a(SPEC_A))
    out = tmp_path / "sel"
    assert S.main(["--step", "candidates", "--stage-a", str(a), "--problems", str(probs),
                   "--out", str(out)]) == 0  # fmt: skip
    cand = A.read_pids(out / "candidates.pids")
    assert len(cand) == 7 and (out / "candidates.csv").exists()
    brows = []
    for pid in cand:
        brows += draws(pid, "dpo", k_of(8, 0), job="B", chunk0=1)
        brows += draws(pid, "s2300", k_of(8, 8), job="B", chunk0=1)
    b = write(tmp_path / "B.jsonl", brows)
    assert S.main(["--step", "curated", "--stage-a", str(a), "--stage-b", str(b),
                   "--problems", str(probs), "--out", str(out)]) == 0  # fmt: skip
    meta = json.loads((out / "curated.json").read_text())
    assert meta["n_chosen"] == len(A.read_pids(out / "curated.pids")) > 0
    assert meta["inputs"]["stage_b"][0]["sha256"]
    # a stage-B file passed as stage A (or the reverse) is refused
    with pytest.raises(ValueError, match="stage B, passed as stage A"):
        S.main(["--step", "candidates", "--stage-a", str(b), "--problems", str(probs),
                "--out", str(out)])  # fmt: skip
    with pytest.raises(ValueError, match="stage A, passed as stage B"):
        S.main(["--step", "curated", "--stage-a", str(a), "--stage-b", str(a),
                "--problems", str(probs), "--out", str(out)])  # fmt: skip
