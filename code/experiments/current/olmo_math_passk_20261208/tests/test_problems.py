"""Tests for the problem file (build_problems.py) and its fit with the colleague's sampler."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import build_problems as BP  # noqa: E402

PFILE = HERE / "problems" / "problems.jsonl"
PIDS = HERE / "problems" / "all.pids"
SAMPLER = Path("/scratch/cowifornia/nd-rl/olmo_elicit/ext/nd-takehome/olmo32/sample.py")
HAVE_DATA = BP.BENCH.exists() and BP.OVERLAP.exists()


@pytest.fixture(scope="module")
def rows():
    with PFILE.open(encoding="utf-8") as f:
        return [json.loads(ln) for ln in f]


def test_schema_and_counts(rows):
    assert len(rows) == 284
    need = {"pid", "source", "origin", "problem", "answer", "answer_type", "notes"}
    assert all(need <= set(r) for r in rows)
    pids = [r["pid"] for r in rows]
    assert len(set(pids)) == len(pids)
    assert Counter(r["source"] for r in rows) == {
        "hmmt_feb_2025": 30, "hmmt_nov_2025": 30, "hmmt_feb_2026": 33, "beyondaime": 98,
        "smallmath_L5": 93,
    }  # fmt: skip
    assert Counter(r["answer_type"] for r in rows) == {"integer": 242, "expression": 42}
    for r in rows:
        assert isinstance(r["answer"], str) and r["answer"] == r["answer"].strip()
        is_int = re.fullmatch(r"-?\d+", r["answer"]) is not None
        assert (r["answer_type"] == "integer") == is_int, r["pid"]
        assert r["problem"].strip()


def test_exclusions(rows):
    pids = {r["pid"] for r in rows}
    assert not {"beyondaime_030", "beyondaime_080"} & pids  # flagged in the RL-overlap scan
    hmmt26 = {"smallmath_L5_00037", "smallmath_L5_00039", "smallmath_L5_00048",
              "smallmath_L5_00056", "smallmath_L5_00057", "smallmath_L5_00165",
              "smallmath_L5_00179"}  # fmt: skip
    assert not hmmt26 & pids
    # (Washington's "WAIME 2026" is a different competition and stays)
    banned = re.compile(r"HMMT February 2026|Harvard-MIT .*February 2026|\bAIME 2026")
    assert not any(banned.search(r["origin"]) for r in rows if r["source"] == "smallmath_L5")


def test_no_duplicate_texts(rows):
    norm = [BP.norm_text(r["problem"]) for r in rows]
    assert len(set(norm)) == len(norm)


def test_pid_file_matches_problem_order(rows):
    assert PIDS.read_text().split() == [r["pid"] for r in rows]


def test_unselected_sample_is_stratified_and_seeded(rows):
    """Stage E: 40 problems, sources in proportion (largest remainders), seed 20261208."""
    pids = (HERE / "problems" / "unselected40.pids").read_text().split()
    assert pids == BP.unselected_sample(rows) and len(set(pids)) == 40
    src = {r["pid"]: r["source"] for r in rows}
    assert Counter(src[p] for p in pids) == {
        "beyondaime": 14, "smallmath_L5": 13, "hmmt_feb_2026": 5, "hmmt_feb_2025": 4,
        "hmmt_nov_2025": 4,
    }  # fmt: skip
    order = [r["pid"] for r in rows]
    assert pids == sorted(pids, key=order.index)
    assert BP.unselected_sample(rows, seed=1) != pids


@pytest.mark.skipif(not HAVE_DATA, reason="benchmark copies not available")
def test_build_is_deterministic_and_verbatim(rows):
    kept, summary = BP.build()
    assert kept == rows  # the committed file is what the script builds
    assert BP.build()[0] == kept
    assert summary["counts"]["total"] == 284 and summary["deduplicated"] == []
    # problem texts are the dataset's, character for character
    raw = BP.read_jsonl(BP.BENCH / "matharena_hmmt/hmmt_feb_2026/default__train.jsonl")
    by_idx = {int(r["problem_idx"]): r for r in raw}
    mine = {r["pid"]: r for r in rows}
    for i in (1, 9, 31):
        assert mine[f"hmmt_feb_2026_{i:02d}"]["problem"] == by_idx[i]["problem"]
        assert mine[f"hmmt_feb_2026_{i:02d}"]["answer"] == by_idx[i]["answer"].strip()


def test_dedup_rules():
    a = {"pid": "x_1", "source": "x", "problem": "Find the sum of all integers $n$ such that "
         "$n^2 + 3n + 1$ divides $n^5 + 7$ and $n$ is positive."}  # fmt: skip
    b = dict(a, pid="y_1", source="y", problem=a["problem"].upper().replace("$", " "))
    c = dict(a, pid="z_1", source="z", problem=a["problem"].replace("positive", "negative"))
    d = dict(a, pid="w_1", source="w", problem="Compute the number of ordered pairs of "
             "positive integers whose product is 2026 and whose sum is odd.")  # fmt: skip
    kept, dropped = BP.dedup([a, b, c, d])
    assert [r["pid"] for r in kept] == ["x_1", "w_1"]
    assert [x["pid"] for x in dropped] == ["y_1", "z_1"]
    assert "duplicate text" in dropped[0]["reason"] and "near duplicate" in dropped[1]["reason"]


@pytest.mark.skipif(not SAMPLER.exists(), reason="colleague's sampler not available")
def test_sampler_reads_the_problem_file():
    """The sampler's own functions accept the file, the pid list and its default request order."""
    spec = importlib.util.spec_from_file_location("olmo32_sample_pinned", SAMPLER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    saved = list(sys.path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    probs = mod.load_problems(str(PFILE))
    want = mod.parse_spec("@" + str(PIDS), 4)
    assert len(probs) == 284 and set(want) == set(probs) and set(want.values()) == {4}
    assert all(isinstance(p["problem"], str) and isinstance(p["answer"], str)
               for p in probs.values())  # fmt: skip
    # sample.py's default --order hard_first sorts on int(pid.rsplit("_", 1)[1])
    reqs = [(p, 0, 4, []) for p in want]
    reqs.sort(key=lambda r: (-((int(r[0].rsplit("_", 1)[1]) - 1) % 15), r[0], r[1]))
    assert len(reqs) == 284
