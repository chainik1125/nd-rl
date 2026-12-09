"""Seeds and chunk ids: fresh draws across stages, rounds, parts, checkpoints and resumed
attempts."""

import csv
import sys
from pathlib import Path

import pytest

X = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(X / "pod"))
import math_lib as m  # noqa: E402

ALL_TAGS = (
    [s for s in ("A", "B", "C", "E", "F")]
    + [f"D{r}" for r in range(1, 90)]
    + [f"T{r}" for r in range(0, 100)]
)
ALL_TAGS = ALL_TAGS + [f"{t}p{p}" for t in ALL_TAGS for p in range(1, 10)]


def test_tags_parse_and_bad_tags_refused():
    assert m.parse_tag("A")["code"] == 10
    assert m.parse_tag("C")["code"] == 30
    assert m.parse_tag("D3")["code"] == 130
    # the stage is the tag without its part (math_lib docstring: stage = A | B | C | D<round> |
    # T<n>)
    assert m.parse_tag("D1p2") == {"tag": "D1p2", "stage": "D1", "part": 2, "code": 112}
    assert m.parse_tag("T0")["code"] == 1000
    assert m.parse_tag("E")["code"] == 40 and m.parse_tag("F")["code"] == 50
    assert m.parse_tag("Fp2") == {"tag": "Fp2", "stage": "F", "part": 2, "code": 52}
    for bad in (
        "",
        "a",
        "G",
        "f",
        "EF",
        "Fp0",
        "E1",
        "D0",
        "D90",
        "T100",
        "Ap0",
        "A1",
        "Dp1",
        "A p1",
        "C/x",
        "../A",
    ):
        with pytest.raises(ValueError):
            m.parse_tag(bad)


def test_every_launch_has_its_own_seed():
    seeds = [m.seed_for(t, c, a) for t in ALL_TAGS for c in range(7) for a in range(100)]
    assert len(set(seeds)) == len(seeds) == len(ALL_TAGS) * 7 * 100
    assert min(seeds) > 0 and max(seeds) < 2**31  # numpy's seed range is [0, 2**32)


def test_planned_jobs_seeds_distinct_and_resume_changes_seed():
    ck = {"dpo": 0, "s0100": 1, "s0500": 2, "s0750": 3, "s1100": 4, "s1600": 5, "s2300": 6}
    plan = [("A", c) for c in ("dpo", "s2300")] + [("B", c) for c in ("dpo", "s2300")]
    plan += [("C", c) for c in ck] + [(f"D{r}", "dpo") for r in range(1, 5)]
    seeds = {(t, c, a): m.seed_for(t, ck[c], a) for t, c in plan for a in range(3)}
    assert len(set(seeds.values())) == len(seeds)
    assert m.seed_for("A", 6, 0) != m.seed_for("C", 6, 0) != m.seed_for("B", 6, 0)
    assert m.seed_for("D1", 0, 0) != m.seed_for("D2", 0, 0)
    assert m.seed_for("C", 0, 0) != m.seed_for("C", 0, 1)


def test_chunk_ranges_never_overlap():
    starts = sorted(m.chunk0_for(t) for t in ALL_TAGS)
    assert len(set(starts)) == len(starts)
    assert all(b - a >= m.MAX_DRAWS + 1 for a, b in zip(starts, starts[1:], strict=False))


@pytest.mark.parametrize("args", [("A", 100, 0), ("A", 0, 100), ("A", -1, 0)])
def test_seed_bounds(args):
    with pytest.raises(ValueError):
        m.seed_for(*args)


def test_checkpoints_csv():
    with open(X / "checkpoints.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["name"] for r in rows] == [
        "dpo",
        "s0100",
        "s0500",
        "s0750",
        "s1100",
        "s1600",
        "s2300",
    ]
    assert sorted(int(r["code"]) for r in rows) == list(range(7))
    for r in rows:
        assert len(r["commit"]) == 40 and int(r["commit"], 16) >= 0
        assert r["n_shards"] == "14" and r["weight_bytes"] == "64467127296"
    assert rows[0]["repo"] == "allenai/Olmo-3-32B-Think-DPO" and rows[0]["revision"] == "main"
    assert all(
        r["repo"] == "allenai/Olmo-3.1-32B-Think" and r["revision"] == f"step_{int(r['step']):04d}"
        for r in rows[1:]
    )
    assert m.ckpt_row(X / "checkpoints.csv", "s2300")["commit"].startswith("29884259")


def test_stage_c_and_d_rounds_never_share_a_chunk_id_for_a_problem():
    # reader labels for stage D are keyed by (pid, chunk, i) on the pre-RL model: chunk ranges of
    # stage C and of every D round (and part) must be disjoint for the same problem; i is always 0
    tags = ["C", "D1", "D2", "D3", "D4", "D1p1", "D1p2", "D2p1", "D2p2", "E", "F"]
    ranges = {t: set(range(m.chunk0_for(t), m.chunk0_for(t) + 112)) for t in tags}
    for a in tags:
        for b in tags:
            if a < b:
                assert not ranges[a] & ranges[b], (a, b)
    assert m.chunk0_for("C") == 300_000 and m.chunk0_for("D1") == 1_100_000
    assert m.chunk0_for("D4") == 1_400_000 and m.chunk0_for("D1p2") == 1_120_000


def test_amendment_1_rounds_d1_to_d7_against_c_and_t():
    # Amendment 1: stage C 32 draws, rounds D1-D7 of 32 (224 at most per problem), parts 1-2 kept
    # possible: no chunk id or seed of C, D1-D7 (whole or in parts) or any T code coincides
    tags = ["C", *[f"D{r}{p}" for r in range(1, 8) for p in ("", "p1", "p2")]]
    tags += [f"T{n}{p}" for n in range(100) for p in ("", "p1", "p2")]
    ranges = {t: set(range(m.chunk0_for(t), m.chunk0_for(t) + 224)) for t in tags}
    seen: dict[int, str] = {}
    for t in tags:
        for c in ranges[t]:
            assert c not in seen, (t, seen.get(c), c)
            seen[c] = t
    seeds = [m.seed_for(t, c, a) for t in tags for c in range(7) for a in range(100)]
    assert len(seeds) == len(set(seeds))
    assert m.chunk0_for("D7") == 1_700_000 and max(ranges["D7p2"]) < m.chunk0_for("T0")


def test_e_and_f_seeds_distinct_from_every_other_stage():
    others = {
        m.seed_for(t, c, a)
        for t in ALL_TAGS
        if t[0] not in "EF"
        for c in range(7)
        for a in range(10)
    }
    ef = {
        m.seed_for(t, c, a) for t in ("E", "F", "Ep1", "Fp1") for c in range(7) for a in range(10)
    }
    assert not others & ef and len(ef) == 4 * 7 * 10


def test_pod_offsets_keep_every_seed_distinct():
    tags = ["A", "C", "D1", "D4p2", "F", "T99p9"]
    seeds = [m.seed_for(t, c, a, o) for t in tags for c in (0, 6, 99) for a in (0, 1, 99)
             for o in (0, 1, 2, 60)]  # fmt: skip
    assert len(set(seeds)) == len(seeds) and max(seeds) < 2**31
