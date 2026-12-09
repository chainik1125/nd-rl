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
    + [f"D{r}" for r in range(1, 50)]
    + [f"T{r}" for r in range(0, 100)]
    + [f"L{r}" for r in range(1, 10)]
)
ALL_TAGS = ALL_TAGS + [f"{t}p{p}" for t in ALL_TAGS for p in range(1, 10)]
X_TAGS = ["XA", "XB", "XC", "XD", "XE", "XL", "XT"]  # continuations: no parts
ALL_TAGS = ALL_TAGS + X_TAGS


def core(t):
    d = m.parse_tag(t)
    return {k: d[k] for k in ("tag", "stage", "part", "code")}


def test_tags_parse_and_bad_tags_refused():
    assert m.parse_tag("A")["code"] == 10
    assert m.parse_tag("C")["code"] == 30
    assert m.parse_tag("D3")["code"] == 130
    # the stage is the tag without its part (math_lib docstring: stage = A | B | C | D<round> |
    # T<n>)
    assert core("D1p2") == {"tag": "D1p2", "stage": "D1", "part": 2, "code": 112}
    assert m.parse_tag("T0")["code"] == 1000
    assert m.parse_tag("E")["code"] == 40 and m.parse_tag("F")["code"] == 50
    assert core("Fp2") == {"tag": "Fp2", "stage": "F", "part": 2, "code": 52}
    # Amendment 2: ladder waves L1-L9 (codes 610 ... 690 plus the part); D stops at D49
    assert [m.parse_tag(t)["code"] for t in ("L1", "L2", "L9", "L1p2")] == [610, 620, 690, 612]
    assert m.parse_tag("D49")["code"] == 590
    # Amendment 3: continuations, no parts; F (evaluation settings) is not continued
    assert [m.parse_tag(t)["code"] for t in X_TAGS] == [91, 92, 93, 94, 95, 97, 98]
    assert m.parse_tag("XD")["cont"] and m.parse_tag("XD")["source"] == "D"
    assert not m.parse_tag("D3")["cont"] and m.is_cont("XL") and not m.is_cont("L1")
    assert [m.stage_family(t) for t in ("D3p1", "L2", "T5", "XA")] == ["D", "L", "T", "X"]
    for bad in (
        "L0",
        "L10",
        "Lp1",
        "D50",
        "XF",
        "XAp1",
        "X",
        "XX",
        "XD1",
        "",
        "a",
        "G",
        "f",
        "EF",
        "Fp0",
        "E1",
        "D0",
        "D89",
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


def test_amendments_2_and_3_ladder_and_continuation_codes_never_collide():
    # ladder waves L1-L9 (up to 3 extra rounds for s0100 and 1 for s0500 per problem, in waves;
    # parts kept possible); continuations XA-XT; against A, B, C, D1-D49, E, F, T0-T99 (whole and
    # in parts): no chunk id of a ladder wave meets any other stage's (at most 9,999 draws a
    # job), and no seed repeats
    new = [f"L{r}{p}" for r in range(1, 10) for p in ("", *(f"p{i}" for i in range(1, 10)))]
    new += X_TAGS
    old = [t for t in ALL_TAGS if t not in new]
    for t in new:
        for o in old:
            assert m.stage_code(t) != m.stage_code(o), (t, o)
    lad = [t for t in new if t.startswith("L")]
    rng = {t: set(range(m.chunk0_for(t), m.chunk0_for(t) + m.MAX_DRAWS)) for t in ALL_TAGS}
    for t in lad:
        for o in ALL_TAGS:
            if o != t:
                assert not rng[t] & rng[o], (t, o)
    assert [m.chunk0_for(t) for t in ("L1", "L2", "L9")] == [6_100_000, 6_200_000, 6_900_000]
    assert m.chunk0_for("D7p9") + m.MAX_DRAWS < m.chunk0_for("L1") < m.chunk0_for("T0")
    seeds = [m.seed_for(t, c, a) for t in ALL_TAGS for c in range(7) for a in range(100)]
    assert len(seeds) == len(set(seeds))
    # every stage code stays below 2,000, so pod offsets keep seeds distinct too
    assert max(m.stage_code(t) for t in ALL_TAGS) < 2_000


def test_amendment_4_reach_rounds_and_solver_draws_never_collide():
    # Amendment 4: on one pid list per direction, E (32 draws), Ep1 (32), Ep2 (64), Ep3 (128) of
    # the drawing model, Ep4 (32) of the other model; parts as later rounds with other draw counts
    rounds = {"E": 32, "Ep1": 32, "Ep2": 64, "Ep3": 128, "Ep4": 32}
    assert [m.stage_code(t) for t in rounds] == [40, 41, 42, 43, 44]
    used = {t: set(range(m.chunk0_for(t), m.chunk0_for(t) + n)) for t, n in rounds.items()}
    for t, ids in used.items():
        for o in ALL_TAGS:  # every other tag at its largest job
            if o != t:
                full = set(range(m.chunk0_for(o), m.chunk0_for(o) + m.MAX_DRAWS))
                assert not ids & full, (t, o)
    assert min(used["Ep3"]) == 430_000 and max(used["Ep3"]) == 430_127
    seeds = [m.seed_for(t, c, a) for t in rounds for c in (0, 6) for a in range(100)]
    others = {m.seed_for(t, c, a) for t in ALL_TAGS if t not in rounds for c in range(7)
              for a in range(100)}  # fmt: skip
    assert len(set(seeds)) == len(seeds) and not set(seeds) & others
    assert m.seed_for("Ep3", 0, 0) == 800_430_000 and m.seed_for("Ep4", 6, 0) == 800_440_600
    # E and its parts sample with the RL settings (temperature 1.0, top_p 1.0), never stage F's
    for t in rounds:
        assert m.sampling_for(t)["SAMPLING"] == "rl" and m.sampling_for(t)["TEMPERATURE"] == 1.0
        with pytest.raises(ValueError):
            m.sampling_for(t, "eval")
