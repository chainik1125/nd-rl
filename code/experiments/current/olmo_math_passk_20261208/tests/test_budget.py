"""budget.py: the planning formula, the stage table and the KV sizing behind the default
MAX_NUM_SEQS."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import budget  # noqa: E402


def test_hours_is_the_planning_formula():
    p, c, k, L, R = 284, 2, 4, 19_000, 1_300
    want = p * c * k * L / (3600 * R) + 0.13 * c + 0.5
    assert budget.hours(p, c, k, L, R) == pytest.approx(want)
    assert budget.dollars(want) == pytest.approx(want * 5.29)


def test_two_gpus_the_longest_lane_sets_the_wall_clock():
    per_job = 30 * 16 * 19_000 / (3600 * 1_300) + 0.13
    h2 = budget.hours(30, 7, 16, 19_000, 1_300, gpus=2)
    assert h2 == pytest.approx(
        4 * per_job + 0.5
    )  # stage C: 4 checkpoints on one lane, 3 on the other
    assert h2 > (7 * per_job) / 2 + 0.5 + 0.9  # about an hour more than an even split
    assert budget.hours(30, 7, 16, 19_000, 1_300, gpus=1) == pytest.approx(7 * per_job + 0.5)
    assert budget.dollars(h2, gpus=2, price=4.0) == pytest.approx(h2 * 2 * 4.0)
    # stage-D rounds are split in parts over the lanes: sampling halves, each round loads on both
    d = budget.hours(30, 1, 112, 19_000, 1_300, gpus=2, jobs=4, split="parts")
    assert d == pytest.approx(30 * 112 * 19_000 / (3600 * 1_300) / 2 + 0.13 * 4 + 0.5)
    with pytest.raises(ValueError):
        budget.hours(30, 1, 16, 19_000, 1_300, split="even")


def test_jobs_override_counts_one_overhead_per_job():
    a = budget.hours(30, 1, 112, 19_000, 1_300, jobs=4)
    b = budget.hours(30, 1, 112, 19_000, 1_300)
    assert a - b == pytest.approx(0.13 * 3)


def test_monotone_in_length_and_rate():
    assert budget.hours(60, 2, 8, 27_000, 1_300) > budget.hours(60, 2, 8, 17_000, 1_300)
    assert budget.hours(60, 2, 8, 19_000, 1_500) < budget.hours(60, 2, 8, 19_000, 1_100)


@pytest.mark.parametrize("args", [(1, 1, 1, 0, 1000), (1, 1, 1, 1000, 0), (1, 1, 1, 1000, 1000, 0)])
def test_bad_inputs_raise(args):
    with pytest.raises(ValueError):
        budget.hours(*args)


def test_table_rows_columns_and_total():
    t = budget.table(price=5.29, gpus=1, p_a=287).splitlines()
    names = [ln.split()[0] for ln in t[2:-3]]
    assert names == ["A", "B", "C", "D1", "Dmax", "Dmid", "E", "F"]
    assert all(ln.count("h $") == 9 for ln in t[2:])

    # first grid cell L=17k R=1100; D1 is one round of Dmax; Dmid and Dmax are alternatives
    def h(s):
        return budget.hours(s.problems, s.ckpts, s.draws, 17_000, 1_100, 1, s.jobs, s.split)

    st = {s.name: s for s in budget.stages(287)}
    core = sum(h(st[n]) for n in ("A", "B", "C"))
    assert t[-3].startswith("A+B+C+Dmid") and t[-3].split()[1] == f"{core + h(st['Dmid']):.1f}h"
    assert t[-2].startswith("A+B+C+Dmax") and t[-2].split()[1] == f"{core + h(st['Dmax']):.1f}h"
    full = core + h(st["Dmax"]) + h(st["E"]) + h(st["F"])
    assert t[-1].startswith("with E and F") and t[-1].split()[4] == f"{full:.1f}h"


def test_amendment_1_sizes_and_serial_stage_d():
    s = {x.name: x for x in budget.stages(284)}
    assert (s["C"].problems, s["C"].ckpts, s["C"].draws) == (12, 7, 32)
    assert (s["Dmax"].problems, s["Dmax"].draws, s["Dmax"].jobs) == (12, 224, 7)
    assert (s["Dmid"].problems, s["Dmid"].draws) == (6, 224)
    # stage D runs round after round on one lane: a second GPU does not shorten it
    one = budget.hours(12, 1, 224, 19_000, 1_300, 1, 7, "serial")
    assert budget.hours(12, 1, 224, 19_000, 1_300, 2, 7, "serial") == pytest.approx(one)
    assert one == pytest.approx(12 * 224 * 19_000 / (3600 * 1_300) + 0.13 * 7 + 0.5)


def test_optional_stages_e_and_f():
    s = {x.name: x for x in budget.stages(284)}
    assert (s["E"].problems, s["E"].ckpts, s["E"].draws, s["E"].optional) == (40, 7, 8, True)
    assert (s["F"].problems, s["F"].ckpts, s["F"].draws, s["F"].optional) == (12, 2, 16, True)
    assert not any(s[n].optional for n in ("A", "B", "C", "D1", "Dmax", "Dmid"))


def test_stage_a_uses_the_pid_list_when_present():
    f = Path(budget.HERE) / "problems" / "all.pids"
    if f.exists():
        n = sum(1 for ln in f.read_text().splitlines() if ln.strip() and not ln.startswith("#"))
        assert budget.n_problems_a() == n
    else:
        assert budget.n_problems_a() == 287


def test_kv_pool_matches_the_measured_capacity():
    # 267,536 reported tokens = 66,884 blocks of 16 tokens x 16 layers; 4 KV groups (1 full, 3
    # sliding)
    assert budget.kv_pool_tokeq(1, 0.92) == pytest.approx(267_536 * 4)
    assert budget.kv_pool_tokeq(2, 0.92) / budget.kv_pool_tokeq(1, 0.92) == pytest.approx(
        (2 * 141 * 0.92 - 64.47) / (141 * 0.92 - 64.47)
    )


def test_recommended_max_num_seqs_and_defaults():
    r1 = budget.recommend_max_num_seqs(1, 0.92)
    r2 = budget.recommend_max_num_seqs(2, 0.92)
    assert r1["recommended"] == 41 and 40 <= r1["recommended"] < r1["fit_mean"] < 50
    assert r1["worst_case_all_at_cap"] == pytest.approx(
        23.6, abs=0.2
    )  # vLLM's "Maximum concurrency" for 33k tokens
    assert r2["recommended"] >= 128  # the TP=2 default
    assert 15_000 < r1["slot_mean_tokeq"] < 30_000


def test_footprint_counts_sliding_window_once_full():
    assert budget.footprint(1_000) == 4_000
    assert budget.footprint(32_768) == 32_768 + 3 * budget.WINDOW_TOK


def test_amendments_2_and_3_extra_table_and_rate_model():
    r = budget.cont_rate()
    # 16 sequences around 40,500 tokens: bandwidth-bound decode, prefills of about 33,000 tokens
    assert 450 <= r["effective_tok_s"] <= 500 and r["decode_tok_s"] > r["effective_tok_s"]
    assert r["fit_at_65536"] == 13.7 and r["preempt_above_avg_len"] == 54_548
    assert budget.cont_rate(seqs=13)["effective_tok_s"] < r["effective_tok_s"]
    counts = {n: c for n, c, _, _ in budget.cont_counts()}
    assert counts["XA"] == 418 and counts["XDmax"] == round(12 * 224 * 267 / 1136)
    assert budget.cont_hours(418, 15_000, 450, 2) == pytest.approx(418 * 15_000 / 450 / 3600 + 0.5)
    t = budget.extra_table()
    assert "ladder L=22k R=1050: up to 1536 draws" in t and t.count("h $") > 50
