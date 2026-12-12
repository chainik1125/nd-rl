"""Tests for tries_equivalent.py on tiny synthetic inputs: the equivalent-tries function (exact at
integer k, linear in log k between, linear from (0, 0) below one try, "more than K" beyond the
curve, the smallest k on a flat stretch, the vectorised form against a plain loop), the percentile
with +inf, the gain bootstrap against a brute-force resampling, refusal when a stored value does
not match, and an end-to-end run on synthetic files whose stored tables come from analyze.py's own
functions (so the screen is checked against analyze.benchmark itself)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import analyze as A  # noqa: E402
import fig_passk_yue as Y  # noqa: E402
import tries_equivalent as T  # noqa: E402

CURVE = [0.2, 0.4, 0.6, 0.8]


def loop_k_equiv(curve: list[float], t: float) -> float:
    """The definition written as a plain loop."""
    if t <= curve[0]:
        return max(t, 0.0) / curve[0] if curve[0] > 0 else 0.0
    for j in range(1, len(curve)):
        if curve[j] >= t:
            lo, hi = curve[j - 1], curve[j]
            return math.exp(math.log(j) + (t - lo) / (hi - lo) * (math.log(j + 1) - math.log(j)))
    return math.inf


def test_exact_at_integer_k_and_log_linear_between() -> None:
    for k, v in enumerate(CURVE, start=1):
        assert T.k_equiv(CURVE, v) == k
    # halfway between pass@2 = 0.4 and pass@3 = 0.6 is halfway in log k: sqrt(2 * 3)
    assert T.k_equiv(CURVE, 0.5) == pytest.approx(math.sqrt(6), rel=1e-12)
    assert T.k_equiv(CURVE, 0.75) == pytest.approx(3 * (4 / 3) ** 0.75, rel=1e-12)


def test_below_one_try_and_more_than_the_curve() -> None:
    assert T.k_equiv(CURVE, 0.1) == pytest.approx(0.5)  # on the line from (0, 0) to (1, 0.2)
    assert T.k_equiv(CURVE, 0.0) == 0.0
    assert T.k_equiv(CURVE, 0.8000001) == math.inf
    assert T.k_equiv([0.2, 0.3, 0.3, 0.3], 0.35) == math.inf  # flat below the target


def test_flat_stretch_takes_the_smallest_k() -> None:
    assert T.k_equiv([0.2, 0.5, 0.5, 0.5, 0.8], 0.5) == 2.0
    assert T.k_equiv([0.5, 0.5, 0.5], 0.5) == 1.0
    assert T.k_equiv([0.0, 0.0, 0.4], 0.0) == 0.0
    assert T.k_equiv([0.1, 1.0, 1.0], 1.0) == 2.0


def test_vectorised_form_matches_the_loop() -> None:
    rng = np.random.default_rng(0)
    curves = np.sort(rng.random((300, 6)), axis=1)
    curves[::7, 2:4] = curves[::7, 2:3]  # some flat stretches
    targets = rng.random(300) * 1.05
    targets[::11] = curves[::11, 3]  # some targets on a curve point
    got = T.equivalent_tries(curves, targets)
    want = [loop_k_equiv(list(c), t) for c, t in zip(curves, targets, strict=True)]
    assert np.array_equal(np.isinf(got), np.isinf(want))
    assert np.allclose(got, want, rtol=1e-12, atol=0)  # +inf counts as equal to +inf
    assert np.isinf(got).any() and (got < 1).any()


def test_percentile_with_infinite_values() -> None:
    x = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    for q in (2.5, 50, 97.5):
        assert T.percentile_inf(x, q) == np.percentile(x, q)
    y = np.array([1.0, 2.0, 3.0, math.inf])
    assert T.percentile_inf(y, 97.5) == math.inf  # between 3 and +inf
    assert T.percentile_inf(y, 2.5) == pytest.approx(np.percentile([1.0, 2.0, 3.0, 3.0], 2.5))
    assert T.percentile_inf(np.array([1.0, math.inf, math.inf]), 50) == math.inf


def test_gain_bootstrap_on_a_tiny_case() -> None:
    """mean_ci of per-problem differences equals resampling problems and recomputing both means;
    equal gains on every problem give a zero-width interval."""
    pre = np.array([0.0, 0.25, 0.5])
    fin = np.array([0.5, 0.25, 1.0])
    idx = A.boot_index(3, b=2000)
    got = A.mean_ci(fin - pre, idx)
    both = fin[idx].mean(axis=1) - pre[idx].mean(axis=1)
    assert got["value"] == pytest.approx(1 / 3)
    assert [got["lo"], got["hi"]] == pytest.approx(list(np.percentile(both, [2.5, 97.5])))
    flat = A.mean_ci(pre + 0.25 - pre, idx)
    assert flat["lo"] == flat["hi"] == pytest.approx(0.25)


def test_equiv_row_interval() -> None:
    """Identical problems: the interval collapses to the point. One problem the pre-RL curve
    cannot match: some resamples are beyond the curve, the upper end is 'more than K/k'."""
    idx = A.boot_index(2, b=400)
    base = np.array([[0.2, 0.4, 0.6, 0.8]] * 2)
    r = T.equiv_row(base, np.array([0.5, 0.5]), 2, idx)
    assert r["k_equiv"] == pytest.approx(math.sqrt(6))
    assert r["ratio_lo"] == pytest.approx(r["ratio"]) and r["ratio_hi"] == pytest.approx(r["ratio"])
    base = np.array([[0.2, 0.4, 0.6, 0.8], [0.0, 0.0, 0.1, 0.2]])
    r = T.equiv_row(base, np.array([0.5, 0.5]), 1, idx)
    assert r["k_equiv"] == pytest.approx(loop_k_equiv([0.1, 0.2, 0.35, 0.5], 0.5))
    assert r["ratio_hi"] is None and r["ratio_hi_beyond_curve"]
    assert 0 < r["share_resamples_beyond_curve"] < 1 and r["curve_ends_at"] == 4


# ------------------------------------------------------------------------- synthetic files

PIDS = ["p1", "p2", "p3"]  # sorted, as the inputs JSON lists them
ORDER = ["p2", "p3", "p1"]  # the order analyze.py resampled in
BASE = {"p1": (64, 4, True), "p2": (32, 4, True), "p3": (256, 3, False)}  # tries, correct, stop
PRE32 = {"p1": 2, "p2": 4, "p3": 1}  # pre-RL correct in its first 32 tries
STEPS = {100: {"p1": 2, "p2": 1, "p3": 5}, 2300: {"p1": 10, "p2": 3, "p3": 8}}  # correct of 32
SCREEN = {  # pid: (source, pre-RL correct of 4, final correct of 4), in problems-file order
    "h25a": ("hmmt_feb_2025", 1, 2), "h25b": ("hmmt_feb_2025", 0, 1),
    "ba1": ("beyondaime", 2, 4), "h26a": ("hmmt_feb_2026", 3, 3),
    "hn1": ("hmmt_nov_2025", 0, 2), "ba2": ("beyondaime", 1, 1),
    "hn2": ("hmmt_nov_2025", 4, 4), "h26b": ("hmmt_feb_2026", 0, 0),
}  # fmt: skip
YUE_KS = tuple(2**j for j in range(9))


def _band(pts: dict) -> dict:
    ks = sorted(pts)
    return {"ks": ks, "lo": [pts[k]["lo"] for k in ks], "hi": [pts[k]["hi"] for k in ks]}


def curated_inputs() -> tuple[dict, dict]:
    """(passk_yue_inputs.json, curated_final.json) with intervals from analyze.py's bootstrap."""
    idx = A.boot_index(len(ORDER))
    base_pts = A.passk_conv({p: BASE[p] for p in ORDER}, YUE_KS, idx)["points"]
    lines, by_step = [], {}
    pre0 = A.passk_conv({p: (32, PRE32[p], False) for p in ORDER}, A.KS, idx)["points"]
    by_step["0"] = {f"pass@{k}": v for k, v in pre0.items()}
    for s, corr in STEPS.items():
        per = [(32, corr[p], False) for p in PIDS]
        lines.append({"step": s, "tries": [32] * 3, "correct": [c for _, c, _ in per],
                      "values": Y.dense_passk(per, 32)})  # fmt: skip
        pts = A.passk_conv({p: (32, corr[p], False) for p in ORDER}, A.KS, idx)["points"]
        by_step[str(s)] = {f"pass@{k}": v for k, v in pts.items()}
    fin = np.array([[A.pass_at_k(32, STEPS[2300][p], k) for p in ORDER] for k in A.KS])
    pre = np.array([[A.pass_at_k(32, PRE32[p], k) for p in ORDER] for k in A.KS])
    diff = {str(k): A.mean_ci(fin[i] - pre[i], idx) for i, k in enumerate(A.KS)}
    tries = [BASE[p][0] for p in PIDS]
    x = {
        "curated": {
            "n_problems": 3, "grade": "final", "pids": PIDS, "stop_after_correct": 4,
            "base": {"tries": tries, "correct": [BASE[p][1] for p in PIDS],
                     "stopped": [BASE[p][2] for p in PIDS],
                     "values": Y.dense_passk([BASE[p] for p in PIDS], 256),
                     "band": _band(base_pts)},
            "final": {"step": 2300, "tries": lines[-1]["tries"],
                      "correct": lines[-1]["correct"], "values": lines[-1]["values"]},
        },
        "steps": {"tries_per_checkpoint": [32], "lines": lines},
    }  # fmt: skip
    stored = {"ks": list(A.KS), "variants": {"final/all": {
        "grade": "final", "pids": ORDER, "by_step": by_step, "diff_by_k": diff}}}  # fmt: skip
    return x, stored


def screen_rows(model: str, which: int) -> list[dict]:
    out = []
    for p, (src, *corr) in SCREEN.items():
        for j in range(4):
            ok = j < corr[which]
            out.append({"pid": p, "model": model, "rev": "main", "job": f"A_{model}",
                        "chunk": j, "i": 0, "n_tok": 1000, "finish": "stop", "cut": False,
                        "source": src, "truncated": False, "ending": "answered", "final": ok,
                        "rl": ok, "final_ans": "1", "final_from": "boxed",
                        "final_err": None})  # fmt: skip
    return out


def write_all(tmp: Path) -> dict[str, Path]:
    x, stored = curated_inputs()
    paths = {k: tmp / f"{k}.json" for k in ("inputs", "curated", "benchmark")}
    paths["inputs"].write_text(json.dumps(x))
    paths["curated"].write_text(json.dumps(stored))
    paths["problems"] = tmp / "problems.jsonl"
    paths["problems"].write_text("".join(json.dumps({"pid": p, "source": s[0]}) + "\n"
                                         for p, s in SCREEN.items()))  # fmt: skip
    paths["dpo"], paths["s2300"] = tmp / "dpo.jsonl", tmp / "s2300.jsonl"
    for name, which in (("dpo", 0), ("s2300", 1)):
        paths[name].write_text("".join(json.dumps(r) + "\n" for r in screen_rows(name, which)))
    tab = A.tally([paths["dpo"], paths["s2300"]], None, "A")
    bench = A.benchmark(tab, A.load_problems(paths["problems"]))
    bench["inputs"] = {"stage_a": [str(paths["dpo"]), str(paths["s2300"])]}
    paths["benchmark"].write_text(json.dumps(bench, default=str))
    paths["out"] = tmp / "out" / "tries_equivalent.json"
    return paths


def argv(p: dict[str, Path]) -> list[str]:
    return ["--inputs", str(p["inputs"]), "--curated-final", str(p["curated"]),
            "--benchmark", str(p["benchmark"]), "--stage-a", str(p["dpo"]), str(p["s2300"]),
            "--problems", str(p["problems"]), "--out", str(p["out"])]  # fmt: skip


def test_end_to_end_on_synthetic_files(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    p = write_all(tmp_path)
    assert T.main(argv(p)) == 0
    res = json.loads(p["out"].read_text())
    assert "not a reading registered" in res["about"]
    assert res["sources"]["stage_a_as_in_benchmark_inputs"]
    assert all(v <= T.TOL for v in res["checks"].values())
    c = res["curated"]
    assert c["pids_bootstrap_order"] == ORDER and c["resamples"] == A.B
    base = Y.dense_passk([BASE[q] for q in PIDS], 256)
    row1 = c["gain_table"][0]
    fin1 = np.mean([STEPS[2300][q] / 32 for q in PIDS])
    assert row1["pre_rl"]["value"] == pytest.approx(base[0])
    assert row1["gain"]["value"] == pytest.approx(fin1 - base[0])
    assert row1["registered_gain_first_32_tries"]["value"] == pytest.approx(
        fin1 - np.mean([PRE32[q] / 32 for q in PIDS])
    )
    e = next(r for r in c["equivalent_tries"] if r["step"] == 2300 and r["k"] == 2)
    target = Y.dense_passk([(32, STEPS[2300][q], False) for q in PIDS], 2)[1]
    assert e["k_equiv"] == pytest.approx(loop_k_equiv(base, target))
    assert e["ratio"] == pytest.approx(e["k_equiv"] / 2)
    assert e["ratio_lo"] <= e["ratio"] <= e["ratio_hi"]
    s = res["screen"]
    assert list(s) == ["all", "beyondaime", "hmmt_feb_2025", "hmmt_feb_2026", "hmmt_nov_2025",
                       T.HMMT_GROUP]  # fmt: skip
    h = s[T.HMMT_GROUP]
    assert h["n"] == 6 and not h["stored"] and h["seed"] == A.SEED + 5
    pre_h = [SCREEN[q][1] / 4 for q in SCREEN if SCREEN[q][0].startswith("hmmt")]
    assert h["passk"][0]["pre_rl"]["value"] == pytest.approx(np.mean(pre_h))
    # the screen's gain interval is the brute-force paired resampling at analyze.benchmark's seed
    pids = list(SCREEN)
    idx = A.boot_index(len(pids), A.B, A.SEED)
    pre = np.array([A.pass_at_k(4, SCREEN[q][1], 2) for q in pids])
    fin = np.array([A.pass_at_k(4, SCREEN[q][2], 2) for q in pids])
    both = fin[idx].mean(axis=1) - pre[idx].mean(axis=1)
    g2 = s["all"]["passk"][1]["gain"]
    assert [g2["lo"], g2["hi"]] == pytest.approx(list(np.percentile(both, [2.5, 97.5])))
    assert "PART B" in capsys.readouterr().out


@pytest.mark.parametrize("what", ["base_value", "band", "step_interval", "registered", "screen"])
def test_refuses_when_a_stored_value_does_not_match(
    tmp_path: Path, capsys: pytest.CaptureFixture, what: str
) -> None:
    p = write_all(tmp_path)
    x = json.loads(p["inputs"].read_text())
    stored = json.loads(p["curated"].read_text())
    bench = json.loads(p["benchmark"].read_text())
    v = stored["variants"]["final/all"]
    if what == "base_value":
        x["curated"]["base"]["values"][5] += 1e-6
    elif what == "band":
        x["curated"]["base"]["band"]["hi"][2] += 1e-6
    elif what == "step_interval":
        v["by_step"]["100"]["pass@4"]["lo"] -= 1e-6
    elif what == "registered":
        v["diff_by_k"]["8"]["value"] += 1e-6
    else:
        bench["groups"]["hmmt_nov_2025"]["final_pass@4_diff"]["hi"] += 1e-6
    p["inputs"].write_text(json.dumps(x))
    p["curated"].write_text(json.dumps(stored))
    p["benchmark"].write_text(json.dumps(bench))
    assert T.main(argv(p)) == 2
    assert "refused" in capsys.readouterr().err
    assert not p["out"].exists()
