"""Tests for fig_passk_yue.py on tiny synthetic sources: the dense curve from per-problem counts
equals the closed form (with the stopped-problem convention), `collect` refuses a curve that does
not match the stored points, and `draw` writes the four files from the collected JSON."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import fig_passk_yue as Y  # noqa: E402

PIDS = ("p1", "p2")
BASE = {"p1": (4, 4, True), "p2": (8, 2, True)}  # (tries, correct, stopped drawing)
STEPS = {100: {"p1": 1, "p2": 0}, 2300: {"p1": 3, "p2": 1}}  # correct of 4 tries
KS = (1, 2, 4)


def closed(n: int, c: int, k: int) -> float:
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def base_at(k: int) -> float:
    return sum(closed(n, c, k) if k <= n else 1.0 for n, c, _ in BASE.values()) / len(BASE)


def step_at(s: int, k: int) -> float:
    return sum(closed(4, STEPS[s][p], k) for p in PIDS) / len(PIDS)


def pt(v: float) -> dict:
    return {"value": v, "lo": max(0.0, v - 0.1), "hi": min(1.0, v + 0.1), "n": len(PIDS)}


def sources(tmp: Path, *, nudge: float = 0.0, yue: bool = True) -> list[str]:
    """Synthetic solve rates, stage D, curated, graded stage-C and sound-rate files."""
    with open(tmp / "solve_rates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pid", "pre_successes", "pre_draws", "final_successes", "final_draws"])
        for p in PIDS:
            w.writerow([p, BASE[p][1], BASE[p][0], STEPS[2300][p], 4])
    stage_d: dict = {"rows": [{"pid": p, "drawing_done": BASE[p][2]} for p in PIDS]}
    if yue:
        stage_d["yue_pre"] = {
            "points": {str(k): pt(base_at(k) + (nudge if k == 2 else 0.0)) for k in (1, 2, 4, 8)},
            "extrapolated": {"1": 0, "2": 0, "4": 0, "8": 1},
        }
    (tmp / "stage_d.json").write_text(json.dumps(stage_d))
    by_step = {"0": {f"pass@{k}": pt(0.5) for k in KS}}
    by_step |= {str(s): {f"pass@{k}": pt(step_at(s, k)) for k in KS} for s in STEPS}
    curated = {"ks": list(KS), "n_draws": 4,
               "variants": {"final/all": {"grade": "final", "n": 2, "pids": list(PIDS),
                                          "by_step": by_step}}}  # fmt: skip
    (tmp / "curated.json").write_text(json.dumps(curated))
    graded = tmp / "C"
    graded.mkdir(exist_ok=True)
    for s, correct in STEPS.items():
        model = f"s{s:04d}"
        with open(graded / f"{model}.jsonl", "w") as f:
            for p in PIDS:
                for i in range(4):
                    f.write(json.dumps({"pid": p, "model": model, "job": f"C_{model}",
                                        "chunk": i, "i": 0,
                                        "final": i < correct[p]}) + "\n")  # fmt: skip
    with open(tmp / "sound.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pid", "model", "draws", "successes", "sound", "flawed", "guess",
                    "sound_per_draw_pct", "ci95_low_pct", "ci95_high_pct",
                    "sound_draw_index"])  # fmt: skip
        for pid in ("beyondaime_013", "beyondaime_048"):
            w.writerow([pid, "dpo (pre-RL)", 8, 3, 2, 1, 0, "25.00", "3.19", "65.09", ""])
            w.writerow([pid, "s2300 (final)", 4, 3, 2, 1, 0, "50.00", "6.76", "93.24", ""])
    return ["--solve-rates", str(tmp / "solve_rates.csv"), "--stage-d", str(tmp / "stage_d.json"),
            "--curated", str(tmp / "curated.json"), "--graded-c", str(graded),
            "--sound-rates", str(tmp / "sound.csv")]  # fmt: skip


def test_dense_curve_matches_closed_form() -> None:
    per = list(BASE.values())
    dense = Y.dense_passk(per, 8)
    assert len(dense) == 8
    for k in range(1, 9):
        assert dense[k - 1] == pytest.approx(base_at(k), abs=1e-12)
    assert dense[4] == pytest.approx((1.0 + closed(8, 2, 5)) / 2)  # p1 stopped at 4: solved
    assert Y.counted_solved(per, 8) == [0, 0, 0, 0, 1, 1, 1, 1]
    assert len(Y.dense_passk([(4, 1, False)], 8)) == 4  # not stopped: the curve ends at its n


def test_within_k_curve() -> None:
    assert Y.within_k_dense(0.5, 3) == pytest.approx([0.5, 0.75, 0.875])


def test_collect_and_draw(tmp_path: Path) -> None:
    inp, out = tmp_path / "inputs.json", tmp_path / "fig" / "yue"
    assert Y.main(["collect", *sources(tmp_path), "--out", str(inp)]) == 0
    x = json.loads(inp.read_text())
    b = x["curated"]["base"]
    assert b["values"] == pytest.approx([base_at(k) for k in range(1, 9)])
    assert b["counted_solved"][4:] == [1, 1, 1, 1] and (b["tries_min"], b["tries_max"]) == (4, 8)
    final = [step_at(2300, k) for k in (1, 2, 3, 4)]
    assert x["curated"]["final"]["values"] == pytest.approx(final)
    assert [ln["step"] for ln in x["steps"]["lines"]] == [100, 2300]
    hard = x["hardest"]["problems"][0]
    assert len(hard["pre"]["values"]) == 8 and len(hard["final"]["values"]) == 4
    assert hard["final"]["values"][1] == pytest.approx(0.75)  # p = 2/4: 1 - 0.5^2
    assert Y.main(["draw", "--inputs", str(inp), "--out", str(out)]) == 0
    for ext in (".pdf", ".svg", ".png"):
        assert out.with_suffix(ext).stat().st_size > 1000
    cap = (out.parent / "yue.caption.txt").read_text()
    assert "Yue et al." in cap and "1 of the 2 problems for k = 5 to 8" in cap
    assert "beyondaime" not in cap and "yue_pre" not in cap


def test_collect_refuses_mismatch(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    inp = tmp_path / "inputs.json"
    assert Y.main(["collect", *sources(tmp_path, nudge=1e-6), "--out", str(inp)]) == 2
    err = capsys.readouterr().err
    assert "refused:" in err and "stored point at k = 2" in err
    assert not inp.exists()


def test_collect_refuses_without_yue_pre(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    inp = tmp_path / "inputs.json"
    assert Y.main(["collect", *sources(tmp_path, yue=False), "--out", str(inp)]) == 2
    assert "no yue_pre block" in capsys.readouterr().err
