"""Tests for fig_summary.py: `draw` works from a tiny hand-made inputs JSON, `collect` refuses a
missing source with a clear message, and the reach outcomes are counted on the restricted set."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import fig_summary as F  # noqa: E402


def ci(v: float, w: float = 0.05) -> dict:
    return {"value": v, "lo": max(0.0, v - w), "hi": min(1.0, v + w)}


def tiny_inputs() -> dict:
    steps = [0, 100, 2300]
    reach = {"problems_in_set": 3, "max_tries": 64, "screen_tries": [4], "pids": ["p1", "p2"]}
    return {
        "a_curated": {"n_problems": 3, "steps": steps,
                      "by_k": {"1": [ci(0.2), ci(0.3), ci(0.5)], "4": [ci(0.5)] * 3,
                               "16": [ci(0.9)] * 3}},  # fmt: skip
        "b_two_hardest": {"problems": [
            {"name": "problem A", "pre": {"tries": 256, "sound": 4, **ci(0.016, 0.01)},
             "final": {"tries": 32, "sound": 10, **ci(0.31)}},
            {"name": "problem B", "pre": {"tries": 256, "sound": 1, **ci(0.004, 0.003)},
             "final": {"tries": 32, "sound": 8, **ci(0.25)}}]},  # fmt: skip
        "c_benchmark": {"limits": [
            {"tokens": 32768, "n_problems": 10, "pre": ci(0.3), "final": ci(0.4),
             "gain": ci(0.1, 0.02)},
            {"tokens": 65536, "n_problems": 10, "pre": ci(0.35), "final": ci(0.42),
             "gain": ci(0.07, 0.02)}]},  # fmt: skip
        "d_reach": {"forward": {**reach, "problems": 2,
                                "counts": {"two": 1, "one": 0, "none": 0, "unread": 1}},
                    "reverse": {**reach, "problems": 1,
                                "counts": {"two": 0, "one": 1, "none": 0, "unread": 0}}},
    }  # fmt: skip


def test_draw_from_tiny_inputs(tmp_path: Path) -> None:
    inp = tmp_path / "inputs.json"
    inp.write_text(json.dumps(tiny_inputs()))
    out = tmp_path / "fig" / "summary"
    assert F.main(["draw", "--inputs", str(inp), "--out", str(out)]) == 0
    for ext in (".pdf", ".svg", ".png"):
        assert out.with_suffix(ext).stat().st_size > 1000
    cap = (out.parent / "summary.caption.txt").read_text()
    assert "pre-RL model" in cap and "1 of 2" in cap and "0 of 1" in cap


def test_collect_refuses_missing_source(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    missing = tmp_path / "nowhere" / "curated.json"
    present = tmp_path / "x.json"
    present.write_text("{}")
    out = tmp_path / "inputs.json"
    rc = F.main(["collect", "--curated", str(missing), "--sound-rates", str(present),
                 "--benchmark", str(present), "--reach-table", str(present),
                 "--out", str(out)])  # fmt: skip
    assert rc == 2
    err = capsys.readouterr().err
    assert "refused: source file missing" in err and str(missing) in err and "curated" in err
    assert not out.exists()


def test_reach_counts_restrict_to_sound_screen() -> None:
    rows = [
        {"pid": "a", "screen_sound": True, "status": "two sound in 17 draws", "draws": 32,
         "screen_draws": 4},
        {"pid": "b", "screen_sound": True, "status": "no success in 64 draws", "draws": 64,
         "screen_draws": 4},
        {"pid": "c", "screen_sound": True, "status": "no sound, all read", "draws": 64,
         "screen_draws": 4},
        {"pid": "d", "screen_sound": False, "status": "two sound in 5 draws", "draws": 5,
         "screen_draws": 4},
    ]  # fmt: skip
    r = F.reach_counts(rows)
    assert r["problems"] == 3 and r["problems_in_set"] == 4 and r["max_tries"] == 64
    assert r["counts"] == {"two": 1, "one": 0, "none": 2, "unread": 0}
    with pytest.raises(F.Refused):
        F.outcome("something else")
