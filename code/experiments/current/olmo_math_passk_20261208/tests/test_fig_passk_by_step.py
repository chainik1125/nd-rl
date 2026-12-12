"""Tests for fig_passk_by_step.py on tiny synthetic inputs (the shape `fig_passk_yue.py collect`
writes): the left panel's lines come from the right fields, k above an RL checkpoint's tries is
filled with 1.0 only when every problem was solved within them (else the script refuses), the
bands reproduce analyze.py's stored ones in its problem order, the right panel's means use
1 - (1 - r)^k beyond the final model's tries, the label de-overlap keeps the minimum gap, and the
script writes the four files."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import analyze as A  # noqa: E402
import fig_passk_by_step as F  # noqa: E402
import fig_passk_yue as Y  # noqa: E402
from fig_summary import Refused  # noqa: E402

PIDS = ["p1", "p2", "p3"]  # sorted, as the inputs JSON lists them
ORDER = ["p2", "p3", "p1"]  # the order analyze.py resampled in
BASE = {"p1": (64, 4, True), "p2": (32, 4, True), "p3": (256, 3, False)}  # tries, correct, stop
STEPS = {100: {"p1": 2, "p2": 1, "p3": 5}, 2300: {"p1": 10, "p2": 3, "p3": 8}}  # correct of 32
HARD = (("problem A", 8, 256, 11, 32), ("problem B", 2, 256, 10, 32))  # sound pre/tries, final


def _band(pts: dict) -> dict:
    ks = sorted(pts)
    return {"ks": ks, "lo": [pts[k]["lo"] for k in ks], "hi": [pts[k]["hi"] for k in ks]}


def _hard(name: str, s_pre: int, n_pre: int, s_fin: int, n_fin: int) -> dict:
    def side(s: int, n: int) -> dict:
        return {"tries": n, "sound": s, "value": s / n, "lo": s / n / 2,
                "hi": min(1.0, 2 * s / n), "values": Y.within_k_dense(s / n, n)}  # fmt: skip

    return {"name": name, "pid": name, "pre": side(s_pre, n_pre), "final": side(s_fin, n_fin)}


def make(steps: dict = STEPS) -> tuple[dict, dict]:
    """(inputs JSON, analyze.py's curated.json) with bands from analyze.py's own bootstrap."""
    idx = A.boot_index(len(ORDER))
    base_pts = A.passk_conv({p: BASE[p] for p in ORDER}, (1, 2, 4, 8), idx)["points"]
    lines, by_step = [], {}
    for s, corr in steps.items():
        per = [(32, corr[p], False) for p in PIDS]
        lines.append({"step": s, "tries": [32] * len(PIDS), "correct": [c for _, c, _ in per],
                      "values": Y.dense_passk(per, 32)})  # fmt: skip
        pts = A.passk_conv({p: (32, corr[p], False) for p in ORDER}, (1, 2, 4, 8), idx)["points"]
        by_step[str(s)] = {f"pass@{k}": v for k, v in pts.items()}
    last = max(steps)
    tries = [BASE[p][0] for p in PIDS]
    x = {
        "curated": {
            "n_problems": len(PIDS), "grade": "final", "pids": PIDS, "stop_after_correct": 4,
            "base": {"tries": tries, "correct": [BASE[p][1] for p in PIDS],
                     "stopped": [BASE[p][2] for p in PIDS], "tries_min": min(tries),
                     "tries_max": max(tries), "values": Y.dense_passk(list(BASE.values()), 256),
                     "band": _band(base_pts)},
            "final": {"step": last, "tries": lines[-1]["tries"],
                      "correct": lines[-1]["correct"], "values": lines[-1]["values"],
                      "band": _band({int(k[5:]): v for k, v in by_step[str(last)].items()})},
        },
        "steps": {"tries_per_checkpoint": [32], "lines": lines},
        "hardest": {"problems": [_hard(*h) for h in HARD]},
    }  # fmt: skip
    stored = {"variants": {"final/all": {"grade": "final", "pids": ORDER, "by_step": by_step}}}
    return x, stored


def write(tmp: Path, x: dict, stored: dict) -> list[str]:
    (tmp / "inputs.json").write_text(json.dumps(x))
    (tmp / "curated.json").write_text(json.dumps(stored))
    return ["--inputs", str(tmp / "inputs.json"), "--stored-bands", str(tmp / "curated.json"),
            "--out-dir", str(tmp / "fig")]  # fmt: skip


def test_left_lines_take_the_right_fields() -> None:
    x, _ = make()
    ll = F.left_lines(x)
    assert ll["steps"] == [0, 100, 2300]
    base = Y.dense_passk([BASE[p] for p in PIDS], 256)
    for k in F.K_LINES:
        assert ll["by_k"][k][0] == base[k - 1]  # step 0: the pre-RL curve to k = 256
        for i, ln in enumerate(x["steps"]["lines"], start=1):
            assert ll["by_k"][k][i] == (ln["values"][k - 1] if k <= 32 else 1.0)
    assert ll["filled_above_tries"] == {100: [64, 128, 256], 2300: [64, 128, 256]}
    assert ll["by_k"][256][0] == 1.0  # p1, p2 stopped (counted solved), p3 drew all 256


def test_refuses_k_above_tries_with_an_unsolved_problem(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    x, stored = make({**STEPS, 100: {"p1": 2, "p2": 0, "p3": 5}})
    with pytest.raises(Refused, match="step 100: 1 problem"):
        F.left_lines(x)
    assert F.main(write(tmp_path, x, stored)) == 2
    assert "refusing to draw it" in capsys.readouterr().err
    assert not (tmp_path / "fig").exists()


def test_bands_reproduce_the_stored_ones_and_refuse_a_mismatch(tmp_path: Path) -> None:
    x, stored = make()
    bands = F.left_bands(x, stored, tmp_path / "curated.json")
    assert bands["max_abs_diff_vs_stored"] == 0.0 and bands["resamples"] == A.B
    assert bands["by_k"][8]["lo"][0] == x["curated"]["base"]["band"]["lo"][3]
    assert bands["by_k"][1]["hi"][1] == stored["variants"]["final/all"]["by_step"]["100"][
        "pass@1"]["hi"]  # fmt: skip
    x["curated"]["final"]["band"]["hi"][0] += 1e-6
    with pytest.raises(Refused, match="final pass@1"):
        F.left_bands(x, stored, tmp_path / "curated.json")
    x, stored = make()
    stored["variants"]["final/all"]["pids"] = ["p1", "p2", "p9"]
    with pytest.raises(Refused, match="covers"):
        F.left_bands(x, stored, tmp_path / "curated.json")


def test_right_panel_means_extend_the_final_rate() -> None:
    x, _ = make()
    rl = F.right_lines(x)
    for k in F.K_LINES:
        pre = sum(1 - (1 - s / n) ** k for _, s, n, _, _ in HARD) / 2
        fin = sum(1 - (1 - s / n) ** k for _, _, _, s, n in HARD) / 2
        assert rl["by_k"][k] == pytest.approx([pre, fin], abs=1e-12)
    assert rl["by_k"][256][1] > rl["by_k"][32][1]  # k > 32 is the formula, not a copy of k = 32


def test_spread_keeps_the_minimum_gap() -> None:
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(1, 9)
        t = [rng.choice([rng.random(), 1.0, 0.99, 0.0]) for _ in range(n)]
        h = [rng.choice([0.04, 0.08]) for _ in range(n)]
        y = F.spread(t, h, 0.0, 1.04, pad=0.005)
        order = sorted(range(n), key=lambda i: (t[i], i))
        for a, b in zip(order, order[1:], strict=False):
            assert y[b] - y[a] >= (h[a] + h[b]) / 2 + 0.005 - 1e-12
        for yi, hi in zip(y, h, strict=True):
            assert yi - hi / 2 >= -1e-12 and yi + hi / 2 <= 1.04 + 1e-12
    assert F.spread([0.2, 0.5, 0.9], [0.05] * 3, 0.0, 1.0) == [0.2, 0.5, 0.9]  # nothing to move
    assert F.spread([0.5, 0.5], [0.1, 0.1], 0.0, 1.0) == pytest.approx([0.45, 0.55])  # symmetric
    with pytest.raises(Refused, match="labels need"):
        F.spread([0.5] * 5, [0.3] * 5, 0.0, 1.0)


def test_bunched_lines_share_one_label() -> None:
    end = {1: 0.573, 2: 0.787, 4: 0.909, 8: 0.954, 16: 0.9875, 32: 1.0, 64: 1.0, 128: 1.0,
           256: 1.0}  # fmt: skip
    labs = F.end_labels(end, 0.0, with_k=True)
    assert [lab["text"] for lab in labs[:2]] == ["pass@32 to 256  1.00", "pass@16  0.99"]
    assert labs[-1]["text"] == "pass@1  0.57" and len(labs) == 6
    top = F.end_labels({**end, 8: 0.958}, 0.05, with_k=True, wrap=True)[0]
    assert top["text"] == "pass@8 to 256\n0.96 to 1.00" and top["ks"] == [8, 16, 32, 64, 128, 256]
    start = {1: 0.3047, 2: 0.4792, 4: 0.6654, 8: 0.8249, 16: 0.9309, 32: 0.9778, 64: 0.9968,
             128: 1.0, 256: 1.0}  # fmt: skip
    labs = F.end_labels(start, 0.0, with_k=False)
    assert [lab["text"] for lab in labs] == ["1.00", "0.98", "0.93", "0.82", "0.67", "0.48", "0.30"]
    assert labs[0]["ks"] == [64, 128, 256]  # 0.9968 reads 1.00: one label


def test_draws_the_figure_and_caption(tmp_path: Path) -> None:
    x, stored = make()
    assert F.main(write(tmp_path, x, stored)) == 0
    out = tmp_path / "fig" / F.NAME
    for ext in (".pdf", ".svg", ".png"):
        assert out.with_suffix(ext).stat().st_size > 1000
    cap = (tmp_path / "fig" / f"{F.NAME}.caption.txt").read_text()
    assert "lines for 64, 128 and 256 tries sit at 1.00" in cap
    assert "solved all 3 problems within its 32 tries" in cap
    assert "pass@1 and pass@8 lines only" in cap and "10,000 resamples" in cap
    assert "0.031 (8 of 256;" in cap and "two end points" in cap
    assert "p1" not in cap and "beyondaime" not in cap
