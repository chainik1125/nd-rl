"""Tests for reach_table.py (PREREG Amendment 6): the next-job lists and their refusals, the
deep-draw ranking, the status strings and the draw-order index of the second sound success."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))

import analyze as A  # noqa: E402
import reach_table as T  # noqa: E402
from test_analyze import row, write  # noqa: E402

M = {0: "dpo", 2300: "s2300"}
FWD = ["f1", "f2", "f3", "f4", "f5", "f6", "f7"]
REV = ["r1", "r2", "r3", "r4"]


def erows(step: int, pid: str, rnd: int, succ=(), cut_at=(), n: int | None = None) -> list[dict]:
    """One round of one problem (E, Ep1, Ep2, Ep3; Ep4 = solver); succ, cut_at: 1-based draws."""
    n = n if n is not None else T.WANT[rnd]
    m = M[step]
    return [row(pid, m, f"{A.e_tag(rnd)}_{m}", (40 + rnd) * 10000 + j, j + 1 in succ,
                cut=j + 1 in cut_at) for j in range(n)]  # fmt: skip


# forward: f1 stops after E (4 successes); f2 has 3 in 64; f3-f7 have 0 or 1 in 64 (candidates)
E_FWD = {"f1": (1, 2, 3, 4), "f2": (5, 9), "f3": (2,), "f4": (), "f5": (), "f6": (), "f7": ()}
EP1_FWD = {"f2": (3,), "f3": (), "f4": (7,), "f5": (), "f6": (), "f7": ()}
# reverse: r1 stops after E; r2 has 1 in E; r3 2; r4 0 then 2 in Ep1
E_REV = {"r1": (1, 2, 3, 4, 5), "r2": (8,), "r3": (1, 2), "r4": ()}
EP1_REV = {"r2": (), "r3": (), "r4": (4, 9)}
# solver draws of the final model on the forward candidates: f7 8, f3 6 (2 pre-RL draws cut),
# f4 6, f6 6 (no cuts), f5 3 (fewer than 4: not eligible)
SOLVER_FWD = {"f3": 6, "f4": 6, "f5": 3, "f6": 6, "f7": 8}


def tree(tmp: Path, rounds: dict[tuple[int, int], dict[str, list[dict]]]) -> dict:
    """graded/<tag>/<ckpt>.jsonl from {(round, step): {pid: rows}}, sets, screen; CLI args."""
    g, s, sc = tmp / "graded", tmp / "sets", tmp / "screen"
    for (rnd, step), per in rounds.items():
        (g / A.e_tag(rnd)).mkdir(parents=True, exist_ok=True)
        write(g / A.e_tag(rnd) / f"{M[step]}.jsonl", [r for rows in per.values() for r in rows])
    s.mkdir(parents=True)
    for k, v in {"forward": FWD, "forward_curated": ["fc"], "reverse": REV}.items():
        (s / f"{k}.pids").write_text("".join(p + "\n" for p in v))
    for st in ("A", "B"):
        (sc / st).mkdir(parents=True)
        for step, m in M.items():
            rows = []
            if st == "A":
                for p in FWD + REV:
                    won, tok = (p in FWD) == (step == 2300), 5000 if step == 2300 else 2000
                    rows += [row(p, m, f"A_{m}", 100000 + j, won and j == 1, n_tok=tok)
                             for j in range(4)]  # fmt: skip
            write(sc / st / f"{m}.jsonl", rows)
    return {"graded": g, "sets": s, "screen": sc, "out": tmp / "out"}


def args(cmd: str, paths: dict, *extra: str) -> list[str]:
    return [cmd, *(x for k in ("graded", "sets", "screen", "out")
                   for x in (f"--{k}", str(paths[k]))), *extra]  # fmt: skip


def base(fwd_ep1: bool = True, rev_ep1: bool = False, solver: bool = False) -> dict:
    r: dict = {(0, 0): {p: erows(0, p, 0, s) for p, s in E_FWD.items()},
               (0, 2300): {p: erows(2300, p, 0, s) for p, s in E_REV.items()}}  # fmt: skip
    if fwd_ep1:
        r[(1, 0)] = {p: erows(0, p, 1, s, cut_at=(1, 2) if p == "f3" else ())
                     for p, s in EP1_FWD.items()}  # fmt: skip
    if rev_ep1:
        r[(1, 2300)] = {p: erows(2300, p, 1, s) for p, s in EP1_REV.items()}
    if solver:
        r[(4, 2300)] = {p: erows(2300, p, 4, tuple(range(1, c + 1))) for p, c in SOLVER_FWD.items()}
    return r


def pids(out: Path, name: str) -> list[str]:
    return (out / f"{name}.pids").read_text().split()


def test_lists_from_round_e_only(tmp_path, capsys):
    p = tree(tmp_path, base(fwd_ep1=False))
    assert T.main(args("lists", p)) == 0
    assert pids(p["out"], "reverse_Ep1") == ["r2", "r3", "r4"]  # fewer than 4 in E
    assert pids(p["out"], "reverse_Ep4") == ["r2", "r4"]  # 0 or 1 in E (no Ep1 yet)
    assert sorted(x.name for x in p["out"].iterdir()) == ["reverse_Ep1.pids", "reverse_Ep4.pids"]
    text = capsys.readouterr().out
    assert "forward_Ep4: skipped, needs Ep1/dpo.jsonl" in text and "left out: 1 curated" in text
    # token estimate: reverse_Ep4 is drawn by dpo, which has no rounds there -> its screen (2000)
    assert "reverse_Ep4.pids: 2 problems, 64 draws of dpo (32 each), about 0.1 M tokens" in text
    # asking for a list whose inputs are missing is refused
    assert T.main(args("lists", p, "--only", "forward_Ep4")) == 2
    assert "needs Ep1/dpo.jsonl" in capsys.readouterr().err


def test_lists_after_ep1(tmp_path):
    p = tree(tmp_path, base(rev_ep1=True))
    assert T.main(args("lists", p)) == 0
    assert pids(p["out"], "forward_Ep4") == ["f3", "f4", "f5", "f6", "f7"]  # f1 stopped, f2 has 3
    assert pids(p["out"], "reverse_Ep4") == ["r2"]  # r4 has 2 after Ep1, r3 2 in E
    assert not (p["out"] / "deep_ranking.csv").exists()


def test_deep_ranking_ties_and_drop(tmp_path, capsys):
    p = tree(tmp_path, base(solver=True))
    assert T.main(args("lists", p, "--k", "2")) == 0
    assert pids(p["out"], "forward_deep") == ["f7", "f4"]
    with open(p["out"] / "deep_ranking.csv") as f:
        rk = list(csv.DictReader(f))
    # 8 first; the three with 6: fewer pre-RL draws cut first (f3 has 2), then pid; f5 dropped
    assert [r["pid"] for r in rk] == ["f7", "f4", "f6", "f3", "f5"]
    assert [r["rank"] for r in rk] == ["1", "2", "3", "4", ""]
    assert [r["selected"] for r in rk] == ["True", "True", "False", "False", "False"]
    assert rk[3]["pre_cut_at_cap"] == "2" and rk[4]["eligible"] == "False"
    assert "forward_deep.pids: 2 problems, 384 draws of dpo (192 each)" in capsys.readouterr().out
    assert T.main(args("lists", p, "--k", "9", "--only", "deep")) == 0
    assert pids(p["out"], "forward_deep") == ["f7", "f4", "f6", "f3"]
    assert "only 4 eligible" in capsys.readouterr().out
    assert T.main(args("lists", p, "--only", "deep")) == 2  # needs --k
    assert "--k K" in capsys.readouterr().err


def test_deep_refuses_solver_off_the_candidates(tmp_path, capsys):
    r = base(solver=True)
    del r[(4, 2300)]["f6"]
    p = tree(tmp_path, r)
    assert T.main(args("lists", p, "--k", "2")) == 2
    assert "forward_Ep4 candidates" in capsys.readouterr().err


def bad_case(case: str) -> dict:
    r = base(rev_ep1=True, solver=True)
    if case == "count":
        r[(0, 0)]["f4"] = erows(0, "f4", 0, n=31)
    elif case == "solver count":
        r[(4, 2300)]["f3"] = erows(2300, "f3", 4, n=30)
    elif case == "outside":  # a reverse problem in the pre-RL model's round E
        r[(0, 0)]["r1"] = erows(0, "r1", 0)
    elif case == "curated":
        r[(0, 0)]["fc"] = erows(0, "fc", 0)
    elif case == "after stop":  # f1 stopped after E with 4
        r[(1, 0)]["f1"] = erows(0, "f1", 1)
    elif case == "missing in Ep1":
        del r[(1, 0)]["f5"]
    elif case == "missing in E":
        del r[(0, 2300)]["r4"]
    elif case == "Ep2 without Ep1":
        r[(2, 0)] = {"f1": erows(0, "f1", 2)}
    return r


def test_refusals(tmp_path, capsys):
    cover = "drawing in it are"
    msgs = {"count": "31 draws, not 32", "solver count": "30 draws, not 32",
            "outside": "r1, which is not in forward.pids", "curated": "fc, which is not in",
            "after stop": cover, "missing in Ep1": cover, "missing in E": cover,
            "Ep2 without Ep1": "have no Ep1 draws"}  # fmt: skip
    for case, msg in msgs.items():
        p = tree(tmp_path / case.replace(" ", "_"), bad_case(case))
        for cmd in ("lists", "table"):
            assert T.main(args(cmd, p)) == 2, (case, cmd)
            assert msg in capsys.readouterr().err, (case, cmd)
    p = tree(tmp_path / "noE", {(1, 0): base()[(1, 0)]})
    assert T.main(args("lists", p)) == 2
    assert "Ep1/dpo.jsonl without E/dpo.jsonl" in capsys.readouterr().err


def test_status_strings():
    def st(n, labs):
        return T.status(n, Counter(labs), [j for j, x in enumerate(labs, 1) if x == "sound"])

    assert T.status(64, Counter(), []) == "no success in 64 draws"
    assert T.status(32, Counter(sound=1, flawed=2), [5]) == "one sound, all read"
    assert T.status(32, Counter(flawed=1, guess=1), []) == "no sound, all read"
    assert T.status(32, Counter(sound=1, unread=1), [3]) == "successes unread"
    assert T.status(64, Counter(sound=2, unread=3), [3, 40]) == "two sound in 40 draws"
    assert st(10, ["flawed", "sound", "unread", "sound"]) == "two sound in 4 draws"


def labels_csv(path: Path, items: list[tuple]) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pid", "model", "job", "chunk", "i", "label"])
        for pid, m, rnd, j, lab in items:
            w.writerow([pid, m, f"{A.e_tag(rnd) if rnd < 9 else 'A'}_{m}",
                        (40 + rnd) * 10000 + j if rnd < 9 else 100000 + j, 0, lab])  # fmt: skip
    return path


def test_table_draw_order_and_summaries(tmp_path, capsys):
    r = base(solver=True)
    for rnd in (0, 1):  # file order is not draw order
        r[(rnd, 0)]["f2"] = list(reversed(r[(rnd, 0)]["f2"]))
    p = tree(tmp_path, r)
    # f2: E draw 5 sound, E draw 9 flawed, Ep1 draw 3 sound -> second sound at draw 32 + 3 = 35
    # f3: E draw 2 flawed -> no sound, all read; f4: Ep1 draw 7 unread -> successes unread
    # f1: draws 1 and 3 sound (2, 4 unread) -> two sound in 3 draws
    lab = [("f2", "dpo", 0, 4, "sound"), ("f2", "dpo", 0, 8, "flawed"),
           ("f2", "dpo", 1, 2, "sound"), ("f3", "dpo", 0, 1, "flawed"),
           ("f1", "dpo", 0, 0, "sound"), ("f1", "dpo", 0, 2, "sound"),
           ("f7", "s2300", 4, 0, "sound")]  # fmt: skip
    screen = [(f, "s2300", 9, 1, "sound" if f in ("f1", "f2", "f3") else "flawed")
              for f in FWD if f != "f7"]  # fmt: skip
    l1 = labels_csv(tmp_path / "l1.csv", lab)
    l2 = labels_csv(tmp_path / "l2.csv", screen)
    assert T.main(args("table", p, "--labels", str(l1), str(l2))) == 0
    text = capsys.readouterr().out
    res = json.loads((p["out"] / "reach_table.json").read_text())
    rows = {x["pid"]: x for x in res["forward"]["rows"]}
    assert rows["f2"]["status"] == "two sound in 35 draws"
    assert rows["f1"]["status"] == "two sound in 3 draws" and rows["f1"]["drawing_unread"] == 2
    assert rows["f3"]["status"] == "no sound, all read"
    assert rows["f4"]["status"] == "successes unread"
    assert rows["f5"]["status"] == "no success in 64 draws" and rows["f5"]["bound"] > 0.05
    assert rows["f1"]["draws"] == 32 and rows["f1"]["E"] == "4/32" and rows["f1"]["Ep1"] == ""
    assert rows["f2"]["successes"] == 3 and rows["f2"]["bound"] is None
    assert abs(rows["f5"]["hi"] - A.cp_upper(0, 64)) < 1e-9 and rows["f3"]["cut_share"] == 2 / 64
    f7 = rows["f7"]
    assert (f7["screen_successes"], f7["screen_draws"], f7["screen_labels"]) == (1, 4, "unread")
    assert (f7["solver_successes"], f7["solver_draws"], f7["other_sound"]) == (8, 32, 1)
    assert f7["other_unread"] == 8 and f7["solver_lo"] < 0.25 < f7["solver_hi"]
    s = res["forward"]["summary"]
    assert s["status"]["two sound in N draws"] == {"count": 2, "N": [3, 35]}
    assert s["status"]["no success in N draws"]["count"] == 3
    assert (s["screen_read"], s["screen_read_sound"]) == (6, 3)
    ss = res["forward"]["summary_screen_sound"]
    assert ss["problems"] == 3 and ss["status"]["two sound in N draws"]["count"] == 2
    assert res["reverse"]["rows"][0]["drawing"] == "s2300"
    assert "two sound in N draws 2 (N = 3, 35)" in text and "s2300's screen success read" in text
    with open(p["out"] / "reach_table.csv") as f:
        assert len(list(csv.DictReader(f))) == len(FWD) + len(REV)
    # the same sample labelled twice differently is refused
    l3 = labels_csv(tmp_path / "l3.csv", [("f2", "dpo", 0, 4, "flawed")])
    assert T.main(args("table", p, "--labels", str(l1), "--labels", str(l3))) == 2
