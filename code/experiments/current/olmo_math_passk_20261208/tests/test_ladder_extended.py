"""Tests for PREREG Amendments 2 and 3 in analyze.py and fig_passk.py: the halving ladder, the
extended token budget (continuations) and the finishing/accuracy split of the pass@1 difference."""

from __future__ import annotations

import base64
import gzip
import json
import struct
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))

import analyze as A  # noqa: E402
from test_analyze import PROBS, row, write  # noqa: E402

NAME = {0: "dpo", 100: "s0100", 500: "s0500", 750: "s0750", 1100: "s1100", 1600: "s1600",
        2300: "s2300"}  # fmt: skip


def rows_of(step: int, pid: str, n: int, succ=(), *, job: str | None = None, chunk0: int = 300000,
            cut_at=(), trunc_at=()) -> list[dict]:  # fmt: skip
    """n draws of one checkpoint on one problem; 1-based positions in succ succeed."""
    m = NAME[step]
    return [row(pid, m, job or f"C_{m}", chunk0 + j, j + 1 in succ, cut=j + 1 in cut_at,
                trunc=j + 1 in trunc_at) for j in range(n)]  # fmt: skip


def D(rows: list[dict]) -> A.Draws:
    return A.Draws(rows)


def c_all(pid: str, succ: dict[int, tuple]) -> dict:
    """Stage C on every checkpoint (32 draws), successes per step (default 10 for later steps)."""
    return {(s, pid): D(rows_of(s, pid, 32, succ.get(s, tuple(range(1, 11)))))
            for s in A.CHECKPOINTS}  # fmt: skip


def dpo_d(pid: str, n: int, succ=()) -> A.Draws:
    """Stage-D draws of the pre-RL model in rounds of 32."""
    return D([row(pid, "dpo", f"D{j // 32 + 1}_dpo", (11 + j // 32) * 100000 + j, j + 1 in succ)
              for j in range(n)])  # fmt: skip


def lad(step: int, pid: str, n: int, succ=(), r0: int = 1) -> A.Draws:
    """Ladder rounds L<r>_<ckpt> of 32 draws on top of stage C."""
    m = NAME[step]
    return D([row(pid, m, f"L{r0 + j // 32}_{m}", 600000 + 10000 * (r0 + j // 32) + j,
                  j + 1 in succ) for j in range(n)])  # fmt: skip


def cells(res: dict, pid: str = "x") -> dict[int, dict]:
    return {c["step"]: c for c in res["cells"] if c["pid"] == pid}


# ------------------------------------------------------------------------------------- ladder


def test_tags_and_caps():
    assert A.job_stage("L2p1_s0100") == ("L", 2, "s0100") and A.job_part("L2p1_s0100") == 1
    assert [A.pow2_ceil(n) for n in (1, 32, 33, 64, 96, 128, 160, 256)] == [
        1, 32, 64, 64, 128, 128, 256, 256]  # fmt: skip
    caps = {n: A.ladder_cap(n) for n in (32, 64, 96, 128, 160, 192, 224, 256)}
    assert caps == {32: 32, 64: 32, 96: 64, 128: 64, 160: 128, 192: 128, 224: 128, 256: 128}


def test_ladder_chain_and_next():
    # pre-RL: 1 success in stage C, 3 more in D by fresh draw 82 -> done at 96 -> s0100 cap 64
    c = c_all("x", {0: (5,), 100: (1, 2, 3), 500: ()})
    d = {(0, "x"): dpo_d("x", 64, {10, 40, 50})}
    res = A.ladder(c, d, {}, ["x"], b=200)
    z = cells(res)
    assert (z[0]["status"], z[0]["done_at"]) == ("done", 96)
    assert (z[100]["cap"], z[100]["status"], z[100]["next"]) == (64, "pending", 32)
    # s0500 waits for s0100; its cap is not final yet
    assert z[500]["cap"] == 32 and not z[500]["cap_final"] and z[500]["next"] == 0
    assert (z[750]["cap"], z[750]["status"], z[750]["done_at"]) == (32, "done", 32)
    assert res["next"] == [(100, "x", 32)]
    # the ladder round brings the 4th success at draw 39 -> done at 64 -> s0500 cap 32, final
    res = A.ladder(c, d, {(100, "x"): lad(100, "x", 32, {7})}, ["x"], b=200)
    z = cells(res)
    assert (z[100]["status"], z[100]["done_at"], z[100]["successes"]) == ("done", 64, 4)
    assert (z[500]["cap"], z[500]["cap_final"]) == (32, True)
    assert z[500]["status"] == "not done within cap"
    assert res["next"] == []
    assert z[100]["lo"] < 4 / 64 < z[100]["hi"]


def test_ladder_lower_bound_while_stage_d_runs():
    c = c_all("x", {0: (), 100: (), 500: ()})
    # pre-RL only stage C, no success: it could still be done at 64 -> s0100 cap 32, no round
    res = A.ladder(c, {}, {}, ["x"], b=200)
    assert cells(res)[100]["cap"] == 32 and res["next"] == []
    # 64 fresh draws without 4 successes: the cap is at least 64
    res = A.ladder(c, {(0, "x"): dpo_d("x", 32)}, {}, ["x"], b=200)
    assert cells(res)[100]["cap"] == 64 and res["next"] == [(100, "x", 32)]
    # s0100 used its 64: it waits for the pre-RL model (cap may still rise)
    l100 = {(100, "x"): lad(100, "x", 32)}
    res = A.ladder(c, {(0, "x"): dpo_d("x", 32)}, l100, ["x"], b=200)
    z = cells(res)
    assert (z[100]["status"], z[100]["cap_final"], z[100]["next"]) == ("pending", False, 0)
    assert A.ladder_cell_str(z[100]) == "64/64+"
    # 128 fresh draws without 4: the cap is 128, s0100 draws again
    res = A.ladder(c, {(0, "x"): dpo_d("x", 96)}, l100, ["x"], b=200)
    assert cells(res)[100]["cap"] == 128 and res["next"] == [(100, "x", 32)]
    # the pre-RL model ends at 256 without 4: s0100 not done within 128 -> s0500 cap 64
    l100 = {(100, "x"): lad(100, "x", 96)}
    res = A.ladder(c, {(0, "x"): dpo_d("x", 224)}, l100, ["x"], b=200)
    z = cells(res)
    assert z[0]["status"] == "not done within cap" and z[100]["status"] == "not done within cap"
    assert (z[500]["cap"], z[500]["next"]) == (64, 32) and res["next"] == [(500, "x", 32)]


def test_ladder_guards_labels_and_budget():
    c = c_all("x", {0: (5,), 100: (1, 2, 3), 500: ()})
    d = {(0, "x"): dpo_d("x", 64, {10, 40, 50})}  # done at 96 -> s0100 cap 64
    with pytest.raises(ValueError, match="beyond its cap of 64"):
        A.ladder(c, d, {(100, "x"): lad(100, "x", 64)}, ["x"])
    with pytest.raises(ValueError, match="only steps"):
        A.ladder(c, d, {(750, "x"): lad(750, "x", 32)}, ["x"])
    big = D(lad(100, "x", 32).rows + [row("x", "s0100", "L1_s0100", 700000, False)])
    with pytest.raises(ValueError, match="more than 32 draws in one ladder job"):
        A.ladder(c, d, {(100, "x"): big}, ["x"])
    with pytest.raises(ValueError, match="without stage-C draws"):
        A.ladder({k: v for k, v in c.items() if k[0] != 100}, d,
                 {(100, "x"): lad(100, "x", 32, {7})}, ["x"])  # fmt: skip
    # readers reject one of s0100's 4 successes: not done within its final cap of 64
    l100 = {(100, "x"): lad(100, "x", 32, {7})}
    s1 = c[(100, "x")].rows[0]
    labels = {(100, "x", s1["chunk"], s1["i"]): "guess"}
    z = cells(A.ladder(c, d, l100, ["x"], labels=labels, b=200))
    assert z[100]["status"] == "not done within cap" and z[100]["successes"] == 4
    # a pre-RL rejection moves its n from 96 to 128 (still cap 64) - and labels of other
    # checkpoints do not touch the pre-RL model
    p1 = c[(0, "x")].rows[4]
    z = cells(A.ladder(c, d, l100, ["x"], labels={(0, "x", p1["chunk"], p1["i"]): "flawed"},
                       b=200))  # fmt: skip
    assert z[0]["status"] == "pending" and z[100]["cap"] == 64
    # the budget rule: nothing is drawn, unfinished checkpoints are cut short
    res = A.ladder(c, d, {}, ["x"], budget_stop=True, b=200)
    assert res["next"] == [] and cells(res)[100]["status"] == A.CUT_SHORT


def test_ladder_passk_per_checkpoint():
    c = {}
    for p, s0 in (("x", (1, 2, 3, 4)), ("y", ())):
        c |= c_all(p, {0: s0, 100: (1, 2, 3, 4, 5, 6, 7, 8)})
    d = {(0, "y"): dpo_d("y", 224)}  # y: 0 of 256
    res = A.ladder(c, d, {(100, "y"): lad(100, "y", 0)}, ["x", "y"], b=200)
    pre = res["passk"][0]
    assert list(pre["points"]) == list(A.KS_YUE)  # x stopped at 32 (solved beyond), y at 256
    assert pre["points"][1]["value"] == pytest.approx((4 / 32 + 0) / 2)
    assert pre["points"][256]["value"] == pytest.approx(0.5)
    assert pre["extrapolated"][64] == 1
    # x at s0100: cap 32 (pre-RL done at 32); y: cap 128 but s0100 done at 32 -> curve to 128
    assert max(res["passk"][100]["points"]) == 128
    assert res["passk"][100]["points"][128]["value"] == 1.0


# -------------------------------------------------------------------------- extended budget


def ids_b64(ids: list[int]) -> str:
    return base64.b64encode(struct.pack(f"<{len(ids)}i", *ids)).decode()


def raw(pid, job, chunk, text, ids, finish, model="dpo") -> dict:
    return {"pid": pid, "model": model, "rev": "main", "job": job, "chunk": chunk, "i": 0,
            "n_tok": len(ids), "finish": finish, "stop_reason": None, "text": text,
            "ids": ids_b64(ids)}  # fmt: skip


def write_gz(path: Path, rows: list[dict]) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_ext_verify(tmp_path):
    stored = write_gz(tmp_path / "s.jsonl.gz", [
        raw("u", "C_dpo", 300000, "abc�", [1, 2, 3], "length"),
        raw("u", "C_dpo", 300001, "done", [4, 5], "stop"),
        raw("v", "C_dpo", 300000, "xyz", [7, 8, 9], "length"),
    ])  # fmt: skip
    good = [raw("u", "C_dpo", 300000, "abcé and more", [1, 2, 3, 10, 11], "stop"),
            raw("v", "C_dpo", 300000, "xyz...", [7, 8, 9, 12], "length")]  # fmt: skip
    man = A.ext_verify([stored], [write(tmp_path / "c.jsonl", good)])
    assert len(man["verified"]) == 2 and man["coverage"]["C_dpo"] == {"cut": 2, "continued": 2}
    bad_cases = {
        "does not match a stored draw cut": raw("u", "C_dpo", 300001, "done!", [4, 5, 6], "stop"),
        "text does not start": raw("v", "C_dpo", 300000, "xyQ", [7, 8, 9, 12], "stop"),
        "token ids do not start": raw("v", "C_dpo", 300000, "xyz!", [7, 8, 0, 12], "stop"),
        "fewer than the stored": {**raw("v", "C_dpo", 300000, "xyz", [7, 8], "stop"), "ids": None},
    }
    for msg, r in bad_cases.items():
        with pytest.raises(ValueError, match=msg):
            A.ext_verify([stored], [write(tmp_path / "bad.jsonl", [r])])
    with pytest.raises(ValueError, match="appears twice"):
        A.ext_verify([stored], [write(tmp_path / "dup.jsonl", good + good[:1])])
    # the pod's format (pod/math_cont.py): job = the continuation job, src_job, n_prev, ids_cont
    pod = {**raw("u", "XC_dpo", 300000, "abcé, then more", [1], "stop"), "src_job": "C_dpo",
           "n_prev": 3, "n_tok": 5, "ids": None, "ids_cont": ids_b64([10, 11])}  # fmt: skip
    pod_f = write_gz(tmp_path / "pod.jsonl.gz", [pod])
    assert A.main(["ext-verify", "--stored", str(stored), "--continued", str(pod_f), "--out",
                   str(tmp_path / "EXT")]) == 0  # fmt: skip
    man = json.loads((tmp_path / "EXT" / "verified.json").read_text())
    assert man["coverage"]["C_dpo"] == {"cut": 2, "continued": 1}
    v = man["verified"][0]
    assert (v["job"], v["src_job"], v["n_tok"]) == ("XC_dpo", "C_dpo", 5)
    for bad, msg in (({"src_job": "D1_dpo"}, "does not match"),
                     ({"job": "XD_dpo"}, "continuation job XD_dpo"),
                     ({"n_prev": 4}, "n_prev 4"),
                     ({"ids_cont": ids_b64([10])}, "1 new ids")):  # fmt: skip
        with pytest.raises(ValueError, match=msg):
            A.ext_verify([stored], [write(tmp_path / "pod_bad.jsonl", [{**pod, **bad}])])


def graded_cont(r: dict, ok: bool, *, finish: str = "stop", n_tok: int = 40000,
                xjob: bool = True) -> dict:  # fmt: skip
    """The graded continuation of a cut draw r, as grade_math.py writes it from a pod/math_cont.py
    row (job = the continuation job X<stage>_<ckpt>; the grader drops src_job). `_src` is the
    original job, for the test manifest only."""
    cut = finish == "length"
    job = f"X{A.job_stage(r['job'])[0]}_{r['model']}" if xjob else r["job"]
    return {**{k: r[k] for k in A.EXT_KEYS}, "job": job, "n_tok": n_tok, "finish": finish,
            "cut": cut, "truncated": cut, "ending": "cut" if cut else "answered", "final": ok,
            "rl": ok, "final_ans": None if cut else "1", "final_err": None,
            "_src": r["job"]}  # fmt: skip


def ext_dir(tmp_path: Path, conts: list[dict], name: str = "ext") -> Path:
    d = tmp_path / name
    d.mkdir()
    write(d / "graded.jsonl", [{k: v for k, v in c.items() if k != "_src"} for c in conts])
    ver = [{**{k: c[k] for k in A.EXT_KEYS}, "job": c["job"], "src_job": c["_src"],
            "stored_n_tok": 32768, "n_tok": c["n_tok"], "finish": c["finish"],
            "text_sha256": "0"} for c in conts]  # fmt: skip
    (d / "verified.json").write_text(json.dumps({"verified": ver}))
    return d


def test_extend_tab_and_read_ext(tmp_path):
    rs = rows_of(0, "u", 4, succ=(1,), cut_at=(2, 3))
    tab = {(0, "u"): D(rs)}
    conts = [graded_cont(rs[1], True), graded_cont(rs[2], False, finish="length", n_tok=65536)]
    ext = A.read_ext(ext_dir(tmp_path, conts))
    tx, cov = A.extend_tab(tab, ext, what="stage C")
    xs = tx[(0, "u")].rows
    assert [bool(r["final"]) for r in xs] == [True, True, False, False]
    assert xs[1]["ext"] == "continued" and A.sample_id(xs[1])["continuation_only"]
    assert cov == {"what": "stage C", "cut": 2, "continued": 2, "coverage": 1.0, "partial": False}
    # a cut draw without its continuation: refused unless partial (then a failure)
    ext1 = A.read_ext(ext_dir(tmp_path, conts[:1], "ext1"))
    with pytest.raises(ValueError, match="1 of 2 draws cut at the cap have no continuation"):
        A.extend_tab(tab, ext1, what="stage C")
    tx, cov = A.extend_tab(tab, ext1, partial=True, what="stage C")
    assert cov["partial"] and tx[(0, "u")].rows[2]["ext"] == "not continued"
    assert "PARTIAL COVERAGE" in A.ext_note([cov])
    # a continuation of a draw that was not cut
    stray = A.read_ext(ext_dir(tmp_path, [graded_cont(rs[0], True)], "ext2"))
    with pytest.raises(ValueError, match="match no draw cut at the cap"):
        A.extend_tab(tab, stray, what="stage C")
    # graded rows must be listed in verified.json, with the same tokens
    d = ext_dir(tmp_path, conts, "ext3")
    write(d / "more.jsonl", [graded_cont(rows_of(0, "w", 1, cut_at=(1,))[0], True)])
    with pytest.raises(ValueError, match="not in verified.json"):
        A.read_ext(d)
    d = ext_dir(tmp_path, conts, "ext4")
    write(d / "graded.jsonl", [{k: v for k, v in {**conts[0], "n_tok": 12}.items() if k != "_src"}])
    with pytest.raises(ValueError, match="differs from verified.json"):
        A.read_ext(d)
    with pytest.raises(ValueError, match="ext-verify"):
        A.read_ext(tmp_path)


def test_ladder_extended_view_keeps_primary_draws(tmp_path):
    c = c_all("x", {0: (5,), 100: (1, 2), 500: ()})
    c[(0, "x")] = D(rows_of(0, "x", 32, (5,), cut_at=(6, 7)))
    d = {(0, "x"): dpo_d("x", 64, {10, 40, 50})}  # done at 96 -> s0100 cap 64
    l100 = {(100, "x"): D([{**r, "cut": j == 0, "finish": "length" if j == 0 else "stop"}
                           for j, r in enumerate(lad(100, "x", 32, {9}).rows)])}  # fmt: skip
    prim = A.ladder(c, d, l100, ["x"], b=200)
    z = cells(prim)
    assert (z[0]["done_at"], z[100]["status"], z[100]["successes"]) == (
        96, "not done within cap", 3)  # fmt: skip
    # continuations: two cut pre-RL stage-C draws and the cut s0100 ladder draw all succeed
    cut = [r for k in ((0, "x"),) for r in c[k].rows if r["cut"]] + [l100[(100, "x")].rows[0]]
    ext = A.read_ext(ext_dir(tmp_path, [graded_cont(r, True) for r in cut]))
    tabs = [A.extend_tab(t, ext)[0] for t in (c, d, l100)]
    primary = {(q["step"], q["pid"]): q for q in prim["cells"]}
    rx = A.ladder(*tabs, ["x"], primary=primary, b=200)
    zx = cells(rx)
    # pre-RL: 4 extended successes by draw 42 -> done at 64, still on its 96 primary draws
    assert (zx[0]["done_at"], zx[0]["used"], zx[0]["successes"]) == (64, 96, 6)
    assert (zx[100]["status"], zx[100]["done_at"], zx[100]["cap"]) == ("done", 64, 64)
    assert rx["warnings"] == [] and all(q["next"] == 0 for q in rx["cells"])


# ------------------------------------------------------------------- finishing / accuracy


def test_decomposition_is_exact():
    tab = {
        # pre-RL finishes 2 of 4 (1 right); final finishes 4 of 4 (2 right): all finishing
        (0, "a"): D(rows_of(0, "a", 4, succ=(1,), cut_at=(3, 4))),
        (2300, "a"): D(rows_of(2300, "a", 4, succ=(1, 2))),
        # pre-RL finishes none (one cut draw credited anyway); final 1 of 4 right
        (0, "b"): D(rows_of(0, "b", 4, succ=(1,), cut_at=(1, 2, 3, 4))),
        (2300, "b"): D(rows_of(2300, "b", 4, succ=(4,), trunc_at=(1,))),
    }
    idx = A.boot_index(2, 200)
    dec = A.decompose(tab, ["a", "b"], idx)
    fin_a, acc_a = (1 - 0.5) * (0.5 + 0.5) / 2, 0.0
    fin_b, oth_b = (0.75 - 0) * (1 / 3 + 1 / 3) / 2, 0 - 0.25
    assert dec["finishing"]["value"] == pytest.approx((fin_a + fin_b) / 2)
    assert dec["accuracy_when_finished"]["value"] == pytest.approx(acc_a / 2)
    assert dec["other"]["value"] == pytest.approx(oth_b / 2)
    diff = ((0.5 - 0.25) + (0.25 - 0.25)) / 2
    assert dec["total"]["value"] == pytest.approx(diff)
    s = A.summarize([tab[(0, "a")]])
    assert s["correct_among_answered"] == 0.5 and s["credited_unfinished_share"] == 0.0


# ------------------------------------------------------------------------------- the CLI


def test_cli_benchmark_extended(tmp_path, capsys):
    probs = tmp_path / "problems.jsonl"
    probs.write_text("".join(json.dumps({"pid": p, **v}) + "\n" for p, v in PROBS.items()))
    rows = []
    for p in PROBS:
        rows += rows_of(0, p, 4, succ=(1,), cut_at=(3, 4), job="A_dpo", chunk0=100000)
        rows += rows_of(2300, p, 4, succ=(1, 2), job="A_s2300", chunk0=100000)
    a = write(tmp_path / "A.jsonl", rows)
    cut = [r for r in rows if r["cut"]]
    ed = ext_dir(tmp_path, [graded_cont(r, r["chunk"] == 100002) for r in cut])
    out = tmp_path / "res"
    args = ["benchmark", "--stage-a", str(a), "--problems", str(probs), "--out", str(out)]
    assert A.main([*args, "--extended", str(ed)]) == 0
    res = json.loads((out / "benchmark.json").read_text())
    g, x = res["groups"]["all"], res["extended"]["groups"]["all"]
    assert g["final_pass@1_diff"]["value"] == pytest.approx(0.25)
    assert x["final_pass@1_diff"]["value"] == pytest.approx(0.0)  # the continuations catch up
    assert x["models"]["pre"]["cut_share"] == 0.0 and "R1x" in res["extended"]
    assert g["decomposition"]["total"]["value"] == pytest.approx(0.25)
    assert x["decomposition"]["finishing"]["value"] == pytest.approx(0.0)
    assert "R1x" in capsys.readouterr().out
    ed1 = ext_dir(tmp_path, [graded_cont(cut[0], True)], "ext_one")
    with pytest.raises(ValueError, match="no continuation"):
        A.main([*args, "--extended", str(ed1)])
    assert A.main([*args, "--extended", str(ed1), "--ext-partial"]) == 0
    res = json.loads((out / "benchmark.json").read_text())
    assert res["extended"]["coverage"][0]["continued"] == 1
    assert "PARTIAL" in res["extended"]["label"]


def test_cli_ladder_stage_d_extended_and_figure(tmp_path):
    pids = ["x", "y"]
    probs = tmp_path / "problems.jsonl"
    probs.write_text("".join(json.dumps({"pid": p, "source": "s", "answer_type": "integer"})
                             + "\n" for p in pids))  # fmt: skip
    c_rows, d_rows = [], []
    for p in pids:
        for s in A.CHECKPOINTS:
            succ = {0: (5,) if p == "x" else (), 100: (1, 2) if p == "x" else ()}.get(
                s, tuple(range(1, 11))
            )
            c_rows += rows_of(s, p, 32, succ, cut_at=(32,) if s == 0 else ())
        d_rows += dpo_d(p, 96).rows  # 128 fresh draws without a success: s0100 cap 128
    c = write(tmp_path / "C.jsonl", c_rows)
    dd = write(tmp_path / "D.jsonl", d_rows)
    cur = tmp_path / "curated.pids"
    cur.write_text("x\ny\n")
    out, nxt = tmp_path / "res", tmp_path / "next.txt"
    base = ["--problems", str(probs), "--curated", str(cur), "--out", str(out)]
    lad_args = ["ladder", "--stage-c", str(c), "--stage-d", str(dd), *base]
    assert A.main([*lad_args, "--next", str(nxt)]) == 0
    assert nxt.read_text() == "s0100 x 32\ns0100 y 32\n"
    # the round comes back in two parts on disjoint problems
    p1 = write(
        tmp_path / "L1p1.jsonl",
        [{**r, "job": "L1p1_s0100"} for r in lad(100, "x", 32, {3, 9}).rows],
    )
    p2 = write(
        tmp_path / "L1p2.jsonl", [{**r, "job": "L1p2_s0100"} for r in lad(100, "y", 32).rows]
    )
    assert A.main([*lad_args, "--ladder", str(p1), str(p2), "--next", str(nxt)]) == 0
    # x: 4 successes by draw 41 -> done at 64; y: not done, 64 of its cap of 128
    assert nxt.read_text() == "s0100 y 32\n"
    with pytest.raises(ValueError, match="a part is missing"):
        A.main([*lad_args, "--ladder", str(p1)])
    with pytest.raises(ValueError, match="twice"):
        A.main([*lad_args, "--ladder", str(p1), str(p1), str(p2)])
    lad_csv = (out / "ladder.csv").read_text()
    assert lad_csv.splitlines()[0].startswith("checkpoint,pid,step,cap")
    # extended budget: the cut stage-C draw of x at the pre-RL model succeeds when continued
    cut = [r for r in c_rows if r["cut"]]
    ed = ext_dir(tmp_path, [graded_cont(r, r["pid"] == "x") for r in cut])
    args_x = [*lad_args, "--ladder", str(p1), str(p2), "--extended", str(ed)]
    assert A.main(args_x) == 0
    res = json.loads((out / "ladder.json").read_text())
    assert (
        res["extended"]["next"] == [] and "successes_extended" in (out / "ladder.csv").read_text()
    )
    # stage-d at both budgets: the continuation-only success is listed for the readers
    sd_args = ["stage-d", "--stage-c", str(c), "--stage-d", str(dd), *base]
    assert A.main([*sd_args, "--extended", str(ed)]) == 0
    sd = json.loads((out / "stage_d.json").read_text())
    tr = sd["extended"]["to_read"]
    assert sd["to_read"] == []  # x has 1 success at the cap: nothing to read yet
    assert {r["pid"]: r["successes"] for r in sd["extended"]["rows"]} == {"x": 2, "y": 0}
    assert [(t["chunk"], t["continuation_only"]) for t in tr] == [(300004, False), (300031, True)]
    assert "continuation_only" in (out / "r4_to_read_extended.csv").read_text()
    assert "R3x" in sd["extended"]
    # the figure with the ladder panel
    assert A.main(["curated", "--stage-c", str(c), *base]) == 0
    import fig_passk

    fig_out = tmp_path / "fig" / "five"
    assert fig_passk.main(["--curated", str(out / "curated.json"), "--stage-d",
                           str(out / "stage_d.json"), "--ladder", str(out / "ladder.json"),
                           "--out", str(fig_out)]) == 0  # fmt: skip
    assert fig_out.with_suffix(".png").stat().st_size > 1000
    assert "Halving ladder" in (fig_out.parent / "five.caption.txt").read_text()
