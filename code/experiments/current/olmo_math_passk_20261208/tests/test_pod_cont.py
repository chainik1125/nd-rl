"""Amendments 2 and 3 on the pod side: ladder tags run as ordinary jobs, weight holds, and the
continuation of cut draws (math_cont.sh / math_cont.py) on the dry run's fake vLLM, with Dan's
sample.py unchanged (its prompt_ids() builds the prompts)."""

import base64
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

X = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(X / "tests"))
sys.path.insert(0, str(X / "pod"))
import math_lib as m  # noqa: E402
from test_pod_scripts import DAN, fake_pod, job  # noqa: E402

needs_dan = pytest.mark.skipif(not DAN.exists(), reason="no local clone of Dan's sampler")
NOW = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
BUDGET = {"BUDGET_LIMIT": "390", "PRICE": "10.58", "POD_CREATED": NOW, "MAX_MODEL_LEN": "1000"}


def cont(env, *args, extra=None, timeout=120):
    e = {**env, **BUDGET, **(extra or {})}
    return subprocess.run(["bash", str(Path(env["MP_ROOT"]) / "pod" / "math_cont.sh"), *args],
                          env=e, capture_output=True, text=True, timeout=timeout)  # fmt: skip


def rows(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(ln) for ln in f]


def ids(s):
    import numpy as np

    return np.frombuffer(base64.b64decode(s), dtype=np.int32).tolist()


def test_holds_are_needed_and_released(tmp_path):
    root = tmp_path / "mp"
    assert m.needed(root, "s0100") == [] and m.holds(root) == []
    assert m.hold(root, "add", ["s0100", "s0500"]) == ["s0100", "s0500"]
    assert m.hold(root, "add", ["s0100"]) == ["s0100", "s0500"]
    assert m.needed(root, "s0100") == ["hold"] and m.needed(root, "s0750") == []
    assert m.hold(root, "release", ["s0100"]) == ["s0500"]
    assert m.needed(root, "s0100") == [] and m.needed(root, "s0500") == ["hold"]
    with pytest.raises(ValueError):
        m.hold(root, "add", ["../x"])


def test_budget_rule_arithmetic():
    t0 = "2026-12-08T20:44:15Z"
    import calendar

    start = calendar.timegm(time.strptime(t0, "%Y-%m-%dT%H:%M:%SZ"))
    # 30 h of pod time ($317.40) + 418 draws x 15,000 tokens at 450 tok/s + 15 min ($42.6)
    r = m.cont_budget(418, t0, 10.58, 390, now=start + 30 * 3600)
    assert r["spent"] == pytest.approx(317.4) and r["hours"] == pytest.approx(4.12, abs=0.01)
    assert r["ok"] and r["total"] == pytest.approx(317.4 + 4.12 * 10.58, abs=0.2)
    r = m.cont_budget(418, t0, 10.58, 390, now=start + 33 * 3600)
    assert not r["ok"]
    assert m.cont_budget(0, t0, 10.58, 390, now=start + 36 * 3600)["cost"] == 0


@needs_dan
def test_ladder_tag_runs_as_an_ordinary_job(tmp_path):
    pytest.importorskip("numpy")
    mp, env = fake_pod(tmp_path)
    r = job(env, "L1", "dpo", "problems/toy.pids", "2")
    assert r.returncode == 0, r.stdout + r.stderr
    rs = rows(mp / "out" / "L1" / "dpo" / "samples.jsonl.gz")
    assert {x["chunk"] for x in rs} == {6_100_000, 6_100_001} and {x["job"] for x in rs} == {
        "L1_dpo"
    }
    meta = json.loads((mp / "out" / "L1" / "dpo" / "meta.jsonl").read_text().splitlines()[-1])
    assert meta["seed"] == 806_100_000
    r = job(env, "XA", "dpo", "problems/toy.pids", "2")
    assert r.returncode == 2 and "math_cont.sh runs it" in r.stdout


@needs_dan
def test_continuation_end_to_end(tmp_path):
    pytest.importorskip("numpy")
    mp, env = fake_pod(tmp_path)
    r = job(env, "A", "dpo", "problems/toy.pids", "6", extra={"FAKE_P_CUT": "0.5"})
    assert r.returncode == 0, r.stdout + r.stderr
    src = rows(mp / "out" / "A" / "dpo" / "samples.jsonl.gz")
    cut = {(x["pid"], x["chunk"]): x for x in src if x["finish"] == "length"}
    assert 3 <= len(cut) < len(src)
    # refused without the budget settings; declined above the limit (nothing started)
    r = subprocess.run(["bash", str(mp / "pod" / "math_cont.sh"), "XA", "dpo", "problems/toy.pids",
                        "0"], env=env, capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 2 and "needs BUDGET_LIMIT" in r.stdout
    r = cont(env, "XA", "dpo", "problems/toy.pids", "0", extra={"BUDGET_LIMIT": "0.01"})
    od = mp / "out" / "XA" / "dpo"
    assert r.returncode == 7 and "DECLINED_BUDGET" in r.stdout, r.stdout + r.stderr
    assert (od / "state" / "DECLINED").exists() and not (od / "state" / "RUNNING").exists()
    assert m.job_progress(od)["state"] == "DECLINED"
    # the real run
    r = cont(env, "XA", "dpo", "problems/toy.pids", "0", extra={"FAKE_P_CUT": "0.3"})
    assert r.returncode == 0, r.stdout + r.stderr + (od / "logs" / "job.log").read_text()
    assert not (od / "state" / "DECLINED").exists()
    c = json.loads((od / "count.json").read_text())
    assert c["complete"] and c["expected"] == c["present"] == len(cut) and c["sampling"]["ok"]
    out = rows(od / "samples.jsonl.gz")
    fins = {x["finish"] for x in out}
    assert fins == {"stop", "length"}, fins  # one finishes, one fills the context
    for x in out:
        s = cut[(x["pid"], x["chunk"])]
        assert x["job"] == "XA_dpo" and x["src_job"] == "A_dpo" and x["i"] == s["i"] == 0
        assert x["n_prev"] == s["n_tok"] == 400 and x["text_prev_ok"]
        assert x["text"] == s["text"] + "".join(map(chr, ids(x["ids_cont"])))
        assert x["n_tok"] == 400 + x["n_cont"] and x["n_ctx"] == x["n_prompt"] + x["n_tok"]
        assert x["max_tokens"] == 1000 - 8 - x["n_prompt"] - 400
        if x["finish"] == "length":
            assert x["n_cont"] == x["max_tokens"] and x["n_ctx"] == 992
        else:
            assert "</think>" in x["text"][len(s["text"]) :]
    meta = json.loads((od / "meta.jsonl").read_text().splitlines()[-1])
    assert meta["seed"] == 800_910_000 and meta["max_model_len"] == 1000
    assert (meta["temperature"], meta["top_p"], meta["echo_mismatch"]) == (1.0, 1.0, 0)
    mets = [json.loads(ln) for ln in (od / "logs" / "metrics_a0.jsonl").read_text().splitlines()]
    assert mets[0]["llm_kwargs"]["max_model_len"] == 1000
    assert mets[0]["llm_kwargs"]["max_num_seqs"] == 16
    spec = json.loads((od / "spec.json").read_text())
    assert spec["kind"] == "continuation" and spec["n_cut"] == len(cut)
    assert spec["sources"][0]["job"] == "A/dpo" and spec["prompt_sampler_sha256"] == (
        m.SAMPLE_PY_SHA256
    )
    # graded as any samples file; checked by math_check (continuation checks)
    sys.path.insert(0, str(X / "pod"))
    import math_check

    ok, msgs = math_check.check_roots([mp / "out"])
    assert ok, msgs
    assert "continuation_problems=0" in msgs[0]
    r = cont(env, "XA", "dpo", "problems/toy.pids", "0")
    assert r.returncode == 0 and "ALREADY_DONE" in r.stdout


@needs_dan
def test_continuation_refuses_a_row_whose_ids_do_not_give_its_text(tmp_path):
    pytest.importorskip("numpy")
    mp, env = fake_pod(tmp_path)
    r = job(env, "A", "dpo", "problems/toy.pids", "4", extra={"FAKE_P_CUT": "0.5"})
    assert r.returncode == 0, r.stdout + r.stderr
    p = mp / "out" / "A" / "dpo" / "samples.jsonl.gz"
    rs = rows(p)
    k = next(i for i, x in enumerate(rs) if x["finish"] == "length")
    rs[k]["text"] = rs[k]["text"][:-1] + "#"
    with gzip.open(p, "wt") as f:
        f.write("".join(json.dumps(x) + "\n" for x in rs))
    r = cont(env, "XA", "dpo", "problems/toy.pids", "0")
    od = mp / "out" / "XA" / "dpo"
    log = (od / "logs" / "sampler_a0.log").read_text()
    assert r.returncode == 2 and "does not reproduce the stored text" in log, r.stdout + log
    assert not (od / "samples.jsonl.gz").exists() and (od / "state" / "FAILED").exists()


@needs_dan
def test_continuation_needs_finished_sources(tmp_path):
    pytest.importorskip("numpy")
    mp, env = fake_pod(tmp_path)
    r = cont(env, "XC", "dpo", "problems/toy.pids", "0")
    assert r.returncode == 2 and "no source jobs" in r.stdout
    r = job(env, "C", "dpo", "problems/toy.pids", "2")
    assert r.returncode == 0
    (mp / "out" / "C" / "dpo" / "state" / "DONE").unlink()
    r = cont(env, "XC", "dpo", "problems/toy.pids", "0")
    assert r.returncode == 2 and "is not DONE" in r.stdout


@needs_dan
def test_amendment_4_rounds_as_parts_then_xe_continues_them_all(tmp_path):
    """E, Ep1, Ep2 on the same pid list with 2, 2 and 4 draws (stand-ins for 32, 32, 64), Ep1 on
    a subset: each its own job with its own chunks and seed; math_check accepts them; XE
    continues the cut draws of every E-family job of the checkpoint in one job."""
    pytest.importorskip("numpy")
    mp, env = fake_pod(tmp_path)
    (mp / "problems" / "sub.pids").write_text("toy_1\ntoy_3\n")
    cut = {"FAKE_P_CUT": "0.5"}
    for tag, pf, k in (("E", "toy", 2), ("Ep1", "sub", 2), ("Ep2", "sub", 4)):
        r = job(env, tag, "dpo", f"problems/{pf}.pids", str(k), extra=cut)
        assert r.returncode == 0, r.stdout + r.stderr
    got = {t: rows(mp / "out" / t / "dpo" / "samples.jsonl.gz") for t in ("E", "Ep1", "Ep2")}
    assert {x["chunk"] for x in got["E"]} == {400_000, 400_001}
    assert {x["chunk"] for x in got["Ep2"]} == {420_000, 420_001, 420_002, 420_003}
    assert {x["pid"] for x in got["Ep1"]} == {"toy_1", "toy_3"} and len(got["Ep2"]) == 8
    seeds = [json.loads((mp / "out" / t / "dpo" / "meta.jsonl").read_text().splitlines()[-1])
             ["seed"] for t in ("E", "Ep1", "Ep2")]  # fmt: skip
    assert seeds == [800_400_000, 800_410_000, 800_420_000]
    sys.path.insert(0, str(X / "pod"))
    import math_check

    ok, msgs = math_check.check_roots([mp / "out"])
    assert ok, msgs
    n_cut = sum(x["finish"] == "length" for t in got for x in got[t])
    assert n_cut >= 2
    r = cont(env, "XE", "dpo", "problems/toy.pids", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    spec = json.loads((mp / "out" / "XE" / "dpo" / "spec.json").read_text())
    assert [x["job"] for x in spec["sources"]] == ["E/dpo", "Ep1/dpo", "Ep2/dpo"]
    assert spec["n_cut"] == n_cut
    out = rows(mp / "out" / "XE" / "dpo" / "samples.jsonl.gz")
    assert sorted(x["src_job"] for x in out) == sorted(
        f"{t}_dpo" for t in got for x in got[t] if x["finish"] == "length"
    )
    ok, msgs = math_check.check_roots([mp / "out"])
    assert ok, msgs


def test_queue_lines_accept_continuations(tmp_path):
    mp, env = fake_pod(tmp_path)
    qf = tmp_path / "q.txt"
    qf.write_text("XA dpo problems/toy.pids 0\nL1 dpo problems/toy.pids 32\n")
    assert m.validate_queue(qf, mp) == [["XA", "dpo", "problems/toy.pids", "0"],
                                        ["L1", "dpo", "problems/toy.pids", "32"]]  # fmt: skip
    qf.write_text("XA dpo problems/toy.pids 5\n")
    with pytest.raises(ValueError, match="must be 0"):
        m.validate_queue(qf, mp)
