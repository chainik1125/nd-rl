"""pod/math_lib.py: gzip reading and repair, completeness count, pid lists, pinned specs,
projections and timeouts, weight claims across queues, the push scan, and the watchdog's alarm
lines."""

import gzip
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

X = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(X / "pod"))
import math_lib as m  # noqa: E402

DAN_SAMPLE = Path("/scratch/cowifornia/nd-rl/olmo_elicit/ext/nd-takehome/olmo32/sample.py")


def rows(n, pid="p1", chunk0=100_000, job="A_dpo", model="dpo"):
    return [
        {
            "pid": pid,
            "model": model,
            "rev": "main",
            "job": job,
            "chunk": chunk0 + j,
            "i": 0,
            "n_tok": 10 + j,
            "finish": "length" if j == 0 else "stop",
            "stop_reason": None,
            "text": f"t{j}",
            "ids": f"x{j}",
        }
        for j in range(n)
    ]


def write_gz(path, rs, mode="wt"):
    with gzip.open(path, mode) as f:
        for r in rs:
            f.write(json.dumps(r) + "\n")


def test_read_multi_member_and_cut_member(tmp_path):
    p = tmp_path / "s.jsonl.gz"
    write_gz(p, rows(3))
    write_gz(p, rows(2, pid="p2"), mode="at")  # sample.py appends one member per attempt
    got, info = m.read_gz_rows(p)
    assert len(got) == 5 and info == {"members": 2, "clean": True, "dropped": 0}
    raw = p.read_bytes()
    p.write_bytes(raw[:-12])  # a kill before the trailer of the last member
    got, info = m.read_gz_rows(p)
    assert not info["clean"] and 3 <= len(got) <= 5


def test_repair_makes_an_appendable_file_and_keeps_a_backup(tmp_path):
    p = tmp_path / "s.jsonl.gz"
    write_gz(p, rows(4))
    raw = p.read_bytes()
    p.write_bytes(raw[:-10])
    n_cut = len(m.read_gz_rows(p)[0])
    info = m.repair(p)
    assert info["rewritten"] and Path(info["backup"]).exists() and info["rows"] == n_cut
    write_gz(p, rows(2, pid="p9"), mode="at")
    got, info2 = m.read_gz_rows(p)
    assert info2["clean"] and len(got) == n_cut + 2
    assert m.repair(p)["rewritten"] is False  # a clean file is left alone


def test_repair_partial_line(tmp_path):
    p = tmp_path / "s.jsonl.gz"
    with gzip.open(p, "wt") as f:
        f.write(json.dumps(rows(1)[0]) + "\n" + '{"pid": "p1", "tru')
    info = m.repair(p)
    assert info["rewritten"] and info["rows"] == 1 and info["dropped"] == 1


@pytest.mark.skipif(not DAN_SAMPLE.exists(), reason="no local clone of Dan's sampler")
def test_dan_read_rows_sees_every_row_after_repair_and_append(tmp_path):
    pytest.importorskip("numpy")
    spec = importlib.util.spec_from_file_location("dan_sample", DAN_SAMPLE)
    dan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dan)
    p = tmp_path / "s.jsonl.gz"
    write_gz(p, rows(4))
    p.write_bytes(p.read_bytes()[:-10])
    m.repair(p)
    n = len(m.read_gz_rows(p)[0])
    write_gz(p, rows(3, pid="p2"), mode="at")
    assert len(dan.read_rows(str(p))) == n + 3


def test_count_complete_missing_duplicate_extra(tmp_path):
    p = tmp_path / "s.jsonl.gz"
    rs = rows(4, "p1") + rows(4, "p2")
    write_gz(p, rs)
    c = m.count(p, ["p1", "p2"], 4, 100_000, "A_dpo", "dpo")
    assert c["complete"] and c["present"] == 8 and c["cut_share"] == 0.25
    write_gz(p, rs[:7])
    c = m.count(p, ["p1", "p2"], 4, 100_000)
    assert not c["complete"] and c["missing"] == 1 and c["pids_short"] == ["p2"]
    write_gz(p, rs + rs[:1])
    assert m.count(p, ["p1", "p2"], 4, 100_000)["duplicates"] == 1
    write_gz(p, rs + rows(1, "p1", chunk0=200_000))
    c = m.count(p, ["p1", "p2"], 4, 100_000)
    assert c["extra"] == 1 and not c["complete"]
    write_gz(p, rs)
    assert not m.count(p, ["p1", "p2"], 4, 100_000, "C_dpo", "dpo")[
        "complete"
    ]  # rows of another job


def test_read_pids(tmp_path):
    probs = {"a": {"problem": "x"}, "b": {"problem": "y"}}
    f = tmp_path / "x.pids"
    f.write_text("# comment\na\n\nb  # trailing\n")
    assert m.read_pids(f, probs) == ["a", "b"]
    for bad in ("a\na\n", "a:3\n", "c\n", "\n", "a b/../c\n"):
        f.write_text(bad)
        if bad == "a b/../c\n":
            assert m.read_pids(f, probs) == ["a"]  # first token only
            continue
        with pytest.raises(ValueError):
            m.read_pids(f, probs)


def make_root(tmp_path, n=3):
    root = tmp_path / "mp"
    (root / "problems").mkdir(parents=True)
    (root / "problems" / "problems.jsonl").write_text(
        "".join(
            json.dumps({"pid": f"p{i}", "problem": f"q{i}", "answer": str(i)}) + "\n"
            for i in range(n)
        )
    )
    (root / "problems" / "t.pids").write_text("".join(f"p{i}\n" for i in range(n)))
    (root / "checkpoints.csv").write_text((X / "checkpoints.csv").read_text())
    return root


def test_job_env_and_pinned_spec(tmp_path):
    root = make_root(tmp_path)
    env = m.job_env(root, "C", "s0750", "problems/t.pids", 16, 1)
    assert (
        env["CK_CODE"] == 3
        and env["CHUNK0"] == 300_000
        and env["NPIDS"] == 3
        and env["REV"] == "step_0750"
    )
    assert env["TIMEOUT_S"] >= 2 * env["PROJECTED_S"]
    assert env["SAMPLE_SHA"] == m.SAMPLE_PY_SHA256
    out = tmp_path / "out"
    out.mkdir()
    m.pin_spec(out, env, 16)
    assert (out / "pids.spec").read_text() == "p0:16\np1:16\np2:16\n"
    m.pin_spec(out, env, 16)  # same job: fine
    with pytest.raises(ValueError, match="spec changed"):
        m.pin_spec(out, m.job_env(root, "C", "s0750", "problems/t.pids", 8, 1), 8)
    (root / "problems" / "t.pids").write_text("p0\np1\n")
    with pytest.raises(ValueError, match="spec changed"):
        m.pin_spec(out, m.job_env(root, "C", "s0750", "problems/t.pids", 16, 1), 16)
    with pytest.raises(ValueError):
        m.job_env(root, "C", "s9999", "problems/t.pids", 16, 1)
    with pytest.raises(ValueError):
        m.job_env(root, "C", "dpo", "problems/t.pids", 16, 3)


@pytest.mark.parametrize("n,k,tp", [(284, 4, 1), (60, 8, 1), (30, 16, 1), (30, 32, 2), (1, 1, 1)])
def test_timeout_never_below_twice_projection(n, k, tp):
    p = m.project(n, k, tp)
    assert p["timeout_s"] >= 2 * p["projected_s"] and p["overrun_s"] < p["timeout_s"]
    with pytest.raises(ValueError):
        m.check_timeout(2 * p["projected_s"] - 1, p)
    assert m.check_timeout(2 * p["projected_s"], p) == 2 * p["projected_s"]


def test_real_stage_a_job_validates():
    if not (X / "problems" / "all.pids").exists():
        pytest.skip("no problems/all.pids yet")
    env = m.job_env(X, "A", "s2300", "problems/all.pids", 4, 1)
    assert env["NPIDS"] > 200 and env["CHUNK0"] == 100_000 and env["COMMIT"].startswith("29884259")


def write_queue(root, name, lines, running=False, pid=None):
    q = root / "queues" / name
    (q / "state").mkdir(parents=True)
    (q / "queue.txt").write_text("".join(" ".join(ln) + "\n" for ln in lines))
    if running:
        (q / "state" / "RUNNING").write_text("x")
        (q / "state" / "pid").write_text(f"{pid or os.getpid()} 1 t {name}")


def test_needed_counts_only_running_queues_and_own_remaining_lines(tmp_path):
    root = tmp_path / "mp"
    write_queue(
        root, "q0", [("C", "s2300", "x.pids", "16"), ("C", "dpo", "x.pids", "16")], running=True
    )
    write_queue(root, "q1", [("D1", "dpo", "x.pids", "8")], running=True)
    write_queue(root, "qx", [("T2", "s0100", "x.pids", "1")])  # never started: no claim
    gone = subprocess.Popen(["true"])
    gone.wait()  # a pid whose process has ended: a RUNNING marker left by a dead queue
    write_queue(root, "qdead", [("T3", "s0500", "x.pids", "1")], running=True, pid=gone.pid)
    assert m.needed(root, "dpo", "q1", 1) == ["q0:2"]
    assert m.needed(root, "dpo", "q0", 1) == ["q0:2", "q1:1"]
    assert m.needed(root, "s0100") == [] and m.needed(root, "s0500") == []
    (root / "out" / "C" / "dpo" / "state").mkdir(parents=True)
    (root / "out" / "C" / "dpo" / "state" / "DONE").write_text("x")
    assert m.needed(root, "dpo", "q1", 1) == []


def test_scan_flags_sealed_secret_and_token_like(tmp_path):
    (tmp_path / "ok.txt").write_text("hello")
    assert m.scan(tmp_path) == []
    assert m.scan(X / "pod") == []  # the driver itself (its own regex sources do not match)
    for name, content in [
        ("textbook72.jsonl", "x"),
        ("a/test_13_20/x", "x"),
        ("id_ecdsa", "x"),
        (".env", "x"),
        ("x.txt", "token hf_" + "A" * 34),
        ("y.txt", "-----BEGIN OPENSSH PRIVATE KEY-----"),
    ]:
        d = tmp_path / "case"
        d.mkdir(exist_ok=True)
        for f in d.rglob("*"):
            if f.is_file():
                f.unlink()
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(content)
        assert m.scan(d), name


def test_watch_lines_report_but_never_act():
    prev = {
        "jobs": [{"job": "A/dpo", "state": "RUNNING"}],
        "queues": [{"queue": "q", "state": "RUNNING"}],
    }
    cur = {
        "jobs": [
            {
                "job": "A/dpo",
                "state": "RUNNING",
                "alive": True,
                "stall": True,
                "no_new_rows_s": 1300,
                "overrun": True,
                "elapsed_s": 99999,
                "heartbeat_age_s": 5,
            },
            {"job": "A/s2300", "state": "DONE", "marker": "rc=0"},
        ],
        "queues": [{"queue": "q", "state": "RUNNING", "alive": True}],
    }
    out = m.watch_lines(prev, cur)
    assert any(s.startswith("STALL A/dpo") for s in out) and any(
        s.startswith("OVERRUN A/dpo") for s in out
    )
    assert "DONE A/s2300: rc=0" in out and m.anything_running(cur)
    cur2 = {
        "jobs": [{"job": "A/dpo", "state": "FAILED", "marker": "rc=143 stopped"}],
        "queues": [{"queue": "q", "state": "STOPPED"}],
    }
    out2 = m.watch_lines(cur, cur2)
    assert (
        "FAILED A/dpo: rc=143 stopped" in out2
        and "QUEUE_STOPPED q" in out2
        and not m.anything_running(cur2)
    )


def test_job_progress_flags_stall_from_the_job_threshold(tmp_path):
    od = tmp_path / "out" / "A" / "dpo"
    (od / "state").mkdir(parents=True)
    (od / "logs").mkdir()
    now = time.time()
    (od / "job.json").write_text(
        json.dumps({"expected": 8, "start_t": now - 100, "overrun_s": 50, "stall_s": 30})
    )
    (od / "state" / "attempts.jsonl").write_text(
        json.dumps({"attempt": 0, "seed": 1, "rows_before": 2}) + "\n"
    )
    (od / "state" / "phase").write_text("sample")
    (od / "state" / "RUNNING").write_text("x")
    (od / "logs" / "metrics_a0.jsonl").write_text(
        json.dumps({"event": "engine_ready", "t": now - 90})
        + "\n"
        + json.dumps(
            {
                "t": now - 60,
                "num_preemptions": 3,
                "running": 4,
                "waiting": 0,
                "kv_cache_usage": 0.8,
                "generation_tokens": 1000,
                "request_success": 1,
            }
        )
        + "\n"
        + json.dumps(
            {
                "t": now - 1,
                "num_preemptions": 5,
                "running": 4,
                "waiting": 0,
                "kv_cache_usage": 0.9,
                "generation_tokens": 2180,
                "request_success": 3,
            }
        )
        + "\n"
    )
    write_gz(od / "samples.jsonl.gz", rows(2))
    os.utime(od / "samples.jsonl.gz", (now - 80, now - 80))
    p = m.job_progress(od, now)
    assert p["rows"] == 5 and p["preemptions"] == 5 and p["tok_s_recent"] == 20
    assert p["stall"] and p["overrun"] and p["phase"] == "sample"
    assert "FLAGS=STALL,OVERRUN" in m.fmt_progress(p)


def censor_case(tmp_path, fins, adds=6, snaps=(5, 15, 25, 35)):
    od = tmp_path / "job"
    (od / "logs").mkdir(parents=True)
    (od / "state").mkdir()
    ev = [{"e": "add", "rid": f"p1|{100_000 + i}", "t": 0.0} for i in range(adds)]
    ev += [{"e": "fin", "rid": f"p1|{100_000 + i}", "t": t, "n_tok": 5} for i, t in fins]
    (od / "logs" / "requests_a0.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
    mets = [{"event": "engine_ready", "t": 0.0}] + [{"t": t, "num_preemptions": 0} for t in snaps]
    mets.append(
        {"t": 99.0, "num_preemptions": 0, "final": True}
    )  # ignored: not a periodic snapshot
    (od / "logs" / "metrics_a0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in mets))
    write_gz(od / "samples.jsonl.gz", [r for r in rows(adds) if r["chunk"] - 100_000 in dict(fins)])
    return od


def test_censor_quarantines_draws_admitted_late_whatever_they_finished(tmp_path):
    # S = 2 slots: r0, r1 admitted at 0; r2 at the 1st completion (10), r3 at the 2nd (12)
    od = censor_case(tmp_path, [(0, 10.0), (1, 12.0), (2, 20.0), (3, 30.0)])
    # t_stop = 30, the last finish (not the last snapshot, 35): keep admitted <= 30 - 19 = 11
    c = m.censor(od, 0, tau=19.0, max_num_seqs=2)
    assert c["t_stop"] == 30 and c["quarantined"] == 1 and c["kept"] == 3
    assert c["quarantined_rids"] == ["p1|100003"]
    left = {r["chunk"] for r in m.read_gz_rows(od / "samples.jsonl.gz")[0]}
    assert left == {100_000, 100_001, 100_002}
    q = m.read_gz_rows(od / "quarantine_a0.jsonl.gz")[0]
    assert [r["chunk"] for r in q] == [100_003]
    assert m.censor(od, 0, tau=1.0, max_num_seqs=2) == c  # decided once, recorded in state/


def test_censor_keeps_everything_when_nothing_was_cut(tmp_path):
    od = censor_case(tmp_path, [(i, 10.0 + i) for i in range(6)])
    c = m.censor(od, 0, tau=1e9, max_num_seqs=2)
    assert c["quarantined"] == 0 and "nothing cut" in c["rule"]
    assert len(m.read_gz_rows(od / "samples.jsonl.gz")[0]) == 6


def test_censor_large_tau_quarantines_the_whole_interrupted_attempt(tmp_path):
    od = censor_case(tmp_path, [(0, 10.0), (1, 12.0)])
    c = m.censor(od, 0, tau=m.CENSOR_TAU_S, max_num_seqs=2)
    assert c["quarantined"] == 2 and m.read_gz_rows(od / "samples.jsonl.gz")[0] == []


def test_sampling_is_fixed_by_the_tag_and_eval_refused_elsewhere(tmp_path):
    assert m.sampling_for("F")["SAMPLING"] == "eval" and m.sampling_for("Fp1")["TEMPERATURE"] == 0.6
    assert m.sampling_for("F", "eval")["TOP_P"] == 0.95
    for tag in ("A", "B", "C", "D1", "D4p2", "E", "T0"):
        s = m.sampling_for(tag)
        assert (s["SAMPLING"], s["TEMPERATURE"], s["TOP_P"]) == ("rl", 1.0, 1.0)
        assert s["SAMPLE_SHA"] == m.SAMPLE_PY_SHA256
        with pytest.raises(ValueError, match="stage F only"):
            m.sampling_for(tag, "eval")
    with pytest.raises(ValueError, match="stage F only"):
        m.sampling_for("F", "rl")
    root = make_root(tmp_path)
    with pytest.raises(ValueError, match="stage F only"):
        m.job_env(root, "A", "s2300", "problems/t.pids", 4, 1, sampling="eval")
    env = m.job_env(root, "F", "s2300", "problems/t.pids", 16, 1)
    assert (env["SAMPLING"], env["TEMPERATURE"], env["TOP_P"]) == ("eval", 0.6, 0.95)
    assert env["SAMPLE_SHA"] == m.EVAL_SAMPLE_PY_SHA256 and env["CHUNK0"] == 500_000


@pytest.mark.skipif(not DAN_SAMPLE.exists(), reason="no local clone of Dan's sampler")
def test_eval_sampler_patch_changes_exactly_the_two_constants(tmp_path):
    import ast
    import subprocess as sp

    pinned = tmp_path / "sample.py"
    pinned.write_bytes(
        sp.run(
            ["git", "-C", str(DAN_SAMPLE.parents[1]), "show", "8e744a89:olmo32/sample.py"],
            check=True,
            capture_output=True,
        ).stdout
    )
    before = pinned.read_bytes()
    out = tmp_path / "sample_eval.py"
    assert m.make_eval_sampler(pinned, out) == m.EVAL_SAMPLE_PY_SHA256
    assert pinned.read_bytes() == before  # the pinned file is not written
    a, b = before.decode().split("\n"), out.read_text().split("\n")
    assert len(a) == len(b)
    assert [(x, y) for x, y in zip(a, b, strict=True) if x != y] == [
        ("TEMPERATURE = 1.0", "TEMPERATURE = 0.6"),
        ("TOP_P = 1.0", "TOP_P = 0.95"),
    ]
    consts = {
        t.targets[0].id: t.value.value
        for t in ast.parse(out.read_text()).body
        if isinstance(t, ast.Assign)
        and isinstance(t.targets[0], ast.Name)
        and isinstance(t.value, ast.Constant)
    }
    assert (
        consts["TEMPERATURE"] == 0.6 and consts["TOP_P"] == 0.95 and consts["MAX_TOKENS"] == 32768
    )
    bad = tmp_path / "tampered.py"
    bad.write_bytes(before.replace(b"MAX_TOKENS = 32768", b"MAX_TOKENS = 16384"))
    with pytest.raises(ValueError, match="not the pinned"):
        m.make_eval_sampler(bad, tmp_path / "x.py")
    with pytest.raises(ValueError, match="not the pinned"):
        m.make_eval_sampler(out, tmp_path / "y.py")  # patching twice is refused too
    assert not (tmp_path / "x.py").exists()


def test_sampling_evidence_checks_engines_and_meta(tmp_path):
    od = tmp_path / "job"
    (od / "logs").mkdir(parents=True)
    spec = {
        "sampling": "eval",
        "temperature": 0.6,
        "top_p": 0.95,
        "sampler_sha256": m.EVAL_SAMPLE_PY_SHA256,
    }
    (od / "logs" / "metrics_a0.jsonl").write_text(
        json.dumps({"event": "engine_ready", "sampler_sha256": m.EVAL_SAMPLE_PY_SHA256}) + "\n"
    )
    (od / "meta.jsonl").write_text(json.dumps({"temperature": 0.6, "top_p": 0.95}) + "\n")
    assert m.sampling_evidence(od, spec)["ok"]
    (od / "logs" / "metrics_a1.jsonl").write_text(
        json.dumps({"event": "engine_ready", "sampler_sha256": m.SAMPLE_PY_SHA256}) + "\n"
    )
    ev = m.sampling_evidence(od, spec)
    assert not ev["ok"] and ev["engines_checked"] == 2
    (od / "logs" / "metrics_a1.jsonl").unlink()
    with open(od / "meta.jsonl", "a") as f:
        f.write(json.dumps({"temperature": 1.0, "top_p": 1.0}) + "\n")
    assert not m.sampling_evidence(od, spec)["ok"]


def test_censor_after_an_engine_hang_uses_the_last_progress_not_the_last_snapshot(tmp_path):
    # the auditor's case (audit_scripts/driver/censor_hang.py): S = 2 slots, 4 requests; the two
    # short draws finish at 300 and 900, then the engine hangs at 1000 while the metrics thread
    # keeps writing until a kill at 20000. With the last snapshot as the stop, both short draws
    # would be kept; with the last progress (900) both are quarantined.
    od = tmp_path / "job"
    (od / "logs").mkdir(parents=True)
    (od / "state").mkdir()
    ev = [{"e": "add", "rid": f"p|{c}", "t": 0} for c in range(4)]
    ev += [{"e": "fin", "rid": "p|0", "t": 300, "n_tok": 2000}]
    ev += [{"e": "fin", "rid": "p|2", "t": 900, "n_tok": 3000}]
    (od / "logs" / "requests_a0.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
    mets = [{"event": "engine_ready", "t": 0}]
    mets += [{"t": t, "num_preemptions": 0} for t in range(60, 20001, 60)]
    (od / "logs" / "metrics_a0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in mets))
    write_gz(od / "samples.jsonl.gz", [{"pid": "p", "chunk": c, "i": 0} for c in (0, 2)])
    c = m.censor(od, 0, 2700, 2)
    assert c["t_stop"] == 900 and c["quarantined"] == 2 and c["kept"] == 0
    assert c["admitted_early_unfinished"] == 0
    assert m.read_gz_rows(od / "samples.jsonl.gz")[0] == []


def test_censor_stop_from_generation_tokens_and_early_unfinished_count(tmp_path):
    # generation_tokens stops rising after the snapshot at 120 (hang): T = 120 (the snapshot before
    # the last rise is 60, the last finish is 120). tau = 50: r0, r1 admitted at 0 <= 70 -> r0 kept;
    # r1 admitted early but never finished -> counted.
    od = tmp_path / "job"
    (od / "logs").mkdir(parents=True)
    (od / "state").mkdir()
    ev = [{"e": "add", "rid": f"p|{c}", "t": 0} for c in range(3)]
    ev += [{"e": "fin", "rid": "p|0", "t": 110, "n_tok": 5}]
    (od / "logs" / "requests_a0.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
    g = {60: 10, 120: 40, 180: 40, 240: 40, 300: 40}
    mets = [{"event": "engine_ready", "t": 0}]
    mets += [{"t": t, "num_preemptions": 0, "generation_tokens": v} for t, v in g.items()]
    (od / "logs" / "metrics_a0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in mets))
    write_gz(od / "samples.jsonl.gz", [{"pid": "p", "chunk": 0, "i": 0}])
    c = m.censor(od, 0, 50, 2)
    assert c["t_last_generation"] == 60 and c["t_last_finished"] == 110 and c["t_stop"] == 110
    assert c["kept"] == 1 and c["quarantined"] == 0 and c["admitted_early_unfinished"] == 1


def fake_models(tmp_path, gb_each=64.5):
    root, models = tmp_path / "mp", tmp_path / "models"
    (root / "out").mkdir(parents=True)
    models.mkdir()
    csv_p = tmp_path / "ck.csv"
    rows = ["name,code,repo,revision,step,commit,n_shards,weight_bytes,weights_digest"]
    for i, n in enumerate(("dpo", "s0100", "s0500", "s2300")):
        rows.append(f"{n},{i},r,main,0,{'a' * 40},14,{int(gb_each * 1e9)},x")
    csv_p.write_text("\n".join(rows) + "\n")
    return root, models, csv_p


def test_disk_claim_is_atomic_and_counts_claims(tmp_path):
    root, models, csv_p = fake_models(tmp_path)
    # 250 GB budget, 10 GB margin, 64.5 GB each: three fit (193.5 + 10 <= 250), the fourth does not
    for ck in ("dpo", "s0100", "s0500"):
        c = m.disk_claim(root, models, csv_p, ck, 250)
        assert c["ok"] and c["why"] == "claimed" and (models / ck).is_dir()
    c = m.disk_claim(root, models, csv_p, "s2300", 250)
    assert not c["ok"] and not (models / "s2300").exists() and c["used_gb"] == 193.5
    assert m.disk_claim(root, models, csv_p, "dpo", 1)["why"].startswith("already present")
    (models / "s0100").rmdir()  # a queue deleted finished weights: room again
    assert m.disk_claim(root, models, csv_p, "s2300", 250)["ok"]


def test_seed_guard_refuses_a_job_another_pod_ran(tmp_path):
    mp_data = tmp_path / "data"
    other = mp_data / "runs_rp-old" / "out" / "A" / "dpo"
    (other / "state").mkdir(parents=True)
    (other / "job.json").write_text("{}")
    (other / "state" / "attempts.jsonl").write_text(json.dumps({"attempt": 0, "seed": 1}) + "\n")
    own = mp_data / "runs_rp-new" / "out" / "B" / "dpo"
    own.mkdir(parents=True)
    (own / "job.json").write_text("{}")
    lines = [["A", "dpo", "problems/x.pids", "4"], ["B", "dpo", "problems/x.pids", "8"]]
    bad = m.seed_guard(mp_data, "rp-new", lines)
    assert len(bad) == 1 and bad[0].startswith("SEED_REUSE A/dpo") and "rp-old" in bad[0]
    assert m.seed_guard(mp_data, "rp-new", lines, pod_offset=1) == []  # an unused offset
    assert m.seed_guard(mp_data, "rp-old", lines[:1]) == []  # the same pod continues its attempts
    assert len(m.seed_guard(mp_data, "rp-old", lines[1:])) == 1  # B/dpo ran on rp-new
    with open(other / "state" / "attempts.jsonl", "a") as f:
        f.write(json.dumps({"attempt": 1, "seed": 2, "seed_pod_offset": 1}) + "\n")
    assert m.seed_guard(mp_data, "rp-new", lines, pod_offset=1)  # offset 1 is used there now
    s0, s1 = m.seed_for("A", 0, 0), m.seed_for("A", 0, 0, pod_offset=1)
    assert s1 - s0 == m.POD_OFFSET_STEP and m.seed_for("T99p9", 99, 99, 60) < 2**31
    with pytest.raises(ValueError):
        m.seed_for("A", 0, 0, pod_offset=61)
