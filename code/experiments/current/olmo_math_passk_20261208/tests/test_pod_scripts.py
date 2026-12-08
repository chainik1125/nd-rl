"""The pod scripts end to end on small cases.

Syntax (bash -n; shellcheck when installed), the guards of math_job.sh, one real end-to-end job on
the dry run's fake vLLM (Dan's sample.py unchanged), the metrics wrapper, and math_pod.sh's
argument checks. The full scenario (queues, prefetch, stop / resume, two lanes, fetch) is
dryrun/run_dryrun.sh."""

import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

X = Path(__file__).resolve().parents[1]
POD = X / "pod"
DRY = X / "dryrun"
sys.path.insert(0, str(DRY / "stubs"))
DAN = Path("/scratch/cowifornia/nd-rl/olmo_elicit/ext/nd-takehome")
SCRIPTS = sorted(POD.glob("*.sh")) + [
    DRY / "run_dryrun.sh",
    DRY / "bin" / "ssh",
    DRY / "bin" / "rsync",
]


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_bash_syntax(script):
    subprocess.run(["bash", "-n", str(script)], check=True)


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
def test_shellcheck():
    r = subprocess.run(
        ["shellcheck", "-S", "warning", *map(str, SCRIPTS)], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout[-3000:]


def fake_pod(tmp_path):
    """A pod folder as math_setup.sh leaves it, with fake weights served by dryrun/bin/hf."""
    import fakehub

    mp, models, dan = tmp_path / "mp", tmp_path / "models", tmp_path / "dan"
    for d in (mp / "pod", mp / "problems", mp / "meta", models / "tok", dan / "olmo32"):
        d.mkdir(parents=True)
    for f in list(POD.glob("*.sh")) + list(POD.glob("*.py")):
        shutil.copy(f, mp / "pod" / f.name)
    shutil.copy(X / "budget.py", mp / "budget.py")
    for f in ("sample.py", "grade.py", "oi_math_utils.py"):
        (dan / "olmo32" / f).write_bytes(
            subprocess.run(
                ["git", "-C", str(DAN), "show", f"8e744a89:olmo32/{f}"],
                check=True,
                capture_output=True,
            ).stdout
        )
    probs = [
        {"pid": f"toy_{i}", "problem": f"What is {i} + {i}?", "answer": str(2 * i)}
        for i in range(1, 4)
    ]
    (mp / "problems" / "problems.jsonl").write_text("".join(json.dumps(p) + "\n" for p in probs))
    (mp / "problems" / "toy.pids").write_text("".join(p["pid"] + "\n" for p in probs))
    tb = fakehub.total_bytes()
    (mp / "checkpoints.csv").write_text(
        "name,code,repo,revision,step,commit,n_shards,weight_bytes,weights_digest\n"
        f"dpo,0,fake/Olmo-dpo,main,0,{'a' * 40},14,{tb},x\n"
    )
    (mp / "meta" / "gpu_status").write_text("GPU_OK 1\n")
    (models / "tok" / "tokenizer.json").write_text("{}")
    env = {
        "HOME": os.environ.get("HOME", "/tmp"),
        "PATH": f"{DRY / 'bin'}:{Path(sys.executable).parent}:/usr/bin:/bin",
        "MP_ROOT": str(mp),
        "MODELS_ROOT": str(models),
        "DAN_ROOT": str(dan),
        "PY": sys.executable,
        "PYTHONPATH": str(DRY / "stubs"),
        "HF_HOME": str(tmp_path / "hf"),
        "MP_DRYRUN": "1",
        "MAX_TOKENS": "400",
        "HB_SECONDS": "1",
        "PROGRESS_SECONDS": "1",
        "METRICS_SECONDS": "1",
        "FAKE_STEP_S": "0.005",
        "FAKE_LOAD_S": "0",
        "FAKE_DL_S": "0",
        "FAKE_PROBLEMS": str(mp / "problems" / "problems.jsonl"),
    }
    return mp, env


def job(env, *args, extra=None, timeout=120):
    e = dict(env, **(extra or {}))
    return subprocess.run(
        ["bash", str(Path(env["MP_ROOT"]) / "pod" / "math_job.sh"), *args],
        env=e,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.mark.skipif(not DAN.exists(), reason="no local clone of Dan's sampler")
def test_one_job_end_to_end_then_done_then_spec_guard(tmp_path):
    pytest.importorskip("numpy")
    mp, env = fake_pod(tmp_path)
    r = job(env, "A", "dpo", "problems/toy.pids", "4")
    assert r.returncode == 0, r.stdout + r.stderr
    od = mp / "out" / "A" / "dpo"
    c = json.loads((od / "count.json").read_text())
    assert c["complete"] and c["present"] == 12
    assert c["sampling"]["ok"] and (c["sampling"]["temperature"], c["sampling"]["top_p"]) == (
        1.0,
        1.0,
    )
    with gzip.open(od / "samples.jsonl.gz", "rt") as f:
        rows = [json.loads(ln) for ln in f]
    assert sorted(rows[0]) == [
        "chunk",
        "finish",
        "i",
        "ids",
        "job",
        "model",
        "n_tok",
        "pid",
        "rev",
        "stop_reason",
        "text",
    ]
    assert {r["job"] for r in rows} == {"A_dpo"} and {r["chunk"] for r in rows} == {
        100_000,
        100_001,
        100_002,
        100_003,
    }
    meta = json.loads((od / "meta.jsonl").read_text().splitlines()[-1])
    assert (
        meta["seed"] == 800_100_000
        and meta["chunk"] == 1
        and meta["temperature"] == 1.0
        and meta["top_p"] == 1.0
    )
    mets = [json.loads(ln) for ln in (od / "logs" / "metrics_a0.jsonl").read_text().splitlines()]
    assert mets[0]["event"] == "engine_ready" and mets[0]["llm_kwargs"]["max_num_seqs"] == 40
    assert mets[0]["llm_kwargs"]["generation_config"] == "vllm" and "num_preemptions" in mets[-1]
    assert (mp.parent / "models" / "dpo" / ".verified").exists()
    r = job(env, "A", "dpo", "problems/toy.pids", "4")
    assert r.returncode == 0 and "ALREADY_DONE" in r.stdout
    (od / "state" / "DONE").unlink()
    r = job(env, "A", "dpo", "problems/toy.pids", "5")
    assert r.returncode == 2 and "SPEC_REFUSED" in r.stdout


@pytest.mark.parametrize(
    "extra,args,needle",
    [
        (
            {"MP_DRYRUN": "0", "MAX_TOKENS": "100"},
            ("A", "dpo", "problems/toy.pids", "4"),
            "MAX_TOKENS must stay 32768",
        ),
        (
            {"TO_JOB": "60"},
            ("A", "dpo", "problems/toy.pids", "4"),
            "shorter than 2 x the projected",
        ),
        ({}, ("A", "s9999", "problems/toy.pids", "4"), "unknown checkpoint"),
        ({}, ("G", "dpo", "problems/toy.pids", "4"), "bad tag"),
        ({}, ("A", "dpo", "problems/nope.pids", "4"), "BAD_JOB"),
        (
            {"TENSOR_PARALLEL": "2", "GPUS": "0"},
            ("A", "dpo", "problems/toy.pids", "4"),
            "does not match",
        ),
    ],
)
def test_job_guards(tmp_path, extra, args, needle):
    mp, env = fake_pod(tmp_path)
    r = job(env, *args, extra=extra)
    assert r.returncode == 2 and needle in r.stdout + r.stderr, r.stdout + r.stderr
    assert not (mp / "out" / "A" / "dpo" / "samples.jsonl.gz").exists()


def test_job_refuses_without_setup_and_when_gpu_locked(tmp_path):
    import fcntl

    mp, env = fake_pod(tmp_path)
    (mp / "meta" / "gpu_status").write_text("GPU_BAD 1\n")
    r = job(env, "A", "dpo", "problems/toy.pids", "4")
    assert r.returncode == 3 and "NO_SETUP" in r.stdout
    (mp / "meta" / "gpu_status").write_text("GPU_OK 1\n")
    (mp / "locks").mkdir(exist_ok=True)
    with open(mp / "locks" / "gpu0.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = job(env, "A", "dpo", "problems/toy.pids", "4")
    assert r.returncode == 3 and "GPU_LOCKED" in r.stdout


def run_wrapper(tmp_path, body, expect=None):
    script = tmp_path / "fake_sample.py"
    script.write_text(body)
    log = tmp_path / "m.jsonl"
    cmd = [
        sys.executable,
        str(POD / "sample_metrics.py"),
        "--metrics-log",
        str(log),
        "--interval",
        "0.05",
    ]
    if expect:
        cmd += ["--expect-sha256", expect]
    r = subprocess.run(
        cmd + ["--", str(script), "--x", "1"],
        capture_output=True,
        text=True,
        timeout=60,
        env=dict(os.environ, PYTHONPATH=str(DRY / "stubs")),
    )
    return r, log


def test_metrics_wrapper_logs_and_passes_exit_code(tmp_path):
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "config.json").write_text("{}")
    (tmp_path / "w" / "a.safetensors").write_text("x")
    body = (
        f"import sys, time\nassert sys.argv[1:] == ['--x', '1']\nfrom vllm import LLM\n"
        f"llm = LLM(model={str(tmp_path / 'w')!r}, generation_config='vllm', seed=7, "
        "max_num_seqs=3, "
        f"max_model_len=10)\ntime.sleep(0.3)\nsys.exit(3)\n"
    )
    r, log = run_wrapper(tmp_path, body)
    assert r.returncode == 3, r.stdout + r.stderr
    recs = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert recs[0]["event"] == "engine_ready" and recs[0]["llm_kwargs"]["seed"] == 7
    assert len([x for x in recs if "num_preemptions" in x]) >= 3 and recs[-1].get("final") is True
    r, _ = run_wrapper(tmp_path, body, expect="0" * 64)
    assert r.returncode == 2 and "SAMPLER_SHA_MISMATCH" in r.stdout


def test_math_pod_alias_and_dry_run(tmp_path):
    mp_sh = str(POD / "math_pod.sh")
    r = subprocess.run(["bash", mp_sh, "status", "badalias"], capture_output=True, text=True)
    assert r.returncode == 2 and "alias must look like rp-" in r.stdout
    env = dict(os.environ, MP_DATA=str(tmp_path / "data"))
    r = subprocess.run(
        ["bash", mp_sh, "push", "rp-test", "--dry-run"], capture_output=True, text=True, env=env
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "+ ssh rp-test mkdir -p /workspace/mp" in r.stdout and "SCAN_OK" in r.stdout
    staged = {
        p.relative_to(tmp_path / "data" / "pod_stage" / "rp-test").as_posix()
        for p in (tmp_path / "data" / "pod_stage" / "rp-test").rglob("*")
        if p.is_file()
    }
    assert {
        "pod/math_job.sh",
        "pod/math_queue.sh",
        "budget.py",
        "checkpoints.csv",
        "problems/problems.jsonl",
    } <= staged
    assert not any(s.startswith(("tests/", "dryrun/")) for s in staged)
    r = subprocess.run(
        ["bash", mp_sh, "start", "rp-test", "A", "dpo", "/etc/passwd.pids", "4", "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert r.returncode == 2 and "must live in" in r.stderr


@pytest.mark.skipif(not DAN.exists(), reason="no local clone of Dan's sampler")
def test_stage_f_samples_at_eval_settings_and_others_cannot(tmp_path):
    pytest.importorskip("numpy")
    mp, env = fake_pod(tmp_path)
    pinned = (tmp_path / "dan" / "olmo32" / "sample.py").read_bytes()
    r = job(env, "F", "dpo", "problems/toy.pids", "2")
    assert r.returncode == 0, r.stdout + r.stderr
    od = mp / "out" / "F" / "dpo"
    c = json.loads((od / "count.json").read_text())
    assert c["complete"] and c["present"] == 6 and c["sampling"]["ok"]
    meta = json.loads((od / "meta.jsonl").read_text().splitlines()[-1])
    assert (meta["temperature"], meta["top_p"], meta["seed"]) == (0.6, 0.95, 800_500_000)
    assert "FAKE_SP temperature=0.6 top_p=0.95" in (od / "logs" / "sampler_a0.log").read_text()
    job_json = json.loads((od / "job.json").read_text())
    assert (job_json["sampling"], job_json["temperature"], job_json["top_p"]) == ("eval", 0.6, 0.95)
    assert (
        json.loads((od / "spec.json").read_text())["sampler_sha256"]
        == m_lib().EVAL_SAMPLE_PY_SHA256
    )
    assert (tmp_path / "dan" / "olmo32" / "sample.py").read_bytes() == pinned
    r = job(env, "A", "dpo", "problems/toy.pids", "2", extra={"SAMPLING": "eval"})
    assert r.returncode == 2 and "stage F only" in r.stdout
    r = job(env, "F", "s2300", "problems/toy.pids", "2", extra={"SAMPLING": "rl"})
    assert r.returncode == 2 and "stage F only" in r.stdout


def m_lib():
    sys.path.insert(0, str(POD))
    import math_lib

    return math_lib
