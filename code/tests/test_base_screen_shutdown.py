"""Exercise the base-screen shutdown path without renting or addressing a real pod."""

import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "strategy-decomposition/runpod"))
import base_screen_worker as worker
import chain_choice_launch as supervisor


@pytest.mark.parametrize(
    "case,expected",
    [
        ("success", 0),
        ("job_error", 1),
        ("deadline", 124),
        ("staging_timeout", 124),
        ("sync_error", 1),
        ("receipt_error", 1),
        ("signal", 1),
    ],
)
@pytest.mark.parametrize(
    "run_id,job", [("base-screen-1", "m03-control"), ("three-step-recovery-1", "exposed")]
)
def test_worker_syncs_and_deletes_its_pod(tmp_path, monkeypatch, case, expected, run_id, job):
    pod = "owned-pod"
    monkeypatch.setattr(worker, "RUN", run_id)
    monkeypatch.setattr(worker, "BUCKET", f"hf://buckets/fixture/{run_id}")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    def stub(name, script):
        path = bin_dir / name
        path.write_text("#!/bin/sh\n" + script)
        path.chmod(0o755)

    stub("sha256sum", "exit 0\n")
    stub(
        "hf",
        """echo "$2" >> "$EVENTS"
if [ "$2" = sync ]; then
    [ "$CASE" != sync_error ] || exit 7
    if [ -f "$3/result" ]; then cp "$3/result" "$SAVED/result"; fi
else
    [ "$CASE" != receipt_error ] || exit 8
    cp "$3" "$SAVED/receipt"
fi
""",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("EVENTS", str(tmp_path / "events"))
    monkeypatch.setenv("SAVED", str(tmp_path))
    monkeypatch.setenv("CASE", case)
    monkeypatch.setenv("RUNPOD_POD_ID", pod)
    monkeypatch.setenv("RUNPOD_API_KEY", "fixture")
    monkeypatch.setenv("HF_TOKEN", "fixture")
    bundle = tmp_path / "bundle"
    setup = bundle / "code/strategy-decomposition/runpod/setup.sh"
    setup.parent.mkdir(parents=True)
    setup.write_text("exit 0\n")
    path = bundle / f"inputs/jobs/{job}.sh"
    path.parent.mkdir(parents=True)
    path.write_text("""echo started > "$BASE_SCREEN_OUT/result"
case "$CASE" in
    job_error) exit 9 ;;
    deadline) exec sleep 60 ;;
    signal) kill -TERM "$PPID"; exec sleep 60 ;;
esac
""")
    if case != "staging_timeout":
        (bundle / "bundle.ready").touch()

    def delete(p, k):
        assert (p, k) == (pod, "fixture")
        with (tmp_path / "events").open("a") as stream:
            stream.write("delete\n")

    monkeypatch.setattr(worker, "delete_self", delete)
    original = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    seconds = {"deadline": 0.5, "staging_timeout": 0}.get(case, 10)
    try:
        if case == "receipt_error":
            with pytest.raises(subprocess.CalledProcessError):
                worker.run(job, pod, time.time() + worker.FINALIZE_SECONDS + seconds, 0, tmp_path)
        else:
            assert (
                worker.run(job, pod, time.time() + worker.FINALIZE_SECONDS + seconds, 0, tmp_path)
                == expected
            )
    finally:
        for s, handler in original.items():
            signal.signal(s, handler)
    events = (tmp_path / "events").read_text().splitlines()
    if case == "sync_error":
        assert events == ["sync", "sync", "sync", "delete"]
    else:
        assert events == ["sync", "cp", "delete"]
        if case != "receipt_error":
            assert json.loads((tmp_path / "receipt").read_text()) == dict(
                job=job, pod=pod, exit=expected
            )
        if case != "staging_timeout":
            assert (tmp_path / "result").read_text() == "started\n"


def test_rejects_wrong_pod_before_cleanup(monkeypatch):
    monkeypatch.setenv("RUNPOD_POD_ID", "different-pod")
    monkeypatch.setattr(worker, "delete_self", lambda *args: pytest.fail("unexpected deletion"))
    with pytest.raises(ValueError, match="identity"):
        worker.run("m03-control", "owned-pod", 0, False)


@pytest.mark.parametrize("remote_error", [False, True])
@pytest.mark.parametrize(
    "run_id,experiment,job,hours,usd",
    [
        ("base-screen-1", "base-strategy-screen", "m03-control", 54, 135),
        ("m14-reliability-1", "m14-strategy-reliability", "paired", 4, 10),
        ("three-step-recovery-1", "three-step-recovery", "exposed", 12, 30),
    ],
)
def test_supervisor_confirms_termination_on_worker_loss(
    tmp_path, monkeypatch, remote_error, run_id, experiment, job, hours, usd
):
    pod = "owned-pod"
    bundle = tmp_path / "bundle.tar"
    with tarfile.open(bundle, "w") as files:
        for name in (
            "SHA256SUMS",
            "code/strategy-decomposition/runpod/setup.sh",
            f"inputs/jobs/{job}.sh",
        ):
            member = tarfile.TarInfo(name)
            member.size = 1
            files.addfile(member, io.BytesIO(b"x"))
    # configure() selects process-wide CLI defaults; restore them for other campaigns' tests.
    for attr in ("RUN", "BUCKET", "ART", "LEDGER", "LOCAL", "CAP_HOURS", "CAP_USD"):
        monkeypatch.setattr(supervisor, attr, getattr(supervisor, attr))
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    monkeypatch.setattr(supervisor.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(supervisor, "append_spend", lambda *a: None)
    monkeypatch.setattr(supervisor.time, "sleep", lambda _: None)
    state = {}
    calls = []

    def cli(*args, **kwargs):
        calls.append(args[:2])
        if args[:2] == ("gpu", "list"):
            return [{"gpuId": "gpu", "securePricePerHr": 2}]
        if args[:2] == ("pod", "create"):
            state.update(id=pod, name=args[args.index("--name") + 1])
            return state.copy()
        assert args[2] == pod
        if args[:2] == ("pod", "get"):
            return dict(state) if state else supervisor.NOT_FOUND
        assert args[:2] == ("pod", "delete")
        state.clear()

    monkeypatch.setattr(supervisor, "cli", cli)

    def remote(rec, runs, bundle, retry):
        assert rec["job"] == job and rec["id"] == pod and not retry
        if remote_error:
            raise TimeoutError("boot or worker unreachable")

    monkeypatch.setattr(supervisor, "run_remote", remote)

    def pull():
        dst = supervisor.LOCAL / "jobs" / job / f"exit-{pod}.json"
        dst.parent.mkdir(parents=True)
        dst.write_text(json.dumps(dict(job=job, pod=pod, exit=0)))

    monkeypatch.setattr(supervisor, "pull", pull)
    monkeypatch.setattr(supervisor, "hf_bucket", lambda *args: None)
    args = SimpleNamespace(
        command="run",
        run_id=run_id,
        experiment=experiment,
        max_hours=hours,
        max_usd=usd,
        max_hourly_rate=2,
        gpu="gpu",
        retry=False,
        bundle=bundle,
        job=job,
    )
    if remote_error:
        with pytest.raises(TimeoutError):
            supervisor.main(args)
    else:
        supervisor.main(args)
    assert calls[-3:] == [("pod", "get"), ("pod", "delete"), ("pod", "get")]
    record = json.loads(supervisor.LEDGER.read_text())[0]
    assert record["end"] >= record["start"] and bool(record.get("completed")) != remote_error
    assert record["deadline"] <= record["start"] + hours * 3600
    assert supervisor.BUCKET.endswith(f"/strategy-decomposition/{run_id}")


def test_guard_is_armed_before_bundle_transfer(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle.tar"
    bundle.write_bytes(b"fixture")
    rec = dict(
        id="owned", job="m03-control", deadline=int(time.time() + 600), rate=2, bundle="digest"
    )
    info = dict(costPerHr=1, ssh=dict(ip="127.0.0.1", port=22))
    states = iter([info, None])
    monkeypatch.setattr(supervisor, "current", lambda rec: next(states))
    monkeypatch.setattr(supervisor, "save", lambda runs: None)
    monkeypatch.setattr(supervisor, "cli", lambda *a: info["ssh"])
    commands = []

    def remote(argv, deadline, **kw):
        commands.append((argv[-1], kw["stdin"].read() if "stdin" in kw else None))

    monkeypatch.setattr(supervisor, "timed", remote)
    supervisor.run_remote(rec, [rec], bundle, False)
    assert "nohup python3 ../guard.py m03-control owned" in commands[0][0]
    assert commands[0][1] == Path(worker.__file__).read_bytes()
    assert "sha256sum -c" in commands[1][0] and commands[1][1] == b"fixture"
    assert commands[2][0] == "touch /workspace/base-screen/bundle/bundle.ready"


@pytest.mark.parametrize("responses", [(503, 204), (404,), (503, 503, 503)])
def test_self_delete_retries_and_uses_only_owned_id(monkeypatch, responses):
    seen = []

    def request(req, timeout):
        assert req.method == "DELETE" and req.full_url == "https://api.runpod.io/v2/pods/owned"
        assert req.get_header("Authorization") == "Bearer fixture" and timeout > 0
        code = responses[len(seen)]
        seen.append(code)
        if code >= 400:
            raise worker.urllib.error.HTTPError(req.full_url, code, "fixture", None, None)
        return io.BytesIO()

    monkeypatch.setattr(worker.urllib.request, "urlopen", request)
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    if responses[-1] == 503:
        with pytest.raises(RuntimeError, match="unconfirmed"):
            worker.delete_self("owned", "fixture")
    else:
        worker.delete_self("owned", "fixture")
    assert tuple(seen) == responses


def test_private_bucket_token_scoped_to_hf_child(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    (tmp_path / ".env").write_text(
        "export HF_TOKEN='fixture-repo' # private bucket\nUNRELATED_FIXTURE=other\n"
    )
    calls = []
    monkeypatch.setattr(supervisor.subprocess, "run", lambda argv, **kw: calls.append((argv, kw)))
    supervisor.hf_bucket("ls", "cyu-later/nd-figures")
    assert calls[-1][1]["env"]["HF_TOKEN"] == "fixture-repo"
    assert "UNRELATED_FIXTURE" not in calls[-1][1]["env"]
    assert "fixture-repo" not in calls[-1][0]
    assert "HF_TOKEN" not in os.environ
    monkeypatch.setenv("HF_TOKEN", "fixture-explicit")
    supervisor.hf_bucket("ls", "cyu-later/nd-figures")
    assert calls[-1][1]["env"]["HF_TOKEN"] == "fixture-explicit"


def test_secure_a100_catalog_selection():
    pcie = "NVIDIA A100 80GB PCIe"
    sxm = "NVIDIA A100-SXM4-80GB"
    candidates = (pcie, sxm)
    direct = dict(id=pcie, secure=True, availability="LOW", price={"secure": 2.09})
    legacy = dict(gpuId=sxm, securePricePerHr="2.19", secureCloud=True, available=True)
    assert supervisor.secure_gpu_quote({"gpus": [direct, legacy]}, candidates, 2.50) == (pcie, 2.09)
    assert supervisor.secure_gpu_quote([legacy], candidates, 2.50) == (sxm, 2.19)
    assert supervisor.secure_gpu_quote(
        [dict(direct, availability="NONE"), legacy], candidates, 2.50
    ) == (sxm, 2.19)
    with pytest.raises(ValueError, match="no positive secure hourly quote.*2.60/h exceeds ceiling"):
        supervisor.secure_gpu_quote(
            [dict(direct, price={"community": 1.19}), dict(legacy, securePricePerHr=2.60)],
            candidates,
            2.50,
        )
    with pytest.raises(ValueError, match="absent from available inventory"):
        supervisor.secure_gpu_quote([], candidates, 2.50)
