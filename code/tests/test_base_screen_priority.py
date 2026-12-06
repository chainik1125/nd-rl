"""Verify the control queue's restart and launch behavior without creating pods."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "strategy-decomposition/runpod"))
import base_screen_priority as queue


@pytest.mark.parametrize("failed_worker", [False, True])
def test_launch_or_resume_only_unfinished_control(tmp_path, monkeypatch, failed_worker, capsys):
    digest = hashlib.sha256(b"bundle").hexdigest()
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps(dict(m03=digest, m02=digest)))
    monkeypatch.setattr(queue, "REGISTRY", registry)
    monkeypatch.setattr(queue.supervisor, "configure", lambda *args: None)
    monkeypatch.setattr(queue.supervisor, "ART", tmp_path)
    ledger = tmp_path / "launcher.json"
    monkeypatch.setattr(queue.supervisor, "LEDGER", ledger)
    m03 = dict(job="m03-control", completed=True, bundle=digest, end=1)
    m02 = dict(job="m02-control", bundle=digest, end=1)
    ledger.write_text(json.dumps([m03, m02] if failed_worker else [m03]))
    (tmp_path / "m02-control-v2.tar").write_bytes(b"bundle")
    calls = []

    def launch(args, check):
        assert check
        if args[-1] == "pull":
            calls.append("pull")
            return
        assert args[args.index("--job") + 1] == "m02-control"
        assert ("--retry" in args) == failed_worker
        calls.append("run")
        ledger.write_text(json.dumps([m03, dict(m02, completed=True)]))

    monkeypatch.setattr(queue.subprocess, "run", launch)
    monkeypatch.setattr(queue.supervisor, "screen_receipt", lambda rec: 1)
    monkeypatch.setattr(
        queue,
        "control_result",
        lambda model, rec, local: ["low sensitivity"] if model == "m03" else [],
    )
    queue.main("run")
    queue.main("run")
    assert calls == (["pull", "run"] if failed_worker else ["run"])
    assert "m02-control: eligible to train" in capsys.readouterr().out
