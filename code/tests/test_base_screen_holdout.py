"""Exercise publication, retries, screening stops and sequencing without renting a pod."""

import gzip
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "strategy-decomposition"
sys.path[:0] = [str(HERE), str(HERE / "runpod")]
import base_screen_campaign as campaign  # noqa: E402
import base_screen_holdout as worker  # noqa: E402
from base_screen import RETAINED, sha256_file  # noqa: E402
from base_screen_score import provenance  # noqa: E402


def test_checkpoint_is_published_as_a_unit_and_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    spec = json.loads((worker.EXPERIMENT / "training-manifest.json").read_text())["models"]["m02"]
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs/train.jsonl.gz").write_bytes(gzip.compress(b"fixture"))
    calls = []

    def train(args, *, env, check):
        assert args[3:5] == ["screen-train", "m02"]
        assert args[args.index("--best_steps") + 1] == "23951"
        assert "--init" not in args and env["ND_OFFLINE"] == "1"
        assert Path(args[args.index("--data") + 1]).read_bytes() == b"fixture"
        path = args[-1]
        path.write_bytes(b"model")
        worker.store(
            Path(f"{path}.exposure.json"),
            dict(
                model="m02",
                checkpoint_sha256=sha256_file(path),
                updates=23951,
                loader_skipped=0,
                pool_sha256=spec["pool_sha256"],
                encoded_sha256=spec["encoded_sha256"],
                training_rows_with_written_match=0,
                omitted_consumer_presentations=0,
            ),
        )
        calls.append("training")

    monkeypatch.setattr(worker.subprocess, "run", train)
    monkeypatch.setattr(worker, "sync", lambda *args: calls.append("sync"))
    out = tmp_path / "out"
    out.mkdir()
    for i in range(2):
        work = tmp_path / str(i)
        work.mkdir()
        ck, meta = worker.checkpoint("m02", out, "uri", work)
        assert meta == provenance("m02", "holdout", ck)
    assert calls == ["training", "sync", "sync"]
    ck.write_bytes(b"bad")
    with pytest.raises(ValueError, match="exposure"):
        worker.checkpoint("m02", out, "uri", work)
    assert calls.count("training") == 1


@pytest.mark.parametrize(
    "terminal,expected", [("discovery", 3), ("confirmation/0.8", 4), ("last", 5)]
)
def test_worker_screening_order(tmp_path, monkeypatch, terminal, expected):
    visited = []
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(worker, "lean_version", lambda: "fixture")

    def control(model, uri, work):
        worker.store(work / "paired-control.json", {})
        return {}

    monkeypatch.setattr(worker, "paired_control", control)
    monkeypatch.setattr(worker, "checkpoint", lambda *args: ("ckpt", {}))
    monkeypatch.setattr(worker, "sync", lambda *a: None)

    def readout(model, ckpt, meta, index, out, work):
        visited.append(worker.CELLS[index])
        return {}

    monkeypatch.setattr(worker, "readout", readout)

    def result(*args):
        if len(visited) >= {"discovery": 2, "confirmation/0.8": 4, "last": 5}[terminal]:
            return {"status": "qualifying" if terminal == "last" else "failed"}
        return {"status": "incomplete"}

    monkeypatch.setattr(worker, "decision", result)
    worker.run("m02", tmp_path / "out", "uri")
    assert visited == worker.CELLS[:expected]
    assert json.loads((tmp_path / "out/decision.json").read_text())["status"] != "incomplete"


def test_campaign_controls_before_train_and_publishes_interim(tmp_path, monkeypatch):
    reg = json.loads(campaign.BUNDLES.read_text())
    assert [len(p) for p in reg] == [9, 14]
    assert set().union(*reg) == set(RETAINED)
    monkeypatch.setattr(campaign.supervisor, "configure", lambda *a: None)
    monkeypatch.setattr(campaign.supervisor, "ART", tmp_path)
    monkeypatch.setattr(campaign.supervisor, "LOCAL", tmp_path)
    calls = []

    def job(mode, model, arm, digest):
        calls.append((model, arm))
        if arm == "control":
            folder = tmp_path / "jobs" / f"{model}-control"
            folder.mkdir(parents=True)
            (folder / "report.json").write_text("{}")
        return {"id": model}

    monkeypatch.setattr(campaign, "ensure_job", job)
    monkeypatch.setattr(
        campaign, "completed_result", lambda m, *a: ["low sensitivity"] if m == "m03" else []
    )
    monkeypatch.setattr(campaign, "verify_training", lambda *a: {"status": "failed"})
    monkeypatch.setattr(
        campaign.supervisor, "hf_bucket", lambda *a: calls.append(("publish", "table"))
    )
    campaign.campaign("run")
    expected = []
    for part in reg:
        expected += [(m, "control") for m in part]
        expected += [(m, "train") for m in part if m != "m03"]
        expected.append(("publish", "table"))
    assert calls == expected
    assert json.loads((tmp_path / "part-1-screen.json").read_text())["m03"]["status"] == "deferred"
