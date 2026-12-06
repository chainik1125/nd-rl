"""Sample and score one full-K12 control on its frozen base-screen panels."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from base_screen import EVAL, QUOTAS, panel, sha256_file
from base_screen_score import CELLS, ingest, lean_version, provenance, report

ROOT = Path(__file__).resolve().parents[2]
SAMPLER = ROOT / "code/divergence/state_visit.py"
WEIGHTS = ROOT / "weights/stage1_best12_s0_b1200.pt"


def store(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def sample_command(checkpoint, raw, k, temperature, seed, device="cuda"):
    return [
        sys.executable,
        str(SAMPLER),
        "sample",
        "--ckpt",
        str(checkpoint),
        "--sets",
        "panel",
        "--out",
        str(raw),
        "--k",
        str(k),
        "--temperature",
        str(temperature),
        "--seed",
        str(seed),
        "--batch",
        "512",
        "--max_steps",
        "48",
        "--max_action",
        "256",
        "--device",
        device,
    ]


def run(model, out, uri):
    out.mkdir(parents=True, exist_ok=True)
    metadata = provenance(model, "full", WEIGHTS)
    lean_version()
    for index, (split, temperature) in enumerate(CELLS):
        _, hashes = panel(model, split)
        k = QUOTAS[split][1]
        seed = 610000 + 100 * int(model[1:]) + index
        name = f"{split}-T{temperature:.1f}"
        raw = out / f"{name}.jsonl"
        # Keep partial generations out of the durable run tree. Completed shards
        # carry an immutable config/receipt and can be rescored after an interruption.
        tmp = ROOT / f".{name}.partial"
        args = sample_command(WEIGHTS, tmp, k, temperature, seed)
        settings = dict(
            checkpoint_sha256=metadata["checkpoint_sha256"],
            split=split,
            model=model,
            temperature=temperature,
            k=k,
            seed=seed,
            sampler_sha256=sha256_file(SAMPLER),
            panel=hashes,
            batch=512,
            max_steps=48,
            max_action=256,
        )
        receipt = out / f"{name}.receipt.json"
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved != dict(settings=settings, raw_sha256=sha256_file(raw)):
                raise ValueError(f"Restored shard differs from its registered inputs: {name}")
        else:
            subprocess.run(
                args,
                check=True,
                env=dict(
                    os.environ,
                    DAN_FORK=str(ROOT / "fork"),
                    ND_PANEL_SET=str(EVAL / model / f"{split}.jsonl"),
                ),
            )
            tmp.replace(raw)
            store(receipt, dict(settings=settings, raw_sha256=sha256_file(raw)))
        with closing(sqlite3.connect(out / "readout.sqlite")) as db:
            ingest(db, metadata, split, temperature, raw)
            result = report(db)
        if not result["cells"][f"{split}/{temperature:.1f}"]["complete"]:
            raise RuntimeError(f"Incomplete sampled cell {name}")
        store(out / "report.json", result)
        store(out / "gates.json", result["control_gates"])
        metrics = out / "metrics.jsonl"
        pending = metrics.with_suffix(".tmp")
        with pending.open("w") as stream:
            for key, cell in result["cells"].items():
                if cell["complete"]:
                    record = dict(
                        cell=key,
                        counts=cell["counts"],
                        rates=cell["rates"],
                        pass_at_k=cell["pass_at_k"],
                        gate=result["control_gates"][key],
                    )
                    print(json.dumps(record), file=stream)
        pending.replace(metrics)
        subprocess.run(["hf", "buckets", "sync", str(out), uri, "--format", "quiet"], check=True)


if __name__ == "__main__":
    model, arm = os.environ["BASE_SCREEN_JOB"].split("-")
    if arm != "control":
        raise ValueError("Expected a full-K12 control job")
    run(model, Path(os.environ["BASE_SCREEN_OUT"]), os.environ["BASE_SCREEN_URI"])
