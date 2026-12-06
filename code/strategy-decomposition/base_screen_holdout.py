"""Train one registered Stage-1 holdout, then screen its frozen checkpoint."""

import gzip
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from base_screen import EVAL, EXPERIMENT, QUOTAS, load_registry, panel, sha256_file
from base_screen_control import ROOT, SAMPLER, sample_command, store
from base_screen_score import (
    CELLS,
    FULL_SEED0,
    control_gates,
    decision,
    ingest,
    lean_version,
    provenance,
    report,
)

HERE = Path(__file__).resolve().parent


def sync(out, uri):
    subprocess.run(["hf", "buckets", "sync", str(out), uri, "--format", "quiet"], check=True)


def paired_control(model, uri, work):
    path = work / "paired-control.json"
    base, job = uri.rsplit("/", 1)
    if job != f"{model}-train":
        raise ValueError("Unexpected holdout run location")
    subprocess.run(
        [
            "hf",
            "buckets",
            "cp",
            f"{base}/{model}-control/report.json",
            str(path),
            "--format",
            "quiet",
        ],
        check=True,
    )
    full = json.loads(path.read_text())
    if (full["model"], full["arm"], full["checkpoint_sha256"], full["splits"]) != (
        model,
        "full",
        FULL_SEED0,
        load_registry()[model]["splits"],
    ) or any(g["status"] != "passed" for g in control_gates(full).values()):
        raise ValueError("The paired full-K12 control is incomplete or insensitive")
    return full


def checkpoint(model, out, uri, work):
    final = out / "ckpts"
    name = "stage1.pt"
    if not final.exists():
        staging = work / "ckpts"
        staging.mkdir()
        pool = work / "train.jsonl"
        with gzip.open(ROOT / "inputs/train.jsonl.gz", "rb") as src, pool.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        pin = json.loads((HERE / "pinned/MANIFEST.json").read_text())["source"]["git_head"]
        env = dict(
            os.environ,
            DAN_FORK=str(ROOT / "fork"),
            ND_OFFLINE="1",
            ND_RUN_ID=f"base-screen-1-{model}",
            ND_ARM="holdout",
            ND_SEED="0",
            ND_GIT_SHA=pin,
            ND_REGISTRY_DIR=str(staging / "registry"),
        )
        subprocess.run(
            [
                sys.executable,
                "-u",
                HERE / "train_driver.py",
                "screen-train",
                model,
                "--recipe",
                "best",
                "--mode",
                "lean_staten",
                "--cap",
                "12",
                "--best_steps",
                "23951",
                "--seed",
                "0",
                "--data",
                pool,
                "--heldout",
                ROOT / "fork/data/heldout.jsonl",
                "--out",
                staging / name,
            ],
            env=env,
            check=True,
        )
        provenance(model, "holdout", staging / name)
        staging.rename(final)
    metadata = provenance(model, "holdout", final / name)
    sync(out, uri)
    return final / name, metadata


def readout(model, checkpoint_path, metadata, index, out, work):
    split, temperature = CELLS[index]
    _, hashes = panel(model, split)
    seed = 610000 + 100 * int(model[1:]) + index
    k = QUOTAS[split][1]
    name = f"{split}-T{temperature:.1f}"
    raw, receipt = out / f"{name}.jsonl", out / f"{name}.receipt.json"
    settings = dict(
        model=model,
        arm="holdout",
        checkpoint_sha256=metadata["checkpoint_sha256"],
        exposure_sha256=metadata["exposure_sha256"],
        panel=hashes,
        seed=seed,
        split=split,
        temperature=temperature,
        k=k,
        batch=512,
        max_steps=48,
        max_action=256,
        sampler_sha256=sha256_file(SAMPLER),
    )
    if receipt.exists():
        if json.loads(receipt.read_text()) != dict(settings=settings, raw_sha256=sha256_file(raw)):
            raise ValueError(f"Restored shard conflicts with the registered settings: {name}")
    else:
        tmp = work / f"{name}.partial"
        subprocess.run(
            sample_command(checkpoint_path, tmp, k, temperature, seed),
            check=True,
            env=dict(
                os.environ,
                DAN_FORK=str(ROOT / "fork"),
                ND_PANEL_SET=str(EVAL / model / f"{split}.jsonl"),
            ),
        )
        if raw.exists() and sha256_file(raw) != sha256_file(tmp):
            raise ValueError(f"Unreceipted shard differs from its replay: {name}")
        tmp.replace(raw)
        store(receipt, dict(settings=settings, raw_sha256=sha256_file(raw)))
    with closing(sqlite3.connect(out / "readout.sqlite")) as db:
        ingest(db, metadata, split, temperature, raw)
        result = report(db)
    if not result["cells"][f"{split}/{temperature:.1f}"]["complete"]:
        raise ValueError(f"Incomplete {name}")
    return result


def run(model, out, uri):
    lean_version()
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        work = Path(directory)
        full = paired_control(model, uri, work)
        full_hash = sha256_file(work / "paired-control.json")
        config = dict(
            model=model,
            control_report_sha256=full_hash,
            pool=json.loads((EXPERIMENT / "training-manifest.json").read_text())["models"][model][
                "pool_sha256"
            ],
            updates=23951,
            seed=0,
        )
        config_path = out / "config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError("Restored holdout has different inputs")
        store(config_path, config)
        ckpt, meta = checkpoint(model, out, uri, work)
        for index, (split, _) in enumerate(CELLS):
            scored = readout(model, ckpt, meta, index, out, work)
            outcome = decision(scored, full)
            store(out / "report.json", scored)
            store(out / "decision.json", outcome)
            sync(out, uri)
            # Always measure both omitted K12 and retained component skills.
            later_shards = any(
                (out / f"{s}-T{t:.1f}.receipt.json").exists() for s, t in CELLS[index + 1 :]
            )
            if (
                split in ("retained", "confirmation")
                and outcome["status"] != "incomplete"
                and not later_shards
            ):
                return
        raise RuntimeError("Finished all readouts without a terminal screening decision")


if __name__ == "__main__":
    model, arm = os.environ["BASE_SCREEN_JOB"].split("-")
    if arm != "train":
        raise ValueError("Expected a holdout training job")
    run(model, Path(os.environ["BASE_SCREEN_OUT"]), os.environ["BASE_SCREEN_URI"])
