"""Train all three holdouts and measure the frozen development screen before any RL."""

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from base_screen_control import ROOT, sample_command, store
from base_screen_score import lean_version
from build_chain_recovery import read_rows, sha256_file
from three_step_gate import decision, score

INPUT = ROOT / "inputs"


def eligible(strata, full):
    checks = {"rare_triple": strata["target"]["hits"] <= 5}
    if strata["target"]["attempts"] != 2048:
        raise ValueError("Incomplete target readout")
    for label in ("forward", "left"):
        if strata[label]["attempts"] != 1024 or full[label]["attempts"] != 1024:
            raise ValueError("Incomplete component readout")
        for measure in ("hits", "valid"):
            checks[f"{label}_{measure}"] = 5 * strata[label][measure] >= 4 * full[label][measure]
    return dict(checks=checks, passed=all(checks.values()), strata=strata)


def completed(folder, expected):
    receipt = folder / "files.json"
    if not receipt.exists():
        return False
    hashes = json.loads(receipt.read_text())
    if not expected <= set(hashes) or any(
        not (folder / n).resolve().is_relative_to(folder.resolve()) or sha256_file(folder / n) != h
        for n, h in hashes.items()
    ):
        raise ValueError(f"Invalid restored stage: {folder.name}")
    return True


def publish(stage, dest):
    dest.mkdir(parents=True, exist_ok=True)
    files = {str(p.relative_to(stage)): sha256_file(p) for p in stage.rglob("*") if p.is_file()}
    for n in files:
        (dest / n).parent.mkdir(parents=True, exist_ok=True)
        (stage / n).replace(dest / n)
    store(dest / "files.json", files)


def sync(out):
    subprocess.run(
        ["hf", "buckets", "sync", str(out), os.environ["BASE_SCREEN_URI"], "--format", "quiet"],
        check=True,
    )


def run(out):
    cfg = json.loads((INPUT / "gate.json").read_text())
    pool = json.loads((INPUT / "pool.json").read_text())
    control = json.loads((INPUT / "control.json").read_text())
    if set(control["seeds"]) != {"0", "1", "2"} or not all(
        s["passed"] for s in control["seeds"].values()
    ):
        raise ValueError("Exposed gate has not passed for all seeds")
    panel = INPUT / "dev.jsonl"
    for n, h in cfg["inputs"].items():
        if sha256_file(INPUT / n) != h:
            raise ValueError(f"Development input differs: {n}")
    book = list(read_rows(panel))
    groups = list(read_rows(INPUT / "groups.jsonl"))
    version = lean_version()
    binding = {
        name: sha256_file(INPUT / name) for name in ("gate.json", "pool.json", "control.json")
    }
    out.mkdir(parents=True, exist_ok=True)
    if (out / "binding.json").exists() and json.loads(
        (out / "binding.json").read_text()
    ) != binding:
        raise ValueError("Restored outputs belong to different inputs")
    store(out / "binding.json", binding)
    results = {}
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        data = work / "train.jsonl"
        with gzip.open(INPUT / "train.jsonl.gz", "rb") as src, data.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if sha256_file(data) != pool["pool_sha256"]:
            raise ValueError("Wrong training pool")
        for seed, steps in enumerate(pool["updates"]):
            folder = out / f"s{seed}"
            ckpts = folder / "ckpts"
            if not completed(ckpts, {"stage1.pt", "stage1.pt.exposure.json", "metrics.jsonl"}):
                stage = work / f"train-s{seed}"
                stage.mkdir()
                env = dict(
                    os.environ,
                    ND_RUN_ID=f"three-step-recovery-1-s{seed}",
                    ND_ARM="holdout",
                    ND_SEED=str(seed),
                    ND_GIT_SHA=cfg["fork_pin"],
                    ND_REGISTRY_DIR=str(stage / "registry"),
                )
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        Path(__file__).with_name("train_driver.py"),
                        "three-step-train",
                        "--recipe",
                        "best",
                        "--mode",
                        "lean_staten",
                        "--cap",
                        "12",
                        "--seed",
                        str(seed),
                        "--best_steps",
                        str(steps),
                        "--data",
                        data,
                        "--heldout",
                        ROOT / "fork/data/heldout.jsonl",
                        "--out",
                        stage / "stage1.pt",
                    ],
                    check=True,
                    cwd=ROOT,
                    env=env,
                )
                publish(stage, ckpts)
                sync(out)
            checkpoint = ckpts / "stage1.pt"
            audit = json.loads((ckpts / "stage1.pt.exposure.json").read_text())
            if any(
                audit[k] != v
                for k, v in dict(
                    seed=seed,
                    updates=steps,
                    checkpoint_sha256=sha256_file(checkpoint),
                    encoded_sha256=pool["encoded_sha256"],
                    pool_sha256=pool["pool_sha256"],
                    loader_skipped=0,
                    training_rows_with_written_match=0,
                    omitted_consumer_presentations=0,
                ).items()
            ):
                raise ValueError(f"Seed {seed} training audit failed")
            readout = folder / "dev"
            if not completed(readout, {"counts.json", "verdicts.jsonl.gz", "attempts.jsonl.gz"}):
                stage = work / f"dev-s{seed}"
                stage.mkdir()
                raw = stage / "attempts.jsonl"
                cmd = sample_command(
                    checkpoint, raw, cfg["k"], cfg["temperature"], cfg["sampling_seed"]
                )
                cmd[cmd.index("--batch") + 1] = str(cfg["batch"])
                subprocess.run(
                    cmd, env=dict(os.environ, ND_PANEL_SET=str(panel.resolve())), check=True
                )
                counts = score(raw, book, stage, cfg["k"])
                store(stage / "counts.json", counts)
                with (
                    raw.open("rb") as src,
                    gzip.open(stage / "attempts.jsonl.gz", "wb", compresslevel=1) as dst,
                ):
                    shutil.copyfileobj(src, dst)
                raw.unlink()
                publish(stage, readout)
            strata = decision(json.loads((readout / "counts.json").read_text()), groups)["strata"]
            results[str(seed)] = eligible(strata, control["seeds"][str(seed)]["strata"])
            store(folder / "screen.json", results[str(seed)])
            sync(out)
    store(
        out / "decision.json",
        dict(
            seeds=results, lean=version, eligible_for_rl=all(r["passed"] for r in results.values())
        ),
    )
    files = [
        p
        for p in out.rglob("*")
        if p.is_file()
        and p.name not in ("outputs.json", "worker.log")
        and not p.name.startswith("exit-")
    ]
    store(out / "outputs.json", {str(p.relative_to(out)): sha256_file(p) for p in files})


if __name__ == "__main__":
    run(Path(os.environ["BASE_SCREEN_OUT"]))
