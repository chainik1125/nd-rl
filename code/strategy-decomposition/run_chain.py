"""Run one paired chain-recovery seed serially. Use the runpod wrapper for unattended runs.

The control arm is Dan's historical best-cap12 run: its Stage-1 checkpoint and eight T1 ladder
checkpoints come from `inputs/control/` (packed by runpod/bundle.py with `control.json`) and are
only read on the panel. The holdout arm is trained here on the dropped-chain pool, `--best_steps`
equal to the control's realised Stage-1 steps, then laddered with the frozen clean replay.
"""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from encoder import verify_manifest
from panel_report import compare
from score import verdict
from train_driver import write_json

HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parent / "divergence" / "state_visit.py"
K = 128  # panel samples per problem at every checkpoint (decided 2026-11-29)
# Live attempts per sampler wave. Dan's state_sample.py documents that a batch-size change is a
# sampling re-draw, never a correctness change (NOISE_FLOOR.md). On a 44 GB A40 the ladder's own
# value of 2048 ran out of memory at round 3 and the panel readout at 1024 reached 42 GB by round
# 3: proofs lengthen as the ladder trains, and the KV caches and attention mask grow with them
# (cr-k12drop-1, 2026-11-29/30). Halving both leaves about a factor of two of headroom.
# Overridable per pod: an 80 GB card can keep the ladder at Dan's 2048 (CHAIN_LADDER_BATCH=2048).
PANEL_BATCH = int(os.getenv("CHAIN_PANEL_BATCH", "512"))
LADDER_BATCH = int(os.getenv("CHAIN_LADDER_BATCH", "1024"))
ROUNDS = 8


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sync_results(out):
    if dest := os.environ.get("CHAIN_RESULTS_URI"):
        subprocess.run(["hf", "buckets", "sync", str(out), dest, "--format", "quiet"], check=True)


def verify_inputs(inputs, seed):
    manifest = json.loads((inputs / "manifest.json").read_text())
    files = manifest["files"]
    expected = {
        name: files[name]["sha256"]
        for name in ("holdout_k12.jsonl.gz", f"replay_s{seed}.jsonl", "panel.jsonl")
    }
    expected["train_k12.jsonl.gz"] = manifest["inputs"]["k12"]["sha256"]
    for name, wanted in expected.items():
        if digest(inputs / name) != wanted:
            raise ValueError(f"input hash mismatch: {name}")
    if verify_manifest():
        raise ValueError("encoder hash mismatch")
    return expected


def control_arm(inputs, seed):
    """Dan's checkpoints for this seed from inputs/control/control.json, hashes verified.

    -> dict(stage1=path, steps=int, sha256={name: digest}, rounds={r: dict(path, trained, updates,
    training_rollouts, mix_rl_records, secs)}).
    """
    folder = inputs / "control"
    meta = json.loads((folder / "control.json").read_text())["seeds"][str(seed)]
    hashes = {}

    def checked(entry):
        path = folder / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"control checkpoint hash mismatch: {entry['file']}")
        hashes[entry["file"]] = entry["sha256"]
        return path

    stage1 = checked(meta["stage1"])
    rounds = {}
    for r in range(1, ROUNDS + 1):
        entry = meta["rounds"][str(r)]
        rounds[r] = dict(
            path=checked(entry),
            trained=entry["trained"],
            updates=entry["updates"],
            training_rollouts=entry["training_rollouts"],
            mix_rl_records=entry["mix_rl_records"],
            secs=entry["secs"],
        )
    return dict(stage1=stage1, steps=meta["stage1"]["steps"], sha256=hashes, rounds=rounds)


def unpack(path, cache):
    cache.mkdir(exist_ok=True)
    dest = cache / (digest(path) + ".jsonl")
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=cache) as stage:
            tmp = Path(stage) / "pool.jsonl"
            with gzip.open(path, "rb") as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            tmp.replace(dest)
    return dest


def gate(full, holdout):
    if full == 0:
        return "zero full baseline"
    if holdout >= 0.8 * full:
        return "already at threshold"
    if holdout == 0:
        return "zero holdout rate"
    return "continue"


def workflow(args):
    fork, inputs, out = args.fork.resolve(), args.inputs.resolve(), args.out.resolve()
    seed = args.seed
    replay = inputs / f"replay_s{seed}.jsonl"
    panel = inputs / "panel.jsonl"
    control = control_arm(inputs, seed)
    # Which arms this process runs. The experiment's arms are fixed by --replay-only
    # (configuration); --arms lets a second pod take the replay-only control in parallel.
    arms = getattr(args, "arms", None) or (
        ["holdout", "full", "replay"] if args.replay_only else ["holdout", "full"]
    )
    config = {
        "seed": seed,
        "inputs": verify_inputs(inputs, seed),
        "control": control["sha256"],
        "control_stage1_steps": control["steps"],
        "panel_k": K,
        "replay_only": args.replay_only,
        "panel_seed": 1000,
    }
    # Provenance of this worker run, not configuration: a resume from a rebuilt bundle or on a
    # differently priced GPU continues the same experiment, so these fields are kept per run.
    provenance = {
        "hourly_rate_usd": args.hourly_rate,
        "bundle_sha256": os.getenv("CHAIN_BUNDLE_SHA256"),
        "panel_batch": PANEL_BATCH,
        "ladder_batch": LADDER_BATCH,
        "arms": arms,
    }
    cfg = out / "config.json"
    runs = []
    if cfg.exists():
        prior = json.loads(cfg.read_text())
        runs = prior.pop("runs", [{k: prior[k] for k in provenance if k in prior}])
        for k in provenance:
            prior.pop(k, None)
        if prior != config:
            raise ValueError("output directory belongs to another configuration")
    write_json(cfg, {**config, **provenance, "runs": [*runs, provenance]})
    registry = out / "registry"
    registry.mkdir(exist_ok=True)
    os.environ.update(
        DAN_FORK=str(fork),
        ND_OFFLINE="1",
        ND_REGISTRY_DIR=str(registry),
        ND_PANEL_SET=str(panel),
        ND_RUN_ID=f"chain-recovery-s{seed}",
        LEAN_GATE_LOG=str(out / "lean_gate.jsonl"),
    )
    ckpts = out / "ckpts"
    ckpts.mkdir(exist_ok=True)
    log = out / "commands.jsonl"
    gpu_seconds = {}
    if log.exists():
        for line in log.read_text().splitlines():
            event = json.loads(line)
            if "elapsed_seconds" in event:
                arm = event["arm"]
                gpu_seconds[arm] = gpu_seconds.get(arm, 0.0) + event["elapsed_seconds"]

    def run(script, *argv, stdout=None):
        cmd = [sys.executable, str(script), *map(str, argv)]
        with log.open("a") as f:
            print(json.dumps({"time": time.time(), "argv": cmd}), file=f)
        start = time.monotonic()
        try:
            subprocess.run(cmd, cwd=fork, check=True, stdout=stdout)
        finally:
            arm = os.environ["ND_ARM"]
            elapsed = time.monotonic() - start
            gpu_seconds[arm] = gpu_seconds.get(arm, 0.0) + elapsed
            with log.open("a") as f:
                print(
                    json.dumps(
                        {
                            "end_time": time.time(),
                            "elapsed_seconds": elapsed,
                            "arm": arm,
                            "command": str(script),
                        }
                    ),
                    file=f,
                )

    def report(arm, r, checkpoint, cumulative, updates):
        stem = f"panel_{arm}_s{seed}_r{r}"
        report_path = out / f"{stem}.summary.json"
        if not report_path.exists():
            roll = out / f"{stem}.jsonl"
            run(
                SAMPLE,
                "sample",
                "--ckpt",
                checkpoint,
                "--sets",
                "panel",
                "--k",
                K,
                "--temperature",
                1,
                "--seed",
                1000,
                "--batch",
                PANEL_BATCH,
                "--max_action",
                256,
                "--max_steps",
                48,
                "--device",
                "cuda",
                "--out",
                roll,
            )
            run(SAMPLE, "lean", "--in", roll, "--out", str(roll) + ".lean.json")
            tmp = report_path.with_suffix(".tmp")
            with tmp.open("w") as f:
                run(
                    HERE / "panel_report.py",
                    "score",
                    "--panel",
                    panel,
                    "--rollout",
                    roll,
                    "--checkpoint",
                    checkpoint,
                    "--arm",
                    arm,
                    "--seed",
                    seed,
                    "--round",
                    r,
                    "--training-rollouts",
                    cumulative,
                    "--updates",
                    updates,
                    "--k",
                    K,
                    stdout=f,
                )
            tmp.replace(report_path)
        if json.loads(report_path.read_text())["checkpoint_sha256"] != digest(checkpoint):
            raise ValueError(f"saved panel report belongs to a different checkpoint: {report_path}")
        return report_path

    def exposure(ck):
        return Path(str(ck) + ".exposure.json")

    metrics_path = out / "metrics.jsonl"
    previous_metrics = (
        [json.loads(line) for line in metrics_path.read_text().splitlines()]
        if metrics_path.exists()
        else []
    )
    metrics = {(row["arm"], row["round"]): row for row in previous_metrics}

    def record_metrics(**row):
        key = (row["arm"], row["round"])
        if key not in metrics:
            hours = gpu_seconds.get(row["arm"], 0.0) / 3600
            row["timed_command_gpu_hours"] = hours
            row["estimated_command_cost_usd"] = (
                None if args.hourly_rate is None else hours * args.hourly_rate
            )
            metrics[key] = row
        tmp = metrics_path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(item) + "\n" for item in metrics.values()))
        tmp.replace(metrics_path)

    reports = []
    base = {}

    # Control round zero: Dan's Stage-1 checkpoint, read on the panel, no training.
    os.environ["ND_ARM"] = "full"
    rp = report("full", 0, control["stage1"], 0, control["steps"])
    reports.append(rp)
    base["full"] = (
        control["stage1"],
        control["steps"],
        json.loads(rp.read_text())["rates"]["pooled"]["strategy_rate"],
    )
    record_metrics(
        arm="full",
        round=0,
        training_attempts=0,
        updates=control["steps"],
        exposure={"source": "historical Stage-1 (Dan's best-cap12)", "steps": control["steps"]},
        panel=rp.name,
    )
    sync_results(out)

    # Holdout Stage-1 on the dropped-chain pool, same schedule length as the control.
    os.environ["ND_ARM"] = "holdout"
    ck = ckpts / f"stage1_holdout_s{seed}.pt"
    if not exposure(ck).exists():
        run(
            HERE / "train_driver.py",
            "train",
            "--recipe",
            "best",
            "--mode",
            "lean_staten",
            "--cap",
            12,
            "--best_steps",
            control["steps"],
            "--seed",
            seed,
            "--data",
            unpack(inputs / "holdout_k12.jsonl.gz", inputs / "unpacked"),
            "--heldout",
            fork / "data/heldout.jsonl",
            "--out",
            ck,
        )
    exposure_counts = json.loads(exposure(ck).read_text())
    if exposure_counts.get("chain_consumer_presentations", 0):
        raise ValueError("holdout training presented a chain consumer")
    stage_updates = exposure_counts["updates"]
    rp = report("holdout", 0, ck, 0, stage_updates)
    reports.append(rp)
    base["holdout"] = (
        ck,
        stage_updates,
        json.loads(rp.read_text())["rates"]["pooled"]["strategy_rate"],
    )
    record_metrics(
        arm="holdout",
        round=0,
        training_attempts=0,
        updates=stage_updates,
        exposure=exposure_counts,
        panel=rp.name,
    )
    sync_results(out)

    decision = gate(base["full"][2], base["holdout"][2])
    write_json(
        out / "gate.json",
        {
            "decision": decision,
            "full": base["full"][2],
            "holdout": base["holdout"][2],
            "weak_full_baseline": base["full"][2] < 0.1,
        },
    )
    # Holdout ladder first (primary trajectory), then Dan's ladder checkpoints read on the panel,
    # then the replay-only control.
    for arm in arms:
        if decision != "continue":
            break
        os.environ["ND_ARM"] = arm
        ck, updates, _ = base["holdout" if arm == "replay" else arm]
        attempts = 0
        name = f"cr_T1_{arm}_s{seed}"
        work = out / "ladder" / name
        for r in range(1, ROUNDS + 1):
            previous = ck
            if arm == "full":
                info = control["rounds"][r]
                ck = info["path"]
                trained = info["trained"]
                attempts = info["training_rollouts"]
                accepted = discovered = None
                counts = {
                    "updates": info["updates"],
                    "source": "historical T1 ladder (Dan's la_T1_best12)",
                    "mix_rl_records": info["mix_rl_records"],
                    "secs": info["secs"],
                }
                updates += counts["updates"]
                rp = report(arm, r, ck, attempts, updates)
                reports.append(rp)
                record_metrics(
                    arm=arm,
                    round=r,
                    training_attempts=attempts,
                    updates=updates,
                    accepted_cumulative=accepted,
                    new_distinct_qualifying_proofs=discovered,
                    exposure=counts,
                    panel=rp.name,
                )
                sync_results(out)
                continue
            ck = ckpts / f"{name}_r{r}.pt"
            assumed = False
            if arm == "replay":
                # Match realized updates, including a skipped holdout round.
                holdout_stats = metrics_by_round(out, seed, r)
                trained = holdout_stats["mix_rl_records"] > 0
                assumed = holdout_stats.get("assumed_trained", False)
                if trained and not exposure(ck).exists():
                    run(
                        HERE / "train_driver.py",
                        "train",
                        "--data",
                        replay,
                        "--init",
                        previous,
                        "--steps",
                        600,
                        "--lr",
                        "3e-4",
                        "--min_lr",
                        "3e-5",
                        "--warmup",
                        50,
                        "--cap",
                        0,
                        "--recs",
                        128,
                        "--seed",
                        seed,
                        "--out",
                        ck,
                    )
                accepted = discovered = 0
            else:
                if not (work / f"rng_{r}.json").exists():
                    flags = ["--resume"] if r > 1 else []
                    run(
                        HERE / "train_driver.py",
                        "ladder",
                        "--init",
                        base[arm][0],
                        "--name",
                        name,
                        "--seed",
                        seed,
                        "--outdir",
                        work.parent,
                        "--ckptdir",
                        ckpts,
                        "--batch",
                        LADDER_BATCH,
                        "--train",
                        replay,
                        "--retain",
                        20000,
                        "--start_round",
                        r,
                        "--rounds",
                        1,
                        *flags,
                    )
                stats = json.loads((work / f"round_{r}.json").read_text())
                alloc = json.loads((work / f"alloc_{r}.json").read_text())
                attempts = sum(alloc["tried"].values())
                accepted = sum(alloc["accepted"].values())
                trained = stats["mix_rl_records"] > 0
                with (work / f"found_{r}.jsonl").open() as found:
                    discovered = sum(
                        verdict(row["proof"])["qualifies"]
                        for row in map(json.loads, found)
                        if row["round"] == r
                    )
            if not trained and not ck.exists():
                os.link(previous, ck)
            counts = json.loads(exposure(ck).read_text()) if trained else {"updates": 0}
            if arm == "replay" and assumed:
                counts["holdout_round_assumed_trained"] = True
            updates += counts["updates"]
            rp = report(arm, r, ck, attempts, updates)
            reports.append(rp)
            record_metrics(
                arm=arm,
                round=r,
                training_attempts=attempts,
                updates=updates,
                accepted_cumulative=accepted,
                new_distinct_qualifying_proofs=discovered,
                exposure=counts,
                panel=rp.name,
            )
            sync_results(out)
    write_json(out / "recovery.json", compare(reports, 2000, 0))
    return decision


def metrics_by_round(out, seed, r):
    """Holdout round statistics; on a replay-only pod, fetched from the holdout pod's bucket folder.

    The replay arm mirrors a skipped holdout round, so round r cannot start before the holdout
    pod has finished its round r. CHAIN_HOLDOUT_URI names that pod's results folder; the file is
    polled every minute for up to six hours.
    """
    path = out / "ladder" / f"cr_T1_holdout_s{seed}" / f"round_{r}.json"
    source = os.environ.get("CHAIN_HOLDOUT_URI")
    # CHAIN_ASSUME_TRAINED=1: after one failed fetch, assume the holdout round trained (every
    # round so far accepted thousands of proofs) and leave a marker, instead of idling for hours
    # behind the holdout pod. The write-up checks the marker against the holdout metrics.
    assume = os.environ.get("CHAIN_ASSUME_TRAINED") == "1"
    deadline = time.monotonic() + 6 * 3600
    while True:
        if path.exists():
            try:
                return json.loads(path.read_text())
            except ValueError:
                path.unlink()
        if not source:
            raise FileNotFoundError(path)
        if time.monotonic() > deadline:
            raise TimeoutError(f"holdout round {r} statistics did not appear in 6 h: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        remote = f"{source.rstrip('/')}/ladder/cr_T1_holdout_s{seed}/round_{r}.json"
        subprocess.run(
            ["hf", "buckets", "cp", remote, str(path), "--format", "quiet"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if path.exists():
            continue
        if assume:
            marker = path.with_name(f"round_{r}.assumed.json")
            write_json(marker, {"assumed_trained": True, "time": time.time()})
            return {"mix_rl_records": 1, "assumed_trained": True}
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fork", "inputs", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=range(3))
    parser.add_argument(
        "--replay-only", action="store_true", help="include the replay-only control"
    )
    parser.add_argument(
        "--arms",
        type=lambda text: text.split(","),
        default=None,
        help="arms this process runs (default: holdout,full and, with --replay-only, replay); "
        "a replay-only pod passes --arms replay and CHAIN_HOLDOUT_URI",
    )
    parser.add_argument(
        "--hourly-rate",
        type=float,
        default=os.getenv("CHAIN_USD_PER_HOUR"),
        help="allocated GPU price in USD/hour, for command-time cost estimates",
    )
    args = parser.parse_args()
    if args.arms and not set(args.arms) <= {"holdout", "full", "replay"}:
        parser.error("--arms takes a comma list of holdout, full, replay")
    if args.arms and "replay" in args.arms and not args.replay_only:
        parser.error("--arms replay needs --replay-only (the experiment includes that arm)")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        decision = workflow(args)
        write_json(args.out / "completed.json", {"gate": decision, "time": time.time()})
        sync_results(args.out)


if __name__ == "__main__":
    main()
