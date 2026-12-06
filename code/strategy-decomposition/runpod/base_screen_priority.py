"""Run the remaining Part 1 exposed controls in order and report training eligibility."""

import argparse
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import chain_choice_launch as supervisor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from base_screen import EXPERIMENT, sha256_file  # noqa: E402
from base_screen_score import FULL_SEED0, report  # noqa: E402

REGISTRY = EXPERIMENT / "priority-controls.json"


def control_result(model, rec, local):
    job = f"{model}-control"
    folder = local / "jobs" / job
    receipt = json.loads((folder / f"exit-{rec['id']}.json").read_text())
    if not rec.get("end") or receipt != dict(job=job, pod=rec["id"], exit=0):
        raise ValueError(f"{job}: missing successful termination or worker receipt")
    with closing(
        sqlite3.connect((folder / "readout.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        scored = report(db)
    if (scored["model"], scored["arm"], scored["checkpoint_sha256"]) != (model, "full", FULL_SEED0):
        raise ValueError(f"{job}: unexpected model, arm or checkpoint")
    gates = scored["control_gates"]
    if gates != json.loads((folder / "gates.json").read_text()):
        raise ValueError(f"{job}: saved gates differ from scored attempts")
    if any(g["status"] == "incomplete" for g in gates.values()):
        raise ValueError(f"{job}: missing readout")
    return [reason for gate in gates.values() for reason in gate["reasons"]]


def last_attempt(job):
    if not supervisor.LEDGER.exists():
        return None
    runs = json.loads(supervisor.LEDGER.read_text())
    return next((r for r in reversed(runs) if r.get("job") == job), None)


def completed_result(model, rec, digest):
    if not rec or not rec.get("completed") or rec["bundle"] != digest:
        raise ValueError(f"{model}-control: no completed registered bundle")
    return control_result(model, rec, supervisor.LOCAL)


def main(mode):
    supervisor.configure("base-screen-1", "base-strategy-screen", 54, 135)
    registry = json.loads(REGISTRY.read_text())
    for model, digest in registry.items():
        job = f"{model}-control"
        previous = last_attempt(job)
        if mode == "run" and previous and not previous.get("completed"):
            if not previous.get("end"):
                raise RuntimeError(f"{job}: existing pod has no confirmed termination")
            # Recover a successful final pull before spending on a retry.
            subprocess.run([sys.executable, HERE / "base_screen_launch.py", "pull"], check=True)
            previous = last_attempt(job)
            if supervisor.screen_receipt(previous) is None:
                raise RuntimeError(f"{job}: previous worker has an unresolved receipt")
        if not previous or not previous.get("completed"):
            if mode == "status":
                print(f"{job}: " + ("pending" if previous is None else "see launcher ledger"))
                continue
            if model == "m03":
                raise ValueError(
                    "Expected the completed m03 control before the other priority jobs"
                )
            bundle = supervisor.ART / f"{job}-v2.tar"
            if not bundle.exists():
                subprocess.run(
                    [sys.executable, HERE / "base_screen_bundle.py", model, bundle], check=True
                )
            if sha256_file(bundle) != digest:
                raise ValueError(f"{job}: bundle differs from the registered hash")
            args = [
                sys.executable,
                "-u",
                HERE / "base_screen_launch.py",
                mode,
                "--job",
                job,
                "--bundle",
                bundle,
                "--max-hourly-rate",
                "2.09",
            ]
            if mode == "run" and previous:
                args.append("--retry")
            subprocess.run(args, check=True)
            if mode == "plan":
                continue
            previous = last_attempt(job)
        reasons = completed_result(model, previous, digest)
        outcome = "defer: " + ", ".join(reasons) if reasons else "eligible to train"
        print(f"{job}: {outcome}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "status"))
    main(parser.parse_args().mode)
