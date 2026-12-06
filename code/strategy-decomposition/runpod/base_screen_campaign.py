"""Plan or run both registered parts of the control-gated Stage-1 screen."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from base_screen import EXPERIMENT, RETAINED, sha256_file  # noqa: E402
from base_screen_control import store  # noqa: E402
from base_screen_priority import REGISTRY, completed_result, ensure_job, supervisor  # noqa: E402
from base_screen_score import decision, provenance, report  # noqa: E402

BUNDLES = EXPERIMENT / "campaign-bundles.json"


def verify_training(model, rec, full):
    job = f"{model}-train"
    folder = supervisor.LOCAL / "jobs" / job
    if not rec.get("end") or supervisor.screen_receipt(rec) != 0:
        raise ValueError(f"{job}: missing successful pod receipt")
    ckpt = folder / "ckpts/stage1.pt"
    meta = provenance(model, "holdout", ckpt)
    with closing(
        sqlite3.connect((folder / "readout.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        hold = report(db)
    if any(hold[k] != v for k, v in meta.items()):
        raise ValueError(f"{job}: scored checkpoint differs from the downloaded checkpoint")
    control_file = supervisor.LOCAL / "jobs" / f"{model}-control/report.json"
    config = json.loads((folder / "config.json").read_text())
    if config["control_report_sha256"] != sha256_file(control_file):
        raise ValueError(f"{job}: paired control changed since evaluation")
    result = decision(hold, full)
    if result["status"] == "incomplete" or result != json.loads(
        (folder / "decision.json").read_text()
    ):
        raise ValueError(f"{job}: missing or inconsistent decision")
    return dict(
        **result,
        checkpoint_sha256=meta["checkpoint_sha256"],
        exposure_sha256=meta["exposure_sha256"],
        pod=rec["id"],
    )


def campaign(mode):
    supervisor.configure("base-screen-1", "base-strategy-screen", 54, 135)
    registry = json.loads(BUNDLES.read_text())
    models = [m for part in registry for m in part]
    if len(registry) != 2 or len(models) != len(set(models)) or set(models) != set(RETAINED):
        raise ValueError("Campaign roster differs from the 23 registered exclusions")
    priority = json.loads(REGISTRY.read_text())
    if list(registry[0]) != list(priority) or any(
        registry[0][m]["control"] != h for m, h in priority.items()
    ):
        raise ValueError("Part 1 differs from the registered priority controls")
    for number, part in enumerate(registry, 1):
        results = {}
        for model, hashes in part.items():
            rec = ensure_job(mode, model, "control", hashes["control"])
            if rec:
                reasons = completed_result(model, rec, hashes["control"])
                if reasons:
                    results[model] = dict(status="deferred", reasons=reasons, control_pod=rec["id"])
                    print(f"{model}: deferred ({', '.join(reasons)})", flush=True)
        for model, hashes in part.items():
            if model in results and mode != "plan":
                continue
            rec = ensure_job(mode, model, "train", hashes["train"])
            if rec:
                path = supervisor.LOCAL / "jobs" / f"{model}-control/report.json"
                results[model] = verify_training(model, rec, json.loads(path.read_text()))
                print(f"{model}: {results[model]['status']}", flush=True)
        if mode == "run":
            if set(results) != set(part):
                raise RuntimeError(f"Part {number}: missing terminal outcomes")
            path = supervisor.ART / f"part-{number}-screen.json"
            store(path, results)
            supervisor.hf_bucket("cp", str(path), f"{supervisor.BUCKET}/{path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "status"))
    campaign(parser.parse_args().mode)
