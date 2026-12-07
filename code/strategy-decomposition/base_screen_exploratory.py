"""Run the m14/m15 follow-up on the frozen training bundle and control panel."""

import json
import os
import tempfile
from pathlib import Path

from base_screen import definition, load_registry, sha256_file
from base_screen_control import ROOT, store
from base_screen_holdout import checkpoint, readout, sync
from base_screen_score import CELLS, FULL_SEED0, control_gates, decision, lean_version

MODELS = ("m14", "m15")


def validate_control(model, full):
    if model not in MODELS or (
        full["arm"],
        full["model"],
        full["checkpoint_sha256"],
        full["splits"],
    ) != ("full", model, FULL_SEED0, load_registry()[model]["splits"]):
        raise ValueError("Unexpected model, checkpoint or panels")
    required = {"specific", definition(model)[1]}
    for split, temp in CELLS:
        key = f"{split}/{temp:.1f}"
        cell = full["cells"][key]
        if not cell["complete"]:
            raise ValueError(f"Incomplete control {key}")
        if split in {"discovery", "confirmation"}:
            for detector in required:
                if 100 * cell["counts"].get(detector, 0) < 3 * cell["counts"][
                    "attempts"
                ] or 5 * cell["hit_prompts"][detector] < len(cell["problems"]):
                    raise ValueError(f"Control below follow-up threshold at {key} for {detector}")
        elif control_gates(full)[key]["status"] != "passed":
            raise ValueError(f"Failed component check at {key}")


def summarize(scored, full):
    # The original decision records the failed 5% control gate. Preserve it verbatim.
    original = decision(scored, full)
    old_control_reasons = {r for g in control_gates(full).values() for r in g["reasons"]}
    weak_skills = [r for r in original["inconclusive"] if r not in old_control_reasons]
    if weak_skills:
        status = "inconclusive"
    elif original["failed"]:
        status = "failed"
    elif all(c["complete"] for c in scored["cells"].values()):
        status = "qualifying"
    else:
        status = "incomplete"
    return dict(
        status=status,
        failed=original["failed"],
        inconclusive=weak_skills,
        control_floor_pct=3,
        original_decision=original,
    )


def main():
    job = os.environ["BASE_SCREEN_JOB"]
    model, suffix = job.split("-")
    if model not in MODELS or suffix != "explore3":
        raise ValueError(f"Unexpected follow-up job {job}")
    out, uri = Path(os.environ["BASE_SCREEN_OUT"]), os.environ["BASE_SCREEN_URI"]
    if not uri.endswith("/jobs/" + job):
        raise ValueError("Unexpected follow-up destination")
    lean_version()
    paired = ROOT / "inputs/paired-control.json"
    full = json.loads(paired.read_text())
    validate_control(model, full)
    source = json.loads(
        (
            ROOT / "experiments/strategy-decomposition/base-strategy-screen/training-manifest.json"
        ).read_text()
    )
    config = dict(
        model=model,
        seed=0,
        updates=23951,
        control_floor_pct=3,
        control_report_sha256=sha256_file(paired),
        pool=source["models"][model]["pool_sha256"],
    )
    out.mkdir(parents=True, exist_ok=True)
    path = out / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Follow-up configuration changed on resume")
    store(path, config)
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        work = Path(directory)
        ckpt, meta = checkpoint(model, out, uri, work)
        for ix, (split, _) in enumerate(CELLS):
            scored = readout(model, ckpt, meta, ix, out, work)
            outcome = summarize(scored, full)
            store(out / "report.json", scored)
            store(out / "decision.json", outcome)
            sync(out, uri)
            if split in {"retained", "confirmation"} and outcome["status"] != "incomplete":
                return
    raise RuntimeError("All follow-up readouts completed without a decision")


if __name__ == "__main__":
    main()
