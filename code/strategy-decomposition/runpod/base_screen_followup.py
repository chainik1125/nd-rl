"""Plan or run only m14 and m15, using the registered archives and campaign budget."""

import argparse
import hashlib
import io
import json
import os
import tarfile
import tempfile
from pathlib import Path

from base_screen_campaign import BUNDLES
from base_screen_exploratory import MODELS, summarize, validate_control
from base_screen_priority import completed_result, last_attempt, supervisor
from base_screen_score import provenance, read_report, sha256_file

HERE = Path(__file__).resolve().parent
REGISTRATION = BUNDLES.parent.parent / "base-screen-m14-m15" / "registration.json"


def make_bundle(model, full_path, source, dest):
    driver = HERE.parent / "base_screen_exploratory.py"
    job = model + "-explore3"
    files = {
        "inputs/paired-control.json": full_path.read_bytes(),
        f"code/strategy-decomposition/{driver.name}": driver.read_bytes(),
        f"inputs/jobs/{job}.sh": (
            b'set -eu\nexport PATH="$HOME/.elan/bin:$PATH"\n'
            b"exec python3 -u code/strategy-decomposition/base_screen_exploratory.py\n"
        ),
    }
    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        with tarfile.open(source) as orig, tarfile.open(tmp.name, "w") as out:
            for entry in orig:
                if entry.name == "SHA256SUMS":
                    sums = orig.extractfile(entry).read()
                else:
                    out.addfile(entry, orig.extractfile(entry))
            files["SHA256SUMS"] = sums + b"".join(
                f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode()
                for name, data in sorted(files.items())
            )
            for name, data in files.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                out.addfile(entry, io.BytesIO(data))
        if dest.exists():
            if sha256_file(dest) != sha256_file(Path(tmp.name)):
                raise ValueError(f"Existing follow-up archive differs: {dest}")
        else:
            os.link(tmp.name, dest)


def verify(job, rec, full):
    folder = supervisor.LOCAL / "jobs" / job
    if supervisor.screen_receipt(rec) != 0:
        raise ValueError(f"{job} has no successful exit receipt")
    model = full["model"]
    meta = provenance(model, "holdout", folder / "ckpts/stage1.pt")
    scored = read_report(folder / "readout.sqlite")
    if any(scored[k] != v for k, v in meta.items()):
        raise ValueError("Checkpoint does not match scored outputs")
    if json.loads((folder / "config.json").read_text())["control_report_sha256"] != sha256_file(
        supervisor.LOCAL / "jobs" / (model + "-control") / "report.json"
    ):
        raise ValueError("Paired control mismatch")
    outcome = summarize(scored, full)
    if outcome["status"] == "incomplete" or outcome != json.loads(
        (folder / "decision.json").read_text()
    ):
        raise ValueError("Incomplete or inconsistent result")
    cell = scored["cells"]["discovery/1.0"]["counts"]
    print(f"{job}: {outcome['status']}; discovery {cell}.")


def main(mode):
    supervisor.configure("base-screen-1", "base-strategy-screen", 54, 135)
    registry = json.loads(BUNDLES.read_text())[1]
    for model in MODELS:
        job = model + "-explore3"
        completed_result(model, last_attempt(model + "-control"), registry[model]["control"])
        control = supervisor.LOCAL / "jobs" / (model + "-control") / "report.json"
        full = json.loads(control.read_text())
        validate_control(model, full)
        parent = supervisor.ART / f"{model}-train-v1.tar"
        archive = supervisor.ART / (job + ".tar")
        if sha256_file(parent) != registry[model]["train"]:
            raise ValueError("Parent training archive differs from registration")
        make_bundle(model, control, parent, archive)
        digest = sha256_file(archive)
        print(f"{job} bundle {digest}", flush=True)
        if mode == "run" and digest != json.loads(REGISTRATION.read_text())[model]:
            raise ValueError("Follow-up differs from registration")
        previous = last_attempt(job)
        if previous and previous.get("end") and mode == "run":
            supervisor.pull_job(job)
            if supervisor.screen_receipt(previous) == 0:
                verify(job, previous, full)
                continue
            if supervisor.screen_receipt(previous) is None:
                raise ValueError("Missing prior receipt; resolve before retry")
        args = argparse.Namespace(
            command=mode,
            job=job,
            bundle=archive,
            gpu="NVIDIA A100 80GB PCIe",
            max_hourly_rate=2.09,
            retry=bool(previous),
            max_job_seconds=5400,
            pull_job_only=True,
        )
        supervisor.main(args)
        if mode == "run":
            verify(job, last_attempt(job), full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run"))
    main(parser.parse_args().mode)
