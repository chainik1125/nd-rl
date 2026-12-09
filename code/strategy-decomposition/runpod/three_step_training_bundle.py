"""Extend the verified stage-1 bundle with the frozen holdout pool and training worker."""

import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

from base_screen_bundle import HERE, sha256_file
from base_screen_control import store
from encoder import manifest
from three_step_gate import decision

JOB = "holdouts"
STAGE_SECONDS = 4 * 3600


def build(experiment, exposed_bundle, fork):
    reg = json.loads((experiment / "exposed-registration.json").read_text())
    mirror = Path.home() / ".cache/nd-rl/strategy-decomposition/three-step-recovery-1/jobs/exposed"
    hashes = json.loads((mirror / "outputs.json").read_text())
    if any(
        not (mirror / n).resolve().is_relative_to(mirror.resolve()) or sha256_file(mirror / n) != h
        for n, h in hashes.items()
    ):
        raise ValueError("Exposed readout hash mismatch")
    records = json.loads((experiment / "artifacts/launcher.json").read_text())
    if not any(
        r.get("job") == "exposed"
        and r.get("completed")
        and r["bundle"] == reg["bundle"]
        and json.loads((mirror / f"exit-{r['id']}.json").read_text())
        == dict(job="exposed", pod=r["id"], exit=0)
        for r in records
    ):
        raise ValueError("Missing successful exposed launch receipt")
    if sha256_file(exposed_bundle) != reg["bundle"]:
        raise ValueError("Exposed bundle changed")
    pool_dir = experiment / "artifacts/holdout"
    pool = json.loads((pool_dir / "pool.json").read_text())
    if sha256_file(pool_dir / "train.jsonl.gz") != pool["compressed_sha256"]:
        raise ValueError("Training pool changed")
    with tempfile.TemporaryDirectory(dir=experiment / "artifacts") as tmp:
        archive = Path(tmp) / "train.tar"
        with tarfile.open(exposed_bundle) as src, tarfile.open(archive, "w") as out:
            digests = {}

            def add(name, data):
                if name in digests:
                    raise ValueError(f"Duplicate {name}")
                member = tarfile.TarInfo(name)
                member.size = len(data)
                out.addfile(member, io.BytesIO(data))
                digests[name] = hashlib.sha256(data).hexdigest()

            for member in src:
                if member.name.startswith(("code/", "fork/")) or member.name in (
                    "inputs/dev.jsonl",
                    "inputs/groups.jsonl",
                ):
                    add(member.name, src.extractfile(member).read())
            groups = [json.loads(line) for line in src.extractfile("inputs/groups.jsonl")]
            exposed = json.loads((mirror / "decision.json").read_text())
            for seed, h in enumerate(reg["config"]["checkpoints"]):
                sd = mirror / f"s{seed}"
                receipt = json.loads((sd / "readout.json").read_text())
                actual = decision(json.loads((sd / "counts.json").read_text()), groups)
                if (
                    receipt["identity"]["checkpoint"] != h
                    or actual != exposed["seeds"][str(seed)]
                    or not actual["passed"]
                ):
                    raise ValueError(f"Exposed gate invalid for seed {seed}")
            pin = manifest()["source"]["git_head"]
            add(
                "fork/data/heldout.jsonl",
                subprocess.check_output(["git", "-C", fork, "show", f"{pin}:data/heldout.jsonl"]),
            )
            cfg = dict(reg["config"], fork_pin=pin)
            add("inputs/gate.json", json.dumps(cfg, sort_keys=True).encode())
            add("inputs/control.json", (mirror / "decision.json").read_bytes())
            for n in ("train.jsonl.gz", "pool.json"):
                add("inputs/" + n, (pool_dir / n).read_bytes())
            for n in ("train_driver", "encoded_overlap", "three_step_holdout"):
                add(f"code/strategy-decomposition/{n}.py", (HERE.parent / f"{n}.py").read_bytes())
            add(
                "inputs/jobs/holdouts.sh",
                b'set -eu\nexport DAN_FORK="$PWD/fork" PATH="$HOME/.elan/bin:$PATH" '
                b"PYTHONHASHSEED=0 ND_OFFLINE=1\n"
                b"exec python3 -u code/strategy-decomposition/three_step_holdout.py\n",
            )
            add("SHA256SUMS", "".join(f"{h}  {n}\n" for n, h in sorted(digests.items())).encode())
        receipt = dict(
            bundle=sha256_file(archive),
            guard=reg["guard"],
            supervisor=reg["supervisor"],
            panel_manifest=reg["panel_manifest"],
            job=JOB,
            max_job_seconds=STAGE_SECONDS,
            exposed_bundle=reg["bundle"],
            exposed_decision=sha256_file(mirror / "decision.json"),
            sampler=cfg["sampler"],
            seeds=[0, 1, 2],
            pool=pool,
        )
        pinfile = experiment / "holdout-registration.json"
        if pinfile.exists() and json.loads(pinfile.read_text()) != receipt:
            raise ValueError("Bundle differs from registered training release")
        archive.replace(experiment / "artifacts/holdouts.tar")
        store(pinfile, receipt)
