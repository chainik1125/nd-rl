"""Build, plan or run the frozen single-A100 m14 reliability experiment."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import chain_choice_launch as supervisor
from base_screen_bundle import HERE, PARSERS, ROOT, STRATEGY, sha256_file
from encoder import manifest
from textbook_transfer import checkpoint

RUN = "m14-reliability-1"
JOB = "paired"
EXP = ROOT / "experiments/strategy-decomposition/m14-strategy-reliability"
INPUT = EXP / "artifacts/inputs"
BOOK = EXP.parent / "strategy-selection-rl/eval"
BUNDLE = EXP / "artifacts" / f"{RUN}.tar"
PIN = EXP / "bundle.json"
FORK = Path.home() / ".cache/nd-rl/fork_dan"


def active_pin():
    # Preserve the as-run receipt when a later campaign extends the shared pod supervisor.
    pin = json.loads(PIN.read_text())
    pin.update(pin.pop("current_supervision", {}))
    return pin


def build():
    cfg = json.loads((EXP / "registration.json").read_text())
    for base, hashes in [(INPUT, cfg["inputs"]), (BOOK, cfg["eval"])]:
        for name, digest in hashes.items():
            if sha256_file(base / name) != digest:
                raise ValueError(f"Unregistered input: {name}")
    ckpt = checkpoint("m14")
    if sha256_file(ckpt) != cfg["checkpoint"]:
        raise ValueError("Wrong m14 checkpoint")
    labels = [
        {k: r[k] for k in ("name", "split", "pair", "label")}
        for line in (BOOK / "labels.jsonl").read_text().splitlines()
        if (r := json.loads(line))
    ]
    files = [ROOT / "code" / p for p in PARSERS] + [
        HERE.parent / f"{p}.py" for p in (*STRATEGY, "m14_matched_train", "m14_reliability")
    ]
    files.extend([ROOT / "code/divergence/state_visit.py", HERE / "setup.sh"])
    for folder in (HERE.parent / "pinned", ROOT / "code/textbook_problem/lean_tools"):
        pin = folder / "MANIFEST.json"
        files.append(pin)
        for name, digest in json.loads(pin.read_text())["files"].items():
            if sha256_file(folder / name) != digest:
                raise ValueError(f"Changed pin: {name}")
            files.append(folder / name)
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUNDLE.parent) as tmp:
        output = Path(tmp) / "bundle.tar"
        with tarfile.open(output, "w") as tar:
            sums = {}

            def add(name, data):
                if name in sums:
                    raise ValueError(name)
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
                sums[name] = hashlib.sha256(data).hexdigest()

            fork = Path(tmp) / "fork.tar"
            with fork.open("wb") as f:
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(FORK),
                        "archive",
                        manifest()["source"]["git_head"],
                        "--",
                        "*.py",
                    ],
                    stdout=f,
                    check=True,
                )
            with tarfile.open(fork) as src:
                for m in src:
                    if m.isfile():
                        add("fork/" + m.name, src.extractfile(m).read())
            for p in sorted(files):
                add(str(p.relative_to(ROOT)), p.read_bytes())
            for p in [
                INPUT / "rollout.jsonl",
                INPUT / "replay.jsonl",
                BOOK / "dev.jsonl",
                BOOK / "test.jsonl",
                EXP / "registration.json",
            ]:
                add("inputs/" + p.name, p.read_bytes())
            add("inputs/m14.pt", ckpt.read_bytes())
            add("inputs/groups.jsonl", "".join(json.dumps(r) + "\n" for r in labels).encode())
            add(
                "inputs/jobs/paired.sh",
                b'set -eu\nexport DAN_FORK="$PWD/fork" PATH="$HOME/.elan/bin:$PATH" '
                b"PYTHONHASHSEED=0 ND_OFFLINE=1\n"
                b"exec python3 -u code/strategy-decomposition/m14_reliability.py\n",
            )
            add("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in sorted(sums.items())).encode())
        digest = sha256_file(output)
        receipt = dict(
            sha256=digest,
            guard_sha256=sha256_file(HERE / "base_screen_worker.py"),
            supervisor_sha256=sha256_file(HERE / "chain_choice_launch.py"),
        )
        if PIN.exists() and active_pin() != receipt:
            raise ValueError("Bundle differs from registration")
        output.replace(BUNDLE)
        if not PIN.exists():
            PIN.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"{digest}  {BUNDLE}")


def verify_pull():
    directory = supervisor.LOCAL / "jobs" / JOB
    for name, digest in json.loads((directory / "outputs.json").read_text()).items():
        dest = directory / name
        if not dest.resolve().is_relative_to(directory.resolve()) or sha256_file(dest) != digest:
            raise ValueError(f"Mirror mismatch: {name}")
    print(f"Verified results at {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "plan", "run", "cleanup", "pull", "smoke"])
    parser.add_argument("--retry", action="store_true")
    a = parser.parse_args()
    if a.command == "build":
        build()
        return
    if a.command in ("plan", "run", "smoke"):
        pin = active_pin()
        for p, k in [
            (BUNDLE, "sha256"),
            (HERE / "base_screen_worker.py", "guard_sha256"),
            (HERE / "chain_choice_launch.py", "supervisor_sha256"),
        ]:
            if sha256_file(p) != pin[k]:
                raise ValueError(f"Changed registered file: {p}")
    if a.command == "smoke":
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with tarfile.open(BUNDLE) as archive:
                archive.extractall(root, filter="data")
            env = dict(
                os.environ,
                DAN_FORK=str(root / "fork"),
                PYTHONPATH=str(root / "code/strategy-decomposition"),
                PYTHONHASHSEED="0",
                ND_OFFLINE="1",
                CUDA_VISIBLE_DEVICES="",
                ELAN_TOOLCHAIN="leanprover/lean4:v4.36.0",
            )
            subprocess.run(
                [sys.executable, str(HERE / "m14_reliability_smoke.py")],
                env=env,
                cwd=root,
                check=True,
            )
        return
    supervisor.main(
        argparse.Namespace(
            **vars(a),
            run_id=RUN,
            experiment=EXP.name,
            max_usd=10,
            max_hours=4,
            max_hourly_rate=2.50,
            gpu="NVIDIA A100 80GB PCIe",
            gpu_alternatives=("NVIDIA A100-SXM4-80GB",),
            bundle=BUNDLE,
            job=JOB,
            pull_job_only=True,
        )
    )
    if a.command == "run" or (
        a.command == "pull" and (supervisor.LOCAL / "jobs" / JOB / "outputs.json").exists()
    ):
        verify_pull()


if __name__ == "__main__":
    main()
