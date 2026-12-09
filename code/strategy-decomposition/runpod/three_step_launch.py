"""Prepare or run the exposed-model gate or the registered three-seed holdout job."""

import argparse
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import chain_choice_launch as supervisor
from base_screen_bundle import HERE, PARSERS, ROOT, STRATEGY, sha256_file
from base_screen_control import SAMPLER, store
from encoder import manifest, verify_manifest

RUN = "three-step-recovery-1"
EXP = ROOT / "experiments/strategy-decomposition/three-step-recovery"
EVAL = EXP / "eval"
BUNDLE = EXP / "artifacts/exposed.tar"
PIN = EXP / "exposed-registration.json"
CACHE = Path.home() / ".cache/nd-rl"
FORK = CACHE / "fork_dan"
# Original hashes in chain-recovery/review/recount.json, checked before bundling.
CHECKPOINTS = (
    "2a2a9407eb8ad321cec4d90ba609f9c0deca529b73d7f2a407d0b7ccc5a9c040",
    "9e814c12ce53a879ce8ed86f6bf6edbb35568521621c26fc4b1dd2439c272c03",
    "bfd9633c5d1ffc7b843ead9f989cc59a6694138502ef6b02d5beb0795b34f607",
)


def build():
    release = json.loads((EVAL / "manifest.json").read_text())
    for name, digest in release["files"].items():
        if sha256_file(EVAL / name) != digest:
            raise ValueError(f"Changed panel: {name}")
    if verify_manifest():
        raise ValueError("Pinned encoder changed")
    files = [ROOT / "code" / p for p in PARSERS] + [
        HERE.parent / f"{p}.py" for p in (*STRATEGY, "three_step", "three_step_gate")
    ]
    files += [SAMPLER, HERE / "setup.sh"]
    for folder in (HERE.parent / "pinned", ROOT / "code/textbook_problem/lean_tools"):
        pin = folder / "MANIFEST.json"
        files.append(pin)
        for n, h in json.loads(pin.read_text())["files"].items():
            if sha256_file(folder / n) != h:
                raise ValueError(f"Changed pin {n}")
            files.append(folder / n)
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUNDLE.parent) as tmp:
        archive = Path(tmp) / "exposed.tar"
        with tarfile.open(archive, "w") as dest:
            sums = {}

            def add(name, data):
                if name in sums:
                    raise ValueError(f"Duplicate {name}")
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                dest.addfile(entry, io.BytesIO(data))
                sums[name] = hashlib.sha256(data).hexdigest()

            with tempfile.TemporaryFile() as blob:
                subprocess.run(
                    ["git", "-C", FORK, "archive", manifest()["source"]["git_head"], "--", "*.py"],
                    check=True,
                    stdout=blob,
                )
                blob.seek(0)
                with tarfile.open(fileobj=blob) as fork:
                    for m in fork:
                        if m.isfile():
                            add("fork/" + m.name, fork.extractfile(m).read())
            for p in sorted(files):
                add(str(p.relative_to(ROOT)), p.read_bytes())
            add("inputs/dev.jsonl", (EVAL / "dev.jsonl").read_bytes())
            groups = [
                {k: r[k] for k in ("name", "family", "label", "pair")}
                for line in (EVAL / "witnesses.jsonl").read_text().splitlines()
                if (r := json.loads(line))["split"] == "dev"
            ]
            add("inputs/groups.jsonl", "".join(json.dumps(r) + "\n" for r in groups).encode())
            cfg = dict(
                inputs={n: sums["inputs/" + n] for n in ("dev.jsonl", "groups.jsonl")},
                sampler=sha256_file(SAMPLER),
                checkpoints=CHECKPOINTS,
                sampling_seed=release["sampling_seed"],
                temperature=release["temperature"],
                k=release["k"],
                batch=64,
            )
            add("inputs/gate.json", json.dumps(cfg, sort_keys=True).encode())
            for seed, h in enumerate(CHECKPOINTS):
                data = (CACHE / f"kaggle_dataset/ckpts/stage1_best12_s{seed}_b1200.pt").read_bytes()
                if hashlib.sha256(data).hexdigest() != h:
                    raise ValueError(f"Changed control seed {seed}")
                add(f"inputs/s{seed}.pt", data)
            add(
                "inputs/jobs/exposed.sh",
                b'set -eu\nexport DAN_FORK="$PWD/fork" PATH="$HOME/.elan/bin:$PATH" '
                b"PYTHONHASHSEED=0 ND_OFFLINE=1\n"
                b"exec python3 -u code/strategy-decomposition/three_step_gate.py\n",
            )
            add("SHA256SUMS", "".join(f"{h}  {n}\n" for n, h in sorted(sums.items())).encode())
        receipt = dict(
            bundle=sha256_file(archive),
            guard=sha256_file(HERE / "base_screen_worker.py"),
            supervisor=sha256_file(HERE / "chain_choice_launch.py"),
            panel_manifest=sha256_file(EVAL / "manifest.json"),
            stage="exposed",
            config=cfg,
        )
        # Round-trip JSON so the frozen arrays compare equal on repeated builds.
        receipt = json.loads(json.dumps(receipt))
        if PIN.exists() and json.loads(PIN.read_text()) != receipt:
            raise ValueError("Rebuild differs from registration")
        archive.replace(BUNDLE)
        store(PIN, receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("build", "plan", "run", "pull", "cleanup", "smoke"))
    p.add_argument("--retry", action="store_true")
    p.add_argument(
        "--holdouts", action="store_true", help="Run the three registered holdouts sequentially"
    )
    a = p.parse_args()
    from three_step_training_bundle import JOB, STAGE_SECONDS
    from three_step_training_bundle import build as build_training

    bundle = EXP / "artifacts/holdouts.tar" if a.holdouts else BUNDLE
    pin = EXP / "holdout-registration.json" if a.holdouts else PIN
    job = JOB if a.holdouts else "exposed"
    if a.command == "build":
        if a.holdouts:
            build_training(EXP, BUNDLE, FORK)
        else:
            build()
        return
    if a.command in ("run", "plan", "smoke"):
        receipt = json.loads(pin.read_text())
        for path, key in [
            (bundle, "bundle"),
            (HERE / "base_screen_worker.py", "guard"),
            (HERE / "chain_choice_launch.py", "supervisor"),
            (EVAL / "manifest.json", "panel_manifest"),
        ]:
            if sha256_file(path) != receipt[key]:
                raise ValueError(f"Unregistered {path.name}")
    if a.command == "smoke":
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with tarfile.open(bundle) as tar:
                tar.extractall(folder, filter="data")
            env = dict(
                os.environ,
                DAN_FORK=str(folder / "fork"),
                ND_OFFLINE="1",
                PYTHONHASHSEED="0",
                ELAN_TOOLCHAIN="leanprover/lean4:v4.36.0",
                PYTHONPATH=str(folder / "code/strategy-decomposition"),
            )
            subprocess.run(
                [
                    sys.executable,
                    str(
                        HERE
                        / ("three_step_holdout_smoke.py" if a.holdouts else "three_step_smoke.py")
                    ),
                ],
                env=env,
                cwd=folder,
                check=True,
            )
        return

    # Translate a supervisor shutdown into the normal finally-based pod cleanup.
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Supervisor received signal {signum}")

    signals = (signal.SIGTERM, signal.SIGHUP) if a.command == "run" else ()
    handlers = {sig: signal.signal(sig, interrupt) for sig in signals}
    try:
        supervisor.main(
            argparse.Namespace(
                **vars(a),
                run_id=RUN,
                experiment=EXP.name,
                job=job,
                max_hours=12,
                max_usd=30,
                max_job_seconds=STAGE_SECONDS if a.holdouts else 3600,
                max_hourly_rate=2.50,
                gpu="NVIDIA A100 80GB PCIe",
                gpu_alternatives=("NVIDIA A100-SXM4-80GB",),
                bundle=bundle,
                pull_job_only=True,
            )
        )
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    if a.command in ("run", "pull"):
        out = supervisor.LOCAL / "jobs" / job
        for n, h in json.loads((out / "outputs.json").read_text()).items():
            path = out / n
            if not path.resolve().is_relative_to(out.resolve()) or sha256_file(path) != h:
                raise ValueError(f"Mirror hash mismatch: {n}")
        print((out / "decision.json").read_text())


if __name__ == "__main__":
    main()
