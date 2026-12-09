"""Detached shutdown guard for one base-screen-1 pod. Run from its verified bundle root."""

import argparse
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RUN = "base-screen-1"
BUCKET = f"hf://buckets/cyu-later/nd-figures/strategy-decomposition/{RUN}"
ROOT = Path("/workspace/base-screen")
# Leave time for the last upload and the laptop's independent termination check.
FINALIZE_SECONDS = 210


def delete_self(pod, key):
    request = urllib.request.Request(
        f"https://api.runpod.io/v2/pods/{pod}",
        method="DELETE",
        headers={"Authorization": f"Bearer {key}"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=8):
                return
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return
            print(f"Self-termination attempt {attempt + 1}: HTTP {exc.code}", file=sys.stderr)
        except OSError:
            print(f"Self-termination attempt {attempt + 1}: connection failed", file=sys.stderr)
        if attempt < 2:
            time.sleep(1)
    raise RuntimeError("Runpod deletion unconfirmed; laptop supervisor must verify termination")


def bounded(command, seconds, **kwargs):
    if seconds <= 0:
        raise TimeoutError("Work deadline reached")
    process = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        rc = process.wait(timeout=seconds)
        if rc:
            raise subprocess.CalledProcessError(rc, command)
    finally:
        # Setup, trainer and sampler descendants must stop writing before the last sync.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def upload(out, uri, deadline):
    for attempt in range(3):
        seconds = min(600, (deadline - time.time() - 52) / (3 - attempt))
        if seconds <= 0:
            break
        try:
            bounded(["hf", "buckets", "sync", str(out), uri, "--format", "quiet"], seconds)
            return True
        except (OSError, subprocess.SubprocessError):
            print(f"Final results sync attempt {attempt + 1} failed", file=sys.stderr)
    return False


def run(job, pod, deadline, retry, root=ROOT):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", job):
        raise ValueError("Invalid job name")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", pod) or os.environ.get("RUNPOD_POD_ID") != pod:
        raise ValueError("Runpod identity differs from the launch receipt")
    key = os.environ["RUNPOD_API_KEY"]
    out = root / "runs" / RUN / "jobs" / job
    uri = f"{BUCKET}/jobs/{job}"
    bundle = root / "bundle"
    work_until = deadline - FINALIZE_SECONDS
    rc = 1

    def interrupted(signum, frame):
        raise InterruptedError(f"Worker received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    try:
        out.mkdir(parents=True, exist_ok=True)
        if not os.environ.get("HF_TOKEN"):
            raise ValueError("Missing HF token")
        while not (bundle / "bundle.ready").exists():
            if time.time() >= work_until:
                raise TimeoutError("Bundle staging deadline reached")
            time.sleep(min(1, max(0, work_until - time.time())))
        env = dict(
            os.environ,
            BASE_SCREEN_OUT=str(out),
            BASE_SCREEN_URI=uri,
            BASE_SCREEN_JOB=job,
            ELAN_TOOLCHAIN="leanprover/lean4:v4.36.0",
        )
        with (out / "worker.log").open("a") as log:
            commands = [
                ["sha256sum", "--quiet", "-c", "SHA256SUMS"],
                ["bash", "code/strategy-decomposition/runpod/setup.sh"],
            ]
            if retry:
                commands.append(["hf", "buckets", "sync", uri, str(out), "--format", "quiet"])
            commands.append(["bash", f"inputs/jobs/{job}.sh"])
            for command in commands:
                bounded(
                    command,
                    work_until - time.time(),
                    cwd=bundle,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        rc = 0
    except (TimeoutError, subprocess.TimeoutExpired):
        rc = 124
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Worker failed: {exc}", file=sys.stderr)
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        if RUN == "three-step-recovery-1":
            deadline = min(deadline, time.time() + FINALIZE_SECONDS)
        try:
            # Result syncs during the job are resumable. Publish this pod-specific receipt
            # separately, only after the final sync returns successfully.
            if not out.is_dir() or not upload(out, uri, deadline):
                rc = 1
            else:
                marker = out / f"exit-{pod}.json"
                marker.write_text(json.dumps(dict(job=job, pod=pod, exit=rc)) + "\n")
                bounded(
                    [
                        "hf",
                        "buckets",
                        "cp",
                        str(marker),
                        f"{uri}/{marker.name}",
                        "--format",
                        "quiet",
                    ],
                    min(15, deadline - time.time() - 30),
                )
        finally:
            delete_self(pod, key)
    return rc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("pod")
    parser.add_argument("deadline", type=int)
    parser.add_argument("retry", type=int, choices=(0, 1))
    parser.add_argument(
        "--run-id",
        choices=("base-screen-1", "m14-reliability-1", "three-step-recovery-1"),
        default=RUN,
    )
    args = parser.parse_args()
    RUN = args.run_id
    BUCKET = f"hf://buckets/cyu-later/nd-figures/strategy-decomposition/{RUN}"
    proc_env = Path("/proc/1/environ")
    if proc_env.exists():
        for field in proc_env.read_bytes().split(b"\0"):
            name, _, value = field.partition(b"=")
            if name in (b"RUNPOD_POD_ID", b"RUNPOD_API_KEY", b"HF_TOKEN") and not os.environ.get(
                name.decode()
            ):
                os.environ[name.decode()] = os.fsdecode(value)
    os.environ["PATH"] = (
        f"{Path.home()}/.cache/nd-rl/chain-tools/bin:{Path.home()}/.local/bin:{os.environ['PATH']}"
    )
    sys.exit(run(args.job, args.pod, args.deadline, args.retry))
