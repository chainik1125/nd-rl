"""Laptop supervisor for cc-r5-1 and its reruns. Only 'run' provisions a pod; 'plan' is offline."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import subprocess
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = "cc-r5-1"
BUCKET = f"hf://buckets/cyu-later/nd-figures/chain-choice/{RUN}"
ART = ROOT / "experiments/strategy-decomposition/chain-choice/artifacts"
LEDGER = ART / "launcher.json"
SPEND = ROOT / "docs/strategy-decomposition/spend.md"
LOCAL = Path.home() / ".cache/nd-rl/chain-choice" / RUN
HF = ROOT / "code/.venv/bin/hf"
NOT_FOUND = object()
CAP_HOURS, CAP_USD = 4.0, 10.0


GUARDED_RUNS = ("base-screen-1", "m14-reliability-1", "three-step-recovery-1")


def configure(run, experiment, hours=4.0, usd=10.0):
    """Point the module at one run: its bucket, artifacts folder, ledger, mirror and caps."""
    global RUN, BUCKET, ART, LEDGER, LOCAL, CAP_HOURS, CAP_USD
    RUN = run
    BUCKET = f"hf://buckets/cyu-later/nd-figures/chain-choice/{RUN}"
    if run == "m14-reliability-1":
        if experiment != "m14-strategy-reliability" or hours > 4 or usd > 10:
            raise ValueError("Invalid m14 reliability budget or experiment")
        BUCKET = f"hf://buckets/cyu-later/nd-figures/strategy-decomposition/{RUN}"
    if run == "three-step-recovery-1":
        if experiment != "three-step-recovery" or hours > 12 or usd > 30:
            raise ValueError("Invalid three-step study budget or experiment")
        BUCKET = f"hf://buckets/cyu-later/nd-figures/strategy-decomposition/{RUN}"
    if run == "base-screen-1":
        if experiment != "base-strategy-screen" or hours > 54 or usd > 135:
            raise ValueError("Invalid base-screen campaign or budget")
        BUCKET = f"hf://buckets/cyu-later/nd-figures/strategy-decomposition/{RUN}"
    ART = ROOT / "experiments/strategy-decomposition" / experiment / "artifacts"
    LEDGER = ART / "launcher.json"
    LOCAL = Path.home() / ".cache/nd-rl/chain-choice" / RUN
    if run == "base-screen-1":
        default = Path.home() / ".cache/nd-rl/strategy-decomposition" / RUN
        LOCAL = Path(os.environ.get("ND_BASE_SCREEN_MIRROR", default)).expanduser().resolve()
    if run in ("m14-reliability-1", "three-step-recovery-1"):
        LOCAL = Path.home() / ".cache/nd-rl/strategy-decomposition" / RUN
    CAP_HOURS, CAP_USD = hours, usd


class CLIError(RuntimeError):
    def __init__(self, operation, code):
        self.code = code
        super().__init__(f"runpodctl {operation} failed ({code})")


def cli(*args, allow_missing=False):
    p = subprocess.run(["runpodctl", *args], capture_output=True, text=True, timeout=45)
    if p.returncode:
        try:
            error = json.loads(p.stderr.strip() or p.stdout.strip())
        except ValueError:
            error = {}
        if allow_missing and error.get("code") == "not_found":
            return NOT_FOUND
        raise CLIError(" ".join(args[:2]), error.get("code", "unknown"))
    return json.loads(p.stdout or "{}")


def secure_gpu_quote(inventory, candidates, ceiling):
    """Choose the lowest eligible secure quote, preserving preference on a tie."""
    catalog = inventory if isinstance(inventory, list) else inventory.get("gpus")
    if not isinstance(catalog, list):
        raise ValueError("Unexpected GPU catalog response; expected a list of GPU types")
    offers = []
    reasons = []
    for priority, gpu in enumerate(candidates):
        row = next((r for r in catalog if (r.get("gpuId") or r.get("id")) == gpu), None)
        if row is None:
            reasons.append(f"{gpu}: absent from available inventory")
            continue
        stock = str(row.get("stockStatus") or row.get("availability") or "").strip().lower()
        if (
            row.get("secureCloud", row.get("secure")) is False
            or row.get("available") is False
            or stock in {"none", "out of stock", "unavailable", "no stock"}
        ):
            reasons.append(f"{gpu}: no secure stock")
            continue
        raw = (
            row.get("securePricePerHr")
            if "securePricePerHr" in row
            else (row.get("price") or {}).get("secure")
        )
        try:
            rate = float(raw)
        except (TypeError, ValueError):
            rate = math.nan
        if not math.isfinite(rate) or rate <= 0:
            reasons.append(f"{gpu}: no positive secure hourly quote")
        elif rate > ceiling:
            reasons.append(f"{gpu}: ${rate:.2f}/h exceeds ceiling")
        else:
            offers.append((rate, priority, gpu))
    if not offers:
        raise ValueError(
            f"No eligible secure GPU at or below ${ceiling:.2f}/h. " + "; ".join(reasons)
        )
    rate, _, gpu = min(offers)
    return gpu, rate


def save(runs):
    tmp = LEDGER.with_suffix(".tmp")
    tmp.write_text(json.dumps(runs, indent=2) + "\n")
    tmp.replace(LEDGER)


def append_spend(rec, event):
    with SPEND.open("a") as out:
        utc = time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime())
        note = f"{RUN} {event}, {rec['gpu']}, rate ceiling ${rec['rate']:.2f}/h"
        if "actual_rate" in rec:
            note += f", pod rate ${rec['actual_rate']:.2f}/h"
        if "end" in rec:
            hours = (rec["end"] - rec["start"]) / 3600
            note += f", elapsed bound {hours:.3f} h; reconcile console billing"
        print(f"| {utc} | {rec['id']} | {note} | | | |", file=out)


def remaining(runs, rate):
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("hourly rate ceiling must be positive and finite")
    hours = sum((r["end"] - r["start"]) / 3600 for r in runs)
    spent = sum((r["end"] - r["start"]) / 3600 * r.get("actual_rate", r["rate"]) for r in runs)
    return int(3600 * min(CAP_HOURS - hours, (CAP_USD - spent) / rate))


def current(rec):
    info = cli("pod", "get", rec["id"], allow_missing=True)
    if info is NOT_FOUND:
        return None
    if info.get("id") != rec["id"] or info.get("name") != rec["name"]:
        raise ValueError("pod identity mismatch")
    if (
        str(info.get("runtimeStatus", "")).lower() == "terminated"
        or info.get("desiredStatus") == "TERMINATED"
    ):
        return None
    return info


def terminate(rec, runs):
    """Read back deletion; a network error never establishes disappearance."""
    until = time.monotonic() + 125
    requested = False
    while time.monotonic() < until:
        try:
            if current(rec) is None:
                rec["end"] = time.time()
                save(runs)
                append_spend(rec, "END confirmed")
                return
            if not requested:
                cli("pod", "delete", rec["id"], allow_missing=True)
            requested = not requested
        except (RuntimeError, subprocess.TimeoutExpired):
            requested = False
        time.sleep(3)
    raise RuntimeError(f"termination UNCONFIRMED for {rec['id']}; rerun cleanup")


def restore_id(rec):
    # A timed-out create may have succeeded. Reconcile the unique persisted creation nonce first.
    info = cli("pod", "list")
    pods = info if isinstance(info, list) else info.get("pods", [])
    matches = [p["id"] for p in pods if p.get("name") == rec["name"]]
    if len(matches) != 1:
        raise RuntimeError(
            f"create receipt unresolved for {rec['name']}; inspect RunPod before retrying"
        )
    return matches[0]


def timed(argv, deadline, **kwargs):
    left = deadline - time.time()
    if left <= 0:
        raise TimeoutError("launch deadline reached")
    return subprocess.run(argv, timeout=left, check=True, **kwargs)


def run_remote(rec, runs, bundle, retry):
    hard = rec["deadline"]
    # Include setup, transfer and termination in both caps. Avoid losing a pod to an SSH boot hang.
    boot_deadline = min(hard - 200, time.time() + 1200)
    while time.time() < boot_deadline:
        info = current(rec)
        if info is None:
            raise RuntimeError("pod terminated before startup")
        rate = info.get("costPerHr") or info.get("cost") or info.get("adjustedCostPerHr")
        if rate is not None:
            actual = float(rate)
            if not math.isfinite(actual) or actual <= 0:
                raise ValueError("pod price outside launch ceiling")
            rec["actual_rate"] = actual
            if actual > rec["rate"]:
                raise ValueError("pod rate exceeds ceiling")
        if rec.get("actual_rate"):
            try:
                addr = cli("ssh", "info", rec["id"])
            except RuntimeError:
                addr = {}
            if not (addr.get("ip") and addr.get("port")):
                # runpodctl 3.1.1: `ssh info` may lag `pod get`, which already has the address.
                addr = info.get("ssh") or {}
            if addr.get("ip") and addr.get("port"):
                break
        time.sleep(5)
    else:
        raise TimeoutError("pod rate or SSH address unconfirmed")
    save(runs)
    key = addr.get("ssh_key") or {}
    ident = Path(key.get("path") or "~/.runpod/ssh/runpodctl-ssh-key").expanduser()
    ssh = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"UserKnownHostsFile={ART / ('hosts-' + rec['id'])}",
        "-i",
        str(ident),
        "-p",
        str(int(addr["port"])),
        f"root@{addr['ip']}",
    ]
    # Verify the transfer before executing anything on the new pod.
    screen = "job" in rec
    remote = "/workspace/base-screen/bundle" if screen else "/workspace/chain-choice/bundle"
    pid_file = f"{remote}/worker.pid"
    if screen:
        # Arm the deadline on first SSH contact, before the potentially long bundle upload.
        guard = Path(__file__).with_name("base_screen_worker.py")
        with guard.open("rb") as stream:
            timed(
                [
                    *ssh,
                    f"mkdir -p {remote} && cd {remote} && cat > ../guard.py && "
                    f"(nohup python3 ../guard.py {rec['job']} {rec['id']} {int(hard)} "
                    f"{int(retry)} --run-id {RUN} "
                    f"> startup.log 2>&1 </dev/null & echo $! > worker.pid)",
                ],
                min(hard - 210, time.time() + 30),
                stdin=stream,
            )
    with bundle.open("rb") as stream:
        timed(
            [
                *ssh,
                f"set -e; mkdir -p {remote}; cd {remote}; cat > bundle.tar; "
                f"echo '{rec['bundle']}  bundle.tar' | sha256sum -c -; "
                "tar -xf bundle.tar; rm bundle.tar",
            ],
            hard - 200,
            stdin=stream,
        )
    if screen:
        timed([*ssh, f"touch {remote}/bundle.ready"], hard - 210)
    else:
        script = f"{remote}/code/strategy-decomposition/runpod/chain_choice_worker.sh"
        worker = f"bash {script} {RUN} {int(hard)} {int(retry)}"
        timed(
            [*ssh, f"nohup {worker} > {remote}/startup.log 2>&1 </dev/null & echo $! > {pid_file}"],
            min(hard - 180, time.time() + 30),
        )
    # SSH can disconnect while sampling. The worker stays detached and owns its deadline.
    while time.time() < hard - 30:
        try:
            if current(rec) is None:
                return
            probe = subprocess.run(
                [*ssh, f'kill -0 "$(cat {pid_file})" 2>/dev/null'], capture_output=True, timeout=15
            )
            if probe.returncode == 1:
                return
        except (CLIError, subprocess.TimeoutExpired):
            pass
        time.sleep(min(15, max(0, hard - 30 - time.time())))


def hf_bucket(*args):
    env = os.environ.copy()
    dotenv = ROOT / ".env"
    if not env.get("HF_TOKEN") and dotenv.is_file():
        # Only pass the repo's HF credential to this child. Other .env entries may
        # be credentials for unrelated services.
        for line in dotenv.read_text().splitlines():
            match = re.fullmatch(r"\s*(?:export\s+)?HF_TOKEN\s*=\s*(.*)", line)
            if match:
                parts = shlex.split(match[1], comments=True)
                if len(parts) == 1:
                    env["HF_TOKEN"] = parts[0]
    subprocess.run([HF, "buckets", *args, "--format", "quiet"], env=env, check=True)


def screen_receipt(rec):
    directory = LOCAL / "jobs" / rec["job"]
    marker = directory / f"exit-{rec['id']}.json"
    if not marker.is_file():
        return None
    receipt = json.loads(marker.read_text())
    if (receipt.get("pod"), receipt.get("job")) != (rec["id"], rec["job"]):
        raise RuntimeError(f"Unexpected receipt in {marker}")
    return receipt["exit"]


def pull():
    LOCAL.mkdir(parents=True, exist_ok=True)
    hf_bucket("sync", BUCKET, str(LOCAL))


def pull_job(job):
    folder = LOCAL / "jobs" / job
    folder.mkdir(parents=True, exist_ok=True)
    hf_bucket("sync", f"{BUCKET}/jobs/{job}", str(folder))


def main(a):
    if getattr(a, "run_id", None):
        configure(a.run_id, a.experiment, a.max_hours, a.max_usd)
    if getattr(a, "bundle", None) is None and a.command in ("plan", "run"):
        a.bundle = ART / f"{RUN}.tar"
    ART.mkdir(parents=True, exist_ok=True)
    if a.command == "pull" and RUN not in GUARDED_RUNS:
        pull()
        return
    with (ART / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runs = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
        if a.command == "pull":
            pull()
            for rec in runs:
                if "end" not in rec or not rec.get("id"):
                    continue
                rc = screen_receipt(rec)
                if rc == 0:
                    rec["completed"] = True
                    print(f"{rec['job']} completed; results in {LOCAL / 'jobs' / rec['job']}")
                else:
                    print(
                        f"{rec['job']} pod {rec['id']}: "
                        + ("no exit receipt" if rc is None else f"worker exit {rc}")
                        + f"; inspect {LOCAL / 'jobs' / rec['job'] / 'worker.log'}"
                    )
            save(runs)
            return
        if runs and "end" not in runs[-1]:
            if a.command != "cleanup":
                raise ValueError("recorded pod still unconfirmed; use cleanup")
            rec = runs[-1]
            if "id" not in rec:
                rec["id"] = restore_id(rec)
                save(runs)
            terminate(rec, runs)
            return
        if a.command == "cleanup":
            print("No outstanding pod in the run ledger")
            return
        seconds = remaining(runs, a.max_hourly_rate)
        if seconds <= 240:
            raise ValueError("insufficient remaining budget for startup and cleanup")
        with a.bundle.open("rb") as stream:
            bundlehash = hashlib.file_digest(stream, "sha256").hexdigest()
        screen = RUN in GUARDED_RUNS
        history = runs
        if screen:
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", getattr(a, "job", "") or ""):
                raise ValueError("Base-screen launch requires a job ID")
            history = [rec for rec in runs if rec.get("job") == a.job]
            if getattr(a, "max_job_seconds", None) is not None:
                spent_seconds = sum(r["end"] - r["start"] for r in history)
                seconds = min(seconds, int(a.max_job_seconds - spent_seconds))
                if seconds <= 240:
                    raise ValueError("Insufficient remaining time for this job")
            with tarfile.open(a.bundle) as archive:
                members = archive.getmembers()
                names = {str(Path(m.name)) for m in members}
                required = {
                    "SHA256SUMS",
                    "code/strategy-decomposition/runpod/setup.sh",
                    f"inputs/jobs/{a.job}.sh",
                }
                if (
                    not required <= names
                    or names & {"bundle.ready", "worker.pid", "startup.log", "bundle.tar"}
                    or len(names) != len(members)
                    or any(
                        (not m.isfile() and not m.isdir())
                        or Path(m.name).is_absolute()
                        or ".." in Path(m.name).parts
                        for m in members
                    )
                    or any(
                        not m.isfile() or not m.size
                        for m in members
                        if str(Path(m.name)) in required
                    )
                ):
                    raise ValueError("Invalid base-screen job bundle")
        rebundled = getattr(a, "rebundled", False)
        repairs = getattr(a, "bundle_repairs", ())
        if not rebundled and any(
            r["bundle"] != bundlehash and (r.get("job"), r["bundle"], bundlehash) not in repairs
            for r in history
        ):
            if screen:
                raise ValueError("Retry requires the frozen base-screen bundle or its repair")
            raise ValueError("retry must use the same frozen bundle (or pass --rebundled)")
        print(
            f"{RUN}: one {' or '.join((a.gpu, *getattr(a, 'gpu_alternatives', ())))}, "
            f"at most {seconds} seconds from creation, writing to {BUCKET}",
            flush=True,
        )
        if a.command == "plan":
            return
        if history and not a.retry:
            raise ValueError("previous attempt exists; use --retry to spend the remaining budget")
        if history and history[-1].get("completed"):
            raise ValueError("evaluation already complete")
        if screen:
            # The campaign prefix can be absent before the first job; check access
            # to the private bucket itself before spending anything.
            hf_bucket("ls", "cyu-later/nd-figures")
        inventory = cli("gpu", "list")
        gpu, quote = secure_gpu_quote(
            inventory, (a.gpu, *getattr(a, "gpu_alternatives", ())), a.max_hourly_rate
        )
        print(f"Creating one {gpu} at the catalog quote of ${quote:.2f}/h", flush=True)
        start = time.time()
        rec = dict(
            name=f"nd-{RUN}-{secrets.token_hex(8)}",
            start=start,
            deadline=int(start + seconds),
            gpu=gpu,
            rate=a.max_hourly_rate,
            bundle=bundlehash,
        )
        if screen:
            rec["job"] = a.job
        runs.append(rec)
        save(runs)
        try:
            answer = cli(
                "pod",
                "create",
                "--name",
                rec["name"],
                "--template-id",
                "runpod-torch-v280",
                "--gpu-id",
                gpu,
                "--gpu-count",
                "1",
                "--min-cuda-version",
                "12.8",
                "--cloud-type",
                "SECURE",
                "--container-disk-in-gb",
                "40",
                "--ports",
                "22/tcp",
                "--ssh",
                "--env",
                json.dumps({"HF_TOKEN": "{{ RUNPOD_SECRET_NDRL_SECRET }}"}),
            )
            rec["id"] = answer["id"]
            if not re.fullmatch("[a-zA-Z0-9_-]+", rec["id"]):
                raise ValueError("invalid create receipt")
            save(runs)
            append_spend(rec, "START")
            run_remote(rec, runs, a.bundle, bool(history) if screen else len(runs) > 1)
        except CLIError as error:
            if "id" not in rec and error.code in {
                "bad_request",
                "unauthorized",
                "forbidden",
                "insufficient_capacity",
                "insufficient_funds",
                "usage_error",
                "not_found",
            }:
                runs.pop()
                save(runs)
            raise
        finally:
            if rec in runs and "id" not in rec:
                rec["id"] = restore_id(rec)
                save(runs)
            if rec in runs:
                terminate(rec, runs)
        if screen and getattr(a, "pull_job_only", False):
            pull_job(a.job)
        else:
            pull()
        if screen:
            if screen_receipt(rec) != 0:
                raise RuntimeError(
                    f"No successful receipt; inspect {LOCAL / 'jobs' / a.job / 'worker.log'}"
                )
        else:
            status = (LOCAL / "worker.status").read_text().splitlines()
            if f"pod={rec['id']}" not in status or "exit=0" not in status:
                raise RuntimeError("worker did not complete; inspect durable outputs")
            for s in range(3):
                for arm in ("stage1", "expert-r5", "replay-r5"):
                    if not (LOCAL / f"s{s}" / arm / "proofs.complete.json").is_file():
                        raise RuntimeError("incomplete durable readout")
        rec["completed"] = True
        save(runs)
        print(f"Evaluation synced to {LOCAL}; pod {rec['id']} confirmed terminated")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "pull", "cleanup"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", default="cc-r5-1")
        p.add_argument("--experiment", default="chain-choice")
        p.add_argument("--max-hours", type=float, default=4.0)
        p.add_argument("--max-usd", type=float, default=10.0)
        if name in ("plan", "run"):
            p.add_argument("--gpu", default="NVIDIA A100 80GB PCIe")
            p.add_argument("--max-hourly-rate", type=float, required=True)
            p.add_argument("--bundle", type=Path, default=None)
        if name == "run":
            p.add_argument("--retry", action="store_true")
            p.add_argument("--rebundled", action="store_true", help="retry with a repacked bundle")
    main(ap.parse_args())
