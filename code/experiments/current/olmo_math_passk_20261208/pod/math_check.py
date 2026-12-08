#!/usr/bin/env python3
"""Identity and seed-collision checks over fetched samples (serrano; stdlib only).

    math_check.py <out root> [<out root> ...]    e.g. $MP_DATA/runs_<alias>/out
    math_check.py --control <sample.py> <model dir> <tokenizer dir> <problems.jsonl> <pids file>
                  [--python PY]                  (dry run only: needs the fake vLLM on PYTHONPATH)

Checks over every out/<tag>/<ckpt>/samples.jsonl.gz under the roots:
  1. identity: each row's (ckpt, pid, chunk) is unique across ALL jobs, and lies in its own job's
     range [chunk0, chunk0 + draws) for a pid of its job;
  2. fresh draws: no two rows with the same (ckpt, pid) have identical token ids, across jobs and
     attempts (a repeated seed with the same request order would reproduce whole responses);
  3. seeds: every attempt of every job (state/attempts.jsonl) has a distinct seed, and each equals
     math_lib.seed_for.
The control runs sample.py on the fake engine three times on the same requests: twice with one
seed, once with another, and counts identical outputs. Same seed -> every output identical (so
check 2 has power); different seeds -> none.
Prints CHECK_OK / CHECK_FAIL lines; exit 1 on any failure.
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import math_lib  # noqa: E402


def check_roots(roots: list[Path]) -> tuple[bool, list[str]]:
    msgs, ok = [], True
    keys: dict[tuple, str] = {}
    ids_seen: dict[tuple, str] = {}
    seeds: dict[int, str] = {}
    n_rows = n_jobs = n_att = 0
    bad_range = dup_key = dup_ids = 0
    for root in roots:
        for jd in sorted(root.glob("*/*/")):
            spec_p = jd / "spec.json"
            if not spec_p.exists():
                continue
            n_jobs += 1
            spec = json.loads(spec_p.read_text())
            job = f"{jd.parent.name}/{jd.name}"
            pids = {ln.split(":")[0] for ln in (jd / "pids.spec").read_text().split()}
            lo, hi = spec["chunk0"], spec["chunk0"] + spec["draws"]
            rows, _ = math_lib.read_gz_rows(jd / "samples.jsonl.gz")
            for r in rows:
                n_rows += 1
                if r["pid"] not in pids or not lo <= r["chunk"] < hi:
                    bad_range += 1
                k = (r["model"], r["pid"], r["chunk"], r.get("i", 0))
                if k in keys:
                    dup_key += 1
                keys[k] = job
                ik = (r["model"], r["pid"], r["ids"])
                if ik in ids_seen:
                    dup_ids += 1
                    if dup_ids <= 5:
                        msgs.append(
                            f"identical response: {r['model']} {r['pid']} in "
                            f"{ids_seen[ik]} and {job}"
                        )
                ids_seen[ik] = job
            ck_code = None
            cp = jd / "job.json"
            if cp.exists():
                ck_code = json.loads(cp.read_text()).get("ckpt_code")
            for ln in (
                (jd / "state" / "attempts.jsonl").read_text().splitlines()
                if (jd / "state" / "attempts.jsonl").exists()
                else []
            ):
                a = json.loads(ln)
                n_att += 1
                if a["seed"] in seeds:
                    ok = False
                    msgs.append(
                        f"repeated seed {a['seed']}: {seeds[a['seed']]} and {job} "
                        f"attempt {a['attempt']}"
                    )
                seeds[a["seed"]] = f"{job} attempt {a['attempt']}"
                off = int(a.get("seed_pod_offset", 0))
                if ck_code is not None and a["seed"] != math_lib.seed_for(
                    jd.parent.name, ck_code, a["attempt"], off
                ):
                    ok = False
                    msgs.append(
                        f"seed of {job} attempt {a['attempt']} is not "
                        "seed_for(tag, ckpt, attempt, pod offset)"
                    )
    ok = ok and bad_range == 0 and dup_key == 0 and dup_ids == 0
    msgs.insert(
        0,
        f"{'CHECK_OK' if ok else 'CHECK_FAIL'} jobs={n_jobs} rows={n_rows} attempts={n_att} "
        f"distinct_seeds={len(seeds)} out_of_range={bad_range} duplicate_keys={dup_key} "
        f"identical_responses={dup_ids}",
    )
    return ok, msgs


def control(
    sample_py: str, model: str, tok: str, problems: str, pids: str, py: str
) -> tuple[bool, str]:
    def run(seed: int, out: Path) -> list[str]:
        cmd = [
            py,
            sample_py,
            "--model",
            model,
            "--tokenizer",
            tok,
            "--name",
            "ctl",
            "--rev",
            "x",
            "--problems",
            problems,
            "--pids",
            f"@{pids}",
            "--n",
            "4",
            "--chunk",
            "1",
            "--seed",
            str(seed),
            "--job",
            "ctl",
            "--max_tokens",
            "400",
            "--order",
            "given",
            "--out",
            str(out),
        ]
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=dict(os.environ, FAKE_STEP_S="0.001", FAKE_LOAD_S="0"),
        )
        with gzip.open(out, "rt") as f:
            rows = [json.loads(ln) for ln in f]
        return [r["ids"] for r in sorted(rows, key=lambda r: (r["pid"], r["chunk"]))]

    with tempfile.TemporaryDirectory() as t:
        a = run(800100000, Path(t) / "a.jsonl.gz")
        b = run(800100000, Path(t) / "b.jsonl.gz")
        c = run(800300000, Path(t) / "c.jsonl.gz")
    same = sum(x == y for x, y in zip(a, b, strict=True))
    diff = sum(x == y for x, y in zip(a, c, strict=True))
    ok = same == len(a) and diff == 0
    return ok, (
        f"{'CONTROL_OK' if ok else 'CONTROL_FAIL'} same seed: {same}/{len(a)} identical responses; "
        f"different seeds: {diff}/{len(a)} identical"
    )


def main(argv: list[str]) -> int:
    if argv[:1] == ["--control"]:
        py = sys.executable
        if "--python" in argv:
            py = argv[argv.index("--python") + 1]
        ok, msg = control(*argv[1:6], py)
        print(msg)
        return 0 if ok else 1
    ok, msgs = check_roots([Path(a) for a in argv])
    print("\n".join(msgs))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
