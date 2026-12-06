"""Build a deterministic, data-minimal full-K12 control bundle for the base screen."""

import argparse
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from base_screen import (  # noqa: E402
    EVAL,
    EXPERIMENT,
    K12,
    QUOTAS,
    RETAINED,
    TRAINING,
    panel,
    sha256_file,
)
from base_screen_score import FULL_SEED0  # noqa: E402
from encoder import verify_manifest  # noqa: E402

# Runtime imports of the existing scorer reach these parser modules. No data
# directories or local caches are included by recursive archive globs.
PARSERS = (
    "experiments/current/r1_cot/vendor/nd_data.py",
    "textbook_problem/check.py",
    "textbook_problem/lean.py",
    "textbook_problem/logic.py",
    "textbook_problem/ndprove.py",
    "textbook_problem/other_sources.py",
    "textbook_problem/pdf_sources.py",
    "textbook_problem/transcribe.py",
    "ws3/data.py",
    "ws3/ndpath.py",
    "ws3/fork_pin/nd_verify/__init__.py",
    "ws3/fork_pin/nd_verify/verify.py",
    "ws3/fork_pin/tokenizer.py",
)
STRATEGY = (
    "base_screen",
    "base_screen_control",
    "base_screen_score",
    "base_screen_templates",
    "build_base_screen_eval",
    "build_chain_recovery",
    "build_omitted_k12",
    "chain_choice_panel",
    "encoder",
    "factor",
    "generators",
    "normalize",
    "proof_methods",
    "score",
)


def build(model, out, fork, checkpoint, *, holdout=False):
    if verify_manifest() or (not holdout and sha256_file(checkpoint) != FULL_SEED0):
        raise ValueError("Control checkpoint or environment differs from the registered pin")
    pin = json.loads((HERE.parent / "pinned/MANIFEST.json").read_text())["source"]["git_head"]
    files = [ROOT / "code" / p for p in PARSERS]
    files += [HERE.parent / f"{p}.py" for p in STRATEGY]
    files += [ROOT / "code/divergence/state_visit.py", HERE / "setup.sh"]
    for folder in (HERE.parent / "pinned", ROOT / "code/textbook_problem/lean_tools"):
        manifest = folder / "MANIFEST.json"
        files.append(manifest)
        for name, expected in json.loads(manifest.read_text())["files"].items():
            path = folder / name
            if sha256_file(path) != expected:
                raise ValueError(f"Pinned bundle input differs: {path}")
            files.append(path)
    files += [EXPERIMENT / f for f in ("synthetic-manifest.json", "omitted-k12-manifest.json")]
    if holdout:
        files.append(EXPERIMENT / "training-manifest.json")
        files += [
            HERE.parent / name
            for name in ("base_screen_holdout.py", "encoded_overlap.py", "train_driver.py")
        ]
    for split in QUOTAS:
        panel(model, split)
        files += [EVAL / model / f"{split}{suffix}.jsonl" for suffix in ("", ".refs")]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        archive = Path(temp) / "bundle.tar"
        with tarfile.open(archive, "w") as dest:
            sums = {}

            def add(name, data):
                if name in sums:
                    raise ValueError(f"Duplicate bundle member {name}")
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                dest.addfile(entry, io.BytesIO(data))
                sums[name] = hashlib.sha256(data).hexdigest()

            with tempfile.TemporaryFile() as blob:
                tracked = ["*.py", "data/heldout.jsonl"] if holdout else ["*.py"]
                subprocess.run(
                    ["git", "-C", fork, "archive", pin, "--", *tracked], stdout=blob, check=True
                )
                blob.seek(0)
                with tarfile.open(fileobj=blob) as sources:
                    for member in sources:
                        if member.isfile():
                            add("fork/" + member.name, sources.extractfile(member).read())
            for file in sorted(files):
                add(str(file.relative_to(ROOT)), file.read_bytes())
            if holdout:
                from build_base_screen_pools import export

                pool = Path(temp) / "train.jsonl"
                export(K12, TRAINING, model, pool)
                packed = io.BytesIO()
                with gzip.GzipFile(fileobj=packed, mode="wb", compresslevel=1, mtime=0) as gz:
                    gz.write(pool.read_bytes())
                add("inputs/train.jsonl.gz", packed.getvalue())
                job, module = "train", "base_screen_holdout"
            else:
                add("weights/" + checkpoint.name, checkpoint.read_bytes())
                job, module = "control", "base_screen_control"
            add(
                f"inputs/jobs/{model}-{job}.sh",
                b'set -eu\nexport PATH="$HOME/.elan/bin:$PATH"\n'
                + f"exec python3 -u code/strategy-decomposition/{module}.py\n".encode(),
            )
            add("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in sorted(sums.items())).encode())
        if out.exists():
            if sha256_file(out) != sha256_file(archive):
                raise FileExistsError(f"Existing bundle has a different hash: {out}")
        else:
            os.link(archive, out)
    print(f"{sha256_file(out)}  {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=RETAINED)
    p.add_argument("out", type=Path)
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--fork", type=Path, default=Path.home() / ".cache/nd-rl/fork_dan")
    args = p.parse_args()
    build(
        args.model,
        args.out,
        args.fork,
        Path.home() / ".cache/nd-rl/dan_ckpts/stage1_best12_s0_b1200.pt",
        holdout=args.holdout,
    )
