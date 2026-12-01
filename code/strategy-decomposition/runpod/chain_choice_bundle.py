"""Assemble an allowlisted evaluation-only tarball and the digest the laptop checks."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / "experiments/strategy-decomposition/chain-choice/artifacts"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(out, inputs, cache, fork):
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((inputs / "manifest.json").read_text())
    if manifest["panel_sha256"] != digest(inputs / "panel.jsonl") or (
        manifest["groups"],
        manifest["k"],
        manifest["batch"],
    ) != (64, 32, 512):
        raise ValueError("unexpected panel or sampling configuration")
    expected = {f"s{s}/{arm}" for s in range(3) for arm in ("stage1", "expert-r5", "replay-r5")}
    if manifest["checkpoints"].keys() != expected:
        raise ValueError("expected nine distinct checkpoint entries")
    paths = {}
    for entry in manifest["checkpoints"].values():
        src = Path(entry["source"])
        if src.is_absolute() or ".." in src.parts or digest(cache / src) != entry["sha256"]:
            raise ValueError("invalid checkpoint source")
        paths[str(Path("weights") / src)] = cache / src
    for src in sorted(p for p in inputs.rglob("*") if p.is_file()):
        paths["inputs/" + str(src.relative_to(inputs))] = src
    strategy = HERE.parent
    files = [
        HERE / "setup.sh",
        HERE / "chain_choice_worker.sh",
        HERE / "chain_choice_launch.py",
        strategy / "chain_choice.py",
        strategy / "chain_choice_anyorder.py",
        strategy / "proof_methods.py",
        strategy / "factor.py",
        strategy / "encoder.py",
        strategy / "pinned/MANIFEST.json",
        *sorted((strategy / "pinned").rglob("*.py")),
        ROOT / "code/divergence/formula_kl.py",
        ROOT / "code/divergence/state_visit.py",
        ROOT / "code/textbook_problem/lean.py",
        *sorted((ROOT / "code/textbook_problem/lean_tools").glob("*.py")),
        ROOT / "code/textbook_problem/lean_tools/MANIFEST.json",
    ]
    for src in files:
        paths[str(src.relative_to(ROOT))] = src
    pin = json.loads((strategy / "pinned/MANIFEST.json").read_text())["source"]["git_head"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        archive = Path(temp) / "bundle.tar"
        hashes = {}

        def add_bytes(dest, name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            dest.addfile(info, io.BytesIO(data))
            hashes[name] = hashlib.sha256(data).hexdigest()

        with tarfile.open(archive, "w") as dest:
            with tempfile.TemporaryFile() as tmp:
                subprocess.run(
                    ["git", "-C", fork, "archive", pin, "--", "*.py"], stdout=tmp, check=True
                )
                tmp.seek(0)
                with tarfile.open(fileobj=tmp) as sources:
                    for member in sources:
                        if member.isfile():
                            add_bytes(
                                dest, "fork/" + member.name, sources.extractfile(member).read()
                            )
            for name, path in sorted(paths.items()):
                with path.open("rb") as stream:
                    info = tarfile.TarInfo(name)
                    info.size = path.stat().st_size
                    dest.addfile(info, stream)
                hashes[name] = digest(path)
            add_bytes(
                dest,
                "SHA256SUMS",
                "".join(f"{h}  {n}\n" for n, h in sorted(hashes.items())).encode(),
            )
        # Exclusive publish prevents two concurrent builds replacing an immutable bundle.
        os.link(archive, out)
    print(f"{digest(out)}  {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--inputs", type=Path, default=ART / "inputs")
    ap.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/nd-rl/chain-recovery/cr-k12drop-1"
    )
    ap.add_argument("--fork", type=Path, default=Path.home() / ".cache/nd-rl/fork_dan")
    a = ap.parse_args()
    build(a.out, a.inputs, a.cache, a.fork)
