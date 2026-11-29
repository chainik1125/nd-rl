"""Pack code, allowlisted chain-recovery inputs and Dan's control checkpoints for a GPU pod.

The control arm is not trained: Dan's best-cap12 Stage-1 checkpoint and his eight T1 ladder
checkpoints per seed are copied into inputs/control/ with `control.json` (realised Stage-1 steps
from each checkpoint's metadata, per-round training flags and attempt counts from his round_r.json).
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
ROOT = CODE.parent


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def checkpoint_extra(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)["extra"]


def control_metadata(fork, control_dir, seed):
    """Dan's historical run for one seed: file names, realised steps, per-round flags."""
    stage1 = control_dir / f"stage1_best12_s{seed}_b1200.pt"
    extra = checkpoint_extra(stage1)
    if extra["recipe"] != "best" or extra["records"] != 155000:
        raise ValueError(f"unexpected control Stage-1 metadata for seed {seed}: {extra}")
    run = fork / f"artifacts/bs/la_T1_best12_s{seed}"
    ladder_args = json.loads((run / "args.json").read_text())
    if ladder_args["train"] != "data/kh/train_k12.jsonl" or ladder_args["seed"] != seed:
        raise ValueError(f"unexpected control ladder arguments for seed {seed}")
    rounds = {}
    cumulative = 0
    for r in range(1, ladder_args["rounds"] + 1):
        stats = json.loads((run / f"round_{r}.json").read_text())
        cumulative += stats["target_samples"]
        trained = stats["mix_rl_records"] > 0
        rounds[str(r)] = {
            "file": f"la_T1_best12_s{seed}_r{r}.pt",
            "trained": trained,
            "updates": ladder_args["ft_steps"] if trained else 0,
            "mix_rl_records": stats["mix_rl_records"],
            "target_samples": stats["target_samples"],
            "training_rollouts": cumulative,
            "secs": stats["secs"],
        }
    keep = ("train", "retain", "k", "temperature", "ft_steps", "ft_lr", "rl_weight")
    return {
        "stage1": {
            "file": stage1.name,
            "steps": extra["steps"],
            "secs": extra["secs"],
            "records": extra["records"],
            "n_params": extra["n_params"],
        },
        "ladder_args": {k: ladder_args[k] for k in (*keep, "max_per_thm", "batch", "rounds")},
        "rounds": rounds,
    }


def build(folder, fork, art, control, control_dir, seeds):
    pin = json.loads((HERE.parent / "pinned/MANIFEST.json").read_text())["source"]["git_head"]
    checkout = folder / "fork"
    checkout.mkdir()
    # Archive committed Python sources. Stage only the specific data files needed below.
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["git", "-C", fork, "archive", pin, "--", "*.py"], stdout=archive, check=True
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tar:
            for member in tar.getmembers():
                if member.isfile():
                    dst = checkout / member.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as src, dst.open("wb") as dest:
                        shutil.copyfileobj(src, dest)
    (checkout / ".git_sha").write_text(pin + "\n")
    for rel in ("data/heldout.jsonl", "data/ladder/transfer.jsonl"):
        copy(fork / rel, checkout / rel)
    for rel, keys in [
        ("targets/validation_36.jsonl", {"thm"}),
        (
            "data/ladder/rl_targets.jsonl",
            {"name", "thm", "prompt", "key", "n_lines", "gen_lines", "source", "schema"},
        ),
    ]:
        dst = checkout / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with (fork / rel).open() as src, dst.open("w") as dest:
            for line in src:
                obj = json.loads(line)
                print(json.dumps({k: v for k, v in obj.items() if k in keys}), file=dest)
    for path in [
        *(
            HERE.parent / name
            for name in (
                "run_chain.py",
                "train_driver.py",
                "panel_report.py",
                "encoded_overlap.py",
                "score.py",
                "encoder.py",
                "proof_methods.py",
                "factor.py",
            )
        ),
        *HERE.glob("*.sh"),
        *(HERE.parent / "pinned").rglob("*.py"),
        HERE.parent / "pinned/MANIFEST.json",
        CODE / "divergence/state_visit.py",
        CODE / "textbook_problem/lean.py",
        *(CODE / "textbook_problem/lean_tools").glob("*.py"),
        CODE / "textbook_problem/lean_tools/MANIFEST.json",
    ]:
        copy(path, folder / path.relative_to(ROOT))
    manifest = json.loads((art / "manifest.json").read_text())
    if set(manifest["files"]) != {
        "holdout_k12.jsonl.gz",
        "panel.jsonl",
        *(f"replay_s{i}.jsonl" for i in range(3)),
    }:
        raise ValueError("unexpected experiment manifest")
    copy(control, folder / "inputs/train_k12.jsonl.gz")
    copy(art / "manifest.json", folder / "inputs/manifest.json")
    for name in manifest["files"]:
        copy(art / name, folder / "inputs" / name)
    control_meta = {str(seed): control_metadata(fork, control_dir, seed) for seed in seeds}
    for meta in control_meta.values():
        for entry in (meta["stage1"], *meta["rounds"].values()):
            copy(control_dir / entry["file"], folder / "inputs/control" / entry["file"])

    def hashes():
        out = {}
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                with path.open("rb") as f:
                    out[str(path.relative_to(folder))] = hashlib.file_digest(
                        f, "sha256"
                    ).hexdigest()
        return out

    checks = hashes()
    for meta in control_meta.values():
        for entry in (meta["stage1"], *meta["rounds"].values()):
            entry["sha256"] = checks["inputs/control/" + entry["file"]]
    (folder / "inputs/control/control.json").write_text(
        json.dumps(
            {
                "source": {
                    "checkpoints": str(control_dir),
                    "run_records": "fork artifacts/bs/la_T1_best12_s{seed}/{args,round_r}.json",
                    "published": "hf://buckets/dan-pandori/nd-rl/best-state/ckpts/bs/",
                },
                "seeds": control_meta,
            },
            indent=1,
        )
    )
    checks = hashes()
    for name, item in manifest["files"].items():
        if checks["inputs/" + name] != item["sha256"]:
            raise ValueError(f"input hash mismatch: {name}")
    if checks["inputs/train_k12.jsonl.gz"] != manifest["inputs"]["k12"]["sha256"]:
        raise ValueError("control hash mismatch")
    (folder / "SHA256SUMS").write_text("".join(f"{h}  {p}\n" for p, h in checks.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fork", type=Path, default=Path.home() / ".cache/nd-rl/fork_dan")
    parser.add_argument(
        "--art",
        type=Path,
        default=ROOT / "experiments/strategy-decomposition/chain-recovery/artifacts/k12-drop-s0",
    )
    parser.add_argument(
        "--control", type=Path, default=ROOT / "data/pretrain_data/dan/train_k12.jsonl.gz"
    )
    parser.add_argument(
        "--control-dir",
        type=Path,
        default=Path.home() / ".cache/nd-rl/kaggle_dataset/ckpts",
        help="Dan's stage1_best12_s*_b1200.pt and la_T1_best12_s*_r*.pt",
    )
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new bundle directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        build(
            bundle,
            args.fork,
            args.art,
            args.control,
            args.control_dir,
            [int(s) for s in args.seeds.split(",")],
        )
        bundle.rename(args.out)
