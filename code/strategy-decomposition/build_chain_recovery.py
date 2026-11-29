"""Build the chain-recovery inputs from K12: dropped-chain holdout pool, frozen replay draws, panel.

The control is the original K12 file. The holdout pool is K12 with every row whose written proof
exposes Apply → Apply left out; nothing is added. The replay draws are 20,000 rows per seed from the
rows both arms share, in a frozen order. The panel is 128 fresh forward-chain and 128 fresh
curried-application theorems, class-disjoint from K12 and every repository evaluation set, with
Lean-checked references.

Example (paths relative to the repository root; the output directory must not exist):

    code/.venv/bin/python code/strategy-decomposition/build_chain_recovery.py \
        --k12 data/pretrain_data/dan/train_k12.jsonl.gz \
        --out experiments/strategy-decomposition/chain-recovery/artifacts/k12-drop-s0
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "textbook_problem"))
import check as audit  # noqa: E402
import lean  # noqa: E402
from data import canon_key, thm_of_prompt  # noqa: E402
from generators import generate  # noqa: E402
from normalize import exposure  # noqa: E402
from proof_methods import decompose, nd  # noqa: E402
from score import verdict  # noqa: E402

PANEL = {"forward_chain": "argument only", "curried_application": "function only"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def md5_uncompressed(path: Path) -> str:
    digest = hashlib.md5()
    with gzip.open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for row in stream:
            if row.strip():
                yield json.loads(row)


class Profile:
    """Distribution of certificate rows: rules, composition types, premises, depth, length."""

    def __init__(self):
        self.rows = 0
        self.rules = Counter()
        self.pairs = Counter()
        self.prem = Counter()
        self.depth = Counter()
        self.lengths = Counter()

    def add(self, row, lines, plan):
        self.rows += 1
        self.rules.update(line.rule for line in lines)
        self.pairs.update(plan.composition_types(used_only=False))
        self.prem[row["n_prem"]] += 1
        self.depth[max(line.depth for line in lines)] += 1
        self.lengths[row["n_lines"]] += 1

    def minus(self, other: Profile) -> Profile:
        out = Profile()
        out.rows = self.rows - other.rows
        for name in ("rules", "pairs", "prem", "depth", "lengths"):
            mine, theirs = getattr(self, name), getattr(other, name)
            setattr(
                out, name, Counter({k: v - theirs[k] for k, v in mine.items() if v - theirs[k]})
            )
        return out

    def summary(self) -> dict:
        total = sum(self.rules.values())
        return {
            "rows": self.rows,
            "rule_share": {r: round(c / total, 4) for r, c in sorted(self.rules.items())},
            "composition_type_rows": {f"{a} -> {b}": c for (a, b), c in sorted(self.pairs.items())},
            "n_prem": dict(sorted(self.prem.items())),
            "max_box_depth": dict(sorted(self.depth.items())),
            "n_lines": dict(sorted(self.lengths.items())),
        }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--k12", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay-seeds", default="0,1,2")
    parser.add_argument("--replay-rows", type=int, default=20000)
    parser.add_argument("--panel-seed", type=int, default=0)
    parser.add_argument("--panel-size", type=int, default=128, help="prompts per stratum")
    parser.add_argument("--lean-workers", type=int, default=None)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a fresh output directory")
    if lean.verify_manifest():
        raise SystemExit("Lean tool hashes differ from lean_tools/MANIFEST.json")
    args.out.mkdir(parents=True)
    steps = []

    def step(msg, **kw):
        print(msg, flush=True)
        steps.append({"msg": msg, **kw})

    # 1. Scan K12: written exposure per row, class keys, distribution profiles.
    exposed_idx = []
    hidden, idle_only, roles = [], [], Counter()
    k12_keys = set()
    everything, dropped = Profile(), Profile()
    for i, row in enumerate(read_rows(args.k12)):
        lines = nd.parse_proof(row["proof"].split())
        plan = decompose(lines)
        exp = exposure(lines)
        everything.add(row, lines, plan)
        if exp["normalised"] and not exp["written"]:
            hidden.append(i)
        if exp["written"] and not exp["normalised"]:
            idle_only.append(i)
        if exp["written"]:
            exposed_idx.append(i)
            dropped.add(row, lines, plan)
            roles[" + ".join(sorted(plan.application_roles(used_only=False)))] += 1
        k12_keys |= audit.keys(row["prompt"])
    exposed = set(exposed_idx)
    kept = everything.minus(dropped)
    step(
        "scanned K12",
        rows=everything.rows,
        exposed=len(exposed_idx),
        hidden_chains=len(hidden),
        idle_chains=len(idle_only),
        dropped_by_length=dict(sorted(dropped.lengths.items())),
    )
    k12_input = {
        "path": str(args.k12),
        "sha256": sha256_file(args.k12),
        "md5_uncompressed": md5_uncompressed(args.k12),
        "rows": everything.rows,
    }

    # 2. Exclusion index for the panel: every repository reference set plus K12 itself.
    refs = audit.reference_sets()
    reserved = set(k12_keys)
    for keys in refs.values():
        reserved |= set(keys)
    step("built exclusion index", reference_sets=sorted(refs), keys=len(reserved))

    # 3. Holdout pool = K12 without the exposed rows, in K12 order; replay draws from the kept rows.
    holdout_path = args.out / "holdout_k12.jsonl.gz"
    seeds = [int(s) for s in args.replay_seeds.split(",")]
    kept_idx = [i for i in range(everything.rows) if i not in exposed]
    replay_choice = {s: set(random.Random(s).sample(kept_idx, args.replay_rows)) for s in seeds}
    replay_rows = {s: {} for s in seeds}
    residual = Counter()
    with gzip.open(holdout_path, "wt") as out:
        for i, row in enumerate(read_rows(args.k12)):
            if i in exposed:
                continue
            for s in seeds:
                if i in replay_choice[s]:
                    replay_rows[s][i] = {
                        "prompt": row["prompt"],
                        "proof": row["proof"],
                        "n_lines": row["n_lines"],
                    }
            exp = exposure(nd.parse_proof(row["proof"].split()))
            residual["written"] += exp["written"]
            residual["normalised"] += exp["normalised"]
            out.write(json.dumps(row) + "\n")
    if residual["written"]:
        raise SystemExit("holdout pool still exposes a written chain")
    step(
        "wrote holdout pool",
        path=str(holdout_path),
        rows=kept.rows,
        residual_exposure=dict(residual),
    )

    replay_files = {}
    for s in seeds:
        order = list(replay_rows[s])
        random.Random(s).shuffle(order)
        path = args.out / f"replay_s{s}.jsonl"
        with open(path, "w") as out:
            for i in order:
                out.write(json.dumps(replay_rows[s][i]) + "\n")
        replay_files[f"replay_s{s}.jsonl"] = {
            "rows": len(order),
            "sha256": sha256_file(path),
            "source_rows_sha256": hashlib.sha256(json.dumps(order).encode()).hexdigest(),
        }
    step("wrote replay draws", files=replay_files)

    # 4. Fresh evaluation panel, class-disjoint from everything above, references Lean-checked.
    panel = []
    prng = random.Random(args.panel_seed)
    panel_rejects = Counter()
    for name, stratum in PANEL.items():
        count = 0
        for _ in range(args.panel_size * 500):
            if count == args.panel_size:
                break
            row = generate(name, prng)
            keys = audit.keys(row["prompt"])
            if keys & reserved:
                panel_rejects["class overlap"] += 1
                continue
            read = verdict(row["proof"])
            if not read["qualifies"] or read["role"] != stratum:
                raise SystemExit(f"generator {name} produced a reference without its role")
            reserved |= keys
            thm = thm_of_prompt(row["prompt"])
            key = canon_key(thm)
            panel.append(
                dict(
                    row,
                    thm=thm,
                    key=key,
                    stratum=stratum,
                    name=f"panel_{hashlib.sha256(key.encode()).hexdigest()[:16]}",
                )
            )
            count += 1
        if count < args.panel_size:
            raise SystemExit(f"could not fill the {name} stratum")
    ok = lean.check([(r["prompt"], r["proof"]) for r in panel], workers=args.lean_workers)
    if not all(ok):
        raise SystemExit(f"Lean rejected {ok.count(False)} panel references")
    panel_path = args.out / "panel.jsonl"
    with open(panel_path, "w") as out:
        for row in panel:
            out.write(json.dumps(row) + "\n")
    step("wrote panel", path=str(panel_path), rows=len(panel), rejected=dict(panel_rejects))

    # 5. Manifest.
    lean_version = subprocess.run(
        [lean.lean_check.find_lean(), "--version"], capture_output=True, text=True
    ).stdout.strip()
    manifest = {
        "built_on": datetime.date.today().isoformat(),
        "design": "drop: K12 minus every row with a written Apply -> Apply chain; nothing added",
        "exposure_rule": "written",
        "seeds": {"replay": seeds, "panel": args.panel_seed},
        "lean": lean_version,
        "inputs": {"k12": k12_input},
        "reference_sets": sorted(refs),
        "k12": {
            "rows": everything.rows,
            "exposed_rows": len(exposed_idx),
            "roles": dict(roles),
            "hidden_chain_rows": hidden,
            "idle_chain_rows": idle_only,
            "per_length": dict(sorted(everything.lengths.items())),
        },
        "dropped": dropped.summary(),
        "kept": kept.summary(),
        "files": {
            "holdout_k12.jsonl.gz": {
                "rows": kept.rows,
                "sha256": sha256_file(holdout_path),
                "md5_uncompressed": md5_uncompressed(holdout_path),
                "residual_exposure": dict(residual),
                "per_length": dict(sorted(kept.lengths.items())),
            },
            **replay_files,
            "panel.jsonl": {
                "rows": len(panel),
                "sha256": sha256_file(panel_path),
                "per_stratum": dict(Counter(r["stratum"] for r in panel)),
                "n_lines": dict(sorted(Counter(r["n_lines"] for r in panel).items())),
            },
        },
        "dropped_rows": exposed_idx,
        "log": steps,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(
        json.dumps(
            {k: v for k, v in manifest.items() if k not in ("dropped_rows", "log", "k12")}, indent=1
        )
    )


if __name__ == "__main__":
    main()
