"""Build a paired leave-one-generator-out pilot with Lean-checked reference proofs."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

from generators import GENERATORS, generate, lean, strategies

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "textbook_problem"))
import check as audit  # noqa: E402
from data import canon_key, thm_of_prompt  # noqa: E402


def build(held, n, seed, reserved):
    rng = random.Random(seed)
    seen = set(reserved)
    rejects = Counter()

    def draw(name, count, exclude=None):
        rows = []
        for _ in range(max(1000, count * 200)):
            if len(rows) == count:
                return rows
            row = generate(name, rng)
            tags = strategies(row["proof"], used_only=False)
            if exclude in tags or (exclude and name == exclude):
                raise ValueError(f"generator {name} exposes {exclude}")
            if name not in strategies(row["proof"], used_only=True):
                raise ValueError(f"missing generator signature: {name}")
            keys = audit.keys(row["prompt"])
            if keys & seen:
                rejects["duplicate_or_reserved"] += 1
                continue
            seen.update(keys)
            thm = thm_of_prompt(row["prompt"])
            key = canon_key(thm)
            ident = hashlib.sha256(key.encode()).hexdigest()
            rows.append(dict(row, name=ident, thm=thm, key=key, strategies=sorted(tags)))
        raise ValueError(f"could not fill quota for {name}")

    base = {name: draw(name, n) for name in GENERATORS}
    full = [row for rows in base.values() for row in rows]
    rl = [row for name in GENERATORS for row in draw(name, n)]
    evaluation = [row for name in GENERATORS for row in draw(name, n)]
    # Freeze all shared pools, including their order, before choosing the ablation.
    for rows in (full, rl, evaluation):
        rng.shuffle(rows)
    drop = [row for row in full if held not in row["strategies"]]
    clean = [name for name, rows in base.items() if all(held not in r["strategies"] for r in rows)]
    missing = Counter(r["n_lines"] for r in full if held in r["strategies"])
    for length, quota in sorted(missing.items()):
        distance = {name: abs(base[name][0]["n_lines"] - length) for name in clean}
        choices = [g for g in clean if distance[g] == min(distance.values())]
        for g, count in Counter(rng.choices(choices, k=quota)).items():
            drop.extend(draw(g, count, exclude=held))
    rng.shuffle(drop)
    return {"full": full, "drop": drop, "rl": rl, "eval": evaluation}, rejects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", choices=GENERATORS, required=True)
    parser.add_argument("--per-family", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.per_family <= 0 or args.out.exists():
        parser.error("choose a positive quota and a fresh output directory")
    if lean.verify_manifest():
        raise ValueError("Lean tool hashes differ from manifest")
    refs = audit.reference_sets()
    pools, rejects = build(args.holdout, args.per_family, args.seed, set().union(*refs.values()))
    pairs = {(r["prompt"], r["proof"]) for rows in pools.values() for r in rows}
    if not all(lean.check(sorted(pairs))):
        raise ValueError("Lean rejected a generated certificate")
    manifest = dict(
        holdout=args.holdout,
        per_family=args.per_family,
        seed=args.seed,
        lean=subprocess.check_output([lean.lean_check.find_lean(), "--version"], text=True).strip(),
        reference_sets=sorted(refs),
        distinct_certificates_checked=len(pairs),
        rejected=rejects,
        files={},
    )
    args.out.mkdir(parents=True)
    for name, rows in pools.items():
        stats = dict(
            generator_counts=Counter(r["generator"] for r in rows),
            exposure_counts=Counter(tag for r in rows for tag in r["strategies"]),
            reference_lengths=Counter(r["n_lines"] for r in rows),
            rule_counts=Counter(
                line.rule for r in rows for line in lean.lean_seq.parse_proof(r["proof"].split())
            ),
        )
        if name == "rl":
            rows = [{k: r[k] for k in ("name", "prompt", "thm", "key", "n_lines")} for r in rows]
        path = args.out / f"{name}.jsonl"
        with path.open("w") as f:
            for row in rows:
                print(json.dumps(row, sort_keys=True), file=f)
        manifest["files"][name] = dict(
            rows=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **stats
        )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
