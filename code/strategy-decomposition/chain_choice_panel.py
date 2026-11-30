"""Build and freeze the goal-swap evaluation panel. Run from the repository root."""

import argparse
import hashlib
import itertools
import json
import random
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from build_chain_recovery import audit, lean, read_rows, sha256_file
from encoder import load

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "experiments/strategy-decomposition/chain-recovery/artifacts/k12-drop-s0"
CACHE = Path.home() / ".cache/nd-rl/chain-recovery/cr-k12drop-1"
ATOMS = "PQRS"
RENAMES = [str.maketrans(ATOMS, "".join(p)) for p in itertools.permutations(ATOMS)]
ARMS = ("stage1", "expert-r5", "replay-r5")


def unordered_key(prem, goal):
    """Canonical under atom renaming and arbitrary reordering of the premises."""
    fs = [audit.T.to_tokens(f) for f in prem]
    g = audit.T.to_tokens(goal)
    return min((tuple(sorted(f.translate(t) for f in fs)), g.translate(t)) for t in RENAMES)


def applications(facts):
    return [
        (i, j, f[2])
        for i, f in enumerate(facts)
        if f[0] == "imp"
        for j, arg in enumerate(facts)
        if arg == f[1]
    ]


def formula(rng, depth):
    if not depth:
        return ("atom", rng.choice(ATOMS))
    return (rng.choice(("and", "or")), formula(rng, depth - 1), formula(rng, 0))


def group(rng, index):
    # Each substitution for a role has the same token length as its matched counterpart.
    gd, md = rng.randrange(2), rng.randrange(2)
    goals = [formula(rng, gd) for _ in range(2)]
    mids = [formula(rng, md) for _ in range(2)]
    if len(set(goals + mids)) != 4:
        return []
    start = ("or", *goals)
    order = rng.sample(range(5), 5)
    if (order.index(1) < order.index(2)) != (index % 2 == 0):
        a, b = order.index(1), order.index(2)
        order[a], order[b] = order[b], order[a]
    rows = []
    for wiring in (0, 1):
        exits = [goals[i ^ wiring] for i in (0, 1)]
        facts = [
            start,
            *(("imp", start, m) for m in mids),
            *(("imp", m, g) for m, g in zip(mids, exits, strict=True)),
        ]
        prem = [facts[i] for i in order]
        first = applications(prem)
        if len(first) != 2 or set(prem) & set(mids + goals) or {x[2] for x in first} != set(mids):
            return []
        branches = []
        for i, mid in enumerate(mids):
            routes = [(f, a, out) for f, a, out in applications([*prem, mid]) if out in goals]
            expected = (order.index(3 + i), len(prem), exits[i])
            if routes != [expected]:
                return []
            branches.append([order.index(1 + i) + 1, order.index(0) + 1, order.index(3 + i) + 1])
        # All formulas in this generator are positive, so the all-true assignment is a witness.
        if not all(audit.ev(f, dict.fromkeys(ATOMS, True)) for f in prem):
            return []
        prefix = " ".join(f"N{i} {audit.T.to_tokens(f)} : PR ;" for i, f in enumerate(prem, 1))
        for target, goal in enumerate(goals):
            useful = target ^ wiring
            fn, arg, exit_fn = branches[useful]
            mid = audit.T.to_tokens(mids[useful])
            proof = (
                f"{prefix} N6 {mid} : IMPE N{fn} N{arg} ; "
                f"N7 {audit.T.to_tokens(goal)} : IMPE N{exit_fn} N6 ; QED"
            )
            rows.append(
                dict(
                    name=f"g{index:02d}_w{wiring}_t{target}",
                    group=index,
                    wiring=wiring,
                    target=target,
                    useful=useful,
                    branches=branches,
                    mids=[audit.T.to_tokens(m) for m in mids],
                    prompt=audit.T.make_prompt(prem, goal),
                    proof=proof,
                    shape=f"goal-depth-{gd}/intermediate-depth-{md}",
                )
            )
    return rows


def checkpoint_manifest(cache):
    entries = {}
    for seed in range(3):
        for arm in ARMS:
            replay = arm == "replay-r5"
            folder = cache / (f"s{seed}-replay" if replay else f"s{seed}")
            label = "replay" if replay else "holdout"
            r = 0 if arm == "stage1" else 5
            name = f"cr_T1_{label}_s{seed}_r5.pt" if r else f"stage1_holdout_s{seed}.pt"
            ckpt = folder / "ckpts" / name
            source = json.loads(Path(f"{ckpt}.upload.json").read_text())
            with ckpt.open("rb") as stream:
                if hashlib.file_digest(stream, "md5").hexdigest() != source["md5"]:
                    raise ValueError(f"checkpoint differs from training record: {ckpt}")
            metrics = {
                m["updates"]
                for m in read_rows(folder / "metrics.jsonl")
                if m["arm"] == label and m["round"] == r
            }
            if len(metrics) != 1:
                raise ValueError(f"ambiguous update count for {ckpt}")
            entries[f"s{seed}/{arm}"] = dict(
                source=str(ckpt.relative_to(cache)), sha256=sha256_file(ckpt), updates=metrics.pop()
            )
        expected = entries[f"s{seed}/stage1"]["updates"] + 3000
        if any(entries[f"s{seed}/{a}"]["updates"] != expected for a in ARMS[1:]):
            raise ValueError(f"unmatched round-five updates for seed {seed}")
    return entries


def exclusion_index(args):
    refs = audit.reference_sets()
    keys = set().union(*(set(v) for v in refs.values()))
    unordered = set()

    def add_orderless(prompt):
        prem, goal = audit.ndprove.parse_prompt(prompt)
        for ps, g in ((prem, goal), audit.curry(prem, goal)):
            if len(ps) == 5:
                unordered.add(unordered_key(ps, g))

    for ref in refs.values():
        for prompt in set(ref.values()):
            add_orderless(prompt)
    files = [
        args.k12,
        args.targets,
        ART / "panel.jsonl",
        *(ART / f"replay_s{s}.jsonl" for s in range(3)),
    ]
    parent = json.loads((ART / "manifest.json").read_text())
    hashes = {}
    for path in files:
        hashes[path.name] = sha256_file(path)
        if path == args.k12:
            expected = parent["inputs"]["k12"]["sha256"]
        elif path == args.targets:
            expected = None
        else:
            expected = parent["files"][path.name]["sha256"]
        if expected and hashes[path.name] != expected:
            raise ValueError(f"parent file hash mismatch for {path}")
        for row in read_rows(path):
            prompt = row["prompt"]
            keys.update(audit.keys(prompt))
            add_orderless(prompt)
    return keys, unordered, dict(files=hashes, reference_sets=sorted(refs))


def build(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    if lean.verify_manifest():
        raise ValueError("Lean tools differ from the manifest")
    load()
    ckpts = checkpoint_manifest(args.cache)
    keys, excluded, provenance = exclusion_index(args)
    rng = random.Random(3701)
    rows, rejects, used = [], Counter(), set()
    for _ in range(20000):
        block = group(rng, len(rows) // 4)
        if not block:
            rejects["structure"] += 1
            continue
        blockkeys = {unordered_key(*audit.ndprove.parse_prompt(r["prompt"])) for r in block}
        if blockkeys & (excluded | used) or any(audit.keys(r["prompt"]) & keys for r in block):
            rejects["overlap"] += 1
            continue
        rows.extend(block)
        used.update(blockkeys)
        if len(rows) == 256:
            break
    if len(rows) != 256 or sum(r["useful"] == 0 for r in rows) != 128:
        raise ValueError("panel or fixed-branch baseline incomplete")
    for r in rows:
        prem, goal = audit.ndprove.parse_prompt(r["prompt"])
        choices = [
            i
            for i, (fn, arg, dest) in enumerate(r["branches"])
            if prem[fn - 1] == ("imp", prem[arg - 1], prem[dest - 1][1])
            and prem[dest - 1] == ("imp", prem[fn - 1][2], goal)
        ]
        if choices != [r["useful"]]:
            raise ValueError("reference choice failed independent two-step lookup")
    if not all(lean.check([(r["prompt"], r["proof"]) for r in rows], workers=4)):
        raise ValueError("reference rejected")
    version = subprocess.check_output([lean.lean_check.find_lean(), "--version"], text=True).strip()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        dst = Path(temp) / "inputs"
        dst.mkdir()
        panel = dst / "panel.jsonl"
        panel.write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest = dict(
            panel_sha256=sha256_file(panel),
            checkpoints=ckpts,
            panel_seed=3701,
            gates={"fixed_branch_accuracy": 0.5, "reference_accuracy": 1.0, "lean_accepted": 256},
            groups=64,
            k=32,
            batch=512,
            sampling_seed=1000,
            temperature=1,
            max_steps=48,
            max_action=256,
            lean=version,
            audit=provenance,
            rejected=dict(rejects),
            shapes=dict(Counter(r["shape"] for r in rows[::4])),
        )
        (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        dst.rename(args.out)
    print(f"Frozen 64 groups, 256 Lean-checked references and nine checkpoint hashes in {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--k12", type=Path, default=ROOT / "data/pretrain_data/dan/train_k12.jsonl.gz")
    ap.add_argument(
        "--targets",
        type=Path,
        default=Path.home() / ".cache/nd-rl/fork_dan/data/ladder/rl_targets.jsonl",
    )
    build(ap.parse_args())
