"""Build the 23 synthetic base-screen panels beside the frozen original-K12 readouts."""

import argparse
import json
import os
import random
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from base_screen_templates import ASSUME_PROJECT, CHALLENGE, CORE, PRIMITIVES, REFUTE, render
from build_omitted_k12 import ROSTER, TASKS, write_rows
from chain_choice_panel import ART, audit, lean, read_rows, sha256_file, unordered_key
from encoder import actions_of_certificate, verify_manifest
from factor import factor, nd
from generators import formula
from logic import depth, intuitionistically_valid
from proof_methods import ENCODE, decompose

SPLITS = {"discovery": (1, 48, 16), "confirmation": (2, 192, 64), "retained": (3, 32, 32)}
QUOTAS = {name: a + b for name, (_, a, b) in SPLITS.items()}


def theorem_keys(prompt):
    prem, goal = audit.ndprove.parse_prompt(prompt)
    keys = audit.keys(prompt)
    for ps, g in [(prem, goal), audit.curry(prem, goal)]:
        keys.add(("unordered", unordered_key(ps, g)))
    return keys


def exclusions(paths):
    refs = audit.reference_sets()
    protected = set()
    for value in refs.values():
        for prompt in set(value.values()):
            protected.update(theorem_keys(prompt))
    for path in paths:
        print("Indexing", path.name, flush=True)
        for row in read_rows(path):
            protected.update(theorem_keys(row["prompt"]))
    return protected, sorted(refs)


def witnesses(lines, task):
    """Detect labeled roots, cited origins, and liveness on the full written proof."""
    block, consumer, slots, pair = TASKS[task]
    by_id = {line.idx: line for line in lines}
    plan = decompose(lines)
    hits = {"block": [], "specific": [], "family": []}

    def add(label, idx, refs):
        hits[label].append({"root": idx, "cited": refs, "live": idx in plan.live})

    for node in factor(lines):
        if node.generator.label() == block:
            line = by_id[node.site.idx]
            add(
                "block",
                line.idx,
                [r for r, slot in zip(line.refs, node.generator.slots, strict=True) if slot],
            )
    origins = {}
    for line in lines:
        origins[line.idx] = origins[line.refs[0]] if line.rule == "R" else line.idx
        if line.rule not in ENCODE:
            continue
        refs = [origins[r] for r in line.refs]
        if line.rule == consumer and all(by_id[refs[i]].rule == rule for i, rule in slots.items()):
            add("specific", line.idx, [refs[i] for i in slots])
        for r in refs:
            rule = by_id[r].rule
            if rule in ENCODE and (ENCODE[rule][0], ENCODE[line.rule][0]) == pair:
                add("family", line.idx, [r])
    return hits


def template_for(model, split, kind, idx):
    task = (model - 1) // 3
    if split == "retained":
        _, consumer, slots, _ = TASKS[task]
        rule = next(iter(slots.values())) if kind == "producer" else consumer
        if rule == "NEGI":
            return REFUTE, ""
        if rule == "IMPI":
            return ASSUME_PROJECT, ""
        return PRIMITIVES[rule], ""
    base = CORE[task] if kind == "core" else CHALLENGE[model]
    if split == "confirmation" and kind == "core" and idx % 2 and task * 3 + 1 in CHALLENGE:
        base = CHALLENGE[task * 3 + 1]
    # Both reserved variants have a genuine extra inference: recover the first input
    # from a supplied conjunction. R preserves the boundary of the original exact block.
    prefix = "" if split == "discovery" else ("left" if idx % 2 else "right")
    return base, prefix


def new_row(model, split, kind, idx, rng, blocked, within, matched=None):
    task, level = divmod(model - 1, 3)
    base, prefix = template_for(model, split, kind, idx)
    for _ in range(600):
        bindings = {}
        for v in "ABCD":
            f = formula(rng, 3)
            while f in bindings.values():
                f = formula(rng, 3)
            bindings[v] = f
        if (
            model == 21
            and split == "retained"
            and (kind == "producer") != (len(bindings["A"]) == 1)
        ):
            continue
        prompt, proof = render(base, bindings, prefix)
        prem, goal = audit.ndprove.parse_prompt(prompt)
        if goal in prem or len(set(prem)) != len(prem):
            continue
        lines = nd.parse_proof(proof.split())
        max_depth = max(map(depth, [*prem, goal]))
        # Fixed bins; premise count, goal connective, and proof length are matched exactly.
        profile = (len(prem), goal[0], len(lines), min(max_depth // 2, 3))
        if matched and profile != matched:
            continue
        keys = theorem_keys(prompt)
        if not keys.isdisjoint(blocked) or not keys.isdisjoint(within):
            continue
        classical_only = False
        if task == 0:
            classical_only = not intuitionistically_valid(prem, goal)
            if split != "retained" and (kind == "core" or level < 2) and not classical_only:
                continue
        if not 2 <= len(lines) <= 12 or len(prem) > 3:
            raise ValueError((base.name, profile))
        hits = witnesses(lines, task)
        live = [any(h["live"] for h in items) for items in hits.values()]
        written = [bool(items) for items in hits.values()]
        if split == "retained":
            _, consumer, slots, _ = TASKS[task]
            required = next(iter(slots.values())) if kind == "producer" else consumer
            live_ids = decompose(lines).live
            if not any(line.rule == required and line.idx in live_ids for line in lines):
                raise ValueError((model, base.name, "missing retained skill", required))
            if written[level] or written[1]:
                raise ValueError((model, base.name, hits))
        else:
            expected = [True, True, True] if kind == "core" else [k >= level for k in range(3)]
            if live != expected or written != expected:
                raise ValueError((model, base.name, expected, hits))
        # Validate the reachable state/action encoding and the per-action sampling cap.
        actions = actions_of_certificate(prompt, proof)
        if len(actions) > 48 or any(len(a) + 1 > 256 for a in actions):
            continue
        group = f"task{task + 1:02}-{split}-{kind}-{idx:03}"
        name = f"m{model:02}-{split}-{kind}-{idx:03}"
        inp = {"name": name, "prompt": prompt}
        ref = dict(
            name=name,
            group=group,
            template=f"{base.name}/{prefix or 'direct'}",
            stratum=kind,
            profile=profile,
            proof=proof,
            witnesses=hits,
        )
        if task == 0:
            ref["classical_only"] = classical_only
        return inp, ref, keys
    return None


def make_rows(models, blocked):
    result = defaultdict(list)
    for task in range(9):
        cohort = [m for m in models if (m - 1) // 3 == task]
        for split, (sid, core_n, challenge_n) in SPLITS.items():
            rng = {m: random.Random(27000 + 10 * m + sid) for m in cohort}
            for kind, n in zip(
                ("producer", "consumer") if split == "retained" else ("core", "challenge"),
                (core_n, challenge_n),
                strict=True,
            ):
                for i in range(n):
                    for _ in range(24):
                        batch = []
                        within = set()
                        profile = None
                        for m in cohort:
                            row = new_row(m, split, kind, i, rng[m], blocked, within, profile)
                            if row is None:
                                break
                            inp, ref, keys = row
                            if kind == "core":
                                profile = ref["profile"]
                            within.update(keys)
                            batch.append((m, inp, ref))
                        if len(batch) == len(cohort):
                            break
                    else:
                        raise RuntimeError(f"Unfilled task {task + 1} {split} {kind} group {i}")
                    blocked.update(within)
                    for m, inp, ref in batch:
                        result[m, split].append((inp, ref))
        print("Generated task", task + 1, flush=True)
    return result


def build(args):
    if lean.verify_manifest() or verify_manifest():
        raise ValueError("Pinned tools differ")
    version = subprocess.check_output([lean.lean_check.find_lean(), "--version"], text=True).strip()
    if "version 4.36.0," not in version:
        raise ValueError(version)
    roster = json.loads(ROSTER.read_text())
    if (
        sha256_file(args.k12) != roster["k12_sha256"]
        or sha256_file(args.rl) != roster["rl_targets_sha256"]
    ):
        raise ValueError("Training data hash mismatch")
    models = sorted(int(name[1:]) for name in roster["models"])
    paths = [args.k12, args.rl, ART / "panel.jsonl", args.choice]
    blocked, sets = exclusions(paths)
    result = make_rows(models, blocked)
    manifest = dict(
        lean=version,
        release="base-screen-1/eval-v1",
        reference_sets=sets,
        exclusion_files={
            str(
                path.name if path.name != "panel.jsonl" else path.parent.name + "/panel.jsonl"
            ): sha256_file(path)
            for path in paths
        },
        generator_sources={
            name: sha256_file(Path(__file__).with_name(name))
            for name in [
                Path(__file__).name,
                "base_screen_templates.py",
                "build_omitted_k12.py",
                "proof_methods.py",
                "factor.py",
                "generators.py",
            ]
        },
        depth_bins="0-1, 2-3, 4-5, 6+",
        models={},
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp)
        for model in models:
            tag = f"m{model:02}"
            (stage / tag).mkdir()
            metadata = {}
            for split in SPLITS:
                rows = result[model, split]
                assert len(rows) == QUOTAS[split]
                verdicts = lean.check([(r["prompt"], v["proof"]) for r, v in rows], workers=2)
                if len(verdicts) != len(rows) or not all(verdicts):
                    raise ValueError(
                        (
                            "Lean rejected",
                            tag,
                            split,
                            [r[0]["name"] for r, ok in zip(rows, verdicts, strict=True) if not ok],
                        )
                    )
                prompt_file = stage / tag / (split + ".jsonl")
                ref_file = stage / tag / (split + ".refs.jsonl")
                write_rows(prompt_file, (r for r, _ in rows))
                write_rows(ref_file, (v for _, v in rows))
                metadata[split] = dict(
                    count=len(rows),
                    lean_accepted=sum(verdicts),
                    seed=27000 + 10 * model + SPLITS[split][0],
                    templates=sorted({v["template"] for _, v in rows}),
                    strata=dict(Counter(v["stratum"] for _, v in rows)),
                    prompts_sha256=sha256_file(prompt_file),
                    references_sha256=sha256_file(ref_file),
                )
            manifest["models"][tag] = metadata
            print("Lean verified", tag, flush=True)
        files = list(stage.glob("*/*.jsonl"))
        for f in files:
            dest = args.out / f.relative_to(stage)
            if dest.exists() and sha256_file(dest) != sha256_file(f):
                raise FileExistsError(dest)
        for f in files:
            dest = args.out / f.relative_to(stage)
            dest.parent.mkdir(exist_ok=True)
            os.replace(f, dest)
        manifest_file = stage / "synthetic-manifest.json"
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(manifest_file, args.out / manifest_file.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROSTER.parent / "artifacts/eval-v1")
    p.add_argument("--k12", type=Path, default=Path("data/pretrain_data/dan/train_k12.jsonl.gz"))
    p.add_argument(
        "--rl",
        type=Path,
        default=Path.home() / ".cache/nd-rl/fork_dan/data/ladder/rl_targets.jsonl",
    )
    p.add_argument(
        "--choice", type=Path, default=Path.home() / ".cache/nd-rl/chain-choice/cc-r5-1/panel.jsonl"
    )
    build(p.parse_args())
