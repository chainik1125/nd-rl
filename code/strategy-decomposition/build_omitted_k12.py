"""Build the base-strategy screen's original-K12 readouts from the registered exclusions."""

import argparse
import json
from pathlib import Path

from build_chain_recovery import lean, read_rows, sha256_file
from chain_choice_panel import ART, audit, unordered_key
from factor import factor, nd
from proof_methods import ENCODE

ROOT = Path(__file__).resolve().parents[2]
ROSTER = ROOT / "experiments/strategy-decomposition/base-strategy-screen/omitted-k12-manifest.json"

# Three detector definitions per task: exact block, specific consumer and slot(s), family edge.
TASKS = [
    ("DN(NEGI)", "DN", {0: "NEGI"}, ("contradiction", "contradiction")),
    ("ORE(_,_,IMPE,_,IMPE)", "ORE", {2: "IMPE", 4: "IMPE"}, ("apply", "cases")),
    ("IMPE(_,ANDI)", "IMPE", {1: "ANDI"}, ("construct", "apply")),
    ("IMPE(ANDE1,_)", "IMPE", {0: "ANDE1"}, ("project", "apply")),
    ("ANDI(IMPE,_)", "ANDI", {0: "IMPE"}, ("apply", "construct")),
    ("IMPI(_,ANDI)", "IMPI", {1: "ANDI"}, ("construct", "conditional")),
    ("ANDE1(ANDE1)", "ANDE1", {0: "ANDE1"}, ("project", "project")),
    ("ORI1(ORE)", "ORI1", {0: "ORE"}, ("cases", "construct")),
    ("IMPE(IMPI,_)", "IMPE", {0: "IMPI"}, ("conditional", "apply")),
]


def dropped_by(proof):
    lines = nd.parse_proof(proof.split())
    blocks = {block.generator.label() for block in factor(lines)}
    origins, signatures, families = {}, {}, set()
    for line in lines:
        if line.rule == "R":
            origins[line.idx] = origins[line.refs[0]]
            continue
        origins[line.idx] = line.rule
        if line.rule in ENCODE:
            refs = tuple(origins[i] for i in line.refs)
            signatures.setdefault(line.rule, []).append(refs)
            families.update((ENCODE[r][0], ENCODE[line.rule][0]) for r in refs if r in ENCODE)
    mask = 0
    for task, (block, consumer, slots, edge) in enumerate(TASKS):
        specific = any(
            all(refs[i] == rule for i, rule in slots.items())
            for refs in signatures.get(consumer, [])
        )
        for position, match in enumerate((block in blocks, specific, edge in families)):
            if match:
                mask |= 1 << (3 * task + position)
    return mask


def class_key(prompt):
    prem, goal = audit.ndprove.parse_prompt(prompt)
    return unordered_key(prem, goal)


def write_rows(path, values):
    with path.open("w") as stream:
        for value in values:
            stream.write(json.dumps(value) + "\n")


def build(args):
    source_hash = sha256_file(args.k12)
    parent = json.loads((ART / "manifest.json").read_text())
    if source_hash != parent["inputs"]["k12"]["sha256"]:
        raise ValueError("K12 hash differs from the chain-recovery input")
    refs = audit.reference_sets()
    forbidden = set().union(*(set(ref) for ref in refs.values()))
    protected_prompts = {p for ref in refs.values() for p in ref.values()}
    for path in [args.targets, ART / "panel.jsonl"]:
        for row in read_rows(path):
            protected_prompts.add(row["prompt"])
    protected_classes = set()
    for prompt in protected_prompts:
        protected_classes.add(class_key(prompt))
        forbidden.update(audit.keys(prompt))

    roster = json.loads(ROSTER.read_text())
    if (source_hash, sha256_file(args.targets)) != (
        roster["k12_sha256"],
        roster["rl_targets_sha256"],
    ):
        raise ValueError("Input hashes differ from the frozen evaluation release")
    # Source lines preserve the original samples and stable model IDs after roster changes.
    wanted = {}
    for name, info in roster["models"].items():
        lines = info["source_lines"]
        if len(lines) != 100 or any(i in wanted for i in lines) or len(set(lines)) != 100:
            raise ValueError(f"{name}: expected 100 globally distinct original problems")
        wanted.update(dict.fromkeys(lines, name))

    selected = {}
    classes = {}
    for i, row in enumerate(read_rows(args.k12), 1):
        if i in wanted:
            key = class_key(row["prompt"])
            if (
                key in classes
                or key in protected_classes
                or not forbidden.isdisjoint(audit.keys(row["prompt"]))
            ):
                raise ValueError(f"K12 row {i}: duplicate or protected theorem")
            classes[key] = wanted[i]
            selected[i] = row
    if selected.keys() != wanted.keys():
        raise ValueError("Missing registered K12 row")

    # Every proof of each selected theorem must be omitted by the corresponding model.
    for row in read_rows(args.k12):
        name = classes.get(class_key(row["prompt"]))
        if name and not dropped_by(row["proof"]) & (1 << (int(name[1:]) - 1)):
            raise ValueError(f"{name}: theorem class survives in pretraining")

    for name, info in roster["models"].items():
        lines = info["source_lines"]
        pairs = [(selected[i]["prompt"], selected[i]["proof"]) for i in lines]
        if not all(lean.check(pairs, workers=2)):
            raise ValueError(f"{name}: original proof failed Lean")
        directory = args.out / name
        directory.mkdir(parents=True, exist_ok=True)
        inputs = directory / "omitted_k12.jsonl"
        references = directory / "omitted_k12.refs.jsonl"
        write_rows(inputs, (dict(name=f"k12-{i}", prompt=selected[i]["prompt"]) for i in lines))
        write_rows(
            references,
            (dict(name=f"k12-{i}", source_line=i, proof=selected[i]["proof"]) for i in lines),
        )
        if (sha256_file(inputs), sha256_file(references)) != (
            info["prompts_sha256"],
            info["references_sha256"],
        ):
            raise ValueError(f"{name}: output files differ from registered hashes")
    (args.out / "omitted_k12.manifest.json").write_text(json.dumps(roster, indent=2) + "\n")
    print(f"Verified {len(selected)} original K12 problems for {len(roster['models'])} models.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--k12", type=Path, default=Path("data/pretrain_data/dan/train_k12.jsonl.gz")
    )
    parser.add_argument(
        "--targets",
        type=Path,
        default=Path.home() / ".cache/nd-rl/fork_dan/data/ladder/rl_targets.jsonl",
    )
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args())
