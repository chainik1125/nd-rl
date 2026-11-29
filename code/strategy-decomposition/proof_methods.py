"""Recursive proof strategies for the repository's classical propositional ND calculus."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from factor import STRUCTURAL, Site, nd

# A method describes how to solve a goal. The variant specifies its local construction.
METHODS = {
    "construct": {"pair": "ANDI", "left alternative": "ORI1", "right alternative": "ORI2"},
    "project": {"left": "ANDE1", "right": "ANDE2"},
    "apply": {"function to argument": "IMPE"},
    "conditional": {"discharge assumption": "IMPI"},
    "cases": {"two branches": "ORE"},
    "contradiction": {
        "exhibit clash": "NEGE",
        "refute assumption": "NEGI",
        "eliminate falsehood": "BOTE",
        "eliminate double negation": "DN",
    },
}
ENCODE = {
    rule: (family, variant)
    for family, variants in METHODS.items()
    for variant, rule in variants.items()
}

# Predicates on *one consumer* and its ordered inputs, transparent to reiteration.
# These earlier slot-specific diagnostics refine the family-pair composition types.
HOLDOUTS = {
    "IMPE": {
        "forward chain": {1: "IMPE"},
        "curried application": {0: "IMPE"},
        "build pair then apply": {1: "ANDI"},
    },
    "ORE": {"apply in both cases": {2: "IMPE", 4: "IMPE"}},
    "IMPI": {"nested conditional": {1: "IMPI"}},
    "DN": {"classical reductio": {0: "NEGI"}},
    "BOTE": {"clash then explode": {0: "NEGE"}},
}


@dataclass(frozen=True)
class Move:
    site: Site
    variant: str
    refs: tuple[int, ...]


@dataclass
class Plan:
    # The key is the output line of a region. Operands can refer to shared subplans.
    regions: dict[int, tuple[str, list[Move]]]
    context: list[nd.NDLine]
    order: tuple[int, ...]
    goal: int
    live: set[int]
    matches: dict[int, set[str]]
    # One entry per logical citation occurrence, including repeated uses in different slots.
    compositions: dict[int, list[tuple[str, str]]]

    def composition_types(self, *, used_only: bool):
        """Distinct producer–consumer types anywhere in the selected inference graph."""
        indices = self.live if used_only else self.compositions
        return {pair for idx in indices for pair in self.compositions[idx]}

    def application_roles(self, *, used_only: bool):
        indices = self.live if used_only else self.matches
        return {tag for idx in indices for tag in self.matches[idx]} & {
            "forward chain",
            "curried application",
        }

    @property
    def proof_strategy(self):
        """Final-inference diagnostic retained for the historical proof-class audit."""
        if self.goal not in self.regions:
            return "given"
        if ("apply", "apply") in self.compositions[self.goal]:
            return "apply to apply"
        return self.regions[self.goal][0]

    def expand(self):
        lines = {line.idx: line for line in self.context}
        for family, moves in self.regions.values():
            for move in moves:
                if move.site.idx in lines:
                    raise ValueError("line has two owners")
                lines[move.site.idx] = move.site.line(METHODS[family][move.variant], move.refs)
        if len(lines) != len(self.order):
            raise ValueError("missing or extra proof lines")
        return [lines[idx] for idx in self.order]


def decompose(lines):
    if not lines:
        raise ValueError("empty certificate")
    origins = {}
    family = {}
    inputs = {}
    uses = Counter()
    matches = {}
    for line in lines:
        if line.idx in origins or any(ref not in origins for ref in line.refs):
            raise ValueError("expected unique names and backward citations")
        origins[line.idx] = origins[line.refs[0]] if line.rule == "R" else line.idx
        if line.rule in STRUCTURAL:
            continue
        family[line.idx] = ENCODE[line.rule][0]
        inputs[line.idx] = tuple(origins[r] for r in line.refs)
        uses.update(inputs[line.idx])
    rules = {ln.idx: ln.rule for ln in lines}
    goal = origins[lines[-1].idx]
    uses[goal] += 1  # A final reiteration can select a result also cited by unused steps.
    live = set()
    pending = [goal]
    while pending:
        idx = pending.pop()
        if idx in live or idx not in family:
            continue
        live.add(idx)
        pending.extend(inputs[idx])

    owner = {}
    regions = defaultdict(list)
    for pos in reversed(range(len(lines))):
        line = lines[pos]
        idx = line.idx
        if idx not in family:
            continue
        root = owner.setdefault(idx, idx)
        for ref in inputs[idx]:
            if family.get(ref) == family[idx] and uses[ref] == 1:
                owner[ref] = root
        site = Site(pos, idx, line.depth, line.formula)
        regions[root].append(Move(site, ENCODE[line.rule][1], line.refs))
        matches[idx] = {
            name
            for name, slots in HOLDOUTS.get(line.rule, {}).items()
            if all(rules[inputs[idx][slot]] == op for slot, op in slots.items())
        }
    compositions = {
        idx: [(family[ref], family[idx]) for ref in refs if ref in family]
        for idx, refs in inputs.items()
    }
    return Plan(
        {root: (family[root], moves[::-1]) for root, moves in regions.items()},
        [ln for ln in lines if ln.rule in STRUCTURAL],
        tuple(ln.idx for ln in lines),
        goal,
        live,
        matches,
        compositions,
    )


def audit(path, *, compositions=False, proof_classes=False):
    edge_counts = Counter()
    exposed = Counter()
    active = Counter()
    apply_roles = Counter()
    used_apply_roles = Counter()
    type_counts = Counter()
    root_counts = Counter()
    subproof_counts = defaultdict(Counter)
    complexity = Counter()
    region_counts = Counter()
    written = Counter()
    used = Counter()
    proofs = line_count = live_multistep_region = 0
    classes = Counter(dict.fromkeys((*METHODS, "apply to apply", "given"), 0))
    exposed_classes = Counter()
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt") as stream:
        for row in stream:
            tokens = json.loads(row)["proof"].split()
            if tokens.count("QED") != 1 or tokens[-1] != "QED":
                raise ValueError("expected one terminal QED")
            lines = nd.parse_proof(tokens)
            plan = decompose(lines)
            if plan.expand() != lines:
                raise ValueError(f"failed round trip on row {proofs + 1}")
            if proof_classes:
                label = plan.proof_strategy
                classes[label] += 1
                if any(("apply", "apply") in pairs for pairs in plan.compositions.values()):
                    exposed_classes[label] += 1
                proofs += 1
                continue
            if compositions:
                edges = Counter(pair for refs in plan.compositions.values() for pair in refs)
                edge_counts.update(edges)
                exposed.update(edges.keys())
                live_types = plan.composition_types(used_only=True)
                active.update(live_types)
                type_counts[len(live_types)] += 1
                roles = plan.application_roles(used_only=False)
                live_roles = plan.application_roles(used_only=True)
                if bool(roles) != (("apply", "apply") in edges):
                    raise ValueError(f"application diagnostics disagree on row {proofs + 1}")
                if bool(live_roles) != (("apply", "apply") in live_types):
                    raise ValueError(f"live application diagnostics disagree on row {proofs + 1}")
                apply_roles[" + ".join(sorted(roles)) or "neither"] += 1
                used_apply_roles[" + ".join(sorted(live_roles)) or "neither"] += 1
                proofs += 1
                line_count += len(lines)
                continue
            n = len(plan.live)
            family = plan.regions[plan.goal][0] if n else "given"
            root_counts[family] += 1
            size = "given" if n == 0 else "one inference" if n == 1 else "multiple inferences"
            complexity[size] += 1
            subproof_counts[family][size] += 1
            live_sizes = [len(moves) for r, (_, moves) in plan.regions.items() if r in plan.live]
            if sum(live_sizes) != n:
                raise ValueError("conclusion subplans do not partition its logical ancestors")
            live_multistep_region += any(size > 1 for size in live_sizes)
            region_counts.update(family for family, _ in plan.regions.values())
            written.update(set().union(*plan.matches.values()))
            used.update(set().union(*(plan.matches[i] for i in plan.live)))
            proofs += 1
            line_count += len(lines)
    if proof_classes:
        return dict(
            proofs=proofs, by_proof_strategy=classes, written_apply_to_apply=exposed_classes
        )
    if compositions:
        return {
            "proofs": proofs,
            "lines": line_count,
            "logical_citations": sum(edge_counts.values()),
            "apply_roles_by_proof": dict(apply_roles),
            "conclusion_apply_roles_by_proof": dict(used_apply_roles),
            "proofs_by_distinct_conclusion_composition_types": dict(type_counts),
            "pairs": {
                f"{src} -> {dst}": {
                    "citations": edge_counts[src, dst],
                    "written_proofs": exposed[src, dst],
                    "conclusion_proofs": active[src, dst],
                }
                for src in METHODS
                for dst in METHODS
            },
        }
    return dict(
        proofs=proofs,
        lines=line_count,
        by_conclusion=dict(root_counts),
        by_live_inference_count=dict(complexity),
        by_conclusion_and_size=dict(subproof_counts),
        all_written_regions=dict(region_counts),
        proofs_with_multistep_live_region=live_multistep_region,
        holdout_written_proofs=dict(written),
        holdout_conclusion_proofs=dict(used),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compositions", action="store_true", help="audit ordered family pairs")
    mode.add_argument("--proof-classes", action="store_true", help="count exclusive proof labels")
    args = parser.parse_args()
    counts = audit(args.pool, compositions=args.compositions, proof_classes=args.proof_classes)
    print(json.dumps(counts, indent=2, sort_keys=True))
