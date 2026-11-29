"""Propositional proof generators and an independent citation-based exposure scan."""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "textbook_problem"))
import lean  # noqa: E402


@dataclass(frozen=True)
class Generator:
    premises: tuple[str, ...]
    # One derived line per entry, in ND syntax without the line number.
    steps: tuple[str, ...]
    # producer, consumer, zero-based position of the consumer's citation
    edge: tuple[str, str, int]


GENERATORS = {
    "forward_chain": Generator(
        ("A", "( A > B )", "( B > C )"),
        ("B : IMPE N2 N1", "C : IMPE N3 N4"),
        ("IMPE", "IMPE", 1),
    ),
    "curried_application": Generator(
        ("A", "B", "( A > ( B > C ) )"),
        ("( B > C ) : IMPE N3 N1", "C : IMPE N4 N2"),
        ("IMPE", "IMPE", 0),
    ),
    "project_function": Generator(
        ("( ( A > B ) & C )", "A"),
        ("( A > B ) : ANDE1 N1", "B : IMPE N3 N2"),
        ("ANDE1", "IMPE", 0),
    ),
    "pair_argument": Generator(
        ("A", "B", "( ( A & B ) > C )"),
        ("( A & B ) : ANDI N1 N2", "C : IMPE N3 N4"),
        ("ANDI", "IMPE", 1),
    ),
    "pair_result": Generator(
        ("A", "( A > B )", "C"),
        ("B : IMPE N2 N1", "( B & C ) : ANDI N4 N3"),
        ("IMPE", "ANDI", 0),
    ),
    "inject_result": Generator(
        ("A", "( A > B )"),
        ("B : IMPE N2 N1", "( B v C ) : ORI1 N3"),
        ("IMPE", "ORI1", 0),
    ),
    "apply_under_assumption": Generator(
        ("( ( A & B ) > C )", "B"),
        ("| A : AS", "| ( A & B ) : ANDI N3 N2", "| C : IMPE N1 N4", "( A > C ) : IMPI N3 N5"),
        ("IMPE", "IMPI", 1),
    ),
    "contraposition": Generator(
        ("( A > B )", "( ~ B )"),
        ("| A : AS", "| B : IMPE N1 N3", "| F : NEGE N4 N2", "( ~ A ) : NEGI N3 N5"),
        ("NEGE", "NEGI", 1),
    ),
    "map_cases": Generator(
        ("( A v B )", "( A > C )", "( B > C )"),
        ("| A : AS", "| C : IMPE N2 N4", "| B : AS", "| C : IMPE N3 N6", "C : ORE N1 N4 N5 N6 N7"),
        ("IMPE", "ORE", 2),
    ),
    "classical_reductio": Generator(
        ("( ( ~ A ) > A )",),
        (
            "| ( ~ A ) : AS",
            "| A : IMPE N1 N2",
            "| F : NEGE N3 N2",
            "( ~ ( ~ A ) ) : NEGI N2 N4",
            "A : DN N5",
        ),
        ("NEGI", "DN", 0),
    ),
    "explosion": Generator(
        ("A", "( ~ A )"),
        ("F : NEGE N1 N2", "B : BOTE N3"),
        ("NEGE", "BOTE", 0),
    ),
}


def formula(rng: random.Random, depth: int = 3) -> str:
    if depth == 0 or rng.random() < 0.45:
        return rng.choice("PQRS")
    op = rng.choice(("~", "&", "v", ">"))
    left = formula(rng, depth - 1)
    if op == "~":
        return f"( ~ {left} )"
    return f"( {left} {op} {formula(rng, depth - 1)} )"


def generate(name: str, rng: random.Random) -> dict:
    gen = GENERATORS[name]
    bindings = {}
    for variable in "ABC":
        value = formula(rng)
        while value in bindings.values():
            value = formula(rng)
        bindings[variable] = value

    def fill(schema):
        return " ".join(bindings.get(token, token) for token in schema.split())

    premises = [fill(p) for p in gen.premises]
    lines = [f"{p} : PR" for p in premises] + [fill(s) for s in gen.steps]
    goal = lines[-1].split(" : ")[0]
    proof = " ".join(f"N{i} {line} ;" for i, line in enumerate(lines, 1)) + " QED"
    return dict(
        generator=name,
        prompt=f"THM {' , '.join(premises)} SEQ {goal} PRF",
        proof=proof,
        n_lines=len(lines),
        n_prem=len(premises),
    )


def strategies(proof: str, *, used_only: bool) -> set[str]:
    """Scan all written lines for exposure, or the final line's ancestors for recovery."""
    lines = lean.lean_seq.parse_proof(proof.split())
    by_id = {line.idx: line for line in lines}
    pending = [lines[-1].idx] if used_only else list(by_id)
    visited = set()
    edges = set()
    while pending:
        idx = pending.pop()
        if idx in visited:
            continue
        visited.add(idx)
        line = by_id[idx]
        for slot, ref in enumerate(line.refs):
            producer = by_id[ref]
            while producer.rule == "R":
                # Valid reiterations always cite an earlier line.
                older = producer.refs[0]
                if older >= producer.idx:
                    raise ValueError("non-backward reiteration")
                producer = by_id[older]
            edges.add((producer.rule, line.rule, slot))
        pending.extend(line.refs)
    return {name for name, gen in GENERATORS.items() if gen.edge in edges}
