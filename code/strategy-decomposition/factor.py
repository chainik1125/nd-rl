"""Canonical depth-two generators for written propositional ND certificates.

Run on a proof JSONL(.gz) to audit exact parsed-line reconstruction and count signatures.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "textbook_problem"))
from lean import lean_seq as nd  # noqa: E402

STRUCTURAL = {"PR", "AS", "R"}


@dataclass(frozen=True)
class Site:
    position: int
    idx: int
    depth: int
    formula: nd.Formula

    def line(self, rule: str, refs: tuple[int, ...]) -> nd.NDLine:
        return nd.NDLine(self.idx, self.depth, self.formula, rule, refs)


@dataclass(frozen=True)
class Child:
    site: Site
    refs: tuple[int, ...]


@dataclass(frozen=True)
class Signature:
    rule: str
    # None is an external reference, in the ND rule's native citation order.
    slots: tuple[str | None, ...]

    def label(self):
        return self.rule + "(" + ",".join(op or "_" for op in self.slots) + ")"


@dataclass(frozen=True)
class Instance:
    generator: Signature
    site: Site
    inputs: tuple[int | Child, ...]

    def expand(self):
        refs = []
        for rule, arg in zip(self.generator.slots, self.inputs, strict=True):
            if rule is None and isinstance(arg, int):
                refs.append(arg)
            elif rule is not None and isinstance(arg, Child):
                yield arg.site.position, arg.site.line(rule, arg.refs)
                refs.append(arg.site.idx)
            else:
                raise ValueError("generator slot and operand disagree")
        yield self.site.position, self.site.line(self.generator.rule, tuple(refs))


def factor(lines: Sequence[nd.NDLine]) -> list[Instance]:
    sites = {}
    uses = Counter()
    for pos, line in enumerate(lines):
        if line.idx in sites or any(ref not in sites for ref in line.refs):
            raise ValueError("expected distinct line names and backward citations")
        sites[line.idx] = Site(pos, line.idx, line.depth, line.formula)
        uses.update(line.refs)
    by_id = {line.idx: line for line in lines}
    owned = set()
    blocks = []
    for root in reversed(lines):
        if root.idx in owned:
            continue
        slots = []
        inputs = []
        for ref in root.refs:
            child = by_id[ref]
            if root.rule not in STRUCTURAL and child.rule not in STRUCTURAL and uses[ref] == 1:
                slots.append(child.rule)
                inputs.append(Child(sites[ref], child.refs))
                owned.add(ref)
            else:
                slots.append(None)
                inputs.append(ref)
        blocks.append(Instance(Signature(root.rule, tuple(slots)), sites[root.idx], tuple(inputs)))
    return blocks[::-1]


COMPOSITE_TYPES = frozenset(
    {
        "IMPE(_,IMPE)",
        "IMPE(IMPE,_)",
        "IMPE(_,ANDI)",
        "ORE(_,_,IMPE,_,IMPE)",
        "BOTE(NEGE)",
        "IMPI(_,IMPI)",
        "DN(NEGI)",
    }
)


def compact_blocks(blocks: Sequence[Instance]) -> list[Instance]:
    """Keep the seven named signatures and split other composites into single lines."""
    result = []
    for block in blocks:
        if not any(block.generator.slots) or block.generator.label() in COMPOSITE_TYPES:
            result.append(block)
            continue
        for pos, line in block.expand():
            site = Site(pos, line.idx, line.depth, line.formula)
            signature = Signature(line.rule, (None,) * len(line.refs))
            result.append(Instance(signature, site, line.refs))
    return sorted(result, key=lambda b: b.site.position)


def expand(blocks: Sequence[Instance]) -> list[nd.NDLine]:
    scheduled = sorted((pair for block in blocks for pair in block.expand()), key=lambda p: p[0])
    if any(pos != i for i, (pos, _) in enumerate(scheduled)):
        raise ValueError("each proof position must be filled exactly once")
    return [line for _, line in scheduled]


def audit(path: Path, *, compact: bool = False):
    shapes = Counter()
    proofs_with_shape = Counter()
    proofs = lines_count = composite_proofs = 0
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt") as stream:
        for row in stream:
            if not row.strip():
                continue
            tokens = json.loads(row)["proof"].split()
            if tokens.count("QED") != 1 or tokens[-1] != "QED":
                raise ValueError(f"expected one terminal QED at record {proofs + 1}")
            lines = nd.parse_proof(tokens)
            blocks = factor(lines)
            if compact:
                blocks = compact_blocks(blocks)
            if not lines or expand(blocks) != lines:
                raise ValueError(f"round trip failed at record {proofs + 1}")
            labels = [b.generator.label() for b in blocks]
            shapes.update(labels)
            proofs_with_shape.update(set(labels))
            proofs += 1
            lines_count += len(lines)
            composite_proofs += len(blocks) < len(lines)
    return dict(
        proofs=proofs,
        lines=lines_count,
        generator_occurrences=shapes.total(),
        distinct_generators=len(shapes),
        proofs_with_composites=composite_proofs,
        occurrences=dict(sorted(shapes.items())),
        proofs_containing=dict(sorted(proofs_with_shape.items())),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("--compact", action="store_true", help="audit the 22-type vocabulary")
    args = parser.parse_args()
    print(json.dumps(audit(args.pool, compact=args.compact), indent=2))
