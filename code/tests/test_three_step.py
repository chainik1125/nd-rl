import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/strategy-decomposition"))
from factor import nd  # noqa: E402
from three_step import evidence  # noqa: E402
from three_step_gate import decision  # noqa: E402


def from_ops(ops):
    # Parser fixtures use only references and inference rules; the bundled smoke
    # exercises the literal-text Lean judge with well-typed witnesses.
    return nd.parse_proof(
        (" ".join(f"N{i} P : {op} ;" for i, op in enumerate(ops, 1)) + " QED").split()
    )


@pytest.mark.parametrize(
    "extra,written,live",
    [
        (["ANDI N5 N1"], True, True),
        (["R N5", "ANDI N6 N1", "R N7"], True, True),
        (["ANDI N5 N1", "R N1"], True, False),
        (["ANDI N1 N5"], False, False),
        (["ANDI N4 N1"], False, False),
        (["IMPE N4 N3", "ANDI N6 N1"], False, False),
    ],
)
def test_triple_edges(extra, written, live):
    hit = evidence(from_ops(["PR", "PR", "PR", "IMPE N2 N1", "IMPE N3 N4", *extra]))["triple"]
    assert bool(hit) == written and any(used for _, used in hit) == live


def test_independent_traversal_of_frozen_witnesses():
    folder = ROOT / "experiments/strategy-decomposition/three-step-recovery/eval"
    counts = Counter()
    families = {}
    for line in (folder / "witnesses.jsonl").read_text().splitlines():
        row = json.loads(line)
        nodes = {}
        for decl in row["proof"].split(";")[:-1]:
            lhs, rhs = decl.strip().split(":")
            op, *refs = rhs.split()
            chain = [nodes[r] for r in refs]
            tree = chain[0] if op == "R" else (op, chain)
            nodes[lhs.split()[0]] = tree

        def uses_triple(node):
            rule, refs = node
            return (rule == "ANDI" and refs[0][0] == "IMPE" and refs[0][1][1][0] == "IMPE") or any(
                uses_triple(c) for c in refs
            )

        expected = row["label"] == "target"
        assert uses_triple(tree) == expected
        assert (
            any(live for _, live in evidence(nd.parse_proof(row["proof"].split()))["triple"])
            == expected
        )
        counts[row["split"], row["label"]] += 1
        if expected:
            assert families.setdefault(row["family"], row["split"]) == row["split"]
    assert counts == {
        ("dev", "target"): 64,
        ("dev", "alternative"): 64,
        ("dev", "left"): 32,
        ("dev", "forward"): 32,
        ("rollout", "target"): 512,
        ("locked", "target"): 128,
        ("locked", "alternative"): 128,
    }
    assert Counter(families.values()) == {"dev": 4, "rollout": 4, "locked": 8}


def test_gate_requires_both_components_and_family_coverage():
    groups = []
    counts = {}
    for label, size, tag in [
        ("target", 64, "triple"),
        ("forward", 32, "forward"),
        ("left", 32, "left"),
        ("alternative", 64, "triple"),
    ]:
        for i in range(size):
            name = f"{label}{i}"
            groups.append(dict(name=name, label=label, family=str(i % 4)))
            counts[name] = dict(attempts=32, valid=8)
            counts[name][tag] = 8 if i < 13 else 0
    assert decision(counts, groups)["passed"]
    counts["left0"]["left"] = 6
    assert not decision(counts, groups)["passed"]
    counts["left0"]["left"] = 8
    for r in groups:
        r["family"] = "only"
    assert not decision(counts, groups)["passed"]
