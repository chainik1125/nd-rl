"""Count model-emitted tokens owned by logical inferences, regions, and citation pairs."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from proof_methods import ENCODE, decompose, nd
from state_env import split_actions  # Dan's fork on PYTHONPATH

STRIPPED = {"have", ":", ":=", ";", "<eos>"}
ATOMS = {"P", "Q", "R", "S"}


def action_costs(body):
    # Keep original line identifiers for attribution. Renaming an identifier preserves length.
    tokens = [f"n{t.idx}" if isinstance(t, nd.Name) else t for t in nd.proof_tokens(body)]
    actions = split_actions(tokens)
    costs = defaultdict(Counter)
    closes = []
    for action in actions[:-1]:  # The last 'exact' closes the entire proof.
        if action[0] == "exact":
            idx = closes.pop()
        else:
            idx = int(action[1][1:])
            term = action[action.index(":=") + 1]
            if term == "Or.elim":
                closes.extend((idx, idx))
            elif term == "(":
                closes.append(idx)
        c = costs[idx]
        c["full"] += len(action) + 1
        c["stripped"] += sum(t not in STRIPPED for t in action)
        c["atoms"] += sum(t in ATOMS for t in action)
    if closes or actions[-1][0] != "exact":
        raise ValueError("unbalanced proof actions")
    return costs


def summary(hist):
    values = sorted(hist)
    return {
        "n": hist.total(),
        "min": values[0],
        "median": median(hist.elements()),
        "max": values[-1],
    }


def audit(path):
    groups = {
        name: defaultdict(lambda: defaultdict(Counter))
        for name in ("family", "region", "pair", "rule")
    }

    def record(group, label, cost):
        for metric, count in cost.items():
            groups[group][label][metric][count] += 1

    proofs = 0
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as rows:
        for row in rows:
            body = json.loads(row)["proof"]
            lines = nd.parse_proof(body.split())
            plan = decompose(lines)
            costs = action_costs(body)
            source = {}
            by_id = {line.idx: line for line in lines}
            for line in lines:
                source[line.idx] = source[line.refs[0]] if line.rule == "R" else line.idx
                if line.rule not in ENCODE:
                    continue
                family = ENCODE[line.rule][0]
                if line.idx not in costs:
                    raise ValueError(f"missing rendered inference in row {proofs + 1}")
                c = costs[line.idx]
                # AS binder declarations belong to the opener. Logical uses come from
                # the disjunction and branch results, or the single discharged result.
                refs = line.refs
                if line.rule in {"IMPI", "NEGI"}:
                    refs = refs[1:]
                elif line.rule == "ORE":
                    refs = (refs[0], refs[2], refs[4])
                c["references"] = len(refs)
                c["premise_references"] = sum(by_id[source[r]].rule == "PR" for r in refs)
                record("rule", line.rule, c)
                record("family", family, c)
                for ref in refs:
                    producer = by_id[source[ref]]
                    if producer.rule in ENCODE:
                        pair = f"{ENCODE[producer.rule][0]} -> {family}"
                        record("pair", pair, {m: c[m] + costs[producer.idx][m] for m in c})
            for family, moves in plan.regions.values():
                cost = {
                    m: sum(costs[move.site.idx][m] for move in moves)
                    for m in costs[moves[0].site.idx]
                }
                record("region", family, cost)
            proofs += 1
    return {
        "proofs": proofs,
        **{
            group: {
                label: {metric: summary(hist) for metric, hist in metrics.items()}
                for label, metrics in labels.items()
            }
            for group, labels in groups.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    print(json.dumps(audit(parser.parse_args().pool), indent=2, sort_keys=True))
