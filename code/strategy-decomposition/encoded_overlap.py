"""Measure exact canonical consumer (state, action) overlap before random name shifts."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import encoder
from proof_methods import decompose, nd


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def consumer_roles(proof):
    plan = decompose(nd.parse_proof(proof.split()))
    return {
        idx: tags & {"forward chain", "curried application"}
        for idx, tags in plan.matches.items()
        if ("apply", "apply") in plan.compositions[idx]
    }


def action_line_ids(env, proof):
    # Box openers precede their contents in the action stream. Follow the original
    # binder names through first-appearance numbering before canonical scope renaming.
    original = {}
    tokens = []
    for token in env.proof_tokens(proof):
        if isinstance(token, tuple):
            name = original.setdefault(token[1], f"n{len(original) + 1}")
            tokens.append(name)
        else:
            tokens.append(token)
    source = {name: idx for idx, name in original.items()}
    return [source[act[1]] if act[0] == "have" else None for act in env.split_actions(tokens)]


def applications(env, tokenizer, row, roles=None):
    steps, _, _ = env.decompose(row["prompt"], row["proof"], canon=True)
    line_ids = action_line_ids(env, row["proof"]) if roles is not None else [None] * len(steps)
    for idx, (state, action, _) in zip(line_ids, steps, strict=True):
        if roles is not None and idx not in roles:
            continue
        term = action[action.index(":=") + 1 :] if action[0] == "have" else []
        if len(term) == 3 and env.is_name(term[0]) and env.is_name(term[1]) and term[2] == ";":
            key = (
                bytes(tokenizer.encode_toks(state)),
                bytes(tokenizer.encode_toks(action) + [tokenizer.eos]),
            )
            yield idx, key
        elif roles is not None:
            raise ValueError(f"consumer {idx} did not render as an application")


def audit(control, pools):
    env = encoder.load()
    tokenizer = encoder.state_tokenizer()
    targets = defaultdict(Counter)
    exposed = 0
    for row in records(control):
        roles = consumer_roles(row["proof"])
        if not roles:
            continue
        exposed += 1
        seen = set()
        for idx, key in applications(env, tokenizer, row, roles):
            seen.add(idx)
            targets["either"][key] += 1
            for role in roles[idx]:
                targets[role][key] += 1
        if seen != set(roles):
            raise ValueError("missing consumer in action stream")
    results = {}
    for path in pools:
        hits = Counter()
        n = 0
        for row in records(path):
            n += 1
            for _, key in applications(env, tokenizer, row):
                if key in targets["either"]:
                    hits[key] += 1
        results[str(path)] = {
            "rows": n,
            "by_role": {
                role: {
                    "target_occurrences": counts.total(),
                    "matched_target_occurrences": sum(counts[k] for k in hits),
                    "distinct_target_pairs": len(counts),
                    "matched_distinct_pairs": len(counts.keys() & hits.keys()),
                    "matching_pool_occurrences": sum(hits[k] for k in counts),
                }
                for role, counts in targets.items()
            },
        }
    return {"exposed_control_rows": exposed, "pools": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--compare", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.control, args.compare), indent=2))
