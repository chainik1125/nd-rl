"""Freeze independent rollout exercises and the m14 clean replay draw."""

import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from base_screen import K12, TRAINING
from base_screen_templates import PAIR_RESULT, render, schema
from build_base_screen_eval import witnesses
from build_base_screen_pools import export
from build_chain_recovery import audit, lean, read_rows, sha256_file
from build_omitted_k12 import write_rows
from build_textbook_selection import EXP, blocked_keys, family_key, theorem_keys
from encoder import actions_of_certificate
from factor import nd
from generators import formula

DEST = EXP / "m14-strategy-reliability"
BOOK = EXP / "strategy-selection-rl/eval"
SCHEMAS = {
    "final": PAIR_RESULT,
    "conditional": schema(
        "cond",
        "(A > B);C",
        "| A : AS",
        "| B : IMPE N1 N3",
        "| (B & C) : ANDI N4 N2",
        "(A > (B & C)) : IMPI N3 N5",
    ),
    "elimination": schema(
        "elim",
        "A;(A > B);C;((B & C) > D)",
        "B : IMPE N2 N1",
        "(B & C) : ANDI N5 N3",
        "D : IMPE N4 N6",
    ),
    "case": schema(
        "case",
        "(A v (B & C));(A > B);C",
        "| A : AS",
        "| B : IMPE N2 N4",
        "| (B & C) : ANDI N5 N3",
        "| (B & C) : AS",
        "| (B & C) : R N7",
        "(B & C) : ORE N1 N4 N6 N7 N8",
    ),
}


def signature(prompt):
    # Every transformation in family_key preserves counts of non-implication connectives
    # and the total number of atom occurrences (currying moves implication antecedents).
    parts = prompt.split()
    return tuple(parts.count(t) for t in ("&", "v", "~", "F")) + (
        sum(parts.count(t) for t in "PQRS"),
    )


def build(out):
    rng = random.Random(140512)
    rows = []
    within = set()
    for group, template in SCHEMAS.items():
        count = 0
        while count < 154:
            bindings = {}
            for v in "ABCD":
                f = formula(rng, 2)
                while f in bindings.values():
                    f = formula(rng, 2)
                bindings[v] = f
            prompt, proof = render(template, bindings, "")
            ps, goal = audit.ndprove.parse_prompt(prompt)
            if goal in ps or len(set(ps)) != len(ps):
                continue
            family = family_key(prompt)
            if family in within:
                continue
            within.add(family)
            rows.append((group, prompt, proof))
            count += 1
    wanted = set().union(*(theorem_keys(p) | {("family", family_key(p))} for _, p, _ in rows))
    sigs = {signature(p) for _, p, _ in rows}

    def keys(p):
        ks = theorem_keys(p)
        if signature(p) in sigs:
            ks.add(("family", family_key(p)))
        return ks

    blocked = blocked_keys(wanted, keys)
    protected = [
        r["prompt"] for split in ("dev", "test") for r in read_rows(BOOK / f"{split}.jsonl")
    ]
    # Also protect the sealed set's families when drawing clean replay.
    replay_protected = protected + [r["prompt"] for r in audit.load_textbook72()]
    replay_sigs = {signature(p) for p in replay_protected}
    replay_families = {family_key(p) for p in replay_protected}
    for p in protected:
        blocked.update(keys(p))
    targets, refs, counts = [], [], Counter()
    for group, prompt, proof in rows:
        ks = keys(prompt)
        if counts[group] == 128 or ks & blocked:
            continue
        actions = actions_of_certificate(prompt, proof)
        if len(actions) > 48 or any(len(a) + 1 > 256 for a in actions):
            continue
        lines = nd.parse_proof(proof.split())
        hits = [h["root"] for h in witnesses(lines, 4)["specific"] if h["live"]]
        final = lines[-1]
        index = {
            "final": final.idx,
            "conditional": final.refs[-1],
            "elimination": final.refs[-1],
            "case": final.refs[2] if final.rule == "ORE" else None,
        }[group]
        if index not in hits:
            raise ValueError((group, "wrong target position"))
        name = f"r14-{group}-{counts[group]:03}"
        counts[group] += 1
        targets.append(dict(name=name, prompt=prompt))
        refs.append(dict(name=name, group=group, proof=proof, root=index))
        blocked.update(ks)
    if list(counts.values()) != [128] * 4 or not all(
        lean.check(
            [(r["prompt"], v["proof"]) for r, v in zip(targets, refs, strict=True)], workers=2
        )
    ):
        raise ValueError("Quota or Lean verification failed")
    write_rows(out / "rollout.jsonl", targets)
    write_rows(out / "references.jsonl", refs)
    print("Verified 512 rollout problems; preparing replay", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        pool = Path(tmp) / "pool.jsonl"
        export(K12, TRAINING, "m14", pool)
        rows = list(read_rows(pool))
        rng.shuffle(rows)
        replay = []
        for r in rows:
            p = r["prompt"]
            if signature(p) in replay_sigs and family_key(p) in replay_families:
                continue
            if witnesses(nd.parse_proof(r["proof"].split()), 4)["specific"]:
                raise ValueError("m14 exposure in clean replay")
            replay.append({k: r[k] for k in ("prompt", "proof", "n_lines")})
            if len(replay) == 20000:
                break
        assert len(replay) == 20000
        write_rows(out / "replay.jsonl", replay)
    config = dict(
        seed=0,
        eval_seed=72032,
        pool_seed=140512,
        rounds=4,
        k=32,
        temperature=0.8,
        eval_temperature=1.0,
        steps=600,
        records=128,
        retain=20000,
        max_per_theorem=4,
        rl_weight=4,
        groups=counts,
        lean="4.36.0",
        checkpoint=json.loads((BOOK.parent / "registration.json").read_text())["checkpoints"][
            "m14"
        ],
        inputs={p.name: sha256_file(p) for p in sorted(out.glob("*.jsonl"))},
        eval=json.loads((BOOK / "manifest.json").read_text())["files"],
    )
    path = DEST / "registration.json"
    blob = json.dumps(config, indent=2) + "\n"
    if path.exists() and path.read_text() != blob:
        raise ValueError("Inputs differ from the registered build")
    return blob


if __name__ == "__main__":
    artifact = DEST / "artifacts"
    artifact.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=artifact) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        registration = build(stage)
        dest = artifact / "inputs"
        if dest.exists():
            for name, digest in json.loads(registration)["inputs"].items():
                if sha256_file(dest / name) != digest:
                    raise ValueError(f"Existing artifact differs: {name}")
        else:
            stage.replace(dest)
        (DEST / "registration.json").write_text(registration)
