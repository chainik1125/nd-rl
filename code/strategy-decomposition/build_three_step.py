"""Freeze the three-step development, rollout and locked template families and witnesses."""

import json
import random
import tempfile
from collections import Counter
from itertools import product
from pathlib import Path

from base_screen_score import lean_version
from base_screen_templates import PAIR_RESULT, existing, render, schema
from build_chain_recovery import audit, lean, read_rows, sha256_file
from build_m14_reliability import signature
from build_omitted_k12 import write_rows
from build_textbook_selection import EXP, SOURCES, blocked_keys, family_key, theorem_keys
from encoder import actions_of_certificate, replay, state_tokenizer
from factor import nd
from generators import formula
from three_step import evidence

DEST = EXP / "three-step-recovery"
POOL_SEED = 73031
SOURCES_ARG = ("given", "project", "inject", "duplicate")
ENDS = ("final", "discharge", "inject-result", "pair-result")
DEV = (("given", "final"), ("project", "final"), ("inject", "final"), ("given", "discharge"))
RL = (
    ("given", "inject-result"),
    ("project", "discharge"),
    ("inject", "discharge"),
    ("duplicate", "final"),
)
LOCKED = [pair for pair in product(SOURCES_ARG, ENDS) if pair not in DEV + RL]


def template(source, ending, alternative):
    p = "(A & D)" if source == "project" else "A"
    arg = {"given": "A", "project": "A", "inject": "(A v D)", "duplicate": "(A & A)"}[source]
    conditional = ending == "discharge"
    f, g = f"({arg} > B)", "(B > C)"
    premises = [f, g] if conditional else [p, f, g]
    steps = []
    depth = ""

    def step(text):
        steps.append(depth + text)
        return f"N{len(premises) + len(steps)}"

    if conditional:
        depth = "| "
        x = step(f"{p} : AS")
        fn, gn = "N1", "N2"
    else:
        x, fn, gn = "N1", "N2", "N3"
    if source == "project":
        a = step(f"A : ANDE1 {x}")
    elif source == "inject":
        a = step(f"{arg} : ORI1 {x}")
    elif source == "duplicate":
        a = step(f"{arg} : ANDI {x} {x}")
    else:
        a = x
    b = step(f"B : IMPE {fn} {a}")
    c = step(f"C : IMPE {gn} {b}")
    pair = f"({p} & C)" if alternative else f"(C & {p})"
    pair_line = step(f"{pair} : ANDI {x} {c}" if alternative else f"{pair} : ANDI {c} {x}")
    if conditional:
        depth = ""
        step(f"({p} > {pair}) : IMPI {x} {pair_line}")
    elif ending == "inject-result":
        step(f"({pair} v D) : ORI1 {pair_line}")
    elif ending == "pair-result":
        step(f"({pair} & {p}) : ANDI {pair_line} {x}")
    return schema(f"{source}-{ending}", ";".join(premises), *steps)


def cells():
    for split, templates, quota in (("dev", DEV, 16), ("rollout", RL, 128), ("locked", LOCKED, 16)):
        for source, ending in templates:
            labels = ("target",) if split == "rollout" else ("target", "alternative")
            for label in labels:
                yield split, label, template(source, ending, label == "alternative"), quota
    yield "dev", "forward", existing("forward_chain"), 32
    yield "dev", "left", PAIR_RESULT, 32


def keys(prompt):
    return theorem_keys(prompt) | {("family", family_key(prompt))}


def build(out):
    rng = random.Random(POOL_SEED)
    choices, candidates = [], set()
    for split, label, shape, quota in cells():
        bucket = []
        while len(bucket) < quota * 2:
            binding = {}
            for v in "ABCD":
                f = formula(rng, 2)
                while f in binding.values():
                    f = formula(rng, 2)
                binding[v] = f
            prompt, proof = render(shape, binding, "")
            ps, goal = audit.ndprove.parse_prompt(prompt)
            if goal in ps or len(set(ps)) != len(ps) or prompt in candidates:
                continue
            candidates.add(prompt)
            bucket.append((prompt, proof))
        choices.append((split, label, shape.name, quota, bucket))
    signatures = {signature(p) for p in candidates}
    wanted = set().union(*(keys(p) for p in candidates))

    def relevant(p):
        return keys(p) if signature(p) in signatures else set()

    blocked = blocked_keys(wanted, relevant)
    extra = [
        *SOURCES,
        EXP / "m14-strategy-reliability/artifacts/inputs/rollout.jsonl",
        *(EXP / f"strategy-selection-rl/eval/{s}.jsonl" for s in ("dev", "test")),
    ]
    for path in extra:
        for r in read_rows(path):
            blocked.update(wanted.intersection(relevant(r["prompt"])))
    # Audit the additional textbook checker releases as well.
    for prompt_map in audit.reference_sets().values():
        for prompt in set(prompt_map.values()):
            blocked.update(wanted.intersection(relevant(prompt)))

    refs, panels, literal = [], {s: [] for s in ("dev", "locked", "rollout")}, []
    for split, label, shape, quota, bucket in choices:
        n = 0
        for prompt, proof in bucket:
            k = keys(prompt)
            if k & blocked:
                continue
            actions = actions_of_certificate(prompt, proof)
            if len(actions) > 48 or any(len(a) + 1 > 256 for a in actions):
                continue
            ok, generated, env = replay(prompt, actions, assign=True)
            if not ok:
                raise ValueError((shape, "reference replay"))
            tags = {
                t
                for t, v in evidence(nd.parse_proof(generated.split())).items()
                if any(live for _, live in v)
            }
            expected = {
                "target": {"forward", "left", "triple"},
                "alternative": {"forward"},
                "forward": {"forward"},
                "left": {"left"},
            }[label]
            if tags != expected:
                raise ValueError((shape, label, tags))
            # Opaque sampler IDs keep the reference family and class out of its inputs.
            name = f"ts-{split}-{len(panels[split]):04}"
            panels[split].append(dict(name=name, prompt=prompt))
            refs.append(
                dict(
                    name=name,
                    split=split,
                    label=label,
                    family=shape,
                    pair=f"{shape}-{n:03}"
                    if split != "rollout" and label in ("target", "alternative")
                    else None,
                    proof=proof,
                    lines=len(nd.parse_proof(proof.split())),
                    actions=len(actions),
                )
            )
            literal.append(lean.statement(prompt) + " " + state_tokenizer().text(env.text))
            blocked.update(k)
            n += 1
            if n == quota:
                break
        if n != quota:
            raise ValueError((split, label, shape, n, quota))
    version = lean_version()
    if not all(lean.lean_check.check_theorems(literal, workers=2)):
        raise ValueError("Lean rejected a replayed reference")
    for split, rows in panels.items():
        write_rows(out / f"{split}.jsonl", rows)
    write_rows(out / "witnesses.jsonl", refs)
    cfg = dict(
        pool_seed=POOL_SEED,
        sampling_seed=73032,
        k=32,
        temperature=1.0,
        lean=version,
        quotas=dict(Counter(f"{r['split']}/{r['label']}" for r in refs)),
        files={p.name: sha256_file(p) for p in sorted(out.glob("*.jsonl"))},
    )
    (out / "manifest.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        stage = Path(tmp) / "eval"
        stage.mkdir()
        build(stage)
        dest = DEST / "eval"
        if dest.exists():
            if any(sha256_file(p) != sha256_file(dest / p.name) for p in stage.iterdir()):
                raise ValueError("Existing frozen panel differs")
        else:
            stage.replace(dest)
        print((dest / "manifest.json").read_text())
