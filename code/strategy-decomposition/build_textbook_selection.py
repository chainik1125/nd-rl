"""Assemble the m14 textbook panel from source exercises without using model samples."""

import json
import os
import subprocess
from collections import Counter
from itertools import permutations
from pathlib import Path

from base_screen import EVAL, K12, definition
from build_base_screen_eval import theorem_keys, witnesses
from build_chain_recovery import audit, lean, read_rows, sha256_file
from build_omitted_k12 import write_rows
from encoder import actions_of_certificate, load, replay
from factor import nd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/textbook_problem"
EXP = ROOT / "experiments/strategy-decomposition"
OUT = EXP / "strategy-selection-rl/eval"
SOURCES = [
    *(
        DATA / "release_2026-10-02" / f"{x}.jsonl"
        for x in ("candidate_v0", "candidate_v1", "hand_proved_14", "batch3")
    ),
    *(DATA / "release_2026-09-30_v2" / f"{x}.jsonl" for x in ("lean", "lean_unsolved")),
    DATA / "candidates_b4/proved_v2_checked.jsonl",
]
prover = audit.ndprove


def blocked_keys(wanted, key_fn=theorem_keys):
    blocked = set()
    pools = [audit.load_textbook72()]
    for name in (
        "test_short_prompts",
        "test_long_prompts",
        "validation_36",
        "heldout",
        "transfer",
        "rl_targets",
        "train",
    ):
        pools.append(audit.load_pool(name))
    panels = [EXP / "chain-recovery/artifacts/k12-drop-s0/panel.jsonl"]
    for exp in ("chain-choice", "chain-choice-any-order"):
        panels.append(EXP / exp / "artifacts/inputs/panel.jsonl")
    for split in ("discovery", "confirmation", "retained", "omitted_k12"):
        files = sorted(EVAL.glob(f"m*/{split}.jsonl"))
        if len(files) != 23:
            raise ValueError(f"Incomplete prior panel: {split}")
        panels.extend(files)
    seen = set()
    for rows in [*pools, *(read_rows(p) for p in [*panels, K12])]:
        for row in rows:
            prompt = row["prompt"]
            if prompt not in seen:
                blocked.update(wanted.intersection(key_fn(prompt)))
                seen.add(prompt)
    return blocked


def mirror(f):
    if f[0] in ("atom", "bot"):
        return f
    args = f[1:][::-1] if f[0] == "and" else f[1:]
    return (f[0], *map(mirror, args))


def family_key(prompt):
    """Treat renaming, currying, premise order and reversed AND/OR branches as one family."""
    prem, goal = audit.curry(*prover.parse_prompt(prompt))

    def form(f, names):
        if f[0] == "atom":
            return ("atom", names[f[1]])
        children = [form(child, names) for child in f[1:]]
        if f[0] in ("and", "or"):
            children.sort()
        return (f[0], *children)

    def renamed(order):
        names = dict(zip("PQRS", order, strict=True))
        return tuple(sorted(form(f, names) for f in prem)), form(goal, names)

    return min(renamed(order) for order in permutations("PQRS"))


def restore_tree(t):
    """Translate a proof searched with reversed conjunctions back to the actual sequent."""
    kind, f = t[:2]
    if kind == "hyp":
        return kind, mirror(f)
    if kind == "box":
        return kind, mirror(f), restore_tree(t[2])
    rule, args = t[2:4]
    children = [restore_tree(child) for child in args]
    if rule == "ANDI":
        order = t[4] if len(t) == 5 else (0, 1)
        return kind, mirror(f), rule, children[::-1], tuple(1 - i for i in order)
    rule = {"ANDE1": "ANDE2", "ANDE2": "ANDE1"}.get(rule, rule)
    return kind, mirror(f), rule, children


class BoundedProver(prover.Prover):
    def prove(self, ctx, goal, budget):
        if self.nodes >= 3000:
            raise prover.Timeout
        return super().prove(ctx, goal, budget)


def searched_proof(prompt, mirrored):
    prem, goal = prover.parse_prompt(prompt)
    ctx = frozenset(map(mirror, prem)) if mirrored else frozenset(prem)
    goal = mirror(goal) if mirrored else goal
    search = BoundedProver(float("inf"), lem=True)
    try:
        for budget in range(1, 49 - len(prem)):
            tree = search.prove(ctx, goal, budget)
            if tree:
                return prover.emit(restore_tree(tree) if mirrored else tree, prem)[0]
    except prover.Timeout:
        pass
    return None


def usable_route(prompt, proof, method):
    if not proof:
        return None
    try:
        actions = actions_of_certificate(prompt, proof)
        if len(actions) > 48 or any(len(a) > 256 for a in actions):
            return None
        ok, cert, _ = replay(prompt, actions, assign=True)
    except (ValueError, load().ParseFail, IndexError):
        return None
    if not ok:
        return None
    lines = nd.parse_proof(cert.split())
    task, level = definition("m14")
    hits = [h for h in witnesses(lines, task)[level] if h["live"]]
    return dict(
        method=method,
        proof=cert,
        target=bool(hits),
        witness=hits,
        size=lean.term_size(cert),
        actions=len(actions),
    )


def distance(pos, neg):
    return (
        pos["source"] != neg["source"],
        pos["goal"] != neg["goal"],
        abs(pos["premises"] - neg["premises"]),
        abs(pos["size"] - neg["size"]),
        neg["name"],
    )


def main():
    if os.environ.get("PYTHONHASHSEED") != "0" or lean.verify_manifest():
        raise RuntimeError("Set PYTHONHASHSEED=0 and use the pinned checker.")
    version = subprocess.check_output([lean.lean_check.find_lean(), "--version"], text=True).strip()
    rows = [(p, r) for p in SOURCES for r in read_rows(p)]
    keys = {r["prompt"]: theorem_keys(r["prompt"]) for _, r in rows}
    print("Auditing source rows against protected pools, K12 and previous panels", flush=True)
    blocked = blocked_keys(set.union(*keys.values()))
    counts = Counter()
    candidates = []
    used = set()
    for path, r in rows:
        prompt = r["prompt"]
        if keys[prompt] & blocked:
            counts["protected_overlap"] += 1
            continue
        if keys[prompt] & used:
            counts["duplicate_class"] += 1
            continue
        used.update(keys[prompt])
        proofs = {}
        for method, proof in (
            ("archive", r.get("reference_proof")),
            ("search", searched_proof(prompt, False)),
            ("mirrored_search", searched_proof(prompt, True)),
        ):
            if proof and proof not in proofs:
                proofs[proof] = method
        routes = [
            route
            for proof, method in proofs.items()
            if (route := usable_route(prompt, proof, method))
        ]
        candidates.append((path, r, routes))
    print("Checking reconstructed proof routes with Lean", flush=True)
    checks = iter(
        lean.check([(r["prompt"], v["proof"]) for _, r, vs in candidates for v in vs], workers=2)
    )
    inventory = []
    for path, r, routes in candidates:
        valid = [v for v in routes if next(checks)]
        if not valid:
            counts["no_usable_verified_route"] += 1
            continue
        best = {
            flag: min(
                (v for v in valid if v["target"] == flag),
                key=lambda v: (v["size"], v["actions"], v["method"]),
                default=None,
            )
            for flag in (True, False)
        }
        target, other = best[True], best[False]
        if target and other and target["size"] == other["size"]:
            label = "optional"
        elif target and (not other or target["size"] < other["size"]):
            label = "target"
        else:
            label = "alternative"
        src = r.get("source") or r
        prem, goal = prover.parse_prompt(r["prompt"])
        inventory.append(
            dict(
                name=r["name"],
                prompt=r["prompt"],
                source=src.get("id") or src["src"],
                location=src.get("where"),
                item=src.get("number"),
                file=str(path.relative_to(ROOT)),
                label=label,
                goal=goal[0],
                premises=len(prem),
                size=min(v["size"] for v in valid),
                routes=[v for v in best.values() if v],
            )
        )
    assert next(checks, None) is None
    # Reserve course and textbook exercises for the locked test. Metamath is development.
    dev_sources = ["metamath"]
    selected = []
    families = set()
    skipped_relatives = Counter()
    for split in ("test", "dev"):
        pool = [r for r in inventory if (r["source"] in dev_sources) == (split == "dev")]
        for r in pool:
            r["family"] = family_key(r["prompt"])
        skipped_relatives[split] = sum(
            r["label"] == "target" and r["family"] in families for r in pool
        )
        pool = [r for r in pool if r["family"] not in families]
        controls = [r for r in pool if r["label"] == "alternative"]
        for r in sorted((r for r in pool if r["label"] == "target"), key=lambda r: r["name"]):
            c = min(controls, key=lambda c: distance(r, c))
            controls.remove(c)
            pair = f"{split}-{r['name']}"
            selected.extend([dict(row, split=split, pair=pair) for row in (r, c)])
        selected.extend(dict(r, split=split, pair=None) for r in pool if r["label"] == "optional")
        families.update(r["family"] for r in selected)
    OUT.mkdir(exist_ok=True)
    for split in ("dev", "test"):
        write_rows(
            OUT / f"{split}.jsonl",
            ({"name": r["name"], "prompt": r["prompt"]} for r in selected if r["split"] == split),
        )
    write_rows(
        OUT / "labels.jsonl",
        ({k: v for k, v in r.items() if k not in {"prompt", "family"}} for r in selected),
    )
    summary = dict(
        source_rows=len(rows),
        inputs={str(p.relative_to(ROOT)): sha256_file(p) for p in SOURCES},
        k12_sha256=sha256_file(K12),
        lean=version,
        exclusions=dict(counts),
        inventory=dict(Counter(r["label"] for r in inventory)),
        dev_sources=dev_sources,
        target_relatives_excluded=dict(skipped_relatives),
        panel={
            s: dict(Counter(r["label"] for r in selected if r["split"] == s))
            for s in ("dev", "test")
        },
        files={p: sha256_file(OUT / p) for p in ("dev.jsonl", "test.jsonl", "labels.jsonl")},
    )
    assert sum(counts.values()) + len(inventory) == len(rows)
    (OUT / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["panel"]), flush=True)


if __name__ == "__main__":
    main()
