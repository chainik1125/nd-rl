#!/usr/bin/env python3
"""T1 checker for textbook-problem sets (plan.md section 3), Lean-only. Written 2026-10-18.

For every row: schema; prompt parses, <= 4 atoms, <= 8 premises, classically valid; the pinned `abs`
tokenizer encodes prompt and proof and decodes them back, prompt + proof within the model's 1024-token
window; the reference proof has <= 64 lines, its line count matches `reference_lines`, and Lean 4 accepts
its lean_seq rendering (Lean alone decides; the retired ND verifier is not imported); curry-aware
renaming-class overlap with the sealed sets, the pools, the release bundles, and duplicates within the
set. Fills `lean_statement`, `lean_reference_proof` and `term_size`.

    cd code && uv run python textbook_problem/check.py --inp IN.jsonl --out OUT.jsonl --report REPORT.json
"""

import argparse
import collections
import itertools
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../ws3"), os.path.join(HERE, "../ws3/fork_pin"),
                os.path.join(HERE, "../experiments/current/r1_cot/vendor")]
import lean  # noqa: E402
import ndprove  # noqa: E402
import transcribe as T  # noqa: E402
from data import canon_key, load_pool, load_textbook72, thm_of_prompt  # noqa: E402
from nd_data import canonical_theorem  # noqa: E402
from tokenizer import Tokenizer  # noqa: E402

D = os.path.join(HERE, "../../data/textbook_problem")
REQUIRED = ["name", "prompt", "src", "where", "number", "original", "encoding_notes", "reference_proof", "reference_lines"]
MAX_ATOMS, MAX_PREM, MAX_LINES, MAX_TOKENS = 4, 8, 64, 1024


def ev(f, v):
    op = f[0]
    if op == "atom":
        return v[f[1]]
    if op == "bot":
        return False
    if op == "not":
        return not ev(f[1], v)
    a, b = ev(f[1], v), ev(f[2], v)
    return a and b if op == "and" else a or b if op == "or" else (not a) or b


def classically_valid(prem, goal):
    names = sorted({a[1] for f in [goal, *prem] for a in ndprove.atoms(f)})
    for bits in itertools.product([False, True], repeat=len(names)):
        v = dict(zip(names, bits, strict=True))
        if all(ev(p, v) for p in prem) and not ev(goal, v):
            return False
    return True


def curry(prem, goal):
    prem = list(prem)
    while goal[0] == "imp":
        prem.append(goal[1])
        goal = goal[2]
    return prem, goal


def keys(prompt):
    """Renaming-class keys of a prompt and of its curried form (gen.canon_key, canonical_theorem)."""
    prem, goal = ndprove.parse_prompt(prompt)
    out = set()
    for p, g in ((prem, goal), curry(prem, goal)):
        p2, g2, _ = T.rename(list(p), g)
        pr = T.make_prompt(p2, g2)
        out |= {("ct", canonical_theorem(pr)), ("ck", canon_key(thm_of_prompt(pr)))}
    return out


def index(prompts):
    s = {}
    for p in prompts:
        for k in keys(p):
            s.setdefault(k, p)
    return s


def reference_sets():
    sets = {"textbook72": index([r["prompt"] for r in load_textbook72()]),
            "test_short+long": index([r["prompt"] for r in load_pool("test_short_prompts") + load_pool("test_long_prompts")])}
    for n in ("validation_36", "heldout", "transfer", "rl_targets", "train"):
        sets[n] = index([r["prompt"] for r in load_pool(n)])
    for f in ("candidate_v0", "candidate_v1", "handwritten", "lean", "lean_unsolved"):
        sets["v2:" + f] = index([json.loads(l)["prompt"] for l in open(os.path.join(D, "release_2026-09-30_v2", f + ".jsonl"))])
    for f in ("candidate_v0", "candidate_v1", "hand_proved_14", "batch3", "derived"):
        sets["r1002:" + f] = index([json.loads(l)["prompt"] for l in open(os.path.join(D, "release_2026-10-02", f + ".jsonl"))])
    return sets


def n_lines(proof):
    return sum(1 for ln in proof.replace(" QED", "").split(" ; ") if ln.strip().startswith("N"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--no-overlap", action="store_true", help="skip the overlap audit (sealed sets and pools not needed)")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.inp)]
    tk = Tokenizer("abs")
    fails = collections.defaultdict(list)  # check -> names

    def fail(check, r, why=""):
        fails[check].append(f"{r.get('name')} {why}".strip())

    pairs, pair_rows = [], []
    for r in rows:
        if any(k not in r for k in REQUIRED):
            fail("schema", r, f"missing {[k for k in REQUIRED if k not in r]}")
        try:
            prem, goal = ndprove.parse_prompt(r["prompt"])
        except Exception as e:  # noqa: BLE001
            fail("prompt_parses", r, repr(e))
            continue
        atoms = {a[1] for f in [goal, *prem] for a in ndprove.atoms(f)}
        if len(atoms) > MAX_ATOMS:
            fail("atoms<=4", r, str(sorted(atoms)))
        if len(prem) > MAX_PREM:
            fail("premises<=8", r, str(len(prem)))
        if not classically_valid(prem, goal):
            fail("classically_valid", r)
        try:
            ids_p = tk.encode_prompt(r["prompt"])
        except KeyError as e:
            fail("tokenizer_prompt", r, repr(e))
            ids_p = None
        proof = r.get("reference_proof")
        if not proof:
            fail("reference_present", r)
            continue
        n = n_lines(proof)
        if n != r.get("reference_lines"):
            fail("reference_lines_matches", r, f"{n} != {r.get('reference_lines')}")
        if n > MAX_LINES:
            fail("lines<=64", r, str(n))
        try:
            ids_b = tk.encode_proof(proof)
            if tk.decode(ids_b).split() != proof.split():
                fail("tokenizer_roundtrip", r)
            if ids_p is not None and len(ids_p) + len(ids_b) > MAX_TOKENS:
                fail("tokens<=1024", r, str(len(ids_p) + len(ids_b)))
        except (KeyError, ValueError) as e:
            fail("tokenizer_proof", r, repr(e))
        try:
            r["lean_statement"] = lean.statement(r["prompt"])
            r["lean_reference_proof"] = lean.lean_proof(proof)
            r["term_size"] = lean.term_size(proof)
            pairs.append((r["prompt"], proof))
            pair_rows.append(r)
        except Exception as e:  # noqa: BLE001
            fail("lean_renders", r, repr(e))
    version = subprocess.run([lean.lean_check.find_lean(), "--version"], capture_output=True, text=True).stdout.strip()
    for r, ok in zip(pair_rows, lean.check(pairs), strict=True):
        r["lean_check"] = {"ok": ok, "version": version, "date": "2026-10-18"}
        if not ok:
            fail("lean_accepts", r)
    # overlap: within the set, then against every reference set
    seen = {}
    for r in rows:
        for k in keys(r["prompt"]):
            if k in seen and seen[k] != r["name"]:
                fail("no_duplicate_in_set", r, f"twin of {seen[k]}")
                break
            seen.setdefault(k, r["name"])
    overlap = {}
    if not args.no_overlap:
        sets = reference_sets()
        for r in rows:
            ks = keys(r["prompt"])
            hits = sorted({s for s, idx in sets.items() if any(k in idx for k in ks)})
            if hits:
                fail("no_overlap", r, ",".join(hits))
                overlap[r["name"]] = hits
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    checks = ["schema", "prompt_parses", "atoms<=4", "premises<=8", "classically_valid", "tokenizer_prompt", "reference_present",
              "reference_lines_matches", "lines<=64", "tokenizer_roundtrip", "tokenizer_proof", "tokens<=1024", "lean_renders",
              "lean_accepts", "no_duplicate_in_set"] + ([] if args.no_overlap else ["no_overlap"])
    failed_names = {n.split(" ")[0] for v in fails.values() for n in v}
    report = {
        "input": os.path.abspath(args.inp), "rows": len(rows), "pass": len(rows) - len(failed_names), "fail": len(failed_names),
        "lean": version, "checks": {c: {"fail": len(fails.get(c, [])), "names": fails.get(c, [])} for c in checks},
        "overlap_sets_audited": [] if args.no_overlap else sorted(reference_sets().keys()),
        "term_size": {"n": sum("term_size" in r for r in rows), "mean": round(sum(r["term_size"] for r in rows if "term_size" in r) / max(1, sum("term_size" in r for r in rows)), 2)},
    }
    json.dump(report, open(args.report, "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "overlap_sets_audited"}, indent=1))


if __name__ == "__main__":
    main()
