#!/usr/bin/env python3
"""Fold the 2026-10-17 checks into batch 4: candidates_b4/proved.jsonl -> candidates_b4/proved_v2.jsonl.

- Reference proofs from ndprove (Lean-checked, <= 64 lines) for rows the minlen search left unproved;
  the shortest Lean-accepted proof over the ndprove output files given with --found.
- Every reference proof (old and new) re-checked by Lean; the verdict and `lean --version` recorded.
- Isabelle `where` line numbers corrected (the scraper counted lines after stripping comments).
- Three LEAN-GitHub rows whose `original` is a mid-proof tactic state, not the printed theorem, are
  dropped to excluded_v2_additions.jsonl with the reason; the other Lean-scan rows get `source_check`.
- proof_features / length_bin / family / tags recomputed for new rows (features from ndprove; the
  derived-ORE restricted search is not run, so requires_derived_ore is None for them).

    cd code && uv run python textbook_problem/fold_b4.py --found A.jsonl B.jsonl ...
"""
import argparse
import collections
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lean  # noqa: E402
import ndprove  # noqa: E402

B4 = os.path.join(HERE, "../../data/textbook_problem/candidates_b4")
BINS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 15), (16, 10**9)]
DROP = {  # name -> reason (checked against the pinned source files, 2026-10-17)
    "HTPI.not_imp_iff_not_and": "tactic state after `rw [not_imp]`, not the printed theorem ¬(q → p) ↔ ¬p ∧ q (HTPIDefs.lean:69); the printed form is a new candidate (audit 2026-10-17: no twin)",
    "HTPI.two_imp": "tactic state after `contrapos; assume; have`, not the printed theorem P → Q, Q → ¬R ⊢ R → ¬P (IntroLean.lean:23), which is already in the batch as robertylewis/leanclass two_imp",
    "MyNat.contrapositive": "tactic state after `rw [not_iff_imp_false]`, not the printed theorem (P → Q) → (¬Q → ¬P) (inductive_types.lean:673); the printed form is a renaming-class twin of a validation_36 problem",
}


def length_bin(n):
    for lo, hi in BINS:
        if lo <= n <= hi:
            return f"{lo}+" if hi == 10**9 else f"{lo}-{hi}"


def is_iff(g):
    return g[0] == "and" and g[1][0] == "imp" and g[2][0] == "imp" and g[1][1] == g[2][2] and g[1][2] == g[2][1]


def families(rec, goal):
    """prove.py's rule, copied: plan.md section 2 families in table order."""
    f = rec["proof_features"]
    rs = set(f["rule_set"]) if f else set()
    intu = not rec["classical_only"]
    derived = bool(rec["requires_derived_ore"])
    checks = [
        ("direct", f is not None and f["n_boxes"] == 0),
        ("conditional", "IMPI" in rs and not rs & {"ORE", "NEGI", "DN"} and intu),
        ("case-split", "ORE" in rs and not derived),
        ("case-split-derived", derived),
        ("negation", "NEGI" in rs and "ORE" not in rs and intu),
        ("classical", not intu),
        ("refutation", goal == ndprove.BOT or "BOTE" in rs),
        ("biconditional", is_iff(goal)),
        ("nested", f is not None and f["max_box_depth"] >= 3),
    ]
    tags = [name for name, ok in checks if ok]
    return (tags[0] if tags else None), tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--found", nargs="+", required=True, help="ndprove output files")
    ap.add_argument("--isabelle-lines", required=True, help="json name -> corrected source line")
    ap.add_argument("--inp", default=os.path.join(B4, "proved.jsonl"))
    ap.add_argument("--out", default=os.path.join(B4, "proved_v2.jsonl"))
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.inp)]
    fixes = json.load(open(args.isabelle_lines))
    found = collections.defaultdict(list)
    for fn in args.found:
        for l in open(fn):
            o = json.loads(l)
            if o.get("proof") and o.get("lean_ok") and o["n_lines"] <= ndprove.MAX_LINES:
                found[o["name"]].append((o["n_lines"], o["proof"], os.path.basename(fn)))
    version = subprocess.run([lean.lean_check.find_lean(), "--version"], capture_output=True, text=True).stdout.strip()
    out, dropped, new_refs, still = [], [], [], []
    for r in rows:
        r = dict(r)
        if r["number"] in DROP:
            r["exclude_reason"] = DROP[r["number"]]
            dropped.append(r)
            continue
        if r["src"] == "isabelle":
            line = fixes[r["name"]]
            r["where"] = r["where"].rsplit(":", 1)[0] + f":{line}"
            r["encoding_notes"] = r["encoding_notes"] + ["source line corrected 2026-10-17 (the scraper counted lines after stripping comments)"]
        if r["src"] not in ("isabelle", "metamath"):
            r["source_check"] = "2026-10-17: the statement at the cited location in the pinned source matches `original`, and `prompt` encodes it"
        prem, goal = ndprove.parse_prompt(r["prompt"])
        if not r.get("reference_proof") and found.get(r["name"]):
            n, proof, src = min(found[r["name"]])
            r["reference_proof"], r["reference_lines"], r["min_lines"] = proof, n, n
            r["min_lines_method"] = f"ndprove 2026-10-17 ({src}): shortest Lean-accepted proof found, an upper bound (minlen bound 40, 300/1,800 s found none)"
            r["strict_verify"] = None
            r["requires_derived_ore"] = None
            r["derived_ore_test"] = None
            r["proof_features"] = ndprove.features(proof)
            r["length_bin"] = length_bin(n)
            r["family"], r["tags"] = families(r, goal)
            new_refs.append(r["name"])
        elif not r.get("reference_proof"):
            still.append(r["name"])
        out.append(r)
    pairs = [(r["prompt"], r["reference_proof"]) for r in out if r.get("reference_proof")]
    ok = lean.check(pairs)
    it = iter(ok)
    for r in out:
        if r.get("reference_proof"):
            r["lean_check"] = {"ok": next(it), "version": version, "date": "2026-10-17"}
    bad = [r["name"] for r in out if r.get("reference_proof") and not r["lean_check"]["ok"]]
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(B4, "excluded_v2_additions.jsonl"), "w") as f:
        for r in dropped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    have = [r for r in out if r.get("reference_proof")]
    summary = {
        "rows": len(out), "dropped": [r["number"] for r in dropped], "with_proof": len(have),
        "new_references": len(new_refs), "still_unproved": still, "lean_rejected": bad, "lean": version,
        "length_bin": dict(collections.Counter(r["length_bin"] for r in have)),
        "family": dict(collections.Counter(r["family"] for r in have)),
        "classical_only_with_proof": sum(r["classical_only"] for r in have),
        "ref_lines_ge21": sum(r["reference_lines"] >= 21 for r in have),
        "new_ref_lines": sorted(r["reference_lines"] for r in out if r["name"] in new_refs),
    }
    json.dump(summary, open(os.path.join(B4, "proved_v2_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
