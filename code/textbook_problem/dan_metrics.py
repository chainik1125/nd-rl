"""Post-process Dan's `state_eval.py` rows (eval_dan_best_state, eval_dan_r16) into the plan's metrics.
Lean alone decides (CLAUDE.md, 2026-10-13): every accepted proof is re-rendered through the pinned
lean_tools and re-checked by Lean; the retired nd_verify is not imported.

    cd code && uv run python textbook_problem/dan_metrics.py --exp ../experiments/textbook-problem/eval_dan_r16 \
        --pairs rc_s0_r16=tj_s0_r8,rc_s1_r16=tj_s1_r8,rc_s2_r16=tj_s2_r8

Two run layouts:
  - eval_dan_best_state: run_best12_r8/s<seed>/<set>.jsonl, textbook72 rows in docs/textbook-problem/textbook72/dan_eval/s<seed>/
  - eval_dan_r16:        run_<tag>/<set>.jsonl,              textbook72 rows in docs/textbook-problem/textbook72/dan_eval_r16/run_<tag>/

Per run × set (metrics.jsonl, one line each; `--out` names the file): avg solve rate = mean over
problems of n_ok / n_tried as Dan's in-loop Lean counted it, with a 95 % interval over problems;
any-of-k; never solved; `pinned_reject` = distinct accepted proofs that the pinned renderer + Lean
reject (and the rows they belong to), the caveat on the in-loop count; for accepted proofs the mean
written lines and mean term size (Dan's proof-term size, lean.term_size) beside the reference's, as
the plan asks (report term size beside line counts, never instead). The textbook 72 are reported in
aggregate only, and their reference proofs are not read.

`--pairs a=b` compares run a (trained) against run b (its base) on the scraped sets: problems b
solved 0 of k and a solved at least half of k (the emergence count of the reporting rules), the
converse (lost), and the same split by classical_only; written to emergence.json.
"""

import argparse
import collections
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lean  # noqa: E402  (Lean 4 through the pinned lean_seq + lean_check)

DATA = os.path.join(HERE, "../../data/textbook_problem")
T72 = os.path.join(HERE, "../../docs/textbook-problem/textbook72")
SETS = ["v0", "v1", "hand14", "batch3", "lean_v2", "derived_plain", "textbook72"]
SCRAPED = ["v0", "v1", "hand14", "batch3", "lean_v2"]
PLAIN = ["curry", "conjoined", "negated_conjunction", "forward_control", "wrappers", "near_miss", "permutation",
         "distractor_scaling", "substitution", "demorgan", "line_budget", "no_dn", "force_ore"]


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


# ------------------------------------------------------------------ reference proofs (non-sealed sets only)
def load_refs():
    """name -> record with reference_proof (and classical_only where the file has it)."""
    refs = {}
    for fn in ["candidate_v0/problems.jsonl", "candidate_v1/problems.jsonl", "candidates_v3/batch3_proved.jsonl",
               "release_2026-09-30_v2/lean.jsonl", "release_2026-09-30_v2/lean_unsolved.jsonl", "candidates_v3/hand_proofs.jsonl"]:
        for r in jl(os.path.join(DATA, fn)) or []:
            refs[r["name"]] = r
    for nu in PLAIN:
        for r in jl(os.path.join(DATA, "candidates_derived", f"{nu}.jsonl")) or []:
            refs[r["name"]] = r
    return refs


# ------------------------------------------------------------------ proofs
def parse_lines(proof):
    """ND proof body -> [(rule, depth)] or None if a chunk is not 'N<i> |* <formula> : RULE refs'."""
    out = []
    for chunk in proof.split(" ; "):
        chunk = chunk.strip()
        if chunk.endswith(" QED"):
            chunk = chunk[:-4].strip()
        if not chunk or chunk == "QED":
            continue
        toks = chunk.split()
        if not toks or not toks[0].startswith("N") or ":" not in toks:
            return None
        depth = 0
        i = 1
        while i < len(toks) and toks[i] == "|":
            depth += 1
            i += 1
        j = len(toks) - 1 - toks[::-1].index(":")
        out.append((toks[j + 1] if j + 1 < len(toks) else "", depth))
    return out or None


def structural_ok(proof, spec):
    """The derived set's constrained nuances (line_budget, no_dn, force_ore); same as derive.structural_ok."""
    lines = parse_lines(proof) or []
    if spec["type"] == "max_lines":
        return len(lines) <= spec["n"]
    if spec["type"] == "forbid_rule":
        return all(rule != spec["rule"] for rule, _ in lines)
    if spec["type"] == "require_rule":
        return any(rule == spec["rule"] for rule, _ in lines)
    raise ValueError(spec)


def term_size_or_none(proof):
    try:
        return lean.term_size(proof)
    except Exception:  # not in the strict grammar, or more than 64 names
        return None


# ------------------------------------------------------------------ metrics
def ci95(xs):
    return 1.96 * statistics.pstdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def summarize(rows, meta, refs, k, lean_ok, sealed):
    """lean_ok: (prompt, proof) -> bool, the pinned re-judge of every accepted proof."""
    rates, by = [], collections.defaultdict(list)
    rej_proofs = rej_rows = struct_fail = 0
    acc_lines, acc_terms, ref_lines, ref_terms, exc_lines, exc_terms = [], [], [], [], [], []
    for r in rows:
        m = meta.get(r["name"], {})
        bad = [p for p in r["proofs"] if not lean_ok[(r["prompt"], p)]]
        rej_proofs += len(bad)
        rej_rows += bool(bad)
        rate = r["n_ok"] / max(1, r["n_tried"])
        if m.get("check") and r["proofs"]:
            if not any(structural_ok(p, m["check"]) for p in r["proofs"]):
                struct_fail += 1
                rate = 0.0
        rates.append(rate)
        if m.get("nuance"):
            by[m["nuance"]].append(rate)
        # length of accepted proofs, in lines and in term size, against the reference (never for the sealed 72)
        ref = refs.get(r["name"]) if not sealed else None
        rl = r.get("n_lines")
        rt = term_size_or_none(ref["reference_proof"]) if ref and ref.get("reference_proof") else None
        for p in r["proofs"]:
            pl = parse_lines(p)
            wl = len(pl) if pl else None
            wt = term_size_or_none(p)
            acc_lines.append(wl)
            acc_terms.append(wt)
            if wl is not None and rl:
                exc_lines.append(wl - rl)
            if wt is not None and rt is not None:
                exc_terms.append(wt - rt)
        if r["proofs"]:
            ref_lines.append(rl)
            ref_terms.append(rt)
    n = len(rates)
    solved = sum(1 for x in rates if x > 0)
    out = dict(n=n, k=k, avg_solve_rate=round(sum(rates) / n, 4) if n else 0.0, ci95=round(ci95(rates), 4),
               any_of_k=solved, any_of_k_rate=round(solved / n, 4) if n else 0.0, never_solved=n - solved,
               pinned_reject_proofs=rej_proofs, pinned_reject_rows=rej_rows, struct_fail_rows=struct_fail,
               accepted_proofs=len(acc_lines),
               accepted_mean_lines=mean(acc_lines), accepted_mean_term_size=mean(acc_terms),
               ref_mean_lines_solved=mean(ref_lines), ref_mean_term_size_solved=mean(ref_terms),
               excess_lines_mean=mean(exc_lines), excess_term_size_mean=mean(exc_terms),
               excess_term_size_n=len(exc_terms))
    if by:
        out["by_nuance"] = {nu: dict(n=len(v), avg_solve_rate=round(sum(v) / len(v), 4), any_of_k=sum(1 for x in v if x > 0))
                            for nu, v in sorted(by.items())}
    return out


def runs_of(exp):
    """-> [(label, row dir, textbook72 row dir)] for either layout."""
    old = os.path.join(exp, "run_best12_r8")
    if os.path.isdir(old):
        return [(f"best12_r8_s{s}", os.path.join(old, f"s{s}"), os.path.join(T72, "dan_eval", f"s{s}")) for s in range(3)
                if os.path.exists(os.path.join(old, f"s{s}", "v0.jsonl"))]
    out = []
    for d in sorted(os.listdir(exp)):
        if d.startswith("run_") and os.path.exists(os.path.join(exp, d, "v0.jsonl")):
            out.append((d[4:], os.path.join(exp, d), os.path.join(T72, "dan_eval_r16", d)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="experiment folder")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--out", default="metrics.jsonl", help="file name inside --exp")
    ap.add_argument("--pairs", default="", help="trained=base run labels, comma separated")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sets", default="", help="comma-separated subset of set names (default: all of SETS)")
    ap.add_argument("--inputs", default="", help="directory of <set>.jsonl inputs (default: ../eval_dan_best_state/inputs)")
    ap.add_argument("--refs", default="", help="extra reference-proof jsonl files, comma separated (name, reference_proof, classical_only)")
    a = ap.parse_args()
    sets = a.sets.split(",") if a.sets else SETS
    inputs_dir = a.inputs or os.path.join(a.exp, "..", "eval_dan_best_state", "inputs")
    meta = {}
    for s in sets:
        for r in jl(os.path.join(inputs_dir, f"{s}.jsonl")) or []:
            meta[r["name"]] = r
    refs = load_refs()
    for fn in [x for x in a.refs.split(",") if x]:
        for r in jl(fn) or []:
            refs[r["name"]] = r
    runs = runs_of(a.exp)
    # Lean re-judge of every distinct accepted proof, once per (prompt, proof)
    pairs = set()
    loaded = {}
    for label, d, t72 in runs:
        for s in sets:
            rows = jl(os.path.join(t72 if s == "textbook72" else d, f"{s}.jsonl"))
            if rows is None:
                continue
            loaded[(label, s)] = rows
            for r in rows:
                for p in r["proofs"]:
                    pairs.add((r["prompt"], p))
    pairs = sorted(pairs)
    print(f"{len(runs)} runs, {len(loaded)} run×set files, {len(pairs)} distinct accepted (prompt, proof) pairs to re-judge", file=sys.stderr)
    lean_ok = {}
    render_fail = 0
    renderable = []
    for pp in pairs:
        try:
            lean.lean_theorem(*pp)
            renderable.append(pp)
        except Exception:
            render_fail += 1
            lean_ok[pp] = False
    if renderable:
        for pp, ok in zip(renderable, lean.check(renderable, workers=a.workers)):
            lean_ok[pp] = ok
    print(f"pinned Lean re-judge: {sum(lean_ok.values())} accepted of {len(pairs)} ({render_fail} not renderable)", file=sys.stderr)
    out = []
    for label, d, t72 in runs:
        for s in sets:
            rows = loaded.get((label, s))
            if rows is None:
                continue
            summ = summarize(rows, meta, refs, a.k, lean_ok, sealed=(s == "textbook72"))
            summ.update(run=label, set=s)
            out.append(summ)
    with open(os.path.join(a.exp, a.out), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"| run | set | n | avg solve rate | ±95% | any-of-{a.k} | never | pinned Lean rejects proofs (rows) | accepted: mean lines / term size | reference (solved): lines / term size | excess: lines / term size |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in out:
        print(f"| {r['run']} | {r['set']} | {r['n']} | {r['avg_solve_rate']:.3f} | {r['ci95']:.3f} | {r['any_of_k']} ({r['any_of_k_rate']:.0%}) | {r['never_solved']} | "
              f"{r['pinned_reject_proofs']} ({r['pinned_reject_rows']}) | {r['accepted_mean_lines']} / {r['accepted_mean_term_size']} | "
              f"{r['ref_mean_lines_solved']} / {r['ref_mean_term_size_solved']} | {r['excess_lines_mean']} / {r['excess_term_size_mean']} |")
    nus = [r for r in out if r["set"] == "derived_plain"]
    if nus:
        names = sorted(nus[0]["by_nuance"])
        print("\n| nuance | n | " + " | ".join(f"{r['run']} avg / any" for r in nus) + " |\n|---|---|" + "---|" * len(nus))
        for nu in names:
            print(f"| {nu} | {nus[0]['by_nuance'][nu]['n']} | " + " | ".join(f"{r['by_nuance'][nu]['avg_solve_rate']:.3f} / {r['by_nuance'][nu]['any_of_k']}" for r in nus) + " |")
    if a.pairs:
        emergence(a, loaded, refs)


def emergence(a, loaded, refs):
    """Trained vs base on the scraped sets: never solved by base and solved at least half the time by trained."""
    res = {}
    half = a.k / 2
    for pair in a.pairs.split(","):
        tr, ba = pair.split("=")
        rate = {}
        for s in SCRAPED:
            for who, label in (("tr", tr), ("ba", ba)):
                for r in loaded.get((label, s)) or []:
                    rate.setdefault(r["name"], {})[who] = r["n_ok"]
        names = [n for n, v in rate.items() if "tr" in v and "ba" in v]
        em = [n for n in names if rate[n]["ba"] == 0 and rate[n]["tr"] >= half]
        lost = [n for n in names if rate[n]["tr"] == 0 and rate[n]["ba"] >= half]
        newly = [n for n in names if rate[n]["ba"] == 0 and rate[n]["tr"] > 0]
        gone = [n for n in names if rate[n]["tr"] == 0 and rate[n]["ba"] > 0]
        cls = {n: refs.get(n, {}).get("classical_only") for n in names}
        res[pair] = dict(
            problems=len(names),
            mean_rate_trained=round(sum(rate[n]["tr"] for n in names) / a.k / len(names), 4),
            mean_rate_base=round(sum(rate[n]["ba"] for n in names) / a.k / len(names), 4),
            any_trained=sum(1 for n in names if rate[n]["tr"] > 0), any_base=sum(1 for n in names if rate[n]["ba"] > 0),
            emergence=len(em), emergence_classical_only=sum(1 for n in em if cls[n]), emergence_names=em,
            lost=len(lost), lost_names=lost,
            newly_solved_any=len(newly), newly_solved_any_classical_only=sum(1 for n in newly if cls[n]),
            no_longer_solved_any=len(gone),
            classical_only_problems=sum(1 for n in names if cls[n]),
            mean_rate_trained_classical=round(sum(rate[n]["tr"] for n in names if cls[n]) / a.k / max(1, sum(1 for n in names if cls[n])), 4),
            mean_rate_base_classical=round(sum(rate[n]["ba"] for n in names if cls[n]) / a.k / max(1, sum(1 for n in names if cls[n])), 4),
        )
    with open(os.path.join(a.exp, "emergence.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"\n| pair (trained = base) | problems | mean rate trained / base | any-of-{a.k} trained / base | emergence (0 → ≥ {int(half)} of {a.k}) [classical-only] | lost | newly solved at all [classical] | no longer solved |")
    print("|---|---|---|---|---|---|---|---|")
    for p, r in res.items():
        print(f"| {p} | {r['problems']} | {r['mean_rate_trained']:.3f} / {r['mean_rate_base']:.3f} | {r['any_trained']} / {r['any_base']} | "
              f"{r['emergence']} [{r['emergence_classical_only']}] | {r['lost']} | {r['newly_solved_any']} [{r['newly_solved_any_classical_only']}] | {r['no_longer_solved_any']} |")


if __name__ == "__main__":
    main()
