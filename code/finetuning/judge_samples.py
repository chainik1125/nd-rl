"""Judge sampled proofs with Lean 4 (CLAUDE.md scoring rule) and compute solve rates (finetuning / elicit_frontier).

    cd code && uv run python finetuning/judge_samples.py --points ../experiments/finetuning/elicit_frontier/runs/points \
        --out ../experiments/finetuning/elicit_frontier/runs/solve_rates.json

Each points/<point>/samples.jsonl row is {name, prompt, samples: [ND proof or 'LEANPARSE ...']}. Every (prompt, proof) pair is
judged once by Lean through the pinned lean_tools (lean.check), the pinned nd_verify recorded as a second opinion. Per
point: avg_solve = mean over theorems of (accepted samples / k) (the headline, CLAUDE.md), pass_at_k = share of theorems
with at least one accepted sample, n theorems, k, lean version. Per theorem verdict counts stay in the per-point JSON
(these are our own never-solved streams, not a sealed set).
"""
import argparse, glob, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../textbook_problem"), os.path.join(HERE, "../ws3")]
import ndpath  # noqa: E402,F401
import lean  # noqa: E402
from strict_verify import safe_verify  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    assert not lean.verify_manifest(), "lean_tools differs from its MANIFEST.json"
    ver = subprocess.run([lean.lean_check.find_lean(), "--version"], capture_output=True, text=True).stdout.strip()
    t0 = time.time()
    res = {"lean_version": ver, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "points": {}}
    for d in sorted(glob.glob(f"{a.points}/*")):
        fn = f"{d}/samples.jsonl"
        if not os.path.exists(fn):
            continue
        rows = [json.loads(l) for l in open(fn) if l.strip()]
        pairs = sorted({(r["prompt"], s) for r in rows for s in r["samples"] if not s.startswith("LEANPARSE")})
        ok = dict(zip(pairs, lean.check(pairs, workers=a.workers))) if pairs else {}
        nd = {p: safe_verify(*p)[0] for p in pairs}
        per = []
        for r in rows:
            k = len(r["samples"])
            acc = sum(1 for s in r["samples"] if ok.get((r["prompt"], s), False))
            per.append(dict(name=r["name"], k=k, accepted=acc))
        k = per[0]["k"] if per else 0
        summ = dict(n=len(per), k=k, avg_solve=sum(p["accepted"] / p["k"] for p in per) / max(1, len(per)),
                    pass_at_k=sum(1 for p in per if p["accepted"]) / max(1, len(per)),
                    completed=sum(1 for r in rows for s in r["samples"] if not s.startswith("LEANPARSE")),
                    nd_lean_disagree=sum(1 for p in pairs if ok[p] != nd[p]), per_theorem=per)
        res["points"][os.path.basename(d)] = summ
        json.dump(summ | {"lean_version": ver}, open(f"{d}/solve.json", "w"), indent=1)
        print(os.path.basename(d), {k_: summ[k_] for k_ in ("n", "k", "avg_solve", "pass_at_k", "nd_lean_disagree")}, f"{time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("DONE", len(res["points"]), "points", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
