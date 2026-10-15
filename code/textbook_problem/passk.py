"""pass@k curves from Dan's state_eval rows (n_ok of n_tried per problem), with the unbiased estimator
pass@k = 1 - C(n - c, k) / C(n, k) (Chen et al. 2021), averaged over problems, for every k <= n.

    cd code && uv run python textbook_problem/passk.py --run ../experiments/textbook-problem/eval_dan_r16/run_rc_s0_r16 \
        --t72 ../docs/textbook-problem/textbook72/dan_eval_r16/run_rc_s0_r16 --ks 1,4,8,16,32,64,128,256

Prints one table (set x k) and writes <run>/passk.json. The 72 are aggregate only. A k larger than
the run's n_tried is skipped for that set.
"""

import argparse
import json
import math
import os

SETS = ["v0", "v1", "hand14", "batch3", "lean_v2", "derived_plain", "textbook72"]


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--t72", default=None, help="folder with the textbook72 rows (default: skip)")
    ap.add_argument("--ks", default="1,4,8,16,32,64,128,256")
    a = ap.parse_args()
    ks = [int(k) for k in a.ks.split(",")]
    out = {}
    print("| set | n | n_tried | " + " | ".join(f"pass@{k}" for k in ks) + " |")
    print("|---|---|---|" + "---|" * len(ks))
    for s in SETS:
        p = os.path.join(a.t72 if s == "textbook72" else a.run, f"{s}.jsonl")
        if s == "textbook72" and not a.t72 or not os.path.exists(p):
            continue
        rows = [json.loads(l) for l in open(p)]
        n_tried = min(r["n_tried"] for r in rows)
        res = {}
        for k in ks:
            if k > n_tried:
                continue
            vals = [pass_at_k(r["n_tried"], r["n_ok"], k) for r in rows]
            res[k] = dict(mean=round(sum(vals) / len(vals), 4), solved_expected=round(sum(vals), 1))
        out[s] = dict(n=len(rows), n_tried=n_tried, pass_at_k=res)
        print(f"| {s} | {len(rows)} | {n_tried} | " + " | ".join(f"{res[k]['mean']:.3f}" if k in res else "–" for k in ks) + " |")
    with open(os.path.join(a.run, "passk.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
