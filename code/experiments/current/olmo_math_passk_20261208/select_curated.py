"""Choose the problems RL improves most, in two fixed steps (primary `final` grade throughout).

--step candidates: from stage A (4 draws per problem from the pre-RL model and 4 from the final
  model), the 60 problems with the largest (final successes - pre-RL successes), requiring a
  difference of at least 2 of 4. Ties: the lower share of the pre-RL model's draws truncated
  (cut at the token cap, or stopped without a stated answer) first, then a seeded random order
  (seed 20261208). Writes candidates.pids,
  candidates.csv and candidates.json.
--step curated: from stage A + stage B (8 more draws per model on the candidates, 12 in all), up
  to 12 candidates (Amendment 1; was 30) with (final rate - pre-RL rate) >= 0.40, largest first,
  same tie-breaks; if fewer than 8 qualify (was 15) the bar drops to 0.30 and the output says
  so. Writes curated.pids,
  curated.csv and curated.json. (Which curated problems get the pre-RL model's extra stage-D draws
  is decided later from fresh stage-C draws, not here.)

Every problem must have exactly the stated number of draws from both models (4 in stage A, 12 in
A + B); otherwise the step stops and lists them (or, with --allow-incomplete, leaves them out and
lists them). Rates are compared as exact fractions. Stage membership is checked on the job name
(`A[p<part>]_<checkpoint>` for --stage-a, `B...` for --stage-b): a file of another stage is
refused.

Usage:
  python select_curated.py --step candidates --stage-a A/*.jsonl [--out selection]
  python select_curated.py --step curated --stage-a A/*.jsonl --stage-b B/*.jsonl [--out selection]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import (  # noqa: E402
    FINAL,
    PRE,
    PROBLEMS,
    SEED,
    SELECTION,
    load_problems,
    merge,
    parse_labels,
    read_pids,
    tally,
)

N_CANDIDATES, MIN_DIFF, DRAWS_A = 60, 2, 4
# Amendment 1: up to 12 curated problems (was 30), fallback bar when fewer than 8 qualify (was 15)
N_CURATED, BAR, FALLBACK_BAR, MIN_CURATED, DRAWS_AB = 12, Fraction(2, 5), Fraction(3, 10), 8, 12


def tie_order(pids, seed: int = SEED) -> dict[str, int]:
    """A seeded random position per problem, independent of the input order."""
    order = sorted(pids)
    random.Random(seed).shuffle(order)
    return {p: i for i, p in enumerate(order)}


def table(tab: dict, pids, n_draws: int, *, pre: int = PRE, final: int = FINAL,
          allow_incomplete: bool = False) -> tuple[list[dict], list[str]]:  # fmt: skip
    """Per problem: successes, draws, truncated and cut shares of both models (exact)."""
    rows, bad = [], []
    for p in pids:
        a, z = tab.get((pre, p)), tab.get((final, p))
        if a is None or z is None or a.n != n_draws or z.n != n_draws:
            bad.append(f"{p} (pre {a.n if a else 0}, final {z.n if z else 0} draws)")
            continue
        rows.append({
            "pid": p, "pre_c": a.c(), "pre_n": a.n, "final_c": z.c(), "final_n": z.n,
            "diff": Fraction(z.c(), z.n) - Fraction(a.c(), a.n),
            "pre_trunc": Fraction(a.trunc(), a.n), "final_trunc": Fraction(z.trunc(), z.n),
            "pre_cut": Fraction(a.cut(), a.n), "final_cut": Fraction(z.cut(), z.n),
        })  # fmt: skip
    if bad and not allow_incomplete:
        raise SystemExit(f"{len(bad)} problems without exactly {n_draws} draws per model: "
                         + "; ".join(bad[:10]))  # fmt: skip
    return rows, bad


def rank(rows: list[dict], seed: int = SEED) -> list[dict]:
    tie = tie_order([r["pid"] for r in rows], seed)
    for r in rows:
        r["tiebreak"] = tie[r["pid"]]
    return sorted(rows, key=lambda r: (-r["diff"], r["pre_trunc"], r["tiebreak"]))


def select_candidates(tab: dict, pids, *, n: int = N_CANDIDATES, min_diff: int = MIN_DIFF,
                      draws: int = DRAWS_A, seed: int = SEED,
                      allow_incomplete: bool = False) -> dict:  # fmt: skip
    rows, bad = table(tab, pids, draws, allow_incomplete=allow_incomplete)
    eligible = [r for r in rows if r["diff"] >= Fraction(min_diff, draws)]
    chosen = rank(eligible, seed)[:n]
    return {"chosen": chosen, "eligible": len(eligible), "considered": len(rows),
            "incomplete": bad, "rule": f"final - pre-RL >= {min_diff} of {draws}"}  # fmt: skip


def select_curated(tab: dict, cand, *, n: int = N_CURATED, bar: Fraction = BAR,
                   fallback: Fraction = FALLBACK_BAR, min_count: int = MIN_CURATED,
                   draws: int = DRAWS_AB, seed: int = SEED,
                   allow_incomplete: bool = False) -> dict:  # fmt: skip
    rows, bad = table(tab, cand, draws, allow_incomplete=allow_incomplete)
    used, note = bar, ""
    eligible = [r for r in rows if r["diff"] >= bar]
    if len(eligible) < min_count:
        used = fallback
        eligible = [r for r in rows if r["diff"] >= fallback]
        note = (f"only {sum(r['diff'] >= bar for r in rows)} candidates reach {float(bar):.2f}; "
                f"bar lowered to {float(fallback):.2f}")  # fmt: skip
        if len(eligible) < min_count:
            note += f"; still fewer than {min_count} ({len(eligible)})"
    chosen = rank(eligible, seed)[:n]
    return {"chosen": chosen, "eligible": len(eligible), "considered": len(rows),
            "incomplete": bad, "bar": float(used), "note": note,
            "rule": f"final rate - pre-RL rate >= {float(used):.2f} of {draws} draws"}  # fmt: skip


def write(res: dict, name: str, problems: dict, out: Path, inputs: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.pids").write_text("".join(r["pid"] + "\n" for r in res["chosen"]))
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "pid", "source", "answer_type", "pre_successes", "pre_draws",
                    "final_successes", "final_draws", "difference", "pre_truncated_share",
                    "final_truncated_share", "pre_cut_share", "final_cut_share",
                    "tiebreak"])  # fmt: skip
        for i, r in enumerate(res["chosen"], 1):
            pr = problems[r["pid"]]
            w.writerow([i, r["pid"], pr["source"], pr["answer_type"], r["pre_c"], r["pre_n"],
                        r["final_c"], r["final_n"], f"{float(r['diff']):.4f}",
                        f"{float(r['pre_trunc']):.4f}", f"{float(r['final_trunc']):.4f}",
                        f"{float(r['pre_cut']):.4f}", f"{float(r['final_cut']):.4f}",
                        r["tiebreak"]])  # fmt: skip
    meta = {k: v for k, v in res.items() if k != "chosen"}
    meta.update(seed=SEED, n_chosen=len(res["chosen"]), inputs=inputs)
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1) + "\n")


def file_info(paths) -> list[dict]:
    return [{"file": str(p), "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
            for p in paths]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--step", required=True, choices=["candidates", "curated"])
    ap.add_argument("--stage-a", nargs="+", type=Path, required=True)
    ap.add_argument("--stage-b", nargs="*", type=Path, default=[])
    ap.add_argument("--problems", type=Path, default=PROBLEMS)
    ap.add_argument("--candidates", type=Path, default=None, help="default: OUT/candidates.pids")
    ap.add_argument("--out", type=Path, default=SELECTION)
    ap.add_argument("--label", action="append", default=[], help="model label NAME=STEP")
    ap.add_argument("--allow-incomplete", action="store_true")
    a = ap.parse_args(argv)
    labels = parse_labels(a.label)
    problems = load_problems(a.problems)
    if a.step == "candidates":
        tab = tally(a.stage_a, labels, "A")
        res = select_candidates(tab, list(problems), allow_incomplete=a.allow_incomplete)
        write(res, "candidates", problems, a.out, {"stage_a": file_info(a.stage_a)})
    else:
        if not a.stage_b:
            ap.error("--step curated needs --stage-b")
        cand = read_pids(a.candidates or a.out / "candidates.pids")
        tab_b = tally(a.stage_b, labels, "B")
        tab = merge(tally(a.stage_a, labels, "A"), tab_b)
        stray = sorted({p for (_, p) in tab_b} - set(cand))
        if stray:
            print(f"WARNING: stage B has draws on {len(stray)} non-candidates (ignored): "
                  f"{stray[:5]}")  # fmt: skip
        res = select_curated(tab, cand, allow_incomplete=a.allow_incomplete)
        write(res, "curated", problems, a.out,
              {"stage_a": file_info(a.stage_a), "stage_b": file_info(a.stage_b),
               "candidates": str(a.candidates or a.out / "candidates.pids")})  # fmt: skip
    name = a.step
    print(f"{name}: {len(res['chosen'])} chosen of {res['eligible']} eligible "
          f"({res['considered']} considered; rule: {res['rule']})")  # fmt: skip
    if res.get("note"):
        print("NOTE:", res["note"])
    if res["incomplete"]:
        print(f"left out ({len(res['incomplete'])}, incomplete draws):", res["incomplete"][:10])
    for i, r in enumerate(res["chosen"], 1):
        print(f"{i:3d} {r['pid']:22s} pre {r['pre_c']:2d}/{r['pre_n']:<2d} final "
              f"{r['final_c']:2d}/{r['final_n']:<2d} diff {float(r['diff']):+.2f} "
              f"pre truncated {float(r['pre_trunc']):.2f}")  # fmt: skip
    print("->", a.out / f"{name}.pids")
    return 0


if __name__ == "__main__":
    sys.exit(main())
