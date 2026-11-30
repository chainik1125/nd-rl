"""Tabulate a chain-recovery session's panel readouts from the pulled bucket folders.

Reads ~/.cache/nd-rl/chain-recovery/<session>/s<seed>[-replay]/panel_<arm>_s<seed>_r<r>.summary.json
and metrics.jsonl, and prints per arm and round: pooled strategy rate, solve rate and pass@k for
each seed, the seed mean, and the holdout arm's exposure counts (chain rows in each round's
training mix). Also checks every replay-pod `round_r.assumed.json` against the holdout round's
`mix_rl_records`. Descriptive only; results.md needs the reviewer recount.
"""

import argparse
import json
import statistics
from pathlib import Path

ARMS = ("full", "holdout", "replay")


def load(session_dir, seeds):
    rows = {}
    exposure = {}
    for seed in seeds:
        for folder in (session_dir / f"s{seed}", session_dir / f"s{seed}-replay"):
            if not folder.exists():
                continue
            for path in folder.glob("panel_*.summary.json"):
                arm, _, r = path.stem.replace("panel_", "").replace(".summary", "").split("_")
                pooled = json.loads(path.read_text())["rates"]["pooled"]
                rows[(arm, int(r[1:]), seed)] = pooled
            metrics = folder / "metrics.jsonl"
            if metrics.exists():
                for line in metrics.read_text().splitlines():
                    m = json.loads(line)
                    if m["arm"] == "holdout" and m["round"] > 0:
                        exposure[(m["round"], seed)] = m["exposure"]
    return rows, exposure


def table(rows, seeds, field):
    rounds = sorted({r for _, r, _ in rows})
    print(f"\n{field} (pooled over the panel; k = 128), seeds {seeds} then mean")
    header = "arm      round  " + "  ".join(f"s{s}    " for s in seeds) + "  mean"
    print(header)
    for arm in ARMS:
        for r in rounds:
            values = [rows.get((arm, r, s), {}).get(field) for s in seeds]
            if all(v is None for v in values):
                continue
            cells = "  ".join("  -  " if v is None else f"{v:.3f}" for v in values)
            have = [v for v in values if v is not None]
            mean = f"{statistics.mean(have):.3f}" if have else "  -  "
            note = "" if len(have) == len(seeds) else f"  ({len(have)} of {len(seeds)} seeds)"
            print(f"{arm:<8} r{r:<5} {cells}  {mean}{note}")


def exposure_table(exposure, seeds):
    print("\nholdout arm: training rows with a written Apply -> Apply chain per round")
    print("(the model's own accepted proofs; the replay contributes none)")
    for r in sorted({r for r, _ in exposure}):
        cells = []
        for s in seeds:
            e = exposure.get((r, s))
            n = None if e is None else e.get("training_rows_with_written_chain", 0)
            cells.append("   -  " if n is None else f"{n:>6}")
        print(f"r{r}: " + "  ".join(f"s{s} {c}" for s, c in zip(seeds, cells, strict=True)))


def check_assumptions(session_dir, seeds):
    print("\nreplay-pod assumptions (round assumed trained) vs the holdout round's mix_rl_records")
    for seed in seeds:
        ladder = f"ladder/cr_T1_holdout_s{seed}"
        markers = sorted((session_dir / f"s{seed}-replay" / ladder).glob("round_*.assumed.json"))
        for marker in markers:
            r = marker.stem.split("_")[1].split(".")[0]
            actual = session_dir / f"s{seed}" / ladder / f"round_{r}.json"
            if actual.exists():
                mix = json.loads(actual.read_text())["mix_rl_records"]
                verdict = "confirmed" if mix > 0 else "WRONG: holdout round did not train"
                print(f"s{seed} round {r}: {verdict} (mix_rl_records {mix})")
            else:
                print(f"s{seed} round {r}: holdout round not finished yet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/nd-rl/chain-recovery")
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    session_dir = args.cache / args.session
    rows, exposure = load(session_dir, seeds)
    for field in ("strategy_rate", "solve_rate", "pass_at_k"):
        table(rows, seeds, field)
    exposure_table(exposure, seeds)
    check_assumptions(session_dir, seeds)
