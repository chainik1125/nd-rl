"""Score a saved panel readout, or compare paired checkpoint trajectories."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from score import ROLE, score

STRATA = ("argument only", "function only")


def readout(panel, rollout, k=32):
    rows = [json.loads(line) for line in panel.read_text().splitlines()]
    prompts = {row["name"]: row for row in rows}
    if len(prompts) != len(rows) or {r["stratum"] for r in rows} != set(STRATA):
        raise ValueError("expected unique panel names in both reference strata")
    lean = json.loads(Path(f"{rollout}.lean.json").read_text())
    if "src_sha256" in lean:
        with rollout.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != lean["src_sha256"]:
                raise ValueError("Lean sidecar belongs to different attempts")
    verdicts = dict(lean["verdicts"])
    seen = defaultdict(set)
    outcomes = defaultdict(Counter)
    composition_uses = defaultdict(Counter)
    n = 0
    with rollout.open() as stream:
        for i, line in enumerate(stream):
            rec = json.loads(line)
            name, attempt = rec["name"], rec["k"]
            if rec["set"] != "panel" or name not in prompts or not 0 <= attempt < k:
                raise ValueError(f"unexpected panel attempt at row {i}")
            if attempt in seen[name]:
                raise ValueError(f"duplicate attempt {(name, attempt)}")
            seen[name].add(attempt)
            v = verdicts.pop(str(i), None)
            judged = rec["end"] == "done" and bool(rec.get("text"))
            if judged != (v is not None) or v not in {None, "accepted", "rejected", "parsefail"}:
                raise ValueError(f"missing or inconsistent Lean verdict at row {i}")
            role = "failed"
            if v == "accepted":
                result = score(
                    prompts[name]["prompt"],
                    [s["act"] for s in rec["steps"]],
                    True,
                    base=rec["base"],
                    assign=True,
                )
                if result.get("nd") != rec["nd"] or result["replay"] != "ok":
                    raise ValueError(f"Lean-accepted proof failed replay at row {i}")
                role = result["role"]
                composition_uses[name].update(result["composition_types"])
            outcomes[name][role] += 1
            n += 1
    if (
        n != k * len(prompts)
        or n != lean["n_attempts"]
        or verdicts
        or len(lean["verdicts"]) != lean["n_finished"]
    ):
        raise ValueError("incomplete panel or inconsistent verdict file")
    problems = {}
    groups = defaultdict(list)
    for name, row in prompts.items():
        counts = outcomes[name]
        accepted = k - counts["failed"]
        successes = accepted - counts["neither"]
        problems[name] = {
            "stratum": row["stratum"],
            "roles": dict(counts),
            "composition_uses": dict(composition_uses[name]),
            "strategy_rate": successes / k,
            "solve_rate": accepted / k,
            "pass_at_k": int(accepted > 0),
        }
        groups[row["stratum"]].append(problems[name])
        groups["pooled"].append(problems[name])
    rates = {}
    for group, items in groups.items():
        rates[group] = {
            key: sum(p[key] for p in items) / len(items)
            for key in ("strategy_rate", "solve_rate", "pass_at_k")
        }
        uses = Counter()
        for p in items:
            uses.update(p["composition_uses"])
        rates[group]["composition_rates"] = {t: v / (len(items) * k) for t, v in uses.items()}
        rates[group]["roles"] = {
            role: sum(p["roles"].get(role, 0) for p in items) for role in (*ROLE.values(), "failed")
        }
    return {
        "panel_sha256": hashlib.sha256(panel.read_bytes()).hexdigest(),
        "k": k,
        "lean": lean["lean"],
        "rates": rates,
        "problems": problems,
    }


def compare(paths, draws, bootstrap_seed):
    reports = {}
    for path in paths:
        r = json.loads(path.read_text())
        key = r["arm"], r["round"]
        if key in reports:
            raise ValueError(f"duplicate checkpoint {key}")
        reports[key] = r
    base = reports["full", 0]
    names = sorted(base["problems"])
    strata = np.array([base["problems"][n]["stratum"] for n in names])
    rng = np.random.default_rng(bootstrap_seed)
    samples = np.concatenate(
        [
            rng.choice(indices, size=(draws, len(indices)), replace=True)
            for role in STRATA
            if len(indices := np.flatnonzero(strata == role))
        ],
        axis=1,
    )
    series, sampled = {}, {}
    for key, r in sorted(reports.items()):
        if (
            any(r[f] != base[f] for f in ("panel_sha256", "seed", "k"))
            or sorted(r["problems"]) != names
        ):
            raise ValueError("all checkpoints must share the seed, panel and k")
        values = np.array([r["problems"][name]["strategy_rate"] for name in names])
        series[key] = values.mean()
        sampled[key] = values[samples].mean(axis=1)

    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    rounds = sorted(i for arm, i in reports if arm == "holdout")
    if (
        rounds != list(range(len(rounds)))
        or not rounds
        or set(rounds) != {i for arm, i in reports if arm == "full"}
    ):
        raise ValueError("expected paired full/holdout reports from zero through the last round")
    gaps = {}
    crossings = np.full(draws, -1)
    crossed = []
    replay_gaps = {}
    for i in rounds:
        full, hold = ("full", i), ("holdout", i)
        diff = sampled[full] - sampled[hold]
        gaps[i] = {
            "full": series[full],
            "holdout": series[hold],
            "gap": series[full] - series[hold],
            "gap_ci95": interval(diff),
            "full_ci95": interval(sampled[full]),
            "holdout_ci95": interval(sampled[hold]),
        }
        if ("replay", i) in reports:
            replay = ("replay", i)
            replay_gaps[i] = {
                "replay": series[replay],
                "holdout_minus_replay": series[hold] - series[replay],
                "ci95": interval(sampled[hold] - sampled[replay]),
            }
        if series["full", 0] > 0 and series[hold] >= 0.8 * series["full", 0]:
            crossed.append(i)
        hits = (sampled["full", 0] > 0) & (sampled[hold] >= 0.8 * sampled["full", 0])
        crossings[(crossings < 0) & hits] = i
    first = crossed[0] if crossed else None
    return {
        "seed": base["seed"],
        "k": base["k"],
        "paired_rounds": gaps,
        "holdout_vs_replay": replay_gaps,
        "baseline_below_10_percent": bool(series["full", 0] < 0.10),
        "first_crossing": first,
        "training_rollouts_at_crossing": reports["holdout", first]["training_rollouts"]
        if crossed
        else None,
        "last_observed_rollouts": reports["holdout", rounds[-1]]["training_rollouts"],
        "later_rounds_above_threshold": crossed[1:],
        "bootstrap_first_crossing_counts": dict(
            Counter(str(i) if i >= 0 else "no crossing" for i in crossings)
        ),
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_draws": draws,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    run = commands.add_parser("score")
    for key in ("panel", "rollout", "checkpoint"):
        run.add_argument("--" + key, type=Path, required=True)
    run.add_argument("--arm", choices=("full", "holdout", "replay"), required=True)
    for key in ("seed", "round", "training-rollouts", "updates"):
        run.add_argument("--" + key, type=int, required=True)
    run.add_argument("--k", type=int, default=32)
    cmp = commands.add_parser("compare")
    cmp.add_argument("reports", type=Path, nargs="+")
    cmp.add_argument("--draws", type=int, default=2000)
    cmp.add_argument("--bootstrap-seed", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "score":
        result = readout(args.panel, args.rollout, args.k)
        with args.checkpoint.open("rb") as checkpoint:
            digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        result.update(
            arm=args.arm,
            seed=args.seed,
            round=args.round,
            training_rollouts=args.training_rollouts,
            updates=args.updates,
            checkpoint=str(args.checkpoint),
            checkpoint_sha256=digest,
        )
    else:
        result = compare(args.reports, args.draws, args.bootstrap_seed)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
