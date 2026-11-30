"""Tabulate a chain-recovery session's panel readouts from the pulled bucket folders.

Reads ~/.cache/nd-rl/chain-recovery/<session>/s<seed>[-replay]/panel_<arm>_s<seed>_r<r>.summary.json
and metrics.jsonl, and prints per arm and round: pooled strategy rate, solve rate and pass@k for
each seed, the seed mean, and the holdout arm's exposure counts (chain rows in each round's
training mix). Also checks every replay-pod `round_r.assumed.json` against the holdout round's
`mix_rl_records`. Options: `--strata` prints the two reference strata; `--merged` reruns
`panel_report.compare` over both folders of a seed (so the holdout-minus-replay comparison the
pods could not compute appears) and writes `recovery_merged.json` next to the holdout folder's
`recovery.json`; `--capability` counts problems the round-0 holdout never solved with the chain
and the round-8 checkpoints use it on at least half the attempts; `--figure PATH` draws the
trajectories. Descriptive only; results.md needs the reviewer recount.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ARMS = ("full", "holdout", "replay")
STRATA = ("argument only", "function only")
# Okabe-Ito hues, in a fixed order per arm and per seed; colour-blind safe, text stays in ink.
ARM_COLOR = {"full": "#0072B2", "holdout": "#D55E00", "replay": "#009E73"}
ARM_LABEL = {
    "full": "control (Dan's full K12)",
    "holdout": "holdout + RL",
    "replay": "holdout + replay only",
}
SEED_COLOR = ("#0072B2", "#D55E00", "#009E73")


def load(session_dir, seeds):
    rows, problems, exposure = {}, {}, {}
    for seed in seeds:
        for folder in (session_dir / f"s{seed}", session_dir / f"s{seed}-replay"):
            if not folder.exists():
                continue
            for path in folder.glob("panel_*.summary.json"):
                arm, _, r = path.stem.replace("panel_", "").replace(".summary", "").split("_")
                report = json.loads(path.read_text())
                rows[(arm, int(r[1:]), seed)] = report["rates"]
                problems[(arm, int(r[1:]), seed)] = report["problems"]
            metrics = folder / "metrics.jsonl"
            if metrics.exists():
                for line in metrics.read_text().splitlines():
                    m = json.loads(line)
                    if m["arm"] == "holdout" and m["round"] > 0:
                        exposure[(m["round"], seed)] = m["exposure"]
    return rows, problems, exposure


def table(rows, seeds, field, group="pooled"):
    rounds = sorted({r for _, r, _ in rows})
    print(f"\n{field}, {group} (k = 128), seeds {seeds} then mean")
    header = "arm      round  " + "  ".join(f"s{s}    " for s in seeds) + "  mean"
    print(header)
    for arm in ARMS:
        for r in rounds:
            values = [rows.get((arm, r, s), {}).get(group, {}).get(field) for s in seeds]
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


def merged(session_dir, seeds, draws):
    """Rerun the paired comparison over a seed's two folders; returns {seed: recovery dict}."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from panel_report import compare  # noqa: PLC0415

    out = {}
    print(f"\nmerged paired comparison ({draws} problem-bootstrap draws, seed 0)")
    for seed in seeds:
        paths = sorted((session_dir / f"s{seed}").glob("panel_*.summary.json"))
        paths += sorted((session_dir / f"s{seed}-replay").glob("panel_replay_*.summary.json"))
        if not paths:
            continue
        r = json.loads(json.dumps(compare(paths, draws, 0)))  # string keys, as on disk
        (session_dir / f"s{seed}" / "recovery_merged.json").write_text(json.dumps(r, indent=1))
        out[seed] = r
        full0 = r["paired_rounds"]["0"]["full"]
        replay_cross = [
            int(i) for i, v in r["holdout_vs_replay"].items() if v["replay"] >= 0.8 * full0
        ]
        print(
            f"seed {seed}: {len(paths)} readouts; holdout first crossing r{r['first_crossing']} at "
            f"{r['training_rollouts_at_crossing']} training rollouts; bootstrap first crossing "
            f"{r['bootstrap_first_crossing_counts']}; replay-only alone crosses at "
            f"{'r' + str(replay_cross[0]) if replay_cross else 'no round'}"
        )
        for i, g in r["paired_rounds"].items():
            hv = r["holdout_vs_replay"].get(i)
            line = (
                f"  r{i}: full {g['full']:.3f} holdout {g['holdout']:.3f} gap {g['gap']:+.3f} "
                f"[{g['gap_ci95'][0]:+.3f}, {g['gap_ci95'][1]:+.3f}]"
            )
            if hv:
                line += (
                    f"  replay {hv['replay']:.3f} holdout-replay {hv['holdout_minus_replay']:+.3f}"
                    f" [{hv['ci95'][0]:+.3f}, {hv['ci95'][1]:+.3f}]"
                )
            print(line)
    return out


def capability(problems, seeds):
    print("\nproblems the round-0 holdout never solved with the chain (strategy_rate 0 of 128)")
    print("and the round-8 checkpoint solves with the chain on at least half the attempts")
    for seed in seeds:
        base = problems.get(("holdout", 0, seed))
        if not base:
            continue
        never = {n for n, p in base.items() if p["strategy_rate"] == 0}
        cells = []
        for arm in ("holdout", "replay", "full"):
            final = problems.get((arm, 8, seed))
            if final:
                won = sum(final[n]["strategy_rate"] >= 0.5 for n in never)
                cells.append(f"{arm} r8 {won:>3}")
        unsolved = {n for n, p in base.items() if p["solve_rate"] == 0}
        print(
            f"s{seed}: never-chain at r0 {len(never):>3} of 256 -> "
            + ", ".join(cells)
            + f";  never solved at r0 {len(unsolved):>3}"
        )


def figure(rows, recovery, seeds, path):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    ink, muted, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for a in (ax, bx):
        a.grid(True, color=grid, linewidth=0.8)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(muted)
        a.tick_params(colors=muted, labelsize=8)
        a.set_xlabel("ladder round (post-update checkpoint)", color=ink, fontsize=9)
        a.set_xticks(range(9))
    rounds = range(9)
    for arm in ARMS:
        per_seed = []
        for s in seeds:
            ys = [rows.get((arm, r, s), {}).get("pooled", {}).get("strategy_rate") for r in rounds]
            per_seed.append(ys)
            xs = [r for r, y in zip(rounds, ys, strict=True) if y is not None]
            ax.plot(
                xs,
                [y for y in ys if y is not None],
                color=ARM_COLOR[arm],
                linewidth=0.8,
                alpha=0.45,
            )
        means = [
            statistics.mean(v) if (v := [p[r] for p in per_seed if p[r] is not None]) else None
            for r in rounds
        ]
        xs = [r for r, m in zip(rounds, means, strict=True) if m is not None]
        ms = [m for m in means if m is not None]
        ax.plot(xs, ms, color=ARM_COLOR[arm], linewidth=2, marker="o", markersize=4.5)
        ax.annotate(
            ARM_LABEL[arm],
            (xs[-1], ms[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            fontsize=8,
            color=ink,
            va="center",
        )
    thresholds = [
        0.8 * rows[("full", 0, s)]["pooled"]["strategy_rate"]
        for s in seeds
        if ("full", 0, s) in rows
    ]
    if thresholds:
        t = statistics.mean(thresholds)
        ax.axhline(t, color=muted, linewidth=1, linestyle=(0, (3, 3)))
        ax.annotate(
            "recovery threshold: 80 % of control round 0 (seed mean)",
            (4.5, t),
            xytext=(0, -3),
            va="top",
            ha="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            textcoords="offset points",
            fontsize=7.5,
            color=muted,
        )
    ax.set_xlim(-0.2, 10.8)
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("Apply -> Apply strategy rate, pooled over 256 problems", color=ink, fontsize=9)
    ax.set_title(
        "thin lines: seeds 0-2; thick: seed mean; 128 attempts per problem",
        color=muted,
        fontsize=8.5,
        loc="left",
    )
    for s, color in zip(seeds, SEED_COLOR, strict=False):
        r = recovery.get(s)
        if not r:
            continue
        hv = r["holdout_vs_replay"]
        xs = [int(i) for i in hv]
        ys = [hv[i]["holdout_minus_replay"] for i in hv]
        lo = [hv[i]["ci95"][0] for i in hv]
        hi = [hv[i]["ci95"][1] for i in hv]
        bx.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
        bx.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4.5)
        bx.annotate(
            f"seed {s}",
            (xs[-1], ys[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            fontsize=8,
            color=ink,
            va="center",
        )
    bx.axhline(0, color=muted, linewidth=1)
    bx.set_xlim(0.8, 9.2)
    bx.set_ylabel("holdout + RL minus holdout + replay only", color=ink, fontsize=9)
    bx.set_title(
        "bands: 95 % bootstrap over problems, paired within stratum",
        color=muted,
        fontsize=8.5,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    print(f"\nfigure written to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/nd-rl/chain-recovery")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--strata", action="store_true")
    parser.add_argument("--merged", action="store_true")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--capability", action="store_true")
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    session_dir = args.cache / args.session
    rows, problems, exposure = load(session_dir, seeds)
    for field in ("strategy_rate", "solve_rate", "pass_at_k"):
        table(rows, seeds, field)
    if args.strata:
        for group in STRATA:
            table(rows, seeds, "strategy_rate", group)
    exposure_table(exposure, seeds)
    check_assumptions(session_dir, seeds)
    recovery = merged(session_dir, seeds, args.draws) if (args.merged or args.figure) else {}
    if args.capability:
        capability(problems, seeds)
    if args.figure:
        figure(rows, recovery, seeds, args.figure)
