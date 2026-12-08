# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""AIME pass@1 and pass@8 along Olmo 3.1 Think 32B's RL run, from olmo-think32b's per-problem results.

Input: results.csv, a copy of the fork's olmo32/results.csv at commit 88525f75 (dan-pandori/nd-takehome), which the
run's review re-derived. One row per model × problem; this script uses the fixed-phase columns (n_fixed draws,
succ_fixed_<grade> successes) and drops the one excluded problem.

Run:  uv run --script build.py [--write]
      (or any Python with matplotlib; without --write it only prints the table. With --write it writes
      aime_rl_curve.png, first copying an existing one to aime_rl_curve.png.bak-<time>.)
"""
import csv
import math
import random
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = [("dpo", 0), ("s0100", 100), ("s0750", 750), ("s2300", 2300)]
GRADES = {"final": "final boxed answer", "rl": "RL's verifier"}
N_BOOT, SEED = 10_000, 0


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n draws with c successes (Chen et al. 2021)."""
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


def load():
    rows = [r for r in csv.DictReader(open(HERE / "results.csv")) if not r["excluded"]]
    pids = sorted({r["pid"] for r in rows})
    per = {(r["model"], r["pid"]): r for r in rows}
    return pids, per


def table(pids, per):
    """{(grade, k): {model: (mean, lo, hi)}} and paired s2300 − dpo differences, problem bootstrap."""
    rng = random.Random(SEED)
    draws = [[rng.randrange(len(pids)) for _ in pids] for _ in range(N_BOOT)]
    out, diff = {}, {}
    for g in GRADES:
        for k in (1, 8):
            v = {m: [pass_at_k(int(per[m, p]["n_fixed"]), int(per[m, p][f"succ_fixed_{g}"]), k) for p in pids]
                 for m, _ in MODELS}
            out[g, k] = {}
            for m, _ in MODELS:
                b = sorted(sum(v[m][i] for i in d) / len(d) for d in draws)
                out[g, k][m] = (sum(v[m]) / len(pids), b[int(0.025 * N_BOOT)], b[int(0.975 * N_BOOT) - 1])
            b = sorted(sum(v["s2300"][i] - v["dpo"][i] for i in d) / len(d) for d in draws)
            diff[g, k] = (out[g, k]["s2300"][0] - out[g, k]["dpo"][0], b[int(0.025 * N_BOOT)], b[int(0.975 * N_BOOT) - 1])
    return out, diff


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    series = [(1, "pass@1", "#257de0"), (8, "pass@8", "#f47230")]  # reference categorical slots 1 and 2
    xs = [s for _, s in MODELS]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    fig.patch.set_facecolor("white")
    for k, name, col in series:
        mean = [out["final", k][m][0] for m, _ in MODELS]
        lo = [out["final", k][m][1] for m, _ in MODELS]
        hi = [out["final", k][m][2] for m, _ in MODELS]
        ax.fill_between(xs, lo, hi, color=col, alpha=0.14, linewidth=0)
        ax.plot(xs, mean, color=col, linewidth=2, marker="o", markersize=6.5, markeredgecolor="white",
                markeredgewidth=1.5, label=f"{name} (95 % interval shaded)", zorder=3)
        ax.annotate(f"{name}  {mean[-1]:.2f}", (xs[-1], mean[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", ha="left", color=ink, fontsize=9.5)
        ax.annotate(f"{mean[0]:.2f}", (xs[0], mean[0]), xytext=(-8, 0), textcoords="offset points",
                    va="center", ha="right", color=ink, fontsize=9)
    ax.set_xlim(-170, 2300 + 520)
    ax.set_ylim(0, 1)
    ax.set_xticks(xs, ["0", "100", "750", "2,300"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xlabel("RL step (0 = the DPO start)", color=ink2, fontsize=9.5)
    ax.set_ylabel("share of problems solved", color=ink2, fontsize=9.5)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=ink2, labelsize=9)
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=ink)
    fig.text(0.015, 0.97, "AIME along Olmo 3.1 Think 32B's RL: pass@1 up 5 points, pass@8 flat", fontsize=12.5,
             color=ink, weight="bold", ha="left", va="top")
    fig.text(0.015, 0.915, "59 AIME 2025–26 problems · strict final-answer grade · 16 draws at DPO, 8 per RL "
             "checkpoint\ntemperature 1.0 · 32,768-token cap", fontsize=8.5, color=ink2, ha="left", va="top",
             linespacing=1.4)
    fig.text(0.015, 0.012, "Data: olmo-think32b (reviewed 2026-11-04), results.csv at nd-takehome 88525f75. "
             "Intervals: 95 % problem bootstrap.", fontsize=7.5, color=ink2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.83))
    fig.savefig(path, facecolor="white")


def main():
    pids, per = load()
    out, diff = table(pids, per)
    print(f"{len(pids)} problems; {N_BOOT} problem-bootstrap resamples, seed {SEED}\n")
    print("| grade | metric | " + " | ".join(m for m, _ in MODELS) + " | s2300 − dpo (paired) |")
    print("|---|---|" + "---|" * (len(MODELS) + 1))
    for g, gname in GRADES.items():
        for k in (1, 8):
            cells = [f"{a:.3f} [{lo:.3f}, {hi:.3f}]" for a, lo, hi in (out[g, k][m] for m, _ in MODELS)]
            d = diff[g, k]
            print(f"| {gname} | pass@{k} | " + " | ".join(cells) + f" | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] |")
    if "--write" not in sys.argv:
        print("\ndry run: nothing written. Pass --write to (re)draw aime_rl_curve.png.")
        return
    png = HERE / "aime_rl_curve.png"
    if png.exists():
        shutil.copy2(png, HERE / f"aime_rl_curve.png.bak-{time.strftime('%Y%m%dT%H%M%S')}")
    plot(out, png)
    print(f"\nwrote {png.name}")


if __name__ == "__main__":
    main()
