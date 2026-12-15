#!/usr/bin/env python3
"""Regenerate the three findings panels with matplotlib.

Long-proof data: dan-pandori/nd-takehome@41814898, artifacts/rc/.
Cap-6 pre-RL data: dan-pandori/nd-takehome@04bcf7a1, artifacts/rc6/tj6_rounds/.
Olmo data: dan-pandori/nd-takehome@0498d0cf, olmo_ifcurve/passk.csv.
Omit the off-lineage step 200 checkpoint identified in the olmo-weights review.
Suppression: chainik1125/nd-rl@dan, docs/writeups/2026-10-31-rl-needed-to-reproduce-sigma/.
Long-proof compute uses old_full_s0–s2 from that writeup's rl_curve.json.
Subtract the base sampling cost from each cumulative estimate so the
baseline is zero. This approximates compute before each readout.
Run: uv run --no-project --with matplotlib python build_findings.py
"""

import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
BLUE = "#0067B5"
INK = "#10222D"
MUTED = "#4B5A63"
RULE = "#DDE4E8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
})


def read_csv(name):
    with (ROOT / "data" / name).open(newline="") as source:
        return list(csv.DictReader(source))


def make_plot(ylabel):
    fig, ax = plt.subplots(figsize=(5.8, 3.35), layout="constrained")
    format_plot(ax, ylabel)
    return fig, ax


def format_plot(ax, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE)
    ax.set_ylabel(ylabel)


def save(fig, name):
    fig.savefig(ROOT / "figs" / f"{name}.pdf", transparent=True)
    plt.close(fig)


def long_proofs():
    rows = read_csv("long_proofs.csv")
    rounds = sorted({int(row["completed_rl_rounds"]) for row in rows})
    checkpoints = [
        [row for row in rows if int(row["completed_rl_rounds"]) == step]
        for step in rounds
    ]
    compute = [mean(float(row["approx_rl_over_pretraining"]) for row in seeds)
               for seeds in checkpoints]
    fig, (base, ax) = plt.subplots(1, 2, figsize=(7.1, 3.98), layout="constrained")
    format_plot(base, "Greedy accuracy")
    format_plot(ax, "Theorems solved (pass@32)")
    base.set_title("We pre-train models on proofs\nup to six lines long.", loc="center", fontsize=9.5, color=BLUE, fontweight="bold")
    ax.set_title("With a 12-line cap, RL helps models\nsolve longer proofs never seen\nin pre-training.", loc="center", fontsize=9.5, color=BLUE, fontweight="bold")

    baseline = read_csv("cap6_pre_rl.csv")
    lengths = sorted({int(row["length"]) for row in baseline})
    accuracy = [
        mean(int(row["solved"]) / int(row["total"])
             for row in baseline if int(row["length"]) == length)
        for length in lengths
    ]
    base.bar(lengths, accuracy, color=[BLUE if length <= 6 else MUTED for length in lengths],
             width=.78)
    base.axvline(6, color=INK, lw=1.4, linestyle="--", label="6-line training cutoff")
    base.set(xlabel="Proof length (lines)", xticks=[2, 4, 6, 8, 10, 12, 14],
             ylim=(0, 1.06), yticks=[0, .5, 1])
    base.yaxis.set_major_formatter(PercentFormatter(1))
    base.legend(loc="upper right", frameon=False, fontsize=8)
    for minimum, denominator, color in [(12, 125, BLUE), (13, 23, MUTED)]:
        rates = []
        for seeds in checkpoints:
            rates.append([
                sum(int(row[f"solved_len{length}"]) for length in range(minimum, 15))
                / denominator
                for row in seeds
            ])
        ax.fill_between(compute, list(map(min, rates)), list(map(max, rates)),
                        color=color, alpha=0.12, linewidth=0)
        ax.plot(compute, list(map(mean, rates)), color=color, lw=2, marker="o",
                markersize=2.5, label=f"{minimum}+ lines required")
    ax.set(xlabel="Approx. RL compute (× pretraining)", xticks=range(7),
           ylim=(0, 1), yticks=[0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    save(fig, "nd_long_reach")


def suppression():
    fig, ax = make_plot("Seeds solving ≥14 of 106 theorems")
    doses = ["0% (removed)", "0.1%", "1%"]
    bars = ax.bar(doses, [0, 1, 1], width=.48, color=[MUTED, BLUE, BLUE])
    for bar, fraction, count in zip(bars, [0, 1, 1], ["0/6", "3/3", "3/3"]):
        center = bar.get_x() + bar.get_width() / 2
        ax.text(center, fraction + .045, count, ha="center", fontweight="bold")
    ax.plot([-.24, .24], [0, 0], color=MUTED, lw=3, clip_on=False)
    ax.set(xlabel="Pretraining proofs containing proof by contradiction",
           ylim=(0, 1.19), yticks=[0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "nd_suppression")


def olmo():
    rows = read_csv("olmo_ifbench.csv")
    fig, ax = make_plot("IFBench strict score")
    for k, color in [("1", BLUE), ("8", MUTED)]:
        points = [
            (0 if row["model"] == "dpo" else int(row["model"][1:]), row)
            for row in rows if row["k"] == k
        ]
        steps, results = zip(*sorted(points))
        ax.fill_between(steps, [float(row["lo95"]) for row in results],
                        [float(row["hi95"]) for row in results],
                        color=color, alpha=0.12, linewidth=0)
        ax.plot(steps, [float(row["pass_at_k"]) for row in results],
                color=color, lw=2, marker="o", markersize=4, label=f"pass@{k}")
    ax.set(xlabel="Released checkpoint step label", xticks=[0, 750, 1500, 2300],
           ylim=(0, 1), yticks=[0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", frameon=False)
    save(fig, "olmo_ifbench")


if __name__ == "__main__":
    long_proofs()
    suppression()
    olmo()
