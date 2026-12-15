#!/usr/bin/env python3
"""Regenerate the three findings panels with matplotlib.

Long-proof data: dan-pandori/nd-takehome@41814898, artifacts/rc/.
Olmo data: dan-pandori/nd-takehome@0498d0cf, olmo_ifomega/passk.csv.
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
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE)
    ax.set_ylabel(ylabel)
    return fig, ax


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
    fig, ax = make_plot("Theorems solved (pass@32)")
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
    ax.set(xlabel="Approx. cumulative RL compute (× pretraining compute)", xticks=range(7),
           ylim=(0, 1), yticks=[0, .25, .5, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", frameon=False)
    save(fig, "nd_long_reach")


def suppression():
    fig, ax = make_plot("Seeds reaching the coverage target")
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
