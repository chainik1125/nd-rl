#!/usr/bin/env python3
"""Hours and dollars for the maths pass@k sampling, and the KV sizing behind MAX_NUM_SEQS.

    python budget.py table [--price 5.29] [--gpus 1] [--p-a N] [--p-d N]   stages A-D, L x R grid
    python budget.py one P C k L R [--gpus G] [--price $] [--jobs J]         one line
    python budget.py kv [--tp 1] [--util 0.92]          KV capacity and recommended max_num_seqs

Hours (the planning formula, per GPU lane): P*C*k*L / (3600*R) + 0.13*J + 0.5, where P problems,
C checkpoints, k draws per problem, L mean generated tokens per draw, R generated tokens per second
per GPU, J jobs (one model load, download and end-of-job tail each; J = C unless given). With G GPUs
running separate lanes (TENSOR_PARALLEL=1, one job queue per GPU) a stage's jobs are whole units on
lanes, so the longest lane sets the wall clock: wall = ceil(J/G) * (P*C*k*L/(3600*R*J) + 0.13) + 0.5
(stage C, 7 jobs on 2 GPUs: 4 on one lane, 3 on the other). Stage-D rounds are sequential and each
is split in parts over the lanes (split="parts"): wall = P*C*k*L/(3600*R*G) + 0.13*J + 0.5.
Jobs run one after another on one lane (split="serial", the controller's stage D on lane 1):
wall = P*C*k*L/(3600*R) + 0.13*J + 0.5 whatever G. Amendment 1: up to 12 curated problems, stage C
32 draws per problem at 7 checkpoints, stage D up to 7 rounds of 32 (224 draws per problem; Dmax
= every curated problem in every round, Dmid = the central guess, half of them). In the
controller's plan D runs on lane 1 beside lane 0's stage C, so a sum over stages is an upper
bound on the two-GPU wall clock.
dollars = wall * G * price.
Pure stdlib; imported by pod/math_lib.py for job projections (timeouts).
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
# $/GPU-hour, RunPod secure H200, as billed on 2026-11-27/28 (log.md of olmo_minimal_adapter)
PRICE_H200 = 5.29
OVERHEAD_PER_JOB_H = 0.13  # download 20 s - 6.5 min + model load 61-198 s + end-of-job tail
FIXED_H = 0.5  # set-up, pushes, fetches, checks
L_GRID = (17_000, 19_000, 27_000)
R_GRID = (1_100, 1_300, 1_500)


@dataclass(frozen=True)
class Stage:
    name: str
    problems: int
    ckpts: int
    draws: int
    jobs: int
    note: str
    optional: bool = False
    split: str = "jobs"  # "jobs": whole jobs per lane; "parts": split over lanes; "serial""


def hours(
    p: int,
    c: int,
    k: int,
    length: float,
    rate: float,
    gpus: int = 1,
    jobs: int | None = None,
    split: str = "jobs",
) -> float:
    """Wall-clock hours on a pod with `gpus` GPUs, one job queue per GPU: the longest lane."""
    if min(p, c, k, gpus) < 0 or length <= 0 or rate <= 0 or gpus < 1:
        raise ValueError("p, c, k >= 0; length, rate > 0; gpus >= 1")
    if split not in ("jobs", "parts", "serial"):
        raise ValueError("split must be 'jobs', 'parts' or 'serial'")
    j = c if jobs is None else jobs
    sampling_h = p * c * k * length / (3600.0 * rate)
    if j == 0:
        return sampling_h / gpus + FIXED_H
    if split == "serial":
        return sampling_h + OVERHEAD_PER_JOB_H * j + FIXED_H
    if split == "parts":
        return sampling_h / gpus + OVERHEAD_PER_JOB_H * j + FIXED_H
    return math.ceil(j / gpus) * (sampling_h / j + OVERHEAD_PER_JOB_H) + FIXED_H


def dollars(h: float, gpus: int = 1, price: float = PRICE_H200) -> float:
    return h * gpus * price


def sampling_seconds(p: int, k: int, length: float, rate: float) -> float:
    """Pure generation time of one job (one checkpoint, p problems x k draws) on one engine."""
    return p * k * length / rate


def n_problems_a(default: int = 287) -> int:
    f = HERE / "problems" / "all.pids"
    try:
        n = sum(
            1 for ln in f.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")
        )
        return n or default
    except OSError:
        return default


def stages(p_a: int, p_b: int = 60, p_c: int = 12, p_d: int = 12, p_e: int = 40) -> list[Stage]:
    return [
        Stage("A", p_a, 2, 4, 2, "screen: every problem x 4, final and pre-RL"),
        Stage("B", p_b, 2, 8, 2, "confirm: candidates x 8 more, pre-RL and final"),
        Stage("C", p_c, 7, 32, 7, "curves: curated x 32 fresh draws at 7 checkpoints"),
        Stage(
            "D1",
            p_d,
            1,
            32,
            1,
            "pre-RL, one stage-D round of 32 on every curated problem",
            split="serial",
        ),  # fmt: skip
        Stage(
            "Dmax",
            p_d,
            1,
            224,
            7,
            "pre-RL, rounds D1-D7 on every curated problem (upper bound)",
            split="serial",
        ),  # fmt: skip
        Stage(
            "Dmid",
            -(-p_d // 2),
            1,
            224,
            7,
            "pre-RL, rounds D1-D7 on half the curated problems (central guess)",
            split="serial",
        ),  # fmt: skip
        Stage("E", p_e, 7, 8, 7, "optional: 40 unselected problems x 8 at 7 checkpoints", True),
        Stage(
            "F",
            p_c,
            2,
            16,
            2,
            "optional: curated x 16 at T 0.6 / top_p 0.95, pre-RL and final",
            True,
        ),
    ]


def table(price: float = PRICE_H200, gpus: int = 1, p_a: int | None = None, p_d: int = 12) -> str:
    p_a = n_problems_a() if p_a is None else p_a
    out = [
        f"price ${price:.2f}/GPU-h, {gpus} GPU(s), one job queue per GPU; "
        "hours = wall clock, $ = hours x GPUs x price",
        "stage  P    C  k    draws   "
        + "  ".join(f"L={L // 1000}k R={R:>5}" for L in L_GRID for R in R_GRID),
    ]
    tot = {(L, R): [0.0, 0.0] for L in L_GRID for R in R_GRID}
    opt = {(L, R): [0.0, 0.0] for L in L_GRID for R in R_GRID}
    d_mid = {(L, R): [0.0, 0.0] for L in L_GRID for R in R_GRID}
    d_max = {(L, R): [0.0, 0.0] for L in L_GRID for R in R_GRID}
    for s in stages(p_a, p_d=p_d):
        cells = []
        for L in L_GRID:
            for R in R_GRID:
                h = hours(s.problems, s.ckpts, s.draws, L, R, gpus, s.jobs, s.split)
                d = dollars(h, gpus, price)
                if s.name in ("Dmid", "Dmax"):  # one of the two D lines enters each total
                    (d_mid if s.name == "Dmid" else d_max)[(L, R)][:] = [h, d]
                elif s.name != "D1":  # D1 is one round of Dmax: not added twice
                    acc = opt if s.optional else tot
                    acc[(L, R)][0] += h
                    acc[(L, R)][1] += d
                cells.append(f"{h:5.1f}h ${d:5.0f}")
        out.append(
            f"{s.name:<6}{s.problems:<5}{s.ckpts:<3}{s.draws:<5}{s.problems * s.ckpts * s.draws:<8}"
            + "  ".join(cells)
        )
    up = {k: (h + d_max[k][0], d + d_max[k][1]) for k, (h, d) in tot.items()}
    mid = {k: (h + d_mid[k][0], d + d_mid[k][1]) for k, (h, d) in tot.items()}
    out.append(
        "A+B+C+Dmid                " + "  ".join(f"{h:5.1f}h ${d:5.0f}" for h, d in mid.values())
    )
    out.append(
        "A+B+C+Dmax                " + "  ".join(f"{h:5.1f}h ${d:5.0f}" for h, d in up.values())
    )
    both = [(h + opt[k][0], d + opt[k][1]) for k, (h, d) in up.items()]
    out.append("with E and F              " + "  ".join(f"{h:5.1f}h ${d:5.0f}" for h, d in both))
    return "\n".join(out)


# -------------------------------------------------------------------------------------------------
# KV cache sizing (see RUNBOOK.md "Concurrency").
# Olmo 3 32B: 64 layers, 8 KV heads x 128, bf16; 16 full-attention layers and 48 sliding-window
# layers (window 4096).
# vLLM 0.11's hybrid KV manager splits the 64 layers into 4 groups of 16 (1 full, 3 sliding); one
# block = 16 tokens x
# 16 layers = 1 MiB; it frees sliding-window blocks that leave the window. Its log line "GPU KV
# cache size: N tokens"
# is num_blocks / 4 * 16, so the measured 267,536 tokens at util 0.92 on one H200 = 66,884 blocks. A
# sequence of
# current length l holds ceil(l/16) full-attention blocks plus 3 x min(ceil(l/16), 257) sliding
# blocks, i.e.
# l + 3*min(l, 4112) "token-equivalents" against a pool of 66,884 x 16 = 1,070,144.
KV_TOKENS_TP1_092 = 267_536
GPU_GB = 141.0
WEIGHTS_GB = 64.47
WINDOW_TOK = 4096 + 16
MAX_TOKENS = 32_768


def kv_pool_tokeq(tp: int = 1, util: float = 0.92) -> float:
    """Pool size in token-equivalents, scaled from the measured TP=1 figure by (tp*141*util - 64.5)
    GB."""
    base = 1.0 * GPU_GB * 0.92 - WEIGHTS_GB
    return KV_TOKENS_TP1_092 * 4 * (tp * GPU_GB * util - WEIGHTS_GB) / base


def footprint(length: float) -> float:
    return length + 3 * min(length, WINDOW_TOK)


def slot_moments(
    f_cap: float = 0.12, lo: float = 4_000, hi: float = 30_000, n: int = 2_000
) -> tuple[float, float]:
    """Mean and s.d. of one running sequence's KV footprint at a random time.
    Lengths are `f_cap` at the 32,768 cap and otherwise uniform on [lo, hi] (defaults: mean 18.9k,
    as measured 18-20k with 9-14 % cut). A slot holds a sequence with probability proportional to
    its length (renewal), and the sequence's current length is uniform on [0, L]."""
    lengths = [(f_cap, float(MAX_TOKENS))] + [
        ((1 - f_cap) / n, lo + (hi - lo) * (i + 0.5) / n) for i in range(n)
    ]
    m0 = sum(w * L for w, L in lengths)
    s1 = s2 = 0.0
    for w, L in lengths:
        steps = 64
        vals = [footprint(L * (j + 0.5) / steps) for j in range(steps)]
        s1 += w * L * sum(vals) / steps
        s2 += w * L * sum(v * v for v in vals) / steps
    mean = s1 / m0
    return mean, math.sqrt(max(s2 / m0 - mean * mean, 0.0))


def recommend_max_num_seqs(tp: int = 1, util: float = 0.92, z: float = 2.0, **kw) -> dict:
    pool = kv_pool_tokeq(tp, util)
    mu, sd = slot_moments(**kw)
    s = 1
    while (s + 1) * mu + z * math.sqrt(s + 1) * sd <= pool:
        s += 1
    return {
        "tp": tp,
        "util": util,
        "pool_tokeq": round(pool),
        "slot_mean_tokeq": round(mu),
        "slot_sd_tokeq": round(sd),
        "fit_mean": round(pool / mu, 1),
        "recommended": s,
        "worst_case_all_at_cap": round(pool / footprint(MAX_TOKENS + 300), 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--price", type=float, default=PRICE_H200)
    t.add_argument("--gpus", type=int, default=1)
    t.add_argument("--p-a", type=int, default=None)
    t.add_argument("--p-d", type=int, default=12)
    o = sub.add_parser("one")
    for a in ("P", "C", "k"):
        o.add_argument(a, type=int)
    o.add_argument("L", type=float)
    o.add_argument("R", type=float)
    o.add_argument("--gpus", type=int, default=1)
    o.add_argument("--price", type=float, default=PRICE_H200)
    o.add_argument("--jobs", type=int, default=None)
    k = sub.add_parser("kv")
    k.add_argument("--tp", type=int, default=1)
    k.add_argument("--util", type=float, default=0.92)
    a = ap.parse_args(argv)
    if a.cmd == "table":
        print(table(a.price, a.gpus, a.p_a, a.p_d))
    elif a.cmd == "one":
        h = hours(a.P, a.C, a.k, a.L, a.R, a.gpus, a.jobs)
        print(f"{h:.2f} h  ${dollars(h, a.gpus, a.price):.2f}")
    else:
        print(recommend_max_num_seqs(a.tp, a.util))
    return 0


if __name__ == "__main__":
    sys.exit(main())
