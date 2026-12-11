"""One figure: pass@k on the curated problem set (Amendment 1: 32 draws per checkpoint, the pre-RL
model to 256 draws).

(a) pass@1, 2, 4, 8, 16 and 32 (primary final-answer grade, 32 fresh draws per problem and
    checkpoint) against the RL step, the pre-RL model at step 0, each with its 95 %
    problem-bootstrap interval as a band;
(b) the gain at equal k, final model minus pre-RL model, for each k with its paired interval (the
    gap pass@32 - pass@1 is not drawn: on a set chosen for a large pass@1 gain it shrinks almost
    whatever RL did, so the plan describes it but reads nothing from it);
(c) with --stage-d: pass@k against k (log scale), the pre-RL model to k = 256 from all its fresh
    draws, every checkpoint to k = 32 from its stage-C draws;
(d) with --stage-d: each curated problem's solve rate, pre-RL (all fresh draws) and final (32
    draws), with exact 95 % intervals, sorted by the pre-RL rate;
(e) with --ladder (Amendment 2): the draws each checkpoint needed for 4 successes against the RL
    step, one line per problem on a log2 axis; open triangles are censored (not done within the
    cap, or still drawing: at least that many);
(f) with --reach (Amendment 4): pass@k against k to 256 of the drawing model on the forward set
    (the pre-RL model, on problems only the final model solved in stages A and B) and on the
    reverse set (the final model, on problems only the pre-RL model solved).
The caption (written to <out>.caption.txt) states the convention for k above a problem's draws.
Inputs: analyze.py's curated.json and stage_d.json. Output: <out>.pdf, .svg, .png.

Usage: python fig_passk.py [--curated results/curated.json] [--stage-d results/stage_d.json]
                           [--ladder results/ladder.json] [--reach results/reach.json]
                           [--variant final/all]
                           [--out figures/passk_curated]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # .../code
from ndbench.figures import style as S  # noqa: E402

HERE = Path(__file__).resolve().parent
OI = S.OKABE_ITO
#: k -> (colour, marker); colour-blind-safe hues, and every k also has its own marker
K_STYLE = {
    1: (OI["blue"], "o"),
    2: (OI["sky_blue"], "s"),
    4: (OI["bluish_green"], "^"),
    8: (OI["orange"], "D"),
    16: (OI["vermillion"], "v"),
    32: (OI["reddish_purple"], "P"),
}
PRE_COLOR, FINAL_COLOR = OI["blue"], OI["vermillion"]

CAPTION = (
    "pass@k on the curated problems (primary grade). (a) pass@k against RL step, 32 fresh draws "
    "per problem and checkpoint; bands are 95 % problem-bootstrap intervals. (b) Gain at equal k, "
    "final minus pre-RL, with paired intervals. (c) pass@k against k: the pre-RL model to k = 256 "
    "from all its fresh draws (32 in stage C plus up to 224 in stage D), every checkpoint to "
    "k = 32. A problem uses the unbiased estimator up to its own number of draws n; for k > n, a "
    "problem that stopped drawing after 4 successes counts as solved. At the observed rate 4/n "
    "this overstates that problem's pass@k by at most 1.7 points for any k (n = 224, k = 225) and "
    "1.0 point at the plotted k = 256 (less than e^-4 = 1.8 for any n); the curve averages over "
    "problems, so its bias is no larger. Problems that ran all 256 draws use the plain estimator. "
    "(d) Each problem's solve rate with an exact 95 % interval; with {n} problems the mean pass@k "
    "at large k moves in steps of about {step} points, so this per-problem view is the stable "
    "summary."
)


def thin_labels(steps: list[int]) -> list[str]:
    """Tick labels for the steps far enough apart to read (0 and 100 would collide)."""
    shown, last = [], None
    for s in steps:
        if last is None or s - last >= 0.08 * (max(steps) - min(steps) or 1):
            shown.append(s)
            last = s
    return [str(s) if s in shown else "" for s in steps]


def draw_steps(a, b, res: dict, variant: str) -> None:
    v = res["variants"][variant]
    steps = [int(s) for s in v["by_step"]]
    by = {int(s): r for s, r in v["by_step"].items()}
    for k in res["ks"]:
        col, mk = K_STYLE.get(k, (S.REF, "o"))
        y = [by[s][f"pass@{k}"]["value"] for s in steps]
        lo = [by[s][f"pass@{k}"]["lo"] for s in steps]
        hi = [by[s][f"pass@{k}"]["hi"] for s in steps]
        a.fill_between(steps, lo, hi, color=col, alpha=S.BAND_ALPHA, linewidth=0)
        a.plot(steps, y, color=col, marker=mk, markersize=3.6, markeredgecolor=S.WHITE,
               markeredgewidth=0.5, linewidth=1.2, label=f"pass@{k}")  # fmt: skip
    a.set_xlabel("RL step (0 = pre-RL model)")
    a.set_ylabel("share of curated problems")
    a.set_ylim(-0.02, 1.02)
    S.pct_axis(a, "y")
    S.light_grid(a, "y")
    a.legend(loc="best", ncols=2)
    S.panel_title(a, "a", f"pass@k, {v['n']} curated problems")
    a.set_xticks(steps, thin_labels(steps))
    a.tick_params(axis="x", labelsize=S.FS_SMALL)
    gain = {int(k): c for k, c in v.get("diff_by_k", {}).items()}
    for k, c in sorted(gain.items()):
        col, mk = K_STYLE.get(k, (S.REF, "o"))
        b.errorbar([k], [c["value"]], yerr=[[c["value"] - c["lo"]], [c["hi"] - c["value"]]],
                   fmt=mk, color=col, ecolor=S.INK2, elinewidth=0.8, capsize=2.0,
                   markersize=4.0, markeredgecolor=S.WHITE, markeredgewidth=0.5)  # fmt: skip
    b.axhline(0.0, color=S.REF, linewidth=0.8, linestyle=(0, (3, 2)))
    if gain:
        S.log2_k_axis(b, max(gain), every=2)
    b.set_xlabel("k")
    b.set_ylabel("pass@k, final − pre-RL")
    S.pct_axis(b, "y")
    S.light_grid(b, "y")
    S.panel_title(b, "b", "gain at equal k")


def draw_yue(c, res: dict, sd: dict, variant: str) -> None:
    """pass@k against k: the pre-RL model to 256, every checkpoint to 32."""
    v = res["variants"][variant]
    steps = sorted(int(s) for s in v["by_step"])
    final = max(steps)
    for s in steps:
        if s == 0:
            continue
        r = v["by_step"][str(s)] if str(s) in v["by_step"] else v["by_step"][s]
        ks = res["ks"]
        y = [r[f"pass@{k}"]["value"] for k in ks]
        if s == final:
            lo = [r[f"pass@{k}"]["lo"] for k in ks]
            hi = [r[f"pass@{k}"]["hi"] for k in ks]
            c.fill_between(ks, lo, hi, color=FINAL_COLOR, alpha=S.BAND_ALPHA, linewidth=0)
            c.plot(ks, y, color=FINAL_COLOR, marker="s", markersize=3.4, linewidth=1.2,
                   markeredgecolor=S.WHITE, markeredgewidth=0.5,
                   label=f"step {s} (final)")  # fmt: skip
        else:
            shade = 0.15 + 0.55 * (1 - s / final)
            c.plot(ks, y, color=S.mix(S.INK2, S.WHITE, shade), linewidth=0.8, zorder=1,
                   label="steps " + ", ".join(str(x) for x in steps[1:-1]) if s == steps[1]
                   else None)  # fmt: skip
    pts = {int(k): p for k, p in sd["yue_pre"]["points"].items()}
    ks = sorted(pts)
    if ks:
        c.fill_between(ks, [pts[k]["lo"] for k in ks], [pts[k]["hi"] for k in ks],
                       color=PRE_COLOR, alpha=S.BAND_ALPHA, linewidth=0)  # fmt: skip
        c.plot(ks, [pts[k]["value"] for k in ks], color=PRE_COLOR, marker="o", markersize=3.4,
               linewidth=1.2, markeredgecolor=S.WHITE, markeredgewidth=0.5,
               label="pre-RL (all fresh draws)")  # fmt: skip
    S.log2_k_axis(c, 256, every=4)
    c.set_ylim(-0.02, 1.02)
    S.pct_axis(c, "y")
    S.light_grid(c, "y")
    c.set_xlabel("k (draws)")
    c.set_ylabel("pass@k")
    c.legend(loc="lower right")
    S.panel_title(c, "c", "pass@k against k")


def draw_rates(d, sd: dict) -> None:
    """Per-problem solve rates, sorted by the pre-RL rate."""
    rows = sd["solve_rates"]
    for j, x in enumerate(rows):
        d.errorbar([x["pre_rate"]], [j - 0.15],
                   xerr=[[x["pre_rate"] - x["pre_lo"]], [x["pre_hi"] - x["pre_rate"]]],
                   fmt="o", color=PRE_COLOR, ecolor=PRE_COLOR, elinewidth=0.8, markersize=3.2,
                   label="pre-RL" if j == 0 else None)  # fmt: skip
        if "final_rate" in x:
            d.errorbar([x["final_rate"]], [j + 0.15],
                       xerr=[[x["final_rate"] - x["final_lo"]], [x["final_hi"] - x["final_rate"]]],
                       fmt="s", color=FINAL_COLOR, ecolor=FINAL_COLOR, elinewidth=0.8,
                       markersize=3.2, label="final" if j == 0 else None)  # fmt: skip
    d.set_yticks(range(len(rows)), [x["pid"] for x in rows], fontsize=S.FS_SMALL - 1)
    d.set_xlim(-0.02, 1.02)
    S.pct_axis(d, "x")
    S.light_grid(d, "x")
    d.set_xlabel("solve rate per draw (exact 95 % interval)")
    S.panel_title(d, "d", "per problem: pre-RL \u25cf, final \u25a0")


LADDER_CAPTION = (
    " (e) Halving ladder (Amendment 2): the fresh draws each checkpoint needed for 4 successes "
    "not rejected by readers, one line per problem; a checkpoint's cap is half the previous "
    "checkpoint's draws rounded up to a power of two, at least 32. Open triangles: not done "
    "within the cap (or still drawing), so at least that many."
)


CENS_LABEL = "not done within its cap (at least the cap)"


def draw_ladder(e, ld: dict) -> None:
    """Draws needed against RL step, one line per problem; censored points as open triangles."""
    by: dict[str, list[dict]] = defaultdict(list)
    for c in ld["cells"]:
        by[c["pid"]].append(c)
    pids = sorted(by)
    steps = sorted({c["step"] for c in ld["cells"]})
    pos = {s: i for i, s in enumerate(steps)}  # checkpoints evenly spaced, in training order
    labelled = set()
    for j, p in enumerate(pids):
        jit = 2 ** ((j - (len(pids) - 1) / 2) * 0.015)  # small vertical offsets to separate lines
        pts = []
        for c in sorted(by[p], key=lambda c: c["step"]):
            x = pos[c["step"]]
            if c["status"] == "done":
                pts.append((x, c["done_at"] * jit, False))
            elif c["status"] == "not done within cap":
                pts.append((x, c["cap"] * jit, True))
            elif c["status"] != "not sampled":
                pts.append((x, c["draws"] * jit, True))
        if not pts:
            continue
        e.plot([x for x, _, _ in pts], [y for _, y, _ in pts], color=S.INK2, alpha=0.45,
               linewidth=0.8, zorder=1)  # fmt: skip
        done = [(x, y) for x, y, cen in pts if not cen]
        cens = [(x, y) for x, y, cen in pts if cen]
        if done:
            e.scatter(*zip(*done, strict=True), s=11, color=PRE_COLOR, zorder=2,
                      label=None if "d" in labelled else "done at n")  # fmt: skip
            labelled.add("d")
        if cens:
            e.scatter(*zip(*cens, strict=True), s=16, marker="^", facecolors="none",
                      edgecolors=FINAL_COLOR, linewidths=0.8, zorder=2,
                      label=None if "c" in labelled else CENS_LABEL)  # fmt: skip
            labelled.add("c")
    e.set_yscale("log", base=2)
    ticks = [32, 64, 128, 256]
    e.set_yticks(ticks, [str(t) for t in ticks])
    e.set_ylim(24, 340)
    e.set_xticks(range(len(steps)), ["pre-RL" if s == 0 else str(s) for s in steps])
    e.set_xlim(-0.4, len(steps) - 0.6)
    S.light_grid(e, "y")
    e.set_xlabel("checkpoint (RL step, in training order; evenly spaced)")
    e.set_ylabel("draws for 4 successes")
    handles, labels = e.get_legend_handles_labels()
    if handles:
        e.legend(loc="upper right")
    S.panel_title(e, "e", f"halving ladder, {len(pids)} problems")


REACH_CAPTION = (
    " (f) Reach test (Amendment 4): pass@k against k of the model that never solved the problem "
    "in stages A and B, on the forward set (pre-RL model) and the reverse set (final model), in "
    "rounds to 32, 64, 128 and 256 draws that stop once 4 successes are reached; a stopped "
    "problem counts as solved beyond its draws (Amendment 1's convention)."
)


def draw_reach(f, rc: dict) -> None:
    """pass@k to 256 of the drawing model, forward and reverse."""
    for dname, col, mk, who in (("forward", PRE_COLOR, "o", "pre-RL"),
                                ("reverse", FINAL_COLOR, "s", "final")):  # fmt: skip
        r = rc.get(dname)
        pts = {int(k): v for k, v in (r or {}).get("passk", {}).get("points", {}).items()}
        if not pts:
            continue
        ks = sorted(pts)
        f.fill_between(ks, [pts[k]["lo"] for k in ks], [pts[k]["hi"] for k in ks], color=col,
                       alpha=S.BAND_ALPHA, linewidth=0)  # fmt: skip
        f.plot(ks, [pts[k]["value"] for k in ks], color=col, marker=mk, markersize=3.4,
               linewidth=1.2, markeredgecolor=S.WHITE, markeredgewidth=0.5,
               label=f"{dname}: {who} model, {r['n_problems']} problems")  # fmt: skip
    S.log2_k_axis(f, 256, every=4)
    f.set_ylim(-0.02, 1.02)
    S.pct_axis(f, "y")
    S.light_grid(f, "y")
    f.set_xlabel("k (draws)")
    f.set_ylabel("pass@k")
    if f.get_legend_handles_labels()[0]:
        f.legend(loc="upper left")
    S.panel_title(f, "f", "reach test")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--curated", type=Path, default=HERE / "results" / "curated.json")
    ap.add_argument("--stage-d", type=Path, default=HERE / "results" / "stage_d.json")
    ap.add_argument("--ladder", type=Path, default=HERE / "results" / "ladder.json")
    ap.add_argument("--reach", type=Path, default=HERE / "results" / "reach.json")
    ap.add_argument("--variant", default="final/all")
    ap.add_argument("--out", type=Path, default=HERE / "figures" / "passk_curated")
    a = ap.parse_args(argv)
    res = json.loads(a.curated.read_text())
    sd = json.loads(a.stage_d.read_text()) if a.stage_d and a.stage_d.exists() else None
    ld = json.loads(a.ladder.read_text()) if a.ladder and a.ladder.exists() else None
    rc = json.loads(a.reach.read_text()) if a.reach and a.reach.exists() else None
    with S.paper_style():
        if sd is None and ld is None and rc is None:
            fig = S.new_figure(S.FULL_W, 2.4)
            ax_a, ax_b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.6, 1.0]})
            draw_steps(ax_a, ax_b, res, a.variant)
        else:
            last = (
                (["e", "f"] if ld and rc else ["e", "e"] if ld else ["f", "f"]) if ld or rc else []
            )
            mosaic = [["a", "b"]] + ([["c", "d"]] if sd else []) + ([last] if last else [])
            fig = S.new_figure(S.FULL_W, 2.5 * len(mosaic))
            ax = fig.subplot_mosaic(mosaic, gridspec_kw={"width_ratios": [1.4, 1.0]})
            draw_steps(ax["a"], ax["b"], res, a.variant)
            if sd:
                draw_yue(ax["c"], res, sd, a.variant)
                draw_rates(ax["d"], sd)
            if ld:
                draw_ladder(ax["e"], ld)
            if rc:
                draw_reach(ax["f"], rc)
        paths = S.save(fig, a.out)
        S.close(fig)
    cap = a.out.parent / (a.out.name + ".caption.txt")
    n = int(res["variants"][a.variant]["n"])
    head = CAPTION.format(n=n, step=round(100 / n))
    cap.write_text(head + (LADDER_CAPTION if ld else "") + (REACH_CAPTION if rc else "") + "\n")
    print("wrote", *paths, cap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
