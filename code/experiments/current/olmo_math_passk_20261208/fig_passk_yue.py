"""pass@k of the maths run drawn in the layout of Yue et al. (2025, arXiv 2504.13837), Figures 2
and 8: coverage (pass@k) against the number of samples k on a log2 axis, Base (pre-RL) against RL.

Four panels (2 x 2, shared k = 1 ... 256, y 0 ... 1):
  top left "9 curated problems": Base (pre-RL) to k = 256 and RL (final, step 2300) to k = 32,
      automatic final-answer grade. A point at every integer k from the per-problem counts with
      analyze.py's estimator: unbiased pass@k up to a problem's own tries n; for k > n a problem
      that stopped drawing (after 4 correct answers not rejected by readers) counts as solved.
      Faint bands: the stored 95 % problem-bootstrap intervals at k = 1, 2, 4, ... joined across k
      (stage_d.json's yue_pre for Base, curated.json's by_step for RL);
  top right "RL training steps": the same Base line and the RL checkpoints at steps 100 ... 2300
      (32 tries per problem each, counted from the graded stage-C files), no bands;
  bottom "Hardest problem A / B: sound solutions" (A = beyondaime_013, B = beyondaime_048):
      1 - (1 - p)^k at every integer k for the per-try rate p of tries that blinded readers judged
      a sound solution (Base to 256, RL to 32), faint band from p's exact 95 % interval.

Two steps, so the figure is reproducible without the scratch data:

  python fig_passk_yue.py collect [--solve-rates ...] [--stage-d ...] [--curated ...]
                                  [--graded-c ...] [--sound-rates ...]
                                  [--out results/passk_yue_inputs.json]
  python fig_passk_yue.py draw [--inputs results/passk_yue_inputs.json]
                               [--out <repo>/experiment-summaries/2026-12-09-olmo-math-passk/
                                      figures/fig_passk_yue]

`collect` checks that every dense curve equals the stored points (yue_pre at k = 1, 2, 4, ..., 256;
by_step at k = 1 ... 32 for every checkpoint) to 1e-9, and refuses (exit 2) a mismatch, a missing
source or sources that disagree; `draw` reads the JSON only and writes <out>.pdf, .svg, .png and
<out>.caption.txt. The look follows Yue et al. rather than the house palette (boxed panels, full
grid, teal Base, coral RL, triangles at every k); one deliberate difference: faint 95 % bands.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
from fig_summary import Refused, collect_two  # noqa: E402

from ndbench.figures import style as S  # noqa: E402

DATA = Path("/scratch/cowifornia/nd-rl/olmo_elicit/math_passk")
DEFAULTS = {
    "solve_rates": DATA / "controller_rp-mp2/results/stage_d_final/solve_rates.csv",
    "stage_d": DATA / "controller_rp-mp2/results/stage_d_final/stage_d.json",
    "curated": DATA / "controller_rp-mp2/results/final_curated/curated.json",
    "graded_c": DATA / "controller_rp-mp2/graded/C",
    "sound_rates": DATA / "readers_r4/sound_rates_two_problems.csv",
}
DEFAULT_INPUTS = HERE / "results" / "passk_yue_inputs.json"
DEFAULT_OUT = (
    REPO / "experiment-summaries" / "2026-12-09-olmo-math-passk" / "figures" / "fig_passk_yue"
)
VARIANT = "final/all"
TOL = 1e-9

# Yue et al.'s look (their Figures 2 and 8), not the house palette
TEAL, CORAL, SLATE, BLACK = "#0a8080", "#ff6b6b", "#6a5acd", "#000000"
GRID = "#dddddd"
LW = 1.6
BAND_ALPHA = 0.12
K_TICKS = [2**i for i in range(9)]  # 1 ... 256
BASE_LABEL, RL_LABEL = "Base (pre-RL)", "RL (final)"


# ------------------------------------------------------------------------------------- collect


def _ci(d: dict) -> dict:
    return {"value": float(d["value"]), "lo": float(d["lo"]), "hi": float(d["hi"])}


def dense_passk(per: Sequence[tuple[int, int, bool]], k_max: int) -> list[float]:
    """Mean pass@k over problems at k = 1 ... k_max from (tries n, correct c, stopped) per problem:
    analyze.py's unbiased estimator for k <= n; for k > n a problem that stopped drawing counts as
    solved, and any other problem ends the curve at the last k every problem allows."""
    out: list[float] = []
    for k in range(1, k_max + 1):
        vals = []
        for n, c, stopped in per:
            if k <= n:
                vals.append(A.pass_at_k(n, c, k))
            elif stopped:
                vals.append(1.0)
            else:
                return out
        out.append(float(np.mean(vals)))
    return out


def counted_solved(per: Sequence[tuple[int, int, bool]], k_max: int) -> list[int]:
    """At each k = 1 ... k_max, how many problems count as solved only because they had stopped
    drawing before k tries."""
    return [sum(1 for n, _, stopped in per if stopped and k > n) for k in range(1, k_max + 1)]


def check_points(dense: list[float], stored: dict[int, float], what: str) -> float:
    """Largest |dense - stored| over the stored k; refuses above TOL or a curve that ends early."""
    worst, at = 0.0, None
    for k, v in sorted(stored.items()):
        if k > len(dense):
            raise Refused(f"{what}: the curve from the counts ends at k = {len(dense)}, the stored "
                          f"points go to k = {k}")  # fmt: skip
        if abs(dense[k - 1] - v) >= worst:
            worst, at = abs(dense[k - 1] - v), k
    if worst > TOL:
        raise Refused(f"{what}: the curve from the per-problem counts differs from the stored "
                      f"point at k = {at} by {worst:.3g}")  # fmt: skip
    return worst


def within_k_dense(p: float, k_max: int) -> list[float]:
    """1 - (1 - p)^k at k = 1 ... k_max: the chance of at least one success in k tries."""
    return [1.0 - (1.0 - p) ** k for k in range(1, k_max + 1)]


def _variant(cur: dict, path: Path) -> dict:
    if VARIANT not in cur.get("variants", {}):
        raise Refused(f"{path}: no variant {VARIANT!r}")
    return cur["variants"][VARIANT]


def _stored(v: dict, step: int, ks: Sequence[int], path: Path) -> dict[int, dict]:
    row = v["by_step"].get(str(step))
    if row is None or any(f"pass@{k}" not in row for k in ks):
        raise Refused(f"{path}: {VARIANT} lacks pass@k at step {step} for some k in {list(ks)}")
    return {k: _ci(row[f"pass@{k}"]) for k in ks}


def collect_curated(solve_rates: Path, stage_d: Path, curated: Path) -> dict:
    """Base and final-RL pass@k at every k from the per-problem counts, checked against the
    stored points, with the stored intervals for the bands."""
    with open(solve_rates, newline="") as f:
        rates = {r["pid"]: r for r in csv.DictReader(f)}
    sd = json.loads(stage_d.read_text())
    y = sd.get("yue_pre") if isinstance(sd, dict) else None
    if not y or not y.get("points"):
        raise Refused(f"{stage_d}: no yue_pre block (the pre-RL model's pass@k to k = 256)")
    done = {r["pid"]: bool(r["drawing_done"]) for r in sd.get("rows", [])}
    cur = json.loads(curated.read_text())
    v = _variant(cur, curated)
    pids = sorted(v["pids"])
    for name, have in ((solve_rates, rates), (stage_d, done)):
        if sorted(have) != pids:
            raise Refused(f"{name} covers {sorted(have)}, {curated} {VARIANT} covers {pids}")
    ks = [int(k) for k in cur["ks"]]
    final_step = max(int(s) for s in v["by_step"])
    base_per = [(int(rates[p]["pre_draws"]), int(rates[p]["pre_successes"]), done[p])
                for p in pids]  # fmt: skip
    final_per = [(int(rates[p]["final_draws"]), int(rates[p]["final_successes"]), False)
                 for p in pids]  # fmt: skip
    base_pts = {int(k): _ci(p) for k, p in y["points"].items()}
    final_pts = _stored(v, final_step, ks, curated)
    base = dense_passk(base_per, max(base_pts))
    final = dense_passk(final_per, max(ks))
    d_base = check_points(base, {k: p["value"] for k, p in base_pts.items()},
                          f"{stage_d} yue_pre")  # fmt: skip
    d_final = check_points(final, {k: p["value"] for k, p in final_pts.items()},
                           f"{curated} step {final_step}")  # fmt: skip
    band = lambda pts: {"ks": sorted(pts), "lo": [pts[k]["lo"] for k in sorted(pts)],  # noqa: E731
                        "hi": [pts[k]["hi"] for k in sorted(pts)]}  # fmt: skip
    tries = [n for n, _, _ in base_per]
    return {"n_problems": len(pids), "grade": v.get("grade"), "pids": pids,
            "stop_after_correct": A.D_STOP,
            "base": {"tries": tries, "correct": [c for _, c, _ in base_per],
                     "stopped": [s for _, _, s in base_per], "tries_min": min(tries),
                     "tries_max": max(tries), "values": base,
                     "counted_solved": counted_solved(base_per, len(base)),
                     "band": band(base_pts), "max_abs_diff_vs_stored": d_base},
            "final": {"step": final_step, "tries": [n for n, _, _ in final_per],
                      "correct": [c for _, c, _ in final_per], "values": final,
                      "band": band(final_pts), "max_abs_diff_vs_stored": d_final}}  # fmt: skip


def collect_steps(graded_c: Path, curated: Path, pids: list[str], final_correct: list[int]) -> dict:
    """Each RL checkpoint's pass@k at k = 1 ... 32 from its graded stage-C draws, checked against
    the stored points."""
    cur = json.loads(curated.read_text())
    v = _variant(cur, curated)
    ks = [int(k) for k in cur["ks"]]
    paths = sorted(graded_c.glob("*.jsonl"))
    if not paths:
        raise Refused(f"{graded_c}: no graded stage-C files")
    try:
        tab = A.tally(paths, None, "C")
    except ValueError as err:
        raise Refused(f"{graded_c}: {err}") from err
    grade = v.get("grade") or "final"
    lines = []
    for s in sorted(int(s) for s in v["by_step"] if int(s) > 0):
        missing = [p for p in pids if (s, p) not in tab]
        if missing:
            raise Refused(f"{graded_c}: step {s} has no draws on {missing}")
        per = [(tab[(s, p)].n, tab[(s, p)].c(grade), False) for p in pids]
        vals = dense_passk(per, max(ks))
        stored = {k: p["value"] for k, p in _stored(v, s, ks, curated).items()}
        diff = check_points(vals, stored, f"{graded_c} step {s}")
        lines.append({"step": s, "tries": [n for n, _, _ in per],
                      "correct": [c for _, c, _ in per], "values": vals,
                      "max_abs_diff_vs_stored": diff})  # fmt: skip
    if not lines:
        raise Refused(f"{curated}: no RL checkpoint")
    if lines[-1]["correct"] != final_correct:
        raise Refused(f"{graded_c}: step {lines[-1]['step']} counts {lines[-1]['correct']} differ "
                      f"from the solve-rate table's {final_correct}")  # fmt: skip
    return {"tries_per_checkpoint": sorted({n for ln in lines for n in ln["tries"]}),
            "lines": lines}  # fmt: skip


def collect_hardest(path: Path) -> dict:
    """The two hardest problems: 1 - (1 - p)^k at every k up to the tries, for the per-try sound
    rate p and both ends of its exact interval."""
    two = collect_two(path)
    for prob in two["problems"]:
        for who in ("pre", "final"):
            r = prob[who]
            r["values"] = within_k_dense(r["value"], r["tries"])
            r["lo_curve"] = within_k_dense(r["lo"], r["tries"])
            r["hi_curve"] = within_k_dense(r["hi"], r["tries"])
    two["within_k"] = "1 - (1 - p)^k at k = 1 ... tries, for p and its interval ends"
    return two


def collect(a: argparse.Namespace) -> int:
    src = {k: Path(getattr(a, k)) for k in DEFAULTS}
    missing = [f"{k} ({p})" for k, p in src.items()
               if not (p.is_dir() if k == "graded_c" else p.is_file())]  # fmt: skip
    if missing:
        raise Refused("source missing: " + "; ".join(missing))
    cur = collect_curated(src["solve_rates"], src["stage_d"], src["curated"])
    steps = collect_steps(src["graded_c"], src["curated"], cur["pids"], cur["final"]["correct"])
    inputs = {
        "about": "Numbers behind fig_passk_yue (maths pass@k run, Olmo 3 32B pre-RL vs RL "
        "checkpoints, in the layout of Yue et al. 2025); dense lists hold k = 1, 2, 3, ...; "
        "written by fig_passk_yue.py collect, drawn by fig_passk_yue.py draw.",
        "sources": {k: str(p) for k, p in src.items()},
        "curated": cur,
        "steps": steps,
        "hardest": collect_hardest(src["sound_rates"]),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(inputs, indent=1) + "\n")
    print(f"wrote {a.out}")
    print(describe(inputs))
    return 0


def at_pow2(vals: list[float]) -> str:
    return ", ".join(f"k={k} {vals[k - 1]:.3f}" for k in K_TICKS if k <= len(vals))


def describe(x: dict) -> str:
    """The plotted values at k = 1, 2, 4, ... per line, as a plain check list."""
    c, st, h = x["curated"], x["steps"], x["hardest"]
    b, f = c["base"], c["final"]
    lines = [f"curated ({c['n_problems']} problems): base to k = {len(b['values'])} "
             f"(max diff vs stored {b['max_abs_diff_vs_stored']:.2g}): " + at_pow2(b["values"]),
             "  base problems counted as solved after stopping: "
             + ", ".join(f"k={k} {b['counted_solved'][k - 1]}" for k in K_TICKS
                         if k <= len(b["counted_solved"])),
             f"  final step {f['step']} (max diff {f['max_abs_diff_vs_stored']:.2g}): "
             + at_pow2(f["values"])]  # fmt: skip
    for ln in st["lines"]:
        lines.append(f"steps: {ln['step']} (max diff {ln['max_abs_diff_vs_stored']:.2g}): "
                     + at_pow2(ln["values"]))  # fmt: skip
    for p in h["problems"]:
        for who in ("pre", "final"):
            r = p[who]
            lines.append(f"hardest {p['name']} {who} ({r['sound']}/{r['tries']}): "
                         + ", ".join(f"k={k} {r['values'][k - 1]:.3f} [{r['lo_curve'][k - 1]:.3f}, "
                                     f"{r['hi_curve'][k - 1]:.3f}]"
                                     for k in K_TICKS if k <= r["tries"]))  # fmt: skip
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------- draw


def ramp(t: float) -> str:
    """Coral -> slate purple -> black for t = 0 ... 1 (earliest checkpoint lightest)."""
    return S.mix(CORAL, SLATE, t / 0.5) if t <= 0.5 else S.mix(SLATE, BLACK, (t - 0.5) / 0.5)


def beaded(ax: Any, vals: list[float], color: str, label: str | None = None, z: float = 3) -> Any:
    """A line with a small upward triangle at every integer k (Yue et al.'s beaded curves). The
    thin edge is a light tint of the line colour, not white: at large k hundreds of triangles
    overlap, and white edges would bleach the line there."""
    ks = list(range(1, len(vals) + 1))
    (line,) = ax.plot(ks, vals, color=color, linewidth=LW, marker="^", markersize=2.8,
                      markerfacecolor=color, markeredgecolor=S.mix(color, S.WHITE, 0.3),
                      markeredgewidth=0.3, label=label, zorder=z)  # fmt: skip
    return line


def band(ax: Any, ks: Sequence[float], lo: list[float], hi: list[float], color: str) -> None:
    ax.fill_between(list(ks), lo, hi, color=color, alpha=BAND_ALPHA, linewidth=0, zorder=1)


def yue_axes(ax: Any, title: str, *, xlabel: bool, ylabel: bool) -> None:
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, FuncFormatter, NullLocator

    ax.set_xscale("log", base=2)
    ax.set_xlim(0.82, 256 * 1.22)
    ax.xaxis.set_major_locator(FixedLocator(K_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{round(v)}"))
    ax.set_ylim(-0.04, 1.04)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.7)
    ax.grid(True, which="major", axis="both", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(which="major", direction="out", length=2.5)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
    if xlabel:
        ax.set_xlabel(r"Number of Samples $k$")
    if ylabel:
        ax.set_ylabel(r"Coverage (pass@$k$)")
    ax.set_title(title, loc="center", fontweight="bold", fontsize=S.FS_LABEL, pad=3.0)


def framed_legend(ax: Any, **kw: Any) -> None:
    leg = ax.legend(frameon=True, fancybox=True, framealpha=0.92, edgecolor="#bbbbbb",
                    borderpad=0.4, handlelength=1.6, **kw)  # fmt: skip
    leg.get_frame().set_linewidth(0.5)


def draw_curated(ax: Any, c: dict) -> None:
    b, f = c["base"], c["final"]
    band(ax, b["band"]["ks"], b["band"]["lo"], b["band"]["hi"], TEAL)
    band(ax, f["band"]["ks"], f["band"]["lo"], f["band"]["hi"], CORAL)
    beaded(ax, b["values"], TEAL, BASE_LABEL)
    beaded(ax, f["values"], CORAL, RL_LABEL, z=4)
    yue_axes(ax, f"{c['n_problems']} curated problems", xlabel=False, ylabel=True)
    framed_legend(ax, loc="lower right")


def draw_steps(ax: Any, c: dict, st: dict) -> None:
    beaded(ax, c["base"]["values"], TEAL, BASE_LABEL)
    lines = st["lines"]
    for i, ln in enumerate(lines):
        t = i / (len(lines) - 1) if len(lines) > 1 else 1.0
        lab = f"RL step {ln['step']:,}" + (" (final)" if i == len(lines) - 1 else "")
        beaded(ax, ln["values"], ramp(t), lab, z=3 + i)
    yue_axes(ax, "RL training steps", xlabel=False, ylabel=False)
    framed_legend(ax, loc="lower right", fontsize=S.FS_SMALL, labelspacing=0.2)


def draw_hardest(ax: Any, p: dict, *, ylabel: bool) -> None:
    for who, col, lab, z in (("pre", TEAL, BASE_LABEL, 3), ("final", CORAL, RL_LABEL, 4)):
        r = p[who]
        band(ax, range(1, len(r["values"]) + 1), r["lo_curve"], r["hi_curve"], col)
        beaded(ax, r["values"], col, lab, z=z)
    yue_axes(ax, f"Hardest {p['name']}: sound solutions", xlabel=True, ylabel=ylabel)


def pct1(v: float) -> str:
    """One decimal, and a plain 100% for a full share."""
    return "100%" if round(100 * v, 1) == 100 else f"{100 * v:.1f}%"


def pct_rate(v: float) -> str:
    return f"{100 * v:.1f}%" if v < 0.1 else f"{100 * v:.0f}%"


def and_list(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def beyond_text(counts: list[int], k_from: int, n: int) -> str:
    """'6 of the 9 problems for k = 33 to 64 and 7 for k = 65 to 256' (counts per k = 1, 2, ...)."""
    runs: list[list[int]] = []  # [first k, last k, count]
    for k in range(k_from + 1, len(counts) + 1):
        c = counts[k - 1]
        if runs and runs[-1][2] == c:
            runs[-1][1] = k
        else:
            runs.append([k, k, c])
    if not runs or all(r[2] == 0 for r in runs):
        return f"none of the {n} problems"
    parts = [f"{c}{f' of the {n} problems' if i == 0 else ''} for k = {a}"
             + (f" to {b}" if b > a else "") for i, (a, b, c) in enumerate(runs)]  # fmt: skip
    return and_list(parts)


def caption(x: dict) -> str:
    c, st, h = x["curated"], x["steps"], x["hardest"]
    b, f = c["base"], c["final"]
    k_rl = len(f["values"])
    steps = [f"{ln['step']:,}" for ln in st["lines"]]
    pa, pb = h["problems"]
    rl_tries = ", ".join(str(t) for t in st["tries_per_checkpoint"])
    return (
        f"Coverage (pass@k): the share of problems with at least one correct answer among k "
        f"tries, drawn in the layout of Yue et al. (2025), Figures 2 and 8. Base is Olmo 3 32B "
        f"before RL; RL is Olmo 3.1 32B checkpoints along RL training. "
        f"Top row: the {c['n_problems']} curated problems (chosen for a large one-try gain), "
        f"graded automatically by the final answer. The Base line uses {b['tries_min']} to "
        f"{b['tries_max']} tries per problem: a problem got no more tries once it had "
        f"{c['stop_after_correct']} correct answers not rejected by readers, and counts as solved "
        f"from then on, which beyond k = {k_rl} applies to "
        f"{beyond_text(b['counted_solved'], k_rl, c['n_problems'])}. RL lines use {rl_tries} "
        f"tries per problem and stop at k = {k_rl}. Left: Base against the final RL checkpoint "
        f"(step {f['step']:,}); in one try Base solves {pct1(b['values'][0])} of the problems and "
        f"RL {pct1(f['values'][0])}, within {k_rl} tries {pct1(b['values'][k_rl - 1])} and "
        f"{pct1(f['values'][k_rl - 1])}. Right: Base and the RL checkpoints at steps "
        f"{and_list(steps)} (darker = later), without bands. "
        f"Bottom row: the two hardest of these problems, counting only answers that blinded "
        f"readers judged a sound solution; each curve is 1 - (1 - r)^k for the per-try rate r of "
        f"sound solutions, and its band applies the same formula to the exact 95 % interval of r. "
        f"The per-try rate is {pct_rate(pa['pre']['value'])} on problem A and "
        f"{pct_rate(pb['pre']['value'])} on problem B for Base ({pa['pre']['sound']} and "
        f"{pb['pre']['sound']} sound solutions in {pa['pre']['tries']} tries) against "
        f"{pct_rate(pa['final']['value'])} and {pct_rate(pb['final']['value'])} for RL "
        f"({pa['final']['sound']} and {pb['final']['sound']} in {pa['final']['tries']}). "
        f"Unlike Yue et al., faint bands show 95 % intervals (top left: bootstrap over problems "
        f"at k = 1, 2, 4, ..., joined across k)."
    )


def draw(a: argparse.Namespace) -> int:
    x = json.loads(Path(a.inputs).read_text())
    with S.paper_style():
        fig = S.new_figure(S.FULL_W, 4.6)
        ax = fig.subplot_mosaic([["c", "s"], ["A", "B"]])
        draw_curated(ax["c"], x["curated"])
        draw_steps(ax["s"], x["curated"], x["steps"])
        pa, pb = x["hardest"]["problems"]
        draw_hardest(ax["A"], pa, ylabel=True)
        draw_hardest(ax["B"], pb, ylabel=False)
        paths = S.save(fig, Path(a.out))
        S.close(fig)
    cap = Path(a.out).parent / (Path(a.out).name + ".caption.txt")
    cap.write_text(caption(x) + "\n")
    print("wrote", *paths, cap)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="gather the plotted numbers into one JSON, checked")
    for k, p in DEFAULTS.items():
        c.add_argument(f"--{k.replace('_', '-')}", dest=k, type=Path, default=p)
    c.add_argument("--out", type=Path, default=DEFAULT_INPUTS)
    d = sub.add_parser("draw", help="draw the figure from that JSON only")
    d.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    d.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    try:
        return collect(a) if a.cmd == "collect" else draw(a)
    except (Refused, KeyError, json.JSONDecodeError) as err:
        print(f"refused: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
