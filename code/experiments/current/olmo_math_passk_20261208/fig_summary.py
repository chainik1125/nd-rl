"""Summary figure of the maths pass@k run: four plain panels for a reader with little context.

(a) 9 curated problems: share solved within 1, 4 and 16 tries (automatic grade) against the RL
    step, 0 = pre-RL model, with 95 % problem-bootstrap bands (analyze.py's curated.json);
(b) the two hardest curated problems ("problem A" = beyondaime_013, "problem B" = beyondaime_048):
    share of tries that blinded readers judged a sound solution, pre-RL (256 tries) against final
    (32 tries), exact 95 % intervals (readers_r4/sound_rates_two_problems.csv);
(c) 284 problems: one-try solve rate of both models at the token limit RL trained with and at twice
    that limit (cut answers continued), with the gain and its 95 % interval (benchmark.json and its
    extended-budget block);
(d) problems only one model solved in the 4-try screen, restricted to those whose screen solution
    readers judged sound: what the other model's retries found (two sound solutions / one / none),
    forward and reverse (reach_table.py's reach_table.json; the restricted reverse summary is not
    in that file and is computed here from its per-problem rows).

Two steps, so the figure is reproducible without the scratch data:

  python fig_summary.py collect [--curated ...] [--sound-rates ...] [--benchmark ...]
                                [--reach-table ...] [--out results/summary_inputs.json]
  python fig_summary.py draw [--inputs results/summary_inputs.json]
                             [--out <repo>/experiment-summaries/2026-12-09-olmo-math-passk/
                                    figures/fig_summary]

`collect` refuses (exit 2) a missing or inconsistent source; `draw` reads the JSON only and writes
<out>.pdf, .svg, .png and <out>.caption.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "code"))
from ndbench.figures import style as S  # noqa: E402

DATA = Path("/scratch/cowifornia/nd-rl/olmo_elicit/math_passk")
DEFAULTS = {
    "curated": DATA / "controller_rp-mp2/results/final_curated/curated.json",
    "sound_rates": DATA / "readers_r4/sound_rates_two_problems.csv",
    "benchmark": DATA / "controller_rp-mp2/results/benchmark_ext/benchmark.json",
    "reach_table": DATA / "reach_rp-mp2/hand/table_final/reach_table.json",
}
DEFAULT_INPUTS = HERE / "results" / "summary_inputs.json"
DEFAULT_OUT = (
    REPO / "experiment-summaries" / "2026-12-09-olmo-math-passk" / "figures" / "fig_summary"
)

KS = (1, 4, 16)
TWO_PROBLEMS = (("problem A", "beyondaime_013"), ("problem B", "beyondaime_048"))
LIMITS = (32768, 65536)  # the RL training limit and the extended budget (cut answers continued)
OUTCOMES = ("two", "one", "none", "unread")

OI = S.OKABE_ITO
PRE = S.variant(S.MODEL_STYLES["base"], "pre-RL model")
FINAL = S.variant(S.MODEL_STYLES["rl"], "final RL model")
#: k -> (colour, marker): hues not used for the two models elsewhere in this figure
K_STYLE = {1: (OI["orange"], "o"), 4: (OI["reddish_purple"], "s"), 16: (S.INK2, "D")}
GREEN = OI["bluish_green"]
OUTCOME_STYLE = {  # (label, face colour, text colour, hatch)
    "two": ("two sound solutions", GREEN, S.WHITE, None),
    "one": ("one", S.mix(GREEN, S.WHITE, 0.55), S.INK, None),
    "none": ("none", "#d4d4d4", S.INK, None),
    "unread": ("not yet read", S.WHITE, S.INK, "////"),
}


class Refused(ValueError):
    """A source is missing or does not hold what the figure needs."""


# ------------------------------------------------------------------------------------- collect


def _ci(d: dict) -> dict:
    return {"value": float(d["value"]), "lo": float(d["lo"]), "hi": float(d["hi"])}


def collect_curated(path: Path, variant: str) -> dict:
    res = json.loads(path.read_text())
    if variant not in res.get("variants", {}):
        raise Refused(f"{path}: no variant {variant!r} (has {sorted(res.get('variants', {}))})")
    v = res["variants"][variant]
    steps = sorted(int(s) for s in v["by_step"])
    by = {int(s): r for s, r in v["by_step"].items()}
    out: dict[str, Any] = {"variant": variant, "grade": v.get("grade"), "n_problems": v["n"],
                           "tries_per_checkpoint": res.get("n_draws"), "steps": steps,
                           "pids": v.get("pids", []), "by_k": {}}  # fmt: skip
    for k in KS:
        if any(f"pass@{k}" not in by[s] for s in steps):
            raise Refused(f"{path}: {variant} lacks pass@{k} at some step")
        out["by_k"][str(k)] = [_ci(by[s][f"pass@{k}"]) for s in steps]
    return out


def collect_two(path: Path) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for name, pid in TWO_PROBLEMS:
        got: dict[str, dict] = {}
        for r in rows:
            if r["pid"] != pid:
                continue
            m = re.search(r"\((pre-RL|final)\)", r["model"])
            if m is None:
                raise Refused(f"{path}: model {r['model']!r} is neither pre-RL nor final")
            who = "pre" if m.group(1) == "pre-RL" else "final"
            tries, sound = int(r["draws"]), int(r["sound"])
            pct = float(r["sound_per_draw_pct"])
            if abs(100 * sound / tries - pct) > 0.006:
                raise Refused(f"{path}: {pid} {who}: {sound}/{tries} is not {pct} %")
            got[who] = {"tries": tries, "sound": sound, "value": sound / tries,
                        "lo": float(r["ci95_low_pct"]) / 100,
                        "hi": float(r["ci95_high_pct"]) / 100}  # fmt: skip
        if set(got) != {"pre", "final"}:
            raise Refused(f"{path}: {pid} needs a pre-RL and a final row, has {sorted(got)}")
        out.append({"name": name, "pid": pid, **got})
    return {"interval": "exact (Clopper-Pearson) 95 %", "problems": out}


def collect_benchmark(path: Path) -> dict:
    b = json.loads(path.read_text())
    ext = b.get("extended")
    if not ext:
        raise Refused(f"{path}: no extended-budget block")
    label = ext.get("label", "")
    if "32,768" not in label or "65,536" not in label:
        raise Refused(f"{path}: extended block is not the 32,768 -> 65,536 budget: {label!r}")
    out = []
    for tokens, g in zip(LIMITS, (b["groups"]["all"], ext["groups"]["all"]), strict=True):
        out.append({"tokens": tokens, "n_problems": g["n"],
                    "pre": _ci(g["final_pass@1_pre"]), "final": _ci(g["final_pass@1_final"]),
                    "gain": _ci(g["final_pass@1_diff"])})  # fmt: skip
    if out[0]["n_problems"] != out[1]["n_problems"]:
        raise Refused(f"{path}: {out[0]['n_problems']} problems at the normal limit, "
                      f"{out[1]['n_problems']} at the extended one")  # fmt: skip
    return {"grade": "final answer (primary)", "interval": "95 % problem bootstrap",
            "extended_label": label, "coverage": ext.get("coverage"), "limits": out}  # fmt: skip


def outcome(status: str) -> str:
    """reach_table.py's status string -> two / one / none / unread."""
    if status.startswith("two sound in "):
        return "two"
    if status == "one sound, all read":
        return "one"
    if status == "no sound, all read" or status.startswith("no success in "):
        return "none"
    if status == "successes unread":
        return "unread"
    raise Refused(f"unknown reach status {status!r}")


def reach_counts(rows: list[dict]) -> dict:
    """Outcome counts over the problems whose screen solution readers judged sound."""
    keep = [r for r in rows if r["screen_sound"]]
    counts = dict.fromkeys(OUTCOMES, 0)
    for r in keep:
        counts[outcome(r["status"])] += 1
    return {"problems_in_set": len(rows), "problems": len(keep), "counts": counts,
            "max_tries": max((int(r["draws"]) for r in keep), default=0),
            "screen_tries": sorted({int(r["screen_draws"]) for r in rows}),
            "pids": [r["pid"] for r in keep]}  # fmt: skip


def collect_reach(path: Path) -> dict:
    t = json.loads(path.read_text())
    out: dict[str, Any] = {"restricted_to": "problems whose screen solution readers judged sound"}
    for d in ("forward", "reverse"):
        if not t.get(d):
            raise Refused(f"{path}: no {d} rows")
        out[d] = reach_counts(t[d]["rows"])
    ref = t["forward"].get("summary_screen_sound")
    if ref is not None:  # reach_table.py's own restricted forward summary must agree
        mine = {"two": 0, "one": 0, "none": 0, "unread": 0}
        for status, v in ref["status"].items():
            mine[outcome(status.replace("N", "0"))] += v["count"]
        if mine != out["forward"]["counts"]:
            raise Refused(f"{path}: forward counts {out['forward']['counts']} disagree with "
                          f"its summary_screen_sound {mine}")  # fmt: skip
    out["reverse"]["note"] = (
        "computed in fig_summary.py collect from the per-problem rows "
        "(reach_table.py writes the restricted summary for forward only)"
    )
    return out


def collect(a: argparse.Namespace) -> int:
    src = {k: Path(getattr(a, k)) for k in DEFAULTS}
    missing = [f"{k} ({p})" for k, p in src.items() if not p.is_file()]
    if missing:
        raise Refused("source file missing: " + "; ".join(missing))
    inputs = {
        "about": "Numbers behind fig_summary (maths pass@k run, Olmo 3 32B pre-RL vs RL "
        "checkpoints); written by fig_summary.py collect, drawn by fig_summary.py draw.",
        "sources": {k: str(p) for k, p in src.items()},
        "a_curated": collect_curated(src["curated"], a.variant),
        "b_two_hardest": collect_two(src["sound_rates"]),
        "c_benchmark": collect_benchmark(src["benchmark"]),
        "d_reach": collect_reach(src["reach_table"]),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(inputs, indent=1) + "\n")
    print(f"wrote {a.out}")
    print(describe(inputs))
    return 0


def describe(x: dict) -> str:
    """The numbers per panel, as a plain check list."""
    pc = lambda v: f"{100 * v:.1f}"  # noqa: E731
    a = x["a_curated"]
    lines = [f"(a) {a['n_problems']} problems, steps {a['steps']}"]
    for k, pts in a["by_k"].items():
        lines.append(f"    within {k}: " + ", ".join(
            f"{pc(p['value'])} [{pc(p['lo'])}, {pc(p['hi'])}]" for p in pts))  # fmt: skip
    for p in x["b_two_hardest"]["problems"]:
        lines.append(f"(b) {p['name']} ({p['pid']}): " + "; ".join(
            f"{w} {p[w]['sound']}/{p[w]['tries']} = {pc(p[w]['value'])} "
            f"[{pc(p[w]['lo'])}, {pc(p[w]['hi'])}]" for w in ("pre", "final")))  # fmt: skip
    for lim in x["c_benchmark"]["limits"]:
        lines.append(f"(c) {lim['tokens']} tokens, n = {lim['n_problems']}: " + "; ".join(
            f"{w} {pc(lim[w]['value'])} [{pc(lim[w]['lo'])}, {pc(lim[w]['hi'])}]"
            for w in ("pre", "final", "gain")))  # fmt: skip
    for d in ("forward", "reverse"):
        r = x["d_reach"][d]
        lines.append(f"(d) {d}: {r['problems']} of {r['problems_in_set']} problems, "
                     f"{r['counts']}, up to {r['max_tries']} tries")  # fmt: skip
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------- draw


def pct_text(v: float) -> str:
    return f"{100 * v:.1f}%" if v < 0.1 else f"{100 * v:.0f}%"


def step_labels(steps: list[int]) -> list[str]:
    """Thousands separators; drop a label that would touch its left neighbour (0 and 100)."""
    shown, last, span = [], None, (max(steps) - min(steps)) or 1
    for s in steps:
        ok = last is None or s - last >= 0.15 * span
        shown.append(f"{s:,}" if ok else "")
        last = s if ok else last
    return shown


def draw_a(ax: Any, a: dict) -> None:
    steps = a["steps"]
    for k, pts in a["by_k"].items():
        col, mk = K_STYLE.get(int(k), (S.REF, "o"))
        ax.fill_between(steps, [p["lo"] for p in pts], [p["hi"] for p in pts], color=col,
                        alpha=S.BAND_ALPHA, linewidth=0)  # fmt: skip
        ax.plot(steps, [p["value"] for p in pts], color=col, marker=mk, markersize=3.4,
                markeredgecolor=S.WHITE, markeredgewidth=0.5, linewidth=1.2,
                label="within 1 try" if k == "1" else f"within {k} tries")  # fmt: skip
    ax.set_xticks(steps, step_labels(steps))
    ax.set_xlim(min(steps) - 0.04 * max(steps), max(steps) * 1.04)
    ax.set_ylim(0, 1.02)
    S.pct_axis(ax, "y")
    S.light_grid(ax, "y")
    ax.set_xlabel("RL step (0 = pre-RL model)")
    ax.set_ylabel("share of problems solved")
    ax.legend(loc="lower right")
    S.panel_title(ax, "a", f"{a['n_problems']} curated problems: solved within k tries")


def draw_b(ax: Any, b: dict) -> None:
    from matplotlib.ticker import FixedLocator, NullFormatter

    off = 0.2
    ticks, labels = [], []
    for j, p in enumerate(b["problems"]):
        for who, st, dx in (("pre", PRE, -off), ("final", FINAL, off)):
            r = p[who]
            x = j + dx
            ax.errorbar([x], [r["value"]], yerr=[[r["value"] - r["lo"]], [r["hi"] - r["value"]]],
                        color=S.INK2, elinewidth=0.8, capsize=2.0, linestyle="none",
                        zorder=2)  # fmt: skip
            ax.plot([x], [r["value"]], linestyle="none", zorder=3, **st.marker_kw(5.0))
            ax.annotate(pct_text(r["value"]), (x, r["value"]), textcoords="offset points",
                        xytext=(4.5, 0), ha="left", va="center", fontsize=S.FS_TICK)  # fmt: skip
            ticks.append(x)
            labels.append("pre-RL" if who == "pre" else "final")
        ax.text(j, 0.97, p["name"], ha="center", va="top", fontsize=S.FS_TICK,
                transform=ax.get_xaxis_transform())  # fmt: skip
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 1.6)
    ax.yaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1, 1.0]))
    ax.yaxis.set_major_formatter(lambda v, _p: f"{100 * v:g}%")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ticks, labels)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(b["problems"]) - 0.35)
    S.light_grid(ax, "y")
    tries = {w: ", ".join(sorted({str(p[w]["tries"]) for p in b["problems"]}, key=int))
             for w in ("pre", "final")}  # fmt: skip
    ax.set_xlabel(f"tries per problem: pre-RL {tries['pre']}, final {tries['final']}")
    ax.set_ylabel("tries judged a sound solution")
    S.panel_title(ax, "b", "The two hardest: sound solutions per try")


def draw_c(ax: Any, c: dict) -> None:
    w, off = 0.34, 0.19
    top = 0.0
    for j, lim in enumerate(c["limits"]):
        for who, st, dx in (("pre", PRE, -off), ("final", FINAL, off)):
            r = lim[who]
            ax.bar([j + dx], [r["value"]], width=w, zorder=2, **st.bar_kw())
            ax.errorbar([j + dx], [r["value"]],
                        yerr=[[r["value"] - r["lo"]], [r["hi"] - r["value"]]], color=S.INK2,
                        elinewidth=0.8, capsize=2.0, linestyle="none", zorder=3)  # fmt: skip
            top = max(top, r["hi"])
        g = lim["gain"]
        ax.text(j, max(lim["pre"]["hi"], lim["final"]["hi"]) + 0.03,
                f"+{100 * g['value']:.1f} points\n[{100 * g['lo']:.1f}, {100 * g['hi']:.1f}]",
                ha="center", va="bottom", fontsize=S.FS_TICK)  # fmt: skip
    names = {32768: "limit used\nin RL", 65536: "cut answers\ncontinued"}
    ax.set_xticks(range(len(c["limits"])),
                  [f"{lim['tokens']:,} tokens\n({names.get(lim['tokens'], 'token limit')})"
                   for lim in c["limits"]])  # fmt: skip
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(c["limits"]) - 0.45)
    ax.set_ylim(0, max(0.8, top + 0.3))
    S.pct_axis(ax, "y")
    S.light_grid(ax, "y")
    ax.set_ylabel("solved in one try")
    handles = S.legend_handles([PRE, FINAL], kind="bar")
    ax.legend(handles=handles, loc="upper left")
    n = c["limits"][0]["n_problems"]
    S.panel_title(ax, "c", f"{n} problems: one try, two token limits")


def draw_d(ax: Any, d: dict) -> None:
    from matplotlib.patches import Patch

    bars = (
        ("forward", r"only the final model solved it $\rightarrow$ pre-RL model retries"),
        ("reverse", r"only the pre-RL model solved it $\rightarrow$ final model retries"),
    )
    used = [k for k in OUTCOMES if any(d[n]["counts"][k] for n, _ in bars) or k != "unread"]
    h = 0.36
    for y, (name, text) in zip((1.0, 0.0), bars, strict=True):
        r = d[name]
        n, left = r["problems"], 0.0
        for k in used:
            cnt = r["counts"][k]
            if not cnt:
                continue
            lab, face, ink, hatch = OUTCOME_STYLE[k]
            share = cnt / n
            ax.barh([y], [share], left=left, height=h, color=face, hatch=hatch,
                    edgecolor=S.WHITE if hatch is None else S.REF, linewidth=0.8,
                    zorder=2)  # fmt: skip
            ax.text(left + share / 2, y, str(cnt), ha="center", va="center",
                    fontsize=S.FS_TICK, color=ink, zorder=3)  # fmt: skip
            left += share
        ax.text(0, y + h / 2 + 0.07, f"{text} ({n})", ha="left", va="bottom",
                fontsize=S.FS_TICK)  # fmt: skip
    ax.set_ylim(-0.3, 1.78)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1)
    S.pct_axis(ax, "x")
    ax.set_xlabel("share of problems")
    handles = [Patch(facecolor=OUTCOME_STYLE[k][1], hatch=OUTCOME_STYLE[k][3],
                     edgecolor=S.REF if OUTCOME_STYLE[k][3] else OUTCOME_STYLE[k][1],
                     linewidth=0.5, label=OUTCOME_STYLE[k][0]) for k in used]  # fmt: skip
    ax.legend(handles=handles, loc="upper left", ncols=len(handles), handlelength=1.2,
              columnspacing=0.9, bbox_to_anchor=(0.0, 1.02))  # fmt: skip
    f, rv = d["forward"], d["reverse"]
    note = ("Only problems whose screen solution readers judged sound\n"
            f"({f['problems']} of {f['problems_in_set']} and {rv['problems']} of "
            f"{rv['problems_in_set']}). Retries: up to {max(f['max_tries'], rv['max_tries'])} "
            "tries per problem,\nstopping early after 4 successes.")  # fmt: skip
    ax.annotate(note, (0, 0), xycoords="axes fraction", xytext=(0, -27),
                textcoords="offset points", ha="left", va="top", fontsize=S.FS_SMALL,
                color=S.INK2)  # fmt: skip
    tries = sorted(set(f["screen_tries"]) | set(rv["screen_tries"]))
    screen = f"{tries[0]}-try" if len(tries) == 1 else "short"
    S.panel_title(ax, "d", f"Problems only one model solved in a {screen} screen")


def caption(x: dict) -> str:
    a, b, c, d = x["a_curated"], x["b_two_hardest"], x["c_benchmark"], x["d_reach"]
    k1, k16 = a["by_k"]["1"], a["by_k"]["16"]
    pa, pb = b["problems"]
    lo, hi = c["limits"]
    f, r = d["forward"], d["reverse"]
    return (
        f"Olmo 3 32B before RL (pre-RL model) and after RL (final RL model; panel a also shows "
        f"five checkpoints in between) answering hard competition maths problems many times "
        f"each; bands and error bars are 95 % intervals. "
        f"(a) On {a['n_problems']} curated problems chosen for large one-try gains, the share "
        f"solved within one try rose from {pct_text(k1[0]['value'])} to "
        f"{pct_text(k1[-1]['value'])}, but within 16 tries it was already "
        f"{pct_text(k16[0]['value'])} before RL; (b) on the two hardest, blinded readers judged "
        f"{pct_text(pa['pre']['value'])} and {pct_text(pb['pre']['value'])} of pre-RL tries a "
        f"sound solution against {pct_text(pa['final']['value'])} and "
        f"{pct_text(pb['final']['value'])} of final tries; (c) on all {lo['n_problems']} "
        f"problems RL added {100 * lo['gain']['value']:.1f} points to the one-try solve rate at "
        f"the {lo['tokens']:,}-token limit used in RL and {100 * hi['gain']['value']:.1f} points "
        f"at {hi['tokens']:,} tokens. "
        f"(d) Of the problems only the final model solved in a short screen (with a solution "
        f"readers judged sound), the pre-RL model found two sound solutions to "
        f"{f['counts']['two']} of {f['problems']} in up to {f['max_tries']} retries; in the other "
        f"direction the final model did so for {r['counts']['two']} of {r['problems']}."
    )


def draw(a: argparse.Namespace) -> int:
    x = json.loads(Path(a.inputs).read_text())
    with S.paper_style():
        fig = S.new_figure(S.FULL_W, 5.0)
        ax = fig.subplot_mosaic([["a", "b"], ["c", "d"]],
                                gridspec_kw={"width_ratios": [0.86, 1.14]})  # fmt: skip
        draw_a(ax["a"], x["a_curated"])
        draw_b(ax["b"], x["b_two_hardest"])
        draw_c(ax["c"], x["c_benchmark"])
        draw_d(ax["d"], x["d_reach"])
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
    c = sub.add_parser("collect", help="gather the panel numbers into one small JSON")
    for k, p in DEFAULTS.items():
        c.add_argument(f"--{k.replace('_', '-')}", dest=k, type=Path, default=p)
    c.add_argument("--variant", default="final/all")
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
