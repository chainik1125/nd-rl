"""pass@k of the maths run against the RL checkpoint, in the layout of Dan's AIME figure
(aime_rl_curve): x = RL step, y = share of problems solved, one line per pass@k for
k = 1, 2, 4, ..., 256, value labels at the left end of each line and "pass@k value" at the right.

Two panels:
  left "9 curated problems" (automatic final-answer grade): x = RL step (0 = pre-RL model, then
      100, 500, 750, 1100, 1600, 2300). Step 0 is the pre-RL model's curve over all its tries
      (`curated.base.values`); the RL checkpoints have 32 tries per problem (`steps.lines`), so for
      k > 32 their value is 1.00 only because every problem has a correct answer within the 32
      tries; the script refuses (exit 2) a checkpoint where that does not hold. Faint bands on
      pass@1 and pass@8: 95 % problem bootstrap recomputed with analyze.py's helpers and seed, in
      the problem order analyze.py used, and checked against the stored intervals (the inputs
      JSON for step 0 and 2300, analyze.py's curated.json for every RL checkpoint) to 1e-9;
  right "Two hardest: sound solutions only": pre-RL and final model only (the middle checkpoints
      have no reader labels). Mean over problems A and B of 1 - (1 - r)^k for the per-try rate r
      of tries that blinded readers judged a sound solution; for the final model above its 32
      tries, the same formula. No bands.

  python fig_passk_by_step.py [--inputs results/passk_yue_inputs.json]
                              [--stored-bands results/curated_final.json]
                              [--out-dir <repo>/experiment-summaries/2026-12-09-olmo-math-passk/
                                         figures]

`--inputs` is the JSON written by `fig_passk_yue.py collect`; `--stored-bands` is analyze.py's
curated.json (results/curated_final.json is the committed, byte-identical copy): the inputs JSON
lists the problems sorted by name, but analyze.py resampled them in this file's order, and the
bootstrap intervals only reproduce in that order. Writes fig_passk_by_step.pdf, .svg, .png and
fig_passk_by_step.caption.txt. Labels are placed after a layout pass from their measured sizes
(minimum gap, thin leader when moved); the script refuses if labels would still overlap.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
import fig_passk_yue as Y  # noqa: E402  (puts <repo>/code on sys.path for the style module)
from fig_summary import Refused  # noqa: E402

from ndbench.figures import style as S  # noqa: E402

DEFAULT_INPUTS = HERE / "results" / "passk_yue_inputs.json"
DEFAULT_STORED = HERE / "results" / "curated_final.json"
DEFAULT_OUT_DIR = Y.DEFAULT_OUT.parent
NAME = "fig_passk_by_step"
TOL = Y.TOL

K_LINES = tuple(2**i for i in range(9))  # 1 ... 256
BAND_KS = (1, 8)
CMAP, CMAP_TOP = "viridis", 0.85  # k = 1 at 0.0 (darkest) ... k = 256 at 0.85
LW, LW_BAND = 1.0, 1.6
MARKER = 3.4
Y_TOP = 1.04
LABEL_FS = S.FS_TICK
DX_PT = 6.5  # label offset from the line end (room for a leader)
LEADER_MIN = 0.3  # draw a leader when a label moved by more than this share of its height
PAD_PT = 1.0  # minimum vertical gap between labels
ROOM_PT = {"left": 6.0, "right": 2.0}  # between a label and the axes edge (y tick labels: left)
# Lines whose end values read the same (two decimals) share one label; so do lines within this
# distance of the highest line of a bunch (only where the narrow panel has no room for more).
MERGE_TOL = {"left_start": 0.0, "left_end": 0.0, "right_start": 0.0, "right_end": 0.05}


# ------------------------------------------------------------------------------------- numbers


def left_lines(x: dict) -> dict:
    """The left panel's lines: step 0 from the pre-RL curve, each RL step from its own curve;
    above an RL checkpoint's tries, 1.0 when (and only when) every problem was solved within
    them."""
    c, st = x["curated"], x["steps"]
    base = c["base"]["values"]
    if len(base) < max(K_LINES):
        raise Refused(f"the pre-RL curve ends at k = {len(base)}, the figure needs {max(K_LINES)}")
    lines = st["lines"]
    if not lines:
        raise Refused("no RL checkpoint in the inputs")
    if lines[-1]["step"] != c["final"]["step"] or lines[-1]["values"] != c["final"]["values"]:
        raise Refused(f"the last checkpoint line (step {lines[-1]['step']}) differs from the "
                      f"final model's curve (step {c['final']['step']})")  # fmt: skip
    steps = [0] + [ln["step"] for ln in lines]
    by_k: dict[int, list[float]] = {k: [base[k - 1]] for k in K_LINES}
    filled: dict[int, list[int]] = {}  # step -> the k set to 1.0 above the tries
    for ln in lines:
        vals, n = ln["values"], len(ln["values"])
        above = [k for k in K_LINES if k > n]
        if above:
            unsolved = [i for i, cnt in enumerate(ln["correct"]) if cnt == 0]
            if unsolved or vals[-1] != 1.0:
                raise Refused(f"step {ln['step']}: {len(unsolved)} problem(s) without a correct "
                              f"answer in {n} tries (pass@{n} = {vals[-1]:.4f}), so pass@k for "
                              f"k = {above} is not known; refusing to draw it")  # fmt: skip
            filled[ln["step"]] = above
        for k in K_LINES:
            by_k[k].append(vals[k - 1] if k <= n else 1.0)
    return {"steps": steps, "by_k": by_k, "filled_above_tries": filled}


def bootstrap_order(stored: dict, path: Path, pids: Sequence[str]) -> list[int]:
    """Positions (in the inputs' sorted problem list) in the order analyze.py resampled."""
    order = Y._variant(stored, path)["pids"]
    if sorted(order) != sorted(pids):
        raise Refused(f"{path} covers {sorted(order)}, the inputs cover {sorted(pids)}")
    return [list(pids).index(p) for p in order]


def _check(got: dict, lo: float, hi: float, what: str) -> float:
    d = max(abs(got["lo"] - lo), abs(got["hi"] - hi))
    if d > TOL:
        raise Refused(f"{what}: the recomputed 95 % interval [{got['lo']:.6f}, {got['hi']:.6f}] "
                      f"differs from the stored [{lo:.6f}, {hi:.6f}] by {d:.3g}")  # fmt: skip
    return d


def left_bands(x: dict, stored: dict, stored_path: Path) -> dict:
    """95 % problem-bootstrap intervals of pass@1 and pass@8 at every step of the left panel, from
    analyze.passk_conv with analyze.boot_index's default seed and resample count (as analyze.py's
    yue_pre and curve used them), each checked against the stored interval."""
    c, lines = x["curated"], x["steps"]["lines"]
    order = bootstrap_order(stored, stored_path, c["pids"])
    idx = A.boot_index(len(order))
    b = c["base"]
    per_step = [{i: (b["tries"][i], b["correct"][i], b["stopped"][i]) for i in order}]
    per_step += [{i: (ln["tries"][i], ln["correct"][i], False) for i in order} for ln in lines]
    pts = [A.passk_conv(per, BAND_KS, idx)["points"] for per in per_step]
    if any(set(p) != set(BAND_KS) for p in pts):
        raise Refused(f"pass@k for k = {list(BAND_KS)} is not defined at every step")
    worst = 0.0
    by_step = Y._variant(stored, stored_path)["by_step"]
    for k in BAND_KS:
        for who, p in (("base", pts[0]), ("final", pts[-1])):
            band = c[who]["band"]
            j = band["ks"].index(k)
            worst = max(worst, _check(p[k], band["lo"][j], band["hi"][j],
                                      f"{who} pass@{k} (inputs JSON)"))  # fmt: skip
        for ln, p in zip(lines, pts[1:], strict=True):
            row = by_step.get(str(ln["step"]), {}).get(f"pass@{k}")
            if row is None:
                raise Refused(f"{stored_path}: no stored pass@{k} at step {ln['step']}")
            what = f"step {ln['step']} pass@{k} ({stored_path.name})"
            worst = max(worst, _check(p[k], row["lo"], row["hi"], what))
    for k in BAND_KS:  # the bootstrap's point estimate is the plotted value
        for p, ln in zip(pts, [b, *lines], strict=True):
            if abs(p[k]["value"] - ln["values"][k - 1]) > TOL:
                raise Refused(f"pass@{k}: bootstrap mean {p[k]['value']} is not the line value")
    return {"by_k": {k: {"lo": [p[k]["lo"] for p in pts], "hi": [p[k]["hi"] for p in pts]}
                     for k in BAND_KS},
            "resamples": int(idx.shape[0]), "max_abs_diff_vs_stored": worst}  # fmt: skip


def right_lines(x: dict) -> dict:
    """Mean over the two hardest problems of the chance of at least one sound solution within k
    tries: [pre-RL, final] per k; above the final model's tries, 1 - (1 - r)^k."""
    probs = x["hardest"]["problems"]

    def at(r: dict, k: int) -> float:
        return r["values"][k - 1] if k <= len(r["values"]) else Y.within_k_dense(r["value"], k)[-1]

    if any(len(p["pre"]["values"]) < max(K_LINES) for p in probs):
        raise Refused(f"a pre-RL sound-solution curve ends before k = {max(K_LINES)}")
    by_k = {k: [sum(at(p[w], k) for p in probs) / len(probs) for w in ("pre", "final")]
            for k in K_LINES}  # fmt: skip
    return {"by_k": by_k, "final_tries": [len(p["final"]["values"]) for p in probs]}


# ------------------------------------------------------------------------------------- labels


def spread(targets: Sequence[float], heights: Sequence[float], lo: float, hi: float,
           pad: float = 0.0) -> list[float]:  # fmt: skip
    """Label centres as close as possible to `targets` (least squares) such that labels adjacent
    in target order are at least (h_i + h_j) / 2 + pad apart and every label lies in [lo, hi].
    Isotonic regression (pool adjacent violators) of target minus cumulative offset, clipped to
    the bounds; refuses if the labels cannot fit. Returns centres in the input order."""
    n = len(targets)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: (targets[i], i))
    off = [0.0]
    for a, b in zip(order, order[1:], strict=False):
        off.append(off[-1] + (heights[a] + heights[b]) / 2 + pad)
    blocks: list[list[float]] = []  # [sum, count]
    for j, i in enumerate(order):
        blocks.append([targets[i] - off[j], 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, cnt = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += cnt
    z = [s / cnt for s, cnt in blocks for _ in range(int(cnt))]
    z_lo, z_hi = lo + heights[order[0]] / 2, hi - heights[order[-1]] / 2 - off[-1]
    if z_lo > z_hi + 1e-12:
        need = off[-1] + (heights[order[0]] + heights[order[-1]]) / 2
        raise Refused(f"{n} labels need {need:.3g} of height, only {hi - lo:.3g} is free")
    out = [0.0] * n
    for j, i in enumerate(order):
        out[i] = min(max(z[j], z_lo), z_hi) + off[j]
    return out


def groups_at(values: dict[int, float], tol: float) -> list[list[int]]:
    """Lines grouped from the top: a line joins the bunch above it when its value reads the same
    to two decimals as that bunch's highest value or lies within `tol` of it. Each group is a list
    of k (ascending), top group first."""
    out: list[list[int]] = []
    for k in sorted(values, key=lambda k: (-values[k], -k)):
        top = values[out[-1][0]] if out else None
        if top is not None and (f"{top:.2f}" == f"{values[k]:.2f}" or top - values[k] <= tol):
            out[-1].append(k)
        else:
            out.append([k])
    groups = [sorted(g) for g in out]
    for g in groups:  # pass@k grows with k, so a bunch is a run of consecutive k
        i = K_LINES.index(g[0]) if g[0] in K_LINES else -1
        if i < 0 or list(K_LINES[i : i + len(g)]) != g:
            raise Refused(f"lines {g} bunch together but are not consecutive in k")
    return groups


def value_text(vals: Sequence[float]) -> str:
    lo, hi = f"{min(vals):.2f}", f"{max(vals):.2f}"
    return lo if lo == hi else f"{lo} to {hi}"


def label_text(ks: Sequence[int], vals: Sequence[float], *, with_k: bool, wrap: bool) -> str:
    """'0.30', 'pass@1  0.57', 'pass@32 to 256  1.00' (or name and value on two lines)."""
    v = value_text(vals)
    if not with_k:
        return v
    name = f"pass@{ks[0]}" if len(ks) == 1 else f"pass@{ks[0]} to {ks[-1]}"
    sep = "\n" if wrap and len(ks) > 1 else "  "
    return name + sep + v


def end_labels(values: dict[int, float], tol: float, *, with_k: bool,
               wrap: bool = False) -> list[dict]:  # fmt: skip
    """One label per bunch of lines at one end: text, the lines it names and their mean value."""
    out = []
    for g in groups_at(values, tol):
        vals = [values[k] for k in g]
        out.append({"ks": g, "values": vals, "target": sum(vals) / len(vals),
                    "text": label_text(g, vals, with_k=with_k, wrap=wrap)})  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------- draw


def k_color(k: int) -> str:
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    t = CMAP_TOP * math.log2(k) / math.log2(max(K_LINES))
    return to_hex(colormaps[CMAP](t))


def frac_axis(ax: Any) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter

    ax.set_ylim(0, Y_TOP)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: "0" if v == 0 else f"{v:.2f}"))
    S.light_grid(ax, "y")


def plot_lines(ax: Any, xs: Sequence[float], by_k: dict[int, list[float]]) -> None:
    for i, k in enumerate(sorted(by_k, reverse=True)):  # darker, low-k lines on top
        thick = k in BAND_KS
        ax.plot(xs, by_k[k], color=k_color(k), linewidth=LW_BAND if thick else LW, marker="o",
                markersize=MARKER + (0.4 if thick else 0.0), markeredgecolor=S.WHITE,
                markeredgewidth=0.5, zorder=3 + i, clip_on=False)  # fmt: skip


def add_end(ax: Any, x: float, side: str, labels: list[dict]) -> dict:
    """Create the label artists at one end of the lines (positions set later by `fit`)."""
    from matplotlib.transforms import offset_copy

    sign = 1 if side == "right" else -1
    trans = offset_copy(ax.transData, fig=ax.figure, x=sign * DX_PT, y=0, units="points")
    arts = []
    for lab in labels:
        ann = ax.annotate(lab["text"], xy=(x, lab["target"]), xycoords="data",
                          xytext=(x, lab["target"]), textcoords=trans,
                          ha="left" if side == "right" else "right", va="center",
                          fontsize=LABEL_FS, color=S.INK, linespacing=1.0, annotation_clip=False,
                          arrowprops={"arrowstyle": "-", "color": S.INK2, "linewidth": 0.4,
                                      "shrinkA": 0.8, "shrinkB": MARKER / 2 + 1.3,
                                      "relpos": (0.0 if side == "right" else 1.0, 0.5)},
                          zorder=30)  # fmt: skip
        ann.set_in_layout(False)
        arts.append(ann)
    return {"ax": ax, "x": x, "side": side, "labels": labels, "arts": arts}


def _text_box(art: Any, renderer: Any) -> Any:
    from matplotlib.text import Text

    return Text.get_window_extent(art, renderer)


def fit(fig: Any, ends: list[dict], x_ranges: dict[Any, tuple[float, float]]) -> None:
    """After a layout pass: widen each axes' x-limits just enough for its end labels, then place
    the labels of each end without overlap (leader shown when a label moved)."""
    fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    px_pt = fig.dpi / 72.0
    for ax, (x0, x1) in x_ranges.items():
        room = {"left": 0.0, "right": 0.0}
        for e in ends:
            if e["ax"] is ax:
                w = max(_text_box(a, r).width for a in e["arts"])
                room[e["side"]] = max(room[e["side"]], w + (DX_PT + ROOM_PT[e["side"]]) * px_pt)
        width = ax.get_window_extent(r).width
        scale = (width - room["left"] - room["right"]) / (x1 - x0)
        if scale <= 0:
            raise Refused("the end labels leave no room for the lines")
        ax.set_xlim(x0 - room["left"] / scale, x1 + room["right"] / scale)
    fig.draw_without_rendering()
    for e in ends:
        ax = e["ax"]
        lo, hi = ax.get_ylim()
        per_px = (hi - lo) / ax.get_window_extent(r).height
        heights = [_text_box(a, r).height * per_px for a in e["arts"]]
        targets = [lab["target"] for lab in e["labels"]]
        ys = spread(targets, heights, lo, hi, PAD_PT * px_pt * per_px)
        for a, lab, y, h in zip(e["arts"], e["labels"], ys, heights, strict=True):
            a.xyann = (e["x"], y)
            a.arrow_patch.set_visible(abs(y - lab["target"]) > LEADER_MIN * h)


def prune_ticks(fig: Any, ax: Any, ticks: Sequence[float], texts: Sequence[str]) -> list[str]:
    """Drop tick labels that would touch the last kept label to their left (0 and 100)."""
    ax.set_xticks(list(ticks), list(texts))
    fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    keep, last = [], None
    for lab, text in zip(ax.get_xticklabels(), texts, strict=True):
        bb = lab.get_window_extent(r)
        if last is None or bb.x0 >= last.x1 + 2 * fig.dpi / 72.0:
            keep.append(text)
            last = bb
        else:
            keep.append("")
    ax.set_xticks(list(ticks), keep)
    return keep


def check_layout(fig: Any, ends: list[dict], x_ranges: dict[Any, tuple[float, float]]) -> None:
    """Refuse a figure whose labels overlap each other, the lines, a title or tick label, or leave
    the figure."""
    fig.draw_without_rendering()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    others = [t.get_window_extent(r) for ax in x_ranges
              for t in (ax.title, *ax.get_xticklabels(), *ax.get_yticklabels())
              if t.get_visible() and t.get_text()]  # fmt: skip
    for ax, (x0, x1) in x_ranges.items():
        boxes = [(_text_box(a, r), e, a.get_text()) for e in ends if e["ax"] is ax
                 for a in e["arts"]]  # fmt: skip
        px0, px1 = (ax.transData.transform((v, 0))[0] for v in (x0, x1))
        for i, (bb, e, text) in enumerate(boxes):
            if bb.x0 < fb.x0 or bb.x1 > fb.x1 or bb.y0 < fb.y0 or bb.y1 > fb.y1:
                raise Refused(f"label {text!r} leaves the figure")
            if (e["side"] == "right" and bb.x0 <= px1) or (e["side"] == "left" and bb.x1 >= px0):
                raise Refused(f"label {text!r} crosses the lines")
            if any(bb.overlaps(o) for o in others):
                raise Refused(f"label {text!r} overlaps a title or tick label")
            for bb2, _, text2 in boxes[i + 1 :]:
                if bb.overlaps(bb2):
                    raise Refused(f"labels {text!r} and {text2!r} overlap")


def draw_left(ax: Any, n: int, steps: list[int], ll: dict, bands: dict) -> dict:
    for k in BAND_KS:
        ax.fill_between(steps, bands["by_k"][k]["lo"], bands["by_k"][k]["hi"], color=k_color(k),
                        alpha=S.BAND_ALPHA, linewidth=0, zorder=1)  # fmt: skip
    plot_lines(ax, steps, ll["by_k"])
    frac_axis(ax)
    ax.set_xlabel("RL step (0 = pre-RL model)")
    ax.set_ylabel("share of problems solved")
    S.panel_title(ax, None, f"{n} curated problems")
    start = end_labels({k: v[0] for k, v in ll["by_k"].items()}, MERGE_TOL["left_start"],
                       with_k=False)  # fmt: skip
    end = end_labels({k: v[-1] for k, v in ll["by_k"].items()}, MERGE_TOL["left_end"],
                     with_k=True)  # fmt: skip
    return {"start": start, "end": end}


def draw_right(ax: Any, rl: dict, tries: dict[str, str]) -> dict:
    plot_lines(ax, [0, 1], rl["by_k"])
    frac_axis(ax)
    ax.set_xticks([0, 1], ["pre-RL", "final"])
    ax.set_xlabel(f"tries per problem: pre-RL {tries['pre']}, final {tries['final']}")
    S.panel_title(ax, None, "Two hardest: sound solutions only")
    start = end_labels({k: v[0] for k, v in rl["by_k"].items()}, MERGE_TOL["right_start"],
                       with_k=True)  # fmt: skip
    end = end_labels({k: v[-1] for k, v in rl["by_k"].items()}, MERGE_TOL["right_end"],
                     with_k=True, wrap=True)  # fmt: skip
    return {"start": start, "end": end}


def render(x: dict, ll: dict, bands: dict, rl: dict, out: Path) -> tuple[list[Path], dict]:
    probs = x["hardest"]["problems"]
    tries = {w: ", ".join(sorted({str(p[w]["tries"]) for p in probs}, key=int))
             for w in ("pre", "final")}  # fmt: skip
    steps = ll["steps"]
    with S.paper_style():
        fig = S.new_figure(S.FULL_W, 3.1)
        axl, axr = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.7, 1.0]})
        left = draw_left(axl, x["curated"]["n_problems"], steps, ll, bands)
        right = draw_right(axr, rl, tries)
        axr.tick_params(axis="y", labelleft=False)
        ends = [add_end(axl, steps[0], "left", left["start"]),
                add_end(axl, steps[-1], "right", left["end"]),
                add_end(axr, 0, "left", right["start"]),
                add_end(axr, 1, "right", right["end"])]  # fmt: skip
        x_ranges = {axl: (float(steps[0]), float(steps[-1])), axr: (0.0, 1.0)}
        shown: list[str] = []
        for _ in range(3):  # the layout settles after the limits and tick labels change
            fit(fig, ends, x_ranges)
            shown = prune_ticks(fig, axl, steps, [f"{s:,}" for s in steps])
        fit(fig, ends, x_ranges)
        check_layout(fig, ends, x_ranges)
        paths = S.save(fig, out)
        S.close(fig)
    return paths, {"left": left, "right": right, "step_ticks": shown}


# ------------------------------------------------------------------------------------- caption


def frac(v: float) -> str:
    """Two decimals; two significant digits below 0.1 (0.031, 0.0078)."""
    return f"{v:.2g}" if v < 0.1 else f"{v:.2f}"


def caption(x: dict, ll: dict, bands: dict, rl: dict) -> str:
    c, st, h = x["curated"], x["steps"], x["hardest"]
    b = c["base"]
    n = c["n_problems"]
    rl_tries = Y.and_list([str(t) for t in st["tries_per_checkpoint"]])
    steps = Y.and_list([f"{s:,}" for s in ll["steps"][1:]])
    filled = sorted({k for ks in ll["filled_above_tries"].values() for k in ks})
    pa, pb = h["problems"]

    def rate(r: dict) -> str:
        ci = f"{frac(r['lo'])} to {frac(r['hi'])}"
        return f"{frac(r['value'])} ({r['sound']} of {r['tries']}; {ci})"

    filled_text = (
        f" At the RL checkpoints the lines for {Y.and_list([str(k) for k in filled])} tries sit "
        f"at 1.00 because every checkpoint solved all {n} problems within its {rl_tries} tries; "
        f"these checkpoints were not given more tries."
        if filled
        else ""
    )
    return (
        f"pass@k along RL training: each line is pass@k for one k = "
        f"{', '.join(str(k) for k in K_LINES[:3])}, ..., {K_LINES[-1]} (darker = fewer tries), "
        f"the share of problems with at least one correct answer among k tries. Step 0 is "
        f"Olmo 3 32B before RL (the pre-RL model); the other points are Olmo 3.1 32B checkpoints "
        f"along RL training at steps {steps} (the final model). "
        f"Left: the {n} curated problems (chosen for a large one-try gain), graded automatically "
        f"by the final answer, with {rl_tries} tries per problem at each RL checkpoint and "
        f"{b['tries_min']} to {b['tries_max']} for the pre-RL model (a problem got no more tries "
        f"once it had {c['stop_after_correct']} correct answers not rejected by readers, and "
        f"counts as solved beyond its tries).{filled_text} Shaded bands, on the "
        f"pass@{BAND_KS[0]} and pass@{BAND_KS[1]} lines only, are 95 % intervals from resampling "
        f"the {n} problems ({bands['resamples']:,} resamples). "
        f"Right: the two hardest of these problems, counting only answers that blinded readers "
        f"judged a sound solution. Each point is the mean over the two problems of "
        f"1 - (1 - r)^k, where r is the model's per-try rate of sound solutions, measured on "
        f"{pa['pre']['tries']} tries per problem for the pre-RL model and {pa['final']['tries']} "
        f"for the final model (step {x['curated']['final']['step']:,}; above "
        f"{pa['final']['tries']} tries its line extends the same formula). Per-try rates, with "
        f"exact 95 % intervals: pre-RL {rate(pa['pre'])} on "
        f"problem A and {rate(pb['pre'])} on problem B; final {rate(pa['final'])} and "
        f"{rate(pb['final'])}. The checkpoints in between have no reader labels, so this panel "
        f"has only its two end points."
    )


def describe(ll: dict, bands: dict, rl: dict) -> str:
    """Both ends of every line, and the bands, as a plain check list."""
    out = [f"left panel, steps {ll['steps']}; k > tries set to 1.0: {ll['filled_above_tries']}"]
    for k in K_LINES:
        pts = zip(ll["steps"], ll["by_k"][k], strict=True)
        out.append(f"  pass@{k}: " + ", ".join(f"{s}: {y:.4f}" for s, y in pts))
    for k in BAND_KS:
        ends = zip(bands["by_k"][k]["lo"], bands["by_k"][k]["hi"], strict=True)
        out.append(f"  band pass@{k}: " + ", ".join(f"[{lo:.3f}, {hi:.3f}]" for lo, hi in ends))
    out.append(f"  bands vs stored: max |diff| {bands['max_abs_diff_vs_stored']:.2g} "
               f"({bands['resamples']:,} resamples)")  # fmt: skip
    out.append("right panel (mean of A and B), pre-RL -> final:")
    for k in K_LINES:
        pre, fin = rl["by_k"][k]
        out.append(f"  pass@{k}: {pre:.4f} -> {fin:.6f}")
    return "\n".join(out)


def labels_text(lab: dict) -> str:
    return "\n".join(f"  {name}: " + " | ".join(t["text"].replace("\n", " / ") for t in ts)
                     for name, ts in (("left panel, step 0", lab["left"]["start"]),
                                      ("left panel, last step", lab["left"]["end"]),
                                      ("right panel, pre-RL", lab["right"]["start"]),
                                      ("right panel, final", lab["right"]["end"])))  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    ap.add_argument("--stored-bands", type=Path, default=DEFAULT_STORED)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    a = ap.parse_args(argv)
    try:
        x = json.loads(a.inputs.read_text())
        stored = json.loads(a.stored_bands.read_text())
        ll = left_lines(x)
        bands = left_bands(x, stored, a.stored_bands)
        rl = right_lines(x)
        print(describe(ll, bands, rl))
        paths, lab = render(x, ll, bands, rl, a.out_dir / NAME)
    except (Refused, KeyError, json.JSONDecodeError, FileNotFoundError) as err:
        print(f"refused: {err}", file=sys.stderr)
        return 2
    print("labels:\n" + labels_text(lab))
    print(f"x tick labels: {lab['step_ticks']}")
    cap = a.out_dir / f"{NAME}.caption.txt"
    cap.write_text(caption(x, ll, bands, rl) + "\n")
    print("wrote", *paths, cap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
