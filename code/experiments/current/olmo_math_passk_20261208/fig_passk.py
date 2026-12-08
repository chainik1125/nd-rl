"""One figure: pass@k against RL step on the curated problem set.

(a) pass@1, 2, 4, 8 and 16 (primary final-answer grade, 16 fresh draws per problem and checkpoint)
    against the RL step, the pre-RL model at step 0, each with its 95 % problem-bootstrap
    interval as a band; (b) the gain at equal k, final model minus pre-RL model, for each k with
    its paired interval. (The gap pass@16 - pass@1 is not drawn: on a set chosen for a large
    pass@1 gain it shrinks almost whatever RL did, so the plan describes it but reads nothing
    from it.)
Input: analyze.py's curated.json. Output: <out>.pdf, .svg and .png (repo figure style).

Usage: python fig_passk.py [--curated results/curated.json] [--variant final/all]
                           [--out figures/passk_curated]
"""

from __future__ import annotations

import argparse
import json
import sys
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
}


def draw(fig, res: dict, variant: str = "final/all") -> None:
    v = res["variants"][variant]
    steps = [int(s) for s in v["by_step"]]
    by = {int(s): r for s, r in v["by_step"].items()}
    a, b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.6, 1.0]})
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
    a.legend(loc="best", ncols=1)
    S.panel_title(a, "a", f"pass@k, {v['n']} curated problems")
    a.set_xticks(steps, [str(s) for s in steps])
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
    b.set_ylabel("pass@k, final \u2212 pre-RL")
    S.pct_axis(b, "y")
    S.light_grid(b, "y")
    S.panel_title(b, "b", "gain at equal k")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--curated", type=Path, default=HERE / "results" / "curated.json")
    ap.add_argument("--variant", default="final/all")
    ap.add_argument("--out", type=Path, default=HERE / "figures" / "passk_curated")
    a = ap.parse_args(argv)
    res = json.loads(a.curated.read_text())
    with S.paper_style():
        fig = S.new_figure(S.FULL_W, 2.4)
        draw(fig, res, a.variant)
        paths = S.save(fig, a.out)
        S.close(fig)
    print("wrote", *paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
