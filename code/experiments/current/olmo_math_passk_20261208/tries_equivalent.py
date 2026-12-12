"""Equivalent pre-RL tries: how many tries the pre-RL model needs to reach an RL checkpoint's
pass@k, beside the pass@k gain with intervals. Exploratory: derived from the run's stored tables
(and the two graded stage-A files the 284-problem screen was computed from); not a reading fixed
in PREREG.md.

Part A, the 9 curated problems (automatic final-answer grade, `results/passk_yue_inputs.json`):
  A1. pass@k at k = 1, 2, 4, 8, 16, 32 of the pre-RL model over all its tries (a problem that
      stopped drawing after 4 correct answers counts as solved beyond its tries) and of the final
      model (32 tries), the gain final - pre-RL from those two values with a 95 % interval, and
      beside it the registered gain on each model's first 32 tries, copied from
      `results/curated_final.json` (`diff_by_k`);
  A2. for each RL checkpoint and k = 1, 2, 4, 8, 16: the equivalent pre-RL tries k' (below) at
      which the pre-RL curve equals the checkpoint's pass@k, and the ratio k'/k, with intervals.
Part B, the 284-problem screen (4 tries per problem and model, primary grade `final`), per group
  (all, each source, and "hmmt (all three)" = the three hmmt sources together): pass@k at
  k = 1 ... 4 of both models with the paired gain, and k' for the final model's pass@1 and pass@2
  on the pre-RL curve, which ends at 4 tries.

k' (equivalent_tries): on the pre-RL curve at integer k' = 1 ... K, linear in log k' between
neighbouring integers; below the pre-RL pass@1, linear between (0, 0) and (1, pass@1), so k' < 1;
the smallest k' at which the curve reaches the target (a flat stretch at the target gives its left
end); "more than K" when the curve never reaches the target (null with a flag in the JSON, +inf
inside the bootstrap, so an interval end can be "more than K/k").

Intervals: 95 % percentile bootstrap over problems with analyze.boot_index (10,000 resamples, seed
20261208), problems in the order analyze.py resampled them (curated_final.json's for part A;
analyze.benchmark's group order and per-group seed, seed + group index, for part B; the extra hmmt
group takes the next seed). Each resample recomputes the pre-RL curve (mean of the per-problem
curves of fig_passk_yue.dense_passk), the checkpoint's pass@k and from them k'/k.

Refuses (exit 2) and writes nothing unless, to 1e-9: the pre-RL curve from the per-problem counts
equals `curated.base.values`; each checkpoint's pass@k from its counts equals `steps.lines[i]
.values`; the recomputed intervals reproduce the stored ones (pre-RL: `curated.base.band`; every RL
checkpoint: curated_final.json `by_step`); the registered gains equal the difference of the stored
values; and the screen's k = 1 and k = 4 values, gains and intervals reproduce benchmark_ext.json
for every stored group.

  python tries_equivalent.py [--inputs results/passk_yue_inputs.json]
                             [--curated-final results/curated_final.json]
                             [--benchmark results/benchmark_ext.json]
                             [--stage-a <graded/A/dpo.jsonl> <graded/A/s2300.jsonl>]
                             [--problems problems/problems.jsonl]
                             [--out results/tries_equivalent.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
import fig_passk_by_step as F  # noqa: E402
import fig_passk_yue as Y  # noqa: E402
from fig_summary import Refused  # noqa: E402

GRADED_A = Path("/scratch/cowifornia/nd-rl/olmo_elicit/math_passk/controller_rp-mp2/graded/A")
DEFAULT_INPUTS = HERE / "results" / "passk_yue_inputs.json"
DEFAULT_CURATED = HERE / "results" / "curated_final.json"
DEFAULT_BENCHMARK = HERE / "results" / "benchmark_ext.json"
DEFAULT_STAGE_A = (GRADED_A / "dpo.jsonl", GRADED_A / "s2300.jsonl")
DEFAULT_OUT = HERE / "results" / "tries_equivalent.json"
TOL = Y.TOL

KS_GAIN = A.KS  # 1, 2, 4, ..., 32
KS_EQUIV = (1, 2, 4, 8, 16)
KS_SCREEN = (1, 2, 3, 4)
KS_SCREEN_EQUIV = (1, 2)
KS_SCREEN_STORED = A.BENCH_KS  # 1 and 4: the values benchmark_ext.json holds
GRADE = "final"
HMMT = ("hmmt_feb_2025", "hmmt_feb_2026", "hmmt_nov_2025")
HMMT_GROUP = "hmmt (all three)"

ABOUT = (
    "Exploratory, derived from stored tables of the Olmo maths pass@k run (passk_yue_inputs.json, "
    "curated_final.json, benchmark_ext.json and the two graded stage-A files behind the latter); "
    "not a reading registered in PREREG.md. 'curated': the 9 curated problems, automatic final-"
    "answer grade: pass@k of the pre-RL model over all its tries (32 to 256 per problem; a problem "
    "that stopped after 4 correct answers counts as solved beyond its tries) against the final "
    "model's 32 tries, the gain with a 95 % bootstrap interval over problems, the registered gain "
    "on each model's first 32 tries copied beside it; and the equivalent pre-RL tries k': the "
    "number of pre-RL tries at which its pass@k curve equals an RL checkpoint's pass@k (linear in "
    "log k between integer k; linear from (0, 0) to (1, pass@1) below one try; smallest k' on a "
    "flat stretch), with the ratio k'/k. 'screen': the same on the 284-problem screen with 4 tries "
    "per problem and model (primary grade), per source group, k' for the final model's pass@1 and "
    "pass@2. A null k' or interval end with its *_beyond_curve flag set means more than "
    "curve_ends_at pre-RL tries (ratio more than curve_ends_at / k)."
)
METHOD = {
    "k_equiv": "on the pre-RL curve at integer k' = 1 ... K: linear in log k' between neighbouring "
    "integers; below the pre-RL pass@1 linear between (0, 0) and (1, pass@1); the smallest k' "
    "where the curve reaches the target; beyond K: null with a flag (+inf in the bootstrap)",
    "bootstrap": "95 % percentile bootstrap over problems, analyze.boot_index (10,000 resamples, "
    "seed 20261208 + group index), problems in the order analyze.py resampled them; each resample "
    "recomputes both models' means, and for k' the pre-RL curve (mean of per-problem curves) and "
    "the checkpoint's pass@k, then k'/k; +inf (more than K) sorts above every finite ratio",
    "gain": "final - pre-RL of the two pass@k values in the same row (paired over problems)",
}


# --------------------------------------------------------------------------- equivalent tries


def equivalent_tries(curves: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """k' per row: where curve row r (curves[r, j - 1] = pass@j, j = 1 ... K, non-decreasing)
    reaches targets[r]. Linear in log k between neighbouring integers; below pass@1, linear from
    (0, 0) to (1, pass@1); the smallest k' that reaches the target; +inf when no k <= K does."""
    c = np.atleast_2d(np.asarray(curves, dtype=float))
    t = np.broadcast_to(np.asarray(targets, dtype=float), (c.shape[0],))
    rows = np.arange(c.shape[0])
    hit = c >= t[:, None]
    reached = hit.any(axis=1)
    j = hit.argmax(axis=1)  # 0-based index of the first k whose value reaches the target
    hi = c[rows, j]
    lo = c[rows, np.maximum(j - 1, 0)]
    out = np.full(c.shape[0], np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = reached & (j == 0)  # at or below pass@1: the line from (0, 0) to (1, pass@1)
        out[first] = np.where(t[first] <= 0, 0.0, t[first] / c[first, 0])
        later = reached & (j > 0)  # lo < target <= hi between k = j and j + 1 (1-based)
        frac = (t[later] - lo[later]) / (hi[later] - lo[later])
        jj = j[later].astype(float)
        out[later] = np.where(hi[later] == t[later], jj + 1, jj * ((jj + 1) / jj) ** frac)
    return out


def k_equiv(curve: Sequence[float], target: float) -> float:
    """equivalent_tries for one curve and one target (+inf beyond the curve)."""
    return float(equivalent_tries(np.asarray(curve, dtype=float)[None, :], np.array([target]))[0])


def percentile_inf(x: np.ndarray, q: float) -> float:
    """np.percentile (linear method) of values that may hold +inf: an end that falls on an
    infinite value or between a finite and an infinite one is +inf."""
    s = np.sort(np.asarray(x, dtype=float))
    inf = np.isinf(s)
    if not inf.any():
        return float(np.percentile(s, q))
    h = (s.size - 1) * q / 100
    i = math.floor(h)
    if inf[i] or (h > i and inf[min(i + 1, s.size - 1)]):
        return math.inf
    return float(np.percentile(np.where(inf, s[~inf].max(), s), q))


def boot_means(a: np.ndarray, idx: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """a[idx].mean(axis=1) for per-problem rows a (n_problems, ...), in chunks of resamples."""
    return np.concatenate([a[idx[i : i + chunk]].mean(axis=1) for i in range(0, len(idx), chunk)])


def _end(v: float) -> float | None:
    return None if math.isinf(v) else float(v)


def equiv_row(base_per: np.ndarray, target_per: np.ndarray, k: int, idx: np.ndarray,
              base_boot: np.ndarray | None = None) -> dict:  # fmt: skip
    """k' and k'/k for the target mean(target_per) on the pre-RL curve mean(base_per, axis=0),
    with the bootstrap interval of the ratio (base_boot: the resampled curves, if computed)."""
    kmax = base_per.shape[1]
    target = float(target_per.mean())
    ke = k_equiv(base_per.mean(axis=0), target)
    bc = boot_means(base_per, idx) if base_boot is None else base_boot
    bt = target_per[idx].mean(axis=1)
    ratio = equivalent_tries(bc, bt) / k
    lo, hi = percentile_inf(ratio, 2.5), percentile_inf(ratio, 97.5)
    return {
        "k": k,
        "target_pass@k": target,
        "k_equiv": _end(ke),
        "ratio": _end(ke / k),
        "beyond_curve": math.isinf(ke),
        "ratio_lo": _end(lo),
        "ratio_hi": _end(hi),
        "ratio_lo_beyond_curve": math.isinf(lo),
        "ratio_hi_beyond_curve": math.isinf(hi),
        "share_resamples_beyond_curve": float(np.isinf(ratio).mean()),
        "share_resamples_target_one": float((bt == 1.0).mean()),
        "curve_ends_at": kmax,
    }


# ---------------------------------------------------------------------------------- checks


def _diff_ci(got: dict, want: dict, keys: Sequence[str], what: str) -> float:
    d = max(abs(float(got[key]) - float(want[key])) for key in keys)
    if not d <= TOL:
        raise Refused(f"{what}: recomputed {', '.join(f'{k} {got[k]:.9f}' for k in keys)} differs "
                      f"from the stored {', '.join(f'{k} {want[k]:.9f}' for k in keys)} by "
                      f"{d:.3g}")  # fmt: skip
    return d


# ---------------------------------------------------------------------------------- part A


def per_problem(counts: Sequence[tuple[int, int, bool]], k_max: int) -> np.ndarray:
    """(n_problems, K) per-problem dense curves (fig_passk_yue.dense_passk on each problem),
    K = where the curve over all problems ends (at most k_max)."""
    k_end = len(Y.dense_passk(counts, k_max))
    if k_end == 0:
        raise Refused("the pass@k curve from the counts is empty")
    return np.array([Y.dense_passk([t], k_end) for t in counts])


def curated_part(x: dict, stored: dict, stored_path: Path) -> tuple[dict, dict]:
    c, lines = x["curated"], x["steps"]["lines"]
    b = c["base"]
    order = F.bootstrap_order(stored, stored_path, c["pids"])
    pids = [c["pids"][i] for i in order]
    v = Y._variant(stored, stored_path)
    idx = A.boot_index(len(order))
    checks = {"pre_rl_curve": 0.0, "checkpoint_curves": 0.0, "intervals": 0.0,
              "registered_gain": 0.0}  # fmt: skip

    base_cnt = [(b["tries"][i], b["correct"][i], b["stopped"][i]) for i in order]
    base_per = per_problem(base_cnt, len(b["values"]))
    stored_base = {k: val for k, val in enumerate(b["values"], start=1)}
    checks["pre_rl_curve"] = Y.check_points(
        list(base_per.mean(axis=0)), stored_base, "pre-RL curve (curated.base.values)"
    )
    if not lines or lines[-1]["step"] != c["final"]["step"]:
        raise Refused(
            f"the last checkpoint line is not the final model (step {c['final']['step']})"
        )
    ckpt: dict[int, np.ndarray] = {}
    for ln in lines:
        cnt = [(ln["tries"][i], ln["correct"][i], False) for i in order]
        per = per_problem(cnt, len(ln["values"]))
        stored_ln = {k: val for k, val in enumerate(ln["values"], start=1)}
        d = Y.check_points(list(per.mean(axis=0)), stored_ln, f"step {ln['step']} (steps.lines)")
        checks["checkpoint_curves"] = max(checks["checkpoint_curves"], d)
        ckpt[ln["step"]] = per
    final_step = c["final"]["step"]
    fin = ckpt[final_step]
    d = Y.check_points(list(fin.mean(axis=0)), dict(enumerate(c["final"]["values"], start=1)),
                       "final model (curated.final.values)")  # fmt: skip
    checks["checkpoint_curves"] = max(checks["checkpoint_curves"], d)

    # A1: pass@k of both models, the gain, the registered first-32 gain; intervals checked
    band = b["band"]
    rows = []
    for k in KS_GAIN:
        if k > base_per.shape[1] or k > fin.shape[1]:
            raise Refused(f"pass@{k} is beyond a curve (pre-RL to {base_per.shape[1]}, final to "
                          f"{fin.shape[1]})")  # fmt: skip
        pre = A.mean_ci(base_per[:, k - 1], idx)
        if k not in band["ks"]:
            raise Refused(f"curated.base.band has no interval at k = {k}")
        j = band["ks"].index(k)
        want = {"lo": band["lo"][j], "hi": band["hi"][j]}
        checks["intervals"] = max(
            checks["intervals"], _diff_ci(pre, want, ("lo", "hi"), f"pre-RL pass@{k} band")
        )
        fz = A.mean_ci(fin[:, k - 1], idx)
        gain = A.mean_ci(fin[:, k - 1] - base_per[:, k - 1], idx)
        reg = v["diff_by_k"][str(k)]
        st = v["by_step"]
        reg_diff = st[str(final_step)][f"pass@{k}"]["value"] - st["0"][f"pass@{k}"]["value"]
        dr = abs(reg["value"] - reg_diff)
        if not dr <= TOL:
            raise Refused(f"{stored_path}: diff_by_k at k = {k} ({reg['value']}) is not the final "
                          f"minus pre-RL value of by_step ({reg_diff})")  # fmt: skip
        checks["registered_gain"] = max(checks["registered_gain"], dr)
        registered = {key: reg[key] for key in ("value", "lo", "hi")}
        rows.append({"k": k, "pre_rl": pre, "final": fz, "gain": gain,
                     "registered_gain_first_32_tries": registered})  # fmt: skip
    # every RL checkpoint's intervals (as analyze.py's curated.json stored them)
    for s, per in ckpt.items():
        st = v["by_step"].get(str(s))
        if st is None:
            raise Refused(f"{stored_path}: no stored pass@k at step {s}")
        for k in KS_GAIN:
            got = A.mean_ci(per[:, k - 1], idx)
            what = f"step {s} pass@{k} ({stored_path.name})"
            d = _diff_ci(got, st[f"pass@{k}"], ("value", "lo", "hi"), what)
            checks["intervals"] = max(checks["intervals"], d)

    # A2: equivalent pre-RL tries
    base_boot = boot_means(base_per, idx)
    equiv = []
    for s, per in ckpt.items():
        for k in KS_EQUIV:
            equiv.append({"step": s, **equiv_row(base_per, per[:, k - 1], k, idx, base_boot)})
    out = {
        "n_problems": len(pids),
        "grade": c.get("grade", GRADE),
        "pids_bootstrap_order": pids,
        "resamples": int(idx.shape[0]),
        "seed": A.SEED,
        "pre_rl_tries": [t for t, _, _ in base_cnt],
        "final_step": final_step,
        "final_tries": [ln["tries"] for ln in lines if ln["step"] == final_step][0],
        "gain_table": rows,
        "equivalent_tries": equiv,
    }
    return out, checks


# ---------------------------------------------------------------------------------- part B


def screen_groups(tab: dict, problems: dict) -> dict[str, list[str]]:
    """analyze.benchmark's groups (all, then each source in sorted order, problems in the order of
    the problems file), then the three hmmt sources together."""
    both = [p for p in problems if (A.PRE, p) in tab and (A.FINAL, p) in tab]
    missing = sorted(p for p in problems if p not in both)
    if missing:
        raise Refused(f"{len(missing)} problems lack draws of one model: {missing[:8]}")
    A.check_draws(tab, both, (A.PRE, A.FINAL), A.A_DRAWS, "stage A")
    groups = {"all": both}
    for src in sorted({problems[p]["source"] for p in both}):
        groups[src] = [p for p in both if problems[p]["source"] == src]
    absent = [s for s in HMMT if s not in groups]
    if absent:
        raise Refused(f"no problems of {absent} in the screen")
    groups[HMMT_GROUP] = [p for p in both if problems[p]["source"] in HMMT]
    return groups


def screen_part(tab: dict, problems: dict, bench: dict, bench_path: Path) -> tuple[dict, dict]:
    groups = screen_groups(tab, problems)
    stored = bench["groups"]
    if set(stored) != set(groups) - {HMMT_GROUP}:
        raise Refused(f"{bench_path} has groups {sorted(stored)}, the graded files give "
                      f"{sorted(set(groups) - {HMMT_GROUP})}")  # fmt: skip
    worst = 0.0
    out = {}
    for gi, (g, pids) in enumerate(groups.items()):
        idx = A.boot_index(len(pids), A.B, A.SEED + gi)
        pre = {k: np.array([A.pass_at_k(tab[(A.PRE, p)].n, tab[(A.PRE, p)].c(GRADE), k)
                            for p in pids]) for k in KS_SCREEN}  # fmt: skip
        fin = {k: np.array([A.pass_at_k(tab[(A.FINAL, p)].n, tab[(A.FINAL, p)].c(GRADE), k)
                            for p in pids]) for k in KS_SCREEN}  # fmt: skip
        rows = []
        for k in KS_SCREEN:
            r = {"k": k, "pre_rl": A.mean_ci(pre[k], idx), "final": A.mean_ci(fin[k], idx),
                 "gain": A.mean_ci(fin[k] - pre[k], idx)}  # fmt: skip
            if g in stored and k in KS_SCREEN_STORED:
                if stored[g]["n"] != len(pids):
                    raise Refused(f"{bench_path}: group {g} has {stored[g]['n']} problems, the "
                                  f"graded files {len(pids)}")  # fmt: skip
                for name, key in (("pre_rl", "pre"), ("final", "final"), ("gain", "diff")):
                    want = stored[g][f"{GRADE}_pass@{k}_{key}"]
                    what = f"{bench_path.name} group {g} {GRADE}_pass@{k}_{key}"
                    worst = max(worst, _diff_ci(r[name], want, ("value", "lo", "hi"), what))
            rows.append(r)
        base_per = np.array([Y.dense_passk([(tab[(A.PRE, p)].n, tab[(A.PRE, p)].c(GRADE), False)],
                                           A.A_DRAWS) for p in pids])  # fmt: skip
        equiv = [equiv_row(base_per, fin[k], k, idx) for k in KS_SCREEN_EQUIV]
        out[g] = {"n": len(pids), "seed": A.SEED + gi, "stored": g in stored,
                  "passk": rows, "equivalent_tries": equiv}  # fmt: skip
    return out, {"screen_values_and_intervals": worst}


# ---------------------------------------------------------------------------------- report


def f3(d: dict) -> str:
    return f"{d['value']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def ratio_end(v: float | None, beyond: bool, kmax: int, k: int) -> str:
    return f">{kmax / k:.1f}" if beyond else f"{v:.1f}"


def equiv_text(e: dict) -> tuple[str, str]:
    kmax, k = e["curve_ends_at"], e["k"]
    ke = f">{kmax}" if e["beyond_curve"] else f"{e['k_equiv']:.1f}"
    ratio = (f"{ratio_end(e['ratio'], e['beyond_curve'], kmax, k)} "
             f"[{ratio_end(e['ratio_lo'], e['ratio_lo_beyond_curve'], kmax, k)}, "
             f"{ratio_end(e['ratio_hi'], e['ratio_hi_beyond_curve'], kmax, k)}]")  # fmt: skip
    return ke, ratio


def report(res: dict) -> str:
    c, sc = res["curated"], res["screen"]
    out = [
        "EXPLORATORY, derived from stored tables; not a registered reading.",
        "",
        f"PART A. {c['n_problems']} curated problems, automatic final-answer grade. 95 % "
        f"intervals: bootstrap over the {c['n_problems']} problems ({c['resamples']:,} "
        f"resamples).",
        f"A1. pass@k: pre-RL over all its tries ({min(c['pre_rl_tries'])} to "
        f"{max(c['pre_rl_tries'])} per problem) against final (step {c['final_step']:,}, "
        f"{max(c['final_tries'])} tries)",
        f"  {'k':>3}  {'pre-RL':23s} {'final':23s} {'gain':23s} registered gain (first 32 tries "
        f"each)",
    ]
    for r in c["gain_table"]:
        out.append(f"  {r['k']:>3}  {f3(r['pre_rl']):23s} {f3(r['final']):23s} "
                   f"{f3(r['gain']):23s} {f3(r['registered_gain_first_32_tries'])}")  # fmt: skip
    kmax = c["equivalent_tries"][0]["curve_ends_at"]
    out += [
        "",
        f"A2. equivalent pre-RL tries k': the pre-RL tries at which its curve (to k = {kmax}) "
        f"equals the checkpoint's pass@k; ratio k'/k [95 % CI]",
        f"  {'step':>5} {'k':>3}  {'pass@k':>6}  {'k_prime':>7}  {'ratio [95% CI]':20s} "
        f"resamples with: k' > {kmax}, pass@k = 1",
    ]
    last = None
    for e in c["equivalent_tries"]:
        ke, ratio = equiv_text(e)
        step = f"{e['step']:>5}" if e["step"] != last else " " * 5
        last = e["step"]
        out.append(f"  {step} {e['k']:>3}  {e['target_pass@k']:6.3f}  {ke:>7}  {ratio:20s} "
                   f"{100 * e['share_resamples_beyond_curve']:20.1f}% "
                   f"{100 * e['share_resamples_target_one']:10.1f}%")  # fmt: skip
    out += [
        "  (pass@k = 1: the checkpoint has pass@k exactly 1 on every resampled problem; k' is then "
        "where the pre-RL curve first equals 1.0 in floating point)",
        "",
        f"PART B. {sc['all']['n']}-problem screen, 4 tries per problem and model, primary grade; "
        "paired bootstrap over problems (analyze.benchmark's method, seed + group index)",
    ]
    if not res["sources"]["stage_a_as_in_benchmark_inputs"]:
        out.append("  NOTE: the stage-A files differ from benchmark_ext.json's inputs.stage_a (the "
                   "values and intervals were still reproduced)")  # fmt: skip
    for g, r in sc.items():
        tag = "" if r["stored"] else " (not in benchmark_ext.json)"
        out.append(f"  {g} (n = {r['n']}, seed {r['seed']}){tag}")
        out.append(f"    {'k':>3}  {'pre-RL':23s} {'final':23s} gain")
        for p in r["passk"]:
            out.append(f"    {p['k']:>3}  {f3(p['pre_rl']):23s} {f3(p['final']):23s} "
                       f"{f3(p['gain'])}")  # fmt: skip
        for e in r["equivalent_tries"]:
            ke, ratio = equiv_text(e)
            out.append(f"    final pass@{e['k']} {e['target_pass@k']:.3f}: k' {ke}, k'/k {ratio}; "
                       f"resamples beyond {e['curve_ends_at']} tries "
                       f"{100 * e['share_resamples_beyond_curve']:.1f}%")  # fmt: skip
    ch = res["checks"]
    out += ["", "checks (max |recomputed - stored|): "
            + ", ".join(f"{k} {v:.2g}" for k, v in ch.items())]  # fmt: skip
    return "\n".join(out)


# ---------------------------------------------------------------------------------- main


def run(a: argparse.Namespace) -> dict:
    x = json.loads(Path(a.inputs).read_text())
    stored = json.loads(Path(a.curated_final).read_text())
    bench = json.loads(Path(a.benchmark).read_text())
    cur, ch_a = curated_part(x, stored, Path(a.curated_final))
    problems = A.load_problems(Path(a.problems))
    tab = A.tally([Path(p) for p in a.stage_a], None, "A")
    scr, ch_b = screen_part(tab, problems, bench, Path(a.benchmark))
    stage_a = [str(p) for p in a.stage_a]
    return {
        "about": ABOUT,
        "method": METHOD,
        "sources": {
            "inputs": str(a.inputs),
            "curated_final": str(a.curated_final),
            "benchmark": str(a.benchmark),
            "stage_a": stage_a,
            "stage_a_as_in_benchmark_inputs": stage_a == bench.get("inputs", {}).get("stage_a"),
            "problems": str(a.problems),
        },
        "curated": cur,
        "screen": scr,
        "checks": {**ch_a, **ch_b},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    ap.add_argument("--curated-final", type=Path, default=DEFAULT_CURATED)
    ap.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    ap.add_argument("--stage-a", nargs="+", type=Path, default=list(DEFAULT_STAGE_A))
    ap.add_argument("--problems", type=Path, default=A.PROBLEMS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    try:
        res = run(a)
    except (Refused, ValueError, KeyError, IndexError, json.JSONDecodeError, OSError) as err:
        kind = "" if isinstance(err, Refused) else f"{type(err).__name__}: "
        print(f"refused: {kind}{err}", file=sys.stderr)
        return 2
    print(report(res))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
