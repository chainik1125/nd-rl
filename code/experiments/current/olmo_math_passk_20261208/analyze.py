"""Fixed analysis of the Olmo maths pass@k experiment (see PREREG.md).

Inputs are graded files from grade_math.py (one row per sample: pid, model, rev, job, chunk, i,
n_tok, finish, cut, truncated, ending, rl, final, final_ans, final_err, ...). A row's checkpoint
comes from its `model` label (`dpo` = the pre-RL model, step 0; `s0100` ... `s2300` = RL steps;
more with --label NAME=STEP) or else from a `rev` of the form `step_N`.

Stage guard: a row's stage comes from its job name, `<stage>[p<part>]_<checkpoint>` as the pod
scripts write it (A, B, C, D<round>, E, F; T<n> smoke tests are never analysed), and must match the
file list it was passed in; the checkpoint in the job name must match the row's model. Draw order
within (checkpoint, problem): stage-D round, then (chunk, i).

Subcommands (each prints a short table and writes JSON + CSV):
  benchmark      stage A only (4 + 4 draws on every problem): pass@1 and pass@4 of the pre-RL and
                 final model per source and overall, the paired difference with a 95 % problem
                 bootstrap (reading R1); how each model's draws ended (cut at the cap, premature
                 stop, finished with a stated answer), tokens, grader errors. With --stage-b, a
                 stage A + B line, labelled as biased by design (stage B only adds draws to
                 stage-A winners).
  curated        stage C (exactly 32 fresh draws per curated problem and checkpoint): pass@1/2/4/
                 8/16/32 per checkpoint with intervals, the equal-k gain final - pre-RL at each k,
                 the gap pass@32 - pass@1 per checkpoint (described only: R2 has no verdict), how
                 draws ended; on the RL grade, on integer problems, split by finishing-limited.
  stage-d        the pre-RL model's reach (R3, R4): fresh draws per curated problem (32 in stage C
                 plus stage-D rounds D1 ... D7 of 32, at most 256 in all), reader labels, the R3
                 verdict, the pre-RL pass@k to k = 256 and the per-problem solve rates; --next
                 writes the next round's `pid:n` list (the next successes to read are listed);
                 --budget-stop reports problems that would still draw as cut short. A round may
                 arrive in parts (D<r>p1, D<r>p2 on disjoint pids); a missing part is an error.
  unselected     stage E (40 problems, exactly 8 draws per checkpoint): pass@1/2/4/8 per
                 checkpoint, the gap pass@8 - pass@1 and its paired change pre-RL -> final.
  eval-settings  stage F (curated set at temperature 0.6, top_p 0.95; pre-RL and final, 16
                 draws): pass@k and the equal-k gain beside stage C's numbers. Descriptive.

Every bootstrap resamples problems (10,000 resamples, seed 20261208); intervals are percentile.

Usage:
  python analyze.py benchmark --stage-a A/*.jsonl [--stage-b B/*.jsonl] [--allow-missing]
  python analyze.py curated --stage-c C/*.jsonl [--curated selection/curated.pids]
  python analyze.py stage-d --stage-c C/*.jsonl [--stage-d D/*.jsonl] [--labels r4_labels.csv]
                    [--next next_round.pids] [--budget-stop]
  python analyze.py unselected --stage-e E/*.jsonl [--unselected problems/unselected40.pids]
  python analyze.py eval-settings --stage-f F/*.jsonl [--stage-c C/*.jsonl]
(all take --problems, --out results, --label NAME=STEP)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from grade_math import err_kind  # noqa: E402

PROBLEMS = HERE / "problems" / "problems.jsonl"
SELECTION = HERE / "selection"
RESULTS = HERE / "results"
UNSELECTED = HERE / "problems" / "unselected40.pids"

SEED = 20261208
B = 10_000
PRE, FINAL = 0, 2300
CHECKPOINTS = (0, 100, 500, 750, 1100, 1600, 2300)
LABELS = {"dpo": 0, "s0100": 100, "s0500": 500, "s0750": 750, "s1100": 1100, "s1600": 1600,
          "s2300": 2300}  # fmt: skip
# (Amendment 1: stage C has 32 draws per problem and checkpoint; stage D goes to 256 draws)
KS = (1, 2, 4, 8, 16, 32)
KS_E = (1, 2, 4, 8)
KS_F = (1, 2, 4, 8, 16)
KS_YUE = tuple(2**j for j in range(9))  # 1 ... 256
BENCH_KS = (1, 4)
GRADES = ("final", "rl")
A_DRAWS, C_DRAWS, E_DRAWS, F_DRAWS = 4, 32, 8, 16
# stage D: rounds D1 ... D7 of 32 (224 more draws, 256 fresh draws with stage C)
D_ROUND, D_MAX = 32, 224
D_BOUNDS = (*range(D_ROUND, D_MAX, D_ROUND), D_MAX)
FRESH_MAX = C_DRAWS + D_MAX
D_STOP = 4  # draw until the round in which successes not rejected by readers reach 4
NEED_SOUND = 2  # "reached": at least 2 sound successes
FIN_LIMITED = 16  # finishing-limited: at least 16 of the pre-RL model's 32 stage-C draws truncated
NC_MIN_SUCC = 8  # Nc: the final model succeeds in at least 8 of its 32 stage-C draws
NC_MIN = 8  # fewer decided problems in Nc: counts only, no verdict
U_LOW, U_HIGH = 0.10, 0.25
ERR_WARN = 0.01  # warn when grader-failure rates of two models differ by more than 1 point

JOB_RE = re.compile(
    r"^(?P<stage>A|B|C|D(?P<round>[1-9][0-9]?)|E|F|T[0-9]{1,2})(?:p(?P<part>[1-9]))?"
    r"_(?P<ckpt>[a-z][a-z0-9]{1,15})$"
)

# ------------------------------------------------------------------------------------ estimators


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n draws with c successes: 1 - C(n-c, k) / C(n, k) (Chen et al.)."""
    if not 0 <= c <= n:
        raise ValueError(f"successes {c} outside 0..{n}")
    if k < 1 or k > n:
        raise ValueError(f"pass@{k} needs 1 <= k <= n = {n}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def boot_index(n_items: int, b: int = B, seed: int = SEED) -> np.ndarray:
    """(b, n_items) problem indices drawn with replacement; the same for every quantity."""
    return np.random.default_rng(seed).integers(0, n_items, size=(b, n_items))


def mean_ci(x: Sequence[float], idx: np.ndarray) -> dict:
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    m = a[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"value": float(a.mean()), "lo": float(lo), "hi": float(hi), "n": int(a.size)}


def cp_upper(x: int, n: int, alpha: float = 0.05) -> float:
    """Upper end of the exact (Clopper-Pearson) two-sided 1 - alpha interval for a binomial rate
    with x successes in n draws: the p at which P(X <= x) = alpha / 2."""
    if x >= n:
        return 1.0

    def cdf(p: float) -> float:
        return sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(x + 1))

    lo, hi = x / n, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if cdf(mid) > alpha / 2:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cp_interval(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided 1 - alpha interval for x successes in n draws."""
    if n == 0:
        return 0.0, 1.0
    if x <= 0:
        lo = 0.0
    else:  # the p at which P(X >= x) = alpha / 2

        def tail(p: float) -> float:
            return 1 - sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(x))

        a, b = 0.0, x / n
        for _ in range(200):
            mid = (a + b) / 2
            if tail(mid) < alpha / 2:
                a = mid
            else:
                b = mid
        lo = (a + b) / 2
    return lo, cp_upper(x, n, alpha)


# ---------------------------------------------------------------------------------------- loading


def parse_labels(extra: Iterable[str] = ()) -> dict[str, int]:
    labels = dict(LABELS)
    for s in extra:
        name, _, step = s.partition("=")
        labels[name] = int(step)
    return labels


def step_of(row: dict, labels: dict[str, int]) -> int:
    if row.get("model") in labels:
        return labels[row["model"]]
    m = re.fullmatch(r"step_(\d+)", str(row.get("rev", "")))
    if m:
        return int(m.group(1))
    raise ValueError(f"cannot tell the checkpoint of model={row.get('model')!r} "
                     f"rev={row.get('rev')!r}; pass --label NAME=STEP")  # fmt: skip


def job_part(job: str) -> int:
    """The part number of a job split over GPUs (`D3p2_dpo` -> 2), 0 when not split."""
    m = JOB_RE.match(str(job))
    return int(m.group("part") or 0) if m else 0


def check_parts(rows: Iterable[dict]) -> None:
    """A stage (or stage-D round) delivered in parts must have parts 1 ... m (m >= 2), not mixed
    with an unsplit job of the same checkpoint, and each problem in one part only."""
    groups: dict[tuple, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    for r in rows:
        letter, rnd, _ = job_stage(r["job"])
        groups[(letter, rnd, r["model"])][job_part(r["job"])].add(r["pid"])
    for (letter, rnd, model), parts in groups.items():
        name = f"{letter}{rnd or ''} {model}"
        have = sorted(parts)
        if have == [0]:
            continue
        if 0 in have:
            raise ValueError(f"{name}: an unsplit job and parts {have[1:]} of the same stage")
        if have != list(range(1, len(have) + 1)) or len(have) < 2:
            raise ValueError(f"{name}: parts {have} delivered; a part is missing")
        seen: dict[str, int] = {}
        for part, pids in parts.items():
            for p in pids:
                if p in seen:
                    raise ValueError(f"{name}: problem {p} in parts {seen[p]} and {part}")
                seen[p] = part


def job_stage(job: str) -> tuple[str, int, str]:
    """(stage letter, stage-D round or 0, checkpoint) of a job name such as `D2p1_dpo`."""
    m = JOB_RE.match(str(job))
    if not m:
        raise ValueError(f"job {job!r} is not <A|B|C|D<round>|E|F>[p<part>]_<checkpoint>")
    letter = m.group("stage")[0]
    if letter == "T":
        raise ValueError(f"job {job!r} is a smoke test: never analysed")
    return letter, int(m.group("round") or 0), m.group("ckpt")


def is_cut(r: dict) -> bool:
    return bool(r.get("cut", r.get("finish") == "length"))


def is_truncated(r: dict) -> bool:
    """Cut at the cap, or finished without a stated answer (grade_math.py's `truncated`)."""
    if "truncated" in r:
        return bool(r["truncated"])
    return is_cut(r) or ("final_ans" in r and r["final_ans"] is None)


def ending(r: dict) -> str:
    if r.get("ending"):
        return r["ending"]
    if is_cut(r):
        return "cut"
    return "premature" if is_truncated(r) else "answered"


@dataclass
class Draws:
    """The ordered draws of one (checkpoint, problem)."""

    rows: list[dict] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.rows)

    def c(self, grade: str = "final") -> int:
        return sum(bool(r[grade]) for r in self.rows)

    def cut(self) -> int:
        return sum(is_cut(r) for r in self.rows)

    def trunc(self) -> int:
        return sum(is_truncated(r) for r in self.rows)

    def tokens(self) -> list[int]:
        return [int(r["n_tok"]) for r in self.rows]


def summarize(draws: Iterable[Draws]) -> dict:
    """How the draws ended, where the answer was found, tokens, and grader failures."""
    rows = [r for d in draws for r in d.rows]
    n = len(rows)
    if not n:
        return {"draws": 0}
    ends = Counter(ending(r) for r in rows)
    fmt = Counter(
        "boxed"
        if r.get("final_from") in ("boxed", "boxed_multi")
        else r.get("final_from") or "none"
        for r in rows
    )
    errs = Counter(err_kind(r.get("final_err")) for r in rows)
    fail = errs["timeout"] + errs["worker"]
    return {
        "draws": n,
        "cut_share": ends["cut"] / n,
        "premature_share": ends["premature"] / n,
        "answered_share": ends["answered"] / n,
        "truncated_share": sum(is_truncated(r) for r in rows) / n,
        "boxed_share": fmt["boxed"] / n,
        "line_share": fmt["line"] / n,
        "mean_tokens": float(np.mean([int(r["n_tok"]) for r in rows])),
        "errors": {k: errs[k] for k in ("timeout", "worker", "parse", "extract", "values")},
        "grader_failure_rate": fail / n,
    }


def error_warnings(summ: dict[str, dict], ref: str) -> list[str]:
    """Warn when a model's grader failures (time-outs, worker deaths) differ from ref's by more
    than 1 point."""
    out = []
    base = summ[ref].get("grader_failure_rate", 0.0)
    for name, s in summ.items():
        if name != ref and abs(s.get("grader_failure_rate", 0.0) - base) > ERR_WARN:
            out.append(f"grader failure rate {pct(s['grader_failure_rate'])} for {name} against "
                       f"{pct(base)} for {ref}: more than 1 point apart")  # fmt: skip
    return out


def read_rows(paths: Sequence[Path], stage: str) -> list[tuple[int, dict]]:
    """(stage-D round, row) for every row; refuses unparsable lines, rows of another stage, a job
    whose checkpoint is not the row's model, and a sample that appears twice."""
    out, seen = [], set()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for lineno, ln in enumerate(f, 1):
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{p}:{lineno}: truncated or unparsable line") from e
                letter, rnd, ckpt = job_stage(r["job"])
                if letter != stage:
                    raise ValueError(f"{p}: job {r['job']} is stage {letter}, passed as stage "
                                     f"{stage}")  # fmt: skip
                if ckpt != r["model"]:
                    raise ValueError(f"{p}: job {r['job']} names {ckpt} but the row's model is "
                                     f"{r['model']}")  # fmt: skip
                key = (r["model"], r["job"], r["pid"], r["chunk"], r["i"])
                if key in seen:
                    raise ValueError(f"{p}: sample {key} appears twice (file given twice?)")
                seen.add(key)
                out.append((rnd, r))
    check_parts(r for _, r in out)
    return out


def tally(paths: Sequence[Path], labels: dict[str, int] | None, stage: str) -> dict:
    """{(step, pid): Draws} of one stage, draws in order (stage-D round, chunk, i)."""
    labels = labels or LABELS
    rows = read_rows(paths, stage)
    rows.sort(key=lambda t: (t[0], t[1]["chunk"], t[1]["i"]))
    tab: dict[tuple[int, str], Draws] = defaultdict(Draws)
    for _, r in rows:
        tab[(step_of(r, labels), r["pid"])].rows.append(r)
    return dict(tab)


def merge(*tabs: dict) -> dict:
    out: dict[tuple[int, str], Draws] = defaultdict(Draws)
    for t in tabs:
        for k, d in t.items():
            out[k].rows.extend(d.rows)
    return dict(out)


def load_problems(path: Path = PROBLEMS) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["pid"]: r for r in (json.loads(ln) for ln in f if ln.strip())}


def read_pids(path: Path) -> list[str]:
    return [t.split(":")[0] for t in Path(path).read_text().split()]


def pct(x: float | None) -> str:
    return "  n/a" if x is None or x != x else f"{100 * x:5.1f}%"


def ci_str(d: dict | None) -> str:
    if not d:
        return "n/a"
    return f"{pct(d['value'])} [{pct(d['lo']).strip()}, {pct(d['hi']).strip()}]"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0])
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def check_draws(tab: dict, pids: Sequence[str], steps: Sequence[int], n: int, what: str) -> None:
    """Every (problem, checkpoint) must have exactly n draws."""
    bad = [f"{p}@{s}: {tab[(s, p)].n if (s, p) in tab else 0}" for s in steps for p in pids
           if (s, p) not in tab or tab[(s, p)].n != n]  # fmt: skip
    if bad:
        raise ValueError(f"{what}: {len(bad)} (problem, checkpoint) without exactly {n} draws: "
                         + ", ".join(bad[:8]))  # fmt: skip


# -------------------------------------------------------------------------------- benchmark level


def benchmark(tab: dict, problems: dict, *, pre: int = PRE, final: int = FINAL,
              ks: Sequence[int] = BENCH_KS, exact: int | None = A_DRAWS,
              allow_missing: bool = False, seed: int = SEED, b: int = B) -> dict:  # fmt: skip
    """pass@k of the pre-RL and final model by source and overall, with the paired difference."""
    both = [p for p in problems if (pre, p) in tab and (final, p) in tab]
    missing = sorted(p for p in problems if p not in both)
    if missing and not allow_missing:
        raise ValueError(f"{len(missing)} problems lack draws of one model (--allow-missing to "
                         f"go on without them): {missing[:8]}")  # fmt: skip
    if exact is not None:
        check_draws(tab, both, (pre, final), exact, "benchmark")
    short = [p for p in both if min(tab[(pre, p)].n, tab[(final, p)].n) < max(ks)]
    if short:
        raise ValueError(f"{len(short)} problems have fewer than {max(ks)} draws: {short[:5]}")
    groups = {"all": both}
    for src in sorted({problems[p]["source"] for p in both}):
        groups[src] = [p for p in both if problems[p]["source"] == src]
    out: dict = {"pre": pre, "final": final, "n_problems": len(both), "missing": missing,
                 "groups": {}}  # fmt: skip
    for gi, (g, pids) in enumerate(groups.items()):
        idx = boot_index(len(pids), b, seed + gi)
        res: dict = {"n": len(pids)}
        for grade in GRADES:
            for k in ks:
                a = [pass_at_k(tab[(pre, p)].n, tab[(pre, p)].c(grade), k) for p in pids]
                z = [pass_at_k(tab[(final, p)].n, tab[(final, p)].c(grade), k) for p in pids]
                res[f"{grade}_pass@{k}_pre"] = mean_ci(a, idx)
                res[f"{grade}_pass@{k}_final"] = mean_ci(z, idx)
                res[f"{grade}_pass@{k}_diff"] = mean_ci(np.subtract(z, a), idx)
        res["models"] = {
            "pre": summarize(tab[(pre, p)] for p in pids),
            "final": summarize(tab[(final, p)] for p in pids),
        }
        out["groups"][g] = res
    out["warnings"] = error_warnings(out["groups"]["all"]["models"], "pre")
    d = out["groups"]["all"]["final_pass@1_diff"]
    out["R1"] = {
        "reading": "RL improves this set" if d["lo"] > 0 else "no clear improvement",
        "diff_pass@1": d,
    }
    return out


def print_benchmark(res: dict) -> None:
    print(f"benchmark level (stage A): {res['n_problems']} problems with both models")
    if res["missing"]:
        print(f"MISSING for one model ({len(res['missing'])}):", " ".join(res["missing"]))
    print(f"{'group':15s} {'n':>4s}  {'pre p@1':>7s} {'fin p@1':>7s}  {'diff p@1 [95% CI]':26s}"
          f" {'pre p@4':>7s} {'fin p@4':>7s}")  # fmt: skip
    for g, r in res["groups"].items():
        p1 = f"{pct(r['final_pass@1_pre']['value'])} {pct(r['final_pass@1_final']['value'])}"
        p4 = f"{pct(r['final_pass@4_pre']['value'])} {pct(r['final_pass@4_final']['value'])}"
        print(f"{g:15s} {r['n']:4d}  {p1}  {ci_str(r['final_pass@1_diff']):26s} {p4}")
    print(f"R1: {res['R1']['reading']} (pass@1 difference {ci_str(res['R1']['diff_pass@1'])})")
    print_models(res["groups"]["all"]["models"])
    sec = res.get("secondary_A_plus_B")
    if sec:
        print(f"{sec['label']}: pass@1 difference {ci_str(sec['all']['final_pass@1_diff'])}")
    for w in res["warnings"]:
        print("WARNING", w)


def print_models(models: dict[str, dict]) -> None:
    for name, s in models.items():
        if not s.get("draws"):
            continue
        e = s["errors"]
        print(f"  {name:>6}: {s['draws']} draws; cut at the cap {pct(s['cut_share']).strip()}, "
              f"premature stop {pct(s['premature_share']).strip()}, finished with an answer "
              f"{pct(s['answered_share']).strip()}; boxed {pct(s['boxed_share']).strip()}; "
              f"{s['mean_tokens']:.0f} tokens; grader time-outs {e['timeout']}, worker deaths "
              f"{e['worker']}, parse failures {e['parse']}")  # fmt: skip


def flat_rows(prefix: dict, d: dict) -> list[dict]:
    rows = []
    for key, v in d.items():
        if isinstance(v, dict) and "value" in v:
            rows.append({**prefix, "quantity": key, **v})
        elif isinstance(v, dict):
            rows += flat_rows({**prefix, "part": key}, v)
        elif isinstance(v, int | float | str) and key not in ("pids",):
            rows.append({**prefix, "quantity": key, "value": v})
    return rows


# ------------------------------------------------------------------------------- pass@k curves


def finishing_limited(tab: dict, pid: str, pre: int = PRE) -> bool | None:
    """At least half of the pre-RL model's 16 stage-C draws truncated (None without them)."""
    d = tab.get((pre, pid))
    if d is None:
        return None
    return d.trunc() >= FIN_LIMITED


def curve(tab: dict, pids: Sequence[str], problems: dict, *, ks: Sequence[int], n_draws: int,
          checkpoints: Sequence[int] = CHECKPOINTS, pre: int = PRE, final: int = FINAL,
          seed: int = SEED, b: int = B, split_finishing: bool = True,
          what: str = "curve") -> dict:  # fmt: skip
    """pass@k per checkpoint with intervals, the equal-k gain final - pre-RL and the gap
    pass@kmax - pass@1 per checkpoint (described), for several problem subsets and grades."""
    steps = [s for s in checkpoints if any((s, p) in tab for p in pids)]
    check_draws(tab, pids, steps, n_draws, what)
    stray = sorted({p for (_, p) in tab} - set(pids))
    kmax = max(ks)
    out: dict = {"steps": steps, "ks": list(ks), "n_draws": n_draws, "variants": {},
                 "not_sampled": [s for s in checkpoints if s not in steps],
                 "ignored_pids": stray}  # fmt: skip
    ints = [p for p in pids if problems[p]["answer_type"] == "integer"]
    variants = {
        "final/all": ("final", list(pids)),
        "rl/all": ("rl", list(pids)),
        "final/integer": ("final", ints),
        "rl/integer": ("rl", ints),
    }
    if split_finishing and pre in steps:
        lim = [p for p in pids if finishing_limited(tab, p, pre)]
        variants["final/finishing-limited"] = ("final", lim)
        variants["final/not-finishing-limited"] = ("final", [p for p in pids if p not in lim])
    for vi, (name, (grade, ps)) in enumerate(variants.items()):
        v: dict = {"grade": grade, "n": len(ps), "pids": ps, "by_step": {}}
        if not ps:
            out["variants"][name] = v
            continue
        idx = boot_index(len(ps), b, seed + vi)
        per_step = {}
        for s in steps:
            per = {k: np.array([pass_at_k(tab[(s, p)].n, tab[(s, p)].c(grade), k) for p in ps])
                   for k in ks}  # fmt: skip
            per_step[s] = per
            v["by_step"][s] = {
                **{f"pass@{k}": mean_ci(per[k], idx) for k in ks},
                "gap": mean_ci(per[kmax] - per[1], idx),
                "summary": summarize(tab[(s, p)] for p in ps),
            }
        if pre in per_step and final in per_step:
            v["diff_by_k"] = {k: mean_ci(per_step[final][k] - per_step[pre][k], idx) for k in ks}
            v["gap_change"] = mean_ci(
                (per_step[final][kmax] - per_step[final][1])
                - (per_step[pre][kmax] - per_step[pre][1]),
                idx,
            )
        out["variants"][name] = v
    v0 = out["variants"]["final/all"]
    if v0.get("by_step"):
        out["warnings"] = error_warnings(
            {str(s): r["summary"] for s, r in v0["by_step"].items()}, str(steps[0])
        )
    else:
        out["warnings"] = []
    return out


def print_curve(res: dict, title: str, skip: Sequence[str] = ("rl/integer",)) -> None:
    ks = res["ks"]
    for name, v in res["variants"].items():
        if name in skip or not v.get("by_step"):
            continue
        print(f"\n{title}, {name} ({v['n']} problems)")
        print(f"{'step':>5s} " + " ".join(f"{'p@' + str(k):>7s}" for k in ks)
              + f"  {'gap (described) [95% CI]':26s} {'trunc':>6s} {'tokens':>7s}")  # fmt: skip
        for s, r in v["by_step"].items():
            cells = " ".join(pct(r[f"pass@{k}"]["value"]).rjust(7) for k in ks)
            sm = r["summary"]
            tail = f"{ci_str(r['gap']):26s} {pct(sm['truncated_share'])} {sm['mean_tokens']:7.0f}"
            print(f"{s:5d} {cells}  {tail}")
        if "diff_by_k" in v:
            print("gain final - pre-RL at equal k: "
                  + "; ".join(f"k={k} {ci_str(c)}" for k, c in v["diff_by_k"].items()))  # fmt: skip
    if res["not_sampled"]:
        print("checkpoints not sampled yet:", res["not_sampled"])
    for w in res["warnings"]:
        print("WARNING", w)


R2_NOTE = ("R2 is descriptive: on a set chosen for a large pass@1 gain, the gap pass@32 - pass@1 "
           "shrinks almost whatever RL did, because pass@32 cannot pass 100 %.")  # fmt: skip


def unselected_reading(v: dict) -> str:
    ch = v.get("gap_change")
    if not ch:
        return "incomplete"
    if ch["hi"] < 0:
        return "narrows"
    if ch["lo"] > 0:
        return "widens"
    return "no detectable change"


# -------------------------------------------------------------------------------------- stage D


def read_labels(path: Path, model_labels: dict[str, int] | None = None, pre: int = PRE) -> dict:
    """Reader labels of pre-RL successes: CSV with pid, chunk, i, label (sound | flawed | guess)
    and optionally model or job (rows of other models, e.g. decoys, are dropped)."""
    model_labels = model_labels or LABELS
    out: dict[tuple[str, int, int], str] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("model") and step_of({"model": r["model"]}, model_labels) != pre:
                continue
            if r.get("job") and step_of({"model": job_stage(r["job"])[2]}, model_labels) != pre:
                continue
            lab = r["label"].strip().lower()
            if lab not in ("sound", "flawed", "guess"):
                raise ValueError(f"unknown label {lab!r}")
            key = (r["pid"], int(r["chunk"]), int(r["i"]))
            if out.get(key, lab) != lab:
                raise ValueError(f"two labels for {key}")
            out[key] = lab
    return out


def sample_id(r: dict) -> dict:
    return {"model": r["model"], "job": r["job"], "chunk": r["chunk"], "i": r["i"]}


NOT_REACHED = f"not reached in {FRESH_MAX}"
CUT_SHORT = "cut short by the budget"


def d_problem(pid: str, c: Draws, d: Draws, labels: dict | None, *,
              budget_stop: bool = False) -> dict:  # fmt: skip
    """The stage-D state of one curated problem (pre-RL draws only).

    Successes are read in draw order until 2 are sound. A problem draws rounds of 32 (at most 7,
    256 fresh draws with its 32 stage-C draws) until the round in which its fresh successes not
    rejected by readers reach 4: it enters stage D when its 32 stage-C draws hold fewer than 4
    successes, and later whenever readers reject enough of them. Two sound successes decide
    "reached" but do not stop drawing, so every problem that stops before 256 draws has at least
    4 primary-grade successes (the pre-RL pass@k curve relies on this). With budget_stop (the
    controller starts no new round), a problem that would still draw is "cut short by the
    budget" at its own number of draws, unless it is already reached."""
    if c.n != C_DRAWS:
        raise ValueError(f"{pid}: {c.n} pre-RL stage-C draws, not {C_DRAWS}")
    warnings = []
    d_rows = d.rows[:D_MAX]
    if d.n > D_MAX:
        warnings.append(f"{pid}: {d.n - D_MAX} stage-D draws beyond {D_MAX} (ignored)")
    fresh = c.rows + d_rows
    labels = labels or {}
    succ = [(j + 1, r) for j, r in enumerate(fresh) if r["final"]]
    lab = [labels.get((pid, int(r["chunk"]), int(r["i"]))) for _, r in succ]
    sound_at = [j for (j, _), lb in zip(succ, lab, strict=True) if lb == "sound"]
    sound = len(sound_at)
    rejected = sum(lb in ("flawed", "guess") for lb in lab)
    unread = [r for (_, r), lb in zip(succ, lab, strict=True) if lb is None]
    n_fresh = len(fresh)
    partial = len(d_rows) not in (0, *D_BOUNDS)
    wants = n_fresh < FRESH_MAX and (partial or len(succ) - rejected < D_STOP)
    next_draws = 0
    if wants and not budget_stop:
        next_draws = min(bnd for bnd in D_BOUNDS if bnd > len(d_rows)) - len(d_rows)
    # read only when reading can still decide the problem (enough unread successes left)
    if sound < NEED_SOUND and sound + len(unread) >= NEED_SOUND:
        to_read = unread[: NEED_SOUND - sound]
    else:
        to_read = []
    if sound >= NEED_SOUND:
        status = "reached"
    elif to_read:
        status = "pending"
    elif n_fresh >= FRESH_MAX:
        status = NOT_REACHED
    elif wants and budget_stop:
        status = CUT_SHORT
    else:
        status = "pending"
    # the same before any reading: every primary-grade success counted
    if len(succ) >= NEED_SOUND:
        provisional = "reached"
    elif n_fresh >= FRESH_MAX:
        provisional = NOT_REACHED
    elif budget_stop:
        provisional = CUT_SHORT
    else:
        provisional = "pending"
    return {
        "pid": pid, "c_successes": c.c(), "d_draws": len(d_rows), "fresh_draws": n_fresh,
        "successes": len(succ), "sound": sound, "rejected": rejected, "unread": len(unread),
        "first_success": succ[0][0] if succ else None,
        "second_success": succ[1][0] if len(succ) > 1 else None,
        "second_sound": sound_at[1] if sound >= NEED_SOUND else None,
        "truncated_share": sum(is_truncated(r) for r in fresh) / n_fresh,
        "cut_share": sum(is_cut(r) for r in fresh) / n_fresh,
        "entered_d": c.c() < D_STOP or bool(d_rows), "status": status,
        "provisional": provisional,
        "cp_upper": cp_upper(min(sound, NEED_SOUND), n_fresh),
        "drawing_done": not wants, "next_draws": next_draws,
        "to_read": [sample_id(r) for r in to_read],
        "warnings": warnings,
    }  # fmt: skip


def stage_d_next(c_tab: dict, d_tab: dict, pids: Sequence[str], labels: dict | None = None,
                 pre: int = PRE) -> dict[str, int]:  # fmt: skip
    """Draws the next stage-D round needs per problem (absent: nothing to draw now)."""
    out = {}
    for p in pids:
        st = d_problem(p, c_tab[(pre, p)], d_tab.get((pre, p), Draws()), labels)
        if st["next_draws"]:
            out[p] = st["next_draws"]
    return out


def outcome(row: dict, sound: bool) -> str:
    at = row["second_sound"] if sound else row["second_success"]
    status = row["status"] if sound else row["provisional"]
    if status == "reached" and at is not None:
        within = C_DRAWS if at <= C_DRAWS else FRESH_MAX
        return f"pre-RL solves within {within}"
    return status


def r3(rows: list[dict], c_tab: dict, n_screened: int, *, sound: bool, final: int = FINAL,
       seed: int = SEED, b: int = B) -> dict:  # fmt: skip
    """The R3 tallies and verdict (sound = after reading; else every primary success counts).
    Problems cut short by the budget are counted apart: neither reached nor in U."""
    key = "status" if sound else "provisional"
    res: dict = {"counts": {}}
    for gname, keep in (("all", None), ("finishing-limited", True),
                        ("not finishing-limited", False)):  # fmt: skip
        rs = [r for r in rows if keep is None or r["finishing_limited"] is keep]
        res["counts"][gname] = dict(Counter(outcome(r, sound) for r in rs)) | {"n": len(rs)}
    have_final = [r for r in rows if (final, r["pid"]) in c_tab]
    nc = [r for r in have_final if c_tab[(final, r["pid"])].c() >= NC_MIN_SUCC]
    u = [r for r in nc if r[key] == NOT_REACHED]
    cut = [r for r in nc if r[key] == CUT_SHORT]
    pending = [r for r in nc if r[key] == "pending"]
    decided = len(nc) - len(cut)
    if len(have_final) < len(rows):
        verdict = "incomplete: final-model stage-C draws missing"
    elif pending:
        verdict = f"incomplete: {len(pending)} problems still pending"
    elif decided < NC_MIN:
        verdict = "too few problems for a verdict (counts only)"
    elif len(u) / decided <= U_LOW:
        verdict = f"no reach found at {FRESH_MAX} draws, as Yue et al. report for maths"
    elif len(u) / decided >= U_HIGH:
        verdict = "reach on a substantial share"
    else:
        verdict = "mixed"
    res.update({
        "Nc": len(nc), "Nc_decided": decided,
        "U": len(u), "U_share_of_Nc": len(u) / decided if decided else None,
        "U_pids": [r["pid"] for r in u],
        "U_finishing_limited": sum(bool(r["finishing_limited"]) for r in u),
        "U_not_finishing_limited": sum(r["finishing_limited"] is False for r in u),
        "U_share_of_screened": len(u) / n_screened if n_screened else None,
        "cut_short": [{"pid": r["pid"], "draws": r["fresh_draws"], "sound": r["sound"],
                       "cp_upper": r["cp_upper"]} for r in cut],
        "U_share_if_cut_short_unreached": (len(u) + len(cut)) / len(nc) if nc else None,
        "verdict": verdict,
    })  # fmt: skip
    res["final_pass@1"] = {}
    for gi, name in enumerate(("reached", NOT_REACHED)):
        ps = [r["pid"] for r in have_final if r[key] == name]
        vals = [pass_at_k(c_tab[(final, p)].n, c_tab[(final, p)].c(), 1) for p in ps]
        res["final_pass@1"][name] = (
            mean_ci(vals, boot_index(len(vals), b, seed + gi)) if vals else None
        )
    return res


def yue_pre(rows: list[dict], c_tab: dict, d_tab: dict, *, pre: int = PRE, seed: int = SEED,
            b: int = B) -> dict:  # fmt: skip
    """The pre-RL model's pass@k for k = 1 ... 256 on the curated set (primary grade).

    Each problem uses the unbiased estimator up to its own number of fresh draws n. For k > n, a
    problem that stopped drawing after reaching 4 successes (in stage C or D) counts as solved;
    one that ran all 256 draws never needs this. A problem cut short or still drawing leaves pass@k
    undefined beyond its n, and the curve ends there. `bias_plugin` is the curve's largest
    possible upward bias from counting stopped problems as solved, at each k: the mean over
    problems of (1 - c/n)^k, the chance that k fresh draws at the observed rate c/n hold no
    success."""
    per: dict[str, tuple[int, int, bool]] = {}
    for r in rows:
        p = r["pid"]
        fresh = c_tab[(pre, p)].rows + d_tab.get((pre, p), Draws()).rows[:D_MAX]
        n, c = len(fresh), sum(bool(x["final"]) for x in fresh)
        stopped = r["drawing_done"]
        if stopped and n < FRESH_MAX and c < D_STOP:  # cannot happen under the stop rule
            raise ValueError(f"{p}: stopped at {n} draws with {c} successes")
        per[p] = (n, c, stopped)
    pids = list(per)
    idx = boot_index(len(pids), b, seed)
    out: dict = {"ks": list(KS_YUE), "points": {}, "bias_plugin": {}, "extrapolated": {},
                 "ends_at": KS_YUE[-1]}  # fmt: skip
    for k in KS_YUE:
        vals, bias, extra = [], [], 0
        for p in pids:
            n, c, stopped = per[p]
            if k <= n:
                vals.append(pass_at_k(n, c, k))
                bias.append(0.0)
            elif stopped:
                vals.append(1.0)
                bias.append((1 - c / n) ** k)
                extra += 1
            else:
                vals = []
                break
        if not vals:
            out["ends_at"] = k // 2
            break
        out["points"][k] = mean_ci(vals, idx)
        out["bias_plugin"][k] = float(np.mean(bias))
        out["extrapolated"][k] = extra
    return out


def solve_rates(rows: list[dict], c_tab: dict, d_tab: dict, *, pre: int = PRE,
                final: int = FINAL) -> list[dict]:  # fmt: skip
    """Per curated problem: the pre-RL model's solve rate over all its fresh draws and the final
    model's over its 32 stage-C draws (primary grade), each with an exact 95 % interval, sorted
    by the pre-RL rate. The stable summary on a small set (a descriptive output)."""
    out = []
    for r in rows:
        p = r["pid"]
        fresh = c_tab[(pre, p)].rows + d_tab.get((pre, p), Draws()).rows[:D_MAX]
        c = sum(bool(x["final"]) for x in fresh)
        lo, hi = cp_interval(c, len(fresh))
        row = {"pid": p, "finishing_limited": r["finishing_limited"], "pre_successes": c,
               "pre_draws": len(fresh), "pre_rate": c / len(fresh), "pre_lo": lo,
               "pre_hi": hi}  # fmt: skip
        if (final, p) in c_tab:
            z = c_tab[(final, p)]
            flo, fhi = cp_interval(z.c(), z.n)
            row.update(final_successes=z.c(), final_draws=z.n, final_rate=z.c() / z.n,
                       final_lo=flo, final_hi=fhi)  # fmt: skip
        out.append(row)
    return sorted(out, key=lambda x: (x["pre_rate"], x["pid"]))


def stage_d(c_tab: dict, d_tab: dict, pids: Sequence[str], problems: dict, *,
            labels: dict | None = None, n_screened: int | None = None, pre: int = PRE,
            final: int = FINAL, budget_stop: bool = False, seed: int = SEED,
            b: int = B) -> dict:  # fmt: skip
    """Per-problem stage-D state, R3 (after reading and provisional), R4 tallies and the pre-RL
    pass@k curve to k = 256."""
    rows, warnings = [], []
    for p in pids:
        if (pre, p) not in c_tab:
            raise ValueError(f"no pre-RL stage-C draws on {p}")
        st = d_problem(p, c_tab[(pre, p)], d_tab.get((pre, p), Draws()), labels,
                       budget_stop=budget_stop)  # fmt: skip
        warnings += st.pop("warnings")
        st.update(source=problems[p]["source"], answer_type=problems[p]["answer_type"],
                  finishing_limited=finishing_limited(c_tab, p, pre))  # fmt: skip
        rows.append(st)
    stray = sorted({p for (_, p) in d_tab} - set(pids))
    if stray:
        warnings.append(f"stage-D draws on {len(stray)} problems outside the curated set: {stray}")
    n_screened = n_screened if n_screened is not None else len(problems)
    out: dict = {"rows": rows, "warnings": warnings, "labels_given": labels is not None,
                 "budget_stop": budget_stop}  # fmt: skip
    out["R3"] = r3(rows, c_tab, n_screened, sound=True, final=final, seed=seed, b=b)
    out["R3_provisional"] = r3(rows, c_tab, n_screened, sound=False, final=final, seed=seed, b=b)
    out["cp_upper"] = {
        "draws": FRESH_MAX,
        "0 successes": cp_upper(0, FRESH_MAX),
        "1 success": cp_upper(1, FRESH_MAX),
    }
    nr = [r for r in rows if r["status"] == NOT_REACHED]
    n_nr = sum(r["fresh_draws"] for r in nr)
    out["R4"] = {
        "truncated_share_not_reached": (
            sum(r["truncated_share"] * r["fresh_draws"] for r in nr) / n_nr if n_nr else None
        ),
        "cut_share_not_reached": (
            sum(r["cut_share"] * r["fresh_draws"] for r in nr) / n_nr if n_nr else None
        ),
    }
    out["to_read"] = [{"pid": r["pid"], **s} for r in rows for s in r["to_read"]]
    out["next"] = {r["pid"]: r["next_draws"] for r in rows if r["next_draws"]}
    out["yue_pre"] = yue_pre(rows, c_tab, d_tab, pre=pre, seed=seed, b=b)
    out["solve_rates"] = solve_rates(rows, c_tab, d_tab, pre=pre, final=final)
    pre_d = [d for (s, _), d in d_tab.items() if s == pre]
    out["grader_stage_d"] = summarize(pre_d) if pre_d else {"draws": 0}
    return out


def print_stage_d(res: dict) -> None:
    print(f"{'pid':22s} {'C':>2s} {'D':>4s} {'succ':>4s} {'sound':>5s} {'rej':>3s} {'trunc':>6s} "
          f"{'fin-lim':>7s}  status (provisional)  next")  # fmt: skip
    for r in res["rows"]:
        print(f"{r['pid']:22s} {r['c_successes']:2d} {r['d_draws']:4d} {r['successes']:4d} "
              f"{r['sound']:5d} {r['rejected']:3d} {pct(r['truncated_share'])} "
              f"{'yes' if r['finishing_limited'] else 'no':>7s}  {r['status']} "
              f"({r['provisional']})  {r['next_draws'] or ''}")  # fmt: skip
    for name, key in (("after reading", "R3"), ("provisional, before reading", "R3_provisional")):
        r = res[key]
        print(f"\nR3 {name}: verdict: {r['verdict']}")
        for g, c in r["counts"].items():
            print(f"  {g}: " + ", ".join(f"{k} {v}" for k, v in c.items()))
        share = pct(r["U_share_of_Nc"]).strip() if r["U_share_of_Nc"] is not None else "n/a"
        print(f"  Nc = {r['Nc']} (final model >= {NC_MIN_SUCC}/{C_DRAWS}; {r['Nc_decided']} not "
              f"cut short), U = {r['U']} ({share} of those; {r['U_finishing_limited']} "
              f"finishing-limited, "
              f"{r['U_not_finishing_limited']} not; {pct(r['U_share_of_screened']).strip()} of all "
              f"screened problems)")  # fmt: skip
        for x in r["cut_short"]:
            print(f"  {x['pid']}: not reached in {x['draws']} draws (cut short by the budget; "
                  f"95 % upper bound {pct(x['cp_upper']).strip()})")  # fmt: skip
        for g, v in r["final_pass@1"].items():
            print(f"  final model pass@1 on '{g}': {ci_str(v)}")
    cp = res["cp_upper"]
    print(f"95 % upper bound (Clopper-Pearson, two-sided) on the pre-RL per-draw success rate in "
          f"{FRESH_MAX} draws: {pct(cp['0 successes']).strip()} with 0 successes, "
          f"{pct(cp['1 success']).strip()} with 1")  # fmt: skip
    print(f"'{NOT_REACHED}' means not reached in {FRESH_MAX} draws at this token cap, not "
          "impossible.")  # fmt: skip
    r4 = res["R4"]
    trunc, cut = pct(r4["truncated_share_not_reached"]), pct(r4["cut_share_not_reached"])
    print(f"R4: pre-RL draws truncated on 'not reached' problems {trunc} (cut at the cap {cut})")
    y = res["yue_pre"]
    if y["points"]:
        kmax = max(y["points"])
        print(f"pre-RL pass@k to k = {kmax}: " + "; ".join(
            f"k={k} {pct(v['value']).strip()}" for k, v in y["points"].items())
              + f"; largest plug-in bias from stopped problems "
              f"{pct(max(y['bias_plugin'].values())).strip()}")  # fmt: skip
    print("\nper-problem solve rate (primary grade), sorted by the pre-RL rate:")
    for x in res["solve_rates"]:
        fin = (f"final {x['final_successes']:2d}/{x['final_draws']} {pct(x['final_rate'])} "
               f"[{pct(x['final_lo']).strip()}, {pct(x['final_hi']).strip()}]"
               if "final_rate" in x else "final n/a")  # fmt: skip
        print(f"  {x['pid']:22s} pre-RL {x['pre_successes']:3d}/{x['pre_draws']:<3d} "
              f"{pct(x['pre_rate'])} [{pct(x['pre_lo']).strip()}, {pct(x['pre_hi']).strip()}]"
              f"  {fin}")  # fmt: skip
    print(f"next round: {len(res['next'])} problems, {sum(res['next'].values())} draws; "
          f"successes to read next: {len(res['to_read'])}")  # fmt: skip
    for w in res["warnings"]:
        print("WARNING", w)


# ------------------------------------------------------------------------------------------- CLI


def _dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=["benchmark", "curated", "stage-d", "unselected",
                                    "eval-settings"])  # fmt: skip
    for s in "abcdef":
        ap.add_argument(f"--stage-{s}", nargs="*", type=Path, default=[])
    ap.add_argument("--problems", type=Path, default=PROBLEMS)
    ap.add_argument("--curated", type=Path, default=SELECTION / "curated.pids")
    ap.add_argument("--unselected", type=Path, default=UNSELECTED)
    ap.add_argument("--labels", type=Path, help="R4 reader labels (CSV: pid, chunk, i, label)")
    ap.add_argument("--next", type=Path, help="stage-d: write the next round's pid:n list here")
    ap.add_argument("--budget-stop", action="store_true", help="stage-d: no new round will be "
                    "started (money spent reached $285); problems that would still draw are "
                    "reported as cut short at their own number of draws")  # fmt: skip
    ap.add_argument("--allow-missing", action="store_true", help="benchmark: go on without "
                    "problems that lack one model's draws (they are printed)")  # fmt: skip
    ap.add_argument("--label", action="append", default=[], help="model label NAME=STEP")
    ap.add_argument("--out", type=Path, default=RESULTS)
    a = ap.parse_args(argv)
    labels = parse_labels(a.label)
    problems = load_problems(a.problems)
    if a.cmd == "benchmark":
        tab_a = tally(a.stage_a, labels, "A")
        res = benchmark(tab_a, problems, allow_missing=a.allow_missing)
        res["inputs"] = {"stage_a": [str(p) for p in a.stage_a]}
        if a.stage_b:
            tab_ab = merge(tab_a, tally(a.stage_b, labels, "B"))
            sec = benchmark(tab_ab, problems, exact=None, allow_missing=a.allow_missing)
            res["secondary_A_plus_B"] = {
                "label": "stage A + B pooled (biased by design: stage B adds draws only to "
                "stage-A winners)",
                "all": sec["groups"]["all"],
            }
            res["inputs"]["stage_b"] = [str(p) for p in a.stage_b]
        print_benchmark(res)
        _dump(res, a.out / "benchmark.json")
        flat = [x for g, r in res["groups"].items() for x in flat_rows({"group": g}, r)]
        write_csv(a.out / "benchmark.csv", flat)
    elif a.cmd in ("curated", "unselected"):
        cur = a.cmd == "curated"
        pids = read_pids(a.curated if cur else a.unselected)
        tab = tally(a.stage_c if cur else a.stage_e, labels, "C" if cur else "E")
        res = curve(tab, pids, problems, ks=KS if cur else KS_E,
                    n_draws=C_DRAWS if cur else E_DRAWS, split_finishing=cur,
                    what="stage C" if cur else "stage E")  # fmt: skip
        if cur:
            res["R2_note"] = R2_NOTE
        else:
            res["reading"] = unselected_reading(res["variants"]["final/all"])
        print_curve(res, "curated set (stage C)" if cur else "unselected 40 (stage E)")
        print("\n" + (R2_NOTE if cur else f"stage E reading: the gap pass@8 - pass@1 "
                      f"{res['reading']} (low-powered: 40 problems)"))  # fmt: skip
        _dump(res, a.out / f"{a.cmd}.json")
        flat = [x for n, v in res["variants"].items() for x in flat_rows({"variant": n}, v)]
        write_csv(a.out / f"{a.cmd}_passk.csv", flat)
    elif a.cmd == "eval-settings":
        pids = read_pids(a.curated)
        tab_f = tally(a.stage_f, labels, "F")
        res = {"T0.6": curve(tab_f, pids, problems, ks=KS_F, n_draws=F_DRAWS,
                             checkpoints=(PRE, FINAL), what="stage F")}  # fmt: skip
        print_curve(res["T0.6"], "curated set at temperature 0.6, top_p 0.95 (stage F)",
                    skip=("rl/integer", "final/integer", "rl/all"))  # fmt: skip
        if a.stage_c:
            tab_c = tally(a.stage_c, labels, "C")
            res["T1.0"] = curve(
                tab_c, pids, problems, ks=KS, n_draws=C_DRAWS, checkpoints=(PRE, FINAL),
                what="stage C",
            )  # fmt: skip
            print_curve(res["T1.0"], "the same problems at temperature 1.0 (stage C)",
                        skip=("rl/integer", "final/integer", "rl/all"))  # fmt: skip
        _dump(res, a.out / "eval_settings.json")
    else:
        pids = read_pids(a.curated)
        c_tab = tally(a.stage_c, labels, "C")
        d_tab = tally(a.stage_d, labels, "D")
        if any(s != PRE for s, _ in d_tab):
            raise ValueError("stage-D files must hold pre-RL draws only")
        lab = read_labels(a.labels, labels) if a.labels else None
        res = stage_d(c_tab, d_tab, pids, problems, labels=lab, budget_stop=a.budget_stop)
        print_stage_d(res)
        _dump(res, a.out / "stage_d.json")
        write_csv(a.out / "stage_d.csv", [{k: v for k, v in r.items() if k != "to_read"}
                                          for r in res["rows"]])  # fmt: skip
        write_csv(a.out / "r4_to_read.csv", res["to_read"])
        write_csv(a.out / "solve_rates.csv", res["solve_rates"])
        if a.next is not None:
            a.next.write_text("".join(f"{p}:{n}\n" for p, n in res["next"].items()))
            print(f"next round -> {a.next}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
