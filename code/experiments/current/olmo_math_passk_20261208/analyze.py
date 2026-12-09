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
  ladder         Amendment 2, the halving ladder: per curated problem and checkpoint (training
                 order), the fresh draws at the end of the round in which successes not rejected
                 by readers first reach 4, else "not done within cap"; cap = max(32, P(n_prev)/2).
                 Inputs: stage C (any checkpoints so far), stage D (pre-RL), ladder rounds on
                 s0100/s0500 (L<r>_ or D<r>_ jobs, whole or in parts). --next writes the next
                 ladder round as `checkpoint pid n` lines (s0100 first; s0500 only once s0100 is
                 finished on the problem), never beyond the lowest cap the final state allows.
  ext-verify     Amendment 3: checks raw continuations against the stored raw draws (identity of
                 a draw cut at the cap, text and token-id prefix) and writes <out>/verified.json.

Amendment 3 (the extended budget): every analysis takes --extended EXTDIR (graded continuations,
*.jsonl, beside verified.json) and then also gives each reading with every draw cut at the cap
replaced by its continuation (R1x, curves, R3x with continuation-only successes listed for the
readers, the ladder on the primary caps). Every cut draw needs a continuation unless
--ext-partial (coverage printed; uncontinued draws count as failures). Stop rules (--next) never
use it. The benchmark also splits the pass@1 difference into finishing and accuracy when
finished (problem-level midpoint split, see DECOMP_METHOD), at both budgets.

Every bootstrap resamples problems (10,000 resamples, seed 20261208); intervals are percentile.

Usage:
  python analyze.py benchmark --stage-a A/*.jsonl [--stage-b B/*.jsonl] [--allow-missing]
  python analyze.py curated --stage-c C/*.jsonl [--curated selection/curated.pids]
  python analyze.py stage-d --stage-c C/*.jsonl [--stage-d D/*.jsonl] [--labels r4_labels.csv]
                    [--next next_round.pids] [--budget-stop]
  python analyze.py unselected --stage-e E/*.jsonl [--unselected problems/unselected40.pids]
  python analyze.py eval-settings --stage-f F/*.jsonl [--stage-c C/*.jsonl]
  python analyze.py ladder --stage-c C/*.jsonl --stage-d D/*.jsonl --ladder L/*.jsonl
                    [--labels r4_labels.csv] [--next next_ladder.txt] [--budget-stop]
  python analyze.py ext-verify --stored <stored samples.jsonl.gz> --continued <raw continuations>
                    --out EXTDIR
(all take --problems, --out results, --label NAME=STEP; the analyses take --extended EXTDIR
[--ext-partial])
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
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
from grade_math import err_kind, read_samples  # noqa: E402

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
B_DRAWS = 8  # stage B: 8 more draws per model on each candidate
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
REJECT = ("flawed", "guess")  # reader labels that reject a success
# Amendment 2 (the halving ladder): only these checkpoints may draw beyond stage C, in rounds of 32
LADDER_STEPS = (100, 500)
L_ROUND = 32
LADDER_STAGES = ("L", "D")  # ladder rounds: L<r>_<ckpt>, or D<r>_<ckpt> on a ladder checkpoint
# Amendment 3 (the extended budget): a continuation has the identity of the draw it continues
EXT_KEYS = ("pid", "model", "rev", "chunk", "i")
EXT_LABEL = ("EXTENDED BUDGET (Amendment 3, secondary): draws cut at 32,768 tokens replaced by "
             "their continuations (to 65,536)")  # fmt: skip

JOB_RE = re.compile(
    r"^(?P<stage>A|B|C|[DL](?P<round>[1-9][0-9]?)|E|F|T[0-9]{1,2})(?:p(?P<part>[1-9]))?"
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
    """A stage (or stage-D round) delivered in parts must have parts 1 ... m (m >= 2) and each
    problem in one part only. An unsplit job of the same round may stand beside parts 1 ... m
    (m >= 1) when no problem is in both: a round extended by hand to another problem (stage D
    round 3: `D3_dpo` and `D3p1_dpo`, PREREG run notes of 2026-12-09)."""
    groups: dict[tuple, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    for r in rows:
        letter, rnd, _ = job_stage(r["job"])
        if letter == "E":  # rounds, not parts (Amendment 4)
            continue
        groups[(letter, rnd, r["model"])][job_part(r["job"])].add(r["pid"])
    for (letter, rnd, model), parts in groups.items():
        name = f"{letter}{rnd or ''} {model}"
        have = sorted(parts)
        if have == [0]:
            continue
        numbered = [x for x in have if x]
        if numbered != list(range(1, len(numbered) + 1)) or (0 not in have and len(numbered) < 2):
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
        raise ValueError(f"job {job!r} is not <A|B|C|D<round>|L<round>|E|F>[p<part>]_<checkpoint>")
    letter = m.group("stage")[0]
    if letter == "T":
        raise ValueError(f"job {job!r} is a smoke test: never analysed")
    if letter == "E":  # Amendment 4: on stage E the p<k> suffix is round k, not a part
        return letter, int(m.group("part") or 0), m.group("ckpt")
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
    right = sum(bool(r["final"]) for r in rows if ending(r) == "answered")
    return {
        "draws": n,
        "cut_share": ends["cut"] / n,
        "premature_share": ends["premature"] / n,
        "answered_share": ends["answered"] / n,
        "correct_among_answered": right / ends["answered"] if ends["answered"] else None,
        "credited_unfinished_share": sum(bool(r["final"]) for r in rows if ending(r) != "answered")
        / n,  # fmt: skip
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


def read_rows(paths: Sequence[Path], stage: str | Sequence[str]) -> list[tuple[int, dict]]:
    """(round, row) for every row; refuses unparsable lines, rows of another stage, a job whose
    checkpoint is not the row's model, and a sample that appears twice. `stage` is one stage
    letter or several (ladder files: L or D)."""
    stages = (stage,) if isinstance(stage, str) else tuple(stage)
    out, seen = [], set()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for lineno, ln in enumerate(f, 1):
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{p}:{lineno}: truncated or unparsable line") from e
                letter, rnd, ckpt = job_stage(r["job"])
                if letter not in stages:
                    raise ValueError(f"{p}: job {r['job']} is stage {letter}, passed as stage "
                                     f"{'/'.join(stages)}")  # fmt: skip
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


def tally(paths: Sequence[Path], labels: dict[str, int] | None, stage: str | Sequence[str]) -> dict:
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
        res["decomposition"] = decompose(tab, pids, idx, pre=pre, final=final)
        out["groups"][g] = res
    out["warnings"] = error_warnings(out["groups"]["all"]["models"], "pre")
    d = out["groups"]["all"]["final_pass@1_diff"]
    out["R1"] = {
        "reading": "RL improves this set" if d["lo"] > 0 else "no clear improvement",
        "diff_pass@1": d,
    }
    return out


def _finish_parts(d: Draws) -> tuple[float, float | None, float]:
    """(f, a, r): share finished with a stated answer, share correct among those (None if none),
    share credited although unfinished."""
    fin = [r for r in d.rows if ending(r) == "answered"]
    a = sum(bool(r["final"]) for r in fin) / len(fin) if fin else None
    other = sum(bool(r["final"]) for r in d.rows if ending(r) != "answered") / d.n
    return len(fin) / d.n, a, other


DECOMP_METHOD = (
    "per problem, pass@1 = f a + r (f: share of draws finished with a stated answer; a: share "
    "correct among those; r: share credited although unfinished). Two-factor midpoint (Shapley) "
    "split, exact per problem: finishing = (f_F - f_0)(a_F + a_0)/2, accuracy when finished = "
    "(a_F - a_0)(f_F + f_0)/2, other = r_F - r_0. A model with no finished draw on a problem takes "
    "the other model's a there (neither: 0). Averaged over problems; problem bootstrap."
)


def decompose(tab: dict, pids: Sequence[str], idx: np.ndarray, *, pre: int = PRE,
              final: int = FINAL) -> dict:  # fmt: skip
    """The paired pass@1 difference final - pre-RL split into finishing and accuracy when
    finished, problem by problem (see DECOMP_METHOD); the three terms add up to the difference."""
    fin_t, acc_t, oth_t = [], [], []
    for p in pids:
        f0, a0, r0 = _finish_parts(tab[(pre, p)])
        f1, a1, r1 = _finish_parts(tab[(final, p)])
        if a0 is None:
            a0 = a1 if a1 is not None else 0.0
        if a1 is None:
            a1 = a0
        fin_t.append((f1 - f0) * (a1 + a0) / 2)
        acc_t.append((a1 - a0) * (f1 + f0) / 2)
        oth_t.append(r1 - r0)
    total = np.asarray(fin_t) + np.asarray(acc_t) + np.asarray(oth_t)
    return {
        "method": DECOMP_METHOD,
        "finishing": mean_ci(fin_t, idx),
        "accuracy_when_finished": mean_ci(acc_t, idx),
        "other": mean_ci(oth_t, idx),
        "total": mean_ci(total, idx),
    }


def print_decomposition(dec: dict, label: str = "") -> None:
    print(f"pass@1 difference split{label}: finishing {ci_str(dec['finishing'])}; accuracy when "
          f"finished {ci_str(dec['accuracy_when_finished'])}; other {ci_str(dec['other'])} "
          f"(sum {pct(dec['total']['value']).strip()})")  # fmt: skip


def print_bench_groups(groups: dict) -> None:
    print(f"{'group':15s} {'n':>4s}  {'pre p@1':>7s} {'fin p@1':>7s}  {'diff p@1 [95% CI]':26s}"
          f" {'pre p@4':>7s} {'fin p@4':>7s}")  # fmt: skip
    for g, r in groups.items():
        p1 = f"{pct(r['final_pass@1_pre']['value'])} {pct(r['final_pass@1_final']['value'])}"
        p4 = f"{pct(r['final_pass@4_pre']['value'])} {pct(r['final_pass@4_final']['value'])}"
        print(f"{g:15s} {r['n']:4d}  {p1}  {ci_str(r['final_pass@1_diff']):26s} {p4}")


def print_benchmark(res: dict) -> None:
    print(f"benchmark level (stage A): {res['n_problems']} problems with both models")
    if res["missing"]:
        print(f"MISSING for one model ({len(res['missing'])}):", " ".join(res["missing"]))
    print_bench_groups(res["groups"])
    print(f"R1: {res['R1']['reading']} (pass@1 difference {ci_str(res['R1']['diff_pass@1'])})")
    print_models(res["groups"]["all"]["models"])
    print_decomposition(res["groups"]["all"]["decomposition"])
    sec = res.get("secondary_A_plus_B")
    if sec:
        print(f"{sec['label']}: pass@1 difference {ci_str(sec['all']['final_pass@1_diff'])}")
    for w in res["warnings"]:
        print("WARNING", w)
    x = res.get("extended")
    if x:
        print("\n" + x["label"])
        print_bench_groups(x["groups"])
        print(f"R1x: {x['R1x']['reading']} (pass@1 difference {ci_str(x['R1x']['diff_pass@1'])})")
        print("  (at this budget 'cut at the cap' means the 65,536-token context was reached, or "
              "the draw was not continued)")  # fmt: skip
        print_models(x["groups"]["all"]["models"])
        print_decomposition(x["groups"]["all"]["decomposition"], " (extended budget)")
        if x.get("secondary_A_plus_B"):
            sx = x["secondary_A_plus_B"]
            print(f"{sx['label']}: pass@1 difference {ci_str(sx['all']['final_pass@1_diff'])}")
        for w in x["warnings"]:
            print("WARNING (extended)", w)


def print_models(models: dict[str, dict]) -> None:
    for name, s in models.items():
        if not s.get("draws"):
            continue
        e = s["errors"]
        print(f"  {name:>6}: {s['draws']} draws; cut at the cap {pct(s['cut_share']).strip()}, "
              f"premature stop {pct(s['premature_share']).strip()}, finished with an answer "
              f"{pct(s['answered_share']).strip()} (correct among those "
              f"{pct(s.get('correct_among_answered')).strip()}); boxed "
              f"{pct(s['boxed_share']).strip()}; "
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


def read_labels_all(path: Path, model_labels: dict[str, int] | None = None,
                    pre: int = PRE) -> dict[tuple[int, str, int, int], str]:  # fmt: skip
    """Reader labels: CSV with pid, chunk, i, label (sound | flawed | guess) and optionally model
    or job; {(step, pid, chunk, i): label}. A row without model or job is a pre-RL draw."""
    model_labels = model_labels or LABELS
    out: dict[tuple[int, str, int, int], str] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("model"):
                step = step_of({"model": r["model"]}, model_labels)
            elif r.get("job"):
                step = step_of({"model": job_stage(r["job"])[2]}, model_labels)
            else:
                step = pre
            lab = r["label"].strip().lower()
            if lab not in ("sound", "flawed", "guess"):
                raise ValueError(f"unknown label {lab!r}")
            key = (step, r["pid"], int(r["chunk"]), int(r["i"]))
            if out.get(key, lab) != lab:
                raise ValueError(f"two labels for {key[1:]} at step {step}")
            out[key] = lab
    return out


def read_labels(path: Path, model_labels: dict[str, int] | None = None, pre: int = PRE) -> dict:
    """Reader labels of pre-RL successes, {(pid, chunk, i): label} (rows of other models, e.g.
    decoys, are dropped)."""
    return {k[1:]: v for k, v in read_labels_all(path, model_labels, pre).items() if k[0] == pre}


def sample_id(r: dict) -> dict:
    out = {"model": r["model"], "job": r["job"], "chunk": r["chunk"], "i": r["i"]}
    if "ext" in r:  # extended view: a success found only by continuing a cut draw
        out["continuation_only"] = r["ext"] == "continued" and not r.get("primary_final")
    return out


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
    return passk_conv(per, KS_YUE, boot_index(len(per), b, seed))


def passk_conv(per: dict[str, tuple[int, int, bool]], ks: Sequence[int], idx: np.ndarray) -> dict:
    """Mean pass@k over problems given (n draws, c successes, stopped) per problem: the unbiased
    estimator for k <= n; for k > n a problem that stopped after reaching 4 successes counts as
    solved (Amendment 1's convention, with its plug-in bias at each k); any other problem ends the
    curve at the last k all problems allow."""
    pids = list(per)
    out: dict = {"ks": list(ks), "points": {}, "bias_plugin": {}, "extrapolated": {},
                 "ends_at": ks[-1] if pids else None}  # fmt: skip
    last = None
    for k in ks:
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
            out["ends_at"] = last
            break
        out["points"][k] = mean_ci(vals, idx)
        out["bias_plugin"][k] = float(np.mean(bias))
        out["extrapolated"][k] = extra
        last = k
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


def print_r3(r: dict, name: str) -> None:
    print(f"{name}: verdict: {r['verdict']}")
    for g, c in r["counts"].items():
        print(f"  {g}: " + ", ".join(f"{k} {v}" for k, v in c.items()))
    share = pct(r["U_share_of_Nc"]).strip() if r["U_share_of_Nc"] is not None else "n/a"
    print(f"  Nc = {r['Nc']} ({r['Nc_decided']} not cut short), U = {r['U']} ({share} of those)")


def print_stage_d_ext(x: dict) -> None:
    print("\n" + x["label"] + "; the draws are those of the primary stop rule")
    print_r3(x["R3x"], "R3x after reading")
    print_r3(x["R3x_provisional"], "R3x provisional, before reading")
    cont = [t for t in x["to_read"] if t.get("continuation_only")]
    print(f"successes to read at the extended budget: {len(x['to_read'])}, of which {len(cont)} "
          "found only by continuing a cut draw (r4_to_read_extended.csv)")  # fmt: skip
    pts = x["yue_pre"]["points"]
    if pts:
        k = max(pts)
        print(f"pre-RL pass@{k} at the extended budget: {ci_str(pts[k])}")
    for w in x["warnings"]:
        print("WARNING (extended)", w)


# ----------------------------------------------------------------- extended budget (Amendment 3)


def ident(r: dict) -> tuple:
    """A draw's identity across stages: (pid, model, rev, chunk, i). Chunk ids are 10,000 x the
    stage code + the draw, so they are unique per model and problem; the job is checked apart."""
    return tuple(r[k] for k in EXT_KEYS)


def src_job(r: dict) -> str:
    """The job of the draw a continuation continues (`src_job` in pod/math_cont.py rows)."""
    return r.get("src_job") or r["job"]


def _ids(s: str | None) -> bytes | None:
    return base64.b64decode(s) if s else None


def ext_verify(stored: Sequence[Path], continued: Sequence[Path]) -> dict:
    """Check raw continuation rows against the stored raw draws, before grading is trusted.

    A continuation (pod/math_cont.py: job = the continuation job X<stage>_<ckpt>, src_job = the
    original job) must have the identity of a stored draw cut at the cap (finish "length") of
    its src_job, a continuation job of the same stage letter and checkpoint, a text that starts
    with the stored text (a trailing U+FFFD of the stored text, a token cut inside a character,
    is ignored), full ids starting with the stored ids (if it has `ids`), n_prev equal to the
    stored tokens and ids_cont of n_tok - n_prev tokens (if it has them), at least the stored
    tokens, finish stop or length, and appear once. Returns the manifest."""
    cut: dict[tuple, dict] = {}
    cov: dict[str, Counter] = defaultdict(Counter)
    for p in stored:
        for r in read_samples(Path(p)):
            if r.get("finish") != "length":
                continue
            key = ident(r)
            if key in cut:
                raise ValueError(f"{p}: stored draw {key} appears twice")
            cut[key] = {"job": r["job"], "text": r["text"], "ids": r.get("ids"),
                        "n_tok": int(r["n_tok"])}  # fmt: skip
            cov[r["job"]]["cut"] += 1
    verified, seen = [], set()
    for p in continued:
        for r in read_samples(Path(p)):
            key, src = ident(r), src_job(r)
            s = cut.get(key)
            if s is None or s["job"] != src:
                raise ValueError(f"{p}: continuation {key} of {src} does not match a stored draw "
                                 "cut at the cap")  # fmt: skip
            if r["job"] != src:
                letter, _, ckpt = job_stage(src)
                if r["job"] != f"X{letter}_{ckpt}":
                    raise ValueError(f"{p}: continuation job {r['job']} for a draw of {src}")
            if key in seen:
                raise ValueError(f"{p}: continuation {key} appears twice")
            seen.add(key)
            if not r["text"].startswith(s["text"].rstrip("\ufffd")):
                raise ValueError(f"{p}: continuation {key}: text does not start with the stored "
                                 "text")  # fmt: skip
            a, b = _ids(s["ids"]), _ids(r.get("ids"))
            if a is not None and b is not None and not b.startswith(a):
                raise ValueError(f"{p}: continuation {key}: token ids do not start with the "
                                 "stored ids")  # fmt: skip
            if "n_prev" in r and int(r["n_prev"]) != s["n_tok"]:
                raise ValueError(f"{p}: continuation {key}: n_prev {r['n_prev']}, stored "
                                 f"{s['n_tok']}")  # fmt: skip
            new = _ids(r.get("ids_cont"))
            if new is not None and len(new) // 4 != int(r["n_tok"]) - s["n_tok"]:
                raise ValueError(f"{p}: continuation {key}: {len(new) // 4} new ids, not n_tok - "
                                 "stored")  # fmt: skip
            if int(r["n_tok"]) < s["n_tok"]:
                raise ValueError(f"{p}: continuation {key}: {r['n_tok']} tokens, fewer than the "
                                 f"stored {s['n_tok']}")  # fmt: skip
            if r.get("finish") not in ("stop", "length"):
                raise ValueError(f"{p}: continuation {key}: finish {r.get('finish')!r}")
            cov[src]["continued"] += 1
            sha = hashlib.sha256(r["text"].encode()).hexdigest()
            verified.append({**{k: r[k] for k in EXT_KEYS}, "job": r["job"], "src_job": src,
                             "stored_n_tok": s["n_tok"], "n_tok": int(r["n_tok"]),
                             "finish": r["finish"], "text_sha256": sha})  # fmt: skip
    return {
        "verified": verified,
        "coverage": {
            j: {"cut": c["cut"], "continued": c["continued"]} for j, c in sorted(cov.items())
        },  # fmt: skip
        "inputs": {"stored": [str(p) for p in stored], "continued": [str(p) for p in continued]},
    }


def read_ext(ext_dir: Path) -> dict[tuple, dict]:
    """Graded continuation rows: every *.jsonl under ext_dir, each listed (same job, tokens and
    finish) in ext_dir/verified.json from `ext-verify`, which also gives its src_job (the grader
    drops it). {identity: graded row with src_job}."""
    man_path = Path(ext_dir) / "verified.json"
    if not man_path.exists():
        raise ValueError(f"{man_path} missing: run `analyze.py ext-verify` first")
    ok = {ident(v): v for v in json.loads(man_path.read_text())["verified"]}
    out: dict[tuple, dict] = {}
    for p in sorted(Path(ext_dir).rglob("*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for lineno, ln in enumerate(f, 1):
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{p}:{lineno}: truncated or unparsable line") from e
                key = ident(r)
                v = ok.get(key)
                if v is None:
                    raise ValueError(f"{p}: continuation {key} is not in verified.json")
                jobs = (v.get("job"), v.get("src_job", v.get("job")))
                same = (int(r["n_tok"]), r["finish"]) == (v["n_tok"], v["finish"])
                if r["job"] not in jobs or not same:
                    raise ValueError(f"{p}: continuation {key} differs from verified.json")
                if key in out:
                    raise ValueError(f"{p}: continuation {key} appears twice")
                out[key] = {**r, "src_job": v.get("src_job", v.get("job", r["job"]))}
    return out


def extend_tab(tab: dict, ext: dict[tuple, dict], *, partial: bool = False,
               what: str = "") -> tuple[dict, dict]:  # fmt: skip
    """The same draws at the extended budget: each draw cut at the cap is replaced by its graded
    continuation (keeping the original job; the continuation job is kept as cont_job); draws not
    cut keep their grade. Every cut draw needs a continuation unless partial (then it counts as a
    failure, marked "not continued"); a continuation of a loaded job that matches no cut draw is
    refused. Returns (table, coverage)."""
    out, used, missing = {}, set(), []
    n_cut = 0
    for key, d in tab.items():
        rows = []
        for r in d.rows:
            if not is_cut(r):
                rows.append({**r, "ext": "not cut"})
                continue
            n_cut += 1
            x = ext.get(ident(r))
            if x is not None and x["src_job"] != r["job"]:
                raise ValueError(f"{what}: continuation {ident(r)} is of {x['src_job']}, the draw "
                                 f"of {r['job']}")  # fmt: skip
            if x is None:
                missing.append(ident(r))
                rows.append({**r, "final": False, "rl": False, "ext": "not continued",
                             "primary_final": bool(r["final"])})  # fmt: skip
            else:
                used.add(ident(r))
                rows.append({**x, "job": r["job"], "cont_job": x["job"], "ext": "continued",
                             "primary_final": bool(r["final"])})  # fmt: skip
        out[key] = Draws(rows)
    jobs = {r["job"] for d in tab.values() for r in d.rows}
    loaded = {(r["pid"], r["model"]) for d in tab.values() for r in d.rows}
    stray = [k for k, x in ext.items()
             if x["src_job"] in jobs and (k[0], k[1]) in loaded and k not in used]  # fmt: skip
    if stray:
        raise ValueError(f"{what}: {len(stray)} continuations match no draw cut at the cap: "
                         f"{stray[:3]}")  # fmt: skip
    if missing and not partial:
        raise ValueError(f"{what}: {len(missing)} of {n_cut} draws cut at the cap have no "
                         "continuation (--ext-partial counts them as failures): "
                         f"{missing[:3]}")  # fmt: skip
    cov = {"what": what, "cut": n_cut, "continued": n_cut - len(missing),
           "coverage": (n_cut - len(missing)) / n_cut if n_cut else 1.0,
           "partial": bool(missing)}  # fmt: skip
    return out, cov


def ext_note(covs: Sequence[dict]) -> str:
    parts = [f"{c['what']}: {c['continued']}/{c['cut']} cut draws continued" for c in covs]
    partial = any(c["partial"] for c in covs)
    head = EXT_LABEL + ("; PARTIAL COVERAGE, uncontinued cut draws count as failures"
                        if partial else "")  # fmt: skip
    return head + " (" + "; ".join(parts) + ")"


# ---------------------------------------------------------------------- the ladder (Amendment 2)


def pow2_ceil(n: int) -> int:
    """The smallest power of two not below n."""
    return 1 << max(0, (n - 1).bit_length())


def ladder_cap(n_prev: int) -> int:
    """A checkpoint's cap: half the previous checkpoint's draws, rounded up to a power of two
    first, never below stage C's 32."""
    return max(C_DRAWS, pow2_ceil(n_prev) // 2)


LADDER_FINISHED = ("done", "not done within cap", CUT_SHORT)


def rung(pid: str, step: int, rows: list[dict], labels: dict, *, cap: int, cap_final: bool,
         budget_stop: bool = False, can_draw: bool = False) -> dict:  # fmt: skip
    """One checkpoint on one problem: fresh draws in rounds of 32 (stage C is the first) until the
    round in which its successes not rejected by readers first reach 4 ("done at n"), or the cap.

    n_lb is the least number of draws the checkpoint can end with, given what is known now (the
    next checkpoint's cap is computed from it): it only grows as draws and reader labels arrive,
    so a round issued from it stays justified by the final caps."""
    n = len(rows)
    base = {"pid": pid, "step": step, "cap": cap, "cap_final": cap_final, "draws": n}
    if n == 0:
        return {**base, "status": "not sampled", "used": 0, "successes": 0, "done_at": None,
                "n_lb": C_DRAWS, "lo": None, "hi": None, "truncated_share": None,
                "cut_share": None, "next": 0, "warnings": []}  # fmt: skip
    if n > cap:
        raise ValueError(f"{pid} at step {step}: {n} draws, beyond its cap of {cap}")
    cnt, done_at = 0, None
    for j, r in enumerate(rows, 1):
        if r["final"] and labels.get((step, pid, int(r["chunk"]), int(r["i"]))) not in REJECT:
            cnt += 1
        if j % L_ROUND == 0 and cnt >= D_STOP:
            done_at = j
            break
    warnings = []
    if done_at is not None and n > done_at:
        warnings.append(f"{pid} at step {step}: {n - done_at} draws after it was done at "
                        f"{done_at} (ignored)")  # fmt: skip
    used = rows[:done_at] if done_at else rows
    if done_at is not None:
        status, n_lb = "done", done_at
    elif n >= cap and cap_final:
        status, n_lb = "not done within cap", cap
    elif budget_stop:
        status, n_lb = CUT_SHORT, n
    else:
        status, n_lb = "pending", min((n // L_ROUND + 1) * L_ROUND, cap)
    nxt = 0
    if can_draw and status == "pending" and n < cap:
        nxt = min(L_ROUND - n % L_ROUND, cap - n)
    c = sum(bool(r["final"]) for r in used)
    lo, hi = cp_interval(c, len(used))
    return {**base, "status": status, "used": len(used), "successes": c, "done_at": done_at,
            "n_lb": n_lb, "lo": lo, "hi": hi,
            "truncated_share": sum(is_truncated(r) for r in used) / len(used),
            "cut_share": sum(is_cut(r) for r in used) / len(used),
            "next": nxt, "warnings": warnings}  # fmt: skip


def ladder(c_tab: dict, d_tab: dict, l_tab: dict, pids: Sequence[str], *,
           labels: dict | None = None, budget_stop: bool = False,
           primary: dict | None = None, seed: int = SEED, b: int = B) -> dict:  # fmt: skip
    """The halving ladder on the curated problems, checkpoints in training order.

    The pre-RL model's draws are its stage C + D draws (cap 256); steps 100 and 500 add ladder
    rounds to their stage-C draws; later checkpoints have stage C only (their cap is always 32).
    labels: {(step, pid, chunk, i): label}. primary: the cells of the primary view, given for the
    extended budget, which keeps the primary caps, draws and stops (a stop rule never reads the
    extended grade) and reports where 4 extended successes first appear within those draws."""
    labels = labels or {}
    if any(s != PRE for s, _ in d_tab):
        raise ValueError("stage-D files must hold pre-RL draws only")
    for (s, p), d in l_tab.items():
        if s not in LADDER_STEPS:
            raise ValueError(f"ladder draws on {p} at step {s}: only steps {LADDER_STEPS} draw "
                             "beyond stage C")  # fmt: skip
        per_job = Counter(r["job"] for r in d.rows)
        if max(per_job.values(), default=0) > L_ROUND:
            raise ValueError(f"{p} at step {s}: more than {L_ROUND} draws in one ladder job")
    for (s, p), d in c_tab.items():
        if d.n != C_DRAWS:
            raise ValueError(f"{p} at step {s}: {d.n} stage-C draws, not {C_DRAWS}")
    for s, p in [*l_tab, *d_tab]:
        if (s, p) not in c_tab:
            raise ValueError(f"{p} at step {s}: draws beyond stage C without stage-C draws")
    ub, u = {}, FRESH_MAX
    for s in CHECKPOINTS:
        ub[s] = FRESH_MAX if s == PRE else ladder_cap(u)
        u = ub[s]
    cells: list[dict] = []
    warnings: list[str] = []
    for p in pids:
        prev: dict | None = None
        for s in CHECKPOINTS:
            extra = (d_tab if s == PRE else l_tab).get((s, p), Draws()).rows
            rows = c_tab.get((s, p), Draws()).rows + extra
            pc = primary[(s, p)] if primary is not None else None
            if s == PRE:
                cap, final = FRESH_MAX, True
            elif pc is not None:
                cap, final = pc["cap"], pc["cap_final"]
            else:
                assert prev is not None
                cap = ladder_cap(prev["n_lb"])
                final = prev["status"] in LADDER_FINISHED or cap == ub[s]
            can = (s in LADDER_STEPS and not budget_stop and (s, p) in c_tab
                   and (s == LADDER_STEPS[0] or prev is not None
                        and prev["status"] in LADDER_FINISHED))  # fmt: skip
            cell = rung(p, s, rows, labels, cap=cap, cap_final=final, budget_stop=budget_stop,
                        can_draw=can)  # fmt: skip
            w = cell.pop("warnings")
            if pc is not None:
                cell = _extended_cell(cell, pc, rows)
            else:
                warnings += w
            cells.append(cell)
            prev = cell
    stray = sorted({p for (_, p) in [*c_tab, *l_tab]} - set(pids))
    if stray:
        warnings.append(f"draws on {len(stray)} problems outside the curated set: {stray}")
    by = {(c["step"], c["pid"]): c for c in cells}
    passk = {}
    for si, s in enumerate(CHECKPOINTS):
        cs = [by[(s, p)] for p in pids]
        if not cs or any(c["status"] == "not sampled" for c in cs):
            continue
        ks = [k for k in KS_YUE if k <= max(c["cap"] for c in cs)]
        per = {c["pid"]: (c["used"], c["successes"], c.get("stopped", c["status"] == "done"))
               for c in cs}  # fmt: skip
        passk[s] = passk_conv(per, ks, boot_index(len(cs), b, seed + si))
    nxt = [(s, c["pid"], c["next"]) for s in LADDER_STEPS for c in cells
           if c["step"] == s and c["next"]]  # fmt: skip
    return {"cells": cells, "next": nxt, "passk": passk, "cap_upper": ub,
            "warnings": warnings, "budget_stop": budget_stop}  # fmt: skip


def _extended_cell(cell: dict, pc: dict, rows: list[dict]) -> dict:
    """A cell at the extended budget on the primary draws: where 4 extended successes first appear
    (done_at), counted over the draws the primary view used, with its stop for the pass@k
    convention."""
    used = rows[: pc["used"]]
    c = sum(bool(r["final"]) for r in used)
    lo, hi = cp_interval(c, len(used)) if used else (None, None)
    if cell["done_at"] is not None:
        status = "done"
    elif pc["status"] in ("pending", "not sampled", "not done within cap"):
        status = pc["status"]
    else:
        status = "not done in its draws"
    out = {**cell, "status": status, "used": len(used), "successes": c, "lo": lo, "hi": hi,
           "next": 0, "stopped": pc["status"] == "done"}  # fmt: skip
    if used:
        out["truncated_share"] = sum(is_truncated(r) for r in used) / len(used)
        out["cut_share"] = sum(is_cut(r) for r in used) / len(used)
    return out


def ladder_cell_str(c: dict) -> str:
    st = c["status"]
    if st == "done":
        return str(c["done_at"])
    if st == "not done within cap":
        return f">{c['cap']}"
    if st == CUT_SHORT:
        return f">{c['draws']}b"
    if st == "pending":
        return f"{c['draws']}/{c['cap']}{'' if c['cap_final'] else '+'}"
    if st == "not done in its draws":
        return f">{c['used']}*"
    return "-"


def print_ladder(res: dict, names: dict[int, str], title: str) -> None:
    print(f"\n{title}")
    print(f"{'pid':22s} " + " ".join(f"{names.get(s, s):>8}" for s in CHECKPOINTS))
    by: dict[str, dict[int, dict]] = defaultdict(dict)
    for c in res["cells"]:
        by[c["pid"]][c["step"]] = c
    for p, row in by.items():
        print(f"{p:22s} " + " ".join(f"{ladder_cell_str(row[s]):>8}" for s in CHECKPOINTS))
    print("cells: n = done at n draws (4 successes not rejected by readers); >cap = not done "
          "within its cap; d/cap = pending (+: the cap may still rise); >db = cut short by the "
          "budget; >n* = not done in the draws the primary view used; - = not sampled")  # fmt: skip
    for s, v in res["passk"].items():
        pts = "; ".join(f"k={k} {pct(x['value']).strip()}" for k, x in v["points"].items())
        print(f"  pass@k at step {s}: {pts}")
    for w in res["warnings"]:
        print("WARNING", w)


# ----------------------------------------------------------------- the reach test (Amendment 4)

# stage E rounds of the drawing model: E, Ep1, Ep2, Ep3 bring its total to 32, 64, 128, 256
E_ROUND_DRAWS = (32, 32, 64, 128)
E_SOLVER, E_SOLVER_DRAWS = 4, 32  # Ep4: the other model's 32 fresh draws (the "solver" round)
REACH_MAX, REACH_STOP, REACH_NEED = 256, 4, 2
DIRECTIONS = {"forward": (PRE, FINAL), "reverse": (FINAL, PRE)}  # (drawing model, solver)
REACH_DIR = SELECTION / "reach"
# Amendment 4a: Ep3 (to 256) only for problems with fewer than 2 successes at 128 draws; a problem
# with 2 or 3 successes after Ep2 stops at 128 and is reached
E_STOP128_ROUND = 2
REACHED_128 = "reached, stopped at 128 with 2 or 3 successes"
STOPPED_REJECTED = "stopped, fewer than 2 sound"


def e_tag(rnd: int) -> str:
    return "E" if rnd == 0 else f"Ep{rnd}"


def reach_sets(tab: dict, problems: dict, curated: Iterable[str], *, pre: int = PRE,
               final: int = FINAL) -> dict:  # fmt: skip
    """Amendment 4's sets from the primary grade over every stage-A and stage-B draw: forward =
    the final model solved the problem at least once and the pre-RL model never; reverse = the
    converse."""
    cur = set(curated)
    rows: list[dict] = []
    for p, prob in problems.items():
        a, z = tab.get((pre, p)), tab.get((final, p))
        if a is None or z is None:
            raise ValueError(f"{p}: no stage-A draws of one model")
        ca, cz = a.c(), z.c()
        if cz >= 1 and ca == 0:
            which = "forward"
        elif ca >= 1 and cz == 0:
            which = "reverse"
        else:
            continue
        rows.append({"pid": p, "set": which, "source": prob["source"],
                     "answer_type": prob["answer_type"], "curated": p in cur,
                     "pre_draws": a.n, "pre_successes": ca, "final_draws": z.n,
                     "final_successes": cz, "pre_truncated_share": a.trunc() / a.n,
                     "final_truncated_share": z.trunc() / z.n, "pre_cut_share": a.cut() / a.n,
                     "final_cut_share": z.cut() / z.n})  # fmt: skip
    return {
        "forward": [r["pid"] for r in rows if r["set"] == "forward"],
        "reverse": [r["pid"] for r in rows if r["set"] == "reverse"],
        "rows": rows,
    }


def read_sets(d: Path) -> dict[str, list[str]]:
    """The sampling sets written by reach-sets: forward (pre-RL draws in stage E), the curated
    forward problems (stages C and D), reverse (final model draws in stage E)."""
    d = Path(d)
    out = {k: read_pids(d / f"{k}.pids") for k in ("forward", "forward_curated", "reverse")}
    both = set(out["forward"]) & set(out["reverse"])
    if both or set(out["forward"]) & set(out["forward_curated"]):
        raise ValueError(f"{d}: a problem in two sets")
    return out


def read_e(paths: Sequence[Path], labels: dict[str, int] | None) -> dict[tuple, list[dict]]:
    """Stage-E rows by (step, pid, round), each in draw order."""
    labels = labels or LABELS
    out: dict[tuple, list[dict]] = defaultdict(list)
    for rnd, r in sorted(read_rows(paths, "E"), key=lambda t: (t[0], t[1]["chunk"], t[1]["i"])):
        out[(step_of(r, labels), r["pid"], rnd)].append(r)
    return dict(out)


def reach_state(e: dict, sets: dict, c_tab: dict | None = None, d_tab: dict | None = None, *,
                labels: dict | None = None, budget_stop: bool = False) -> dict:  # fmt: skip
    """Where the reach test stands: per direction and problem, the drawing model's fresh draws
    (stage E rounds; stages C + D for the curated forward problems), whether it stopped (the round
    in which its primary-grade successes reached 4; or, Amendment 4a, 2 or 3 successes at 128
    draws, since Ep3 is drawn only below 2), finished (stopped or 256 draws) or was cut short by
    the budget, the solver's draws; and the next jobs `(step, tag, pid, n)`. Refuses
    E draws of other checkpoints or tags, outside the sets, with a wrong count, after a stop, or
    a round that misses a problem still drawing. labels: pre-RL R4 labels (stage D's rule)."""
    c_tab, d_tab = c_tab or {}, d_tab or {}
    fwd, cur, rev = set(sets["forward"]), sets["forward_curated"], set(sets["reverse"])
    for (s, p, rnd), rows in e.items():
        if s not in (PRE, FINAL):
            raise ValueError(f"stage-E draws of step {s} on {p}: only the pre-RL and final model")
        if rnd > E_SOLVER:
            raise ValueError(f"tag {e_tag(rnd)} on {p}: stage E has E, Ep1-Ep3 and Ep4 only")
        drawing = rnd < E_SOLVER
        ok, name = (fwd, "forward") if (s == PRE) == drawing else (rev, "reverse")
        if p not in ok:
            raise ValueError(f"{e_tag(rnd)} draws of step {s} on {p}, which is not in the {name} "
                             "sampling set")  # fmt: skip
        want = E_ROUND_DRAWS[rnd] if drawing else E_SOLVER_DRAWS
        if len(rows) != want:
            raise ValueError(f"{e_tag(rnd)} step {s} on {p}: {len(rows)} draws, not {want}")
    out: dict = {"next": [], "budget_stop": budget_stop}
    for dname, (dm, sm) in DIRECTIONS.items():
        pids = [p for p in sets[dname]]
        probs: dict[str, dict] = {}
        active_after: dict[int, set[str]] = defaultdict(set)
        for p in pids:
            rows: list[dict] = []
            stopped = None
            stop128 = False
            last = -1
            for rnd in range(len(E_ROUND_DRAWS)):
                rr = e.get((dm, p, rnd))
                if rr is None:
                    later = [q for q in range(rnd + 1, len(E_ROUND_DRAWS)) if (dm, p, q) in e]
                    if later:
                        raise ValueError(f"{p}: {e_tag(later[0])} without {e_tag(rnd)}")
                    break
                if stopped is not None:
                    raise ValueError(f"{p}: {e_tag(rnd)} draws after it stopped at {stopped}")
                rows += rr
                last = rnd
                c_now = sum(bool(r["final"]) for r in rows)
                if c_now >= REACH_STOP or (rnd == E_STOP128_ROUND and c_now >= REACH_NEED):
                    stopped = len(rows)
                    stop128 = c_now < REACH_STOP
                elif len(rows) < REACH_MAX:
                    active_after[rnd].add(p)
            over = stopped is not None or len(rows) >= REACH_MAX
            probs[p] = {"rows": rows, "last": last, "stopped": stopped is not None,
                        "stop128": stop128, "over": over, "cut_short": budget_stop and not over,
                        "curated": False}  # fmt: skip
        present = {rnd for (s, _, rnd) in e if s == dm and rnd < E_SOLVER}
        for rnd in sorted(present):
            need = set(pids) if rnd == 0 else active_after[rnd - 1]
            have = {p for p in pids if (dm, p, rnd) in e}
            if need - have:
                raise ValueError(f"{dname}: round {e_tag(rnd)} lacks {sorted(need - have)}, still "
                                 "drawing")  # fmt: skip
        if dname == "forward":
            for p in cur:
                c, d = c_tab.get((dm, p)), d_tab.get((dm, p), Draws())
                if c is None:
                    probs[p] = {"rows": [], "last": -1, "stopped": False, "over": False,
                                "cut_short": budget_stop, "curated": True}  # fmt: skip
                    continue
                st = d_problem(p, c, d, labels, budget_stop=budget_stop)
                rows = c.rows + d.rows[:D_MAX]
                done = st["drawing_done"]
                probs[p] = {"rows": rows, "last": -1, "stopped": done and len(rows) < REACH_MAX,
                            "over": done, "cut_short": budget_stop and not done,
                            "curated": True}  # fmt: skip
        # the solver round: once every problem of this direction drawn in stage E is finished
        drawn = [p for p in pids]
        drawing_over = all(probs[p]["over"] for p in drawn)
        n_succ = {p: sum(bool(r["final"]) for r in probs[p]["rows"]) for p in drawn}
        solver_need = [p for p in drawn if probs[p]["over"] and n_succ[p] < REACH_NEED]
        have_solver = {p for p in pids if (sm, p, E_SOLVER) in e}
        if have_solver and (not drawing_over or have_solver != set(solver_need)):
            need = sorted(solver_need) if drawing_over else "not known yet (still drawing)"
            raise ValueError(f"{dname}: solver draws (Ep4) on {sorted(have_solver)}, but the "
                             f"problems that need them are {need}")  # fmt: skip
        for p, st in probs.items():
            if st["curated"]:
                fin = c_tab.get((sm, p))
                st["solver"] = fin.rows if fin is not None else []
                st["solver_from"] = "stage C" if fin is not None else None
            else:
                st["solver"] = e.get((sm, p, E_SOLVER), [])
                st["solver_from"] = "Ep4" if st["solver"] else None
        nxt: list[tuple] = []
        if not budget_stop:
            if not present:
                nxt = [(dm, "E", p, E_ROUND_DRAWS[0]) for p in pids]
            elif not drawing_over:
                rnd = max(present) + 1
                nxt = [(dm, e_tag(rnd), p, E_ROUND_DRAWS[rnd]) for p in pids
                       if not probs[p]["over"]]  # fmt: skip
            elif not have_solver:
                nxt = [(sm, e_tag(E_SOLVER), p, E_SOLVER_DRAWS) for p in solver_need]
        out[dname] = {"drawing": dm, "solver": sm, "problems": probs,
                      "drawing_over": drawing_over, "solver_need": solver_need}  # fmt: skip
        out["next"] += nxt
    return out


def reach_reading(state: dict, *, labels: dict | None = None, seed: int = SEED,
                  b: int = B) -> dict:  # fmt: skip
    """Reading R5 per direction: reached (at least 2 fresh successes of the drawing model; after
    reading, 2 sound; in its own row when it stopped at 128 with 2 or 3, Amendment 4a), not
    reached in 256, cut short by the budget, pending; split by
    finishing-limited (at least 16 of the first 32 draws truncated); the exact bound at the draws
    made, the solver's fresh rate, the pass@k curve to 256 (stopped-sampling convention of
    Amendment 1) and the successes to read (in draw order until two per problem)."""
    out: dict = {"labels_given": labels is not None}
    for di, dname in enumerate(DIRECTIONS):
        dstate = state[dname]
        dm = dstate["drawing"]
        rows_out, to_read = [], []
        for p, st in dstate["problems"].items():
            rows = st["rows"]
            n = len(rows)
            succ = [(j + 1, r) for j, r in enumerate(rows) if r["final"]]
            c = len(succ)
            lab = [(labels or {}).get((dm, p, int(r["chunk"]), int(r["i"]))) for _, r in succ]
            sound = sum(x == "sound" for x in lab)
            unread = [r for (_, r), x in zip(succ, lab, strict=True) if x is None]
            first = rows[: E_ROUND_DRAWS[0]]
            fin_lim = (sum(is_truncated(r) for r in first) >= len(first) // 2
                       if len(first) == E_ROUND_DRAWS[0] else None)  # fmt: skip
            reached = REACHED_128 if st.get("stop128") else "reached"
            if c >= REACH_NEED:
                prov = reached
            elif st["over"] and n >= REACH_MAX:
                prov = NOT_REACHED
            elif st["cut_short"]:
                prov = CUT_SHORT
            else:
                prov = "pending"
            if sound >= REACH_NEED:
                read = reached
            elif sound + len(unread) >= REACH_NEED:
                read = "pending"
            elif st["over"] and n >= REACH_MAX:
                read = NOT_REACHED
            elif st["cut_short"]:
                read = CUT_SHORT
            elif st["over"]:
                read = STOPPED_REJECTED
            else:
                read = "pending"
            if sound < REACH_NEED and sound + len(unread) >= REACH_NEED:
                to_read += [{"direction": dname, "pid": p, **sample_id(r)}
                            for r in unread[: REACH_NEED - sound]]  # fmt: skip
            sv = st["solver"]
            sc = sum(bool(r["final"]) for r in sv)
            slo, shi = cp_interval(sc, len(sv)) if sv else (None, None)
            rows_out.append({
                "pid": p, "curated": st["curated"], "draws": n, "successes": c,
                "first_success": succ[0][0] if succ else None,
                "second_success": succ[1][0] if c > 1 else None,
                "stopped": st["stopped"], "finished": st["over"], "status": prov,
                "status_after_reading": read if labels is not None else None,
                "sound": sound, "unread": len(unread),
                "cp_upper": cp_upper(c, n) if n and c < REACH_NEED else None,
                "finishing_limited": fin_lim,
                "truncated_share": sum(is_truncated(r) for r in rows) / n if n else None,
                "solver_from": st["solver_from"], "solver_draws": len(sv),
                "solver_successes": sc, "solver_rate": sc / len(sv) if sv else None,
                "solver_lo": slo, "solver_hi": shi,
            })  # fmt: skip
        res: dict = {"drawing_model": dm, "solver_model": dstate["solver"],
                     "n_problems": len(rows_out), "rows": rows_out, "to_read": to_read}  # fmt: skip
        keys = ("status", "status_after_reading") if labels is not None else ("status",)
        for key in keys:
            res[f"counts_{key}"] = {
                g: dict(Counter(r[key] for r in rows_out if keep is None
                                or r["finishing_limited"] is keep))  # fmt: skip
                for g, keep in (("all", None), ("finishing-limited", True),
                                ("not finishing-limited", False))
            }  # fmt: skip
        per = {r["pid"]: (r["draws"], r["successes"], r["stopped"]) for r in rows_out}
        if per and all(n for n, _, _ in per.values()):
            res["passk"] = passk_conv(per, KS_YUE, boot_index(len(per), b, seed + di))
        else:
            res["passk"] = {"ks": list(KS_YUE), "points": {}, "bias_plugin": {},
                            "extrapolated": {}, "ends_at": None}  # fmt: skip
        sv = [r for r in rows_out if r["solver_draws"]]
        res["solver_pooled"] = ({"problems": len(sv),
                                 "draws": sum(r["solver_draws"] for r in sv),
                                 "successes": sum(r["solver_successes"] for r in sv)}
                                if sv else None)  # fmt: skip
        out[dname] = res
    out["cp_upper_256"] = {"0 successes": cp_upper(0, REACH_MAX),
                           "1 success": cp_upper(1, REACH_MAX)}  # fmt: skip
    return out


def extend_state(state: dict, tabs_x: Sequence[dict]) -> dict:
    """The reach state at the extended budget: the same draws and stops, each draw replaced by
    its extended version (tabs from extend_tab)."""
    xmap = {ident(r): r for t in tabs_x for d in t.values() for r in d.rows}
    out = {k: v for k, v in state.items() if k not in DIRECTIONS}
    out["next"] = []
    for dname in DIRECTIONS:
        ds = dict(state[dname])
        ds["problems"] = {p: {**st, "rows": [xmap[ident(r)] for r in st["rows"]],
                              "solver": [xmap[ident(r)] for r in st["solver"]]}
                          for p, st in state[dname]["problems"].items()}  # fmt: skip
        out[dname] = ds
    return out


def print_reach(res: dict, names: dict[int, str], title: str) -> None:
    print(f"\n{title}")
    for dname in DIRECTIONS:
        r = res[dname]
        dm, sm = names.get(r["drawing_model"]), names.get(r["solver_model"])
        print(f"\n{dname}: {r['n_problems']} problems, drawn by {dm}; solver {sm}")
        print(f"  {'pid':24s} {'draws':>5s} {'succ':>4s} {'fin-lim':>7s}  status"
              f"{' (after reading)' if res['labels_given'] else ''}  bound  solver")  # fmt: skip
        for x in r["rows"]:
            bnd = pct(x["cp_upper"]).strip() if x["cp_upper"] is not None else ""
            sol = (f"{x['solver_successes']}/{x['solver_draws']} ({x['solver_from']})"
                   if x["solver_draws"] else "")  # fmt: skip
            fl = {True: "yes", False: "no", None: "?"}[x["finishing_limited"]]
            rd = f" ({x['status_after_reading']})" if res["labels_given"] else ""
            cur = " [curated]" if x["curated"] else ""
            print(f"  {x['pid'] + cur:24s} {x['draws']:5d} {x['successes']:4d} {fl:>7s}  "
                  f"{x['status']}{rd}  {bnd}  {sol}")  # fmt: skip
        for key in ("status", "status_after_reading"):
            if f"counts_{key}" in r:
                print(
                    f"  R5 counts ({'primary successes' if key == 'status' else 'after reading'}):"
                )
                for g, cnt in r[f"counts_{key}"].items():
                    print(f"    {g}: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
        pts = r["passk"]["points"]
        if pts:
            print(f"  pass@k of {dm}: " + "; ".join(f"k={k} {pct(v['value']).strip()}"
                                                     for k, v in pts.items()))  # fmt: skip
            bias = max(r["passk"]["bias_plugin"].values())
            print(f"  largest plug-in bias from problems stopped before 256 (counted as solved "
                  f"beyond their draws): {pct(bias).strip()}")  # fmt: skip
        sp = r["solver_pooled"]
        if sp:
            print(f"  solver {sm}: {sp['successes']}/{sp['draws']} fresh draws on "
                  f"{sp['problems']} problems")  # fmt: skip
        print(f"  successes to read: {len(r['to_read'])}")
    cp = res["cp_upper_256"]
    print(f"95 % upper bound (Clopper-Pearson) on a per-draw rate with 0 / 1 successes in 256 "
          f"draws: {pct(cp['0 successes']).strip()} / {pct(cp['1 success']).strip()}")  # fmt: skip


# ------------------------------------------------------------------------------------------- CLI


def _dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=["benchmark", "curated", "stage-d", "unselected",
                                    "eval-settings", "ladder", "ext-verify", "reach-sets",
                                    "reach"])  # fmt: skip
    for s in "abcdef":
        ap.add_argument(f"--stage-{s}", nargs="*", type=Path, default=[])
    ap.add_argument("--problems", type=Path, default=PROBLEMS)
    ap.add_argument("--curated", type=Path, default=SELECTION / "curated.pids")
    ap.add_argument("--unselected", type=Path, default=UNSELECTED)
    ap.add_argument("--labels", type=Path, help="R4 reader labels (CSV: pid, chunk, i, label)")
    ap.add_argument("--next", type=Path, help="stage-d: write the next round's `pid:n` lines "
                    "here; ladder: the next ladder round's `checkpoint pid n` lines")  # fmt: skip
    ap.add_argument("--budget-stop", action="store_true", help="stage-d, ladder: no new round "
                    "will be started (the budget rule); problems that would still draw are "
                    "reported as cut short at their own number of draws")  # fmt: skip
    ap.add_argument("--ladder", nargs="*", type=Path, default=[], help="ladder: graded ladder "
                    "rounds (L<r>_s0100, L<r>_s0500, or D<r>_ on those checkpoints)")  # fmt: skip
    ap.add_argument("--extended", type=Path, help="EXTDIR with graded continuations (*.jsonl) "
                    "and verified.json: every reading is also given at the extended "
                    "budget")  # fmt: skip
    ap.add_argument("--ext-partial", action="store_true", help="with --extended: allow cut "
                    "draws without a continuation (coverage printed; they count as "
                    "failures)")  # fmt: skip
    ap.add_argument("--sets", type=Path, default=REACH_DIR, help="reach: the folder reach-sets "
                    "wrote (forward.pids, forward_curated.pids, reverse.pids)")  # fmt: skip
    ap.add_argument("--stored", nargs="*", type=Path, default=[], help="ext-verify: the stored "
                    "raw samples (samples.jsonl.gz) of the continued jobs")  # fmt: skip
    ap.add_argument("--continued", nargs="*", type=Path, default=[], help="ext-verify: raw "
                    "continuation files")  # fmt: skip
    ap.add_argument("--allow-missing", action="store_true", help="benchmark: go on without "
                    "problems that lack one model's draws (they are printed)")  # fmt: skip
    ap.add_argument("--label", action="append", default=[], help="model label NAME=STEP")
    ap.add_argument("--out", type=Path, default=RESULTS)
    a = ap.parse_args(argv)
    labels = parse_labels(a.label)
    if a.cmd == "ext-verify":
        man = ext_verify(a.stored, a.continued)
        for job, c in man["coverage"].items():
            print(f"{job}: {c['continued']} of {c['cut']} draws cut at the cap continued")
        _dump(man, a.out / "verified.json")
        print(f"{len(man['verified'])} continuations verified -> {a.out / 'verified.json'}")
        return 0
    problems = load_problems(a.problems)
    ext = read_ext(a.extended) if a.extended else None
    names = {s: n for n, s in labels.items()}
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
        if ext is not None:
            tab_ax, cov_a = extend_tab(tab_a, ext, partial=a.ext_partial, what="stage A")
            rx = benchmark(tab_ax, problems, allow_missing=a.allow_missing)
            covs = [cov_a]
            res["extended"] = {"groups": rx["groups"], "R1x": rx["R1"], "warnings": rx["warnings"]}
            if a.stage_b:
                tab_bx, cov_b = extend_tab(tally(a.stage_b, labels, "B"), ext,
                                           partial=a.ext_partial, what="stage B")  # fmt: skip
                covs.append(cov_b)
                sx = benchmark(merge(tab_ax, tab_bx), problems, exact=None,
                               allow_missing=a.allow_missing)  # fmt: skip
                res["extended"]["secondary_A_plus_B"] = {
                    "label": "stage A + B pooled at the extended budget (biased by design)",
                    "all": sx["groups"]["all"],
                }
            res["extended"].update(label=ext_note(covs), coverage=covs)
        print_benchmark(res)
        _dump(res, a.out / "benchmark.json")
        flat = [x for g, r in res["groups"].items() for x in flat_rows({"group": g}, r)]
        if ext is not None:
            flat += [x for g, r in res["extended"]["groups"].items()
                     for x in flat_rows({"group": g, "budget": "extended"}, r)]  # fmt: skip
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
        title = "curated set (stage C)" if cur else "unselected 40 (stage E)"
        print_curve(res, title)
        print("\n" + (R2_NOTE if cur else f"stage E reading: the gap pass@8 - pass@1 "
                      f"{res['reading']} (low-powered: 40 problems)"))  # fmt: skip
        if ext is not None:
            tab_x, cov = extend_tab(tab, ext, partial=a.ext_partial,
                                    what="stage C" if cur else "stage E")  # fmt: skip
            rx = curve(tab_x, pids, problems, ks=KS if cur else KS_E,
                       n_draws=C_DRAWS if cur else E_DRAWS, split_finishing=cur,
                       what="stage C" if cur else "stage E")  # fmt: skip
            if not cur:
                rx["reading"] = unselected_reading(rx["variants"]["final/all"])
            res["extended"] = {"label": ext_note([cov]), "coverage": [cov], **rx}
            print("\n" + res["extended"]["label"])
            print_curve(rx, title + " at the extended budget")
            if not cur:
                print(f"stage E reading at the extended budget: {rx['reading']}")
            flat_x = [x for n, v in rx["variants"].items() for x in flat_rows({"variant": n}, v)]
            write_csv(a.out / f"{a.cmd}_passk_extended.csv", flat_x)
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
        if ext is not None:
            covs = []
            for key, tab_s, n_s, ks_s, stg in (("T0.6", tab_f, F_DRAWS, KS_F, "F"),
                                               ("T1.0", tab_c if a.stage_c else None, C_DRAWS,
                                                KS, "C")):  # fmt: skip
                if tab_s is None:
                    continue
                tx, cov = extend_tab(tab_s, ext, partial=a.ext_partial, what=f"stage {stg}")
                covs.append(cov)
                res[f"{key}_extended"] = curve(
                    tx,
                    pids,
                    problems,
                    ks=ks_s,
                    n_draws=n_s,
                    checkpoints=(PRE, FINAL),
                    what=f"stage {stg}",
                )
                print_curve(res[f"{key}_extended"], f"{key} at the extended budget",
                            skip=("rl/integer", "final/integer", "rl/all"))  # fmt: skip
            res["extended_label"] = ext_note(covs)
            print(res["extended_label"])
        _dump(res, a.out / "eval_settings.json")
    elif a.cmd == "reach-sets":
        tab_a = tally(a.stage_a, labels, "A")
        check_draws(tab_a, list(problems), (PRE, FINAL), A_DRAWS, "stage A")
        tab_b = tally(a.stage_b, labels, "B")
        b_pids = {p for _, p in tab_b}
        check_draws(tab_b, sorted(b_pids), (PRE, FINAL), B_DRAWS, "stage B")
        cur = read_pids(a.curated) if a.curated.exists() else []
        res = reach_sets(merge(tab_a, tab_b), problems, cur)
        res["inputs"] = {"stage_a": [str(p) for p in a.stage_a],
                         "stage_b": [str(p) for p in a.stage_b],
                         "curated": str(a.curated) if cur else None}  # fmt: skip
        a.out.mkdir(parents=True, exist_ok=True)
        curset = set(cur)
        files = {"forward": [p for p in res["forward"] if p not in curset],
                 "forward_curated": [p for p in res["forward"] if p in curset],
                 "reverse": [p for p in res["reverse"] if p not in curset]}  # fmt: skip
        for name, ps in files.items():
            (a.out / f"{name}.pids").write_text("".join(p + "\n" for p in ps))
        _dump(res, a.out / "reach_sets.json")
        write_csv(a.out / "reach_sets.csv", res["rows"])
        for name in ("forward", "reverse"):
            ps = res[name]
            cs = [p for p in ps if p in curset]
            print(f"{name}: {len(ps)} problems ({len(cs)} curated: {' '.join(cs) or '-'})")
        print(f"sampling sets -> {a.out}: forward.pids {len(files['forward'])}, "
              f"forward_curated.pids {len(files['forward_curated'])}, reverse.pids "
              f"{len(files['reverse'])}")  # fmt: skip
    elif a.cmd == "reach":
        sets = read_sets(a.sets)
        e = read_e(a.stage_e, labels)
        c_tab = tally(a.stage_c, labels, "C") if a.stage_c else {}
        d_tab = tally(a.stage_d, labels, "D") if a.stage_d else {}
        if any(s != PRE for s, _ in d_tab):
            raise ValueError("stage-D files must hold pre-RL draws only")
        cur = set(sets["forward_curated"])
        c_sub = {k: v for k, v in c_tab.items() if k[1] in cur and k[0] in (PRE, FINAL)}
        d_sub = {k: v for k, v in d_tab.items() if k[1] in cur}
        lab_pre = read_labels(a.labels, labels) if a.labels else None
        lab_all = read_labels_all(a.labels, labels) if a.labels else None
        state = reach_state(e, sets, c_sub, d_sub, labels=lab_pre, budget_stop=a.budget_stop)
        res = reach_reading(state, labels=lab_all)
        res["sets"] = sets
        res["next"] = [{"checkpoint": names.get(s, s), "tag": t, "pid": p, "n": n}
                       for s, t, p, n in state["next"]]  # fmt: skip
        print_reach(res, names, "reach test (Amendment 4, reading R5): primary grade at the "
                    "32,768-token cap")  # fmt: skip
        rows = [{"direction": d, **r} for d in DIRECTIONS for r in res[d]["rows"]]
        if ext is not None:
            gx, cov_e = extend_tab({k: Draws(v) for k, v in e.items()}, ext,
                                   partial=a.ext_partial, what="stage E")  # fmt: skip
            cx, cov_c = extend_tab(c_sub, ext, partial=a.ext_partial, what="stage C (curated)")
            dx, cov_d = extend_tab(d_sub, ext, partial=a.ext_partial, what="stage D (curated)")
            rx = reach_reading(extend_state(state, [gx, cx, dx]), labels=lab_all)
            res["extended"] = {"label": ext_note([cov_e, cov_c, cov_d]),
                               "coverage": [cov_e, cov_c, cov_d], **rx}  # fmt: skip
            print_reach(rx, names, res["extended"]["label"] + "; the primary draws and stops")
            xs = {(d, r["pid"]): r for d in DIRECTIONS for r in rx[d]["rows"]}
            for r in rows:
                x = xs[(r["direction"], r["pid"])]
                r.update(status_extended=x["status"], successes_extended=x["successes"],
                         solver_successes_extended=x["solver_successes"])  # fmt: skip
            write_csv(a.out / "reach_to_read_extended.csv",
                      rx["forward"]["to_read"] + rx["reverse"]["to_read"])  # fmt: skip
        nxt = state["next"]
        print(f"\nnext: {len(nxt)} lines, {sum(n for *_, n in nxt)} draws")
        _dump(res, a.out / "reach.json")
        write_csv(a.out / "reach.csv", rows)
        write_csv(
            a.out / "reach_to_read.csv", res["forward"]["to_read"] + res["reverse"]["to_read"]
        )
        if a.next is not None:
            a.next.write_text("".join(f"{names.get(s, s)} {t} {p} {n}\n" for s, t, p, n in nxt))
            print(f"next -> {a.next}")
    elif a.cmd == "ladder":
        pids = read_pids(a.curated)
        c_tab = tally(a.stage_c, labels, "C")
        d_tab = tally(a.stage_d, labels, "D")
        l_tab = tally(a.ladder, labels, LADDER_STAGES)
        lab_all = read_labels_all(a.labels, labels) if a.labels else None
        res = ladder(c_tab, d_tab, l_tab, pids, labels=lab_all, budget_stop=a.budget_stop)
        print_ladder(res, names, "ladder (Amendment 2): fresh draws each checkpoint needed for "
                     "4 successes, primary grade at the 32,768-token cap")  # fmt: skip
        rows = [{"checkpoint": names.get(c["step"], c["step"]), **c} for c in res["cells"]]
        if ext is not None:
            tabs_x, covs = [], []
            for tab_s, stg in ((c_tab, "stage C"), (d_tab, "stage D"), (l_tab, "ladder")):
                tx, cov = extend_tab(tab_s, ext, partial=a.ext_partial, what=stg)
                tabs_x.append(tx)
                covs.append(cov)
            prim = {(c["step"], c["pid"]): c for c in res["cells"]}
            rx = ladder(*tabs_x, pids, labels=lab_all, budget_stop=a.budget_stop, primary=prim)
            rx["next"] = []
            res["extended"] = {"label": ext_note(covs), "coverage": covs, **rx}
            print_ladder(rx, names, res["extended"]["label"] + "; the primary caps and draws")
            xs = {(c["step"], c["pid"]): c for c in rx["cells"]}
            for r in rows:
                x = xs[(r["step"], r["pid"])]
                r.update(status_extended=x["status"], done_at_extended=x["done_at"],
                         successes_extended=x["successes"])  # fmt: skip
        nxt = res["next"]
        print(f"next ladder round: {len(nxt)} lines, {sum(n for *_, n in nxt)} draws")
        _dump(res, a.out / "ladder.json")
        write_csv(a.out / "ladder.csv", rows)
        if a.next is not None:
            a.next.write_text("".join(f"{names.get(s, s)} {p} {n}\n" for s, p, n in nxt))
            print(f"next ladder round -> {a.next}")
    else:
        pids = read_pids(a.curated)
        c_tab = tally(a.stage_c, labels, "C")
        d_tab = tally(a.stage_d, labels, "D")
        if any(s != PRE for s, _ in d_tab):
            raise ValueError("stage-D files must hold pre-RL draws only")
        lab = read_labels(a.labels, labels) if a.labels else None
        res = stage_d(c_tab, d_tab, pids, problems, labels=lab, budget_stop=a.budget_stop)
        print_stage_d(res)
        if ext is not None:
            cx, cov_c = extend_tab(c_tab, ext, partial=a.ext_partial, what="stage C")
            dx, cov_d = extend_tab(d_tab, ext, partial=a.ext_partial, what="stage D")
            rx = stage_d(cx, dx, pids, problems, labels=lab, budget_stop=a.budget_stop)
            res["extended"] = {
                "label": ext_note([cov_c, cov_d]), "coverage": [cov_c, cov_d],
                "R3x": rx["R3"], "R3x_provisional": rx["R3_provisional"],
                "rows": [{k: r[k] for k in ("pid", "status", "provisional", "successes", "sound",
                                             "rejected", "unread", "fresh_draws")}
                         for r in rx["rows"]],
                "to_read": rx["to_read"], "yue_pre": rx["yue_pre"],
                "solve_rates": rx["solve_rates"], "warnings": rx["warnings"],
            }  # fmt: skip
            print_stage_d_ext(res["extended"])
            write_csv(a.out / "r4_to_read_extended.csv", rx["to_read"])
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
