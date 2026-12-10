"""Reach test: next-job lists and the per-problem table (PREREG Amendment 6, items 2 to 4).

Descriptive only. Rounds come as GRADED/<tag>/<ckpt>.jsonl: E, Ep1, Ep2, Ep3 of a direction's
drawing model, Ep4 = the other model's 32 solver draws (forward: dpo draws, s2300 solves; reverse:
the converse). Also SETS/*.pids, the screen SCREEN/{A,B}/{dpo,s2300}.jsonl and reader-label CSVs
(pid, model, job, chunk, i, label). The curated forward problems are left out (stages C and D).

  lists  .pids files with count, draws and tokens (draws x the model's mean n_tok on them in its
         rounds so far, else in the screen): reverse_Ep1 (needs E/s2300: fewer than 4 final-model
         successes in E); forward_Ep4 (needs E/dpo, Ep1/dpo: 0 or 1 pre-RL successes in E + Ep1);
         reverse_Ep4 (needs E/s2300, uses Ep1/s2300 if present: the same); deep_ranking.csv (needs
         Ep4/s2300; item 3) and forward_deep.pids (also --k K). Without --only, a list whose
         inputs are missing is skipped with a note (exit 0); with --only NAME ... it is refused.
  table  per direction and problem: the drawing model's successes / draws (total, per round), share
         cut at the cap, exact 95 % interval (bound = its upper end at 0 successes), the other
         model's screen and Ep4 successes, reader counts, a status; summaries; CSV and JSON.
Both refuse (exit 2) a round with the wrong draws for a problem (E 32, Ep1 32, Ep2 64, Ep3 128,
Ep4 32), rows outside the direction's set, an E missing a problem of the set, an Ep1 not on exactly
the problems with fewer than 4 successes in E, a later round without the earlier one, a missing
screen file, or conflicting labels.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

NAMES = {s: m for m, s in A.LABELS.items() if s in (A.PRE, A.FINAL)}
SOLVER = A.E_SOLVER  # round 4 = tag Ep4
WANT = (*A.E_ROUND_DRAWS, A.E_SOLVER_DRAWS)  # draws per problem in E, Ep1, Ep2, Ep3, Ep4
FIRST = (0, 1)  # rounds E and Ep1: the registered draws (Amendment 6 item 1)
DEEP_MIN = 4  # item 3: fewer solver successes than this -> not drawn deep
DEEP_DRAWS = A.E_ROUND_DRAWS[2] + A.E_ROUND_DRAWS[3]  # Ep2 + Ep3: 192 more, 256 in all
LISTS = ("reverse_Ep1", "forward_Ep4", "reverse_Ep4", "deep")
NEEDS = {"reverse_Ep1": [(0, A.FINAL)], "forward_Ep4": [(0, A.PRE), (1, A.PRE)],
         "reverse_Ep4": [(0, A.FINAL)],
         "deep": [(0, A.PRE), (1, A.PRE), (SOLVER, A.FINAL)]}  # fmt: skip
KINDS = ("sound", "flawed", "guess", "unread")
STATUSES = ("two sound in N draws", "one sound, all read", "no sound, all read",
            "successes unread", "no success in N draws")  # fmt: skip
WIDTHS = (20, 5, 5, 5, 6, 7, 20, 4, 6, 8, 5, 20, 15, 15, 0)  # printed table; left: 0, 9, 14


def fname(rnd: int, step: int) -> str:
    return f"{A.e_tag(rnd)}/{NAMES[step]}.jsonl"


def direction(step: int, rnd: int) -> str:
    return "forward" if (step == A.PRE) == (rnd < SOLVER) else "reverse"


def drawn(e: dict, step: int, pid: str, rounds: Iterable[int] = range(SOLVER)) -> list[dict]:
    """A model's rows on a problem in draw order: round, then (chunk, i)."""
    return [r for rnd in rounds for r in e.get((step, pid, rnd), [])]


def load_rounds(graded: Path, sets: dict) -> tuple[dict, set]:
    """{(step, pid, round): rows in draw order} and the (round, step) files present."""
    e: dict = {}
    have: set = set()
    for rnd in range(SOLVER + 1):
        for step in NAMES:
            path = Path(graded) / fname(rnd, step)
            if not path.exists():
                continue
            have.add((rnd, step))
            for (s, p, r), rows in A.read_e([path], None).items():
                if (s, r) != (step, rnd):
                    raise ValueError(f"{path}: rows of {A.e_tag(r)} {NAMES.get(s, s)}")
                d = direction(s, r)
                if p not in sets[d]:
                    raise ValueError(f"{path}: rows for {p}, which is not in {d}.pids")
                if len(rows) != WANT[r]:
                    raise ValueError(f"{path}: {p} has {len(rows)} draws, not {WANT[r]}")
                e[(s, p, r)] = rows
    for d, (dm, _) in A.DIRECTIONS.items():
        on = {rnd: {p for p in sets[d] if (dm, p, rnd) in e} for rnd in range(SOLVER)}
        c0 = {p: A.Draws(drawn(e, dm, p, (0,))).c() for p in sets[d]}
        want = {0: set(sets[d]), 1: {p for p, c in c0.items() if c < A.REACH_STOP}}
        for rnd in range(SOLVER):
            if (rnd, dm) not in have:
                continue
            if rnd and (rnd - 1, dm) not in have:
                raise ValueError(f"{fname(rnd, dm)} without {fname(rnd - 1, dm)}")
            if rnd < 2 and on[rnd] != want[rnd]:
                raise ValueError(f"{fname(rnd, dm)}: problems {sorted(on[rnd])}, but the "
                                 f"{d} problems drawing in it are {sorted(want[rnd])}")  # fmt: skip
            if rnd >= 2 and on[rnd] - on[rnd - 1]:
                raise ValueError(f"{fname(rnd, dm)}: {sorted(on[rnd] - on[rnd - 1])} have no "
                                 f"{A.e_tag(rnd - 1)} draws")  # fmt: skip
    return e, have


def load_screen(screen: Path) -> dict:
    """{(step, pid): Draws} over stages A and B, the screen that defined the sets."""
    paths = {st: [Path(screen) / st / f"{m}.jsonl" for m in NAMES.values()] for st in "AB"}
    missing = [str(p) for ps in paths.values() for p in ps if not p.exists()]
    if missing:
        raise ValueError(f"screen file missing: {', '.join(missing)}")
    return A.merge(*(A.tally(ps, None, st) for st, ps in paths.items()))


def load_labels(paths: Sequence[Path]) -> dict:
    """{(step, pid, chunk, i): label} over every CSV; one sample with two labels is refused."""
    out: dict = {}
    for path in paths:
        for k, v in A.read_labels_all(path).items():
            if out.get(k, v) != v:
                raise ValueError(f"{path}: {v} for {k[1:]} of step {k[0]}, elsewhere {out[k]}")
            out[k] = v
    return out


def read_counts(rows: Sequence[dict], step: int, pid: str, labels: dict) -> tuple[Counter, list]:
    """Reader labels of the primary successes in rows ("unread": none); 1-based sound indices."""
    cnt: Counter = Counter()
    sound_at = []
    for j, r in enumerate(rows, 1):
        if r["final"]:
            lab = labels.get((step, pid, int(r["chunk"]), int(r["i"])), "unread")
            cnt[lab] += 1
            if lab == "sound":
                sound_at.append(j)
    return cnt, sound_at


def status(n: int, cnt: Counter, sound_at: Sequence[int]) -> str:
    if len(sound_at) >= A.REACH_NEED:
        return f"two sound in {sound_at[A.REACH_NEED - 1]} draws"
    if not sum(cnt.values()):
        return f"no success in {n} draws"
    if cnt["unread"]:
        return "successes unread"
    return "one sound, all read" if sound_at else "no sound, all read"


def ci_str(c: int, n: int) -> str:
    if not n:
        return ""
    lo, hi = A.cp_interval(c, n)
    return f"{100 * c / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def table_row(d: str, p: str, e: dict, screen: dict, labels: dict) -> dict:
    dm, om = A.DIRECTIONS[d]
    dr = A.Draws(drawn(e, dm, p))
    c, n = dr.c(), dr.n
    lo, hi = A.cp_interval(c, n)
    cnt, sound_at = read_counts(dr.rows, dm, p, labels)
    scr, sol = screen.get((om, p), A.Draws()), A.Draws(e.get((om, p, SOLVER), []))
    scnt, _ = read_counts(scr.rows, om, p, labels)
    vcnt, _ = read_counts(sol.rows, om, p, labels)
    slo, shi = A.cp_interval(sol.c(), sol.n) if sol.n else (None, None)
    scr_labels = [labels.get((om, p, int(r["chunk"]), int(r["i"])), "unread")
                  for r in scr.rows if r["final"]]  # fmt: skip
    out = {"direction": d, "pid": p, "drawing": NAMES[dm], "successes": c, "draws": n}
    for rnd in range(SOLVER):
        rr = e.get((dm, p, rnd))
        out[A.e_tag(rnd)] = f"{A.Draws(rr).c()}/{len(rr)}" if rr else ""
    out.update(rate=c / n, lo=lo, hi=hi, bound=hi if c == 0 else None, cut_share=dr.cut() / n,
               other=NAMES[om], screen_successes=scr.c(), screen_draws=scr.n,
               screen_labels=",".join(scr_labels), solver_successes=sol.c(),
               solver_draws=sol.n, solver_lo=slo, solver_hi=shi)  # fmt: skip
    out.update({f"drawing_{k}": cnt[k] for k in KINDS})
    out.update({f"other_{k}": scnt[k] + vcnt[k] for k in KINDS})
    out["screen_read"] = bool(scr_labels) and "unread" not in scr_labels
    out["screen_sound"] = "sound" in scr_labels
    out["status"] = status(n, cnt, sound_at)
    return out


def line(vals: Sequence[str]) -> str:
    return "  " + " ".join(f"{v:<{w}}" if j in (0, 9, 14) else f"{v:>{w}}"
                           for j, (v, w) in enumerate(zip(vals, WIDTHS, strict=True)))  # fmt: skip


def cells(r: dict) -> list[str]:
    sv = (r["solver_successes"], r["solver_draws"])
    return [r["pid"], r["E"], r["Ep1"], r["Ep2"], r["Ep3"], f"{r['successes']}/{r['draws']}",
            ci_str(r["successes"], r["draws"]), f"{100 * r['cut_share']:.0f}%",
            f"{r['screen_successes']}/{r['screen_draws']}", r["screen_labels"] or "-",
            f"{sv[0]}/{sv[1]}" if sv[1] else "", ci_str(*sv),
            "/".join(str(r[f"drawing_{k}"]) for k in KINDS),
            "/".join(str(r[f"other_{k}"]) for k in KINDS), r["status"]]  # fmt: skip


def summary(rows: Sequence[dict]) -> dict:
    """Counts of each status (N listed) and, among problems whose other-model screen successes
    were all read, how many had a sound one."""
    st: dict = {k: {"count": 0, "N": []} for k in STATUSES}
    for r in rows:
        kind = re.sub(r"\d+", "N", r["status"])
        st[kind]["count"] += 1
        st[kind]["N"] += [int(x) for x in re.findall(r"\d+", r["status"])]
    read = [r for r in rows if r["screen_read"]]
    return {"problems": len(rows), "status": st, "screen_read": len(read),
            "screen_read_sound": sum(r["screen_sound"] for r in read)}  # fmt: skip


def print_summary(s: dict, title: str, other: str) -> None:
    parts = [f"{k} {v['count']}" + (f" (N = {', '.join(map(str, sorted(v['N'])))})"
                                    if v["N"] else "")
             for k, v in s["status"].items() if v["count"]]  # fmt: skip
    print(f"  {title} ({s['problems']} problems): " + "; ".join(parts))
    print(f"    {other}'s screen success read on {s['screen_read']} of them: "
          f"{s['screen_read_sound']} sound")  # fmt: skip


def table(a: argparse.Namespace, e: dict, have: set, sets: dict, screen: dict,
          labels: dict) -> int:  # fmt: skip
    res: dict = {"inputs": {k: str(getattr(a, k)) for k in ("graded", "sets", "screen")}
                 | {"labels": [str(p) for p in a.labels]}}  # fmt: skip
    rows_all = []
    for d, (dm, om) in A.DIRECTIONS.items():
        if (0, dm) not in have:
            print(f"\n{d}: no rows yet ({fname(0, dm)} missing)")
            res[d] = None
            continue
        rows = [table_row(d, p, e, screen, labels) for p in sets[d]]
        rows_all += rows
        dn, on = NAMES[dm], NAMES[om]
        print(f"\n{d}: {len(rows)} problems drawn by {dn}; other model {on} (screen, Ep4)")
        print(line(("pid", "E", "Ep1", "Ep2", "Ep3", "total", "rate [95 % CI]", "cut", "screen",
                    "label", "Ep4", "rate [95 % CI]", f"{dn} S/F/G/U", f"{on} S/F/G/U",
                    "status")))  # fmt: skip
        for r in rows:
            print(line(cells(r)))
        res[d] = {"rows": rows, "summary": summary(rows)}
        print_summary(res[d]["summary"], f"{d} summary", on)
        if d == "forward":
            res[d]["summary_screen_sound"] = summary([r for r in rows if r["screen_sound"]])
            print_summary(res[d]["summary_screen_sound"], f"forward, only problems whose {on} "
                          "screen success readers called sound", on)  # fmt: skip
    if not rows_all:
        raise ValueError(f"no round E under {a.graded}: nothing to tabulate")
    A.write_csv(a.out / "reach_table.csv", rows_all)
    A._dump(res, a.out / "reach_table.json")
    print(f"\n-> {a.out / 'reach_table.csv'}, {a.out / 'reach_table.json'}")
    return 0


def emit(out: Path, name: str, pids: Sequence[str], step: int, per: int, e: dict,
         screen: dict) -> None:  # fmt: skip
    """Write NAME.pids and print its count, draws and token estimate."""
    (out / f"{name}.pids").write_text("".join(p + "\n" for p in pids))
    toks = [r["n_tok"] for p in pids for r in drawn(e, step, p, range(SOLVER + 1))]
    src = "its rounds so far" if toks else "its screen draws"
    toks = toks or [r["n_tok"] for p in pids for r in screen.get((step, p), A.Draws()).rows]
    mean = sum(toks) / len(toks) if toks else 0.0
    n = per * len(pids)
    print(f"{name}.pids: {len(pids)} problems, {n} draws of {NAMES[step]} ({per} each), about "
          f"{n * mean / 1e6:.1f} M tokens (mean {mean:,.0f} tokens per draw on them, "
          f"{src})")  # fmt: skip


def deep_ranking(e: dict, cands: Sequence[str]) -> list[dict]:
    sol_pids = {p for (s, p, r) in e if s == A.FINAL and r == SOLVER}
    if sol_pids != set(cands):
        raise ValueError(f"deep: {fname(SOLVER, A.FINAL)} is on {sorted(sol_pids)}, the "
                         f"forward_Ep4 candidates are {sorted(cands)}")  # fmt: skip
    rows = []
    for p in cands:
        sol, first = A.Draws(e[(A.FINAL, p, SOLVER)]), A.Draws(drawn(e, A.PRE, p, FIRST))
        rows.append({"pid": p, "solver_successes": sol.c(), "solver_draws": sol.n,
                     "pre_successes": first.c(), "pre_draws": first.n,
                     "pre_cut_at_cap": first.cut()})  # fmt: skip
    rows.sort(key=lambda r: (-r["solver_successes"], r["pre_cut_at_cap"], r["pid"]))
    elig = [r["pid"] for r in rows if r["solver_successes"] >= DEEP_MIN]
    for r in rows:
        r["eligible"] = r["pid"] in elig
        r["rank"] = elig.index(r["pid"]) + 1 if r["eligible"] else None
    return rows


def lists(a: argparse.Namespace, e: dict, have: set, sets: dict, screen: dict) -> int:
    todo = []
    for name in a.only or LISTS:
        missing = [fname(r, s) for r, s in NEEDS[name] if (r, s) not in have]
        if a.only and name == "deep" and a.k is None:
            missing.append("--k K")
        if missing and a.only:
            raise ValueError(f"{name}: needs {', '.join(missing)} (missing under {a.graded})")
        if missing:
            print(f"{name}: skipped, needs {', '.join(missing)} (missing under {a.graded})")
        else:
            todo.append(name)
    a.out.mkdir(parents=True, exist_ok=True)

    def low(d: str) -> list[str]:  # 0 or 1 primary successes of the drawing model in E + Ep1
        dm = A.DIRECTIONS[d][0]
        return [p for p in sets[d] if A.Draws(drawn(e, dm, p, FIRST)).c() < A.REACH_NEED]

    for name in todo:
        if name == "reverse_Ep1":
            ps = [p for p in sets["reverse"] if A.Draws(e[(A.FINAL, p, 0)]).c() < A.REACH_STOP]
            emit(a.out, name, ps, A.FINAL, A.E_ROUND_DRAWS[1], e, screen)
        elif name in ("forward_Ep4", "reverse_Ep4"):
            d = name.split("_")[0]
            emit(a.out, name, low(d), A.DIRECTIONS[d][1], A.E_SOLVER_DRAWS, e, screen)
        else:
            rows = deep_ranking(e, low("forward"))
            elig = [r["pid"] for r in rows if r["eligible"]]
            top = elig[: a.k] if a.k is not None else []
            for r in rows:
                r["selected"] = r["pid"] in top
            A.write_csv(a.out / "deep_ranking.csv", rows)
            print(f"deep_ranking.csv: {len(rows)} candidates, {len(elig)} with at least "
                  f"{DEEP_MIN} solver successes: " + ", ".join(
                      f"{r['pid']} {r['solver_successes']}/{r['solver_draws']} "
                      f"(cut {r['pre_cut_at_cap']})" for r in rows))  # fmt: skip
            if a.k is None:
                print("forward_deep.pids: not written, needs --k K")
                continue
            if a.k > len(elig):
                print(f"note: --k {a.k} but only {len(elig)} eligible")
            emit(a.out, "forward_deep", top, A.PRE, DEEP_DRAWS, e, screen)
            print(f"  (Ep2: {A.E_ROUND_DRAWS[2]} and Ep3: {A.E_ROUND_DRAWS[3]} more draws each)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("cmd", choices=["lists", "table"])
    for k in ("graded", "sets", "screen", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--labels", type=Path, nargs="+", action="extend", default=[])
    ap.add_argument("--k", type=int, help="lists: how many forward problems to draw deep")
    ap.add_argument("--only", nargs="+", choices=LISTS, help="lists: refuse if inputs are missing")
    a = ap.parse_args(argv)
    try:
        sets = A.read_sets(a.sets)
        cur = sets["forward_curated"]
        print(f"left out: {len(cur)} curated forward problems ({' '.join(cur)}), analysed with "
              "stages C and D")  # fmt: skip
        e, have = load_rounds(a.graded, sets)
        screen = load_screen(a.screen)
        if a.cmd == "lists":
            return lists(a, e, have, sets, screen)
        return table(a, e, have, sets, screen, load_labels(a.labels))
    except (ValueError, FileNotFoundError) as err:
        print(f"refused: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
