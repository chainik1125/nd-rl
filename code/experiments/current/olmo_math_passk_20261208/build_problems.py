"""Build the problem file for the Olmo maths pass@k experiment.

Sources (local copies of the Hugging Face datasets, each folder with SOURCE.txt and a jsonl copy):
  - MathArena/hmmt_feb_2025, hmmt_nov_2025, hmmt_feb_2026 (split train): every problem.
  - ByteDance-Seed/BeyondAIME (split test): every problem except those flagged in the RL-overlap
    scan (>= 50 % of the problem's word 8-grams occur in the Dolci-Think-RL maths prompts).
  - MathArena/smallmath (split train), level 5 only: minus problems taken from HMMT February 2026
    or AIME 2026 (the dataset's `source_competition` / `stable_id` fields) and minus any flagged in
    the overlap scan.
Problems are then deduplicated across sources, first occurrence kept in the order HMMT Feb 2025,
HMMT Nov 2025, HMMT Feb 2026, BeyondAIME, SmallMath: exact duplicates of the normalised text, and
near duplicates (>= 50 % of the shorter problem's word 8-grams shared, the overlap scan's rule).

Output rows (problems/problems.jsonl), in the schema the sampler (`olmo32/sample.py`) reads, which
uses only `pid`, `problem` and `answer`:
  pid, source, origin, problem (verbatim), answer (string), answer_type (integer | expression),
  notes.
Also problems/unselected40.pids (stage E: 40 problems drawn at random with seed 20261208, split
across sources in proportion by largest remainders, listed in file order), problems/all.pids (one
pid per line, file order) and problems/build_summary.json (counts,
exclusions, input file hashes). The README is written by hand from that summary.

The input files are data: this script only parses them as JSON. Run it with `python -I`.

Usage: python -I build_problems.py [--bench DIR] [--overlap CSV] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

BENCH = Path("/scratch/cowifornia/nd-rl/olmo_math/benchmarks")
OVERLAP = Path("/scratch/cowifornia/nd-rl/olmo_math/analysis/rl_overlap_flagged.csv")
OUT = Path(__file__).resolve().parent / "problems"

HMMT = [  # (source key, dataset id, relative jsonl path)
    (k, f"MathArena/{k}", f"matharena_hmmt/{k}/default__train.jsonl")
    for k in ("hmmt_feb_2025", "hmmt_nov_2025", "hmmt_feb_2026")
]
BEYOND = ("beyondaime", "ByteDance-Seed/BeyondAIME", "beyondaime/default__test.jsonl")
SMALL = ("smallmath_L5", "MathArena/smallmath", "matharena_smallmath/default__train.jsonl")
SMALL_LEVEL = 5
#: competitions whose problems are already in the set (HMMT Feb 2026) or too close to the
#: models' evaluation sets (AIME 2026); matched on the dataset's own provenance fields
EXCLUDED_COMPETITIONS = re.compile(
    r"(hmmt\s+february\s+2026|harvard-mit mathematics tournament february 2026|^aime 2026$)",
    re.IGNORECASE,
)
EXCLUDED_STABLE_ID = re.compile(r"^(hmmt_feb_2026_|aime_2026_)")
NEAR_DUP = 0.5
NGRAM = 8
SEED = 20261208
N_UNSELECTED = 40
INT_RE = re.compile(r"-?\d+")


def norm_text(text: str) -> str:
    """Normalised problem text for exact deduplication: lower case, LaTeX command names and
    punctuation dropped, whitespace collapsed."""
    t = str(text).lower()
    t = re.sub(r"\\[a-z]+", " ", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return " ".join(t.split())


def ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    w = norm_text(text).split()
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def answer_type(answer: str) -> str:
    return "integer" if INT_RE.fullmatch(answer.strip()) else "expression"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flagged_rows(overlap_csv: Path) -> dict[str, set[int]]:
    """set name in the overlap scan -> 0-based row indices flagged (>= 50 % 8-gram overlap)."""
    out: dict[str, set[int]] = {}
    with overlap_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["set"], set()).add(int(r["row"]))
    return out


#: problem texts kept verbatim although they contain a visible typo
TYPOS = {"hmmt_nov_2025_01": "problem text has the typo \\overlien{BC} (kept verbatim)"}


def answer_notes(ans: str) -> list[str]:
    """How the grader treats unusual reference answers."""
    notes = []
    depth, top_comma = 0, False
    for ch in ans:
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch == "," and depth == 0:
            top_comma = True
    if top_comma:
        notes.append("several values: graded as an unordered set")
    if "circ" in ans:
        notes.append("an angle in degrees: the degree sign is optional")
    if re.search(r"\d\.\d", ans):
        notes.append("decimal reference: graded as the exact fraction")
    if re.search(r"\^\{\d{3,}\}|!", ans):
        notes.append("very large exact value: compared exactly, never as a float")
    return notes


def row(pid, source, origin, problem, answer):
    ans = str(answer).strip()
    notes = answer_notes(ans) + ([TYPOS[pid]] if pid in TYPOS else [])
    return {
        "pid": pid,
        "source": source,
        "origin": origin,
        "problem": problem,
        "answer": ans,
        "answer_type": answer_type(ans),
        "notes": "; ".join(notes),
    }


def collect(bench: Path, overlap_csv: Path) -> tuple[list[dict], list[dict], dict]:
    """(kept rows before dedup, excluded rows with reasons, input file info)."""
    flags = flagged_rows(overlap_csv)
    rows: list[dict] = []
    excluded: list[dict] = []
    files: dict[str, dict] = {}

    for key, ds, rel in HMMT:
        path = bench / rel
        files[key] = {"dataset": ds, "split": "train", "file": str(path), "sha256": sha256(path)}
        data = read_jsonl(path)
        files[key]["rows"] = len(data)
        flagged = flags.get(key, set())
        # j is the row index in the file, which is what the overlap scan records
        for j, r in sorted(enumerate(data), key=lambda t: int(t[1]["problem_idx"])):
            idx = int(r["problem_idx"])
            pid = f"{key}_{idx:02d}"
            if j in flagged:  # never happens for HMMT in the current scan; kept for completeness
                excluded.append({"pid": pid, "source": key, "reason": "flagged in RL-overlap scan"})
                continue
            origin = f"{ds} split=train problem_idx={idx}"
            rows.append(row(pid, key, origin, r["problem"], r["answer"]))

    key, ds, rel = BEYOND
    path = bench / rel
    data = read_jsonl(path)
    files[key] = {"dataset": ds, "split": "test", "file": str(path), "sha256": sha256(path),
                  "rows": len(data)}  # fmt: skip
    flagged = flags.get("beyondaime", set())
    for j, r in enumerate(data):
        pid = f"{key}_{j:03d}"
        if j in flagged:
            excluded.append(
                {"pid": pid, "source": key, "reason": f"flagged in RL-overlap scan (row {j})"}
            )
            continue
        rows.append(row(pid, key, f"{ds} split=test row={j}", r["problem"], r["answer"]))

    key, ds, rel = SMALL
    path = bench / rel
    data = read_jsonl(path)
    files[key] = {"dataset": ds, "split": "train", "file": str(path), "sha256": sha256(path),
                  "rows": len(data), "level": SMALL_LEVEL}  # fmt: skip
    flagged = flags.get("smallmath", set())
    level = sorted(
        ((j, r) for j, r in enumerate(data) if int(r["level"]) == SMALL_LEVEL),
        key=lambda t: int(t[1]["problem_idx"]),
    )
    files[key]["level_rows"] = len(level)
    for j, r in level:
        idx = int(r["problem_idx"])
        pid = f"{key}_{idx:05d}"
        comp = str(r.get("source_competition") or "")
        sid = str(r.get("stable_id") or "")
        if EXCLUDED_COMPETITIONS.search(comp) or EXCLUDED_STABLE_ID.match(sid):
            excluded.append(
                {"pid": pid, "source": key, "reason": f"taken from {comp} ({sid})"}
            )  # fmt: skip
            continue
        if j in flagged:
            excluded.append({"pid": pid, "source": key, "reason": "flagged in RL-overlap scan"})
            continue
        origin = f"{ds} split=train problem_idx={idx} stable_id={sid} from: {comp}"
        rows.append(row(pid, key, origin, r["problem"], r["answer"]))
    return rows, excluded, files


def dedup(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Drop later rows whose normalised text equals, or whose 8-grams mostly overlap, a kept row."""
    kept: list[dict] = []
    seen: dict[str, str] = {}
    grams: list[tuple[str, set]] = []
    dropped: list[dict] = []
    for r in rows:
        key = norm_text(r["problem"])
        if key in seen:
            dropped.append({"pid": r["pid"], "source": r["source"],
                            "reason": f"duplicate text of {seen[key]}"})  # fmt: skip
            continue
        g = ngrams(r["problem"])
        hit = None
        for pid, h in grams:
            if g and h and len(g & h) / min(len(g), len(h)) >= NEAR_DUP:
                hit = pid
                break
        if hit is not None:
            dropped.append({"pid": r["pid"], "source": r["source"],
                            "reason": f"near duplicate of {hit} (8-gram)"})  # fmt: skip
            continue
        seen[key] = r["pid"]
        grams.append((r["pid"], g))
        kept.append(r)
    return kept, dropped


def build(bench: Path = BENCH, overlap_csv: Path = OVERLAP) -> tuple[list[dict], dict]:
    rows, excluded, files = collect(bench, overlap_csv)
    kept, dropped = dedup(rows)
    pids = [r["pid"] for r in kept]
    assert len(set(pids)) == len(pids), "pids must be unique"
    # the sampler's default request order parses the pid's last "_" field as an integer
    assert all(p.rsplit("_", 1)[1].isdigit() for p in pids)
    by_source = Counter(r["source"] for r in kept)
    by_type = Counter((r["source"], r["answer_type"]) for r in kept)
    summary = {
        "inputs": files,
        "overlap_csv": {"file": str(overlap_csv), "sha256": sha256(overlap_csv)},
        "excluded": excluded,
        "deduplicated": dropped,
        "counts": {
            "total": len(kept),
            "by_source": dict(sorted(by_source.items())),
            "by_answer_type": dict(sorted(Counter(r["answer_type"] for r in kept).items())),
            "by_source_and_type": {f"{s}/{t}": n for (s, t), n in sorted(by_type.items())},
        },
    }
    return kept, summary


def unselected_sample(rows: list[dict], n: int = N_UNSELECTED, seed: int = SEED) -> list[str]:
    """n pids drawn at random, stratified by source in proportion (largest remainders, ties by
    source name), returned in file order."""
    by_src: dict[str, list[str]] = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r["pid"])
    total = len(rows)
    quota = {s: n * len(p) / total for s, p in sorted(by_src.items())}
    alloc = {s: int(q) for s, q in quota.items()}
    order = sorted(quota, key=lambda s: (-(quota[s] - alloc[s]), s))
    for s in order[: n - sum(alloc.values())]:
        alloc[s] += 1
    rng = random.Random(seed)
    chosen = set()
    for s in sorted(by_src):
        chosen |= set(rng.sample(sorted(by_src[s]), alloc[s]))
    return [r["pid"] for r in rows if r["pid"] in chosen]


def write(kept: list[dict], summary: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "problems.jsonl").open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "all.pids").write_text("".join(r["pid"] + "\n" for r in kept))
    (out / "unselected40.pids").write_text("".join(p + "\n" for p in unselected_sample(kept)))
    text = json.dumps(summary, indent=1, ensure_ascii=False)
    (out / "build_summary.json").write_text(text + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bench", type=Path, default=BENCH)
    ap.add_argument("--overlap", type=Path, default=OVERLAP)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    kept, summary = build(a.bench, a.overlap)
    write(kept, summary, a.out)
    c = summary["counts"]
    print(f"problems: {c['total']}  -> {a.out / 'problems.jsonl'}")
    print("per source:")
    for s, n in c["by_source"].items():
        types = {t: m for k, m in c["by_source_and_type"].items() for t in [k.split("/")[1]]
                 if k.split("/")[0] == s}  # fmt: skip
        print(f"  {s:15s} {n:4d}  " + "  ".join(f"{t} {m}" for t, m in sorted(types.items())))
    print("per answer type:", "  ".join(f"{t} {n}" for t, n in c["by_answer_type"].items()))
    print("excluded:")
    for e in summary["excluded"]:
        print(f"  {e['pid']}: {e['reason']}")
    print("deduplicated:", summary["deduplicated"] or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
