"""Dan's proof-term size for every reference proof of a textbook release, as a sidecar.

    cd code && uv run python textbook_problem/term_size_release.py --release ../data/textbook_problem/release_2026-10-02

Writes <release>/term_size.jsonl (name, file, reference_lines, term_size; rows the renderer cannot
handle carry term_size null and a reason), adds the sidecar's sha256 under "sidecars" in MANIFEST.json
(the existing per-file hashes are untouched) and prints the summary tables for the README: per set and
per length bin, mean lines beside mean term size, and how far the two orderings agree (Spearman over
problems). Term size: one per inference, premise and reiteration lines free, independent of how a proof
is split into lines (lean_tools pin 3837e7e, lean.term_size). The sealed 72 are not in a release.
"""

import argparse
import collections
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lean  # noqa: E402

FILES = ["candidate_v0.jsonl", "candidate_v1.jsonl", "hand_proved_14.jsonl", "batch3.jsonl", "derived.jsonl"]


def length_bin(n):
    for hi, name in ((4, "3–4"), (6, "5–6"), (8, "7–8"), (10, "9–10"), (12, "11–12"), (15, "13–15")):
        if n <= hi:
            return name
    return "16+"


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (vx * vy) if vx and vy else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    a = ap.parse_args()
    rows = []
    for fn in FILES:
        p = os.path.join(a.release, fn)
        if not os.path.exists(p):
            continue
        for line in open(p):
            r = json.loads(line)
            rec = dict(name=r["name"], file=fn, reference_lines=r.get("reference_lines"), term_size=None)
            if fn == "derived.jsonl":
                rec["nuance"] = r.get("nuance")
            proof = r.get("reference_proof")
            if not proof:
                rec["reason"] = "no reference proof"
            else:
                try:
                    rec["term_size"] = lean.term_size(proof)
                except Exception as e:  # more than 64 names, or outside the grammar
                    rec["reason"] = f"{type(e).__name__}: {e}"
            rows.append(rec)
    out = os.path.join(a.release, "term_size.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
    mp = os.path.join(a.release, "MANIFEST.json")
    man = json.load(open(mp))
    man.setdefault("sidecars", {})["term_size.jsonl"] = dict(
        rows=len(rows), sha256=sha, added="2026-10-14",
        note="Dan's proof-term size of each reference proof (lean_tools pin 3837e7e, lean.term_size); reported beside reference_lines, never instead")
    with open(mp, "w") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
        f.write("\n")
    # tables
    ok = [r for r in rows if r["term_size"] is not None and r["reference_lines"]]
    print(f"{len(rows)} rows, term size on {len(ok)}; not computed: "
          + ", ".join(f"{r['name']} ({r['reason']})" for r in rows if r["term_size"] is None))
    print("\n| file | n | mean lines | mean term size | term size / lines | Spearman(lines, term size) | min–max term size |")
    print("|---|---|---|---|---|---|---|")
    groups = collections.OrderedDict()
    for r in ok:
        groups.setdefault(r["file"], []).append(r)
    groups["all"] = ok
    for g, rs in groups.items():
        ls = [r["reference_lines"] for r in rs]
        ts = [r["term_size"] for r in rs]
        print(f"| {g} | {len(rs)} | {sum(ls)/len(ls):.1f} | {sum(ts)/len(ts):.1f} | {sum(ts)/sum(ls):.2f} | {spearman(ls, ts):.2f} | {min(ts)}–{max(ts)} |")
    print("\n| length bin (reference lines) | n | mean lines | mean term size | term size / lines | term size spread (min–max) |")
    print("|---|---|---|---|---|---|")
    bins = collections.defaultdict(list)
    for r in ok:
        bins[length_bin(r["reference_lines"])].append(r)
    for b in ["3–4", "5–6", "7–8", "9–10", "11–12", "13–15", "16+"]:
        rs = bins.get(b, [])
        if not rs:
            continue
        ls = [r["reference_lines"] for r in rs]
        ts = [r["term_size"] for r in rs]
        print(f"| {b} | {len(rs)} | {sum(ls)/len(ls):.1f} | {sum(ts)/len(ts):.1f} | {sum(ts)/sum(ls):.2f} | {min(ts)}–{max(ts)} |")
    # where the two orderings disagree most: same line count, widest term-size spread
    by_lines = collections.defaultdict(list)
    for r in ok:
        by_lines[r["reference_lines"]].append(r["term_size"])
    wide = sorted(((max(v) - min(v), L, min(v), max(v), len(v)) for L, v in by_lines.items() if len(v) >= 5), reverse=True)[:5]
    print("\nSame line count, widest term-size spread (spread, lines, min, max, n): " + "; ".join(str(w) for w in wide))
    print(f"\nsidecar {out} sha256 {sha}")


if __name__ == "__main__":
    main()
