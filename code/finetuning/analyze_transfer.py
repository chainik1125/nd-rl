"""Judge and summarise textbook_transfer (proposal.md): Lean-judge every sampled set once, then tables per set x model.

    cd code && uv run python finetuning/analyze_transfer.py [--judge] [--workers 2] [--models m1 m2 ...]

Layout: <exp>/run/samples/<model>/<set>/samples.jsonl (scraped sets) and docs/textbook-problem/textbook72/finetuning_transfer/
<model>/textbook72/samples.jsonl (sealed, gitignored). --judge runs judge_samples.py per model directory (skipping models already
judged) into <exp>/run/judged/<model>.json and .../finetuning_transfer/judged/<model>.json; per-problem verdicts of the 72 never
leave the gitignored folder. Summary (<exp>/run/summary.json, summary.md): avg solve rate (mean over problems of accepted/8) with a
95 % normal interval over problems, any-of-8 share, and for the 72 the emergence count (problems the same checkpoint untrained
solved 0/8 and this model >= 4/8) and the gap fraction (model - base untrained) / (r8 untrained - base untrained) per seed.
"""
import argparse, json, math, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f"{HERE}/../..")
X = f"{ROOT}/experiments/finetuning/textbook_transfer"; T72 = f"{ROOT}/docs/textbook-problem/textbook72/finetuning_transfer"
SETS = ["textbook72", "v1", "hand14", "batch3", "derived_plain", "v0", "lean_v2"]


def done_models():
    """Models whose sampling the driver logged as done (status.md lines 'done <model> <min> min')."""
    fn = f"{X}/status.md"
    return {l.split()[2] for l in open(fn) if " done " in l} if os.path.exists(fn) else set()


def judge(model, workers):
    if model not in done_models():
        print("not sampled yet, skipping", model, flush=True); return
    for src, dst in ((f"{X}/run/samples/{model}", f"{X}/run/judged/{model}.json"), (f"{T72}/{model}", f"{T72}/judged/{model}.json")):
        if not os.path.isdir(src):
            continue
        if os.path.exists(dst) and json.load(open(dst))["points"]:
            continue  # judged already (an empty judged file is redone)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cmd = [sys.executable, f"{HERE}/judge_samples.py", "--points", src, "--out", dst] + (["--workers", str(workers)] if workers else [])
        print("judging", model, src, flush=True)
        subprocess.run(cmd, check=True, cwd=f"{ROOT}/code")


def load(model):
    out = {}
    for fn in (f"{X}/run/judged/{model}.json", f"{T72}/judged/{model}.json"):
        if os.path.exists(fn):
            j = json.load(open(fn))
            for s, v in j["points"].items():
                out[s] = dict(v, lean_version=j["lean_version"])
    return out


def ci(rates):
    n = len(rates); m = sum(rates) / n
    sd = math.sqrt(sum((r - m) ** 2 for r in rates) / max(1, n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--judge", action="store_true"); ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    models = json.load(open(f"{X}/models.json"))
    names = a.models or [m["model"] for m in models]
    if a.judge:
        for m in names:
            judge(m, a.workers)
    res = {m["model"]: dict(meta=m, sets=load(m["model"])) for m in models if m["model"] in names}
    summ = {}
    for name, r in res.items():
        row = {}
        for s, v in r["sets"].items():
            rates = [p["accepted"] / p["k"] for p in v["per_theorem"]]
            m_, h = ci(rates)
            row[s] = dict(n=v["n"], k=v["k"], avg_solve=round(m_, 4), ci95=round(h, 4), any_of_k=sum(1 for x in rates if x > 0),
                          never=sum(1 for x in rates if x == 0), completed=v["completed"], lean_version=v["lean_version"])
        summ[name] = row
    # emergence and gap fraction on every set, relative to the same (tag, seed) untrained checkpoint and the seed's r8/base untrained pair
    def per(name, s):
        return {p["name"]: p["accepted"] / p["k"] for p in res[name]["sets"][s]["per_theorem"]} if s in res.get(name, {}).get("sets", {}) else None
    for name, r in res.items():
        m = r["meta"]; u = f"{m['tag']}_s{m['seed']}_untrained"; b = f"base_s{m['seed']}_untrained"; r8 = f"r8_s{m['seed']}_untrained"
        for s in list(summ[name]):
            pu, pb, pr = per(u, s), per(b, s), per(r8, s)
            pm = per(name, s)
            if pu and u != name:
                summ[name][s]["emerged_vs_untrained"] = sum(1 for t, x in pm.items() if pu.get(t, 1) == 0 and x >= 0.5)
            if pb and pr:
                gap = summ[r8][s]["avg_solve"] - summ[b][s]["avg_solve"]
                summ[name][s]["gap_fraction"] = round((summ[name][s]["avg_solve"] - summ[b][s]["avg_solve"]) / gap, 3) if gap > 0 else None
    json.dump(summ, open(f"{X}/run/summary.json", "w"), indent=1)
    lines = ["# textbook_transfer summary (avg solve rate ± 95 % over problems; any-of-8 in brackets; Lean-judged)", ""]
    for s in SETS:
        if not any(s in summ[n] for n in summ):
            continue
        n0 = next(summ[n][s]["n"] for n in summ if s in summ[n])
        lines += [f"## {s} (n = {n0})", "", "| model | avg solve | ±95% | any-of-8 | emerged vs untrained | gap fraction |", "|---|---|---|---|---|---|"]
        for n in summ:
            if s in summ[n]:
                v = summ[n][s]
                lines.append(f"| {n} | {v['avg_solve']:.3f} | {v['ci95']:.3f} | {v['any_of_k']} | {v.get('emerged_vs_untrained', '')} | {v.get('gap_fraction', '')} |")
        lines.append("")
    open(f"{X}/run/summary.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
