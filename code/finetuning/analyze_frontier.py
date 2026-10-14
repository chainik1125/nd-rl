"""elicit_frontier analysis (finetuning): per-point table, frontiers, gap closure, logistic fits, intervals, figures.

    cd code && uv run python finetuning/analyze_frontier.py --points ../experiments/finetuning/elicit_frontier/runs/points \
        [--fallback ../experiments/finetuning/elicit_frontier/runs/points_run1] [--baseline baseline_solve.json] \
        --out ../experiments/finetuning/elicit_frontier/runs/analysis

Inputs per point directory (kernel output): best.json (best_lr, grid), lr<lr>.json (losses, epochs, MDL), sample.json,
solve.json (judge_samples.py: n, k, avg_solve, pass_at_k, per_theorem[{name, k, accepted}]). A point missing from --points
is taken from --fallback (run 1) and marked so. --baseline: {"<tag>_s<seed>": {"avg_solve":..., "per_theorem":[...]}} =
the untrained checkpoint sampled the same way (solve_0); without it solve_0 = 0 for base (the streams hold only proofs the
base ladder never wrote) and GC_solve is left blank for r8.

Definitions (proposal, Measures): GC_loss(k) = (test0 - test_k) / (test0 - test_full); GC_solve(k) = (solve_k - solve_0) /
(solve_full - solve_0); frontier value per (checkpoint, seed, budget) = the mask seed with the lower validation loss (nothing
is chosen on test); k50/k90 from a 3-parameter logistic in log10 k fitted to the frontier GC_loss points, leave-one-out
interval = min/max over the refits. Intervals over theorems: 95 % percentile bootstrap of the mean of accepted/8 over the
128 test theorems (2,000 resamples, seed 0). Emergence count: theorems with accepted >= 4 of 8 (and 0 at baseline).
Writes <out>.json, <out>.md and <out>_{loss,solve}.png.
"""
import argparse, glob, json, math, os, re

import numpy as np

BUDGETS = [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
NAME = re.compile(r"^(base|r8|rand)_s(\d)_(k(\d+)_m(\d)|full)$")


def load_point(d):
    if not os.path.exists(f"{d}/best.json"):
        return None
    b = json.load(open(f"{d}/best.json"))
    r = json.load(open(f"{d}/lr{b['best_lr']:g}.json"))
    s = json.load(open(f"{d}/sample.json")) if os.path.exists(f"{d}/sample.json") else {}
    j = json.load(open(f"{d}/solve.json")) if os.path.exists(f"{d}/solve.json") else None
    runs = {}
    for f in glob.glob(f"{d}/lr*.json"):
        if f.endswith(".adapter.pt"):
            continue
        x = json.load(open(f))
        runs[x["lr"]] = dict(val=x["val"], test=x["test"], epochs=x["epochs"], stopped=x.get("stopped"), amp=x.get("amp"))
    return dict(best=b, run=r, sample=s, solve=j, runs=runs)


def boot_ci(acc, k=8, n_boot=2000, seed=0):
    a = np.asarray(acc, float) / k
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    m = a[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def logistic_fit(x, y):
    """y ~ A / (1 + exp(-b (x - c))); grid over (b, c), A by least squares clipped to [0.5, 1.5]. Returns (A, b, c, rss)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    best = None
    for c in np.linspace(x.min() - 1, x.max() + 1, 161):
        for b in np.concatenate([np.linspace(0.2, 2, 19), np.linspace(2.2, 8, 30)]):
            g = 1 / (1 + np.exp(-b * (x - c)))
            A = float(np.clip((g * y).sum() / max((g * g).sum(), 1e-9), 0.5, 1.5))
            rss = float(((A * g - y) ** 2).sum())
            if best is None or rss < best[3]:
                best = (A, float(b), float(c), rss)
    return best


def k_at(level, A, b, c):
    if A <= level:
        return float("nan")
    return 10 ** (c - math.log(A / level - 1) / b)


def fit_frontier(ks, gcs):
    pts = [(math.log10(k), g) for k, g in zip(ks, gcs) if g is not None and not math.isnan(g)]
    if len(pts) < 4:
        return None
    x, y = zip(*pts)
    A, b, c, rss = logistic_fit(x, y)
    res = dict(A=A, b=b, c=c, rss=rss, n=len(pts), k50=k_at(0.5, A, b, c), k90=k_at(0.9, A, b, c), loo_k50=[], loo_k90=[])
    for i in range(len(pts)):
        xx = [v for j, v in enumerate(x) if j != i]
        yy = [v for j, v in enumerate(y) if j != i]
        A2, b2, c2, _ = logistic_fit(xx, yy)
        res["loo_k50"].append(k_at(0.5, A2, b2, c2))
        res["loo_k90"].append(k_at(0.9, A2, b2, c2))
    for key in ("loo_k50", "loo_k90"):
        v = [u for u in res[key] if not math.isnan(u)]
        res[key + "_range"] = [min(v), max(v)] if v else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True)
    ap.add_argument("--fallback", default=None)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    names = set(os.path.basename(d) for d in glob.glob(f"{a.points}/*") if os.path.isdir(d))
    fb = set(os.path.basename(d) for d in glob.glob(f"{a.fallback}/*")) if a.fallback else set()
    pts = {}
    for n in sorted(names | fb):
        m = NAME.match(n)
        if not m:
            continue
        src = "run2" if n in names else "run1"
        p = load_point(f"{a.points}/{n}" if src == "run2" else f"{a.fallback}/{n}")
        if p is None:
            continue
        tag, seed = m.group(1), int(m.group(2))
        full = m.group(3) == "full"
        p.update(name=n, tag=tag, seed=seed, full=full, k=None if full else int(m.group(4)), mask=0 if full else int(m.group(5)), src=src)
        pts[n] = p
    base = json.load(open(a.baseline)) if a.baseline else {}

    def solve0(tag, seed):
        key = f"{tag}_s{seed}"
        if key in base:
            return base[key]["avg_solve"], {t["name"]: t["accepted"] for t in base[key]["per_theorem"]}
        if tag == "base":
            return 0.0, None  # streams: proofs the base ladder never wrote
        return None, None

    rows = []
    for n, p in pts.items():
        r = p["run"]
        fulln = f"{p['tag']}_s{p['seed']}_full" if p["tag"] != "rand" else "rand_s0_full"
        fp = pts.get(fulln)
        test_full = fp["run"]["test"] if fp else None
        gc_loss = (r["test0"] - r["test"]) / (r["test0"] - test_full) if (test_full is not None and not p["full"]) else (1.0 if p["full"] else None)
        s0, s0_per = solve0(p["tag"], p["seed"])
        solve = p["solve"]["avg_solve"] if p["solve"] else None
        solve_full = fp["solve"]["avg_solve"] if fp and fp["solve"] else None
        gc_solve = None
        if solve is not None and solve_full is not None and s0 is not None and abs(solve_full - s0) > 1e-9:
            gc_solve = (solve - s0) / (solve_full - s0)
        ci = boot_ci([t["accepted"] for t in p["solve"]["per_theorem"]]) if p["solve"] else None
        emerged = None
        if p["solve"]:
            if s0_per is not None:
                emerged = sum(1 for t in p["solve"]["per_theorem"] if t["accepted"] >= 4 and s0_per.get(t["name"], 0) == 0)
            elif p["tag"] == "base":
                emerged = sum(1 for t in p["solve"]["per_theorem"] if t["accepted"] >= 4)
        rows.append(dict(name=n, src=p["src"], tag=p["tag"], seed=p["seed"], k=p["k"], mask=p["mask"], full=p["full"], lr=p["best"]["best_lr"],
                         grid=p["best"]["grid"], epochs=r["epochs"], stopped=r.get("stopped"), amp=r.get("amp"), val0=r["val0"], val=r["val"],
                         test0=r["test0"], test=r["test"], gc_loss=gc_loss, compression_bits=r.get("compression_bits"), mdl_bits=r.get("mdl_bits"),
                         completed=p["sample"].get("sample_completed"), sample_batch=p["sample"].get("sample_batch_used"),
                         solve=solve, solve_ci=ci, pass8=p["solve"]["pass_at_k"] if p["solve"] else None, solve0=s0, gc_solve=gc_solve,
                         emerged=emerged, train_secs=r.get("train_secs"), sample_secs=p["sample"].get("sample_secs")))
    byname = {r["name"]: r for r in rows}

    # frontiers: per (tag, seed, budget) the mask with the lower validation loss
    frontiers = {}
    for tag in ("base", "r8", "rand"):
        for seed in (0, 1):
            fr = []
            for k in BUDGETS:
                cands = [byname[f"{tag}_s{seed}_k{k}_m{m}"] for m in (0, 1) if f"{tag}_s{seed}_k{k}_m{m}" in byname]
                if not cands:
                    fr.append(dict(k=k)); continue
                c = min(cands, key=lambda r: r["val"])
                other = [r for r in cands if r is not c]
                fr.append(dict(k=k, mask=c["mask"], gc_loss=c["gc_loss"], solve=c["solve"], solve_ci=c["solve_ci"], gc_solve=c["gc_solve"],
                               n_masks=len(cands), spread_gc_loss=(abs(c["gc_loss"] - other[0]["gc_loss"]) if other and c["gc_loss"] is not None and other[0]["gc_loss"] is not None else None),
                               spread_solve=(abs(c["solve"] - other[0]["solve"]) if other and c["solve"] is not None and other[0]["solve"] is not None else None)))
            if any("gc_loss" in f for f in fr):
                fit = fit_frontier([f["k"] for f in fr], [f.get("gc_loss") for f in fr])
                fit_s = fit_frontier([f["k"] for f in fr], [f.get("gc_solve") for f in fr])
                frontiers[f"{tag}_s{seed}"] = dict(points=fr, fit_loss=fit, fit_solve=fit_s, full=byname.get(f"{tag}_s{seed}_full" if tag != "rand" else "rand_s0_full"))

    out = dict(n_points=len(rows), n_run2=sum(r["src"] == "run2" for r in rows), n_run1=sum(r["src"] == "run1" for r in rows),
               rows=rows, frontiers=frontiers, baseline=bool(base))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out + ".json", "w"), indent=1, default=float)

    # markdown
    def f3(v, nd=3):
        return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"
    md = [f"# elicit_frontier analysis ({out['n_points']} points: {out['n_run2']} run 2, {out['n_run1']} run 1 fallback)\n"]
    md.append("## Frontiers (mask with lower validation loss; GC_loss on 128 test proofs; solve = avg over 128 theorems × 8 samples, 95 % bootstrap CI over theorems)\n")
    for key, fr in frontiers.items():
        fl, fs = fr["fit_loss"], fr["fit_solve"]
        full = fr["full"]
        md.append(f"### {key}  (full fine-tune: test {f3(full['test'], 4) if full else '–'}, solve {f3(full['solve']) if full else '–'})\n")
        md.append("| k | mask | GC_loss | spread(masks) | solve | 95 % CI | GC_solve |\n| --- | --- | --- | --- | --- | --- | --- |")
        for p in fr["points"]:
            if "gc_loss" not in p:
                md.append(f"| {p['k']:,} | – | pending | | | | |"); continue
            ci = f"[{p['solve_ci'][0]:.3f}, {p['solve_ci'][1]:.3f}]" if p["solve_ci"] else "–"
            md.append(f"| {p['k']:,} | {p['mask']} ({p['n_masks']}) | {f3(p['gc_loss'], 2)} | {f3(p['spread_gc_loss'], 2)} | {f3(p['solve'])} | {ci} | {f3(p['gc_solve'], 2)} |")
        if fl:
            md.append(f"\nlogistic fit (loss): k50 = {fl['k50']:,.0f} (LOO {fl['loo_k50_range'][0]:,.0f}–{fl['loo_k50_range'][1]:,.0f}), "
                      f"k90 = {fl['k90']:,.0f} (LOO {fl['loo_k90_range'][0]:,.0f}–{fl['loo_k90_range'][1]:,.0f}), A = {fl['A']:.2f}, {fl['n']} points")
        if fs:
            md.append(f"logistic fit (solve): k50 = {fs['k50']:,.0f} (LOO {fs['loo_k50_range'][0]:,.0f}–{fs['loo_k50_range'][1]:,.0f}), "
                      f"k90 = {fs['k90']:,.0f} (LOO {fs['loo_k90_range'][0]:,.0f}–{fs['loo_k90_range'][1]:,.0f}), A = {fs['A']:.2f}")
        md.append("")
    md.append("## All points\n")
    md.append("| point | src | best lr (grid) | epochs | test0 → test | GC_loss | compr. bits | completed/1024 (batch) | solve [CI] | pass@8 | GC_solve | emerged ≥4/8 |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in sorted(rows, key=lambda r: (r["tag"], r["seed"], r["full"], r["k"] or 0, r["mask"])):
        ci = f"{r['solve']:.3f} [{r['solve_ci'][0]:.3f}, {r['solve_ci'][1]:.3f}]" if r["solve_ci"] else "–"
        md.append(f"| {r['name']} | {r['src']} | {r['lr']:g} ({', '.join(f'{g:g}' for g in r['grid'])}) | {r['epochs']} | {r['test0']:.4f} → {r['test']:.4f} | {f3(r['gc_loss'], 2)} | "
                  f"{r['compression_bits'] if r['compression_bits'] is None else round(r['compression_bits'])} | {r['completed']} ({r['sample_batch']}) | {ci} | {f3(r['pass8'], 2)} | {f3(r['gc_solve'], 2)} | {r['emerged'] if r['emerged'] is not None else '–'} |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")

    # figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for metric, fn in (("gc_loss", "_loss.png"), ("solve", "_solve.png")):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for key, fr in frontiers.items():
                xs = [p["k"] for p in fr["points"] if p.get(metric) is not None]
                ys = [p[metric] for p in fr["points"] if p.get(metric) is not None]
                if not xs:
                    continue
                ls = {"base": "-", "r8": "--", "rand": ":"}[key.split("_")[0]]
                line, = ax.plot(xs, ys, ls, marker="o", label=key)
                if metric == "solve":
                    lo = [p["solve_ci"][0] for p in fr["points"] if p.get(metric) is not None]
                    hi = [p["solve_ci"][1] for p in fr["points"] if p.get(metric) is not None]
                    ax.fill_between(xs, lo, hi, color=line.get_color(), alpha=0.12)
                    if fr["full"] and fr["full"]["solve"] is not None:
                        ax.axhline(fr["full"]["solve"], color=line.get_color(), lw=0.6, alpha=0.5)
                fit = fr["fit_loss"] if metric == "gc_loss" else None
                if fit:
                    xx = np.logspace(1, 5, 100)
                    ax.plot(xx, fit["A"] / (1 + np.exp(-fit["b"] * (np.log10(xx) - fit["c"]))), color=line.get_color(), lw=0.8, alpha=0.5)
            ax.set_xscale("log"); ax.set_xlabel("trainable entries k (of 270,336)")
            ax.set_ylabel("loss gap closure" if metric == "gc_loss" else "avg solve rate (128 theorems × 8)")
            ax.grid(alpha=0.3); ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(a.out + fn, dpi=130); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        print("figures skipped:", repr(e))
    print(f"{out['n_points']} points ({out['n_run2']} run 2, {out['n_run1']} run 1); frontiers: {list(frontiers)}")
    for key, fr in frontiers.items():
        fl = fr["fit_loss"]
        if fl:
            print(f"  {key}: k50 {fl['k50']:,.0f} [{fl['loo_k50_range'][0]:,.0f}, {fl['loo_k50_range'][1]:,.0f}]  k90 {fl['k90']:,.0f}  n {fl['n']}")


if __name__ == "__main__":
    main()
