"""Summarise edl_trajectory runs (finetuning, plan F2 cheap version): one JSONL per run with block rows and a final row.

    cd code && uv run python finetuning/analyze_edl.py --runs ../experiments/finetuning/edl_trajectory/runs --out ../experiments/finetuning/edl_trajectory/runs/analysis

Per (seed, stream, checkpoint): EDL in bits per example per ordering, mean and range over orderings, prequential bits per
example, L_test, block-0 cost, ratio EDL / (block-0 bits − L_test bits); tables (markdown + json) and a figure of EDL and
prequential cost against round per seed. Negative EDL is reported as such (theta* generalising worse than the online learner).
"""
import argparse, collections, glob, json, math, os
ORDER = ["base", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = {}
    for f in sorted(glob.glob(f"{a.runs}/*.jsonl")):
        rows = [json.loads(l) for l in open(f) if l.strip()]
        if not rows or rows[-1].get("kind") != "final":
            print("incomplete:", f); continue
        name = os.path.basename(f)[:-6]  # new_r2_s0_o1 / ctrl_base_s0_o0
        stream, tag, s, o = name.split("_"); s = int(s[1:]); o = int(o[1:])
        fin = rows[-1]; blocks = [r for r in rows if r.get("kind") == "block"]
        tok = fin["stream_tokens"]; n = fin["n"]
        b0 = blocks[0]["block_bits_per_example"] if blocks else None
        ltest_bits = fin["L_test_nats_per_token"] * tok / math.log(2) / n  # held-out loss expressed in bits per example of the stream
        runs[name] = dict(stream=stream, tag=tag, seed=s, order=o, edl=fin["edl_bits_per_example"], preq=fin["prequential_bits_per_example"],
                          L_test=fin["L_test_nats_per_token"], L_train_star=fin["L_train_star_nats_per_token"], secs=fin["secs"], block0=b0,
                          ltest_bits=ltest_bits, ratio=(fin["edl_bits_per_example"] / (b0 - ltest_bits)) if b0 and b0 - ltest_bits > 1.0 else None,  # n/a when block 0 is within 1 bit of L_test (control stream)
                          blocks=[dict(prefix=b["prefix"], bits=b["block_bits_per_example"], held=b["held_nats_per_token"]) for b in blocks],
                          device=fin.get("device"), torch=fin.get("torch"), ckpt=fin["ckpt"])
    groups = collections.defaultdict(list)
    for r in runs.values():
        groups[(r["seed"], r["stream"], r["tag"])].append(r)
    summ = {}
    L = ["# edl_trajectory analysis", "", f"{len(runs)} complete runs. EDL in bits per example (prequential block cost minus stream tokens × L_test); "
         "range = min–max over orderings; preq = prequential bits per example (no L_test subtraction); L_test in nats per action token.", ""]
    for s in sorted({k[0] for k in groups}):
        for stream in ("new", "ctrl"):
            keys = [k for k in groups if k[0] == s and k[1] == stream]
            if not keys:
                continue
            L += [f"## seed {s}, stream {stream}", "", "| checkpoint | EDL per ordering (o0, o1, o2) | EDL mean | EDL range | preq mean | L_test mean | block-0 bits | EDL/(block0 − L_test) mean |", "|---|---|---|---|---|---|---|---|"]
            for tag in ORDER:
                if (s, stream, tag) not in groups:
                    continue
                g = sorted(groups[(s, stream, tag)], key=lambda r: r["order"])
                e = [r["edl"] for r in g]; p = [r["preq"] for r in g]; lt = [r["L_test"] for r in g]; b0 = [r["block0"] for r in g]
                rat = [r["ratio"] for r in g if r["ratio"] is not None]
                summ[f"s{s}_{stream}_{tag}"] = dict(seed=s, stream=stream, tag=tag, edl=e, edl_mean=sum(e) / len(e), edl_min=min(e), edl_max=max(e),
                                                    preq=p, preq_mean=sum(p) / len(p), L_test=lt, block0=b0, ratio=rat, n_orderings=len(g),
                                                    blocks={r["order"]: r["blocks"] for r in g})
                L.append(f"| {tag} | {', '.join(f'{x:.2f}' for x in e)} | {sum(e)/len(e):.2f} | {min(e):.2f}–{max(e):.2f} | {sum(p)/len(p):.2f} | {sum(lt)/len(lt):.4f} | {sum(b0)/len(b0):.1f} | {(sum(rat)/len(rat)) if rat else float('nan'):.3f} |")
            L.append("")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(runs=runs, summary=summ), open(a.out + ".json", "w"), indent=1)
    open(a.out + ".md", "w").write("\n".join(L))
    print("\n".join(L))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        seeds = sorted({k[0] for k in groups}); fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for s in seeds:
            tags = [t for t in ORDER if (s, "new", t) in groups]; x = [0 if t == "base" else int(t[1:]) for t in tags]
            for ax, key, lab in ((axes[0], "edl", "EDL bits/example"), (axes[1], "preq", "prequential bits/example")):
                ys = [[r[key] for r in groups[(s, "new", t)]] for t in tags]
                ax.errorbar(x, [sum(y) / len(y) for y in ys], yerr=[[sum(y) / len(y) - min(y) for y in ys], [max(y) - sum(y) / len(y) for y in ys]],
                            fmt="o-", capsize=3, label=f"new stream, seed {s}")
                for t in ("base", "r8"):
                    if (s, "ctrl", t) in groups:
                        ax.plot([0 if t == "base" else 8], [groups[(s, "ctrl", t)][0][key]], "x", color="gray")
                ax.set_xlabel("EI round (0 = base); gray x = control stream"); ax.set_ylabel(lab); ax.grid(alpha=0.3)
        axes[0].legend(); fig.suptitle("edl_trajectory: mean over 3 orderings, bars = min–max"); fig.tight_layout(); fig.savefig(a.out + ".png", dpi=130)
    except Exception as e:  # noqa: BLE001
        print("no figure:", e)


if __name__ == "__main__":
    main()
