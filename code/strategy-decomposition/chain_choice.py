"""Evaluate one frozen chain-choice checkpoint, or summarize all nine on the laptop."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from encoder import load, replay
from proof_methods import decompose, nd

HERE = Path(__file__).resolve().parent
DIVERGENCE = HERE.parent / "divergence"
ARMS = ("stage1", "expert-r5", "replay-r5")
LABELS = ("useful", "opposite", "other", "none")


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(p):
    with p.open() as stream:
        return [json.loads(line) for line in stream]


def write_rows(p, rows):
    with p.open("w") as stream:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=stream)


def candidate_pairs(panel, tok):
    states = load()
    pairs = []
    for row in panel:
        steps, _, _ = states.decompose(row["prompt"], row["proof"], canon=True)
        state, reference, _ = steps[5]
        for i, (fn, arg, _) in enumerate(row["branches"]):
            f = nd.parse_formula(row["mids"][i].split(), 0)[0]
            act = ["have", "n6", ":", *nd.lean_formula_tokens(f), ":=", f"n{fn}", f"n{arg}", ";"]
            if i == row["useful"] and act != reference:
                raise ValueError("candidate differs from the encoded reference")
            prefix = tok.encode_toks(state)
            pairs.append(dict(x=prefix + tok.encode_toks(act) + [tok.eos], ns=len(prefix)))
    return pairs


def likelihoods(panel, checkpoint, device):
    import torch

    sys.path.insert(0, str(DIVERGENCE))
    from formula_kl import action_logprobs, load_ckpt

    torch.set_num_threads(4)
    model, tok, _ = load_ckpt(str(checkpoint), device)
    pairs = candidate_pairs(panel, tok)
    lp = action_logprobs(model, pairs, budget=4096, device=device)
    totals, offset = [], 0
    for p in pairs:
        tokens = p["x"][p["ns"] :]
        values = lp[offset : offset + len(tokens)].gather(1, torch.tensor(tokens)[:, None])
        totals.append(float(values.double().sum()))
        offset += len(tokens)
    with torch.inference_mode():
        for pair, total in zip(pairs[:2], totals[:2], strict=True):
            x, ns = pair["x"], pair["ns"]
            independent = sum(
                float(
                    model(torch.tensor([x[:i]], device=device))[0, -1].float().log_softmax(0)[x[i]]
                )
                for i in range(ns, len(x))
            )
            if not math.isclose(independent, total, abs_tol=0.015):
                raise ValueError(f"full-action likelihood mismatch: {total} vs {independent}")
    for i, row in enumerate(panel):
        a, b = totals[2 * i : 2 * i + 2]
        log_norm = float(np.logaddexp(a, b))
        if not math.isfinite(log_norm):
            raise ValueError("nonfinite candidate likelihood")
        yield dict(
            name=row["name"],
            useful_index=row["useful"],
            logp=[a, b],
            q=math.exp((a, b)[row["useful"]] - log_norm),
        )


def first_choice(row, rec, *, check_other=False):
    """Resolve citations against correctly copied premises, even on unfinished attempts."""
    states = load()
    env = states.Env(row["prompt"], canon=True, base=rec["base"], assign=True)
    origins = {}
    for step in rec["steps"]:
        act = step["act"]
        if not step.get("ok") or not env.apply(act)[0]:
            return "none"
        eff = env._eff  # actual names assigned by the sampling environment
        if eff[0] == "exact":
            return "none"
        result, n = states.parse_ftoks(eff, 3)
        term = eff[4 + n : -1]
        name = eff[1]
        if len(term) == 1 and term[0].startswith("h") and term[0][1:].isdigit():
            ref = int(term[0][1:])
            if result != env.prem[ref - 1]:
                return "none"
            origins[name] = ref
            continue
        if len(term) == 1 and term[0] in origins:
            if result != env.prem[origins[term[0]] - 1]:
                return "none"
            origins[name] = origins[term[0]]
            continue
        if len(term) == 2 and all(t in origins for t in term):
            fn, arg = [origins[t] for t in term]
            f = env.prem[fn - 1]
            if f[0] == "imp" and (f[1] != env.prem[arg - 1] or f[2] != result):
                return "none"
            for i, branch in enumerate(row["branches"]):
                if [fn, arg] == branch[:2]:
                    return "useful" if i == row["useful"] else "opposite"
        if check_other and len(env.frames) == 1:
            # Check an off-branch atomic inference even when the *rest* of the proof fails.
            # An opened box is a legal first move once the state transition accepts its binder.
            try:
                prefix = states.inverse([*env.text, "exact", name])
                formula, _ = nd.parse_lean_formula(eff, 3)
                goal = nd.nd_formula_text(formula)
                return (row["prompt"].split(" SEQ ")[0] + f" SEQ {goal} PRF", prefix)
            except (states.ParseFail, nd.NDParseError):
                return "none"
        return "other"
    return "none"


def classify_attempts(rows, raw):
    from lean import check, lean_theorem

    labels = []
    with raw.open() as src:
        for line in src:
            rec = json.loads(line)
            labels.append(first_choice(rows[rec["name"]], rec, check_other=True))
    checks = {}
    for probe in dict.fromkeys(label for label in labels if isinstance(label, tuple)):
        try:
            lean_theorem(*probe)
        except (ValueError, IndexError):
            checks[probe] = False
        else:
            checks[probe] = None
    pending = [p for p, verdict in checks.items() if verdict is None]
    if pending:
        checks.update(zip(pending, check(pending, workers=4), strict=True))
    return [
        ("other" if checks[label] else "none") if isinstance(label, tuple) else label
        for label in labels
    ]


def path_labels(row, certificate):
    """Read the cited lines. An identical intermediate on a dead branch earns no credit."""
    lines = nd.parse_proof(certificate.split())
    live = decompose(lines).live
    origin = {}
    first = next((line.idx for line in lines if line.rule not in ("PR", "R")), None)
    premises = {line.idx for line in lines if line.rule == "PR"}
    producers = set()
    intended = fed = False
    fn, arg, exit_fn = row["branches"][row["useful"]]
    for line in lines:
        refs = [origin[r] for r in line.refs]
        origin[line.idx] = refs[0] if line.rule == "R" else line.idx
        if line.rule == "IMPE":
            if refs == [fn, arg] and fn in premises and arg in premises:
                producers.add(line.idx)
            if line.idx in live:
                intended |= exit_fn in premises and refs[0] == exit_fn and refs[1] in producers
                fed |= first in refs
    return intended, fed


def annotate(panel, raw, side, dst, k):
    verdict = json.loads(side.read_text())
    if verdict["src_sha256"] != digest(raw):
        raise ValueError("Lean sidecar belongs to different attempts")
    remaining = dict(verdict["verdicts"])
    rows = {r["name"]: r for r in panel}
    labels = classify_attempts(rows, raw)
    seen, by_id = set(), {}
    outcomes = {name: Counter() for name in rows}
    total = len(panel) * k
    with raw.open() as src, (dst / "attempts.jsonl").open("w") as out:
        for i, line in enumerate(src):
            rec = json.loads(line)
            name, attempt = rec["name"], rec["k"]
            key = f"{name}/{attempt}"
            if key in seen or rec["set"] != "panel" or not 0 <= attempt < k:
                raise ValueError(f"unexpected attempt {key}")
            seen.add(key)
            row = rows[name]
            status = remaining.pop(str(i), None)
            if bool(status) != (rec["end"] == "done" and bool(rec.get("text"))):
                raise ValueError("missing or extraneous Lean verdict")
            if status not in (None, "accepted", "rejected", "parsefail"):
                raise ValueError("unknown Lean verdict")
            label = labels[i]
            intended = fed = False
            if status == "accepted":
                ok, certificate, _ = replay(
                    row["prompt"], [s["act"] for s in rec["steps"]], base=rec["base"], assign=True
                )
                if not ok or certificate != rec["nd"]:
                    raise ValueError("accepted proof does not replay")
                intended, fed = path_labels(row, certificate)
            by_id[key] = status or "unfinished"
            rec.update(
                attempt_id=key,
                first_choice=label,
                intended_chain=intended,
                first_feeds_live_apply=fed and label in ("useful", "opposite"),
            )
            print(json.dumps(rec, separators=(",", ":")), file=out)
            counts = outcomes[name]
            counts[label] += 1
            counts["solves"] += status == "accepted"
            counts["chains"] += intended
            counts["solves_" + label] += status == "accepted"
            counts["chains_" + label] += intended
    if len(seen) != total or remaining or total != verdict["n_attempts"]:
        raise ValueError("incomplete readout")
    (dst / "attempts.lean.json").write_text(
        json.dumps(
            dict(lean=verdict["lean"], src_sha256=digest(dst / "attempts.jsonl"), verdicts=by_id)
        )
    )
    return outcomes


def evaluate(a):
    manifest = json.loads((a.inputs / "manifest.json").read_text())
    path = a.inputs / "panel.jsonl"
    if digest(path) != manifest["panel_sha256"]:
        raise ValueError("panel hash mismatch")
    panel = read_rows(path)
    entry = manifest["checkpoints"][a.cell]
    ckpt = a.cache / entry["source"]
    if digest(ckpt) != entry["sha256"]:
        raise ValueError("checkpoint hash mismatch")
    os.environ.update(
        ND_OFFLINE="1",
        DAN_FORK=str(a.fork.resolve()),
        ND_PANEL_SET=str(path.resolve()),
        LEAN_PREFILTER="off",
        ELAN_TOOLCHAIN="leanprover/lean4:v4.36.0",
    )
    dst = a.out / a.cell
    dst.mkdir(parents=True, exist_ok=True)
    seal = dst / (a.phase + ".complete.json")
    frozen = dict(
        manifest=digest(a.inputs / "manifest.json"),
        evaluator=digest(Path(__file__)),
        cell=a.cell,
        phase=a.phase,
        checkpoint=digest(ckpt),
    )

    def check_seal(marker, expected):
        saved = json.loads(marker.read_text())
        if saved["inputs"] != expected or any(
            digest(dst / n) != h for n, h in saved["files"].items()
        ):
            raise ValueError("existing readout differs from its manifest")

    if seal.exists():
        check_seal(seal, frozen)
        return
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        work = Path(tmp)
        if a.phase == "choices":
            write_rows(work / "choices.jsonl", likelihoods(panel, ckpt, a.device))
            names = ["choices.jsonl"]
        else:
            check_seal(dst / "choices.complete.json", {**frozen, "phase": "choices"})
            raw, side = work / "raw.jsonl", work / "lean.json"
            sampler = [sys.executable, str(DIVERGENCE / "state_visit.py")]
            subprocess.run(
                [
                    *sampler,
                    "sample",
                    "--ckpt",
                    str(ckpt),
                    "--out",
                    str(raw),
                    "--sets",
                    "panel",
                    "--k",
                    str(manifest["k"]),
                    "--batch",
                    str(manifest["batch"]),
                    "--temperature",
                    str(manifest["temperature"]),
                    "--seed",
                    str(manifest["sampling_seed"]),
                    "--max_steps",
                    str(manifest["max_steps"]),
                    "--max_action",
                    str(manifest["max_action"]),
                    "--device",
                    a.device,
                ],
                check=True,
            )
            subprocess.run([*sampler, "lean", "--in", str(raw), "--out", str(side)], check=True)
            by_name = annotate(panel, raw, side, work, manifest["k"])
            choices = {r["name"]: r for r in read_rows(dst / "choices.jsonl")}
            groups = {}
            for row in panel:
                n = row["name"]
                groups.setdefault(row["group"], {})[n] = {**choices[n], **by_name[n]}
            write_rows(
                work / "groups.jsonl", (dict(group=g, problems=v) for g, v in groups.items())
            )
            names = ["attempts.jsonl", "attempts.lean.json", "groups.jsonl"]
        hashes = {n: digest(work / n) for n in names}
        for n in names:
            (work / n).replace(dst / n)
        marker = work / seal.name
        marker.write_text(json.dumps(dict(inputs=frozen, files=hashes)))
        marker.replace(seal)


def summarize(out):
    manifest = json.loads((out / "manifest.json").read_text())
    k, ng = manifest["k"], manifest["groups"]
    data, report, zero = {}, {}, {}
    for seed in range(3):
        for arm in ARMS:
            cell = f"s{seed}/{arm}"
            folder = out / cell
            marker = json.loads((folder / "proofs.complete.json").read_text())
            if (
                marker["inputs"]["cell"] != cell
                or marker["inputs"]["manifest"] != digest(out / "manifest.json")
                or digest(folder / "groups.jsonl") != marker["files"]["groups.jsonl"]
            ):
                raise ValueError("group summaries are from a different readout")
            rows = sorted(read_rows(folder / "groups.jsonl"), key=lambda r: r["group"])
            if [r["group"] for r in rows] != list(range(ng)):
                raise ValueError("group mismatch")
            metrics = []
            counts = {}
            for row in rows:
                probs = row["problems"]
                if set(probs) != {
                    f"g{row['group']:02d}_w{w}_t{t}" for w in range(2) for t in range(2)
                }:
                    raise ValueError("missing matched prompt")
                ps = list(probs.values())
                counts.update(probs)
                group = dict(
                    q=np.mean([p["q"] for p in ps]),
                    all_four=float(
                        all(
                            p["logp"][p["useful_index"]] > p["logp"][1 - p["useful_index"]]
                            for p in ps
                        )
                    ),
                    solve=np.mean([p["solves"] / k for p in ps]),
                    pass_at_32=np.mean([p["solves"] > 0 for p in ps]),
                    intended_chain=np.mean([p["chains"] / k for p in ps]),
                )
                for lbl in LABELS:
                    group["first_" + lbl] = sum(p.get(lbl, 0) for p in ps) / (4 * k)
                    for stat in ("solves", "chains"):
                        group[stat + "_" + lbl] = sum(p.get(stat + "_" + lbl, 0) for p in ps) / (
                            4 * k
                        )
                metrics.append(group)
            data[cell] = {m: np.array([r[m] for r in metrics]) for m in metrics[0]}
            report[cell] = {m: float(v.mean()) for m, v in data[cell].items()}
            zero[cell] = counts
    draws = np.random.default_rng(3701).integers(ng, size=(5000, ng))
    arm_means = {}
    for arm in ARMS:
        arm_means[arm] = {}
        for m in data[f"s0/{arm}"]:
            groups = np.stack([data[f"s{s}/{arm}"][m] for s in range(3)]).mean(0)
            lo, hi = np.quantile(groups[draws].mean(1), [0.025, 0.975])
            arm_means[arm][m] = dict(mean=float(groups.mean()), ci95=[lo, hi])
    contrasts = {}
    for lhs, rhs in [("expert-r5", "replay-r5"), ("expert-r5", "stage1"), ("replay-r5", "stage1")]:
        result = {}
        for m in data["s0/stage1"]:
            deltas = np.stack([data[f"s{s}/{lhs}"][m] - data[f"s{s}/{rhs}"][m] for s in range(3)])
            lo, hi = np.quantile(deltas.mean(0)[draws].mean(1), [0.025, 0.975])
            result[m] = dict(
                per_seed=deltas.mean(1).tolist(), mean=float(deltas.mean()), ci95=[lo, hi]
            )
        contrasts[f"{lhs} minus {rhs}"] = result
    gains = {}
    for s in range(3):
        for stat in ("solves", "chains"):
            hits = [
                {
                    n
                    for n, p in zero[f"s{s}/stage1"].items()
                    if p[stat] == 0 and zero[f"s{s}/{a}"][n][stat] >= k / 2
                }
                for a in ARMS[1:]
            ]
            gains[f"s{s}/{stat}"] = dict(
                expert=len(hits[0]), replay=len(hits[1]), expert_only=len(hits[0] - hits[1])
            )
    summary = dict(
        checkpoints=report,
        arm_means=arm_means,
        contrasts=contrasts,
        zero_to_half=gains,
        n_groups=ng,
        k=k,
        seeds=[0, 1, 2],
        bootstrap_draws=len(draws),
    )
    temp = out / "summary.json.tmp"
    temp.write_text(json.dumps(summary, indent=2) + "\n")
    temp.replace(out / "summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("evaluate")
    for flag in ("inputs", "cache", "fork", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument(
        "--cell", choices=[f"s{s}/{arm}" for s in range(3) for arm in ARMS], required=True
    )
    p.add_argument("--phase", choices=("choices", "proofs"), required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    sub.add_parser("summarize").add_argument("out", type=Path)
    args = ap.parse_args()
    if args.command == "evaluate":
        evaluate(args)
    else:
        summarize(args.out)
