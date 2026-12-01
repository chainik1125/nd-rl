"""Chain-choice free proofs with premises cited in any order (run `cc-r5-anyorder-1`).

The pinned environment is never edited. A subclass lets a proof declare each premise once, at top
level, before the first inference, in any order (`have n : F := h3 ;` may come first); every other
rule is the pinned one. Lean 4.36.0 judges the literal generated proof against the original
theorem. Strategy labels follow the actual premise names: the ND certificate comes from the pinned
inverse parser after the premise citations are renamed into declaration order, and the premise
each certificate line stands for is read off the declaration order kept beside it.

Commands (laptop unless noted):
  freeze   --parent ~/.cache/nd-rl/chain-choice/cc-r5-1 --inputs <dir>   # panel, choices, manifest
  evaluate --inputs --cache --fork --out --cell s0/expert-r5 --phase proofs [--device cuda]  (pod)
  smoke    --inputs --cache --fork --out --cell ... --prompts 2 --k 2 --device cpu
  compare  --parent <cc-r5-1 mirror> --run <this run's mirror>   # strict vs any order, by prompt
  summarize <run mirror>   # chain_choice.summarize on the any-order groups
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "textbook_problem")]
import chain_choice as strict  # noqa: E402  (the registered evaluator: record formats, summarize)
from encoder import load, state_tokenizer  # noqa: E402
from proof_methods import nd  # noqa: E402

ARMS = strict.ARMS
LABELS = strict.LABELS
NAME_BASE_MAX = 32  # state_visit.NAME_BASE_MAX: the per-attempt canonical name offset range
PILOT_GROUPS = 8  # chain_choice_order_probe: Random(1819) picks 8, Random(1820) orders the rest
PILOT_MORE = 32  # the four "more" invocations covered offsets 8, 16, 24 and 32 of that order
digest = strict.digest
read_rows = strict.read_rows
write_rows = strict.write_rows


def premise_index(act):
    """-> k for a premise declaration `have n : F := hk ;`, else None."""
    if len(act) >= 5 and act[-1] == ";" and act[-3] == ":=":
        name = act[-2]
        if name[0] == "h" and name[1:].isdigit():
            return int(name[1:])
    return None


def relax(states):
    """The pinned Env with any-order premise declarations; `states` is a state_env module."""

    class AnyOrderEnv(states.Env):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.declared = []  # original premise indices, in declaration order

        def _apply(self, act):
            k = premise_index(act)
            if k is None or not 1 <= k <= len(self.prem):
                return super()._apply(act)  # the pinned rule, including its own PR checks
            if k in self.declared:
                raise states.ParseFail("repeated premise")
            # The pinned check reads `k == n_pr + 1`; it still enforces top level and no prior
            # inference. The counter is restored to the number of declarations afterwards.
            self.n_pr = k - 1
            try:
                super()._apply(act)
            finally:
                self.n_pr = len(self.declared)
            self.declared.append(k)
            self.n_pr = len(self.declared)

    return AnyOrderEnv


def certificate(states, text, declared):
    """ND certificate of a finished any-order proof, or 'LEANPARSE <reason>'.

    Certificate premise lines carry no premise identity, so renaming the citations into
    declaration order gives the pinned parser a strict-order proof with the same inferences.
    """
    rename = {f"h{k}": f"h{i + 1}" for i, k in enumerate(declared)}
    cited = [t for t in text if t[0] == "h" and t[1:].isdigit()]
    if cited != [f"h{k}" for k in declared]:
        return "LEANPARSE premise citations differ from the declarations"
    try:
        return states.inverse([rename.get(t, t) for t in text])
    except states.ParseFail as e:
        return f"LEANPARSE {e}"


def replay(states, prompt, actions, *, base, assign=True):
    """Apply actions to a fresh any-order environment -> (ok, certificate or reason, env)."""
    env = relax(states)(prompt, canon=True, base=base, assign=assign)
    for action in actions:
        ok, why = env.apply(list(action))
        if not ok:
            return False, why, env
        if env.done:
            break
    if not env.done:
        return False, "incomplete", env
    body = certificate(states, env.text, env.declared)
    return not body.startswith("LEANPARSE"), body, env


def lean_sources(statements, texts):
    return [f"{s} {t}" for s, t in zip(statements, texts, strict=True)]


def check_lean(sources, workers=None):
    import lean

    return lean.lean_check.check_theorems(sources, workers=workers)


def lean_version():
    import lean

    return subprocess.run(
        [lean.lean_check.find_lean(), "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()


# ----------------------------------------------------------------- sampling (pod)


def sample(panel, checkpoint, out, cfg, device, k=None, limit=None, threads=4):
    """state_visit.cmd_sample with the any-order environment and literal Lean text.

    Same job order, name offsets, batch layout and sampling seeds as the registered readout, so
    the k-th attempt on a prompt draws the same canonical-name offset as in cc-r5-1.
    """
    import torch

    torch.set_num_threads(threads)
    fork = Path(os.environ["DAN_FORK"])
    sys.path.insert(0, str(fork))
    import state_env as fork_states
    from model import load_ckpt
    from sample import generate_ids_fast

    Env = relax(fork_states)
    model, tok, _ = load_ckpt(str(checkpoint), device)
    if not getattr(tok, "canon", False):
        raise ValueError("expects a lean_staten checkpoint")
    thms = [dict(set="panel", name=r["name"], prompt=r["prompt"], schema=None) for r in panel]
    if limit:
        thms = thms[:limit]
    k = k or cfg["k"]
    jobs = [(i, kk) for i in range(len(thms)) for kk in range(k)]
    ends = Counter()
    live, nxt, wave, t0 = [], 0, 0, time.time()
    with out.open("w") as fo:

        def finish(e, rec, end):
            rec["end"] = end
            rec["n_steps"] = e.steps
            rec["declared"] = list(e.declared)
            if e.done:
                rec["nd"] = certificate(fork_states, e.text, e.declared)
                rec["text"] = tok.text(e.text)  # the literal proof Lean judges
            fo.write(json.dumps(rec) + "\n")
            ends[end] += 1

        while nxt < len(jobs) or live:
            while len(live) < cfg["batch"] and nxt < len(jobs):
                i, kk = jobs[nxt]
                base = random.Random(cfg["sampling_seed"] * 1000003 + nxt).randint(0, NAME_BASE_MAX)
                e = Env(thms[i]["prompt"], canon=True, base=base, assign=True)
                rec = dict(set="panel", name=thms[i]["name"], schema=None, thm=i, k=kk, base=base)
                rec["steps"] = []
                live.append((e, rec))
                nxt += 1
            pids = [
                tok.encode_toks(
                    (e.hist + e.state_tokens()) if tok.with_history else e.state_tokens()
                )
                for e, _ in live
            ]
            with torch.no_grad():
                outs = generate_ids_fast(
                    model,
                    tok,
                    pids,
                    goals=None,
                    greedy=False,
                    temperature=cfg["temperature"],
                    max_new=cfg["max_action"],
                    seed=cfg["sampling_seed"] * 100003 + wave,
                    early="eos",
                    compact=True,
                )
            wave += 1
            keep = []
            for (e, rec), o, p in zip(live, outs, pids, strict=True):
                atoks, ended = tok.decode_action(o)
                fr = e.frames[-1]
                step = dict(d=len(e.frames) - 1, fk=fr.kind, sl=len(p), act=atoks)
                if not ended:
                    rec["steps"].append(step)
                    finish(e, rec, "truncated")
                    continue
                ok, why = e.apply(atoks)
                step["ok"] = ok
                rec["steps"].append(step)
                if not ok:
                    rec["why"] = why
                    finish(e, rec, "syntax")
                elif e.done:
                    finish(e, rec, "done")
                elif e.steps >= cfg["max_steps"]:
                    finish(e, rec, "step_cap")
                else:
                    keep.append((e, rec))
            live = keep
            if wave % 10 == 0:
                print(
                    f"  wave {wave}: {sum(ends.values())}/{len(jobs)} attempts done, "
                    f"{len(live)} live, {time.time() - t0:.0f}s",
                    flush=True,
                )
    print(f"done {len(jobs)} attempts in {time.time() - t0:.0f}s: {dict(ends)}", flush=True)


def lean_sidecar(panel, raw, side, workers=None):
    """Lean verdicts for the literal text of every finished attempt, keyed by row index."""
    import lean

    prompts = {r["name"]: r["prompt"] for r in panel}
    rows = read_rows(raw)
    finished = [i for i, r in enumerate(rows) if r.get("end") == "done" and r.get("text")]
    t0 = time.time()
    sources = lean_sources(
        [lean.statement(prompts[rows[i]["name"]]) for i in finished],
        [rows[i]["text"] for i in finished],
    )
    verdicts = dict(
        zip(
            map(str, finished),
            ("accepted" if ok else "rejected" for ok in check_lean(sources, workers)),
            strict=True,
        )
    )
    side.write_text(
        json.dumps(
            dict(
                src=str(raw),
                src_sha256=digest(raw),
                n_attempts=len(rows),
                n_finished=len(finished),
                verdicts=verdicts,
                counts=dict(Counter(verdicts.values())),
                lean=lean_version(),
                wall_s=time.time() - t0,
                literal_text=True,
            )
        )
    )


# ----------------------------------------------------------------- scoring


def first_choice(row, rec, states, *, check_other=False):
    """chain_choice.first_choice with any-order declarations; citations resolve by premise name."""
    env = relax(states)(row["prompt"], canon=True, base=rec["base"], assign=True)
    origins = {}
    for step in rec["steps"]:
        act = step["act"]
        if not step.get("ok") or not env.apply(act)[0]:
            return "none"
        eff = env._eff
        if eff[0] == "exact":
            return "none"
        result, n = states.parse_ftoks(eff, 3)
        term = eff[4 + n : -1]
        name = eff[1]
        if len(term) == 1 and term[0].startswith("h") and term[0][1:].isdigit():
            ref = int(term[0][1:])
            if result != env.prem[ref - 1]:
                return "none"  # a mistyped premise copy: Lean rejects it, no credit either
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
            # An off-branch atomic inference on an unfinished attempt: Lean judges the literal
            # prefix closed by `exact`, against the theorem with the inferred formula as its goal.
            try:
                formula, _ = nd.parse_lean_formula(eff, 3)
                goal = nd.nd_formula_text(formula)
            except (states.ParseFail, nd.NDParseError):
                return "none"
            text = state_tokenizer().text([*env.text, "exact", name])
            return (row["prompt"].split(" SEQ ")[0] + f" SEQ {goal} PRF", text)
        return "other"
    return "none"


def classify_attempts(rows, raw, states):
    import lean

    labels = []
    with raw.open() as src:
        for line in src:
            rec = json.loads(line)
            labels.append(first_choice(rows[rec["name"]], rec, states, check_other=True))
    probes = list(dict.fromkeys(label for label in labels if isinstance(label, tuple)))
    checks = {}
    if probes:
        sources = lean_sources([lean.statement(p) for p, _ in probes], [t for _, t in probes])
        checks = dict(zip(probes, check_lean(sources, workers=4), strict=True))
    return [
        ("other" if checks[label] else "none") if isinstance(label, tuple) else label
        for label in labels
    ]


def path_labels(row, certificate_text, declared):
    """chain_choice.path_labels with the premise each certificate line stands for.

    -> (intended chain on a live path, first inference feeds a live application).
    """
    from proof_methods import decompose

    lines = nd.parse_proof(certificate_text.split())
    live = decompose(lines).live
    pr_lines = [line.idx for line in lines if line.rule == "PR"]
    if len(pr_lines) != len(declared):
        raise ValueError("certificate premise lines do not match the declarations")
    premise_of = dict(zip(pr_lines, declared, strict=True))
    origin = {}
    first = next((line.idx for line in lines if line.rule not in ("PR", "R")), None)
    producers = set()
    intended = fed = False
    fn, arg, exit_fn = row["branches"][row["useful"]]
    for line in lines:
        refs = [origin[r] for r in line.refs]
        origin[line.idx] = refs[0] if line.rule == "R" else line.idx
        if line.rule == "IMPE":
            if [premise_of.get(r) for r in refs] == [fn, arg]:
                producers.add(line.idx)
            if line.idx in live:
                intended |= premise_of.get(refs[0]) == exit_fn and refs[1] in producers
                fed |= first in refs
    return intended, fed


def annotate(panel, raw, side, dst, k, states):
    verdict = json.loads(side.read_text())
    if verdict["src_sha256"] != digest(raw):
        raise ValueError("Lean sidecar belongs to different attempts")
    remaining = dict(verdict["verdicts"])
    rows = {r["name"]: r for r in panel}
    labels = classify_attempts(rows, raw, states)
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
            if status not in (None, "accepted", "rejected"):
                raise ValueError("unknown Lean verdict")
            label = labels[i]
            intended = fed = False
            if status == "accepted":
                ok, body, env = replay_any(states, row["prompt"], rec)
                if not ok or body != rec["nd"] or env.declared != rec["declared"]:
                    raise ValueError("accepted proof does not replay")
                intended, fed = path_labels(row, body, rec["declared"])
            by_id[key] = status or "unfinished"
            opened = bool(rec["steps"] and rec["steps"][0].get("ok"))
            rec.update(
                attempt_id=key,
                first_choice=label,
                intended_chain=intended,
                first_feeds_live_apply=fed and label in ("useful", "opposite"),
                first_action_ok=opened,
            )
            print(json.dumps(rec, separators=(",", ":")), file=out)
            counts = outcomes[name]
            counts[label] += 1
            counts["opens"] += opened
            counts["finished"] += rec["end"] == "done"
            counts["solves"] += status == "accepted"
            counts["chains"] += intended
            counts["solves_" + label] += status == "accepted"
            counts["chains_" + label] += intended
    if len(seen) != total or remaining or total != verdict["n_attempts"]:
        raise ValueError("incomplete readout")
    (dst / "attempts.lean.json").write_text(
        json.dumps(
            dict(
                lean=verdict["lean"],
                src_sha256=digest(dst / "attempts.jsonl"),
                verdicts=by_id,
                literal_text=True,
            )
        )
    )
    return outcomes


def replay_any(states, prompt, rec):
    return replay(states, prompt, [s["act"] for s in rec["steps"]], base=rec["base"])


# ----------------------------------------------------------------- inputs and evaluate


def freeze(a):
    """Inputs for the any-order run: the parent's panel, its nine choice readouts, a manifest."""
    parent = json.loads((a.parent / "manifest.json").read_text())
    if digest(a.parent / "panel.jsonl") != parent["panel_sha256"]:
        raise ValueError("parent panel hash mismatch")
    if a.inputs.exists():
        raise FileExistsError(a.inputs)
    a.inputs.mkdir(parents=True)
    shutil.copy2(a.parent / "panel.jsonl", a.inputs / "panel.jsonl")
    parent_manifest = digest(a.parent / "manifest.json")
    choices, evaluators = {}, set()
    for seed in range(3):
        for arm in ARMS:
            cell = f"s{seed}/{arm}"
            folder = a.parent / cell
            seal = json.loads((folder / "choices.complete.json").read_text())
            if (
                seal["inputs"]["cell"] != cell
                or seal["inputs"]["phase"] != "choices"
                or seal["inputs"]["manifest"] != parent_manifest
                or seal["inputs"]["checkpoint"] != parent["checkpoints"][cell]["sha256"]
                or digest(folder / "choices.jsonl") != seal["files"]["choices.jsonl"]
            ):
                raise ValueError(f"parent choices readout {cell} is not sealed by its manifest")
            evaluators.add(seal["inputs"]["evaluator"])
            dst = a.inputs / "choices" / cell
            dst.mkdir(parents=True)
            shutil.copy2(folder / "choices.jsonl", dst / "choices.jsonl")
            shutil.copy2(folder / "choices.complete.json", dst / "choices.complete.json")
            choices[cell] = seal["files"]["choices.jsonl"]
    if len(evaluators) != 1:
        raise ValueError("parent choices come from different evaluators")
    panel = read_rows(a.inputs / "panel.jsonl")
    groups = sorted({r["group"] for r in panel})
    pilot = random.Random(1819).sample(groups, PILOT_GROUPS)
    rest = sorted(set(groups) - set(pilot))
    ordered = pilot + random.Random(1820).sample(rest, len(rest))
    touched = sorted(ordered[: PILOT_GROUPS + PILOT_MORE])
    manifest = {
        key: parent[key]
        for key in (
            "panel_sha256",
            "checkpoints",
            "panel_seed",
            "groups",
            "k",
            "batch",
            "sampling_seed",
            "temperature",
            "max_steps",
            "max_action",
        )
    }
    manifest.update(
        run=a.run,
        order="any",
        evaluator="chain_choice_anyorder.py",
        phases=["proofs"],
        parent=dict(
            run=parent.get("run", "cc-r5-1"),
            manifest_sha256=parent_manifest,
            evaluator_sha256=evaluators.pop(),
            choices=choices,
        ),
        pilot_groups=dict(
            seeds=[1819, 1820],
            touched=touched,
            untouched=[g for g in groups if g not in touched],
        ),
    )
    (a.inputs / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(digest(a.inputs / "manifest.json"), a.inputs / "manifest.json")


def configure(a, manifest):
    path = a.inputs / "panel.jsonl"
    if digest(path) != manifest["panel_sha256"]:
        raise ValueError("panel hash mismatch")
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
    return read_rows(path), ckpt


def evaluate(a):
    manifest = json.loads((a.inputs / "manifest.json").read_text())
    if manifest.get("order") != "any" or a.phase != "proofs":
        raise ValueError("this evaluator runs the any-order proofs phase only")
    panel, ckpt = configure(a, manifest)
    dst = a.out / a.cell
    dst.mkdir(parents=True, exist_ok=True)
    seal = dst / "proofs.complete.json"
    frozen = dict(
        manifest=digest(a.inputs / "manifest.json"),
        evaluator=digest(Path(__file__)),
        cell=a.cell,
        phase="proofs",
        checkpoint=digest(ckpt),
        order="any",
    )
    if seal.exists():
        saved = json.loads(seal.read_text())
        if saved["inputs"] != frozen or any(
            digest(dst / n) != h for n, h in saved["files"].items()
        ):
            raise ValueError("existing readout differs from its manifest")
        return
    # The parent's choice readout for this cell, verified against the frozen manifest.
    src = a.inputs / "choices" / a.cell
    parent_seal = json.loads((src / "choices.complete.json").read_text())
    if (
        parent_seal["inputs"]["manifest"] != manifest["parent"]["manifest_sha256"]
        or parent_seal["inputs"]["cell"] != a.cell
        or digest(src / "choices.jsonl") != manifest["parent"]["choices"][a.cell]
        or parent_seal["files"]["choices.jsonl"] != manifest["parent"]["choices"][a.cell]
    ):
        raise ValueError("parent choices do not match the frozen manifest")
    states = load()
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        work = Path(tmp)
        raw, side = work / "raw.jsonl", work / "lean.json"
        sample(panel, ckpt, raw, manifest, a.device)
        lean_sidecar(panel, raw, side)
        by_name = annotate(panel, raw, side, work, manifest["k"], states)
        choices = {r["name"]: r for r in read_rows(src / "choices.jsonl")}
        groups = {}
        for row in panel:
            n = row["name"]
            groups.setdefault(row["group"], {})[n] = {**choices[n], **by_name[n]}
        write_rows(work / "groups.jsonl", (dict(group=g, problems=v) for g, v in groups.items()))
        shutil.copy2(src / "choices.jsonl", work / "choices.jsonl")
        names = ["attempts.jsonl", "attempts.lean.json", "groups.jsonl", "choices.jsonl"]
        hashes = {n: digest(work / n) for n in names}
        for n in names:
            (work / n).replace(dst / n)
        shutil.copy2(src / "choices.complete.json", dst / "choices.complete.json")
        marker = work / seal.name
        marker.write_text(json.dumps(dict(inputs=frozen, files=hashes)))
        marker.replace(seal)


def smoke(a):
    """A few prompts and attempts through sampling, Lean and labels; nothing is sealed."""
    manifest = json.loads((a.inputs / "manifest.json").read_text())
    panel, ckpt = configure(a, manifest)
    panel = panel[: a.prompts]
    a.out.mkdir(parents=True, exist_ok=True)
    raw, side = a.out / "smoke.jsonl", a.out / "smoke.lean.json"
    sample(panel, ckpt, raw, manifest, a.device, k=a.k, limit=a.prompts)
    lean_sidecar(panel, raw, side)
    outcomes = annotate(panel, raw, side, a.out, a.k, load())
    print(json.dumps({n: dict(c) for n, c in outcomes.items()}, indent=1))


# ----------------------------------------------------------------- comparison


def compare(a):
    """Strict (cc-r5-1) versus any order per prompt and checkpoint; untouched-group contrasts."""
    manifest = json.loads((a.run / "manifest.json").read_text())
    k, ng = manifest["k"], manifest["groups"]
    panel = read_rows(a.run / "panel.jsonl")
    if digest(a.run / "panel.jsonl") != digest(a.parent / "panel.jsonl"):
        raise ValueError("the two runs use different panels")
    group_of = {r["name"]: r["group"] for r in panel}
    untouched = set(manifest["pilot_groups"]["untouched"])
    cells, per_prompt = {}, []
    chain_rate = {}  # (cell) -> np.array over groups of the any-order intended-chain rate
    for seed in range(3):
        for arm in ARMS:
            cell = f"s{seed}/{arm}"
            strict_rows = read_rows(a.parent / cell / "attempts.jsonl")
            strict_verdicts = json.loads((a.parent / cell / "attempts.lean.json").read_text())
            any_rows = read_rows(a.run / cell / "attempts.jsonl")
            any_verdicts = json.loads((a.run / cell / "attempts.lean.json").read_text())
            by_prompt = {}
            for mode, rows, verdicts in (
                ("strict", strict_rows, strict_verdicts["verdicts"]),
                ("any", any_rows, any_verdicts["verdicts"]),
            ):
                for rec in rows:
                    c = by_prompt.setdefault(rec["name"], Counter())
                    c[mode + "_open"] += bool(rec["steps"] and rec["steps"][0].get("ok"))
                    c[mode + "_finished"] += rec["end"] == "done"
                    c[mode + "_solved"] += verdicts[rec["attempt_id"]] == "accepted"
                    c[mode + "_chain"] += bool(rec["intended_chain"])
                    c[mode + "_first_" + rec["first_choice"]] += 1
            total = Counter()
            for name, c in by_prompt.items():
                total.update(c)
                per_prompt.append(dict(cell=cell, prompt=name, group=group_of[name], **c))
            cells[cell] = {key: v / (len(by_prompt) * k) for key, v in total.items()}
            groups = read_rows(a.run / cell / "groups.jsonl")
            chain_rate[cell] = np.array(
                [np.mean([p["chains"] / k for p in g["problems"].values()]) for g in groups]
            )
    rng = np.random.default_rng(3701)
    idx = sorted(untouched)
    draws = rng.integers(len(idx), size=(5000, len(idx)))
    contrasts = {}
    for lhs, rhs in [("expert-r5", "replay-r5"), ("expert-r5", "stage1"), ("replay-r5", "stage1")]:
        deltas = np.stack(
            [chain_rate[f"s{s}/{lhs}"][idx] - chain_rate[f"s{s}/{rhs}"][idx] for s in range(3)]
        )
        lo, hi = np.quantile(deltas.mean(0)[draws].mean(1), [0.025, 0.975])
        contrasts[f"{lhs} minus {rhs}"] = dict(
            per_seed=deltas.mean(1).tolist(), mean=float(deltas.mean()), ci95=[float(lo), float(hi)]
        )
    out = dict(
        parent=str(a.parent),
        run=str(a.run),
        k=k,
        n_groups=ng,
        untouched_groups=idx,
        per_cell=cells,
        untouched_intended_chain_contrasts=contrasts,
        per_prompt=per_prompt,
    )
    (a.run / "comparison.json").write_text(json.dumps(out, indent=1) + "\n")
    for cell, c in cells.items():
        print(
            f"{cell}: open {c.get('strict_open', 0):.3f} -> {c.get('any_open', 0):.3f}  "
            f"finished {c.get('strict_finished', 0):.3f} -> {c.get('any_finished', 0):.3f}  "
            f"solved {c.get('strict_solved', 0):.4f} -> {c.get('any_solved', 0):.4f}  "
            f"chain {c.get('strict_chain', 0):.4f} -> {c.get('any_chain', 0):.4f}"
        )
    print("untouched-group intended-chain contrasts:", json.dumps(contrasts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--parent", type=Path, default=Path.home() / ".cache/nd-rl/chain-choice/cc-r5-1")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--run", default="cc-r5-anyorder-1")
    for name in ("evaluate", "smoke"):
        p = sub.add_parser(name)
        for flag in ("inputs", "cache", "fork", "out"):
            p.add_argument("--" + flag, type=Path, required=True)
        p.add_argument("--cell", choices=[f"s{s}/{arm}" for s in range(3) for arm in ARMS])
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        if name == "evaluate":
            p.add_argument("--phase", choices=("proofs",), default="proofs")
        else:
            p.add_argument("--prompts", type=int, default=2)
            p.add_argument("--k", type=int, default=2)
    p = sub.add_parser("compare")
    p.add_argument("--parent", type=Path, default=Path.home() / ".cache/nd-rl/chain-choice/cc-r5-1")
    p.add_argument("--run", type=Path, required=True)
    sub.add_parser("summarize").add_argument("out", type=Path)
    args = ap.parse_args()
    if args.command == "freeze":
        freeze(args)
    elif args.command == "evaluate":
        if not args.cell:
            ap.error("--cell is required")
        evaluate(args)
    elif args.command == "smoke":
        if not args.cell:
            ap.error("--cell is required")
        smoke(args)
    elif args.command == "compare":
        compare(args)
    else:
        strict.summarize(args.out)
