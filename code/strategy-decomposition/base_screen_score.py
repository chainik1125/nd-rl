"""Lean-score sampler JSONL shards, resume a checkpoint's readouts, and apply base-screen gates."""

import argparse
import hashlib
import json
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing
from pathlib import Path

from base_screen import (
    DETECTORS,
    EXPERIMENT,
    QUOTAS,
    RETAINED,
    definition,
    load_registry,
    panel,
    sha256_file,
)
from build_base_screen_eval import witnesses
from build_chain_recovery import lean
from encoder import actions_of_certificate, load, replay, state_tokenizer
from factor import nd

FULL_SEED0 = "2a2a9407eb8ad321cec4d90ba609f9c0deca529b73d7f2a407d0b7ccc5a9c040"
CELLS = [
    (split, t) for split in QUOTAS for t in ((0.8, 1.0) if split == "confirmation" else (1.0,))
]


def provenance(model, arm, checkpoint):
    digest = sha256_file(checkpoint)
    spec = load_registry()[model]
    metadata = dict(model=model, arm=arm, checkpoint_sha256=digest, splits=spec["splits"])
    if arm == "full":
        if digest != FULL_SEED0:
            raise ValueError("Unexpected full-K12 seed-0 checkpoint")
    else:
        exposure_path = Path(f"{checkpoint}.exposure.json")
        exposure = json.loads(exposure_path.read_text())
        pool = json.loads((EXPERIMENT / "training-manifest.json").read_text())["models"][model]
        required = dict(
            model=model,
            checkpoint_sha256=digest,
            pool_sha256=pool["pool_sha256"],
            encoded_sha256=pool["encoded_sha256"],
            training_rows_with_written_match=0,
            omitted_consumer_presentations=0,
            loader_skipped=0,
            updates=23951,
        )
        if any(exposure.get(k) != v for k, v in required.items()):
            raise ValueError("Checkpoint and registered training exposure disagree")
        metadata["exposure_sha256"] = sha256_file(exposure_path)
    return metadata


def connect(db, metadata):
    db.execute(
        "create table if not exists run (id integer primary key check(id=1), info text not null)"
    )
    db.execute("""create table if not exists shards (hash text primary key, split text, temp real,
               offset integer, source text, lean text)""")
    db.execute("""create table if not exists attempts (split text, temp real, name text, k integer,
               raw_hash text, shard text, line integer, verdict text, evidence text,
               primary key(split,temp,name,k))""")
    info = json.dumps(metadata, sort_keys=True)
    db.execute("insert or ignore into run values(1,?)", (info,))
    if db.execute("select info from run").fetchone()[0] != info:
        raise ValueError("This database belongs to a different checkpoint or evaluation release")


def replay_attempt(rec, prompt):
    steps = rec["steps"]
    if not 1 <= len(steps) <= 48 or any(len(s["act"]) > 256 for s in steps):
        raise ValueError("Attempt outside registered generation caps")
    if rec["end"] not in {"done", "step_cap", "syntax", "truncated"}:
        raise ValueError(f"Unknown termination {rec['end']}")
    if rec["end"] != "done":
        if rec.get("text") or rec.get("nd"):
            raise ValueError("Unfinished record contains a finished certificate")
        env = load().Env(prompt, canon=True, base=rec["base"], assign=True)
        for i, step in enumerate(steps):
            last = i + 1 == len(steps)
            if last and rec["end"] == "truncated":
                break  # No EOS; the sampler never submitted this last action.
            ok, _ = env.apply(list(step["act"]))
            expected_ok = not (last and rec["end"] == "syntax")
            if ok != expected_ok or env.done:
                raise ValueError("Unfinished attempt disagrees with action replay")
        if rec["end"] == "step_cap" and env.steps != 48:
            raise ValueError("Premature step-cap termination")
        if rec.get("n_steps", env.steps) != env.steps:
            raise ValueError("Sampler step count disagrees with replay")
        return None, None
    ok, proof, env = replay(prompt, [s["act"] for s in steps], base=rec["base"], assign=True)
    if not ok:
        if not rec.get("text") and proof.startswith("LEANPARSE") and rec.get("nd") == proof:
            return None, state_tokenizer().text(env.text)
        raise ValueError("Finished attempt failed action replay")
    if (rec.get("nd"), rec.get("text")) != (
        proof,
        state_tokenizer().text(env.text),
    ) or env.steps != len(steps):
        raise ValueError("Replayed proof differs from sampled output")
    return proof, rec["text"]


def classify(records, task):
    # Check the literal replayed tactics against the registered theorem. A proof's
    # inverse certificate supplies labels only after Lean accepts those tactics.
    sources = {}
    for item in records:
        if item["tactics"] is not None:
            src = lean.statement(item["prompt"]) + " " + item["tactics"]
            sources[src] = False
            item["source"] = src
    sources.update(zip(sources, lean.lean_check.check_theorems(list(sources)), strict=True))
    for item in records:
        src = item.get("source")
        if src is None:
            end = item["record"]["end"]
            yield ("parsefail" if end == "done" else end), {}
        elif sources[src]:
            if item["proof"] is None:
                raise ValueError(f"Unclassified Lean-accepted attempt: {item['name']}/{item['k']}")
            yield "accepted", witnesses(nd.parse_proof(item["proof"].split()), task)
        else:
            yield "parsefail" if item["proof"] is None else "rejected", {}


def verify_references():
    """Exercise the sampler record, Lean verdict and detector paths on every frozen solution."""
    version = lean_version()
    counts = Counter()
    for model in RETAINED:
        task, own = definition(model)
        for split in QUOTAS:
            records = []
            for name, (prompt, ref) in panel(model, split)[0].items():
                actions = actions_of_certificate(prompt, ref["proof"])
                ok, body, env = replay(prompt, actions, assign=True)
                if not ok:
                    raise ValueError(f"{name}: invalid reference action sequence")
                rec = dict(
                    end="done",
                    base=0,
                    nd=body,
                    text=state_tokenizer().text(env.text),
                    steps=[dict(act=a) for a in actions],
                )
                proof, tactics = replay_attempt(rec, prompt)
                records.append(
                    dict(
                        name=name,
                        k=0,
                        record=rec,
                        prompt=prompt,
                        proof=proof,
                        tactics=tactics,
                        ref=ref,
                    )
                )
            for item, (verdict, hits) in zip(records, classify(records, task), strict=True):
                if (
                    verdict != "accepted"
                    or (split == "omitted_k12" and not hits[own])
                    or (split != "omitted_k12" and hits != item["ref"]["witnesses"])
                ):
                    raise ValueError(f"Reference validation failed for {item['name']}")
                counts[split] += 1
    return dict(lean=version, verified=counts, total=counts.total())


def lean_version():
    if lean.verify_manifest():
        raise ValueError("Lean tools differ from the pin")
    version = subprocess.check_output([lean.lean_check.find_lean(), "--version"], text=True).strip()
    if "version 4.36.0," not in version:
        raise ValueError(version)
    return version


def ingest(db, metadata, split, temp, path, offset=0):
    if (split, temp) not in CELLS or offset < 0:
        raise ValueError("Unregistered readout")
    model = metadata["model"]
    task, _ = definition(model)
    prompts, _ = panel(model, split)
    digest = sha256_file(path)
    with db:
        connect(db, metadata)
        prior = db.execute(
            "select split,temp,offset from shards where hash=?", (digest,)
        ).fetchone()
        if prior:
            if prior != (split, temp, offset):
                raise ValueError("Attempt shard reused with different settings")
            return
        version = lean_version()
        db.execute(
            "insert into shards values(?,?,?,?,?,?)",
            (digest, split, temp, offset, str(path), version),
        )
        seen = set()
        batch = []

        def flush():
            for item, (verdict, hits) in zip(batch, classify(batch, task), strict=True):
                db.execute(
                    "insert into attempts values(?,?,?,?,?,?,?,?,?)",
                    (
                        split,
                        temp,
                        item["name"],
                        item["k"],
                        item["hash"],
                        digest,
                        item["line"],
                        verdict,
                        json.dumps(hits),
                    ),
                )
            batch.clear()

        read_hash = hashlib.sha256()
        with path.open("rb") as stream:
            for i, raw in enumerate(stream, 1):
                read_hash.update(raw)
                rec = json.loads(raw)
                name, k = rec["name"], rec["k"] + offset
                if (
                    rec["set"] != "panel"
                    or name not in prompts
                    or type(rec["k"]) is not int
                    or rec["k"] < 0
                    or k >= QUOTAS[split][1]
                ):
                    raise ValueError(f"Unexpected attempt at line {i}")
                if (name, k) in seen:
                    raise ValueError(f"Duplicate ID within shard at line {i}")
                seen.add((name, k))
                row_digest = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
                prior = db.execute(
                    "select raw_hash from attempts where split=? and temp=? and name=? and k=?",
                    (split, temp, name, k),
                ).fetchone()
                if prior:
                    if prior[0] != row_digest:
                        raise ValueError(f"Conflicting retry for {(name, k)}")
                    continue
                prompt = prompts[name][0]
                if rec.get("_prompt", prompt) != prompt:
                    raise ValueError("Sampler and release theorem differ")
                proof, tactics = replay_attempt(rec, prompt)
                batch.append(
                    dict(
                        record=rec,
                        proof=proof,
                        tactics=tactics,
                        prompt=prompt,
                        name=name,
                        k=k,
                        hash=row_digest,
                        line=i,
                    )
                )
                if len(batch) == 512:
                    flush()
        flush()
        if not seen or read_hash.hexdigest() != digest:
            raise ValueError("Empty or changing input shard")


def report(db):
    meta = json.loads(db.execute("select info from run").fetchone()[0])
    model = meta["model"]
    _, own = definition(model)
    result = {}
    for split, temp in CELLS:
        rows, hashes = panel(model, split)
        if hashes != meta["splits"][split]:
            raise ValueError("Registered readout hashes changed after scoring")
        outcomes = {name: Counter() for name in rows}
        for name, verdict, evidence in db.execute(
            "select name,verdict,evidence from attempts where split=? and temp=?", (split, temp)
        ):
            counts = outcomes[name]
            counts["attempts"] += 1
            counts[verdict] += 1
            if verdict == "accepted":
                hits = json.loads(evidence)
                if not hits[own]:
                    counts["valid_without_omitted"] += 1
                if not hits["specific"]:
                    counts["valid_without_named"] += 1
                for label, items in hits.items():
                    if items:
                        counts[label] += 1
                        counts[
                            label + ("_live" if any(h["live"] for h in items) else "_written_only")
                        ] += 1
        total = Counter()
        strata = {}
        problems = {}
        for name, counts in outcomes.items():
            ref = rows[name][1]
            stratum = ref.get("stratum", "original")
            problems[name] = dict(
                group=ref.get("group", name), stratum=stratum, counts=dict(counts)
            )
            total.update(counts)
            strata.setdefault(stratum, Counter()).update(counts)
        n, k = QUOTAS[split]
        complete = all(c["attempts"] == k for c in outcomes.values())
        attempts = total["attempts"]
        result[f"{split}/{temp:.1f}"] = dict(
            complete=complete,
            counts=dict(total),
            problems=problems,
            strata=strata,
            hit_prompts={d: sum(bool(c[d]) for c in outcomes.values()) for d in DETECTORS},
            rates={
                key: total[key] / attempts if attempts else None for key in (*DETECTORS, "accepted")
            },
            pass_at_k=sum(bool(c["accepted"]) for c in outcomes.values()) / n if complete else None,
        )
    output = dict(**meta, cells=result)
    if meta["arm"] == "full":
        output["control_gates"] = control_gates(output)
    return output


def control_gates(full):
    _, own = definition(full["model"])
    gates = {}
    for split, temp in CELLS:
        key = f"{split}/{temp:.1f}"
        cell = full["cells"][key]
        if not cell["complete"]:
            gates[key] = dict(status="incomplete", reasons=[])
            continue
        reasons = []
        if split in {"discovery", "confirmation"}:
            for d in sorted({own, "specific"}):
                if (
                    cell["counts"].get(d, 0) * 20 < cell["counts"]["attempts"]
                    or cell["hit_prompts"][d] * 5 < QUOTAS[split][0]
                ):
                    reasons.append(f"{key}: low control sensitivity ({d})")
        if split == "retained":
            for skill, counts in cell["strata"].items():
                if counts.get("accepted", 0) * 10 < counts["attempts"]:
                    reasons.append(f"{key}: low control solve rate ({skill})")
        gates[key] = dict(status="inconclusive" if reasons else "passed", reasons=reasons)
    return gates


def decision(hold, full):
    for key in ("model", "splits"):
        if hold[key] != full[key]:
            raise ValueError("Holdout/control datasets differ")
    if (hold["arm"], full["arm"]) != ("holdout", "full"):
        raise ValueError("Expected paired holdout/full reports")
    _, own = definition(hold["model"])
    required = {own, "specific"}
    pending = False
    failed = []
    gates = control_gates(full)
    inconclusive = [reason for gate in gates.values() for reason in gate["reasons"]]
    for split, temp in CELLS:
        key = f"{split}/{temp:.1f}"
        h, c = hold["cells"][key], full["cells"][key]
        pending |= not (h["complete"] and c["complete"])
        if split == "omitted_k12":
            continue
        if split == "retained" and h["complete"] and gates[key]["status"] == "passed":
            for skill, counts in c["strata"].items():
                if h["strata"][skill].get("accepted", 0) * 5 < 4 * counts.get("accepted", 0):
                    inconclusive.append(f"{key}: weak retained skill ({skill})")
        cap = 16 if split == "confirmation" else 5
        if h["complete"] or split == "confirmation":
            for d in sorted(required):
                if h["counts"].get(d, 0) > cap:
                    failed.append(f"{key}: exceeds {cap} hits ({d})")
    mandatory_done = all(
        rep["cells"][key]["complete"]
        for rep in (hold, full)
        for key in ("discovery/1.0", "omitted_k12/1.0")
    )
    # A negative decision needs its paired control and the mandatory original readout.
    reasons_ready = all(full["cells"][reason.split(":")[0]]["complete"] for reason in failed)
    if not mandatory_done:
        status = "incomplete"
    elif inconclusive:
        status = "inconclusive"
    elif failed and reasons_ready:
        status = "failed"
    else:
        status = "incomplete" if pending else "qualifying"
    return dict(status=status, failed=failed, inconclusive=inconclusive)


def compare_core(reports, split, temperature, draws=2000, seed=0):
    """Control-adjusted named-strategy rates on complete, matched theorem groups."""
    import numpy as np

    if split not in {"discovery", "confirmation"} or (split, temperature) not in CELLS:
        raise ValueError("Expected a registered strategy-targeted readout")
    cells = {}
    for rep in reports:
        key = rep["model"], rep["arm"]
        if key in cells:
            raise ValueError("Duplicate checkpoint in matched comparison")
        cell = rep["cells"][f"{split}/{temperature:.1f}"]
        if not cell["complete"]:
            raise ValueError("Matched comparisons require complete readouts")
        core = {}
        for problem in cell["problems"].values():
            if problem["stratum"] == "core":
                c = problem["counts"]
                group = problem["group"]
                if group in core:
                    raise ValueError("Repeated core group")
                core[group] = c.get("specific", 0) / c["attempts"]
        cells[key] = core
    models = sorted({m for m, _ in cells})
    tasks = {definition(m)[0] for m in models}
    if (
        len(tasks) != 1
        or len(models) != 3
        or set(cells) != {(m, arm) for m in models for arm in ("full", "holdout")}
    ):
        raise ValueError("Expected a complete registered task triplet and its paired controls")
    groups = sorted(cells[models[0], "full"])
    if not groups or any(set(c) != set(groups) for c in cells.values()):
        raise ValueError("Core theorem groups do not match")
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(groups), size=(draws, len(groups)))

    def estimate(values):
        interval = np.quantile(values[samples].mean(axis=1), [0.025, 0.975])
        return dict(mean=float(values.mean()), ci95=interval.tolist())

    adjusted = {
        m: np.array([cells[m, "holdout"][g] - cells[m, "full"][g] for g in groups]) for m in models
    }
    return dict(
        split=split,
        temperature=temperature,
        groups=len(groups),
        seed=seed,
        draws=draws,
        control_adjusted={m: estimate(v) for m, v in adjusted.items()},
        differences={
            f"{b} minus {a}": estimate(adjusted[b] - adjusted[a])
            for i, a in enumerate(models)
            for b in models[i + 1 :]
        },
    )


def read_report(path):
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        return report(db)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("verify-references")
    score = sub.add_parser("ingest")
    score.add_argument("db", type=Path)
    score.add_argument("model", choices=RETAINED)
    score.add_argument("arm", choices=("holdout", "full"))
    score.add_argument("checkpoint", type=Path)
    score.add_argument("split", choices=QUOTAS)
    score.add_argument("temperature", type=float)
    score.add_argument("raw", type=Path)
    score.add_argument("--k-offset", type=int, default=0)
    summary = sub.add_parser("report")
    summary.add_argument("db", type=Path)
    compare = sub.add_parser("decide")
    compare.add_argument("holdout", type=Path)
    compare.add_argument("full", type=Path)
    core = sub.add_parser("compare-core")
    core.add_argument("split", choices=("discovery", "confirmation"))
    core.add_argument("temperature", type=float)
    core.add_argument("databases", type=Path, nargs=6)
    a = parser.parse_args()
    if a.mode == "verify-references":
        print(json.dumps(verify_references(), indent=2))
    elif a.mode == "ingest":
        with closing(sqlite3.connect(a.db, timeout=60)) as db:
            ingest(
                db,
                provenance(a.model, a.arm, a.checkpoint),
                a.split,
                a.temperature,
                a.raw,
                a.k_offset,
            )
    elif a.mode == "report":
        print(json.dumps(read_report(a.db), indent=2))
    elif a.mode == "compare-core":
        print(
            json.dumps(
                compare_core([read_report(p) for p in a.databases], a.split, a.temperature),
                indent=2,
            )
        )
    else:
        print(json.dumps(decision(read_report(a.holdout), read_report(a.full)), indent=2))
