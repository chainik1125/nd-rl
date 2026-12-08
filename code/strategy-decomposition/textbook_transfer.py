"""One fixed, aggregate-only textbook transfer evaluation on the local machine."""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from base_screen import EXPERIMENT, K12, TRAINING, definition, sha256_file
from base_screen_control import ROOT, SAMPLER, sample_command, store
from base_screen_score import classify, lean_version, nd, provenance, replay_attempt
from build_base_screen_eval import theorem_keys, witnesses
from build_chain_recovery import read_rows
from encoder import manifest, verify_manifest

PUBLIC = EXPERIMENT.parent / "textbook-strategy-transfer"
SEALED = ROOT / "code/ws3/textbook72"
LOCAL = ROOT / "docs/textbook-problem/textbook72/strategy-transfer-1"
CACHE = Path.home() / ".cache/nd-rl"
FORK = CACHE / "fork_dan"
CONFIG = PUBLIC / "registration.json"
MODELS = ("m14", "m15", "m16", "m17", "m18")
FIELDS = ("valid", "live", "written", "live_named", "written_named")


def load(path):
    return json.loads(path.read_text())


def checkpoint(model):
    if model == "full":
        return CACHE / "dan_ckpts/stage1_best12_s0_b1200.pt"
    job = model + ("-explore3" if model in ("m14", "m15") else "-train")
    return CACHE / "strategy-decomposition/base-screen-1/jobs" / job / "ckpts/stage1.pt"


def preflight(config):
    if verify_manifest() or sha256_file(SAMPLER) != config["sampler_sha256"]:
        raise ValueError("Sampler or pinned environment differs from registration")
    head = subprocess.check_output(["git", "-C", FORK, "rev-parse", "HEAD"], text=True).strip()
    if head != manifest()["source"]["git_head"]:
        raise ValueError("Wrong fork revision")
    subprocess.run(["git", "-C", FORK, "diff", "--quiet", "HEAD", "--", "*.py"], check=True)
    for model, expected in config["checkpoints"].items():
        arm = "full" if model == "full" else "holdout"
        meta = provenance("m14" if model == "full" else model, arm, checkpoint(model))
        if meta["checkpoint_sha256"] != expected:
            raise ValueError(f"{model}: checkpoint hash differs from registration")
    print(lean_version(), flush=True)


def prepare_panel():
    """Only the name and prompt go to the sampler. Report overlap by aggregate counts."""
    book = []
    for filename, spec in load(SEALED / "MANIFEST.json")["files"].items():
        path = SEALED / filename
        records = list(read_rows(path))
        if sha256_file(path) != spec["sha256"] or len(records) != spec["records"]:
            raise ValueError("Textbook release mismatch")
        split = {"textbook_dev.jsonl": "dev58", "textbook_train.jsonl": "train14"}[filename]
        book.extend(dict(name=r["name"], prompt=r["prompt"], split=split) for r in records)
    if len(book) != 72 or len({r["name"] for r in book}) != 72:
        raise ValueError("Incomplete textbook panel")

    # Any protected row was removed in every mask. Verify all 23 masks, then
    # test the intersection against the original theorem-class overlap keys.
    release = load(EXPERIMENT / "training-manifest.json")
    if sha256_file(K12) != release["k12_sha256"]:
        raise ValueError("K12 corpus differs from the audited release")
    removed = np.ones(release["source_rows"], dtype=bool)
    for model, spec in release["models"].items():
        path = TRAINING / (model + ".keep")
        if sha256_file(path) != spec["keep_sha256"]:
            raise ValueError("K12 training mask mismatch")
        removed &= np.frombuffer(path.read_bytes(), dtype=np.uint8) == 0
    candidates = set(np.flatnonzero(removed))
    book_keys = [theorem_keys(r["prompt"]) for r in book]
    flagged = set()
    matched_rows = 0
    for i, row in enumerate(read_rows(K12)):
        if i in candidates:
            keys = theorem_keys(row["prompt"])
            matches = {j for j, b in enumerate(book_keys) if not keys.isdisjoint(b)}
            matched_rows += bool(matches)
            flagged.update(matches)
    if matched_rows != release["shared_protected_rows"]:
        raise ValueError("Protected K12 row count differs from the registered overlap audit")
    for i, r in enumerate(book):
        r["flagged"] = i in flagged
    return book


def write_panel(folder, book):
    path = folder / "prompts.jsonl"
    data = "".join(json.dumps(dict(name=r["name"], prompt=r["prompt"])) + "\n" for r in book)
    if path.exists() and path.read_text() != data:
        raise ValueError("Panel changed since sampling")
    if not path.exists():
        path.write_text(data)
    return path


def sample(folder, arm, panel, config):
    path = folder / f"{arm}.jsonl"
    if path.is_file():
        return path
    tmp = path.with_suffix(".partial")
    args = sample_command(
        checkpoint(arm), tmp, config["k"], config["temperature"], config["seed"], config["device"]
    )
    args[args.index("--batch") + 1] = str(config["batch"])
    args.extend(["--threads", str(config["threads"])])
    with (folder / f"{arm}.log").open("a") as log:
        subprocess.run(
            args,
            env=dict(os.environ, DAN_FORK=str(FORK), ND_PANEL_SET=str(panel)),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    tmp.replace(path)
    return path


def score_file(raw, book, k, exclusions):
    """Lean judges each proof once. Score relevant detector families on accepted proofs."""
    index = {row["name"]: i for i, row in enumerate(book)}
    tasks = sorted({definition(m)[0] for m in exclusions})
    out = {m: np.zeros((len(book), len(FIELDS)), dtype=int) for m in exclusions}
    seen = set()
    items = []
    for r in read_rows(raw):
        i = index[r["name"]]
        key = i, r["k"]
        if r["set"] != "panel" or r["thm"] != i or not 0 <= r["k"] < k or key in seen:
            raise ValueError("Invalid or duplicate attempt ID")
        seen.add(key)
        prompt = book[i]["prompt"]
        proof, tactics = replay_attempt(r, prompt)
        items.append(
            dict(name=r["name"], k=r["k"], record=r, prompt=prompt, proof=proof, tactics=tactics)
        )
    if len(seen) != len(book) * k:
        raise ValueError("Missing attempts")
    for item, (verdict, first) in zip(items, classify(items, tasks[0]), strict=True):
        if verdict != "accepted":
            continue
        evidence = {tasks[0]: first}
        if len(tasks) > 1:
            proof = nd.parse_proof(item["proof"].split())
            evidence.update({t: witnesses(proof, t) for t in tasks[1:]})
        for model in exclusions:
            task, detector = definition(model)
            own, named = evidence[task][detector], evidence[task]["specific"]
            out[model][index[item["name"]]] += [
                1,
                any(w["live"] for w in own),
                bool(own),
                any(w["live"] for w in named),
                bool(named),
            ]
    return {m: a.tolist() for m, a in out.items()}


def aggregate(book, results, config):
    k = config["k"]
    rng = np.random.default_rng(config["bootstrap_seed"])
    rows = []
    for label, mask in [
        ("all72", np.ones(len(book), dtype=bool)),
        ("dev58", np.array([r["split"] == "dev58" for r in book])),
        ("train14", np.array([r["split"] == "train14" for r in book])),
        ("excluding_overlap", np.array([not r["flagged"] for r in book])),
    ]:
        n = int(mask.sum())
        indices = rng.integers(n, size=(config["bootstrap_draws"], n))
        for m in MODELS:
            h = np.array(results[m][m])[mask]
            c = np.array(results["full"][m])[mask]
            for i, field in enumerate(FIELDS):
                for by_problem in (False, True):
                    h_values = (h[:, i] > 0).astype(int) if by_problem else h[:, i]
                    c_values = (c[:, i] > 0).astype(int) if by_problem else c[:, i]
                    per = 1 if by_problem else k
                    diffs = (h_values - c_values) * (100.0 / per)
                    low, high = np.quantile(diffs[indices].mean(axis=1), [0.025, 0.975])
                    rows.append(
                        dict(
                            group=label,
                            model=m,
                            measure=field,
                            unit="problems" if by_problem else "attempts",
                            denominator=n * per,
                            holdout=int(h_values.sum()),
                            full=int(c_values.sum()),
                            difference_pp=round(float(diffs.mean()), 4),
                            ci95_low_pp=round(float(low), 4),
                            ci95_high_pp=round(float(high), 4),
                        )
                    )
    return rows


def publish_summary(rows):
    sources = (
        EXPERIMENT / "final-counts.csv",
        EXPERIMENT.parent / "base-screen-m14-m15/readout-counts.csv",
    )
    discovery = {}
    for source in sources:
        with source.open() as f:
            for r in csv.DictReader(f):
                if (
                    r["model"] in MODELS
                    and r["split"] == "discovery"
                    and not r["job"].endswith("control")
                ):
                    key = definition(r["model"])[1] + "_live"
                    discovery[r["model"]] = int(r[key]), int(r["attempts"])
    measures = {(r["model"], r["measure"], r["unit"]): r for r in rows if r["group"] == "all72"}
    lines = [
        "# Textbook strategy transfer",
        "",
        "One seed per checkpoint, 72 textbook problems and 32 attempts per problem. "
        "Target hits below are Lean-accepted proofs with a live use of the excluded "
        "strategy. Intervals are paired 95% problem-bootstrap intervals for holdout "
        "minus control, in percentage points.",
        "",
        "| Holdout | Synthetic target hits | Textbook target hits, holdout / full | "
        "Difference (95% interval), pp | Problems with a hit, holdout / full | "
        "Valid attempts, holdout / full | Problems solved, holdout / full |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def counts(model, field, unit):
        cell = measures[model, field, unit]
        return f"{cell['holdout']} / {cell['full']}"

    lower = 0
    for m in MODELS:
        r = measures[m, "live", "attempts"]
        h, n = discovery[m]
        lower += r["holdout"] * n < h * r["denominator"]

        lines.append(
            f"| {m}"
            f" | {h}/{n}"
            f" | {counts(m, 'live', 'attempts')}"
            f" | {r['difference_pp']:.2f} ({r['ci95_low_pp']:.2f} to {r['ci95_high_pp']:.2f})"
            f" | {counts(m, 'live', 'problems')}"
            f" | {counts(m, 'valid', 'attempts')}"
            f" | {counts(m, 'valid', 'problems')} |"
        )
    lines += [
        "",
        f"{lower} of five holdouts used the excluded strategy on a smaller share of "
        "attempts on the textbook set than on synthetic discovery. The registered "
        "prediction was at least three. The benchmarks differ in how often the "
        "strategy is useful. The textbook denominators are 2,304 attempts and 72 "
        "problems per checkpoint.",
        "",
        "The aggregate table includes the 58- and 14-problem splits, the "
        "overlap-excluded comparison, and written and live detections. One training "
        "seed limits generalization. Independent reviewer recount is pending. "
        "[Aggregate results](aggregate.csv) · [Protocol](proposal.md)",
    ]
    dest = PUBLIC / "results.md"
    dest.with_suffix(".tmp").write_text("\n".join(lines) + "\n")
    dest.with_suffix(".tmp").replace(dest)


def evaluate(folder, book, config, smoke=False):
    panel = write_panel(folder, book)
    binding = dict(config=config, panel_sha256=sha256_file(panel))
    receipt = folder / "inputs.json"
    if receipt.exists() and load(receipt) != binding:
        raise ValueError("Resume inputs differ")
    store(receipt, binding)
    results = {}
    for arm in ("full",) if smoke else ("full", *MODELS):
        print(f"{arm}: sampling", flush=True)
        raw = sample(folder, arm, panel, config)
        digest = sha256_file(raw)
        saved = folder / f"{arm}.scored.json"
        if saved.exists():
            rec = load(saved)
            if rec["raw_sha256"] != digest:
                raise ValueError("Attempt file changed after scoring")
        else:
            rec = dict(
                raw_sha256=digest,
                counts=score_file(raw, book, config["k"], MODELS if arm == "full" else [arm]),
            )
            store(saved, rec)
        results[arm] = rec["counts"]
        print(f"{arm}: {len(book) * config['k']} attempts verified", flush=True)
    if smoke:
        return results
    rows = aggregate(book, results, config)
    dest = PUBLIC / "aggregate.csv"
    with dest.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    dest.with_suffix(".tmp").replace(dest)
    publish_summary(rows)
    finished = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    (PUBLIC / "status.md").write_text(
        "# Textbook transfer evaluation\n\nAll six checkpoints completed. "
        f"[Aggregate results](results.md)\n\nDONE {finished}\n"
    )
    print("DONE: all six checkpoints and paired aggregates verified", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "run"])
    args = parser.parse_args()
    config = load(CONFIG)
    preflight(config)
    if args.mode == "smoke":
        # Synthetic targets exercise both construction dependencies, never sealed rows.
        with tempfile.TemporaryDirectory() as name:
            book = [
                next(read_rows(EXPERIMENT / "artifacts/eval-v1" / m / "discovery.jsonl"))
                for m in ("m14", "m16")
            ]
            smoke = dict(config, k=8)
            result = evaluate(Path(name), book, smoke, True)["full"]
            if not any(sum(row[0] for row in result[m]) for m in MODELS):
                raise ValueError("Smoke did not exercise accepted proof scoring")
            toy = [
                dict(r, split=s, flagged=False)
                for r, s in zip(book, ("dev58", "train14"), strict=True)
            ]
            identical = {"full": result, **{m: {m: result[m]} for m in MODELS}}
            if any(
                r["difference_pp"] or r["ci95_low_pp"] or r["ci95_high_pp"]
                for r in aggregate(toy, identical, smoke)
            ):
                raise ValueError("Identical-checkpoint smoke comparison differs")
    else:
        LOCAL.mkdir(parents=True, exist_ok=True)
        with (LOCAL / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            evaluate(LOCAL, prepare_panel(), config)


if __name__ == "__main__":
    main()
