"""Audit K12 once, freeze 23 keep masks, and export any registered trainer input."""

import argparse
import gzip
import hashlib
import json
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from base_screen import (
    DETECTORS,
    EXPERIMENT,
    K12,
    RETAINED,
    TRAINING,
    load_registry,
    panel,
    update_pairs,
)
from build_base_screen_eval import theorem_keys, witnesses
from build_chain_recovery import audit, sha256_file
from build_omitted_k12 import ROSTER, TASKS, class_key, dropped_by
from encoder import load, state_tokenizer
from factor import nd


def audit_chunk(raw_rows):
    env = load()
    tok = state_tokenizer()
    audited = []
    for raw in raw_rows:
        row = json.loads(raw)
        prompt, proof = row["prompt"], row["proof"]
        mask = dropped_by(proof)
        lines = nd.parse_proof(proof.split())
        steps, _, result = env.decompose(prompt, proof, canon=True)
        rendered = result.nd()
        replayed_lines = lines if rendered == proof else nd.parse_proof(rendered.split())
        # Independent of the bitmask filter: use the scorer's full-certificate witnesses.
        observed = 0
        for task in range(len(TASKS)):
            hits = witnesses(replayed_lines, task)
            for level, detector in enumerate(DETECTORS):
                if hits[detector]:
                    observed |= 1 << (3 * task + level)
        if observed != mask:
            raise ValueError("Trainer action replay and written K12 exclusion disagree")
        pairs = [
            (bytes(tok.encode_toks(s)), bytes(tok.encode_toks(a) + [tok.eos])) for s, a, _ in steps
        ]
        digest = hashlib.sha256()
        update_pairs(digest, pairs)
        audited.append(
            (
                raw,
                mask,
                digest.digest(),
                len(steps),
                Counter(line.rule for line in lines),
                row["n_prem"],
                len(lines),
                theorem_keys(prompt),
                class_key(prompt),
            )
        )
    return audited


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        if path.exists():
            if sha256_file(path) != sha256_file(tmp):
                raise ValueError(f"Refusing to replace different release file {path}")
        else:
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def build(k12, output, workers):
    registry = load_registry()
    roster = json.loads(ROSTER.read_text())
    if sha256_file(k12) != roster["k12_sha256"]:
        raise ValueError("Unregistered K12")
    # Validate the frozen prompt and reference hashes, and check actual class overlap.
    protected = set()
    sealed = audit.load_textbook72()
    if len(sealed) != 72:
        raise ValueError("Incomplete protected set for the mandatory training overlap audit")
    for row in sealed:
        protected.update(theorem_keys(row["prompt"]))
    protected_rows = 0
    additional = Counter()
    synthetic = set()
    omitted = {}
    for model, spec in registry.items():
        for split in spec["splits"]:
            rows, _ = panel(model, split)
            for prompt, _ref in rows.values():
                if split == "omitted_k12":
                    omitted[class_key(prompt)] = model
                else:
                    synthetic.update(theorem_keys(prompt))
    if len(omitted) != 2300:
        raise ValueError("Original readouts share a theorem class")
    stats = {
        m: dict(rows=0, pairs=0, rules=Counter(), premises=Counter(), lines=Counter())
        for m in registry
    }
    masks = {m: bytearray() for m in registry}
    digests = {m: (hashlib.sha256(), hashlib.sha256()) for m in registry}
    bits = {m: 1 << (int(m[1:]) - 1) for m in registry}
    total = pairs = 0
    baseline = dict(rules=Counter(), premises=Counter(), lines=Counter())
    with gzip.open(k12, "rb") as stream, ProcessPoolExecutor(max_workers=workers) as pool:
        # Bound in-flight results, preserving source order for byte-identical exports.
        while chunks := [chunk for _ in range(workers * 2) if (chunk := list(islice(stream, 384)))]:
            for batch in pool.map(audit_chunk, chunks):
                for raw, mask, encoded, count, rules, prem, length, keys, key in batch:
                    total += 1
                    pairs += count
                    if not synthetic.isdisjoint(keys) or (
                        key in omitted and not mask & bits[omitted[key]]
                    ):
                        raise ValueError(f"Evaluation theorem survives at source row {total}")
                    for task in range(9):
                        if ((mask >> (task * 3)) & 7) not in {0, 4, 6, 7}:
                            raise ValueError(f"Non-nested exclusions at source row {total}")
                    baseline["rules"].update(rules)
                    baseline["premises"][prem] += 1
                    baseline["lines"][length] += 1
                    excluded = not protected.isdisjoint(keys)
                    protected_rows += excluded
                    for m, bit in bits.items():
                        strategy_free = not mask & bit
                        if excluded and strategy_free:
                            additional[m] += 1
                        keep = strategy_free and not excluded
                        masks[m].append(keep)
                        if keep:
                            digests[m][0].update(raw)
                            digests[m][1].update(encoded)
                            s = stats[m]
                            s["rows"] += 1
                            s["pairs"] += count
                            s["rules"].update(rules)
                            s["premises"][prem] += 1
                            s["lines"][length] += 1
            if total % 30000 < workers * 768:
                print(f"Audited {total:,} K12 records", flush=True)
    if total != 155000 or {m: s["rows"] + additional[m] for m, s in stats.items()} != RETAINED:
        raise ValueError("Materialized pools disagree with the registered counts")
    release = dict(
        k12_sha256=roster["k12_sha256"],
        source_rows=total,
        source_pairs=pairs,
        shared_protected_rows=protected_rows,
        source_profile=baseline,
        models={},
    )
    for m, s in stats.items():
        release["models"][m] = dict(
            **s,
            removed=total - s["rows"],
            removed_by_strategy=total - RETAINED[m],
            additional_protected_rows_removed=additional[m],
            retained_protected_overlap=0,
            pool_sha256=digests[m][0].hexdigest(),
            encoded_sha256=digests[m][1].hexdigest(),
            keep_sha256=hashlib.sha256(masks[m]).hexdigest(),
            written_exposure=0,
            encoded_exposure=0,
            **registry[m],
        )
        publish(output / f"{m}.keep", masks[m])
    payload = (json.dumps(release, indent=2, sort_keys=True) + "\n").encode()
    publish(output / "manifest.json", payload)
    return payload


def export(k12, mask_dir, model, dest):
    frozen = EXPERIMENT / "training-manifest.json"
    if sha256_file(mask_dir / "manifest.json") != sha256_file(frozen):
        raise ValueError("Mask release differs from the registered training manifest")
    release = json.loads(frozen.read_text())
    spec = release["models"][model]
    mask = (mask_dir / f"{model}.keep").read_bytes()
    if (
        sha256_file(k12) != release["k12_sha256"]
        or hashlib.sha256(mask).hexdigest() != spec["keep_sha256"]
    ):
        raise ValueError("Training inputs differ from manifest")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as out, gzip.open(k12, "rb") as src:
            for row, keep in zip(src, mask, strict=True):
                if keep:
                    out.write(row)
        if sha256_file(tmp) != spec["pool_sha256"]:
            raise ValueError("Exported pool hash mismatch")
        if dest.exists():
            if sha256_file(dest) != spec["pool_sha256"]:
                raise ValueError(f"Different pool exists at {dest}")
        else:
            tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k12", type=Path, default=K12)
    p.add_argument("--masks", type=Path, default=TRAINING)
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("--workers", type=int, default=4)
    e = sub.add_parser("export")
    e.add_argument("model", choices=RETAINED)
    e.add_argument("output", type=Path)
    args = p.parse_args()
    if args.mode == "build":
        publish(EXPERIMENT / "training-manifest.json", build(args.k12, args.masks, args.workers))
    else:
        export(args.k12, args.masks, args.model, args.output)
