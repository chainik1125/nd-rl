"""Evaluate only the frozen development panel with all three exposed checkpoints."""

import argparse
import gzip
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from itertools import islice
from pathlib import Path

from base_screen_control import SAMPLER, sample_command, store
from base_screen_score import classify, lean_version, replay_attempt
from build_chain_recovery import read_rows, sha256_file
from encoder import verify_manifest
from factor import nd
from three_step import evidence


def score(raw, book, folder, k):
    seen, counts = set(), {r["name"]: Counter() for r in book}
    records = iter(read_rows(raw))
    with gzip.open(folder / "verdicts.jsonl.gz", "wt") as dest:
        while batch := list(islice(records, 256)):
            items = []
            for rec in batch:
                i, j = rec["thm"], rec["k"]
                if not (
                    type(i) is int
                    and type(j) is int
                    and 0 <= i < len(book)
                    and 0 <= j < k
                    and rec["name"] == book[i]["name"]
                    and rec["set"] == "panel"
                    and (i, j) not in seen
                ):
                    raise ValueError("Unexpected or duplicated attempt")
                seen.add((i, j))
                prompt = book[i]["prompt"]
                proof, tactics = replay_attempt(rec, prompt)
                items.append(
                    dict(
                        name=rec["name"],
                        k=j,
                        record=rec,
                        prompt=prompt,
                        proof=proof,
                        tactics=tactics,
                    )
                )
            for item, (verdict, prior) in zip(items, classify(items, 4), strict=True):
                c = counts[item["name"]]
                c["attempts"] += 1
                tags = []
                if verdict == "accepted":
                    c["valid"] += 1
                    hits = evidence(nd.parse_proof(item["proof"].split()))
                    tags = [tag for tag, nodes in hits.items() if any(live for _, live in nodes)]
                    if ("left" in tags) != any(h["live"] for h in prior["specific"]):
                        raise ValueError("Disagreement with existing m14 detector")
                    c.update(tags)
                print(
                    json.dumps(dict(name=item["name"], k=item["k"], verdict=verdict, live=tags)),
                    file=dest,
                )
    if len(seen) != len(book) * k:
        raise ValueError("Incomplete readout")
    return counts


def decision(counts, groups):
    strata = {}
    for label, tag in [
        ("target", "triple"),
        ("alternative", "triple"),
        ("forward", "forward"),
        ("left", "left"),
    ]:
        rows = [(counts[r["name"]], r["family"]) for r in groups if r["label"] == label]
        strata[label] = dict(
            problems=len(rows),
            attempts=sum(c["attempts"] for c, _ in rows),
            valid=sum(c.get("valid", 0) for c, _ in rows),
            hits=sum(c.get(tag, 0) for c, _ in rows),
            covered=sum(c.get(tag, 0) > 0 for c, _ in rows),
            families=len({f for c, f in rows if c.get(tag, 0)}),
        )
    t = strata["target"]
    checks = dict(
        attempts=t["hits"] >= 103,
        coverage=t["covered"] >= 13,
        families=t["families"] >= 3,
        forward=strata["forward"]["hits"] >= 103,
        left=strata["left"]["hits"] >= 103,
    )
    return dict(strata=strata, checks=checks, passed=all(checks.values()))


def run(inputs, out, device):
    cfg = json.loads((inputs / "gate.json").read_text())
    for name, digest in cfg["inputs"].items():
        if sha256_file(inputs / name) != digest:
            raise ValueError(f"Changed input: {name}")
    if verify_manifest() or sha256_file(SAMPLER) != cfg["sampler"]:
        raise ValueError("Pinned runtime changed")
    version = lean_version()
    panel = inputs / "dev.jsonl"
    book = list(read_rows(panel))
    groups = list(read_rows(inputs / "groups.jsonl"))
    if (
        [r["name"] for r in book] != [r["name"] for r in groups]
        or len({r["name"] for r in book}) != 192
        or Counter(r["label"] for r in groups)
        != {"target": 64, "alternative": 64, "forward": 32, "left": 32}
    ):
        raise ValueError("Unexpected development panel")
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for seed, expected in enumerate(cfg["checkpoints"]):
        ckpt = inputs / f"s{seed}.pt"
        if sha256_file(ckpt) != expected:
            raise ValueError(f"Wrong seed {seed} checkpoint")
        dst = out / f"s{seed}"
        dst.mkdir(exist_ok=True)
        marker = dst / "readout.json"
        identity = dict(
            config=sha256_file(inputs / "gate.json"), checkpoint=expected, device=device
        )
        if marker.exists():
            saved = json.loads(marker.read_text())
            required_files = {"counts.json", "verdicts.jsonl.gz", "attempts.jsonl.gz"}
            if (
                saved["identity"] != identity
                or set(saved["files"]) != required_files
                or any(sha256_file(dst / name) != h for name, h in saved["files"].items())
            ):
                raise ValueError("Restored readout mismatch")
        else:
            with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
                stage = Path(tmp)
                raw = stage / "attempts.jsonl"
                cmd = sample_command(
                    ckpt, raw, cfg["k"], cfg["temperature"], cfg["sampling_seed"], device
                )
                cmd[cmd.index("--batch") + 1] = str(cfg["batch"])
                subprocess.run(
                    cmd, check=True, env=dict(os.environ, ND_PANEL_SET=str(panel.resolve()))
                )
                counts = score(raw, book, stage, cfg["k"])
                store(stage / "counts.json", counts)
                with (
                    raw.open("rb") as src,
                    gzip.open(stage / "attempts.jsonl.gz", "wb", compresslevel=1) as target,
                ):
                    shutil.copyfileobj(src, target)
                raw.unlink()
                files = {p.name: sha256_file(p) for p in stage.iterdir()}
                for p in stage.iterdir():
                    p.replace(dst / p.name)
                store(marker, dict(identity=identity, files=files))
        results[str(seed)] = decision(json.loads((dst / "counts.json").read_text()), groups)
        print(f"seed {seed}: {results[str(seed)]}", flush=True)
        if uri := os.environ.get("BASE_SCREEN_URI"):
            subprocess.run(
                ["hf", "buckets", "sync", str(out), uri, "--format", "quiet"], check=True
            )
    store(
        out / "decision.json",
        dict(
            lean=version,
            seeds=results,
            eligible_for_holdout_pretraining=all(s["passed"] for s in results.values()),
        ),
    )
    files = [
        p
        for p in out.rglob("*")
        if p.is_file()
        and p.name not in ("outputs.json", "worker.log")
        and not p.name.startswith("exit-")
    ]
    store(out / "outputs.json", {str(p.relative_to(out)): sha256_file(p) for p in files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--out", type=Path, default=os.environ.get("BASE_SCREEN_OUT"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.out is None:
        parser.error("--out required outside the guarded pod")
    run(args.inputs, args.out, args.device)
