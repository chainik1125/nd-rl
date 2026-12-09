"""Build a source-ordered, audited K12 holdout for three-step pretraining."""

import gzip
import hashlib
import json
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from base_screen import K12, update_pairs
from build_base_screen_eval import theorem_keys
from build_chain_recovery import audit, read_rows, sha256_file
from encoder import load, state_tokenizer
from factor import nd
from three_step import evidence

EXP = Path(__file__).resolve().parents[2] / "experiments/strategy-decomposition/three-step-recovery"
OUT = EXP / "artifacts/holdout"
K12_HASH = "19f2812a1d5b9dfa7bf4921e02445a7d41bb77d2b9423c09451c9b7a449bcf37"


def inspect(rows):
    env, tok = load(), state_tokenizer()
    checked = []
    for raw in rows:
        row = json.loads(raw)
        cert = row["proof"]
        hits = {name: bool(v) for name, v in evidence(nd.parse_proof(cert.split())).items()}
        steps, _, result = env.decompose(row["prompt"], cert, canon=True)
        inverse = result.nd()
        if (
            inverse != cert
            and {name: bool(v) for name, v in evidence(nd.parse_proof(inverse.split())).items()}
            != hits
        ):
            raise ValueError("Written and encoded strategy exposure disagree")
        d = hashlib.sha256()
        update_pairs(
            d,
            [
                (bytes(tok.encode_toks(s)), bytes(tok.encode_toks(a) + [tok.eos]))
                for s, a, _ in steps
            ],
        )
        checked.append((raw, hits, theorem_keys(row["prompt"]), len(steps), d.digest()))
    return checked


def build():
    if sha256_file(K12) != K12_HASH:
        raise ValueError("Original K12 changed")
    release = json.loads((EXP / "eval/manifest.json").read_text())
    panels = set()
    for name in ("dev.jsonl", "locked.jsonl", "rollout.jsonl"):
        path = EXP / "eval" / name
        if sha256_file(path) != release["files"][name]:
            raise ValueError("Frozen panel changed")
        for r in read_rows(path):
            panels.update(theorem_keys(r["prompt"]))
    sealed = audit.load_textbook72()
    if len(sealed) != 72:
        raise ValueError("Incomplete protected set")
    protected = set().union(*(theorem_keys(r["prompt"]) for r in sealed))
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        folder = Path(tmp) / "holdout"
        folder.mkdir()
        train = folder / "train.jsonl.gz"
        data, encoded = hashlib.sha256(), hashlib.sha256()
        removed = {"triple": [], "protected": []}
        stats = Counter()
        with (
            gzip.open(K12, "rb") as src,
            train.open("wb") as dest,
            gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0, compresslevel=3) as gz,
            ProcessPoolExecutor(4) as workers,
        ):
            while chunks := [chunk for _ in range(8) if (chunk := list(islice(src, 200)))]:
                for batch in workers.map(inspect, chunks):
                    for raw, hits, keys, pairs, digest in batch:
                        idx = stats["source_rows"]
                        stats["source_rows"] += 1
                        if keys & panels:
                            raise ValueError("K12 overlaps a frozen experiment panel")
                        if hits["triple"]:
                            removed["triple"].append(idx)
                        if keys & protected:
                            removed["protected"].append(idx)
                        if hits["triple"] or keys & protected:
                            continue
                        gz.write(raw)
                        data.update(raw)
                        encoded.update(digest)
                        stats["rows"] += 1
                        stats["pairs"] += pairs
                        stats["forward_rows"] += hits["forward"]
                        stats["left_rows"] += hits["left"]
                        stats["separate_rows"] += hits["left"] and hits["forward"]
        if (
            stats["source_rows"] != 155000
            or len(removed["triple"]) != 57
            or len(removed["protected"]) != 6
        ):
            raise ValueError("Corpus exclusion differs from prior audits")
        spec = dict(
            stats,
            k12_sha256=K12_HASH,
            pool_sha256=data.hexdigest(),
            encoded_sha256=encoded.hexdigest(),
            compressed_sha256=sha256_file(train),
            removed_zero_based=removed,
            updates=[23951, 23987, 24123],
        )
        (folder / "pool.json").write_text(json.dumps(spec, indent=2) + "\n")
        if OUT.exists():
            if any(sha256_file(p) != sha256_file(OUT / p.name) for p in folder.iterdir()):
                raise ValueError("Existing holdout inputs differ")
        else:
            folder.replace(OUT)
        print(json.dumps(dict(stats)), flush=True)


if __name__ == "__main__":
    build()
