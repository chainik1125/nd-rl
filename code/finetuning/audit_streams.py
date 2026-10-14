"""Renaming-class leak audit of stream files against every evaluation set (finetuning).

    cd code && uv run python finetuning/audit_streams.py --dirs ../experiments/finetuning/<exp>/data/s0 ... --out <json>

Sets: the sealed 72, the fork's test prompt files and validation_36 (edl_stream.py drops matches with these at build),
plus the textbook test split (candidate_v1 + deferred, hand-proved 14, batch 3, derived rows) and Dan's heldout and transfer
sets. Compares curry-aware renaming classes (release_1002.BR.keys), never strings. Reports counts per file and set.
"""
import argparse, collections, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../textbook_problem"), os.path.join(HERE, "../ws3")]
import ndpath  # noqa: E402,F401
from release_1002 import BR  # noqa: E402
WS3 = os.path.join(HERE, "../ws3"); DATA = os.path.join(HERE, "../../data/textbook_problem")
FD = os.environ.get("DAN_FORK", os.path.expanduser("~/.cache/nd-rl/fork_dan")) + "/data"
SETS = {"sealed72": [f"{WS3}/textbook72/textbook_dev.jsonl", f"{WS3}/textbook72/textbook_train.jsonl"],
        "fork_tests": [f"{WS3}/fork_pin/data/{f}" for f in ("test_short_prompts.jsonl", "test_long_prompts.jsonl", "validation_36.jsonl")],
        "candidate_v1": [f"{DATA}/candidate_v1/problems.jsonl", f"{DATA}/candidate_v1/deferred_no_proof.jsonl"],
        "hand_proved_14": [f"{DATA}/candidates_v3/hand_proofs.jsonl"], "batch3": [f"{DATA}/candidates_v3/batch3_proved.jsonl"],
        "derived": sorted(glob.glob(f"{DATA}/candidates_derived/*.jsonl")),
        "dan_heldout": [f"{FD}/heldout.jsonl"], "dan_transfer": [f"{FD}/transfer.jsonl"]}


def rows(fn):
    for l in open(fn):
        if l.strip():
            yield json.loads(l)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dirs", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="name=path.jsonl: further prompt files to audit against")
    a = ap.parse_args()
    for spec in a.extra:
        name, path = spec.split("=", 1)
        SETS[name] = [path]
    keys, counts, missing = {}, {}, []
    for name, fns in SETS.items():
        ks, n = set(), 0
        for fn in fns:
            if not os.path.exists(fn):
                missing.append(fn); continue
            for r in rows(fn):
                p = r.get("prompt") or r.get("theorem") or r.get("sequent")
                if p:
                    n += 1; ks |= BR.keys(p)
        keys[name], counts[name] = ks, n
    out = {"sets_n": counts, "missing_files": missing, "hits": {}}
    for d in a.dirs:
        for fn in sorted(glob.glob(f"{d}/stream_*.jsonl")):
            hits = collections.Counter()
            for r in rows(fn):
                kr = BR.keys(r["prompt"])
                for name, ks in keys.items():
                    if kr & ks:
                        hits[name] += 1
            out["hits"][f"{os.path.basename(os.path.dirname(fn))}/{os.path.basename(fn)}"] = dict(hits)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
