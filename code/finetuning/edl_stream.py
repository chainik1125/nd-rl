"""Build the EDL mock streams from Dan's ladder artefacts (finetuning / edl_mock).

    cd code && uv run python finetuning/edl_stream.py --found_dir <dir with found_1_s0 found_8_s1 found_1_s1> \
        --out ../experiments/finetuning/edl_mock/data

Stream "new": rl_targets theorems the base of --base_seed (default 0) did not solve in round 1 (32 samples,
not in found_1_s<b>) and the --donor_seed ladder (default 1) solved by round 8 (found_8_s<d>); one proof per
theorem, the first in the donor's file, so no base-seed checkpoint ever trained on the exact string. Stream "ctrl": theorems the seed-0 base did solve
in round 1, proofs from seed 1's round-1 file. Every proof is judged by Lean 4 through the pinned lean_tools
(--judge lean, the CLAUDE.md rule since 2026-10-13; --judge nd = the pinned nd_verify, the rule the s0–s2 streams were
built under on 2026-10-10/12 and re-judged by lean_judge_streams.py), the other checker recorded as a second
opinion, and every prompt is audited by curry-aware renaming class against the sealed
72, the test prompt files and validation_36; matches are dropped and counted only. Then a seeded shuffle,
128 train + 128 held-out per stream. Writes stream_<name>_{train,held}.jsonl and manifest.json (md5s, counts).
"""
import argparse, collections, hashlib, json, os, random, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../textbook_problem"), os.path.join(HERE, "../ws3")]
import ndpath  # noqa: E402,F401
from strict_verify import safe_verify  # noqa: E402
from release_1002 import BR  # noqa: E402
import lean  # noqa: E402  (Lean 4 through Dan's pinned lean_seq + lean_check)

WS3 = os.path.join(HERE, "../ws3")
SEALED = [os.path.join(WS3, "textbook72", f) for f in ("textbook_dev.jsonl", "textbook_train.jsonl")]
TESTS = [os.path.join(WS3, "fork_pin/data", f) for f in
         ("test_short_prompts.jsonl", "test_long_prompts.jsonl", "validation_36.jsonl")]


def rows(fn):
    with open(fn) as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def md5(fn):
    h = hashlib.md5()
    with open(fn, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--found_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=128, help="(legacy) per-split size for the two-way train/held split")
    ap.add_argument("--splits", default=None, help="named splits, e.g. train:256,val:128,test:128 (default train:N,held:N)")
    ap.add_argument("--streams", default="new,ctrl", help="which streams to build")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base_seed", type=int, default=0, help="ladder seed whose base defines solved / never solved")
    ap.add_argument("--donor_seed", type=int, default=1, help="ladder seed whose found files supply the proofs")
    ap.add_argument("--judge", choices=("lean", "nd"), default="lean", help="which checker decides; the other is recorded")
    a = ap.parse_args()
    if a.judge == "lean":
        assert not lean.verify_manifest(), "lean_tools differs from its MANIFEST.json"
    assert a.base_seed != a.donor_seed
    os.makedirs(a.out, exist_ok=True)
    F1B, F8D, F1D = f"found_1_s{a.base_seed}", f"found_8_s{a.donor_seed}", f"found_1_s{a.donor_seed}"
    base_r1 = {r["name"] for r in rows(f"{a.found_dir}/{F1B}.jsonl")}
    first = {}
    for r in rows(f"{a.found_dir}/{F8D}.jsonl"):
        first.setdefault(r["name"], r)
    ctrl_first = {}
    for r in rows(f"{a.found_dir}/{F1D}.jsonl"):
        ctrl_first.setdefault(r["name"], r)
    pools = {"new": [first[k] for k in sorted(first) if k not in base_r1],
             "ctrl": [ctrl_first[k] for k in sorted(ctrl_first) if k in base_r1]}
    bad_keys = set()
    for fn in SEALED + TESTS:
        if not os.path.exists(fn):
            print("MISSING eval set for the audit:", fn); sys.exit(2)
        for r in rows(fn):
            bad_keys |= BR.keys(r["prompt"])
    lean_ver = subprocess.run([lean.lean_check.find_lean(), "--version"], capture_output=True, text=True).stdout.strip() if a.judge == "lean" else None
    man = {"seed": a.seed, "n_per_split": a.n, "base_seed": a.base_seed, "donor_seed": a.donor_seed, "judge": a.judge,
           "lean_version": lean_ver, "lean_tools_manifest_ok": a.judge != "lean" or not lean.verify_manifest(),
           "inputs": {k: md5(f"{a.found_dir}/{k}.jsonl") for k in (F1B, F8D, F1D)}, "streams": {}}
    splits = [(x.split(":")[0], int(x.split(":")[1])) for x in a.splits.split(",")] if a.splits else [("train", a.n), ("held", a.n)]
    total = sum(n for _, n in splits)
    man["splits"] = dict(splits)
    rng = random.Random(a.seed)
    for name, pool in pools.items():
        if name not in a.streams.split(","):
            continue
        rng.shuffle(pool)
        kept, nrej, ndis, src = [], 0, 0, collections.Counter()
        cand = [r for r in pool if not (BR.keys(r["prompt"]) & bad_keys)]
        nleak = len(pool) - len(cand)
        cand = cand[:int(1.5 * total) + 64]  # judge a bounded prefix of the shuffled, leak-free pool (Lean is the slow step)
        nd_ok = [safe_verify(r["prompt"], r["proof"])[0] for r in cand]
        lean_ok = lean.check([(r["prompt"], r["proof"]) for r in cand])
        for r, v_nd, v_lean in zip(cand, nd_ok, lean_ok):
            if len(kept) >= total:
                break
            if v_nd != v_lean:
                ndis += 1
            if not (v_lean if a.judge == "lean" else v_nd):
                nrej += 1; continue
            kept.append({"name": r["name"], "prompt": r["prompt"], "proof": r["proof"],
                         "n_lines": r["proof"].count(" ; ") + 1, "L_true": r.get("L_true"), "source": r.get("source")})
            src[r.get("source")] += 1
        assert len(kept) == total, f"{name}: only {len(kept)} usable proofs"
        files = {}; off = 0; parts = []
        for split, n in splits:
            parts.append((split, kept[off:off + n])); off += n
        for split, sl in parts:
            fn = f"{a.out}/stream_{name}_{split}.jsonl"
            with open(fn, "w") as f:
                for r in sl:
                    f.write(json.dumps(r) + "\n")
            files[split] = {"file": os.path.basename(fn), "md5": md5(fn), "n": len(sl)}
        man["streams"][name] = {"pool": len(pool), "judge_rejected": nrej, "nd_lean_disagree": ndis, "leak_dropped": nleak,
                                "source": dict(src), "files": files}
        print(name, man["streams"][name])
    json.dump(man, open(f"{a.out}/manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
