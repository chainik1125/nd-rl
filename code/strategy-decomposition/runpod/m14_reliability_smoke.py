"""Exercise the extracted launch bundle on three disposable CPU fixtures."""

import json
from itertools import islice
from pathlib import Path

from m14_reliability import read, read_rows, run, sha256_file, train_pair, verified, write_rows


def main():
    inputs = Path("inputs").resolve()
    cfg = read(inputs / "registration.json")
    cfg.update(rounds=1, k=2, records=8, steps=4, groups={"fixture": 3})
    rows = [
        dict(name="a", prompt="THM P , ( P > Q ) , R SEQ ( Q & R ) PRF"),
        dict(name="b", prompt="THM P , Q SEQ ( P & Q ) PRF"),
        dict(name="c", prompt="THM P SEQ P PRF"),
    ]
    for filename in ("rollout", "dev", "test"):
        write_rows(inputs / f"{filename}.jsonl", rows)
    cfg["inputs"]["rollout.jsonl"] = sha256_file(inputs / "rollout.jsonl")
    cfg["eval"].update({n: sha256_file(inputs / n) for n in ("dev.jsonl", "test.jsonl")})
    labels = [
        dict(name=r["name"], split="test", label=lab, pair=None if lab == "optional" else "one")
        for r, lab in zip(rows, ("target", "alternative", "optional"), strict=True)
    ]
    write_rows(inputs / "groups.jsonl", labels)
    replay = inputs / "replay.jsonl"
    write_rows(replay, list(islice(read_rows(replay), 250)))
    cfg["inputs"]["replay.jsonl"] = sha256_file(replay)
    out = Path("trial").resolve()
    run(inputs, out, cfg, lambda: None, "cpu")
    assert verified(out, "outputs.json")
    before = sha256_file(out / "outputs.json")
    run(inputs, out, cfg, lambda: None, "cpu")
    assert sha256_file(out / "outputs.json") == before
    metrics = read(out / "r1/updates.json")
    assert (
        metrics["expert"]["updates"] == 4
        and metrics["expert"]["tokens"] == metrics["replay"]["tokens"]
    )
    assert metrics["expert"]["live_presentations"] > 0
    base = inputs / "m14.pt"
    shared = dict.fromkeys(("expert", "replay"), base)
    skip = out / "skip"
    skip.mkdir()
    skipped = train_pair(skip, shared, replay, out / "r1/generated.jsonl", cfg, 1, 0, "cpu")
    assert all(
        row["updates"] == 0 and sha256_file(skip / f"{arm}.pt") == sha256_file(base)
        for arm, row in skipped.items()
    )
    print(json.dumps(dict(paired_update=metrics, resume_verified=True, empty_round_verified=True)))


if __name__ == "__main__":
    main()
