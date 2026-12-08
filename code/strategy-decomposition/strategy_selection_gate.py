"""Score the registered m14 development panel and apply the pre-RL stop rule."""

import fcntl
from collections import Counter
from datetime import UTC, datetime

from textbook_transfer import (
    PUBLIC,
    load,
    preflight,
    read_rows,
    sample,
    score_file,
    sha256_file,
    store,
)

EXP = PUBLIC.parent / "strategy-selection-rl"
RAW = EXP / "artifacts/dev-gate-1"


def run():
    config = load(EXP / "registration.json")
    preflight(config)
    panel = EXP / "eval/dev.jsonl"
    label_file = EXP / "eval/labels.jsonl"
    for path in (panel, label_file):
        if sha256_file(path) != config["files"][path.name]:
            raise ValueError(f"Registered input changed: {path}")
    book = list(read_rows(panel))
    labels = {r["name"]: r["label"] for r in read_rows(label_file) if r["split"] == "dev"}
    if set(labels) != {r["name"] for r in book} or Counter(labels.values()) != {
        "target": 7,
        "alternative": 7,
    }:
        raise ValueError("Development panel mismatch")
    binding = RAW / "inputs.json"
    if binding.exists() and load(binding) != config:
        raise ValueError("Resume inputs changed")
    store(binding, config)
    totals, digests = {}, {}
    for arm in ("full", "m14"):
        print(f"Sampling {arm}", flush=True)
        raw = sample(RAW, arm, panel, config)
        digests[arm] = sha256_file(raw)
        scored = score_file(raw, book, config["k"], ["m14"])["m14"]
        totals[arm] = {}
        for label in ("target", "alternative"):
            cells = [v for r, v in zip(book, scored, strict=True) if labels[r["name"]] == label]
            totals[arm][label] = dict(
                valid=sum(r[0] for r in cells),
                live=sum(r[1] for r in cells),
                covered=sum(r[1] > 0 for r in cells),
                solved=sum(r[0] > 0 for r in cells),
                problems=len(cells),
                attempts=len(cells) * config["k"],
            )
        print(f"Verified {arm}", flush=True)
    f, a, h = totals["full"]["target"], totals["full"]["alternative"], totals["m14"]["target"]
    criteria = dict(
        full_coverage=f["covered"] >= 3,
        full_selectivity=f["live"] > a["live"],
        m14_coverage=h["covered"] >= 2,
        target_deficit=100 * (f["live"] - h["live"]) >= 5 * f["attempts"],
        retained_solving=5 * h["valid"] >= 4 * f["valid"],
    )
    store(
        EXP / "development-gate.json",
        dict(
            counts=totals,
            raw_sha256=digests,
            criteria=criteria,
            proceed_to_rl=all(criteria.values()),
            finished=datetime.now(UTC).isoformat(),
        ),
    )
    print(criteria, flush=True)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    with (RAW / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
