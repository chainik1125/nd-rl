"""Registered exclusions and hash-checked model-specific panels for base-screen-1."""

import json
from pathlib import Path

from build_chain_recovery import read_rows, sha256_file
from build_omitted_k12 import ROSTER, TASKS

EXPERIMENT = ROSTER.parent
EVAL = EXPERIMENT / "artifacts/eval-v1"
TRAINING = EXPERIMENT / "artifacts/training-v2"
K12 = Path(__file__).resolve().parents[2] / "data/pretrain_data/dan/train_k12.jsonl.gz"
DETECTORS = ("block", "specific", "family")
# Registered retained counts before the shared textbook-overlap exclusion.
RETAINED = {
    "m01": 147_452,
    "m02": 138_297,
    "m03": 123_375,
    "m04": 153_952,
    "m05": 152_638,
    "m06": 132_553,
    "m07": 153_839,
    "m08": 152_554,
    "m09": 149_600,
    "m12": 154_421,
    "m13": 153_733,
    "m14": 147_240,
    "m15": 135_475,
    "m16": 146_673,
    "m17": 143_185,
    "m18": 132_392,
    "m21": 154_745,
    "m22": 153_470,
    "m23": 152_446,
    "m24": 142_913,
    "m25": 154_511,
    "m26": 154_037,
    "m27": 152_817,
}
QUOTAS = {
    "omitted_k12": (100, 32),
    "discovery": (64, 32),
    "retained": (64, 32),
    "confirmation": (256, 64),
}


def definition(model):
    if model not in RETAINED:
        raise ValueError(f"Unknown holdout {model}")
    task, level = divmod(int(model[1:]) - 1, 3)
    return task, DETECTORS[level]


def load_registry():
    synthetic = json.loads((EXPERIMENT / "synthetic-manifest.json").read_text())["models"]
    omitted = json.loads(ROSTER.read_text())["models"]
    if set(synthetic) != set(RETAINED) or set(omitted) != set(RETAINED):
        raise ValueError("Evaluation and training rosters differ")
    registry = {}
    for model in RETAINED:
        task, exclusion = definition(model)
        block, consumer, slots, family = TASKS[task]
        registry[model] = dict(
            exclusion=exclusion,
            strategy_only_retained=RETAINED[model],
            block=block,
            specific=dict(consumer=consumer, slots=slots),
            family=family,
            splits={
                split: {key: info[key] for key in ("prompts_sha256", "references_sha256")}
                for split, info in {**synthetic[model], "omitted_k12": omitted[model]}.items()
            },
        )
    return registry


def panel(model, split, directory=EVAL):
    hashes = load_registry()[model]["splits"][split]
    folder = directory / model
    paths = [folder / f"{split}{suffix}.jsonl" for suffix in ("", ".refs")]
    if [sha256_file(p) for p in paths] != [hashes["prompts_sha256"], hashes["references_sha256"]]:
        raise ValueError(f"{model}/{split}: dataset hash mismatch")
    rows = {}
    for row, ref in zip(*(read_rows(p) for p in paths), strict=True):
        name = row["name"]
        if set(row) != {"name", "prompt"} or ref["name"] != name or name in rows:
            raise ValueError(f"{model}/{split}: inconsistent prompt/reference IDs")
        rows[name] = (row["prompt"], ref)
    if len(rows) != QUOTAS[split][0]:
        raise ValueError(f"{model}/{split}: incomplete dataset")
    return rows, hashes


def update_pairs(digest, pairs):
    """Bind ordered records and the trainer's actual pre-shift state/action byte sequences."""
    digest.update(len(pairs).to_bytes(4, "big"))
    for state, action in pairs:
        for part in (state, action):
            digest.update(len(part).to_bytes(4, "big"))
            digest.update(part)
