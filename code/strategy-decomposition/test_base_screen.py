"""Regression tests for sampling, Lean scoring, training exposure and eligibility."""

import copy
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import base_screen_score as score
from base_screen import QUOTAS, update_pairs
from build_base_screen_eval import witnesses
from encoder import actions_of_certificate, replay, state_tokenizer
from factor import nd
from train_driver import check_screen_loader

PROMPT = "THM ( ( P & P ) > Q ) , P , Q SEQ Q PRF"
START = "N1 ( ( P & P ) > Q ) : PR ; N2 P : PR ; N3 Q : PR ; "
PAIR = "N4 ( P & P ) : ANDI N2 N2 ; "
USE = "N5 Q : IMPE N1 N4 ; "


def attempt(proof, k, prompt=PROMPT):
    actions = actions_of_certificate(prompt, proof)
    ok, body, env = replay(prompt, actions, assign=True)
    assert ok
    return dict(
        name="p",
        set="panel",
        k=k,
        base=0,
        steps=[dict(act=a) for a in actions],
        end="done",
        nd=body,
        text=state_tokenizer().text(env.text),
    )


def test_different_witnesses_and_branch_order():
    def hits(proof, task=2):
        return witnesses(nd.parse_proof(proof.split()), task)

    private = hits(START + PAIR + USE + "QED")
    assert all(len(v) == 1 and v[0]["live"] for v in private.values())
    shared = hits(START + PAIR + USE + "N6 Q : IMPE N1 N4 ; QED")
    assert not shared["block"] and [x["live"] for x in shared["specific"]] == [False, True]
    reiterated = hits(START + PAIR + "N5 ( P & P ) : R N4 ; N6 Q : IMPE N1 N5 ; QED")
    assert not reiterated["block"] and reiterated["specific"][0]["cited"] == [4]
    family = hits(
        "N1 P : PR ; N2 ( ( P v Q ) > Q ) : PR ; N3 ( P v Q ) : ORI1 N1 ; N4 Q : IMPE N2 N3 ; QED"
    )
    assert not family["block"] and not family["specific"] and family["family"][0]["live"]
    for a, b in [("P", "Q"), ("Q", "P")]:
        proof = (
            f"N9 ( {a} v {b} ) : PR ; N12 ( {a} > R ) : PR ; N14 ( {b} > R ) : PR ; "
            f"N16 | {a} : AS ; N17 | R : IMPE N12 N16 ; N21 | {b} : AS ; "
            "N25 | R : IMPE N14 N21 ; N31 R : ORE N9 N16 N17 N21 N25 ; QED"
        )
        assert hits(proof, 1)["specific"] == [dict(root=31, cited=[17, 25], live=True)]


def test_shard_replay_lean_and_resume(tmp_path, monkeypatch):
    # A private block, an unused match, and solving by restating the supplied goal.
    recs = [
        attempt(START + PAIR + USE + "QED", 0),
        attempt(START + PAIR + USE + "N6 Q : R N3 ; QED", 1),
        attempt(START + "QED", 2),
    ]
    invalid = copy.deepcopy(recs[2])
    invalid["k"] = 3
    invalid["end"] = "syntax"
    invalid["steps"] = [dict(act=["have"])]
    del invalid["text"], invalid["nd"]
    recs.append(invalid)
    # The state environment admits a PR with the wrong formula; Lean decides its validity.
    bad = attempt(START + "QED", 4)
    for step in bad["steps"]:
        if "h2" in step["act"]:
            step["act"][step["act"].index("P")] = "S"
    ok, bad["nd"], env = replay(PROMPT, [s["act"] for s in bad["steps"]], assign=True)
    assert ok
    bad["text"] = state_tokenizer().text(env.text)
    recs.append(bad)
    monkeypatch.setattr(
        score,
        "panel",
        lambda model, split: ({"p": (PROMPT, {"stratum": "core", "group": "g"})}, {}),
    )
    meta = dict(
        model="m07", arm="holdout", checkpoint_sha256="fixture", splits={s: {} for s in QUOTAS}
    )
    raw = tmp_path / "shard.jsonl"

    def write(rows):
        raw.write_text("".join(json.dumps(r) + "\n" for r in rows))

    dbpath = tmp_path / "readout.sqlite"
    write(recs[:2])
    with closing(sqlite3.connect(dbpath)) as db:
        score.ingest(db, meta, "discovery", 1.0, raw)
    with closing(sqlite3.connect(dbpath)) as db:
        write(recs)
        score.ingest(db, meta, "discovery", 1.0, raw)
        score.ingest(db, meta, "discovery", 1.0, raw)
        counts = score.report(db)["cells"]["discovery/1.0"]["counts"]
        assert [
            counts[k]
            for k in (
                "attempts",
                "accepted",
                "block",
                "block_live",
                "block_written_only",
                "valid_without_named",
                "syntax",
                "rejected",
            )
        ] == [5, 3, 2, 1, 1, 1, 1, 1]
        write([dict(recs[0], k=5), dict(recs[1], k=0)])
        with pytest.raises(ValueError, match="Conflicting retry"):
            score.ingest(db, meta, "discovery", 1.0, raw)
        assert db.execute("select count(*) from attempts").fetchone() == (5,)
        write([recs[0], recs[0]])
        with pytest.raises(ValueError, match="Duplicate ID"):
            score.ingest(db, meta, "discovery", 1.0, raw)


def reports(model="m03"):
    h = dict(model=model, splits={}, arm="holdout", cells={})
    c = dict(model=model, splits={}, arm="full", cells={})
    for split, temp in score.CELLS:
        n, k = QUOTAS[split]
        for r in (c, h):
            hits = (n * k + 19) // 20 if r is c else (16 if split == "confirmation" else 5)
            counts = {d: hits for d in score.DETECTORS}
            r["cells"][f"{split}/{temp:.1f}"] = dict(
                complete=True,
                counts=dict(counts, attempts=n * k),
                hit_prompts={d: (n + 4) // 5 for d in score.DETECTORS},
                strata={
                    s: dict(attempts=1024, accepted=103 if r is c else 83)
                    for s in ("producer", "consumer")
                },
            )
    return h, c


@pytest.mark.parametrize(
    "split,temp,limit",
    [
        ("discovery", 1.0, 5),
        ("retained", 1.0, 5),
        ("confirmation", 0.8, 16),
        ("confirmation", 1.0, 16),
    ],
)
@pytest.mark.parametrize("detector", ["family", "specific"])
def test_boundaries_per_detector_and_temperature(split, temp, limit, detector):
    h, c = reports()
    assert score.decision(h, c)["status"] == "qualifying"
    cell = h["cells"][f"{split}/{temp:.1f}"]
    cell["counts"][detector] = limit + 1
    assert score.decision(h, c)["status"] == "failed"
    cell["complete"] = False
    assert score.decision(h, c)["status"] == ("failed" if split == "confirmation" else "incomplete")
    cell["counts"][detector] = 0
    assert score.decision(h, c)["status"] == "incomplete"


def test_control_and_original_readout_gates():
    for field in ("attempts", "prompts", "control_skill", "retained_skill", "original"):
        h, c = reports()
        if field == "attempts":
            c["cells"]["discovery/1.0"]["counts"]["specific"] = 102
        elif field == "prompts":
            c["cells"]["confirmation/0.8"]["hit_prompts"]["family"] = 51
        elif field == "control_skill":
            c["cells"]["retained/1.0"]["strata"]["consumer"]["accepted"] = 102
        elif field == "retained_skill":
            h["cells"]["retained/1.0"]["strata"]["producer"]["accepted"] = 82
        else:
            h["cells"]["omitted_k12/1.0"]["complete"] = False
        assert score.decision(h, c)["status"] == (
            "incomplete" if field == "original" else "inconclusive"
        )


def test_loader_detects_same_size_substitution():
    pairs = [(b"a", b"bc"), (b"ab", b"c")]
    inner = hashlib.sha256()
    update_pairs(inner, pairs)
    spec = dict(rows=1, pairs=2, encoded_sha256=hashlib.sha256(inner.digest()).hexdigest())
    check_screen_loader([pairs], 0, spec)
    with pytest.raises(ValueError):
        check_screen_loader([pairs[::-1]], 0, spec)


def test_complete_matched_core():
    items = []
    for model in ("m01", "m02", "m03"):
        for report in reports(model):
            report["cells"]["discovery/1.0"]["problems"] = {
                k: dict(
                    group=k,
                    stratum="core",
                    counts=dict(specific=int(report["arm"] == "full"), attempts=2),
                )
                for k in ("g0", "g1")
            }
            items.append(report)
    out = score.compare_core(items, "discovery", 1.0)
    assert out["control_adjusted"]["m01"]["mean"] == -0.5
    assert out["differences"]["m03 minus m01"]["ci95"] == [0.0, 0.0]
