"""Regression checks for the paired builds and the strategy-use endpoint."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build import audit, build  # noqa: E402
from factor import STRUCTURAL, expand, factor, nd  # noqa: E402
from generators import GENERATORS, generate, strategies  # noqa: E402
from proof_methods import ENCODE, METHODS, decompose  # noqa: E402


def test_every_holdout_keeps_common_inputs_and_removes_nested_exposure():
    baseline, _ = build("forward_chain", 2, 42, set())
    for held in GENERATORS:
        pools, _ = build(held, 2, 42, set())
        for split in ("full", "rl", "eval"):
            assert pools[split] == baseline[split]
        assert len(pools["drop"]) == len(pools["full"])
        assert any(held in r["strategies"] for r in pools["full"])
        for row in pools["drop"]:
            assert held not in strategies(row["proof"], used_only=False)
        seen = set()
        for split in ("rl", "eval", "drop"):
            for row in pools[split]:
                keys = audit.keys(row["prompt"])
                assert keys.isdisjoint(seen)
                seen.update(keys)
        if held == "contraposition":
            assert all(r["generator"] != "classical_reductio" for r in pools["drop"])


def test_unused_chain_counts_only_for_exposure():
    chain = (
        "N1 P : PR ; N2 ( P > Q ) : PR ; N3 ( Q > R ) : PR ; "
        "N4 Q : IMPE N2 N1 ; N5 Q : R N4 ; N6 R : IMPE N3 N5 ;"
    )
    assert "forward_chain" in strategies(chain + " QED", used_only=True)
    padded = chain + " N7 P : R N1 ; QED"
    assert "forward_chain" in strategies(padded, used_only=False)
    assert "forward_chain" not in strategies(padded, used_only=True)


def test_unique_two_layer_partition_and_shared_results():
    # N4 feeds N5 and N6, so neither consumer can own it. N5 and N6 are
    # private to N7. N7 is unused but still has its own block.
    proof = (
        "N1 P : PR ; N2 ( P > Q ) : PR ; N3 ( Q > R ) : PR ; N4 Q : IMPE N2 N1 ; "
        "N5 R : IMPE N3 N4 ; N6 ( Q v S ) : ORI1 N4 ; N7 ( R & ( Q v S ) ) : ANDI N5 N6 ; "
        "N8 ( P & P ) : ANDI N1 N1 ; QED"
    )
    lines = nd.parse_proof(proof.split())
    blocks = factor(lines)
    assert [b.generator.label() for b in blocks[3:]] == [
        "IMPE(_,_)",
        "ANDI(IMPE,ORI1)",
        "ANDI(_,_)",
    ]
    assert expand(blocks) == lines

    # Two uses by the SAME consumer also preserve sharing.
    repeated = (
        "N1 P : PR ; N2 ( P v Q ) : ORI1 N1 ; N3 ( ( P v Q ) & ( P v Q ) ) : ANDI N2 N2 ; QED"
    )
    lines = nd.parse_proof(repeated.split())
    assert [b.generator.label() for b in factor(lines)] == ["PR()", "ORI1(_)", "ANDI(_,_)"]
    assert expand(factor(lines)) == lines


def test_partition_from_conclusions_preserves_boxes_and_argument_roles():
    expected = {
        "forward_chain": "IMPE(_,IMPE)",
        "curried_application": "IMPE(IMPE,_)",
        "map_cases": "ORE(_,_,IMPE,_,IMPE)",
        "classical_reductio": "DN(NEGI)",
    }
    for name, label in expected.items():
        proof = generate(name, random.Random(0))["proof"]
        lines = nd.parse_proof(proof.split())
        blocks = factor(lines)
        assert blocks[-1].generator.label() == label
        assert expand(blocks) == lines


def test_recursive_methods_cover_the_language_and_a_fact_only_goal():
    assert set(ENCODE).isdisjoint(STRUCTURAL)
    assert set(ENCODE) | STRUCTURAL == nd.RULES
    assert len(ENCODE) == sum(len(variants) for variants in METHODS.values())

    proof = "N1 P : PR ; N2 P : R N1 ; QED"
    lines = nd.parse_proof(proof.split())
    plan = decompose(lines)
    assert not plan.regions and not plan.live
    assert plan.proof_strategy == "given"
    assert plan.goal == 1
    assert plan.expand() == lines


def test_recursive_strategies_survive_sharing_reiteration_and_unused_lines():
    proof = (
        "N1 P : PR ; N2 ( P > Q ) : PR ; N3 ( Q > R ) : PR ; "
        "N4 Q : IMPE N2 N1 ; N5 Q : R N4 ; N6 R : IMPE N3 N5 ; N7 Q : R N4 ; QED"
    )
    lines = nd.parse_proof(proof.split())
    whole = decompose(lines)
    assert whole.goal == 4 and whole.live == {4}
    assert whole.proof_strategy == "apply"
    assert whole.regions.keys() == {4, 6}
    assert whole.matches[6] == {"forward chain"}  # Written exposure only.
    assert whole.expand() == lines
    chain = decompose(lines[:-1])
    assert chain.goal == 6 and chain.live == {4, 6}
    assert chain.proof_strategy == "apply to apply"
    assert chain.regions.keys() == {6}  # Single use, through a reiteration.
    assert chain.expand() == lines[:-1]


def test_recursive_methods_detect_both_case_branches_and_cross_family_inputs():
    for name, family, tag in [
        ("map_cases", "cases", "apply in both cases"),
        ("pair_argument", "apply", "build pair then apply"),
        ("classical_reductio", "contradiction", "classical reductio"),
    ]:
        proof = generate(name, random.Random(0))["proof"]
        lines = nd.parse_proof(proof.split())
        plan = decompose(lines)
        assert plan.regions[plan.goal][0] == family
        assert tag in plan.matches[plan.goal]
        assert plan.expand() == lines


def test_apply_composition_has_one_type_across_both_slots_and_reiterations():
    proof = (
        "N1 ( P > ( Q > R ) ) : PR ; N2 P : PR ; N3 ( P > Q ) : PR ; "
        "N4 ( Q > R ) : IMPE N1 N2 ; N5 Q : IMPE N3 N2 ; N6 Q : R N5 ; "
        "N7 R : IMPE N4 N6 ; N8 Q : R N5 ; QED"
    )
    lines = nd.parse_proof(proof.split())
    plan = decompose(lines)
    pair = ("apply", "apply")
    assert plan.compositions == {4: [], 5: [], 7: [pair, pair]}
    assert plan.matches[7] == {"curried application", "forward chain"}
    assert plan.application_roles(used_only=False) == {"forward chain", "curried application"}
    assert plan.application_roles(used_only=True) == set()
    assert plan.composition_types(used_only=False) == {pair}
    assert plan.composition_types(used_only=True) == set()
    assert decompose(lines[:-1]).application_roles(used_only=True) == {
        "forward chain",
        "curried application",
    }
    assert all(pair not in plan.compositions[i] for i in plan.live)
    assert plan.proof_strategy == "apply"
    assert decompose(lines[:-1]).proof_strategy == "apply to apply"
    assert plan.expand() == lines


def test_internal_chain_counts_alongside_construction_and_through_final_reiteration():
    base = (
        "N1 P : PR ; N2 ( P > Q ) : PR ; N3 ( Q > R ) : PR ; "
        "N4 Q : IMPE N2 N1 ; N5 R : IMPE N3 N4 ; "
    )
    for ending, label in [
        ("N6 R : R N5 ; QED", "apply to apply"),
        ("N6 ( R & R ) : ANDI N5 N5 ; QED", "construct"),
    ]:
        plan = decompose(nd.parse_proof((base + ending).split()))
        assert ("apply", "apply") in plan.compositions[5]
        assert plan.proof_strategy == label
        expected = {("apply", "apply")}
        if label == "construct":
            expected.add(("apply", "construct"))
        assert plan.composition_types(used_only=True) == expected
        assert plan.application_roles(used_only=True) == {"forward chain"}


CHAIN_PROMPT = "THM P , ( P > Q ) , ( Q > R ) SEQ R PRF"
CHAIN_BODY = (
    "N1 P : PR ; N2 ( P > Q ) : PR ; N3 ( Q > R ) : PR ; N4 Q : IMPE N2 N1 ; N5 R : IMPE N3 N4 ;"
)
CHAIN = CHAIN_BODY + " QED"
WRAP = (
    CHAIN_BODY + " N6 | ( ~ R ) : AS ; N7 | F : NEGE N5 N6 ; N8 ( ~ ( ~ R ) ) : NEGI N6 N7 ;"
    " N9 R : DN N8 ; QED"
)
PREFIX = (
    "N1 P : PR ; N2 ( P > Q ) : PR ; N3 ( Q > R ) : PR ; N4 Q : IMPE N2 N1 ;"
    " N5 ( Q v Q ) : ORI1 N4 ;"
)
DETOUR = (
    PREFIX + " N6 | Q : AS ; N7 | R : IMPE N3 N6 ; N8 | Q : AS ; N9 | R : IMPE N3 N8 ;"
    " N10 R : ORE N5 N6 N7 N8 N9 ; QED"
)
HIDDEN = PREFIX + " N6 | Q : AS ; N7 | Q : AS ; N8 Q : ORE N5 N6 N6 N7 N7 ; N9 R : IMPE N3 N8 ; QED"
IDLE_CHAIN = (
    "N1 Q : PR ; N2 ( P > Q ) : PR ; N3 P : PR ; N4 ( Q > R ) : PR ; N5 Q : IMPE N2 N3 ;"
    " N6 R : IMPE N4 N5 ; QED"
)


def test_pinned_environment_replays_certificates_and_scores_the_endpoint():
    import encoder
    from score import score

    assert encoder.verify_manifest() == []
    cases = {
        CHAIN: (True, "argument only", "apply to apply"),
        WRAP: (True, "argument only", "contradiction"),
        DETOUR: (False, "neither", "cases"),
    }
    for proof, (qualifies, role, label) in cases.items():
        actions = encoder.actions_of_certificate(CHAIN_PROMPT, proof)
        result = score(CHAIN_PROMPT, actions, accepted=True)
        assert result["replay"] == "ok"
        assert (result["qualifies"], result["role"], result["exclusive_label"]) == (
            qualifies,
            role,
            label,
        )
        assert result["score"] == int(qualifies)
        ok, body, env = encoder.replay(CHAIN_PROMPT, actions)
        assert ok and nd.inverse(env.text) == body  # both pinned inverses agree
    actions = encoder.actions_of_certificate(CHAIN_PROMPT, CHAIN)
    assert score(CHAIN_PROMPT, actions, accepted=False)["score"] == 0
    unused_prompt = "THM P , ( P > Q ) , ( Q > R ) SEQ Q PRF"
    unused = CHAIN_BODY + " N6 Q : R N4 ; QED"
    result = score(
        unused_prompt, encoder.actions_of_certificate(unused_prompt, unused), accepted=True
    )
    assert result["replay"] == "ok" and not result["qualifies"] and result["written_only_chain"]


def test_normalize_strips_idle_steps_and_separates_the_two_exposures():
    from normalize import exposure, normalize

    def plan_of(proof):
        return decompose(normalize(nd.parse_proof(proof.split()))[0])

    assert exposure(nd.parse_proof(CHAIN.split())) == {
        "written": True,
        "normalised": True,
        "idle": 0,
    }
    assert exposure(nd.parse_proof(WRAP.split())) == {
        "written": True,
        "normalised": True,
        "idle": 1,
    }
    assert plan_of(WRAP).proof_strategy == "apply to apply"
    assert exposure(nd.parse_proof(DETOUR.split())) == {
        "written": False,
        "normalised": False,
        "idle": 0,
    }
    assert exposure(nd.parse_proof(HIDDEN.split())) == {
        "written": False,
        "normalised": True,
        "idle": 1,
    }
    assert exposure(nd.parse_proof(IDLE_CHAIN.split())) == {
        "written": True,
        "normalised": False,
        "idle": 1,
    }
    # The idle re-derivation became a reiteration, so the normalised certificate differs.
    assert plan_of(IDLE_CHAIN).expand() != nd.parse_proof(IDLE_CHAIN.split())


def test_encoded_overlap_counts_local_alias_with_distinct_provenance(tmp_path):
    import json

    from encoded_overlap import audit

    prompt = "THM P , ( P > Q ) , ( S & Q ) , ( Q > R ) SEQ R PRF"
    prefix = "N1 P : PR ; N2 ( P > Q ) : PR ; N3 ( S & Q ) : PR ; N4 ( Q > R ) : PR ; "
    paths = []
    for rule in ["IMPE N2 N1", "ANDE2 N3"]:
        path = tmp_path / rule.split()[0]
        path.write_text(
            json.dumps(
                dict(prompt=prompt, proof=prefix + "N5 Q : " + rule + " ; N6 R : IMPE N4 N5 ; QED")
            )
            + "\n"
        )
        paths.append(path)
    counts = audit(paths[0], [paths[1]])
    assert counts["exposed_control_rows"] == 1
    assert (
        counts["pools"][str(paths[1])]["by_role"]["forward chain"]["matched_target_occurrences"]
        == 1
    )


def test_panel_multiplicities_failures_and_paired_crossing(tmp_path):
    import json

    import encoder
    import pytest
    from panel_report import compare, readout
    from run_chain import gate
    from score import validate_rollouts

    panel = tmp_path / "panel.jsonl"
    panel.write_text(
        "\n".join(
            json.dumps(dict(name=n, prompt=CHAIN_PROMPT, stratum=s))
            for n, s in [("a", "argument only"), ("b", "function only")]
        )
    )
    examples = []
    for proof in [CHAIN, DETOUR]:
        actions = encoder.actions_of_certificate(CHAIN_PROMPT, proof)
        ok, body, env = encoder.replay(CHAIN_PROMPT, actions, assign=True)
        assert ok
        examples.append(
            dict(
                set="panel",
                end="done",
                text=" ".join(env.text),
                nd=body,
                base=0,
                steps=[{"act": a} for a in actions],
            )
        )
    reports = []
    for arm, r, positives in [
        ("full", 0, 31),
        ("holdout", 0, 1),
        ("full", 1, 32),
        ("holdout", 1, 26),
    ]:
        roll = tmp_path / f"panel_{arm}_s0_r{r}.jsonl"
        rows = [dict(examples[int(i >= positives)], name="a", k=i) for i in range(32)]
        rows.extend(dict(set="panel", name="b", k=i, end="step_cap", steps=[]) for i in range(32))
        roll.write_text("\n".join(map(json.dumps, rows)))
        sidecar = Path(str(roll) + ".lean.json")
        lean = dict(
            n_attempts=64,
            n_finished=32,
            lean="fixture",
            verdicts={str(i): "accepted" for i in range(32)},
        )
        sidecar.write_text(json.dumps(lean))
        result = readout(panel, roll)
        assert result["rates"]["argument only"]["strategy_rate"] == positives / 32
        assert result["rates"]["pooled"]["solve_rate"] == 0.5
        assert result["rates"]["pooled"]["roles"]["failed"] == 32
        assert validate_rollouts(roll, [panel])[roll.name]["accepted, qualifies"] == positives
        summary = roll.with_suffix(".summary.json")
        result.update(arm=arm, round=r, seed=0, training_rollouts=r * 143840)
        summary.write_text(json.dumps(result))
        reports.append(summary)
    out = compare(reports, 10, 0)
    assert out["first_crossing"] == 1 and out["training_rollouts_at_crossing"] == 143840
    assert out["bootstrap_first_crossing_counts"] == {"1": 10}
    assert gate(0.5, 0.4) == "already at threshold" and gate(0.5, 0.1) == "continue"
    assert gate(0.5, 0) == "zero holdout rate"
    del lean["verdicts"]["0"]
    sidecar.write_text(json.dumps(lean))
    with pytest.raises(ValueError, match="Lean verdict"):
        readout(panel, roll)


def test_runner_resumes_after_interrupted_readout_and_matches_skipped_updates(
    tmp_path, monkeypatch
):
    """Exercise all phase transitions with in-memory trainer/sampler substitutes."""
    import json
    from types import SimpleNamespace

    import pytest
    import run_chain as runner

    args = SimpleNamespace(
        fork=tmp_path,
        inputs=tmp_path,
        out=tmp_path / "out",
        seed=0,
        replay_only=True,
        hourly_rate=0.59,
    )
    args.out.mkdir()
    control_dir = tmp_path / "control"
    control_dir.mkdir()
    (control_dir / "stage1.pt").write_text("stage1")
    control = dict(stage1=control_dir / "stage1.pt", steps=23951, sha256={}, rounds={})
    for r in range(1, 9):
        (control_dir / f"r{r}.pt").write_text(f"round {r}")
        control["rounds"][r] = dict(
            path=control_dir / f"r{r}.pt",
            trained=True,
            updates=600,
            training_rollouts=143840 * r,
            mix_rl_records=1,
            secs=1.0,
        )
    monkeypatch.setattr(runner, "control_arm", lambda inputs, seed: control)
    monkeypatch.setattr(runner, "verify_inputs", lambda path, seed: {})
    monkeypatch.setattr(runner, "unpack", lambda path, cache: path)
    monkeypatch.setattr(runner, "sync_results", lambda out: None)
    monkeypatch.setattr(runner.os, "environ", runner.os.environ.copy())
    calls = []
    interrupted = []

    def fake_run(cmd, **kwargs):
        def arg(flag):
            return cmd[cmd.index(flag) + 1]

        calls.append(cmd)
        if cmd[2] == "train":
            ck = Path(arg("--out"))
            ck.touch()
            runner.write_json(str(ck) + ".exposure.json", {"updates": 600})
        elif cmd[2] == "ladder":
            r = int(arg("--start_round"))
            name = arg("--name")
            work = Path(arg("--outdir")) / name
            work.mkdir(parents=True, exist_ok=True)
            trained = r > 1
            runner.write_json(work / f"round_{r}.json", {"mix_rl_records": int(trained)})
            runner.write_json(
                work / f"alloc_{r}.json", {"tried": {"t": 32 * r}, "accepted": {"t": r}}
            )
            (work / f"found_{r}.jsonl").touch()
            runner.write_json(work / f"rng_{r}.json", [r])
            if trained:
                ck = Path(arg("--ckptdir")) / f"{name}_r{r}.pt"
                ck.touch()
                runner.write_json(str(ck) + ".exposure.json", {"updates": 600})
        elif cmd[2] == "sample":
            assert Path(arg("--ckpt")).is_file()
            if arg("--out").endswith("full_s0_r2.jsonl") and not interrupted:
                interrupted.append(True)
                raise RuntimeError("interrupted readout")
        elif cmd[2] == "score":
            arm, r = arg("--arm"), int(arg("--round"))
            rate = 0.8 if arm == "full" or r >= 2 else 0.1
            json.dump(
                dict(
                    arm=arm,
                    round=r,
                    seed=0,
                    k=32,
                    checkpoint_sha256=runner.digest(Path(arg("--checkpoint"))),
                    panel_sha256="panel",
                    training_rollouts=int(arg("--training-rollouts")),
                    rates={"pooled": {"strategy_rate": rate}},
                    problems={
                        s: {"stratum": s, "strategy_rate": rate}
                        for s in ("argument only", "function only")
                    },
                ),
                kwargs["stdout"],
            )

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.workflow(args)
    assert runner.workflow(args) == "continue"
    assert sum(cmd[2] == "ladder" for cmd in calls) == 8  # holdout only; the control is read
    assert sum(cmd[2] == "train" for cmd in calls) == 1 + 7
    stage1 = [cmd for cmd in calls if cmd[2] == "train" and "--recipe" in cmd]
    assert len(stage1) == 1 and "--budget_secs" not in stage1[0]
    assert stage1[0][stage1[0].index("--best_steps") + 1] == "23951"
    assert all(
        "--k" in cmd and cmd[cmd.index("--k") + 1] == "128"
        for cmd in calls
        if cmd[2] in ("sample", "score")
    )
    metrics = [json.loads(line) for line in (args.out / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 26
    assert all(m["updates"] == 600 for m in metrics if m["round"] == 1 and m["arm"] != "full")
    full = {m["round"]: m for m in metrics if m["arm"] == "full"}
    assert full[0]["updates"] == 23951 and full[1]["updates"] == 23951 + 600
    assert full[8]["training_attempts"] == 143840 * 8 and full[8]["accepted_cumulative"] is None
    assert (
        json.loads((args.out / "recovery.json").read_text())["training_rollouts_at_crossing"] == 64
    )
    n = len(calls)
    runner.workflow(args)
    assert len(calls) == n


def test_round_adapter_freezes_supplied_order_and_restores_discovery_rng(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import train_driver

    replay = [{"proof": str(i)} for i in range(20)]
    path = tmp_path / "replay.jsonl"
    path.write_text("\n".join(map(json.dumps, replay)))
    stock = random.Random(7919)
    fake = SimpleNamespace()

    def run():
        rng = fake.random.Random(7919)
        shuffled = list(range(12))
        ref = shuffled.copy()
        stock.shuffle(ref)
        rng.shuffle(shuffled)
        assert shuffled == ref
        stock.sample(replay, len(replay))
        assert rng.sample(replay, len(replay)) == replay
        assert rng.getstate() == stock.getstate()

    fake.main = run
    monkeypatch.setitem(sys.modules, "state_ladder_ei", fake)
    for r in (1, 2):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "script",
                "--seed",
                "1",
                "--start_round",
                str(r),
                "--name",
                "run",
                "--outdir",
                str(tmp_path),
                "--train",
                str(path),
                "--retain",
                "20",
            ],
        )
        train_driver.ladder()


def test_stage1_accounting_uses_consumed_pair_indices(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import numpy as np
    import train_driver
    from encoded_overlap import action_line_ids
    from encoder import load

    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"prompt": CHAIN_PROMPT, "proof": CHAIN}) + "\n")
    ids = action_line_ids(load(), CHAIN)
    output = tmp_path / "ckpt"
    ck = SimpleNamespace(count=lambda **kwargs: None)
    best = SimpleNamespace(
        token_batches=lambda: (
            SimpleNamespace(numpy=lambda: np.arange(len(ids))),
            [(0, 1, 0, 0), (1, len(ids), 0, 0)],
        )
    )
    trainer = SimpleNamespace(
        torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
        batch=lambda *args: None,
        load=lambda *args: ([], 0),
    )

    def train():
        order, cuts = best.token_batches()
        cuts.clear()  # One full epoch.
        order, cuts = best.token_batches()
        cuts.pop()  # Second epoch excludes only the first premise.
        ck.count(train_steps=3, train_tokens=10)

    trainer.main = train
    for key, module in [("state_train", trainer), ("record", ck), ("state_train_best", best)]:
        monkeypatch.setitem(sys.modules, key, module)
    monkeypatch.setattr(sys, "argv", ["script", "--data", str(data), "--out", str(output)])
    train_driver.train()
    counts = json.loads(Path(str(output) + ".exposure.json").read_text())
    assert counts["presented_actions"]["PR"] == 5
    assert counts["chain_consumer_presentations"] == 2
    assert counts["updates"] == 3
