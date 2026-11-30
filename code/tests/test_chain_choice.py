"""Regression tests for goal swaps, first-use attribution and evaluation pod ownership."""

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

STRATEGY = Path(__file__).resolve().parents[1] / "strategy-decomposition"
sys.path[:0] = [str(STRATEGY), str(STRATEGY / "runpod")]
import chain_choice as choice  # noqa: E402
import chain_choice_launch as launch  # noqa: E402
from chain_choice_panel import group, unordered_key  # noqa: E402
from encoder import actions_of_certificate  # noqa: E402


def fixture():
    # A separate seed, solely for checking the scoring path.
    rng = random.Random(7)
    while True:
        block = group(rng, 0)
        if block:
            return block


def record(row, proof):
    acts = actions_of_certificate(row["prompt"], proof)
    return dict(base=0, steps=[dict(act=action, ok=True) for action in acts])


def test_swaps_have_one_route_and_balanced_controls():
    block = fixture()
    correct = []
    for row in block:
        prefix, goal = row["prompt"].split(" SEQ ")
        correct.append(row["useful"])
        assert choice.first_choice(row, record(row, row["proof"])) == "useful"
        assert choice.path_labels(row, row["proof"]) == (True, True)
        other_goal = next(
            r for r in block if r["wiring"] == row["wiring"] and r["target"] != row["target"]
        )
        assert other_goal["prompt"].split(" SEQ ")[0] == prefix
        assert other_goal["prompt"].split(" SEQ ")[1] != goal
        assert choice.first_choice(other_goal, record(row, row["proof"])) == "opposite"
    assert correct == [0, 1, 1, 0]
    assert sum(i == 0 for i in correct) / len(correct) == 0.5


def test_detour_reiteration_malformed_and_alternative():
    row = fixture()[0]
    fn, arg, _ = row["branches"][1]
    pre, tail = row["proof"].split(" N6 ", 1)
    # Take the wrong branch, then recover with an independent useful intermediate.
    proof = (
        pre
        + f" N6 {row['mids'][1]} : IMPE N{fn} N{arg} ; N7 "
        + tail.replace("N7 ", "N8 ").replace(" N6 ;", " N7 ;")
    )
    assert choice.first_choice(row, record(row, proof)) == "opposite"
    assert choice.path_labels(row, proof) == (True, False)
    # Reference copies before the first inference are transparent.
    fn, arg, exit_fn = row["branches"][0]
    premises, goal = choice.nd.parse_prompt(row["prompt"])
    given = choice.nd.nd_formula_text(premises[arg - 1])
    goal = choice.nd.nd_formula_text(goal)
    copied = (
        f"{pre} N6 {given} : R N{arg} ; N7 {row['mids'][0]} : IMPE N{fn} N6 ; "
        f"N8 {goal} : IMPE N{exit_fn} N7 ; QED"
    )
    assert choice.first_choice(row, record(row, copied)) == "useful"
    assert choice.path_labels(row, copied) == (True, True)
    rec = record(row, row["proof"])
    assert choice.first_choice(row, dict(base=0, steps=rec["steps"][:5])) == "none"
    rec["steps"][5]["ok"] = False
    assert choice.first_choice(row, rec) == "none"
    rec = record(row, row["proof"])
    rec["steps"][0]["act"][3 : rec["steps"][0]["act"].index(":=")] = ["False"]
    assert choice.first_choice(row, rec) == "none"
    # A valid proof using another rule earns solve credit independently of the target labels.
    alt = {"prompt": "THM P , Q SEQ ( P & Q ) PRF", "branches": [[2, 1, 3], [3, 1, 4]], "useful": 0}
    p = "N1 P : PR ; N2 Q : PR ; N3 ( P & Q ) : ANDI N1 N2 ; QED"
    assert choice.first_choice(alt, record(alt, p)) == "other"
    assert choice.path_labels(alt, p) == (False, False)


def test_canonicalization_includes_permutations():
    a = [("atom", "P"), ("atom", "R")]
    b = [("atom", "Q"), ("atom", "S")]
    assert unordered_key(a, a[0]) == unordered_key(list(reversed(b)), b[0])
    assert unordered_key(a, a[0]) != unordered_key(a, ("atom", "S"))


@pytest.mark.parametrize("fail", [False, True])
def test_supervisor_terminates_only_created_id(monkeypatch, tmp_path, fail):
    monkeypatch.setattr(launch, "ART", tmp_path)
    monkeypatch.setattr(launch, "LEDGER", tmp_path / "ledger")
    monkeypatch.setattr(launch, "SPEND", tmp_path / "spend")
    monkeypatch.setattr(launch, "LOCAL", tmp_path / "mirror")
    monkeypatch.setattr(launch.time, "sleep", lambda seconds: None)
    calls = []
    pods = {"other-pod": "unrelated"}

    def cli(*args, **_):
        op = args[:2]
        calls.append(args)
        if op == ("gpu", "list"):
            return [{"gpuId": "fixture", "securePricePerHr": 2.0}]
        if op == ("pod", "create"):
            pods["mine"] = args[args.index("--name") + 1]
            return {"id": "mine"}
        if op == ("pod", "get"):
            if args[2] not in pods:
                return launch.NOT_FOUND
            return {"name": pods[args[2]], "id": args[2]}
        if op == ("pod", "delete"):
            del pods[args[2]]
            return {}
        raise AssertionError(args)

    monkeypatch.setattr(launch, "cli", cli)

    def worker(rec, runs, bundle, retry):
        if fail:
            raise TimeoutError("startup timed out")
        local = launch.LOCAL
        local.mkdir()
        (local / "worker.status").write_text("exit=0\npod=mine\n")
        for s in range(3):
            for a in choice.ARMS:
                dst = local / f"s{s}" / a
                dst.mkdir(parents=True)
                (dst / "proofs.complete.json").touch()

    monkeypatch.setattr(launch, "run_remote", worker)
    monkeypatch.setattr(launch, "pull", lambda: None)
    bundle = tmp_path / "bundle"
    bundle.write_text("fixture")
    args = SimpleNamespace(
        command="run", gpu="fixture", max_hourly_rate=2.5, bundle=bundle, retry=False
    )
    if fail:
        with pytest.raises(TimeoutError):
            launch.main(args)
    else:
        launch.main(args)
    assert pods == {"other-pod": "unrelated"}
    assert sum(c[:2] == ("pod", "delete") for c in calls) == 1
    assert "end" in json.loads(launch.LEDGER.read_text())[0]


def test_budget_counts_prior_creation_through_shutdown():
    assert launch.remaining([], 2) == 14400
    assert launch.remaining([], 5) == 7200
    assert launch.remaining([dict(start=0, end=3600, rate=3)], 3) == 8400


def test_third_inference_uses_lean_even_on_unfinished_attempts(tmp_path):
    from lean import lean_check

    if lean_check.find_lean() is None:
        pytest.skip("Lean required for prefix checking")
    row = {
        "name": "and",
        "prompt": "THM P , Q SEQ ( P & Q ) PRF",
        "branches": [[2, 1, 3], [3, 1, 4]],
        "useful": 0,
    }
    proof = "N1 P : PR ; N2 Q : PR ; N3 ( P & Q ) : ANDI N1 N2 ; QED"
    good = record(row, proof)["steps"][:-1]
    bad = json.loads(json.dumps(good))
    # Swap the cited proofs; the environment accepts the syntax, Lean rejects the first inference.
    term = bad[-1]["act"]
    i, j = term.index("n1", term.index(":=")), term.index("n2", term.index(":="))
    term[i], term[j] = term[j], term[i]
    path = tmp_path / "raw.jsonl"
    choice.write_rows(path, [dict(name="and", base=0, steps=steps) for steps in (good, bad)])
    assert choice.classify_attempts({"and": row}, path) == ["other", "none"]


def test_launcher_keeps_watching_after_ssh_disconnect(monkeypatch, tmp_path):
    rec = dict(id="mine", name="test", deadline=launch.time.time() + 900, rate=2.5, bundle="0" * 64)
    monkeypatch.setattr(launch, "ART", tmp_path)
    monkeypatch.setattr(launch, "save", lambda runs: None)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    reads = iter([{"costPerHr": 2.0}, {"costPerHr": 2.0}, None])
    monkeypatch.setattr(launch, "current", lambda rec: next(reads))
    monkeypatch.setattr(launch, "cli", lambda *a: {"ip": "127.0.0.1", "port": 22})
    sent = []
    monkeypatch.setattr(launch, "timed", lambda argv, deadline, **kw: sent.append(argv[-1]))
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=255))
    bundle = tmp_path / "dummy.tar"
    bundle.touch()
    launch.run_remote(rec, [rec], bundle, False)
    assert rec["actual_rate"] == 2
    assert "nohup" in sent[-1] and "worker.pid" in sent[-1]
    assert next(reads, "exhausted") == "exhausted"


def test_unavailable_status_is_not_proof_of_termination(monkeypatch, tmp_path):
    rec = {"id": "known", "name": "owned", "start": 0, "gpu": "fixture", "rate": 2}
    observed = iter([launch.CLIError("pod get", "network_error"), {"id": "known"}, None])

    def current(_):
        response = next(observed)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(launch, "current", current)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    monkeypatch.setattr(launch, "LEDGER", tmp_path / "ledger")
    monkeypatch.setattr(launch, "SPEND", tmp_path / "spend")
    deleted = []
    monkeypatch.setattr(launch, "cli", lambda *args, **kw: deleted.append(args))
    launch.terminate(rec, [rec])
    assert deleted == [("pod", "delete", "known")]
    assert "end" in rec
