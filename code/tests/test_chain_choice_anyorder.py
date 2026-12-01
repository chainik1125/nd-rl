"""Any-order premise declarations: the environment rule, certificates, labels and literal Lean."""

import sys
from pathlib import Path

STRATEGY = Path(__file__).resolve().parents[1] / "strategy-decomposition"
sys.path[:0] = [str(STRATEGY), str(STRATEGY / "runpod"), str(STRATEGY.parent / "textbook_problem")]
import chain_choice_anyorder as anyorder  # noqa: E402
import lean  # noqa: E402
from encoder import actions_of_certificate, load, state_tokenizer  # noqa: E402
from test_chain_choice import fixture  # noqa: E402

STATES = load()


def reorder(acts, order):
    """The strict action list with its premise declarations in `order` (premise indices).

    Citations of premise lines are renamed to the canonical name each premise gets at its new
    position; the environment assigns the defining names itself.
    """
    premises = {anyorder.premise_index(a): a for a in acts if anyorder.premise_index(a)}
    dropped = len(premises) - len(order)  # undeclared premises shift every later name down
    position = {k: i + 1 for i, k in enumerate(order)}
    position.update({j: j - dropped for j in range(len(premises) + 1, 64)})
    rest = []
    for a in acts:
        if anyorder.premise_index(a):
            continue
        head = a.index(":=") + 1 if ":=" in a else 1  # `exact n7` cites from its first token
        rest.append(
            a[:head]
            + [
                f"n{position[int(t[1:])]}" if t[1:].isdigit() and int(t[1:]) in position else t
                for t in a[head:]
            ]
        )
    return [premises[k] for k in order] + rest


def run(prompt, acts, base=0):
    ok, body, env = anyorder.replay(STATES, prompt, acts, base=base)
    return ok, body, env


def literal(prompt, env):
    return f"{lean.statement(prompt)} {state_tokenizer().text(env.text)}"


def record(acts):
    return dict(base=0, steps=[dict(act=a, ok=True) for a in acts])


def test_out_of_order_intended_chain_is_credited_and_lean_accepts():
    block = fixture()
    row = block[0]
    fn, arg, exit_fn = row["branches"][row["useful"]]
    strict_acts = actions_of_certificate(row["prompt"], row["proof"])
    sources = []
    for order in ([3, 1, 5, 2, 4], [exit_fn, arg, fn], [fn, arg, exit_fn][::-1]):
        order = order if len(order) == 5 else list(dict.fromkeys(order))
        acts = reorder(strict_acts, order)
        ok, body, env = run(row["prompt"], acts)
        assert ok, body
        assert env.declared == order
        assert anyorder.first_choice(row, record(acts), STATES) == "useful"
        assert anyorder.path_labels(row, body, env.declared) == (True, True)
        sources.append(literal(row["prompt"], env))
        other_goal = next(
            r for r in block if r["wiring"] == row["wiring"] and r["target"] != row["target"]
        )
        assert anyorder.first_choice(other_goal, record(acts), STATES) == "opposite"
    assert anyorder.check_lean(sources) == [True, True, True]


def test_opposite_start_then_useful_chain_is_a_detour():
    row = fixture()[0]
    fn, arg, _ = row["branches"][1 - row["useful"]]
    pre, tail = row["proof"].split(" N6 ", 1)
    proof = (
        pre
        + f" N6 {row['mids'][1 - row['useful']]} : IMPE N{fn} N{arg} ; N7 "
        + tail.replace("N7 ", "N8 ").replace(" N6 ;", " N7 ;")
    )
    acts = reorder(actions_of_certificate(row["prompt"], proof), [5, 4, 3, 2, 1])
    ok, body, env = run(row["prompt"], acts)
    assert ok, body
    assert anyorder.first_choice(row, record(acts), STATES) == "opposite"
    assert anyorder.path_labels(row, body, env.declared) == (True, False)
    assert anyorder.check_lean([literal(row["prompt"], env)]) == [True]


def test_dead_chain_and_alternative_route_earn_no_chain_credit():
    # The goal is also a premise: the chain is derived, then an unused line; the proof cites h4.
    row = dict(
        prompt="THM ( P > Q ) , P , ( Q > R ) , R SEQ R PRF",
        branches=[[1, 2, 3], [1, 2, 3]],
        useful=0,
    )
    proof = (
        "N1 ( P > Q ) : PR ; N2 P : PR ; N3 ( Q > R ) : PR ; N4 R : PR ; "
        "N5 Q : IMPE N1 N2 ; N6 R : IMPE N3 N5 ; N7 R : R N4 ; QED"
    )
    acts = reorder(actions_of_certificate(row["prompt"], proof), [4, 1, 2, 3])
    ok, body, env = run(row["prompt"], acts)
    assert ok, body
    assert anyorder.first_choice(row, record(acts), STATES) == "useful"
    assert anyorder.path_labels(row, body, env.declared) == (False, False)
    # A valid proof by another rule: solve credit only.
    alt = dict(prompt="THM P , Q SEQ ( P & Q ) PRF", branches=[[2, 1, 3], [3, 1, 4]], useful=0)
    alt_proof = "N1 P : PR ; N2 Q : PR ; N3 ( P & Q ) : ANDI N1 N2 ; QED"
    acts2 = reorder(actions_of_certificate(alt["prompt"], alt_proof), [2, 1])
    ok, body2, env2 = run(alt["prompt"], acts2)
    assert ok, body2
    assert anyorder.first_choice(alt, record(acts2), STATES) == "other"
    assert anyorder.path_labels(alt, body2, env2.declared) == (False, False)
    assert anyorder.check_lean([literal(row["prompt"], env), literal(alt["prompt"], env2)]) == [
        True,
        True,
    ]


def test_duplicate_late_and_nested_declarations_are_rejected():
    row = fixture()[0]
    acts = actions_of_certificate(row["prompt"], row["proof"])
    env = anyorder.relax(STATES)(row["prompt"], canon=True, base=0, assign=True)
    assert env.apply(acts[2])[0]  # h3 first
    assert env.apply(acts[2]) == (False, "repeated premise")
    assert env.declared == [3]
    assert env.apply(acts[0])[0] and env.declared == [3, 1]
    # Out-of-range and malformed premise names fall through to the pinned rule.
    bad = list(acts[1])
    bad[-2] = "h9"
    assert env.apply(bad) == (False, "PR position")
    # A declaration after the first inference is still refused.
    ok, body, env = run(row["prompt"], acts)
    assert ok
    acts_late = reorder(acts, [1, 2, 3, 4, 5])
    acts_late = acts_late[:4] + acts_late[5:6] + acts_late[4:5] + acts_late[6:]
    ok, why, _ = run(row["prompt"], acts_late)
    assert (ok, why) == (False, "PR position")


def test_mistyped_premise_copy_is_unlabelled_and_lean_rejects():
    row = fixture()[0]
    acts = reorder(actions_of_certificate(row["prompt"], row["proof"]), [3, 1, 2, 4, 5])
    wrong = list(acts[0])
    wrong[3 : wrong.index(":=")] = ["False"]
    acts = [wrong, *acts[1:]]
    ok, body, env = run(row["prompt"], acts)
    assert ok, body  # the environment's rule is positional; Lean judges the formula
    assert env.declared == [3, 1, 2, 4, 5]
    assert anyorder.first_choice(row, record(acts), STATES) == "none"
    assert anyorder.check_lean([literal(row["prompt"], env)]) == [False]


def test_certificate_requires_citations_to_match_declarations():
    row = fixture()[0]
    acts = reorder(actions_of_certificate(row["prompt"], row["proof"]), [2, 1, 3, 4, 5])
    ok, body, env = run(row["prompt"], acts)
    assert ok
    assert body.startswith("N1 ") and body.count(": PR") == 5
    assert anyorder.certificate(STATES, env.text, [1, 2, 3, 4, 5]).startswith("LEANPARSE")
    assert anyorder.certificate(STATES, env.text, env.declared) == body
