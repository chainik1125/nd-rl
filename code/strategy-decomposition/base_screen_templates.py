"""Proof schemata for the base-screen synthetic panels. A–D are formula metavariables."""

import re
from dataclasses import dataclass

from generators import GENERATORS


@dataclass(frozen=True)
class Schema:
    name: str
    premises: tuple
    steps: tuple


def schema(name, premises, *steps):
    return Schema(name, tuple(premises.split(";")), steps)


def existing(name):
    gen = GENERATORS[name]
    return Schema(name, gen.premises, gen.steps)


REDUCTIO = existing("classical_reductio")
BOTH = existing("map_cases")
PAIR_ARG = existing("pair_argument")
PAIR_RESULT = existing("pair_result")
PROJECT_FN = existing("project_function")
COND_PAIR = schema(
    "conditional-pair", "B", "| A : AS", "| (A & B) : ANDI N2 N1", "(A > (A & B)) : IMPI N2 N3"
)
DOUBLE_LEFT = schema("project-left-twice", "((A & B) & C)", "(A & B) : ANDE1 N1", "A : ANDE1 N2")
CASES = schema(
    "cases-projections",
    "((A & B) v (C & A))",
    "| (A & B) : AS",
    "| A : ANDE1 N2",
    "| (C & A) : AS",
    "| A : ANDE2 N4",
    "A : ORE N1 N2 N3 N4 N5",
)
LOCAL_FN = schema(
    "introduced-function",
    "A",
    "| A : AS",
    "| (A v B) : ORI1 N2",
    "(A > (A v B)) : IMPI N2 N3",
    "(A v B) : IMPE N4 N1",
)


def extend(base, name, *steps):
    return Schema(name, base.premises, base.steps + steps)


INJECT_CASE = extend(CASES, "inject-cases", "(A v D) : ORI1 N6")
CORE = (
    REDUCTIO,
    BOTH,
    PAIR_ARG,
    PROJECT_FN,
    PAIR_RESULT,
    COND_PAIR,
    DOUBLE_LEFT,
    INJECT_CASE,
    LOCAL_FN,
)

CHALLENGE = {
    1: schema(
        "reductio-two-consequences",
        "((~ A) > B);((~ A) > (~ B))",
        "| (~ A) : AS",
        "| B : IMPE N1 N3",
        "| (~ B) : IMPE N2 N3",
        "| F : NEGE N4 N5",
        "(~ (~ A)) : NEGI N3 N6",
        "A : DN N7",
    ),
    2: extend(REDUCTIO, "inject-reductio", "(A v B) : ORI1 N6"),
    3: existing("explosion"),
    4: schema(
        "two-branch-functions-in-pair",
        "(A v B);((A > C) & (B > C))",
        "| A : AS",
        "| (A > C) : ANDE1 N2",
        "| C : IMPE N4 N3",
        "| B : AS",
        "| (B > C) : ANDE2 N2",
        "| C : IMPE N7 N6",
        "C : ORE N1 N3 N5 N6 N8",
    ),
    5: schema(
        "split-derived-disjunction",
        "((A v B) & D);(A > C);(B > C)",
        "(A v B) : ANDE1 N1",
        "| A : AS",
        "| C : IMPE N2 N5",
        "| B : AS",
        "| C : IMPE N3 N7",
        "C : ORE N4 N5 N6 N7 N8",
    ),
    6: schema(
        "apply-on-one-branch",
        "((C & B) v A);(A > C)",
        "| (C & B) : AS",
        "| C : ANDE1 N3",
        "| A : AS",
        "| C : IMPE N2 N5",
        "C : ORE N1 N3 N4 N5 N6",
    ),
    7: schema(
        "pair-projected-argument",
        "(B & A);((A & B) > C)",
        "A : ANDE2 N1",
        "B : ANDE1 N1",
        "(A & B) : ANDI N3 N4",
        "C : IMPE N2 N5",
    ),
    8: schema(
        "pair-and-projected-function",
        "A;B;(((A & B) > C) & D)",
        "((A & B) > C) : ANDE1 N3",
        "(A & B) : ANDI N1 N2",
        "C : IMPE N4 N5",
    ),
    9: schema("apply-to-disjunction", "A;((A v B) > C)", "(A v B) : ORI1 N1", "C : IMPE N2 N3"),
    12: schema("apply-right-projection", "(C & (A > B));A", "(A > B) : ANDE2 N1", "B : IMPE N3 N2"),
    13: schema(
        "pair-projected-application",
        "(A & C);(A > B);D",
        "A : ANDE1 N1",
        "B : IMPE N2 N4",
        "(B & D) : ANDI N5 N3",
    ),
    14: schema(
        "pair-two-derived-inputs",
        "A;(A > B);(C & D)",
        "B : IMPE N2 N1",
        "C : ANDE1 N3",
        "(B & C) : ANDI N4 N5",
    ),
    15: existing("inject_result"),
    16: schema(
        "pair-under-compound-assumption",
        "C",
        "| (A & B) : AS",
        "| B : ANDE2 N2",
        "| (C & B) : ANDI N1 N3",
        "((A & B) > (C & B)) : IMPI N2 N4",
    ),
    17: extend(COND_PAIR, "inject-conditional", "((A > (A & B)) v C) : ORI1 N4"),
    18: schema(
        "inject-under-assumption",
        "B",
        "| A : AS",
        "| (A & B) : ANDI N2 N1",
        "| ((A & B) v C) : ORI1 N3",
        "(A > ((A & B) v C)) : IMPI N2 N4",
    ),
    21: schema("mixed-projections", "(C & (A & B))", "(A & B) : ANDE2 N1", "A : ANDE1 N2"),
    22: extend(BOTH, "inject-mapped-cases", "(C v D) : ORI1 N8"),
    23: extend(INJECT_CASE, "shared-cases-result", "((A v D) & A) : ANDI N7 N6"),
    24: extend(CASES, "right-inject-cases", "(D v A) : ORI2 N6"),
    25: schema(
        "apply-introduced-projection",
        "(A & B)",
        "| (A & B) : AS",
        "| B : ANDE2 N2",
        "((A & B) > B) : IMPI N2 N3",
        "B : IMPE N4 N1",
    ),
    26: schema(
        "apply-introduced-function-derived-argument",
        "(A & C)",
        "A : ANDE1 N1",
        "| A : AS",
        "| (A v B) : ORI1 N3",
        "(A > (A v B)) : IMPI N3 N4",
        "(A v B) : IMPE N5 N2",
    ),
    27: schema(
        "pass-local-function",
        "((A > (A v B)) > C)",
        "| A : AS",
        "| (A v B) : ORI1 N2",
        "(A > (A v B)) : IMPI N2 N3",
        "C : IMPE N1 N4",
    ),
}

PRIMITIVES = {
    "DN": schema("eliminate-given-double-negation", "(~ (~ A))", "A : DN N1"),
    "ORE": CASES,
    "IMPE": schema("apply-premises", "(A > B);A", "B : IMPE N1 N2"),
    "ANDI": schema("pair-premises", "A;B", "(A & B) : ANDI N1 N2"),
    "ANDE1": schema("left-projection", "(A & B)", "A : ANDE1 N1"),
    "ORI1": schema("inject-left", "A", "(A v B) : ORI1 N1"),
}
# A separate introduction template avoids Construct -> Conditional on its own control.
ASSUME_PROJECT = schema(
    "discharge-projection",
    "(B > C)",
    "| (A & B) : AS",
    "| B : ANDE2 N2",
    "| C : IMPE N1 N3",
    "((A & B) > C) : IMPI N2 N4",
)
# For the broad contradiction arm, use a supplied falsehood implication inside the box.
REFUTE = schema(
    "introduce-negation", "(A > F)", "| A : AS", "| F : IMPE N1 N2", "(~ A) : NEGI N2 N3"
)


def render(base, bindings, prefix):
    """Lift the first premise, preserving all original line references and box scopes."""

    def fill(text):
        return " ".join(bindings.get(t, t) for t in re.findall(r"N\d+|[A-Z]+\d*|[()~&v>|:]", text))

    premises = [fill(p) for p in base.premises]
    steps = list(base.steps)
    if prefix:
        first = premises[0]
        aux = bindings["D"]
        side = "ANDE1" if prefix == "left" else "ANDE2"
        premises[0] = f"( {first} & {aux} )" if prefix == "left" else f"( {aux} & {first} )"
        n = len(premises)

        def remap(m):
            old = int(m.group(1))
            return f"N{n + 2 if old == 1 else old if old <= n else old + 2}"

        steps = [re.sub(r"N(\d+)", remap, step) for step in steps]
        # R keeps the supplied premise external to an exact block even after lifting.
        body = [f"{first} : {side} N1", f"{first} : R N{n + 1}"] + [fill(step) for step in steps]
    else:
        body = [fill(step) for step in steps]
    lines = [f"{p} : PR" for p in premises] + body
    goal = body[-1].split(" : ")[0]
    return f"THM {' , '.join(premises)} SEQ {goal} PRF", " ".join(
        f"N{i} {line} ;" for i, line in enumerate(lines, 1)
    ) + " QED"
