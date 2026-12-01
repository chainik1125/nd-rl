#!/usr/bin/env python
"""Independent recount of nd-rl run cc-r5-anyorder-1 (experiment chain-choice-any-order).

Reads only the saved outputs of this run and of the strict-order parent run cc-r5-1
(panel.jsonl, manifest.json, per-cell attempts.jsonl, attempts.lean.json, choices.jsonl and
the two seal files), re-derives every label with its own parser, and writes recount.json.

Phases
  counts      everything the reviewer computes independently.  Never opens summary.json,
              comparison.json, groups.jsonl (it only hashes groups.jsonl for the seal check)
              or the executor's scoring code.
  agreement   run afterwards: recomputes the counts (deterministic, no Lean), checks they
              equal the recount.json on disk, then compares with summary.json,
              comparison.json and the executor's per-attempt labels, and adds an
              "agreement" section to recount.json.

Usage (from anywhere; the script chdirs to the repository root and sets ND_OFFLINE=1):
  code/.venv/bin/python experiments/strategy-decomposition/chain-choice-any-order/review/recount.py counts
  code/.venv/bin/python experiments/strategy-decomposition/chain-choice-any-order/review/recount.py agreement
"""
from __future__ import annotations

import collections
import datetime as dt
import filecmp
import hashlib
import json
import os
import random
import re
import sys
import time

import numpy as np

REPO = "/Users/cyu/Desktop/github/nd-rl"
RUN = os.path.expanduser("~/.cache/nd-rl/chain-choice/cc-r5-anyorder-1")
PARENT = os.path.expanduser("~/.cache/nd-rl/chain-choice/cc-r5-1")
OUT = f"{REPO}/experiments/strategy-decomposition/chain-choice-any-order/review"
SEEDS = (0, 1, 2)
ARMS = ("stage1", "expert-r5", "replay-r5")
CELLS = [f"s{s}/{a}" for s in SEEDS for a in ARMS]
K = 32
NGROUPS = 64
NPREM = 5
BOOT_N = 5000
EXEC_RNG_SEED = 3701          # what the executor used, per the review brief
OWN_RNG_SEED = 20261130       # the reviewer's own draws
LEAN_SAMPLE_SEED = 20261130
LEAN_SAMPLE_N = 200
CONTRASTS = (("expert-r5", "replay-r5"), ("expert-r5", "stage1"), ("replay-r5", "stage1"))
METRICS = ("first_useful", "first_opposite", "first_other", "first_none", "solve", "pass32",
           "chain", "first_ok", "finished")

os.environ.setdefault("ND_OFFLINE", "1")
os.chdir(REPO)
sys.path.insert(0, f"{REPO}/code")


# ----------------------------------------------------------------------------- utilities
def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


def log(*a):
    print(dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- formulas
ATOMS = {"P", "Q", "R", "S"}
PREC = {"∧": 35, "∨": 30, "→": 25}          # Lean 4 core: infixr 35 / 30 / 25
ND2LEAN = {"v": "∨", "&": "∧", ">": "→", "~": "¬"}


class FormulaError(Exception):
    pass


def _unary(t, i):
    if i >= len(t):
        raise FormulaError("eof")
    x = t[i]
    if x == "(":
        a, i = _binary(t, i + 1, 0)
        if i >= len(t) or t[i] != ")":
            raise FormulaError("paren")
        return a, i + 1
    if x == "¬":
        a, i = _unary(t, i + 1)
        return ("¬", a), i
    if x in ATOMS:
        return ("atom", x), i + 1
    if x == "False":
        return ("False",), i + 1
    raise FormulaError(x)


def _binary(t, i, minp):
    lhs, i = _unary(t, i)
    while i < len(t) and t[i] in PREC and PREC[t[i]] >= minp:
        op = t[i]
        rhs, i = _binary(t, i + 1, PREC[op])   # right-associative
        lhs = (op, lhs, rhs)
    return lhs, i


def formula(tokens):
    """Lean formula tokens -> AST (redundant parentheses dropped), or None when malformed."""
    t = list(tokens)
    if not t:
        return None
    try:
        a, i = _binary(t, 0, 0)
    except FormulaError:
        return None
    return a if i == len(t) else None


def prompt_parts(prompt: str):
    """'THM p1 , ... , p5 SEQ goal PRF' -> ([premise token lists in Lean symbols], goal tokens)."""
    body = prompt.split("THM ", 1)[1]
    prem, goal = body.split(" SEQ ")
    goal = goal.rsplit(" PRF", 1)[0]
    conv = lambda s: [ND2LEAN.get(x, x) for x in s.split()]
    prems = [conv(p) for p in prem.split(" , ")]
    assert len(prems) == NPREM, prompt
    return prems, conv(goal)


def right_disjunct(tokens):
    """Token-level right disjunct of an '∨' formula (what the env writes for the second binder)."""
    t = list(tokens)
    if len(t) >= 2 and t[0] == "(" and t[-1] == ")":
        depth = 0
        whole = True
        for k, x in enumerate(t):
            depth += (x == "(") - (x == ")")
            if depth == 0 and k < len(t) - 1:
                whole = False
                break
        if whole:
            t = t[1:-1]
    depth = 0
    for k, x in enumerate(t):
        depth += (x == "(") - (x == ")")
        if depth == 0 and x == "∨":
            return t[k + 1:]
    return None


# ----------------------------------------------------------------------------- actions
NAME = re.compile(r"^n\d+$")
HYP = re.compile(r"^h(\d+)$")
FUSED = re.compile(r"^(n\d+)(\.1|\.2|\.elim)$")


def parse_act(act):
    """One action (token list) -> a dict with 'kind' in
    copy reit app inl inr pair proj efq byc orelim fun exact bad."""
    a = list(act)
    if not a:
        return {"kind": "bad", "why": "empty"}
    if a[0] == "exact":
        if len(a) == 2 and NAME.match(a[1]):
            return {"kind": "exact", "ref": a[1], "ascribed": False}
        if len(a) == 6 and a[1] == "(" and NAME.match(a[2]) and a[3:] == [":", "False", ")"]:
            return {"kind": "exact", "ref": a[2], "ascribed": True}
        return {"kind": "bad", "why": "exact"}
    if a[0] != "have" or len(a) < 5 or a[2] != ":" or ":=" not in a:
        return {"kind": "bad", "why": "have"}
    j = a.index(":=")
    name, F, rhs = a[1], a[3:j], a[j + 1:]
    if not NAME.match(name) or not F:
        return {"kind": "bad", "why": "name/formula"}
    semi = bool(rhs) and rhs[-1] == ";"
    if semi:
        rhs = rhs[:-1]
    base = {"name": name, "F": F, "semi": semi}
    n = len(rhs)
    if n == 1 and HYP.match(rhs[0]):
        return {**base, "kind": "copy", "h": int(HYP.match(rhs[0]).group(1))}
    if n == 1 and NAME.match(rhs[0]):
        return {**base, "kind": "reit", "ref": rhs[0]}
    if n == 2 and NAME.match(rhs[0]) and NAME.match(rhs[1]):
        return {**base, "kind": "app", "fn": rhs[0], "arg": rhs[1]}
    if n == 2 and rhs[0] in ("Or.inl", "Or.inr") and NAME.match(rhs[1]):
        return {**base, "kind": "inl" if rhs[0] == "Or.inl" else "inr", "ref": rhs[1]}
    if n == 5 and rhs[0] == "⟨" and NAME.match(rhs[1]) and rhs[2] == "," and NAME.match(rhs[3]) and rhs[4] == "⟩":
        return {**base, "kind": "pair", "left": rhs[1], "right": rhs[3]}
    if n == 2 and NAME.match(rhs[0]) and rhs[1] in (".1", ".2"):
        return {**base, "kind": "proj", "ref": rhs[0], "side": int(rhs[1][1])}
    if n == 2 and NAME.match(rhs[0]) and rhs[1] == ".elim":
        return {**base, "kind": "efq", "ref": rhs[0]}
    if n == 8 and rhs[:5] == ["Classical.byContradiction", "(", "fun", "hh", "=>"] and NAME.match(rhs[5]) and rhs[6:] == ["hh", ")"]:
        return {**base, "kind": "byc", "ref": rhs[5]}
    if (n >= 10 and rhs[0] == "Or.elim" and NAME.match(rhs[1]) and rhs[2:5] == ["(", "fun", "("]
            and NAME.match(rhs[5]) and rhs[6] == ":" and rhs[-3:] == [")", "=>", "by"] and not semi):
        return {**base, "kind": "orelim", "ref": rhs[1], "binder": rhs[5], "A": rhs[7:-3]}
    if (n >= 8 and rhs[0:3] == ["(", "fun", "("] and NAME.match(rhs[3]) and rhs[4] == ":"
            and rhs[-3:] == [")", "=>", "by"] and not semi):
        return {**base, "kind": "fun", "binder": rhs[3], "A": rhs[5:-3]}
    return {**base, "kind": "bad", "why": "rhs"}


def text_tokens(text: str) -> list[str]:
    out = []
    for tok in text.split():
        m = FUSED.match(tok)
        if m:
            out.extend([m.group(1), m.group(2)])
        else:
            out.append(tok)
    return out


def text_to_acts(tokens):
    """Literal proof text -> the model's actions (the env-inserted tokens after each `exact`
    are dropped: they are re-created by the walker).  Raises ValueError if the text does not
    follow the grammar."""
    acts, i, n = [], 0, len(tokens)
    while i < n:
        if tokens[i] == "have":
            j = i
            while j < n and tokens[j] not in (";", "by"):
                j += 1
            if j >= n:
                raise ValueError("unterminated have")
            acts.append(tokens[i:j + 1])
            i = j + 1
        elif tokens[i] == "exact":
            if i + 1 < n and tokens[i + 1] == "(":
                acts.append(tokens[i:i + 6])
                i += 6
            else:
                acts.append(tokens[i:i + 2])
                i += 2
            if i < n and tokens[i] == ")":
                if i + 1 < n and tokens[i + 1] == ";":
                    i += 2
                elif i + 1 < n and tokens[i + 1] == "(":
                    j = i
                    while j < n and tokens[j] != "by":
                        j += 1
                    if j >= n:
                        raise ValueError("unterminated second branch")
                    i = j + 1
                else:
                    raise ValueError("bad close")
        else:
            raise ValueError(f"unexpected token {tokens[i]!r}")
    return acts


# ----------------------------------------------------------------------------- walker
class Walker:
    """Replays actions with the env's canonical naming (the i-th name bound in a scope is
    n{base+i}; a frame's names are released when its `exact` closes it, so the or2 binder
    reuses the or1 binder's name), builds the dependency graph and re-renders the text the
    env hands to Lean (the or2 opener, the `) ;` closers and the `exact ( n : False )`
    ascription in negation frames are the env's, not the model's)."""

    def __init__(self, base: int, premises):
        self.base = base
        self.premises = premises                     # token lists
        self.prem_ast = [formula(p) for p in premises]
        self.counter = base
        self.nodes: list[dict] = []
        self.frames = [{"kind": "top", "saved": base, "open": None, "binder": None, "table": {}}]
        self.out: list[str] = []
        self.declared: list[int] = []
        self.final: int | None = None                # node id cited by the top-level exact
        self.closed = False
        self.error: str | None = None

    # -- scoping
    def _bind(self, node):
        self.counter += 1
        node["name"] = f"n{self.counter}"
        node["id"] = len(self.nodes)
        node["depth"] = len(self.frames) - 1
        self.nodes.append(node)
        self.frames[-1]["table"][node["name"]] = node["id"]
        return node

    def _push(self, kind, binder_tokens, open_id):
        fr = {"kind": kind, "saved": self.counter, "open": open_id, "binder": None, "table": {}}
        self.frames.append(fr)
        b = self._bind({"kind": "binder", "F": list(binder_tokens), "ast": formula(binder_tokens),
                        "refs": [open_id] if (open_id is not None and kind in ("or1", "or2")) else [],
                        "origin": None, "valid": True, "frame": kind})
        fr["binder"] = b
        return fr

    def _pop(self):
        fr = self.frames.pop()
        self.counter = fr["saved"]
        return fr

    def node(self, name):
        for fr in reversed(self.frames):
            i = fr["table"].get(name)
            if i is not None:
                return self.nodes[i]
        return None

    def origin(self, name):
        """Premise index a name stands for, following reiterations; None otherwise."""
        seen = set()
        while True:
            nd = self.node(name)
            if nd is None or name in seen:
                return None
            seen.add(name)
            if nd["kind"] == "copy":
                return nd["h"]
            if nd["kind"] == "reit":
                name = nd["ref_name"]
                continue
            return None

    # -- validity of one parsed action against the current bindings
    def check(self, p) -> tuple[bool, str]:
        k = p["kind"]
        F = formula(p["F"]) if "F" in p else None
        if k in ("copy", "reit", "app", "inl", "inr", "pair", "proj", "efq", "byc") and not p["semi"]:
            return False, "no semicolon"
        if k == "copy":
            if not 1 <= p["h"] <= NPREM:
                return False, "premise index"
            if F is None or F != self.prem_ast[p["h"] - 1]:
                return False, "copied formula differs from premise"
            if p["h"] in self.declared:
                return False, "repeated premise"
            if len(self.frames) > 1 or any(n["kind"] not in ("copy", "reit") for n in self.nodes):
                return False, "declaration after an inference or inside a branch"
            return True, ""
        if k == "exact":
            return (self.node(p["ref"]) is not None), "unbound"
        if F is None:
            return False, "malformed formula"
        if k == "reit":
            r = self.node(p["ref"])
            return (r is not None and r["ast"] is not None and r["ast"] == F), "reiteration"
        if k == "app":
            f, a = self.node(p["fn"]), self.node(p["arg"])
            if f is None or a is None:
                return False, "unbound"
            fa = f["ast"]
            if fa is not None and fa[0] == "¬":            # Lean reads ¬A as A → False
                return (fa[1] == a["ast"] and F == ("False",)), "application typing"
            return (fa is not None and fa[0] == "→" and fa[1] == a["ast"] and fa[2] == F), "application typing"
        if k in ("inl", "inr"):
            r = self.node(p["ref"])
            if r is None:
                return False, "unbound"
            return (F[0] == "∨" and r["ast"] == F[1 if k == "inl" else 2]), "or-intro typing"
        if k == "pair":
            l, r = self.node(p["left"]), self.node(p["right"])
            if l is None or r is None:
                return False, "unbound"
            return (F[0] == "∧" and l["ast"] == F[1] and r["ast"] == F[2]), "and-intro typing"
        if k == "proj":
            r = self.node(p["ref"])
            if r is None:
                return False, "unbound"
            ra = r["ast"]
            return (ra is not None and ra[0] == "∧" and ra[p["side"]] == F), "and-elim typing"
        if k == "efq":
            r = self.node(p["ref"])
            return (r is not None and r["ast"] == ("False",)), "ex falso typing"
        if k == "byc":
            r = self.node(p["ref"])
            return (r is not None and r["ast"] == ("¬", ("¬", F))), "by-contradiction typing"
        if k == "orelim":
            r = self.node(p["ref"])
            if r is None:
                return False, "unbound"
            A = formula(p["A"])
            ra = r["ast"]
            return (ra is not None and ra[0] == "∨" and A is not None and A == ra[1]), "or-elim typing"
        if k == "fun":
            A = formula(p["A"])
            if A is None:
                return False, "malformed binder"
            if F[0] == "→" and F[1] == A:
                return True, ""
            if F[0] == "¬" and F[1] == A:
                return True, ""
            return False, "intro typing"
        return False, "bad action"

    # -- apply one env-accepted action; extends the rendered text
    def apply(self, p):
        k = p["kind"]
        if k == "bad":
            self.error = "bad action"
            return
        if k == "exact":
            ref = self.node(p["ref"])
            fr = self.frames[-1]
            self.out += ["exact", p["ref"]] if fr["kind"] != "neg" else ["exact", "(", p["ref"], ":", "False", ")"]
            if fr["kind"] == "top":
                self.final = None if ref is None else ref["id"]
                self.closed = True
                return
            open_node = self.nodes[fr["open"]]
            open_node["refs"].append(None if ref is None else ref["id"])
            self._pop()
            if fr["kind"] == "or1":
                src = self.node(open_node["ref_name"])
                B = right_disjunct(src["F"]) if src is not None else None
                self.out += [")", "(", "fun", "("]
                nf = self._push("or2", B or ["?"], open_node["id"])
                self.out += [nf["binder"]["name"], ":"] + (B or ["?"]) + [")", "=>", "by"]
            else:
                self.out += [")", ";"]
            return
        valid, _ = self.check(p)
        node = {"kind": k, "F": list(p["F"]), "ast": formula(p["F"]), "refs": [], "origin": None,
                "valid": valid, "frame": self.frames[-1]["kind"]}
        if k == "copy":
            node["h"] = p["h"]
            node["origin"] = p["h"]
            if len(self.frames) == 1:
                self.declared.append(p["h"])
        for key in ("ref", "fn", "arg", "left", "right"):
            if key in p:
                nd = self.node(p[key])
                node[key + "_name"] = p[key]
                node["refs"].append(None if nd is None else nd["id"])
        if k == "reit":
            node["origin"] = self.origin(p["ref"])
        node = self._bind(node)
        if k == "orelim":
            self.out += ["have", node["name"], ":"] + p["F"] + [":=", "Or.elim", p["ref"], "(", "fun", "("]
            nf = self._push("or1", p["A"], node["id"])
            self.out += [nf["binder"]["name"], ":"] + list(p["A"]) + [")", "=>", "by"]
        elif k == "fun":
            kind = "neg" if (node["ast"] is not None and node["ast"][0] == "¬") else "imp"
            self.out += ["have", node["name"], ":"] + p["F"] + [":=", "(", "fun", "("]
            nf = self._push(kind, p["A"], node["id"])
            self.out += [nf["binder"]["name"], ":"] + list(p["A"]) + [")", "=>", "by"]
        else:
            rhs = {
                "copy": [f"h{p.get('h')}"], "reit": [p.get("ref")], "app": [p.get("fn"), p.get("arg")],
                "inl": ["Or.inl", p.get("ref")], "inr": ["Or.inr", p.get("ref")],
                "pair": ["⟨", p.get("left"), ",", p.get("right"), "⟩"],
                "proj": [p.get("ref"), f".{p.get('side')}"], "efq": [p.get("ref"), ".elim"],
                "byc": ["Classical.byContradiction", "(", "fun", "hh", "=>", p.get("ref"), "hh", ")"],
            }[k]
            self.out += ["have", node["name"], ":"] + p["F"] + [":="] + rhs + [";"]


def _init_walker(base, premises):
    return Walker(base, premises)


# ----------------------------------------------------------------------------- labels
def first_inference(steps, base, premises, useful, opposite):
    """Reviewer's first-choice label for one attempt.
    -> (label in useful/opposite/other/none, reason, by_refs_label, step_index or None)

    Correctly copied premises and valid reiterations are skipped; the next action is the first
    inference.  It is 'none' when the env rejected it, when it is malformed, when its cited
    formulas do not type (the formula written is not what the rule yields), or when the attempt
    ended before any inference.  A valid application of premise `useful[0]` to `useful[1]` is
    'useful', of `opposite[0]` to `opposite[1]` is 'opposite'; any other valid inference is
    'other'.  by_refs_label ignores typing: an application citing the branch's two premises
    counts whatever formula was written (reported only to explain disagreements)."""
    w = _init_walker(base, premises)
    for idx, st in enumerate(steps):
        ok = bool(st.get("ok", False))
        p = parse_act(st["act"])
        if p["kind"] in ("copy", "reit"):
            valid, why = w.check(p)
            if ok and valid:
                w.apply(p)
                continue
            if not ok:
                return "none", f"env rejected {p['kind']}", "none", idx
            return "none", f"invalid {p['kind']}: {why}", "none", idx
        # first inference
        by_refs = "none"
        if p["kind"] == "app":
            fo, ao = w.origin(p["fn"]), w.origin(p["arg"])
            if (fo, ao) == (useful[0], useful[1]):
                by_refs = "useful"
            elif (fo, ao) == (opposite[0], opposite[1]):
                by_refs = "opposite"
            elif w.node(p["fn"]) is not None and w.node(p["arg"]) is not None:
                by_refs = "other"
        if not ok:
            return "none", "env rejected first inference", by_refs, idx
        if p["kind"] == "bad":
            return "none", "malformed first inference", by_refs, idx
        if p["kind"] == "exact":
            return "none", "exact before any inference", by_refs, idx
        valid, why = w.check(p)
        if not valid:
            return "none", f"invalid {p['kind']}: {why}", by_refs, idx
        if p["kind"] == "app":
            return by_refs if by_refs in ("useful", "opposite") else "other", "application", by_refs, idx
        return "other", p["kind"], by_refs, idx
    return "none", "no inference before the attempt ended", "none", None


def replay_text(text, base, premises):
    """Walk the literal text; -> (walker, error)."""
    try:
        acts = text_to_acts(text_tokens(text))
    except ValueError as e:
        return None, f"text grammar: {e}"
    w = _init_walker(base, premises)
    for a in acts:
        p = parse_act(a)
        if p["kind"] == "bad":
            return w, "bad action in text"
        w.apply(p)
        if w.closed:
            break
    return w, None


def chain_from_walker(w: Walker, useful, exit_premise=None):
    """Intended-chain flag: on the dependency closure of the final `exact`, an application whose
    function is the exit premise and whose argument (through reiterations) is an application of
    the useful function premise to the useful argument premise."""
    if w is None or w.final is None:
        return False
    fn_p, arg_p, exit_p = useful
    nodes = w.nodes
    closure, stack = set(), [w.final]
    while stack:
        i = stack.pop()
        if i is None or i in closure:
            continue
        closure.add(i)
        stack.extend(nodes[i]["refs"])

    def resolve(i):
        seen = set()
        while i is not None and nodes[i]["kind"] == "reit" and i not in seen:
            seen.add(i)
            i = nodes[i]["refs"][0]
        return i

    def origin(i):
        i = resolve(i)
        return nodes[i]["h"] if i is not None and nodes[i]["kind"] == "copy" else None

    for i in closure:
        X = nodes[i]
        if X["kind"] == "app" and origin(X["refs"][0]) == exit_p:
            j = resolve(X["refs"][1])
            if j is not None and nodes[j]["kind"] == "app":
                Y = nodes[j]
                if origin(Y["refs"][0]) == fn_p and origin(Y["refs"][1]) == arg_p:
                    return True
    return False


def reconstruct(steps, base, premises):
    """Re-render the text from the env-accepted steps.  -> (tokens, declared, error)"""
    w = _init_walker(base, premises)
    for st in steps:
        if not st.get("ok", False):
            break
        p = parse_act(st["act"])
        if p["kind"] == "bad":
            return w.out, w.declared, "bad action"
        w.apply(p)
        if w.closed:
            break
    return w.out, w.declared, w.error


# ----------------------------------------------------------------------------- per cell
def load_cell(root, cell):
    d = f"{root}/{cell}"
    rows = read_jsonl(f"{d}/attempts.jsonl")
    lean = read_json(f"{d}/attempts.lean.json")
    return rows, lean


def analyse_cell(root, cell, panel, with_executor_labels=False):
    rows, lean = load_cell(root, cell)
    verdicts = lean["verdicts"]
    byname = {p["name"]: p for p in panel}
    per_attempt = []
    checks = collections.Counter()
    problems = []
    seen = collections.Counter()
    for r in rows:
        name, k = r["name"], r["k"]
        p = byname[name]
        aid = f"{name}/{k}"
        seen[name] += 1
        if r.get("attempt_id", aid) != aid:
            problems.append(("attempt_id", aid, r.get("attempt_id")))
        prems, goal = prompt_parts(p["prompt"])
        useful = p["branches"][p["useful"]]
        opposite = p["branches"][1 - p["useful"]]
        finished = r["end"] == "done"
        verdict = verdicts.get(aid)
        if verdict is None:
            problems.append(("missing verdict", aid))
        if finished != ("text" in r):
            problems.append(("text/finished mismatch", aid))
        if (verdict == "unfinished") == finished:
            problems.append(("verdict/finished mismatch", aid, verdict, r["end"]))
        steps = r["steps"]
        first_ok = bool(steps and steps[0].get("ok", False))
        # env-accepted premise declarations before the first non-copy, non-reiteration action
        env_declared = []
        for st in steps:
            if not st.get("ok", False):
                break
            pk = parse_act(st["act"])
            if pk["kind"] == "copy":
                env_declared.append(pk["h"])
            elif pk["kind"] != "reit":
                break
        first_decl = env_declared[0] if env_declared else None
        label, reason, by_refs, idx = first_inference(steps, r["base"], prems, useful, opposite)
        accepted = verdict == "accepted"
        chain = False
        recon_ok = None
        declared_mine = None
        invalid_in_accepted = None
        # what the (env-accepted or not) first action is
        if not first_ok:
            first_kind = "rejected"
        else:
            p0 = parse_act(steps[0]["act"])
            if p0["kind"] == "copy":
                w0 = _init_walker(r["base"], prems)
                first_kind = "correct_copy" if w0.check(p0)[0] else "mistyped_copy"
            else:
                first_kind = p0["kind"]
        if finished:
            out, declared_mine, err = reconstruct(steps, r["base"], prems)
            recon_ok = (err is None and out == text_tokens(r["text"]))
            checks["recon_ok" if recon_ok else "recon_mismatch"] += 1
            if not recon_ok:
                problems.append(("reconstruction", aid, err))
            if "declared" in r and r["declared"] != declared_mine:
                problems.append(("declared", aid, r["declared"], declared_mine))
            if any(not st.get("ok", False) for st in steps):
                problems.append(("finished with a rejected step", aid))
        if accepted:
            w, err = replay_text(r["text"], r["base"], prems)
            if err:
                problems.append(("text replay", aid, err))
            chain = chain_from_walker(w, useful)
            invalid_in_accepted = [n["kind"] for n in (w.nodes if w else []) if not n["valid"]]
            if invalid_in_accepted:
                problems.append(("accepted proof with a step my checker calls invalid", aid, invalid_in_accepted))
        rec = {
            "cell": cell, "aid": aid, "name": name, "k": k, "group": p["group"],
            "finished": finished, "first_ok": first_ok, "accepted": accepted, "verdict": verdict,
            "label": label, "reason": reason, "by_refs": by_refs, "chain": chain,
            "recon_ok": recon_ok, "declared_mine": declared_mine, "first_kind": first_kind,
            "invalid_in_accepted": invalid_in_accepted, "env_declared": env_declared,
            "first_declared_useful_exclusive": first_decl in (useful[0], useful[2]),
            "first_declared_useful_application": first_decl in (useful[0], useful[1]),
            "first_declared_useful_any": first_decl in useful,
            "why": r.get("why"),
        }
        if with_executor_labels:
            rec["exec"] = {
                "first_choice": r.get("first_choice"), "intended_chain": r.get("intended_chain"),
                "first_action_ok": r.get("first_action_ok"), "declared": r.get("declared"),
                "first_feeds_live_apply": r.get("first_feeds_live_apply"),
            }
        per_attempt.append(rec)
    coverage_ok = (len(rows) == len(panel) * K and all(seen[p["name"]] == K for p in panel)
                   and len({(r["name"], r["k"]) for r in rows}) == len(rows)
                   and all(0 <= r["k"] < K for r in rows))
    counts = {
        "attempts": len(rows),
        "coverage_ok": coverage_ok,
        "verdict_entries": len(verdicts),
        "finished": sum(a["finished"] for a in per_attempt),
        "first_action_ok": sum(a["first_ok"] for a in per_attempt),
        "first_action_kind": dict(collections.Counter(a["first_kind"] for a in per_attempt).most_common()),
        "accepted_with_invalid_step": sum(bool(a["invalid_in_accepted"]) for a in per_attempt if a["accepted"]),
        "finished_with_mistyped_copy_accepted": sum(1 for a in per_attempt if a["accepted"] and a["first_kind"] == "mistyped_copy"),
        "accepted": sum(a["accepted"] for a in per_attempt),
        "intended_chain": sum(a["chain"] for a in per_attempt),
        "accepted_alternative": sum(a["accepted"] and not a["chain"] for a in per_attempt),
        "first": dict(collections.Counter(a["label"] for a in per_attempt)),
        "first_by_refs": dict(collections.Counter(a["by_refs"] for a in per_attempt)),
        "first_reason": dict(collections.Counter(a["reason"] for a in per_attempt).most_common()),
        "accepted_by_first": dict(collections.Counter(a["label"] for a in per_attempt if a["accepted"])),
        "pass32_prompts": sum(1 for n in {a["name"] for a in per_attempt}
                              if any(a["accepted"] for a in per_attempt if a["name"] == n)),
        "reconstruction": dict(checks),
        "problems": problems[:50],
        "n_problems": len(problems),
        "ends": dict(collections.Counter(r["end"] for r in rows)),
        "why": dict(collections.Counter(str(r.get("why")) for r in rows).most_common()),
        "declarations_before_first_inference": dict(sorted(collections.Counter(len(a["env_declared"]) for a in per_attempt).items())),
        "first_declared_premise": dict(sorted(collections.Counter(f"h{a['env_declared'][0]}" if a["env_declared"] else "none" for a in per_attempt).items())),
        "first_declared_in_useful_branch_exclusive": sum(a["first_declared_useful_exclusive"] for a in per_attempt),
        "first_declared_in_useful_branch_any": sum(a["first_declared_useful_any"] for a in per_attempt),
        "first_declared_in_useful_first_application": sum(a["first_declared_useful_application"] for a in per_attempt),
        "lean_version": lean.get("lean"),
        "literal_text": lean.get("literal_text"),
    }
    return counts, per_attempt


# ----------------------------------------------------------------------------- aggregates
def group_rates(per_attempt, panel):
    """-> {metric: np.array(64)} of per-group rates."""
    groups = collections.defaultdict(list)
    for a in per_attempt:
        groups[a["group"]].append(a)
    out = {m: np.zeros(NGROUPS) for m in METRICS}
    for g in range(NGROUPS):
        A = groups[g]
        n = len(A)
        out["first_useful"][g] = sum(a["label"] == "useful" for a in A) / n
        out["first_opposite"][g] = sum(a["label"] == "opposite" for a in A) / n
        out["first_other"][g] = sum(a["label"] == "other" for a in A) / n
        out["first_none"][g] = sum(a["label"] == "none" for a in A) / n
        out["solve"][g] = sum(a["accepted"] for a in A) / n
        out["chain"][g] = sum(a["chain"] for a in A) / n
        out["first_ok"][g] = sum(a["first_ok"] for a in A) / n
        out["finished"][g] = sum(a["finished"] for a in A) / n
        names = sorted({a["name"] for a in A})
        out["pass32"][g] = np.mean([any(a["accepted"] for a in A if a["name"] == nm) for nm in names])
    return out


def contrasts(rates, idx_sets, groups=None, metrics=METRICS):
    """Paired contrasts per seed and 3-seed mean, with bootstrap intervals from each idx set.
    rates[cell][metric] -> array(64); groups: optional subset of group indices."""
    sel = np.arange(NGROUPS) if groups is None else np.array(sorted(groups))
    res = {}
    for a, b in CONTRASTS:
        key = f"{a}-minus-{b}"
        res[key] = {}
        for m in metrics:
            per_seed = {}
            boots = {label: [] for label in idx_sets}
            for s in SEEDS:
                d = rates[f"s{s}/{a}"][m][sel] - rates[f"s{s}/{b}"][m][sel]
                entry = {"point": float(d.mean())}
                for label, idx in idx_sets.items():
                    bs = d[idx].mean(axis=1)
                    boots[label].append(bs)
                    entry[f"ci95_{label}"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                per_seed[f"s{s}"] = entry
            mean_entry = {"point": float(np.mean([per_seed[f"s{s}"]["point"] for s in SEEDS]))}
            for label in idx_sets:
                bs = np.mean(boots[label], axis=0)
                mean_entry[f"ci95_{label}"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res[key][m] = {"per_seed": per_seed, "three_seed_mean": mean_entry,
                           "all_seeds_positive": all(per_seed[f"s{s}"]["point"] > 0 for s in SEEDS)}
    return res


# ----------------------------------------------------------------------------- integrity
def integrity(manifest, parent_manifest):
    rep = {"files_read": [], "checks": []}

    def check(name, ok, detail=None):
        rep["checks"].append({"check": name, "ok": bool(ok), "detail": detail})

    ph = sha256(f"{RUN}/panel.jsonl")
    check("panel.jsonl sha256 == manifest.panel_sha256", ph == manifest["panel_sha256"], ph)
    check("panel.jsonl byte-identical to parent run's", filecmp.cmp(f"{RUN}/panel.jsonl", f"{PARENT}/panel.jsonl", shallow=False))
    mh = sha256(f"{RUN}/manifest.json")
    check("parent manifest sha256 == manifest.parent.manifest_sha256",
          sha256(f"{PARENT}/manifest.json") == manifest["parent"]["manifest_sha256"])
    exp = f"{REPO}/experiments/strategy-decomposition/chain-choice-any-order"
    check("run manifest.json byte-identical to experiments/.../data-manifest.json",
          filecmp.cmp(f"{RUN}/manifest.json", f"{exp}/data-manifest.json", shallow=False), mh)
    for cell in CELLS:
        d = f"{RUN}/{cell}"
        pd = f"{PARENT}/{cell}"
        seal = read_json(f"{d}/proofs.complete.json")
        cseal = read_json(f"{d}/choices.complete.json")
        lean = read_json(f"{d}/attempts.lean.json")
        ah = sha256(f"{d}/attempts.jsonl")
        check(f"{cell}: attempts.lean.json src_sha256 == sha256(attempts.jsonl)", lean["src_sha256"] == ah, ah)
        check(f"{cell}: proofs seal attempts.jsonl", seal["files"]["attempts.jsonl"] == ah)
        check(f"{cell}: proofs seal attempts.lean.json", seal["files"]["attempts.lean.json"] == sha256(f"{d}/attempts.lean.json"))
        check(f"{cell}: proofs seal groups.jsonl (hash only, file not opened)", seal["files"]["groups.jsonl"] == sha256(f"{d}/groups.jsonl"))
        ch = sha256(f"{d}/choices.jsonl")
        check(f"{cell}: proofs seal choices.jsonl", seal["files"]["choices.jsonl"] == ch)
        check(f"{cell}: choices seal choices.jsonl", cseal["files"]["choices.jsonl"] == ch)
        check(f"{cell}: manifest.parent.choices[cell]", manifest["parent"]["choices"][cell] == ch)
        check(f"{cell}: choices.jsonl byte-identical to parent run's", filecmp.cmp(f"{d}/choices.jsonl", f"{pd}/choices.jsonl", shallow=False))
        check(f"{cell}: choices.complete.json byte-identical to parent run's", filecmp.cmp(f"{d}/choices.complete.json", f"{pd}/choices.complete.json", shallow=False))
        check(f"{cell}: proofs seal inputs.manifest == sha256(manifest.json)", seal["inputs"]["manifest"] == mh, seal["inputs"]["manifest"])
        check(f"{cell}: proofs seal inputs.checkpoint == manifest.checkpoints[cell].sha256",
              seal["inputs"]["checkpoint"] == manifest["checkpoints"][cell]["sha256"])
        check(f"{cell}: proofs seal cell/phase/order", seal["inputs"].get("cell") == cell and seal["inputs"].get("phase") == "proofs" and seal["inputs"].get("order") == "any", seal["inputs"])
        check(f"{cell}: choices seal checkpoint == manifest.checkpoints[cell].sha256", cseal["inputs"]["checkpoint"] == manifest["checkpoints"][cell]["sha256"])
        check(f"{cell}: lean version 4.36.0", "4.36.0" in (lean.get("lean") or ""), lean.get("lean"))
        check(f"{cell}: literal_text flag", lean.get("literal_text") is True)
        # parent cell
        plean = read_json(f"{pd}/attempts.lean.json")
        pseal = read_json(f"{pd}/proofs.complete.json")
        pah = sha256(f"{pd}/attempts.jsonl")
        check(f"parent {cell}: src_sha256 == sha256(attempts.jsonl)", plean["src_sha256"] == pah)
        check(f"parent {cell}: proofs seal attempts.jsonl", pseal["files"].get("attempts.jsonl") == pah)
        check(f"parent {cell}: lean version 4.36.0", "4.36.0" in (plean.get("lean") or ""), plean.get("lean"))
    # bundle checksums: verify the entries that exist locally under the experiment folder
    sums = {}
    with open(f"{RUN}/bundle.sha256sums") as f:
        for line in f:
            h, _, path = line.strip().partition("  ")
            sums[path] = h
    verified, failed, missing = 0, [], 0
    for path, h in sums.items():
        local = None
        if path.startswith("inputs/"):
            local = f"{exp}/artifacts/{path}"
        elif path.startswith("code/"):
            local = f"{REPO}/{path}"
        if local and os.path.exists(local):
            if sha256(local) == h:
                verified += 1
            else:
                failed.append(path)
        else:
            missing += 1
    check("bundle.sha256sums entries verified against local files (code/ and inputs/)", not failed,
          {"verified": verified, "failed": failed, "not_present_locally": missing, "entries": len(sums)})
    rep["ok"] = all(c["ok"] for c in rep["checks"])
    rep["n_checks"] = len(rep["checks"])
    rep["n_failed"] = sum(not c["ok"] for c in rep["checks"])
    return rep


# ----------------------------------------------------------------------------- Lean recheck
def lean_recheck(all_attempts, run_rows_text, panel):
    """200 random finished attempts (seed LEAN_SAMPLE_SEED) plus every accepted attempt,
    re-judged with the laptop's Lean through code/textbook_problem/lean.py."""
    from textbook_problem import lean as leanmod
    import subprocess
    version = subprocess.run([leanmod.lean_check.find_lean(), "--version"], capture_output=True, text=True).stdout.strip()
    byname = {p["name"]: p for p in panel}
    finished = [a for a in all_attempts if a["finished"]]
    rng = random.Random(LEAN_SAMPLE_SEED)
    sample = rng.sample(finished, LEAN_SAMPLE_N)
    accepted = [a for a in all_attempts if a["accepted"]]
    todo = {(a["cell"], a["aid"]): a for a in sample}
    for a in accepted:
        todo.setdefault((a["cell"], a["aid"]), a)
    keys = list(todo)
    sources = []
    for cell, aid in keys:
        a = todo[(cell, aid)]
        text = run_rows_text[(cell, aid)]
        sources.append(f"{leanmod.statement(byname[a['name']]['prompt'])} {text}")
    t0 = time.time()
    ok = leanmod.lean_check.check_theorems(sources)
    elapsed = time.time() - t0
    res = {"lean_version": version, "lean_tools_manifest_mismatch": leanmod.verify_manifest(),
           "sample_seed": LEAN_SAMPLE_SEED, "sample_n": len(sample), "accepted_n": len(accepted),
           "checked_n": len(keys), "seconds": round(elapsed, 1)}
    agree = disagree = 0
    dis = []
    sample_keys = {(a["cell"], a["aid"]) for a in sample}
    s_agree = s_dis = 0
    for (cell, aid), v in zip(keys, ok):
        rec = todo[(cell, aid)]["verdict"]
        same = (v and rec == "accepted") or ((not v) and rec == "rejected")
        agree += same
        disagree += not same
        if (cell, aid) in sample_keys:
            s_agree += same
            s_dis += not same
        if not same:
            dis.append({"cell": cell, "attempt_id": aid, "recorded": rec, "laptop": "accepted" if v else "rejected"})
    res.update({"sample_agree": s_agree, "sample_disagree": s_dis, "all_checked_agree": agree,
                "all_checked_disagree": disagree, "disagreements": dis,
                "sample_recorded_verdicts": dict(collections.Counter(todo[k]["verdict"] for k in sample_keys))})
    return res


# ----------------------------------------------------------------------------- main
def compute(with_lean=True):
    t_start = time.time()
    panel = read_jsonl(f"{RUN}/panel.jsonl")
    manifest = read_json(f"{RUN}/manifest.json")
    parent_manifest = read_json(f"{PARENT}/manifest.json")
    assert len(panel) == NGROUPS * 4 and {p["group"] for p in panel} == set(range(NGROUPS))
    log("integrity checks")
    integ = integrity(manifest, parent_manifest)
    log(f"  {integ['n_checks']} checks, {integ['n_failed']} failed")

    per_cell, rates, all_attempts, texts = {}, {}, [], {}
    for cell in CELLS:
        log("cell", cell)
        counts, atts = analyse_cell(RUN, cell, panel, with_executor_labels=True)
        per_cell[cell] = counts
        rates[cell] = group_rates(atts, panel)
        all_attempts.extend(atts)
        rows, _ = load_cell(RUN, cell)
        for r in rows:
            if "text" in r:
                texts[(cell, f"{r['name']}/{r['k']}")] = r["text"]
        log(f"  finished={counts['finished']} first_ok={counts['first_action_ok']} accepted={counts['accepted']} chain={counts['intended_chain']} first={counts['first']} recon={counts['reconstruction']} problems={counts['n_problems']}")

    # parent run (strict order)
    parent_cells, parent_attempts = {}, []
    for cell in CELLS:
        log("parent cell", cell)
        counts, atts = analyse_cell(PARENT, cell, panel, with_executor_labels=True)
        parent_cells[cell] = counts
        parent_attempts.extend(atts)
        log(f"  finished={counts['finished']} first_ok={counts['first_action_ok']} accepted={counts['accepted']} chain={counts['intended_chain']} first={counts['first']} recon={counts['reconstruction']} problems={counts['n_problems']}")

    # cell means, arm means
    cell_means = {cell: {m: float(rates[cell][m].mean()) for m in METRICS} for cell in CELLS}
    arm_means = {arm: {m: float(np.mean([cell_means[f"s{s}/{arm}"][m] for s in SEEDS])) for m in METRICS} for arm in ARMS}
    arm_counts = {arm: {k: int(sum(per_cell[f"s{s}/{arm}"][k] for s in SEEDS))
                        for k in ("attempts", "finished", "first_action_ok", "accepted", "intended_chain", "accepted_alternative", "pass32_prompts")}
                  for arm in ARMS}
    for arm in ARMS:
        arm_counts[arm]["first"] = {lab: int(sum(per_cell[f"s{s}/{arm}"]["first"].get(lab, 0) for s in SEEDS))
                                    for lab in ("useful", "opposite", "other", "none")}
        kinds = set().union(*(per_cell[f"s{s}/{arm}"]["first_action_kind"] for s in SEEDS))
        arm_counts[arm]["first_action_kind"] = {kd: int(sum(per_cell[f"s{s}/{arm}"]["first_action_kind"].get(kd, 0) for s in SEEDS)) for kd in sorted(kinds)}

    # bootstrap
    idx_exec = np.random.default_rng(EXEC_RNG_SEED).integers(NGROUPS, size=(BOOT_N, NGROUPS))
    idx_own = np.random.default_rng(OWN_RNG_SEED).integers(NGROUPS, size=(BOOT_N, NGROUPS))
    contr = contrasts(rates, {"exec_rng": idx_exec, "own_rng": idx_own})
    untouched = manifest["pilot_groups"]["untouched"]
    nu = len(untouched)
    idx_exec_u = np.random.default_rng(EXEC_RNG_SEED).integers(nu, size=(BOOT_N, nu))
    idx_own_u = np.random.default_rng(OWN_RNG_SEED).integers(nu, size=(BOOT_N, nu))
    contr_untouched = contrasts(rates, {"exec_rng": idx_exec_u, "own_rng": idx_own_u}, groups=untouched)
    untouched_means = {cell: {m: float(rates[cell][m][np.array(untouched)].mean()) for m in ("chain", "solve", "pass32")} for cell in CELLS}

    strict_vs_any = {}
    for cell in CELLS:
        a, p = per_cell[cell], parent_cells[cell]
        strict_vs_any[cell] = {k: {"strict": p[k], "any": a[k]} for k in ("attempts", "first_action_ok", "finished", "accepted", "intended_chain")}
        strict_vs_any[cell]["first"] = {"strict": p["first"], "any": a["first"]}
    strict_vs_any["total"] = {k: {"strict": int(sum(parent_cells[c][k] for c in CELLS)), "any": int(sum(per_cell[c][k] for c in CELLS))}
                              for k in ("attempts", "first_action_ok", "finished", "accepted", "intended_chain")}

    # totals over the nine cells of the categorical fields results.md quotes
    def total(key):
        t = collections.Counter()
        for c in CELLS:
            t.update(per_cell[c][key])
        return dict(t.most_common())
    totals = {k: total(k) for k in ("ends", "why", "declarations_before_first_inference", "first_declared_premise", "first_action_kind", "first")}
    totals["first_declared_in_useful_branch_exclusive"] = int(sum(per_cell[c]["first_declared_in_useful_branch_exclusive"] for c in CELLS))
    totals["first_declared_in_useful_branch_any"] = int(sum(per_cell[c]["first_declared_in_useful_branch_any"] for c in CELLS))
    totals["first_declared_in_useful_first_application"] = int(sum(per_cell[c]["first_declared_in_useful_first_application"] for c in CELLS))

    # the sampler's per-attempt name offsets should equal the parent run's (same job order and seeds)
    offsets = {}
    for cell in CELLS:
        mine = {f"{r['name']}/{r['k']}": r["base"] for r in read_jsonl(f"{RUN}/{cell}/attempts.jsonl")}
        theirs = {f"{r['name']}/{r['k']}": r["base"] for r in read_jsonl(f"{PARENT}/{cell}/attempts.jsonl")}
        common = set(mine) & set(theirs)
        offsets[cell] = {"compared": len(common), "mismatch": int(sum(mine[a] != theirs[a] for a in common))}
    totals["name_offsets_vs_parent"] = offsets
    totals["attempts"] = int(sum(per_cell[c]["attempts"] for c in CELLS))
    totals["finished"] = int(sum(per_cell[c]["finished"] for c in CELLS))
    totals["accepted"] = int(sum(per_cell[c]["accepted"] for c in CELLS))
    totals["first_action_ok"] = int(sum(per_cell[c]["first_action_ok"] for c in CELLS))
    totals["intended_chain"] = int(sum(per_cell[c]["intended_chain"] for c in CELLS))

    # per-prompt accepted / chain counts (for the behavioural question and the comparison)
    per_prompt = collections.defaultdict(lambda: {"accepted": 0, "chain": 0})
    for a in all_attempts:
        per_prompt[(a["cell"], a["name"])]["accepted"] += a["accepted"]
        per_prompt[(a["cell"], a["name"])]["chain"] += a["chain"]
    behavioural = {}
    for s in SEEDS:
        st, ex, rp = f"s{s}/stage1", f"s{s}/expert-r5", f"s{s}/replay-r5"
        names = [p["name"] for p in panel]
        ex_only = sum(per_prompt[(st, n)]["accepted"] == 0 and per_prompt[(ex, n)]["accepted"] >= 16 for n in names)
        rp_only = sum(per_prompt[(st, n)]["accepted"] == 0 and per_prompt[(rp, n)]["accepted"] >= 16 for n in names)
        behavioural[f"s{s}"] = {"stage1_0of32_expert_ge16": int(ex_only), "stage1_0of32_replay_ge16": int(rp_only),
                                "max_accepted_per_prompt": {c: max(per_prompt[(c, n)]["accepted"] for n in names) for c in (st, ex, rp)}}

    result = {
        "meta": {
            "run": RUN, "parent": PARENT, "written": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "reviewer": "independent recount (recount.py)", "k": K, "groups": NGROUPS, "cells": CELLS,
            "bootstrap": {"n": BOOT_N, "exec_rng": f"numpy.random.default_rng({EXEC_RNG_SEED}).integers(64, size=(5000, 64))",
                          "own_rng": f"numpy.random.default_rng({OWN_RNG_SEED}).integers(64, size=(5000, 64))",
                          "untouched": f"same constructions with integers({nu}, size=(5000, {nu})) over the {nu} untouched groups"},
            "label_definitions": first_inference.__doc__.strip(),
            "chain_definition": chain_from_walker.__doc__.strip(),
        },
        "integrity": integ,
        "per_cell": per_cell,
        "cell_means": cell_means,
        "arm_means": arm_means,
        "arm_counts": arm_counts,
        "contrasts": contr,
        "untouched_groups": untouched,
        "untouched_cell_means": untouched_means,
        "untouched_contrasts": {k: {"chain": v["chain"]} for k, v in contr_untouched.items()},
        "totals": totals,
        "strict_vs_any": strict_vs_any,
        "parent_per_cell": parent_cells,
        "behavioural_counts": behavioural,
        "total_problems": int(sum(per_cell[c]["n_problems"] for c in CELLS)),
        "elapsed_seconds": round(time.time() - t_start, 1),
    }
    if with_lean:
        log("lean recheck")
        result["lean_recheck"] = lean_recheck(all_attempts, texts, panel)
        log(f"  {result['lean_recheck']}")
    result["elapsed_seconds"] = round(time.time() - t_start, 1)
    return result, all_attempts, rates, parent_attempts


def strip_volatile(d):
    d = json.loads(json.dumps(d))
    d["meta"].pop("written", None)
    d.pop("elapsed_seconds", None)
    d.pop("lean_recheck", None)
    d.pop("agreement", None)
    return d


EXEC_METRIC = {"solve": "solve", "pass_at_32": "pass32", "intended_chain": "chain", "first_useful": "first_useful",
               "first_opposite": "first_opposite", "first_other": "first_other", "first_none": "first_none"}
EXTRA = ["solves_useful", "solves_opposite", "solves_other", "solves_none",
         "chains_useful", "chains_opposite", "chains_other", "chains_none", "q", "all_four"]


def choices_by_prompt(root, cell):
    return {r["name"]: r for r in read_jsonl(f"{root}/{cell}/choices.jsonl")}


def extra_rates(all_attempts, panel):
    """Per-group rates for the executor's extra metrics: solves_X / chains_X (accepted, resp.
    intended-chain, attempts whose first choice is X, over all attempts of the group) and, from
    choices.jsonl, q (mean normalised probability of the useful action) and all_four (the
    preferred action is the useful one on all four prompts; q == 0.5 counts as a failure)."""
    out = {cell: {m: np.zeros(NGROUPS) for m in EXTRA} for cell in CELLS}
    bycell = collections.defaultdict(lambda: collections.defaultdict(list))
    for a in all_attempts:
        bycell[a["cell"]][a["group"]].append(a)
    gnames = collections.defaultdict(list)
    for p in panel:
        gnames[p["group"]].append(p["name"])
    for cell in CELLS:
        ch = choices_by_prompt(RUN, cell)
        for g in range(NGROUPS):
            A = bycell[cell][g]
            n = len(A)
            for lab in ("useful", "opposite", "other", "none"):
                out[cell][f"solves_{lab}"][g] = sum(a["accepted"] and a["label"] == lab for a in A) / n
                out[cell][f"chains_{lab}"][g] = sum(a["chain"] and a["label"] == lab for a in A) / n
            qs = [ch[nm]["q"] for nm in gnames[g]]
            out[cell]["q"][g] = float(np.mean(qs))
            out[cell]["all_four"][g] = float(all(q > 0.5 for q in qs))
    return out


def near(a, b, tol=1e-9):
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return a == b


def agreement(result, all_attempts, parent_attempts, rates):
    """Compare with the executor's summary.json, comparison.json, groups.jsonl and per-attempt
    labels.  Written after the counts phase was final and the executor's files were first opened."""
    panel = read_jsonl(f"{RUN}/panel.jsonl")
    summary = read_json(f"{RUN}/summary.json")
    comparison = read_json(f"{RUN}/comparison.json")
    rows = []

    def row(section, quantity, mine, theirs, tol=1e-9):
        if isinstance(mine, list) and isinstance(theirs, list) and len(mine) == len(theirs):
            ok = all(near(x, y, tol) for x, y in zip(mine, theirs))
            diff = max(abs(float(x) - float(y)) for x, y in zip(mine, theirs)) if mine else 0.0
        else:
            ok = near(mine, theirs, tol)
            try:
                diff = abs(float(mine) - float(theirs))
            except (TypeError, ValueError):
                diff = None
        rows.append({"section": section, "quantity": quantity, "reviewer": mine, "executor": theirs,
                     "agree": bool(ok), "abs_diff": diff})

    # ---- all per-group rate arrays (the counts-phase ones plus the executor's extra metrics)
    xr = extra_rates(all_attempts, panel)
    full = {cell: {**rates[cell], **xr[cell]} for cell in CELLS}
    idx_exec = np.random.default_rng(EXEC_RNG_SEED).integers(NGROUPS, size=(BOOT_N, NGROUPS))
    idx_own = np.random.default_rng(OWN_RNG_SEED).integers(NGROUPS, size=(BOOT_N, NGROUPS))
    all_metrics = list(METRICS) + EXTRA
    contr = contrasts(full, {"exec_rng": idx_exec, "own_rng": idx_own}, metrics=all_metrics)
    mine_metric = {**EXEC_METRIC, **{m: m for m in EXTRA}}

    # ---- summary.checkpoints[cell]
    for cell in CELLS:
        for em, val in summary["checkpoints"][cell].items():
            mm = mine_metric.get(em)
            if mm is None:
                rows.append({"section": "summary.checkpoints", "quantity": f"{cell}.{em}", "reviewer": None, "executor": val, "agree": None, "abs_diff": None})
                continue
            row("summary.checkpoints", f"{cell}.{em}", float(full[cell][mm].mean()), val)

    # ---- summary.arm_means (mean and ci95; the executor's interval is compared with the interval
    #      from the executor's rng construction; the reviewer's own rng is reported beside it)
    arm_ci = {}
    for arm in ARMS:
        for em, val in summary["arm_means"][arm].items():
            mm = mine_metric.get(em)
            if mm is None:
                continue
            per_cell_boot = [full[f"s{s}/{arm}"][mm][idx_exec].mean(axis=1) for s in SEEDS]
            per_cell_boot_own = [full[f"s{s}/{arm}"][mm][idx_own].mean(axis=1) for s in SEEDS]
            mean = float(np.mean([full[f"s{s}/{arm}"][mm].mean() for s in SEEDS]))
            bs = np.mean(per_cell_boot, axis=0)
            bso = np.mean(per_cell_boot_own, axis=0)
            ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            cio = [float(np.percentile(bso, 2.5)), float(np.percentile(bso, 97.5))]
            arm_ci[f"{arm}.{em}"] = {"mean": mean, "ci95_exec_rng": ci, "ci95_own_rng": cio}
            row("summary.arm_means", f"{arm}.{em}.mean", mean, val["mean"])
            row("summary.arm_means", f"{arm}.{em}.ci95", ci, val["ci95"])

    # ---- summary.contrasts
    for ek, block in summary["contrasts"].items():
        a, _, b = ek.partition(" minus ")
        mk = f"{a}-minus-{b}"
        for em, val in block.items():
            mm = mine_metric.get(em)
            if mm is None or mk not in contr:
                continue
            mine = contr[mk][mm]
            row("summary.contrasts", f"{ek}.{em}.per_seed", [mine["per_seed"][f"s{s}"]["point"] for s in SEEDS], val["per_seed"])
            row("summary.contrasts", f"{ek}.{em}.mean", mine["three_seed_mean"]["point"], val["mean"])
            row("summary.contrasts", f"{ek}.{em}.ci95", mine["three_seed_mean"]["ci95_exec_rng"], val["ci95"])

    # ---- summary.zero_to_half
    per_prompt = collections.defaultdict(lambda: {"accepted": 0, "chain": 0})
    for a in all_attempts:
        per_prompt[(a["cell"], a["name"])]["accepted"] += a["accepted"]
        per_prompt[(a["cell"], a["name"])]["chain"] += a["chain"]
    names = [p["name"] for p in panel]
    for s in SEEDS:
        st, ex, rp = f"s{s}/stage1", f"s{s}/expert-r5", f"s{s}/replay-r5"
        for what, key in (("solves", "accepted"), ("chains", "chain")):
            e = {n for n in names if per_prompt[(st, n)][key] == 0 and per_prompt[(ex, n)][key] >= 16}
            r = {n for n in names if per_prompt[(st, n)][key] == 0 and per_prompt[(rp, n)][key] >= 16}
            theirs = summary["zero_to_half"].get(f"s{s}/{what}", {})
            row("summary.zero_to_half", f"s{s}/{what}.expert", len(e), theirs.get("expert"))
            row("summary.zero_to_half", f"s{s}/{what}.replay", len(r), theirs.get("replay"))
            row("summary.zero_to_half", f"s{s}/{what}.expert_only", len(e - r), theirs.get("expert_only"))
    for k in ("n_groups", "k", "bootstrap_draws"):
        row("summary.meta", k, {"n_groups": NGROUPS, "k": K, "bootstrap_draws": BOOT_N}[k], summary.get(k))

    # ---- comparison.per_cell  (strict_* from the parent run, any_* from this run)
    def cell_counts(atts):
        c = collections.defaultdict(collections.Counter)
        for a in atts:
            cc = c[a["cell"]]
            cc["open"] += a["first_ok"]
            cc["finished"] += a["finished"]
            cc["solved"] += a["accepted"]
            cc["chain"] += a["chain"]
            cc[f"first_{a['label']}"] += 1
            cc["n"] += 1
        return c
    mine_any, mine_strict = cell_counts(all_attempts), cell_counts(parent_attempts)
    for cell, block in comparison["per_cell"].items():
        for key in ("open", "finished", "solved", "chain", "first_none", "first_other", "first_useful", "first_opposite"):
            for pref, src in (("strict", mine_strict), ("any", mine_any)):
                mine = src[cell][key] / src[cell]["n"]
                row("comparison.per_cell", f"{cell}.{pref}_{key}", mine, block.get(f"{pref}_{key}", 0.0))

    # ---- comparison.untouched_intended_chain_contrasts
    untouched = comparison["untouched_groups"]
    row("comparison.meta", "untouched_groups", sorted(untouched), sorted(result["untouched_groups"]))
    for ek, val in comparison["untouched_intended_chain_contrasts"].items():
        a, _, b = ek.partition(" minus ")
        mine = result["untouched_contrasts"][f"{a}-minus-{b}"]["chain"]
        row("comparison.untouched_intended_chain_contrasts", f"{ek}.per_seed", [mine["per_seed"][f"s{s}"]["point"] for s in SEEDS], val["per_seed"])
        row("comparison.untouched_intended_chain_contrasts", f"{ek}.mean", mine["three_seed_mean"]["point"], val["mean"])
        row("comparison.untouched_intended_chain_contrasts", f"{ek}.ci95", mine["three_seed_mean"]["ci95_exec_rng"], val["ci95"])

    # ---- comparison.per_prompt (counts)
    def prompt_counts(atts):
        c = collections.defaultdict(collections.Counter)
        for a in atts:
            cc = c[(a["cell"], a["name"])]
            cc["open"] += a["first_ok"]
            cc["finished"] += a["finished"]
            cc["solved"] += a["accepted"]
            cc["chain"] += a["chain"]
            cc[f"first_{a['label']}"] += 1
        return c
    pa, ps = prompt_counts(all_attempts), prompt_counts(parent_attempts)
    pp_rows = pp_bad = 0
    pp_dis = []
    for r in comparison["per_prompt"]:
        pp_rows += 1
        key = (r["cell"], r["prompt"])
        for k in ("open", "finished", "solved", "chain", "first_none", "first_other", "first_useful", "first_opposite"):
            for pref, src in (("strict", ps), ("any", pa)):
                theirs = r.get(f"{pref}_{k}", 0)
                mine = src[key][k]
                if mine != theirs:
                    pp_bad += 1
                    pp_dis.append({"cell": r["cell"], "prompt": r["prompt"], "key": f"{pref}_{k}", "reviewer": mine, "executor": theirs})
    per_prompt_rep = {"rows": pp_rows, "cells_x_prompts_expected": len(CELLS) * len(panel), "fields_compared_per_row": 16,
                      "disagreeing_fields": pp_bad, "disagreements": pp_dis[:500]}

    # ---- groups.jsonl (this run): per-prompt counts and the choice scores
    g_rows = g_bad = 0
    g_dis = []
    gmap = {"none": "first_none", "other": "first_other", "useful": "first_useful", "opposite": "first_opposite",
            "opens": "open", "finished": "finished", "solves": "solved", "chains": "chain"}
    for cell in CELLS:
        ch = choices_by_prompt(RUN, cell)
        xmine = collections.defaultdict(collections.Counter)
        for a in all_attempts:
            if a["cell"] == cell:
                xmine[a["name"]][f"solves_{a['label']}"] += a["accepted"]
                xmine[a["name"]][f"chains_{a['label']}"] += a["chain"]
        for grow in read_jsonl(f"{RUN}/{cell}/groups.jsonl"):
            for name, pr in grow["problems"].items():
                g_rows += 1
                mine_c = pa[(cell, name)]
                for ek, mk in gmap.items():
                    if pr.get(ek, 0) != mine_c[mk]:
                        g_bad += 1
                        g_dis.append({"cell": cell, "prompt": name, "key": ek, "reviewer": mine_c[mk], "executor": pr.get(ek, 0)})
                for lab in ("useful", "opposite", "other", "none"):
                    for what in ("solves", "chains"):
                        ek = f"{what}_{lab}"
                        if pr.get(ek, 0) != xmine[name][ek]:
                            g_bad += 1
                            g_dis.append({"cell": cell, "prompt": name, "key": ek, "reviewer": xmine[name][ek], "executor": pr.get(ek, 0)})
                c = ch[name]
                if not (near(pr.get("q"), c["q"]) and pr.get("logp") == c["logp"] and pr.get("useful_index") == c["useful_index"]):
                    g_bad += 1
                    g_dis.append({"cell": cell, "prompt": name, "key": "choices", "reviewer": c, "executor": {k: pr.get(k) for k in ("q", "logp", "useful_index")}})
    groups_rep = {"problem_rows": g_rows, "expected": len(CELLS) * len(panel), "disagreeing_fields": g_bad, "disagreements": g_dis[:500]}

    # ---- per-attempt executor labels (attempts.jsonl fields first_choice / intended_chain / first_action_ok / declared)
    dis = collections.defaultdict(list)
    reasons = collections.Counter()
    for a in all_attempts:
        ex = a["exec"]
        if ex["first_choice"] != a["label"]:
            dis[f"first_choice: reviewer={a['label']} executor={ex['first_choice']}"].append(f"{a['cell']}:{a['aid']}")
            reasons[f"reviewer={a['label']} executor={ex['first_choice']} by_refs={a['by_refs']} reason={a['reason']}"] += 1
        if bool(ex["intended_chain"]) != a["chain"]:
            dis[f"intended_chain: reviewer={a['chain']} executor={ex['intended_chain']}"].append(f"{a['cell']}:{a['aid']}")
        if ex["first_action_ok"] is not None and bool(ex["first_action_ok"]) != a["first_ok"]:
            dis[f"first_action_ok: reviewer={a['first_ok']} executor={ex['first_action_ok']}"].append(f"{a['cell']}:{a['aid']}")
        if a["finished"] and ex["declared"] is not None and a["declared_mine"] is not None and ex["declared"] != a["declared_mine"]:
            dis["declared order differs"].append(f"{a['cell']}:{a['aid']}")
    pdis = collections.defaultdict(list)
    for a in parent_attempts:
        ex = a["exec"]
        if ex["first_choice"] != a["label"]:
            pdis[f"first_choice: reviewer={a['label']} executor={ex['first_choice']}"].append(f"{a['cell']}:{a['aid']}")
        if bool(ex["intended_chain"]) != a["chain"]:
            pdis[f"intended_chain: reviewer={a['chain']} executor={ex['intended_chain']}"].append(f"{a['cell']}:{a['aid']}")

    n_agree = sum(1 for r in rows if r["agree"] is True)
    n_dis = sum(1 for r in rows if r["agree"] is False)
    return {
        "opened": ["summary.json", "comparison.json", "s*/*/groups.jsonl", "attempts.jsonl label fields first_choice/intended_chain/first_action_ok/declared"],
        "n_quantities_compared": n_agree + n_dis, "n_agree": n_agree, "n_disagree": n_dis,
        "disagreements": [r for r in rows if r["agree"] is False],
        "not_recounted": [r["quantity"] for r in rows if r["agree"] is None],
        "largest_abs_diff": max((r for r in rows if r["abs_diff"] is not None), key=lambda r: r["abs_diff"], default=None),
        "rows": rows,
        "arm_mean_intervals": arm_ci,
        "extra_contrasts": {k: {m: v[m] for m in EXTRA} for k, v in contr.items()},
        "per_prompt": per_prompt_rep,
        "groups_jsonl": groups_rep,
        "per_attempt_labels": {"total_attempts": len(all_attempts),
                               "disagreement_total": int(sum(len(v) for v in dis.values())),
                               "by_kind": {k: {"n": len(v), "attempt_ids": v} for k, v in sorted(dis.items())},
                               "first_choice_reasons": dict(reasons.most_common())},
        "parent_per_attempt_labels": {"total_attempts": len(parent_attempts),
                                      "disagreement_total": int(sum(len(v) for v in pdis.values())),
                                      "by_kind": {k: {"n": len(v), "attempt_ids": v[:200]} for k, v in sorted(pdis.items())}},
    }


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "counts"
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/recount.json"
    if phase == "counts":
        result, atts, rates, patts = compute(with_lean=True)
        with open(path, "w") as f:
            json.dump(result, f, indent=1, ensure_ascii=False, default=float)
        log("wrote", path)
    elif phase == "agreement":
        on_disk = read_json(path)
        result, atts, rates, patts = compute(with_lean=False)
        same = strip_volatile(result) == strip_volatile(on_disk)
        log("recomputed counts identical to recount.json:", same)
        rep = agreement(result, atts, patts, rates)
        rep["recomputed_counts_identical"] = same
        rep["written"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        on_disk["agreement"] = rep
        with open(path, "w") as f:
            json.dump(on_disk, f, indent=1, ensure_ascii=False, default=float)
        log(f"agreement: {rep['n_agree']} agree, {rep['n_disagree']} disagree; per-attempt label disagreements {rep['per_attempt_labels']['disagreement_total']}; per_prompt fields off {rep['per_prompt']['disagreeing_fields']}; groups.jsonl fields off {rep['groups_jsonl']['disagreeing_fields']}")
        log("wrote", path)
    else:
        raise SystemExit("phase must be counts or agreement")


if __name__ == "__main__":
    main()
