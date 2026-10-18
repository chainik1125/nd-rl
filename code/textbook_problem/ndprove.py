#!/usr/bin/env python3
"""Goal-directed natural-deduction proof search in the fork's token format, judged by Lean 4 only.

Written 2026-10-17 for the batch 4 rows that the fork's minlen search (bound 40 lines, 300 / 1,800 s)
could not prove. It searches backward from the goal with the fork's rules (ANDI, ANDE1/2, IMPI, IMPE,
ORI1/2, ORE, NEGI, NEGE, BOTE, DN, R), by iterative deepening on the number of proof lines, memoised on
(available formulas, goal). Classical steps (assume the negated goal, derive F, NEGI, DN) come last.
The proof tree is linearised with scope-aware reuse of lines, rendered through the pinned lean_seq and
checked by Lean (lean.py). The retired ND verifier is not imported.

    cd code && uv run python textbook_problem/ndprove.py --prompt "THM SEQ ( P v ( ~ P ) ) PRF"
    cd code && uv run python textbook_problem/ndprove.py --inp IN.jsonl --out OUT.jsonl --secs 300 --procs 6
"""

import argparse
import collections
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lean  # noqa: E402

BOT = ("bot",)
BIN = {"&": "and", "v": "or", ">": "imp"}
SYM = {"and": "&", "or": "v", "imp": ">"}
MAX_LINES = 64


# ----------------------------------------------------------------------------------------- formulas
def parse_formula(toks, i):
    t = toks[i]
    if t == "(":
        if toks[i + 1] == "~":
            a, j = parse_formula(toks, i + 2)
            assert toks[j] == ")", toks
            return ("not", a), j + 1
        a, j = parse_formula(toks, i + 1)
        op = BIN[toks[j]]
        b, k = parse_formula(toks, j + 1)
        assert toks[k] == ")", toks
        return (op, a, b), k + 1
    if t == "F":
        return BOT, i + 1
    assert t in ("P", "Q", "R", "S"), t
    return ("atom", t), i + 1


def parse_prompt(prompt):
    toks = prompt.split()
    assert toks[0] == "THM" and toks[-1] == "PRF", prompt
    i, prem = 1, []
    if toks[1] != "SEQ":
        while True:
            f, i = parse_formula(toks, i)
            prem.append(f)
            if toks[i] == ",":
                i += 1
                continue
            break
    assert toks[i] == "SEQ", prompt
    goal, i = parse_formula(toks, i + 1)
    assert toks[i] == "PRF", prompt
    return prem, goal


def tokens(f):
    if f[0] == "atom":
        return f[1]
    if f == BOT:
        return "F"
    if f[0] == "not":
        return f"( ~ {tokens(f[1])} )"
    return f"( {tokens(f[1])} {SYM[f[0]]} {tokens(f[2])} )"


def NOT(a):
    return ("not", a)


def reach(f, goal):
    """Whether eliminations alone (ANDE, IMPE, DN, NEGE, BOTE) can lead from f to goal."""
    if f == goal or f == BOT:
        return True
    if f[0] == "and":
        return reach(f[1], goal) or reach(f[2], goal)
    if f[0] == "imp":
        return reach(f[2], goal)
    if f[0] == "not":
        return goal == BOT or (f[1][0] == "not" and reach(f[1][1], goal))
    return f[0] == "or"  # a derived disjunction can be case-split for any goal


# ------------------------------------------------------------------------------------- proof trees
# ('hyp', f): a formula available in scope. ('line', f, rule, args): args are trees for the cited
# lines, or ('box', assumption, body) for IMPI / NEGI / ORE.
def cost(t):
    if t[0] == "hyp":
        return 0
    if t[0] == "box":
        return 1 + cost(t[2]) + (1 if t[2][0] == "hyp" else 0)
    return 1 + sum(cost(a) for a in t[3])


def top_formulas(t):
    """Formulas of the lines a tree emits in the current scope (not inside its boxes); once emitted they
    can be cited by later subproofs in the same scope, so a sibling search may treat them as available."""
    if t[0] != "line":
        return set()
    out = {t[1]}
    for a in t[3]:
        out |= top_formulas(a)
    return out


class Timeout(Exception):
    pass


class Prover:
    def __init__(self, deadline, lem=False):
        self.deadline = deadline
        self.lem = lem
        self.memo = {}  # (ctx, goal) -> [largest failed budget, best tree or None]
        self.stack = set()
        self.ncuts = 0
        self.closure_memo = {}
        self.nodes = 0

    def closure(self, ctx):
        """formula -> cheapest tree, for everything reachable from ctx by ANDE1/2, DN, IMPE with an
        available antecedent, and NEGE with both sides available."""
        der = self.closure_memo.get(ctx)
        if der is not None:
            return der
        der = {f: ("hyp", f) for f in ctx}
        changed = True
        while changed:
            changed = False
            for f, t in list(der.items()):
                new = []
                if f[0] == "and":
                    new.append((f[1], ("line", f[1], "ANDE1", [t])))
                    new.append((f[2], ("line", f[2], "ANDE2", [t])))
                elif f[0] == "not":
                    if f[1][0] == "not":
                        new.append((f[1][1], ("line", f[1][1], "DN", [t])))
                    if f[1] in der:
                        new.append((BOT, ("line", BOT, "NEGE", [der[f[1]], t])))
                elif f[0] == "imp" and f[1] in der:
                    new.append((f[2], ("line", f[2], "IMPE", [t, der[f[1]]])))
                for g, tg in new:
                    if g not in der or cost(tg) < cost(der[g]):
                        der[g] = tg
                        changed = True
        self.closure_memo[ctx] = der
        return der

    def prove(self, ctx, goal, budget):
        if time.time() > self.deadline:
            raise Timeout
        self.nodes += 1
        der = self.closure(ctx)
        if goal in der and cost(der[goal]) <= budget:
            return der[goal]
        if BOT in der and goal != BOT and cost(der[BOT]) + 1 <= budget:
            return ("line", goal, "BOTE", [der[BOT]])
        if budget <= 0:
            return None
        key = (ctx, goal)
        m = self.memo.get(key)
        if m is not None:
            if m[1] is not None and cost(m[1]) <= budget:
                return m[1]
            if budget <= m[0]:
                return None
        if key in self.stack:
            self.ncuts += 1
            return None
        self.stack.add(key)
        cuts0 = self.ncuts
        try:
            tree = self._search(ctx, goal, budget, der)
        finally:
            self.stack.discard(key)
        if tree is not None:
            assert cost(tree) <= budget, (cost(tree), budget)
            if m is None:
                self.memo[key] = [-1, tree]
            elif m[1] is None or cost(tree) < cost(m[1]):
                m[1] = tree
        elif self.ncuts == cuts0:
            if m is None:
                self.memo[key] = [budget, None]
            else:
                m[0] = max(m[0], budget)
        return tree

    def box(self, ctx, assumption, concl, budget):
        if budget < 2:
            return None
        body = self.prove(ctx | {assumption}, concl, budget - 1)
        if body is None:
            return None
        b = ("box", assumption, body)
        return b if cost(b) <= budget else None

    def use(self, t, goal, ctx, budget):
        """A tree t deriving f -> a tree deriving goal by eliminations from f, within budget."""
        f = t[1]
        if cost(t) > budget:
            return None
        if f == goal:
            return t
        if f == BOT:
            return ("line", goal, "BOTE", [t]) if cost(t) + 1 <= budget else None
        if f[0] == "and":
            for k, rule in ((1, "ANDE1"), (2, "ANDE2")):
                if reach(f[k], goal):
                    r = self.use(("line", f[k], rule, [t]), goal, ctx, budget)
                    if r is not None:
                        return r
        elif f[0] == "imp" and reach(f[2], goal):
            der = self.closure(ctx)
            a = der.get(f[1])
            if a is None or cost(a) > budget - cost(t) - 1:
                a = self.prove(ctx, f[1], budget - cost(t) - 1)
            if a is not None:
                return self.use(("line", f[2], "IMPE", [t, a]), goal, ctx, budget)
        elif f[0] == "or" and f[1] not in ctx and f[2] not in ctx:
            b1 = self.box(ctx, f[1], goal, budget - 1 - cost(t))
            if b1 is not None:
                b2 = self.box(ctx, f[2], goal, budget - 1 - cost(t) - cost(b1))
                if b2 is not None:
                    return ("line", goal, "ORE", [t, b1, b2])
        elif f[0] == "not":
            if f[1][0] == "not" and reach(f[1][1], goal):
                r = self.use(("line", f[1][1], "DN", [t]), goal, ctx, budget)
                if r is not None:
                    return r
            if goal == BOT:
                a = self.prove(ctx, f[1], budget - cost(t) - 1)
                if a is not None:
                    return ("line", BOT, "NEGE", [a, t])
        return None

    def _search(self, ctx, goal, budget, der):
        op = goal[0]
        if op == "and":
            # prove one conjunct, then the other with the first's lines available (either order)
            best = None
            for first, second in ((1, 2), (2, 1)):
                a = self.prove(ctx, goal[first], budget - 1)
                if a is None:
                    continue
                b = self.prove(ctx | top_formulas(a), goal[second], budget - 1 - cost(a))
                if b is None:
                    continue
                # args in ANDI's citation order; the 5th element says to build (emit) a before b
                t = ("line", goal, "ANDI", [a, b], (0, 1)) if first == 1 else ("line", goal, "ANDI", [b, a], (1, 0))
                if best is None or cost(t) < cost(best):
                    best = t
                    budget = cost(t) - 1  # only a strictly shorter proof in the other order is of interest
            if best is not None:
                return best
        elif op == "imp":
            bx = self.box(ctx, goal[1], goal[2], budget - 1)
            if bx is not None:
                return ("line", goal, "IMPI", [bx])
        elif op == "not":
            bx = self.box(ctx, goal[1], BOT, budget - 1)
            if bx is not None:
                return ("line", goal, "NEGI", [bx])
        elif op == "or":
            for k, rule in ((1, "ORI1"), (2, "ORI2")):
                a = self.prove(ctx, goal[k], budget - 1)
                if a is not None:
                    return ("line", goal, rule, [a])
        # eliminations from implications and negations whose consequent can reach the goal
        cands = []
        for f, t in der.items():
            if f[0] == "imp" and f[1] not in der and reach(f[2], goal):
                cands.append((0 if f[2] == goal else 1, cost(t), tokens(f), f, t))
            elif f[0] == "not" and f[1] not in der and goal == BOT:
                cands.append((2, cost(t), tokens(f), f, t))
        for _, _, _, f, t in sorted(cands):
            r = self.use(t, goal, ctx, budget)
            if r is not None:
                return r
        # case split on an available disjunction
        ors = sorted(
            ((cost(t), tokens(f), f, t) for f, t in der.items() if f[0] == "or" and f[1] not in ctx and f[2] not in ctx)
        )
        for _, _, f, t in ors:
            b1 = self.box(ctx, f[1], goal, budget - 1 - cost(t))
            if b1 is None:
                continue
            b2 = self.box(ctx, f[2], goal, budget - 1 - cost(t) - cost(b1))
            if b2 is None:
                continue
            return ("line", goal, "ORE", [t, b1, b2])
        # classical: assume the negated goal, derive F; if the negated goal is already available,
        # derive F directly and close with BOTE
        if goal != BOT and op in ("atom", "or"):
            if NOT(goal) not in der:
                bx = self.box(ctx, NOT(goal), BOT, budget - 2)
                if bx is not None:
                    return ("line", goal, "DN", [("line", NOT(NOT(goal)), "NEGI", [bx])])
            else:
                b = self.prove(ctx, BOT, budget - 1)
                if b is not None:
                    return ("line", goal, "BOTE", [b])
        # excluded middle on an undecided atom of the goal, then a case split (9 lines for p v ~p);
        # last resort, and only when the budget could hold it
        if self.lem and budget >= 12:
            for p in sorted(atoms(goal) | {a for f in ctx for a in atoms(f)}):
                if p in der or NOT(p) in der:
                    continue
                lem = lem_tree(p)
                b1 = self.box(ctx, p, goal, budget - 10)
                if b1 is None:
                    continue
                b2 = self.box(ctx, NOT(p), goal, budget - 10 - cost(b1))
                if b2 is None:
                    continue
                return ("line", goal, "ORE", [lem, b1, b2])
        return None


def atoms(f):
    if f[0] == "atom":
        return {f}
    return set().union(*(atoms(x) for x in f[1:])) if len(f) > 1 else set()


def lem_tree(p):
    """The 9-line proof of p v ~p: assume its negation, derive ~p, then F, NEGI, DN."""
    d = ("or", p, NOT(p))
    nd = NOT(d)
    inner = ("box", p, ("line", BOT, "NEGE", [("line", d, "ORI1", [("hyp", p)]), ("hyp", nd)]))
    outer = ("box", nd, ("line", BOT, "NEGE", [("line", d, "ORI2", [("line", NOT(p), "NEGI", [inner])]), ("hyp", nd)]))
    return ("line", d, "DN", [("line", NOT(nd), "NEGI", [outer])])


# ------------------------------------------------------------------------------------- linearise
def emit(tree, prem):
    """Proof tree -> ND proof text. Lines are reused within their scope (a formula already derived in an
    open box, or above, is cited rather than derived again)."""
    lines = []
    scopes = [{}]

    def lookup(f):
        for s in reversed(scopes):
            if f in s:
                return s[f]
        return None

    def add(depth, f, rule, refs):
        idx = len(lines) + 1
        lines.append((idx, depth, f, rule, tuple(refs)))
        scopes[-1][f] = idx
        return idx

    def build(t, depth):
        if t[0] == "hyp":
            i = lookup(t[1])
            assert i is not None, t
            return i
        f, rule, args = t[1], t[2], t[3]
        i = lookup(f)
        if i is not None:
            return i
        order = t[4] if len(t) > 4 else range(len(args))  # build order may differ from citation order
        built = [None] * len(args)
        for k in order:
            built[k] = build_box(args[k], depth) if args[k][0] == "box" else [build(args[k], depth)]
        refs = [r for b in built for r in b]
        return add(depth, f, rule, refs)

    def build_box(b, depth):
        scopes.append({})
        a_idx = add(depth + 1, b[1], "AS", [])
        e_idx = build(b[2], depth + 1)
        if e_idx <= a_idx:
            e_idx = add(depth + 1, b[2][1], "R", [e_idx])
        scopes.pop()
        return [a_idx, e_idx]

    for p in prem:
        add(0, p, "PR", [])
    last = build(tree, 0)
    if last != len(lines):
        add(0, tree[1], "R", [last])
    out = []
    for idx, depth, f, rule, refs in lines:
        out.append(f"N{idx} {'| ' * depth}{tokens(f)} : {rule}{''.join(f' N{r}' for r in refs)} ;")
    return " ".join(out) + " QED", len(lines)


def features(proof):
    """Rule counts, box count and depth, and three shape patterns, from the proof text."""
    rules = collections.Counter()
    depth = 0
    lines = {}
    for ln in proof.replace(" QED", "").split(" ; "):
        toks = ln.strip(" ;").split()
        idx = int(toks[0][1:])
        d = 0
        while toks[1 + d] == "|":
            d += 1
        depth = max(depth, d)
        rule = toks[toks.index(":") + 1]
        refs = [int(x[1:]) for x in toks[toks.index(":") + 2 :]]
        lines[idx] = (d, " ".join(toks[1 + d : toks.index(":")]), rule, refs)
        rules[rule] += 1
    derived_ore = any(r == "ORE" and lines[refs[0]][2] != "PR" for _, _, r, refs in lines.values())
    reductio = False
    for d, f, rule, refs in lines.values():
        if rule == "DN":
            src = lines[refs[0]]
            if src[2] == "NEGI" and lines[src[3][0]][1] == f"( ~ {f} )":
                reductio = True
    return {
        "rules": dict(sorted(rules.items())),
        "rule_set": sorted(r for r in rules if r not in ("PR", "AS")),
        "n_boxes": rules["AS"],
        "max_box_depth": depth,
        "patterns": sorted(k for k, v in {"reductio": reductio, "derived_ore": derived_ore, "depth3": depth >= 3}.items() if v),
    }


# ---------------------------------------------------------------------------------------- driver
def search(prompt, secs, max_lines=MAX_LINES, step=3, lem=False):
    """-> dict(proof, n_lines, budget, nodes, secs, timeout). Not yet Lean-checked."""
    prem, goal = parse_prompt(prompt)
    ctx = frozenset(prem)
    t0 = time.time()
    P = Prover(t0 + secs, lem=lem)
    best = None
    try:
        for budget in range(step, max_lines - len(prem) + 1, step):
            tree = P.prove(ctx, goal, budget)
            if tree is not None:
                proof, n = emit(tree, prem)
                best = {"proof": proof, "n_lines": n, "budget": budget}
                break
    except Timeout:
        pass
    return {
        **(best or {"proof": None, "n_lines": None, "budget": None}),
        "nodes": P.nodes,
        "secs": round(time.time() - t0, 2),
        "timeout": best is None,
    }


def work(args):
    prompt, secs, max_lines, step, lem = args
    try:
        r = search(prompt, secs, max_lines, step, lem)
    except Exception as e:  # noqa: BLE001  (a bug in the search must not kill the pool)
        return {"proof": None, "n_lines": None, "budget": None, "nodes": None, "secs": None, "timeout": None, "lean_ok": None, "error": repr(e)}
    if r["proof"] is not None and r["n_lines"] <= MAX_LINES:
        r["lean_ok"] = lean.check([(prompt, r["proof"])], workers=1)[0]
    else:
        r["lean_ok"] = None
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt")
    ap.add_argument("--inp")
    ap.add_argument("--out")
    ap.add_argument("--secs", type=float, default=300)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--max-lines", type=int, default=MAX_LINES, help="search bound; proofs over 64 lines are never Lean-checked")
    ap.add_argument("--step", type=int, default=3, help="iterative-deepening step in lines (1 = exact minimum of the search's tree cost)")
    ap.add_argument("--lem", action="store_true", help="also try excluded-middle case splits on atoms (slower)")
    ap.add_argument("--only-unproved", action="store_true", help="skip rows that already have reference_proof")
    args = ap.parse_args()
    if args.prompt:
        r = work((args.prompt, args.secs, args.max_lines, args.step, args.lem))
        print(json.dumps(r, indent=1))
        return
    with open(args.inp) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.only_unproved:
        rows = [r for r in rows if not r.get("reference_proof")]
    t0 = time.time()
    jobs = [(r["prompt"], args.secs, args.max_lines, args.step, args.lem) for r in rows]
    results = []
    with ProcessPoolExecutor(args.procs) as ex:
        for i, (r, res) in enumerate(zip(rows, ex.map(work, jobs), strict=True), 1):
            results.append(res)
            print(f"{i}/{len(rows)} {r.get('name', '')} n={res['n_lines']} lean={res['lean_ok']} nodes={res['nodes']} {res['secs']}s", flush=True)
            with open(args.out, "a") as fo:
                fo.write(json.dumps({"name": r.get("name"), "prompt": r["prompt"], **res}, ensure_ascii=False) + "\n")
    print(json.dumps({
        "n": len(rows),
        "found": sum(r["proof"] is not None for r in results),
        "lean_ok": sum(bool(r["lean_ok"]) for r in results),
        "wall_secs": round(time.time() - t0, 1),
        "lean": lean.lean_check.find_lean(),
    }, indent=1))


if __name__ == "__main__":
    main()
