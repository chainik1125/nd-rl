#!/usr/bin/env python
"""
recount.py -- independent recount of the chain-recovery panel readouts
(nd-rl, workstream strategy-decomposition, experiment chain-recovery,
session cr-k12drop-1).

Written 2026-11-30 by the independent reviewer (agent:claude).  The `count`
phase was written and run to completion BEFORE any of the executor's scoring
or reporting code (code/strategy-decomposition/score.py, proof_methods.py,
panel_report.py, run_chain.py, summarize_session.py), any *.summary.json,
recovery*.json, status.md or results.md was opened.  The `agree` phase was
added afterwards and is the only part of this file that reads the executor's
panel_*.summary.json files.

Standard library only (numpy is used for the bootstrap when importable; a pure
Python fallback is used otherwise).

Inputs (all local, already pulled):
  ROOT   ~/.cache/nd-rl/chain-recovery/cr-k12drop-1/{s0,s1,s2,s0-replay,s1-replay,s2-replay}
         panel_<arm>_s<seed>_r<round>.jsonl            32,768 attempts (one per line)
         panel_<arm>_s<seed>_r<round>.jsonl.lean.json  Lean verdicts keyed by 0-based line index
         ckpts/*.pt (+ .args.json, .upload.json), ladder/cr_T1_holdout_s<seed>/round_<r>[.assumed].json
  PANEL  experiments/strategy-decomposition/chain-recovery/artifacts/k12-drop-s0/panel.jsonl (256 problems)
  CTRL   .../artifacts/k12-drop-s0/pod-bundle/inputs/control/ (Dan's control checkpoints, if present)

Commands used (zsh, absolute paths, never bare python3):
  PY=/Users/cyu/Desktop/github/nd-rl/code/.venv/bin/python
  REV=/Users/cyu/Desktop/github/nd-rl/experiments/strategy-decomposition/chain-recovery/review
  $PY $REV/recount.py selftest
  $PY $REV/recount.py count --out $REV/recount.json --cache <scratch>/rows.pkl --procs 6
  $PY $REV/recount.py agree --out $REV/recount.json --cache <scratch>/rows.pkl

Registered definition implemented here (proposal.md, "Recovery measurement";
decomposition.md, "What the Apply -> Apply holdout removes"):
  * An application is a Lean line `have nX : F := nA nB` whose function nA has
    an implication formula `( A -> B )`.  A two-name line whose function has a
    negation formula `( not A )` (result `False`) is negation elimination, which
    belongs to the Contradiction family, not to Apply.
  * Reiterations `have nX : F := nY` are followed to their source.  Premise
    reiterations `have nX : F := hN`, lambda binders (case hypotheses and
    conditional-proof assumptions) and premises are leaves.
  * An Apply -> Apply citation is an application whose function or argument
    resolves (through reiterations) to the result of another application.
    Role "function" when the earlier result is the function (curried
    application), "argument" when it is the argument (forward chaining).
  * A sample scores 1 when Lean accepted it AND at least one such citation lies
    on a dependency path to the final `exact`.  A citation inside an Or.elim
    branch or a `fun` block counts when the block's own `exact` depends on it
    and the block's result is itself on the conclusion path.  A citation in an
    unused line does not count.  Several qualifying citations earn one success.
  * Classes for accepted proofs: "argument only", "function only", "both",
    "neither".  Every non-accepted attempt (rejected, parsefail, end != done)
    is "failed".
  * Per problem (128 attempts): strategy_rate = qualifying / 128,
    solve_rate = accepted / 128, pass_at_k = 1 if any accepted.  Pooled rates
    are means over the 256 problems; stratum rates are means over the 128
    problems of each reference stratum (the attempt's `schema` field, checked
    against the panel's `stratum`).
  * Lean alone decides acceptance.  The `nd` field (the sampler's own ND
    certificate) is parsed as a SECOND OPINION only and never as a verdict.

Lean grammar accepted by the parser (whitespace-tokenised text):
  BLOCK   := (LINE ';')* 'exact' ARG
  LINE    := 'have' NAME ':' FORMULA ':=' TERM
  TERM    := NAME | HNAME                          reiteration / premise
           | NAME NAME                             application (IMPE) or negation elimination (NEGE)
           | 'Or.inl' NAME | 'Or.inr' NAME         disjunction introduction
           | '⟨' NAME ',' NAME '⟩'                 conjunction introduction
           | NAME'.1' | NAME'.2'                   projections
           | NAME'.elim'                           ex falso (BOTE)
           | 'Classical.byContradiction' '(' 'fun' 'hh' '=>' NAME 'hh' ')'   double negation (DN)
           | '(' 'fun' '(' NAME ':' FORMULA ')' '=>' 'by' BLOCK ')'          conditional proof / NEGI
           | 'Or.elim' NAME '(' 'fun' '(' NAME ':' FORMULA ')' '=>' 'by' BLOCK ')' '(' ... ')'   cases
  ARG     := NAME | '(' NAME ':' FORMULA ')'
Each `fun` block opens a new scope whose binder shadows outer names; `have`
inside a block binds in that scope only.  Anything else is reported as an
unclassified construct (class "unparsed", counted separately, never scored).
"""
import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

REPO = '/Users/cyu/Desktop/github/nd-rl'
ROOT_DEFAULT = os.path.expanduser('~/.cache/nd-rl/chain-recovery/cr-k12drop-1')
PANEL_DEFAULT = (REPO + '/experiments/strategy-decomposition/chain-recovery/'
                 'artifacts/k12-drop-s0/panel.jsonl')
CTRL_DEFAULT = (REPO + '/experiments/strategy-decomposition/chain-recovery/'
                'artifacts/k12-drop-s0/pod-bundle/inputs/control')
SEEDS = (0, 1, 2)
ARM_ROUNDS = {'full': list(range(0, 9)), 'holdout': list(range(0, 9)), 'replay': list(range(1, 9))}
K = 128
N_PANEL = 256
STRATA = ('argument only', 'function only')
THRESHOLD_FRACTION = 0.8
BOOT_DRAWS = 2000
BOOT_SEED = 20261130

# per-row class codes (stored in the row cache; one byte per attempt)
C_NOTDONE, C_REJECTED, C_PARSEFAIL, C_NEITHER, C_ARG, C_FN, C_BOTH, C_UNPARSED, C_NOVERDICT = range(9)
CLASS_NAMES = ['not finished', 'rejected', 'parsefail', 'neither', 'argument only',
               'function only', 'both', 'accepted but unparsed', 'finished without verdict']
ACCEPTED_CLASSES = (C_NEITHER, C_ARG, C_FN, C_BOTH, C_UNPARSED)
QUALIFYING_CLASSES = (C_ARG, C_FN, C_BOTH)


def folder_of(arm, seed):
    return 's%d' % seed if arm in ('full', 'holdout') else 's%d-replay' % seed


def readout_key(arm, seed, rnd):
    return '%s_s%d_r%d' % (arm, seed, rnd)


def all_readouts():
    for seed in SEEDS:
        for arm in ('full', 'holdout', 'replay'):
            for rnd in ARM_ROUNDS[arm]:
                yield arm, seed, rnd


# ----------------------------------------------------------------------------
# panel
# ----------------------------------------------------------------------------
ND2LEAN = {'>': '→', '&': '∧', 'v': '∨', '~': '¬'}


def nd_formula_to_lean(tokens):
    return [ND2LEAN.get(t, t) for t in tokens]


def split_top_level_commas(tokens):
    out, cur, depth = [], [], 0
    for t in tokens:
        if t == '(':
            depth += 1
        elif t == ')':
            depth -= 1
        if t == ',' and depth == 0:
            out.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        out.append(cur)
    return out


def load_panel(path):
    rows = [json.loads(l) for l in open(path, encoding='utf-8')]
    if len(rows) != N_PANEL:
        raise SystemExit('panel has %d rows, expected %d' % (len(rows), N_PANEL))
    names = [r['name'] for r in rows]
    if len(set(names)) != N_PANEL:
        raise SystemExit('panel names are not distinct')
    strata = [r['stratum'] for r in rows]
    for s in strata:
        if s not in STRATA:
            raise SystemExit('unexpected stratum %r' % s)
    premises = []
    for r in rows:
        lhs = r['thm'].split(' |- ')[0].split()
        prem = {}
        for j, f in enumerate(split_top_level_commas(lhs)):
            prem['h%d' % (j + 1)] = nd_formula_to_lean(f)
        premises.append(prem)
    return {'names': names, 'index': {n: i for i, n in enumerate(names)},
            'stratum': strata, 'premises': premises,
            'sha256': sha256_file(path)}


# ----------------------------------------------------------------------------
# formulas
# ----------------------------------------------------------------------------
def matching_paren(t, i):
    depth = 0
    for j in range(i, len(t)):
        if t[j] == '(':
            depth += 1
        elif t[j] == ')':
            depth -= 1
            if depth == 0:
                return j
    return -1


def top_connective(toks):
    """'→', '∧', '∨', '¬', 'atom' or None for a whitespace-tokenised formula."""
    t = list(toks)
    while len(t) >= 2 and t[0] == '(' and matching_paren(t, 0) == len(t) - 1:
        t = t[1:-1]
    if len(t) == 1:
        return 'atom'
    if t and t[0] == '¬':
        rest = t[1:]
        if len(rest) == 1 or (rest[0] == '(' and matching_paren(rest, 0) == len(rest) - 1):
            return '¬'
    depth = 0
    for x in t:
        if x == '(':
            depth += 1
        elif x == ')':
            depth -= 1
        elif depth == 0 and x in ('→', '∧', '∨'):
            return x
    return None


# ----------------------------------------------------------------------------
# Lean text parser
# ----------------------------------------------------------------------------
NAME_RE = re.compile(r'n\d+\Z')
PREM_RE = re.compile(r'h\d+\Z')
PROJ_RE = re.compile(r'(n\d+)\.(1|2|elim)\Z')


class ParseError(Exception):
    pass


class Node(object):
    __slots__ = ('kind', 'name', 'formula', 'deps', 'fn', 'arg', 'src')

    def __init__(self, kind, name, formula, deps=(), fn=None, arg=None, src=None):
        self.kind = kind          # premise binder reit premreit app nege ori andi proj bote dn impi ore
        self.name = name
        self.formula = formula    # token list or None
        self.deps = list(deps)    # nodes this node's value depends on
        self.fn = fn
        self.arg = arg
        self.src = src


def resolve(node):
    """Follow reiterations to the producing line."""
    seen = set()
    while node.kind == 'reit' and id(node) not in seen:
        seen.add(id(node))
        node = node.src
    return node


class LeanProof(object):
    def __init__(self, text, premises):
        self.toks = text.split()
        self.premises = premises
        self.diag = Counter()
        self.scopes = [{}]
        self.apps = []        # every application (IMPE) line, used or not
        self.n_lines = 0
        self.i = 0
        self.conclusion = self.parse_block()
        if self.i != len(self.toks):
            raise ParseError('trailing tokens: ' + ' '.join(self.toks[self.i:self.i + 6]))

    # -- token helpers -------------------------------------------------------
    def peek(self, off=0):
        j = self.i + off
        return self.toks[j] if j < len(self.toks) else None

    def next(self):
        if self.i >= len(self.toks):
            raise ParseError('unexpected end of text')
        t = self.toks[self.i]
        self.i += 1
        return t

    def expect(self, tok):
        t = self.next()
        if t != tok:
            raise ParseError('expected %r got %r' % (tok, t))

    def lookup(self, name):
        if NAME_RE.match(name):
            for sc in reversed(self.scopes):
                if name in sc:
                    return sc[name]
            raise ParseError('unbound name %s' % name)
        if PREM_RE.match(name):
            return Node('premise', name, self.premises.get(name))
        raise ParseError('not a name: %r' % name)

    def bind(self, name, node):
        self.scopes[-1][name] = node

    def read_formula_until(self, stop):
        out = []
        while True:
            t = self.peek()
            if t is None:
                raise ParseError('formula ran off the end')
            if t == stop:
                return out
            out.append(self.next())

    def read_binder(self):
        """'(' NAME ':' FORMULA ')' -> (name, formula)"""
        self.expect('(')
        name = self.next()
        if not NAME_RE.match(name):
            raise ParseError('binder name %r' % name)
        self.expect(':')
        form, depth = [], 0
        while True:
            t = self.peek()
            if t is None:
                raise ParseError('binder ran off the end')
            if t == ')' and depth == 0:
                break
            if t == '(':
                depth += 1
            elif t == ')':
                depth -= 1
            form.append(self.next())
        self.expect(')')
        return name, form

    # -- grammar -------------------------------------------------------------
    def parse_block(self):
        while True:
            t = self.peek()
            if t == 'have':
                self.parse_have()
            elif t == 'exact':
                self.next()
                return self.parse_exact_arg()
            else:
                raise ParseError('unexpected %r at block level' % (t,))

    def parse_exact_arg(self):
        if self.peek() == '(':
            name, _form = self.read_binder()   # ascription  ( nX : F )
            self.diag['exact_ascribed'] += 1
            return self.lookup(name)
        name = self.next()
        return self.lookup(name)

    def parse_fun_block(self):
        """'(' 'fun' BINDER '=>' 'by' BLOCK ')' -> (binder node, conclusion node)"""
        self.expect('(')
        self.expect('fun')
        bname, bform = self.read_binder()
        self.expect('=>')
        self.expect('by')
        binder = Node('binder', bname, bform)
        self.scopes.append({bname: binder})
        try:
            concl = self.parse_block()
        finally:
            self.scopes.pop()
        self.expect(')')
        return binder, concl

    def parse_have(self):
        self.expect('have')
        name = self.next()
        if not NAME_RE.match(name):
            raise ParseError('have name %r' % name)
        self.expect(':')
        formula = self.read_formula_until(':=')
        self.expect(':=')
        node = self.parse_term(name, formula)
        self.expect(';')
        self.bind(name, node)
        self.n_lines += 1

    def parse_term(self, name, formula):
        t = self.next()
        if t in ('Or.inl', 'Or.inr'):
            a = self.lookup(self.next())
            self.diag['term_ori'] += 1
            return Node('ori', name, formula, [a])
        if t == '⟨':
            a = self.lookup(self.next())
            self.expect(',')
            b = self.lookup(self.next())
            self.expect('⟩')
            self.diag['term_andi'] += 1
            return Node('andi', name, formula, [a, b])
        if t == 'Classical.byContradiction':
            self.expect('(')
            self.expect('fun')
            self.expect('hh')
            self.expect('=>')
            x, y = self.next(), self.next()
            self.expect(')')
            if y == 'hh' and NAME_RE.match(x):
                a = self.lookup(x)
            elif x == 'hh' and NAME_RE.match(y):
                a = self.lookup(y)
                self.diag['dn_hh_as_function'] += 1
            else:
                raise ParseError('byContradiction body %r %r' % (x, y))
            self.diag['term_dn'] += 1
            return Node('dn', name, formula, [a])
        if t == '(':
            if self.peek() != 'fun':
                raise ParseError('parenthesised term starting %r' % (self.peek(),))
            self.i -= 1
            binder, concl = self.parse_fun_block()
            self.diag['term_impi'] += 1
            return Node('impi', name, formula, [concl])
        if t == 'Or.elim':
            d = self.lookup(self.next())
            _b1, c1 = self.parse_fun_block()
            _b2, c2 = self.parse_fun_block()
            self.diag['term_ore'] += 1
            return Node('ore', name, formula, [d, c1, c2])
        m = PROJ_RE.match(t)
        if m:
            a = self.lookup(m.group(1))
            kind = 'bote' if m.group(2) == 'elim' else 'proj'
            self.diag['term_' + kind] += 1
            return Node(kind, name, formula, [a])
        if NAME_RE.match(t) or PREM_RE.match(t):
            nxt = self.peek()
            if nxt is not None and (NAME_RE.match(nxt) or PREM_RE.match(nxt)):
                second = self.next()
                fn = self.lookup(t)
                arg = self.lookup(second)
                return self.classify_application(name, formula, fn, arg, t, second)
            src = self.lookup(t)
            if src.kind == 'premise':
                self.diag['term_premise_reit'] += 1
                return Node('premreit', name, formula, [src], src=src)
            self.diag['term_reit'] += 1
            return Node('reit', name, formula, [src], src=src)
        raise ParseError('unknown term start %r' % (t,))

    def classify_application(self, name, formula, fn, arg, fname, aname):
        tc = top_connective(fn.formula) if fn.formula else None
        res_false = (formula == ['False'])
        if tc == '→':
            kind = 'app'
        elif tc == '¬':
            kind = 'nege'
        else:
            kind = 'nege' if res_false else 'app'
            self.diag['app_fn_formula_unresolved'] += 1
        if (tc == '→' and res_false) or (tc == '¬' and not res_false):
            self.diag['app_connective_vs_False_conflict'] += 1
        if PREM_RE.match(fname) or PREM_RE.match(aname):
            self.diag['app_uses_premise_directly'] += 1
        if fn.kind == 'binder' and kind == 'app':
            self.diag['app_function_is_binder'] += 1
        node = Node(kind, name, formula, [fn, arg], fn=fn, arg=arg)
        self.diag['term_' + kind] += 1
        if kind == 'app':
            self.apps.append(node)
        return node

    # -- readout -------------------------------------------------------------
    @staticmethod
    def roles_of(app):
        roles = set()
        if resolve(app.fn).kind == 'app':
            roles.add('function')
        if resolve(app.arg).kind == 'app':
            roles.add('argument')
        return roles

    def conclusion_path(self):
        seen, stack, path = set(), [self.conclusion], []
        while stack:
            nd = stack.pop()
            if id(nd) in seen:
                continue
            seen.add(id(nd))
            path.append(nd)
            stack.extend(nd.deps)
        return path

    def readout(self):
        """Roles of Apply -> Apply citations on a dependency path to the conclusion."""
        roles = set()
        for nd in self.conclusion_path():
            if nd.kind == 'app':
                roles |= self.roles_of(nd)
        return roles

    def written_roles(self):
        """Roles of every written Apply -> Apply citation, used or not (exposure-style)."""
        roles = set()
        for a in self.apps:
            roles |= self.roles_of(a)
        return roles


# ----------------------------------------------------------------------------
# ND certificate parser (second opinion only; never a verdict)
# ----------------------------------------------------------------------------
ND_LINE_RE = re.compile(r'(N\d+)((?: \|)*) (.*) : ([A-Z0-9]+)((?: N\d+)*)\Z')


def nd_readout(nd):
    parts = [p.strip() for p in nd.split(';')]
    if not parts or parts[-1] != 'QED':
        raise ParseError('nd: no QED')
    lines, order = {}, []
    for p in parts[:-1]:
        m = ND_LINE_RE.match(p)
        if not m:
            raise ParseError('nd line %r' % p[:40])
        lab, rule, refs = m.group(1), m.group(4), m.group(5).split()
        lines[lab] = (rule, refs)
        order.append(lab)
    if not order:
        raise ParseError('nd: empty')

    def res(lab):
        seen = set()
        while lines[lab][0] == 'R' and lab not in seen:
            seen.add(lab)
            lab = lines[lab][1][0]
        return lab

    roles, seen, stack = set(), set(), [order[-1]]
    while stack:
        lab = stack.pop()
        if lab in seen:
            continue
        seen.add(lab)
        rule, refs = lines[lab]
        if rule == 'IMPE':
            if lines[res(refs[0])][0] == 'IMPE':
                roles.add('function')
            if lines[res(refs[1])][0] == 'IMPE':
                roles.add('argument')
        stack.extend(refs)
    return roles


ROLES_TO_CLASS = {frozenset(): C_NEITHER, frozenset(['argument']): C_ARG,
                  frozenset(['function']): C_FN, frozenset(['argument', 'function']): C_BOTH}


# ----------------------------------------------------------------------------
# one readout
# ----------------------------------------------------------------------------
def sha256_file(path, also_md5=False):
    h = hashlib.sha256()
    m = hashlib.md5() if also_md5 else None
    with open(path, 'rb') as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
            if m:
                m.update(b)
    return (h.hexdigest(), m.hexdigest()) if also_md5 else h.hexdigest()


def process_readout(job):
    root, arm, seed, rnd, panel = job
    key = readout_key(arm, seed, rnd)
    path = os.path.join(root, folder_of(arm, seed), 'panel_%s_s%d_r%d.jsonl' % (arm, seed, rnd))
    t0 = time.time()
    out = {'key': key, 'arm': arm, 'seed': seed, 'round': rnd, 'jsonl': path}
    if not os.path.exists(path) or not os.path.exists(path + '.lean.json'):
        out['error'] = 'missing file'
        return out, None
    lean = json.load(open(path + '.lean.json', encoding='utf-8'))
    verdicts = lean.get('verdicts', {})
    index, strata, premises = panel['index'], panel['stratum'], panel['premises']
    counts = [[0] * 9 for _ in range(N_PANEL)]
    written_unused = [0] * N_PANEL   # accepted, chain written somewhere, none on the conclusion path
    ks = [set() for _ in range(N_PANEL)]
    rowclass = bytearray()
    checks, diag, ends, vcount = Counter(), Counter(), Counter(), Counter()
    nd_disagree, unparsed_examples = [], []
    n_lines = n_finished = 0
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for i, raw in enumerate(f):
            h.update(raw)
            r = json.loads(raw)
            n_lines += 1
            ends[r.get('end')] += 1
            idx = index.get(r.get('name'))
            if idx is None:
                checks['unknown_name'] += 1
                rowclass.append(C_NOTDONE)
                continue
            if r.get('set') != 'panel':
                checks['bad_set'] += 1
            if r.get('schema') != strata[idx]:
                checks['schema_mismatch'] += 1
            if r.get('thm') != idx:
                checks['thm_index_mismatch'] += 1
            ks[idx].add(r.get('k'))
            v = verdicts.get(str(i))
            finished = (r.get('end') == 'done') and bool(r.get('text'))
            if finished:
                n_finished += 1
            if v is not None:
                vcount[v] += 1
            if finished and v is None:
                checks['finished_without_verdict'] += 1
                c = C_NOVERDICT
            elif not finished:
                if v is not None:
                    checks['verdict_for_unfinished'] += 1
                c = C_NOTDONE
            elif v == 'rejected':
                c = C_REJECTED
            elif v == 'parsefail':
                c = C_PARSEFAIL
            elif v == 'accepted':
                try:
                    P = LeanProof(r['text'], premises[idx])
                    roles = P.readout()
                    diag.update(P.diag)
                    diag['accepted_parsed'] += 1
                    c = ROLES_TO_CLASS[frozenset(roles)]
                    if not roles and P.written_roles():
                        written_unused[idx] += 1
                    try:
                        nroles = nd_readout(r.get('nd') or '')
                    except (ParseError, KeyError, IndexError) as e:
                        diag['nd_unparsed'] += 1
                        nroles = None
                    if nroles is not None:
                        if nroles == roles:
                            diag['nd_agree'] += 1
                        else:
                            diag['nd_disagree'] += 1
                            if len(nd_disagree) < 20:
                                nd_disagree.append([i, sorted(roles), sorted(nroles)])
                except ParseError as e:
                    c = C_UNPARSED
                    diag['unparsed: ' + str(e)[:50]] += 1
                    if len(unparsed_examples) < 10:
                        unparsed_examples.append([i, str(e)[:120]])
            else:
                checks['unknown_verdict_value:%r' % (v,)] += 1
                c = C_REJECTED
            counts[idx][c] += 1
            rowclass.append(c)
    sha = h.hexdigest()
    bad_k = [panel['names'][j] for j in range(N_PANEL) if ks[j] != set(range(K))]
    bad_n = [panel['names'][j] for j in range(N_PANEL) if sum(counts[j]) != K]
    data_checks = {
        'n_lines': n_lines,
        'n_lines_is_32768': n_lines == 32768,
        'lean_n_attempts': lean.get('n_attempts'),
        'lean_n_attempts_is_32768': lean.get('n_attempts') == 32768,
        'n_finished_rows': n_finished,
        'lean_n_finished': lean.get('n_finished'),
        'n_verdict_keys': len(verdicts),
        'verdict_keys_cover_exactly_finished': (len(verdicts) == n_finished
                                                and checks['finished_without_verdict'] == 0
                                                and checks['verdict_for_unfinished'] == 0),
        'src_sha256_recorded': lean.get('src_sha256'),
        'src_sha256_recount': sha,
        'src_sha256_match': lean.get('src_sha256') == sha,
        'lean_version': lean.get('lean'),
        'every_problem_has_128_attempts': not bad_n,
        'every_problem_has_k_0_to_127': not bad_k,
        'problems_with_wrong_count': bad_n[:5],
        'problems_with_wrong_k_set': bad_k[:5],
        'unknown_names': checks['unknown_name'],
        'schema_mismatch_rows': checks['schema_mismatch'],
        'thm_index_mismatch_rows': checks['thm_index_mismatch'],
        'bad_set_rows': checks['bad_set'],
        'finished_without_verdict': checks['finished_without_verdict'],
        'verdict_for_unfinished': checks['verdict_for_unfinished'],
        'verdict_values': dict(vcount),
        'end_values': dict(ends),
    }
    data_checks['all_pass'] = all([
        data_checks['n_lines_is_32768'], data_checks['lean_n_attempts_is_32768'],
        data_checks['verdict_keys_cover_exactly_finished'], data_checks['src_sha256_match'],
        data_checks['every_problem_has_128_attempts'], data_checks['every_problem_has_k_0_to_127'],
        checks['unknown_name'] == 0, checks['schema_mismatch'] == 0, checks['bad_set'] == 0,
        all(not k.startswith('unknown_verdict_value') for k in checks),
        set(vcount) <= {'accepted', 'rejected', 'parsefail'},
    ])
    out.update({
        'data_checks': data_checks,
        'class_counts_per_problem': counts,
        'written_unused_per_problem': written_unused,
        'parser_diag': dict(diag),
        'nd_disagreement_examples': nd_disagree,
        'unparsed_examples': unparsed_examples,
        'seconds': round(time.time() - t0, 1),
    })
    return out, bytes(rowclass)


# ----------------------------------------------------------------------------
# rates, endpoints, bootstrap
# ----------------------------------------------------------------------------
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float('nan')


def summarise_readout(ro, panel):
    counts = ro['class_counts_per_problem']
    strat = [sum(c[k] for k in QUALIFYING_CLASSES) for c in counts]
    acc = [sum(c[k] for k in ACCEPTED_CLASSES) for c in counts]
    per_problem = {
        'strategy_count': strat,
        'accepted_count': acc,
        'strategy_rate': [s / K for s in strat],
        'solve_rate': [a / K for a in acc],
    }
    groups = {'pooled': list(range(N_PANEL))}
    for s in STRATA:
        groups[s] = [j for j in range(N_PANEL) if panel['stratum'][j] == s]
    rates = {}
    for g, idxs in groups.items():
        rates[g] = {
            'strategy_rate': mean(strat[j] / K for j in idxs),
            'solve_rate': mean(acc[j] / K for j in idxs),
            'pass_at_k': mean(1.0 if acc[j] > 0 else 0.0 for j in idxs),
            'strategy_pass_at_k': mean(1.0 if strat[j] > 0 else 0.0 for j in idxs),
            'n_problems': len(idxs),
        }
    roles = {}
    for s in STRATA:
        idxs = groups[s]
        tot = [sum(counts[j][k] for j in idxs) for k in range(9)]
        roles[s] = {
            'argument only': tot[C_ARG], 'function only': tot[C_FN], 'both': tot[C_BOTH],
            'neither': tot[C_NEITHER], 'failed': tot[C_NOTDONE] + tot[C_REJECTED] + tot[C_PARSEFAIL] + tot[C_NOVERDICT],
            'accepted but unparsed': tot[C_UNPARSED],
            'failed breakdown': {'not finished': tot[C_NOTDONE], 'rejected': tot[C_REJECTED],
                                 'parsefail': tot[C_PARSEFAIL], 'finished without verdict': tot[C_NOVERDICT]},
            'accepted with written but unused chain': sum(ro['written_unused_per_problem'][j] for j in idxs),
            'n_attempts': sum(tot),
        }
    return {'rates': rates, 'role_counts': roles, 'per_problem': per_problem}


def first_crossing(series, threshold, rounds):
    for r in rounds:
        v = series.get(r)
        if v is not None and v >= threshold:
            return r
    return None


def endpoints_for_seed(seed, summaries):
    def S(arm, r):
        key = readout_key(arm, seed, r)
        return summaries[key]['rates']['pooled']['strategy_rate'] if key in summaries else None

    full = {r: S('full', r) for r in ARM_ROUNDS['full']}
    hold = {r: S('holdout', r) for r in ARM_ROUNDS['holdout']}
    rep = {r: S('replay', r) for r in ARM_ROUNDS['replay']}
    base = full[0]
    thr = THRESHOLD_FRACTION * base
    cross = first_crossing(hold, thr, ARM_ROUNDS['holdout'])
    rounds_at_or_above = [r for r in ARM_ROUNDS['holdout'] if hold[r] is not None and hold[r] >= thr]
    persists = (cross is not None and all(r in rounds_at_or_above for r in ARM_ROUNDS['holdout'] if r > cross))
    rep_cross = first_crossing(rep, thr, ARM_ROUNDS['replay'])
    ep = {
        'seed': seed,
        'full_r0_pooled_strategy_rate': base,
        'threshold_0.8_x_full_r0': thr,
        'full_baseline_below_0.10_uninformative': (base is not None and base < 0.10),
        'holdout_pooled_by_round': hold,
        'full_pooled_by_round': full,
        'replay_pooled_by_round': rep,
        'first_holdout_round_at_or_above_threshold': cross,
        'holdout_rounds_at_or_above_threshold': rounds_at_or_above,
        'crossing_persists_to_round_8': persists,
        'gap_full_minus_holdout_r0': None if base is None or hold[0] is None else full[0] - hold[0],
        'gap_full_minus_holdout_r8': None if full[8] is None or hold[8] is None else full[8] - hold[8],
        'gap_full_minus_holdout_at_crossing': None if cross is None else full[cross] - hold[cross],
        'holdout_minus_replay_r1': None if hold[1] is None or rep[1] is None else hold[1] - rep[1],
        'holdout_minus_replay_r8': None if hold[8] is None or rep[8] is None else hold[8] - rep[8],
        'first_replay_round_at_or_above_threshold': rep_cross,
        'replay_alone_reaches_threshold': rep_cross is not None,
    }
    return ep


def bootstrap_seed(seed, summaries, panel, draws=BOOT_DRAWS, rng_seed=BOOT_SEED):
    """Problem bootstrap: resample 128 problems with replacement within each stratum,
    the same resample applied to every readout of the seed (paired across checkpoints)."""
    idx_by_stratum = [[j for j in range(N_PANEL) if panel['stratum'][j] == s] for s in STRATA]
    series = {}
    for arm in ('full', 'holdout', 'replay'):
        for r in ARM_ROUNDS[arm]:
            key = readout_key(arm, seed, r)
            if key in summaries:
                series[(arm, r)] = summaries[key]['per_problem']['strategy_rate']
    try:
        import numpy as np
        rng = np.random.default_rng(rng_seed + seed)
        M = np.concatenate([rng.choice(np.array(ix), size=(draws, len(ix)), replace=True)
                            for ix in idx_by_stratum], axis=1)
        pooled = {k: np.asarray(v)[M].mean(axis=1) for k, v in series.items()}
        to_list = lambda a: [float(x) for x in a]
    except ImportError:
        import random
        rnd = random.Random(rng_seed + seed)
        M = [[rnd.choice(ix) for ix in idx_by_stratum for _ in range(len(ix))] for _ in range(draws)]
        pooled = {k: [mean(v[j] for j in row) for row in M] for k, v in series.items()}
        to_list = list

    def pct(a, q):
        a = sorted(a)
        pos = (len(a) - 1) * q
        lo, hi = int(pos), min(int(pos) + 1, len(a) - 1)
        return a[lo] + (a[hi] - a[lo]) * (pos - lo)

    def ci(a):
        a = to_list(a)
        return {'point_from_draws_mean': mean(a), 'ci95': [pct(a, 0.025), pct(a, 0.975)]}

    out = {'draws': draws, 'rng_seed': rng_seed + seed, 'paired': True,
           'resampling': 'problems with replacement within each reference stratum, same draw for all readouts of the seed'}
    f0, h0 = pooled[('full', 0)], pooled[('holdout', 0)]
    out['gap_full_minus_holdout_r0'] = ci([a - b for a, b in zip(to_list(f0), to_list(h0))])
    if ('full', 8) in pooled and ('holdout', 8) in pooled:
        out['gap_full_minus_holdout_r8'] = ci([a - b for a, b in zip(to_list(pooled[('full', 8)]), to_list(pooled[('holdout', 8)]))])
    if ('holdout', 8) in pooled and ('replay', 8) in pooled:
        out['holdout_minus_replay_r8'] = ci([a - b for a, b in zip(to_list(pooled[('holdout', 8)]), to_list(pooled[('replay', 8)]))])
    if ('holdout', 1) in pooled and ('replay', 1) in pooled:
        out['holdout_minus_replay_r1'] = ci([a - b for a, b in zip(to_list(pooled[('holdout', 1)]), to_list(pooled[('replay', 1)]))])
    # crossing round recomputed per replicate
    thr = [THRESHOLD_FRACTION * x for x in to_list(f0)]
    hold = {r: to_list(pooled[('holdout', r)]) for r in ARM_ROUNDS['holdout'] if ('holdout', r) in pooled}
    rep = {r: to_list(pooled[('replay', r)]) for r in ARM_ROUNDS['replay'] if ('replay', r) in pooled}
    cross_hist, rep_hist = Counter(), Counter()
    for b in range(draws):
        c = first_crossing({r: hold[r][b] for r in hold}, thr[b], ARM_ROUNDS['holdout'])
        cross_hist['never' if c is None else str(c)] += 1
        c = first_crossing({r: rep[r][b] for r in rep}, thr[b], ARM_ROUNDS['replay'])
        rep_hist['never' if c is None else str(c)] += 1
    out['first_holdout_crossing_round_distribution'] = dict(cross_hist)
    out['first_replay_crossing_round_distribution'] = dict(rep_hist)
    return out


# ----------------------------------------------------------------------------
# provenance (phase 1 part: hashes, sidecars, ladder markers)
# ----------------------------------------------------------------------------
def provenance(root, ctrl_dir):
    out = {'checkpoints': {}, 'ladder_markers': {}, 'control_hash_checks': {}, 'stage1_copy_identical': {}}
    folders = ['s%d' % s for s in SEEDS] + ['s%d-replay' % s for s in SEEDS]
    for fd in folders:
        ck = os.path.join(root, fd, 'ckpts')
        if not os.path.isdir(ck):
            continue
        for fn in sorted(os.listdir(ck)):
            if not fn.endswith('.pt'):
                continue
            p = os.path.join(ck, fn)
            sha, md5 = sha256_file(p, also_md5=True)
            rec = {'path': p, 'bytes': os.path.getsize(p), 'sha256': sha, 'md5': md5}
            up = p + '.upload.json'
            if os.path.exists(up):
                U = json.load(open(up))
                rec['upload_md5'] = U.get('md5')
                rec['upload_bytes'] = U.get('bytes')
                rec['upload_md5_match'] = (U.get('md5') == md5 and U.get('bytes') == rec['bytes'])
            ar = p + '.args.json'
            if os.path.exists(ar):
                A = json.load(open(ar))
                rec['args'] = {k: A.get(k) for k in ('init', 'data', 'steps', 'best_steps', 'seed', 'lr', 'recs', 'mode', 'recipe', 'cap')}
                rec['args']['utc'] = A.get('_meta', {}).get('utc')
                rec['args']['git_sha'] = A.get('_meta', {}).get('git_sha')
            ex = p + '.exposure.json'
            if os.path.exists(ex):
                E = json.load(open(ex))
                rec['exposure'] = {k: E.get(k) for k in ('updates', 'chain_consumer_presentations',
                                                         'training_rows_with_written_chain', 'training_rows_with_live_chain')}
            out['checkpoints'][fd + '/' + fn] = rec
    if ctrl_dir and os.path.isdir(ctrl_dir):
        for fn in sorted(os.listdir(ctrl_dir)):
            if fn.endswith('.pt'):
                p = os.path.join(ctrl_dir, fn)
                sha, md5 = sha256_file(p, also_md5=True)
                out['checkpoints']['control/' + fn] = {'path': p, 'bytes': os.path.getsize(p), 'sha256': sha, 'md5': md5}
        cj = os.path.join(ctrl_dir, 'control.json')
        if os.path.exists(cj):
            CJ = json.load(open(cj))
            for s, rec in CJ.get('seeds', {}).items():
                exp = {rec['stage1']['file']: rec['stage1']['sha256']}
                for r, rr in rec.get('rounds', {}).items():
                    exp[rr['file']] = rr['sha256']
                for fn, sha in exp.items():
                    got = out['checkpoints'].get('control/' + fn, {}).get('sha256')
                    out['control_hash_checks']['control.json:' + fn] = {'expected': sha, 'got': got, 'match': got == sha}
    for s in SEEDS:
        cfg = os.path.join(root, 's%d' % s, 'config.json')
        if os.path.exists(cfg):
            C = json.load(open(cfg))
            for fn, sha in C.get('control', {}).items():
                got = out['checkpoints'].get('control/' + fn, {}).get('sha256')
                out['control_hash_checks']['s%d/config.json:%s' % (s, fn)] = {'expected': sha, 'got': got, 'match': got == sha}
        a = out['checkpoints'].get('s%d/stage1_holdout_s%d.pt' % (s, s), {}).get('sha256')
        b = out['checkpoints'].get('s%d-replay/stage1_holdout_s%d.pt' % (s, s), {}).get('sha256')
        out['stage1_copy_identical']['s%d' % s] = {'holdout_folder': a, 'replay_folder': b, 'match': a is not None and a == b}
    # ladder markers
    for s in SEEDS:
        hold_dir = os.path.join(root, 's%d' % s, 'ladder', 'cr_T1_holdout_s%d' % s)
        rep_dir = os.path.join(root, 's%d-replay' % s, 'ladder', 'cr_T1_holdout_s%d' % s)
        recs = {}
        hold_rounds = {}
        for r in range(1, 9):
            hp = os.path.join(hold_dir, 'round_%d.json' % r)
            if os.path.exists(hp):
                H = json.load(open(hp))
                hold_rounds[r] = {'exists': True, 'mix_rl_records': H.get('mix_rl_records'), 'ckpt': H.get('ckpt'),
                                  'new_proofs_this_round': H.get('new_proofs_this_round')}
            else:
                hold_rounds[r] = {'exists': False}
        if os.path.isdir(rep_dir):
            for fn in sorted(os.listdir(rep_dir)):
                m = re.match(r'round_(\d+)(\.assumed)?\.json\Z', fn)
                if not m:
                    continue
                r = int(m.group(1))
                rec = {'file': fn, 'assumed_marker': bool(m.group(2))}
                hr = hold_rounds.get(r, {'exists': False})
                rec['holdout_round_json_exists'] = hr['exists']
                rec['holdout_mix_rl_records'] = hr.get('mix_rl_records')
                rec['ok'] = bool(hr['exists'] and (hr.get('mix_rl_records') or 0) > 0)
                if not m.group(2) and hr['exists']:
                    A = json.load(open(os.path.join(rep_dir, fn)))
                    B = json.load(open(os.path.join(hold_dir, 'round_%d.json' % r)))
                    rec['identical_to_holdout_copy'] = (A == B)
                recs[r] = rec
        out['ladder_markers']['s%d' % s] = {'holdout_rounds': hold_rounds, 'replay_folder_round_files': recs,
                                            'all_markers_ok': all(v['ok'] for v in recs.values()) and len(recs) == 8,
                                            'holdout_trained_every_round': all(hold_rounds[r]['exists'] and (hold_rounds[r]['mix_rl_records'] or 0) > 0 for r in range(1, 9))}
    # init chains
    chains = {}
    for s in SEEDS:
        for arm, fd, pref in (('holdout', 's%d' % s, 'cr_T1_holdout_s%d' % s), ('replay', 's%d-replay' % s, 'cr_T1_replay_s%d' % s)):
            ok = True
            steps = []
            for r in range(1, 9):
                rec = out['checkpoints'].get('%s/%s_r%d.pt' % (fd, pref, r))
                init = (rec or {}).get('args', {}).get('init')
                want = ('stage1_holdout_s%d.pt' % s) if r == 1 else ('%s_r%d.pt' % (pref, r - 1))
                good = bool(init) and os.path.basename(init) == want
                ok = ok and good
                steps.append({'round': r, 'init': init, 'expected_basename': want, 'ok': good,
                              'seed': (rec or {}).get('args', {}).get('seed'), 'steps': (rec or {}).get('args', {}).get('steps'),
                              'data': os.path.basename((rec or {}).get('args', {}).get('data') or '')})
            chains['%s_s%d' % (arm, s)] = {'ok': ok, 'rounds': steps}
    out['init_chains'] = chains
    return out


# ----------------------------------------------------------------------------
# phase 1: count
# ----------------------------------------------------------------------------
def cmd_count(a):
    t0 = time.time()
    panel = load_panel(a.panel)
    jobs = [(a.root, arm, seed, rnd, panel) for arm, seed, rnd in all_readouts()]
    if a.only:
        jobs = [j for j in jobs if readout_key(j[1], j[2], j[3]) in a.only.split(',')]
    results, rows = {}, {}
    print('[count] %d readouts, %d processes' % (len(jobs), a.procs), flush=True)
    if a.procs > 1:
        with Pool(a.procs) as pool:
            for ro, rc in pool.imap_unordered(process_readout, jobs):
                results[ro['key']] = ro
                rows[ro['key']] = rc
                print('[count] %-18s %5.1fs  checks=%s  diag=%s' % (
                    ro['key'], ro.get('seconds', 0), ro.get('data_checks', {}).get('all_pass'),
                    {k: v for k, v in ro.get('parser_diag', {}).items() if k.startswith(('unparsed', 'nd_dis', 'app_'))}), flush=True)
    else:
        for job in jobs:
            ro, rc = process_readout(job)
            results[ro['key']] = ro
            rows[ro['key']] = rc
            print('[count] %-18s %5.1fs  checks=%s' % (ro['key'], ro.get('seconds', 0), ro.get('data_checks', {}).get('all_pass')), flush=True)
    summaries = {k: summarise_readout(ro, panel) for k, ro in results.items() if 'error' not in ro}
    readouts = {}
    for k, ro in results.items():
        rec = {kk: ro[kk] for kk in ('arm', 'seed', 'round', 'jsonl') if kk in ro}
        if 'error' in ro:
            rec['error'] = ro['error']
        else:
            rec.update({'data_checks': ro['data_checks'], 'parser_diag': ro['parser_diag'],
                        'nd_disagreement_examples': ro['nd_disagreement_examples'],
                        'unparsed_examples': ro['unparsed_examples']})
            rec.update(summaries[k])
        readouts[k] = rec
    endpoints = {}
    if not a.only:
        for s in SEEDS:
            endpoints['s%d' % s] = endpoints_for_seed(s, summaries)
            endpoints['s%d' % s]['bootstrap'] = bootstrap_seed(s, summaries, panel)
    prov = provenance(a.root, a.ctrl) if not a.skip_provenance else {'skipped': True}
    # aggregate parser diagnostics
    agg = Counter()
    for ro in results.values():
        agg.update(ro.get('parser_diag', {}))
    out = {
        'session': 'cr-k12drop-1',
        'written_by': 'independent reviewer (agent:claude), recount.py',
        'written_on': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
        'root': a.root,
        'panel': {'path': a.panel, 'sha256': panel['sha256'], 'n': N_PANEL,
                  'names': panel['names'], 'stratum': panel['stratum']},
        'definitions': {
            'strategy_rate': 'qualifying attempts / 128 per problem; pooled = mean over 256 problems; stratum = mean over its 128 problems',
            'qualifying': 'Lean accepted AND an application whose function or argument resolves through reiterations to another application lies on a dependency path to the final exact',
            'application': 'have nX : F := nA nB with nA of implication type; nA of negation type (result False) is negation elimination, not Apply',
            'threshold': '0.8 x same-seed full round-0 pooled strategy_rate; crossing = first holdout round with pooled strategy_rate >= threshold',
            'class_codes': CLASS_NAMES,
        },
        'readouts': readouts,
        'endpoints': endpoints,
        'provenance': prov,
        'parser_diag_total': dict(agg),
        'count_seconds': round(time.time() - t0, 1),
    }
    if os.path.exists(a.out) and a.keep_agreement:
        old = json.load(open(a.out))
        if 'agreement' in old:
            out['agreement'] = old['agreement']
    json.dump(out, open(a.out, 'w'), indent=1, sort_keys=False)
    if a.cache:
        pickle.dump({'rows': rows, 'names': panel['names']}, open(a.cache, 'wb'))
    print('[count] wrote %s (%.1fs)' % (a.out, time.time() - t0), flush=True)
    for s in SEEDS:
        if 's%d' % s in endpoints:
            e = endpoints['s%d' % s]
            print('[count] seed %d: full_r0=%.4f thr=%.4f cross=%s gap_r0=%s gap_r8=%s h-r r1=%s r8=%s replay_cross=%s' % (
                s, e['full_r0_pooled_strategy_rate'], e['threshold_0.8_x_full_r0'],
                e['first_holdout_round_at_or_above_threshold'], e['gap_full_minus_holdout_r0'],
                e['gap_full_minus_holdout_r8'], e['holdout_minus_replay_r1'], e['holdout_minus_replay_r8'],
                e['first_replay_round_at_or_above_threshold']))


# ----------------------------------------------------------------------------
# self test of the parser on hand-written proofs
# ----------------------------------------------------------------------------
SELFTEST = [
    # (description, text, expected roles on conclusion path, expected written roles)
    ('forward chain, both applications on the path',
     'have n1 : ( P → Q ) := h1 ; have n2 : P := h2 ; have n3 : ( Q → R ) := h3 ; '
     'have n4 : Q := n1 n2 ; have n5 : R := n3 n4 ; exact n5', {'argument'}, {'argument'}),
    ('curried application (function role)',
     'have n1 : ( P → ( Q → R ) ) := h1 ; have n2 : P := h2 ; have n3 : Q := h3 ; '
     'have n4 : ( Q → R ) := n1 n2 ; have n5 : R := n4 n3 ; exact n5', {'function'}, {'function'}),
    ('chain through a reiteration',
     'have n1 : ( P → Q ) := h1 ; have n2 : P := h2 ; have n3 : ( Q → R ) := h3 ; '
     'have n4 : Q := n1 n2 ; have n5 : Q := n4 ; have n6 : R := n3 n5 ; exact n6', {'argument'}, {'argument'}),
    ('chain in an unused line does not count',
     'have n1 : ( P → Q ) := h1 ; have n2 : P := h2 ; have n3 : ( Q → R ) := h3 ; have n7 : R := h4 ; '
     'have n4 : Q := n1 n2 ; have n5 : R := n3 n4 ; exact n7', set(), {'argument'}),
    ('negation elimination fed by an application is not Apply -> Apply',
     'have n1 : ( P → ( ¬ Q ) ) := h1 ; have n2 : P := h2 ; have n3 : Q := h3 ; '
     'have n4 : ( ¬ Q ) := n1 n2 ; have n5 : False := n4 n3 ; have n6 : R := n5.elim ; exact n6', set(), set()),
    ('chain inside an Or.elim branch whose result is used',
     'have n1 : ( P ∨ S ) := h1 ; have n2 : ( P → Q ) := h2 ; have n3 : ( Q → R ) := h3 ; have n9 : ( S → R ) := h4 ; '
     'have n4 : R := Or.elim n1 ( fun ( n5 : P ) => by have n6 : Q := n2 n5 ; have n7 : R := n3 n6 ; exact n7 ) '
     '( fun ( n5 : S ) => by have n6 : R := n9 n5 ; exact n6 ) ; exact n4', {'argument'}, {'argument'}),
    ('chain inside a branch but the branch concludes from its hypothesis instead',
     'have n1 : ( P ∨ R ) := h1 ; have n2 : ( P → Q ) := h2 ; have n3 : ( Q → R ) := h3 ; have n9 : ( P → R ) := h4 ; '
     'have n4 : R := Or.elim n1 ( fun ( n5 : P ) => by have n6 : Q := n2 n5 ; have n7 : R := n3 n6 ; have n8 : R := n9 n5 ; exact n8 ) '
     '( fun ( n5 : R ) => by exact n5 ) ; exact n4', set(), {'argument'}),
    ('binder shadows an outer application result',
     'have n1 : ( P → Q ) := h1 ; have n2 : P := h2 ; have n3 : ( Q → R ) := h3 ; have n4 : Q := n1 n2 ; '
     'have n5 : ( Q → R ) := ( fun ( n4 : Q ) => by have n6 : R := n3 n4 ; exact n6 ) ; '
     'have n7 : R := n5 n4 ; exact n7', {'argument'}, {'argument'}),
    ('conjunction introduction after the chain',
     'have n1 : ( P → Q ) := h1 ; have n2 : P := h2 ; have n3 : ( Q → R ) := h3 ; have n8 : S := h4 ; '
     'have n4 : Q := n1 n2 ; have n5 : R := n3 n4 ; have n6 : ( R ∧ S ) := ⟨ n5 , n8 ⟩ ; exact n6', {'argument'}, {'argument'}),
    ('both roles at the same application',
     'have n1 : ( P → ( Q → R ) ) := h1 ; have n2 : P := h2 ; have n3 : ( S → Q ) := h3 ; have n9 : S := h4 ; '
     'have n4 : ( Q → R ) := n1 n2 ; have n5 : Q := n3 n9 ; have n6 : R := n4 n5 ; exact n6', {'argument', 'function'}, {'argument', 'function'}),
    ('double negation and ascribed exact, no chain',
     'have n1 : ( ¬ ( ¬ P ) ) := h1 ; have n2 : P := Classical.byContradiction ( fun hh => n1 hh ) ; '
     'have n3 : ( ¬ ( ¬ P ) ) := ( fun ( n4 : ( ¬ P ) ) => by have n5 : False := n4 n2 ; exact ( n5 : False ) ) ; exact n2', set(), set()),
    ('shadowing in the same scope: later binding wins (n5 cites the premise copy of n4, so no chain anywhere)',
     'have n1 : ( P → Q ) := h1 ; have n2 : P := h2 ; have n3 : ( Q → R ) := h3 ; '
     'have n4 : Q := n1 n2 ; have n4 : Q := h4 ; have n5 : R := n3 n4 ; exact n5', set(), set()),
]


def cmd_selftest(a):
    prem = {'h1': ['X'], 'h2': ['X'], 'h3': ['X'], 'h4': ['X']}
    ok = True
    for desc, text, want, want_written in SELFTEST:
        P = LeanProof(text, prem)
        got, gotw = P.readout(), P.written_roles()
        good = (got == want and gotw == want_written)
        ok = ok and good
        print('%s  %-70s on-path=%-24s written=%s' % ('PASS' if good else 'FAIL', desc, sorted(got), sorted(gotw)))
    nd = ('N1 ( P > Q ) : PR ; N2 P : PR ; N3 ( Q > R ) : PR ; N4 Q : IMPE N1 N2 ; N5 Q : R N4 ; N6 R : IMPE N3 N5 ; QED')
    got = nd_readout(nd)
    good = got == {'argument'}
    ok = ok and good
    print('%s  nd second-opinion parser on a reiterated forward chain: %s' % ('PASS' if good else 'FAIL', sorted(got)))
    nd2 = 'N1 ( P > Q ) : PR ; N2 P : PR ; N3 R : PR ; N4 Q : IMPE N1 N2 ; N5 ( Q > R ) : PR ; N6 R : IMPE N5 N4 ; N7 R : R N3 ; QED'
    got = nd_readout(nd2)
    good = got == set()
    ok = ok and good
    print('%s  nd parser ignores an unused chain: %s' % ('PASS' if good else 'FAIL', sorted(got)))
    print('selftest', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


# ----------------------------------------------------------------------------
# phase 2: agreement with the executor's summaries (added after the counts were final)
# ----------------------------------------------------------------------------
def expected_checkpoint(arm, seed, rnd):
    """Which pulled .pt a readout should have been sampled from (key into provenance.checkpoints)."""
    if arm == 'full':
        return 'control/stage1_best12_s%d_b1200.pt' % seed if rnd == 0 else 'control/la_T1_best12_s%d_r%d.pt' % (seed, rnd)
    if arm == 'holdout':
        return 's%d/stage1_holdout_s%d.pt' % (seed, seed) if rnd == 0 else 's%d/cr_T1_holdout_s%d_r%d.pt' % (seed, seed, rnd)
    return 's%d-replay/cr_T1_replay_s%d_r%d.pt' % (seed, seed, rnd)


def cmd_agree(a):
    """Compare the final recount with the executor's panel_*.summary.json files.
    Reads from each summary: rates.{pooled,argument only,function only}.{strategy_rate,solve_rate,pass_at_k,roles},
    problems[name].{strategy_rate,solve_rate}, checkpoint, checkpoint_sha256, panel_sha256, k, lean."""
    J = json.load(open(a.out))
    cache = pickle.load(open(a.cache, 'rb'))
    rows_cache, names = cache['rows'], cache['names']
    prov_ck = J.get('provenance', {}).get('checkpoints', {})
    agreement = {'readouts': {}, 'summary': {}}
    max_pooled = max_prob = 0.0
    worst = None
    n_prob_disagree = 0
    for arm, seed, rnd in all_readouts():
        key = readout_key(arm, seed, rnd)
        mine = J['readouts'].get(key)
        path = os.path.join(a.root, folder_of(arm, seed), 'panel_%s_s%d_r%d.summary.json' % (arm, seed, rnd))
        rec = {'summary_path': path}
        if mine is None or not os.path.exists(path):
            rec['error'] = 'missing recount or summary'
            agreement['readouts'][key] = rec
            continue
        S = json.load(open(path, encoding='utf-8'))
        rates = {}
        for g in ('pooled',) + STRATA:
            for m in ('strategy_rate', 'solve_rate', 'pass_at_k'):
                ex = S.get('rates', {}).get(g, {}).get(m)
                rc = mine['rates'][g][m]
                rates['%s/%s' % (g, m)] = {'executor': ex, 'recount': rc,
                                           'abs_diff': None if ex is None else abs(ex - rc)}
        roles_cmp = {}
        for s in STRATA:
            ex = S.get('rates', {}).get(s, {}).get('roles', {})
            rc = mine['role_counts'][s]
            roles_cmp[s] = {}
            for lab in ('argument only', 'function only', 'both', 'neither', 'failed'):
                e = ex.get(lab, 0)
                r = rc[lab] + (rc['accepted but unparsed'] if lab == 'neither' else 0)
                roles_cmp[s][lab] = {'executor': e, 'recount': r, 'diff': e - r}
        # per-problem strategy rate
        probs = S.get('problems', {})
        pp = mine['per_problem']['strategy_rate']
        ps = mine['per_problem']['solve_rate']
        diffs, disagreements = [], []
        for j, name in enumerate(names):
            ex = probs.get(name, {}).get('strategy_rate')
            exs = probs.get(name, {}).get('solve_rate')
            d = None if ex is None else abs(ex - pp[j])
            diffs.append(d if d is not None else float('inf'))
            if d is None or d > 1e-12 or (exs is not None and abs(exs - ps[j]) > 1e-12):
                disagreements.append({'name': name, 'index': j, 'stratum': J['panel']['stratum'][j],
                                      'executor_strategy_rate': ex, 'recount_strategy_rate': pp[j],
                                      'executor_solve_rate': exs, 'recount_solve_rate': ps[j],
                                      'executor_roles': probs.get(name, {}).get('roles')})
        if disagreements:
            # recover row indices for the disagreeing problems from the raw jsonl (names are not in the cache)
            rc_rows = rows_cache.get(key)
            by_name = {d['name']: d for d in disagreements}
            jsonl = mine['jsonl']
            with open(jsonl, 'rb') as f:
                for i, raw in enumerate(f):
                    r = json.loads(raw)
                    d = by_name.get(r.get('name'))
                    if d is None:
                        continue
                    c = rc_rows[i]
                    d.setdefault('rows_by_recount_class', {}).setdefault(CLASS_NAMES[c], []).append(i)
        n_prob_disagree += len(disagreements)
        mx = max(diffs) if diffs else None
        rec.update({
            'checkpoint_in_summary': S.get('checkpoint'),
            'checkpoint_sha256_in_summary': S.get('checkpoint_sha256'),
            'expected_checkpoint': expected_checkpoint(arm, seed, rnd),
            'pulled_checkpoint_sha256': prov_ck.get(expected_checkpoint(arm, seed, rnd), {}).get('sha256'),
            'checkpoint_sha256_match': prov_ck.get(expected_checkpoint(arm, seed, rnd), {}).get('sha256') == S.get('checkpoint_sha256'),
            'checkpoint_basename_match': os.path.basename(S.get('checkpoint') or '') == os.path.basename(expected_checkpoint(arm, seed, rnd)),
            'panel_sha256_match': S.get('panel_sha256') == J['panel']['sha256'],
            'k_in_summary': S.get('k'),
            'lean_match': S.get('lean') == mine['data_checks']['lean_version'],
            'rates': rates,
            'role_counts': roles_cmp,
            'max_abs_diff_pooled_strategy_rate': rates['pooled/strategy_rate']['abs_diff'],
            'max_abs_diff_per_problem_strategy_rate': mx,
            'n_problems_compared': sum(1 for d in diffs if d != float('inf')),
            'per_problem_disagreements': disagreements,
        })
        agreement['readouts'][key] = rec
        pd = rates['pooled/strategy_rate']['abs_diff'] or 0.0
        if pd > max_pooled:
            max_pooled = pd
        if mx is not None and mx > max_prob:
            max_prob, worst = mx, key
    # copies of round-0 summaries in the replay folders
    copies = {}
    for s in SEEDS:
        for arm in ('full', 'holdout'):
            p1 = os.path.join(a.root, 's%d' % s, 'panel_%s_s%d_r0.summary.json' % (arm, s))
            p2 = os.path.join(a.root, 's%d-replay' % s, 'panel_%s_s%d_r0.summary.json' % (arm, s))
            if os.path.exists(p1) and os.path.exists(p2):
                copies['%s_s%d_r0' % (arm, s)] = {'identical': sha256_file(p1) == sha256_file(p2)}
    agreement['summary'] = {
        'n_readouts_compared': sum(1 for v in agreement['readouts'].values() if 'error' not in v),
        'max_abs_diff_pooled_strategy_rate': max_pooled,
        'max_abs_diff_per_problem_strategy_rate': max_prob,
        'readout_with_largest_per_problem_diff': worst,
        'n_per_problem_disagreements': n_prob_disagree,
        'all_checkpoint_sha256_match': all(v.get('checkpoint_sha256_match') for v in agreement['readouts'].values() if 'error' not in v),
        'all_panel_sha256_match': all(v.get('panel_sha256_match') for v in agreement['readouts'].values() if 'error' not in v),
        'all_lean_match': all(v.get('lean_match') for v in agreement['readouts'].values() if 'error' not in v),
        'round0_summary_copies_in_replay_folders': copies,
        'compared_on': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
    }
    J['agreement'] = agreement
    json.dump(J, open(a.out, 'w'), indent=1)
    print('%-16s %10s %10s %10s | %10s %10s | %8s %8s %6s %5s' % ('readout', 'exec_pool', 'rec_pool', 'diff', 'maxprob', 'ndis', 'ckpt', 'panel', 'lean', 'roles'))
    for key, v in agreement['readouts'].items():
        if 'error' in v:
            print(key, v['error'])
            continue
        r = v['rates']['pooled/strategy_rate']
        roles_ok = all(x['diff'] == 0 for s in STRATA for x in v['role_counts'][s].values())
        print('%-16s %10.6f %10.6f %10.2e | %10.2e %10d | %8s %8s %6s %5s' % (
            key, r['executor'], r['recount'], r['abs_diff'] or 0, v['max_abs_diff_per_problem_strategy_rate'] or 0,
            len(v['per_problem_disagreements']), v['checkpoint_sha256_match'], v['panel_sha256_match'], v['lean_match'], roles_ok))
    print(json.dumps(agreement['summary'], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('count')
    c.add_argument('--root', default=ROOT_DEFAULT)
    c.add_argument('--panel', default=PANEL_DEFAULT)
    c.add_argument('--ctrl', default=CTRL_DEFAULT)
    c.add_argument('--out', required=True)
    c.add_argument('--cache', default=None, help='pickle of per-row class codes, used by `agree`')
    c.add_argument('--procs', type=int, default=6)
    c.add_argument('--only', default=None, help='comma-separated readout keys, e.g. full_s0_r0')
    c.add_argument('--skip-provenance', action='store_true')
    c.add_argument('--keep-agreement', action='store_true')
    c.set_defaults(fn=cmd_count)
    s = sub.add_parser('selftest')
    s.set_defaults(fn=cmd_selftest)
    g = sub.add_parser('agree')
    g.add_argument('--root', default=ROOT_DEFAULT)
    g.add_argument('--out', required=True)
    g.add_argument('--cache', required=True)
    g.set_defaults(fn=cmd_agree)
    a = ap.parse_args()
    rc = a.fn(a)
    sys.exit(rc or 0)


if __name__ == '__main__':
    main()
