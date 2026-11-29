#!/usr/bin/env python3
"""State-visitation shift: what the RL policy's own rollouts contain, against its base (workstream `divergence`).

Samples proofs in Dan's state environment (one action per step, environment-assigned canonical names, the ladder's
own settings) and records every attempt step by step.  Then compares histograms of what the rollouts contain --
rule class of each action, top connective of each declared formula, frame depth, restated goal / hypothesis, steps per
attempt, end status -- between an RL checkpoint and its own base, as Jensen-Shannon divergence in bits, with a sampling
null (same base, second sampling seed) and a seed null (base s_i vs base s_j).  Lean (Dan's `lean_gate`) decides which
finished attempts count as proofs; the environment's `done` is syntax only.

  state_visit.py sample    --ckpt PT --out roll.jsonl [--sets targets,h250,heldout --n_targets 300 --n_heldout 300
                           --k 8 --temperature 0.8 --seed 0 --batch 512 --threads 4 --limit 0]
  state_visit.py lean      --in roll.jsonl --out roll.lean.json [--log DIR]
  state_visit.py summarize --out DIR [--nboot 500]          (reads DIR/roll_s{s}_r{r}_k{ss}.jsonl and *.lean.json)
  state_visit.py plot      --out DIR --fig FIG

Uses Dan's worktree read-only (DAN_FORK, default ~/.cache/nd-rl/fork_dan).  No registry rows are written (record.count
is a no-op without an open block; save_config is never called).
"""
import argparse, collections, glob, json, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
FD = os.environ.get("DAN_FORK", os.path.expanduser("~/.cache/nd-rl/fork_dan"))
sys.path.insert(0, FD)

RULES = ['premise', 'cite', 'apply', 'and_intro', 'and_elim', 'or_intro', 'or_elim', 'imp_box', 'neg_box',
         'by_contra', 'false_elim', 'exact', 'other']
CONNS = ['atom', 'False', 'not', 'and', 'or', 'imp', 'other', 'none']
FLEN_EDGES = [1, 5, 9, 15, 25]          # formula tokens: 1 | 2-5 | 6-9 | 10-15 | 16-25 | 26+
STEP_EDGES = [2, 4, 6, 9, 14]           # steps per attempt: 1-2 | 3-4 | 5-6 | 7-9 | 10-14 | 15+
ENDS = ['done', 'syntax', 'step_cap', 'truncated']
NAME_BASE_MAX = 32


def is_name(t):
    return bool(t) and t[0] == 'n' and t[1:].isdigit()


def bucket(v, edges):
    for i, e in enumerate(edges):
        if v <= e:
            return i
    return len(edges)


# ------------------------------------------------------------------ features of one action / formula
def formula_tokens(act):
    if not act or act[0] != 'have' or ':=' not in act or len(act) < 4 or act[2] != ':':
        return None
    return act[3:act.index(':=')]


def top_conn(ft):
    if not ft:
        return 'none'
    if len(ft) == 1:
        return 'False' if ft[0] == 'False' else 'atom'
    if ft[0] != '(' or ft[-1] != ')':
        return 'other'
    inner = ft[1:-1]
    if inner and inner[0] == '¬':
        return 'not'
    d = 0
    for t in inner:
        if t == '(':
            d += 1
        elif t == ')':
            d -= 1
        elif d == 0 and t in ('∧', '∨', '→'):
            return {'∧': 'and', '∨': 'or', '→': 'imp'}[t]
    return 'other'


def nest_depth(ft):
    d = m = 0
    for t in ft or ():
        if t == '(':
            d += 1; m = max(m, d)
        elif t == ')':
            d -= 1
    return m


def em_shape(ft):
    """`( A ∨ ( ¬ A ) )`"""
    if not ft or len(ft) < 6 or ft[0] != '(' or ft[-1] != ')':
        return False
    inner = ft[1:-1]
    d = 0
    for i, t in enumerate(inner):
        if t == '(':
            d += 1
        elif t == ')':
            d -= 1
        elif d == 0 and t == '∨':
            left, right = inner[:i], inner[i + 1:]
            return right == ['(', '¬'] + left + [')']
    return False


def rule_class(act):
    if not act:
        return 'other'
    if act[0] == 'exact':
        return 'exact'
    if act[0] != 'have' or ':=' not in act:
        return 'other'
    tm = act[act.index(':=') + 1:]
    if tm and tm[-1] == ';':
        tm = tm[:-1]
    if not tm:
        return 'other'
    t = tm[0]
    if len(tm) == 1 and t[0] == 'h' and t[1:].isdigit():
        return 'premise'
    if len(tm) == 1 and is_name(t):
        return 'cite'
    if t == '(':
        c = top_conn(formula_tokens(act))
        return 'imp_box' if c == 'imp' else 'neg_box' if c == 'not' else 'other'
    if t == 'Or.elim':
        return 'or_elim'
    if t in ('Or.inl', 'Or.inr'):
        return 'or_intro'
    if t == '⟨':
        return 'and_intro'
    if t == 'Classical.byContradiction':
        return 'by_contra'
    if len(tm) == 2 and tm[1] in ('.1', '.2'):
        return 'and_elim'
    if len(tm) == 2 and tm[1] == '.elim':
        return 'false_elim'
    if len(tm) == 2 and is_name(tm[0]) and is_name(tm[1]):
        return 'apply'
    return 'other'


# ------------------------------------------------------------------ theorem sets
def read_jsonl(fn):
    return [json.loads(l) for l in open(fn) if l.strip()]


def theorem_sets(names, n_targets, n_heldout, seed=0):
    out = []
    if 'strict' in names:   # dose_calib (2026-11-17): Dan's strict sigma-covered held-out members, one row per theorem
        sf = os.environ.get('ND_STRICT_SET', os.path.expanduser('~/.cache/nd-rl/coe/strict101.jsonl'))
        out += [dict(set='strict', name=r['name'], prompt=r['prompt'], schema=r.get('schema', 'sigma')) for r in read_jsonl(sf)]
    if 'targets' in names:
        pool = [r for r in read_jsonl(f'{FD}/data/ladder/rl_targets.jsonl') if r.get('source') == 'gen']
        pool = random.Random(seed).sample(pool, min(n_targets, len(pool)))
        out += [dict(set='targets', name=r['name'], prompt=r['prompt'], schema=r.get('schema')) for r in pool]
    if 'h250' in names:
        out += [dict(set='h250', name=r['name'], prompt=r['prompt'], schema=r.get('schema'))
                for r in read_jsonl(f'{FD}/data/bs/holdout250.jsonl')]
    if 'heldout' in names:
        held = read_jsonl(f'{FD}/data/p2/heldout.jsonl')
        held = random.Random(seed + 1).sample(held, min(n_heldout, len(held)))
        out += [dict(set='heldout', name=r['name'], prompt=r['prompt'], schema=None) for r in held]
    if 'panel' in names and os.environ.get('ND_PANEL_SET'):   # chain-recovery: a fixed panel file
        out += [dict(set='panel', name=r['name'], prompt=r['prompt'], schema=r.get('stratum'))
                for r in read_jsonl(os.environ['ND_PANEL_SET'])]
    return out


# ------------------------------------------------------------------ sampling
def cmd_sample(a):
    import torch
    torch.set_num_threads(a.threads)
    from model import load_ckpt
    from sample import generate_ids_fast
    from state_env import Env, parse_ftoks, ParseFail
    model, tok, extra = load_ckpt(a.ckpt, a.device)
    assert getattr(tok, 'canon', False), 'expects a lean_staten checkpoint (environment-assigned names)'
    thms = theorem_sets(a.sets.split(','), a.n_targets, a.n_heldout, seed=a.set_seed)
    if a.limit:
        thms = thms[:a.limit]
    jobs = [(i, kk) for i in range(len(thms)) for kk in range(a.k)]
    print(f'{os.path.basename(a.ckpt)}: {len(thms)} theorems x k={a.k} = {len(jobs)} attempts, T={a.temperature}, '
          f'sampling seed {a.seed}', flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    fo = open(a.out, 'w')
    ends = collections.Counter()
    live, nxt, wave, t0, n_done, n_waves_tok = [], 0, 0, time.time(), 0, 0

    def finish(e, rec, end):
        rec['end'] = end
        rec['n_steps'] = e.steps
        if e.done:
            nd = e.nd()
            rec['nd'] = nd
            rec['text'] = tok.text(e.text) if not nd.startswith('LEANPARSE') else None
        fo.write(json.dumps(rec) + '\n')
        ends[end] += 1

    while nxt < len(jobs) or live:
        while len(live) < a.batch and nxt < len(jobs):
            i, kk = jobs[nxt]
            base = random.Random(a.seed * 1000003 + nxt).randint(0, NAME_BASE_MAX)
            e = Env(thms[i]['prompt'], canon=True, base=base, assign=True)
            rec = dict(set=thms[i]['set'], name=thms[i]['name'], schema=thms[i]['schema'], thm=i, k=kk, base=base,
                       steps=[])
            live.append((e, rec)); nxt += 1
        pids = [tok.encode_toks((e.hist + e.state_tokens()) if tok.with_history else e.state_tokens()) for e, _ in live]
        with torch.no_grad():
            outs = generate_ids_fast(model, tok, pids, goals=None, greedy=False, temperature=a.temperature,
                                     max_new=a.max_action, seed=a.seed * 100003 + wave, early='eos', compact=True)
        wave += 1
        keep = []
        for (e, rec), o, p in zip(live, outs, pids):
            atoks, ended = tok.decode_action(o)
            fr = e.frames[-1]
            step = dict(d=len(e.frames) - 1, fk=fr.kind, sl=len(p), act=atoks)
            if atoks and atoks[0] == 'have' and len(atoks) > 3 and atoks[2] == ':':
                try:
                    f, _ = parse_ftoks(atoks, 3)
                    step['rg'] = (f == fr.goal)
                    step['rh'] = any(f == v for g in e.frames for v in g.names.values())
                except ParseFail:
                    pass
            if not ended:
                rec['steps'].append(step); finish(e, rec, 'truncated'); continue
            ok, why = e.apply(atoks)
            step['ok'] = ok
            rec['steps'].append(step)
            if not ok:
                rec['why'] = why; finish(e, rec, 'syntax'); continue
            if e.done:
                finish(e, rec, 'done'); continue
            if e.steps >= a.max_steps:
                finish(e, rec, 'step_cap'); continue
            keep.append((e, rec))
        live = keep
        if wave % 10 == 0:
            print(f'  wave {wave}: {sum(ends.values())}/{len(jobs)} attempts done, {len(live)} live, '
                  f'{time.time() - t0:.0f}s', flush=True)
    fo.close()
    print(f'done {len(jobs)} attempts in {time.time() - t0:.0f}s: {dict(ends)}', flush=True)


# ------------------------------------------------------------------ Lean
def cmd_lean(a):
    os.environ.setdefault('LEAN_GATE_LOG', os.path.join(a.log or os.path.dirname(a.inp) or '.', 'lean_gate.jsonl'))
    import subprocess
    from model import load_ckpt
    from tokenizer import make_tokenizer
    from lean_gate import gate, LEAN
    tok = make_tokenizer('lean_staten')
    recs = read_jsonl(a.inp)
    fin = [i for i, r in enumerate(recs) if r.get('end') == 'done' and r.get('text')]
    prompts = [recs[i]['_prompt'] if '_prompt' in recs[i] else None for i in fin]
    if any(p is None for p in prompts):          # prompts are not stored per attempt; rebuild from the theorem sets
        sets = {recs[i]['set'] for i in fin if '_prompt' not in recs[i]}
        thms = {(t['set'], t['name']): t['prompt'] for t in theorem_sets(sets, 10 ** 9, 10 ** 9)}
        prompts = [r['_prompt'] if '_prompt' in r else thms[r['set'], r['name']]
                   for r in (recs[i] for i in fin)]
    nds = [recs[i]['nd'] for i in fin]
    txts = [recs[i]['text'] for i in fin]
    t0 = time.time()
    res = gate(tok, prompts, nds, txts) if fin else []
    verd = {}
    for i, r in zip(fin, res):
        verd[i] = 'accepted' if not (r.startswith('LEANREJ') or r.startswith('LEANPARSE')) else ('rejected' if r.startswith('LEANREJ') else 'parsefail')
    ver = subprocess.run([LEAN, '--version'], capture_output=True, text=True).stdout.strip()
    import hashlib
    with open(a.inp, 'rb') as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    out = dict(src=a.inp, src_sha256=digest.hexdigest(), n_attempts=len(recs),
               n_finished=len(fin), verdicts=verd, counts=dict(collections.Counter(verd.values())), lean=ver, wall_s=time.time() - t0)
    json.dump(out, open(a.out, 'w'))
    print(f'{os.path.basename(a.inp)}: {len(fin)} finished of {len(recs)}; {out["counts"]}; {out["wall_s"]:.0f}s; {ver}')


# ------------------------------------------------------------------ histograms and JS
def js_bits(p, q):
    """Jensen-Shannon divergence in bits between two count dicts."""
    sp, sq = sum(p.values()), sum(q.values())
    if sp == 0 or sq == 0:
        return float('nan')
    keys = set(p) | set(q)
    out = 0.0
    for k in keys:
        a, b = p.get(k, 0) / sp, q.get(k, 0) / sq
        m = (a + b) / 2
        if a > 0:
            out += 0.5 * a * math.log2(a / m)
        if b > 0:
            out += 0.5 * b * math.log2(b / m)
    return out


def attempt_features(rec, verdict=None):
    """-> (list of per-step feature dicts, per-attempt feature dict)"""
    steps = []
    boxes = 0; maxd = 0; bc = False; em = False
    for s in rec['steps']:
        act = s['act']
        rc = rule_class(act)
        ft = formula_tokens(act)
        c = top_conn(ft) if rc != 'exact' else 'none'
        steps.append(dict(rule=rc, conn=c, flen=bucket(len(ft), FLEN_EDGES) if ft else -1, depth=min(s['d'], 3),
                          rg=s.get('rg'), rh=s.get('rh'), nest=min(nest_depth(ft), 6) if ft else -1))
        if rc in ('imp_box', 'neg_box', 'or_elim'):
            boxes += 1
        maxd = max(maxd, s['d'])
        bc = bc or rc == 'by_contra'
        em = em or (ft is not None and em_shape(ft))
    att = dict(end=rec['end'], nsteps=bucket(rec['n_steps'], STEP_EDGES), maxd=min(maxd, 3), boxes=min(boxes, 4),
               bc=bc, em=em, verdict=verdict or ('unfinished' if rec['end'] != 'done' else 'unchecked'))
    return steps, att


STEP_FEATS = ['rule', 'conn', 'flen', 'depth', 'rg', 'rh', 'nest', 'joint']
ATT_FEATS = ['end', 'nsteps', 'maxd', 'boxes', 'bc', 'em', 'verdict']


def hist_by_thm(recs, verdicts):
    """-> {set: {thm_name: {feature: Counter}}}"""
    out = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(collections.Counter)))
    for i, r in enumerate(recs):
        steps, att = attempt_features(r, verdicts.get(str(i)) if verdicts else None)
        h = out[r['set']][r['name']]
        for s in steps:
            for f in STEP_FEATS:
                if f == 'joint':
                    h[f][(s['rule'], s['depth'], s['conn'])] += 1
                elif s[f] is not None:
                    h[f][s[f]] += 1
        for f in ATT_FEATS:
            h[f][att[f]] += 1
    return out


def merge(hs, names=None):
    tot = collections.defaultdict(collections.Counter)
    for n, h in hs.items():
        if names is not None and n not in names:
            continue
        for f, c in h.items():
            tot[f].update(c)
    return tot


def load_run(out, s, r, ss):
    fn = f'{out}/roll_s{s}_r{r}_k{ss}.jsonl'
    if not os.path.exists(fn):
        return None, None
    recs = read_jsonl(fn)
    lf = fn.replace('.jsonl', '.lean.json')
    verd = json.load(open(lf))['verdicts'] if os.path.exists(lf) else {}
    return recs, verd


def cmd_summarize(a):
    import numpy as np
    runs = {}
    for fn in sorted(glob.glob(f'{a.out}/roll_s*_r*_k*.jsonl')):
        b = os.path.basename(fn)[5:-6]
        s, r, ss = b.split('_')
        s, r, ss = int(s[1:]), int(r[1:]), int(ss[1:])
        recs, verd = load_run(a.out, s, r, ss)
        runs[(s, r, ss)] = (hist_by_thm(recs, verd), len(recs), bool(verd))
        print(f'loaded s{s} r{r} k{ss}: {len(recs)} attempts, lean={bool(verd)}', flush=True)
    sets = sorted({st for h, _, _ in runs.values() for st in h})
    feats = STEP_FEATS + ATT_FEATS
    rng = np.random.default_rng(0)
    rows = []

    def js_pair(hA, hB, st, f, nboot):
        names = sorted(set(hA[st]) & set(hB[st]))
        pA, pB = merge(hA[st], names)[f], merge(hB[st], names)[f]
        v = js_bits(pA, pB)
        if not nboot:
            return v, None, None
        bs = []
        narr = np.array(names)
        for _ in range(nboot):
            pick = collections.Counter(rng.choice(narr, size=len(narr), replace=True).tolist())
            cA, cB = collections.Counter(), collections.Counter()
            for n, m in pick.items():
                for k, c in hA[st][n][f].items():
                    cA[k] += c * m
                for k, c in hB[st][n][f].items():
                    cB[k] += c * m
            bs.append(js_bits(cA, cB))
        return v, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))

    for (s, r, ss), (h, n, has_lean) in runs.items():
        if r == 0 and ss == 0:
            continue
        base = runs.get((s, 0, 0))
        if base is None:
            continue
        kind = 'sampling_null' if r == 0 else 'rl'
        for st in sets:
            if st not in h or st not in base[0]:
                continue
            for f in feats:
                v, lo, hi = js_pair(base[0], h, st, f, a.nboot if kind == 'rl' else 0)
                rows.append(dict(kind=kind, seed=s, round=r, samp_seed=ss, set=st, feature=f, js=v, js_lo=lo, js_hi=hi))
    for (s1, s2) in [(0, 1), (0, 2), (1, 2)]:
        A, B = runs.get((s1, 0, 0)), runs.get((s2, 0, 0))
        if A is None or B is None:
            continue
        for st in sets:
            for f in feats:
                v, _, _ = js_pair(A[0], B[0], st, f, 0)
                rows.append(dict(kind='seed_null', seed=s1, seed2=s2, round=0, samp_seed=0, set=st, feature=f, js=v))
    # marginal histograms (shares) per run / set, for the explanation layer, plus attempt-level shares
    shares = []
    for (s, r, ss), (h, n, has_lean) in runs.items():
        for st in sets:
            if st not in h:
                continue
            tot = merge(h[st])
            n_att = sum(tot['end'].values())
            n_thm = len(h[st])
            row = dict(seed=s, round=r, samp_seed=ss, set=st, n_attempts=n_att, n_theorems=n_thm, lean=has_lean)
            for f in ('rule', 'conn', 'depth', 'end', 'nsteps', 'verdict', 'bc', 'em', 'rg', 'rh'):
                tt = sum(tot[f].values())
                row[f] = {str(k): c / tt for k, c in sorted(tot[f].items(), key=lambda kv: str(kv[0]))} if tt else {}
            # pass@k per theorem (Lean-accepted among the k attempts), aggregate only
            if has_lean:
                solved = [1 if h[st][nm]['verdict'].get('accepted', 0) > 0 else 0 for nm in h[st]]
                row['passk'] = sum(solved) / len(solved)
                row['acc_share'] = tot['verdict'].get('accepted', 0) / n_att
            shares.append(row)
    json.dump(dict(rows=rows, shares=shares, sets=sets, feats=feats, nboot=a.nboot), open(f'{a.out}/summary.json', 'w'))
    print(f'{len(rows)} JS rows, {len(shares)} share rows -> {a.out}/summary.json')


# ------------------------------------------------------------------ plot
def cmd_plot(a):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    S = json.load(open(f'{a.out}/summary.json'))
    rows, shares, sets = S['rows'], S['shares'], S['sets']
    order = [s for s in ['targets', 'h250', 'heldout'] if s in sets]
    cols = {0: 'C0', 1: 'C1', 2: 'C2'}
    fig, axes = plt.subplots(3, len(order), figsize=(5.2 * len(order), 11), squeeze=False)
    for ci, st in enumerate(order):
        for ri, feat in enumerate(['joint', 'rule']):
            ax = axes[ri][ci]
            nulls = [r['js'] for r in rows if r['kind'] == 'seed_null' and r['set'] == st and r['feature'] == feat]
            samp = [r['js'] for r in rows if r['kind'] == 'sampling_null' and r['set'] == st and r['feature'] == feat]
            if nulls:
                ax.axhspan(min(nulls), max(nulls), color='0.85', label='seed-to-seed null (3 pairs)')
            if samp:
                ax.axhspan(min(samp), max(samp), color='0.7', alpha=0.5, label='sampling null (3 bases)')
            for s in (0, 1, 2):
                rr = sorted([r for r in rows if r['kind'] == 'rl' and r['set'] == st and r['feature'] == feat and r['seed'] == s],
                            key=lambda r: r['round'])
                if not rr:
                    continue
                xs = [r['round'] for r in rr]; ys = [r['js'] for r in rr]
                lo = [max(0.0, r["js"] - r["js_lo"]) for r in rr]; hi = [max(0.0, r["js_hi"] - r["js"]) for r in rr]  # a bootstrap CI can miss the point estimate
                ax.errorbar([x + 0.25 * (s - 1) for x in xs], ys, yerr=[lo, hi], fmt='o' if len(rr) == 1 else '-o',
                            ms=4, color=cols[s], capsize=3, label=f's{s}')
            ax.set_xlim(-1, 18)
            ax.set_title(f'{st}: JS(base, r) of the {"rule×depth×conn" if feat == "joint" else "rule-class"} histogram', fontsize=10)
            ax.set_xlabel('EI round (0 = base)'); ax.set_ylabel('JS [bits]'); ax.grid(alpha=0.3)
            if ci == 0 and ri == 0:
                ax.legend(fontsize=8)
        ax = axes[2][ci]
        for s in (0, 1, 2):
            sr = sorted([r for r in shares if r['set'] == st and r['seed'] == s and r['samp_seed'] == 0], key=lambda r: r['round'])
            if not sr:
                continue
            style = (lambda m: m) if len(sr) > 2 else (lambda m: m.replace('-', '').replace(':', '') or m)
            xs = [r['round'] + 0.25 * (s - 1) for r in sr]
            ax.plot(xs, [100 * r['bc'].get('True', 0) for r in sr], style('-o'), ms=4, color=cols[s], label=f's{s} by_contra')
            ax.plot(xs, [100 * r['em'].get('True', 0) for r in sr], style('--s'), ms=4, color=cols[s], label=f's{s} A∨¬A formula')
            if all(r.get('lean') for r in sr):
                ax.plot(xs, [100 * r['passk'] for r in sr], style(':^'), ms=5, color=cols[s], label=f's{s} pass@k (Lean)')
        ax.set_xlim(-1, 18)
        ax.set_title(f'{st}: share of attempts [%]'); ax.set_xlabel('EI round'); ax.grid(alpha=0.3)
        if ci == 0:
            ax.legend(fontsize=7, ncol=2)
    fig.suptitle('Rollout state-visitation shift, base (round 0) vs RL checkpoints (trajectory lineage, T = 0.8, k = 8 attempts per theorem; grey = seed-to-seed null)', fontsize=10)
    fig.tight_layout()
    fig.savefig(a.fig, dpi=130)
    print('wrote', a.fig)
    # rule-mix bars: base (3 seeds) vs r16 (3 seeds), per set
    fig2, axes2 = plt.subplots(1, len(order), figsize=(5.6 * len(order), 4.2), squeeze=False)
    for ci, st in enumerate(order):
        ax = axes2[0][ci]
        groups = [(0, 0), (0, 1), (0, 2), (16, 0), (16, 1), (16, 2)]
        width = 0.13
        for gi, (r, s) in enumerate(groups):
            sr = [x for x in shares if x['set'] == st and x['seed'] == s and x['round'] == r and x['samp_seed'] == 0]
            if not sr:
                continue
            vals = [100 * sr[0]['rule'].get(k, 0) for k in RULES]
            ax.bar(np.arange(len(RULES)) + (gi - 2.5) * width, vals, width, color=cols[s], alpha=0.45 if r == 0 else 1.0,
                   label=f'{"base" if r == 0 else "r16"} s{s}')
        ax.set_xticks(np.arange(len(RULES))); ax.set_xticklabels(RULES, rotation=60, ha='right', fontsize=8)
        ax.set_ylabel('share of steps [%]'); ax.set_title(f'{st}: rule mix, base (faint) vs r16'); ax.grid(axis='y', alpha=0.3)
        if ci == 0:
            ax.legend(fontsize=7, ncol=2)
    fig2.tight_layout()
    f2 = a.fig.replace('.png', '_rulemix.png')
    fig2.savefig(f2, dpi=130)
    print('wrote', f2)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('sample')
    p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True)
    p.add_argument('--sets', default='targets,h250,heldout')
    p.add_argument('--n_targets', type=int, default=300); p.add_argument('--n_heldout', type=int, default=300)
    p.add_argument('--set_seed', type=int, default=0)
    p.add_argument('--k', type=int, default=8); p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--seed', type=int, default=0); p.add_argument('--batch', type=int, default=512)
    p.add_argument('--max_action', type=int, default=256); p.add_argument('--max_steps', type=int, default=48)
    p.add_argument('--threads', type=int, default=4); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--device', default='cpu')
    p = sub.add_parser('lean')
    p.add_argument('--in', dest='inp', required=True); p.add_argument('--out', required=True); p.add_argument('--log', default=None)
    p = sub.add_parser('summarize')
    p.add_argument('--out', required=True); p.add_argument('--nboot', type=int, default=500)
    p = sub.add_parser('plot')
    p.add_argument('--out', required=True); p.add_argument('--fig', required=True)
    a = ap.parse_args()
    {'sample': cmd_sample, 'lean': cmd_lean, 'summarize': cmd_summarize, 'plot': cmd_plot}[a.cmd](a)


if __name__ == '__main__':
    main()
