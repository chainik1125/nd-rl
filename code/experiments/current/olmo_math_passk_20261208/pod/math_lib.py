#!/usr/bin/env python3
"""Helpers for the maths pass@k pod driver (stdlib only; runs on the pod and on serrano).

Job identity. A job is (tag, checkpoint, pid list, draws). tag = <stage>[p<part>] with stage
A | B | C | D<round 1-49> | E | F | T<0-99> | L<wave 1-9> (E and F optional stages; T = smoke
tests, never analysed; L<w> = the w-th ladder wave of Amendment 2, one launch of the extra rounds
of 32 that `analyze.py ladder --next` lists for s0100 and s0500: each problem draws at most one
round per wave, so its rounds stay in wave order) and an optional part 1-9 (a stage split over two
GPUs, e.g. D1p1 + D1p2 on disjoint pid halves, or one wave's problems with different n).
Continuation jobs (Amendment 3) have tag X<source stage>: XA, XB, XC, XD (every D round), XE, XL
(every ladder round), XT; no parts. A continuation job continues every draw of its source jobs on
the same checkpoint that was cut at the cap (finish = length) from its exact token prefix
(math_cont.py, math_cont.sh); its rows keep the original pid, chunk and i. Every job writes
out/<tag>/<ckpt>/.

Sampling settings. Every stage samples at the RL settings hard-coded in the pinned sample.py
(temperature 1.0, top_p 1.0), except stage F, which samples at Ai2's evaluation settings
(temperature 0.6, top_p 0.95) through a generated copy of the pinned file that differs in exactly
those two constant lines (make_eval_sampler; sha256 pinned below). sampling_for() refuses the
evaluation settings for any other tag and the RL settings for F.

Randomness. Dan's olmo32/sample.py passes no per-request seed, so vLLM 0.11 draws every token
from ONE generator seeded by LLM(seed=--seed) (v1 sampler: q.exponential_() on the global CUDA
RNG; the worker re-seeds it after warm-up). Two engines with the same seed and the same request
order replay the same noise, so a repeated seed can repeat samples. Chunk ids (request ids
"pid|chunk") do not enter the randomness. Hence:
  seed   = 800,000,000 + 20,000,000 * pod_offset + 10,000 * stage_code(tag) + 100 * ckpt_code
           + attempt   (attempt = 0, 1, ... per launch of the job ON ONE POD; pod_offset = 0
           unless the job is run again on another pod: attempt numbers restart there, so
           math_pod.sh refuses a job already fetched from another pod (seed_guard) unless an
           unused SEED_POD_OFFSET 1-60 is given, which is recorded in job.json and attempts.jsonl)
  chunk0 = 10,000 * stage_code(tag)   (record identity only)
stage_code: A 10, B 20, C 30, E 40, F 50, D<r> 10*(10+r) (110-599), L<w> 10*(60+w) (610-699),
T<n> 10*(100+n) (1000-1999), plus the part; continuations XA 91, XB 92, XC 93, XD 94, XE 95, XL 97,
XT 98 (no parts; stage F, at Ai2's evaluation settings, is not continued). Unused: 0-9, 60-90, 96,
99-109, 600-609. The map
(pod_offset, tag, ckpt, attempt) -> seed is injective by construction (attempt < 100,
ckpt_code < 100, stage_code < 2,000, pod_offset <= 60, all seeds < 2^31), so no two launches
of any jobs ever share a seed: not across stages, rounds,
parts or checkpoints, nor a resume of the same job (a resumed attempt gets a new seed; only the
missing (problem, draw) pairs are sampled). Draws are 1 per request (--chunk 1), so a chunk id is
a draw id: chunk = chunk0 + draw index, unique per (checkpoint, pid) across stages.

Subcommands (used by the pod scripts; `python math_lib.py -h`): job-env, seed, pin-spec, count,
repair, censor, eval-sampler, verify-weights, progress, status, scan, disk, disk-claim,
queue-lines, needed, seed-guard, watch-diff, summary; for continuations cont-env, cont-spec,
cont-budget; hold (keep weights: meta/hold_weights).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import hashlib
import json
import os
import re
import shlex
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # budget.py sits next to pod/ (pushed with it)
import budget  # noqa: E402

# D1-D49 (Amendment 2 took D50-D89, never used, for the ladder waves L1-L9)
TAG_RE = re.compile(r"^(A|B|C|E|F|D([1-9]|[1-4][0-9])|T([0-9]{1,2})|L([1-9]))(?:p([1-9]))?$")
BASE_CODE = {"A": 1, "B": 2, "C": 3, "E": 4, "F": 5}  # D<r>: 10 + r; L<w>: 60 + w; T<n>: 100 + n
# continuation jobs (no parts): code 90 + source; F is not continued (other sampling settings)
XTAG_RE = re.compile(r"^X([ABCDELT])$")
X_CODE = {"A": 91, "B": 92, "C": 93, "D": 94, "E": 95, "L": 97, "T": 98}
CKPT_RE = re.compile(r"^[a-z][a-z0-9]{1,15}$")
PID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
SEED_BASE = 800_000_000
MAX_DRAWS = 9_999
MAX_ATTEMPTS = 99
POD_OFFSET_STEP = 20_000_000  # > 10,000 * max stage code (1,999) + 100 * 99 + 99
MAX_POD_OFFSET = 60
# olmo32/sample.py at nd-takehome 8e744a89
SAMPLE_PY_SHA256 = "a4c517ebc35f5d85dcd145f0be97857d268fbd854b15432ba52982442cf0b81f"
# the same file with TEMPERATURE = 0.6 and TOP_P = 0.95 (make_eval_sampler), for stage F only
EVAL_SAMPLE_PY_SHA256 = "4e62257fac0dffb061b38946a27666ecaf76aa0b1e06ef881c06e9d1b58eee6f"
RL_LINES = ("TEMPERATURE = 1.0", "TOP_P = 1.0")
EVAL_LINES = ("TEMPERATURE = 0.6", "TOP_P = 0.95")
STALL_S = 1200
STAGE_FILES = ("job.json", "spec.json", "count.json")


def utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


# --- ids ------------------------------------------------------------------------------------------
def parse_tag(tag: str) -> dict:
    x = XTAG_RE.match(tag)
    if x:
        src = x.group(1)
        return {"tag": tag, "stage": tag, "part": 0, "code": X_CODE[src], "cont": True,
                "source": src}  # fmt: skip
    m = TAG_RE.match(tag)
    if not m:
        raise ValueError(
            f"bad tag {tag!r}: want A|B|C|D<1-49>|E|F|T<0-99>|L<1-9>, optional p<1-9>, or a "
            "continuation XA|XB|XC|XD|XE|XL|XT"
        )
    stage, dround, tnum, lround, part = m.groups()
    if stage in BASE_CODE:
        base = BASE_CODE[stage]
    elif dround is not None:
        base = 10 + int(dround)
    elif lround is not None:
        base = 60 + int(lround)
    else:
        base = 100 + int(tnum)
    return {"tag": tag, "stage": stage, "part": int(part or 0), "code": base * 10 + int(part or 0),
            "cont": False, "source": None}  # fmt: skip


def is_cont(tag: str) -> bool:
    return bool(XTAG_RE.match(tag))


def stage_family(tag: str) -> str:
    """A, B, C, D, E, F, L or T (the stage letter; rounds, parts dropped); X: a continuation."""
    p = parse_tag(tag)
    return "X" if p["cont"] else p["stage"][0]


def stage_code(tag: str) -> int:
    return parse_tag(tag)["code"]


def seed_for(tag: str, ckpt_code: int, attempt: int, pod_offset: int = 0) -> int:
    if not 0 <= ckpt_code < 100:
        raise ValueError("ckpt code must be 0-99")
    if not 0 <= attempt <= MAX_ATTEMPTS:
        raise ValueError(f"attempt must be 0-{MAX_ATTEMPTS}")
    if not 0 <= pod_offset <= MAX_POD_OFFSET:
        raise ValueError(f"pod offset must be 0-{MAX_POD_OFFSET}")
    s = SEED_BASE + POD_OFFSET_STEP * pod_offset + 10_000 * stage_code(tag) + 100 * ckpt_code
    s += attempt
    assert s < 2**31
    return s


def chunk0_for(tag: str) -> int:
    return 10_000 * stage_code(tag)


# --- sampling settings ----------------------------------------------------------------------------
def sampling_for(tag: str, requested: str | None = None) -> dict:
    """The sampling settings of a job, fixed by its stage: 'eval' (T 0.6, top_p 0.95) for stage F,
    'rl' (T 1.0, top_p 1.0) for every other stage. A requested value that differs is refused."""
    want = "eval" if parse_tag(tag)["stage"] == "F" else "rl"  # continuations: rl (F is never)
    if requested not in (None, "", want):
        raise ValueError(
            f"SAMPLING={requested} refused for tag {tag}: Ai2's evaluation settings (temperature "
            "0.6, top_p 0.95) are for stage F only, and stage F uses only them"
        )
    if want == "eval":
        return {
            "SAMPLING": "eval",
            "TEMPERATURE": 0.6,
            "TOP_P": 0.95,
            "SAMPLE_SHA": EVAL_SAMPLE_PY_SHA256,
        }
    return {"SAMPLING": "rl", "TEMPERATURE": 1.0, "TOP_P": 1.0, "SAMPLE_SHA": SAMPLE_PY_SHA256}


def make_eval_sampler(src: str | Path, dst: str | Path) -> str:
    """Write a copy of the pinned sample.py whose only change is TEMPERATURE = 0.6 and TOP_P = 0.95.
    Refuses a source that is not the pinned file, a constant line that is not there exactly once,
    and a result whose line diff is not exactly those two lines or whose sha256 is not the pinned
    EVAL_SAMPLE_PY_SHA256. The pinned file is never written. Returns the copy's sha256."""
    raw = Path(src).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SAMPLE_PY_SHA256:
        raise ValueError(f"{src} is not the pinned olmo32/sample.py (sha256 differs)")
    lines = raw.decode().split("\n")
    out = list(lines)
    for old, new in zip(RL_LINES, EVAL_LINES, strict=True):
        idx = [i for i, ln in enumerate(lines) if ln == old]
        if len(idx) != 1:
            raise ValueError(f"{src}: expected the line {old!r} exactly once, found {len(idx)}")
        out[idx[0]] = new
    diff = [(a, b) for a, b in zip(lines, out, strict=True) if a != b]
    if diff != list(zip(RL_LINES, EVAL_LINES, strict=True)):
        raise ValueError(f"the patch changed more than the two constants: {diff}")
    text = "\n".join(out).encode()
    sha = hashlib.sha256(text).hexdigest()
    if sha != EVAL_SAMPLE_PY_SHA256:
        raise ValueError(f"patched sampler sha256 {sha} is not the pinned {EVAL_SAMPLE_PY_SHA256}")
    tmp = Path(f"{dst}.tmp")
    tmp.write_bytes(text)
    os.replace(tmp, dst)
    return sha


def sampling_evidence(outdir: Path, spec: dict) -> dict:
    """Settings actually used, per attempt: the sha256 of the sampler file each engine ran
    (metrics_a<k>.jsonl, engine_ready) and sample.py's own meta lines (temperature, top_p)."""
    want_sha = spec.get("sampler_sha256")
    bad, n_eng, n_meta = [], 0, 0
    for mp in sorted((outdir / "logs").glob("metrics_a*.jsonl")):
        for x in _json_lines(mp):
            if x.get("event") == "engine_ready":
                n_eng += 1
                if want_sha and x.get("sampler_sha256") != want_sha:
                    bad.append(f"{mp.name}: sampler {str(x.get('sampler_sha256'))[:12]}")
    for x in _json_lines(outdir / "meta.jsonl"):
        n_meta += 1
        if (x.get("temperature"), x.get("top_p")) != (spec.get("temperature"), spec.get("top_p")):
            bad.append(f"meta: temperature {x.get('temperature')} top_p {x.get('top_p')}")
    return {
        "sampling": spec.get("sampling"),
        "temperature": spec.get("temperature"),
        "top_p": spec.get("top_p"),
        "engines_checked": n_eng,
        "meta_lines_checked": n_meta,
        "problems": bad,
        "ok": not bad and n_eng > 0,
    }


# --- checkpoints ----------------------------------------------------------------------------------
def ckpt_rows(path: str | Path) -> dict[str, dict]:
    with open(path, newline="") as f:
        rows = {r["name"]: r for r in csv.DictReader(f)}
    codes = [int(r["code"]) for r in rows.values()]
    if len(set(codes)) != len(codes):
        raise ValueError(f"{path}: duplicate checkpoint codes")
    return rows


def ckpt_row(path: str | Path, name: str) -> dict:
    rows = ckpt_rows(path)
    if name not in rows:
        raise ValueError(f"unknown checkpoint {name!r} (one of {', '.join(rows)})")
    return rows[name]


# --- problems -------------------------------------------------------------------------------------
def load_problems(path: str | Path) -> dict[str, dict]:
    out = {}
    for ln in Path(path).read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["pid"]] = r
    return out


def read_pids(path: str | Path, problems: dict[str, dict] | None = None) -> list[str]:
    """One pid per line (first whitespace token); blank lines and '#' comments ignored.
    Refuses duplicates, pids with ':' (sample.py would read them as counts) and, given `problems`,
    pids not in it or without a `problem` text."""
    pids: list[str] = []
    for ln in Path(path).read_text().splitlines():
        s = ln.split("#", 1)[0].strip()
        if not s:
            continue
        pid = s.split()[0]
        if not PID_RE.match(pid) or ":" in pid:
            raise ValueError(f"{path}: bad pid {pid!r}")
        pids.append(pid)
    if not pids:
        raise ValueError(f"{path}: no pids")
    dup = sorted({p for p in pids if pids.count(p) > 1})
    if dup:
        raise ValueError(f"{path}: duplicate pids {dup[:5]}")
    if problems is not None:
        bad = [
            p for p in pids if p not in problems or not str(problems[p].get("problem", "")).strip()
        ]
        if bad:
            raise ValueError(f"{path}: {len(bad)} pids not in the problems file (first: {bad[:5]})")
    return pids


def prompts_sha256(pids: list[str], problems: dict[str, dict]) -> str:
    h = hashlib.sha256()
    for p in pids:
        h.update(json.dumps([p, problems[p]["problem"]]).encode())
    return h.hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --- projections ----------------------------------------------------------------------------------
R_CENTRAL = {1: 1_300.0, 2: 2_000.0}  # generated tok/s of one engine (TP=2: a guess, not measured)
R_SLOW = 1_100.0  # the low end measured on one H200, used for TP=2 as well (no gain assumed)


def project(n_pids: int, draws: int, tp: int = 1) -> dict:
    """Central and pessimistic durations of one job, the OVERRUN report time and the timeout.
    The timeout is 2 x the pessimistic projection (L = 27k tokens at 1,100 tok/s, 30 min of download
    and load), so it is never shorter than 2 x the central projection; the floor is 2 h."""
    central = budget.sampling_seconds(n_pids, draws, 19_000, R_CENTRAL.get(tp, R_CENTRAL[1])) + 900
    slow = budget.sampling_seconds(n_pids, draws, 27_000, R_SLOW) + 1_800
    return {
        "projected_s": round(central),
        "pessimistic_s": round(slow),
        "overrun_s": round(1.5 * central),
        "timeout_s": round(max(2 * slow, 7_200)),
    }


def check_timeout(override: int | None, proj: dict) -> int:
    if override is None:
        return proj["timeout_s"]
    if override < 2 * proj["projected_s"]:
        raise ValueError(
            f"TO_JOB={override}s is shorter than 2 x the projected {proj['projected_s']}s"
        )
    return override


# --- gzip rows ------------------------------------------------------------------------------------
def read_gz_rows(path: str | Path) -> tuple[list[dict], dict]:
    """Rows of a (possibly multi-member, possibly cut) gzip JSONL.
    Keeps every complete, parseable line; stops at the first corrupt member. info: members, clean
    (every member ended), dropped (partial or unparseable lines)."""
    rows: list[dict] = []
    info = {"members": 0, "clean": True, "dropped": 0}
    if not os.path.exists(path):
        return rows, info

    def take(line: bytes) -> None:
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                info["dropped"] += 1

    buf, d, pending = b"", None, b""
    with open(path, "rb") as f:
        while True:
            if not pending:
                pending = f.read(1 << 20)
                if not pending:
                    break
            if d is None:
                if not pending.strip(b"\x00"):  # zero padding after the last member
                    pending = b""
                    continue
                d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                info["members"] += 1
            try:
                buf += d.decompress(pending)
            except zlib.error:  # a corrupt member: keep what came before it
                info["clean"] = False
                d = None
                break
            pending = b""
            *lines, buf = buf.split(b"\n")
            for ln in lines:
                take(ln)
            if d.eof:  # member complete; the next one (if any) starts in unused_data
                pending, d = d.unused_data, None
                take(buf)  # a member whose last line has no newline
                buf = b""
    if d is not None:  # the last member was cut (no gzip trailer)
        info["clean"] = False
    if buf.strip():  # a partial last line
        info["dropped"] += 1
        info["clean"] = False
    return rows, info


def repair(path: str | Path) -> dict:
    """Make a samples file safe to append to.
    If the last gzip member was cut (a killed job) or a line is partial, rewrite the complete rows
    as one clean member (the original is kept as <file>.cut.<utc>)."""
    rows, info = read_gz_rows(path)
    info["rows"] = len(rows)
    info["rewritten"] = False
    if os.path.exists(path) and (not info["clean"] or info["dropped"]):
        bak = f"{path}.cut.{utc().replace(':', '')}"
        tmp = f"{path}.tmp"
        with gzip.open(tmp, "wt") as g:
            for r in rows:
                g.write(json.dumps(r) + "\n")
        os.replace(path, bak)
        os.replace(tmp, path)
        info.update(rewritten=True, backup=bak)
    return info


# --- censoring after an interrupted attempt -------------------------------------------------------
CENSOR_TAU_S = 2700  # 32,768 tokens at >= 15 tok/s per sequence (about half the expected) = 36 min


def censor(outdir: Path, attempt: int, tau: float, max_num_seqs: int) -> dict:
    """Quarantine the draws of an interrupted attempt whose keeping could depend on their length.

    A stop at time T keeps a short draw admitted shortly before T but cuts a long one admitted at
    the same time, so keeping every finished draw and redrawing the rest would favour short
    responses. Under vLLM's first-come-first-served admission with S = max_num_seqs slots and one
    draw per request, request i of the attempt (submission order) is admitted at the engine start
    if i < S, else at the (i - S)-th completion: a time set by the OTHER draws. Rule: keep a
    finished draw only if it was admitted at or before T - tau, with tau long enough for any draw
    (32,768 tokens) to finish; every other draw of the attempt, finished or not, is redrawn by the
    next attempt. T is the last moment the engine is known to have made progress, not the kill:
    the later of the last finished request and the snapshot before the last rise of
    generation_tokens (the metrics thread keeps writing while a hung engine makes no progress, so
    the last snapshot would keep the short draws finished before a hang). T is never later than
    the true end of progress, so the rule stays on the safe side. Draws admitted at or before
    T - tau that never finished (tau too short for them, or a hang) are counted in
    admitted_early_unfinished. An attempt whose submitted requests all finished is left alone.
    Quarantined rows move to quarantine_a<k>.jsonl.gz; the decision is written to
    state/censor_a<k>.json."""
    od = Path(outdir)
    lg, st = od / "logs", od / "state"
    out_p = st / f"censor_a{attempt}.json"
    if out_p.exists():
        return json.loads(out_p.read_text())
    ev = _json_lines(lg / f"requests_a{attempt}.jsonl")
    adds = [e["rid"] for e in ev if e.get("e") == "add"]
    fins = {e["rid"]: e["t"] for e in ev if e.get("e") == "fin"}
    mets = _json_lines(lg / f"metrics_a{attempt}.jsonl")
    ready = next((x["t"] for x in mets if x.get("event") == "engine_ready"), None)
    snaps = sorted(
        (x for x in mets if "num_preemptions" in x and not x.get("final")), key=lambda x: x["t"]
    )
    res: dict = {
        "attempt": attempt,
        "tau_s": tau,
        "max_num_seqs": max_num_seqs,
        "submitted": len(adds),
        "finished": len(fins),
        "quarantined": 0,
        "kept": len(fins),
        "utc": utc(),
    }
    if not adds or len(fins) >= len(adds):
        res["rule"] = "nothing cut: every submitted request finished (or none was submitted)"
    else:
        t_fin = max(fins.values()) if fins else None
        t_gen = None
        for a, b in zip(snaps, snaps[1:], strict=False):
            ga, gb = a.get("generation_tokens"), b.get("generation_tokens")
            if ga is not None and gb is not None and gb > ga:
                t_gen = a["t"]  # tokens were generated after this snapshot
        known = [t for t in (t_fin, t_gen) if t is not None]
        t_stop = max(known) if known else (ready or 0.0)
        order = sorted(fins.values())
        quar, early_unfinished = set(), 0
        for i, rid in enumerate(adds):
            if i < max_num_seqs:
                adm = ready if ready is not None else float("-inf")
            else:
                j = i - max_num_seqs
                adm = order[j] if j < len(order) else float("inf")
            if rid not in fins:
                early_unfinished += adm <= t_stop - tau
            elif adm > t_stop - tau:
                quar.add(rid)
        samples = od / "samples.jsonl.gz"
        rows, _ = read_gz_rows(samples)
        keep = [r for r in rows if f"{r['pid']}|{r['chunk']}" not in quar]
        moved = [r for r in rows if f"{r['pid']}|{r['chunk']}" in quar]
        if moved:
            with gzip.open(od / f"quarantine_a{attempt}.jsonl.gz", "at") as g:
                for r in moved:
                    g.write(json.dumps(r) + "\n")
            tmp = od / "samples.jsonl.gz.tmp"
            with gzip.open(tmp, "wt") as g:
                for r in keep:
                    g.write(json.dumps(r) + "\n")
            os.replace(tmp, samples)
        res.update(
            t_stop=t_stop,
            t_last_finished=t_fin,
            t_last_generation=t_gen,
            admitted_early_unfinished=early_unfinished,
            quarantined=len(moved),
            kept=len(fins) - len(moved),
            rule="kept a finished draw iff admitted <= t_stop - tau (FCFS reconstruction)",
            quarantined_rids=sorted(quar)[:50],
        )
    out_p.write_text(json.dumps(res, indent=1) + "\n")
    return res


# --- count ----------------------------------------------------------------------------------------
def count(
    samples: str | Path,
    pids: list[str],
    draws: int,
    chunk0: int,
    job: str | None = None,
    model: str | None = None,
) -> dict:
    """Completeness of a job's samples: every (pid, draw) present exactly once, nothing else."""
    rows, info = read_gz_rows(samples)
    want = {(p, chunk0 + j) for p in pids for j in range(draws)}
    seen: dict[tuple, int] = {}
    extra = wrong = cut = ntok = 0
    for r in rows:
        k = (r.get("pid"), r.get("chunk"))
        if k not in want or r.get("i", 0) != 0:
            extra += 1
            continue
        if (job and r.get("job") != job) or (model and r.get("model") != model):
            wrong += 1
        seen[k] = seen.get(k, 0) + 1
        cut += r.get("finish") == "length"
        ntok += int(r.get("n_tok") or 0)
    present = len(seen)
    dups = sum(v - 1 for v in seen.values())
    missing = sorted(want - set(seen))
    per_pid = {}
    for p, _ in seen:
        per_pid[p] = per_pid.get(p, 0) + 1
    n_unique = max(present, 1)
    out = {
        "expected": len(want),
        "present": present,
        "missing": len(missing),
        "duplicates": dups,
        "extra": extra,
        "wrong_job_or_model": wrong,
        "rows": len(rows),
        "gzip": info,
        "cut_share": round(cut / n_unique, 4),
        "mean_n_tok": round(ntok / n_unique, 1),
        "pids_short": sorted(p for p in pids if per_pid.get(p, 0) < draws)[:20],
        "missing_first": [list(m) for m in missing[:10]],
    }
    out["complete"] = present == len(want) and dups == 0 and extra == 0 and wrong == 0
    return out


# --- continuations of cut draws (Amendment 3) -----------------------------------------------------
# Olmo 3 32B: max_position_embeddings 65,536 (= original 8,192 x YaRN factor 8, which is also what
# vLLM 0.11 derives from the config, so max_model_len 65,536 needs no override)
CONT_MAX_MODEL_LEN = 65_536
CONT_MARGIN = 8  # as sample.py's max_model_len = prompt + max_tokens + 8
CONT_L = 15_000  # assumed mean continuation (tokens) until measured
CONT_R = 450.0  # assumed generated tok/s of one engine at 16 long sequences (RUNBOOK section 12)
CONT_R_SLOW = 350.0
CONT_LOAD_S = 900  # engine start, the long prefills of the first batch
CONT_SPEC_KEYS = ("kind", "tag", "ckpt", "commit", "n_cut", "pids_sha256", "sources", "sampling",
                  "temperature", "top_p", "sampler_sha256", "prompt_sampler_sha256",
                  "max_model_len", "margin")  # fmt: skip


def cont_line_check(root: Path, tag: str, ckpt: str, pidfile: str, draws: str,
                    ckpt_csv: Path | None = None) -> None:  # fmt: skip
    """A queue line '<X tag> <ckpt> <pidfile> 0', checked where the source jobs are not visible
    (serrano, before a push): the tag, the checkpoint and the pid file only."""
    if not is_cont(tag):
        raise ValueError(f"{tag} is not a continuation tag")
    if str(draws) != "0":
        raise ValueError(f"continuation line {tag} {ckpt}: the draws field must be 0 (all cut)")
    if not CKPT_RE.match(ckpt):
        raise ValueError(f"bad checkpoint name {ckpt!r}")
    ckpt_row(ckpt_csv or Path(root) / "checkpoints.csv", ckpt)
    pf = Path(pidfile) if os.path.isabs(pidfile) else Path(root) / pidfile
    read_pids(pf, load_problems(Path(root) / "problems" / "problems.jsonl"))


def cont_sources(root: Path, tag: str, ckpt: str) -> list[str]:
    """The source jobs of a continuation job on one checkpoint: every out/<t>/<ckpt>/ whose stage
    letter is the X tag's (XD: every D round and part; XL: every ladder round and part)."""
    fam = parse_tag(tag)["source"]
    out = []
    for jd in sorted((Path(root) / "out").glob(f"*/{ckpt}/")):
        try:
            p = parse_tag(jd.parent.name)
        except ValueError:
            continue
        if not p["cont"] and p["stage"][0] == fam:
            out.append(jd.parent.name)
    return sorted(out, key=stage_code)


def cont_plan(root: Path, tag: str, ckpt: str, pidfile: str) -> dict:
    """The cut draws (finish = length) of the source jobs, for the pids of `pidfile`, in a fixed
    order (source stage code, then the source file's order). Refused unless every source job is
    DONE and complete, was sampled with the pinned sample.py at temperature 1.0 and top_p 1.0, and
    its prompts are those of the current problem file (prompts_sha256 of its own pid list)."""
    root = Path(root)
    problems = load_problems(root / "problems" / "problems.jsonl")
    pf = Path(pidfile) if os.path.isabs(pidfile) else root / pidfile
    pids = read_pids(pf, problems)
    want = set(pids)
    srcs = cont_sources(root, tag, ckpt)
    if not srcs:
        raise ValueError(f"no source jobs for {tag} on {ckpt} under {root / 'out'}")
    cut, info = [], []
    for t in srcs:
        jd = root / "out" / t / ckpt
        if not (jd / "state" / "DONE").exists():
            raise ValueError(f"source job {t}/{ckpt} is not DONE: continue only finished stages")
        cnt = json.loads((jd / "count.json").read_text()) if (jd / "count.json").exists() else {}
        if cnt.get("complete") is not True:
            raise ValueError(f"source job {t}/{ckpt} is not complete (count.json)")
        spec = json.loads((jd / "spec.json").read_text())
        if spec.get("sampler_sha256") != SAMPLE_PY_SHA256 or (
            spec.get("temperature"), spec.get("top_p")) != (1.0, 1.0):  # fmt: skip
            raise ValueError(f"source job {t}/{ckpt} was not sampled by the pinned sample.py at "
                             "temperature 1.0, top_p 1.0")  # fmt: skip
        spids = [ln.split(":")[0] for ln in (jd / "pids.spec").read_text().split()]
        if prompts_sha256(spids, problems) != spec.get("prompts_sha256"):
            raise ValueError(f"source job {t}/{ckpt}: the problem texts changed since it ran")
        rows, gz = read_gz_rows(jd / "samples.jsonl.gz")
        if not gz["clean"] or gz["dropped"]:
            raise ValueError(f"source job {t}/{ckpt}: samples file not clean ({gz})")
        n = 0
        for r in rows:
            if r.get("finish") == "length" and r["pid"] in want:
                cut.append({"src": t, "pid": r["pid"], "chunk": int(r["chunk"]),
                            "i": int(r.get("i", 0)), "n_tok": int(r["n_tok"])})  # fmt: skip
                n += 1
        info.append({"job": f"{t}/{ckpt}", "samples_sha256": file_sha256(jd / "samples.jsonl.gz"),
                     "rows": len(rows), "cut": n})  # fmt: skip
    keys = [(x["pid"], x["chunk"], x["i"]) for x in cut]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{tag} {ckpt}: two source rows share a (pid, chunk, i)")
    return {"sources": info, "cut": cut, "n_cut": len(cut), "pids": pids, "pidfile": str(pf)}


def project_cont(n_cut: int) -> dict:
    """Durations of a continuation job: central n x 15,000 tokens at 450 tok/s plus 15 min; the
    pessimistic case lets every draw fill the context (32,768 more tokens) at 350 tok/s."""
    central = n_cut * CONT_L / CONT_R + CONT_LOAD_S
    slow = n_cut * 32_768 / CONT_R_SLOW + 1_800
    return {"projected_s": round(central), "pessimistic_s": round(slow),
            "overrun_s": round(1.5 * central),
            "timeout_s": round(max(2 * slow, 7_200))}  # fmt: skip


def cont_env(root: Path, tag: str, ckpt: str, pidfile: str, ckpt_csv: Path | None = None,
             to_job: int | None = None) -> dict:  # fmt: skip
    """Shell assignments of a continuation job (pod side: the source jobs are read)."""
    t = parse_tag(tag)
    if not t["cont"]:
        raise ValueError(f"{tag} is not a continuation tag")
    row = ckpt_row(ckpt_csv or Path(root) / "checkpoints.csv", ckpt)
    plan = cont_plan(root, tag, ckpt, pidfile)
    proj = project_cont(plan["n_cut"])
    return {
        "TAG": tag, "STAGE": tag, "PART": 0, "STAGE_CODE": t["code"], "CK": ckpt,
        "CK_CODE": int(row["code"]), "REPO": row["repo"], "REV": row["revision"],
        "COMMIT": row["commit"], "NSH": int(row["n_shards"]), "WBYTES": int(row["weight_bytes"]),
        "CHUNK0": chunk0_for(tag), "NPIDS": len(plan["pids"]), "N_CUT": plan["n_cut"],
        "PIDS_PATH": plan["pidfile"], "PROJECTED_S": proj["projected_s"],
        "OVERRUN_S": proj["overrun_s"], "TIMEOUT_S": check_timeout(to_job, proj),
        "SOURCES": ",".join(s["job"].split("/")[0] for s in plan["sources"]),
        "SAMPLING": "rl", "TEMPERATURE": 1.0, "TOP_P": 1.0, "SAMPLE_SHA": SAMPLE_PY_SHA256,
        "CONT_SHA": file_sha256(HERE / "math_cont.py"),
    }  # fmt: skip


def cont_spec(root: Path, outdir: Path, tag: str, ckpt: str, pidfile: str, max_model_len: int,
              margin: int, ckpt_csv: Path | None = None) -> dict:  # fmt: skip
    """Pin a continuation job at its first attempt (spec.json; cont.jsonl = the cut draws in
    submission order); a later attempt must find the same sources (sha256 of each samples file),
    pids, settings and continuation script, or it is refused."""
    env = cont_env(root, tag, ckpt, pidfile, ckpt_csv)
    plan = cont_plan(root, tag, ckpt, pidfile)
    spec = {"kind": "continuation", "tag": tag, "ckpt": ckpt, "commit": env["COMMIT"],
            "n_cut": plan["n_cut"], "pids_sha256": file_sha256(plan["pidfile"]),
            "sources": plan["sources"], "sampling": "rl", "temperature": 1.0, "top_p": 1.0,
            "sampler_sha256": env["CONT_SHA"], "prompt_sampler_sha256": SAMPLE_PY_SHA256,
            "max_model_len": int(max_model_len), "margin": int(margin),
            "chunk0": env["CHUNK0"], "draws": 1}  # fmt: skip
    outdir = Path(outdir)
    sp = outdir / "spec.json"
    if sp.exists():
        old = json.loads(sp.read_text())
        diff = {k: (old.get(k), spec.get(k)) for k in CONT_SPEC_KEYS if old.get(k) != spec.get(k)}
        if diff:
            raise ValueError(f"continuation job changed since its first attempt: {diff}")
        return old
    tmp = outdir / "cont.jsonl.tmp"
    tmp.write_text("".join(json.dumps(c) + "\n" for c in plan["cut"]))
    os.replace(tmp, outdir / "cont.jsonl")
    (outdir / "pids.spec").write_text("".join(f"{p}:1\n" for p in plan["pids"]))
    spec["pinned_utc"] = utc()
    sp.write_text(json.dumps(spec, indent=1) + "\n")
    return spec


def cont_count(outdir: Path) -> dict:
    """Completeness of a continuation job: every pinned cut draw continued exactly once."""
    od = Path(outdir)
    spec = json.loads((od / "spec.json").read_text())
    want = {(c["pid"], c["chunk"], c["i"]) for c in _json_lines(od / "cont.jsonl")}
    rows, info = read_gz_rows(od / "samples.jsonl.gz")
    job = f"{spec['tag']}_{spec['ckpt']}"
    seen: dict[tuple, int] = {}
    extra = wrong = fill = ntok = ncont = 0
    for r in rows:
        k = (r.get("pid"), r.get("chunk"), r.get("i", 0))
        if k not in want:
            extra += 1
            continue
        if r.get("job") != job or r.get("model") != spec["ckpt"]:
            wrong += 1
        seen[k] = seen.get(k, 0) + 1
        fill += r.get("finish") == "length"
        ntok += int(r.get("n_tok") or 0)
        ncont += int(r.get("n_cont") or 0)
    present, nu = len(seen), max(len(seen), 1)
    out = {"kind": "continuation", "expected": len(want), "present": present,
           "missing": len(want - set(seen)), "duplicates": sum(v - 1 for v in seen.values()),
           "extra": extra, "wrong_job_or_model": wrong, "rows": len(rows), "gzip": info,
           "cut_share": round(fill / nu, 4), "mean_n_tok": round(ntok / nu, 1),
           "mean_n_cont": round(ncont / nu, 1)}  # fmt: skip
    out["complete"] = (present == len(want) and out["duplicates"] == 0 and extra == 0
                       and wrong == 0)  # fmt: skip
    return out


def cont_budget(n_left: int, pod_created: str, price: float, limit: float,
                cont_l: float = CONT_L, cont_r: float = CONT_R,
                now: float | None = None) -> dict:  # fmt: skip
    """The budget rule of Amendments 2 and 3 for one job: start it only if the money spent so far
    (pod time since pod_created x price) plus its projected cost (its projected hours x the same
    pod price) stays at or below `limit`."""
    import calendar

    t0 = calendar.timegm(time.strptime(pod_created, "%Y-%m-%dT%H:%M:%SZ"))
    now = time.time() if now is None else now
    spent = max(0.0, now - t0) / 3600 * price
    hours = (n_left * cont_l / cont_r + (CONT_LOAD_S if n_left else 0)) / 3600
    cost = hours * price
    return {"spent": round(spent, 2), "hours": round(hours, 2), "cost": round(cost, 2),
            "total": round(spent + cost, 2), "limit": limit, "n_left": n_left,
            "ok": spent + cost <= limit}  # fmt: skip


# --- job environment ------------------------------------------------------------------------------
def job_env(
    root: Path,
    tag: str,
    ckpt: str,
    pidfile: str,
    draws: int,
    tp: int,
    ckpt_csv: Path | None = None,
    to_job: int | None = None,
    sampling: str | None = None,
) -> dict:
    t = parse_tag(tag)
    if t["cont"]:
        raise ValueError(f"{tag} is a continuation job: math_cont.sh runs it, not math_job.sh")
    smp = sampling_for(tag, sampling)
    if not CKPT_RE.match(ckpt):
        raise ValueError(f"bad checkpoint name {ckpt!r}")
    row = ckpt_row(ckpt_csv or root / "checkpoints.csv", ckpt)
    if not 1 <= draws <= MAX_DRAWS:
        raise ValueError(f"draws must be 1-{MAX_DRAWS}")
    if tp not in (1, 2):
        raise ValueError("TENSOR_PARALLEL must be 1 or 2")
    pf = Path(pidfile) if os.path.isabs(pidfile) else root / pidfile
    problems = load_problems(root / "problems" / "problems.jsonl")
    pids = read_pids(pf, problems)
    proj = project(len(pids), draws, tp)
    return {
        "TAG": tag,
        "STAGE": t["stage"],
        "PART": t["part"],
        "STAGE_CODE": t["code"],
        "CK": ckpt,
        "CK_CODE": int(row["code"]),
        "REPO": row["repo"],
        "REV": row["revision"],
        "COMMIT": row["commit"],
        "NSH": int(row["n_shards"]),
        "WBYTES": int(row["weight_bytes"]),
        "CHUNK0": chunk0_for(tag),
        "NPIDS": len(pids),
        "PIDS_PATH": str(pf),
        "PROJECTED_S": proj["projected_s"],
        "OVERRUN_S": proj["overrun_s"],
        "TIMEOUT_S": check_timeout(to_job, proj),
        "PIDS_SHA256": file_sha256(pf),
        "PROMPTS_SHA256": prompts_sha256(pids, problems),
        **smp,
    }


def pin_spec(outdir: Path, env: dict, draws: int) -> dict:
    """Pin the job at its first attempt; refuse a changed job later.
    First attempt: write spec.json and pids.spec (pid:draws lines for sample.py --pids @file). Later
    attempts must have the same pid list, prompts, draws and chunk0 (a changed job is a new job)."""
    spec = {
        "tag": env["TAG"],
        "ckpt": env["CK"],
        "commit": env["COMMIT"],
        "draws": draws,
        "chunk0": env["CHUNK0"],
        "n_pids": env["NPIDS"],
        "pids_sha256": env["PIDS_SHA256"],
        "prompts_sha256": env["PROMPTS_SHA256"],
        "sampling": env["SAMPLING"],
        "temperature": env["TEMPERATURE"],
        "top_p": env["TOP_P"],
        "sampler_sha256": env["SAMPLE_SHA"],
    }
    sp = outdir / "spec.json"
    if sp.exists():
        old = json.loads(sp.read_text())
        diff = {k: (old.get(k), v) for k, v in spec.items() if old.get(k) != v}
        if diff:
            raise ValueError(f"job spec changed since the first attempt: {diff}")
        return old
    pids = read_pids(env["PIDS_PATH"])
    (outdir / "pids.spec").write_text("".join(f"{p}:{draws}\n" for p in pids))
    spec["pinned_utc"] = utc()
    sp.write_text(json.dumps(spec, indent=1) + "\n")
    return spec


# --- weights verify -------------------------------------------------------------------------------
def verify_weights(md: str, repo: str, commit: str, nsh: int, wbytes: int, sha: bool) -> dict:
    """Commit (.sha written by the fetch from the hub), shard count and bytes.
    With sha=True also every shard's sha256 against the hub's LFS sha256 (public metadata, no
    token)."""
    got = (Path(md) / ".sha").read_text().strip() if (Path(md) / ".sha").exists() else None
    sh = sorted(f for f in os.listdir(md) if f.endswith(".safetensors"))
    size = sum(os.path.getsize(os.path.join(md, f)) for f in sh)
    out = {
        "commit_expected": commit,
        "commit_got": got,
        "shards": len(sh),
        "shards_expected": nsh,
        "bytes": size,
        "bytes_expected": wbytes,
        "sha256_checked": False,
    }
    ok = got == commit and len(sh) == nsh and size == wbytes
    if ok and sha:
        from concurrent.futures import ThreadPoolExecutor

        from huggingface_hub import HfApi

        lfs = {
            s.rfilename: s.lfs.sha256
            for s in HfApi().model_info(repo, revision=commit, files_metadata=True).siblings
            if s.lfs
        }
        with ThreadPoolExecutor(min(len(sh), 8)) as ex:
            hashes = dict(
                zip(sh, ex.map(lambda f: file_sha256(os.path.join(md, f)), sh), strict=True)
            )
        bad = [f for f in sh if hashes[f] != lfs.get(f)]
        out.update(sha256_checked=True, sha256_bad=bad)
        ok = ok and not bad
    out["ok"] = ok
    out["utc"] = utc()
    return out


# --- progress / status ----------------------------------------------------------------------------
def _last_line(path: Path, pred=None) -> str | None:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            n = f.tell()
            f.seek(max(0, n - 65536))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    for ln in reversed(lines):
        if ln.strip() and (pred is None or pred(ln)):
            return ln
    return None


def _json_lines(path: Path) -> list[dict]:
    out = []
    try:
        text = Path(path).read_text()
    except OSError:
        return out
    for ln in text.splitlines():
        with contextlib.suppress(ValueError):
            out.append(json.loads(ln))
    return out


SAMPLER_PROGRESS = re.compile(r"\] (\d+)s samples=(\d+) gen_tok=(\d+) tok/s=(\d+) length_cut=(\d+)")


def job_progress(outdir: Path, now: float | None = None) -> dict:
    """One job's live state from its own files (cheap: no decompression)."""
    now = time.time() if now is None else now
    st, lg = outdir / "state", outdir / "logs"
    job = json.loads((outdir / "job.json").read_text()) if (outdir / "job.json").exists() else {}
    atts = _json_lines(st / "attempts.jsonl")
    a = atts[-1] if atts else {}
    k = a.get("attempt")
    phase = (st / "phase").read_text().strip() if (st / "phase").exists() else "-"
    p = {
        "job": f"{outdir.parent.name}/{outdir.name}",
        "phase": phase,
        "attempt": k,
        "seed": a.get("seed"),
        "expected": job.get("expected"),
        "rows": a.get("rows_before"),
    }
    for m in ("DONE", "FAILED", "RUNNING", "DECLINED"):
        if (st / m).exists():
            p["state"] = m
            p["marker"] = (st / m).read_text().strip()
            break
    else:
        p["state"] = "NEW"
    if k is not None:
        ln = _last_line(lg / f"sampler_a{k}.log", lambda s: "samples=" in s and "tok/s=" in s)
        m = SAMPLER_PROGRESS.search(ln or "")
        if m:
            p["rows"] = (a.get("rows_before") or 0) + int(m.group(2))
            p["tok_s_attempt"] = int(m.group(4))
            p["length_cut_attempt"] = int(m.group(5))
        mets = _json_lines(lg / f"metrics_a{k}.jsonl")
        ready = next((x for x in mets if x.get("event") == "engine_ready"), None)
        snaps = [x for x in mets if "num_preemptions" in x]
        if ready:
            p["engine_ready_utc"] = utc(ready["t"])
        elif phase == "sample":
            p["phase"] = "load"
        if snaps:
            s = snaps[-1]
            p.update(
                preemptions=s.get("num_preemptions"),
                running=s.get("running"),
                waiting=s.get("waiting"),
                kv_usage=s.get("kv_cache_usage"),
                gen_tokens=s.get("generation_tokens"),
            )
            if (
                s.get("request_success") is not None
            ):  # one request per draw: finished requests = new rows
                p["rows"] = max(
                    p.get("rows") or 0, (a.get("rows_before") or 0) + int(s["request_success"])
                )
            if len(snaps) >= 2:
                q = snaps[-6] if len(snaps) >= 6 else snaps[0]
                dt = s["t"] - q["t"]
                if (
                    dt > 0
                    and s.get("generation_tokens") is not None
                    and q.get("generation_tokens") is not None
                ):
                    p["tok_s_recent"] = round(
                        (s["generation_tokens"] - q["generation_tokens"]) / dt
                    )
        samp = outdir / "samples.jsonl.gz"
        newest = samp.stat().st_mtime if samp.exists() else 0.0
        start = ready["t"] if ready else None
        if phase == "sample" and start is not None:
            ref = max(newest, start)
            p["no_new_rows_s"] = round(now - ref)
            p["stall"] = (now - ref) > float(
                job.get("stall_s") or os.environ.get("STALL_S", STALL_S)
            )
    if job.get("start_t"):
        p["elapsed_s"] = round(now - job["start_t"])
        p["overrun"] = p["state"] == "RUNNING" and (now - job["start_t"]) > job.get(
            "overrun_s", 1e18
        )
    hb = st / "heartbeat"
    if hb.exists():
        p["heartbeat_age_s"] = round(now - hb.stat().st_mtime)
    pidf = st / "pid"
    if p["state"] == "RUNNING" and pidf.exists():
        try:
            os.kill(int(pidf.read_text().split()[0]), 0)
            p["alive"] = True
        except (OSError, ValueError):
            p["alive"] = False
    return p


def fmt_progress(p: dict) -> str:
    keys = (
        "state",
        "phase",
        "attempt",
        "seed",
        "rows",
        "expected",
        "tok_s_recent",
        "tok_s_attempt",
        "running",
        "waiting",
        "kv_usage",
        "preemptions",
        "length_cut_attempt",
        "no_new_rows_s",
        "elapsed_s",
        "heartbeat_age_s",
        "alive",
    )
    parts = [f"{k}={p[k]}" for k in keys if p.get(k) is not None]
    flags = [f for f in ("stall", "overrun") if p.get(f)]
    return (
        f"{p['job']} "
        + " ".join(parts)
        + ("" if not flags else " FLAGS=" + ",".join(f.upper() for f in flags))
    )


def queue_status(qdir: Path) -> dict:
    st = qdir / "state"
    q = {"queue": qdir.name}
    for m in ("DONE", "STOPPED", "RUNNING"):
        if (st / m).exists():
            q["state"] = m
            break
    else:
        q["state"] = "NEW"
    q["current"] = (st / "current").read_text().strip() if (st / "current").exists() else "-"
    q["gpus"] = (st / "gpus").read_text().strip() if (st / "gpus").exists() else "-"
    lines = queue_lines(qdir / "queue.txt")
    q["lines"] = len(lines)
    pidf = st / "pid"
    if q["state"] == "RUNNING" and pidf.exists():
        try:
            os.kill(int(pidf.read_text().split()[0]), 0)
            q["alive"] = True
        except (OSError, ValueError):
            q["alive"] = False
    return q


def status(root: Path, tag: str | None = None, as_json: bool = False) -> str:
    out_lines, data = [], {"jobs": [], "queues": []}
    for qd in sorted((root / "queues").glob("*/")):
        q = queue_status(qd)
        data["queues"].append(q)
        out_lines.append("queue " + " ".join(f"{k}={v}" for k, v in q.items()))
    for jd in sorted((root / "out").glob("*/*/")):
        if tag and jd.parent.name != tag:
            continue
        p = job_progress(jd)
        if (jd / "count.json").exists():
            c = json.loads((jd / "count.json").read_text())
            p.update(
                count_present=c.get("present"),
                count_expected=c.get("expected"),
                complete=c.get("complete"),
                cut_share=c.get("cut_share"),
                mean_n_tok=c.get("mean_n_tok"),
            )
        data["jobs"].append(p)
        s = fmt_progress(p)
        if "complete" in p:
            s += (
                f" count={p['count_present']}/{p['count_expected']} complete={p['complete']} "
                f"cut_share={p['cut_share']} mean_n_tok={p['mean_n_tok']}"
            )
        out_lines.append("job " + s)
    if as_json:
        return json.dumps(data)
    return "\n".join(out_lines) if out_lines else "no queues or jobs"


# --- seeds on a second pod ------------------------------------------------------------------------
def seed_guard(mp_data: Path, alias: str, lines: list[list[str]], pod_offset: int = 0) -> list[str]:
    """Refusals for jobs that another pod already ran. Attempt numbers restart at 0 on a new pod,
    so the same (tag, checkpoint) there would reuse the first pod's seeds. A job counts as run
    elsewhere when any $MP_DATA/runs_rp-*/out/<tag>/<ckpt>/ other than this alias's holds rows, a
    job record or attempts; it may run here only with a pod offset that none of those attempts
    used. (Rows of a job that was never fetched cannot be seen: fetch each stage when it ends.)
    The same alias continues its own attempt numbers and is not checked."""
    out = []
    for tag, ck, *_ in lines:
        used: dict[int, list[str]] = {}
        for rd in sorted(Path(mp_data).glob("runs_rp-*")):
            if rd.name == f"runs_{alias}":
                continue
            jd = rd / "out" / tag / ck
            marks = ("samples.jsonl.gz", "job.json", "spec.json", "state/attempts.jsonl")
            if not any((jd / f).exists() for f in marks):
                continue
            offs = {
                int(a.get("seed_pod_offset", 0)) for a in _json_lines(jd / "state/attempts.jsonl")
            }
            for o in offs or {0}:
                used.setdefault(o, []).append(rd.name[len("runs_") :])
        if pod_offset in used:
            out.append(
                f"SEED_REUSE {tag}/{ck}: already run on {', '.join(used[pod_offset])} with pod "
                f"offset {pod_offset} (offsets used: {sorted(used)}); rerun it here only with "
                f"SEED_POD_OFFSET=<unused 1-{MAX_POD_OFFSET}>, and never analyse the first "
                "pod's partial rows"
            )
    return out


# --- queues ---------------------------------------------------------------------------------------
def queue_lines(path: Path) -> list[list[str]]:
    """Lines '<tag> <ckpt> <pidfile> <draws>' (blank and # lines ignored)."""
    out = []
    try:
        for ln in Path(path).read_text().splitlines():
            s = ln.split("#", 1)[0].strip()
            if s:
                f = s.split()
                if len(f) != 4:
                    raise ValueError(f"{path}: want '<tag> <ckpt> <pidfile> <draws>', got {s!r}")
                out.append(f)
    except FileNotFoundError:
        pass
    return out


def validate_queue(path: Path, root: Path, ckpt_csv: Path | None = None) -> list[list[str]]:
    lines = queue_lines(path)
    seen = set()
    for tag, ck, pf, k in lines:
        if is_cont(tag):
            cont_line_check(root, tag, ck, pf, k, ckpt_csv)
        else:
            job_env(root, tag, ck, pf, int(k), 1, ckpt_csv)
        if (tag, ck) in seen:
            raise ValueError(f"{path}: job {tag} {ck} listed twice")
        seen.add((tag, ck))
    return lines


def needed(root: Path, ckpt: str, skip_queue: str | None = None, skip_upto: int = 0) -> list[str]:
    """Lines '<queue>:<n>' with a not-DONE job on `ckpt`.
    Counted: the calling queue `skip_queue` after its line `skip_upto`, and every other queue that
    is RUNNING (marker present and process alive). A queue that is not running (never started,
    refused, ended or stopped) holds no claim: if it is started again it downloads what it needs.
    A checkpoint listed in meta/hold_weights (math_lib.py hold; Amendment 2: the ladder's s0100
    and s0500) is needed by 'hold'. Queues' cleanup calls this before every deletion, so a hold
    written while a queue runs protects the weights from that queue too."""
    who = ["hold"] if ckpt in holds(root) else []
    for qd in sorted((root / "queues").glob("*/")):
        if qd.name != skip_queue:
            qs = queue_status(qd)
            if qs["state"] != "RUNNING" or qs.get("alive") is False:
                continue
        for i, (tag, ck, _, _) in enumerate(queue_lines(qd / "queue.txt"), 1):
            if ck != ckpt or (qd.name == skip_queue and i <= skip_upto):
                continue
            if not (root / "out" / tag / ck / "state" / "DONE").exists():
                who.append(f"{qd.name}:{i}")
    return who


HOLD_FILE = "meta/hold_weights"


def holds(root: Path) -> list[str]:
    """Checkpoints whose weights no queue may delete (one name per line in meta/hold_weights)."""
    p = Path(root) / HOLD_FILE
    try:
        names = [ln.split("#", 1)[0].strip() for ln in p.read_text().splitlines()]
    except OSError:
        return []
    return [n for n in names if n]


def hold(root: Path, action: str, ckpts: list[str]) -> list[str]:
    """add | release checkpoints in meta/hold_weights (atomic rewrite under meta/hold.lock).
    Releasing deletes nothing: a later cleanup of a queue with DELETE_WEIGHTS=1 may."""
    import fcntl

    if action not in ("add", "release"):
        raise ValueError("hold action must be add or release")
    for c in ckpts:
        if not CKPT_RE.match(c):
            raise ValueError(f"bad checkpoint name {c!r}")
    meta = Path(root) / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    with open(meta / "hold.lock", "a+") as lk:  # a readable and writable fd (the NFS lock rule)
        fcntl.flock(lk, fcntl.LOCK_EX)
        cur = holds(root)
        new = [c for c in cur if c not in ckpts] if action == "release" else cur
        if action == "add":
            new = cur + [c for c in ckpts if c not in cur]
        tmp = meta / "hold_weights.tmp"
        tmp.write_text("".join(f"{c}\n" for c in new))
        os.replace(tmp, Path(root) / HOLD_FILE)
    return new


def disk_used(root: Path, models: Path, ckpt_csv: Path) -> dict:
    """Bytes under the models and out trees, with an unfinished checkpoint download counted at its
    full size."""
    rows = ckpt_rows(ckpt_csv)
    used = 0
    for d in [models, root / "out"]:
        for dp, _, fs in os.walk(d):
            for f in fs:
                with contextlib.suppress(OSError):
                    used += os.path.getsize(os.path.join(dp, f))
    for name, r in rows.items():
        md = models / name
        if md.exists() and not (md / ".complete").exists():
            have = sum(
                os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(md) for f in fs
            )
            used += max(0, int(r["weight_bytes"]) - have)
    return {"used_bytes": used, "used_gb": round(used / 1e9, 1)}


DISK_MARGIN_GB = 10


def disk_claim(root: Path, models: Path, ckpt_csv: Path, ckpt: str, volume_gb: float) -> dict:
    """Claim room for one checkpoint download, atomically across lanes: under an exclusive lock
    on <models>/.disk.lock, if <models>/<ckpt> already exists it is already counted (complete, or
    an unfinished download at its full size); otherwise, if used + its weight bytes + a 10 GB
    margin fit in volume_gb, create the (empty) folder, which disk_used then counts at full size,
    so a second lane checking next sees the claim. Used by a job before its own download and by a
    queue's prefetch."""
    import fcntl

    row = ckpt_row(ckpt_csv, ckpt)
    models.mkdir(parents=True, exist_ok=True)
    with open(models / ".disk.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        used = disk_used(root, models, ckpt_csv)["used_bytes"]
        md = models / ckpt
        out = {"ckpt": ckpt, "used_gb": round(used / 1e9, 1), "volume_gb": volume_gb,
               "need_gb": round(int(row["weight_bytes"]) / 1e9, 1)}  # fmt: skip
        if md.exists():
            out.update(ok=True, why="already present or claimed (counted)")
        elif (used + int(row["weight_bytes"])) / 1e9 + DISK_MARGIN_GB <= volume_gb:
            md.mkdir()
            out.update(ok=True, why="claimed")
        else:
            out.update(ok=False, why=f"used + need + {DISK_MARGIN_GB} GB > {volume_gb} GB")
    return out


def watch_lines(prev: dict | None, cur: dict, hb_stale_s: int = 600) -> list[str]:
    """Alarm and event lines for the serrano watchdog from two `status --json` snapshots. Reports
    only."""
    out = []
    pj = {j["job"]: j for j in (prev or {}).get("jobs", [])}
    pq = {q["queue"]: q for q in (prev or {}).get("queues", [])}
    for j in cur.get("jobs", []):
        name, old = j["job"], pj.get(j["job"], {})
        if j.get("state") == "RUNNING":
            if j.get("alive") is False:
                out.append(f"DEAD {name}: RUNNING marker but the job process is gone")
            if j.get("stall"):
                out.append(
                    f"STALL {name}: no new rows for {j.get('no_new_rows_s')} s "
                    f"(recent tok/s {j.get('tok_s_recent')}, running {j.get('running')}); "
                    "the job keeps running"
                )
            if j.get("overrun"):
                out.append(f"OVERRUN {name}: elapsed {j.get('elapsed_s')} s; the job keeps running")
            if (j.get("heartbeat_age_s") or 0) > hb_stale_s:
                out.append(f"STALL_HEARTBEAT {name}: heartbeat {j['heartbeat_age_s']} s old")
        if j.get("state") != old.get("state") and j.get("state") in ("DONE", "FAILED"):
            out.append(f"{j['state']} {name}: {j.get('marker', '')}")
    for q in cur.get("queues", []):
        old = pq.get(q["queue"], {})
        if q.get("state") != old.get("state") and q.get("state") in ("DONE", "STOPPED"):
            out.append(f"QUEUE_{q['state']} {q['queue']}")
        if q.get("state") == "RUNNING" and q.get("alive") is False:
            out.append(f"QUEUE_DEAD {q['queue']}: RUNNING marker but the queue process is gone")
    return out


def anything_running(cur: dict) -> bool:
    return any(
        q.get("state") == "RUNNING" and q.get("alive") is not False for q in cur.get("queues", [])
    ) or any(
        j.get("state") == "RUNNING" and j.get("alive") is not False for j in cur.get("jobs", [])
    )


# --- push scan ------------------------------------------------------------------------------------
FORBIDDEN_NAME = re.compile(
    r"(textbook72|test_13_20|test_21_30|credential|secret|\.env$|id_rsa|id_ecdsa|id_ed25519|"
    r"\.pem$|\.key$|token)",
    re.I,
)
TOKEN_LIKE = re.compile(
    rb"(hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9_-]{30,}|"
    rb"rpa_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16})"
)


def scan(root: Path) -> list[str]:
    """Paths under `root` whose name looks sealed or secret, or whose content holds a token-like
    string."""
    bad = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = Path(dp) / f
            rel = str(p.relative_to(root))
            if FORBIDDEN_NAME.search(rel):
                bad.append(f"name: {rel}")
                continue
            try:
                if TOKEN_LIKE.search(p.read_bytes()):
                    bad.append(f"content: {rel}")
            except OSError:
                bad.append(f"unreadable: {rel}")
    return bad


# --- CLI ------------------------------------------------------------------------------------------
def _emit_env(d: dict) -> None:
    for k, v in d.items():
        print(f"{k}={shlex.quote(str(v))}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("job-env", help="validate a job; print shell assignments")
    s.add_argument("root")
    s.add_argument("tag")
    s.add_argument("ckpt")
    s.add_argument("pidfile")
    s.add_argument("draws", type=int)
    s.add_argument("--tp", type=int, default=1)
    s.add_argument("--ckpt-csv", default=None)
    s.add_argument("--to-job", type=int, default=None)
    s.add_argument("--sampling", default=None, help="rl | eval (eval: stage F only)")
    s = sub.add_parser("seed")
    s.add_argument("tag")
    s.add_argument("ckpt_code", type=int)
    s.add_argument("attempt", type=int)
    s.add_argument("--pod-offset", type=int, default=0)
    s = sub.add_parser("seed-guard", help="refuse jobs another pod already ran (serrano)")
    s.add_argument("mp_data")
    s.add_argument("alias")
    s.add_argument("queue_file")
    s.add_argument("--pod-offset", type=int, default=0)
    s = sub.add_parser("pin-spec")
    s.add_argument("root")
    s.add_argument("outdir")
    s.add_argument("tag")
    s.add_argument("ckpt")
    s.add_argument("pidfile")
    s.add_argument("draws", type=int)
    s.add_argument("--ckpt-csv", default=None)
    s.add_argument("--sampling", default=None)
    s = sub.add_parser("count")
    s.add_argument("outdir")
    s.add_argument("--write", action="store_true", help="write count.json; print one summary line")
    s = sub.add_parser("repair")
    s.add_argument("samples")
    s = sub.add_parser("eval-sampler", help="checked copy of sample.py at T 0.6, top_p 0.95 (F)")
    s.add_argument("src")
    s.add_argument("dst")
    s = sub.add_parser("censor", help="quarantine length-selected draws of an interrupted attempt")
    s.add_argument("outdir")
    s.add_argument("attempt", type=int)
    s.add_argument("--tau", type=float, default=CENSOR_TAU_S)
    s.add_argument("--max-num-seqs", type=int, required=True)
    s = sub.add_parser("verify-weights")
    s.add_argument("md")
    s.add_argument("repo")
    s.add_argument("commit")
    s.add_argument("nsh", type=int)
    s.add_argument("wbytes", type=int)
    s.add_argument("--sha256", action="store_true")
    s = sub.add_parser("progress")
    s.add_argument("outdir")
    s = sub.add_parser("status")
    s.add_argument("root")
    s.add_argument("tag", nargs="?")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("scan")
    s.add_argument("root")
    s = sub.add_parser("disk")
    s.add_argument("root")
    s.add_argument("models")
    s.add_argument("ckpt_csv")
    s = sub.add_parser("disk-claim", help="claim room for a checkpoint download (exit 1: no room)")
    s.add_argument("root")
    s.add_argument("models")
    s.add_argument("ckpt_csv")
    s.add_argument("ckpt")
    s.add_argument("--volume-gb", type=float, default=250)
    s = sub.add_parser("queue-lines")
    s.add_argument("queue_file")
    s.add_argument("--validate-root", default=None)
    s.add_argument("--ckpt-csv", default=None)
    s = sub.add_parser("needed")
    s.add_argument("root")
    s.add_argument("ckpt")
    s.add_argument("--skip-queue", default=None)
    s.add_argument("--skip-upto", type=int, default=0)
    s = sub.add_parser(
        "watch-diff", help="alarm lines from two status --json files (prev may be missing)"
    )
    s.add_argument("prev")
    s.add_argument("cur")
    s = sub.add_parser("cont-env", help="validate a continuation job; print shell assignments")
    s.add_argument("root")
    s.add_argument("tag")
    s.add_argument("ckpt")
    s.add_argument("pidfile")
    s.add_argument("--ckpt-csv", default=None)
    s.add_argument("--to-job", type=int, default=None)
    s = sub.add_parser("cont-spec", help="pin a continuation job (spec.json, cont.jsonl)")
    s.add_argument("root")
    s.add_argument("outdir")
    s.add_argument("tag")
    s.add_argument("ckpt")
    s.add_argument("pidfile")
    s.add_argument("--max-model-len", type=int, default=CONT_MAX_MODEL_LEN)
    s.add_argument("--margin", type=int, default=CONT_MARGIN)
    s.add_argument("--ckpt-csv", default=None)
    s = sub.add_parser("cont-budget", help="the budget rule for one job (exit 7: declined)")
    s.add_argument("outdir", help="the continuation job's folder (its pinned cut draws)")
    s.add_argument("--pod-created", required=True)
    s.add_argument("--price", type=float, required=True)
    s.add_argument("--limit", type=float, required=True)
    s.add_argument("--cont-l", type=float, default=CONT_L)
    s.add_argument("--cont-r", type=float, default=CONT_R)
    s = sub.add_parser("hold", help="add | release | list checkpoints no queue may delete")
    s.add_argument("root")
    s.add_argument("action", choices=["add", "release", "list"])
    s.add_argument("ckpts", nargs="*")
    s = sub.add_parser("summary", help="attempt summary from a finished sampler run")
    s.add_argument("outdir")
    s.add_argument("attempt", type=int)
    s.add_argument("rc", type=int)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "job-env":
            _emit_env(
                job_env(
                    Path(a.root),
                    a.tag,
                    a.ckpt,
                    a.pidfile,
                    a.draws,
                    a.tp,
                    Path(a.ckpt_csv) if a.ckpt_csv else None,
                    a.to_job,
                    a.sampling,
                )
            )
        elif a.cmd == "seed":
            print(seed_for(a.tag, a.ckpt_code, a.attempt, a.pod_offset))
        elif a.cmd == "seed-guard":
            bad = seed_guard(
                Path(a.mp_data), a.alias, queue_lines(Path(a.queue_file)), a.pod_offset
            )
            print("\n".join(bad) if bad else f"SEED_GUARD_OK pod_offset={a.pod_offset}")
            return 1 if bad else 0
        elif a.cmd == "pin-spec":
            env = job_env(
                Path(a.root),
                a.tag,
                a.ckpt,
                a.pidfile,
                a.draws,
                1,
                Path(a.ckpt_csv) if a.ckpt_csv else None,
                None,
                a.sampling,
            )
            print(json.dumps(pin_spec(Path(a.outdir), env, a.draws)))
        elif a.cmd == "count":
            od = Path(a.outdir)
            spec = json.loads((od / "spec.json").read_text())
            pids = [ln.split(":")[0] for ln in (od / "pids.spec").read_text().split()]
            if spec.get("kind") == "continuation":
                c = cont_count(od)
            else:
                c = count(
                    od / "samples.jsonl.gz",
                    pids,
                    spec["draws"],
                    spec["chunk0"],
                    f"{spec['tag']}_{spec['ckpt']}",
                    spec["ckpt"],
                )
            c["sampling"] = sampling_evidence(od, spec)
            if spec.get("kind") == "continuation" and c["expected"] == 0:
                c["sampling"]["ok"] = True  # nothing to continue: no engine was started
            c["complete"] = c["complete"] and c["sampling"]["ok"]
            c["utc"] = utc()
            if a.write:
                tmp = od / "count.json.tmp"
                tmp.write_text(json.dumps(c, indent=1) + "\n")
                os.replace(tmp, od / "count.json")
                print(
                    f"present={c['present']}/{c['expected']} missing={c['missing']} "
                    f"duplicates={c['duplicates']} "
                    f"extra={c['extra']} complete={c['complete']} cut_share={c['cut_share']} "
                    f"mean_n_tok={c['mean_n_tok']} sampling={c['sampling']['sampling']} "
                    f"T={c['sampling']['temperature']} top_p={c['sampling']['top_p']} "
                    f"settings_ok={c['sampling']['ok']}"
                )
            else:
                print(json.dumps(c))
            return 0 if c["complete"] else 31
        elif a.cmd == "repair":
            print(json.dumps(repair(a.samples)))
        elif a.cmd == "eval-sampler":
            print(f"EVAL_SAMPLER_OK {a.dst} sha256={make_eval_sampler(a.src, a.dst)}")
        elif a.cmd == "censor":
            r = censor(Path(a.outdir), a.attempt, a.tau, a.max_num_seqs)
            print(json.dumps({k: v for k, v in r.items() if k != "quarantined_rids"}))
        elif a.cmd == "verify-weights":
            r = verify_weights(a.md, a.repo, a.commit, a.nsh, a.wbytes, a.sha256)
            print(json.dumps(r))
            return 0 if r["ok"] else 1
        elif a.cmd == "progress":
            print(fmt_progress(job_progress(Path(a.outdir))))
        elif a.cmd == "status":
            print(status(Path(a.root), a.tag, a.json))
        elif a.cmd == "scan":
            bad = scan(Path(a.root))
            print("\n".join(bad) if bad else "SCAN_OK")
            return 1 if bad else 0
        elif a.cmd == "disk":
            print(json.dumps(disk_used(Path(a.root), Path(a.models), Path(a.ckpt_csv))))
        elif a.cmd == "disk-claim":
            r = disk_claim(Path(a.root), Path(a.models), Path(a.ckpt_csv), a.ckpt, a.volume_gb)
            print(json.dumps(r))
            return 0 if r["ok"] else 1
        elif a.cmd == "queue-lines":
            lines = (
                validate_queue(
                    Path(a.queue_file),
                    Path(a.validate_root),
                    Path(a.ckpt_csv) if a.ckpt_csv else None,
                )
                if a.validate_root
                else queue_lines(Path(a.queue_file))
            )
            for ln in lines:
                print(" ".join(ln))
        elif a.cmd == "needed":
            print(" ".join(needed(Path(a.root), a.ckpt, a.skip_queue, a.skip_upto)))
        elif a.cmd == "summary":
            print(json.dumps(attempt_summary(Path(a.outdir), a.attempt, a.rc)))
        elif a.cmd == "cont-env":
            _emit_env(cont_env(Path(a.root), a.tag, a.ckpt, a.pidfile,
                               Path(a.ckpt_csv) if a.ckpt_csv else None, a.to_job))  # fmt: skip
        elif a.cmd == "cont-spec":
            sp = cont_spec(Path(a.root), Path(a.outdir), a.tag, a.ckpt, a.pidfile,
                           a.max_model_len, a.margin,
                           Path(a.ckpt_csv) if a.ckpt_csv else None)  # fmt: skip
            print(json.dumps({k: sp[k] for k in ("tag", "ckpt", "n_cut", "sampler_sha256")}))
        elif a.cmd == "cont-budget":
            od = Path(a.outdir)
            n_cut = len(_json_lines(od / "cont.jsonl"))
            have = cont_count(od)["present"] if (od / "samples.jsonl.gz").exists() else 0
            r = cont_budget(n_cut - have, a.pod_created, a.price, a.limit, a.cont_l, a.cont_r)
            print(json.dumps(r))
            return 0 if r["ok"] else 7
        elif a.cmd == "hold":
            if a.action == "list":
                print(" ".join(holds(Path(a.root))))
            else:
                print("HOLD " + " ".join(hold(Path(a.root), a.action, a.ckpts)))
        elif a.cmd == "watch-diff":
            prev = json.loads(Path(a.prev).read_text()) if Path(a.prev).exists() else None
            cur = json.loads(Path(a.cur).read_text())
            for ln in watch_lines(prev, cur):
                print(ln)
            print("RUNNING" if anything_running(cur) else "IDLE")
    except (ValueError, KeyError, OSError) as e:
        print(f"ERROR {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    return 0


VLLM_KV = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
VLLM_CONC = re.compile(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x")


def attempt_summary(outdir: Path, k: int, rc: int) -> dict:
    lg = outdir / "logs"
    txt = ""
    with contextlib.suppress(OSError):
        txt = (lg / f"sampler_a{k}.log").read_text(errors="replace")
    out: dict = {"attempt": k, "rc": rc, "utc": utc()}
    m = VLLM_KV.search(txt)
    if m:
        out["kv_cache_tokens"] = int(m.group(1).replace(",", ""))
    m = VLLM_CONC.search(txt)
    if m:
        out["max_concurrency"] = float(m.group(2))
    metas = [ln for ln in txt.splitlines() if ln.startswith("{") and '"tok_per_s"' in ln]
    if metas:
        try:
            meta = json.loads(metas[-1])
            out.update(
                {
                    x: meta.get(x)
                    for x in (
                        "samples",
                        "gen_tokens",
                        "length_cut",
                        "t_load_s",
                        "t_gen_s",
                        "tok_per_s",
                        "n_requests",
                        "seed",
                    )
                }
            )
        except ValueError:
            pass
    mets = [x for x in _json_lines(lg / f"metrics_a{k}.jsonl") if "num_preemptions" in x]
    if mets:
        out["preemptions"] = mets[-1].get("num_preemptions")
        out["max_running"] = max((x.get("running") or 0) for x in mets)
        out["max_kv_usage"] = max((x.get("kv_cache_usage") or 0) for x in mets)
    return out


if __name__ == "__main__":
    sys.exit(main())
