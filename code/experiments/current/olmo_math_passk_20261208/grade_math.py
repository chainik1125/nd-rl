"""Grade the sampler's maths responses: the RL reward as Ai2 computed it, and the stated answer.

Two grades per sample:

`rl` (sensitivity): the colleague's `grade_rl` from `olmo32/grade.py`, unchanged: open-instruct's
  MathVerifier on the whole response (thinking included; last \\boxed{}, else a "Final Answer: The
  final answer is" phrase, else the last $...$), run off the main thread as the RL run did. It is
  imported from a pinned copy of his `grade.py` and `oi_math_utils.py` (directory from the
  environment variable OLMO32_DIR, default below); the two files' SHA-256 must match commit
  8e744a89, so an edited copy is refused.

`final` (PRIMARY): the answer the response states after its thinking. The text after the last
  "</think>" (no "</think>" -> not credited); in it the last \\boxed{...} (balanced braces), else
  the last line with an explicit "Answer:" / "answer is" / "final answer is" followed by a
  value; nothing else. For a
  reference with several values (e.g. two roots), the last k boxed answers are combined when the
  last box holds fewer than the k values. The stated answer is compared with the reference:
  - integer references: cleaned (dollar signs, spaces and thin spaces, \\! \\, \\; , thousands
    separators, \\text{} wrappers, degree signs, a trailing period, a leading "x =") and parsed as
    a Python int, compared exactly; otherwise the stated expression must evaluate EXACTLY to the
    integer (sympy, rational arithmetic, e.g. \\dfrac{140}{2} or 2^{10}).
  - expression references: exact symbolic equivalence (sympy via latex2sympy2_extended, decimals
    turned into exact fractions first), values of a multi-value answer matched as an unordered
    set; where sympy cannot simplify the difference to 0, a 100-digit numerical check that
    requires agreement to 1e-50 (relative AND absolute), only for values of modulus below 1e40 and
    never between two rationals. Records which route credited the answer in `final_how`.
  Every sympy comparison runs in a separate worker process with a hard time limit and a memory
  limit, so one pathological string cannot hang or exhaust the run; on a parser failure or time
  out `final` is False and `final_err` says why.

  Also accepted when the reference has none of it: a trailing "\\pmod{1000}", a trailing
  one-letter unit in \\text{}; digits grouped by commas or spaces; a repeating decimal
  0.\\overline{4}. Rejected: several values or a multi-assignment ("x = 102, y = 103") against
  a single value; values separated by \\quad count as several values.

Also recorded: `cut` (finish == "length"); `truncated` (cut, or finished without a stated answer,
`</think>` missing included) and `ending` (cut | premature | answered); `final_err_kind` (timeout |
worker | extract | values | parse); `final_dan` (the colleague's integer-only `grade_final`, for
comparison with his AIME runs); with --main his diagnostic `main` grade. A truncated or
unparsable input line is an error.

Input: the sampler's records (jsonl or jsonl.gz; fields pid, model, rev, job, chunk, i, n_tok,
finish, text) and problems.jsonl (pid, answer, answer_type). Output: one row per sample, no text.

Usage:
  python grade_math.py SAMPLES [SAMPLES ...] --out graded.jsonl [--problems problems/problems.jsonl]
  python grade_math.py --selftest [--problems problems/problems.jsonl]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import re
import select
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
PROBLEMS = HERE / "problems" / "problems.jsonl"
OLMO32_DEFAULT = "/scratch/cowifornia/nd-rl/olmo_elicit/ext/nd-takehome/olmo32"
OLMO32_ENV = "OLMO32_DIR"
#: SHA-256 of the colleague's files at commit 8e744a89 (nd-takehome)
PINNED = {
    "grade.py": "7515f1819b43d0a74c808f425275666a0f09d9594dd785d0de1db9f8288e378a",
    "oi_math_utils.py": "757ea66e5367d76656aa93b8a7365bd47084f4517eed144bf258fc3ea73d7f09",
}
TIMEOUT_S = 10.0
WORKER_MEM_BYTES = 4 << 30
NUM_DIGITS = 100
NUM_TOL = 1e-50
NUM_MAX = 1e40
ROW_KEYS = ("pid", "model", "rev", "job", "chunk", "i", "n_tok", "finish")

# ------------------------------------------------------------------------------ colleague's grader


def olmo32_dir() -> Path:
    return Path(os.environ.get(OLMO32_ENV, OLMO32_DEFAULT))


def load_dan(directory: Path | None = None, *, check: bool = True) -> ModuleType:
    """Import the colleague's grade.py (which imports oi_math_utils.py from its own directory)."""
    d = Path(directory) if directory is not None else olmo32_dir()
    if check:
        for name, want in PINNED.items():
            got = hashlib.sha256((d / name).read_bytes()).hexdigest()
            if got != want:
                raise RuntimeError(f"{d / name}: sha256 {got} is not the pinned {want}")
    spec = importlib.util.spec_from_file_location("olmo32_grade_pinned", d / "grade.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    saved = list(sys.path)
    try:
        spec.loader.exec_module(mod)  # it puts its own directory first on sys.path
    finally:
        sys.path[:] = saved  # so his analyze.py etc. never shadow ours
    return mod


# ------------------------------------------------------------------------------------- extraction

THINK_END = "</think>"
_BOX = re.compile(r"\\(?:boxed|fbox)\b")
_ANS = re.compile(
    r"(?i)(?:\bfinal\s+answer|\banswer)\s*(?:\*\*|__)?\s*(?:is\b\s*:?|:|=)\s*(?:\*\*|__)?"
)
_MATH = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)


def boxed_all(text: str) -> list[str | None]:
    """Contents of every \\boxed{...} / \\fbox{...} in order (None for an unbalanced one)."""
    out: list[str | None] = []
    for m in _BOX.finditer(text):
        j = m.end()
        while j < len(text) and text[j] in " \t":
            j += 1
        if j < len(text) and text[j] == "{":
            depth = 0
            for k in range(j, len(text)):
                if text[k] == "{":
                    depth += 1
                elif text[k] == "}":
                    depth -= 1
                    if depth == 0:
                        out.append(text[j + 1 : k])
                        break
            else:
                out.append(None)
        else:  # "\boxed 70": the next token
            t = re.match(r"[^\s$]+", text[j:])
            out.append(t.group(0) if t else None)
    return out


_HAS_VALUE = re.compile(r"\d|\$|\\\(|\\(?:frac|sqrt|pi|infty)|[π√]")


def answer_line(tail: str) -> str | None:
    """The span after the last explicit answer phrase, on the last line that has one followed by
    a value (later answer-phrase lines without a value, "I hope the answer is clear", are
    ignored)."""
    for ln in reversed(tail.splitlines()):
        ms = list(_ANS.finditer(ln))
        if ms and _HAS_VALUE.search(ln[ms[-1].end() :]):
            return ln[ms[-1].end() :]
    return None


def math_span(span: str) -> str:
    """The last $...$ / \\(...\\) / \\[...\\] segment of a span, else the span itself."""
    segs = [next(g for g in m.groups() if g is not None) for m in _MATH.finditer(span)]
    return segs[-1] if segs else span


@dataclass
class Extracted:
    think_end: bool
    where: str | None = None
    ans: str | None = None
    err: str | None = None


def extract_final(text: str, n_values: int = 1) -> Extracted:
    if THINK_END not in text:
        return Extracted(False)
    tail = text.rsplit(THINK_END, 1)[1]
    boxes = boxed_all(tail)
    if boxes:
        last = boxes[-1]
        if last is None:
            return Extracted(True, "boxed", None, "unbalanced \\boxed")
        if not last.strip():
            return Extracted(True, "boxed", None, "empty \\boxed")
        if n_values > 1 and len(split_values(clean(last))) < n_values <= len(boxes):
            several = boxes[-n_values:]
            if all(b is not None and b.strip() for b in several):
                return Extracted(True, "boxed_multi", ", ".join(b for b in several if b))
        return Extracted(True, "boxed", last)
    span = answer_line(tail)
    if span is not None:
        ans = math_span(span).strip().strip("*").strip()
        if ans:
            return Extracted(True, "line", ans)
        return Extracted(True, "line", None, "empty answer line")
    return Extracted(True, None, None)


# ---------------------------------------------------------------------------------- normalisation

_SPACES = ("\\!", "\\,", "\\;", "\\:", "\\>", "\\ ", "~", "\\displaystyle",
           "\u2009", "\u202f", "\u00a0", "\u2006", "\u200a", "\u2007")  # fmt: skip
#: \quad between values separates them ("x = 3 \quad y = 5" is two values)
_QUAD = re.compile(r"\\q?quad(?![A-Za-z])")
_LEFT_RIGHT = re.compile(r"\\(?:left|right|big|Big|bigg|Bigg)(?![A-Za-z])")
_DEGREES = ("^{\\circ}", "^\\circ", "^{°}", "°", "\\degree", "^{\\degree}")
_WRAP = re.compile(
    r"\\(?:text|textbf|textrm|textit|textnormal|mathrm|mathbf|mathit|mbox|operatorname)\s*\{"
)
_INT = re.compile(r"[+-]?\d+")
_THOUSANDS = re.compile(r"[+-]?\d{1,3}(?:(?:,\d{3})+|(?: \d{3})+)")
_DEC = re.compile(r"(?<![\d.])(\d*)\.(\d+)(?![\d.])")
_REPEAT = re.compile(r"(?<![\d.])(\d*)\.(\d*)\\(?:overline|bar)\s*\{(\d+)\}")
_PMOD = re.compile(
    r"\s*(?:\\pmod\s*\{[^{}]*\}|\\pmod\s*\d+|\(\s*\\(?:bmod|mod)\s*\{?\d+\}?\s*\)"
    r"|\\(?:bmod|mod)\s*\{?\d+\}?)\s*\.?\s*$"
)
#: a trailing one-letter unit, "5\text{ m}" (not e or i, which are numbers)
_UNIT1 = re.compile(r"^(.*?\S)\s*\\(?:text|textrm|mbox)\s*\{\s*([A-DF-HJ-Za-df-hj-z])\s*\}\s*$")
_SCI = re.compile(r"([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)")
_TRAIL_WORDS = re.compile(r"(?:\s+[A-Za-z]{2,})+\s*$")


def _unwrap_text(s: str) -> str:
    """\\text{70} -> 70; \\text{ and } / \\text{or} -> ','; \\text{ ways} (words) -> ''."""
    while True:
        m = _WRAP.search(s)
        if not m:
            return s
        depth, k = 0, m.end() - 1
        for k in range(m.end() - 1, len(s)):
            if s[k] == "{":
                depth += 1
            elif s[k] == "}":
                depth -= 1
                if depth == 0:
                    break
        else:
            return s[: m.start()] + s[m.end() :]
        inner = s[m.end() : k]
        word = inner.strip().lower()
        end = k + 1
        if word in ("and", "or"):
            rep = ","
        elif re.fullmatch(r"[A-Za-z][A-Za-z\s.]+", inner.strip()) and len(word) > 1:
            rep = " "  # a unit or a word, with its exponent (\text{ cm}^2)
            unit_pow = re.match(r"\s*\^\s*(?:\{\s*\d\s*\}|\d)", s[end:])
            if unit_pow:
                end += unit_pow.end()
        else:
            rep = inner
        s = s[: m.start()] + rep + s[end:]


def clean(s: str) -> str:
    """Surface clean-up shared by the stated answer and the reference."""
    s = str(s).strip()
    for a in ("\\$", "$", "\\(", "\\)", "\\[", "\\]"):
        s = s.replace(a, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    for a in _SPACES:
        s = s.replace(a, " " if a == "~" else "")
    s = _QUAD.sub(",", s)
    s = _LEFT_RIGHT.sub("", s)
    for a in _DEGREES:
        s = s.replace(a, "")
    s = s.replace("\\%", "").replace("%", "").replace("{,}", "")
    s = _unwrap_text(s)
    s = re.sub(r"\s+(?:and|or)\s+", ",", s)
    s = s.split("\\approx")[0]
    s = s.strip().rstrip(".").strip()
    s = _TRAIL_WORDS.sub("", s)
    return s.strip().rstrip(".").strip(" ,;")


def _top_level(s: str, seps: str) -> list[int]:
    """Positions of the separator characters that are outside all brackets."""
    depth, pos = 0, []
    for k, ch in enumerate(s):
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch in seps and depth == 0:
            pos.append(k)
    return pos


def _strip_enclosing(s: str) -> str:
    s = s.strip()
    if s.startswith("\\{") and s.endswith("\\}"):
        return s[2:-2].strip()
    for o, c in ("()", "[]", "{}"):
        if s.startswith(o) and s.endswith(c):
            inner = s[1:-1]
            # only when the brackets enclose the whole string and hold a list of values
            depth_ok = all(d >= 0 for d in _depths(inner))
            if depth_ok and _top_level(inner, ",;"):
                return inner.strip()
    return s


def _depths(s: str) -> Iterator[int]:
    d = 0
    for ch in s:
        if ch in "({[":
            d += 1
        elif ch in ")}]":
            d -= 1
        yield d


def split_values(s: str) -> list[str]:
    """Top-level comma/semicolon separated values; set braces dropped; a \\pm expanded."""
    s = _strip_enclosing(s)
    cuts = _top_level(s, ",;")
    parts, last = [], 0
    for k in [*cuts, len(s)]:
        parts.append(s[last:k].strip())
        last = k + 1
    parts = [p for p in parts if p]
    out: list[str] = []
    for p in parts:
        p = _rhs(p)
        n = p.count("\\pm") + p.count("\\mp")
        if n == 1:
            out += [p.replace("\\pm", "+").replace("\\mp", "-"),
                    p.replace("\\pm", "-").replace("\\mp", "+")]  # fmt: skip
        else:
            out.append(p)
    return out


def _rhs(p: str) -> str:
    """'x = 5' -> '5' (the text after a single top-level '='). With several '=' the part is left
    whole, so it fails to parse and is not credited."""
    eq = _top_level(p, "=")
    return p[eq[0] + 1 :].strip() if len(eq) == 1 else p.strip()


def as_int(s: str) -> int | None:
    """An integer literal (after thousands separators and a leading 'x =') as a Python int.
    None for anything else, including a multi-assignment such as 'x = 102, y = 103'."""
    eq = _top_level(s, "=")
    if len(eq) > 1 or (eq and _top_level(s[: eq[0]], ",;")):
        return None
    v = re.sub(r"^([+-])\s+", r"\1", _rhs(s).strip())
    if _THOUSANDS.fullmatch(v):
        v = v.replace(",", "").replace(" ", "")
    return int(v) if _INT.fullmatch(v) else None


def exact_decimals(s: str) -> str:
    """0.75 -> (\\frac{75}{100}); 0.1\\overline{6} -> (\\frac{15}{90}); 1.5e3 -> 1.5\\cdot 10^{3}:
    decimals, repeating ones included, become exact fractions."""

    def repeating(m: re.Match) -> str:
        whole, fixed, rep = m.group(1) or "0", m.group(2), m.group(3)
        num = int(whole + fixed + rep) - int(whole + fixed)
        return f"(\\frac{{{num}}}{{{10 ** len(fixed) * (10 ** len(rep) - 1)}}})"

    s = _REPEAT.sub(repeating, s)
    s = _SCI.sub(lambda m: f"{m.group(1)}\\cdot 10^{{{m.group(2)}}}", s)

    def frac(m: re.Match) -> str:
        num = int((m.group(1) or "0") + m.group(2))
        return f"(\\frac{{{num}}}{{1{'0' * len(m.group(2))}}})"

    return _DEC.sub(frac, s)


# ------------------------------------------------------------------------ sympy (worker process)


def _parse(s: str):
    import sympy
    from latex2sympy2_extended.latex2sympy2 import NormalizationConfig, latex2sympy

    cfg = NormalizationConfig(
        basic_latex=True, units=False, malformed_operators=True, nits=True, boxed="all",
        equations=False,
    )  # fmt: skip
    e = latex2sympy(exact_decimals(s), normalization_config=cfg)
    if not isinstance(e, sympy.Expr):
        raise ValueError(f"not a single value: {type(e).__name__}")
    if e.atoms(sympy.Float):
        raise ValueError("inexact number in parsed value")
    return e


def _scalar_equal(a, b, exact_only: bool) -> str | None:
    """'exact' / 'numeric' when a equals b, else None."""
    import sympy

    if a == b:
        return "exact"
    try:
        d = sympy.simplify(a - b)
    except Exception:
        d = None
    if d is not None and d == 0:
        return "exact"
    if exact_only or a.free_symbols or b.free_symbols:
        return None
    # parsed values stay unevaluated (2^{101} is a Pow), so test the simplified difference: a
    # nonzero rational, or one sympy can prove nonzero, is a wrong answer, however close
    if d is not None and (d.is_Rational or d.is_zero is False):
        return None
    if sympy.simplify(a).is_Rational and sympy.simplify(b).is_Rational:
        return None
    va, vb = sympy.N(a, NUM_DIGITS), sympy.N(b, NUM_DIGITS)
    if not (va.is_number and vb.is_number) or va.has(sympy.nan, sympy.zoo, sympy.oo, -sympy.oo):
        return None
    scale = max(abs(va), abs(vb))
    if not scale.is_finite or scale >= NUM_MAX:
        return None
    diff = abs(va - vb)
    if diff <= NUM_TOL and diff <= NUM_TOL * scale or diff == 0:
        return "numeric"
    return None


def equiv(pred: str, ref: str, ref_type: str) -> tuple[bool, str | None, str | None]:
    """(credited, how, error) for cleaned strings. Runs sympy: call it in the worker process."""
    import sympy

    if ref_type == "integer":
        target = sympy.Integer(int(ref))
        vals = split_values(pred)
        if len(vals) != 1:
            return False, None, f"{len(vals)} values for one"
        e = sympy.simplify(_parse(vals[0]))
        if e.is_Integer:
            return (int(e) == int(ref)), "exact", None
        return (_scalar_equal(e, target, exact_only=True) is not None), "exact", None
    r_vals, p_vals = split_values(ref), split_values(pred)
    if len(r_vals) != len(p_vals):
        return False, None, f"{len(p_vals)} values for {len(r_vals)}"
    rs = [_parse(v) for v in r_vals]
    ps = [_parse(v) for v in p_vals]
    hows: list[str] = []
    free = list(range(len(ps)))
    for r in rs:  # greedy matching suffices: equality is transitive
        for j in free:
            how = _scalar_equal(ps[j], r, exact_only=False)
            if how is not None:
                hows.append(how)
                free.remove(j)
                break
        else:
            return False, None, None
    return True, ("numeric" if "numeric" in hows else "exact"), None


def worker_loop() -> None:
    """`grade_math.py --worker`: read JSON [pred, ref, type] lines, write [ok, how, err] lines."""
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (WORKER_MEM_BYTES, WORKER_MEM_BYTES))
    except (ImportError, ValueError, OSError):
        pass
    import logging

    logging.disable(logging.WARNING)
    out = sys.stdout
    sys.stdout = sys.stderr  # stray prints from parsers must not corrupt the protocol
    for ln in sys.stdin:
        try:
            res = equiv(*json.loads(ln))
        except MemoryError:
            res = (False, None, "memory limit")
        except Exception as e:  # parser failures and the like
            res = (False, None, f"{type(e).__name__}: {str(e)[:160]}")
        out.write(json.dumps(list(res)) + "\n")
        out.flush()


class Checker:
    """A sympy worker subprocess with a hard per-comparison time limit; results are cached."""

    def __init__(self, timeout: float = TIMEOUT_S) -> None:
        self.timeout = timeout
        self.proc: subprocess.Popen | None = None
        self.cache: dict[tuple[str, str, str], tuple[bool, str | None, str | None]] = {}
        self.timeouts = 0
        self.deaths = 0

    def _ask(self, key: tuple[str, str, str], timeout: float):
        assert self.proc is not None and self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(list(key)) + "\n")
        self.proc.stdin.flush()
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
        if not ready:
            return None
        ln = self.proc.stdout.readline()
        if not ln:
            raise EOFError
        ok, how, err = json.loads(ln)
        return bool(ok), how, err

    def _start(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            bufsize=1,
        )  # fmt: skip
        try:  # warm up (imports sympy) under a generous limit
            res = self._ask(("1", "1", "integer"), 120)
        except (EOFError, BrokenPipeError):
            res = None
        if res is None:
            self._kill()
            raise RuntimeError("sympy worker did not start")

    def _kill(self) -> None:
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            for f in (self.proc.stdin, self.proc.stdout):
                if f:
                    f.close()
        self.proc = None

    def equiv(self, pred: str, ref: str, ref_type: str) -> tuple[bool, str | None, str | None]:
        key = (pred, ref, ref_type)
        if key in self.cache:
            return self.cache[key]
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        try:
            res = self._ask(key, self.timeout)
        except (EOFError, BrokenPipeError):
            self._kill()
            self.deaths += 1
            res = (False, None, "worker died")
        if res is None:
            self._kill()
            self.timeouts += 1
            res = (False, None, f"timeout {self.timeout:g}s")
        self.cache[key] = res
        return res

    def close(self) -> None:
        if self.proc is not None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self._kill()

    def __enter__(self) -> Checker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ----------------------------------------------------------------------------------------- grading


def strip_extras(pred: str, ref: str) -> str:
    """Drop what a stated answer may add when the reference has none of it: a trailing
    '\\pmod{1000}' (with a leading 'x \\equiv') and a trailing one-letter unit '\\text{ m}'."""
    pred = pred.strip()
    if "mod" not in ref:
        m = _PMOD.search(pred)
        if m:
            pred = re.sub(r"^\s*(?:[A-Za-z]\s*)?\\equiv\s*", "", pred[: m.start()])
    if "\\text" not in ref:
        m = _UNIT1.match(pred)
        if m:
            pred = m.group(1)
    return pred


def compare(pred: str, ref: str, ref_type: str, checker: Checker):
    """(credited, how, error) of a stated answer against a reference."""
    p, r = clean(strip_extras(pred, ref)), clean(ref)
    if not p:
        return False, None, "empty answer"
    n_ref = 1 if ref_type == "integer" else len(split_values(r))
    if n_ref == 1:
        pi, ri = as_int(p), as_int(r)
        if ri is not None and pi is not None:
            return pi == ri, "int", None
        if ref_type == "integer" and ri is None:
            raise ValueError(f"integer reference that is not an integer: {ref!r}")
        if pi is not None:  # digits grouped by commas or spaces, against an expression
            p = str(pi)
    elif p == r:
        return True, "string", None
    return checker.equiv(p, r, ref_type)


def n_values(ref: str, ref_type: str) -> int:
    return 1 if ref_type == "integer" else len(split_values(clean(ref)))


def grade_final(text: str, ref: str, ref_type: str, checker: Checker) -> dict:
    ex = extract_final(text, n_values(ref, ref_type))
    out = {"think_end": ex.think_end, "final": False, "final_from": ex.where,
           "final_ans": ex.ans, "final_how": None, "final_err": ex.err}  # fmt: skip
    if ex.ans is None:
        return out
    ok, how, err = compare(ex.ans, ref, ref_type, checker)
    if not ok and err is None and ex.where == "line" and ref_type == "integer":
        # an answer line in words ("there are 70 ways"): exactly one number in it
        nums = re.findall(
            r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.])", clean(ex.ans)
        )
        if len(nums) == 1 and as_int(nums[0]) is not None:
            ok, how = as_int(nums[0]) == int(ref), "int_in_line"
    out.update(final=bool(ok), final_how=how if ok else None, final_err=err)
    return out


def grade_sample(rec: dict, prob: dict, dan: ModuleType, checker: Checker, *, main: bool = False):
    text, ref = rec["text"], str(prob["answer"])
    row = {k: rec.get(k) for k in ROW_KEYS}
    row["cut"] = rec.get("finish") == "length"
    row["source"] = prob.get("source")
    row["answer_type"] = prob["answer_type"]
    row["rl"] = bool(dan.grade_rl(text, ref))
    row.update(grade_final(text, ref, prob["answer_type"], checker))
    # unfinished: cut at the cap, or stopped without a stated answer (a premature stop)
    stated = row["final_ans"] is not None
    row["truncated"] = row["cut"] or not stated
    row["ending"] = "cut" if row["cut"] else ("answered" if stated else "premature")
    row["final_err_kind"] = err_kind(row["final_err"])
    row["final_dan"] = bool(dan.grade_final(text, ref))
    if main:
        row["main"] = bool(dan.math_verifier(text, ref))
    return row


def err_kind(err: str | None) -> str | None:
    """Kind of a `final_err`: timeout | worker (died, memory) | extract | values | parse."""
    if not err:
        return None
    if err.startswith("timeout"):
        return "timeout"
    if err in ("worker died", "memory limit"):
        return "worker"
    if err.startswith(("unbalanced", "empty")):
        return "extract"
    if " values for " in err:
        return "values"
    return "parse"


def load_problems(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["pid"]: r for r in (json.loads(ln) for ln in f if ln.strip())}


def read_samples(path: Path) -> Iterator[dict]:
    """The sampler's records; a truncated or unparsable line, or a cut gzip stream, is an error
    (the job scripts repair a killed job's file before it is graded)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    lineno = 0
    try:
        with opener(path, "rt", encoding="utf-8") as f:
            for lineno, ln in enumerate(f, 1):
                try:
                    yield json.loads(ln)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{lineno}: truncated or unparsable line") from e
    except EOFError as e:
        raise ValueError(f"{path}: truncated gzip stream after line {lineno}") from e


def grade_files(paths, problems: dict, out: Path, *, main: bool = False,
                timeout: float = TIMEOUT_S, dan: ModuleType | None = None) -> dict:  # fmt: skip
    dan = dan or load_dan()
    n = n_final = n_rl = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with Checker(timeout) as checker, open(out, "w", encoding="utf-8") as g:
        for p in paths:
            for rec in read_samples(Path(p)):
                if rec["pid"] not in problems:
                    raise KeyError(f"{p}: pid {rec['pid']} is not in the problem file")
                row = grade_sample(rec, problems[rec["pid"]], dan, checker, main=main)
                g.write(json.dumps(row) + "\n")
                n += 1
                n_final += row["final"]
                n_rl += row["rl"]
        stats = {"graded": n, "final": n_final, "rl": n_rl, "timeouts": checker.timeouts,
                 "worker_deaths": checker.deaths}  # fmt: skip
    return stats


# --------------------------------------------------------------------------------------- self-test


def selftest(problems: dict, timeout: float = TIMEOUT_S, dan: ModuleType | None = None) -> list:
    """Grade every reference answer against itself (boxed, and on an 'Answer:' line)."""
    dan = dan or load_dan()
    fails = []
    with Checker(timeout) as checker:
        for pid, prob in problems.items():
            ref = str(prob["answer"])
            texts = {
                "boxed": f"<think>\nwork\n</think>\n\nSo the answer is $\\boxed{{{ref}}}$.",
                "line": f"<think>\nwork\n</think>\n\n**Answer:** ${ref}$",
            }
            for how, text in texts.items():
                g = grade_final(text, ref, prob["answer_type"], checker)
                if not g["final"]:
                    fails.append((pid, how, ref, g["final_err"]))
            if not dan.grade_rl(texts["boxed"], ref):
                fails.append((pid, "rl", ref, "rl grade"))
    return fails


def main(argv: list[str] | None = None) -> int:
    if (argv if argv is not None else sys.argv[1:]) == ["--worker"]:
        worker_loop()
        return 0
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("samples", nargs="*", type=Path)
    ap.add_argument("--problems", type=Path, default=PROBLEMS)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--main", action="store_true", help="also the diagnostic main-thread grade")
    ap.add_argument("--timeout", type=float, default=TIMEOUT_S)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    problems = load_problems(a.problems)
    if a.selftest:
        fails = selftest(problems, a.timeout)
        for pid, how, ref, err in fails:
            print(f"FAIL {pid} [{how}] reference {ref!r}: {err}")
        print(f"self-test: {len(problems)} references, {len(fails)} failures")
        return 1 if fails else 0
    if not a.samples or a.out is None:
        ap.error("give SAMPLES and --out (or --selftest)")
    stats = grade_files(a.samples, problems, a.out, main=a.main, timeout=a.timeout)
    print(json.dumps(stats), "->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
