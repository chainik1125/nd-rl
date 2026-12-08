"""Tests for grade_math.py: the primary final-answer grade, the pinned RL grade, the worker."""

from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import grade_math as G  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (G.olmo32_dir() / "grade.py").exists(), reason="colleague's olmo32 grader not available"
)


@pytest.fixture(scope="module")
def checker():
    with G.Checker(timeout=20) as ch:
        yield ch


@pytest.fixture(scope="module")
def dan():
    return G.load_dan()


@pytest.fixture(scope="module")
def problems():
    return G.load_problems(G.PROBLEMS)


def resp(final: str, thinking: str = "Let me work.") -> str:
    """A response as the sampler records it: thinking, </think>, then the stated answer."""
    return f"{thinking}\n</think>\n\n{final}"


def ok(pred, ref, kind, ch) -> bool:
    return G.compare(pred, ref, kind, ch)[0]


# ------------------------------------------------------------------------------- comparison cases


def test_twenty_digit_integers_are_exact(checker):
    assert ok("12345678901234567890", "12345678901234567890", "integer", checker)
    # a float would make these two equal
    assert not ok("12345678901234567891", "12345678901234567890", "integer", checker)
    assert not ok("1.2345678901234567e19", "12345678901234567890", "integer", checker)


def test_integer_reference_accepts_exact_expressions(checker):
    assert G.compare(r"\dfrac{140}{2}", "70", "integer", checker)[:2] == (True, "exact")
    assert ok(r"2^{10}", "1024", "integer", checker)
    assert not ok(r"\frac{141}{2}", "70", "integer", checker)
    assert not ok(r"\sqrt{4901}", "70", "integer", checker)


def test_decimal_and_fraction(checker):
    assert ok("0.75", r"\frac34", "expression", checker)
    assert ok(r"\frac34", "0.75", "expression", checker)
    assert ok(r"\frac{3}{4}", "0.75", "expression", checker)
    assert not ok("0.7500001", r"\frac34", "expression", checker)


def test_sqrt_spacing(checker):
    assert ok(r"\frac{\sqrt 3}{2}", r"\frac{\sqrt{3}}{2}", "expression", checker)
    assert ok(r"\frac{\sqrt3}2", r"\frac{\sqrt{3}}{2}", "expression", checker)


def test_huge_power_is_exact(checker):
    assert ok(r"3^{2025}", r"3^{2025}", "expression", checker)
    assert ok(r"3 \cdot 3^{2024}", r"3^{2025}", "expression", checker)
    assert ok(r"27^{675}", r"3^{2025}", "expression", checker)
    assert not ok(r"3^{2024}", r"3^{2025}", "expression", checker)
    # relative difference 1e-966: only an exact comparison tells these apart
    assert not ok(r"3^{2025}+1", r"3^{2025}", "expression", checker)


def test_pi_products(checker):
    assert ok(r"\pi \cdot 2", r"2\pi", "expression", checker)
    assert ok(r"2 \times \pi", r"2\pi", "expression", checker)
    assert not ok(r"\pi", r"2\pi", "expression", checker)


def test_degrees(checker):
    assert ok("60", r"60^\circ", "expression", checker)
    assert ok(r"60^{\circ}", "60", "integer", checker)
    assert ok("60°", "60", "integer", checker)
    assert ok(r"60 \text{ degrees}", "60", "integer", checker)
    assert not ok("61", r"60^\circ", "expression", checker)


def test_negative_numbers(checker):
    assert ok("-5", "-5", "integer", checker)
    assert ok("- 5", "-5", "integer", checker)
    assert not ok("5", "-5", "integer", checker)
    assert ok(r"\frac{-1}{21}", r"-\frac{1}{21}", "expression", checker)
    assert not ok(r"\frac{1}{21}", r"-\frac{1}{21}", "expression", checker)


def test_two_roots_in_either_order(checker):
    ref = r"\frac{-1+\sqrt{17}}{2}, \frac{-1-\sqrt{17}}{2}"
    assert ok(ref, ref, "expression", checker)
    assert ok(r"\frac{-1-\sqrt{17}}{2}, \frac{-1+\sqrt{17}}{2}", ref, "expression", checker)
    assert ok(r"\left\{\frac{-1-\sqrt{17}}{2}, \frac{-1+\sqrt{17}}{2}\right\}", ref,
              "expression", checker)  # fmt: skip
    assert ok(r"\frac{-1\pm\sqrt{17}}{2}", ref, "expression", checker)
    assert ok(r"\frac{-1+\sqrt{17}}{2} \text{ and } \frac{-1-\sqrt{17}}{2}", ref, "expression",
              checker)  # fmt: skip
    assert not ok(r"\frac{-1+\sqrt{17}}{2}", ref, "expression", checker)  # one root only
    assert not ok(r"\frac{-1+\sqrt{17}}{2}, \frac{-1+\sqrt{17}}{2}", ref, "expression", checker)
    assert not ok(r"\frac{-1+\sqrt{17}}{2}, \frac{1-\sqrt{17}}{2}", ref, "expression", checker)


def test_thousands_separators(checker):
    for s in ("1,234,567", r"1{,}234{,}567", r"1\,234\,567", "1 234 567", r"\$1,234,567"):
        assert ok(s, "1234567", "integer", checker), s
    assert not ok("1, 234", "1234", "integer", checker)  # two values, not a separator
    assert not ok("12,34", "1234", "integer", checker)


def test_grouped_digits_against_an_expression_reference(checker):
    ref = r"2^{25} \cdot 26!"  # hmmt_feb_2025_17, typed expression
    value = 2**25 * 403291461126605635584000000
    assert ok(f"{value:,}", ref, "expression", checker)
    assert ok(f"{value:,}".replace(",", " "), ref, "expression", checker)
    assert ok(str(value), ref, "expression", checker)
    assert not ok(f"{value + 1:,}", ref, "expression", checker)


def test_pmod_and_one_letter_units(checker):
    assert ok(r"103 \pmod{1000}", "103", "integer", checker)
    assert ok(r"x \equiv 103 \pmod{1000}", "103", "integer", checker)
    assert ok(r"103 \pmod {1000}.", "103", "integer", checker)
    assert not ok(r"103 \pmod{1000}", "1103", "integer", checker)
    assert ok(r"5\text{ m}", "5", "integer", checker)
    assert ok(r"5 \text{s}", "5", "integer", checker)
    assert not ok(r"5\text{ m}", "6", "integer", checker)
    assert not ok(r"2\text{e}", "2", "integer", checker)  # e is a number, not a unit


def test_repeating_decimals(checker):
    assert ok(r"0.\overline{4}", r"\frac{4}{9}", "expression", checker)
    assert ok(r"0.1\overline{6}", r"\frac{1}{6}", "expression", checker)
    assert ok(r"0.\overline{3}", r"\frac{1}{3}", "expression", checker)
    assert not ok(r"0.\overline{4}", r"\frac{2}{5}", "expression", checker)
    assert not ok("0.4444", r"\frac{4}{9}", "expression", checker)


def test_multi_assignment_against_one_value(checker):
    for ref in ("102", "103"):
        g = G.compare("x = 102, y = 103", ref, "integer", checker)
        assert g[0] is False and "values" in g[2]
    assert not ok(r"a = \frac{1}{2}, b = \frac{1}{3}", r"\frac{1}{2}", "expression", checker)
    assert not ok(r"x = 3 \quad y = 5", "5", "integer", checker)
    assert not ok("x = y = 5", "5", "integer", checker)


def test_set_notation_and_quad_pairs(checker):
    ref = r"\frac{-1+\sqrt{17}}{2}, \frac{-1-\sqrt{17}}{2}"
    assert ok(r"\{\frac{-1-\sqrt{17}}{2}, \frac{-1+\sqrt{17}}{2}\}", ref, "expression", checker)
    assert ok(r"\frac{-1+\sqrt{17}}{2} \quad \frac{-1-\sqrt{17}}{2}", ref, "expression", checker)
    assert ok(r"x = \frac{-1+\sqrt{17}}{2}, x = \frac{-1-\sqrt{17}}{2}", ref, "expression",
              checker)  # fmt: skip
    assert not ok(r"\frac{-1+\sqrt{17}}{2} \quad \frac{1-\sqrt{17}}{2}", ref, "expression",
                  checker)  # fmt: skip
    assert ok(r"70 \quad \text{ways}", "70", "integer", checker)


def test_wrappers_and_lhs(checker):
    for s in (r"\text{70}", "70.", "x = 70", r"n=70", r"70 \text{ ways}", "70 ways",
              r"\mathbf{70}", r"$70$"):  # fmt: skip
        assert ok(s, "70", "integer", checker), s


def test_numeric_fallback_is_tight(checker):
    # an identity sympy needs denesting for: credited (exactly or to 100 digits)
    assert ok(r"\sqrt{35-4\sqrt{69}}", r"\sqrt{23}-2 \sqrt{3}", "expression", checker)
    # an identity sympy cannot simplify: only the 100-digit check credits it
    pred = r"2\cos\frac{2\pi}{7}+2\cos\frac{4\pi}{7}+2\cos\frac{6\pi}{7}"
    assert G.compare(pred, "-1", "expression", checker)[:2] == (True, "numeric")
    # a decimal approximation is not the answer, however many digits it has below 1e-50
    assert not ok("1.8766297257", r"\frac{9 \sqrt{23}}{23}", "expression", checker)
    assert not ok(r"\sqrt{2}+10^{-25}", r"\sqrt{2}", "expression", checker)
    assert not ok(r"\sqrt{2}+10^{-60}", r"\sqrt{2}", "expression", checker)
    # unevaluated powers: two rationals 1e-60 apart are different answers
    assert not ok(r"\frac{2^{200}+1}{2^{200}}", "1", "expression", checker)
    assert not ok(r"\frac{2^{200}+1}{2^{200}}", "1", "integer", checker)


def test_parser_failure_is_recorded(checker):
    good, how, err = G.compare(r"\frac{1}{", r"\frac{1}{2}", "expression", checker)
    assert not good and how is None and err


def test_timeout_does_not_hang():
    with G.Checker(timeout=2) as ch:
        good, _, err = ch.equiv(r"10^{10^{10^{10}}}", "70", "integer")
        assert not good and err and ("timeout" in err or "memory" in err)
        assert ch.equiv("70", "70", "integer")[0]  # the worker restarts


# --------------------------------------------------------------- HMMT references (round trips)

#: (pid, reference as in the dataset, a trivially reformatted copy, a nearby wrong value)
HMMT = [
    ("hmmt_feb_2025_03", r"\frac{1}{576}", "1/576", r"\frac{1}{575}"),
    ("hmmt_feb_2025_06", r"\frac{1311}{2017}", r"\dfrac{1311}{2017}", r"\frac{1312}{2017}"),
    ("hmmt_feb_2025_07", r"\frac{9 \sqrt{23}}{23}", r"\frac{9}{\sqrt{23}}",
     r"\frac{8\sqrt{23}}{23}"),
    ("hmmt_feb_2025_08", r"1-\frac{2}{\pi}", r"\frac{\pi-2}{\pi}", r"1-\frac{1}{\pi}"),
    ("hmmt_feb_2025_10", r"\frac{-1+\sqrt{17}}{2}, \frac{-1-\sqrt{17}}{2}",
     r"\frac{-1-\sqrt{17}}{2},\frac{-1+\sqrt{17}}{2}",
     r"\frac{-1+\sqrt{17}}{2}, \frac{1-\sqrt{17}}{2}"),
    ("hmmt_feb_2025_17", r"2^{25} \cdot 26!", r"26! \cdot 2^{25}", r"2^{24} \cdot 26!"),
    ("hmmt_feb_2025_25", r"\sqrt{23}-2 \sqrt{3}", r"\sqrt{23}-\sqrt{12}", r"\sqrt{23}-\sqrt{3}"),
    ("hmmt_feb_2025_29", r"14+4\sqrt{37}", r"4\sqrt{37} + 14", r"14+4\sqrt{38}"),
    ("hmmt_feb_2025_30", r"\sqrt{\frac{95}{24}}", r"\frac{\sqrt{570}}{12}",
     r"\sqrt{\frac{95}{23}}"),
    ("hmmt_nov_2025_16", r"5\pi + 6\sqrt{3}", r"6\sqrt{3}+5\pi", r"5\pi + 6\sqrt{2}"),
    ("hmmt_nov_2025_18", "8.5", r"\frac{17}{2}", "8.6"),
    ("hmmt_nov_2025_19", "91/6", r"\frac{91}{6}", r"\frac{91}{5}"),
    ("hmmt_nov_2025_26", r"96-10\sqrt{21}", r"-10\sqrt{21}+96", r"96-10\sqrt{22}"),
    ("hmmt_feb_2026_01", r"-\frac{1}{21}", r"\frac{-1}{21}", r"\frac{1}{21}"),
    ("hmmt_feb_2026_07", r"(3+\sqrt{6})^{-1/3}", r"\frac{1}{\sqrt[3]{3+\sqrt{6}}}",
     r"(3+\sqrt{6})^{-1/2}"),
    ("hmmt_feb_2026_09", r"50(1 - \frac{1}{2^{101} - 1})", r"50 - \frac{50}{2^{101}-1}",
     r"50(1 - \frac{1}{2^{101} + 1})"),
    ("hmmt_feb_2026_16", r"2 - \frac{\pi}{2}", r"\frac{4-\pi}{2}", r"2 - \frac{\pi}{3}"),
    ("hmmt_feb_2026_27", r"74^\circ", "74", r"75^\circ"),
    ("hmmt_feb_2026_30", r"\frac{\sqrt{1740}}{3}", r"\frac{2\sqrt{435}}{3}",
     r"\frac{\sqrt{1741}}{3}"),
    ("hmmt_feb_2026_31", r"3^{2025}", r"3 \cdot 3^{2024}", r"3^{2025} - 1"),
]  # fmt: skip


@pytest.mark.parametrize(("pid", "ref", "same", "wrong"), HMMT, ids=[h[0] for h in HMMT])
def test_hmmt_reference_round_trip(pid, ref, same, wrong, problems, checker):
    prob = problems[pid]
    assert prob["answer"] == ref and prob["answer_type"] == "expression"
    for pred, want in ((ref, True), (same, True), (wrong, False)):
        g = G.grade_final(resp(f"The answer is $\\boxed{{{pred}}}$."), ref, "expression", checker)
        assert g["final"] is want, (pred, g)


# --------------------------------------------------------------------------- extraction and grades


def test_answer_in_thinking_but_different_final(checker, dan):
    text = "So it is \\boxed{70}. Wait, recheck.\n</think>\n\nAnswer: 71"
    g = G.grade_final(text, "70", "integer", checker)
    assert g["final"] is False and g["final_from"] == "line" and g["final_ans"] == "71"
    assert dan.grade_rl(text, "70") is True  # the RL reward reads the thinking's box


def test_cut_at_cap_without_think_end(checker, dan, problems):
    pid = "hmmt_feb_2025_01"
    rec = {"pid": pid, "model": "dpo", "rev": "main", "job": "A_dpo", "chunk": 0, "i": 3,
           "n_tok": 32768, "finish": "length",
           "text": "Long work ... so \\boxed{103} maybe"}  # fmt: skip
    row = G.grade_sample(rec, problems[pid], dan, checker)
    assert row["cut"] is True and row["think_end"] is False and row["final"] is False
    assert row["final_from"] is None and row["final_ans"] is None
    assert row["rl"] is True  # the RL reward credits it anyway


def test_boxed_with_nested_braces(checker):
    text = resp(r"Thus $\boxed{\frac{\sqrt{3}}{2}}$ is the value.")
    g = G.grade_final(text, r"\frac{\sqrt{3}}{2}", "expression", checker)
    assert g["final"] and g["final_from"] == "boxed" and g["final_ans"] == r"\frac{\sqrt{3}}{2}"


def test_last_box_wins_and_unbalanced_box_is_an_error(checker):
    assert G.grade_final(resp(r"\boxed{5} then \boxed{70}"), "70", "integer", checker)["final"]
    assert not G.grade_final(resp(r"\boxed{70} then \boxed{5}"), "70", "integer", checker)["final"]
    g = G.grade_final(resp(r"\boxed{70} and \boxed{\frac{1}{2}"), "70", "integer", checker)
    assert not g["final"] and "unbalanced" in g["final_err"]


def test_two_boxed_roots_are_combined(checker):
    ref = r"\frac{-1+\sqrt{17}}{2}, \frac{-1-\sqrt{17}}{2}"
    text = resp(
        r"The values are $\boxed{\frac{-1-\sqrt{17}}{2}}$ and "
        r"$\boxed{\frac{-1+\sqrt{17}}{2}}$."
    )
    g = G.grade_final(text, ref, "expression", checker)
    assert g["final"] and g["final_from"] == "boxed_multi"


def test_answer_lines(checker):
    assert G.grade_final(resp(r"**Answer:** $\frac{4}{9}$"), r"\frac{4}{9}", "expression",
                         checker)["final"]  # fmt: skip
    assert G.grade_final(resp("The final answer is 70."), "70", "integer", checker)["final"]
    g = G.grade_final(resp("Answer: there are 70 ways."), "70", "integer", checker)
    assert g["final"] and g["final_how"] == "int_in_line"
    # two numbers on the answer line: not credited
    assert not G.grade_final(resp("Answer: not 5 but 70"), "70", "integer", checker)["final"]
    # the last answer line WITH a value counts; later answer-phrase lines without one do not
    text = resp("Answer: 70\nThat is all.\nI hope the answer is clear.")
    g = G.grade_final(text, "70", "integer", checker)
    assert g["final"] and g["final_ans"] == "70"
    text = resp("The answer is 69.\nNo wait, the answer is 70.\nI hope the answer is right.")
    assert G.grade_final(text, "70", "integer", checker)["final"]
    assert not G.grade_final(text, "69", "integer", checker)["final"]
    # no answer phrase and no box: nothing else is read
    g = G.grade_final(resp("So we get 70."), "70", "integer", checker)
    assert not g["final"] and g["final_from"] is None and g["think_end"] is True


def test_parser_failure_after_think(checker):
    g = G.grade_final(resp(r"\boxed{\frac{1}{}}"), r"\frac{1}{2}", "expression", checker)
    assert g["final"] is False and g["final_err"]


# ----------------------------------------------------------------------------- files and pinning


def test_grade_files_end_to_end(tmp_path, problems, dan):
    pids = ["hmmt_feb_2025_01", "hmmt_feb_2026_31"]
    recs = [
        {"pid": pids[0], "model": "dpo", "rev": "main", "job": "A_dpo", "chunk": 0, "i": 0,
         "n_tok": 100, "finish": "stop", "stop_reason": None, "text": resp(r"\boxed{103}"),
         "ids": ""},
        {"pid": pids[1], "model": "s2300", "rev": "step_2300", "job": "A_s2300", "chunk": 0, "i": 0,
         "n_tok": 120, "finish": "stop", "stop_reason": None, "text": resp(r"\boxed{3^{2025}}"),
         "ids": ""},
    ]  # fmt: skip
    src = tmp_path / "s.jsonl.gz"
    with gzip.open(src, "wt") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    out = tmp_path / "g.jsonl"
    stats = G.grade_files([src], problems, out, dan=dan)
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert stats["graded"] == 2 and stats["final"] == 2 and stats["worker_deaths"] == 0
    need = {"pid", "model", "rev", "job", "chunk", "i", "n_tok", "finish", "think_end", "rl",
            "final", "final_from", "final_ans", "cut", "final_err", "truncated", "ending",
            "final_err_kind"}  # fmt: skip
    assert all(need <= set(r) for r in rows)
    assert [r["final"] for r in rows] == [True, True]
    assert rows[1]["final_dan"] is False  # his grade reads integers only
    # a truncated line (the tail of a killed job) is an error, not a note
    with gzip.open(src, "at") as f:
        f.write('{"pid": "trunc')
    with pytest.raises(ValueError, match="truncated or unparsable"):
        G.grade_files([src], problems, out, dan=dan)
    bad = tmp_path / "cut.jsonl.gz"
    bad.write_bytes(src.read_bytes()[:-12])
    with pytest.raises(ValueError, match="truncated"):
        G.grade_files([bad], problems, out, dan=dan)


def test_truncated_and_ending(checker, dan, problems):
    """truncated = cut at the cap, or finished without a stated answer (a premature stop)."""
    pid = "hmmt_feb_2025_01"
    base = {"pid": pid, "model": "dpo", "rev": "main", "job": "A_dpo", "chunk": 0, "i": 0,
            "n_tok": 900}  # fmt: skip
    cases = [
        ("length", resp(r"\boxed{103}"), True, True, "cut"),  # answered, then cut
        ("length", "Thinking without end", True, True, "cut"),
        ("stop", "Let me think. The sum of the divisors is", False, True, "premature"),
        ("stop", resp("So that is that."), False, True, "premature"),  # no stated answer
        ("stop", resp(r"\boxed{104}"), False, False, "answered"),  # wrong but finished
        ("stop", resp(r"\boxed{\frac{1}{}}"), False, False, "answered"),  # unparsable, stated
    ]
    for finish, text, cut, trunc, ending in cases:
        row = G.grade_sample({**base, "finish": finish, "text": text}, problems[pid], dan, checker)
        assert (row["cut"], row["truncated"], row["ending"]) == (cut, trunc, ending), text


def test_err_kind():
    assert G.err_kind(None) is None
    assert G.err_kind("timeout 10s") == "timeout"
    assert G.err_kind("worker died") == G.err_kind("memory limit") == "worker"
    assert G.err_kind("unbalanced \\boxed") == G.err_kind("empty answer line") == "extract"
    assert G.err_kind("2 values for one") == "values"
    assert G.err_kind("LaTeXParsingError: bad") == "parse"


def test_pinned_copy_is_checked(tmp_path, monkeypatch):
    d = tmp_path / "olmo32"
    d.mkdir()
    for name in G.PINNED:
        shutil.copy(G.olmo32_dir() / name, d / name)
    monkeypatch.setenv(G.OLMO32_ENV, str(d))
    assert G.olmo32_dir() == d
    G.load_dan()  # the env var is used and the copy passes
    with open(d / "grade.py", "a") as f:
        f.write("\n# edited\n")
    with pytest.raises(RuntimeError, match="sha256"):
        G.load_dan()


def test_loading_dan_leaves_sys_path_alone():
    before = list(sys.path)
    G.load_dan()
    assert sys.path == before


def test_selftest_on_problem_file(problems, dan):
    assert G.selftest(problems, dan=dan) == []
