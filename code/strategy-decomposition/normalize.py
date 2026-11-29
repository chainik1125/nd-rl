"""Strip idle inferences from a written certificate before reading its strategies.

An inference is idle when its formula is already available in scope: an earlier line with the same
formula whose box is still open. The idle line is rewritten as a reiteration of that earlier line,
so every step that only fed it becomes unreachable from the conclusion. The decomposer then reads
the strategies that did the work. Nothing else changes: formulas, depths and line names stay as
written, and the result is still a certificate of the same theorem.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proof_methods import ENCODE, decompose, nd  # noqa: E402


def in_scope_source(lines, i):
    """Index of an earlier line, still in scope at lines[i], with the same formula; else None."""
    line = lines[i]
    for j in range(i - 1, -1, -1):
        prev = lines[j]
        if prev.depth > line.depth or prev.formula != line.formula:
            continue
        between = lines[j + 1 : i]
        # prev's box is still open unless a later line sits below its depth or opens a sibling box.
        if all(
            q.depth >= prev.depth and not (q.depth == prev.depth and q.rule == "AS")
            for q in between
        ):
            return prev.idx
    return None


def normalize(lines):
    """-> (lines with idle inferences rewritten as reiterations, number rewritten)."""
    out = []
    idle = 0
    for i, line in enumerate(lines):
        if line.rule in ENCODE:
            src = in_scope_source(lines, i)
            if src is not None:
                out.append(nd.NDLine(line.idx, line.depth, line.formula, "R", (src,)))
                idle += 1
                continue
        out.append(line)
    return out, idle


def exposure(lines, pair=("apply", "apply")):
    """How a written certificate exposes a composition type.

    -> dict(written=anywhere in the written lines, normalised=on the conclusion path after idle
    steps are stripped, idle=number of idle inferences). A chain hidden behind an idle intermediate
    shows up only in `normalised`; a chain that is itself idle shows up only in `written`.
    """
    plan = decompose(lines)
    stripped, idle = normalize(lines)
    live = decompose(stripped)
    return {
        "written": pair in plan.composition_types(used_only=False),
        "normalised": pair in live.composition_types(used_only=True),
        "idle": idle,
    }
