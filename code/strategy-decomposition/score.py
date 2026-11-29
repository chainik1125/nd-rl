"""Score lean_staten attempts for the Apply → Apply recovery endpoint.

An attempt qualifies when Lean accepts it and at least one application on the conclusion's
dependency path consumes another application's result, in either input slot, following
reiterations. The ND certificate is replayed from the model's actions with the pinned environment;
Lean's verdict comes from lean_tools and is passed in.

Validation modes run the same path over the K12 training certificates (canonical actions, replay,
re-decompose) and over saved rollout files with Lean verdicts.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoder  # noqa: E402
from proof_methods import decompose, nd  # noqa: E402

ROLE = {
    frozenset(): "neither",
    frozenset({"forward chain"}): "argument only",
    frozenset({"curried application"}): "function only",
    frozenset({"forward chain", "curried application"}): "both",
}


def verdict(certificate: str) -> dict:
    """Strategy readout of one ND certificate (independent of Lean's verdict)."""
    lines = nd.parse_proof(certificate.split())
    plan = decompose(lines)
    live = plan.application_roles(used_only=True)
    written = plan.application_roles(used_only=False)
    return {
        "qualifies": ("apply", "apply") in plan.composition_types(used_only=True),
        "role": ROLE[frozenset(live)],
        "written_only_chain": bool(written) and not live,
        "exclusive_label": plan.proof_strategy,
        "live_inferences": len(plan.live),
        "composition_types": sorted(
            f"{src} -> {dst}" for src, dst in plan.composition_types(used_only=True)
        ),
        "lines": len(lines),
    }


def score(prompt: str, actions, accepted: bool, **env_settings) -> dict:
    """One attempt -> its endpoint score and readout. `accepted` is Lean's verdict on the attempt;
    `env_settings` (canon, base, assign) must match the environment that sampled the attempt."""
    ok, body, _env = encoder.replay(prompt, actions, **env_settings)
    if not ok:
        return {"score": 0, "accepted": accepted, "replay": body, "qualifies": False}
    out = verdict(body)
    out.update(score=int(accepted and out["qualifies"]), accepted=accepted, replay="ok", nd=body)
    return out


def validate_k12(path: Path, limit: int = 0) -> dict:
    """Canonical actions -> replay -> certificate -> readout must match the written certificate."""
    counts = Counter()
    disagreements = []
    with gzip.open(path, "rt") as rows:
        for i, row in enumerate(rows, 1):
            if limit and i > limit:
                break
            rec = json.loads(row)
            direct = verdict(rec["proof"])
            actions = encoder.actions_of_certificate(rec["prompt"], rec["proof"])
            ok, body, env = encoder.replay(rec["prompt"], actions)
            counts["proofs"] += 1
            if not ok:
                counts["replay failed"] += 1
                disagreements.append((i, body))
                continue
            if nd.inverse(env.text) != body:
                counts["pinned inverses disagree"] += 1
                disagreements.append((i, "inverse"))
            replayed = verdict(body)
            for key in ("qualifies", "role", "exclusive_label", "live_inferences", "lines"):
                if replayed[key] != direct[key]:
                    counts[f"disagree: {key}"] += 1
                    disagreements.append((i, key))
            counts["qualifying certificates"] += direct["qualifies"]
            counts[f"role: {direct['role']}"] += 1
    return {"counts": dict(counts), "first_disagreements": disagreements[:20]}


def validate_rollouts(folder: Path, name_files: list[Path], limit: int = 0) -> dict:
    """Replay saved attempts (records with set, name, steps[*].act) against their Lean verdicts."""
    prompts = {}
    for file in name_files:
        with open(file) as rows:
            for row in rows:
                rec = json.loads(row)
                prompts.setdefault(rec["name"], rec["prompt"])
    summary = {}
    files = (
        [folder]
        if folder.is_file()
        else sorted(set(folder.glob("roll_*_k0.jsonl")) | set(folder.glob("panel_*.jsonl")))
    )
    if not files:
        raise ValueError(f"no saved rollout files in {folder}")
    for roll in files:
        verdicts = json.loads(Path(f"{roll}.lean.json").read_text())["verdicts"]
        counts = Counter()
        with open(roll) as rows:
            for i, row in enumerate(rows):
                if limit and i >= limit:
                    break
                rec = json.loads(row)
                prompt = prompts.get(rec["name"])
                if prompt is None:
                    counts["unmapped name"] += 1
                    continue
                accepted = verdicts.get(str(i)) == "accepted"
                actions = [step["act"] for step in rec["steps"]]
                # Dan's samplers run Env(prompt, canon=True, base=base, assign=True).
                result = score(prompt, actions, accepted, base=rec.get("base", 0), assign=True)
                counts["attempts"] += 1
                if rec.get("nd") and result["replay"] == "ok":
                    counts["finished, replay reproduces the sampler's certificate"] += (
                        result["nd"] == rec["nd"]
                    )
                    counts["finished, replay differs from the sampler's certificate"] += (
                        result["nd"] != rec["nd"]
                    )
                if accepted:
                    counts["accepted"] += 1
                    counts["accepted, replay ok"] += result["replay"] == "ok"
                    counts["accepted, qualifies"] += result["qualifies"]
                    counts["accepted, written-only chain"] += result.get(
                        "written_only_chain", False
                    )
                    counts[f"accepted, role: {result.get('role', 'replay failed')}"] += 1
                    counts[
                        f"accepted, label: {result.get('exclusive_label', 'replay failed')}"
                    ] += 1
                else:
                    counts[f"rejected, replay: {result['replay'].split(':')[0]}"] += 1
        summary[roll.name] = dict(counts)
    return summary


def demo():
    cases = {
        "chain": (
            "THM P , ( P > Q ) , ( Q > R ) SEQ R PRF",
            "N1 P : PR ; N2 ( P > Q ) : PR ; N3 ( Q > R ) : PR ; N4 Q : IMPE N2 N1 ;"
            " N5 R : IMPE N3 N4 ; QED",
        ),
        "detour": (
            "THM P , ( P > Q ) , ( Q > R ) SEQ R PRF",
            "N1 P : PR ; N2 ( P > Q ) : PR ; N3 ( Q > R ) : PR ; N4 Q : IMPE N2 N1 ;"
            " N5 ( Q v Q ) : ORI1 N4 ;"
            " N6 | Q : AS ; N7 | R : IMPE N3 N6 ; N8 | Q : AS ; N9 | R : IMPE N3 N8 ;"
            " N10 R : ORE N5 N6 N7 N8 N9 ; QED",
        ),
    }
    for name, (prompt, proof) in cases.items():
        actions = encoder.actions_of_certificate(prompt, proof)
        print(name, json.dumps(score(prompt, actions, accepted=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k12", type=Path, help="validate on a K12 jsonl.gz file")
    parser.add_argument(
        "--rollouts",
        type=Path,
        help="saved rollout file or directory of roll_*_k0.jsonl or panel_*.jsonl with verdicts",
    )
    parser.add_argument(
        "--names", type=Path, nargs="*", default=[], help="jsonl files mapping name -> prompt"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        demo()
    if args.k12:
        print(json.dumps(validate_k12(args.k12, args.limit), indent=1))
    if args.rollouts:
        print(json.dumps(validate_rollouts(args.rollouts, args.names, args.limit), indent=1))


if __name__ == "__main__":
    main()
