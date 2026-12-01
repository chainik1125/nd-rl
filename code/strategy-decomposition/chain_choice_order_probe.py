"""Paired counterfactual for the registered cc-r5-1 free-proof traces, CPU only."""

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "textbook_problem"))
import lean  # noqa: E402


def apply(env, act, used):
    # Use the original transition for all syntax, scope and name assignment. For a fresh
    # in-range hK only, permit the original PR transition to consume K as its next index.
    k = None
    if len(act) >= 4 and act[-3] == ":=" and act[-2].startswith("h") and act[-2][1:].isdigit():
        k = int(act[-2][1:])
        if k in used:
            return False, "repeated premise"
    if k is not None and 1 <= k <= len(env.prem):
        env.n_pr = k - 1
    ok, why = env.apply(act)
    if ok and k is not None:
        used.add(k)
    env.n_pr = len(used)
    return ok, why


def run(args):
    sys.path.insert(0, str(args.fork.resolve()))
    from model import load_ckpt
    from sample import generate_ids_fast
    from state_env import Env

    torch.set_num_threads(4)
    panel = [json.loads(line) for line in (args.run / "panel.jsonl").read_text().splitlines()]
    all_groups = sorted({r["group"] for r in panel})
    pilot = random.Random(1819).sample(all_groups, 8)
    remaining_groups = sorted(set(all_groups) - set(pilot))
    ordered = pilot + random.Random(1820).sample(remaining_groups, len(remaining_groups))
    if not 0 <= args.group_offset < args.group_offset + args.groups <= len(ordered):
        raise ValueError("Requested group range is outside the panel")
    if not 1 <= args.attempts_per_prompt <= 32:
        raise ValueError("The registered readout has 32 attempts per prompt")
    groups = set(ordered[args.group_offset : args.group_offset + args.groups])
    prompts = {r["name"]: r["prompt"] for r in panel if r["group"] in groups}
    results = []
    for seed in range(3):
        cell = args.run / f"s{seed}/expert-r5"
        strict_verdicts = json.loads((cell / "attempts.lean.json").read_text())["verdicts"]
        model, tok, _ = load_ckpt(
            str(args.cache / f"s{seed}/ckpts/cr_T1_holdout_s{seed}_r5.pt"), "cpu"
        )
        samples = []
        with (cell / "attempts.jsonl").open() as stream:
            for line in stream:
                rec = json.loads(line)
                if rec["name"] in prompts and rec["k"] < args.attempts_per_prompt:
                    samples.append(rec)
        samples.sort(key=lambda r: (r["name"], r["k"]))
        assert len(samples) == len(prompts) * args.attempts_per_prompt
        pending = []
        rows = []
        for rec in samples:
            ordinal = len(rows)
            aid = rec["attempt_id"]
            solved = strict_verdicts[aid] == "accepted"
            first_ok = bool(rec["steps"][0].get("ok"))
            row = dict(
                seed=seed,
                attempt_id=aid,
                strict_open=first_ok,
                relaxed_open=first_ok,
                strict_finished=rec["end"] == "done",
                relaxed_finished=rec["end"] == "done",
                strict_solved=solved,
                relaxed_solved=solved,
                relaxed_end=rec.get("why", rec["end"]),
            )
            rows.append(row)
            if solved:
                row["registered_intended_chain"] = rec["intended_chain"]
            if rec.get("why") != "PR position":
                continue
            prompt = prompts[rec["name"]]
            env = Env(prompt, canon=True, base=rec["base"], assign=True)
            used = set()
            for i, step in enumerate(rec["steps"]):
                ok, why = apply(env, step["act"], used)
                if not ok:
                    assert i == len(rec["steps"]) - 1
                    break
            if ok:
                row["relaxed_open"] = True
                row["resumed"] = True
                row["restored_copy_correct"] = (
                    env.lookup(env.frames[-1].last) == env.prem[int(step["act"][-2][1:]) - 1]
                )
                if env.steps < 48:
                    pending.append((ordinal, prompt, env, used))
                else:
                    row["relaxed_end"] = "step_cap"
        wave = 0
        while pending:
            ids = [tok.encode_toks(env.state_tokens()) for _, _, env, _ in pending]
            with torch.inference_mode():
                outputs = generate_ids_fast(
                    model,
                    tok,
                    ids,
                    temperature=1.0,
                    greedy=False,
                    max_new=256,
                    seed=18190000 + wave,
                    early="eos",
                    compact=True,
                )
            remaining = []
            for item, out in zip(pending, outputs, strict=True):
                idx, prompt, env, used = item
                row = rows[idx]
                act, ended = tok.decode_action(out)
                if not ended:
                    row["relaxed_end"] = "truncated"
                    continue
                ok, why = apply(env, act, used)
                if not ok:
                    row["relaxed_end"] = why
                    row["failed_action"] = tok.text(act)
                elif env.done:
                    row["relaxed_end"] = "done"
                    row["relaxed_finished"] = True
                    row["lean_source"] = lean.statement(prompt) + " " + tok.text(env.text)
                elif env.steps >= 48:
                    row["relaxed_end"] = "step_cap"
                else:
                    remaining.append(item)
            pending = remaining
            wave += 1
        finished = [r for r in rows if "lean_source" in r]
        verdicts = lean.lean_check.check_theorems([r["lean_source"] for r in finished], workers=2)
        for row, ok in zip(finished, verdicts, strict=True):
            row["relaxed_solved"] = ok
        results.extend(rows)
        print(
            seed,
            {
                k: sum(bool(r.get(k)) for r in rows)
                for k in (
                    "strict_open",
                    "relaxed_open",
                    "strict_finished",
                    "relaxed_finished",
                    "strict_solved",
                    "relaxed_solved",
                    "resumed",
                    "restored_copy_correct",
                )
            },
            Counter(r["relaxed_end"] for r in rows if r.get("resumed")),
            flush=True,
        )
    args.out.write_text(json.dumps(dict(groups=sorted(groups), attempts=results), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fork", type=Path, required=True)
    p.add_argument("--run", type=Path, default=Path.home() / ".cache/nd-rl/chain-choice/cc-r5-1")
    p.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/nd-rl/chain-recovery/cr-k12drop-1"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--group-offset", type=int, default=0)
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--attempts-per-prompt", type=int, default=2)
    os.environ["ND_OFFLINE"] = "1"
    run(p.parse_args())
