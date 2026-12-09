"""Exercise the frozen sampler, literal Lean scorer and gate using disposable inputs."""

import json
import os
import subprocess
from pathlib import Path

from base_screen_control import sample_command
from base_screen_templates import render, schema
from encoder import actions_of_certificate, replay, state_tokenizer
from three_step_gate import score

root = Path.cwd()
stage = root / "smoke"
stage.mkdir()
book = []
records = []
for i, (goal, action) in enumerate([("(C & A)", "ANDI N5 N1"), ("(A & C)", "ANDI N1 N5")]):
    shape = schema(
        "fixture", "A;(A > B);(B > C)", "B : IMPE N2 N1", "C : IMPE N3 N4", f"{goal} : {action}"
    )
    prompt, ref = render(shape, dict(A="P", B="Q", C="R"), "")
    name = f"fixture-{i}"
    book.append(dict(name=name, prompt=prompt))
    acts = actions_of_certificate(prompt, ref)
    ok, body, env = replay(prompt, acts, base=0, assign=True)
    if not ok:
        raise ValueError("Fixture replay failed")
    records.append(
        dict(
            name=name,
            thm=i,
            k=0,
            set="panel",
            base=0,
            end="done",
            n_steps=len(acts),
            nd=body,
            text=state_tokenizer().text(env.text),
            steps=[dict(act=a) for a in acts],
        )
    )


def dump(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


raw = stage / "attempts.jsonl"
dump(raw, records)
counts = score(raw, book, stage, 1)
assert (
    counts["fixture-0"]["triple"] == 1
    and counts["fixture-1"]["valid"] == 1
    and counts["fixture-1"]["triple"] == 0
)
panel = stage / "fixture.jsonl"
dump(panel, book)
for seed in range(3):
    cmd = sample_command(root / f"inputs/s{seed}.pt", raw, 2, 1, 122, "cpu")
    subprocess.run(cmd, env=dict(os.environ, ND_PANEL_SET=str(panel)), check=True)
    score(raw, book, stage, 2)
print("Two labeled fixture proofs and 12 model attempts verified with the bundled code.")
