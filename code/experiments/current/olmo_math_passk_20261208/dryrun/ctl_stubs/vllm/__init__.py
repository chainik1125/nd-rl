"""Overlay of the dry run's fake vLLM (../../stubs/vllm) for the controller dry run.

The same fake engine, with the chance of a right answer set per checkpoint by
FAKE_P_CORRECT="s2300=0.95,dpo=0.02,*=0.35" (prefix of the model folder name; * = any other).
The controller dry run needs a final model clearly better than the pre-RL one, so that stages B, C
and D have problems to work on, and a pre-RL model that is right often (empty stage-D list) in its
second scenario. FAKE_STEP_SPEC="dpo=0.01,*=0.04" sets the seconds per engine step the same way
(over FAKE_STEP_S), so that one lane can run faster than the other. FAKE_P_PID_FILE (a JSON
file {"<model prefix>": {"<pid>": p}}) overrides the chance per problem (the reach dry run needs
problems one model solves and the other never). Put this folder before ../stubs on PYTHONPATH."""

import hashlib
import json
import os
from pathlib import Path

_ORIG = Path(__file__).resolve().parents[2] / "stubs" / "vllm"
__path__.append(str(_ORIG))  # noqa: F821 (vllm.sampling_params and vllm.v1 come from the stub)
exec(compile((_ORIG / "__init__.py").read_text(), str(_ORIG / "__init__.py"), "exec"))

_SPEC = dict(
    kv.split("=", 1) for kv in os.environ.get("FAKE_P_CORRECT", "").split(",") if "=" in kv
)
_STEP = dict(
    kv.split("=", 1) for kv in os.environ.get("FAKE_STEP_SPEC", "").split(",") if "=" in kv
)
_ENGINE = globals()["_Engine"]
_INIT0 = _ENGINE.__init__


def _init(self, seed, max_num_seqs, model):
    _INIT0(self, seed, max_num_seqs, model)
    name = os.path.basename(os.path.normpath(model))
    hit = [float(v) for k, v in _SPEC.items() if k != "*" and name.startswith(k)]
    if hit:
        self.p_correct = hit[0]
    elif "*" in _SPEC:
        self.p_correct = float(_SPEC["*"])
    step = [float(v) for k, v in _STEP.items() if k != "*" and name.startswith(k)]
    if step:
        self.step_s = step[0]
    elif "*" in _STEP:
        self.step_s = float(_STEP["*"])

    self.p_pid = {}
    pf = os.environ.get("FAKE_P_PID_FILE")
    spec = json.loads(Path(pf).read_text()) if pf and os.path.exists(pf) else {}
    for k, v in spec.items():
        if name.startswith(k):
            self.p_pid = v
    self.pid_of = {}
    fp = os.environ.get("FAKE_PROBLEMS")
    if self.p_pid and fp and os.path.exists(fp):
        for ln in Path(fp).read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                self.pid_of[hashlib.sha256(r["problem"].encode()).hexdigest()] = r["pid"]


_DRAW0 = _ENGINE._draw


def _draw(self, prompt_ids, sp):
    if not self.p_pid:
        return _DRAW0(self, prompt_ids, sp)
    text = "".join(map(chr, prompt_ids))
    problem = text.split("<|im_start|>user\n", 1)[-1].rsplit(
        "<|im_end|>\n<|im_start|>assistant", 1
    )[0]
    pid = self.pid_of.get(hashlib.sha256(problem.encode()).hexdigest())
    keep = self.p_correct
    if pid in self.p_pid:
        self.p_correct = float(self.p_pid[pid])
    try:
        return _DRAW0(self, prompt_ids, sp)
    finally:
        self.p_correct = keep


_ENGINE.__init__ = _init
_ENGINE._draw = _draw
