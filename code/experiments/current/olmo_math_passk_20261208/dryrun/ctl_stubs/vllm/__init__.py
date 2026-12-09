"""Overlay of the dry run's fake vLLM (../../stubs/vllm) for the controller dry run.

The same fake engine, with the chance of a right answer set per checkpoint by
FAKE_P_CORRECT="s2300=0.95,dpo=0.02,*=0.35" (prefix of the model folder name; * = any other).
The controller dry run needs a final model clearly better than the pre-RL one, so that stages B, C
and D have problems to work on, and a pre-RL model that is right often (empty stage-D list) in its
second scenario. FAKE_STEP_SPEC="dpo=0.01,*=0.04" sets the seconds per engine step the same way
(over FAKE_STEP_S), so that one lane can run faster than the other. Put this folder before
../stubs on PYTHONPATH."""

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


_ENGINE.__init__ = _init
