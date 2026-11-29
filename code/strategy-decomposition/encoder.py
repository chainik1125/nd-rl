"""Load Dan's pinned proof-state environment and replay model actions into ND certificates.

The pinned modules import each other by their own names (nd_verify, nd2lean, lean_tok, state_env).
They are executed by file path after the manifest check, with any other modules of those names set
aside and restored afterwards, so the copy in pinned/ is used even when a fork checkout is on
sys.path. The retired ND verifier is imported by those modules for its parsers only; its verify
functions are disabled after loading.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

PINNED = Path(__file__).resolve().parent / "pinned"
MODULES = ("nd_verify", "nd2lean", "lean_tok", "state_env")
_loaded: dict[str, object] = {}


def manifest() -> dict:
    return json.loads((PINNED / "MANIFEST.json").read_text())


def verify_manifest() -> list[str]:
    """Pinned files whose sha256 differs from MANIFEST.json (empty if all match)."""
    return [
        rel
        for rel, digest in manifest()["files"].items()
        if hashlib.sha256((PINNED / rel).read_bytes()).hexdigest() != digest
    ]


def _retired(*_args, **_kwargs):
    raise RuntimeError("the ND verifier is retired: Lean alone decides")


def _exec(name: str, path: Path, package_dir: Path | None = None):
    locations = [str(package_dir)] if package_dir else None
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=locations)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load():
    """-> the pinned state_env module, loading its dependencies from pinned/ on first use."""
    if _loaded:
        return _loaded["state_env"]
    bad = verify_manifest()
    if bad:
        raise RuntimeError(f"pinned/ differs from MANIFEST.json: {bad}")
    saved = {key: mod for key, mod in sys.modules.items() if key.split(".")[0] in MODULES}
    for key in saved:
        del sys.modules[key]
    try:
        package = PINNED / "nd_verify"
        _loaded["nd_verify"] = _exec("nd_verify", package / "__init__.py", package)
        _loaded["nd_verify.verify"] = sys.modules["nd_verify.verify"]
        for name in ("nd2lean", "lean_tok", "state_env"):
            _loaded[name] = _exec(name, PINNED / f"{name}.py")
    finally:
        for key in [key for key in sys.modules if key.split(".")[0] in MODULES]:
            del sys.modules[key]
        sys.modules.update(saved)
    for module in _loaded.values():
        for attr in ("verify", "verify_text"):
            if hasattr(module, attr):
                setattr(module, attr, _retired)
    return _loaded["state_env"]


def replay(prompt: str, actions, *, canon: bool = True, base: int = 0, assign: bool = False):
    """Apply model actions to a fresh environment configured like the one that sampled them.

    Canonical naming (`canon`) and the per-attempt name offset (`base`) decide the name the
    environment gives a second case branch, so they must match the sampling run. -> (True, ND
    certificate, env) when the attempt finishes and its text parses, else (False, reason, env).
    Lean acceptance is a separate question answered by lean_tools.
    """
    env = load().Env(prompt, canon=canon, base=base, assign=assign)
    for action in actions:
        ok, why = env.apply(list(action))
        if not ok:
            return False, why, env
        if env.done:
            break
    if not env.done:
        return False, "incomplete", env
    body = env.nd()
    if body.startswith("LEANPARSE"):
        return False, body, env
    return True, body, env


def actions_of_certificate(prompt: str, proof: str):
    """Canonical action sequence of a training certificate (Dan's state_env.decompose)."""
    steps, _tokens, _env = load().decompose(prompt, proof, canon=True)
    return [list(action) for _state, action, _history in steps]


def state_tokenizer():
    """The same token IDs and EOS that the lean_staten loader uses."""
    load()
    return _loaded["lean_tok"].LeanTokenizer("lean_staten")
