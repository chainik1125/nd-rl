#!/usr/bin/env python3
"""Run Dan's olmo32/sample.py UNCHANGED, plus a thread that logs vLLM's own metrics.

    sample_metrics.py --metrics-log FILE [--request-log FILE] [--interval 60]
        [--expect-sha256 HEX] -- <path/to/sample.py> <its argv ...>

--request-log FILE: one line per submitted and per finished request (times), used after an
interrupted attempt to quarantine the draws that a stop could have selected by length
(math_lib.py censor).

vLLM 0.11 does not print preemptions in its periodic log line; it counts them in the in-process
Prometheus counter `vllm:num_preemptions` (LLM(disable_log_stats=False), which sample.py sets).
This wrapper replaces `vllm.LLM` with a subclass that, after the engine is built, starts a daemon
thread reading `vllm.v1.metrics.reader.get_metrics_snapshot()` every --interval seconds and
appending one JSON line to FILE:
  {"t", "utc", "num_preemptions", "running", "waiting", "kv_cache_usage", "generation_tokens",
   "prompt_tokens", "request_success"}
(first line: {"event": "engine_ready", "t", "llm_kwargs": the sampler's LLM() arguments}). The
thread only reads; it cannot change sampling (sample.py builds its SamplingParams and seed itself;
the subclass passes every argument through). sample.py imports `from vllm import LLM` inside
main() at call time, so setting the attribute before running it is enough. sample.py runs via
runpy as __main__ with its own argv; its exit code is this process's exit code.
"""

from __future__ import annotations

import hashlib
import json
import runpy
import sys
import threading
import time


def _snapshot() -> dict:
    from vllm.v1.metrics.reader import Counter, Gauge, get_metrics_snapshot

    want = {
        "vllm:num_preemptions": "num_preemptions",
        "vllm:num_requests_running": "running",
        "vllm:num_requests_waiting": "waiting",
        "vllm:kv_cache_usage_perc": "kv_cache_usage",
        "vllm:generation_tokens": "generation_tokens",
        "vllm:prompt_tokens": "prompt_tokens",
        "vllm:request_success": "request_success",
    }
    out: dict = {k: None for k in want.values()}
    for m in get_metrics_snapshot():
        key = want.get(m.name)
        if key is None or not isinstance(m, (Counter, Gauge)):
            continue
        out[key] = (out[key] or 0) + m.value  # summed over labels (engine index, finish reason)
    if out["kv_cache_usage"] is not None:
        out["kv_cache_usage"] = round(float(out["kv_cache_usage"]), 4)
    return out


class _Logger:
    def __init__(self, path: str, interval: float):
        self.path, self.interval = path, interval
        self.stop = threading.Event()

    def write(self, rec: dict) -> None:
        rec.setdefault("t", time.time())
        rec.setdefault("utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(rec["t"])))
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def snap(self, **extra) -> None:
        try:
            rec = _snapshot()
        except Exception as e:  # never disturb the sampler
            rec = {"error": repr(e)[:200]}
        rec.update(extra)
        self.write(rec)
        if "num_preemptions" in rec:
            print(
                f"METRICS preemptions={rec['num_preemptions']} running={rec['running']} "
                f"waiting={rec['waiting']} "
                f"kv={rec['kv_cache_usage']} gen_tokens={rec['generation_tokens']}",
                flush=True,
            )

    def loop(self) -> None:
        while not self.stop.wait(self.interval):
            self.snap()


def _log_requests(eng, path: str) -> None:
    """Pass-through wrappers on the engine instance that sample.py drives (add_request, step):
    one line per submitted request {"e": "add", "rid", "t"} and per finished request {"e": "fin",
    "rid", "t", "n_tok"}, flushed at once. math_lib.py censor uses them after an interrupted
    attempt (admission times under first-come-first-served scheduling). Arguments and results are
    unchanged."""
    f = open(path, "a", buffering=1)  # noqa: SIM115 (kept open for the life of the engine)
    add, step = eng.add_request, eng.step

    def add_request(request_id, *a, **kw):
        f.write(json.dumps({"e": "add", "rid": request_id, "t": time.time()}) + "\n")
        return add(request_id, *a, **kw)

    def step_and_log():
        outs = step()
        now = time.time()
        for o in outs:
            if getattr(o, "finished", False):
                n = sum(len(c.token_ids) for c in o.outputs)
                f.write(json.dumps({"e": "fin", "rid": o.request_id, "t": now, "n_tok": n}) + "\n")
        return outs

    eng.add_request, eng.step = add_request, step_and_log


def main(argv: list[str]) -> int:
    if "--" not in argv:
        raise SystemExit(__doc__)
    i = argv.index("--")
    own, rest = argv[:i], argv[i + 1 :]
    log, interval, expect, reqlog = None, 60.0, None, None
    while own:
        a = own.pop(0)
        if a == "--metrics-log":
            log = own.pop(0)
        elif a == "--request-log":
            reqlog = own.pop(0)
        elif a == "--interval":
            interval = float(own.pop(0))
        elif a == "--expect-sha256":
            expect = own.pop(0)
        else:
            raise SystemExit(f"unknown option {a}")
    if not log or not rest:
        raise SystemExit("need --metrics-log FILE -- <sample.py> <args>")
    sample_py = rest[0]
    with open(sample_py, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if expect and got != expect:
        print(f"SAMPLER_SHA_MISMATCH {sample_py}: {got} != {expect}", flush=True)
        return 2
    lg = _Logger(log, interval)

    import vllm

    base = vllm.LLM

    class LLMWithMetrics(base):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            lg.write(
                {
                    "event": "engine_ready",
                    "sampler_sha256": got,
                    "llm_kwargs": {
                        k: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v))
                        for k, v in kwargs.items()
                    },
                }
            )
            lg.snap()
            threading.Thread(target=lg.loop, name="vllm-metrics", daemon=True).start()
            if reqlog:
                _log_requests(self.llm_engine, reqlog)

    vllm.LLM = LLMWithMetrics
    sys.argv = rest
    rc = 0
    try:
        runpy.run_path(sample_py, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        lg.stop.set()
        lg.snap(final=True)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
